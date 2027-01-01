"""Shared machinery for the experiment scripts (Phase 10/11).

* RUNS is the registry of every training run in the project: run name ->
  config file (+ optional seed override). Every experiment asks for runs by
  name; nothing else decides hyperparameters.
* Context trains a run when needed (or reuses a checkpoint whose stored config
  matches exactly), loads it, evaluates it once on the validation set, and
  knows where figures and tables go.

Output layout (full mode; --quick writes the same tree under results/quick/):

    results/runs/<run>/history.csv, summary.json   per-run logs from src/train.py
    results/figures/*.png                          every report figure
    results/tables/*.csv, *.md                     every report table
    checkpoints/<run>.pt                           weights (gitignored)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import TensorDataset

from src.data import get_test_dataset, get_train_val_datasets
from src.eval import evaluate, load_history
from src.model import VAE
from src.train import apply_quick, load_config, load_model, resolve_device, train

PRIMARY_SEED = 1022  # Appendix A: s
REPLICATE_SEED = 1023  # Appendix A: s + 1 (Exp F, and the second seed for every compared run)


@dataclass(frozen=True)
class RunSpec:
    config: str  # JSON config in configs/
    seed: int | None = None  # overrides the config's seed (run name already says which seed)
    replicate: bool = False  # a second-seed copy of another run: skipped by --quick


RUNS: dict[str, RunSpec] = {
    # Exp A (beta sweep), Exp B (large latent), Exp C, Exp D (normal run), Exp F (seed s)
    "baseline": RunSpec("configs/baseline.json"),
    # Exp F (seed s + 1); also the second seed of the baseline for every comparison
    "baseline_seed1023": RunSpec("configs/expF_seed1023.json"),
    # Exp A: beta = 2 and beta = 8 (beta = 1 is the baseline)
    "expA_beta2": RunSpec("configs/expA_beta2.json"),
    "expA_beta2_seed1023": RunSpec("configs/expA_beta2.json", REPLICATE_SEED, replicate=True),
    "expA_beta8": RunSpec("configs/expA_beta8.json"),
    "expA_beta8_seed1023": RunSpec("configs/expA_beta8.json", REPLICATE_SEED, replicate=True),
    # Exp B: small latent size d = 2 (d = 16 is the baseline)
    "expB_latent2": RunSpec("configs/expB_latent2.json"),
    "expB_latent2_seed1023": RunSpec("configs/expB_latent2.json", REPLICATE_SEED, replicate=True),
    # Exp D: posterior collapse with a very large beta, plus two intermediate betas
    "expD_beta25": RunSpec("configs/expD_beta25.json"),
    "expD_beta50": RunSpec("configs/expD_beta50.json"),
    "expD_collapse": RunSpec("configs/expD_collapse.json"),
    "expD_collapse_seed1023": RunSpec("configs/expD_collapse.json", REPLICATE_SEED, replicate=True),
    # Exp E: KL term switched off (beta = 0)
    "expE_beta0": RunSpec("configs/expE_beta0.json"),
    "expE_beta0_seed1023": RunSpec("configs/expE_beta0.json", REPLICATE_SEED, replicate=True),
}

# The second-seed partner of every primary run that has one.
REPLICATE_OF = {
    "baseline": "baseline_seed1023",
    "expA_beta2": "expA_beta2_seed1023",
    "expA_beta8": "expA_beta8_seed1023",
    "expB_latent2": "expB_latent2_seed1023",
    "expD_collapse": "expD_collapse_seed1023",
    "expE_beta0": "expE_beta0_seed1023",
}


@dataclass
class Run:
    name: str  # registry name (without the _quick suffix)
    model: VAE
    config: dict[str, Any]
    summary: dict[str, Any]
    history: list[dict[str, Any]]
    val: dict[str, Any]  # evaluate() on the validation set

    @property
    def seed(self) -> int:
        return int(self.config["seed"])

    @property
    def beta(self) -> float:
        return float(self.config["beta"])

    @property
    def latent_dim(self) -> int:
        return int(self.config["latent_dim"])


@dataclass
class Context:
    quick: bool = False
    reuse: bool = False  # reuse a checkpoint whose stored config matches, instead of retraining
    device_name: str = "auto"
    results_root: str = "results"
    show_progress: bool = False
    _runs: dict[str, Run] = field(default_factory=dict)
    _trained: set[str] = field(default_factory=set)
    _datasets: dict[str, TensorDataset] = field(default_factory=dict)

    # ------------------------------------------------------------------ paths
    @property
    def out_dir(self) -> Path:
        return Path(self.results_root) / "quick" if self.quick else Path(self.results_root)

    @property
    def runs_dir(self) -> Path:
        return self.out_dir / "runs"

    @property
    def figures_dir(self) -> Path:
        return self.out_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.out_dir / "tables"

    @property
    def device(self) -> torch.device:
        return resolve_device(self.device_name)

    def available(self, name: str) -> bool:
        """--quick skips the second-seed copies (except the Exp F baseline, which is not marked replicate)."""
        return not (self.quick and RUNS[name].replicate)

    # ------------------------------------------------------------------ configs and training
    def base_config(self, name: str) -> dict[str, Any]:
        """The run's config before --quick is applied: config file + registry name, seed and output folder."""
        spec = RUNS[name]
        config = load_config(spec.config)
        config["run_name"] = name
        if spec.seed is not None:
            config["seed"] = spec.seed
        config["results_dir"] = str(self.runs_dir)
        if self.device_name != "auto":
            config["device"] = self.device_name
        return config

    def config_for(self, name: str) -> dict[str, Any]:
        """The exact config train() uses for this run (after --quick), as stored in its checkpoint."""
        config = self.base_config(name)
        return apply_quick(config) if self.quick else config

    def _checkpoint_matches(self, name: str) -> bool:
        expected = self.config_for(name)
        ckpt = Path(expected["checkpoint_dir"]) / f"{expected['run_name']}.pt"
        summary = Path(expected["results_dir"]) / expected["run_name"] / "summary.json"
        if not (ckpt.exists() and summary.exists()):
            return False
        stored = torch.load(ckpt, map_location="cpu", weights_only=True)["config"]
        return stored == expected

    def ensure_trained(self, name: str) -> None:
        if name in self._trained:
            return
        if self.reuse and self._checkpoint_matches(name):
            print(f"[{name}] reusing existing checkpoint (config unchanged)")
        else:
            train(self.base_config(name), quick=self.quick, show_progress=self.show_progress)
        self._trained.add(name)

    # ------------------------------------------------------------------ data
    def val_dataset(self, config: dict[str, Any]) -> TensorDataset:
        """Validation set for this config (the --quick subset in quick mode, exactly as in training)."""
        key = f"val-{config['image_size']}-{config['split_seed']}-{config['val_size']}"
        if key not in self._datasets:
            _, val = get_train_val_datasets(config["data_root"], config["val_size"], config["split_seed"],
                                            config["image_size"])
            self._datasets[key] = val
        val = self._datasets[key]
        if self.quick:
            n = config["quick"]["val_subset"]
            val = TensorDataset(*(t[:n] for t in val.tensors)) if n else val
        return val

    def test_dataset(self, config: dict[str, Any]) -> TensorDataset:
        """The official test set (the first 2,000 images in quick mode). Only for the final numbers."""
        key = f"test-{config['image_size']}"
        if key not in self._datasets:
            self._datasets[key] = get_test_dataset(config["data_root"], config["image_size"])
        test = self._datasets[key]
        return TensorDataset(*(t[:2000] for t in test.tensors)) if self.quick else test

    # ------------------------------------------------------------------ loading
    def run(self, name: str) -> Run:
        """Train if needed, then load the model, logs and validation metrics (cached per session)."""
        if name not in self._runs:
            self.ensure_trained(name)
            config = self.config_for(name)
            run_dir = Path(config["results_dir"]) / config["run_name"]
            model, stored = load_model(Path(config["checkpoint_dir"]) / f"{config['run_name']}.pt", self.device)
            with open(run_dir / "summary.json", encoding="utf-8") as f:
                summary = json.load(f)
            history = load_history(run_dir / "history.csv")
            val = evaluate(model, self.val_dataset(stored), stored["beta"], self.device, stored["batch_size"],
                           stored["seed"])
            # Sanity check: re-evaluating the saved model reproduces the logged final validation loss.
            logged = summary["final_val"]["neg_elbo"]
            if abs(val["neg_elbo"] - logged) > 1e-3 * max(1.0, abs(logged)):
                print(f"[{name}] warning: re-evaluated val -ELBO {val['neg_elbo']:.4f} != logged {logged:.4f}")
            self._runs[name] = Run(name, model, stored, summary, history, val)
        return self._runs[name]

    def replicate(self, name: str) -> Run | None:
        """The second-seed copy of a primary run, if it exists and is part of this mode."""
        partner = REPLICATE_OF.get(name)
        if partner is None or not self.available(partner):
            return None
        return self.run(partner)


# ---------------------------------------------------------------------- shared table columns

METRIC_COLUMNS = [
    ("seed", "seed", ""),
    ("recon", "val recon", ".2f"),
    ("kl", "val KL", ".2f"),
    ("neg_elbo", "val -ELBO", ".2f"),
    ("active_dims", "active dims", ""),
]


def metric_row(run: Run, **extra: Any) -> dict[str, Any]:
    """One table row: hyperparameters + validation metrics (nats per image) of a run."""
    row = {"run": run.name, "seed": run.seed, "beta": run.beta, "latent_dim": run.latent_dim,
           "epochs": run.config["epochs"], "lr": run.config["lr"], "batch_size": run.config["batch_size"]}
    row.update({k: run.val[k] for k in ("recon", "kl", "neg_elbo", "loss", "active_dims")})
    row.update(extra)
    return row


def same_sign(a: float, b: float) -> bool:
    return (a > 0 and b > 0) or (a < 0 and b < 0)


# ---------------------------------------------------------------------- CLI shared by every script


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--quick", action="store_true",
                        help="3 epochs on data subsets, one seed per run; outputs under results/quick/")
    parser.add_argument("--reuse-checkpoints", action="store_true",
                        help="skip training for runs whose checkpoint was trained with the identical config")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--progress", action="store_true", help="show per-batch progress bars")
    return parser.parse_args()


def context_from_args(args: argparse.Namespace) -> Context:
    return Context(quick=args.quick, reuse=args.reuse_checkpoints, device_name=args.device,
                   show_progress=args.progress)


def main_for(run_experiment: Callable[[Context], dict[str, Any]], description: str) -> None:
    """Entry point of a single experiment script: python -m experiments.exp_x [--quick] [--reuse-checkpoints]."""
    args = parse_args(description)
    ctx = context_from_args(args)
    start = time.perf_counter()
    run_experiment(ctx)
    print(f"done in {time.perf_counter() - start:.1f}s; figures in {ctx.figures_dir}/, tables in {ctx.tables_dir}/")
