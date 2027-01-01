"""Training loop and logging (Phase 8).

Usage (from the repository root):

    uv run python -m src.train --config configs/baseline.json            # full run
    uv run python -m src.train --config configs/baseline.json --quick    # short run, a few minutes at most
    uv run python -m src.train --config configs/baseline.json --seed 1023  # same run, other seed (Exp F)

Every hyperparameter comes from the JSON config (see DEFAULT_CONFIG for every
key and its meaning). Outputs:

    results/runs/<run_name>/history.csv   one row per epoch and split (train / val)
    results/runs/<run_name>/summary.json  config, device, timings, final metrics
    checkpoints/<run_name>.pt        final model weights (gitignored)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from src.data import get_train_val_datasets, make_loader, take_subset
from src.loss import vae_loss
from src.model import VAE

DEFAULT_CONFIG: dict[str, Any] = {
    "run_name": "baseline",  # names the results/ and checkpoints/ outputs
    "seed": 1022,  # model init, shuffling, sampling noise (Appendix A: s = 1022)
    "split_seed": 1022,  # train/val split; kept fixed so every run is validated on the same images
    "data_root": "data",  # Fashion-MNIST download folder (gitignored)
    "image_size": 28,
    "val_size": 5000,
    "batch_size": 128,
    "latent_dim": 16,  # Appendix A: small = 2, large = 16
    "base_channels": 32,  # conv width of the encoder/decoder
    "hidden_dim": 256,  # width of the fully connected layer
    "beta": 1.0,  # weight on the KL term (Appendix A: 1, 2, 8; 0 for Exp E)
    "lr": 1e-3,  # Adam learning rate
    "epochs": 30,
    "device": "auto",  # "auto" (CUDA if available), "cuda" or "cpu"
    "deterministic": True,  # deterministic cuDNN/cuBLAS kernels (reproducible, slightly slower)
    "results_dir": "results/runs",  # one folder per run: results/runs/<run_name>/
    "checkpoint_dir": "checkpoints",
    "quick": {  # overrides applied by --quick
        "epochs": 3,
        "train_subset": 10000,
        "val_subset": 2000,
    },
}
QUICK_KEYS = {"epochs", "train_subset", "val_subset"}


# --------------------------------------------------------------------------- config


def load_config(path: str | Path | None) -> dict[str, Any]:
    """Defaults overridden by the JSON file. Unknown keys raise an error (catches typos)."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        unknown = set(user) - set(config)
        if unknown:
            raise KeyError(f"unknown config key(s) in {path}: {sorted(unknown)}")
        quick = user.pop("quick", None)
        config.update(user)
        if quick is not None:
            unknown_quick = set(quick) - QUICK_KEYS
            if unknown_quick:
                raise KeyError(f"unknown 'quick' key(s) in {path}: {sorted(unknown_quick)}")
            config["quick"].update(quick)
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    if config["beta"] < 0:
        raise ValueError(f"beta must be >= 0, got {config['beta']}")
    for key in ("latent_dim", "batch_size", "epochs", "image_size", "base_channels", "hidden_dim"):
        if int(config[key]) < 1:
            raise ValueError(f"{key} must be >= 1, got {config[key]}")
    if config["lr"] <= 0:
        raise ValueError(f"lr must be > 0, got {config['lr']}")
    if config["device"] not in ("auto", "cuda", "cpu"):
        raise ValueError(f"device must be 'auto', 'cuda' or 'cpu', got {config['device']!r}")


def apply_quick(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of the config with the --quick overrides applied."""
    config = copy.deepcopy(config)
    config["epochs"] = config["quick"]["epochs"]
    config["run_name"] = f"{config['run_name']}_quick"
    return config


# --------------------------------------------------------------------------- reproducibility


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every GPU); optionally force deterministic kernels."""
    if deterministic:
        # Required by cuBLAS for deterministic matrix multiplies; must be set before the first CUDA call.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the CUDA generators
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    # warn_only: an op without a deterministic implementation warns instead of crashing the run.
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    return torch.device(name)


# --------------------------------------------------------------------------- one epoch


def run_epoch(
    model: VAE,
    loader: torch.utils.data.DataLoader,
    beta: float,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    generator: torch.Generator | None = None,
    show_progress: bool = False,
    desc: str = "",
) -> dict[str, Any]:
    """One pass over `loader`. Trains if an optimizer is given, otherwise only evaluates.

    Returns per-image averages over the whole epoch (sum over images / number of
    images, so a smaller last batch is weighted correctly), in nats per image:
    loss (= recon + beta * kl), recon, kl, neg_elbo (= recon + kl), kl_per_dim.
    Training metrics are averaged while the model is still changing during the epoch.
    """
    training = optimizer is not None
    model.train(training)
    totals = {k: torch.zeros((), device=device) for k in ("loss", "recon", "kl", "neg_elbo")}
    kl_dim_total = torch.zeros(model.latent_dim, device=device)
    n_images = 0

    with torch.set_grad_enabled(training):
        for x, _ in tqdm(loader, desc=desc, leave=False, disable=not show_progress):
            x = x.to(device, non_blocking=True)
            out = model(x, generator=generator)
            losses = vae_loss(out.logits, x, out.mu, out.logvar, beta)

            if training:
                if not torch.isfinite(losses.total):
                    raise FloatingPointError(
                        f"non-finite loss {losses.total.item()} (recon {losses.recon.item()}, kl {losses.kl.item()})"
                    )
                optimizer.zero_grad(set_to_none=True)
                losses.total.backward()
                optimizer.step()

            b = x.shape[0]
            totals["loss"] += losses.total.detach() * b
            totals["recon"] += losses.recon.detach() * b
            totals["kl"] += losses.kl.detach() * b
            totals["neg_elbo"] += losses.neg_elbo.detach() * b
            kl_dim_total += losses.kl_per_dim.detach() * b
            n_images += b

    if n_images == 0:
        raise ValueError("the data loader is empty")
    metrics: dict[str, Any] = {k: (v / n_images).item() for k, v in totals.items()}
    metrics["kl_per_dim"] = (kl_dim_total / n_images).tolist()
    return metrics


# --------------------------------------------------------------------------- full training run


def _history_row(epoch: int, split: str, metrics: dict[str, Any], seconds: float) -> dict[str, Any]:
    row = {"epoch": epoch, "split": split}
    row.update({k: metrics[k] for k in ("loss", "recon", "kl", "neg_elbo")})
    row.update({f"kl_dim_{j}": v for j, v in enumerate(metrics["kl_per_dim"])})
    row["seconds"] = seconds
    return row


def _write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train(config: dict[str, Any], quick: bool = False, show_progress: bool = True) -> dict[str, Any]:
    """Train one VAE as described by `config`, write logs and a checkpoint, return the summary."""
    if quick:
        config = apply_quick(config)
    validate_config(config)
    set_seed(config["seed"], config["deterministic"])
    device = resolve_device(config["device"])
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    print(f"[{config['run_name']}] device: {device} ({device_name}), torch {torch.__version__}, seed {config['seed']}")

    # ---- data
    t0 = time.perf_counter()
    train_ds, val_ds = get_train_val_datasets(
        config["data_root"], config["val_size"], config["split_seed"], config["image_size"]
    )
    if quick:
        train_ds = take_subset(train_ds, config["quick"]["train_subset"])
        val_ds = take_subset(val_ds, config["quick"]["val_subset"])
    pin = device.type == "cuda"
    train_loader = make_loader(train_ds, config["batch_size"], shuffle=True, seed=config["seed"], pin_memory=pin)
    val_loader = make_loader(val_ds, config["batch_size"], shuffle=False, pin_memory=pin)
    data_seconds = time.perf_counter() - t0
    print(f"[{config['run_name']}] {len(train_ds)} train / {len(val_ds)} val images (loaded in {data_seconds:.1f}s)")

    # ---- model and optimiser
    model = VAE(config["latent_dim"], config["image_size"], config["base_channels"], config["hidden_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    # ---- training
    history: list[dict[str, Any]] = []
    train_start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        t_epoch = time.perf_counter()
        train_metrics = run_epoch(
            model, train_loader, config["beta"], device, optimizer,
            show_progress=show_progress, desc=f"epoch {epoch} train",
        )
        t_train = time.perf_counter() - t_epoch

        # Fresh generator with the same seed every epoch: the validation ELBO is
        # estimated with the same noise each time, and evaluation never consumes
        # the global random stream used for training.
        t_val_start = time.perf_counter()
        eval_generator = torch.Generator(device=device).manual_seed(config["seed"])
        val_metrics = run_epoch(model, val_loader, config["beta"], device, generator=eval_generator)
        t_val = time.perf_counter() - t_val_start

        history.append(_history_row(epoch, "train", train_metrics, t_train))
        history.append(_history_row(epoch, "val", val_metrics, t_val))
        print(
            f"[{config['run_name']}] epoch {epoch:3d}/{config['epochs']} | "
            f"train loss {train_metrics['loss']:8.2f} (recon {train_metrics['recon']:8.2f}, kl {train_metrics['kl']:6.2f}) | "
            f"val loss {val_metrics['loss']:8.2f} (recon {val_metrics['recon']:8.2f}, kl {val_metrics['kl']:6.2f}, "
            f"-elbo {val_metrics['neg_elbo']:8.2f}) | {t_train + t_val:5.1f}s"
        )
    train_seconds = time.perf_counter() - train_start
    print(f"[{config['run_name']}] total training time: {train_seconds:.1f}s on {device}")

    # ---- outputs
    results_dir = Path(config["results_dir"]) / config["run_name"]
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(config["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{config['run_name']}.pt"

    _write_history(results_dir / "history.csv", history)
    summary = {
        "run_name": config["run_name"],
        "quick": quick,
        "config": config,
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "data_load_seconds": data_seconds,
        "train_seconds": train_seconds,
        "final_train": history[-2],
        "final_val": history[-1],
        "checkpoint": str(checkpoint_path),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    torch.save({"model_state": model.state_dict(), "config": config}, checkpoint_path)
    print(f"[{config['run_name']}] wrote {results_dir / 'history.csv'}, {results_dir / 'summary.json'}, {checkpoint_path}")
    return summary


def load_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> tuple[VAE, dict[str, Any]]:
    """Rebuild a trained VAE from a checkpoint written by train(). Returns (model in eval mode, config)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    model = VAE(config["latent_dim"], config["image_size"], config["base_channels"], config["hidden_dim"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), config


# --------------------------------------------------------------------------- CLI


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a beta-VAE on Fashion-MNIST.")
    parser.add_argument("--config", default="configs/baseline.json", help="JSON config file")
    parser.add_argument("--quick", action="store_true", help="short run on a data subset")
    parser.add_argument("--seed", type=int, default=None, help="override the config seed (split stays fixed)")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None, help="override the config device")
    parser.add_argument("--run-name", default=None, help="override the config run_name")
    parser.add_argument("--no-progress", action="store_true", help="hide the per-batch progress bar")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
        if args.run_name is None:
            config["run_name"] = f"{config['run_name']}_seed{args.seed}"
    if args.device is not None:
        config["device"] = args.device
    if args.run_name is not None:
        config["run_name"] = args.run_name
    train(config, quick=args.quick, show_progress=not args.no_progress)


if __name__ == "__main__":
    main()
