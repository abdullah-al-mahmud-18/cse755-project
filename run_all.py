"""One command that regenerates every figure and table of the report (Phase 10).

    uv run python run_all.py            # full reproduction: 14 training runs + experiments A-F + test numbers
    uv run python run_all.py --quick    # same pipeline, 3 epochs on data subsets, one seed per run (< 10 min)

Steps:
  1. train every run of the registry in experiments/common.py (the configs in configs/)
  2. experiments A-F (experiments/exp_*.py) -> results/figures/, results/tables/
  3. final test-set numbers (experiments/final_test.py)
  4. run table and timings (results/tables/run_table.*) and a log of this invocation
     (results/run_all_log.json: start/end time, device, seconds per step)

--quick writes everything under results/quick/ instead, so it never overwrites
the full results. --reuse-checkpoints skips training for runs whose checkpoint
was trained with the identical config (useful when only plotting code changed).
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

import torch

from experiments import exp_a_beta_sweep, exp_b_latent_size, exp_c_traversals, exp_d_collapse, exp_e_kl_off
from experiments import exp_f_seeds, final_test
from experiments.common import RUNS, context_from_args, parse_args
from src.eval import write_table

EXPERIMENTS = [
    ("A: beta sweep", exp_a_beta_sweep.run),
    ("B: latent size", exp_b_latent_size.run),
    ("C: traversals and interpolation", exp_c_traversals.run),
    ("D: posterior collapse", exp_d_collapse.run),
    ("E: KL-off sanity check", exp_e_kl_off.run),
    ("F: seeds", exp_f_seeds.run),
    ("final test-set numbers", final_test.run),
]


def main() -> None:
    args = parse_args("Regenerate every figure and table of the report.")
    ctx = context_from_args(args)
    started = dt.datetime.now().astimezone()
    t0 = time.perf_counter()
    steps: dict[str, float] = {}
    print(f"run_all started {started:%Y-%m-%d %H:%M:%S %Z} | mode: {'quick' if ctx.quick else 'full'} | "
          f"device: {ctx.device} | outputs: {ctx.out_dir}/")

    # ---- 1. train every run
    names = [name for name in RUNS if ctx.available(name)]
    for i, name in enumerate(names, 1):
        print(f"\n=== training {i}/{len(names)}: {name} ({RUNS[name].config}"
              f"{', seed ' + str(RUNS[name].seed) if RUNS[name].seed else ''})")
        t = time.perf_counter()
        ctx.ensure_trained(name)
        steps[f"train {name}"] = time.perf_counter() - t

    # ---- 2./3. experiments and test numbers
    for label, run_experiment in EXPERIMENTS:
        print(f"\n=== experiment {label}")
        t = time.perf_counter()
        run_experiment(ctx)
        steps[f"experiment {label}"] = time.perf_counter() - t

    # ---- 4. run table (every run with its hyperparameters, outcome and time) and invocation log
    rows = []
    for name in names:
        r = ctx.run(name)
        s = r.summary
        rows.append({"run": name, "config": RUNS[name].config, "seed": r.seed, "beta": r.beta,
                     "latent_dim": r.latent_dim, "epochs": r.config["epochs"], "lr": r.config["lr"],
                     "batch_size": r.config["batch_size"], "num_train": s["num_train"], "num_val": s["num_val"],
                     "val_recon": r.val["recon"], "val_kl": r.val["kl"], "val_neg_elbo": r.val["neg_elbo"],
                     "active_dims": r.val["active_dims"], "train_seconds": s["train_seconds"],
                     "device": s["device_name"]})
    write_table(rows, [("run", "run", ""), ("config", "config", ""), ("seed", "seed", ""), ("beta", "beta", "g"),
                       ("latent_dim", "d", ""), ("epochs", "epochs", ""), ("lr", "lr", "g"),
                       ("batch_size", "batch", ""), ("num_train", "train images", ""),
                       ("val_recon", "val recon", ".2f"), ("val_kl", "val KL", ".2f"),
                       ("val_neg_elbo", "val -ELBO", ".2f"), ("active_dims", "active dims", ""),
                       ("train_seconds", "train time (s)", ".1f"), ("device", "hardware", "")],
                ctx.tables_dir / "run_table")

    finished = dt.datetime.now().astimezone()
    total = time.perf_counter() - t0
    log = {"mode": "quick" if ctx.quick else "full", "started": started.isoformat(timespec="seconds"),
           "finished": finished.isoformat(timespec="seconds"), "total_seconds": total,
           "device": str(ctx.device),
           "device_name": torch.cuda.get_device_name(ctx.device) if ctx.device.type == "cuda" else platform.processor(),
           "torch_version": torch.__version__, "python_version": platform.python_version(),
           "reused_checkpoints": ctx.reuse, "command": " ".join(sys.argv), "seconds_per_step": steps}
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    with open(ctx.out_dir / "run_all_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    figures = sorted(p.name for p in ctx.figures_dir.glob("*.png"))
    tables = sorted(p.name for p in ctx.tables_dir.glob("*.md"))
    print(f"\nrun_all finished {finished:%Y-%m-%d %H:%M:%S %Z} after {total:.1f}s ({total / 60:.1f} min)")
    print(f"{len(figures)} figures in {ctx.figures_dir}/: {', '.join(figures)}")
    print(f"{len(tables)} tables in {ctx.tables_dir}/ (.md and .csv): {', '.join(tables)}")


if __name__ == "__main__":
    main()
