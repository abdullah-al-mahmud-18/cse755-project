"""Experiment A: beta sweep (Appendix A betas {1, 2, 8}, latent size 16).

Same architecture, epochs (30), lr (1e-3) and batch size (128) for every run;
only beta changes. Reports, on the validation set:

  tables/expA_beta_sweep.{csv,md}  recon, KL, -ELBO and active dims per beta, for both seeds
  figures/expA_reconstructions.png the same 20 validation images reconstructed by each model
  figures/expA_samples.png         64 prior samples per model, the same z for every model
  figures/expA_kl_per_dim.png      per-dimension KL of each model (sorted)
  figures/expA_curves.png          training curves

    uv run python -m experiments.exp_a_beta_sweep [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

from experiments.common import METRIC_COLUMNS, Context, main_for, metric_row
from src.eval import (one_per_class, plot_image_panels, plot_image_rows, plot_kl_per_dim, plot_loss_curves,
                      prior_samples, reconstruct, write_table)

RUN_NAMES = [(1.0, "baseline"), (2.0, "expA_beta2"), (8.0, "expA_beta8")]


def run(ctx: Context) -> dict[str, Any]:
    runs = [(beta, ctx.run(name)) for beta, name in RUN_NAMES]

    # ---- table: both seeds of every beta
    rows = []
    for beta, r in runs:
        rows.append(metric_row(r))
        rep = ctx.replicate(r.name)
        if rep is not None:
            rows.append(metric_row(rep))
    columns = [("beta", "beta", "g")] + METRIC_COLUMNS + [("loss", "val loss (recon + beta KL)", ".2f")]
    write_table(rows, columns, ctx.tables_dir / "expA_beta_sweep")

    # ---- does the trade-off hold for every seed? recon must rise and KL fall as beta grows
    checks = {}
    for seed in sorted({row["seed"] for row in rows}):
        by_beta = sorted((row for row in rows if row["seed"] == seed), key=lambda row: row["beta"])
        if len(by_beta) == len(RUN_NAMES):
            recon = [row["recon"] for row in by_beta]
            kl = [row["kl"] for row in by_beta]
            checks[seed] = {
                "recon_increases_with_beta": all(a < b for a, b in zip(recon, recon[1:])),
                "kl_decreases_with_beta": all(a > b for a, b in zip(kl, kl[1:])),
            }
    for seed, c in checks.items():
        print(f"[expA] seed {seed}: recon increases with beta: {c['recon_increases_with_beta']}, "
              f"KL decreases with beta: {c['kl_decreases_with_beta']}")

    # ---- figures
    ref = runs[0][1]
    images, labels = ctx.val_dataset(ref.config).tensors
    x = images[one_per_class(labels, per_class=2)]
    plot_image_rows(
        [("original", x)] + [(f"$\\beta$ = {beta:g}", reconstruct(r.model, x)) for beta, r in runs],
        ctx.figures_dir / "expA_reconstructions.png", nrow=10,
        title="Exp A: validation reconstructions (two images per class) for each $\\beta$",
    )
    plot_image_panels(
        [(f"$\\beta$ = {beta:g}", prior_samples(r.model, 64, seed=0)) for beta, r in runs],
        ctx.figures_dir / "expA_samples.png",
        title="Exp A: prior samples $z \\sim N(0, I)$ (the same 64 draws of z decoded by each model)",
    )
    plot_kl_per_dim([(f"beta = {beta:g}", r.val["kl_per_dim"]) for beta, r in runs],
                    ctx.figures_dir / "expA_kl_per_dim.png", sort=True,
                    title="Exp A: per-dimension KL on the validation set (d = 16)")
    plot_loss_curves([(f"beta = {beta:g}", r.history) for beta, r in runs], ctx.figures_dir / "expA_curves.png",
                     title="Exp A: training curves (validation solid, training dashed)")
    return {"rows": rows, "checks": checks}


if __name__ == "__main__":
    main_for(run, "Experiment A: beta sweep")
