"""Experiment D: posterior collapse, produced on purpose with a very large beta.

The normal run (beta = 1) is compared with the collapsed run (beta = 100).
The intermediate betas 8 (from Exp A), 25 and 50 show the dimensions switching
off one by one as the price of each nat of KL grows. Every run has d = 16 and
the same epochs, lr and batch size.

  tables/expD_collapse.{csv,md}        recon, KL, -ELBO, KL-active dims and active units per beta
  figures/expD_kl_per_dim.png          per-dimension KL: normal vs collapsed (the required plot)
  figures/expD_kl_per_dim_all_betas.png  per-dimension KL for beta = 1, 8, 25, 100 (sorted)
  figures/expD_active_dims_vs_beta.png active dimensions and total KL against beta
  figures/expD_kl_over_epochs.png      per-dimension validation KL over training, normal vs collapsed
  figures/expD_reconstructions.png     a collapsed model gives the same output for every input

    uv run python -m experiments.exp_d_collapse [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker

from experiments.common import Context, main_for, metric_row
from src.eval import (SERIES_COLORS, TEXT, active_units, encode_dataset, one_per_class,
                      plot_image_rows, plot_kl_heatmaps, plot_kl_per_dim, reconstruct, save_figure, write_table)

SWEEP = [(1.0, "baseline"), (2.0, "expA_beta2"), (8.0, "expA_beta8"), (25.0, "expD_beta25"),
         (50.0, "expD_beta50"), (100.0, "expD_collapse")]


def run(ctx: Context) -> dict[str, Any]:
    runs = [(beta, ctx.run(name)) for beta, name in SWEEP]
    normal, collapsed = runs[0][1], runs[-1][1]

    rows = []
    to_report = [r for _, r in runs] + [rep for rep in (ctx.replicate("baseline"), ctx.replicate("expD_collapse"))
                                        if rep is not None]
    for r in to_report:
        mu, _, _ = encode_dataset(r.model, ctx.val_dataset(r.config), ctx.device)
        au, _ = active_units(mu)
        rows.append(metric_row(r, active_units=au, max_dim_kl=max(r.val["kl_per_dim"])))
    write_table(rows, [("beta", "beta", "g"), ("seed", "seed", ""), ("recon", "val recon", ".2f"),
                       ("kl", "val KL", ".3f"), ("neg_elbo", "val -ELBO", ".2f"),
                       ("max_dim_kl", "largest per-dim KL", ".3f"),
                       ("active_dims", "dims with KL > 0.01", ""), ("active_units", "active units (Var mu > 0.01)", "")],
                ctx.tables_dir / "expD_collapse")
    for row in rows:
        print(f"[expD] beta {row['beta']:g} seed {row['seed']}: KL {row['kl']:.3f}, active dims {row['active_dims']}, "
              f"active units {row['active_units']}, recon {row['recon']:.2f}")

    plot_kl_per_dim([("normal, beta = 1", normal.val["kl_per_dim"]),
                     (f"collapsed, beta = {collapsed.beta:g}", collapsed.val["kl_per_dim"])],
                    ctx.figures_dir / "expD_kl_per_dim.png",
                    title="Exp D: per-dimension KL, normal vs collapsed run (validation, d = 16)")
    shown = [(b, r) for b, r in runs if b in (1.0, 8.0, 25.0, 100.0)]
    plot_kl_per_dim([(f"beta = {b:g}", r.val["kl_per_dim"]) for b, r in shown],
                    ctx.figures_dir / "expD_kl_per_dim_all_betas.png", sort=True,
                    title="Exp D: dimensions switch off as $\\beta$ grows (per-dimension KL, sorted)")

    # ---- active dims and total KL against beta (two panels; never two y-axes on one panel)
    primary = [row for row in rows if row["seed"] == normal.seed]
    betas = [row["beta"] for row in primary]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    axes[0].plot(betas, [row["active_dims"] for row in primary], marker="o", markersize=6, color=SERIES_COLORS[0])
    axes[0].set_ylabel("dims with KL > 0.01 nats")
    axes[0].set_ylim(-0.5, normal.latent_dim + 0.5)
    axes[1].plot(betas, [row["kl"] for row in primary], marker="o", markersize=6, color=SERIES_COLORS[0])
    axes[1].set_ylabel("total val KL (nats per image)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(betas, [f"{b:g}" for b in betas])
        ax.minorticks_off()
        ax.set_xlabel("$\\beta$ (log scale)")
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle("Exp D: the encoder uses fewer dimensions as the KL weight grows", fontsize=10, color=TEXT)
    fig.tight_layout()
    save_figure(fig, ctx.figures_dir / "expD_active_dims_vs_beta.png")

    plot_kl_heatmaps([("normal, $\\beta$ = 1", normal.history), (f"collapsed, $\\beta$ = {collapsed.beta:g}",
                                                                   collapsed.history)],
                     ctx.figures_dir / "expD_kl_over_epochs.png")

    images, labels = ctx.val_dataset(normal.config).tensors
    x = images[one_per_class(labels, per_class=2)]
    plot_image_rows([("original", x), ("normal\n$\\beta$ = 1", reconstruct(normal.model, x)),
                     (f"collapsed\n$\\beta$ = {collapsed.beta:g}", reconstruct(collapsed.model, x))],
                    ctx.figures_dir / "expD_reconstructions.png", nrow=10,
                    title="Exp D: the collapsed model ignores its input and outputs one average image")
    return {"rows": rows}


if __name__ == "__main__":
    main_for(run, "Experiment D: posterior collapse")
