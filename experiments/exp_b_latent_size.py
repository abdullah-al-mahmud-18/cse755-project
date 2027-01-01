"""Experiment B: latent size (Appendix A sizes 2 and 16, beta = 1).

Same beta, epochs, lr and batch size; only the latent size changes. Reports:

  tables/expB_latent_size.{csv,md}    recon, KL, -ELBO and active dims for d = 2 and d = 16, both seeds
  figures/expB_latent2_scatter.png    posterior means of all 5,000 validation images (d = 2), one panel per class
  figures/expB_latent2_overview.png   the same points in one panel, class names at the centroids, prior circles
  figures/expB_latent2_manifold.png   decoded 15 x 15 grid over [-3, 3]^2 of the 2-D latent space
  figures/expB_reconstructions.png    the same validation images reconstructed by both models
  figures/expB_samples.png            64 prior samples from each model

    uv run python -m experiments.exp_b_latent_size [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

from experiments.common import METRIC_COLUMNS, Context, main_for, metric_row
from src.eval import (encode_dataset, one_per_class, plot_image_panels, plot_image_rows, plot_latent_manifold,
                      plot_latent_overview, plot_latent_scatter, prior_samples, reconstruct, write_table)

RUN_NAMES = [(2, "expB_latent2"), (16, "baseline")]


def run(ctx: Context) -> dict[str, Any]:
    runs = [(d, ctx.run(name)) for d, name in RUN_NAMES]

    rows = []
    for d, r in runs:
        rows.append(metric_row(r))
        rep = ctx.replicate(r.name)
        if rep is not None:
            rows.append(metric_row(rep))
    columns = [("latent_dim", "latent size d", "")] + METRIC_COLUMNS
    write_table(rows, columns, ctx.tables_dir / "expB_latent_size")

    checks = {}
    for seed in sorted({row["seed"] for row in rows}):
        by_d = {row["latent_dim"]: row for row in rows if row["seed"] == seed}
        if len(by_d) == 2:
            checks[seed] = {
                "large_latent_lower_recon": by_d[16]["recon"] < by_d[2]["recon"],
                "large_latent_lower_neg_elbo": by_d[16]["neg_elbo"] < by_d[2]["neg_elbo"],
            }
            print(f"[expB] seed {seed}: d=16 has lower recon: {checks[seed]['large_latent_lower_recon']}, "
                  f"lower -ELBO: {checks[seed]['large_latent_lower_neg_elbo']}")

    small = runs[0][1]
    val = ctx.val_dataset(small.config)
    mu, _, labels = encode_dataset(small.model, val, ctx.device)
    plot_latent_scatter(mu, labels, ctx.figures_dir / "expB_latent2_scatter.png",
                        title=f"Exp B: posterior means $\\mu(x)$ of {len(mu):,} validation images, d = 2 "
                              "(blue: the class in the title, grey: all others)")
    plot_latent_overview(mu, labels, ctx.figures_dir / "expB_latent2_overview.png",
                         title="Exp B: d = 2 posterior means, class medians labelled")
    plot_latent_manifold(small.model, ctx.figures_dir / "expB_latent2_manifold.png",
                         title="Exp B: decoder output over a grid of $z \\in [-3, 3]^2$ (d = 2)")

    images, lab = val.tensors
    x = images[one_per_class(lab, per_class=2)]
    plot_image_rows([("original", x)] + [(f"d = {d}", reconstruct(r.model, x)) for d, r in runs],
                    ctx.figures_dir / "expB_reconstructions.png", nrow=10,
                    title="Exp B: validation reconstructions with latent size 2 and 16 ($\\beta$ = 1)")
    plot_image_panels([(f"d = {d}", prior_samples(r.model, 64, seed=0)) for d, r in runs],
                      ctx.figures_dir / "expB_samples.png", title="Exp B: prior samples $z \\sim N(0, I)$")
    return {"rows": rows, "checks": checks}


if __name__ == "__main__":
    main_for(run, "Experiment B: latent size")
