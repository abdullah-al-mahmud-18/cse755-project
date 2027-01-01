"""Experiment E: KL-off sanity check (beta = 0, d = 16), compared with the beta = 1 baseline.

With beta = 0 the loss is only the reconstruction term, so nothing pulls
q(z|x) towards the prior: the model is a (noisy) plain autoencoder. It still
reconstructs well, but decoding z ~ N(0, I) lands in regions of latent space
the decoder never saw in training.

  tables/expE_kl_off.{csv,md}          recon, KL, -ELBO, posterior sigma and spread of the codes
  figures/expE_reconstructions.png     reconstructions, beta = 0 vs beta = 1
  figures/expE_samples.png             prior samples, beta = 0 vs beta = 1 (same z)
  figures/expE_aggregate_posterior.png histogram of the codes z ~ q(z|x) against the N(0, 1) prior

    uv run python -m experiments.exp_e_kl_off [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

import torch

from experiments.common import METRIC_COLUMNS, Context, Run, main_for, metric_row
from src.eval import (encode_dataset, one_per_class, plot_aggregate_posterior, plot_image_panels, plot_image_rows,
                      prior_samples, reconstruct, write_table)

RUN_NAMES = [(0.0, "expE_beta0"), (1.0, "baseline")]


def _latent_stats(ctx: Context, r: Run) -> tuple[dict[str, float], torch.Tensor]:
    """Statistics of the codes the decoder is trained on, and a sample z ~ q(z|x) per validation image."""
    mu, logvar, _ = encode_dataset(r.model, ctx.val_dataset(r.config), ctx.device)
    sigma = torch.exp(0.5 * logvar)
    z = mu + sigma * torch.randn(mu.shape, generator=torch.Generator().manual_seed(0))
    stats = {
        "mean_sigma": sigma.mean().item(),  # average posterior std; the prior has 1
        "mu_std": mu.std(dim=0).mean().item(),  # spread of the posterior means across images, averaged over dims
        "z_std": z.std().item(),  # spread of the pooled codes; ~1 if they match the prior
        "z_abs_max": z.abs().max().item(),
    }
    return stats, z


def run(ctx: Context) -> dict[str, Any]:
    runs = [(beta, ctx.run(name)) for beta, name in RUN_NAMES]

    rows, codes = [], []
    for beta, r in runs:
        stats, z = _latent_stats(ctx, r)
        rows.append(metric_row(r, **stats))
        codes.append((f"$\\beta$ = {beta:g}", z))
        rep = ctx.replicate(r.name)
        if rep is not None:
            rows.append(metric_row(rep, **_latent_stats(ctx, rep)[0]))
    columns = [("beta", "beta", "g")] + METRIC_COLUMNS + [
        ("mean_sigma", "mean posterior sigma", ".1e"), ("mu_std", "std of mu across images", ".2f"),
        ("z_std", "std of codes z", ".2f"), ("z_abs_max", "max |z|", ".1f")]
    write_table(rows, columns, ctx.tables_dir / "expE_kl_off")
    for row in rows:
        print(f"[expE] beta {row['beta']:g} seed {row['seed']}: recon {row['recon']:.2f}, KL {row['kl']:.1f}, "
              f"mean sigma {row['mean_sigma']:.1e}, std of codes {row['z_std']:.2f}")

    images, labels = ctx.val_dataset(runs[0][1].config).tensors
    x = images[one_per_class(labels, per_class=2)]
    plot_image_rows([("original", x)] + [(f"$\\beta$ = {beta:g}", reconstruct(r.model, x)) for beta, r in runs],
                    ctx.figures_dir / "expE_reconstructions.png", nrow=10,
                    title="Exp E: validation reconstructions with the KL term off ($\\beta$ = 0) and on ($\\beta$ = 1)")
    plot_image_panels([(f"$\\beta$ = {beta:g}", prior_samples(r.model, 64, seed=0)) for beta, r in runs],
                      ctx.figures_dir / "expE_samples.png",
                      title="Exp E: prior samples $z \\sim N(0, I)$ (the same draws for both models)")
    plot_aggregate_posterior(codes, ctx.figures_dir / "expE_aggregate_posterior.png",
                             title="Exp E: codes $z \\sim q(z|x)$ of the validation images against the prior N(0, 1)")
    return {"rows": rows}


if __name__ == "__main__":
    main_for(run, "Experiment E: KL-off sanity check")
