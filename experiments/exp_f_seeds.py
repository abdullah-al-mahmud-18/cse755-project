"""Experiment F: seeds. The baseline (beta = 1, d = 16) with seed s = 1022 and s + 1 = 1023.

The train/validation split is fixed by split_seed and the same for both runs;
the seed changes the weight initialisation, the batch order and the
reparameterisation noise.

  tables/expF_seeds.{csv,md}            both sets of numbers side by side, with the difference
  tables/expF_seed_spread_all_runs.{csv,md}  seed-to-seed difference of every run that has two seeds,
                                        next to the effect sizes claimed in Exp A and B (full mode only)
  figures/expF_curves.png               training curves of both seeds
  figures/expF_samples.png              prior samples of both seeds (same z)

    uv run python -m experiments.exp_f_seeds [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

from experiments.common import REPLICATE_OF, Context, main_for
from src.eval import plot_image_panels, plot_loss_curves, prior_samples, write_table

METRICS = [("recon", "val recon"), ("kl", "val KL"), ("neg_elbo", "val -ELBO")]


def run(ctx: Context) -> dict[str, Any]:
    a, b = ctx.run("baseline"), ctx.run("baseline_seed1023")

    rows = []
    for key, label in METRICS:
        va, vb = a.val[key], b.val[key]
        rows.append({"metric": label, "seed_a": va, "seed_b": vb, "diff": vb - va, "rel": 100 * (vb - va) / va})
    rows.append({"metric": "active dims", "seed_a": a.val["active_dims"], "seed_b": b.val["active_dims"],
                 "diff": b.val["active_dims"] - a.val["active_dims"], "rel": None})
    rows.append({"metric": "training time (s)", "seed_a": a.summary["train_seconds"], "seed_b": b.summary["train_seconds"],
                 "diff": b.summary["train_seconds"] - a.summary["train_seconds"], "rel": None})
    write_table(rows, [("metric", "quantity (nats per image)", ""), ("seed_a", f"seed {a.seed}", ".2f"),
                       ("seed_b", f"seed {b.seed}", ".2f"), ("diff", "difference", "+.2f"),
                       ("rel", "difference (%)", "+.2f")],
                ctx.tables_dir / "expF_seeds")
    for row in rows:
        print(f"[expF] {row['metric']}: {row['seed_a']:.2f} vs {row['seed_b']:.2f} (diff {row['diff']:+.2f})")

    # Seed spread of every run that has two seeds: puts the claimed differences of A and B in scale.
    spread = []
    for primary, partner in REPLICATE_OF.items():
        if not ctx.available(partner):
            continue
        p, q = ctx.run(primary), ctx.run(partner)
        spread.append({"run": primary, "beta": p.beta, "latent_dim": p.latent_dim,
                       "neg_elbo_a": p.val["neg_elbo"], "neg_elbo_b": q.val["neg_elbo"],
                       "abs_diff": abs(q.val["neg_elbo"] - p.val["neg_elbo"]),
                       "recon_a": p.val["recon"], "recon_b": q.val["recon"],
                       "kl_a": p.val["kl"], "kl_b": q.val["kl"]})
    if len(spread) > 1:
        write_table(spread, [("run", "run", ""), ("beta", "beta", "g"), ("latent_dim", "d", ""),
                             ("recon_a", "recon s", ".2f"), ("recon_b", "recon s+1", ".2f"),
                             ("kl_a", "KL s", ".2f"), ("kl_b", "KL s+1", ".2f"),
                             ("neg_elbo_a", "-ELBO s", ".2f"), ("neg_elbo_b", "-ELBO s+1", ".2f"),
                             ("abs_diff", "abs -ELBO diff", ".2f")],
                    ctx.tables_dir / "expF_seed_spread_all_runs")

    plot_loss_curves([(f"seed {a.seed}", a.history), (f"seed {b.seed}", b.history)], ctx.figures_dir / "expF_curves.png",
                     title="Exp F: baseline trained with seed s and s + 1 (validation solid, training dashed)")
    plot_image_panels([(f"seed {a.seed}", prior_samples(a.model, 64, seed=0)),
                       (f"seed {b.seed}", prior_samples(b.model, 64, seed=0))],
                      ctx.figures_dir / "expF_samples.png",
                      title="Exp F: prior samples of the two seeds (the same draws of z)")
    return {"rows": rows, "spread": spread}


if __name__ == "__main__":
    main_for(run, "Experiment F: seeds")
