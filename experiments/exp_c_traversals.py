"""Experiment C: latent traversals and interpolation (large latent model, d = 16, beta = 1).

  * Traversals: the 5 latent dimensions with the highest validation KL (the
    most informative ones; at least 3 are required) are each swept from -3 to 3
    in 9 steps while every other coordinate stays fixed. Three starting points:
    the prior mean z = 0 and the posterior means of two validation images of
    different classes.
  * Interpolation: straight lines in latent space between the posterior means
    of pairs of validation images from different classes, shown above a plain
    pixel-space cross-fade of the same two images for contrast.

  tables/expC_traversed_dims.{csv,md}      the traversed dims and their KL
  tables/expC_traversal_effect.{csv,md}    for all 16 dims: KL and how much a -3..3 sweep from z = 0
                                           changes the decoded image (largest change of any pixel probability)
  figures/expC_traversals_prior_mean.png   sweeps from z = 0
  figures/expC_traversals_<class>.png      sweeps from the posterior mean of one image
  figures/expC_interpolation.png           latent vs pixel interpolation for three class pairs

    uv run python -m experiments.exp_c_traversals [--quick] [--reuse-checkpoints]
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from experiments.common import Context, main_for
from src.data import FASHION_MNIST_CLASSES
from src.eval import (ACTIVE_KL_THRESHOLD, decode_probs, interpolation_latents, one_per_class, plot_image_rows,
                      plot_traversals, traversal_latents, write_table)

NUM_DIMS = 5
VALUES = torch.linspace(-3.0, 3.0, 9)
TRAVERSAL_BASE_CLASSES = ("T-shirt/top", "Sneaker")
INTERPOLATION_PAIRS = (("T-shirt/top", "Ankle boot"), ("Trouser", "Bag"), ("Pullover", "Sandal"))
STEPS = 10


def _slug(name: str) -> str:
    return name.lower().replace("/", "_").replace(" ", "_").replace("-", "_")


def run(ctx: Context) -> dict[str, Any]:
    r = ctx.run("baseline")
    kl = np.asarray(r.val["kl_per_dim"])
    dims = [int(j) for j in np.argsort(kl)[::-1][:NUM_DIMS]]
    write_table([{"rank": i + 1, "dim": j, "kl": kl[j]} for i, j in enumerate(dims)],
                [("rank", "rank", ""), ("dim", "latent dim", ""), ("kl", "val KL (nats)", ".3f")],
                ctx.tables_dir / "expC_traversed_dims")
    print(f"[expC] traversing dims {dims} (val KL {[round(float(kl[j]), 2) for j in dims]})")

    # How much does sweeping each dimension change the output? Inactive (collapsed) dims should do ~nothing.
    effect = []
    for j in range(r.latent_dim):
        imgs = decode_probs(r.model, traversal_latents(torch.zeros(r.latent_dim), j, VALUES))
        change = (imgs.max(dim=0).values - imgs.min(dim=0).values).max().item()
        effect.append({"dim": j, "kl": kl[j], "active": "yes" if kl[j] > ACTIVE_KL_THRESHOLD else "no",
                       "max_pixel_change": change})
    write_table(effect, [("dim", "latent dim", ""), ("kl", "val KL (nats)", ".4f"), ("active", "active", ""),
                         ("max_pixel_change", "largest pixel-probability change over the sweep", ".3f")],
                ctx.tables_dir / "expC_traversal_effect")

    images, labels = ctx.val_dataset(r.config).tensors
    first = one_per_class(labels, per_class=1)  # index of the first validation image of each class
    device = ctx.device
    with torch.no_grad():
        mu_first, _ = r.model.encode(images[first].to(device))
    mu_first = mu_first.cpu()

    tag = "d = 16, $\\beta$ = 1"
    plot_traversals(r.model, torch.zeros(r.latent_dim), dims, VALUES, ctx.figures_dir / "expC_traversals_prior_mean.png",
                    kl_per_dim=kl.tolist(),
                    title=f"Exp C: each row sweeps one latent dim from -3 to +3, others fixed at z = 0 ({tag})")
    for cls in TRAVERSAL_BASE_CLASSES:
        c = FASHION_MNIST_CLASSES.index(cls)
        plot_traversals(r.model, mu_first[c], dims, VALUES, ctx.figures_dir / f"expC_traversals_{_slug(cls)}.png",
                        kl_per_dim=kl.tolist(),
                        title=f"Exp C: sweeps starting from the posterior mean of a validation '{cls}' ({tag})")

    rows = []
    for a, b in INTERPOLATION_PAIRS:
        ca, cb = FASHION_MNIST_CLASSES.index(a), FASHION_MNIST_CLASSES.index(b)
        latent = decode_probs(r.model, interpolation_latents(mu_first[ca], mu_first[cb], STEPS))
        alphas = torch.linspace(0, 1, STEPS).view(-1, 1, 1, 1)
        xa, xb = images[first[ca]], images[first[cb]]
        pixel = (1 - alphas) * xa.unsqueeze(0) + alphas * xb.unsqueeze(0)
        rows.append((f"latent\n{a} → {b}", latent))
        rows.append(("pixel\ncross-fade", pixel))
    plot_image_rows(rows, ctx.figures_dir / "expC_interpolation.png",
                    column_labels=[f"{v:.2f}" for v in torch.linspace(0, 1, STEPS).tolist()],
                    title="Exp C: interpolation between images of different classes, "
                          "$z = (1-\\alpha)\\,\\mu(x_a) + \\alpha\\,\\mu(x_b)$ vs a pixel cross-fade")
    return {"dims": dims, "kl": kl.tolist()}


if __name__ == "__main__":
    main_for(run, "Experiment C: traversals and interpolation")
