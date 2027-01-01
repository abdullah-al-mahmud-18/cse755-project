"""Evaluation utilities (Phase 9).

Everything needed to turn a trained VAE into the numbers, figures and tables of
the report:

  * metrics:   evaluate() gives recon, KL, negative ELBO (nats per image) and
               the per-dimension KL on any dataset, with exactly the same code
               path as the validation pass of src/train.py;
               active_units() counts the latent dimensions the encoder uses;
               importance_sampled_log_likelihood() is the optional extension:
               a tighter estimate of log p(x) than the ELBO;
  * latents:   encode_dataset(), traversal_latents(), interpolation_latents();
  * figures:   reconstruction rows, prior sample grids, per-dimension KL bars,
               latent scatter, 2D latent manifold, traversals, interpolations,
               loss curves, per-dimension KL over epochs, latent histograms;
  * tables:    write_table() writes the same table as CSV (full precision) and
               Markdown (rounded, ready for the report).

Evaluate one checkpoint from the command line (used for the live demo):

    uv run python -m src.eval --checkpoint checkpoints/baseline.pt
    uv run python -m src.eval --checkpoint checkpoints/baseline.pt --test   # also the test set

The experiment scripts in experiments/ and run_all.py build on these functions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")  # render to files only; no display needed (works over SSH and in CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402
from torchvision.utils import make_grid  # noqa: E402

from src.data import FASHION_MNIST_CLASSES, get_test_dataset, get_train_val_datasets, make_loader  # noqa: E402
from src.model import VAE  # noqa: E402
from src.train import load_model, resolve_device, run_epoch  # noqa: E402

# A latent dimension counts as "active" (used by the encoder) when it carries
# more than this many nats of KL, averaged over the data (see active_units()).
ACTIVE_KL_THRESHOLD = 0.01

# Categorical colours in a fixed order (the series of one figure always take
# slots 1, 2, 3, ... in the same order; never cycled). Adjacent pairs are
# colour-blind safe on a white background.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
HIGHLIGHT = SERIES_COLORS[0]
MUTED = "#c8c8c8"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": TEXT_SECONDARY,
    "axes.labelcolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
})


# =========================================================================== metrics


def evaluate(
    model: VAE,
    dataset: TensorDataset,
    beta: float,
    device: torch.device,
    batch_size: int = 128,
    seed: int = 1022,
) -> dict[str, Any]:
    """Recon, KL, negative ELBO, beta-weighted loss (nats per image) and per-dim KL on `dataset`.

    Uses run_epoch() from src/train.py without an optimiser, i.e. the very same
    loss code as training. The reparameterisation noise comes from a private
    generator seeded with `seed`, so the numbers are reproducible; with the run's
    own seed and batch size they equal the last validation row of history.csv.
    """
    loader = make_loader(dataset, batch_size, shuffle=False)
    generator = torch.Generator(device=device).manual_seed(seed)
    metrics = run_epoch(model, loader, beta, device, generator=generator)
    kl = np.asarray(metrics["kl_per_dim"])
    metrics["active_dims"] = int((kl > ACTIVE_KL_THRESHOLD).sum())
    return metrics


@torch.no_grad()
def encode_dataset(
    model: VAE, dataset: TensorDataset, device: torch.device, batch_size: int = 1000
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Posterior parameters for every image: (mu, logvar, labels) as CPU tensors, mu/logvar (N, d)."""
    model.eval()
    mus, logvars = [], []
    for x, _ in make_loader(dataset, batch_size, shuffle=False):
        mu, logvar = model.encode(x.to(device))
        mus.append(mu.cpu())
        logvars.append(logvar.cpu())
    return torch.cat(mus), torch.cat(logvars), dataset.tensors[1].clone()


def active_units(mu: torch.Tensor, threshold: float = ACTIVE_KL_THRESHOLD) -> tuple[int, torch.Tensor]:
    """Active-unit count of Burda et al. (2016): dims whose posterior mean varies across images.

    A_j = Var_x( E_q[z_j | x] ). A collapsed dimension outputs the same mean for
    every image (A_j ~ 0), so it carries no information about x.
    Returns (number of dims with A_j > threshold, A as a (d,) tensor).
    """
    activity = mu.var(dim=0)
    return int((activity > threshold).sum()), activity


def _gaussian_log_density(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """log N(z; mu, diag(exp(logvar))), summed over the last dimension."""
    return -0.5 * (math.log(2 * math.pi) + logvar + (z - mu).pow(2) / logvar.exp()).sum(dim=-1)


@torch.no_grad()
def importance_sampled_log_likelihood(
    model: VAE,
    dataset: TensorDataset,
    device: torch.device,
    num_samples: int = 100,
    batch_size: int = 100,
    seed: int = 0,
) -> dict[str, float]:
    """Importance-sampling estimate of log p(x) with q(z|x) as the proposal (optional extension).

        log p(x) ~ log (1/K) sum_k p(x|z_k) p(z_k) / q(z_k|x),   z_k ~ q(z|x)

    The estimate is the K-sample bound of Burda et al. (2016): a lower bound on
    log p(x) in expectation that is never looser than the ELBO (K = 1) and
    tightens as K grows. Returns, in nats per image (means over the dataset):
      nll_is:       -log p(x) estimated with K samples
      neg_elbo_mc:  the Monte Carlo negative ELBO from the same K samples, i.e. -mean_k log w_k
    """
    model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    log_px_total, elbo_total, n = 0.0, 0.0, 0
    for x, _ in make_loader(dataset, batch_size, shuffle=False):
        x = x.to(device)
        mu, logvar = model.encode(x)  # (B, d)
        std = torch.exp(0.5 * logvar)
        b, d = mu.shape
        eps = torch.randn((b, num_samples, d), generator=generator, device=device)
        z = mu.unsqueeze(1) + std.unsqueeze(1) * eps  # (B, K, d)

        logits = model.decode(z.reshape(b * num_samples, d))
        x_rep = x.unsqueeze(1).expand(b, num_samples, *x.shape[1:]).reshape(logits.shape)
        log_px_z = -F.binary_cross_entropy_with_logits(logits, x_rep, reduction="none")
        log_px_z = log_px_z.flatten(start_dim=1).sum(dim=1).view(b, num_samples)  # log p(x|z_k)

        log_pz = _gaussian_log_density(z, torch.zeros_like(z), torch.zeros_like(z))  # log p(z_k), prior N(0, I)
        log_qz = _gaussian_log_density(z, mu.unsqueeze(1), logvar.unsqueeze(1))  # log q(z_k | x)
        log_w = log_px_z + log_pz - log_qz  # (B, K)

        log_px = torch.logsumexp(log_w, dim=1) - math.log(num_samples)
        log_px_total += log_px.sum().item()
        elbo_total += log_w.mean(dim=1).sum().item()
        n += b
    return {"nll_is": -log_px_total / n, "neg_elbo_mc": -elbo_total / n, "num_samples": num_samples}


def one_per_class(labels: torch.Tensor, per_class: int = 1) -> torch.Tensor:
    """Indices of the first `per_class` images of every class, ordered class by class.

    The validation set is already in a seeded random order, so this is a fixed,
    reproducible and class-balanced choice of example images.
    """
    picks = []
    for c in range(len(FASHION_MNIST_CLASSES)):
        idx = torch.nonzero(labels == c).flatten()[:per_class]
        picks.append(idx)
    order = torch.stack(picks, dim=1).flatten()  # class 0..9 for the 1st example, then the 2nd, ...
    return order


def traversal_latents(z_base: torch.Tensor, dim: int, values: torch.Tensor) -> torch.Tensor:
    """Copies of z_base (d,) with coordinate `dim` set to each value: (len(values), d). Others stay fixed."""
    z = z_base.unsqueeze(0).repeat(len(values), 1)
    z[:, dim] = values.to(z)
    return z


def interpolation_latents(z_a: torch.Tensor, z_b: torch.Tensor, steps: int) -> torch.Tensor:
    """Straight line from z_a to z_b in latent space, endpoints included: (steps, d)."""
    alphas = torch.linspace(0.0, 1.0, steps, device=z_a.device).unsqueeze(1)
    return (1 - alphas) * z_a.unsqueeze(0) + alphas * z_b.unsqueeze(0)


@torch.no_grad()
def decode_probs(model: VAE, z: torch.Tensor) -> torch.Tensor:
    """Pixel probabilities sigmoid(decoder(z)) on the CPU: (n, 1, H, W)."""
    device = next(model.parameters()).device
    return torch.sigmoid(model.decode(z.to(device))).cpu()


@torch.no_grad()
def reconstruct(model: VAE, x: torch.Tensor) -> torch.Tensor:
    """Reconstructions through the posterior mean (no sampling noise), on the CPU."""
    device = next(model.parameters()).device
    return model.reconstruct(x.to(device)).cpu()


@torch.no_grad()
def prior_samples(model: VAE, n: int, seed: int = 0) -> torch.Tensor:
    """n decoded prior draws z ~ N(0, I). The same seed gives the same z for every model of equal latent size."""
    z = torch.randn(n, model.latent_dim, generator=torch.Generator().manual_seed(seed))
    return decode_probs(model, z)


# =========================================================================== history and tables


def load_history(path: str | Path) -> list[dict[str, Any]]:
    """history.csv from src/train.py as a list of rows (numbers parsed)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({k: (v if k == "split" else float(v)) for k, v in row.items()})
    return rows


def history_series(history: list[dict[str, Any]], split: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in history if r["split"] == split]
    return np.array([r["epoch"] for r in rows]), np.array([r[key] for r in rows])


def history_kl_matrix(history: list[dict[str, Any]], split: str = "val") -> np.ndarray:
    """Per-dimension KL for every epoch: array (epochs, d)."""
    rows = [r for r in history if r["split"] == split]
    d = sum(1 for k in rows[0] if k.startswith("kl_dim_"))
    return np.array([[r[f"kl_dim_{j}"] for j in range(d)] for r in rows])


Column = tuple[str, str, str]  # (row key, header, format spec such as ".2f"; "" = str())


def write_table(rows: Sequence[dict[str, Any]], columns: Sequence[Column], path_stem: str | Path) -> None:
    """Write `rows` as <path_stem>.csv (full precision) and <path_stem>.md (formatted Markdown)."""
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    with open(path_stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([header for _, header, _ in columns])
        for row in rows:
            writer.writerow([row.get(key, "") for key, _, _ in columns])

    def fmt(value: Any, spec: str) -> str:
        if value is None or value == "":
            return ""
        if isinstance(value, int) and not isinstance(value, bool) and spec:
            spec = "+d" if "+" in spec else "d"  # counts such as active dims: no decimals
        return format(value, spec) if spec else str(value)

    lines = ["| " + " | ".join(header for _, header, _ in columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(key), spec) for key, _, spec in columns) + " |")
    path_stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =========================================================================== figures


def save_figure(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _show_images(ax: plt.Axes, images: torch.Tensor, nrow: int) -> None:
    """Draw (n, 1, H, W) images in [0, 1] as one grid with thin white gaps."""
    grid = make_grid(images.cpu(), nrow=nrow, padding=2, pad_value=1.0)
    ax.imshow(grid[0].numpy(), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_image_rows(
    rows: Sequence[tuple[str, torch.Tensor]],
    path: str | Path,
    title: str | None = None,
    nrow: int | None = None,
    column_labels: Sequence[str] | None = None,
) -> Path:
    """Stacked blocks of images, one labelled block per entry (e.g. originals, then each model's reconstructions).

    rows: (label, images (n, 1, H, W)); every block shows its n images with
    `nrow` images per line (default: all on one line).
    """
    n = len(rows[0][1])
    nrow = nrow or n
    lines_per_block = [math.ceil(len(images) / nrow) for _, images in rows]
    fig_w = 0.62 * nrow + 1.6
    fig_h = 0.62 * sum(lines_per_block) + 0.25 * len(rows) + (0.5 if title else 0.1) + (0.3 if column_labels else 0)
    fig, axes = plt.subplots(len(rows), 1, figsize=(fig_w, fig_h), squeeze=False,
                             gridspec_kw={"height_ratios": lines_per_block})
    for ax, (label, images) in zip(axes[:, 0], rows):
        _show_images(ax, images, nrow)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, color=TEXT, labelpad=6)
    if column_labels:
        width = rows[0][1].shape[-1] + 2
        top = axes[0, 0]
        for i, lab in enumerate(column_labels):
            top.text((i + 0.5) * width + 1, -3, lab, ha="center", va="bottom", fontsize=7, color=TEXT_SECONDARY)
    if title:
        fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout(h_pad=0.4)
    return save_figure(fig, path)


def plot_image_panels(
    panels: Sequence[tuple[str, torch.Tensor]], path: str | Path, nrow: int = 8, title: str | None = None
) -> Path:
    """Image grids side by side, one titled panel each (e.g. prior samples of several models)."""
    k = len(panels)
    side = 0.32 * nrow
    fig, axes = plt.subplots(1, k, figsize=(side * k + 0.3 * (k - 1), side + (0.7 if title else 0.35)), squeeze=False)
    for ax, (label, images) in zip(axes[0], panels):
        _show_images(ax, images, nrow)
        ax.set_title(label, color=TEXT)
    if title:
        fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_kl_per_dim(
    runs: Sequence[tuple[str, Sequence[float]]],
    path: str | Path,
    title: str = "Per-dimension KL on the validation set",
    sort: bool = False,
) -> Path:
    """Grouped bars of each latent dimension's KL for several runs: linear scale (top) and log scale (bottom).

    A dimension with KL ~ 0 is unused (collapsed): its posterior equals the prior
    for every image. The log panel makes "nearly zero" visible; the dashed line
    is the activity threshold.
    """
    d = max(len(kl) for _, kl in runs)
    width = 0.8 / len(runs)
    fig, axes = plt.subplots(2, 1, figsize=(max(6.0, 0.42 * d + 2), 5.2), sharex=True)
    for i, (label, kl) in enumerate(runs):
        kl = np.asarray(kl, dtype=float)
        if sort:
            kl = np.sort(kl)[::-1]
        active = int((kl > ACTIVE_KL_THRESHOLD).sum())
        x = np.arange(len(kl)) + (i - (len(runs) - 1) / 2) * width
        for ax in axes:
            ax.bar(x, np.maximum(kl, 1e-6), width=width * 0.9, color=SERIES_COLORS[i],
                   label=f"{label} ({active}/{len(kl)} active, total {kl.sum():.2f} nats)")
    axes[0].set_ylabel("KL (nats per image)")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("KL, log scale")
    axes[1].axhline(ACTIVE_KL_THRESHOLD, color=TEXT_SECONDARY, linestyle="--", linewidth=1,
                    label=f"activity threshold ({ACTIVE_KL_THRESHOLD} nats)")
    axes[1].legend(handles=[axes[1].get_lines()[0]], loc="upper right", fontsize=8)
    axes[1].set_xticks(range(d))
    axes[1].set_xlabel("latent dimension, sorted by KL (largest first)" if sort else "latent dimension index")
    axes[0].legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    axes[0].set_title(title, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_latent_scatter(
    mu: torch.Tensor, labels: torch.Tensor, path: str | Path, title: str = "Posterior means by class"
) -> Path:
    """Posterior means of a 2-D or 3-D latent space, one small panel per class.

    Ten overlapping class colours are not distinguishable for every reader, so
    each panel shows all images in grey and one class highlighted. For d = 3 the
    three pairwise projections are drawn as three rows of panels.
    """
    d = mu.shape[1]
    if d not in (2, 3):
        raise ValueError(f"latent scatter needs d = 2 or 3, got {d}")
    pairs = [(0, 1)] if d == 2 else [(0, 1), (0, 2), (1, 2)]
    mu_np, y = mu.numpy(), labels.numpy()
    n_cls = len(FASHION_MNIST_CLASSES)
    fig, axes = plt.subplots(2 * len(pairs), 5, figsize=(11, 4.6 * len(pairs)), squeeze=False)
    lim = np.quantile(np.abs(mu_np), 0.995) * 1.1
    for p, (a, b) in enumerate(pairs):
        for c in range(n_cls):
            ax = axes[2 * p + c // 5, c % 5]
            ax.scatter(mu_np[:, a], mu_np[:, b], s=2, color=MUTED, linewidths=0, rasterized=True)
            sel = y == c
            ax.scatter(mu_np[sel, a], mu_np[sel, b], s=3, color=HIGHLIGHT, linewidths=0, rasterized=True)
            ax.set_title(FASHION_MNIST_CLASSES[c], color=TEXT)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if c % 5 == 0:
                ax.set_ylabel(f"$\\mu_{b}$")
            if c // 5 == 1:
                ax.set_xlabel(f"$\\mu_{a}$")
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def _spread_labels(points: np.ndarray, dx: float = 1.1, dy: float = 0.28, iters: int = 200) -> np.ndarray:
    """Move text anchors vertically until no two labels (about dx wide, dy tall) overlap."""
    pos = points.astype(float).copy()
    for _ in range(iters):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if abs(pos[i, 0] - pos[j, 0]) < dx and abs(pos[i, 1] - pos[j, 1]) < dy:
                    shift = (dy - abs(pos[i, 1] - pos[j, 1])) / 2 + 1e-3
                    sign = 1.0 if pos[i, 1] >= pos[j, 1] else -1.0
                    pos[i, 1] += sign * shift
                    pos[j, 1] -= sign * shift
                    moved = True
        if not moved:
            break
    return pos


def plot_latent_overview(
    mu: torch.Tensor, labels: torch.Tensor, path: str | Path, title: str = "Posterior means, class centroids labelled"
) -> Path:
    """One 2-D scatter of all posterior means (grey) with each class name written at its median, and the prior's 1/2/3-sigma circles.

    Labels that would overlap are nudged apart vertically, so a label marks the
    class median only approximately.
    """
    mu_np, y = mu.numpy(), labels.numpy()
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.scatter(mu_np[:, 0], mu_np[:, 1], s=2, color=MUTED, linewidths=0, rasterized=True)
    t = np.linspace(0, 2 * np.pi, 200)
    for r in (1, 2, 3):
        ax.plot(r * np.cos(t), r * np.sin(t), color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
    centres = np.array([np.median(mu_np[y == c], axis=0) for c in range(len(FASHION_MNIST_CLASSES))])
    for c, name in enumerate(FASHION_MNIST_CLASSES):
        cx, cy = _spread_labels(centres)[c]
        ax.text(cx, cy, name, ha="center", va="center", fontsize=8, color=TEXT,
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    lim = max(3.3, np.quantile(np.abs(mu_np), 0.995) * 1.1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("$\\mu_0$")
    ax.set_ylabel("$\\mu_1$")
    ax.set_title(title + " (dotted: prior 1, 2, 3 $\\sigma$)", color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_latent_manifold(model: VAE, path: str | Path, n: int = 15, limit: float = 3.0,
                         title: str = "Decoded 2-D latent grid") -> Path:
    """Decode an n x n grid of z in [-limit, limit]^2 (2-D latent models only). z_0 runs left to right, z_1 bottom to top."""
    if model.latent_dim != 2:
        raise ValueError("the latent manifold plot needs latent_dim = 2")
    values = torch.linspace(-limit, limit, n)
    z1, z0 = torch.meshgrid(values.flip(0), values, indexing="ij")  # top row = largest z_1
    images = decode_probs(model, torch.stack([z0.flatten(), z1.flatten()], dim=1))
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    _show_images(ax, images, n)
    size = images.shape[-1] + 2
    ticks = [0, n // 2, n - 1]
    ax.set_xticks([(i + 0.5) * size for i in ticks], [f"{round(values[i].item()) + 0:d}" for i in ticks])
    ax.set_yticks([(i + 0.5) * size for i in ticks], [f"{round(values.flip(0)[i].item()) + 0:d}" for i in ticks])
    ax.set_xlabel("$z_0$")
    ax.set_ylabel("$z_1$")
    ax.set_title(title, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_traversals(
    model: VAE,
    z_base: torch.Tensor,
    dims: Sequence[int],
    values: torch.Tensor,
    path: str | Path,
    kl_per_dim: Sequence[float] | None = None,
    title: str | None = None,
) -> Path:
    """One row per latent dimension: that coordinate swept over `values`, every other coordinate fixed at z_base."""
    rows = []
    for j in dims:
        label = f"$z_{{{j}}}$" + (f"\nKL {kl_per_dim[j]:.2f}" if kl_per_dim is not None else "")
        rows.append((label, decode_probs(model, traversal_latents(z_base.cpu(), j, values))))
    return plot_image_rows(rows, path, title=title, column_labels=[f"{v:+.1f}" for v in values.tolist()])


def plot_loss_curves(
    runs: Sequence[tuple[str, list[dict[str, Any]]]],
    path: str | Path,
    title: str = "Training curves",
    keys: Sequence[tuple[str, str]] = (("neg_elbo", "negative ELBO"), ("recon", "reconstruction"), ("kl", "KL")),
) -> Path:
    """Per-epoch curves for several runs: one panel per metric, validation solid and training dashed."""
    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.2), squeeze=False)
    for ax, (key, name) in zip(axes[0], keys):
        for i, (label, history) in enumerate(runs):
            ep, val = history_series(history, "val", key)
            ep_t, tr = history_series(history, "train", key)
            ax.plot(ep, val, color=SERIES_COLORS[i], label=f"{label} (val)")
            ax.plot(ep_t, tr, color=SERIES_COLORS[i], linestyle="--", linewidth=1.2, alpha=0.8, label=f"{label} (train)")
        ax.set_title(f"{name} (nats per image)", color=TEXT)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_kl_heatmaps(
    runs: Sequence[tuple[str, list[dict[str, Any]]]], path: str | Path,
    title: str = "Per-dimension validation KL over training",
) -> Path:
    """Epoch x dimension heatmap of the validation KL for each run (one hue, white = 0 nats)."""
    mats = [(label, history_kl_matrix(h)) for label, h in runs]
    vmax = max(m.max() for _, m in mats)
    fig, axes = plt.subplots(1, len(mats), figsize=(4.2 * len(mats) + 0.8, 3.6), squeeze=False,
                             layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
    im = None
    for ax, (label, m) in zip(axes[0], mats):
        im = ax.imshow(m.T, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, origin="lower",
                       extent=(0.5, m.shape[0] + 0.5, -0.5, m.shape[1] - 0.5), interpolation="nearest")
        ax.set_title(f"{label} (largest value {m.max():.3f})", color=TEXT)
        ax.set_xlabel("epoch")
        ax.set_ylabel("latent dimension")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), label="KL (nats per image)", shrink=0.9)
    fig.suptitle(title, fontsize=10, color=TEXT)
    return save_figure(fig, path)


def plot_aggregate_posterior(
    runs: Sequence[tuple[str, torch.Tensor]], path: str | Path,
    title: str = "Aggregate posterior vs prior",
) -> Path:
    """Histogram of latent codes z ~ q(z|x) pooled over images and dimensions, one panel per run, against the N(0, 1) prior.

    Prior sampling only works if the codes the decoder was trained on look like
    draws from N(0, 1); this figure checks that for each model.
    """
    fig, axes = plt.subplots(1, len(runs), figsize=(3.8 * len(runs), 3.0), squeeze=False)
    grid = np.linspace(-4, 4, 400)
    prior = np.exp(-0.5 * grid**2) / math.sqrt(2 * math.pi)
    for i, (ax, (label, z)) in enumerate(zip(axes[0], runs)):
        values = z.flatten().numpy()
        lo, hi = np.quantile(values, [0.001, 0.999])
        lo, hi = min(lo, -4), max(hi, 4)
        ax.hist(values, bins=np.linspace(lo, hi, 80), density=True, color=SERIES_COLORS[i], alpha=0.85,
                label=f"codes z (std {values.std():.2f})")
        ax.plot(grid, prior, color=TEXT, linewidth=1.5, label="prior N(0, 1)")
        ax.set_title(label, color=TEXT)
        ax.set_xlabel("z (all dimensions pooled)")
        ax.legend(fontsize=7, loc="upper right")
    axes[0, 0].set_ylabel("density")
    fig.suptitle(title, fontsize=10, color=TEXT)
    fig.tight_layout()
    return save_figure(fig, path)


# =========================================================================== CLI: evaluate one checkpoint


def evaluate_checkpoint(checkpoint: str | Path, out_dir: str | Path, device: str = "auto",
                        include_test: bool = False, data_root: str | None = None) -> dict[str, Any]:
    """Metrics and the standard figures for one trained model. Returns the metrics."""
    dev = resolve_device(device)
    model, config = load_model(checkpoint, dev)
    root = data_root or config["data_root"]
    out = Path(out_dir) / config["run_name"]
    _, val_ds = get_train_val_datasets(root, config["val_size"], config["split_seed"], config["image_size"])

    report: dict[str, Any] = {"run_name": config["run_name"], "beta": config["beta"], "latent_dim": config["latent_dim"]}
    report["val"] = evaluate(model, val_ds, config["beta"], dev, config["batch_size"], config["seed"])
    if include_test:
        test_ds = get_test_dataset(root, config["image_size"])
        report["test"] = evaluate(model, test_ds, config["beta"], dev, config["batch_size"], config["seed"])
    for split in ("val", "test"):
        if split in report:
            m = report[split]
            print(f"[{config['run_name']}] {split}: recon {m['recon']:.2f}  KL {m['kl']:.2f}  "
                  f"-ELBO {m['neg_elbo']:.2f}  loss (beta={config['beta']:g}) {m['loss']:.2f}  "
                  f"active dims {m['active_dims']}/{config['latent_dim']}  (nats per image)")

    images, labels = val_ds.tensors
    picks = one_per_class(labels, per_class=2)
    x = images[picks]
    tag = f"{config['run_name']} (beta = {config['beta']:g}, d = {config['latent_dim']})"
    plot_image_rows([("original", x), ("reconstruction", reconstruct(model, x))], out / "reconstructions.png",
                    title=f"Validation reconstructions, {tag}", nrow=10)
    plot_image_panels([(tag, prior_samples(model, 64))], out / "prior_samples.png")
    plot_kl_per_dim([(config["run_name"], report["val"]["kl_per_dim"])], out / "kl_per_dim.png")

    mu, _, lab = encode_dataset(model, val_ds, dev)
    if config["latent_dim"] in (2, 3):
        plot_latent_scatter(mu, lab, out / "latent_scatter.png", title=f"Posterior means, {tag}")
    else:
        kl = np.asarray(report["val"]["kl_per_dim"])
        top = [int(j) for j in np.argsort(kl)[::-1][:min(5, len(kl))]]
        plot_traversals(model, torch.zeros(config["latent_dim"]), top, torch.linspace(-3, 3, 9),
                        out / "traversals.png", kl_per_dim=kl.tolist(),
                        title=f"Traversals from z = 0 of the {len(top)} highest-KL dims, {tag}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[{config['run_name']}] wrote figures and metrics.json to {out}/")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one trained VAE checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="e.g. checkpoints/baseline.pt")
    parser.add_argument("--out", default="results/eval", help="figures go to <out>/<run_name>/")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--test", action="store_true", help="also report test-set numbers (final numbers only)")
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.out, args.device, args.test)


if __name__ == "__main__":
    main()
