"""beta-VAE loss (Phase 6). Every equation is derived in docs/derivation.md.

Conventions (derivation §9):
  * the reconstruction term is summed over pixels and the KL term over latent
    dimensions, i.e. both are per-image quantities;
  * both are then averaged over the batch;
  * all values are in nats per image.

Training objective (derivation §3):  loss = recon + beta * KL
Reported, beta-independent quantity: neg_elbo = recon + KL
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class VAELoss:
    total: torch.Tensor  # scalar: recon + beta * kl, the value we minimise
    recon: torch.Tensor  # scalar: mean over batch of -log p(x|z), summed over pixels
    kl: torch.Tensor  # scalar: mean over batch of KL(q(z|x) || p(z)), summed over dims
    neg_elbo: torch.Tensor  # scalar: recon + kl (beta = 1), comparable across beta values
    kl_per_dim: torch.Tensor  # (d,): mean over batch of each dimension's KL; sums to kl


def reconstruction_loss(logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """-log p(x|z) for a Bernoulli decoder, per image: shape (B,).

    BCE computed from logits, softplus(l) - x * l, which stays finite when the
    sigmoid saturates (derivation §4.2). reduction="none" followed by a sum over
    all pixel dimensions; the default reduction="mean" would also divide by the
    784 pixels and silently turn beta into 784 * beta (derivation §9).
    """
    if logits.shape != x.shape:
        raise ValueError(f"logits {tuple(logits.shape)} and x {tuple(x.shape)} must have the same shape")
    bce = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    return bce.flatten(start_dim=1).sum(dim=1)


def kl_per_dimension(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Closed-form KL(N(mu, sigma^2) || N(0, 1)) for every image and dimension: shape (B, d).

    KL_j = 0.5 * (mu_j^2 + sigma_j^2 - log sigma_j^2 - 1) with sigma_j^2 = exp(logvar_j)
    (derivation §5.2, §6). Exactly 0 when mu = 0 and logvar = 0.
    """
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || p(z)) per image: the per-dimension KL summed over d, shape (B,) (derivation §5.3)."""
    return kl_per_dimension(mu, logvar).sum(dim=1)


def vae_loss(
    logits: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> VAELoss:
    """Batch loss: per-image terms averaged over the batch (derivation §9).

    logits, x: (B, 1, H, W); x must contain values in [0, 1].
    mu, logvar: (B, d).
    """
    recon = reconstruction_loss(logits, x).mean()  # sum over pixels, then mean over batch
    kl_dims = kl_per_dimension(mu, logvar)  # (B, d)
    kl = kl_dims.sum(dim=1).mean()  # sum over dims, then mean over batch
    return VAELoss(
        total=recon + beta * kl,
        recon=recon,
        kl=kl,
        neg_elbo=recon + kl,
        kl_per_dim=kl_dims.mean(dim=0),  # mean over batch only: one value per dimension
    )
