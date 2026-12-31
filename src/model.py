"""Convolutional VAE (Phase 5).

Encoder: image -> (mu, logvar) of a diagonal Gaussian q(z|x)   [derivation §1.2, §8]
Reparameterisation: z = mu + sigma * eps, eps ~ N(0, I)          [derivation §7]
Decoder: z -> one Bernoulli logit per pixel (no final sigmoid)   [derivation §4.2]

Shapes for the default 28x28 input with base_channels = c:
    encoder: (B,1,28,28) -conv-> (B,c,14,14) -conv-> (B,2c,7,7) -> flatten -> 256 -> mu, logvar (B,d)
    decoder: (B,d) -> 256 -> (B,2c,7,7) -deconv-> (B,c,14,14) -deconv-> (B,1,28,28) logits

Sanity check:

    uv run python -m src.model
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn


def _downsampled_size(size: int, n_layers: int = 2) -> int:
    """Spatial size after `n_layers` convs with kernel 3, stride 2, padding 1 (each gives ceil(size / 2))."""
    for _ in range(n_layers):
        size = (size - 1) // 2 + 1
    return size


class Encoder(nn.Module):
    """Maps an image to the mean and log-variance of q(z|x)."""

    def __init__(self, latent_dim: int, image_size: int = 28, base_channels: int = 32, hidden_dim: int = 256):
        super().__init__()
        c = base_channels
        feat = _downsampled_size(image_size)
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, 2 * c, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * c * feat * feat, hidden_dim),
            nn.ReLU(),
        )
        # Two linear heads with no activation: mu and logvar may be any real number.
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Maps a latent code to one Bernoulli logit per pixel."""

    def __init__(self, latent_dim: int, image_size: int = 28, base_channels: int = 32, hidden_dim: int = 256):
        super().__init__()
        c = base_channels
        self.image_size = image_size
        self.feat = _downsampled_size(image_size)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2 * c * self.feat * self.feat),
            nn.ReLU(),
            nn.Unflatten(1, (2 * c, self.feat, self.feat)),
        )
        # Each transposed conv exactly doubles the spatial size: 7 -> 14 -> 28.
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(2 * c, c, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(c, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        logits = self.deconv(self.fc(z))
        # For sizes not divisible by 4 (e.g. 14 -> 4 -> 16) crop back to the input size.
        # For 28x28 this is a no-op.
        return logits[..., : self.image_size, : self.image_size]


class VAEOutput(NamedTuple):
    logits: torch.Tensor  # (B, 1, H, W) decoder logits, one per pixel
    mu: torch.Tensor  # (B, d) posterior means
    logvar: torch.Tensor  # (B, d) posterior log-variances, log sigma^2
    z: torch.Tensor  # (B, d) reparameterised sample that was decoded


class VAE(nn.Module):
    def __init__(self, latent_dim: int, image_size: int = 28, base_channels: int = 32, hidden_dim: int = 256):
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.encoder = Encoder(latent_dim, image_size, base_channels, hidden_dim)
        self.decoder = Decoder(latent_dim, image_size, base_channels, hidden_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B,1,H,W) in [0,1] -> (mu, logvar), each (B, d)."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z (B, d) -> logits (B,1,H,W). Apply torch.sigmoid for pixel probabilities."""
        return self.decoder(z)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """z = mu + sigma * eps with sigma = exp(logvar / 2) and eps ~ N(0, I).

        The randomness lives in eps, which does not depend on the encoder, so
        gradients flow from z back into mu and logvar (derivation §7).
        `generator` optionally fixes eps (used for a stable validation estimate).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)
        return mu + std * eps

    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> VAEOutput:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, generator)
        return VAEOutput(self.decode(z), mu, logvar, z)

    @torch.no_grad()
    def sample(
        self, n: int, device: torch.device | str | None = None, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Draw z ~ N(0, I) from the prior and decode: (n,1,H,W) pixel probabilities in [0, 1]."""
        device = device if device is not None else next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, generator=generator, device=device)
        return torch.sigmoid(self.decode(z))

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction through the posterior mean: (B,1,H,W) probabilities."""
        mu, _ = self.encode(x)
        return torch.sigmoid(self.decode(mu))


def main() -> None:
    """Forward one random batch and print every shape (no data download needed)."""
    torch.manual_seed(0)
    for latent_dim in (2, 16):
        model = VAE(latent_dim=latent_dim)
        n_params = sum(p.numel() for p in model.parameters())
        x = torch.rand(8, 1, 28, 28)
        out = model(x)
        print(f"latent_dim={latent_dim} ({n_params:,} parameters)")
        print(f"  x {tuple(x.shape)} -> mu {tuple(out.mu.shape)}, logvar {tuple(out.logvar.shape)}, "
              f"z {tuple(out.z.shape)} -> logits {tuple(out.logits.shape)}")
        print(f"  sample(4) -> {tuple(model.sample(4).shape)}, reconstruct -> {tuple(model.reconstruct(x).shape)}")


if __name__ == "__main__":
    main()
