"""Required test 3: with the same seed, two runs give the same first-epoch loss.

Uses the real training code (set_seed, make_loader, VAE, Adam, run_epoch) on a
small synthetic dataset on the CPU, so the test needs no download and runs in
seconds. The same check on real data is described in guidelines_to_run_and_test.md.
"""

import unittest

import torch
from torch.utils.data import TensorDataset

from src.data import make_loader
from src.model import VAE
from src.train import run_epoch, set_seed


def first_epoch_loss(seed: int) -> float:
    # Fixed synthetic "images" in [0, 1]; their own generator keeps them identical across runs.
    data_gen = torch.Generator().manual_seed(0)
    images = torch.rand(256, 1, 28, 28, generator=data_gen)
    labels = torch.zeros(256, dtype=torch.long)
    loader = make_loader(TensorDataset(images, labels), batch_size=64, shuffle=True, seed=seed)

    set_seed(seed, deterministic=True)  # same order as in train(): seed, then build the model
    model = VAE(latent_dim=4, base_channels=8, hidden_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    metrics = run_epoch(model, loader, beta=1.0, device=torch.device("cpu"), optimizer=optimizer)
    return metrics["loss"]


class TestDeterminism(unittest.TestCase):
    def test_same_seed_gives_same_first_epoch_loss(self):
        first = first_epoch_loss(1022)
        second = first_epoch_loss(1022)
        self.assertEqual(first, second)  # exactly equal, not just close

    def test_different_seed_gives_different_first_epoch_loss(self):
        # Guards against a vacuous pass (e.g. the seed being ignored).
        self.assertNotEqual(first_epoch_loss(1022), first_epoch_loss(1023))


if __name__ == "__main__":
    unittest.main()
