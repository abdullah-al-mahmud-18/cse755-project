"""Required test 1: the KL term is exactly zero when mu = 0 and log sigma^2 = 0."""

import unittest

import torch

from src.loss import kl_divergence, kl_per_dimension, vae_loss


class TestKLZeroAtPrior(unittest.TestCase):
    def test_kl_is_exactly_zero_when_posterior_equals_prior(self):
        for latent_dim in (2, 16):
            with self.subTest(latent_dim=latent_dim):
                mu = torch.zeros(8, latent_dim)
                logvar = torch.zeros(8, latent_dim)
                # Exact equality, not approximate: 0.5 * (0 + e^0 - 0 - 1) == 0 in floating point.
                self.assertTrue(torch.equal(kl_per_dimension(mu, logvar), torch.zeros(8, latent_dim)))
                self.assertTrue(torch.equal(kl_divergence(mu, logvar), torch.zeros(8)))

    def test_kl_term_of_full_loss_is_exactly_zero(self):
        mu = torch.zeros(4, 16)
        logvar = torch.zeros(4, 16)
        logits = torch.zeros(4, 1, 28, 28)
        x = torch.rand(4, 1, 28, 28)
        losses = vae_loss(logits, x, mu, logvar, beta=8.0)
        self.assertEqual(losses.kl.item(), 0.0)
        self.assertTrue(torch.equal(losses.kl_per_dim, torch.zeros(16)))
        # With KL = 0 the total loss is the reconstruction term alone, whatever beta is.
        self.assertEqual(losses.total.item(), losses.recon.item())

    def test_kl_is_positive_away_from_prior(self):
        # Complements the exact-zero test: any other posterior has KL > 0.
        self.assertGreater(kl_divergence(torch.full((1, 3), 0.5), torch.zeros(1, 3)).item(), 0.0)
        self.assertGreater(kl_divergence(torch.zeros(1, 3), torch.full((1, 3), -1.0)).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
