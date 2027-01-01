"""Extra tests for the evaluation utilities in src/eval.py (no download, CPU only)."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from src.eval import (_gaussian_log_density, active_units, importance_sampled_log_likelihood, interpolation_latents,
                      one_per_class, traversal_latents, write_table)
from src.model import VAE


class TestLatentHelpers(unittest.TestCase):
    def test_traversal_changes_only_one_dimension(self):
        z_base = torch.randn(6)
        values = torch.linspace(-3, 3, 7)
        z = traversal_latents(z_base, dim=2, values=values)
        self.assertEqual(z.shape, (7, 6))
        self.assertTrue(torch.equal(z[:, 2], values))
        others = [j for j in range(6) if j != 2]
        self.assertTrue(torch.equal(z[:, others], z_base[others].expand(7, -1)))

    def test_interpolation_hits_both_endpoints(self):
        z_a, z_b = torch.randn(4), torch.randn(4)
        z = interpolation_latents(z_a, z_b, steps=5)
        self.assertEqual(z.shape, (5, 4))
        self.assertTrue(torch.allclose(z[0], z_a))
        self.assertTrue(torch.allclose(z[-1], z_b))
        self.assertTrue(torch.allclose(z[2], (z_a + z_b) / 2))

    def test_one_per_class_picks_the_first_image_of_each_class(self):
        labels = torch.tensor([3, 0, 1, 0, 2, 4, 5, 6, 7, 8, 9, 1])
        picks = one_per_class(labels)
        self.assertEqual(labels[picks].tolist(), list(range(10)))
        self.assertEqual(picks[0].item(), 1)  # the first 0 is at index 1

    def test_active_units_is_zero_for_a_constant_encoder(self):
        n_active, activity = active_units(torch.full((100, 5), 0.3))
        self.assertEqual(n_active, 0)
        self.assertTrue(torch.all(activity == 0))
        n_active, _ = active_units(torch.cat([torch.randn(100, 2), torch.zeros(100, 3)], dim=1))
        self.assertEqual(n_active, 2)


class TestImportanceSampling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = VAE(latent_dim=3, base_channels=4, hidden_dim=16)
        images = torch.rand(20, 1, 28, 28, generator=torch.Generator().manual_seed(1))
        self.data = TensorDataset(images, torch.zeros(20, dtype=torch.long))

    def test_gaussian_log_density_matches_torch_distributions(self):
        z, mu, logvar = torch.randn(8, 3), torch.randn(8, 3), torch.randn(8, 3)
        expected = torch.distributions.Normal(mu, torch.exp(0.5 * logvar)).log_prob(z).sum(dim=-1)
        self.assertTrue(torch.allclose(_gaussian_log_density(z, mu, logvar), expected, atol=1e-5))

    def test_estimate_is_never_looser_than_the_elbo(self):
        # log-mean-exp >= mean for the same samples, so the IS NLL can never exceed the MC negative ELBO.
        out = importance_sampled_log_likelihood(self.model, self.data, torch.device("cpu"), num_samples=16,
                                                batch_size=10)
        self.assertLessEqual(out["nll_is"], out["neg_elbo_mc"])

    def test_one_sample_equals_the_elbo(self):
        out = importance_sampled_log_likelihood(self.model, self.data, torch.device("cpu"), num_samples=1,
                                                batch_size=10)
        self.assertAlmostEqual(out["nll_is"], out["neg_elbo_mc"], places=3)


class TestWriteTable(unittest.TestCase):
    def test_writes_csv_and_markdown(self):
        rows = [{"name": "a", "x": 1.23456, "n": 3}, {"name": "b", "x": 2.0, "n": 16}]
        with tempfile.TemporaryDirectory() as tmp:
            stem = Path(tmp) / "table"
            write_table(rows, [("name", "run", ""), ("x", "value", ".2f"), ("n", "count", ".2f")], stem)
            csv_lines = stem.with_suffix(".csv").read_text().splitlines()
            md_lines = stem.with_suffix(".md").read_text().splitlines()
        self.assertEqual(csv_lines[0], "run,value,count")
        self.assertEqual(csv_lines[1], "a,1.23456,3")  # full precision in the CSV
        self.assertEqual(md_lines[2], "| a | 1.23 | 3 |")  # rounded in Markdown; counts stay integers
        self.assertEqual(len(md_lines), 4)


if __name__ == "__main__":
    unittest.main()
