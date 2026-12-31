"""Extra test (not one of the three required): the train/validation split is reproducible.

Works on index permutations only, so no dataset download is needed.
"""

import unittest

import torch

from src.data import split_indices


class TestDataSplit(unittest.TestCase):
    def test_split_sizes_and_disjointness(self):
        train_idx, val_idx = split_indices(60000, 5000, seed=1022)
        self.assertEqual(len(train_idx), 55000)
        self.assertEqual(len(val_idx), 5000)
        combined = torch.cat([train_idx, val_idx])
        # Every index used exactly once: the two parts are disjoint and cover all 60k images.
        self.assertTrue(torch.equal(combined.sort().values, torch.arange(60000)))

    def test_same_seed_gives_identical_split(self):
        a = split_indices(60000, 5000, seed=1022)
        b = split_indices(60000, 5000, seed=1022)
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_split_ignores_global_random_state(self):
        torch.manual_seed(1)
        a = split_indices(60000, 5000, seed=1022)
        torch.manual_seed(2)
        b = split_indices(60000, 5000, seed=1022)
        self.assertTrue(torch.equal(a[1], b[1]))

    def test_different_seed_gives_different_split(self):
        a = split_indices(60000, 5000, seed=1022)
        b = split_indices(60000, 5000, seed=1023)
        self.assertFalse(torch.equal(a[1], b[1]))


if __name__ == "__main__":
    unittest.main()
