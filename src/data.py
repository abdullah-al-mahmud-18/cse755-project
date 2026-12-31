"""Fashion-MNIST data pipeline (Phase 4).

Images are loaded with torchvision, converted to float tensors in [0, 1] and
kept in memory (60k + 10k images at 28x28 is about 200 MB). The official
60,000-image training set is split into 55,000 training and 5,000 validation
images with a seeded permutation, so the split is identical on every machine
and every run. The test set is loaded by a separate function and is only meant
for the final numbers in the report.

Sanity check (downloads the data on first use):

    uv run python -m src.data
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

FASHION_MNIST_CLASSES = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)
NATIVE_IMAGE_SIZE = 28


def split_indices(n_total: int, val_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (train_indices, val_indices): a seeded random split of range(n_total).

    A private torch.Generator is used, so the split depends only on `seed` and
    never on (or changes) the global random state.
    """
    if not 0 < val_size < n_total:
        raise ValueError(f"val_size must be in (0, {n_total}), got {val_size}")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n_total, generator=generator)
    return permutation[val_size:], permutation[:val_size]


def _to_tensors(dataset: datasets.FashionMNIST, image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a torchvision Fashion-MNIST dataset into (images, labels) tensors.

    images: float32, shape (N, 1, image_size, image_size), values in [0, 1]
    labels: int64, shape (N,)
    """
    # uint8 in {0, ..., 255} -> float in [0, 1]; identical to transforms.ToTensor().
    images = dataset.data.unsqueeze(1).float().div_(255.0)
    if image_size != NATIVE_IMAGE_SIZE:
        # Average-pool style resize, e.g. 28x28 -> 14x14 averages each 2x2 block.
        images = F.interpolate(images, size=(image_size, image_size), mode="area")
    labels = dataset.targets.clone().long()

    # The Bernoulli likelihood (BCE) is only valid for targets in [0, 1].
    lo, hi = images.min().item(), images.max().item()
    if lo < 0.0 or hi > 1.0:
        raise ValueError(f"pixel values must lie in [0, 1], got [{lo}, {hi}]")
    return images, labels


def load_fashion_mnist(root: str, train: bool, image_size: int = NATIVE_IMAGE_SIZE) -> TensorDataset:
    """Download (if needed) and load one official Fashion-MNIST split as a TensorDataset."""
    dataset = datasets.FashionMNIST(root=root, train=train, download=True)
    return TensorDataset(*_to_tensors(dataset, image_size))


def get_train_val_datasets(
    root: str,
    val_size: int = 5000,
    split_seed: int = 1022,
    image_size: int = NATIVE_IMAGE_SIZE,
) -> tuple[TensorDataset, TensorDataset]:
    """Split the official training set into (train, validation) TensorDatasets."""
    images, labels = load_fashion_mnist(root, train=True, image_size=image_size).tensors
    train_idx, val_idx = split_indices(len(images), val_size, split_seed)
    return (
        TensorDataset(images[train_idx], labels[train_idx]),
        TensorDataset(images[val_idx], labels[val_idx]),
    )


def get_test_dataset(root: str, image_size: int = NATIVE_IMAGE_SIZE) -> TensorDataset:
    """The official 10,000-image test set. Use only for the final report numbers."""
    return load_fashion_mnist(root, train=False, image_size=image_size)


def take_subset(dataset: TensorDataset, n: int | None) -> TensorDataset:
    """First `n` examples of a dataset (all of them if n is None or too large).

    The train/val datasets are already in a random (seeded) order, so the first
    n examples are a random sample. Used by --quick mode.
    """
    if n is None or n >= len(dataset):
        return dataset
    return TensorDataset(*(t[:n] for t in dataset.tensors))


def make_loader(
    dataset: TensorDataset,
    batch_size: int,
    shuffle: bool,
    seed: int | None = None,
    pin_memory: bool = False,
) -> DataLoader:
    """DataLoader over an in-memory dataset.

    When shuffling, a private generator seeded with `seed` fixes the order of
    every epoch, so two runs with the same seed see the same batches.
    """
    generator = None
    if shuffle:
        if seed is None:
            raise ValueError("a seed is required when shuffle=True (reproducibility)")
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,  # data is already in memory; worker processes would only add overhead
        pin_memory=pin_memory,
        drop_last=False,
    )


def _describe(name: str, dataset: TensorDataset) -> None:
    images, labels = dataset.tensors
    counts = torch.bincount(labels, minlength=len(FASHION_MNIST_CLASSES)).tolist()
    print(f"[{name}] {len(dataset)} images")
    print(f"  images: shape {tuple(images.shape)}, dtype {images.dtype}, "
          f"min {images.min().item():.3f}, max {images.max().item():.3f}, mean {images.mean().item():.4f}")
    print(f"  labels: shape {tuple(labels.shape)}, dtype {labels.dtype}")
    print("  class counts: " + ", ".join(f"{c}={n}" for c, n in zip(FASHION_MNIST_CLASSES, counts)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity-check the Fashion-MNIST data pipeline.")
    parser.add_argument("--root", default="data", help="dataset folder (gitignored)")
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=1022)
    parser.add_argument("--image-size", type=int, default=NATIVE_IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--include-test", action="store_true", help="also describe the test set")
    args = parser.parse_args()

    train_ds, val_ds = get_train_val_datasets(args.root, args.val_size, args.split_seed, args.image_size)
    _describe("train", train_ds)
    _describe("val", val_ds)
    if args.include_test:
        _describe("test", get_test_dataset(args.root, args.image_size))

    # The split must be identical every time it is recomputed with the same seed.
    first = split_indices(len(train_ds) + len(val_ds), args.val_size, args.split_seed)
    second = split_indices(len(train_ds) + len(val_ds), args.val_size, args.split_seed)
    same = torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    print(f"split reproducible with seed {args.split_seed}: {same}")
    print(f"  first 10 validation indices: {first[1][:10].tolist()}")

    loader = make_loader(train_ds, args.batch_size, shuffle=True, seed=args.split_seed)
    x, y = next(iter(loader))
    print(f"one training batch: x {tuple(x.shape)}, y {tuple(y.shape)}; {len(loader)} batches per epoch")


if __name__ == "__main__":
    main()
