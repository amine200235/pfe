"""
Synthetic Non-IID data generation for federated learning simulation.
Simulates a chest X-ray binary classification dataset using the
Dirichlet(α=0.3) distribution to create heterogeneous class distributions
across hospital clients — as specified in the project design.
"""

import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple

IMG_SIZE = 32   # 32×32 grayscale (reduced from 160 for CPU speed)
NUM_CLASSES = 2  # 0=Normal, 1=Pneumonia


def _make_normal_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    """Generate synthetic 'normal' chest X-ray tensors (uniform lung fields)."""
    base = torch.from_numpy(
        rng.uniform(0.25, 0.55, (n, 1, IMG_SIZE, IMG_SIZE))
    ).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.08
    return (base + noise).clamp(0.0, 1.0)


def _make_pneumonia_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    """
    Generate synthetic 'pneumonia' chest X-ray tensors.
    Adds bright consolidation patches to simulate lobar infiltrates.
    """
    base = torch.from_numpy(
        rng.uniform(0.30, 0.60, (n, 1, IMG_SIZE, IMG_SIZE))
    ).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.10
    imgs = (base + noise).clamp(0.0, 1.0)
    for i in range(n):
        px = int(rng.integers(4, IMG_SIZE - 12))
        py = int(rng.integers(4, IMG_SIZE - 12))
        patch_h = int(rng.integers(6, 12))
        patch_w = int(rng.integers(6, 12))
        imgs[i, 0, px:px + patch_h, py:py + patch_w] += float(rng.uniform(0.3, 0.6))
    return imgs.clamp(0.0, 1.0)


def generate_client_data(
    client_idx: int,
    tier: str,
    round_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Generate Non-IID synthetic data for a single FL client.

    Uses Dirichlet(α=0.3) to determine the class balance.
    Tier-based sample counts: A→100, B→75, C→50.

    Returns:
        images:        (N, 1, 32, 32) float tensor
        labels:        (N,) long tensor
        pneumonia_frac: fraction of pneumonia samples (for reporting)
        n_samples:     total number of samples
    """
    tier_samples = {"A": 100, "B": 75, "C": 50}
    n_samples = tier_samples.get(tier, 50)

    seed = round_seed * 1000 + client_idx * 7 + 13
    rng = np.random.default_rng(seed)

    # Non-IID class split via Dirichlet
    alpha = 0.3
    props = rng.dirichlet([alpha, alpha])
    n_pneumonia = max(1, int(n_samples * props[1]))
    n_normal = n_samples - n_pneumonia

    imgs_normal = _make_normal_images(n_normal, rng)
    imgs_pneumonia = _make_pneumonia_images(n_pneumonia, rng)

    images = torch.cat([imgs_normal, imgs_pneumonia], dim=0)
    labels = torch.cat([
        torch.zeros(n_normal, dtype=torch.long),
        torch.ones(n_pneumonia, dtype=torch.long),
    ])

    # Shuffle
    idx = torch.randperm(len(labels))
    return images[idx], labels[idx], props[1], n_samples


def get_dataloader(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    """Wrap tensors into a shuffled DataLoader."""
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)
