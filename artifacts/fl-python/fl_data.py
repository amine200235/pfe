"""
Synthetic Non-IID data generation for heterogeneous FL clients.

Uses Dirichlet(α=0.3) to assign skewed class distributions per client.
Generates 32×32 grayscale 'chest X-ray-like' images for binary classification
(Normal vs Pneumonia).

Tier-based sample sizes:
  S → 200, A → 100, B → 75, C → 50, D → 20
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple

IMG_SIZE = 32

TIER_SAMPLES = {"S": 200, "A": 100, "B": 75, "C": 50, "D": 20}


def _make_normal_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    """Uniform-field 'normal' chest X-rays with light noise."""
    base  = torch.from_numpy(rng.uniform(0.25, 0.55, (n, 1, IMG_SIZE, IMG_SIZE))).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.08
    return (base + noise).clamp(0.0, 1.0)


def _make_pneumonia_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    """Images with bright consolidation patches simulating lobar infiltrate."""
    base  = torch.from_numpy(rng.uniform(0.30, 0.60, (n, 1, IMG_SIZE, IMG_SIZE))).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.10
    imgs  = (base + noise).clamp(0.0, 1.0)
    for i in range(n):
        px = int(rng.integers(4, IMG_SIZE - 12))
        py = int(rng.integers(4, IMG_SIZE - 12))
        ph = int(rng.integers(6, 12))
        pw = int(rng.integers(6, 12))
        imgs[i, 0, px:px + ph, py:py + pw] += float(rng.uniform(0.3, 0.6))
    return imgs.clamp(0.0, 1.0)


def generate_client_data(
    client_idx: int,
    tier: str,
    round_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Generate Non-IID synthetic data for a single FL client.

    Returns:
        images        (N, 1, 32, 32) float tensor
        labels        (N,) long tensor
        pneumonia_frac fraction of pneumonia samples
        n_samples     total samples
    """
    n_samples = TIER_SAMPLES.get(tier, 50)
    seed = round_seed * 1000 + client_idx * 7 + 13
    rng  = np.random.default_rng(seed)

    props       = rng.dirichlet([0.3, 0.3])
    n_pneumonia = max(1, int(n_samples * props[1]))
    n_normal    = n_samples - n_pneumonia

    imgs_n = _make_normal_images(n_normal, rng)
    imgs_p = _make_pneumonia_images(n_pneumonia, rng)

    images = torch.cat([imgs_n, imgs_p], dim=0)
    labels = torch.cat([
        torch.zeros(n_normal,    dtype=torch.long),
        torch.ones(n_pneumonia,  dtype=torch.long),
    ])
    idx    = torch.randperm(len(labels))
    return images[idx], labels[idx], props[1], n_samples


def get_dataloader(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=batch_size, shuffle=shuffle, drop_last=False,
    )
