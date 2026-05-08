"""
Non-IID data distribution for heterogeneous FL clients.

Loads the Chest X-ray Pneumonia dataset (JPEG images) from disk and applies
Dirichlet(α=0.3) partitioning to create class-skewed per-client training splits.

Falls back to synthetic 32×32 generation when the dataset directory is absent
so the service starts cleanly without the archive volume.

Environment variable:
  CHEST_XRAY_DIR  — path to the chest_xray root containing train/NORMAL and
                    train/PNEUMONIA sub-directories.
                    Defaults to /data/chest_xray (Docker volume mount point).
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

IMG_SIZE = 32
N_CLIENTS = 8
DIRICHLET_ALPHA = 0.3

# All 8 client indices used by config.py (extracted from "client_N")
CLIENT_IDS = [1, 2, 3, 4, 5, 6, 7, 8]

TIER_SAMPLES = {"S": 200, "A": 100, "B": 75, "C": 50, "D": 20}


# ─────────────────────────────────────────────────────────────────────────────
# Dataset discovery (cached for the process lifetime)
# ─────────────────────────────────────────────────────────────────────────────

def _data_root() -> Path:
    return Path(os.environ.get("CHEST_XRAY_DIR", "/data/chest_xray"))


@lru_cache(maxsize=1)
def _load_train_paths() -> Tuple[list, list]:
    """
    Scan the training directory and return (paths, labels).
    label 0 = NORMAL, label 1 = PNEUMONIA.
    Cached after first call so the directory is only scanned once.
    """
    root = _data_root() / "train"
    if not root.exists():
        logger.warning(
            "Chest X-ray dataset not found at '%s' — using synthetic fallback", root
        )
        return [], []

    paths: list = []
    labels: list = []
    for label_idx, cls_name in enumerate(["NORMAL", "PNEUMONIA"]):
        cls_dir = root / cls_name
        if not cls_dir.exists():
            logger.warning("Missing class directory: %s", cls_dir)
            continue
        for p in sorted(cls_dir.iterdir()):
            # Skip macOS resource-fork sidecar files
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("._"):
                paths.append(p)
                labels.append(label_idx)

    n_normal    = sum(1 for l in labels if l == 0)
    n_pneumonia = sum(1 for l in labels if l == 1)
    logger.info(
        "Dataset: %d training images  (%d NORMAL, %d PNEUMONIA)",
        len(paths), n_normal, n_pneumonia,
    )
    return paths, labels


@lru_cache(maxsize=1)
def _dirichlet_partitions() -> dict:
    """
    Partition training-image indices across CLIENT_IDS via Dirichlet(α=0.3).
    Returns {client_id: [index, …]}.  Fixed seed 42 → reproducible splits.
    """
    paths, labels = _load_train_paths()
    if not paths:
        return {}

    labels_arr = np.array(labels)
    rng = np.random.default_rng(42)

    client_indices: dict = {cid: [] for cid in CLIENT_IDS}

    for cls in range(2):
        cls_idx = np.where(labels_arr == cls)[0].copy()
        rng.shuffle(cls_idx)

        props = rng.dirichlet(np.full(N_CLIENTS, DIRICHLET_ALPHA))
        cursor = 0
        for i, cid in enumerate(CLIENT_IDS):
            if i == N_CLIENTS - 1:
                assigned = cls_idx[cursor:].tolist()
            else:
                n = max(1, int(round(props[i] * len(cls_idx))))
                assigned = cls_idx[cursor: cursor + n].tolist()
                cursor += n
            client_indices[cid].extend(assigned)

    logger.info(
        "Dirichlet partitions: %s",
        {cid: len(v) for cid, v in client_indices.items()},
    )
    return client_indices


def _load_image_tensor(path: Path) -> torch.Tensor:
    """Load a JPEG as a normalised (1, IMG_SIZE, IMG_SIZE) float tensor."""
    from PIL import Image  # lazy import — not imported at module level

    img = Image.open(path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)


@lru_cache(maxsize=1)
def _load_test_paths() -> Tuple[list, list]:
    """
    Load test-split image paths and labels (0=NORMAL, 1=PNEUMONIA).
    Falls back to empty lists when the test directory is absent.
    """
    root = _data_root() / "test"
    if not root.exists():
        return [], []
    paths: list = []
    labels: list = []
    for label_idx, cls_name in enumerate(["NORMAL", "PNEUMONIA"]):
        cls_dir = root / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png") and not p.name.startswith("._"):
                paths.append(p)
                labels.append(label_idx)
    logger.info("Test set: %d images (%d NORMAL, %d PNEUMONIA)",
                len(paths),
                sum(1 for l in labels if l == 0),
                sum(1 for l in labels if l == 1))
    return paths, labels


def generate_test_batch(
    n: int = 200,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return a balanced random sample from the real test split for global evaluation.
    Falls back to a synthetic batch when the test directory is absent.
    """
    paths, labels = _load_test_paths()
    if not paths:
        # Synthetic fallback: balanced 50/50 batch
        rng = np.random.default_rng(seed)
        half = n // 2
        imgs = torch.cat([
            _make_normal_images(half, rng),
            _make_pneumonia_images(half, rng),
        ])
        lbls = torch.cat([torch.zeros(half, dtype=torch.long),
                          torch.ones(half, dtype=torch.long)])
        return imgs, lbls

    labels_arr = np.array(labels)
    rng = np.random.default_rng(seed)

    # Balance: equal samples from each class
    per_class = min(n // 2, sum(labels_arr == 0), sum(labels_arr == 1))
    normal_idx    = np.where(labels_arr == 0)[0]
    pneumonia_idx = np.where(labels_arr == 1)[0]
    chosen = np.concatenate([
        rng.choice(normal_idx,    per_class, replace=False),
        rng.choice(pneumonia_idx, per_class, replace=False),
    ])
    rng.shuffle(chosen)

    images = torch.stack([_load_image_tensor(paths[i]) for i in chosen])
    lbls   = torch.tensor([labels[i] for i in chosen], dtype=torch.long)
    return images, lbls


def using_real_data() -> bool:
    """Return True when the archive dataset is mounted and available."""
    paths, _ = _load_train_paths()
    return len(paths) > 0


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic fallback (used when archive is absent)
# ─────────────────────────────────────────────────────────────────────────────

def _make_normal_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    base  = torch.from_numpy(rng.uniform(0.25, 0.55, (n, 1, IMG_SIZE, IMG_SIZE))).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.08
    return (base + noise).clamp(0.0, 1.0)


def _make_pneumonia_images(n: int, rng: np.random.Generator) -> torch.Tensor:
    base  = torch.from_numpy(rng.uniform(0.30, 0.60, (n, 1, IMG_SIZE, IMG_SIZE))).float()
    noise = torch.randn(n, 1, IMG_SIZE, IMG_SIZE) * 0.10
    imgs  = (base + noise).clamp(0.0, 1.0)
    for i in range(n):
        px = int(rng.integers(4, IMG_SIZE - 12))
        py = int(rng.integers(4, IMG_SIZE - 12))
        ph = int(rng.integers(6, 12))
        pw = int(rng.integers(6, 12))
        imgs[i, 0, px: px + ph, py: py + pw] += float(rng.uniform(0.3, 0.6))
    return imgs.clamp(0.0, 1.0)


def _synthetic_client_data(
    client_idx: int, tier: str, round_seed: int
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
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
    idx = torch.randperm(len(labels))
    return images[idx], labels[idx], float(props[1]), n_samples


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_client_data(
    client_idx: int,
    tier: str,
    round_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """
    Return a mini-batch of chest X-ray images for a single FL client.

    When the dataset is mounted, each client draws from its Dirichlet-partitioned
    slice of the training set, shuffled deterministically per round.  Falls back
    to synthetic generation when the archive is absent.

    Returns:
        images        (N, 1, 32, 32) float tensor
        labels        (N,) long tensor   0=NORMAL  1=PNEUMONIA
        pneumonia_frac fraction of pneumonia samples in this batch
        n_samples     number of samples returned
    """
    partitions = _dirichlet_partitions()

    if not partitions or client_idx not in partitions or not partitions[client_idx]:
        return _synthetic_client_data(client_idx, tier, round_seed)

    all_paths, all_labels = _load_train_paths()
    client_pool = partitions[client_idx]

    # Deterministic per-round shuffle
    rng = np.random.default_rng(round_seed * 1000 + client_idx * 7 + 13)
    shuffled = client_pool.copy()
    rng.shuffle(shuffled)

    n_samples = min(TIER_SAMPLES.get(tier, 50), len(shuffled))
    selected  = shuffled[:n_samples]

    images = torch.stack([_load_image_tensor(all_paths[i]) for i in selected])
    labels = torch.tensor([all_labels[i] for i in selected], dtype=torch.long)
    pneumonia_frac = float(labels.float().mean().item())

    return images, labels, pneumonia_frac, n_samples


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
