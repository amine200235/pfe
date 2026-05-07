from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

logger = logging.getLogger(__name__)

try:
    import pydicom
    _HAS_PYDICOM = True
except ImportError:
    _HAS_PYDICOM = False


@dataclass(frozen=True)
class _Sample:
    path: Path
    label: int


class _BaseXRayDataset(Dataset):
    def __init__(self, samples: List[_Sample], transform: Optional[Callable] = None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> Image.Image:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = self._load_image(sample.path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label

    @property
    def labels(self) -> np.ndarray:
        return np.fromiter((s.label for s in self.samples), dtype=np.int64)


class RSNADataset(_BaseXRayDataset):
    def __init__(self, root: Path, transform: Optional[Callable] = None) -> None:
        if not _HAS_PYDICOM:
            raise RuntimeError("pydicom is required to load the RSNA dataset.")

        labels_csv = root / "stage_2_train_labels.csv"
        images_dir = root / "stage_2_train_images"
        if not labels_csv.is_file() or not images_dir.is_dir():
            raise FileNotFoundError(f"RSNA dataset not found under {root}.")

        df = pd.read_csv(labels_csv)
        df = df[["patientId", "Target"]].drop_duplicates(subset="patientId")

        samples: List[_Sample] = []
        for _, row in df.iterrows():
            dicom_path = images_dir / f"{row['patientId']}.dcm"
            if dicom_path.is_file():
                samples.append(_Sample(path=dicom_path, label=int(row["Target"])))

        if not samples:
            raise RuntimeError(f"No DICOM files matched in {images_dir}.")

        logger.info("RSNA dataset loaded: %d samples", len(samples))
        super().__init__(samples=samples, transform=transform)

    def _load_image(self, path: Path) -> Image.Image:
        dcm = pydicom.dcmread(str(path))
        arr = dcm.pixel_array.astype(np.float32)
        arr -= arr.min()
        max_val = arr.max()
        if max_val > 0:
            arr = arr / max_val * 255.0
        return Image.fromarray(arr.astype(np.uint8))


class KermanyDataset(_BaseXRayDataset):
    _LABEL_MAP = {"NORMAL": 0, "PNEUMONIA": 1}

    def __init__(self, root: Path, transform: Optional[Callable] = None) -> None:
        if not root.is_dir():
            raise FileNotFoundError(f"Kermany dataset not found under {root}.")

        samples: List[_Sample] = []
        for split in ("train", "val", "test"):
            split_dir = root / split
            if not split_dir.is_dir():
                continue
            for class_name, label in self._LABEL_MAP.items():
                class_dir = split_dir / class_name
                if not class_dir.is_dir():
                    continue
                for img_path in class_dir.iterdir():
                    if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        samples.append(_Sample(path=img_path, label=label))

        if not samples:
            raise RuntimeError(f"No image files found under {root}.")

        logger.info("Kermany dataset loaded: %d samples", len(samples))
        super().__init__(samples=samples, transform=transform)

    def _load_image(self, path: Path) -> Image.Image:
        return Image.open(path)


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def _stratified_split(labels: np.ndarray, val_ratio: float, test_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for class_label in np.unique(labels):
        class_indices = np.where(labels == class_label)[0]
        rng.shuffle(class_indices)
        n_total = len(class_indices)
        n_test = int(round(n_total * test_ratio))
        n_val = int(round(n_total * val_ratio))
        test_idx.extend(class_indices[:n_test].tolist())
        val_idx.extend(class_indices[n_test:n_test + n_val].tolist())
        train_idx.extend(class_indices[n_test + n_val:].tolist())

    return np.array(train_idx, dtype=np.int64), np.array(val_idx, dtype=np.int64), np.array(test_idx, dtype=np.int64)


def dirichlet_partition(labels: np.ndarray, num_clients: int, alpha: float, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for class_label in range(num_classes):
        class_idx = np.where(labels == class_label)[0]
        rng.shuffle(class_idx)
        proportions = rng.dirichlet([alpha] * num_clients)
        split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        chunks = np.split(class_idx, split_points)
        for client_id, chunk in enumerate(chunks):
            client_indices[client_id].extend(chunk.tolist())

    for client_id, idx_list in enumerate(client_indices):
        if not idx_list:
            donor = max(range(num_clients), key=lambda c: len(client_indices[c]))
            client_indices[client_id].append(client_indices[donor].pop())

    return [np.array(sorted(idx), dtype=np.int64) for idx in client_indices]


def iid_partition(num_samples: int, num_clients: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    return [np.array(sorted(chunk), dtype=np.int64) for chunk in np.array_split(indices, num_clients)]


def _load_dataset(config: Dict, transform: Callable) -> _BaseXRayDataset:
    primary = config["dataset"]["primary"]
    auto_fallback = config["dataset"].get("auto_fallback", True)
    rsna_dir = Path(config["paths"]["rsna_dir"])
    kermany_dir = Path(config["paths"]["kermany_dir"])

    if primary == "rsna":
        try:
            return RSNADataset(rsna_dir, transform=transform)
        except (FileNotFoundError, RuntimeError) as exc:
            if not auto_fallback:
                raise
            logger.warning("RSNA unavailable (%s) - falling back to Kermany.", exc)
            return KermanyDataset(kermany_dir, transform=transform)

    if primary == "kermany":
        return KermanyDataset(kermany_dir, transform=transform)

    raise ValueError(f"Unknown primary dataset: {primary!r}")


def _resolve_tier(config: Dict, client_id: int) -> str:
    cursor = 0
    for tier_name, tier_cfg in config["federated"]["tiers"].items():
        if client_id < cursor + tier_cfg["count"]:
            return tier_name
        cursor += tier_cfg["count"]
    raise ValueError(f"client_id {client_id} does not match any configured tier.")


def get_client_dataloaders(config: Dict, client_id: int, iid: bool = False) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    seed = config["seed"]
    num_clients = config["federated"]["num_clients"]
    if not 0 <= client_id < num_clients:
        raise ValueError(f"client_id must be in [0, {num_clients}), got {client_id}.")

    image_size = config["dataset"]["image_size"]
    val_ratio = config["dataset"]["val_ratio"]
    test_ratio = config["dataset"]["test_ratio"]
    alpha = config["dataset"]["dirichlet_alpha"]
    num_workers = config["dataset"].get("num_workers", 2)

    tier = _resolve_tier(config, client_id)
    batch_size = config["federated"]["tiers"][tier]["batch_size"]

    train_tf = build_transforms(image_size, train=True)
    eval_tf = build_transforms(image_size, train=False)

    train_dataset = _load_dataset(config, transform=train_tf)
    eval_dataset = _load_dataset(config, transform=eval_tf)

    labels = train_dataset.labels
    train_idx, val_idx, test_idx = _stratified_split(labels=labels, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    if iid:
        partitions = iid_partition(len(train_idx), num_clients, seed=seed)
    else:
        partitions = dirichlet_partition(labels=labels[train_idx], num_clients=num_clients, alpha=alpha, seed=seed)

    client_train_idx = train_idx[partitions[client_id]]

    train_subset = Subset(train_dataset, client_train_idx.tolist())
    val_subset = Subset(eval_dataset, val_idx.tolist())
    test_subset = Subset(eval_dataset, test_idx.tolist())

    generator = torch.Generator().manual_seed(seed + client_id)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=generator, pin_memory=False, drop_last=False)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)

    logger.info("Client %d (Tier %s): %d train / %d val / %d test samples", client_id, tier, len(client_train_idx), len(val_idx), len(test_idx))
    return train_loader, val_loader, test_loader, len(client_train_idx)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)