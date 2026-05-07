from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def magnitude_prune(tensor: torch.Tensor, ratio: float) -> torch.Tensor:
    if ratio <= 0.0:
        return tensor.clone()
    if ratio >= 1.0:
        raise ValueError(f"prune_ratio must be in [0, 1), got {ratio}.")
    if tensor.numel() == 0:
        return tensor.clone()

    flat = tensor.abs().flatten()
    k = int(ratio * flat.numel())
    if k == 0:
        return tensor.clone()

    threshold = torch.kthvalue(flat, k).values
    mask = tensor.abs() > threshold
    return tensor * mask


@dataclass
class QuantizedTensor:
    data: np.ndarray
    scale: float
    shape: Tuple[int, ...]


def quantize_int8(tensor: torch.Tensor) -> QuantizedTensor:
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    quantized = np.round(arr / scale).clip(-127, 127).astype(np.int8)
    return QuantizedTensor(data=quantized, scale=scale, shape=tuple(arr.shape))


def dequantize_int8(qt: QuantizedTensor) -> torch.Tensor:
    arr = qt.data.astype(np.float32) * qt.scale
    return torch.from_numpy(arr.reshape(qt.shape))


def compress(deltas: List[torch.Tensor], prune_ratio: float = 0.0, quantize: bool = False) -> List[np.ndarray]:
    if not 0.0 <= prune_ratio < 1.0:
        raise ValueError(f"prune_ratio must be in [0, 1), got {prune_ratio}.")

    out: List[np.ndarray] = []
    raw_bytes = 0
    sent_bytes = 0

    for tensor in deltas:
        pruned = magnitude_prune(tensor, prune_ratio) if prune_ratio > 0 else tensor

        raw_bytes += pruned.numel() * 4

        if quantize:
            qt = quantize_int8(pruned)
            packed = np.empty(qt.data.size + 1, dtype=np.float32)
            packed[0] = qt.scale
            packed[1:] = qt.data.astype(np.float32)
            out.append(packed)
            sent_bytes += 4 + qt.data.size
        else:
            out.append(pruned.detach().cpu().numpy().astype(np.float32))
            sent_bytes += pruned.numel() * 4

    logger.debug("Compression stats: raw=%.2f MB, sent=%.2f MB (ratio=%.2fx, prune=%.2f, int8=%s)", raw_bytes / 1e6, sent_bytes / 1e6, raw_bytes / max(sent_bytes, 1), prune_ratio, quantize)
    return out


def decompress(payload: List[np.ndarray], shapes: List[Tuple[int, ...]], quantized: bool) -> List[torch.Tensor]:
    if len(payload) != len(shapes):
        raise ValueError(f"payload/shapes length mismatch: {len(payload)} vs {len(shapes)}.")

    out: List[torch.Tensor] = []
    for arr, shape in zip(payload, shapes):
        if quantized:
            scale = float(arr[0])
            int8_payload = arr[1:].astype(np.int8)
            tensor = torch.from_numpy(int8_payload.astype(np.float32) * scale)
        else:
            tensor = torch.from_numpy(arr.astype(np.float32))
        out.append(tensor.reshape(shape))
    return out


def estimate_payload_mb(deltas: List[torch.Tensor], prune_ratio: float, quantize: bool) -> float:
    total_elems = sum(t.numel() for t in deltas)
    effective_elems = total_elems * (1.0 - prune_ratio)
    bytes_per_elem = 1 if quantize else 4
    overhead = 4 if quantize else 0
    return (effective_elems * bytes_per_elem + overhead * len(deltas)) / 1e6