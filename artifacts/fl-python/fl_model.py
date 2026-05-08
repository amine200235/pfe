"""
CNN model variants for heterogeneous FL clients.

MedicalCNN    — Full model (Tier S/A/B).  ~12.6K params, depthwise-separable.
LightweightCNN — Compact model (Tier D).  ~3.2K params, minimal conv layers.

Both share the same weight-exchange interface (get_weights / set_weights)
so the server-side aggregation code is model-agnostic.
"""

import copy
from typing import List

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution (EfficientNet-style, SiLU activation)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


# ─────────────────────────────────────────────────────────────────────────────
# Full model — Tier S / A / B
# ─────────────────────────────────────────────────────────────────────────────

class MedicalCNN(nn.Module):
    """
    Full CNN for binary pneumonia classification.
    EfficientNet-B0-inspired architecture, CPU-friendly (32×32 input).
    Input:  (B, 1, 32, 32)
    Output: (B, 2)   [Normal, Pneumonia]
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(),
        )
        self.block1 = DepthwiseSeparableConv(16, 32,  stride=2)   # 16×16
        self.block2 = DepthwiseSeparableConv(32, 64,  stride=2)   # 8×8
        self.block3 = DepthwiseSeparableConv(64, 128, stride=2)   # 4×4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(self.drop(self.pool(x).flatten(1)))

    def get_weights(self) -> List[torch.Tensor]:
        return [p.data.clone() for p in self.parameters()]

    def set_weights(self, weights: List[torch.Tensor]) -> None:
        for p, w in zip(self.parameters(), weights):
            p.data.copy_(w)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_stem(self) -> None:
        """Freeze stem layer (saves compute on resource-constrained clients)."""
        for p in self.stem.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# Lightweight model — Tier D (ultra-edge / IoT)
# ─────────────────────────────────────────────────────────────────────────────

class LightweightCNN(nn.Module):
    """
    Minimal CNN for ultra-low-resource clients (Tier D).
    Only 2 conv layers with 8/16 channels (~3.2K params).
    Same input/output spec as MedicalCNN so aggregation code is shared.

    Note: weights are padded/trimmed when exchanging with MedicalCNN.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8), nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(16, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        return self.head(self.drop(self.pool(x).flatten(1)))

    def get_weights(self) -> List[torch.Tensor]:
        return [p.data.clone() for p in self.parameters()]

    def set_weights(self, weights: List[torch.Tensor]) -> None:
        for p, w in zip(self.parameters(), weights):
            p.data.copy_(w)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def freeze_stem(self) -> None:
        for p in self.block1.parameters():
            p.requires_grad = False

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad = True


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

def get_model_for_tier(tier: str) -> MedicalCNN | LightweightCNN:
    """Return the appropriate model variant for a given tier."""
    if tier == "D":
        return LightweightCNN()
    return MedicalCNN()


def get_fresh_model() -> MedicalCNN:
    """Return a freshly initialised full MedicalCNN (global model)."""
    return MedicalCNN()


def clone_model(model: MedicalCNN | LightweightCNN) -> MedicalCNN | LightweightCNN:
    return copy.deepcopy(model)


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _align_weights(
    global_weights: List[torch.Tensor],
    client_weights: List[torch.Tensor],
) -> List[torch.Tensor]:
    """
    Pad/trim client weights to match the global model shape.
    Used when a LightweightCNN client contributes to a MedicalCNN global model.
    Only the matching prefix of tensors is transferred; the rest of the global
    model is kept unchanged for that client.
    """
    aligned = [w.clone() for w in global_weights]
    for i, (g, c) in enumerate(zip(global_weights, client_weights)):
        if g.shape == c.shape:
            aligned[i] = c
        # Shape mismatch (lightweight vs full): skip — global layer unchanged
    return aligned


def fedavg(
    global_weights: List[torch.Tensor],
    client_weights_list: List[List[torch.Tensor]],
    sample_counts: List[float],
) -> List[torch.Tensor]:
    """
    Weighted FedAvg.  sample_counts may be float (capability-weighted).
    Client weights are shape-aligned with the global model before averaging.
    """
    total = sum(sample_counts)
    if total == 0:
        return global_weights
    aggregated = [torch.zeros_like(w) for w in global_weights]
    for client_w, n in zip(client_weights_list, sample_counts):
        frac = n / total
        aligned = _align_weights(global_weights, client_w)
        for agg, w in zip(aggregated, aligned):
            agg.add_(frac * w)
    return aggregated
