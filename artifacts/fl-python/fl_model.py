"""
Lightweight CNN for binary pneumonia classification.
Architecture inspired by EfficientNet-B0, adapted for CPU deployment
at 32x32 resolution with ~120K parameters.
"""

import torch
import torch.nn as nn
import copy
from typing import List


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution block (EfficientNet-style)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class MedicalCNN(nn.Module):
    """
    Compact CNN for chest X-ray binary classification (Normal / Pneumonia).
    Designed for CPU training in federated learning with minimal memory footprint.

    Input:  (B, 1, 32, 32)
    Output: (B, 2) — logits for [Normal, Pneumonia]
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
        )
        self.block1 = DepthwiseSeparableConv(16, 32, stride=2)   # 16x16
        self.block2 = DepthwiseSeparableConv(32, 64, stride=2)   # 8x8
        self.block3 = DepthwiseSeparableConv(64, 128, stride=2)  # 4x4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.head(x)

    # ------------------------------------------------------------------ #
    # Weight extraction / loading helpers for FL parameter exchange       #
    # ------------------------------------------------------------------ #

    def get_weights(self) -> List[torch.Tensor]:
        return [p.data.clone() for p in self.parameters()]

    def set_weights(self, weights: List[torch.Tensor]) -> None:
        for param, w in zip(self.parameters(), weights):
            param.data.copy_(w)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def fedavg(
    global_weights: List[torch.Tensor],
    client_weights_list: List[List[torch.Tensor]],
    sample_counts: List[int],
) -> List[torch.Tensor]:
    """
    Weighted FedAvg aggregation.
    Weights each client's contribution proportionally to its dataset size.
    """
    total_samples = sum(sample_counts)
    aggregated = [torch.zeros_like(w) for w in global_weights]
    for client_weights, n in zip(client_weights_list, sample_counts):
        fraction = n / total_samples
        for agg, w in zip(aggregated, client_weights):
            agg += fraction * w
    return aggregated


def get_fresh_model() -> MedicalCNN:
    """Return a freshly initialised model instance."""
    model = MedicalCNN()
    return model


def clone_model(model: MedicalCNN) -> MedicalCNN:
    """Deep-copy a model."""
    return copy.deepcopy(model)
