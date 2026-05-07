import torch
import numpy as np
from typing import List

def clip_l2_norm(deltas: List[torch.Tensor], max_norm: float = 1.0) -> List[torch.Tensor]:
    total_norm = torch.sqrt(sum(t.pow(2).sum() for t in deltas)).item()
    if total_norm <= max_norm:
        return [t.clone() for t in deltas]
    scale = max_norm / (total_norm + 1e-12)
    return [t * scale for t in deltas]

def add_gaussian_noise(deltas: List[torch.Tensor], sigma: float = 0.5, sensitivity: float = 1.0) -> List[torch.Tensor]:
    noise_std = sigma * sensitivity
    return [t + torch.randn_like(t) * noise_std for t in deltas]

def apply_dp(deltas: List[torch.Tensor], enabled: bool = True, clip_norm: float = 1.0, noise_sigma: float = 0.5) -> List[torch.Tensor]:
    if not enabled:
        return deltas
    clipped = clip_l2_norm(deltas, clip_norm)
    noisy = add_gaussian_noise(clipped, noise_sigma, clip_norm)
    return noisy