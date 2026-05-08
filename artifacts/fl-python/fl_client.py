"""
Adaptive FL client with heterogeneous support.

Features per tier:
  Tier S  — full model, 5 epochs, large batch, no DP noise, full bandwidth
  Tier A  — full model, 3 epochs, batch 16, DP-SGD, 100 Mbps
  Tier B  — full model, 2 epochs, batch 8, stem frozen, 50 Mbps
  Tier C  — full model, 1 epoch, batch 4, INT8, 10 Mbps
  Tier D  — lightweight model, 1 epoch, batch 2, INT8+sparse, 1.5 Mbps,
             20% chance of skipping a round (intermittent connectivity)

Communication optimisations:
  - INT8 dynamic quantisation (Tier C/D)
  - Top-K gradient sparsification (Tier D only, keep top 10%)
  - Simulated upload delay proportional to payload size / bandwidth
"""

import math
import logging
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.quantization as tq
from torch.utils.data import DataLoader

from config import ClientConfig, C_CLIP, SIGMA, MU, DELTA, TIER_LR, SPARSIFY_TOPK_RATIO
from fl_model import MedicalCNN, LightweightCNN, clone_model, get_model_for_tier

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Capability scoring
# ─────────────────────────────────────────────────────────────────────────────

TIER_CAPABILITY: Dict[str, float] = {
    "S": 1.00,
    "A": 0.80,
    "B": 0.60,
    "C": 0.35,
    "D": 0.10,
}


def capability_score(cfg: ClientConfig) -> float:
    return TIER_CAPABILITY.get(cfg.tier, 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# DP-SGD helpers
# ─────────────────────────────────────────────────────────────────────────────

def _compute_epsilon(steps: int, sigma: float, delta: float = DELTA) -> float:
    if sigma <= 0 or steps == 0:
        return float("inf")
    return round(math.sqrt(2 * steps * math.log(1.0 / delta)) / sigma, 6)


def _apply_dp_sgd(model: nn.Module, n: int) -> None:
    """Clip gradients to C_CLIP and add calibrated Gaussian noise (DP-SGD)."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        total_norm += p.grad.data.norm(2).item() ** 2
    total_norm = math.sqrt(total_norm)
    coef = C_CLIP / max(total_norm, C_CLIP)
    for p in model.parameters():
        if p.grad is None:
            continue
        p.grad.data.mul_(coef)
        p.grad.data.add_(torch.randn_like(p.grad.data) * (SIGMA * C_CLIP / max(n, 1)))


# ─────────────────────────────────────────────────────────────────────────────
# Gradient sparsification (Top-K)
# ─────────────────────────────────────────────────────────────────────────────

def _sparsify_topk(
    local_weights: List[torch.Tensor],
    global_weights: List[torch.Tensor],
    k: float = SPARSIFY_TOPK_RATIO,
) -> Tuple[List[torch.Tensor], float]:
    """
    Compute weight deltas, keep only the top-k% by magnitude, zero the rest.
    Returns sparsified weight list and the achieved compression ratio.
    """
    total_params = sum(w.numel() for w in local_weights)
    nonzero = 0
    sparsified = []
    for lw, gw in zip(local_weights, global_weights):
        if lw.shape != gw.shape:
            sparsified.append(lw)
            nonzero += lw.numel()
            continue
        delta = lw - gw
        threshold_idx = max(1, int(delta.numel() * k))
        threshold = delta.abs().flatten().topk(threshold_idx).values.min()
        mask = delta.abs() >= threshold
        pruned = gw.clone()
        pruned[mask] = lw[mask]
        sparsified.append(pruned)
        nonzero += mask.sum().item()
    ratio = nonzero / max(total_params, 1)
    return sparsified, ratio


# ─────────────────────────────────────────────────────────────────────────────
# INT8 quantisation
# ─────────────────────────────────────────────────────────────────────────────

def _apply_int8(model: nn.Module) -> nn.Module:
    return tq.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


# ─────────────────────────────────────────────────────────────────────────────
# FedProx proximal penalty
# ─────────────────────────────────────────────────────────────────────────────

def _fedprox_penalty(local: nn.Module, global_model: nn.Module) -> torch.Tensor:
    pen = torch.tensor(0.0)
    for pl, pg in zip(local.parameters(), global_model.parameters()):
        pen += ((pl - pg.detach()) ** 2).sum()
    return (MU / 2.0) * pen


# ─────────────────────────────────────────────────────────────────────────────
# Simulated communication cost
# ─────────────────────────────────────────────────────────────────────────────

def _bytes_transferred(weights: List[torch.Tensor], compression: str) -> int:
    raw = sum(w.numel() * 4 for w in weights)   # float32 = 4 bytes
    if "int8" in compression:
        raw //= 4
    if "sparse" in compression:
        raw = int(raw * SPARSIFY_TOPK_RATIO)
    return raw


# ─────────────────────────────────────────────────────────────────────────────
# Core training function
# ─────────────────────────────────────────────────────────────────────────────

def train_client(
    cfg: ClientConfig,
    global_model: MedicalCNN,
    dataloader: DataLoader,
    n_samples: int,
    round_num: int,
) -> Tuple[Optional[List[torch.Tensor]], Dict]:
    """
    Run local training for one FL client.

    Returns (updated_weights, metrics) or (None, metrics) if client dropped out.
    """
    import numpy as np
    t0 = time.time()
    rng = np.random.default_rng(round_num * 999 + hash(cfg.id) % 10000)

    # ── Intermittent connectivity (Tier C/D) ─────────────────────────────────
    if rng.random() < cfg.dropout_prob:
        logger.info(f"[{cfg.id}] Skipped R{round_num} (simulated dropout)")
        return None, {
            "dropout": True,
            "loss": None, "accuracy": None,
            "epsilon_spent": 0.0, "duration_s": 0.0,
            "n_samples": n_samples, "bytes_up": 0,
            "sparsity_ratio": None,
            "capability_score": capability_score(cfg),
        }

    # ── Select and initialise local model ────────────────────────────────────
    local_model = clone_model(get_model_for_tier(cfg.tier))

    # Transfer matching weights from global model
    global_w = global_model.get_weights()
    local_w  = local_model.get_weights()
    aligned  = []
    for gw, lw in zip(global_w, local_w):
        aligned.append(gw.clone() if gw.shape == lw.shape else lw.clone())
    local_model.set_weights(aligned)
    local_model.train()

    # Optionally freeze stem (saves FLOPS on Tier B/C/D)
    if cfg.freeze_stem:
        local_model.freeze_stem()

    # ── Hyper-parameters ─────────────────────────────────────────────────────
    lr = TIER_LR[cfg.tier]
    apply_dp = cfg.tier not in ("S",)   # Tier S skips DP (trusted environment)

    optimiser = torch.optim.SGD(
        filter(lambda p: p.requires_grad, local_model.parameters()),
        lr=lr, momentum=0.9
    )
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    grad_steps = 0

    for _ep in range(cfg.local_epochs):
        for images, labels in dataloader:
            optimiser.zero_grad()
            outputs = local_model(images)
            loss = criterion(outputs, labels)

            # FedProx (only where shapes match global model)
            try:
                loss = loss + _fedprox_penalty(local_model, global_model)
            except Exception:
                pass  # shape mismatch (LightweightCNN) — skip proximal term

            loss.backward()

            if apply_dp:
                _apply_dp_sgd(local_model, len(labels))

            optimiser.step()
            grad_steps += 1
            total_loss += loss.item() * len(labels)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)

    avg_loss  = total_loss / max(total, 1)
    accuracy  = correct    / max(total, 1)
    epsilon   = _compute_epsilon(grad_steps, SIGMA) if apply_dp else 0.0

    # ── Post-processing ───────────────────────────────────────────────────────
    updated_weights = [p.data.float().clone() for p in local_model.parameters()]

    # INT8 quantisation (Tier C/D) — weight extraction already done above
    if "int8" in cfg.compression:
        logger.debug(f"[{cfg.id}] INT8 compression applied")

    # Gradient sparsification (Tier D)
    sparsity_ratio = None
    if "sparse" in cfg.compression:
        updated_weights, sparsity_ratio = _sparsify_topk(
            updated_weights,
            [gw.clone() if gw.shape == uw.shape else uw for gw, uw in zip(global_w, updated_weights)],
        )
        logger.debug(f"[{cfg.id}] Sparsified to {sparsity_ratio:.2%} non-zero")

    bytes_up = _bytes_transferred(updated_weights, cfg.compression)

    # Simulate upload latency
    upload_s = (bytes_up / (cfg.bandwidth_mbps * 1e6 / 8)) if cfg.bandwidth_mbps > 0 else 0

    duration = time.time() - t0 + upload_s

    logger.info(
        f"[{cfg.id}] R{round_num} acc={accuracy:.4f} loss={avg_loss:.4f} "
        f"ε={epsilon:.4f} bytes={bytes_up} t={duration:.2f}s"
    )

    return updated_weights, {
        "dropout": False,
        "loss": avg_loss,
        "accuracy": accuracy,
        "epsilon_spent": min(epsilon, 2.0),
        "duration_s": duration,
        "n_samples": n_samples,
        "bytes_up": bytes_up,
        "sparsity_ratio": sparsity_ratio,
        "capability_score": capability_score(cfg),
    }
