"""
Inference helpers for the FL MEDIC-NET prediction API.

Provides:
  - preprocess_image() — PIL image → normalised 32×32 tensor
  - predict()          — full forward pass returning label/confidence/probs
  - grad_cam()         — Grad-CAM heatmap as base64 PNG overlay
"""

import base64
import io
import time
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from fl_model import MedicalCNN

LABELS = ["Normal", "Pneumonia"]


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Convert raw image bytes → (1, 1, 32, 32) float tensor ready for the CNN.
    Supports any PIL-readable format (JPEG, PNG, WebP, etc.).
    """
    img = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale
    img = img.resize((32, 32), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5          # normalise to [-1, 1]
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,32,32)


def _pil_thumbnail(image_bytes: bytes, size: int = 128) -> np.ndarray:
    """Return a grayscale numpy array thumbnail of the original image."""
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────

def predict(
    model: MedicalCNN,
    tensor: torch.Tensor,
) -> Tuple[str, float, list[float], float]:
    """
    Run one forward pass and return (label, confidence, probs, latency_ms).
    Thread-safe: no grad context, model state not mutated.
    """
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)           # (1, 2)
        probs  = F.softmax(logits, dim=-1).squeeze().tolist()
    latency_ms = (time.perf_counter() - t0) * 1000

    pred_idx   = int(np.argmax(probs))
    label      = LABELS[pred_idx]
    confidence = float(probs[pred_idx])
    return label, confidence, [round(p, 6) for p in probs], round(latency_ms, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

def _jet_colormap(x: np.ndarray) -> np.ndarray:
    """
    Manual Jet colour map. x ∈ [0, 1] → RGB (0–255) uint8 array, same shape + channel.
    Avoids matplotlib dependency.
    """
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def grad_cam_b64(
    model: MedicalCNN,
    tensor: torch.Tensor,
    image_bytes: bytes,
    target_class: int | None = None,
    overlay_alpha: float = 0.55,
    out_size: int = 256,
) -> str:
    """
    Compute Grad-CAM on the last conv block (block3) of MedicalCNN.

    Returns a base64-encoded PNG: Grad-CAM heatmap overlaid on the original image.
    Falls back to a plain heatmap if model structure is unexpected.
    """
    model.eval()
    activations: list[torch.Tensor] = []
    gradients:   list[torch.Tensor] = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    try:
        # Hooks on block3 (deepest spatial features)
        fh = model.block3.act.register_forward_hook(fwd_hook)
        bh = model.block3.act.register_full_backward_hook(bwd_hook)
    except AttributeError:
        # Fallback: model doesn't have block3 — return blank heatmap
        return _blank_heatmap_b64(image_bytes, out_size)

    try:
        inp = tensor.clone().requires_grad_(True)
        logits = model(inp)
        tc = target_class if target_class is not None else int(logits.argmax(dim=1).item())
        model.zero_grad()
        logits[0, tc].backward()

        fh.remove()
        bh.remove()

        if not activations or not gradients:
            return _blank_heatmap_b64(image_bytes, out_size)

        act  = activations[0].squeeze(0)   # (C, H, W)
        grad = gradients[0].squeeze(0)     # (C, H, W)
        weights = grad.mean(dim=(1, 2))    # (C,)

        cam = (weights[:, None, None] * act).sum(dim=0)
        cam = F.relu(cam)

        # Normalise
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        cam_np = cam.cpu().numpy()

        # Resize to thumbnail size
        cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(
            (out_size, out_size), Image.BILINEAR
        )
        cam_np_rs = np.array(cam_img, dtype=np.float32) / 255.0

        # Apply jet colormap
        heatmap = _jet_colormap(cam_np_rs)                   # (H, W, 3) uint8

        # Get original image as grayscale → RGB thumbnail
        orig = Image.open(io.BytesIO(image_bytes)).convert("L").resize(
            (out_size, out_size), Image.LANCZOS
        )
        orig_rgb = np.stack([np.array(orig)] * 3, axis=-1)   # (H, W, 3)

        # Overlay
        blended = (orig_rgb * (1 - overlay_alpha) + heatmap * overlay_alpha).astype(np.uint8)
        out_img = Image.fromarray(blended)

        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    except Exception as exc:
        fh.remove()
        bh.remove()
        return _blank_heatmap_b64(image_bytes, out_size)


def _blank_heatmap_b64(image_bytes: bytes, size: int) -> str:
    """Return the original image resized, as fallback."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((size, size))
    except Exception:
        img = Image.new("RGB", (size, size), color=(30, 30, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
