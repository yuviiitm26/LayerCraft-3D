"""Quantitative evaluation metrics for layered decomposition & inpainting."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from src.exporters.compositing import compute_reconstruction_metrics


def compute_alpha_edge_sharpness(alpha_masks: List[np.ndarray]) -> float:
    """Mean Sobel gradient magnitude along object alpha boundaries (higher = crisper matte)."""
    if not alpha_masks:
        return 0.0
    scores = []
    for alpha in alpha_masks:
        a = np.asarray(alpha, dtype=np.float32)
        gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        boundary = grad > 0.05
        if np.any(boundary):
            scores.append(float(grad[boundary].mean()))
    return round(float(np.mean(scores)), 4) if scores else 0.0


def compute_inpainting_seam_continuity(
    clean_bg: Image.Image,
    union_mask: np.ndarray,
    ring_width: int = 5,
) -> float:
    """Measure luminance continuity across the inpainted mask boundary (lower = cleaner seam).

    Compares the mean intensity of an inner ring just inside the inpainted area against
    an outer ring just outside it (0.0 = perfect seamless transition, 255.0 = harsh edge).
    """
    mask_u8 = (union_mask > 0).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return 0.0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    outer_ring = (cv2.dilate(mask_u8, k, iterations=1) - mask_u8) > 0
    inner_ring = (mask_u8 - cv2.erode(mask_u8, k, iterations=1)) > 0

    if not np.any(outer_ring) or not np.any(inner_ring):
        return 0.0

    gray = cv2.cvtColor(np.array(clean_bg.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    diff = abs(float(gray[inner_ring].mean()) - float(gray[outer_ring].mean()))
    return round(diff, 3)


def compute_optional_lpips(img_a: Image.Image, img_b: Image.Image) -> Optional[float]:
    """Compute perceptual LPIPS distance if the `lpips` package is installed."""
    try:
        import lpips
        import torch

        a = np.array(img_a.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        b_pil = img_b.convert("RGB")
        if b_pil.size != img_a.size:
            b_pil = b_pil.resize(img_a.size, Image.Resampling.LANCZOS)
        b = np.array(b_pil, dtype=np.float32) / 127.5 - 1.0

        t_a = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
        t_b = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0)

        loss_fn = lpips.LPIPS(net="alex", verbose=False)
        with torch.no_grad():
            val = float(loss_fn(t_a, t_b).item())
        return round(val, 5)
    except Exception:
        return None


def evaluate_layered_output(
    original: Image.Image,
    recomposited: Image.Image,
    clean_bg: Optional[Image.Image] = None,
    alpha_masks: Optional[List[np.ndarray]] = None,
    binary_masks: Optional[List[np.ndarray]] = None,
    include_lpips: bool = False,
) -> Dict[str, Optional[float]]:
    """Aggregate all reconstruction, alpha edge, seam, and perceptual metrics."""
    metrics: Dict[str, Optional[float]] = dict(compute_reconstruction_metrics(original, recomposited))
    metrics["alpha_edge_sharpness"] = compute_alpha_edge_sharpness(alpha_masks or [])

    if clean_bg is not None and binary_masks:
        union = np.zeros_like(binary_masks[0], dtype=bool)
        for m in binary_masks:
            union |= m.astype(bool)
        metrics["inpainting_seam_delta"] = compute_inpainting_seam_continuity(clean_bg, union)
    else:
        metrics["inpainting_seam_delta"] = None

    if include_lpips:
        metrics["reconstruction_lpips"] = compute_optional_lpips(original, recomposited)
    return metrics
