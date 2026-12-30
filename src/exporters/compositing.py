"""Fast (<50 ms) live layer compositing, physics-based relighting, and PSNR/SSIM QA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image

from src.types import DecomposedLayer, SceneDecomposition


@dataclass
class LayerEditState:
    """Interactive transformation & relighting parameters for a single layer."""

    visible: bool = True
    dx: int = 0  # Horizontal shift in pixels
    dy: int = 0  # Vertical shift in pixels
    scale: float = 1.0  # Scale factor around layer center
    opacity: float = 1.0  # [0, 1]
    blur_radius: float = 0.0  # Synthetic depth-of-field blur (pixels)
    exposure: float = 1.0  # Shading multiplier (1.0 = neutral)
    warmth: float = 0.0  # [-1.0 cool blue .. +1.0 warm sunset]
    specular_boost: float = 1.0  # Residual highlight multiplier


def relight_layer_rgba(
    layer: DecomposedLayer,
    exposure: float = 1.0,
    warmth: float = 0.0,
    specular_boost: float = 1.0,
) -> np.ndarray:
    """Physically grounded relighting using Albedo * (Shading * LightTint) + Residual.

    Falls back smoothly to exposure/warmth tinting if intrinsic maps are absent.
    Returns float32 RGBA array in [0, 255].
    """
    rgba = np.array(layer.rgba_image.convert("RGBA"), dtype=np.float32)
    is_neutral = (
        abs(exposure - 1.0) < 1e-3
        and abs(warmth) < 1e-3
        and abs(specular_boost - 1.0) < 1e-3
    )
    if is_neutral:
        return rgba

    # Light color tint from warmth slider [-1, 1]
    tint = np.array(
        [
            1.0 + 0.25 * max(0.0, warmth) - 0.15 * max(0.0, -warmth),
            1.0 + 0.05 * warmth,
            1.0 + 0.28 * max(0.0, -warmth) - 0.20 * max(0.0, warmth),
        ],
        dtype=np.float32,
    )

    if layer.albedo is not None and layer.shading is not None:
        albedo = np.array(layer.albedo.convert("RGBA"), dtype=np.float32)[..., :3] / 255.0
        shading = np.array(layer.shading.convert("RGBA"), dtype=np.float32)[..., :3] / 255.0
        if layer.residual is not None:
            residual = (
                np.array(layer.residual.convert("RGBA"), dtype=np.float32)[..., :3] / 255.0
            )
        else:
            residual = np.zeros_like(albedo)

        # Delta-anchored relighting: preserves original RGB at neutral settings without bias
        base_recon = albedo * shading + residual
        relit_recon = albedo * (shading * exposure * tint) + residual * specular_boost
        orig_rgb = rgba[..., :3] / 255.0
        delta = relit_recon - base_recon
        out_rgb = np.clip(orig_rgb + delta, 0.0, 1.0) * 255.0
    else:
        out_rgb = np.clip(rgba[..., :3] * exposure * tint, 0.0, 255.0)

    out = rgba.copy()
    out[..., :3] = out_rgb
    return out


def _transform_rgba(
    rgba: np.ndarray,
    dx: int = 0,
    dy: int = 0,
    scale: float = 1.0,
    blur_radius: float = 0.0,
) -> np.ndarray:
    """Apply affine translation/scale around visible centroid + optional Gaussian bokeh."""
    h, w = rgba.shape[:2]
    out = rgba

    if abs(scale - 1.0) > 1e-3 or dx != 0 or dy != 0:
        alpha = out[..., 3]
        ys, xs = np.where(alpha > 10)
        cx = float(xs.mean()) if xs.size > 0 else w / 2.0
        cy = float(ys.mean()) if ys.size > 0 else h / 2.0

        M = np.array(
            [
                [scale, 0.0, (1.0 - scale) * cx + float(dx)],
                [0.0, scale, (1.0 - scale) * cy + float(dy)],
            ],
            dtype=np.float32,
        )
        # Premultiply alpha before warping to eliminate dark fringe artifacts
        a_norm = (out[..., 3:4] / 255.0).astype(np.float32)
        premult = np.concatenate([out[..., :3] * a_norm, out[..., 3:4]], axis=-1)
        warped = cv2.warpAffine(
            premult,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        new_a = warped[..., 3:4]
        safe_a = np.where(new_a > 1e-3, new_a / 255.0, 1.0)
        rgb = np.where(new_a > 1e-3, np.clip(warped[..., :3] / safe_a, 0, 255), 0.0)
        out = np.concatenate([rgb, new_a], axis=-1)

    if blur_radius > 0.2:
        sigma = float(blur_radius)
        a_norm = (out[..., 3:4] / 255.0).astype(np.float32)
        premult = np.concatenate([out[..., :3] * a_norm, out[..., 3:4]], axis=-1)
        blurred = cv2.GaussianBlur(premult, (0, 0), sigmaX=sigma, sigmaY=sigma)
        new_a = blurred[..., 3:4]
        safe_a = np.where(new_a > 1e-3, new_a / 255.0, 1.0)
        rgb = np.where(new_a > 1e-3, np.clip(blurred[..., :3] / safe_a, 0, 255), 0.0)
        out = np.concatenate([rgb, new_a], axis=-1)

    return out


def recomposite_scene(
    scene: SceneDecomposition,
    edits: Optional[Dict[str, LayerEditState]] = None,
    bg_blur: float = 0.0,
    bg_exposure: float = 1.0,
) -> Image.Image:
    """Re-composite clean background + depth-ordered layers with live edits & relighting."""
    edits = edits or {}
    canvas = np.array(scene.clean_background.convert("RGB"), dtype=np.float32)

    if abs(bg_exposure - 1.0) > 1e-3:
        canvas = np.clip(canvas * bg_exposure, 0.0, 255.0)
    if bg_blur > 0.2:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=float(bg_blur), sigmaY=float(bg_blur))

    for layer in sorted(scene.layers, key=lambda l: l.z_index):
        state = edits.get(layer.layer_id, LayerEditState())
        if not state.visible or state.opacity <= 1e-3:
            continue

        rgba = relight_layer_rgba(
            layer,
            exposure=state.exposure,
            warmth=state.warmth,
            specular_boost=state.specular_boost,
        )
        rgba = _transform_rgba(
            rgba,
            dx=state.dx,
            dy=state.dy,
            scale=state.scale,
            blur_radius=state.blur_radius,
        )

        alpha = np.clip((rgba[..., 3:4] / 255.0) * state.opacity, 0.0, 1.0)
        canvas = canvas * (1.0 - alpha) + rgba[..., :3] * alpha

    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")


def compute_reconstruction_metrics(
    original: Image.Image,
    recomposited: Image.Image,
) -> Dict[str, float]:
    """Compute PSNR (dB) and SSIM between original image and recomposited layered stack."""
    orig_np = np.array(original.convert("RGB"), dtype=np.float64)
    rec_pil = (
        recomposited.convert("RGB")
        if recomposited.size == original.size
        else recomposited.convert("RGB").resize(original.size, Image.Resampling.LANCZOS)
    )
    rec_np = np.array(rec_pil, dtype=np.float64)

    mse = float(np.mean((orig_np - rec_np) ** 2))
    psnr = 100.0 if mse < 1e-10 else float(10.0 * np.log10((255.0**2) / mse))

    # Fast pure-NumPy/OpenCV SSIM (matching Wang et al., 2004) so no extra dep is required
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_channels = []
    for ch in range(3):
        x = orig_np[..., ch].astype(np.float32)
        y = rec_np[..., ch].astype(np.float32)
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x
        sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y

        num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_channels.append(float(np.mean(num / np.maximum(den, 1e-8))))

    return {
        "reconstruction_psnr_db": round(psnr, 3),
        "reconstruction_ssim": round(float(np.mean(ssim_channels)), 5),
        "reconstruction_mae": round(float(np.mean(np.abs(orig_np - rec_np))), 3),
    }
