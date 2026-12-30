"""Stage 5: Physics-based Intrinsic Image Decomposition (Marigold IID + Multi-Scale Retinex)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache
from src.types import DecomposedLayer

logger = logging.getLogger(__name__)


@dataclass
class SceneIntrinsics:
    """Full-scene intrinsic maps (RGB PIL at exact original resolution)."""

    albedo: Image.Image
    shading: Image.Image
    residual: Image.Image


def multi_scale_retinex(
    image: Image.Image,
    sigmas: Tuple[float, ...] = (15.0, 60.0, 180.0),
) -> SceneIntrinsics:
    """Honest Multi-Scale Retinex (MSR) fallback for CPU / fast preview.

    Unlike the v2 bug (`RGB / pixel_luminance`, which clips saturated colors and treats
    dark objects as shadow), MSR estimates smooth illumination using multi-scale Gaussian
    filtering in log-luminance space so fine textures remain in Albedo while smooth
    lighting gradients live in Shading.
    """
    rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    eps = 1e-4

    # Luminance channel for illumination estimation
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    log_luma = np.log(luma + eps)

    # Multi-scale smooth illumination estimate
    illum_accum = np.zeros_like(luma, dtype=np.float32)
    for sigma in sigmas:
        blurred = cv2.GaussianBlur(luma, (0, 0), sigmaX=sigma, sigmaY=sigma)
        illum_accum += np.log(blurred + eps)
    log_shading = illum_accum / float(len(sigmas))
    shading = np.exp(log_shading)

    # Normalize shading gently into [0.15, 1.0] to avoid blowing out dark regions
    s_lo = float(np.percentile(shading, 1.0))
    s_hi = float(np.percentile(shading, 99.0))
    if s_hi - s_lo > 1e-5:
        shading_norm = 0.18 + 0.82 * np.clip((shading - s_lo) / (s_hi - s_lo), 0.0, 1.0)
    else:
        shading_norm = np.ones_like(shading) * 0.8

    # Reflectance (albedo) = I / S with soft highlight preservation (no harsh clipping!)
    raw_albedo = rgb / np.clip(shading_norm[..., None], 0.15, 1.0)
    # Capture specular excess above 1.0 as non-diffuse residual
    residual = np.clip((raw_albedo - 1.0) * shading_norm[..., None], 0.0, 1.0)
    albedo = np.clip(raw_albedo, 0.0, 1.0)

    shading_rgb = np.repeat(shading_norm[..., None], 3, axis=-1)

    return SceneIntrinsics(
        albedo=Image.fromarray((albedo * 255.0).astype(np.uint8), mode="RGB"),
        shading=Image.fromarray((shading_rgb * 255.0).astype(np.uint8), mode="RGB"),
        residual=Image.fromarray((residual * 255.0).astype(np.uint8), mode="RGB"),
    )


def _apply_alpha(rgb_image: Image.Image, alpha_mask: np.ndarray) -> Image.Image:
    rgb = np.array(rgb_image.convert("RGB"), dtype=np.uint8)
    rgba = np.zeros((*rgb.shape[:2], 4), dtype=np.uint8)
    visible = alpha_mask > 1e-3
    rgba[..., :3] = np.where(visible[..., None], rgb, 0)
    rgba[..., 3] = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


class IntrinsicDecomposer:
    """Separates Albedo, Diffuse Shading, and Non-Diffuse Residual via Marigold IID."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache
        self._active_backend: str = config.intrinsics_backend

    def _load_model(self):
        if self.config.intrinsics_backend in ("msr", "none"):
            self._active_backend = self.config.intrinsics_backend
            return None

        import torch
        from diffusers import MarigoldIntrinsicsPipeline

        model_id = (
            self.config.marigold_appearance_model_id
            if self.config.intrinsics_backend == "marigold_appearance"
            else self.config.marigold_lighting_model_id
        )
        device = self.config.resolve_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            pipe = MarigoldIntrinsicsPipeline.from_pretrained(
                model_id,
                variant="fp16" if device == "cuda" else None,
                torch_dtype=dtype,
            )
            self._active_backend = self.config.intrinsics_backend
            return pipe
        except Exception as exc:
            logger.warning("Marigold IID unavailable (%s); falling back to Multi-Scale Retinex.", exc)
            self._active_backend = "msr"
            return None

    def _predict_scene(self, pipe, image: Image.Image) -> SceneIntrinsics:
        if pipe is None or self._active_backend == "msr":
            return multi_scale_retinex(image)

        orig_size = image.size
        out = pipe(
            image.convert("RGB"),
            num_inference_steps=self.config.marigold_denoising_steps,
            ensemble_size=self.config.marigold_ensemble_size,
        )
        vis = pipe.image_processor.visualize_intrinsics(out.prediction, pipe.target_properties)[0]

        def _get_map(keys: Tuple[str, ...], fallback_val: int) -> Image.Image:
            for k in keys:
                if k in vis and vis[k] is not None:
                    img = vis[k].convert("RGB")
                    if img.size != orig_size:
                        img = img.resize(orig_size, Image.Resampling.LANCZOS)
                    return img
            return Image.new("RGB", orig_size, (fallback_val, fallback_val, fallback_val))

        albedo = _get_map(("albedo",), 128)
        shading = _get_map(("shading", "roughness"), 200)
        residual = _get_map(("residual", "metallicity"), 0)
        return SceneIntrinsics(albedo=albedo, shading=shading, residual=residual)

    def decompose_scene_and_layers(
        self,
        original_image: Image.Image,
        clean_background: Image.Image,
        layers: List[DecomposedLayer],
    ) -> Tuple[Optional[SceneIntrinsics], List[DecomposedLayer]]:
        """Run Marigold IID on original scene & clean background, then mask per layer."""
        if self.config.intrinsics_backend == "none":
            return None, layers

        cache_key = f"intrinsics:{self.config.intrinsics_backend}"
        with self.cache.use(cache_key, self._load_model) as pipe:
            scene_iid = self._predict_scene(pipe, original_image)
            bg_iid = self._predict_scene(pipe, clean_background)

        for layer in layers:
            layer.albedo = _apply_alpha(scene_iid.albedo, layer.alpha_mask)
            layer.shading = _apply_alpha(scene_iid.shading, layer.alpha_mask)
            layer.residual = _apply_alpha(scene_iid.residual, layer.alpha_mask)

        return bg_iid, layers
