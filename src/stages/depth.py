"""Stage 3: Metric depth & focal length estimation (Apple Depth Pro / Depth Anything V2)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache

logger = logging.getLogger(__name__)


@dataclass
class DepthEstimationResult:
    """Unified depth estimation output across metric and relative depth models."""

    normalized_depth: np.ndarray  # float32 (H, W) in [0, 1], 0.0 = farthest, 1.0 = closest
    depth_visual: Image.Image  # RGB colorized depth map
    metric_depth_m: Optional[np.ndarray] = None  # float32 (H, W) in meters (Depth Pro)
    focal_length_px: Optional[float] = None  # Estimated horizontal focal length in pixels


def normalize_depth_map(raw_depth: np.ndarray, is_metric_distance: bool) -> np.ndarray:
    """Normalize depth to [0, 1] where 0.0 = farthest background and 1.0 = closest foreground.

    * Apple Depth Pro outputs metric distance in meters (SMALLER = CLOSER) -> invert first.
    * Depth Anything V2 outputs relative disparity (LARGER = CLOSER) -> preserve direction.
    """
    arr = np.asarray(raw_depth, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if is_metric_distance:
        safe_dist = np.clip(arr, 1e-3, 1e4)
        disparity = 1.0 / safe_dist
    else:
        disparity = arr

    lo = float(np.percentile(disparity, 2.0))
    hi = float(np.percentile(disparity, 98.0))
    if hi - lo < 1e-6:
        return np.zeros_like(disparity, dtype=np.float32)

    norm = np.clip((disparity - lo) / (hi - lo), 0.0, 1.0)
    return norm.astype(np.float32)


def colorize_depth_map(normalized_depth: np.ndarray) -> Image.Image:
    """Render a high-contrast INFERNO depth preview (bright = close, dark = far)."""
    depth_u8 = np.clip(normalized_depth * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def compute_layer_depth_score(
    normalized_depth: np.ndarray,
    binary_mask: np.ndarray,
    percentile: float = 85.0,
) -> float:
    """Compute robust Z-rank score for a masked layer (higher = closer to camera)."""
    vals = normalized_depth[binary_mask]
    if vals.size == 0:
        return 0.0
    return float(np.percentile(vals, percentile))


class DepthEstimator:
    """Estimates monocular depth + camera focal length via Depth Pro or Depth Anything V2."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache
        self._active_backend: str = config.depth_backend

    def _load_model(self):
        if self.config.depth_backend == "depth_pro":
            try:
                from transformers import DepthProForDepthEstimation, DepthProImageProcessor

                processor = DepthProImageProcessor.from_pretrained(self.config.depth_pro_model_id)
                model = DepthProForDepthEstimation.from_pretrained(
                    self.config.depth_pro_model_id,
                    torch_dtype=self.config.resolve_torch_dtype(),
                )
                self._active_backend = "depth_pro"
                return model, processor
            except Exception as exc:
                logger.warning(
                    "Apple Depth Pro unavailable (%s); falling back to %s.",
                    exc,
                    self.config.depth_anything_model_id,
                )

        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        processor = AutoImageProcessor.from_pretrained(self.config.depth_anything_model_id)
        model = AutoModelForDepthEstimation.from_pretrained(self.config.depth_anything_model_id)
        self._active_backend = "depth_anything_v2"
        return model, processor

    def estimate(self, image: Image.Image) -> DepthEstimationResult:
        """Predict normalized depth map, plus metric depth and focal length when available."""
        import torch

        device = self.config.resolve_device()
        cache_key = f"depth:{self.config.depth_backend}"

        with self.cache.use(cache_key, self._load_model) as (model, processor):
            if self._active_backend == "depth_pro":
                inputs = processor(images=image, return_tensors="pt").to(device)
                model_dtype = next(model.parameters()).dtype
                inputs = {
                    k: v.to(dtype=model_dtype) if v.is_floating_point() else v
                    for k, v in inputs.items()
                }
                with torch.no_grad():
                    outputs = model(**inputs)

                post = processor.post_process_depth_estimation(
                    outputs,
                    target_sizes=[(image.height, image.width)],
                )[0]

                metric_depth = post["predicted_depth"].detach().float().cpu().numpy()
                focal_px = post.get("focal_length")
                if focal_px is not None:
                    focal_px = float(
                        focal_px.item() if hasattr(focal_px, "item") else focal_px
                    )
                else:
                    focal_px = float(0.85 * max(image.width, image.height))

                norm_depth = normalize_depth_map(metric_depth, is_metric_distance=True)
                return DepthEstimationResult(
                    normalized_depth=norm_depth,
                    depth_visual=colorize_depth_map(norm_depth),
                    metric_depth_m=metric_depth.astype(np.float32),
                    focal_length_px=focal_px,
                )

            # Depth Anything V2 (relative disparity: higher = closer)
            inputs = processor(images=image, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                predicted = outputs.predicted_depth

            depth_map = (
                torch.nn.functional.interpolate(
                    predicted.unsqueeze(1),
                    size=(image.height, image.width),
                    mode="bicubic",
                    align_corners=False,
                )
                .squeeze()
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            norm_depth = normalize_depth_map(depth_map, is_metric_distance=False)
            est_focal = float(0.85 * max(image.width, image.height))
            return DepthEstimationResult(
                normalized_depth=norm_depth,
                depth_visual=colorize_depth_map(norm_depth),
                metric_depth_m=None,
                focal_length_px=est_focal,
            )
