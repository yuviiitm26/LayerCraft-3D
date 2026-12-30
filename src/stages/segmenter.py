"""Stage 2: Pixel-accurate segmentation (SAM 2.1 / SAM 1), guided alpha matting & mask hierarchy."""

from __future__ import annotations

import logging
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache
from src.types import DetectedObject

logger = logging.getLogger(__name__)


def guided_filter_alpha(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
) -> np.ndarray:
    """Edge-preserving Guided Filter (He et al.) to refine SAM mask alpha edges.

    Unlike naive Gaussian blur (which leaks background color halos onto object edges),
    guided filtering snaps alpha transitions to true RGB image edges.
    """
    guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src = binary_mask.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_Ip = corr_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    alpha = np.clip(mean_a * guide + mean_b, 0.0, 1.0)
    # Keep solid interior opaque and pure exterior zero; refine only boundary band
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    mask_u8 = binary_mask.astype(np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1) > 0
    dilated = cv2.dilate(mask_u8, kernel, iterations=1) > 0
    alpha = np.where(eroded, 1.0, np.where(dilated, alpha, 0.0))
    return alpha.astype(np.float32)


def refine_alpha_mask(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    mode: str = "guided",
    radius: int = 3,
) -> np.ndarray:
    """Produce a refined float32 alpha matte in [0, 1]."""
    if mode == "none":
        return binary_mask.astype(np.float32)
    if mode == "feather":
        k = max(3, radius * 2 + 1)
        blurred = cv2.GaussianBlur(binary_mask.astype(np.float32), (k, k), 0)
        return np.clip(blurred, 0.0, 1.0)
    return guided_filter_alpha(image_rgb, binary_mask, radius=max(2, radius))


def build_rgba_layer(image_rgb: np.ndarray, alpha_mask: np.ndarray) -> Image.Image:
    """Create a clean RGBA PIL image with zeroed RGB in fully transparent regions."""
    rgba = np.zeros((*image_rgb.shape[:2], 4), dtype=np.uint8)
    visible = alpha_mask > 1e-3
    rgba[..., :3] = np.where(visible[..., None], image_rgb, 0)
    rgba[..., 3] = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def apply_mask_hierarchy(
    masks_far_to_near: List[np.ndarray],
    min_mask_pixels: int = 150,
) -> Tuple[List[np.ndarray], List[int]]:
    """Subtract occluding closer masks from farther layers to prevent ghost halos.

    Args:
        masks_far_to_near: Boolean masks sorted ascending by Z-index (farthest first).
        min_mask_pixels: Drop layers completely occluded below this pixel threshold.

    Returns:
        (cleaned_masks, kept_original_indices) preserving far -> near order.
    """
    if not masks_far_to_near:
        return [], []

    height, width = masks_far_to_near[0].shape
    occluder_union = np.zeros((height, width), dtype=bool)
    cleaned_reversed: List[Tuple[int, np.ndarray]] = []

    # Traverse front-to-back so nearer objects claim shared pixels
    for idx in range(len(masks_far_to_near) - 1, -1, -1):
        mask = masks_far_to_near[idx].astype(bool)
        disjoint_mask = mask & (~occluder_union)
        if int(disjoint_mask.sum()) >= min_mask_pixels:
            cleaned_reversed.append((idx, disjoint_mask))
            occluder_union |= disjoint_mask

    cleaned_reversed.reverse()
    kept_indices = [idx for idx, _ in cleaned_reversed]
    cleaned_masks = [m for _, m in cleaned_reversed]
    return cleaned_masks, kept_indices


class LayerSegmenter:
    """Extracts per-object binary masks using SAM 2.1 Large (with SAM 1 fallback)."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache
        self._active_backend: str = config.segmenter_backend

    def _load_model(self):
        if self.config.segmenter_backend == "sam2":
            try:
                from transformers import Sam2Model, Sam2Processor

                processor = Sam2Processor.from_pretrained(self.config.segmenter_model_id)
                model = Sam2Model.from_pretrained(self.config.segmenter_model_id)
                self._active_backend = "sam2"
                return model, processor
            except Exception as exc:
                logger.warning(
                    "SAM 2.1 unavailable (%s); falling back to %s.",
                    exc,
                    self.config.fallback_segmenter_model_id,
                )

        from transformers import SamModel, SamProcessor

        model_id = (
            self.config.segmenter_model_id
            if self.config.segmenter_backend == "sam1"
            else self.config.fallback_segmenter_model_id
        )
        processor = SamProcessor.from_pretrained(model_id)
        model = SamModel.from_pretrained(model_id)
        self._active_backend = "sam1"
        return model, processor

    def segment_boxes(
        self, image: Image.Image, detections: List[DetectedObject]
    ) -> List[Tuple[DetectedObject, np.ndarray]]:
        """Generate one boolean (H, W) mask per detected bounding box."""
        if not detections:
            return []

        import torch

        device = self.config.resolve_device()
        cache_key = f"segmenter:{self.config.segmenter_backend}:{self.config.segmenter_model_id}"
        results: List[Tuple[DetectedObject, np.ndarray]] = []

        with self.cache.use(cache_key, self._load_model) as (model, processor):
            for det in detections:
                # `box` is already 1 level ([x1, y1, x2, y2]), so `[[box]]` is 3 levels:
                # [image_level, box_level, box_coordinates]
                box = [float(v) for v in det.box_xyxy]
                if self._active_backend == "sam2":
                    inputs = processor(
                        images=image,
                        input_boxes=[[box]],
                        return_tensors="pt",
                    ).to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                    masks = processor.post_process_masks(
                        outputs.pred_masks.cpu(),
                        inputs["original_sizes"],
                    )[0]
                    # masks shape is (num_boxes, num_multimask, H, W)
                    mask_candidates = masks[0] if masks.ndim == 4 else masks
                    scores = outputs.iou_scores.detach().cpu().reshape(-1)
                    best_idx = int(scores.argmax().item()) if scores.numel() > 0 else 0
                    mask_np = (mask_candidates[best_idx].numpy() > 0).astype(bool)
                else:
                    try:
                        inputs = processor(
                            images=image,
                            input_boxes=[[box]],
                            return_tensors="pt",
                        ).to(device)
                    except ValueError:
                        inputs = processor(
                            image,
                            input_boxes=[[[box]]],
                            return_tensors="pt",
                        ).to(device)
                    with torch.no_grad():
                        outputs = model(**inputs)
                    masks = processor.image_processor.post_process_masks(
                        outputs.pred_masks.cpu(),
                        inputs["original_sizes"].cpu(),
                        inputs["reshaped_input_sizes"].cpu(),
                    )[0][0]
                    best_idx = int(outputs.iou_scores[0][0].argmax().item())
                    mask_np = (masks[best_idx].numpy() > 0).astype(bool)

                if int(mask_np.sum()) >= self.config.min_mask_pixels:
                    results.append((det, mask_np))

        return results
