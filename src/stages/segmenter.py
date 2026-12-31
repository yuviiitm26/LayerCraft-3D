"""Stage 2: Pixel-accurate segmentation (SAM 2.1 / SAM 1), guided alpha matting & mask hierarchy."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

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
    birefnet_model_id: str = "ZhengPeng7/BiRefNet",
    device: str = "cpu",
) -> np.ndarray:
    """Produce a refined float32 alpha matte in [0, 1]."""
    if mode == "none":
        return binary_mask.astype(np.float32)
    if mode == "feather":
        k = max(3, radius * 2 + 1)
        blurred = cv2.GaussianBlur(binary_mask.astype(np.float32), (k, k), 0)
        return np.clip(blurred, 0.0, 1.0)
    if mode == "birefnet":
        try:
            import torch
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation

            ys, xs = np.where(binary_mask)
            if ys.size > 0:
                h, w = binary_mask.shape
                pad = 24
                y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad)
                x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad)
                crop_pil = Image.fromarray(image_rgb[y1:y2, x1:x2], mode="RGB")

                model = AutoModelForImageSegmentation.from_pretrained(
                    birefnet_model_id, trust_remote_code=True
                ).to(device)
                model.eval()
                tf = transforms.Compose(
                    [
                        transforms.Resize((1024, 1024)),
                        transforms.ToTensor(),
                        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                    ]
                )
                inp = tf(crop_pil).unsqueeze(0).to(device)
                with torch.no_grad():
                    preds = model(inp)[-1].sigmoid().cpu()[0, 0].numpy()
                del model
                matte_crop = cv2.resize(preds, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
                full_alpha = np.zeros((h, w), dtype=np.float32)
                # Intersect BiRefNet high-res detail with dilated SAM box mask
                dilated = cv2.dilate(binary_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                full_alpha[y1:y2, x1:x2] = matte_crop
                return np.where(dilated, np.clip(full_alpha, 0.0, 1.0), 0.0).astype(np.float32)
        except Exception as exc:
            logger.warning("BiRefNet matting unavailable (%s); falling back to Guided Filter.", exc)
    return guided_filter_alpha(image_rgb, binary_mask, radius=max(2, radius))


def build_rgba_layer(image_rgb: np.ndarray, alpha_mask: np.ndarray) -> Image.Image:
    """Create a clean RGBA PIL image with zeroed RGB in fully transparent regions."""
    rgba = np.zeros((*image_rgb.shape[:2], 4), dtype=np.uint8)
    visible = alpha_mask > 1e-3
    rgba[..., :3] = np.where(visible[..., None], image_rgb, 0)
    rgba[..., 3] = np.clip(alpha_mask * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def punch_interior_background_holes(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    normalized_depth: Optional[np.ndarray] = None,
    lab_threshold: float = 18.0,
    depth_gap: float = 0.12,
) -> np.ndarray:
    """Remove trapped background pixels (e.g. grass/curb inside bicycle wheels) from a mask.

    Compares interior pixels against the surrounding background ring in CIE-LAB color space
    (and optionally depth). Pixels closely matching the exterior background ring are punched
    out cleanly without needing manual negative clicks or extra neural models.
    """
    mask_u8 = binary_mask.astype(np.uint8)
    if int(mask_u8.sum()) < 200:
        return binary_mask

    h, w = mask_u8.shape
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    outer_ring = (cv2.dilate(mask_u8, ring_k, iterations=1) - mask_u8) > 0
    if int(outer_ring.sum()) < 50:
        return binary_mask

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ring_lab = lab[outer_ring]

    # Estimate up to 2 dominant exterior background colors (e.g. green grass + gray curb)
    # using fast deterministic quantile/k-means clustering on the outer ring
    sample_step = max(1, len(ring_lab) // 600)
    samples = ring_lab[::sample_step].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
    k_clusters = min(3, max(1, len(samples) // 30))
    _, _, centers = cv2.kmeans(
        samples, k_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )

    # Distance of each masked pixel to the nearest exterior background cluster center
    ys, xs = np.where(binary_mask)
    fg_lab = lab[ys, xs]  # (N, 3)
    dists = np.min(
        np.linalg.norm(fg_lab[:, None, :] - centers[None, :, :], axis=-1),
        axis=1,
    )
    is_bg_color = dists < lab_threshold

    if normalized_depth is not None:
        ring_depth = float(np.median(normalized_depth[outer_ring]))
        fg_depth = normalized_depth[ys, xs]
        fg_ref = float(np.percentile(fg_depth, 75.0))
        # Punch pixel if its color matches outer background AND it sits near background depth
        is_bg_depth = (fg_depth < (fg_ref - depth_gap)) | (np.abs(fg_depth - ring_depth) < 0.08)
        punch = is_bg_color & is_bg_depth
    else:
        # Without depth, protect dark foreground structures (e.g. black rubber tires/spokes)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        punch = is_bg_color & (gray[ys, xs] >= 58)

    # Protect against punching >55% of a solid object that naturally blends with its background
    if float(punch.mean()) > 0.55:
        return binary_mask

    cleaned = binary_mask.copy()
    cleaned[ys[punch], xs[punch]] = False
    # Remove tiny 1-2px speckles left behind after punching
    cleaned_u8 = cv2.morphologyEx(
        cleaned.astype(np.uint8),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    return cleaned_u8 > 0


def rescue_thin_protrusions(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    band_height_px: int = 24,
    sky_contrast_threshold: float = 28.0,
) -> np.ndarray:
    """Attach thin freestanding rooftop protrusions (e.g. 'KCB' roof letters) to a mask.

    Traces the per-column top silhouette (handles sloped/perspective rooflines AND uneven
    storm-cloud skies!) by comparing each column's narrow rooftop strip against the local
    sky brightness immediately above that exact column.
    """
    ys, xs = np.where(binary_mask)
    if ys.size < 200:
        return binary_mask

    h, w = binary_mask.shape
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    band_mask = np.zeros((h, w), dtype=bool)
    protrusions = np.zeros((h, w), dtype=bool)
    x_min, x_max = int(xs.min()), int(xs.max())

    for x in range(x_min, x_max + 1):
        col_ys = np.where(binary_mask[:, x])[0]
        if col_ys.size == 0:
            continue
        y_top = int(col_ys[0])
        y0 = max(0, y_top - band_height_px)
        sky_y0 = max(0, y0 - 16)
        if y_top - y0 < 4 or y0 - sky_y0 < 4:
            continue

        # Local sky reference directly above this column (immune to clouds elsewhere!)
        local_sky = float(np.median(gray[sky_y0:y0, x]))
        if local_sky < 130.0:
            continue

        band_mask[y0:y_top, x] = True
        col_dark = (local_sky - gray[y0:y_top, x]) > sky_contrast_threshold
        protrusions[y0:y_top, x] = col_dark

    total_band = int(band_mask.sum())
    if total_band < 50:
        return binary_mask

    ratio = float(protrusions.sum()) / float(total_band)
    if not (0.0005 <= ratio <= 0.30):
        return binary_mask

    return binary_mask | protrusions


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


def sample_depth_negative_points(
    normalized_depth: np.ndarray,
    box_xyxy: Tuple[float, float, float, float],
    depth_gap: float = 0.28,
    max_points: int = 3,
) -> List[List[float]]:
    """Auto-sample negative background points inside a box using the Depth Pro map.

    Helps SAM 2.1 punch clean holes through open/thin structures (like bicycle wheels
    and frames) where distant background pixels peek through the foreground object.
    """
    h, w = normalized_depth.shape[:2]
    x1 = max(0, min(w - 1, int(box_xyxy[0])))
    y1 = max(0, min(h - 1, int(box_xyxy[1])))
    x2 = max(x1 + 1, min(w, int(box_xyxy[2])))
    y2 = max(y1 + 1, min(h, int(box_xyxy[3])))

    patch = normalized_depth[y1:y2, x1:x2]
    if patch.size < 100:
        return []

    # Foreground sits at higher normalized depth (closer); trapped background sits lower
    fg_ref = float(np.percentile(patch, 75.0))
    bg_mask = patch < (fg_ref - depth_gap)
    # Require a meaningful trapped background region (3%..45% of box)
    bg_ratio = float(bg_mask.mean())
    if not (0.03 <= bg_ratio <= 0.45):
        return []

    ys, xs = np.where(bg_mask)
    # Pick well-spaced points sorted by farthest depth first
    order = np.argsort(patch[ys, xs])
    chosen: List[List[float]] = []
    min_dist_sq = float(max(12, min(x2 - x1, y2 - y1) // 5)) ** 2

    for idx in order:
        px = float(x1 + xs[idx])
        py = float(y1 + ys[idx])
        if all((px - cx) ** 2 + (py - cy) ** 2 >= min_dist_sq for cx, cy in chosen):
            chosen.append([px, py])
            if len(chosen) >= max_points:
                break
    return chosen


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
        self,
        image: Image.Image,
        detections: List[DetectedObject],
        normalized_depth: Optional[np.ndarray] = None,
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
                neg_pts: List[List[float]] = []
                if normalized_depth is not None and self.config.use_depth_negative_points:
                    neg_pts = sample_depth_negative_points(normalized_depth, det.box_xyxy)

                if self._active_backend == "sam2":
                    if neg_pts:
                        try:
                            inputs = processor(
                                images=image,
                                input_boxes=[[box]],
                                input_points=[[neg_pts]],
                                input_labels=[[[0] * len(neg_pts)]],
                                return_tensors="pt",
                            ).to(device)
                        except Exception:
                            inputs = processor(
                                images=image,
                                input_boxes=[[box]],
                                return_tensors="pt",
                            ).to(device)
                    else:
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
                    raw_mask = mask_candidates[best_idx].numpy()
                    if raw_mask.dtype == bool:
                        mask_np = raw_mask
                    else:
                        mask_np = (raw_mask > self.config.sam_mask_logit_threshold).astype(bool)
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
