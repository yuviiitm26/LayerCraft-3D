"""Unified LayerCraft 3D orchestration pipeline."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from src.config import HardwareProfile, PipelineConfig, get_profile_config
from src.exporters.compositing import compute_reconstruction_metrics, recomposite_scene
from src.memory import ModelCache, VRAMProfiler
from src.stages.auto_tagger import AutoTagger
from src.stages.depth import DepthEstimator, compute_layer_depth_score
from src.stages.detector import ObjectDetector, non_max_suppression
from src.stages.inpainter import OcclusionInpainter
from src.stages.intrinsics import IntrinsicDecomposer
from src.stages.segmenter import (
    LayerSegmenter,
    apply_mask_hierarchy,
    build_rgba_layer,
    punch_interior_background_holes,
    refine_alpha_mask,
    rescue_thin_protrusions,
)
from src.types import (
    DecomposedLayer,
    DetectedObject,
    SceneDecomposition,
    sanitize_label,
)

logger = logging.getLogger(__name__)


class LayerCraftPipeline:
    """Zero-shot Layered Image Decomposition Pipeline (v3)."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        profile: HardwareProfile | str = HardwareProfile.AUTO,
    ) -> None:
        self.config = config or get_profile_config(profile)
        self.device = self.config.resolve_device()
        self.cache = ModelCache(
            device=self.device,
            keep_in_cpu_ram=self.config.keep_models_in_cpu_ram,
        )

        self.auto_tagger = AutoTagger(self.config, self.cache)
        self.detector = ObjectDetector(self.config, self.cache)
        self.segmenter = LayerSegmenter(self.config, self.cache)
        self.depth_estimator = DepthEstimator(self.config, self.cache)
        self.inpainter = OcclusionInpainter(self.config, self.cache)
        self.intrinsics = IntrinsicDecomposer(self.config, self.cache)

    def clear_cache(self) -> None:
        """Release all cached models from CPU RAM and GPU VRAM."""
        self.cache.clear_all()

    def run(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        auto_tag: bool = True,
        run_intrinsics: bool = True,
    ) -> SceneDecomposition:
        """Decompose a flat RGB image into depth-sorted RGBA layers, clean BG & intrinsics."""
        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
        if self.config.max_image_size and max(rgb_image.size) > self.config.max_image_size:
            rgb_image = rgb_image.copy()
            rgb_image.thumbnail(
                (self.config.max_image_size, self.config.max_image_size),
                Image.Resampling.LANCZOS,
            )
        image_np = np.array(rgb_image, dtype=np.uint8)
        profiler = VRAMProfiler(device=self.device)

        # Stage 0: Automatic scene inventory (if user left prompt blank)
        florence_fallback_boxes: List[DetectedObject] = []
        effective_prompt = (prompt or "").strip()
        if not effective_prompt and auto_tag and self.config.auto_tagger_backend != "none":
            with profiler.track("0. Auto-Tagger (Florence-2)"):
                effective_prompt, florence_fallback_boxes = (
                    self.auto_tagger.suggest_prompt_and_boxes(rgb_image)
                )
        elif not effective_prompt:
            effective_prompt = "person. animal. vehicle. furniture. object."

        # Stage 1: Open-vocabulary detection + NMS
        with profiler.track("1. Detection (Grounding DINO + NMS)"):
            detections, clean_prompt = self.detector.detect(rgb_image, effective_prompt)
            if not detections and florence_fallback_boxes:
                logger.info("Grounding DINO found 0 boxes; falling back to Florence-2 detections.")
                detections = non_max_suppression(
                    florence_fallback_boxes,
                    image_size=rgb_image.size,
                    iou_threshold=self.config.nms_iou_threshold,
                    min_area_ratio=self.config.min_box_area_ratio,
                    max_area_ratio=self.config.max_box_area_ratio,
                    max_layers=self.config.max_layers,
                )

        # Stage 3 runs BEFORE final RGBA extraction so we can sort Z-order & subtract occluders!
        with profiler.track(f"2. Depth & FOV ({self.config.depth_backend})"):
            depth_result = self.depth_estimator.estimate(rgb_image)

        if not detections:
            return SceneDecomposition(
                original_image=rgb_image,
                clean_background=rgb_image.copy(),
                layers=[],
                depth_map_normalized=depth_result.normalized_depth,
                depth_map_visual=depth_result.depth_visual,
                prompt_used=clean_prompt,
                metric_depth_map_m=depth_result.metric_depth_m,
                focal_length_px=depth_result.focal_length_px,
                stage_metrics=profiler.metrics,
                quality_metrics={"reconstruction_psnr": 100.0, "reconstruction_ssim": 1.0},
            )

        # Stage 2: Pixel-accurate segmentation (SAM 2.1 / SAM 1) with depth-guided negative points
        with profiler.track(f"3. Segmentation ({self.config.segmenter_backend})"):
            segmented: List[Tuple[DetectedObject, np.ndarray]] = self.segmenter.segment_boxes(
                rgb_image,
                detections,
                normalized_depth=depth_result.normalized_depth,
            )

        # Compute Z-scores and sort far -> near (ascending depth_score: 0=far, 1=near)
        scored_items = []
        for det, mask in segmented:
            z_score = compute_layer_depth_score(
                depth_result.normalized_depth,
                mask,
                percentile=self.config.depth_percentile,
            )
            metric_m: Optional[float] = None
            if depth_result.metric_depth_m is not None:
                m_vals = depth_result.metric_depth_m[mask]
                if m_vals.size > 0:
                    metric_m = float(np.median(m_vals))
            scored_items.append((z_score, metric_m, det, mask))

        scored_items.sort(key=lambda item: item[0])

        # Refine thin/open structures (bike spokes, rooftop text) before hierarchy subtraction
        if self.config.punch_open_structure_holes:
            refined_items = []
            for z_score, metric_m, det, mask in scored_items:
                cleaned_m = punch_interior_background_holes(
                    image_np, mask, normalized_depth=depth_result.normalized_depth
                )
                if "building" in det.label.lower():
                    cleaned_m = rescue_thin_protrusions(image_np, cleaned_m)
                if int(cleaned_m.sum()) >= self.config.min_mask_pixels:
                    refined_items.append((z_score, metric_m, det, cleaned_m))
            scored_items = refined_items

        # Hierarchical mask subtraction: nearer layers claim shared pixels (prevents halos!)
        raw_masks_far_to_near = [item[3] for item in scored_items]
        if self.config.subtract_occluding_masks and len(raw_masks_far_to_near) > 1:
            cleaned_masks, kept_indices = apply_mask_hierarchy(
                raw_masks_far_to_near,
                min_mask_pixels=self.config.min_mask_pixels,
            )
            scored_items = [
                (
                    scored_items[orig_i][0],
                    scored_items[orig_i][1],
                    scored_items[orig_i][2],
                    clean_m,
                )
                for orig_i, clean_m in zip(kept_indices, cleaned_masks)
            ]

        # Build edge-refined RGBA layers with safe unique slugs
        layers: List[DecomposedLayer] = []
        label_counts: dict[str, int] = {}
        for z_idx, (z_score, metric_m, det, mask) in enumerate(scored_items):
            slug = sanitize_label(det.label)
            count = label_counts.get(slug, 0)
            label_counts[slug] = count + 1
            layer_id = f"{slug}_{count}"

            alpha = refine_alpha_mask(
                image_np,
                mask,
                mode=self.config.alpha_refinement,
                radius=self.config.alpha_feather_radius,
                birefnet_model_id=self.config.birefnet_model_id,
                device=self.device,
            )
            rgba_img = build_rgba_layer(image_np, alpha)

            layers.append(
                DecomposedLayer(
                    z_index=z_idx,
                    label=det.label,
                    layer_id=layer_id,
                    confidence=det.score,
                    box_xyxy=det.box_xyxy,
                    binary_mask=mask,
                    alpha_mask=alpha,
                    rgba_image=rgba_img,
                    depth_score=z_score,
                    metric_depth_m=metric_m,
                )
            )

        # Stage 4: Front-to-back native-resolution LDI inpainting
        with profiler.track(f"4. LDI Inpainting ({self.config.inpainter_backend})"):
            clean_bg, layers = self.inpainter.inpaint_layers_ldi(rgb_image, layers)

        # Stage 5: Physics-based Intrinsic Image Decomposition (Marigold IID / MSR)
        bg_iid = None
        if run_intrinsics and self.config.intrinsics_backend != "none":
            with profiler.track(f"5. Intrinsics ({self.config.intrinsics_backend})"):
                bg_iid, layers = self.intrinsics.decompose_scene_and_layers(
                    rgb_image, clean_bg, layers
                )

        scene = SceneDecomposition(
            original_image=rgb_image,
            clean_background=clean_bg,
            layers=layers,
            depth_map_normalized=depth_result.normalized_depth,
            depth_map_visual=depth_result.depth_visual,
            prompt_used=clean_prompt,
            metric_depth_map_m=depth_result.metric_depth_m,
            focal_length_px=depth_result.focal_length_px,
            bg_albedo=bg_iid.albedo if bg_iid else None,
            bg_shading=bg_iid.shading if bg_iid else None,
            bg_residual=bg_iid.residual if bg_iid else None,
            stage_metrics=profiler.metrics,
        )

        # Automatic self-verification: recomposite all layers over clean BG vs. original
        recomposited = recomposite_scene(scene)
        scene.quality_metrics = compute_reconstruction_metrics(rgb_image, recomposited)
        return scene
