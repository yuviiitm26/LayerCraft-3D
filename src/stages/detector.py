"""Stage 1: Open-vocabulary object detection with prompt sanitization and NMS."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache
from src.types import DetectedObject


def sanitize_prompt(
    prompt: str,
    blacklist: Iterable[str] = ("background", "backdrop", "sky", "wall", "floor"),
) -> str:
    """Clean and format a user prompt for Grounding DINO.

    Fixes the v2 bug where including 'background.' caused Grounding DINO to box the
    entire image and trigger full-frame Stable Diffusion destruction.
    """
    banned = {b.strip().lower() for b in blacklist}
    # Split on periods, commas, semicolons, or newlines
    raw_terms = [
        chunk.strip().lower()
        for sep_chunk in prompt.replace(",", ".").replace(";", ".").replace("\n", ".").split(".")
        for chunk in [sep_chunk.strip()]
        if chunk.strip()
    ]
    kept: List[str] = []
    seen = set()
    for term in raw_terms:
        if term in banned or term in seen:
            continue
        seen.add(term)
        kept.append(term)

    if not kept:
        kept = ["person", "animal", "object", "furniture", "vehicle"]
    return ". ".join(kept) + "."


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def non_max_suppression(
    detections: List[DetectedObject],
    image_size: tuple[int, int],
    iou_threshold: float = 0.55,
    min_area_ratio: float = 0.004,
    max_area_ratio: float = 0.92,
    max_layers: int = 10,
) -> List[DetectedObject]:
    """Class-agnostic NMS + area filtering to eliminate duplicate/full-frame boxes."""
    width, height = image_size
    total_area = float(max(1, width * height))

    # Filter out tiny noise boxes and full-frame background boxes
    valid: List[DetectedObject] = []
    for det in detections:
        x1, y1, x2, y2 = det.box_xyxy
        x1 = float(np.clip(x1, 0, width))
        y1 = float(np.clip(y1, 0, height))
        x2 = float(np.clip(x2, 0, width))
        y2 = float(np.clip(y2, 0, height))
        area_ratio = (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / total_area
        if min_area_ratio <= area_ratio <= max_area_ratio:
            valid.append(DetectedObject(label=det.label, score=det.score, box_xyxy=(x1, y1, x2, y2)))

    # Sort highest confidence first
    valid.sort(key=lambda d: d.score, reverse=True)

    kept: List[DetectedObject] = []
    for candidate in valid:
        if any(compute_iou(candidate.box_xyxy, prev.box_xyxy) > iou_threshold for prev in kept):
            continue
        kept.append(candidate)
        if len(kept) >= max_layers:
            break
    return kept


class ObjectDetector:
    """Zero-shot object detection using Grounding DINO."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache

    def _load_model(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        processor = AutoProcessor.from_pretrained(self.config.detector_model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(self.config.detector_model_id)
        return model, processor

    def detect(self, image: Image.Image, prompt: str) -> tuple[List[DetectedObject], str]:
        """Run Grounding DINO and return NMS-filtered foreground detections."""
        import torch

        clean_prompt = sanitize_prompt(prompt, blacklist=self.config.background_blacklist)
        device = self.config.resolve_device()

        with self.cache.use(f"detector:{self.config.detector_model_id}", self._load_model) as (
            model,
            processor,
        ):
            inputs = processor(images=image, text=clean_prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)

            # Support both newer transformers (`threshold` + `text_labels`) and older signatures
            try:
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=self.config.box_threshold,
                    text_threshold=self.config.text_threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]
            except TypeError:
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    box_threshold=self.config.box_threshold,
                    text_threshold=self.config.text_threshold,
                    target_sizes=[(image.height, image.width)],
                )[0]

        raw_boxes = results["boxes"].detach().cpu().tolist()
        raw_scores = results["scores"].detach().cpu().tolist()
        raw_labels = results.get("text_labels") or results.get("labels") or []

        banned = {b.strip().lower() for b in self.config.background_blacklist}
        detections: List[DetectedObject] = []
        for box, score, label in zip(raw_boxes, raw_scores, raw_labels):
            label_str = str(label).strip().lower() or "object"
            if label_str in banned:
                continue
            detections.append(
                DetectedObject(
                    label=label_str,
                    score=float(score),
                    box_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )

        filtered = non_max_suppression(
            detections,
            image_size=(image.width, image.height),
            iou_threshold=self.config.nms_iou_threshold,
            min_area_ratio=self.config.min_box_area_ratio,
            max_area_ratio=self.config.max_box_area_ratio,
            max_layers=self.config.max_layers,
        )
        return filtered, clean_prompt
