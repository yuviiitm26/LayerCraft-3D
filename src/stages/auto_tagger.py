"""Stage 0: Automatic zero-shot scene object inventory using Florence-2."""

from __future__ import annotations

import logging
from typing import Iterable, List, Tuple

from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache
from src.types import DetectedObject

logger = logging.getLogger(__name__)


def filter_foreground_tags(
    raw_labels: Iterable[str],
    blacklist: Iterable[str],
    max_tags: int = 12,
) -> List[str]:
    """Deduplicate detected tags and strip background-like classes."""
    banned = {b.strip().lower() for b in blacklist}
    seen = set()
    kept: List[str] = []
    for raw in raw_labels:
        tag = raw.strip().lower().rstrip(".")
        if not tag or tag in banned or tag in seen:
            continue
        # Reject phrases whose core noun is a banned background token
        if any(tag == b or tag.endswith(f" {b}") for b in banned):
            continue
        seen.add(tag)
        kept.append(tag)
        if len(kept) >= max_tags:
            break
    return kept


class AutoTagger:
    """Uses Microsoft Florence-2 to automatically discover foreground object prompts."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache

    def _load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor

        dtype = self.config.resolve_torch_dtype()
        # Florence-2 works best with float16/bfloat16 on GPU, float32 on CPU
        model = AutoModelForCausalLM.from_pretrained(
            self.config.auto_tagger_model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        processor = AutoProcessor.from_pretrained(
            self.config.auto_tagger_model_id,
            trust_remote_code=True,
        )
        return model, processor

    def suggest_prompt_and_boxes(
        self, image: Image.Image
    ) -> Tuple[str, List[DetectedObject]]:
        """Return a clean Grounding DINO prompt and Florence-2's initial detections."""
        default_prompt = "person. animal. vehicle. furniture. object."
        if self.config.auto_tagger_backend == "none":
            return default_prompt, []

        import torch

        device = self.config.resolve_device()
        dtype = self.config.resolve_torch_dtype()

        try:
            with self.cache.use(f"auto_tagger:{self.config.auto_tagger_model_id}", self._load_model) as (
                model,
                processor,
            ):
                task_prompt = "<OD>"
                inputs = processor(text=task_prompt, images=image, return_tensors="pt")
                inputs = {
                    k: v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device)
                    for k, v in inputs.items()
                }

                with torch.no_grad():
                    generated_ids = model.generate(
                        input_ids=inputs["input_ids"],
                        pixel_values=inputs["pixel_values"],
                        max_new_tokens=512,
                        do_sample=False,
                        num_beams=3,
                    )

                generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
                parsed = processor.post_process_generation(
                    generated_text,
                    task=task_prompt,
                    image_size=(image.width, image.height),
                )
        except Exception as exc:
            logger.warning(
                "Auto-tagger (%s) unavailable in current transformers environment (%s); "
                "falling back to general foreground prompt.",
                self.config.auto_tagger_model_id,
                exc,
            )
            return default_prompt, []

        od_result = parsed.get(task_prompt, {})
        raw_labels = od_result.get("labels", [])
        raw_bboxes = od_result.get("bboxes", [])

        tags = filter_foreground_tags(
            raw_labels,
            blacklist=self.config.background_blacklist,
            max_tags=self.config.max_auto_tags,
        )

        # Keep Florence-2 boxes for filtered foreground tags as a backup signal
        allowed = set(tags)
        detections: List[DetectedObject] = []
        for label, bbox in zip(raw_labels, raw_bboxes):
            norm_label = label.strip().lower()
            if norm_label in allowed and len(bbox) == 4:
                x1, y1, x2, y2 = [float(v) for v in bbox]
                detections.append(
                    DetectedObject(label=norm_label, score=0.80, box_xyxy=(x1, y1, x2, y2))
                )

        if not tags:
            prompt = "person. animal. object. furniture. vehicle."
        else:
            prompt = ". ".join(tags) + "."

        return prompt, detections
