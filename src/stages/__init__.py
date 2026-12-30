"""Modular vision foundation model stages for LayerCraft 3D."""

from src.stages.auto_tagger import AutoTagger
from src.stages.depth import DepthEstimator, colorize_depth_map, normalize_depth_map
from src.stages.detector import ObjectDetector, non_max_suppression, sanitize_prompt
from src.stages.inpainter import OcclusionInpainter, composite_inpainted_region
from src.stages.intrinsics import IntrinsicDecomposer, multi_scale_retinex
from src.stages.segmenter import LayerSegmenter, apply_mask_hierarchy, guided_filter_alpha

__all__ = [
    "AutoTagger",
    "ObjectDetector",
    "sanitize_prompt",
    "non_max_suppression",
    "LayerSegmenter",
    "guided_filter_alpha",
    "apply_mask_hierarchy",
    "DepthEstimator",
    "normalize_depth_map",
    "colorize_depth_map",
    "OcclusionInpainter",
    "composite_inpainted_region",
    "IntrinsicDecomposer",
    "multi_scale_retinex",
]
