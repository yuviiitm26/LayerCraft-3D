"""LayerCraft 3D — Zero-Shot Layered Image Decomposition & 3D Scene Studio."""

from src.config import HardwareProfile, PipelineConfig, get_profile_config
from src.pipeline import LayerCraftPipeline
from src.types import (
    DecomposedLayer,
    DetectedObject,
    SceneDecomposition,
    StageMetrics,
)

__version__ = "3.0.0"

__all__ = [
    "HardwareProfile",
    "PipelineConfig",
    "get_profile_config",
    "LayerCraftPipeline",
    "DetectedObject",
    "DecomposedLayer",
    "StageMetrics",
    "SceneDecomposition",
]
