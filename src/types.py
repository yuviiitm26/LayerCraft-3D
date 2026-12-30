"""Core data structures and safe serialization helpers for LayerCraft 3D."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def sanitize_label(label: str, max_len: int = 40) -> str:
    """Convert arbitrary semantic labels into filesystem-safe slugs."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "object"
    return cleaned[:max_len]


@dataclass
class DetectedObject:
    """Single detected object bounding box and confidence score."""

    label: str
    score: float
    box_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel coords

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class DecomposedLayer:
    """Single depth-ordered RGBA layer with optional intrinsic maps and LDI canvas."""

    z_index: int  # 0 = farthest foreground layer, higher = closer to camera
    label: str
    layer_id: str  # Unique filesystem-safe slug, e.g. "cat_0"
    confidence: float
    box_xyxy: Tuple[float, float, float, float]
    binary_mask: np.ndarray  # bool (H, W)
    alpha_mask: np.ndarray  # float32 (H, W) in [0, 1]
    rgba_image: Image.Image  # RGBA PIL Image at original (W, H)
    depth_score: float  # Normalized [0, 1] where 0=far, 1=near
    metric_depth_m: Optional[float] = None  # Meters if Apple Depth Pro was used
    albedo: Optional[Image.Image] = None  # RGBA PIL
    shading: Optional[Image.Image] = None  # RGBA PIL
    residual: Optional[Image.Image] = None  # RGBA PIL (non-diffuse / specular)
    ldi_behind_canvas: Optional[Image.Image] = None  # RGB canvas after peeling this layer

    def to_metadata_dict(self, file_map: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return {
            "z_index": int(self.z_index),
            "layer_id": self.layer_id,
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "box_xyxy": [round(float(v), 2) for v in self.box_xyxy],
            "depth_score": round(float(self.depth_score), 4),
            "metric_depth_m": (
                round(float(self.metric_depth_m), 4)
                if self.metric_depth_m is not None
                else None
            ),
            "mask_coverage_pct": round(float(self.binary_mask.mean() * 100.0), 2),
            "files": file_map or {},
        }


@dataclass
class StageMetrics:
    """Latency and GPU memory telemetry for one pipeline stage."""

    stage_name: str
    latency_sec: float
    residual_vram_mb: float
    peak_vram_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pipeline_stage": self.stage_name,
            "latency_sec": round(float(self.latency_sec), 3),
            "residual_vram_mb": round(float(self.residual_vram_mb), 2),
            "peak_vram_mb": round(float(self.peak_vram_mb), 2),
        }


@dataclass
class SceneDecomposition:
    """Complete output of LayerCraftPipeline for a single input image."""

    original_image: Image.Image
    clean_background: Image.Image
    layers: List[DecomposedLayer]  # Sorted far -> near (ascending z_index)
    depth_map_normalized: np.ndarray  # float32 (H, W) in [0, 1], 1=near
    depth_map_visual: Image.Image  # Colorized depth preview (RGB)
    prompt_used: str
    metric_depth_map_m: Optional[np.ndarray] = None  # float32 (H, W) in meters
    focal_length_px: Optional[float] = None
    bg_albedo: Optional[Image.Image] = None
    bg_shading: Optional[Image.Image] = None
    bg_residual: Optional[Image.Image] = None
    stage_metrics: List[StageMetrics] = field(default_factory=list)
    quality_metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def size(self) -> Tuple[int, int]:
        return self.original_image.size  # (W, H)

    def save_bundle(self, output_dir: str | Path, domain: str = "scene") -> Path:
        """Save all PNG layers, LDI canvases, depth map, and metadata.json cleanly."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        layers_dir = out_path / "layers"
        layers_dir.mkdir(exist_ok=True)
        intrinsics_dir = out_path / "intrinsics"
        intrinsics_dir.mkdir(exist_ok=True)

        orig_file = "00_original.png"
        bg_file = "01_clean_background.png"
        depth_file = "02_depth_map.png"

        self.original_image.save(out_path / orig_file)
        self.clean_background.save(out_path / bg_file)
        self.depth_map_visual.save(out_path / depth_file)

        bg_files: Dict[str, str] = {"rgb": bg_file}
        if self.bg_albedo is not None:
            f = "intrinsics/bg_albedo.png"
            self.bg_albedo.save(out_path / f)
            bg_files["albedo"] = f
        if self.bg_shading is not None:
            f = "intrinsics/bg_shading.png"
            self.bg_shading.save(out_path / f)
            bg_files["shading"] = f
        if self.bg_residual is not None:
            f = "intrinsics/bg_residual.png"
            self.bg_residual.save(out_path / f)
            bg_files["residual"] = f

        stack_meta: List[Dict[str, Any]] = []
        for layer in sorted(self.layers, key=lambda l: l.z_index):
            prefix = f"z{layer.z_index:02d}_{layer.layer_id}"
            file_map: Dict[str, str] = {}

            rgba_rel = f"layers/{prefix}_rgba.png"
            layer.rgba_image.save(out_path / rgba_rel)
            file_map["rgba"] = rgba_rel

            if layer.albedo is not None:
                rel = f"intrinsics/{prefix}_albedo.png"
                layer.albedo.save(out_path / rel)
                file_map["albedo"] = rel
            if layer.shading is not None:
                rel = f"intrinsics/{prefix}_shading.png"
                layer.shading.save(out_path / rel)
                file_map["shading"] = rel
            if layer.residual is not None:
                rel = f"intrinsics/{prefix}_residual.png"
                layer.residual.save(out_path / rel)
                file_map["residual"] = rel
            if layer.ldi_behind_canvas is not None:
                ldi_dir = out_path / "ldi_canvases"
                ldi_dir.mkdir(exist_ok=True)
                rel = f"ldi_canvases/{prefix}_behind.png"
                layer.ldi_behind_canvas.save(out_path / rel)
                file_map["ldi_behind"] = rel

            stack_meta.append(layer.to_metadata_dict(file_map=file_map))

        metadata = {
            "version": "3.0.0",
            "domain": domain,
            "width": self.original_image.width,
            "height": self.original_image.height,
            "prompt_used": self.prompt_used,
            "focal_length_px": (
                round(float(self.focal_length_px), 2)
                if self.focal_length_px is not None
                else None
            ),
            "original_file": orig_file,
            "depth_file": depth_file,
            "background_files": bg_files,
            "layers": stack_meta,
            "stage_metrics": [m.to_dict() for m in self.stage_metrics],
            "quality_metrics": {k: round(float(v), 4) for k, v in self.quality_metrics.items()},
        }

        meta_path = out_path / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return meta_path
