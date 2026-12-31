"""Hardware profiles and pipeline configuration for Colab Pro (A100/L4) and T4/CPU."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional


class HardwareProfile(str, Enum):
    AUTO = "auto"
    A100_MAX = "a100_max"
    L4_BALANCED = "l4_balanced"
    T4_COMPAT = "t4_compat"
    CPU_FAST = "cpu_fast"


@dataclass
class PipelineConfig:
    """Complete configuration for the LayerCraft 3D decomposition pipeline."""

    # Compute & Memory
    device: str = "auto"  # "auto", "cuda", "mps", "cpu"
    dtype: str = "auto"  # "auto", "bfloat16", "float16", "float32"
    keep_models_in_cpu_ram: bool = True
    empty_cuda_cache_between_stages: bool = True

    # Stage 0: Auto-Tagging (VLM)
    auto_tagger_backend: Literal["florence2", "none"] = "florence2"
    auto_tagger_model_id: str = "microsoft/Florence-2-large"
    max_auto_tags: int = 12

    # Stage 1: Open-Vocab Object Detection
    detector_model_id: str = "IDEA-Research/grounding-dino-base"
    box_threshold: float = 0.28
    text_threshold: float = 0.25
    nms_iou_threshold: float = 0.55
    min_box_area_ratio: float = 0.004  # Ignore tiny noise detections (<0.4% of frame)
    max_box_area_ratio: float = 0.92  # Ignore full-frame "background" false detections
    max_layers: int = 10

    # Stage 2: Segmentation & Matting
    segmenter_backend: Literal["sam2", "sam1"] = "sam2"
    segmenter_model_id: str = "facebook/sam2.1-hiera-large"
    fallback_segmenter_model_id: str = "facebook/sam-vit-base"
    subtract_occluding_masks: bool = True
    use_depth_negative_points: bool = True  # Auto-sample negative bg points inside open boxes (e.g. bike wheels)
    punch_open_structure_holes: bool = True  # Remove trapped background grass/sky inside open frames (bike spokes)
    sam_mask_logit_threshold: float = 1.0  # Stricter logit cutoff (>1.0 vs 0.0) tightens thin-structure edges
    min_mask_pixels: int = 150
    alpha_refinement: Literal["guided", "birefnet", "feather", "none"] = "guided"
    birefnet_model_id: str = "ZhengPeng7/BiRefNet"
    alpha_feather_radius: int = 3

    # Stage 3: Monocular Depth & Focal Length
    depth_backend: Literal["depth_pro", "depth_anything_v2"] = "depth_pro"
    depth_pro_model_id: str = "apple/DepthPro-hf"
    depth_anything_model_id: str = "depth-anything/Depth-Anything-V2-Large-hf"
    depth_percentile: float = 85.0  # Robust representative depth per mask

    # Stage 4: Occlusion Inpainting (True LDI)
    inpainter_backend: Literal["lama", "sdxl", "flux", "opencv"] = "lama"
    sdxl_inpaint_model_id: str = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    flux_fill_model_id: str = "black-forest-labs/FLUX.1-Fill-dev"
    inpaint_dilation_px: int = 15
    inpaint_feather_px: int = 7
    inpaint_steps: int = 24
    inpaint_guidance_scale: float = 7.5
    inpaint_prompt: str = (
        "clean seamless natural background continuation, consistent lighting and texture, photorealistic"
    )
    inpaint_negative_prompt: str = (
        "extra objects, people, animals, text, watermark, artifacts, blurry patches, seams"
    )
    save_intermediate_ldi: bool = True

    # Stage 5: Physics-Based Intrinsic Decomposition
    intrinsics_backend: Literal["marigold_lighting", "marigold_appearance", "msr", "none"] = (
        "marigold_lighting"
    )
    marigold_lighting_model_id: str = "prs-eth/marigold-iid-lighting-v1-1"
    marigold_appearance_model_id: str = "prs-eth/marigold-iid-appearance-v1-1"
    marigold_denoising_steps: int = 4
    marigold_ensemble_size: int = 1

    # Output & Input Hygiene
    max_image_size: Optional[int] = 1600  # Auto-cap huge 12-50MP smartphone photos cleanly
    hf_token: Optional[str] = None
    background_blacklist: tuple[str, ...] = field(
        default_factory=lambda: (
            "background",
            "backdrop",
            "sky",
            "wall",
            "walls",
            "floor",
            "ground",
            "ceiling",
            "scene",
            "room",
            "space",
            "atmosphere",
            "environment",
            "area",
        )
    )

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def resolve_torch_dtype(self):
        import torch

        dev = self.resolve_device()
        if dev == "cpu":
            return torch.float32
        if self.dtype == "bfloat16":
            return torch.bfloat16
        if self.dtype == "float16":
            return torch.float16
        if self.dtype == "float32":
            return torch.float32
        # Auto: prefer bfloat16 on Ampere+ (A100, L4, RTX 30/40), fp16 on Turing (T4)
        if dev == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16


def detect_hardware_profile() -> HardwareProfile:
    """Auto-select the optimal hardware profile from available GPU VRAM."""
    try:
        import torch

        if not torch.cuda.is_available():
            return HardwareProfile.CPU_FAST
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if vram_gb >= 36.0:
            return HardwareProfile.A100_MAX
        if vram_gb >= 20.0:
            return HardwareProfile.L4_BALANCED
        return HardwareProfile.T4_COMPAT
    except Exception:
        return HardwareProfile.CPU_FAST


def get_profile_config(
    profile: HardwareProfile | str = HardwareProfile.AUTO,
    **overrides,
) -> PipelineConfig:
    """Build a tuned PipelineConfig for A100, L4, T4, or CPU."""
    if isinstance(profile, str):
        profile = HardwareProfile(profile.lower())
    if profile == HardwareProfile.AUTO:
        profile = detect_hardware_profile()

    if profile == HardwareProfile.A100_MAX:
        cfg = PipelineConfig(
            dtype="bfloat16",
            keep_models_in_cpu_ram=True,
            detector_model_id="IDEA-Research/grounding-dino-base",
            segmenter_backend="sam2",
            segmenter_model_id="facebook/sam2.1-hiera-large",
            depth_backend="depth_pro",
            inpainter_backend="sdxl",  # Default ungated SOTA; switch to "flux" if HF_TOKEN set
            inpaint_steps=28,
            intrinsics_backend="marigold_lighting",
            marigold_denoising_steps=4,
            marigold_ensemble_size=3,
        )
    elif profile == HardwareProfile.L4_BALANCED:
        cfg = PipelineConfig(
            dtype="bfloat16",
            keep_models_in_cpu_ram=True,
            detector_model_id="IDEA-Research/grounding-dino-base",
            segmenter_backend="sam2",
            segmenter_model_id="facebook/sam2.1-hiera-large",
            depth_backend="depth_pro",
            inpainter_backend="lama",
            inpaint_steps=20,
            intrinsics_backend="marigold_lighting",
            marigold_denoising_steps=4,
            marigold_ensemble_size=1,
        )
    elif profile == HardwareProfile.T4_COMPAT:
        cfg = PipelineConfig(
            dtype="float16",
            keep_models_in_cpu_ram=False,
            detector_model_id="IDEA-Research/grounding-dino-tiny",
            segmenter_backend="sam1",
            segmenter_model_id="facebook/sam-vit-base",
            depth_backend="depth_anything_v2",
            depth_anything_model_id="depth-anything/Depth-Anything-V2-Small-hf",
            inpainter_backend="lama",
            intrinsics_backend="marigold_lighting",
            marigold_denoising_steps=2,
            marigold_ensemble_size=1,
        )
    else:  # CPU_FAST
        cfg = PipelineConfig(
            device="cpu",
            dtype="float32",
            keep_models_in_cpu_ram=False,
            auto_tagger_backend="none",
            detector_model_id="IDEA-Research/grounding-dino-tiny",
            segmenter_backend="sam1",
            segmenter_model_id="facebook/sam-vit-base",
            depth_backend="depth_anything_v2",
            depth_anything_model_id="depth-anything/Depth-Anything-V2-Small-hf",
            inpainter_backend="opencv",
            intrinsics_backend="msr",
        )

    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown PipelineConfig option: {key!r}")
        setattr(cfg, key, value)
    return cfg
