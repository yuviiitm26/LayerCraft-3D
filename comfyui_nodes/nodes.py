"""Drop-in ComfyUI nodes wrapping LayerCraft 3D decomposition, prompt editing, .PSD & .GLB export."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from src.config import get_profile_config
from src.exporters.compositing import recomposite_scene
from src.exporters.glb_exporter import export_scene_to_glb
from src.exporters.psd_exporter import export_scene_to_psd
from src.pipeline import LayerCraftPipeline
from src.prompt_editor import parse_prompt_rules
from src.types import SceneDecomposition


def _tensor_to_pil(image_tensor) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor [B, H, W, C] float32 in [0, 1] to PIL RGB."""
    arr = np.asarray(image_tensor)
    if arr.ndim == 4:
        arr = arr[0]
    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _pil_to_tensor(image: Image.Image):
    """Convert a PIL RGB image to a ComfyUI IMAGE tensor [1, H, W, C] float32 in [0, 1]."""
    arr = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
    batched = arr[None, ...]
    try:
        import torch

        return torch.from_numpy(batched)
    except ImportError:
        return batched


class LayerCraftDecompose:
    """Decompose a flat ComfyUI IMAGE into depth-sorted RGBA layers, clean BG & depth map."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": False}),
                "profile": (["auto", "a100_max", "l4_balanced", "t4_compat", "cpu_fast"],),
                "inpainter": (["lama", "sdxl", "flux", "opencv"],),
                "depth_model": (["depth_pro", "depth_anything_v2"],),
            }
        }

    RETURN_TYPES = ("LAYERCRAFT_SCENE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("scene", "clean_background", "depth_map", "layer_ids")
    FUNCTION = "decompose"
    CATEGORY = "LayerCraft-3D"

    def decompose(
        self,
        image,
        prompt: str,
        profile: str,
        inpainter: str,
        depth_model: str,
    ) -> Tuple[SceneDecomposition, object, object, str]:
        pil_img = _tensor_to_pil(image)
        cfg = get_profile_config(
            profile,
            inpainter_backend=inpainter,
            depth_backend=depth_model,
        )
        pipe = LayerCraftPipeline(config=cfg)
        scene = pipe.run(pil_img, prompt=prompt, auto_tag=not bool(prompt.strip()))
        ids = ", ".join(l.layer_id for l in sorted(scene.layers, key=lambda x: x.z_index))
        return (
            scene,
            _pil_to_tensor(scene.clean_background),
            _pil_to_tensor(scene.depth_map_visual),
            ids,
        )


class LayerCraftPromptEdit:
    """Edit & relight a decomposed LAYERCRAFT_SCENE by natural-language prompt (<50 ms, 0 GPU)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene": ("LAYERCRAFT_SCENE",),
                "edit_prompt": (
                    "STRING",
                    {
                        "default": "blur background 6px",
                        "multiline": True,
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("edited_image", "actions_applied")
    FUNCTION = "edit"
    CATEGORY = "LayerCraft-3D"

    def edit(self, scene: SceneDecomposition, edit_prompt: str) -> Tuple[object, str]:
        plan = parse_prompt_rules(edit_prompt, scene)
        edited = recomposite_scene(
            scene,
            plan.layer_edits,
            bg_blur=float(plan.bg_blur or 0.0),
            bg_exposure=float(plan.bg_exposure if plan.bg_exposure is not None else 1.0),
        )
        return _pil_to_tensor(edited), " | ".join(plan.actions_summary)


class LayerCraftExportPSD:
    """Export a LAYERCRAFT_SCENE to an editable multi-layer Photoshop .PSD file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene": ("LAYERCRAFT_SCENE",),
                "output_path": ("STRING", {"default": "output/layercraft_scene.psd"}),
                "include_intrinsics": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("psd_path",)
    OUTPUT_NODE = True
    FUNCTION = "export_psd"
    CATEGORY = "LayerCraft-3D"

    def export_psd(
        self,
        scene: SceneDecomposition,
        output_path: str,
        include_intrinsics: bool,
    ) -> Tuple[str]:
        out = export_scene_to_psd(scene, Path(output_path), include_intrinsics=include_intrinsics)
        return (str(out),)


class LayerCraftExportGLB:
    """Export a LAYERCRAFT_SCENE to a Blender/Unity/Unreal-ready glTF 2.0 (.GLB) 3D scene."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene": ("LAYERCRAFT_SCENE",),
                "output_path": ("STRING", {"default": "output/layercraft_scene.glb"}),
                "relief_scale": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.5, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("glb_path",)
    OUTPUT_NODE = True
    FUNCTION = "export_glb"
    CATEGORY = "LayerCraft-3D"

    def export_glb(
        self,
        scene: SceneDecomposition,
        output_path: str,
        relief_scale: float,
    ) -> Tuple[str]:
        out = export_scene_to_glb(scene, Path(output_path), relief_scale=relief_scale)
        return (str(out),)


NODE_CLASS_MAPPINGS = {
    "LayerCraftDecompose": LayerCraftDecompose,
    "LayerCraftPromptEdit": LayerCraftPromptEdit,
    "LayerCraftExportPSD": LayerCraftExportPSD,
    "LayerCraftExportGLB": LayerCraftExportGLB,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LayerCraftDecompose": "LayerCraft 3D: Decompose Image",
    "LayerCraftPromptEdit": "LayerCraft 3D: Prompt Edit & Relight",
    "LayerCraftExportPSD": "LayerCraft 3D: Export Editable .PSD",
    "LayerCraftExportGLB": "LayerCraft 3D: Export 3D .GLB (Blender/Unity)",
}
