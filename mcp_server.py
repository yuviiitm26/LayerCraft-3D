"""Headless LayerCraft 3D MCP Server (Model Context Protocol).

Allows AI agents (Cursor, Claude Desktop, Antigravity, Windsurf) to autonomously:
  1. Decompose any flat 2D image into depth-sorted RGBA layers + LDI clean background
  2. Edit & relight decomposed scenes via natural-language prompts (0-VRAM or Tiny SLM)
  3. Export editable multi-layer Photoshop `.psd` files
  4. Export Blender/Unity/Unreal-ready `.glb` (glTF 2.0) 3D scenes
  5. Render 6-DOF 3D camera & prompt-directed `.mp4` / `.gif` videos

Usage:
  pip install "layercraft-3d[mcp]"
  python mcp_server.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image

from src.config import get_profile_config
from src.exporters.ae_exporter import export_scene_to_after_effects
from src.exporters.camera_3d import CameraPreset, render_camera_animation
from src.exporters.compositing import recomposite_scene
from src.exporters.glb_exporter import export_scene_to_glb
from src.exporters.ora_exporter import export_scene_to_ora
from src.exporters.psd_exporter import export_scene_to_psd
from src.exporters.video_director import render_prompt_directed_video
from src.exporters.web3d_exporter import export_scene_to_web3d_html, load_scene_from_web3d_html
from src.pipeline import LayerCraftPipeline
from src.prompt_editor import parse_prompt_rules
from src.types import SceneDecomposition


def _load_scene_from_source(
    scene_source: str,
    original_image_path: Optional[str] = None,
) -> SceneDecomposition:
    """Load a decomposed scene from an exported `.html` viewer or saved bundle dir."""
    src = Path(scene_source)
    if src.is_file() and src.suffix.lower() == ".html":
        return load_scene_from_web3d_html(src, original_image_path=original_image_path)

    # Support bundle directory containing metadata.json + layers/ + 01_clean_background.png
    bundle_dir = src if src.is_dir() else src.parent
    html_candidates = list(bundle_dir.glob("*.html"))
    if html_candidates:
        orig_cand = bundle_dir / "00_original.png"
        return load_scene_from_web3d_html(
            html_candidates[0],
            original_image_path=orig_cand if orig_cand.exists() else original_image_path,
        )

    raise FileNotFoundError(
        f"Could not find a LayerCraft .html scene in {scene_source!r}. "
        "Run `decompose_image` first or pass a valid `scene_3d.html` path."
    )


def decompose_image_tool(
    image_path: str,
    output_dir: str = "outputs/mcp_scene",
    prompt: str = "",
    profile: str = "auto",
    inpainter: str = "lama",
) -> str:
    """Decompose a flat 2D image into depth-sorted RGBA layers, clean BG, intrinsics & 3D HTML."""
    img = Image.open(image_path).convert("RGB")
    cfg = get_profile_config(profile, inpainter_backend=inpainter)
    pipe = LayerCraftPipeline(config=cfg)
    scene = pipe.run(img, prompt=prompt, auto_tag=not bool(prompt.strip()))

    out_path = Path(output_dir)
    meta_path = scene.save_bundle(out_path)
    html_path = export_scene_to_web3d_html(scene, out_path / "scene_3d.html")

    return json.dumps(
        {
            "status": "ok",
            "scene_html": str(html_path),
            "metadata_json": str(meta_path),
            "layers": [
                {"z_index": l.z_index, "layer_id": l.layer_id, "label": l.label}
                for l in sorted(scene.layers, key=lambda x: x.z_index)
            ],
            "quality_metrics": scene.quality_metrics,
        },
        indent=2,
    )


def edit_scene_prompt_tool(
    scene_source: str,
    edit_prompt: str,
    output_image_path: str = "outputs/mcp_edited.png",
) -> str:
    """Edit & relight an already-decomposed scene via natural-language prompt (0-GPU <50 ms)."""
    scene = _load_scene_from_source(scene_source)
    plan = parse_prompt_rules(edit_prompt, scene)
    edited = recomposite_scene(
        scene,
        plan.layer_edits,
        bg_blur=float(plan.bg_blur or 0.0),
        bg_exposure=float(plan.bg_exposure if plan.bg_exposure is not None else 1.0),
    )
    out = Path(output_image_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    edited.save(out)
    return json.dumps(
        {
            "status": "ok",
            "output_image": str(out),
            "engine": plan.engine_used,
            "actions": plan.actions_summary,
        },
        indent=2,
    )


def export_psd_tool(
    scene_source: str,
    output_psd_path: str = "outputs/mcp_scene.psd",
    include_intrinsics: bool = True,
) -> str:
    """Export a decomposed scene to an editable multi-layer Photoshop .PSD file."""
    scene = _load_scene_from_source(scene_source)
    out = export_scene_to_psd(scene, output_psd_path, include_intrinsics=include_intrinsics)
    return json.dumps({"status": "ok", "psd_path": str(out), "layers": len(scene.layers)}, indent=2)


def export_glb_3d_tool(
    scene_source: str,
    output_glb_path: str = "outputs/mcp_scene.glb",
    relief_scale: float = 0.35,
) -> str:
    """Export a decomposed scene to a glTF 2.0 binary .GLB 3D scene for Blender/Unity/Unreal."""
    scene = _load_scene_from_source(scene_source)
    out = export_scene_to_glb(scene, output_glb_path, relief_scale=relief_scale)
    return json.dumps(
        {
            "status": "ok",
            "glb_path": str(out),
            "size_kb": round(out.stat().st_size / 1024.0, 1),
            "layers": len(scene.layers),
        },
        indent=2,
    )


def render_3d_video_tool(
    scene_source: str,
    output_video_path: str = "outputs/mcp_camera.mp4",
    preset: str = "orbit",
    edit_prompt: str = "",
    fps: int = 24,
) -> str:
    """Render a 6-DOF 3D camera or prompt-directed animated .MP4 / .GIF video."""
    scene = _load_scene_from_source(scene_source)
    if edit_prompt.strip():
        plan = parse_prompt_rules(edit_prompt, scene)
        plan.animate_edits = True
        if plan.camera_preset is None:
            plan.camera_preset = CameraPreset(preset.lower())
        out = render_prompt_directed_video(scene, plan, output_video_path, fps=fps)
    else:
        out = render_camera_animation(scene, output_video_path, preset=preset, fps=fps)
    return json.dumps({"status": "ok", "video_path": str(out), "preset": preset}, indent=2)


def export_ora_tool(
    scene_source: str,
    output_ora_path: str = "outputs/mcp_scene.ora",
    include_intrinsics: bool = True,
) -> str:
    """Export a decomposed scene to an OpenRaster .ORA file (Krita / GIMP)."""
    scene = _load_scene_from_source(scene_source)
    out = export_scene_to_ora(scene, output_ora_path, include_intrinsics=include_intrinsics)
    return json.dumps({"status": "ok", "ora_path": str(out), "layers": len(scene.layers)}, indent=2)


def export_after_effects_tool(
    scene_source: str,
    output_dir: str = "outputs/mcp_after_effects",
) -> str:
    """Export RGBA layers + 1-click Adobe After Effects .JSX 3D camera auto-importer script."""
    scene = _load_scene_from_source(scene_source)
    jsx = export_scene_to_after_effects(scene, output_dir)
    return json.dumps({"status": "ok", "jsx_script": str(jsx), "layers": len(scene.layers)}, indent=2)


def create_mcp_server() -> Any:
    """Build and register the FastMCP server if the `mcp` SDK is installed."""
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("LayerCraft-3D")
    mcp.tool()(decompose_image_tool)
    mcp.tool()(edit_scene_prompt_tool)
    mcp.tool()(export_psd_tool)
    mcp.tool()(export_ora_tool)
    mcp.tool()(export_glb_3d_tool)
    mcp.tool()(export_after_effects_tool)
    mcp.tool()(render_3d_video_tool)
    return mcp


def main() -> None:
    mcp = create_mcp_server()
    mcp.run()


if __name__ == "__main__":
    main()
