"""Command-line interface for LayerCraft 3D."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from src.config import HardwareProfile, get_profile_config
from src.exporters.camera_3d import CameraPreset, render_camera_animation
from src.exporters.psd_exporter import export_scene_to_psd
from src.exporters.web3d_exporter import export_scene_to_web3d_html
from src.pipeline import LayerCraftPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LayerCraft 3D — Decompose a 2D image into RGBA layers, .PSD, and 3D camera motion."
    )
    parser.add_argument("input_image", type=str, help="Path to the input RGB image.")
    parser.add_argument("--output-dir", type=str, default="outputs/run", help="Directory for deliverables.")
    parser.add_argument("--prompt", type=str, default="", help="Optional object prompt (blank = auto-tag).")
    parser.add_argument("--profile", type=str, default="auto", choices=[p.value for p in HardwareProfile])
    parser.add_argument("--inpainter", type=str, default=None, choices=["lama", "sdxl", "flux", "opencv"])
    parser.add_argument("--depth", type=str, default=None, choices=["depth_pro", "depth_anything_v2"])
    parser.add_argument(
        "--intrinsics",
        type=str,
        default=None,
        choices=["marigold_lighting", "marigold_appearance", "msr", "none"],
    )
    parser.add_argument("--export-psd", action="store_true", help="Export editable Photoshop .psd file.")
    parser.add_argument("--export-web3d", action="store_true", help="Export standalone interactive Three.js 3D HTML viewer.")
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        choices=[p.value for p in CameraPreset],
        help="Render a 3D camera animation preset.",
    )
    parser.add_argument("--camera-format", type=str, default="mp4", choices=["mp4", "gif"])
    args = parser.parse_args()

    overrides = {}
    if args.inpainter:
        overrides["inpainter_backend"] = args.inpainter
    if args.depth:
        overrides["depth_backend"] = args.depth
    if args.intrinsics:
        overrides["intrinsics_backend"] = args.intrinsics

    cfg = get_profile_config(args.profile, **overrides)
    pipe = LayerCraftPipeline(config=cfg)

    img = Image.open(args.input_image).convert("RGB")
    scene = pipe.run(img, prompt=args.prompt, auto_tag=not bool(args.prompt.strip()))

    out_dir = Path(args.output_dir)
    meta_path = scene.save_bundle(out_dir)
    print(f"\nSaved layered bundle & metadata -> {meta_path}")
    print("\nStage Telemetry:")
    print(pd.DataFrame([m.to_dict() for m in scene.stage_metrics]).to_string(index=False))
    print("\nReconstruction Quality:", scene.quality_metrics)

    if args.export_psd:
        psd_path = export_scene_to_psd(scene, out_dir / "scene_layers.psd")
        print(f"Saved editable PSD -> {psd_path}")

    if args.export_web3d:
        html_path = export_scene_to_web3d_html(scene, out_dir / "scene_3d_viewer.html")
        print(f"Saved interactive 3D HTML viewer -> {html_path}")

    if args.camera:
        anim_path = render_camera_animation(
            scene,
            out_dir / f"camera_{args.camera}.{args.camera_format}",
            preset=args.camera,
        )
        print(f"Saved 3D camera animation -> {anim_path}")


if __name__ == "__main__":
    main()
