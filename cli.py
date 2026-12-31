"""Command-line interface for LayerCraft 3D (single image or batch folder mode)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
from PIL import Image

from src.config import HardwareProfile, get_profile_config
from src.exporters.ae_exporter import export_scene_to_after_effects
from src.exporters.camera_3d import CameraPreset, render_camera_animation
from src.exporters.compositing import recomposite_scene
from src.exporters.glb_exporter import export_scene_to_glb
from src.exporters.ora_exporter import export_scene_to_ora
from src.exporters.psd_exporter import export_scene_to_psd
from src.exporters.video_director import render_prompt_directed_video
from src.exporters.web3d_exporter import export_scene_to_web3d_html
from src.pipeline import LayerCraftPipeline
from src.prompt_editor import TinySLMPromptEditor

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_input_images(input_path: str | Path) -> List[Path]:
    """Return a single image path or all supported images inside a directory."""
    p = Path(input_path)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Input path not found: {input_path}")


def process_single(
    pipe: LayerCraftPipeline,
    img_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> None:
    print(f"\n=== Processing: {img_path.name} -> {out_dir} ===")
    img = Image.open(img_path).convert("RGB")
    scene = pipe.run(img, prompt=args.prompt, auto_tag=not bool(args.prompt.strip()))

    meta_path = scene.save_bundle(out_dir)
    print(f"Saved layered bundle & metadata -> {meta_path}")
    print("\nStage Telemetry:")
    print(pd.DataFrame([m.to_dict() for m in scene.stage_metrics]).to_string(index=False))
    print("\nReconstruction Quality:", scene.quality_metrics)

    if args.export_psd:
        psd_path = export_scene_to_psd(scene, out_dir / f"{img_path.stem}_layers.psd")
        print(f"Saved editable PSD -> {psd_path}")

    if args.export_ora:
        ora_path = export_scene_to_ora(scene, out_dir / f"{img_path.stem}_layers.ora")
        print(f"Saved OpenRaster ORA (Krita/GIMP) -> {ora_path}")

    if args.export_glb:
        glb_path = export_scene_to_glb(scene, out_dir / f"{img_path.stem}_3d.glb")
        print(f"Saved 3D glTF binary (Blender/Unity/Unreal) -> {glb_path}")

    if args.export_ae:
        jsx_path = export_scene_to_after_effects(scene, out_dir / "after_effects")
        print(f"Saved After Effects 3D script -> {jsx_path}")

    if args.export_web3d:
        html_path = export_scene_to_web3d_html(scene, out_dir / f"{img_path.stem}_3d_viewer.html")
        print(f"Saved interactive 3D HTML viewer -> {html_path}")

    if args.camera:
        anim_path = render_camera_animation(
            scene,
            out_dir / f"camera_{args.camera}.{args.camera_format}",
            preset=args.camera,
        )
        print(f"Saved 3D camera animation -> {anim_path}")

    if args.edit_prompt.strip():
        editor = TinySLMPromptEditor(cache=pipe.cache, device=pipe.device)
        plan = editor.plan_edits(args.edit_prompt, scene, use_tiny_slm=args.use_tiny_slm)
        edited_img = recomposite_scene(
            scene,
            plan.layer_edits,
            bg_blur=float(plan.bg_blur or 0.0),
            bg_exposure=float(plan.bg_exposure if plan.bg_exposure is not None else 1.0),
        )
        edited_path = out_dir / f"{img_path.stem}_prompt_edited.png"
        edited_img.save(edited_path)
        print(f"Applied prompt edits ({plan.engine_used}): {plan.actions_summary}")
        print(f"Saved edited image -> {edited_path}")
        if plan.animate_edits or plan.camera_preset is not None:
            vid_path = render_prompt_directed_video(
                scene, plan, out_dir / f"{img_path.stem}_prompt_video.{args.camera_format}"
            )
            print(f"Saved prompt-directed 3D video -> {vid_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LayerCraft 3D — Single image or batch folder decomposition into .PSD, .ORA, .GLB, After Effects .JSX & 3D video."
    )
    parser.add_argument("input_path", type=str, help="Path to an image file OR a folder of images (batch mode).")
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
    parser.add_argument("--export-ora", action="store_true", help="Export OpenRaster .ora file (Krita/GIMP).")
    parser.add_argument("--export-glb", action="store_true", help="Export glTF 2.0 binary .glb 3D scene (Blender/Unity/Unreal).")
    parser.add_argument("--export-ae", action="store_true", help="Export Adobe After Effects 3D auto-importer .jsx script.")
    parser.add_argument("--export-web3d", action="store_true", help="Export standalone interactive Three.js 3D HTML viewer.")
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        choices=[p.value for p in CameraPreset],
        help="Render a 3D camera animation preset.",
    )
    parser.add_argument("--camera-format", type=str, default="mp4", choices=["mp4", "gif"])
    parser.add_argument(
        "--edit-prompt",
        type=str,
        default="",
        help="Natural-language edit/video instruction (e.g. 'remove cart, blur background, dolly zoom video').",
    )
    parser.add_argument(
        "--use-tiny-slm",
        action="store_true",
        help="Use optional Qwen2.5-0.5B-Instruct (~1 GB VRAM) for free-form edit prompt parsing.",
    )
    args = parser.parse_args()

    images = collect_input_images(args.input_path)
    if not images:
        raise SystemExit(f"No supported images found in {args.input_path}")

    overrides = {}
    if args.inpainter:
        overrides["inpainter_backend"] = args.inpainter
    if args.depth:
        overrides["depth_backend"] = args.depth
    if args.intrinsics:
        overrides["intrinsics_backend"] = args.intrinsics

    cfg = get_profile_config(args.profile, **overrides)
    pipe = LayerCraftPipeline(config=cfg)

    base_out = Path(args.output_dir)
    is_batch = len(images) > 1
    for img_path in images:
        target_dir = base_out / img_path.stem if is_batch else base_out
        process_single(pipe, img_path, target_dir, args)


if __name__ == "__main__":
    main()
