"""Run 3 Industry-Relevant Showcase Experiments for LayerCraft-3D v4.0.

Demonstrates real commercial use cases end-to-end:
  1. E-Commerce Product Ad   -> Instant .PSD, .GLB (Blender/WebAR), DSLR bokeh, warm sunset relighting & 3D Orbit
  2. Automotive Commercial   -> Vehicle isolation, clean street LDI inpainting, After Effects .JSX & Hitchcock Dolly Zoom
  3. Editorial / VFX Fur     -> Fine fur matting, physics-based intrinsic relighting, OpenRaster .ORA & 3D Rack Focus
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from benchmarks.evaluate import fetch_image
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
from src.prompt_editor import parse_prompt_rules

INDUSTRY_CASES: List[Dict[str, Any]] = [
    {
        "id": "ecommerce_product",
        "industry": "E-Commerce & Product Advertising",
        "local_path": "assets/industry_product.jpg",
        "fallback_url": "http://images.cocodataset.org/val2017/000000039769.jpg",
        "detect_prompt": "sneaker. shoe. headphones. plant.",
        "edit_prompt": "remove headphones, blur background 7px, warm sunset on sneaker, orbit 3d video",
        "camera_preset": CameraPreset.ORBIT,
    },
    {
        "id": "automotive_commercial",
        "industry": "Automotive & Motion VFX",
        "local_path": "",
        "fallback_url": "https://huggingface.co/datasets/hf-internal-testing/sam2-fixtures/resolve/main/truck.jpg",
        "detect_prompt": "truck. car.",
        "edit_prompt": "blur background 6px, cool moonlight on truck, dolly zoom video",
        "camera_preset": CameraPreset.DOLLY_ZOOM,
    },
    {
        "id": "editorial_wildlife",
        "industry": "Editorial / Creative VFX (Fine Fur)",
        "local_path": "",
        "fallback_url": "https://huggingface.co/datasets/mishig/sample_images/resolve/main/tiger.jpg",
        "detect_prompt": "tiger.",
        "edit_prompt": "blur background 8px, warm sunset on tiger, rack focus video",
        "camera_preset": CameraPreset.RACK_FOCUS,
    },
]


def _load_case_image(case: Dict[str, Any]) -> Image.Image:
    local_p = Path(case["local_path"]) if case.get("local_path") else None
    if local_p and local_p.exists():
        return Image.open(local_p).convert("RGB")
    return fetch_image(case["fallback_url"])


def run_experiments(
    output_root: str | Path = "outputs/industry_experiments",
    profile: str = "auto",
    inpainter: str = "lama",
    export_all_formats: bool = True,
) -> Path:
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    cfg = get_profile_config(profile, inpainter_backend=inpainter)
    pipeline = LayerCraftPipeline(config=cfg)

    summary_rows: List[Dict[str, Any]] = []

    for case in INDUSTRY_CASES:
        cid = case["id"]
        print(f"\n================ [{case['industry']}] ({cid}) ================")
        img = _load_case_image(case)
        img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)

        scene = pipeline.run(img, prompt=case["detect_prompt"], auto_tag=False)
        case_dir = out_root / cid
        scene.save_bundle(case_dir, domain=cid)

        # Prompt-to-Edit (0 MB VRAM!)
        plan = parse_prompt_rules(case["edit_prompt"], scene)
        edited_img = recomposite_scene(
            scene,
            plan.layer_edits,
            bg_blur=float(plan.bg_blur or 0.0),
            bg_exposure=float(plan.bg_exposure if plan.bg_exposure is not None else 1.0),
        )
        edited_img.save(case_dir / f"{cid}_prompt_edited.png")

        # Save 4-panel visual strip: Original | Metric Depth | Clean LDI BG | Prompt-Edited Ad
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
        for ax, im, title in [
            (axes[0], scene.original_image, "1. Flat 2D Input"),
            (axes[1], scene.depth_map_visual, f"2. Depth ({cfg.depth_backend})"),
            (axes[2], scene.clean_background, f"3. Clean LDI BG ({cfg.inpainter_backend})"),
            (axes[3], edited_img, "4. Prompt-Edited Result (0 GPU)"),
        ]:
            ax.imshow(im)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")
        fig.suptitle(f"{case['industry']} — Prompt: \"{case['edit_prompt']}\"", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(case_dir / f"{cid}_4panel.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        if export_all_formats:
            try:
                export_scene_to_psd(scene, case_dir / f"{cid}_layers.psd")
            except Exception as exc:
                print(f"  PSD skipped: {exc}")
            export_scene_to_ora(scene, case_dir / f"{cid}_layers.ora")
            export_scene_to_glb(scene, case_dir / f"{cid}_3d.glb")
            export_scene_to_after_effects(scene, case_dir / "after_effects")
            export_scene_to_web3d_html(
                scene, case_dir / f"{cid}_3d_viewer.html", title=f"LayerCraft 3D — {case['industry']}"
            )
            render_prompt_directed_video(scene, plan, case_dir / f"{cid}_directed.mp4", fps=24, max_width=840)
            render_camera_animation(
                scene, case_dir / f"{cid}_orbit.gif", preset=case["camera_preset"], num_frames=36, fps=20, max_width=560
            )

        total_lat = sum(m.latency_sec for m in scene.stage_metrics)
        peak_vram = max((m.peak_vram_mb for m in scene.stage_metrics), default=0.0)
        summary_rows.append(
            {
                "case_id": cid,
                "industry": case["industry"],
                "layers": len(scene.layers),
                "latency_sec": round(total_lat, 2),
                "peak_vram_gb": round(peak_vram / 1024.0, 2),
                "psnr_db": scene.quality_metrics.get("reconstruction_psnr_db", 0.0),
                "ssim": scene.quality_metrics.get("reconstruction_ssim", 0.0),
                "prompt_actions": " | ".join(plan.actions_summary),
            }
        )

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "industry_summary.csv", index=False)
    (out_root / "industry_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print("\n================ INDUSTRY EXPERIMENTS SUMMARY ================")
    print(df.to_string(index=False))
    return out_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LayerCraft 3D Industry Showcase Experiments.")
    parser.add_argument("--output-dir", default="outputs/industry_experiments")
    parser.add_argument("--profile", default="auto", choices=[p.value for p in HardwareProfile])
    parser.add_argument("--inpainter", default="lama", choices=["lama", "sdxl", "flux", "opencv"])
    args = parser.parse_args()
    run_experiments(output_root=args.output_dir, profile=args.profile, inpainter=args.inpainter)


if __name__ == "__main__":
    main()
