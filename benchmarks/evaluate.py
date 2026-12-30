"""Benchmark Suite: LayerCraft Modular Pipeline vs. End-to-End Qwen/Qwen-Image-Layered."""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
from PIL import Image

from benchmarks.metrics import evaluate_layered_output
from src.config import HardwareProfile, get_profile_config
from src.exporters.camera_3d import CameraPreset, render_camera_animation
from src.exporters.compositing import recomposite_scene
from src.exporters.psd_exporter import export_scene_to_psd
from src.memory import clear_gpu_memory
from src.pipeline import LayerCraftPipeline


def fetch_image(url: str, timeout: int = 20) -> Image.Image:
    """Download an image with proper User-Agent and Content-Type validation."""
    headers = {"User-Agent": "LayerCraft3D-Benchmark/3.0"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "")
    if not ctype.startswith("image/"):
        raise ValueError(f"Expected image/* from {url}, got {ctype!r}")
    return Image.open(io.BytesIO(resp.content)).convert("RGB")


def composite_rgba_stack(rgba_layers: List[Image.Image], target_size: tuple[int, int]) -> Image.Image:
    """Alpha-composite a bottom-to-top list of RGBA PIL layers."""
    canvas = Image.new("RGBA", target_size, (0, 0, 0, 255))
    for layer in rgba_layers:
        im = layer.convert("RGBA")
        if im.size != target_size:
            im = im.resize(target_size, Image.Resampling.LANCZOS)
        canvas = Image.alpha_composite(canvas, im)
    return canvas.convert("RGB")


def run_qwen_layered_baseline(
    image: Image.Image,
    num_layers: int = 4,
    resolution: int = 640,
) -> Dict[str, Any]:
    """Run Qwen/Qwen-Image-Layered end-to-end generative decomposition (A100/L4)."""
    import torch
    from diffusers import QwenImageLayeredPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    clear_gpu_memory()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    pipe = QwenImageLayeredPipeline.from_pretrained(
        "Qwen/Qwen-Image-Layered",
        torch_dtype=dtype,
    ).to(device)

    out = pipe(
        image=image.convert("RGBA"),
        layers=num_layers,
        resolution=resolution,
        num_inference_steps=30,
    )
    layers_rgba: List[Image.Image] = list(out.images[0]) if isinstance(out.images[0], list) else list(out.images)

    if device == "cuda":
        torch.cuda.synchronize()
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        peak_vram_mb = 0.0

    elapsed = time.perf_counter() - t0
    del pipe
    clear_gpu_memory()

    recomposited = composite_rgba_stack(layers_rgba, image.size)
    alpha_masks = [
        np.array(l.convert("RGBA").resize(image.size, Image.Resampling.LANCZOS), dtype=np.float32)[..., 3] / 255.0
        for l in layers_rgba
    ]
    metrics = evaluate_layered_output(
        original=image,
        recomposited=recomposited,
        alpha_masks=alpha_masks,
        include_lpips=True,
    )
    return {
        "layers_rgba": layers_rgba,
        "recomposited": recomposited,
        "num_layers": len(layers_rgba),
        "total_latency_sec": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LayerCraft 3D Scientific Benchmark Suite.")
    parser.add_argument("--dataset", default="benchmarks/eval_dataset.json")
    parser.add_argument("--output-dir", default="benchmark_results")
    parser.add_argument("--profile", default="auto", choices=[p.value for p in HardwareProfile])
    parser.add_argument("--inpainter", default=None, choices=["lama", "sdxl", "flux", "opencv"])
    parser.add_argument("--include-qwen", action="store_true", help="Also benchmark Qwen/Qwen-Image-Layered (A100/L4).")
    parser.add_argument("--export-showcase", action="store_true", help="Save .psd and 3D orbit .gif per sample.")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    samples = json.loads(Path(args.dataset).read_text(encoding="utf-8"))

    overrides = {"inpainter_backend": args.inpainter} if args.inpainter else {}
    cfg = get_profile_config(args.profile, **overrides)
    pipeline = LayerCraftPipeline(config=cfg)

    rows: List[Dict[str, Any]] = []
    stage_rows: List[Dict[str, Any]] = []

    for sample in samples:
        sid = sample["id"]
        print(f"\n=== Evaluating sample: {sid} ({sample['domain']}) ===")
        try:
            img = fetch_image(sample["url"])
        except Exception as exc:
            print(f"Skipping {sid}: failed to download image ({exc})")
            continue

        # Paradigm A: LayerCraft Modular
        scene = pipeline.run(img, prompt=sample.get("prompt", ""), auto_tag=not bool(sample.get("prompt")))
        sample_dir = out_root / sid / "modular"
        scene.save_bundle(sample_dir, domain=sample["domain"])

        recomp = recomposite_scene(scene)
        mod_metrics = evaluate_layered_output(
            original=img,
            recomposited=recomp,
            clean_bg=scene.clean_background,
            alpha_masks=[l.alpha_mask for l in scene.layers],
            binary_masks=[l.binary_mask for l in scene.layers],
            include_lpips=True,
        )

        total_latency = sum(m.latency_sec for m in scene.stage_metrics)
        peak_vram = max((m.peak_vram_mb for m in scene.stage_metrics), default=0.0)
        residual_vram = scene.stage_metrics[-1].residual_vram_mb if scene.stage_metrics else 0.0

        rows.append(
            {
                "sample_id": sid,
                "domain": sample["domain"],
                "paradigm": f"LayerCraft-Modular ({cfg.inpainter_backend})",
                "num_layers": len(scene.layers),
                "total_latency_sec": round(total_latency, 2),
                "peak_vram_mb": round(peak_vram, 2),
                "residual_vram_mb": round(residual_vram, 2),
                **mod_metrics,
            }
        )
        for st in scene.stage_metrics:
            stage_rows.append({"sample_id": sid, **st.to_dict()})

        if args.export_showcase:
            try:
                export_scene_to_psd(scene, sample_dir / f"{sid}_layers.psd")
            except Exception as exc:
                print(f"  PSD export skipped for {sid}: {exc}")
            render_camera_animation(
                scene,
                sample_dir / f"{sid}_orbit.gif",
                preset=CameraPreset.ORBIT,
                num_frames=36,
                fps=20,
                max_width=640,
            )

        # Paradigm B: End-to-End Qwen/Qwen-Image-Layered (optional on A100/L4)
        if args.include_qwen:
            pipeline.clear_cache()
            try:
                q_res = run_qwen_layered_baseline(img, num_layers=max(3, len(scene.layers) + 1))
                q_dir = out_root / sid / "qwen_layered"
                q_dir.mkdir(parents=True, exist_ok=True)
                q_res["recomposited"].save(q_dir / "recomposited.png")
                for idx, ql in enumerate(q_res["layers_rgba"]):
                    ql.save(q_dir / f"qwen_layer_{idx:02d}.png")

                rows.append(
                    {
                        "sample_id": sid,
                        "domain": sample["domain"],
                        "paradigm": "Qwen-Image-Layered (End-to-End)",
                        "num_layers": q_res["num_layers"],
                        "total_latency_sec": q_res["total_latency_sec"],
                        "peak_vram_mb": q_res["peak_vram_mb"],
                        "residual_vram_mb": 0.0,
                        "reconstruction_psnr_db": q_res["reconstruction_psnr_db"],
                        "reconstruction_ssim": q_res["reconstruction_ssim"],
                        "reconstruction_mae": q_res["reconstruction_mae"],
                        "alpha_edge_sharpness": q_res["alpha_edge_sharpness"],
                        "inpainting_seam_delta": None,
                        "reconstruction_lpips": q_res.get("reconstruction_lpips"),
                    }
                )
            except Exception as exc:
                print(f"  Qwen-Image-Layered skipped for {sid}: {exc}")

    df_summary = pd.DataFrame(rows)
    df_stages = pd.DataFrame(stage_rows)
    df_summary.to_csv(out_root / "summary.csv", index=False)
    df_stages.to_csv(out_root / "stages.csv", index=False)
    (out_root / "summary.json").write_text(
        json.dumps({"summary": rows, "stages": stage_rows}, indent=2),
        encoding="utf-8",
    )

    print("\n================ BENCHMARK SUMMARY ================")
    print(df_summary.to_string(index=False))
    md_table = df_summary.to_markdown(index=False) if hasattr(df_summary, "to_markdown") else df_summary.to_string(index=False)
    (out_root / "REPORT.md").write_text(
        f"# LayerCraft 3D Benchmark Report\n\n{md_table}\n",
        encoding="utf-8",
    )
    print(f"\nSaved full benchmark results to {out_root}")


if __name__ == "__main__":
    main()
