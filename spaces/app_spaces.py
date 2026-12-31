"""Hugging Face Spaces (ZeroGPU / CPU) Entrypoint for LayerCraft 3D Studio."""

from __future__ import annotations

import inspect
from pathlib import Path

import gradio as gr

from app import build_studio_app
from src.exporters.web3d_exporter import load_scene_from_web3d_html

# Preload the decomposed campus scene so visitors on HF Spaces can immediately test
# 0-GPU prompt editing, relighting, .PSD/.GLB/.ORA/.JSX exports & 3D video!
_demo_html = Path("docs/campus.html")
_orig_ref = Path("assets/campus_photo.jpg")
_preloaded = (
    load_scene_from_web3d_html(_demo_html, original_image_path=_orig_ref if _orig_ref.exists() else None)
    if _demo_html.exists()
    else None
)

demo = build_studio_app(default_profile="auto", preload_scene=_preloaded)

if __name__ == "__main__":
    kwargs = {}
    if "theme" in inspect.signature(demo.launch).parameters:
        kwargs["theme"] = gr.themes.Soft()
    demo.launch(**kwargs)
