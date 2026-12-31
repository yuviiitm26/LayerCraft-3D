"""LayerCraft 3D Studio — 4-Tab Interactive Gradio Application."""

from __future__ import annotations

import argparse
import inspect
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import pandas as pd
from PIL import Image

from src.config import HardwareProfile, get_profile_config
from src.exporters.ae_exporter import export_scene_to_after_effects
from src.exporters.camera_3d import CameraPreset, render_camera_animation
from src.exporters.compositing import LayerEditState, recomposite_scene
from src.exporters.glb_exporter import export_scene_to_glb
from src.exporters.ora_exporter import export_scene_to_ora
from src.exporters.psd_exporter import export_scene_to_psd
from src.exporters.video_director import render_prompt_directed_video
from src.exporters.web3d_exporter import export_scene_to_web3d_html, load_scene_from_web3d_html
from src.memory import ModelCache
from src.pipeline import LayerCraftPipeline
from src.prompt_editor import TinySLMPromptEditor
from src.types import SceneDecomposition

_PIPELINE_CACHE: Dict[str, LayerCraftPipeline] = {}


def _get_pipeline(
    profile: str,
    inpainter: str,
    depth_backend: str,
    intrinsics_backend: str,
) -> LayerCraftPipeline:
    key = f"{profile}|{inpainter}|{depth_backend}|{intrinsics_backend}"
    if key not in _PIPELINE_CACHE:
        # Clear any old cached pipeline to keep VRAM clean
        for old in _PIPELINE_CACHE.values():
            old.clear_cache()
        _PIPELINE_CACHE.clear()

        cfg = get_profile_config(
            profile,
            inpainter_backend=inpainter,
            depth_backend=depth_backend,
            intrinsics_backend=intrinsics_backend,
        )
        _PIPELINE_CACHE[key] = LayerCraftPipeline(config=cfg)
    return _PIPELINE_CACHE[key]


def _build_gallery(scene: SceneDecomposition) -> List[Tuple[Image.Image, str]]:
    items: List[Tuple[Image.Image, str]] = [
        (scene.clean_background, "Layer 0 — Clean Inpainted Background"),
        (scene.depth_map_visual, "Depth Map (Metric / Normalized)"),
    ]
    for layer in sorted(scene.layers, key=lambda l: l.z_index):
        depth_str = (
            f"{layer.metric_depth_m:.2f}m"
            if layer.metric_depth_m is not None
            else f"d={layer.depth_score:.2f}"
        )
        items.append((layer.rgba_image, f"Z{layer.z_index + 1}: {layer.layer_id} ({depth_str})"))
        if layer.albedo is not None:
            items.append((layer.albedo, f"Albedo: {layer.layer_id}"))
        if layer.shading is not None:
            items.append((layer.shading, f"Shading: {layer.layer_id}"))
    return items


def build_studio_app(
    default_profile: str = "auto",
    preload_scene: Optional[SceneDecomposition] = None,
) -> gr.Blocks:
    """Construct the 4-tab LayerCraft 3D Gradio interface."""
    blocks_kwargs: Dict[str, Any] = {"title": "LayerCraft 3D Studio"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        # Only set on Blocks when running Gradio < 6 (Gradio 6 moves theme to launch())
        gradio_major = int(gr.__version__.split(".")[0]) if hasattr(gr, "__version__") else 5
        if gradio_major < 6:
            blocks_kwargs["theme"] = gr.themes.Soft()

    init_layer_ids = (
        [l.layer_id for l in sorted(preload_scene.layers, key=lambda x: x.z_index)]
        if preload_scene is not None
        else []
    )
    init_edits = {lid: LayerEditState() for lid in init_layer_ids}
    init_gallery = _build_gallery(preload_scene) if preload_scene is not None else None
    init_preview = recomposite_scene(preload_scene, init_edits) if preload_scene is not None else None
    init_status = (
        f"**Preloaded Demo Ready (Zero-GPU Local Mode)!** {len(init_layer_ids)} layers loaded — "
        f"jump straight to **Tab 2** to edit by prompt or sliders!"
        if preload_scene is not None
        else "Upload an image and click **Decompose Scene**, or click **Load Built-in Campus Demo (0 GPU)**."
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        scene_state = gr.State(value=preload_scene)
        edits_state = gr.State(value=init_edits)

        gr.Markdown(
            """
            # LayerCraft 3D — Zero-Shot Layered Image Decomposition Studio
            Decompose any flat 2D image into **depth-sorted RGBA layers**, **native-resolution inpainted backgrounds**,
            **physics-based intrinsic maps (Albedo / Shading / Residual)**, **editable Photoshop `.psd` files**, and
            **true 3D perspective camera animations**.
            """
        )

        with gr.Tabs():
            # ------------------------------------------------------------------
            # TAB 1: DECOMPOSE & INSPECT
            # ------------------------------------------------------------------
            with gr.Tab("1. Decompose & Inspect"):
                with gr.Row():
                    with gr.Column(scale=1):
                        img_input = gr.Image(type="pil", label="Input Image")
                        prompt_input = gr.Textbox(
                            label="Object Prompt (leave empty for Florence-2 Auto-Detection)",
                            placeholder="e.g. cat. remote control. couch.",
                            info="Background words ('background', 'sky', 'wall') are automatically filtered out.",
                        )
                        with gr.Accordion("Model & GPU Settings", open=False):
                            profile_dd = gr.Dropdown(
                                choices=[p.value for p in HardwareProfile],
                                value=default_profile,
                                label="Hardware Profile",
                            )
                            inpainter_dd = gr.Dropdown(
                                choices=["lama", "sdxl", "flux", "opencv"],
                                value="lama",
                                label="Occlusion Inpainter",
                            )
                            depth_dd = gr.Dropdown(
                                choices=["depth_pro", "depth_anything_v2"],
                                value="depth_pro",
                                label="Depth Model",
                            )
                            intrinsics_dd = gr.Dropdown(
                                choices=["marigold_lighting", "marigold_appearance", "msr", "none"],
                                value="marigold_lighting",
                                label="Intrinsic Decomposition",
                            )
                        run_btn = gr.Button("Decompose Scene", variant="primary", size="lg")
                        load_demo_btn = gr.Button("Load Pre-Decomposed Campus Demo (0 GPU)", variant="secondary")
                        status_md = gr.Markdown(init_status)

                    with gr.Column(scale=2):
                        gallery_out = gr.Gallery(
                            value=init_gallery,
                            label="Decomposed Layers & Intrinsic Maps",
                            columns=3,
                            object_fit="contain",
                            height="auto",
                        )
                        metrics_df = gr.Dataframe(
                            label="Stage Latency & GPU VRAM Telemetry",
                            interactive=False,
                        )

            # ------------------------------------------------------------------
            # TAB 2: PROMPT-TO-EDIT + INTERACTIVE LAYER EDITOR & RELIGHTING
            # ------------------------------------------------------------------
            with gr.Tab("2. Prompt Editor, Relighting & Video"):
                gr.Markdown(
                    "Edit any layer by **natural-language prompt** (0 MB VRAM instant NLU or optional 0.5B tiny SLM) "
                    "or sliders in **<50 ms**, then turn your edit into an animated **3D video**."
                )
                with gr.Row():
                    edit_prompt_tb = gr.Textbox(
                        label="Prompt-to-Edit / Prompt-to-Video Command",
                        placeholder="e.g. remove cart, blur background like a DSLR, warm sunset on person, dolly zoom video",
                        scale=3,
                    )
                    use_slm_cb = gr.Checkbox(
                        value=False,
                        label="Use Tiny SLM (Qwen2.5-0.5B, ~1 GB VRAM)",
                        scale=1,
                    )
                with gr.Row():
                    apply_prompt_btn = gr.Button("Apply Prompt Edit (<50 ms)", variant="primary")
                    direct_video_btn = gr.Button("Direct Prompt-to-Video (.MP4)", variant="secondary")
                prompt_log_md = gr.Markdown("")
                prompt_video_out = gr.Video(label="Prompt-Directed 3D Video", visible=False)
                with gr.Row():
                    with gr.Column(scale=1):
                        layer_selector = gr.Dropdown(
                            label="Select Foreground Layer",
                            choices=init_layer_ids,
                            value=init_layer_ids[0] if init_layer_ids else None,
                        )
                        visible_cb = gr.Checkbox(value=True, label="Layer Visible (uncheck to remove object)")
                        dx_slider = gr.Slider(-300, 300, value=0, step=2, label="Shift X (px)")
                        dy_slider = gr.Slider(-300, 300, value=0, step=2, label="Shift Y (px)")
                        scale_slider = gr.Slider(0.3, 2.0, value=1.0, step=0.02, label="Scale")
                        blur_slider = gr.Slider(0.0, 15.0, value=0.0, step=0.5, label="Layer Depth Blur (Bokeh)")
                        gr.Markdown("#### Intrinsic Relighting (Albedo × Shading + Residual)")
                        exposure_slider = gr.Slider(0.3, 2.0, value=1.0, step=0.05, label="Shading Exposure")
                        warmth_slider = gr.Slider(-1.0, 1.0, value=0.0, step=0.05, label="Light Warmth (Cool ↔ Warm)")
                        spec_slider = gr.Slider(0.0, 2.5, value=1.0, step=0.05, label="Specular Residual Boost")
                        gr.Markdown("#### Background Controls")
                        bg_blur_slider = gr.Slider(0.0, 15.0, value=0.0, step=0.5, label="Background Bokeh")
                        bg_exp_slider = gr.Slider(0.3, 2.0, value=1.0, step=0.05, label="Background Exposure")
                        reset_edits_btn = gr.Button("Reset All Layer Edits")

                    with gr.Column(scale=2):
                        live_preview = gr.Image(value=init_preview, type="pil", label="Live Re-Composited Scene")

            # ------------------------------------------------------------------
            # TAB 3: 3D CINEMATIC CAMERA EXPORTER
            # ------------------------------------------------------------------
            with gr.Tab("3. 3D Cinematic Camera"):
                gr.Markdown(
                    "Render perspective-accurate 3D camera motion using estimated focal length and metric/normalized depth."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        cam_preset = gr.Dropdown(
                            choices=[p.value for p in CameraPreset],
                            value=CameraPreset.ORBIT.value,
                            label="Camera Motion Preset",
                        )
                        cam_format = gr.Radio(
                            choices=["mp4", "gif"],
                            value="mp4",
                            label="Output Format",
                        )
                        cam_frames = gr.Slider(24, 96, value=48, step=6, label="Frames")
                        cam_fps = gr.Slider(12, 60, value=24, step=6, label="FPS")
                        cam_amp = gr.Slider(0.3, 2.0, value=1.0, step=0.1, label="Motion Amplitude")
                        render_cam_btn = gr.Button("Render 3D Camera Animation", variant="primary")
                    with gr.Column(scale=2):
                        cam_video_out = gr.Video(label="Rendered MP4 Preview", visible=True)
                        cam_gif_out = gr.Image(label="Rendered GIF Preview", visible=False)
                        cam_file_out = gr.File(label="Download Animation")

            # ------------------------------------------------------------------
            # TAB 4: ONE-CLICK PSD, BLENDER .GLB, INTERACTIVE 3D HTML & BUNDLE
            # ------------------------------------------------------------------
            with gr.Tab("4. Export .PSD, .GLB & 3D Web"):
                gr.Markdown(
                    "Export a real multi-layer **Photoshop `.psd`** (Photoshop / Photopea / GIMP), "
                    "a **glTF 2.0 `.glb` 3D scene** (Blender / Unity / Unreal), "
                    "a standalone **Three.js 3D HTML viewer**, or a full `.zip` asset bundle."
                )
                include_intrinsics_cb = gr.Checkbox(
                    value=True,
                    label="Include hidden Albedo / Shading (Multiply) / Residual (Linear Dodge) layers in .PSD",
                )
                with gr.Row():
                    export_psd_btn = gr.Button("Editable .PSD (Photoshop)", variant="primary")
                    export_ora_btn = gr.Button("OpenRaster .ORA (Krita/GIMP)", variant="secondary")
                    export_glb_btn = gr.Button("3D .GLB (Blender/Unity)", variant="secondary")
                    export_ae_btn = gr.Button("After Effects 3D (.ZIP)", variant="secondary")
                    export_web3d_btn = gr.Button("3D Web Viewer (.HTML)", variant="secondary")
                    export_zip_btn = gr.Button("Full Asset .ZIP")
                psd_file_out = gr.File(label="Editable Multi-Layer .PSD")
                ora_file_out = gr.File(label="OpenRaster .ORA (Krita / GIMP)")
                glb_file_out = gr.File(label="3D Scene .GLB (Blender / Unity / Unreal / Windows 3D Viewer)")
                ae_file_out = gr.File(label="After Effects 3D Auto-Importer Package (.JSX + Layers .ZIP)")
                web3d_file_out = gr.File(label="Standalone Three.js Interactive 3D Viewer (.HTML)")
                zip_file_out = gr.File(label="Full PNG + JSON Bundle (.ZIP)")

        # ----------------------------------------------------------------------
        # EVENT HANDLERS
        # ----------------------------------------------------------------------
        def on_decompose(image, prompt, profile, inpainter, depth_b, intr_b):
            if image is None:
                raise gr.Error("Please upload an input image first.")

            pipe = _get_pipeline(profile, inpainter, depth_b, intr_b)
            scene = pipe.run(
                image=image,
                prompt=prompt,
                auto_tag=not bool((prompt or "").strip()),
                run_intrinsics=(intr_b != "none"),
            )

            gallery = _build_gallery(scene)
            df = pd.DataFrame([m.to_dict() for m in scene.stage_metrics])
            layer_ids = [l.layer_id for l in sorted(scene.layers, key=lambda x: x.z_index)]
            first_layer = layer_ids[0] if layer_ids else None
            init_edits = {lid: LayerEditState() for lid in layer_ids}
            preview = recomposite_scene(scene, init_edits)

            psnr = scene.quality_metrics.get("reconstruction_psnr_db", 0.0)
            ssim = scene.quality_metrics.get("reconstruction_ssim", 0.0)
            focal_str = f"{scene.focal_length_px:.0f}px" if scene.focal_length_px else "N/A"
            status = (
                f"**Done!** Extracted **{len(layer_ids)} layers** | Prompt: `{scene.prompt_used}` | "
                f"Focal: `{focal_str}` | Reconstruction: **PSNR {psnr:.2f} dB / SSIM {ssim:.4f}**"
            )

            return (
                scene,
                init_edits,
                gallery,
                df,
                status,
                gr.Dropdown(choices=layer_ids, value=first_layer),
                preview,
            )

        run_btn.click(
            fn=on_decompose,
            inputs=[img_input, prompt_input, profile_dd, inpainter_dd, depth_dd, intrinsics_dd],
            outputs=[
                scene_state,
                edits_state,
                gallery_out,
                metrics_df,
                status_md,
                layer_selector,
                live_preview,
            ],
        )

        def on_load_demo():
            demo_html = Path("docs/campus.html")
            if not demo_html.exists():
                raise gr.Error("docs/campus.html not found in repository.")
            orig_ref = Path("assets/campus_photo.jpg")
            scene = load_scene_from_web3d_html(
                demo_html, original_image_path=orig_ref if orig_ref.exists() else None
            )
            lids = [l.layer_id for l in sorted(scene.layers, key=lambda x: x.z_index)]
            edits = {lid: LayerEditState() for lid in lids}
            return (
                scene,
                edits,
                _build_gallery(scene),
                pd.DataFrame([{"pipeline_stage": "Preloaded Campus Demo (0 GPU)", "latency_sec": 0.2, "residual_vram_mb": 0.0, "peak_vram_mb": 0.0}]),
                f"**Loaded Campus Demo ({len(lids)} layers) in 0.2s (0 MB GPU)!** Switch to **Tab 2** to edit by prompt or sliders.",
                gr.Dropdown(choices=lids, value=lids[0] if lids else None),
                recomposite_scene(scene, edits),
            )

        load_demo_btn.click(
            fn=on_load_demo,
            inputs=[],
            outputs=[
                scene_state,
                edits_state,
                gallery_out,
                metrics_df,
                status_md,
                layer_selector,
                live_preview,
            ],
        )

        def on_select_layer(layer_id, edits):
            st = (edits or {}).get(layer_id, LayerEditState())
            return (
                st.visible,
                st.dx,
                st.dy,
                st.scale,
                st.blur_radius,
                st.exposure,
                st.warmth,
                st.specular_boost,
            )

        layer_selector.change(
            fn=on_select_layer,
            inputs=[layer_selector, edits_state],
            outputs=[
                visible_cb,
                dx_slider,
                dy_slider,
                scale_slider,
                blur_slider,
                exposure_slider,
                warmth_slider,
                spec_slider,
            ],
        )

        def on_edit_change(
            scene,
            edits,
            layer_id,
            visible,
            dx,
            dy,
            scale,
            blur,
            exposure,
            warmth,
            spec,
            bg_blur,
            bg_exp,
        ):
            if scene is None:
                return edits, None
            updated = dict(edits or {})
            if layer_id:
                updated[layer_id] = LayerEditState(
                    visible=bool(visible),
                    dx=int(dx),
                    dy=int(dy),
                    scale=float(scale),
                    blur_radius=float(blur),
                    exposure=float(exposure),
                    warmth=float(warmth),
                    specular_boost=float(spec),
                )
            img = recomposite_scene(scene, updated, bg_blur=float(bg_blur), bg_exposure=float(bg_exp))
            return updated, img

        edit_inputs = [
            scene_state,
            edits_state,
            layer_selector,
            visible_cb,
            dx_slider,
            dy_slider,
            scale_slider,
            blur_slider,
            exposure_slider,
            warmth_slider,
            spec_slider,
            bg_blur_slider,
            bg_exp_slider,
        ]
        for ctrl in [
            visible_cb,
            dx_slider,
            dy_slider,
            scale_slider,
            blur_slider,
            exposure_slider,
            warmth_slider,
            spec_slider,
            bg_blur_slider,
            bg_exp_slider,
        ]:
            ctrl.change(fn=on_edit_change, inputs=edit_inputs, outputs=[edits_state, live_preview])

        def on_reset_edits(scene):
            if scene is None:
                return {}, None, True, 0, 0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0
            fresh = {l.layer_id: LayerEditState() for l in scene.layers}
            return (
                fresh,
                recomposite_scene(scene, fresh),
                True,
                0,
                0,
                1.0,
                0.0,
                1.0,
                0.0,
                1.0,
                0.0,
                1.0,
            )

        reset_edits_btn.click(
            fn=on_reset_edits,
            inputs=[scene_state],
            outputs=[
                edits_state,
                live_preview,
                visible_cb,
                dx_slider,
                dy_slider,
                scale_slider,
                blur_slider,
                exposure_slider,
                warmth_slider,
                spec_slider,
                bg_blur_slider,
                bg_exp_slider,
            ],
        )

        def _get_prompt_editor(use_slm: bool) -> TinySLMPromptEditor:
            if not use_slm:
                return TinySLMPromptEditor(cache=None, device="cpu")
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            return TinySLMPromptEditor(cache=ModelCache(device=dev, keep_in_cpu_ram=True), device=dev)

        def on_apply_prompt(scene, edits, prompt_text, use_slm, bg_blur, bg_exp):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            editor = _get_prompt_editor(bool(use_slm))
            plan = editor.plan_edits(
                prompt_text or "",
                scene,
                current_edits=edits,
                current_bg_blur=float(bg_blur),
                current_bg_exposure=float(bg_exp),
                use_tiny_slm=bool(use_slm),
            )
            new_bg_blur = float(plan.bg_blur if plan.bg_blur is not None else bg_blur)
            new_bg_exp = float(plan.bg_exposure if plan.bg_exposure is not None else bg_exp)
            preview = recomposite_scene(
                scene, plan.layer_edits, bg_blur=new_bg_blur, bg_exposure=new_bg_exp
            )
            summary = f"**Engine:** `{plan.engine_used}` — " + " · ".join(plan.actions_summary)
            return plan.layer_edits, preview, new_bg_blur, new_bg_exp, summary

        apply_prompt_btn.click(
            fn=on_apply_prompt,
            inputs=[scene_state, edits_state, edit_prompt_tb, use_slm_cb, bg_blur_slider, bg_exp_slider],
            outputs=[edits_state, live_preview, bg_blur_slider, bg_exp_slider, prompt_log_md],
        )

        def on_direct_prompt_video(scene, edits, prompt_text, use_slm, bg_blur, bg_exp):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            editor = _get_prompt_editor(bool(use_slm))
            plan = editor.plan_edits(
                prompt_text or "orbit 3d video",
                scene,
                current_edits=edits,
                current_bg_blur=float(bg_blur),
                current_bg_exposure=float(bg_exp),
                use_tiny_slm=bool(use_slm),
            )
            plan.animate_edits = True
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_pvid_"))
            out_mp4 = render_prompt_directed_video(scene, plan, tmp_dir / "prompt_directed.mp4", fps=24)
            summary = f"**Rendered 3D Video (`{plan.engine_used}`):** " + " · ".join(plan.actions_summary)
            return gr.Video(value=str(out_mp4), visible=True), summary

        direct_video_btn.click(
            fn=on_direct_prompt_video,
            inputs=[scene_state, edits_state, edit_prompt_tb, use_slm_cb, bg_blur_slider, bg_exp_slider],
            outputs=[prompt_video_out, prompt_log_md],
        )

        def on_render_camera(scene, preset, fmt, num_frames, fps, amp):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_cam_"))
            out_file = tmp_dir / f"layercraft_{preset}.{fmt}"
            render_camera_animation(
                scene,
                output_path=out_file,
                preset=preset,
                num_frames=int(num_frames),
                fps=int(fps),
                amplitude=float(amp),
            )
            if fmt == "gif":
                return (
                    gr.Video(value=None, visible=False),
                    gr.Image(value=str(out_file), visible=True),
                    str(out_file),
                )
            return (
                gr.Video(value=str(out_file), visible=True),
                gr.Image(value=None, visible=False),
                str(out_file),
            )

        render_cam_btn.click(
            fn=on_render_camera,
            inputs=[scene_state, cam_preset, cam_format, cam_frames, cam_fps, cam_amp],
            outputs=[cam_video_out, cam_gif_out, cam_file_out],
        )

        def on_export_psd(scene, include_intr):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_psd_"))
            psd_path = export_scene_to_psd(
                scene,
                tmp_dir / "layercraft_scene.psd",
                include_intrinsics=bool(include_intr),
            )
            return str(psd_path)

        export_psd_btn.click(
            fn=on_export_psd,
            inputs=[scene_state, include_intrinsics_cb],
            outputs=[psd_file_out],
        )

        def on_export_glb(scene):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_glb_"))
            glb_path = export_scene_to_glb(scene, tmp_dir / "layercraft_scene.glb")
            return str(glb_path)

        export_glb_btn.click(fn=on_export_glb, inputs=[scene_state], outputs=[glb_file_out])

        def on_export_ora(scene, include_intr):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_ora_"))
            ora_path = export_scene_to_ora(
                scene, tmp_dir / "layercraft_scene.ora", include_intrinsics=bool(include_intr)
            )
            return str(ora_path)

        export_ora_btn.click(
            fn=on_export_ora, inputs=[scene_state, include_intrinsics_cb], outputs=[ora_file_out]
        )

        def on_export_ae(scene):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_ae_"))
            ae_dir = tmp_dir / "ae_project"
            export_scene_to_after_effects(scene, ae_dir)
            zip_path = tmp_dir / "layercraft_after_effects_3d.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in ae_dir.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(ae_dir))
            return str(zip_path)

        export_ae_btn.click(fn=on_export_ae, inputs=[scene_state], outputs=[ae_file_out])

        def on_export_web3d(scene):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_web3d_"))
            html_path = export_scene_to_web3d_html(scene, tmp_dir / "layercraft_3d_viewer.html")
            return str(html_path)

        export_web3d_btn.click(fn=on_export_web3d, inputs=[scene_state], outputs=[web3d_file_out])

        def on_export_zip(scene):
            if scene is None:
                raise gr.Error("Decompose an image in Tab 1 first.")
            tmp_dir = Path(tempfile.mkdtemp(prefix="layercraft_zip_"))
            bundle_dir = tmp_dir / "bundle"
            scene.save_bundle(bundle_dir)
            zip_path = tmp_dir / "layercraft_bundle.zip"
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in bundle_dir.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(bundle_dir))
            return str(zip_path)

        export_zip_btn.click(fn=on_export_zip, inputs=[scene_state], outputs=[zip_file_out])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch LayerCraft 3D Gradio Studio.")
    parser.add_argument("--profile", default="auto", choices=[p.value for p in HardwareProfile])
    parser.add_argument("--preload-html", type=str, default="", help="Preload a decomposed Three.js .html scene for instant 0-GPU editing.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    preloaded = None
    if args.preload_html:
        orig_ref = Path("assets/campus_photo.jpg") if "campus" in args.preload_html else None
        preloaded = load_scene_from_web3d_html(args.preload_html, original_image_path=orig_ref)

    demo = build_studio_app(default_profile=args.profile, preload_scene=preloaded)
    launch_kwargs: Dict[str, Any] = {"share": args.share, "server_port": args.port}
    if "theme" in inspect.signature(demo.launch).parameters:
        launch_kwargs["theme"] = gr.themes.Soft()
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
