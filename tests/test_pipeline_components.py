"""Unit tests covering every v2 bug fix, 3D camera motion, intrinsics, and PSD export."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from benchmarks.metrics import (
    compute_alpha_edge_sharpness,
    compute_inpainting_seam_continuity,
)
from src.config import HardwareProfile, get_profile_config
from src.exporters.camera_3d import CameraPreset, generate_camera_frames, render_camera_animation
from src.exporters.compositing import (
    LayerEditState,
    compute_reconstruction_metrics,
    recomposite_scene,
)
from cli import collect_input_images
from comfyui_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from comfyui_nodes.nodes import LayerCraftExportGLB, LayerCraftPromptEdit
from mcp_server import (
    edit_scene_prompt_tool,
    export_after_effects_tool,
    export_glb_3d_tool,
    export_ora_tool,
)
from src.exporters.ae_exporter import export_scene_to_after_effects
from src.exporters.glb_exporter import export_scene_to_glb
from src.exporters.ora_exporter import export_scene_to_ora
from src.exporters.psd_exporter import export_scene_to_psd
from src.exporters.video_director import generate_prompt_video_frames, render_prompt_directed_video
from src.exporters.web3d_exporter import export_scene_to_web3d_html
from src.prompt_editor import parse_prompt_rules
from src.stages.auto_tagger import filter_foreground_tags
from src.stages.depth import colorize_depth_map, compute_layer_depth_score, normalize_depth_map
from src.stages.detector import non_max_suppression, sanitize_prompt
from src.stages.inpainter import composite_inpainted_region
from src.stages.intrinsics import multi_scale_retinex
from src.stages.segmenter import (
    apply_mask_hierarchy,
    build_rgba_layer,
    guided_filter_alpha,
    punch_interior_background_holes,
    rescue_thin_protrusions,
    sample_depth_negative_points,
)
from src.types import DecomposedLayer, DetectedObject, SceneDecomposition, sanitize_label


def _make_synthetic_scene(width: int = 320, height: int = 240) -> SceneDecomposition:
    """Create a deterministic 2-layer synthetic scene (far circle + near rectangle)."""
    # Gradient background
    xx = np.linspace(40, 200, width, dtype=np.uint8)
    yy = np.linspace(30, 180, height, dtype=np.uint8)
    bg_arr = np.zeros((height, width, 3), dtype=np.uint8)
    bg_arr[..., 0] = xx[None, :]
    bg_arr[..., 1] = yy[:, None]
    bg_arr[..., 2] = 110
    clean_bg = Image.fromarray(bg_arr, mode="RGB")

    # Far object (z=0): red box at left-center
    mask_far = np.zeros((height, width), dtype=bool)
    mask_far[60:160, 50:150] = True

    # Near object (z=1): blue box overlapping far object on the right
    mask_near = np.zeros((height, width), dtype=bool)
    mask_near[90:190, 120:230] = True

    # Apply hierarchy so far doesn't overlap near
    cleaned_masks, _ = apply_mask_hierarchy([mask_far, mask_near], min_mask_pixels=50)
    mask_far_clean, mask_near_clean = cleaned_masks

    orig_arr = bg_arr.copy()
    orig_arr[mask_far_clean] = [220, 60, 50]
    orig_arr[mask_near_clean] = [40, 110, 230]
    orig_img = Image.fromarray(orig_arr, mode="RGB")

    iid = multi_scale_retinex(orig_img)
    albedo_np = np.array(iid.albedo)
    shading_np = np.array(iid.shading)
    resid_np = np.array(iid.residual)

    def _rgba_from(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
        out = np.zeros((height, width, 4), dtype=np.uint8)
        out[..., :3] = rgb
        out[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="RGBA")

    alpha_far = mask_far_clean.astype(np.float32)
    alpha_near = mask_near_clean.astype(np.float32)

    layer_far = DecomposedLayer(
        z_index=0,
        label="red box",
        layer_id="red_box_0",
        confidence=0.92,
        box_xyxy=(50.0, 60.0, 150.0, 160.0),
        binary_mask=mask_far_clean,
        alpha_mask=alpha_far,
        rgba_image=build_rgba_layer(orig_arr, alpha_far),
        depth_score=0.35,
        metric_depth_m=4.5,
        albedo=_rgba_from(albedo_np, alpha_far),
        shading=_rgba_from(shading_np, alpha_far),
        residual=_rgba_from(resid_np, alpha_far),
    )
    layer_near = DecomposedLayer(
        z_index=1,
        label="blue box",
        layer_id="blue_box_0",
        confidence=0.96,
        box_xyxy=(120.0, 90.0, 230.0, 190.0),
        binary_mask=mask_near_clean,
        alpha_mask=alpha_near,
        rgba_image=build_rgba_layer(orig_arr, alpha_near),
        depth_score=0.88,
        metric_depth_m=1.5,
        albedo=_rgba_from(albedo_np, alpha_near),
        shading=_rgba_from(shading_np, alpha_near),
        residual=_rgba_from(resid_np, alpha_near),
    )

    depth_norm = np.full((height, width), 0.1, dtype=np.float32)
    depth_norm[mask_far_clean] = 0.35
    depth_norm[mask_near_clean] = 0.88

    return SceneDecomposition(
        original_image=orig_img,
        clean_background=clean_bg,
        layers=[layer_far, layer_near],
        depth_map_normalized=depth_norm,
        depth_map_visual=colorize_depth_map(depth_norm),
        prompt_used="red box. blue box.",
        focal_length_px=280.0,
        bg_albedo=iid.albedo,
        bg_shading=iid.shading,
        bg_residual=iid.residual,
    )


class TestLayerCraftCore(unittest.TestCase):
    def test_sanitize_label_and_prompt(self):
        self.assertEqual(sanitize_label("remote control/TV #1"), "remote_control_tv_1")
        self.assertEqual(sanitize_label("   "), "object")

        cleaned = sanitize_prompt("Cat, Remote Control. background. Sky. cat.")
        self.assertEqual(cleaned, "cat. remote control.")
        self.assertNotIn("background", cleaned)
        self.assertNotIn("sky", cleaned)

        tags = filter_foreground_tags(["Person", "blue sky", "background", "dog", "person"], ["sky", "background"])
        self.assertEqual(tags, ["person", "dog"])

    def test_nms_and_area_filters(self):
        dets = [
            DetectedObject("cat", 0.95, (50, 50, 150, 150)),
            DetectedObject("animal", 0.70, (52, 52, 148, 148)),  # High IoU duplicate -> drop
            DetectedObject("background", 0.99, (0, 0, 640, 480)),  # 100% area -> drop
            DetectedObject("speck", 0.90, (10, 10, 12, 12)),  # Tiny noise -> drop
            DetectedObject("remote", 0.85, (300, 200, 420, 260)),  # Valid distinct -> keep
        ]
        kept = non_max_suppression(dets, image_size=(640, 480), iou_threshold=0.55)
        self.assertEqual([d.label for d in kept], ["cat", "remote"])

    def test_depth_normalization_metric_vs_disparity(self):
        # Apple Depth Pro convention: smaller meters = closer to camera
        metric_m = np.full((100, 100), 10.0, dtype=np.float32)
        metric_m[20:40, 20:40] = 1.5  # Close object
        metric_m[60:80, 60:80] = 5.0  # Mid object
        norm_metric = normalize_depth_map(metric_m, is_metric_distance=True)

        mask_close = np.zeros((100, 100), dtype=bool)
        mask_close[20:40, 20:40] = True
        mask_mid = np.zeros((100, 100), dtype=bool)
        mask_mid[60:80, 60:80] = True
        self.assertGreater(
            compute_layer_depth_score(norm_metric, mask_close),
            compute_layer_depth_score(norm_metric, mask_mid),
        )

        # Depth Anything V2 convention: larger disparity = closer to camera
        disp = np.full((100, 100), 1.0, dtype=np.float32)
        disp[20:40, 20:40] = 10.0  # Close object
        disp[60:80, 60:80] = 4.0  # Mid object
        norm_disp = normalize_depth_map(disp, is_metric_distance=False)
        self.assertGreater(
            compute_layer_depth_score(norm_disp, mask_close),
            compute_layer_depth_score(norm_disp, mask_mid),
        )

    def test_mask_hierarchy_eliminates_overlap(self):
        m_far = np.zeros((100, 100), dtype=bool)
        m_far[10:70, 10:70] = True
        m_near = np.zeros((100, 100), dtype=bool)
        m_near[30:90, 30:90] = True

        cleaned, kept = apply_mask_hierarchy([m_far, m_near], min_mask_pixels=50)
        self.assertEqual(kept, [0, 1])
        # Zero overlapping pixels between far and near layers
        self.assertEqual(int((cleaned[0] & cleaned[1]).sum()), 0)
        # Near layer keeps 100% of its pixels
        self.assertEqual(int(cleaned[1].sum()), int(m_near.sum()))

    def test_guided_filter_alpha_bounds(self):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[30:90, 40:120] = [200, 120, 60]
        mask = np.zeros((120, 160), dtype=bool)
        mask[30:90, 40:120] = True

        alpha = guided_filter_alpha(img, mask, radius=3)
        self.assertEqual(alpha.shape, (120, 160))
        self.assertGreaterEqual(float(alpha.min()), 0.0)
        self.assertLessEqual(float(alpha.max()), 1.0)
        # Solid interior opaque, far exterior transparent
        self.assertAlmostEqual(float(alpha[60, 80]), 1.0, places=3)
        self.assertAlmostEqual(float(alpha[5, 5]), 0.0, places=3)

    def test_native_res_masked_compositing_fixes_v2_sd_bug(self):
        # Original 640x480 canvas
        base_np = np.full((480, 640, 3), 80, dtype=np.uint8)
        base_np[10:40, 10:40] = [255, 10, 200]  # Unmasked landmark pixel region
        base_img = Image.fromarray(base_np, mode="RGB")

        # Simulated SD 1.5 output shrunk to 512x512 with color shift everywhere
        shrunk_inpaint = Image.fromarray(np.full((512, 512, 3), 210, dtype=np.uint8), mode="RGB")

        mask = np.zeros((480, 640), dtype=bool)
        mask[200:320, 260:400] = True

        out = composite_inpainted_region(
            base_img,
            shrunk_inpaint,
            mask,
            dilation_px=11,
            feather_px=5,
        )
        # 1. Exact native resolution preserved
        self.assertEqual(out.size, (640, 480))
        out_np = np.array(out)
        # 2. Unmasked pixels remain bit-for-bit identical (zero repeated VAE blur!)
        np.testing.assert_array_equal(out_np[10:40, 10:40], base_np[10:40, 10:40])
        # 3. Masked core received the inpainted fill
        self.assertGreater(int(out_np[260, 330, 0]), 200)

    def test_multi_scale_retinex_valid_and_non_collapsing(self):
        arr = np.zeros((128, 128, 3), dtype=np.uint8)
        arr[:, :64] = [230, 20, 20]  # Saturated pure red (used to clip/break in v2!)
        arr[:, 64:] = [30, 40, 50]  # Dark matte patch
        img = Image.fromarray(arr, mode="RGB")

        iid = multi_scale_retinex(img)
        self.assertEqual(iid.albedo.size, (128, 128))
        self.assertEqual(iid.shading.size, (128, 128))
        self.assertEqual(iid.residual.size, (128, 128))
        albedo_np = np.array(iid.albedo)
        # Pure red region should still clearly be red (R >> G, B), not clipped to white
        self.assertGreater(float(albedo_np[64, 32, 0]), float(albedo_np[64, 32, 1]) + 80.0)

    def test_live_recompositing_relighting_and_reconstruction_metrics(self):
        scene = _make_synthetic_scene()
        recomp = recomposite_scene(scene)
        metrics = compute_reconstruction_metrics(scene.original_image, recomp)
        self.assertGreater(metrics["reconstruction_psnr_db"], 45.0)
        self.assertGreater(metrics["reconstruction_ssim"], 0.99)

        # Hiding near layer reveals clean background pixels underneath
        hidden = recomposite_scene(scene, edits={"blue_box_0": LayerEditState(visible=False)})
        self.assertFalse(np.array_equal(np.array(hidden), np.array(recomp)))

        # Physics-based relighting visibly shifts luminance without crashing
        relit = recomposite_scene(
            scene,
            edits={"blue_box_0": LayerEditState(exposure=1.5, warmth=0.6, specular_boost=1.4)},
        )
        self.assertFalse(np.array_equal(np.array(relit), np.array(recomp)))

    def test_3d_camera_presets_produce_real_motion(self):
        scene = _make_synthetic_scene()
        for preset in CameraPreset:
            frames = generate_camera_frames(scene, preset=preset, num_frames=12, amplitude=1.0)
            self.assertEqual(len(frames), 12)
            self.assertEqual(frames[0].shape, (240, 320, 3))
            # Verify frames are NOT identical (fixes v2 silent static GIF bug!)
            frame_diff = float(np.mean(np.abs(frames[0].astype(float) - frames[3].astype(float))))
            self.assertGreater(frame_diff, 0.5, f"Preset {preset} produced static frames!")

        with tempfile.TemporaryDirectory() as tmp:
            gif_path = render_camera_animation(
                scene,
                Path(tmp) / "orbit_test.gif",
                preset=CameraPreset.ORBIT,
                num_frames=10,
                fps=15,
            )
            self.assertTrue(gif_path.exists())
            self.assertGreater(gif_path.stat().st_size, 1000)

    def test_save_bundle_and_benchmark_metrics(self):
        scene = _make_synthetic_scene()
        with tempfile.TemporaryDirectory() as tmp:
            meta_path = scene.save_bundle(Path(tmp) / "out", domain="synthetic")
            self.assertTrue(meta_path.exists())
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(len(meta["layers"]), 2)
            self.assertEqual(meta["layers"][0]["z_index"], 0)
            self.assertEqual(meta["layers"][1]["z_index"], 1)

        sharp = compute_alpha_edge_sharpness([l.alpha_mask for l in scene.layers])
        self.assertGreater(sharp, 0.1)
        seam = compute_inpainting_seam_continuity(scene.clean_background, scene.layers[0].binary_mask)
        self.assertLess(seam, 30.0)

    def test_hardware_profiles(self):
        for profile in HardwareProfile:
            cfg = get_profile_config(profile)
            self.assertIsNotNone(cfg.detector_model_id)

    def test_web3d_html_exporter(self):
        scene = _make_synthetic_scene()
        with tempfile.TemporaryDirectory() as tmp:
            html_path = export_scene_to_web3d_html(scene, Path(tmp) / "scene_3d.html")
            self.assertTrue(html_path.exists())
            content = html_path.read_text(encoding="utf-8")
            self.assertIn("three.module.js", content)
            self.assertIn("displacementMap", content)
            self.assertIn("reliefSlider", content)
            self.assertIn("red_box_0", content)
            self.assertIn("blue_box_0", content)
            self.assertIn("data:image/png;base64,", content)

    def test_glb_3d_exporter_valid_binary(self):
        import struct

        scene = _make_synthetic_scene()
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = export_scene_to_glb(
                scene, Path(tmp) / "scene.glb", grid_cols=16, grid_rows=12, max_texture_width=160
            )
            self.assertTrue(glb_path.exists())
            raw = glb_path.read_bytes()
            magic, version, total_len = struct.unpack("<III", raw[:12])
            self.assertEqual(magic, 0x46546C67)  # 'glTF'
            self.assertEqual(version, 2)
            self.assertEqual(total_len, len(raw))

            json_len, json_type = struct.unpack("<II", raw[12:20])
            self.assertEqual(json_type, 0x4E4F534A)  # 'JSON'
            gltf_doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
            self.assertEqual(gltf_doc["asset"]["version"], "2.0")
            self.assertEqual(len(gltf_doc["meshes"]), 3)  # Background + 2 foreground layers
            self.assertEqual(len(gltf_doc["cameras"]), 1)

    def test_comfyui_nodes_and_mcp_tools(self):
        scene = _make_synthetic_scene()
        self.assertIn("LayerCraftDecompose", NODE_CLASS_MAPPINGS)
        self.assertIn("LayerCraftExportGLB", NODE_DISPLAY_NAME_MAPPINGS)

        edited_tensor, summary = LayerCraftPromptEdit().edit(scene, "remove red box, blur background 4px")
        self.assertIn("Removed/hid", summary)
        self.assertEqual(tuple(np.asarray(edited_tensor).shape), (1, 240, 320, 3))

        with tempfile.TemporaryDirectory() as tmp:
            (glb_out,) = LayerCraftExportGLB().export_glb(scene, str(Path(tmp) / "comfy.glb"), 0.35)
            self.assertTrue(Path(glb_out).exists())

            # Test MCP server tools end-to-end on exported HTML scene
            html_src = export_scene_to_web3d_html(scene, Path(tmp) / "mcp_src.html")
            edit_res = json.loads(
                edit_scene_prompt_tool(str(html_src), "warm sunset on blue box", str(Path(tmp) / "mcp_edit.png"))
            )
            self.assertEqual(edit_res["status"], "ok")
            self.assertTrue(Path(edit_res["output_image"]).exists())

            glb_res = json.loads(export_glb_3d_tool(str(html_src), str(Path(tmp) / "mcp_out.glb")))
            self.assertEqual(glb_res["status"], "ok")
            self.assertTrue(Path(glb_res["glb_path"]).exists())

            ora_res = json.loads(export_ora_tool(str(html_src), str(Path(tmp) / "mcp_out.ora")))
            self.assertEqual(ora_res["status"], "ok")
            self.assertTrue(Path(ora_res["ora_path"]).exists())

            ae_res = json.loads(export_after_effects_tool(str(html_src), str(Path(tmp) / "mcp_ae")))
            self.assertEqual(ae_res["status"], "ok")
            self.assertTrue(Path(ae_res["jsx_script"]).exists())

    def test_after_effects_jsx_and_openraster_ora_exporters(self):
        import zipfile

        scene = _make_synthetic_scene()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. OpenRaster .ORA (Krita / GIMP)
            ora_path = export_scene_to_ora(scene, Path(tmp) / "scene.ora", include_intrinsics=True)
            self.assertTrue(ora_path.exists())
            with zipfile.ZipFile(ora_path, "r") as zf:
                names = zf.namelist()
                self.assertEqual(names[0], "mimetype")
                self.assertEqual(zf.read("mimetype"), b"image/openraster")
                self.assertIn("stack.xml", names)
                self.assertIn("mergedimage.png", names)
                self.assertIn("Thumbnails/thumbnail.png", names)

            # 2. Adobe After Effects .JSX 3D Auto-Importer
            ae_dir = Path(tmp) / "ae_export"
            jsx_path = export_scene_to_after_effects(scene, ae_dir)
            self.assertTrue(jsx_path.exists())
            jsx_text = jsx_path.read_text(encoding="utf-8")
            self.assertIn("addCamera", jsx_text)
            self.assertIn("threeDLayer = true", jsx_text)
            self.assertTrue((ae_dir / "ae_layers" / "00_clean_background.png").exists())

            # 3. Batch CLI directory collector
            batch_dir = Path(tmp) / "batch_in"
            batch_dir.mkdir()
            scene.original_image.save(batch_dir / "img1.png")
            scene.original_image.save(batch_dir / "img2.jpg")
            (batch_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
            found = collect_input_images(batch_dir)
            self.assertEqual([p.name for p in found], ["img1.png", "img2.jpg"])

    def test_prompt_to_edit_and_video_director(self):
        scene = _make_synthetic_scene()
        plan = parse_prompt_rules(
            "remove red box, move blue box right 45px, warm sunset on blue box, "
            "blur background 8px, and make a 2s dolly zoom video",
            scene,
        )
        self.assertEqual(plan.engine_used, "rule_nlu")
        self.assertFalse(plan.layer_edits["red_box_0"].visible)
        self.assertEqual(plan.layer_edits["blue_box_0"].dx, 45)
        self.assertGreater(plan.layer_edits["blue_box_0"].warmth, 0.5)
        self.assertAlmostEqual(plan.bg_blur, 8.0)
        self.assertEqual(plan.camera_preset, CameraPreset.DOLLY_ZOOM)
        self.assertTrue(plan.animate_edits)

        # Verify keyframed prompt-to-video produces animated non-static frames
        frames = generate_prompt_video_frames(scene, plan, fps=8, max_width=240)
        self.assertGreaterEqual(len(frames), 12)
        diff = float(np.mean(np.abs(frames[0].astype(float) - frames[-1].astype(float))))
        self.assertGreater(diff, 2.0)

        with tempfile.TemporaryDirectory() as tmp:
            gif_out = render_prompt_directed_video(scene, plan, Path(tmp) / "directed.gif", fps=8, max_width=240)
            self.assertTrue(gif_out.exists())
            self.assertGreater(gif_out.stat().st_size, 1000)

        # Reset command restores neutral state
        reset_plan = parse_prompt_rules("reset all", scene, current_edits=plan.layer_edits, current_bg_blur=8.0)
        self.assertTrue(reset_plan.reset_all)
        self.assertTrue(reset_plan.layer_edits["red_box_0"].visible)
        self.assertEqual(reset_plan.bg_blur, 0.0)

    def test_depth_guided_negative_points_for_open_structures(self):
        # Foreground ring (close, depth=0.9) with distant background trapped inside (depth=0.15)
        depth = np.full((120, 120), 0.15, dtype=np.float32)
        depth[20:100, 20:100] = 0.90  # Foreground object box
        depth[45:75, 45:75] = 0.15  # Open hole (like inside a bicycle wheel!)

        pts = sample_depth_negative_points(depth, (20.0, 20.0, 100.0, 100.0), depth_gap=0.25, max_points=3)
        self.assertGreater(len(pts), 0)
        for px, py in pts:
            # Every sampled negative point must land inside the distant background hole
            self.assertLess(float(depth[int(py), int(px)]), 0.3)

    def test_punch_interior_background_holes_and_rooftop_rescue(self):
        # 1. Simulate a black bicycle wheel enclosing green grass background
        img = np.full((120, 120, 3), [55, 145, 50], dtype=np.uint8)  # Green grass background
        mask = np.zeros((120, 120), dtype=bool)
        mask[25:95, 25:95] = True  # Solid SAM box/blob mask around wheel
        # Draw dark bicycle rim/spokes; keep center grass visible inside the wheel
        img[25:95, 25:95] = [25, 25, 25]
        img[42:78, 42:78] = [55, 145, 50]  # Trapped grass inside wheel!

        depth = np.full((120, 120), 0.2, dtype=np.float32)
        depth[25:95, 25:95] = 0.85
        depth[42:78, 42:78] = 0.22  # Far grass depth inside wheel

        punched = punch_interior_background_holes(img, mask, normalized_depth=depth)
        # Trapped grass center should be punched out (False), dark rim preserved (True)
        self.assertFalse(bool(punched[60, 60]))
        self.assertTrue(bool(punched[30, 60]))

        # 2. Simulate dark rooftop letters ("KCB") sitting above building against bright sky
        sky_img = np.full((120, 160, 3), [200, 215, 235], dtype=np.uint8)  # Bright sky
        sky_img[60:115, 20:140] = [110, 105, 100]  # Building facade
        sky_img[42:58, 70:95] = [30, 30, 35]  # Dark freestanding "KCB" rooftop letters

        bldg_mask = np.zeros((120, 160), dtype=bool)
        bldg_mask[60:115, 20:140] = True  # SAM missed the letters above y=60
        rescued = rescue_thin_protrusions(sky_img, bldg_mask, band_height_px=28)
        # Rooftop letters rescued into building mask, empty sky stays False
        self.assertTrue(bool(rescued[50, 82]))
        self.assertFalse(bool(rescued[50, 30]))

    @unittest.skipUnless(importlib.util.find_spec("psd_tools") is not None, "psd-tools not installed locally")
    def test_psd_export_roundtrip(self):
        from psd_tools import PSDImage

        scene = _make_synthetic_scene()
        with tempfile.TemporaryDirectory() as tmp:
            psd_path = export_scene_to_psd(scene, Path(tmp) / "scene.psd", include_intrinsics=True)
            self.assertTrue(psd_path.exists())
            loaded = PSDImage.open(str(psd_path))
            self.assertEqual(loaded.size, scene.original_image.size)
            self.assertGreaterEqual(len(list(loaded)), 4)


if __name__ == "__main__":
    unittest.main()
