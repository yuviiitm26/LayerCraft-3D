"""Prompt-to-Video Keyframed Director: animates layer edits + 3D camera motion into MP4/GIF."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from src.exporters.camera_3d import (
    CameraPreset,
    _apply_bokeh,
    _layer_relative_disparity,
    _warp_layer_perspective,
)
from src.exporters.compositing import LayerEditState, relight_layer_rgba
from src.prompt_editor import PromptEditPlan
from src.types import SceneDecomposition


def _ease_in_out_cubic(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def generate_prompt_video_frames(
    scene: SceneDecomposition,
    plan: PromptEditPlan,
    fps: int = 24,
    max_width: Optional[int] = 960,
) -> List[np.ndarray]:
    """Animate both prompt-driven edits (fade-out removal, relighting, bokeh, scale/move)
    AND 3D pinhole camera motion simultaneously over `plan.video_duration_sec`.
    """
    preset = plan.camera_preset or CameraPreset.ORBIT
    num_frames = max(12, int(round(plan.video_duration_sec * fps)))

    bg_pil = scene.clean_background.convert("RGB")
    orig_w, orig_h = bg_pil.size
    if max_width is not None and orig_w > max_width:
        scale_down = max_width / float(orig_w)
        out_w = (int(orig_w * scale_down) // 2) * 2
        out_h = (int(orig_h * scale_down) // 2) * 2
    else:
        out_w = (orig_w // 2) * 2
        out_h = (orig_h // 2) * 2

    scale_x = out_w / float(orig_w)
    scale_y = out_h / float(orig_h)

    bg_base_rgba = np.array(
        bg_pil.resize((out_w, out_h), Image.Resampling.LANCZOS).convert("RGBA"),
        dtype=np.float32,
    )
    sorted_layers = sorted(scene.layers, key=lambda l: l.z_index)
    disparities = _layer_relative_disparity(scene)

    # Precompute start (neutral) and target (relit) RGBA buffers for fast per-frame blending
    layer_buffers: List[tuple[np.ndarray, np.ndarray, LayerEditState]] = []
    for layer in sorted_layers:
        target_st = plan.layer_edits.get(layer.layer_id, LayerEditState())
        start_rgba = np.array(
            layer.rgba_image.convert("RGBA").resize((out_w, out_h), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        relit_full = relight_layer_rgba(
            layer,
            exposure=target_st.exposure,
            warmth=target_st.warmth,
            specular_boost=target_st.specular_boost,
        )
        relit_pil = Image.fromarray(np.clip(relit_full, 0, 255).astype(np.uint8), mode="RGBA")
        target_rgba = np.array(
            relit_pil.resize((out_w, out_h), Image.Resampling.LANCZOS),
            dtype=np.float32,
        )
        layer_buffers.append((start_rgba, target_rgba, target_st))

    focal_px = float(scene.focal_length_px or (0.85 * max(out_w, out_h))) * scale_x
    overscan = 1.07
    amp = float(plan.camera_amplitude)
    max_shift_x = out_w * 0.045 * amp
    max_shift_y = out_h * 0.025 * amp

    target_bg_blur = float(plan.bg_blur or 0.0)
    target_bg_exp = float(plan.bg_exposure if plan.bg_exposure is not None else 1.0)

    frames: List[np.ndarray] = []
    for f in range(num_frames):
        progress = f / float(max(1, num_frames - 1))
        # Ramp edits smoothly in during first 65% of clip, hold cleanly through the finale
        edit_t = _ease_in_out_cubic(min(1.0, progress / 0.65)) if plan.animate_edits else 1.0

        theta = (f / float(num_frames)) * 2.0 * np.pi
        sin_t = float(np.sin(theta))
        cos_t = float(np.cos(theta))
        wave01 = 0.5 * (1.0 - cos_t)

        # Background exposure + camera transform
        cur_bg_exp = _lerp(1.0, target_bg_exp, edit_t)
        cur_bg_blur = _lerp(0.0, target_bg_blur, edit_t)
        bg_rgba = bg_base_rgba.copy()
        if abs(cur_bg_exp - 1.0) > 1e-3:
            bg_rgba[..., :3] = np.clip(bg_rgba[..., :3] * cur_bg_exp, 0.0, 255.0)

        if preset == CameraPreset.ORBIT:
            bg_tx, bg_ty = -sin_t * max_shift_x * 0.25, -cos_t * max_shift_y * 0.25
            bg_scale, bg_yaw, bg_pitch = overscan, sin_t * 2.2 * amp, cos_t * 1.2 * amp
            cam_bg_blur = 0.0
        elif preset == CameraPreset.DOLLY_ZOOM:
            bg_tx, bg_ty = 0.0, 0.0
            bg_scale, bg_yaw, bg_pitch = overscan + 0.14 * wave01 * amp, 0.0, 0.0
            cam_bg_blur = 1.5 * wave01 * amp
        elif preset == CameraPreset.PARALLAX_PAN:
            bg_tx, bg_ty = -sin_t * max_shift_x * 0.20, 0.0
            bg_scale, bg_yaw, bg_pitch = overscan, sin_t * 1.2 * amp, 0.0
            cam_bg_blur = 0.0
        else:  # RACK_FOCUS
            bg_tx, bg_ty = -sin_t * max_shift_x * 0.10, 0.0
            bg_scale, bg_yaw, bg_pitch = overscan, sin_t * 0.8 * amp, 0.0
            cam_bg_blur = abs(wave01) * 6.0 * amp

        warped_bg = _warp_layer_perspective(
            bg_rgba, bg_tx, bg_ty, bg_scale, bg_yaw, bg_pitch, focal_px
        )
        total_bg_blur = max(cur_bg_blur, cam_bg_blur)
        if total_bg_blur > 0.25:
            warped_bg = _apply_bokeh(warped_bg, total_bg_blur)
        canvas = warped_bg[..., :3].copy()

        # Composite each depth-ordered foreground layer with animated edits + 3D perspective
        for (start_rgba, target_rgba, st), disp in zip(layer_buffers, disparities):
            target_opacity = float(st.opacity) if st.visible else 0.0
            cur_opacity = _lerp(1.0, target_opacity, edit_t)
            if cur_opacity <= 1e-3:
                continue

            blended_rgba = start_rgba * (1.0 - edit_t) + target_rgba * edit_t
            edit_dx = _lerp(0.0, st.dx * scale_x, edit_t)
            edit_dy = _lerp(0.0, st.dy * scale_y, edit_t)
            edit_scale = _lerp(1.0, st.scale, edit_t)
            edit_blur = _lerp(0.0, st.blur_radius, edit_t)

            if preset == CameraPreset.ORBIT:
                tx = sin_t * max_shift_x * disp + edit_dx
                ty = cos_t * max_shift_y * disp + edit_dy
                sc = (overscan + 0.025 * disp * (1.0 + 0.5 * cos_t)) * edit_scale
                yaw = sin_t * (2.2 + 2.5 * disp) * amp
                pitch = cos_t * (1.2 + 1.5 * disp) * amp
                cam_blur = 0.0
            elif preset == CameraPreset.DOLLY_ZOOM:
                tx, ty = edit_dx, edit_dy
                sc = (overscan + 0.14 * (1.0 - 0.85 * disp) * wave01 * amp) * edit_scale
                yaw, pitch, cam_blur = 0.0, 0.0, 0.0
            elif preset == CameraPreset.PARALLAX_PAN:
                tx = sin_t * max_shift_x * (1.25 * disp) + edit_dx
                ty = edit_dy
                sc = overscan * edit_scale
                yaw = sin_t * (1.2 + 1.5 * disp) * amp
                pitch, cam_blur = 0.0, 0.0
            else:  # RACK_FOCUS
                tx = sin_t * max_shift_x * (0.4 * disp) + edit_dx
                ty = edit_dy
                sc = overscan * edit_scale
                yaw = sin_t * (0.8 + 0.8 * disp) * amp
                pitch = 0.0
                cam_blur = abs(wave01 - disp) * 6.0 * amp

            warped = _warp_layer_perspective(blended_rgba, tx, ty, sc, yaw, pitch, focal_px)
            layer_blur = max(edit_blur, cam_blur)
            if layer_blur > 0.25:
                warped = _apply_bokeh(warped, layer_blur)

            alpha = np.clip((warped[..., 3:4] / 255.0) * cur_opacity, 0.0, 1.0)
            canvas = canvas * (1.0 - alpha) + warped[..., :3] * alpha

        frames.append(np.clip(canvas, 0, 255).astype(np.uint8))

    return frames


def render_prompt_directed_video(
    scene: SceneDecomposition,
    plan: PromptEditPlan,
    output_path: str | Path,
    fps: int = 24,
    max_width: Optional[int] = 960,
) -> Path:
    """Render a prompt-directed animated MP4 or GIF."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = generate_prompt_video_frames(scene, plan, fps=fps, max_width=max_width)

    if out_path.suffix.lower() == ".gif":
        duration_ms = int(1000 / max(1, fps))
        pil_frames = [Image.fromarray(f, mode="RGB") for f in frames]
        pil_frames[0].save(
            str(out_path),
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
    else:
        imageio.mimsave(str(out_path), frames, fps=fps)

    return out_path
