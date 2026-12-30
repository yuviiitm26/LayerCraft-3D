"""True 3D Perspective Camera Engine (Orbit, Dolly Zoom, Parallax Pan, Rack Focus)."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image

from src.types import SceneDecomposition


class CameraPreset(str, Enum):
    ORBIT = "orbit"
    DOLLY_ZOOM = "dolly_zoom"
    PARALLAX_PAN = "parallax_pan"
    RACK_FOCUS = "rack_focus"


def _warp_layer_perspective(
    rgba: np.ndarray,
    tx: float,
    ty: float,
    scale: float,
    yaw_deg: float,
    pitch_deg: float,
    focal_px: float,
) -> np.ndarray:
    """Project a planar RGBA layer through a virtual 3D pinhole camera homography."""
    h, w = rgba.shape[:2]
    cx, cy = w / 2.0, h / 2.0

    # Camera intrinsics K
    K = np.array(
        [[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    K_inv = np.linalg.inv(K)

    # Small-angle 3D rotation matrix (yaw around Y, pitch around X)
    ry = np.deg2rad(yaw_deg)
    rx = np.deg2rad(pitch_deg)
    R_y = np.array(
        [[np.cos(ry), 0.0, np.sin(ry)], [0.0, 1.0, 0.0], [-np.sin(ry), 0.0, np.cos(ry)]],
        dtype=np.float64,
    )
    R_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(rx), -np.sin(rx)], [0.0, np.sin(rx), np.cos(rx)]],
        dtype=np.float64,
    )
    R = R_x @ R_y

    # Planar homography for pure rotation + in-plane scale/translation
    H_rot = K @ R @ K_inv
    S_T = np.array(
        [
            [scale, 0.0, (1.0 - scale) * cx + tx],
            [0.0, scale, (1.0 - scale) * cy + ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = S_T @ H_rot

    # Premultiply alpha to avoid dark anti-aliased edge fringes
    a_norm = (rgba[..., 3:4] / 255.0).astype(np.float32)
    premult = np.concatenate([rgba[..., :3] * a_norm, rgba[..., 3:4]], axis=-1)
    warped = cv2.warpPerspective(
        premult,
        H,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    new_a = warped[..., 3:4]
    safe_a = np.where(new_a > 1e-3, new_a / 255.0, 1.0)
    rgb = np.where(new_a > 1e-3, np.clip(warped[..., :3] / safe_a, 0, 255), 0.0)
    return np.concatenate([rgb, new_a], axis=-1)


def _apply_bokeh(rgba: np.ndarray, blur_sigma: float) -> np.ndarray:
    if blur_sigma <= 0.25:
        return rgba
    a_norm = (rgba[..., 3:4] / 255.0).astype(np.float32)
    premult = np.concatenate([rgba[..., :3] * a_norm, rgba[..., 3:4]], axis=-1)
    blurred = cv2.GaussianBlur(premult, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    new_a = blurred[..., 3:4]
    safe_a = np.where(new_a > 1e-3, new_a / 255.0, 1.0)
    rgb = np.where(new_a > 1e-3, np.clip(blurred[..., :3] / safe_a, 0, 255), 0.0)
    return np.concatenate([rgb, new_a], axis=-1)


def _layer_relative_disparity(scene: SceneDecomposition) -> List[float]:
    """Compute smooth per-layer disparity weights in [0.25, 1.0] (far -> near)."""
    layers = sorted(scene.layers, key=lambda l: l.z_index)
    if not layers:
        return []

    if all(l.metric_depth_m is not None and l.metric_depth_m > 0 for l in layers):
        inv_depths = np.array([1.0 / float(l.metric_depth_m) for l in layers], dtype=np.float32)
    else:
        inv_depths = np.array([float(l.depth_score) for l in layers], dtype=np.float32)

    lo, hi = float(inv_depths.min()), float(inv_depths.max())
    if hi - lo < 1e-5:
        # Spread evenly by Z-order if depth scores tie
        return [0.3 + 0.7 * ((i + 1) / len(layers)) for i in range(len(layers))]

    norm = (inv_depths - lo) / (hi - lo)
    return [float(0.25 + 0.75 * v) for v in norm]


def generate_camera_frames(
    scene: SceneDecomposition,
    preset: CameraPreset | str = CameraPreset.ORBIT,
    num_frames: int = 48,
    amplitude: float = 1.0,
    max_width: Optional[int] = None,
) -> List[np.ndarray]:
    """Synthesize a sequence of RGB frames using depth-aware 3D perspective warping.

    Fixes the v2 bug where `create_parallax_gif` looked for nonexistent `2_layer_`
    files and silently wrote a static background GIF, AND eliminates black border gaps
    via slight overscan crop.
    """
    if isinstance(preset, str):
        preset = CameraPreset(preset.lower())

    bg_pil = scene.clean_background.convert("RGB")
    orig_w, orig_h = bg_pil.size
    if max_width is not None and orig_w > max_width:
        scale_down = max_width / float(orig_w)
        out_w = (int(orig_w * scale_down) // 2) * 2
        out_h = (int(orig_h * scale_down) // 2) * 2
    else:
        out_w = (orig_w // 2) * 2
        out_h = (orig_h // 2) * 2

    bg_rgba = np.array(bg_pil.resize((out_w, out_h), Image.Resampling.LANCZOS).convert("RGBA"), dtype=np.float32)
    sorted_layers = sorted(scene.layers, key=lambda l: l.z_index)
    layer_rgbas = [
        np.array(l.rgba_image.convert("RGBA").resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.float32)
        for l in sorted_layers
    ]
    disparities = _layer_relative_disparity(scene)

    focal_px = float(scene.focal_length_px or (0.85 * max(out_w, out_h))) * (out_w / float(orig_w))
    # Slight overscan (6%) hides edge reveal during camera pan/orbit so zero black bars appear
    overscan = 1.07
    max_shift_x = out_w * 0.045 * amplitude
    max_shift_y = out_h * 0.025 * amplitude

    frames: List[np.ndarray] = []
    for f in range(num_frames):
        theta = (f / float(num_frames)) * 2.0 * np.pi
        sin_t = float(np.sin(theta))
        cos_t = float(np.cos(theta))
        # Smooth triangle/sine wave in [0, 1] for dolly zoom & rack focus
        wave01 = 0.5 * (1.0 - cos_t)

        # Compute background transform
        if preset == CameraPreset.ORBIT:
            bg_tx = -sin_t * max_shift_x * 0.25
            bg_ty = -cos_t * max_shift_y * 0.25
            bg_scale = overscan
            bg_yaw = sin_t * 2.2 * amplitude
            bg_pitch = cos_t * 1.2 * amplitude
            bg_blur = 0.0
        elif preset == CameraPreset.DOLLY_ZOOM:
            # Hitchcock Vertigo effect: background magnifies while foreground stays anchored
            bg_tx, bg_ty = 0.0, 0.0
            bg_scale = overscan + 0.14 * wave01 * amplitude
            bg_yaw, bg_pitch = 0.0, 0.0
            bg_blur = 1.8 * wave01 * amplitude
        elif preset == CameraPreset.PARALLAX_PAN:
            bg_tx = -sin_t * max_shift_x * 0.20
            bg_ty = 0.0
            bg_scale = overscan
            bg_yaw = sin_t * 1.2 * amplitude
            bg_pitch = 0.0
            bg_blur = 0.0
        else:  # RACK_FOCUS
            bg_tx = -sin_t * max_shift_x * 0.10
            bg_ty = 0.0
            bg_scale = overscan
            bg_yaw = sin_t * 0.8 * amplitude
            bg_pitch = 0.0
            # Focus plane sweeps smoothly from far (0.0) to near (1.0)
            bg_blur = abs(wave01 - 0.0) * 6.5 * amplitude

        warped_bg = _warp_layer_perspective(
            bg_rgba, bg_tx, bg_ty, bg_scale, bg_yaw, bg_pitch, focal_px
        )
        if bg_blur > 0.25:
            warped_bg = _apply_bokeh(warped_bg, bg_blur)
        canvas = warped_bg[..., :3].copy()

        # Composite each foreground depth plane
        for rgba_layer, disp in zip(layer_rgbas, disparities):
            if preset == CameraPreset.ORBIT:
                tx = sin_t * max_shift_x * disp
                ty = cos_t * max_shift_y * disp
                sc = overscan + 0.025 * disp * (1.0 + 0.5 * cos_t)
                yaw = sin_t * (2.2 + 2.5 * disp) * amplitude
                pitch = cos_t * (1.2 + 1.5 * disp) * amplitude
                blur = 0.0
            elif preset == CameraPreset.DOLLY_ZOOM:
                tx, ty = 0.0, 0.0
                # Closer layers zoom LESS (counter-scale) while far BG expands -> true Vertigo!
                sc = overscan + 0.14 * (1.0 - 0.85 * disp) * wave01 * amplitude
                yaw, pitch = 0.0, 0.0
                blur = 0.0
            elif preset == CameraPreset.PARALLAX_PAN:
                tx = sin_t * max_shift_x * (1.25 * disp)
                ty = 0.0
                sc = overscan
                yaw = sin_t * (1.2 + 1.5 * disp) * amplitude
                pitch = 0.0
                blur = 0.0
            else:  # RACK_FOCUS
                tx = sin_t * max_shift_x * (0.4 * disp)
                ty = 0.0
                sc = overscan
                yaw = sin_t * (0.8 + 0.8 * disp) * amplitude
                pitch = 0.0
                blur = abs(wave01 - disp) * 6.5 * amplitude

            warped = _warp_layer_perspective(rgba_layer, tx, ty, sc, yaw, pitch, focal_px)
            if blur > 0.25:
                warped = _apply_bokeh(warped, blur)

            alpha = np.clip(warped[..., 3:4] / 255.0, 0.0, 1.0)
            canvas = canvas * (1.0 - alpha) + warped[..., :3] * alpha

        frames.append(np.clip(canvas, 0, 255).astype(np.uint8))

    return frames


def render_camera_animation(
    scene: SceneDecomposition,
    output_path: str | Path,
    preset: CameraPreset | str = CameraPreset.ORBIT,
    num_frames: int = 48,
    fps: int = 24,
    amplitude: float = 1.0,
    max_width: Optional[int] = 960,
) -> Path:
    """Render a 3D camera animation to .mp4 or .gif cleanly."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = generate_camera_frames(
        scene,
        preset=preset,
        num_frames=num_frames,
        amplitude=amplitude,
        max_width=max_width,
    )

    suffix = out_path.suffix.lower()
    if suffix == ".gif":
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
