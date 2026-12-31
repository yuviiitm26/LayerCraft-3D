"""Native glTF 2.0 Binary (.GLB) 3D Scene Exporter (Blender, Unity, Unreal, WebAR).

Exports a decomposed SceneDecomposition into a standards-compliant `.glb` file with
zero extra heavy dependencies (pure NumPy + Python `struct` + `json`):
  - Clean Inpainted Background + each depth-sorted Foreground RGBA layer as a
    subdivided 3D mesh displaced along -Z by `depth_map_normalized`.
  - Embedded PNG textures (`baseColorTexture`) with proper `BLEND` alpha transparency.
  - Perspective camera node matched to the estimated focal length (`focal_length_px`).
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from src.types import SceneDecomposition


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _encode_png(image: Image.Image, max_width: int = 1024, rgb_only: bool = False) -> bytes:
    im = image.convert("RGB") if rgb_only else image.convert("RGBA")
    if im.width > max_width:
        scale = max_width / float(im.width)
        im = im.resize((max_width, max(1, int(im.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _build_plane_mesh_arrays(
    width_m: float,
    height_m: float,
    z_offset: float,
    depth_grid: np.ndarray,
    relief_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build subdivided grid vertices (N, 3), UVs (N, 2), and triangle indices (M,)."""
    rows, cols = depth_grid.shape
    xs = np.linspace(-width_m * 0.5, width_m * 0.5, cols, dtype=np.float32)
    ys = np.linspace(height_m * 0.5, -height_m * 0.5, rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Displace closer pixels toward +Z (toward camera at +Z looking toward -Z)
    gz = np.full_like(gx, z_offset, dtype=np.float32) + depth_grid.astype(np.float32) * relief_scale

    positions = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)

    us = np.linspace(0.0, 1.0, cols, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    gu, gv = np.meshgrid(us, vs)
    uvs = np.stack([gu, gv], axis=-1).reshape(-1, 2).astype(np.float32)

    # Two triangles per grid quad (CCW front-facing toward +Z)
    r_idx = np.arange(rows - 1, dtype=np.uint32)[:, None]
    c_idx = np.arange(cols - 1, dtype=np.uint32)[None, :]
    v0 = r_idx * cols + c_idx
    v1 = v0 + 1
    v2 = v0 + cols
    v3 = v2 + 1

    tri1 = np.stack([v0, v2, v1], axis=-1)
    tri2 = np.stack([v1, v2, v3], axis=-1)
    indices = np.concatenate([tri1.reshape(-1), tri2.reshape(-1)], axis=0).astype(np.uint32)
    return positions, uvs, indices


def export_scene_to_glb(
    scene: SceneDecomposition,
    output_path: str | Path,
    grid_cols: int = 64,
    grid_rows: int = 48,
    relief_scale: float = 0.35,
    max_texture_width: int = 1024,
) -> Path:
    """Export a decomposed scene as a self-contained binary `.glb` (glTF 2.0) 3D file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    w_px, h_px = scene.original_image.size
    aspect = float(w_px) / float(max(1, h_px))
    plane_h = 2.0
    plane_w = plane_h * aspect

    focal_px = float(scene.focal_length_px or (0.85 * max(w_px, h_px)))
    yfov = float(2.0 * np.arctan((h_px * 0.5) / max(1.0, focal_px)))
    cam_z = float((plane_h * 0.5) / np.tan(max(0.1, yfov * 0.5)))

    # Downsample normalized depth map to mesh grid resolution
    depth_pil = Image.fromarray(
        np.clip(scene.depth_map_normalized * 255.0, 0, 255).astype(np.uint8),
        mode="L",
    ).resize((grid_cols, grid_rows), Image.Resampling.BILINEAR)
    depth_grid = np.array(depth_pil, dtype=np.float32) / 255.0

    bin_chunks: List[bytes] = []
    buffer_views: List[Dict[str, Any]] = []
    accessors: List[Dict[str, Any]] = []
    images_gltf: List[Dict[str, Any]] = []
    textures: List[Dict[str, Any]] = []
    materials: List[Dict[str, Any]] = []
    meshes: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []

    current_offset = 0

    def _append_bytes(raw: bytes, target: int | None = None) -> int:
        nonlocal current_offset
        padded = _pad4(raw)
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": current_offset,
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        bin_chunks.append(padded)
        current_offset += len(padded)
        return idx

    # Build list of (name, PIL image, z_norm, is_bg)
    sorted_layers = sorted(scene.layers, key=lambda l: l.z_index)
    items: List[Tuple[str, Image.Image, float, bool]] = [
        ("00_Clean_Background", scene.clean_background, 0.0, True)
    ]
    n_fg = max(1, len(sorted_layers))
    for i, layer in enumerate(sorted_layers):
        z_norm = 0.18 + 0.82 * (0.5 * float(layer.depth_score) + 0.5 * ((i + 1) / float(n_fg)))
        items.append((f"Z{i + 1:02d}_{layer.layer_id}", layer.rgba_image, z_norm, False))

    scene_node_indices: List[int] = []
    for name, pil_img, z_norm, is_bg in items:
        z_pos = z_norm * 0.65
        # Scale plane slightly to stay perspective-matched from the camera
        persp_scale = max(0.2, (cam_z - z_pos) / cam_z)
        positions, uvs, indices = _build_plane_mesh_arrays(
            width_m=plane_w * persp_scale,
            height_m=plane_h * persp_scale,
            z_offset=z_pos,
            depth_grid=depth_grid,
            relief_scale=(relief_scale if is_bg else relief_scale * 0.45) * persp_scale,
        )

        # Geometry buffer views & accessors
        pos_bv = _append_bytes(positions.tobytes(), target=34962)  # ARRAY_BUFFER
        uv_bv = _append_bytes(uvs.tobytes(), target=34962)
        idx_bv = _append_bytes(indices.tobytes(), target=34963)  # ELEMENT_ARRAY_BUFFER

        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,  # FLOAT
                "count": int(positions.shape[0]),
                "type": "VEC3",
                "min": [float(v) for v in positions.min(axis=0)],
                "max": [float(v) for v in positions.max(axis=0)],
            }
        )
        uv_acc = len(accessors)
        accessors.append(
            {
                "bufferView": uv_bv,
                "componentType": 5126,
                "count": int(uvs.shape[0]),
                "type": "VEC2",
            }
        )
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": 5125,  # UNSIGNED_INT
                "count": int(indices.shape[0]),
                "type": "SCALAR",
            }
        )

        # Texture & material
        png_bytes = _encode_png(pil_img, max_width=max_texture_width, rgb_only=is_bg)
        img_bv = _append_bytes(png_bytes)
        img_idx = len(images_gltf)
        images_gltf.append({"bufferView": img_bv, "mimeType": "image/png", "name": name})

        tex_idx = len(textures)
        textures.append({"sampler": 0, "source": img_idx})

        mat_idx = len(materials)
        materials.append(
            {
                "name": f"Mat_{name}",
                "doubleSided": True,
                "alphaMode": "OPAQUE" if is_bg else "BLEND",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": tex_idx},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
            }
        )

        mesh_idx = len(meshes)
        meshes.append(
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": pos_acc, "TEXCOORD_0": uv_acc},
                        "indices": idx_acc,
                        "material": mat_idx,
                    }
                ],
            }
        )

        node_idx = len(nodes)
        nodes.append({"name": name, "mesh": mesh_idx})
        scene_node_indices.append(node_idx)

    # Add matched perspective camera node
    cam_node_idx = len(nodes)
    nodes.append(
        {
            "name": "LayerCraft_Camera",
            "camera": 0,
            "translation": [0.0, 0.0, cam_z],
        }
    )
    scene_node_indices.append(cam_node_idx)

    gltf_doc: Dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "LayerCraft-3D v4.0",
        },
        "scene": 0,
        "scenes": [{"name": "LayerCraftScene", "nodes": scene_node_indices}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": textures,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": images_gltf,
        "cameras": [
            {
                "type": "perspective",
                "perspective": {
                    "aspectRatio": round(aspect, 5),
                    "yfov": round(yfov, 5),
                    "znear": 0.05,
                    "zfar": 100.0,
                },
            }
        ],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": current_offset}],
    }

    json_bytes = _pad4(
        json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"),
        pad_byte=b" ",
    )
    bin_bytes = b"".join(bin_chunks)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    with open(out_path, "wb") as f:
        # GLB Header: magic ('glTF'), version (2), total length
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        # Chunk 0: JSON
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        # Chunk 1: BIN
        f.write(struct.pack("<II", len(bin_bytes), 0x004E4942))
        f.write(bin_bytes)

    return out_path
