"""OpenRaster (.ORA) Multi-Layer Exporter for Krita, GIMP & MyPaint (Zero Adobe Dependency).

Follows the OpenRaster specification (ZIP archive with `mimetype`, `stack.xml`,
`mergedimage.png`, `Thumbnails/thumbnail.png`, and `data/*.png` layers).
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

from src.exporters.compositing import recomposite_scene
from src.types import SceneDecomposition


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def export_scene_to_ora(
    scene: SceneDecomposition,
    output_path: str | Path,
    include_intrinsics: bool = True,
) -> Path:
    """Export decomposed layers into a standards-compliant OpenRaster `.ora` file."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = scene.original_image.size
    image_el = ET.Element("image", {"version": "0.0.3", "w": str(width), "h": str(height)})
    stack_el = ET.SubElement(image_el, "stack")

    png_entries: list[tuple[str, bytes]] = []

    def _add_layer(
        pil_img: Image.Image,
        name: str,
        filename: str,
        visible: bool = True,
        composite_op: str = "svg:src-over",
        opacity: float = 1.0,
    ) -> None:
        rgba = pil_img.convert("RGBA")
        if rgba.size != (width, height):
            rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
        src_path = f"data/{filename}"
        png_entries.append((src_path, _pil_to_png_bytes(rgba)))
        ET.SubElement(
            stack_el,
            "layer",
            {
                "name": name,
                "src": src_path,
                "x": "0",
                "y": "0",
                "opacity": f"{opacity:.2f}",
                "visibility": "visible" if visible else "hidden",
                "composite-op": composite_op,
            },
        )

    # OpenRaster stack.xml lists TOP-TO-BOTTOM (closest foreground first, background last)
    _add_layer(scene.depth_map_visual, "Ref_Depth_Map", "ref_depth.png", visible=False)

    for layer in sorted(scene.layers, key=lambda l: l.z_index, reverse=True):
        _add_layer(
            layer.rgba_image,
            f"Z{layer.z_index + 1:02d}_{layer.layer_id}",
            f"z{layer.z_index:02d}_{layer.layer_id}.png",
            visible=True,
        )
        if include_intrinsics and layer.albedo is not None and layer.shading is not None:
            _add_layer(
                layer.shading,
                f"{layer.layer_id}_shading",
                f"z{layer.z_index:02d}_{layer.layer_id}_shading.png",
                visible=False,
                composite_op="svg:multiply",
            )
            _add_layer(
                layer.albedo,
                f"{layer.layer_id}_albedo",
                f"z{layer.z_index:02d}_{layer.layer_id}_albedo.png",
                visible=False,
            )

    _add_layer(scene.clean_background, "00_Clean_Background", "00_clean_background.png", visible=True)

    merged = recomposite_scene(scene)
    thumb = merged.copy()
    thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)

    stack_xml = b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(image_el, encoding="utf-8")

    with zipfile.ZipFile(out_path, "w") as zf:
        # OpenRaster spec requires `mimetype` first and uncompressed (ZIP_STORED)
        zf.writestr("mimetype", "image/openraster", compress_type=zipfile.ZIP_STORED)
        zf.writestr("stack.xml", stack_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("mergedimage.png", _pil_to_png_bytes(merged), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("Thumbnails/thumbnail.png", _pil_to_png_bytes(thumb), compress_type=zipfile.ZIP_DEFLATED)
        for rel_path, data in png_entries:
            zf.writestr(rel_path, data, compress_type=zipfile.ZIP_DEFLATED)

    return out_path
