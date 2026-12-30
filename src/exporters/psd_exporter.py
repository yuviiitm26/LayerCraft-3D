"""Multi-layer editable Photoshop (.PSD) exporter using psd-tools."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.types import SceneDecomposition


def export_scene_to_psd(
    scene: SceneDecomposition,
    output_path: str | Path,
    include_intrinsics: bool = True,
    include_depth_layer: bool = True,
) -> Path:
    """Export decomposed layers into a real multi-layer RGBA .PSD file.

    Layer Stack (bottom -> top, matching Photoshop / Photopea / GIMP conventions):
      1. Clean Inpainted Background (Layer 0)
      2. Depth-Sorted RGBA Foreground Layers (farthest -> closest)
      3. Optional Hidden Utility Layers:
         - Depth Map (hidden by default)
         - Intrinsic Albedo / Shading (Multiply) / Residual (Linear Dodge) per scene
    """
    from psd_tools import PSDImage
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import BlendMode

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = scene.original_image.size
    psd = PSDImage.new(mode="RGBA", size=(width, height), color=(0, 0, 0, 0))

    def _add_layer(
        pil_img: Image.Image,
        name: str,
        visible: bool = True,
        blend_mode: BlendMode = BlendMode.NORMAL,
        opacity: int = 255,
    ) -> None:
        rgba = pil_img.convert("RGBA")
        if rgba.size != (width, height):
            rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
        if hasattr(psd, "create_pixel_layer"):
            layer = psd.create_pixel_layer(
                rgba,
                name=name,
                top=0,
                left=0,
                opacity=opacity,
                blend_mode=blend_mode,
            )
            layer.visible = visible
        else:
            layer = PixelLayer.frompil(rgba, psd, name=name, top=0, left=0)
            layer.opacity = opacity
            layer.blend_mode = blend_mode
            layer.visible = visible
            psd.append(layer)

    # 1. Clean reconstructed background at bottom
    _add_layer(scene.clean_background, "00_Clean_Background", visible=True)

    # 2. Optional hidden background intrinsics (editable lighting basis)
    if include_intrinsics and scene.bg_albedo is not None and scene.bg_shading is not None:
        _add_layer(scene.bg_albedo, "BG_Intrinsic_Albedo", visible=False)
        _add_layer(
            scene.bg_shading,
            "BG_Intrinsic_Shading",
            visible=False,
            blend_mode=BlendMode.MULTIPLY,
        )
        if scene.bg_residual is not None:
            _add_layer(
                scene.bg_residual,
                "BG_Intrinsic_Residual",
                visible=False,
                blend_mode=BlendMode.LINEAR_DODGE,
            )

    # 3. Depth-sorted foreground RGBA layers (far -> near)
    for layer in sorted(scene.layers, key=lambda l: l.z_index):
        depth_tag = (
            f"{layer.metric_depth_m:.1f}m"
            if layer.metric_depth_m is not None
            else f"d{layer.depth_score:.2f}"
        )
        display_name = f"Z{layer.z_index + 1:02d}_{layer.layer_id} ({depth_tag})"
        _add_layer(layer.rgba_image, display_name, visible=True)

        if include_intrinsics and layer.albedo is not None and layer.shading is not None:
            _add_layer(layer.albedo, f"  {layer.layer_id}_albedo", visible=False)
            _add_layer(
                layer.shading,
                f"  {layer.layer_id}_shading",
                visible=False,
                blend_mode=BlendMode.MULTIPLY,
            )

    # 4. Reference depth map & original reference (hidden at top for easy A/B toggle)
    if include_depth_layer:
        _add_layer(scene.depth_map_visual, "Ref_Depth_Map", visible=False)
    _add_layer(scene.original_image, "Ref_Original_Flat", visible=False)

    psd.save(str(out_path))
    return out_path
