"""Adobe After Effects 3D Camera Auto-Importer (.JSX ExtendScript) Exporter.

Exports all decomposed layers as RGBA PNGs alongside a ready-to-run `import_layercraft_3d.jsx`
ExtendScript. Running `File -> Scripts -> Run Script File...` inside After Effects
automatically creates a matched composition, enables 3D switches, places every layer at
its depth-sorted Z position with perspective scale compensation, and adds a 3D Camera.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.types import SceneDecomposition


def export_scene_to_after_effects(
    scene: SceneDecomposition,
    output_dir: str | Path,
    comp_name: str = "LayerCraft_3D_Comp",
    duration_sec: float = 6.0,
    fps: float = 24.0,
    depth_spread_px: float = 1200.0,
) -> Path:
    """Export RGBA PNG stack + 1-click After Effects `.jsx` 3D setup script."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir / "ae_layers"
    png_dir.mkdir(exist_ok=True)

    width, height = scene.original_image.size
    focal_px = float(scene.focal_length_px or (0.85 * max(width, height)))

    layer_specs: List[Dict[str, Any]] = []

    # Layer 0: Clean Inpainted Background (farthest Z)
    bg_rel = "ae_layers/00_clean_background.png"
    scene.clean_background.convert("RGBA").save(out_dir / bg_rel)
    layer_specs.append(
        {
            "name": "00_Clean_Background",
            "file": bg_rel,
            "zOffset": round(depth_spread_px, 2),
            "scalePct": round(((focal_px + depth_spread_px) / focal_px) * 100.0, 2),
        }
    )

    sorted_layers = sorted(scene.layers, key=lambda l: l.z_index)
    n_fg = max(1, len(sorted_layers))
    for i, layer in enumerate(sorted_layers):
        rel = f"ae_layers/z{i + 1:02d}_{layer.layer_id}.png"
        layer.rgba_image.convert("RGBA").save(out_dir / rel)
        z_norm = 0.18 + 0.82 * (0.5 * float(layer.depth_score) + 0.5 * ((i + 1) / float(n_fg)))
        # Closer objects sit nearer Z=0; farther objects sit deeper toward +depth_spread_px
        z_pos = round((1.0 - z_norm) * depth_spread_px, 2)
        scale_pct = round(((focal_px + z_pos) / focal_px) * 100.0, 2)
        layer_specs.append(
            {
                "name": f"Z{i + 1:02d}_{layer.layer_id}",
                "file": rel,
                "zOffset": z_pos,
                "scalePct": scale_pct,
            }
        )

    specs_json = json.dumps(layer_specs, indent=2)

    jsx = f"""// LayerCraft 3D — Adobe After Effects 3D Scene Auto-Importer
// Usage: In After Effects, go to File -> Scripts -> Run Script File... and select this .jsx file.
(function () {{
    app.beginUndoGroup("Import LayerCraft 3D Scene");

    var scriptFile = new File($.fileName);
    var baseFolder = scriptFile.parent;

    var compW = {width};
    var compH = {height};
    var compFps = {fps};
    var compDur = {duration_sec};
    var focalPx = {round(focal_px, 2)};

    var comp = app.project.items.addComp("{comp_name}", compW, compH, 1.0, compDur, compFps);
    var folder = app.project.items.addFolder("{comp_name}_Assets");

    var specs = {specs_json};

    for (var i = 0; i < specs.length; i++) {{
        var itemSpec = specs[i];
        var imgFile = new File(baseFolder.fsName + "/" + itemSpec.file);
        if (!imgFile.exists) {{
            alert("Missing layer file: " + imgFile.fsName);
            continue;
        }}
        var importOpts = new ImportOptions(imgFile);
        var footage = app.project.importFile(importOpts);
        footage.parentFolder = folder;

        var avLayer = comp.layers.add(footage);
        avLayer.name = itemSpec.name;
        avLayer.threeDLayer = true;
        avLayer.property("Transform").property("Position").setValue([compW / 2, compH / 2, itemSpec.zOffset]);
        avLayer.property("Transform").property("Scale").setValue([itemSpec.scalePct, itemSpec.scalePct, 100]);
    }}

    // Add matched 3D Camera with subtle default orbit keyframe
    var cam = comp.layers.addCamera("LayerCraft_3D_Camera", [compW / 2, compH / 2]);
    cam.property("Camera Options").property("Zoom").setValue(focalPx);
    var camPos = cam.property("Transform").property("Position");
    camPos.setValueAtTime(0, [compW / 2 - 45, compH / 2, -focalPx]);
    camPos.setValueAtTime(compDur / 2, [compW / 2 + 45, compH / 2 - 15, -focalPx + 35]);
    camPos.setValueAtTime(compDur, [compW / 2 - 45, compH / 2, -focalPx]);

    comp.openInViewer();
    app.endUndoGroup();
}})();
"""

    jsx_path = out_dir / "import_layercraft_3d.jsx"
    jsx_path.write_text(jsx, encoding="utf-8")
    return jsx_path
