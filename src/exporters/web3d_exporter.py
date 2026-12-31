"""Standalone Zero-GPU Interactive Three.js 3D Scene HTML Exporter.

Exports any decomposed scene as a single self-contained `.html` file that runs in any
browser (or GitHub Pages) with mouse/touch 3D perspective orbit, an interactive
"Explode Layers" 3D depth slider, auto-orbit mode, and per-layer visibility toggles.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.stages.depth import colorize_depth_map
from src.stages.intrinsics import multi_scale_retinex
from src.types import DecomposedLayer, SceneDecomposition


def _image_to_data_uri(image: Image.Image, max_width: int = 1280, fmt: str = "PNG") -> str:
    im = image
    if im.width > max_width:
        scale = max_width / float(im.width)
        im = im.resize((max_width, max(1, int(im.height * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        im.convert("RGB").save(buf, format="JPEG", quality=90, optimize=True)
        mime = "image/jpeg"
    else:
        im.convert("RGBA").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def export_scene_to_web3d_html(
    scene: SceneDecomposition,
    output_path: str | Path,
    title: str = "LayerCraft 3D — Interactive Layered Scene",
    max_width: int = 1200,
) -> Path:
    """Export decomposed layers into a single interactive Three.js 3D HTML viewer."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = scene.original_image.size
    aspect = float(width) / float(max(1, height))

    bg_uri = _image_to_data_uri(scene.clean_background, max_width=max_width, fmt="JPEG")
    depth_u8 = (scene.depth_map_normalized * 255.0).clip(0, 255).astype("uint8")
    depth_pil = Image.fromarray(depth_u8, mode="L").convert("RGB")
    depth_uri = _image_to_data_uri(depth_pil, max_width=384, fmt="JPEG")
    sorted_layers = sorted(scene.layers, key=lambda l: l.z_index)

    layer_payload: List[Dict[str, Any]] = [
        {
            "id": "clean_background",
            "label": "00 · Clean Inpainted Background",
            "zNorm": 0.0,
            "metricDepthM": None,
            "uri": bg_uri,
            "isBackground": True,
        }
    ]

    n_fg = max(1, len(sorted_layers))
    for i, layer in enumerate(sorted_layers):
        # Blend normalized depth and rank order so layers never Z-fight
        z_norm = 0.18 + 0.82 * (0.5 * float(layer.depth_score) + 0.5 * ((i + 1) / float(n_fg)))
        layer_payload.append(
            {
                "id": layer.layer_id,
                "label": f"Z{i + 1:02d} · {layer.layer_id}",
                "zNorm": round(z_norm, 4),
                "metricDepthM": (
                    round(float(layer.metric_depth_m), 2)
                    if layer.metric_depth_m is not None
                    else None
                ),
                "uri": _image_to_data_uri(layer.rgba_image, max_width=max_width, fmt="PNG"),
                "isBackground": False,
            }
        )

    scene_json = json.dumps(
        {
            "title": title,
            "aspect": round(aspect, 5),
            "prompt": scene.prompt_used,
            "focalLengthPx": round(float(scene.focal_length_px or 0.0), 1),
            "depthUri": depth_uri,
            "layers": layer_payload,
        }
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: rgba(15, 21, 33, 0.82);
      --border: rgba(148, 163, 184, 0.22);
      --text: #e6edf3;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{ width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: Inter, system-ui, -apple-system, sans-serif; }}
    #canvas-host {{ width: 100vw; height: 100vh; cursor: grab; }}
    #canvas-host:active {{ cursor: grabbing; }}
    .hud {{
      position: fixed; top: 16px; left: 16px; width: 290px; max-height: calc(100vh - 32px);
      overflow-y: auto; background: var(--panel); backdrop-filter: blur(12px);
      border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
      box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45); transition: transform 0.25s ease;
    }}
    .hud.collapsed {{ transform: translateX(-320px); }}
    .hud h1 {{ font-size: 15px; font-weight: 700; letter-spacing: 0.2px; margin-bottom: 4px; }}
    .hud .sub {{ font-size: 11px; color: var(--muted); margin-bottom: 12px; line-height: 1.4; }}
    .control {{ margin-bottom: 11px; }}
    .control label {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
    .control input[type="range"] {{ width: 100%; accent-color: var(--accent); }}
    .btn-row {{ display: flex; gap: 6px; margin-bottom: 12px; flex-wrap: wrap; }}
    button {{
      flex: 1; background: rgba(56, 189, 248, 0.14); color: var(--text);
      border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 8px;
      padding: 6px 8px; font-size: 11px; font-weight: 600; cursor: pointer;
    }}
    button.active {{ background: var(--accent); color: #06101c; }}
    .layers-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin: 8px 0 6px; }}
    .layer-item {{ display: flex; align-items: center; gap: 8px; font-size: 12px; padding: 4px 0; }}
    .layer-item input {{ accent-color: var(--accent); }}
    .toggle-hud {{
      position: fixed; top: 16px; right: 16px; width: auto; flex: none;
      background: var(--panel); border: 1px solid var(--border); padding: 7px 12px;
      backdrop-filter: blur(10px);
    }}
    .hint {{
      position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%);
      font-size: 11px; color: var(--muted); background: var(--panel);
      padding: 6px 12px; border-radius: 999px; border: 1px solid var(--border);
      pointer-events: none;
    }}
  </style>
</head>
<body>
  <div id="canvas-host"></div>
  <button class="toggle-hud" id="toggleHudBtn">Hide HUD</button>
  <aside class="hud" id="hudPanel">
    <h1>LayerCraft 3D Viewer</h1>
    <div class="sub" id="sceneMeta"></div>
    <div class="btn-row">
      <button id="orbitBtn" class="active">Auto Orbit</button>
      <button id="explodeBtn">Exploded 3D</button>
      <button id="resetBtn">Reset</button>
    </div>
    <div class="control">
      <label><span>Depth Separation</span><span id="depthVal">1.0x</span></label>
      <input id="depthSlider" type="range" min="0" max="4" step="0.05" value="1.0" />
    </div>
    <div class="control">
      <label><span>3D Mesh Relief</span><span id="reliefVal">0.35</span></label>
      <input id="reliefSlider" type="range" min="0" max="1.2" step="0.05" value="0.35" />
    </div>
    <div class="control">
      <label><span>Mouse Parallax</span><span id="tiltVal">1.0x</span></label>
      <input id="tiltSlider" type="range" min="0" max="2.5" step="0.05" value="1.0" />
    </div>
    <div class="layers-title">Decomposed Layers (Toggle Visibility)</div>
    <div id="layerList"></div>
  </aside>
  <div class="hint">Move mouse or drag to orbit · Scroll to zoom · Toggle Exploded 3D to inspect layers</div>

  <script id="scene-data" type="application/json">{scene_json}</script>
  <script type="module">
    import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js';

    const data = JSON.parse(document.getElementById('scene-data').textContent);
    const host = document.getElementById('canvas-host');
    document.getElementById('sceneMeta').textContent =
      `${{data.layers.length - 1}} foreground layers · prompt: "${{data.prompt}}"`;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b0f17);

    const fovDeg = 42;
    const baseCamZ = 2.65;
    const camera = new THREE.PerspectiveCamera(fovDeg, window.innerWidth / window.innerHeight, 0.05, 50);
    camera.position.set(0, 0, baseCamZ);

    const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false }});
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const group = new THREE.Group();
    scene.add(group);
    scene.add(new THREE.AmbientLight(0xffffff, 3.1));

    // Base plane height at z=0 so image fills ~82% of viewport height
    const baseHeight = 2.0 * Math.tan(THREE.MathUtils.degToRad(fovDeg / 2)) * baseCamZ * 0.82;
    const baseWidth = baseHeight * data.aspect;

    const loader = new THREE.TextureLoader();
    const depthTex = loader.load(data.depthUri);
    depthTex.minFilter = THREE.LinearFilter;
    const meshes = [];
    const layerListEl = document.getElementById('layerList');

    data.layers.forEach((layer, idx) => {{
      const tex = loader.load(layer.uri);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.minFilter = THREE.LinearFilter;
      // Subdivided 3D mesh with depth-map displacement for true sculpted 3D relief
      const mat = new THREE.MeshStandardMaterial({{
        map: tex,
        displacementMap: depthTex,
        displacementScale: layer.isBackground ? 0.35 : 0.16,
        displacementBias: layer.isBackground ? -0.10 : -0.04,
        roughness: 1.0,
        metalness: 0.0,
        transparent: !layer.isBackground,
        alphaTest: layer.isBackground ? 0.0 : 0.02,
        side: THREE.DoubleSide,
      }});
      const geo = new THREE.PlaneGeometry(baseWidth, baseHeight, 128, 96);
      const mesh = new THREE.Mesh(geo, mat);
      mesh.renderOrder = idx;
      mesh.userData = {{ zNorm: layer.zNorm, isBackground: layer.isBackground }};
      group.add(mesh);
      meshes.push(mesh);

      const row = document.createElement('label');
      row.className = 'layer-item';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = true;
      cb.addEventListener('change', () => {{ mesh.visible = cb.checked; }});
      const text = document.createElement('span');
      const depthInfo = layer.metricDepthM ? ` (${{layer.metricDepthM}}m)` : '';
      text.textContent = layer.label + depthInfo;
      row.appendChild(cb);
      row.appendChild(text);
      layerListEl.appendChild(row);
    }});

    let depthScale = 1.0;
    let tiltScale = 1.0;
    let autoOrbit = true;
    let explodedMode = false;
    let pointerX = 0, pointerY = 0;
    let dragRotY = 0, dragRotX = 0;
    let isDragging = false, lastX = 0, lastY = 0;
    let zoomZ = baseCamZ;

    function updateLayerDepths() {{
      const maxSpread = 0.55 * depthScale;
      meshes.forEach((mesh) => {{
        const z = mesh.userData.zNorm * maxSpread;
        mesh.position.z = z;
        // Perspective compensation keeps layers pixel-aligned from the center camera!
        const s = (baseCamZ - z) / baseCamZ;
        mesh.scale.set(s, s, 1);
      }});
    }}
    updateLayerDepths();

    const depthSlider = document.getElementById('depthSlider');
    const reliefSlider = document.getElementById('reliefSlider');
    const tiltSlider = document.getElementById('tiltSlider');
    const orbitBtn = document.getElementById('orbitBtn');
    const explodeBtn = document.getElementById('explodeBtn');
    const resetBtn = document.getElementById('resetBtn');
    const toggleHudBtn = document.getElementById('toggleHudBtn');
    const hudPanel = document.getElementById('hudPanel');

    depthSlider.addEventListener('input', (e) => {{
      depthScale = parseFloat(e.target.value);
      document.getElementById('depthVal').textContent = depthScale.toFixed(2) + 'x';
      updateLayerDepths();
    }});
    reliefSlider.addEventListener('input', (e) => {{
      const val = parseFloat(e.target.value);
      document.getElementById('reliefVal').textContent = val.toFixed(2);
      meshes.forEach((m) => {{
        m.material.displacementScale = m.userData.isBackground ? val : val * 0.45;
      }});
    }});
    tiltSlider.addEventListener('input', (e) => {{
      tiltScale = parseFloat(e.target.value);
      document.getElementById('tiltVal').textContent = tiltScale.toFixed(2) + 'x';
    }});
    orbitBtn.addEventListener('click', () => {{
      autoOrbit = !autoOrbit;
      orbitBtn.classList.toggle('active', autoOrbit);
    }});
    explodeBtn.addEventListener('click', () => {{
      explodedMode = !explodedMode;
      explodeBtn.classList.toggle('active', explodedMode);
      depthScale = explodedMode ? 2.6 : 1.0;
      depthSlider.value = depthScale;
      document.getElementById('depthVal').textContent = depthScale.toFixed(2) + 'x';
      dragRotY = explodedMode ? -0.58 : 0.0;
      dragRotX = explodedMode ? 0.16 : 0.0;
      zoomZ = explodedMode ? baseCamZ * 1.25 : baseCamZ;
      updateLayerDepths();
    }});
    resetBtn.addEventListener('click', () => {{
      explodedMode = false;
      explodeBtn.classList.remove('active');
      depthScale = 1.0; depthSlider.value = 1.0;
      document.getElementById('depthVal').textContent = '1.00x';
      dragRotX = 0; dragRotY = 0; zoomZ = baseCamZ;
      updateLayerDepths();
    }});
    toggleHudBtn.addEventListener('click', () => {{
      const collapsed = hudPanel.classList.toggle('collapsed');
      toggleHudBtn.textContent = collapsed ? 'Show HUD' : 'Hide HUD';
    }});

    window.addEventListener('pointermove', (e) => {{
      pointerX = (e.clientX / window.innerWidth) * 2 - 1;
      pointerY = (e.clientY / window.innerHeight) * 2 - 1;
      if (isDragging) {{
        dragRotY += (e.clientX - lastX) * 0.006;
        dragRotX = THREE.MathUtils.clamp(dragRotX + (e.clientY - lastY) * 0.006, -0.7, 0.7);
        lastX = e.clientX; lastY = e.clientY;
      }}
    }});
    host.addEventListener('pointerdown', (e) => {{ isDragging = true; lastX = e.clientX; lastY = e.clientY; }});
    window.addEventListener('pointerup', () => {{ isDragging = false; }});
    host.addEventListener('wheel', (e) => {{
      zoomZ = THREE.MathUtils.clamp(zoomZ + e.deltaY * 0.0018, 1.4, 5.5);
    }}, {{ passive: true }});
    window.addEventListener('resize', () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    const clock = new THREE.Clock();
    function animate() {{
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      const orbitY = autoOrbit ? Math.sin(t * 0.85) * 0.16 * tiltScale : 0;
      const orbitX = autoOrbit ? Math.cos(t * 0.65) * 0.06 * tiltScale : 0;
      const targetRotY = dragRotY + orbitY + pointerX * 0.12 * tiltScale;
      const targetRotX = dragRotX + orbitX + pointerY * 0.07 * tiltScale;

      group.rotation.y += (targetRotY - group.rotation.y) * 0.08;
      group.rotation.x += (targetRotX - group.rotation.x) * 0.08;
      camera.position.z += (zoomZ - camera.position.z) * 0.1;
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>
"""

    out_path.write_text(html, encoding="utf-8")
    return out_path


def load_scene_from_web3d_html(
    html_path: str | Path,
    original_image_path: Optional[str | Path] = None,
) -> SceneDecomposition:
    """Reconstruct a ready-to-edit SceneDecomposition from an exported Three.js .html file.

    Enables instant 0-GPU local prompt editing, relighting, and 3D video rendering on any laptop.
    """
    html_text = Path(html_path).read_text(encoding="utf-8")
    m = re.search(
        r'<script id="scene-data" type="application/json">(.*?)</script>',
        html_text,
        re.DOTALL,
    )
    if not m:
        raise ValueError(f"No embedded LayerCraft scene-data found in {html_path}")
    data = json.loads(m.group(1))

    def _decode_uri(uri: str) -> Image.Image:
        b64 = uri.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64)))

    clean_bg = _decode_uri(data["layers"][0]["uri"]).convert("RGB")
    w, h = clean_bg.size

    if original_image_path and Path(original_image_path).exists():
        orig_img = (
            Image.open(original_image_path)
            .convert("RGB")
            .resize((w, h), Image.Resampling.LANCZOS)
        )
    else:
        # Re-composite clean background + embedded layers as original reference
        comp = clean_bg.convert("RGBA")
        for entry in data["layers"][1:]:
            layer_im = _decode_uri(entry["uri"]).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
            comp = Image.alpha_composite(comp, layer_im)
        orig_img = comp.convert("RGB")

    iid = multi_scale_retinex(orig_img)
    albedo_np = np.array(iid.albedo)
    shading_np = np.array(iid.shading)
    resid_np = np.array(iid.residual)

    if data.get("depthUri"):
        depth_im = _decode_uri(data["depthUri"]).convert("L").resize((w, h), Image.Resampling.BILINEAR)
        depth_norm = np.array(depth_im, dtype=np.float32) / 255.0
    else:
        yy = np.linspace(0.05, 0.45, h, dtype=np.float32)[:, None]
        depth_norm = np.repeat(yy, w, axis=1)

    layers: List[DecomposedLayer] = []
    for idx, entry in enumerate(data["layers"][1:]):
        rgba = _decode_uri(entry["uri"]).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
        arr = np.array(rgba)
        alpha = arr[..., 3].astype(np.float32) / 255.0
        bmask = alpha > 0.2
        z_val = float(entry.get("zNorm", 0.5))
        if not data.get("depthUri"):
            depth_norm = np.where(bmask, np.maximum(depth_norm, z_val), depth_norm)

        def _masked(rgb_arr: np.ndarray) -> Image.Image:
            out = np.zeros((h, w, 4), dtype=np.uint8)
            out[..., :3] = rgb_arr
            out[..., 3] = arr[..., 3]
            return Image.fromarray(out, mode="RGBA")

        raw_id = str(entry["id"])
        lbl = raw_id.rsplit("_", 1)[0].replace("_", " ")
        layers.append(
            DecomposedLayer(
                z_index=idx,
                label=lbl,
                layer_id=raw_id,
                confidence=0.95,
                box_xyxy=(0.0, 0.0, float(w), float(h)),
                binary_mask=bmask,
                alpha_mask=alpha,
                rgba_image=rgba,
                depth_score=z_val,
                metric_depth_m=entry.get("metricDepthM"),
                albedo=_masked(albedo_np),
                shading=_masked(shading_np),
                residual=_masked(resid_np),
            )
        )

    return SceneDecomposition(
        original_image=orig_img,
        clean_background=clean_bg,
        layers=layers,
        depth_map_normalized=depth_norm,
        depth_map_visual=colorize_depth_map(depth_norm),
        prompt_used=str(data.get("prompt", "")),
        focal_length_px=float(data.get("focalLengthPx") or (0.85 * max(w, h))),
        bg_albedo=iid.albedo,
        bg_shading=iid.shading,
        bg_residual=iid.residual,
    )
