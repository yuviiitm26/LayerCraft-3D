# LayerCraft 3D — Zero-Shot Layered Image Decomposition Studio

[![CI](https://github.com/yuviiitm26/LayerCraft-3D/actions/workflows/ci.yml/badge.svg)](https://github.com/yuviiitm26/LayerCraft-3D/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuviiitm26/LayerCraft-3D/blob/main/notebooks/LayerCraft_Colab_Pro.ipynb)
[![Live 3D Demo](https://img.shields.io/badge/Live%203D%20Demo-Three.js%20Viewer-38bdf8?logo=threedotjs)](https://yuviiitm26.github.io/LayerCraft-3D/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c)

**LayerCraft 3D** decomposes any single flat 2D RGB image into **semantically labeled, metric-depth-sorted RGBA layers**, a **native-resolution inpainted background (LDI)**, **physics-based intrinsic maps** (*Albedo, Diffuse Shading, Non-Diffuse Residual*), an **editable multi-layer Photoshop `.psd`**, and **true 3D perspective camera animations** (*Orbit, Hitchcock Dolly Zoom, Parallax Pan, Rack Focus*).

*Originally sparked by an academic Computer Vision course prototype ([`DLP_CV_project`](https://github.com/yuviiitm26/DLP_CV_project)), rebuilt from the ground up into a modular, tested, multi-GPU vision studio scaling from **Free Colab T4 (15 GB)** to **Colab Pro L4 (24 GB) & A100 (40/80 GB)**.*

<p align="center">
  <img src="assets/hero_demo.gif" alt="LayerCraft 3D Perspective Orbit Demo" width="75%" />
</p>
<p align="center">
  <em>Single flat 2D image decomposed into depth-sorted RGBA layers + Big-LaMa clean background and rendered via 3D pinhole perspective warping.</em><br/>
  <a href="https://yuviiitm26.github.io/LayerCraft-3D/product.html"><strong>Live 3D Viewer (E-Commerce Product)</strong></a> &nbsp;·&nbsp;
  <a href="https://yuviiitm26.github.io/LayerCraft-3D/campus.html"><strong>Live 3D Viewer (Real Android Photo)</strong></a> &nbsp;·&nbsp;
  <a href="https://yuviiitm26.github.io/LayerCraft-3D/"><strong>Live 3D Viewer (Indoor Demo)</strong></a>
</p>

---

## Commercial E-Commerce Product Showcase

From a single flat studio product photo (`assets/industry_product.jpg`) → automated 3D decomposition, 0-GPU prompt editing (`"remove headphones, blur background 7px, warm sunset on sneaker, dolly zoom video"`), and export into every industry format:

<p align="center">
  <img src="assets/product_orbit.gif" alt="LayerCraft 3D Commercial E-Commerce Product Orbit" width="48%" />
  <img src="assets/product_prompt_edited.png" alt="LayerCraft 3D Prompt-Edited Product Ad" width="48%" />
</p>

* **Live Sculpted 3D Mesh Viewer:** [yuviiitm26.github.io/LayerCraft-3D/product.html](https://yuviiitm26.github.io/LayerCraft-3D/product.html)
* **Blender / Unity / Unreal 3D Scene:** [`assets/product_3d.glb`](assets/product_3d.glb)
* **Editable Multi-Layer Files:** [`assets/product_layers.psd`](assets/product_layers.psd) *(Photoshop / Photopea)* · [`assets/product_layers.ora`](assets/product_layers.ora) *(Krita / GIMP)*
* **Prompt-Directed 3D Ad Video:** [`assets/product_prompt_ad.mp4`](assets/product_prompt_ad.mp4)

---

## Real-World Smartphone Demo (Unedited Android Photo)

Tested directly on an everyday Android RGB photo (no LiDAR, no depth sensor):

<p align="center">
  <img src="assets/campus_orbit.gif" alt="LayerCraft 3D Real Android Campus Photo Orbit" width="75%" />
</p>

* **Interactive 3D Viewer:** [yuviiitm26.github.io/LayerCraft-3D/campus.html](https://yuviiitm26.github.io/LayerCraft-3D/campus.html)
* **Editable Multi-Layer Photoshop File:** [`assets/campus_layers.psd`](assets/campus_layers.psd) *(open directly in Photoshop or [Photopea.com](https://www.photopea.com))*
* **6-DOF Camera Renders:** [`assets/campus_dolly_zoom.mp4`](assets/campus_dolly_zoom.mp4) · [`assets/campus_rack_focus.mp4`](assets/campus_rack_focus.mp4)

---

## Architecture

```mermaid
flowchart LR
    A["Flat 2D Image"] --> B["0. Auto Scene Inventory<br/>(Florence-2 Large)"]
    B --> C["1. Open-Vocab Detection<br/>(Grounding DINO Base + NMS)"]
    C --> D["2. Metric Depth & FOV<br/>(Apple Depth Pro / DA-V2 Large)"]
    D --> E["3. Segmentation & Hierarchy<br/>(SAM 2.1 Large + Guided Alpha)"]
    E --> F["4. Native-Res LDI Inpainting<br/>(Big-LaMa / SDXL / FLUX.1-Fill)"]
    F --> G["5. Physics Intrinsics<br/>(Marigold IID Lighting)"]
    G --> H["Deliverables:<br/>.PSD + 3D Camera MP4/GIF<br/>+ Live Relight Studio"]
```

### Core Capabilities
* **Autonomous Zero-Shot Detection:** Leave the prompt blank and `microsoft/Florence-2-large` automatically inventories foreground objects while filtering out background classes (`background`, `sky`, `wall`, `floor`), followed by class-agnostic NMS and containment pruning.
* **Occlusion-Clean RGBA Layers:** `facebook/sam2.1-hiera-large` extracts crisp masks; after Z-ordering, nearer masks are subtracted from farther layers (`apply_mask_hierarchy`) and refined with an edge-preserving **Guided Filter** to prevent double-rendered halos.
* **Metric Depth & Focal Length:** `apple/DepthPro-hf` estimates true metric depth (meters) and camera focal length, enabling **pinhole-camera 3D perspective warping** instead of flat horizontal sliding.
* **Native-Resolution LDI Inpainting:** Peels layers front-to-back while strictly compositing only the dilated, feathered mask back onto the original `(W, H)` canvas—eliminating aspect-ratio distortion and repeated VAE blur. Includes a dependency-free **Big-LaMa** TorchScript runner, **SDXL Inpainting**, and **FLUX.1-Fill-dev**.
* **Physics-Based Intrinsic Decomposition:** Replaces luminance heuristics with **`prs-eth/marigold-iid-lighting-v1-1`** (Albedo, Diffuse Shading, Non-Diffuse Residual) + a true **Multi-Scale Retinex** CPU fallback, enabling real-time per-layer relighting (`<50 ms`).
* **Prompt-to-Edit & Prompt-to-Video Director (Zero/Low-VRAM):** Edit any decomposed scene via natural language (e.g., *"remove cart, blur background like a DSLR, warm sunset on person, and shoot a 4s dolly zoom video"*) using a **0 MB VRAM deterministic NLU parser** or an optional **tiny local SLM (`Qwen/Qwen2.5-0.5B-Instruct`, ~1 GB VRAM)**—no heavy 70B LLM or paid API needed.
* **Depth-Guided Negative Points:** Automatically samples negative background points inside open bounding boxes (e.g., bicycle wheels) using Apple Depth Pro's metric map before SAM 2.1 segmentation.
* **Real Production Exports:**
  * **Editable `.psd` (`psd-tools`) & OpenRaster `.ora`:** Opens directly in Adobe Photoshop, [Photopea](https://www.photopea.com), **Krita**, or **GIMP** with Z-ordered transparent layers + hidden `MULTIPLY` shading and `LINEAR_DODGE` specular layers.
  * **Blender / Unity / Unreal `.glb` (glTF 2.0):** Exports depth-displaced 3D layer meshes + matched camera FOV with zero extra dependencies.
  * **After Effects 3D Auto-Importer (`.jsx`):** Generates an ExtendScript that 1-click builds a 3D comp, Z-positioned layers, and a keyframed 3D Camera in After Effects.
  * **True 3D Depth-Displaced Three.js Viewer (`scene_3d.html`):** Single zero-GPU file hostable free on GitHub Pages—combines subdivided `128×96` **depth-displaced 3D mesh relief** with mouse/touch 3D parallax, **Exploded 3D Layers**, auto-orbit, and live layer toggles.
  * **Keyframed 6-DOF 3D Video Engine:** Smoothly animates prompt-driven edits (object fade-out removal, sunset relighting, DSLR bokeh) combined with **3D Orbit**, **Hitchcock Dolly Zoom**, **Parallax Pan**, and **Rack Focus** into `.mp4`/`.gif`.

---

## Hardware Profiles & VRAM Orchestration

LayerCraft 3D automatically inspects GPU VRAM (`--profile auto`) and tunes model selection + memory lifecycle:

| Profile | Target GPU | Detection & Seg | Depth | Inpainter | Intrinsics | Memory Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`a100_max`** | Colab Pro A100 (40–80 GB) | Grounding DINO Base + SAM 2.1 Large | Apple Depth Pro | SDXL / FLUX.1-Fill (`bf16`) | Marigold IID (ensemble=3) | CPU-RAM cache (fast GPU swap) |
| **`l4_balanced`** | Colab Pro L4 (24 GB) | Grounding DINO Base + SAM 2.1 Large | Apple Depth Pro | Big-LaMa / SDXL (`bf16`) | Marigold IID (ensemble=1) | CPU-RAM cache |
| **`t4_compat`** | Free Colab T4 (15 GB) | Grounding DINO Tiny + SAM ViT-B | Depth Anything V2 Small | Big-LaMa (`fp16`) | Marigold IID (2-step) | Strict sequential unload (~9 MB residual) |
| **`cpu_fast`** | Local CPU / CI | Grounding DINO Tiny + SAM ViT-B | Depth Anything V2 Small | OpenCV Telea | Multi-Scale Retinex | Low-RAM CPU |

---

## Quickstart

### Option 1: Google Colab Pro (Recommended — 1 Click)
Click the **Open in Colab** badge at the top to launch [`notebooks/LayerCraft_Colab_Pro.ipynb`](notebooks/LayerCraft_Colab_Pro.ipynb) on an **A100** or **L4** GPU.

### Option 2: Local Installation
```bash
git clone https://github.com/yuviiitm26/LayerCraft-3D.git
cd LayerCraft-3D

# Lightweight CPU editor, Exporters (.PSD / .GLB / 3D HTML) & MCP Server:
pip install -e ".[studio,mcp]"

# Or Full GPU Vision Decomposition Stack (SAM 2.1 + Depth Pro + Big-LaMa + Marigold IID):
pip install -e ".[all]"
```

### Ecosystem Integrations (ComfyUI + MCP Agent Server)

#### 1. ComfyUI Custom Nodes (`comfyui_nodes/`)
Clone or symlink `LayerCraft-3D` into `ComfyUI/custom_nodes/LayerCraft-3D` to unlock 4 drop-in nodes:
* `LayerCraftDecompose` · `LayerCraftPromptEdit` · `LayerCraftExportPSD` · `LayerCraftExportGLB`

#### 2. Headless MCP Server for AI Agents (`mcp_server.py`)
Let **Claude Desktop, Cursor, or Antigravity** decompose, edit, and export `.PSD` / `.GLB` / `.MP4` autonomously without needing a Photoshop license:
```json
{
  "mcpServers": {
    "layercraft-3d": {
      "command": "python",
      "args": ["/path/to/LayerCraft-3D/mcp_server.py"]
    }
  }
}
```

### Launch the 4-Tab Interactive Studio
```bash
python app.py --profile auto --share
```
1. **Tab 1 — Decompose & Inspect:** Auto-detect or custom-prompt any image, inspect RGBA layers, depth map, intrinsics, and per-stage VRAM telemetry.
2. **Tab 2 — Live Layer Editor & Relighting:** Drag, scale, hide (instant object removal), blur, or physically relight any layer in `<50 ms` without re-running models.
3. **Tab 3 — 3D Cinematic Camera:** Render Orbit, Dolly Zoom, Parallax Pan, or Rack Focus as `.mp4` or `.gif`.
4. **Tab 4 — Export `.PSD` & `.ZIP`:** Download an editable Photoshop `.psd` or full PNG + JSON bundle.

### Command-Line Usage
```bash
# Single image OR batch folder (`./products/`) with all industry exporters:
python cli.py path/to/image_or_folder \
  --profile auto \
  --inpainter lama \
  --edit-prompt "remove cart, blur background like a DSLR, warm sunset on person, dolly zoom video" \
  --export-psd --export-ora --export-glb --export-ae --export-web3d \
  --output-dir outputs/my_scene
```

---

## Scientific Benchmark: Multi-Domain Results (NVIDIA L4 24 GB)

Evaluated across four distinct visual domains (Indoor Photorealistic, Outdoor Street, Fine Fur/Portrait, and Flat Vector Graphic) using `LayerCraft-Modular` (`Grounding DINO Base` + `Apple Depth Pro` + `SAM 2.1 Large` + `Big-LaMa` + `Marigold IID Lighting`):

| Sample | Domain | Layers | Latency (s) | Peak VRAM (GB) | Residual VRAM (MB) | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Seam Delta ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `indoor_cats` | Photorealistic Indoor | 4 | 27.02 | 3.76 | 72.13 | 32.46 | 0.9722 | 0.0151 | 4.17 |
| `outdoor_truck` | Photorealistic Outdoor | 2 | 28.85 | 3.83 | 72.13 | 32.43 | 0.9872 | 0.0148 | 3.70 |
| `wildlife_tiger` | Portrait / Fine Fur | 3 | 27.27 | 3.83 | 72.13 | 30.81 | 0.9747 | 0.0203 | 5.54 |
| `graphic_diagram` | Flat Vector / Graphic | 2 | 26.09 | 3.83 | 72.13 | 32.60 | 0.9889 | 0.0063 | 0.73 |
| **Mean** | **4 Domains** | **2.75** | **27.31** | **3.81** | **72.13** | **32.08** | **0.9808** | **0.0141** | **3.54** |

> **Key takeaway:** Orchestrating 5 foundation models sequentially holds peak VRAM to **3.83 GB** (fitting even on entry-level GPUs) while maintaining **0.981 mean SSIM** and **0.014 mean LPIPS** reconstruction fidelity.

![Hardware Efficiency Breakdown](assets/benchmark_latency_vram.png)
![Multi-Domain Quality Comparison](assets/benchmark_quality_comparison.png)

To reproduce or compare against **`Qwen/Qwen-Image-Layered`** (requires A100 40–80 GB):

```bash
# On Colab Pro L4 / A100 (add --include-qwen on A100):
python -m benchmarks.evaluate --profile auto --inpainter lama --export-showcase
python -m benchmarks.plot_results --input benchmark_results/summary.json --output-dir assets
```

---

## Engineering Post-Mortem: Key v2 → v3 Fixes

Upgrading from the original notebook prototype resolved six real production bugs:
1. **Silent Static Parallax GIF:** v2 saved `2_{domain}_layer_*.png` while `create_parallax_gif()` globbed `2_layer_*.png`, silently generating empty static GIFs. Fixed by reading Z-sorted layer objects directly in memory.
2. **Inpainting Resolution Drift & VAE Blur:** v2 ran Stable Diffusion 1.5 at default 512×512 across every layer pass, shrinking/misaligning masks and degrading unmasked pixels. Fixed via native-resolution masked compositing (`composite_inpainted_region`).
3. **Python 3.13 Dependency Crash:** `simple-lama-inpainting` pinned `Pillow 9.5` and crashed during pip install. Replaced with a native 50-line TorchScript Big-LaMa runner.
4. **Full-Frame `"background."` Detections:** Prompting Grounding DINO with `"background."` caused full-image foreground boxes. Fixed via prompt sanitization + area ratio filtering (`[0.4%, 92%]`).
5. **Overlapping Layer Ghost Halos:** Added depth-ordered hierarchical mask subtraction (`apply_mask_hierarchy`) and Guided Filter alpha refinement.
6. **Chromaticity Clipping in Intrinsics:** Replaced `RGB / luma` with Marigold IID Lighting diffusion + proper log-space Multi-Scale Retinex.

---

## Repository Structure

```text
LayerCraft-3D/
├── app.py                        # 4-Tab Interactive Gradio Studio
├── cli.py                        # Command-line runner (PSD, Web3D, 3D Camera)
├── src/
│   ├── config.py                 # Auto GPU profiles (a100_max / l4_balanced / t4_compat)
│   ├── memory.py                 # VRAM profiler & CPU-RAM model lifecycle cache
│   ├── pipeline.py               # Orchestrator + EXIF/resolution hygiene + PSNR/SSIM QA
│   ├── stages/                   # Florence-2, Grounding DINO, SAM 2.1, Depth Pro, Big-LaMa/SDXL/FLUX, Marigold IID
│   └── exporters/                # .PSD, .ORA (Krita/GIMP), .GLB (Blender/Unity), .JSX (After Effects), Three.js 3D, 6-DOF Video
├── comfyui_nodes/                # Drop-in ComfyUI custom nodes (Decompose, PromptEdit, ExportPSD, ExportGLB)
├── mcp_server.py                 # Headless FastMCP agent server (7 tools) for Cursor, Claude & Antigravity
├── spaces/app_spaces.py          # Hugging Face Spaces entrypoint (preloaded 0-GPU Studio)
├── Dockerfile                    # Production container for Studio or MCP deployment
├── benchmarks/                   # Multi-domain evaluation (PSNR, SSIM, LPIPS, Seam Delta) & chart plotting
├── notebooks/                    # 1-click Colab Pro launcher notebook
├── docs/                         # Zero-GPU GitHub Pages interactive Three.js 3D demos
├── assets/                       # Demo GIFs, MP4s, editable .PSD, and benchmark charts
├── tests/                        # Automated unit test suite (run on GitHub Actions CI)
└── .github/workflows/ci.yml      # Python 3.11 & 3.12 automated CI pipeline
```

---

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Limitations & Observed Edge Cases
* **Thin-structure topology (bicycle spokes, fences, freestanding rooftop text):** Box-prompted SAM 2.1 can leave thin rooftop signs (e.g., `"KCB"` above a roofline) on the sky layer or fill open gaps inside bicycle wheel spokes with background pixels. Integrating negative point prompts or a dedicated alpha-matting head (e.g., ViTMatte) is the next planned upgrade.
* **Semi-transparent surfaces (glass, smoke, reflections):** Binary masks refined by Guided Filtering handle crisp edges and fur well, but true translucent layers benefit from dedicated matting backbones or end-to-end latent transparency models.
* **Extreme camera angles (>10° orbit):** Planar layered warping reveals disocclusion edges at large parallax angles; upgrading individual layers to depth-displaced 3D triangle meshes or 3D Gaussian Splats is the natural next step.
* **Large foreground occlusions:** Big-LaMa excels at clean texture continuation without hallucinating extra objects, whereas diffusion fill (`FLUX.1-Fill-dev` / SDXL) is preferable when large structural geometry must be synthesized behind removed subjects.

---

## License

Released under the [MIT License](LICENSE).
