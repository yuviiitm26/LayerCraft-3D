# Contributing to LayerCraft 3D

Thank you for contributing to **LayerCraft 3D**!

## Development Setup

```bash
git clone https://github.com/yuviiitm26/LayerCraft-3D.git
cd LayerCraft-3D

# Lightweight local CPU / exporter / MCP dev install:
pip install -e ".[dev,mcp]"

# Or full GPU vision pipeline:
pip install -e ".[all]"
```

## Running Tests

```bash
python -m compileall -q src comfyui_nodes benchmarks tests app.py cli.py mcp_server.py
python -m unittest discover -s tests -v
```

## High-Impact Areas for Contributors
- **Thin-structure matting:** Integrating `ViTMatte` or `BiRefNet` as an optional refinement head in `src/stages/segmenter.py`.
- **Additional DCC Exporters:** After Effects `.jsx` camera auto-setup or OpenRaster `.ora` for Krita/GIMP.
- **ComfyUI Workflows:** Sharing sample `.json` workflows in `comfyui_nodes/`.

## Pull Request Checklist
1. Keep functions modular and typed.
2. Add or update unit tests in `tests/test_pipeline_components.py` (must run cleanly without requiring a GPU).
3. Ensure `python -m unittest discover -s tests -v` passes before opening a PR.
