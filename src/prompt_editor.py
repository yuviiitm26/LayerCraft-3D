"""Prompt-to-Edit Engine: Ultra-lightweight natural-language scene & video controller.

Two-tier architecture designed for minimal VRAM:
  1. **Rule-based NLU parser (0 MB VRAM, <1 ms on CPU):** Handles common editing & video
     prompts deterministically with zero model download.
  2. **Optional Tiny Local SLM (`Qwen/Qwen2.5-0.5B-Instruct`, ~1.0 GB VRAM):** Activated
     for complex free-form instructions, outputting strictly validated JSON edit plans.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from src.exporters.camera_3d import CameraPreset
from src.exporters.compositing import LayerEditState
from src.memory import ModelCache
from src.types import SceneDecomposition

logger = logging.getLogger(__name__)

DEFAULT_TINY_SLM_ID = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class PromptEditPlan:
    """Structured edit + video direction plan produced from a natural-language prompt."""

    prompt: str
    layer_edits: Dict[str, LayerEditState] = field(default_factory=dict)
    bg_blur: Optional[float] = None
    bg_exposure: Optional[float] = None
    camera_preset: Optional[CameraPreset] = None
    animate_edits: bool = False  # Animate layer transitions smoothly into an MP4 video
    video_duration_sec: float = 3.0
    camera_amplitude: float = 1.0
    reset_all: bool = False
    actions_summary: List[str] = field(default_factory=list)
    engine_used: str = "rule_nlu"


def _match_target_layers(clause: str, scene: SceneDecomposition) -> List[str]:
    """Match layer_ids referenced by label or z-index in a natural-language clause."""
    text = clause.lower()
    if any(tok in text for tok in ("all layers", "everything", "all objects", "everyone")):
        return [l.layer_id for l in scene.layers]

    matched: List[str] = []
    for layer in scene.layers:
        lid_clean = layer.layer_id.lower()
        lbl_clean = layer.label.lower()
        # Match exact layer_id, full label, or any meaningful word in label
        words = [w for w in re.split(r"[\s_-]+", lbl_clean) if len(w) >= 3]
        if lid_clean in text or lbl_clean in text or any(re.search(rf"\b{re.escape(w)}s?\b", text) for w in words):
            matched.append(layer.layer_id)

    # Common synonym mapping (e.g. "me"/"myself"/"man"/"guy" -> person, "bike" -> bicycle)
    if not matched:
        synonyms = {
            "person": ("me", "myself", "man", "woman", "guy", "girl", "subject", "human"),
            "bicycle": ("bike", "cycle", "cycles", "bikes"),
            "cart": ("kiosk", "stall", "booth", "stand", "box"),
            "kiosk": ("cart", "stall", "booth", "stand"),
            "cat": ("kitty", "kitten", "pet"),
        }
        for layer in scene.layers:
            lbl = layer.label.lower()
            for base, alts in synonyms.items():
                if base in lbl and any(re.search(rf"\b{a}\b", text) for a in alts):
                    matched.append(layer.layer_id)
                    break

    return list(dict.fromkeys(matched))


def _extract_number(text: str, default: float) -> float:
    m = re.search(r"(-?\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else default


def parse_prompt_rules(
    prompt: str,
    scene: SceneDecomposition,
    current_edits: Optional[Dict[str, LayerEditState]] = None,
    current_bg_blur: float = 0.0,
    current_bg_exposure: float = 1.0,
) -> PromptEditPlan:
    """Zero-VRAM (<1 ms) deterministic parser for multi-clause editing & video prompts."""
    plan = PromptEditPlan(
        prompt=prompt,
        layer_edits={
            lid: LayerEditState(**vars(st)) for lid, st in (current_edits or {}).items()
        },
        bg_blur=current_bg_blur,
        bg_exposure=current_bg_exposure,
        engine_used="rule_nlu",
    )
    for layer in scene.layers:
        plan.layer_edits.setdefault(layer.layer_id, LayerEditState())

    raw = prompt.strip()
    if not raw:
        return plan

    lower = raw.lower()
    if any(k in lower for k in ("reset all", "reset scene", "undo all", "start over", "original")):
        plan.reset_all = True
        plan.layer_edits = {l.layer_id: LayerEditState() for l in scene.layers}
        plan.bg_blur = 0.0
        plan.bg_exposure = 1.0
        plan.actions_summary.append("Reset all layers and background to original state.")
        return plan

    # Split compound prompts into clauses ("remove cart, blur background and make dolly zoom")
    clauses = [
        c.strip()
        for c in re.split(r"(?:,|;|\band\b|\bthen\b|\+)", raw, flags=re.IGNORECASE)
        if c.strip()
    ]

    for clause in clauses:
        cl = clause.lower()
        targets = _match_target_layers(cl, scene)
        mentions_bg = any(w in cl for w in ("background", "bg", "behind", "bokeh", "dslr", "portrait mode"))

        # --- Video / 3D Camera Intent ---
        if any(k in cl for k in ("dolly", "vertigo", "hitchcock", "zoom video")):
            plan.camera_preset = CameraPreset.DOLLY_ZOOM
            plan.animate_edits = True
            plan.actions_summary.append("Camera: Hitchcock Dolly Zoom 3D video")
            continue
        if any(k in cl for k in ("rack focus", "focus pull", "focus sweep")):
            plan.camera_preset = CameraPreset.RACK_FOCUS
            plan.animate_edits = True
            plan.actions_summary.append("Camera: Cinematic Rack Focus video")
            continue
        if any(k in cl for k in ("orbit", "3d video", "rotate", "spin", "cinematic 3d", "make it 3d")):
            plan.camera_preset = CameraPreset.ORBIT
            plan.animate_edits = True
            plan.actions_summary.append("Camera: 3D Perspective Orbit video")
            continue
        if any(k in cl for k in ("pan", "parallax", "slide camera")):
            plan.camera_preset = CameraPreset.PARALLAX_PAN
            plan.animate_edits = True
            plan.actions_summary.append("Camera: 2.5D Parallax Pan video")
            continue

        # Duration hint (e.g. "4 seconds" / "5s")
        dur_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:sec|secs|second|seconds|s)\b", cl)
        if dur_m:
            plan.video_duration_sec = float(min(8.0, max(1.5, float(dur_m.group(1)))))

        # --- Background Controls ---
        if mentions_bg and any(k in cl for k in ("blur", "bokeh", "dslr", "portrait", "soften", "defocus")):
            amt = _extract_number(cl, 6.0)
            plan.bg_blur = float(min(15.0, max(0.0, amt)))
            # Apply depth-proportional bokeh to distant layers behind the main foreground subject
            if len(scene.layers) > 1:
                focus_depth = max(l.depth_score for l in scene.layers)
                for l in scene.layers:
                    depth_dist = max(0.0, focus_depth - l.depth_score)
                    if depth_dist > 0.15:
                        plan.layer_edits[l.layer_id].blur_radius = round(
                            min(plan.bg_blur, plan.bg_blur * min(1.0, depth_dist * 1.4)), 1
                        )
            plan.actions_summary.append(f"Depth-aware DSLR bokeh blur -> {plan.bg_blur:.1f}px")
            if not targets:
                continue
        if mentions_bg and any(k in cl for k in ("sharp", "unblur", "clear blur")):
            plan.bg_blur = 0.0
            plan.actions_summary.append("Background blur cleared")
            if not targets:
                continue
        if mentions_bg and any(k in cl for k in ("dark", "dim", "moody", "night")):
            plan.bg_exposure = 0.65
            plan.actions_summary.append("Background exposure -> 0.65 (moody)")
            if not targets:
                continue
        if mentions_bg and any(k in cl for k in ("bright", "light up", "sunny")):
            plan.bg_exposure = 1.30
            plan.actions_summary.append("Background exposure -> 1.30 (bright)")
            if not targets:
                continue

        # Default target if user says an object edit without naming a layer: closest foreground layer
        if not targets and scene.layers:
            closest = max(scene.layers, key=lambda l: l.z_index)
            targets = [closest.layer_id]

        for lid in targets:
            st = plan.layer_edits[lid]

            # Remove / Hide / Restore
            if any(k in cl for k in ("remove", "delete", "erase", "hide", "vanish", "disappear")):
                st.visible = False
                plan.actions_summary.append(f"Removed/hid `{lid}` (revealing clean background)")
            elif any(k in cl for k in ("show", "restore", "bring back", "unhide")):
                st.visible = True
                plan.actions_summary.append(f"Restored `{lid}`")

            # Position shifts
            if "left" in cl:
                step = int(_extract_number(cl, 60))
                st.dx -= step
                plan.actions_summary.append(f"Moved `{lid}` left by {step}px")
            if "right" in cl:
                step = int(_extract_number(cl, 60))
                st.dx += step
                plan.actions_summary.append(f"Moved `{lid}` right by {step}px")
            if re.search(r"\bup\b", cl) or "higher" in cl:
                step = int(_extract_number(cl, 50))
                st.dy -= step
                plan.actions_summary.append(f"Moved `{lid}` up by {step}px")
            if re.search(r"\bdown\b", cl) or "lower" in cl:
                step = int(_extract_number(cl, 50))
                st.dy += step
                plan.actions_summary.append(f"Moved `{lid}` down by {step}px")

            # Scaling
            if any(k in cl for k in ("bigger", "larger", "enlarge", "zoom in", "scale up", "grow")):
                st.scale = round(min(2.0, st.scale * 1.2), 2)
                plan.actions_summary.append(f"Scaled `{lid}` up -> {st.scale}x")
            elif any(k in cl for k in ("smaller", "shrink", "tiny", "scale down", "reduce")):
                st.scale = round(max(0.35, st.scale * 0.8), 2)
                plan.actions_summary.append(f"Scaled `{lid}` down -> {st.scale}x")

            # Physics-based Intrinsic Relighting
            if any(k in cl for k in ("warm", "sunset", "golden", "orange light", "sunlight")):
                st.warmth = 0.75
                st.exposure = max(st.exposure, 1.12)
                plan.actions_summary.append(f"Relit `{lid}` with warm golden sunlight")
            elif any(k in cl for k in ("cool", "cold", "blue light", "moonlight", "cyber", "cinematic teal")):
                st.warmth = -0.75
                plan.actions_summary.append(f"Relit `{lid}` with cool moonlight tint")

            if any(k in cl for k in ("bright", "highlight", "pop", "glow", "illuminat")):
                st.exposure = round(min(2.0, st.exposure + 0.25), 2)
                st.specular_boost = round(min(2.5, st.specular_boost + 0.35), 2)
                plan.actions_summary.append(f"Boosted exposure & highlights on `{lid}`")
            elif any(k in cl for k in ("dark", "dim", "shadow", "silhouette")):
                st.exposure = round(max(0.35, st.exposure - 0.30), 2)
                plan.actions_summary.append(f"Dimmed lighting on `{lid}`")

            if any(k in cl for k in ("blur", "soften", "defocus")) and not mentions_bg:
                st.blur_radius = round(min(15.0, _extract_number(cl, 4.0)), 1)
                plan.actions_summary.append(f"Applied {st.blur_radius}px depth blur to `{lid}`")

    if not plan.actions_summary:
        plan.actions_summary.append(
            "No explicit edit keywords detected; try e.g. 'remove cart, blur background, warm sunset on person, dolly zoom video'."
        )
    return plan


class TinySLMPromptEditor:
    """Optional ultra-small local LLM (`Qwen/Qwen2.5-0.5B-Instruct`, ~1 GB VRAM)
    that translates free-form natural language into validated JSON `PromptEditPlan`s.

    Always falls back cleanly to `parse_prompt_rules` (0 MB VRAM) if disabled or unavailable.
    """

    def __init__(
        self,
        cache: Optional[ModelCache] = None,
        model_id: str = DEFAULT_TINY_SLM_ID,
        device: str = "cpu",
    ) -> None:
        self.cache = cache
        self.model_id = model_id
        self.device = device

    def _load_slm(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype)
        return model, tokenizer

    def plan_edits(
        self,
        prompt: str,
        scene: SceneDecomposition,
        current_edits: Optional[Dict[str, LayerEditState]] = None,
        current_bg_blur: float = 0.0,
        current_bg_exposure: float = 1.0,
        use_tiny_slm: bool = False,
    ) -> PromptEditPlan:
        """Parse a user editing prompt via 0-VRAM rules or optional 0.5B local SLM."""
        if not use_tiny_slm or self.cache is None:
            return parse_prompt_rules(
                prompt, scene, current_edits, current_bg_blur, current_bg_exposure
            )

        try:
            return self._plan_with_slm(
                prompt, scene, current_edits, current_bg_blur, current_bg_exposure
            )
        except Exception as exc:
            logger.warning("Tiny SLM parser failed (%s); falling back to 0-VRAM rule NLU.", exc)
            return parse_prompt_rules(
                prompt, scene, current_edits, current_bg_blur, current_bg_exposure
            )

    def _plan_with_slm(
        self,
        prompt: str,
        scene: SceneDecomposition,
        current_edits: Optional[Dict[str, LayerEditState]],
        current_bg_blur: float,
        current_bg_exposure: float,
    ) -> PromptEditPlan:
        import torch

        layer_desc = [
            {"layer_id": l.layer_id, "label": l.label, "z_index": l.z_index}
            for l in sorted(scene.layers, key=lambda x: x.z_index)
        ]
        system_msg = (
            "You convert image/video editing instructions into strict JSON. "
            "Output ONLY valid JSON with optional keys: "
            "'bg_blur' (0..15), 'bg_exposure' (0.3..2.0), "
            "'camera_preset' (null|'orbit'|'dolly_zoom'|'parallax_pan'|'rack_focus'), "
            "'animate_edits' (bool), 'layer_edits' (dict of layer_id -> "
            "{visible, dx, dy, scale, blur_radius, exposure, warmth, specular_boost})."
        )
        user_msg = f"Available layers: {json.dumps(layer_desc)}\nInstruction: {prompt}"

        with self.cache.use(f"tiny_slm:{self.model_id}", self._load_slm) as (model, tokenizer):
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer([text], return_tensors="pt").to(self.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=220,
                    do_sample=False,
                )
            gen_ids = out_ids[0][inputs["input_ids"].shape[1] :]
            raw_json = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Extract JSON block safely
        match = re.search(r"\{.*\}", raw_json, flags=re.DOTALL)
        if not match:
            raise ValueError(f"SLM did not emit JSON: {raw_json[:120]}")
        parsed: Dict[str, Any] = json.loads(match.group(0))

        plan = PromptEditPlan(
            prompt=prompt,
            layer_edits={
                l.layer_id: LayerEditState(**vars((current_edits or {}).get(l.layer_id, LayerEditState())))
                for l in scene.layers
            },
            bg_blur=float(parsed.get("bg_blur", current_bg_blur)),
            bg_exposure=float(parsed.get("bg_exposure", current_bg_exposure)),
            animate_edits=bool(parsed.get("animate_edits", False)),
            engine_used=f"tiny_slm:{self.model_id}",
        )

        cam = parsed.get("camera_preset")
        if cam in {p.value for p in CameraPreset}:
            plan.camera_preset = CameraPreset(cam)
            plan.animate_edits = True
            plan.actions_summary.append(f"Camera: {cam}")

        for lid, patch in (parsed.get("layer_edits") or {}).items():
            if lid not in plan.layer_edits or not isinstance(patch, dict):
                continue
            st = plan.layer_edits[lid]
            if "visible" in patch:
                st.visible = bool(patch["visible"])
            if "dx" in patch:
                st.dx = int(max(-300, min(300, int(patch["dx"]))))
            if "dy" in patch:
                st.dy = int(max(-300, min(300, int(patch["dy"]))))
            if "scale" in patch:
                st.scale = float(max(0.3, min(2.0, float(patch["scale"]))))
            if "blur_radius" in patch:
                st.blur_radius = float(max(0.0, min(15.0, float(patch["blur_radius"]))))
            if "exposure" in patch:
                st.exposure = float(max(0.3, min(2.0, float(patch["exposure"]))))
            if "warmth" in patch:
                st.warmth = float(max(-1.0, min(1.0, float(patch["warmth"]))))
            if "specular_boost" in patch:
                st.specular_boost = float(max(0.0, min(2.5, float(patch["specular_boost"]))))
            plan.actions_summary.append(f"Updated `{lid}` via Tiny SLM")

        if not plan.actions_summary:
            # Merge with deterministic fallback if SLM returned empty diff
            return parse_prompt_rules(
                prompt, scene, current_edits, current_bg_blur, current_bg_exposure
            )
        return plan
