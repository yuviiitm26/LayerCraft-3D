"""Stage 4: Native-resolution LDI occlusion inpainting (Big-LaMa, SDXL, FLUX.1-Fill, OpenCV)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.config import PipelineConfig
from src.memory import ModelCache
from src.types import DecomposedLayer

logger = logging.getLogger(__name__)

BIG_LAMA_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)


def _round_to_multiple(value: int, multiple: int) -> int:
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def composite_inpainted_region(
    base_image: Image.Image,
    inpainted_image: Image.Image,
    binary_mask: np.ndarray,
    dilation_px: int = 15,
    feather_px: int = 7,
) -> Image.Image:
    """Composite ONLY the dilated, feathered mask patch back onto the native-res canvas.

    Fixes two severe v2 bugs:
      1. Stable Diffusion shrinking the canvas to 512x512 and breaking layer alignment.
      2. Repeated VAE encode/decode passes progressively blurring unmasked background pixels.
    """
    orig_w, orig_h = base_image.size
    if inpainted_image.size != (orig_w, orig_h):
        inpainted_resized = inpainted_image.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    else:
        inpainted_resized = inpainted_image

    base_np = np.array(base_image.convert("RGB"), dtype=np.float32)
    inp_np = np.array(inpainted_resized.convert("RGB"), dtype=np.float32)

    mask_u8 = binary_mask.astype(np.uint8)
    if dilation_px > 0:
        d = dilation_px if dilation_px % 2 == 1 else dilation_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
        dilated = cv2.dilate(mask_u8, kernel, iterations=1)
    else:
        dilated = mask_u8

    blend = dilated.astype(np.float32)
    if feather_px > 0:
        f = feather_px if feather_px % 2 == 1 else feather_px + 1
        # Feather outward inside the dilated band while keeping core object mask 1.0
        soft = cv2.GaussianBlur(blend, (f, f), 0)
        blend = np.maximum(mask_u8.astype(np.float32), soft)
    blend = np.clip(blend, 0.0, 1.0)[..., None]

    out = base_np * (1.0 - blend) + inp_np * blend
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _dilate_mask(binary_mask: np.ndarray, dilation_px: int) -> np.ndarray:
    mask_u8 = binary_mask.astype(np.uint8)
    if dilation_px <= 0:
        return mask_u8
    d = dilation_px if dilation_px % 2 == 1 else dilation_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    return cv2.dilate(mask_u8, kernel, iterations=1)


class _BigLaMaRunner:
    """Dependency-free TorchScript Big-LaMa wrapper (avoids broken simple-lama pip deps)."""

    def __init__(self, device: str, cache_dir: Optional[Path] = None) -> None:
        import torch

        self.device = device
        weights_dir = cache_dir or (Path.home() / ".cache" / "layercraft")
        weights_dir.mkdir(parents=True, exist_ok=True)
        weights_path = weights_dir / "big-lama.pt"

        if not weights_path.exists():
            logger.info("Downloading Big-LaMa TorchScript weights to %s...", weights_path)
            torch.hub.download_url_to_file(BIG_LAMA_URL, str(weights_path), progress=True)

        self.model = torch.jit.load(str(weights_path), map_location=device)
        self.model.eval()

    def to(self, target: str) -> "_BigLaMaRunner":
        self.device = target
        self.model.to(target)
        return self

    def __call__(self, image: Image.Image, mask_u8: np.ndarray) -> Image.Image:
        import torch

        img_np = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w = img_np.shape[:2]
        pad_h = (_round_to_multiple(h, 8) - h)
        pad_w = (_round_to_multiple(w, 8) - w)

        img_pad = np.pad(img_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
        mask_bin = (mask_u8 > 0).astype(np.float32)
        mask_pad = np.pad(mask_bin, ((0, pad_h), (0, pad_w)), mode="reflect")

        img_t = torch.from_numpy(img_pad).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(mask_pad).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            pred = self.model(img_t, mask_t)

        out_np = pred[0].permute(1, 2, 0).detach().cpu().numpy()[:h, :w, :]
        out_u8 = np.clip(out_np * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out_u8, mode="RGB")


class OcclusionInpainter:
    """Front-to-back Layered Depth Image (LDI) occlusion inpainter."""

    def __init__(self, config: PipelineConfig, cache: ModelCache) -> None:
        self.config = config
        self.cache = cache
        self._active_backend: str = config.inpainter_backend

    def _load_backend(self):
        device = self.config.resolve_device()
        dtype = self.config.resolve_torch_dtype()
        backend = self.config.inpainter_backend

        if backend == "opencv":
            self._active_backend = "opencv"
            return None

        if backend == "flux":
            try:
                from diffusers import FluxFillPipeline

                token = self.config.hf_token or os.environ.get("HF_TOKEN")
                pipe = FluxFillPipeline.from_pretrained(
                    self.config.flux_fill_model_id,
                    torch_dtype=dtype,
                    token=token,
                )
                self._active_backend = "flux"
                return pipe
            except Exception as exc:
                logger.warning(
                    "FLUX.1-Fill-dev unavailable (%s). Falling back to SDXL Inpainting.",
                    exc,
                )
                backend = "sdxl"

        if backend == "sdxl":
            try:
                from diffusers import AutoPipelineForInpainting

                pipe = AutoPipelineForInpainting.from_pretrained(
                    self.config.sdxl_inpaint_model_id,
                    torch_dtype=dtype,
                    variant="fp16" if device == "cuda" else None,
                )
                self._active_backend = "sdxl"
                return pipe
            except Exception as exc:
                logger.warning("SDXL Inpainting unavailable (%s). Falling back to Big-LaMa.", exc)
                backend = "lama"

        if backend == "lama":
            try:
                runner = _BigLaMaRunner(device=device)
                self._active_backend = "lama"
                return runner
            except Exception as exc:
                logger.warning("Big-LaMa unavailable (%s). Falling back to OpenCV Telea.", exc)

        self._active_backend = "opencv"
        return None

    def _inpaint_single(
        self,
        runner,
        canvas: Image.Image,
        binary_mask: np.ndarray,
    ) -> Image.Image:
        dilated = _dilate_mask(binary_mask, self.config.inpaint_dilation_px)

        if self._active_backend == "opencv" or runner is None:
            bgr = cv2.cvtColor(np.array(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
            filled_bgr = cv2.inpaint(bgr, (dilated * 255).astype(np.uint8), 7, cv2.INPAINT_TELEA)
            raw_out = Image.fromarray(cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB), mode="RGB")
            return composite_inpainted_region(
                canvas,
                raw_out,
                binary_mask,
                dilation_px=self.config.inpaint_dilation_px,
                feather_px=self.config.inpaint_feather_px,
            )

        if self._active_backend == "lama":
            raw_out = runner(canvas, dilated)
            return composite_inpainted_region(
                canvas,
                raw_out,
                binary_mask,
                dilation_px=self.config.inpaint_dilation_px,
                feather_px=self.config.inpaint_feather_px,
            )

        # Diffusion backends (SDXL / FLUX): preserve aspect ratio with multiples of 8 (max 1024px)
        orig_w, orig_h = canvas.size
        max_side = 1024
        scale = min(1.0, max_side / float(max(orig_w, orig_h)))
        work_w = max(512, (int(orig_w * scale) // 8) * 8)
        work_h = max(512, (int(orig_h * scale) // 8) * 8)

        work_img = canvas.resize((work_w, work_h), Image.Resampling.LANCZOS)
        mask_pil = Image.fromarray((dilated * 255).astype(np.uint8), mode="L").resize(
            (work_w, work_h), Image.Resampling.NEAREST
        )

        if self._active_backend == "flux":
            raw_out = runner(
                prompt=self.config.inpaint_prompt,
                image=work_img,
                mask_image=mask_pil,
                width=work_w,
                height=work_h,
                num_inference_steps=self.config.inpaint_steps,
                guidance_scale=30.0,
            ).images[0]
        else:  # SDXL
            raw_out = runner(
                prompt=self.config.inpaint_prompt,
                negative_prompt=self.config.inpaint_negative_prompt,
                image=work_img,
                mask_image=mask_pil,
                width=work_w,
                height=work_h,
                num_inference_steps=self.config.inpaint_steps,
                guidance_scale=self.config.inpaint_guidance_scale,
                strength=0.99,
            ).images[0]

        return composite_inpainted_region(
            canvas,
            raw_out,
            binary_mask,
            dilation_px=self.config.inpaint_dilation_px,
            feather_px=self.config.inpaint_feather_px,
        )

    def inpaint_layers_ldi(
        self,
        original_image: Image.Image,
        layers_far_to_near: List[DecomposedLayer],
    ) -> Tuple[Image.Image, List[DecomposedLayer]]:
        """Peel layers front-to-back, building true LDI canvases and final clean background."""
        if not layers_far_to_near:
            return original_image.copy(), layers_far_to_near

        running_canvas = original_image.convert("RGB").copy()
        cache_key = f"inpainter:{self.config.inpainter_backend}"

        with self.cache.use(cache_key, self._load_backend) as runner:
            # Peel closest foreground objects first, revealing occluded layers behind them
            for layer in reversed(layers_far_to_near):
                running_canvas = self._inpaint_single(runner, running_canvas, layer.binary_mask)
                if self.config.save_intermediate_ldi:
                    layer.ldi_behind_canvas = running_canvas.copy()

        return running_canvas, layers_far_to_near
