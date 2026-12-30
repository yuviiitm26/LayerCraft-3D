"""GPU VRAM telemetry, sequential offloading, and optional CPU-RAM model caching."""

from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Tuple

from src.types import StageMetrics


def clear_gpu_memory() -> None:
    """Release Python references and flush PyTorch CUDA/MPS allocator caches."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except ImportError:
        pass


class VRAMProfiler:
    """Context manager recording latency, peak VRAM, and residual VRAM per stage."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.metrics: List[StageMetrics] = []

    @contextmanager
    def track(self, stage_name: str) -> Iterator[None]:
        is_cuda = self.device == "cuda"
        if is_cuda:
            import torch

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            yield
        finally:
            if is_cuda:
                import torch

                torch.cuda.synchronize()
                peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
                residual_mb = torch.cuda.memory_allocated() / (1024**2)
            else:
                peak_mb = 0.0
                residual_mb = 0.0

            elapsed = time.perf_counter() - t0
            self.metrics.append(
                StageMetrics(
                    stage_name=stage_name,
                    latency_sec=elapsed,
                    residual_vram_mb=residual_mb,
                    peak_vram_mb=peak_mb,
                )
            )


class ModelCache:
    """Smart model lifecycle manager.

    * On Colab Pro (L4/A100) with `keep_in_cpu_ram=True`, models are moved to CPU RAM
      after inference instead of deleted—avoiding slow disk reloads between Gradio clicks
      while keeping GPU VRAM clean for the next stage.
    * On T4 / low-RAM machines (`keep_in_cpu_ram=False`), models are fully deleted after
      each stage to maintain near-zero residual VRAM (~9 MB).
    """

    def __init__(self, device: str, keep_in_cpu_ram: bool = True) -> None:
        self.device = device
        self.keep_in_cpu_ram = keep_in_cpu_ram
        self._cpu_store: Dict[str, Any] = {}

    @contextmanager
    def use(self, key: str, loader: Callable[[], Any]) -> Iterator[Any]:
        """Load or wake a model onto `self.device`, then offload or free on exit."""
        if key in self._cpu_store:
            obj = self._cpu_store[key]
            self._move_to(obj, self.device)
        else:
            obj = loader()
            self._move_to(obj, self.device)

        try:
            yield obj
        finally:
            if self.keep_in_cpu_ram and self.device != "cpu":
                self._move_to(obj, "cpu")
                self._cpu_store[key] = obj
            else:
                self._cpu_store.pop(key, None)
                del obj
            clear_gpu_memory()

    def clear_all(self) -> None:
        """Evict all cached models from CPU RAM and GPU VRAM."""
        self._cpu_store.clear()
        clear_gpu_memory()

    @staticmethod
    def _move_to(obj: Any, target: str) -> None:
        """Move a PyTorch module, Diffusers pipeline, or tuple/dict of objects."""
        if obj is None:
            return
        if isinstance(obj, tuple):
            for item in obj:
                ModelCache._move_to(item, target)
            return
        if isinstance(obj, dict):
            for item in obj.values():
                ModelCache._move_to(item, target)
            return
        if hasattr(obj, "to") and callable(obj.to):
            try:
                obj.to(target)
            except Exception:
                # Processors/tokenizers don't need device placement
                pass
