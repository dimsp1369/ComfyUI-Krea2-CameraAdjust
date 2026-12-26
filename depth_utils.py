"""Depth estimation utilities for ComfyUI-CameraAdjust.

Supports:
  - Built-in Depth Anything V2 Small (depth-anything/Depth-Anything-V2-Small-hf)
    via Hugging Face transformers, cached on CPU between calls so ZERO VRAM is
    held while paused or during downstream generation.
  - External depth_map tensor normalization (B, H, W, C) -> (1, H, W, 3) [0, 1].
  - Graceful fallback to 2.5D mode if transformers, download, or GPU is unavailable.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("ComfyUI-CameraAdjust.depth")

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
# Minimum free VRAM required before attempting CUDA inference so we never
# disrupt models actively held by ComfyUI.
_MIN_CUDA_FREE_BYTES = 512 * 1024 * 1024

_model_lock = threading.Lock()
_cached_processor = None
_cached_model = None
_load_error: Optional[str] = None


def _get_pil_image():
    from PIL import Image as PILImage
    return PILImage


def _tensor_frame_to_pil(image: torch.Tensor):
    """Convert frame 0 of a ComfyUI IMAGE tensor (B, H, W, C) in [0, 1] to PIL RGB."""
    PILImage = _get_pil_image()
    if image.ndim == 4:
        frame = image[0]
    elif image.ndim == 3:
        frame = image
    else:
        raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {tuple(image.shape)}")

    arr = frame.detach().float().cpu().clamp(0.0, 1.0).numpy()
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]

    return PILImage.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")


def _normalize_to_01(depth_hw: torch.Tensor) -> torch.Tensor:
    """Normalize a 2D (H, W) float32 depth tensor to [0, 1]."""
    depth_hw = torch.nan_to_num(depth_hw.float(), nan=0.0, posinf=0.0, neginf=0.0)
    d_min = float(depth_hw.min().item())
    d_max = float(depth_hw.max().item())
    span = d_max - d_min
    if span <= 1e-8:
        return torch.zeros_like(depth_hw, dtype=torch.float32)
    return ((depth_hw - d_min) / span).clamp(0.0, 1.0)


def _to_1hw3(depth_hw: torch.Tensor) -> torch.Tensor:
    """Expand a 2D (H, W) tensor to ComfyUI IMAGE format (1, H, W, 3)."""
    return depth_hw.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, 3).contiguous().float()


def normalize_external_depth(
    depth_map: torch.Tensor,
    target_h: int,
    target_w: int,
) -> torch.Tensor:
    """Normalize an external ComfyUI depth tensor to (1, target_h, target_w, 3) in [0, 1]."""
    t = depth_map.detach().float().cpu()
    if t.ndim == 4:
        t = t[0]
    if t.ndim == 3:
        if t.shape[-1] >= 3:
            # Standard perceptual luminance
            gray = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
        else:
            gray = t[..., 0]
    elif t.ndim == 2:
        gray = t
    else:
        raise ValueError(f"Unsupported depth_map shape: {tuple(depth_map.shape)}")

    if gray.shape[0] != target_h or gray.shape[1] != target_w:
        gray = F.interpolate(
            gray.unsqueeze(0).unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

    return _to_1hw3(_normalize_to_01(gray))


def _load_model_cpu():
    """Load and cache Depth Anything V2 Small processor + model on CPU."""
    global _cached_processor, _cached_model, _load_error
    if _cached_model is not None and _cached_processor is not None:
        return _cached_processor, _cached_model

    if _load_error is not None:
        raise RuntimeError(_load_error)

    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except Exception as exc:
        _load_error = f"transformers not available for Auto Depth: {exc}"
        raise RuntimeError(_load_error) from exc

    logger.info("[CameraAdjust] Loading %s on CPU…", MODEL_ID)
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
        model.eval()
        model.to("cpu")
    except Exception as exc:
        logger.warning("[CameraAdjust] Failed to load %s: %s", MODEL_ID, exc)
        raise

    _cached_processor = processor
    _cached_model = model
    logger.info("[CameraAdjust] Loaded %s (cached on CPU).", MODEL_ID)
    return _cached_processor, _cached_model


def _pick_inference_device() -> torch.device:
    """Choose CUDA only when enough free VRAM exists; otherwise CPU."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        if free_bytes >= _MIN_CUDA_FREE_BYTES:
            return torch.device("cuda")
        logger.info(
            "[CameraAdjust] Only %.0f MiB free VRAM (< %.0f MiB); running depth on CPU to protect ComfyUI VRAM.",
            free_bytes / (1024 * 1024),
            _MIN_CUDA_FREE_BYTES / (1024 * 1024),
        )
        return torch.device("cpu")
    except Exception:
        return torch.device("cuda")


def _run_model_on_device(processor, model, pil_img, device: torch.device, target_h: int, target_w: int) -> torch.Tensor:
    inputs = processor(images=pil_img, return_tensors="pt")
    use_fp16 = device.type == "cuda"
    model_dtype = torch.float16 if use_fp16 else torch.float32

    model.to(device=device, dtype=model_dtype)
    try:
        moved_inputs = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point():
                    moved_inputs[k] = v.to(device=device, dtype=model_dtype)
                else:
                    moved_inputs[k] = v.to(device=device)
            else:
                moved_inputs[k] = v

        with torch.inference_mode():
            outputs = model(**moved_inputs)
            pred = outputs.predicted_depth

        if pred.ndim == 2:
            pred = pred.unsqueeze(0).unsqueeze(0)
        elif pred.ndim == 3:
            pred = pred.unsqueeze(1)

        pred = F.interpolate(
            pred.float(),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        return pred.detach().cpu()
    finally:
        # Always offload back to CPU immediately so zero VRAM stays occupied.
        model.to(device="cpu", dtype=torch.float32)
        if device.type == "cuda":
            torch.cuda.empty_cache()


def estimate_depth(image: torch.Tensor) -> torch.Tensor:
    """Estimate normalized depth map (1, H, W, 3) float32 in [0, 1] using Depth Anything V2 Small.

    Higher values mean closer to the camera (disparity / inverse depth), matching
    WebGL Z-displacement toward the viewer.
    """
    if image.ndim == 4:
        target_h, target_w = int(image.shape[1]), int(image.shape[2])
    elif image.ndim == 3:
        target_h, target_w = int(image.shape[0]), int(image.shape[1])
    else:
        raise ValueError(f"Expected IMAGE tensor with 3 or 4 dims, got shape {tuple(image.shape)}")

    pil_img = _tensor_frame_to_pil(image)

    with _model_lock:
        processor, model = _load_model_cpu()
        device = _pick_inference_device()

        try:
            pred_hw = _run_model_on_device(processor, model, pil_img, device, target_h, target_w)
        except RuntimeError as exc:
            if device.type == "cuda" and "out of memory" in str(exc).lower():
                logger.warning("[CameraAdjust] CUDA OOM during depth estimation; retrying on CPU.")
                torch.cuda.empty_cache()
                pred_hw = _run_model_on_device(processor, model, pil_img, torch.device("cpu"), target_h, target_w)
            else:
                raise

    return _to_1hw3(_normalize_to_01(pred_hw))


def resolve_depth_map(
    image: torch.Tensor,
    depth_mode: str,
    external_depth: Optional[torch.Tensor] = None,
) -> Tuple[Optional[torch.Tensor], str]:
    """Resolve the depth map according to node settings with graceful 2.5D fallback.

    Returns:
        (depth_tensor_1hw3_or_None, source_label)
        source_label is one of: "auto", "external", "off", "external_missing", "fallback_2.5d"
    """
    target_h = int(image.shape[1]) if image.ndim == 4 else int(image.shape[0])
    target_w = int(image.shape[2]) if image.ndim == 4 else int(image.shape[1])

    if str(depth_mode or "").strip().lower().startswith("off"):  # "Off" (legacy: "Off (2.5D Only)")
        return None, "off"

    if depth_mode == "External depth_map":
        if external_depth is None:
            logger.info("[CameraAdjust] External depth_map not connected — falling back to 2.5D.")
            return None, "external_missing"
        try:
            return normalize_external_depth(external_depth, target_h, target_w), "external"
        except Exception as exc:
            logger.warning("[CameraAdjust] Failed to normalize external depth_map: %s — falling back to 2.5D.", exc)
            return None, "fallback_2.5d"

    # Default: Auto (Depth Anything V2 Small) — also honors an explicitly connected depth_map
    if external_depth is not None:
        try:
            return normalize_external_depth(external_depth, target_h, target_w), "external"
        except Exception as exc:
            logger.warning("[CameraAdjust] External depth_map invalid (%s); falling back to Auto depth.", exc)

    try:
        return estimate_depth(image), "auto"
    except Exception as exc:
        logger.warning("[CameraAdjust] Auto depth unavailable (%s) — falling back to 2.5D.", exc)
        return None, "fallback_2.5d"


def unload_cached_model() -> None:
    """Explicitly release cached CPU depth model (optional helper for tests/cleanup)."""
    global _cached_processor, _cached_model
    with _model_lock:
        _cached_model = None
        _cached_processor = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
