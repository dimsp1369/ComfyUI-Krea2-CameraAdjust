"""Fast single-view live pre-render for Option 3 (Lazy On-Release Live Preview).

While the graph is paused on the interactive camera widget, the user orbits the clean
v1.2 single-view 3D depth mesh. When the mouse / slider is released (Auto mode) or the
"Render Preview" button is pressed, the node renders exactly ONE low-resolution
placeholder of the Pass 1 draft for the CURRENT camera (yaw / pitch / zoom) and the
current prompt box text. The frontend shows that single image as a full replacement of
the viewport, so there is never any alpha-blending / double exposure.

The placeholder is conditioned exactly like Pass 2 in the Krea 2 workflow: through
ComfyUI's TextEncodeQwenImageEditPlus (the draft goes into the Qwen3-VL vision tokens
AND is VAE-encoded into reference_latents). Sampling uses nodes.common_ksampler with
euler / simple / cfg 1.0 / denoise 1.0, matching the workflow.

Only stock ComfyUI APIs are used, so it runs on Windows + Python 3.13 + PyTorch 2.9
without extra installs. Nothing is rendered before the pause opens (0 s start-up wait).
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger("ComfyUI-CameraAdjust.prerender")

LIVE_AUTO = "Auto on Release"
LIVE_MANUAL = "Manual Button Only"
LIVE_OFF = "Off"
LIVE_PREVIEW_MODES = [LIVE_AUTO, LIVE_MANUAL, LIVE_OFF]

DEFAULT_PREVIEW_STEPS = 3
DEFAULT_PREVIEW_SIZE = 384
PREVIEW_SEED = 424242

REF3D_MAX_YAW_DEG = 85.0
REF3D_GUIDANCE_SUFFIX = (
    "Match the exact camera angle, framing, perspective, and subject placement shown in Image 2, "
    "while preserving the exact subject identity, clothing, vehicle, details, and lighting from Image 1; "
    "cleanly inpaint and seamlessly fill any black or missing background regions from Image 2."
)


def normalize_live_mode(mode: Any) -> str:
    s = str(mode or "").strip().lower()
    if s in ("off", "disabled", "none"):
        return LIVE_OFF
    if s.startswith("manual"):
        return LIVE_MANUAL
    return LIVE_AUTO


def preview_render_size(width: int, height: int, longest: int, multiple: int = 16) -> Tuple[int, int]:
    """Scale (width, height) so the longest side is ~longest, snapped to a multiple of 16."""
    width = max(1, int(width))
    height = max(1, int(height))
    longest = max(multiple, int(longest))
    scale = longest / float(max(width, height))
    w = int(round(width * scale / multiple)) * multiple
    h = int(round(height * scale / multiple)) * multiple
    return max(multiple, w), max(multiple, h)


def _resize_image(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    img = image[:1] if image.ndim == 4 else image.unsqueeze(0)
    img = img[..., :3]
    if int(img.shape[2]) == width and int(img.shape[1]) == height:
        return img.contiguous()
    x = img.movedim(-1, 1).float()
    if width < img.shape[2] or height < img.shape[1]:
        x = F.interpolate(x, size=(height, width), mode="area")
    else:
        x = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False)
    return x.movedim(1, -1).clamp(0.0, 1.0).contiguous()


def _unwrap_node_output(out: Any) -> Any:
    args = getattr(out, "args", None)
    if isinstance(args, tuple):
        return args[0] if args else None
    result = getattr(out, "result", None)
    if isinstance(result, tuple):
        return result[0] if result else None
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def encode_reference_conditioning(
    clip,
    vae,
    image: torch.Tensor,
    prompt: str,
    pinned_image: Optional[torch.Tensor] = None,
    render_ref_image: Optional[torch.Tensor] = None,
):
    """Encode prompt with the draft as reference, exactly like Pass 2's TextEncodeQwenImageEditPlus.

    Precedence for image2:
      1. pinned_image ("Pin as Base"): keeps draft as image1, pinned preview as image2.
      2. render_ref_image (3DGS viewport capture): keeps draft as image1, 3DGS render as image2.
      3. Otherwise: draft only (image1).
    Falls back to plain CLIP text encoding plus reference_latents (the ReferenceLatent
    mechanism) if TextEncodeQwenImageEditPlus is unavailable.
    """
    try:
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus  # type: ignore

        if pinned_image is not None:
            pin = pinned_image[:1] if pinned_image.ndim == 4 else pinned_image.unsqueeze(0)
            pin = pin[..., :3]
            try:
                out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae=vae, image1=image, image2=pin)
                cond = _unwrap_node_output(out)
                if cond is not None:
                    return cond, "TextEncodeQwenImageEditPlus(image1+image2)"
            except Exception as exc:
                if is_interrupt(exc):
                    raise
                logger.warning(
                    "[CameraAdjust] Dual reference (image1+image2) failed (%s); using the draft only.", exc
                )
        elif render_ref_image is not None:
            ref = render_ref_image[:1] if render_ref_image.ndim == 4 else render_ref_image.unsqueeze(0)
            ref = ref[..., :3]
            try:
                out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae=vae, image1=image, image2=ref)
                cond = _unwrap_node_output(out)
                if cond is not None:
                    return cond, "TextEncodeQwenImageEditPlus(image1+3dref)"
            except Exception as exc:
                if is_interrupt(exc):
                    raise
                logger.warning(
                    "[CameraAdjust] 3DGS dual reference (image1+3dref) failed (%s); using the draft only.", exc
                )
        out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae=vae, image1=image)
        cond = _unwrap_node_output(out)
        if cond is not None:
            return cond, "TextEncodeQwenImageEditPlus"
    except ImportError:
        logger.info("[CameraAdjust] TextEncodeQwenImageEditPlus unavailable; using ReferenceLatent fallback.")
    except Exception as exc:
        if is_interrupt(exc):
            raise
        logger.warning("[CameraAdjust] TextEncodeQwenImageEditPlus failed (%s); using ReferenceLatent fallback.", exc)

    tokens = clip.tokenize(prompt)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if vae is not None:
        samples = image[:1, :, :, :3].movedim(-1, 1).float()
        scale_by = math.sqrt((1024 * 1024) / (samples.shape[3] * samples.shape[2]))
        w = max(8, round(samples.shape[3] * scale_by / 8.0) * 8)
        h = max(8, round(samples.shape[2] * scale_by / 8.0) * 8)
        s = F.interpolate(samples, size=(h, w), mode="area")
        ref = vae.encode(s.movedim(1, -1)[:, :, :, :3])
        try:
            import node_helpers  # type: ignore

            cond = node_helpers.conditioning_set_values(cond, {"reference_latents": [ref]}, append=True)
        except ImportError:
            new_cond = []
            for t in cond:
                d = t[1].copy()
                d["reference_latents"] = list(d.get("reference_latents", [])) + [ref]
                new_cond.append([t[0], d])
            cond = new_cond
    return cond, "ReferenceLatent-fallback"


def encode_empty_negative(clip):
    tokens = clip.tokenize("")
    return clip.encode_from_tokens_scheduled(tokens)


def _empty_latent(width: int, height: int) -> Dict[str, Any]:
    device = torch.device("cpu")
    dtype = torch.float32
    try:
        import comfy.model_management as mm  # type: ignore

        device = mm.intermediate_device()
        dtype = mm.intermediate_dtype()
    except Exception:
        pass
    latent = torch.zeros([1, 16, height // 8, width // 8], device=device, dtype=dtype)
    return {"samples": latent, "downscale_ratio_spacial": 8}


def _normalize_decoded(img: torch.Tensor) -> torch.Tensor:
    """VAE.decode output -> (1, H, W, 3) float32 CPU in [0, 1]."""
    x = img.detach().float().cpu()
    if x.ndim == 5:  # (B, T, H, W, C) from a video-style VAE
        x = x[:, 0]
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x = x[:1, ..., :3]
    if x.shape[-1] == 1:
        x = x.repeat(1, 1, 1, 3)
    return x.clamp(0.0, 1.0).contiguous()


def soft_empty_cache() -> None:
    try:
        import comfy.model_management as mm  # type: ignore

        if hasattr(mm, "soft_empty_cache"):
            mm.soft_empty_cache()
            return
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_interrupt(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "InterruptProcessingException" or isinstance(
        exc, (KeyboardInterrupt, SystemExit, InterruptedError)
    )


def render_single_preview(
    model,
    clip,
    vae,
    negative,
    draft_image: torch.Tensor,
    prompt: str,
    preview_size: int = DEFAULT_PREVIEW_SIZE,
    preview_steps: int = DEFAULT_PREVIEW_STEPS,
    seed: int = PREVIEW_SEED,
    pinned_image: Optional[torch.Tensor] = None,
    render_ref_image: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Render ONE fast placeholder of the draft for the current camera / prompt.

    Must be called on the ComfyUI execution thread (the thread that is paused inside
    InteractiveCameraAdjust.execute), so it never races Pass 2 or other GPU work.

    Returns {"image": (1,H,W,3) CPU tensor, "width", "height", "elapsed", "method", "steps"}.
    Interrupts (ComfyUI Cancel) propagate; other errors propagate to the caller.
    """
    import nodes as comfy_nodes  # type: ignore  (ComfyUI root nodes.py)

    src = draft_image[:1] if draft_image.ndim == 4 else draft_image.unsqueeze(0)
    src = src[..., :3]
    src_h, src_w = int(src.shape[1]), int(src.shape[2])
    rw, rh = preview_render_size(src_w, src_h, int(preview_size))
    steps = int(max(2, min(10, int(preview_steps))))

    t0 = time.perf_counter()
    neg = negative
    if neg is None:
        neg = encode_empty_negative(clip)

    use_3d_ref = pinned_image is None and render_ref_image is not None
    effective_prompt = str(prompt or "").strip()
    if use_3d_ref:
        effective_prompt = (effective_prompt + " " + REF3D_GUIDANCE_SUFFIX).strip() if effective_prompt else REF3D_GUIDANCE_SUFFIX
    pos, method = encode_reference_conditioning(
        clip, vae, src, effective_prompt, pinned_image=pinned_image, render_ref_image=render_ref_image
    )
    used_3d_ref = use_3d_ref and ("3dref" in method)
    latent = _empty_latent(rw, rh)
    sampled = comfy_nodes.common_ksampler(
        model, int(seed), steps, 1.0, "euler", "simple", pos, neg, latent, denoise=1.0
    )[0]
    decoded = vae.decode(sampled["samples"])
    img = _normalize_decoded(decoded)
    if int(img.shape[2]) != rw or int(img.shape[1]) != rh:
        img = _resize_image(img, rw, rh)
    del sampled, decoded, pos, latent
    elapsed = time.perf_counter() - t0

    logger.info(
        "[CameraAdjust] Live preview rendered in %.2fs (%dx%d, %d steps, %s).",
        elapsed, rw, rh, steps, method,
    )
    return {
        "image": img,
        "width": rw,
        "height": rh,
        "elapsed": elapsed,
        "method": method,
        "steps": steps,
        "used_3d_ref": bool(used_3d_ref),
    }
