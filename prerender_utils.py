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
DEFAULT_PREVIEW_3D_DENOISE = 0.70
MIN_PREVIEW_3D_DENOISE = 0.35
REF3D_GUIDANCE_SUFFIX = (
    "Keep the exact camera angle, framing, perspective, and subject placement from Image 1, "
    "using Image 2 to restore the exact subject identity, clothing, vehicle, fine details, and lighting; "
    "seamlessly synthesize and sharpen any soft or filled background areas in Image 1."
)


def clamp_3d_denoise(value: Any, default: float = DEFAULT_PREVIEW_3D_DENOISE) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    if not math.isfinite(v):
        v = float(default)
    return max(MIN_PREVIEW_3D_DENOISE, min(1.0, v))


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(sigma * 2.5)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(coords * coords) / max(2.0 * sigma * sigma, 1e-6))
    return k / k.sum().clamp(min=1e-6)


def _separable_blur_nchw(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Fast separable 2D Gaussian blur for (B, C, H, W) tensor using pure PyTorch conv2d."""
    if sigma <= 0.1:
        return x
    c = int(x.shape[1])
    k = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    pad = int(k.shape[0] // 2)
    h_in, w_in = int(x.shape[2]), int(x.shape[3])
    # Downsample temporarily for very large kernels so CPU/GPU hole fill stays <15 ms.
    ds = 1
    if sigma >= 14.0 and min(h_in, w_in) >= 256:
        ds = 4
    elif sigma >= 6.0 and min(h_in, w_in) >= 128:
        ds = 2
    if ds > 1:
        work = F.interpolate(x, size=(max(1, h_in // ds), max(1, w_in // ds)), mode="area")
        k = _gaussian_kernel_1d(sigma / float(ds), x.device, x.dtype)
        pad = int(k.shape[0] // 2)
    else:
        work = x
    pad_mode = "reflect" if (work.shape[2] > pad and work.shape[3] > pad) else "replicate"
    kh = k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous()
    kv = k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous()
    out = F.pad(work, (pad, pad, 0, 0), mode=pad_mode)
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, pad, pad), mode=pad_mode)
    out = F.conv2d(out, kv, groups=c)
    if ds > 1:
        out = F.interpolate(out, size=(h_in, w_in), mode="bilinear", align_corners=False)
    return out


def decode_3dgs_depth_b64(b64_str: Optional[str], target_h: int, target_w: int) -> Optional[torch.Tensor]:
    """Decode a transparent RGBA 3DGS inverse-depth PNG into a hole-filled [1, H, W, 3] float32 IMAGE.

    Convention matches DepthAnythingV2 / Krea2ControlImageEncode: near = 1.0 (white), far = 0.0 (black).
    Disoccluded alpha=0 voids are filled smoothly via fill_3dgs_holes() before [p1, p99] normalization.
    Returns None cleanly on empty or invalid input.
    """
    if not b64_str or not isinstance(b64_str, str):
        return None
    try:
        import base64
        import io
        import numpy as np
        from PIL import Image as PILImage

        encoded = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
        if not encoded.strip():
            return None
        raw = base64.b64decode(encoded)
        pil_img = PILImage.open(io.BytesIO(raw)).convert("RGBA")
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        rgba = torch.from_numpy(arr).unsqueeze(0).contiguous()  # (1, H, W, 4)
        # Hole-fill purely from adjacent valid depth pixels (no draft_image fallback)
        filled_rgb = fill_3dgs_holes(rgba, draft_image=None)  # (1, H, W, 3)
        gray = filled_rgb.mean(dim=-1, keepdim=True)  # (1, H, W, 1)
        th = max(1, int(target_h))
        tw = max(1, int(target_w))
        if int(gray.shape[1]) != th or int(gray.shape[2]) != tw:
            gray_nchw = gray.movedim(-1, 1)
            gray_nchw = F.interpolate(gray_nchw, size=(th, tw), mode="bilinear", align_corners=False)
            gray = gray_nchw.movedim(1, -1)
        flat = gray.reshape(-1).float()
        if flat.numel() > 0:
            q_lo = float(torch.quantile(flat, 0.01).item())
            q_hi = float(torch.quantile(flat, 0.99).item())
            if q_hi - q_lo > 1e-4:
                gray = ((gray - q_lo) / (q_hi - q_lo)).clamp(0.0, 1.0)
            else:
                gray = gray.clamp(0.0, 1.0)
        return gray.expand(1, th, tw, 3).contiguous().float().cpu()
    except Exception as exc:
        logger.warning("[CameraAdjust] Failed to decode 3DGS depth PNG: %s", exc)
        return None


def fill_3dgs_holes(
    img_rgba_or_rgb: torch.Tensor,
    draft_image: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill transparent / disoccluded voids in a 3DGS render using multi-scale normalized convolution.

    Accepts (1, H, W, 4), (H, W, 4), (1, H, W, 3), or (H, W, 3) float tensors in [0, 1].
    Returns a clean opaque (1, H, W, 3) float32 tensor in [0, 1] with sharp original pixels
    preserved wherever alpha is high and smooth adjacent-color fill across holes/seams.
    """
    t = img_rgba_or_rgb.detach().float()
    if t.ndim == 3:
        t = t.unsqueeze(0)
    t = t[:1]
    h, w = int(t.shape[1]), int(t.shape[2])
    has_alpha = int(t.shape[3]) >= 4

    rgb = t[..., :3].clamp(0.0, 1.0).movedim(-1, 1).contiguous()  # (1, 3, H, W)
    if has_alpha:
        alpha = t[..., 3:4].clamp(0.0, 1.0).movedim(-1, 1).contiguous()  # (1, 1, H, W)
        # If virtually every pixel is opaque, return RGB untouched.
        if float((alpha < 0.98).float().mean().item()) < 0.0005:
            return rgb.movedim(1, -1).cpu().contiguous()
    else:
        # Conservative RGB fallback: treat only pure-black voids (<0.015) as holes when noticeable.
        luma_max = rgb.max(dim=1, keepdim=True).values
        hole_mask = (luma_max < 0.015).float()
        hole_frac = float(hole_mask.mean().item())
        if hole_frac < 0.005:
            return rgb.movedim(1, -1).cpu().contiguous()
        alpha = 1.0 - hole_mask

    # Fallback base behind even the widest disoccluded voids: heavily blurred draft or mean opaque color.
    opaque_sum = alpha.sum().clamp(min=1e-6)
    mean_col = (rgb * alpha).sum(dim=(2, 3), keepdim=True) / opaque_sum
    if draft_image is not None:
        d = draft_image.detach().float()
        if d.ndim == 3:
            d = d.unsqueeze(0)
        d = d[:1, ..., :3].clamp(0.0, 1.0).to(device=rgb.device, dtype=rgb.dtype)
        d_nchw = d.movedim(-1, 1)
        if int(d_nchw.shape[2]) != h or int(d_nchw.shape[3]) != w:
            d_nchw = F.interpolate(d_nchw, size=(h, w), mode="bilinear", align_corners=False)
        base_sigma = max(12.0, min(h, w) * 0.08)
        canvas = _separable_blur_nchw(d_nchw, base_sigma)
    else:
        canvas = mean_col.expand(1, 3, h, w).clone()

    # Layer normalized convolutions from coarse -> fine so wide voids get coherent sky/wall tone
    # while narrow seams hug crisp neighboring pixels.
    scale = max(0.5, min(h, w) / 512.0)
    sigmas = (26.0 * scale, 9.0 * scale, 3.0 * scale)
    premult = rgb * alpha
    for sigma in sigmas:
        b_rgb = _separable_blur_nchw(premult, sigma)
        b_a = _separable_blur_nchw(alpha, sigma)
        norm_rgb = (b_rgb / b_a.clamp(min=1e-4)).clamp(0.0, 1.0)
        # Blend in smoothly where this scale has genuine neighbor support.
        w_scale = (b_a * 4.0).clamp(0.0, 1.0)
        canvas = canvas * (1.0 - w_scale) + norm_rgb * w_scale

    # Preserve original sharp pixels seamlessly wherever alpha is high (zero edge halos).
    sharp_w = ((alpha - 0.15) / 0.83).clamp(0.0, 1.0)
    out = canvas * (1.0 - sharp_w) + rgb * sharp_w
    return out.clamp(0.0, 1.0).movedim(1, -1).cpu().contiguous()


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

    Role assignment:
      1. pinned_image ("Pin as Base"): image1 = draft, image2 = pinned preview.
      2. render_ref_image (3DGS viewport capture): SWAPPED roles ->
         image1 = hole-filled 3DGS render (structural canvas),
         image2 = original crisp draft (identity / style / lighting reference).
      3. Otherwise: image1 = draft only.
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
                # Swapped roles: image1 = hole-filled 3DGS canvas, image2 = original crisp draft
                out = TextEncodeQwenImageEditPlus.execute(clip, prompt, vae=vae, image1=ref, image2=image)
                cond = _unwrap_node_output(out)
                if cond is not None:
                    return cond, "TextEncodeQwenImageEditPlus(3dref+draft)"
            except Exception as exc:
                if is_interrupt(exc):
                    raise
                logger.warning(
                    "[CameraAdjust] 3DGS dual reference (3dref+draft) failed (%s); using the draft only.", exc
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
    preview_3d_denoise: float = DEFAULT_PREVIEW_3D_DENOISE,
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
    filled_ref = None
    if use_3d_ref:
        filled_ref = fill_3dgs_holes(render_ref_image, draft_image=src)
    effective_prompt = str(prompt or "").strip()
    if use_3d_ref:
        low_p = effective_prompt.lower()
        already_has_refs = ("image 1" in low_p) and ("image 2" in low_p)
        if not already_has_refs:
            effective_prompt = (effective_prompt + " " + REF3D_GUIDANCE_SUFFIX).strip() if effective_prompt else REF3D_GUIDANCE_SUFFIX
    pos, method = encode_reference_conditioning(
        clip, vae, src, effective_prompt, pinned_image=pinned_image, render_ref_image=filled_ref
    )
    used_3d_ref = use_3d_ref and ("3dref" in method)

    eff_denoise = 1.0
    latent = None
    target_denoise = clamp_3d_denoise(preview_3d_denoise)
    if used_3d_ref and filled_ref is not None and vae is not None and target_denoise < 0.999:
        try:
            ref_resized = _resize_image(filled_ref, rw, rh)
            encoded = vae.encode(ref_resized[:, :, :, :3])
            latent = {"samples": encoded}
            eff_denoise = target_denoise
            method = method + f"+init({eff_denoise:.2f})"
        except Exception as exc:
            if is_interrupt(exc):
                raise
            logger.warning("[CameraAdjust] VAE init-latent encode failed (%s); using EmptyLatent + denoise=1.0.", exc)
            latent = None
            eff_denoise = 1.0

    if latent is None:
        latent = _empty_latent(rw, rh)
        eff_denoise = 1.0

    sampled = comfy_nodes.common_ksampler(
        model, int(seed), steps, 1.0, "euler", "simple", pos, neg, latent, denoise=eff_denoise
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
        "denoise": round(float(eff_denoise), 3),
    }
