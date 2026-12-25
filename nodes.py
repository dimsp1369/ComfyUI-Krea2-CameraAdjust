"""InteractiveCameraAdjust — universal interactive camera-angle adjustment node for ComfyUI.

Flow:
  1. When execution reaches the node (and pause_mode is "Always Pause"), it optionally
     estimates a depth map (Depth Anything V2 Small, external depth_map, or off for 2.5D).
  2. It pushes a compact preview image (and optional grayscale depth PNG) plus the optional
     scene_prompt to the frontend over WebSocket and waits on a threading.Event while
     polling ComfyUI's interrupt flag.
  3. The frontend renders a live 60 FPS WebGL 3D depth-parallax (or 2.5D fallback) viewport
     with full ±180° Yaw / Pitch / Zoom / Depth sliders, mouse orbit drag, scroll zoom,
     angle-zone badge, 3D orbit gizmo overlay, and an editable merged camera prompt box.
  4. Clicking Play captures the pure WebGL shifted frame and POSTs camera parameters (plus
     any manual prompt edit) to /camera_adjust/resume; Skip sends skipped=true (switch_index=1).
  5. execute() unblocks and outputs (image, preview_image, depth_map, camera_prompt, switch_index).
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import io
import logging
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .depth_utils import resolve_depth_map
from . import prerender_utils
from . import depth_utils
from . import vlm_utils
from . import sharp_utils

logger = logging.getLogger("ComfyUI-CameraAdjust")

# ---------------------------------------------------------------------------
# Optional ComfyUI / runtime imports
# ---------------------------------------------------------------------------
_server_available = False
PromptServer = None
web = None

try:
    from server import PromptServer as _PS
    from aiohttp import web as _web
    PromptServer = _PS
    web = _web
    _server_available = True
except ImportError:
    logger.debug("[CameraAdjust] PromptServer/aiohttp not available (headless mode).")

_pil_available = False
PILImage = None

try:
    from PIL import Image as _PILImage
    PILImage = _PILImage
    _pil_available = True
except ImportError:
    logger.warning("[CameraAdjust] Pillow not available — preview encoding disabled.")

_mm = None
try:
    import comfy.model_management as _mm
except ImportError:
    logger.debug("[CameraAdjust] comfy.model_management not available (headless mode).")

# ---------------------------------------------------------------------------
# Per-node waiting state, LRU scene cache (2 entries), pending angles & routes
# ---------------------------------------------------------------------------
_SCENE_CACHE_MAX = 2
_node_states: Dict[str, Dict[str, Any]] = {}
_scene_cache: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_pending_angles: Dict[str, Dict[str, Any]] = {}
_last_scenes: Dict[str, Dict[str, Any]] = {}
_state_lock = threading.Lock()
_routes_registered = False


def _compute_image_sha256(image: torch.Tensor) -> str:
    """Fast deterministic SHA256 digest of a ComfyUI image tensor (shape + float16 bytes)."""
    try:
        t = image.detach()
        if t.ndim == 3:
            t = t.unsqueeze(0)
        cpu_u8 = t[:1].float().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().contiguous()
        h = hashlib.sha256()
        h.update(str(tuple(int(d) for d in cpu_u8.shape)).encode("ascii"))
        h.update(cpu_u8.numpy().tobytes())
        return h.hexdigest()
    except Exception:
        return hashlib.sha256(str(tuple(int(d) for d in image.shape)).encode("ascii")).hexdigest()


def _scene_cache_get(cache_key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    with _state_lock:
        entry = _scene_cache.get(cache_key)
        if entry is None:
            return None
        _scene_cache.move_to_end(cache_key)
        return dict(entry)


def _scene_cache_update(cache_key: Optional[Tuple[Any, ...]], **fields: Any) -> None:
    if cache_key is None:
        return
    with _state_lock:
        entry = _scene_cache.get(cache_key)
        if entry is None:
            entry = {}
            _scene_cache[cache_key] = entry
        entry.update(fields)
        _scene_cache.move_to_end(cache_key)
        while len(_scene_cache) > _SCENE_CACHE_MAX:
            _scene_cache.popitem(last=False)


def clear_scene_cache() -> None:
    """Clear the in-memory LRU scene cache, pending angles, and last scene metadata."""
    with _state_lock:
        _scene_cache.clear()
        _pending_angles.clear()
        _last_scenes.clear()


def _parse_angle_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a /resume or /set_pending_angle JSON payload into one canonical dict."""
    skipped = bool(data.get("skipped", data.get("skip", False)))
    raw_yaw = data.get("horizontal", data.get("yaw", 0.0))
    raw_pitch = data.get("vertical", data.get("pitch", 0.0))
    horizontal = _clamp(raw_yaw, -180.0, 180.0)
    vertical = _clamp(raw_pitch, -60.0, 60.0)
    zoom = _clamp(data.get("zoom", 0.0), -50.0, 50.0)
    pan_x = _clamp(data.get("pan_x", 0.0), -100.0, 100.0)
    pan_y = _clamp(data.get("pan_y", 0.0), -100.0, 100.0)
    anchor_x = _clamp(data.get("anchor_x", 0.5), 0.0, 1.0)
    anchor_y = _clamp(data.get("anchor_y", 0.5), 0.0, 1.0)
    preview_b64 = data.get("preview_b64")
    if preview_b64 is not None and not isinstance(preview_b64, str):
        preview_b64 = None
    has_cam_prompt = "camera_prompt" in data and data.get("camera_prompt") is not None
    custom_prompt = data.get("custom_prompt", data.get("camera_prompt"))
    if custom_prompt is not None and not isinstance(custom_prompt, str):
        custom_prompt = None
    if "custom_prompt_edited" in data:
        custom_prompt_edited = bool(data.get("custom_prompt_edited", False))
    else:
        custom_prompt_edited = bool(has_cam_prompt and isinstance(custom_prompt, str) and custom_prompt.strip())
    draft_orientation = data.get("draft_orientation")
    if draft_orientation is not None and not isinstance(draft_orientation, str):
        draft_orientation = None
    use_3d_ref = bool(data.get("use_3d_ref", False))
    render_ref_b64 = data.get("render_ref_b64", data.get("ref_capture_b64"))
    if render_ref_b64 is not None and not isinstance(render_ref_b64, str):
        render_ref_b64 = None
    depth_capture_b64 = data.get("depth_capture_b64")
    if depth_capture_b64 is not None and not isinstance(depth_capture_b64, str):
        depth_capture_b64 = None
    raw_denoise = data.get("preview_3d_denoise", data.get("denoise", prerender_utils.DEFAULT_PREVIEW_3D_DENOISE))
    preview_3d_denoise = prerender_utils.clamp_3d_denoise(raw_denoise)
    return {
        "skipped": skipped,
        "horizontal": horizontal,
        "vertical": vertical,
        "zoom": zoom,
        "pan_x": pan_x,
        "pan_y": pan_y,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "preview_b64": preview_b64,
        "custom_prompt_edited": custom_prompt_edited,
        "custom_prompt": custom_prompt,
        "draft_orientation": draft_orientation,
        "use_3d_ref": use_3d_ref,
        "render_ref_b64": render_ref_b64,
        "depth_capture_b64": depth_capture_b64,
        "preview_3d_denoise": preview_3d_denoise,
    }

# Thresholds matching build_camera_prompt photographic bins
YAW_CHANGE_THRESHOLD_DEG = 10.0
PITCH_CHANGE_THRESHOLD_DEG = 8.0
ZOOM_CHANGE_THRESHOLD_PCT = 8.0
PAN_CHANGE_THRESHOLD_PCT = 2.0
PAN_PROMPT_THRESHOLD_PCT = 12.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _raise_if_interrupted() -> None:
    """Honour ComfyUI's Cancel/Stop button across ComfyUI versions."""
    if _mm is None:
        return
    if hasattr(_mm, "throw_exception_if_processing_interrupted"):
        _mm.throw_exception_if_processing_interrupted()
    elif hasattr(_mm, "processing_interrupted") and _mm.processing_interrupted():
        raise InterruptedError("CameraAdjust cancelled by user interrupt.")


def _send_ws_event(event_name: str, payload: Dict[str, Any]) -> None:
    if not _server_available or PromptServer is None or PromptServer.instance is None:
        return
    try:
        PromptServer.instance.send_sync(event_name, payload)
    except Exception as exc:
        logger.warning("[CameraAdjust] send_sync(%s) failed: %s", event_name, exc)


def _register_routes() -> bool:
    """Register HTTP routes once when PromptServer.instance is ready."""
    global _routes_registered
    if _routes_registered:
        return True
    if not _server_available or PromptServer is None or PromptServer.instance is None:
        return False

    routes = PromptServer.instance.routes

    @routes.post("/camera_adjust/resume")
    async def _resume(request):
        try:
            data = await request.json()
            node_id = str(data.get("node_id", ""))
            if not node_id:
                return web.json_response(
                    {"status": "error", "message": "Missing node_id"},
                    status=400,
                )

            parsed = _parse_angle_payload(data)
            skipped = parsed["skipped"]
            horizontal = parsed["horizontal"]
            vertical = parsed["vertical"]
            zoom = parsed["zoom"]
            pan_x = parsed["pan_x"]
            pan_y = parsed["pan_y"]
            custom_prompt_edited = parsed["custom_prompt_edited"]

            with _state_lock:
                state = _node_states.get(node_id)
                if state is None:
                    return web.json_response(
                        {"status": "error", "message": f"No waiting node id={node_id}"},
                        status=404,
                    )
                state["result"] = parsed
                state["resumed"] = True
                state["pending_preview"] = None
                state["event"].set()
                wake = state.get("wake_event")
                if wake is not None:
                    wake.set()

            logger.info(
                "[CameraAdjust] Resumed node %s (skipped=%s, yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, pan=(%.0f%%,%.0f%%), custom_edit=%s)",
                node_id, skipped, horizontal, vertical, zoom, pan_x, pan_y, custom_prompt_edited,
            )
            return web.json_response({"status": "ok"})
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/resume error: %s", exc)
            return web.json_response({"status": "error", "message": str(exc)}, status=500)

    @routes.post("/camera_adjust/set_pending_angle")
    async def _set_pending_angle(request):
        try:
            data = await request.json()
            node_id = str(data.get("node_id", ""))
            if not node_id:
                return web.json_response(
                    {"status": "error", "message": "Missing node_id"},
                    status=400,
                )
            parsed = _parse_angle_payload(data)
            with _state_lock:
                _pending_angles[node_id] = parsed
                has_last = node_id in _last_scenes
            logger.info(
                "[CameraAdjust] Stored one-shot pending angle for node %s (yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, pan=(%.0f%%,%.0f%%), skip=%s, cached=%s)",
                node_id, parsed["horizontal"], parsed["vertical"], parsed["zoom"],
                parsed["pan_x"], parsed["pan_y"], parsed["skipped"], has_last,
            )
            return web.json_response({"status": "ok", "node_id": node_id, "cached": has_last})
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/set_pending_angle error: %s", exc)
            return web.json_response({"status": "error", "message": str(exc)}, status=500)

    @routes.get("/camera_adjust/state")
    async def _state(request):
        node_id = request.query.get("node_id")
        with _state_lock:
            if not node_id:
                return web.json_response({
                    "waiting_nodes": list(_node_states.keys()),
                    "cached_nodes": list(_last_scenes.keys()),
                })
            nid = str(node_id)
            state = _node_states.get(nid)
            if state is None:
                last = _last_scenes.get(nid)
                return web.json_response({
                    "waiting": False,
                    "node_id": nid,
                    "has_cached_scene": last is not None,
                    "last_scene": dict(last) if last is not None else None,
                    "has_pending_angle": nid in _pending_angles,
                })
            payload = dict(state["payload"])
            payload["waiting"] = True
            return web.json_response(payload)


    @routes.post("/camera_adjust/render_preview")
    async def _render_preview(request):
        """Queue ONE lazy live-preview render for a paused node (latest request wins).

        The actual GPU work happens on the paused execution thread, never here.
        """
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"status": "error", "message": "Invalid JSON"}, status=400)
        try:
            node_id = str(data.get("node_id", ""))
            if not node_id:
                return web.json_response({"status": "error", "message": "Missing node_id"}, status=400)
            req = {
                "request_id": str(data.get("request_id", "") or ""),
                "yaw": _clamp(_to_float(data.get("yaw", data.get("horizontal", 0.0))), -180.0, 180.0),
                "pitch": _clamp(_to_float(data.get("pitch", data.get("vertical", 0.0))), -60.0, 60.0),
                "zoom": _clamp(_to_float(data.get("zoom", 0.0)), -50.0, 50.0),
                "pan_x": _clamp(_to_float(data.get("pan_x", 0.0)), -100.0, 100.0),
                "pan_y": _clamp(_to_float(data.get("pan_y", 0.0)), -100.0, 100.0),
                "prompt": data.get("prompt") if isinstance(data.get("prompt"), str) else "",
                "custom_edited": bool(data.get("custom_edited", False)),
                "draft_orientation": data.get("draft_orientation") if isinstance(data.get("draft_orientation"), str) else None,
                "render_ref_b64": data.get("render_ref_b64") if isinstance(data.get("render_ref_b64"), str) else "",
                "preview_3d_denoise": prerender_utils.clamp_3d_denoise(data.get("preview_3d_denoise", prerender_utils.DEFAULT_PREVIEW_3D_DENOISE)),
            }
            with _state_lock:
                state = _node_states.get(node_id)
                if state is None:
                    return web.json_response(
                        {"status": "error", "message": f"No waiting node id={node_id}"}, status=404
                    )
                if state.get("resumed"):
                    return web.json_response({"status": "resumed", "node_id": node_id})
                if not state.get("can_live_preview"):
                    return web.json_response({
                        "status": "disabled",
                        "node_id": node_id,
                        "request_id": req["request_id"],
                        "reason": state.get("live_preview_reason", "unavailable"),
                    })

                prompt = _effective_preview_prompt(state, req)
                ref_tag = _render_ref_tag(state, req)
                key = _preview_cache_key(req["yaw"], req["pitch"], req["zoom"], prompt, state, ref_tag=ref_tag, pan_x=req["pan_x"], pan_y=req["pan_y"])

                cached = state["preview_cache"].get(key)
                if cached is not None:
                    payload = _public_preview(cached)
                    payload.update({"request_id": req["request_id"], "cached": True, "elapsed": 0.0})
                    state["latest_preview"] = payload
                    if cached.get("_tensor") is not None:
                        state["latest_preview_tensor"] = cached.get("_tensor")
                        state["latest_preview_meta"] = {"yaw": req["yaw"], "pitch": req["pitch"], "zoom": req["zoom"]}
                    state["pending_preview"] = None
                    return web.json_response(dict(payload, status="cached"))

                if _is_neutral_preview_request(req):
                    payload = _original_preview_payload(state, req)
                    state["latest_preview"] = payload
                    state["pending_preview"] = None
                    return web.json_response(dict(payload, status="original"))

                # Latest-wins slot: a newer request replaces an older queued one.
                state["pending_preview"] = req
                state["wake_event"].set()
            return web.json_response({"status": "queued", "node_id": node_id, "request_id": req["request_id"]})
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/render_preview error: %s", exc)
            return web.json_response({"status": "error", "message": str(exc)}, status=500)

    @routes.post("/camera_adjust/pin_preview")
    async def _pin_preview(request):
        """Pin (or unpin) the latest live preview as the base geometry reference (image2)."""
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"status": "error", "message": "Invalid JSON"}, status=400)
        try:
            node_id = str(data.get("node_id", ""))
            if not node_id:
                return web.json_response({"status": "error", "message": "Missing node_id"}, status=400)
            pin = bool(data.get("pin", True))
            with _state_lock:
                state = _node_states.get(node_id)
                if state is None:
                    return web.json_response(
                        {"status": "error", "message": f"No waiting node id={node_id}"}, status=404
                    )
                if state.get("resumed"):
                    return web.json_response({"status": "resumed", "node_id": node_id})
                if not pin:
                    state["pinned_image"] = None
                    state["pinned_meta"] = None
                    state["pin_generation"] = int(state.get("pin_generation", 0)) + 1
                    return web.json_response({"status": "ok", "pinned": False, "node_id": node_id})
                tensor = state.get("latest_preview_tensor")
                if tensor is None:
                    return web.json_response(
                        {"status": "no_preview", "pinned": False, "node_id": node_id,
                         "message": "No live preview to pin yet"},
                    )
                meta = dict(state.get("latest_preview_meta") or {})
                state["pinned_image"] = tensor
                state["pinned_meta"] = meta
                state["pin_generation"] = int(state.get("pin_generation", 0)) + 1
                return web.json_response({"status": "ok", "pinned": True, "node_id": node_id, "meta": meta})
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/pin_preview error: %s", exc)
            return web.json_response({"status": "error", "message": str(exc)}, status=500)

    @routes.get("/camera_adjust/preview")
    async def _preview(request):
        """Polling fallback: latest live-preview payload for a paused node."""
        node_id = str(request.query.get("node_id", ""))
        with _state_lock:
            state = _node_states.get(node_id)
            if state is None:
                return web.json_response({"waiting": False, "node_id": node_id, "preview": None})
            latest = state.get("latest_preview")
            pending = state.get("pending_preview")
            return web.json_response({
                "waiting": True,
                "node_id": node_id,
                "can_live_preview": bool(state.get("can_live_preview")),
                "pending_request_id": pending.get("request_id") if pending else None,
                "rendering_request_id": state.get("rendering_request_id"),
                "preview": dict(latest) if latest else None,
            })

    @routes.get("/camera_adjust/splat/{node_id}")
    async def _get_splat(request):
        """Serve the binary 32-byte .splat buffer for a paused node."""
        node_id = str(request.match_info.get("node_id", ""))
        with _state_lock:
            state = _node_states.get(node_id)
            data = state.get("splat_bytes") if state is not None else None
            count = int(state["payload"].get("splat_count", 0)) if state is not None else 0
        if not data:
            return web.Response(status=404, text="Splat not ready")
        return web.Response(
            body=data,
            content_type="application/octet-stream",
            headers={
                "Cache-Control": "no-store",
                "X-Splat-Count": str(count),
            },
        )

    _routes_registered = True
    logger.info(
        "[CameraAdjust] Registered /camera_adjust/resume, /camera_adjust/state, "
        "/camera_adjust/render_preview, /camera_adjust/pin_preview, /camera_adjust/preview and /camera_adjust/splat/{node_id} routes."
    )
    return True


_register_routes()


# ---------------------------------------------------------------------------
# Image / base64 conversion helpers
# ---------------------------------------------------------------------------
def _tensor_to_b64(image: torch.Tensor, max_px: int = 800, quality: int = 88) -> str:
    """Convert frame 0 of an IMAGE tensor (B, H, W, C) to a JPEG data URI."""
    if not _pil_available:
        return ""
    frame = image[0] if image.ndim == 4 else image
    arr = frame.detach().float().cpu().clamp(0.0, 1.0).numpy()
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]

    pil_img = PILImage.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
    w, h = pil_img.size
    if max(w, h) > max_px:
        scale = max_px / float(max(w, h))
        pil_img = pil_img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            PILImage.Resampling.LANCZOS,
        )

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _depth_to_b64(depth_tensor: Optional[torch.Tensor], max_px: int = 512) -> str:
    """Convert normalized depth tensor (1, H, W, 3) to a lossless grayscale PNG data URI."""
    if not _pil_available or depth_tensor is None:
        return ""
    frame = depth_tensor[0] if depth_tensor.ndim == 4 else depth_tensor
    gray = frame[..., 0] if frame.ndim == 3 else frame
    arr = (gray.detach().float().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    pil_img = PILImage.fromarray(arr, mode="L")

    w, h = pil_img.size
    if max(w, h) > max_px:
        scale = max_px / float(max(w, h))
        pil_img = pil_img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            PILImage.Resampling.BILINEAR,
        )

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _b64_to_rgba_tensor(data_url: str, target_h: int, target_w: int) -> Optional[torch.Tensor]:
    """Decode a PNG/JPEG data URI to a (1, target_h, target_w, 4) float32 RGBA tensor preserving alpha."""
    if not _pil_available or not data_url:
        return None
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(encoded)
        pil_img = PILImage.open(io.BytesIO(raw)).convert("RGBA")
        if pil_img.size != (target_w, target_h):
            pil_img = pil_img.resize((target_w, target_h), PILImage.Resampling.LANCZOS)
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).contiguous()
    except Exception as exc:
        logger.warning("[CameraAdjust] Failed to decode RGBA preview: %s", exc)
        return None


def _b64_to_tensor(data_url: str, target_h: int, target_w: int) -> Optional[torch.Tensor]:
    """Decode a data URI (PNG/JPEG) to a ComfyUI IMAGE tensor (1, target_h, target_w, 3)."""
    if not _pil_available or not data_url:
        return None
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(encoded)
        pil_img = PILImage.open(io.BytesIO(raw))

        # Composite transparent images cleanly onto neutral dark canvas backdrop
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg = PILImage.new("RGBA", rgba.size, (18, 20, 26, 255))
            pil_img = PILImage.alpha_composite(bg, rgba).convert("RGB")
        else:
            pil_img = pil_img.convert("RGB")

        if pil_img.size != (target_w, target_h):
            pil_img = pil_img.resize((target_w, target_h), PILImage.Resampling.LANCZOS)

        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0).contiguous()
    except Exception as exc:
        logger.warning("[CameraAdjust] Failed to decode preview_b64: %s", exc)
        return None


# ---------------------------------------------------------------------------
# scene_prompt camera-conflict cleanup
# ---------------------------------------------------------------------------
import re

# Framing / camera-angle phrases inside the original scene prompt that contradict a
# newly requested camera move (e.g. "slightly low angle" vs "steep overhead").
# Longest / most specific phrases first so partial phrases are not left behind.
_CAMERA_CONFLICT_PATTERNS = [
    r"(?:slightly|somewhat|a\s+bit|very|extremely|dramatic(?:ally)?|strongly)?\s*(?:low|high)[\s-]+angle(?:\s+(?:shot|view|perspective))?(?:\s+(?:looking|shot)\s+(?:up|down)(?:\s+(?:at|on|toward|towards)\s+(?:the\s+)?\w+)?)?",
    r"(?:bird|bird's|bird\u2019s|birds)[\s-]*eye(?:'s|\u2019s)?[\s-]+(?:view|shot|perspective|angle)(?:\s+(?:looking\s+down|from\s+above))?",
    r"(?:worm|worm's|worm\u2019s|worms)[\s-]*eye(?:'s|\u2019s)?[\s-]+(?:view|shot|perspective|angle)(?:\s+(?:looking\s+up|from\s+below))?",
    r"(?:top[\s-]down|overhead|aerial)\s+(?:view|shot|perspective|angle)",
    r"(?:eye[\s-]level)(?:\s+(?:view|shot|perspective|angle))?",
    r"dutch[\s-]+(?:angle|tilt)",
    r"(?:shot|view|seen|photographed|filmed|captured)\s+from\s+(?:below|above|underneath|beneath)",
    r"from\s+(?:below|above|underneath|beneath)(?=\s*[,.;:]|\s*$)",
    r"(?:extreme\s+|medium\s+)?close[\s-]?up(?:\s+(?:shot|view))?",
    r"(?:extreme\s+|medium[\s-])?wide[\s-]+(?:shot|angle\s+shot|establishing\s+shot)",
    r"(?:medium|long|establishing|full)\s+shot",
    r"(?:macro|fisheye)\s+(?:shot|view|lens\s+shot)",
]
_CAMERA_CONFLICT_RE = re.compile(
    r"(?<![\w-])(?:(?:a|an|the)\s+)?(?:" + "|".join("(?:" + p + ")" for p in _CAMERA_CONFLICT_PATTERNS) + r")(?![\w-])",
    re.IGNORECASE,
)

LONG_SCENE_PROMPT_WORDS = 80


def strip_camera_conflicts(scene_prompt: str) -> str:
    """Remove framing / camera-angle phrases from a scene prompt.

    Keeps subject, clothing, environment, lighting and style text intact. Cleans up
    leftover commas, doubled spaces and empty punctuation left by the removal.
    """
    text = scene_prompt if isinstance(scene_prompt, str) else ""
    if not text.strip():
        return ""
    out_lines = []
    for line in text.split("\n"):
        cleaned = _CAMERA_CONFLICT_RE.sub("", line)
        if cleaned == line:
            out_lines.append(line)
            continue
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r",(?:\s*,)+", ",", cleaned)
        cleaned = re.sub(r"\s+,", ",", cleaned)
        cleaned = re.sub(r",\s*([.;:!?])", r"\1", cleaned)
        cleaned = re.sub(r"([.;:!?])\s*,", r"\1", cleaned)
        cleaned = re.sub(r"^\s*[,;:]\s*", "", cleaned)
        cleaned = re.sub(r"\s*[,;]\s*$", "", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
        # Drop a line that became empty, but keep section headers like "Shot description:".
        if cleaned or not line.strip():
            out_lines.append(cleaned)
    result = "\n".join(out_lines)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


# ---------------------------------------------------------------------------
# Universal natural photographic camera prompt builder (zero raw degrees)
# ---------------------------------------------------------------------------
def _normalize_prompt_style(prompt_style: str) -> str:
    s = (prompt_style or "").strip().lower()
    if s in ("short", "camera", "camera only", "camera only (short)", "short camera only"):
        return "short"
    return "edit"


def _join_clauses(clauses) -> str:
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return f"{', '.join(clauses[:-1])}, and {clauses[-1]}"



# ---------------------------------------------------------------------------
# Scene-aware camera prompt (VLM scene card) -- mirrored exactly in camera_adjust.js
# ---------------------------------------------------------------------------
SCENE_AWARE_MIN_YAW_DEG = 10.0
TOP_DETAILS_MIN_PITCH_DEG = 25.0
LARGE_ORBIT_YAW_DEG = 90.0
REVERSE_ANGLE_YAW_DEG = 115.0

_ROTATION_DROP_CLAUSE_RE = re.compile(
    r"(?:"
    r"\b(?:eyes?|eyebrows?|eyelashes?|smirk(?:ing)?|smil(?:e|ing)|grin(?:ning)?|"
    r"expression|cheekbones?|cheeks?|lips?|mouth|nose|jaw(?:line)?|chin|forehead|"
    r"facial|face|gazing|staring|glancing|looking\s+(?:at|out|over|into|toward|ahead)|"
    r"foreground|background|midground|16:9|9:16|4:3|front\s+view|straight-on|"
    r"facing\s+(?:the\s+)?(?:camera|forward)|wide\s+cinematic|shot\s+description)\b"
    r")",
    re.IGNORECASE,
)
_SECTION_HEADER_ONLY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 &/-]{0,30}:\s*$")
_FACE_TOKEN_RE = re.compile(
    r"\b(?:eyes?|eyebrows?|eyelashes?|smirk(?:ing)?|smil(?:e|ing)|grin(?:ning)?|"
    r"cheekbones?|facial|implants?|expression|gazing|staring)\b",
    re.IGNORECASE,
)


def _strip_face_clauses(text: str) -> str:
    """Remove any stray face/expression tokens from rear/opposite-side feature snippets."""
    s = (text or "").strip()
    if not s:
        return ""
    parts = [p.strip() for p in re.split(r"[,;]+", s) if p.strip()]
    kept = [p for p in parts if not _FACE_TOKEN_RE.search(p)]
    return ", ".join(kept).strip()


def sanitize_scene_prompt_for_rotation(
    scene_prompt: str,
    yaw: float,
    scene_card: Optional[Dict[str, Any]] = None,
    style_summary: str = "",
) -> str:
    """Return viewpoint-safe scene details for the given yaw angle.

    For |yaw| < 90° preserves existing strip_camera_conflicts() behavior verbatim.
    For |yaw| >= 90° prefers VLM style_summary (filtered if needed) or drops clauses
    referencing facial features/expressions, framing, or fixed foreground/background locks.
    """
    yaw_abs = abs(float(yaw))
    base = strip_camera_conflicts(scene_prompt) if scene_prompt else ""
    if yaw_abs < LARGE_ORBIT_YAW_DEG:
        return base

    eff_style = (style_summary or "").strip() or _card_text(scene_card, "style_summary", "")
    source = eff_style if eff_style else base
    if not source:
        return ""

    out_lines = []
    for raw_line in source.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Separate glued section labels like "scale.Girl description:" before filtering
        line = re.sub(r"([.!?])([A-Z][a-z]+(?:\s+[a-zA-Z]+){0,2}:)", r"\1 \2", line)
        # Strip leading text-only section label like "Girl description:" (no digits so 16:9 stays intact for dropping)
        header_match = re.match(r"^([A-Za-z][A-Za-z &/-]{0,28}:)\s*(.*)$", line)
        if header_match:
            line = header_match.group(2).strip()
            if not line:
                continue
        # Split into sentences and comma/semicolon clauses, keeping only rotation-safe pieces
        kept_clauses = []
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = re.sub(r"^[A-Za-z][A-Za-z &/-]{0,28}:\s*", "", sent).strip()
            s = sent.strip().rstrip(".")
            if not s:
                continue
            for clause in re.split(r"[,;]+", s):
                c = re.sub(r"\s+", " ", clause).strip()
                if not c or _SECTION_HEADER_ONLY_RE.match(c):
                    continue
                if _ROTATION_DROP_CLAUSE_RE.search(c):
                    continue
                kept_clauses.append(c)
        if kept_clauses:
            out_lines.append(", ".join(kept_clauses))
    cleaned = ". ".join(out_lines)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:")
    return cleaned


def wrap180(x: float) -> float:
    """Wrap degrees into [-180, 180)."""
    y = (float(x) + 180.0) % 360.0
    if y < 0:
        y += 360.0
    return y - 180.0


def _scene_card_orientation(scene_card: Optional[Dict[str, Any]], draft_orientation: Optional[str]) -> Optional[str]:
    """Effective draft orientation: explicit override wins; 'relative' disables the scene card."""
    override = vlm_utils.normalize_orientation(draft_orientation) if draft_orientation is not None else None
    if override == vlm_utils.RELATIVE_ORIENTATION:
        return None
    if override is not None:
        return override
    if isinstance(scene_card, dict):
        o = vlm_utils.normalize_orientation(scene_card.get("draft_orientation"))
        if o is not None and o != vlm_utils.RELATIVE_ORIENTATION:
            return o
    return None


def _card_text(scene_card: Optional[Dict[str, Any]], key: str, fallback: str) -> str:
    if isinstance(scene_card, dict):
        v = scene_card.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return fallback


def scene_view_phrase(target_az: float, scene_card: Optional[Dict[str, Any]]) -> Tuple[str, bool]:
    """Describe the resulting view of the subject for a target azimuth. Returns (phrase, is_rear)."""
    subject = _card_text(scene_card, "subject", "subject")
    front = _card_text(scene_card, "front_details", "its front")
    rear = _strip_face_clauses(_card_text(scene_card, "rear_details", "its back side")) or "its back side"
    side = _card_text(scene_card, "side_details", "its side profile")
    secondary = _card_text(scene_card, "secondary_objects", "")
    opposite = _strip_face_clauses(_card_text(scene_card, "opposite_side", ""))
    a = abs(target_az)
    if a < 22.5:
        return f"straight-on front view of the {subject}, showing {front}", False
    if a < 67.5:
        where = "right" if target_az > 0 else "left"
        return f"front three-quarter view from the {where} of the {subject}, showing {front} and {side}", False
    if a < 112.5:
        where = "right" if target_az > 0 else "left"
        if secondary:
            return f"full side profile view from the {where} of both the {subject} and {secondary}, showing {side}", False
        return f"full side profile view from the {where} of the {subject}, showing {side}", False
    # Rear views: zero pink-elephant negation of front_details (never leak eyes/smirk/face details).
    if opposite:
        opp_clause = f", exposing {opposite}"
    elif secondary:
        opp_clause = f", viewing the far opposite side of the {secondary}"
    else:
        opp_clause = ""
    if a < 157.5:
        where = "right" if target_az > 0 else "left"
        return (
            f"rear three-quarter view from behind and to the {where} of the {subject}, "
            f"seen strictly from behind with the face and front completely out of view, "
            f"showing {rear}{opp_clause}"
        ), True
    return (
        f"direct rear view from straight behind the {subject}, "
        f"seen strictly from behind with the face and front completely out of view, "
        f"showing {rear}{opp_clause}"
    ), True


REF3D_FAITHFUL_BASE_PROMPT = (
    "Faithfully re-render and refine the exact 3D camera viewpoint, perspective, framing, "
    "and placement of all subjects and objects shown in Image 1. Transfer the sharp details, "
    "character identity, clothing, vehicle or object design, textures, lighting, colors, and "
    "visual style from Image 2, and naturally reconstruct any soft or blurred background regions "
    "to match Image 2 without altering the camera angle or rotating subjects away from Image 1."
)


def build_3dref_prompt(
    scene_prompt: str = "",
    scene_card: Optional[Dict[str, Any]] = None,
    prompt_style: str = "Universal Edit (Preserve Scene)",
) -> str:
    """Build a 3DGS-faithful prompt locked to Image 1 (3DGS render) with details from Image 2 (draft).

    Avoids VLM orientation-bucket angle guesses that could fight the exact 3DGS camera viewpoint,
    while preserving the user's full scene_prompt (with only conflicting camera-angle phrases stripped).
    """
    style = _normalize_prompt_style(prompt_style)
    if style == "short":
        return REF3D_FAITHFUL_BASE_PROMPT
    sp_original = (scene_prompt or "").strip()
    cleaned = strip_camera_conflicts(sp_original) if sp_original else ""
    if cleaned:
        return f"{REF3D_FAITHFUL_BASE_PROMPT}\n\n{cleaned}"
    style_summary = _card_text(scene_card, "style_summary", "")
    if style_summary:
        tail = style_summary.rstrip()
        if tail and tail[-1] not in ".!?":
            tail += "."
        return f"{REF3D_FAITHFUL_BASE_PROMPT}\n\nStyle & environment details: {tail}"
    return REF3D_FAITHFUL_BASE_PROMPT


def build_camera_prompt(
    horizontal: float,
    vertical: float,
    zoom: float = 0.0,
    anchor_x: float = 0.5,
    anchor_y: float = 0.5,
    prompt_style: str = "Universal Edit (Preserve Scene)",
    scene_prompt: str = "",
    scene_card: Optional[Dict[str, Any]] = None,
    draft_orientation: Optional[str] = None,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> str:
    """Build a universal, relative camera-movement prompt (action first, zero raw degrees).

    Never assumes 0° is the front of the subject; all horizontal phrasing is relative to
    the reference image's current viewpoint.

    Args:
        horizontal: Yaw orbit in degrees (-180..+180).
        vertical: Pitch elevation in degrees (-60 low angle .. +60 high angle).
        zoom: Zoom adjustment in percent (-50 wider .. +50 closer).
        anchor_x: Normalized focal anchor X in [0, 1] (default 0.5 center).
        anchor_y: Normalized focal anchor Y in [0, 1] (default 0.5 center).
        prompt_style: "Universal Edit (Preserve Scene)" / "edit" or
                      "Camera Only (Short)" / "Short Camera Only" / "short".
        scene_prompt: Optional original scene prompt to preserve style and details in Pass 2.

    Returns:
        Merged prompt string (or trimmed scene_prompt when camera movement is neutral).
    """
    h = _clamp(horizontal, -180.0, 180.0)
    v = _clamp(vertical, -60.0, 60.0)
    z = _clamp(zoom, -50.0, 50.0)
    h_abs = abs(h)
    v_abs = abs(v)
    z_abs = abs(z)
    sp_original = (scene_prompt or "").strip()
    clauses = []

    # Scene-aware view: when a VLM scene card (or a manual draft orientation) is known and the
    # camera orbits by at least 10°, describe the RESULTING view of the subject instead of a
    # blind relative move. When draft_orientation='relative', ignore scene_card completely.
    orientation = _scene_card_orientation(scene_card, draft_orientation)
    eff_card = scene_card if orientation is not None else None
    subject = _card_text(eff_card, "subject", "subject")
    secondary = _card_text(eff_card, "secondary_objects", "")
    scene_aware = orientation is not None and h_abs >= SCENE_AWARE_MIN_YAW_DEG
    is_rear_view = False
    if scene_aware:
        draft_az = float(vlm_utils.ORIENTATION_AZIMUTH[orientation])
        target_az = wrap180(draft_az + h)
        view_phrase, is_rear_view = scene_view_phrase(target_az, scene_card)
        clauses.append(view_phrase)

    is_reverse_angle = h_abs >= REVERSE_ANGLE_YAW_DEG or is_rear_view
    target_phrase = f"the {subject} and {secondary}" if secondary else f"the {subject}"

    # Whole-scene 3D orbit directive on large rotations so vehicles/objects & background rotate together
    if scene_aware and is_reverse_angle:
        if secondary:
            clauses.append(
                f"reverse-angle camera orbit: the camera has moved around the entire 3D scene to the far opposite side of {target_phrase}, "
                f"reversing the vehicle/object orientation, left/right placement, and foreground/background perspective relative to the reference image"
            )
        else:
            clauses.append(
                f"reverse-angle camera orbit: the camera has moved around the entire 3D scene to the far opposite side of the {subject}, "
                f"reversing left/right placement and foreground/background perspective relative to the reference image"
            )
    elif scene_aware and h_abs >= 65.0 and secondary:
        clauses.append(
            f"orbiting around both the {subject} and {secondary} so their angles rotate together with the scene"
        )

    # Horizontal orbit (yaw) — relative to current viewpoint, zero raw degrees
    if not scene_aware and h_abs >= YAW_CHANGE_THRESHOLD_DEG:
        side = "right" if h > 0 else "left"
        if h_abs >= 155.0:
            clauses.append(
                "move the camera completely around to the opposite side of the entire 3D scene and all supporting objects, "
                "viewing from behind with the foreground/background and left/right layout fully reversed"
            )
        elif h_abs >= 115.0:
            clauses.append(
                f"orbit the camera far around to the {side} and behind the entire 3D scene and supporting objects, "
                f"viewing their far opposite side with the face and front out of view and the background perspective reversed"
            )
        elif h_abs >= 70.0:
            clauses.append(
                f"orbit the camera a quarter turn to the {side} around both the main subject and supporting objects"
            )
        elif h_abs >= 35.0:
            clauses.append(
                f"move the camera to the {side} around the scene for a more angled viewpoint"
            )
        else:
            clauses.append(
                f"move the camera slightly to the {side} around the scene"
            )

    # Sanitize contradictory facial/framing/spatial-lock clauses on large rotations (|yaw| >= 90°).
    sp = sanitize_scene_prompt_for_rotation(sp_original, h, scene_card=eff_card) if (sp_original or (h_abs >= LARGE_ORBIT_YAW_DEG and _card_text(eff_card, "style_summary", ""))) else ""

    # Vertical tilt / elevation (pitch)
    if v_abs >= PITCH_CHANGE_THRESHOLD_DEG:
        if v > 0:
            if v_abs >= 42.0:
                clauses.append("raise the camera to a steep overhead bird's-eye view looking down")
            elif v_abs >= 22.0:
                clauses.append("raise the camera to a high-angle viewpoint looking down from above")
            else:
                clauses.append("raise the camera to a slightly higher angle looking down")
        else:
            if v_abs >= 42.0:
                clauses.append("drop the camera to a dramatic ground-level worm's-eye view looking up")
            elif v_abs >= 22.0:
                clauses.append("lower the camera to a low-angle viewpoint looking upward")
            else:
                clauses.append("lower the camera to a slightly lower angle looking up")

    if scene_aware and v >= TOP_DETAILS_MIN_PITCH_DEG:
        top = _card_text(scene_card, "top_details", "")
        if top:
            clauses.append(f"showing {top}")

    # Zoom / camera distance
    if z_abs >= ZOOM_CHANGE_THRESHOLD_PCT:
        if z > 0:
            if z_abs >= 25.0:
                clauses.append("zoom in close for a tight close-up shot")
            else:
                clauses.append("move the camera closer for a tighter medium close-up")
        else:
            if z_abs >= 25.0:
                clauses.append("pull the camera far back for a wide establishing shot")
            else:
                clauses.append("pull the camera back for a wider medium-wide shot")

    # Horizontal & vertical camera shift (pan)
    px = _clamp(pan_x, -100.0, 100.0)
    py = _clamp(pan_y, -100.0, 100.0)
    if abs(px) >= PAN_PROMPT_THRESHOLD_PCT:
        if px > 0:
            clauses.append("shift camera right, placing the subject toward the left side of the frame")
        else:
            clauses.append("shift camera left, placing the subject toward the right side of the frame")
    if abs(py) >= PAN_PROMPT_THRESHOLD_PCT:
        if py > 0:
            clauses.append("shift camera upward, framing the subject lower in the frame")
        else:
            clauses.append("shift camera downward, framing the subject higher in the frame")

    # Neutral camera -> return original scene prompt as-is (or "")
    if not clauses:
        # Neutral camera: keep the original scene prompt untouched.
        return sp_original

    joined = _join_clauses(clauses)
    action = joined[0].upper() + joined[1:]

    # Optional non-center anchor hint (future v2 anchor picker support)
    anchor_note = ""
    if abs(float(anchor_x) - 0.5) >= 0.08 or abs(float(anchor_y) - 0.5) >= 0.08:
        h_pos = "left" if anchor_x < 0.42 else ("right" if anchor_x > 0.58 else "center")
        v_pos = "upper" if anchor_y < 0.42 else ("lower" if anchor_y > 0.58 else "middle")
        anchor_note = f", pivoting around the {v_pos}-{h_pos} area of the frame"

    style = _normalize_prompt_style(prompt_style)
    if style == "edit":
        if is_reverse_angle:
            # Strong layout-override directive so Krea 2 re-renders the entire 3D scene viewpoint
            # rather than keeping the subject/vehicle/city locked to the original framing.
            keep_who = f"{subject} and {secondary}" if secondary else subject
            keep = (
                f"Keep the same identity, outfit or design details, materials, lighting, colors, and visual style of {keep_who}, "
                f"while completely re-rendering the 3D camera viewpoint, vehicle/object angle, and reversed background layout — "
                f"do not copy the reference image's original composition or keep the subject/object facing the same way."
            )
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Style & environment details: {sp}" if sp else base
        elif h_abs >= LARGE_ORBIT_YAW_DEG:
            keep = (
                f"Keep the same {subject}, environment, lighting, colors, and visual style as the reference image, "
                f"completely re-rendering the 3D camera viewpoint and object orientation rather than keeping the original composition."
            )
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Preserve these scene details: {sp}" if sp else base
        else:
            keep = "Keep the exact same subject, environment, lighting, colors, and visual style from the reference image."
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Preserve these scene details: {sp}" if sp else base
    else:
        base = f"{action}{anchor_note}"
        merged = f"{base}. Preserve: {sp}" if sp else base

    # Concise closing camera lock (avoid repeating a bloated paragraph verbatim).
    if sp and is_reverse_angle:
        tail = merged.rstrip()
        if tail and tail[-1] not in ".!?":
            tail += "."
        merged = (
            f"{tail} Final camera instruction: reverse-angle view strictly from behind {target_phrase} "
            f"with the face and front completely out of view, opposite side of the scene and reversed background perspective{anchor_note}."
        )
    elif sp and _word_count(sp) > LONG_SCENE_PROMPT_WORDS:
        tail = merged.rstrip()
        if tail and tail[-1] not in ".!?":
            tail += "."
        merged = f"{tail} Final camera instruction: {action}{anchor_note}."
    return merged


# ---------------------------------------------------------------------------
# Option 3: lazy on-release live preview helpers
# ---------------------------------------------------------------------------
PAUSE_POLL_SECONDS = 0.5
PREVIEW_CACHE_STEP = 3.0
PREVIEW_NEUTRAL_EPS = 5.0
PREVIEW_CACHE_MAX_ENTRIES = 64


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _render_ref_tag(state: Optional[Dict[str, Any]], req: Optional[Dict[str, Any]]) -> str:
    """Stable cache tag for an eligible 3DGS image2 reference (empty if pinned, rear, or absent)."""
    if not state or not req:
        return ""
    if state.get("pinned_image") is not None:
        return ""
    if abs(float(req.get("yaw", 0.0))) > prerender_utils.REF3D_MAX_YAW_DEG:
        return ""
    b64 = req.get("render_ref_b64") or ""
    if not isinstance(b64, str) or not b64.strip():
        return ""
    den = prerender_utils.clamp_3d_denoise(req.get("preview_3d_denoise", prerender_utils.DEFAULT_PREVIEW_3D_DENOISE))
    den_q = round(den / 0.02) * 0.02
    digest = hashlib.sha1(b64.encode("ascii", errors="ignore")).hexdigest()[:12]
    return f"3d:{digest}:d{den_q:.2f}"


def _preview_cache_key(
    yaw: float,
    pitch: float,
    zoom: float,
    prompt: str,
    state: Optional[Dict[str, Any]] = None,
    ref_tag: str = "",
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> Tuple:
    """Quantize camera to 3-degree / 3-percent bins so tiny jitters reuse a cached preview.

    The pin generation, pan shift, and 3DGS ref tag are part of the key so toggling Pin as Base,
    3D Ref, or panning never returns a stale preview from the wrong framing/conditioning mode.
    """
    q = lambda x: float(round(float(x) / PREVIEW_CACHE_STEP) * PREVIEW_CACHE_STEP)
    pin_gen = int((state or {}).get("pin_generation", 0) or 0)
    pinned = (state or {}).get("pinned_image") is not None
    qpx = q(pan_x)
    qpy = q(pan_y)
    base = (q(yaw), q(pitch), q(zoom), (prompt or "").strip(), pin_gen if pinned else 0, pinned)
    if qpx != 0.0 or qpy != 0.0:
        return base + (ref_tag, qpx, qpy)
    if ref_tag:
        return base + (ref_tag,)
    return base


def _public_preview(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of a cached preview payload without private (non-JSON) entries."""
    return {k: v for k, v in payload.items() if not str(k).startswith("_")}


def _effective_preview_prompt(state: Dict[str, Any], req: Dict[str, Any]) -> str:
    """Prompt used for the live preview: the prompt box text, or the auto-built prompt if empty."""
    prompt = req.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    use_3d_ref = (
        state.get("pinned_image") is None
        and abs(float(req.get("yaw", 0.0))) <= prerender_utils.REF3D_MAX_YAW_DEG
        and bool(req.get("render_ref_b64"))
    )
    if use_3d_ref:
        return build_3dref_prompt(
            scene_prompt=state.get("scene_prompt", ""),
            scene_card=state.get("scene_card"),
            prompt_style=state.get("prompt_style", "Universal Edit (Preserve Scene)"),
        ).strip()
    orientation = req.get("draft_orientation")
    if orientation is None:
        orientation = state.get("draft_orientation")
    return build_camera_prompt(
        horizontal=req["yaw"],
        vertical=req["pitch"],
        zoom=req["zoom"],
        anchor_x=0.5,
        anchor_y=0.5,
        prompt_style=state.get("prompt_style", "Universal Edit (Preserve Scene)"),
        scene_prompt=state.get("scene_prompt", ""),
        scene_card=state.get("scene_card"),
        draft_orientation=orientation,
        pan_x=float(req.get("pan_x", 0.0)),
        pan_y=float(req.get("pan_y", 0.0)),
    ).strip()


def _is_neutral_preview_request(req: Dict[str, Any]) -> bool:
    """Neutral camera with an unedited prompt -> the original draft is the right preview."""
    if req.get("custom_edited"):
        return False
    return (
        abs(req["yaw"]) < PREVIEW_NEUTRAL_EPS
        and abs(req["pitch"]) < PREVIEW_NEUTRAL_EPS
        and abs(req["zoom"]) < PREVIEW_NEUTRAL_EPS
        and abs(float(req.get("pan_x", 0.0))) < PAN_CHANGE_THRESHOLD_PCT
        and abs(float(req.get("pan_y", 0.0))) < PAN_CHANGE_THRESHOLD_PCT
    )


def _original_preview_payload(state: Dict[str, Any], req: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "node_id": state.get("node_id"),
        "request_id": req.get("request_id", ""),
        "kind": "original",
        "image_b64": "",
        "yaw": req["yaw"],
        "pitch": req["pitch"],
        "zoom": req["zoom"],
        "elapsed": 0.0,
        "cached": False,
        "width": int(state.get("width", 0) or 0),
        "height": int(state.get("height", 0) or 0),
    }


def _cache_put(cache: Dict[Any, Dict[str, Any]], key: Any, payload: Dict[str, Any]) -> None:
    cache[key] = payload
    while len(cache) > PREVIEW_CACHE_MAX_ENTRIES:
        oldest = next(iter(cache))
        cache.pop(oldest, None)


def _process_preview_request(state: Dict[str, Any], req: Dict[str, Any]) -> None:
    """Run on the paused execution thread: render (or reuse) one live preview and push it."""
    node_id = state.get("node_id")
    request_id = req.get("request_id", "")
    prompt = _effective_preview_prompt(state, req)
    ref_tag = _render_ref_tag(state, req)
    key = _preview_cache_key(req["yaw"], req["pitch"], req["zoom"], prompt, state, ref_tag=ref_tag, pan_x=float(req.get("pan_x", 0.0)), pan_y=float(req.get("pan_y", 0.0)))

    with _state_lock:
        cached = state["preview_cache"].get(key)
    if cached is not None:
        payload = _public_preview(cached)
        payload.update({"request_id": request_id, "cached": True, "elapsed": 0.0})
        with _state_lock:
            if cached.get("_tensor") is not None:
                state["latest_preview_tensor"] = cached.get("_tensor")
                state["latest_preview_meta"] = {"yaw": req["yaw"], "pitch": req["pitch"], "zoom": req["zoom"]}
    elif _is_neutral_preview_request(req):
        payload = _original_preview_payload(state, req)
    else:
        ctx = state.get("live_ctx") or {}
        _send_ws_event("camera_adjust.preview_status", {
            "node_id": node_id,
            "request_id": request_id,
            "status": "rendering",
            "yaw": req["yaw"],
            "pitch": req["pitch"],
            "zoom": req["zoom"],
        })
        with _state_lock:
            state["rendering_request_id"] = request_id
        with _state_lock:
            pinned_image = state.get("pinned_image")
        render_ref_image = None
        if (
            pinned_image is None
            and abs(float(req.get("yaw", 0.0))) <= prerender_utils.REF3D_MAX_YAW_DEG
            and req.get("render_ref_b64")
        ):
            target_h = int(state.get("height", 0) or 0)
            target_w = int(state.get("width", 0) or 0)
            if target_h <= 0 or target_w <= 0:
                d_img = ctx.get("image")
                if d_img is not None and hasattr(d_img, "shape") and d_img.ndim == 4:
                    target_h, target_w = int(d_img.shape[1]), int(d_img.shape[2])
            if target_h > 0 and target_w > 0:
                render_ref_image = _b64_to_rgba_tensor(req["render_ref_b64"], target_h, target_w)
        try:
            out = prerender_utils.render_single_preview(
                model=ctx.get("model"),
                clip=ctx.get("clip"),
                vae=ctx.get("vae"),
                negative=ctx.get("negative"),
                draft_image=ctx.get("image"),
                prompt=prompt,
                preview_size=int(state.get("preview_size", prerender_utils.DEFAULT_PREVIEW_SIZE)),
                preview_steps=int(state.get("preview_steps", prerender_utils.DEFAULT_PREVIEW_STEPS)),
                seed=prerender_utils.PREVIEW_SEED,
                pinned_image=pinned_image,
                render_ref_image=render_ref_image,
                preview_3d_denoise=float(req.get("preview_3d_denoise", prerender_utils.DEFAULT_PREVIEW_3D_DENOISE)),
            )
        except BaseException as exc:  # noqa: BLE001
            with _state_lock:
                state["rendering_request_id"] = None
            if prerender_utils.is_interrupt(exc):
                raise
            logger.warning("[CameraAdjust] Live preview render failed for node %s: %s: %s", node_id, exc.__class__.__name__, exc)
            prerender_utils.soft_empty_cache()
            payload = {
                "node_id": node_id,
                "request_id": request_id,
                "kind": "error",
                "message": f"{exc.__class__.__name__}: {exc}",
                "image_b64": "",
                "yaw": req["yaw"],
                "pitch": req["pitch"],
                "zoom": req["zoom"],
                "elapsed": 0.0,
                "cached": False,
            }
            with _state_lock:
                state["latest_preview"] = payload
            _send_ws_event("camera_adjust.preview_ready", payload)
            return
        with _state_lock:
            state["rendering_request_id"] = None

        image_b64 = _tensor_to_b64(out["image"], max_px=max(int(out["width"]), int(out["height"])), quality=90)
        depth_b64 = ""
        if state.get("preview_depth_enabled"):
            try:
                d = depth_utils.estimate_depth(out["image"])
                depth_b64 = _depth_to_b64(d, max_px=max(int(out["width"]), int(out["height"])))
            except BaseException as exc:  # noqa: BLE001
                if prerender_utils.is_interrupt(exc):
                    raise
                logger.warning("[CameraAdjust] Depth for live preview failed (%s); preview mesh uses 2.5D.", exc)
                depth_b64 = ""
        payload = {
            "node_id": node_id,
            "request_id": request_id,
            "kind": "render",
            "image_b64": image_b64,
            "depth_b64": depth_b64,
            "pinned_reference": pinned_image is not None,
            "used_3d_ref": bool(out.get("used_3d_ref", False)),
            "denoise": round(float(out.get("denoise", 1.0)), 3),
            "yaw": req["yaw"],
            "pitch": req["pitch"],
            "zoom": req["zoom"],
            "pan_x": float(req.get("pan_x", 0.0)),
            "pan_y": float(req.get("pan_y", 0.0)),
            "elapsed": round(float(out["elapsed"]), 2),
            "cached": False,
            "width": int(out["width"]),
            "height": int(out["height"]),
            "steps": int(out.get("steps", 0)),
            "method": out.get("method", ""),
        }
        stored = dict(payload)
        stored["_tensor"] = out["image"].detach().cpu().contiguous()
        with _state_lock:
            _cache_put(state["preview_cache"], key, stored)
            state["latest_preview_tensor"] = stored["_tensor"]
            state["latest_preview_meta"] = {"yaw": req["yaw"], "pitch": req["pitch"], "zoom": req["zoom"]}
        prerender_utils.soft_empty_cache()

    with _state_lock:
        state["latest_preview"] = payload
    _send_ws_event("camera_adjust.preview_ready", payload)


def _run_vlm_analysis(state: Dict[str, Any]) -> None:
    """One-shot VLM draft analysis on the paused execution thread (after the widget opened)."""
    node_id = state.get("node_id")
    mode = state.get("vlm_mode", vlm_utils.VLM_AUTO)
    vlm_model = state.get("vlm_model", vlm_utils.VLM_MODEL_AUTO)
    t0 = time.perf_counter()
    card = None
    try:
        card = vlm_utils.analyze_draft_viewpoint(
            state.get("draft_image"),
            scene_prompt=state.get("scene_prompt", ""),
            mode=mode,
            vlm_model=vlm_model,
        )
    except BaseException as exc:  # noqa: BLE001
        if prerender_utils.is_interrupt(exc):
            raise
        logger.warning("[CameraAdjust] VLM analysis error for node %s: %s", node_id, exc)
        card = None
    elapsed = round(time.perf_counter() - t0, 2)
    with _state_lock:
        state["scene_card"] = card
        state["vlm_status"] = "ready" if card else "unavailable"
        state["payload"]["scene_card"] = card
        state["payload"]["vlm_status"] = state["vlm_status"]
        state["payload"]["vlm_elapsed"] = elapsed
    _scene_cache_update(
        state.get("cache_key"),
        scene_card=card,
        vlm_status=state["vlm_status"],
        vlm_elapsed=elapsed,
    )
    logger.info(
        "[CameraAdjust] Node %s VLM draft analysis: %s in %.2fs%s",
        node_id, state["vlm_status"], elapsed,
        (" [%s: %s] (%s, %s)" % (card.get("backend", "vlm"), card.get("model", "?"), card.get("subject"), card.get("draft_orientation"))) if card else "",
    )
    _send_ws_event("camera_adjust.scene_card", {
        "node_id": node_id,
        "scene_card": card,
        "vlm_status": state["vlm_status"],
        "vlm_elapsed": elapsed,
    })


def _run_sharp_splat(state: Dict[str, Any]) -> None:
    """Run Apple SHARP once on the execution thread when a pause starts."""
    node_id = state["node_id"]
    payload = state["payload"]
    try:
        res = sharp_utils.predict_splat(state["draft_image"])
        with _state_lock:
            if state.get("resumed"):
                return
            state["splat_bytes"] = res["splat_bytes"]
            meta = {
                "has_splat": True,
                "splat_ready": True,
                "splat_status": "ready",
                "splat_count": int(res["splat_count"]),
                "splat_total_count": int(res["total_count"]),
                "splat_bytes": int(res["bytes_size"]),
                "splat_focal_px": float(res["focal_px"]),
                "splat_pivot_z": float(res["pivot_z"]),
                "splat_width": int(res["width"]),
                "splat_height": int(res["height"]),
                "sharp_time_s": float(res["inference_s"]),
                "sharp_total_s": float(res["total_s"]),
                "sharp_vram_gb": float(res["peak_vram_gb"]),
                "sharp_dtype": str(res["dtype"]),
                "sharp_error": "",
            }
            payload.update(meta)
        _scene_cache_update(
            state.get("cache_key"),
            splat_bytes=res["splat_bytes"],
            splat_meta=dict(meta),
        )
        _send_ws_event("camera_adjust.splat_ready", {"node_id": node_id, **meta})
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.exception("[CameraAdjust] SHARP 3DGS failed on node %s — falling back to 2.5D Depth: %s", node_id, err_msg)
        with _state_lock:
            state["splat_bytes"] = None
            meta = {
                "has_splat": False,
                "splat_ready": False,
                "splat_status": "error",
                "sharp_error": err_msg,
            }
            payload.update(meta)
        _send_ws_event("camera_adjust.splat_status", {"node_id": node_id, **meta})


def _wait_for_user(state: Dict[str, Any]) -> Dict[str, Any]:
    """Pause loop on the execution thread.

    Wakes every PAUSE_POLL_SECONDS (or immediately via wake_event) to honour ComfyUI
    Cancel, Play/Skip, and queued live-preview requests. All preview rendering runs
    here, on the execution thread, so it can never race other GPU work.
    """
    wake: threading.Event = state["wake_event"]
    if state.get("sharp_pending"):
        state["sharp_pending"] = False
        _raise_if_interrupted()
        if not state.get("resumed"):
            _run_sharp_splat(state)
    if state.get("vlm_pending"):
        state["vlm_pending"] = False
        _raise_if_interrupted()
        if not state.get("resumed"):
            _run_vlm_analysis(state)
    while True:
        wake.wait(timeout=PAUSE_POLL_SECONDS)
        wake.clear()
        _raise_if_interrupted()

        if state.get("resumed"):
            break

        with _state_lock:
            req = state.get("pending_preview")
            state["pending_preview"] = None
        if req is None or not state.get("can_live_preview"):
            continue

        _process_preview_request(state, req)

        # If Play/Skip was pressed during the 2-3 s render, continue to Pass 2 immediately.
        _raise_if_interrupted()
        if state.get("resumed"):
            break

    return state.get("result") or {}


# ---------------------------------------------------------------------------
# ComfyUI Node Class
# ---------------------------------------------------------------------------
class InteractiveCameraAdjust:
    """Universal interactive camera-angle adjustment node with live WebGL 3D/2.5D preview."""

    PAUSE_MODES = ["Always Pause", "Bypass (Pass Through)"]
    DEPTH_MODES = [
        "Auto (Depth Anything V2 Small)",
        "External depth_map",
        "Off (2.5D Only)",
    ]
    PROMPT_STYLES = [
        "Universal Edit (Preserve Scene)",
        "Camera Only (Short)",
    ]
    LIVE_PREVIEW_MODES = list(prerender_utils.LIVE_PREVIEW_MODES)
    VLM_MODES = list(vlm_utils.VLM_MODES)
    PREVIEW_3D_MODES = list(sharp_utils.PREVIEW_3D_MODES)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pause_mode": (cls.PAUSE_MODES, {"default": "Always Pause"}),
                "depth_mode": (cls.DEPTH_MODES, {"default": "Auto (Depth Anything V2 Small)"}),
                "prompt_style": (cls.PROMPT_STYLES, {"default": "Universal Edit (Preserve Scene)"}),
                "live_preview": (
                    cls.LIVE_PREVIEW_MODES,
                    {
                        "default": prerender_utils.LIVE_AUTO,
                        "tooltip": "Option 3: after releasing the mouse/slider, render ONE fast placeholder of the current camera into the preview. Needs model, clip and vae connected; otherwise behaves like v1.2.",
                    },
                ),
                "preview_steps": ("INT", {"default": 3, "min": 2, "max": 10, "step": 1, "tooltip": "Sampling steps for the fast live preview placeholder."}),
                "preview_size": ("INT", {"default": 384, "min": 256, "max": 768, "step": 64, "tooltip": "Longest side (px) of the live preview placeholder."}),
                "vlm_mode": (
                    cls.VLM_MODES,
                    {
                        "default": vlm_utils.VLM_AUTO,
                        "tooltip": "One-shot VLM analysis of the draft (subject + orientation + whole-scene layout). Works zero-compile via built-in transformers Qwen2.5-VL-3B-Instruct (no llama-cpp-python required), or picks local HF/GGUF models. Off = relative prompts.",
                    },
                ),
            },
            "optional": {
                "depth_map": ("IMAGE",),
                "scene_prompt": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "Optional original scene prompt to preserve style and details in Pass 2.",
                    },
                ),
                "model": ("MODEL", {"tooltip": "Pass 1 model (Krea 2). Needed for the live preview."}),
                "clip": ("CLIP", {"tooltip": "CLIP loaded with type krea2. Needed for the live preview."}),
                "vae": ("VAE", {"tooltip": "VAE used by Pass 1. Needed for the live preview."}),
                "negative": ("CONDITIONING", {"tooltip": "Optional negative conditioning for live previews. If omitted, an empty prompt is encoded."}),
                "preview_3d_mode": (
                    cls.PREVIEW_3D_MODES,
                    {
                        "default": sharp_utils.PREVIEW_3D_SHARP,
                        "tooltip": "Interactive viewport backend: 3DGS (SHARP) builds a single-image 3D Gaussian Splatting scene (~1s on RTX 5070 Ti fp16) with 2.5D Depth as instant fallback.",
                    },
                ),
                "vlm_model": (
                    vlm_utils.list_available_vlm_models(),
                    {
                        "default": vlm_utils.VLM_MODEL_AUTO,
                        "tooltip": "Choose the VLM used for draft scene analysis: Auto, built-in Qwen2.5-VL-3B-Instruct (transformers, zero-compile), or any local HuggingFace VLM / GGUF + mmproj pair recursively discovered under models/LLM/.",
                    },
                ),
            },
            "hidden": {
                "node_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING", "INT", "FLOAT")
    RETURN_NAMES = ("image", "preview_image", "depth_map", "camera_prompt", "switch_index", "denoise")
    FUNCTION = "execute"
    CATEGORY = "image/camera"

    @classmethod
    def IS_CHANGED(
        cls,
        pause_mode: str = "Always Pause",
        depth_mode: str = "Auto (Depth Anything V2 Small)",
        prompt_style: str = "Universal Edit (Preserve Scene)",
        scene_prompt: str = "",
        **kwargs,
    ):
        if pause_mode == "Always Pause":
            return float("nan")
        return f"{pause_mode}|{depth_mode}|{prompt_style}|{scene_prompt}"

    def execute(
        self,
        image: torch.Tensor,
        pause_mode: str = "Always Pause",
        depth_mode: str = "Auto (Depth Anything V2 Small)",
        prompt_style: str = "Universal Edit (Preserve Scene)",
        live_preview: str = prerender_utils.LIVE_AUTO,
        preview_steps: int = prerender_utils.DEFAULT_PREVIEW_STEPS,
        preview_size: int = prerender_utils.DEFAULT_PREVIEW_SIZE,
        depth_map: Optional[torch.Tensor] = None,
        scene_prompt: str = "",
        model=None,
        clip=None,
        vae=None,
        negative=None,
        vlm_mode: str = vlm_utils.VLM_AUTO,
        preview_3d_mode: str = sharp_utils.PREVIEW_3D_SHARP,
        vlm_model: str = vlm_utils.VLM_MODEL_AUTO,
        node_id: str = "0",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, int]:
        node_id = str(node_id)
        scene_prompt = scene_prompt if isinstance(scene_prompt, str) else ""
        sp_clean = scene_prompt.strip()
        _register_routes()

        if image.ndim == 4:
            target_h, target_w = int(image.shape[1]), int(image.shape[2])
        else:
            target_h, target_w = int(image.shape[0]), int(image.shape[1])

        zero_depth = torch.zeros((1, target_h, target_w, 3), dtype=torch.float32)

        # Fast bypass path: never pauses, never loads depth model
        if pause_mode == "Bypass (Pass Through)":
            logger.info("[CameraAdjust] Node %s bypassed (pass-through).", node_id)
            return (image, image, zero_depth, sp_clean, 1)

        vlm_norm = vlm_utils.normalize_vlm_mode(vlm_mode)
        vlm_model_str = str(vlm_model or vlm_utils.VLM_MODEL_AUTO)
        p3d_norm = sharp_utils.normalize_preview_3d_mode(preview_3d_mode)
        want_sharp = (p3d_norm == sharp_utils.PREVIEW_3D_SHARP)

        image_sha256 = _compute_image_sha256(image)
        cache_key = (image_sha256, depth_mode, p3d_norm, vlm_norm, vlm_model_str, scene_prompt)
        cached = _scene_cache_get(cache_key)

        # Resolve depth map (0.0s from LRU cache on same Pass 1 image)
        if cached is not None and "depth_tensor" in cached:
            resolved_depth = cached["depth_tensor"]
            depth_source = cached.get("depth_source", "cached")
            depth_data_uri = cached.get("depth_b64", "")
            logger.info("[CameraAdjust] Node %s cache HIT for depth_map (%s)", node_id, depth_source)
        else:
            resolved_depth, depth_source = resolve_depth_map(
                image=image,
                depth_mode=depth_mode,
                external_depth=depth_map,
            )
            depth_data_uri = _depth_to_b64(resolved_depth, max_px=512) if resolved_depth is not None else ""
            _scene_cache_update(
                cache_key,
                depth_tensor=resolved_depth,
                depth_source=depth_source,
                depth_b64=depth_data_uri,
            )
        has_depth = resolved_depth is not None
        depth_out = resolved_depth if has_depth else zero_depth

        # Check for a one-shot pending angle (from frontend "Render Angle" button)
        with _state_lock:
            pending_result = _pending_angles.pop(node_id, None)

        if pending_result is not None:
            cached_card = cached.get("scene_card") if cached else None
            cached_vlm_status = cached.get("vlm_status", "off") if cached else "off"
            cached_splat_meta = cached.get("splat_meta") if cached else None
            with _state_lock:
                _last_scenes[node_id] = {
                    "image_sha256": image_sha256,
                    "width": target_w,
                    "height": target_h,
                    "has_depth": has_depth,
                    "depth_source": depth_source,
                    "has_splat": bool(cached_splat_meta),
                    "splat_meta": dict(cached_splat_meta) if cached_splat_meta else None,
                    "scene_card": cached_card,
                    "vlm_status": cached_vlm_status,
                    "prompt_style": prompt_style,
                    "scene_prompt": scene_prompt,
                    "preview_3d_mode": p3d_norm,
                    "vlm_mode": vlm_norm,
                    "vlm_model": vlm_model_str,
                }
            logger.info(
                "[CameraAdjust] Node %s consuming one-shot pending angle (no pause, cache_hit=%s, yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%)",
                node_id, cached is not None, pending_result["horizontal"], pending_result["vertical"], pending_result["zoom"],
            )
            state = {"scene_card": cached_card, "pinned_image": None}
            result = pending_result
            _send_ws_event("camera_adjust.replayed", {"node_id": node_id, "cache_hit": cached is not None})
        else:
            result = None

        # Option 3 live preview availability (no rendering happens before the pause opens).
        live_mode = prerender_utils.normalize_live_mode(live_preview)
        missing = [n for n, v in (("model", model), ("clip", clip), ("vae", vae)) if v is None]
        if live_mode == prerender_utils.LIVE_OFF:
            can_live_preview, live_reason = False, "off"
        elif missing:
            can_live_preview, live_reason = False, "missing " + "/".join(missing)
        else:
            can_live_preview, live_reason = True, ""
        try:
            preview_steps = int(max(2, min(10, int(preview_steps))))
        except (TypeError, ValueError):
            preview_steps = prerender_utils.DEFAULT_PREVIEW_STEPS
        try:
            preview_size = int(max(256, min(768, int(preview_size))))
        except (TypeError, ValueError):
            preview_size = prerender_utils.DEFAULT_PREVIEW_SIZE

        if result is None:
            # Prepare frontend payloads
            preview_data_uri = _tensor_to_b64(image, max_px=800)

            payload: Dict[str, Any] = {
                "node_id": node_id,
                "preview_image": preview_data_uri,
                "depth_image": depth_data_uri,
                "has_depth": has_depth,
                "depth_source": depth_source,
                "anchor_x": 0.5,
                "anchor_y": 0.5,
                "prompt_style": prompt_style,
                "scene_prompt": scene_prompt,
                "width": target_w,
                "height": target_h,
                "horizontal": 0.0,
                "vertical": 0.0,
                "zoom": 0.0,
                "can_live_preview": can_live_preview,
                "live_preview_mode": live_mode,
                "live_preview_reason": live_reason,
                "preview_size": preview_size,
                "preview_steps": preview_steps,
                "scene_card": None,
                "vlm_mode": vlm_utils.normalize_vlm_mode(vlm_mode),
                "vlm_status": "pending" if vlm_utils.normalize_vlm_mode(vlm_mode) != vlm_utils.VLM_OFF else "off",
                "preview_3d_mode": sharp_utils.normalize_preview_3d_mode(preview_3d_mode),
                "has_splat": False,
                "splat_ready": False,
                "splat_status": "pending" if sharp_utils.normalize_preview_3d_mode(preview_3d_mode) == sharp_utils.PREVIEW_3D_SHARP else "off",
                "splat_count": 0,
                "splat_total_count": 0,
                "splat_bytes": 0,
                "splat_focal_px": 0.0,
                "splat_pivot_z": 0.0,
                "sharp_time_s": 0.0,
                "sharp_vram_gb": 0.0,
                "sharp_dtype": "",
                "sharp_error": "",
            }

            cached_has_vlm = cached is not None and cached.get("vlm_status") in ("ready", "unavailable", "off")
            cached_vlm_status = cached.get("vlm_status", "off") if cached_has_vlm else ("pending" if vlm_norm != vlm_utils.VLM_OFF else "off")
            cached_card = cached.get("scene_card") if cached_has_vlm else None
            cached_splat_bytes = cached.get("splat_bytes") if (cached and want_sharp) else None
            cached_splat_meta = cached.get("splat_meta") if (cached and want_sharp and cached_splat_bytes) else None
            if cached_splat_meta:
                payload.update(cached_splat_meta)
            if cached_has_vlm:
                payload["scene_card"] = cached_card
                payload["vlm_status"] = cached_vlm_status
                payload["vlm_elapsed"] = cached.get("vlm_elapsed", 0.0)

            event = threading.Event()
            state: Dict[str, Any] = {
                "event": event,
                "wake_event": event,
                "payload": payload,
                "result": None,
                "resumed": False,
                "node_id": node_id,
                "prompt_style": prompt_style,
                "scene_prompt": scene_prompt,
                "width": target_w,
                "height": target_h,
                "can_live_preview": can_live_preview,
                "live_preview_reason": live_reason,
                "preview_size": preview_size,
                "preview_steps": preview_steps,
                "pending_preview": None,
                "rendering_request_id": None,
                "latest_preview": None,
                "preview_cache": {},
                "draft_image": image,
                "depth_mode": depth_mode,
                "preview_depth_enabled": bool(has_depth) or depth_mode != "Off (2.5D Only)",
                "latest_preview_tensor": None,
                "latest_preview_meta": None,
                "pinned_image": None,
                "pinned_meta": None,
                "pin_generation": 0,
                "cache_key": cache_key,
                "scene_card": cached_card,
                "draft_orientation": None,
                "vlm_mode": vlm_norm,
                "vlm_model": vlm_model_str,
                "vlm_status": cached_vlm_status,
                "vlm_pending": (vlm_norm != vlm_utils.VLM_OFF) and not cached_has_vlm,
                "sharp_pending": want_sharp and (cached_splat_bytes is None),
                "splat_bytes": cached_splat_bytes,
                "live_ctx": {
                    "model": model,
                    "clip": clip,
                    "vae": vae,
                    "negative": negative,
                    "image": image,
                } if can_live_preview else None,
            }

            with _state_lock:
                _node_states[node_id] = state
                _last_scenes[node_id] = {
                    "image_sha256": image_sha256,
                    "width": target_w,
                    "height": target_h,
                    "has_depth": has_depth,
                    "depth_source": depth_source,
                    "has_splat": bool(cached_splat_meta),
                    "splat_meta": dict(cached_splat_meta) if cached_splat_meta else None,
                    "scene_card": cached_card,
                    "vlm_status": cached_vlm_status,
                    "prompt_style": prompt_style,
                    "scene_prompt": scene_prompt,
                    "preview_3d_mode": p3d_norm,
                    "vlm_mode": vlm_norm,
                    "vlm_model": vlm_model_str,
                }

            logger.info(
                "[CameraAdjust] Node %s waiting for user input (depth=%s, %dx%d, live_preview=%s%s)…",
                node_id, depth_source, target_w, target_h,
                "on" if can_live_preview else "off",
                f"/{live_mode}" if can_live_preview else (f" ({live_reason})" if live_reason else ""),
            )
            # Open the widget immediately: zero upfront pre-rendering.
            _send_ws_event("camera_adjust.waiting", payload)

            try:
                result = _wait_for_user(state)
            finally:
                with _state_lock:
                    # Update last_scenes with any freshly completed VLM/SHARP metadata before releasing state
                    if node_id in _last_scenes:
                        _last_scenes[node_id]["scene_card"] = state.get("scene_card")
                        _last_scenes[node_id]["vlm_status"] = state.get("vlm_status", "off")
                        if state["payload"].get("splat_ready"):
                            _last_scenes[node_id]["has_splat"] = True
                    state["splat_bytes"] = None
                    if _node_states.get(node_id) is state:
                        _node_states.pop(node_id, None)
                _send_ws_event("camera_adjust.resumed", {"node_id": node_id})

        skipped = bool(result.get("skipped", False))
        horizontal = _clamp(result.get("horizontal", 0.0), -180.0, 180.0)
        vertical = _clamp(result.get("vertical", 0.0), -60.0, 60.0)
        zoom = _clamp(result.get("zoom", 0.0), -50.0, 50.0)
        pan_x = _clamp(result.get("pan_x", 0.0), -100.0, 100.0)
        pan_y = _clamp(result.get("pan_y", 0.0), -100.0, 100.0)
        anchor_x = _clamp(result.get("anchor_x", 0.5), 0.0, 1.0)
        anchor_y = _clamp(result.get("anchor_y", 0.5), 0.0, 1.0)
        preview_b64 = result.get("preview_b64")
        custom_prompt_edited = bool(result.get("custom_prompt_edited", False))
        custom_prompt = result.get("custom_prompt")
        draft_orientation = result.get("draft_orientation")

        if skipped:
            logger.info("[CameraAdjust] Node %s -> skipped (switch_index=1).", node_id)
            return (image, image, depth_out, sp_clean, 1, 1.0)

        has_manual_override = (
            custom_prompt_edited
            and isinstance(custom_prompt, str)
            and bool(custom_prompt.strip())
        )

        changed = (
            abs(horizontal) >= YAW_CHANGE_THRESHOLD_DEG
            or abs(vertical) >= PITCH_CHANGE_THRESHOLD_DEG
            or abs(zoom) >= ZOOM_CHANGE_THRESHOLD_PCT
            or abs(pan_x) >= PAN_CHANGE_THRESHOLD_PCT
            or abs(pan_y) >= PAN_CHANGE_THRESHOLD_PCT
        )

        use_3d_ref = bool(result.get("use_3d_ref", False))
        render_ref_b64 = result.get("render_ref_b64")
        depth_capture_b64 = result.get("depth_capture_b64")
        preview_3d_denoise = prerender_utils.clamp_3d_denoise(
            result.get("preview_3d_denoise", prerender_utils.DEFAULT_PREVIEW_3D_DENOISE)
        )
        pinned_active = state.get("pinned_image") is not None
        swap_3d_ref = (
            use_3d_ref
            and not pinned_active
            and abs(horizontal) <= prerender_utils.REF3D_MAX_YAW_DEG
            and bool(render_ref_b64)
        )

        if has_manual_override:
            camera_prompt = custom_prompt.strip()
        elif not changed:
            logger.info(
                "[CameraAdjust] Node %s -> neutral angle (switch_index=1).",
                node_id,
            )
            return (image, image, depth_out, sp_clean, 1, 1.0)
        elif swap_3d_ref:
            camera_prompt = build_3dref_prompt(
                scene_prompt=scene_prompt,
                scene_card=state.get("scene_card"),
                prompt_style=prompt_style,
            )
        else:
            camera_prompt = build_camera_prompt(
                horizontal=horizontal,
                vertical=vertical,
                zoom=zoom,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                prompt_style=prompt_style,
                scene_prompt=scene_prompt,
                scene_card=state.get("scene_card"),
                draft_orientation=draft_orientation,
                pan_x=pan_x,
                pan_y=pan_y,
            )

        if changed and depth_capture_b64:
            rotated_depth = prerender_utils.decode_3dgs_depth_b64(depth_capture_b64, target_h, target_w)
            if rotated_depth is not None:
                depth_out = rotated_depth
                logger.info("[CameraAdjust] Node %s -> using rotated 3DGS depth_map (%dx%d)", node_id, target_w, target_h)

        if swap_3d_ref:
            ref_rgba = _b64_to_rgba_tensor(render_ref_b64, target_h, target_w)
            if ref_rgba is not None:
                primary_out = prerender_utils.fill_3dgs_holes(ref_rgba, draft_image=image)
                reference_out = image  # original crisp draft -> image2
                denoise_out = float(preview_3d_denoise)
                logger.info(
                    "[CameraAdjust] Node %s -> 3DGS swap active (image=filled_3dgs, preview_image=draft, denoise=%.2f, yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, pan=(%.0f%%,%.0f%%), manual=%s)",
                    node_id, denoise_out, horizontal, vertical, zoom, pan_x, pan_y, has_manual_override,
                )
                return (primary_out, reference_out, depth_out, camera_prompt, 2, denoise_out)

        preview_out = _b64_to_tensor(preview_b64, target_h, target_w) if preview_b64 else None
        if preview_out is None:
            preview_out = image

        logger.info(
            "[CameraAdjust] Node %s -> yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, pan=(%.0f%%,%.0f%%), manual=%s, switch_index=2, denoise=1.00, prompt='%s'",
            node_id, horizontal, vertical, zoom, pan_x, pan_y, has_manual_override, camera_prompt,
        )
        return (image, preview_out, depth_out, camera_prompt, 2, 1.0)


NODE_CLASS_MAPPINGS = {
    "InteractiveCameraAdjust": InteractiveCameraAdjust,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InteractiveCameraAdjust": "Interactive Camera Adjust",
}
