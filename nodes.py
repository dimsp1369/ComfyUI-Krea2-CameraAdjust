"""InteractiveCameraAdjust — interactive camera-angle adjustment node for ComfyUI.

Flow:
  1. When execution reaches the node (and pause_mode is "Always Pause"), it resolves the draft
     depth map (Depth Anything V2 Small, an external depth_map, or off) and pushes the draft
     image plus the optional scene_prompt to the frontend over WebSocket.
  2. On the paused execution thread it builds a low-poly untextured 3D mesh of the draft with
     Hunyuan3D-2 Turbo (downloaded automatically on first use) or converts an optional external
     MESH input, and optionally runs a one-shot local VLM analysis of the draft.
  3. The frontend shows the clay 3D mesh in a WebGL 1.0 viewport (Yaw / Pitch / Zoom / Pan X/Y,
     raycast Anchor). "VLM Prompt" asks the local VLM to write the Pass 2 prompt from the draft
     and the rotated 3D view.
  4. Play POSTs the camera parameters, the mesh Z-buffer depth and any prompt to
     /camera_adjust/resume; Skip sends skipped=true (switch_index=1).
  5. execute() unblocks and outputs (image, depth_map, camera_prompt, switch_index).
     After Play the scene stays cached ("Ready (Cached)"): "Render Angle" stores a one-shot
     angle via /camera_adjust/set_pending_angle and re-queues, so more angles need no new Pass 1.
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
from . import depth_utils
from . import vlm_utils
from . import mesh_utils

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
_last_draft_images: Dict[str, Any] = {}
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
        _last_draft_images.clear()



def _parse_angle_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a /resume or /set_pending_angle JSON payload into one canonical dict."""
    skipped = bool(data.get("skipped", data.get("skip", False)))
    horizontal = _clamp(data.get("horizontal", data.get("yaw", 0.0)), -180.0, 180.0)
    vertical = _clamp(data.get("vertical", data.get("pitch", 0.0)), -60.0, 60.0)
    zoom = _clamp(data.get("zoom", 0.0), -50.0, 50.0)
    pan_x = _clamp(data.get("pan_x", 0.0), -100.0, 100.0)
    pan_y = _clamp(data.get("pan_y", 0.0), -100.0, 100.0)
    anchor_x = _clamp(data.get("anchor_x", 0.5), 0.0, 1.0)
    anchor_y = _clamp(data.get("anchor_y", 0.5), 0.0, 1.0)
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
    depth_capture_b64 = data.get("depth_capture_b64")
    if depth_capture_b64 is not None and not isinstance(depth_capture_b64, str):
        depth_capture_b64 = None
    clay_b64 = data.get("clay_b64")
    if clay_b64 is not None and not isinstance(clay_b64, str):
        clay_b64 = None
    vlm_prompt_used = bool(data.get("vlm_prompt_used", False))
    if "prompt_edited" in data:
        prompt_edited = bool(data.get("prompt_edited", False))
    else:
        prompt_edited = custom_prompt_edited
    view_kind = data.get("view_kind")
    if not isinstance(view_kind, str):
        view_kind = ""
    return {
        "skipped": skipped,
        "horizontal": horizontal,
        "vertical": vertical,
        "zoom": zoom,
        "pan_x": pan_x,
        "pan_y": pan_y,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "custom_prompt_edited": custom_prompt_edited,
        "custom_prompt": custom_prompt,
        "draft_orientation": draft_orientation,
        "depth_capture_b64": depth_capture_b64,
        "clay_b64": clay_b64,
        "vlm_prompt_used": vlm_prompt_used,
        "prompt_edited": prompt_edited,
        "view_kind": view_kind,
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
                    # mesh_bytes is binary; the browser fetches it from /camera_adjust/mesh/{node_id}.
                    "last_scene": {k: v for k, v in last.items() if k != "mesh_bytes"} if last is not None else None,
                    "has_pending_angle": nid in _pending_angles,
                })
            payload = dict(state["payload"])
            payload["waiting"] = True
            return web.json_response(payload)




    @routes.get("/camera_adjust/mesh/{node_id}")
    async def _get_mesh(request):
        """Serve the binary CMSH low-poly mesh buffer (active pause, or cached scene after resume)."""
        node_id = str(request.match_info.get("node_id", ""))
        data = _lookup_mesh_bytes(node_id)
        if not data:
            return web.Response(status=404, text="Mesh not ready")
        return web.Response(
            body=data,
            content_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    @routes.post("/camera_adjust/vlm_prompt")
    async def _vlm_prompt(request):
        """Write a Pass 2 prompt with the local VLM from the Pass 1 draft + rotated 3D view.

        Explicit user action (the VLM Prompt button), so it also works when vlm_mode == "Off".
        """
        import asyncio

        try:
            data = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        try:
            node_id = str(data.get("node_id", ""))
            if not node_id:
                return web.json_response({"ok": False, "error": "Missing node_id"}, status=400)
            draft, meta = _lookup_draft_for_vlm(node_id)
            if draft is None:
                return web.json_response(
                    {"ok": False, "error": f"No Pass 1 draft cached for node id={node_id}. Run the workflow once first."},
                    status=404,
                )
            clay = _decode_view_image(data.get("clay_b64"))
            depth = _decode_view_image(data.get("depth_b64", data.get("depth_capture_b64")))
            if clay is not None:
                target, kind = clay, "3d_mesh"
            elif depth is not None:
                target = depth
                req_kind = data.get("view_kind")
                kind = req_kind if isinstance(req_kind, str) and req_kind.strip() and "mesh" not in req_kind else "depth"
            else:
                return web.json_response(
                    {"ok": False, "error": "No rotated 3D view received (clay_b64 / depth_b64 missing)."}, status=400
                )
            vlm_model = data.get("vlm_model")
            if not isinstance(vlm_model, str) or not vlm_model.strip():
                vlm_model = meta.get("vlm_model", vlm_utils.VLM_MODEL_AUTO)
            scene_prompt = data.get("scene_prompt")
            if not isinstance(scene_prompt, str):
                scene_prompt = meta.get("scene_prompt", "")
            result = await asyncio.to_thread(
                vlm_utils.generate_prompt_from_3d_view,
                draft,
                target,
                scene_prompt=scene_prompt,
                yaw=_to_float(data.get("yaw", data.get("horizontal", 0.0))),
                pitch=_to_float(data.get("pitch", data.get("vertical", 0.0))),
                zoom=_to_float(data.get("zoom", 0.0)),
                pan_x=_to_float(data.get("pan_x", 0.0)),
                pan_y=_to_float(data.get("pan_y", 0.0)),
                vlm_model=vlm_model,
                view_kind=kind,
                mode=meta.get("vlm_mode", vlm_utils.VLM_AUTO),
            )
            payload = {
                "ok": bool(result.get("ok")),
                "prompt": result.get("prompt", ""),
                "elapsed_s": result.get("elapsed_s", 0.0),
                "model": result.get("model", ""),
                "view_kind": result.get("view_kind", kind),
                "error": result.get("error", ""),
                "node_id": node_id,
            }
            return web.json_response(payload)
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/vlm_prompt error: %s", exc)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    _routes_registered = True
    logger.info(
        "[CameraAdjust] Registered /camera_adjust/resume, /camera_adjust/set_pending_angle, /camera_adjust/state, "
        "/camera_adjust/mesh/{node_id} and /camera_adjust/vlm_prompt routes."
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


_DEDUPE_STOPWORDS = frozenset({
    "the", "and", "with", "from", "into", "for", "its", "her", "his", "their",
    "side", "view", "are", "was", "rear", "back", "front", "far", "other",
    "opposite", "both", "showing", "exposing", "visible", "seen",
})


def _content_words(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(w) >= 3 and w not in _DEDUPE_STOPWORDS
    }


def dedupe_clause(base_text: str, extra_text: str) -> str:
    """Drop comma/semicolon clauses from extra_text whose words heavily overlap base_text."""
    extra = (extra_text or "").strip().rstrip(".,;")
    if not extra:
        return ""
    seen_words = _content_words(base_text)
    kept: List[str] = []
    dropped_any = False
    for raw in re.split(r"[,;]+", extra):
        clause = re.sub(r"\s+", " ", raw).strip()
        if not clause:
            continue
        c_words = _content_words(clause)
        if not c_words:
            dropped_any = True
            continue
        overlap = len(c_words & seen_words)
        ratio = overlap / float(len(c_words))
        if ratio >= 0.6 or (overlap >= 2 and ratio >= 0.5):
            dropped_any = True
            continue
        cleaned = re.sub(r"^(?:and|plus|with)\s+", "", clause, flags=re.IGNORECASE).strip()
        if cleaned:
            kept.append(cleaned)
            seen_words |= c_words
        else:
            dropped_any = True
    if not dropped_any:
        return extra
    return ", ".join(kept)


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
        side_new = dedupe_clause(front, side)
        details = f"{front} and {side_new}" if side_new else front
        return f"front three-quarter view from the {where} of the {subject}, showing {details}", False
    if a < 112.5:
        where = "right" if target_az > 0 else "left"
        if secondary:
            return f"full side profile view from the {where} of both the {subject} and {secondary}, showing {side}", False
        return f"full side profile view from the {where} of the {subject}, showing {side}", False
    # Rear views: zero pink-elephant negation of front_details and zero duplicate clauses.
    opp_new = dedupe_clause(rear, opposite) if opposite else ""
    if opp_new:
        opp_clause = f", exposing {opp_new}"
    elif secondary and dedupe_clause(rear, secondary):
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

    # Concise whole-scene orientation directive on large rotations (never repeats the full subject string)
    if scene_aware and is_reverse_angle:
        clauses[0] = f"{clauses[0]}, with reversed scene orientation and background perspective"
    elif scene_aware and h_abs >= 65.0 and secondary:
        clauses.append("rotating the entire scene and supporting objects together")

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
                clauses.append("raise to a steep overhead bird's-eye view")
            elif v_abs >= 22.0:
                clauses.append("raise to a high-angle view looking down")
            else:
                clauses.append("raise to a slightly higher angle")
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
            top_new = dedupe_clause(" ".join(clauses), top)
            if top_new:
                clauses.append(f"showing {top_new}")

    # Zoom / camera distance
    if z_abs >= ZOOM_CHANGE_THRESHOLD_PCT:
        if z > 0:
            if z_abs >= 25.0:
                clauses.append("zoom in close for a tight close-up shot")
            else:
                clauses.append("move the camera closer for a tighter medium close-up")
        else:
            if z_abs >= 25.0:
                clauses.append("pull far back to a wide establishing shot")
            else:
                clauses.append("pull back to a medium-wide shot")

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
            clauses.append("shift camera downward, placing subject higher in the frame")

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
        anchor_note = f", pivoting around {v_pos}-{h_pos}"

    style = _normalize_prompt_style(prompt_style)
    if is_reverse_angle and scene_aware and sp and _card_text(eff_card, "style_summary", ""):
        sp = dedupe_clause(action, sp)

    if style == "edit":
        if is_reverse_angle:
            keep = (
                "Keep the subject's identity, materials, lighting, and style "
                "while re-rendering the viewpoint and background."
            )
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Style details: {sp}" if sp else base
        elif h_abs >= LARGE_ORBIT_YAW_DEG:
            keep = (
                "Keep the subject's identity, materials, lighting, and style, "
                "re-rendering the 3D viewpoint from the new angle."
            )
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Scene details: {sp}" if sp else base
        else:
            keep = "Keep the exact same subject, environment, lighting, colors, and style from the reference image."
            base = f"{action}{anchor_note}. {keep}"
            merged = f"{base} Scene details: {sp}" if sp else base
    else:
        base = f"{action}{anchor_note}"
        merged = f"{base}. Preserve: {sp}" if sp else base
    return merged



PAUSE_POLL_SECONDS = 0.5


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _is_interrupt(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "InterruptProcessingException" or isinstance(
        exc, (KeyboardInterrupt, SystemExit, InterruptedError)
    )


def normalize_depth_mode(depth_mode: Any) -> str:
    """Map depth_mode to one of DEPTH_MODES; legacy "Off (2.5D Only)" becomes "Off"."""
    s = str(depth_mode or "").strip()
    low = s.lower()
    if low.startswith("off"):
        return "Off"
    if low.startswith("external"):
        return "External depth_map"
    return "Auto (Depth Anything V2 Small)"


def _report_download_progress(state: Dict[str, Any], done: int, total: int) -> None:
    """Emit camera_adjust.mesh_status while the Hunyuan3D-2 Turbo checkpoint downloads."""
    done = int(done or 0)
    total = int(total or 0)
    pct = int(done * 100 / total) if total > 0 else None
    label = f"Downloading Hunyuan3D-2 Turbo ({pct}%)..." if pct is not None else "Downloading Hunyuan3D-2 Turbo..."
    with _state_lock:
        state["payload"]["mesh_status"] = "downloading"
        state["payload"]["mesh_message"] = label
    _send_ws_event("camera_adjust.mesh_status", {
        "node_id": state.get("node_id"),
        "mesh_status": "downloading",
        "mesh_ready": False,
        "mesh_error": "",
        "mesh_message": label,
        "download_done": done,
        "download_total": total,
        "download_pct": pct,
    })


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
        if _is_interrupt(exc):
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


def _decode_view_image(data_url: Any):
    """Decode a browser data URL / base64 PNG or JPEG into an RGB PIL image (or None)."""
    if not _pil_available or not isinstance(data_url, str) or not data_url.strip():
        return None
    try:
        s = data_url.strip()
        if s.lower().startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        raw = base64.b64decode(s)
        img = PILImage.open(io.BytesIO(raw))
        img.load()
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = PILImage.new("RGBA", rgba.size, (0, 0, 0, 255))
            bg.alpha_composite(rgba)
            return bg.convert("RGB")
        return img.convert("RGB")
    except Exception as exc:
        logger.warning("[CameraAdjust] Could not decode VLM view image: %s", exc)
        return None


def _lookup_draft_for_vlm(node_id: str) -> Tuple[Any, Dict[str, Any]]:
    """Pass 1 draft + scene metadata for a node: active pause first, then cached last scene."""
    node_id = str(node_id)
    with _state_lock:
        state = _node_states.get(node_id)
        if state is not None and state.get("draft_image") is not None:
            return state.get("draft_image"), {
                "scene_prompt": state.get("scene_prompt", ""),
                "vlm_model": state.get("vlm_model", vlm_utils.VLM_MODEL_AUTO),
                "vlm_mode": state.get("vlm_mode", vlm_utils.VLM_AUTO),
            }
        draft = _last_draft_images.get(node_id)
        last = _last_scenes.get(node_id)
        meta = {
            "scene_prompt": (last or {}).get("scene_prompt", ""),
            "vlm_model": (last or {}).get("vlm_model", vlm_utils.VLM_MODEL_AUTO),
            "vlm_mode": (last or {}).get("vlm_mode", vlm_utils.VLM_AUTO),
        }
    return draft, meta


def _maybe_vlm_prompt_for_angle(
    node_id: str,
    result: Dict[str, Any],
    draft_image: Any,
    template_prompt: str,
    *,
    vlm_mode: str,
    vlm_model: str,
    scene_prompt: str,
    changed: bool,
    horizontal: float,
    vertical: float,
    zoom: float,
    pan_x: float,
    pan_y: float,
) -> str:
    """Use / auto-generate a VLM prompt written from the rotated 3D view, else keep the template."""
    custom_prompt = result.get("custom_prompt")
    vlm_used = bool(result.get("vlm_prompt_used", False))
    edited = bool(result.get("prompt_edited", False)) or bool(result.get("custom_prompt_edited", False))
    if vlm_used and not edited and isinstance(custom_prompt, str) and custom_prompt.strip():
        logger.info("[CameraAdjust] Node %s -> using VLM prompt written from the rotated 3D view.", node_id)
        return custom_prompt.strip()
    if vlm_utils.normalize_vlm_mode(vlm_mode) == vlm_utils.VLM_OFF:
        return template_prompt
    if not changed or vlm_used or edited:
        return template_prompt
    clay = _decode_view_image(result.get("clay_b64"))
    depth = _decode_view_image(result.get("depth_capture_b64")) if clay is None else None
    target = clay if clay is not None else depth
    if target is None:
        return template_prompt
    if clay is not None:
        kind = "3d_mesh"
    else:
        vk = str(result.get("view_kind") or "")
        kind = vk if vk and "mesh" not in vk else "depth"
    try:
        res = vlm_utils.generate_prompt_from_3d_view(
            draft_image,
            target,
            scene_prompt=scene_prompt,
            yaw=horizontal,
            pitch=vertical,
            zoom=zoom,
            pan_x=pan_x,
            pan_y=pan_y,
            vlm_model=vlm_model,
            view_kind=kind,
            mode=vlm_mode,
        )
    except BaseException as exc:  # noqa: BLE001
        if _is_interrupt(exc):
            raise
        logger.warning("[CameraAdjust] Node %s auto VLM prompt failed (%s); using template prompt.", node_id, exc)
        return template_prompt
    if res.get("ok") and isinstance(res.get("prompt"), str) and res["prompt"].strip():
        logger.info(
            "[CameraAdjust] Node %s -> auto VLM prompt from %s view in %.2fs (%s)",
            node_id, kind, float(res.get("elapsed_s", 0.0) or 0.0), res.get("model", "?"),
        )
        return res["prompt"].strip()
    logger.warning(
        "[CameraAdjust] Node %s auto VLM prompt unavailable (%s); using template prompt.",
        node_id, res.get("error", "unknown"),
    )
    return template_prompt


def _lookup_mesh_bytes(node_id: str) -> Optional[bytes]:
    """Mesh bytes for a node: from the active paused state, else from the cached last scene."""
    node_id = str(node_id)
    with _state_lock:
        state = _node_states.get(node_id)
        data = state.get("mesh_bytes") if state is not None else None
        if not data:
            last = _last_scenes.get(node_id)
            data = last.get("mesh_bytes") if last is not None else None
        if not data:
            # Multi-tab workflows can share node ids; fall back to any cached scene with a mesh
            # matching this node's last image hash if available.
            last = _last_scenes.get(node_id)
            sha = last.get("image_sha256") if last is not None else None
            if sha:
                for entry in _scene_cache.values():
                    if entry.get("image_sha256") == sha and entry.get("mesh_bytes"):
                        data = entry.get("mesh_bytes")
                        break
    return data


def _mesh_input_digest(mesh: Any) -> str:
    if mesh is None:
        return ""
    try:
        v = getattr(mesh, "vertices", None)
        f = getattr(mesh, "faces", None)
        if isinstance(mesh, dict):
            v, f = mesh.get("vertices"), mesh.get("faces")
        h = hashlib.sha256()
        for t in (v, f):
            if t is None:
                continue
            arr = t.detach().cpu().contiguous().numpy() if hasattr(t, "detach") else np.asarray(t)
            h.update(str(arr.shape).encode("ascii"))
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()
    except Exception:
        return str(id(mesh))


def _run_mesh_build(state: Dict[str, Any]) -> None:
    """Build (or convert) the low-poly mesh once on the execution thread when a pause starts."""
    node_id = state["node_id"]
    payload = state["payload"]
    t0 = time.perf_counter()
    try:
        mesh_input = state.get("mesh_input")
        if mesh_input is not None:
            data, meta = mesh_utils.convert_comfy_mesh_to_cmsh(mesh_input)
        else:
            res = mesh_utils.predict_lowpoly_mesh(
                state["draft_image"], progress_cb=lambda done, total: _report_download_progress(state, done, total)
            )
            data, meta = res["mesh_bytes"], dict(res["mesh_meta"])
        elapsed = round(time.perf_counter() - t0, 2)
        meta = dict(meta)
        meta.update({
            "has_mesh": True,
            "mesh_ready": True,
            "mesh_status": "ready",
            "mesh_error": "",
            "mesh_elapsed": elapsed,
        })
        with _state_lock:
            state["mesh_bytes"] = data
            state["mesh_meta"] = dict(meta)
            payload.update(meta)
            if node_id in _last_scenes:
                _last_scenes[node_id]["mesh_bytes"] = data
                _last_scenes[node_id]["mesh_meta"] = dict(meta)
                _last_scenes[node_id]["has_mesh"] = True
        _scene_cache_update(state.get("cache_key"), mesh_bytes=data, mesh_meta=dict(meta), image_sha256=state.get("image_sha256"))
        _send_ws_event("camera_adjust.mesh_status", {"node_id": node_id, **meta, "elapsed": elapsed})
    except BaseException as exc:  # noqa: BLE001
        if _is_interrupt(exc):
            raise
        err_msg = f"{type(exc).__name__}: {exc}"
        elapsed = round(time.perf_counter() - t0, 2)
        logger.exception("[CameraAdjust] Low-poly 3D mesh failed on node %s — keeping the draft depth_map: %s", node_id, err_msg)
        meta = {
            "has_mesh": False,
            "mesh_ready": False,
            "mesh_status": "error",
            "mesh_error": err_msg,
            "mesh_elapsed": elapsed,
        }
        with _state_lock:
            state["mesh_bytes"] = None
            state["mesh_meta"] = dict(meta)
            payload.update(meta)
        _send_ws_event("camera_adjust.mesh_status", {"node_id": node_id, **meta, "elapsed": elapsed})




def _wait_for_user(state: Dict[str, Any]) -> Dict[str, Any]:
    """Pause loop on the execution thread.

    Builds the 3D mesh and runs the one-shot VLM draft analysis first (after the widget opened),
    then wakes every PAUSE_POLL_SECONDS to honour ComfyUI Cancel and Play/Skip.
    """
    wake: threading.Event = state["wake_event"]
    if state.get("mesh_pending"):
        state["mesh_pending"] = False
        _raise_if_interrupted()
        if not state.get("resumed"):
            with _state_lock:
                state["payload"]["mesh_status"] = "loading"
            _send_ws_event("camera_adjust.mesh_status", {
                "node_id": state["node_id"], "mesh_status": "loading", "mesh_ready": False,
                "mesh_meta": None, "mesh_error": "", "elapsed": 0.0,
            })
            _run_mesh_build(state)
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
    return state.get("result") or {}




# ---------------------------------------------------------------------------
# ComfyUI Node Class
# ---------------------------------------------------------------------------
class InteractiveCameraAdjust:
    """Interactive camera-angle adjustment node: 3D mesh (Hunyuan3D-2 Turbo) viewport + Z-buffer depth + VLM prompt."""

    PAUSE_MODES = ["Always Pause", "Bypass (Pass Through)"]
    DEPTH_MODES = [
        "Auto (Depth Anything V2 Small)",
        "External depth_map",
        "Off",
    ]
    PROMPT_STYLES = [
        "Universal Edit (Preserve Scene)",
        "Camera Only (Short)",
    ]
    VLM_MODES = list(vlm_utils.VLM_MODES)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pause_mode": (cls.PAUSE_MODES, {"default": "Always Pause"}),
                "depth_mode": (
                    cls.DEPTH_MODES,
                    {
                        "default": "Auto (Depth Anything V2 Small)",
                        "tooltip": "Depth map of the unchanged draft, returned on depth_map when the camera is not moved (or on Skip). Moved angles export the rotated 3D mesh Z-buffer depth instead.",
                    },
                ),
                "prompt_style": (cls.PROMPT_STYLES, {"default": "Universal Edit (Preserve Scene)"}),
                "vlm_mode": (
                    cls.VLM_MODES,
                    {
                        "default": vlm_utils.VLM_AUTO,
                        "tooltip": "Auto (On): analyze the draft once (subject + orientation) and let the local VLM rewrite the prompt from the rotated 3D view on Play / Render Angle. Off: template prompt only (the VLM Prompt button still works).",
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
                "vlm_model": (
                    vlm_utils.list_available_vlm_models(),
                    {
                        "default": vlm_utils.VLM_MODEL_AUTO,
                        "tooltip": "VLM used for draft analysis and VLM Prompt: Auto, built-in Qwen2.5-VL-3B-Instruct (transformers), or any local HuggingFace VLM / GGUF + mmproj pair recursively discovered under models/LLM/.",
                    },
                ),
                "mesh": (
                    "MESH",
                    {
                        "tooltip": "Optional external 3D mesh (e.g. from Hunyuan3D nodes). When connected it is used as the viewport/depth mesh instead of generating one.",
                    },
                ),
            },
            "hidden": {
                "node_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "depth_map", "camera_prompt", "switch_index")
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

    @classmethod
    def VALIDATE_INPUTS(cls, vlm_mode=None, vlm_model=None, depth_mode=None, **kwargs):
        # Forgiving on purpose: older saved workflows may carry legacy combo values such as
        # "Auto (Fastest Local QwenVL)", "Prefer 9B (Higher Accuracy)" or "Off (2.5D Only)",
        # or a vlm_model / mesh_model that is no longer listed. They are normalized at runtime.
        return True

    def execute(
        self,
        image: torch.Tensor,
        pause_mode: str = "Always Pause",
        depth_mode: str = "Auto (Depth Anything V2 Small)",
        prompt_style: str = "Universal Edit (Preserve Scene)",
        vlm_mode: str = vlm_utils.VLM_AUTO,
        depth_map: Optional[torch.Tensor] = None,
        scene_prompt: str = "",
        vlm_model: str = vlm_utils.VLM_MODEL_AUTO,
        mesh=None,
        node_id: str = "0",
        **legacy_kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, str, int]:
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
            return (image, zero_depth, sp_clean, 1)

        depth_mode = normalize_depth_mode(depth_mode)
        vlm_norm = vlm_utils.normalize_vlm_mode(vlm_mode)
        vlm_model_str = str(vlm_model or vlm_utils.VLM_MODEL_AUTO)

        image_sha256 = _compute_image_sha256(image)
        cache_key = (image_sha256, depth_mode, vlm_norm, vlm_model_str, scene_prompt)
        if mesh is not None:
            cache_key = cache_key + ("mesh:" + _mesh_input_digest(mesh),)
        cached = _scene_cache_get(cache_key)

        # Resolve draft depth map (0.0s from LRU cache on same Pass 1 image)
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
            cached_mesh_bytes = cached.get("mesh_bytes") if cached else None
            cached_mesh_meta = cached.get("mesh_meta") if cached_mesh_bytes else None
            with _state_lock:
                _last_draft_images[node_id] = image
                _last_scenes[node_id] = {
                    "image_sha256": image_sha256,
                    "width": target_w,
                    "height": target_h,
                    "has_depth": has_depth,
                    "depth_source": depth_source,
                    "scene_card": cached_card,
                    "vlm_status": cached_vlm_status,
                    "prompt_style": prompt_style,
                    "scene_prompt": scene_prompt,
                    "vlm_mode": vlm_norm,
                    "vlm_model": vlm_model_str,
                    "has_mesh": bool(cached_mesh_bytes),
                    "mesh_bytes": cached_mesh_bytes,
                    "mesh_meta": dict(cached_mesh_meta) if cached_mesh_meta else None,
                }
            logger.info(
                "[CameraAdjust] Node %s consuming one-shot pending angle (no pause, cache_hit=%s, yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%)",
                node_id, cached is not None, pending_result["horizontal"], pending_result["vertical"], pending_result["zoom"],
            )
            state = {"scene_card": cached_card}
            result = pending_result
            _send_ws_event("camera_adjust.replayed", {"node_id": node_id, "cache_hit": cached is not None})
        else:
            result = None

        if result is None:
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
                "scene_card": None,
                "vlm_mode": vlm_norm,
                "vlm_status": "pending" if vlm_norm != vlm_utils.VLM_OFF else "off",
                "has_mesh": False,
                "mesh_ready": False,
                "mesh_status": "pending",
                "mesh_error": "",
                "mesh_vertex_count": 0,
                "mesh_face_count": 0,
            }

            cached_has_vlm = cached is not None and cached.get("vlm_status") in ("ready", "unavailable", "off")
            cached_vlm_status = cached.get("vlm_status", "off") if cached_has_vlm else ("pending" if vlm_norm != vlm_utils.VLM_OFF else "off")
            cached_card = cached.get("scene_card") if cached_has_vlm else None
            cached_mesh_bytes = cached.get("mesh_bytes") if cached else None
            cached_mesh_meta = cached.get("mesh_meta") if cached_mesh_bytes else None
            if cached_mesh_meta:
                payload.update(cached_mesh_meta)
                payload.update({"has_mesh": True, "mesh_ready": True, "mesh_status": "ready", "mesh_error": ""})
                logger.info("[CameraAdjust] Node %s cache HIT for low-poly mesh (%d verts)", node_id, int(cached_mesh_meta.get("mesh_vertex_count", 0)))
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
                "draft_image": image,
                "depth_mode": depth_mode,
                "cache_key": cache_key,
                "scene_card": cached_card,
                "draft_orientation": None,
                "vlm_mode": vlm_norm,
                "vlm_model": vlm_model_str,
                "vlm_status": cached_vlm_status,
                "vlm_pending": (vlm_norm != vlm_utils.VLM_OFF) and not cached_has_vlm,
                "mesh_input": mesh,
                "mesh_pending": cached_mesh_bytes is None,
                "mesh_bytes": cached_mesh_bytes,
                "mesh_meta": dict(cached_mesh_meta) if cached_mesh_meta else None,
                "image_sha256": image_sha256,
            }

            with _state_lock:
                _node_states[node_id] = state
                _last_draft_images[node_id] = image
                _last_scenes[node_id] = {
                    "image_sha256": image_sha256,
                    "width": target_w,
                    "height": target_h,
                    "has_depth": has_depth,
                    "depth_source": depth_source,
                    "scene_card": cached_card,
                    "vlm_status": cached_vlm_status,
                    "prompt_style": prompt_style,
                    "scene_prompt": scene_prompt,
                    "vlm_mode": vlm_norm,
                    "vlm_model": vlm_model_str,
                    "has_mesh": bool(cached_mesh_bytes),
                    "mesh_bytes": cached_mesh_bytes,
                    "mesh_meta": dict(cached_mesh_meta) if cached_mesh_meta else None,
                }

            logger.info(
                "[CameraAdjust] Node %s waiting for user input (depth=%s, %dx%d)…",
                node_id, depth_source, target_w, target_h,
            )
            # Open the widget immediately: the mesh is built while the user looks at the draft.
            _send_ws_event("camera_adjust.waiting", payload)

            try:
                result = _wait_for_user(state)
            finally:
                with _state_lock:
                    if node_id in _last_scenes:
                        _last_scenes[node_id]["scene_card"] = state.get("scene_card")
                        _last_scenes[node_id]["vlm_status"] = state.get("vlm_status", "off")
                        if state.get("mesh_bytes"):
                            # Keep mesh bytes for /camera_adjust/mesh after resume (Render Angle / cached mode).
                            _last_scenes[node_id]["mesh_bytes"] = state.get("mesh_bytes")
                            _last_scenes[node_id]["mesh_meta"] = state.get("mesh_meta")
                            _last_scenes[node_id]["has_mesh"] = True
                    state["mesh_bytes"] = None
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
        custom_prompt_edited = bool(result.get("custom_prompt_edited", False))
        custom_prompt = result.get("custom_prompt")
        draft_orientation = result.get("draft_orientation")

        if skipped:
            logger.info("[CameraAdjust] Node %s -> skipped (switch_index=1).", node_id)
            return (image, depth_out, sp_clean, 1)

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

        if has_manual_override:
            camera_prompt = custom_prompt.strip()
        elif not changed:
            logger.info("[CameraAdjust] Node %s -> neutral angle (switch_index=1).", node_id)
            return (image, depth_out, sp_clean, 1)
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

        if not has_manual_override and changed:
            camera_prompt = _maybe_vlm_prompt_for_angle(
                node_id,
                result,
                image,
                camera_prompt,
                vlm_mode=vlm_norm,
                vlm_model=vlm_model_str,
                scene_prompt=scene_prompt,
                changed=changed,
                horizontal=horizontal,
                vertical=vertical,
                zoom=zoom,
                pan_x=pan_x,
                pan_y=pan_y,
            )

        depth_capture_b64 = result.get("depth_capture_b64")
        if changed and depth_capture_b64:
            rotated_depth = mesh_utils.decode_mesh_depth_b64(depth_capture_b64, target_w, target_h)
            if rotated_depth is not None:
                depth_out = rotated_depth
                logger.info(
                    "[CameraAdjust] Node %s -> using rotated low-poly mesh Z-buffer depth_map (%dx%d)",
                    node_id, target_w, target_h,
                )

        logger.info(
            "[CameraAdjust] Node %s -> yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, pan=(%.0f%%,%.0f%%), manual=%s, switch_index=2, prompt='%s'",
            node_id, horizontal, vertical, zoom, pan_x, pan_y, has_manual_override, camera_prompt,
        )
        return (image, depth_out, camera_prompt, 2)


NODE_CLASS_MAPPINGS = {
    "InteractiveCameraAdjust": InteractiveCameraAdjust,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InteractiveCameraAdjust": "Interactive 3D Camera Adjust",
}
