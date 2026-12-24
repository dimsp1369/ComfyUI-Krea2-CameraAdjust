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
import io
import logging
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .depth_utils import resolve_depth_map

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
# Per-node waiting state & idempotent route registration
# ---------------------------------------------------------------------------
_node_states: Dict[str, Dict[str, Any]] = {}
_state_lock = threading.Lock()
_routes_registered = False

# Thresholds matching build_camera_prompt photographic bins
YAW_CHANGE_THRESHOLD_DEG = 10.0
PITCH_CHANGE_THRESHOLD_DEG = 8.0
ZOOM_CHANGE_THRESHOLD_PCT = 8.0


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

            skipped = bool(data.get("skipped", False))
            horizontal = _clamp(data.get("horizontal", 0.0), -180.0, 180.0)
            vertical = _clamp(data.get("vertical", 0.0), -60.0, 60.0)
            zoom = _clamp(data.get("zoom", 0.0), -50.0, 50.0)
            anchor_x = _clamp(data.get("anchor_x", 0.5), 0.0, 1.0)
            anchor_y = _clamp(data.get("anchor_y", 0.5), 0.0, 1.0)
            preview_b64 = data.get("preview_b64")
            if preview_b64 is not None and not isinstance(preview_b64, str):
                preview_b64 = None
            custom_prompt_edited = bool(data.get("custom_prompt_edited", False))
            custom_prompt = data.get("custom_prompt")
            if custom_prompt is not None and not isinstance(custom_prompt, str):
                custom_prompt = None

            with _state_lock:
                state = _node_states.get(node_id)
                if state is None:
                    return web.json_response(
                        {"status": "error", "message": f"No waiting node id={node_id}"},
                        status=404,
                    )
                state["result"] = {
                    "skipped": skipped,
                    "horizontal": horizontal,
                    "vertical": vertical,
                    "zoom": zoom,
                    "anchor_x": anchor_x,
                    "anchor_y": anchor_y,
                    "preview_b64": preview_b64,
                    "custom_prompt_edited": custom_prompt_edited,
                    "custom_prompt": custom_prompt,
                }
                state["event"].set()

            logger.info(
                "[CameraAdjust] Resumed node %s (skipped=%s, yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, custom_edit=%s)",
                node_id, skipped, horizontal, vertical, zoom, custom_prompt_edited,
            )
            return web.json_response({"status": "ok"})
        except Exception as exc:
            logger.exception("[CameraAdjust] /camera_adjust/resume error: %s", exc)
            return web.json_response({"status": "error", "message": str(exc)}, status=500)

    @routes.get("/camera_adjust/state")
    async def _state(request):
        node_id = request.query.get("node_id")
        with _state_lock:
            if not node_id:
                return web.json_response({
                    "waiting_nodes": list(_node_states.keys()),
                })
            state = _node_states.get(str(node_id))
            if state is None:
                return web.json_response({"waiting": False, "node_id": str(node_id)})
            payload = dict(state["payload"])
            payload["waiting"] = True
            return web.json_response(payload)

    _routes_registered = True
    logger.info("[CameraAdjust] Registered /camera_adjust/resume and /camera_adjust/state routes.")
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


def build_camera_prompt(
    horizontal: float,
    vertical: float,
    zoom: float = 0.0,
    anchor_x: float = 0.5,
    anchor_y: float = 0.5,
    prompt_style: str = "Universal Edit (Preserve Scene)",
    scene_prompt: str = "",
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
    sp = (scene_prompt or "").strip()

    clauses = []

    # Horizontal orbit (yaw) — relative to current viewpoint, zero raw degrees
    if h_abs >= YAW_CHANGE_THRESHOLD_DEG:
        side = "right" if h > 0 else "left"
        if h_abs >= 155.0:
            clauses.append(
                "move the camera to the opposite side of the scene, looking back from behind the current viewpoint"
            )
        elif h_abs >= 115.0:
            clauses.append(
                f"orbit the camera far around to the {side} and behind the current viewpoint, looking back toward the scene"
            )
        elif h_abs >= 70.0:
            clauses.append(
                f"orbit the camera a quarter turn to the {side} around the subject"
            )
        elif h_abs >= 35.0:
            clauses.append(
                f"move the camera to the {side} around the scene for a more angled viewpoint"
            )
        else:
            clauses.append(
                f"move the camera slightly to the {side} around the scene"
            )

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

    # Neutral camera -> return original scene prompt as-is (or "")
    if not clauses:
        return sp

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
        base = (
            f"{action}{anchor_note}. "
            "Keep the exact same subject, environment, lighting, colors, and visual style from the reference image."
        )
        return f"{base} Preserve these scene details: {sp}" if sp else base

    base = f"{action}{anchor_note}"
    return f"{base}. Preserve: {sp}" if sp else base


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

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "pause_mode": (cls.PAUSE_MODES, {"default": "Always Pause"}),
                "depth_mode": (cls.DEPTH_MODES, {"default": "Auto (Depth Anything V2 Small)"}),
                "prompt_style": (cls.PROMPT_STYLES, {"default": "Universal Edit (Preserve Scene)"}),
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
            },
            "hidden": {
                "node_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING", "INT")
    RETURN_NAMES = ("image", "preview_image", "depth_map", "camera_prompt", "switch_index")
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
        depth_map: Optional[torch.Tensor] = None,
        scene_prompt: str = "",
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

        # Resolve depth map (Auto / External / Off with graceful 2.5D fallback)
        resolved_depth, depth_source = resolve_depth_map(
            image=image,
            depth_mode=depth_mode,
            external_depth=depth_map,
        )
        has_depth = resolved_depth is not None
        depth_out = resolved_depth if has_depth else zero_depth

        # Prepare frontend payloads
        preview_data_uri = _tensor_to_b64(image, max_px=800)
        depth_data_uri = _depth_to_b64(resolved_depth, max_px=512) if has_depth else ""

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
        }

        event = threading.Event()
        state: Dict[str, Any] = {
            "event": event,
            "payload": payload,
            "result": None,
        }

        with _state_lock:
            _node_states[node_id] = state

        logger.info(
            "[CameraAdjust] Node %s waiting for user input (depth=%s, %dx%d)…",
            node_id, depth_source, target_w, target_h,
        )
        _send_ws_event("camera_adjust.waiting", payload)

        try:
            while not event.wait(timeout=0.1):
                _raise_if_interrupted()
            result = state.get("result") or {}
        finally:
            with _state_lock:
                if _node_states.get(node_id) is state:
                    _node_states.pop(node_id, None)
            _send_ws_event("camera_adjust.resumed", {"node_id": node_id})

        skipped = bool(result.get("skipped", False))
        horizontal = _clamp(result.get("horizontal", 0.0), -180.0, 180.0)
        vertical = _clamp(result.get("vertical", 0.0), -60.0, 60.0)
        zoom = _clamp(result.get("zoom", 0.0), -50.0, 50.0)
        anchor_x = _clamp(result.get("anchor_x", 0.5), 0.0, 1.0)
        anchor_y = _clamp(result.get("anchor_y", 0.5), 0.0, 1.0)
        preview_b64 = result.get("preview_b64")
        custom_prompt_edited = bool(result.get("custom_prompt_edited", False))
        custom_prompt = result.get("custom_prompt")

        if skipped:
            logger.info("[CameraAdjust] Node %s -> skipped (switch_index=1).", node_id)
            return (image, image, depth_out, sp_clean, 1)

        has_manual_override = (
            custom_prompt_edited
            and isinstance(custom_prompt, str)
            and bool(custom_prompt.strip())
        )

        changed = (
            abs(horizontal) >= YAW_CHANGE_THRESHOLD_DEG
            or abs(vertical) >= PITCH_CHANGE_THRESHOLD_DEG
            or abs(zoom) >= ZOOM_CHANGE_THRESHOLD_PCT
        )

        if has_manual_override:
            camera_prompt = custom_prompt.strip()
        elif not changed:
            logger.info(
                "[CameraAdjust] Node %s -> neutral angle (switch_index=1).",
                node_id,
            )
            return (image, image, depth_out, sp_clean, 1)
        else:
            camera_prompt = build_camera_prompt(
                horizontal=horizontal,
                vertical=vertical,
                zoom=zoom,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
                prompt_style=prompt_style,
                scene_prompt=scene_prompt,
            )

        preview_out = _b64_to_tensor(preview_b64, target_h, target_w) if preview_b64 else None
        if preview_out is None:
            preview_out = image

        logger.info(
            "[CameraAdjust] Node %s -> yaw=%.1f°, pitch=%.1f°, zoom=%.0f%%, manual=%s, switch_index=2, prompt='%s'",
            node_id, horizontal, vertical, zoom, has_manual_override, camera_prompt,
        )
        return (image, preview_out, depth_out, camera_prompt, 2)


NODE_CLASS_MAPPINGS = {
    "InteractiveCameraAdjust": InteractiveCameraAdjust,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InteractiveCameraAdjust": "Interactive Camera Adjust",
}
