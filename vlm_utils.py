"""One-shot local VLM draft viewpoint analyzer for Option 3.

At the start of a pause, a small local vision-language model (Qwen3.5 GGUF + mmproj via
llama-cpp-python's MTMD chat handlers) looks at the Pass 1 draft ONCE and returns a tiny
"scene card" with the main subject, its orientation in the draft and short descriptions
of its front / rear / side / top details.

The card lets the camera prompt describe the *resulting view of the subject* ("rear
three-quarter view from behind and to the left ... showing rear bumper, taillights")
instead of a blind relative move ("orbit a quarter turn to the left").

The VLM is loaded, queried and fully unloaded again right away so Krea 2 keeps the full
VRAM for the live previews and Pass 2. Everything degrades gracefully: if llama_cpp, the
GGUF files or the JSON answer are missing, the analyzer returns None and the node keeps
the relative Option 3 prompts.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ComfyUI-CameraAdjust.vlm")

VLM_AUTO = "Auto (Fastest Local QwenVL)"
VLM_PREFER_9B = "Prefer 9B (Higher Accuracy)"
VLM_OFF = "Off"
VLM_MODES = [VLM_AUTO, VLM_PREFER_9B, VLM_OFF]

RELATIVE_ORIENTATION = "relative"

# Image-space orientation of the main subject in the draft -> azimuth in degrees.
# Sign convention: negative = the subject's front points toward the RIGHT side of the
# image, positive = toward the LEFT side. Camera yaw uses the widget convention:
# positive yaw = camera moves RIGHT around the scene.
ORIENTATION_AZIMUTH: Dict[str, float] = {
    "facing_camera": 0.0,
    "front_angled_right": -45.0,
    "front_angled_left": 45.0,
    "profile_facing_right": -90.0,
    "profile_facing_left": 90.0,
    "rear_angled_right": -135.0,
    "rear_angled_left": 135.0,
    "facing_away": 180.0,
}
ORIENTATIONS = list(ORIENTATION_AZIMUTH.keys())

VLM_IMAGE_MAX_PX = 384
VLM_N_CTX = 2048
VLM_MAX_TOKENS = 620


def normalize_vlm_mode(mode: Any) -> str:
    s = str(mode or "").strip().lower()
    if s in ("off", "disabled", "none", "relative", "relative (no vlm)"):
        return VLM_OFF
    if "9b" in s or "accuracy" in s:
        return VLM_PREFER_9B
    return VLM_AUTO


def normalize_orientation(value: Any) -> Optional[str]:
    """Return a canonical orientation label, RELATIVE_ORIENTATION, or None if unknown."""
    if value is None:
        return None
    s = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    if s in ("", "relative", "relative_(no_vlm)", "none", "no_vlm", "off"):
        return RELATIVE_ORIENTATION
    if s in ORIENTATION_AZIMUTH:
        return s
    aliases = {
        "front": "facing_camera",
        "front_view": "facing_camera",
        "facing_forward": "facing_camera",
        "front_right": "front_angled_right",
        "front_three_quarter_right": "front_angled_right",
        "front_left": "front_angled_left",
        "front_three_quarter_left": "front_angled_left",
        "side_facing_right": "profile_facing_right",
        "profile_right": "profile_facing_right",
        "side_facing_left": "profile_facing_left",
        "profile_left": "profile_facing_left",
        "rear_right": "rear_angled_right",
        "rear_three_quarter_right": "rear_angled_right",
        "rear_left": "rear_angled_left",
        "rear_three_quarter_left": "rear_angled_left",
        "rear": "facing_away",
        "back": "facing_away",
        "from_behind": "facing_away",
    }
    return aliases.get(s)


# ---------------------------------------------------------------------------
# GGUF + mmproj discovery
# ---------------------------------------------------------------------------
_QUANT_SUFFIX_RE = re.compile(
    r"[\._-](?:i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32|fp16|fp32|mxfp4(?:_moe)?)$", re.IGNORECASE
)
_SIZE_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)


def _default_llm_root() -> Optional[str]:
    try:
        import folder_paths  # type: ignore

        base = getattr(folder_paths, "models_dir", None)
        if base:
            return os.path.join(base, "LLM", "GGUF")
    except Exception:
        pass
    return None


def _is_mmproj(path: str) -> bool:
    return "mmproj" in os.path.basename(path).lower()


def family_key(path: str) -> str:
    """Model family name without extension, quant suffix and mmproj marker (lowercase)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    low = stem.lower()
    if low.startswith("mmproj"):
        stem = re.sub(r"^mmproj[\._-]?", "", stem, flags=re.IGNORECASE)
    else:
        idx = low.find(".mmproj")
        if idx < 0:
            idx = low.find("mmproj")
        if idx >= 0:
            stem = stem[:idx]
    prev = None
    while prev != stem:
        prev = stem
        stem = _QUANT_SUFFIX_RE.sub("", stem)
    return stem.strip("._- ").lower()


def model_size_b(path: str) -> float:
    """Parameter count in billions parsed from the file / folder name (e.g. '4B' -> 4.0)."""
    for part in (os.path.basename(path), os.path.basename(os.path.dirname(path))):
        matches = _SIZE_RE.findall(part)
        if matches:
            try:
                return float(matches[-1])
            except ValueError:
                continue
    return 0.0


def _list_gguf(root: str) -> List[str]:
    found: List[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith(".gguf"):
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def _norm_dir(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _match_mmproj(model: str, mmprojs: List[str]) -> Optional[str]:
    """Find the mmproj for a model: same folder first, then family-name match anywhere under the root."""
    if not mmprojs:
        return None
    fam = family_key(model)
    mdir = _norm_dir(os.path.dirname(model))
    parent = _norm_dir(os.path.dirname(os.path.dirname(model)))

    same_dir = [m for m in mmprojs if _norm_dir(os.path.dirname(m)) == mdir]
    if same_dir:
        exact = [m for m in same_dir if family_key(m) == fam]
        if exact:
            return exact[0]
        if len(same_dir) == 1:
            return same_dir[0]

        def common(m: str) -> int:
            a, b = family_key(m), fam
            n = 0
            while n < min(len(a), len(b)) and a[n] == b[n]:
                n += 1
            return n

        best = max(same_dir, key=common)
        if common(best) >= 4:
            return best

    if not fam:
        return None
    family_matches = [m for m in mmprojs if family_key(m) == fam]
    if not family_matches:
        family_matches = [
            m for m in mmprojs
            if family_key(m) and (family_key(m).startswith(fam) or fam.startswith(family_key(m)))
        ]
    if not family_matches:
        return None

    def rank(m: str) -> Tuple[int, int, str]:
        d = _norm_dir(os.path.dirname(m))
        near = 0 if d == parent else (1 if _norm_dir(os.path.dirname(d)) == parent else 2)
        return (near, len(m), m)

    return sorted(family_matches, key=rank)[0]


def discover_vlm_pairs(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Discover local VLM (GGUF model + mmproj) pairs under <models>/LLM/GGUF.

    Returns [{"name", "model", "mmproj", "size_b"}] sorted fastest-first
    (3-5B models, then smaller ones, then up to 10B, then unknown size, then larger).
    """
    root = root or _default_llm_root()
    if not root or not os.path.isdir(root):
        return []
    files = _list_gguf(root)
    mmprojs = [f for f in files if _is_mmproj(f)]
    models = [f for f in files if not _is_mmproj(f)]
    pairs: List[Dict[str, Any]] = []
    for m in models:
        mm = _match_mmproj(m, mmprojs)
        if not mm:
            continue
        pairs.append({
            "name": os.path.splitext(os.path.basename(m))[0],
            "model": m,
            "mmproj": mm,
            "size_b": model_size_b(m),
        })

    def auto_rank(p: Dict[str, Any]) -> Tuple[int, float, str]:
        s = float(p.get("size_b") or 0.0)
        if 3.0 <= s <= 5.0:
            band = 0
        elif 0.0 < s < 3.0:
            band = 1
        elif 5.0 < s <= 10.0:
            band = 2
        elif s <= 0.0:
            band = 3
        else:
            band = 4
        return (band, s if band != 1 else -s, p["name"].lower())

    pairs.sort(key=auto_rank)
    return pairs


def select_vlm_pair(pairs: List[Dict[str, Any]], mode: str) -> Optional[Dict[str, Any]]:
    if not pairs:
        return None
    mode = normalize_vlm_mode(mode)
    if mode == VLM_OFF:
        return None
    if mode == VLM_PREFER_9B:
        sized = [p for p in pairs if float(p.get("size_b") or 0.0) > 0.0]
        if sized:
            return min(sized, key=lambda p: (abs(float(p["size_b"]) - 9.0), -float(p["size_b"])))
    return pairs[0]


# ---------------------------------------------------------------------------
# Prompt + JSON parsing
# ---------------------------------------------------------------------------
VLM_SYSTEM_PROMPT = (
    "You are a precise 3D visual analyst for a camera-orbit tool that moves a virtual camera "
    "around the ENTIRE 3D scene (main subject, vehicles/supporting objects, and environment). "
    "Describe the main subject, supporting objects, viewpoint orientation, opposite-side rear view, "
    "spatial background layout, and a viewpoint-neutral style summary. "
    "Answer with ONLY one JSON object and nothing else."
)

VLM_USER_PROMPT = """Analyze the entire 3D scene in this image and return ONLY this JSON object:
{
  "subject": "<short concrete noun phrase of the main subject, e.g. 'cyberpunk woman' or 'vintage red sports car'>",
  "draft_orientation": "<one label from the list below>",
  "secondary_objects": "<main supporting vehicle/object/structure interacting with the subject, or empty string if none>",
  "front_details": "<4-8 words: what is visible from the FRONT of the subject>",
  "rear_details": "<4-8 words: ONLY what is genuinely visible from BEHIND the subject (back of head, hair, shoulders, jacket, boots, rear bumper, taillights) — NEVER mention eyes, face, smirk, or front-only details>",
  "side_details": "<4-8 words: what is visible from the SIDE profile>",
  "top_details": "<4-8 words: what is visible from ABOVE>",
  "opposite_side": "<8-18 words: what is visible when the camera orbits 180° to the FAR/OPPOSITE side of BOTH the subject and any supporting object/vehicle — NEVER mention eyes, face, expressions, smirk, or front-only details>",
  "background_layout": "<8-16 words: spatial description of what sits behind vs in front of / around the subject in the draft, so opposite-side orbits can reverse left/right and foreground/background>",
  "style_summary": "<12-30 words: concise VIEWPOINT-NEUTRAL summary of subject identity (hair color/cut, outfit, materials), supporting object design, lighting, color palette, and environment atmosphere — NEVER include facial expressions (eyes, smirk, smiling, gazing), shot framing (wide 16:9, close-up), or fixed foreground/background locks>"
}

"draft_orientation" MUST be exactly one of these 8 labels (left/right = sides of the IMAGE):
- "facing_camera": the front / face / nose points straight toward the camera
- "front_angled_right": the front / face / nose points diagonally toward the RIGHT side of the image, the rear is toward the left
- "front_angled_left": the front / face / nose points diagonally toward the LEFT side of the image, the rear is toward the right
- "profile_facing_right": side profile, the front / nose points straight RIGHT
- "profile_facing_left": side profile, the front / nose points straight LEFT
- "rear_angled_right": seen mostly from behind, the front points away toward the RIGHT
- "rear_angled_left": seen mostly from behind, the front points away toward the LEFT
- "facing_away": seen straight from behind, the front faces away from the camera

For a room or landscape, treat the side facing the camera as the front. Output JSON only."""


def _image_to_data_uri(image_tensor: Any, max_px: int = VLM_IMAGE_MAX_PX) -> str:
    from PIL import Image as PILImage
    import numpy as np

    frame = image_tensor[0] if getattr(image_tensor, "ndim", 3) == 4 else image_tensor
    arr = frame.detach().float().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    img = PILImage.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
    w, h = img.size
    if max(w, h) > max_px:
        scale = max_px / float(max(w, h))
        img = img.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), PILImage.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _clean_text(value: Any, max_words: int = 16) -> str:
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(v) for v in value)
    elif value is None:
        return ""
    elif not isinstance(value, str):
        value = str(value)
    s = re.sub(r"\s+", " ", value).strip().strip("\"'").strip()
    s = s.rstrip(".;,")
    words = s.split(" ")
    if len(words) > max_words:
        s = " ".join(words[:max_words])
    return s


def parse_scene_card(text: Any) -> Optional[Dict[str, str]]:
    """Parse the VLM answer into a validated scene card, or None."""
    if text is None:
        return None
    if isinstance(text, dict):
        obj: Any = text
    else:
        s = str(text)
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE)
        if "</think>" in s.lower():
            s = re.split(r"</think>", s, flags=re.IGNORECASE)[-1]
        s = re.sub(r"```(?:json)?```|```", "", s, flags=re.IGNORECASE)
        start = s.find("{")
        end = s.rfind("}")
        obj = None
        if start >= 0 and end > start:
            cand = s[start:end + 1]
            try:
                obj = json.loads(cand)
            except Exception:
                try:
                    obj = json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
                except Exception:
                    obj = None
        if obj is None:
            return None
    if not isinstance(obj, dict):
        return None
    lower = {str(k).strip().lower(): v for k, v in obj.items()}
    orientation = normalize_orientation(lower.get("draft_orientation"))
    if orientation is None or orientation == RELATIVE_ORIENTATION:
        return None
    subject = _clean_text(lower.get("subject"), max_words=12)
    if not subject:
        return None
    card: Dict[str, str] = {
        "subject": subject,
        "draft_orientation": orientation,
        "front_details": _clean_text(lower.get("front_details")),
        "rear_details": _clean_text(lower.get("rear_details")),
        "side_details": _clean_text(lower.get("side_details")),
        "top_details": _clean_text(lower.get("top_details")),
    }
    # Optional whole-scene fields (included when present so legacy 6-key cards stay compatible)
    optional_limits = (
        ("secondary_objects", 18),
        ("opposite_side", 28),
        ("background_layout", 24),
        ("style_summary", 45),
    )
    for key, limit in optional_limits:
        val = _clean_text(lower.get(key), max_words=limit)
        if val:
            card[key] = val
    return card


# ---------------------------------------------------------------------------
# llama.cpp loading / inference
# ---------------------------------------------------------------------------
def _make_chat_handler(model_path: str, mmproj_path: str):
    from llama_cpp import llama_chat_format as lcf  # type: ignore

    name = (os.path.basename(model_path) + " " + os.path.basename(os.path.dirname(model_path))).lower()
    if "3.5" in name or "qwen35" in name:
        cls = getattr(lcf, "Qwen35ChatHandler", None)
        if cls is not None:
            return cls(clip_model_path=mmproj_path, enable_thinking=False, verbose=False), "Qwen35ChatHandler"
    if "qwen3" in name or "qwen-3" in name:
        cls = getattr(lcf, "Qwen3VLChatHandler", None)
        if cls is not None:
            return cls(clip_model_path=mmproj_path, force_reasoning=False, verbose=False), "Qwen3VLChatHandler"
    cls = getattr(lcf, "GenericMTMDChatHandler", None) or getattr(lcf, "Qwen25VLChatHandler", None)
    if cls is None:
        raise RuntimeError("No MTMD chat handler available in llama_cpp")
    return cls(clip_model_path=mmproj_path, verbose=False), cls.__name__


def _is_oom(exc: BaseException) -> bool:
    s = str(exc).lower()
    return "out of memory" in s or "failed to allocate" in s or "cudamalloc" in s or "out of device memory" in s


def _close_quietly(obj: Any) -> None:
    if obj is None:
        return
    try:
        fn = getattr(obj, "close", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def release_vlm_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import comfy.model_management as mm  # type: ignore

        if hasattr(mm, "soft_empty_cache"):
            mm.soft_empty_cache()
    except Exception:
        pass


def _extract_message_text(resp: Any) -> str:
    try:
        msg = resp["choices"][0]["message"]
    except Exception:
        return ""
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    text = content or ""
    if not str(text).strip() and isinstance(msg, dict):
        text = msg.get("reasoning_content") or ""
    return str(text or "")


def analyze_draft_viewpoint(
    image_tensor: Any,
    scene_prompt: str = "",
    mode: str = VLM_AUTO,
    root: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Run the local VLM once on the draft and return a scene card (or None).

    Always unloads the VLM before returning.
    """
    mode = normalize_vlm_mode(mode)
    if mode == VLM_OFF:
        return None
    pairs = discover_vlm_pairs(root)
    pair = select_vlm_pair(pairs, mode)
    if pair is None:
        logger.info("[CameraAdjust] No local VLM GGUF + mmproj pair found; using relative camera prompts.")
        return None

    llm = None
    handler = None
    try:
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception as exc:
            logger.info("[CameraAdjust] llama_cpp unavailable (%s); using relative camera prompts.", exc)
            return None

        data_uri = _image_to_data_uri(image_tensor)
        handler, handler_name = _make_chat_handler(pair["model"], pair["mmproj"])
        try:
            llm = Llama(
                model_path=pair["model"],
                chat_handler=handler,
                n_ctx=VLM_N_CTX,
                n_gpu_layers=-1,
                verbose=False,
            )
        except Exception as exc:
            if not _is_oom(exc):
                raise
            logger.warning("[CameraAdjust] VLM GPU load ran out of memory; retrying on CPU.")
            release_vlm_memory()
            llm = Llama(
                model_path=pair["model"],
                chat_handler=handler,
                n_ctx=VLM_N_CTX,
                n_gpu_layers=0,
                verbose=False,
            )

        user_text = VLM_USER_PROMPT
        sp = (scene_prompt or "").strip()
        if sp:
            user_text += "\n\nScene description from the author (context only):\n" + sp[:1200]

        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": VLM_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            temperature=0.1,
            max_tokens=VLM_MAX_TOKENS,
        )
        text = _extract_message_text(resp)
        card = parse_scene_card(text)
        if card is None:
            logger.warning("[CameraAdjust] VLM answer was not a valid scene card: %r", text[:300])
            return None
        card["model"] = pair["name"]
        card["handler"] = handler_name
        logger.info(
            "[CameraAdjust] VLM scene card (%s): subject=%r, draft_orientation=%s",
            pair["name"], card["subject"], card["draft_orientation"],
        )
        return card
    except BaseException as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "InterruptProcessingException" or isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        logger.warning(
            "[CameraAdjust] VLM draft analysis failed (%s: %s); using relative camera prompts.",
            exc.__class__.__name__, exc,
        )
        return None
    finally:
        _close_quietly(llm)
        _close_quietly(handler)
        llm = None
        handler = None
        release_vlm_memory()
