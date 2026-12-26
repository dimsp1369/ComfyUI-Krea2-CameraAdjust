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

VLM_AUTO = "Auto (On)"
VLM_OFF = "Off"
VLM_MODES = [VLM_AUTO, VLM_OFF]

VLM_MODEL_AUTO = "Auto"
VLM_BUILTIN_LABEL = "Built-in: Qwen2.5-VL-3B-Instruct (transformers)"
VLM_BUILTIN_REPO_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
VLM_BUILTIN_LOCAL_DIRNAME = "Qwen2.5-VL-3B-Instruct"
VLM_HF_PREFIX = "HF: "
VLM_GGUF_PREFIX = "GGUF: "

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
    """Map vlm_mode to "Auto (On)" or "Off".

    Legacy saved values ("Auto (Fastest Local QwenVL)", "Prefer 9B (Higher Accuracy)", "Auto", "On")
    normalize to "Auto (On)"; anything starting with "Off" (e.g. "Off (2.5D Only)") maps to "Off".
    """
    s = str(mode or "").strip().lower()
    if s in ("off", "disabled", "none", "false", "0", "relative", "relative (no vlm)") or s.startswith("off"):
        return VLM_OFF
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
    r"[\._-](?:ud|dw|i?q\d(?:_[a-z0-9]+)*|bf16|f16|f32|fp16|fp32|mxfp4(?:_moe)?)$", re.IGNORECASE
)
_SIZE_RE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)
_SKIP_WALK_DIRS = {".cache", ".git", "__pycache__"}


def _default_llm_root() -> Optional[str]:
    roots = _default_llm_roots()
    for r in roots:
        if os.path.isdir(r):
            return r
    return roots[0] if roots else None


def _is_mmproj(path: str) -> bool:
    bn = os.path.basename(path).lower()
    return bn.endswith(".mmproj") or "mmproj" in bn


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
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d.lower() not in _SKIP_WALK_DIRS
        )
        for fn in filenames:
            low = fn.lower()
            if low.endswith(".gguf") or low.endswith(".mmproj"):
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def _norm_dir(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _family_similarity(a: str, b: str) -> int:
    """Longest common prefix length between two family keys."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def _is_generic_mmproj(path: str) -> bool:
    fk = family_key(path)
    return fk in ("", "model", "vision", "clip", "bf16", "f16", "f32", "fp16", "fp32", "q8_0")


def _match_mmproj(model: str, mmprojs: List[str]) -> Optional[str]:
    """Find the mmproj for a model: same dir -> parent dir -> sibling dir -> anywhere under root."""
    if not mmprojs:
        return None
    fam = family_key(model)
    mdir = _norm_dir(os.path.dirname(model))
    parent = _norm_dir(os.path.dirname(os.path.dirname(model)))

    # 1. Same directory first
    same_dir = [m for m in mmprojs if _norm_dir(os.path.dirname(m)) == mdir]
    if same_dir:
        exact = [m for m in same_dir if fam and family_key(m) == fam]
        if exact:
            return exact[0]
        if len(same_dir) == 1:
            return same_dir[0]
        best = max(same_dir, key=lambda m: _family_similarity(family_key(m), fam))
        if _family_similarity(family_key(best), fam) >= 4:
            return best
        generic = [m for m in same_dir if _is_generic_mmproj(m)]
        if generic:
            return generic[0]

    # 2. Parent directory (exact/prefix family match, then sole generic mmproj in parent)
    parent_dir = [m for m in mmprojs if _norm_dir(os.path.dirname(m)) == parent]
    if parent_dir:
        p_exact = [m for m in parent_dir if fam and family_key(m) == fam]
        if p_exact:
            return p_exact[0]
        p_pref = [
            m for m in parent_dir
            if fam and family_key(m) and (family_key(m).startswith(fam) or fam.startswith(family_key(m)))
        ]
        if p_pref:
            return sorted(p_pref, key=lambda m: (-_family_similarity(family_key(m), fam), len(m), m))[0]
        p_generic = [m for m in parent_dir if _is_generic_mmproj(m)]
        if len(p_generic) == 1:
            return p_generic[0]

    # 3. Sibling directories (or anywhere under root) matched by family name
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
        if d == parent:
            near = 0
        elif _norm_dir(os.path.dirname(d)) == parent:
            near = 1
        else:
            near = 2
        return (near, len(m), m)

    return sorted(family_matches, key=rank)[0]


def discover_vlm_pairs(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Discover local VLM (GGUF model + mmproj) pairs recursively under <models>/LLM/.

    Returns [{"name", "rel_path", "model", "mmproj", "size_b"}] sorted fastest-first
    (3-5B models, then smaller ones, then up to 10B, then unknown size, then larger).
    """
    pairs: List[Dict[str, Any]] = []
    seen_models = set()
    for scan_root in _default_llm_roots(root):
        if not scan_root or not os.path.isdir(scan_root):
            continue
        files = _list_gguf(scan_root)
        mmprojs = [f for f in files if _is_mmproj(f)]
        models = [f for f in files if not _is_mmproj(f)]
        for m in models:
            mk = _norm_dir(m)
            if mk in seen_models:
                continue
            mm = _match_mmproj(m, mmprojs)
            if not mm:
                continue
            seen_models.add(mk)
            rel = os.path.relpath(m, scan_root).replace(os.sep, "/")
            pairs.append({
                "name": os.path.splitext(os.path.basename(m))[0],
                "rel_path": rel,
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


def _default_llm_roots(root: Optional[str] = None) -> List[str]:
    """Return candidate ComfyUI/models/LLM (and llm/) directories.

    When an explicit root is provided, only that root is scanned (isolated for tests/CLI).
    """
    roots: List[str] = []
    if root:
        roots.append(os.path.normpath(root))
    else:
        try:
            import folder_paths  # type: ignore

            if hasattr(folder_paths, "get_folder_paths"):
                for key in ("LLM", "llm"):
                    try:
                        for p in folder_paths.get_folder_paths(key) or []:
                            if p and os.path.isdir(p):
                                roots.append(os.path.normpath(p))
                    except Exception:
                        pass
            md = getattr(folder_paths, "models_dir", None)
            if md:
                roots.append(os.path.normpath(os.path.join(md, "LLM")))
                roots.append(os.path.normpath(os.path.join(md, "llm")))
        except Exception:
            pass
        if not roots:
            here = os.path.dirname(os.path.abspath(__file__))
            models_fallback = os.path.normpath(os.path.join(here, "..", "..", "models"))
            roots.append(os.path.join(models_fallback, "LLM"))
            roots.append(os.path.join(models_fallback, "llm"))
    dedup: List[str] = []
    seen = set()
    for r in roots:
        k = os.path.normcase(os.path.abspath(r))
        if k not in seen:
            seen.add(k)
            dedup.append(r)
    return dedup


_HF_VLM_KEYWORDS = (
    "forconditionalgeneration",
    "vision2seq",
    "imagetexttotext",
    "qwen2_vl",
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_5",
    "llava",
    "paligemma",
    "internvl",
    "minicpmv",
    "pixtral",
    "idefics",
    "mllama",
)


def _is_hf_vlm_dir(dirpath: str) -> bool:
    cfg_path = os.path.join(dirpath, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        entries = os.listdir(dirpath)
    except OSError:
        return False
    has_weights = any(
        fn.lower().endswith((".safetensors", ".bin")) and not fn.lower().startswith("mmproj")
        for fn in entries
    )
    if not has_weights:
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    mtype = str(cfg.get("model_type") or "").lower()
    if any(k in archs or k in mtype for k in _HF_VLM_KEYWORDS):
        return True
    has_preproc = os.path.isfile(os.path.join(dirpath, "preprocessor_config.json"))
    has_chat_tmpl = any(fn.lower().startswith("chat_template") for fn in entries)
    if has_preproc and ("vision" in mtype or "vl" in mtype or "vision_config" in cfg):
        return True
    if has_chat_tmpl and ("vision_config" in cfg or "vl" in mtype or "vision" in mtype):
        return True
    return False


def discover_hf_vlm_models(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Discover local HuggingFace VLM directories under ComfyUI/models/LLM/."""
    found: List[Dict[str, Any]] = []
    seen = set()
    skip_dirs = {"prompts", ".cache", ".git", "__pycache__"}
    for llm_root in _default_llm_roots(root):
        if not os.path.isdir(llm_root):
            continue
        base_depth = llm_root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _filenames in os.walk(llm_root):
            depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and d.lower() not in skip_dirs
            )
            if depth >= 5:
                dirnames[:] = []
            if depth == 0:
                continue
            if _is_hf_vlm_dir(dirpath):
                norm_path = os.path.normcase(os.path.abspath(dirpath))
                if norm_path in seen:
                    dirnames[:] = []
                    continue
                seen.add(norm_path)
                rel = os.path.relpath(dirpath, llm_root).replace(os.sep, "/")
                found.append({
                    "label": f"{VLM_HF_PREFIX}{rel}",
                    "name": rel,
                    "path": dirpath,
                    "backend": "transformers",
                    "size_b": model_size_b(rel),
                })
                # Don't descend inside a valid model directory
                dirnames[:] = []
    found.sort(key=lambda item: item["label"].lower())
    return found


def discover_vlm_catalog(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return full selectable VLM catalog: built-in transformers, local HF folders, and local GGUF pairs."""
    catalog: List[Dict[str, Any]] = [
        {
            "label": VLM_BUILTIN_LABEL,
            "name": VLM_BUILTIN_LOCAL_DIRNAME,
            "repo_id": VLM_BUILTIN_REPO_ID,
            "backend": "transformers",
            "builtin": True,
            "size_b": 3.0,
        }
    ]
    for hf in discover_hf_vlm_models(root):
        # Skip duplicate entry if the built-in repo was already downloaded to models/LLM/Qwen2.5-VL-3B-Instruct
        if os.path.basename(hf["path"]).lower() == VLM_BUILTIN_LOCAL_DIRNAME.lower():
            catalog[0]["path"] = hf["path"]
            continue
        catalog.append(hf)
    pairs = discover_vlm_pairs(root)
    name_counts: Dict[str, int] = {}
    for p in pairs:
        name_counts[p["name"]] = name_counts.get(p["name"], 0) + 1
    for pair in pairs:
        if name_counts.get(pair["name"], 0) > 1 and pair.get("rel_path"):
            disp = os.path.splitext(pair["rel_path"])[0]
        else:
            disp = pair["name"]
        catalog.append({
            "label": f"{VLM_GGUF_PREFIX}{disp}",
            "name": pair["name"],
            "rel_path": pair.get("rel_path", pair["name"]),
            "model": pair["model"],
            "mmproj": pair["mmproj"],
            "backend": "gguf",
            "size_b": pair.get("size_b", 0.0),
        })
    return catalog


def resolve_vlm_model(vlm_model: str, root: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Resolve a dropdown label, relative path, stem name, or absolute path to a catalog entry."""
    raw = str(vlm_model or "").strip()
    if not raw or raw == VLM_MODEL_AUTO:
        return None
    if raw == VLM_BUILTIN_LABEL:
        return {
            "label": VLM_BUILTIN_LABEL,
            "name": VLM_BUILTIN_LOCAL_DIRNAME,
            "repo_id": VLM_BUILTIN_REPO_ID,
            "backend": "transformers",
            "builtin": True,
            "size_b": 3.0,
        }

    catalog = discover_vlm_catalog(root)
    # 1. Exact dropdown label match
    for entry in catalog:
        if entry["label"] == raw:
            return entry

    # 2. Normalized prefix/slash match (rel_path, stem name, stripped GGUF:/HF: prefix)
    norm_raw = raw.replace("\\", "/").strip()
    stripped = norm_raw
    for pfx in (VLM_GGUF_PREFIX, VLM_HF_PREFIX):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx):].strip()
    stripped_noext = os.path.splitext(stripped)[0].lower()
    stripped_low = stripped.lower()

    for entry in catalog:
        rel = str(entry.get("rel_path") or entry.get("name") or "").replace("\\", "/").lower()
        rel_noext = os.path.splitext(rel)[0]
        name_low = str(entry.get("name") or "").lower()
        if stripped_low in (rel, rel_noext, name_low) or stripped_noext in (rel_noext, name_low):
            return entry

    # 3. Raw absolute path or relative path under any LLM root
    candidates: List[str] = []
    if os.path.isabs(raw):
        candidates.append(os.path.normpath(raw))
    else:
        for llm_root in _default_llm_roots(root):
            candidates.append(os.path.normpath(os.path.join(llm_root, stripped)))
    for cand in candidates:
        if os.path.isdir(cand) and _is_hf_vlm_dir(cand):
            return {
                "label": f"{VLM_HF_PREFIX}{os.path.basename(cand)}",
                "name": os.path.basename(cand),
                "path": cand,
                "backend": "transformers",
                "size_b": model_size_b(cand),
            }
        if os.path.isfile(cand) and cand.lower().endswith(".gguf") and not _is_mmproj(cand):
            search_dirs = [os.path.dirname(cand), os.path.dirname(os.path.dirname(cand))]
            mmprojs: List[str] = []
            for sd in search_dirs:
                if sd and os.path.isdir(sd):
                    mmprojs.extend(f for f in _list_gguf(sd) if _is_mmproj(f))
            mm = _match_mmproj(cand, mmprojs)
            if mm:
                stem = os.path.splitext(os.path.basename(cand))[0]
                return {
                    "label": f"{VLM_GGUF_PREFIX}{stem}",
                    "name": stem,
                    "rel_path": cand.replace("\\", "/"),
                    "model": cand,
                    "mmproj": mm,
                    "backend": "gguf",
                    "size_b": model_size_b(cand),
                }
    return None


def list_available_vlm_models(root: Optional[str] = None) -> List[str]:
    """Return dropdown choices for InteractiveCameraAdjust.vlm_model."""
    labels = [VLM_MODEL_AUTO]
    for entry in discover_vlm_catalog(root):
        lbl = entry["label"]
        if lbl not in labels:
            labels.append(lbl)
    return labels


def _llama_cpp_available() -> bool:
    try:
        import llama_cpp  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _no_download_enabled() -> bool:
    return str(os.environ.get("VLM_NO_DOWNLOAD", "")).strip().lower() in ("1", "true", "yes", "on")


def _resolve_builtin_model_source(root: Optional[str] = None) -> str:
    """Resolve local path for built-in Qwen2.5-VL-3B-Instruct, downloading once if allowed."""
    roots = _default_llm_roots(root)
    for r in roots:
        cand = os.path.join(r, VLM_BUILTIN_LOCAL_DIRNAME)
        if _is_hf_vlm_dir(cand):
            return cand
    if _no_download_enabled():
        raise FileNotFoundError(
            f"Built-in VLM not found locally and VLM_NO_DOWNLOAD is set ({VLM_BUILTIN_REPO_ID})."
        )
    target_dir = os.path.join(roots[0], VLM_BUILTIN_LOCAL_DIRNAME)
    try:
        os.makedirs(target_dir, exist_ok=True)
        from huggingface_hub import snapshot_download  # type: ignore

        logger.info("[CameraAdjust] Downloading built-in VLM %s -> %s ...", VLM_BUILTIN_REPO_ID, target_dir)
        try:
            snapshot_download(repo_id=VLM_BUILTIN_REPO_ID, local_dir=target_dir)
        except TypeError:
            snapshot_download(VLM_BUILTIN_REPO_ID, local_dir=target_dir)
        if _is_hf_vlm_dir(target_dir):
            return target_dir
    except Exception as exc:
        logger.warning("[CameraAdjust] snapshot_download to %s failed (%s); falling back to HF hub cache.", target_dir, exc)
    return VLM_BUILTIN_REPO_ID


def select_vlm_pair(pairs: List[Dict[str, Any]], mode: str) -> Optional[Dict[str, Any]]:
    if not pairs:
        return None
    mode = normalize_vlm_mode(mode)
    if mode == VLM_OFF:
        return None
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


def _image_to_pil(image_tensor: Any, max_px: int = VLM_IMAGE_MAX_PX):
    from PIL import Image as PILImage
    import numpy as np

    if isinstance(image_tensor, PILImage.Image):
        img = image_tensor.convert("RGB")
    else:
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
    return img


def _image_to_data_uri(image_tensor: Any, max_px: int = VLM_IMAGE_MAX_PX) -> str:
    img = _image_to_pil(image_tensor, max_px=max_px)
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


def _build_user_text(scene_prompt: str = "") -> str:
    user_text = VLM_USER_PROMPT
    sp = (scene_prompt or "").strip()
    if sp:
        user_text += "\n\nScene description from the author (context only):\n" + sp[:1200]
    return user_text


def _load_transformers_vlm_model(model_source: str, dtype: Any, device: str):
    import transformers  # type: ignore

    cls_candidates = []
    for cname in ("AutoModelForImageTextToText", "Qwen2_5_VLForConditionalGeneration", "AutoModelForVision2Seq"):
        cls = getattr(transformers, cname, None)
        if cls is not None:
            cls_candidates.append((cname, cls))
    if not cls_candidates:
        raise RuntimeError("No vision-language model class available in transformers")

    last_exc: Optional[BaseException] = None
    for cname, cls in cls_candidates:
        for dtype_kw in ("dtype", "torch_dtype"):
            try:
                kwargs: Dict[str, Any] = {
                    dtype_kw: dtype,
                    "low_cpu_mem_usage": True,
                }
                if device == "cuda":
                    kwargs["device_map"] = "cuda"
                model = cls.from_pretrained(model_source, **kwargs)
                if device != "cuda":
                    model = model.to(device)
                model.eval()
                return model, cname
            except TypeError as exc:
                last_exc = exc
                continue
            except Exception as exc:
                if _is_oom(exc):
                    raise
                last_exc = exc
                break
    raise RuntimeError(f"Failed to load transformers VLM from {model_source}: {last_exc}")


def _run_transformers_vlm(
    pil_img: Any,
    model_source: str,
    scene_prompt: str = "",
    display_name: Optional[str] = None,
    *,
    system_prompt: Optional[str] = None,
    user_text: Optional[str] = None,
    raw: bool = False,
    max_tokens: int = VLM_MAX_TOKENS,
) -> Optional[Any]:
    """Run a zero-compile PyTorch + transformers VLM (no qwen-vl-utils / no llama_cpp)."""
    model = None
    processor = None
    inputs = None
    generated = None
    label = display_name or os.path.basename(str(model_source).rstrip("/\\")) or str(model_source)
    try:
        import torch
        from transformers import AutoProcessor  # type: ignore

        local_only = _no_download_enabled() and not os.path.isdir(str(model_source))
        if local_only:
            raise FileNotFoundError(
                f"Transformers VLM {model_source!r} is not local and VLM_NO_DOWNLOAD is set."
            )

        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            bf16_ok = False
            try:
                bf16_ok = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_ok = False
            gpu_dtype = torch.bfloat16 if bf16_ok else torch.float16
        else:
            gpu_dtype = torch.float32

        processor = AutoProcessor.from_pretrained(model_source, local_files_only=_no_download_enabled() and os.path.isdir(str(model_source)))
        device = "cuda" if use_cuda else "cpu"
        try:
            model, handler_name = _load_transformers_vlm_model(model_source, gpu_dtype if use_cuda else torch.float32, device)
        except Exception as exc:
            if not (use_cuda and _is_oom(exc)):
                raise
            logger.warning("[CameraAdjust] Transformers VLM GPU load ran out of memory; retrying on CPU.")
            release_vlm_memory()
            device = "cpu"
            model, handler_name = _load_transformers_vlm_model(model_source, torch.float32, "cpu")

        if user_text is None:
            user_text = _build_user_text(scene_prompt)
        sys_text = system_prompt if system_prompt is not None else VLM_SYSTEM_PROMPT
        messages = [
            {"role": "system", "content": sys_text},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        try:
            prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            fallback_msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": sys_text + "\n\n" + user_text},
                    ],
                }
            ]
            prompt_text = processor.apply_chat_template(fallback_msgs, tokenize=False, add_generation_prompt=True)

        inputs = processor(text=[prompt_text], images=[pil_img], return_tensors="pt")
        # Move tensor inputs onto the model device cleanly
        if hasattr(inputs, "to"):
            try:
                inputs = inputs.to(device)
            except Exception:
                inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in dict(inputs).items()}
        elif isinstance(inputs, dict):
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}

        in_len = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else 0
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        out_tokens = generated[0][in_len:] if in_len > 0 else generated[0]
        if hasattr(processor, "decode"):
            text = processor.decode(out_tokens, skip_special_tokens=True)
        else:
            text = processor.tokenizer.decode(out_tokens, skip_special_tokens=True)

        if raw:
            return {"text": text, "backend": "transformers", "model": label, "handler": handler_name}
        card = parse_scene_card(text)
        if card is None:
            logger.warning("[CameraAdjust] Transformers VLM (%s) answer was not a valid scene card: %r", label, str(text)[:300])
            return None
        card["backend"] = "transformers"
        card["model"] = label
        card["handler"] = handler_name
        logger.info(
            "[CameraAdjust] VLM (transformers: %s) scene card: subject=%r, draft_orientation=%s",
            label, card["subject"], card["draft_orientation"],
        )
        return card
    except BaseException as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "InterruptProcessingException" or isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        logger.warning(
            "[CameraAdjust] Transformers VLM (%s) failed (%s: %s); using relative camera prompts.",
            label, exc.__class__.__name__, exc,
        )
        return None
    finally:
        del generated, inputs, model, processor
        generated = None
        inputs = None
        model = None
        processor = None
        release_vlm_memory()


def _run_gguf_vlm(
    image_tensor: Any,
    pair: Dict[str, Any],
    scene_prompt: str = "",
    *,
    system_prompt: Optional[str] = None,
    user_text: Optional[str] = None,
    raw: bool = False,
    max_px: int = VLM_IMAGE_MAX_PX,
    n_ctx: int = VLM_N_CTX,
    max_tokens: int = VLM_MAX_TOKENS,
) -> Optional[Any]:
    """Run a local GGUF + mmproj VLM via optional llama-cpp-python."""
    llm = None
    handler = None
    try:
        try:
            from llama_cpp import Llama  # type: ignore
        except Exception as exc:
            logger.info("[CameraAdjust] llama_cpp unavailable (%s).", exc)
            return None

        data_uri = _image_to_data_uri(image_tensor, max_px=max_px)
        handler, handler_name = _make_chat_handler(pair["model"], pair["mmproj"])
        try:
            llm = Llama(
                model_path=pair["model"],
                chat_handler=handler,
                n_ctx=n_ctx,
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
                n_ctx=n_ctx,
                n_gpu_layers=0,
                verbose=False,
            )

        if user_text is None:
            user_text = _build_user_text(scene_prompt)
        sys_text = system_prompt if system_prompt is not None else VLM_SYSTEM_PROMPT
        resp = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_text},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            temperature=0.1,
            max_tokens=max_tokens,
        )
        text = _extract_message_text(resp)
        if raw:
            return {"text": text, "backend": "gguf", "model": pair["name"], "handler": handler_name}
        card = parse_scene_card(text)
        if card is None:
            logger.warning("[CameraAdjust] VLM answer was not a valid scene card: %r", text[:300])
            return None
        card["backend"] = "gguf"
        card["model"] = pair["name"]
        card["handler"] = handler_name
        logger.info(
            "[CameraAdjust] VLM (gguf: %s) scene card: subject=%r, draft_orientation=%s",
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


def _try_builtin_transformers(image_tensor: Any, scene_prompt: str, root: Optional[str]) -> Optional[Dict[str, str]]:
    try:
        src = _resolve_builtin_model_source(root)
    except Exception as exc:
        logger.info("[CameraAdjust] Built-in transformers VLM unavailable (%s); using relative camera prompts.", exc)
        return None
    pil_img = _image_to_pil(image_tensor)
    return _run_transformers_vlm(pil_img, src, scene_prompt=scene_prompt, display_name=VLM_BUILTIN_LOCAL_DIRNAME)


def analyze_draft_viewpoint(
    image_tensor: Any,
    scene_prompt: str = "",
    mode: str = VLM_AUTO,
    root: Optional[str] = None,
    vlm_model: str = VLM_MODEL_AUTO,
) -> Optional[Dict[str, str]]:
    """Run the selected local or built-in VLM once on the draft and return a scene card (or None).

    Supports:
      - Built-in zero-compile PyTorch + transformers (Qwen/Qwen2.5-VL-3B-Instruct, auto-downloaded on first use)
      - Local HuggingFace VLM directories under ComfyUI/models/LLM/
      - Local GGUF + mmproj pairs under ComfyUI/models/LLM/GGUF/ (when llama-cpp-python is installed)

    Always unloads the VLM before returning.
    """
    mode = normalize_vlm_mode(mode)
    if mode == VLM_OFF:
        return None

    selected = str(vlm_model or VLM_MODEL_AUTO).strip()
    if not selected:
        selected = VLM_MODEL_AUTO

    # Explicit user model choice (supports dropdown labels, relative paths, and absolute paths)
    if selected != VLM_MODEL_AUTO:
        if selected == VLM_BUILTIN_LABEL:
            return _try_builtin_transformers(image_tensor, scene_prompt, root)
        match = resolve_vlm_model(selected, root=root)
        if match is not None:
            if match.get("builtin"):
                return _try_builtin_transformers(image_tensor, scene_prompt, root)
            if match["backend"] == "transformers":
                src = match.get("path") or _resolve_builtin_model_source(root)
                pil_img = _image_to_pil(image_tensor)
                return _run_transformers_vlm(pil_img, src, scene_prompt=scene_prompt, display_name=match["name"])
            if match["backend"] == "gguf":
                if not _llama_cpp_available():
                    logger.warning(
                        "[CameraAdjust] Selected GGUF model %r requires llama-cpp-python (not installed); falling back to built-in transformers VLM.",
                        selected,
                    )
                    return _try_builtin_transformers(image_tensor, scene_prompt, root)
                return _run_gguf_vlm(image_tensor, match, scene_prompt=scene_prompt)
        logger.warning("[CameraAdjust] Selected vlm_model %r not found; falling back to Auto routing.", selected)

    # Auto routing (backwards-compatible with vlm_mode)
    pairs = discover_vlm_pairs(root)
    if _llama_cpp_available() and pairs:
        pair = select_vlm_pair(pairs, mode)
        if pair is not None:
            card = _run_gguf_vlm(image_tensor, pair, scene_prompt=scene_prompt)
            if card is not None:
                return card

    hf_models = discover_hf_vlm_models(root)
    if hf_models:
        hf = hf_models[0]
        pil_img = _image_to_pil(image_tensor)
        card = _run_transformers_vlm(pil_img, hf["path"], scene_prompt=scene_prompt, display_name=hf["name"])
        if card is not None:
            return card

    return _try_builtin_transformers(image_tensor, scene_prompt, root)


# ---------------------------------------------------------------------------
# Post-angle VLM prompt generation (draft + rotated 3D view -> Pass 2 prompt)
# ---------------------------------------------------------------------------
import threading

_VLM_RUN_LOCK = threading.Lock()

VLM_PROMPT_IMAGE_MAX_PX = 1040
VLM_PROMPT_N_CTX = 4096
VLM_PROMPT_MAX_TOKENS = 420

VLM_PROMPT_SYSTEM = (
    "You are an expert prompt writer for an image-editing model that re-renders a reference image "
    "from a new camera angle. You receive ONE composite image with two panels: the LEFT panel is the "
    "ORIGINAL DRAFT (reference for identity, outfit, hair, materials, colors, lighting, environment and "
    "art style), and the RIGHT panel is the TARGET 3D ANGLE (a 3D clay model render or a depth map) that "
    "shows the exact camera viewpoint, framing and pose the new image MUST match. "
    "TOP PRIORITY RULE - STRICT VISIBILITY FILTERING: inspect the RIGHT panel FIRST and include ONLY "
    "body parts, facial features, clothing or object details, and framing/background elements that are "
    "ACTUALLY VISIBLE from that exact camera angle and crop. Never copy occluded, turned-away or "
    "out-of-frame details from the left draft or from the author's scene description. "
    "Reply with ONE plain-text English image prompt and nothing else."
)

VLM_PROMPT_USER = """The image is a side-by-side comparison.
- LEFT panel ("ORIGINAL DRAFT"): the original reference image. Take the subject identity, outfit, hair, materials, colors, lighting, environment and art style from here.
- RIGHT panel ("TARGET 3D ANGLE"): the exact target camera viewpoint, framing and pose ({view_desc}). The new image MUST match this viewpoint and pose.

{scene_block}Camera hints (context only, never repeat the numbers): {hints}.

STEP 1 - Look at the RIGHT panel first and decide: from which side is the subject seen (front, front three-quarter, side profile, rear three-quarter, from behind), from which elevation (eye level, high-angle looking down, low-angle looking up), how tightly is it framed (wide, medium, close-up), and which parts are visible versus turned away, occluded or cropped out.

STEP 2 - Write ONE clean, concise, ready-to-render English image prompt (about 45-110 words) that describes:
1. The exact camera viewpoint, framing, elevation and body/object orientation visible in the RIGHT panel (e.g. rear three-quarter view, high-angle view from behind, side profile, close-up).
2. The exact pose and which parts are visible in the RIGHT panel.
3. The subject identity, outfit, materials, colors, lighting, background and rendering style from the LEFT panel and the author's description, but ONLY the parts of them that remain visible in the RIGHT panel.

STRICT VISIBILITY FILTERING (top priority):
- Include only body parts, facial features, clothing/object details and framing elements that are ACTUALLY VISIBLE from the target camera angle and crop in the RIGHT panel.
- Do NOT copy occluded or out-of-frame details from the author's description or from the LEFT panel.
- Viewed from behind or rear three-quarter: strictly REMOVE any mention of eyes, eye color, gaze, lips, smile, makeup, facial expression, front-only clothing prints or details, or "looking at camera". Instead describe what IS visible from behind: back of the head, hair, shoulders, back of the clothing, rear silhouette.
- Side profile: remove frontal eye-contact and full-face descriptions; describe the profile view instead.
- Zoomed in or cropped: omit lower-body parts, shoes/heels, or background/floor elements that are cropped out of the target view.
- Same principle for non-human subjects and objects: omit hidden front, side, back or bottom details that are not visible from the target angle.

OUTPUT RULES: plain text only. No markdown, no quotes, no bullet points, no preamble such as "Here is the prompt:". Never mention "left panel", "right panel", "panel", "3D mesh", "clay model", "depth map", "reference image", "composite", or raw degree numbers. Output only the prompt."""


def make_vlm_comparison_image(draft_img: Any, target_view_img: Any, max_side: int = 512):
    """Side-by-side RGB composite: left = Pass 1 draft, right = target 3D view, with labels + divider."""
    from PIL import Image as PILImage, ImageDraw, ImageFont

    def _prep(im):
        if not isinstance(im, PILImage.Image):
            im = _image_to_pil(im, max_px=10 ** 6)
        im = im.convert("RGB")
        w, h = im.size
        scale = float(max_side) / float(max(w, h, 1))
        if abs(scale - 1.0) > 1e-6:
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), PILImage.Resampling.LANCZOS)
        return im

    left = _prep(draft_img)
    right = _prep(target_view_img)
    header = 22
    divider = 4
    panel_h = max(left.size[1], right.size[1])
    total_w = left.size[0] + divider + right.size[0]
    canvas = PILImage.new("RGB", (total_w, panel_h + header), (17, 21, 30))
    canvas.paste(left, (0, header + (panel_h - left.size[1]) // 2))
    rx = left.size[0] + divider
    canvas.paste(right, (rx, header + (panel_h - right.size[1]) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([left.size[0], 0, left.size[0] + divider - 1, panel_h + header], fill=(8, 8, 10))
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()
    except Exception:
        font = None
    kw = {"font": font} if font is not None else {}
    draw.text((6, 4), "ORIGINAL DRAFT", fill=(235, 238, 245), **kw)
    draw.text((rx + 6, 4), "TARGET 3D ANGLE", fill=(235, 238, 245), **kw)
    return canvas


def _clean_vlm_generated_prompt(text: Any) -> str:
    """Strip reasoning blocks, markdown, quotes and labels from a VLM-written prompt."""
    if text is None:
        return ""
    s = str(text)
    s = re.sub(r"<think>.*?</think>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in s.lower():
        s = re.split(r"</think>", s, flags=re.IGNORECASE)[-1]
    s = re.sub(r"<think>.*$", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"```[a-zA-Z]*", " ", s)
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"\s+", " ", s).strip()
    label_re = re.compile(
        r"^(?:here(?:'s| is)(?: the| your| a)?(?: final| generated| image| new)? prompt[^:]{0,40}:|"
        r"(?:final |generated |image |new |pass 2 |output )?prompt\s*:|answer\s*:|output\s*:)\s*",
        re.IGNORECASE,
    )
    for _ in range(3):
        s2 = label_re.sub("", s).strip()
        if s2 == s:
            break
        s = s2
    quote_pairs = (('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("\u00ab", "\u00bb"), ("`", "`"))
    for _ in range(2):
        for a, b in quote_pairs:
            if len(s) >= 2 and s.startswith(a) and s.endswith(b):
                s = s[1:-1].strip()
    s = label_re.sub("", s).strip()
    return s


def _fmt_signed(v: Any, unit: str) -> str:
    try:
        x = float(v)
    except Exception:
        x = 0.0
    return f"{x:+.0f}{unit}"


def build_vlm_prompt_request(
    scene_prompt: str = "",
    yaw: float = 0.0,
    pitch: float = 0.0,
    zoom: float = 0.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    view_kind: str = "3d_mesh",
) -> Tuple[str, str]:
    kind = str(view_kind or "").lower()
    if "mesh" in kind or "clay" in kind:
        view_desc = "shown as an untextured 3D clay model; ignore its gray color and read only geometry, pose and viewpoint"
    elif "depth" in kind:
        view_desc = "shown as a depth map where nearer surfaces are brighter; read only geometry, pose and viewpoint"
    else:
        view_desc = "a re-projected view of the scene; read only geometry, pose and viewpoint"
    sp = (scene_prompt or "").strip()
    scene_block = ("Author's scene description (use only details still visible from the target angle):\n" + sp[:1500] + "\n\n") if sp else ""
    hints = ", ".join([
        "yaw=" + _fmt_signed(yaw, "\u00b0"),
        "pitch=" + _fmt_signed(pitch, "\u00b0"),
        "zoom=" + _fmt_signed(zoom, "%"),
        "pan_x=" + _fmt_signed(pan_x, "%"),
        "pan_y=" + _fmt_signed(pan_y, "%"),
    ])
    user = VLM_PROMPT_USER.replace("{view_desc}", view_desc).replace("{scene_block}", scene_block).replace("{hints}", hints)
    return VLM_PROMPT_SYSTEM, user


def _run_vlm_raw_selected(
    pil_img: Any,
    system_prompt: str,
    user_text: str,
    mode: str = VLM_AUTO,
    vlm_model: str = VLM_MODEL_AUTO,
    root: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Run the selected VLM (same routing as analyze_draft_viewpoint) and return raw text."""
    selected = str(vlm_model or VLM_MODEL_AUTO).strip() or VLM_MODEL_AUTO
    errors: List[str] = []

    def _tf(src: str, name: str):
        out = _run_transformers_vlm(pil_img, src, system_prompt=system_prompt, user_text=user_text, raw=True,
                                    max_tokens=VLM_PROMPT_MAX_TOKENS, display_name=name)
        if out is None:
            errors.append(f"transformers VLM {name} failed")
        return out

    def _builtin():
        try:
            src = _resolve_builtin_model_source(root)
        except Exception as exc:
            errors.append(f"built-in VLM unavailable ({exc})")
            return None
        return _tf(src, VLM_BUILTIN_LOCAL_DIRNAME)

    def _gguf(pair):
        out = _run_gguf_vlm(pil_img, pair, system_prompt=system_prompt, user_text=user_text, raw=True,
                            max_px=VLM_PROMPT_IMAGE_MAX_PX, n_ctx=VLM_PROMPT_N_CTX, max_tokens=VLM_PROMPT_MAX_TOKENS)
        if out is None:
            errors.append(f"GGUF VLM {pair.get('name')} failed")
        return out

    if selected != VLM_MODEL_AUTO:
        if selected == VLM_BUILTIN_LABEL:
            return _builtin(), "; ".join(errors)
        match = resolve_vlm_model(selected, root=root)
        if match is not None:
            if match.get("builtin"):
                return _builtin(), "; ".join(errors)
            if match["backend"] == "transformers":
                src = match.get("path") or _resolve_builtin_model_source(root)
                return _tf(src, match["name"]), "; ".join(errors)
            if match["backend"] == "gguf":
                if _llama_cpp_available():
                    return _gguf(match), "; ".join(errors)
                logger.warning("[CameraAdjust] Selected GGUF model %r requires llama-cpp-python; falling back to built-in VLM.", selected)
                return _builtin(), "; ".join(errors)
        logger.warning("[CameraAdjust] Selected vlm_model %r not found; falling back to Auto routing.", selected)

    pairs = discover_vlm_pairs(root)
    if _llama_cpp_available() and pairs:
        pair = select_vlm_pair(pairs, mode)
        if pair is not None:
            out = _gguf(pair)
            if out is not None:
                return out, ""
    hf_models = discover_hf_vlm_models(root)
    if hf_models:
        out = _tf(hf_models[0]["path"], hf_models[0]["name"])
        if out is not None:
            return out, ""
    return _builtin(), "; ".join(errors)


def generate_prompt_from_3d_view(
    draft_image: Any,
    target_view_image: Any,
    scene_prompt: str = "",
    yaw: float = 0.0,
    pitch: float = 0.0,
    zoom: float = 0.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    vlm_model: str = VLM_MODEL_AUTO,
    view_kind: str = "3d_mesh",
    mode: str = VLM_AUTO,
    root: Optional[str] = None,
) -> Dict[str, Any]:
    """Ask the local VLM to write a Pass 2 prompt from the draft + rotated 3D view."""
    import time as _time

    t0 = _time.perf_counter()
    kind = str(view_kind or "3d_mesh")
    try:
        if draft_image is None or target_view_image is None:
            return {"ok": False, "error": "Missing draft or target view image", "view_kind": kind}
        composite = make_vlm_comparison_image(draft_image, target_view_image, max_side=512)
        system_prompt, user_text = build_vlm_prompt_request(
            scene_prompt=scene_prompt, yaw=yaw, pitch=pitch, zoom=zoom, pan_x=pan_x, pan_y=pan_y, view_kind=kind,
        )
        # Explicit prompt generation: vlm_mode == "Off" only disables automatic analysis,
        # so route "Auto" like the default fastest-local mode.
        route_mode = VLM_AUTO if normalize_vlm_mode(mode) == VLM_OFF else mode
        with _VLM_RUN_LOCK:
            out, err = _run_vlm_raw_selected(composite, system_prompt, user_text, mode=route_mode, vlm_model=vlm_model, root=root)
        elapsed = round(_time.perf_counter() - t0, 2)
        if not out:
            return {"ok": False, "error": "VLM unavailable or failed" + (f": {err}" if err else ""),
                    "elapsed_s": elapsed, "view_kind": kind}
        cleaned = _clean_vlm_generated_prompt(out.get("text"))
        if len(cleaned) < 12 or len(cleaned.split()) < 4:
            return {"ok": False, "error": "VLM returned an empty or invalid prompt", "elapsed_s": elapsed,
                    "model": out.get("model"), "view_kind": kind}
        logger.info("[CameraAdjust] VLM prompt from %s view (%s) in %.2fs: %s", kind, out.get("model"), elapsed, cleaned[:200])
        return {"ok": True, "prompt": cleaned, "elapsed_s": elapsed, "model": out.get("model"),
                "backend": out.get("backend"), "view_kind": kind}
    except BaseException as exc:  # noqa: BLE001
        if exc.__class__.__name__ == "InterruptProcessingException" or isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        logger.warning("[CameraAdjust] VLM prompt generation failed (%s: %s)", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}", "elapsed_s": round(_time.perf_counter() - t0, 2),
                "view_kind": kind}
