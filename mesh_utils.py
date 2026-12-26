"""Low-poly untextured 3D mesh backend for Interactive 3D Camera Adjust.

Builds a compact, watertight, untextured mesh from the Pass 1 draft using ComfyUI's native
Hunyuan3D-2 shape pipeline (rembg foreground cutout -> CLIP-Vision -> Hunyuan3D DiT -> ShapeVAE
octree -> marching cubes), or converts an optional ComfyUI MESH input, and packs it into the
compact little-endian CMSH binary format consumed by the WebGL 1.0 LowPolyMeshRenderer.

CMSH layout (little-endian):
    header 16 bytes: magic b"CMSH", version uint32 = 1, vertex_count uint32, index_count uint32
    body: positions float32[V*3], normals float32[V*3], indices uint32[index_count]
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("ComfyUI-CameraAdjust.mesh")

CMSH_MAGIC = b"CMSH"
CMSH_VERSION = 1
CMSH_HEADER = struct.Struct("<4sIII")

MAX_MESH_VERTICES = 60000  # keep <= 65535 so WebGL 1.0 Uint16 indices always work
TARGET_MAX_EXTENT = 1.6
DEFAULT_OCTREE_RESOLUTION = 192
DEFAULT_SEED = 42
DEFAULT_TURBO_STEPS = 8
DEFAULT_STEPS = 20
MASK_DILATE_PX = 2
RECOMMENDED_CHECKPOINT = "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors"

HUNYUAN3D_TURBO_URL = (
    "https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/resolve/main/split_files/"
    "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors"
)
MIN_CHECKPOINT_BYTES = 50_000_000  # smaller files are partial downloads / placeholders

_download_lock = threading.Lock()
_model_lock = threading.Lock()
_cached_models = None
_rembg_session = None


class MeshBackendError(RuntimeError):
    """Raised when the low-poly mesh cannot be produced (missing checkpoint, deps, empty mesh...)."""


def _candidate_checkpoint_dirs(extra_dirs: Optional[Sequence[Any]] = None) -> List[Path]:
    dirs: List[Path] = []
    if extra_dirs:
        dirs.extend(Path(d) for d in extra_dirs)
    try:
        import folder_paths  # type: ignore

        try:
            dirs.extend(Path(p) for p in folder_paths.get_folder_paths("checkpoints"))
        except Exception:
            pass
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            dirs.append(Path(models_dir) / "checkpoints")
            dirs.append(Path(models_dir) / "hunyuan3d")
            dirs.append(Path(models_dir) / "diffusion_models")
    except Exception:
        pass
    here = Path(__file__).resolve().parent
    comfy_models = here.parent.parent / "models"
    dirs.append(comfy_models / "checkpoints")
    dirs.append(comfy_models / "hunyuan3d")
    dirs.append(comfy_models / "diffusion_models")
    unique: List[Path] = []
    seen = set()
    for d in dirs:
        key = os.path.normcase(os.path.abspath(str(d)))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _is_complete_checkpoint(path: Path) -> bool:
    """True for an existing, fully downloaded checkpoint (ignores .part files and tiny placeholders)."""
    try:
        if not path.is_file():
            return False
        if path.name.lower().endswith(".part"):
            return False
        return path.stat().st_size >= MIN_CHECKPOINT_BYTES
    except OSError:
        return False


def find_hunyuan3d_turbo_checkpoint(extra_dirs: Optional[Sequence[Any]] = None) -> Optional[Path]:
    """Locate hunyuan3d-dit-v2-mv-turbo_fp16.safetensors, or None.

    Order: CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT env var, then models/checkpoints,
    models/diffusion_models and models/hunyuan3d (plus any extra_dirs), including subfolders.
    """
    env_path = os.environ.get("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT", "").strip()
    if env_path and _is_complete_checkpoint(Path(env_path)):
        return Path(env_path)
    target = RECOMMENDED_CHECKPOINT.lower()
    for d in _candidate_checkpoint_dirs(extra_dirs):
        if not d.is_dir():
            continue
        direct = d / RECOMMENDED_CHECKPOINT
        if _is_complete_checkpoint(direct):
            return direct
        try:
            matches = sorted(p for p in d.rglob("*") if p.name.lower() == target and ".cache" not in p.parts)
        except Exception:
            continue
        for p in matches:
            if _is_complete_checkpoint(p):
                return p
    return None


def _primary_checkpoint_dir(extra_dirs: Optional[Sequence[Any]] = None) -> Path:
    """Download target: the primary ComfyUI models/checkpoints directory."""
    if extra_dirs:
        return Path(list(extra_dirs)[0])
    try:
        import folder_paths  # type: ignore

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            return Path(models_dir) / "checkpoints"
        paths = folder_paths.get_folder_paths("checkpoints")
        if paths:
            return Path(paths[0])
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent.parent / "models" / "checkpoints"


def _download_to_part(url: str, part_path: Path, progress_cb=None) -> int:
    """Stream url into part_path. Returns the number of bytes written."""
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-CameraAdjust"})
    downloaded = 0
    with urllib.request.urlopen(req, timeout=120) as resp:
        try:
            total = int(resp.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            total = 0
        if progress_cb is not None:
            progress_cb(0, total)
        last_report = 0
        with open(part_path, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None and (downloaded - last_report >= 8 * 1024 * 1024 or (total and downloaded >= total)):
                    last_report = downloaded
                    progress_cb(downloaded, total)
        if progress_cb is not None and downloaded != last_report:
            progress_cb(downloaded, total)
    return downloaded


def ensure_hunyuan3d_turbo_checkpoint(extra_dirs: Optional[Sequence[Any]] = None, progress_cb=None) -> Path:
    """Return the Hunyuan3D-2 Turbo checkpoint, downloading it on first use if it is missing.

    The download streams into "<name>.part" and is moved into place with an atomic os.replace,
    so an interrupted download can never leave a corrupt checkpoint behind.
    progress_cb(downloaded_bytes, total_bytes) is called periodically while downloading.
    """
    found = find_hunyuan3d_turbo_checkpoint(extra_dirs)
    if found is not None:
        return found
    with _download_lock:
        found = find_hunyuan3d_turbo_checkpoint(extra_dirs)
        if found is not None:
            return found
        dest_dir = _primary_checkpoint_dir(extra_dirs)
        dest = dest_dir / RECOMMENDED_CHECKPOINT
        part = dest_dir / (RECOMMENDED_CHECKPOINT + ".part")
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            if part.exists():
                part.unlink()
            logger.info("[CameraAdjust/Mesh] Downloading %s -> %s", RECOMMENDED_CHECKPOINT, dest)
            written = _download_to_part(HUNYUAN3D_TURBO_URL, part, progress_cb)
            if written < MIN_CHECKPOINT_BYTES or not part.is_file() or part.stat().st_size < MIN_CHECKPOINT_BYTES:
                raise MeshBackendError(
                    "Downloaded %s is incomplete (%d bytes)." % (RECOMMENDED_CHECKPOINT, written)
                )
            os.replace(part, dest)
        except BaseException as exc:
            try:
                if part.exists():
                    part.unlink()
            except OSError:
                pass
            if isinstance(exc, MeshBackendError):
                raise
            if exc.__class__.__name__ == "InterruptProcessingException" or isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise MeshBackendError(
                "Could not download %s from %s: %s: %s" % (RECOMMENDED_CHECKPOINT, HUNYUAN3D_TURBO_URL, type(exc).__name__, exc)
            ) from exc
        logger.info("[CameraAdjust/Mesh] Downloaded %s (%.2f GiB)", dest.name, dest.stat().st_size / (1024 ** 3))
        return dest


def hunyuan3d_checkpoint_status(extra_dirs: Optional[Sequence[Any]] = None) -> str:
    ckpt = find_hunyuan3d_turbo_checkpoint(extra_dirs)
    if ckpt is not None:
        return f"Hunyuan3D checkpoint: {ckpt.name}"
    searched = ", ".join(str(d) for d in _candidate_checkpoint_dirs(extra_dirs))
    return (
        f"No {RECOMMENDED_CHECKPOINT} found (it is downloaded automatically on first use). "
        f"Searched: {searched}."
    )


def is_turbo_checkpoint(path: Any) -> bool:
    return "turbo" in Path(str(path)).name.lower()


def is_multiview_checkpoint(path: Any) -> bool:
    name = Path(str(path)).name.lower()
    stem = name.replace("turbo", "")
    return "mv" in stem


# ---------------------------------------------------------------------------
# Foreground cutout
# ---------------------------------------------------------------------------
def _image_tensor_to_uint8(image_tensor: Any) -> np.ndarray:
    t = image_tensor
    if hasattr(t, "detach"):
        t = t.detach().float().cpu().numpy()
    arr = np.asarray(t, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def dilate_foreground_alpha(rgba, radius_px: int = 2):
    """Gently dilate the rembg alpha (about radius_px) so thin ankles/wrists/heels are not eaten.

    Newly covered ring pixels take the colour of the nearest original foreground pixel, so the
    dilation never drags background colours in as a halo.
    """
    from PIL import Image as PILImage, ImageFilter

    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")
    radius_px = int(max(0, radius_px))
    if radius_px == 0:
        return rgba
    alpha_img = rgba.getchannel("A")
    dilated = alpha_img.filter(ImageFilter.MaxFilter(2 * radius_px + 1))
    rgb = np.asarray(rgba.convert("RGB")).copy()
    a0 = np.asarray(alpha_img)
    a1 = np.asarray(dilated)
    fg = a0 > 32
    ring = (a1 > 32) & ~fg
    if ring.any() and fg.any():
        try:
            from scipy import ndimage  # type: ignore

            _dist, (iy, ix) = ndimage.distance_transform_edt(~fg, return_indices=True)
            rgb[ring] = rgb[iy[ring], ix[ring]]
        except Exception:
            # Without scipy, keep the original (undilated) mask rather than risk a background halo.
            return rgba
    out = PILImage.fromarray(rgb, mode="RGB").convert("RGBA")
    out.putalpha(PILImage.fromarray(a1.astype(np.uint8), mode="L"))
    return out


def orient_hunyuan_mesh_for_viewer(vertices: Any) -> np.ndarray:
    """Map Hunyuan/Comfy mesh coordinates into the OpenCV viewer with front aligned at yaw = 0°.

    Hunyuan/Comfy meshes are Y-up with front toward +Z (right-handed).
    The OpenCV viewer is +Y down with the yaw=0° camera at (0, 0, -d) looking toward +Z
    (seeing the -Z side, with +X on screen right).
    A pure 180° rotation around X: (x, y, z) -> (x, -y, -z) maps Y-up to Y-down and +Z front to -Z
    with det = +1 (no reflection, no extra ±90° Y turn, preserving outward triangle winding/normals).
    """
    v = np.array(_as_numpy(vertices), dtype=np.float64, copy=True).reshape(-1, 3)
    v *= np.array([1.0, -1.0, -1.0])
    return v


def prepare_foreground_image(image_tensor: Any, size: int = 512, padding: float = 0.10, use_rembg: bool = True):
    """Isolate the foreground with rembg onto a white square canvas, centered with ~10% padding.

    Returns a ComfyUI IMAGE tensor (1, size, size, 3) float32 in [0, 1]. Falls back to the
    original image (letterboxed on white) if rembg is unavailable or returns an empty mask.
    """
    import torch
    from PIL import Image as PILImage

    rgb = _image_tensor_to_uint8(image_tensor)
    src = PILImage.fromarray(rgb, mode="RGB")
    cut = None
    if use_rembg:
        try:
            global _rembg_session
            import rembg  # type: ignore

            if _rembg_session is None:
                try:
                    _rembg_session = rembg.new_session("u2net")
                except Exception:
                    _rembg_session = False
            kwargs = {"session": _rembg_session} if _rembg_session else {}
            out = rembg.remove(src, **kwargs)
            if out.mode != "RGBA":
                out = out.convert("RGBA")
            alpha = np.asarray(out.getchannel("A"), dtype=np.uint8)
            if (alpha > 32).mean() > 0.002:
                cut = out
            else:
                logger.warning("[CameraAdjust/Mesh] rembg returned an empty mask - using the original image.")
        except Exception as exc:
            logger.warning("[CameraAdjust/Mesh] rembg unavailable/failed (%s) - using the original image.", exc)
            cut = None

    if cut is not None:
        cut = dilate_foreground_alpha(cut, MASK_DILATE_PX)
        alpha = np.asarray(cut.getchannel("A"))
        ys, xs = np.nonzero(alpha > 32)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        fg = cut.crop((x0, y0, x1, y1))
        white = PILImage.new("RGBA", fg.size, (255, 255, 255, 255))
        fg = PILImage.alpha_composite(white, fg).convert("RGB")
    else:
        fg = src

    fw, fh = fg.size
    side = max(fw, fh)
    pad_frac = min(0.45, max(0.0, float(padding)))
    canvas_side = int(round(side / max(1e-6, 1.0 - 2.0 * pad_frac)))
    canvas = PILImage.new("RGB", (canvas_side, canvas_side), (255, 255, 255))
    canvas.paste(fg, ((canvas_side - fw) // 2, (canvas_side - fh) // 2))
    canvas = canvas.resize((int(size), int(size)), PILImage.LANCZOS)
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).contiguous()


# ---------------------------------------------------------------------------
# Mesh geometry helpers
# ---------------------------------------------------------------------------
def _as_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v)
    if len(f) > 0:
        tri = v[f]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # area-weighted
        for k in range(3):
            np.add.at(normals, f[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-12
    normals = normals / np.maximum(lens, 1e-12)
    if bad.any():
        d = v[bad] - v.mean(axis=0, keepdims=True)
        dl = np.linalg.norm(d, axis=1, keepdims=True)
        normals[bad] = d / np.maximum(dl, 1e-12)
        still = np.linalg.norm(normals[bad], axis=1) < 1e-6
        if still.any():
            idx = np.nonzero(bad)[0][still]
            normals[idx] = np.array([0.0, 0.0, -1.0])
    return normals.astype(np.float32)


def normalize_mesh_bbox(vertices: np.ndarray, target_extent: float = TARGET_MAX_EXTENT) -> np.ndarray:
    """Center the bounding box at the origin and scale so the max extent equals target_extent."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.size == 0:
        return v.astype(np.float32)
    vmin = v.min(axis=0)
    vmax = v.max(axis=0)
    center = (vmin + vmax) * 0.5
    extent = float((vmax - vmin).max())
    scale = float(target_extent) / extent if extent > 1e-12 else 1.0
    return ((v - center) * scale).astype(np.float32)


def _remove_unused(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if len(faces) == 0:
        return vertices[:0], faces
    used = np.unique(faces.reshape(-1))
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def _cluster_decimate(vertices: np.ndarray, faces: np.ndarray, grid: int) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vertices, dtype=np.float64)
    vmin = v.min(axis=0)
    extent = float((v.max(axis=0) - vmin).max()) or 1.0
    q = np.floor((v - vmin) / extent * grid).astype(np.int64)
    q = np.clip(q, 0, grid)
    keys = (q[:, 0] * (grid + 1) + q[:, 1]) * (grid + 1) + q[:, 2]
    _, inv = np.unique(keys, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    sums = np.zeros((n, 3), dtype=np.float64)
    np.add.at(sums, inv, v)
    counts = np.bincount(inv, minlength=n).astype(np.float64)
    nv = sums / np.maximum(counts[:, None], 1.0)
    nf = inv[faces]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[keep]
    if len(nf):
        srt = np.sort(nf, axis=1)
        _, uniq = np.unique(srt, axis=0, return_index=True)
        nf = nf[np.sort(uniq)]
    return nv, nf


def limit_mesh_size(vertices: np.ndarray, faces: np.ndarray, max_vertices: int = MAX_MESH_VERTICES) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce the mesh so vertex_count <= max_vertices (quadric decimation, then vertex clustering)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v, f = _remove_unused(v, f)
    if len(v) <= max_vertices:
        return v, f
    try:
        import trimesh  # type: ignore

        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        target_faces = max(100, int(len(f) * (max_vertices / max(1, len(v))) * 0.9))
        simp = tm.simplify_quadric_decimation(face_count=target_faces)
        sv = np.asarray(simp.vertices, dtype=np.float64)
        sf = np.asarray(simp.faces, dtype=np.int64)
        if len(sf) > 0:
            sv, sf = _remove_unused(sv, sf)
            if len(sv) <= max_vertices:
                return sv, sf
            v, f = sv, sf
    except Exception as exc:
        logger.info("[CameraAdjust/Mesh] quadric decimation unavailable (%s); using vertex clustering.", exc)
    grid = 160
    while len(v) > max_vertices and grid > 4:
        v, f = _cluster_decimate(v, f, grid)
        v, f = _remove_unused(v, f)
        grid = int(grid * 0.8)
    return v, f


def finalize_mesh(vertices: Any, faces: Any, max_vertices: int = MAX_MESH_VERTICES) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean, size-limit, normalize and compute smooth normals. Returns (verts, normals, faces)."""
    v = _as_numpy(vertices).astype(np.float64).reshape(-1, 3)
    f = _as_numpy(faces).astype(np.int64).reshape(-1, 3)
    if len(v) == 0 or len(f) == 0:
        raise MeshBackendError("Mesh has no vertices/faces.")
    valid = (f >= 0).all(axis=1) & (f < len(v)).all(axis=1)
    f = f[valid]
    if not np.isfinite(v).all():
        raise MeshBackendError("Mesh contains non-finite vertices.")
    v, f = limit_mesh_size(v, f, max_vertices=max_vertices)
    if len(f) == 0:
        raise MeshBackendError("Mesh became empty after cleanup.")
    v = normalize_mesh_bbox(v)
    n = compute_vertex_normals(v, f)
    return v.astype(np.float32), n, f.astype(np.uint32)


# ---------------------------------------------------------------------------
# CMSH packing
# ---------------------------------------------------------------------------
def pack_cmsh(vertices: Any, normals: Any, faces: Any) -> bytes:
    v = _as_numpy(vertices).astype("<f4").reshape(-1, 3)
    n = _as_numpy(normals).astype("<f4").reshape(-1, 3)
    f = _as_numpy(faces).astype(np.int64).reshape(-1, 3)
    if len(n) != len(v):
        raise ValueError("normals must have the same length as vertices")
    if len(v) and f.size and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("face index out of range")
    idx = f.astype("<u4").reshape(-1)
    header = CMSH_HEADER.pack(CMSH_MAGIC, CMSH_VERSION, int(len(v)), int(len(idx)))
    return header + v.tobytes() + n.tobytes() + idx.tobytes()


def unpack_cmsh(data: bytes) -> Dict[str, Any]:
    if data is None or len(data) < CMSH_HEADER.size:
        raise ValueError("CMSH buffer too small")
    magic, version, vcount, icount = CMSH_HEADER.unpack_from(data, 0)
    if magic != CMSH_MAGIC:
        raise ValueError("Bad CMSH magic: %r" % (magic,))
    if version != CMSH_VERSION:
        raise ValueError("Unsupported CMSH version: %d" % version)
    need = CMSH_HEADER.size + vcount * 12 + vcount * 12 + icount * 4
    if len(data) < need:
        raise ValueError("Truncated CMSH buffer")
    off = CMSH_HEADER.size
    v = np.frombuffer(data, dtype="<f4", count=vcount * 3, offset=off).reshape(-1, 3).copy()
    off += vcount * 12
    n = np.frombuffer(data, dtype="<f4", count=vcount * 3, offset=off).reshape(-1, 3).copy()
    off += vcount * 12
    idx = np.frombuffer(data, dtype="<u4", count=icount, offset=off).copy()
    return {
        "version": int(version),
        "vertex_count": int(vcount),
        "index_count": int(icount),
        "vertices": v,
        "normals": n,
        "indices": idx,
        "faces": idx.reshape(-1, 3),
    }


def mesh_meta_from_bytes(data: bytes, **extra: Any) -> Dict[str, Any]:
    m = unpack_cmsh(data)
    meta: Dict[str, Any] = {
        "mesh_vertex_count": m["vertex_count"],
        "mesh_face_count": m["index_count"] // 3,
        "mesh_byte_size": len(data),
    }
    meta.update(extra)
    return meta


# ---------------------------------------------------------------------------
# ComfyUI MESH input conversion
# ---------------------------------------------------------------------------
def convert_comfy_mesh_to_cmsh(mesh_obj: Any) -> Tuple[bytes, Dict[str, Any]]:
    """Convert a ComfyUI Types.MESH (or dict / (verts, faces)) into CMSH bytes + meta."""
    normals = None
    vcounts = fcounts = None
    if isinstance(mesh_obj, dict):
        verts = mesh_obj.get("vertices")
        faces = mesh_obj.get("faces")
        normals = mesh_obj.get("normals")
    elif isinstance(mesh_obj, (tuple, list)) and len(mesh_obj) >= 2:
        verts, faces = mesh_obj[0], mesh_obj[1]
    else:
        verts = getattr(mesh_obj, "vertices", None)
        faces = getattr(mesh_obj, "faces", None)
        normals = getattr(mesh_obj, "normals", None)
        vcounts = getattr(mesh_obj, "vertex_counts", None)
        fcounts = getattr(mesh_obj, "face_counts", None)
    if verts is None or faces is None:
        raise MeshBackendError("MESH input has no vertices/faces.")
    v = _as_numpy(verts)
    f = _as_numpy(faces)
    raw_v_count = None
    if v.ndim == 3:
        if vcounts is not None:
            nv = int(_as_numpy(vcounts).reshape(-1)[0])
            v = v[0, :nv]
        else:
            v = v[0]
    if f.ndim == 3:
        if fcounts is not None:
            nf = int(_as_numpy(fcounts).reshape(-1)[0])
            f = f[0, :nf]
        else:
            f = f[0]
    raw_v_count = len(v)
    fv, fn, ff = finalize_mesh(v, f)
    if normals is not None:
        try:
            nn = _as_numpy(normals).astype(np.float32)
            if nn.ndim == 3:
                nn = nn[0]
            if nn.shape == fv.shape and raw_v_count == len(fv):
                lens = np.linalg.norm(nn, axis=1, keepdims=True)
                fn = (nn / np.maximum(lens, 1e-12)).astype(np.float32)
        except Exception:
            pass
    data = pack_cmsh(fv, fn, ff)
    return data, mesh_meta_from_bytes(data, mesh_source="MESH input")


# ---------------------------------------------------------------------------
# Marching cubes
# ---------------------------------------------------------------------------
def voxels_to_mesh(vol: Any) -> Tuple[np.ndarray, np.ndarray]:
    arr = _as_numpy(vol).astype(np.float32)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim != 3:
        raise MeshBackendError("Unexpected voxel shape %r" % (arr.shape,))
    vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr))
    if vmin < 0.0 < vmax:
        level = 0.0
    elif vmin < 0.5 < vmax:
        level = 0.5
    else:
        raise MeshBackendError("Empty voxel grid (range %.3f..%.3f); no surface found." % (vmin, vmax))
    arr = np.nan_to_num(arr, nan=vmin)
    padded = np.pad(arr, 1, mode="constant", constant_values=min(vmin, level - 1.0))
    try:
        from skimage import measure  # type: ignore

        verts, faces, _normals, _vals = measure.marching_cubes(padded, level=level)
    except ImportError as exc:
        raise MeshBackendError("scikit-image is required for marching cubes (pip install scikit-image).") from exc
    verts = verts - 1.0
    # Volume axes are (x, y, z); ComfyUI's VoxelToMesh flips columns to (z, y, x) for GLB export.
    verts = verts[:, ::-1]
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# Hunyuan3D inference
# ---------------------------------------------------------------------------
def _release_models(old: Optional[Tuple[Any, Any, Any, str]]) -> None:
    """Drop a previously cached Hunyuan3D model so its VRAM is freed before loading another one."""
    if old is None:
        return
    import gc

    old_name = Path(old[3]).name
    del old
    gc.collect()
    try:
        import comfy.model_management as mm  # type: ignore

        mm.soft_empty_cache()
    except Exception:
        pass
    logger.info("[CameraAdjust/Mesh] Unloaded previous Hunyuan3D checkpoint %s", old_name)


def _load_hunyuan_models(ckpt_path: Path):
    global _cached_models
    key = str(Path(ckpt_path).resolve())
    with _model_lock:
        if _cached_models is not None and _cached_models[3] == key:
            return _cached_models
        if _cached_models is not None:
            # A different checkpoint path (e.g. env override): unload the old model first so two
            # ~4.5 GB Hunyuan3D checkpoints never sit in VRAM at once.
            old = _cached_models
            _cached_models = None
            _release_models(old)
            old = None
        import comfy.sd  # type: ignore

        t0 = time.perf_counter()
        out = comfy.sd.load_checkpoint_guess_config(
            str(ckpt_path), output_vae=True, output_clip=False, output_clipvision=True
        )
        model, vae, clip_vision = out[0], out[2], out[3]
        if model is None or vae is None or clip_vision is None:
            raise MeshBackendError(
                "%s did not load as a Hunyuan3D checkpoint (model/vae/clip_vision missing)." % Path(ckpt_path).name
            )
        _cached_models = (model, clip_vision, vae, key)
        logger.info("[CameraAdjust/Mesh] Loaded Hunyuan3D checkpoint %s in %.2fs", Path(ckpt_path).name, time.perf_counter() - t0)
        return _cached_models


def clear_cached_models() -> None:
    global _cached_models
    with _model_lock:
        _cached_models = None


def _node_output_args(out: Any) -> Tuple[Any, ...]:
    if isinstance(out, (tuple, list)):
        return tuple(out)
    args = getattr(out, "args", None)
    if args is not None:
        return tuple(args)
    res = getattr(out, "result", None)
    if res is not None:
        return tuple(res)
    raise MeshBackendError("Unexpected node output type %r" % (type(out),))


def _hunyuan_conditioning(clip_vision_out: Any, multiview: bool) -> Tuple[Any, Any]:
    try:
        from comfy_extras.nodes_hunyuan3d import (  # type: ignore
            Hunyuan3Dv2Conditioning,
            Hunyuan3Dv2ConditioningMultiView,
        )

        if multiview:
            out = Hunyuan3Dv2ConditioningMultiView.execute(front=clip_vision_out)
        else:
            out = Hunyuan3Dv2Conditioning.execute(clip_vision_out)
        pos, neg = _node_output_args(out)[:2]
        return pos, neg
    except ImportError:
        import torch

        embeds = clip_vision_out.last_hidden_state
        if multiview:
            from comfy.ldm.modules.diffusionmodules.mmdit import get_1d_sincos_pos_embed_from_grid_torch  # type: ignore

            pe = get_1d_sincos_pos_embed_from_grid_torch(embeds.shape[-1], torch.arange(4))
            embeds = embeds + pe[0].reshape(1, 1, -1).to(embeds.device, embeds.dtype)
        return [[embeds, {}]], [[torch.zeros_like(embeds), {}]]


def predict_lowpoly_mesh(
    image_tensor: Any,
    seed: int = DEFAULT_SEED,
    octree_resolution: int = DEFAULT_OCTREE_RESOLUTION,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    checkpoint: Optional[Any] = None,
    use_rembg: bool = True,
    progress_cb=None,
) -> Dict[str, Any]:
    """Generate an untextured low-poly mesh from a draft IMAGE. Returns dict with mesh_bytes + meta.

    checkpoint: explicit path (wins if given). Otherwise the Hunyuan3D-2 Turbo checkpoint is used,
    and downloaded automatically into models/checkpoints/ on first use (progress_cb reports bytes).
    """
    import torch

    t0 = time.perf_counter()
    ckpt = Path(checkpoint) if checkpoint else ensure_hunyuan3d_turbo_checkpoint(progress_cb=progress_cb)
    turbo = is_turbo_checkpoint(ckpt)
    multiview = is_multiview_checkpoint(ckpt)
    steps = int(steps if steps is not None else (DEFAULT_TURBO_STEPS if turbo else DEFAULT_STEPS))
    cfg = float(cfg if cfg is not None else (3.0 if turbo else 5.0))

    prepared = prepare_foreground_image(image_tensor, use_rembg=use_rembg)
    model, clip_vision, vae, _ = _load_hunyuan_models(ckpt)

    import comfy.model_management as mm  # type: ignore

    cv_out = clip_vision.encode_image(prepared)
    pos, neg = _hunyuan_conditioning(cv_out, multiview)
    latent = {"samples": torch.zeros([1, 64, 3072], device=mm.intermediate_device()), "type": "hunyuan3dv2"}

    import nodes as comfy_nodes  # type: ignore

    sampled = comfy_nodes.common_ksampler(
        model, seed=int(seed), steps=steps, cfg=cfg, sampler_name="euler", scheduler="normal",
        positive=pos, negative=neg, latent=latent, denoise=1.0,
    )[0]
    voxels = vae.decode(sampled["samples"], vae_options={"num_chunks": 8000, "octree_resolution": int(octree_resolution)})
    verts, faces = voxels_to_mesh(voxels)
    # Y-up -> Y-down: (x, -y, -z). No extra yaw, so the draft front faces the camera at yaw = 0°.
    # Proper rotation (det = +1), so face winding is unchanged. Normals are recomputed by finalize_mesh().
    verts = orient_hunyuan_mesh_for_viewer(verts)
    fv, fn, ff = finalize_mesh(verts, faces)
    data = pack_cmsh(fv, fn, ff)
    elapsed = time.perf_counter() - t0
    meta = mesh_meta_from_bytes(
        data,
        mesh_source="Hunyuan3D",
        mesh_checkpoint=ckpt.name,
        mesh_steps=steps,
        mesh_time_s=round(elapsed, 2),
    )
    logger.info(
        "[CameraAdjust/Mesh] Hunyuan3D mesh ready: %d verts, %d faces, %.2fs (%s)",
        meta["mesh_vertex_count"], meta["mesh_face_count"], elapsed, ckpt.name,
    )
    try:
        mm.soft_empty_cache()
    except Exception:
        pass
    return {"mesh_bytes": data, "mesh_meta": meta}


# ---------------------------------------------------------------------------
# Rotated mesh depth (hardware Z-buffer PNG from the WebGL LowPolyMeshRenderer)
# ---------------------------------------------------------------------------
def decode_mesh_depth_b64(depth_b64: Optional[str], width: int, height: int):
    """Decode the crisp mesh Z-buffer depth PNG into a [1, height, width, 3] float32 tensor in [0, 1].

    Convention matches Depth Anything V2 / Krea 2 Depth Control LoRA: near = 1.0 (white),
    far / background = 0.0 (black). No hole filling or blur is applied; the image is only
    resized with LANCZOS when its size differs from (width, height).
    Returns None on empty or invalid input.
    """
    if not depth_b64 or not isinstance(depth_b64, str):
        return None
    try:
        import base64
        import io

        import torch
        from PIL import Image as PILImage

        encoded = depth_b64.split(",", 1)[1] if "," in depth_b64 else depth_b64
        if not encoded.strip():
            return None
        raw = base64.b64decode(encoded)
        pil_img = PILImage.open(io.BytesIO(raw)).convert("RGBA")
        rgba = np.asarray(pil_img, dtype=np.float32) / 255.0
        gray = rgba[..., :3].mean(axis=-1)
        # Transparent pixels (if any) are empty background -> far (black).
        gray = gray * np.clip(rgba[..., 3], 0.0, 1.0)
        th = max(1, int(height))
        tw = max(1, int(width))
        if gray.shape[0] != th or gray.shape[1] != tw:
            g8 = PILImage.fromarray(np.clip(gray * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="L")
            resample = getattr(PILImage, "Resampling", PILImage).LANCZOS
            g8 = g8.resize((tw, th), resample)
            gray = np.asarray(g8, dtype=np.float32) / 255.0
        t = torch.from_numpy(np.ascontiguousarray(gray)).clamp(0.0, 1.0)
        return t.unsqueeze(0).unsqueeze(-1).expand(1, th, tw, 3).contiguous().float().cpu()
    except Exception as exc:
        logger.warning("[CameraAdjust/Mesh] Failed to decode mesh depth PNG: %s", exc)
        return None
