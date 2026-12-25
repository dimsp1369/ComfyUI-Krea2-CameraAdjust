"""Apple SHARP single-image 3D Gaussian Splatting helper for ComfyUI-CameraAdjust.

Uses the vendored pure-PyTorch predictor in ./sharp_backend/ (zero gsplat, zero plyfile,
zero CUDA/C++ compilation). Model weights live in ComfyUI/models/sharp/sharp_2572gikvuh.pt
and are auto-downloaded on first use if missing.

Precision:
  Benchmarked on RTX 5070 Ti (Python 3.13, PyTorch 2.9.0+cu130):
    - fp16 autocast: ~0.46 s warm inference, 5.00 GB peak alloc / 6.56 GB reserved,
      mean pos diff vs fp32 = 0.27 (5.5x closer than bf16's 1.49), 100% finite.
    - bf16 autocast: ~0.45 s warm inference, 5.00 GB peak alloc / 6.56 GB reserved.
    - fp32:          ~3.33 s inference,      7.40 GB peak alloc / 11.42 GB reserved.
  Default order tries fp16 autocast first (CUDA), then bf16, then fp32 fallback.
  The predictor stays cached in CPU RAM between pauses (0 MB idle VRAM, ~0.39 s CPU->GPU).

Coordinate convention (verified against original image quadrants, MAE = 0.0126 vs 0.158+ flipped):
  OpenCV camera frame at origin (0, 0, 0), +X right, +Y down, +Z forward.
  Colors are converted from SHARP's linearRGB output to sRGB before packing uint8 RGBA.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger("ComfyUI-CameraAdjust.sharp")

PREVIEW_3D_SHARP = "3DGS (SHARP)"
PREVIEW_3D_DEPTH = "2.5D Depth"
PREVIEW_3D_MODES = [PREVIEW_3D_SHARP, PREVIEW_3D_DEPTH]

DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
DEFAULT_MODEL_FILENAME = "sharp_2572gikvuh.pt"
DEFAULT_MAX_SPLATS = 550_000
DEFAULT_FOCAL_MM = 30.0
INTERNAL_SHAPE = (1536, 1536)

_predictor_lock = threading.Lock()
_cached_predictor = None
_cached_ckpt_path: Optional[str] = None


def normalize_preview_3d_mode(mode: Optional[str]) -> str:
    if isinstance(mode, str) and mode.strip() == PREVIEW_3D_DEPTH:
        return PREVIEW_3D_DEPTH
    return PREVIEW_3D_SHARP


def convert_focallength(width: float, height: float, f_mm: float = DEFAULT_FOCAL_MM) -> float:
    """Convert 35mm-equivalent focal length (mm) to pixels (matching apple/ml-sharp)."""
    return float(f_mm * math.sqrt(width * width + height * height) / math.sqrt(36.0 * 36.0 + 24.0 * 24.0))


def _candidate_model_dirs() -> List[Path]:
    dirs: List[Path] = []
    # 1. ComfyUI folder_paths if running inside ComfyUI
    try:
        import folder_paths  # type: ignore

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            dirs.append(Path(models_dir) / "sharp")
    except Exception:
        pass
    # 2. Repo-relative ComfyUI/custom_nodes/ComfyUI-CameraAdjust -> ComfyUI/models/sharp
    here = Path(__file__).resolve().parent
    dirs.append(here.parent.parent / "models" / "sharp")
    # 3. User cache fallback
    dirs.append(Path.home() / ".cache" / "sharp")
    # Deduplicate preserving order
    unique: List[Path] = []
    seen = set()
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def find_sharp_checkpoint(explicit_path: Optional[str] = None) -> Optional[Path]:
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
    env_path = os.environ.get("SHARP_CHECKPOINT_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    for d in _candidate_model_dirs():
        p = d / DEFAULT_MODEL_FILENAME
        if p.is_file() and p.stat().st_size > 100_000_000:
            return p
    return None


def ensure_sharp_checkpoint(explicit_path: Optional[str] = None) -> Path:
    found = find_sharp_checkpoint(explicit_path)
    if found is not None:
        return found
    if os.environ.get("SHARP_NO_DOWNLOAD", "").strip() in ("1", "true", "yes"):
        raise FileNotFoundError(f"SHARP checkpoint not found and SHARP_NO_DOWNLOAD is set (expected {DEFAULT_MODEL_FILENAME}).")
    target_dir = _candidate_model_dirs()[0]
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / DEFAULT_MODEL_FILENAME
    tmp = dst.with_suffix(".pt.tmp")
    logger.info("[CameraAdjust/SHARP] Downloading checkpoint from %s -> %s", DEFAULT_MODEL_URL, dst)
    try:
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, str(tmp))
        if not tmp.is_file() or tmp.stat().st_size < 100_000_000:
            raise RuntimeError("Downloaded SHARP checkpoint is unexpectedly small or missing.")
        os.replace(str(tmp), str(dst))
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def _get_cached_predictor(ckpt_path: Path):
    """Return a CPU-resident RGBGaussianPredictor cached across pauses (0 MB idle VRAM)."""
    global _cached_predictor, _cached_ckpt_path
    ckpt_str = str(ckpt_path.resolve())
    if _cached_predictor is not None and _cached_ckpt_path == ckpt_str:
        return _cached_predictor

    from .sharp_backend.models import PredictorParams, create_predictor

    t0 = time.perf_counter()
    state_dict = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    predictor = create_predictor(PredictorParams())
    predictor.load_state_dict(state_dict)
    predictor.eval()
    del state_dict
    _cached_predictor = predictor
    _cached_ckpt_path = ckpt_str
    logger.info("[CameraAdjust/SHARP] Loaded predictor into CPU RAM in %.2fs from %s", time.perf_counter() - t0, ckpt_path)
    return _cached_predictor


def clear_cached_predictor() -> None:
    """Release the CPU-cached predictor to reclaim system RAM if needed."""
    global _cached_predictor, _cached_ckpt_path
    with _predictor_lock:
        _cached_predictor = None
        _cached_ckpt_path = None
        gc.collect()


def _to_uint8_hwc(image: Any) -> np.ndarray:
    """Convert ComfyUI IMAGE tensor (B,H,W,C) or (H,W,C) or numpy array to uint8 HWC RGB."""
    if isinstance(image, torch.Tensor):
        t = image.detach().cpu()
        if t.ndim == 4:
            t = t[0]
        if t.dtype.is_floating_point:
            arr = (t.clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype(np.uint8)
        else:
            arr = t.numpy().astype(np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim == 4:
            arr = arr[0]
        if np.issubdtype(arr.dtype, np.floating):
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3+ image, got shape {arr.shape}")
    return np.ascontiguousarray(arr[:, :, :3])


def _is_all_finite(g) -> bool:
    for t in (g.mean_vectors, g.singular_values, g.quaternions, g.colors, g.opacities):
        if not torch.isfinite(t).all().item():
            return False
    return True


def _cast_gaussians_fp32(g):
    return type(g)(
        mean_vectors=g.mean_vectors.float(),
        singular_values=g.singular_values.float(),
        quaternions=g.quaternions.float(),
        colors=g.colors.float(),
        opacities=g.opacities.float(),
    )


def _compute_pivot_z(
    pos: np.ndarray,
    opa: np.ndarray,
    f_px: float,
    width: int,
    height: int,
) -> Tuple[float, float, float, float]:
    """Compute a foreground-focused orbit pivot depth (25th percentile of central splats).

    Uses normalized central coordinates |u| <= 0.35, |v| <= 0.35 (relative to center),
    opacity > 0.25, z > 0.2, with graceful fallback if few central splats match.
    """
    z = pos[:, 2]
    z_safe = np.maximum(z, 1e-4)
    u_norm = (f_px * pos[:, 0] / z_safe) / max(float(width), 1.0)
    v_norm = (f_px * pos[:, 1] / z_safe) / max(float(height), 1.0)

    valid_all = (z > 0.2) & (opa > 0.1) & np.isfinite(z)
    if not np.any(valid_all):
        return 4.0, 2.0, 4.0, 10.0

    z_all = z[valid_all]
    z_p10, z_p50, z_p90 = [float(x) for x in np.percentile(z_all, [10, 50, 90])]

    cx_mask = (
        valid_all
        & (opa > 0.25)
        & (np.abs(u_norm) <= 0.35)
        & (np.abs(v_norm) <= 0.35)
    )
    if int(cx_mask.sum()) >= 64:
        zc = z[cx_mask]
    else:
        cx_fallback = valid_all & (np.abs(u_norm) <= 0.45) & (np.abs(v_norm) <= 0.45)
        zc = z[cx_fallback] if int(cx_fallback.sum()) >= 32 else z_all

    # 25th percentile lands squarely on foreground subjects (e.g. person/car) instead of
    # drifting back toward sky/background walls like the median or harmonic mean.
    p25_z = float(np.percentile(zc, 25))
    pivot_z = float(np.clip(p25_z, 1.0, 40.0))
    return pivot_z, z_p10, z_p50, z_p90


def gaussians_to_splat_bytes(
    pos: np.ndarray,
    scl: np.ndarray,
    quat: np.ndarray,
    col_srgb: np.ndarray,
    opa: np.ndarray,
    f_px: float,
    width: int,
    height: int,
    max_splats: int = DEFAULT_MAX_SPLATS,
    min_opacity: float = 0.02,
) -> Dict[str, Any]:
    """Pack SHARP Gaussians into compact 32-byte .splat binary format with angular importance pruning.

    Each record is 32 bytes (little-endian):
      float32[3] position (x, y, z in OpenCV coords: +x right, +y down, +z forward)
      float32[3] scale    (sx, sy, sz)
      uint8[4]   rgba     (sRGB + opacity in 0..255)
      uint8[4]   rot      (normalized quaternion [w, x, y, z] quantized as round(q*128 + 128))
    """
    pos = np.asarray(pos, dtype=np.float32)
    scl = np.asarray(scl, dtype=np.float32)
    quat = np.asarray(quat, dtype=np.float32)
    col_srgb = np.asarray(col_srgb, dtype=np.float32)
    opa = np.asarray(opa, dtype=np.float32).reshape(-1)
    total_count = int(pos.shape[0])

    # Filter non-finite, behind-camera, or near-invisible splats.
    valid = (
        np.isfinite(pos).all(axis=1)
        & np.isfinite(scl).all(axis=1)
        & np.isfinite(quat).all(axis=1)
        & np.isfinite(col_srgb).all(axis=1)
        & np.isfinite(opa)
        & (pos[:, 2] > 0.1)
        & (opa >= float(min_opacity))
    )
    if not np.all(valid):
        pos = pos[valid]
        scl = scl[valid]
        quat = quat[valid]
        col_srgb = col_srgb[valid]
        opa = opa[valid]

    pivot_z, z_p10, z_p50, z_p90 = _compute_pivot_z(pos, opa, f_px, width, height)

    # Angular screen-space importance: opacity * max_scale / z
    # Unlike volume-weighted pruning (which drops foreground subjects in favor of huge sky splats),
    # dividing by z preserves foreground crispness AND background coverage.
    n = int(pos.shape[0])
    if n > 0:
        z_safe = np.maximum(pos[:, 2], 0.1)
        max_scl = np.max(np.abs(scl), axis=1)
        score = opa * (max_scl / z_safe)
        if max_splats > 0 and n > max_splats:
            # Fast O(N) top-k selection via argpartition, then sort descending.
            part = np.argpartition(score, -max_splats)[-max_splats:]
            order = part[np.argsort(-score[part])]
        else:
            order = np.argsort(-score)
        pos = pos[order]
        scl = np.maximum(scl[order], 1e-6)
        quat = quat[order]
        col_srgb = col_srgb[order]
        opa = opa[order]
        n = int(pos.shape[0])

    # Normalize quaternions (scalar-first [w, x, y, z] — matches antimatter15/splat).
    if n > 0:
        q_norm = np.linalg.norm(quat, axis=1, keepdims=True)
        bad_q = q_norm[:, 0] < 1e-8
        quat_unit = np.where(bad_q[:, None], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), quat / np.maximum(q_norm, 1e-8))
        rot_u8 = np.clip(np.round(quat_unit * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)
        rgb_u8 = np.clip(np.round(np.clip(col_srgb, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        a_u8 = np.clip(np.round(np.clip(opa, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        rgba_u8 = np.concatenate([rgb_u8, a_u8[:, None]], axis=1)

        out = np.empty(n, dtype=[("pos", "<f4", 3), ("scl", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
        out["pos"] = pos
        out["scl"] = scl
        out["rgba"] = rgba_u8
        out["rot"] = rot_u8
        splat_bytes = out.tobytes()
    else:
        splat_bytes = b""

    return {
        "splat_bytes": splat_bytes,
        "splat_count": n,
        "total_count": total_count,
        "bytes_size": len(splat_bytes),
        "pivot_z": pivot_z,
        "z_p10": z_p10,
        "z_p50": z_p50,
        "z_p90": z_p90,
    }


def predict_splat(
    image: Any,
    f_mm: float = DEFAULT_FOCAL_MM,
    max_splats: int = DEFAULT_MAX_SPLATS,
    device: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Apple SHARP on a single image and return compact .splat binary + camera metadata."""
    from .sharp_backend.utils.color_space import linearRGB2sRGB
    from .sharp_backend.utils.gaussians import unproject_gaussians

    t_total0 = time.perf_counter()
    img_u8 = _to_uint8_hwc(image)
    height, width = int(img_u8.shape[0]), int(img_u8.shape[1])
    f_px = convert_focallength(width, height, f_mm=f_mm)

    ckpt = ensure_sharp_checkpoint(checkpoint_path)

    if device is None:
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    # Candidate precision sequence: fp16 autocast first (fastest & closest to fp32 on 5070 Ti).
    if dev.type == "cuda":
        attempts: List[Tuple[str, Optional[torch.dtype]]] = [
            ("fp16", torch.float16),
            ("bf16", torch.bfloat16) if torch.cuda.is_bf16_supported() else ("fp32", None),
            ("fp32", None),
        ]
    else:
        attempts = [("fp32", None)]

    # Deduplicate attempts while preserving order
    seen_att = set()
    uniq_attempts: List[Tuple[str, Optional[torch.dtype]]] = []
    for name, dt in attempts:
        if name not in seen_att:
            seen_att.add(name)
            uniq_attempts.append((name, dt))

    with _predictor_lock:
        predictor = _get_cached_predictor(ckpt)
        peak_vram_gb = 0.0
        used_dtype = "fp32"
        t_inf = 0.0
        gaussians = None
        last_err: Optional[Exception] = None

        try:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)

            predictor.to(dev)

            image_pt = torch.from_numpy(img_u8).float().to(dev).permute(2, 0, 1) / 255.0
            disparity_factor = torch.tensor([f_px / width], dtype=torch.float32, device=dev)
            image_resized = F.interpolate(
                image_pt[None],
                size=(INTERNAL_SHAPE[1], INTERNAL_SHAPE[0]),
                mode="bilinear",
                align_corners=True,
            )

            intrinsics = torch.tensor(
                [
                    [f_px, 0.0, width * 0.5, 0.0],
                    [0.0, f_px, height * 0.5, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=dev,
            )
            intrinsics_resized = intrinsics.clone()
            intrinsics_resized[0] *= INTERNAL_SHAPE[0] / float(width)
            intrinsics_resized[1] *= INTERNAL_SHAPE[1] / float(height)
            eye4 = torch.eye(4, dtype=torch.float32, device=dev)

            for dtype_name, autocast_dt in uniq_attempts:
                try:
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t_inf0 = time.perf_counter()
                    with torch.no_grad():
                        if autocast_dt is not None:
                            with torch.autocast("cuda", dtype=autocast_dt):
                                g_ndc = predictor(image_resized, disparity_factor)
                            g_ndc = _cast_gaussians_fp32(g_ndc)
                        else:
                            g_ndc = predictor(image_resized, disparity_factor)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    t_inf = time.perf_counter() - t_inf0

                    if not _is_all_finite(g_ndc):
                        logger.warning("[CameraAdjust/SHARP] Non-finite outputs in %s; trying fallback.", dtype_name)
                        continue

                    cand = unproject_gaussians(g_ndc, eye4, intrinsics_resized, INTERNAL_SHAPE)
                    if not _is_all_finite(cand):
                        logger.warning("[CameraAdjust/SHARP] Non-finite unprojected outputs in %s; trying fallback.", dtype_name)
                        continue

                    gaussians = cand
                    used_dtype = dtype_name
                    break
                except Exception as exc:
                    last_err = exc
                    logger.warning("[CameraAdjust/SHARP] %s failed (%s: %s); trying fallback.", dtype_name, type(exc).__name__, exc)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

            if gaussians is None:
                raise RuntimeError(f"SHARP inference failed across all dtypes: {last_err}")

            if dev.type == "cuda":
                peak_vram_gb = float(torch.cuda.max_memory_allocated(dev) / 1e9)

            pos = gaussians.mean_vectors[0].detach().cpu().numpy()
            scl = gaussians.singular_values[0].detach().cpu().numpy()
            quat = gaussians.quaternions[0].detach().cpu().numpy()
            col_lin = gaussians.colors[0].detach().cpu().clamp(0.0, 1.0)
            col_srgb = linearRGB2sRGB(col_lin).numpy()
            opa = gaussians.opacities[0].detach().cpu().numpy()
        finally:
            try:
                predictor.to("cpu")
            except Exception:
                pass
            gaussians = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    packed = gaussians_to_splat_bytes(
        pos=pos,
        scl=scl,
        quat=quat,
        col_srgb=col_srgb,
        opa=opa,
        f_px=f_px,
        width=width,
        height=height,
        max_splats=max_splats,
    )
    t_total = time.perf_counter() - t_total0
    logger.info(
        "[CameraAdjust/SHARP] %s: %d/%d splats (%.2f MB), inf=%.2fs total=%.2fs, peak_vram=%.2f GB, pivot_z=%.2f, f_px=%.1f",
        used_dtype,
        packed["splat_count"],
        packed["total_count"],
        packed["bytes_size"] / (1024 * 1024),
        t_inf,
        t_total,
        peak_vram_gb,
        packed["pivot_z"],
        f_px,
    )
    return {
        **packed,
        "width": width,
        "height": height,
        "focal_px": f_px,
        "dtype": used_dtype,
        "inference_s": round(t_inf, 3),
        "total_s": round(t_total, 3),
        "peak_vram_gb": round(peak_vram_gb, 2),
    }
