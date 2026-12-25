"""Unit tests for Option 4 SHARP 3DGS backend, pruning, serialization & route (CPU only).

Usage: SHARP_NO_DOWNLOAD=1 python tests/test_sharp.py
"""
import asyncio
import importlib.util
import os
import struct
import sys
import threading
import time
import types

import numpy as np
import torch
from aiohttp import web

os.environ["SHARP_NO_DOWNLOAD"] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)


def _load_pack():
    events = []

    class _FakePromptServer:
        instance = None

        def __init__(self):
            self.routes = web.RouteTableDef()
            self.app = web.Application()
            _FakePromptServer.instance = self

        def send_sync(self, event, payload, sid=None):
            events.append((event, payload))

    srv_mod = types.ModuleType("server")
    srv_mod.PromptServer = _FakePromptServer
    sys.modules["server"] = srv_mod
    _FakePromptServer()

    pkg_name = "camadj_sharp_test"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        os.path.join(PACK, "__init__.py"),
        submodule_search_locations=[PACK],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)
    return pkg, _FakePromptServer.instance, events


def test_splat_packing_and_angular_pruning(sharp_utils):
    # Construct 100 foreground splats (z=3, small scale=0.02) + 100 background splats (z=60, huge scale=0.4)
    # Angular size s/z: foreground = 0.02/3 = 0.00667, background = 0.4/60 = 0.00667 (comparable!)
    # Naive volume pruning would drop ALL 100 foreground splats; angular keeps both!
    rng = np.random.default_rng(42)
    n_fg, n_bg = 100, 100
    pos_fg = np.column_stack([rng.uniform(-0.3, 0.3, n_fg), rng.uniform(-0.3, 0.3, n_fg), np.full(n_fg, 3.0)])
    pos_bg = np.column_stack([rng.uniform(-5, 5, n_bg), rng.uniform(-5, 5, n_bg), np.full(n_bg, 60.0)])
    pos = np.vstack([pos_fg, pos_bg]).astype(np.float32)

    scl_fg = np.full((n_fg, 3), 0.022, dtype=np.float32)
    scl_bg = np.full((n_bg, 3), 0.40, dtype=np.float32)
    scl = np.vstack([scl_fg, scl_bg])

    quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_fg + n_bg, 1))
    col = np.vstack([np.full((n_fg, 3), 0.8, dtype=np.float32), np.full((n_bg, 3), 0.2, dtype=np.float32)])
    opa = np.full(n_fg + n_bg, 0.9, dtype=np.float32)

    # Inject 2 bad rows (NaN and behind-camera)
    pos[0, 0] = np.nan
    pos[1, 2] = -2.0

    packed = sharp_utils.gaussians_to_splat_bytes(
        pos=pos, scl=scl, quat=quat, col_srgb=col, opa=opa,
        f_px=1000.0, width=1024, height=1024, max_splats=100,
    )
    assert packed["splat_count"] == 100, packed["splat_count"]
    assert packed["bytes_size"] == 100 * 32, packed["bytes_size"]
    assert len(packed["splat_bytes"]) == 100 * 32

    # Verify foreground splats survived angular pruning!
    zs = [struct.unpack_from("<f", packed["splat_bytes"], i * 32 + 8)[0] for i in range(100)]
    n_fg_kept = sum(1 for z in zs if z < 10.0)
    assert n_fg_kept > 50, f"Expected angular pruning to preserve foreground splats, got {n_fg_kept}"
    # Verify pivot_z is anchored near foreground (harmonic mean ~5.7m, NOT background 60m)
    assert 3.0 <= packed["pivot_z"] <= 12.0, f"Unexpected pivot_z={packed['pivot_z']}"
    # Verify quaternion [1,0,0,0] quantized to [255, 128, 128, 128]
    q0 = struct.unpack_from("<BBBB", packed["splat_bytes"], 28)
    assert q0 == (255, 128, 128, 128), f"Bad quat packing: {q0}"
    print(f"PASS: test_splat_packing_and_angular_pruning (fg_kept={n_fg_kept}/100, pivot_z={packed['pivot_z']:.2f}m)")


def test_routes_and_fallback(pkg, ps, events):
    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    sharp_mod = sys.modules[f"{pkg.__name__}.sharp_utils"]
    node = nodes_mod.InteractiveCameraAdjust()

    ps.app.add_routes(ps.routes)
    img = torch.rand(1, 128, 128, 3)

    # 1. Mock predict_splat -> verify /camera_adjust/splat/{node_id} serves binary bytes & clears on resume
    fake_bytes = b"\x00" * (16 * 32)
    orig_predict = sharp_mod.predict_splat
    sharp_mod.predict_splat = lambda _img: {
        "splat_bytes": fake_bytes,
        "splat_count": 16,
        "total_count": 32,
        "bytes_size": len(fake_bytes),
        "width": 128,
        "height": 128,
        "focal_px": 125.0,
        "pivot_z": 4.2,
        "dtype": "fp16",
        "inference_s": 0.45,
        "total_s": 1.05,
        "peak_vram_gb": 5.0,
    }

    async def _run():
        from aiohttp.test_utils import TestServer, TestClient
        async with TestClient(TestServer(ps.app)) as client:
            # 404 when no paused node
            r0 = await client.get("/camera_adjust/splat/999")
            assert r0.status == 404, r0.status

            # Start execute() on background thread
            events.clear()
            out_box = {}
            def _worker():
                out_box["res"] = node.execute(
                    image=img,
                    pause_mode="Always Pause",
                    depth_mode="Off (2.5D Only)",
                    vlm_mode="Off (Relative Prompts)",
                    preview_3d_mode="3DGS (SHARP)",
                    node_id="42",
                )
            t = threading.Thread(target=_worker, daemon=True)
            t.start()

            # Wait for splat_ready WS event
            deadline = time.time() + 5.0
            ready_ev = None
            while time.time() < deadline:
                for ev_name, payload in events:
                    if ev_name == "camera_adjust.splat_ready" and payload.get("node_id") == "42":
                        ready_ev = payload
                        break
                if ready_ev:
                    break
                await asyncio.sleep(0.05)
            assert ready_ev is not None, f"Never got splat_ready; events={[e[0] for e in events]}"
            assert ready_ev["splat_count"] == 16 and ready_ev["sharp_dtype"] == "fp16"

            # Fetch binary .splat
            r1 = await client.get("/camera_adjust/splat/42")
            assert r1.status == 200, r1.status
            assert r1.content_type == "application/octet-stream"
            assert r1.headers.get("X-Splat-Count") == "16"
            body = await r1.read()
            assert body == fake_bytes

            # State endpoint reflects splat metadata
            rs = await client.get("/camera_adjust/state?node_id=42")
            st = await rs.json()
            assert st["splat_ready"] is True and st["splat_pivot_z"] == 4.2

            # Resume -> clears splat bytes immediately (404)
            rr = await client.post("/camera_adjust/resume", json={"node_id": "42", "skipped": True})
            assert rr.status == 200
            t.join(timeout=3.0)
            assert not t.is_alive()
            assert out_box["res"][4] == 1  # skipped -> switch_index 1

            r2 = await client.get("/camera_adjust/splat/42")
            assert r2.status == 404, r2.status
            print("PASS: test_routes_and_splat_serve")

            # 2. Test graceful fallback when SHARP errors (clear cache from test 1 so SHARP re-runs)
            nodes_mod.clear_scene_cache()
            def _boom(_img):
                raise RuntimeError("simulated OOM")
            sharp_mod.predict_splat = _boom
            events.clear()
            def _worker2():
                out_box["res2"] = node.execute(
                    image=img,
                    pause_mode="Always Pause",
                    depth_mode="Off (2.5D Only)",
                    vlm_mode="Off (Relative Prompts)",
                    preview_3d_mode="3DGS (SHARP)",
                    node_id="43",
                )
            t2 = threading.Thread(target=_worker2, daemon=True)
            t2.start()
            deadline = time.time() + 5.0
            err_ev = None
            while time.time() < deadline:
                for ev_name, payload in events:
                    if ev_name == "camera_adjust.splat_status" and payload.get("node_id") == "43":
                        err_ev = payload
                        break
                if err_ev:
                    break
                await asyncio.sleep(0.05)
            assert err_ev is not None and err_ev["splat_status"] == "error"
            assert "simulated OOM" in err_ev["sharp_error"]
            await client.post("/camera_adjust/resume", json={"node_id": "43", "skipped": True})
            t2.join(timeout=3.0)
            assert out_box["res2"][4] == 1
            print("PASS: test_sharp_error_fallback_to_25d")

            # 3. Test preview_3d_mode="2.5D Depth" skips SHARP completely
            called = []
            sharp_mod.predict_splat = lambda _img: called.append(1)
            events.clear()
            def _worker3():
                out_box["res3"] = node.execute(
                    image=img,
                    pause_mode="Always Pause",
                    depth_mode="Off (2.5D Only)",
                    vlm_mode="Off (Relative Prompts)",
                    preview_3d_mode="2.5D Depth",
                    node_id="44",
                )
            t3 = threading.Thread(target=_worker3, daemon=True)
            t3.start()
            await asyncio.sleep(0.15)
            await client.post("/camera_adjust/resume", json={"node_id": "44", "skipped": True})
            t3.join(timeout=3.0)
            assert called == [], "SHARP should not run when preview_3d_mode='2.5D Depth'"
            print("PASS: test_25d_mode_skips_sharp")

    try:
        asyncio.run(_run())
    finally:
        sharp_mod.predict_splat = orig_predict




def test_render_ref_dual_conditioning_and_guards(pkg, ps, events):
    import base64, io
    from PIL import Image
    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    pr_mod = sys.modules[f"{pkg.__name__}.prerender_utils"]

    # Create a fake 1:1 PNG data URI
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (20, 120, 200)).save(buf, format="PNG")
    ref_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # 1. Test encode_reference_conditioning precedence & TextEncodeQwenImageEditPlus wiring
    calls = []
    class _FakeQwen:
        @staticmethod
        def execute(clip, prompt, vae=None, image1=None, image2=None):
            calls.append({
                "prompt": prompt,
                "has_img1": image1 is not None,
                "has_img2": image2 is not None,
                "img1_mean": float(image1.mean().item()) if image1 is not None else None,
                "img2_mean": float(image2.mean().item()) if image2 is not None else None,
                "img2_shape": tuple(image2.shape) if image2 is not None else None,
            })
            return ([[torch.zeros(1, 2, 2), {}]],)

    qwen_mod = types.ModuleType("comfy_extras.nodes_qwen")
    qwen_mod.TextEncodeQwenImageEditPlus = _FakeQwen
    ce_mod = types.ModuleType("comfy_extras")
    ce_mod.nodes_qwen = qwen_mod
    prev_ce = sys.modules.get("comfy_extras")
    prev_q = sys.modules.get("comfy_extras.nodes_qwen")
    sys.modules["comfy_extras"] = ce_mod
    sys.modules["comfy_extras.nodes_qwen"] = qwen_mod

    try:
        draft = torch.zeros(1, 64, 64, 3)
        ref = torch.ones(1, 64, 64, 3) * 0.5
        pin = torch.ones(1, 64, 64, 3) * 0.9

        # Dual ref with 3DGS render -> SWAPPED roles: image1 = 3DGS (0.5), image2 = draft (0.0)
        _, method1 = pr_mod.encode_reference_conditioning(None, None, draft, "test", render_ref_image=ref)
        assert method1 == "TextEncodeQwenImageEditPlus(3dref+draft)", method1
        assert calls[-1]["has_img1"] and calls[-1]["has_img2"]
        assert abs(calls[-1]["img1_mean"] - 0.5) < 1e-4, calls[-1]
        assert abs(calls[-1]["img2_mean"] - 0.0) < 1e-4, calls[-1]

        # Pin as Base wins over 3DGS render (keeps draft=image1, pin=image2)
        _, method2 = pr_mod.encode_reference_conditioning(None, None, draft, "test", pinned_image=pin, render_ref_image=ref)
        assert method2 == "TextEncodeQwenImageEditPlus(image1+image2)", method2
        assert abs(calls[-1]["img1_mean"] - 0.0) < 1e-4, calls[-1]
        assert abs(calls[-1]["img2_mean"] - 0.9) < 1e-4, calls[-1]

        # No ref -> image1 only
        _, method3 = pr_mod.encode_reference_conditioning(None, None, draft, "test")
        assert method3 == "TextEncodeQwenImageEditPlus", method3
        assert calls[-1]["has_img1"] and not calls[-1]["has_img2"]
    finally:
        if prev_ce is None: sys.modules.pop("comfy_extras", None)
        else: sys.modules["comfy_extras"] = prev_ce
        if prev_q is None: sys.modules.pop("comfy_extras.nodes_qwen", None)
        else: sys.modules["comfy_extras.nodes_qwen"] = prev_q

    # 2. Verify cache tag guards: <=85° eligible, >85° ignored, pinned ignored, distinct cache key
    st_unpinned = {"pinned_image": None, "pin_generation": 0}
    st_pinned = {"pinned_image": torch.zeros(1, 8, 8, 3), "pin_generation": 1}
    tag_ok = nodes_mod._render_ref_tag(st_unpinned, {"yaw": 45.0, "render_ref_b64": ref_b64})
    tag_edge = nodes_mod._render_ref_tag(st_unpinned, {"yaw": -85.0, "render_ref_b64": ref_b64})
    tag_rear = nodes_mod._render_ref_tag(st_unpinned, {"yaw": 86.0, "render_ref_b64": ref_b64})
    tag_pin = nodes_mod._render_ref_tag(st_pinned, {"yaw": 30.0, "render_ref_b64": ref_b64})
    assert tag_ok.startswith("3d:") and tag_edge.startswith("3d:")
    assert tag_rear == "", f"Rear yaw >85 should drop ref tag, got {tag_rear}"
    assert tag_pin == "", f"Pinned state should drop 3DGS ref tag, got {tag_pin}"
    k_no = nodes_mod._preview_cache_key(30.0, 0.0, 0.0, "p", st_unpinned)
    k_yes = nodes_mod._preview_cache_key(30.0, 0.0, 0.0, "p", st_unpinned, ref_tag=tag_ok)
    assert k_no != k_yes, "3D Ref cache key must differ from draft-only cache key"

    # 3. Verify _process_preview_request passes decoded render_ref_image & prompt suffix and returns used_3d_ref
    seen_render = []
    orig_rsp = pr_mod.render_single_preview
    def _fake_rsp(**kw):
        seen_render.append(kw)
        use_ref = kw.get("pinned_image") is None and kw.get("render_ref_image") is not None
        return {
            "image": torch.zeros(1, 64, 64, 3),
            "width": 64,
            "height": 64,
            "elapsed": 0.12,
            "method": "TextEncodeQwenImageEditPlus(3dref+draft)" if use_ref else "TextEncodeQwenImageEditPlus",
            "steps": 3,
            "used_3d_ref": use_ref,
            "denoise": float(kw.get("preview_3d_denoise", 0.70)) if use_ref else 1.0,
        }
    pr_mod.render_single_preview = _fake_rsp
    try:
        state = {
            "node_id": "99",
            "width": 64,
            "height": 64,
            "preview_cache": {},
            "preview_size": 384,
            "preview_steps": 3,
            "preview_depth_enabled": False,
            "pinned_image": None,
            "pin_generation": 0,
            "draft_image": torch.zeros(1, 64, 64, 3),
            "live_ctx": {"model": None, "clip": None, "vae": None, "negative": None, "image": torch.zeros(1, 64, 64, 3)},
            "latest_preview": None,
            "rendering_request_id": None,
        }
        events.clear()
        nodes_mod._process_preview_request(state, {
            "request_id": "r1",
            "yaw": 35.0,
            "pitch": 5.0,
            "zoom": 0.0,
            "prompt": "Orbit right",
            "render_ref_b64": ref_b64,
        })
        assert seen_render[-1]["render_ref_image"] is not None
        assert tuple(seen_render[-1]["render_ref_image"].shape) == (1, 64, 64, 4)
        ev_r1 = [p for n, p in events if n == "camera_adjust.preview_ready"][-1]
        assert ev_r1["used_3d_ref"] is True, ev_r1
        assert abs(ev_r1["denoise"] - 0.70) < 1e-3, ev_r1

        # Rear view >85 deg must drop render_ref_image
        events.clear()
        nodes_mod._process_preview_request(state, {
            "request_id": "r2",
            "yaw": 120.0,
            "pitch": 0.0,
            "zoom": 0.0,
            "prompt": "Orbit behind",
            "render_ref_b64": ref_b64,
        })
        assert seen_render[-1]["render_ref_image"] is None
        ev_r2 = [p for n, p in events if n == "camera_adjust.preview_ready"][-1]
        assert ev_r2["used_3d_ref"] is False, ev_r2

        # Verify REF3D_GUIDANCE_SUFFIX reflects swapped roles (Image 1 = 3DGS canvas, Image 2 = draft ref)
        assert "Image 1" in pr_mod.REF3D_GUIDANCE_SUFFIX and "Image 2" in pr_mod.REF3D_GUIDANCE_SUFFIX
        assert "from Image 1" in pr_mod.REF3D_GUIDANCE_SUFFIX
        assert "Image 2 to restore" in pr_mod.REF3D_GUIDANCE_SUFFIX

        # Verify cache tag distinguishes preview_3d_denoise steps (0.02 quantum)
        t_82 = nodes_mod._render_ref_tag(st_unpinned, {"yaw": 30.0, "render_ref_b64": ref_b64, "preview_3d_denoise": 0.82})
        t_82b = nodes_mod._render_ref_tag(st_unpinned, {"yaw": 30.0, "render_ref_b64": ref_b64, "preview_3d_denoise": 0.822})
        t_74 = nodes_mod._render_ref_tag(st_unpinned, {"yaw": 30.0, "render_ref_b64": ref_b64, "preview_3d_denoise": 0.74})
        assert t_82 == t_82b and t_82 != t_74, (t_82, t_82b, t_74)
    finally:
        pr_mod.render_single_preview = orig_rsp

    print("PASS: test_render_ref_dual_conditioning_and_guards")




def test_foreground_p25_pivot_and_pan_prompt(pkg, ps, events):
    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    sharp_mod = sys.modules[f"{pkg.__name__}.sharp_utils"]

    # 1. Foreground 25th percentile pivot_z: 30% foreground at 3.0m, 70% background at 55.0m
    n_fg, n_bg = 300, 700
    rng = np.random.default_rng(7)
    pos_fg = np.column_stack([rng.uniform(-0.4, 0.4, n_fg), rng.uniform(-0.4, 0.4, n_fg), np.full(n_fg, 3.0)])
    pos_bg = np.column_stack([rng.uniform(-8, 8, n_bg), rng.uniform(-8, 8, n_bg), np.full(n_bg, 55.0)])
    pos = np.vstack([pos_fg, pos_bg]).astype(np.float32)
    opa = np.full(n_fg + n_bg, 0.85, dtype=np.float32)
    pivot_z, z10, z50, z90 = sharp_mod._compute_pivot_z(pos, opa, 1000.0, 1024, 1024)
    assert 2.8 <= pivot_z <= 3.5, f"Expected p25 pivot_z near 3.0m foreground, got {pivot_z:.2f}m (p50={z50:.1f}m)"

    # 2. Pan prompt phrases & thresholds
    p_neu = nodes_mod.build_camera_prompt(0.0, 0.0, 0.0, pan_x=5.0, pan_y=-5.0)
    assert p_neu == "", f"Small pan below threshold should stay neutral, got {p_neu!r}"
    p_r = nodes_mod.build_camera_prompt(0.0, 0.0, 0.0, pan_x=25.0, pan_y=0.0)
    assert "shift camera right" in p_r.lower() and "left side" in p_r.lower(), p_r
    p_l = nodes_mod.build_camera_prompt(0.0, 0.0, 0.0, pan_x=-25.0, pan_y=0.0)
    assert "shift camera left" in p_l.lower() and "right side" in p_l.lower(), p_l
    p_u = nodes_mod.build_camera_prompt(0.0, 0.0, 0.0, pan_x=0.0, pan_y=30.0)
    assert "shift camera upward" in p_u.lower() and "lower in the frame" in p_u.lower(), p_u
    p_d = nodes_mod.build_camera_prompt(0.0, 0.0, 0.0, pan_x=0.0, pan_y=-30.0)
    assert "shift camera downward" in p_d.lower() and "higher in the frame" in p_d.lower(), p_d

    # 3. _is_neutral_preview_request & _preview_cache_key pan sensitivity
    assert nodes_mod._is_neutral_preview_request({"yaw": 0.0, "pitch": 0.0, "zoom": 0.0, "pan_x": 0.0, "pan_y": 0.0}) is True
    assert nodes_mod._is_neutral_preview_request({"yaw": 0.0, "pitch": 0.0, "zoom": 0.0, "pan_x": 10.0, "pan_y": 0.0}) is False
    st = {"pinned_image": None, "pin_generation": 0}
    k0 = nodes_mod._preview_cache_key(20.0, 0.0, 0.0, "p", st)
    k1 = nodes_mod._preview_cache_key(20.0, 0.0, 0.0, "p", st, pan_x=15.0, pan_y=0.0)
    k2 = nodes_mod._preview_cache_key(20.0, 0.0, 0.0, "p", st, pan_x=0.0, pan_y=-15.0)
    assert k0 != k1 and k0 != k2 and k1 != k2, "Pan shifts must produce distinct cache keys"
    print(f"PASS: test_foreground_p25_pivot_and_pan_prompt (pivot_z={pivot_z:.2f}m vs p50={z50:.1f}m)")


def test_three_part_3dgs_upgrade(pkg, ps, events):
    import asyncio, base64, io, threading, time
    from aiohttp.test_utils import TestClient, TestServer
    from PIL import Image

    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    pr_mod = sys.modules[f"{pkg.__name__}.prerender_utils"]
    sharp_mod = sys.modules[f"{pkg.__name__}.sharp_utils"]

    # 1. fill_3dgs_holes: RGBA voids filled with neighboring scene color, opaque sharp pixels preserved
    rgba = torch.zeros(1, 64, 64, 4, dtype=torch.float32)
    rgba[:, :, :, 0] = 0.2
    rgba[:, :, :, 1] = 0.6
    rgba[:, :, :, 2] = 0.9
    rgba[:, :, :, 3] = 1.0
    # Punch a transparent disocclusion hole (RGB=0, alpha=0) in the center
    rgba[:, 20:44, 20:44, :] = 0.0
    filled = pr_mod.fill_3dgs_holes(rgba)
    assert tuple(filled.shape) == (1, 64, 64, 3)
    # Opaque border must stay exact
    assert torch.allclose(filled[:, 0:10, 0:10, :], rgba[:, 0:10, 0:10, :3], atol=1e-4)
    # Hole center must be smoothly filled with neighbor blue-cyan (NOT pure black)
    hole_rgb = filled[:, 28:36, 28:36, :]
    assert float(hole_rgb[..., 1].mean()) > 0.50 and float(hole_rgb[..., 2].mean()) > 0.80, hole_rgb.mean(dim=(0,1,2))

    # Sparse RGBA with draft_image fallback
    sparse = torch.zeros(1, 64, 64, 4, dtype=torch.float32)
    draft_warm = torch.zeros(1, 64, 64, 3, dtype=torch.float32)
    draft_warm[..., 0] = 0.85
    draft_warm[..., 1] = 0.45
    draft_warm[..., 2] = 0.25
    filled_fb = pr_mod.fill_3dgs_holes(sparse, draft_image=draft_warm)
    assert float(filled_fb[..., 0].mean()) > 0.75, filled_fb.mean(dim=(0,1,2))

    # RGB fallback: dark normal photo with <0.5% black pixels is untouched
    dark_ok = torch.full((1, 32, 32, 3), 0.05)
    assert torch.allclose(pr_mod.fill_3dgs_holes(dark_ok), dark_ok)
    # RGB fallback: large pure-black void gets filled
    rgb_hole = torch.full((1, 48, 48, 3), 0.7)
    rgb_hole[:, 16:32, 16:32, :] = 0.0
    rgb_filled = pr_mod.fill_3dgs_holes(rgb_hole)
    assert float(rgb_filled[:, 22:26, 22:26, :].mean()) > 0.55

    # 2. render_single_preview: VAE-encoded 3DGS init-latent (both 4D and 5D QwenImageVAE) + denoise
    sampler_calls = []
    vae_calls = []
    qwen_calls = []

    class _FakeQwen:
        @staticmethod
        def execute(clip, prompt, vae=None, image1=None, image2=None):
            qwen_calls.append({"img1_m": float(image1.mean()), "img2_m": float(image2.mean()) if image2 is not None else None})
            return ([[torch.zeros(1, 2, 2), {}]],)

    qwen_mod = types.ModuleType("comfy_extras.nodes_qwen")
    qwen_mod.TextEncodeQwenImageEditPlus = _FakeQwen
    ce_mod = types.ModuleType("comfy_extras")
    ce_mod.nodes_qwen = qwen_mod
    prev_ce = sys.modules.get("comfy_extras")
    prev_q = sys.modules.get("comfy_extras.nodes_qwen")
    sys.modules["comfy_extras"] = ce_mod
    sys.modules["comfy_extras.nodes_qwen"] = qwen_mod

    prev_nodes = sys.modules.get("nodes")
    comfy_nodes_mod = prev_nodes if prev_nodes is not None else types.ModuleType("nodes")
    sys.modules["nodes"] = comfy_nodes_mod
    orig_ksampler = getattr(comfy_nodes_mod, "common_ksampler", None)
    def _fake_ksampler(model, seed, steps, cfg, sampler, sched, pos, neg, latent, denoise=1.0):
        sampler_calls.append({"shape": tuple(latent["samples"].shape), "denoise": denoise})
        return (latent,)
    comfy_nodes_mod.common_ksampler = _fake_ksampler

    def _make_vae(five_d=False):
        class _V:
            def encode(self, pixels):
                vae_calls.append(tuple(pixels.shape))
                h, w = int(pixels.shape[1]), int(pixels.shape[2])
                if five_d:
                    return torch.full((1, 16, 1, h // 8, w // 8), 0.33)
                return torch.full((1, 16, h // 8, w // 8), 0.33)
            def decode(self, samples):
                return torch.full((1, 64, 64, 3), 0.4)
        return _V()

    try:
        d_img = torch.full((1, 64, 64, 3), 0.1)
        out_5d = pr_mod.render_single_preview(
            model=object(), clip=object(), vae=_make_vae(five_d=True), negative=[[torch.zeros(1, 1), {}]],
            draft_image=d_img, prompt="Orbit", preview_size=64, preview_steps=3,
            render_ref_image=rgba, preview_3d_denoise=0.78,
        )
        assert out_5d["used_3d_ref"] is True and abs(out_5d["denoise"] - 0.78) < 1e-3
        assert len(vae_calls) == 1 and len(sampler_calls[-1]["shape"]) == 5
        assert abs(sampler_calls[-1]["denoise"] - 0.78) < 1e-4
        # image1 was filled 3DGS (high mean), image2 was draft (0.1)
        assert qwen_calls[-1]["img1_m"] > 0.45 and abs(qwen_calls[-1]["img2_m"] - 0.1) < 1e-3

        # 4D standard VAE also works
        out_4d = pr_mod.render_single_preview(
            model=object(), clip=object(), vae=_make_vae(five_d=False), negative=[[torch.zeros(1, 1), {}]],
            draft_image=d_img, prompt="Orbit", preview_size=64, preview_steps=3,
            render_ref_image=rgba, preview_3d_denoise=0.82,
        )
        assert len(sampler_calls[-1]["shape"]) == 4 and abs(sampler_calls[-1]["denoise"] - 0.82) < 1e-4

        # denoise=1.0 skips VAE init-latent and uses EmptyLatent
        vae_before = len(vae_calls)
        out_full = pr_mod.render_single_preview(
            model=object(), clip=object(), vae=_make_vae(five_d=True), negative=[[torch.zeros(1, 1), {}]],
            draft_image=d_img, prompt="Orbit", preview_size=64, preview_steps=3,
            render_ref_image=rgba, preview_3d_denoise=1.0,
        )
        assert len(vae_calls) == vae_before and abs(out_full["denoise"] - 1.0) < 1e-4
    finally:
        if orig_ksampler is None: delattr(comfy_nodes_mod, "common_ksampler")
        else: comfy_nodes_mod.common_ksampler = orig_ksampler
        if prev_nodes is None: sys.modules.pop("nodes", None)
        else: sys.modules["nodes"] = prev_nodes
        if prev_ce is None: sys.modules.pop("comfy_extras", None)
        else: sys.modules["comfy_extras"] = prev_ce
        if prev_q is None: sys.modules.pop("comfy_extras.nodes_qwen", None)
        else: sys.modules["comfy_extras.nodes_qwen"] = prev_q

    # 3. Pass 2 output swap & denoise socket (index 5)
    assert nodes_mod.InteractiveCameraAdjust.RETURN_TYPES == ("IMAGE", "IMAGE", "IMAGE", "STRING", "INT", "FLOAT")
    assert nodes_mod.InteractiveCameraAdjust.RETURN_NAMES == ("image", "preview_image", "depth_map", "camera_prompt", "switch_index", "denoise")

    # Build a real RGBA PNG with transparent center hole
    pil_rgba = Image.new("RGBA", (64, 64), (30, 180, 220, 255))
    for yy in range(22, 42):
        for xx in range(22, 42):
            pil_rgba.putpixel((xx, yy), (0, 0, 0, 0))
    buf = io.BytesIO()
    pil_rgba.save(buf, format="PNG")
    rgba_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    orig_pred = sharp_mod.predict_splat
    sharp_mod.predict_splat = lambda _img: {"splat_bytes": b"", "splat_count": 0, "pivot_z": 4.0, "dtype": "fp16", "elapsed": 0.01}

    async def _run_pass2():
        node = nodes_mod.InteractiveCameraAdjust()
        draft = torch.full((1, 64, 64, 3), 0.15)
        from aiohttp import web as _aio_web
        fresh_app = _aio_web.Application()
        for _r in ps.app.router.routes():
            if _r.method == "POST":
                fresh_app.router.add_post(_r.resource.canonical, _r.handler)
        async with TestClient(TestServer(fresh_app)) as client:
            # Case A: 3D Ref active (yaw=35 <= 85) -> image=filled 3DGS, preview_image=draft, denoise=0.76
            res_box = {}
            def _w1():
                res_box["a"] = node.execute(
                    image=draft, pause_mode="Always Pause", depth_mode="Off (2.5D Only)",
                    vlm_mode="Off (Relative Prompts)", preview_3d_mode="2.5D Depth", node_id="70",
                )
            t1 = threading.Thread(target=_w1, daemon=True); t1.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "70", "horizontal": 35.0, "vertical": 0.0, "zoom": 0.0,
                "use_3d_ref": True, "render_ref_b64": rgba_b64, "preview_3d_denoise": 0.76,
            })
            t1.join(timeout=3.0)
            out_a = res_box["a"]
            assert len(out_a) == 6
            assert out_a[4] == 2
            assert abs(out_a[5] - 0.76) < 1e-4, out_a[5]
            assert float(out_a[0][:, 28:36, 28:36, 2].mean()) > 0.70  # hole filled cyan/blue
            assert torch.allclose(out_a[1], draft, atol=1e-5)  # slot 1 = original crisp draft

            # Case B: Rear yaw >85 deg -> no swap, image=draft, denoise=1.0
            def _w2():
                res_box["b"] = node.execute(
                    image=draft, pause_mode="Always Pause", depth_mode="Off (2.5D Only)",
                    vlm_mode="Off (Relative Prompts)", preview_3d_mode="2.5D Depth", node_id="71",
                )
            t2 = threading.Thread(target=_w2, daemon=True); t2.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "71", "horizontal": 120.0, "vertical": 0.0, "zoom": 0.0,
                "use_3d_ref": True, "render_ref_b64": rgba_b64, "preview_3d_denoise": 0.76,
            })
            t2.join(timeout=3.0)
            out_b = res_box["b"]
            assert out_b[4] == 2 and abs(out_b[5] - 1.0) < 1e-5
            assert torch.allclose(out_b[0], draft, atol=1e-5)

    try:
        asyncio.run(_run_pass2())
    finally:
        sharp_mod.predict_splat = orig_pred



    # 4. 3DGS-faithful prompt (zero VLM angle guesswork), default denoise 0.70, no suffix duplication, Py<->JS parity
    import json, subprocess
    assert abs(pr_mod.DEFAULT_PREVIEW_3D_DENOISE - 0.70) < 1e-6, pr_mod.DEFAULT_PREVIEW_3D_DENOISE

    profile_card = {
        "subject": "cyberpunk woman",
        "draft_orientation": "profile_facing_right",
        "secondary_objects": "sleek black sports car",
        "front_details": "glowing cyan eyes, smirk",
        "rear_details": "short neon pink hair, jacket",
        "side_details": "full side profile silhouette",
        "top_details": "car hood from above",
        "style_summary": "short neon-pink hair, black bodysuit with neon green piping, rainy night neon palette",
    }
    raw_sp = (
        "wide cinematic 16:9 shot, sleek sports car in the foreground, megacity in the background, "
        "woman with glowing cyan eyes and smirk, black bodysuit with neon green piping, rainy night neon."
    )

    p3d = nodes_mod.build_3dref_prompt(scene_prompt=raw_sp, scene_card=profile_card)
    low3 = p3d.lower()
    assert "image 1" in low3 and "image 2" in low3, p3d
    assert "faithfully re-render and refine the exact 3d camera viewpoint" in low3, p3d
    assert "neon green piping" in low3, p3d
    # Must contain ZERO VLM orientation-bucket guesses, while preserving the user's full scene_prompt
    for bad in ("front three-quarter", "rear three-quarter", "side profile", "direct rear"):
        assert bad not in low3, f"Unexpected VLM angle guess {bad!r} in 3DGS-faithful prompt: {p3d}"
    assert "eyes" in low3 and "smirk" in low3 and "neon green piping" in low3, p3d
    assert "\n\n" in p3d, p3d

    # Without style_summary, raw_sp is still preserved intact (only camera conflicts stripped)
    p3d_san = nodes_mod.build_3dref_prompt(scene_prompt=raw_sp, scene_card=None)
    assert p3d_san == p3d, (p3d_san, p3d)

    # _effective_preview_prompt switches cleanly: 3DGS-faithful inside ±85° w/ render_ref_b64, VLM angle outside
    st_eff = {
        "pinned_image": None,
        "scene_prompt": raw_sp,
        "scene_card": profile_card,
        "prompt_style": "Universal Edit (Preserve Scene)",
        "draft_orientation": None,
    }
    ep_in = nodes_mod._effective_preview_prompt(st_eff, {"yaw": 30.0, "pitch": 5.0, "zoom": 0.0, "prompt": "", "render_ref_b64": rgba_b64})
    assert ep_in == p3d, (ep_in, p3d)
    ep_out = nodes_mod._effective_preview_prompt(st_eff, {"yaw": 120.0, "pitch": 5.0, "zoom": 0.0, "prompt": "", "render_ref_b64": rgba_b64})
    assert "reverse-angle" in ep_out.lower() and ep_out != p3d, ep_out
    ep_off = nodes_mod._effective_preview_prompt(st_eff, {"yaw": 30.0, "pitch": 5.0, "zoom": 0.0, "prompt": "", "render_ref_b64": ""})
    assert ep_off != p3d and ("profile" in ep_off.lower() or "three-quarter" in ep_off.lower()), ep_off

    # render_single_preview does NOT duplicate REF3D_GUIDANCE_SUFFIX when prompt already references Image 1 & Image 2
    seen_qwen = []
    class _FakeQwen2:
        @staticmethod
        def execute(clip, prompt, vae=None, image1=None, image2=None):
            seen_qwen.append(prompt)
            return ([[torch.zeros(1, 2, 2), {}]],)
    qwen_mod2 = types.ModuleType("comfy_extras.nodes_qwen")
    qwen_mod2.TextEncodeQwenImageEditPlus = _FakeQwen2
    ce_mod2 = types.ModuleType("comfy_extras")
    ce_mod2.nodes_qwen = qwen_mod2
    prev_ce2 = sys.modules.get("comfy_extras")
    prev_q2 = sys.modules.get("comfy_extras.nodes_qwen")
    prev_n2 = sys.modules.get("nodes")
    sys.modules["comfy_extras"] = ce_mod2
    sys.modules["comfy_extras.nodes_qwen"] = qwen_mod2
    cn2 = prev_n2 if prev_n2 is not None else types.ModuleType("nodes")
    orig_ks2 = getattr(cn2, "common_ksampler", None)
    cn2.common_ksampler = lambda m, s, st, c, sm, sc, p, n, l, denoise=1.0: (l,)
    sys.modules["nodes"] = cn2
    try:
        pr_mod.render_single_preview(
            model=object(), clip=object(), vae=_make_vae(five_d=False), negative=[[torch.zeros(1, 1), {}]],
            draft_image=torch.full((1, 64, 64, 3), 0.1), prompt=p3d, preview_size=64, preview_steps=3,
            render_ref_image=rgba,
        )
        assert seen_qwen[-1] == p3d, f"Suffix was duplicated! got={seen_qwen[-1]!r}"
        pr_mod.render_single_preview(
            model=object(), clip=object(), vae=_make_vae(five_d=False), negative=[[torch.zeros(1, 1), {}]],
            draft_image=torch.full((1, 64, 64, 3), 0.1), prompt="Plain edit", preview_size=64, preview_steps=3,
            render_ref_image=rgba,
        )
        assert pr_mod.REF3D_GUIDANCE_SUFFIX in seen_qwen[-1]
    finally:
        if orig_ks2 is None: delattr(cn2, "common_ksampler")
        else: cn2.common_ksampler = orig_ks2
        if prev_n2 is None: sys.modules.pop("nodes", None)
        else: sys.modules["nodes"] = prev_n2
        if prev_ce2 is None: sys.modules.pop("comfy_extras", None)
        else: sys.modules["comfy_extras"] = prev_ce2
        if prev_q2 is None: sys.modules.pop("comfy_extras.nodes_qwen", None)
        else: sys.modules["comfy_extras.nodes_qwen"] = prev_q2

    # Exact Python <-> JS parity on build_3dref_prompt vs build3dRefPrompt
    cases_3d = [
        (raw_sp, profile_card, "Universal Edit (Preserve Scene)"),
        (raw_sp, None, "Universal Edit (Preserve Scene)"),
        ("", profile_card, "Universal Edit (Preserve Scene)"),
        ("", None, "Universal Edit (Preserve Scene)"),
        (raw_sp, profile_card, "Camera Only (Short)"),
    ]
    js_code = (
        "const fs = require('fs');\n"
        "const src = fs.readFileSync('web/js/camera_adjust.js', 'utf8');\n"
        "const s = src.indexOf('const YAW_EPS');\n"
        "const e = src.indexOf('// WebGL Shader Sources');\n"
        "const fn = new Function(src.slice(s, e) + '; return build3dRefPrompt;')();\n"
        "const cases = " + json.dumps(cases_3d) + ";\n"
        "console.log(JSON.stringify(cases.map(c => fn(c[0], c[1], c[2]))));\n"
    )
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proc = subprocess.run(["node", "-e", js_code], cwd=repo_root, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    js_out = json.loads(proc.stdout)
    for c, jp in zip(cases_3d, js_out):
        pp = nodes_mod.build_3dref_prompt(c[0], c[1], c[2])
        assert pp == jp, f"Mismatch for {c}:\nPY: {pp}\nJS: {jp}"

    # Verify Pass 2 output camera_prompt uses build_3dref_prompt when 3D Ref is active
    async def _run_p2_prompt():
        node = nodes_mod.InteractiveCameraAdjust()
        draft = torch.full((1, 64, 64, 3), 0.15)
        from aiohttp import web as _aio_web
        from aiohttp.test_utils import TestClient as _TC, TestServer as _TS
        fapp = _aio_web.Application()
        for _r in ps.app.router.routes():
            if _r.method == "POST":
                fapp.router.add_post(_r.resource.canonical, _r.handler)
        async with _TC(_TS(fapp)) as client:
            rb = {}
            def _w():
                rb["res"] = node.execute(
                    image=draft, pause_mode="Always Pause", depth_mode="Off (2.5D Only)",
                    vlm_mode="Off", preview_3d_mode="2.5D Depth", scene_prompt=raw_sp, node_id="81",
                )
            t = threading.Thread(target=_w, daemon=True); t.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "81", "horizontal": 30.0, "vertical": 5.0, "zoom": 0.0,
                "use_3d_ref": True, "render_ref_b64": rgba_b64,
            })
            t.join(timeout=3.0)
            out = rb["res"]
            assert out[3] == p3d_san, out[3]
            assert abs(out[5] - 0.70) < 1e-4, out[5]
    asyncio.run(_run_p2_prompt())

    print("PASS: test_three_part_3dgs_upgrade")



def test_3dgs_depth_export_and_slot2(pkg, ps, events):
    import base64, io
    from PIL import Image
    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    pr_mod = sys.modules[f"{pkg.__name__}.prerender_utils"]
    sharp_mod = sys.modules[f"{pkg.__name__}.sharp_utils"]

    # 1. Build RGBA inverse-depth PNG: left=near (white 235), right=far (black 20), center=disoccluded void (alpha=0)
    pil_d = Image.new("RGBA", (64, 64), (20, 20, 20, 255))
    for yy in range(64):
        for xx in range(32):
            pil_d.putpixel((xx, yy), (235, 235, 235, 255))
    # Inject transparent hole inside the near/left half and a small seam in the right half
    for yy in range(24, 40):
        for xx in range(8, 24):
            pil_d.putpixel((xx, yy), (0, 0, 0, 0))
    for yy in range(28, 36):
        for xx in range(44, 52):
            pil_d.putpixel((xx, yy), (0, 0, 0, 0))
    buf = io.BytesIO()
    pil_d.save(buf, format="PNG")
    depth_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # Decode & verify shape, [0, 1] range, polarity (near=white > far=black), and hole fill
    out_d = pr_mod.decode_3dgs_depth_b64(depth_b64, 96, 128)
    assert out_d is not None and tuple(out_d.shape) == (1, 96, 128, 3), None if out_d is None else out_d.shape
    assert out_d.dtype == torch.float32
    assert float(out_d.min().item()) >= 0.0 and float(out_d.max().item()) <= 1.0
    # Left (near) is white (>0.85), right (far) is black (<0.15)
    near_mean = float(out_d[:, 10:20, 4:20, :].mean().item())
    far_mean = float(out_d[:, 10:20, 100:120, :].mean().item())
    assert near_mean > 0.85 and far_mean < 0.15, (near_mean, far_mean)
    # Disoccluded void inside near half must be filled with near depth (NOT hard #000000!)
    hole_near_mean = float(out_d[:, 44:52, 24:40, :].mean().item())
    assert hole_near_mean > 0.55, f"Expected near void to be hole-filled, got {hole_near_mean}"
    # Disoccluded seam inside far half stays low/far
    hole_far_mean = float(out_d[:, 44:52, 90:100, :].mean().item())
    assert hole_far_mean < 0.35, f"Expected far void to stay dark/far, got {hole_far_mean}"
    # Grayscale equality across RGB
    assert torch.allclose(out_d[..., 0], out_d[..., 1], atol=1e-6)
    assert torch.allclose(out_d[..., 1], out_d[..., 2], atol=1e-6)

    # Graceful handling of invalid / empty b64
    assert pr_mod.decode_3dgs_depth_b64(None, 64, 64) is None
    assert pr_mod.decode_3dgs_depth_b64("", 64, 64) is None
    assert pr_mod.decode_3dgs_depth_b64("data:image/png;base64,!!!NOT_BASE64!!!", 64, 64) is None

    # 2. Verify InteractiveCameraAdjust slot 2 (depth_map) behavior:
    #    - Moved + depth_capture_b64 (even with 3D Ref: Off!) -> returns rotated 3DGS depth on slot 2
    #    - Neutral camera -> keeps original Pass 1 depth_map on slot 2
    #    - Skipped -> keeps original Pass 1 depth_map on slot 2
    orig_pred = sharp_mod.predict_splat
    sharp_mod.predict_splat = lambda _img: {"splat_bytes": b"", "splat_count": 0, "pivot_z": 4.0, "dtype": "fp16", "elapsed": 0.01}

    async def _run_depth_slot():
        from aiohttp import web as _aio_web
        from aiohttp.test_utils import TestClient as _TC, TestServer as _TS
        node = nodes_mod.InteractiveCameraAdjust()
        draft = torch.full((1, 64, 64, 3), 0.25)
        orig_depth = torch.linspace(0.0, 1.0, 64).view(1, 64, 1, 1).expand(1, 64, 64, 3).contiguous()
        fapp = _aio_web.Application()
        for _r in ps.app.router.routes():
            if _r.method == "POST":
                fapp.router.add_post(_r.resource.canonical, _r.handler)
        async with _TC(_TS(fapp)) as client:
            # A: Moved + 3D Ref Off + depth_capture_b64 -> slot 2 is rotated 3DGS depth; slot 0 is crisp draft!
            rb = {}
            def _wa():
                rb["a"] = node.execute(
                    image=draft, depth_map=orig_depth, pause_mode="Always Pause",
                    depth_mode="External depth_map", vlm_mode="Off", preview_3d_mode="2.5D Depth", node_id="90",
                )
            ta = threading.Thread(target=_wa, daemon=True); ta.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "90", "horizontal": 30.0, "vertical": 0.0, "zoom": 0.0,
                "use_3d_ref": False, "depth_capture_b64": depth_b64,
            })
            ta.join(timeout=3.0)
            oa = rb["a"]
            assert torch.allclose(oa[0], draft, atol=1e-5)  # crisp draft on slot 0 when 3D Ref Off
            assert float(oa[2][:, 10:20, 4:16, :].mean()) > 0.85  # rotated near=white on slot 2
            assert float(oa[2][:, 10:20, 48:60, :].mean()) < 0.15  # rotated far=black on slot 2
            assert abs(oa[5] - 1.0) < 1e-5  # denoise=1.0 when 3D Ref Off

            # B: Neutral camera -> keeps original Pass 1 depth_map even if depth_capture_b64 passed
            def _wb():
                rb["b"] = node.execute(
                    image=draft, depth_map=orig_depth, pause_mode="Always Pause",
                    depth_mode="External depth_map", vlm_mode="Off", preview_3d_mode="2.5D Depth", node_id="91",
                )
            tb = threading.Thread(target=_wb, daemon=True); tb.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "91", "horizontal": 0.0, "vertical": 0.0, "zoom": 0.0,
                "use_3d_ref": False, "depth_capture_b64": depth_b64,
            })
            tb.join(timeout=3.0)
            assert torch.allclose(rb["b"][2], orig_depth, atol=1e-4), float(rb["b"][2].mean())

            # C: Skipped -> keeps original Pass 1 depth_map
            def _wc():
                rb["c"] = node.execute(
                    image=draft, depth_map=orig_depth, pause_mode="Always Pause",
                    depth_mode="External depth_map", vlm_mode="Off", preview_3d_mode="2.5D Depth", node_id="92",
                )
            tc = threading.Thread(target=_wc, daemon=True); tc.start()
            await asyncio.sleep(0.1)
            await client.post("/camera_adjust/resume", json={
                "node_id": "92", "skipped": True, "depth_capture_b64": depth_b64,
            })
            tc.join(timeout=3.0)
            assert torch.allclose(rb["c"][2], orig_depth, atol=1e-4)
            assert rb["c"][4] == 1  # switch_index 1

    try:
        asyncio.run(_run_depth_slot())
    finally:
        sharp_mod.predict_splat = orig_pred
    print("PASS: test_3dgs_depth_export_and_slot2")


if __name__ == "__main__":
    pkg, ps, events = _load_pack()
    sharp_utils = sys.modules[f"{pkg.__name__}.sharp_utils"]
    test_splat_packing_and_angular_pruning(sharp_utils)
    test_routes_and_fallback(pkg, ps, events)
    test_render_ref_dual_conditioning_and_guards(pkg, ps, events)
    test_three_part_3dgs_upgrade(pkg, ps, events)
    test_foreground_p25_pivot_and_pan_prompt(pkg, ps, events)
    test_3dgs_depth_export_and_slot2(pkg, ps, events)
    print("ALL SHARP UNIT TESTS PASSED!")
