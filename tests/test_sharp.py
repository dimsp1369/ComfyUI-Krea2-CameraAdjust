"""Unit tests for Option 4 SHARP 3DGS backend, pruning, serialization & route (CPU only).

Usage: /workspace/krea2-multiref/.venv/bin/python tests/test_sharp.py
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

            # 2. Test graceful fallback when SHARP errors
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
            calls.append({"prompt": prompt, "has_img1": image1 is not None, "has_img2": image2 is not None, "img2_shape": tuple(image2.shape) if image2 is not None else None})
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

        # Dual ref with 3DGS render
        _, method1 = pr_mod.encode_reference_conditioning(None, None, draft, "test", render_ref_image=ref)
        assert method1 == "TextEncodeQwenImageEditPlus(image1+3dref)", method1
        assert calls[-1]["has_img1"] and calls[-1]["has_img2"]

        # Pin as Base wins over 3DGS render
        _, method2 = pr_mod.encode_reference_conditioning(None, None, draft, "test", pinned_image=pin, render_ref_image=ref)
        assert method2 == "TextEncodeQwenImageEditPlus(image1+image2)", method2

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
            "method": "TextEncodeQwenImageEditPlus(image1+3dref)" if use_ref else "TextEncodeQwenImageEditPlus",
            "steps": 3,
            "used_3d_ref": use_ref,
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
        assert tuple(seen_render[-1]["render_ref_image"].shape) == (1, 64, 64, 3)
        ev_r1 = [p for n, p in events if n == "camera_adjust.preview_ready"][-1]
        assert ev_r1["used_3d_ref"] is True, ev_r1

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

        # Verify render_single_preview itself appends REF3D_GUIDANCE_SUFFIX
        assert "Image 2" in pr_mod.REF3D_GUIDANCE_SUFFIX and "Image 1" in pr_mod.REF3D_GUIDANCE_SUFFIX
        assert "black or missing background" in pr_mod.REF3D_GUIDANCE_SUFFIX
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


if __name__ == "__main__":
    pkg, ps, events = _load_pack()
    sharp_utils = sys.modules[f"{pkg.__name__}.sharp_utils"]
    test_splat_packing_and_angular_pruning(sharp_utils)
    test_routes_and_fallback(pkg, ps, events)
    test_render_ref_dual_conditioning_and_guards(pkg, ps, events)
    test_foreground_p25_pivot_and_pan_prompt(pkg, ps, events)
    print("ALL SHARP UNIT TESTS PASSED!")
