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


if __name__ == "__main__":
    pkg, ps, events = _load_pack()
    sharp_utils = sys.modules[f"{pkg.__name__}.sharp_utils"]
    test_splat_packing_and_angular_pruning(sharp_utils)
    test_routes_and_fallback(pkg, ps, events)
    print("ALL SHARP UNIT TESTS PASSED!")
