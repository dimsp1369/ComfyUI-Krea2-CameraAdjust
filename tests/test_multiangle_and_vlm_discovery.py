"""Unit tests for Fix 1 (multi-angle Pass 2 LRU cache + one-shot pending angle)
and Fix 2 (recursive VLM GGUF/mmproj + HF discovery under models/LLM/).

Usage: SHARP_NO_DOWNLOAD=1 VLM_NO_DOWNLOAD=1 python tests/test_multiangle_and_vlm_discovery.py
"""
import asyncio
import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types

import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

os.environ["SHARP_NO_DOWNLOAD"] = "1"
os.environ["VLM_NO_DOWNLOAD"] = "1"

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

    pkg_name = "camadj_fix_test"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        os.path.join(PACK, "__init__.py"),
        submodule_search_locations=[PACK],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)
    return pkg, _FakePromptServer.instance, events


def _make_depth_b64(left_val=235, right_val=20):
    pil_d = Image.new("RGBA", (64, 64), (right_val, right_val, right_val, 255))
    for yy in range(64):
        for xx in range(32):
            pil_d.putpixel((xx, yy), (left_val, left_val, left_val, 255))
    buf = io.BytesIO()
    pil_d.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_rgb_rgba_b64(rgb=(40, 160, 220)):
    pil_r = Image.new("RGBA", (64, 64), (rgb[0], rgb[1], rgb[2], 255))
    buf = io.BytesIO()
    pil_r.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_lru_cache_and_pending_angle(pkg, ps, events):
    nodes_mod = sys.modules[f"{pkg.__name__}.nodes"]
    sharp_mod = sys.modules[f"{pkg.__name__}.sharp_utils"]
    vlm_mod = sys.modules[f"{pkg.__name__}.vlm_utils"]
    nodes_mod.clear_scene_cache()

    depth_calls = []
    sharp_calls = []
    vlm_calls = []

    orig_resolve_depth = nodes_mod.resolve_depth_map
    orig_predict_splat = sharp_mod.predict_splat
    orig_analyze_vlm = vlm_mod.analyze_draft_viewpoint

    def _fake_depth(image, depth_mode, external_depth=None):
        depth_calls.append(1)
        d = torch.linspace(0.1, 0.9, image.shape[1]).view(1, -1, 1, 1).expand(1, image.shape[1], image.shape[2], 3).contiguous()
        return d, "auto"

    def _fake_splat(image):
        sharp_calls.append(1)
        return {
            "splat_bytes": b"SPLAT" * 64,
            "splat_count": 10,
            "total_count": 20,
            "bytes_size": 320,
            "width": int(image.shape[2]),
            "height": int(image.shape[1]),
            "focal_px": 100.0,
            "pivot_z": 3.5,
            "dtype": "fp16",
            "inference_s": 0.4,
            "total_s": 0.8,
            "peak_vram_gb": 4.2,
        }

    def _fake_vlm(image_tensor, scene_prompt="", mode="", root=None, vlm_model="Auto"):
        vlm_calls.append(1)
        return {
            "subject": "red sports car",
            "draft_orientation": "front_angled_left",
            "front_details": "headlights, grille",
            "rear_details": "taillights, spoiler",
            "side_details": "alloy wheels",
            "top_details": "glass roof",
            "style_summary": "sleek red sports car on rainy neon street",
            "backend": "fake",
            "model": "fake-vlm",
        }

    nodes_mod.resolve_depth_map = _fake_depth
    sharp_mod.predict_splat = _fake_splat
    vlm_mod.analyze_draft_viewpoint = _fake_vlm

    img1 = torch.full((1, 64, 64, 3), 0.2)
    img2 = torch.full((1, 64, 64, 3), 0.5)
    img3 = torch.full((1, 64, 64, 3), 0.8)
    depth_b64 = _make_depth_b64()
    ref_b64 = _make_rgb_rgba_b64((20, 180, 240))

    async def _run():
        app = web.Application()
        app.add_routes(ps.routes)
        node = nodes_mod.InteractiveCameraAdjust()
        async with TestClient(TestServer(app)) as client:
            # 1. First execution pauses, runs depth + SHARP + VLM once
            out_box = {}
            events.clear()

            def _w1():
                out_box["r1"] = node.execute(
                    image=img1,
                    pause_mode="Always Pause",
                    depth_mode="Auto (Depth Anything V2 Small)",
                    vlm_mode="Auto (Fastest Local QwenVL)",
                    preview_3d_mode="3DGS (SHARP)",
                    scene_prompt="red sports car",
                    node_id="101",
                )

            t1 = threading.Thread(target=_w1, daemon=True)
            t1.start()
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if len(sharp_calls) == 1 and len(vlm_calls) == 1:
                    break
                await asyncio.sleep(0.03)
            assert len(depth_calls) == 1 and len(sharp_calls) == 1 and len(vlm_calls) == 1, (depth_calls, sharp_calls, vlm_calls)
            await asyncio.sleep(0.05)

            rr = await client.post("/camera_adjust/resume", json={
                "node_id": "101", "horizontal": 30.0, "vertical": 0.0, "zoom": 0.0,
                "use_3d_ref": False, "depth_capture_b64": depth_b64,
            })
            assert rr.status == 200
            t1.join(timeout=3.0)
            assert not t1.is_alive()
            assert out_box["r1"][4] == 2

            # State endpoint shows cached scene metadata and no pending angle
            rs = await client.get("/camera_adjust/state?node_id=101")
            st = await rs.json()
            assert st["waiting"] is False and st["has_cached_scene"] is True
            assert st["has_pending_angle"] is False
            assert st["last_scene"]["has_splat"] is True
            assert st["last_scene"]["scene_card"]["subject"] == "red sports car"

            # 2. Set one-shot pending angle using alias field names (yaw/pitch/denoise/camera_prompt/ref_capture_b64)
            sp = await client.post("/camera_adjust/set_pending_angle", json={
                "node_id": "101",
                "yaw": -45.0,
                "pitch": 10.0,
                "zoom": 5.0,
                "pan_x": 0.0,
                "pan_y": 0.0,
                "denoise": 0.68,
                "camera_prompt": "Custom cached angle prompt",
                "use_3d_ref": True,
                "ref_capture_b64": ref_b64,
                "depth_capture_b64": depth_b64,
                "skip": False,
            })
            assert sp.status == 200
            sp_json = await sp.json()
            assert sp_json["status"] == "ok" and sp_json["cached"] is True

            # Verify execute() returns IMMEDIATELY without pausing and hits 0.0s cache!
            t0 = time.perf_counter()
            r2 = node.execute(
                image=img1,
                pause_mode="Always Pause",
                depth_mode="Auto (Depth Anything V2 Small)",
                vlm_mode="Auto (Fastest Local QwenVL)",
                preview_3d_mode="3DGS (SHARP)",
                scene_prompt="red sports car",
                node_id="101",
            )
            elapsed = time.perf_counter() - t0
            assert elapsed < 1.0, f"Pending angle replay should not block, took {elapsed:.2f}s"
            assert len(depth_calls) == 1 and len(sharp_calls) == 1 and len(vlm_calls) == 1, (
                "Cache miss! Re-ran heavy stages:", depth_calls, sharp_calls, vlm_calls
            )
            assert r2[3] == "Custom cached angle prompt", r2[3]
            assert r2[4] == 2
            assert abs(r2[5] - 0.68) < 1e-4, r2[5]
            assert torch.allclose(r2[1], img1, atol=1e-5)  # ref swap: slot 1 = draft
            assert float(r2[2][:, 10:20, 4:16, :].mean()) > 0.85  # slot 2 = rotated 3DGS depth

            # 3. One-shot consumed: subsequent normal Run MUST pause again (while still skipping depth/SHARP/VLM!)
            def _w3():
                out_box["r3"] = node.execute(
                    image=img1,
                    pause_mode="Always Pause",
                    depth_mode="Auto (Depth Anything V2 Small)",
                    vlm_mode="Auto (Fastest Local QwenVL)",
                    preview_3d_mode="3DGS (SHARP)",
                    scene_prompt="red sports car",
                    node_id="101",
                )

            t3 = threading.Thread(target=_w3, daemon=True)
            t3.start()
            await asyncio.sleep(0.15)
            assert t3.is_alive(), "Normal Run after one-shot replay MUST pause!"
            assert len(depth_calls) == 1 and len(sharp_calls) == 1 and len(vlm_calls) == 1
            rs2 = await client.get("/camera_adjust/state?node_id=101")
            st2 = await rs2.json()
            assert st2["waiting"] is True and st2["splat_ready"] is True
            await client.post("/camera_adjust/resume", json={"node_id": "101", "skipped": True})
            t3.join(timeout=3.0)
            assert not t3.is_alive()

            # 4. LRU eviction keeps only the last 2 distinct entries
            for idx, im in enumerate((img2, img3), start=2):
                await client.post("/camera_adjust/set_pending_angle", json={"node_id": "101", "skip": True})
                node.execute(
                    image=im, pause_mode="Always Pause",
                    depth_mode="Auto (Depth Anything V2 Small)", vlm_mode="Off",
                    preview_3d_mode="2.5D Depth", scene_prompt=f"p{idx}", node_id="101",
                )
            with nodes_mod._state_lock:
                assert len(nodes_mod._scene_cache) == 2, len(nodes_mod._scene_cache)

    try:
        asyncio.run(_run())
    finally:
        nodes_mod.resolve_depth_map = orig_resolve_depth
        sharp_mod.predict_splat = orig_predict_splat
        vlm_mod.analyze_draft_viewpoint = orig_analyze_vlm
        nodes_mod.clear_scene_cache()

    print("PASS: test_lru_cache_and_pending_angle")


def test_recursive_vlm_discovery(pkg):
    vlm_mod = sys.modules[f"{pkg.__name__}.vlm_utils"]
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        llm_root = os.path.join(models_dir, "LLM")

        def _touch(rel, data=b"GGUF"):
            p = os.path.join(llm_root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
            return p

        # Exact Dmitrii Qwen3.8-27B bare .mmproj layout
        m_q38_dir = _touch("Huihui-Qwen3.8-27B/Huihui-Qwen3.8-27B-abliterated-Q4_K_L.gguf")
        p_q38_dir = _touch("Huihui-Qwen3.8-27B/Huihui-Qwen3.8-27B-abliterated.mmproj")

        # dimsp_tower GGUF layouts
        m_4b = _touch("GGUF/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")
        p_4b = _touch("GGUF/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf")

        m_27_iq4 = _touch("GGUF/Huihui_Qwen3.8_27B/IQ4_XS/Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf")
        p_27_iq4 = _touch("GGUF/Huihui_Qwen3.8_27B/IQ4_XS/mmproj-model-bf16.gguf")

        m_27_q4 = _touch("GGUF/Huihui_Qwen3.8_27B/Q4_K_M/Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M.gguf")
        p_27_q4 = _touch("GGUF/Huihui_Qwen3.8_27B/Q4_K_M/mmproj-model-bf16.gguf")

        m_9b = _touch("GGUF/Qwen/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf")
        p_9b = _touch("GGUF/Huihui-Qwen3.5-9B-abliterated.mmproj-Q8_0.gguf")

        # Hidden .cache entries MUST be ignored
        _touch(".cache/huggingface/download/FakeModel-Q4_K_M.gguf")
        _touch(".cache/huggingface/download/FakeModel.mmproj")

        # Text-only GGUF with no mmproj MUST be ignored
        _touch("TextOnly/Llama-3-8B-Instruct-Q4_K_M.gguf")

        # HuggingFace VLM dirs
        hf_4b = os.path.join(llm_root, "Qwen-VL", "Qwen3.5-4B-heretic-v2")
        os.makedirs(hf_4b, exist_ok=True)
        with open(os.path.join(hf_4b, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}, f)
        open(os.path.join(hf_4b, "model.safetensors"), "wb").write(b"x")

        hf_builtin = os.path.join(llm_root, "Qwen2.5-VL-3B-Instruct")
        os.makedirs(hf_builtin, exist_ok=True)
        with open(os.path.join(hf_builtin, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"architectures": ["Qwen2_5_VLForConditionalGeneration"], "model_type": "qwen2_5_vl"}, f)
        open(os.path.join(hf_builtin, "model.safetensors"), "wb").write(b"x")

        # Test via mocked folder_paths.models_dir (exact Windows ComfyUI code path)
        fp_mod = types.ModuleType("folder_paths")
        fp_mod.models_dir = models_dir
        prev_fp = sys.modules.get("folder_paths")
        sys.modules["folder_paths"] = fp_mod
        try:
            pairs = vlm_mod.discover_vlm_pairs()
            by_model = {p["model"]: p for p in pairs}
            assert len(pairs) == 5, [p["name"] for p in pairs]
            assert by_model[m_q38_dir]["mmproj"] == p_q38_dir
            assert by_model[m_4b]["mmproj"] == p_4b
            assert by_model[m_27_iq4]["mmproj"] == p_27_iq4
            assert by_model[m_27_q4]["mmproj"] == p_27_q4
            assert by_model[m_9b]["mmproj"] == p_9b
            assert not any("FakeModel" in p["model"] or ".cache" in p["model"] for p in pairs)
            assert not any("Llama-3" in p["model"] for p in pairs)

            labels = vlm_mod.list_available_vlm_models()
            assert labels[0] == "Auto"
            assert vlm_mod.VLM_BUILTIN_LABEL in labels
            assert "HF: Qwen-VL/Qwen3.5-4B-heretic-v2" in labels
            assert "GGUF: Huihui-Qwen3.8-27B-abliterated-Q4_K_L" in labels
            assert "GGUF: Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS" in labels
            assert "GGUF: Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_M" in labels
            assert "GGUF: Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M" in labels
            assert "GGUF: Huihui-Qwen3.5-9B-abliterated.Q4_K_M" in labels
            assert not any("FakeModel" in l or "Llama-3" in l for l in labels)

            # resolve_vlm_model works on dropdown label, relative path (fwd/back slash), and absolute path
            r_lbl = vlm_mod.resolve_vlm_model("GGUF: Huihui-Qwen3.8-27B-abliterated-Q4_K_L")
            assert r_lbl is not None and r_lbl["model"] == m_q38_dir and r_lbl["mmproj"] == p_q38_dir
            r_rel = vlm_mod.resolve_vlm_model(r"Huihui-Qwen3.8-27B\Huihui-Qwen3.8-27B-abliterated-Q4_K_L.gguf")
            assert r_rel is not None and r_rel["model"] == m_q38_dir
            r_abs = vlm_mod.resolve_vlm_model(m_27_q4)
            assert r_abs is not None and r_abs["mmproj"] == p_27_q4
            r_hf = vlm_mod.resolve_vlm_model("Qwen-VL/Qwen3.5-4B-heretic-v2")
            assert r_hf is not None and r_hf["path"] == hf_4b
        finally:
            if prev_fp is None:
                sys.modules.pop("folder_paths", None)
            else:
                sys.modules["folder_paths"] = prev_fp

    print("PASS: test_recursive_vlm_discovery")


def test_frontend_upstream_seed_walk_and_cached_flow():
    js_path = os.path.join(PACK, "web", "js", "camera_adjust.js")
    js_code = (
        "const fs = require('fs');\n"
        f"const src = fs.readFileSync({json.dumps(js_path)}, 'utf8');\n"
        "const s = src.indexOf('function findUpstreamSeedControlWidgets(');\n"
        "const e = src.indexOf('// Register ComfyUI Extension');\n"
        "const fn = new Function(src.slice(s, e) + '; return findUpstreamSeedControlWidgets;')();\n"
        "const n1 = { id: 1, inputs: [], widgets: [{ name: 'seed', value: 111 }, { name: 'control_after_generate', value: 'randomize' }] };\n"
        "const n2 = { id: 2, inputs: [{ link: 10 }], widgets: [{ name: 'control_before_generate', value: 'increment' }] };\n"
        "const cam = { id: 3, inputs: [{ link: 11 }], widgets: [{ name: 'control_after_generate', value: 'randomize' }] };\n"
        "const pass2 = { id: 4, inputs: [{ link: 12 }], widgets: [{ name: 'control_after_generate', value: 'randomize' }] };\n"
        "const graphObj = { links: { 10: [10, 1, 0, 2, 0], 11: { origin_id: 2, target_id: 3 }, 12: { origin_id: 3, target_id: 4 } }, _nodes_by_id: { 1: n1, 2: n2, 3: cam, 4: pass2 } };\n"
        "const graphMap = { links: new Map([[10, [10, 1, 0, 2, 0]], [11, { origin_id: 2, target_id: 3 }]]), getNodeById: (id) => ({ 1: n1, 2: n2, 3: cam, 4: pass2 }[id]) };\n"
        "const w1 = fn(cam, graphObj);\n"
        "const w2 = fn(cam, graphMap);\n"
        "const ok1 = w1.length === 2 && w1.includes(n1.widgets[1]) && w1.includes(n2.widgets[0]) && !w1.includes(cam.widgets[0]) && !w1.includes(pass2.widgets[0]);\n"
        "const ok2 = w2.length === 2 && w2.includes(n1.widgets[1]) && w2.includes(n2.widgets[0]);\n"
        "const hasRenderAngle = src.includes('▶ Render Angle') && src.includes('Ready (Cached)') && src.includes('/camera_adjust/set_pending_angle') && src.includes('app.queuePrompt(0, 1)');\n"
        "console.log(JSON.stringify({ ok1, ok2, hasRenderAngle, c1: w1.length, c2: w2.length }));\n"
    )
    proc = subprocess.run(["node", "-e", js_code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    res = json.loads(proc.stdout)
    assert res["ok1"] and res["ok2"] and res["hasRenderAngle"], res
    print("PASS: test_frontend_upstream_seed_walk_and_cached_flow")


if __name__ == "__main__":
    pkg, ps, events = _load_pack()
    test_lru_cache_and_pending_angle(pkg, ps, events)
    test_recursive_vlm_discovery(pkg)
    test_frontend_upstream_seed_walk_and_cached_flow()
    print("ALL MULTI-ANGLE & VLM DISCOVERY TESTS PASSED!")
