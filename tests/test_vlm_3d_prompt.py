"""Unit tests for post-angle VLM prompt generation from the rotated 3D view.

Usage: python tests/test_vlm_3d_prompt.py
"""
import asyncio
import base64
import importlib.util
import io
import os
import subprocess
import sys
import threading
import time
import types

import numpy as np
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
PASSED = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError(f"FAIL: {name} {detail}")
    PASSED.append(name)
    print("PASS:", name)


def _load_pack():
    class _FakePromptServer:
        instance = None

        def __init__(self):
            self.routes = web.RouteTableDef()
            _FakePromptServer.instance = self

        def send_sync(self, event, payload, sid=None):
            pass

    srv_mod = types.ModuleType("server")
    srv_mod.PromptServer = _FakePromptServer
    sys.modules["server"] = srv_mod
    _FakePromptServer()
    pkg_name = "camadj_vlm3d_test"
    spec = importlib.util.spec_from_file_location(pkg_name, os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)
    return pkg, _FakePromptServer.instance


def _img_b64(color, size=(64, 48), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_comparison_image(vu):
    draft = Image.new("RGB", (1024, 512), (200, 30, 30))
    target = Image.new("L", (300, 600), 180)
    comp = vu.make_vlm_comparison_image(draft, target, max_side=512)
    check("comparison is RGB", comp.mode == "RGB", comp.mode)
    # left panel 512x256, right panel 256x512 -> width 512+4+256, height 512+22
    check("comparison dimensions", comp.size == (512 + 4 + 256, 512 + 22), comp.size)
    px = comp.getpixel((512 + 1, 300))
    check("thin dark divider between panels", max(px) < 20, px)
    header = np.asarray(comp)[:22]
    check("header labels drawn (light pixels on dark header)", (header.max(axis=2) > 200).sum() > 20)
    left_lbl = np.asarray(comp)[:22, :200]
    right_lbl = np.asarray(comp)[:22, 516:760]
    check("both header labels present", (left_lbl.max(axis=2) > 200).any() and (right_lbl.max(axis=2) > 200).any())
    check("left panel is the draft (red)", comp.getpixel((10, 22 + 250))[0] > 150)
    check("right panel is the target view (gray)", abs(comp.getpixel((516 + 10, 22 + 10))[0] - 180) < 3)
    small = vu.make_vlm_comparison_image(Image.new("RGB", (100, 80)), Image.new("RGB", (100, 80)))
    check("small panels are upscaled to max_side", small.size == (512 + 4 + 512, 410 + 22), small.size)
    ten = torch.zeros((1, 40, 60, 3))
    c2 = vu.make_vlm_comparison_image(ten, ten)
    check("tensor draft accepted", c2.mode == "RGB")


def test_clean(vu):
    c = vu._clean_vlm_generated_prompt
    check("strip think block", c("<think>reasoning\nhere</think>\nRear view of a woman.") == "Rear view of a woman.")
    check("strip dangling think", c("blah blah</think>Rear view of a woman.") == "Rear view of a woman.")
    check("strip unclosed think -> empty", c("<think>still thinking") == "")
    check("strip quotes", c('"Rear view of a woman in black."') == "Rear view of a woman in black.")
    check("strip curly quotes", c("\u201cRear view of a woman.\u201d") == "Rear view of a woman.")
    check("strip markdown fence", c("\u0060\u0060\u0060\nRear view of a woman.\n\u0060\u0060\u0060") == "Rear view of a woman.")
    check("strip Prompt: prefix", c("Prompt: Rear view of a woman.") == "Rear view of a woman.")
    check("strip preamble", c("Here is the prompt: \"Rear view of a woman.\"") == "Rear view of a woman.")
    check("collapse whitespace", c("Rear   view\n\nof a woman.") == "Rear view of a woman.")
    check("None -> empty", c(None) == "")


def test_instructions(vu):
    sysp, user = vu.build_vlm_prompt_request(scene_prompt="woman with blue eyes and red lipstick, looking at camera",
                                             yaw=-135, pitch=20, zoom=10, view_kind="3d_mesh")
    both = sysp + "\n" + user
    low = both.lower()
    check("visibility filtering is a top priority rule", "strict visibility filtering" in low and "top priority" in low)
    check("inspect right panel first", "right panel first" in low)
    check("only actually visible details", "actually visible" in low)
    check("forbid copying occluded details", "occluded" in low and "do not copy" in low)
    check("rear view removes eyes/lips/expression", all(k in low for k in ("eyes", "eye color", "lips", "smile", "makeup", "facial expression", "looking at camera")))
    check("rear view describes back of head/hair/shoulders", all(k in low for k in ("back of the head", "hair", "shoulders", "rear silhouette")))
    check("side profile rule", "side profile" in low and "frontal eye-contact" in low)
    check("crop rule omits shoes/heels", "cropped" in low and "shoes/heels" in low)
    check("non-human subjects covered", "non-human" in low)
    check("scene prompt included", "blue eyes and red lipstick" in user)
    check("camera hints included", "yaw=-135" in user and "pitch=+20" in user and "zoom=+10%" in user)
    check("output rules forbid panel/mesh mentions", '"left panel", "right panel"' in user and "clay model" in user)
    _, user_d = vu.build_vlm_prompt_request(view_kind="depth")
    check("depth view described as depth map", "depth map" in user_d.split("\n")[2])


def test_generate_mocked(vu):
    calls = []

    def fake_raw(pil_img, system_prompt, user_text, mode="Auto", vlm_model="Auto", root=None):
        calls.append({"size": pil_img.size, "mode": pil_img.mode, "sys": system_prompt, "user": user_text,
                      "vlm_model": vlm_model, "route_mode": mode})
        return {"text": "<think>x</think>**Prompt:** \"Rear three-quarter view of the woman, seen from behind.\"",
                "backend": "gguf", "model": "fake.gguf"}, ""

    orig = vu._run_vlm_raw_selected
    vu._run_vlm_raw_selected = fake_raw
    try:
        draft = torch.zeros((1, 48, 64, 3))
        draft[..., 0] = 0.8
        target = Image.new("RGB", (64, 48), (120, 120, 120))
        res = vu.generate_prompt_from_3d_view(draft, target, scene_prompt="a woman", yaw=-135, pitch=20,
                                              vlm_model="GGUF: fake", view_kind="3d_mesh", mode="Off")
        check("generate ok", res.get("ok") is True, res)
        check("generate cleans output", res.get("prompt") == "Rear three-quarter view of the woman, seen from behind.", res.get("prompt"))
        check("generate reports model/view/elapsed", res.get("model") == "fake.gguf" and res.get("view_kind") == "3d_mesh" and "elapsed_s" in res)
        check("side-by-side composite sent to VLM", len(calls) == 1 and calls[0]["size"][0] > calls[0]["size"][1] and calls[0]["mode"] == "RGB", calls)
        check("selected vlm_model forwarded", calls[0]["vlm_model"] == "GGUF: fake")
        check("vlm_mode Off routed as Auto for explicit generation", vu.normalize_vlm_mode(calls[0]["route_mode"]) != vu.VLM_OFF)
        check("instructions carry visibility filtering", "STRICT VISIBILITY FILTERING" in calls[0]["user"])

        vu._run_vlm_raw_selected = lambda *a, **k: (None, "no model")
        res = vu.generate_prompt_from_3d_view(draft, target)
        check("unavailable VLM -> ok False with error", res.get("ok") is False and "VLM" in res.get("error", ""), res)

        vu._run_vlm_raw_selected = lambda *a, **k: ({"text": "<think>only reasoning</think>", "model": "m"}, "")
        res = vu.generate_prompt_from_3d_view(draft, target)
        check("empty VLM answer -> ok False", res.get("ok") is False, res)

        def boom(*a, **k):
            raise RuntimeError("boom")
        vu._run_vlm_raw_selected = boom
        res = vu.generate_prompt_from_3d_view(draft, target)
        check("exception -> ok False", res.get("ok") is False and "boom" in res.get("error", ""), res)
        res = vu.generate_prompt_from_3d_view(draft, None)
        check("missing target -> ok False", res.get("ok") is False)
    finally:
        vu._run_vlm_raw_selected = orig


def test_routes_and_auto(nodes_mod, vu, ps):
    calls = []

    def fake_gen(draft, target, scene_prompt="", yaw=0.0, pitch=0.0, zoom=0.0, pan_x=0.0, pan_y=0.0,
                 vlm_model="Auto", view_kind="3d_mesh", mode="Auto", root=None):
        px = target.getpixel((0, 0))
        calls.append({"draft": tuple(draft.shape), "color": px, "scene": scene_prompt, "yaw": yaw,
                      "vlm_model": vlm_model, "kind": view_kind, "thread": threading.current_thread().name})
        if px == (1, 2, 3):
            return {"ok": False, "error": "simulated failure", "view_kind": view_kind}
        return {"ok": True, "prompt": f"VLM PROMPT {view_kind} {px}", "elapsed_s": 0.1, "model": "fake", "view_kind": view_kind}

    orig = vu.generate_prompt_from_3d_view
    vu.generate_prompt_from_3d_view = fake_gen
    nodes_mod.resolve_depth_map = lambda image, depth_mode, external_depth=None: (None, "off")
    vu.analyze_draft_viewpoint = lambda *a, **k: None  # no real VLM / downloads during the pause
    import sys as _sys
    mesh_mod = _sys.modules[nodes_mod.__package__ + ".mesh_utils"] if nodes_mod.__package__ else None
    if mesh_mod is None:
        import camadj_vlm3d_test.mesh_utils as mesh_mod
    import numpy as np
    _verts = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    _faces = np.array([[0, 1, 2]], dtype=np.uint32)
    _packed = mesh_mod.pack_cmsh(_verts, np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (3, 1)), _faces)
    mesh_mod.predict_lowpoly_mesh = lambda image, progress_cb=None, **k: {
        "mesh_bytes": _packed, "mesh_meta": {"mesh_vertex_count": 3, "mesh_face_count": 1}}
    clay = _img_b64((250, 0, 0))
    depth = _img_b64((0, 0, 250))
    fail = _img_b64((1, 2, 3))
    img = torch.full((1, 48, 64, 3), 0.4)
    node = nodes_mod.InteractiveCameraAdjust()

    async def _run():
        app = web.Application()
        app.add_routes(ps.routes)
        async with TestClient(TestServer(app)) as client:
            r = await client.post("/camera_adjust/vlm_prompt", json={"node_id": "nope", "clay_b64": clay})
            check("vlm_prompt unknown node -> 404", r.status == 404)

            out = {}

            def _w():
                out["r"] = node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode="Off",
                                        scene_prompt="stored scene", node_id="71")
            t = threading.Thread(target=_w, daemon=True)
            t.start()
            deadline = time.time() + 5
            while time.time() < deadline and "71" not in nodes_mod._node_states:
                await asyncio.sleep(0.03)
            await asyncio.sleep(0.05)
            calls.clear()
            r = await client.post("/camera_adjust/vlm_prompt", json={
                "node_id": "71", "yaw": -135, "pitch": 20, "clay_b64": clay, "depth_b64": depth,
                "vlm_model": "GGUF: chosen", "scene_prompt": "ui scene"})
            j = await r.json()
            check("vlm_prompt works while paused", r.status == 200 and j["ok"] is True, j)
            check("vlm_prompt prefers clay over depth", calls and calls[0]["color"] == (250, 0, 0) and j["view_kind"] == "3d_mesh", calls)
            check("vlm_prompt uses request scene_prompt + vlm_model", calls[0]["scene"] == "ui scene" and calls[0]["vlm_model"] == "GGUF: chosen" and calls[0]["yaw"] == -135)
            check("vlm_prompt runs off the event loop thread", calls[0]["thread"] != threading.main_thread().name, calls[0]["thread"])
            check("vlm_prompt works with vlm_mode Off (explicit button)", j["ok"] is True)
            r = await client.post("/camera_adjust/vlm_prompt", json={"node_id": "71", "depth_b64": depth})
            j = await r.json()
            check("vlm_prompt depth fallback", j["ok"] is True and calls[-1]["color"] == (0, 0, 250) and j["view_kind"] == "depth", j)
            r = await client.post("/camera_adjust/vlm_prompt", json={"node_id": "71"})
            check("vlm_prompt without view -> 400", r.status == 400)

            calls.clear()
            await client.post("/camera_adjust/resume", json={"node_id": "71", "horizontal": 90, "depth_capture_b64": depth})
            t.join(timeout=5)
            check("vlm_mode Off: Play does not auto-run VLM", len(calls) == 0 and not out["r"][2].startswith("VLM PROMPT"), out["r"][2][:80])

            r = await client.post("/camera_adjust/vlm_prompt", json={"node_id": "71", "clay_b64": clay})
            j = await r.json()
            check("vlm_prompt works in cached replay state", r.status == 200 and j["ok"] is True, j)
            check("cached state uses stored scene_prompt when none sent", calls[-1]["scene"] == "stored scene", calls[-1])

            async def replay(nid, payload, vlm_mode):
                body = {"node_id": nid}
                body.update(payload)
                await client.post("/camera_adjust/set_pending_angle", json=body)
                return node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode=vlm_mode, node_id=nid)

            calls.clear()
            r = await replay("71", {"horizontal": 80, "depth_capture_b64": depth, "custom_prompt": "My VLM text from button",
                                    "custom_prompt_edited": False, "vlm_prompt_used": True, "prompt_edited": False}, "Off")
            check("button VLM prompt used on Render Angle even if vlm_mode Off", r[2] == "My VLM text from button" and len(calls) == 0, r[2])

            calls.clear()
            r = await replay("71", {"horizontal": -120, "clay_b64": clay, "depth_capture_b64": depth,
                                    "custom_prompt": "template", "custom_prompt_edited": False, "vlm_prompt_used": False},
                             "Auto (Fastest Local QwenVL)")
            check("auto VLM on Render Angle when vlm_mode != Off", r[2].startswith("VLM PROMPT 3d_mesh") and len(calls) == 1, r[2])

            calls.clear()
            r = await replay("71", {"horizontal": -120, "clay_b64": clay, "custom_prompt": "already written",
                                    "custom_prompt_edited": False, "vlm_prompt_used": True}, "Auto (Fastest Local QwenVL)")
            check("auto VLM skipped when prompt already VLM-generated", r[2] == "already written" and len(calls) == 0, r[2])

            calls.clear()
            r = await replay("71", {"horizontal": -120, "clay_b64": clay, "custom_prompt": "hand edited",
                                    "custom_prompt_edited": True, "prompt_edited": True}, "Auto (Fastest Local QwenVL)")
            check("auto VLM skipped when user edited prompt", r[2] == "hand edited" and len(calls) == 0, r[2])

            calls.clear()
            r = await replay("71", {"horizontal": -120, "clay_b64": fail, "custom_prompt_edited": False}, "Auto (Fastest Local QwenVL)")
            check("auto VLM failure falls back to template", len(calls) == 1 and not r[2].startswith("VLM PROMPT") and len(r[2]) > 10, r[2][:80])

            calls.clear()
            r = await replay("71", {"horizontal": -120, "depth_capture_b64": depth, "depth_is_mesh": True}, "Auto (Fastest Local QwenVL)")
            check("auto VLM uses rotated depth when no clay", len(calls) == 1 and calls[0]["color"] == (0, 0, 250), calls)

            calls.clear()
            r = await replay("71", {"horizontal": -120}, "Auto (Fastest Local QwenVL)")
            check("auto VLM skipped without any view", len(calls) == 0)

            calls.clear()
            r = await replay("71", {"horizontal": 0, "clay_b64": clay}, "Auto (Fastest Local QwenVL)")
            check("auto VLM skipped on neutral angle", len(calls) == 0 and r[3] == 1)

            out2 = {}

            def _w2():
                out2["r"] = node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode="Auto (Fastest Local QwenVL)", node_id="72")
            t2 = threading.Thread(target=_w2, daemon=True)
            t2.start()
            deadline = time.time() + 5
            while time.time() < deadline and "72" not in nodes_mod._node_states:
                await asyncio.sleep(0.03)
            await asyncio.sleep(0.3)
            calls.clear()
            await client.post("/camera_adjust/resume", json={"node_id": "72", "horizontal": 100, "clay_b64": clay,
                                                             "custom_prompt_edited": False, "vlm_prompt_used": False})
            t2.join(timeout=30)
            check("auto VLM on Play (paused resume) when vlm_mode != Off", "r" in out2 and out2["r"][2].startswith("VLM PROMPT 3d_mesh"), out2.get("r", [None]*4)[2])

    try:
        asyncio.run(_run())
    finally:
        vu.generate_prompt_from_3d_view = orig
        nodes_mod.clear_scene_cache()


def test_js():
    js_path = os.path.join(PACK, "web", "js", "camera_adjust.js")
    js = open(js_path, encoding="utf-8").read()
    proc = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
    check("node --check camera_adjust.js", proc.returncode == 0, proc.stderr)
    check("renderClayDataURL defined", "renderClayDataURL(state, maxSize = 512)" in js)
    i = js.index("renderClayDataURL(state, maxSize = 512)")
    body = js[i:i + 1400]
    check("renderClayDataURL renders shaded clay (depthMode false)", "this.render(yaw, pitch, zoom, panX, panY, outW, outH, false)" in body)
    check("renderClayDataURL restores previous canvas size", "prevW, prevH, false" in body)
    check("VLM Prompt button present", 'data-role="vlm-prompt-btn"' in js and "VLM Prompt</button>" in js)
    check("VLM prompt status label present", 'data-role="vlm-prompt-status"' in js and "VLM writing prompt..." in js and "VLM prompt ready" in js)
    check("button calls /camera_adjust/vlm_prompt", '"/camera_adjust/vlm_prompt"' in js)
    check("button sends vlm_model widget value", "vlm_model: getVlmModelFromNode()" in js)
    check("payload carries clay_b64 + vlm_prompt_used + prompt_edited", "clay_b64:" in js and "vlm_prompt_used:" in js and "prompt_edited:" in js)
    check("VLM prompt kept until angle changes", "vlmPromptIsCurrent()" in js and "currentAngleKey()" in js)
    check("Live Preview UI removed", "render-preview" not in js and "scheduleLivePreview" not in js)
    check("no WebGL2 context requested by mesh renderer", 'getContext("webgl2"' not in js)


def main():
    pkg, ps = _load_pack()
    import camadj_vlm3d_test.vlm_utils as vu
    import camadj_vlm3d_test.nodes as nodes_mod
    test_comparison_image(vu)
    test_clean(vu)
    test_instructions(vu)
    test_generate_mocked(vu)
    test_routes_and_auto(nodes_mod, vu, ps)
    test_js()
    print(f"\n{len(PASSED)}/{len(PASSED)} checks passed")
    print("ALL VLM 3D PROMPT TESTS PASSED!")


if __name__ == "__main__":
    main()
