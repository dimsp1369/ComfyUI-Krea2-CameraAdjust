"""Unit tests for the low-poly 3D mesh backend (CMSH, Hunyuan3D discovery, mesh Z-buffer depth, routes).

Usage: python tests/test_lowpoly_mesh.py
"""
import asyncio
import base64
import importlib.util
import io
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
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
    pkg_name = "camadj_mesh_test"
    spec = importlib.util.spec_from_file_location(pkg_name, os.path.join(PACK, "__init__.py"), submodule_search_locations=[PACK])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = pkg
    spec.loader.exec_module(pkg)
    return pkg, _FakePromptServer.instance, events


def _cube():
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (-0.5, 0.5)], dtype=np.float32) * 3.0 + 7.0
    f = np.array([
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ], dtype=np.int64)
    return v, f


def _png_b64(arr_u8, mode):
    buf = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_cmsh_and_normalize(mu):
    v, f = _cube()
    fv, fn, ff = mu.finalize_mesh(v, f)
    ext = fv.max(axis=0) - fv.min(axis=0)
    center = (fv.max(axis=0) + fv.min(axis=0)) * 0.5
    check("bbox max extent normalized to 1.6", abs(float(ext.max()) - 1.6) < 1e-5, ext)
    check("bbox centered at origin", float(np.abs(center).max()) < 1e-5, center)
    lens = np.linalg.norm(fn, axis=1)
    check("vertex normals are unit length", np.allclose(lens, 1.0, atol=1e-5), lens)
    data = mu.pack_cmsh(fv, fn, ff)
    magic, ver, vc, ic = struct.unpack_from("<4sIII", data, 0)
    check("CMSH header magic/version/counts", magic == b"CMSH" and ver == 1 and vc == len(fv) and ic == ff.size)
    check("CMSH total size", len(data) == 16 + vc * 24 + ic * 4)
    m = mu.unpack_cmsh(data)
    check("CMSH round-trip positions", np.array_equal(m["vertices"], fv.astype(np.float32)))
    check("CMSH round-trip normals", np.array_equal(m["normals"], fn))
    check("CMSH round-trip indices", np.array_equal(m["faces"], ff.astype(np.uint32)))
    try:
        mu.unpack_cmsh(b"XXXX" + data[4:])
        bad = False
    except ValueError:
        bad = True
    check("CMSH rejects bad magic", bad)

    class FakeMesh:
        pass
    fm = FakeMesh()
    fm.vertices = torch.from_numpy(v).unsqueeze(0)
    fm.faces = torch.from_numpy(f).unsqueeze(0)
    fm.vertex_counts = None
    fm.face_counts = None
    fm.normals = None
    data2, meta = mu.convert_comfy_mesh_to_cmsh(fm)
    m2 = mu.unpack_cmsh(data2)
    check("convert_comfy_mesh_to_cmsh handles batched MESH", m2["vertex_count"] == 8 and m2["index_count"] == 36, meta)
    check("MESH conversion meta source", meta.get("mesh_source") == "MESH input")

    # size limit keeps vertices <= 60000 via clustering fallback
    rng = np.random.default_rng(0)
    big_v = rng.normal(size=(70000, 3)).astype(np.float32)
    big_v /= np.linalg.norm(big_v, axis=1, keepdims=True)
    idx = rng.integers(0, 70000, size=(120000, 3))
    lv, lf = mu.limit_mesh_size(big_v, idx, max_vertices=60000)
    check("limit_mesh_size keeps <= 60000 vertices (Uint16 safe)", len(lv) <= 60000 and len(lf) > 0, len(lv))


def _touch(path, size=60_000_000):
    with open(path, "wb") as fh:
        fh.truncate(size)


def test_turbo_checkpoint_lookup(mu):
    os.environ.pop("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT", None)
    with tempfile.TemporaryDirectory() as d:
        sub = os.path.join(d, "3d")
        os.makedirs(sub)
        _touch(os.path.join(d, "hunyuan3d-dit-v2_fp16.safetensors"))
        _touch(os.path.join(sub, "hunyuan_3d_v2.1.safetensors"))
        check("single-view / v2.1 checkpoints are ignored (turbo only)", mu.find_hunyuan3d_turbo_checkpoint([d]) is None)
        _touch(os.path.join(sub, "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors"))
        best = mu.find_hunyuan3d_turbo_checkpoint([d])
        check("mv-turbo found in subfolder", best is not None and best.name == "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors", best)
        check("mv detection", mu.is_multiview_checkpoint(best.name))
        check("turbo detection", mu.is_turbo_checkpoint(best.name))
    with tempfile.TemporaryDirectory() as d:
        _touch(os.path.join(d, "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors.part"), 60_000_000)
        _touch(os.path.join(d, "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors"), 1000)
        _touch(os.path.join(d, "sd_xl_base.safetensors"))
        check("partial .part download, tiny placeholder and unrelated checkpoints ignored", mu.find_hunyuan3d_turbo_checkpoint([d]) is None)
        st = mu.hunyuan3d_checkpoint_status([d])
        check("missing checkpoint status names recommended file", "hunyuan3d-dit-v2-mv-turbo_fp16.safetensors" in st, st)
    for name in ("get_hunyuan3d_model_choices", "resolve_hunyuan3d_checkpoint", "MESH_MODEL_AUTO", "list_hunyuan3d_checkpoints"):
        check(f"multi-model selector helper removed: {name}", not hasattr(mu, name))


class _FakeResponse:
    def __init__(self, data, fail_after=None):
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}
        self.fail_after = fail_after
        self._read = 0

    def read(self, n=-1):
        if self.fail_after is not None and self._read >= self.fail_after:
            raise ConnectionError("simulated network drop")
        chunk = self._buf.read(n)
        self._read += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_turbo_auto_download(mu):
    import urllib.request

    os.environ.pop("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT", None)
    payload = bytes((i * 7) % 251 for i in range(4096)) * 16  # 64 KiB stand-in
    orig_urlopen = urllib.request.urlopen
    orig_min = mu.MIN_CHECKPOINT_BYTES
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url if hasattr(req, "full_url") else str(req))
        return _FakeResponse(payload)

    try:
        mu.MIN_CHECKPOINT_BYTES = 1000
        urllib.request.urlopen = fake_urlopen
        with tempfile.TemporaryDirectory() as d:
            progress = []
            seen_part = []

            def cb(done, total):
                progress.append((done, total))
                seen_part.append(os.path.exists(os.path.join(d, mu.RECOMMENDED_CHECKPOINT + ".part")) or done == len(payload))

            got = mu.ensure_hunyuan3d_turbo_checkpoint([d], progress_cb=cb)
            final = os.path.join(d, mu.RECOMMENDED_CHECKPOINT)
            check("download targets the official mv-turbo URL", calls == [mu.HUNYUAN3D_TURBO_URL], calls)
            check("downloaded checkpoint lands in the target dir", os.path.abspath(str(got)) == os.path.abspath(final) and os.path.isfile(final), got)
            check("downloaded bytes are intact", open(final, "rb").read() == payload)
            check(".part temp file removed after atomic rename", not os.path.exists(final + ".part"))
            check("progress callback reports totals", progress and progress[-1] == (len(payload), len(payload)) and progress[0][1] == len(payload), progress)
            again = mu.ensure_hunyuan3d_turbo_checkpoint([d])
            check("existing checkpoint is reused (no second download)", len(calls) == 1 and os.path.abspath(str(again)) == os.path.abspath(final), calls)

        # Interrupted download: .part cleaned up, no corrupt final file
        def failing_urlopen(req, timeout=None):
            return _FakeResponse(payload, fail_after=1024)

        urllib.request.urlopen = failing_urlopen
        with tempfile.TemporaryDirectory() as d:
            try:
                mu.ensure_hunyuan3d_turbo_checkpoint([d])
                raised = False
            except mu.MeshBackendError:
                raised = True
            check("failed download raises MeshBackendError", raised)
            check("failed download leaves no .part and no checkpoint", not os.listdir(d), os.listdir(d))

        # Too-small response (e.g. an HTML error page) is rejected
        urllib.request.urlopen = fake_urlopen
        mu.MIN_CHECKPOINT_BYTES = len(payload) + 1
        with tempfile.TemporaryDirectory() as d:
            try:
                mu.ensure_hunyuan3d_turbo_checkpoint([d])
                raised = False
            except mu.MeshBackendError:
                raised = True
            check("undersized download rejected", raised and not os.listdir(d), os.listdir(d))

        # env override wins and never downloads
        mu.MIN_CHECKPOINT_BYTES = 1000
        with tempfile.TemporaryDirectory() as d:
            envf = os.path.join(d, "custom_turbo.safetensors")
            _touch(envf, 2000)
            os.environ["CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT"] = envf
            n_before = len(calls)
            got = mu.ensure_hunyuan3d_turbo_checkpoint([os.path.join(d, "empty")])
            check("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT env override used", os.path.abspath(str(got)) == os.path.abspath(envf) and len(calls) == n_before, got)
            os.environ.pop("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT", None)
    finally:
        urllib.request.urlopen = orig_urlopen
        mu.MIN_CHECKPOINT_BYTES = orig_min
        os.environ.pop("CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT", None)


def test_mesh_depth_decode(mu):
    h, w = 64, 96
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[..., 3] = 255
    img[16:48, 24:72, :3] = 230  # crisp bright rectangle on black background
    b64 = _png_b64(img, "RGBA")
    mesh = mu.decode_mesh_depth_b64(b64, 192, 128)
    check("mesh depth shape/dtype", tuple(mesh.shape) == (1, 128, 192, 3) and mesh.dtype == torch.float32)
    g = mesh[0, ..., 0].numpy()
    inside = g[40:88, 60:132]
    outside = np.concatenate([g[:20].ravel(), g[110:].ravel()])
    check("mesh depth keeps near=white / background=black", inside.min() > 0.85 and outside.max() < 0.02, (inside.min(), outside.max()))
    row = g[64]
    edge = np.abs(np.diff(row))
    trans = int((edge > 0.05).sum())
    check("mesh depth edges stay crisp (<= 4 transition px per edge)", trans <= 8, trans)
    same = mu.decode_mesh_depth_b64(b64, w, h)
    check("same-size decode keeps values", tuple(same.shape) == (1, h, w, 3) and abs(float(same[0, 30, 40, 0]) - 230 / 255) < 0.01)
    sp = np.zeros((h, w, 4), dtype=np.uint8)
    sp[10:54, 10:86, :3] = 200
    sp[10:54, 10:86, 3] = 255
    sp[30:34, 40:44, 3] = 0  # transparent hole
    crisp = mu.decode_mesh_depth_b64(_png_b64(sp, "RGBA"), w, h)
    check("mesh path does not hole-fill (transparent hole stays far/black)", float(crisp[0, 31, 41, 0]) < 0.05, float(crisp[0, 31, 41, 0]))
    check("empty / invalid depth -> None", mu.decode_mesh_depth_b64("", h, w) is None and mu.decode_mesh_depth_b64("data:image/png;base64,AAAA", h, w) is None)


def test_shaders_angle():
    js = open(os.path.join(PACK, "web", "js", "camera_adjust.js"), encoding="utf-8").read()
    shaders = re.findall(r"const \w*SHADER\w* = `\n?(.*?)`;", js, re.S)
    pre = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif"
    check("exactly the 2 mesh shaders remain (%d)" % len(shaders), len(shaders) == 2, len(shaders))
    check("MESH_VERTEX_SHADER and MESH_FRAGMENT_SHADER present", "const MESH_VERTEX_SHADER" in js and "const MESH_FRAGMENT_SHADER" in js)
    check("every shader starts with ANGLE precision preamble", all(s.startswith(pre) for s in shaders))
    bad = [tok for tok in ("#version", "\nin ", "\nout ", "uint ", "texture(", "usampler") if any(tok in s for s in shaders)]
    check("no WebGL2-only tokens in shaders", not bad, bad)
    check("LowPolyMeshRenderer class present", "class LowPolyMeshRenderer" in js)
    check("OES_element_index_uint fallback present", "OES_element_index_uint" in js and "UNSIGNED_SHORT" in js)
    check("mesh_status event wired", 'camera_adjust.mesh_status' in js and "/camera_adjust/mesh/" in js)
    check("download status shown in viewport", "Downloading Hunyuan3D-2 Turbo" in js and 'st === "downloading"' in js)
    check("SHARP / Live Preview / 3D Ref UI removed", not any(t in js for t in ("GaussianSplatRenderer", "splat-toggle", "render-preview", "pin-base", "ref3d-toggle", "3D Denoise", "/camera_adjust/render_preview", "/camera_adjust/pin_preview")))
    check("3D Mesh pill present", 'data-role="mesh-pill"' in js)


def test_node_mesh_flow(nodes_mod, mesh_mod, events, ps):
    calls = []
    v, f = _cube()
    fv, fn, ff = mesh_mod.finalize_mesh(v, f)
    packed = mesh_mod.pack_cmsh(fv, fn, ff)

    def _fake_mesh(image, **kw):
        calls.append(1)
        return {"mesh_bytes": packed, "mesh_meta": mesh_mod.mesh_meta_from_bytes(packed, mesh_source="Hunyuan3D", mesh_checkpoint="fake.safetensors")}

    mesh_mod.predict_lowpoly_mesh = _fake_mesh
    nodes_mod.resolve_depth_map = lambda image, depth_mode, external_depth=None: (None, "off")

    img = torch.full((1, 48, 64, 3), 0.4)
    h, w = 48, 64
    dep = np.zeros((h, w, 4), dtype=np.uint8)
    dep[..., 3] = 255
    dep[12:36, 16:48, :3] = 240
    depth_b64 = _png_b64(dep, "RGBA")

    opt = nodes_mod.InteractiveCameraAdjust.INPUT_TYPES()["optional"]
    check("optional mesh input is last", list(opt.keys())[-1] == "mesh" and opt["mesh"][0] == "MESH", list(opt.keys()))

    async def _run():
        app = web.Application()
        app.add_routes(ps.routes)
        node = nodes_mod.InteractiveCameraAdjust()
        async with TestClient(TestServer(app)) as client:
            out = {}
            events.clear()

            def _w():
                out["r"] = node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode="Off",
                                        node_id="55")
            t = threading.Thread(target=_w, daemon=True)
            t.start()
            deadline = time.time() + 5
            while time.time() < deadline and not any(e == "camera_adjust.mesh_status" and p.get("mesh_status") == "ready" for e, p in events):
                await asyncio.sleep(0.03)
            statuses = [p.get("mesh_status") for e, p in events if e == "camera_adjust.mesh_status"]
            check("mesh_status loading + ready emitted", "loading" in statuses and "ready" in statuses, statuses)
            check("mesh predicted once", len(calls) == 1)
            rm = await client.get("/camera_adjust/mesh/55")
            body = await rm.read()
            check("mesh route serves CMSH while paused", rm.status == 200 and body == packed, rm.status)
            rr = await client.post("/camera_adjust/resume", json={
                "node_id": "55", "horizontal": 100.0, "vertical": 0.0, "zoom": 0.0,
                "depth_capture_b64": depth_b64, "depth_is_mesh": True,
            })
            check("resume ok", rr.status == 200)
            t.join(timeout=3)
            check("execute finished", not t.is_alive())
            d = out["r"][1]
            g = d[0, ..., 0]
            check("depth_map output is crisp mesh Z-buffer", float(g[24, 32]) > 0.9 and float(g[2, 2]) < 0.02, (float(g[24, 32]), float(g[2, 2])))
            rm2 = await client.get("/camera_adjust/mesh/55")
            check("mesh route serves CMSH after resume (cached mode)", rm2.status == 200 and (await rm2.read()) == packed)

            # Render Angle: pending angle consumes cached mesh without re-predicting
            sp = await client.post("/camera_adjust/set_pending_angle", json={
                "node_id": "55", "horizontal": -120.0, "vertical": 5.0,
                "depth_capture_b64": depth_b64, "depth_is_mesh": True,
            })
            check("pending angle stored", sp.status == 200)
            t0 = time.perf_counter()
            r2 = node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode="Off",
                              node_id="55")
            dt = time.perf_counter() - t0
            check("Render Angle returns without pausing", r2[3] == 2)
            check("mesh predictor not re-run on cached replay (0s)", len(calls) == 1, len(calls))
            check("cached replay fast", dt < 2.0, dt)
            g2 = r2[1][0, ..., 0]
            check("replay depth_map crisp", float(g2[24, 32]) > 0.9 and float(g2[2, 2]) < 0.02)
            rm3 = await client.get("/camera_adjust/mesh/55")
            check("mesh route still serves after replay", rm3.status == 200 and (await rm3.read()) == packed)

            # Second pause on same image hits LRU mesh cache
            events.clear()
            out2 = {}

            def _w2():
                out2["r"] = node.execute(image=img, depth_mode="Off (2.5D Only)", vlm_mode="Off",
                                         node_id="56")
            t2 = threading.Thread(target=_w2, daemon=True)
            t2.start()
            deadline = time.time() + 5
            while time.time() < deadline and "56" not in nodes_mod._node_states:
                await asyncio.sleep(0.03)
            await asyncio.sleep(0.1)
            st = nodes_mod._node_states.get("56")
            check("second run uses cached mesh (no predictor call)", len(calls) == 1 and st is not None and st["payload"].get("mesh_ready") is True)
            await client.post("/camera_adjust/resume", json={"node_id": "56", "skipped": True})
            t2.join(timeout=3)

    asyncio.run(_run())



def test_mesh_camera_fixes():
    import json
    import shutil
    import subprocess
    js_path = os.path.join(PACK, "web", "js", "camera_adjust.js")
    js = open(js_path, encoding="utf-8").read()
    mu_src = open(os.path.join(PACK, "mesh_utils.py"), encoding="utf-8").read()
    check("mesh_utils centers bbox at (min+max)/2", "center = (vmin + vmax) * 0.5" in mu_src)
    check("mesh renderer no longer orbits the SHARP pivot (0,0,3)", "pivotZ = 3.0" not in js)
    check("anchor picking wired for mesh mode", "meshRenderer.pick3DPoint(" in js and "meshRenderer.setOrbitTarget(pt)" in js)
    check("reset clears mesh orbit target", "meshRenderer.setOrbitTarget(null)" in js)
    check("viewport 3D Mesh in progress pill exists", 'data-role="mesh-status"' in js and "3D Mesh in progress" in js)
    check("mesh status timers are cleared", "function stopMeshTimer()" in js and "clearInterval(meshTimerInterval)" in js and "resetMeshStatusTimers();" in js)
    node = shutil.which("node")
    if not node:
        print("SKIP: node not available for camera math checks")
        return
    script = r'''
const fs = require("fs");
const src = fs.readFileSync(process.env.CA_JS, "utf8");
function extract(name) {
  const i = src.indexOf("function " + name + "(");
  if (i < 0) throw new Error("missing " + name);
  let d = 0;
  for (let k = src.indexOf("{", i); k < src.length; k++) {
    if (src[k] === "{") d++;
    else if (src[k] === "}") { d--; if (d === 0) return src.slice(i, k + 1); }
  }
}
const names = ["meshZoomScale","computeMeshBounds","meshLimitingHalfFovTan","meshBaseDistance","buildMeshOrbitView","meshFocalPx","meshProjectPoint","meshPickRay","meshRaycast"];
const M = new Function("const MESH_FIT_MARGIN = 1.3;\n" + names.map(extract).join("\n") + "\nreturn {" + names.join(",") + "};")();
const pts = [];
for (const x of [-0.3, 0.3]) for (const y of [-0.8, 0.8]) for (const z of [-0.25, 0.25]) pts.push(x, y, z);
const pos = new Float32Array(pts);
const idx = new Uint32Array([0,1,2, 0,2,3, 4,6,5, 4,7,6, 0,4,5, 0,5,1, 2,3,7, 2,7,6, 0,2,6, 0,6,4, 1,5,7, 1,7,3]);
const b = M.computeMeshBounds(pos);
const res = { center: b.center, radius: b.radius, cases: [] };
for (const [w, h] of [[640, 400], [400, 640], [512, 512]]) {
  const d = M.meshBaseDistance(b.radius, 42, w, h);
  for (const yaw of [-180, -90, -45, 0, 45, 90, 180]) for (const pitch of [-75, -45, 0, 45, 75]) {
    const view = M.buildMeshOrbitView(yaw, pitch, 0, {x: 0, y: 0, z: 0}, d, 0, 0);
    let ext = 0;
    for (let a = 0; a < 64; a++) for (let c = 0; c <= 32; c++) {
      const th = a / 64 * 2 * Math.PI, ph = c / 32 * Math.PI;
      const p = [b.radius * Math.sin(ph) * Math.cos(th), b.radius * Math.cos(ph), b.radius * Math.sin(ph) * Math.sin(th)];
      const pr = M.meshProjectPoint(view, p, 42, w, h);
      ext = Math.max(ext, Math.abs(pr.u - 0.5), Math.abs(pr.v - 0.5));
    }
    const t = M.meshProjectPoint(view, [0, 0, 0], 42, w, h);
    res.cases.push({ w, h, yaw, pitch, ext, tu: t.u, tv: t.v });
  }
}
const d = M.meshBaseDistance(b.radius, 42, 640, 400);
const view = M.buildMeshOrbitView(30, 10, 0, {x: 0, y: 0, z: 0}, d, 0, 0);
const ray = M.meshPickRay(view, 0.5, 0.5, 42, 640, 400);
res.hit = M.meshRaycast(pos, idx, ray.origin, ray.dir);
const miss = M.meshPickRay(view, 0.01, 0.01, 42, 640, 400);
res.miss = M.meshRaycast(pos, idx, miss.origin, miss.dir);
const anchor = [0.3, -0.8, 0.25];
res.anchor = [];
for (const yaw of [-120, -60, 0, 60, 120]) for (const pitch of [-45, 0, 45]) {
  const v = M.buildMeshOrbitView(yaw, pitch, 0, {x: anchor[0], y: anchor[1], z: anchor[2]}, d, 0, 0);
  const pr = M.meshProjectPoint(v, anchor, 42, 640, 400);
  res.anchor.push([pr.u, pr.v]);
}
const vp = M.buildMeshOrbitView(0, 0, 0, {x: 0, y: 0, z: 0}, d, 50, 0);
res.pan = M.meshProjectPoint(vp, [0, 0, 0], 42, 640, 400);
const vz = M.buildMeshOrbitView(0, 0, 40, {x: 0, y: 0, z: 0}, d, 0, 0);
res.zoomInZ = vz[14];
console.log(JSON.stringify(res));
'''
    proc = subprocess.run([node, "-e", script], env=dict(os.environ, CA_JS=js_path), capture_output=True, text=True, timeout=60)
    check("node camera math script runs", proc.returncode == 0, proc.stderr[-800:])
    res = json.loads(proc.stdout)
    check("mesh bounds center is (0,0,0)", max(abs(c) for c in res["center"]) < 1e-6, res["center"])
    check("bounding sphere radius encloses corners", abs(res["radius"] - (0.3**2 + 0.8**2 + 0.25**2) ** 0.5) < 1e-5, res["radius"])
    max_ext = max(c["ext"] for c in res["cases"])
    check("zoom=0 fits whole bounding sphere for all yaw/pitch and aspects (margin)", max_ext < 0.5 / 1.15, max_ext)
    check("zoom=0 does not shrink figure excessively", max_ext > 0.25, max_ext)
    off = max(max(abs(c["tu"] - 0.5), abs(c["tv"] - 0.5)) for c in res["cases"])
    check("mesh center stays centered at yaw=±90/±180 and pitch=±45/±75", off < 1e-6, off)
    check("anchor ray through screen center hits mesh", res["hit"] is not None, res["hit"])
    check("anchor ray on background misses (fallback path)", res["miss"] is None)
    a_off = max(max(abs(u - 0.5), abs(v - 0.5)) for u, v in res["anchor"])
    check("picked anchor stays locked on screen while orbiting", a_off < 1e-6, a_off)
    check("+Pan X shifts framing (center moves left)", res["pan"]["u"] < 0.45, res["pan"])
    check("+zoom moves camera closer", res["zoomInZ"] < 3.0, res["zoomInZ"])



def test_round3_fixes(mu):
    import inspect
    import json
    import shutil
    import subprocess
    from PIL import Image as PILImage

    # Defaults
    mu_src_all = open(os.path.join(PACK, "mesh_utils.py"), encoding="utf-8").read()
    check("default octree_resolution = 192", mu.DEFAULT_OCTREE_RESOLUTION == 192)
    src = mu_src_all
    check("predict_lowpoly_mesh uses default octree constant", "octree_resolution: int = DEFAULT_OCTREE_RESOLUTION" in mu_src_all)
    check("turbo default steps = 8", mu.DEFAULT_TURBO_STEPS == 8 and "DEFAULT_TURBO_STEPS if turbo" in src)
    check("non-turbo default steps stay 20", mu.DEFAULT_STEPS == 20)
    check("vertex cap stays 60000", mu.MAX_MESH_VERTICES == 60000)

    # Mask dilation: thin 1px-wide limb is preserved/expanded, ring gets foreground colour (no halo)
    rgba = PILImage.new("RGBA", (40, 40), (10, 200, 30, 0))  # background green, transparent
    px = rgba.load()
    for y in range(8, 32):
        px[20, y] = (220, 40, 40, 255)  # thin red limb
    out = mu.dilate_foreground_alpha(rgba, 2)
    a = np.asarray(out.getchannel("A"))
    rgb = np.asarray(out.convert("RGB"))
    check("dilation expands thin limb by ~2px", a[20, 18] > 32 and a[20, 22] > 32 and a[20, 15] <= 32, (a[20, 18], a[20, 22], a[20, 15]))
    ring = (a > 32) & (np.asarray(rgba.getchannel("A")) <= 32)
    check("dilated ring uses foreground colour, not background halo", ring.any() and np.all(rgb[ring][:, 0] > 180) and np.all(rgb[ring][:, 1] < 80))

    # Orientation: camera direction from buildMeshOrbitView
    js_path = os.path.join(PACK, "web", "js", "camera_adjust.js")
    js = open(js_path, encoding="utf-8").read()
    node = shutil.which("node")
    if node:
        script = r'''
const fs = require("fs");
const src = fs.readFileSync(process.env.CA_JS, "utf8");
function extract(name) { const i = src.indexOf("function " + name + "("); let d = 0; for (let k = src.indexOf("{", i); k < src.length; k++) { if (src[k] === "{") d++; else if (src[k] === "}") { d--; if (d === 0) return src.slice(i, k + 1); } } }
const M = new Function(extract("meshZoomScale") + "\n" + extract("buildMeshOrbitView") + "; return buildMeshOrbitView;")();
function camPos(yaw) { const v = M(yaw, 0, 0, {x:0,y:0,z:0}, 3.0, 0, 0); const t = [v[12], v[13], v[14]];
  return [-(v[0]*t[0] + v[1]*t[1] + v[2]*t[2]), -(v[4]*t[0] + v[5]*t[1] + v[6]*t[2]), -(v[8]*t[0] + v[9]*t[1] + v[10]*t[2])]; }
console.log(JSON.stringify({ yaw0: camPos(0), yawm90: camPos(-90), yawp90: camPos(90) }));
'''
        proc = subprocess.run([node, "-e", script], env=dict(os.environ, CA_JS=js_path), capture_output=True, text=True, timeout=60)
        check("node camera position script runs", proc.returncode == 0, proc.stderr[-500:])
        cams = json.loads(proc.stdout)
        check("yaw=0 camera is on -Z", np.allclose(cams["yaw0"], [0, 0, -3], atol=1e-5), cams["yaw0"])
        check("yaw=-90 camera is on -X", np.allclose(cams["yawm90"], [-3, 0, 0], atol=1e-5), cams["yawm90"])
    # Orientation details (+90 deg Y rotation, det = +1, front at yaw = 0) are checked in test_round4_orientation_and_speed.
    # Rotation preserves handedness / lengths
    pts = np.random.default_rng(1).normal(size=(20, 3))
    o = mu.orient_hunyuan_mesh_for_viewer(pts)
    check("orientation transform preserves distances", np.allclose(np.linalg.norm(o, axis=1), np.linalg.norm(pts, axis=1)))
    check("orientation applied before finalize (normals recomputed)", mu_src_all.index("verts = orient_hunyuan_mesh_for_viewer(verts)") < mu_src_all.index("fv, fn, ff = finalize_mesh(verts, faces)\n    data = pack_cmsh"))

    # Live preview disabled in mesh mode
    check("Live Preview controls removed", "render-preview" not in js and "auto-toggle" not in js and "scheduleLivePreview" not in js)
    check("Anchor button still in controls row", 'data-role="anchor-btn"' in js and "anchorBtn.addEventListener" in js)
    check("controls row visible (Anchor)", ".ca-controls {" in js)



def _previous_minus90_orientation(vertices):
    """The earlier orientation: Y/Z flip, then -90 deg about Y, (x, y, z) -> (-z, y, x). No mirror."""
    v = np.array(vertices, dtype=np.float64).reshape(-1, 3) * np.array([1.0, -1.0, -1.0])
    x = v[:, 0].copy()
    z = v[:, 2].copy()
    v[:, 0] = -z
    v[:, 2] = x
    return v


def test_round4_orientation_and_speed(mu):
    import json
    import shutil
    import subprocess
    check("default octree_resolution reverted to 192", mu.DEFAULT_OCTREE_RESOLUTION == 192)
    check("turbo default steps reverted to 8", mu.DEFAULT_TURBO_STEPS == 8)
    src = open(os.path.join(PACK, "mesh_utils.py"), encoding="utf-8").read()
    check("predict_lowpoly_mesh uses default octree constant", "octree_resolution: int = DEFAULT_OCTREE_RESOLUTION" in src)
    check("turbo default steps = 8", "DEFAULT_TURBO_STEPS if turbo" in src)
    check("2px mask dilation kept", "dilate_foreground_alpha(cut, MASK_DILATE_PX)" in src and mu.MASK_DILATE_PX == 2)
    check("X-negation un-mirror removed", not hasattr(mu, "unmirror_face_winding") and "unmirror_face_winding" not in src)
    check("no face winding flip in predict path", "faces = unmirror_face_winding(faces)" not in src)

    # Pure 180 deg X rotation: (x, y, z) -> (x, -y, -z) — no extra +-90 deg Y turn
    basis = np.eye(3)
    zero = mu.orient_hunyuan_mesh_for_viewer(np.zeros((1, 3)))
    tb = (mu.orient_hunyuan_mesh_for_viewer(basis) - zero).T  # columns = images of basis vectors
    check("orientation transform is a proper rotation (det=+1), no reflection", np.isclose(np.linalg.det(tb), 1.0), np.linalg.det(tb))
    check("orientation transform is orthonormal", np.allclose(tb.T @ tb, np.eye(3)))
    probe = np.array([[0.3, -0.7, 1.1], [-1.2, 0.4, 0.5], [0.0, 1.0, 0.0]])
    expected_total = probe * np.array([1.0, -1.0, -1.0])
    check("total mapping is (x, y, z) -> (x, -y, -z)", np.allclose(mu.orient_hunyuan_mesh_for_viewer(probe), expected_total))

    pts = np.random.default_rng(7).normal(size=(30, 3))
    new = mu.orient_hunyuan_mesh_for_viewer(pts)
    check("orientation transform preserves distances", np.allclose(np.linalg.norm(new, axis=1), np.linalg.norm(pts, axis=1)))
    # Hunyuan front (+Z) -> viewer -Z (facing yaw=0 camera), right (+X) -> viewer +X, up (+Y) -> viewer -Y
    check("Hunyuan front (+Z) points to -Z (facing yaw=0 camera)", np.allclose(mu.orient_hunyuan_mesh_for_viewer(np.array([[0.0, 0.0, 1.0]]))[0], [0.0, 0.0, -1.0]))
    check("Hunyuan right (+X) stays viewer right (+X)", np.allclose(mu.orient_hunyuan_mesh_for_viewer(np.array([[1.0, 0.0, 0.0]]))[0], [1.0, 0.0, 0.0]))
    check("Hunyuan up (+Y) stays viewer up (-Y)", np.allclose(mu.orient_hunyuan_mesh_for_viewer(np.array([[0.0, 1.0, 0.0]]))[0], [0.0, -1.0, 0.0]))

    # Outward normals preserved without any winding flip (proper rotation keeps handedness)
    v, f = _cube()
    vv = mu.orient_hunyuan_mesh_for_viewer(v)
    fv, fn, ffo = mu.finalize_mesh(vv, f)
    tri = fv[ffo]
    fc = tri.mean(axis=1)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    outward = np.sum(n * (fc - fv.mean(axis=0)), axis=1)
    check("faces still wind outward after +90 deg orientation (no winding flip)", np.all(outward > 0), outward)
    vn_out = np.sum(fn * (fv - fv.mean(axis=0)), axis=1)
    check("vertex normals point outward", np.all(vn_out > 0), vn_out)

    js_path = os.path.join(PACK, "web", "js", "camera_adjust.js")
    node = shutil.which("node")
    if not node:
        return
    script = r"""
const fs = require("fs");
const src = fs.readFileSync(process.env.CA_JS, "utf8");
function extract(name) { const i = src.indexOf("function " + name + "("); let d = 0; for (let k = src.indexOf("{", i); k < src.length; k++) { if (src[k] === "{") d++; else if (src[k] === "}") { d--; if (d === 0) return src.slice(i, k + 1); } } }
const names = ["meshZoomScale","buildMeshOrbitView","meshFocalPx","meshProjectPoint","meshPickRay","meshRaycast"];
const M = new Function(names.map(extract).join("\n") + "; return {" + names.join(",") + "};")();
const W = 512, H = 512, dist = 3.2;
const view = M.buildMeshOrbitView(0, 0, 0, {x:0,y:0,z:0}, dist, 0, 0);
// Front point (with a lateral offset) facing the camera after the fix; the back point is its 180 deg Y turn.
const front = [0.5, 0.3, -0.4];
const back = [-front[0], front[1], -front[2]];
const pf = M.meshProjectPoint(view, front, 42, W, H);
const pb = M.meshProjectPoint(view, back, 42, W, H);
const ray = M.meshPickRay(view, pf.u, pf.v, 42, W, H);
const pos = new Float32Array([front[0]-0.1, front[1]-0.1, front[2], front[0]+0.1, front[1]-0.1, front[2], front[0], front[1]+0.1, front[2]]);
const hit = M.meshRaycast(pos, new Uint32Array([0,1,2]), ray.origin, ray.dir);
const panView = M.buildMeshOrbitView(0, 0, 0, {x:0,y:0,z:0}, dist, 50, 0);
const panC = M.meshProjectPoint(panView, [0,0,0], 42, W, H);
console.log(JSON.stringify({ pb, pf, hit, front, panC }));
"""
    proc = subprocess.run([node, "-e", script], env=dict(os.environ, CA_JS=js_path), capture_output=True, text=True, timeout=60)
    check("node projection script runs", proc.returncode == 0, proc.stderr[-500:])
    r = json.loads(proc.stdout)
    check("front point is closer to the yaw=0 camera than the center", r["pf"]["z"] < 3.2, r["pf"])
    check("back point (180 deg Y turn) is farther than the center", r["pb"]["z"] > 3.2, r["pb"])
    check("180 deg Y turn swaps screen left/right of a lateral point", (r["pf"]["u"] - 0.5) * (r["pb"]["u"] - 0.5) < 0, (r["pf"], r["pb"]))
    check("anchor ray at projected front point hits it", r["hit"] is not None and np.allclose([r["hit"]["x"], r["hit"]["y"]], [r["front"][0], r["front"][1]], atol=1e-4), r["hit"])
    check("Pan X > 0 still shifts scene left", r["panC"]["u"] < 0.5)
    js = open(js_path, encoding="utf-8").read()
    check("drag right still increases yaw (unchanged)", "state.yaw = Math.max(-180, Math.min(180, dragStartYaw + dx * 0.45));" in js)


def test_clean_node_interface(nodes_mod, vu):
    cls = nodes_mod.InteractiveCameraAdjust
    it = cls.INPUT_TYPES()
    req = list(it["required"].keys())
    opt = list(it["optional"].keys())
    check("required inputs are exactly the 5 clean ones", req == ["image", "pause_mode", "depth_mode", "prompt_style", "vlm_mode"], req)
    check("optional inputs are exactly the 4 clean ones", opt == ["depth_map", "scene_prompt", "vlm_model", "mesh"], opt)
    check("mesh (MESH) stays LAST optional input", it["optional"]["mesh"][0] == "MESH")
    check("depth_mode options", list(it["required"]["depth_mode"][0]) == ["Auto (Depth Anything V2 Small)", "External depth_map", "Off"], it["required"]["depth_mode"])
    check("vlm_mode options are Auto (On) / Off", list(it["required"]["vlm_mode"][0]) == ["Auto (On)", "Off"] and it["required"]["vlm_mode"][1]["default"] == "Auto (On)", it["required"]["vlm_mode"])
    check("RETURN_TYPES / RETURN_NAMES are the 4 clean outputs",
          cls.RETURN_TYPES == ("IMAGE", "IMAGE", "STRING", "INT") and cls.RETURN_NAMES == ("image", "depth_map", "camera_prompt", "switch_index"),
          (cls.RETURN_TYPES, cls.RETURN_NAMES))
    check("VALIDATE_INPUTS accepts legacy vlm_mode", cls.VALIDATE_INPUTS(vlm_mode="Auto (Fastest Local QwenVL)") is True
          and cls.VALIDATE_INPUTS(vlm_mode="Prefer 9B (Higher Accuracy)") is True)
    check("VALIDATE_INPUTS accepts legacy depth_mode + removed mesh_model", cls.VALIDATE_INPUTS(depth_mode="Off (2.5D Only)", mesh_model="gone.safetensors") is True)
    for legacy in ("Auto (Fastest Local QwenVL)", "Prefer 9B (Higher Accuracy)", "Auto", "On"):
        check(f"legacy vlm_mode {legacy!r} -> Auto (On)", vu.normalize_vlm_mode(legacy) == "Auto (On)")
    check("vlm_mode Off stays Off", vu.normalize_vlm_mode("Off") == "Off")
    check("legacy depth_mode Off (2.5D Only) -> Off", nodes_mod.normalize_depth_mode("Off (2.5D Only)") == "Off")
    img = torch.full((1, 16, 24, 3), 0.3)
    out = cls().execute(image=img, pause_mode="Bypass (Pass Through)", scene_prompt="abc", node_id="bypass")
    check("bypass returns 4 outputs", len(out) == 4 and out[2] == "abc" and out[3] == 1 and tuple(out[1].shape) == (1, 16, 24, 3), len(out))
    routes = [getattr(r, "path", "") for r in nodes_mod.PromptServer.instance.routes] if hasattr(nodes_mod.PromptServer.instance.routes, "__iter__") else []
    src = open(os.path.join(PACK, "nodes.py"), encoding="utf-8").read()
    check("preview / pin / splat routes removed", not any(t in src for t in ("/camera_adjust/render_preview", "/camera_adjust/pin_preview", "/camera_adjust/preview", "/camera_adjust/splat")))
    check("kept routes present", all(t in src for t in ("/camera_adjust/resume", "/camera_adjust/set_pending_angle", "/camera_adjust/mesh/{node_id}", "/camera_adjust/vlm_prompt")))


def test_vlm_prompt_visibility_filtering(vu):
    """The post-angle VLM prompt instructions must enforce strict visibility filtering."""
    sysp, user = vu.build_vlm_prompt_request(scene_prompt="blue eyes, red lips, looking at camera", yaw=180)
    low = (sysp + "\n" + user).lower()
    check("VLM 3D prompt: strict visibility filtering is top priority", "strict visibility filtering" in low and "top priority" in low)
    check("VLM 3D prompt: inspect target (right) view first", "right panel first" in low)
    check("VLM 3D prompt: only actually visible details", "actually visible" in low)
    check("VLM 3D prompt: rear view omits eyes/lips/expression/eye contact",
          all(k in low for k in ("from behind", "eyes", "lips", "facial expression", "looking at camera")) and "remove" in low)
    check("VLM 3D prompt: rear view describes back of head, hair, shoulders", all(k in low for k in ("back of the head", "shoulders")))
    check("VLM 3D prompt: profile and cropped-view rules", "side profile" in low and "cropped" in low and "shoes/heels" in low)
    check("VLM 3D prompt: hidden details of non-human subjects omitted", "non-human" in low)
    check("VLM 3D prompt: comparison image helper exists", hasattr(vu, "make_vlm_comparison_image"))


def main():
    pkg, ps, events = _load_pack()
    import camadj_mesh_test.mesh_utils as mu
    import camadj_mesh_test.nodes as nodes_mod
    orig_predict = mu.predict_lowpoly_mesh
    nodes_mod.clear_scene_cache()
    test_cmsh_and_normalize(mu)
    test_turbo_checkpoint_lookup(mu)
    test_turbo_auto_download(mu)
    test_mesh_depth_decode(mu)
    test_shaders_angle()
    test_node_mesh_flow(nodes_mod, mu, events, ps)
    test_mesh_camera_fixes()
    test_round3_fixes(mu)
    test_round4_orientation_and_speed(mu)
    import camadj_mesh_test.vlm_utils as vu
    camadj_vu = vu
    test_clean_node_interface(nodes_mod, vu)
    test_vlm_prompt_visibility_filtering(vu)
    print(f"\n{len(PASSED)}/{len(PASSED)} checks passed")
    print("ALL LOW-POLY MESH TESTS PASSED!")


if __name__ == "__main__":
    main()
