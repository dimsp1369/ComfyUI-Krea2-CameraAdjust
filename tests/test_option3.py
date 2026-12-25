
"""Option 3 tests for ComfyUI-CameraAdjust (run on the box, no GPU needed).

Usage: python tests/test_option3.py
"""
import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
UPSTREAM = os.environ.get("COMFYUI_UPSTREAM", "/workspace/krea2-multiref/upstream")

import torch

# ---------------------------------------------------------------------------
# Fake ComfyUI server so the pack registers its real aiohttp routes
# ---------------------------------------------------------------------------
from aiohttp import web

EVENTS = []


class _FakePromptServer:
    instance = None

    def __init__(self):
        self.routes = web.RouteTableDef()
        self.app = web.Application()
        _FakePromptServer.instance = self

    def send_sync(self, event, payload, sid=None):
        EVENTS.append((event, payload))


_server_mod = types.ModuleType("server")
_server_mod.PromptServer = _FakePromptServer
sys.modules["server"] = _server_mod
_fake_server = _FakePromptServer()

# CPU-only torch on the box: stub comfy.model_management (interrupt checks are not needed here).
_mm_stub = types.ModuleType("comfy.model_management")
_mm_stub.throw_exception_if_processing_interrupted = lambda: None
_mm_stub.intermediate_device = lambda: torch.device("cpu")
_mm_stub.intermediate_dtype = lambda: torch.float32
_mm_stub.soft_empty_cache = lambda: None
sys.modules["comfy"] = types.ModuleType("comfy")
sys.modules["comfy"].model_management = _mm_stub
sys.modules["comfy.model_management"] = _mm_stub

# Load the pack under a safe module name (folder name contains a hyphen).
_tmp = tempfile.mkdtemp(prefix="ca_test_")
pkg_dir = os.path.join(_tmp, "cameraadjust_pkg")
shutil.copytree(PACK, pkg_dir, ignore=shutil.ignore_patterns("__pycache__", ".git", "tests"))
spec = importlib.util.spec_from_file_location(
    "cameraadjust_pkg", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["cameraadjust_pkg"] = pkg
spec.loader.exec_module(pkg)
nodes = sys.modules["cameraadjust_pkg.nodes"]
prerender_utils = sys.modules["cameraadjust_pkg.prerender_utils"]
assert nodes._register_routes(), "routes not registered"
_fake_server.app.add_routes(_fake_server.routes)

# ---------------------------------------------------------------------------
# Fake sampler / encoder
# ---------------------------------------------------------------------------
RENDER_CALLS = []
RENDER_DELAY = 0.3
RENDER_GATE = None  # optional threading.Event to hold renders


class _FakeTE:
    @staticmethod
    def execute(clip, prompt, vae=None, image1=None, image2=None, image3=None):
        class Out:
            pass
        o = Out()
        o.args = ([["cond", {"prompt": prompt, "has_ref": image1 is not None}]],)
        return o


_qwen_mod = types.ModuleType("comfy_extras.nodes_qwen")
_qwen_mod.TextEncodeQwenImageEditPlus = _FakeTE
sys.modules.setdefault("comfy_extras", types.ModuleType("comfy_extras"))
sys.modules["comfy_extras.nodes_qwen"] = _qwen_mod


def _fake_common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
    RENDER_CALLS.append({
        "seed": seed, "steps": steps, "cfg": cfg, "sampler": sampler_name, "scheduler": scheduler,
        "denoise": denoise, "prompt": positive[0][1]["prompt"], "latent": tuple(latent["samples"].shape),
        "thread": threading.current_thread().name,
    })
    if RENDER_GATE is not None:
        RENDER_GATE.wait(timeout=10)
    time.sleep(RENDER_DELAY)
    h, w = latent["samples"].shape[-2] * 8, latent["samples"].shape[-1] * 8
    shade = (len(RENDER_CALLS) % 7) / 7.0
    return ({"samples": torch.full((1, 3, h, w), shade)},)


_comfy_nodes = types.ModuleType("nodes")
_comfy_nodes.common_ksampler = _fake_common_ksampler
sys.modules["nodes"] = _comfy_nodes


class FakeClip:
    def tokenize(self, text):
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return [["neg", {}]]


class FakeVAE:
    def decode(self, samples):
        return samples.movedim(1, -1)

    def encode(self, img):
        return torch.zeros(1, 16, 8, 8)


RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + ((" -- " + str(detail)) if detail else ""))


# ---------------------------------------------------------------------------
# 1. strip_camera_conflicts + long prompt parity Python vs JS
# ---------------------------------------------------------------------------
USER_PROMPT = """Shot description:

wide cinematic 16:9 cyberpunk landscape, slightly low angle, full body of the girl uncropped, sleek sports car in the foreground, expansive megacity filling the entire background, rainy night atmosphere, strong depth and scale.Girl description:

24-year-old East Asian woman with short neon-pink hair, glowing cyan cybernetic eyes, chrome facial implants along the cheekbones, pale skin with subtle glowing circuit tattoos, wearing a tight black synthetic leather bodysuit with neon green piping, cropped holographic jacket, high-heeled combat boots, confident expression with a slight smirk.Environment description:

sprawling nighttime megacity, endless glass skyscrapers covered in massive holographic billboards and neon signs in kanji and English, flying cars streaking between towers, wet reflective streets, heavy rain, rising steam from vents, dominant electric blue, magenta and purple neon palette with atmospheric haze.Action description:

the girl leans casually against the hood of a sleek black cyberpunk sports car with glowing blue underglow, exposed mechanical details and pulsing lights, one hand resting on the car, gazing out over the city while rain drips from her hair and jacket.Quality and style:

masterpiece, best quality, ultra detailed, intricate details, 8k, sharp focus, cinematic lighting, volumetric god rays from neon signs, hyperrealistic cyberpunk aesthetic, wet surface reflections, atmospheric haze, high contrast, dramatic neon illumination."""

SAMPLES = [
    USER_PROMPT,
    "",
    "a red car, slightly low angle, on a street",
    "Close-up of a cat, eye-level view, soft light",
    "bird's-eye view of a city",
    "bird\u2019s-eye view of a city".encode().decode("unicode_escape"),
    "worm's eye shot, dramatic",
    "top-down view, overhead shot, aerial perspective",
    "dutch angle portrait",
    "a castle photographed from below, moody",
    "a castle seen from above",
    "portrait, from below.",
    "medium shot of a dog; wide shot of a field",
    "extreme close up, macro shot, fisheye lens shot",
    "medium-wide shot, long shot, establishing shot, full shot",
    "high-angle shot looking down at the table",
    "low-angle view looking up at the tower",
    "the HIGH ANGLE view",
    "highlight angle bracket",
    "low-angles are fun",
    "shot from underneath",
    "a wide, shot",
    "medium  shot",
    "an eye level angle",
    "very extremely? no. extremely high angle",
    "line one\n\n\n\nline two, close-up",
    "Shot description:\nclose-up\nGirl: smiling",
    "from above",
    "viewed from above the clouds",
    "\u00e9 slightly low angle \u00e9",
]


def test_parity():
    js_src = open(os.path.join(PACK, "web", "js", "camera_adjust.js"), encoding="utf-8").read()
    start = js_src.index("// scene_prompt camera-conflict cleanup")
    end = js_src.index("// ---------------------------------------------------------------------------\n// WebGL Shader Sources")
    block = js_src[start:end]
    combos = []
    for sp in SAMPLES:
        for (h, v, z) in [(0, 0, 0), (5, 44, -20), (90, 0, 0), (-135, -30, 25), (170, 50, -40), (20, 10, 10), (0, 44, 0), (40, -45, 30)]:
            for style in ["Universal Edit (Preserve Scene)", "Camera Only (Short)"]:
                for (ax, ay) in [(0.5, 0.5), (0.2, 0.8)]:
                    combos.append([h, v, z, ax, ay, style, sp])
    script = (
        "const YAW_EPS = 10.0;\nconst PITCH_EPS = 8.0;\nconst ZOOM_EPS = 8.0;\n"
        "function joinClauses(clauses) {\n    if (clauses.length === 1) return clauses[0];\n    if (clauses.length === 2) return clauses[0] + ' and ' + clauses[1];\n    return clauses.slice(0, -1).join(', ') + ', and ' + clauses[clauses.length - 1];\n}\n"
        + block
        + "\nconst combos = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        "const out = combos.map((c) => [stripCameraConflicts(c[6]), buildCameraPromptPreview(c[0], c[1], c[2], c[3], c[4], c[5], c[6])]);\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    js_file = os.path.join(_tmp, "parity.js")
    open(js_file, "w", encoding="utf-8").write(script)
    proc = subprocess.run(["node", js_file], input=json.dumps(combos), capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        check("parity: node script runs", False, proc.stderr[-800:])
        return
    js_out = json.loads(proc.stdout)
    mism = []
    for c, (js_strip, js_prompt) in zip(combos, js_out):
        py_strip = nodes.strip_camera_conflicts(c[6])
        py_prompt = nodes.build_camera_prompt(c[0], c[1], c[2], c[3], c[4], c[5], c[6])
        if py_strip != js_strip or py_prompt != js_prompt:
            mism.append((c, py_strip, js_strip, py_prompt, js_prompt))
    check("parity: strip_camera_conflicts + build prompt identical in Python and JS (%d cases)" % len(combos), not mism,
          mism[:2] if mism else "")
    cleaned = nodes.strip_camera_conflicts(USER_PROMPT)
    check("cleanup removes 'slightly low angle' from user's prompt and keeps scene text",
          "slightly low angle" not in cleaned and "cyberpunk landscape" in cleaned and "neon-pink hair" in cleaned, cleaned[:160])
    p = nodes.build_camera_prompt(0, 44, -20, 0.5, 0.5, "Universal Edit (Preserve Scene)", USER_PROMPT)
    check("long prompt gets 'Final camera instruction:' reinforcement", "Final camera instruction:" in p)
    check("neutral camera keeps scene prompt untouched",
          nodes.build_camera_prompt(0, 0, 0, 0.5, 0.5, "Universal Edit (Preserve Scene)", USER_PROMPT) == USER_PROMPT.strip())


# ---------------------------------------------------------------------------
# 2/3. Pause loop with real aiohttp routes
# ---------------------------------------------------------------------------
async def run_pause_tests():
    from aiohttp.test_utils import TestClient, TestServer

    client = TestClient(TestServer(_fake_server.app))
    await client.start_server()
    node = nodes.InteractiveCameraAdjust()
    image = torch.rand(1, 576, 1024, 3)

    async def start_exec(node_id, **kw):
        holder = {}

        def run():
            threading.current_thread().name = "exec-" + node_id
            try:
                holder["out"] = node.execute(image=image, depth_mode="Off (2.5D Only)", node_id=node_id, **kw)
            except BaseException as exc:  # noqa
                holder["exc"] = exc

        th = threading.Thread(target=run, daemon=True)
        th.start()
        for _ in range(200):
            if node_id in nodes._node_states:
                break
            await asyncio.sleep(0.02)
        return th, holder

    async def wait_latest(node_id, req_id, timeout=8.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = await client.get("/camera_adjust/preview", params={"node_id": node_id})
            d = await r.json()
            if d.get("preview") and d["preview"].get("request_id") == req_id:
                return d["preview"]
            await asyncio.sleep(0.05)
        return None

    async def resume(node_id, **kw):
        body = {"node_id": node_id, "horizontal": 90, "vertical": 0, "zoom": 0}
        body.update(kw)
        r = await client.post("/camera_adjust/resume", json=body)
        return await r.json()

    # --- live preview available ---
    EVENTS.clear()
    RENDER_CALLS.clear()
    t_start = time.time()
    th, holder = await start_exec("n1", model=object(), clip=FakeClip(), vae=FakeVAE(), scene_prompt=USER_PROMPT)
    waiting = [p for e, p in EVENTS if e == "camera_adjust.waiting"]
    check("pause opens immediately with no upfront render", waiting and len(RENDER_CALLS) == 0 and time.time() - t_start < 2.0,
          "renders=%d, %.2fs" % (len(RENDER_CALLS), time.time() - t_start))
    wp = waiting[-1] if waiting else {}
    check("waiting payload carries live preview info",
          wp.get("can_live_preview") is True and wp.get("live_preview_mode") == "Auto on Release"
          and wp.get("preview_size") == 384 and wp.get("preview_steps") == 3,
          {k: wp.get(k) for k in ("can_live_preview", "live_preview_mode", "preview_size", "preview_steps")})

    r = await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "r1", "yaw": 90, "pitch": 0, "zoom": 0, "prompt": "orbit right"})
    d = await r.json()
    check("POST render_preview queues request", d.get("status") == "queued", d)
    p1 = await wait_latest("n1", "r1")
    check("pause thread renders one preview and stores it", p1 is not None and p1.get("kind") == "render" and len(RENDER_CALLS) == 1,
          {"preview": {k: v for k, v in (p1 or {}).items() if k != "image_b64"}, "calls": len(RENDER_CALLS)})
    if p1:
        check("preview is JPEG data URI at 384px longest side", p1["image_b64"].startswith("data:image/jpeg;base64,") and max(p1["width"], p1["height"]) == 384,
              (p1["width"], p1["height"]))
        check("render ran on the execution thread", RENDER_CALLS[0]["thread"] == "exec-n1", RENDER_CALLS[0]["thread"])
        c = RENDER_CALLS[0]
        check("sampler settings euler/simple/cfg1/denoise1, 3 steps", c["sampler"] == "euler" and c["scheduler"] == "simple" and c["cfg"] == 1.0 and c["denoise"] == 1.0 and c["steps"] == 3, c)
        check("preview prompt is the prompt box text", c["prompt"] == "orbit right")
    ready = [p for e, p in EVENTS if e == "camera_adjust.preview_ready"]
    status = [p for e, p in EVENTS if e == "camera_adjust.preview_status"]
    check("websocket preview_status(rendering) and preview_ready sent", status and status[-1].get("request_id") == "r1" and ready and ready[-1].get("request_id") == "r1")

    # cache hit from POST (same 3-degree bin)
    r = await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "r2", "yaw": 91, "pitch": 1, "zoom": 0, "prompt": "orbit right"})
    d = await r.json()
    check("second request at same angle hits cache immediately", d.get("status") == "cached" and d.get("cached") is True and d.get("elapsed") == 0.0 and len(RENDER_CALLS) == 1,
          {k: d.get(k) for k in ("status", "cached", "elapsed")})

    # different prompt -> new render
    r = await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "r3", "yaw": 90, "pitch": 0, "zoom": 0, "prompt": "edited prompt", "custom_edited": True})
    p3 = await wait_latest("n1", "r3")
    check("edited prompt is a separate cache entry and re-renders", p3 is not None and len(RENDER_CALLS) == 2 and RENDER_CALLS[-1]["prompt"] == "edited prompt")

    # neutral camera -> original, no render
    r = await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "r4", "yaw": 2, "pitch": -3, "zoom": 1, "prompt": ""})
    d = await r.json()
    check("neutral camera returns 'original' without rendering", d.get("status") == "original" and d.get("kind") == "original" and len(RENDER_CALLS) == 2, d.get("status"))

    # latest-wins: hold a render, queue two requests, only the latest runs
    global RENDER_GATE
    RENDER_GATE = threading.Event()
    before = len(RENDER_CALLS)
    await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "g1", "yaw": -60, "pitch": 0, "zoom": 0, "prompt": "left"})
    for _ in range(100):
        if len(RENDER_CALLS) > before:
            break
        await asyncio.sleep(0.02)
    await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "g2", "yaw": 140, "pitch": 0, "zoom": 0, "prompt": "behind"})
    await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "g3", "yaw": 150, "pitch": 20, "zoom": 0, "prompt": "behind high"})
    RENDER_GATE.set()
    RENDER_GATE = None
    pg3 = await wait_latest("n1", "g3")
    await asyncio.sleep(0.3)
    ids = [p.get("request_id") for e, p in EVENTS if e == "camera_adjust.preview_ready"]
    check("latest-wins: superseded queued request g2 is dropped", pg3 is not None and "g2" not in ids and len(RENDER_CALLS) == before + 2,
          {"ids": ids[-4:], "calls": len(RENDER_CALLS) - before})

    # Play during a render -> Pass 2 starts right after the render finishes
    RENDER_GATE = threading.Event()
    before = len(RENDER_CALLS)
    await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "p1", "yaw": -120, "pitch": 0, "zoom": 0, "prompt": "wrap"})
    for _ in range(100):
        if len(RENDER_CALLS) > before:
            break
        await asyncio.sleep(0.02)
    await resume("n1", horizontal=90)
    await asyncio.sleep(0.2)
    check("Play during render does not finish before render returns", th.is_alive())
    RENDER_GATE.set()
    RENDER_GATE = None
    th.join(timeout=5)
    check("Play breaks out of the pause loop cleanly", not th.is_alive() and "out" in holder, holder.get("exc"))
    if "out" in holder:
        out = holder["out"]
        check("Pass 2 outputs: switch_index=2 and cleaned prompt", out[4] == 2 and "slightly low angle" not in out[3] and "Final camera instruction:" in out[3], out[3][-120:])
    check("node state removed after resume", "n1" not in nodes._node_states)
    r = await client.post("/camera_adjust/render_preview", json={"node_id": "n1", "request_id": "late", "yaw": 30, "pitch": 0, "zoom": 0})
    check("render_preview after resume returns 404", r.status == 404)

    # --- fallback: missing model/clip/vae ---
    for label, kw in [("model/clip/vae omitted", {}), ("vae omitted", {"model": object(), "clip": FakeClip()}), ("live_preview Off", {"model": object(), "clip": FakeClip(), "vae": FakeVAE(), "live_preview": "Off"})]:
        EVENTS.clear()
        RENDER_CALLS.clear()
        nid = "fb_" + label.replace(" ", "_").replace("/", "_")
        th, holder = await start_exec(nid, **kw)
        wp = [p for e, p in EVENTS if e == "camera_adjust.waiting"][-1]
        r = await client.post("/camera_adjust/render_preview", json={"node_id": nid, "request_id": "x", "yaw": 90, "pitch": 0, "zoom": 0, "prompt": "a"})
        d = await r.json()
        await asyncio.sleep(0.7)
        await resume(nid, horizontal=45)
        th.join(timeout=5)
        check("fallback (%s): can_live_preview false, request disabled, no render, v1.2 output" % label,
              wp.get("can_live_preview") is False and d.get("status") == "disabled" and len(RENDER_CALLS) == 0
              and not th.is_alive() and holder.get("out", (None,) * 5)[4] == 2,
              {"can": wp.get("can_live_preview"), "reason": wp.get("live_preview_reason"), "status": d.get("status")})

    # manual mode still allows live preview
    EVENTS.clear()
    th, holder = await start_exec("man", model=object(), clip=FakeClip(), vae=FakeVAE(), live_preview="Manual Button Only")
    wp = [p for e, p in EVENTS if e == "camera_adjust.waiting"][-1]
    check("Manual Button Only keeps live preview available", wp.get("can_live_preview") is True and wp.get("live_preview_mode") == "Manual Button Only")
    await resume("man", skipped=True)
    th.join(timeout=5)
    check("Skip exits pause loop (switch_index=1)", not th.is_alive() and holder.get("out", (None,) * 5)[4] == 1)

    await client.close()


def test_interrupt():
    # Cancel while paused must raise out of the loop.
    node = nodes.InteractiveCameraAdjust()
    image = torch.rand(1, 64, 64, 3)
    flag = {"interrupt": False}
    orig = nodes._raise_if_interrupted

    def fake_raise():
        if flag["interrupt"]:
            raise InterruptedError("cancel")

    nodes._raise_if_interrupted = fake_raise
    holder = {}

    def run():
        try:
            node.execute(image=image, depth_mode="Off (2.5D Only)", node_id="int1")
        except BaseException as exc:
            holder["exc"] = exc

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.3)
    flag["interrupt"] = True
    th.join(timeout=3)
    nodes._raise_if_interrupted = orig
    check("ComfyUI Cancel interrupts the pause loop", not th.is_alive() and isinstance(holder.get("exc"), InterruptedError))
    check("state cleaned up after interrupt", "int1" not in nodes._node_states)


# ---------------------------------------------------------------------------
# 4. Workflow JSON validity & link consistency
# ---------------------------------------------------------------------------
def test_workflow():
    wf = json.load(open(os.path.join(PACK, "examples", "krea2_camera_adjust_workflow.json"), encoding="utf-8"))
    by_id = {n["id"]: n for n in wf["nodes"]}
    errors = []
    link_ids = set()
    for l in wf["links"]:
        lid, oid, oslot, tid, tslot, ltype = l
        if lid in link_ids:
            errors.append("dup link %s" % lid)
        link_ids.add(lid)
        o, t = by_id.get(oid), by_id.get(tid)
        if o is None or t is None:
            errors.append("link %s missing node" % lid)
            continue
        if lid not in (o["outputs"][oslot].get("links") or []):
            errors.append("link %s not listed on origin output" % lid)
        if t["inputs"][tslot].get("link") != lid:
            errors.append("link %s not on target input" % lid)
        if o["outputs"][oslot]["type"] != ltype or t["inputs"][tslot]["type"] != ltype:
            errors.append("link %s type mismatch" % lid)
    for n in wf["nodes"]:
        for inp in n.get("inputs", []) or []:
            if inp.get("link") is not None and inp["link"] not in link_ids:
                errors.append("node %s input %s dangling" % (n["id"], inp["name"]))
        for outp in n.get("outputs", []) or []:
            for lid in outp.get("links") or []:
                if lid not in link_ids:
                    errors.append("node %s output %s dangling %s" % (n["id"], outp["name"], lid))
    check("workflow links consistent", not errors, errors)
    check("last_link_id covers all links", wf["last_link_id"] >= max(link_ids))

    cam = next(n for n in wf["nodes"] if n["type"] == "InteractiveCameraAdjust")
    inputs = {i["name"]: i.get("link") for i in cam["inputs"]}
    check("workflow wires model/clip/vae into InteractiveCameraAdjust",
          all(inputs.get(k) is not None for k in ("model", "clip", "vae")), inputs)
    check("workflow widgets: Auto on Release, 3 steps, 384px",
          cam["widgets_values"][:6] == ["Always Pause", "Auto (Depth Anything V2 Small)", "Universal Edit (Preserve Scene)", "Auto on Release", 3, 384],
          cam["widgets_values"])
    clip = next(n for n in wf["nodes"] if n["type"] == "CLIPLoader")
    check("CLIPLoader type is krea2", clip["widgets_values"][1] == "krea2", clip["widgets_values"])
    style = next(n for n in wf["nodes"] if n["id"] == 2)
    check("Style Ref LoRA bypassed (mode 4)", style["mode"] == 4 and "style_reference" in style["widgets_values"][0])
    links = {l[0]: l for l in wf["links"]}
    src = {k: links[inputs[k]][1] for k in ("model", "clip", "vae")}
    check("model/clip/vae come from the Pass 1 loaders",
          by_id[src["clip"]]["type"] == "CLIPLoader" and by_id[src["vae"]]["type"] == "VAELoader" and by_id[src["model"]]["type"] == "ModelSamplingFlux",
          {k: by_id[v]["type"] for k, v in src.items()})


def test_shaders():
    js = open(os.path.join(PACK, "web", "js", "camera_adjust.js"), encoding="utf-8").read()
    import re
    shaders = re.findall(r"SHADER_SRC = `\n(.*?)`", js, re.S)
    pre = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif"
    check("every shader starts with the shared ANGLE precision preamble (%d shaders)" % len(shaders),
          len(shaders) >= 2 and all(s.startswith(pre) for s in shaders))
    check("v1.2 visualYaw mapping preserved", "yawSign * (absYaw / 90.0) * 62.0" in js)


if __name__ == "__main__":
    test_parity()
    asyncio.run(run_pause_tests())
    test_interrupt()
    test_workflow()
    test_shaders()
    failed = [r for r in RESULTS if not r[1]]
    print("\n%d/%d checks passed" % (len(RESULTS) - len(failed), len(RESULTS)))
    shutil.rmtree(_tmp, ignore_errors=True)
    sys.exit(1 if failed else 0)
