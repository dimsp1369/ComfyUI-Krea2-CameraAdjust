"""Tests for the VLM draft analyzer, scene-aware prompts, preview-mesh depth and Pin as Base.

Usage: python tests/test_vlm_and_pin.py   (CPU only, llama_cpp is mocked)
"""
import asyncio
import importlib.util
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)

import torch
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

_mm_stub = types.ModuleType("comfy.model_management")
_mm_stub.throw_exception_if_processing_interrupted = lambda: None
_mm_stub.intermediate_device = lambda: torch.device("cpu")
_mm_stub.intermediate_dtype = lambda: torch.float32
_mm_stub.soft_empty_cache = lambda: None
sys.modules["comfy"] = types.ModuleType("comfy")
sys.modules["comfy"].model_management = _mm_stub
sys.modules["comfy.model_management"] = _mm_stub

_tmp = tempfile.mkdtemp(prefix="ca_vlm_test_")
pkg_dir = os.path.join(_tmp, "cameraadjust_pkg")
shutil.copytree(PACK, pkg_dir, ignore=shutil.ignore_patterns("__pycache__", ".git", "tests"))
spec = importlib.util.spec_from_file_location(
    "cameraadjust_pkg", os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
)
pkg = importlib.util.module_from_spec(spec)
sys.modules["cameraadjust_pkg"] = pkg
spec.loader.exec_module(pkg)
nodes = sys.modules["cameraadjust_pkg.nodes"]
vlm_utils = sys.modules["cameraadjust_pkg.vlm_utils"]
depth_utils = sys.modules["cameraadjust_pkg.depth_utils"]
assert nodes._register_routes(), "routes not registered"
_fake_server.app.add_routes(_fake_server.routes)

# ---------------------------------------------------------------------------
# Fake sampler / encoder / depth / VLM
# ---------------------------------------------------------------------------
RENDER_CALLS = []
DEPTH_CALLS = []
VLM_CALLS = []


class _FakeTE:
    @staticmethod
    def execute(clip, prompt, vae=None, image1=None, image2=None, image3=None):
        class Out:
            pass
        o = Out()
        o.args = ([["cond", {"prompt": prompt, "image1": image1, "image2": image2}]],)
        return o


_qwen_mod = types.ModuleType("comfy_extras.nodes_qwen")
_qwen_mod.TextEncodeQwenImageEditPlus = _FakeTE
sys.modules.setdefault("comfy_extras", types.ModuleType("comfy_extras"))
sys.modules["comfy_extras.nodes_qwen"] = _qwen_mod


def _fake_common_ksampler(model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise=1.0):
    meta = positive[0][1]
    RENDER_CALLS.append({
        "prompt": meta["prompt"],
        "image1": meta.get("image1"),
        "image2": meta.get("image2"),
        "thread": threading.current_thread().name,
    })
    time.sleep(0.15)
    h, w = latent["samples"].shape[-2] * 8, latent["samples"].shape[-1] * 8
    return ({"samples": torch.full((1, 3, h, w), (len(RENDER_CALLS) % 5) / 5.0)},)


_comfy_nodes = types.ModuleType("nodes")
_comfy_nodes.common_ksampler = _fake_common_ksampler
sys.modules["nodes"] = _comfy_nodes


def _fake_estimate_depth(image):
    DEPTH_CALLS.append(tuple(image.shape))
    h, w = int(image.shape[1]), int(image.shape[2])
    ramp = torch.linspace(0, 1, w).view(1, 1, w, 1).expand(1, h, w, 3).contiguous()
    return ramp


depth_utils.estimate_depth = _fake_estimate_depth

CAR_CARD = {
    "subject": "vintage red sports car",
    "draft_orientation": "front_angled_right",
    "front_details": "round headlights, front grille, long hood, windshield",
    "rear_details": "glowing red taillights, rear bumper, trunk, rear windshield",
    "side_details": "sleek side profile, doors, wheels, side windows",
    "top_details": "roof, hood, and rain-slicked street from above",
}


def _fake_analyze(image_tensor, scene_prompt="", mode="Auto (Fastest Local QwenVL)", root=None, vlm_model="Auto"):
    VLM_CALLS.append({"mode": mode, "thread": threading.current_thread().name})
    time.sleep(0.1)
    return dict(CAR_CARD, model="fake-4b")


vlm_utils.analyze_draft_viewpoint = _fake_analyze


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
# 1. Discovery
# ---------------------------------------------------------------------------
def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GGUF")


def test_discovery():
    root = os.path.join(_tmp, "models", "LLM", "GGUF")
    m4 = os.path.join(root, "HauhauCS", "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive", "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")
    p4 = os.path.join(root, "HauhauCS", "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive", "mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf")
    m9 = os.path.join(root, "Qwen", "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf")
    p9 = os.path.join(root, "Huihui-Qwen3.5-9B-abliterated.mmproj-Q8_0.gguf")
    m27 = os.path.join(root, "Big", "Qwen3.5-27B-Something-Q4_K_M.gguf")
    p27 = os.path.join(root, "Big", "mmproj-Qwen3.5-27B-Something-F16.gguf")
    text_only = os.path.join(root, "TextOnly", "Llama-3-8B-Instruct-Q4_K_M.gguf")
    for f in (m4, p4, m9, p9, m27, p27, text_only):
        _touch(f)
    pairs = vlm_utils.discover_vlm_pairs(root)
    names = [p["name"] for p in pairs]
    by_name = {p["name"]: p for p in pairs}
    check("discovery finds 3 VLM pairs and skips text-only GGUF", len(pairs) == 3 and not any("Llama-3" in n for n in names), names)
    check("4B same-folder mmproj paired",
          by_name.get("Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M", {}).get("mmproj") == p4,
          by_name.get("Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q4_K_M", {}).get("mmproj"))
    check("9B sibling/parent-folder mmproj paired",
          by_name.get("Huihui-Qwen3.5-9B-abliterated.Q4_K_M", {}).get("mmproj") == p9,
          by_name.get("Huihui-Qwen3.5-9B-abliterated.Q4_K_M", {}).get("mmproj"))
    auto = vlm_utils.select_vlm_pair(pairs, "Auto (Fastest Local QwenVL)")
    nine = vlm_utils.select_vlm_pair(pairs, "Prefer 9B (Higher Accuracy)")
    check("Auto prefers the 4B pair", auto is not None and auto["model"] == m4, auto and auto["name"])
    check("Prefer 9B selects the 9B pair", nine is not None and nine["model"] == m9, nine and nine["name"])
    check("Off selects nothing", vlm_utils.select_vlm_pair(pairs, "Off") is None)
    check("missing root -> empty list", vlm_utils.discover_vlm_pairs(os.path.join(_tmp, "nope")) == [])
    check("no folder_paths -> empty list (unit-test fallback)", vlm_utils.discover_vlm_pairs(None) == [])


# ---------------------------------------------------------------------------
# 2. JSON parsing
# ---------------------------------------------------------------------------
def test_parsing():
    body = json.dumps(CAR_CARD)
    check("plain JSON parses", vlm_utils.parse_scene_card(body) == CAR_CARD)
    fenced = "```json\n" + body + "\n```"
    check("code-fenced JSON parses", vlm_utils.parse_scene_card(fenced) == CAR_CARD)
    think = "<think>\nThe car nose points to the right...\n</think>\n\n```json\n" + body + "\n```"
    check("<think> block + fences parses", vlm_utils.parse_scene_card(think) == CAR_CARD)
    prose = "Sure! Here is the result: " + body + " Hope that helps."
    check("JSON embedded in prose parses", vlm_utils.parse_scene_card(prose) == CAR_CARD)
    trailing = body[:-1] + ",}"
    check("trailing comma tolerated", vlm_utils.parse_scene_card(trailing) == CAR_CARD)
    check("malformed JSON -> None", vlm_utils.parse_scene_card("{\"subject\": ") is None)
    check("no JSON -> None", vlm_utils.parse_scene_card("I cannot tell.") is None)
    bad_orient = dict(CAR_CARD, draft_orientation="diagonal-ish")
    check("unknown orientation -> None", vlm_utils.parse_scene_card(json.dumps(bad_orient)) is None)
    no_subject = dict(CAR_CARD, subject="")
    check("missing subject -> None", vlm_utils.parse_scene_card(json.dumps(no_subject)) is None)
    check("None input -> None", vlm_utils.parse_scene_card(None) is None)


# ---------------------------------------------------------------------------
# 3. Scene-aware prompt parity
# ---------------------------------------------------------------------------
def test_scene_parity():
    js_src = open(os.path.join(PACK, "web", "js", "camera_adjust.js"), encoding="utf-8").read()
    start = js_src.index("// scene_prompt camera-conflict cleanup")
    end = js_src.index("// ---------------------------------------------------------------------------\n// WebGL Shader Sources")
    block = js_src[start:end]
    orientations = list(vlm_utils.ORIENTATIONS)
    yaws = [-180, -150, -135, -120, -92, -90, -60, -45, -20, -10, -9, 0, 10, 30, 45, 70, 90, 112, 135, 160, 180]
    pitches = [0, 15, 30, -30, 50]
    zooms = [0, -20, 30]
    cards = [CAR_CARD, dict(CAR_CARD, rear_details="", subject=""), None]
    overrides = [None, "relative", "facing_away", "profile_facing_left"]
    combos = []
    for oi, o in enumerate(orientations):
        for yaw in yaws:
            pitch = pitches[(oi + yaws.index(yaw)) % len(pitches)]
            zoom = zooms[(oi + yaws.index(yaw)) % len(zooms)]
            card = dict(cards[oi % len(cards)] or {}, draft_orientation=o) if cards[oi % len(cards)] is not None else None
            ov = overrides[(oi + yaws.index(yaw)) % len(overrides)]
            style = "Universal Edit (Preserve Scene)" if (oi + yaws.index(yaw)) % 2 == 0 else "Camera Only (Short)"
            sp = "A red car, slightly low angle, rainy neon street" if oi % 3 else ""
            combos.append([yaw, pitch, zoom, 0.5, 0.5, style, sp, card, ov])
    # long prompt reinforcement
    long_sp = " ".join(["detail"] * 90)
    combos.append([-92, 0, 0, 0.5, 0.5, "Universal Edit (Preserve Scene)", long_sp, CAR_CARD, None])
    combos.append([-92, 0, 0, 0.2, 0.8, "Universal Edit (Preserve Scene)", "car", CAR_CARD, None])

    script = (
        "const YAW_EPS = 10.0;\nconst PITCH_EPS = 8.0;\nconst ZOOM_EPS = 8.0;\n"
        "function joinClauses(clauses) {\n    if (clauses.length === 1) return clauses[0];\n    if (clauses.length === 2) return clauses[0] + ' and ' + clauses[1];\n    return clauses.slice(0, -1).join(', ') + ', and ' + clauses[clauses.length - 1];\n}\n"
        + block
        + "\nconst combos = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        "const out = combos.map((c) => buildCameraPromptPreview(c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8]));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    js_file = os.path.join(_tmp, "scene_parity.js")
    open(js_file, "w", encoding="utf-8").write(script)
    proc = subprocess.run(["node", js_file], input=json.dumps(combos), capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        check("scene parity: node script runs", False, proc.stderr[-1200:])
        return
    js_out = json.loads(proc.stdout)
    mism = []
    for c, js_p in zip(combos, js_out):
        py_p = nodes.build_camera_prompt(c[0], c[1], c[2], c[3], c[4], c[5], c[6], scene_card=c[7], draft_orientation=c[8])
        if py_p != js_p:
            mism.append((c, py_p, js_p))
    check("scene-aware prompt identical in Python and JS (%d cases, 8 orientations x yaw/pitch/zoom/overrides)" % len(combos),
          not mism, mism[:2] if mism else "")

    car = nodes.build_camera_prompt(-92, 0, 0, scene_prompt="A sleek vintage red sports car", scene_card=CAR_CARD)
    check("red car: front_angled_right + yaw -92 -> rear three-quarter with zero pink-elephant front negation",
          car.startswith("Rear three-quarter view from behind and to the left of the vintage red sports car, seen strictly from behind with the face and front completely out of view, showing glowing red taillights, rear bumper, trunk, rear windshield")
          and "round headlights" not in car
          and "facing away from the camera" not in car
          and "reverse-angle camera orbit:" in car
          and "Keep the exact same" not in car,
          car)
    exp = {
        45: "Straight-on front view of the vintage red sports car, showing round headlights",
        -135: "Direct rear view from straight behind the vintage red sports car, seen strictly from behind with the face and front completely out of view, showing glowing red taillights",
        90: "Front three-quarter view from the right of the vintage red sports car",
    }
    for yaw, prefix in exp.items():
        got = nodes.build_camera_prompt(yaw, 0, 0, scene_card=CAR_CARD)
        check("red car: yaw %+d -> %s" % (yaw, prefix[:40]), got.startswith(prefix), got[:120])
    hi = nodes.build_camera_prompt(-92, 30, 0, scene_card=CAR_CARD)
    check("pitch >= 25 mentions top_details", "showing roof, hood, and rain-slicked street from above" in hi, hi)
    rel = nodes.build_camera_prompt(-92, 0, 0, scene_card=CAR_CARD, draft_orientation="relative")
    check("manual 'Relative (No VLM)' falls back to relative orbit phrasing", rel.startswith("Orbit the camera a quarter turn to the left"), rel)
    noc = nodes.build_camera_prompt(-92, 0, 0)
    check("no scene card keeps Option 3 relative prompt", noc == rel, noc)

    # New VLM whole-scene JSON fields (optional, backwards-compatible with 6-key cards)
    rich_json = json.dumps({
        "subject": "cyberpunk woman",
        "draft_orientation": "facing_camera",
        "secondary_objects": "sleek black cyberpunk sports car with blue underglow",
        "front_details": "neon pink hair, glowing cyan eyes, smirk",
        "rear_details": "short neon pink hair, cropped holographic jacket, black bodysuit, high-heeled boots, one hand on car",
        "side_details": "cropped holographic jacket, sleek sports car profile",
        "top_details": "cropped holographic jacket, short neon pink hair, sports car hood",
        "opposite_side": "far opposite flank of the black cyberpunk sports car, back of the woman's head, shoulders, jacket, and boots",
        "background_layout": "rainy neon megacity skyscrapers behind the car, wet reflective rooftop in front",
        "style_summary": "short neon-pink hair, black synthetic leather bodysuit with neon green piping, cropped holographic jacket, sleek black sports car with blue underglow, rainy night neon blue magenta purple palette, atmospheric haze",
    })
    rich_card = vlm_utils.parse_scene_card(rich_json)
    check("rich VLM schema parses all 4 new optional fields",
          rich_card is not None
          and rich_card.get("secondary_objects") == "sleek black cyberpunk sports car with blue underglow"
          and "far opposite flank" in rich_card.get("opposite_side", "")
          and "megacity" in rich_card.get("background_layout", "")
          and "neon-pink hair" in rich_card.get("style_summary", ""),
          rich_card)

    cyber_sp = (
        "Shot description:\n\n"
        "wide cinematic 16:9 cyberpunk landscape, full body of the girl uncropped, sleek sports car in the foreground, "
        "expansive megacity filling the entire background, rainy night atmosphere, strong depth and scale."
        "Girl description:\n\n"
        "24-year-old East Asian woman with short neon-pink hair, glowing cyan cybernetic eyes, chrome facial implants "
        "along the cheekbones, pale skin with subtle glowing circuit tattoos, wearing a tight black synthetic leather "
        "bodysuit with neon green piping, cropped holographic jacket, high-heeled combat boots, confident expression with a slight smirk."
        "Environment description:\n\n"
        "sprawling nighttime megacity, endless glass skyscrapers, heavy rain, dominant electric blue, magenta and purple neon palette."
    )
    rear_py = nodes.build_camera_prompt(-134, 35, -15, 0.3, 0.5, scene_prompt=cyber_sp, scene_card=rich_card, pan_y=-20)
    low_r = rear_py.lower()
    check("rear -134/+35 prompt has whole-scene opposite-side orbit & reversed perspective",
          "reverse-angle camera orbit" in low_r
          and "far opposite side of the cyberpunk woman and sleek black cyberpunk sports car" in low_r
          and "reversed background layout" in low_r
          and "far opposite flank" in low_r,
          rear_py)
    check("rear -134/+35 prompt leaks ZERO pink-elephant facial tokens (eyes/smirk/facial/cheekbones)",
          all(tok not in low_r for tok in ("eyes", "smirk", "facial", "cheekbones", "gazing", "16:9", "in the foreground")),
          rear_py)
    check("rear -134/+35 prompt uses style_summary and has no double-period or missing period before Final",
          "Style & environment details:" in rear_py
          and "neon green piping" in low_r
          and ". Final camera instruction:" in rear_py
          and ".. Final" not in rear_py,
          rear_py[-200:])

    # Without VLM style_summary (fallback sanitization of raw scene_prompt)
    rear_san = nodes.build_camera_prompt(-134, 35, -15, scene_prompt=cyber_sp, scene_card=None)
    low_san = rear_san.lower()
    check("VLM-off fallback strips face/framing/spatial locks from scene_prompt at -134 deg",
          all(tok not in low_san for tok in ("eyes", "smirk", "facial", "cheekbones", "16:9", "in the foreground")),
          rear_san)
    check("small rotation (<90 deg) keeps raw scene_prompt behavior untouched",
          "smirk" in nodes.build_camera_prompt(35, 0, 0, scene_prompt=cyber_sp).lower())

    # Exact Python <-> JS parity on the new rich card + fallback cases
    parity_cases = [
        (-134, 35, -15, 0.3, 0.5, "Universal Edit (Preserve Scene)", cyber_sp, rich_card, None, 0, -20),
        (-134, 35, -15, 0.5, 0.5, "Universal Edit (Preserve Scene)", cyber_sp, None, None, 0, -20),
        (95, 0, 0, 0.5, 0.5, "Universal Edit (Preserve Scene)", cyber_sp, rich_card, None, 0, 0),
        (-92, 0, 0, 0.5, 0.5, "Universal Edit (Preserve Scene)", "A red car", CAR_CARD, "relative", 0, 0),
        (35, 0, 0, 0.5, 0.5, "Universal Edit (Preserve Scene)", cyber_sp, rich_card, None, 0, 0),
    ]
    js_script = (
        "const fs = require('fs');\n"
        "const src = fs.readFileSync('web/js/camera_adjust.js', 'utf8');\n"
        "const s = src.indexOf('const YAW_EPS');\n"
        "const e = src.indexOf('// WebGL Shader Sources');\n"
        "const mod = new Function(src.slice(s, e) + '; return buildCameraPromptPreview;');\n"
        "const bcp = mod();\n"
        "const cases = " + json.dumps(parity_cases) + ";\n"
        "console.log(JSON.stringify(cases.map(c => bcp(c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7],c[8],c[9],c[10]))));\n"
    )
    proc2 = subprocess.run(["node", "-e", js_script], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True, text=True)
    js_res2 = json.loads(proc2.stdout) if proc2.returncode == 0 else []
    mism2 = []
    for c, jp in zip(parity_cases, js_res2):
        pp = nodes.build_camera_prompt(c[0], c[1], c[2], c[3], c[4], c[5], c[6], scene_card=c[7], draft_orientation=c[8], pan_x=c[9], pan_y=c[10])
        if pp != jp:
            mism2.append((c[0], pp, jp))
    check("Python <-> JS exact parity on reverse-angle, rich card, sanitizer, and relative fallback",
          proc2.returncode == 0 and not mism2, mism2[:1] if mism2 else proc2.stderr)



# ---------------------------------------------------------------------------
# 4. Pause loop: VLM card, preview depth, pin / unpin, reset-like unpin, Play orientation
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
                holder["out"] = node.execute(image=image, node_id=node_id, **kw)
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

    async def wait_card(node_id, timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            r = await client.get("/camera_adjust/state", params={"node_id": node_id})
            d = await r.json()
            if d.get("vlm_status") not in (None, "pending"):
                return d
            await asyncio.sleep(0.05)
        return None

    check("vlm_mode widget options",
          nodes.InteractiveCameraAdjust.INPUT_TYPES()["required"]["vlm_mode"][0]
          == ["Auto (Fastest Local QwenVL)", "Prefer 9B (Higher Accuracy)", "Off"])
    check("output sockets preserve 0..4 and append denoise",
          nodes.InteractiveCameraAdjust.RETURN_NAMES == ("image", "preview_image", "depth_map", "camera_prompt", "switch_index", "denoise")
          and nodes.InteractiveCameraAdjust.RETURN_TYPES == ("IMAGE", "IMAGE", "IMAGE", "STRING", "INT", "FLOAT"))

    EVENTS.clear(); RENDER_CALLS.clear(); DEPTH_CALLS.clear(); VLM_CALLS.clear()
    t0 = time.time()
    th, holder = await start_exec("v1", model=object(), clip=FakeClip(), vae=FakeVAE(),
                                  scene_prompt="A sleek vintage red sports car on a rainy neon street")
    waiting = [p for e, p in EVENTS if e == "camera_adjust.waiting"]
    check("pause opens immediately (VLM runs after the widget opens)",
          bool(waiting) and time.time() - t0 < 1.5 and waiting[-1].get("vlm_status") == "pending",
          {"dt": round(time.time() - t0, 2), "vlm_status": waiting[-1].get("vlm_status") if waiting else None})
    st = await wait_card("v1")
    cards = [p for e, p in EVENTS if e == "camera_adjust.scene_card"]
    check("VLM scene card delivered via camera_adjust.scene_card and stored in /state",
          st is not None and st.get("scene_card", {}).get("draft_orientation") == "front_angled_right"
          and cards and cards[-1]["scene_card"]["subject"] == "vintage red sports car",
          st and st.get("vlm_status"))
    check("VLM ran once on the execution thread", len(VLM_CALLS) == 1 and VLM_CALLS[0]["thread"] == "exec-v1", VLM_CALLS)

    # live preview gets a depth map
    await client.post("/camera_adjust/render_preview", json={"node_id": "v1", "request_id": "a1", "yaw": -92, "pitch": 0, "zoom": 0, "prompt": ""})
    p1 = await wait_latest("v1", "a1")
    check("live preview payload includes depth_b64 PNG",
          p1 is not None and p1.get("kind") == "render" and str(p1.get("depth_b64", "")).startswith("data:image/png;base64,"),
          {k: (v[:30] if isinstance(v, str) else v) for k, v in (p1 or {}).items()})
    check("empty prompt box -> server builds scene-aware rear prompt from the VLM card",
          RENDER_CALLS and RENDER_CALLS[-1]["prompt"].startswith("Rear three-quarter view from behind and to the left"),
          RENDER_CALLS[-1]["prompt"][:100] if RENDER_CALLS else None)
    check("first preview uses image1=draft only", torch.equal(RENDER_CALLS[-1]["image1"], image) and RENDER_CALLS[-1]["image2"] is None)
    ready = [p for e, p in EVENTS if e == "camera_adjust.preview_ready"]
    check("preview_ready websocket event carries depth_b64", ready and ready[-1].get("depth_b64", "").startswith("data:image/png"))

    # pin
    r = await client.post("/camera_adjust/pin_preview", json={"node_id": "v1", "pin": True})
    d = await r.json()
    pinned_tensor = nodes._node_states["v1"].get("pinned_image")
    check("POST pin_preview pins latest preview tensor", r.status == 200 and d.get("pinned") is True and pinned_tensor is not None
          and d.get("meta", {}).get("yaw") == -92, d)

    await client.post("/camera_adjust/render_preview", json={"node_id": "v1", "request_id": "a2", "yaw": -110, "pitch": 10, "zoom": 0, "prompt": "nudge"})
    p2 = await wait_latest("v1", "a2")
    c = RENDER_CALLS[-1]
    check("after pin, next preview passes image1=draft AND image2=pinned",
          p2 is not None and torch.equal(c["image1"], image) and c["image2"] is not None and torch.equal(c["image2"], pinned_tensor) and p2.get("pinned_reference") is True,
          {"image2_matches_pinned": c["image2"] is not None and torch.equal(c["image2"], pinned_tensor), "pinned_reference": (p2 or {}).get("pinned_reference"), "calls": len(RENDER_CALLS)})

    # cache respects pin state
    r = await client.post("/camera_adjust/render_preview", json={"node_id": "v1", "request_id": "a3", "yaw": -110, "pitch": 10, "zoom": 0, "prompt": "nudge"})
    d = await r.json()
    check("cached pinned preview returned without private tensor fields", d.get("status") == "cached" and not any(k.startswith("_") for k in d), list(d.keys()))

    # unpin
    r = await client.post("/camera_adjust/pin_preview", json={"node_id": "v1", "pin": False})
    d = await r.json()
    check("unpin clears pinned image", d.get("pinned") is False and nodes._node_states["v1"].get("pinned_image") is None, d)
    before = len(RENDER_CALLS)
    await client.post("/camera_adjust/render_preview", json={"node_id": "v1", "request_id": "a4", "yaw": -110, "pitch": 10, "zoom": 0, "prompt": "nudge"})
    p4 = await wait_latest("v1", "a4")
    check("after unpin, preview renders again with image1 only (pin-aware cache)",
          p4 is not None and len(RENDER_CALLS) == before + 1 and RENDER_CALLS[-1]["image2"] is None,
          {"status_kind": (p4 or {}).get("kind"), "calls": len(RENDER_CALLS) - before})

    # re-pin, then Play with manual orientation override
    await client.post("/camera_adjust/pin_preview", json={"node_id": "v1", "pin": True})
    r = await client.post("/camera_adjust/resume", json={"node_id": "v1", "horizontal": -92, "vertical": 0, "zoom": 0,
                                                     "custom_prompt_edited": False, "draft_orientation": "front_angled_right"})
    th.join(timeout=5)
    out = holder.get("out")
    check("Play with draft_orientation builds scene-aware rear prompt",
          out is not None and out[4] == 2 and out[3].startswith("Rear three-quarter view from behind and to the left"), out[3][:100] if out else holder.get("exc"))
    check("outputs are 6 values with denoise=1.0", out is not None and len(out) == 6 and abs(out[5] - 1.0) < 1e-6)

    # Play override to relative
    EVENTS.clear()
    th, holder = await start_exec("v2", model=object(), clip=FakeClip(), vae=FakeVAE(), scene_prompt="car")
    await wait_card("v2")
    await client.post("/camera_adjust/resume", json={"node_id": "v2", "horizontal": -92, "vertical": 0, "zoom": 0, "draft_orientation": "relative"})
    th.join(timeout=5)
    out = holder.get("out")
    check("Play with draft_orientation=relative keeps relative phrasing", out is not None and out[3].startswith("Orbit the camera a quarter turn to the left"), out[3][:80] if out else holder.get("exc"))

    # pin without preview
    th, holder = await start_exec("v3", model=object(), clip=FakeClip(), vae=FakeVAE())
    r = await client.post("/camera_adjust/pin_preview", json={"node_id": "v3", "pin": True})
    d = await r.json()
    check("pin before any preview -> no_preview", d.get("status") == "no_preview" and d.get("pinned") is False, d)
    await client.post("/camera_adjust/resume", json={"node_id": "v3", "skipped": True})
    th.join(timeout=5)
    r = await client.post("/camera_adjust/pin_preview", json={"node_id": "v3", "pin": True})
    check("pin after resume -> 404", r.status == 404)

    # VLM off
    VLM_CALLS.clear(); EVENTS.clear()
    th, holder = await start_exec("v4", model=object(), clip=FakeClip(), vae=FakeVAE(), vlm_mode="Off")
    await asyncio.sleep(0.4)
    wp = [p for e, p in EVENTS if e == "camera_adjust.waiting"][-1]
    check("vlm_mode Off: no VLM call, vlm_status off", len(VLM_CALLS) == 0 and wp.get("vlm_status") == "off", wp.get("vlm_status"))
    await client.post("/camera_adjust/resume", json={"node_id": "v4", "skipped": True})
    th.join(timeout=5)

    # depth off -> no preview depth
    DEPTH_CALLS.clear()
    th, holder = await start_exec("v5", model=object(), clip=FakeClip(), vae=FakeVAE(), depth_mode="Off (2.5D Only)", vlm_mode="Off")
    await client.post("/camera_adjust/render_preview", json={"node_id": "v5", "request_id": "d1", "yaw": 60, "pitch": 0, "zoom": 0, "prompt": "x"})
    p = await wait_latest("v5", "d1")
    check("depth Off: preview has empty depth_b64 and no depth estimation", p is not None and p.get("depth_b64") == "" and len(DEPTH_CALLS) == 0,
          {"depth_b64": (p or {}).get("depth_b64"), "depth_calls": len(DEPTH_CALLS)})
    await client.post("/camera_adjust/resume", json={"node_id": "v5", "skipped": True})
    th.join(timeout=5)

    await client.close()


# ---------------------------------------------------------------------------
# 5. Real analyze_draft_viewpoint with mocked llama_cpp (handler choice + unload)
# ---------------------------------------------------------------------------
def test_mocked_llama():
    root = os.path.join(_tmp, "models", "LLM", "GGUF")
    created = {"handlers": [], "llamas": [], "closed": 0}

    class _H:
        def __init__(self, kind, **kw):
            self.kind = kind
            self.kw = kw
            created["handlers"].append(self)

        def close(self):
            created["closed"] += 1

    lcf = types.ModuleType("llama_cpp.llama_chat_format")
    lcf.Qwen35ChatHandler = lambda **kw: _H("Qwen35", **kw)
    lcf.Qwen3VLChatHandler = lambda **kw: _H("Qwen3VL", **kw)
    lcf.GenericMTMDChatHandler = lambda **kw: _H("Generic", **kw)
    llama_mod = types.ModuleType("llama_cpp")
    llama_mod.llama_chat_format = lcf
    answer = {"text": "<think>x</think>```json\n" + json.dumps(CAR_CARD) + "\n```"}
    fail_gpu = {"on": False}

    class Llama:
        def __init__(self, model_path, chat_handler, n_ctx, n_gpu_layers, verbose):
            if fail_gpu["on"] and n_gpu_layers == -1:
                raise RuntimeError("CUDA error: out of memory")
            self.n_gpu_layers = n_gpu_layers
            self.model_path = model_path
            self.handler = chat_handler
            created["llamas"].append(self)

        def create_chat_completion(self, messages, temperature, max_tokens):
            url = messages[1]["content"][0]["image_url"]["url"]
            assert url.startswith("data:image/jpeg;base64,")
            return {"choices": [{"message": {"content": answer["text"]}}]}

        def close(self):
            created["closed"] += 1

    llama_mod.Llama = Llama
    sys.modules["llama_cpp"] = llama_mod
    sys.modules["llama_cpp.llama_chat_format"] = lcf

    # use the real function from the module source (we replaced the attribute with a fake earlier)
    import importlib
    real = importlib.reload(vlm_utils)
    img = torch.rand(1, 576, 1024, 3)
    card = real.analyze_draft_viewpoint(img, scene_prompt="car", mode="Auto (Fastest Local QwenVL)", root=root)
    h = created["handlers"][-1]
    check("mocked VLM returns scene card", card is not None and card["draft_orientation"] == "front_angled_right", card)
    check("4B Qwen3.5 uses Qwen35ChatHandler(enable_thinking=False)",
          h.kind == "Qwen35" and h.kw.get("enable_thinking") is False and h.kw.get("clip_model_path", "").endswith("BF16.gguf"), (h.kind, h.kw))
    check("VLM objects closed/unloaded after analysis", created["closed"] >= 2, created["closed"])
    card9 = real.analyze_draft_viewpoint(img, mode="Prefer 9B (Higher Accuracy)", root=root)
    check("Prefer 9B loads the 9B model", created["llamas"][-1].model_path.endswith("Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf") and card9 is not None)
    fail_gpu["on"] = True
    card_cpu = real.analyze_draft_viewpoint(img, root=root)
    check("GPU OOM falls back to n_gpu_layers=0", card_cpu is not None and created["llamas"][-1].n_gpu_layers == 0)
    answer["text"] = "garbage"
    check("invalid VLM answer -> None", real.analyze_draft_viewpoint(img, root=root) is None)
    check("Off -> None without loading", real.analyze_draft_viewpoint(img, mode="Off", root=root) is None)


# ---------------------------------------------------------------------------
# 6. Static checks
# ---------------------------------------------------------------------------
def test_static():
    for fn in ("nodes.py", "vlm_utils.py", "prerender_utils.py", "depth_utils.py", "__init__.py"):
        try:
            py_compile.compile(os.path.join(PACK, fn), doraise=True)
            ok = True
        except Exception as exc:
            ok = False
            print(exc)
        check("py_compile %s" % fn, ok)
    proc = subprocess.run(["node", "--check", os.path.join(PACK, "web", "js", "camera_adjust.js")], capture_output=True, text=True)
    check("node --check camera_adjust.js", proc.returncode == 0, proc.stderr[-400:])
    js = open(os.path.join(PACK, "web", "js", "camera_adjust.js"), encoding="utf-8").read()
    import re
    shaders = re.findall(r"SHADER_SRC = `\n(.*?)`", js, re.S)
    pre = "#ifdef GL_FRAGMENT_PRECISION_HIGH\nprecision highp float;\n#else\nprecision mediump float;\n#endif"
    check("shaders keep shared ANGLE precision preamble (%d)" % len(shaders), len(shaders) >= 2 and all(s.startswith(pre) for s in shaders))
    check("JS has Pin as Base + draft orientation dropdown + pin route", "Pin as Base" in js and "draft-orientation" in js and "/camera_adjust/pin_preview" in js)
    check("Reset clears preview + pin", "function resetCameraToDraft" in js and "resetLivePreview();" in js)

    wf = json.load(open(os.path.join(PACK, "examples", "krea2_camera_adjust_workflow.json"), encoding="utf-8"))
    check("workflow has 34 links (3DGS VAEEncode + denoise)", len(wf["links"]) == 34, len(wf["links"]))
    by_id = {n["id"]: n for n in wf["nodes"]}
    errors = []
    for lid, oid, oslot, tid, tslot, ltype in wf["links"]:
        o, t = by_id.get(oid), by_id.get(tid)
        if o is None or t is None:
            errors.append(lid)
            continue
        if lid not in (o["outputs"][oslot].get("links") or []) or t["inputs"][tslot].get("link") != lid:
            errors.append(lid)
    check("workflow links consistent", not errors, errors)
    cam = next(n for n in wf["nodes"] if n["type"] == "InteractiveCameraAdjust")
    check("workflow widgets have vlm_mode Auto and preview_3d_mode",
          cam["widgets_values"] == ["Always Pause", "Auto (Depth Anything V2 Small)", "Universal Edit (Preserve Scene)", "Auto on Release", 3, 384, "Auto (Fastest Local QwenVL)", "3DGS (SHARP)", "Auto"],
          cam["widgets_values"])
    check("CLIPLoader krea2 + Style Ref LoRA bypassed", next(n for n in wf["nodes"] if n["type"] == "CLIPLoader")["widgets_values"][1] == "krea2" and by_id[2]["mode"] == 4)



# ---------------------------------------------------------------------------
# 6. Built-in transformers VLM, dynamic vlm_model selector, and fallback routing
# ---------------------------------------------------------------------------
def test_transformers_vlm_and_selector():
    import tempfile

    opt = nodes.InteractiveCameraAdjust.INPUT_TYPES()["optional"]
    check("INPUT_TYPES has optional vlm_model defaulting to Auto",
          "vlm_model" in opt
          and opt["vlm_model"][1]["default"] == vlm_utils.VLM_MODEL_AUTO
          and vlm_utils.VLM_MODEL_AUTO in opt["vlm_model"][0]
          and vlm_utils.VLM_BUILTIN_LABEL in opt["vlm_model"][0],
          list(opt.keys()))

    with tempfile.TemporaryDirectory() as tmp:
        llm_root = os.path.join(tmp, "LLM")
        gguf_dir = os.path.join(llm_root, "GGUF")
        hf_vlm = os.path.join(llm_root, "Qwen-VL", "Qwen3.5-4B-heretic-v2")
        hf_text = os.path.join(llm_root, "TextOnly-7B")
        os.makedirs(gguf_dir, exist_ok=True)
        os.makedirs(hf_vlm, exist_ok=True)
        os.makedirs(hf_text, exist_ok=True)

        open(os.path.join(gguf_dir, "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf"), "wb").write(b"x")
        open(os.path.join(gguf_dir, "Huihui-Qwen3.5-9B-abliterated.mmproj-Q8_0.gguf"), "wb").write(b"x")
        with open(os.path.join(hf_vlm, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}, fh)
        open(os.path.join(hf_vlm, "model.safetensors"), "wb").write(b"x")
        with open(os.path.join(hf_text, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}, fh)
        open(os.path.join(hf_text, "model.safetensors"), "wb").write(b"x")

        labels = vlm_utils.list_available_vlm_models(root=llm_root)
        check("list_available_vlm_models finds Auto, Built-in, local HF VLM, and GGUF (excludes text-only)",
              labels[0] == "Auto"
              and labels[1] == vlm_utils.VLM_BUILTIN_LABEL
              and "HF: Qwen-VL/Qwen3.5-4B-heretic-v2" in labels
              and "GGUF: Huihui-Qwen3.5-9B-abliterated.Q4_K_M" in labels
              and not any("TextOnly-7B" in l for l in labels),
              labels)

        prev_nd = os.environ.get("VLM_NO_DOWNLOAD")
        os.environ["VLM_NO_DOWNLOAD"] = "1"
        try:
            raised = False
            try:
                vlm_utils._resolve_builtin_model_source(root=llm_root)
            except FileNotFoundError:
                raised = True
            check("VLM_NO_DOWNLOAD=1 blocks built-in download cleanly", raised)
        finally:
            if prev_nd is None:
                os.environ.pop("VLM_NO_DOWNLOAD", None)
            else:
                os.environ["VLM_NO_DOWNLOAD"] = prev_nd

        rich_reply = json.dumps({
            "subject": "cyberpunk woman",
            "draft_orientation": "facing_camera",
            "secondary_objects": "black sports car",
            "front_details": "pink hair, eyes",
            "rear_details": "back of head, holographic jacket",
            "side_details": "sleek car flank",
            "top_details": "roof and hood",
            "opposite_side": "far side of black sports car and woman's back",
            "background_layout": "neon city behind car",
            "style_summary": "neon cyberpunk rainy night",
        })
        seen_tf = {}

        class _FakeProc:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                seen_tf["has_image_slot"] = any(p.get("type") == "image" for m in msgs for p in (m["content"] if isinstance(m["content"], list) else []))
                return "<prompt>"
            def __call__(self, text=None, images=None, return_tensors="pt"):
                from PIL import Image as _PI
                seen_tf["is_pil"] = isinstance(images[0], _PI.Image)
                return {"input_ids": torch.tensor([[1, 2, 3]])}
            def decode(self, ids, skip_special_tokens=True):
                return rich_reply

        class _FakeModel:
            def to(self, dev): return self
            def eval(self): return self
            def generate(self, **kw):
                seen_tf["max_new_tokens"] = kw.get("max_new_tokens")
                return torch.tensor([[1, 2, 3, 9, 10]])

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoProcessor = type("AP", (), {"from_pretrained": staticmethod(lambda src, **kw: _FakeProc())})
        fake_tf.AutoModelForImageTextToText = type("AM", (), {"from_pretrained": staticmethod(lambda src, **kw: _FakeModel())})
        prev_tf = sys.modules.get("transformers")
        sys.modules["transformers"] = fake_tf
        try:
            pil = vlm_utils._image_to_pil(torch.zeros((1, 64, 64, 3)))
            card = vlm_utils._run_transformers_vlm(pil, hf_vlm, scene_prompt="rainy street", display_name="Qwen3.5-4B-heretic-v2")
            check("_run_transformers_vlm uses PIL input (no qwen-vl-utils) and parses rich card",
                  card is not None
                  and card["backend"] == "transformers"
                  and card["model"] == "Qwen3.5-4B-heretic-v2"
                  and card["secondary_objects"] == "black sports car"
                  and seen_tf.get("is_pil") is True
                  and seen_tf.get("has_image_slot") is True
                  and seen_tf.get("max_new_tokens") == vlm_utils.VLM_MAX_TOKENS,
                  (card, seen_tf))
        finally:
            if prev_tf is None: sys.modules.pop("transformers", None)
            else: sys.modules["transformers"] = prev_tf

        routed = []
        orig_tf_try = vlm_utils._try_builtin_transformers
        orig_tf_run = vlm_utils._run_transformers_vlm
        orig_gguf_run = vlm_utils._run_gguf_vlm
        orig_llama_ok = vlm_utils._llama_cpp_available
        try:
            vlm_utils._try_builtin_transformers = lambda img, sp, root: routed.append(("builtin",)) or {"subject": "s", "draft_orientation": "facing_camera", "backend": "transformers", "model": "builtin"}
            vlm_utils._run_transformers_vlm = lambda pil, src, scene_prompt="", display_name=None: routed.append(("hf", display_name)) or {"subject": "s", "draft_orientation": "facing_camera", "backend": "transformers", "model": display_name}
            vlm_utils._run_gguf_vlm = lambda img, pair, scene_prompt="": routed.append(("gguf", pair["name"])) or {"subject": "s", "draft_orientation": "facing_camera", "backend": "gguf", "model": pair["name"]}
            vlm_utils._llama_cpp_available = lambda: False

            img = torch.zeros((1, 32, 32, 3))
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_AUTO, root=llm_root, vlm_model=vlm_utils.VLM_BUILTIN_LABEL)
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_AUTO, root=llm_root, vlm_model="HF: Qwen-VL/Qwen3.5-4B-heretic-v2")
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_AUTO, root=llm_root, vlm_model="GGUF: Huihui-Qwen3.5-9B-abliterated.Q4_K_M")
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_AUTO, root=llm_root, vlm_model="Auto")
            vlm_utils._llama_cpp_available = lambda: True
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_AUTO, root=llm_root, vlm_model="Auto")
            vlm_utils.analyze_draft_viewpoint(img, mode=vlm_utils.VLM_OFF, root=llm_root, vlm_model=vlm_utils.VLM_BUILTIN_LABEL)

            check("analyze_draft_viewpoint routing (Built-in, HF, GGUF->builtin fallback, Auto w/o & w/ llama_cpp, Off)",
                  routed == [
                      ("builtin",),
                      ("hf", "Qwen-VL/Qwen3.5-4B-heretic-v2"),
                      ("builtin",),
                      ("hf", "Qwen-VL/Qwen3.5-4B-heretic-v2"),
                      ("gguf", "Huihui-Qwen3.5-9B-abliterated.Q4_K_M"),
                  ],
                  routed)
        finally:
            vlm_utils._try_builtin_transformers = orig_tf_try
            vlm_utils._run_transformers_vlm = orig_tf_run
            vlm_utils._run_gguf_vlm = orig_gguf_run
            vlm_utils._llama_cpp_available = orig_llama_ok



# ---------------------------------------------------------------------------
# 7. 3D Ref prompt preserves full user scene_prompt (strips only camera conflicts)
# ---------------------------------------------------------------------------
def test_3dref_preserves_scene_prompt():
    full_sp = (
        "Shot description:\n"
        "slightly low angle, 16:9 cyberpunk landscape, full body of the girl uncropped, sleek sports car in the foreground, expansive megacity in the background.\n"
        "Girl description:\n"
        "24-year-old East Asian woman with short neon-pink hair, glowing cyan cybernetic eyes, chrome facial implants along the cheekbones, black bodysuit with neon green piping, cropped holographic jacket, slight smirk.\n"
        "Environment description:\n"
        "sprawling nighttime megacity, holographic billboards, heavy rain, electric blue and magenta neon palette.\n"
        "Action description:\n"
        "leaning casually against the hood of a sleek black cyberpunk sports car with glowing blue underglow, gazing out over the city.\n"
        "Quality and style:\n"
        "masterpiece, ultra detailed, hyperrealistic cyberpunk aesthetic, volumetric god rays."
    )
    card_with_summary = {
        "subject": "cyberpunk woman",
        "draft_orientation": "profile_facing_right",
        "style_summary": "short one-line VLM summary",
    }
    p_full = nodes.build_3dref_prompt(full_sp, scene_card=card_with_summary, prompt_style="Universal Edit (Preserve Scene)")
    check("3D Ref preserves full multi-section scene_prompt even when VLM style_summary exists",
          p_full.startswith(nodes.REF3D_FAITHFUL_BASE_PROMPT + "\n\n")
          and "slightly low angle" not in p_full.lower()
          and "Girl description:" in p_full
          and "glowing cyan cybernetic eyes" in p_full
          and "slight smirk" in p_full
          and "Environment description:" in p_full
          and "Action description:" in p_full
          and "Quality and style:" in p_full
          and "short one-line VLM summary" not in p_full,
          p_full)
    p_fb = nodes.build_3dref_prompt("", scene_card=card_with_summary, prompt_style="Universal Edit (Preserve Scene)")
    check("3D Ref falls back to style_summary only when scene_prompt is empty",
          p_fb == nodes.REF3D_FAITHFUL_BASE_PROMPT + "\n\nStyle & environment details: short one-line VLM summary.",
          p_fb)
    p_short = nodes.build_3dref_prompt(full_sp, scene_card=card_with_summary, prompt_style="Camera Only (Short)")
    check("3D Ref Camera Only (Short) returns base prompt only",
          p_short == nodes.REF3D_FAITHFUL_BASE_PROMPT, p_short)
    p_only_conflict = nodes.build_3dref_prompt("slightly low angle", scene_card=card_with_summary, prompt_style="Universal Edit (Preserve Scene)")
    check("3D Ref falls back to style_summary if scene_prompt becomes empty after conflict strip",
          p_only_conflict == p_fb, p_only_conflict)

    # Exact Python <-> JS parity
    cases = [
        (full_sp, card_with_summary, "Universal Edit (Preserve Scene)"),
        ("", card_with_summary, "Universal Edit (Preserve Scene)"),
        ("slightly low angle", card_with_summary, "Universal Edit (Preserve Scene)"),
        ("", None, "Universal Edit (Preserve Scene)"),
        (full_sp, card_with_summary, "Camera Only (Short)"),
    ]
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    js_code = (
        "const fs = require('fs');\n"
        "const src = fs.readFileSync('web/js/camera_adjust.js', 'utf8');\n"
        "const s = src.indexOf('const YAW_EPS');\n"
        "const e = src.indexOf('// WebGL Shader Sources');\n"
        "const fn = new Function(src.slice(s, e) + '; return build3dRefPrompt;')();\n"
        "const cases = " + json.dumps(cases) + ";\n"
        "console.log(JSON.stringify(cases.map(c => fn(c[0], c[1], c[2]))));\n"
    )
    proc = subprocess.run(["node", "-e", js_code], cwd=repo_root, capture_output=True, text=True)
    js_out = json.loads(proc.stdout) if proc.returncode == 0 else []
    mism = []
    for c, jp in zip(cases, js_out):
        pp = nodes.build_3dref_prompt(c[0], c[1], c[2])
        if pp != jp:
            mism.append((c[2], pp, jp))
    check("3D Ref prompt exact Python <-> JS parity (5 cases)",
          proc.returncode == 0 and not mism, mism[:1] if mism else proc.stderr)

if __name__ == "__main__":
    test_discovery()
    test_parsing()
    test_scene_parity()
    asyncio.run(run_pause_tests())
    test_mocked_llama()
    test_static()
    test_transformers_vlm_and_selector()
    test_3dref_preserves_scene_prompt()
    failed = [r for r in RESULTS if not r[1]]
    print("\n%d/%d checks passed" % (len(RESULTS) - len(failed), len(RESULTS)))
    shutil.rmtree(_tmp, ignore_errors=True)
    sys.exit(1 if failed else 0)
