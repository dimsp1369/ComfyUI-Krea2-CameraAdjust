# ComfyUI-CameraAdjust

Interactive 3D camera-angle adjustment node for **ComfyUI** — pause mid-workflow right after Pass 1, orbit the camera in real time inside an embedded **WebGL 1.0 3D Gaussian Splatting (Apple SHARP)** viewer (with **2.5D Depth** fallback), optionally render a fast **Live Preview**, and click **Play** to drive Pass 2 with exact camera geometry, hole-filled `3D Ref` conditioning, VAE init-latent + `denoise`, and scene-aware prompts.

Works with **any scene** (characters, vehicles, objects, interiors, landscapes) and **any image-edit / generation workflow** (Krea 2, Qwen-Image-Edit, Flux, SDXL, etc.).

![Interactive Camera Adjust Node](docs/node_preview.png)

---

## Key Features

- **Pause / Play / Skip mid-workflow:** pauses inside the node with `threading.Event`, full ComfyUI **Stop/Cancel** support, and browser reload recovery (`GET /camera_adjust/state`).
- **Real-time WebGL 1.0 3D Gaussian Splatting (Apple SHARP):**
  - Vendored pure-PyTorch inference (`sharp_backend/`) — **zero CUDA/C++ compilation** and zero `gsplat` dependency.
  - Prunes to `550,000` angular-importance splats (~16.8 MiB binary `.splat`), sorted front-to-back in an inline Web Worker and rendered in ANGLE-safe WebGL 1.0.
  - **2.5D Depth fallback:** instant perspective-warped plane using built-in **Depth Anything V2 Small**, an external `depth_map`, or flat 2.5D.
- **Foreground auto-pivot, 3D Anchor & Pan X/Y:**
  - Automatically computes a foreground 25th-percentile pivot depth so orbits stay centered on the subject.
  - **Anchor** button or **Shift + Left-Click** sets a custom zero-jump 3D orbit pivot with a live projected marker dot.
  - **Pan X / Pan Y** sliders and **Right-click / Middle-click drag** pan smoothly across the frame.
- **Live Preview (lazy on-release):**
  - Renders one fast placeholder of the current camera angle when you release a slider/drag (or click **Render Preview**), with **Auto: On/Off**, caching, and **Pin as Base** dual-reference chaining.
- **`3D Ref` transfer (`|yaw| <= 85°`):**
  - Exports transparent-background PNGs (`alpha = 0` in disoccluded voids) and runs fast multi-scale normalized Gaussian hole fill (`fill_3dgs_holes`) so Krea 2 never sees hard `#000000` seams.
  - Swaps conditioning roles automatically: `image` (slot 0 → `image1`) carries the **hole-filled 3DGS render** and `preview_image` (slot 1 → `image2`) carries the **original crisp draft**.
  - Encodes the hole-filled 3DGS render as a **VAE init-latent** paired with the configurable **`3D Denoise`** slider (default `0.70`, range `0.45–1.00`) and `denoise` output (slot 5).
  - Keeps your full multi-section `scene_prompt` intact (stripping only conflicting camera-angle phrases) while locking framing to `Image 1`.
- **Full `±180°` orbit & built-in zero-compile VLM:**
  - Automatically skips `3D Ref` past `±85°` yaw so rear disocclusions do not pull the camera back.
  - Built-in **`Qwen/Qwen2.5-VL-3B-Instruct`** via pure PyTorch + `transformers` (no `llama-cpp-python`, no `qwen-vl-utils`) analyzes the draft once for subject, orientation, supporting objects, opposite side, background layout, and style summary, then frees GPU VRAM immediately.
  - Dynamic **`vlm_model`** dropdown lets you choose `Auto`, the built-in `Qwen2.5-VL-3B-Instruct (transformers)`, any local HuggingFace VLM folder in `ComfyUI/models/LLM/`, or any local GGUF + mmproj pair in `ComfyUI/models/LLM/GGUF/` (optional `llama-cpp-python`).
  - Reverse-angle prompts eliminate front-face negation leakage and direct a whole-scene 3D camera orbit (rotating supporting objects/vehicles and reversing background perspective).

---

## Installation

Two steps — **no compiler or `llama-cpp-python` required**:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dimsp1369/ComfyUI-Krea2-CameraAdjust.git
cd ComfyUI-Krea2-CameraAdjust
pip install -r requirements.txt
```

Restart ComfyUI and hard-refresh the browser (`Ctrl+F5`).

> **Note:** `llama-cpp-python` is **not required**. It is only used optionally if you manually select a local `GGUF:` model pair from the `vlm_model` dropdown.

---

## Auto-Downloaded Models

All models load lazily on first use and release GPU VRAM immediately after running so Pass 2 keeps full VRAM.

| Model | Purpose | Approx. Size | Target Folder | Offline Guard |
| --- | --- | --- | --- | --- |
| Apple SHARP (`sharp_2572gikvuh.pt`) | Single-image 3D Gaussian Splatting | ~2.6 GB | `ComfyUI/models/sharp/` | `SHARP_NO_DOWNLOAD=1` |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Built-in zero-compile VLM scene analyzer | ~6.5–7.5 GB | `ComfyUI/models/LLM/Qwen2.5-VL-3B-Instruct/` | `VLM_NO_DOWNLOAD=1` |
| `depth-anything/Depth-Anything-V2-Small-hf` | 2.5D depth-parallax fallback | ~100 MB | HuggingFace cache | — |

---

## Node Reference: `Interactive Camera Adjust` (Category: `image/camera`)

### Inputs

| Name | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `image` | `IMAGE` | Yes | — | Pass 1 draft image to inspect and re-angle. |
| `pause_mode` | Combo | Yes | `Always Pause` | `Always Pause` (`IS_CHANGED = NaN`) or `Bypass (Pass Through)`. |
| `depth_mode` | Combo | Yes | `Auto (Depth Anything V2 Small)` | `Auto (Depth Anything V2 Small)`, `External depth_map`, or `Off (2.5D Only)`. |
| `prompt_style` | Combo | Yes | `Universal Edit (Preserve Scene)` | Preserve full scene prompt or emit short camera-only instructions. |
| `live_preview` | Combo | Yes | `Auto on Release` | Fast placeholder preview mode (`Auto on Release`, `Manual Only`, or `Off`). |
| `preview_steps` | `INT` | Yes | `3` | Sampling steps for Live Preview (`2–10`). |
| `preview_size` | `INT` | Yes | `384` | Longest side in px for Live Preview (`256–768`). |
| `vlm_mode` | Combo | Yes | `Auto (Fastest Local QwenVL)` | `Auto (Fastest Local QwenVL)`, `Prefer 9B (Higher Accuracy)`, or `Off`. |
| `depth_map` | `IMAGE` | No | — | Optional external depth map (normalized to `[0, 1]`). |
| `scene_prompt` | `STRING` | No | `""` | Force-input original scene prompt preserved in Live Preview and Pass 2. |
| `model` | `MODEL` | No | — | Pass 1/2 model (e.g. Krea 2) for Live Preview. |
| `clip` | `CLIP` | No | — | CLIP encoder (e.g. `krea2`) for Live Preview. |
| `vae` | `VAE` | No | — | VAE for Live Preview decoding and 3DGS init-latent encoding. |
| `negative` | `CONDITIONING` | No | — | Optional negative conditioning for Live Preview. |
| `preview_3d_mode` | Combo | No | `3DGS (SHARP)` | `3DGS (SHARP)` or `2.5D Depth`. |
| `vlm_model` | Combo | No | `Auto` | Dynamic selector: `Auto`, `Built-in: Qwen2.5-VL-3B-Instruct (transformers)`, local `HF:` folders in `models/LLM/`, or local `GGUF:` pairs in `models/LLM/GGUF/`. |

### Outputs

| Slot | Name | Type | Description |
| --- | --- | --- | --- |
| 0 | `image` | `IMAGE` | When `3D Ref` is active (`|yaw| <= 85°`, unpinned): **hole-filled 3DGS render** (wire to `image1` and `VAEEncode.pixels`). Otherwise: original draft image. |
| 1 | `preview_image` | `IMAGE` | When `3D Ref` is active: **original crisp draft** (wire to `image2`). Otherwise: captured/live preview (or original draft). |
| 2 | `depth_map` | `IMAGE` | Resolved depth map (or zeros if disabled). |
| 3 | `camera_prompt` | `STRING` | 3DGS-faithful prompt (`3D Ref`), scene-aware / reverse-angle prompt (`>85°` or `2.5D`), manual edit, or original `scene_prompt` when neutral. |
| 4 | `switch_index` | `INT` | `1` when skipped/neutral/bypassed, `2` when camera moved. |
| 5 | `denoise` | `FLOAT` | Selected `3D Denoise` value (default `0.70`) when `3D Ref` is active within `±85°`, else `1.0`. |

### Interactive Viewport Controls

| Control | Function |
| --- | --- |
| **Yaw** (`-180°..+180°`) | Horizontal orbit around the 3D scene (`±85°` uses `3D Ref`; beyond `±85°` switches to whole-scene reverse-angle prompts). |
| **Pitch** (`-60°..+60°`) | Vertical camera elevation (low angle to overhead bird's-eye). |
| **Zoom** (`-50%..+50%`) | Pull back wider or zoom in closer (also mouse wheel). |
| **Pan X / Pan Y** (`-100%..+100%`) | Frame shift; also **Right-click / Middle-click drag** inside the viewport. |
| **Anchor** / **Shift + Left-Click** | Pick any surface point as the zero-jump 3D orbit pivot. |
| **`3DGS` / `2.5D` toggle** (`preview_mode`) | Switch between Apple SHARP 3D Gaussian Splatting and 2.5D Depth parallax. |
| **`3D Ref: On/Off`** | Toggle sending the hole-filled 3DGS render as `image1` + VAE init-latent (auto-off past `±85°` yaw). |
| **`3D Denoise`** (`0.45–1.00`, default `0.70`) | Lower values (`0.60–0.66`) lock tighter to 3DGS geometry; higher values (`0.78–0.85`) allow freer re-rendering. |
| **Live Preview / `Auto: On/Off`** | Render one fast preview of the current camera angle on release or on demand. |
| **`Pin as Base`** | Pin the current Live Preview as `image2` reference for multi-step chained edits. |
| **`Draft: ...` dropdown** | Override VLM-detected draft orientation or pick `Relative (No VLM)`. |

---

## Example Workflows

- `examples/krea2_camera_adjust_3dgs_workflow.json` — recommended **3DGS SHARP** workflow wiring `image -> image1 & VAEEncode`, `preview_image -> image2`, and `denoise -> KSampler.denoise`.
- `examples/krea2_camera_adjust_3dgs_depth_lora_workflow.json` — **3DGS Rotated Depth Control LoRA** workflow wiring the hole-filled rotated inverse-depth `depth_map` output (slot 2, near=white / far=black, exported whenever 3DGS moves regardless of `3D Ref`) into `Krea2ControlLoRALoader` + `Krea2ControlImageEncode` + `Krea2ControlApply` at `denoise = 1.0` (toggle `3D Ref: Off` so `image` slot 0 sends the crisp Pass 1 draft as `Image 1`).
- `examples/krea2_camera_adjust_workflow.json` — updated workflow with the same 3DGS wiring and notes.

*(Swap the model/CLIP/VAE filenames in the loader nodes to match your local ComfyUI models.)*

---

## Running Unit Tests

All tests run offline with no GPU required:

```bash
SHARP_NO_DOWNLOAD=1 VLM_NO_DOWNLOAD=1 python tests/test_option3.py
SHARP_NO_DOWNLOAD=1 VLM_NO_DOWNLOAD=1 python tests/test_vlm_and_pin.py
SHARP_NO_DOWNLOAD=1 VLM_NO_DOWNLOAD=1 python tests/test_sharp.py
node --check web/js/camera_adjust.js
```

---

## Licenses

- **ComfyUI-CameraAdjust node pack code:** [MIT License](LICENSE) © 2026 Dmitrii Spiridonov.
- **Vendored Apple SHARP code (`sharp_backend/`):** Apple software license — see [`sharp_backend/LICENSE`](sharp_backend/LICENSE).
- **Apple SHARP weights (`sharp_2572gikvuh.pt`, auto-downloaded separately):** subject to the **Apple Machine Learning Research Model License (non-commercial research use only)**.
- **`Qwen/Qwen2.5-VL-3B-Instruct`** (auto-downloaded separately): Apache 2.0 License.
- **`depth-anything/Depth-Anything-V2-Small-hf`** (auto-downloaded separately): Apache 2.0 License.
