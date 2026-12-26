# ComfyUI-CameraAdjust

**English** | [Русский](README_RU.md)

Interactive camera-angle adjustment node for **ComfyUI**. The workflow pauses right after Pass 1, builds a low-poly untextured **3D mesh** of the draft with **Hunyuan3D-2 Turbo**, and lets you orbit it in an embedded **WebGL 1.0** viewport. **Play** sends the rotated **Z-buffer depth map** (for a Depth Control LoRA) and a camera prompt to Pass 2. A local **VLM** can write that prompt from the draft and the rotated 3D view.

Works with any scene (characters, vehicles, objects, interiors, landscapes) and any image-edit workflow (Krea 2, Qwen-Image-Edit, Flux, SDXL, etc.).

![Interactive 3D Camera Adjust Node](docs/node_preview_v2.png)

---

## Examples

Multiple camera angles rendered from a **single Pass 1 draft** using the included [Krea 2 Depth Control LoRA workflow](examples/krea2_camera_adjust_depth_lora_workflow.json) and `▶ Render Angle` multi-angle replay (no Pass 1 re-run or 3D mesh rebuild required):

| Pass 1 Draft (Original) | Pass 2 — Angle 1 (Front-Left 3/4) | Pass 2 — Angle 2 (Rear 3/4) |
| :---: | :---: | :---: |
| ![Original Pass 1 Draft](docs/examples/draft_original.jpg) | ![Pass 2 Front-Left 3/4](docs/examples/angle1_result.jpg) | ![Pass 2 Rear 3/4](docs/examples/angle2_result.jpg) |

Each angle is guided by the rotated low-poly 3D mesh, its Z-buffer `depth_map`, and the VLM-generated prompt:

| Angle 1 (`Slight R`) — 3D Mesh & Depth | Angle 2 (`Wrap R`) — 3D Mesh & Depth |
| :---: | :---: |
| ![Angle 1 3D Mesh and Depth](docs/examples/angle1_mesh_depth.png) | ![Angle 2 3D Mesh and Depth](docs/examples/angle2_mesh_depth.png) |

---

## Key Features

- **Pause / Play / Skip mid-workflow:** pauses inside the node with `threading.Event`, supports ComfyUI **Stop/Cancel**, and recovers after a browser reload (`GET /camera_adjust/state`).
- **3D Mesh viewport (Hunyuan3D-2 Turbo):**
  - Uses ComfyUI's native Hunyuan3D-2 shape pipeline (rembg foreground cutout with a 2 px mask dilation, CLIP-Vision, DiT, ShapeVAE octree 192, marching cubes, 8 turbo steps).
  - `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors` (~4.6 GiB) is **downloaded automatically** into `ComfyUI/models/checkpoints/` on first use. The viewport shows `Downloading Hunyuan3D-2 Turbo (NN%)...`, then `3D Mesh in progress · X.Xs`, and `3D Mesh ready · X.Xs` when done.
  - Optional external `mesh` input (`MESH`) uses a mesh from other nodes instead of generating one.
  - Clay preview, hardware Z-buffer depth export, bounding-sphere framing so the whole figure fits at `Zoom = 0`, and raycast **Anchor** picking.
- **Rotated depth map:** when the camera moves, `depth_map` is the crisp Z-buffer depth of the rotated mesh (near = white, far = black), ready for Krea 2 Depth Control LoRA. With a neutral camera, on Skip, or on Bypass it is the draft depth from `depth_mode`.
- **Orbit, Anchor and Pan:** `Yaw ±180°`, `Pitch ±60°`, `Zoom ±50%`, `Pan X / Pan Y`, right/middle-drag pan, scroll zoom. **Anchor** or **Shift + Left-Click** picks a surface point on the mesh as the orbit pivot.
- **VLM prompt from the rotated 3D view:**
  - **`✨ VLM Prompt`** sends the Pass 1 draft plus the rotated clay mesh (and the `scene_prompt`) to the selected local VLM, which writes the Pass 2 prompt for the new angle.
  - Strict visibility filtering: details that are hidden or cropped in the new view are dropped (for example eyes, lips, gaze and facial expression in a rear view, or shoes in a face close-up).
  - With `vlm_mode = Auto (On)`, Play / Render Angle runs this automatically unless you already generated or edited the prompt for the current angle. With `Off`, the template prompt is used, but the button still works.
  - The local VLM can be the built-in `Qwen2.5-VL-3B-Instruct` (transformers), any HuggingFace VLM folder, or a GGUF + mmproj pair found recursively under `models/LLM/`.
- **Multi-angle replay:** after Play the node shows `Ready (Cached)`. Change the angle and click **`▶ Render Angle`** to render more angles of the same draft without re-running Pass 1 or rebuilding the mesh.

---

## Installation

Requires **ComfyUI 0.50 or newer** (native `comfy_extras/nodes_hunyuan3d.py`).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dimsp1369/ComfyUI-Krea2-CameraAdjust.git
cd ComfyUI-Krea2-CameraAdjust
pip install -r requirements.txt
```

Use the Python environment that runs ComfyUI (for the Windows portable build, run `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` from the cloned folder).

Restart ComfyUI and hard-refresh the browser (`Ctrl+Shift+R`). The node appears as **Interactive 3D Camera Adjust** (category `image/camera`).

`requirements.txt` installs `scipy`, `transformers`, `accelerate`, `huggingface_hub`, `scikit-image` (marching cubes), `rembg` and `onnxruntime` (foreground cutout). `numpy`, `Pillow` and `torch` are already provided by ComfyUI.

**Optional: GGUF VLM models.** `llama-cpp-python` is only needed when you select a local `GGUF:` model in the `vlm_model` dropdown:

```bash
pip install llama-cpp-python
```

The built-in `Qwen2.5-VL-3B-Instruct` and local HuggingFace VLM folders work without it.

---

## Models

| Model | Purpose | Approx. size | Location | Notes |
| --- | --- | --- | --- | --- |
| `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors` | Low-poly 3D mesh | ~4.6 GiB | `ComfyUI/models/checkpoints/` | Downloaded automatically on first use. Override the path with `CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT`. |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Built-in VLM (draft analysis + VLM Prompt) | ~7 GB | `ComfyUI/models/LLM/Qwen2.5-VL-3B-Instruct/` | Downloaded on first use unless `VLM_NO_DOWNLOAD=1`. Any local VLM in `models/LLM/` can be selected instead. |
| `depth-anything/Depth-Anything-V2-Small-hf` | Draft depth for unchanged angles (`depth_mode = Auto`) | ~100 MB | HuggingFace cache | Downloaded on first use. |
| `u2net.onnx` (via `rembg`) | Foreground cutout before Hunyuan3D-2 mesh generation | ~176 MB | `~/.u2net/` (rembg default) | Downloaded by `rembg` on first use. |

No model weights are bundled in this repository. See [Licenses](#licenses) for the license of each downloaded model.

---

## Node Reference: `Interactive 3D Camera Adjust` (Category: `image/camera`)

### Inputs

| Name | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `image` | `IMAGE` | Yes | — | Pass 1 draft image. |
| `pause_mode` | Combo | Yes | `Always Pause` | `Always Pause` or `Bypass (Pass Through)`. |
| `depth_mode` | Combo | Yes | `Auto (Depth Anything V2 Small)` | Draft depth used when the camera does not move: `Auto (Depth Anything V2 Small)`, `External depth_map`, or `Off`. |
| `prompt_style` | Combo | Yes | `Universal Edit (Preserve Scene)` | Template prompt style used when the VLM does not write the prompt. |
| `vlm_mode` | Combo | Yes | `Auto (On)` | `Auto (On)` analyzes the draft and auto-writes the prompt from the rotated 3D view; `Off` disables both automatic steps. |
| `depth_map` | `IMAGE` | No | — | Optional external draft depth map. |
| `scene_prompt` | `STRING` | No | `""` | Original scene prompt (force input), used by the template and by the VLM. |
| `vlm_model` | Combo | No | `Auto` | `Auto`, built-in Qwen2.5-VL-3B-Instruct, or a local `HF:` / `GGUF:` model from `models/LLM/`. |
| `mesh` | `MESH` | No | — | Optional external 3D mesh used instead of generating one. |

### Outputs

| Slot | Name | Type | Description |
| --- | --- | --- | --- |
| 0 | `image` | `IMAGE` | Original Pass 1 draft. |
| 1 | `depth_map` | `IMAGE` | Rotated mesh Z-buffer depth when the camera moved; otherwise the draft depth (zeros if depth is off). |
| 2 | `camera_prompt` | `STRING` | VLM prompt, manual edit, template camera prompt, or the original `scene_prompt` when neutral/skipped. |
| 3 | `switch_index` | `INT` | `1` when skipped, neutral or bypassed; `2` when the camera moved. |

### Viewport controls

| Control | Function |
| --- | --- |
| **Yaw** (`-180°..+180°`) | Horizontal orbit around the mesh. |
| **Pitch** (`-60°..+60°`) | Vertical camera elevation. |
| **Zoom** (`-50%..+50%`) | Closer or wider (also mouse wheel). |
| **Pan X / Pan Y** | Frame shift (also right/middle-drag). |
| **Anchor** / **Shift + Left-Click** | Pick a mesh surface point as the orbit pivot. **Reset** returns to the mesh center. |
| **`✨ VLM Prompt`** | Write the prompt from the draft and the current rotated 3D view. |
| **`VLM: ...` badge** | Cycle or override the detected draft orientation. |
| **Play / `▶ Render Angle` / Skip / Reset** | Continue to Pass 2, render another cached angle, keep the original, or reset the camera. |

---

## Example Workflow

`examples/krea2_camera_adjust_depth_lora_workflow.json` is a two-pass **Krea 2** workflow: Pass 1 renders a draft, **Interactive 3D Camera Adjust** pauses and builds the 3D mesh, and Pass 2 regenerates the scene from the new angle, guided by the rotated mesh depth through a Depth Control LoRA.

**Load it:** drag the JSON file onto the ComfyUI canvas (or use **Workflow -> Open**).

**Wiring:**

- Node `image` (slot 0) -> Pass 2 `TextEncodeQwenImageEditPlus` `Image 1` (the crisp Pass 1 draft).
- Node `depth_map` (slot 1) -> `Krea2ControlImageEncode` (rotated mesh Z-buffer depth, near = white, far = black).
- Node `camera_prompt` (slot 2) -> the Pass 2 text encode.
- Pass 2 `KSampler` starts from an empty latent at `denoise = 1.0`.

**Use it:**

1. Queue the workflow. Pass 1 renders the draft, then the node pauses and builds the low-poly 3D mesh.
2. Orbit the clay mesh (drag), set **Pitch / Zoom / Pan**, and optionally click **Anchor** (or **Shift + Left-Click**) to pivot around a point.
3. Click **`✨ VLM Prompt`** to let the local VLM write the Pass 2 prompt for the new angle (or let `vlm_mode = Auto (On)` do it on Play), and edit the text if needed.
4. Click **Play**. After that the node shows `Ready (Cached)`: change the angle and click **`▶ Render Angle`** to render more angles of the same draft.
5. Tune the `Krea2ControlLoRALoader` strength (about `0.8`-`1.0`) to control how strictly Pass 2 follows the rotated depth.

**Requirements of the example:**

- Custom nodes: [`facok/comfyui-krea2-controlnet`](https://github.com/facok/comfyui-krea2-controlnet) (`Krea2ControlLoRALoader`, `Krea2ControlImageEncode`, `Krea2ControlApply`).
- Models provided by you (none are bundled or downloaded by this node pack): Krea 2 Turbo diffusion model, Krea 2 Depth Control LoRA (`depth-control-lora.safetensors`, e.g. [`Patil/Krea-2-depth-controlnet`](https://huggingface.co/Patil/Krea-2-depth-controlnet)), the Qwen3-VL 4B text encoder and the Qwen Image VAE. The workflow also contains a bypassed style-reference LoRA and a TextFusion LoRA, which are optional.
- Downloaded automatically on first run: Hunyuan3D-2 Turbo checkpoint, built-in `Qwen2.5-VL-3B-Instruct`, `Depth-Anything-V2-Small-hf` and the `rembg` U2Net model (see [Models](#models)).

Swap the model, text encoder, VAE and LoRA filenames in the loader nodes to match your local files.

---

## Running Unit Tests

```bash
VLM_NO_DOWNLOAD=1 python tests/test_lowpoly_mesh.py
VLM_NO_DOWNLOAD=1 python tests/test_vlm_3d_prompt.py
VLM_NO_DOWNLOAD=1 python tests/test_vlm_and_pin.py
VLM_NO_DOWNLOAD=1 python tests/test_multiangle_and_vlm_discovery.py
node --check web/js/camera_adjust.js
```

---

## Licenses

This repository contains only the node pack source code and an example workflow JSON. It does **not** redistribute any model weights; the models below are downloaded by the node (or by `rembg`) on first use, or supplied by you. Each model remains under its own license, which applies to you when you download and use it.

### This node pack

- **ComfyUI-CameraAdjust** source code: [MIT License](LICENSE) © 2026 Dmitrii Spiridonov.
- Third-party notices and attribution texts: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Models downloaded automatically

| Model | License | Notes |
| --- | --- | --- |
| [Hunyuan3D-2 Turbo](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged) (`hunyuan3d-dit-v2-mv-turbo_fp16.safetensors`, repackaged from [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv)) | [Tencent Hunyuan 3D 2.0 Community License Agreement](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/blob/main/LICENSE) | **Not licensed in the European Union, the United Kingdom or South Korea.** Use, distribution and display of the model and its outputs outside the licensed territory are not authorized. If, on the release date, the licensee had more than **1 million monthly active users**, a separate license from Tencent is required. Outputs and the model must not be used to improve other AI models (other than Tencent Hunyuan 3D 2.0 or its derivatives). Subject to the Acceptable Use Policy in the license. |
| [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) (built-in VLM) | [Qwen RESEARCH LICENSE AGREEMENT](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) | **Non-commercial only** ("for research or evaluation purposes only"). Commercial use requires a separate license from Alibaba Cloud. Note that the larger Qwen2.5-VL-7B-Instruct and the Qwen3-VL models are Apache 2.0; you can use one of them as a local `HF:` / `GGUF:` model instead. |
| [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | [Apache License 2.0](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | The Base, Large and Giant Depth Anything V2 models are CC-BY-NC-4.0; this node uses only the Small model. |
| [U2Net](https://github.com/xuebinqin/U-2-Net) (`u2net.onnx`, downloaded by `rembg`) | [Apache License 2.0](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) | Default `rembg` model used for the foreground cutout. |

Required notice for Hunyuan 3D 2.0 (from the Comfy-Org repackage):

> Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate.

### Models referenced by the example workflow (provided by you)

| Model | License |
| --- | --- |
| Krea 2 (Turbo / Raw) | [Krea 2 Community License Agreement](https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf): commercial use is allowed only while your company-wide annual revenue is below USD 1,000,000; above that an Enterprise License is required. |
| Krea 2 Depth Control LoRA (`depth-control-lora.safetensors`) | [Krea 2 Community License Agreement](https://huggingface.co/Patil/Krea-2-depth-controlnet) (derivative of Krea 2). |
| Qwen3-VL 4B text encoder (including the Huihui abliterated variant used in the example) | Apache License 2.0. |
| Qwen Image VAE | See the license of the model repository you download it from. |

Any other local VLM you select in `vlm_model` is governed by its own license.

### Python dependencies

| Package | License |
| --- | --- |
| `transformers`, `huggingface_hub`, `accelerate` | Apache 2.0 |
| `torch` | BSD-style (Apache 2.0 / BSD / MIT and others) |
| `numpy` | BSD-3-Clause (and other permissive licenses) |
| `scipy`, `scikit-image` | BSD |
| `Pillow` | MIT-CMU |
| `rembg`, `onnxruntime` | MIT |
| `llama-cpp-python` (optional) | MIT |
| `trimesh` (optional, only for mesh decimation if installed) | MIT |
