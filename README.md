# ComfyUI-CameraAdjust

Universal interactive camera-angle adjustment node for **ComfyUI** — pause execution on any draft image, orbit the camera in real time inside a self-contained **WebGL 3D depth-parallax viewport** (or 2.5D fallback), and press **Play** to continue with the shifted draft preview, depth map, camera prompt, and smart `switch_index`.

Works with **any scene** (characters, objects, interiors, architecture, landscapes) and **any downstream model** (Krea 2, Flux, Qwen-Image-Edit, SDXL, etc.).

---

## Features

- **Pause / Play / Skip workflow:** pauses execution right inside the node with `threading.Event` and full ComfyUI **Stop/Cancel** support.
- **Browser reload recovery:** automatically reconnects via `GET /camera_adjust/state` if you refresh the tab while paused.
- **Live 60 FPS WebGL 3D viewport (zero external JS libraries, 100% offline):**
  - **Auto 3D Depth:** built-in **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`) via `transformers`, cached on CPU between calls so **zero VRAM** stays allocated while paused or during Pass 2.
  - **External Depth:** connect any `IMAGE` depth map from DepthAnything, MiDaS, etc.
  - **2.5D Fallback:** instant perspective-tilted plane with zero model loading.
  - **Mouse Orbit & Scroll Zoom:** drag directly on the viewport to adjust Yaw/Pitch, scroll to Zoom, double-click to Reset.
  - **3D Orbit Gizmo Overlay:** rendered on a separate 2D canvas so the captured `preview_image` is completely clean.
- **Anchor-ready architecture:** focal pivot defaults to center `(0.5, 0.5)` across both the shader and API protocol.
- **Universal camera prompts:** `Universal Edit (Preserve Scene)` or `Camera Only (Short)`, updated live as you drag sliders.
- **Smart `switch_index` routing:** outputs `1` when skipped, bypassed, or unchanged (`< 2°` angle and `< 5%` zoom), and `2` when the camera angle or zoom changed.

## Installation

### Manual
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dimsp1369/ComfyUI-CameraAdjust.git
```
Restart ComfyUI and hard-refresh the browser (`Ctrl+F5`).

> **Note:** No extra `pip` dependencies are required inside standard ComfyUI environments. Auto Depth uses `transformers` (already bundled with ComfyUI) and downloads `depth-anything/Depth-Anything-V2-Small-hf` (~98 MB) once on first use.

## Node: `Interactive Camera Adjust` (Category: `image/camera`)

### Inputs
| Name | Type | Description |
| --- | --- | --- |
| `image` | `IMAGE` | Draft image to inspect and re-angle. |
| `pause_mode` | Combo | `Always Pause` (sets `IS_CHANGED = NaN`) or `Bypass (Pass Through)`. |
| `depth_mode` | Combo | `Auto (Depth Anything V2 Small)`, `External depth_map`, or `Off (2.5D Only)`. |
| `prompt_style` | Combo | `Universal Edit (Preserve Scene)` or `Camera Only (Short)`. |
| `depth_map` *(optional)* | `IMAGE` | External grayscale/RGB depth map (normalized to `[0, 1]`). |

### Outputs
| Name | Type | Description |
| --- | --- | --- |
| `image` | `IMAGE` | Original input image (untouched). |
| `preview_image` | `IMAGE` | Shifted 3D/2.5D draft rendered by WebGL on Play (resized to input `H×W`, or original if skipped/unchanged). |
| `depth_map` | `IMAGE` | Normalized `(1, H, W, 3)` depth map in `[0, 1]` (zeros in 2.5D-only mode). |
| `camera_prompt` | `STRING` | Generated universal camera instruction (`""` if skipped/unchanged). |
| `switch_index` | `INT` | `1` = keep original / skip Pass 2, `2` = angle or zoom changed / run Pass 2. |

---

## Описание (RU)

Универсальная интерактивная нода смены ракурса камеры для **ComfyUI**: ставит генерацию на паузу на черновом кадре, позволяет в реальном времени покрутить камеру в автономном **WebGL 3D-превью с картой глубины** (или в режиме 2.5D), и по кнопке **Play** передаёт дальше сдвинутый черновик, карту глубины, готовый промпт камеры и `switch_index`.

Подходит для **любых сцен** (персонажи, предметы, интерьеры, архитектура, пейзажи) и **любых моделей** (Krea 2, Flux, Qwen-Image-Edit, SDXL и др.).

### Основные возможности
- **Пауза / Play / Skip** с корректной обработкой кнопки Stop и автовосстановлением при перезагрузке вкладки браузера.
- **Живое WebGL-превью (0 внешних JS-библиотек, работает офлайн):**
  - **Авто-depth:** встроенный `Depth Anything V2 Small` (~98 МБ), модель кэшируется на **CPU**, поэтому во время паузы и второго прохода **0 МБ VRAM** занято. При нехватке свободной VRAM автоматически переходит на CPU без сбоев.
  - **Внешний `depth_map`:** можно подключить любую карту глубины.
  - **Режим 2.5D:** мгновенный наклон перспективы без загрузки модели глубины.
  - Управление мышью (перетаскивание — орбита Yaw/Pitch, колесо — Zoom, двойной клик — сброс) + индикатор 3D-орбиты камеры на отдельном слое (не попадает в `preview_image`).
- **Умный `switch_index`:** `1` — оставить оригинал (пропустить второй проход), `2` — угол или зум изменены (запустить второй проход).
- **Универсальный `camera_prompt`:** режимы `Universal Edit (Preserve Scene)` и `Camera Only (Short)` с живым предпросмотром внутри ноды.
- Точка опоры `(anchor_x, anchor_y)` по умолчанию закреплена в центре `(0.5, 0.5)` и уже заложена в шейдер и API для будущего интерактивного анкера.

## License

MIT License — Copyright (c) 2026 Dmitrii Spiridonov.
