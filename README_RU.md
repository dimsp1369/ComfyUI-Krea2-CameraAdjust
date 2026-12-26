# ComfyUI-CameraAdjust

[English](README.md) | **Русский**

Интерактивная нода для изменения ракурса камеры в **ComfyUI**. Workflow ставится на паузу сразу после Pass 1, строит низкополигональный нетекстурированный **3D-меш** черновика через **Hunyuan3D-2 Turbo** и позволяет вращать его во встроенном окне **WebGL 1.0**. Кнопка **Play** передаёт в Pass 2 повёрнутую **Z-buffer карту глубины** (для Depth Control LoRA) и промпт нового ракурса. Локальная **VLM** может автоматически написать этот промпт по исходному черновику и повёрнутой 3D-модели.

Работает с любыми сценами (персонажи, транспорт, предметы, интерьеры, пейзажи) и любыми image-edit workflow (Krea 2, Qwen-Image-Edit, Flux, SDXL и др.).

![Нода Interactive 3D Camera Adjust](docs/node_preview_v2.png)

---

## Примеры работы

Несколько ракурсов, отрендеренных из **одного Pass 1 черновика** с помощью приложенного [workflow для Krea 2 Depth Control LoRA](examples/krea2_camera_adjust_depth_lora_workflow.json) и повторного рендера `▶ Render Angle` (без перезапуска Pass 1 и без повторного построения 3D-меша):

| Черновик Pass 1 (оригинал) | Pass 2 — Ракурс 1 (3/4 спереди-слева) | Pass 2 — Ракурс 2 (3/4 сзади) |
| :---: | :---: | :---: |
| ![Оригинальный черновик Pass 1](docs/examples/draft_original.jpg) | ![Pass 2 — 3/4 спереди-слева](docs/examples/angle1_result.jpg) | ![Pass 2 — 3/4 сзади](docs/examples/angle2_result.jpg) |

Каждый ракурс задаётся повёрнутым 3D-мешем, его Z-buffer картой глубины `depth_map` и промптом от VLM:

| Ракурс 1 (`Slight R`) — 3D-меш и карта глубины | Ракурс 2 (`Wrap R`) — 3D-меш и карта глубины |
| :---: | :---: |
| ![Ракурс 1 — 3D-меш и глубина](docs/examples/angle1_mesh_depth.png) | ![Ракурс 2 — 3D-меш и глубина](docs/examples/angle2_mesh_depth.png) |

---

## Основные возможности

- **Пауза / Play / Skip посреди workflow:** нода приостанавливает выполнение через `threading.Event`, корректно поддерживает **Stop/Cancel** в ComfyUI и восстанавливает состояние после перезагрузки браузера (`GET /camera_adjust/state`).
- **3D-вьюпорт (Hunyuan3D-2 Turbo):**
  - Использует встроенный пайплайн Hunyuan3D-2 из ComfyUI (вырезание объекта через `rembg` с расширением маски на 2 px, CLIP-Vision, DiT, ShapeVAE octree 192, marching cubes, 8 шагов turbo).
  - Чекпоинт `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors` (~4.6 GiB) **скачивается автоматически** в `ComfyUI/models/checkpoints/` при первом запуске. Во вьюпорте отображается прогресс: `Downloading Hunyuan3D-2 Turbo (NN%)...`, затем `3D Mesh in progress · X.Xs`, и `3D Mesh ready · X.Xs`.
  - Опциональный вход `mesh` (`MESH`) позволяет передать внешний меш из других нод вместо генерации.
  - Глиняный предпросмотр, аппаратный экспорт Z-buffer глубины, автоматическое кадрирование по ограничивающей сфере (объект целиком помещается при `Zoom = 0`) и выбор точки вращения **Anchor** по клику на поверхность.
- **Повёрнутая карта глубины (`depth_map`):** при сдвиге камеры на выход подаётся чёткая Z-buffer глубина повёрнутого меша (ближе = белый, дальше = чёрный), готовая для Krea 2 Depth Control LoRA. При нулевом сдвиге, нажатии Skip или в режиме Bypass отдаётся карта глубины черновика из `depth_mode`.
- **Управление камерой:** `Yaw ±180°`, `Pitch ±60°`, `Zoom ±50%`, `Pan X / Pan Y`, панорамирование правой/средней кнопкой мыши, зум колёсиком. Кнопка **Anchor** или **Shift + ЛКМ** задаёт точку на поверхности меша как центр вращения.
- **Генерация промпта через VLM по 3D-ракурсу:**
  - Кнопка **`✨ VLM Prompt`** отправляет Pass 1 черновик вместе с повёрнутым глиняным мешем (и `scene_prompt`) в выбранную локальную VLM, которая пишет промпт для Pass 2 под новый ракурс.
  - Жёсткий фильтр видимости: детали, скрытые или обрезанные в новом ракурсе, автоматически убираются из промпта (например, глаза, губы, взгляд и мимика на виде со спины, либо обувь на крупном плане лица).
  - При `vlm_mode = Auto (On)` кнопка Play / `▶ Render Angle` запускает генерацию промпта автоматически, если вы ещё не сгенерировали и не отредактировали текст вручную. В режиме `Off` используется шаблонный промпт, но кнопка **`✨ VLM Prompt`** продолжает работать по нажатию.
  - В качестве VLM поддерживается встроенная `Qwen2.5-VL-3B-Instruct` (transformers), любая локальная папка HuggingFace VLM или пара `GGUF + mmproj`, найденная рекурсивно в `models/LLM/`.
- **Многоракурсный рендер из кэша:** после нажатия Play нода переходит в статус `Ready (Cached)`. Можно повернуть камеру на новый угол и нажать **`▶ Render Angle`**, чтобы отрендерить дополнительные ракурсы того же черновика без перезапуска Pass 1 и пересборки 3D-меша.

---

## Установка

Требуется **ComfyUI 0.50 или новее** (встроенный модуль `comfy_extras/nodes_hunyuan3d.py`).

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/dimsp1369/ComfyUI-Krea2-CameraAdjust.git
cd ComfyUI-Krea2-CameraAdjust
pip install -r requirements.txt
```

Запускайте `pip` в том же Python-окружении, из которого работает ComfyUI (для портативной сборки Windows выполните `..\..\..\python_embeded\python.exe -m pip install -r requirements.txt` из папки репозитория).

Перезапустите ComfyUI и обновите страницу браузера с очисткой кэша (`Ctrl+Shift+R`). Нода появится под названием **Interactive 3D Camera Adjust** (категория `image/camera`).

`requirements.txt` устанавливает `scipy`, `transformers`, `accelerate`, `huggingface_hub`, `scikit-image` (marching cubes), `rembg` и `onnxruntime` (удаление фона). `numpy`, `Pillow` и `torch` уже входят в состав ComfyUI.

**Опционально: GGUF VLM-модели.** Библиотека `llama-cpp-python` нужна только если вы выбираете локальную модель `GGUF:` в списке `vlm_model`:

```bash
pip install llama-cpp-python
```

Встроенная `Qwen2.5-VL-3B-Instruct` и локальные HuggingFace VLM-папки работают без неё.

---

## Модели

| Модель | Назначение | Примерный размер | Путь сохранения | Примечание |
| --- | --- | --- | --- | --- |
| `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors` | Низкополигональный 3D-меш | ~4.6 GiB | `ComfyUI/models/checkpoints/` | Скачивается автоматически при первом запуске. Путь можно переопределить через `CAMERA_ADJUST_HUNYUAN3D_CHECKPOINT`. |
| `Qwen/Qwen2.5-VL-3B-Instruct` | Встроенная VLM (анализ сцены + VLM Prompt) | ~7 GB | `ComfyUI/models/LLM/Qwen2.5-VL-3B-Instruct/` | Скачивается при первом запуске, если не задано `VLM_NO_DOWNLOAD=1`. Вместо неё можно выбрать любую локальную VLM из `models/LLM/`. |
| `depth-anything/Depth-Anything-V2-Small-hf` | Карта глубины черновика при нулевом сдвиге (`depth_mode = Auto`) | ~100 MB | Кэш HuggingFace | Скачивается автоматически при первом запуске. |
| `u2net.onnx` (через `rembg`) | Вырезание объекта перед генерацией меша Hunyuan3D-2 | ~176 MB | `~/.u2net/` (по умолчанию в `rembg`) | Скачивается через `rembg` при первом запуске. |

В самом репозитории веса моделей не хранятся. Условия использования каждой модели см. в разделе [Лицензии](#лицензии).

---

## Справочник ноды: `Interactive 3D Camera Adjust` (категория `image/camera`)

### Входы

| Имя | Тип | Обязательный | По умолчанию | Описание |
| --- | --- | --- | --- | --- |
| `image` | `IMAGE` | Да | — | Изображение-черновик из Pass 1. |
| `pause_mode` | Combo | Да | `Always Pause` | `Always Pause` (пауза для настройки камеры) или `Bypass (Pass Through)`. |
| `depth_mode` | Combo | Да | `Auto (Depth Anything V2 Small)` | Карта глубины черновика, когда камера не двигалась: `Auto (Depth Anything V2 Small)`, `External depth_map` или `Off`. |
| `prompt_style` | Combo | Да | `Universal Edit (Preserve Scene)` | Стиль шаблонного промпта, когда VLM отключена или не используется. |
| `vlm_mode` | Combo | Да | `Auto (On)` | `Auto (On)` анализирует черновик и автоматически пишет промпт по 3D-виду; `Off` отключает оба авто-шага. |
| `depth_map` | `IMAGE` | Нет | — | Опциональная внешняя карта глубины черновика. |
| `scene_prompt` | `STRING` | Нет | `""` | Исходный промпт сцены (только подключение входом), используется шаблоном и VLM. |
| `vlm_model` | Combo | Нет | `Auto` | `Auto`, встроенная Qwen2.5-VL-3B-Instruct или локальная `HF:` / `GGUF:` модель из `models/LLM/`. |
| `mesh` | `MESH` | Нет | — | Опциональный внешний 3D-меш вместо генерации. |

### Выходы

| Слот | Имя | Тип | Описание |
| --- | --- | --- | --- |
| 0 | `image` | `IMAGE` | Исходный черновик Pass 1. |
| 1 | `depth_map` | `IMAGE` | Z-buffer карта глубины повёрнутого меша при сдвиге камеры; иначе глубина черновика (нули при `depth_mode = Off`). |
| 2 | `camera_prompt` | `STRING` | Промпт от VLM, ручная правка, шаблонный промпт камеры или исходный `scene_prompt` при нулевом сдвиге / Skip. |
| 3 | `switch_index` | `INT` | `1` при Skip, нулевом сдвиге или Bypass; `2` при изменённом ракурсе. |

### Элементы управления во вьюпорте

| Элемент | Действие |
| --- | --- |
| **Yaw** (`-180°..+180°`) | Горизонтальный облет камеры вокруг меша. |
| **Pitch** (`-60°..+60°`) | Вертикальный наклон камеры. |
| **Zoom** (`-50%..+50%`) | Приближение / отдаление (также колёсико мыши). |
| **Pan X / Pan Y** | Сдвиг кадра (также перетаскивание правой/средней кнопкой мыши). |
| **Anchor** / **Shift + ЛКМ** | Выбор точки на поверхности меша как центра вращения. **Reset** возвращает центр меша. |
| **`✨ VLM Prompt`** | Сгенерировать промпт по черновику и текущему 3D-ракурсу. |
| **Бейдж `VLM: ...`** | Переключить или переопределить определённую ориентацию черновика. |
| **Play / `▶ Render Angle` / Skip / Reset** | Продолжить в Pass 2, отрендерить новый ракурс из кэша, оставить оригинал или сбросить камеру. |

---

## Пример Workflow

Файл `examples/krea2_camera_adjust_depth_lora_workflow.json` — это двухпроходной workflow для **Krea 2**: Pass 1 рендерит черновик, **Interactive 3D Camera Adjust** ставит граф на паузу и строит 3D-меш, а Pass 2 перерисовывает сцену с нового ракурса по повёрнутой карте глубины через Depth Control LoRA.

**Загрузка:** перетащите JSON-файл на холст ComfyUI (или откройте через **Workflow -> Open**).

**Подключение:**

- Выход `image` (слот 0) -> `TextEncodeQwenImageEditPlus` `Image 1` в Pass 2 (чёткий черновик Pass 1).
- Выход `depth_map` (слот 1) -> `Krea2ControlImageEncode` (Z-buffer глубина повёрнутого меша: ближе = белый, дальше = чёрный).
- Выход `camera_prompt` (слот 2) -> текстовый энкодер Pass 2.
- `KSampler` в Pass 2 стартует из пустого латента с `denoise = 1.0`.

**Порядок работы:**

1. Запустите очередь (**Queue**). Pass 1 создаст черновик, затем нода встанет на паузу и соберёт 3D-меш.
2. Поверните глиняную модель мышкой, настройте **Pitch / Zoom / Pan** и при желании задайте **Anchor** (**Shift + ЛКМ**).
3. Нажмите **`✨ VLM Prompt`**, чтобы локальная VLM написала промпт под новый ракурс (или оставьте `vlm_mode = Auto (On)` — сработает при нажатии Play), и при желании подправьте текст.
4. Нажмите **Play**. После рендера нода перейдёт в `Ready (Cached)`: меняйте ракурс и нажимайте **`▶ Render Angle`** для генерации новых ракурсов того же черновика.
5. Подстройте силу `Krea2ControlLoRALoader` (обычно `0.8`–`1.0`), чтобы управлять тем, насколько строго Pass 2 следует за картой глубины.

**Требования примера:**

- Кастомные ноды: [`facok/comfyui-krea2-controlnet`](https://github.com/facok/comfyui-krea2-controlnet) (`Krea2ControlLoRALoader`, `Krea2ControlImageEncode`, `Krea2ControlApply`).
- Модели, которые вы загружаете самостоятельно (не входят в репозиторий и не скачиваются автоматически): диффузионная модель Krea 2 Turbo, Krea 2 Depth Control LoRA (`depth-control-lora.safetensors`, например [`Patil/Krea-2-depth-controlnet`](https://huggingface.co/Patil/Krea-2-depth-controlnet)), текстовый энкодер Qwen3-VL 4B и Qwen Image VAE. В схеме также есть отключённые (bypassed) style-reference LoRA и TextFusion LoRA — они опциональны.
- Скачиваются автоматически при первом запуске: чекпоинт Hunyuan3D-2 Turbo, встроенная `Qwen2.5-VL-3B-Instruct`, `Depth-Anything-V2-Small-hf` и модель `U2Net` для `rembg` (см. [Модели](#модели)).

Замените имена файлов модели, текстового энкодера, VAE и LoRA в нодах загрузчиков на свои локальные файлы.

---

## Запуск юнит-тестов

```bash
VLM_NO_DOWNLOAD=1 python tests/test_lowpoly_mesh.py
VLM_NO_DOWNLOAD=1 python tests/test_vlm_3d_prompt.py
VLM_NO_DOWNLOAD=1 python tests/test_vlm_and_pin.py
VLM_NO_DOWNLOAD=1 python tests/test_multiangle_and_vlm_discovery.py
node --check web/js/camera_adjust.js
```

---

## Лицензии

Этот репозиторий содержит только исходный код ноды и JSON-файл примера workflow. Он **не распространяет** веса сторонних моделей: модели ниже скачиваются при первом запуске самой нодой (или через `rembg`) либо предоставляются пользователем. На каждую модель распространяется её собственная лицензия.

### Этот репозиторий

- Исходный код **ComfyUI-CameraAdjust**: [MIT License](LICENSE) © 2026 Dmitrii Spiridonov.
- Уведомления и атрибуции сторонних компонентов: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Модели с автозагрузкой

| Модель | Лицензия | Важные ограничения и примечания |
| --- | --- | --- |
| [Hunyuan3D-2 Turbo](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged) (`hunyuan3d-dit-v2-mv-turbo_fp16.safetensors`, репак [tencent/Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv)) | [Tencent Hunyuan 3D 2.0 Community License Agreement](https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/blob/main/LICENSE) | **Лицензия не действует в ЕС, Великобритании и Южной Корее.** Использование, распространение и демонстрация модели и её выходов вне лицензируемой территории не разрешены. Если на дату релиза аудитория лицензиата превышает **1 млн активных пользователей в месяц (MAU)**, требуется отдельная лицензия Tencent. Запрещено использовать модель и её выходы для обучения/улучшения других ИИ-моделей (кроме Tencent Hunyuan 3D 2.0 и производных). Действует политика допустимого использования (Acceptable Use Policy). |
| [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) (встроенная VLM) | [Qwen RESEARCH LICENSE AGREEMENT](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) | **Только некоммерческое использование** («for research or evaluation purposes only»). Для коммерческого использования нужна отдельная лицензия Alibaba Cloud. Более крупные `Qwen2.5-VL-7B-Instruct`, а также модели семейства `Qwen3-VL` распространяются под **Apache 2.0** — их можно подключить как локальную `HF:` или `GGUF:` модель. |
| [depth-anything/Depth-Anything-V2-Small-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | [Apache License 2.0](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Варианты Base, Large и Giant распространяются под CC-BY-NC-4.0; эта нода использует только вариант Small. |
| [U2Net](https://github.com/xuebinqin/U-2-Net) (`u2net.onnx`, скачивается через `rembg`) | [Apache License 2.0](https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE) | Модель `rembg` по умолчанию для вырезания объекта с фона. |

Обязательное уведомление для Hunyuan 3D 2.0 (из репака Comfy-Org):

> Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate.

### Модели из примера workflow (предоставляются пользователем)

| Модель | Лицензия |
| --- | --- |
| Krea 2 (Turbo / Raw) | [Krea 2 Community License Agreement](https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf): коммерческое использование разрешено при совокупной годовой выручке компании менее 1 000 000 USD; выше требуется Enterprise-лицензия. |
| Krea 2 Depth Control LoRA (`depth-control-lora.safetensors`) | [Krea 2 Community License Agreement](https://huggingface.co/Patil/Krea-2-depth-controlnet) (производная от Krea 2). |
| Текстовый энкодер Qwen3-VL 4B (включая вариант Huihui abliterated в примере) | Apache License 2.0. |
| Qwen Image VAE | Согласно лицензии репозитория, из которого скачан файл. |

Любая другая локальная VLM, выбранная в `vlm_model`, регулируется собственной лицензией.

### Python-зависимости

| Пакет | Лицензия |
| --- | --- |
| `transformers`, `huggingface_hub`, `accelerate` | Apache 2.0 |
| `torch` | BSD-style (Apache 2.0 / BSD / MIT и др.) |
| `numpy` | BSD-3-Clause (и другие пермиссивные лицензии) |
| `scipy`, `scikit-image` | BSD |
| `Pillow` | MIT-CMU |
| `rembg`, `onnxruntime` | MIT |
| `llama-cpp-python` (опционально) | MIT |
| `trimesh` (опционально, только для упрощения меша при наличии) | MIT |
