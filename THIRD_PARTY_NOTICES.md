# Third-Party Notices

ComfyUI-CameraAdjust itself is licensed under the MIT License (see [LICENSE](LICENSE)).
It does not bundle any model weights. The models listed below are downloaded on first use
(by the node or by `rembg`) or supplied by the user, and each remains under its own license.

## Hunyuan3D-2 Turbo

- File: `hunyuan3d-dit-v2-mv-turbo_fp16.safetensors`
- Source: https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged (repackaged from https://huggingface.co/tencent/Hunyuan3D-2mv)
- License: Tencent Hunyuan 3D 2.0 Community License Agreement
  (https://huggingface.co/Comfy-Org/hunyuan3D_2.0_repackaged/blob/main/LICENSE)

Notice accompanying the Comfy-Org repackage:

    Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of "Tencent Hunyuan" are owned by Tencent or its affiliate.

Key restrictions: the license does not apply in the European Union, the United Kingdom and
South Korea; licensees with more than 1 million monthly active users (on the release date)
must request a separate license from Tencent; the model and its outputs may not be used to
improve other AI models (other than Tencent Hunyuan 3D 2.0 or its derivatives).

## Qwen2.5-VL-3B-Instruct (built-in VLM)

- Source: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- License: Qwen RESEARCH LICENSE AGREEMENT (non-commercial; research or evaluation purposes only)
  (https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)

Notice required by that license when the Materials are redistributed:

    Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.

## Depth Anything V2 Small

- Source: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf
- License: Apache License 2.0

## U2Net (via rembg)

- File: `u2net.onnx`, downloaded by `rembg` from https://github.com/danielgatis/rembg/releases
- License: Apache License 2.0 (https://github.com/xuebinqin/U-2-Net/blob/master/LICENSE)
- `rembg` itself: MIT License

## Example workflow models (not downloaded by this node pack)

- Krea 2 Turbo / Raw and the Krea 2 Depth Control LoRA: Krea 2 Community License Agreement
  (https://krea.ai/krea-2-licensing)
- Qwen3-VL 4B text encoder: Apache License 2.0
