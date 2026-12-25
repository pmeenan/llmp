<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Using llmpalooza from ComfyUI

Copy this directory into ComfyUI's `custom_nodes/comfyui_llmp` or symlink it
there. Start the llmpalooza inference server, then restart ComfyUI. The
`llmp` category contains four nodes.

- `LlmpListModelsNode` returns available model IDs, one per line.
- `LlmpChatNode` sends a single user prompt and returns text.
- `LlmpImageGenerateNode` takes a model ID and prompt and returns an IMAGE.
- `LlmpImageEditNode` also takes a single IMAGE as input. Connect the result
  to Preview Image or Save Image.

Set `LLMP_BASE_URL` in the **ComfyUI process** to change the default
`http://127.0.0.1:8114/v1`. Set `LLMP_API_KEY` there if the server requires
Bearer authentication. Use only a trusted endpoint. The key stays out of
workflow files. HTTP operations use a 120-second socket timeout and refuse
redirects. The transport uses the Python standard library. Image conversion
loads Pillow, NumPy and PyTorch from ComfyUI on demand.

The nodes send prompts and PNG inputs to the server. The server loads the
models and performs inference. No weights are required in ComfyUI.
