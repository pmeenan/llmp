<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 F13-Nemotron-VL: NVIDIA Nemotron 3.5 Super VL 120B-A12B NVFP4

Bring-up of `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (`nemotron_h_omni` /
`NemotronH_Omni_Reasoning_V3`): declarative text-backbone and C-RADIOv4-H vision-tower
mappings over shared components, ModelOpt 0.37 `modelopt_mixed` importer support, native
v1 vision-tower import, and real-weight GB10 GPU verification against an independent
PyTorch reference across five images of varying aspect ratios.

## Pins and Artifacts

| Item | Identity |
| --- | --- |
| Checkpoint | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@da5b2650a835292c678994a1fa3fb653250fb508` (88 shards, 169,505 tensors, ~73 GB on NAS) |
| Vision artifact (`--component vision`) | `2ef2a940eb802262a0bb098b3eda63c2494451fb4916b8a56f38914b24bab899` (`radio_vision` v1; bit-identical on x86-64 workstation and `spark-b` AArch64) |
| Vision artifact digests | `spec.json` `2eb2b0d9…`, `index.json` `2ff4f4e4…`, `data/00000.safetensors` `a7c8f946…` (1,680,973,824 bytes, 392 tensors) |
| Reference image | `llmp-hf-reference:20261103` (`--network none --read-only --gpus all`), `tools/reference/f13_radio_vision_ref.py` |
| Input images | `docs/experiments/m35-p3a-vision/inputs/` (`shapes.png`, `photo.jpg`, `tall.png`, `wide.png`, `small.png`) |
| `spark-b` jobs | `f13vl-ref` (PyTorch reference), `f13vl-import2` (CPU tests + vision import), `f13vl-bld3` + `f13vl-gpu-test2` (GB10 GPU comparison) |

## Architecture & Shared Component Changes

No model-family runner or per-model code was added (D-107). All extensions live in
shared components, declarative mappings, and the native importer:

- **Shared spatial components (`src/components/vision_blocks.cc`, `src/components/conditioning_blocks.cc`):**
  - `embedding.position`: `crop_square` bool parameter for RADIO Cropped Position Embedding
    (CPE: bilinear `half_pixel` resize to `max(w, h) × max(w, h)` then top-left crop
    `[:w, :h]`) plus rank-3 table squeeze (`[c, positions, 1] → [c, positions]`).
  - `token.spatial`: `mode = "prepend"` and optional `count` parameter (`[1, 1024]`) for
    multi-token CLS + register prefixes (`[c, count]`).
  - `activation.elementwise`: `"relu2"` (`max(0, x)^2`).
  - `slice.spatial`: `rows = 0` dynamic tail slicing (`in_rows - start`).
  - `reshape.spatial`: `width = 0, height = 0` with an `auxiliary` shape-template operand
    to restore dynamic 2-D patch grids after prefix-token sequence flattening.
- **Declarative `radio_vision` mapping (`src/spec/mappings/vision_radio.{h,cc}`):**
  C-RADIOv4-H (32 ViT blocks, `hidden_size = 1280`, 16 heads, `patch_size = 16`,
  `max_img_size = 2048`, 3 CLS + 7 register tokens, exact `gelu_erf`, no RoPE) +
  conditional `vision_projector.vision_final_layernorm` + `ps_version: "v2"` 2×2 pixel
  shuffle (`merge.spatial` `order = "row"`) + `mlp1` (`RMSNorm(5120, eps=1e-5)` →
  `Linear(5120, 20480)` → `relu2` → `Linear(20480, 4096)`). Dynamic resolution
  (`align = 32`, `min_pixels = 262,144`, `max_pixels = 3,407,872`, `span_layers = "none"`,
  `<img>` / `</img>` tags).
- **Text backbone & importer (`src/spec/mappings/nemotron_h.cc`, `src/spec/mapping.cc`, `src/import/normalize.cc`, `src/import/readers/hf_quant.cc`):**
  - Registered `"llm_config"` as a sub-config namespace and `"nemotron_h_omni"` in
    `kNemotronHMapping` (`.source_key_prefix = "llm_config."`, ignoring vision/sound/MTP
    prefixes and `lm_head.input_scale`).
  - Derived `layer_count` from `layer_type_key` (`layers_block_type`, 88 layers) when
    `num_hidden_layers` is omitted.
  - Accepted ModelOpt 0.37 `quant_method: "modelopt_mixed"` and allowed
    `hf_quant_config.json` `MIXED_PRECISION` `layers` to be a conflict-free superset of
    `config.json`'s `layers` (ModelOpt 0.37 lists 3 extra `language_model.mtp.layers.1.*`
    entries in `hf_quant_config.json`).

## Real-Weight Vision Tower Verification (GB10)

PyTorch BF16 reference (`f13vl-ref` on `spark-b`, TF32 disabled) runs both eager
attention and SDPA on the real BF16 weights from `model-00001-of-00088.safetensors`.
Pre-registered bounds follow P3a's 2× reference self-variance rule: worst PyTorch
SDPA-vs-eager spread is `rel_rms = 0.037986` (`min_cos = 0.995119`), giving
`rel_rms < 0.076`, `min_cos > 0.990`, `mean_cos > 0.999`.

Native `vision_radio_gpu_test` (`f13vl-gpu-test2` on `spark-b` GB10, 2,946 ms total for
all 5 images) against the independent PyTorch reference:

| Image | Input → Output | PyTorch SDPA vs Eager (`rel_rms` / `min_cos` / `mean_cos` / `max_abs`) | llmp vs Eager (`rel_rms` / `min_cos` / `mean_cos` / `max_abs`) | llmp vs SDPA (`rel_rms` / `min_cos` / `mean_cos` / `max_abs`) | Verdict |
| --- | --- | --- | --- | --- | --- |
| `shapes.png` | 512×512 → 256×4096 | `0.013316` / `0.998923` / `0.999933` / `0.125000` | `0.015307` / `0.999491` / `0.999930` / `0.176288` | `0.016921` / `0.998580` / `0.999928` / `0.257302` | **PASS** |
| `photo.jpg` | 640×480 → 300×4096 | `0.037814` / `0.997780` / `0.999873` / `0.812500` | `0.036704` / `0.996944` / `0.999846` / `0.617477` | `0.036949` / `0.996397` / `0.999850` / `0.798395` | **PASS** |
| `tall.png` | 384×768 → 288×4096 | `0.023843` / `0.995119` / `0.999863` / `0.296875` | `0.028163` / `0.994692` / `0.999858` / `0.492674` | `0.024976` / `0.994262` / `0.999895` / `0.541736` | **PASS** |
| `wide.png` | 768×448 → 336×4096 | `0.037986` / `0.996544` / `0.999847` / `0.937500` | `0.038030` / `0.995421` / `0.999853` / `0.882551` | `0.032467` / `0.997861` / `0.999879` / `0.588010` | **PASS** |
| `small.png` | 512×512 → 256×4096 | `0.026914` / `0.998589` / `0.999899` / `0.437500` | `0.031781` / `0.996279` / `0.999857` / `0.468018` | `0.023759` / `0.995091` / `0.999880` / `0.235872` | **PASS** |

On 3 of 5 images (`photo.jpg`, `wide.png`, `small.png`), llmp vs PyTorch SDPA has lower
`rel_rms` than PyTorch's own SDPA-vs-eager self-variance.

## Checks Run

- **Workstation (`cpu` + `native` RTX 3080 Ti under `hostlock shared`):**
  - `vision_blocks_test` (27/27), `spec_test` (58/58), `components_test`
    (`EveryCatalogComponentHasAReferenceAndIsTested`), `vision_mapping_test` (`*Nemotron*`),
    `import_models_test` (`*Nemotron*`, both `Nemotron-3-Super` and `Nemotron-3.5-Super-VL`
    text 88-layer + vision 392-tensor normalization), `import_test`, `import_adversarial_test`,
    `vision_contract_test`, `image_preprocess_test` (20/20), `components_spatial_test` (6/6),
    `components_catalog_gpu_test` (5/5 on RTX 3080 Ti).
  - `tools/llmp_boundaries.py` (942 files, 0 problems), `tools/llmp_headers.py` (0 problems).
  - Local `llmp import --component vision` published `2ef2a940…` (verified deterministic).
- **`spark-b` (`spark-native`, GB10):**
  - `f13vl-import2`: `vision_blocks_test`, `spec_test` (58/58), `vision_mapping_test`
    (`*Nemotron*`), `import_models_test` (`*Nemotron*`), `llmp import --component vision`
    → `2ef2a940…`.
  - `f13vl-gpu-test2`: `vision_radio_gpu_test` (5/5 images PASS).

## Open / Remaining

- Full ~73 GB text backbone v1 artifact import on `spark-b` was deferred (`spark-b` had
  73 GB free after the 1.6 GB vision artifact); text backbone normalization (88 layers,
  ModelOpt `modelopt_mixed` FP8 + NVFP4) is verified on the real NAS checkpoint via
  `ImportModelsTest.NemotronSuperVl120BNvfp4TextAndVisionNormalizeCleanly`.
- End-to-end multimodal VLM composition (`nemotron_h` text + `radio_vision` encoder in
  `llmp-runtime`), multimodal chat Q-gate against vLLM/PyTorch, and speed gate remain open
  (sharing `F11-Nemotron`'s Mamba2/MoE speed work).
