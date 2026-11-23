<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 P3b-2-VISION: Pixtral (Mistral Small 4) & Llama 4 Scout Vision Towers

Real-weight verification of the Pixtral (`Mistral-Small-4-119B-2603-GGUF/mmproj-BF16.gguf`) and Llama 4 Scout (`Llama-4-Scout-17B-16E-Instruct-GGUF/mmproj-BF16.gguf`) vision towers over the shared `clip` mapping, vision component catalog (`src/components/vision_blocks.cc`, `src/components/spatial.cc`), and multimodal serving pipeline (`src/chat/`, `src/runtime/`), gated against `llama.cpp` (`llmp-llamacpp-reference:20261103`, `d8123504`) on GB10 (`spark` / `spark-b`).

## 1. Provenance & Artifact IDs

### Vision Checkpoints & Imported Artifacts

| Tower | Source Checkpoint (NAS) | File Size / SHA-256 | Imported v1 Artifact ID | Tensors | Spec Digest | Inventory Digest |
| --- | --- | --- | --- | --- | --- | --- |
| **Pixtral** (`mistral-small-4-119b-vision-bf16`) | `/mnt/llm/checkpoints/hf/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff/mmproj-BF16.gguf` | `866671328` B / `2f1f27544c4b4074b28edb8413af92a9111d7166bbc0944fd27db56adc054d0b` | `e5d41b092d215ea7a44720fbf11efd47681036c64b58824cdb32ca6745449e0b` | 223 | `f5be0997019dfdbbbc75b6d2216dc64e851f8ead718151bde11c37ac39ef4a16` | `bdcd9056d0b07f31cc420d832e4fd1d6d2c061462046abb100415517badc760a` |
| **Llama 4 Scout** (`llama-4-scout-17b-16e-vision-bf16`) | `/mnt/llm/checkpoints/hf/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/mmproj-BF16.gguf` | `1746780928` B / `6590e9ef3baa7e476d57faaad44481bbc487165a5f314fedf9e449f086c162b1` | `b1dc95a4086aa3e7608e8ca154fba3ffddeb2fd44274ec642f5c2e1485d6374d` | 554 | `deaafa2dedd073f0593e1cea2d5f6f3e33f4cdfb4625231cc9485967da1f6119` | `834caf8b3cf1967a665ac61594cb29ebcbfffde0ac69363f2dcd2524098607ac` |

### Composed Text Backbones (Published v1 Store)

| Backbone | v1 Artifact ID | Host |
| --- | --- | --- |
| `mistral4-ud-q4_k_xl` (`Mistral-Small-4-119B-2603-UD-Q4_K_XL`) | `95ca772efc47c6d89cc47cbf97ea010f9d9b9e576c602dcc333edd949efe1918` | `spark-b` |
| `llama4-scout-ud-q4_k_xl` (`Llama-4-Scout-17B-16E-Instruct-UD-Q4_K_XL`) | `9f2cbb6187d90c51e8ccedf5e37791b54dfd5dc89178d8b536802240968edf8e` | `spark-b` |

### Reference Container

- Image: `llmp-llamacpp-reference:20261103` (`sha256:026eefe0816768251e779f52c76dd6bb9d7822e7a17e834a79958cab8ef0044b`)
- Helper: [`tools/reference/p3b2_mtmd_ref.cc`](../../../tools/reference/p3b2_mtmd_ref.cc) (built against container `libmtmd` / `libllama`, `vocab_only = true`, explicit `--n-embd 4096` / `5120`).

## 2. Shared Architecture Extensions (D-107)

All new functionality lives in shared components, mappings, and serving layers:

- `conv.spatial` (`src/components/spatial.cc`): optional `flat_kernel` bool for 2D `[k*k*in_channels, out_channels]` patch-unfold kernels (`Llama4UnfoldConvolution`).
- `image.input` (`src/components/vision_blocks.cc`): optional `max_tiles_per_side` int for fixed-tile `llava_uhd` slicing.
- `merge.spatial` (`src/components/vision_blocks.cc`): `order = "unfold"` (Pixtral patch merger) and `order = "row_transposed"` (Llama 4 pixel shuffle).
- `rope.spatial` (`src/components/vision_blocks.cc`): `layout = "axes_normal"` / `"axes_normal_yx"` (`ir::RopeMode::kNormal`), `interleave_freq` (Pixtral odd-frequency second half), and `cls_grid` (Llama 4 1-indexed `(x+1, y+1)` patches + `(0, 0)` trailing CLS).
- `token.spatial` (`src/components/vision_blocks.cc`, registered in `src/components/catalog.cc` and `tests/unit/component_catalog_cases.h`): `mode = "append"` (trailing learned CLS token) and `mode = "row_break"` (`[IMG_BREAK]` row separator).
- `clip` mapping (`src/spec/mappings/vision_siglip.cc`): declarative `pixtral` and `llama4` projector recipes.
- Host preprocessing & serving (`src/chat/image_preprocess.*`, `src/chat/template.cc`, `src/runtime/engine_vision.*`, `src/runtime/service_request.cc`, `src/runtime/component_domain.*`, `src/runtime/component_build.*`, `src/runtime/serving.cc`, `src/runtime/approvals.cc`):
  - `PlanTiles()` / `TileImage()` (`llava_uhd` slices in raster order with `PAD_CEIL`, overview tile last with `PAD_NONE`).
  - Optional empty `media_begin` (Pixtral emits `[IMG_END]` only).
  - `VisionLayout::bidirectional_spans` propagated to `ComponentSetupShapes` so causal-only vision encoders (`span_layers = "none"`) do not request bidirectional spans on chunked-window LLMs (Llama 4 Scout).

## 3. Commands & Spark Jobs

| Job Name | Host | Mode | Purpose | Outcome |
| --- | --- | --- | --- | --- |
| `p3b2-build3` | `spark` | `--shared` | Build + initial unit tests + import Pixtral & Llama 4 vision artifacts | `done (rc 0)` |
| `p3b2-ref-enc3` | `spark` | `--gpu-functional --mem 12G` | Generate `llama.cpp` mtmd reference embeddings (`gpu-auto`, `gpu-off`) across 5 images | `done (rc 0)` |
| `p3b2-l4-cpu-var` | `spark` | `--shared --mem 16G` | Measure `llama.cpp` CPU vs GPU reference variance on Llama 4 (`small.png`, `shapes.png`) | `done (rc 0)` |
| `p3b2-towers-gpu2` | `spark` | `--gpu-functional --mem 24G` | `PixtralTowerGpu.*:Llama4TowerGpu.*` real-weight embedding verification | `done (rc 0)` (2/2 PASS) |
| `p3b2-unit-verify4` | `spark` | `--shared --mem 16G` | SDK `ctest --no-tests=error` on `VisionBlocks`, `VisionMapping`, `VisionContract`, `ImagePreprocess`, `ComponentsTest.EveryCatalogComponentHasAReferenceAndIsTested` | `done (rc 0)` (46/46 PASS) |
| `p3b2-b-build4` | `spark-b` | `--shared --mem 16G` | Build `vision_pixtral_llama4_gpu_test` with encoder approvals & causal `bidirectional_spans` fix | `done (rc 0)` |
| `p3b2-b-chat-gpu4` | `spark-b` | `--gpu` | `VisionPixtralChatGpu.*:VisionLlama4ChatGpu.*` end-to-end chat, C2 batching, HTTP 400 refusals | `done (rc 0)` (2/2 PASS) |

Commands:
```bash
# Import both vision towers (spark)
./build/spark-native/src/cli/llmp import \
  /mnt/llm/checkpoints/hf/unsloth/Mistral-Small-4-119B-2603-GGUF@bd93c721735aa32c035c0f19e738cb3371fd56ff/mmproj-BF16.gguf \
  --store ~/.local/share/llmp/artifacts
./build/spark-native/src/cli/llmp import \
  /mnt/llm/checkpoints/hf/unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF@72a6853f56a66dc13a3a4b6bdc9cf7ee4c364b47/mmproj-BF16.gguf \
  --store ~/.local/share/llmp/artifacts

# Tower embedding verification (spark, p3b2-towers-gpu2)
./build/spark-native/tests/unit/vision_pixtral_llama4_gpu_test \
  --gtest_filter="PixtralTowerGpu.*:Llama4TowerGpu.*"

# End-to-end multimodal chat + C2 + HTTP 400 refusals (spark-b, p3b2-b-chat-gpu4)
LLMP_TEST_DATA="$PWD/tests/unit/data" \
  ./build/spark-native/tests/unit/vision_pixtral_llama4_gpu_test \
  --gtest_filter="VisionPixtralChatGpu.*:VisionLlama4ChatGpu.*"
```

## 4. Tower Embedding Metrics vs `llama.cpp`

Test images from `docs/experiments/m35-p3a-vision/inputs/`.

### Pixtral (`p3b2-towers-gpu2`, `PixtralTowerGpu.MatchesMtmdEncoderRowsAcrossAspectRatios`)

| Image | Fitted Size -> Rows | `llmp` vs `mtmd-gpu` `rel_rms` | `llmp` vs `mtmd-gpu` `min_cos` | `max_abs` | `mtmd` `fa-off` vs `auto` `rel_rms` / `min_cos` |
| --- | --- | --- | --- | --- | --- |
| `shapes.png` | `448x336 -> 203` | `0.002837` | `0.999922` | `0.003829` | `0.002630` / `0.999901` |
| `photo.jpg` | `644x476 -> 407` | `0.005944` | `0.999469` | `0.006646` | `0.004603` / `0.999763` |
| `tall.png` | `308x700 -> 299` | `0.005337` | `0.999935` | `0.003873` | `0.004558` / `0.999844` |
| `wide.png` | `896x504 -> 593` | `0.005313` | `0.998581` | `0.005510` | `0.005641` / `0.998285` |
| `small.png` | `112x56 -> 9` | `0.002719` | `0.999993` | `0.001311` | `0.002180` / `0.999996` |

### Llama 4 Scout (`p3b2-towers-gpu2`, `Llama4TowerGpu.MatchesMtmdEncoderRowsSingleAndMultiTile`)

Because `d_head = 88` disables flash-attention in `llama.cpp`, `llama.cpp`'s own reference variance was measured between CPU (`--encoder-gpu off`) and GPU (`--encoder-gpu on`) in `p3b2-l4-cpu-var`:
- `small.png` (tile 0): `mtmd` CPU vs GPU `rel_rms = 0.072027`, `min_cos = 0.844097`
- `shapes.png` (tiles 0, 1, 2): `mtmd` CPU vs GPU `rel_rms = 0.047686 / 0.039924 / 0.024077`, `min_cos = 0.822124 / 0.982309 / 0.969936`

Per-image summary across all 20 tiles (`144` rows x `5120` per tile):

| Image | Tiles -> Rows | Worst Tile `rel_rms` | Worst Tile `mean_cos` | Worst Tile `min_cos` | `max_abs` |
| --- | --- | --- | --- | --- | --- |
| `small.png` | `1 -> 144` | `0.066516` | `0.996564` | `0.851169` | `0.4432` |
| `shapes.png` | `3 (2x1 + ov) -> 432` | `0.077909` (tiles: `0.0213 / 0.0779 / 0.0190`) | `0.998525` | `0.903897` | `0.5909` |
| `photo.jpg` | `5 (2x2 + ov) -> 720` | `0.160025` | `0.978322` | `0.082330` | `2.832` |
| `tall.png` | `4 (1x3 + ov) -> 576` | `0.156534` | `0.984863` | `0.106895` | `1.640` |
| `wide.png` | `7 (3x2 + ov) -> 1008` | `0.213497` | `0.986865` | `0.093930` | `3.080` |

## 5. End-to-End Multimodal Chat, C2 Batching & Refusals (`p3b2-b-chat-gpu4`)

Both models ran greedy (`temperature = 0`, `max_tokens = 48`) through `NodeBackend` on `shapes.png` and `small.png`, solo and concurrently in a C2 cohort, plus two invalid-input refusal checks:

### Mistral Small 4 119B UD-Q4_K_XL + Pixtral Vision (`18.7 s`)
- **Solo `shapes.png`**: `"The image contains a red circle on the left, a blue rectangle in the middle, and a green triangle on the right."`
- **Solo `small.png`**: `"The image features a vibrant, abstract pattern with a mix of green, pink, and yellow colors arranged in a circular, mosaic-like design."`
- **C2 concurrent batch**: exact match to solo on both `shapes.png` and `small.png` (zero cross-request leak).
- **Corrupt PNG base64**: `HTTP 400: image intake failed: invalid character in base64 payload`.
- **Audio input on vision-only model**: `HTTP 400: this vision model takes images; audio content is not served`.

### Llama 4 Scout 17B-16E UD-Q4_K_XL + Llama 4 Vision (`20.5 s`)
- **Solo `shapes.png` (3 tiles)**: `"The image features circles that are red, squares that are blue, and triangles that are green."`
- **Solo `small.png` (1 tile)**: `"The image features a vibrant, multicolored checkerboard pattern comprising small squares in a diverse array of colors, including red, orange, yellow, green, blue, and purple, arranged in a repeating sequence of bright hues."`
- **C2 concurrent batch**: exact match to solo on both `shapes.png` and `small.png` (zero cross-request leak).
- **Corrupt PNG base64**: `HTTP 400: image intake failed: invalid character in base64 payload`.
- **Audio input on vision-only model**: `HTTP 400: this vision model takes images; audio content is not served`.
