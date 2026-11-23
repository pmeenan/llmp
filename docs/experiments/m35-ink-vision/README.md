<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 INK-VISION: Inkling 2 Mini 23-Layer Vision Tower

Bring-up of the 23-layer ViT vision tower of
`thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7`
(`inkling2_vision`, `--component vision`): declarative stage recipe over shared spatial
components (D-107), native v1 vision-tower import, and real-weight GB10 GPU verification
against an independent PyTorch reference across five images of varying aspect ratios.

## Pins and Artifacts

| Item | Identity |
| --- | --- |
| Checkpoint | `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7` (`model-00001-of-00001.safetensors`, 422 `model.visual.*` BF16 tensors) |
| Vision artifact (`--component vision`) | `8c1712e958b25b02243d688551aa72ac9aa7dfa1327d1d8ce12fca2771d89107` (`inkling2_vision` v1) |
| Vision artifact digests | `spec.json` `9690daed…`, `index.json` `8cbb3bd7…`, `data/00000.safetensors` `06b54c20…` (636,612,608 bytes, 422 tensors) |
| Reference image | `llmp-hf-reference:20261103` (`--network none --read-only --gpus all`), `tools/reference/ink_vision_ref.py` |
| Input images | `docs/experiments/m35-p3a-vision/inputs/` (`shapes.png`, `photo.jpg`, `tall.png`, `wide.png`, `small.png`) |
| `spark` jobs (`--owner ink-vis`) | `ink-vis-ref` (ticket 3917), `ink-vis-ref2` (ticket 3930, adds FP32 truth), `ink-vis-bld` (ticket 3918), `ink-vis-bld2` (ticket 3921), `ink-vis-bld3` (ticket 3929), `ink-vis-imp` (ticket 3922), `ink-vis-gpu` (ticket 3926), `ink-vis-gpu2` (ticket 3931, 5/5 PASS) |

## Architecture & Shared Component Changes

No model-family runner or per-model code was added (D-107). Three small, generic
extensions were added to shared spatial components, plus the declarative stage recipe:

- **Shared spatial components (`src/components/spatial.cc`, `src/components/vision_blocks.cc`):**
  - `conv.spatial`: raised `kernel`/`stride` upper bound from 16 to 32 (for 20×20 patch
    embeddings) and added optional `channel_last` bool parameter (requires `flat_kernel`)
    for HWC-flattened 2-D patch-embedding weights (`[co, k*k*ci]` with channel fastest).
  - `token.spatial`: added optional `with_position` bool parameter and optional `position`
    weight role to sum `token + position` (`class_embedding + cls_position_embedding`)
    before prepending/appending.
  - `rope.spatial`: added optional `prefix_tokens` int parameter for `axes_normal` /
    `axes_normal_yx` with an `auxiliary` 2-D shape-template operand (`[w, h, *, 1]`):
    assigns `(0, 0)` to the leading `prefix_tokens` and 1-based `(x+1, y+1)` to the
    dynamic rectangular patch grid.
- **Declarative `inkling2_vision` mapping (`src/spec/mappings/vision_inkling.{h,cc}`):**
  23-layer ViT (`hidden_size = 1024`, 16 heads, `native_patch_size = 20`,
  `adapter_merge_size = 2`, `align = 40`, `posemb_grid_size = 32` bilinear `half_pixel`
  interpolation, prepended CLS token + `cls_position_embedding`, `ln_pre`, separate biased
  Q/K/V concatenated for 2-D axial pairwise RoPE `theta = 10000`, `scale.channel`
  LayerScale `ls_1.gamma`/`ls_2.gamma`, exact `gelu_erf` MLP) + CLS drop (`slice.spatial`)
  + dynamic 2-D grid restore (`reshape.spatial`) + 2×2 row-order spatial merge
  (`merge.spatial`) + bias-free `proj_in` → `gelu_erf` → `proj_out` into 2,304 channels.

## Real-Weight Vision Tower Verification (GB10)

Independent PyTorch reference (`ink-vis-ref` ticket 3917 / `ink-vis-ref2` ticket 3930 on
`spark`, TF32 disabled) runs BF16 eager, BF16 SDPA, and exact FP32 truth (same real BF16
weights promoted to F32) on `model-00001-of-00001.safetensors`. Pre-registered bounds
follow the 2× BF16 SDPA-vs-eager self-variance rule (`ink-vis-ref`): worst
`rel_rms = 0.040208` → `< 0.081`, worst `1 - min_cos = 0.017758` → `min_cos > 0.964`,
worst `1 - mean_cos = 0.000965` → `mean_cos > 0.998`.

Native `vision_inkling_gpu_test` (`ink-vis-gpu2`, ticket 3931 on `spark` GB10, 1,873 ms
total for all 5 images):

| Image | Input → Output | PyTorch BF16 Eager vs FP32 (`rel_rms` / `min_cos`) | PyTorch BF16 SDPA vs FP32 (`rel_rms` / `min_cos`) | **llmp vs FP32 Truth** (`rel_rms` / `min_cos` / `mean_cos` / `max_abs`) | llmp vs PyTorch SDPA (`rel_rms` / `min_cos` / `mean_cos`) | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `shapes.png` | 480×480 → 144×2304 | `0.054568` / `0.947161` | `0.045606` / `0.986281` | `0.009271` / `0.999473` / `0.999943` / `0.013565` | `0.046164` / `0.989779` / `0.998624` | **PASS** |
| `photo.jpg` | 640×480 → 192×2304 | `0.044288` / `0.974097` | `0.042800` / `0.978962` | `0.010513` / `0.999305` / `0.999949` / `0.018687` | `0.043829` / `0.977252` / `0.999260` | **PASS** |
| `tall.png` | 320×720 → 144×2304 | `0.028061` / `0.996836` | `0.023849` / `0.998169` | `0.007078` / `0.999854` / `0.999973` / `0.008771` | `0.024778` / `0.997942` / `0.999657` | **PASS** |
| `wide.png` | 800×480 → 240×2304 | `0.030788` / `0.994904` | `0.029135` / `0.995258` | `0.008072` / `0.999778` / `0.999967` / `0.012501` | `0.030422` / `0.994810` / `0.999545` | **PASS** |
| `small.png` | 120×80 → 6×2304 | `0.018508` / `0.999730` | `0.017272` / `0.999815` | `0.005286` / `0.999980` / `0.999986` / `0.004593` | `0.019202` / `0.999751` / `0.999825` | **PASS** |

Because `llmp` keeps activations in F32 over the real BF16 weights, it is 3.5×–6× closer
to exact FP32 truth than either PyTorch BF16 eager or SDPA on every image (`rel_rms <=
0.010513`, `min_cos >= 0.999305`, `mean_cos >= 0.999943`). On `shapes.png`, PyTorch BF16
eager drifts to `min_cos = 0.947161` from FP32 truth (which is why `llmp` vs BF16 eager
is `0.953595` while `llmp` vs FP32 truth is `0.999473` and `llmp` vs SDPA is `0.989779`).

## Checks Run

- **Workstation (`cpu` under `hostlock shared`):**
  - `vision_blocks_test` (30/30), `vision_mapping_test` (`*Inkling*`),
    `import_models_test` (`*Inkling*`), `spec_test` (59/59).
  - `python3 tools/llmp_boundaries.py` (946 files, 0 problems),
    `python3 tools/llmp_headers.py` (0 problems), `git diff --check`.
- **`spark` (`spark-native`, GB10):**
  - `ink-vis-bld` (ticket 3918): `vision_blocks_test` (30/30), `vision_mapping_test`
    (`*Inkling*`), `import_models_test` (`*Inkling*`).
  - `ink-vis-imp` (ticket 3922): `llmp import --component vision` → `8c1712e9…`.
  - `ink-vis-gpu2` (ticket 3931): `vision_inkling_gpu_test` (5/5 images PASS, 1,873 ms).

## Open / Remaining

- End-to-end multimodal VLM composition (`inkling2_loop` text + `inkling2_vision` encoder
  in `llmp-runtime`), multimodal chat Q-gate against vLLM/PyTorch, and multimodal speed
  gate remain open.
