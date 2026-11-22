<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# GLM-0026: Causal-mask hint for GGML patch 0026 and its other one-stage FA kernels (2026-11-22)

Slice GLM-0026 (off main `0a8cee3f`). GLM-MX left open:

1. A **causal-mask hint** for GGML patch 0026 (`fattn-common.cuh`): previously the host could not see whether a mask was strictly causal, so a non-causal mask (e.g., Gemma 4 bidirectional image/media spans, block/ahead masks, wrapped rings, or raw host masks) could pay up to `1 / efficiency` if forced onto whole tiles.
2. **Screening and extending** patch 0026's whole-tile / mask-scan rule to its other one-stage (`!async_kv_preload`, `nstages < 2`) FA kernels on GB10 (`D576/512 ncols2 == 16`, `D320/256 ncols2 == 32`, `D512/512 ncols2 == 4/8`, `D256/256 ncols2 == 1`), adopting only cells that win per AGENTS.md rule 11 (`>= 1.05x`, or paper-cut rule: `>= 1.05x` on the operator with no end-to-end regression).

## 1. Causal-mask hint design

- **`src/kernels/ggml/llmp_ops.h`**: adds `kFlashAttnCausalMaskParam = 9` (words 7–8 are `kDsv4HcaFirstParam` / `kDsv4HcaTagParam`) with `SetFlashAttnCausalMask(ggml_tensor*)` and `FlashAttnCausalMask(const ggml_tensor*)`. Builders leave word 9 zeroed, so raw/unproved masks never fire the hint.
- **`src/kernels/ggml/lower.cc`**: adds `Lowering::IsCausalMask(const ir::Graph&, TensorId)` and sets `SetFlashAttnCausalMask(t)` during `Op::kAttention` lowering only when the mask tensor is produced by `Op::kMaskBuild` with:
  - `MaskKind::kCausal` or `MaskKind::kWindow` (rejects `kBlock` and `kAhead`),
  - `!mp.chunked`,
  - `!m.source(2).valid()` (no `q_end` bidirectional spans, e.g., Gemma 4 image/media prompts),
  - `kCellPositions` input that is not `frozen`, `positions`/block-compressed, `fixed`, `per_row`, or shifted (`first != 0`),
  - and if `ring`, proved non-wrapped (`past + rows <= capacity`).
- **`third_party/patches/ggml/0026-llmp-fattn-whole-tiles-sync.patch`** (`fattn-common.cuh`) and **`src/kernels/ggml/fattn_mma_q16.cuh`** (`launch_fattn_q16`, F16-Q D512): require `ggml_get_op_params_i32(KQV, 9) == 1` before taking the one-stage whole-tile path.

## 2. One-stage FA kernel screen on GB10 (`spark`, `--gpu`, job `glm0026-scr1`)

Alternated stream-K (`op_params[9] = 0`) vs whole-tile (`op_params[9] = 1`) on identical tensors (`llmp_prefill_attention_bench /tmp/glm0026_shapes.txt 9 --screen-0026`, 2 warmups + 9 timed repeats with 512 MiB L2 flush per sample, ms median `[min-max]`):

| shape | kernel | stream-K (ms) | whole-tile (ms) | speedup | ranges | decision |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `d576_g4_r4096_c4096` (R=C) | `mma_mla/g4c16` | 15.807 `[15.305-15.886]` | 9.663 `[9.245-9.977]` | **1.636x** | DISJOINT | keep (`4R>=C`) |
| `d576_g4_r4096_c8192` (2R=C) | `mma_mla/g4c16` | 30.765 `[30.023-31.340]` | 25.678 `[25.162-26.317]` | **1.198x** | DISJOINT | keep (`4R>=C`) |
| `d576_g4_r4096_c16384` (4R=C) | `mma_mla/g4c16` | 61.412 `[60.925-62.934]` | 59.068 `[59.005-59.917]` | **1.040x** | DISJOINT | keep (`4R>=C`) |
| `d576_g4_r1024_c4096` (4R=C) | `mma_mla/g4c16` | 4.056 `[4.051-4.062]` | 3.978 `[3.970-4.428]` | 1.020x | OVERLAP | keep (`4R>=C`) |
| `d576_g4_noncausal_4k` (full) | `mma_mla/g4c16` | 16.541 `[15.925-16.969]` | 17.316 `[17.308-18.136]` | **0.955x** | DISJOINT | **hint prevents regression** |
| `d576_g16_h128_r4096_c4096` (R=C) | `mma_mla/g16c4` | 96.397 `[95.840-96.818]` | 58.002 `[57.439-58.375]` | **1.662x** | DISJOINT | **adopt (`2R>=C`)** |
| `d576_g16_h128_r4096_c8192` (2R=C) | `mma_mla/g16c4` | 191.151 `[190.377-191.658]` | 163.761 `[161.524-165.334]` | **1.167x** | DISJOINT | **adopt (`2R>=C`)** |
| `d576_g16_h128_r4096_c16384` (4R=C) | `mma_mla/g16c4` | 385.321 `[383.143-386.930]` | 371.836 `[369.897-375.133]` | 1.036x | DISJOINT | excluded by `2R>=C` |
| `d576_g16_h128_r1024_c4096` (4R=C) | `mma_mla/g16c4` | 24.772 `[24.722-25.690]` | 24.649 `[24.620-25.172]` | 1.005x | OVERLAP | excluded by `2R>=C` |
| `d576_g16_h16_r4096_c4096` (R=C) | `mma_mla/g16c4` | 13.124 `[12.568-13.177]` | 7.703 `[7.383-7.975]` | **1.704x** | DISJOINT | **adopt (`2R>=C`)** |
| `d576_g16_h16_r4096_c8192` (2R=C) | `mma_mla/g16c4` | 24.790 `[24.349-25.457]` | 21.583 `[21.238-22.194]` | **1.149x** | DISJOINT | **adopt (`2R>=C`)** |
| `d320_g32_r2048_c4096` (2R=C) | `mma_mla/g32c2` | 7.702 `[7.350-8.007]` | 6.032 `[6.011-6.289]` | **1.277x** | DISJOINT | **adopt (`2R>=C`)** |
| `d320_g32_r4096_c4096` (R=C) | `mma_mla/g32c2` | 14.980 `[14.725-15.225]` | 8.950 `[8.463-9.027]` | **1.674x** | DISJOINT | **adopt (`2R>=C`)** |
| `d320_g32_r4096_c8192` (2R=C) | `mma_mla/g32c2` | 28.729 `[28.248-29.663]` | 23.763 `[23.659-24.194]` | **1.209x** | DISJOINT | **adopt (`2R>=C`)** |
| `d320_g32_r1024_c4096` (4R=C) | `mma_mla/g32c2` | 3.732 `[3.726-4.290]` | 3.656 `[3.537-4.095]` | 1.021x | OVERLAP | excluded by `2R>=C` |
| `d320_g32_r4096_c16384` (4R=C) | `mma_mla/g32c2` | 57.693 `[57.304-58.569]` | 61.213 `[59.409-61.647]` | **0.943x** | DISJOINT | **excluded (regression at 4R=C)** |
| `d512_g8_gemma26_r2048_c4096` (2R=C) | `mma/g8c8` | 6.473 `[6.441-7.183]` | 5.543 `[5.531-6.446]` | **1.168x** | OVERLAP | **adopt (`2R>=C`)** |
| `d512_g8_gemma26_r4096_c4096` (R=C) | `mma/g8c8` | 13.104 `[12.608-13.363]` | 7.822 `[7.391-8.124]` | **1.675x** | DISJOINT | **adopt (`2R>=C`)** |
| `d512_g8_gemma26_r4096_c8192` (2R=C) | `mma/g8c8` | 28.018 `[26.933-28.612]` | 23.336 `[22.400-23.385]` | **1.201x** | DISJOINT | **adopt (`2R>=C`)** |
| `d512_g8_gemma26_r1024_c4096` (4R=C) | `mma/g8c8` | 3.331 `[3.319-4.045]` | 3.715 `[3.706-4.459]` | **0.897x** | OVERLAP | **excluded (regression at 4R=C)** |
| `d512_g8_gemma26_noncausal_4k` (full) | `mma/g8c8` | 16.020 `[15.294-16.218]` | 16.223 `[15.342-16.250]` | 0.988x | OVERLAP | **hint prevents regression** |
| `d512_g8_dsv4_r4096_c4096` (R=C, sinks) | `mma/g8c8` | 48.504 `[48.267-48.972]` | 30.562 `[29.011-31.366]` | **1.587x** | DISJOINT | **adopt (`2R>=C`)** |
| `d512_g8_dsv4_r4096_c8192` (2R=C, sinks) | `mma/g8c8` | 99.974 `[97.785-101.099]` | 92.220 `[90.501-92.915]` | **1.084x** | DISJOINT | **adopt (`2R>=C`)** |
| `d512_g4_gemmae4b_r2048_c4096` (2R=C) | `mma/g4c16` | 3.320 `[3.316-4.066]` | 3.073 `[3.071-3.855]` | **1.080x** | OVERLAP | **adopt (`2R>=C`)** |
| `d512_g4_gemmae4b_r4096_c4096` (R=C) | `mma/g4c16` | 6.465 `[6.457-7.092]` | 4.124 `[4.075-4.829]` | **1.568x** | DISJOINT | **adopt (`2R>=C`)** |
| `d512_g4_gemmae4b_r4096_c8192` (2R=C) | `mma/g4c16` | 14.557 `[13.922-14.731]` | 11.929 `[11.042-12.222]` | **1.220x** | DISJOINT | **adopt (`2R>=C`)** |
| `d256_g1_h20_r4096_c4096` (R=C) | `mma_common/g1c64` | 18.345 `[17.516-18.913]` | 7.847 `[7.830-8.613]` | **2.338x** | DISJOINT | **adopt (`2R>=C`)** |
| `d256_g1_h20_r4096_c8192` (2R=C) | `mma_common/g1c64` | 43.460 `[42.646-44.395]` | 28.864 `[28.498-30.072]` | **1.506x** | DISJOINT | **adopt (`2R>=C`)** |
| `d256_g1_h32_r4096_c4096` (R=C) | `mma_common/g1c64` | 26.452 `[25.565-27.305]` | 12.924 `[12.210-12.995]` | **2.047x** | DISJOINT | **adopt (`2R>=C`)** |
| `d256_g1_h32_r4096_c8192` (2R=C) | `mma_common/g1c64` | 67.927 `[67.026-68.406]` | 46.727 `[45.896-47.180]` | **1.454x** | DISJOINT | **adopt (`2R>=C`)** |

**Rule adopted:**
- `D576/512, ncols2 == 4`: keeps `4 * R >= C` (GLM-MX's measured rule, now gated on `causal_mask`).
- `D576/512 ncols2 == 16`, `D320/256 ncols2 == 32`, `D512/512 ncols2 == 4 || ncols2 == 8`, and `D256/256 ncols2 == 1`: adopted at `2 * R >= C` (every adopted cell wins by **1.08x–2.34x**; `4 * R == C` regressed on D320 at `0.943x` and D512 at `0.897x` and is excluded).

## 3. End-to-end verification (Gemma 4 26B-A4B, `spark`, `--gpu`, job `glm0026-e2e2`)

3 alternated runs per arm (`docs/experiments/m35-glm-mx/others.sh gemma26`, artifact `8e1aed2b…`, new `~/src/llmp-glm0026/build/spark-native/src/runtime/llmp-runtime` vs main `~/src/llmp/build/spark-native/src/runtime/llmp-runtime`, page cache dropped):

| cell | main (tok/s) | new (tok/s) | new / main | ranges |
| --- | ---: | ---: | ---: | --- |
| Gemma 4 26B prefill 8K | 3,889.50 `[3,875.90-3,895.30]` | 3,960.92 `[3,914.61-3,973.16]` | **1.0184x** | **DISJOINT** |
| Gemma 4 26B prefill 32K | 3,103.35 `[3,091.28-3,108.97]` | 3,108.69 `[3,104.65-3,115.05]` | **1.0017x** | OVERLAP |
| Peak memory (GiB) | 37.94 | 37.57 | 0.990x | — |

Satisfies the paper-cut rule (AGENTS.md rule 11): operator speedup **1.675x** (4K/4K) and **1.201x** (4K/8K) disjoint (`>> 1.05x`), with **+1.84% disjoint** end-to-end prefill gain at 8K and zero regression at 32K.

## 4. Verification

- **Unit tests (`spark`, `--shared`, job `glm0026-ut8`):** `ctest --preset spark-native -R "GgmlLowerTest|GgmlExtValidateTest"` — **95/95 passed** (0 skips), including `GgmlLowerTest.CausalMaskHintMatchesMaskProducerMetadata` covering 7 mask cases (linear causal, unwrapped window ring, wrapped window ring, bidirectional `q_end` spans, `kAhead`, `frozen` drafter, raw non-`kMaskBuild` mask).
- **GPU tests (`spark`, `--gpu-functional --mem 8G`, job `glm0026-gpu1`):** `ggml_ext_ops_test --gtest_filter=GgmlExtOpsTest.FlashAttnCausalMaskHintMatchesReferenceForCausalAndNonCausalMasks` — **passed** across all 5 shapes (`d576_g4`, `d576_g16`, `d320_g32`, `d512_g8`, `d256_g1`), verifying both causal (hint on, firing 0026 on GB10) and non-causal (hint off, staying on stream-K) masks against an FP64 reference (`max_err < 5e-3`).
- **Boundaries & format:** `python3 tools/llmp_boundaries.py` (923 files, 0 problems; also `smoke.boundaries` in `glm0026-ut7`), SDK `clang-format --dry-run --Werror` clean on all modified C++ files.
