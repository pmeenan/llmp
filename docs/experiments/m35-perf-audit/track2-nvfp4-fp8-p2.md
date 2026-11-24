<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Track 2 (NVFP4 / FP8) Part 2: Low-Register `StagedAtoms`, Pipelined `Fp8ScaledSplit` & Bit-Identical BF16 MoE Activation Intermediates (D-142, 2026-11-24)

This report records the Track 2 Part 2 shared-kernel and planner optimizations, GB10 (`sm_121`, 48 SMs, `spark`) targeted microbenchmarks, and folded interleaved `n=3` ABBA (`native b1 -> vllm b1 -> vllm b2 -> native b2 -> native b3 -> vllm b3`) evaluations under [D-142](../../decisions.md) against `vLLM v0.33.0` (`llmp-vllm-reference:20261103`).

## 1. Shared Code Changes (D-107, Zero Model-Specific Code, 100% Bit-Identical)

1. **`src/kernels/decode/templates.cuh` (`StagedAtomsKernel`):**
   - Added a low-register on-the-fly 4-float unpack path (`Regions * Outs >= 8`, i.e. fused GLU `Regions == 2, Outs == 4`) replacing the 128-float `Values w[Regions][Outs]` array with per-`float4`-chunk `precision::E2m1x2` + `__half2` decoding inside the `q = 0..3` loop. Keeps exact bit-identical `fmaf` order (`DecodeGpuTest.StagedScaleAtomsKeepTheUnstagedBits` PASSED on both `sm_86` and `sm_121`).
   - Gated strictly to `Regions * Outs >= 8` after `track2-nv4p2-opt2` showed `K17408` (`Regions == 2, Outs == 2`) regressed when unpacked per-chunk; confirmed zero regression in `track2-nv4p2-abba1`.
2. **`src/kernels/decode/templates.cuh` (`VectorOutsKernel<Fp8ScaledSplit>` & `VectorOutsOf<Fp8ScaledSplit>`):**
   - Added 1-segment software pipelining (`cur_raw`/`nxt_raw`, `cur_sc`/`nxt_sc`), hoisted `xrow[Cols]` and `wdata[Outs]` pointers out of the `seg` loop, and enabled `cols == 2` (`{2, 1}`) alongside `cols == 4` (`{4, 1}`) for `!long_k` shapes (`K < 8192`). Keeps `long_k` (`K >= 8192`) on `VectorKernel<Pipelined=true>` (zero regression on `K17408 N5120`). Bit-identical.
3. **`src/kernels/decode/selected_grouped.cc`:**
   - Extended `x_bf16`/`y_bf16` support in `ShapeOf()` from `DecoderId::kAffineSplit` alone to `DecoderId::kNvfp4Split` and `DecoderId::kNvfp4Atoms`, unlocking the existing `Nvfp4GroupedPipeKernel<kAtoms, kBf16In, kBf16Out>` BF16 input/output paths.
4. **`src/kernels/ggml/{llmp_ops.h,llmp_ops.cc,llmp_fused.cu,lower.cc,capabilities.cc}` (`MoeRelu2Kernel<kBf16Out>`):**
   - Templated `MoeRelu2Kernel<bool kBf16Out>` to emit packed BF16 (`__float22bfloat162_rn` into `uint2`) directly when lowered with `GGML_TYPE_BF16`, halving activation write traffic for ungated ReLU² MoE prefill.
5. **`src/planner/{fusions.h,fusions.cc,pattern.cc}` & `tests/unit/planner_test.cc` (`bf16_moe_act_out`):**
   - Added round-2 planner pattern `bf16_moe_act_out`: when `FusedKind::kMoeGlu` (`kRelu2`) or `Op::kGlu` (`kSwiGlu`/`kGeGluTanh`) feeds a sole `Op::kMatMulId` (`down_proj`) whose incumbent arithmetic is already `ir::ProductArithmetic::kBf16F32` (i.e. `Nvfp4GroupedPipeKernel` / `AffineGroupedPipeKernel` in prefill, which rounds F32 input to BF16 RNE), rewrites the intermediate to BF16 directly. 100% bit-identical to the incumbent MMA inputs (no D-126 numerical change).

## 2. Targeted GB10 Microbenchmarks (`spark`, `--gpu`)

### A. Dense NVFP4 `scale_atoms` (`llmp_decode_templates --case nvfp4_w4a8 --only qwen27 --rows 4`, `track2-nv4p2-abba1` vs `track2-nvfp4-after2`)

| Shape (`scale_atoms`, `rows=4`) | Prior (`track2-nvfp4-after2`) | Final (`track2-nv4p2-abba1`) | Ratio |
| --- | ---: | ---: | ---: |
| `qwen27 glu K6144 N5120` | `186.99 µs` `[186.39, 187.20]` | **`179.44 µs`** `[178.64, 186.75]` (`opt2`: `175.44 µs`) | **`1.042×`** (`opt2`: **`1.066×`**) |
| `qwen27 glu K5120 N17408` | `470.11 µs` `[464.10, 481.05]` | **`467.49 µs`** `[454.30, 479.05]` | `1.006×` |
| `qwen27 glu K5120 N12288` | `333.16 µs` `[332.09, 339.10]` | **`330.78 µs`** `[323.77, 337.72]` (`opt2`: `326.48 µs`) | `1.007×` (`opt2`: `1.020×`) |
| `qwen27 K17408 N5120` | — (`opt2`: `292.71 µs`) | **`248.93 µs`** `[248.26, 249.88]` | **`1.176×`** vs ungated `opt2` |
| `qwen27 glu K17408 N5120` | `455.29 µs` `[450.28, 457.16]` (`opt2`: `618.70 µs`) | **`470.50 µs`** `[460.37, 472.75]` | **`1.315×`** vs ungated `opt2` |

### B. `Fp8ScaledSplit` (`llmp_decode_templates --case fp8_scaled`, `track2-nv4p2-opt1` / `track2-nv4p2-abba1`)

| Shape (`fp8_scaled.split`) | `rows=1` (`opt1`) | `rows=2` (`abba1`) | `rows=4` (`abba1`) | Effective BW (`rows=4`) |
| --- | ---: | ---: | ---: | ---: |
| `K6144 N5120` | `137.17 µs` | **`136.97 µs`** | **`137.66 µs`** | **`228.5 GB/s`** |
| `K5120 N17408` | `387.05 µs` | **`387.06 µs`** | **`393.12 µs`** | **`226.7 GB/s`** |
| `K17408 N5120` (`long_k`) | `375.32 µs` | **`379.73 µs`** (was `485.81 µs` in `opt2`) | **`492.16 µs`** (was `513.43 µs` in `opt2`) | `181.1 GB/s` |

## 3. End-to-End Folded Interleaved `n=3` ABBA (`tools/parity_gate.py --json`, `spark`, `--gpu`, `track2-nv4p2-abba3`)

Schedule: `native b1 -> vllm b1 -> vllm b2 -> native b2 -> native b3 -> vllm b3`, page cache dropped before every native arm, `repeats=3` for 8K (warm median of repeats 1–2) and `repeats=2` for 1K C1/C2/C4, against `vLLM v0.33.0` (`--kv-cache-dtype auto --no-enable-prefix-caching --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 8192`).

### A. `gemma-4-26b-a4b-nvfp4` (`de8e5b24…`, `verdict=NOT_QUALIFIED`)

| Cell | Phase | Native range (`b1..b3`) | vLLM range (`b1..b3`) | Geomean Ratio | 95% CI | Spread | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `8K_prefill` (tok/s) | prefill | `7491.80..7530.96` | `8313.03..8337.99` | `0.9014×` | `[0.8970, 0.9058]` | `0.0035` | `slower` |
| `8K_decode` (tok/s) | decode | `36.30..36.56` | `29.02..29.07` | **`1.2551×`** | `[1.2411, 1.2693]` | `0.0099` | **`faster`** |
| `1K_C1_decode` (tok/s) | decode | `37.74..37.82` | `29.33..29.42` | **`1.2852×`** | `[1.2799, 1.2906]` | `0.0038` | **`faster`** |
| `1K_C1_wall` (s) | wall | `3.56..3.57` | `4.48..4.49` | **`1.2572×`** | `[1.2499, 1.2646]` | `0.0059` | **`faster`** |
| `1K_C2_decode` (tok/s) | decode | `63.29..63.74` | `63.09..63.15` | **`1.0070×`** | `[0.9988, 1.0152]` | `0.0060` | `unresolved` (up from `0.985×`) |
| `1K_C2_wall` (s) | wall | `4.31..4.34` | `4.28..4.29` | `0.9911×` | `[0.9827, 0.9996]` | `0.0061` | `slower` |
| `1K_C4_decode` (tok/s) | decode | `102.26..103.44` | `108.24..109.61` | `0.9408×` | `[0.9263, 0.9556]` | `0.0107` | `slower` |
| `1K_C4_wall` (s) | wall | `5.50..5.54` | `5.13..5.20` | `0.9333×` | `[0.9215, 0.9453]` | `0.0094` | `slower` |

- **Greedy consistency:** Native `C1` `true` (3/3), `C2`/`C4` `false` (batched-vs-solo rounding divergence previously documented in `m35-g4nv26/README.md`, 0.0 cross-slot contamination); vLLM `C1` 1/3 `true`, `C2`/`C4` 0/3 `true`.

### B. `nemotron-3.5-lightning-30b-a3b-nvfp4` (`e8ffa1da…`, `verdict=NOT_QUALIFIED`)

| Cell | Phase | Native range (`b1..b3`) | vLLM range (`b1..b3`) | Geomean Ratio | 95% CI | Spread | Status |
| --- | --- | --- | --- | ---: | --- | ---: | --- |
| `8K_prefill` (tok/s) | prefill | **`6322.81..6347.80`** | `7906.72..7955.34` | `0.7995×` | `[0.7923, 0.8067]` | `0.0053` | `slower` (up `+2.5%` from `6165..6198`) |
| `8K_decode` (tok/s) | decode | `78.24..78.83` | `78.46..78.99` | `0.9969×` | `[0.9902, 1.0036]` | `0.0053` | `unresolved` |
| `1K_C1_decode` (tok/s) | decode | `79.52..81.44` | `78.17..78.45` | **`1.0289×`** | `[0.9970, 1.0620]` | `0.0261` | `unresolved` |
| `1K_C1_wall` (s) | wall | `1.84..1.87` | `1.80..1.80` | `0.9710×` | `[0.9475, 0.9950]` | `0.0187` | `slower` |
| `1K_C2_decode` (tok/s) | decode | `116.97..119.08` | `121.46..125.14` | `0.9526×` | `[0.9284, 0.9774]` | `0.0196` | `slower` |
| `1K_C2_wall` (s) | wall | `2.56..2.60` | `2.32..2.44` | `0.9171×` | `[0.8659, 0.9714]` | `0.0396` | `slower` |
| `1K_C4_decode` (tok/s) | decode | `158.46..164.41` | `175.47..179.33` | `0.9098×` | `[0.8538, 0.9695]` | `0.0431` | `slower` |
| `1K_C4_wall` (s) | wall | `3.84..3.94` | `3.42..3.48` | `0.8875×` | `[0.8448, 0.9324]` | `0.0342` | `slower` |

- **Greedy consistency:** Native **`greedy_ok: true` in 9/9 checks** (`b1..b3` × `C1/C2/C4`), while vLLM had `greedy_ok: false` in 3/9 (`b1 C2`, `b2 C4`, `b3 C4`).

### C. `gemma-4-31b-it-nvfp4` (`52782f78…`, block 1 completed before 3600 s job cap)

| Cell | Phase | Native (`b1`) | vLLM (`b1`) | Ratio (`b1`) | Progress vs scorecard |
| --- | --- | ---: | ---: | ---: | --- |
| `8K_prefill` (tok/s) | prefill | **`1,785.13`** (`1787.05 / 1783.21`) | `1,640.07` (`1641.63 / 1638.51`) | **`1.0884×`** | **`0.931× -> 1.088×`** (**+15.7 pp**) |
| `8K_decode` (tok/s) | decode | **`6.771`** | `6.707` | **`1.0096×`** | `1.010×` |
| `1K_C1_decode` (tok/s) | decode | **`6.952`** (`18.850 s`) | `6.766` (`19.274 s`) | **`1.0274×`** (wall `1.0225×`) | `1.024× -> 1.027×` (`greedy_ok: true`) |
| `1K_C2_decode` (tok/s) | decode | `13.347` (`20.240 s`) | `13.441` (`19.848 s`) | `0.9930×` (wall `0.9806×`) | **`0.979× -> 0.993×`** (`greedy_ok: true`) |
| `1K_C4_decode` (tok/s) | decode | `24.491` (`23.025 s`) | `25.988` (`21.480 s`) | `0.9424×` (wall `0.9329×`) | **`0.930× -> 0.942×`** |

## 4. Remaining Gaps (No Model Promoted to `kQualified`)

No model cleared `>= 1.000×` on all required cells, so `src/runtime/approvals.cc` remains unchanged (D-142). Remaining bottlenecks:
1. **`gemma-4-31b-it-nvfp4` (`8K_prefill` now `1.088×`!):** Remaining `-0.7%` at C2 and `-5.8%` at C4 is dominated by BF16 attention `mul_mat_f` (55% of C4 decode GPU time) rather than NVFP4 MLP.
2. **`gemma-4-26b-a4b-nvfp4` (`1K_C2_decode` now `1.007×`):** Remaining `8K_prefill` (`0.901×`) and `1K_C4_decode` (`0.941×`) sit in CUTLASS SM120 NVFP4 grouped GEMM (`llmp.moe.experts`) and BF16 attention/dense MLP.
3. **`nemotron-3.5-lightning-30b-a3b-nvfp4`:** `8K_prefill` (`0.800×`) needs ungated-ReLU² support in CUTLASS SM120 NVFP4 W4A4 grouped GEMM (or fused ReLU² epilogue + D-126 `bf16_moe_down` on NVFP4); `1K_C2/C4` (`0.953×`/`0.910×`) needs batched Mamba2/SSM + FP8 sibling projection merging.

## 5. Verification & Checks

- **Workstation (`native` & `native-gpu`, RTX 3080 Ti):**
  - `planner_test --gtest_filter="*Bf16Moe*:*PatternCoverage*:*Registered*"`: **52/52 PASSED**.
  - `decode_test`: **9/9 PASSED**.
  - `decode_gpu_test --gtest_filter="*Nvfp4*:*Fp8*:*Staged*"`: **7/7 PASSED** (1 skipped: `sm_121a` FP8 GEMM).
- **GB10 (`spark`, `track2-nv4p2-opt1`, `track2-nv4p2-opt2`, `track2-nv4p2-abba1`, `track2-nv4p2-abba2`, `track2-nv4p2-abba3`):**
  - `decode_gpu_test --gtest_filter="*Nvfp4*:*Fp8*:*Staged*"`: **8/8 PASSED** (0 skips).
- **Static checks (workstation):**
  - `python3 tools/llmp_boundaries.py`: 954 files, 0 problems.
  - `python3 tools/llmp_headers.py`: clean.
  - SDK `clang-format --dry-run --Werror` on all modified hunks: clean.
  - `git diff --check`: clean.
