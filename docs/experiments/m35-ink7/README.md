<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-7: Shared NVFP4 MoE W4A4 grouped GEMM / decode GEMV, MXFP8 grouped vector/pipe, and zero-copy BlockMix (2026-11-22)

Slice INK-7 of the INK plan item (`docs/plan.md`), on `spark-b` over the re-imported Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257` (`~/scratch/ink7-store`,
80/80 NVFP4 expert array entries carrying `fp4_inputs: true` from ModelOpt `parameter_groups`
`required_activation_quantization`, F16 K/V, `context = 10240`, `max_slots = 4`, recipe default
`prefill_chunk = 1024`). vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill
`2,832.4` tok/s, C1/C2/C4 `35.9 / 54.4 / 45.9` tok/s.

## 1. Changes (shared importer, IR, planner, components, GGML CUDA, and decode kernels; D-107)

1. **ModelOpt `parameter_groups` `required_activation_quantization` -> `fp4_inputs` (D-130):**
   - `src/import/readers/hf_quant.{h,cc}`: records tensor names whose `parameter_groups` entry has
     `compute == "nvfp4"` and `required_activation_quantization.format == "nvfp4_e2m1"`, setting
     `f.params.fp4_inputs = true` in `ApplyQuantization()`.
   - `src/import/expert_relayout.cc`: `DeclaredFp4Weights()` accepts `"modelopt PARAMETER_GROUPS"`
     and collects NVFP4 tensors with `t.format.params.fp4_inputs == true`.
   - Re-importing `thinkingmachines/Inkling-2-Mini@ed40e7da` into `~/scratch/ink7-store` keeps
     artifact ID `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257` and marks all
     80/80 NVFP4 expert array entries `fp4_inputs: true`, which automatically sets
     `stage_policy->products.declared_fp4_inputs = true` in `src/runtime/component_build.cc`.
2. **Shared-less + softcapped-SwiGLU `ir::FusedKind::kMoeExperts` over `llmp.moe.experts.cutlass`:**
   - Lowered `kMoeExperts` `required_sources` from `6` to `5` (`src/ir/op_traits.inc`,
     `src/ir/decompose.cc`, `tests/unit/ir_test.cc`), making `shared` (operand 5) optional
     alongside `shared_gate` (operand 6, refused if `shared` is absent).
   - Extended `MoeExpertsMatch` (`src/planner/fusions.cc`, `tests/unit/planner_test.cc`) to match
     shared-less routed experts without consuming an unrelated residual add or another component's
     product.
   - Extended `AcceptsMoeExperts` (`src/kernels/ggml/capabilities.cc`), `MoeGluQuantize`,
     `MoeGemvSwiglu`, `MoeCombine`, `MoeCombineSorted` (`src/kernels/ggml/llmp_ops.{h,cc}`,
     `llmp_moe.cu`, `llmp_fused.cu`, `lower.cc`) to support `ir::GluKind::kSwiGluSoftcap`
     (`gate_cap`, `up_cap`) and shared-less combinations (`shared == nullptr`, using `n.source(5)` /
     `n.source(6)` and refusing `shared == nullptr && shared_gate != nullptr`).
   - Strictly obeys D-130: shared-less NVFP4 MoE requires `declared_fp4_inputs` and
     `gate_up->params.fp4_inputs && down->params.fp4_inputs` (verified by
     `tests/unit/ggml_lower_qwen38_test.cc`).
   - Enables CUTLASS SM120 W4A4 grouped GEMM in prefill (`nt > 16`) and warp-level DP4A `Gemv` /
     `GemvExperts` in decode (`nt <= 16`) for all 44 NVFP4 MoE visits (replacing
     `TileKernel<Nvfp4Atoms, 64>` and `TileKernel<Nvfp4Atoms, 16>`).
3. **Strided + optional-`partial` `ir::FusedKind::kBlockMix` (`llmp.block.mix`) and zero-copy views:**
   - Extended `kBlockMix` (`src/ir/op_traits.inc`, `src/ir/decompose.cc`,
     `src/kernels/ggml/capabilities.cc`, `llmp_ops.{h,cc,cu}`, `lower.cc`) to accept strided
     `entries` views (`nb[0] == 4`, `nb[1] % 4 == 0`, `nb[2] % 4 == 0`) and an optional 3rd
     operand `partial [W, R]`.
   - Updated `src/components/block_residuals.cc` (`MixWithPartial`, `MixOf`, `GateEmit`) to feed
     `Slots(...)` and `partial` directly into `kBlockMix`, eliminating 97 `Entries` `Cont` +
     `Concat` pairs, 144 `gate.message` `Cont(Slots(...))` copies, 144 `query` `Cont` copies, and
     single-query `MixOf` copies.
4. **MXFP8 grouped vector and pipelined kernels (`src/kernels/decode/launch.h`, `templates.cuh`, `implementations.cc`):**
   - Enabled `GroupedVectorKernel` (`rows <= 4` on `sm_121`) and `GroupedPipeKernel` (64-row
     prefill tiles on `sm_121`, bit-identical to `TileKernel`) for `Mxfp8Split` and `Mxfp8Atoms`,
     and updated the `llmp.decode.rows` variant description in `src/kernels/decode/implementations.cc`.

## 2. Matched A/B speed results (`spark-b`, `--gpu` job `ink7-fix-ab`)

Both `base` (`main` `9b94f247`, INK-6) and `opt` (INK-7) ran back to back in one exclusive `--gpu`
job after page-cache drop over `~/scratch/ink7-store` (`bench.py speed --depths 8192 --repeats 3
--warmup` and `bench.py batch --cells 1,2,4`). Every cell improved with disjoint ranges; all batch
cells passed `greedy_ok = True`.

| Metric | `main` (`9b94f247`, INK-6) | INK-7 (`opt`) | Speedup | vLLM plain (INK-1) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill median tok/s (min–max) | 849.8 (848.2–857.5) | **1,427.6** (1,420.2–1,445.7) | **1.680x** | 2,832.4 |
| 8K C1 decode median tok/s (min–max) | 23.79 (23.18–23.82) | **28.88** (28.22–29.26) | **1.214x** | — |
| 1K C1 decode tok/s (wall s) | 25.48 (6.225 s) | **31.91** (4.762 s) | **1.253x** (1.307x wall) | 35.9 |
| 1K C2 decode tok/s (wall s) | 33.44 (9.937 s) | **42.87** (7.298 s) | **1.282x** (1.362x wall) | 54.4 |
| 1K C4 decode tok/s (wall s) | 45.03 (15.953 s) | **57.91** (11.499 s) | **1.286x** (1.387x wall) | 45.9 (1.262x vLLM) |

Component-level `nsys` breakdown (`ink7-fix-ab`, 1K prefill + 8 decode; baseline comparison from
`ink7-final-ab2` `main` `9b94f247`):
- **NVFP4 MoE prefill (44 visits):** `TileKernel<Nvfp4Atoms, 64>` `470.30 ms` -> CUTLASS W4A4
  grouped GEMM `124.22 ms` (`88x`) + `GluQuantizeRows` `9.07 ms` (`44x`) + `CombineSorted`
  `8.53 ms` (`44x`, `8.59 ms` in pre-fix `ink7-final-ab2`) (**~3.8x faster** on GEMMs).
- **NVFP4 MoE decode (44 visits, C1):** `TileKernel<Nvfp4Atoms, 16>` `13.19 ms` -> `Gemv`
  (`52.63 ms` across 8 decode steps, ~`6.58 ms`/step) + `MoeCombineKernel` (**~1.8x faster**).
- **MXFP8 MoE prefill + decode (4 visits):** `GroupedPipeKernel` `61.04 ms` (`8x`) in 1K prefill;
  `GroupedVectorKernel` `8.39 ms` (`56x` across 8 decode steps, ~`1.05 ms`/step vs `2.40 ms`
  baseline, **>2x faster**).
- **Block residual copies:** `concat_cont` total `77.49 ms` across 1K prefill + 8 decode
  (eliminating all 97 `Entries` concats).

## 3. Quality and test verification (`spark-b`)

- **Local checks:** `python3 tools/llmp_boundaries.py` (`924 files, 0 problem(s)`),
  `python3 tools/llmp_headers.py` (clean).
- **Build (`ink7-fix-build`, `--shared`):** `spark-native` build succeeded (`rc 0`).
- **Import & CPU unit tests (`ink7-fix-import`, `ink7-fix-normtest2`, `--shared`):**
  - Re-imported `thinkingmachines/Inkling-2-Mini@ed40e7da` into `~/scratch/ink7-store`:
    `nvfp4 arrays: 80 with fp4_inputs: 80`.
  - `ir_test`: **70/70 PASSED**.
  - `planner_test --gtest_filter="*Moe*"`: **6/6 PASSED**.
  - `ggml_lower_qwen38_test --gtest_filter="*Moe*"`: **1/1 PASSED** (verifies shared-less plain
    and softcapped SwiGLU obey `declared_fp4_inputs` + `fp4_inputs` and refuse
    `!has_shared && gate_logit`).
  - `ctest -R "ImportNormalizeTest|ExpertRelayout|IndexedParts"`: **77/77 PASSED**.
- **GPU unit tests (`ink7-fix-gputests`, `--gpu-functional`, 64G, `rc 0`):**
  - `decode_selected_grouped_test`: **11/11 PASSED**.
  - `decode_gpu_test`: **51/51 PASSED**.
  - `inkling_golden_gpu_test`: **9/9 PASSED** (2 timing-only tests skipped without
    `LLMP_INK3_TIMING=1`).
  - `components_catalog_gpu_test`: **5/5 PASSED**.
  - `ggml_ext_ops_test`: **110/110 PASSED**.
  - Generated independent PyTorch PR truth `~/scratch/ink7-truth/truth-pr-short.jsonl`
    (`sha256: 3da150489c118a563b7690e672676e58d0868853d78bd9a9bba7f08d28d6c323`).
- **INK-4b logits gate & independent PR truth (`ink7-fix-gate`, `--gpu-functional`, 48G):**
  - **`depth` (9,215 targets) vs vLLM 8192 (`DEPTH_COMPARE_RC=0`, ALL 6/6 PASS):**
    PPL `7.51397` vs `7.49469` (`+0.2572%`, limit `0.5207%`), mean `|dNLL|` `0.12085` (limit
    `0.12405`), max `|dNLL|` `1.9147` (limit `2.6506`), hard `95` (limit `113`), top-1 `0.93478`
    (limit `0.93424`), top-20 `0.91355` (limit `0.91205`).
  - **`short` (1,023 targets) vs vLLM 8192 (`SHORT_COMPARE_RC=1`, FAIL on 3/6 agreement bounds):**
    PPL `5.97558` vs `6.07661` (`-1.6625%`, PASS `<= 1.8003%`), mean `|dNLL|` `0.11797` (PASS
    `<= 0.11986`), max `|dNLL|` `2.3334` at `[0, 261]` (PASS `<= 2.3624`), **FAIL** hard `12`
    (limit `9`), **FAIL** top-1 `0.93157` (limit `0.93646`), **FAIL** top-20 `0.91061` (limit
    `0.91251`).
  - **Independent PR truth (`truth-pr-short.jsonl`, 1,023 targets, Rule 11 quality check):**
    INK-7 W4A4 **PASSES ALL 6/6 (`INK7_VS_TRUTH_RC=0`)** and is closer to the PyTorch reference
    than vLLM 8192 on **every metric** (vLLM 8192 **FAILS** PPL at `+2.4269%` and hits max `|dNLL|`
    `2.247` at the same `[0, 261]` position):

| Metric (`short`, 1,023 targets vs PR truth, PPL `5.93263`) | INK-7 W4A4 | vLLM 8192 |
| --- | ---: | ---: |
| PPL (`|delta%|`, bound `<= 1.800%`) | **5.97558 (`+0.724%`, PASS)** | 6.07661 (`+2.427%`, FAIL) |
| mean `|dNLL|` (bound `<= 0.1199`) | **0.09412 (PASS)** | 0.09939 (PASS) |
| max `|dNLL|` (bound `<= 2.3624`) | **1.7157 (PASS)** | 2.2470 at `[0, 261]` (PASS) |
| hard mismatches (bound `<= 9`) | **2 (PASS)** | 9 (PASS) |
| top-1 agreement (bound `>= 0.9365`) | **0.95210 (PASS)** | 0.95112 (PASS) |
| top-20 overlap (bound `>= 0.9125`) | **0.92283 (PASS)** | 0.91804 (PASS) |

## 4. Remaining bottlenecks for INK-8+

From `ink7-fix-ab`'s `nsys` breakdown:
1. **CUTLASS MXFP8 W8A8 grouped GEMM for MXFP8 MoE layers (`GroupedPipeKernel` `61.04 ms`, `8x`):**
   SM120 block-scaled MXFP8 grouped GEMM (matching `hf_quant_config.json`'s declared W8A8
   `required_activation_quantization`) should cut this to ~12–15 ms (~45–50 ms saved).
2. **Fused `WriteSlots` op (`concat_cont` `77.49 ms`, `3,200x`):** Replacing 1–4 slots in
   `[W, S, R]` in a single `float4`-vectorized pass saves ~55 ms in 1K prefill and ~0.6 ms /
   ~300 launches in C1 decode.
3. **NVFP4 grouped GEMM tile / chunk sizing (`device_kernel` `124.22 ms`, `88x`):** At
   `prefill_chunk = 1024`, average `M_e = 64` fills only half of CUTLASS's `128x128x256` tile;
   screening `chunk = 2048` or a 64-M tile can nearly double grouped-GEMM efficiency (~50–60 ms
   saved).
4. **Fused `gate.message` / L2-clip elementwise tail (`k_bin_bcast` `97.81 ms`, `magma_sgemmEx`
   `24.32 ms`, `rms_norm_f32` `29.39 ms`)** and **DSpark drafter** (`mtp.safetensors`).
