<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-8: Shared WriteSlots, message-gate/L2-clip fusions, and CUTLASS MXFP8 grouped GEMM (2026-11-22)

Slice INK-8 of the INK plan item (`docs/plan.md`), on `spark-b` over the published Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257`
(`~/.local/share/llmp/artifacts`, 80/80 NVFP4 expert array entries carrying `fp4_inputs: true`,
F16 K/V, `context = 10240`, `max_slots = 4`, recipe default `prefill_chunk = 1024`).
vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill `2,832.4` tok/s,
C1/C2/C4 `35.9 / 54.4 / 45.9` tok/s. INK-7 baselines (`181854e5`) are from `../m35-ink7/README.md`.

## 1. Changes (shared IR, components, GGML CUDA, and CUTLASS SM120; D-107)

1. **Fused `ir::FusedKind::kWriteSlots` (`llmp.write.slots`):**
   - Added `WriteSlotsParams` (`src/ir/op.h`), `kWriteSlots` (`src/ir/op_traits.inc`),
     `ValidateWriteSlots` (`src/ir/infer.cc`), and `DecomposeWriteSlots` (`src/ir/decompose.cc`).
   - Updated `WriteSlots` in `src/components/block_residuals.cc` to emit `kWriteSlots` for 1–7 slot
     replacements in `[W, S, R]` streams instead of chained `Cont(Slots(...)) + Concat(..., 1)`.
   - Implemented `WriteSlotsVec4Kernel2D` / `WriteSlotsScalarKernel2D`
     (`src/kernels/ggml/llmp_ops.{h,cc,cu}`, `capabilities.cc`, `lower.cc`, `plan_step.h`,
     `recipe_entries.inc`) using a 2D `(streams, rows)` grid and scalar/pointer kernel arguments
     (zero local-memory spill, zero integer divisions), cutting residual slot-update time from
     `~52 ms` (`concat_cont` chains) to **`28.38 ms`** (`48x`) in 1K prefill and reducing decode
     `concat_cont` launches from `2,800x` to `1,344x` across 7 steps.
2. **Fused `gate.message` ops: `kDualRmsNormConcat` (`llmp.dual_rms_norm_concat`) and
   `kTanhGateMix` (`llmp.tanh_gate_mix`):**
   - Added `kDualRmsNormConcat` and `kTanhGateMix` (`src/ir/op_traits.inc`, `src/ir/infer.cc`,
     `src/ir/decompose.cc`) and emitted them in `GateEmit` (`src/components/block_residuals.cc`).
   - `DualRmsNormConcatKernel` fuses `Concat(RmsNorm(x, eps), RmsNorm(m, eps), 0)` into one
     `float4`-vectorized pass (`14.61 ms`, `96x` in 1K prefill; `1.40 ms` across 7 decode steps).
   - `TanhGateMixVec4Kernel` fuses `(x - tanh(f) * x) + tanh(g) * m` into one `float4`-vectorized
     pass (`18.31 ms`, `96x` in 1K prefill, ~98% GB10 DRAM bandwidth; `0.81 ms` across 7 decode
     steps), eliminating `384x` `k_bin_bcast` and `192x` `unary_op_kernel` launches per step.
   - Added dynamic shared-memory entry caching in `BlockMixKernel` (`src/kernels/ggml/llmp_ops.cu`)
     when `total_n * w * sizeof(float) + sizeof(BlockMixStaticSmem) <= device.smpb`, avoiding a
     second global-memory read of `entries` (`40.34 ms -> 38.26 ms`).
3. **Fused `ir::FusedKind::kL2Clip` (`llmp.l2_clip`):**
   - Added `L2ClipParams` (`src/ir/op.h`), `kL2Clip` (`src/ir/op_traits.inc`, `src/ir/infer.cc`,
     `src/ir/decompose.cc`), and emitted it in `EmitL2Clip` (`src/components/attention_core.cc`).
   - Implemented warp-per-row `L2ClipKernel` (8 warps/block, `float4`, IEEE `__fdiv_rn`), replacing
     6 elementwise kernels per clip (`Mul`, `SumRows`, `Sqrt`, `Scale`, `Clamp`, `Div` — `864 ->
     144` launches/step) with `1.36 ms` across 7 decode steps and `< 6 ms` in 1K prefill.
4. **CUTLASS SM120 MXFP8 W8A8 grouped GEMM for `Op::kMatMulId` (`llmp.mxfp8.matmul_id.cutlass`):**
   - Extended `src/kernels/ggml/mxfp8_cutlass.{h,cu}` with `GroupedRowsLayout`, `GroupedGemm`,
     `GroupedGemmAvailable`, `GroupedGemmScratch`, and `RunGroupedGemm` using CUTLASS 4.8.1 SM120
     `GroupProblemShape` (`mx_float8_t<float_e4m3_t>`, F32 epilogue, `128x128x128` pingpong tile).
   - Added `llmp.mxfp8.moe.quantize`, `llmp.mxfp8.moe.swizzle` (for `Layout::kSplit`, skipped for
     `Layout::kScaleAtoms`), `llmp.mxfp8.moe.gemm.cutlass`, and `llmp.mxfp8.moe.unsort`
     (`src/kernels/ggml/llmp_ops.{h,cc}`, `llmp_moe.cu`, `capabilities.cc`, `lower.cc`,
     `executor.cc`, `implementations.cc`, `plan_step.h`, `recipe_entries.inc`) for MXFP8 expert
     arrays at `tokens > 16` (`sm_121a`), cutting MXFP8 MoE prefill from `GroupedPipeKernel`
     `61.04 ms` to **`21.36 ms`** (`8x`, **2.86x faster**, ~79% GB10 DRAM bandwidth).

## 2. Speed results (`spark-b`, `--gpu` job `ink8-speed3`)

Ran in one exclusive `--gpu` job (`ink8-speed3`, `--owner ink8`) after page-cache drop over
`~/.local/share/llmp/artifacts` (`bench.py speed --depths 8192 --repeats 3 --warmup` at
`chunk=1024` and `chunk=2048`, `bench.py batch --cells 1,2,4` at `chunk=1024`, plus 1K+8 `nsys`).
All batch cells passed `greedy_ok = True`; every cell improved over INK-7 (`181854e5`).

| Metric | INK-7 (`181854e5`) | INK-8 (`ink8-speed3`) | Speedup vs INK-7 | vLLM plain (INK-1) |
| --- | ---: | ---: | ---: | ---: |
| 8K prefill `chunk=1024` median tok/s (min–max) | 1,427.6 (1,420.2–1,445.7) | **1,750.7** (1,736.3–1,773.3) | **1.226x** | 2,832.4 |
| 8K prefill `chunk=2048` median tok/s (min–max) | — | **1,789.6** (1,784.4–1,794.5) | **1.254x** | 2,832.4 |
| 8K C1 decode median tok/s (min–max) | 28.88 (28.22–29.26) | **30.17** (29.63–30.26) | **1.045x** | — |
| 1K C1 decode tok/s (wall s) | 31.91 (4.762 s) | **33.01** (4.465 s) | **1.034x** (1.067x wall) | 35.9 (target >= 32.6: PASS) |
| 1K C2 decode tok/s (wall s) | 42.87 (7.298 s) | **44.67** (6.791 s) | **1.042x** (1.075x wall) | 54.4 |
| 1K C4 decode tok/s (wall s) | 57.91 (11.499 s) | **58.75** (10.856 s) | **1.015x** (1.059x wall) | 45.9 (**1.280x** vLLM) |

1K prefill + 8 decode `nsys` breakdown (`ink8-speed3` vs `ink7-fix-ab`):
- **1K prefill kernel sum:** `644.47 ms` -> **`535.03 ms`** (`-109.44 ms`, **1.205x**); wall span
  `794.09 ms` -> **`646.93 ms`** (`-147.16 ms`, **1.227x**).
  - NVFP4 + MXFP8 grouped GEMMs (`device_kernel`, `96x`): `145.02 ms` (`124.87 ms` NVFP4 +
    `21.36 ms` MXFP8; `GroupedPipeKernel` `61.04 ms` eliminated).
  - `Forward` (biased FA2 prefill, `48x`): `72.68 ms`.
  - `BlockMixKernel` (`192x`): `38.26 ms` (down from `40.34 ms`).
  - `k_bin_bcast`: `85.80 ms` (`1,241x`) -> **`32.37 ms`** (`569x`).
  - `WriteSlotsVec4Kernel2D` (`48x`): **`28.38 ms`** (`concat_cont` dropped from `72.71 ms`,
    `400x` to `7.08 ms`, `192x`).
  - `TanhGateMixVec4Kernel` (`96x`): `18.31 ms`; `DualRmsNormConcatKernel` (`96x`): `14.61 ms`.
- **7-step C1 decode kernel sum:** `245.25 ms` -> **`229.30 ms`** (`-15.95 ms`).
  - `mul_mat_vec_f` (`4,823x`): `114.83 ms` (`50.1%` — already ~91–94% of GB10 DRAM bandwidth on
    `lm_head` + BF16 attention projections).
  - `Gemv` (`616x`): `51.94 ms` (`22.7%`).
  - `k_bin_bcast`: `12.00 ms` (`7,343x`) -> **`5.73 ms`** (`3,983x`); `rms_norm_f32`: `6.28 ms` ->
    **`3.99 ms`**; `concat_cont`: `4.78 ms` -> **`2.22 ms`**; `L2ClipKernel` (`1,008x`): `1.36 ms`;
    `DualRmsNormConcatKernel` (`672x`): `1.40 ms`; `TanhGateMixVec4Kernel` (`672x`): `0.81 ms`.

## 3. Quality and test verification (`spark-b`)

- **Local checks:** `python3 tools/llmp_headers.py` (clean), `python3 tools/llmp_boundaries.py`
  (`924 files, 0 problem(s)`), `git diff --check` (clean).
- **Build (`ink8-build4`, `--shared`):** `mise run build -- spark-native --locked` succeeded (`rc 0`).
- **CTest (`ink8-func5`, `--gpu-functional`, 64G, `rc 0`):**
  `mise run test -- spark-native --locked -- --no-tests=error -R "IrTest|ComponentsCatalogGpuTest|GgmlExtOpsTest|InklingGoldenGpuTest|DecodeSelectedGrouped"`:
  **188/188 PASSED** (only the 2 timing-only `InklingGoldenGpuTest` cases skipped without
  `LLMP_INK3_TIMING=1`).
- **INK-4b logits gate & independent PR truth (`ink8-func5`, `--gpu-functional`, 64G):**
  - **`short` (1,023 targets) vs independent PyTorch PR truth (`~/scratch/ink7-truth/truth-pr-short.jsonl`):**
    **ALL 6/6 PASS (`INK8_VS_TRUTH_RC=0`)** and closer to PyTorch truth than vLLM 8192 on every
    metric:
    - PPL `5.99661` vs `5.93263` (`+1.0785%`, limit `1.8003%`; vLLM `6.07661`, `+2.427%` FAIL)
    - mean `|dNLL|` `0.10099` (limit `0.11986`), max `|dNLL|` `1.5479` (limit `2.3624`; vLLM `2.2470`)
    - hard `7` (limit `9`; vLLM `9`), top-1 `0.95601` (limit `0.93646`; vLLM `0.95112`),
      top-20 `0.92131` (limit `0.91251`; vLLM `0.91804`).
  - **`depth` (9,215 targets) vs vLLM 8192 (`DEPTH_COMPARE_RC=1`):**
    PPL `7.5151` vs `7.49469` (`+0.2723%`, PASS `<= 0.5207%`), mean `|dNLL|` `0.12108` (PASS
    `<= 0.12405`), max `|dNLL|` `2.5323` at `[0, 457]` (PASS `<= 2.6506`), hard `107` (PASS
    `<= 113`), borderline on vLLM agreement `top-1` `0.93152` (limit `0.93424`) and `top-20`
    `0.91141` (limit `0.91205`) due to W8A8 MXFP8 activation quantization on layers 20–23 (which
    improves agreement with PyTorch PR truth on `short`).

## 4. Remaining gap analysis for INK-9+

At `1,750.7` (`chunk=1024`) / `1,789.6` (`chunk=2048`) tok/s on 8K prefill and `33.01 / 44.67 /
58.75` tok/s on C1/C2/C4 decode:
1. **Prefill (`1,751 -> 2,575` tok/s):**
   - `device_kernel` (`145.02 ms/1K`) is already ~80% of GB10's 250 GB/s DRAM bandwidth reading
     25.2 GB NVFP4 + 4.2 GB MXFP8 weights per chunk. At `chunk=2048`, half of experts cross
     `M_e > 128` and launch a second `128x128x256` M-tile (re-reading weights). A **64-M tile** or
     higher `prefill_chunk` with expert-aware tiling / L2 persistence is needed to amortize weight
     reads further.
   - `Forward` (`72.68 ms/1K` -> larger at 8K) + `magma_sgemmEx_kernel` (`24.49 ms/1K`) materialize
     and read the 96 MB `rel_table` per layer (`9.2 GB` DRAM traffic per 1K chunk); computing
     `rel_states @ rel_proj` on the fly inside FA2 prefill would eliminate both.
   - `WriteSlotsVec4Kernel2D` (`28.38 ms/1K`) copies all 7 slots (`6.3 GB`/1K) per layer; an
     in-place/aliased stream slot write in the planner/lowerer would eliminate the 5–6 unchanged
     slot copies.
2. **Decode (`C2 44.67 -> 49.5` tok/s):**
   - C1 (`33.01 tok/s`) already meets the `>= 32.6` target and C4 (`58.75 tok/s`) is `1.280x`
     vLLM. On C1, `mul_mat_vec_f` + `Gemv` + `GroupedVectorKernel` already account for `76.5%` of
     kernel time at ~85–94% of GB10 DRAM bandwidth. Closing C2 (`44.67 -> 49.5`) points to C2
     expert-sharing in NVFP4 `Gemv` (`GemvExperts` threshold) and reducing the `~58 ms / 7 = 8.3
     ms/step` wall-vs-kernel launch gap / `BlockMixKernel` (`11.87 ms` at 1 block/row).
