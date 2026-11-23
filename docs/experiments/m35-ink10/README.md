<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# INK-10: Fused `llmp.short_conv`, BF16 norm/sigmoid fusion, GB10 M=2 BF16 MMVF & FA2 launch bounds (2026-11-22)

Slice INK-10 of the INK plan item (`docs/plan.md`), on `spark-b` over the published Inkling 2 Mini
artifact `f447ea0a4ef1d438321791104dee29948ffb7f0efc8d3517ba2bf4309f626257`
(`~/.local/share/llmp/artifacts`, 80/80 NVFP4 expert array entries carrying `fp4_inputs: true`,
F16 K/V, `context = 10240`, `max_slots = 4`, recipe default `prefill_chunk = 1024`).
vLLM plain baselines are from INK-1 (`../m35-ink/README.md`): 8K prefill `2,832.4` tok/s
(target `>= 2,575` tok/s), C1/C2/C4 `35.9 / 54.4 / 45.9` tok/s (targets `>= 32.6 / >= 49.5 / >= 41.7` tok/s).
INK-9 baselines (`7be5d61d`) are from `../m35-ink9/README.md`.

## 1. Changes (shared IR, components, and GGML CUDA; D-107)

1. **Fused `ir::FusedKind::kShortConv` (`llmp.short_conv`):**
   - Replaces the primitive multi-kernel short-convolution and dynamic K/V convolution sequences
     (`Transpose2dKernel`, `concat_cont`, `ssm_conv_long_token_f32`, `k_bin_bcast`, `scale_f32`,
     and per-lag dynamic-tap loops) with a single fused op carrying `1..7` equal-row owners,
     optional dynamic per-head coefficients, optional residual add, scale, and in-place history
     updates (`write_mask = 0x7F0`).
   - Added `ir::kShortConvOwnersMax = 7` and `ir::ShortConvParams` in `src/ir/op.h`, trait entry
     in `src/ir/op_traits.inc`, `ValidateShortConv` in `src/ir/infer.cc`, and
     `DecomposeShortConv` in `src/ir/decompose.cc`.
   - Emitted from `src/components/short_conv.cc` and `src/components/attention.cc` (`EmitKvConv`)
     when `1 <= owners <= 7`, non-verify, and equal rows across owners (preserving the primitive
     fallback for verify/commit and unequal mixed waves).
   - Implemented `ShortConv`, `CheckShortConv`, `RunShortConv` (`ShortConvDecodeKernel`
     single-launch multi-owner + in-place history update for `n <= 32`; `ShortConvPrefillKernel`
     time-tiled `kShortConvTileT = 16` + `ShortConvHistoryTailKernel` for `n > 32`),
     `AcceptsShortConv`, and lowering (`stores_[histories[o]] = t`) in
     `src/kernels/ggml/{plan_step.h,llmp_ops.h,llmp_ops.cc,llmp_ops.cu,capabilities.cc,lower.cc,recipe_entries.inc}`.
   - Collapses ~2,400 CUDA Graph nodes/step in C2 decode to 192 nodes (`C2 +3.03 tok/s`,
     `C4 +7.91 tok/s` from `kShortConv` alone in `ink10-speed1`) and cuts prefill conv work from
     ~45 ms/1K to ~14.4 ms/1K (~3.1x faster).
2. **Attention input-norm deduplication, non-adjacent `RmsNormMulBf16`, and `llmp.sigmoid_mul_bf16`:**
   - `src/components/attention.cc`: deduplicate `k_input` and `v_input` when `!d.kv_input_norms`
     and `k_src`/`v_src` match `norm_src` or each other, eliminating redundant norms on pass-0
     sliding visits.
   - `src/kernels/ggml/lower.cc`: extend `kRmsNormMulFused + kBf16Name` fusion in `EmitSchedule()`
     to scan forward within `same_context(i, j)` with an explicit `plan_.placement.offsets`
     physical-range non-overlap guard (`can_hoist`) over intervening steps `i+1..j-1`.
   - `src/kernels/ggml/{llmp_ops.h,validate_ext.cc,llmp_fused.cu,lower.cc,recipe_entries.inc}`:
     add `llmp.sigmoid_mul_bf16` (`SigmoidMulBf16Vec4Kernel` / `SigmoidMulBf16ScalarKernel`)
     fusing `ggml.unary(sigmoid) + ggml.mul + llmp.bf16`.
3. **GB10 (`sm_121`) 2-row BF16 MMVF selection (`src/kernels/ggml/capabilities.cc`):**
   - Enable `llmp.mul_mat.mmvf_rows` for `q.arch == 121 && q.rows == 2` on packed 256-aligned
     `k` shapes, lifting 1K C2 decode by `+1.74 tok/s` (`47.59 -> 49.33 tok/s` in `ink10-speed1`,
     `49.51 tok/s` in `ink10-speed2`) with zero C4 regression (`66.66 tok/s`).
4. **Fix `Forward<K128, true, true, 1>` `ptxas` 13.5 register-allocation collapse (`src/kernels/ggml/fa2_prefill_kernels.cu`):**
   - Changed `__launch_bounds__(KT::kNThreads, KT::Is_Q_in_regs ? 2 : 0)` to
     `__launch_bounds__(KT::kNThreads, KT::Is_Q_in_regs ? 2 : 1)`.
   - Under CUDA 13.5 (`nvcc 13.5.37`), `minBlocks = 0` caused `ptxas` to bail out on
     `Forward<K128, true, true, 1>` (`REG:40 STACK:3208`, `7.76 ms/launch` in `ink10-prof1`);
     `minBlocks = 1` restores `REG:255 STACK:8` (verified via `cuobjdump -res-usage` on `spark-b`).
   - Also tested a swapped-operand `128x64x256` CUTLASS SM120 NVFP4 grouped GEMM tile in
     `ink10-speed1`; it measured `40–80 ms` slower across `c1024/c2048/c4096` and was reverted.
5. **Unit and GPU tests:**
   - `tests/unit/ir_test.cc`: `WriteSlotsDualRmsNormConcatAndTanhGateMixContracts`.
   - `tests/unit/ggml_ext_ops_test.cc`: `ShortConvDecodePrefillDynamicAndSigmoidMulBf16MatchReference`.

## 2. Speed results (`spark-b`, `--gpu` job `ink10-speed2`)

Ran in one exclusive `--gpu` job (`ink10-speed2`, `--owner ink10`) after page-cache drop over
`~/.local/share/llmp/artifacts` (`bench.py speed --depths 8192 --repeats 3 --warmup` at
`chunk=1024`, `chunk=2048`, and `chunk=4096`; `bench.py batch --cells 1,2,4` at `chunk=1024`).
All batch cells passed `greedy_ok = true`.

| Metric | INK-9 (`ink9-speed8`) | INK-10 (`ink10-speed2`) | Speedup vs INK-9 | vLLM plain (INK-1) | Gate (0.909x vLLM) |
| --- | ---: | ---: | ---: | ---: | --- |
| 8K prefill `chunk=1024` median tok/s (min–max) | 2,188.9 (2,188.0–2,241.1) | **2,306.8** (2,300.1–2,361.1) | **1.054x** | 2,832.4 | — |
| 8K prefill `chunk=2048` median tok/s (min–max) | 2,263.1 (2,261.5–2,284.1) | **2,500.6** (2,490.2–2,527.9) | **1.105x** | 2,832.4 | — |
| 8K prefill `chunk=4096` median tok/s (min–max) | 2,295.3 (2,291.6–2,311.9) | **2,619.8** (2,604.0–2,629.8) | **1.141x** | 2,832.4 | **PASS** (`>= 2,575`, 0.925x) |
| 8K C1 decode median tok/s (min–max) | 30.10 (29.17–30.48) | **30.51** (29.90–30.53) | **1.014x** | — | **PASS** |
| 1K C1 decode tok/s (wall s) | 32.93 (4.382 s) | **33.44** (**4.290 s**) | **1.015x** (**1.021x** wall) | 35.9 | **PASS** (`>= 32.6`, 0.931x) |
| 1K C2 decode tok/s (wall s) | 44.56 (6.623 s) | **49.51** (**6.002 s**) | **1.111x** (**1.103x** wall) | 54.4 | **PASS** (`>= 49.5`, 0.910x) |
| 1K C4 decode tok/s (wall s) | 58.51 (10.515 s) | **66.66** (**9.355 s**) | **1.139x** (**1.124x** wall) | 45.9 | **PASS** (`>= 41.7`, **1.452x**) |

## 3. Quality and test verification

- **Workstation (`native` + `native-gpu`):**
  - `python3 tools/llmp_headers.py` (clean), `python3 tools/llmp_boundaries.py` (`940 files, 0 problem(s)`), `git diff --check` (clean).
  - `ctest --preset native`: 148/148 passed (`IrTest|PlannerTest|GgmlLowerTest|GgmlBf16VectorSelectionTest|ShortConv`), plus 74/74 re-verified after final `lower.cc`/`capabilities.cc`/`fa2_prefill_kernels.cu` edits.
  - `ctest --preset native-gpu`: 101/101 passed (`GgmlExtOpsTest|BiasedAttnGpuTest|ComponentsCatalogGpuTest`).
- **`spark-b` build & CTest (`ink10-bld8`, `--shared`, `rc 0`; `ink10-gate1`, `--gpu-functional`, 40G):**
  - `ctest --preset spark-native -R "IrTest|PlannerTest|GgmlExtOpsTest|BiasedAttnGpuTest|InklingGoldenGpuTest|ComponentsCatalogGpuTest|DecodeSelectedGrouped|GgmlBf16VectorSelectionTest"`:
    **201/201 PASSED** (100% passed out of 201).
- **INK-4b logits Q-gate (`ink10-qgate1`, `--gpu-functional`, 40G, `rc 0`):**
  - **`short` (1,023 targets) vs independent PyTorch PR truth (`~/scratch/ink7-truth/truth-pr-short.jsonl`):**
    **7/7 PASS (`INK10_VS_TRUTH_RC=0`)** — improved over INK-9 (6/7):
    - PPL `5.98713` vs `5.93263` (`+0.9187%`, PASS `<= 1.8003%`; vLLM `+2.427%`)
    - mean `|dNLL|` `0.09405` (PASS `<= 0.11986`; INK-9 `0.10288`)
    - max `|dNLL|` `2.2420` at `[0, 172]` (PASS `<= 2.3624`; INK-9 `2.9556`)
    - hard `6` (PASS `<= 9`; INK-9 `7`, vLLM `9`)
    - top-1 `0.95015` (PASS `>= 0.93646`), top-20 `0.91926` (PASS `>= 0.91251`).
  - **`depth` (9,215 targets) vs vLLM 8192 (`DEPTH_COMPARE_RC=1`):**
    Improved over INK-9 on PPL (`+0.3136%` PASS vs `+0.5496%`), mean `|dNLL|` (`0.12234` PASS vs
    `0.12418`), hard mismatches (`97` PASS vs `108`), top-1 (`0.93304` vs `0.93098`), and top-20
    (`0.91117` vs `0.91078`); `max |dNLL|` `3.1023` at `[0, 2282]` (limit `2.6506`).
