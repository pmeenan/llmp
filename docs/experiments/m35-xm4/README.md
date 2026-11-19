<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# XM4: glue fusion for block-FP8 prefill (M3.5, 2026-11-19)

Slice XM4 folds the two glue operations that sit around the FP8 product into
the product's own kernels. SwiGLU (and the other GLU forms) moves into the
FP8 input quantization, which never stores the GLU output. The residual add
moves into CUTLASS's epilogue. Bounds and the decision tree are in
`prereg.json`, written before the screen and the gate.

## Change

- **Patterns.** `glu_product` (`fused.glu_mul_mat`: w . glu(gate, up) [+ b])
  and `product_add` (`fused.mul_mat_add` for non-F16 weights) in the planner.
- **Modules.** `llmp.decode.fp8_glu_gemm` computes GGML's GLU formula inside
  the quantization (`fp8_glu.cu`, `GluQuantizeKernel`, all five GLU kinds).
  `llmp.decode.fp8_gemm_add` adds the residual in CUTLASS's epilogue
  (LinearCombination, alpha = beta = 1). Both keep `fp8_gemm`'s capability:
  sm_121a, declared W8A8, not row-invariant.
- **Numerics.** Bit-equal to the separate GGML GLU, `QuantizeKernel`, GEMM and
  GGML add: `Fp8GluTest.*` on the GB10 (job `xm4-ut2`, 157 of 157 passed, none
  skipped, including `DecodeGpuTest`, `DecodeSelectedProducts`,
  `PlannerPattern`). No quality gate is owed: F17's bounds are unchanged.

## Baseline census (main, Qwen3.8-27B FP8, 8,192-ID prefill, nsys, spark)

Busy 5,297 ms. Glue was 33.5%: fp8 quantize 581 ms (792 launches of
`QuantizeKernel`), GLU 469 ms (`unary_gated_op_kernel`), residual adds
279 ms (`k_bin_bcast<op_add>`), norms 220 ms. Products 2,665 ms.

## Operator screen (`screen.jsonl`; job `xm4-screen`, spark `--gpu`)

`llmp_decode_templates --case fp8_fused`: separate (GGML SwiGLU + fp8_gemm +
GGML add, or fp8_gemm + add) against fused, alternated, 64 reps x 7 batches,
six shapes (Qwen3.8-27B, MiMo-V2.6, DeepSeek V3 down_proj with GLU + add, and
o_proj with add), 32 to 8,192 rows. Every cell is bit-equal (relative RMS 0).
Separate / fused time, a cell counts as a win at >= 1.05x with disjoint
ranges:

| Shape (K, N) | 32 | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 27B down, GLU+add (17408, 5120) | 0.98 | 0.96 | 1.07 | 1.19 | 1.35 | 1.36 | 1.36 | 1.37 | 1.37 |
| MiMo shared down, GLU+add (2048, 4096) | 1.05 | 1.12 | 1.06 | 0.98 | **0.91** | 1.47 | 1.67 | 1.71 | 1.76 |
| DSV3 down, GLU+add (18432, 7168) | 0.98 | 0.97 | 1.04 | 1.17 | 1.33 | 1.28 | 1.31 | 1.33 | 1.32 |
| Qwen 27B o_proj, add (6144, 5120) | 0.98 | 0.97 | 0.96 | **0.90** | 1.15 | 1.23 | 1.23 | 1.24 | 1.26 |
| MiMo o_proj, add (8192, 4096) | 0.99 | 0.98 | 0.96 | 0.95 | 1.03 | 1.16 | 1.18 | 1.18 | 1.16 |
| DSV3 o_proj, add (16384, 7168) | 0.99 | 0.99 | 0.98 | 0.98 | 1.09 | 1.08 | 1.12 | 1.12 | 1.12 |

By the prereg rule the fused forms run from 1,024 rows
(`kFp8FusedMinRows`): at that count and above every shape of both forms is
at least 1.08x with disjoint ranges; below it some shapes are short of 1.05x
and two are slower than 1/1.05 (MiMo shared down at 512 rows, 0.91x; Qwen
o_proj at 256 rows, 0.90x). Below 1,024 rows the separate operations stay,
and `kFp8GemmMinRows` (32) still governs the plain GEMM.

## Gate (job `xm4-gate2`, spark `--gpu`; `docs/experiments/m35-fp8p/gate.sh`, `gate-summary.json`)

This tree against main's refbuild `8a7b9b5b199d182b` on the same import
(`d79f7cff...`) and vLLM v0.33.0, three rounds rotating the arm order, page
cache dropped per arm. (The prereg names a copy of `gate.sh` here; the FP8P
script ran unchanged from this worktree, where it selects this tree's
runtime.)

| Cell | XM4 | main | vLLM | XM4 / main | XM4 / vLLM |
| --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 1,644 (1,632-1,646) | 1,488 (1,487-1,489) | 2,199 (2,174-2,206) | **1.105** | 0.748 |
| C1 decode tok/s | 7.85 | 7.86 | 7.73 | 0.999 | 1.016 |
| C2 | 15.44 | 15.40 | 15.52 | 1.003 | 0.995 |
| C4 | 27.49 | 27.47 | 30.00 | 1.001 | 0.916 |

- **Speed-feature rule.** 1.105x main at 8K prefill with disjoint ranges
  (>= 1.05x): met. Prefill went from 5.49 s to 4.98 s.
- **Decode.** C1/C2/C4 are inside run-to-run ranges of main (decode plans
  keep their kernels).
- **Against vLLM.** 0.748; D-085's 0.909 line needs 4.11 s. XM4 alone does
  not reach it and no approval is proposed: XM1's shared quantization and the
  remaining gaps are still needed, and approval needs the full gate set.

## Census after (`census-q38-27b-fp8-xm4-prefill-8192`, same method)

Busy 4,865 ms (from 5,297, -8.2%):

| Class | main | XM4 |
| --- | --- | --- |
| Products | 2,665 ms | 2,795 ms (the epilogue's adds, +130) |
| Act quantize / convert | 581 ms (792 `QuantizeKernel`) | 387 ms (666 `QuantizeKernel` 333 + 54) |
| GLU | 469 ms (`unary_gated_op_kernel`) | 360 ms (126 `GluQuantizeKernel`, which also quantizes) |
| Residual add | 279 ms (350 `k_bin_bcast<op_add>`) | 0 on FP8 products (the class total, 43 ms, is the gated-delta `op_mul`) |
| Norm | 220 ms | 220 ms |

## Open

- **GGUF GLU into `quantize_mmq_q8_1`.** The same fold for the GGUF
  prefill path needs a GGML patch (third_party/patches); not done.
- **XM1's shared quantization.** One quantization per input (q/k/v, qkv/z,
  gate/up) is still repeated per product: 666 launches here.
- **Stateless `product_add` for FP8.** A unit test that runs the FP8
  `product_add` form through the registry without the GLU, with several
  plans in a row, is not yet written (the fused-pair test and the
  operator-level `FusedGemmsAreTheSeparateOperations` cover the arithmetic).
- **Remaining prefill gap.** Products (2,795 ms), GDN (556 ms), attention
  (318 ms) and the remaining quantization (387 ms) are what is left of
  4.98 s against vLLM's 4.11 s.
