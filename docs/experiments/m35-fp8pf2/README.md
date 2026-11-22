<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# FP8-PREFILL: Qwen3.8-27B FP8 8K prefill gate (M3.5, 2026-11-22)

Closes the remaining ~2.9% gap on `qwen3.8-27b-fp8` 8K prefill (0.883x to
**0.931x** of vLLM v0.33.0, **1.053x** of `main`), unblocking approval of
`qwen3.8-27b-fp8` (which already passed quality in NV4-REGATE). Every change is
cross-model, shared in `src/ir/`, `src/planner/`, and `src/kernels/decode/`, and
**bit-identical** to `main`.

## Changes

1. **XM1 review follow-up (`SharedRowsMatch`, `src/planner/pattern.cc`):**
   Removed the over-broad `MeasuredIncumbent` guard in `SharedRowsMatch` so
   `shared_fp8_inputs` / `shared_fp4_inputs` accept sharing when a measured rank
   selects `fp8_gemm` / `fp4_gemm` itself (`a.capability->splits == b.name`),
   while still refusing when another implementation is first.
2. **Fused RMSNorm + FP8 input preparation (`rms_norm_prepare_fp8`):**
   Added `ir::FusedKind::kRmsNormPrepareFp8` (`NormPrepareParams`),
   `fp8::RmsNormQuantize` (`src/kernels/decode/fp8_glu.cu`, matching GGML
   `rms_norm_f32` reduction order and `QuantizeKernel` bit-for-bit),
   `RmsNormFp8PrepareSelectedSource` (`src/kernels/decode/selected_fp8_rows.cc`),
   2-output lowering in `src/kernels/ggml/lower.cc` (`MakeSelected`), and
   round-3 planner pattern `rms_norm_prepare_fp8`.
   - **1-output mode (`emit_norm = false`):** elides the F32 norm output when
     only `prepare_fp8_rows` and `prepared_fp8_product` read it (e.g. pre-MLP
     and full-attention pre-norms), cutting DRAM traffic from 273 MB to 105 MB
     per 4,096 × 5,120 call.
   - **2-output mode (`emit_norm = true`):** emits both prepared FP8 payload and
     F32 normed rows in one launch when non-FP8 readers also consume the norm
     (e.g. GDN `in_proj_a`/`in_proj_b`), eliminating `QuantizeKernel`'s 84 MB
     F32 read.
3. **Gated output projection (`sigmoid(gate) * up`) into `fp8_glu_gemm`:**
   Added `ir::GluKind::kSigmoidMul` / `fp8::GluForm::kSigmoidMul` (decomposing
   back to `Mul(up, Unary(gate, kSigmoid))` in `DecomposeGluMatMul`) and
   extended `GluProductMatch` to fold `Mul(up, Unary(gate, kSigmoid))` (+
   optional residual add) into `fused.glu_mul_mat` (`llmp.decode.fp8_glu_gemm`),
   eliminating separate `sigmoid`, `mul`, and `QuantizeKernel` launches before
   full-attention `o_proj`.
4. **Tests:**
   - Added direct `Fp8RowsPrepareSelectedSource` `Lower`/`Launch`/`Bind`/`Run`
     + refusal GPU test in `tests/unit/fp8_shared_gpu_test.cc` (XM1 follow-up).
   - Added end-to-end byte-identical (`memcmp == 0`) GPU test covering both
     1-output and 2-output `rms_norm_prepare_fp8` and `sigmoid_mul` into
     `fp8_glu_gemm` at 33 and 1,024 rows in `tests/unit/fp8_shared_gpu_test.cc`.
   - Added IR, measured-incumbent, `rms_norm_prepare_fp8`, and `sigmoid_mul`
     planner tests in `tests/unit/ir_test.cc` and `tests/unit/planner_test.cc`.

## Verification (`spark`, `spark-native`)

- `python3 tools/llmp_boundaries.py`: 0 problems.
- `fp8pf-test-cpu2` (`--shared`, `spark`): `ir_test` 68/68, `planner_test`
  150/150, `decode_selected_products_test` 26/26.
- `fp8pf-test-gpu2` (`--gpu-functional --mem 8G`, `spark`): `fp8_glu_gpu_test`
  6/6, `fp8_shared_gpu_test` 3/3 (all byte-identical `memcmp == 0`).

## Speed gate (`spark`, `--gpu`, `fp8pf-gate3` + `fp8pf-gate3-r3`)

Qwen3.8-27B FP8 (`d79f7cffd301f8e54cdfa44f16bc9e1a03abd84e47abe5899c75bde4da96c744`),
3 rotating rounds of `new` (this tree), `main` (refbuild `df1cb944ffa55e29`,
commit `af40717b3a60`), and `vLLM v0.33.0` (`gate.sh`, F10a's `speed.sh` flags,
page cache dropped per arm; 8K cell 3 repeats after warm-up = 9 values; C1/C2/C4
= 3 values; `greedy_ok: true` on all cells). Raw aggregates in
[summary.json](summary.json).

| Cell | `new` median (min–max) | `main` median (min–max) | `vLLM v0.33.0` median (min–max) | `new / main` | `new / vLLM` | D-085 (`>= 0.909`) |
| --- | --- | --- | --- | --- | --- | --- |
| 8K prefill tok/s | 2,048.87 (1,429.34–2,064.91) | 1,946.27 (1,935.37–1,951.24) | 2,200.05 (2,188.10–2,210.89) | **1.0527** | **0.9313** | **PASS** |
| 8K decode tok/s | 7.87 (7.73–8.87) | 7.85 (7.82–7.89) | 7.70 (7.69–7.72) | 1.0025 | **1.0216** | **PASS** |
| C1 decode tok/s | 8.00 (7.97–8.04) | 7.99 (7.97–8.00) | 7.81 (7.79–7.82) | 1.0017 | **1.0252** | **PASS** |
| C2 decode tok/s | 15.76 (15.74–15.80) | 15.73 (15.67–15.79) | 15.69 (15.69–15.73) | 1.0016 | **1.0042** | **PASS** |
| C4 decode tok/s | 27.83 (27.71–27.88) | 27.83 (27.83–27.85) | 30.29 (30.29–30.40) | 0.9998 | **0.9186** | **PASS** |

## Quality & Approval Readiness

- Both `rms_norm_prepare_fp8` and `sigmoid_mul` into `fp8_glu_gemm` are
  **bit-identical** to `main` (`memcmp == 0` in `fp8_shared_gpu_test`).
- NV4-REGATE's multi-geometry quality pass on `qwen3.8-27b-fp8` holds unchanged.
- All five speed cells now meet D-085 (`>= 0.909x` of vLLM v0.33.0, with 8K
  prefill at **0.9313x** and C4 at **0.9186x**). `qwen3.8-27b-fp8` is ready for
  approval once reviewed and merged.
