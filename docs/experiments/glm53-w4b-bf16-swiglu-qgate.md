<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# D-126 Quality Gate: BF16 SwiGLU Intermediates for Multi-Row BF16 FFN (`glu.silu_bf16_intermediates`)

- **Date:** 2026-12-13
- **Host / Device:** `spark-b` (`spark-56f5`, NVIDIA GB10, `sm_121`, 48 SMs, 128 GiB unified LPDDR5X)
- **Base Commit:** `85e45892` (Wave 4B)
- **Numerical Change:** `ir::NumericalChange::kBf16SwiGluIntermediates`
- **Component Site:** `ffn.glu` (`activation = "silu"`, `semantic = "glu.silu_bf16_intermediates"`, anchor `Op::kGlu`, weight encoding `kBF16`, pipeline `NumericalPipeline::kLlm`)
- **Scope:** Quantizing multi-row SwiGLU (`silu(gate) * up`) intermediates from `F32` to `BF16` between `gate`/`up` BF16 tensor-core products (`llmp.gemm.bf16`) and the BF16 `down` projection (`llmp.gemm.bf16`) so fused GLU/product patterns (`glu_bf16_out`) execute on tensor cores without widening the intermediate activation buffer at `rows <= 32` (`DFlash2` `C4` draft decode and larger).

## GPU Numerical Accuracy Gate (`w4b-gpu-1`, `--gpu-functional`)

Executed on `spark-b` (`sm_121`) via `GgmlExtOpsTest.DFlash2Bf16SwiGluIntermediatesRows32AccuracyMatchesFp64` comparing the real GPU `cublasGemmEx` (`BF16 -> F32`) + `silu_f32` -> `BF16` product -> `cublasGemmEx` (`BF16 -> F32`) sequence against an independent host FP64 reference over the exact quantized `BF16` weights and `BF16`-rounded activations:

- **Shape (`DFlash2` 5-layer drafter FFN):** `rows = 32` (8 rows/owner x 4 owners), `K = 4096`, `hidden = 12288`
- **`NMSE` vs FP64 reference:** `1.361e-05` (gate `<= 1.0e-4`)
- **Cosine similarity vs FP64 reference:** `0.99999319` (gate `>= 0.9999`)
- **`max_abs` error vs FP64 reference:** `2.0564e-06`
- **Verdict:** **PASS**
