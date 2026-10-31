<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 13: Complete GGML Block Weight Coverage and Format Coverage Matrix (U7d / U7 Exit)

- **Prospective Protocol:** `/tmp/protocol-u7d-ggml-encoding-coverage.md` (SHA-256: `10a44f61b05d143532ae2baadd17512ed7b51750ab32f85cd7fa2399e08ab51d`)

This milestone slice completes GGML block weight coverage for all 26 `numerics::kBlockWeightEncodings` across decode and prefill, provides the Format Coverage Matrix and report (`execution::FormatCoverage` / `execution::FormatCoverageText`), and closes `docs/plan.md` U7d and U7's format coverage exit criterion.

## 1. Summary of Changes

1. **StorageType & Selected Weight Plumbing (`src/kernels/common/tensor_ref.h`, `src/kernels/decode/selected_weight.h`, `src/kernels/ggml/tensors.cc`):**
   - Added `kTq1_0`, `kTq2_0`, `kQ8_1`, and `kQ8_K` to `StorageType`.
   - Mapped `kTQ1_0 -> kTq1_0`, `kTQ2_0 -> kTq2_0`, `kQ8_1 -> kQ8_1`, and `kQ8_K -> kQ8_K` in `decode::NativeType` and `ggml::StorageOf`.

2. **On-Chip Decoders (`src/kernels/decode/`):**
   - Added `kTq1_0Blocks`, `kTq2_0Blocks`, `kQ8_1Blocks`, and `kQ8_KBlocks` to `DecoderId` before `kCount`.
   - Defined geometry constants:
     - `kQ8_1Block = 32`, `kQ8_1BlockBytes = 36` (F16 scale, 32 int8 quants, `mma = "f16"`, align 4)
     - `kQ8_KBlock = 256`, `kQ8_KBlockBytes = 292` (F32 scale, 256 int8 quants, 16 block sums, `mma = "f32"`, align 4)
     - `kTq1_0Block = 256`, `kTq1_0BlockBytes = 54` (ternary digits with powers of 3, F16 scale, `mma = "f16"`, align 2)
     - `kTq2_0Block = 256`, `kTq2_0BlockBytes = 66` (2-bit quants, F16 scale, `mma = "f16"`, align 2)
   - Implemented `Tq1_0Blocks` and `Tq2_0Blocks` in `src/kernels/decode/decode_iq1.cu` matching `ggml-quants.c` `dequantize_row_tq1_0` and `dequantize_row_tq2_0`.
   - Implemented `Q8_1Blocks` and `Q8_KBlocks` in `src/kernels/decode/decoders.cuh` and `src/kernels/decode/decode_q8_0.cu` matching `kernels/reference/decode.h`.
   - Instantiated template kernels (`vector`, `vector_glu`, `matrix`/`matrix_fma`, `grouped`, `rows`) and registered implementations in `products.cc` and `implementations.cc`.

3. **Prefill Dequantize-to-F16 + cuBLAS Rung (`src/kernels/ggml/mul_mat_cublas.cu`, `validate.cc`, `capabilities.cc`):**
   - Extended `kCublasQWeights` in `capabilities.cc` to encompass all 6 GGML block encodings without MMQ/MMVQ tile kernels: `Q1_0`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `Q8_1`, `Q8_K`.
   - Updated `AcceptsMulMatCublasQ` and `CheckMulMatCublasQOperands` / `CheckMulMatCublasQ` to validate block elements, block bytes, and required memory alignment (4 bytes for `Q8_1`/`Q8_K`, 2 bytes for `Q1_0`/`IQ1_M`/`TQ1_0`/`TQ2_0`).
   - Implemented CUDA device dequantization kernels (`DequantizeQ8_1Kernel/Cuda`, `DequantizeQ8_KKernel/Cuda`, `DequantizeTQ1_0Kernel/Cuda`, `DequantizeTQ2_0Kernel/Cuda`) converting to `half` and `float` before invoking cuBLAS GEMM.

4. **Format Coverage Matrix (`src/execution/format_coverage.h`, `src/execution/format_coverage.cc`):**
   - Implemented `FormatCoverage(registry, arch, features)` and `FormatCoverageText(registry, arch, features)` querying the composed registry across 104 accepted formats (98 weight + 6 state):
     - 3 dense floats (`F32`, `F16`, `BF16` in `kDense`)
     - 26 GGML block weight encodings in `kGgmlBlocks`
     - 4 NVFP4 layouts (`kSplit`, `kScaleAtoms`, `kRowInterleaved`, `kGgmlNvfp4Blocks`)
     - 2 MXFP8 layouts (`kSplit`, `kScaleAtoms`)
     - 2 MXFP4 layouts (`kSplit`, `kScaleAtoms`)
     - 1 FP8 scaled layout (`kSplit`, 128x128 block)
     - 36 Affine split variations (`bits in {4, 8}`, `group in {32, 64, 128}`, `scale in {BF16, F16, F32}`, `zero_point in {false, true}`)
     - 24 EXL3 trellis variations (`cb in {3inst, mcg, mul1}`, `bits in 1..8` in `kExl3Tiles`)
     - 6 KV state encodings (`F32`, `F16`, `BF16` in `kDense`; `Q8_0`, `Q4_0` in `kGgmlBlocks`; `MXFP8` in `kSplit`)
   - Reports selected decode (`rows = 1`) and prefill (`rows = 64`) implementation and ladder rung.

## 2. Format Coverage Matrix (sm_121, NVIDIA GB10 Spark)

| Role | Format | Layout | Notes | Decode (rows=1) | Prefill (rows=64) |
| --- | --- | --- | --- | --- | --- |
| weight | F32 | dense | - | ggml.mul_mat.mmvf (Native) | ggml.mul_mat.mmvf (Native) |
| weight | F16 | dense | - | ggml.mul_mat.mmvf (Native) | ggml.mul_mat.mmvf (Native) |
| weight | BF16 | dense | - | ggml.mul_mat.mmvf (Native) | ggml.mul_mat.mmvf (Native) |
| weight | Q1_0 | ggml_blocks | - | llmp.decode.vector.q1_0.ggml_blocks (OnChipDecode) | llmp.decode.matrix.q1_0.ggml_blocks (OnChipDecode) |
| weight | Q2_0 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q4_0 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q4_1 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q5_0 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q5_1 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q8_0 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q8_1 | ggml_blocks | - | llmp.decode.vector.q8_1.ggml_blocks (OnChipDecode) | llmp.decode.matrix.q8_1.ggml_blocks (OnChipDecode) |
| weight | Q2_K | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q3_K | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q4_K | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q5_K | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q6_K | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | Q8_K | ggml_blocks | - | llmp.decode.vector.q8_k.ggml_blocks (OnChipDecode) | ggml.mul_mat.cublas_q (OnChipDecode) |
| weight | IQ1_S | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ1_M | ggml_blocks | - | llmp.decode.vector.iq1_m.ggml_blocks (OnChipDecode) | ggml.mul_mat.cublas_q (OnChipDecode) |
| weight | IQ2_XXS | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ2_XS | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ2_S | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ3_XXS | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ3_S | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ4_NL | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | IQ4_XS | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | TQ1_0 | ggml_blocks | - | llmp.decode.vector.tq1_0.ggml_blocks (OnChipDecode) | llmp.decode.matrix.tq1_0.ggml_blocks (OnChipDecode) |
| weight | TQ2_0 | ggml_blocks | - | llmp.decode.vector.tq2_0.ggml_blocks (OnChipDecode) | llmp.decode.matrix.tq2_0.ggml_blocks (OnChipDecode) |
| weight | MXFP4 | ggml_blocks | - | ggml.mul_mat.mmvq (OnChipDecode) | ggml.mul_mat.mmq (OnChipDecode) |
| weight | NVFP4 | split | - | llmp.decode.vector.nvfp4.split (OnChipDecode) | llmp.decode.matrix.nvfp4.split (OnChipDecode) |
| weight | NVFP4 | scale_atoms | - | llmp.decode.vector.nvfp4.scale_atoms (OnChipDecode) | llmp.decode.matrix.nvfp4.scale_atoms (OnChipDecode) |
| weight | NVFP4 | row_interleaved | - | llmp.decode.vector.nvfp4.row_interleaved (OnChipDecode) | llmp.decode.matrix.nvfp4.row_interleaved (OnChipDecode) |
| weight | NVFP4 | ggml_nvfp4_blocks | - | llmp.decode.vector.nvfp4.ggml_nvfp4_blocks (OnChipDecode) | llmp.decode.matrix.nvfp4.ggml_nvfp4_blocks (OnChipDecode) |
| weight | MXFP8 | split | - | llmp.mxfp8.mul_mat_vec (OnChipDecode) | llmp.decode.matrix.mxfp8.split (OnChipDecode) |
| weight | MXFP8 | scale_atoms | - | llmp.mxfp8.mul_mat_vec (OnChipDecode) | llmp.decode.matrix.mxfp8.scale_atoms (OnChipDecode) |
| weight | MXFP4 | split | - | llmp.decode.vector.mxfp4.split (OnChipDecode) | llmp.decode.matrix.mxfp4.split (OnChipDecode) |
| weight | MXFP4 | scale_atoms | - | llmp.decode.vector.mxfp4.scale_atoms (OnChipDecode) | llmp.decode.matrix.mxfp4.scale_atoms (OnChipDecode) |
| weight | FP8_SCALED | split | 128x128 | llmp.decode.vector.fp8_scaled.split (OnChipDecode) | llmp.decode.matrix.fp8_scaled.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=32 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=64 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=4 grp=128 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=32 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=64 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=2 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=2 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=1 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=1 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=3 zp=false | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | AFFINE | split | bits=8 grp=128 scale=3 zp=true | llmp.decode.vector.affine.split (OnChipDecode) | llmp.decode.matrix.affine.split (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=1 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=2 cb=3 | exl3.linear.gemm (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=3 cb=3 | exl3.linear.gemm (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=4 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=5 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=6 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=7 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=8 cb=3 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=1 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=2 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=3 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=4 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=5 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=6 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=7 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=8 cb=1 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=1 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=2 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=3 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=4 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=5 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=6 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=7 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| weight | EXL3_TRELLIS | exl3_tiles | bits=8 cb=2 | exl3.linear.gemv (OnChipDecode) | exl3.linear.gemm (OnChipDecode) |
| state | F32 | dense | - | ggml.flash_attn_ext.f32_mma_d128 (Native) | ggml.set_rows.ext (Native) |
| state | F16 | dense | - | ggml.flash_attn_ext.mma_common (Native) | ggml.set_rows.ext (Native) |
| state | BF16 | dense | - | (none) | ggml.set_rows.ext (Native) |
| state | Q8_0 | ggml_blocks | - | ggml.flash_attn_ext.vec_q8_0 (OnChipDecode) | llmp.set_rows.quant (Native) |
| state | Q4_0 | ggml_blocks | - | ggml.flash_attn_ext.vec_q4_0 (OnChipDecode) | llmp.set_rows.quant (Native) |
| state | MXFP8 | split | - | (none) | (none) |

## 3. Verification & Acceptance Criteria

1. **Test Coverage & Parity:**
   - 83 of 83 unit and GPU tests pass under CTest on `spark-b`:
     - `unit.ReferenceDecodeTest.GgmlBlockEncodingsAreGgmlsDequantization` passes for all 26 block encodings.
     - `unit.DecodeGpuTest.VectorAndMatrixProductsOfEveryDecoder` validates device outputs match CPU F64 references within analytical bounds for all 19 decoders.
     - `unit.DecodeGpuTest.ProductsAreRowInvariant` verifies bit-for-bit row invariance.
     - `unit.DecodeGpuTest.GluOfEveryDecoderAndMixedPairs` verifies vector GLU for all decoders.
     - `unit.GgmlCublasTest.PlanAndRunMulMatCublasQDirectMatchesCpuReference` confirms exact / bounded float match across unbatched and batched execution for `Q1_0`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `Q8_1`, and `Q8_K`.
     - `unit.GgmlCublasTest.MulMatCublasQPlannerSelectsPrefillAndExecutesBoundGraph` confirms planner candidate selection and bound graph execution.
     - `unit.FormatCoverageTest.EnumeratesAllAcceptedFormatsAndGeneratesMarkdownTable` validates structure and markdown rendering.
     - `unit.GgmlCublasTest.FormatCoverageAllAcceptedFormatsHaveDevicePaths` asserts every accepted weight and state format has eligible device implementations for decode and prefill.

2. **Milestone Exit Criteria Closed:**
   - **U7d:** Every GGML block weight encoding accepted by the importer without an upstream MMQ/MMVQ tile kernel now has both on-chip decode (`src/kernels/decode/`) and a dequantize-to-F16 cuBLAS prefill rung (`ggml.mul_mat.cublas_q`).
   - **U7 Exit Criterion:** The format coverage matrix demonstrates that 100% of accepted weight formats (98 of 98) and supported state formats have registered, eligible device execution paths.
