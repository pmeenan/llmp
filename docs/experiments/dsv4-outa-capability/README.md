<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Fused Output-A Shapes & Encodings and Multipart DecomposeInverseRopeGroupedMatMul

This U7a slice generalizes the fused DeepSeek output-A stage (`llmp.dsv4.outa`) from hardcoded model literals (`4096, 8192, 1024, 512, 64, 448`) to validated general shapes, arbitrary RoPE rotation spans, and 9 weight encodings (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`), while preserving the qualified `sm_121` (GB10) legacy `Q8_0` fast path and enabling direct reshaping of 2D row-addressable multipart weights in `DecomposeInverseRopeGroupedMatMul`.

## Design and Semantics

1. **Multipart Row-Addressable Decomposition (`src/ir/decompose.cc`):**
   - In `DecomposeInverseRopeGroupedMatMul`, 2D non-view weights satisfying `RowAddressable(w.format)` are permitted to reshape directly (`b.Reshape(d.s(0), S(per, o_rank, groups))`) without calling `d.Packed(d.s(0))` (which attempts `b.Cont` and fails on multipart weights with `UnitBytes == 0`).

2. **Parameter ABI and Shape Validation (`src/kernels/ggml/dsv4_outa.{h,cc}`, `llmp_ops.cc`):**
   - Extended `Dsv4OutAParams` to 36 bytes with `std::uint32_t dims = 64;` and `std::uint32_t offset = 448;`. Stored at `GGML_MAX_OP_PARAMS - sizeof(Dsv4OutAParams)` in `node->op_params`.
   - `Dsv4OutAWeightType` admits `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`.
   - `Dsv4OutAShape` validates positive dimensions, head divisibility (`per % head_dim == 0`, `heads == (per / head_dim) * groups`), tokens within `[kDsv4OutAMinRows, kDsv4OutAMaxRows]`, `dims > 0 && dims % 2 == 0 && dims <= head_dim`, `offset == head_dim - dims`, 64-bit byte limits, and 32-bit element/work bounds (`head_dim <= INT32_MAX`, `per <= INT32_MAX`, `o_rank * groups * padded_rows <= INT32_MAX`).
   - `Dsv4OutALegacyShape` and `Dsv4OutALegacy` identify exact legacy DeepSeek V4 Q8_0 geometries on GB10.

3. **Planner Capabilities & Lowering (`src/kernels/ggml/capabilities.cc`, `lower.cc`):**
   - Removed all hardcoded model literals from `AcceptsDsv4OutA`, `MakeDirect`, and `WrittenBytes`.
   - Admitted layouts: `Layout::kDense` for dense floats (`F32, F16, BF16`) and `Layout::kGgmlBlocks` with `per % 32 == 0` for quantized types.
   - `AcceptsDsv4OutA` invokes `Dsv4OutAShape` before evaluating products, preventing 64-bit integer overflow.
   - Legacy qualification is restricted to `w->encoding == Encoding::kQ8_0 && q.arch == 121 && Dsv4OutALegacyShape(...)`, requiring 16-byte alignment. Non-legacy shapes, non-Q8_0 encodings, and non-GB10 architectures require 4-byte alignment and fall back to the generic CUDA kernel.
   - `Lowering::MakeDirect` verifies `detail::Packed(w_outa)` and valid group divisibility before reshaping 2D weights into 3D.
   - `WrittenBytes` dynamically accounts for output elements: `t.ne(0) * Dsv4OutARows(t.ne(1)) * sizeof(float)`.

4. **CUDA Kernel Execution & Non-GB10 Fallback (`src/kernels/ggml/dsv4_outa.cu`):**
   - In `PlanDsv4OutA`, returns `kScratch` only when `Dsv4OutALegacy` holds and `Dsv4OutASupported(launch)` is true (GB10). For generic paths and non-GB10 architectures (e.g. `sm_86`), returns 0 scratch.
   - In `RunDsv4OutA`, dispatches the verbatim `PackOutA` + `ds4_product::OutA` launch for legacy GB10 Q8_0 execution.
   - For all other shapes, encodings, and architectures, launches `OutAGenericKernel<kType>`:
     - On-the-fly dequantization and block unpacking for all 9 admitted encodings.
     - Inverse YaRN / standard RoPE computation with exact floating-point correction factors.
     - Warp-level dot product reductions across `per` elements.
     - Clean zeroing of padding rows up to `Dsv4OutARows(tokens)`.

## Verification

- **Prospective Protocol:** Registered before implementation at `/tmp/protocol-u7a-outa.md`
  (SHA-256 `77a3ae84d4122a0a810fefed2e38ad86bcdcf46bca9d77744b74557618030204`).
- **Target Host:** `spark-b` (`spark-2959`, NVIDIA GB10 `sm_121`, driver 580.178.04, CUDA 13.4, AArch64 SDK `aarch64-8486b6bf58a61039`).
- **Verification Suites:**
  - `ir_test`: `InverseRopeGroupedMatMulDecomposesMultipartRowAddressableWeights` (NVFP4 split format decomposes into grouped product without `b.Cont`).
  - `planner_test`: `InverseRopeGroupedMatMulMatch` preserves match semantics.
  - `ggml_lower_dsv4_test`: `OutAAcceptsGeneralShapesAndWeightEncodings` testing capability acceptance across all 9 encodings, plus refusals on invalid geometry and odd dims.
  - `ggml_lower_dsv4_gpu_test`: full regression tests pass.
  - `dsv4_stages_test`: `OutAGenericShapesAndEncodingsMatchOracle` comparing GB10 GPU execution against an independent FP64 reference oracle across all 9 encodings, 64 and 67 rows, and both `extension == 0` and `extension > 0`.
  - **Results:** All 294 focused CPU and GPU unit tests pass with zero skips or failures.
