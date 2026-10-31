<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Spike 30: AWQ, GPTQ, and compressed-tensors Native Importer Support (`m35-awq-gptq-compressed-tensors-import`)

This experiment implements native import normalization and route-streaming unpacking for AWQ, GPTQ, and `compressed-tensors` (`nvfp4-pack-quantized` and `pack-quantized`) checkpoints in `src/import/`.

## Prospective Protocol

Prospective protocol `/tmp/protocol-m35-awq-gptq-compressed-tensors-import.md`
(SHA-256 `3621f6e9995c54c1f712f202bb8a1bed7b50d413f1014256252413062eecaca8`)
governed the implementation and verification criteria.

## Implementation Details

1. **Transforms (`src/import/transforms.h`, `src/import/transforms.cc`)**:
   - Added `ScalarFold::kReciprocal` to compute reciprocal scale factors ($1.0 / v$) for global scales (e.g. `weight_global_scale` in `nvfp4-pack-quantized`), validating finite non-zero inputs and outputs.
   - Updated `HeadPermutationPlan::Make` to allow zero-point formats (`format.params.zero_point`), verifying that row-major column cuts do not split packed zero-point bytes.

2. **Checkpoint Representation (`src/import/checkpoint.h`, `src/import/checkpoint.cc`)**:
   - Added `AffinePackKind` enum (`kAwqCodes`, `kAwqZeros`, `kGptqCodes`, `kRowPackedCodes`, `kGptqZeros`, `kTransposeScales`) and `AffinePackInfo` struct.
   - Extended `Tensor` with `scalar_fold` and `affine_pack`.
   - Updated `SourcePartBytes` to compute exact packed byte counts for all affine pack kinds and allow 4-byte scalar storage when `scalar_fold` is present.

3. **Route Planning & Execution (`src/import/route.h`, `src/import/route.cc`)**:
   - Added `PartRoutePlan::AffineUnpack` taking `AffinePackInfo` and optional `HeadPermutationPlan`.
   - Implemented streaming/buffered affine unpack execution in `PartRouteExecution`:
     - `kAwqCodes`: Unpacks AWQ order nibbles packed in U32 words along the K dimension using shift sequence `{0, 4, 1, 5, 2, 6, 3, 7} * 4` to canonical row-major 4-bit codes.
     - `kAwqZeros`: Unpacks AWQ zero-point nibbles packed in U32 words.
     - `kGptqCodes`: Unpacks GPTQ 4-bit or 8-bit codes packed in U32 words along the K dimension to canonical row-major codes.
     - `kRowPackedCodes`: Unpacks codes packed along the N dimension.
     - `kGptqZeros`: Unpacks GPTQ zero points, applying `+ 1` adjustment for GPTQ v1 representation (`zp_stored = zp - 1`).
     - `kTransposeScales`: Transposes scale matrices from `[K/group, N]` to canonical `[N, K/group]`.
     - Supports streaming row emission and full tensor buffering with `HeadPermutationCursor` run reordering.
     - Keeps execution state dynamically allocated (`std::unique_ptr<AffineUnpackExecution>`) to satisfy `sizeof(Copy) <= 256`.

4. **Quantization Recognition & Pairing (`src/import/readers/hf_quant.h`, `src/import/readers/hf_quant.cc`)**:
   - `hf_quant.h`: Added `kAwq`, `kGptq`, `kCompressedNvfp4`, `kCompressedPack` to `QuantScheme`, and captured `bits`, `group_size`, `zero_point`, `desc_act`, and `gptq_v2`.
   - `hf_quant.cc`:
     - Normalized `quant_method: "awq"` (`version: "gemm"`, 4-bit, zero-point enabled).
     - Normalized `quant_method: "gptq"` (4-bit and 8-bit, `desc_act: false`, optional static `g_idx`).
     - Normalized `quant_method: "compressed-tensors"`:
       - `format: "nvfp4-pack-quantized"`: pairs `weight_packed`, `weight_scale`, and `weight_global_scale`, setting `ScalarFold::kReciprocal` on the global scale.
       - `format: "pack-quantized"`: pairs packed weights, scales, and zero points.
     - Configured canonical `Encoding::kAffine` and `Layout::kSplit` target formats, target shapes `[N, K]`, and attached `AffinePackInfo` to packed weight, scale, and zero-point tensors.
     - Skipped tensor refusal for packed components (`.weight_packed`, `.weight_global_scale`, `.qweight`, `.scales`, `.qzeros`, `.weight_zero_point`, `.g_idx`, `g_idx`).

5. **Normalization & Group Assembly (`src/import/normalize.cc`, `src/import/indexed_parts.cc`)**:
   - Fixed `SourceDescriptor` for `PartRole::kZeros` (`Encoding::kU8` physical encoding with `expected.ne[0] = ((expected.ne[0] / group) * bits + 7) / 8`).
   - Allowed matching `physical_bytes == part->bytes` when `tensor.csf || tensor.affine_pack`.
   - Recognized `.g_idx`, `g_idx`, `.nvfp4_csf_exceptions`, and `.mxfp4_csf_exceptions` as semantic tensors in `Assemble` and `Build` input validation.
   - Added validation in `Build` requiring `g_idx` to adhere to static group ordering (`g_idx[k] == k / group`), hashing static `g_idx` into `plan.semantic_`, and refusing non-static `g_idx` with `Rule::kUnsupported`.
   - Wired `t.affine_pack` to `PartRoutePlan::AffineUnpack` and `t.scalar_storage` to `PartRoutePlan::Fold` in `indexed_parts.cc`.

## Verification Evidence

All local test suites compiled and executed cleanly:

- `tests/unit/import_transforms_test.cc` (`transforms_test`):
  - Passed all 14 tests, verifying `ScalarFold::kReciprocal` with zero/infinity/NaN validation and zero-point head permutation column cut boundaries.
- `tests/unit/import_route_test.cc` (`import_route_test`):
  - Passed all 16 tests, verifying end-to-end decode parity against `kernels::reference::DecodeRows` across AWQ (`kAwqCodes`, `kAwqZeros`, `kTransposeScales`), GPTQ 4-bit (v1 and v2), GPTQ 8-bit, and row-packed formats with permutations.
- `tests/unit/import_test.cc` (`import_test`):
  - Passed all 66 tests, verifying quantization pairing, config refusal gates, and static vs non-static `g_idx` validation on synthetic safetensors checkpoints.
