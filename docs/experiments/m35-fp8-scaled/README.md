<!-- SPDX-FileCopyrightText: 2026 llmpalooza contributors -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# M3.5 U7d — Block-Scaled FP8 E4M3 (`Encoding::kFp8Scaled`) On-Chip Decode Products

## Scope & Protocol

- **Date:** 2026-10-30
- **Prospective protocol:** `/tmp/protocol-u7d-fp8-scaled.md` (SHA-256 `d1ff39d5e6d21af7703746ca324aee018438d0d151fb9596861e228f9c81ccdf`)
- **Host:** `spark` (`spark-c4e2`, NVIDIA GB10 `sm_121`, Ubuntu 24.04.5, driver 580.178.04)
- **Goal:** Provide on-chip device coverage (`DecoderId::kFp8ScaledSplit`) for HuggingFace block-scaled FP8 E4M3FN checkpoints (`Encoding::kFp8Scaled`, `Layout::kSplit`) imported by U3b (`D-108`, `D-127`), covering `vector`, `vector_glu`, `matrix` (`m16n8k16` BF16 MMA), `matrix_fma`, `grouped`, and `rows` across resident, paged (`block_rows == 1`), and expert-array weights.

## Implementation Summary

- **`src/kernels/decode/operand.h` & `src/kernels/decode/products.cc`:** Added `DecoderId::kFp8ScaledSplit` (`"fp8_scaled.split"`, `kSegment = 16`, `mma = "bf16"`, 16-byte code alignment, 4-byte F32 scale alignment), packing `per_projection = n / stacked` into `op.rows_per_scale`, `block_rows` into `op.scale_row_bytes`, and `block_cols` into `op.pad` while preserving `sizeof(Operand) == 64`.
- **`src/kernels/decode/decoders.cuh` & `src/kernels/decode/decode_mxfp8.cu`:** Added `Fp8ScaledSplit::Load` using 64-bit pointer offset arithmetic and overflow-safe ceiling division for `[grid_cols, grid_rows, stacked]` scale indexing. Uses a single scale load per 16-element segment when `(block_cols & 15) == 0` and falls back to per-element scale indexing when `block_cols` is not a multiple of 16.
- **`src/kernels/decode/implementations.cc` & `src/kernels/ggml/lower.cc`:** Exposed `Encoding::kFp8Scaled` across `ProductsSelectedSource`, `GroupedSelectedSource`, `ResidentGroupedSelectedSource`, `RowsSelectedSource`, and `DecodeResidentSelectedSource`, and wired `Lowering::MakeLeaf`, `Lowering::MakeParts` (resident, row-paged `block_rows == 1`, and expert-array), and `Lowering::Bind` (`addresses.expert_part`).
- **`src/format/tensor_format.cc`:** Permitted `rank == 1` canonical shapes (`ne = {k, 1, 1, 1}`) for `kFp8Scaled` so single-row `[k, 1]` matrices verify cleanly in IR graphs.

## Verification & Results

### 1. Focused Unit & GPU Correctness (`spark`)

All focused CPU and GPU test suites pass without skips:
- `decode_test` (2/2)
- `grouped_binding_test` (8/8)
- `decode_selected_products_test` (13/13)
- `decode_selected_grouped_test` (12/12, including non-measuring `LowerStep` expert-part binding)
- `decode_selected_rows_test` (19/19, including resident `block_rows = 128` and row-paged `block_rows = 1` `LowerStep`)
- `decode_gpu_test` (26/26, including `128x128`, `1x128`, `64x64`, `stacked = 2`, partial row/column tail blocks, `block_cols = 24` non-segment-multiple fallback, grouped experts, and row gathers against `reference::DecodeRows`)

### 2. GB10 Sanity Throughput (`llmp_decode_templates --case fp8_scaled`, `block_rows = 128, block_cols = 128`, 7 batches × 64 reps)

| Shape (`K × N`) | Rows | `llmp.decode.vector.fp8_scaled.split` (µs) | `llmp.decode.matrix.fp8_scaled.split` (µs) | `llmp.decode.matrix_fma.fp8_scaled.split` (µs) | Effective BW / Compute (best) |
| --- | ---: | ---: | ---: | ---: | --- |
| `4096 × 4096` | 1 | 71.15 | 225.80 | 333.28 | 235.8 GB/s (`vector`) |
| `4096 × 4096` | 128 | — | 260.94 | 611.47 | 16.46 TFLOPS (`matrix`) |
| `4096 × 12288` | 1 | 217.72 | 471.05 | 626.50 | 231.2 GB/s (`vector`) |
| `4096 × 12288` | 128 | — | 941.19 | 1565.29 | 13.68 TFLOPS (`matrix`) |

## Review & Limitations

- Independent whole-change review and adversarial challenge (`0da28c1e-9a6e-491f-989a-d9a053ab4654`) identified and closed three edge cases prior to commit:
  1. 32-bit unsigned ceiling-division overflow in `Fp8ScaledSplit::Load` when `block_rows` or `block_cols` approaches `UINT32_MAX`.
  2. Row-paged (`slots > 0`, `block_rows == 1`) `kFp8Scaled` weight lowering in `Lowering::MakeParts`.
  3. Non-measuring `Lowering::Bind` `addresses.expert_part` lookup for `kFp8Scaled` expert arrays.
- Scope is operator and lowering coverage for `Encoding::kFp8Scaled` (`Layout::kSplit`); no end-to-end FP8 checkpoint quality or model-speed qualification is claimed here.
