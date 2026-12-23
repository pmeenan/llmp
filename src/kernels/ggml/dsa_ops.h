// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CUDA kernels for DSA sparse MQA + FP8 lightning indexer:
//   - Full affine LayerNorm (mean subtraction + variance + gamma + beta,
//     eps = 1e-6; NOT RMSNorm!)
//   - UE8M0 upward power-of-two FP8 (E4M3FN) quantization:
//       scale = 2^ceil(log2(max(amax, 1e-10) / 448.0))
//   - Packed `fp8_ds` KV store/decode (528 B/tok for D=256: 256 B K_e4m3 +
//     256 B V_e4m3 + 4 x F32 UE8M0 scales)
//   - Packed FP8 indexer K store (132 B/tok for idim=128: 128 B E4M3 + 4 B scale)
//   - 4-head (general `ih`) FP8 causal lightning indexer scoring
//   - Deterministic top-K selection (ties to lower cell, ascending cell order)
//   - Causal MQA (general `heads`, 1 KV head, `head_dim <= 512`, NoPE) over
//     packed `fp8_ds` KV cache cells, dense or indexed. Uncompressed BF16/F16
//     MTP KV uses standard graph IR attention kernels (not this launcher).

#ifndef LLMP_KERNELS_GGML_DSA_OPS_H_
#define LLMP_KERNELS_GGML_DSA_OPS_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace llmp::kernels::ggml {

// Full affine LayerNorm per row:
//   out = ((x - mean) / sqrt(var + eps)) * gamma + beta
// Shapes: x, out: F32 [width, rows]; gamma, beta: F32 [width] (nullable).
cudaError_t LaunchAffineLayerNorm(const float* x, const float* gamma, const float* beta, float* out,
                                  std::uint32_t width, std::uint32_t rows, float eps,
                                  cudaStream_t stream);

// Blockwise OCP E4M3FN quantization with UE8M0 upward power-of-two scales:
//   scale = 2^ceil(log2(max(amax, 1e-10) / 448.0))
// Shapes: x: F32 [block_size * num_blocks];
//         out_codes: U8 [block_size * num_blocks];
//         out_scales: F32 [num_blocks].
cudaError_t LaunchUe8m0QuantE4m3(const float* x, std::uint8_t* out_codes, float* out_scales,
                                 std::uint32_t block_size, std::uint32_t num_blocks,
                                 cudaStream_t stream);

// Quantizes and stores `rows` tokens of K and V (`[head_dim, rows]` each,
// 1 KV head) into packed `fp8_ds` cache cells:
//   [0, D):              K E4M3FN codes
//   [D, 2D):             V E4M3FN codes
//   [2D, 2D + 4*nblk):   F32 UE8M0 ceiling scales (nblk = 2D / 128)
// For D=256: 256 + 256 + 16 = 528 B/tok.
cudaError_t LaunchDsaKvStoreFp8Ds(const float* k, const float* v, std::uint8_t* kv_cache,
                                  std::uint32_t head_dim, std::uint32_t first_cell,
                                  std::uint32_t rows, cudaStream_t stream,
                                  const std::int64_t* cells = nullptr, std::uint64_t num_cells = 0);

// Quantizes and stores `rows` tokens of indexer K `[idim, rows]` into packed
// FP8 indexer cache cells: `[idim B E4M3FN | 4 B F32 UE8M0 scale]`.
// For idim=128: 132 B/tok.
cudaError_t LaunchDsaIndexerStoreFp8(const float* idx_k, std::uint8_t* idx_cache,
                                     std::uint32_t idim, std::uint32_t first_cell,
                                     std::uint32_t rows, cudaStream_t stream,
                                     const std::int64_t* cells = nullptr,
                                     std::uint64_t num_cells = 0);

// Computes causal FP8 lightning indexer scores:
//   score[t, c] = sum_h ((w[t, h] * sq[t, h]) / sqrt(idim * ih))
//                 * max(0, (Q_fp8[t, h] · K_fp8[c]) * sk[c])
// for c <= pos[t] (when `positions != nullptr`) or c <= first_cell + t (else -inf).
// Shapes:
//   q_codes:   U8  [idim, ih, rows]
//   q_scales:  F32 [ih, rows]
//   idx_cache: U8  [idx_cell_bytes, num_cells] (packed [idim E4M3 | F32 scale])
//   weights:   F32 [ih, rows]
//   scores:    F32 [num_cells, rows]
cudaError_t LaunchDsaIndexerScore(const std::uint8_t* q_codes, const float* q_scales,
                                  const std::uint8_t* idx_cache, const float* weights,
                                  float* scores, std::uint32_t idim, std::uint32_t ih,
                                  std::uint32_t num_cells, std::uint32_t first_cell,
                                  std::uint32_t rows, cudaStream_t stream,
                                  const std::int32_t* positions = nullptr);

// Deterministic top-K selection over causal scores `[num_cells, rows]`:
// keeps the `top_k` highest values (ties broken by lower cell index),
// writes selected indices in ascending cell order to `out_indices [top_k, rows]`.
cudaError_t LaunchDsaTopKSelect(const float* scores, std::int32_t* out_indices,
                                std::uint32_t num_cells, std::uint32_t top_k, std::uint32_t rows,
                                cudaStream_t stream);

// Causal MQA attention (`heads` Q / `kv_heads` KV, `head_dim`, NoPE,
// scale = 1 / sqrt(head_dim)) reading packed `fp8_ds` KV cache cells.
// If `selected_indices != nullptr`, attends only over the `top_k` cell indices
// per query row; otherwise attends densely over [0, pos[t]] (or [0, first_cell + t]).
cudaError_t LaunchDsaSparseMqaFp8Ds(const float* q, const std::uint8_t* kv_cache,
                                    const std::int32_t* selected_indices, float* out,
                                    std::uint32_t heads, std::uint32_t head_dim,
                                    std::uint32_t num_cells, std::uint32_t top_k,
                                    std::uint32_t first_cell, std::uint32_t rows,
                                    cudaStream_t stream, const std::int32_t* positions = nullptr);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_DSA_OPS_H_
