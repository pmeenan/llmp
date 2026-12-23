// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// FP32 CUDA kernels for rectangular Householder-N Gated DeltaNet / GDP linear
// attention (e.g. Mistral 5 / NemoChonk: dk=128, dv=64, householder=3,
// norm_before_gate=false) and bit-exact FP32 ReplaySSM verify/commit.
//
// Invariants:
//   - All saved `conv` / `k_hat` (`q, k_{h,u}, v_{h,u}`), `gate`, `beta`, and
//     recurrent state `S[dk, dv, hv]` remain strictly FP32 (never BF16-rounded).
//   - Channel layout inside `qkv` / `conv` matches `[token, head, update, ch]`:
//       q:    offset 0,                      [dk, hk]
//       k_hh: offset hk * dk,                [dk, hh, hk]
//       v_hh: offset hk * dk + hk * hh * dk, [dv, hh, hv]
//   - Decay `exp(g)` is applied EXACTLY ONCE per token before the `hh`
//     sequential rank-1 delta updates.
//   - Verify runs with `read_only = true` so `S` and `conv_history` stay
//     untouched; Commit replays `keep` rows per owner using the exact same
//     per-token recurrence device helper so `M=1` and `Verify(K)+Commit(k)`
//     are bit-exact.

#ifndef LLMP_KERNELS_GGML_GDP_HOUSEHOLDER_H_
#define LLMP_KERNELS_GGML_GDP_HOUSEHOLDER_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace llmp::kernels::ggml {

struct GdpGeometry {
  std::uint32_t k_heads = 0;      // hk
  std::uint32_t v_heads = 0;      // hv (multiple of hk)
  std::uint32_t k_head_dim = 0;   // dk
  std::uint32_t v_head_dim = 0;   // dv
  std::uint32_t householder = 1;  // hh (e.g. 3 for GDP)
  std::uint32_t conv_kernel = 4;  // K (history has K - 1 rows)
  float eps = 1e-5F;
  float l2_norm_eps = 0.0F;  // 0: fall back to `eps` (GDP uses 1e-6 vs norm_eps=1e-5)
  bool grouped = false;      // true: h / (hv / hk); false: h % hk

  constexpr std::uint32_t channels() const noexcept {
    return (k_heads * k_head_dim) + (k_heads * householder * k_head_dim) +
           (v_heads * householder * v_head_dim);
  }
};

// Causal depthwise convolution + SiLU + per-head FP32 L2-norm of q and every
// k_{h,u}. Always outputs strictly FP32 `conv_out [channels, rows]`.
// When `read_only == false`, advances `conv_hist [(K-1) * channels]` in place
// (supports `out_hist == conv_hist`).
cudaError_t LaunchGdpConvL2Norm(const float* conv_hist, const float* qkv, const float* conv_w,
                                float* conv_out, float* out_hist, const GdpGeometry& geom,
                                std::uint32_t rows, bool read_only, cudaStream_t stream);

// Advances `conv_hist [(K-1) * channels]` in place by the first `keep` rows of
// saved FP32 `qkv [channels, max_rows]` (ReplaySSM Commit for conv history).
cudaError_t LaunchGdpCommitConvHist(float* conv_hist, const float* saved_qkv,
                                    const GdpGeometry& geom, std::uint32_t keep,
                                    std::uint32_t max_rows, cudaStream_t stream);

// Runs the strictly-FP32 Householder-`hh` gated delta rule over `rows` tokens
// from `conv_in [channels, rows]`, `gate [hv, rows]` (already log decay g),
// and `beta [hv * hh, rows]` (already sigmoid(raw_beta)).
//   state:     F32 [dk, dv, hv] (read-only when `read_only == true`)
//   attn_out:  F32 [dv, hv, rows] (optional; nullptr skips writing output)
//   out_state: F32 [dk, dv, hv] (may equal `state` when `!read_only`)
// With `keep_rows = rows`, runs all rows; passing `keep_rows < rows` (Commit)
// replays only the first `keep_rows` rows identically to serial M=1 decode.
cudaError_t LaunchGdpRecurrenceF32(const float* conv_in, const float* gate, const float* beta,
                                   const float* state, float* attn_out, float* out_state,
                                   const GdpGeometry& geom, std::uint32_t rows,
                                   std::uint32_t keep_rows, bool read_only, cudaStream_t stream);

// Output gate + head RMSNorm:
//   norm_before_gate == true:  RMSNorm_dv(o, eps) * norm_w * gate(z)
//   norm_before_gate == false: RMSNorm_dv(o * gate(z), eps) * norm_w   (GDP!)
// Shapes: o, z, out: F32 [dv, hv, rows];
//         norm_w: F32 [dv] when per_head_norm_w == false,
//                 F32 [dv * hv] when per_head_norm_w == true (e.g. NemoChonk [1536]).
cudaError_t LaunchGdpGatedNorm(const float* o, const float* z, const float* norm_w, float* out,
                               std::uint32_t v_head_dim, std::uint32_t v_heads, std::uint32_t rows,
                               float eps, bool norm_before_gate, bool silu_gate,
                               cudaStream_t stream, bool per_head_norm_w = false);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_GDP_HOUSEHOLDER_H_
