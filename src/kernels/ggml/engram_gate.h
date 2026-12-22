// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// DeepSeek-V4.1 Engram gate-and-add (`dsv41_engram_gate_add`, matching
// `inference/model.py` `Engram.forward`):
//   - For each `(row, stream)`:
//       rstd_h = rsqrt(mean(h^2) + eps)
//       rstd_k = rsqrt(mean(key^2) + eps)
//       dot    = sum(h * (q_weight * k_weight) * key) * rstd_h * rstd_k / sqrt(dim)
//       gate   = sigmoid(copysign(sqrt(max(|dot|, clamp_value)), dot))
//       if token_mask != nullptr && !token_mask[row]: gate = 0
//       h[c]  += gate * value
//
// Pure-C++ header: no vendor types. CUDA entry point lives in engram_gate.cu.

#ifndef LLMP_KERNELS_GGML_ENGRAM_GATE_H_
#define LLMP_KERNELS_GGML_ENGRAM_GATE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace llmp::kernels::ggml {

struct EngramGateParams {
  std::uint32_t dim = 0;
  std::uint32_t hc_mult = 4;
  float eps = 1e-20F;
  float clamp_value = 1e-6F;
};

// CPU reference matching `inference/model.py` `Engram.forward` in FP64/FP32.
// - `h`: [rows, hc_mult, dim] (updated in place)
// - `key`: [rows, hc_mult, dim]
// - `value`: [rows, dim]
// - `q_weight`, `k_weight`: [hc_mult, dim]
// - `token_mask`: optional [rows] (1 = active, 0 = image/masked -> gate zeroed)
// - `gates_out`: optional [rows, hc_mult]
inline void EngramGateAddCpu(std::span<float> h, std::span<const float> key,
                             std::span<const float> value, std::span<const float> q_weight,
                             std::span<const float> k_weight,
                             std::span<const std::uint8_t> token_mask, const EngramGateParams& p,
                             std::span<float> gates_out = {}) {
  const std::size_t hc = p.hc_mult;
  const std::size_t d = p.dim;
  const std::size_t rows = h.size() / (hc * d);
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
  const double eps = static_cast<double>(p.eps);
  const double clamp_v = static_cast<double>(p.clamp_value);

  for (std::size_t r = 0; r < rows; ++r) {
    const bool active = token_mask.empty() || token_mask[r] != 0;
    for (std::size_t c = 0; c < hc; ++c) {
      const std::size_t base = ((r * hc) + c) * d;
      const std::size_t wbase = c * d;
      double sq_h = 0.0;
      double sq_k = 0.0;
      double dot = 0.0;
      for (std::size_t i = 0; i < d; ++i) {
        const double hv = static_cast<double>(h[base + i]);
        const double kv = static_cast<double>(key[base + i]);
        const double w =
            static_cast<double>(q_weight[wbase + i]) * static_cast<double>(k_weight[wbase + i]);
        sq_h += hv * hv;
        sq_k += kv * kv;
        dot += hv * w * kv;
      }
      double gate = 0.0;
      if (active) {
        const double rstd = (1.0 / std::sqrt((sq_h / static_cast<double>(d)) + eps)) *
                            (1.0 / std::sqrt((sq_k / static_cast<double>(d)) + eps));
        const double s = dot * rstd * inv_sqrt_d;
        const double signed_sqrt = std::copysign(std::sqrt(std::max(std::fabs(s), clamp_v)), s);
        gate = 1.0 / (1.0 + std::exp(-signed_sqrt));
      }
      if (!gates_out.empty()) gates_out[(r * hc) + c] = static_cast<float>(gate);
      for (std::size_t i = 0; i < d; ++i) {
        h[base + i] = static_cast<float>(static_cast<double>(h[base + i]) +
                                         (gate * static_cast<double>(value[(r * d) + i])));
      }
    }
  }
}

// CUDA launcher (defined in engram_gate.cu when LLMP_CUDA is enabled).
// Returns 0 (cudaSuccess) on launch success, non-zero CUDA error code otherwise.
int LaunchEngramGateAdd(float* h, const float* key, const float* value, const float* q_weight,
                        const float* k_weight, const std::uint8_t* token_mask, std::uint32_t rows,
                        const EngramGateParams& params, void* stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_ENGRAM_GATE_H_
