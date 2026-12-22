// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Shifted hyper-connections + fused Sinkhorn-Knopp (DeepSeek-V4.1):
//   1. Computes unweighted RMSNorm over the flattened `[streams * width]` row.
//   2. Projects `mixes = fn @ normed` (`(2 + streams) * streams` values/row).
//   3. Splits into `pre_new = sigmoid(mixes[0:hc] * scale[0] + base[0:hc]) + hc_eps`,
//      `post = 2 * sigmoid(mixes[hc:2hc] * scale[1] + base[hc:2hc])`, and
//      `comb = Sinkhorn(mixes[2hc:] * scale[2] + base[2hc:], iters, hc_eps)`.
//   4. When `shifted`, collapses residual streams using *prev_pre* (rather than
//      `pre_new`) and writes `pre_new` to `next_pre`; otherwise collapses with
//      `pre_new`.
//   5. Applies RMSNorm(width, norm_eps) * post_norm to the collapsed stream.
//
// Pure-C++ header: no vendor types. CUDA entry point is built only with
// LLMP_CUDA and dispatched capability-agnostically via `stream`.

#ifndef LLMP_KERNELS_GGML_HC_SINKHORN_H_
#define LLMP_KERNELS_GGML_HC_SINKHORN_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace llmp::kernels::ggml {

struct HcShiftSinkhornParams {
  std::uint32_t width = 0;
  std::uint32_t streams = 4;
  std::uint32_t iterations = 20;
  float norm_eps = 1e-20F;
  float hc_eps = 1e-6F;
  bool shifted = true;
};

// Exact FP64/FP32 CPU reference matching DeepSeek-V4.1 `inference/kernel.py`
// `hc_split_sinkhorn` and `inference/model.py` `Block.hc_mixes` / `hc_pre`.
inline void HcSplitSinkhornCpu(std::span<const float> mixes, std::span<const float> scale,
                               std::span<const float> base, std::uint32_t hc,
                               std::uint32_t sinkhorn_iters, float hc_eps, std::span<float> pre_out,
                               std::span<float> post_out, std::span<float> comb_out) {
  const std::size_t mix_hc = std::size_t{2 + hc} * hc;
  const std::size_t rows = mixes.size() / mix_hc;
  const double eps = static_cast<double>(hc_eps);
  std::vector<double> c(std::size_t{hc} * hc);

  for (std::size_t r = 0; r < rows; ++r) {
    const auto m = mixes.subspan(r * mix_hc, mix_hc);
    for (std::uint32_t j = 0; j < hc; ++j) {
      const double pre_x = (static_cast<double>(m[j]) * static_cast<double>(scale[0])) +
                           static_cast<double>(base[j]);
      const double post_x = (static_cast<double>(m[hc + j]) * static_cast<double>(scale[1])) +
                            static_cast<double>(base[hc + j]);
      pre_out[(r * hc) + j] = static_cast<float>((1.0 / (1.0 + std::exp(-pre_x))) + eps);
      post_out[(r * hc) + j] = static_cast<float>(2.0 / (1.0 + std::exp(-post_x)));
    }
    // Load comb [j, k] = row j (source/input), col k (destination/output).
    // Matches `inference/kernel.py`:
    //   comb = comb.softmax(-1) + eps
    //   comb = comb / (comb.sum(-2) + eps)
    //   repeat (iters - 1): row norm, then col norm.
    for (std::uint32_t j = 0; j < hc; ++j) {
      double row_max = -std::numeric_limits<double>::infinity();
      for (std::uint32_t k = 0; k < hc; ++k) {
        const std::size_t idx = (std::size_t{2} * hc) + (std::size_t{j} * hc) + k;
        const double v = (static_cast<double>(m[idx]) * static_cast<double>(scale[2])) +
                         static_cast<double>(base[idx]);
        c[(std::size_t{j} * hc) + k] = v;
        row_max = std::max(row_max, v);
      }
      double row_sum = 0.0;
      for (std::uint32_t k = 0; k < hc; ++k) {
        const double e = std::exp(c[(std::size_t{j} * hc) + k] - row_max);
        c[(std::size_t{j} * hc) + k] = e;
        row_sum += e;
      }
      for (std::uint32_t k = 0; k < hc; ++k) {
        c[(std::size_t{j} * hc) + k] = (c[(std::size_t{j} * hc) + k] / row_sum) + eps;
      }
    }
    const auto col_norm = [&] {
      for (std::uint32_t k = 0; k < hc; ++k) {
        double col_sum = eps;
        for (std::uint32_t j = 0; j < hc; ++j) col_sum += c[(std::size_t{j} * hc) + k];
        for (std::uint32_t j = 0; j < hc; ++j) c[(std::size_t{j} * hc) + k] /= col_sum;
      }
    };
    const auto row_norm = [&] {
      for (std::uint32_t j = 0; j < hc; ++j) {
        double row_sum = eps;
        for (std::uint32_t k = 0; k < hc; ++k) row_sum += c[(std::size_t{j} * hc) + k];
        for (std::uint32_t k = 0; k < hc; ++k) c[(std::size_t{j} * hc) + k] /= row_sum;
      }
    };
    col_norm();
    for (std::uint32_t it = 1; it < sinkhorn_iters; ++it) {
      row_norm();
      col_norm();
    }
    for (std::size_t i = 0; i < c.size(); ++i) {
      comb_out[(r * c.size()) + i] = static_cast<float>(c[i]);
    }
  }
}

// Reference fused shifted HC mix + Sinkhorn + collapse + RMSNorm.
// - `x`: [rows, streams, width]
// - `fn`: [(2 + streams) * streams, streams * width]
// - `scale`: [3], `base`: [(2 + streams) * streams]
// - `prev_pre`: [rows, streams] (ignored when !p.shifted)
// - `post_norm`: [width]
// - outputs: `out` [rows, width], `next_pre` [rows, streams],
//   `post_out` [rows, streams], `comb_out` [rows, streams, streams]
inline void HcShiftSinkhornNormCpu(std::span<const float> x, std::span<const float> fn,
                                   std::span<const float> scale, std::span<const float> base,
                                   std::span<const float> prev_pre,
                                   std::span<const float> post_norm, const HcShiftSinkhornParams& p,
                                   std::span<float> out, std::span<float> next_pre,
                                   std::span<float> post_out, std::span<float> comb_out) {
  const std::size_t hc = p.streams;
  const std::size_t w = p.width;
  const std::size_t hw = hc * w;
  const std::size_t mix_hc = (2 + hc) * hc;
  const std::size_t rows = x.size() / hw;
  std::vector<float> mixes(rows * mix_hc, 0.0F);
  for (std::size_t r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (std::size_t i = 0; i < hw; ++i) {
      const double v = static_cast<double>(x[(r * hw) + i]);
      sq += v * v;
    }
    const double rstd = 1.0 / std::sqrt((sq / static_cast<double>(hw)) + p.norm_eps);
    for (std::size_t m = 0; m < mix_hc; ++m) {
      double acc = 0.0;
      const auto frow = fn.subspan(m * hw, hw);
      for (std::size_t i = 0; i < hw; ++i) {
        acc += static_cast<double>(x[(r * hw) + i]) * static_cast<double>(frow[i]);
      }
      mixes[(r * mix_hc) + m] = static_cast<float>(acc * rstd);
    }
  }
  HcSplitSinkhornCpu(mixes, scale, base, p.streams, p.iterations, p.hc_eps, next_pre, post_out,
                     comb_out);
  for (std::size_t r = 0; r < rows; ++r) {
    const auto weights = p.shifted ? prev_pre.subspan(r * hc, hc) : next_pre.subspan(r * hc, hc);
    double sq = 0.0;
    for (std::size_t i = 0; i < w; ++i) {
      double v = 0.0;
      for (std::size_t s = 0; s < hc; ++s) {
        v += static_cast<double>(x[(r * hw) + (s * w) + i]) * static_cast<double>(weights[s]);
      }
      out[(r * w) + i] = static_cast<float>(v);
      sq += v * v;
    }
    const double rstd = 1.0 / std::sqrt((sq / static_cast<double>(w)) + p.norm_eps);
    for (std::size_t i = 0; i < w; ++i) {
      out[(r * w) + i] =
          static_cast<float>(static_cast<double>(out[(r * w) + i]) * rstd * post_norm[i]);
    }
  }
}

// CUDA launcher (defined in hc_sinkhorn.cu when LLMP_CUDA is enabled).
// Returns 0 (cudaSuccess) on launch success, non-zero CUDA error code otherwise.
int LaunchHcShiftSinkhorn(const float* x, const float* fn, const float* scale, const float* base,
                          const float* prev_pre, const float* post_norm, float* out,
                          float* next_pre, float* post_out, float* comb_out, std::uint32_t rows,
                          const HcShiftSinkhornParams& params, void* stream);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_HC_SINKHORN_H_
