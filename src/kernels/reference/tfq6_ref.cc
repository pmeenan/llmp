// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/reference/tfq6_ref.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "format/tfq6.h"

namespace llmp::kernels::reference::tfq6 {
namespace {

constexpr std::uint32_t Ror18_7(std::uint32_t x) noexcept {
  return ((x >> 7U) | (x << 11U)) & format::kTfq6StateMask;
}

float MulSigmoidF32(float scale, float x, float u) noexcept {
  if (x >= 0.0F) return (scale / (1.0F + std::exp(-x))) * u;
  if (x < -80.0F) return ((scale * std::exp(x + 20.0F)) * u) * 2.061153622438558e-9F;
  const float e = std::exp(x);
  return (scale * (e / (1.0F + e))) * u;
}

float F32ToBf16RoundTrip(float f) noexcept {
  if (std::isnan(f)) return std::bit_cast<float>(0x7FC00000U);
  const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
  const std::uint32_t lsb = (u >> 16U) & 1U;
  const std::uint32_t bf = (u + 0x7FFFU + lsb) >> 16U;
  return std::bit_cast<float>(bf << 16U);
}

}  // namespace

float HalfToF32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  if (exp == 0U) {
    if (mant == 0U) return std::bit_cast<float>(sign);
    // Subnormal half -> normal float32.
    std::uint32_t m = mant;
    std::uint32_t e = 127U - 14U;
    while ((m & 0x0400U) == 0U) {
      m <<= 1U;
      --e;
    }
    m &= 0x03FFU;
    return std::bit_cast<float>(sign | (e << 23U) | (m << 13U));
  }
  if (exp == 31U) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13U));
  }
  return std::bit_cast<float>(sign | ((exp + (127U - 15U)) << 23U) | (mant << 13U));
}

bool DecodeTfq6TileI8(std::span<const std::uint32_t> words, std::uint32_t rate_x2,
                      std::array<std::int8_t, 256>& out_i8,
                      std::array<std::uint32_t, 64>* out_states) noexcept {
  const auto* rp = format::Tfq6RateSpecOf(rate_x2);
  if (!rp || words.size() < rp->w_tot) return false;

  const std::uint32_t k_sc = rp->k_sc;
  const std::uint32_t b0_base = 32U - format::kTfq6StateBits + k_sc;
  const std::uint32_t win_sh = 64U - (format::kTfq6StateBits + k_sc);
  const std::uint32_t b2 = 2U * rp->b_mul;
  const std::uint32_t bias_swar = rp->bias_byte * 0x01010101U;

  std::array<std::uint32_t, 64> states{};
  for (std::uint32_t l = 0; l < 32U; ++l) {
    const std::uint32_t b0 = b0_base + ((2U * k_sc) * l);
    const std::uint32_t widx = b0 >> 5U;
    const std::uint32_t off = b0 & 31U;
    const std::uint64_t t0w = (widx == 0U) ? format::kTfq6Seed : words[widx - 1U];
    const std::uint64_t t1w = (widx < rp->w_c) ? words[widx] : 0ULL;
    const auto win = static_cast<std::uint32_t>((((t0w << 32U) | t1w) << off) >> win_sh);
    states[(2U * l)] = (win >> k_sc) & format::kTfq6StateMask;
    states[(2U * l) + 1U] = win & format::kTfq6StateMask;
  }

  for (std::uint32_t t = 0; t < 64U; ++t) {
    const std::uint32_t x = states[t];
    if (out_states) (*out_states)[t] = x;
    const std::uint32_t a = x * format::kTfq6M0[t & 3U];
    const std::uint32_t b = Ror18_7(x) * format::kTfq6M1[t & 3U];
    const std::uint32_t s4 = (a & 0x0F0F0F0FU) + ((a >> 4U) & 0x0F0F0F0FU) + (b & 0x0F0F0F0FU) +
                             ((b >> 4U) & 0x0F0F0F0FU);
    std::uint32_t u = s4 * rp->a_mul;
    switch (rp->f_bits) {
      case 0U:
        break;
      case 1U:
        u += ((words[rp->w_c + (t >> 3U)] >> (t & 7U)) & 0x01010101U) * b2;
        break;
      case 2U:
        u += ((words[rp->w_c + (t >> 2U)] >> ((t & 3U) * 2U)) & 0x03030303U) * b2;
        break;
      case 3U: {
        const std::uint32_t wi = t >> 3U;
        const std::uint32_t sh = t & 7U;
        const std::uint32_t p0 = (words[rp->w_c + wi] >> sh) & 0x01010101U;
        const std::uint32_t p1 = (words[rp->w_c + wi + 8U] >> sh) & 0x01010101U;
        const std::uint32_t p2 = (words[rp->w_c + wi + 16U] >> sh) & 0x01010101U;
        u += (p0 | (p1 << 1U) | (p2 << 2U)) * b2;
        break;
      }
      case 4U:
        u += ((words[rp->w_c + (t >> 1U)] >> ((t & 1U) * 4U)) & 0x0F0F0F0FU) * b2;
        break;
      default:
        return false;
    }
    const std::uint32_t pk = (u + bias_swar) ^ 0x80808080U;
    for (std::uint32_t v = 0; v < 4U; ++v) {
      const auto wv = static_cast<std::int8_t>(static_cast<std::uint8_t>(pk >> (8U * v)));
      if (wv < -125 || wv > 125) return false;
      out_i8[(t * 4U) + v] = wv;
    }
  }
  return true;
}

void Fwht128F64(std::array<double, 128>& x) noexcept {
  for (std::size_t h = 1; h < 128U; h <<= 1U) {
    for (std::size_t i = 0; i < 128U; i += 2U * h) {
      for (std::size_t j = 0; j < h; ++j) {
        const double a = x[i + j];
        const double b = x[i + j + h];
        x[i + j] = a + b;
        x[i + j + h] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(128.0);
  for (double& v : x) v *= inv;
}

void Fwht128F32(std::array<float, 128>& x) noexcept {
  constexpr std::array<std::size_t, 7> kOrder = {4, 8, 16, 32, 64, 1, 2};
  for (const std::size_t bit : kOrder) {
    for (std::size_t i = 0; i < 128U; ++i) {
      if ((i & bit) != 0U) continue;
      const float a = x[i];
      const float b = x[i + bit];
      x[i] = a + b;
      x[i + bit] = a - b;
    }
  }
  constexpr float kInv = 0.08838834764831845F;
  for (float& v : x) v *= kInv;
}

double RintF64(double x) noexcept {
  const double f = std::floor(x);
  const double diff = x - f;
  if (diff > 0.5) return f + 1.0;
  if (diff < 0.5) return f;
  return (std::fmod(f, 2.0) == 0.0) ? f : (f + 1.0);
}

float RintF32(float x) noexcept { return static_cast<float>(RintF64(static_cast<double>(x))); }

float QuantA8F32(const std::array<float, 128>& rot, std::array<std::int8_t, 128>& out_q) noexcept {
  for (const float v : rot) {
    if (!std::isfinite(v)) {
      out_q.fill(0);
      return std::numeric_limits<float>::quiet_NaN();
    }
  }
  float amax = 0.0F;
  for (const float v : rot) amax = std::max(amax, std::fabs(v));
  if (!(amax > 0.0F)) {
    out_q.fill(0);
    return 0.0F;
  }
  const bool tiny = amax < 1.0e-34F;
  const float lift = tiny ? 0x1p32F : 1.0F;
  const float sc = (amax * lift) / 127.0F;
  const float inv_sc = 1.0F / sc;
  for (std::size_t i = 0; i < 128U; ++i) {
    const float qf = std::clamp(RintF32((rot[i] * lift) * inv_sc), -127.0F, 127.0F);
    out_q[i] = static_cast<std::int8_t>(qf);
  }
  return tiny ? (sc * 0x1p-32F) : sc;
}

float ActivateF32(float g, float u, MoeActMode mode, float p0, float p1) noexcept {
  if (mode == MoeActMode::kRelu2) {
    const float r = (g > 0.0F) ? g : 0.0F;
    return F32ToBf16RoundTrip(r * r);
  }
  if (mode == MoeActMode::kSwigluSoftcap) {
    const float raw = F32ToBf16RoundTrip(g);
    const float up = F32ToBf16RoundTrip(u);
    const float gc = p0 * std::tanh(raw / p0);
    const float uc = p1 * std::tanh(up / p1);
    return MulSigmoidF32(gc, raw, uc);
  }
  float gv = g;
  float uv = u;
  if (mode == MoeActMode::kSwigluClamp && p0 > 0.0F) {
    if (!std::isnan(gv)) gv = std::min(gv, p0);
    if (!std::isnan(uv)) uv = std::clamp(uv, -p0, p0);
  }
  return MulSigmoidF32(gv, gv, uv);
}

bool MatvecRefF64(std::span<const std::uint32_t> words, std::span<const std::uint16_t> scales,
                  std::uint32_t r, std::uint32_t c, std::uint32_t rate_x2,
                  std::span<const std::uint16_t> su, std::span<const std::uint16_t> sv,
                  std::span<const float> x, bool use_a8, std::span<double> y_out) {
  const auto* rp = format::Tfq6RateSpecOf(rate_x2);
  const auto need_words = format::Tfq6TensorU32Words(r, c, rate_x2);
  const auto need_scales = format::Tfq6MatScales(r, c);
  if (!rp || !need_words || !need_scales || words.size() < *need_words ||
      scales.size() < *need_scales || x.size() < c || y_out.size() < r) {
    return false;
  }
  if ((!su.empty() && su.size() < c) || (!sv.empty() && sv.size() < r)) return false;

  const std::size_t nbr = r / 128U;
  const std::size_t nbc = c / 128U;
  const double unit = static_cast<double>(rp->UnitF32());
  std::array<std::int8_t, 256> tile{};
  std::array<double, 128> x_rot{};
  std::array<std::int8_t, 128> x_i8{};
  std::array<double, 128> acc{};

  for (std::size_t br = 0; br < nbr; ++br) {
    acc.fill(0.0);
    for (std::size_t bc = 0; bc < nbc; ++bc) {
      for (std::size_t lc = 0; lc < 128U; ++lc) {
        const std::size_t col = (bc * 128U) + lc;
        const double suf = su.empty() ? 1.0 : static_cast<double>(HalfToF32(su[col]));
        x_rot[lc] = static_cast<double>(x[col]) * suf;
      }
      Fwht128F64(x_rot);
      double x_sc = 1.0;
      if (use_a8) {
        double amax = 0.0;
        for (const double v : x_rot) amax = std::max(amax, std::fabs(v));
        if (amax > 0.0) {
          x_sc = amax / 127.0;
          const double inv_sc = 1.0 / x_sc;
          for (std::size_t j = 0; j < 128U; ++j) {
            x_i8[j] =
                static_cast<std::int8_t>(std::clamp(RintF64(x_rot[j] * inv_sc), -127.0, 127.0));
          }
        } else {
          x_sc = 0.0;
          x_i8.fill(0);
        }
      }
      const std::size_t idx = (br * nbc) + bc;
      const double sc_tot = x_sc * (static_cast<double>(HalfToF32(scales[idx])) * unit);
      const std::size_t b_off = idx * rp->Block128Words();
      for (std::size_t tc8 = 0; tc8 < 8U; ++tc8) {
        for (std::size_t tr8 = 0; tr8 < 8U; ++tr8) {
          const auto twords = words.subspan(b_off + (((8U * tc8) + tr8) * rp->w_tot), rp->w_tot);
          if (!DecodeTfq6TileI8(twords, rate_x2, tile)) return false;
          for (std::size_t lr = 0; lr < 16U; ++lr) {
            if (use_a8) {
              std::int32_t dot = 0;
              for (std::size_t lc = 0; lc < 16U; ++lc) {
                dot += static_cast<std::int32_t>(tile[(lr * 16U) + lc]) *
                       static_cast<std::int32_t>(x_i8[(tc8 * 16U) + lc]);
              }
              acc[(tr8 * 16U) + lr] += static_cast<double>(dot) * sc_tot;
            } else {
              double sum = 0.0;
              for (std::size_t lc = 0; lc < 16U; ++lc) {
                sum += static_cast<double>(tile[(lr * 16U) + lc]) * x_rot[(tc8 * 16U) + lc];
              }
              acc[(tr8 * 16U) + lr] += sum * sc_tot;
            }
          }
        }
      }
    }
    Fwht128F64(acc);
    for (std::size_t lr = 0; lr < 128U; ++lr) {
      const std::size_t row = (br * 128U) + lr;
      const double svf = sv.empty() ? 1.0 : static_cast<double>(HalfToF32(sv[row]));
      y_out[row] = acc[lr] * svf;
    }
  }
  return true;
}

bool MatvecRefF32(std::span<const std::uint32_t> words, std::span<const std::uint16_t> scales,
                  std::uint32_t r, std::uint32_t c, std::uint32_t rate_x2,
                  std::span<const std::uint16_t> su, std::span<const std::uint16_t> sv,
                  std::span<const float> x, bool use_a8, std::span<float> y_out) {
  const auto* rp = format::Tfq6RateSpecOf(rate_x2);
  const auto need_words = format::Tfq6TensorU32Words(r, c, rate_x2);
  const auto need_scales = format::Tfq6MatScales(r, c);
  if (!rp || !need_words || !need_scales || words.size() < *need_words ||
      scales.size() < *need_scales || x.size() < c || y_out.size() < r) {
    return false;
  }
  if ((!su.empty() && su.size() < c) || (!sv.empty() && sv.size() < r)) return false;

  const std::size_t nbr = r / 128U;
  const std::size_t nbc = c / 128U;
  const float unit = rp->UnitF32();
  std::array<std::int8_t, 256> tile{};

  std::vector<std::array<float, 128>> rot_blks(nbc);
  std::vector<std::array<std::int8_t, 128>> q_blks(use_a8 ? nbc : 0U);
  std::vector<float> sc_blks(use_a8 ? nbc : 0U);

  for (std::size_t bc = 0; bc < nbc; ++bc) {
    for (std::size_t lc = 0; lc < 128U; ++lc) {
      const std::size_t col = (bc * 128U) + lc;
      float v = x[col];
      if (!su.empty()) v *= HalfToF32(su[col]);
      rot_blks[bc][lc] = v;
    }
    Fwht128F32(rot_blks[bc]);
    if (use_a8) sc_blks[bc] = QuantA8F32(rot_blks[bc], q_blks[bc]);
  }

  for (std::size_t br = 0; br < nbr; ++br) {
    std::array<float, 128> acc{};
    for (std::size_t bc = 0; bc < nbc; ++bc) {
      const std::size_t idx = (br * nbc) + bc;
      const float fsc = HalfToF32(scales[idx]) * unit;
      const std::size_t b_off = idx * rp->Block128Words();
      if (use_a8) {
        std::array<std::int32_t, 128> dot{};
        for (std::size_t tc8 = 0; tc8 < 8U; ++tc8) {
          for (std::size_t tr8 = 0; tr8 < 8U; ++tr8) {
            const auto twords = words.subspan(b_off + (((8U * tc8) + tr8) * rp->w_tot), rp->w_tot);
            if (!DecodeTfq6TileI8(twords, rate_x2, tile)) return false;
            for (std::size_t lr = 0; lr < 16U; ++lr) {
              std::int32_t s = 0;
              for (std::size_t lc = 0; lc < 16U; ++lc) {
                s += static_cast<std::int32_t>(tile[(lr * 16U) + lc]) *
                     static_cast<std::int32_t>(q_blks[bc][(tc8 * 16U) + lc]);
              }
              dot[(tr8 * 16U) + lr] += s;
            }
          }
        }
        const float sc = fsc * sc_blks[bc];
        for (std::size_t lr = 0; lr < 128U; ++lr) {
          acc[lr] = std::fma(static_cast<float>(dot[lr]), sc, acc[lr]);
        }
      } else {
        std::array<std::array<float, 4>, 128> lane_acc{};
        for (std::size_t tc8 = 0; tc8 < 8U; ++tc8) {
          for (std::size_t tr8 = 0; tr8 < 8U; ++tr8) {
            const auto twords = words.subspan(b_off + (((8U * tc8) + tr8) * rp->w_tot), rp->w_tot);
            if (!DecodeTfq6TileI8(twords, rate_x2, tile)) return false;
            for (std::size_t lr = 0; lr < 16U; ++lr) {
              const std::size_t row_idx = (tr8 * 16U) + lr;
              for (std::size_t t = 0; t < 4U; ++t) {
                float s = lane_acc[row_idx][t];
                for (std::size_t j = 0; j < 4U; ++j) {
                  const std::size_t lc = (t * 4U) + j;
                  const auto wf = static_cast<float>(tile[(lr * 16U) + lc]);
                  s = std::fma(wf, rot_blks[bc][(tc8 * 16U) + lc], s);
                }
                lane_acc[row_idx][t] = s;
              }
            }
          }
        }
        for (std::size_t lr = 0; lr < 128U; ++lr) {
          const float b_sum =
              (lane_acc[lr][0] + lane_acc[lr][1]) + (lane_acc[lr][2] + lane_acc[lr][3]);
          acc[lr] = std::fma(b_sum, fsc, acc[lr]);
        }
      }
    }
    Fwht128F32(acc);
    for (std::size_t lr = 0; lr < 128U; ++lr) {
      const std::size_t row = (br * 128U) + lr;
      y_out[row] = sv.empty() ? acc[lr] : (acc[lr] * HalfToF32(sv[row]));
    }
  }
  return true;
}

bool DecodeMatrixF32ForTest(std::span<const std::uint32_t> words,
                            std::span<const std::uint16_t> scales, std::uint32_t r, std::uint32_t c,
                            std::uint32_t rate_x2, std::span<const std::uint16_t> su,
                            std::span<const std::uint16_t> sv, std::span<float> out_w) {
  if (out_w.size() < static_cast<std::size_t>(r) * c) return false;
  std::vector<float> e(c, 0.0F);
  std::vector<double> col_y(r, 0.0);
  for (std::uint32_t col = 0; col < c; ++col) {
    e[col] = 1.0F;
    if (!MatvecRefF64(words, scales, r, c, rate_x2, su, sv, e, false, col_y)) return false;
    e[col] = 0.0F;
    for (std::uint32_t row = 0; row < r; ++row) {
      out_w[(static_cast<std::size_t>(row) * c) + col] = static_cast<float>(col_y[row]);
    }
  }
  return true;
}

}  // namespace llmp::kernels::reference::tfq6
