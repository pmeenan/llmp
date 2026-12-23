// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/route.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "format/layout.h"
#include "import/mistral_quant.h"

namespace llmp::import {
namespace {
std::unexpected<Error> Bad(std::string_view reason, Rule rule = Rule::kBounds) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}
bool Overlap(std::span<const std::byte> a, std::span<const std::byte> b) {
  if (a.empty() || b.empty()) return false;
  const std::less<> less;
  return less(a.data(), b.data() + b.size()) && less(b.data(), a.data() + a.size());
}
inline std::uint32_t ReadU32Le(const std::byte* p) {
  return static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[0])) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[1])) << 8U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[2])) << 16U) |
         (static_cast<std::uint32_t>(std::to_integer<std::uint8_t>(p[3])) << 24U);
}

inline std::uint16_t ReadU16Le(const std::byte* p) {
  return static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[0])) |
      static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(p[1]) << 8U));
}

inline void WriteU16Le(std::byte* p, std::uint16_t v) {
  p[0] = static_cast<std::byte>(v & 0xFFU);
  p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

float F16ToF32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exp = (bits >> 10U) & 0x1FU;
  const std::uint32_t frac = bits & 0x03FFU;
  if (exp == 0) {
    if (frac == 0) return std::bit_cast<float>(sign);
    const auto shift = static_cast<unsigned>(std::countl_zero(frac) - 21);
    const std::uint32_t norm_exp = (127U - 14U) - shift;
    const std::uint32_t norm_frac = (frac << shift) & 0x03FFU;
    return std::bit_cast<float>(sign | (norm_exp << 23U) | (norm_frac << 13U));
  }
  if (exp == 31U) {
    return std::bit_cast<float>(sign | 0x7F800000U | (frac << 13U));
  }
  return std::bit_cast<float>(sign | ((exp + (127U - 15U)) << 23U) | (frac << 13U));
}

// IEEE 754 binary32 -> binary16 round-to-nearest-even.
std::uint16_t F32ToF16Bits(float v) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(v);
  const auto sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
  const std::uint32_t exp = (bits >> 23U) & 0xFFU;
  const std::uint32_t frac = bits & 0x007FFFFFU;
  if (exp == 255U) {
    if (frac == 0) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | 0x7E00U | static_cast<std::uint16_t>(frac >> 13U));
  }
  const int unbiased = static_cast<int>(exp) - 127;
  if (unbiased > 15) return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (unbiased >= -14) {
    const auto half_exp = static_cast<std::uint32_t>(unbiased + 15);
    const std::uint32_t half_frac = frac >> 13U;
    const std::uint32_t rem = frac & 0x1FFFU;
    const std::uint32_t rounded =
        ((half_exp << 10U) | half_frac) +
        static_cast<std::uint32_t>(rem > 0x1000U || (rem == 0x1000U && (half_frac & 1U) != 0));
    return static_cast<std::uint16_t>(sign | rounded);
  }
  if (unbiased < -25) return sign;
  const std::uint32_t sig = 0x00800000U | frac;
  const auto shift = static_cast<unsigned>(-14 - unbiased + 13);
  const std::uint32_t half_frac = sig >> shift;
  const std::uint32_t mask = (std::uint32_t{1} << shift) - 1U;
  const std::uint32_t half = std::uint32_t{1} << (shift - 1U);
  const std::uint32_t rem = sig & mask;
  const std::uint32_t rounded =
      half_frac + static_cast<std::uint32_t>(rem > half || (rem == half && (half_frac & 1U) != 0));
  return static_cast<std::uint16_t>(sign | rounded);
}

inline int NearestInt(float fval) noexcept {
  const float val = fval + 12582912.0F;
  const auto bits = std::bit_cast<std::uint32_t>(val);
  return static_cast<int>(bits & 0x007FFFFFU) - 0x00400000;
}

inline void GetScaleMinK4(std::size_t j, const std::uint8_t* q, std::uint8_t& sc,
                          std::uint8_t& m) noexcept {
  if (j < 4) {
    sc = q[j] & 63U;
    m = q[j + 4] & 63U;
  } else {
    sc = static_cast<std::uint8_t>((q[j + 4] & 0x0FU) |
                                   ((static_cast<unsigned>(q[j - 4]) >> 6U) << 4U));
    m = static_cast<std::uint8_t>((static_cast<unsigned>(q[j + 4]) >> 4U) |
                                  ((static_cast<unsigned>(q[j]) >> 6U) << 4U));
  }
}

inline format::Encoding QuantizeEncodingOf(std::uint8_t code) noexcept {
  if (code == 1U) return format::Encoding::kQ4_K;
  if (code == 3U) return format::Encoding::kQ4_1;
  return format::Encoding::kQ4_0;
}

// Matches GGML's make_qkx2_quants (ggml-quants.c) for Q4_K sub-blocks.
float MakeQkx2Quants(int n, int nmax, const float* x, const float* weights, std::uint8_t* l_out,
                     float& the_min, std::uint8_t* l_aux, float rmin, float rdelta, int nstep) {
  float vmin = x[0];
  float vmax = x[0];
  float sum_w = weights[0];
  float sum_x = sum_w * x[0];
  for (int i = 1; i < n; ++i) {
    vmin = std::min(vmin, x[i]);
    vmax = std::max(vmax, x[i]);
    const float w = weights[i];
    sum_w += w;
    sum_x += w * x[i];
  }
  vmin = std::min(vmin, 0.0F);
  if (vmax == vmin) {
    for (int i = 0; i < n; ++i) l_out[i] = 0;
    the_min = -vmin;
    return 0.0F;
  }
  float iscale = static_cast<float>(nmax) / (vmax - vmin);
  float scale = 1.0F / iscale;
  float best_error = 0.0F;
  for (int i = 0; i < n; ++i) {
    const int l = std::clamp(NearestInt(iscale * (x[i] - vmin)), 0, nmax);
    l_out[i] = static_cast<std::uint8_t>(l);
    const float diff = (scale * static_cast<float>(l)) + vmin - x[i];
    best_error += weights[i] * diff * diff;
  }
  if (nstep < 1) {
    the_min = -vmin;
    return scale;
  }
  for (int is = 0; is <= nstep; ++is) {
    iscale = (rmin + (rdelta * static_cast<float>(is)) + static_cast<float>(nmax)) / (vmax - vmin);
    float sum_l = 0.0F;
    float sum_l2 = 0.0F;
    float sum_xl = 0.0F;
    for (int i = 0; i < n; ++i) {
      const int l = std::clamp(NearestInt(iscale * (x[i] - vmin)), 0, nmax);
      l_aux[i] = static_cast<std::uint8_t>(l);
      const float w = weights[i];
      const auto fl = static_cast<float>(l);
      sum_l += w * fl;
      sum_l2 += w * fl * fl;
      sum_xl += w * fl * x[i];
    }
    const float det = (sum_w * sum_l2) - (sum_l * sum_l);
    if (det > 0.0F) {
      float this_scale = ((sum_w * sum_xl) - (sum_x * sum_l)) / det;
      float this_min = ((sum_l2 * sum_x) - (sum_l * sum_xl)) / det;
      if (this_min > 0.0F) {
        this_min = 0.0F;
        this_scale = sum_xl / sum_l2;
      }
      float cur_error = 0.0F;
      for (int i = 0; i < n; ++i) {
        const float diff = (this_scale * static_cast<float>(l_aux[i])) + this_min - x[i];
        cur_error += weights[i] * diff * diff;
      }
      if (cur_error < best_error) {
        for (int i = 0; i < n; ++i) l_out[i] = l_aux[i];
        best_error = cur_error;
        scale = this_scale;
        vmin = this_min;
      }
    }
  }
  the_min = -vmin;
  return scale;
}

// Matches GGML's quantize_row_q4_0_ref: 32 floats -> 18 bytes (F16 d + 16 B qs).
void QuantizeBlockQ4_0(const float* x, std::byte* out) noexcept {
  float amax = 0.0F;
  float vmax = 0.0F;
  for (int j = 0; j < 32; ++j) {
    const float v = x[j];
    const float av = std::fabs(v);
    if (amax < av) {
      amax = av;
      vmax = v;
    }
  }
  const float d = vmax / -8.0F;
  const float id = d != 0.0F ? (1.0F / d) : 0.0F;
  WriteU16Le(out, F32ToF16Bits(d));
  for (int j = 0; j < 16; ++j) {
    const float x0 = x[j] * id;
    const float x1 = x[j + 16] * id;
    const auto xi0 = static_cast<std::uint8_t>(std::clamp(static_cast<int>(x0 + 8.5F), 0, 15));
    const auto xi1 = static_cast<std::uint8_t>(std::clamp(static_cast<int>(x1 + 8.5F), 0, 15));
    out[2 + j] = static_cast<std::byte>(xi0 | static_cast<std::uint8_t>(xi1 << 4U));
  }
}

// Matches GGML's block_q4_1 layout: 32 floats -> 20 bytes
// (F16 d + F16 m + 16 B packed nibbles; dequant: w = d * q + m, q in [0, 15]).
// Uses the full unconstrained affine range (m is not clamped to <= 0) with fast
// least-squares refinement of (d, m) before FP16 rounding and nibble packing.
void QuantizeBlockQ4_1(const float* x, std::byte* out) noexcept {
  const auto quant_nibble = [](float scaled) noexcept -> std::uint8_t {
    return static_cast<std::uint8_t>(
        std::clamp(NearestInt(std::clamp(scaled, 0.0F, 15.0F)), 0, 15));
  };
  float vmin = x[0];
  float vmax = x[0];
  float sum_x = x[0];
  for (std::size_t j = 1; j < 32; ++j) {
    const float v = x[j];
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
    sum_x += v;
  }
  if (vmax == vmin) {
    WriteU16Le(out, F32ToF16Bits(0.0F));
    WriteU16Le(out + 2, F32ToF16Bits(vmin));
    std::memset(out + 4, 0, 16);
    return;
  }
  const float range = vmax - vmin;
  float best_d = range / 15.0F;
  float best_m = vmin;
  float best_err = 0.0F;
  {
    const float inv_d = 15.0F / range;
    for (std::size_t j = 0; j < 32; ++j) {
      const std::uint8_t q = quant_nibble((x[j] - best_m) * inv_d);
      const float diff = ((best_d * static_cast<float>(q)) + best_m) - x[j];
      best_err += diff * diff;
    }
  }
  constexpr float kRMin = -0.9F;
  constexpr float kRDelta = 0.1F;
  constexpr int kNStep = 18;
  for (int is = 0; is <= kNStep; ++is) {
    const float iscale = (15.0F + kRMin + (kRDelta * static_cast<float>(is))) / range;
    float sum_l = 0.0F;
    float sum_l2 = 0.0F;
    float sum_xl = 0.0F;
    std::array<std::uint8_t, 32> q_cand{};
    for (std::size_t j = 0; j < 32; ++j) {
      const std::uint8_t q = quant_nibble((x[j] - vmin) * iscale);
      q_cand[j] = q;
      const auto fq = static_cast<float>(q);
      sum_l += fq;
      sum_l2 += fq * fq;
      sum_xl += fq * x[j];
    }
    const float det = (32.0F * sum_l2) - (sum_l * sum_l);
    if (det > 0.0F) {
      const float cand_d = ((32.0F * sum_xl) - (sum_x * sum_l)) / det;
      const float cand_m = ((sum_l2 * sum_x) - (sum_l * sum_xl)) / det;
      if (cand_d >= 0.0F && std::isfinite(cand_d) && std::isfinite(cand_m)) {
        float cur_err = 0.0F;
        for (std::size_t j = 0; j < 32; ++j) {
          const float diff = ((cand_d * static_cast<float>(q_cand[j])) + cand_m) - x[j];
          cur_err += diff * diff;
        }
        if (cur_err < best_err) {
          best_err = cur_err;
          best_d = cand_d;
          best_m = cand_m;
        }
      }
    }
  }
  const std::uint16_t d_bits = F32ToF16Bits(best_d);
  const std::uint16_t m_bits = F32ToF16Bits(best_m);
  WriteU16Le(out, d_bits);
  WriteU16Le(out + 2, m_bits);
  const float d_f = F16ToF32(d_bits);
  const float m_f = F16ToF32(m_bits);
  const float id = (d_f != 0.0F && std::isfinite(d_f)) ? (1.0F / d_f) : 0.0F;
  for (std::size_t j = 0; j < 16; ++j) {
    const std::uint8_t xi0 = id != 0.0F ? quant_nibble((x[j] - m_f) * id) : 0U;
    const std::uint8_t xi1 = id != 0.0F ? quant_nibble((x[j + 16] - m_f) * id) : 0U;
    out[4 + j] = static_cast<std::byte>(xi0 | static_cast<std::uint8_t>(xi1 << 4U));
  }
}

// Matches GGML's quantize_row_q4_K_ref: 256 floats -> 144 bytes
// (F16 d + F16 dmin + 12 B scales + 128 B qs).
void QuantizeBlockQ4_K(const float* x, std::byte* out) noexcept {
  std::array<std::uint8_t, 256> q_vals{};
  std::array<std::uint8_t, 32> q_aux{};
  std::array<float, 32> weights{};
  std::array<float, 8> mins{};
  std::array<float, 8> scales{};
  float max_scale = 0.0F;
  float max_min = 0.0F;
  for (std::size_t j = 0; j < 8; ++j) {
    float sum_x2 = 0.0F;
    for (std::size_t l = 0; l < 32; ++l) {
      const float v = x[(32 * j) + l];
      sum_x2 += v * v;
    }
    const float av_x = std::sqrt(sum_x2 / 32.0F);
    for (std::size_t l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[(32 * j) + l]);
    scales[j] = MakeQkx2Quants(32, 15, x + (32 * j), weights.data(), q_vals.data() + (32 * j),
                               mins[j], q_aux.data(), -1.0F, 0.1F, 20);
    max_scale = std::max(max_scale, scales[j]);
    max_min = std::max(max_min, mins[j]);
  }
  const float inv_scale = max_scale > 0.0F ? (63.0F / max_scale) : 0.0F;
  const float inv_min = max_min > 0.0F ? (63.0F / max_min) : 0.0F;
  std::array<std::uint8_t, 12> packed_scales{};
  for (std::size_t j = 0; j < 8; ++j) {
    const auto ls = static_cast<std::uint8_t>(std::clamp(NearestInt(inv_scale * scales[j]), 0, 63));
    const auto lm = static_cast<std::uint8_t>(std::clamp(NearestInt(inv_min * mins[j]), 0, 63));
    if (j < 4) {
      packed_scales[j] = ls;
      packed_scales[j + 4] = lm;
    } else {
      packed_scales[j + 4] = static_cast<std::uint8_t>((ls & 0x0FU) | ((lm & 0x0FU) << 4U));
      packed_scales[j - 4] |= static_cast<std::uint8_t>((ls >> 4U) << 6U);
      packed_scales[j] |= static_cast<std::uint8_t>((lm >> 4U) << 6U);
    }
  }
  const std::uint16_t d_bits = F32ToF16Bits(max_scale / 63.0F);
  const std::uint16_t dmin_bits = F32ToF16Bits(max_min / 63.0F);
  WriteU16Le(out, d_bits);
  WriteU16Le(out + 2, dmin_bits);
  std::memcpy(out + 4, packed_scales.data(), packed_scales.size());
  const float d_f = F16ToF32(d_bits);
  const float dmin_f = F16ToF32(dmin_bits);
  for (std::size_t j = 0; j < 8; ++j) {
    std::uint8_t sc = 0;
    std::uint8_t m = 0;
    GetScaleMinK4(j, packed_scales.data(), sc, m);
    const float d = d_f * static_cast<float>(sc);
    if (d == 0.0F) continue;
    const float dm = dmin_f * static_cast<float>(m);
    for (std::size_t ii = 0; ii < 32; ++ii) {
      const int l = std::clamp(NearestInt((x[(32 * j) + ii] + dm) / d), 0, 15);
      q_vals[(32 * j) + ii] = static_cast<std::uint8_t>(l);
    }
  }
  std::byte* q = out + 16;
  for (std::size_t j = 0; j < 256; j += 64) {
    for (std::size_t l = 0; l < 32; ++l) {
      q[l] = static_cast<std::byte>(q_vals[j + l] | (q_vals[j + l + 32] << 4U));
    }
    q += 32;
  }
}

std::expected<void, Error> QuantizeOneBlock(format::Encoding source_encoding,
                                            format::Encoding target_encoding,
                                            std::span<const std::byte> in_block,
                                            std::span<std::byte> out_block) {
  const std::size_t elems = target_encoding == format::Encoding::kQ4_K ? 256U : 32U;
  std::array<float, 256> values{};
  if (source_encoding == format::Encoding::kBF16) {
    for (std::size_t i = 0; i < elems; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(ReadU16Le(in_block.data() + (i * 2)))
                                 << 16U;
      values[i] = std::bit_cast<float>(bits);
      if (!std::isfinite(values[i])) {
        return Bad("non-finite BF16 weight cannot be transcoded", Rule::kQuantization);
      }
    }
  } else if (source_encoding == format::Encoding::kF16) {
    for (std::size_t i = 0; i < elems; ++i) {
      values[i] = F16ToF32(ReadU16Le(in_block.data() + (i * 2)));
      if (!std::isfinite(values[i])) {
        return Bad("non-finite F16 weight cannot be transcoded", Rule::kQuantization);
      }
    }
  } else {
    for (std::size_t i = 0; i < elems; ++i) {
      values[i] = std::bit_cast<float>(ReadU32Le(in_block.data() + (i * 4)));
      if (!std::isfinite(values[i])) {
        return Bad("non-finite F32 weight cannot be transcoded", Rule::kQuantization);
      }
    }
  }
  if (target_encoding == format::Encoding::kQ4_K) {
    QuantizeBlockQ4_K(values.data(), out_block.data());
  } else if (target_encoding == format::Encoding::kQ4_1) {
    QuantizeBlockQ4_1(values.data(), out_block.data());
  } else {
    QuantizeBlockQ4_0(values.data(), out_block.data());
  }
  return {};
}

constexpr std::size_t kQuantizeBatchBlocks = 64;
constexpr std::size_t kMxfp4BatchBlocks = 4096;
}  // namespace

std::expected<PartRoutePlan, Error> PartRoutePlan::Copy(std::uint64_t bytes) {
  if (bytes == 0) return Bad("a part route must cover positive bytes");
  PartRoutePlan out;
  out.input_bytes_ = out.output_bytes_ = bytes;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::TrimZeroTail(std::uint64_t input_bytes,
                                                                std::uint64_t output_bytes) {
  if (output_bytes == 0 || output_bytes >= input_bytes)
    return Bad("a trimmed zero-tail route needs 0 < output_bytes < input_bytes");
  PartRoutePlan out;
  out.input_bytes_ = input_bytes;
  out.output_bytes_ = output_bytes;
  out.trim_zero_tail_ = true;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::Permute(const HeadPermutationPlan& plan,
                                                           format::PartRole part) {
  auto cursor = plan.CursorFor(part);
  if (!cursor) return std::unexpected(cursor.error());
  const auto found = std::ranges::find(plan.parts(), part, &format::PartExtent::role);
  if (found == plan.parts().end() || found->bytes == 0)
    return Bad("a permutation route lacks its complete part");
  PartRoutePlan out;
  out.input_bytes_ = out.output_bytes_ = found->bytes;
  out.permutation_ = *cursor;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::Fold(ScalarFold fold, std::uint64_t elements,
                                                        format::Encoding source_encoding,
                                                        float divisor) {
  if ((fold != ScalarFold::kNormPlusOne && fold != ScalarFold::kANegExp &&
       fold != ScalarFold::kIdentity && fold != ScalarFold::kReciprocal &&
       fold != ScalarFold::kSoftplus && fold != ScalarFold::kDivide) ||
      (fold == ScalarFold::kDivide && (!std::isfinite(divisor) || divisor == 0.0F)) ||
      elements == 0 ||
      (source_encoding != format::Encoding::kBF16 && source_encoding != format::Encoding::kF16 &&
       source_encoding != format::Encoding::kF32 &&
       !(source_encoding == format::Encoding::kE8M0 && fold == ScalarFold::kIdentity)) ||
      elements > std::numeric_limits<std::uint64_t>::max() / 4)
    return Bad("invalid scalar route or byte product");
  const std::uint64_t elem_size = source_encoding == format::Encoding::kF32
                                      ? 4
                                      : (source_encoding == format::Encoding::kE8M0 ? 1 : 2);
  PartRoutePlan out;
  out.input_bytes_ = elements * elem_size;
  out.output_bytes_ = elements * 4;
  out.fold_ = fold;
  out.divisor_ = divisor;
  out.source_encoding_ = source_encoding;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::PermuteFold(const HeadPermutationPlan& plan,
                                                               format::PartRole part,
                                                               ScalarFold fold) {
  auto out = Permute(plan, part);
  if (!out) return out;
  const auto enc = plan.format().encoding;
  if ((fold != ScalarFold::kNormPlusOne && fold != ScalarFold::kANegExp &&
       fold != ScalarFold::kIdentity && fold != ScalarFold::kReciprocal &&
       fold != ScalarFold::kSoftplus) ||
      (enc != format::Encoding::kBF16 && enc != format::Encoding::kF16 &&
       enc != format::Encoding::kF32))
    return Bad("a permuted fold needs a small whole BF16/F16/F32 part");
  const std::uint64_t elem_size = (enc == format::Encoding::kF32) ? 4 : 2;
  if (out->input_bytes_ % elem_size != 0 || out->input_bytes_ > elem_size * 8192)
    return Bad("a permuted fold needs a small whole BF16/F16/F32 part");
  out->output_bytes_ = (out->input_bytes_ / elem_size) * 4;
  out->fold_ = fold;
  out->source_encoding_ = enc;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::TransposeFold(const DenseTranspose& transpose,
                                                                 format::Encoding source_encoding) {
  constexpr std::uint64_t kMaxElements = std::uint64_t{1} << 18U;  // 1 MiB as F32
  if (transpose.rows == 0 || transpose.cols == 0 || transpose.rows > kMaxElements ||
      transpose.cols > kMaxElements / transpose.rows ||
      (source_encoding != format::Encoding::kBF16 && source_encoding != format::Encoding::kF16 &&
       source_encoding != format::Encoding::kF32))
    return Bad("a transposing fold needs a small whole BF16/F16/F32 table");
  const std::uint64_t elements = transpose.rows * transpose.cols;
  PartRoutePlan out;
  out.input_bytes_ = elements * (source_encoding == format::Encoding::kF32 ? 4 : 2);
  out.output_bytes_ = elements * 4;
  out.fold_ = ScalarFold::kIdentity;
  out.source_encoding_ = source_encoding;
  out.transpose_ = transpose;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::Broadcast(std::uint64_t count) {
  if (count == 0 || count > (std::uint64_t{1} << 16)) return Bad("a broadcast route's copy count");
  PartRoutePlan out;
  out.input_bytes_ = 4;
  out.output_bytes_ = 4 * count;
  out.repeat_ = count;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::ScaleAtoms(std::uint64_t rows,
                                                              std::uint64_t blocks,
                                                              std::uint64_t row_offset,
                                                              std::uint64_t total_rows,
                                                              std::uint64_t experts) {
  const bool padded_whole = (total_rows == 0 && row_offset == 0);
  if (total_rows == 0) {
    if (rows == 0 ||
        rows > std::numeric_limits<std::uint64_t>::max() - (format::kScaleAtomRows - 1))
      return Bad("scale atoms need whole 128-row atoms of a multiple of 4 scales a row");
    total_rows =
        ((rows + format::kScaleAtomRows - 1) / format::kScaleAtomRows) * format::kScaleAtomRows;
  }
  // The workspace holds two bands of 128 rows; any whole-atom width fits
  // once that size is representable (the writer sizes and funds it).
  // Padded whole tables require rows % 64 == 0 (matching NVFP4 relayout);
  // multi-expert tables pad each expert independently.
  if (rows == 0 || experts == 0 || (experts > 1 && !padded_whole) ||
      (padded_whole ? (rows % 64 != 0) : (rows % 32 != 0 || row_offset % 32 != 0)) ||
      total_rows == 0 || total_rows % format::kScaleAtomRows != 0 || row_offset > total_rows ||
      rows > total_rows - row_offset || blocks == 0 || blocks % format::kScaleAtomBlocks != 0 ||
      blocks > std::numeric_limits<std::uint64_t>::max() / (2 * format::kScaleAtomRows) ||
      total_rows > std::numeric_limits<std::uint64_t>::max() / blocks ||
      experts > std::numeric_limits<std::uint64_t>::max() / (total_rows * blocks))
    return Bad("scale atoms need whole 128-row atoms of a multiple of 4 scales a row");
  PartRoutePlan out;
  out.input_bytes_ = experts * rows * blocks;
  out.output_bytes_ = experts * (padded_whole ? total_rows : rows) * blocks;
  out.atom_blocks_ = blocks;
  if (experts > 1) {
    out.stride_ = rows * blocks;  // input bytes per expert (row_bytes_ stays 0)
  } else if (!padded_whole && (row_offset != 0 || total_rows != rows)) {
    out.lane_ = row_offset;
    out.row_bytes_ = total_rows;
  }
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::PermuteScaleAtoms(
    const HeadPermutationPlan& permutation) {
  const auto& f = permutation.format();
  if (f.encoding != format::Encoding::kMxfp8 || f.layout != format::Layout::kSplit ||
      f.shape.rank != 2 || f.stacked != 1 || f.shape.ne[1] % format::kScaleAtomRows != 0)
    return Bad("permuted scale atoms need a split MXFP8 matrix");
  auto out = ScaleAtoms(f.shape.ne[1], f.shape.ne[0] / 32);
  if (!out) return out;
  const auto band = format::kScaleAtomRows * out->atom_blocks_;
  if (out->input_bytes_ > std::numeric_limits<std::uint64_t>::max() - band)
    return Bad("permuted scale-atom workspace overflows");
  auto cursor = permutation.CursorFor(format::PartRole::kBlockScales);
  if (!cursor) return std::unexpected(cursor.error());
  out->permutation_ = *cursor;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::Strided(std::uint64_t rows,
                                                           std::uint64_t row_bytes,
                                                           std::uint64_t stride,
                                                           std::uint64_t lane) {
  if (rows == 0 || row_bytes == 0 || stride == 0 || lane > stride || row_bytes > stride - lane ||
      rows > std::numeric_limits<std::uint64_t>::max() / stride)
    return Bad("a strided route needs whole rows within their stride");
  PartRoutePlan out;
  out.input_bytes_ = out.output_bytes_ = rows * row_bytes;
  out.row_bytes_ = row_bytes;
  out.stride_ = stride;
  out.lane_ = lane;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::KvbSplit(const KvbSplitGeometry& g) {
  constexpr std::uint64_t kLimit = std::uint64_t{1} << 40;
  if (g.heads == 0 || g.nope == 0 || g.v == 0 || g.lora == 0 ||
      (g.element_bytes != 2 && g.element_bytes != 4) || g.heads > kLimit || g.nope > kLimit ||
      g.v > kLimit || g.lora > kLimit)
    return Bad("a kv_b split needs heads, widths and a 2 or 4 byte element");
  // heads * (nope + v) * lora * element_bytes, each factor below 2^40 but
  // checked in turn.
  std::uint64_t rows = g.nope + g.v;
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(g.heads, rows, &rows) ||
      __builtin_mul_overflow(rows, g.lora, &bytes) ||
      __builtin_mul_overflow(bytes, g.element_bytes, &bytes))
    return Bad("a kv_b split's size overflows");
  PartRoutePlan out;
  out.input_bytes_ = bytes;
  out.output_bytes_ = bytes / (g.nope + g.v) * (g.values ? g.v : g.nope);
  out.row_bytes_ = g.lora * g.element_bytes;
  out.kvb_ = g;
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::Csf(CsfCodec codec, std::uint64_t rows,
                                                       std::uint64_t cols, bool scale_atoms,
                                                       std::vector<std::uint32_t> exceptions) {
  if (rows == 0 || rows % 16 != 0) {
    return Bad("CSF scale rows must be a multiple of 16");
  }
  if (codec == CsfCodec::kNvfp4Csf) {
    if (cols == 0 || cols % 2 != 0) {
      return Bad("NVFP4 CSF scale cols must be a multiple of 2");
    }
  } else {
    if (cols == 0 || cols % 8 != 0) {
      return Bad("MXFP4 CSF scale cols must be a multiple of 8");
    }
  }
  if (rows > std::numeric_limits<std::uint64_t>::max() / cols || rows * cols > 0x00ffffffu) {
    return Bad("CSF scale elements exceed 24-bit exception indexing");
  }
  if (scale_atoms) {
    if (rows % format::kScaleAtomRows != 0 || cols % format::kScaleAtomBlocks != 0) {
      return Bad("scale atoms need whole 128-row atoms of a multiple of 4 scales a row");
    }
  }
  const std::uint64_t max_idx = rows * cols;
  for (std::uint32_t x : exceptions) {
    const std::uint32_t idx = x & 0x00ffffffu;
    if (idx >= max_idx) {
      return Bad("CSF exception index exceeds scale grid", Rule::kBounds);
    }
  }
  PartRoutePlan out;
  out.is_csf_ = true;
  out.csf_codec_ = codec;
  out.csf_scale_atoms_ = scale_atoms;
  out.csf_rows_ = rows;
  out.csf_cols_ = cols;
  std::ranges::sort(exceptions, [](std::uint32_t a, std::uint32_t b) {
    return (a & 0x00ffffffu) < (b & 0x00ffffffu);
  });
  for (std::size_t i = 1; i < exceptions.size(); ++i) {
    if ((exceptions[i - 1] & 0x00ffffffu) == (exceptions[i] & 0x00ffffffu)) {
      return Bad("CSF exception list contains duplicate index", Rule::kQuantization);
    }
  }
  out.csf_exceptions_ = std::make_shared<const std::vector<std::uint32_t>>(std::move(exceptions));
  out.output_bytes_ = rows * cols;
  if (codec == CsfCodec::kNvfp4Csf) {
    out.input_bytes_ = rows + ((rows * cols) / 2);
  } else {
    out.input_bytes_ = rows + ((rows * cols) / 8);
  }
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::AffineUnpack(
    const AffinePackInfo& info, std::optional<HeadPermutationPlan> permutation) {
  if (info.kind == AffinePackKind::kDeinterleaveRows) {
    if (info.k == 0 || info.n == 0 || info.scale_bytes == 0 || permutation.has_value()) {
      return Bad("invalid interleaved row unpack parameters");
    }
    PartRoutePlan out;
    out.affine_pack_ = info;
    out.row_bytes_ = info.n * info.scale_bytes;
    out.input_bytes_ = info.k * 2 * out.row_bytes_;
    out.output_bytes_ = info.k * out.row_bytes_;
    return out;
  }
  if (info.kind == AffinePackKind::kDeinterleavePlanes) {
    if (info.k == 0 || info.n == 0 || info.scale_bytes == 0 || info.planes == 0 ||
        permutation.has_value())
      return Bad("invalid interleaved plane unpack parameters");
    const std::uint64_t row_bytes = info.n * info.scale_bytes;
    if (row_bytes / info.scale_bytes != info.n ||
        info.planes > std::numeric_limits<std::uint64_t>::max() / (2 * info.k) / row_bytes)
      return Bad("interleaved plane unpack overflows", Rule::kBounds);
    // Block scales of a table relaid into scale atoms: each plane's rows
    // whole 128-row atoms, the row's scales whole 4-scale atom columns.
    if (info.scale_atoms && (info.scale_bytes != 1 || info.k % format::kScaleAtomRows != 0 ||
                             info.n % format::kScaleAtomBlocks != 0))
      return Bad("scale atoms need whole 128-row atoms of a multiple of 4 scales a row");
    PartRoutePlan out;
    out.affine_pack_ = info;
    out.row_bytes_ = row_bytes;
    out.input_bytes_ = out.output_bytes_ = info.planes * 2 * info.k * row_bytes;
    return out;
  }
  if (info.kind == AffinePackKind::kBroadcastScalar) return Broadcast(info.planes);
  if (info.kind == AffinePackKind::kTransposePlanes) {
    // Planes of one-byte elements, transposed whole: a plane is held by the
    // cursor, so a plane's bytes are bounded.
    constexpr std::uint64_t kMaxPlaneBytes = std::uint64_t{128} << 20;
    if (info.k == 0 || info.n == 0 || info.planes == 0 || info.cols_taken == 0 ||
        info.scale_bytes != 1 || permutation.has_value() || info.col_begin > info.n ||
        info.cols_taken > info.n - info.col_begin)
      return Bad("invalid plane transpose parameters");
    if (info.k > kMaxPlaneBytes / info.n)
      return Bad("a transposed plane exceeds the cursor's bound", Rule::kBounds);
    if (info.planes > std::numeric_limits<std::uint64_t>::max() / (info.k * info.n))
      return Bad("plane transpose input overflows", Rule::kBounds);
    if (info.scale_atoms &&
        (info.cols_taken % format::kScaleAtomRows != 0 || info.k % format::kScaleAtomBlocks != 0))
      return Bad("scale atoms need whole 128-row atoms of a multiple of 4 scales a row");
    PartRoutePlan out;
    out.affine_pack_ = info;
    out.row_bytes_ = info.k;
    out.input_bytes_ = info.planes * info.k * info.n;
    out.output_bytes_ = info.planes * info.cols_taken * info.k;
    return out;
  }
  if (info.k == 0 || info.n == 0) {
    return Bad("affine unpack dimensions must be positive");
  }
  if (info.input_order &&
      (info.input_order->size() != info.k ||
       (info.kind != AffinePackKind::kGptqCodes && info.kind != AffinePackKind::kRowPackedCodes &&
        info.kind != AffinePackKind::kInputOrder) ||
       permutation.has_value())) {
    return Bad("an input order needs act-order codes or a g_idx of K entries, unpermuted heads");
  }
  if (info.kind == AffinePackKind::kInputOrder) {
    if (!info.input_order || info.k > std::numeric_limits<std::uint32_t>::max() ||
        info.group == 0 || info.k % info.group != 0) {
      return Bad("invalid input order route parameters");
    }
    PartRoutePlan out;
    out.affine_pack_ = info;
    out.input_bytes_ = out.output_bytes_ = out.row_bytes_ = info.k * 4;
    return out;
  }
  if (info.group != 32 && info.group != 64 && info.group != 128) {
    return Bad("affine unpack group size must be 32, 64, or 128");
  }
  if (info.k % info.group != 0) {
    return Bad("affine unpack K must be a multiple of group size");
  }
  if (info.bits != 4 && info.bits != 8) {
    return Bad("affine unpack bits must be 4 or 8");
  }
  if (info.kind == AffinePackKind::kAwqCodes || info.kind == AffinePackKind::kAwqZeros) {
    if (info.bits != 4 || info.n % 8 != 0) {
      return Bad("AWQ requires 4 bits and N multiple of 8");
    }
  } else if (info.kind == AffinePackKind::kGptqCodes || info.kind == AffinePackKind::kGptqZeros) {
    const auto p = 32U / info.bits;
    if (info.n % p != 0 || info.k % p != 0) {
      return Bad("GPTQ requires N and K multiple of 32 / bits");
    }
  } else if (info.kind == AffinePackKind::kRowPackedCodes) {
    const auto p = 32U / info.bits;
    if (info.k % p != 0) {
      return Bad("Row-packed codes require K multiple of 32 / bits");
    }
  } else if (info.kind == AffinePackKind::kTransposeScales) {
    if (info.scale_bytes != 2 && info.scale_bytes != 4) {
      return Bad("scale_bytes must be 2 or 4");
    }
  }

  const std::uint64_t K = info.k;
  const std::uint64_t N = info.n;
  const std::uint64_t G = K / info.group;
  PartRoutePlan out;
  out.affine_pack_ = info;

  format::PartRole role = format::PartRole::kCodes;
  switch (info.kind) {
    case AffinePackKind::kAwqCodes:
      out.input_bytes_ = K * (N / 8) * 4;
      out.row_bytes_ = K / 2;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kCodes;
      break;
    case AffinePackKind::kAwqZeros:
      out.input_bytes_ = G * (N / 8) * 4;
      out.row_bytes_ = ((G * 4) + 7) / 8;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kZeros;
      break;
    case AffinePackKind::kGptqCodes: {
      const auto p = 32U / info.bits;
      out.input_bytes_ = (K / p) * N * 4;
      out.row_bytes_ = K * info.bits / 8;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kCodes;
      break;
    }
    case AffinePackKind::kRowPackedCodes: {
      const auto p = 32U / info.bits;
      out.input_bytes_ = N * (K / p) * 4;
      out.row_bytes_ = K * info.bits / 8;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kCodes;
      break;
    }
    case AffinePackKind::kGptqZeros: {
      const auto p = 32U / info.bits;
      out.input_bytes_ = G * (N / p) * 4;
      out.row_bytes_ = ((G * info.bits) + 7) / 8;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kZeros;
      break;
    }
    case AffinePackKind::kTransposeScales:
      out.input_bytes_ = G * N * info.scale_bytes;
      out.row_bytes_ = G * info.scale_bytes;
      out.output_bytes_ = N * out.row_bytes_;
      role = format::PartRole::kBlockScales;
      break;
    case AffinePackKind::kDeinterleaveRows:
    case AffinePackKind::kDeinterleavePlanes:
    case AffinePackKind::kInputOrder:
    case AffinePackKind::kTransposePlanes:
    case AffinePackKind::kBroadcastScalar:
      return Bad("invalid interleaved row unpack parameters");
  }

  if (permutation) {
    auto cursor = permutation->CursorFor(role);
    if (!cursor) return std::unexpected(cursor.error());
    out.permutation_ = *cursor;
  }
  return out;
}

std::expected<PartRoutePlan, Error> PartRoutePlan::Quantize(format::Encoding source_encoding,
                                                            format::Encoding target_encoding,
                                                            std::uint64_t rows,
                                                            std::uint64_t cols) {
  if (source_encoding != format::Encoding::kBF16 && source_encoding != format::Encoding::kF16 &&
      source_encoding != format::Encoding::kF32)
    return Bad("quantize route source must be BF16, F16 or F32", Rule::kQuantization);
  if (target_encoding != format::Encoding::kQ4_K && target_encoding != format::Encoding::kQ4_0 &&
      target_encoding != format::Encoding::kQ4_1)
    return Bad("quantize route target must be Q4_K, Q4_0 or Q4_1", Rule::kQuantization);
  const auto& target_info = format::Info(target_encoding);
  if (rows == 0 || cols == 0 || cols % target_info.block_elements != 0)
    return Bad("quantize route shape is not a positive multiple of the block size",
               Rule::kQuantization);
  const std::uint64_t elem_bytes = source_encoding == format::Encoding::kF32 ? 4U : 2U;
  std::uint64_t total_elems = 0;
  std::uint64_t in_bytes = 0;
  std::uint64_t out_bytes = 0;
  if (__builtin_mul_overflow(rows, cols, &total_elems) ||
      __builtin_mul_overflow(total_elems, elem_bytes, &in_bytes) ||
      __builtin_mul_overflow(total_elems / target_info.block_elements, target_info.block_bytes,
                             &out_bytes))
    return Bad("quantize route byte count overflows");
  PartRoutePlan out;
  out.input_bytes_ = in_bytes;
  out.output_bytes_ = out_bytes;
  out.source_encoding_ = source_encoding;
  if (target_encoding == format::Encoding::kQ4_K) {
    out.quantize_target_ = 1U;
  } else if (target_encoding == format::Encoding::kQ4_1) {
    out.quantize_target_ = 3U;
  } else {
    out.quantize_target_ = 2U;
  }
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::MistralUe8m0(std::uint64_t elements,
                                                                std::uint64_t rows,
                                                                std::uint64_t blocks,
                                                                std::uint64_t row_offset,
                                                                std::uint64_t total_rows) {
  if (elements == 0) return Bad("Mistral UE8M0 scale route is empty", Rule::kQuantization);
  std::uint64_t in_bytes = 0;
  if (__builtin_mul_overflow(elements, std::uint64_t{4}, &in_bytes)) {
    return Bad("Mistral UE8M0 scale route byte count overflows");
  }
  PartRoutePlan out;
  out.input_bytes_ = in_bytes;
  out.output_bytes_ = elements;
  out.source_encoding_ = format::Encoding::kF32;
  out.quantize_target_ = 4U;
  if (blocks != 0 || rows != 0) {
    if (total_rows == 0) total_rows = rows;
    std::uint64_t prod = 0;
    std::uint64_t band = 0;
    if (rows == 0 || blocks == 0 || rows % 32 != 0 || row_offset % 32 != 0 || total_rows == 0 ||
        total_rows % format::kScaleAtomRows != 0 || row_offset > total_rows ||
        rows > total_rows - row_offset || blocks % format::kScaleAtomBlocks != 0 ||
        __builtin_mul_overflow(rows, blocks, &prod) || prod != elements ||
        __builtin_mul_overflow(format::kScaleAtomRows, blocks, &band) ||
        band > std::numeric_limits<std::uint64_t>::max() / 2U ||
        2U * band > std::numeric_limits<std::uint64_t>::max() - 4U) {
      return Bad("Mistral UE8M0 scale-atom route geometry is invalid", Rule::kQuantization);
    }
    out.atom_blocks_ = blocks;
    if (row_offset != 0 || total_rows != rows) {
      out.lane_ = row_offset;
      out.row_bytes_ = total_rows;
    }
  }
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::MistralMxfp8Codes(
    std::uint64_t elements, std::shared_ptr<const std::vector<std::uint32_t>> qscales) {
  if (elements == 0 || (elements % kMxBlockElements) != 0 || !qscales ||
      qscales->size() != elements / kMxBlockElements) {
    return Bad("Mistral MXFP8 code route lacks matching block-32 qscales", Rule::kQuantization);
  }
  for (std::size_t b = 0; b < qscales->size(); ++b) {
    if (auto ok = ValidateUe8m0ScaleBits((*qscales)[b]); !ok) {
      return std::unexpected(
          Error{.rule = Rule::kQuantization, .reason = ok.error().reason, .item = b});
    }
  }
  std::uint64_t in_bytes = 0;
  if (__builtin_mul_overflow(elements, std::uint64_t{2}, &in_bytes)) {
    return Bad("Mistral MXFP8 code route byte count overflows");
  }
  PartRoutePlan out;
  out.input_bytes_ = in_bytes;
  out.output_bytes_ = elements;
  out.source_encoding_ = format::Encoding::kBF16;
  out.quantize_target_ = 5U;
  out.csf_exceptions_ = std::move(qscales);  // shares the aux u32 slot (disjoint from is_csf_)
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::MistralMxfp4Blocks(
    std::uint64_t code_bytes, std::shared_ptr<const std::vector<std::uint8_t>> scales) {
  if (code_bytes == 0 || (code_bytes % kMxfp4PackedBytesPerBlock) != 0 || !scales ||
      scales->size() != code_bytes / kMxfp4PackedBytesPerBlock) {
    return Bad("Mistral MXFP4 block route lacks matching E8M0 scales", Rule::kQuantization);
  }
  for (std::size_t b = 0; b < scales->size(); ++b) {
    if ((*scales)[b] == 0xFFU) {
      return std::unexpected(Error{.rule = Rule::kQuantization,
                                   .reason = "Mistral MXFP4 expert scale contains NaN E8M0 (0xFF)",
                                   .item = b});
    }
  }
  std::uint64_t out_bytes = 0;
  if (__builtin_mul_overflow(code_bytes / kMxfp4PackedBytesPerBlock,
                             std::uint64_t{kMxfp4GgmlBlockBytes}, &out_bytes)) {
    return Bad("Mistral MXFP4 block route output size overflows");
  }
  PartRoutePlan out;
  out.input_bytes_ = code_bytes;
  out.output_bytes_ = out_bytes;
  out.source_encoding_ = format::Encoding::kMxfp4;
  out.quantize_target_ = 6U;
  out.csf_exceptions_ = std::move(scales);
  return out;
}
std::expected<PartRoutePlan, Error> PartRoutePlan::MistralMxfp4BlocksDeferred(
    std::uint64_t code_bytes, std::uint64_t scale_bytes) {
  if (code_bytes == 0 || (code_bytes % kMxfp4PackedBytesPerBlock) != 0 ||
      scale_bytes != code_bytes / kMxfp4PackedBytesPerBlock) {
    return Bad("Mistral MXFP4 deferred block route geometry disagrees", Rule::kQuantization);
  }
  std::uint64_t out_bytes = 0;
  if (__builtin_mul_overflow(scale_bytes, std::uint64_t{kMxfp4GgmlBlockBytes}, &out_bytes)) {
    return Bad("Mistral MXFP4 block route output size overflows");
  }
  PartRoutePlan out;
  out.input_bytes_ = code_bytes;
  out.output_bytes_ = out_bytes;
  out.source_encoding_ = format::Encoding::kMxfp4;
  out.quantize_target_ = 6U;
  return out;
}
bool PartRouteExecution::needs_mistral_mxfp4_scales() const {
  return quantize_target_ == 6U && (!csf_ || !csf_->mxfp4_scales);
}
std::expected<void, Error> PartRouteExecution::SetMistralMxfp4Scales(
    std::shared_ptr<const std::vector<std::uint8_t>> scales) {
  if (quantize_target_ != 6U || !scales ||
      scales->size() != input_bytes_ / kMxfp4PackedBytesPerBlock) {
    return Bad("Mistral MXFP4 deferred scales size mismatch", Rule::kQuantization);
  }
  for (std::size_t b = 0; b < scales->size(); ++b) {
    if ((*scales)[b] == 0xFFU) {
      return std::unexpected(Error{.rule = Rule::kQuantization,
                                   .reason = "Mistral MXFP4 expert scale contains NaN E8M0 (0xFF)",
                                   .item = b});
    }
  }
  if (!csf_) csf_ = std::make_unique<CsfExecution>();
  csf_->mxfp4_scales = std::move(scales);
  return {};
}
void PartRouteExecution::ClearMistralMxfp4Scales() {
  if (csf_) csf_->mxfp4_scales.reset();
}
std::uint64_t PartRouteExecution::held_bytes() const {
  if (!affine_unpack_) return 0;
  if (affine_unpack_->info.kind == AffinePackKind::kDeinterleavePlanes) {
    // Scale atoms: a group of 256 source rows (two planes' bands) and one
    // band's atoms.
    return affine_unpack_->info.scale_atoms ? 3 * format::kScaleAtomRows * row_bytes_ : 0;
  }
  if (affine_unpack_->info.kind != AffinePackKind::kTransposePlanes) return 0;
  const auto& pack = affine_unpack_->info;
  const std::uint64_t band_rows =
      pack.scale_atoms ? format::kScaleAtomRows
                       : std::min<std::uint64_t>(pack.cols_taken,
                                                 std::max<std::uint64_t>(1, (1U << 20) / pack.k));
  return (pack.k * pack.n) + (band_rows * pack.k * (pack.scale_atoms ? 2 : 1));
}
std::uint64_t PartRoutePlan::workspace_bytes() const {
  if (quantize_target_ == 4U) {
    return atom_blocks_ != 0 ? 4U + (2U * format::kScaleAtomRows * atom_blocks_) : 4U + 64U;
  }
  if (quantize_target_ == 5U) return 2U + 64U;
  if (quantize_target_ == 6U) {
    return kMxfp4PackedBytesPerBlock + (kMxfp4BatchBlocks * kMxfp4GgmlBlockBytes);
  }
  if (quantize_target_ != 0) {
    const auto& info = format::Info(QuantizeEncodingOf(quantize_target_));
    const std::uint64_t elem_bytes = source_encoding_ == format::Encoding::kF32 ? 4U : 2U;
    return (info.block_elements * elem_bytes) + (kQuantizeBatchBlocks * info.block_bytes);
  }
  if (affine_pack_) {
    if (affine_pack_->kind == AffinePackKind::kDeinterleaveRows ||
        affine_pack_->kind == AffinePackKind::kDeinterleavePlanes ||
        affine_pack_->kind == AffinePackKind::kTransposePlanes)
      return 0;
    return input_bytes_ + (permutation_ ? output_bytes_ : row_bytes_);
  }
  if (is_csf_) {
    const std::uint64_t step_rows = csf_scale_atoms_ ? 128 : 16;
    const std::uint64_t tile_bytes = csf_codec_ == CsfCodec::kNvfp4Csf
                                         ? 16 + (16 * (csf_cols_ / 2))
                                         : 16 + (16 * (csf_cols_ / 8));
    const std::uint64_t step_in = (step_rows / 16) * tile_bytes;
    const std::uint64_t step_out = step_rows * csf_cols_;
    return csf_scale_atoms_ ? (step_in + (2 * step_out)) : (step_in + step_out);
  }
  if (kvb_) return kvb_->values ? 0 : 2 * kvb_->nope * row_bytes_;
  if (atom_blocks_ != 0)
    return (permutation_ ? input_bytes_ : format::kScaleAtomRows * atom_blocks_) +
           (format::kScaleAtomRows * atom_blocks_);
  if (fold_ && permutation_) return input_bytes_ + output_bytes_;
  if (transpose_) return output_bytes_;
  return fold_ ? 4 : 0;
}
std::expected<PartRouteExecution, Error> PartRoutePlan::Start(
    std::span<std::byte> workspace) const {
  if (quantize_target_ != 0 && workspace.size() < workspace_bytes())
    return Bad("quantize route workspace was not provided");
  if (is_csf_ && workspace.size() < workspace_bytes())
    return Bad("CSF route workspace was not provided");
  if (affine_pack_ && workspace.size() < workspace_bytes())
    return Bad("affine unpack route workspace was not provided");
  if (fold_ && workspace.size() < 4) return Bad("scalar route workspace was not provided");
  if (fold_ && permutation_ && workspace.size() < input_bytes_ + output_bytes_)
    return Bad("permuted fold workspace was not provided");
  if (transpose_ && workspace.size() < output_bytes_)
    return Bad("transposing fold workspace was not provided");
  if (atom_blocks_ != 0 && workspace.size() < workspace_bytes())
    return Bad("scale-atom route workspace was not provided");
  if (kvb_ && workspace.size() < workspace_bytes())
    return Bad("kv_b split route workspace was not provided");
  PartRouteExecution out;
  out.kvb_ = kvb_;
  out.input_bytes_ = input_bytes_;
  out.output_bytes_ = output_bytes_;
  out.permutation_ = permutation_;
  out.fold_ = fold_;
  out.divisor_ = divisor_;
  out.atom_blocks_ = atom_blocks_;
  out.repeat_ = static_cast<std::uint32_t>(repeat_);
  out.row_bytes_ = row_bytes_;
  out.stride_ = stride_;
  out.lane_ = lane_;
  if (transpose_) {
    out.transpose_ = transpose_->reversed ? 2 : 1;
    out.lane_ = transpose_->rows;
    out.row_bytes_ = transpose_->cols;
  }
  out.source_encoding_ = source_encoding_;
  out.trim_zero_tail_ = trim_zero_tail_;
  out.quantize_target_ = quantize_target_;
  if (quantize_target_ == 5U) {
    out.csf_ = std::make_unique<CsfExecution>();
    out.csf_->exceptions =
        std::static_pointer_cast<const std::vector<std::uint32_t>>(csf_exceptions_);
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else if (quantize_target_ == 6U) {
    out.csf_ = std::make_unique<CsfExecution>();
    out.csf_->mxfp4_scales =
        std::static_pointer_cast<const std::vector<std::uint8_t>>(csf_exceptions_);
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else if (quantize_target_ != 0) {
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else if (affine_pack_) {
    out.affine_unpack_ = std::make_unique<AffineUnpackExecution>(*affine_pack_);
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else if (is_csf_) {
    out.csf_ = std::make_unique<CsfExecution>();
    out.csf_->exceptions =
        std::static_pointer_cast<const std::vector<std::uint32_t>>(csf_exceptions_);
    out.csf_->codec = csf_codec_;
    out.csf_->scale_atoms = csf_scale_atoms_;
    out.csf_->rows = csf_rows_;
    out.csf_->cols = csf_cols_;
    out.csf_->step_rows = csf_scale_atoms_ ? 128 : 16;
    const std::uint64_t tile_bytes = csf_codec_ == CsfCodec::kNvfp4Csf
                                         ? 16 + (16 * (csf_cols_ / 2))
                                         : 16 + (16 * (csf_cols_ / 8));
    out.csf_->step_in = (out.csf_->step_rows / 16) * tile_bytes;
    out.csf_->step_out = out.csf_->step_rows * csf_cols_;
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else if (kvb_ || transpose_) {
    out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  } else {
    if (fold_) out.workspace_ = workspace.first(std::min<std::size_t>(workspace.size(), 65536));
    if (atom_blocks_ != 0)
      out.workspace_ = workspace.first(static_cast<std::size_t>(workspace_bytes()));
  }
  return out;
}
PartRouteExecution::~PartRouteExecution() = default;
PartRouteExecution::PartRouteExecution(PartRouteExecution&& other) noexcept {
  *this = std::move(other);
}
PartRouteExecution& PartRouteExecution::operator=(PartRouteExecution&& other) noexcept {
  // A sink can hold this cursor's address. Never replace the bounds or
  // progress underneath its active Consume, even with a fresh source.
  if (busy_) {
    failed_ = true;
    return *this;
  }
  if (this == &other) return *this;
  input_bytes_ = other.input_bytes_;
  output_bytes_ = other.output_bytes_;
  received_ = other.received_;
  acknowledged_ = other.acknowledged_;
  permutation_ = other.permutation_;
  fold_ = other.fold_;
  divisor_ = other.divisor_;
  source_encoding_ = other.source_encoding_;
  atom_blocks_ = other.atom_blocks_;
  repeat_ = other.repeat_;
  row_bytes_ = other.row_bytes_;
  stride_ = other.stride_;
  lane_ = other.lane_;
  kvb_ = other.kvb_;
  transpose_ = other.transpose_;
  csf_ = std::move(other.csf_);
  affine_unpack_ = std::move(other.affine_unpack_);
  workspace_ = other.workspace_;
  carry_ = other.carry_;
  carried_ = other.carried_;
  failed_ = other.failed_ || other.busy_;
  busy_ = false;
  trim_zero_tail_ = other.trim_zero_tail_;
  quantize_target_ = other.quantize_target_;
  quantize_carried_ = other.quantize_carried_;
  other.failed_ = true;
  other.workspace_ = {};
  return *this;
}
// NOLINTNEXTLINE(readability-function-size)
std::expected<void, Error> PartRouteExecution::Consume(std::uint64_t offset,
                                                       std::span<const std::byte> input,
                                                       const PartSink& sink) {
  if (failed_ || busy_) {
    failed_ = true;
    return Bad("part route is cancelled, moved, busy or failed");
  }
  if (!sink || offset != received_ || received_ > input_bytes_ ||
      input.size() > input_bytes_ - received_ || Overlap(input, workspace_)) {
    failed_ = true;
    return Bad("part route input is not the next disjoint bounded span");
  }
  // Poison while inside a callback as well: a callback cannot reenter this
  // cursor, acknowledge it early or recover an ambiguous partial write.
  busy_ = true;
  struct Guard {
    bool& busy;
    bool& failed;
    bool complete = false;
    Guard(bool& busy_in, bool& failed_in) : busy(busy_in), failed(failed_in) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&&) = delete;
    Guard& operator=(Guard&&) = delete;
    void Complete() { complete = true; }
    ~Guard() {
      busy = false;
      if (!complete) failed = true;
    }
  } guard(busy_, failed_);
  const auto emit = [&](std::uint64_t at, std::span<const std::byte> bytes) {
    auto result = sink(at, bytes);
    if (!result) return result;
    if (failed_) return std::expected<void, Error>(Bad("part route cancelled during its sink"));
    return result;
  };
  if (affine_unpack_) {
    if (affine_unpack_->info.kind == AffinePackKind::kTransposePlanes) {
      auto& state = *affine_unpack_;
      const auto& pack = state.info;
      const std::uint64_t plane_bytes = pack.k * pack.n;
      const std::uint64_t band_rows =
          pack.scale_atoms ? format::kScaleAtomRows
                           : std::min<std::uint64_t>(
                                 pack.cols_taken, std::max<std::uint64_t>(1, (1U << 20) / pack.k));
      while (!input.empty()) {
        const std::uint64_t at = received_ % plane_bytes;
        if (!state.plane) {
          state.plane =
              std::make_unique_for_overwrite<std::byte[]>(  // NOLINT(modernize-avoid-c-arrays)
                  static_cast<std::size_t>(plane_bytes));
          state.rows =
              std::make_unique_for_overwrite<std::byte[]>(  // NOLINT(modernize-avoid-c-arrays)
                  static_cast<std::size_t>(band_rows * pack.k));
          if (pack.scale_atoms)
            state.atoms =
                std::make_unique_for_overwrite<std::byte[]>(  // NOLINT(modernize-avoid-c-arrays)
                    static_cast<std::size_t>(band_rows * pack.k));
        }
        const auto count =
            static_cast<std::size_t>(std::min<std::uint64_t>(input.size(), plane_bytes - at));
        std::memcpy(state.plane.get() + at, input.data(), count);
        received_ += count;
        input = input.subspan(count);
        if (received_ % plane_bytes != 0) continue;
        // The plane is whole: each output row n is column n of the input rows.
        const std::uint64_t plane_index = (received_ / plane_bytes) - 1;
        const std::byte* plane = state.plane.get();
        for (std::uint64_t c0 = 0; c0 < pack.cols_taken; c0 += band_rows) {
          const std::uint64_t m = std::min(band_rows, pack.cols_taken - c0);
          std::byte* rows = state.rows.get();
          for (std::uint64_t j = 0; j < pack.k; ++j) {
            const std::byte* column = plane + (j * pack.n) + pack.col_begin + c0;
            for (std::uint64_t i = 0; i < m; ++i) rows[(i * pack.k) + j] = column[i];
          }
          const std::byte* out = rows;
          if (pack.scale_atoms) {
            std::byte* atoms = state.atoms.get();
            for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r)
              for (std::uint64_t b = 0; b < pack.k; ++b)
                atoms[format::ScaleAtomOffset(r, b, pack.k)] = rows[(r * pack.k) + b];
            out = atoms;
          }
          const std::uint64_t bytes = m * pack.k;
          if (auto ok = emit(((plane_index * pack.cols_taken) + c0) * pack.k,
                             std::span(out, static_cast<std::size_t>(bytes)));
              !ok)
            return ok;
          acknowledged_ += bytes;
        }
        if (received_ == input_bytes_) {
          state.plane.reset();
          state.rows.reset();
          state.atoms.reset();
        }
      }
      guard.Complete();
      return {};
    }
    if (affine_unpack_->info.kind == AffinePackKind::kDeinterleaveRows ||
        affine_unpack_->info.kind == AffinePackKind::kDeinterleavePlanes) {
      const auto take =
          std::min<std::size_t>(input.size(), static_cast<std::size_t>(input_bytes_ - received_));
      const std::uint64_t parity = affine_unpack_->info.odd_rows ? 1U : 0U;
      // kDeinterleavePlanes keeps every row: plane p's row r at
      // p * 2k + (r % 2) * k + r / 2.
      const bool planes = affine_unpack_->info.kind == AffinePackKind::kDeinterleavePlanes;
      const std::uint64_t half = affine_unpack_->info.k;
      if (planes && affine_unpack_->info.scale_atoms) {
        // Block scales into scale atoms: the de-interleaved rows of a group
        // of 256 source rows (128 of each plane; 2 · half is a multiple of
        // 256, so a group never straddles a plane pair) gathered into two
        // 128-row bands, each swizzled (format::ScaleAtomOffset) and emitted
        // at its plane's rows, whose atoms are one contiguous span.
        auto& state = *affine_unpack_;
        const std::uint64_t n = row_bytes_;
        constexpr std::uint64_t kBand = format::kScaleAtomRows;
        const std::uint64_t group_bytes = 2 * kBand * n;
        if (!state.rows) {
          state.rows =
              std::make_unique_for_overwrite<std::byte[]>(  // NOLINT(modernize-avoid-c-arrays)
                  static_cast<std::size_t>(group_bytes));
          state.atoms =
              std::make_unique_for_overwrite<std::byte[]>(  // NOLINT(modernize-avoid-c-arrays)
                  static_cast<std::size_t>(kBand * n));
        }
        std::uint64_t pos = received_;
        const std::uint64_t end = received_ + take;
        while (pos < end) {
          const std::uint64_t group = pos / group_bytes;
          const std::uint64_t in_group = pos % group_bytes;
          const std::uint64_t step = std::min(end - pos, group_bytes - in_group);
          for (std::uint64_t done = 0; done < step;) {
            const std::uint64_t at = in_group + done;
            const std::uint64_t local_row = at / n;
            const std::uint64_t in_row = at % n;
            const std::uint64_t piece = std::min(step - done, n - in_row);
            const std::uint64_t dst = ((((local_row & 1U) * kBand) + (local_row / 2)) * n) + in_row;
            std::memcpy(state.rows.get() + dst,
                        input.data() + static_cast<std::size_t>((pos - received_) + done),
                        static_cast<std::size_t>(piece));
            done += piece;
          }
          pos += step;
          if (in_group + step != group_bytes) continue;
          const std::uint64_t first = group * 2 * kBand;  // the group's first source row
          const std::uint64_t pair = first / (2 * half);
          const std::uint64_t within = (first % (2 * half)) / 2;
          for (std::uint64_t p = 0; p < 2; ++p) {
            const std::byte* rows = state.rows.get() + (p * kBand * n);
            std::byte* atoms = state.atoms.get();
            for (std::uint64_t r = 0; r < kBand; ++r)
              for (std::uint64_t b = 0; b < n; ++b)
                atoms[format::ScaleAtomOffset(r, b, n)] = rows[(r * n) + b];
            const std::uint64_t dst_row = (pair * 2 * half) + (p * half) + within;
            if (auto ok = emit(dst_row * n, std::span(atoms, static_cast<std::size_t>(kBand * n)));
                !ok)
              return ok;
            acknowledged_ += kBand * n;
          }
        }
        received_ += take;
        guard.Complete();
        return {};
      }
      std::array<std::byte, 65536> buf{};
      std::size_t buf_used = 0;
      std::uint64_t buf_dst = 0;
      std::uint64_t pos = received_;
      const std::uint64_t end = received_ + take;
      while (pos < end) {
        const std::uint64_t row_idx = pos / row_bytes_;
        const std::uint64_t in_row = pos % row_bytes_;
        const std::uint64_t step = std::min<std::uint64_t>(end - pos, row_bytes_ - in_row);
        if (planes || (row_idx & 1U) == parity) {
          const std::uint64_t dst_row = planes ? ((row_idx / (2 * half)) * 2 * half) +
                                                     ((row_idx & 1U) * half) +
                                                     ((row_idx % (2 * half)) / 2U)
                                               : row_idx / 2U;
          const std::uint64_t dst = (dst_row * row_bytes_) + in_row;
          std::uint64_t copied = 0;
          while (copied < step) {
            if (buf_used > 0 && (buf_dst + buf_used != dst + copied || buf_used == buf.size())) {
              if (auto ok = emit(buf_dst, std::span(buf).first(buf_used)); !ok) return ok;
              acknowledged_ += buf_used;
              buf_used = 0;
            }
            if (buf_used == 0) buf_dst = dst + copied;
            const std::size_t chunk = std::min<std::size_t>(static_cast<std::size_t>(step - copied),
                                                            buf.size() - buf_used);
            std::memcpy(buf.data() + buf_used,
                        input.data() + static_cast<std::size_t>((pos - received_) + copied), chunk);
            buf_used += chunk;
            copied += chunk;
          }
        }
        pos += step;
      }
      if (buf_used > 0) {
        if (auto ok = emit(buf_dst, std::span(buf).first(buf_used)); !ok) return ok;
        acknowledged_ += buf_used;
      }
      received_ += take;
      guard.Complete();
      return {};
    }
    const auto take =
        std::min<std::size_t>(input.size(), static_cast<std::size_t>(input_bytes_ - received_));
    std::memcpy(workspace_.data() + received_, input.data(), take);
    received_ += take;
    input = input.subspan(take);
    if (received_ < input_bytes_) {
      guard.Complete();
      return {};
    }

    const auto& pack = affine_unpack_->info;
    const auto K = pack.k;
    const auto N = pack.n;
    const auto G = K / pack.group;
    const auto bits = pack.bits;
    constexpr std::array<unsigned, 8> kAwqInv = {0, 4, 1, 5, 2, 6, 3, 7};
    const std::byte* in = workspace_.data();

    if (pack.kind == AffinePackKind::kInputOrder) {
      // The g_idx read now must give the order the codes were stored in.
      const auto order =
          GidxInputOrder(std::span(in, static_cast<std::size_t>(input_bytes_)), K, pack.group);
      if (!order || *order != *pack.input_order) {
        return Bad("act-order g_idx changed since the checkpoint was read", Rule::kIo);
      }
      auto out_buf = workspace_.subspan(static_cast<std::size_t>(input_bytes_),
                                        static_cast<std::size_t>(row_bytes_));
      for (std::uint64_t i = 0; i < K; ++i) {
        const std::uint32_t v = (*order)[static_cast<std::size_t>(i)];
        for (std::uint64_t b = 0; b < 4; ++b) {
          out_buf[static_cast<std::size_t>((4 * i) + b)] = static_cast<std::byte>(v >> (8U * b));
        }
      }
      if (auto ok = emit(0, out_buf); !ok) return ok;
      acknowledged_ = output_bytes_;
      guard.Complete();
      return {};
    }
    // An act-order weight's row in stored order: code i is the source's
    // code order[i] (4- or 8-bit codes, a little-endian bit stream).
    std::vector<std::byte> source_row;
    const auto reorder = [&](std::span<std::byte> out_row) {
      if (!pack.input_order) return;
      source_row.assign(out_row.begin(), out_row.end());
      const auto& order = *pack.input_order;
      if (bits == 8U) {
        for (std::uint64_t i = 0; i < K; ++i) out_row[i] = source_row[order[i]];
        return;
      }
      for (std::uint64_t i = 0; i < K; ++i) {
        const auto c = order[i];
        const auto code = (std::to_integer<unsigned>(source_row[c / 2U]) >> ((c % 2U) * 4U)) & 0xFU;
        const auto keep =
            std::to_integer<unsigned>(out_row[i / 2U]) & ((i % 2U) != 0 ? 0x0FU : 0xF0U);
        out_row[i / 2U] = static_cast<std::byte>(keep | (code << ((i % 2U) * 4U)));
      }
    };

    const auto unpack_row = [&](std::uint64_t n, std::span<std::byte> out_row) {
      switch (pack.kind) {
        case AffinePackKind::kAwqCodes: {
          const auto c = n / 8U;
          const auto shift = kAwqInv[n % 8U] * 4U;
          for (std::uint64_t j = 0; j < K / 2U; ++j) {
            const auto k0 = 2U * j;
            const auto k1 = k0 + 1U;
            const auto w0 = ReadU32Le(in + (((k0 * (N / 8U)) + c) * 4U));
            const auto w1 = ReadU32Le(in + (((k1 * (N / 8U)) + c) * 4U));
            const auto nib0 = (w0 >> shift) & 0x0FU;
            const auto nib1 = (w1 >> shift) & 0x0FU;
            out_row[j] = static_cast<std::byte>(nib0 | (nib1 << 4U));
          }
          break;
        }
        case AffinePackKind::kAwqZeros: {
          const auto c = n / 8U;
          const auto shift = kAwqInv[n % 8U] * 4U;
          std::memset(out_row.data(), 0, static_cast<std::size_t>(row_bytes_));
          for (std::uint64_t g = 0; g < G; ++g) {
            const auto w = ReadU32Le(in + (((g * (N / 8U)) + c) * 4U));
            const auto zp = (w >> shift) & 0x0FU;
            if ((g & 1U) == 0U) {
              out_row[g / 2U] = static_cast<std::byte>(zp);
            } else {
              out_row[g / 2U] = static_cast<std::byte>(
                  std::to_integer<std::uint8_t>(out_row[g / 2U]) | (zp << 4U));
            }
          }
          break;
        }
        case AffinePackKind::kGptqCodes: {
          const auto P = 32U / bits;
          auto* out_words = reinterpret_cast<std::uint32_t*>(out_row.data());
          for (std::uint64_t w_idx = 0; w_idx < K / P; ++w_idx) {
            out_words[w_idx] = ReadU32Le(in + (((w_idx * N) + n) * 4U));
          }
          reorder(out_row);
          break;
        }
        case AffinePackKind::kRowPackedCodes: {
          std::memcpy(out_row.data(), in + (n * row_bytes_), static_cast<std::size_t>(row_bytes_));
          reorder(out_row);
          break;
        }
        case AffinePackKind::kGptqZeros: {
          const auto P = 32U / bits;
          const auto c = n / P;
          const auto p = n % P;
          const auto shift = p * bits;
          const bool row_packed = pack.row_packed_zeros;
          if (bits == 4U) {
            std::memset(out_row.data(), 0, static_cast<std::size_t>(row_bytes_));
            for (std::uint64_t g = 0; g < G; ++g) {
              const auto word_idx = row_packed ? ((c * G) + g) : ((g * (N / P)) + c);
              const auto w = ReadU32Le(in + (word_idx * 4U));
              const auto raw_zp = (w >> shift) & 0x0FU;
              const auto zp = (raw_zp + (pack.gptq_v1_offset ? 1U : 0U)) & 0x0FU;
              if ((g & 1U) == 0U) {
                out_row[g / 2U] = static_cast<std::byte>(zp);
              } else {
                out_row[g / 2U] = static_cast<std::byte>(
                    std::to_integer<std::uint8_t>(out_row[g / 2U]) | (zp << 4U));
              }
            }
          } else {
            for (std::uint64_t g = 0; g < G; ++g) {
              const auto word_idx = row_packed ? ((c * G) + g) : ((g * (N / P)) + c);
              const auto w = ReadU32Le(in + (word_idx * 4U));
              const auto raw_zp = (w >> shift) & 0xFFU;
              const auto zp = (raw_zp + (pack.gptq_v1_offset ? 1U : 0U)) & 0xFFU;
              out_row[g] = static_cast<std::byte>(zp);
            }
          }
          break;
        }
        case AffinePackKind::kTransposeScales: {
          if (pack.scale_bytes == 2U) {
            auto* out_scales = reinterpret_cast<std::uint16_t*>(out_row.data());
            const auto* in_scales = reinterpret_cast<const std::uint16_t*>(in);
            for (std::uint64_t g = 0; g < G; ++g) {
              out_scales[g] = in_scales[(g * N) + n];
            }
          } else {
            auto* out_scales = reinterpret_cast<std::uint32_t*>(out_row.data());
            const auto* in_scales = reinterpret_cast<const std::uint32_t*>(in);
            for (std::uint64_t g = 0; g < G; ++g) {
              out_scales[g] = in_scales[(g * N) + n];
            }
          }
          break;
        }
        case AffinePackKind::kDeinterleaveRows:
        case AffinePackKind::kDeinterleavePlanes:
        case AffinePackKind::kInputOrder:
        case AffinePackKind::kTransposePlanes:
        case AffinePackKind::kBroadcastScalar:
          break;
      }
    };

    if (permutation_) {
      auto out_buf = workspace_.subspan(static_cast<std::size_t>(input_bytes_),
                                        static_cast<std::size_t>(output_bytes_));
      for (std::uint64_t n = 0; n < N; ++n) {
        unpack_row(n, out_buf.subspan(static_cast<std::size_t>(n * row_bytes_),
                                      static_cast<std::size_t>(row_bytes_)));
      }
      for (std::uint64_t at = 0; at < output_bytes_;) {
        auto next = permutation_->Next(output_bytes_ - at);
        if (!next) return std::unexpected(next.error());
        if (!*next || (**next).source != at || (**next).bytes == 0 ||
            (**next).bytes > output_bytes_ - at)
          return Bad("permutation cursor lost source coverage");
        const auto& run = **next;
        if (auto ok = emit(run.destination, out_buf.subspan(static_cast<std::size_t>(run.source),
                                                            static_cast<std::size_t>(run.bytes)));
            !ok)
          return ok;
        at += run.bytes;
      }
      acknowledged_ = output_bytes_;
    } else {
      auto row_buf = workspace_.subspan(static_cast<std::size_t>(input_bytes_),
                                        static_cast<std::size_t>(row_bytes_));
      for (std::uint64_t n = 0; n < N; ++n) {
        unpack_row(n, row_buf);
        if (auto ok = emit(n * row_bytes_, row_buf); !ok) return ok;
        acknowledged_ += row_bytes_;
      }
    }

    guard.Complete();
    return {};
  }
  if (csf_ && quantize_target_ != 5U && quantize_target_ != 6U) {
    auto& csf = *csf_;
    const auto tile_bytes =
        csf.codec == CsfCodec::kNvfp4Csf ? 16 + (16 * (csf.cols / 2)) : 16 + (16 * (csf.cols / 8));
    const auto band_tiles = csf.step_rows / 16;
    auto in_buf = workspace_.subspan(0, static_cast<std::size_t>(csf.step_in));
    auto rows_buf = workspace_.subspan(static_cast<std::size_t>(csf.step_in),
                                       static_cast<std::size_t>(csf.step_out));
    std::span<std::byte> atoms_buf;
    if (csf.scale_atoms) {
      atoms_buf = workspace_.subspan(static_cast<std::size_t>(csf.step_in + csf.step_out),
                                     static_cast<std::size_t>(csf.step_out));
    }

    while (!input.empty()) {
      const auto need = csf.step_in - csf.buffered_in;
      const auto take = static_cast<std::size_t>(std::min<std::uint64_t>(input.size(), need));
      std::memcpy(in_buf.data() + csf.buffered_in, input.data(), take);
      csf.buffered_in += take;
      received_ += take;
      input = input.subspan(take);

      if (csf.buffered_in < csf.step_in) continue;

      const std::uint64_t step_idx = (received_ - csf.step_in) / csf.step_in;
      const std::uint64_t start_row = step_idx * csf.step_rows;
      const std::uint64_t start_byte = start_row * csf.cols;
      const std::uint64_t end_byte = start_byte + csf.step_out;

      for (std::uint64_t t = 0; t < band_tiles; ++t) {
        const auto* tb = reinterpret_cast<const std::uint8_t*>(in_buf.data() + (t * tile_bytes));
        const std::uint8_t* bases = tb;
        for (std::uint64_t r_in = 0; r_in < 16; ++r_in) {
          const auto r_band = (t * 16) + r_in;
          auto* out_row = reinterpret_cast<std::uint8_t*>(rows_buf.data()) + (r_band * csf.cols);
          if (csf.codec == CsfCodec::kNvfp4Csf) {
            const auto* nib_data = tb + 16 + (r_in * (csf.cols / 2));
            for (std::uint64_t c = 0; c < csf.cols; ++c) {
              const auto b = nib_data[c >> 1];
              const auto nib = (c & 1) == 0 ? (b & 0x0f) : (b >> 4);
              out_row[c] = static_cast<std::uint8_t>((bases[r_in] + nib) & 0xff);
            }
          } else {
            const auto* bit_data = tb + 16 + (r_in * (csf.cols / 8));
            for (std::uint64_t c = 0; c < csf.cols; ++c) {
              const auto b = bit_data[c >> 3];
              const auto bit = (b >> (c & 7)) & 1;
              out_row[c] = static_cast<std::uint8_t>((bases[r_in] + bit) & 0xff);
            }
          }
        }
      }

      if (csf.exceptions) {
        const auto& excs = *csf.exceptions;
        auto it = std::ranges::lower_bound(
            excs, start_byte,
            [](std::uint32_t exc, std::uint64_t val) { return (exc & 0x00ffffffu) < val; });
        for (; it != excs.end(); ++it) {
          const std::uint32_t idx = (*it) & 0x00ffffffu;
          if (idx >= end_byte) break;
          const auto val = static_cast<std::uint8_t>(((*it) >> 24) & 0xffu);
          reinterpret_cast<std::uint8_t*>(rows_buf.data())[idx - start_byte] = val;
        }
      }

      const auto code =
          (csf.codec == CsfCodec::kNvfp4Csf) ? format::ScaleCode::kUe4m3 : format::ScaleCode::kE8m0;
      for (std::uint64_t i = 0; i < csf.step_out; ++i) {
        const auto b = static_cast<std::uint8_t>(rows_buf[static_cast<std::size_t>(i)]);
        if (!format::DefinedScale(code, b)) {
          return Bad(
              "a block scale is NaN or outside its code (UE4M3 0x00-0x7E, E8M0 0x00-0xFE), which "
              "readers decode apart",
              Rule::kQuantization);
        }
      }

      if (csf.scale_atoms) {
        for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r) {
          for (std::uint64_t b = 0; b < csf.cols; ++b) {
            atoms_buf[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, csf.cols))] =
                rows_buf[static_cast<std::size_t>((r * csf.cols) + b)];
          }
        }
        if (auto ok = emit(start_byte, atoms_buf); !ok) return ok;
      } else {
        if (auto ok = emit(start_byte, rows_buf); !ok) return ok;
      }

      acknowledged_ += csf.step_out;
      csf.buffered_in = 0;
    }

    guard.Complete();
    return {};
  }
  if (kvb_) {
    // Rows arrive in order: a head's `nope` K rows, then its `v` V rows.
    const auto& g = *kvb_;
    const std::uint64_t per_head = g.nope + g.v;
    const std::uint64_t k_block = g.nope * row_bytes_;
    while (!input.empty()) {
      const auto row = received_ / row_bytes_;
      const auto at = received_ % row_bytes_;
      const auto head = row / per_head;
      const auto in_head = row % per_head;
      const auto count =
          static_cast<std::size_t>(std::min<std::uint64_t>(input.size(), row_bytes_ - at));
      const bool is_k = in_head < g.nope;
      if (g.values && !is_k) {
        if (auto ok =
                emit((((head * g.v) + in_head - g.nope) * row_bytes_) + at, input.first(count));
            !ok)
          return ok;
        acknowledged_ += count;
      } else if (!g.values && is_k) {
        std::memcpy(workspace_.data() + (in_head * row_bytes_) + at, input.data(), count);
        if (in_head + 1 == g.nope && at + count == row_bytes_) {
          // The head's K block [nope][lora] becomes [lora][nope].
          const auto* in = workspace_.data();
          auto* out = workspace_.data() + k_block;
          const std::uint64_t e = g.element_bytes;
          for (std::uint64_t n = 0; n < g.nope; ++n)
            for (std::uint64_t l = 0; l < g.lora; ++l)
              std::memcpy(out + (((l * g.nope) + n) * e), in + (((n * g.lora) + l) * e), e);
          if (auto ok = emit(head * k_block, std::span<const std::byte>(out, k_block)); !ok)
            return ok;
          acknowledged_ += k_block;
        }
      }
      received_ += count;
      input = input.subspan(count);
    }
    guard.Complete();
    return {};
  }
  if (stride_ != 0 && atom_blocks_ == 0) {
    // Each row's received bytes at its lane of its output row.
    while (!input.empty()) {
      const auto row = received_ / row_bytes_;
      const auto at = received_ % row_bytes_;
      const auto count =
          static_cast<std::size_t>(std::min<std::uint64_t>(input.size(), row_bytes_ - at));
      if (auto ok = emit((row * stride_) + lane_ + at, input.first(count)); !ok) return ok;
      received_ += count;
      acknowledged_ += count;
      input = input.subspan(count);
    }
    guard.Complete();
    return {};
  }
  if (transpose_ != 0) {
    // Each source element widened to its transposed place in the output
    // (the workspace); a partial element waits in the carry. The whole
    // output is emitted once the last element arrives.
    const auto elem_size = (source_encoding_ == format::Encoding::kF32) ? 4U : 2U;
    const struct {
      std::uint64_t rows, cols;
      bool reversed;
    } t{.rows = lane_, .cols = row_bytes_, .reversed = transpose_ == 2};
    while (!input.empty()) {
      const auto take = std::min<std::size_t>(input.size(), elem_size - carried_);
      std::memcpy(carry_.data() + carried_, input.data(), take);
      carried_ = static_cast<std::uint8_t>(carried_ + take);
      received_ += take;
      input = input.subspan(take);
      if (carried_ < elem_size) break;
      carried_ = 0;
      const std::uint64_t element = (received_ / elem_size) - 1;
      const std::uint64_t r = element / t.cols;
      const std::uint64_t c = element % t.cols;
      const std::uint64_t at = (c * t.rows) + (t.reversed ? t.rows - 1 - r : r);
      if (auto ok = FoldScalar(ScalarFold::kIdentity, source_encoding_,
                               std::span<const std::byte>(carry_).first(elem_size),
                               workspace_.subspan(static_cast<std::size_t>(at * 4), 4));
          !ok)
        return ok;
    }
    if (received_ == input_bytes_) {
      if (auto ok = emit(0, std::span<const std::byte>(workspace_)
                                .first(static_cast<std::size_t>(output_bytes_)));
          !ok)
        return ok;
      acknowledged_ = output_bytes_;
    }
    guard.Complete();
    return {};
  }
  if (permutation_ && fold_) {
    // The whole source, then each permuted run folded into its place.
    std::memcpy(workspace_.data() + received_, input.data(), input.size());
    received_ += input.size();
    if (received_ == input_bytes_) {
      const auto whole =
          std::span<const std::byte>(workspace_).first(static_cast<std::size_t>(input_bytes_));
      auto output = workspace_.subspan(static_cast<std::size_t>(input_bytes_),
                                       static_cast<std::size_t>(output_bytes_));
      const auto elem_size = (source_encoding_ == format::Encoding::kF32) ? 4U : 2U;
      for (std::uint64_t at = 0; at < input_bytes_;) {
        auto next = permutation_->Next(input_bytes_ - at);
        if (!next) return std::unexpected(next.error());
        if (!*next || (**next).source != at || (**next).bytes == 0 ||
            (**next).bytes % elem_size != 0 || (**next).destination % elem_size != 0 ||
            (**next).bytes > input_bytes_ - at ||
            (**next).destination > input_bytes_ - (**next).bytes)
          return Bad("permuted fold lost source coverage");
        const auto& run = **next;
        const std::uint64_t out_dest = (run.destination / elem_size) * 4;
        const std::uint64_t out_bytes = (run.bytes / elem_size) * 4;
        if (auto ok = FoldScalar(*fold_, source_encoding_,
                                 whole.subspan(static_cast<std::size_t>(run.source),
                                               static_cast<std::size_t>(run.bytes)),
                                 output.subspan(static_cast<std::size_t>(out_dest),
                                                static_cast<std::size_t>(out_bytes)));
            !ok)
          return ok;
        at += run.bytes;
      }
      if (auto ok = emit(0, output); !ok) return ok;
      acknowledged_ = output_bytes_;
    }
    guard.Complete();
    return {};
  }
  if (atom_blocks_ != 0 && permutation_) {
    // Scatter incoming source runs into one bounded scale plane. Only after
    // complete source coverage, emit each atom band from a disjoint buffer.
    while (!input.empty()) {
      auto next = permutation_->Next(input.size());
      if (!next) return std::unexpected(next.error());
      if (!*next || (**next).source != received_ || (**next).bytes == 0 ||
          (**next).bytes > input.size() || (**next).bytes > input_bytes_ ||
          (**next).destination > input_bytes_ - (**next).bytes)
        return Bad("permuted scale atoms lost source coverage");
      const auto& run = **next;
      std::memcpy(workspace_.data() + run.destination, input.data(), run.bytes);
      received_ += run.bytes;
      input = input.subspan(static_cast<std::size_t>(run.bytes));
    }
    if (received_ == input_bytes_) {
      const auto band = format::kScaleAtomRows * atom_blocks_;
      auto atoms = workspace_.subspan(static_cast<std::size_t>(input_bytes_));
      while (acknowledged_ < output_bytes_) {
        const auto rows = workspace_.subspan(static_cast<std::size_t>(acknowledged_),
                                             static_cast<std::size_t>(band));
        for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r)
          for (std::uint64_t b = 0; b < atom_blocks_; ++b)
            atoms[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, atom_blocks_))] =
                rows[static_cast<std::size_t>((r * atom_blocks_) + b)];
        if (auto ok = emit(acknowledged_, atoms); !ok) return ok;
        acknowledged_ += band;
      }
    }
    guard.Complete();
    return {};
  }
  if (atom_blocks_ != 0 && row_bytes_ != 0 && quantize_target_ != 4U) {
    // Stacked slice of a whole-atom scale matrix: complete 128-row bands
    // emit whole; partial 32-row-aligned bands emit disjoint sub-band runs
    // into their band's atoms.
    const std::uint64_t band = format::kScaleAtomRows * atom_blocks_;
    const std::uint64_t total_in_rows = input_bytes_ / atom_blocks_;
    const std::uint64_t row_offset = lane_;
    auto rows = workspace_.first(static_cast<std::size_t>(band));
    auto atoms = workspace_.subspan(static_cast<std::size_t>(band));
    while (!input.empty()) {
      const std::uint64_t cur_row = row_offset + (received_ / atom_blocks_);
      const std::uint64_t band_idx = cur_row / format::kScaleAtomRows;
      const std::uint64_t band_start = band_idx * format::kScaleAtomRows;
      const std::uint64_t band_end = band_start + format::kScaleAtomRows;
      const std::uint64_t r0 = std::max(row_offset, band_start);
      const std::uint64_t r1 = std::min(row_offset + total_in_rows, band_end);
      const std::uint64_t need = (r1 - r0) * atom_blocks_;
      const std::uint64_t have = received_ - ((r0 - row_offset) * atom_blocks_);
      const auto count =
          static_cast<std::size_t>(std::min<std::uint64_t>(input.size(), need - have));
      std::memcpy(rows.data() + have, input.data(), count);
      received_ += count;
      input = input.subspan(count);
      if (have + count < need) continue;
      if (r0 == band_start && r1 == band_end) {
        for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r)
          for (std::uint64_t b = 0; b < atom_blocks_; ++b)
            atoms[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, atom_blocks_))] =
                rows[static_cast<std::size_t>((r * atom_blocks_) + b)];
        if (auto ok = emit(band_idx * band, atoms); !ok) return ok;
      } else {
        for (std::uint64_t r = r0; r < r1; ++r)
          for (std::uint64_t b = 0; b < atom_blocks_; ++b)
            atoms[static_cast<std::size_t>(
                format::ScaleAtomOffset(r - band_start, b, atom_blocks_))] =
                rows[static_cast<std::size_t>(((r - r0) * atom_blocks_) + b)];
        const std::uint64_t sub0 = (r0 - band_start) / 32;
        const std::uint64_t run_bytes = ((r1 - r0) / 32) * 4;
        const std::uint64_t num_atoms = atom_blocks_ / format::kScaleAtomBlocks;
        for (std::uint64_t a = 0; a < num_atoms; ++a) {
          for (std::uint64_t lane = 0; lane < 32; ++lane) {
            const std::uint64_t off = (a * 512) + (lane * 16) + (sub0 * 4);
            if (auto ok = emit((band_idx * band) + off,
                               atoms.subspan(static_cast<std::size_t>(off),
                                             static_cast<std::size_t>(run_bytes)));
                !ok)
              return ok;
          }
        }
      }
      acknowledged_ += need;
    }
    guard.Complete();
    return {};
  }
  if (atom_blocks_ != 0 && quantize_target_ != 4U) {
    // Rows into the first band buffer; a whole band swizzled into the
    // second and emitted at the band's own offset. For multi-expert tables
    // (stride_ = input bytes per expert), zero-pad each expert's trailing
    // band independently before starting the next expert.
    const std::uint64_t band = format::kScaleAtomRows * atom_blocks_;
    const std::uint64_t expert_in = (stride_ != 0) ? stride_ : input_bytes_;
    auto rows = workspace_.first(static_cast<std::size_t>(band));
    auto atoms = workspace_.subspan(static_cast<std::size_t>(band));
    while (!input.empty()) {
      const std::uint64_t in_expert = received_ % expert_in;
      const std::uint64_t at = in_expert % band;
      const std::uint64_t rem_in = expert_in - in_expert;
      const auto count =
          static_cast<std::size_t>(std::min<std::uint64_t>({input.size(), band - at, rem_in}));
      std::memcpy(rows.data() + at, input.data(), count);
      received_ += count;
      input = input.subspan(count);
      const std::uint64_t now_in = received_ % expert_in;
      if (now_in != 0 && (now_in % band) != 0) continue;
      if (now_in == 0 && (expert_in % band) != 0) {
        const auto tail = expert_in % band;
        std::fill(rows.begin() + static_cast<std::ptrdiff_t>(tail), rows.end(), std::byte{0});
      }
      for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r)
        for (std::uint64_t b = 0; b < atom_blocks_; ++b)
          atoms[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, atom_blocks_))] =
              rows[static_cast<std::size_t>((r * atom_blocks_) + b)];
      if (auto ok = emit(acknowledged_, atoms); !ok) return ok;
      acknowledged_ += band;
    }
    guard.Complete();
    return {};
  }
  if (repeat_ != 0) {
    // The four bytes of one scalar, then its copies in one emission.
    while (!input.empty()) {
      const auto take = std::min<std::size_t>(input.size(), 4U - carried_);
      std::memcpy(carry_.data() + carried_, input.data(), take);
      carried_ += static_cast<std::uint8_t>(take);
      received_ += take;
      input = input.subspan(take);
      if (carried_ != 4) continue;
      std::vector<std::byte> copies(static_cast<std::size_t>(4U * repeat_));
      for (std::uint64_t i = 0; i < repeat_; ++i)
        std::memcpy(copies.data() + (i * 4), carry_.data(), 4);
      if (auto ok = emit(0, copies); !ok) return ok;
      acknowledged_ += copies.size();
      carried_ = 0;
    }
    guard.Complete();
    return {};
  }
  if (trim_zero_tail_) {
    while (!input.empty()) {
      if (received_ < output_bytes_) {
        const auto take = static_cast<std::size_t>(
            std::min<std::uint64_t>(input.size(), output_bytes_ - received_));
        if (auto ok = emit(received_, input.first(take)); !ok) return ok;
        received_ += take;
        acknowledged_ += take;
        input = input.subspan(take);
      } else {
        for (const std::byte b : input) {
          if (b != std::byte{0})
            return Bad("trimmed EXL3 padding tail contains non-zero bytes", Rule::kQuantization);
        }
        received_ += input.size();
        input = {};
      }
    }
    guard.Complete();
    return {};
  }
  while (!input.empty()) {
    if (quantize_target_ == 4U) {
      // Streaming F32 power-of-two .qscale_weight -> E8M0 exponent bytes.
      // When atom_blocks_ != 0, swizzle each 128-row band into kScaleAtoms order.
      constexpr std::size_t kInElem = 4U;
      auto carry_buf = workspace_.first(kInElem);
      const auto emit_atom = [&](std::uint64_t elem_idx,
                                 std::byte exp) -> std::expected<void, Error> {
        const std::uint64_t band = format::kScaleAtomRows * atom_blocks_;
        auto rows = workspace_.subspan(kInElem, static_cast<std::size_t>(band));
        auto atoms = workspace_.subspan(kInElem + static_cast<std::size_t>(band),
                                        static_cast<std::size_t>(band));
        if (row_bytes_ == 0) {
          const std::uint64_t in_band = elem_idx % band;
          rows[static_cast<std::size_t>(in_band)] = exp;
          if (in_band + 1 == band) {
            for (std::uint64_t r = 0; r < format::kScaleAtomRows; ++r)
              for (std::uint64_t b = 0; b < atom_blocks_; ++b)
                atoms[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, atom_blocks_))] =
                    rows[static_cast<std::size_t>((r * atom_blocks_) + b)];
            if (auto ok = emit(acknowledged_, atoms); !ok) return ok;
            acknowledged_ += band;
          }
          return {};
        }
        const std::uint64_t total_in_rows = output_bytes_ / atom_blocks_;
        const std::uint64_t cur_row = lane_ + (elem_idx / atom_blocks_);
        const std::uint64_t cur_col = elem_idx % atom_blocks_;
        const std::uint64_t band_idx = cur_row / format::kScaleAtomRows;
        const std::uint64_t band_start = band_idx * format::kScaleAtomRows;
        const std::uint64_t slice_start = std::max(band_start, lane_);
        const std::uint64_t slice_end =
            std::min(band_start + format::kScaleAtomRows, lane_ + total_in_rows);
        rows[static_cast<std::size_t>(((cur_row - band_start) * atom_blocks_) + cur_col)] = exp;
        if (cur_row + 1 == slice_end && cur_col + 1 == atom_blocks_) {
          const std::uint64_t r0 = slice_start - band_start;
          const std::uint64_t r1 = slice_end - band_start;
          for (std::uint64_t r = r0; r < r1; ++r)
            for (std::uint64_t b = 0; b < atom_blocks_; ++b)
              atoms[static_cast<std::size_t>(format::ScaleAtomOffset(r, b, atom_blocks_))] =
                  rows[static_cast<std::size_t>((r * atom_blocks_) + b)];
          if (r0 == 0 && r1 == format::kScaleAtomRows) {
            if (auto ok = emit(band_idx * band, atoms); !ok) return ok;
          } else {
            const std::uint64_t g0 = r0 / 32U;
            const std::uint64_t g1 = r1 / 32U;
            const std::uint64_t run_bytes = (g1 - g0) * 4U;
            for (std::uint64_t col_group = 0; col_group < atom_blocks_ / 4U; ++col_group) {
              for (std::uint64_t lane = 0; lane < 32U; ++lane) {
                const std::uint64_t off = (col_group * 512U) + (lane * 16U) + (g0 * 4U);
                if (auto ok = emit((band_idx * band) + off,
                                   atoms.subspan(static_cast<std::size_t>(off),
                                                 static_cast<std::size_t>(run_bytes)));
                    !ok)
                  return ok;
              }
            }
          }
          acknowledged_ += (r1 - r0) * atom_blocks_;
        }
        return {};
      };
      if (atom_blocks_ != 0) {
        if (quantize_carried_ > 0) {
          const std::size_t need = kInElem - quantize_carried_;
          if (input.size() < need) {
            std::memcpy(carry_buf.data() + quantize_carried_, input.data(), input.size());
            quantize_carried_ = static_cast<std::uint16_t>(quantize_carried_ + input.size());
            received_ += input.size();
            input = {};
            continue;
          }
          const std::uint64_t elem_idx = (received_ - quantize_carried_) / kInElem;
          std::memcpy(carry_buf.data() + quantize_carried_, input.data(), need);
          const auto exp = ValidateUe8m0ScaleBits(ReadU32Le(carry_buf.data()));
          if (!exp) return std::unexpected(exp.error());
          if (auto ok = emit_atom(elem_idx, std::byte{*exp}); !ok) return ok;
          received_ += need;
          quantize_carried_ = 0;
          input = input.subspan(need);
          continue;
        }
        const std::size_t n = input.size() / kInElem;
        if (n == 0) {
          std::memcpy(carry_buf.data(), input.data(), input.size());
          quantize_carried_ = static_cast<std::uint16_t>(input.size());
          received_ += input.size();
          input = {};
          continue;
        }
        const std::uint64_t elem_base = received_ / kInElem;
        for (std::size_t i = 0; i < n; ++i) {
          const auto exp = ValidateUe8m0ScaleBits(ReadU32Le(input.data() + (i * kInElem)));
          if (!exp) return std::unexpected(exp.error());
          if (auto ok = emit_atom(elem_base + i, std::byte{*exp}); !ok) return ok;
        }
        received_ += n * kInElem;
        input = input.subspan(n * kInElem);
        continue;
      }
      constexpr std::size_t kBatch = 64U;
      auto out_buf = workspace_.subspan(kInElem);
      if (quantize_carried_ > 0) {
        const std::size_t need = kInElem - quantize_carried_;
        if (input.size() < need) {
          std::memcpy(carry_buf.data() + quantize_carried_, input.data(), input.size());
          quantize_carried_ = static_cast<std::uint16_t>(quantize_carried_ + input.size());
          received_ += input.size();
          input = {};
          continue;
        }
        std::memcpy(carry_buf.data() + quantize_carried_, input.data(), need);
        const auto exp = ValidateUe8m0ScaleBits(ReadU32Le(carry_buf.data()));
        if (!exp) return std::unexpected(exp.error());
        out_buf[0] = std::byte{*exp};
        if (auto ok = emit(acknowledged_, out_buf.first(1)); !ok) return ok;
        received_ += need;
        acknowledged_ += 1;
        quantize_carried_ = 0;
        input = input.subspan(need);
        continue;
      }
      const std::size_t n = std::min<std::size_t>(input.size() / kInElem, kBatch);
      if (n == 0) {
        std::memcpy(carry_buf.data(), input.data(), input.size());
        quantize_carried_ = static_cast<std::uint16_t>(input.size());
        received_ += input.size();
        input = {};
        continue;
      }
      for (std::size_t i = 0; i < n; ++i) {
        const auto exp = ValidateUe8m0ScaleBits(ReadU32Le(input.data() + (i * kInElem)));
        if (!exp) return std::unexpected(exp.error());
        out_buf[i] = std::byte{*exp};
      }
      if (auto ok = emit(acknowledged_, out_buf.first(n)); !ok) return ok;
      received_ += n * kInElem;
      acknowledged_ += n;
      input = input.subspan(n * kInElem);
      continue;
    }
    if (quantize_target_ == 5U) {
      // Streaming master BF16 .weight + validated qscales -> E4M3FN codes.
      constexpr std::size_t kInElem = 2U;
      constexpr std::size_t kBatch = 64U;
      if (!csf_ || !csf_->exceptions) {
        return Bad("Mistral MXFP8 code route missing qscales", Rule::kQuantization);
      }
      const auto& qscales = *csf_->exceptions;
      const auto convert_one = [&](const std::byte* bf16_ptr,
                                   std::uint64_t elem_idx) -> std::expected<std::byte, Error> {
        const std::size_t block = static_cast<std::size_t>(elem_idx / kMxBlockElements);
        if (block >= qscales.size()) {
          return Bad("Mistral MXFP8 qscale index out of bounds", Rule::kQuantization);
        }
        const float w = Bf16BitsToFloat(ReadU16Le(bf16_ptr));
        if (!std::isfinite(w)) {
          return Bad("MXFP8 master BF16 weight is NaN or infinite", Rule::kQuantization);
        }
        const float scale = std::bit_cast<float>(qscales[block]);
        const float scaled = std::clamp(w / scale, -kE4m3fnMax, kE4m3fnMax);
        return std::byte{FloatToE4m3fnRtne(scaled)};
      };
      auto carry_buf = workspace_.first(kInElem);
      auto out_buf = workspace_.subspan(kInElem);
      if (quantize_carried_ > 0) {
        const std::size_t need = kInElem - quantize_carried_;
        if (input.size() < need) {
          std::memcpy(carry_buf.data() + quantize_carried_, input.data(), input.size());
          quantize_carried_ = static_cast<std::uint16_t>(quantize_carried_ + input.size());
          received_ += input.size();
          input = {};
          continue;
        }
        std::memcpy(carry_buf.data() + quantize_carried_, input.data(), need);
        const auto code = convert_one(carry_buf.data(), acknowledged_);
        if (!code) return std::unexpected(code.error());
        out_buf[0] = *code;
        if (auto ok = emit(acknowledged_, out_buf.first(1)); !ok) return ok;
        received_ += need;
        acknowledged_ += 1;
        quantize_carried_ = 0;
        input = input.subspan(need);
        continue;
      }
      const std::size_t n = std::min<std::size_t>(input.size() / kInElem, kBatch);
      if (n == 0) {
        std::memcpy(carry_buf.data(), input.data(), input.size());
        quantize_carried_ = static_cast<std::uint16_t>(input.size());
        received_ += input.size();
        input = {};
        continue;
      }
      for (std::size_t i = 0; i < n; ++i) {
        const auto code = convert_one(input.data() + (i * kInElem), acknowledged_ + i);
        if (!code) return std::unexpected(code.error());
        out_buf[i] = *code;
      }
      if (auto ok = emit(acknowledged_, out_buf.first(n)); !ok) return ok;
      received_ += n * kInElem;
      acknowledged_ += n;
      input = input.subspan(n * kInElem);
      continue;
    }
    if (quantize_target_ == 6U) {
      // Streaming packed U8 MXFP4 expert codes + validated E8M0 scales ->
      // 17-byte Layout::kGgmlBlocks (`GGML_TYPE_MXFP4`) blocks via PackMxfp4Block.
      if (!csf_ || !csf_->mxfp4_scales) {
        return Bad("Mistral MXFP4 block route missing scales", Rule::kQuantization);
      }
      const auto& scales = *csf_->mxfp4_scales;
      auto carry_buf = workspace_.first(kMxfp4PackedBytesPerBlock);
      auto out_buf =
          workspace_.subspan(kMxfp4PackedBytesPerBlock, kMxfp4BatchBlocks * kMxfp4GgmlBlockBytes);
      const auto emit_block = [&](std::span<const std::byte, kMxfp4PackedBytesPerBlock> in_blk)
          -> std::expected<void, Error> {
        const std::uint64_t block_idx = (received_ - quantize_carried_) / kMxfp4PackedBytesPerBlock;
        if (block_idx >= scales.size()) {
          return Bad("Mistral MXFP4 scale index out of bounds", Rule::kQuantization);
        }
        std::span<std::byte, kMxfp4GgmlBlockBytes> dst_blk(out_buf.data(), kMxfp4GgmlBlockBytes);
        PackMxfp4Block(in_blk, scales[static_cast<std::size_t>(block_idx)], dst_blk);
        if (auto ok = emit(acknowledged_, dst_blk); !ok) return ok;
        acknowledged_ += kMxfp4GgmlBlockBytes;
        return {};
      };
      if (quantize_carried_ > 0) {
        const std::size_t need = kMxfp4PackedBytesPerBlock - quantize_carried_;
        if (input.size() < need) {
          std::memcpy(carry_buf.data() + quantize_carried_, input.data(), input.size());
          quantize_carried_ = static_cast<std::uint16_t>(quantize_carried_ + input.size());
          received_ += input.size();
          input = {};
          continue;
        }
        std::memcpy(carry_buf.data() + quantize_carried_, input.data(), need);
        if (auto ok = emit_block(std::span<const std::byte, kMxfp4PackedBytesPerBlock>(
                carry_buf.data(), kMxfp4PackedBytesPerBlock));
            !ok) {
          return ok;
        }
        received_ += need;
        quantize_carried_ = 0;
        input = input.subspan(need);
        continue;
      }
      const std::size_t n_blocks =
          std::min<std::size_t>(input.size() / kMxfp4PackedBytesPerBlock, kMxfp4BatchBlocks);
      if (n_blocks == 0) {
        std::memcpy(carry_buf.data(), input.data(), input.size());
        quantize_carried_ = static_cast<std::uint16_t>(input.size());
        received_ += input.size();
        input = {};
        continue;
      }
      const std::uint64_t base_block = received_ / kMxfp4PackedBytesPerBlock;
      if (base_block + n_blocks > scales.size()) {
        return Bad("Mistral MXFP4 scale index out of bounds", Rule::kQuantization);
      }
      for (std::size_t b = 0; b < n_blocks; ++b) {
        std::span<const std::byte, kMxfp4PackedBytesPerBlock> src_blk(
            input.data() + (b * kMxfp4PackedBytesPerBlock), kMxfp4PackedBytesPerBlock);
        std::span<std::byte, kMxfp4GgmlBlockBytes> dst_blk(
            out_buf.data() + (b * kMxfp4GgmlBlockBytes), kMxfp4GgmlBlockBytes);
        PackMxfp4Block(src_blk, scales[static_cast<std::size_t>(base_block + b)], dst_blk);
      }
      const std::size_t out_bytes = n_blocks * kMxfp4GgmlBlockBytes;
      if (auto ok = emit(acknowledged_, out_buf.first(out_bytes)); !ok) return ok;
      acknowledged_ += out_bytes;
      const std::size_t in_bytes = n_blocks * kMxfp4PackedBytesPerBlock;
      received_ += in_bytes;
      input = input.subspan(in_bytes);
      continue;
    }
    if (quantize_target_ != 0) {
      const format::Encoding target_enc = QuantizeEncodingOf(quantize_target_);
      const auto& info = format::Info(target_enc);
      const std::size_t elem_bytes = source_encoding_ == format::Encoding::kF32 ? 4U : 2U;
      const std::size_t in_block = static_cast<std::size_t>(info.block_elements) * elem_bytes;
      const std::size_t out_block = info.block_bytes;
      auto carry_buf = workspace_.first(in_block);
      auto out_buf = workspace_.subspan(in_block);
      if (quantize_carried_ > 0) {
        const std::size_t need = in_block - quantize_carried_;
        if (input.size() < need) {
          std::memcpy(carry_buf.data() + quantize_carried_, input.data(), input.size());
          quantize_carried_ = static_cast<std::uint16_t>(quantize_carried_ + input.size());
          received_ += input.size();
          input = {};
          continue;
        }
        std::memcpy(carry_buf.data() + quantize_carried_, input.data(), need);
        if (auto ok =
                QuantizeOneBlock(source_encoding_, target_enc, carry_buf, out_buf.first(out_block));
            !ok)
          return ok;
        if (auto ok = emit(acknowledged_, out_buf.first(out_block)); !ok) return ok;
        received_ += need;
        acknowledged_ += out_block;
        quantize_carried_ = 0;
        input = input.subspan(need);
        continue;
      }
      const std::size_t blocks =
          std::min<std::size_t>(input.size() / in_block, kQuantizeBatchBlocks);
      if (blocks == 0) {
        std::memcpy(carry_buf.data(), input.data(), input.size());
        quantize_carried_ = static_cast<std::uint16_t>(input.size());
        received_ += input.size();
        input = {};
        continue;
      }
      for (std::size_t b = 0; b < blocks; ++b) {
        if (auto ok = QuantizeOneBlock(source_encoding_, target_enc,
                                       input.subspan(b * in_block, in_block),
                                       out_buf.subspan(b * out_block, out_block));
            !ok)
          return ok;
      }
      if (auto ok = emit(acknowledged_, out_buf.first(blocks * out_block)); !ok) return ok;
      received_ += blocks * in_block;
      acknowledged_ += blocks * out_block;
      input = input.subspan(blocks * in_block);
      continue;
    }
    if (!fold_) {
      CopyRun run{.source = received_, .destination = received_, .bytes = input.size()};
      if (permutation_) {
        auto next = permutation_->Next(input.size());
        if (!next) return std::unexpected(next.error());
        if (!*next || (**next).source != received_ || (**next).bytes == 0 ||
            (**next).bytes > input.size())
          return Bad("permutation cursor lost source coverage");
        run = **next;
      }
      const auto piece = input.first(static_cast<std::size_t>(run.bytes));
      if (auto ok = emit(run.destination, piece); !ok) return ok;
      received_ += run.bytes;
      acknowledged_ += run.bytes;
      input = input.subspan(piece.size());
      continue;
    }
    const auto elem_size = source_encoding_ == format::Encoding::kF32
                               ? 4U
                               : (source_encoding_ == format::Encoding::kE8M0 ? 1U : 2U);
    if (carried_ > 0) {
      const auto need = elem_size - carried_;
      if (input.size() < need) {
        std::memcpy(carry_.data() + carried_, input.data(), input.size());
        carried_ += static_cast<std::uint8_t>(input.size());
        received_ += input.size();
        input = {};
        continue;
      }
      std::memcpy(carry_.data() + carried_, input.data(), need);
      auto output = workspace_.first(4);
      if (auto ok =
              FoldScalar(*fold_, source_encoding_,
                         std::span<const std::byte>(carry_).first(elem_size), output, divisor_);
          !ok)
        return ok;
      if (auto ok = emit(acknowledged_, output); !ok) return ok;
      received_ += need;
      acknowledged_ += 4;
      carried_ = 0;
      input = input.subspan(need);
      continue;
    }
    const auto max_elements = std::min(input.size() / elem_size, workspace_.size() / 4);
    const auto count = max_elements * elem_size;
    if (count == 0) {
      std::memcpy(carry_.data(), input.data(), input.size());
      carried_ = static_cast<std::uint8_t>(input.size());
      received_ += input.size();
      input = {};
      continue;
    }
    auto output = workspace_.first(max_elements * 4);
    if (auto ok = FoldScalar(*fold_, source_encoding_, input.first(count), output, divisor_); !ok)
      return ok;
    if (auto ok = emit(acknowledged_, output); !ok) return ok;
    received_ += count;
    acknowledged_ += output.size();
    input = input.subspan(count);
  }
  guard.Complete();
  return {};
}
std::expected<void, Error> PartRouteExecution::Finish() const {
  if (failed_ || busy_ || carried_ != 0 || quantize_carried_ != 0 || received_ != input_bytes_ ||
      acknowledged_ != output_bytes_)
    return Bad("part route has not acknowledged complete input and output");
  return {};
}
}  // namespace llmp::import
