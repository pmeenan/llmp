// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/reference/decode_fitq.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "format/encoding.h"
#include "format/fitq.h"

namespace llmp::kernels::reference::fitq {
namespace {

std::uint32_t ReadU32Le(std::span<const std::byte> bytes, std::size_t offset) {
  std::uint32_t v = 0;
  std::memcpy(&v, bytes.data() + offset, sizeof(v));
  return v;
}

std::uint16_t ReadU16Le(std::span<const std::byte> bytes, std::size_t offset) {
  std::uint16_t v = 0;
  std::memcpy(&v, bytes.data() + offset, sizeof(v));
  return v;
}

float ReadRowScale(std::span<const std::byte> s_row, format::AffineScale dtype, std::size_t row) {
  if (dtype == format::AffineScale::kF32) {
    return std::bit_cast<float>(ReadU32Le(s_row, row * 4U));
  }
  return F16ToF32(ReadU16Le(s_row, row * 2U));
}

// Extract the L-bit coarse/monolithic state window ending just before stream
// bit `end`, wrapping circularly modulo `total_bits` (MSB-first per u32 word).
std::uint32_t ExtractWindow(std::span<const std::uint32_t> words, std::size_t total_bits,
                            std::size_t end, std::uint8_t state_bits) {
  std::uint32_t state = 0;
  for (std::uint8_t i = 0; i < state_bits; ++i) {
    const std::size_t raw_pos = end + i;
    const std::size_t shifted =
        raw_pos >= state_bits ? (raw_pos - state_bits) : (raw_pos + total_bits - state_bits);
    const std::size_t bit_pos = shifted % total_bits;
    const std::uint32_t bit = (words[bit_pos >> 5U] >> (31U - (bit_pos & 31U))) & 1U;
    state = (state << 1U) | bit;
  }
  return state;
}

// Fast branchless window extraction for full 64-step tiles where total_bits is
// a multiple of 32 (`coarse_words = 2 * coarse_step_bits`).
std::uint32_t ExtractTileWindow(std::span<const std::uint32_t> coarse_words, std::uint32_t step,
                                std::uint8_t coarse_step_bits, std::uint8_t state_bits) {
  const std::uint32_t wc = 2U * coarse_step_bits;
  const std::uint32_t end = (step + 1U) * coarse_step_bits;
  const std::uint32_t word = (end - 1U) >> 5U;
  const std::uint32_t prev = word == 0U ? (wc - 1U) : (word - 1U);
  const std::uint64_t pair = (static_cast<std::uint64_t>(coarse_words[prev]) << 32U) |
                             static_cast<std::uint64_t>(coarse_words[word]);
  const std::uint32_t shift = ((word + 1U) << 5U) - end;
  const std::uint32_t mask = state_bits == 32U ? 0xFFFFFFFFU : ((1U << state_bits) - 1U);
  return static_cast<std::uint32_t>(pair >> shift) & mask;
}

std::uint32_t NibSum(std::uint32_t a) {
  constexpr std::uint32_t kLowNib = 0x0F0F0F0FU;
  return (a & kLowNib) + ((a >> 4U) & kLowNib);
}

std::uint32_t SyAvWord(std::uint32_t x, std::uint32_t step) {
  const std::uint32_t r1 = x * format::kFitqSyAvK[step & 3U];
  return ((r1 & 0x87878787U) * 0x11U) + r1;
}

std::uint32_t CoarseWord(format::FitqFamily family, std::uint32_t x, std::uint32_t step) {
  const std::uint32_t a = x * format::kFitqK0[step & 3U];
  const std::uint32_t q2 = NibSum(a);
  if (family == format::FitqFamily::kQ2) return q2;
  const std::uint32_t b = x * format::kFitqK1[step & 3U];
  if (family == format::FitqFamily::kQ3) return q2 + (b & 0x0F0F0F0FU);
  return q2 + NibSum(b);
}

std::uint32_t RoundTiesEvenClamp127(float x) {
  // Returns signed int8 in [-127, 127] cast to int32 (stored via return wrapper below).
  const float r = std::rint(x);
  return static_cast<std::uint32_t>(std::clamp(static_cast<std::int32_t>(r), -127, 127));
}

}  // namespace

bool CheckPadBits(format::FitqCode code, std::span<const std::uint32_t> words, std::size_t nvals) {
  const auto* info = format::FitqCodeInfoOf(code);
  if (!info || info->family == format::FitqFamily::kPlain8) return false;
  if (nvals == 0 || (nvals & 31U) != 0U) return false;
  const std::size_t n_steps = nvals / 4U;
  const std::uint64_t stream_step_bits =
      info->fine_bits != 0 ? info->coarse_step_bits : info->step_bits;
  const std::size_t total_bits = n_steps * stream_step_bits;
  const std::size_t coarse_words = (total_bits + 31U) / 32U;
  const auto total_words_opt = format::FitqPackedRowWords(code, nvals);
  if (!total_words_opt || words.size() < *total_words_opt || coarse_words == 0) return false;
  const std::size_t pad_bits = (coarse_words * 32U) - total_bits;
  if (pad_bits == 0) return true;
  const std::uint32_t pad_mask = (1U << pad_bits) - 1U;
  return (words[coarse_words - 1U] & pad_mask) == 0U;
}

std::uint32_t ExtractFineWord(std::span<const std::uint32_t> fine_words, std::uint32_t step,
                              std::uint8_t fine_bits) {
  switch (fine_bits) {
    case 0:
      return 0U;
    case 1:
      return (fine_words[step >> 3U] >> (step & 7U)) & 0x01010101U;
    case 2:
      return (fine_words[step >> 2U] >> (2U * (step & 3U))) & 0x03030303U;
    case 3: {
      const std::uint32_t g = (step >> 3U) * 3U;
      const std::uint32_t s = step & 7U;
      const std::uint32_t u0 = fine_words[g + 0U];
      const std::uint32_t u1 = fine_words[g + 1U];
      const std::uint32_t u2 = fine_words[g + 2U];
      switch (s) {
        case 0:
          return u0 & 0x07070707U;
        case 1:
          return (u0 >> 3U) & 0x07070707U;
        case 2:
          return u1 & 0x07070707U;
        case 3:
          return (u1 >> 3U) & 0x07070707U;
        case 4:
          return u2 & 0x07070707U;
        case 5:
          return (u2 >> 3U) & 0x07070707U;
        case 6:
          return ((u0 >> 6U) & 0x03030303U) | ((u1 >> 4U) & 0x04040404U);
        default:
          return ((u1 >> 7U) & 0x01010101U) | ((u2 >> 5U) & 0x06060606U);
      }
    }
    case 4:
      return (fine_words[step >> 1U] >> (4U * (step & 1U))) & 0x0F0F0F0FU;
    default:
      return 0U;
  }
}

std::uint32_t DecodeStepWord(const format::FitqCodeInfo& info, std::uint32_t state,
                             std::uint32_t step, std::uint32_t fine_word) {
  if (info.family == format::FitqFamily::kSyAv) {
    return SyAvWord(state, step);
  }
  const std::uint32_t c = CoarseWord(info.family, state, step);
  return (static_cast<std::uint32_t>(info.sc) * c) +
         (static_cast<std::uint32_t>(info.delta) * fine_word);
}

bool DecodeRing(format::FitqCode code, std::span<const std::uint32_t> words, std::size_t nvals,
                std::span<std::uint8_t> q_out) {
  const auto* info = format::FitqCodeInfoOf(code);
  if (!info || info->family == format::FitqFamily::kPlain8) return false;
  if (nvals == 0 || (nvals & 31U) != 0U || q_out.size() < nvals) return false;
  const std::size_t n_steps = nvals / 4U;
  const std::size_t stream_step_bits =
      info->fine_bits != 0 ? info->coarse_step_bits : info->step_bits;
  const std::size_t total_bits = n_steps * stream_step_bits;
  const std::size_t coarse_words = (total_bits + 31U) / 32U;
  const std::size_t fine_words_count = (n_steps * info->fine_bits + 7U) / 8U;
  if (words.size() < coarse_words + fine_words_count) return false;
  const auto coarse_span = words.first(coarse_words);
  const auto fine_span = words.subspan(coarse_words, fine_words_count);
  const bool fast_tile = (nvals == 256U) && (total_bits % 32U == 0U);
  for (std::size_t t = 0; t < n_steps; ++t) {
    const auto step = static_cast<std::uint32_t>(t);
    const std::uint32_t state =
        fast_tile
            ? ExtractTileWindow(coarse_span, step, info->coarse_step_bits, info->state_bits)
            : ExtractWindow(coarse_span, total_bits, (t + 1U) * stream_step_bits, info->state_bits);
    const std::uint32_t fine = ExtractFineWord(fine_span, step, info->fine_bits);
    const std::uint32_t r = DecodeStepWord(*info, state, step, fine);
    q_out[4U * t + 0U] = static_cast<std::uint8_t>(r & 0xFFU);
    q_out[4U * t + 1U] = static_cast<std::uint8_t>((r >> 8U) & 0xFFU);
    q_out[4U * t + 2U] = static_cast<std::uint8_t>((r >> 16U) & 0xFFU);
    q_out[4U * t + 3U] = static_cast<std::uint8_t>((r >> 24U) & 0xFFU);
  }
  return true;
}

bool DecodeTile(format::FitqCode code, std::span<const std::uint32_t> words,
                std::span<std::uint8_t, 256> q_out) {
  return DecodeRing(code, words, 256U, q_out);
}

float F16ToF32(std::uint16_t bits) {
  const std::uint32_t s = static_cast<std::uint32_t>(bits >> 15U) << 31U;
  std::uint32_t e = (bits >> 10U) & 31U;
  std::uint32_t m = bits & 1023U;
  std::uint32_t f = 0;
  if (e == 31U) {
    f = s | 0x7F800000U | (m << 13U);
  } else if (e != 0U) {
    f = s | ((e + 112U) << 23U) | (m << 13U);
  } else if (m == 0U) {
    f = s;
  } else {
    e = 113U;
    while ((m & 1024U) == 0U) {
      m <<= 1U;
      --e;
    }
    f = s | (e << 23U) | ((m & 1023U) << 13U);
  }
  return std::bit_cast<float>(f);
}

float BF16ToF32(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

float PackedWeight(const format::FitqCodeInfo& info, std::uint8_t q, float unit, float s_row) {
  const float centre = static_cast<float>(static_cast<double>(info.centre_256) / 256.0);
  const float v = (static_cast<float>(q) - centre) * unit;
  return v * s_row;
}

bool CheckSignPadding(std::span<const std::uint32_t> words, std::size_t n) {
  const auto want_opt = format::FitqSignWords(n);
  if (!want_opt || words.size() != *want_opt) return false;
  const std::size_t rem = n & 31U;
  if (rem == 0U) return true;
  return (words.back() >> rem) == 0U;
}

bool UnpackSigns(std::span<const std::uint32_t> words, std::size_t n, std::span<float> out) {
  if (!CheckSignPadding(words, n) || out.size() < n) return false;
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t bit = (words[i >> 5U] >> (i & 31U)) & 1U;
    out[i] = bit != 0U ? -1.0f : 1.0f;
  }
  return true;
}

bool ApplyHadamardBlocks(std::span<float> data, std::size_t block) {
  if (block == 0U || !format::IsFitqPowerOfTwo(block) || data.size() % block != 0U) return false;
  if (block == 1U) return true;
  const float inv_sqrt_b = static_cast<float>(1.0 / std::sqrt(static_cast<double>(block)));
  for (std::size_t base = 0; base < data.size(); base += block) {
    float* blk = data.data() + base;
    for (std::size_t h = 1U; h < block; h <<= 1U) {
      for (std::size_t i = 0; i < block; i += (h << 1U)) {
        for (std::size_t j = i; j < i + h; ++j) {
          const float a = blk[j];
          const float b = blk[j + h];
          blk[j] = a + b;
          blk[j + h] = a - b;
        }
      }
    }
    for (std::size_t i = 0; i < block; ++i) {
      blk[i] *= inv_sqrt_b;
    }
  }
  return true;
}

bool ApplyInputRotation(std::span<float> data, std::size_t rot_in,
                        std::span<const std::uint32_t> sign_in_words) {
  if (rot_in == 1U) return true;
  if (!format::IsFitqPowerOfTwo(rot_in) || data.size() % rot_in != 0U) return false;
  if (!CheckSignPadding(sign_in_words, data.size())) return false;
  for (std::size_t i = 0; i < data.size(); ++i) {
    if ((sign_in_words[i >> 5U] >> (i & 31U)) & 1U) data[i] = -data[i];
  }
  return ApplyHadamardBlocks(data, rot_in);
}

bool ApplyOutputRotationInverse(std::span<float> data, std::size_t rot_out,
                                std::span<const std::uint32_t> sign_out_words) {
  if (rot_out == 1U) return true;
  if (!format::IsFitqPowerOfTwo(rot_out) || data.size() % rot_out != 0U) return false;
  if (!CheckSignPadding(sign_out_words, data.size())) return false;
  if (!ApplyHadamardBlocks(data, rot_out)) return false;
  for (std::size_t i = 0; i < data.size(); ++i) {
    if ((sign_out_words[i >> 5U] >> (i & 31U)) & 1U) data[i] = -data[i];
  }
  return true;
}

bool DecodePlain8Rotated(std::size_t rows, std::size_t cols, format::AffineScale scale_dtype,
                         std::span<const std::uint8_t> u8, std::span<const std::byte> s_row,
                         std::span<float> w_rot) {
  if (rows == 0 || cols == 0) return false;
  if (scale_dtype != format::AffineScale::kF16 && scale_dtype != format::AffineScale::kF32) {
    return false;
  }
  const std::size_t elem_bytes = scale_dtype == format::AffineScale::kF32 ? 4U : 2U;
  if (u8.size() < rows * cols || s_row.size() < rows * elem_bytes || w_rot.size() < rows * cols) {
    return false;
  }
  for (std::size_t r = 0; r < rows; ++r) {
    const float s = ReadRowScale(s_row, scale_dtype, r);
    const std::size_t off = r * cols;
    for (std::size_t c = 0; c < cols; ++c) {
      w_rot[off + c] = s * static_cast<float>(static_cast<int>(u8[off + c]) - 128);
    }
  }
  return true;
}

bool DecodeMatrixRotated(format::FitqCode code, std::size_t rows, std::size_t cols,
                         bool input_major, float unit, format::AffineScale scale_dtype,
                         std::span<const std::byte> streams, std::span<const std::byte> s_row,
                         std::span<float> w_rot) {
  const auto* info = format::FitqCodeInfoOf(code);
  if (!info || info->family == format::FitqFamily::kPlain8) return false;
  if (rows == 0 || cols == 0 || (rows % 16U) != 0U || (cols % 16U) != 0U) return false;
  if (scale_dtype != format::AffineScale::kF16 && scale_dtype != format::AffineScale::kF32) {
    return false;
  }
  const auto need_streams = format::FitqTileStreamBytes(code, cols, rows);
  const std::size_t scale_elem = scale_dtype == format::AffineScale::kF32 ? 4U : 2U;
  if (!need_streams || streams.size() < *need_streams || s_row.size() < rows * scale_elem ||
      w_rot.size() < rows * cols) {
    return false;
  }
  const std::size_t n_tiles = rows / 16U;
  const std::size_t k_tiles = cols / 16U;
  const std::size_t w_words = info->words_per_tile;
  const std::size_t tile_bytes = w_words * 4U;
  std::vector<std::uint32_t> tile_u32(w_words);
  std::array<std::uint8_t, 256> q{};
  for (std::size_t rt = 0; rt < n_tiles; ++rt) {
    for (std::size_t kt = 0; kt < k_tiles; ++kt) {
      const std::size_t tile_idx = input_major ? (kt * n_tiles + rt) : (rt * k_tiles + kt);
      std::memcpy(tile_u32.data(), streams.data() + tile_idx * tile_bytes, tile_bytes);
      if (!DecodeTile(code, tile_u32, q)) return false;
      for (std::size_t dr = 0; dr < 16U; ++dr) {
        const std::size_t r = rt * 16U + dr;
        const float s = ReadRowScale(s_row, scale_dtype, r);
        for (std::size_t dc = 0; dc < 16U; ++dc) {
          const std::size_t c = kt * 16U + dc;
          w_rot[r * cols + c] = PackedWeight(*info, q[dr * 16U + dc], unit, s);
        }
      }
    }
  }
  return true;
}

bool DecodeMatrixOriginal(format::FitqCode code, std::size_t rows, std::size_t cols,
                          bool input_major, float unit, format::AffineScale scale_dtype,
                          std::size_t rot_in, std::size_t rot_out, std::span<const std::byte> codes,
                          std::span<const std::byte> s_row, std::span<const std::uint32_t> in_signs,
                          std::span<const std::uint32_t> out_signs, std::span<float> w_orig) {
  if (w_orig.size() < rows * cols) return false;
  if (code == format::FitqCode::kPlain8) {
    std::span<const std::uint8_t> u8(reinterpret_cast<const std::uint8_t*>(codes.data()),
                                     codes.size());
    if (!DecodePlain8Rotated(rows, cols, scale_dtype, u8, s_row, w_orig)) return false;
  } else {
    if (!DecodeMatrixRotated(code, rows, cols, input_major, unit, scale_dtype, codes, s_row,
                             w_orig)) {
      return false;
    }
  }
  // W = diag(s_out) * had_out * W_tilde * had_in * diag(s_in).
  // First apply R_in^{-1} = diag(s_in) * had_in to each row.
  std::vector<float> row_buf(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    std::copy_n(w_orig.data() + r * cols, cols, row_buf.begin());
    if (!ApplyOutputRotationInverse(row_buf, rot_in, in_signs)) return false;
    std::copy(row_buf.begin(), row_buf.end(), w_orig.data() + r * cols);
  }
  // Then apply R_out^{-1} = diag(s_out) * had_out to each column.
  std::vector<float> col_buf(rows);
  for (std::size_t c = 0; c < cols; ++c) {
    for (std::size_t r = 0; r < rows; ++r) col_buf[r] = w_orig[r * cols + c];
    if (!ApplyOutputRotationInverse(col_buf, rot_out, out_signs)) return false;
    for (std::size_t r = 0; r < rows; ++r) w_orig[r * cols + c] = col_buf[r];
  }
  return true;
}

bool DecodeInt8Row(std::span<const std::uint8_t> u8_row, std::uint16_t scale_f16,
                   std::span<float> out) {
  if (out.size() < u8_row.size()) return false;
  const float s = F16ToF32(scale_f16);
  for (std::size_t i = 0; i < u8_row.size(); ++i) {
    out[i] = s * static_cast<float>(static_cast<int>(u8_row[i]) - 128);
  }
  return true;
}

bool DecodePackedRow(format::FitqCode code, std::span<const std::uint32_t> row_words, std::size_t d,
                     float unit, std::uint16_t scale_f16, std::span<float> out) {
  const auto* info = format::FitqCodeInfoOf(code);
  if (!info || info->family == format::FitqFamily::kPlain8) return false;
  const auto need_words = format::FitqPackedRowWords(code, d);
  if (!need_words || row_words.size() < *need_words || out.size() < d) return false;
  const float s = F16ToF32(scale_f16);
  std::size_t word_off = 0;
  std::size_t val_off = 0;
  std::array<std::uint8_t, 256> q{};
  const std::size_t full_pieces = d / 256U;
  for (std::size_t p = 0; p < full_pieces; ++p) {
    const auto piece = row_words.subspan(word_off, info->words_per_tile);
    if (!DecodeTile(code, piece, q)) return false;
    for (std::size_t i = 0; i < 256U; ++i) {
      out[val_off + i] = PackedWeight(*info, q[i], unit, s);
    }
    word_off += info->words_per_tile;
    val_off += 256U;
  }
  const std::size_t tail = d % 256U;
  if (tail != 0U) {
    const std::size_t tail_words = *need_words - word_off;
    const auto piece = row_words.subspan(word_off, tail_words);
    if (!CheckPadBits(code, piece, tail)) return false;
    std::vector<std::uint8_t> qt(tail);
    if (!DecodeRing(code, piece, tail, qt)) return false;
    for (std::size_t i = 0; i < tail; ++i) {
      out[val_off + i] = PackedWeight(*info, qt[i], unit, s);
    }
  }
  return true;
}

bool A8MatVec(format::FitqCode code, std::size_t rows, std::size_t cols, bool input_major,
              float unit, format::AffineScale scale_dtype, std::size_t rot_in, std::size_t rot_out,
              std::size_t a8_block_size, std::span<const std::byte> codes,
              std::span<const std::byte> s_row, std::span<const std::uint32_t> in_signs,
              std::span<const std::uint32_t> out_signs, std::span<const float> x,
              std::span<float> y) {
  if (x.size() < cols || y.size() < rows || rows == 0 || cols == 0) return false;
  if (scale_dtype != format::AffineScale::kF16 && scale_dtype != format::AffineScale::kF32) {
    return false;
  }
  const std::size_t scale_elem = scale_dtype == format::AffineScale::kF32 ? 4U : 2U;
  if (s_row.size() / scale_elem < rows) return false;
  const std::size_t blk = a8_block_size == 0U ? cols : a8_block_size;
  if (cols % blk != 0U) return false;
  const auto* info = format::FitqCodeInfoOf(code);
  if (!info) return false;

  std::vector<float> x_rot(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(cols));
  if (!ApplyInputRotation(x_rot, rot_in, in_signs)) return false;

  const std::size_t n_blocks = cols / blk;
  std::vector<std::int8_t> a_q(cols);
  std::vector<float> a_scale(n_blocks);
  std::vector<std::int64_t> a_sum(n_blocks, 0);
  for (std::size_t b = 0; b < n_blocks; ++b) {
    float amax = 1e-8f;
    for (std::size_t j = 0; j < blk; ++j) {
      amax = std::max(amax, std::fabs(x_rot[b * blk + j]));
    }
    const float inv_s = 127.0f / amax;
    a_scale[b] = amax / 127.0f;
    std::int64_t sum = 0;
    for (std::size_t j = 0; j < blk; ++j) {
      const auto q = static_cast<std::int32_t>(RoundTiesEvenClamp127(x_rot[b * blk + j] * inv_s));
      a_q[b * blk + j] = static_cast<std::int8_t>(q);
      sum += q;
    }
    a_sum[b] = sum;
  }

  const float centre = static_cast<float>(static_cast<double>(info->centre_256) / 256.0);
  std::vector<std::uint8_t> q_mat(rows * cols);
  if (code == format::FitqCode::kPlain8) {
    if (codes.size() < rows * cols) return false;
    std::memcpy(q_mat.data(), codes.data(), rows * cols);
  } else {
    if (rows % 16U != 0U || cols % 16U != 0U) return false;
    const auto need_streams = format::FitqTileStreamBytes(code, cols, rows);
    if (!need_streams || codes.size() < *need_streams) return false;
    const std::size_t n_tiles = rows / 16U;
    const std::size_t k_tiles = cols / 16U;
    const std::size_t w_words = info->words_per_tile;
    const std::size_t tile_bytes = w_words * 4U;
    std::vector<std::uint32_t> tile_u32(w_words);
    std::array<std::uint8_t, 256> qt{};
    for (std::size_t rt = 0; rt < n_tiles; ++rt) {
      for (std::size_t kt = 0; kt < k_tiles; ++kt) {
        const std::size_t tile_idx = input_major ? (kt * n_tiles + rt) : (rt * k_tiles + kt);
        std::memcpy(tile_u32.data(), codes.data() + tile_idx * tile_bytes, tile_bytes);
        if (!DecodeTile(code, tile_u32, qt)) return false;
        for (std::size_t dr = 0; dr < 16U; ++dr) {
          std::copy_n(qt.data() + dr * 16U, 16U, q_mat.data() + (rt * 16U + dr) * cols + kt * 16U);
        }
      }
    }
  }

  std::vector<float> y_rot(rows, 0.0f);
  const float effective_unit = code == format::FitqCode::kPlain8 ? 1.0f : unit;
  for (std::size_t r = 0; r < rows; ++r) {
    const float sr = ReadRowScale(s_row, scale_dtype, r);
    const float row_scale = effective_unit * sr;
    float acc = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
      std::int64_t dot = 0;
      const std::size_t base = b * blk;
      for (std::size_t j = 0; j < blk; ++j) {
        dot += static_cast<std::int64_t>(a_q[base + j]) *
               static_cast<std::int64_t>(q_mat[r * cols + base + j]);
      }
      acc += a_scale[b] * (static_cast<float>(dot) - (centre * static_cast<float>(a_sum[b])));
    }
    y_rot[r] = row_scale * acc;
  }
  if (!ApplyOutputRotationInverse(y_rot, rot_out, out_signs)) return false;
  std::copy(y_rot.begin(), y_rot.end(), y.begin());
  return true;
}

}  // namespace llmp::kernels::reference::fitq
