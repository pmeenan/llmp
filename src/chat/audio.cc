// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/audio.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <numeric>
#include <optional>
#include <utility>

#include "chat/media_decode.h"

namespace llmp::chat {
namespace {

std::unexpected<std::string> Bad(const std::string& why) {
  return std::unexpected("audio: " + why);
}

// ------------------------------------------------------------------ WAV

std::uint32_t U32(std::span<const std::uint8_t> b, std::size_t at, bool big) {
  return big ? (std::uint32_t{b[at]} << 24U) | (std::uint32_t{b[at + 1]} << 16U) |
                   (std::uint32_t{b[at + 2]} << 8U) | std::uint32_t{b[at + 3]}
             : std::uint32_t{b[at]} | (std::uint32_t{b[at + 1]} << 8U) |
                   (std::uint32_t{b[at + 2]} << 16U) | (std::uint32_t{b[at + 3]} << 24U);
}
std::uint16_t U16(std::span<const std::uint8_t> b, std::size_t at, bool big) {
  return static_cast<std::uint16_t>(big ? (b[at] << 8U) | b[at + 1] : b[at] | (b[at + 1] << 8U));
}

constexpr std::uint16_t kPcm = 1, kFloat = 3, kExtensible = 0xFFFE;

struct WavLayout {
  AudioHeader header;
  bool big = false;
  std::size_t data = 0;  // the first sample's byte
  std::uint16_t block = 0;
};

std::expected<WavLayout, std::string> ParseWav(std::span<const std::uint8_t> b) {
  if (b.size() < 12) return Bad("too short for a RIFF header");
  const bool riff = std::memcmp(b.data(), "RIFF", 4) == 0;
  const bool rifx = std::memcmp(b.data(), "RIFX", 4) == 0;
  if ((!riff && !rifx) || std::memcmp(b.data() + 8, "WAVE", 4) != 0)
    return Bad("not a RIFF WAVE file (FLAC, MP3 and Ogg are not decoded yet)");
  WavLayout out;
  out.big = rifx;
  out.header.container = "wav";
  std::optional<std::uint16_t> format;
  std::size_t at = 12;
  bool have_fmt = false;
  while (at + 8 <= b.size()) {
    const std::uint32_t size = U32(b, at + 4, out.big);
    const std::size_t body = at + 8;
    const std::size_t left = b.size() - body;
    if (std::memcmp(b.data() + at, "fmt ", 4) == 0) {
      if (size < 16 || size > left) return Bad("a malformed fmt chunk");
      format = U16(b, body, out.big);
      out.header.channels = U16(b, body + 2, out.big);
      out.header.rate = U32(b, body + 4, out.big);
      out.block = U16(b, body + 12, out.big);
      out.header.bits = U16(b, body + 14, out.big);
      if (*format == kExtensible) {
        if (size < 40) return Bad("a WAVE_FORMAT_EXTENSIBLE fmt chunk shorter than 40 bytes");
        // The subformat GUID's first two bytes are the format tag.
        format = U16(b, body + 24, out.big);
      }
      have_fmt = true;
    } else if (std::memcmp(b.data() + at, "data", 4) == 0) {
      if (!have_fmt) return Bad("a data chunk before its fmt chunk");
      out.data = body;
      // A streaming writer's size (0 or 0xFFFFFFFF) or one past the file:
      // the whole blocks present are the data (permissive, D-109).
      const std::uint64_t present = std::min<std::uint64_t>(size, left);
      if (out.block == 0) return Bad("a zero block alignment");
      out.header.frames = present / out.block;
      break;
    }
    // Chunks are word aligned.
    const std::uint64_t next = std::uint64_t{body} + size + (size & 1U);
    if (next > b.size()) return Bad("a chunk runs past the file before the data chunk");
    at = static_cast<std::size_t>(next);
  }
  if (!have_fmt || out.data == 0) return Bad("no fmt or data chunk");
  auto& h = out.header;
  if (h.channels == 0) return Bad("zero channels");
  if (h.rate < kLeastAudioRate || h.rate > kMostAudioRate)
    return Bad(std::format("a {} Hz sample rate is outside the {} to {} Hz decoded", h.rate,
                           kLeastAudioRate, kMostAudioRate));
  const std::uint16_t tag = format.value_or(0);  // set: have_fmt
  if (tag == kPcm) {
    if (h.bits != 8 && h.bits != 16 && h.bits != 24 && h.bits != 32)
      return Bad(std::format("{}-bit PCM is not decoded", h.bits));
  } else if (tag == kFloat) {
    if (h.bits != 32 && h.bits != 64)
      return Bad(std::format("{}-bit float is not decoded", h.bits));
    h.floating = true;
  } else {
    return Bad(std::format("WAVE format {:#06x} is not decoded (PCM and float are)", tag));
  }
  if (std::uint64_t{h.bits} / 8 * h.channels != out.block)
    return Bad("the block alignment is not the channels' sample bytes");
  return out;
}

double Sample(std::span<const std::uint8_t> b, std::size_t at, const WavLayout& w) {
  const auto& h = w.header;
  if (h.floating) {
    if (h.bits == 32) {
      std::uint32_t bits = U32(b, at, w.big);
      float v = 0;
      std::memcpy(&v, &bits, 4);
      return v;
    }
    const std::uint64_t lo = U32(b, at + (w.big ? 4 : 0), w.big);
    const std::uint64_t hi = U32(b, at + (w.big ? 0 : 4), w.big);
    const std::uint64_t bits = (hi << 32U) | lo;
    double v = 0;
    std::memcpy(&v, &bits, 8);
    return v;
  }
  switch (h.bits) {
    case 8:
      return (static_cast<int>(b[at]) - 128) / 128.0;
    case 16:
      return static_cast<std::int16_t>(U16(b, at, w.big)) / 32768.0;
    case 24: {
      const std::uint32_t v =
          w.big ? (std::uint32_t{b[at]} << 16U) | (std::uint32_t{b[at + 1]} << 8U) | b[at + 2]
                : std::uint32_t{b[at]} | (std::uint32_t{b[at + 1]} << 8U) |
                      (std::uint32_t{b[at + 2]} << 16U);
      const auto s = static_cast<std::int32_t>(v << 8U) >> 8;
      return s / 8388608.0;
    }
    default:
      return static_cast<std::int32_t>(U32(b, at, w.big)) / 2147483648.0;
  }
}

// ------------------------------------------------------------ resampler

// The filter: Kaiser-windowed sinc, ZEROS zero crossings each side of the
// lower rate's cutoff, at ROLLOFF of its Nyquist (measured against soxr VHQ
// in docs/experiments/m35-p4-audio, "The resampler").
constexpr double kZeros = 128.0;
constexpr double kBeta = 14.0;
constexpr double kRolloff = 0.958;
// Exact phase tables up to this many phases; past it, a table of this many
// steps an input sample, interpolated linearly.
constexpr std::uint64_t kExactPhases = 4096;
// The table's bytes at most: a filter of more taps (a source rate far above
// the target's) interpolates between fewer steps instead.
constexpr std::uint64_t kTableBytes = std::uint64_t{32} << 20U;

double BesselI0(double x) {
  double sum = 1;
  double term = 1;
  const double q = x * x / 4;
  for (int k = 1; k < 64; ++k) {
    term *= q / (static_cast<double>(k) * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

struct Kernel {
  double cutoff = 0;  // cycles an input sample
  double half = 0;    // half width in input samples
  double norm = 0;    // 1 / I0(beta)
  double operator()(double x) const {
    const double u = x / half;
    if (u <= -1 || u >= 1) return 0;
    const double a = 2 * cutoff * x;
    const double sinc = a == 0 ? 1 : std::sin(std::numbers::pi * a) / (std::numbers::pi * a);
    return 2 * cutoff * sinc * BesselI0(kBeta * std::sqrt(1 - (u * u))) * norm;
  }
};

// ----------------------------------------------------------------- FFT

// An in-place radix-2 complex FFT of a power-of-two length.
void Fft(std::vector<std::complex<double>>& a, const std::vector<std::complex<double>>& twiddle) {
  const std::size_t n = a.size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1U;
    for (; j & bit; bit >>= 1U) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (std::size_t len = 2; len <= n; len <<= 1U) {
    const std::size_t step = n / len;
    for (std::size_t i = 0; i < n; i += len)
      for (std::size_t k = 0; k < len / 2; ++k) {
        const auto t = a[i + k + (len / 2)] * twiddle[k * step];
        a[i + k + (len / 2)] = a[i + k] - t;
        a[i + k] += t;
      }
  }
}

double HzToMel(double hz) { return 2595.0 * std::log10(1.0 + (hz / 700.0)); }
double MelToHz(double mel) { return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0); }

// Slaney mel scale (librosa / HF transformers.audio_utils): linear below 1000 Hz,
// logarithmic above.
double HzToMelSlaney(double hz) {
  constexpr double kFSp = 200.0 / 3.0;
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = kMinLogHz / kFSp;
  const double logstep = std::log(6.4) / 27.0;
  if (hz >= kMinLogHz) return kMinLogMel + (std::log(hz / kMinLogHz) / logstep);
  return hz / kFSp;
}
double MelToHzSlaney(double mel) {
  constexpr double kFSp = 200.0 / 3.0;
  constexpr double kMinLogHz = 1000.0;
  constexpr double kMinLogMel = kMinLogHz / kFSp;
  const double logstep = std::log(6.4) / 27.0;
  if (mel >= kMinLogMel) return kMinLogHz * std::exp(logstep * (mel - kMinLogMel));
  return mel * kFSp;
}

// Cached Whisper log-mel tables (window, sparse Slaney filterbank, 2D DFT twiddles)
// keyed by MelSpec geometry so repeated windows/requests do not rebuild trig tables.
struct WhisperMelPlan {
  std::uint32_t rate = 0;
  std::uint32_t frame = 0;
  std::uint32_t fft = 0;
  std::uint32_t bins = 0;
  double min_hz = 0.0;
  double max_hz = 0.0;
  std::size_t m_fac = 1;
  std::size_t n_fac = 1;
  struct MelBin {
    std::size_t first = 0;
    std::vector<double> weights;
  };
  std::vector<float> win_f;
  std::vector<MelBin> filters;
  std::vector<float> tw_n_re, tw_n_im;
  std::vector<float> tw_m_re, tw_m_im;
  std::vector<float> tw_mn_re, tw_mn_im;
};

std::shared_ptr<const WhisperMelPlan> GetWhisperMelPlan(const MelSpec& spec) {
  static std::mutex mu;
  static std::shared_ptr<const WhisperMelPlan> cached;
  {
    const std::scoped_lock lock(mu);
    if (cached && cached->rate == spec.rate && cached->frame == spec.frame &&
        cached->fft == spec.fft && cached->bins == spec.bins && cached->min_hz == spec.min_hz &&
        cached->max_hz == spec.max_hz) {
      return cached;
    }
  }
  auto plan = std::make_shared<WhisperMelPlan>();
  plan->rate = spec.rate;
  plan->frame = spec.frame;
  plan->fft = spec.fft;
  plan->bins = spec.bins;
  plan->min_hz = spec.min_hz;
  plan->max_hz = spec.max_hz;
  const std::size_t n_fft = spec.fft;
  const std::size_t n_bins = (n_fft / 2) + 1;

  plan->win_f.resize(spec.frame);
  for (std::uint32_t i = 0; i < spec.frame; ++i)
    plan->win_f[i] =
        static_cast<float>(0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * i / spec.frame)));

  const double mel_min = HzToMelSlaney(spec.min_hz);
  const double mel_max = HzToMelSlaney(spec.max_hz);
  std::vector<double> hz_pts(spec.bins + 2);
  for (std::size_t i = 0; i < hz_pts.size(); ++i) {
    const double m = mel_min + ((mel_max - mel_min) * static_cast<double>(i) /
                                static_cast<double>(spec.bins + 1));
    hz_pts[i] = MelToHzSlaney(m);
  }
  plan->filters.resize(spec.bins);
  const double nyquist = static_cast<double>(spec.rate) / 2.0;
  std::vector<double> row(n_bins);
  for (std::uint32_t m = 0; m < spec.bins; ++m) {
    const double f_lo = hz_pts[m];
    const double f_mid = hz_pts[m + 1];
    const double f_hi = hz_pts[m + 2];
    const double enorm = 2.0 / (f_hi - f_lo);
    std::size_t first = n_bins;
    std::size_t last = 0;
    std::ranges::fill(row, 0.0);
    for (std::size_t k = 0; k < n_bins; ++k) {
      const double f = nyquist * static_cast<double>(k) / static_cast<double>(n_bins - 1);
      const double down = (f - f_lo) / (f_mid - f_lo);
      const double up = (f_hi - f) / (f_hi - f_mid);
      const double w = std::max(0.0, std::min(down, up)) * enorm;
      if (w > 0.0) {
        if (first == n_bins) first = k;
        last = k + 1;
        row[k] = w;
      }
    }
    if (first < last) {
      plan->filters[m].first = first;
      plan->filters[m].weights.assign(row.begin() + static_cast<std::ptrdiff_t>(first),
                                      row.begin() + static_cast<std::ptrdiff_t>(last));
    }
  }

  std::size_t m_fac = 1;
  for (std::size_t d = 2; d * d <= n_fft; ++d) {
    if (n_fft % d == 0) m_fac = d;
  }
  const std::size_t n_fac = n_fft / m_fac;
  plan->m_fac = m_fac;
  plan->n_fac = n_fac;
  plan->tw_n_re.resize(n_fac * n_fac);
  plan->tw_n_im.resize(n_fac * n_fac);
  for (std::size_t k = 0; k < n_fac; ++k) {
    for (std::size_t n = 0; n < n_fac; ++n) {
      const double a =
          -2.0 * std::numbers::pi * static_cast<double>(k * n) / static_cast<double>(n_fac);
      plan->tw_n_re[(k * n_fac) + n] = static_cast<float>(std::cos(a));
      plan->tw_n_im[(k * n_fac) + n] = static_cast<float>(std::sin(a));
    }
  }
  plan->tw_m_re.resize(m_fac * m_fac);
  plan->tw_m_im.resize(m_fac * m_fac);
  for (std::size_t k = 0; k < m_fac; ++k) {
    for (std::size_t n = 0; n < m_fac; ++n) {
      const double a =
          -2.0 * std::numbers::pi * static_cast<double>(k * n) / static_cast<double>(m_fac);
      plan->tw_m_re[(k * m_fac) + n] = static_cast<float>(std::cos(a));
      plan->tw_m_im[(k * m_fac) + n] = static_cast<float>(std::sin(a));
    }
  }
  plan->tw_mn_re.resize(m_fac * n_fac);
  plan->tw_mn_im.resize(m_fac * n_fac);
  for (std::size_t k = 0; k < n_fac; ++k) {
    for (std::size_t m = 0; m < m_fac; ++m) {
      const double a =
          -2.0 * std::numbers::pi * static_cast<double>(k * m) / static_cast<double>(n_fft);
      plan->tw_mn_re[(k * m_fac) + m] = static_cast<float>(std::cos(a));
      plan->tw_mn_im[(k * m_fac) + m] = static_cast<float>(std::sin(a));
    }
  }
  const std::scoped_lock lock(mu);
  cached = plan;
  return plan;
}

// Compute Whisper log-mel spectrogram matching HF WhisperFeatureExtractor:
// right zero-pad to window, reflect pad by fft/2, periodic Hann window,
// power spectrum |STFT|^2, drop last frame, Slaney mel filterbank with area
// norm, log10(max(x, floor)), clamp to [max-8, max], (x+4)/4.
// Output layout: WHCN [frames, 1, bins, 1] (out[m * frames + t]).
std::expected<std::vector<float>, std::string> WhisperLogMel(std::span<const float> samples,
                                                             const MelSpec& spec) {
  const bool unpadded = spec.style == MelStyle::kWhisperUnpadded;
  const std::uint64_t n_samples = (!unpadded && spec.window != 0) ? spec.window : samples.size();
  const std::uint64_t frames = n_samples / spec.hop;
  if (frames == 0) return std::vector<float>{};
  const std::size_t n_fft = spec.fft;
  const std::size_t n_bins = (n_fft / 2) + 1;
  const std::size_t pad = n_fft / 2;

  std::size_t padded_size = 0;
  std::size_t out_size = 0;
  if (n_samples > std::numeric_limits<std::size_t>::max() ||
      __builtin_add_overflow(static_cast<std::size_t>(n_samples), 2 * pad, &padded_size) ||
      frames > std::numeric_limits<std::size_t>::max() ||
      __builtin_mul_overflow(static_cast<std::size_t>(spec.bins), static_cast<std::size_t>(frames),
                             &out_size)) {
    return Bad("whisper log-mel dimensions overflow");
  }

  // Build padded signal directly without a separate `base` allocation:
  // [0..n_samples) zero-padded on right, reflect-padded by `pad` on both sides.
  const auto n_samp = static_cast<std::size_t>(n_samples);
  const std::size_t copy_n = std::min<std::size_t>(samples.size(), n_samp);
  const std::size_t nonzero_end = copy_n < n_samp ? (pad + copy_n) : padded_size;
  const std::size_t active_padded = std::min(padded_size, nonzero_end + n_fft);
  std::vector<float> padded(active_padded, 0.0F);
  const auto base_at = [&](std::size_t idx) -> float { return idx < copy_n ? samples[idx] : 0.0F; };
  for (std::size_t i = 0; i < pad; ++i) {
    const std::size_t src = n_samp > 1 ? std::min(pad - i, n_samp - 1) : 0;
    padded[i] = base_at(src);
  }
  std::copy_n(samples.begin(), copy_n, padded.begin() + static_cast<std::ptrdiff_t>(pad));
  if (copy_n + pad > n_samp) {
    for (std::size_t i = 0; i < pad; ++i) {
      const std::size_t src = n_samp > (i + 1) ? n_samp - 2 - i : 0;
      padded[pad + n_samp + i] = base_at(src);
    }
  }

  const auto plan = GetWhisperMelPlan(spec);
  const std::size_t m_fac = plan->m_fac;
  const std::size_t n_fac = plan->n_fac;
  const auto& win_f = plan->win_f;
  const auto& filters = plan->filters;
  const auto& tw_n_re = plan->tw_n_re;
  const auto& tw_n_im = plan->tw_n_im;
  const auto& tw_m_re = plan->tw_m_re;
  const auto& tw_m_im = plan->tw_m_im;
  const auto& tw_mn_re = plan->tw_mn_re;
  const auto& tw_mn_im = plan->tw_mn_im;

  std::vector<float> x_t(n_fft, 0.0F);
  std::vector<float> s1_re(n_fft), s1_im(n_fft);
  std::vector<double> power(n_bins);
  const double floor_log10 = std::log10(spec.mel_floor);
  std::vector<float> out(out_size, static_cast<float>(floor_log10));
  double max_val = floor_log10;

  for (std::uint64_t t = 0; t < frames; ++t) {
    const std::size_t start = static_cast<std::size_t>(t * spec.hop);
    if (start >= nonzero_end) continue;
    // Transpose windowed input into [m_fac, n_fac] so Stage 1 dot products are unit-stride.
    if (spec.frame < n_fft) std::ranges::fill(x_t, 0.0F);
    for (std::size_t n2 = 0; n2 < n_fac; ++n2) {
      for (std::size_t m = 0; m < m_fac; ++m) {
        const std::size_t idx = (n2 * m_fac) + m;
        x_t[(m * n_fac) + n2] = idx < spec.frame ? padded[start + idx] * win_f[idx] : 0.0F;
      }
    }

    // Stage 1: m_fac real-input DFTs of length n_fac along contiguous rows of x_t.
    for (std::size_t k2 = 0; k2 < n_fac; ++k2) {
      const float* row_re = &tw_n_re[k2 * n_fac];
      const float* row_im = &tw_n_im[k2 * n_fac];
      const float* mn_re = &tw_mn_re[k2 * m_fac];
      const float* mn_im = &tw_mn_im[k2 * m_fac];
      float* dst_re = &s1_re[k2 * m_fac];
      float* dst_im = &s1_im[k2 * m_fac];
      for (std::size_t m = 0; m < m_fac; ++m) {
        const float* xm = &x_t[m * n_fac];
        float sr = 0.0F;
        float si = 0.0F;
        for (std::size_t n2 = 0; n2 < n_fac; ++n2) {
          const float xv = xm[n2];
          sr += xv * row_re[n2];
          si += xv * row_im[n2];
        }
        dst_re[m] = (sr * mn_re[m]) - (si * mn_im[m]);
        dst_im[m] = (sr * mn_im[m]) + (si * mn_re[m]);
      }
    }
    // Stage 2: combine along m_fac for frequency index k = k1 * n_fac + k2 < n_bins.
    for (std::size_t k = 0; k < n_bins; ++k) {
      const std::size_t k1 = k / n_fac;
      const std::size_t k2 = k % n_fac;
      const float* sr_row = &s1_re[k2 * m_fac];
      const float* si_row = &s1_im[k2 * m_fac];
      const float* tr_row = &tw_m_re[k1 * m_fac];
      const float* ti_row = &tw_m_im[k1 * m_fac];
      float re = 0.0F;
      float im = 0.0F;
      for (std::size_t m = 0; m < m_fac; ++m) {
        re += (sr_row[m] * tr_row[m]) - (si_row[m] * ti_row[m]);
        im += (sr_row[m] * ti_row[m]) + (si_row[m] * tr_row[m]);
      }
      power[k] = (static_cast<double>(re) * static_cast<double>(re)) +
                 (static_cast<double>(im) * static_cast<double>(im));
    }

    for (std::uint32_t m = 0; m < spec.bins; ++m) {
      double mel = 0.0;
      const auto& fb = filters[m];
      for (std::size_t j = 0; j < fb.weights.size(); ++j)
        mel += fb.weights[j] * power[fb.first + j];
      const double log_v = std::log10(std::max(mel, spec.mel_floor));
      max_val = std::max(max_val, log_v);
      const std::size_t dst_idx =
          unpadded
              ? (static_cast<std::size_t>(t) * static_cast<std::size_t>(spec.bins)) + std::size_t{m}
              : (std::size_t{m} * static_cast<std::size_t>(frames)) + static_cast<std::size_t>(t);
      out[dst_idx] = static_cast<float>(log_v);
    }
  }

  const float clamp_lo = static_cast<float>(max_val - 8.0);
  for (float& v : out) v = (std::max(v, clamp_lo) + 4.0F) / 4.0F;
  return out;
}

// Compute Slaney-norm magnitude log-mel spectrogram matching Qwen3-TTS's
// mel_spectrogram (qwen_tts/core/models/modeling_qwen3_tts.py): reflect-pad by
// (n_fft - hop) / 2 on each side, periodic Hann window, onesided STFT
// magnitude sqrt(|STFT|^2 + 1e-9), Slaney mel filterbank with area norm
// 2 / (f_hi - f_lo), natural log(max(mel, mel_floor)).
// Output layout: WHCN [frames, 1, bins, 1] (out[m * frames + t]).
std::expected<std::vector<float>, std::string> SlaneyMagnitudeLogMel(std::span<const float> samples,
                                                                     const MelSpec& spec) {
  const std::size_t n_fft = spec.fft;
  const std::size_t n_bins = (n_fft / 2) + 1;
  if (spec.hop > n_fft) return Bad("slaney magnitude log-mel requires hop <= fft");
  const std::size_t pad = (n_fft - spec.hop) / 2;
  if (samples.size() <= pad)
    return Bad(std::format("audio clip ({} samples) is too short for reflect padding ({})",
                           samples.size(), pad));
  const std::uint64_t frames = MelFrames(samples.size(), spec);
  if (frames == 0) return std::vector<float>{};
  std::size_t padded_size = 0;
  std::size_t out_size = 0;
  if (__builtin_add_overflow(samples.size(), 2 * pad, &padded_size) ||
      frames > std::numeric_limits<std::size_t>::max() ||
      __builtin_mul_overflow(static_cast<std::size_t>(spec.bins), static_cast<std::size_t>(frames),
                             &out_size)) {
    return Bad("slaney magnitude log-mel dimensions overflow");
  }

  std::vector<float> padded(padded_size, 0.0F);
  for (std::size_t i = 0; i < pad; ++i) padded[i] = samples[pad - i];
  std::copy(samples.begin(), samples.end(), padded.begin() + static_cast<std::ptrdiff_t>(pad));
  for (std::size_t i = 0; i < pad; ++i)
    padded[pad + samples.size() + i] = samples[samples.size() - 2 - i];

  // Periodic Hann window (torch.hann_window(win_size)).
  std::vector<double> window(spec.frame);
  for (std::uint32_t i = 0; i < spec.frame; ++i)
    window[i] = 0.5 * (1.0 - std::cos(2.0 * std::numbers::pi * i / spec.frame));

  // Slaney mel filterbank with Slaney area normalization (2 / (f_hi - f_lo)).
  const double mel_min = HzToMelSlaney(spec.min_hz);
  const double mel_max = HzToMelSlaney(spec.max_hz);
  std::vector<double> hz_pts(spec.bins + 2);
  for (std::size_t i = 0; i < hz_pts.size(); ++i) {
    const double m = mel_min + ((mel_max - mel_min) * static_cast<double>(i) /
                                static_cast<double>(spec.bins + 1));
    hz_pts[i] = MelToHzSlaney(m);
  }
  struct MelBin {
    std::size_t first = 0;
    std::vector<double> weights;
  };
  std::vector<MelBin> filters(spec.bins);
  const double nyquist = static_cast<double>(spec.rate) / 2.0;
  for (std::uint32_t m = 0; m < spec.bins; ++m) {
    const double f_lo = hz_pts[m];
    const double f_mid = hz_pts[m + 1];
    const double f_hi = hz_pts[m + 2];
    const double enorm = 2.0 / (f_hi - f_lo);
    std::size_t first = n_bins;
    std::size_t last = 0;
    std::vector<double> row(n_bins, 0.0);
    for (std::size_t k = 0; k < n_bins; ++k) {
      const double f = nyquist * static_cast<double>(k) / static_cast<double>(n_bins - 1);
      const double down = (f - f_lo) / (f_mid - f_lo);
      const double up = (f_hi - f) / (f_hi - f_mid);
      const double w = std::max(0.0, std::min(down, up)) * enorm;
      if (w > 0.0) {
        if (first == n_bins) first = k;
        last = k + 1;
        row[k] = w;
      }
    }
    if (first < last) {
      filters[m].first = first;
      filters[m].weights.assign(row.begin() + static_cast<std::ptrdiff_t>(first),
                                row.begin() + static_cast<std::ptrdiff_t>(last));
    }
  }

  std::vector<std::complex<double>> twiddle(n_fft / 2);
  for (std::size_t k = 0; k < twiddle.size(); ++k)
    twiddle[k] = std::polar(
        1.0, -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n_fft));

  std::vector<std::complex<double>> buf(n_fft);
  std::vector<double> mag(n_bins);
  std::vector<float> out(out_size);
  const std::size_t win_offset = (n_fft - spec.frame) / 2;

  for (std::uint64_t t = 0; t < frames; ++t) {
    const std::size_t start = static_cast<std::size_t>(t * spec.hop);
    std::ranges::fill(buf, std::complex<double>{});
    for (std::uint32_t i = 0; i < spec.frame; ++i)
      buf[win_offset + i] = static_cast<double>(padded[start + i]) * window[i];
    Fft(buf, twiddle);
    for (std::size_t k = 0; k < n_bins; ++k) mag[k] = std::sqrt(std::norm(buf[k]) + 1e-9);
    for (std::uint32_t m = 0; m < spec.bins; ++m) {
      double mel = 0.0;
      const auto& fb = filters[m];
      for (std::size_t j = 0; j < fb.weights.size(); ++j) mel += fb.weights[j] * mag[fb.first + j];
      out[(std::size_t{m} * static_cast<std::size_t>(frames)) + static_cast<std::size_t>(t)] =
          static_cast<float>(std::log(std::max(mel, spec.mel_floor)));
    }
  }
  return out;
}

}  // namespace

std::expected<AudioHeader, std::string> InspectAudio(std::span<const std::uint8_t> bytes,
                                                     double max_seconds, std::uint64_t max_frames,
                                                     const std::function<bool()>* cancelled,
                                                     bool* frame_limit_hit) {
  // MediaIn: compressed containers through FFmpeg, counted exactly by a
  // decode that keeps no samples (a container's stated duration is checked
  // first, and the count stops at the bound).
  if (!media::SniffAudio(bytes).empty()) {
    auto counted = media::DecodeAudio(bytes, {.max_seconds = max_seconds,
                                              .max_frames = max_frames,
                                              .count_only = true,
                                              .frame_limit_hit = frame_limit_hit,
                                              .cancelled = cancelled});
    if (!counted) return std::unexpected(counted.error());
    return counted->header;
  }
  auto w = ParseWav(bytes);
  if (!w) return std::unexpected(w.error());
  return w->header;
}

std::expected<DecodedAudio, std::string> DecodeAudio(std::span<const std::uint8_t> bytes,
                                                     std::uint64_t max_frames,
                                                     const std::function<bool()>* cancelled) {
  if (!media::SniffAudio(bytes).empty())
    return media::DecodeAudio(bytes, {.max_frames = max_frames, .cancelled = cancelled});
  auto w = ParseWav(bytes);
  if (!w) return std::unexpected(w.error());
  const auto& h = w->header;
  if (max_frames != 0 && h.frames > max_frames)
    return Bad(std::format("{} frames exceed the {} this request can hold", h.frames, max_frames));
  DecodedAudio out{.header = h, .mono = {}};
  out.mono.resize(static_cast<std::size_t>(h.frames));
  const std::size_t bytes_per = h.bits / 8U;
  for (std::uint64_t f = 0; f < h.frames; ++f) {
    double sum = 0;
    const std::size_t at = w->data + (static_cast<std::size_t>(f) * w->block);
    for (std::uint16_t c = 0; c < h.channels; ++c) {
      const double v = Sample(bytes, at + (c * bytes_per), *w);
      if (!std::isfinite(v))
        return Bad(std::format("frame {} holds a sample that is not a finite number", f));
      sum += v;
    }
    out.mono[static_cast<std::size_t>(f)] = static_cast<float>(sum / h.channels);
  }
  return out;
}

std::expected<std::vector<float>, std::string> Resample(std::span<const float> samples,
                                                        std::uint32_t from, std::uint32_t to) {
  // The rates bound the filter and the output before anything is allocated:
  // taps grow with from / to, the output with to / from (at most 768 times
  // the input's samples).
  for (const auto rate : {from, to})
    if (rate < kLeastAudioRate || rate > kMostAudioRate)
      return Bad(std::format("a {} Hz rate is outside the {} to {} Hz resampled", rate,
                             kLeastAudioRate, kMostAudioRate));
  if (from == to) return std::vector<float>(samples.begin(), samples.end());
  const std::uint64_t g = std::gcd(from, to);
  const std::uint64_t up = to / g;
  const std::uint64_t down = from / g;
  if (g == 0 || down == 0) return Bad("a zero sample rate");  // unreachable: rates are bounded
  const std::uint64_t n = samples.size();
  std::uint64_t product = 0;
  if (__builtin_mul_overflow(n, up, &product)) return Bad("too many samples to resample");
  const std::uint64_t count = (product / down) + (product % down != 0 ? 1 : 0);
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float))
    return Bad("the resampled samples exceed addressable memory");
  Kernel kernel;
  kernel.cutoff = 0.5 * std::min(1.0, static_cast<double>(to) / from) * kRolloff;
  kernel.half = kZeros / (2 * kernel.cutoff);
  kernel.norm = 1.0 / BesselI0(kBeta);
  const auto reach = static_cast<std::int64_t>(std::ceil(kernel.half)) + 1;
  const auto taps = static_cast<std::size_t>((2 * reach) + 1);
  // Phase p (output time n·down/up = base + p/up) weights input base + j
  // for j in [-reach, reach]: kernel(p/up - j).
  // At most kTableBytes of weights (two rows held for the interpolation).
  const std::uint64_t affordable =
      std::max<std::uint64_t>(kTableBytes / (sizeof(double) * taps), 3) - 1;
  const std::uint64_t most_phases = std::min(kExactPhases, affordable);
  const bool exact = up <= most_phases;
  const std::uint64_t phases = exact ? up : most_phases;
  std::vector<double> table(static_cast<std::size_t>(phases + (exact ? 0 : 1)) * taps);
  for (std::uint64_t p = 0; p < phases + (exact ? 0 : 1); ++p)
    for (std::size_t j = 0; j < taps; ++j)
      table[(p * taps) + j] = kernel((static_cast<double>(p) / static_cast<double>(phases)) -
                                     static_cast<double>(static_cast<std::int64_t>(j) - reach));
  std::vector<float> out(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) {
    // i · down might overflow for absurd lengths; count ≤ n·up bounds it.
    const unsigned __int128 t = static_cast<unsigned __int128>(i) * down;
    const auto base = static_cast<std::int64_t>(t / up);
    const auto phase = static_cast<std::uint64_t>(t % up);
    const double* w = nullptr;
    const double* w2 = nullptr;
    double frac = 0;
    if (exact) {
      w = &table[phase * taps];
    } else {
      const double pos =
          static_cast<double>(phase) * static_cast<double>(phases) / static_cast<double>(up);
      const auto lo = static_cast<std::uint64_t>(pos);
      frac = pos - static_cast<double>(lo);
      w = &table[lo * taps];
      w2 = &table[(lo + 1) * taps];
    }
    double sum = 0;
    for (std::size_t j = 0; j < taps; ++j) {
      const std::int64_t k = base + static_cast<std::int64_t>(j) - reach;
      if (k < 0 || std::cmp_greater_equal(k, n)) continue;
      const double weight = exact ? w[j] : w[j] + ((w2[j] - w[j]) * frac);
      sum += weight * samples[static_cast<std::size_t>(k)];
    }
    out[static_cast<std::size_t>(i)] = static_cast<float>(sum);
  }
  return out;
}

std::expected<void, std::string> ValidateMelSpec(const MelSpec& s) {
  const bool is_whisper = s.style == MelStyle::kWhisper || s.style == MelStyle::kWhisperUnpadded;
  const bool pow2_ok = is_whisper || (s.fft & (s.fft - 1)) == 0;
  if (s.rate == 0 || s.bins == 0 || s.frame == 0 || s.hop == 0 || s.fft < 2 || s.fft < s.frame ||
      !pow2_ok || s.fft > (1U << 16U) || s.bins > 4096 || !(s.min_hz >= 0) ||
      !(s.max_hz > s.min_hz) || s.max_hz > s.rate / 2.0 || !(s.mel_floor > 0) ||
      (s.window != 0 && s.window < s.frame + 1))
    return Bad("a log-mel front end outside its bounds");
  if (s.style == MelStyle::kSlaneyMagnitude && s.hop > s.fft)
    return Bad("slaney magnitude log-mel requires hop <= fft");
  if (is_whisper) {
    // Bound 2D Cooley-Tukey twiddle tables: max(m_fac, n_fac) <= 1024 keeps
    // twiddle allocation <= 16 MiB and rejects large primes (e.g. 65521).
    std::size_t m_fac = 1;
    for (std::size_t d = 2; d * d <= s.fft; ++d) {
      if (s.fft % d == 0) m_fac = d;
    }
    const std::size_t n_fac = s.fft / m_fac;
    if (std::max(m_fac, n_fac) > 1024)
      return Bad("whisper log-mel fft has a prime factor exceeding 1024");
  }
  return {};
}

std::vector<AudioWindow> AudioWindows(std::uint64_t samples, const MelSpec& spec) {
  std::vector<AudioWindow> out;
  if (spec.window == 0 || samples <= spec.window) {
    out.push_back({0, samples});
    return out;
  }
  for (std::uint64_t start = 0; start < samples; start += spec.window)
    out.push_back({start, std::min(samples, start + spec.window)});
  return out;
}

std::uint64_t MelFrames(std::uint64_t samples, const MelSpec& spec) {
  if (spec.style == MelStyle::kWhisperUnpadded) return spec.hop != 0 ? samples / spec.hop : 0;
  if (spec.style == MelStyle::kWhisper) {
    const std::uint64_t n = spec.window != 0 ? spec.window : samples;
    return spec.hop != 0 ? n / spec.hop : 0;
  }
  if (spec.style == MelStyle::kSlaneyMagnitude) {
    const std::uint64_t pad = spec.fft >= spec.hop ? (spec.fft - spec.hop) / 2 : 0;
    const std::uint64_t padded = samples + (2 * pad);
    if (padded < spec.fft || spec.hop == 0) return 0;
    return ((padded - spec.fft) / spec.hop) + 1;
  }
  const std::uint64_t padded = samples + (spec.frame / 2);
  if (padded < spec.frame + 1) return 0;
  return ((padded - (spec.frame + 1)) / spec.hop) + 1;
}

std::expected<std::vector<float>, std::string> LogMelFeatures(std::span<const float> samples,
                                                              const MelSpec& spec) {
  if (auto ok = ValidateMelSpec(spec); !ok) return std::unexpected(ok.error());
  if (spec.style == MelStyle::kWhisper || spec.style == MelStyle::kWhisperUnpadded)
    return WhisperLogMel(samples, spec);
  if (spec.style == MelStyle::kSlaneyMagnitude) return SlaneyMagnitudeLogMel(samples, spec);
  const std::uint64_t frames = MelFrames(samples.size(), spec);
  const std::size_t bins = (spec.fft / 2) + 1;
  const std::uint32_t nyquist = spec.rate / 2;
  // transformers' window_function(frame): the periodic Hann window in F32.
  std::vector<float> window(spec.frame);
  for (std::uint32_t i = 0; i < spec.frame; ++i)
    window[i] = static_cast<float>(0.5 - (0.5 * std::cos(2 * std::numbers::pi * i / spec.frame)));
  // mel_filter_bank(norm=None, mel_scale="htk"): triangles between mel
  // points spaced evenly from min to max, over the FFT bins' frequencies.
  std::vector<double> points(spec.bins + 2);
  const double lo = HzToMel(spec.min_hz);
  const double hi = HzToMel(spec.max_hz);
  for (std::size_t i = 0; i < points.size(); ++i)
    points[i] =
        MelToHz(lo + ((hi - lo) * static_cast<double>(i) / static_cast<double>(points.size() - 1)));
  std::vector<double> filters(bins * spec.bins);
  for (std::size_t f = 0; f < bins; ++f) {
    const double hz =
        static_cast<double>(nyquist) * static_cast<double>(f) / static_cast<double>(bins - 1);
    for (std::uint32_t m = 0; m < spec.bins; ++m) {
      const double down = -(points[m] - hz) / (points[m + 1] - points[m]);
      const double up = (points[m + 2] - hz) / (points[m + 2] - points[m + 1]);
      filters[(f * spec.bins) + m] = std::max(0.0, std::min(down, up));
    }
  }
  std::vector<std::complex<double>> twiddle(spec.fft / 2);
  for (std::size_t k = 0; k < twiddle.size(); ++k)
    twiddle[k] = std::polar(1.0, -2 * std::numbers::pi * static_cast<double>(k) / spec.fft);
  std::vector<float> out(static_cast<std::size_t>(frames) * spec.bins);
  std::vector<std::complex<double>> a(spec.fft);
  std::vector<double> magnitude(bins);
  const std::int64_t pad = spec.frame / 2;
  for (std::uint64_t t = 0; t < frames; ++t) {
    std::ranges::fill(a, std::complex<double>{});
    for (std::uint32_t i = 0; i < spec.frame; ++i) {
      const std::int64_t k = static_cast<std::int64_t>((t * spec.hop) + i) - pad;
      const float x = k < 0 ? 0.0F : samples[static_cast<std::size_t>(k)];
      a[i] = static_cast<double>(x * window[i]);  // the product rounded to F32, as numpy's
    }
    Fft(a, twiddle);
    for (std::size_t f = 0; f < bins; ++f) magnitude[f] = std::abs(a[f]);
    for (std::uint32_t m = 0; m < spec.bins; ++m) {
      double mel = 0;
      for (std::size_t f = 0; f < bins; ++f) mel += magnitude[f] * filters[(f * spec.bins) + m];
      out[(t * spec.bins) + m] = static_cast<float>(std::log(mel + spec.mel_floor));
    }
  }
  return out;
}

}  // namespace llmp::chat
