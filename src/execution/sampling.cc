// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "execution/sampling.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::execution {

std::string_view SamplingErrorName(SamplingError e) {
  switch (e) {
    case SamplingError::kNoLogits:
      return "no-logits";
    case SamplingError::kInvalidLogits:
      return "invalid-logits";
    case SamplingError::kInvalidParams:
      return "invalid-params";
  }
  return "unknown";
}

std::array<std::uint32_t, 4> Philox4x32(std::array<std::uint32_t, 4> c,
                                        std::array<std::uint32_t, 2> k) {
  constexpr std::uint64_t kM0 = 0xD2511F53U;
  constexpr std::uint64_t kM1 = 0xCD9E8D57U;
  constexpr std::uint32_t kW0 = 0x9E3779B9U;
  constexpr std::uint32_t kW1 = 0xBB67AE85U;
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = kM0 * c[0];
    const std::uint64_t p1 = kM1 * c[2];
    const auto hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const auto lo0 = static_cast<std::uint32_t>(p0);
    const auto hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const auto lo1 = static_cast<std::uint32_t>(p1);
    c = {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
    k[0] += kW0;
    k[1] += kW1;
  }
  return c;
}

double UniformAt(const SamplingKey& key) {
  const std::array<std::uint32_t, 4> counter = {
      static_cast<std::uint32_t>(key.position), static_cast<std::uint32_t>(key.position >> 32U),
      static_cast<std::uint32_t>(key.stream), static_cast<std::uint32_t>(key.stream >> 32U)};
  const std::array<std::uint32_t, 2> k = {static_cast<std::uint32_t>(key.seed),
                                          static_cast<std::uint32_t>(key.seed >> 32U)};
  const auto r = Philox4x32(counter, k);
  const std::uint64_t bits = (static_cast<std::uint64_t>(r[0] >> 5U) << 26U) | (r[1] >> 6U);
  return static_cast<double>(bits) * 0x1.0p-53;
}

namespace {

constexpr float kInfinity = std::numeric_limits<float>::infinity();

}  // namespace

std::expected<Scan, SamplingError> ScanLogits(std::span<const float> logits) {
  if (logits.empty()) {
    return std::unexpected(SamplingError::kNoLogits);
  }
  // Branch-free, so it vectorizes: a NaN or +infinity anywhere refuses them.
  unsigned bad = 0;
  Scan scan;
  for (const float x : logits) {
    bad |= static_cast<unsigned>(std::isnan(x)) | static_cast<unsigned>(x == kInfinity);
    scan.finite += static_cast<std::size_t>(x > -kInfinity);
    scan.max = x > scan.max ? x : scan.max;
  }
  if (bad != 0) {
    return std::unexpected(SamplingError::kInvalidLogits);
  }
  if (scan.finite == 0) {
    return std::unexpected(SamplingError::kNoLogits);
  }
  return scan;
}

std::expected<void, SamplingError> ValidateLogits(std::span<const float> logits) {
  const auto scan = ScanLogits(logits);
  if (!scan) return std::unexpected(scan.error());
  return {};
}

std::span<const float> VocabularyRow(std::span<const float> logits, std::size_t vocabulary) {
  return vocabulary == 0 || logits.size() <= vocabulary ? logits : logits.first(vocabulary);
}

bool InVocabulary(std::int32_t token, std::size_t vocabulary) {
  return token >= 0 && (vocabulary == 0 || std::cmp_less(token, vocabulary));
}

std::expected<std::int32_t, SamplingError> Greedy(std::span<const float> logits) {
  const auto scan = ScanLogits(logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  // The validating scan already found the maximum; its first occurrence
  // is the lowest ID among ties.
  return static_cast<std::int32_t>(std::ranges::find(logits, scan->max) - logits.begin());
}

std::expected<TokenScores, SamplingError> ScoreToken(std::span<const float> logits,
                                                     std::int32_t token, std::uint32_t top_count) {
  // Up to the whole row (D-102 raised the API's 5 to the vocabulary); more
  // than the row asks for all of it.
  if (token < 0 || std::cmp_greater_equal(token, logits.size())) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  const auto scan = ScanLogits(logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  if (!std::isfinite(logits[static_cast<std::size_t>(token)])) {
    return std::unexpected(SamplingError::kInvalidLogits);
  }
  const auto at = [&](std::int32_t id) { return logits[static_cast<std::size_t>(id)]; };
  // More likely first, then the lower ID.
  const auto before = [&](std::int32_t a, std::int32_t b) {
    return at(a) > at(b) || (at(a) == at(b) && a < b);
  };
  // Few top scores (the common case) are kept by insertion as the scan
  // goes; many by a partial sort of every finite logit's ID: O(V log k)
  // either way, never O(V k).
  constexpr std::size_t kInsertionMost = 16;
  double sum = 0;
  std::uint32_t token_rank = 1;
  std::vector<std::int32_t> best;
  const std::size_t keep = std::min<std::size_t>(std::max(top_count, 1U), logits.size());
  if (keep > kInsertionMost) {
    best.reserve(logits.size());
  }
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const double value = logits[i];
    if (!std::isfinite(value)) {
      continue;  // the scan already refused NaN and +infinity
    }
    sum += std::exp(value - scan->max);
    token_rank += static_cast<std::uint32_t>(value > logits[static_cast<std::size_t>(token)]);
    if (keep > kInsertionMost) {
      best.push_back(static_cast<std::int32_t>(i));
      continue;
    }
    const auto place = std::ranges::find_if(
        best, [&](std::int32_t id) { return value > logits[static_cast<std::size_t>(id)]; });
    if (std::cmp_less(best.size(), keep) || place != best.end()) {
      best.insert(place, static_cast<std::int32_t>(i));
      if (best.size() > keep) {
        best.pop_back();
      }
    }
  }
  if (keep > kInsertionMost) {
    const auto end = best.begin() + static_cast<std::ptrdiff_t>(std::min(keep, best.size()));
    std::partial_sort(best.begin(), end, best.end(), before);
    best.erase(end, best.end());
  }
  const double norm = std::log(sum);
  const auto score = [&](std::int32_t id) {
    return (static_cast<double>(at(id)) - scan->max) - norm;
  };
  TokenScores out{.logprob = score(token), .top = {}};
  out.top.reserve(best.size() + 1);
  // `best` is in order: a rank is one more than the entries strictly above,
  // so equal logits share the first one's.
  std::uint32_t rank = 1;
  for (std::size_t j = 0; j < best.size(); ++j) {
    if (j > 0 && at(best[j]) != at(best[j - 1])) {
      rank = static_cast<std::uint32_t>(j + 1);
    }
    out.top.push_back({.id = best[j], .logprob = score(best[j]), .rank = rank});
  }
  if (std::ranges::find(best, token) == best.end()) {
    out.top.push_back({.id = token, .logprob = out.logprob, .rank = token_rank});
  }
  return out;
}

namespace {

bool ParamsValid(const SamplingParams& p) {
  // NaN fails every comparison, so each range is checked for it too.
  return std::isfinite(p.temperature) && p.temperature >= 0 && !std::isnan(p.top_p) &&
         p.top_p > 0 && p.top_p <= 1 && !std::isnan(p.min_p) && p.min_p >= 0 && p.min_p <= 1;
}

// Candidates ranked for top-k and top-p: more likely first, then the lower
// ID, so ties never depend on sort stability.
bool Before(const SamplingCandidate& a, const SamplingCandidate& b) {
  return a.value > b.value || (a.value == b.value && a.id < b.id);
}

// What a draw takes from: `scratch`'s first `keep` candidates, in draw
// order, each with its unnormalized weight (0: never drawn), `total` their
// sum. Dense: every token, candidate i being token i.
struct Kept {
  std::size_t keep = 0;
  double total = 0;
  bool dense = false;
};

// The bucket of a weight in (0, 1] for top-p's first cut, from its bits
// (monotonic in a positive float's value): eight a binary octave below
// 1.0, which is bucket 0, down to 2^-64; everything smaller in the last.
constexpr std::uint32_t kBuckets = 512;
std::uint32_t Bucket(float w) {
  constexpr std::uint32_t kOne = 0x3f800000U;  // 1.0F
  return std::min((kOne - std::bit_cast<std::uint32_t>(w)) >> 20U, kBuckets - 1);
}

// top-p over candidates ranked by Before: the shortest prefix whose weight
// reaches `target`.
Kept Nucleus(std::vector<SamplingCandidate>& scratch, std::size_t count, double target) {
  std::sort(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(count), Before);
  double cumulative = 0;
  std::size_t n = 0;
  while (n < count) {
    cumulative += scratch[n].value;
    ++n;
    if (cumulative >= target) {
      break;
    }
  }
  return {.keep = n, .total = cumulative, .dense = false};
}

// The top_k highest logits (ties to the lower ID) into `scratch`, as
// candidates valued by logit: one pass that keeps what beats the k-th best
// seen so far, cutting back to k whenever the buffer fills.
void TopK(std::span<const float> logits, std::size_t k, std::vector<SamplingCandidate>& scratch) {
  const std::size_t cap = std::max<std::size_t>(2 * k, 1024);
  scratch.clear();
  scratch.reserve(cap);
  const auto cut = [&] {
    std::nth_element(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(k - 1),
                     scratch.end(), Before);
    scratch.resize(k);
  };
  // A later logit equal to the k-th best ranks after it (a higher ID), so
  // only a greater one can enter.
  float floor = -kInfinity;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (logits[i] > floor) {
      scratch.push_back({static_cast<double>(logits[i]), static_cast<std::int32_t>(i)});
      if (scratch.size() == cap) {
        cut();
        floor =
            static_cast<float>(std::ranges::min_element(scratch, [](const auto& a, const auto& b) {
                                 return a.value < b.value;
                               })->value);
      }
    }
  }
  if (scratch.size() > k) {
    cut();
  }
}

// Temperature, top-k, softmax, min-p and top-p, in that order (p.temperature
// above 0, the logits scanned). Weights are relative to the most likely
// token's, which is exactly 1.
Kept Distribution(std::span<const float> logits, const SamplingParams& p, const Scan& scan,
                  std::vector<SamplingCandidate>& scratch) {
  const double inverse = 1.0 / static_cast<double>(p.temperature);
  const auto weight = [&](float x) {
    // A float exponential: the weights need no more, and it is the pass's cost.
    return std::exp(static_cast<float>((static_cast<double>(x) - scan.max) * inverse));
  };
  const float floor = p.min_p;  // min-p: less likely than min_p times the most likely
  if (p.top_k != 0 && p.top_k < scan.finite) {
    TopK(logits, p.top_k, scratch);
    std::size_t kept = 0;
    double total = 0;
    for (const SamplingCandidate& c : scratch) {
      const float w = weight(static_cast<float>(c.value));
      if (w >= floor) {
        scratch[kept++] = {static_cast<double>(w), c.id};
        total += w;
      }
    }
    if (p.top_p < 1) {
      return Nucleus(scratch, kept, static_cast<double>(p.top_p) * total);
    }
    return {.keep = kept, .total = total, .dense = false};
  }
  const bool nucleus = p.top_p < 1;
  if (nucleus) {
    // Single-pass sparse logit-domain prefilter before calling std::exp across
    // the full vocabulary: only tokens above `x_cut` (within `kPrefilterNats` of
    // scan.max in scaled logit space) evaluate std::exp or write scratch, while
    // skipped finite tokens record only `(tail_count, tail_max_x)`. After the
    // scan, `tail_cap` is a rigorous upper bound on every skipped token's
    // weight (derived from the actual `tail_max_x`, so float rounding of
    // `x_cut` cannot affect exactness). If both `target_lo` and `target_hi`
    // select the exact same nucleus prefix and every kept weight strictly
    // exceeds `tail_cap`, return directly; otherwise fall back to the full scan.
    constexpr double kPrefilterNats = 24.0;
    const float x_cut = static_cast<float>(static_cast<double>(scan.max) -
                                           (kPrefilterNats * static_cast<double>(p.temperature)));
    const std::size_t sparse_cap = std::max<std::size_t>(1024U, logits.size() / 8U);
    const double p_d = static_cast<double>(p.top_p);
    const double floor_d = static_cast<double>(floor);
    scratch.clear();
    std::size_t tail_count = 0;
    float tail_max_x = -kInfinity;
    std::array<double, kBuckets> p_buckets{};
    double prefix_total = 0.0;
    bool overflowed = false;
    // Branch-hint the common tail case so the CPU predicts the skip cleanly
    // while tracking exact `(tail_count, tail_max_x)` in a single pass.
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const float x = logits[i];
      if (__builtin_expect(x > x_cut, 0)) {
        if (scratch.size() >= sparse_cap) {
          overflowed = true;
          break;
        }
        const float w = weight(x);
        if (w >= floor && w > 0.0F) {
          scratch.push_back({static_cast<double>(w), static_cast<std::int32_t>(i)});
          prefix_total += w;
          p_buckets[Bucket(w)] += w;
        }
      } else if (x > -kInfinity) {
        ++tail_count;
        tail_max_x = x > tail_max_x ? x : tail_max_x;
      }
    }
    if (!overflowed && !scratch.empty()) {
      const double tail_cap =
          tail_count == 0U ? 0.0
                           : std::min(1.0, static_cast<double>(weight(tail_max_x)) * (1.0 + 1e-5));
      const double real_tail_max =
          ((tail_cap >= floor_d) ? (static_cast<double>(tail_count) * tail_cap) : 0.0) +
          (static_cast<double>(tail_count) * 0x1.0p-52 * prefix_total) + (1e-12 * prefix_total);
      const double target_lo = p_d * prefix_total;
      const double target_hi = p_d * (prefix_total + real_tail_max);
      if (prefix_total >= target_hi) {
        double cum_lo = 0.0;
        std::uint32_t last_lo = kBuckets - 1U;
        for (std::uint32_t b = 0; b < kBuckets; ++b) {
          cum_lo += p_buckets[b];
          if (cum_lo >= target_lo) {
            last_lo = b;
            break;
          }
        }
        double cum_hi = 0.0;
        std::uint32_t last_hi = kBuckets - 1U;
        for (std::uint32_t b = 0; b < kBuckets; ++b) {
          cum_hi += p_buckets[b];
          if (cum_hi >= target_hi) {
            last_hi = b;
            break;
          }
        }
        if (last_lo == last_hi) {
          std::size_t count = 0;
          for (std::size_t i = 0; i < scratch.size(); ++i) {
            const auto w = static_cast<float>(scratch[i].value);
            if (Bucket(w) <= last_hi) {
              scratch[count++] = scratch[i];
            }
          }
          const auto end = scratch.begin() + static_cast<std::ptrdiff_t>(count);
          const auto boundary =
              std::partition(scratch.begin(), end, [last_hi](const SamplingCandidate& c) {
                return Bucket(static_cast<float>(c.value)) < last_hi;
              });
          double base_kept = 0.0;
          bool strictly_above_tail = true;
          for (auto it = scratch.begin(); it != boundary; ++it) {
            base_kept += it->value;
            if (it->value <= tail_cap) strictly_above_tail = false;
          }
          std::sort(boundary, end, Before);
          auto it_lo = boundary;
          double kept_lo = base_kept;
          while (it_lo != end && kept_lo < target_lo) {
            kept_lo += it_lo->value;
            ++it_lo;
          }
          auto it_hi = it_lo;
          double kept_hi = kept_lo;
          while (it_hi != end && kept_hi < target_hi) {
            kept_hi += it_hi->value;
            ++it_hi;
          }
          if (it_lo == it_hi && kept_hi >= target_hi && strictly_above_tail) {
            for (auto it = boundary; it != it_hi; ++it) {
              if (it->value <= tail_cap) {
                strictly_above_tail = false;
                break;
              }
            }
            if (strictly_above_tail) {
              return {.keep = static_cast<std::size_t>(it_hi - scratch.begin()),
                      .total = kept_hi,
                      .dense = false};
            }
          }
        }
      }
    }
  }
  // Every token, in ID order.
  scratch.resize(logits.size());
  std::array<double, kBuckets> buckets{};
  double total = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    float w = weight(logits[i]);
    w = w >= floor ? w : 0.0F;
    scratch[i] = {static_cast<double>(w), static_cast<std::int32_t>(i)};
    total += w;
    if (nucleus && w > 0) {
      buckets[Bucket(w)] += w;
    }
  }
  if (!nucleus) {
    return {.keep = logits.size(), .total = total, .dense = true};
  }
  // top-p without a full sort. The buckets, most likely first, until their
  // weight reaches the target: those before the last are wholly in the
  // nucleus, in any order; only the last one's candidates are sorted, and
  // taken until the target is reached.
  const double target = static_cast<double>(p.top_p) * total;
  double cumulative = 0;
  std::uint32_t last = kBuckets - 1;
  for (std::uint32_t b = 0; b < kBuckets; ++b) {
    cumulative += buckets[b];
    if (cumulative >= target) {
      last = b;
      break;
    }
  }
  std::size_t count = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const auto w = static_cast<float>(scratch[i].value);
    if (w > 0 && Bucket(w) <= last) {
      scratch[count++] = scratch[i];
    }
  }
  const auto end = scratch.begin() + static_cast<std::ptrdiff_t>(count);
  const auto boundary = std::partition(scratch.begin(), end, [last](const SamplingCandidate& c) {
    return Bucket(static_cast<float>(c.value)) < last;
  });
  double kept = 0;
  for (auto it = scratch.begin(); it != boundary; ++it) {
    kept += it->value;
  }
  std::sort(boundary, end, Before);
  auto it = boundary;
  while (it != end && kept < target) {
    kept += it->value;
    ++it;
  }
  // (Only the summation's rounding can leave the target unreached with
  // the last bucket taken whole: then that is the nucleus.)
  return {.keep = static_cast<std::size_t>(it - scratch.begin()), .total = kept, .dense = false};
}

// The candidate `u` (in [0, 1)) falls on, weights summing to `total`,
// skipping `skip` (-1: none).
std::int32_t Draw(const std::vector<SamplingCandidate>& scratch, Kept kept, double u,
                  std::int32_t skip) {
  const double target = u * kept.total;
  double cumulative = 0;
  std::int32_t last = -1;
  for (std::size_t i = 0; i < kept.keep; ++i) {
    const SamplingCandidate& c = scratch[i];
    if (c.value == 0 || c.id == skip) {
      continue;
    }
    last = c.id;
    cumulative += c.value;
    if (target < cumulative) {
      return c.id;
    }
  }
  return last;
}

}  // namespace

void ModifyLogits(std::span<float> logits, const SamplingModifiers& m,
                  std::span<const std::int32_t> generated,
                  std::vector<SamplingCandidate>& scratch) {
  if (!generated.empty() && (m.presence_penalty != 0 || m.frequency_penalty != 0 ||
                             m.repetition_penalty != 1 || m.dry_multiplier > 0)) {
    // Reuse paid candidate storage for occurrence counts and longest repeated suffixes.
    scratch.assign(logits.size(), {0, 0});
    for (auto id : generated) {
      if (id >= 0 && std::cmp_less(id, logits.size()))
        ++scratch[static_cast<std::size_t>(id)].value;
    }
    if (m.dry_multiplier > 0) {
      auto window = generated;
      if (m.dry_penalty_last_n && window.size() > m.dry_penalty_last_n)
        window = window.last(m.dry_penalty_last_n);
      // Z lengths on the reversed window give all overlap lengths in one
      // pass. Use the second half of the sampler's 2*vocabulary scratch as
      // a bounded cache. Beyond it, recompute uncached matches exactly.
      const auto size = window.size();
      const auto cache = std::min(size, logits.size());
      scratch.resize(logits.size() + cache);
      auto z = std::span(scratch).last(cache);
      std::size_t left = 0, right = 0;
      for (std::size_t offset = 1; offset < size; ++offset) {
        const auto i = size - offset;
        if (i < m.dry_allowed_length) break;
        std::size_t length = 0;
        if (offset < right && offset - left < cache)
          length = std::min(right - offset, static_cast<std::size_t>(z[offset - left].value));
        while (length < i && window[i - 1 - length] == window[size - 1 - length]) ++length;
        if (offset < cache) z[offset].value = static_cast<double>(length);
        if (offset + length > right) {
          left = offset;
          right = offset + length;
        }
        const auto id = window[i];
        if (length < m.dry_allowed_length || id < 0 || std::cmp_greater_equal(id, logits.size()))
          continue;
        auto& longest = scratch[static_cast<std::size_t>(id)].id;
        if (std::cmp_greater(length, longest)) longest = static_cast<std::int32_t>(length);
      }
    }
    constexpr double limit = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < logits.size(); ++i) {
      if (!std::isfinite(logits[i]) || scratch[i].value == 0) continue;
      double value = logits[i];
      value = value < 0 ? value * m.repetition_penalty : value / m.repetition_penalty;
      value = std::clamp(value, -limit, limit) - m.presence_penalty -
              m.frequency_penalty * scratch[i].value;
      if (m.dry_multiplier > 0 && scratch[i].id > 0)
        value -= m.dry_multiplier *
                 std::pow(m.dry_base, static_cast<double>(scratch[i].id) - m.dry_allowed_length);
      logits[i] = static_cast<float>(std::clamp(value, -limit, limit));
    }
  }
  for (auto [id, bias] : m.bias)
    if (id >= 0 && std::cmp_less(id, logits.size())) logits[static_cast<std::size_t>(id)] += bias;
}

void Ranked(std::span<const float> logits, std::size_t count, std::vector<SamplingCandidate>& out) {
  out.clear();
  if (count == 0) return;
  TopK(logits, count, out);
  std::ranges::sort(out, Before);
}

std::expected<std::int32_t, SamplingError> Sample(std::span<const float> logits,
                                                  const SamplingParams& p, const SamplingKey& key,
                                                  std::vector<SamplingCandidate>& scratch,
                                                  double typical_p) {
  if (!ParamsValid(p) || !(typical_p > 0 && typical_p <= 1)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (p.temperature == 0 || p.top_k == 1) {
    return Greedy(logits);
  }
  auto scan = ScanLogits(logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  Kept kept = Distribution(logits, p, *scan, scratch);
  if (typical_p < 1) {
    // The normalizer cancels in the distance to expected surprisal.
    // Keep weights intact. The second paid row holds key/index pairs,
    // then the selected candidates in reverse draw order.
    scratch.resize(2 * kept.keep);
    auto candidates = std::span(scratch).first(kept.keep);
    auto keys = std::span(scratch).last(kept.keep);
    double mean = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      const double w = candidates[i].value;
      keys[i] = {w > 0 ? std::log(w) : -std::numeric_limits<double>::infinity(),
                 static_cast<std::int32_t>(i)};
      if (w > 0) mean += w * keys[i].value;
    }
    mean /= kept.total;
    for (auto& item : keys) item.value = std::abs(item.value - mean);
    auto candidate = [&](SamplingCandidate item) {
      return candidates[static_cast<std::size_t>(item.id)];
    };
    auto later = [&](SamplingCandidate a, SamplingCandidate b) {
      return a.value == b.value ? candidate(a).id > candidate(b).id : a.value > b.value;
    };
    std::ranges::make_heap(keys, later);
    const double target = typical_p * kept.total;
    kept = {};
    auto end = keys.end();
    while (end != keys.begin()) {
      std::pop_heap(keys.begin(), end, later);
      --end;
      *end = candidate(*end);
      kept.total += end->value;
      ++kept.keep;
      if (kept.total >= target) break;
    }
    std::reverse_copy(end, keys.end(), candidates.begin());
  }
  return Draw(scratch, kept, UniformAt(key), -1);
}

std::array<std::int32_t, kSampleRowWords> PackSampleRow(const SamplingParams& params,
                                                        const SamplingKey& key, std::int32_t forced,
                                                        std::uint32_t top) {
  const auto word = [](std::uint64_t v, bool high) {
    return std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(high ? v >> 32U : v));
  };
  return {std::bit_cast<std::int32_t>(params.temperature),
          std::bit_cast<std::int32_t>(params.top_k),
          std::bit_cast<std::int32_t>(params.top_p),
          std::bit_cast<std::int32_t>(params.min_p),
          word(key.seed, false),
          word(key.seed, true),
          word(key.stream, false),
          word(key.stream, true),
          word(key.position, false),
          word(key.position, true),
          forced < 0 ? -1 : forced,
          std::bit_cast<std::int32_t>(top)};
}

SampleRecord UnpackSampleRecord(std::span<const std::int32_t, kSampleRecordWords> words) {
  const auto u = [&](std::size_t i) { return std::bit_cast<std::uint32_t>(words[i]); };
  SampleRecord record{
      .token = words[0],
      .status = words[1],
      .logprob = std::bit_cast<float>(words[2]),
      .logsumexp = std::bit_cast<float>(words[3]),
      .logit = std::bit_cast<float>(words[4]),
      .rank = u(5),
      .count = std::min(u(6), kSampleTopMost),
      .lse = std::bit_cast<double>(std::uint64_t{u(8)} | (std::uint64_t{u(9)} << 32U)),
      .top = {}};
  for (std::size_t j = 0; j < kSampleTopMost; ++j)
    record.top[j] = {.id = words[10 + (2 * j)], .logit = std::bit_cast<float>(words[11 + (2 * j)])};
  return record;
}

std::array<std::int32_t, kSampleRecordWords> PackSampleRecord(const SampleRecord& record) {
  std::array<std::int32_t, kSampleRecordWords> words{};
  const auto lse = std::bit_cast<std::uint64_t>(record.lse);
  words[0] = record.token;
  words[1] = record.status;
  words[2] = std::bit_cast<std::int32_t>(record.logprob);
  words[3] = std::bit_cast<std::int32_t>(record.logsumexp);
  words[4] = std::bit_cast<std::int32_t>(record.logit);
  words[5] = std::bit_cast<std::int32_t>(record.rank);
  words[6] = std::bit_cast<std::int32_t>(record.count);
  words[8] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(lse));
  words[9] = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(lse >> 32U));
  for (std::size_t j = 0; j < kSampleTopMost; ++j) {
    words[10 + (2 * j)] = record.top[j].id;
    words[11 + (2 * j)] = std::bit_cast<std::int32_t>(record.top[j].logit);
  }
  return words;
}

SampleRecord SampleRow(std::span<const float> logits, const SamplingParams& params,
                       const SamplingKey& key, std::vector<SamplingCandidate>& scratch,
                       std::int32_t forced, std::uint32_t top) {
  const auto refused = [](SamplingError e) {
    return SampleRecord{.token = 0, .status = 1 + static_cast<std::int32_t>(e)};
  };
  // The device's order: parameters, then the row, then the forced token.
  if (!ParamsValid(params) || top > kSampleTopMost ||
      (forced >= 0 && std::cmp_greater_equal(forced, logits.size())))
    return refused(SamplingError::kInvalidParams);
  const auto scan = ScanLogits(logits);
  if (!scan) return refused(scan.error());
  std::int32_t token = forced;
  if (forced < 0) {
    auto drawn = Sample(logits, params, key, scratch);
    if (!drawn) return refused(drawn.error());
    token = *drawn;
  } else if (!std::isfinite(logits[static_cast<std::size_t>(forced)])) {
    return refused(SamplingError::kInvalidLogits);
  }
  double sum = 0;
  for (const float x : logits) {
    if (x > -kInfinity) sum += std::exp(static_cast<double>(x) - scan->max);
  }
  const double lse = static_cast<double>(scan->max) + std::log(sum);
  const float logit = logits[static_cast<std::size_t>(token)];
  SampleRecord record{.token = token,
                      .status = 0,
                      .logprob = static_cast<float>(static_cast<double>(logit) - lse),
                      .logsumexp = static_cast<float>(lse),
                      .logit = logit,
                      .rank = 0,
                      .count = 0,
                      .lse = lse,
                      .top = {}};
  if (top != 0) {
    record.rank = 1;
    for (const float x : logits) record.rank += static_cast<std::uint32_t>(x > logit);
    Ranked(logits, top, scratch);
    record.count = static_cast<std::uint32_t>(scratch.size());
    for (std::size_t j = 0; j < scratch.size(); ++j)
      record.top[j] = {.id = scratch[j].id, .logit = static_cast<float>(scratch[j].value)};
  }
  return record;
}

TokenScores ScoresOf(const SampleRecord& record) {
  const auto score = [&](float logit) { return static_cast<double>(logit) - record.lse; };
  TokenScores out{.logprob = score(record.logit), .top = {}};
  const std::uint32_t count = std::min(record.count, kSampleTopMost);
  out.top.reserve(count + 1);
  bool token_seen = false;
  std::uint32_t rank = 1;
  for (std::uint32_t j = 0; j < count; ++j) {
    const auto& pair = record.top[j];
    if (j > 0 && pair.logit != record.top[j - 1].logit) rank = j + 1;
    out.top.push_back({.id = pair.id, .logprob = score(pair.logit), .rank = rank});
    token_seen = token_seen || pair.id == record.token;
  }
  if (record.rank != 0 && !token_seen)
    out.top.push_back({.id = record.token, .logprob = out.logprob, .rank = record.rank});
  return out;
}

std::expected<std::int32_t, SamplingError> SampleDraft(std::span<const float> draft_logits,
                                                       const SamplingParams& params,
                                                       const SamplingKey& key,
                                                       std::vector<SamplingCandidate>& scratch) {
  return Sample(draft_logits, params,
                {.seed = key.seed, .stream = key.stream ^ kDraftStream, .position = key.position},
                scratch);
}

std::expected<std::int32_t, SamplingError> SampleDraft(std::span<const float> draft_logits,
                                                       const SamplingParams& params,
                                                       const SamplingKey& key,
                                                       std::vector<SamplingCandidate>& scratch,
                                                       std::vector<SamplingCandidate>& kept_q_out) {
  kept_q_out.clear();
  if (!ParamsValid(params)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (params.temperature == 0 || params.top_k == 1) {
    return Greedy(draft_logits);
  }
  const auto scan = ScanLogits(draft_logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  const Kept kept = Distribution(draft_logits, params, *scan, scratch);
  const SamplingKey draft_key{
      .seed = key.seed, .stream = key.stream ^ kDraftStream, .position = key.position};
  const std::int32_t token = Draw(scratch, kept, UniformAt(draft_key), -1);
  if (kept.total > 0.0) {
    kept_q_out.reserve(kept.keep);
    const double inv_total = 1.0 / kept.total;
    for (std::size_t i = 0; i < kept.keep; ++i) {
      const SamplingCandidate& c = scratch[i];
      if (c.value > 0.0) {
        kept_q_out.push_back({c.value * inv_total, c.id});
      }
    }
    if (!kept.dense) {
      std::sort(kept_q_out.begin(), kept_q_out.end(),
                [](const SamplingCandidate& a, const SamplingCandidate& b) { return a.id < b.id; });
    }
  }
  return token;
}

std::expected<DraftVerdict, SamplingError> VerifyDraft(std::span<const float> logits,
                                                       std::int32_t draft, const SamplingParams& p,
                                                       const SamplingKey& key,
                                                       std::vector<SamplingCandidate>& scratch) {
  if (!ParamsValid(p)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (p.temperature == 0 || p.top_k == 1) {
    auto greedy = Greedy(logits);
    if (!greedy) {
      return std::unexpected(greedy.error());
    }
    return DraftVerdict{.accepted = *greedy == draft, .token = *greedy};
  }
  auto scan = ScanLogits(logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  const Kept kept = Distribution(logits, p, *scan, scratch);
  double weight = 0;
  if (kept.dense) {
    if (draft >= 0 && std::cmp_less(draft, kept.keep)) {
      weight = scratch[static_cast<std::size_t>(draft)].value;
    }
  } else {
    for (std::size_t i = 0; i < kept.keep; ++i) {
      if (scratch[i].id == draft) {
        weight = scratch[i].value;
      }
    }
  }
  // Accepted with the draft's probability.
  const SamplingKey accept{
      .seed = key.seed, .stream = key.stream ^ kAcceptStream, .position = key.position};
  if (weight > 0 && UniformAt(accept) * kept.total < weight) {
    return DraftVerdict{.accepted = true, .token = draft};
  }
  // Rejected: the distribution without the draft, renormalized. (A draft
  // holding all the weight is never rejected: its probability is 1.)
  const Kept rest{.keep = kept.keep, .total = kept.total - weight, .dense = kept.dense};
  return DraftVerdict{.accepted = false, .token = Draw(scratch, rest, UniformAt(key), draft)};
}

std::expected<DraftVerdict, SamplingError> VerifySampledDraft(
    std::span<const float> target_logits, std::span<const float> draft_logits, std::int32_t draft,
    const SamplingParams& params, const SamplingKey& key, std::vector<SamplingCandidate>& scratch) {
  std::vector<SamplingCandidate> draft_scratch;
  return VerifySampledDraft(target_logits, draft_logits, draft, params, key, scratch,
                            draft_scratch);
}

namespace {

std::expected<DraftVerdict, SamplingError> VerifySampledWithKeptQ(
    std::span<const float> target_logits, const Scan& scan_p, const Kept& kept_p,
    std::span<const SamplingCandidate> kept_q, bool kept_q_dense, double kept_q_total,
    std::int32_t draft, const SamplingParams& params, const SamplingKey& key,
    std::vector<SamplingCandidate>& scratch) {
  double p_draft = 0.0;
  if (kept_p.dense) {
    if (draft >= 0 && std::cmp_less(draft, kept_p.keep)) {
      p_draft = scratch[static_cast<std::size_t>(draft)].value / kept_p.total;
    }
  } else {
    for (std::size_t i = 0; i < kept_p.keep; ++i) {
      if (scratch[i].id == draft) {
        p_draft = scratch[i].value / kept_p.total;
        break;
      }
    }
  }

  double q_draft = 0.0;
  if (kept_q_dense) {
    if (draft >= 0 && std::cmp_less(draft, kept_q.size())) {
      q_draft = kept_q[static_cast<std::size_t>(draft)].value / kept_q_total;
    }
  } else {
    const auto it = std::lower_bound(
        kept_q.begin(), kept_q.end(), draft,
        [](const SamplingCandidate& c, std::int32_t target_id) { return c.id < target_id; });
    if (it != kept_q.end() && it->id == draft) {
      q_draft = kept_q_total == 1.0 ? it->value : (it->value / kept_q_total);
    }
  }

  const SamplingKey accept_key{
      .seed = key.seed, .stream = key.stream ^ kAcceptStream, .position = key.position};
  const double u_accept = UniformAt(accept_key);
  if (p_draft > 0.0) {
    if (q_draft <= 0.0 || p_draft >= q_draft || (u_accept * q_draft < p_draft)) {
      return DraftVerdict{.accepted = true, .token = draft};
    }
  }

  // Rejected: resample from normalized residual distribution max(0, p(x) - q(x)).
  double residual_total = 0.0;
  for (std::size_t i = 0; i < kept_p.keep; ++i) {
    const std::int32_t id = scratch[i].id;
    const double p_x = scratch[i].value / kept_p.total;
    double q_x = 0.0;
    if (kept_q_dense) {
      if (id >= 0 && std::cmp_less(id, kept_q.size())) {
        q_x = kept_q[static_cast<std::size_t>(id)].value / kept_q_total;
      }
    } else {
      const auto it = std::lower_bound(
          kept_q.begin(), kept_q.end(), id,
          [](const SamplingCandidate& c, std::int32_t target_id) { return c.id < target_id; });
      if (it != kept_q.end() && it->id == id) {
        q_x = kept_q_total == 1.0 ? it->value : (it->value / kept_q_total);
      }
    }
    const double r = std::max(0.0, p_x - q_x);
    scratch[i].value = r;
    residual_total += r;
  }

  if (residual_total <= 0.0) {
    const Kept fallback_p = Distribution(target_logits, params, scan_p, scratch);
    const std::int32_t replacement = Draw(scratch, fallback_p, UniformAt(key), -1);
    return DraftVerdict{.accepted = false, .token = replacement};
  }

  const Kept rest{.keep = kept_p.keep, .total = residual_total, .dense = false};
  const std::int32_t replacement = Draw(scratch, rest, UniformAt(key), -1);
  return DraftVerdict{.accepted = false, .token = replacement};
}

}  // namespace

std::expected<DraftVerdict, SamplingError> VerifySampledDraft(
    std::span<const float> target_logits, std::span<const SamplingCandidate> kept_q,
    std::int32_t draft, const SamplingParams& params, const SamplingKey& key,
    std::vector<SamplingCandidate>& scratch) {
  if (!ParamsValid(params)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (params.temperature == 0 || params.top_k == 1) {
    return VerifyDraft(target_logits, draft, params, key, scratch);
  }
  if (kept_q.empty()) {
    return std::unexpected(SamplingError::kNoLogits);
  }
  const auto scan_p = ScanLogits(target_logits);
  if (!scan_p) {
    return std::unexpected(scan_p.error());
  }
  const Kept kept_p = Distribution(target_logits, params, *scan_p, scratch);
  if (kept_p.total <= 0.0) {
    return std::unexpected(SamplingError::kNoLogits);
  }
  return VerifySampledWithKeptQ(target_logits, *scan_p, kept_p, kept_q, /*kept_q_dense=*/false,
                                /*kept_q_total=*/1.0, draft, params, key, scratch);
}

std::expected<DraftVerdict, SamplingError> VerifySampledDraft(
    std::span<const float> target_logits, std::span<const float> draft_logits, std::int32_t draft,
    const SamplingParams& params, const SamplingKey& key, std::vector<SamplingCandidate>& scratch,
    std::vector<SamplingCandidate>& q_scratch) {
  if (!ParamsValid(params)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (target_logits.size() != draft_logits.size()) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (params.temperature == 0 || params.top_k == 1) {
    const auto scan_draft = ScanLogits(draft_logits);
    if (!scan_draft) {
      return std::unexpected(scan_draft.error());
    }
    return VerifyDraft(target_logits, draft, params, key, scratch);
  }
  const auto scan_p = ScanLogits(target_logits);
  if (!scan_p) {
    return std::unexpected(scan_p.error());
  }
  const auto scan_q = ScanLogits(draft_logits);
  if (!scan_q) {
    return std::unexpected(scan_q.error());
  }

  const Kept kept_p = Distribution(target_logits, params, *scan_p, scratch);
  if (kept_p.total <= 0.0) {
    return std::unexpected(SamplingError::kNoLogits);
  }

  const Kept kept_q = Distribution(draft_logits, params, *scan_q, q_scratch);
  if (kept_q.total <= 0.0) {
    return std::unexpected(SamplingError::kNoLogits);
  }

  if (!kept_q.dense) {
    std::sort(q_scratch.begin(), q_scratch.begin() + static_cast<std::ptrdiff_t>(kept_q.keep),
              [](const SamplingCandidate& a, const SamplingCandidate& b) { return a.id < b.id; });
  }
  return VerifySampledWithKeptQ(target_logits, *scan_p, kept_p,
                                std::span<const SamplingCandidate>(q_scratch.data(), kept_q.keep),
                                kept_q.dense, kept_q.total, draft, params, key, scratch);
}

std::expected<double, SamplingError> RandomizedPit(std::span<const float> logits,
                                                   std::int32_t token, const SamplingParams& params,
                                                   const SamplingKey& key,
                                                   std::vector<SamplingCandidate>& scratch) {
  if (!ParamsValid(params)) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (token < 0 || !std::cmp_less(token, logits.size())) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  const auto scan = ScanLogits(logits);
  if (!scan) {
    return std::unexpected(scan.error());
  }
  const double u = UniformAt(
      {.seed = key.seed, .stream = key.stream ^ kPitJitterStream, .position = key.position});
  if (params.temperature == 0 || params.top_k == 1) {
    const auto g = Greedy(logits);
    if (!g || *g != token) {
      return std::unexpected(SamplingError::kInvalidParams);
    }
    return u;
  }
  const Kept kept = Distribution(logits, params, *scan, scratch);
  if (kept.total <= 0.0) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  if (!kept.dense && kept.keep > 1) {
    std::ranges::sort(std::span(scratch).first(kept.keep), Before);
  }
  double before = 0.0;
  double token_weight = 0.0;
  bool found = false;
  for (std::size_t i = 0; i < kept.keep; ++i) {
    const SamplingCandidate& c = scratch[i];
    if (c.id == token) {
      if (c.value > 0.0) {
        token_weight = c.value;
        found = true;
      }
      break;
    }
    if (c.value > 0.0) {
      before += c.value;
    }
  }
  if (!found || token_weight <= 0.0) {
    return std::unexpected(SamplingError::kInvalidParams);
  }
  return std::clamp((before + (u * token_weight)) / kept.total, 0.0, std::nextafter(1.0, 0.0));
}

double KolmogorovSmirnovUniform(std::span<const double> pit_values) {
  if (pit_values.empty()) {
    return 1.0;
  }
  std::vector<double> sorted(pit_values.begin(), pit_values.end());
  std::ranges::sort(sorted);
  const auto n = static_cast<double>(sorted.size());
  double d_max = 0.0;
  for (std::size_t i = 0; i < sorted.size(); ++i) {
    const double f_upper = static_cast<double>(i + 1) / n;
    const double f_lower = static_cast<double>(i) / n;
    const double y = sorted[i];
    d_max = std::max({d_max, f_upper - y, y - f_lower});
  }
  return d_max;
}

double KolmogorovSmirnovBound(std::size_t n, double alpha) {
  if (n == 0 || alpha <= 0.0 || alpha >= 1.0) {
    return 0.0;
  }
  return std::sqrt(-0.5 * std::log(alpha * 0.5) / static_cast<double>(n));
}

PitKsReport EvaluatePitUniformity(std::span<const double> pit_values, std::size_t out_of_support,
                                  double alpha) {
  PitKsReport report;
  report.samples = pit_values.size();
  report.out_of_support = out_of_support;
  if (pit_values.empty() || out_of_support > 0) {
    report.ks_statistic = 1.0;
    report.bound = KolmogorovSmirnovBound(pit_values.size(), alpha);
    report.passed = false;
    return report;
  }
  report.ks_statistic = KolmogorovSmirnovUniform(pit_values);
  report.bound = KolmogorovSmirnovBound(pit_values.size(), alpha);
  report.passed = (report.ks_statistic < report.bound);
  return report;
}

}  // namespace llmp::execution
