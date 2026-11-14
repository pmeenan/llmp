// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Choosing the next token from a step's logits, on the host: greedy, and
// seeded sampling that is reproducible from its key alone.
//
// Greedy takes the highest logit, the lowest ID among equals (as
// torch.argmax and llama.cpp's greedy sampler do). Sampling applies, in
// order: temperature (0 means greedy), top-k, softmax, min-p, top-p.
// Top-k 1 also takes the greedy path after validating the parameters,
// without candidates or random draws. Otherwise sampling draws from what
// remains with one uniform number, by inverse CDF over the kept tokens in
// a fixed order. Nothing sorts the vocabulary (a draw is a
// few linear passes; docs/tokenizer.md#sampling has its cost): top-k keeps
// the k highest logits in one pass, ranked by logit then by ID, so ties
// never depend on sort stability; min-p is a threshold; top-p buckets the
// weights by their bits and sorts only the bucket its boundary falls in,
// ranked by weight then by ID. The weights are float exponentials relative
// to the most likely token's. The distribution is the exact one (float
// rounding aside: no candidate pool, no approximate cutoff); without
// truncation the draw walks the tokens in ID order. Which token a key
// draws is a property of this implementation, not a contract across
// builds (it changed in M3, when the full sort went).
//
// The uniform number is Philox4x32-10 (Salmon et al., SC'11) keyed by the
// seed, over a counter made of the stream and the position: the same (seed,
// stream, position) always draws the same token, whatever came before, so a
// speculative verifier can redraw any position and a restored request
// continues exactly (D-068).

#ifndef LLMP_EXECUTION_SAMPLING_H_
#define LLMP_EXECUTION_SAMPLING_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace llmp::execution {

struct SamplingParams {
  float temperature = 1.0F;  // 0: greedy
  std::uint32_t top_k = 0;   // 0: off
  float top_p = 1.0F;        // (0, 1]; 1: off
  float min_p = 0.0F;        // [0, 1]; 0: off
};

struct SamplingKey {
  std::uint64_t seed = 0;
  std::uint64_t stream = 0;    // e.g. the request's sequence
  std::uint64_t position = 0;  // the generated token's position
};

enum class SamplingError : std::uint8_t {
  kNoLogits,       // empty, or no finite logit
  kInvalidLogits,  // a NaN or +infinity logit
  kInvalidParams,  // a parameter outside its range
};

std::string_view SamplingErrorName(SamplingError e);

// Validate the original native row before a caller transforms it. Negative
// infinity is legal padding; empty/all-padding rows, NaN and +infinity fail.
std::expected<void, SamplingError> ValidateLogits(std::span<const float> logits);

// A head row as every choice and score reads it: its first `vocabulary`
// logits (the tokenizer's tokens) where the head is wider, the whole row
// otherwise or with `vocabulary` 0. The rows past the vocabulary are
// padding that names no token (RE-050: Qwen3.8's head has 243 more rows
// than its tokenizer.json): never chosen and carrying no probability,
// exactly as if they were negative infinity, without writing the row.
std::span<const float> VocabularyRow(std::span<const float> logits, std::size_t vocabulary);
// Whether a head row's index names a token of the vocabulary (0: any).
bool InVocabulary(std::int32_t token, std::size_t vocabulary);

// One pass over the logits: whether they may be sampled, their largest
// and how many are finite.
struct Scan {
  float max = -std::numeric_limits<float>::infinity();
  std::size_t finite = 0;
};
std::expected<Scan, SamplingError> ScanLogits(std::span<const float> logits);

// The greedy choice.
std::expected<std::int32_t, SamplingError> Greedy(std::span<const float> logits);

// Natural target log probabilities, before temperature or truncation. At
// least the top-1 and supplied token are returned, even when top_count is
// zero; top_count may be up to the whole row (O(V log k); more asks for
// all of it). Negative-infinity
// padding is excluded; a supplied token with zero probability cannot be
// represented as a finite JSON score and is refused.
struct TokenScores {
  struct Ranked {
    std::int32_t id = 0;
    double logprob = 0;
    std::uint32_t rank = 0;
  };
  double logprob = 0;
  std::vector<Ranked> top;
};
std::expected<TokenScores, SamplingError> ScoreToken(std::span<const float> logits,
                                                     std::int32_t token, std::uint32_t top_count);

// A seeded draw. `scratch` is reused between calls to avoid allocating (it
// grows to one candidate a logit).
struct SamplingCandidate {
  double value;
  std::int32_t id;
};
std::expected<std::int32_t, SamplingError> Sample(std::span<const float> logits,
                                                  const SamplingParams& params,
                                                  const SamplingKey& key,
                                                  std::vector<SamplingCandidate>& scratch);

// The `count` highest finite logits, ranked as top-k ranks them (more
// likely first, ties to the lower ID), into `out`, each valued by its logit
// (fewer when fewer are finite). One pass, as top-k's.
void Ranked(std::span<const float> logits, std::size_t count, std::vector<SamplingCandidate>& out);

// Speculative sampling's verdict on a token a greedy drafter proposed for
// the position `key` names, whose draft distribution is therefore a point
// mass (Leviathan et al., ICML 2023, and Chen et al. 2023, with q =
// δ(draft)): accepted with the probability `params` give it; otherwise a
// token drawn from that distribution without it, renormalized. Either way
// the token is distributed as Sample's. The acceptance draws UniformAt with
// the key's stream xor kAcceptStream, the replacement the key itself.
// Temperature 0 or top-k 1 accepts exactly the greedy token, and otherwise
// gives it.
struct DraftVerdict {
  bool accepted = false;
  std::int32_t token = 0;  // the draft if accepted, else its replacement
};
inline constexpr std::uint64_t kAcceptStream = std::uint64_t{1} << 63U;
inline constexpr std::uint64_t kDraftStream = std::uint64_t{1} << 61U;

// Draws a draft token from the drafter's logits under `params` using `key`
// with its stream xor kDraftStream so drafter draws are independent of
// target acceptance and residual draws.
std::expected<std::int32_t, SamplingError> SampleDraft(std::span<const float> draft_logits,
                                                       const SamplingParams& params,
                                                       const SamplingKey& key,
                                                       std::vector<SamplingCandidate>& scratch);

std::expected<DraftVerdict, SamplingError> VerifyDraft(std::span<const float> logits,
                                                       std::int32_t draft,
                                                       const SamplingParams& params,
                                                       const SamplingKey& key,
                                                       std::vector<SamplingCandidate>& scratch);

// Speculative sampling's verdict on a token drawn from `draft_logits` under
// `params` (Leviathan et al., ICML 2023; Chen et al., 2023): accepted with
// probability min(1, p(draft) / q(draft)) using UniformAt(key with stream ^ kAcceptStream);
// otherwise replaced by a draw from the normalized residual distribution
// max(0, p(x) - q(x)) over the union of kept supports of p and q using UniformAt(key).
// Temperature 0 or top-k 1 delegates to VerifyDraft(target_logits, draft, params, key, scratch).
std::expected<DraftVerdict, SamplingError> VerifySampledDraft(
    std::span<const float> target_logits, std::span<const float> draft_logits, std::int32_t draft,
    const SamplingParams& params, const SamplingKey& key, std::vector<SamplingCandidate>& scratch);
std::expected<DraftVerdict, SamplingError> VerifySampledDraft(
    std::span<const float> target_logits, std::span<const float> draft_logits, std::int32_t draft,
    const SamplingParams& params, const SamplingKey& key, std::vector<SamplingCandidate>& scratch,
    std::vector<SamplingCandidate>& draft_scratch);

// One row's choice as the device sampler (IR kSample, SampleKind::kRows;
// GGML's llmp.sample) takes and gives it: a fixed record a row, so a step
// copies back a few words instead of the row (T6a).
//
// A row's parameters, I32 [kSampleRowWords]: temperature, top-k, top-p and
// min-p (floats by their bits), then the key's seed, stream and position,
// each low word first. PackSampleRow writes them.
inline constexpr std::size_t kSampleRowWords = 10;
std::array<std::int32_t, kSampleRowWords> PackSampleRow(const SamplingParams& params,
                                                        const SamplingKey& key);
// A row's record, I32 [kSampleRecordWords]: the token (0 when refused), the
// status (0, or 1 + the SamplingError), the token's natural log
// probability and the row's natural logsumexp (floats by their bits; both
// before temperature or truncation, as ScoreToken's; 0 when refused).
inline constexpr std::size_t kSampleRecordWords = 4;
struct SampleRecord {
  std::int32_t token = 0;
  std::int32_t status = 0;
  float logprob = 0;
  float logsumexp = 0;
};
SampleRecord UnpackSampleRecord(std::span<const std::int32_t, kSampleRecordWords> words);
std::array<std::int32_t, kSampleRecordWords> PackSampleRecord(const SampleRecord& record);
// The record the host gives a row: Sample's token (Greedy's at temperature 0
// or top-k 1) with the natural logprob in double precision. The device's
// token follows the same distribution, not the same token for a key: it
// draws over the kept tokens in ID order with weights in 2^-S fixed point
// (S = 63 - bit_width(row)), dropping weights below 2^-S of the most likely
// token's (under row * 2^-S of the mass: 3e-8 at 262,144 logits).
SampleRecord SampleRow(std::span<const float> logits, const SamplingParams& params,
                       const SamplingKey& key, std::vector<SamplingCandidate>& scratch);

// Philox4x32-10's block for a 128-bit counter and 64-bit key.
std::array<std::uint32_t, 4> Philox4x32(std::array<std::uint32_t, 4> counter,
                                        std::array<std::uint32_t, 2> key);

// The uniform number in [0, 1) a key draws, with 53 random bits.
double UniformAt(const SamplingKey& key);

inline constexpr std::uint64_t kPitJitterStream = std::uint64_t{1} << 62U;

struct PitKsReport {
  double ks_statistic = 1.0;
  double bound = 0.0;
  std::size_t samples = 0;
  std::size_t out_of_support = 0;
  bool passed = false;
};

// Randomized Probability Integral Transform (PIT) for a token drawn from
// `logits` under `params`: (sum of preceding kept weights + U * token weight)
// / total kept weight, in [0, 1). U is drawn from `key` with its stream
// xor kPitJitterStream so it is independent of Sample's and VerifyDraft's
// streams. Returns kInvalidParams when `token` is outside the kept support.
std::expected<double, SamplingError> RandomizedPit(std::span<const float> logits,
                                                   std::int32_t token, const SamplingParams& params,
                                                   const SamplingKey& key,
                                                   std::vector<SamplingCandidate>& scratch);

double KolmogorovSmirnovUniform(std::span<const double> pit_values);
double KolmogorovSmirnovBound(std::size_t n, double alpha = 1e-4);
PitKsReport EvaluatePitUniformity(std::span<const double> pit_values,
                                  std::size_t out_of_support = 0, double alpha = 1e-4);

}  // namespace llmp::execution

#endif  // LLMP_EXECUTION_SAMPLING_H_
