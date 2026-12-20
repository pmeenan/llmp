// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/runtime_tuning_store.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <string_view>

#include "base/json.h"
#include "base/sha256.h"
#include "platform/files.h"
#include "platform/kept_files.h"
#include "providers/device_probe.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;
namespace json = llmp::base::json;

constexpr std::string_view kTuningDir = "tuning";
constexpr std::string_view kTuningFormat = "llmp-runtime-tuning-v1";
constexpr std::size_t kMaxTuningBytes = std::size_t{16} << 10U;
constexpr double kMinRecomputeMs = 1e-4;
constexpr double kMaxRecomputeMs = 60000.0;
constexpr double kMinTransferBps = 1.0e6;   // 1 MB/s
constexpr double kMaxTransferBps = 1.0e12;  // 1 TB/s
constexpr double kMinWaveMs = 1e-3;
constexpr double kMaxWaveMs = 60000.0;
constexpr double kMinWaveCost = 0.1;
constexpr double kMaxWaveCost = 16.0;
constexpr double kMinDepthCostRatio = 0.05;
constexpr double kMaxDepthCostRatio = 4.0;
constexpr std::uint32_t kMinPrefillChunk = 256;
constexpr std::uint32_t kMaxPrefillChunk = 65536;

std::string TuningFilename(const RuntimeTuningKey& key) {
  const std::string material = std::format("{}\n{}", key.model_id, key.device_fingerprint);
  const std::string digest = base::ToHex(base::Sha256().Update(material).Finish());
  return std::format("{}.json", std::string_view(digest).substr(0, 24));
}

void UpdateEma(double& ema, std::uint64_t& samples, double value, double alpha) {
  if (samples == 0 || ema <= 0.0) {
    ema = value;
  } else {
    ema = (alpha * value) + ((1.0 - alpha) * ema);
  }
  ++samples;
}

std::string FormatDoubleArray(const std::array<double, config::kMaxWaveCostWidths>& arr) {
  std::string out = "[";
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (i != 0) out += ',';
    out += std::format("{:.6f}", std::isfinite(arr[i]) ? arr[i] : 0.0);
  }
  out += ']';
  return out;
}

std::string FormatU64Array(const std::array<std::uint64_t, config::kMaxWaveCostWidths>& arr) {
  std::string out = "[";
  for (std::size_t i = 0; i < arr.size(); ++i) {
    if (i != 0) out += ',';
    out += std::format("{}", arr[i]);
  }
  out += ']';
  return out;
}

bool ParseDoubleArray(const json::Value& root, std::string_view key,
                      std::array<double, config::kMaxWaveCostWidths>& out, double min_val,
                      double max_val) {
  const auto field = root.find(key);
  if (!field) return true;  // optional
  if (!field->is_array() || field->size() != out.size()) return false;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const auto elem = field->at(i);
    if (!elem.is_number()) return false;
    const auto v = elem.float64();
    if (!v || !std::isfinite(*v)) return false;
    if (*v < 0.0 || (*v > 0.0 && (*v < min_val || *v > max_val))) return false;
    out[i] = *v;
  }
  return true;
}

bool ParseU64Array(const json::Value& root, std::string_view key,
                   std::array<std::uint64_t, config::kMaxWaveCostWidths>& out) {
  const auto field = root.find(key);
  if (!field) return true;  // optional
  if (!field->is_array() || field->size() != out.size()) return false;
  for (std::size_t i = 0; i < out.size(); ++i) {
    const auto elem = field->at(i);
    if (!elem.is_integer()) return false;
    const auto v = elem.int64();
    if (!v || *v < 0) return false;
    out[i] = static_cast<std::uint64_t>(*v);
  }
  return true;
}

bool ParseOptionalDouble(const json::Value& root, std::string_view key, double& out, double min_val,
                         double max_val) {
  const auto field = root.find(key);
  if (!field) return true;
  if (!field->is_number()) return false;
  const auto v = field->float64();
  if (!v || !std::isfinite(*v)) return false;
  if (*v < 0.0 || (*v > 0.0 && (*v < min_val || *v > max_val))) return false;
  out = *v;
  return true;
}

bool ParseOptionalU64(const json::Value& root, std::string_view key, std::uint64_t& out) {
  const auto field = root.find(key);
  if (!field) return true;
  if (!field->is_integer()) return false;
  const auto v = field->int64();
  if (!v || *v < 0) return false;
  out = static_cast<std::uint64_t>(*v);
  return true;
}

bool ParseOptionalU32(const json::Value& root, std::string_view key, std::uint32_t& out,
                      std::uint32_t max_val) {
  const auto field = root.find(key);
  if (!field) return true;
  if (!field->is_integer()) return false;
  const auto v = field->int64();
  if (!v || *v < 0 || *v > static_cast<std::int64_t>(max_val)) return false;
  out = static_cast<std::uint32_t>(*v);
  return true;
}

std::string FormatVerifyWidthCosts(
    const std::vector<execution::VerifyWidthSelector::PersistedCostCell>& cells) {
  std::string out = "[";
  for (std::size_t i = 0; i < cells.size(); ++i) {
    if (i != 0) out += ',';
    const auto& c = cells[i];
    out += std::format(
        "{{\"w\":{},\"b\":{},\"plain_ms\":{:.6f},\"c0\":{:.6f},\"c1\":{:.6f},"
        "\"cal\":{},\"plain_cal\":{}}}",
        c.wave_width, c.context_band, std::isfinite(c.plain_ms) ? c.plain_ms : 0.0,
        std::isfinite(c.c0) ? c.c0 : 0.0, std::isfinite(c.c1) ? c.c1 : 0.0,
        c.calibrated ? "true" : "false", c.plain_calibrated ? "true" : "false");
  }
  out += ']';
  return out;
}

bool ParseVerifyWidthCosts(const json::Value& root,
                           std::vector<execution::VerifyWidthSelector::PersistedCostCell>& out) {
  const auto field = root.find("verify_width_costs");
  if (!field) return true;  // optional for backward compatibility with older tuning records
  if (!field->is_array()) return false;
  constexpr std::size_t kMaxCells =
      execution::VerifyWidthSelector::kMaxWaveWidth * execution::VerifyWidthSelector::kContextBands;
  if (field->size() > kMaxCells) return false;
  out.clear();
  out.reserve(field->size());
  for (std::size_t i = 0; i < field->size(); ++i) {
    const auto elem = field->at(i);
    if (!elem.is_object()) return false;
    const auto w = elem.find("w");
    const auto b = elem.find("b");
    const auto plain_ms = elem.find("plain_ms");
    const auto c0 = elem.find("c0");
    const auto c1 = elem.find("c1");
    const auto cal = elem.find("cal");
    const auto plain_cal = elem.find("plain_cal");
    if (!w || !w->is_integer() || !b || !b->is_integer() || !plain_ms || !plain_ms->is_number() ||
        !c0 || !c0->is_number() || !c1 || !c1->is_number() || !cal || !cal->is_bool() ||
        !plain_cal || !plain_cal->is_bool()) {
      return false;
    }
    const auto wv = w->int64();
    const auto bv = b->int64();
    const auto pv = plain_ms->float64();
    const auto c0v = c0->float64();
    const auto c1v = c1->float64();
    if (!wv || !bv || !pv || !c0v || !c1v) return false;
    if (*wv < 1 || *wv > static_cast<std::int64_t>(execution::VerifyWidthSelector::kMaxWaveWidth) ||
        *bv < 0 ||
        *bv >= static_cast<std::int64_t>(execution::VerifyWidthSelector::kContextBands)) {
      return false;
    }
    if (!std::isfinite(*pv) || !std::isfinite(*c0v) || !std::isfinite(*c1v)) return false;
    if (*pv < 0.0 || (*pv > 0.0 && (*pv < kMinWaveMs || *pv > kMaxWaveMs))) return false;
    if (*c0v < 0.0 || (*c0v > 0.0 && (*c0v < kMinWaveMs || *c0v > kMaxWaveMs))) return false;
    if (*c1v < 0.0 || *c1v > kMaxWaveMs) return false;
    const bool is_cal = cal->boolean();
    const bool is_plain = plain_cal->boolean();
    if ((is_cal && *c0v <= 0.0) || (is_plain && *pv <= 0.0)) return false;
    if (!is_cal && !is_plain) continue;
    out.push_back(execution::VerifyWidthSelector::PersistedCostCell{
        .wave_width = static_cast<std::uint32_t>(*wv),
        .context_band = static_cast<std::uint32_t>(*bv),
        .plain_ms = is_plain ? *pv : 0.0,
        .c0 = is_cal ? *c0v : 0.0,
        .c1 = is_cal ? *c1v : 0.0,
        .calibrated = is_cal,
        .plain_calibrated = is_plain,
    });
  }
  return true;
}

std::string FormatVerifyBucketCosts(
    const std::vector<execution::VerifyBucketCosts::PersistedCell>& cells) {
  std::string out = "[";
  for (std::size_t i = 0; i < cells.size(); ++i) {
    if (i != 0) out += ',';
    const auto& c = cells[i];
    out += std::format("{{\"w\":{},\"b\":{},\"mask\":{},\"ms\":[", c.wave_width, c.context_band,
                       static_cast<unsigned>(c.observed_mask));
    for (std::size_t k = 0; k < execution::VerifyBucketCosts::kBuckets; ++k) {
      if (k != 0) out += ',';
      out += std::format("{:.6f}", std::isfinite(c.bucket_ms[k]) ? c.bucket_ms[k] : 0.0);
    }
    out += "]}";
  }
  out += ']';
  return out;
}

bool ParseVerifyBucketCosts(const json::Value& root,
                            std::vector<execution::VerifyBucketCosts::PersistedCell>& out) {
  const auto field = root.find("verify_bucket_costs");
  if (!field) return true;  // optional for backward compatibility with older tuning records
  if (!field->is_array()) return false;
  constexpr std::size_t kMaxCells =
      execution::VerifyBucketCosts::kMaxWaveWidth * execution::VerifyBucketCosts::kContextBands;
  if (field->size() > kMaxCells) return false;
  out.clear();
  out.reserve(field->size());
  constexpr std::uint8_t kFullMask =
      static_cast<std::uint8_t>((1U << execution::VerifyBucketCosts::kBuckets) - 1U);
  for (std::size_t i = 0; i < field->size(); ++i) {
    const auto elem = field->at(i);
    if (!elem.is_object()) return false;
    const auto w = elem.find("w");
    const auto b = elem.find("b");
    const auto mask = elem.find("mask");
    const auto ms = elem.find("ms");
    if (!w || !w->is_integer() || !b || !b->is_integer() || !mask || !mask->is_integer() || !ms ||
        !ms->is_array() || ms->size() != execution::VerifyBucketCosts::kBuckets) {
      return false;
    }
    const auto wv = w->int64();
    const auto bv = b->int64();
    const auto mv = mask->int64();
    if (!wv || !bv || !mv) return false;
    if (*wv < 1 || *wv > static_cast<std::int64_t>(execution::VerifyBucketCosts::kMaxWaveWidth) ||
        *bv < 0 || *bv >= static_cast<std::int64_t>(execution::VerifyBucketCosts::kContextBands) ||
        *mv < 0 || *mv > static_cast<std::int64_t>(kFullMask)) {
      return false;
    }
    execution::VerifyBucketCosts::PersistedCell cell{
        .wave_width = static_cast<std::uint32_t>(*wv),
        .context_band = static_cast<std::uint32_t>(*bv),
        .observed_mask = static_cast<std::uint8_t>(*mv),
    };
    for (std::size_t k = 0; k < execution::VerifyBucketCosts::kBuckets; ++k) {
      const auto val = ms->at(k);
      if (!val.is_number()) return false;
      const auto fv = val.float64();
      if (!fv || !std::isfinite(*fv)) return false;
      const bool obs = (cell.observed_mask & static_cast<std::uint8_t>(1U << k)) != 0U;
      if (obs) {
        if (*fv < kMinWaveMs || *fv > kMaxWaveMs) return false;
        cell.bucket_ms[k] = *fv;
      } else {
        if (*fv < 0.0 || (*fv > 0.0 && (*fv < kMinWaveMs || *fv > kMaxWaveMs))) return false;
        cell.bucket_ms[k] = 0.0;
      }
    }
    if (cell.observed_mask != 0U) {
      out.push_back(cell);
    }
  }
  return true;
}

}  // namespace

bool RuntimeTuningRecord::empty() const {
  if (recompute_samples != 0 || restore_samples != 0 || spill_samples != 0 ||
      weight_read_samples != 0 || depth_cost_samples != 0 || prefill_chunk != 0 ||
      prefill_chunk_samples != 0 || !verify_width_costs.empty() || !verify_bucket_costs.empty()) {
    return false;
  }
  for (std::size_t i = 0; i < config::kMaxWaveCostWidths; ++i) {
    if (plain_wave_samples[i] != 0 || verify_wave_samples[i] != 0 || wave_costs[i] > 0.0) {
      return false;
    }
  }
  return true;
}

void RuntimeTuningTracker::Seed(const RuntimeTuningRecord& record) {
  record_ = record;
  dirty_ = false;
}

bool RuntimeTuningTracker::ObservePrefill(std::uint32_t tokens, double elapsed_seconds) {
  if (tokens == 0 || !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) return false;
  const double ms_per_tok = std::clamp((elapsed_seconds * 1000.0) / static_cast<double>(tokens),
                                       kMinRecomputeMs, kMaxRecomputeMs);
  UpdateEma(record_.recompute_ms_per_token, record_.recompute_samples, ms_per_tok, kEmaAlpha);
  dirty_ = true;
  return record_.recompute_samples >= kMinRecomputeSamples;
}

void RuntimeTuningTracker::ObserveRestoreTransfer(std::uint64_t bytes, double elapsed_seconds) {
  if (bytes < kMinTransferBytes || !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) {
    return;
  }
  const double bps =
      std::clamp(static_cast<double>(bytes) / elapsed_seconds, kMinTransferBps, kMaxTransferBps);
  UpdateEma(record_.restore_bytes_per_sec, record_.restore_samples, bps, kEmaAlpha);
  dirty_ = true;
}

void RuntimeTuningTracker::ObserveSpillTransfer(std::uint64_t bytes, double elapsed_seconds) {
  if (bytes < kMinTransferBytes || !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) {
    return;
  }
  const double bps =
      std::clamp(static_cast<double>(bytes) / elapsed_seconds, kMinTransferBps, kMaxTransferBps);
  UpdateEma(record_.spill_bytes_per_sec, record_.spill_samples, bps, kEmaAlpha);
  dirty_ = true;
}

void RuntimeTuningTracker::ObserveWeightReadTransfer(std::uint64_t bytes, double elapsed_seconds) {
  if (bytes < kMinTransferBytes || !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) {
    return;
  }
  const double bps =
      std::clamp(static_cast<double>(bytes) / elapsed_seconds, kMinTransferBps, kMaxTransferBps);
  UpdateEma(record_.weight_read_bytes_per_sec, record_.weight_read_samples, bps, kEmaAlpha);
  dirty_ = true;
}

std::optional<double> RuntimeTuningTracker::ObservePlainWave(std::uint32_t width,
                                                             double elapsed_seconds) {
  if (width == 0 || width > config::kMaxWaveCostWidths || !std::isfinite(elapsed_seconds) ||
      elapsed_seconds <= 0.0) {
    return std::nullopt;
  }
  const std::size_t idx = width - 1;
  const double ms = std::clamp(elapsed_seconds * 1000.0, kMinWaveMs, kMaxWaveMs);
  UpdateEma(record_.plain_wave_ms[idx], record_.plain_wave_samples[idx], ms, kEmaAlpha);
  dirty_ = true;
  if (record_.plain_wave_samples[idx] >= kMinWaveSamples &&
      record_.verify_wave_samples[idx] >= kMinWaveSamples && record_.plain_wave_ms[idx] > 0.0) {
    record_.wave_costs[idx] = std::clamp(record_.verify_wave_ms[idx] / record_.plain_wave_ms[idx],
                                         kMinWaveCost, kMaxWaveCost);
    return record_.wave_costs[idx];
  }
  return std::nullopt;
}

std::optional<double> RuntimeTuningTracker::ObserveVerifyWave(std::uint32_t width,
                                                              double elapsed_seconds) {
  if (width == 0 || width > config::kMaxWaveCostWidths || !std::isfinite(elapsed_seconds) ||
      elapsed_seconds <= 0.0) {
    return std::nullopt;
  }
  const std::size_t idx = width - 1;
  const double ms = std::clamp(elapsed_seconds * 1000.0, kMinWaveMs, kMaxWaveMs);
  UpdateEma(record_.verify_wave_ms[idx], record_.verify_wave_samples[idx], ms, kEmaAlpha);
  dirty_ = true;
  if (record_.plain_wave_samples[idx] >= kMinWaveSamples &&
      record_.verify_wave_samples[idx] >= kMinWaveSamples && record_.plain_wave_ms[idx] > 0.0) {
    record_.wave_costs[idx] = std::clamp(record_.verify_wave_ms[idx] / record_.plain_wave_ms[idx],
                                         kMinWaveCost, kMaxWaveCost);
    return record_.wave_costs[idx];
  }
  return std::nullopt;
}

std::optional<double> RuntimeTuningTracker::ObserveDepthCostRatio(double ratio) {
  if (!std::isfinite(ratio) || ratio < kMinDepthCostRatio || ratio > kMaxDepthCostRatio) {
    return std::nullopt;
  }
  UpdateEma(record_.depth_cost_ratio, record_.depth_cost_samples, ratio, kEmaAlpha);
  dirty_ = true;
  if (record_.depth_cost_samples >= kMinWaveSamples) {
    return record_.depth_cost_ratio;
  }
  return std::nullopt;
}

std::optional<std::uint32_t> RuntimeTuningTracker::ObservePrefillChunk(
    std::uint32_t active_chunk, std::uint32_t prompt_tokens, double elapsed_seconds,
    std::uint32_t max_allowed_chunk, bool free_vram_ok) {
  if (prompt_tokens < kLongPrefillTokens || active_chunk == 0 || max_allowed_chunk == 0 ||
      !std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0) {
    return std::nullopt;
  }
  const double raw_tok_s = static_cast<double>(prompt_tokens) / elapsed_seconds;
  if (!std::isfinite(raw_tok_s) || raw_tok_s <= 0.0) return std::nullopt;
  const double tok_s = std::clamp(raw_tok_s, 1e-3, 1e9);

  ++record_.prefill_chunk_samples;
  dirty_ = true;

  if (record_.prefill_chunk > max_allowed_chunk) {
    record_.prefill_chunk = std::min(active_chunk, max_allowed_chunk);
    record_.prefill_chunk_tok_s = 0.0;
  }

  if (record_.prefill_chunk == 0 || active_chunk == record_.prefill_chunk) {
    record_.prefill_chunk = std::min(active_chunk, max_allowed_chunk);
    if (record_.prefill_chunk_tok_s <= 0.0) {
      record_.prefill_chunk_tok_s = tok_s;
    } else {
      record_.prefill_chunk_tok_s =
          (kEmaAlpha * tok_s) + ((1.0 - kEmaAlpha) * record_.prefill_chunk_tok_s);
    }
    record_.prefill_chunk_probed_max = std::max(record_.prefill_chunk_probed_max, active_chunk);
    const std::uint32_t immediate_threshold =
        std::max<std::uint32_t>(active_chunk + (active_chunk / 4U), 5120U);
    const bool immediate_long_prompt = record_.prefill_chunk_samples >= 1 &&
                                       prompt_tokens >= immediate_threshold &&
                                       max_allowed_chunk >= active_chunk * 2U;
    // After >= 2 baseline observations, or on the first long prompt that
    // eliminates an extra chunk when doubled capacity fits, probe stepping up.
    if (free_vram_ok && (record_.prefill_chunk_samples >= 2 || immediate_long_prompt) &&
        active_chunk < max_allowed_chunk) {
      const std::uint32_t doubled =
          active_chunk <= (kMaxPrefillChunk / 2) ? (active_chunk * 2) : kMaxPrefillChunk;
      const std::uint32_t next = std::min(doubled, max_allowed_chunk);
      if (next > record_.prefill_chunk_probed_max) {
        return next;
      }
    }
    return std::nullopt;
  }

  // Evaluating a probed chunk different from the current winner.
  record_.prefill_chunk_probed_max = std::max(record_.prefill_chunk_probed_max, active_chunk);
  if (tok_s >= record_.prefill_chunk_tok_s * kPrefillChunkMinGain) {
    record_.prefill_chunk = std::min(active_chunk, max_allowed_chunk);
    record_.prefill_chunk_tok_s = tok_s;
    return record_.prefill_chunk;
  }
  return std::min(record_.prefill_chunk, max_allowed_chunk);
}

void RuntimeTuningTracker::SetVerifyWidthCosts(
    std::vector<execution::VerifyWidthSelector::PersistedCostCell> cells) {
  if (cells == record_.verify_width_costs) return;
  record_.verify_width_costs = std::move(cells);
  dirty_ = true;
}

void RuntimeTuningTracker::SetVerifyBucketCosts(
    std::vector<execution::VerifyBucketCosts::PersistedCell> cells) {
  if (cells == record_.verify_bucket_costs) return;
  record_.verify_bucket_costs = std::move(cells);
  dirty_ = true;
}

std::string CurrentDeviceFingerprint() {
  static const std::string kFingerprint = [] {
    std::string id = providers::DeviceIdentity("/");
    return id.empty() ? std::string("unknown") : id;
  }();
  return kFingerprint;
}

fs::path RuntimeTuningPath(const fs::path& state_dir, const RuntimeTuningKey& key) {
  return state_dir / kTuningDir / TuningFilename(key);
}

std::optional<RuntimeTuningRecord> LoadRuntimeTuning(const fs::path& state_dir,
                                                     const RuntimeTuningKey& key) {
  if (state_dir.empty() || key.model_id.empty() || key.device_fingerprint.empty()) {
    return std::nullopt;
  }
  const auto text = platform::ReadSmallFile(RuntimeTuningPath(state_dir, key), kMaxTuningBytes);
  if (!text) return std::nullopt;

  json::Limits limits;
  limits.max_bytes = kMaxTuningBytes;
  auto doc = json::Parse(*text, limits);
  if (!doc || !doc->root().is_object()) return std::nullopt;

  const json::Value root = doc->root();
  const auto fmt = root.find("format");
  if (!fmt || !fmt->is_string() || fmt->string() != kTuningFormat) return std::nullopt;

  RuntimeTuningRecord rec{};
  if (!ParseOptionalDouble(root, "recompute_ms_per_token", rec.recompute_ms_per_token,
                           kMinRecomputeMs, kMaxRecomputeMs) ||
      !ParseOptionalU64(root, "recompute_samples", rec.recompute_samples) ||
      !ParseOptionalDouble(root, "restore_bytes_per_sec", rec.restore_bytes_per_sec,
                           kMinTransferBps, kMaxTransferBps) ||
      !ParseOptionalU64(root, "restore_samples", rec.restore_samples) ||
      !ParseOptionalDouble(root, "spill_bytes_per_sec", rec.spill_bytes_per_sec, kMinTransferBps,
                           kMaxTransferBps) ||
      !ParseOptionalU64(root, "spill_samples", rec.spill_samples) ||
      !ParseOptionalDouble(root, "weight_read_bytes_per_sec", rec.weight_read_bytes_per_sec,
                           kMinTransferBps, kMaxTransferBps) ||
      !ParseOptionalU64(root, "weight_read_samples", rec.weight_read_samples) ||
      !ParseDoubleArray(root, "plain_wave_ms", rec.plain_wave_ms, kMinWaveMs, kMaxWaveMs) ||
      !ParseU64Array(root, "plain_wave_samples", rec.plain_wave_samples) ||
      !ParseDoubleArray(root, "verify_wave_ms", rec.verify_wave_ms, kMinWaveMs, kMaxWaveMs) ||
      !ParseU64Array(root, "verify_wave_samples", rec.verify_wave_samples) ||
      !ParseDoubleArray(root, "wave_costs", rec.wave_costs, kMinWaveCost, kMaxWaveCost) ||
      !ParseOptionalDouble(root, "depth_cost_ratio", rec.depth_cost_ratio, kMinDepthCostRatio,
                           kMaxDepthCostRatio) ||
      !ParseOptionalU64(root, "depth_cost_samples", rec.depth_cost_samples) ||
      !ParseOptionalU32(root, "prefill_chunk", rec.prefill_chunk, kMaxPrefillChunk) ||
      !ParseOptionalDouble(root, "prefill_chunk_tok_s", rec.prefill_chunk_tok_s, 1e-3, 1e9) ||
      !ParseOptionalU64(root, "prefill_chunk_samples", rec.prefill_chunk_samples) ||
      !ParseOptionalU32(root, "prefill_chunk_probed_max", rec.prefill_chunk_probed_max,
                        kMaxPrefillChunk) ||
      !ParseVerifyWidthCosts(root, rec.verify_width_costs) ||
      !ParseVerifyBucketCosts(root, rec.verify_bucket_costs)) {
    return std::nullopt;
  }
  if (rec.empty()) return std::nullopt;
  return rec;
}

std::expected<void, std::string> SaveRuntimeTuning(const fs::path& state_dir,
                                                   const RuntimeTuningKey& key,
                                                   const RuntimeTuningRecord& record) {
  if (state_dir.empty() || key.model_id.empty() || key.device_fingerprint.empty()) {
    return std::unexpected("runtime tuning record requires a state directory and key");
  }
  if (record.empty()) {
    return std::unexpected("runtime tuning record has no valid observations");
  }
  std::error_code ec;
  fs::create_directories(state_dir, ec);
  if (ec) {
    return std::unexpected(std::format("{}: {}", state_dir.string(), ec.message()));
  }
  const fs::path dir = state_dir / kTuningDir;
  const auto dfd = platform::OpenPrivateDirectory(-1, dir.c_str());
  if (!dfd) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(std::format("{}: {}", dir.string(), std::strerror(dfd.error())));
  }

  const std::string payload = std::format(
      "{{\"format\":\"{}\","
      "\"recompute_ms_per_token\":{:.6f},\"recompute_samples\":{},"
      "\"restore_bytes_per_sec\":{:.2f},\"restore_samples\":{},"
      "\"spill_bytes_per_sec\":{:.2f},\"spill_samples\":{},"
      "\"weight_read_bytes_per_sec\":{:.2f},\"weight_read_samples\":{},"
      "\"plain_wave_ms\":{},\"plain_wave_samples\":{},"
      "\"verify_wave_ms\":{},\"verify_wave_samples\":{},"
      "\"wave_costs\":{},"
      "\"depth_cost_ratio\":{:.6f},\"depth_cost_samples\":{},"
      "\"prefill_chunk\":{},\"prefill_chunk_tok_s\":{:.3f},"
      "\"prefill_chunk_samples\":{},\"prefill_chunk_probed_max\":{},"
      "\"verify_width_costs\":{},\"verify_bucket_costs\":{}}}\n",
      kTuningFormat,
      std::isfinite(record.recompute_ms_per_token) ? record.recompute_ms_per_token : 0.0,
      record.recompute_samples,
      std::isfinite(record.restore_bytes_per_sec) ? record.restore_bytes_per_sec : 0.0,
      record.restore_samples,
      std::isfinite(record.spill_bytes_per_sec) ? record.spill_bytes_per_sec : 0.0,
      record.spill_samples,
      std::isfinite(record.weight_read_bytes_per_sec) ? record.weight_read_bytes_per_sec : 0.0,
      record.weight_read_samples, FormatDoubleArray(record.plain_wave_ms),
      FormatU64Array(record.plain_wave_samples), FormatDoubleArray(record.verify_wave_ms),
      FormatU64Array(record.verify_wave_samples), FormatDoubleArray(record.wave_costs),
      std::isfinite(record.depth_cost_ratio) ? record.depth_cost_ratio : 0.0,
      record.depth_cost_samples, record.prefill_chunk,
      std::isfinite(record.prefill_chunk_tok_s) ? record.prefill_chunk_tok_s : 0.0,
      record.prefill_chunk_samples, record.prefill_chunk_probed_max,
      FormatVerifyWidthCosts(record.verify_width_costs),
      FormatVerifyBucketCosts(record.verify_bucket_costs));

  const std::string name = TuningFilename(key);
  const auto written = platform::ReplacePrivateFile(*dfd, name.c_str(), payload);
  (void)::close(*dfd);
  if (!written) {
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        std::format("{}: {}", (dir / name).string(), std::strerror(written.error())));
  }
  return {};
}

void ApplyRuntimeTuning(ModelSettings& settings, const RuntimeTuningRecord& record) {
  if (settings.recompute_ms_per_token.source != SettingSource::kOverride &&
      record.recompute_samples >= RuntimeTuningTracker::kMinRecomputeSamples &&
      record.recompute_ms_per_token > 0.0) {
    settings.recompute_ms_per_token = {record.recompute_ms_per_token, SettingSource::kCalibrated,
                                       "live-observed runtime tuning"};
  }

  if (settings.prefill_chunk.source != SettingSource::kOverride && record.prefill_chunk > 0 &&
      record.prefill_chunk_samples > 0) {
    const std::uint32_t max_chunk = settings.context.value > 0
                                        ? std::min(settings.context.value, kMaxPrefillChunk)
                                        : kMaxPrefillChunk;
    const std::uint32_t chosen =
        std::clamp(record.prefill_chunk, std::min(kMinPrefillChunk, max_chunk), max_chunk);
    if (chosen > 0) {
      settings.prefill_chunk = {chosen, SettingSource::kCalibrated, "live-observed runtime tuning"};
    }
  }

  if (settings.depth_cost_ratio.source != SettingSource::kOverride &&
      record.depth_cost_samples >= RuntimeTuningTracker::kMinWaveSamples &&
      record.depth_cost_ratio > 0.0) {
    settings.depth_cost_ratio = {record.depth_cost_ratio, SettingSource::kCalibrated,
                                 "live-observed runtime tuning"};
  }

  if (settings.plain_wave_ms.source != SettingSource::kOverride) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < config::kMaxWaveCostWidths; ++i) {
      if (record.plain_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples &&
          record.plain_wave_ms[i] > 0.0) {
        count = i + 1;
      }
    }
    if (count > 0) {
      if (settings.plain_wave_ms.value.size() < count) {
        settings.plain_wave_ms.value.resize(count, 0.0);
      }
      for (std::size_t i = 0; i < count; ++i) {
        if (record.plain_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples &&
            record.plain_wave_ms[i] > 0.0) {
          settings.plain_wave_ms.value[i] = record.plain_wave_ms[i];
        }
      }
      settings.plain_wave_ms.source = SettingSource::kCalibrated;
      settings.plain_wave_ms.basis = "live-observed runtime tuning";
    }
  }

  // Wave costs: preserve any user-overridden leading prefix (wave_costs_override_count),
  // and treat an explicit kOverride with override_count == 0 as all widths overridden.
  const std::size_t wave_override_count = (settings.wave_costs.source == SettingSource::kOverride &&
                                           settings.wave_costs_override_count == 0)
                                              ? config::kMaxWaveCostWidths
                                              : settings.wave_costs_override_count;
  std::size_t max_wave = 0;
  for (std::size_t i = wave_override_count; i < config::kMaxWaveCostWidths; ++i) {
    if (record.wave_costs[i] > 0.0 &&
        record.plain_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples &&
        record.verify_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples) {
      max_wave = i + 1;
    }
  }
  if (max_wave > 0) {
    if (settings.wave_costs.value.size() < max_wave) {
      settings.wave_costs.value.resize(max_wave, 0.0);
    }
    for (std::size_t i = wave_override_count; i < max_wave; ++i) {
      if (record.wave_costs[i] > 0.0 &&
          record.plain_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples &&
          record.verify_wave_samples[i] >= RuntimeTuningTracker::kMinWaveSamples) {
        settings.wave_costs.value[i] = record.wave_costs[i];
      }
    }
    if (wave_override_count == 0) {
      settings.wave_costs.source = SettingSource::kCalibrated;
      settings.wave_costs.basis = "live-observed runtime tuning";
    }
  }
}

}  // namespace llmp::runtime
