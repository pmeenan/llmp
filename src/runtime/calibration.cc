// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/calibration.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <system_error>
#include <tuple>
#include <utility>

#include "base/build_info.h"
#include "base/json.h"
#include "base/sha256.h"
#include "config/storage_roles.h"
#include "execution/speed_policy.h"
#include "platform/files.h"
#include "platform/kept_files.h"
#include "providers/device_probe.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;
namespace json = llmp::base::json;

std::string Errno(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

CalibrationRead Refused(std::string why) {
  return {.calibration = std::nullopt, .note = "refused: " + std::move(why), .refused = true};
}

bool IsId(std::string_view text) {
  return text.size() == 64 && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

// A number within a real key's range (config::ModelKeys).
bool InRealRange(const config::ModelKeySpec& spec, double v) {
  const bool low = spec.real_open ? v <= spec.real_least : v < spec.real_least;
  return std::isfinite(v) && !low && v <= spec.real_most;
}

// Keeps at most this many samples of a kind: the first ones.
constexpr std::size_t kMostSamples = 64;
// Whole prefills that measure the recompute cost a token: three of 8,192
// tokens or more, the slowest taken (prefill slows with depth; a short
// one's cost would rank long conversations too cheap to drop).
constexpr std::size_t kWholePrefills = 3;
constexpr std::uint32_t kLeastWholePrefill = 8192;
// Prefill speed counts wide chunks only: a short prompt's chunk is mostly
// fixed cost (124-token chats measured 150-200 tokens a second against
// about 900 for full chunks, DeepSeek on a GB10).
constexpr std::uint32_t kLeastChunkRows = 1024;

void Keep(std::vector<double>& samples, double value) {
  if (std::isfinite(value) && value > 0 && samples.size() < kMostSamples) {
    samples.push_back(value);
  }
}

}  // namespace

// The fingerprint keeps the retired prefill_outa_hca field as the literal it
// always carried (the setting is gone; the output-A/HCA prefill is the fixed
// production form), so records measured before its removal stay in force.
std::string MeasuredWith(const ModelSettings& s) {
  const auto form = [&] {
    switch (s.wave_form.value) {
      case config::WaveForm::kSpeculative:
        return "speculative";
      case config::WaveForm::kPlain:
        return "plain";
      case config::WaveForm::kAuto:
        break;
    }
    return "auto";
  };
  std::string measured = std::format(
      "speculation={} draft_rows={} prefill_chunk={} max_slots={} prefill_outa_hca=true/true "
      "wave_form={} prefill_chunk_override={} max_slots_override={} context={}",
      s.speculation.value, s.draft_rows.value, s.prefill_chunk.value, s.max_slots.value, form(),
      s.prefill_chunk.source == SettingSource::kOverride,
      s.max_slots.source == SettingSource::kOverride, s.context.value);
  if (s.yoco_keep_rows.value) measured += std::format(" yoco_keep_rows={}", s.yoco_keep_rows.value);
  if (SupportsWaveCosts(s)) {
    measured += " wave_costs=[";
    for (std::size_t i = 0; i < s.wave_costs.value.size(); ++i) {
      measured += std::format("{}{}", i == 0 ? "" : ",", s.wave_costs.value[i]);
    }
    measured +=
        std::format("] wave_costs_override={} wave_costs_override_count={}",
                    s.wave_costs.source == SettingSource::kOverride, s.wave_costs_override_count);
  }
  if (SupportsMtpDrafting(s)) {
    measured += std::format(
        " wave_lanes={} draft_vocab={} shared_wave_depth={} draft_wave_max={} "
        "wave_read_align={} depth_cost_ratio={} depth_cost_ratio_override={}",
        s.wave_lanes.value, s.draft_vocab.value, s.shared_wave_depth.value, s.draft_wave_max.value,
        s.wave_read_align.value, s.depth_cost_ratio.value,
        s.depth_cost_ratio.source == SettingSource::kOverride);
  }
  // Read classes change what each step reads; named only when set, so the
  // default keeps every earlier calibration's identity.
  if (s.wave_read_buckets.value != 0)
    measured += std::format(" wave_read_buckets={}", s.wave_read_buckets.value);
  if (s.bound_spec) measured += " bound_spec=" + base::ToHex(*s.bound_spec);
  return measured;
}

std::string BuildIdentity() {
  const base::BuildInfo& build = base::GetBuildInfo();
  std::string identity(build.version);
  if (build.commit.empty() || build.modified) {
    if (const auto stamp = platform::RunningExecutableStamp()) {
      identity +=
          std::format(" (executable {} bytes, modified {} ns)", stamp->size, stamp->modified_ns);
    }
  }
  return identity;
}

CalibrationKey CalibrationKeyOf(const config::ModelEntry& entry,
                                const ModelSettings& uncalibrated) {
  static const std::string device = providers::DeviceIdentity("/");
  static const std::string build = BuildIdentity();
  return {.artifact = entry.artifact.value_or(""),
          .drafter = entry.drafter.value_or(""),
          .device = device,
          .build = build,
          .settings = MeasuredWith(uncalibrated)};
}

std::string CalibrationName(const CalibrationKey& key) {
  // The drafter and the settings name the record too: two aliases of one
  // artifact (another drafter, other settings) each keep their own. The
  // device and the build do not: a record measured for another replaces
  // its stale one rather than collecting beside it.
  const std::string configuration = std::format("{}\n{}", key.drafter, key.settings);
  const std::string digest = base::ToHex(base::Sha256().Update(configuration).Finish());
  return std::format("{}-{}.json", key.artifact, std::string_view(digest).substr(0, 16));
}

fs::path CalibrationPath(const fs::path& state, const CalibrationKey& key) {
  return state / config::kCalibrationDirectory / CalibrationName(key);
}

CalibrationRead ParseCalibration(std::string_view text, const CalibrationKey& key) {
  json::Limits limits;
  limits.max_bytes = kMaxCalibrationBytes;
  auto doc = json::Parse(text, limits);
  if (!doc) {
    return Refused(doc.error().ToString());
  }
  const json::Value root = doc->root();
  if (!root.is_object()) {
    return Refused("not a JSON object");
  }
  const auto text_of = [&](std::string_view name) -> std::optional<std::string> {
    const auto v = root.find(name);
    return v && v->is_string() ? std::optional(std::string(v->string())) : std::nullopt;
  };
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string_view name = root.key(i);
    if (name != "format" && name != "artifact" && name != "drafter" && name != "device" &&
        name != "build" && name != "settings" && name != "values") {
      return Refused(std::format("an unknown member \"{}\"", name));
    }
  }
  if (text_of("format") != kCalibrationFormat) {
    return Refused(std::format("not a {} record", kCalibrationFormat));
  }
  const auto artifact = text_of("artifact");
  if (!artifact || !IsId(*artifact)) {
    return Refused("no artifact ID");
  }
  if (*artifact != key.artifact) {
    return Refused(std::format("it is artifact {}'s", *artifact));
  }
  const auto drafter_value = root.find("drafter");
  std::string drafter;
  if (drafter_value && drafter_value->is_string() && IsId(drafter_value->string())) {
    drafter = drafter_value->string();
  } else if (!drafter_value || !drafter_value->is_null()) {
    return Refused("its drafter is neither an artifact ID nor null");
  }
  const auto device = text_of("device");
  const auto build = text_of("build");
  const auto settings = text_of("settings");
  if (!device || !build || !settings) {
    return Refused("no device, build or settings");
  }
  const auto values = root.find("values");
  if (!values || !values->is_object()) {
    return Refused("no values");
  }
  Calibration c;
  for (std::size_t i = 0; i < values->size(); ++i) {
    const std::string_view name = values->key(i);
    const json::Value v = values->member(i);
    const config::ModelKeySpec* spec = config::FindModelKey(name);
    if (spec == nullptr || std::ranges::find(kCalibrationKeys, name) == kCalibrationKeys.end()) {
      return Refused(std::format("\"{}\" is not a calibrated setting", name));
    }
    const auto bad = [&] { return Refused(std::format("\"{}\" is out of its range", name)); };
    if (name == "wave_costs" || name == "probe_charges" || name == "wave_kept" ||
        name == "plain_wave_ms") {
      auto& by_width = [&]() -> auto& {
        if (name == "wave_costs") return c.wave_costs;
        if (name == "probe_charges") return c.probe_charges;
        if (name == "wave_kept") return c.wave_kept;
        return c.plain_wave_ms;
      }();
      if (!v.is_array() || v.size() == 0 || v.size() > by_width.size()) {
        return bad();
      }
      for (std::size_t w = 0; w < v.size(); ++w) {
        const json::Value cost = v.at(w);
        if (cost.is_null()) {
          continue;
        }
        const auto real = cost.is_number() ? cost.float64() : std::nullopt;
        if (!real || !InRealRange(*spec, *real)) {
          return bad();
        }
        by_width[w] = real;
      }
      continue;
    }
    if (spec->type == config::ModelKeyType::kInteger) {
      const auto integer = v.is_integer() ? v.int64() : std::nullopt;
      if (!integer || *integer < spec->least || *integer > spec->most) {
        return bad();
      }
      const auto u = static_cast<std::uint32_t>(*integer);
      if (name == "prefill_chunk") {
        c.prefill_chunk = u;
      } else if (name == "max_slots") {
        c.max_slots = u;
      } else if (name == "prefill_floor_tok_s") {
        c.prefill_floor_tok_s = u;
      } else {
        c.decode_floor_tok_s = u;
      }
      continue;
    }
    const auto real = v.is_number() ? v.float64() : std::nullopt;
    if (!real || !InRealRange(*spec, *real)) {
      return bad();
    }
    (name == "recompute_ms_per_token" ? c.recompute_ms_per_token : c.depth_cost_ratio) = real;
  }
  // Measured for something else: not in force, and measured again.
  if (drafter != key.drafter || *device != key.device || *build != key.build ||
      *settings != key.settings) {
    return {.calibration = std::nullopt,
            .note = std::format("stale: measured with {}, build {}, {}{}", *device, *build,
                                *settings, drafter != key.drafter ? ", another drafter" : ""),
            .refused = false};
  }
  c.basis = std::format("measured on this machine ({}, build {})", key.device, key.build);
  return {.calibration = std::move(c), .note = "in force", .refused = false};
}

CalibrationRead ReadCalibration(const fs::path& state, const CalibrationKey& key) {
  const fs::path path = CalibrationPath(state, key);
  std::error_code error;
  if (!fs::exists(fs::symlink_status(path, error))) {
    return {.calibration = std::nullopt, .note = "none recorded", .refused = false};
  }
  auto text = ReadRegularFile(path, kMaxCalibrationBytes);
  if (!text) {
    return Refused(text.error());
  }
  return ParseCalibration(*text, key);
}

std::string FormatCalibration(const Calibration& c, const CalibrationKey& key) {
  std::string out = std::format(R"({{"format":"{}","artifact":)", kCalibrationFormat);
  json::AppendQuoted(key.artifact, out);
  out += ",\"drafter\":";
  if (key.drafter.empty()) {
    out += "null";
  } else {
    json::AppendQuoted(key.drafter, out);
  }
  out += ",\"device\":";
  json::AppendQuoted(key.device, out);
  out += ",\"build\":";
  json::AppendQuoted(key.build, out);
  out += ",\"settings\":";
  json::AppendQuoted(key.settings, out);
  out += ",\"values\":{";
  bool first = true;
  const auto add = [&](std::string_view name, const std::string& value) {
    out += std::format("{}\"{}\":{}", first ? "" : ",", name, value);
    first = false;
  };
  const auto number = [](double v) { return std::format("{}", v); };
  if (c.prefill_chunk) {
    add("prefill_chunk", std::format("{}", *c.prefill_chunk));
  }
  if (c.max_slots) {
    add("max_slots", std::format("{}", *c.max_slots));
  }
  if (c.prefill_floor_tok_s) {
    add("prefill_floor_tok_s", std::format("{}", *c.prefill_floor_tok_s));
  }
  if (c.decode_floor_tok_s) {
    add("decode_floor_tok_s", std::format("{}", *c.decode_floor_tok_s));
  }
  if (c.recompute_ms_per_token) {
    add("recompute_ms_per_token", number(*c.recompute_ms_per_token));
  }
  // Up to the widest measured width; null where unmeasured.
  const auto by_width = [&](std::string_view key, const auto& values) {
    std::size_t widths = 0;
    for (std::size_t w = 0; w < values.size(); ++w) {
      if (values[w]) {
        widths = w + 1;
      }
    }
    if (widths != 0) {
      std::string list = "[";
      for (std::size_t w = 0; w < widths; ++w) {
        list += std::format("{}{}", w == 0 ? "" : ",",
                            values[w] ? number(*values[w]) : std::string("null"));
      }
      add(key, list + "]");
    }
  };
  by_width("wave_costs", c.wave_costs);
  by_width("probe_charges", c.probe_charges);
  by_width("wave_kept", c.wave_kept);
  by_width("plain_wave_ms", c.plain_wave_ms);
  if (c.depth_cost_ratio) {
    add("depth_cost_ratio", number(*c.depth_cost_ratio));
  }
  return out + "}}";
}

std::string CalibrationDirectoryNote(const fs::path& state) {
  const fs::path dir = state / config::kCalibrationDirectory;
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) {
    return {};
  }
  std::string note = platform::PrivacyNote(fd);
  (void)::close(fd);
  return note;
}

std::expected<void, std::string> WriteCalibration(const fs::path& state, const CalibrationKey& key,
                                                  const Calibration& calibration) {
  // A directory made 0700 or found as it is, the record replaced whole and
  // atomically (platform/kept_files.h, as D-105's records are).
  const fs::path dir = state / config::kCalibrationDirectory;
  const auto dfd = platform::OpenPrivateDirectory(-1, dir.c_str());
  if (!dfd) {
    return std::unexpected(std::format("{}: {}", dir.string(), Errno(dfd.error())));
  }
  const std::string name = CalibrationName(key);
  const auto written =
      platform::ReplacePrivateFile(*dfd, name.c_str(), FormatCalibration(calibration, key) + "\n");
  // The record this artifact had under its earlier name (the artifact
  // alone), which no build reads now.
  const std::string earlier = std::format("{}.json", key.artifact);
  std::ignore = platform::RemovePrivate(*dfd, earlier.c_str());
  (void)::close(*dfd);
  if (!written) {
    return std::unexpected(std::format("{}: {}", (dir / name).string(), Errno(written.error())));
  }
  return {};
}

void CalibrationSamples::PrefillChunk(std::uint32_t at, std::uint32_t rows, double seconds) {
  if (held_) return;
  if (at < kShortContext && rows >= kLeastChunkRows && seconds > 0) {
    Keep(prefill_rates_, rows / seconds);
    fresh_ = true;
  }
}

void CalibrationSamples::Prefill(std::uint32_t end, double seconds) {
  if (held_) return;
  if (end >= kLeastWholePrefill && seconds > 0) {
    Keep(recompute_, seconds * 1000.0 / end);
    fresh_ = true;
  }
}

void CalibrationSamples::DecodeStep(std::uint32_t at, double tokens, double seconds) {
  if (held_) return;
  if (at < kShortContext && tokens > 0 && seconds > 0) {
    Keep(decode_rates_, tokens / seconds);
    fresh_ = true;
  }
}

void CalibrationSamples::Wave(std::uint32_t width, bool speculative, double seconds,
                              std::uint32_t at, std::optional<std::uint64_t> context) {
  if (held_) return;
  if (at < kShortContext && width >= 1 && width - 1 < verify_waves_.size()) {
    const std::size_t w = width - 1;
    std::vector<double>& samples = (speculative ? verify_waves_ : plain_waves_)[w];
    if (!std::isfinite(seconds) || !(seconds > 0)) {
      return;
    }
    // The latest kMostSamples of each form: a width's measured cost follows
    // the service's own waves (SettleWave), not its first few turns.
    if (samples.size() >= kMostSamples) {
      samples.erase(samples.begin());
      if (!speculative) plain_context_[w].erase(plain_context_[w].begin());
    }
    const std::size_t had = samples.size();
    samples.push_back(seconds);
    const std::uint64_t read = context.value_or(std::uint64_t{at} * width);
    if (speculative) {
      verify_least_context_[w] = had == 0 ? read : std::min(verify_least_context_[w], read);
    } else {
      plain_context_[w].push_back(read);
    }
    fresh_ = true;
  }
}

std::optional<double> CalibrationSamples::SettleWave(std::uint32_t width, double kept) {
  if (width < 1 || width - 1 >= verify_waves_.size()) {
    return std::nullopt;
  }
  const std::size_t w = width - 1;
  const std::vector<double>& verify = verify_waves_[w];
  const std::vector<double>& plain = plain_waves_[w];
  const auto ratio = [&](const std::vector<double>& base) -> std::optional<double> {
    const auto v = Median(verify);
    const auto p = Median(base);
    if (!v || !p || !(*p > 0) || *v / *p > 1000) return std::nullopt;
    return *v / *p;
  };
  if (settled_[w] > 0) {
    // A bound holds until this width's own plain waves measure the cost
    // (they run once the bound stops speculation winning; each probe
    // pair's second wave adds a verify): then the measurement replaces it,
    // over few verifies as a first settle may be. A settled cost then
    // follows this width's own timed waves: the medians' ratio once there
    // are kSamples of each (a few-sample settle, or a first turn's, can
    // under-state the service's verify: DeepSeek V4's width-4 waves
    // settled at 3.05 plain waves and ran at 3.2-3.4, SpeedPolicy-1).
    if (bounded_[w] && plain.size() >= kSamples) {
      const auto v = verify.size() >= kSamples ? Median(verify) : FewMedian(verify);
      const auto p = Median(plain);
      if (v && p && *p > 0 && *v / *p <= 1000) {
        settled_[w] = *v / *p;
        bounded_[w] = false;
        fresh_ = true;
      }
    } else if (!bounded_[w]) {
      if (const auto followed = ratio(plain);
          followed && (!measured_[w] || *followed != settled_[w])) {
        settled_[w] = *followed;
        measured_[w] = true;
        fresh_ = true;
      }
    }
    return settled_[w];
  }
  // The medians, once there are enough of both.
  std::optional<double> cost = ratio(plain);
  bool bounded = false;
  if (!cost && verify.size() >= kFewSamples && kept > 0) {
    const auto [v_least, v_most] = std::ranges::minmax(verify);
    const auto few = [&](const std::vector<double>& base) -> std::optional<double> {
      const auto v = FewMedian(verify);
      const auto p = FewMedian(base);
      if (!v || !p || !(*p > 0) || *v / *p > 1000) return std::nullopt;
      return *v / *p;
    };
    if (plain.size() >= kFewSamples) {
      const auto [p_least, p_most] = std::ranges::minmax(plain);
      if (kept * p_least / v_most >= execution::SpeedPolicy::kEnter ||
          kept * p_most / v_least < execution::SpeedPolicy::kWin) {
        cost = few(plain);
      }
    } else {
      // The widest narrower width with a few plain waves that read no more
      // context than any verify here (its members' positions summed), so
      // the same weights and fewer rows and cells. This width's own plain
      // waves count among them.
      for (std::size_t n = w; n-- > 0;) {
        std::vector<double> below = plain;
        for (std::size_t k = 0; k < plain_waves_[n].size(); ++k)
          if (plain_context_[n][k] <= verify_least_context_[w]) below.push_back(plain_waves_[n][k]);
        if (below.size() - plain.size() < kFewSamples) continue;
        // Summed positions order the waves' reads where attention reads
        // every row (global layers); a sliding window or compressed cache
        // reads less than linearly, which only global layers' reads outweigh.
        const double least = std::ranges::min(below);
        if (kept * least / v_most >= execution::SpeedPolicy::kEnter) {
          // Over the least plain time (not a median, which a deeper own
          // plain sample would raise): at least the true cost.
          if (const auto v = FewMedian(verify); v && least > 0 && *v / least <= 1000) {
            cost = *v / least;
            bounded = true;
          }
        }
        break;  // the widest narrower width measured: the tightest bound
      }
    }
  }
  if (!cost) {
    return std::nullopt;
  }
  settled_[w] = *cost;
  // A bound holds in this service only: never recorded (Take).
  bounded_[w] = bounded;
  measured_[w] = !bounded && verify.size() >= kSamples && plain.size() >= kSamples;
  fresh_ = true;
  return cost;
}

void CalibrationSamples::ProbeCharge(std::uint32_t width, double charge) {
  if (held_) return;
  if (width >= 1 && width - 1 < charges_.size() && std::isfinite(charge) && charge >= 0 &&
      charges_[width - 1] != charge) {
    charges_[width - 1] = charge;
    fresh_ = true;
  }
}

void CalibrationSamples::WaveKept(std::uint32_t width, double kept) {
  if (width >= 1 && width - 1 < kept_.size() && std::isfinite(kept) && kept > 0 &&
      kept_[width - 1] != kept) {
    kept_[width - 1] = kept;
    fresh_ = true;
  }
}

void CalibrationSamples::PlainWave(std::uint32_t width, double seconds) {
  if (held_) return;
  if (width >= 1 && width - 1 < plain_ms_.size() && std::isfinite(seconds) && seconds > 0 &&
      plain_ms_[width - 1] != seconds * 1000) {
    plain_ms_[width - 1] = seconds * 1000;
    fresh_ = true;
  }
}

void CalibrationSamples::DraftStep(std::uint32_t depth, double seconds) {
  if (held_) return;
  if (depth == 2 || depth == 3) {
    Keep(depth == 2 ? depth2_ : depth3_, seconds);
    fresh_ = true;
  }
}

std::optional<double> CalibrationSamples::Median(std::vector<double> samples) {
  if (samples.size() < kSamples) {
    return std::nullopt;
  }
  const auto middle = samples.begin() + static_cast<std::ptrdiff_t>(samples.size() / 2);
  std::ranges::nth_element(samples, middle);
  return *middle;
}

std::optional<double> CalibrationSamples::FewMedian(std::vector<double> samples) {
  if (samples.empty()) {
    return std::nullopt;
  }
  const auto middle = samples.begin() + static_cast<std::ptrdiff_t>(samples.size() / 2);
  std::ranges::nth_element(samples, middle);
  return *middle;
}

std::optional<Calibration> CalibrationSamples::Take(const Calibration& known) {
  if (!fresh_) {
    return std::nullopt;
  }
  fresh_ = false;
  Calibration c = known;
  bool changed = false;
  const auto floor_of = [](double rate, std::uint32_t most) {
    const double floor = std::floor(rate / kFloorMargin);
    return static_cast<std::uint32_t>(std::clamp(floor, 1.0, static_cast<double>(most)));
  };
  if (!c.prefill_floor_tok_s) {
    if (const auto rate = Median(prefill_rates_)) {
      c.prefill_floor_tok_s = floor_of(*rate, config::kMaxPrefillFloor);
      changed = true;
    }
  }
  if (!c.decode_floor_tok_s) {
    if (const auto rate = Median(decode_rates_)) {
      c.decode_floor_tok_s = floor_of(*rate, config::kMaxDecodeFloor);
      changed = true;
    }
  }
  if (!c.recompute_ms_per_token && recompute_.size() >= kWholePrefills) {
    // The slowest a token: prefill slows with depth, and the longest of
    // the prefills measured is the least unlike a long conversation's.
    const double cost = std::ranges::max(recompute_);
    if (cost > 0 && cost <= 1e6) {
      c.recompute_ms_per_token = cost;
      changed = true;
    }
  }
  for (std::size_t w = 0; w < c.wave_costs.size(); ++w) {
    // This service's own measurement (kSamples of each form) replaces a
    // recorded cost it differs from by more than kRecordedDrift.
    if (const auto recorded = c.wave_costs[w];
        recorded && measured_[w] &&
        std::abs(settled_[w] - *recorded) > kRecordedDrift * *recorded) {
      c.wave_costs[w] = settled_[w];
      changed = true;
      continue;
    }
    if (c.wave_costs[w]) {
      continue;
    }
    if (settled_[w] > 0 && !bounded_[w]) {
      c.wave_costs[w] = settled_[w];
      changed = true;
      continue;
    }
    // The medians of kSamples of each form, or of the few a width a
    // service sees only in its replies' tails (kFewSamples each: DeepSeek
    // V4 C4's widths 2 and 3 otherwise had no cost in any service and
    // speculated there blind, SpeedPolicy-1 r7); a later service's
    // kSamples replace it where they differ (above).
    const auto verify = verify_waves_[w].size() >= kSamples ? Median(verify_waves_[w])
                                                            : FewMedian(verify_waves_[w]);
    const auto plain =
        plain_waves_[w].size() >= kSamples ? Median(plain_waves_[w]) : FewMedian(plain_waves_[w]);
    // A few samples record only when each form's agree within kFewSpread
    // (a recorded width is not explored again, so a noisy few would hold).
    const auto agree = [](const std::vector<double>& waves) {
      if (waves.size() >= kSamples) return true;
      const auto [least, most] = std::ranges::minmax(waves);
      return least > 0 && most <= kFewSpread * least;
    };
    if (verify && plain && verify_waves_[w].size() >= kFewSamples &&
        plain_waves_[w].size() >= kFewSamples && agree(verify_waves_[w]) &&
        agree(plain_waves_[w]) && *plain > 0 && *verify / *plain <= 1000) {
      c.wave_costs[w] = *verify / *plain;
      changed = true;
    }
  }
  for (std::size_t w = 0; w < c.probe_charges.size(); ++w) {
    // The service's own full measurement, where the record has none or one
    // more than kRecordedDrift away (within the key's range).
    const auto own_charge = charges_[w];
    if (!own_charge) continue;
    const double charge = std::min(*own_charge, kMostProbeCharge);
    if (const auto recorded = c.probe_charges[w];
        !recorded || std::abs(charge - *recorded) > kRecordedDrift * *recorded) {
      c.probe_charges[w] = charge;
      changed = true;
    }
  }
  // A service's starting averages and plain wave times: its own latest,
  // where the record has none or one more than kSeedDrift away (they
  // follow the workload and context, so a finer drift would rewrite the
  // record at every idle).
  const auto seed = [&](auto& recorded, const auto& own, double most) {
    for (std::size_t w = 0; w < recorded.size(); ++w) {
      if (!own[w]) continue;
      const double value = std::min(*own[w], most);
      if (!recorded[w] || std::abs(value - *recorded[w]) > kSeedDrift * *recorded[w]) {
        recorded[w] = value;
        changed = true;
      }
    }
  };
  seed(c.wave_kept, kept_, 1000.0);
  seed(c.plain_wave_ms, plain_ms_, 100000.0);
  if (!c.depth_cost_ratio) {
    const auto three = Median(depth3_);
    const auto two = Median(depth2_);
    if (three && two && *two > 0 && *three / *two <= 100) {
      c.depth_cost_ratio = *three / *two;
      changed = true;
    }
  }
  if (!changed) {
    return std::nullopt;
  }
  return c;
}

execution::AdaptiveWaveMode::Mode WaveCostExploration::Choose(
    execution::AdaptiveWaveMode::Mode selected, std::uint32_t width, bool sampled,
    const ModelSettings& settings, const Calibration& known) {
  if (sampled || settings.wave_form.value != config::WaveForm::kAuto || width < 1 ||
      width > execution::AdaptiveWaveMode::kMaxWidth) {
    return selected;
  }
  // On exact-verify-qualified GGUF models (Gemma 3/4), rows == 1 (kPlain) runs
  // Split-K FlashDecoding whereas rows == 2..8 (kSpeculative) runs Tensor-Core
  // MMA; keep C=1 greedy speculative waves uniform for C=1 greedy_ok while
  // allowing initial kPlain calibration at width >= 2.
  if (settings.exact_verify_qualified && width == 1 && selected == Mode::kSpeculative) {
    return selected;
  }
  const std::size_t cost = width - 1;
  return Choose(selected, width,
                cost >= settings.wave_costs_override_count && cost < known.wave_costs.size() &&
                    !known.wave_costs[cost]);
}

execution::AdaptiveWaveMode::Mode WaveCostExploration::Choose(
    execution::AdaptiveWaveMode::Mode selected, std::uint32_t width, bool unmeasured) {
  if (!unmeasured || width < 1 || width > execution::AdaptiveWaveMode::kMaxWidth ||
      settled_[width] || explored_[width] >= kMostWaves ||
      (timed_spec_[width] >= CalibrationSamples::kSamples &&
       timed_plain_[width] >= CalibrationSamples::kSamples)) {
    return selected;
  }
  // The policy's form at the width's first exploration leads (speculation
  // where no width has decided; a reply tail's plain where its wave's width
  // chose plain, AdaptiveWaveMode::Choose) until it has a few timed waves:
  // a clear win settles from speculation's and a narrower width's plain
  // waves (SettleWave) without any plain wave here, and waves that planned
  // or captured a graph (untimed) do not use up a run. Runs of the other
  // form then come first.
  if (explored_[width]++ == 0) lead_plain_[width] = selected == Mode::kPlain;
  const bool lead_plain = lead_plain_[width];
  if ((lead_plain ? timed_plain_ : timed_spec_)[width] < CalibrationSamples::kFewSamples)
    return lead_plain ? Mode::kPlain : Mode::kSpeculative;
  const bool spec_done = timed_spec_[width] >= CalibrationSamples::kSamples;
  const bool plain_done = timed_plain_[width] >= CalibrationSamples::kSamples;
  const bool spec_turn = (alternated_[width] / kRun) % 2 == (lead_plain ? 0U : 1U);
  ++alternated_[width];
  return (spec_turn && !spec_done) || plain_done ? Mode::kSpeculative : Mode::kPlain;
}

void WaveCostExploration::Ran(std::uint32_t width, execution::AdaptiveWaveMode::Mode mode,
                              bool timed) {
  if (width < 1 || width > execution::AdaptiveWaveMode::kMaxWidth) return;
  after_plain_[width] = mode == Mode::kPlain;
  if (timed) ++(mode == Mode::kPlain ? timed_plain_ : timed_spec_)[width];
}

}  // namespace llmp::runtime
