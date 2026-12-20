// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "import/sampling_defaults.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <variant>

#include "base/json.h"
#include "base/sha256.h"
#include "import/files.h"

namespace llmp::import {
namespace {
namespace json = base::json;
constexpr std::string_view kGeneration = "generation_config.json";
constexpr std::string_view kModelCard = "README.md";
constexpr std::uint64_t kMaxDocument = json::Limits{}.max_bytes;

std::unexpected<Error> Bad(std::string_view reason, Rule rule = Rule::kConfig) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}

std::optional<double> Real(const MetaValue* value) {
  if (!value) return std::nullopt;
  if (const auto* real = std::get_if<double>(value)) return *real;
  if (const auto* integer = std::get_if<std::int64_t>(value)) return static_cast<double>(*integer);
  return std::nullopt;
}
std::optional<std::int64_t> Integer(const MetaValue* value) {
  if (value)
    if (const auto* integer = std::get_if<std::int64_t>(value)) return *integer;
  return std::nullopt;
}

void Merge(spec::SamplingDefaults& out, std::optional<double> temperature,
           std::optional<double> top_p, std::optional<std::int64_t> top_k,
           std::optional<double> min_p) {
  if (temperature && std::isfinite(*temperature) && *temperature >= 0 && *temperature <= 2)
    out.temperature = temperature;
  if (top_p && std::isfinite(*top_p) && static_cast<float>(*top_p) > 0 && *top_p <= 1)
    out.top_p = top_p;
  if (top_k && *top_k >= 0 && *top_k <= std::numeric_limits<std::int32_t>::max()) out.top_k = top_k;
  if (min_p && std::isfinite(*min_p) && *min_p >= 0 && *min_p <= 1) out.min_p = min_p;
}
}  // namespace

ModelCardSampling ParseModelCardSamplingDefaults(std::string_view text) {
  ModelCardSampling card;
  const std::size_t n = text.size();
  std::size_t i = 0;

  enum class TargetKey : std::uint8_t {
    kTemperature,
    kTopP,
    kTopK,
    kMinP,
    kDoSample,
  };

  struct KeyMatch {
    TargetKey key;
    std::string_view name;
  };

  constexpr std::array<KeyMatch, 13> kMatches = {{
      {TargetKey::kTemperature, "temperature"},
      {TargetKey::kTopP, "top_p"},
      {TargetKey::kTopP, "top-p"},
      {TargetKey::kTopP, "top p"},
      {TargetKey::kTopK, "top_k"},
      {TargetKey::kTopK, "top-k"},
      {TargetKey::kTopK, "top k"},
      {TargetKey::kMinP, "min_p"},
      {TargetKey::kMinP, "min-p"},
      {TargetKey::kMinP, "min p"},
      {TargetKey::kDoSample, "do_sample"},
      {TargetKey::kDoSample, "do-sample"},
      {TargetKey::kDoSample, "do sample"},
  }};

  const auto equals_ci = [](std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t k = 0; k < a.size(); ++k) {
      if (std::tolower(static_cast<unsigned char>(a[k])) !=
          std::tolower(static_cast<unsigned char>(b[k])))
        return false;
    }
    return true;
  };

  bool conflict_temperature = false;
  bool conflict_top_p = false;
  bool conflict_top_k = false;
  bool conflict_min_p = false;
  bool conflict_do_sample = false;

  const auto record_real = [](std::optional<double>& slot, bool& conflict, double val) {
    if (conflict) return;
    if (!slot) {
      slot = val;
    } else if (std::abs(*slot - val) > 1e-9) {
      slot.reset();
      conflict = true;
    }
  };
  const auto record_int = [](std::optional<std::int64_t>& slot, bool& conflict, std::int64_t val) {
    if (conflict) return;
    if (!slot) {
      slot = val;
    } else if (*slot != val) {
      slot.reset();
      conflict = true;
    }
  };
  const auto record_bool = [](std::optional<bool>& slot, bool& conflict, bool val) {
    if (conflict) return;
    if (!slot) {
      slot = val;
    } else if (*slot != val) {
      slot.reset();
      conflict = true;
    }
  };

  while (i < n) {
    // Word start boundary check: previous char must not be alphanumeric, '_', or '-'
    if (i > 0) {
      const char prev = text[i - 1];
      if (std::isalnum(static_cast<unsigned char>(prev)) || prev == '_' || prev == '-') {
        ++i;
        continue;
      }
    }

    std::optional<TargetKey> matched_key;
    std::size_t matched_len = 0;
    for (const auto& m : kMatches) {
      if (i + m.name.size() <= n) {
        if (equals_ci(text.substr(i, m.name.size()), m.name)) {
          // Word end boundary check: char immediately following must not be alnum, '_', or '-'
          if (i + m.name.size() == n ||
              (!std::isalnum(static_cast<unsigned char>(text[i + m.name.size()])) &&
               text[i + m.name.size()] != '_' && text[i + m.name.size()] != '-')) {
            matched_key = m.key;
            matched_len = m.name.size();
            break;
          }
        }
      }
    }

    if (!matched_key) {
      ++i;
      continue;
    }

    std::size_t j = i + matched_len;

    // Scan forward on the same line to find separator (':', '=', or '|')
    bool found_sep = false;
    char sep = '\0';
    while (j < n && text[j] != '\n' && text[j] != '\r') {
      const char c = text[j];
      if (c == ':' || c == '=' || c == '|') {
        sep = c;
        found_sep = true;
        ++j;
        break;
      }
      if (c == '(') {
        while (j < n && text[j] != ')' && text[j] != '\n' && text[j] != '\r') {
          ++j;
        }
        if (j < n && text[j] == ')') {
          ++j;
        }
        continue;
      }
      if (c == ' ' || c == '\t' || c == '*' || c == '_' || c == '`' || c == '"' || c == '\'') {
        ++j;
        continue;
      }
      break;
    }

    if (!found_sep) {
      i += matched_len;
      continue;
    }

    // Skip whitespace, formatting, quotes, backticks, or extra '|' after separator
    while (j < n && (text[j] == ' ' || text[j] == '\t' || text[j] == '*' || text[j] == '_' ||
                     text[j] == '`' || text[j] == '"' || text[j] == '\'' ||
                     (sep == '|' && text[j] == '|'))) {
      ++j;
    }

    if (j >= n || text[j] == '\n' || text[j] == '\r') {
      i = j;
      continue;
    }

    if (*matched_key == TargetKey::kDoSample) {
      if (j + 4 <= n && equals_ci(text.substr(j, 4), "true")) {
        if (j + 4 == n || !std::isalnum(static_cast<unsigned char>(text[j + 4]))) {
          record_bool(card.do_sample, conflict_do_sample, true);
          j += 4;
        }
      } else if (j + 5 <= n && equals_ci(text.substr(j, 5), "false")) {
        if (j + 5 == n || !std::isalnum(static_cast<unsigned char>(text[j + 5]))) {
          record_bool(card.do_sample, conflict_do_sample, false);
          j += 5;
        }
      } else if (text[j] == '0' &&
                 (j + 1 == n || !std::isalnum(static_cast<unsigned char>(text[j + 1])))) {
        record_bool(card.do_sample, conflict_do_sample, false);
        ++j;
      } else if (text[j] == '1' &&
                 (j + 1 == n || !std::isalnum(static_cast<unsigned char>(text[j + 1])))) {
        record_bool(card.do_sample, conflict_do_sample, true);
        ++j;
      }
    } else if (*matched_key == TargetKey::kTopK) {
      std::int64_t v = 0;
      const char* first = text.data() + j;
      const char* last = text.data() + n;
      const auto [ptr, ec] = std::from_chars(first, last, v);
      if (ec == std::errc{} && ptr != first) {
        if (ptr == last || (*ptr != '.' && !std::isalnum(static_cast<unsigned char>(*ptr)))) {
          if (v >= 0 && v <= std::numeric_limits<std::int32_t>::max()) {
            record_int(card.top_k, conflict_top_k, v);
          }
          j += static_cast<std::size_t>(ptr - first);
        }
      }
    } else {
      double v = 0.0;
      const char* first = text.data() + j;
      const char* last = text.data() + n;
      const auto [ptr, ec] = std::from_chars(first, last, v);
      if (ec == std::errc{} && ptr != first) {
        if (ptr == last || (!std::isalnum(static_cast<unsigned char>(*ptr)) && *ptr != '.')) {
          if (*matched_key == TargetKey::kTemperature) {
            if (std::isfinite(v) && v >= 0.0 && v <= 2.0) {
              record_real(card.temperature, conflict_temperature, v);
            }
          } else if (*matched_key == TargetKey::kTopP) {
            if (std::isfinite(v) && static_cast<float>(v) > 0.0f && v <= 1.0) {
              record_real(card.top_p, conflict_top_p, v);
            }
          } else if (*matched_key == TargetKey::kMinP) {
            if (std::isfinite(v) && v >= 0.0 && v <= 1.0) {
              record_real(card.min_p, conflict_min_p, v);
            }
          }
          j += static_cast<std::size_t>(ptr - first);
        }
      }
    }

    i = std::max(i + matched_len, j);
  }

  return card;
}

std::expected<SamplingDefaultsCost, Error> SamplingDefaultsBound(const Checkpoint& source) {
  SamplingDefaultsCost cost;
  if (source.container == "gguf") return cost;
  bool found_gen = false;
  bool found_readme = false;
  for (const auto& file : source.files) {
    if (file.name == kGeneration) {
      if (found_gen) return Bad("duplicate generation_config.json source");
      found_gen = true;
    } else if (file.name == kModelCard) {
      if (found_readme) return Bad("duplicate README.md source");
      found_readme = true;
    } else {
      continue;
    }
    if (file.bytes > kMaxDocument)
      return Bad(file.name == kGeneration ? "generation_config.json exceeds the JSON document bound"
                                          : "README.md exceeds the document bound",
                 Rule::kBounds);
    cost.metadata_bytes += 65536 + (file.bytes * 128);
    cost.work_units += 4096 + (file.bytes * 128);
  }
  return cost;
}

std::expected<spec::SamplingDefaults, Error> ReadSamplingDefaults(Checkpoint& source,
                                                                  SamplingDefaultsCost prepaid,
                                                                  std::string_view nested_prefix,
                                                                  SamplingDefaultsOptions options) {
  const auto cost = SamplingDefaultsBound(source);
  if (!cost) return std::unexpected(cost.error());
  if (prepaid.metadata_bytes < cost->metadata_bytes || prepaid.work_units < cost->work_units)
    return Bad("sampling defaults parsing is not prepaid", Rule::kBounds);
  spec::SamplingDefaults out;
  if (source.container == "gguf") {
    Merge(out, Real(source.FindValue("general.sampling.temp")),
          Real(source.FindValue("general.sampling.top_p")),
          Integer(source.FindValue("general.sampling.top_k")),
          Real(source.FindValue("general.sampling.min_p")));
    return out;
  }
  Merge(out, Real(source.FindValue("temperature")), Real(source.FindValue("top_p")),
        Integer(source.FindValue("top_k")), Real(source.FindValue("min_p")));
  std::optional<bool> sample;
  if (const auto* value = source.FindValue("do_sample"))
    if (const auto* flag = std::get_if<bool>(value)) sample = *flag;
  // Decoder defaults fill unset outer defaults. The mapping supplies its
  // container nesting prefix; no architecture is named in this reader.
  if (!nested_prefix.empty()) {
    if (nested_prefix.size() > spec::kMaxText || !nested_prefix.ends_with('.'))
      return Bad("sampling defaults have an invalid nesting prefix", Rule::kBounds);
    const auto nested_value = [&](std::string_view key) {
      std::array<char, spec::kMaxText + 32> text{};
      auto* end = std::ranges::copy(nested_prefix, text.begin()).out;
      end = std::ranges::copy(key, end).out;
      return source.FindValue({text.data(), static_cast<std::size_t>(end - text.begin())});
    };
    spec::SamplingDefaults nested;
    Merge(nested, Real(nested_value("temperature")), Real(nested_value("top_p")),
          Integer(nested_value("top_k")), Real(nested_value("min_p")));
    if (!out.temperature) out.temperature = nested.temperature;
    if (!out.top_p) out.top_p = nested.top_p;
    if (!out.top_k) out.top_k = nested.top_k;
    if (!out.min_p) out.min_p = nested.min_p;
    if (!sample)
      if (const auto* value = nested_value("do_sample"))
        if (const auto* flag = std::get_if<bool>(value)) sample = *flag;
  }
  bool has_generation = false;
  for (std::size_t i = 0; i < source.files.size(); ++i) {
    auto& file = source.files[i];
    if (file.name != kGeneration) continue;
    has_generation = true;
    auto opened = OpenCheckpointFile(file.path, i);
    if (!opened) return std::unexpected(opened.error());
    if (opened->device != file.device || opened->inode != file.inode || opened->bytes != file.bytes)
      return Bad("generation_config.json changed identity or size after reading", Rule::kIo);
    auto text = ReadDocument(*opened, kMaxDocument, i);
    if (!text) return std::unexpected(text.error());
    if (file.parsed.bytes > file.bytes ||
        (file.parsed.bytes != 0 &&
         base::Sha256().Update(std::string_view(*text).substr(0, file.parsed.bytes)).Finish() !=
             file.parsed.sha256))
      return Bad("generation_config.json changed after reading", Rule::kIo);
    auto doc = json::Parse(*text);
    if (!doc || !doc->root().is_object()) return Bad("generation_config.json is not a JSON object");
    const auto root = doc->root();
    const auto real = [&](std::string_view key) -> std::optional<double> {
      const auto value = root.find(key);
      return value && value->is_number() ? value->float64() : std::nullopt;
    };
    std::optional<std::int64_t> top_k;
    if (const auto value = root.find("top_k"); value && value->is_integer()) top_k = value->int64();
    Merge(out, real("temperature"), real("top_p"), top_k, real("min_p"));
    if (const auto value = root.find("do_sample"); value && value->is_bool())
      sample = value->boolean();
    file.parsed = {file.bytes, base::Sha256().Update(*text).Finish()};
  }
  if (options.allow_model_card_fallback && !has_generation && !out.temperature && !out.top_p &&
      !out.top_k && !out.min_p && !sample) {
    for (std::size_t i = 0; i < source.files.size(); ++i) {
      auto& file = source.files[i];
      if (file.name != kModelCard) continue;
      auto opened = OpenCheckpointFile(file.path, i);
      if (!opened) return std::unexpected(opened.error());
      if (opened->device != file.device || opened->inode != file.inode ||
          opened->bytes != file.bytes)
        return Bad("README.md changed identity or size after reading", Rule::kIo);
      auto text = ReadDocument(*opened, kMaxDocument, i);
      if (!text) return std::unexpected(text.error());
      if (file.parsed.bytes > file.bytes ||
          (file.parsed.bytes != 0 &&
           base::Sha256().Update(std::string_view(*text).substr(0, file.parsed.bytes)).Finish() !=
               file.parsed.sha256))
        return Bad("README.md changed after reading", Rule::kIo);
      const auto card = ParseModelCardSamplingDefaults(*text);
      Merge(out, card.temperature, card.top_p, card.top_k, card.min_p);
      if (card.do_sample && !*card.do_sample) out.temperature = 0.0;
      file.parsed = {file.bytes, base::Sha256().Update(*text).Finish()};
      break;
    }
  }
  if (sample && !*sample) out.temperature = 0.0;
  return out;
}
}  // namespace llmp::import
