// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_IMPORT_SAMPLING_DEFAULTS_H_
#define LLMP_IMPORT_SAMPLING_DEFAULTS_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>

#include "import/checkpoint.h"
#include "spec/spec.h"

namespace llmp::import {
struct SamplingDefaultsCost {
  std::uint64_t metadata_bytes = 0, work_units = 0;
};

// NOLINTBEGIN(readability-redundant-member-init)
struct ModelCardSampling {
  std::optional<double> temperature{};
  std::optional<double> top_p{};
  std::optional<std::int64_t> top_k{};
  std::optional<double> min_p{};
  std::optional<bool> do_sample{};
  constexpr bool empty() const { return !temperature && !top_p && !top_k && !min_p && !do_sample; }
};
// NOLINTEND(readability-redundant-member-init)

// Deterministic, non-regex, locale-independent parser for sampling defaults
// in a checkpoint's README.md (YAML frontmatter, bullet lists, Markdown
// tables, or inline `key=value` / `key: value` pairs).
ModelCardSampling ParseModelCardSamplingDefaults(std::string_view text);

// Explicit importer policy for sampling-default extraction (M3.5 review #17):
// `generation_config.json` and `config.json` are authoritative; `README.md`
// model-card scraping is an explicit, deterministic fallback only when neither
// structured config supplies sampling defaults.
struct SamplingDefaultsOptions {
  bool allow_model_card_fallback = true;
};

// Bounds the simultaneous document, JSON arena and parser temporaries before
// allocation. Generation defaults are independent of model architecture.
std::expected<SamplingDefaultsCost, Error> SamplingDefaultsBound(const Checkpoint& source);
// Rechecks the retained document's identity and parsed receipt, and records
// every interpreted byte for publication authentication. Invalid individual
// defaults are absent, as in runtime settings; malformed JSON is refused.
std::expected<spec::SamplingDefaults, Error> ReadSamplingDefaults(
    Checkpoint& source, SamplingDefaultsCost prepaid, std::string_view nested_prefix = {},
    SamplingDefaultsOptions options = {});
}  // namespace llmp::import
#endif  // LLMP_IMPORT_SAMPLING_DEFAULTS_H_
