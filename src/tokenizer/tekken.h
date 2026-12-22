// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Mistral Tekken tokenizer reader (format v15 / n4-v6). Untrusted JSON input
// (base/json.h limits apply); produces a TokenizerSpec plus image and
// model_settings_builder metadata without requiring tokenizer.json or a Jinja
// chat template.
//
// Layout of tekken.json v15:
//   - config: { version: "v15", pattern, num_vocab_tokens,
//               default_vocab_size, default_num_special_tokens }
//   - special_tokens: dense ranks [0, default_num_special_tokens) with
//     `token_str` and `is_control`; all special tokens map to
//     TokenKind::kControl (even when `is_control` is false in JSON, as with
//     [THINK]=34 and [/THINK]=35 on NemoChonk) so literal user text cannot
//     inject control token IDs.
//   - vocab: dense ranks [0, num_vocab_tokens - default_num_special_tokens)
//     with base64 `token_bytes`; assigned token IDs `default_num_special_tokens + rank`
//     and converted to byte-level BPE via BuildRankedByteBpe.
//   - image (optional): { image_patch_size, max_image_size, spatial_merge_size }.
//   - model_settings_builder (optional): { reasoning_effort, json_schema }.

#ifndef LLMP_TOKENIZER_TEKKEN_H_
#define LLMP_TOKENIZER_TEKKEN_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/error.h"
#include "tokenizer/tokenizer.h"

namespace llmp::tokenizer {

struct TekkenImageConfig {
  std::uint32_t patch_size = 0;
  std::uint32_t max_image_size = 0;
  std::uint32_t spatial_merge_size = 0;
  bool operator==(const TekkenImageConfig&) const = default;
};

struct TekkenModelSettings {
  std::string default_reasoning_effort;
  bool reasoning_effort_accepts_none = false;
  std::vector<std::string> reasoning_efforts;
  bool has_json_schema = false;
  bool json_schema_accepts_none = false;

  bool AllowsReasoningEffort(std::string_view effort) const noexcept;
  bool operator==(const TekkenModelSettings&) const = default;
};

struct TekkenAssets {
  TokenizerSpec spec;
  std::string version;
  std::optional<TekkenImageConfig> image;
  std::optional<TekkenModelSettings> model_settings;
};

// Reads and validates a Tekken v15 JSON document.
std::expected<TekkenAssets, Error> ReadTekkenTokenizer(std::string_view text);

// Reads only the metadata (version, image config, model_settings_builder) from
// a Tekken v15 JSON document without reconstructing the BPE merge table.
std::expected<TekkenAssets, Error> ReadTekkenMetadata(std::string_view text);

}  // namespace llmp::tokenizer

#endif  // LLMP_TOKENIZER_TEKKEN_H_
