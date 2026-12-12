// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fill-in-the-middle (FIM) tokenizer token detection and prompt formatting
// (D-101; docs/client-api-baseline.md).
//
// Inspects a model's vocabulary for standard FIM special-token families
// (Qwen, Gemma/CodeGemma, DeepSeek, Mistral/Codestral, StarCoder, CodeLlama).
// Models whose tokenizers carry no FIM tokens return std::nullopt so the API
// layer refuses honestly with 400 (`unsupported_fim`).

#ifndef LLMP_CHAT_FIM_H_
#define LLMP_CHAT_FIM_H_

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace llmp::chat {

enum class FimFamily : std::uint8_t {
  kQwen,
  kGemma,
  kDeepSeek,
  kMistral,
  kStarCoder,
  kCodeLlama,
};

struct FimTokens {
  FimFamily family = FimFamily::kQwen;
  std::string prefix;
  std::string suffix;
  std::string middle;  // empty for suffix-first families without a middle token (Mistral)
  std::optional<std::string> file_sep;
  bool suffix_first = false;
};

struct FimExtraFile {
  std::string filename;
  std::string text;
};

std::string_view FimFamilyName(FimFamily family);

// Detects the model tokenizer's FIM token family from its vocabulary.
// Returns std::nullopt when no supported FIM token tuple is present.
std::optional<FimTokens> DetectFimTokens(const tokenizer::Tokenizer& tokenizer);

struct FormattedFimPrompt {
  std::string text;
  // Byte spans of the structural FIM special tokens in `text`, in ascending
  // order, for `tokenizer::Tokenizer::EncodeMarked` so control-token strings
  // inside untrusted user code (prefix, suffix, extra files) stay literal text.
  std::vector<tokenizer::SpecialSpan> special_spans;
};

// Formats a FIM prompt string and records the byte spans of its structural FIM
// tokens for safe marked tokenization.
FormattedFimPrompt FormatFimPromptMarked(const FimTokens& tokens, std::string_view prefix,
                                         std::string_view suffix,
                                         std::span<const FimExtraFile> extra = {});

// Formats a FIM prompt string using the detected tokens, optional extra
// repository/context files (llama.cpp `/infill` `input_extra`), prefix, and
// suffix.
std::string FormatFimPrompt(const FimTokens& tokens, std::string_view prefix,
                            std::string_view suffix, std::span<const FimExtraFile> extra = {});

}  // namespace llmp::chat

#endif  // LLMP_CHAT_FIM_H_
