// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "chat/fim.h"

#include <string>
#include <string_view>

namespace llmp::chat {
namespace {

bool HasToken(const tokenizer::Tokenizer& tokenizer, std::string_view text) {
  const auto id = tokenizer.Find(text);
  if (!id.has_value()) return false;
  const auto kind = tokenizer.Kind(*id);
  return kind == tokenizer::TokenKind::kControl || kind == tokenizer::TokenKind::kUserDefined;
}

}  // namespace

std::string_view FimFamilyName(FimFamily family) {
  switch (family) {
    case FimFamily::kQwen:
      return "qwen";
    case FimFamily::kGemma:
      return "gemma";
    case FimFamily::kDeepSeek:
      return "deepseek";
    case FimFamily::kMistral:
      return "mistral";
    case FimFamily::kStarCoder:
      return "starcoder";
    case FimFamily::kCodeLlama:
      return "codellama";
  }
  return "unknown";
}

std::optional<FimTokens> DetectFimTokens(const tokenizer::Tokenizer& tokenizer) {
  // 1. Qwen / Gemma (<|fim_prefix|>, <|fim_suffix|>, <|fim_middle|>).
  if (HasToken(tokenizer, "<|fim_prefix|>") && HasToken(tokenizer, "<|fim_suffix|>") &&
      HasToken(tokenizer, "<|fim_middle|>")) {
    FimTokens out{
        .family = FimFamily::kQwen,
        .prefix = "<|fim_prefix|>",
        .suffix = "<|fim_suffix|>",
        .middle = "<|fim_middle|>",
        .file_sep = std::nullopt,
        .suffix_first = false,
    };
    if (HasToken(tokenizer, "<|file_sep|>")) {
      out.file_sep = "<|file_sep|>";
    } else if (HasToken(tokenizer, "<|file_separator|>")) {
      out.family = FimFamily::kGemma;
      out.file_sep = "<|file_separator|>";
    }
    return out;
  }

  // 2. DeepSeek (<｜fim▁begin｜>, <｜fim▁hole｜>, <｜fim▁end｜>).
  constexpr std::string_view kDeepSeekPrefix =
      "<\xef\xbd\x9c"
      "fim\xe2\x96\x81"
      "begin\xef\xbd\x9c>";
  constexpr std::string_view kDeepSeekSuffix =
      "<\xef\xbd\x9c"
      "fim\xe2\x96\x81"
      "hole\xef\xbd\x9c>";
  constexpr std::string_view kDeepSeekMiddle =
      "<\xef\xbd\x9c"
      "fim\xe2\x96\x81"
      "end\xef\xbd\x9c>";
  if (HasToken(tokenizer, kDeepSeekPrefix) && HasToken(tokenizer, kDeepSeekSuffix) &&
      HasToken(tokenizer, kDeepSeekMiddle)) {
    return FimTokens{
        .family = FimFamily::kDeepSeek,
        .prefix = std::string(kDeepSeekPrefix),
        .suffix = std::string(kDeepSeekSuffix),
        .middle = std::string(kDeepSeekMiddle),
        .file_sep = std::nullopt,
        .suffix_first = false,
    };
  }

  // 3. Mistral / Codestral ([SUFFIX], [PREFIX]; suffix-first, no middle token).
  if (HasToken(tokenizer, "[PREFIX]") && HasToken(tokenizer, "[SUFFIX]")) {
    return FimTokens{
        .family = FimFamily::kMistral,
        .prefix = "[PREFIX]",
        .suffix = "[SUFFIX]",
        .middle = {},
        .file_sep = std::nullopt,
        .suffix_first = true,
    };
  }

  // 4. StarCoder / StarCoder2 (<fim_prefix>, <fim_suffix>, <fim_middle>).
  if (HasToken(tokenizer, "<fim_prefix>") && HasToken(tokenizer, "<fim_suffix>") &&
      HasToken(tokenizer, "<fim_middle>")) {
    FimTokens out{
        .family = FimFamily::kStarCoder,
        .prefix = "<fim_prefix>",
        .suffix = "<fim_suffix>",
        .middle = "<fim_middle>",
        .file_sep = std::nullopt,
        .suffix_first = false,
    };
    if (HasToken(tokenizer, "<file_sep>")) {
      out.file_sep = "<file_sep>";
    }
    return out;
  }

  // 5. CodeLlama (<PRE>, <SUF>, <MID> or SentencePiece ▁<PRE>, ▁<SUF>, ▁<MID>).
  if (HasToken(tokenizer, "<PRE>") && HasToken(tokenizer, "<SUF>") &&
      HasToken(tokenizer, "<MID>")) {
    return FimTokens{
        .family = FimFamily::kCodeLlama,
        .prefix = "<PRE>",
        .suffix = "<SUF>",
        .middle = "<MID>",
        .file_sep = std::nullopt,
        .suffix_first = false,
    };
  }
  constexpr std::string_view kSpPre = "\xe2\x96\x81<PRE>";
  constexpr std::string_view kSpSuf = "\xe2\x96\x81<SUF>";
  constexpr std::string_view kSpMid = "\xe2\x96\x81<MID>";
  if (HasToken(tokenizer, kSpPre) && HasToken(tokenizer, kSpSuf) && HasToken(tokenizer, kSpMid)) {
    return FimTokens{
        .family = FimFamily::kCodeLlama,
        .prefix = std::string(kSpPre),
        .suffix = std::string(kSpSuf),
        .middle = std::string(kSpMid),
        .file_sep = std::nullopt,
        .suffix_first = false,
    };
  }

  return std::nullopt;
}

FormattedFimPrompt FormatFimPromptMarked(const FimTokens& tokens, std::string_view prefix,
                                         std::string_view suffix,
                                         std::span<const FimExtraFile> extra) {
  std::size_t reserve_bytes = tokens.prefix.size() + tokens.suffix.size() + tokens.middle.size() +
                              prefix.size() + suffix.size();
  for (const auto& f : extra) {
    reserve_bytes +=
        (tokens.file_sep ? tokens.file_sep->size() : 4U) + f.filename.size() + f.text.size() + 4U;
  }
  FormattedFimPrompt result;
  result.text.reserve(reserve_bytes);
  result.special_spans.reserve(extra.size() + 3U);
  const auto append_special = [&](std::string_view tok) {
    if (tok.empty()) return;
    result.special_spans.push_back(
        tokenizer::SpecialSpan{.offset = result.text.size(), .length = tok.size()});
    result.text += tok;
  };

  for (const auto& file : extra) {
    if (tokens.file_sep) {
      append_special(*tokens.file_sep);
      if (!file.filename.empty()) {
        result.text += file.filename;
        result.text += '\n';
      }
      result.text += file.text;
      if (!file.text.empty() && file.text.back() != '\n') {
        result.text += '\n';
      }
    } else {
      if (!file.filename.empty()) {
        result.text += "// ";
        result.text += file.filename;
        result.text += '\n';
      }
      result.text += file.text;
      if (!file.text.empty() && file.text.back() != '\n') {
        result.text += '\n';
      }
    }
  }

  if (tokens.suffix_first) {
    append_special(tokens.suffix);
    result.text += suffix;
    append_special(tokens.prefix);
    result.text += prefix;
  } else {
    append_special(tokens.prefix);
    result.text += prefix;
    append_special(tokens.suffix);
    result.text += suffix;
    append_special(tokens.middle);
  }
  return result;
}

std::string FormatFimPrompt(const FimTokens& tokens, std::string_view prefix,
                            std::string_view suffix, std::span<const FimExtraFile> extra) {
  return FormatFimPromptMarked(tokens, prefix, suffix, extra).text;
}

}  // namespace llmp::chat
