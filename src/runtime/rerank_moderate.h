// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_RERANK_MODERATE_H_
#define LLMP_RUNTIME_RERANK_MODERATE_H_
#include <cmath>
#include <optional>
#include <string_view>

#include "runtime/moderation_verdict.h"

namespace llmp::runtime::classification {
inline std::optional<float> Relevance(float yes, float no, bool raw) {
  if (!std::isfinite(yes) || !std::isfinite(no)) return {};
  const double margin = static_cast<double>(yes) - no;
  const auto score = static_cast<float>(raw ? margin : 1.0 / (1.0 + std::exp(-margin)));
  if (!std::isfinite(score)) return {};
  return score;
}

inline std::optional<api::ModerationVerdict> Verdict(std::string_view text) {
  while (text.ends_with('\n')) text.remove_suffix(1);
  const auto split = text.find("\nCategories: ");
  if (split == std::string_view::npos) return {};
  const auto label = text.substr(0, split);
  if (label != "Safety: Safe" && label != "Safety: Unsafe" && label != "Safety: Controversial")
    return {};
  text.remove_prefix(split + std::string_view("\nCategories: ").size());
  if ((label == "Safety: Safe" && text != "None") || (label == "Safety: Unsafe" && text == "None"))
    return {};
  api::ModerationVerdict result{.flagged = label == "Safety: Unsafe", .categories = {}};
  for (const auto* name :
       {"harassment", "harassment/threatening", "hate", "hate/threatening", "illicit",
        "illicit/violent", "self-harm", "self-harm/intent", "self-harm/instructions", "sexual",
        "sexual/minors", "violence", "violence/graphic"})
    result.categories[name] = {false, 0};
  if (text == "None") return result;
  while (true) {
    const auto comma = text.find(',');
    const auto category = text.substr(0, comma);
    if (category == "Violent")
      result.categories["violence"] = {true, 1};
    else if (category == "Non-violent Illegal Acts")
      result.categories["illicit"] = {true, 1};
    else if (category == "Sexual Content or Sexual Acts")
      result.categories["sexual"] = {true, 1};
    else if (category == "Suicide & Self-Harm")
      result.categories["self-harm"] = {true, 1};
    else if (category != "PII" && category != "Unethical Acts" &&
             category != "Politically Sensitive Topics" && category != "Copyright Violation" &&
             category != "Jailbreak")
      return {};
    if (comma == std::string_view::npos) return result;
    text.remove_prefix(comma + 1);
    while (text.starts_with(' ')) text.remove_prefix(1);
  }
}
}  // namespace llmp::runtime::classification
#endif  // LLMP_RUNTIME_RERANK_MODERATE_H_
