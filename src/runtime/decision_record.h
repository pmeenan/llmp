// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A Jev/SystemOne decision request as a decision model's record (D-101):
// upstream joint_schema_model.py's encode_record and question_options over a
// decision mapping's template (spec/decision.h), tokenized as upstream's
// `tokenizer(text, add_special_tokens=False)` does (control tokens in the
// text parsed), with each question's instruction span and each option's
// semantics span; and the per-option probabilities back as the SystemOne
// response body upstream's systemone() writes (and TypeSafe's OpenAPI
// 0.2.0 SystemOneResponse describes).
#ifndef LLMP_RUNTIME_DECISION_RECORD_H_
#define LLMP_RUNTIME_DECISION_RECORD_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "components/decision_head.h"
#include "runtime/api.h"
#include "spec/decision.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {

struct DecisionRecord {
  std::vector<std::int32_t> tokens;
  // Each question in the request's order, its options in the model's
  // order (noul: true, false; choice: by key; score: by level).
  std::vector<components::DecisionQuestion> spans;
  std::vector<std::vector<std::string>> option_ids;
  // Its images' rows (slice P1c): image i's rows start at media_first[i]
  // and are media_rows[i] long (the encoder's rows, which replace the
  // placeholder tokens there; each a copy of the template's media_begin
  // token, as the chat route's media rows are).
  std::vector<std::uint32_t> media_first, media_rows;
};

// json.dumps(value, ensure_ascii=False, separators=(",", ":"),
// sort_keys=True), upstream's render() of a JSON value.
std::string RenderPythonJson(base::json::Value value);

// One question's options in the model's order (upstream's
// question_options: noul true then false, choice by key, score by level),
// each with its description as a JSON fragment (none: named alone).
// Refused (400) for a choice or score without criteria.
using DecisionOption = std::pair<std::string, std::optional<std::string>>;
std::expected<std::vector<DecisionOption>, api::Error> DecisionOptions(
    const spec::DecisionTemplate& form, const api::SystemOneQuestion& question);

// The record; refused (400) for a record whose fixed parts exceed
// `max_length` tokens (the state is cut to what fits, as upstream does).
// `image_rows`: each of the request's images' encoder rows, in order (its
// fit's), which upstream counts among the fixed parts; refused when the
// template takes no images.
// `audio_rows`: each of the request's audio clips' window-span row counts,
// in order; refused when the template takes no audio.
std::expected<DecisionRecord, api::Error> EncodeDecisionRecord(
    const tokenizer::Tokenizer& tokenizer, const spec::DecisionTemplate& form,
    const api::SystemOneRequest& request, std::uint32_t max_length,
    std::span<const std::uint32_t> image_rows = {},
    std::span<const std::vector<std::uint32_t>> audio_rows = {});

// The answers of every question from its options' logits (the record's
// order): each question's softmax; noul P(true); choice the argmax and
// every option's probability; score the expected level (levels from 0,
// upstream's legend keys) and every level's. Confidence follows TypeSafe's
// published formulas (upstream reports the top probability instead).
api::SystemOneResult DecisionAnswers(const api::SystemOneRequest& request,
                                     const DecisionRecord& record, std::span<const double> logits);

// The SystemOne response body: {"model", "answers": {id: answer}, "usage":
// {"input_tokens", "output_tokens"}}.
std::string DecisionJson(std::string_view model, const api::SystemOneRequest& request,
                         const api::SystemOneResult& result);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_DECISION_RECORD_H_
