// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The decision kind's head ports (PipelineKind::kDecision; D-101): what a
// joint schema decision head's typed stage takes per request beside its
// primary input (the backbone's final-norm rows through a tap), in slot
// order. A decision mapping's head (spec/mappings/clef.h) links its
// components to them; components/decision_head.h makes them from a record's
// spans.
#ifndef LLMP_SPEC_DECISION_H_
#define LLMP_SPEC_DECISION_H_

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "base/json.h"

namespace llmp::spec {

// T: the rows, Q: questions, O: options (question by question, in order),
// L: the option tokens, S = Q + O + 1; each a geometry's (at least the
// record's: padding rows, questions, options and tokens are masked or
// weighted zero, so the record's logits do not depend on it).
enum class DecisionPort : std::uint16_t {
  kPool = 0,     // F32 [T, S]: each question's, then each option's span mean, then the last row
  kLexicalIds,   // I32 [L]: every option's tokens
  kLexicalPool,  // F32 [L, O]: each option's mean over its tokens
  kOptionField,  // I32 [O]: each option's question
  kFieldType,    // I32 [Q]: each question's type (noul 0, choice 1, score 2)
  kRowMask,      // F32 [T]: 0 for a row of the record, -inf for padding
  kFieldMask,    // F32 [Q]: 0 for a question of the record, -inf for padding
  kSummaryMask,  // F32 [O, Q]: 0 where option o is field q's, -inf elsewhere
  kCount,
};

// A decision model's record prompt (upstream's encode_record): the fixed
// texts around the state and each field, which the runtime's record
// encoder (runtime/decision_record.h) fills. A decision mapping's data.
struct DecisionTemplate {
  std::string_view prefix;        // before the state (the system turn and the user's STATE:)
  std::string_view schema;        // after the state, before the first field
  std::string_view field;         // "\nFIELD {index}\nID: {id}\nTYPE: {type}\nINSTRUCTION: " parts:
  std::string_view field_id;      //   after the index
  std::string_view field_type;    //   after the ID
  std::string_view instruction;   //   after the type
  std::string_view options;       // after the instruction
  std::string_view option;        // "OPTION " before an option's index
  std::string_view option_colon;  // after the index
  std::string_view option_end;    // after an option's semantics
  std::string_view field_end;     // after a field's options
  std::string_view suffix;        // after the schema
  // A record's images (upstream's IMAGE_PLACEHOLDER * n + "\n", its
  // processor expanding each placeholder to the image's rows): after the
  // prefix, before the state, each image's rows between media_begin and
  // media_end, then media_after once (or after each image when
  // media_after_each is true, as in Clef-Omni's IMAGE_PLACEHOLDER). Empty
  // media_begin: the record takes no images. The model's encoder must wrap its
  // rows in the same texts.
  std::string_view media_begin, media_end, media_after;
  bool media_after_each = false;
  // A record's audio clips (upstream's AUDIO_PLACEHOLDER * n, its processor
  // expanding each placeholder to the clip's audio encoder rows): after any
  // images, before the state, each clip's rows between audio_begin and
  // audio_end followed by audio_after. Empty audio_begin: the record takes
  // no audio.
  // Needed: designated initializers omit these (-Wmissing-field-initializers).
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string_view audio_begin{}, audio_end{}, audio_after{};
  // noul's default criteria (overridden by a request's)
  std::string_view noul_true, noul_false;
  // encode_record's max_length (systemone()'s default): a record is at
  // most this many tokens, its state cut to fit; also the default context
  // of a decision composition's token stage.
  std::uint32_t max_length = 0;
};
// The record template of a decision composition's architecture; null for
// one no mapping describes.
const DecisionTemplate* DecisionTemplateOf(std::string_view architecture);

// ------------------------------------------------ LM-head decision configs
//
// Checkpoints like NVIDIA-Nemotron-3.5-Decision-8B carry decision.json and
// decision_template.jinja in meta/ and score options by projecting readout
// rows through the standard LM head (no separate decision-head stage).

enum class DecisionAttentionLayout : std::uint8_t {
  kStateSeesOwnQuestion,
  kStateSeesNoQuestions,
  kStateSeesAllQuestions,
};

std::string_view DecisionAttentionLayoutName(DecisionAttentionLayout layout);
std::optional<DecisionAttentionLayout> ParseDecisionAttentionLayout(std::string_view name);

struct DecisionLmHeadTemplate {
  std::string prefix;  // emitted when decision_part != 'question'
  std::string suffix;  // emitted when decision_part != 'state'
};

struct DecisionLmHeadConfig {
  std::string decision_format = "systemone";
  DecisionAttentionLayout attention_layout = DecisionAttentionLayout::kStateSeesOwnQuestion;
  std::int32_t readout_token_id = -1;
  std::optional<std::int32_t> state_end_token_id;
  std::uint32_t max_questions = 0;
  std::uint32_t max_options_per_question = 256;
  std::uint32_t max_total_options = 0;
  std::uint32_t max_input_tokens = 131072;
  std::array<std::string, 2> noul_options;
  std::array<std::string, 2> noul_descriptions = {
      "No, the condition does not hold.",
      "Yes, the condition holds.",
  };
  struct PerType {
    double choice = 1.0;
    double score = 1.0;
    double noul = 1.0;
  };
  PerType temperature;
  struct Labels {
    std::vector<std::string> choice;
    std::vector<std::string> score;
    std::vector<std::string> noul;
  };
  Labels labels;
  DecisionLmHeadTemplate prompt_template;
};

struct DecisionOptionSpec {
  std::string_view code{};
  std::string_view label{};
  std::string_view meaning{};
  // Optional JSON value for `meaning` (e.g. null, object, array, number).
  // When non-null, serialized via PythonJsonDumps instead of quoting `meaning`.
  const base::json::Value* meaning_json = nullptr;
};

struct ResolvedDecisionLabels {
  std::vector<std::int32_t> choice;
  std::vector<std::int32_t> score;
  std::vector<std::int32_t> noul;
};

std::expected<DecisionLmHeadTemplate, std::string> ParseDecisionLmHeadTemplate(
    std::string_view jinja_text);

std::expected<DecisionLmHeadConfig, std::string> ParseDecisionLmHeadConfig(
    std::string_view decision_json, std::string_view template_jinja);

// Python json.dumps(..., ensure_ascii=False): separators=(", ", ": "),
// sort_keys=False (preserves document object key order), non-ASCII UTF-8
// emitted verbatim, control characters escaped lowercase.
void AppendPythonJsonString(std::string_view text, std::string& out);
void PythonJsonDumps(base::json::Value value, std::string& out);
std::string PythonJsonDumps(base::json::Value value);

// Prompt content builders matching decision_utils.py prepare_decisions:
// - state content: `{"state": <dumps(state)>` (trailing '}' omitted)
// - question suffix: `, "question": <quoted>, "options": [...]}`
// - full content: state content + question suffix
std::string BuildDecisionStateContent(base::json::Value state_value);
std::string BuildDecisionQuestionSuffix(std::string_view instructions,
                                        std::span<const DecisionOptionSpec> options);
std::string BuildDecisionQuestionSuffix(const base::json::Value& instructions,
                                        std::span<const DecisionOptionSpec> options);
std::string BuildDecisionFullContent(base::json::Value state_value, std::string_view instructions,
                                     std::span<const DecisionOptionSpec> options);
std::string BuildDecisionFullContent(base::json::Value state_value,
                                     const base::json::Value& instructions,
                                     std::span<const DecisionOptionSpec> options);

// Resolves every label string in choice/score/noul using `encode_pure_bpe`
// (which must run pure BPE with SpecialTokens::kNone and return
// std::expected<std::vector<std::int32_t>, std::string>). Requires every
// label to encode to exactly one distinct token ID within its question type.
template <typename EncodeFn>
std::expected<ResolvedDecisionLabels, std::string> ResolveDecisionLabels(
    const DecisionLmHeadConfig& config, EncodeFn&& encode_pure_bpe) {
  auto resolve_list =
      [&](std::string_view kind,
          const std::vector<std::string>& labels) -> std::expected<std::vector<std::int32_t>,
                                                                   std::string> {
    std::vector<std::int32_t> out;
    out.reserve(labels.size());
    std::unordered_set<std::int32_t> seen;
    seen.reserve(labels.size());
    for (const auto& label : labels) {
      auto ids = encode_pure_bpe(std::string_view(label));
      if (!ids) {
        return std::unexpected(std::string("decision label encode failed for ") +
                               std::string(kind) + " '" + label + "': " + ids.error());
      }
      if (ids->size() != 1) {
        return std::unexpected(std::string("decision label '") + label + "' for " +
                               std::string(kind) + " did not encode to a single token");
      }
      const std::int32_t id = (*ids)[0];
      if (!seen.insert(id).second) {
        return std::unexpected(std::string("decision label '") + label + "' for " +
                               std::string(kind) + " collided on token ID");
      }
      out.push_back(id);
    }
    return out;
  };
  auto choice = resolve_list("choice", config.labels.choice);
  if (!choice) return std::unexpected(choice.error());
  auto score = resolve_list("score", config.labels.score);
  if (!score) return std::unexpected(score.error());
  auto noul = resolve_list("noul", config.labels.noul);
  if (!noul) return std::unexpected(noul.error());
  return ResolvedDecisionLabels{
      .choice = std::move(*choice), .score = std::move(*score), .noul = std::move(*noul)};
}

}  // namespace llmp::spec

#endif  // LLMP_SPEC_DECISION_H_
