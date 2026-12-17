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

#include <cstdint>
#include <string_view>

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

}  // namespace llmp::spec

#endif  // LLMP_SPEC_DECISION_H_
