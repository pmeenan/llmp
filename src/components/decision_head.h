// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A joint schema decision head's per-request inputs (spec/decision.h's
// ports) from a record's spans: the data its components (decision_head.cc)
// read in place of graph constants, so one compiled head serves every
// record of a geometry. A geometry may exceed the record (more rows,
// questions, options or tokens): its padding is masked or weighted zero,
// which leaves the record's logits independent of it.
#ifndef LLMP_COMPONENTS_DECISION_HEAD_H_
#define LLMP_COMPONENTS_DECISION_HEAD_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "components/spatial.h"
#include "spec/decision.h"

namespace llmp::components {

// One question of an encoded record: its type (0 noul, 1 choice, 2 score),
// its instruction's token span and each option's, [first, end) in prompt
// rows.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them broke -Werror=missing-field-initializers in
// includers.
struct DecisionQuestion {
  std::uint8_t type = 0;
  std::pair<std::uint32_t, std::uint32_t> span{0, 0};
  std::vector<std::pair<std::uint32_t, std::uint32_t>> options{};
};
// NOLINTEND(readability-redundant-member-init)

// A head geometry's counts: rows, questions, options and option tokens.
struct DecisionGeometry {
  std::uint32_t rows = 0, questions = 0, options = 0, tokens = 0;
  bool operator==(const DecisionGeometry&) const = default;
  // Whether every count is at least `need`'s.
  bool Holds(const DecisionGeometry& need) const {
    return rows >= need.rows && questions >= need.questions && options >= need.options &&
           tokens >= need.tokens;
  }
};

// A record's own geometry; refused for spans that are empty, out of order
// or outside the prompt, or a question without options.
std::expected<DecisionGeometry, std::string> DecisionNeeds(
    std::uint32_t prompt_rows, std::span<const DecisionQuestion> questions);

// Total host bytes of one owner's decision head input ports (including the
// t*(q+o+1) and l*o pools), or an error if the byte count overflows.
std::expected<std::uint64_t, std::string> DecisionInputBytes(const DecisionGeometry& geometry);

// The ports of one owner (`owner`) of geometry `geometry` (which holds the
// record's needs): their shapes and encodings in slot order, and each
// port's exact bytes.
struct DecisionInputs {
  std::vector<SpatialInput> ports;
  std::vector<std::vector<std::byte>> bytes;
};
std::expected<DecisionInputs, std::string> MakeDecisionInputs(
    std::span<const std::int32_t> prompt, std::span<const DecisionQuestion> questions,
    const DecisionGeometry& geometry, std::uint8_t owner = 0);

// The port shapes of a geometry (no bytes): what a head graph is compiled
// over.
std::vector<SpatialInput> DecisionPortShapes(const DecisionGeometry& geometry,
                                             std::uint8_t owner = 0);

}  // namespace llmp::components

#endif  // LLMP_COMPONENTS_DECISION_HEAD_H_
