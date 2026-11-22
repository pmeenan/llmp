// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_SPEC_GRAPH_LINKS_H_
#define LLMP_SPEC_GRAPH_LINKS_H_
#include <cstdint>
#include <optional>
namespace llmp::spec {
// Stored stage topology. Value zero is an owner's input; component i produces
// value i+1. Complete backward edges are copied into the compiled graph's
// source-owned plan parameters.
// NOLINTBEGIN(readability-redundant-member-init)
// Explicit {} member initializers stay: removing them triggers -Werror=missing-field-initializers
// in designated initializers.
struct GraphLink {
  std::uint16_t input = 0;
  std::optional<std::uint16_t> auxiliary{};
  // Optional typed extra root replaces the corresponding produced-value edge.
  // Slot numbers are local to the same owner; slot zero is its first extra root.
  std::optional<std::uint16_t> input_port{};
  std::optional<std::uint16_t> auxiliary_port{};
  // Original pre-branch value, independently live through a gated residual,
  // or a typed extra root such as a spatial attention mask.
  std::optional<std::uint16_t> carry{};
  std::optional<std::uint16_t> carry_port{};
  bool operator==(const GraphLink&) const = default;
};
// NOLINTEND(readability-redundant-member-init)
}  // namespace llmp::spec
#endif  // LLMP_SPEC_GRAPH_LINKS_H_
