// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The node's diagnostics (M6 D1; docs/runtime-serving.md#node-diagnostics,
// D-150): its status, the admission what-if and the eviction
// explanations, as the management API (D-064) reports them. The driver
// fills these between completed units (Server::DescribeNode,
// WhatIfActivation, WhatIfRequest, reclaim_log) from the same ledgers and
// policy code it decides from; the what-if's selections are the reclaim
// order's own (memory::SelectReclaim through the reclaim's gather), never
// a parallel estimate, and none of them is taken. Rendered as JSON here.
// Names, the code's reasons, counts, bytes and seconds only: never prompt
// or output text, token IDs or state contents (D-014).

#ifndef LLMP_RUNTIME_NODE_DIAGNOSTICS_H_
#define LLMP_RUNTIME_NODE_DIAGNOSTICS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog.h"
#include "memory/reclaim_explain.h"
#include "runtime/retention_index.h"

namespace llmp::runtime {

// What a reclaim of `needed` would take: the empty kept backing released
// first (Server::ReleaseKept) and the order's selection for the rest
// (`selection.rounds` 0: nothing asked of the order).
struct ReclaimWhatIf {
  std::uint64_t needed = 0;
  std::uint64_t empty_backing = 0;
  memory::ReclaimExplanation selection{};
  // Whether it would make all of the room (the order's selection is all of
  // it or nothing).
  bool covered() const {
    return needed <= empty_backing || (selection.rounds != 0 && selection.sufficient);
  }
};

// What activating a model would do (Server::WhatIfActivation).
struct ActivationWhatIf {
  enum class Path : std::uint8_t {
    kResident,    // it runs now: nothing to do
    kCoResident,  // it loads beside the active models (M6 P4), which stay
    kSwap,        // the running model goes out (time-slicing), its state written back
    kFirstLoad,   // nothing runs: it loads, whatever others hold going out
  };
  Path path = Path::kResident;
  // The refusal the activation would answer instead (its spill budget or
  // write budget preflight, or room it cannot make).
  std::optional<std::string> refused;
  // Its closure's backing to come in: weights read from its artifact,
  // state restored from spill, workspace and runtime created afresh.
  std::uint64_t read_bytes = 0;
  std::uint64_t restore_bytes = 0;
  std::uint64_t create_bytes = 0;
  std::uint64_t resident_bytes = 0;  // of its closure, resident already
  std::uint64_t evicting_bytes = 0;  // an earlier activation's release still landing
  std::vector<std::string> out;      // models sent out, the running one first
  std::uint64_t out_bytes = 0;       // what goes out with them (their state, kept, spare workspace)
  std::uint64_t written_back_bytes = 0;  // of their conversation state, written back
  std::size_t dropped = 0;               // conversations dropped instead (the spill write budget)
  std::uint64_t need = 0;                // the room past the budget the activation needs
  ReclaimWhatIf room{};                  // what the order takes for the rest
};

// What admitting a new conversation's prompt would take (Server::WhatIfRequest).
struct RequestWhatIf {
  std::size_t tokens = 0;
  std::uint64_t state_bytes = 0;      // its prompt's state
  std::optional<std::uint64_t> free;  // the budget's free room (unknown: admitted)
  ReclaimWhatIf room{};
};

struct ModelStatus {
  std::string alias;
  bool llm = false;
  bool active = false;        // its closure is in (resident, or beside the running one)
  bool running = false;       // the resident one, whose work runs
  bool written_back = false;  // a swap wrote its state back; it comes back with it
  std::uint64_t weight_bytes = 0;
  std::uint64_t weight_resident_bytes = 0;
  // Its conversations (LLMs): slots, those a request holds, those held for
  // a continuation, those with state; state resident and on disk.
  std::size_t slots = 0;
  std::size_t busy = 0;
  std::size_t held = 0;
  std::size_t with_state = 0;
  std::uint64_t state_resident_bytes = 0;
  std::uint64_t state_spilled_bytes = 0;
};

struct NodeStatusReport {
  std::string mode;  // "dedicated" or "shared"
  std::uint64_t budget = 0;
  std::uint64_t configured_budget = 0;
  std::optional<std::uint64_t> free;
  catalog::Occupancy occupancy{};
  std::uint64_t fixed = 0;
  std::uint64_t workspace = 0;
  std::uint64_t plan_floor = 0;
  std::uint64_t request = 0;
  std::uint64_t token = 0;
  // Retained entries (D-055): the count by class, the distinct bytes their
  // claims hold, M_state (in force, and the gib configured or overridden).
  bool retention = false;
  std::array<std::size_t, 2> entries{};
  std::uint64_t retained_bytes = 0;
  std::uint64_t retained_cap = 0;
  std::uint64_t retained_state_gib = 0;
  bool retained_state_overridden = false;
  std::uint64_t configured_retained_state_gib = 0;
  std::array<std::uint64_t, 2> hits{};
  std::array<std::uint64_t, kMissReasons> misses{};
  std::array<std::uint64_t, kMissReasons> ended{};
  // Spill: conversations' files and their budget, the entry store's slots.
  std::uint64_t spilled_bytes = 0;
  std::uint64_t spill_budget = 0;
  bool entry_store = false;
  std::uint64_t entry_store_used = 0;
  std::uint64_t entry_store_capacity = 0;
  std::uint64_t entry_store_quarantined = 0;
  // The spill write budget (D-055 as amended 2026-12-17).
  bool write_budget_enabled = false;
  std::uint64_t write_budget_available = 0;
  std::uint64_t write_budget_burst = 0;
  double write_budget_refill_bytes_per_second = 0;
  std::uint64_t written_bytes = 0;
  std::uint64_t write_refusals = 0;
  // The reclaim order.
  double inflation = 0;
  std::uint64_t reclaims_taken = 0;
  std::uint64_t reclaims_short = 0;
  std::uint64_t reclaims_cut_short = 0;
  std::vector<ModelStatus> models;
};

// A model's request class ceiling (D-069, D-149) in force and configured,
// as the chat route's driver holds it.
struct ModelPriority {
  std::string_view alias;
  bool background = false;
  bool configured_background = false;
};

std::string_view PathName(ActivationWhatIf::Path path);

// JSON documents (one object each, ending in a newline). Explanation rows
// name their owners through `names` (registration order).
std::string RenderStatus(const NodeStatusReport& status, std::span<const ModelPriority> priorities);
std::string RenderActivationWhatIf(std::string_view model, const ActivationWhatIf& what_if,
                                   std::span<const std::string> names);
std::string RenderRequestWhatIf(std::string_view model, const RequestWhatIf& what_if,
                                std::span<const std::string> names);
std::string RenderReclaimLog(const memory::ReclaimLog& log, std::span<const std::string> names);
// One explanation as a JSON object (no newline): the log's and the
// what-if's shared form.
void AppendExplanation(const memory::ReclaimExplanation& explanation,
                       std::span<const std::string> names, std::string& out);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_NODE_DIAGNOSTICS_H_
