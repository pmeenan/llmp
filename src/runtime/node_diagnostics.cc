// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/node_diagnostics.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <string>
#include <string_view>

#include "base/json.h"
#include "catalog/catalog.h"
#include "memory/reclaim.h"
#include "memory/reclaim_explain.h"
#include "runtime/retention_index.h"

namespace llmp::runtime {
namespace {

constexpr std::array<std::string_view, catalog::kMemoryClassCount> kClassNames = {
    "weights", "routed_experts", "live_state", "retained_state", "scratch",
    "runtime", "communication",  "staging",    "unknown"};

void Quoted(std::string_view text, std::string& out) { base::json::AppendQuoted(text, out); }

// A finite number as JSON; anything else (an absent bound) as null.
std::string Number(double value) {
  return std::isfinite(value) ? std::format("{}", value) : std::string("null");
}

std::string_view Bool(bool value) { return value ? "true" : "false"; }

std::string_view OwnerName(std::uint32_t owner, std::span<const std::string> names) {
  return owner < names.size() ? std::string_view(names[owner]) : std::string_view("?");
}

std::string_view KindName(memory::ReclaimKind kind) {
  switch (kind) {
    case memory::ReclaimKind::kIdleWeights:
      return "idle_weights";
    case memory::ReclaimKind::kGraph:
      return "graph";
    case memory::ReclaimKind::kPlan:
      return "plan";
    case memory::ReclaimKind::kIdleState:
      return "idle_state";
    case memory::ReclaimKind::kTokenHistory:
      return "token_history";
    case memory::ReclaimKind::kRetainedEntry:
      return "retained_entry";
  }
  return "unknown";
}

void AppendRows(std::span<const memory::ExplainedRow> rows, std::span<const std::string> names,
                std::string& out) {
  out += '[';
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const memory::ExplainedRow& r = rows[i];
    if (i != 0) out += ',';
    out += std::format(R"({{"kind":"{}","model":)", KindName(r.kind));
    Quoted(OwnerName(r.owner, names), out);
    out += std::format(
        R"(,"count":{},"bytes":{},"priority":{},"reuse_chance":{},"restore_seconds":{},)"
        R"("stale":{},"running":{}}})",
        r.count, r.bytes, Number(r.priority), Number(r.reuse), Number(r.restore_seconds),
        Bool(r.stale), Bool(r.running));
  }
  out += ']';
}

template <std::size_t N>
void AppendReasons(const std::array<std::uint64_t, N>& counts, std::string& out) {
  out += '{';
  for (std::size_t i = 0; i < N; ++i) {
    if (i != 0) out += ',';
    Quoted(MissReasonName(static_cast<MissReason>(i)), out);
    out += std::format(":{}", counts[i]);
  }
  out += '}';
}

void AppendReclaimWhatIf(const ReclaimWhatIf& room, std::span<const std::string> names,
                         std::string& out) {
  out += std::format(R"({{"needed_bytes":{},"empty_backing_bytes":{},"covered":{},"selection":)",
                     room.needed, room.empty_backing, Bool(room.covered()));
  if (room.selection.rounds == 0) {
    out += "null";
  } else {
    AppendExplanation(room.selection, names, out);
  }
  out += '}';
}

}  // namespace

std::string_view PathName(ActivationWhatIf::Path path) {
  switch (path) {
    case ActivationWhatIf::Path::kResident:
      return "resident";
    case ActivationWhatIf::Path::kCoResident:
      return "co_resident";
    case ActivationWhatIf::Path::kSwap:
      return "swap";
    case ActivationWhatIf::Path::kFirstLoad:
      return "first_load";
  }
  return "unknown";
}

void AppendExplanation(const memory::ReclaimExplanation& e, std::span<const std::string> names,
                       std::string& out) {
  out += std::format(
      R"({{"needed_bytes":{},"selected_bytes":{},"sufficient":{},"rounds":{},"candidates":{},)"
      R"("inflation":{},"below":{},"cost_seconds_per_gib":{{)",
      e.needed, e.selected_bytes, Bool(e.sufficient), e.rounds, e.candidates, Number(e.inflation),
      Number(e.below));
  for (std::size_t k = 0; k < memory::kReclaimKinds; ++k) {
    if (k != 0) out += ',';
    out +=
        std::format(R"("{}":{})", KindName(static_cast<memory::ReclaimKind>(k)), Number(e.cost[k]));
  }
  out += R"(},"victims":)";
  AppendRows(e.victims, names, out);
  out += std::format(R"(,"victims_past_rows":{},"kept":)", e.victims_past_rows);
  AppendRows(e.kept, names, out);
  out += '}';
}

std::string RenderStatus(const NodeStatusReport& s, std::span<const ModelPriority> priorities) {
  std::string out;
  out += R"({"node":{"mode":)";
  Quoted(s.mode, out);
  out +=
      std::format(R"(,"budget_bytes":{},"configured_budget_bytes":{},"free_bytes":{},)", s.budget,
                  s.configured_budget, s.free ? std::format("{}", *s.free) : std::string("null"));
  const catalog::Occupancy& o = s.occupancy;
  out += std::format(
      R"("occupancy":{{"total_bytes":{},"held_bytes":{},"retained_bytes":{},"idle_bytes":{},)"
      R"("pinned_bytes":{},"loading_bytes":{},"evicting_bytes":{},"quarantined_bytes":{},)"
      R"("by_class":{{)",
      o.Total().value(), o.held.value(), o.retained.value(), o.idle.value(), o.pinned.value(),
      o.loading.value(), o.evicting.value(), o.quarantined.value());
  for (std::size_t c = 0; c < catalog::kMemoryClassCount; ++c) {
    if (c != 0) out += ',';
    out += std::format(R"("{}":{})", kClassNames[c], o.by_class[c].value());
  }
  out +=
      std::format(R"(}}}},"charged":{{"fixed_bytes":{},"workspace_bytes":{},"plan_floor_bytes":{},)"
                  R"("request_bytes":{},"token_bytes":{}}}}},)",
                  s.fixed, s.workspace, s.plan_floor, s.request, s.token);
  out += std::format(
      R"("retention":{{"enabled":{},"entries":{{"shared_prefix":{},"continuation":{}}},)"
      R"("retained_bytes":{},"cap_bytes":{},"retained_state_gib":{},)"
      R"("configured_retained_state_gib":{},"overridden":{},)"
      R"("hits":{{"shared_prefix":{},"continuation":{}}},"misses":)",
      Bool(s.retention), s.entries[0], s.entries[1], s.retained_bytes, s.retained_cap,
      s.retained_state_gib, s.configured_retained_state_gib, Bool(s.retained_state_overridden),
      s.hits[0], s.hits[1]);
  AppendReasons(s.misses, out);
  out += R"(,"ended":)";
  AppendReasons(s.ended, out);
  out += std::format(R"(}},"spill":{{"conversations_bytes":{},"budget_bytes":{},"entry_store":)",
                     s.spilled_bytes, s.spill_budget);
  if (s.entry_store) {
    out += std::format(R"({{"used_bytes":{},"capacity_bytes":{},"quarantined_bytes":{}}})",
                       s.entry_store_used, s.entry_store_capacity, s.entry_store_quarantined);
  } else {
    out += "null";
  }
  out +=
      std::format(R"(}},"write_budget":{{"enabled":{},"available_bytes":{},"burst_bytes":{},)"
                  R"("refill_bytes_per_second":{},"written_bytes":{},"refusals":{}}},)"
                  R"("reclaim":{{"inflation":{},"taken":{},"short":{},"cut_short":{}}},"models":[)",
                  Bool(s.write_budget_enabled), s.write_budget_available, s.write_budget_burst,
                  Number(s.write_budget_refill_bytes_per_second), s.written_bytes, s.write_refusals,
                  Number(s.inflation), s.reclaims_taken, s.reclaims_short, s.reclaims_cut_short);
  for (std::size_t i = 0; i < s.models.size(); ++i) {
    const ModelStatus& m = s.models[i];
    if (i != 0) out += ',';
    out += R"({"model":)";
    Quoted(m.alias, out);
    out += std::format(R"(,"llm":{},"active":{},"running":{},"written_back":{},"weight_bytes":{},)"
                       R"("weight_resident_bytes":{})",
                       Bool(m.llm), Bool(m.active), Bool(m.running), Bool(m.written_back),
                       m.weight_bytes, m.weight_resident_bytes);
    for (const ModelPriority& p : priorities) {
      if (p.alias != m.alias) continue;
      out += std::format(R"(,"max_request_class":"{}","configured_max_request_class":"{}")",
                         p.background ? "background" : "interactive",
                         p.configured_background ? "background" : "interactive");
    }
    if (m.llm) {
      out += std::format(
          R"(,"slots":{},"busy":{},"held":{},"with_state":{},"state_resident_bytes":{},)"
          R"("state_spilled_bytes":{})",
          m.slots, m.busy, m.held, m.with_state, m.state_resident_bytes, m.state_spilled_bytes);
    }
    out += '}';
  }
  out += "]}\n";
  return out;
}

std::string RenderActivationWhatIf(std::string_view model, const ActivationWhatIf& w,
                                   std::span<const std::string> names) {
  std::string out = R"({"model":)";
  Quoted(model, out);
  out += std::format(R"(,"path":"{}","admitted":{},"refused":)", PathName(w.path),
                     Bool(!w.refused.has_value()));
  if (w.refused) {
    Quoted(*w.refused, out);
  } else {
    out += "null";
  }
  out += std::format(R"(,"read_bytes":{},"restore_bytes":{},"create_bytes":{},"resident_bytes":{},)"
                     R"("evicting_bytes":{},"out":[)",
                     w.read_bytes, w.restore_bytes, w.create_bytes, w.resident_bytes,
                     w.evicting_bytes);
  for (std::size_t i = 0; i < w.out.size(); ++i) {
    if (i != 0) out += ',';
    Quoted(w.out[i], out);
  }
  out += std::format(
      R"(],"out_bytes":{},"written_back_bytes":{},"dropped_conversations":{},"need_bytes":{},)"
      R"("room":)",
      w.out_bytes, w.written_back_bytes, w.dropped, w.need);
  AppendReclaimWhatIf(w.room, names, out);
  out += "}\n";
  return out;
}

std::string RenderRequestWhatIf(std::string_view model, const RequestWhatIf& w,
                                std::span<const std::string> names) {
  std::string out = R"({"model":)";
  Quoted(model, out);
  out += std::format(R"(,"tokens":{},"state_bytes":{},"free_bytes":{},"admitted":{},"room":)",
                     w.tokens, w.state_bytes,
                     w.free ? std::format("{}", *w.free) : std::string("null"),
                     Bool(w.room.covered()));
  AppendReclaimWhatIf(w.room, names, out);
  out += "}\n";
  return out;
}

std::string RenderReclaimLog(const memory::ReclaimLog& log, std::span<const std::string> names) {
  std::string out = std::format(R"({{"recorded":{},"dropped":{},"capacity":{},"reclaims":[)",
                                log.recorded(), log.dropped(), log.capacity());
  bool first = true;
  for (const memory::ReclaimRecord& r : log.records()) {
    if (!first) out += ',';
    first = false;
    out += std::format(R"({{"sequence":{},"unix_ms":{},"why":)", r.sequence, r.unix_ms);
    Quoted(r.why, out);
    out += std::format(R"(,"needed_bytes":{},"freed_bytes":{},"first_bytes":{},"freed_by":{{)",
                       r.needed, r.freed, r.first);
    for (std::size_t k = 0; k < memory::kReclaimKinds; ++k) {
      if (k != 0) out += ',';
      out +=
          std::format(R"("{}":{})", KindName(static_cast<memory::ReclaimKind>(k)), r.freed_by[k]);
    }
    out += R"(},"explanation":)";
    AppendExplanation(r.explanation, names, out);
    out += '}';
  }
  out += "]}\n";
  return out;
}

}  // namespace llmp::runtime
