// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/serving_trace.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <format>
#include <string>
#include <string_view>
#include <utility>

#include "base/trace.h"
#include "runtime/service_backend.h"

namespace llmp::runtime {

namespace trace = base::trace;

void TraceSwap(const SwapParts& parts, Clock::time_point ended) {
  if (!trace::Enabled() || parts.requested == Clock::time_point{}) {
    return;
  }
  const bool ready = parts.ready != Clock::time_point{};
  const std::uint64_t start = trace::Ns(parts.requested);
  const std::uint64_t end = std::max(trace::Ns(ended), start);
  trace::Event swap{};
  swap.track = trace::Track::kSwap;
  swap.name = ready ? "swap" : "swap (failed)";
  swap.start_ns = start;
  swap.duration_ns = end - start;
  swap.SetModel(parts.to);
  swap.SetDetail(parts.from);
  swap.Add("read_bytes", parts.read_bytes);
  swap.Add("evicted_weight_bytes", parts.evicted_weight_bytes);
  swap.Add("spilled_bytes", parts.spilled_bytes);
  swap.Add("evicted_extents", parts.evicted);
  swap.Add("loaded_extents", parts.loaded);
  swap.Add("dropped_graphs", parts.dropped_graphs);
  swap.Add("with_state", parts.with_state ? 1U : 0U);
  swap.Add("reloaded_bytes", parts.reloaded_bytes);
  if (parts.early_committed) {
    swap.Add("early_committed", 1U);
    swap.Add("committed_us",
             static_cast<std::uint64_t>(std::max(0.0, parts.committed_seconds * 1e6)));
    swap.Add("groups_committed", parts.groups_committed);
    swap.Add("slices_run", parts.slices_run);
  }
  if (parts.deferred_drafter) {
    swap.Add("deferred_drafter", 1U);
  }
  trace::Process().Record(swap);
  for (const DisplacedWeights& d : parts.displaced) {
    trace::Event displaced{};
    displaced.track = trace::Track::kSwap;
    displaced.name = "displaced";
    displaced.start_ns = start;
    displaced.SetModel(d.model);
    displaced.SetDetail(parts.to);
    displaced.Add("weight_extents", d.extents);
    displaced.Add("weight_bytes", d.bytes);
    trace::Process().Record(displaced);
  }
  // Its parts follow one another from the request (SwapParts), each
  // clamped inside the swap so they nest in it.
  std::uint64_t at = start;
  const std::array<std::pair<std::string_view, double>, 4> phases = {{
      {"evict", parts.evict},
      {"restore", parts.restore},
      {"page-in", parts.page_in},
      {"setup", parts.setup},
  }};
  for (const auto& [name, seconds] : phases) {
    if (!(seconds > 0)) continue;
    const auto ns = static_cast<std::uint64_t>(seconds * 1e9);
    const std::uint64_t to = std::min(end, at + ns);
    trace::RecordSpan(trace::Track::kSwap, name, parts.to, at, to);
    at = to;
  }
}

std::string DescribeDisplacement(const SwapParts& parts) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::string text;
  for (const DisplacedWeights& d : parts.displaced) {
    text += std::format("{}{} {} weight extents ({:.3f} GiB)", text.empty() ? "displaced " : ", ",
                        d.model, d.extents, static_cast<double>(d.bytes) / kGiB);
  }
  if (text.empty()) text = "displaced nothing";
  return text + std::format("; reloaded {} extents ({:.3f} GiB)", parts.reloaded_extents,
                            static_cast<double>(parts.reloaded_bytes) / kGiB);
}

void TraceReclaim(std::uint64_t began_ns, std::string_view why, std::uint64_t needed,
                  std::uint64_t freed,
                  const std::array<std::uint64_t, memory::kReclaimKinds>& count,
                  const std::array<std::uint64_t, memory::kReclaimKinds>& freed_by) {
  if (began_ns == 0 || !trace::Enabled()) {
    return;
  }
  using K = memory::ReclaimKind;
  const auto bytes = [&](K kind) { return freed_by.at(static_cast<std::size_t>(kind)); };
  std::uint64_t victims = 0;
  for (const std::uint64_t n : count) victims += n;
  trace::Event event{};
  event.track = trace::Track::kReclaim;
  event.name = freed >= needed ? "reclaim" : "reclaim (short)";
  event.start_ns = began_ns;
  event.duration_ns = std::max(trace::Now(), began_ns) - began_ns;
  event.SetDetail(why);
  event.Add("needed_bytes", needed);
  event.Add("freed_bytes", freed);
  event.Add("victims", victims);
  event.Add("graph_bytes", bytes(K::kGraph));
  event.Add("plan_bytes", bytes(K::kPlan));
  event.Add("idle_weight_bytes", bytes(K::kIdleWeights));
  event.Add("idle_state_bytes", bytes(K::kIdleState));
  event.Add("token_history_bytes", bytes(K::kTokenHistory));
  event.Add("retained_entry_bytes", bytes(K::kRetainedEntry));
  trace::Process().Record(event);
}

namespace service_detail {

trace::Scope NodeBackend::TracedUnit() const {
  if (lane_ == nullptr) {
    return {};
  }
  const std::string_view model = lane_->model->name();
  if (selected_media_wait_) {
    return {trace::Track::kUnit, "media wait", model};
  }
  if (selected_swap_) {
    return {trace::Track::kUnit, "swap", model};
  }
  if (!selected_output_.empty()) {
    return {trace::Track::kUnit, "output", model, {{"members", selected_output_.size()}}};
  }
  if (selected_prompt_ != nullptr) {
    using P = Llm::PromptSession::Phase;
    P phase = P::kChunk;
    std::uint64_t rows = 0;
    if (selected_prompt_->prompt_session != nullptr) {
      if (const auto unit = selected_prompt_->prompt_session->NextUnit()) {
        phase = unit->phase;
        rows = unit->rows;
      }
    }
    if (selected_prefill_count_ > 1 || !selected_decode_.empty()) {
      return {trace::Track::kUnit,
              "prefill wave",
              model,
              {{"members", selected_prefill_count_ + selected_decode_.size()}, {"rows", rows}}};
    }
    return {trace::Track::kUnit,
            phase == P::kReuse        ? "prefill reuse"
            : phase == P::kCheckpoint ? "prefill checkpoint"
            : phase == P::kScores     ? "prefill scores"
                                      : "prefill",
            model,
            {{"rows", rows}}};
  }
  if (!selected_decode_.empty()) {
    return {trace::Track::kUnit,
            lane_->model->drafted() ? "verify" : "decode",
            model,
            {{"members", selected_decode_.size()}}};
  }
  return {};
}

}  // namespace service_detail
}  // namespace llmp::runtime
