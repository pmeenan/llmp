// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/step_runs.h"

#include <algorithm>
#include <format>
#include <utility>

#include "base/work_pulse.h"
#include "engine/plan_cache.h"
#include "engine/plan_share.h"
#include "engine/support.h"
#include "platform/memory_pressure.h"
#include "providers/device_runtime.h"

namespace llmp::engine {

namespace {

namespace kn = llmp::kernels;
using support::Error;
using support::Pointer;
using support::Round;

kn::StepFailure Unknown(std::string what) {
  return {.error = kn::StepError::kUnknown, .detail = std::move(what)};
}

}  // namespace

void Count(GraphStats& stats, RunPath path) {
  switch (path) {
    case RunPath::kEager:
      ++stats.eager;
      break;
    case RunPath::kCaptured:
      ++stats.captured;
      break;
    case RunPath::kReplayed:
      ++stats.replayed;
      break;
  }
}

std::uint64_t PlannedHostBytes(const StepPlanned& planned) {
  if (planned.program == nullptr) return 0;
  return planned.program->host_bytes();
}

void StepPlanned::SetOwnsSharedBytes(bool owns) {
  owns_shared_bytes = owns;
  if (shared_wrapper != nullptr) {
    shared_wrapper->set_owns_shared_bytes(owns);
  }
}

std::expected<Copies, std::string> StepRuns::Layout(std::span<const kn::InputSlot> inputs,
                                                    std::uint64_t base) const {
  Copies copies;
  copies.reserve(inputs.size());
  std::uint64_t staged = base;
  for (const kn::InputSlot& input : inputs) {
    // Copied in on the device by the runner, never from the staging.
    if (input.kind == kn::InputKind::kFeatures) continue;
    if (staged > staging_bytes_ || input.bytes > staging_bytes_ - staged) {
      return Error("the inputs exceed their staging");
    }
    copies.push_back({input.device_address, input.bytes, staged});
    staged += Round(input.bytes, 256);
  }
  return copies;
}

std::expected<Copies, std::string> StepRuns::Stage(std::span<const kn::InputSlot> inputs,
                                                   const Fill& fill, std::uint64_t base) const {
  auto copies = Layout(inputs, base);
  if (!copies) return copies;
  std::size_t copy = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].kind == kn::InputKind::kFeatures) continue;
    const auto& [to, bytes, at] = (*copies)[copy++];
    if (auto filled = fill(i, std::span(staging_ + at, bytes)); !filled) {
      return std::unexpected(std::move(filled.error()));
    }
  }
  return copies;
}

std::expected<bool, std::string> StepRuns::StageInto(std::span<const kn::InputSlot> inputs,
                                                     const Copies& expected, const Fill& fill,
                                                     std::uint64_t base) const {
  std::uint64_t staged = base;
  std::size_t copy = 0;
  for (const kn::InputSlot& input : inputs) {
    if (input.kind == kn::InputKind::kFeatures) continue;
    if (staged > staging_bytes_ || input.bytes > staging_bytes_ - staged) {
      return Error("the inputs exceed their staging");
    }
    if (copy >= expected.size() || expected[copy][0] != input.device_address ||
        expected[copy][1] != input.bytes || expected[copy][2] != staged) {
      return false;
    }
    ++copy;
    staged += Round(input.bytes, 256);
  }
  if (copy != expected.size()) return false;
  copy = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].kind == kn::InputKind::kFeatures) continue;
    const auto& [to, bytes, at] = expected[copy++];
    if (auto filled = fill(i, std::span(staging_ + at, bytes)); !filled) {
      return std::unexpected(std::move(filled.error()));
    }
  }
  return true;
}

std::expected<void, kn::StepFailure> StepRuns::Record(
    const Copies& inputs, const std::function<bool(providers::NativeStream)>& between,
    const kn::StepProgram& program, std::span<const RunCopy> outputs,
    providers::NativeStream native, bool warm, bool* program_unknown) const {
  if (program_unknown) *program_unknown = false;
  for (const auto& [to, bytes, at] : inputs) {
    if (const providers::DeviceStatus copied = providers::CopyAsync(
            native, Pointer(to), staging_ + at, bytes, providers::CopyKind::kHostToDevice);
        !copied.ok()) {
      return std::unexpected(Unknown(std::format("an input copy: {}", copied.text())));
    }
  }
  if (between && !between(native)) {
    return std::unexpected(Unknown("the work queued between the inputs and the program"));
  }
  if (auto ran = warm ? program.RunWarm(*launch_, native) : program.Run(*launch_, native); !ran) {
    if (program_unknown) *program_unknown = ran.error().error == kn::StepError::kUnknown;
    return ran;
  }
  for (const auto& [to, from, bytes] : outputs) {
    if (const providers::DeviceStatus copied = providers::CopyAsync(
            native, Pointer(to), Pointer(from), bytes, providers::CopyKind::kDeviceToHost);
        !copied.ok()) {
      return std::unexpected(Unknown(std::format("an output's copy: {}", copied.text())));
    }
  }
  return {};
}

StepQueued StepRuns::QueueRouted(StepPlanRuns& runs, const kn::RoutedAccess& access,
                                 kn::RoutedProgram& program, const Copies& inputs,
                                 std::span<const RunCopy> outputs,
                                 std::span<std::byte> route_staging, bool capture,
                                 GraphStats& stats, providers::NativeStream native) const {
  StepQueued result;
  const auto index = access.segment();
  if (index > program.groups() || runs.routed_graphs.size() != program.groups() + 1 ||
      (index != program.groups() && !outputs.empty())) {
    result.result = std::unexpected(kn::StepFailure{.detail = "routed segment inventory differs"});
    return result;
  }
  auto& recording = runs.routed_graphs[index];
  if (index == 0 && ((graphs_ && recording) || (capture && !runs.copies.empty()))) {
    if (runs.copies != inputs) {
      result.result = std::unexpected(Unknown("routed input staging changed"));
      return result;
    }
  }
  if (index == program.groups() &&
      ((graphs_ && recording) || (capture && !runs.routed_outputs.empty()))) {
    if (!std::ranges::equal(runs.routed_outputs, outputs)) {
      result.result = std::unexpected(Unknown("routed output staging changed"));
      return result;
    }
  }
  const auto body = [&]() -> std::expected<void, kn::StepFailure> {
    result.before = true;  // conservative once the first launch/copy is attempted
    if (index == 0) {
      for (const auto& [to, bytes, at] : inputs) {
        if (at > staging_bytes_ || bytes > staging_bytes_ - at)
          return std::unexpected(Unknown("routed input staging changed"));
        const auto copy = providers::CopyAsync(native, Pointer(to), staging_ + at, bytes,
                                               providers::CopyKind::kHostToDevice);
        if (!copy.ok()) return std::unexpected(Unknown(copy.text()));
      }
    } else if (!inputs.empty()) {
      return std::unexpected(Unknown("intermediate segment supplied original input copies"));
    }
    if (auto ran = program.RunSegment(access, *launch_, native); !ran) return ran;
    if (index < program.groups()) {
      for (const auto& copy : program.layout(index).readback) {
        std::uint64_t host_bytes = 0;
        std::uint64_t device_last = 0;
        if (copy.rows == 0 || copy.bytes == 0 ||
            (copy.rows > 1 && copy.device_stride < copy.bytes) ||
            __builtin_mul_overflow(copy.rows, copy.bytes, &host_bytes) ||
            __builtin_mul_overflow(copy.rows - 1, copy.device_stride, &device_last) ||
            __builtin_add_overflow(device_last, copy.bytes, &device_last) || copy.device == 0 ||
            device_last > UINT64_MAX - copy.device || copy.host_offset > route_staging.size() ||
            host_bytes > route_staging.size() - copy.host_offset)
          return std::unexpected(Unknown("routed readback staging changed"));
        for (std::uint64_t row = 0; row != copy.rows; ++row) {
          const auto copied = providers::CopyAsync(
              native, route_staging.data() + copy.host_offset + (row * copy.bytes),
              Pointer(copy.device + (row * copy.device_stride)), copy.bytes,
              providers::CopyKind::kDeviceToHost);
          if (!copied.ok()) return std::unexpected(Unknown(copied.text()));
        }
      }
    } else {
      for (const auto& [to, from, bytes] : outputs) {
        const auto copied = providers::CopyAsync(native, Pointer(to), Pointer(from), bytes,
                                                 providers::CopyKind::kDeviceToHost);
        if (!copied.ok()) return std::unexpected(Unknown(copied.text()));
      }
    }
    return {};
  };
  if (graphs_ && recording) {
    result.before = true;
    result.path = RunPath::kReplayed;
    result.result = program.ReplaySegment(access, *launch_, native, *recording);
    return result;
  }
  const bool segment_uncapturable = index < runs.routed_uncapturable.size()
                                        ? runs.routed_uncapturable[index] != 0
                                        : runs.uncapturable;
  if (capture && !segment_uncapturable) {
    RecordingNote note = Before();
    const auto free_before =
        providers::QueryDeviceMemory().value_or(providers::DeviceMemoryInfo{}).free;
    (void)base::Pulse();
    auto captured = program.RecordSegment(access, *launch_, native, body);
    (void)base::Pulse();
    const auto free_after =
        providers::QueryDeviceMemory().value_or(providers::DeviceMemoryInfo{}).free;
    (void)providers::TakeLastError();
    if (captured) {
      stats.capture_seconds += (*captured)->capture_seconds();
      stats.instantiate_seconds += (*captured)->instantiate_seconds();
      stats.nodes += (*captured)->nodes();
      ++stats.recordings;
      stats.memory_bytes +=
          static_cast<std::int64_t>(free_before) - static_cast<std::int64_t>(free_after);
      After(note, free_before > free_after ? free_before - free_after : 0,
            (*captured)->instantiate_seconds(), stats);
      runs.seconds += (*captured)->capture_seconds() + (*captured)->instantiate_seconds();
      runs.measured_bytes += free_before > free_after ? free_before - free_after : 0;
      recording = std::move(*captured);
      if (index == 0) runs.copies = inputs;
      if (index == program.groups()) runs.routed_outputs.assign(outputs.begin(), outputs.end());
      result.path = RunPath::kCaptured;
      result.before = true;
      result.result = program.ReplaySegment(access, *launch_, native, *recording);
      return result;
    }
    if (captured.error().error == kn::StepError::kUnknown) {
      result.result = std::unexpected(captured.error());
      return result;
    }
    // Capture produced no runnable graph. Keep any other successfully captured
    // segment; this segment stays eager on this plan's subsequent runs.
    if (index < runs.routed_uncapturable.size()) {
      runs.routed_uncapturable[index] = 1;
      bool all_uncapturable = true;
      for (const auto u : runs.routed_uncapturable) {
        if (u == 0) {
          all_uncapturable = false;
          break;
        }
      }
      if (all_uncapturable) runs.uncapturable = true;
    } else {
      runs.uncapturable = true;
    }
    if (stats.refused++ == 0) stats.first_refusal = captured.error().detail;
  }
  result.result = body();
  return result;
}

std::expected<bool, kn::StepFailure> StepRuns::CaptureInto(
    StepPlanRuns& runs, const Copies& inputs,
    const std::function<bool(providers::NativeStream)>& between, const kn::StepProgram& program,
    std::span<const RunCopy> outputs, GraphStats& stats, providers::NativeStream native, bool warm,
    const providers::ConditionalRelayParams* conditional_params_dev) const {
  RecordingNote note = Before();
  const std::size_t free_before =
      providers::QueryDeviceMemory().value_or(providers::DeviceMemoryInfo{}).free;
  // A capture runs on the CPU, seconds for a large plan, inside a device
  // job: these beats reach the driver's pulse (D-102, D-106).
  (void)base::Pulse();
  bool captured_conditional = false;
  std::expected<std::unique_ptr<kn::Recorded>, kn::StepFailure> captured;
  if (conditional_params_dev != nullptr && !between && !warm &&
      providers::SupportsConditionalReplay()) {
    captured = program.RecordConditional(
        *launch_, native, conditional_params_dev,
        [&]() -> std::expected<void, kn::StepFailure> { return program.Run(*launch_, native); });
    if (captured) {
      captured_conditional = true;
    } else if (captured.error().error == kn::StepError::kUnknown) {
      return std::unexpected(std::move(captured.error()));
    }
  }
  if (!captured_conditional) {
    captured = program.Record(*launch_, native, [&]() -> std::expected<void, kn::StepFailure> {
      return Record(inputs, between, program, outputs, native, warm);
    });
  }
  (void)base::Pulse();
  const std::size_t free_after =
      providers::QueryDeviceMemory().value_or(providers::DeviceMemoryInfo{}).free;
  (void)providers::TakeLastError();
  if (captured) {
    const kn::Recorded& recorded = **captured;
    stats.capture_seconds += recorded.capture_seconds();
    stats.instantiate_seconds += recorded.instantiate_seconds();
    stats.nodes += recorded.nodes();
    ++stats.recordings;
    stats.memory_bytes +=
        static_cast<std::int64_t>(free_before) - static_cast<std::int64_t>(free_after);
    After(note, free_before > free_after ? free_before - free_after : 0,
          recorded.instantiate_seconds(), stats);
    runs.seconds = recorded.capture_seconds() + recorded.instantiate_seconds();
    runs.measured_bytes = free_before > free_after ? free_before - free_after : 0;
    runs.graph = std::move(*captured);
    runs.conditional = captured_conditional;
    runs.copies = inputs;
    return true;
  }
  if (captured.error().error == kn::StepError::kUnknown) {
    return std::unexpected(std::move(captured.error()));
  }
  // Refused, with nothing captured queued: this plan runs launch by launch.
  runs.uncapturable = true;
  if (stats.refused++ == 0) stats.first_refusal = captured.error().detail;
  return false;
}

std::expected<bool, kn::StepFailure> StepRuns::CaptureAhead(
    StepPlanRuns& runs, const Copies& inputs, const kn::StepProgram& program,
    std::span<const RunCopy> outputs, GraphStats& stats, providers::NativeStream native,
    const std::function<bool(providers::NativeStream)>& between, bool warm,
    const providers::ConditionalRelayParams* conditional_params_dev) const {
  if (program.collective() && (!program.AllowsStream(native) || inputs.empty() ||
                               runs.conditional || conditional_params_dev))
    return std::unexpected(kn::StepFailure{.detail = "collective requires ordinary staged inputs"});
  if (program.routed() || runs.has_routed_graph())
    return std::unexpected(
        kn::StepFailure{.detail = "ordinary capture refuses routed programs or recordings"});
  if (!graphs_ || launch_ == nullptr || runs.has_graph() || runs.uncapturable ||
      runs.ahead_refused) {
    return false;
  }
  auto captured = CaptureInto(runs, inputs, between, program, outputs, stats, native, warm,
                              conditional_params_dev);
  if (captured && !*captured) {
    // A plan never yet run may refuse what a capture beside its run would
    // not: leave that path open.
    runs.uncapturable = false;
    runs.ahead_refused = true;
  }
  return captured;
}

StepQueued StepRuns::Queue(StepPlanRuns& runs, const Copies& inputs,
                           const std::function<bool(providers::NativeStream)>& between,
                           const kn::StepProgram& program, std::span<const RunCopy> outputs,
                           bool capture, GraphStats& stats, providers::NativeStream native,
                           bool warm,
                           const providers::ConditionalRelayParams* conditional_params_dev) const {
  StepQueued q;
  // Replay bypasses Run, so enforce the same stream rule here.
  // The phase copy is part of the recording, so require its staged input.
  if (program.collective() && (!program.AllowsStream(native) || inputs.empty() ||
                               runs.conditional || conditional_params_dev)) {
    q.result =
        std::unexpected(kn::StepFailure{.detail = "collective requires ordinary staged inputs"});
    return q;
  }
  if (program.routed() || runs.has_routed_graph()) {
    q.result = std::unexpected(
        kn::StepFailure{.detail = "ordinary queue refuses routed programs or recordings"});
    return q;
  }
  if (launch_ == nullptr) {
    q.result = std::unexpected(
        kn::StepFailure{.error = kn::StepError::kRejected, .detail = "no launch is bound"});
    return q;
  }
  if (graphs_ && runs.graph && !runs.conditional) {
    // What the recording copies must be where the host staged it.
    if (&inputs != &runs.copies && inputs != runs.copies) {
      q.result = std::unexpected(
          kn::StepFailure{.error = kn::StepError::kRejected,
                          .detail = "the inputs' staging differs from the captured graph's"});
      return q;
    }
    q.path = RunPath::kReplayed;
    q.before = true;
    q.result = launch_->Launch(native, *runs.graph);
    return q;
  }
  // With nothing queued between the inputs and the program, a capture runs
  // the program launch by launch first and is recorded beside it (the
  // capture's host time overlaps the device's run); what `between` queues
  // is captured before anything runs.
  const bool beside = capture && !between;
  if (beside) {
    ++runs.eager_runs;
    q.before = true;
    q.result = Record(inputs, between, program, outputs, native, warm, &q.program_unknown);
    if (!q.result) return q;
  }
  if (capture) {
    auto captured = CaptureInto(runs, inputs, between, program, outputs, stats, native, warm,
                                conditional_params_dev);
    if (!captured) {
      q.result = std::unexpected(std::move(captured.error()));
      return q;
    }
    if (*captured) {
      q.path = RunPath::kCaptured;
      q.before = true;
      if (!beside) q.result = launch_->Launch(native, *runs.graph);
      return q;
    }
    if (beside) return q;  // it ran already
  }
  ++runs.eager_runs;
  q.before = true;
  q.result = Record(inputs, between, program, outputs, native, warm, &q.program_unknown);
  return q;
}

StepQueued StepRuns::QueueConditional(const StepPlanRuns& runs, const Copies& inputs,
                                      const std::byte* staging,
                                      const providers::ConditionalRelayParams* params_host,
                                      std::uint64_t params_dev_addr,
                                      std::span<const RunCopy> outputs,
                                      std::uint64_t ran_flag_dev_addr, std::uint32_t* ran_flag_host,
                                      providers::NativeStream native) const {
  StepQueued q;
  if (launch_ == nullptr || !runs.graph || !runs.conditional || params_host == nullptr ||
      params_dev_addr == 0) {
    q.result = std::unexpected(
        kn::StepFailure{.error = kn::StepError::kRejected,
                        .detail = "conditional replay requires a bound conditional recording"});
    return q;
  }
  q.path = RunPath::kReplayed;
  q.before = true;
  for (const auto& [to, bytes, at] : inputs) {
    if (const providers::DeviceStatus copied = providers::CopyAsync(
            native, Pointer(to), staging + at, bytes, providers::CopyKind::kHostToDevice);
        !copied.ok()) {
      q.result =
          std::unexpected(Unknown(std::format("a conditional input copy: {}", copied.text())));
      return q;
    }
  }
  if (const providers::DeviceStatus copied = providers::CopyAsync(
          native, Pointer(params_dev_addr), params_host, sizeof(providers::ConditionalRelayParams),
          providers::CopyKind::kHostToDevice);
      !copied.ok()) {
    q.result = std::unexpected(Unknown(std::format("a conditional guard copy: {}", copied.text())));
    return q;
  }
  q.result = launch_->Launch(native, *runs.graph);
  if (!q.result) return q;
  for (const auto& [to, from, bytes] : outputs) {
    if (const providers::DeviceStatus copied = providers::CopyAsync(
            native, Pointer(to), Pointer(from), bytes, providers::CopyKind::kDeviceToHost);
        !copied.ok()) {
      q.result =
          std::unexpected(Unknown(std::format("a conditional output copy: {}", copied.text())));
      return q;
    }
  }
  if (ran_flag_host != nullptr && ran_flag_dev_addr != 0) {
    if (const providers::DeviceStatus copied =
            providers::CopyAsync(native, ran_flag_host, Pointer(ran_flag_dev_addr),
                                 sizeof(std::uint32_t), providers::CopyKind::kDeviceToHost);
        !copied.ok()) {
      q.result =
          std::unexpected(Unknown(std::format("a conditional ran-flag copy: {}", copied.text())));
      return q;
    }
  }
  return q;
}

RecordingNote StepRuns::Before() {
  RecordingNote note;
  if (const auto host = platform::ReadHostMemory(); host) {
    note.host_known = true;
    note.host_free = host->free;
    note.host_cached = host->cached;
    note.host_available = host->available;
  }
  if (const auto counters = platform::ReadReclaimCounters(); counters) {
    // The counts before, kept in the note's fields until After.
    note.counters_known = true;
    note.reclaim_stalls = counters->reclaim_stalls;
    note.compaction_stalls = counters->compaction_stalls;
    note.swapped_in = counters->swapped_in;
  }
  return note;
}

void StepRuns::After(RecordingNote note, std::uint64_t device_bytes, double instantiate_seconds,
                     GraphStats& stats) const {
  note.device_bytes = device_bytes;
  note.instantiate_seconds = instantiate_seconds;
  if (note.counters_known) {
    const auto counters = platform::ReadReclaimCounters();
    const auto grown = [](std::uint64_t after, std::uint64_t before) {
      return after > before ? after - before : 0;
    };
    note.counters_known = counters.has_value();
    if (counters) {
      note.reclaim_stalls = grown(counters->reclaim_stalls, note.reclaim_stalls);
      note.compaction_stalls = grown(counters->compaction_stalls, note.compaction_stalls);
      note.swapped_in = grown(counters->swapped_in, note.swapped_in);
    }
  }
  if (!note.counters_known) {
    note.reclaim_stalls = 0;
    note.compaction_stalls = 0;
    note.swapped_in = 0;
  }
  if (note.host_known && (stats.host_free_min == 0 || note.host_free < stats.host_free_min)) {
    stats.host_free_min = note.host_free;
    stats.host_cached_at_min = note.host_cached;
  }
  if (note.reclaim_stalls + note.compaction_stalls > 0) {
    ++stats.host_stalled;
    stats.host_stalled_instantiate_seconds += instantiate_seconds;
  }
  if (observer_ && *observer_) (*observer_)(note);
}

}  // namespace llmp::engine
