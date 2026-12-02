// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/kernel_autotune.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/device_backend.h"
#include "kernels/common/lower.h"
#include "kernels/common/step_program.h"
#include "planner/plan.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"

namespace llmp::runtime {

struct OwnedTunedShapes::Storage {
  // Heap-stable string allocations so TunedShape::implementation views stay valid.
  std::vector<std::unique_ptr<std::string>> names;
  std::vector<execution::TunedShape> shapes;
  std::vector<float> speedups;
};

OwnedTunedShapes::OwnedTunedShapes() : storage_(std::make_unique<Storage>()) {}
OwnedTunedShapes::OwnedTunedShapes(OwnedTunedShapes&&) noexcept = default;
OwnedTunedShapes& OwnedTunedShapes::operator=(OwnedTunedShapes&&) noexcept = default;
OwnedTunedShapes::~OwnedTunedShapes() = default;

void OwnedTunedShapes::Add(std::string_view impl_name, execution::TunedShape shape, float speedup) {
  if (!storage_) storage_ = std::make_unique<Storage>();
  auto owned = std::make_unique<std::string>(impl_name);
  shape.implementation = *owned;
  storage_->names.push_back(std::move(owned));
  storage_->shapes.push_back(shape);
  storage_->speedups.push_back(speedup);
}

std::span<const execution::TunedShape> OwnedTunedShapes::shapes() const {
  if (!storage_) return {};
  return storage_->shapes;
}

std::span<const float> OwnedTunedShapes::speedups() const {
  if (!storage_) return {};
  return storage_->speedups;
}

std::size_t OwnedTunedShapes::size() const { return storage_ ? storage_->shapes.size() : 0; }

std::expected<double, std::string> TimeOnDeviceStream(
    providers::DeviceExecution& execution, providers::StreamId stream, std::uint32_t warmup_runs,
    std::uint32_t timed_runs,
    const std::function<std::expected<void, std::string>(providers::NativeStream)>& launch) {
  if (!launch || timed_runs == 0) {
    return std::unexpected("TimeOnDeviceStream requires a launch callback and timed_runs > 0");
  }
  auto begin_mark = providers::CreateTimingMark();
  if (!begin_mark) {
    return std::unexpected(std::format("CreateTimingMark: {}", begin_mark.error().text()));
  }
  auto end_mark = providers::CreateTimingMark();
  if (!end_mark) {
    providers::DestroyTimingMark(*begin_mark);
    return std::unexpected(std::format("CreateTimingMark: {}", end_mark.error().text()));
  }
  struct MarkGuard {
    providers::TimingMark a;
    providers::TimingMark b;
    ~MarkGuard() {
      providers::DestroyTimingMark(b);
      providers::DestroyTimingMark(a);
    }
  } guard{*begin_mark, *end_mark};

  const auto wait_stream = [&]() -> std::expected<void, std::string> {
    auto fence = execution.Record(stream);
    if (!fence) return std::unexpected("Record failed: " + fence.error().detail);
    for (;;) {
      auto state = execution.Query(*fence);
      if (!state) {
        (void)execution.Release(*fence);
        return std::unexpected("Query failed: " + state.error().detail);
      }
      if (*state == providers::FenceState::kComplete) break;
      std::this_thread::yield();
    }
    auto released = execution.Release(*fence);
    if (!released) return std::unexpected("Release failed: " + released.error().detail);
    return {};
  };

  bool stream_pending = false;
  struct PendingSyncGuard {
    const decltype(wait_stream)& wait;
    bool& pending;
    ~PendingSyncGuard() {
      if (pending) {
        (void)wait();
      }
    }
  } sync_guard{wait_stream, stream_pending};

  for (std::uint32_t w = 0; w < warmup_runs; ++w) {
    auto native = execution.Submission(stream);
    if (!native) return std::unexpected("warmup Submission failed: " + native.error().detail);
    stream_pending = true;
    auto launch_status = launch(*native);
    if (!launch_status) return std::unexpected(launch_status.error());
    if (auto waited = wait_stream(); !waited) return std::unexpected(waited.error());
    stream_pending = false;
  }

  std::vector<double> samples;
  samples.reserve(timed_runs);
  for (std::uint32_t r = 0; r < timed_runs; ++r) {
    auto native = execution.Submission(stream);
    if (!native) return std::unexpected("timed Submission failed: " + native.error().detail);
    const auto rec_begin = providers::RecordTimingMark(*begin_mark, *native);
    if (!rec_begin.ok()) {
      return std::unexpected(std::format("RecordTimingMark(begin): {}", rec_begin.text()));
    }
    stream_pending = true;
    auto launch_status = launch(*native);
    if (!launch_status) return std::unexpected(launch_status.error());
    const auto rec_end = providers::RecordTimingMark(*end_mark, *native);
    if (!rec_end.ok()) {
      return std::unexpected(std::format("RecordTimingMark(end): {}", rec_end.text()));
    }
    if (auto waited = wait_stream(); !waited) return std::unexpected(waited.error());
    stream_pending = false;
    auto ms = providers::ElapsedMilliseconds(*begin_mark, *end_mark);
    if (!ms) {
      return std::unexpected(std::format("ElapsedMilliseconds: {}", ms.error().text()));
    }
    samples.push_back(static_cast<double>(*ms));
  }
  std::ranges::sort(samples);
  return samples[samples.size() / 2];
}

std::vector<AutotuneShapeCandidate> ExtractLayer0MatMulShapes(const ir::Graph& graph) {
  std::vector<AutotuneShapeCandidate> out;
  const auto nodes = graph.nodes();
  for (const auto& node : nodes) {
    if (node.key != ir::Primitive(ir::Op::kMatMul) || node.nsrc < 2 || node.nout < 1) continue;
    if (!node.src[0].valid() || !node.src[1].valid() || !node.out[0].valid()) continue;
    const auto& w = graph.tensor(node.src[0]);
    const auto& x = graph.tensor(node.src[1]);
    const auto& y = graph.tensor(node.out[0]);
    const auto* wref = std::get_if<ir::WeightRef>(&w.binding);
    if (wref != nullptr && wref->layer != 0) continue;
    const std::uint64_t k = x.ne(0);
    const std::uint64_t n = w.ne(1);
    if (k == 0 || n == 0) continue;

    AutotuneShapeCandidate cand{
        .op = node.key,
        .weight_encoding = w.format.encoding,
        .weight_layout = w.format.layout,
        .weight_params = w.format.params,
        .input_encoding = x.format.encoding,
        .input_layout = x.format.layout,
        .output_encoding = y.format.encoding,
        .output_layout = y.format.layout,
        .k = k,
        .n = n,
        .weight_ref = wref != nullptr ? std::optional<ir::WeightRef>(*wref) : std::nullopt,
    };
    const bool duplicate = std::ranges::any_of(out, [&](const AutotuneShapeCandidate& existing) {
      return existing.op == cand.op && existing.weight_encoding == cand.weight_encoding &&
             existing.weight_layout == cand.weight_layout &&
             existing.weight_params == cand.weight_params &&
             existing.input_encoding == cand.input_encoding &&
             existing.output_encoding == cand.output_encoding && existing.k == cand.k &&
             existing.n == cand.n;
    });
    if (!duplicate) out.push_back(cand);
  }
  return out;
}

std::expected<AutotuneResult, std::string> RunStartupAutotune(
    const planner::SelectionView& selection, std::span<const AutotuneShapeCandidate> shapes,
    const CandidateTimer& timer, const AutotuneOptions& options) {
  if (!timer) {
    return std::unexpected("RunStartupAutotune requires a candidate timer");
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto elapsed_now_ms = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  AutotuneResult result;
  for (const auto& shape : shapes) {
    for (const std::uint64_t rows : options.rows_to_tune) {
      if (rows == 0) continue;
      if (options.max_total_ms > 0.0 && elapsed_now_ms() >= options.max_total_ms) {
        break;
      }

      // Build descriptors for SelectionView::Candidates so we race ONLY
      // candidates already numerically qualified by SelectionView (D-126/D-130).
      ir::TensorDesc w_desc{};
      w_desc.role = ir::Role::kWeight;
      w_desc.format = format::TensorFormat{
          .encoding = shape.weight_encoding,
          .params = shape.weight_params,
          .layout = shape.weight_layout,
          .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
      };
      ir::TensorDesc x_desc{};
      x_desc.role = ir::Role::kActivation;
      x_desc.format = format::TensorFormat{
          .encoding = shape.input_encoding,
          .layout = shape.input_layout,
          .shape = format::Shape{.ne = {shape.k, rows, 1, 1}, .rank = 2},
      };
      ir::TensorDesc y_desc{};
      y_desc.role = ir::Role::kActivation;
      y_desc.format = format::TensorFormat{
          .encoding = shape.output_encoding,
          .layout = shape.output_layout,
          .shape = format::Shape{.ne = {shape.n, rows, 1, 1}, .rank = 2},
      };
      const std::array<const ir::TensorDesc*, 2> sources = {&w_desc, &x_desc};
      const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
      const std::array<execution::OperandBinding, 2> bindings = {
          execution::OperandBinding{
              .source = execution::OperandSource::kWholeWeight,
              .stored = {.rank = 2, .stacked = 1, .expert_array = false},
          },
          execution::OperandBinding{.source = execution::OperandSource::kOther},
      };

      const auto candidates =
          selection.Candidates(shape.op, sources, outputs, {}, false, false, bindings);
      if (candidates.size() < 2) continue;

      ++result.shapes_tested;
      const std::string_view default_name = selection.registry().at(candidates[0]).name;
      const auto default_ms = timer(default_name, shape, rows);
      ++result.candidates_timed;
      if (!default_ms || *default_ms <= 0.0) continue;

      std::string_view best_name = default_name;
      double best_ms = *default_ms;
      for (std::size_t ci = 1; ci < candidates.size(); ++ci) {
        if (options.max_total_ms > 0.0 && elapsed_now_ms() >= options.max_total_ms) {
          break;
        }
        const std::string_view cand_name = selection.registry().at(candidates[ci]).name;
        const auto cand_ms = timer(cand_name, shape, rows);
        ++result.candidates_timed;
        if (cand_ms && *cand_ms > 0.0 && *cand_ms < best_ms) {
          best_ms = *cand_ms;
          best_name = cand_name;
        }
      }

      const double speedup = *default_ms / best_ms;
      if (best_name != default_name && speedup >= options.min_speedup) {
        execution::TunedShape win{};
        win.rows = static_cast<std::uint32_t>(rows);
        win.k = static_cast<std::uint32_t>(shape.k);
        win.n = static_cast<std::uint32_t>(shape.n);
        win.output_encoding = shape.output_encoding;
        win.weight_bits = shape.weight_params.k_bits;
        win.all_rows = false;
        const auto cb = format::CodebookOf(shape.weight_encoding, shape.weight_params);
        if (cb != format::Codebook::kNone) {
          win.weight_codebook = cb;
        }
        win.weight_encoding = shape.weight_encoding;
        win.measured_winner = true;
        result.tuned.Add(best_name, win, static_cast<float>(speedup));
        ++result.winners_found;
      }
    }
    if (options.max_total_ms > 0.0 && elapsed_now_ms() >= options.max_total_ms) {
      break;
    }
  }

  result.elapsed_ms = elapsed_now_ms();
  return result;
}

std::expected<AutotuneResult, std::string> MaybeRunStartupAutotune(
    const StartupAutotuneConfig& config, const planner::SelectionView& selection,
    std::span<const AutotuneShapeCandidate> shapes, const CandidateTimer& timer) {
  if (!config.enabled) {
    return AutotuneResult{};
  }
  return RunStartupAutotune(selection, shapes, timer, config.options);
}

namespace {

std::uint64_t AlignUp(std::uint64_t value, std::uint64_t alignment) {
  if (alignment <= 1) return value;
  const std::uint64_t rem = value % alignment;
  return rem == 0 ? value : value + (alignment - rem);
}

std::expected<void, std::string> WaitStreamFence(providers::DeviceExecution& execution,
                                                 providers::StreamId stream) {
  auto fence = execution.Record(stream);
  if (!fence) return std::unexpected("Record failed: " + fence.error().detail);
  for (;;) {
    auto state = execution.Query(*fence);
    if (!state) {
      (void)execution.Release(*fence);
      return std::unexpected("Query failed: " + state.error().detail);
    }
    if (*state == providers::FenceState::kComplete) break;
    std::this_thread::yield();
  }
  auto released = execution.Release(*fence);
  if (!released) return std::unexpected("Release failed: " + released.error().detail);
  return {};
}

std::expected<std::uint64_t, std::string> TotalPartsBytes(const format::TensorFormat& fmt) {
  auto parts = format::PartsOf(fmt);
  if (!parts) return std::unexpected("PartsOf failed for autotune shape");
  std::uint64_t total = 0;
  for (const auto& part : parts->parts()) {
    const std::uint64_t extent = AlignUp(std::max(part.bytes, part.readable), 256);
    if (__builtin_add_overflow(total, extent, &total)) {
      return std::unexpected("autotune part size overflow");
    }
  }
  return total;
}

}  // namespace

std::expected<AutotuneResult, std::string> RunBackendStartupAutotune(
    const StartupAutotuneConfig& config, const planner::DeviceFacts& device,
    const execution::Registry& registry, const planner::Policy& policy,
    std::span<const AutotuneShapeCandidate> shapes, providers::VmmProvider& memory,
    std::size_t device_class, providers::DeviceExecution& execution, providers::StreamId stream,
    const std::function<std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string>()>&
        make_probe_backend,
    const std::function<bool(std::uint64_t)>& charge,
    const std::function<void(std::uint64_t)>& release) {
  if (!config.enabled || shapes.empty() || registry.size() == 0 || device.arch == 0 ||
      device.device_class == "fake" || device.device_class == "cpu") {
    return AutotuneResult{};
  }
  if (!make_probe_backend || !charge || !release) {
    return std::unexpected("RunBackendStartupAutotune requires probe backend factory and funder");
  }

  // Strictly respect NumericalEvidence / policy via SelectionView.
  const planner::SelectionView selection(registry, device, policy, false, false);

  // Pre-scan shapes to see if any (shape, M) has >= 2 numerically qualified
  // candidates; if none do, skip probe backend creation and VMM allocation.
  constexpr std::uint64_t kMaxAutotuneWeightBytes = std::uint64_t{256} << 20U;
  constexpr std::uint64_t kAutotunePoolBytes = std::uint64_t{32} << 20U;
  std::vector<AutotuneShapeCandidate> raceable;
  std::uint64_t max_weight_bytes = 0;
  std::uint64_t max_act_bytes = 0;
  for (const auto& shape : shapes) {
    if (shape.op != ir::Primitive(ir::Op::kMatMul) || shape.k == 0 || shape.n == 0) continue;
    const format::TensorFormat w_fmt{
        .encoding = shape.weight_encoding,
        .params = shape.weight_params,
        .layout = shape.weight_layout,
        .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
    };
    auto w_bytes = TotalPartsBytes(w_fmt);
    if (!w_bytes || *w_bytes == 0 || *w_bytes > kMaxAutotuneWeightBytes) continue;

    bool has_race = false;
    for (const std::uint64_t rows : config.options.rows_to_tune) {
      if (rows == 0) continue;
      ir::TensorDesc w_desc{};
      w_desc.role = ir::Role::kWeight;
      w_desc.format = w_fmt;
      ir::TensorDesc x_desc{};
      x_desc.role = ir::Role::kActivation;
      x_desc.format = format::TensorFormat{
          .encoding = shape.input_encoding,
          .layout = shape.input_layout,
          .shape = format::Shape{.ne = {shape.k, rows, 1, 1}, .rank = 2},
      };
      ir::TensorDesc y_desc{};
      y_desc.role = ir::Role::kActivation;
      y_desc.format = format::TensorFormat{
          .encoding = shape.output_encoding,
          .layout = shape.output_layout,
          .shape = format::Shape{.ne = {shape.n, rows, 1, 1}, .rank = 2},
      };
      const std::array<const ir::TensorDesc*, 2> sources = {&w_desc, &x_desc};
      const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
      const std::array<execution::OperandBinding, 2> bindings = {
          execution::OperandBinding{
              .source = execution::OperandSource::kWholeWeight,
              .stored = {.rank = 2, .stacked = 1, .expert_array = false},
          },
          execution::OperandBinding{.source = execution::OperandSource::kOther},
      };
      const auto cands =
          selection.Candidates(shape.op, sources, outputs, {}, false, false, bindings);
      if (cands.size() < 2) continue;
      auto x_bytes = TotalPartsBytes(x_desc.format);
      auto y_bytes = TotalPartsBytes(y_desc.format);
      if (!x_bytes || !y_bytes) continue;
      has_race = true;
      max_weight_bytes = std::max(max_weight_bytes, *w_bytes);
      max_act_bytes = std::max(max_act_bytes, *x_bytes + *y_bytes + 4096);
    }
    if (has_race) raceable.push_back(shape);
  }
  if (raceable.empty()) {
    return AutotuneResult{};
  }

  auto probe_created = make_probe_backend();
  if (!probe_created) return std::unexpected(probe_created.error());
  std::unique_ptr<kernels::DeviceBackend> probe_backend = std::move(*probe_created);
  if (auto funded = probe_backend->FundConstruction(charge, release); !funded) {
    return std::unexpected(funded.error());
  }
  if (auto declared = probe_backend->Declare({}, charge, release); !declared) {
    return std::unexpected(declared.error());
  }

  const std::uint64_t granularity = std::max<std::uint64_t>(memory.Granularity().value(), 256);
  const std::uint64_t lib_ws_bytes = AlignUp(probe_backend->library_workspace_bytes(), 256);
  const std::uint64_t pers_ws_bytes = AlignUp(probe_backend->persistent_bytes(), 256);
  const std::uint64_t weight_bytes = AlignUp(max_weight_bytes, 256);
  const std::uint64_t act_bytes = AlignUp(max_act_bytes + (std::uint64_t{1} << 20U), 256);
  const std::uint64_t total_bytes = AlignUp(
      lib_ws_bytes + pers_ws_bytes + kAutotunePoolBytes + weight_bytes + act_bytes, granularity);

  auto reservation = memory.Reserve(base::Bytes(total_bytes));
  if (!reservation) return std::unexpected("autotune Reserve: " + reservation.error().detail);
  auto range = memory.RangeOf(*reservation);
  if (!range) {
    (void)memory.Free(*reservation);
    return std::unexpected("autotune RangeOf: " + range.error().detail);
  }
  auto backing = memory.Create(device_class, base::Bytes(total_bytes));
  if (!backing) {
    (void)memory.Free(*reservation);
    return std::unexpected("autotune Create: " + backing.error().detail);
  }
  bool mapped = false;
  bool workspaces_bound = false;
  bool stream_used = false;
  struct CleanupGuard {
    providers::VmmProvider& mem;
    providers::DeviceExecution& exec;
    providers::StreamId sid;
    std::unique_ptr<kernels::DeviceBackend>& backend;
    providers::ReservationId res;
    providers::BackingId back;
    std::uint64_t bytes;
    bool& mapped_ref;
    bool& bound_ref;
    bool& stream_ref;
    ~CleanupGuard() {
      if (stream_ref) {
        (void)WaitStreamFence(exec, sid);
      }
      if (bound_ref && backend) {
        backend->ReleaseWorkspaces();
      }
      backend.reset();
      if (mapped_ref) {
        (void)mem.Unmap(res, base::Bytes(0), base::Bytes(bytes));
      }
      (void)mem.Release(back);
      (void)mem.Free(res);
    }
  } cleanup{memory, execution, stream, probe_backend,    *reservation,
            *backing, total_bytes, mapped, workspaces_bound, stream_used};

  if (auto m = memory.Map(*reservation, base::Bytes(0), *backing); !m) {
    return std::unexpected("autotune Map: " + m.error().detail);
  }
  mapped = true;
  if (auto a = memory.SetAccess(*reservation, base::Bytes(0), base::Bytes(total_bytes),
                                providers::Access::kReadWrite);
      !a) {
    return std::unexpected("autotune SetAccess: " + a.error().detail);
  }

  const std::uint64_t base_addr = range->base;
  const std::uint64_t lib_ws_addr = base_addr;
  const std::uint64_t pers_ws_addr = lib_ws_addr + lib_ws_bytes;
  const std::uint64_t pool_addr = pers_ws_addr + pers_ws_bytes;
  const std::uint64_t weight_addr = pool_addr + kAutotunePoolBytes;
  const std::uint64_t act_addr = weight_addr + weight_bytes;

  // Zero-fill weight and activation buffers so all quantized scales/values are finite.
  if (auto native = execution.Submission(stream); native) {
    const auto filled = providers::FillAsync(
        *native, reinterpret_cast<void*>(weight_addr), 0,
        static_cast<std::size_t>(weight_bytes + act_bytes));
    if (!filled.ok()) {
      return std::unexpected(std::format("autotune FillAsync: {}", filled.text()));
    }
    stream_used = true;
    if (auto waited = WaitStreamFence(execution, stream); !waited) {
      return std::unexpected(waited.error());
    }
  } else {
    return std::unexpected("autotune Submission: " + native.error().detail);
  }

  std::vector<std::uint64_t> workspaces{lib_ws_addr};
  if (probe_backend->persistent_bytes() != 0) {
    workspaces.push_back(pers_ws_addr);
  }
  if (auto bound = probe_backend->BindWorkspaces(workspaces); !bound) {
    return std::unexpected("autotune BindWorkspaces: " + bound.error());
  }
  workspaces_bound = true;

  const auto step_backend = probe_backend->Backend();
  const auto& effective_backend = step_backend.owner ? step_backend.owner->backend() : step_backend;
  if (!effective_backend.lower) {
    return std::unexpected("autotune probe backend has no lowerer");
  }
  const auto& probe_registry = probe_backend->registry();
  const auto& probe_device = probe_backend->device();

  const CandidateTimer timer = [&](std::string_view impl_name, const AutotuneShapeCandidate& shape,
                                   std::uint64_t rows) -> std::expected<double, std::string> {
    const format::TensorFormat w_fmt{
        .encoding = shape.weight_encoding,
        .params = shape.weight_params,
        .layout = shape.weight_layout,
        .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
    };
    const format::TensorFormat x_fmt{
        .encoding = shape.input_encoding,
        .layout = shape.input_layout,
        .shape = format::Shape{.ne = {shape.k, rows, 1, 1}, .rank = 2},
    };
    auto parts = format::PartsOf(w_fmt);
    if (!parts) return std::unexpected("PartsOf failed");

    std::array<std::pair<format::PartRole, std::uint64_t>, format::PartList::kMax> part_addrs{};
    std::size_t part_count = 0;
    std::uint64_t cur_addr = weight_addr;
    for (const auto& part : parts->parts()) {
      part_addrs[part_count++] = {part.role, cur_addr};
      cur_addr += AlignUp(std::max(part.bytes, part.readable), 256);
    }
    if (cur_addr > weight_addr + weight_bytes) {
      return std::unexpected("weight exceeds autotune buffer");
    }

    ir::Builder builder;
    builder.SetOwner(0);
    const ir::WeightRef wref =
        shape.weight_ref.value_or(ir::WeightRef{.component = 0, .layer = 0});
    const auto w_id = builder.Weight(w_fmt, wref);
    const auto x_id = builder.Input(x_fmt);
    const auto y_id = builder.MatMul(w_id, x_id);
    builder.Output(y_id);
    auto graph = std::move(builder).Finish();
    if (!graph) return std::unexpected("autotune graph build failed: " + graph.error().detail);

    // Pin this single candidate via DeviceFacts::tuned so planner::Plan selects
    // it while still enforcing all NumericalEvidence and policy constraints.
    planner::DeviceFacts tuned_facts = probe_device;
    execution::TunedShape pin{};
    pin.implementation = impl_name;
    pin.rows = static_cast<std::uint32_t>(rows);
    pin.k = static_cast<std::uint32_t>(shape.k);
    pin.n = static_cast<std::uint32_t>(shape.n);
    pin.output_encoding = shape.output_encoding;
    pin.weight_bits = shape.weight_params.k_bits;
    pin.all_rows = false;
    const auto cb = format::CodebookOf(shape.weight_encoding, shape.weight_params);
    if (cb != format::Codebook::kNone) pin.weight_codebook = cb;
    pin.weight_encoding = shape.weight_encoding;
    pin.measured_winner = true;
    tuned_facts.tuned.push_back(pin);

    auto plan = planner::Plan(std::move(*graph), probe_registry, tuned_facts, policy);
    if (!plan) return std::unexpected("autotune Plan failed: " + plan.error().detail);
    if (plan->steps.size() != 1 ||
        probe_registry.at(plan->steps[0].implementation).name != impl_name) {
      return std::unexpected("candidate was not selected by planner::Plan");
    }
    if (plan->placement.extent > act_bytes) {
      return std::unexpected("plan activations exceed autotune buffer");
    }

    kernels::Addresses addresses{};
    addresses.weight = [part_addrs, part_count](const ir::WeightRef&,
                                                format::PartRole role) -> std::uint64_t {
      for (std::size_t i = 0; i < part_count; ++i) {
        if (part_addrs[i].first == role) return part_addrs[i].second;
      }
      return 0;
    };
    addresses.weight_alignment = addresses.weight;
    addresses.activations = act_addr;
    addresses.activation_bytes = act_bytes;
    addresses.activation_alignment = 256;

    const components::GraphBuildIO io{plan->graph, {}, {}, {}};
    auto program = effective_backend.lower(kernels::LowerInput{*plan, io, addresses});
    if (!program) return std::unexpected("autotune lower failed: " + program.error());
    if ((*program)->pool_bytes() > kAutotunePoolBytes) {
      return std::unexpected("candidate pool exceeds autotune buffer");
    }
    auto step_launch = probe_backend->Launch(
        {.base = pool_addr, .size = base::Bytes(kAutotunePoolBytes)}, /*allow_lanes=*/false);
    if (!step_launch) return std::unexpected("autotune Launch failed: " + step_launch.error());
    if (auto bound = (*program)->Bind(**step_launch); !bound) {
      return std::unexpected("autotune Bind failed: " + bound.error().detail);
    }

    stream_used = true;
    return TimeOnDeviceStream(
        execution, stream, config.options.warmup_runs, config.options.timed_runs,
        [&](providers::NativeStream native_stream) -> std::expected<void, std::string> {
          auto ran = (*program)->Run(**step_launch, native_stream);
          if (!ran) return std::unexpected(ran.error().detail);
          return {};
        });
  };

  return RunStartupAutotune(selection, raceable, timer, config.options);
}

}  // namespace llmp::runtime
