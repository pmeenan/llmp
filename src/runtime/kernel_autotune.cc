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

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "planner/select.h"
#include "providers/device_execution.h"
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
      if (!state) return std::unexpected("Query failed: " + state.error().detail);
      if (*state == providers::FenceState::kComplete) break;
      std::this_thread::yield();
    }
    auto released = execution.Release(*fence);
    if (!released) return std::unexpected("Release failed: " + released.error().detail);
    return {};
  };

  for (std::uint32_t w = 0; w < warmup_runs; ++w) {
    auto native = execution.Submission(stream);
    if (!native) return std::unexpected("warmup Submission failed: " + native.error().detail);
    auto launch_status = launch(*native);
    if (!launch_status) return std::unexpected(launch_status.error());
    if (auto waited = wait_stream(); !waited) return std::unexpected(waited.error());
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
    auto launch_status = launch(*native);
    if (!launch_status) return std::unexpected(launch_status.error());
    const auto rec_end = providers::RecordTimingMark(*end_mark, *native);
    if (!rec_end.ok()) {
      return std::unexpected(std::format("RecordTimingMark(end): {}", rec_end.text()));
    }
    if (auto waited = wait_stream(); !waited) return std::unexpected(waited.error());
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
        win.rows = rows;
        win.k = shape.k;
        win.n = shape.n;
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

}  // namespace llmp::runtime
