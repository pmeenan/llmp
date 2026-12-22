// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/kernel_autotune.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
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
#include "base/json.h"
#include "base/process_retention.h"
#include "base/sha256.h"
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
#include "platform/files.h"
#include "platform/kept_files.h"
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

void OwnedTunedShapes::MergeFrom(const OwnedTunedShapes& other) {
  if (other.empty()) return;
  if (!storage_) storage_ = std::make_unique<Storage>();
  const auto other_shapes = other.shapes();
  const auto other_speedups = other.speedups();
  for (std::size_t i = 0; i < other_shapes.size(); ++i) {
    const auto& incoming = other_shapes[i];
    const float incoming_speedup = i < other_speedups.size() ? other_speedups[i] : 1.0F;
    bool replaced = false;
    for (std::size_t j = 0; j < storage_->shapes.size(); ++j) {
      const auto& existing = storage_->shapes[j];
      if (existing.rows == incoming.rows && existing.k == incoming.k && existing.n == incoming.n &&
          existing.output_encoding == incoming.output_encoding &&
          existing.weight_bits == incoming.weight_bits && existing.all_rows == incoming.all_rows &&
          existing.weight_codebook == incoming.weight_codebook &&
          existing.weight_encoding == incoming.weight_encoding && existing.op == incoming.op &&
          existing.heads == incoming.heads && existing.kv_heads == incoming.kv_heads &&
          existing.kv_len == incoming.kv_len && existing.experts == incoming.experts &&
          existing.active_experts == incoming.active_experts &&
          existing.glu_kind == incoming.glu_kind) {
        auto owned = std::make_unique<std::string>(incoming.implementation);
        execution::TunedShape updated = incoming;
        updated.implementation = *owned;
        storage_->names[j] = std::move(owned);
        storage_->shapes[j] = updated;
        storage_->speedups[j] = incoming_speedup;
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      Add(incoming.implementation, incoming, incoming_speedup);
    }
  }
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

std::uint64_t EffectiveStartupMetadataCap(std::uint64_t raw_cap, bool open_for_setup,
                                          std::uint64_t host_counted, std::uint64_t token_charged,
                                          std::uint64_t request_charged) {
  if (!open_for_setup) return raw_cap;
  std::uint64_t charged = host_counted;
  if (__builtin_add_overflow(charged, token_charged, &charged) ||
      __builtin_add_overflow(charged, request_charged, &charged) || charged >= raw_cap) {
    return 0;
  }
  return raw_cap - charged;
}

bool TryReserveStartupAutotuneBudget(std::uint64_t node_budget, std::uint64_t startup_cap,
                                     std::uint64_t occupancy, std::uint64_t host_counted,
                                     std::uint64_t token_charged, std::uint64_t request_charged,
                                     std::uint64_t bytes,
                                     const std::function<bool(std::uint64_t)>& try_charge_host) {
  if (!try_charge_host) return false;
  if (node_budget == 0 && startup_cap > 0 && bytes > 0) {
    if (occupancy > startup_cap) return false;
    std::uint64_t remaining = startup_cap - occupancy;
    if (host_counted > remaining) return false;
    remaining -= host_counted;
    if (token_charged > remaining) return false;
    remaining -= token_charged;
    if (request_charged > remaining) return false;
    remaining -= request_charged;
    if (bytes > remaining) return false;
  }
  return try_charge_host(bytes);
}

namespace {

std::expected<void, std::string> WaitTrackedStreamFences(
    providers::DeviceExecution& execution, providers::StreamId stream,
    std::vector<providers::FenceId>& pending_fences, bool& unfenced_work) {
  if (unfenced_work) {
    auto fence = execution.Record(stream);
    if (!fence) return std::unexpected("Record failed: " + fence.error().detail);
    pending_fences.push_back(*fence);
    unfenced_work = false;
  }
  while (!pending_fences.empty()) {
    const providers::FenceId fence = pending_fences.front();
    for (;;) {
      auto state = execution.Query(fence);
      if (!state) {
        // Keep `fence` in `pending_fences` without calling Release on an
        // incomplete fence so a subsequent retry can complete and release it.
        return std::unexpected("Query failed: " + state.error().detail);
      }
      if (*state == providers::FenceState::kComplete) break;
      std::this_thread::yield();
    }
    auto released = execution.Release(fence);
    if (!released) {
      return std::unexpected("Release failed: " + released.error().detail);
    }
    pending_fences.erase(pending_fences.begin());
  }
  return {};
}

std::expected<double, std::string> TimeOnDeviceStreamTracked(
    providers::DeviceExecution& execution, providers::StreamId stream, std::uint32_t warmup_runs,
    std::uint32_t timed_runs,
    const std::function<std::expected<void, std::string>(providers::NativeStream)>& launch,
    std::vector<providers::FenceId>& pending_fences, bool& unfenced_work, bool* stream_idle_in_out,
    bool* fence_failed_out, std::vector<providers::TimingMark>* pending_marks = nullptr) {
  const bool incoming_idle = (stream_idle_in_out != nullptr)
                                 ? (*stream_idle_in_out && !unfenced_work && pending_fences.empty())
                                 : false;
  if (stream_idle_in_out != nullptr) *stream_idle_in_out = incoming_idle;
  if (fence_failed_out != nullptr) *fence_failed_out = false;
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

  bool marks_recorded = false;
  bool work_submitted_here = false;
  bool stream_idle = incoming_idle;
  bool fence_failed = false;

  // Declared before PendingSyncGuard so ~MarkGuard() runs AFTER
  // ~PendingSyncGuard() finishes its final drain attempt.
  struct MarkGuard {
    providers::TimingMark a;
    providers::TimingMark b;
    const bool& recorded;
    const bool& unfenced;
    const std::vector<providers::FenceId>& fences;
    std::vector<providers::TimingMark>* deferred_marks;
    ~MarkGuard() {
      if (!recorded || (!unfenced && fences.empty())) {
        providers::DestroyTimingMark(b);
        providers::DestroyTimingMark(a);
      } else if (deferred_marks != nullptr) {
        // Defer destroy-vs-retain until the outer drain completes so a
        // recovered outer fence destroys the marks instead of leaking them.
        if (b.handle != nullptr) deferred_marks->push_back(b);
        if (a.handle != nullptr) deferred_marks->push_back(a);
      } else {
        // Timing marks may still be referenced by queued stream work: keep
        // them alive until process teardown rather than destroying them.
        base::RetainForProcess(b.handle);
        base::RetainForProcess(a.handle);
      }
    }
  } guard{*begin_mark, *end_mark, marks_recorded, unfenced_work, pending_fences, pending_marks};

  struct PendingSyncGuard {
    providers::DeviceExecution& exec;
    providers::StreamId sid;
    std::vector<providers::FenceId>& fences;
    bool& unfenced;
    bool& submitted_here;
    bool& idle;
    bool& fence_failed_ref;
    bool* idle_out;
    bool* fence_failed_out_ptr;
    ~PendingSyncGuard() {
      if (submitted_here || !fences.empty()) {
        if (WaitTrackedStreamFences(exec, sid, fences, unfenced)) {
          submitted_here = false;
          idle = true;
          fence_failed_ref = false;
        } else {
          idle = false;
          fence_failed_ref = true;
        }
      }
      if (idle_out != nullptr) {
        *idle_out = idle && !submitted_here && !unfenced && fences.empty();
      }
      if (fence_failed_out_ptr != nullptr) {
        *fence_failed_out_ptr = fence_failed_ref;
      }
    }
  } sync_guard{execution,   stream,       pending_fences,     unfenced_work,   work_submitted_here,
               stream_idle, fence_failed, stream_idle_in_out, fence_failed_out};

  for (std::uint32_t w = 0; w < warmup_runs; ++w) {
    auto native = execution.Submission(stream);
    if (!native) return std::unexpected("warmup Submission failed: " + native.error().detail);
    work_submitted_here = true;
    unfenced_work = true;
    stream_idle = false;
    auto launch_status = launch(*native);
    if (!launch_status) return std::unexpected(launch_status.error());
    if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
        !waited) {
      fence_failed = true;
      return std::unexpected(waited.error());
    }
    work_submitted_here = false;
    stream_idle = true;
  }

  std::vector<double> samples;
  samples.reserve(timed_runs);
  for (std::uint32_t r = 0; r < timed_runs; ++r) {
    auto native = execution.Submission(stream);
    if (!native) return std::unexpected("timed Submission failed: " + native.error().detail);
    work_submitted_here = true;
    unfenced_work = true;
    stream_idle = false;
    marks_recorded = true;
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
    if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
        !waited) {
      fence_failed = true;
      return std::unexpected(waited.error());
    }
    work_submitted_here = false;
    stream_idle = true;
    auto ms = providers::ElapsedMilliseconds(*begin_mark, *end_mark);
    if (!ms) {
      return std::unexpected(std::format("ElapsedMilliseconds: {}", ms.error().text()));
    }
    samples.push_back(static_cast<double>(*ms));
  }
  std::ranges::sort(samples);
  return samples[samples.size() / 2];
}

}  // namespace

std::expected<double, std::string> TimeOnDeviceStream(
    providers::DeviceExecution& execution, providers::StreamId stream, std::uint32_t warmup_runs,
    std::uint32_t timed_runs,
    const std::function<std::expected<void, std::string>(providers::NativeStream)>& launch) {
  std::vector<providers::FenceId> pending_fences;
  bool unfenced_work = false;
  return TimeOnDeviceStreamTracked(execution, stream, warmup_runs, timed_runs, launch,
                                   pending_fences, unfenced_work, nullptr, nullptr);
}

std::vector<AutotuneShapeCandidate> ExtractLayer0AutotuneShapes(const ir::Graph& graph) {
  std::vector<AutotuneShapeCandidate> out;
  bool seen_layer0_attention = false;
  const auto append_unique = [&](const AutotuneShapeCandidate& cand) {
    const bool duplicate = std::ranges::any_of(out, [&](const AutotuneShapeCandidate& existing) {
      return existing.op == cand.op && existing.weight_encoding == cand.weight_encoding &&
             existing.weight_layout == cand.weight_layout &&
             existing.weight_params == cand.weight_params &&
             existing.input_encoding == cand.input_encoding &&
             existing.output_encoding == cand.output_encoding && existing.k == cand.k &&
             existing.n == cand.n && existing.glu_kind == cand.glu_kind &&
             existing.experts == cand.experts && existing.active_experts == cand.active_experts &&
             existing.heads == cand.heads && existing.kv_heads == cand.kv_heads &&
             existing.kv_len == cand.kv_len;
    });
    if (!duplicate) out.push_back(cand);
  };

  const auto read_glu_kind = [&](const ir::Node& node) -> ir::GluKind {
    return node.Params<ir::GluParams>().kind;
  };
  const auto unary_to_glu_kind = [&](const ir::Node& node) -> std::optional<ir::GluKind> {
    switch (node.Params<ir::UnaryParams>().fn) {
      case ir::UnaryFn::kSilu:
        return ir::GluKind::kSwiGlu;
      case ir::UnaryFn::kGeluErf:
        return ir::GluKind::kGeGluErf;
      case ir::UnaryFn::kGeluTanh:
        return ir::GluKind::kGeGluTanh;
      case ir::UnaryFn::kSigmoid:
        return ir::GluKind::kSigmoidMul;
      default:
        return std::nullopt;
    }
  };

  const auto nodes = graph.nodes();
  const auto producer_of = [&](ir::TensorId tid) -> const ir::Node* {
    if (!tid.valid() || tid.v >= graph.tensor_count()) return nullptr;
    const ir::NodeId nid = graph.producer(tid);
    if (!nid.valid() || nid.v >= nodes.size()) return nullptr;
    return &graph.node(nid);
  };
  const auto unwrap_matmul_or_bias = [&](ir::TensorId tid) -> const ir::Node* {
    const ir::Node* n = producer_of(tid);
    if (n == nullptr) return nullptr;
    if (n->key == ir::Primitive(ir::Op::kAdd) && n->nsrc >= 2) {
      const ir::Node* lhs = producer_of(n->src[0]);
      if (lhs != nullptr && lhs->key == ir::Primitive(ir::Op::kMatMul)) return lhs;
      const ir::Node* rhs = producer_of(n->src[1]);
      if (rhs != nullptr && rhs->key == ir::Primitive(ir::Op::kMatMul)) return rhs;
    }
    return n->key == ir::Primitive(ir::Op::kMatMul) ? n : nullptr;
  };
  const auto try_append_synthesized_glu = [&](const ir::Node* gate_mm, const ir::Node* up_mm,
                                              const ir::TensorDesc& out_desc,
                                              ir::GluKind glu_kind) {
    if (gate_mm == nullptr || up_mm == nullptr || gate_mm == up_mm) return;
    if (gate_mm->nsrc < 2 || up_mm->nsrc < 2) return;
    if (!gate_mm->src[0].valid() || !gate_mm->src[1].valid() || !up_mm->src[0].valid() ||
        !up_mm->src[1].valid()) {
      return;
    }
    if (gate_mm->src[1] != up_mm->src[1]) return;
    const auto& wg = graph.tensor(gate_mm->src[0]);
    const auto& wu = graph.tensor(up_mm->src[0]);
    const auto& x = graph.tensor(gate_mm->src[1]);
    if (!(wg.format == wu.format)) return;
    const auto* wref = std::get_if<ir::WeightRef>(&wg.binding);
    if (wref != nullptr && wref->layer != 0) return;
    const auto* uref = std::get_if<ir::WeightRef>(&wu.binding);
    if (uref != nullptr && uref->layer != 0) return;
    const std::uint64_t k = x.ne(0);
    const std::uint64_t n = wg.ne(1);
    if (k == 0 || n == 0) return;
    append_unique(AutotuneShapeCandidate{
        .op = ir::Fused(ir::FusedKind::kMatMulGlu),
        .weight_encoding = wg.format.encoding,
        .weight_layout = wg.format.layout,
        .weight_params = wg.format.params,
        .input_encoding = x.format.encoding,
        .input_layout = x.format.layout,
        .output_encoding = out_desc.format.encoding,
        .output_layout = out_desc.format.layout,
        .k = k,
        .n = n,
        .weight_ref = wref != nullptr ? std::optional<ir::WeightRef>(*wref) : std::nullopt,
        .up_weight_ref = uref != nullptr ? std::optional<ir::WeightRef>(*uref) : std::nullopt,
        .glu_kind = glu_kind,
    });
  };
  for (const auto& node : nodes) {
    if (node.key == ir::Primitive(ir::Op::kMatMul) && node.nsrc >= 2 && node.nout >= 1) {
      if (!node.src[0].valid() || !node.src[1].valid() || !node.out[0].valid()) continue;
      const auto& w = graph.tensor(node.src[0]);
      const auto& x = graph.tensor(node.src[1]);
      const auto& y = graph.tensor(node.out[0]);
      const auto* wref = std::get_if<ir::WeightRef>(&w.binding);
      if (wref != nullptr && wref->layer != 0) continue;
      const std::uint64_t k = x.ne(0);
      const std::uint64_t n = w.ne(1);
      if (k == 0 || n == 0) continue;
      append_unique(AutotuneShapeCandidate{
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
      });
    } else if (node.key == ir::Fused(ir::FusedKind::kMatMulGlu) && node.nsrc >= 3 &&
               node.nout >= 1) {
      if (!node.src[0].valid() || !node.src[1].valid() || !node.src[2].valid() ||
          !node.out[0].valid()) {
        continue;
      }
      const auto& w = graph.tensor(node.src[0]);
      const auto& wu = graph.tensor(node.src[1]);
      const auto& x = graph.tensor(node.src[2]);
      const auto& y = graph.tensor(node.out[0]);
      const auto* wref = std::get_if<ir::WeightRef>(&w.binding);
      if (wref != nullptr && wref->layer != 0) continue;
      const auto* uref = std::get_if<ir::WeightRef>(&wu.binding);
      if (uref != nullptr && uref->layer != 0) continue;
      const std::uint64_t k = x.ne(0);
      const std::uint64_t n = w.ne(1);
      if (k == 0 || n == 0) continue;
      append_unique(AutotuneShapeCandidate{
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
          .up_weight_ref = uref != nullptr ? std::optional<ir::WeightRef>(*uref) : std::nullopt,
          .glu_kind = read_glu_kind(node),
      });
    } else if (node.key == ir::Primitive(ir::Op::kMatMulId) && node.nsrc >= 3 && node.nout >= 1) {
      if (!node.src[0].valid() || !node.src[1].valid() || !node.src[2].valid() ||
          !node.out[0].valid()) {
        continue;
      }
      const auto& w = graph.tensor(node.src[0]);
      const auto& x = graph.tensor(node.src[1]);
      const auto& ids = graph.tensor(node.src[2]);
      const auto& y = graph.tensor(node.out[0]);
      const auto* wref = std::get_if<ir::WeightRef>(&w.binding);
      if (wref != nullptr && wref->layer != 0) continue;
      const std::uint64_t k = x.ne(0);
      const std::uint64_t n = w.ne(1);
      const std::uint64_t experts = std::max<std::uint64_t>(w.ne(2), 1);
      const std::uint64_t active = std::max<std::uint64_t>(ids.ne(0), 1);
      if (k == 0 || n == 0) continue;
      append_unique(AutotuneShapeCandidate{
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
          .experts = experts,
          .active_experts = active,
      });
    } else if (node.key == ir::Primitive(ir::Op::kAttention) && !seen_layer0_attention &&
               node.nsrc >= 3 && node.nout >= 1) {
      if (!node.src[0].valid() || !node.src[1].valid() || !node.src[2].valid() ||
          !node.out[0].valid()) {
        continue;
      }
      const auto& q = graph.tensor(node.src[0]);
      const auto& kt = graph.tensor(node.src[1]);
      const auto& v = graph.tensor(node.src[2]);
      const auto& y = graph.tensor(node.out[0]);
      const std::uint64_t dk = q.ne(0);
      const std::uint64_t dv = v.ne(0);
      const std::uint64_t heads = std::max<std::uint64_t>(q.ne(2), 1);
      const std::uint64_t kv_heads = std::max<std::uint64_t>(kt.ne(2), 1);
      const std::uint64_t kv_len_raw = std::max<std::uint64_t>(kt.ne(1), 256);
      const std::uint64_t kv_len = ((kv_len_raw + 255) / 256) * 256;
      if (dk == 0 || dv == 0) continue;
      seen_layer0_attention = true;
      append_unique(AutotuneShapeCandidate{
          .op = node.key,
          .weight_encoding = kt.format.encoding,
          .weight_layout = kt.format.layout,
          .weight_params = kt.format.params,
          .input_encoding = q.format.encoding,
          .input_layout = q.format.layout,
          .output_encoding = y.format.encoding,
          .output_layout = y.format.layout,
          .k = dk,
          .n = dv,
          .heads = heads,
          .kv_heads = kv_heads,
          .kv_len = kv_len,
      });
    } else if (node.key == ir::Primitive(ir::Op::kGlu) && node.nsrc >= 2 && node.nout >= 1 &&
               node.out[0].valid()) {
      // Synthesize fused kMatMulGlu candidate from un-fused layer-0 gate+up MatMul pair.
      try_append_synthesized_glu(unwrap_matmul_or_bias(node.src[0]),
                                 unwrap_matmul_or_bias(node.src[1]), graph.tensor(node.out[0]),
                                 read_glu_kind(node));
    } else if (node.key == ir::Primitive(ir::Op::kMul) && node.nsrc >= 2 && node.nout >= 1 &&
               node.out[0].valid()) {
      const auto unwrap_act_mm =
          [&](ir::TensorId tid) -> std::pair<const ir::Node*, std::optional<ir::GluKind>> {
        const ir::Node* act = producer_of(tid);
        if (act != nullptr && act->key == ir::Primitive(ir::Op::kUnary) && act->nsrc >= 1) {
          const auto kind = unary_to_glu_kind(*act);
          if (!kind) return {nullptr, std::nullopt};
          return {unwrap_matmul_or_bias(act->src[0]), kind};
        }
        return {nullptr, std::nullopt};
      };
      if (const auto [g0, kind0] = unwrap_act_mm(node.src[0]); g0 != nullptr && kind0) {
        try_append_synthesized_glu(g0, unwrap_matmul_or_bias(node.src[1]),
                                   graph.tensor(node.out[0]), *kind0);
      } else if (const auto [g1, kind1] = unwrap_act_mm(node.src[1]); g1 != nullptr && kind1) {
        try_append_synthesized_glu(g1, unwrap_matmul_or_bias(node.src[0]),
                                   graph.tensor(node.out[0]), *kind1);
      }
    }
  }
  return out;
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
             existing.n == cand.n && existing.experts == cand.experts &&
             existing.active_experts == cand.active_experts && existing.heads == cand.heads &&
             existing.kv_heads == cand.kv_heads;
    });
    if (!duplicate) out.push_back(cand);
  }
  return out;
}

namespace {

std::uint64_t AlignUp(std::uint64_t value, std::uint64_t alignment) {
  if (alignment <= 1) return value;
  const std::uint64_t rem = value % alignment;
  return rem == 0 ? value : value + (alignment - rem);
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

bool IsAutotuneOpSupported(ir::OpKey op) {
  return op == ir::Primitive(ir::Op::kMatMul) || op == ir::Fused(ir::FusedKind::kMatMulGlu) ||
         op == ir::Primitive(ir::Op::kMatMulId) || op == ir::Primitive(ir::Op::kAttention);
}

ir::TensorDesc MakeAutotuneTensorDesc(ir::Role role, format::TensorFormat fmt) {
  ir::TensorDesc desc{};
  desc.role = role;
  desc.format = fmt;
  desc.nb = ir::NaturalStrides(desc.format);
  return desc;
}

std::vector<std::size_t> QueryCandidatesForShape(const planner::SelectionView& selection,
                                                 const AutotuneShapeCandidate& shape,
                                                 std::uint64_t rows) {
  if (shape.op == ir::Primitive(ir::Op::kMatMul)) {
    const ir::TensorDesc w_desc = MakeAutotuneTensorDesc(
        ir::Role::kWeight, format::TensorFormat{
                               .encoding = shape.weight_encoding,
                               .params = shape.weight_params,
                               .layout = shape.weight_layout,
                               .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
                           });
    const ir::TensorDesc x_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = shape.input_encoding,
                                   .layout = shape.input_layout,
                                   .shape = format::Shape{.ne = {shape.k, rows, 1, 1}, .rank = 2},
                               });
    const ir::TensorDesc y_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = shape.output_encoding,
                                   .layout = shape.output_layout,
                                   .shape = format::Shape{.ne = {shape.n, rows, 1, 1}, .rank = 2},
                               });
    const std::array<const ir::TensorDesc*, 2> sources = {&w_desc, &x_desc};
    const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
    const std::array<execution::OperandBinding, 2> bindings = {
        execution::OperandBinding{
            .source = execution::OperandSource::kWholeWeight,
            .stored = {.rank = 2, .stacked = 1, .expert_array = false},
        },
        execution::OperandBinding{.source = execution::OperandSource::kOther},
    };
    return selection.Candidates(shape.op, sources, outputs, {}, false, false, bindings);
  }
  if (shape.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
    const ir::TensorDesc w_gate_desc = MakeAutotuneTensorDesc(
        ir::Role::kWeight, format::TensorFormat{
                               .encoding = shape.weight_encoding,
                               .params = shape.weight_params,
                               .layout = shape.weight_layout,
                               .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
                           });
    const ir::TensorDesc w_up_desc = MakeAutotuneTensorDesc(
        ir::Role::kWeight, format::TensorFormat{
                               .encoding = shape.weight_encoding,
                               .params = shape.weight_params,
                               .layout = shape.weight_layout,
                               .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
                           });
    const ir::TensorDesc x_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = shape.input_encoding,
                                   .layout = shape.input_layout,
                                   .shape = format::Shape{.ne = {shape.k, rows, 1, 1}, .rank = 2},
                               });
    const ir::TensorDesc y_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = shape.output_encoding,
                                   .layout = shape.output_layout,
                                   .shape = format::Shape{.ne = {shape.n, rows, 1, 1}, .rank = 2},
                               });
    const std::array<const ir::TensorDesc*, 3> sources = {&w_gate_desc, &w_up_desc, &x_desc};
    const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
    const std::array<execution::OperandBinding, 3> bindings = {
        execution::OperandBinding{
            .source = execution::OperandSource::kWholeWeight,
            .stored = {.rank = 2, .stacked = 1, .expert_array = false},
        },
        execution::OperandBinding{
            .source = execution::OperandSource::kWholeWeight,
            .stored = {.rank = 2, .stacked = 1, .expert_array = false},
        },
        execution::OperandBinding{.source = execution::OperandSource::kOther},
    };
    const ir::GluParams glu_params{.kind = shape.glu_kind};
    return selection.Candidates(shape.op, sources, outputs, ir::ToBytes(glu_params), false, false,
                                bindings);
  }
  if (shape.op == ir::Primitive(ir::Op::kMatMulId)) {
    const std::uint64_t experts = std::max<std::uint64_t>(shape.experts, 1);
    const std::uint64_t active = std::max<std::uint64_t>(shape.active_experts, 1);
    const ir::TensorDesc w_desc = MakeAutotuneTensorDesc(
        ir::Role::kWeight,
        format::TensorFormat{
            .encoding = shape.weight_encoding,
            .params = shape.weight_params,
            .layout = shape.weight_layout,
            .shape = format::Shape{.ne = {shape.k, shape.n, experts, 1}, .rank = 3},
        });
    const ir::TensorDesc x_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = shape.input_encoding,
                                   .layout = shape.input_layout,
                                   .shape = format::Shape{.ne = {shape.k, 1, rows, 1}, .rank = 3},
                               });
    const ir::TensorDesc ids_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation, format::TensorFormat{
                                   .encoding = format::Encoding::kI32,
                                   .layout = format::Layout::kDense,
                                   .shape = format::Shape{.ne = {active, rows, 1, 1}, .rank = 2},
                               });
    const ir::TensorDesc y_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = shape.output_encoding,
            .layout = shape.output_layout,
            .shape = format::Shape{.ne = {shape.n, active, rows, 1}, .rank = 3},
        });
    const std::array<const ir::TensorDesc*, 3> sources = {&w_desc, &x_desc, &ids_desc};
    const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
    const std::array<execution::OperandBinding, 3> bindings = {
        execution::OperandBinding{
            .source = execution::OperandSource::kWholeWeight,
            .stored = {.rank = 3,
                       .stacked = static_cast<std::uint8_t>(std::min<std::uint64_t>(experts, 255)),
                       .expert_array = true},
        },
        execution::OperandBinding{.source = execution::OperandSource::kOther},
        execution::OperandBinding{.source = execution::OperandSource::kOther},
    };
    return selection.Candidates(shape.op, sources, outputs, {}, false, false, bindings);
  }
  if (shape.op == ir::Primitive(ir::Op::kAttention)) {
    const std::uint64_t heads = std::max<std::uint64_t>(shape.heads, 1);
    const std::uint64_t kv_heads = std::max<std::uint64_t>(shape.kv_heads, 1);
    const std::uint64_t kv_len = std::max<std::uint64_t>(shape.kv_len, rows);
    const ir::TensorDesc q_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = shape.input_encoding,
            .layout = shape.input_layout,
            .shape = format::Shape{.ne = {shape.k, rows, heads, 1}, .rank = 4},
        });
    const ir::TensorDesc k_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = shape.weight_encoding,
            .params = shape.weight_params,
            .layout = shape.weight_layout,
            .shape = format::Shape{.ne = {shape.k, kv_len, kv_heads, 1}, .rank = 4},
        });
    const ir::TensorDesc v_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = shape.weight_encoding,
            .params = shape.weight_params,
            .layout = shape.weight_layout,
            .shape = format::Shape{.ne = {shape.n, kv_len, kv_heads, 1}, .rank = 4},
        });
    const std::uint64_t mask_rows = AlignUp(rows, 32);
    const ir::TensorDesc mask_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = format::Encoding::kF16,
            .layout = format::Layout::kDense,
            .shape = format::Shape{.ne = {kv_len, mask_rows, 1, 1}, .rank = 4},
        });
    const ir::TensorDesc y_desc = MakeAutotuneTensorDesc(
        ir::Role::kActivation,
        format::TensorFormat{
            .encoding = shape.output_encoding,
            .layout = shape.output_layout,
            .shape = format::Shape{.ne = {shape.n, heads, rows, 1}, .rank = 4},
        });
    const std::array<const ir::TensorDesc*, 4> sources = {&q_desc, &k_desc, &v_desc, &mask_desc};
    const std::array<const ir::TensorDesc*, 1> outputs = {&y_desc};
    const std::array<execution::OperandBinding, 4> bindings = {
        execution::OperandBinding{.source = execution::OperandSource::kOther},
        execution::OperandBinding{.source = execution::OperandSource::kOther},
        execution::OperandBinding{.source = execution::OperandSource::kOther},
        execution::OperandBinding{.source = execution::OperandSource::kOther},
    };
    const ir::AttnParams attn_params{
        .scale = 1.0F / std::sqrt(static_cast<float>(shape.k)),
        .accumulate = ir::Accumulate::kF32,
    };
    return selection.Candidates(shape.op, sources, outputs, ir::ToBytes(attn_params), false, false,
                                bindings);
  }
  return {};
}

struct ProbeBuffers {
  std::uint64_t weight_bytes = 0;
  std::uint64_t act_bytes = 0;
};

std::expected<ProbeBuffers, std::string> ProbeBufferSizes(const AutotuneShapeCandidate& shape,
                                                          std::uint64_t rows) {
  if (shape.op == ir::Primitive(ir::Op::kMatMul) ||
      shape.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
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
    const format::TensorFormat y_fmt{
        .encoding = shape.output_encoding,
        .layout = shape.output_layout,
        .shape = format::Shape{.ne = {shape.n, rows, 1, 1}, .rank = 2},
    };
    auto w_bytes = TotalPartsBytes(w_fmt);
    auto x_bytes = TotalPartsBytes(x_fmt);
    auto y_bytes = TotalPartsBytes(y_fmt);
    if (!w_bytes || !x_bytes || !y_bytes) return std::unexpected("PartsOf failed");
    std::uint64_t total_w = *w_bytes;
    if (shape.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
      if (__builtin_mul_overflow(total_w, std::uint64_t{2}, &total_w)) {
        return std::unexpected("autotune fused weight size overflow");
      }
    }
    return ProbeBuffers{.weight_bytes = total_w, .act_bytes = *x_bytes + *y_bytes + 4096};
  }
  if (shape.op == ir::Primitive(ir::Op::kMatMulId)) {
    const std::uint64_t experts = std::max<std::uint64_t>(shape.experts, 1);
    const std::uint64_t active = std::max<std::uint64_t>(shape.active_experts, 1);
    const format::TensorFormat one_fmt{
        .encoding = shape.weight_encoding,
        .params = shape.weight_params,
        .layout = shape.weight_layout,
        .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
    };
    const format::TensorFormat x_fmt{
        .encoding = shape.input_encoding,
        .layout = shape.input_layout,
        .shape = format::Shape{.ne = {shape.k, 1, rows, 1}, .rank = 3},
    };
    const format::TensorFormat ids_fmt{
        .encoding = format::Encoding::kI32,
        .layout = format::Layout::kDense,
        .shape = format::Shape{.ne = {active, rows, 1, 1}, .rank = 2},
    };
    const format::TensorFormat y_fmt{
        .encoding = shape.output_encoding,
        .layout = shape.output_layout,
        .shape = format::Shape{.ne = {shape.n, active, rows, 1}, .rank = 3},
    };
    auto one_parts = format::PartsOf(one_fmt);
    auto x_bytes = TotalPartsBytes(x_fmt);
    auto ids_bytes = TotalPartsBytes(ids_fmt);
    auto y_bytes = TotalPartsBytes(y_fmt);
    if (!one_parts || one_parts->parts().empty() || !x_bytes || !ids_bytes || !y_bytes) {
      return std::unexpected("PartsOf failed");
    }
    std::uint64_t total_w = 0;
    for (const auto& part : one_parts->parts()) {
      const std::uint64_t slice = std::max(part.bytes, part.readable);
      if (slice == 0) return std::unexpected("empty MoE weight part");
      std::uint64_t last_off = 0;
      std::uint64_t part_bytes = 0;
      if (__builtin_mul_overflow(experts - 1, slice, &last_off) ||
          __builtin_add_overflow(last_off, slice, &part_bytes)) {
        return std::unexpected("autotune MoE part size overflow");
      }
      const std::uint64_t aligned = AlignUp(part_bytes, 256);
      if (aligned < part_bytes || __builtin_add_overflow(total_w, aligned, &total_w)) {
        return std::unexpected("autotune MoE total weight size overflow");
      }
    }
    return ProbeBuffers{.weight_bytes = total_w,
                        .act_bytes = *x_bytes + *ids_bytes + *y_bytes + 4096};
  }
  if (shape.op == ir::Primitive(ir::Op::kAttention)) {
    const std::uint64_t heads = std::max<std::uint64_t>(shape.heads, 1);
    const std::uint64_t kv_heads = std::max<std::uint64_t>(shape.kv_heads, 1);
    const std::uint64_t kv_len = std::max<std::uint64_t>(shape.kv_len, rows);
    const format::TensorFormat q_fmt{
        .encoding = shape.input_encoding,
        .layout = shape.input_layout,
        .shape = format::Shape{.ne = {shape.k, rows, heads, 1}, .rank = 4},
    };
    const format::TensorFormat k_fmt{
        .encoding = shape.weight_encoding,
        .params = shape.weight_params,
        .layout = shape.weight_layout,
        .shape = format::Shape{.ne = {shape.k, kv_len, kv_heads, 1}, .rank = 4},
    };
    const format::TensorFormat v_fmt{
        .encoding = shape.weight_encoding,
        .params = shape.weight_params,
        .layout = shape.weight_layout,
        .shape = format::Shape{.ne = {shape.n, kv_len, kv_heads, 1}, .rank = 4},
    };
    const format::TensorFormat mask_fmt{
        .encoding = format::Encoding::kF16,
        .layout = format::Layout::kDense,
        .shape = format::Shape{.ne = {kv_len, AlignUp(rows, 32), 1, 1}, .rank = 4},
    };
    const format::TensorFormat y_fmt{
        .encoding = shape.output_encoding,
        .layout = shape.output_layout,
        .shape = format::Shape{.ne = {shape.n, heads, rows, 1}, .rank = 4},
    };
    auto q_bytes = TotalPartsBytes(q_fmt);
    auto k_bytes = TotalPartsBytes(k_fmt);
    auto v_bytes = TotalPartsBytes(v_fmt);
    auto mask_bytes = TotalPartsBytes(mask_fmt);
    auto y_bytes = TotalPartsBytes(y_fmt);
    if (!q_bytes || !k_bytes || !v_bytes || !mask_bytes || !y_bytes) {
      return std::unexpected("PartsOf failed");
    }
    return ProbeBuffers{.weight_bytes = 0,
                        .act_bytes = *q_bytes + AlignUp(*k_bytes, 256) + AlignUp(*v_bytes, 256) +
                                     AlignUp(*mask_bytes, 256) + *y_bytes + 4096};
  }
  return std::unexpected("unsupported autotune op");
}

execution::TunedShape MakeTunedShape(std::string_view impl_name,
                                     const AutotuneShapeCandidate& shape, std::uint64_t rows) {
  execution::TunedShape ts{};
  ts.implementation = impl_name;
  ts.rows = static_cast<std::uint32_t>(rows);
  ts.k = static_cast<std::uint32_t>(shape.k);
  ts.n = static_cast<std::uint32_t>(shape.n);
  ts.output_encoding = shape.output_encoding;
  ts.all_rows = false;
  if (shape.op == ir::Primitive(ir::Op::kAttention)) {
    // MatchesTunedShape matches weight_* against operand 0 (Q for kAttention).
    ts.weight_encoding = shape.input_encoding;
    ts.weight_bits = 0;
    ts.weight_codebook = std::nullopt;
  } else {
    ts.weight_encoding = shape.weight_encoding;
    ts.weight_bits = shape.weight_params.k_bits;
    const auto cb = format::CodebookOf(shape.weight_encoding, shape.weight_params);
    if (cb != format::Codebook::kNone) {
      ts.weight_codebook = cb;
    }
  }
  ts.measured_winner = true;
  ts.op = shape.op;
  if (shape.op == ir::Primitive(ir::Op::kAttention)) {
    ts.heads = static_cast<std::uint16_t>(
        std::clamp<std::uint64_t>(shape.heads, 1, std::numeric_limits<std::uint16_t>::max()));
    ts.kv_heads = static_cast<std::uint16_t>(
        std::clamp<std::uint64_t>(shape.kv_heads, 1, std::numeric_limits<std::uint16_t>::max()));
    ts.kv_len = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(
        std::max<std::uint64_t>(shape.kv_len, rows), 1, std::numeric_limits<std::uint32_t>::max()));
  } else if (shape.op == ir::Primitive(ir::Op::kMatMulId)) {
    ts.experts = static_cast<std::uint16_t>(
        std::clamp<std::uint64_t>(shape.experts, 1, std::numeric_limits<std::uint16_t>::max()));
    ts.active_experts = static_cast<std::uint16_t>(std::clamp<std::uint64_t>(
        shape.active_experts, 1, std::numeric_limits<std::uint16_t>::max()));
  } else if (shape.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
    ts.glu_kind = shape.glu_kind;
  }
  return ts;
}

}  // namespace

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
      const std::vector<std::size_t> candidates = QueryCandidatesForShape(selection, shape, rows);
      if (candidates.size() < 2) continue;

      ++result.shapes_tested;
      const std::string_view default_name = selection.registry().at(candidates[0]).name;
      const auto default_ms = timer(default_name, shape, rows);
      ++result.candidates_timed;
      if (!default_ms || *default_ms <= 0.0) {
        if (!default_ms)
          result.last_error = std::format("{}: {}", default_name, default_ms.error());
        continue;
      }
      ++result.candidates_succeeded;

      std::string_view best_name = default_name;
      double best_ms = *default_ms;
      for (std::size_t ci = 1; ci < candidates.size(); ++ci) {
        if (options.max_total_ms > 0.0 && elapsed_now_ms() >= options.max_total_ms) {
          break;
        }
        const std::string_view cand_name = selection.registry().at(candidates[ci]).name;
        const auto cand_ms = timer(cand_name, shape, rows);
        ++result.candidates_timed;
        if (!cand_ms) {
          result.last_error = std::format("{}: {}", cand_name, cand_ms.error());
          continue;
        }
        if (*cand_ms > 0.0) {
          ++result.candidates_succeeded;
          if (*cand_ms < best_ms) {
            best_ms = *cand_ms;
            best_name = cand_name;
          }
        }
      }

      const double speedup = *default_ms / best_ms;
      if (best_name != default_name && speedup >= options.min_speedup) {
        result.tuned.Add(best_name, MakeTunedShape(best_name, shape, rows),
                         static_cast<float>(speedup));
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

ir::WeightRef DisambiguatedProbeWeightRef(const AutotuneShapeCandidate& shape,
                                          std::vector<ir::WeightRef>& used_refs) {
  ir::WeightRef ref = shape.weight_ref.value_or(ir::WeightRef{.component = 0, .layer = 0});
  while (std::ranges::find(used_refs, ref) != used_refs.end()) {
    ++ref.layer;
  }
  used_refs.push_back(ref);
  return ref;
}

}  // namespace

std::expected<std::uint64_t, std::string> ProbeCompactExpertStride(
    const AutotuneShapeCandidate& shape) {
  if (shape.op != ir::Primitive(ir::Op::kMatMulId)) {
    return std::uint64_t{0};
  }
  if (shape.k == 0 || shape.n == 0) {
    return std::unexpected("invalid kMatMulId dimensions for compact expert stride");
  }
  const format::TensorFormat one_fmt{
      .encoding = shape.weight_encoding,
      .params = shape.weight_params,
      .layout = shape.weight_layout,
      .shape = format::Shape{.ne = {shape.k, shape.n, 1, 1}, .rank = 2},
  };
  auto one_parts = format::PartsOf(one_fmt);
  if (!one_parts || one_parts->parts().empty()) {
    return std::unexpected("PartsOf failed for compact expert stride");
  }
  std::uint64_t max_slice_bytes = 0;
  for (const auto& part : one_parts->parts()) {
    const std::uint64_t slice = std::max(part.bytes, part.readable);
    if (slice == 0) {
      return std::unexpected("empty MoE weight part for compact expert stride");
    }
    max_slice_bytes = std::max(max_slice_bytes, slice);
  }
  return max_slice_bytes;
}

std::function<std::uint64_t(const ir::WeightRef&)> MakeProbeExpertStride(
    std::span<const AutotuneShapeCandidate> shapes) {
  std::vector<std::pair<ir::WeightRef, std::uint64_t>> strides;
  std::vector<ir::WeightRef> used_refs;
  for (const auto& shape : shapes) {
    if (shape.op != ir::Primitive(ir::Op::kMatMulId)) continue;
    const ir::WeightRef wref = DisambiguatedProbeWeightRef(shape, used_refs);
    auto stride = ProbeCompactExpertStride(shape);
    if (!stride || *stride == 0) continue;
    strides.emplace_back(wref, *stride);
  }
  return [strides = std::move(strides)](const ir::WeightRef& ref) -> std::uint64_t {
    for (const auto& [wref, stride] : strides) {
      if (wref == ref) return stride;
    }
    return 0;
  };
}

std::expected<AutotuneResult, std::string> RunBackendStartupAutotune(
    const StartupAutotuneConfig& config, const planner::DeviceFacts& device,
    const execution::Registry& registry, const planner::Policy& policy,
    std::span<const AutotuneShapeCandidate> shapes, providers::VmmProvider& memory,
    std::size_t device_class, providers::DeviceExecution& execution, providers::StreamId stream,
    const std::function<std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string>()>&
        make_probe_backend,
    const std::function<bool(std::uint64_t)>& charge,
    const std::function<void(std::uint64_t)>& release,
    const std::function<bool(std::uint64_t)>& reserve_vmm,
    const std::function<void(std::uint64_t)>& release_vmm,
    const std::function<std::uint64_t(const ir::WeightRef&)>& probe_expert_stride) {
  if (!config.enabled || shapes.empty() || registry.size() == 0 || device.arch == 0 ||
      device.device_class == "fake" || device.device_class == "cpu") {
    return AutotuneResult{};
  }
  if (!make_probe_backend || !charge || !release) {
    return std::unexpected("RunBackendStartupAutotune requires probe backend factory and funder");
  }
  if (static_cast<bool>(reserve_vmm) != static_cast<bool>(release_vmm)) {
    return std::unexpected("RunBackendStartupAutotune requires both reserve_vmm and release_vmm");
  }

  // Strictly respect NumericalEvidence / policy via SelectionView.
  const planner::SelectionView selection(registry, device, policy, false, false);

  // Pre-scan shapes to see if any (shape, M) has >= 2 numerically qualified
  // candidates; if none do, skip probe backend creation and VMM allocation.
  constexpr std::uint64_t kMaxAutotuneWeightBytes = std::uint64_t{256} << 20U;
  constexpr std::uint64_t kAutotunePoolBytes = std::uint64_t{32} << 20U;
  std::vector<AutotuneShapeCandidate> raceable;
  std::vector<ir::WeightRef> used_moe_refs;
  std::uint64_t max_weight_bytes = 0;
  std::uint64_t max_act_bytes = 0;
  for (const auto& shape : shapes) {
    std::optional<ir::WeightRef> resolved_moe_ref;
    if (shape.op == ir::Primitive(ir::Op::kMatMulId)) {
      resolved_moe_ref = DisambiguatedProbeWeightRef(shape, used_moe_refs);
    }
    if (!IsAutotuneOpSupported(shape.op) || shape.k == 0 || shape.n == 0) continue;

    bool has_race = false;
    for (const std::uint64_t rows : config.options.rows_to_tune) {
      if (rows == 0) continue;
      const auto cands = QueryCandidatesForShape(selection, shape, rows);
      if (cands.size() < 2) continue;
      auto bufs = ProbeBufferSizes(shape, rows);
      if (!bufs || bufs->weight_bytes > kMaxAutotuneWeightBytes ||
          (shape.op != ir::Primitive(ir::Op::kAttention) && bufs->weight_bytes == 0)) {
        continue;
      }
      has_race = true;
      max_weight_bytes = std::max(max_weight_bytes, bufs->weight_bytes);
      max_act_bytes = std::max(max_act_bytes, bufs->act_bytes);
    }
    if (has_race) {
      AutotuneShapeCandidate copy = shape;
      if (resolved_moe_ref) copy.weight_ref = *resolved_moe_ref;
      raceable.push_back(copy);
    }
  }
  if (raceable.empty()) {
    return AutotuneResult{};
  }

  const auto recoverable_skip = [](std::string note) -> AutotuneResult {
    AutotuneResult skipped;
    skipped.last_error = std::move(note);
    return skipped;
  };

  auto probe_created = make_probe_backend();
  if (!probe_created) return recoverable_skip(probe_created.error());
  std::unique_ptr<kernels::DeviceBackend> probe_backend = std::move(*probe_created);
  if (auto funded = probe_backend->FundConstruction(charge, release); !funded) {
    return recoverable_skip(funded.error());
  }
  if (auto declared = probe_backend->Declare({}, charge, release); !declared) {
    return recoverable_skip(declared.error());
  }

  const std::uint64_t granularity = std::max<std::uint64_t>(memory.Granularity().value(), 256);
  const std::uint64_t lib_ws_bytes = AlignUp(probe_backend->library_workspace_bytes(), 256);
  const std::uint64_t pers_ws_bytes = AlignUp(probe_backend->persistent_bytes(), 256);
  const std::uint64_t weight_bytes = AlignUp(max_weight_bytes, 256);
  const std::uint64_t act_bytes = AlignUp(max_act_bytes + (std::uint64_t{1} << 20U), 256);
  const std::uint64_t total_bytes = AlignUp(
      lib_ws_bytes + pers_ws_bytes + kAutotunePoolBytes + weight_bytes + act_bytes, granularity);

  // Account the complete temporary VMM allocation against the node budget
  // before reserving or creating backing; skip probing cleanly if it cannot fit.
  if (reserve_vmm && !reserve_vmm(total_bytes)) {
    return AutotuneResult{};
  }
  struct BudgetGuard {
    const std::function<void(std::uint64_t)>& release_fn;
    std::uint64_t bytes;
    bool active = true;
    ~BudgetGuard() {
      if (active && release_fn) release_fn(bytes);
    }
  } budget_guard{release_vmm, total_bytes, true};

  auto reservation = memory.Reserve(base::Bytes(total_bytes));
  if (!reservation) return recoverable_skip("autotune Reserve: " + reservation.error().detail);
  auto range = memory.RangeOf(*reservation);
  if (!range) {
    (void)memory.Free(*reservation);
    return recoverable_skip("autotune RangeOf: " + range.error().detail);
  }
  auto backing = memory.Create(device_class, base::Bytes(total_bytes));
  if (!backing) {
    (void)memory.Free(*reservation);
    return recoverable_skip("autotune Create: " + backing.error().detail);
  }
  bool mapped = false;
  bool workspaces_bound = false;
  bool unfenced_work = false;
  bool stream_proven_idle = true;
  bool fence_failed = false;
  bool prior_fence_failed = false;
  std::vector<providers::FenceId> pending_fences;
  struct PendingHostIds {
    std::unique_ptr<std::vector<std::int32_t>> data;
    std::uint64_t charged_bytes = 0;
  };
  std::vector<PendingHostIds> pending_host_ids;
  std::vector<std::unique_ptr<kernels::StepProgram>> pending_programs;
  std::vector<providers::TimingMark> pending_marks;
  std::unique_ptr<kernels::StepLaunch> step_launch;
  struct CleanupGuard {
    providers::VmmProvider& mem;
    providers::DeviceExecution& exec;
    providers::StreamId sid;
    std::vector<providers::FenceId>& fences;
    std::vector<PendingHostIds>& pending_host_ids_ref;
    std::vector<std::unique_ptr<kernels::StepProgram>>& pending_programs_ref;
    std::vector<providers::TimingMark>& pending_marks_ref;
    const std::function<void(std::uint64_t)>& release_vmm_ref;
    std::unique_ptr<kernels::StepLaunch>& launch;
    std::unique_ptr<kernels::DeviceBackend>& backend;
    providers::ReservationId res;
    providers::BackingId back;
    std::uint64_t bytes;
    bool& mapped_ref;
    bool& bound_ref;
    bool& unfenced_work_ref;
    bool& idle_ref;
    bool& fence_failed_ref;
    bool& budget_active_ref;
    ~CleanupGuard() {
      if ((unfenced_work_ref || !idle_ref || !fences.empty()) && !fence_failed_ref) {
        if (WaitTrackedStreamFences(exec, sid, fences, unfenced_work_ref)) {
          idle_ref = true;
        } else {
          fence_failed_ref = true;
        }
      }
      if (!idle_ref || unfenced_work_ref || !fences.empty()) {
        // Stream is not proven idle after async GPU work: keep VMM backing
        // mapped, workspaces bound, backend/launch/program handles alive,
        // pending timing marks and host upload buffers alive, and budget
        // charges pinned until device teardown so the GPU cannot DMA/read or
        // signal freed memory.
        for (const auto& mark : pending_marks_ref) {
          base::RetainForProcess(mark.handle);
        }
        pending_marks_ref.clear();
        for (auto& host_buf : pending_host_ids_ref) {
          base::RetainForProcess(host_buf.data.release());
        }
        pending_host_ids_ref.clear();
        for (auto& prog : pending_programs_ref) {
          base::RetainForProcess(prog.release());
        }
        pending_programs_ref.clear();
        base::RetainForProcess(launch.release());
        base::RetainForProcess(backend.release());
        budget_active_ref = false;
        return;
      }
      for (const auto& mark : pending_marks_ref) {
        providers::DestroyTimingMark(mark);
      }
      pending_marks_ref.clear();
      for (auto& host_buf : pending_host_ids_ref) {
        host_buf.data.reset();
        if (host_buf.charged_bytes != 0 && release_vmm_ref) {
          release_vmm_ref(host_buf.charged_bytes);
        }
      }
      pending_host_ids_ref.clear();
      pending_programs_ref.clear();
      launch.reset();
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
  } cleanup{memory,
            execution,
            stream,
            pending_fences,
            pending_host_ids,
            pending_programs,
            pending_marks,
            release_vmm,
            step_launch,
            probe_backend,
            *reservation,
            *backing,
            total_bytes,
            mapped,
            workspaces_bound,
            unfenced_work,
            stream_proven_idle,
            fence_failed,
            budget_guard.active};

  if (auto m = memory.Map(*reservation, base::Bytes(0), *backing); !m) {
    return recoverable_skip("autotune Map: " + m.error().detail);
  }
  mapped = true;
  if (auto a = memory.SetAccess(*reservation, base::Bytes(0), base::Bytes(total_bytes),
                                providers::Access::kReadWrite);
      !a) {
    return recoverable_skip("autotune SetAccess: " + a.error().detail);
  }

  const std::uint64_t base_addr = range->base;
  const std::uint64_t lib_ws_addr = base_addr;
  const std::uint64_t pers_ws_addr = lib_ws_addr + lib_ws_bytes;
  const std::uint64_t pool_addr = pers_ws_addr + pers_ws_bytes;
  const std::uint64_t weight_addr = pool_addr + kAutotunePoolBytes;
  const std::uint64_t act_addr = weight_addr + weight_bytes;

  const auto finalize_and_drain = [&](std::expected<AutotuneResult, std::string> outcome)
      -> std::expected<AutotuneResult, std::string> {
    if (unfenced_work || !stream_proven_idle || !pending_fences.empty()) {
      if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
          !waited) {
        fence_failed = true;
        return std::unexpected("autotune fatal stream fence failure: " + waited.error());
      }
      stream_proven_idle = true;
    }
    if (!stream_proven_idle || unfenced_work || !pending_fences.empty()) {
      fence_failed = true;
      return std::unexpected("autotune fatal stream fence failure: stream not proven idle");
    }
    if (!outcome) {
      return recoverable_skip(outcome.error());
    }
    return outcome;
  };

  // Zero-fill weight and activation buffers so all quantized scales/values are finite.
  if (auto native = execution.Submission(stream); native) {
    unfenced_work = true;
    stream_proven_idle = false;
    const auto filled = providers::FillAsync(*native, reinterpret_cast<void*>(weight_addr), 0,
                                             static_cast<std::size_t>(weight_bytes + act_bytes));
    if (!filled.ok()) {
      return finalize_and_drain(
          recoverable_skip(std::format("autotune FillAsync: {}", filled.text())));
    }
    if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
        !waited) {
      // Allow one recovery wait on the tracked fence before concluding the
      // stream is unusable. If recovery succeeds, CleanupGuard releases every
      // temporary resource cleanly and model construction continues normally.
      if (auto retry = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
          retry) {
        stream_proven_idle = true;
        return recoverable_skip("autotune FillAsync fence recovered after: " + waited.error());
      }
      fence_failed = true;
      return std::unexpected("autotune fatal stream fence failure: " + waited.error());
    }
    stream_proven_idle = true;
  } else {
    return recoverable_skip("autotune Submission: " + native.error().detail);
  }

  std::vector<std::uint64_t> workspaces{lib_ws_addr};
  if (probe_backend->persistent_bytes() != 0) {
    workspaces.push_back(pers_ws_addr);
  }
  unfenced_work = true;
  stream_proven_idle = false;
  if (auto bound = probe_backend->BindWorkspaces(workspaces); !bound) {
    return finalize_and_drain(recoverable_skip("autotune BindWorkspaces: " + bound.error()));
  }
  workspaces_bound = true;

  auto created_launch = probe_backend->Launch(
      {.base = pool_addr, .size = base::Bytes(kAutotunePoolBytes)}, /*allow_lanes=*/false);
  if (!created_launch) {
    return finalize_and_drain(
        recoverable_skip("autotune Launch failed: " + created_launch.error()));
  }
  step_launch = std::move(*created_launch);

  const auto step_backend = probe_backend->Backend();
  const auto& effective_backend = step_backend.owner ? step_backend.owner->backend() : step_backend;
  if (!effective_backend.lower) {
    return finalize_and_drain(recoverable_skip("autotune probe backend has no lowerer"));
  }
  const auto& probe_registry = probe_backend->registry();
  const auto& probe_device = probe_backend->device();

  const CandidateTimer timer = [&](std::string_view impl_name, const AutotuneShapeCandidate& shape,
                                   std::uint64_t rows) -> std::expected<double, std::string> {
    if (prior_fence_failed) {
      return std::unexpected("autotune stream not proven idle after prior fence failure");
    }
    struct BoundPart {
      ir::WeightRef ref;
      format::PartRole role;
      std::uint64_t addr;
    };
    std::vector<BoundPart> part_addrs;
    std::vector<components::StepWeight> step_weights;
    std::uint64_t next_weight_addr = weight_addr;

    ir::Builder builder;
    builder.SetOwner(0);
    const ir::WeightRef wref = shape.weight_ref.value_or(ir::WeightRef{.component = 0, .layer = 0});

    const auto pack_weight_parts = [&](ir::TensorId tensor, const ir::WeightRef& ref,
                                       const format::TensorFormat& w_fmt,
                                       std::string_view label) -> std::expected<void, std::string> {
      auto parts = format::PartsOf(w_fmt);
      if (!parts) return std::unexpected("PartsOf failed");
      std::uint64_t cur_addr = next_weight_addr;
      components::StepWeight sw{.tensor = tensor, .ref = ref, .parts = {}};
      for (const auto& part : parts->parts()) {
        part_addrs.push_back(BoundPart{.ref = ref, .role = part.role, .addr = cur_addr});
        sw.parts.emplace_back(std::string(label), part.role);
        cur_addr += AlignUp(std::max(part.bytes, part.readable), 256);
      }
      if (cur_addr > weight_addr + weight_bytes) {
        return std::unexpected("weight exceeds autotune buffer");
      }
      next_weight_addr = cur_addr;
      step_weights.push_back(std::move(sw));
      return {};
    };

    ir::TensorId moe_ids_tensor{};
    std::vector<std::pair<std::string, kernels::ExpertPartBinding>> moe_expert_bindings;
    if (shape.op == ir::Primitive(ir::Op::kMatMul)) {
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
      const auto w_id = builder.Weight(w_fmt, wref);
      if (auto packed = pack_weight_parts(w_id, wref, w_fmt, "autotune.weight"); !packed) {
        return std::unexpected(packed.error());
      }
      const auto x_id = builder.Input(x_fmt);
      const auto y_id = builder.MatMul(w_id, x_id);
      builder.Output(y_id);
    } else if (shape.op == ir::Fused(ir::FusedKind::kMatMulGlu)) {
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
      const ir::WeightRef wref_gate = wref;
      ir::WeightRef wref_up = shape.up_weight_ref.value_or(wref_gate);
      if (wref_up == wref_gate) {
        wref_up.role = static_cast<std::uint16_t>(wref_gate.role + 1U);
      }
      const auto w_gate_id = builder.Weight(w_fmt, wref_gate);
      if (auto packed = pack_weight_parts(w_gate_id, wref_gate, w_fmt, "autotune.gate"); !packed) {
        return std::unexpected(packed.error());
      }
      const auto w_up_id = builder.Weight(w_fmt, wref_up);
      if (auto packed = pack_weight_parts(w_up_id, wref_up, w_fmt, "autotune.up"); !packed) {
        return std::unexpected(packed.error());
      }
      const auto x_id = builder.Input(x_fmt);
      const auto y_id = builder.Fused(ir::FusedKind::kMatMulGlu,
                                      std::array<ir::TensorId, 3>{w_gate_id, w_up_id, x_id},
                                      ir::GluParams{.kind = shape.glu_kind})[0];
      builder.Output(y_id);
    } else if (shape.op == ir::Primitive(ir::Op::kMatMulId)) {
      const std::uint64_t experts = std::max<std::uint64_t>(shape.experts, 1);
      const std::uint64_t active = std::max<std::uint64_t>(shape.active_experts, 1);
      const format::TensorFormat w_fmt{
          .encoding = shape.weight_encoding,
          .params = shape.weight_params,
          .layout = shape.weight_layout,
          .shape = format::Shape{.ne = {shape.k, shape.n, experts, 1}, .rank = 3},
      };
      const format::TensorFormat x_fmt{
          .encoding = shape.input_encoding,
          .layout = shape.input_layout,
          .shape = format::Shape{.ne = {shape.k, 1, rows, 1}, .rank = 3},
      };
      const format::TensorFormat ids_fmt{
          .encoding = format::Encoding::kI32,
          .layout = format::Layout::kDense,
          .shape = format::Shape{.ne = {active, rows, 1, 1}, .rank = 2},
      };
      const auto w_id = builder.Weight(w_fmt, wref);
      format::TensorFormat one_fmt = w_fmt;
      one_fmt.shape.rank = 2;
      one_fmt.shape.ne[2] = 1;
      one_fmt.shape.ne[3] = 1;
      auto one_parts = format::PartsOf(one_fmt);
      if (!one_parts || one_parts->parts().empty()) {
        return std::unexpected("PartsOf failed for MoE probe weight");
      }
      auto compact_stride = ProbeCompactExpertStride(shape);
      if (!compact_stride || *compact_stride == 0) {
        return std::unexpected(compact_stride ? "invalid compact expert stride"
                                              : compact_stride.error());
      }
      const std::uint64_t configured_stride = probe_expert_stride ? probe_expert_stride(wref) : 0;
      const bool single_data_part =
          one_parts->parts().size() == 1 && one_parts->parts()[0].role == format::PartRole::kData;
      if (!single_data_part && configured_stride != 0) {
        std::uint64_t last_off = 0;
        std::uint64_t req = 0;
        if (configured_stride < *compact_stride ||
            __builtin_mul_overflow(experts - 1, configured_stride, &last_off) ||
            __builtin_add_overflow(last_off, *compact_stride, &req) || req > weight_bytes) {
          return std::unexpected("autotune MoE expert stride exceeds weight buffer");
        }
      }
      std::uint64_t cur_addr = next_weight_addr;
      components::StepWeight sw{.tensor = w_id, .ref = wref, .parts = {}};
      for (std::size_t part_idx = 0; part_idx < one_parts->parts().size(); ++part_idx) {
        const auto& part = one_parts->parts()[part_idx];
        const std::uint64_t min_pitch = std::max(part.bytes, part.readable);
        if (min_pitch == 0) {
          return std::unexpected("empty MoE probe weight part");
        }
        const std::uint64_t pitch =
            (single_data_part && configured_stride != 0) ? configured_stride : min_pitch;
        std::uint64_t last_expert_offset = 0;
        std::uint64_t part_bytes = 0;
        std::uint64_t alloc_bytes = 0;
        if (pitch < min_pitch || __builtin_mul_overflow(experts - 1, pitch, &last_expert_offset) ||
            __builtin_add_overflow(last_expert_offset, part.readable, &part_bytes) ||
            __builtin_add_overflow(last_expert_offset, min_pitch, &alloc_bytes)) {
          return std::unexpected("autotune MoE expert stride exceeds weight buffer");
        }
        const std::uint64_t packed_extent = AlignUp(std::max(part_bytes, alloc_bytes), 256);
        std::uint64_t next_addr = 0;
        if (packed_extent < std::max(part_bytes, alloc_bytes) ||
            __builtin_add_overflow(cur_addr, packed_extent, &next_addr) ||
            next_addr > weight_addr + weight_bytes) {
          return std::unexpected("autotune MoE expert stride exceeds weight buffer");
        }
        const std::string part_name = std::format("autotune.weight.{}", part_idx);
        part_addrs.push_back(BoundPart{.ref = wref, .role = part.role, .addr = cur_addr});
        sw.parts.emplace_back(part_name, part.role);
        moe_expert_bindings.emplace_back(part_name, kernels::ExpertPartBinding{
                                                        .address = cur_addr,
                                                        .bytes = part_bytes,
                                                        .pitch = pitch,
                                                        .format = one_fmt,
                                                        .role = part.role,
                                                    });
        cur_addr = next_addr;
      }
      next_weight_addr = cur_addr;
      step_weights.push_back(std::move(sw));
      const auto x_id = builder.Input(x_fmt);
      const auto ids_id = builder.Input(ids_fmt);
      moe_ids_tensor = ids_id;
      const auto y_id = builder.MatMulId(w_id, x_id, ids_id);
      builder.Output(y_id);
    } else if (shape.op == ir::Primitive(ir::Op::kAttention)) {
      const std::uint64_t heads = std::max<std::uint64_t>(shape.heads, 1);
      const std::uint64_t kv_heads = std::max<std::uint64_t>(shape.kv_heads, 1);
      const std::uint64_t kv_len = std::max<std::uint64_t>(shape.kv_len, rows);
      const format::TensorFormat q_fmt{
          .encoding = shape.input_encoding,
          .layout = shape.input_layout,
          .shape = format::Shape{.ne = {shape.k, rows, heads, 1}, .rank = 4},
      };
      const format::TensorFormat k_fmt{
          .encoding = shape.weight_encoding,
          .params = shape.weight_params,
          .layout = shape.weight_layout,
          .shape = format::Shape{.ne = {shape.k, kv_len, kv_heads, 1}, .rank = 4},
      };
      const format::TensorFormat v_fmt{
          .encoding = shape.weight_encoding,
          .params = shape.weight_params,
          .layout = shape.weight_layout,
          .shape = format::Shape{.ne = {shape.n, kv_len, kv_heads, 1}, .rank = 4},
      };
      const format::TensorFormat mask_fmt{
          .encoding = format::Encoding::kF16,
          .layout = format::Layout::kDense,
          .shape = format::Shape{.ne = {kv_len, AlignUp(rows, 32), 1, 1}, .rank = 4},
      };
      // Pass Q/K/V/mask as stateless Input leaves so ggml/lower.cc accepts
      // Op::kAttention without a token/state binding.
      const auto q_id = builder.Input(q_fmt);
      const auto k_id = builder.Input(k_fmt);
      const auto v_id = builder.Input(v_fmt);
      const auto mask_id = builder.Input(mask_fmt);
      const float scale = 1.0F / std::sqrt(static_cast<float>(shape.k));
      const auto y_id =
          builder.Attention(q_id, k_id, v_id, mask_id, {},
                            ir::AttnParams{.scale = scale, .accumulate = ir::Accumulate::kF32});
      builder.Output(y_id);
    } else {
      return std::unexpected("unsupported autotune op");
    }

    auto graph = std::move(builder).Finish();
    if (!graph) return std::unexpected("autotune graph build failed: " + graph.error().detail);

    // Pin this single candidate via DeviceFacts::tuned so planner::Plan selects
    // it while still enforcing all NumericalEvidence and policy constraints.
    planner::DeviceFacts tuned_facts = probe_device;
    tuned_facts.tuned.push_back(MakeTunedShape(impl_name, shape, rows));

    auto plan = planner::Plan(std::move(*graph), probe_registry, tuned_facts, policy);
    if (!plan) return std::unexpected("autotune Plan failed: " + plan.error().detail);
    const bool selected_impl = std::ranges::any_of(plan->steps, [&](const auto& s) {
      return probe_registry.at(s.implementation).name == impl_name;
    });
    if (!selected_impl) {
      return std::unexpected("candidate was not selected by planner::Plan");
    }
    if (plan->placement.extent > act_bytes) {
      return std::unexpected("plan activations exceed autotune buffer");
    }

    kernels::Addresses addresses{};
    addresses.weight = [part_addrs](const ir::WeightRef& ref,
                                    format::PartRole role) -> std::uint64_t {
      for (const auto& entry : part_addrs) {
        if (entry.ref == ref && entry.role == role) return entry.addr;
      }
      return 0;
    };
    addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) -> std::uint64_t {
      return 256;
    };
    if (!moe_expert_bindings.empty()) {
      addresses.expert_part =
          [bindings = std::move(moe_expert_bindings)](
              std::uint16_t, std::string_view name) -> std::optional<kernels::ExpertPartBinding> {
        for (const auto& [part_name, binding] : bindings) {
          if (part_name == name) return binding;
        }
        return std::nullopt;
      };
    }
    addresses.activations = act_addr;
    addresses.activation_bytes = act_bytes;
    addresses.activation_alignment = 256;

    const components::GraphBuildIO io{plan->graph, plan->graph.inputs(), plan->graph.outputs(),
                                      step_weights};
    auto program = effective_backend.lower(kernels::LowerInput{*plan, io, addresses});
    if (!program) return std::unexpected("autotune lower failed: " + program.error());
    if ((*program)->pool_bytes() > kAutotunePoolBytes) {
      return std::unexpected("candidate pool exceeds autotune buffer");
    }
    if (auto bound = (*program)->Bind(*step_launch); !bound) {
      return std::unexpected("autotune Bind failed: " + bound.error().detail);
    }

    // For MoE (kMatMulId), upload representative distinct int32_t expert IDs
    // per token so every active slot reads a distinct expert rather than
    // zero-filled expert 0.
    if (shape.op == ir::Primitive(ir::Op::kMatMulId) && moe_ids_tensor.valid()) {
      const std::uint64_t experts = std::max<std::uint64_t>(shape.experts, 1);
      const std::uint64_t active = std::max<std::uint64_t>(shape.active_experts, 1);
      std::optional<std::uint64_t> ids_offset;
      for (const auto& [tid, off] : plan->placement.offsets) {
        if (tid == moe_ids_tensor) {
          ids_offset = off;
          break;
        }
      }
      if (!ids_offset) {
        return std::unexpected("autotune MoE ids tensor missing from placement");
      }
      std::uint64_t ids_count = 0;
      std::uint64_t ids_bytes = 0;
      if (__builtin_mul_overflow(active, rows, &ids_count) ||
          __builtin_mul_overflow(ids_count, std::uint64_t{sizeof(std::int32_t)}, &ids_bytes)) {
        return std::unexpected("autotune MoE ids size overflow");
      }
      if (*ids_offset > act_bytes || ids_bytes > act_bytes - *ids_offset) {
        return std::unexpected("autotune MoE ids exceed activation buffer");
      }
      if (reserve_vmm && !reserve_vmm(ids_bytes)) {
        return std::unexpected("autotune MoE ids budget denied");
      }
      BudgetGuard ids_budget_guard{release_vmm, ids_bytes, static_cast<bool>(reserve_vmm)};
      auto host_ids =
          std::make_unique<std::vector<std::int32_t>>(static_cast<std::size_t>(ids_count));
      for (std::uint64_t token = 0; token < rows; ++token) {
        for (std::uint64_t slot = 0; slot < active; ++slot) {
          (*host_ids)[static_cast<std::size_t>(token * active + slot)] =
              static_cast<std::int32_t>((token * active + slot) % experts);
        }
      }
      auto native = execution.Submission(stream);
      if (!native) return std::unexpected("autotune MoE ids Submission: " + native.error().detail);
      unfenced_work = true;
      stream_proven_idle = false;
      const auto copied = providers::CopyAsync(
          *native, reinterpret_cast<void*>(act_addr + *ids_offset), host_ids->data(),
          static_cast<std::size_t>(ids_bytes), providers::CopyKind::kHostToDevice);
      if (!copied.ok()) {
        // CopyAsync may have queued work before reporting an error; fence the
        // stream before releasing host_ids, or retain host_ids and its charge
        // until CleanupGuard if fencing fails.
        if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
            waited) {
          stream_proven_idle = true;
        } else if (auto retry =
                       WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
                   retry) {
          stream_proven_idle = true;
        } else {
          pending_host_ids.push_back(PendingHostIds{
              .data = std::move(host_ids),
              .charged_bytes = ids_budget_guard.active ? ids_budget_guard.bytes : 0,
          });
          ids_budget_guard.active = false;
          prior_fence_failed = true;
        }
        return std::unexpected(std::format("autotune MoE ids CopyAsync: {}", copied.text()));
      }
      if (auto waited = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
          !waited) {
        if (auto retry = WaitTrackedStreamFences(execution, stream, pending_fences, unfenced_work);
            retry) {
          stream_proven_idle = true;
        } else {
          // Keep host_ids and its budget charge alive until the final fence
          // decision in CleanupGuard.
          pending_host_ids.push_back(PendingHostIds{
              .data = std::move(host_ids),
              .charged_bytes = ids_budget_guard.active ? ids_budget_guard.bytes : 0,
          });
          ids_budget_guard.active = false;
          prior_fence_failed = true;
          return std::unexpected("autotune MoE ids fence failed: " + waited.error());
        }
      } else {
        stream_proven_idle = true;
      }
    }

    bool idle_after_call = stream_proven_idle;
    bool timing_fence_failed = false;
    auto timed = TimeOnDeviceStreamTracked(
        execution, stream, config.options.warmup_runs, config.options.timed_runs,
        [&](providers::NativeStream native_stream) -> std::expected<void, std::string> {
          auto ran = (*program)->Run(*step_launch, native_stream);
          if (!ran) return std::unexpected(ran.error().detail);
          return {};
        },
        pending_fences, unfenced_work, &idle_after_call, &timing_fence_failed, &pending_marks);
    stream_proven_idle = idle_after_call;
    if (!idle_after_call) {
      pending_programs.push_back(std::move(*program));
      if (timing_fence_failed) {
        prior_fence_failed = true;
      }
    }
    return timed;
  };

  auto result = RunStartupAutotune(selection, raceable, timer, config.options);
  return finalize_and_drain(std::move(result));
}

namespace {

namespace fs = std::filesystem;
namespace json = llmp::base::json;

constexpr std::string_view kKernelCacheSubdir = "tuning/kernels";
constexpr std::string_view kKernelCacheFormat = "llmp-kernel-autotune-v2";
constexpr std::size_t kMaxKernelCacheBytes = std::size_t{256} << 10U;
constexpr std::size_t kMaxCachedWinners = 2048;

std::string KernelCacheFilename(const KernelAutotuneCacheKey& key) {
  const std::string material =
      std::format("{}\n{}\n{}\n{}", key.device_class, key.driver, key.build_digest, key.workload);
  const std::string digest = base::ToHex(base::Sha256().Update(material).Finish());
  return std::format("{}.json", std::string_view(digest).substr(0, 24));
}

std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (const char ch : text) {
    if (ch == '"' || ch == '\\') {
      out.push_back('\\');
      out.push_back(ch);
    } else if (static_cast<unsigned char>(ch) >= 0x20) {
      out.push_back(ch);
    }
  }
  out.push_back('"');
  return out;
}

std::optional<ir::OpKey> ParseOpKeyName(std::string_view name) {
  if (name.starts_with("fused.")) {
    const std::string_view tail = name.substr(6);
    for (std::size_t i = 1; i < ir::kFusedKindCount; ++i) {
      const auto kind = static_cast<ir::FusedKind>(i);
      if (ir::FusedKindName(kind) == tail) return ir::Fused(kind);
    }
    return std::nullopt;
  }
  for (std::size_t i = 0; i < ir::kOpCount; ++i) {
    const auto op = static_cast<ir::Op>(i);
    if (op != ir::Op::kFused && ir::OpName(op) == name) return ir::Primitive(op);
  }
  return std::nullopt;
}

}  // namespace

std::string AutotuneWorkloadDigest(const base::Sha256Digest& policy,
                                   std::span<const AutotuneShapeCandidate> shapes,
                                   const AutotuneOptions& options) {
  base::Sha256 hash;
  hash.Update("llmp-kernel-autotune-workload-v1;");
  hash.Update(std::as_bytes(std::span(policy)));
  hash.Update(std::format(";min_speedup:{};rows:", options.min_speedup));
  for (const std::uint64_t rows : options.rows_to_tune) hash.Update(std::format("{},", rows));
  for (const AutotuneShapeCandidate& s : shapes) {
    const format::EncodingParams& p = s.weight_params;
    hash.Update(std::format(";{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}",
                            static_cast<int>(s.op.op), static_cast<int>(s.op.fused),
                            static_cast<int>(s.weight_encoding), static_cast<int>(s.weight_layout),
                            static_cast<int>(s.input_encoding), static_cast<int>(s.input_layout),
                            static_cast<int>(s.output_encoding), static_cast<int>(s.output_layout),
                            s.k, s.n, static_cast<int>(s.glu_kind), s.experts, s.active_experts,
                            s.heads, s.kv_heads, s.kv_len));
    hash.Update(std::format("|{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}", p.k_bits,
                            static_cast<int>(p.codebook), p.tensor_scale, p.bits, p.group,
                            static_cast<int>(p.scale), static_cast<int>(p.zero_point),
                            static_cast<int>(p.symmetric), static_cast<int>(p.f16_activations),
                            static_cast<int>(p.fp4_inputs), static_cast<int>(p.fp8_inputs),
                            static_cast<int>(p.half_bit), static_cast<int>(p.ring_signs),
                            static_cast<int>(p.mla_fp8_split), p.block_rows, p.block_cols,
                            static_cast<int>(p.fractional_offset), static_cast<int>(p.i8_inputs),
                            static_cast<int>(p.signed_codes)));
  }
  return base::ToHex(hash.Finish());
}

std::filesystem::path KernelAutotuneCachePath(const std::filesystem::path& state_dir,
                                              const KernelAutotuneCacheKey& key) {
  return state_dir / kKernelCacheSubdir / KernelCacheFilename(key);
}

std::optional<OwnedTunedShapes> LoadKernelAutotuneCache(const std::filesystem::path& state_dir,
                                                        const KernelAutotuneCacheKey& key) {
  if (state_dir.empty() || key.device_class.empty() || key.build_digest.empty()) {
    return std::nullopt;
  }
  const auto text =
      platform::ReadSmallFile(KernelAutotuneCachePath(state_dir, key), kMaxKernelCacheBytes);
  if (!text) return std::nullopt;

  json::Limits limits;
  limits.max_bytes = kMaxKernelCacheBytes;
  auto doc = json::Parse(*text, limits);
  if (!doc || !doc->root().is_object()) return std::nullopt;

  const json::Value root = doc->root();
  const auto fmt = root.find("format");
  const auto dev = root.find("device_class");
  const auto drv = root.find("driver");
  const auto bld = root.find("build_digest");
  const auto work = root.find("workload");
  const auto winners = root.find("winners");
  if (!fmt || !fmt->is_string() || fmt->string() != kKernelCacheFormat || !dev ||
      !dev->is_string() || dev->string() != key.device_class || !drv || !drv->is_string() ||
      drv->string() != key.driver || !bld || !bld->is_string() ||
      bld->string() != key.build_digest || !work || !work->is_string() ||
      work->string() != key.workload || !winners || !winners->is_array() ||
      winners->size() > kMaxCachedWinners) {
    return std::nullopt;
  }

  OwnedTunedShapes out;
  for (std::size_t i = 0; i < winners->size(); ++i) {
    const json::Value item = winners->at(i);
    if (!item.is_object()) return std::nullopt;
    const auto impl = item.find("impl");
    const auto rows = item.find("rows");
    const auto k = item.find("k");
    const auto n = item.find("n");
    if (!impl || !impl->is_string() || impl->string().empty() || !rows || !rows->is_integer() ||
        !k || !k->is_integer() || !n || !n->is_integer()) {
      return std::nullopt;
    }
    const auto rows_v = rows->int64();
    const auto k_v = k->int64();
    const auto n_v = n->int64();
    if (!rows_v || *rows_v <= 0 || *rows_v > UINT32_MAX || !k_v || *k_v <= 0 || *k_v > UINT32_MAX ||
        !n_v || *n_v <= 0 || *n_v > UINT32_MAX) {
      return std::nullopt;
    }

    execution::TunedShape shape{};
    shape.rows = static_cast<std::uint32_t>(*rows_v);
    shape.k = static_cast<std::uint32_t>(*k_v);
    shape.n = static_cast<std::uint32_t>(*n_v);
    shape.measured_winner = true;

    if (const auto wenc = item.find("weight_encoding"); wenc && wenc->is_string()) {
      const auto enc = format::EncodingByName(wenc->string());
      if (!enc) return std::nullopt;
      shape.weight_encoding = *enc;
    }
    if (const auto oenc = item.find("output_encoding"); oenc && oenc->is_string()) {
      const auto enc = format::EncodingByName(oenc->string());
      if (!enc) return std::nullopt;
      shape.output_encoding = *enc;
    }
    if (const auto wbits = item.find("weight_bits"); wbits && wbits->is_integer()) {
      const auto bv = wbits->int64();
      if (!bv || *bv < 0 || *bv > 255) return std::nullopt;
      shape.weight_bits = static_cast<std::uint8_t>(*bv);
    }
    if (const auto cb = item.find("weight_codebook"); cb && cb->is_integer()) {
      const auto cv = cb->int64();
      if (!cv || *cv < 0 || *cv > 255) return std::nullopt;
      const auto codebook = static_cast<format::Codebook>(*cv);
      if (codebook != format::Codebook::kNone) {
        if (!format::IsValidCodebook(codebook)) return std::nullopt;
        shape.weight_codebook = codebook;
      }
    }
    if (const auto ar = item.find("all_rows"); ar && ar->is_bool()) {
      shape.all_rows = ar->boolean();
    }
    if (const auto op = item.find("op"); op && op->is_string()) {
      const auto parsed_op = ParseOpKeyName(op->string());
      if (!parsed_op) return std::nullopt;
      shape.op = *parsed_op;
    }
    if (const auto heads = item.find("heads"); heads && heads->is_integer()) {
      const auto hv = heads->int64();
      if (!hv || *hv < 0 || *hv > UINT16_MAX) return std::nullopt;
      shape.heads = static_cast<std::uint16_t>(*hv);
    }
    if (const auto kv_heads = item.find("kv_heads"); kv_heads && kv_heads->is_integer()) {
      const auto khv = kv_heads->int64();
      if (!khv || *khv < 0 || *khv > UINT16_MAX) return std::nullopt;
      shape.kv_heads = static_cast<std::uint16_t>(*khv);
    }
    if (const auto kv_len = item.find("kv_len"); kv_len && kv_len->is_integer()) {
      const auto klv = kv_len->int64();
      if (!klv || *klv < 0 || *klv > UINT32_MAX) return std::nullopt;
      shape.kv_len = static_cast<std::uint32_t>(*klv);
    }
    if (const auto experts = item.find("experts"); experts && experts->is_integer()) {
      const auto ev = experts->int64();
      if (!ev || *ev < 0 || *ev > UINT16_MAX) return std::nullopt;
      shape.experts = static_cast<std::uint16_t>(*ev);
    }
    if (const auto active_experts = item.find("active_experts");
        active_experts && active_experts->is_integer()) {
      const auto aev = active_experts->int64();
      if (!aev || *aev < 0 || *aev > UINT16_MAX) return std::nullopt;
      shape.active_experts = static_cast<std::uint16_t>(*aev);
    }
    if (const auto gk = item.find("glu_kind"); gk) {
      if (!gk->is_integer()) return std::nullopt;
      const auto gkv = gk->int64();
      if (!gkv || *gkv < 0 || *gkv > static_cast<std::int64_t>(ir::GluKind::kRelu2)) {
        return std::nullopt;
      }
      shape.glu_kind = static_cast<ir::GluKind>(*gkv);
    }
    float speedup = 1.0F;
    if (const auto sp = item.find("speedup"); sp && sp->is_number()) {
      const auto sv = sp->float64();
      if (sv && std::isfinite(*sv) && *sv > 0.0) {
        speedup = static_cast<float>(*sv);
      }
    }
    out.Add(impl->string(), shape, speedup);
  }
  return out;
}

std::expected<void, std::string> SaveKernelAutotuneCache(const std::filesystem::path& state_dir,
                                                         const KernelAutotuneCacheKey& key,
                                                         const OwnedTunedShapes& shapes) {
  if (state_dir.empty() || key.device_class.empty() || key.build_digest.empty()) {
    return std::unexpected("kernel autotune cache requires state_dir, device_class, and build");
  }
  OwnedTunedShapes merged;
  if (auto existing = LoadKernelAutotuneCache(state_dir, key)) {
    merged = std::move(*existing);
  }
  merged.MergeFrom(shapes);

  std::error_code ec;
  const fs::path parent = state_dir / "tuning";
  fs::create_directories(parent, ec);
  if (ec) {
    return std::unexpected(std::format("{}: {}", parent.string(), ec.message()));
  }
  const fs::path dir = state_dir / kKernelCacheSubdir;
  const auto dfd = platform::OpenPrivateDirectory(-1, dir.c_str());
  if (!dfd) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    return std::unexpected(std::format("{}: {}", dir.string(), std::strerror(dfd.error())));
  }

  std::string payload = std::format(
      "{{\"format\":\"{}\",\"device_class\":{},\"driver\":{},\"build_digest\":{},"
      "\"workload\":{},\"winners\":[",
      kKernelCacheFormat, JsonEscape(key.device_class), JsonEscape(key.driver),
      JsonEscape(key.build_digest), JsonEscape(key.workload));
  const auto list = merged.shapes();
  const auto sp = merged.speedups();
  for (std::size_t i = 0; i < list.size() && i < kMaxCachedWinners; ++i) {
    if (i != 0) payload += ',';
    const auto& s = list[i];
    const float raw_speedup = i < sp.size() ? sp[i] : 1.0F;
    const float speedup = (std::isfinite(raw_speedup) && raw_speedup > 0.0F) ? raw_speedup : 1.0F;
    payload += std::format("{{\"impl\":{},\"rows\":{},\"k\":{},\"n\":{},\"speedup\":{:.4f}",
                           JsonEscape(s.implementation), s.rows, s.k, s.n, speedup);
    if (s.weight_encoding) {
      payload +=
          std::format(",\"weight_encoding\":{}", JsonEscape(format::Info(*s.weight_encoding).name));
    }
    if (s.output_encoding) {
      payload +=
          std::format(",\"output_encoding\":{}", JsonEscape(format::Info(*s.output_encoding).name));
    }
    if (s.weight_bits != 0) {
      payload += std::format(",\"weight_bits\":{}", s.weight_bits);
    }
    if (s.weight_codebook) {
      payload +=
          std::format(",\"weight_codebook\":{}", static_cast<std::uint32_t>(*s.weight_codebook));
    }
    if (s.all_rows) {
      payload += ",\"all_rows\":true";
    }
    if (s.op) {
      payload += std::format(",\"op\":{}", JsonEscape(ir::OpKeyName(*s.op)));
    }
    if (s.heads != 0) {
      payload += std::format(",\"heads\":{}", s.heads);
    }
    if (s.kv_heads != 0) {
      payload += std::format(",\"kv_heads\":{}", s.kv_heads);
    }
    if (s.kv_len != 0) {
      payload += std::format(",\"kv_len\":{}", s.kv_len);
    }
    if (s.experts != 0) {
      payload += std::format(",\"experts\":{}", s.experts);
    }
    if (s.active_experts != 0) {
      payload += std::format(",\"active_experts\":{}", s.active_experts);
    }
    if (s.glu_kind) {
      payload += std::format(",\"glu_kind\":{}", static_cast<std::uint32_t>(*s.glu_kind));
    }
    payload += '}';
  }
  payload += "]}\n";

  const std::string name = KernelCacheFilename(key);
  const auto written = platform::ReplacePrivateFile(*dfd, name.c_str(), payload);
  (void)::close(*dfd);
  if (!written) {
    return std::unexpected(
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        std::format("{}: {}", (dir / name).string(), std::strerror(written.error())));
  }
  return {};
}

}  // namespace llmp::runtime
