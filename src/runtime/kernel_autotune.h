// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded startup kernel micro-tuner (Wave 8 Slice 2): races a model's
// layer-0 shapes on its first load on a build, driver and device; the result
// is recorded per workload under the state directory and reused, unraced, by
// later starts (KernelAutotuneCacheKey).
// Races ONLY candidates already numerically qualified by planner::SelectionView
// (never bypassing NumericalEvidence, D-126/D-130), borrows existing activation
// scratch and layer-0 weights (zero extra allocations), runs 1 warmup + 4
// device-event replays per candidate within a bounded wall-time budget (< 50 ms),
// and requires >= 1.03x speedup over the analytical default before populating
// DeviceFacts::tuned (TunedShape::measured_winner = true).
//
// Vendor-free: uses providers/device_runtime.h timing marks and names no GPU
// vendor or kernel library.

#ifndef LLMP_RUNTIME_KERNEL_AUTOTUNE_H_
#define LLMP_RUNTIME_KERNEL_AUTOTUNE_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/device_backend.h"
#include "planner/policy.h"
#include "planner/select.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"

namespace llmp::runtime {

// Heap-stable owner of TunedShape entries and their implementation name strings
// (TunedShape::implementation is a non-owning string_view).
class OwnedTunedShapes {
 public:
  OwnedTunedShapes();
  OwnedTunedShapes(OwnedTunedShapes&&) noexcept;
  OwnedTunedShapes& operator=(OwnedTunedShapes&&) noexcept;
  OwnedTunedShapes(const OwnedTunedShapes&) = delete;
  OwnedTunedShapes& operator=(const OwnedTunedShapes&) = delete;
  ~OwnedTunedShapes();

  // Appends one tuned shape, copying `impl_name` into owned storage.
  void Add(std::string_view impl_name, execution::TunedShape shape, float speedup = 1.0F);
  // Merges `other` into this collection, replacing any entry with the same
  // shape key and appending new ones.
  void MergeFrom(const OwnedTunedShapes& other);

  std::span<const execution::TunedShape> shapes() const;
  std::span<const float> speedups() const;
  std::size_t size() const;
  bool empty() const { return size() == 0; }

 private:
  struct Storage;
  std::unique_ptr<Storage> storage_;
};

// One unique product shape extracted from layer 0 for micro-tuning.
// NOLINTBEGIN(readability-redundant-member-init)
struct AutotuneShapeCandidate {
  ir::OpKey op = ir::Primitive(ir::Op::kMatMul);
  format::Encoding weight_encoding = format::Encoding::kF16;
  format::Layout weight_layout = format::Layout::kDense;
  format::EncodingParams weight_params{};
  format::Encoding input_encoding = format::Encoding::kF32;
  format::Layout input_layout = format::Layout::kDense;
  format::Encoding output_encoding = format::Encoding::kF32;
  format::Layout output_layout = format::Layout::kDense;
  std::uint64_t k = 0;
  std::uint64_t n = 0;
  std::optional<ir::WeightRef> weight_ref{};
  std::optional<ir::WeightRef> up_weight_ref{};
  ir::GluKind glu_kind = ir::GluKind::kSwiGlu;
  // Optional MoE (kMatMulId) / attention (kAttention) dimensions.
  std::uint64_t experts = 0;
  std::uint64_t active_experts = 0;
  std::uint64_t heads = 0;
  std::uint64_t kv_heads = 0;
  std::uint64_t kv_len = 0;
};

struct AutotuneOptions {
  std::uint32_t warmup_runs = 1;
  std::uint32_t timed_runs = 4;
  double min_speedup = 1.03;
  double max_total_ms = 50.0;
  std::vector<std::uint64_t> rows_to_tune{1, 2, 4, 256, 2048};
};

struct AutotuneResult {
  OwnedTunedShapes tuned{};
  std::size_t shapes_tested = 0;
  std::size_t candidates_timed = 0;
  std::size_t candidates_succeeded = 0;
  std::size_t winners_found = 0;
  double elapsed_ms = 0.0;
  std::string last_error{};
};

struct StartupAutotuneConfig {
  bool enabled = true;
  AutotuneOptions options{};
};
// NOLINTEND(readability-redundant-member-init)

// Times a single candidate on `stream` using providers::TimingMark (warmup_runs +
// timed_runs replays), returning the median replay duration in milliseconds.
std::expected<double, std::string> TimeOnDeviceStream(
    providers::DeviceExecution& execution, providers::StreamId stream, std::uint32_t warmup_runs,
    std::uint32_t timed_runs,
    const std::function<std::expected<void, std::string>(providers::NativeStream)>& launch);

// Callback that measures one numerically qualified candidate implementation
// for `(shape, rows)` and returns its median execution time in milliseconds.
using CandidateTimer = std::function<std::expected<double, std::string>(
    std::string_view implementation, const AutotuneShapeCandidate& shape, std::uint64_t rows)>;

// Extracts unique MatMul shapes from layer 0 of `graph` for micro-tuning.
std::vector<AutotuneShapeCandidate> ExtractLayer0MatMulShapes(const ir::Graph& graph);

// Extracts unique layer-0 shapes across kMatMul, kMatMulGlu, kMatMulId, and
// kAttention for multi-candidate micro-tuning.
std::vector<AutotuneShapeCandidate> ExtractLayer0AutotuneShapes(const ir::Graph& graph);

// Persistent cache key for measured kernel autotune winners, keyed by
// (device_class, driver, build_digest, workload). A cached workload is not
// raced again: a restart declares the same tuning, so its kernels and its
// execution identity (which kept conversations are checked against) do not
// flip with timing noise.
struct KernelAutotuneCacheKey {
  std::string device_class;
  std::string driver;
  std::string build_digest;
  // AutotuneWorkloadDigest of what the startup race covers.
  std::string workload{};
};

// The workload a startup race covers, hex: the stage policy's digest
// (which candidates qualify), the shapes and the race's rows and threshold.
std::string AutotuneWorkloadDigest(const base::Sha256Digest& policy,
                                   std::span<const AutotuneShapeCandidate> shapes,
                                   const AutotuneOptions& options);

std::filesystem::path KernelAutotuneCachePath(const std::filesystem::path& state_dir,
                                              const KernelAutotuneCacheKey& key);

// Loads persisted autotune winners for `key` (possibly none: a raced
// workload where every default stood), or returns std::nullopt when absent,
// stale, truncated, or invalid (never refuses serving).
std::optional<OwnedTunedShapes> LoadKernelAutotuneCache(const std::filesystem::path& state_dir,
                                                        const KernelAutotuneCacheKey& key);

// Atomically persists autotune winners (possibly none) under
// `<state_dir>/tuning/kernels/` (0700 dir / atomic replace), merging with
// any existing winners for `key`.
std::expected<void, std::string> SaveKernelAutotuneCache(const std::filesystem::path& state_dir,
                                                         const KernelAutotuneCacheKey& key,
                                                         const OwnedTunedShapes& shapes);

// Runs the bounded, in-memory startup micro-tuner on model load.
// Queries `selection.Candidates(...)` for each `(shape, M)` so ONLY numerically
// qualified candidates are raced, calls `timer` for candidate 0 (analytical
// default) and each challenger, keeps challengers with
// `default_ms / best_ms >= options.min_speedup` (default 1.03x), and stops if
// wall time exceeds `options.max_total_ms` (default 50 ms).
std::expected<AutotuneResult, std::string> RunStartupAutotune(
    const planner::SelectionView& selection, std::span<const AutotuneShapeCandidate> shapes,
    const CandidateTimer& timer, const AutotuneOptions& options = {});

// Runs `RunStartupAutotune` when `config.enabled` is true; otherwise returns
// an empty `AutotuneResult` without invoking `timer`.
std::expected<AutotuneResult, std::string> MaybeRunStartupAutotune(
    const StartupAutotuneConfig& config, const planner::SelectionView& selection,
    std::span<const AutotuneShapeCandidate> shapes, const CandidateTimer& timer);

// Computes the remaining catalog/metadata cap under `raw_cap` after accounting
// for pre-start unbooked host/token/request charges (which are booked into the
// catalog only once the node starts).
std::uint64_t EffectiveStartupMetadataCap(std::uint64_t raw_cap, bool open_for_setup,
                                          std::uint64_t host_counted, std::uint64_t token_charged,
                                          std::uint64_t request_charged);

// Enforces an optional pre-Start startup cap (when node_budget == 0 and
// startup_cap > 0) before delegating to `try_charge_host`.
bool TryReserveStartupAutotuneBudget(std::uint64_t node_budget, std::uint64_t startup_cap,
                                     std::uint64_t occupancy, std::uint64_t host_counted,
                                     std::uint64_t token_charged, std::uint64_t request_charged,
                                     std::uint64_t bytes,
                                     const std::function<bool(std::uint64_t)>& try_charge_host);

// Computes the tightly packed single-expert byte stride for a kMatMulId probe
// shape inside RunBackendStartupAutotune's compact VMM buffer (0 for other ops).
std::expected<std::uint64_t, std::string> ProbeCompactExpertStride(
    const AutotuneShapeCandidate& shape);

// Builds a probe-only expert_stride callback returning the compact
// single-expert stride for every kMatMulId shape in `shapes` (rather than a
// live artifact's interleaved slab pitch).
std::function<std::uint64_t(const ir::WeightRef&)> MakeProbeExpertStride(
    std::span<const AutotuneShapeCandidate> shapes);

// Full model-load startup micro-tuner over a device backend:
// - Returns an empty `AutotuneResult` immediately when `!config.enabled`,
//   `shapes.empty()`, `registry.size() == 0`, or no `(shape, M)` has >= 2
//   numerically qualified candidates in `planner::SelectionView` (zero device
//   allocations, zero probe backend creation).
// - Otherwise creates a temporary probe backend via `make_probe_backend`,
//   allocates one bounded temporary VMM buffer in `memory` (`device_class`),
//   zero-fills the weight/activation regions, races only `SelectionView::Candidates()`
//   using real lowered `StepProgram::Run` timed with `TimeOnDeviceStream`, and
//   releases all temporary backend and VMM resources before returning.
std::expected<AutotuneResult, std::string> RunBackendStartupAutotune(
    const StartupAutotuneConfig& config, const planner::DeviceFacts& device,
    const execution::Registry& registry, const planner::Policy& policy,
    std::span<const AutotuneShapeCandidate> shapes, providers::VmmProvider& memory,
    std::size_t device_class, providers::DeviceExecution& execution, providers::StreamId stream,
    const std::function<std::expected<std::unique_ptr<kernels::DeviceBackend>, std::string>()>&
        make_probe_backend,
    const std::function<bool(std::uint64_t)>& charge,
    const std::function<void(std::uint64_t)>& release,
    const std::function<bool(std::uint64_t)>& reserve_vmm = {},
    const std::function<void(std::uint64_t)>& release_vmm = {},
    const std::function<std::uint64_t(const ir::WeightRef&)>& probe_expert_stride = {});

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_KERNEL_AUTOTUNE_H_
