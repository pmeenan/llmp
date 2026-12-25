// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/exl3/selected_source.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/sha256.h"
#include "format/tensor_format.h"
#include "ir/graph.h"
#include "kernels/common/composite_source.h"
#include "kernels/exl3/grouped_moe.h"
#include "kernels/exl3/heavy_moe.h"
#include "kernels/exl3/implementations.h"
#include "kernels/exl3/input_conversion.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/mxfp8_recon.h"
#include "kernels/exl3/recon_gemm.h"
#include "kernels/exl3/reconstruction_tuning.h"
#include "llmp_exl3_kernels.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::exl3 {
namespace {
using kernels::SelectedOperand;
using kernels::SelectedWorkspace;
using Failure = kernels::KernelFailure;

std::unexpected<Failure> Reject(std::string message) {
  return std::unexpected(Failure{.detail = std::move(message)});
}
Failure Convert(const KernelFailure& failure) {
  return {.error = failure.error == KernelError::kUnknown ? kernels::KernelError::kUnknown
                                                          : kernels::KernelError::kRejected,
          .detail = failure.detail};
}
// A descriptor's current address (0 for an empty reference).
std::uint64_t Address(const TensorRef& tensor) { return tensor ? AddressOf(tensor.facts()) : 0; }
std::uint64_t Align(std::uint64_t bytes) { return (bytes + 255U) / 256U * 256U; }
constexpr std::uint64_t kLocksAligned = (kLockBytes + 255U) / 256U * 256U;
constexpr std::uint64_t kMultiTableSlotBytes = 64U;
constexpr std::uint32_t kMultiTableSlots = 4096U;
// The PDL launch ABI carries four independent trellis/sign/output sets.
constexpr int kPdlHeads = 4;
constexpr bool BatchedGemvRows(int rows) { return rows >= 1 && rows <= 4; }
constexpr std::uint64_t kSiblingTableSlotBytes = kSiblingTablesBytes;
constexpr std::uint32_t kSiblingTableSlots = 1024U;
// Persistent slot region for mixed-K2 EXL3 MoE pointer tables (9 * E * 8 B)
// plus per-expert K2 arrays (3 * E B). 48 KiB holds up to kMaxRoutedExperts (512).
constexpr std::uint64_t kMixedTableSlotBytes = 48ULL * 1024ULL;
constexpr std::uint32_t kMixedTableSlots = 128U;
constexpr std::uint64_t kPersistentTablesBytes =
    (kMultiTableSlots * kMultiTableSlotBytes) + (kSiblingTableSlots * kSiblingTableSlotBytes);
static_assert(kPersistentTablesBytes == (2ULL << 20));
constexpr std::uint64_t kPersistentMixedTablesBytes = kMixedTableSlots * kMixedTableSlotBytes;
constexpr std::uint64_t kPersistent =
    kLocksAligned + kPersistentTablesBytes + kPersistentMixedTablesBytes;

class Runtime final : public SelectedLaunch {
 public:
  Runtime(const kernels::SelectedSource* owner, providers::NativeStream native, int device,
          providers::DeviceExecution& execution, providers::StreamId stream, std::uint64_t locks,
          int sms)
      : SelectedLaunch(owner, native),
        device_(device),
        execution_(execution),
        stream_(stream),
        locks_(locks),
        sms_(sms) {}
  ~Runtime() override {
    for (void* ptr : held_mixed_pinned_) LaunchContext::FreePinnedStaging(ptr);
    for (const auto& w : pending_writes_) {
      if (w.mixed_pinned != nullptr) LaunchContext::FreePinnedStaging(w.mixed_pinned);
    }
    if (heavy_ready_event != nullptr) (void)cudaEventDestroy(heavy_ready_event);
    if (heavy_host_live != nullptr) (void)cudaFreeHost(heavy_host_live);
  }
  bool faulted() const override { return launch && launch->faulted(); }
  // Capture opt-in for the dense decode calls (Call kinds kGemm, kGemv,
  // kMulti, kSibling, kBias, with or without the F32 input conversion) and the
  // fused decode MoE (kCoop, slice D2f-2c): each queues only kernels on the
  // owned stream with operands fixed at Bind (kMulti and kSibling pointer
  // tables live in non-aliased persistent slots populated once before eager
  // execution or BeforeReplay, never re-written on replay; the fused MoE's
  // prepare kernel takes its operands by value and rebuilds its tables, routing
  // and zeroed counters on every replay), and the occupancy queries are
  // host-only and cached. Never after a fault, never off the driver thread. The
  // lock area's deferred zeroing and persistent pointer-table initialization
  // are never recorded: the first eager run or BeforeReplay queues them (XM3c),
  // so a plan bound before any EXL3 run is captured too. The per-pair routed,
  // grouped, fused prefill and reconstruction calls stay uncaptured.
  bool capturable(const kernels::SelectedCall& call) const override;
  std::expected<void, Failure> BeforeReplay() override {
    if (!launch) return {};
    if (auto ready = launch->Initialize(); !ready) return std::unexpected(Convert(ready.error()));
    if (auto flushed = FlushPendingTables(/*require_not_capturing=*/true); !flushed)
      return std::unexpected(flushed.error());
    return {};
  }
  // Bind runs on the owning device driver, before submission/capture. Lower
  // only builds immutable descriptors and may run concurrently without entering
  // this state. Unused registered sources claim no live lock context/handle.
  std::expected<void, Failure> Ensure() {
    if (launch) return {};
    auto lt = ReconGemm::Create();
    if (!lt) return std::unexpected(Convert(lt.error()));
    auto made = LaunchContext::Create(device_, execution_, stream_, locks_, true);
    if (!made) return std::unexpected(Convert(made.error()));
    if ((*made)->sm_count() != sms_) return Reject("EXL3 source device SM count changed");
    gemm = std::move(*lt);
    launch = std::move(*made);
    return {};
  }
  // Content-addressed, immutable-for-Runtime-lifetime persistent table slots.
  // SelectedLaunch outlives every Bound call and every Recorded CUDA graph, so
  // slots are never recycled while Runtime is live; identical Bind() payloads
  // deduplicate to the same device address with no extra table writes.
  // Each slot is validated against CheckMultiGemm / CheckSiblingGemm before
  // allocating a slot or enqueueing a PendingTableWrite, so a rejected Bind
  // never leaves invalid writes pending.
  std::expected<std::optional<std::uint64_t>, KernelFailure> ReserveMultiTable(
      const MultiLinearOperands& operands, const MultiGemmPlan& plan, int coresident) {
    const std::scoped_lock lock(table_mutex_);
    if (const auto found = multi_tables_.find(operands.written); found != multi_tables_.end()) {
      MultiLinearOperands candidate = operands;
      candidate.trellis_table = found->second;
      candidate.suh_table = found->second + 16;
      candidate.svh_table = found->second + 32;
      if (auto checked = CheckMultiGemm(candidate, plan, coresident, locks_); !checked) {
        return std::unexpected(checked.error());
      }
      return found->second;
    }
    if (next_multi_slot_ >= kMultiTableSlots) {
      return std::nullopt;
    }
    const std::uint64_t addr = locks_ + kLocksAligned + (next_multi_slot_ * kMultiTableSlotBytes);
    MultiLinearOperands candidate = operands;
    candidate.trellis_table = addr;
    candidate.suh_table = addr + 16;
    candidate.svh_table = addr + 32;
    if (auto checked = CheckMultiGemm(candidate, plan, coresident, locks_); !checked) {
      return std::unexpected(checked.error());
    }
    ++next_multi_slot_;
    multi_tables_.emplace(operands.written, addr);
    pending_writes_.push_back(
        PendingTableWrite{.addr = addr, .is_sibling = false, .multi_words = operands.written});
    return addr;
  }
  std::expected<std::optional<std::uint64_t>, KernelFailure> ReserveSiblingTable(
      const SiblingLinearOperands& operands, const SiblingPlan& plan, int coresident) {
    SiblingTableKey key{
        .count = operands.count,
        .bits = operands.weights[0].bits,
        .half_bit = operands.weights[0].half_bit,
        .output = operands.output,
    };
    for (int i = 0; i < operands.count; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      key.trellis[idx] = operands.weights[idx].trellis;
      key.suh[idx] = operands.weights[idx].suh;
      key.svh[idx] = operands.weights[idx].svh;
      key.y[idx] = operands.y[idx];
      key.full_n[idx] = operands.weights[idx].n;
      key.slice_n[idx] = plan.slice_n[idx];
      key.slice_count[idx] = plan.slice_count[idx];
    }
    const std::scoped_lock lock(table_mutex_);
    if (const auto found = sibling_tables_.find(key); found != sibling_tables_.end()) {
      SiblingLinearOperands candidate = operands;
      candidate.tables = found->second;
      if (auto checked = CheckSiblingGemm(candidate, plan, coresident, locks_); !checked) {
        return std::unexpected(checked.error());
      }
      return found->second;
    }
    if (next_sibling_slot_ >= kSiblingTableSlots) {
      return std::nullopt;
    }
    const std::uint64_t base = locks_ + kLocksAligned + (kMultiTableSlots * kMultiTableSlotBytes);
    const std::uint64_t addr = base + (next_sibling_slot_ * kSiblingTableSlotBytes);
    SiblingLinearOperands candidate = operands;
    candidate.tables = addr;
    if (auto checked = CheckSiblingGemm(candidate, plan, coresident, locks_); !checked) {
      return std::unexpected(checked.error());
    }
    ++next_sibling_slot_;
    sibling_tables_.emplace(key, addr);
    PendingTableWrite pending{
        .addr = addr, .is_sibling = true, .sibling = candidate, .sibling_plan = plan};
    pending_writes_.push_back(std::move(pending));
    return addr;
  }
  // Reserves a persistent cataloged slot for mixed-K2 EXL3 MoE device tables
  // (9 * E * 8 B pointer table + 3 * E * 1 B k2 arrays, aligned to 256 B).
  std::expected<std::optional<std::uint64_t>, KernelFailure> ReserveMixedTable(
      std::span<const std::byte> payload) {
    if (payload.empty() || payload.size() > kMixedTableSlotBytes) {
      return std::unexpected(
          KernelFailure{.error = KernelError::kRejected,
                        .detail = "mixed-K2 EXL3 table payload exceeds persistent slot bytes"});
    }
    const std::string key(reinterpret_cast<const char*>(payload.data()), payload.size());
    const std::scoped_lock lock(table_mutex_);
    if (const auto found = mixed_tables_.find(key); found != mixed_tables_.end()) {
      return found->second;
    }
    if (next_mixed_slot_ >= kMixedTableSlots) {
      return std::nullopt;
    }
    const std::uint64_t base = locks_ + kLocksAligned + kPersistentTablesBytes;
    const std::uint64_t addr = base + (next_mixed_slot_ * kMixedTableSlotBytes);
    void* pinned = LaunchContext::AllocPinnedStaging(payload.size());
    if (pinned == nullptr) {
      return std::unexpected(
          KernelFailure{.error = KernelError::kUnknown,
                        .detail = "EXL3 failed allocating pinned staging for mixed-K2 table"});
    }
    ++next_mixed_slot_;
    std::memcpy(pinned, payload.data(), payload.size());
    mixed_tables_.emplace(key, addr);
    pending_writes_.push_back(PendingTableWrite{
        .addr = addr, .is_mixed = true, .mixed_pinned = pinned, .mixed_size = payload.size()});
    return addr;
  }
  // Flushes any pending persistent pointer-table writes on the owned stream.
  // Never writes into a CUDA graph capture: if `require_not_capturing` is true
  // (BeforeReplay), refuses inside a capture; otherwise leaves writes pending
  // until BeforeReplay or the next eager Run. Returns whether any work was queued.
  std::expected<bool, Failure> FlushPendingTables(bool require_not_capturing) {
    {
      const std::scoped_lock lock(table_mutex_);
      if (pending_writes_.empty()) return false;
    }
    if (!launch) return Reject("EXL3 launch context is not initialized");
    if (!launch->on_owner_thread()) {
      return Reject("an EXL3 launch context is used only on its device driver's thread");
    }
    if (launch->faulted()) {
      return Reject("the launch context faulted earlier; its stream awaits recovery");
    }
    auto* const cuda_stream = static_cast<cudaStream_t>(stream().handle);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (const cudaError_t queried = cudaStreamIsCapturing(cuda_stream, &status);
        queried != cudaSuccess) {
      (void)cudaGetLastError();
      return std::unexpected(
          Failure{.error = kernels::KernelError::kUnknown,
                  .detail = std::string("reading the stream's capture state failed: ") +
                            cudaGetErrorString(queried)});
    }
    if (status != cudaStreamCaptureStatusNone) {
      if (require_not_capturing) {
        return Reject("EXL3 persistent pointer tables cannot be initialized inside a capture");
      }
      return false;
    }
    std::vector<PendingTableWrite> writes;
    {
      const std::scoped_lock lock(table_mutex_);
      writes.swap(pending_writes_);
    }
    bool queued = false;
    for (std::size_t i = 0; i < writes.size(); ++i) {
      const auto& write = writes[i];
      std::expected<void, KernelFailure> res =
          write.is_mixed
              ? launch->WriteDeviceBytes(write.addr, write.mixed_pinned, write.mixed_size)
              : (write.is_sibling ? launch->PrepareSiblingTables(write.sibling, write.sibling_plan)
                                  : launch->WritePointerTable(write.addr, write.multi_words));
      if (queued) res = launch->AfterQueued(std::move(res));
      if (!res) {
        const std::scoped_lock lock(table_mutex_);
        if (!queued) {
          // Nothing queued yet: keep `mixed_pinned` intact so retry works and
          // ~Runtime() frees it exactly once.
          pending_writes_.insert(pending_writes_.begin(), writes.begin(), writes.end());
        } else {
          // Earlier writes may already be in flight on the stream: hold all
          // remaining pinned buffers until ~Runtime().
          for (std::size_t j = i; j < writes.size(); ++j) {
            if (writes[j].is_mixed && writes[j].mixed_pinned != nullptr) {
              held_mixed_pinned_.push_back(writes[j].mixed_pinned);
            }
          }
        }
        return std::unexpected(Convert(res.error()));
      }
      if (write.is_mixed && write.mixed_pinned != nullptr) {
        const std::scoped_lock lock(table_mutex_);
        held_mixed_pinned_.push_back(write.mixed_pinned);
      }
      queued = true;
    }
    return queued;
  }
  std::unique_ptr<LaunchContext> launch;
  std::unique_ptr<ReconGemm> gemm;
  grouped::GemmBlocks grouped_blocks{};
  bool grouped_prepared = false;
  // The heavy-expert tier's GEMMs' co-resident blocks (heavy::Prepare), once,
  // plus pinned host storage and event for async live-count D2H (eliminates empty batches).
  heavy::GemmBlocks heavy_blocks{};
  bool heavy_prepared = false;
  std::int32_t* heavy_host_live = nullptr;
  cudaEvent_t heavy_ready_event = nullptr;

 private:
  struct SiblingTableKey {
    std::array<std::uint64_t, kMaxSiblings> trellis{};
    std::array<std::uint64_t, kMaxSiblings> suh{};
    std::array<std::uint64_t, kMaxSiblings> svh{};
    std::array<std::uint64_t, kMaxSiblings> y{};
    std::array<int, kMaxSiblings> full_n{};
    std::array<int, kMaxSiblings> slice_n{};
    std::array<int, kMaxSiblings> slice_count{};
    int count = 0;
    int bits = 0;
    bool half_bit = false;
    Output output = Output::kF16;
    auto operator<=>(const SiblingTableKey&) const = default;
  };
  struct PendingTableWrite {
    std::uint64_t addr = 0;
    bool is_sibling = false;
    bool is_mixed = false;
    std::array<std::uint64_t, 6> multi_words{};
    SiblingLinearOperands sibling{};
    SiblingPlan sibling_plan{};
    void* mixed_pinned = nullptr;
    std::size_t mixed_size = 0;
  };
  int device_;
  providers::DeviceExecution& execution_;
  providers::StreamId stream_;
  std::uint64_t locks_;
  int sms_;
  std::mutex table_mutex_;
  std::uint32_t next_multi_slot_ = 0;
  std::uint32_t next_sibling_slot_ = 0;
  std::uint32_t next_mixed_slot_ = 0;
  std::map<std::array<std::uint64_t, 6>, std::uint64_t> multi_tables_;
  std::map<SiblingTableKey, std::uint64_t> sibling_tables_;
  std::map<std::string, std::uint64_t, std::less<>> mixed_tables_;
  std::vector<PendingTableWrite> pending_writes_;
  std::vector<void*> held_mixed_pinned_;
};

enum class Kind : std::uint8_t {
  kGemm,
  kGemv,
  kMulti,
  kSibling,
  kReconstruct,
  kFused,
  kDenseMxfp8,
  kDenseMxfp8Sibling,
  kDenseMxfp8Glu,
  kBias,
  kRouted,
  kCoop,
  kGrouped,
  kMoeFused
};

struct BatchReconstruction {
  std::uint64_t table = 0;
  std::vector<std::uint64_t> words;
  ReconGemmOperands product;
};

class Bound final : public BoundSelectedCall {
 public:
  Bound(Runtime& runtime, Kernel kernel, Kind kind)
      : runtime_(runtime), kernel_(kernel), kind_(kind) {}
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (stream.handle != runtime_.stream().handle)
      return Reject("an EXL3 operation cannot launch on a foreign stream");
    if (convert_elements != 0) {
      auto converted = runtime_.launch->ConvertInputF32(convert_x, convert_y, convert_elements);
      if (!converted) return std::unexpected(Convert(converted.error()));
    }
    std::expected<void, KernelFailure> ran;
    switch (kind_) {
      case Kind::kGemm:
        if (batch_count > 1) {
          for (int b = 0; b < batch_count;) {
            const auto bi = static_cast<std::size_t>(b);
            LinearOperands slice = linear;
            slice.weights = batch_weights[bi];
            slice.x = linear.x + (static_cast<std::uint64_t>(b) * batch_x_stride);
            slice.y = linear.y + (static_cast<std::uint64_t>(b) * batch_y_stride);
            if (batch_gemm_plans.empty() && BatchedGemvRows(linear.m) && batch_count - b > 1) {
              const auto count = std::min(batch_count - b, kPdlHeads);
              const auto heads =
                  std::span(batch_weights).subspan(bi, static_cast<std::size_t>(count));
              auto batched = runtime_.launch->TryBatchedGemv(slice, plan, heads, batch_x_stride,
                                                             batch_y_stride);
              if (!batched) {
                ran = std::unexpected(batched.error());
                if (b != 0) ran = runtime_.launch->AfterQueued(std::move(ran));
                break;
              }
              if (*batched) {
                b += count;
                continue;
              }
            }
            const GemmPlan& slice_plan = batch_gemm_plans.empty() ? plan : batch_gemm_plans[bi];
            auto one = kernel_.Run(*runtime_.launch, slice, slice_plan, 0);
            ran = b == 0 ? std::move(one) : runtime_.launch->AfterQueued(std::move(one));
            if (!ran) break;
            ++b;
          }
        } else {
          ran = kernel_.Run(*runtime_.launch, linear, plan, 0);
        }
        break;
      case Kind::kGemv:
        if (batch_count > 1) {
          for (int b = 0; b < batch_count; ++b) {
            const auto bi = static_cast<std::size_t>(b);
            LinearOperands slice = linear;
            slice.weights = batch_weights[bi];
            slice.x = linear.x + (static_cast<std::uint64_t>(b) * batch_x_stride);
            slice.y = linear.y + (static_cast<std::uint64_t>(b) * batch_y_stride);
            const GemvPlan& slice_plan = batch_gemv_plans.empty() ? gemv : batch_gemv_plans[bi];
            auto one = kernel_.Run(*runtime_.launch, slice, slice_plan, 0);
            ran = b == 0 ? std::move(one) : runtime_.launch->AfterQueued(std::move(one));
            if (!ran) break;
          }
        } else {
          ran = kernel_.Run(*runtime_.launch, linear, gemv, 0);
        }
        break;
      case Kind::kMulti:
        if (persistent_table_ != 0) {
          auto flushed = runtime_.FlushPendingTables(/*require_not_capturing=*/false);
          if (!flushed) return std::unexpected(flushed.error());
          ran = kernel_.Run(*runtime_.launch, multi, multi_plan);
          if (*flushed) ran = runtime_.launch->AfterQueued(std::move(ran));
        } else {
          ran = runtime_.launch->WritePointerTable(multi.trellis_table, multi.written);
          if (ran) {
            ran = runtime_.launch->AfterQueued(kernel_.Run(*runtime_.launch, multi, multi_plan));
          }
        }
        break;
      case Kind::kSibling:
        if (persistent_table_ != 0) {
          auto flushed = runtime_.FlushPendingTables(/*require_not_capturing=*/false);
          if (!flushed) return std::unexpected(flushed.error());
          ran = runtime_.launch->SiblingGemm(sibling, sibling_plan, /*prepare_tables=*/false);
          if (*flushed) ran = runtime_.launch->AfterQueued(std::move(ran));
        } else {
          ran = runtime_.launch->SiblingGemm(sibling, sibling_plan, /*prepare_tables=*/true);
        }
        break;
      case Kind::kRouted:
        ran = kernel_.Run(*runtime_.launch, routed, multi_plan);
        break;
      case Kind::kCoop:
        if (mixed_coop) {
          auto flushed = runtime_.FlushPendingTables(/*require_not_capturing=*/false);
          if (!flushed) return std::unexpected(flushed.error());
          ran = runtime_.launch->MoeCoopMixed(coop_mixed);
          if (*flushed) ran = runtime_.launch->AfterQueued(std::move(ran));
        } else {
          ran = runtime_.launch->MoeCoop(coop);
        }
        break;
      case Kind::kMoeFused:
        if (mixed_coop) {
          auto flushed = runtime_.FlushPendingTables(/*require_not_capturing=*/false);
          if (!flushed) return std::unexpected(flushed.error());
          const int sub = moe_fused_sub_tokens > 0 ? moe_fused_sub_tokens : moe_fused.tokens;
          const int lw = moe_fused.logical_width > 0 ? moe_fused.logical_width : moe_fused.width;
          const bool need_x_half = moe_fused.x_is_f32 || lw < moe_fused.width;
          const std::uint64_t x_elem_bytes = moe_fused.x_is_f32 ? 4ULL : 2ULL;
          bool any_queued = *flushed;
          for (int t0 = 0; t0 < moe_fused.tokens; t0 += sub) {
            const int bt = std::min(sub, moe_fused.tokens - t0);
            MoeFusedOperands sub_prep = moe_fused;
            sub_prep.tokens = bt;
            sub_prep.x = moe_fused.x + (static_cast<std::uint64_t>(t0) *
                                        static_cast<std::uint64_t>(lw) * x_elem_bytes);
            sub_prep.ids = moe_fused.ids + (static_cast<std::uint64_t>(t0) * moe_fused.ids_stride);
            sub_prep.weights =
                moe_fused.weights + (static_cast<std::uint64_t>(t0) * moe_fused.weights_stride);
            sub_prep.y = moe_fused.y +
                         (static_cast<std::uint64_t>(t0) * static_cast<std::uint64_t>(lw) * 4ULL);
            auto prep = runtime_.launch->PrepareMoeFusedRoutingOnly(sub_prep);
            if (!prep) {
              ran = any_queued ? runtime_.launch->AfterQueued(std::move(prep)) : std::move(prep);
              break;
            }
            any_queued = true;
            MoeFusedMixedOperands sub_mix = moe_fused_mixed;
            sub_mix.tokens = bt;
            sub_mix.x = need_x_half ? sub_prep.x_half : sub_prep.x;
            sub_mix.y = sub_prep.y;
            ran = runtime_.launch->AfterQueued(runtime_.launch->MoeFusedMixed(sub_mix));
            if (!ran) break;
          }
        } else if (moe_fused.heavy_rows > 0) {
          const LaunchContext::HeavyTier tier{
              .plan = &PlanHeavy, .run = &RunHeavy, .context = this};
          ran = runtime_.launch->MoeFused(moe_fused, &tier);
        } else {
          ran = runtime_.launch->MoeFused(moe_fused);
        }
        break;
      case Kind::kGrouped:
        ran = runtime_.launch->Run([&](void* native) -> std::expected<void, KernelFailure> {
          bool queued = false;
          auto failed = grouped::Run(grouped_moe, runtime_.launch->sm_count(), grouped_blocks,
                                     native, &queued);
          if (!failed.empty())
            return std::unexpected(
                KernelFailure{.error = queued ? KernelError::kUnknown : KernelError::kRejected,
                              .detail = std::move(failed)});
          return {};
        });
        break;
      case Kind::kReconstruct:
      case Kind::kFused:
        if (!batch_recon) {
          ran = kernel_.Run(*runtime_.launch, *runtime_.gemm, recon, algorithms);
          break;
        }
        ran = RunBatch();

        break;
      case Kind::kDenseMxfp8:
        ran = runtime_.launch->DenseMxfp8(dense_mxfp8);
        break;
      case Kind::kDenseMxfp8Sibling:
        for (std::size_t i = 0; i < dense_mxfp8_siblings.size(); ++i) {
          ran = runtime_.launch->DenseMxfp8(dense_mxfp8_siblings[i]);
          if (i > 0) ran = runtime_.launch->AfterQueued(std::move(ran));
          if (!ran) break;
        }
        break;
      case Kind::kDenseMxfp8Glu:
        ran = runtime_.launch->Run([&](void* native) -> std::expected<void, KernelFailure> {
          return LaunchGluToMxfp8(native, dense_mxfp8_glu.gate, dense_mxfp8_glu.up,
                                  dense_mxfp8.x_mxfp8, dense_mxfp8.m, dense_mxfp8.weights.k,
                                  dense_mxfp8.x_is_f32, dense_mxfp8_glu.kind, dense_mxfp8_glu.limit,
                                  dense_mxfp8_glu.alpha);
        });
        if (ran) {
          ran = runtime_.launch->AfterQueued(runtime_.launch->DenseMxfp8(dense_mxfp8));
        }
        break;
      case Kind::kBias:
        ran = kernel_.Run(*runtime_.launch, bias);
        break;
    }
    if (convert_elements != 0) ran = runtime_.launch->AfterQueued(std::move(ran));
    if (!ran) return std::unexpected(Convert(ran.error()));
    return {};
  }
  std::expected<void, KernelFailure> RunBatch() const {
    const auto& b = *batch_recon;
    auto& launch = *runtime_.launch;
    for (std::size_t i = 0; i < b.words.size(); i += 8) {
      auto write = launch.WritePointerTable(
          b.table + i * 8,
          std::span(b.words).subspan(i, std::min<std::size_t>(8, b.words.size() - i)));
      if (!write) return i == 0 ? write : launch.AfterQueued(std::move(write));
    }
    // A heterogeneous artifact can change rate between adjacent groups.
    // Reconstruct each run into its own contiguous part of the same slab.
    const auto count = static_cast<unsigned>(batch_count);
    const auto stride =
        2ULL * static_cast<unsigned>(b.product.k) * static_cast<unsigned>(b.product.n);
    for (unsigned i = 0; i < count;) {
      const auto& w = batch_weights[i];
      unsigned end = i + 1;
      while (end < count && batch_weights[end].bits == w.bits &&
             batch_weights[end].half_bit == w.half_bit)
        ++end;
      auto reconstructed =
          launch.ReconstructBatch(w, b.product.w + stride * i, b.table + 8ULL * i, count, end - i);
      if (!reconstructed) return launch.AfterQueued(std::move(reconstructed));
      i = end;
    }
    return launch.AfterQueued(
        runtime_.gemm->Run(launch, b.product, algorithms.front(), launch.sm_count()));
  }
  std::size_t PrefetchSpans(std::int64_t max_batch_rows, std::uint64_t max_weight_bytes,
                            std::span<SelectedPrefetchSpan> out) const override {
    if (out.empty() || max_batch_rows <= 0 || max_weight_bytes == 0) {
      return 0;
    }
    constexpr std::uint64_t kMaxTotalTrellisBytes = 64ULL << 20;
    int rows = 0;
    std::array<const Weights*, kMaxSiblings> ws{};
    std::size_t w_count = 0;
    switch (kind_) {
      case Kind::kGemv:
      case Kind::kGemm:
        rows = linear.m;
        ws[0] = &linear.weights;
        w_count = 1;
        break;
      case Kind::kMulti:
        rows = multi.m;
        ws[0] = &multi.first;
        ws[1] = &multi.second;
        w_count = 2;
        break;
      case Kind::kSibling:
        rows = sibling.m;
        w_count = static_cast<std::size_t>(std::clamp(sibling.count, 0, kMaxSiblings));
        for (std::size_t i = 0; i < w_count; ++i) {
          ws[i] = &sibling.weights[i];
        }
        break;
      default:
        return 0;
    }
    if (rows < 1 || static_cast<std::int64_t>(rows) > max_batch_rows || w_count == 0) {
      return 0;
    }
    std::uint64_t total_trellis_bytes = 0;
    for (std::size_t i = 0; i < w_count; ++i) {
      if (ws[i]->trellis == 0) return 0;
      const std::uint64_t bytes = TrellisBytes(*ws[i]);
      if (bytes == 0) return 0;
      total_trellis_bytes += bytes;
    }
    if (total_trellis_bytes == 0 || total_trellis_bytes > kMaxTotalTrellisBytes) {
      return 0;
    }
    std::uint64_t remaining = max_weight_bytes;
    std::size_t emitted = 0;
    for (std::size_t i = 0; i < w_count && emitted < out.size() && remaining > 0; ++i) {
      const std::uint64_t bytes = TrellisBytes(*ws[i]);
      const std::uint64_t take = std::min<std::uint64_t>(bytes, remaining);
      out[emitted++] = SelectedPrefetchSpan{
          .data = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(ws[i]->trellis)),
          .bytes = static_cast<std::size_t>(take),
      };
      remaining -= take;
    }
    return emitted;
  }
  // The heavy-expert tier (heavy_moe.h), inside the fused prefill MoE's launches.
  static std::string PlanHeavy(const void* context, int tokens, std::uint64_t x_half, void* stream,
                               bool* queued) {
    const auto& self = *static_cast<const Bound*>(context);
    heavy::Operands h = self.heavy_moe;
    h.tokens = tokens;
    h.x_half = x_half;
    return heavy::Plan(h, stream, queued, self.runtime_.heavy_host_live,
                       self.runtime_.heavy_ready_event);
  }
  static std::string RunHeavy(const void* context, int tokens, std::uint64_t x_half, void* stream,
                              bool* queued) {
    const auto& self = *static_cast<const Bound*>(context);
    heavy::Operands h = self.heavy_moe;
    h.tokens = tokens;
    h.x_half = x_half;
    return heavy::RunPlanned(h, self.runtime_.launch->sm_count(), self.heavy_blocks, stream, queued,
                             self.runtime_.heavy_host_live, self.runtime_.heavy_ready_event);
  }
  std::uint64_t convert_x = 0, convert_y = 0, convert_elements = 0;
  std::uint64_t persistent_table_ = 0;
  MultiLinearOperands multi{};
  SiblingLinearOperands sibling{};
  RoutedLinearOperands routed{};
  MoeCoopOperands coop{};
  MoeCoopMixedOperands coop_mixed{};
  MoeFusedOperands moe_fused{};
  MoeFusedMixedOperands moe_fused_mixed{};
  int moe_fused_sub_tokens = 0;
  std::array<std::vector<std::uint8_t>, 3> mixed_k2_storage{};
  bool mixed_coop = false;
  int batch_count = 1;
  std::uint64_t batch_x_stride = 0, batch_y_stride = 0;
  std::vector<Weights> batch_weights{};
  std::vector<GemvPlan> batch_gemv_plans{};
  std::vector<GemmPlan> batch_gemm_plans{};
  heavy::Operands heavy_moe{};
  heavy::GemmBlocks heavy_blocks{};
  grouped::Operands grouped_moe{};
  grouped::GemmBlocks grouped_blocks{};
  MultiGemmPlan multi_plan{};
  SiblingPlan sibling_plan{};
  GemvPlan gemv{};
  LinearOperands linear{};
  GemmPlan plan{};
  ReconstructedOperands recon{};
  std::unique_ptr<BatchReconstruction> batch_recon;
  DenseMxfp8Operands dense_mxfp8{};
  struct DenseMxfp8GluInfo {
    std::uint64_t gate = 0;
    std::uint64_t up = 0;
    Mxfp8GluKind kind = Mxfp8GluKind::kSwiGluClamp;
    float limit = 0.0F;
    float alpha = 0.0F;
  };
  DenseMxfp8GluInfo dense_mxfp8_glu{};
  std::vector<DenseMxfp8Operands> dense_mxfp8_siblings;
  std::vector<LtAlgorithm> algorithms;
  BiasOperands bias{};

 private:
  Runtime& runtime_;
  Kernel kernel_;
  Kind kind_;
};

// The fused MoE's scratch (MoeCoopOperands), 256-byte aligned pieces.
struct CoopLayout {
  std::uint64_t tables = 0, sel = 0, rw = 0, x_half = 0, had_g = 0, had_u = 0, gu_g = 0, gu_u = 0,
                act_out = 0, d_out = 0, ctr = 0, ctr_bytes = 0, total = 0;
};
// Slot capacity: at least 8 rows of top-k (preserving split-K headroom at small
// token counts) and scaling up to tokens * used for verify batches up to 32 tokens,
// bounded by the kernel's kMoeCoopMaxSlots (256).
int CoopSlots(int used, int tokens) {
  return std::min(kMoeCoopMaxSlots, std::max(8, tokens) * used);
}
CoopLayout CoopScratch(int experts, int used, int tokens, int width, int hidden, int logical_width,
                       bool f32, bool has_bias) {
  const auto slots = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(tokens);
  const auto rows = static_cast<std::uint64_t>(CoopSlots(used, tokens));
  const auto w = static_cast<std::uint64_t>(width);
  const auto f = static_cast<std::uint64_t>(hidden);
  const auto lw = static_cast<std::uint64_t>(logical_width > 0 ? logical_width : width);
  CoopLayout l;
  std::uint64_t at = 0;
  const auto take = [&](std::uint64_t bytes) {
    const std::uint64_t here = at;
    at += Align(bytes);
    return here;
  };
  l.tables = take((has_bias ? 12ULL : 9ULL) * static_cast<std::uint64_t>(experts) * 8ULL);
  l.sel = take(slots * 4ULL);
  l.rw = take(slots * 4ULL);
  l.x_half = f32 ? take(lw * static_cast<std::uint64_t>(tokens) * 2ULL) : 0;
  l.had_g = take(rows * w * 2ULL);
  l.had_u = take(rows * w * 2ULL);
  l.gu_g = take(rows * f * 4ULL);
  l.gu_u = take(rows * f * 4ULL);
  l.act_out = take(rows * f * 2ULL);
  l.d_out = take(rows * w * 4ULL);
  l.ctr_bytes = static_cast<std::uint64_t>(llmp_exl3::MoeCoopCounterInts(
                    static_cast<long long>(rows), tokens, hidden, width)) *
                4ULL;
  l.ctr = take(l.ctr_bytes);
  l.total = at;
  return l;
}

// The fused prefill MoE's scratch (MoeFusedOperands), 256-byte aligned pieces.
struct FusedLayout {
  std::uint64_t tables = 0, count = 0, slot_base = 0, token_sorted = 0, weight_sorted = 0,
                slot_of = 0, order = 0, x_half = 0, state_g = 0, state_u = 0, interm_g = 0,
                interm_u = 0, slots = 0, prompt_xgu = 0, prompt_xd = 0, prompt_items = 0,
                prompt_waves = 0, prompt_counts = 0, total = 0;
  int prompt_item_cap = 0;
  bool has_legacy = false;
  bool has_slots = false;
};
// The heavy-expert tier's bound override: -1 the policy, 0 no heavy tier, a
// row count that bound for every codebook. LLMP_DIAGNOSTIC_EXL3_MOE_HEAVY_ROWS
// sets it once, before the first plan; tests set it directly.
std::atomic<int> heavy_rows_override{-1};

// The heavy-expert tier's shape-aware bound (selected_source.h), or the override.
int HeavyExpertRows(format::Codebook codebook, int width, int hidden, std::uint64_t l2_bytes) {
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first plan
    const char* text = std::getenv("LLMP_DIAGNOSTIC_EXL3_MOE_HEAVY_ROWS");
    if (text == nullptr) return;
    int rows = 0;
    const std::string_view view(text);
    const auto parsed = std::from_chars(view.data(), view.data() + view.size(), rows);
    if (view.empty() || parsed.ec != std::errc{} || parsed.ptr != view.data() + view.size() ||
        rows < 0 || rows > kMoeFusedMaxAssignments) {
      // A mistyped A/B arm must not silently run the policy.
      std::println(stderr, "LLMP_DIAGNOSTIC_EXL3_MOE_HEAVY_ROWS='{}' is 0 (off) or a row count",
                   text);
      std::abort();
    }
    heavy_rows_override.store(rows);
  });
  if (const int rows = heavy_rows_override.load(); rows >= 0) return rows;
  return HeavyExpertRowsForShape(codebook, width, hidden, l2_bytes);
}

FusedLayout FusedScratch(int experts, int used, int tokens, int width, int hidden, bool f32,
                         int groups, int heavy_rows, bool fp8_prefill = false) {
  const auto a = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(tokens);
  const auto e = static_cast<std::uint64_t>(experts);
  const auto w = static_cast<std::uint64_t>(width);
  const auto f = static_cast<std::uint64_t>(hidden);
  const auto temp = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(kMoeFusedRows);
  FusedLayout l;
  std::uint64_t at = 0;
  const auto take = [&](std::uint64_t bytes) {
    const std::uint64_t here = at;
    at += Align(bytes);
    return here;
  };
  const bool use_prompt = experts <= kPromptMaxExperts;
  l.has_legacy = !use_prompt;
  l.has_slots = l.has_legacy || heavy_rows > 0;
  l.tables = take(9ULL * e * 8ULL);
  l.count = take((e + 1ULL) * 8ULL);
  l.slot_base = take(e * 8ULL);
  l.token_sorted = take(a * 8ULL);
  l.weight_sorted = take(a * 2ULL);
  l.slot_of = take(a * 4ULL);
  l.order = take(e * 4ULL);
  l.x_half = f32 ? take(w * static_cast<std::uint64_t>(tokens) * 2ULL) : 0;
  if (l.has_legacy) {
    l.state_g = take(temp * w * 2ULL);
    l.state_u = take(temp * w * 2ULL);
    l.interm_g = take(temp * f * 2ULL);
    l.interm_u = take(temp * f * 2ULL);
  }
  if (l.has_slots) l.slots = take(a * w * 2ULL);
  if (use_prompt) {
    l.prompt_item_cap = MoeFusedPromptItemCap(tokens, used, experts);
    l.prompt_xgu = take(MoeFusedPromptXguBytes(tokens, used, width, fp8_prefill));
    l.prompt_xd = take(MoeFusedPromptXdBytes(tokens, used, hidden, fp8_prefill));
    l.prompt_items = take(static_cast<std::uint64_t>(l.prompt_item_cap) * 16ULL);
    l.prompt_waves = take(256ULL);
    l.prompt_counts = take(256ULL);
  }
  l.total = at;
  return l;
}

class Call final : public SelectedCall {
 public:
  Call(const kernels::SelectedSource* owner, Kind kind, const execution::Implementation* native,
       base::Sha256Digest identity)
      : SelectedCall(owner), kind(kind), native(native), identity(identity) {}
  // Unpinned reconstruction GEMMs take cuBLASLt's heuristic within a
  // workspace; pinned algorithms need none.
  std::uint64_t WorkspaceBytes() const {
    return !algorithms.empty() && algorithms.front().config == decltype(LtAlgorithm::config){}
               ? kReconWorkspaceBytes
               : 0U;
  }
  int SubTokens() const {
    return MoeFusedSubChunkTokens(tokens, used, experts, k, n, groups, kMoeFusedRows,
                                  l2_cache_bytes);
  }
  int HeavyBatch() const { return heavy::BatchExperts(experts, k, n, l2_cache_bytes); }
  std::uint64_t HeavyScratch() const {
    if (heavy_rows <= 0) return 0;
    const std::uint64_t a =
        static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(SubTokens());
    return heavy::ScratchLayout(experts, a, k, n, HeavyBatch()).total;
  }
  std::uint64_t scratch_bytes() const override {
    if (kind == Kind::kBias) return 0;
    if (kind == Kind::kCoop) {
      const int lw = logical_k > 0 ? logical_k : k;
      const bool has_bias =
          static_cast<bool>(g_bias) || static_cast<bool>(u_bias) || static_cast<bool>(d_bias);
      return CoopScratch(experts, used, tokens, k, n, lw, convert_input, has_bias).total;
    }
    if (kind == Kind::kMoeFused) {
      const int lw = logical_k > 0 ? logical_k : k;
      return FusedScratch(experts, used, SubTokens(), k, n, convert_input || lw < k, groups,
                          heavy_rows, fp8_prefill)
                 .total +
             HeavyScratch();
    }
    if (kind == Kind::kGrouped)
      return grouped::ScratchLayout(experts, used, tokens, k, n,
                                    grouped::BatchExperts(experts, k, n, l2_cache_bytes),
                                    grouped_output)
          .total;
    if (kind == Kind::kRouted) {
      const auto pairs = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(tokens);
      const auto table_stride = Align(pairs * sizeof(std::uint64_t));
      const auto pair_input = Align(pairs * static_cast<unsigned>(k) * 2U);
      const bool needs_x_prep = convert_input || (tokens > 1 && x_lanes == 1);
      return (3 * table_stride) + (needs_x_prep ? pair_input : 0) + pair_input;
    }
    if (kind == Kind::kDenseMxfp8 || kind == Kind::kDenseMxfp8Glu) {
      const int slice_n = std::min(n, kReconstructSliceColumns);
      const std::uint64_t x_scratch = (kind == Kind::kDenseMxfp8 && x_prequantized)
                                          ? 0U
                                          : Align(DenseMxfp8InputScratchBytes(rows, k));
      return x_scratch + Align(DenseMxfp8WeightScratchBytes(slice_n, k)) + Align(mxfp8_ws_bytes);
    }
    if (kind == Kind::kDenseMxfp8Sibling) {
      int max_slice_n = 0;
      std::uint64_t max_ws = 0;
      for (const auto& s : mxfp8_siblings) {
        max_slice_n = std::max(max_slice_n, std::min(s.n, kReconstructSliceColumns));
        max_ws = std::max(max_ws, s.ws_bytes);
      }
      const std::uint64_t x_scratch =
          x_prequantized ? 0U : Align(DenseMxfp8InputScratchBytes(rows, k));
      return x_scratch + Align(DenseMxfp8WeightScratchBytes(max_slice_n, k)) + Align(max_ws);
    }
    const auto input = Align(static_cast<std::uint64_t>(rows) * static_cast<unsigned>(k) * 2U);
    const auto conversion =
        convert_input ? Align(static_cast<std::uint64_t>(batch_count) *
                              static_cast<std::uint64_t>(rows) * static_cast<unsigned>(k) * 2U)
                      : 0;
    if (kind == Kind::kMulti) return 256 + (input * 2);
    if (kind == Kind::kSibling)
      return Align(kSiblingTablesBytes) + (input * static_cast<std::uint64_t>(sibling_count));
    if (kind == Kind::kGemm && BatchedGemvRows(rows) && batch_count > 1)
      return conversion + input * static_cast<unsigned>(std::min(batch_count, kPdlHeads));
    if (kind == Kind::kGemm || kind == Kind::kGemv) return conversion + input;
    const auto slice = Align(static_cast<std::uint64_t>(k) *
                             static_cast<unsigned>(std::min(n, kReconstructSliceColumns)) * 2U);
    if (batch_count > 1)
      return conversion + Align(24ULL * static_cast<unsigned>(batch_count)) +
             slice * static_cast<unsigned>(batch_count) + WorkspaceBytes();
    return conversion + slice + WorkspaceBytes() + (kind == Kind::kFused ? 0 : input);
  }
  std::uint64_t host_bytes() const override {
    // At most 16 reconstruction slices. Cover both descriptors (3 KiB),
    // two pinned-algorithm copies (4 KiB), twice the maximum capacity of
    // both per-run slice vectors (8 KiB), slice indices and allocation
    // headers and the two format-part vectors (under 1 KiB). The checked
    // sum is below this 16 KiB owner.
    // Check host_bytes static_asserts remain within budget (Bound grew by SiblingLinearOperands).
    static_assert(sizeof(Call) <= 1536 && sizeof(Bound) <= 3072);
    static_assert(sizeof(LtAlgorithm) <= 128 && sizeof(ReconstructOperands) <= 128 &&
                  sizeof(ReconGemmOperands) <= 128);
    static_assert(kMaxDimension <= 16 * kReconstructSliceColumns);
    return 16384 +
           (batch_count > 1 ? static_cast<std::uint64_t>(batch_count) * (sizeof(Weights) + 64) : 0);
  }
  std::uint64_t launches() const override {
    if (kind == Kind::kCoop) return 5;  // lazy zero, prepare, rotation, gate/up, down
    if (kind == Kind::kMoeFused) {
      // lazy zero + per sub-chunk: prepare, either PromptMoE (build, rot, gu, down = 4) when
      // prompt scratch is allocated or up to 3 row tiers, then gather; the heavy tier's plan,
      // then up to 9 a batch.
      const int sub = SubTokens();
      const std::uint64_t chunks =
          (static_cast<std::uint64_t>(tokens) + static_cast<std::uint64_t>(sub) - 1U) /
          static_cast<std::uint64_t>(sub);
      const std::uint64_t a = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(sub);
      const auto prompt_waves =
          static_cast<std::uint64_t>(MoeFusedPromptWaveCount(sub, used, fp8_prefill));
      const std::uint64_t base_launches =
          experts <= kPromptMaxExperts ? (3U + (3U * prompt_waves)) : 5U;
      const std::uint64_t per_chunk =
          base_launches + (heavy_rows > 0 ? 1U + (9U * static_cast<unsigned>(heavy::Batches(
                                                           experts, a, heavy_rows, HeavyBatch())))
                                          : 0U);
      return 1U + (chunks * per_chunk);
    }
    if (kind == Kind::kGrouped) {
      // lazy zero, route, gather, then per batch reconstruct, arguments and the
      // GEMM, then the scatter.
      const int batch = grouped::BatchExperts(experts, k, n, l2_cache_bytes);
      return 4U + (3U * static_cast<unsigned>((experts + batch - 1) / batch));
    }
    std::uint64_t pdl_groups = 0;
    if (kind == Kind::kSibling) {
      for (int s = 0; s < sibling_count; ++s) {
        pdl_groups += static_cast<std::uint64_t>(sibling_n[static_cast<std::size_t>(s)]) / 128ULL;
      }
    } else {
      pdl_groups = (kind == Kind::kMulti ? 2ULL : 1ULL) * (static_cast<std::uint64_t>(n) / 128ULL);
    }
    const bool pdl_rot =
        !half_bit && (bits == 8 || bits == 6 || bits == 5) && rows >= 1 && rows <= 32 &&
        (rows > 1 ||
         static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(k) * 2ULL > 16384ULL ||
         pdl_groups >= 256ULL);
    if (kind == Kind::kMulti || kind == Kind::kSibling || kind == Kind::kRouted)
      return 3U + (((kind == Kind::kMulti || kind == Kind::kSibling) && pdl_rot) ? 1U : 0U);
    if (kind == Kind::kGemm || kind == Kind::kGemv || kind == Kind::kBias)
      return 1U + (convert_input ? 1U : 0U) +
             (static_cast<std::uint64_t>(batch_count) *
              (1U + ((kind == Kind::kGemm && pdl_rot) ? 1U : 0U)));  // includes lazy lock zeroing
    if (kind == Kind::kDenseMxfp8 || kind == Kind::kDenseMxfp8Glu) {
      const std::uint64_t base = (kind == Kind::kDenseMxfp8 && x_prequantized) ? 1U : 2U;
      return base + (2U * static_cast<unsigned>((n + kReconstructSliceColumns - 1) /
                                                kReconstructSliceColumns));
    }
    if (kind == Kind::kDenseMxfp8Sibling) {
      std::uint64_t total = x_prequantized ? 1U : 2U;
      for (const auto& s : mxfp8_siblings) {
        total += 2U * static_cast<unsigned>((s.n + kReconstructSliceColumns - 1) /
                                            kReconstructSliceColumns);
      }
      return total;
    }
    if (batch_count > 1) {
      const auto count = static_cast<unsigned>(batch_count);
      return (convert_input ? 1U : 0U) + (3U * count + 7U) / 8U + count + 1U;
    }
    return 1U + (convert_input ? 1U : 0U) +
           (2U *
            static_cast<unsigned>((n + kReconstructSliceColumns - 1) / kReconstructSliceColumns)) +
           (kind == Kind::kFused ? 0U : 2U);
  }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace scratch) const override {
    if (launch.owner() != owner()) return Reject("foreign selected-source launch");
    auto& runtime = static_cast<Runtime&>(launch);
    if (auto ready = runtime.Ensure(); !ready) return std::unexpected(ready.error());
    if (scratch.bytes < scratch_bytes() || scratch.base % 256 != 0 ||
        scratch.base + scratch.bytes < scratch.base)
      return Reject("EXL3 selected operation's declared scratch is not covered");
    if (native == nullptr || execution::IdentityOf(implementation) != identity)
      return Reject("a selected EXL3 identity changed after lowering");
    auto kernel = Kernel::Bind(*native);
    if (!kernel) return std::unexpected(Convert(kernel.error()));
    auto bound = std::make_unique<Bound>(runtime, *kernel, kind);
    const auto disjoint = [&](const TensorRef& tensor) {
      if (!tensor) return false;
      const auto facts = tensor.facts();
      if (!facts.data) return false;
      const auto base = AddressOf(facts);
      const auto bytes = facts.bytes;
      if (base + bytes < base) return false;
      return base >= scratch.base ? base - scratch.base >= scratch.bytes
                                  : scratch.base - base >= bytes;
    };
    if (kind == Kind::kCoop || kind == Kind::kMoeFused) {
      const auto xf = x ? x.facts() : TensorFacts{};
      const auto idsf = ids ? ids.facts() : TensorFacts{};
      const auto wf = routing ? routing.facts() : TensorFacts{};
      const auto yf = y ? y.facts() : TensorFacts{};
      const int lw = logical_k > 0 ? logical_k : k;
      const int lf = logical_n > 0 ? logical_n : n;
      const auto row = static_cast<std::uint64_t>(used) * 4U;
      if (!x || !ids || !routing || !y ||
          xf.type != (convert_input ? StorageType::kF32 : StorageType::kF16) || xf.ne[0] != lw ||
          xf.ne[1] != tokens || xf.ne[2] != 1 || xf.ne[3] != 1 || !xf.contiguous ||
          idsf.type != StorageType::kI32 || idsf.ne[0] != used || idsf.ne[1] != tokens ||
          idsf.ne[2] != 1 || idsf.ne[3] != 1 || idsf.nb[0] != 4 ||
          (tokens > 1 && idsf.nb[1] != ids_stride) || wf.type != StorageType::kF32 ||
          wf.ne[0] != used || wf.ne[1] != tokens || wf.ne[2] != 1 || wf.ne[3] != 1 ||
          wf.nb[0] != 4 || (tokens > 1 && wf.nb[1] != routing_stride) ||
          yf.type != StorageType::kF32 || yf.ne[0] != lw || yf.ne[1] != tokens || yf.ne[2] != 1 ||
          yf.ne[3] != 1 || !yf.contiguous)
        return Reject("EXL3 fused MoE operand descriptors changed before Bind");
      if (scale) {
        const auto sf = scale.facts();
        if (sf.type != StorageType::kF32 || sf.ne[0] != experts || sf.ne[1] != 1 || sf.ne[2] != 1 ||
            sf.ne[3] != 1 || !sf.contiguous || !disjoint(scale))
          return Reject("EXL3 fused MoE scale changed before Bind or overlaps its scratch");
      }
      const auto check_bias = [&](const TensorRef& b, int dim) {
        if (!b) return true;
        const auto bf = b.facts();
        return bf.type == (bias_f32 ? StorageType::kF32 : StorageType::kF16) && bf.ne[0] == dim &&
               bf.ne[1] == experts && bf.ne[2] == 1 && bf.ne[3] == 1 && bf.contiguous &&
               disjoint(b);
      };
      if (!check_bias(g_bias, lf) || !check_bias(u_bias, lf) || !check_bias(d_bias, lw))
        return Reject("EXL3 fused MoE bias changed before Bind or overlaps its scratch");
      if (!disjoint(x) || !disjoint(ids) || !disjoint(routing) || !disjoint(y))
        return Reject("EXL3 fused MoE scratch overlaps an actual operand");
      // The prepare kernel zeroes y before the kernels read the inputs.
      const auto apart = [](const TensorRef& a, const TensorRef& b) {
        if (!a || !b) return true;
        const auto af = a.facts();
        const auto bf = b.facts();
        const auto ab = AddressOf(af);
        const auto bb = AddressOf(bf);
        return ab + af.bytes <= bb || bb + bf.bytes <= ab;
      };
      if (!apart(y, x) || !apart(y, ids) || !apart(y, routing) || !apart(y, scale) ||
          !apart(y, g_bias) || !apart(y, u_bias) || !apart(y, d_bias))
        return Reject("EXL3 fused MoE output overlaps one of its inputs");
      for (const auto& projection : coop_parts)
        if (!std::ranges::all_of(projection, disjoint))
          return Reject("EXL3 fused MoE scratch overlaps an expert weight");
      const auto common = [&](auto& o) {
        for (std::size_t j = 0; j < 3; ++j) {
          o.trellis[j] = Address(coop_parts[j][0]);
          o.suh[j] = Address(coop_parts[j][1]);
          o.svh[j] = Address(coop_parts[j][2]);
          o.trellis_pitch[j] = coop_pitches[j][0];
          o.suh_pitch[j] = coop_pitches[j][1];
          o.svh_pitch[j] = coop_pitches[j][2];
        }
        o.experts = experts;
        o.codebook = codebook;
        o.bits_gu = bits;
        o.half_gu = half_bit;
        o.bits_d = bits_down;
        o.half_d = half_down;
        o.width = k;
        o.hidden = n;
        o.logical_width = lw;
        o.logical_hidden = lf;
        o.used = used;
        o.tokens = tokens;
        o.act = activation;
        o.act_limit = act_limit;
        o.x = Address(x);
        o.x_is_f32 = convert_input;
        o.ids = Address(ids);
        o.ids_stride = tokens > 1 ? ids_stride : row;
        o.weights = Address(routing);
        o.weights_stride = tokens > 1 ? routing_stride : row;
        o.scale = Address(scale);
        o.g_bias = Address(g_bias);
        o.u_bias = Address(u_bias);
        o.d_bias = Address(d_bias);
        o.bias_f32 = bias_f32;
        o.y = Address(y);
      };
      if (kind == Kind::kMoeFused) {
        if (groups < 1 || groups > llmp_exl3::MoeFusedGroups(runtime.launch->sm_count()))
          return Reject("the fused prefill MoE's expert groups exceed the device's");
        const bool need_x_half = convert_input || lw < k;
        const int sub = SubTokens();
        const auto l =
            FusedScratch(experts, used, sub, k, n, need_x_half, groups, heavy_rows, fp8_prefill);
        auto& o = bound->moe_fused;
        common(o);
        o.tables = scratch.base + l.tables;
        o.count = scratch.base + l.count;
        o.slot_base = scratch.base + l.slot_base;
        o.token_sorted = scratch.base + l.token_sorted;
        o.weight_sorted = scratch.base + l.weight_sorted;
        o.slot_of = scratch.base + l.slot_of;
        o.order = scratch.base + l.order;
        o.x_half = need_x_half ? scratch.base + l.x_half : 0;
        o.state_g = l.has_legacy ? scratch.base + l.state_g : 0;
        o.state_u = l.has_legacy ? scratch.base + l.state_u : 0;
        o.interm_g = l.has_legacy ? scratch.base + l.interm_g : 0;
        o.interm_u = l.has_legacy ? scratch.base + l.interm_u : 0;
        o.slots = l.has_slots ? scratch.base + l.slots : 0;
        o.prompt_xgu = l.prompt_item_cap > 0 ? scratch.base + l.prompt_xgu : 0;
        o.prompt_xd = l.prompt_item_cap > 0 ? scratch.base + l.prompt_xd : 0;
        o.prompt_items = l.prompt_item_cap > 0 ? scratch.base + l.prompt_items : 0;
        o.prompt_waves = l.prompt_item_cap > 0 ? scratch.base + l.prompt_waves : 0;
        o.prompt_counts = l.prompt_item_cap > 0 ? scratch.base + l.prompt_counts : 0;
        o.prompt_item_cap = l.prompt_item_cap;
        o.groups = groups;
        o.rows_max = kMoeFusedRows;
        o.heavy_rows = heavy_rows;
        o.fp8_prefill = fp8_prefill;
        if (y_init) {
          if (Address(y_init) != o.y) {
            return Reject("the fused prefill MoE's y_init must alias its output");
          }
          o.accumulate_out = true;
        }
        if (mixed_coop) {
          if (experts > kPromptMaxExperts || l.prompt_item_cap <= 0 || g_bias || u_bias || d_bias ||
              scale) {
            return Reject("mixed-K2 EXL3 prefill MoE requires prompt path without bias/scale");
          }
          const std::size_t e_sz = static_cast<std::size_t>(experts);
          const std::size_t ptr_bytes = 9U * e_sz * sizeof(std::uint64_t);
          std::vector<std::byte> payload(ptr_bytes + (3U * e_sz));
          auto* ptrs = reinterpret_cast<std::uint64_t*>(payload.data());
          for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t part = 0; part < 3; ++part) {
              std::memcpy(ptrs + (((j * 3U) + part) * e_sz), mixed_slice_addrs[j][part].data(),
                          e_sz * sizeof(std::uint64_t));
            }
            bound->mixed_k2_storage[j] = mixed_k2[j];
            std::memcpy(payload.data() + ptr_bytes + (j * e_sz), mixed_k2[j].data(), e_sz);
          }
          auto slot = runtime.ReserveMixedTable(payload);
          if (!slot) return std::unexpected(Convert(slot.error()));
          if (!*slot) return Reject("EXL3 mixed-K2 persistent table pool exhausted");
          bound->mixed_coop = true;
          bound->moe_fused_sub_tokens = sub;
          o.tables = **slot;
          auto& mo = bound->moe_fused_mixed;
          mo = {};
          for (std::size_t j = 0; j < 3; ++j) {
            mo.expert_k2[j] = **slot + ptr_bytes + (j * e_sz);
            mo.expert_k2_host[j] = bound->mixed_k2_storage[j];
          }
          mo.experts = experts;
          mo.width = k;
          mo.hidden = n;
          mo.logical_width = lw;
          mo.logical_hidden = lf;
          mo.used = used;
          mo.tokens = std::min(tokens, sub);
          mo.act = activation;
          mo.act_limit = act_limit;
          mo.x = need_x_half ? o.x_half : o.x;
          mo.count = o.count;
          mo.slot_base = o.slot_base;
          mo.token_sorted = o.token_sorted;
          mo.weight_sorted = o.weight_sorted;
          mo.tables = **slot;
          mo.order = o.order;
          mo.prompt_xgu = o.prompt_xgu;
          mo.prompt_xd = o.prompt_xd;
          mo.prompt_items = o.prompt_items;
          mo.prompt_waves = o.prompt_waves;
          mo.prompt_counts = o.prompt_counts;
          mo.prompt_item_cap = o.prompt_item_cap;
          mo.y = o.y;
          mo.accumulate_out = o.accumulate_out;
          if (auto checked = CheckMoeFusedMixed(mo); !checked)
            return std::unexpected(Convert(checked.error()));
          if (auto prepared = runtime.launch->PrepareMoeFusedMixed(k, n); !prepared)
            return std::unexpected(Convert(prepared.error()));
          return bound;
        }
        if (auto prepared = runtime.launch->PrepareMoeFused(o); !prepared)
          return std::unexpected(Convert(prepared.error()));
        if (heavy_rows > 0) {
          // The GEMMs' shared-memory opt-in and occupancy, once a device runtime,
          // before any capture.
          if (!runtime.heavy_prepared) {
            if (!heavy::Prepare(&runtime.heavy_blocks))
              return Reject("the heavy-expert tier's GEMMs refused their shared memory");
            if (runtime.heavy_host_live == nullptr) {
              void* pinned = nullptr;
              if (cudaMallocHost(&pinned, sizeof(std::int32_t)) != cudaSuccess) {
                (void)cudaGetLastError();
                runtime.heavy_host_live = nullptr;
              } else {
                runtime.heavy_host_live = static_cast<std::int32_t*>(pinned);
              }
            }
            if (runtime.heavy_ready_event == nullptr) {
              if (cudaEventCreateWithFlags(&runtime.heavy_ready_event, cudaEventDisableTiming) !=
                  cudaSuccess) {
                (void)cudaGetLastError();
                runtime.heavy_ready_event = nullptr;
              }
            }
            runtime.heavy_prepared = true;
          }
          auto& h = bound->heavy_moe;
          h = {.experts = experts,
               .width = k,
               .hidden = n,
               .used = used,
               .tokens = sub,
               .logical_width = lw,
               .logical_hidden = lf,
               .act = activation,
               .act_limit = act_limit,
               .g_bias = o.g_bias,
               .u_bias = o.u_bias,
               .d_bias = o.d_bias,
               .bias_f32 = bias_f32,
               .rows = heavy_rows,
               .batch = HeavyBatch(),
               .l2_bytes = l2_cache_bytes,
               .count = o.count,
               .slot_base = o.slot_base,
               .token_sorted = o.token_sorted,
               .weight_sorted = o.weight_sorted,
               .tables = o.tables,
               .x_half = need_x_half ? o.x_half : o.x,
               .slots = o.slots,
               .scratch = scratch.base + l.total,
               .scratch_bytes = scratch.bytes - l.total,
               .reconstruct_gu =
                   llmp_exl3::ReconstructLiveKernel(UpstreamCodebook(codebook), bits, half_bit),
               .reconstruct_d = llmp_exl3::ReconstructLiveKernel(UpstreamCodebook(codebook),
                                                                 bits_down, half_down)};
          if (auto failed = heavy::Check(h); !failed.empty()) return Reject(failed);
          o.heavy_rows = heavy_rows;
          bound->heavy_blocks = runtime.heavy_blocks;
        }
        return bound;
      }
      const bool has_bias =
          static_cast<bool>(g_bias) || static_cast<bool>(u_bias) || static_cast<bool>(d_bias);
      const auto l = CoopScratch(experts, used, tokens, k, n, lw, convert_input, has_bias);
      auto& o = bound->coop;
      common(o);
      o.tables = scratch.base + l.tables;
      o.sel = scratch.base + l.sel;
      o.rw = scratch.base + l.rw;
      o.x_half = convert_input ? scratch.base + l.x_half : 0;
      o.had_g = scratch.base + l.had_g;
      o.had_u = scratch.base + l.had_u;
      o.gu_g = scratch.base + l.gu_g;
      o.gu_u = scratch.base + l.gu_u;
      o.act_out = scratch.base + l.act_out;
      o.d_out = scratch.base + l.d_out;
      o.ctr = scratch.base + l.ctr;
      o.ctr_bytes = l.ctr_bytes;
      o.slots_max = CoopSlots(used, tokens);
      if (mixed_coop) {
        if (has_bias || scale) {
          return Reject("mixed-K2 EXL3 decode MoE does not support bias or expert scale");
        }
        const std::size_t e_sz = static_cast<std::size_t>(experts);
        const std::size_t ptr_bytes = 9U * e_sz * sizeof(std::uint64_t);
        std::vector<std::byte> payload(ptr_bytes + (3U * e_sz));
        auto* ptrs = reinterpret_cast<std::uint64_t*>(payload.data());
        for (std::size_t j = 0; j < 3; ++j) {
          for (std::size_t part = 0; part < 3; ++part) {
            std::memcpy(ptrs + (((j * 3U) + part) * e_sz), mixed_slice_addrs[j][part].data(),
                        e_sz * sizeof(std::uint64_t));
          }
          bound->mixed_k2_storage[j] = mixed_k2[j];
          std::memcpy(payload.data() + ptr_bytes + (j * e_sz), mixed_k2[j].data(), e_sz);
        }
        auto slot = runtime.ReserveMixedTable(payload);
        if (!slot) return std::unexpected(Convert(slot.error()));
        if (!*slot) return Reject("EXL3 mixed-K2 persistent table pool exhausted");
        bound->mixed_coop = true;
        auto& mo = bound->coop_mixed;
        mo = {};
        for (std::size_t j = 0; j < 3; ++j) {
          mo.trellis_ptrs[j] = **slot + (((j * 3U) + 0U) * e_sz * sizeof(std::uint64_t));
          mo.suh_ptrs[j] = **slot + (((j * 3U) + 1U) * e_sz * sizeof(std::uint64_t));
          mo.svh_ptrs[j] = **slot + (((j * 3U) + 2U) * e_sz * sizeof(std::uint64_t));
          mo.expert_k2[j] = **slot + ptr_bytes + (j * e_sz);
          mo.expert_k2_host[j] = bound->mixed_k2_storage[j];
          auto& maximum = j == 2 ? mo.max_k2_d : mo.max_k2_gu;
          for (auto rate : mo.expert_k2_host[j])
            maximum = std::max(maximum, static_cast<int>(rate));
        }
        mo.experts = experts;
        mo.width = k;
        mo.hidden = n;
        mo.logical_width = lw;
        mo.logical_hidden = lf;
        mo.used = used;
        mo.tokens = tokens;
        mo.act = activation;
        mo.act_limit = act_limit;
        mo.x = o.x;
        mo.x_is_f32 = o.x_is_f32;
        mo.ids = o.ids;
        mo.weights = o.weights;
        mo.y = o.y;
        mo.had_g = o.had_g;
        mo.had_u = o.had_u;
        mo.gu_g = o.gu_g;
        mo.gu_u = o.gu_u;
        mo.act_out = o.act_out;
        mo.d_out = o.d_out;
        mo.ctr = o.ctr;
        mo.ctr_bytes = o.ctr_bytes;
        mo.slots_max = o.slots_max;
        if (auto checked = CheckMoeCoopMixed(mo); !checked)
          return std::unexpected(Convert(checked.error()));
        if (auto prepared = LaunchContext::PrepareMoeCoopMixed(k); !prepared)
          return std::unexpected(Convert(prepared.error()));
        return bound;
      }
      if (auto prepared = LaunchContext::PrepareMoeCoop(o); !prepared)
        return std::unexpected(Convert(prepared.error()));
      return bound;
    }
    if (kind == Kind::kRouted || kind == Kind::kGrouped) {
      const auto xf = x ? x.facts() : TensorFacts{};
      const auto idsf = ids ? ids.facts() : TensorFacts{};
      const auto yf = y ? y.facts() : TensorFacts{};
      const auto expected_y_type = [&]() {
        if (kind == Kind::kGrouped) {
          if (grouped_output == grouped::OutputType::kF32) return StorageType::kF32;
          if (grouped_output == grouped::OutputType::kBF16) return StorageType::kBF16;
          return StorageType::kF16;
        }
        return output == Output::kF32 ? StorageType::kF32 : StorageType::kF16;
      }();
      if (!x || !ids || !y || xf.type != (convert_input ? StorageType::kF32 : StorageType::kF16) ||
          xf.ne[0] != k || xf.ne[1] != x_lanes || xf.ne[2] != tokens || xf.ne[3] != 1 ||
          !xf.contiguous || idsf.type != StorageType::kI32 || idsf.ne[0] != used ||
          idsf.ne[1] != tokens || idsf.ne[2] != 1 || idsf.ne[3] != 1 ||
          idsf.nb[0] != sizeof(std::int32_t) || (tokens > 1 && idsf.nb[1] != ids_stride) ||
          yf.type != expected_y_type || yf.ne[0] != n || yf.ne[1] != used || yf.ne[2] != tokens ||
          yf.ne[3] != 1 || !yf.contiguous)
        return Reject("EXL3 routed operand descriptors changed before Bind");
      if (!disjoint(x) || !disjoint(ids) || !disjoint(y) || !std::ranges::all_of(parts, disjoint))
        return Reject("EXL3 routed scratch overlaps an actual operand");
      if (kind == Kind::kGrouped) {
        const auto apart = [](const TensorRef& a, const TensorRef& b) {
          const auto af = a.facts();
          const auto bf = b.facts();
          const auto ab = AddressOf(af);
          const auto bb = AddressOf(bf);
          return ab + af.bytes <= bb || bb + bf.bytes <= ab;
        };
        if (!apart(y, x) || !apart(y, ids))
          return Reject("EXL3 grouped routed output overlaps one of its inputs");
        const void* reconstruct =
            llmp_exl3::ReconstructHadBatchKernel(UpstreamCodebook(codebook), bits, half_bit);
        // The GEMM's shared-memory opt-in and occupancy, once a device runtime, before
        // any capture.
        if (!runtime.grouped_prepared) {
          if (!grouped::Prepare(&runtime.grouped_blocks))
            return Reject("the grouped EXL3 GEMM has no co-resident blocks");
          runtime.grouped_prepared = true;
        }
        const grouped::GemmBlocks blocks = runtime.grouped_blocks;
        auto& o = bound->grouped_moe;
        o = {.trellis = Address(parts[0]),
             .suh = Address(parts[1]),
             .svh = Address(parts[2]),
             .trellis_pitch = part_pitches[0],
             .suh_pitch = part_pitches[1],
             .svh_pitch = part_pitches[2],
             .k = k,
             .n = n,
             .experts = experts,
             .ids = Address(ids),
             .ids_stride = ids_stride / sizeof(std::int32_t),
             .used = used,
             .tokens = tokens,
             .x = Address(x),
             .x_lanes = x_lanes,
             .x_f32 = convert_input,
             .y = Address(y),
             .y_type = grouped_output,
             .batch = grouped::BatchExperts(experts, k, n, l2_cache_bytes),
             .l2_bytes = l2_cache_bytes,
             .scratch = scratch.base,
             .scratch_bytes = scratch.bytes,
             .reconstruct = reconstruct};
        bound->grouped_blocks = blocks;
        if (blocks.m128 < 1 || blocks.m64 < 1 || blocks.bf16_128 < 1 || blocks.bf16_64 < 1)
          return Reject("the grouped EXL3 GEMM has no co-resident blocks");
        if (auto failed = grouped::Check(o); !failed.empty()) return Reject(failed);
        return bound;
      }
      const auto pairs = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(tokens);
      const auto table_stride = Align(pairs * sizeof(std::uint64_t));
      const auto pair_input = Align(pairs * static_cast<unsigned>(k) * 2U);
      const bool needs_x_prep = convert_input || (tokens > 1 && x_lanes == 1);
      Weights weights{.trellis = Address(parts[0]),
                      .suh = Address(parts[1]),
                      .svh = Address(parts[2]),
                      .k = k,
                      .n = n,
                      .bits = bits,
                      .codebook = codebook,
                      .half_bit = half_bit};
      bound->routed = {.weights = weights,
                       .trellis_pitch = part_pitches[0],
                       .suh_pitch = part_pitches[1],
                       .svh_pitch = part_pitches[2],
                       .experts = experts,
                       .ids = Address(ids),
                       .ids_stride = ids_stride,
                       .used = used,
                       .tokens = tokens,
                       .x = Address(x),
                       .x_lanes = x_lanes,
                       .x_is_f32 = convert_input,
                       .x_prepared = needs_x_prep ? scratch.base + (3 * table_stride) : 0,
                       .trellis_table = scratch.base,
                       .suh_table = scratch.base + table_stride,
                       .svh_table = scratch.base + (2 * table_stride),
                       .a_had = scratch.base + (3 * table_stride) + (needs_x_prep ? pair_input : 0),
                       .y = Address(y),
                       .output = output};
      bound->multi_plan = multi_plan;
      auto resident =
          runtime.launch->MultiGemmCoresident(codebook, bits, multi_plan.shape, output, half_bit);
      if (!resident) return std::unexpected(Convert(resident.error()));
      auto checked = CheckRoutedGemm(bound->routed, multi_plan, *resident, runtime.launch->locks());
      if (!checked) return std::unexpected(Convert(checked.error()));
      return bound;
    }
    if (kind == Kind::kDenseMxfp8) {
      const auto xf = x ? x.facts() : TensorFacts{};
      const auto yf = y ? y.facts() : TensorFacts{};
      const std::uint64_t expected_mxfp8 = DenseMxfp8InputScratchBytes(rows, k);
      const bool x_ok = x_prequantized
                            ? (expected_mxfp8 > 0 && xf.type == StorageType::kI8 && xf.contiguous &&
                               xf.bytes == expected_mxfp8 &&
                               xf.ne[0] == static_cast<std::int64_t>(expected_mxfp8) &&
                               xf.ne[1] == 1 && xf.ne[2] == 1 && xf.ne[3] == 1)
                            : (xf.type == (convert_input ? StorageType::kF32 : StorageType::kF16) &&
                               xf.ne[0] == k && xf.ne[1] == rows && xf.ne[2] == 1 &&
                               xf.ne[3] == 1 && xf.contiguous);
      if (!x || !y || !x_ok ||
          yf.type != (output == Output::kF32 ? StorageType::kF32 : StorageType::kF16) ||
          yf.ne[0] != n || yf.ne[1] != rows || yf.ne[2] != 1 || yf.ne[3] != 1 || !yf.contiguous) {
        return Reject("EXL3 dense MXFP8 operand descriptors changed before Bind");
      }
      if (!disjoint(x) || !disjoint(y) || !std::ranges::all_of(parts, disjoint)) {
        return Reject("EXL3 dense MXFP8 scratch overlaps an actual operand");
      }
      Weights weights{.trellis = Address(parts[0]),
                      .suh = Address(parts[1]),
                      .svh = Address(parts[2]),
                      .k = k,
                      .n = n,
                      .bits = bits,
                      .codebook = codebook,
                      .half_bit = half_bit};
      const int slice_n = std::min(n, kReconstructSliceColumns);
      const std::uint64_t x_bytes = x_prequantized ? 0U : Align(expected_mxfp8);
      const std::uint64_t w_bytes = Align(DenseMxfp8WeightScratchBytes(slice_n, k));
      const std::uint64_t needed_ws = DenseMxfp8WorkspaceBytes(
          rows, n, k, output, runtime.launch->sm_count(), runtime.launch->device());
      if (needed_ws > mxfp8_ws_bytes) {
        return Reject("EXL3 dense MXFP8 CUTLASS workspace exceeds declared scratch");
      }
      bound->dense_mxfp8 = {.weights = weights,
                            .x = x_prequantized ? 0U : Address(x),
                            .x_mxfp8 = x_prequantized ? Address(x) : scratch.base,
                            .w_mxfp8 = scratch.base + x_bytes,
                            .y = Address(y),
                            .workspace = mxfp8_ws_bytes > 0 ? scratch.base + x_bytes + w_bytes : 0,
                            .workspace_bytes = mxfp8_ws_bytes,
                            .output = output,
                            .m = rows,
                            .x_is_f32 = convert_input,
                            .x_already_quantized = x_prequantized};
      if (auto checked = CheckDenseMxfp8(bound->dense_mxfp8); !checked) {
        return std::unexpected(Convert(checked.error()));
      }
      return bound;
    }
    if (kind == Kind::kDenseMxfp8Glu) {
      const auto gf = x ? x.facts() : TensorFacts{};
      const auto uf = up ? up.facts() : TensorFacts{};
      const auto yf = y ? y.facts() : TensorFacts{};
      const StorageType expected_in = convert_input ? StorageType::kF32 : StorageType::kF16;
      if (!x || !up || !y || gf.type != expected_in || uf.type != expected_in || gf.ne[0] != k ||
          gf.ne[1] != rows || gf.ne[2] != 1 || gf.ne[3] != 1 || !gf.contiguous || uf.ne[0] != k ||
          uf.ne[1] != rows || uf.ne[2] != 1 || uf.ne[3] != 1 || !uf.contiguous ||
          yf.type != (output == Output::kF32 ? StorageType::kF32 : StorageType::kF16) ||
          yf.ne[0] != n || yf.ne[1] != rows || yf.ne[2] != 1 || yf.ne[3] != 1 || !yf.contiguous) {
        return Reject("EXL3 dense MXFP8 GLU operand descriptors changed before Bind");
      }
      if (!disjoint(x) || !disjoint(up) || !disjoint(y) || !std::ranges::all_of(parts, disjoint)) {
        return Reject("EXL3 dense MXFP8 GLU scratch overlaps an actual operand");
      }
      const auto apart = [](const TensorRef& a, const TensorRef& b) {
        const auto af = a.facts();
        const auto bf = b.facts();
        const std::uint64_t ab = Address(a);
        const std::uint64_t bb = Address(b);
        return ab + af.bytes <= bb || bb + bf.bytes <= ab;
      };
      if (!apart(y, x) || !apart(y, up)) {
        return Reject("EXL3 dense MXFP8 GLU output overlaps gate or up input");
      }
      const std::uint64_t gate_addr = Address(x);
      const std::uint64_t up_addr = Address(up);
      if (gate_addr == 0 || up_addr == 0 || gate_addr % 16 != 0 || up_addr % 16 != 0) {
        return Reject("EXL3 dense MXFP8 GLU gate/up pointer is null or unaligned");
      }
      Weights weights{.trellis = Address(parts[0]),
                      .suh = Address(parts[1]),
                      .svh = Address(parts[2]),
                      .k = k,
                      .n = n,
                      .bits = bits,
                      .codebook = codebook,
                      .half_bit = half_bit};
      const int slice_n = std::min(n, kReconstructSliceColumns);
      const std::uint64_t x_bytes = Align(DenseMxfp8InputScratchBytes(rows, k));
      const std::uint64_t w_bytes = Align(DenseMxfp8WeightScratchBytes(slice_n, k));
      const std::uint64_t needed_ws = DenseMxfp8WorkspaceBytes(
          rows, n, k, output, runtime.launch->sm_count(), runtime.launch->device());
      if (needed_ws > mxfp8_ws_bytes) {
        return Reject("EXL3 dense MXFP8 GLU CUTLASS workspace exceeds declared scratch");
      }
      bound->dense_mxfp8 = {.weights = weights,
                            .x = 0,
                            .x_mxfp8 = scratch.base,
                            .w_mxfp8 = scratch.base + x_bytes,
                            .y = Address(y),
                            .workspace = mxfp8_ws_bytes > 0 ? scratch.base + x_bytes + w_bytes : 0,
                            .workspace_bytes = mxfp8_ws_bytes,
                            .output = output,
                            .m = rows,
                            .x_is_f32 = convert_input,
                            .x_already_quantized = true};
      bound->dense_mxfp8_glu = {
          .gate = gate_addr,
          .up = up_addr,
          .kind = mxfp8_glu_kind,
          .limit = act_limit,
          .alpha = mxfp8_glu_kind == Mxfp8GluKind::kSwiGluOai ? ir::kSwiGluOaiAlpha : 0.0F,
      };
      if (auto checked = CheckDenseMxfp8(bound->dense_mxfp8); !checked) {
        return std::unexpected(Convert(checked.error()));
      }
      return bound;
    }
    if (kind == Kind::kDenseMxfp8Sibling) {
      if (mxfp8_siblings.size() < 2U || mxfp8_siblings.size() > 4U) {
        return Reject("EXL3 dense MXFP8 sibling count out of bounds");
      }
      const auto xf = x ? x.facts() : TensorFacts{};
      const std::uint64_t expected_mxfp8 = DenseMxfp8InputScratchBytes(rows, k);
      const bool x_ok = x_prequantized
                            ? (expected_mxfp8 > 0 && xf.type == StorageType::kI8 && xf.contiguous &&
                               xf.bytes == expected_mxfp8 &&
                               xf.ne[0] == static_cast<std::int64_t>(expected_mxfp8) &&
                               xf.ne[1] == 1 && xf.ne[2] == 1 && xf.ne[3] == 1)
                            : (xf.type == (convert_input ? StorageType::kF32 : StorageType::kF16) &&
                               xf.ne[0] == k && xf.ne[1] == rows && xf.ne[2] == 1 &&
                               xf.ne[3] == 1 && xf.contiguous);
      if (!x || !x_ok) {
        return Reject("EXL3 dense MXFP8 sibling input descriptor changed before Bind");
      }
      if (!disjoint(x)) {
        return Reject("EXL3 dense MXFP8 sibling scratch overlaps input");
      }
      int max_slice_n = 0;
      std::uint64_t max_ws = 0;
      for (const auto& s : mxfp8_siblings) {
        max_slice_n = std::max(max_slice_n, std::min(s.n, kReconstructSliceColumns));
        max_ws = std::max(max_ws, s.ws_bytes);
      }
      const std::uint64_t x_bytes = x_prequantized ? 0U : Align(expected_mxfp8);
      const std::uint64_t w_bytes = Align(DenseMxfp8WeightScratchBytes(max_slice_n, k));
      bound->dense_mxfp8_siblings.reserve(mxfp8_siblings.size());
      for (std::size_t i = 0; i < mxfp8_siblings.size(); ++i) {
        const auto& s = mxfp8_siblings[i];
        const auto yf = s.y ? s.y.facts() : TensorFacts{};
        if (!s.y || yf.type != (s.output == Output::kF32 ? StorageType::kF32 : StorageType::kF16) ||
            yf.ne[0] != s.n || yf.ne[1] != rows || yf.ne[2] != 1 || yf.ne[3] != 1 ||
            !yf.contiguous) {
          return Reject("EXL3 dense MXFP8 sibling output descriptor changed before Bind");
        }
        if (!disjoint(s.y) || !std::ranges::all_of(s.parts, disjoint)) {
          return Reject("EXL3 dense MXFP8 sibling scratch overlaps an operand or weight");
        }
        const std::uint64_t needed_ws = DenseMxfp8WorkspaceBytes(
            rows, s.n, k, s.output, runtime.launch->sm_count(), runtime.launch->device());
        if (needed_ws > max_ws) {
          return Reject("EXL3 dense MXFP8 sibling CUTLASS workspace exceeds declared scratch");
        }
        Weights weights{.trellis = Address(s.parts[0]),
                        .suh = Address(s.parts[1]),
                        .svh = Address(s.parts[2]),
                        .k = k,
                        .n = s.n,
                        .bits = s.bits,
                        .codebook = s.codebook,
                        .half_bit = s.half_bit};
        DenseMxfp8Operands op{
            .weights = weights,
            .x = x_prequantized ? 0U : Address(x),
            .x_mxfp8 = x_prequantized ? Address(x) : scratch.base,
            .w_mxfp8 = scratch.base + x_bytes,
            .y = Address(s.y),
            .workspace = max_ws > 0 ? scratch.base + x_bytes + w_bytes : 0,
            .workspace_bytes = max_ws,
            .output = s.output,
            .m = rows,
            .x_is_f32 = convert_input,
            .x_already_quantized = x_prequantized || (i > 0U),
        };
        if (auto checked = CheckDenseMxfp8(op); !checked) {
          return std::unexpected(Convert(checked.error()));
        }
        bound->dense_mxfp8_siblings.push_back(op);
      }
      const auto apart = [](const TensorRef& a, const TensorRef& b) {
        const auto af = a.facts();
        const auto bf = b.facts();
        const std::uint64_t ab = Address(a);
        const std::uint64_t bb = Address(b);
        return ab + af.bytes <= bb || bb + bf.bytes <= ab;
      };
      for (std::size_t i = 0; i < mxfp8_siblings.size(); ++i) {
        const auto& si = mxfp8_siblings[i];
        if (!apart(si.y, x)) {
          return Reject("EXL3 dense MXFP8 sibling output overlaps input");
        }
        for (std::size_t j = 0; j < mxfp8_siblings.size(); ++j) {
          if (j < i && !apart(si.y, mxfp8_siblings[j].y)) {
            return Reject("EXL3 dense MXFP8 sibling outputs overlap each other");
          }
          if (j != i && !std::ranges::all_of(mxfp8_siblings[j].parts, [&](const TensorRef& part) {
                return apart(si.y, part);
              })) {
            return Reject("EXL3 dense MXFP8 sibling output overlaps another sibling's weights");
          }
        }
      }
      return bound;
    }
    std::uint64_t product_input = Address(x);
    const auto rep_k2 =
        static_cast<std::uint8_t>((2U * static_cast<unsigned>(bits)) + (half_bit ? 1U : 0U));
    const bool mixed_batch_rates =
        std::ranges::any_of(batch_slice_k2, [&](std::uint8_t r) { return r != rep_k2; });
    bool linear_x_is_f32 = false;
    if (convert_input) {
      const auto xf = x ? x.facts() : TensorFacts{};
      if (!x || xf.type != StorageType::kF32 || xf.ne[0] != k || xf.ne[1] != rows ||
          xf.ne[2] != batch_count || xf.ne[3] != 1 || !xf.contiguous)
        return Reject("EXL3 original F32 input descriptor changed before Bind");
      if (!disjoint(x) || !disjoint(y) || !std::ranges::all_of(parts, disjoint))
        return Reject("EXL3 F32 conversion scratch overlaps an actual operand");
      if ((batch_count == 1 ||
           (BatchedGemvRows(rows) && !mixed_batch_rates && batch_x_stride % 16U == 0U)) &&
          kind == Kind::kGemm && (Address(x) % 16U) == 0U &&
          runtime.launch->PdlGemv128Eligible(rows, bits, half_bit, plan.shape)) {
        linear_x_is_f32 = true;
      } else {
        const auto elements = static_cast<std::uint64_t>(batch_count) *
                              static_cast<std::uint64_t>(rows) * static_cast<unsigned>(k);
        const auto converted_bytes = Align(elements * 2U);
        bound->convert_x = Address(x);
        bound->convert_y = scratch.base;
        bound->convert_elements = elements;
        product_input = scratch.base;
        scratch.base += converted_bytes;
        scratch.bytes -= converted_bytes;
      }
    }
    if (kind == Kind::kSibling) {
      if (sibling_count < 2 || sibling_count > kMaxSiblings)
        return Reject("sibling EXL3 count out of bounds");
      if (!disjoint(x)) return Reject("sibling EXL3 scratch overlaps input");
      bound->sibling = {};
      bound->sibling.count = sibling_count;
      bound->sibling.x = Address(x);
      bound->sibling.tables = scratch.base;
      bound->sibling.a_had = scratch.base + Align(kSiblingTablesBytes);
      bound->sibling.output = output;
      bound->sibling.m = rows;
      for (int i = 0; i < sibling_count; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        if (!disjoint(sibling_y[idx]) || !std::ranges::all_of(sibling_parts[idx], disjoint))
          return Reject("sibling EXL3 scratch overlaps an operand or weight");
        bound->sibling.weights[idx] = Weights{.trellis = Address(sibling_parts[idx][0]),
                                              .suh = Address(sibling_parts[idx][1]),
                                              .svh = Address(sibling_parts[idx][2]),
                                              .k = k,
                                              .n = sibling_n[idx],
                                              .bits = bits,
                                              .codebook = codebook,
                                              .half_bit = half_bit};
        bound->sibling.y[idx] = Address(sibling_y[idx]);
      }
      bound->sibling_plan = sibling_plan;
      auto resident =
          runtime.launch->MultiGemmCoresident(codebook, bits, sibling_plan.shape, output, half_bit);
      if (!resident) return std::unexpected(Convert(resident.error()));
      auto checked =
          CheckSiblingGemm(bound->sibling, sibling_plan, *resident, runtime.launch->locks());
      if (!checked) return std::unexpected(Convert(checked.error()));
      auto slot = runtime.ReserveSiblingTable(bound->sibling, sibling_plan, *resident);
      if (!slot) return std::unexpected(Convert(slot.error()));
      if (*slot) {
        bound->sibling.tables = **slot;
        bound->persistent_table_ = **slot;
      }
      return bound;
    }
    if (kind == Kind::kBias) {
      bound->bias = {
          .x = Address(x), .bias = Address(bias), .y = Address(y), .rows = rows, .columns = n};
      auto checked = CheckBias(bound->bias);
      if (!checked) return std::unexpected(Convert(checked.error()));
      return bound;
    }
    Weights weights{.trellis = Address(parts[0]),
                    .suh = Address(parts[1]),
                    .svh = Address(parts[2]),
                    .k = k,
                    .n = n,
                    .bits = bits,
                    .codebook = codebook,
                    .half_bit = half_bit};
    if (auto checked = CheckWeights(weights); !checked)
      return std::unexpected(Convert(checked.error()));
    if (kind == Kind::kMulti) {
      Weights second{.trellis = Address(second_parts[0]),
                     .suh = Address(second_parts[1]),
                     .svh = Address(second_parts[2]),
                     .k = k,
                     .n = n,
                     .bits = bits,
                     .codebook = codebook,
                     .half_bit = half_bit};
      const auto one_output = static_cast<std::uint64_t>(rows) * static_cast<unsigned>(n) *
                              static_cast<std::uint64_t>(OutputBytes(output));
      if (Address(y) + one_output < Address(y) || Address(second_y) != Address(y) + one_output)
        return Reject("paired EXL3 results are not adjacent in their declared placement");
      const auto written = MultiGemmTables(weights, second);
      bound->multi = {.first = weights,
                      .second = second,
                      .trellis_table = scratch.base,
                      .suh_table = scratch.base + 16,
                      .svh_table = scratch.base + 32,
                      .written = written,
                      .x = Address(x),
                      .a_had = scratch.base + 256,
                      .y = Address(y),
                      .output = output,
                      .m = rows};
      bound->multi_plan = multi_plan;
      auto resident =
          runtime.launch->MultiGemmCoresident(codebook, bits, multi_plan.shape, output, half_bit);
      if (!resident) return std::unexpected(Convert(resident.error()));
      auto checked = CheckMultiGemm(bound->multi, multi_plan, *resident, runtime.launch->locks());
      if (!checked) return std::unexpected(Convert(checked.error()));
      auto slot = runtime.ReserveMultiTable(bound->multi, multi_plan, *resident);
      if (!slot) return std::unexpected(Convert(slot.error()));
      if (*slot) {
        bound->multi.trellis_table = **slot;
        bound->multi.suh_table = **slot + 16;
        bound->multi.svh_table = **slot + 32;
        bound->persistent_table_ = **slot;
      }
    } else if (kind == Kind::kGemm || kind == Kind::kGemv || batch_count > 1) {
      bound->linear = {.weights = weights,
                       .x = product_input,
                       .a_had = scratch.base,
                       .y = Address(y),
                       .output = output,
                       .m = rows,
                       .x_is_f32 = linear_x_is_f32};
      bound->batch_count = batch_count;
      bound->batch_x_stride =
          (convert_input && !linear_x_is_f32)
              ? (static_cast<std::uint64_t>(rows) * static_cast<unsigned>(k) * 2U)
              : batch_x_stride;
      bound->batch_y_stride = batch_y_stride;
      if (batch_count > 1) {
        const bool any_slice_addrs = !batch_slice_addrs[0].empty() ||
                                     !batch_slice_addrs[1].empty() || !batch_slice_addrs[2].empty();
        if (any_slice_addrs &&
            (batch_slice_addrs[0].size() != static_cast<std::size_t>(batch_count) ||
             batch_slice_addrs[1].size() != static_cast<std::size_t>(batch_count) ||
             batch_slice_addrs[2].size() != static_cast<std::size_t>(batch_count))) {
          return Reject("3D batched EXL3 slice_addresses incomplete across parts");
        }
        bound->batch_weights.reserve(static_cast<std::size_t>(batch_count));
        if (mixed_batch_rates && kind != Kind::kFused && kind != Kind::kReconstruct) {
          if (kind == Kind::kGemv) {
            bound->batch_gemv_plans.reserve(static_cast<std::size_t>(batch_count));
          } else {
            bound->batch_gemm_plans.reserve(static_cast<std::size_t>(batch_count));
          }
        }
        for (int b = 0; b < batch_count; ++b) {
          Weights sw = weights;
          if (any_slice_addrs) {
            const auto bi = static_cast<std::size_t>(b);
            sw.trellis = batch_slice_addrs[0][bi];
            sw.suh = batch_slice_addrs[1][bi];
            sw.svh = batch_slice_addrs[2][bi];
            if (!batch_slice_k2.empty()) {
              const std::uint8_t k2 = batch_slice_k2[bi];
              sw.bits = k2 / 2U;
              sw.half_bit = (k2 & 1U) != 0U;
            }
          } else {
            const auto bu = static_cast<std::uint64_t>(b);
            sw.trellis += bu * part_pitches[0];
            sw.suh += bu * part_pitches[1];
            sw.svh += bu * part_pitches[2];
          }
          if (!RateCompiled(sw.codebook, sw.bits, sw.half_bit) ||
              (kind == Kind::kGemv && !GemvRateCompiled(sw.codebook, sw.bits, sw.half_bit))) {
            return Reject("3D batched EXL3 slice uses an uncompiled trellis rate");
          }
          if (auto checked = CheckWeights(sw); !checked)
            return std::unexpected(Convert(checked.error()));
          if (mixed_batch_rates && kind != Kind::kFused && kind != Kind::kReconstruct) {
            LinearOperands slice_lin = bound->linear;
            slice_lin.weights = sw;
            slice_lin.x += static_cast<std::uint64_t>(b) * bound->batch_x_stride;
            slice_lin.y += static_cast<std::uint64_t>(b) * bound->batch_y_stride;
            if (kind == Kind::kGemv) {
              std::optional<GemvPlan> sp;
              if (gemv_device_arch != 0) {
                auto narrow = runtime.launch->GemvCoresident(sw.codebook, sw.bits, output, rows, 0,
                                                             sw.half_bit);
                auto wide = runtime.launch->GemvCoresident(sw.codebook, sw.bits, output, rows, 1,
                                                           sw.half_bit);
                if (!narrow || !wide) return Reject("3D batched EXL3 GEMV occupancy query failed");
                sp = DeviceGemvPlan(gemv_device_arch, sw.codebook, rows, k, n, sw.bits, *narrow,
                                    *wide, sw.half_bit,
                                    gemv_tuned ? std::optional<bool>(true) : std::nullopt);
              } else {
                auto actual = runtime.launch->UpstreamGemv(sw, output, rows);
                if (actual && *actual) sp = **actual;
              }
              if (!sp) return Reject("3D batched EXL3 GEMV slice has no valid plan");
              auto resident = runtime.launch->GemvCoresident(sw.codebook, sw.bits, output, rows,
                                                             sp->config, sw.half_bit);
              if (!resident) return std::unexpected(Convert(resident.error()));
              if (auto ok = CheckGemv(slice_lin, *sp, *resident, runtime.launch->locks()); !ok)
                return std::unexpected(Convert(ok.error()));
              bound->batch_gemv_plans.push_back(*sp);
            } else {
              std::expected<GemmPlan, std::string> sp =
                  std::unexpected("no measured GEMM plan for mixed 3D slice");
              if (packed_defaults != nullptr) {
                sp = DefaultGemmPlan(sw.codebook, *packed_defaults, rows, k, n, sw.bits, output,
                                     false, sw.half_bit, row_tiles);
              }
              if (!sp) return Reject(sp.error());
              auto resident = runtime.launch->GemmCoresident(sw.codebook, sw.bits, sp->shape,
                                                             output, sw.half_bit);
              if (!resident) return std::unexpected(Convert(resident.error()));
              if (auto ok = CheckGemm(slice_lin, *sp, *resident, runtime.launch->locks()); !ok)
                return std::unexpected(Convert(ok.error()));
              bound->batch_gemm_plans.push_back(*sp);
            }
          }
          bound->batch_weights.push_back(sw);
        }
      }
      if (kind == Kind::kFused) {
        if (!disjoint(x) || !disjoint(y) || !std::ranges::all_of(parts, disjoint))
          return Reject("batched reconstruction scratch overlaps operands");
        const auto count = static_cast<unsigned>(batch_count);
        auto& batch = *(bound->batch_recon = std::make_unique<BatchReconstruction>());
        batch.table = scratch.base;
        batch.words.resize(3U * count);
        const auto slab = batch.table + Align(24ULL * count);
        const auto bytes = 2ULL * static_cast<unsigned>(k) * static_cast<unsigned>(n);
        for (unsigned i = 0; i < count; ++i) {
          const auto& sw = bound->batch_weights[i];
          batch.words[i] = sw.trellis;
          batch.words[count + i] = sw.suh;
          batch.words[2U * count + i] = sw.svh;
          if (auto ok = CheckReconstruct(
                  {.weights = sw, .w = slab + i * bytes, .columns = n, .fused = true});
              !ok)
            return std::unexpected(Convert(ok.error()));
        }
        batch.product = {.w = slab,
                         .x = product_input,
                         .y = Address(y),
                         .m = rows,
                         .k = k,
                         .n = n,
                         .ldc = n,
                         .output = output,
                         .workspace = WorkspaceBytes() == 0 ? 0 : slab + bytes * count,
                         .workspace_bytes = WorkspaceBytes(),
                         .batch = batch_count};
        bound->algorithms = algorithms;
        if (auto ok =
                runtime.gemm->Check(batch.product, algorithms.front(), runtime.launch->sm_count());
            !ok)
          return std::unexpected(Convert(ok.error()));
        return bound;
      }
      bound->plan = plan;
      if (kind == Kind::kGemv) {
        bound->gemv = gemv;
        if (gemv_device_arch != 0) {
          auto narrow = runtime.launch->GemvCoresident(codebook, bits, output, rows, 0, half_bit);
          if (!narrow) return std::unexpected(Convert(narrow.error()));
          auto wide = runtime.launch->GemvCoresident(codebook, bits, output, rows, 1, half_bit);
          if (!wide) return std::unexpected(Convert(wide.error()));
          const auto actual =
              DeviceGemvPlan(gemv_device_arch, codebook, rows, k, n, bits, *narrow, *wide, half_bit,
                             gemv_tuned ? std::optional<bool>(true) : std::nullopt);
          if (!actual || actual->config != gemv.config || actual->blocks != gemv.blocks)
            return Reject("EXL3 GEMV selection differs from the queried occupancy facts");
        } else {
          auto actual = runtime.launch->UpstreamGemv(weights, output, rows);
          if (!actual) return std::unexpected(Convert(actual.error()));
          if (!*actual || (*actual)->config != gemv.config || (*actual)->blocks != gemv.blocks)
            return Reject("EXL3 GEMV selection differs from the queried occupancy facts");
        }
        auto resident =
            runtime.launch->GemvCoresident(codebook, bits, output, rows, gemv.config, half_bit);
        if (!resident) return std::unexpected(Convert(resident.error()));
        if (auto checked = CheckGemv(bound->linear, gemv, *resident, runtime.launch->locks());
            !checked)
          return std::unexpected(Convert(checked.error()));
      } else {
        auto resident =
            runtime.launch->GemmCoresident(codebook, bits, plan.shape, output, half_bit);
        if (!resident) return std::unexpected(Convert(resident.error()));
        if (auto checked = CheckGemm(bound->linear, plan, *resident, runtime.launch->locks());
            !checked)
          return std::unexpected(Convert(checked.error()));
      }
    } else {
      const bool fused = kind == Kind::kFused;
      const auto input_bytes =
          fused ? 0 : Align(static_cast<std::uint64_t>(rows) * static_cast<unsigned>(k) * 2U);
      bound->recon = {
          .weights = weights,
          .x = product_input,
          .xh = fused ? 0 : scratch.base,
          .w = scratch.base + input_bytes,
          .y = Address(y),
          .output = output,
          .m = rows,
          .bias = 0,
          .workspace = WorkspaceBytes() == 0
                           ? 0
                           : scratch.base + input_bytes + Align(ReconstructScratchBytes(weights))};
      bound->algorithms = algorithms;
      auto checked = CheckReconstructedScratch(bound->recon, fused);
      if (!checked) return std::unexpected(Convert(checked.error()));
      // Validate each exact pinned cuBLASLt problem before any work can run.
      int column = 0;
      for (const auto& algorithm : algorithms) {
        const ReconGemmOperands product{
            .w = bound->recon.w,
            .x = fused ? bound->recon.x : bound->recon.xh,
            .y = bound->recon.y + (static_cast<std::uint64_t>(column) *
                                   static_cast<std::uint64_t>(OutputBytes(output))),
            .m = rows,
            .k = k,
            .n = algorithm.n,
            .ldc = n,
            .output = output,
            .workspace = bound->recon.workspace,
            .workspace_bytes = WorkspaceBytes()};
        auto accepted = runtime.gemm->Check(product, algorithm, runtime.launch->sm_count());
        if (!accepted) return std::unexpected(Convert(accepted.error()));
        column += algorithm.n;
      }
      if (column != n) return Reject("EXL3 reconstruction does not cover its complete output");
    }
    return bound;
  }
  Kind kind;
  bool convert_input = false;
  // A .row_tiles declaration: the plan may take the 32/48/64-row tiles.
  bool row_tiles = false;
  const PackedCapacity* packed_defaults = nullptr;
  const execution::Implementation* native;
  base::Sha256Digest identity;
  std::vector<TensorRef> second_parts;
  TensorRef second_y;
  MultiGemmPlan multi_plan{};
  int sibling_count = 0;
  std::array<std::vector<TensorRef>, kMaxSiblings> sibling_parts{};
  std::array<TensorRef, kMaxSiblings> sibling_y{};
  std::array<int, kMaxSiblings> sibling_n{};
  SiblingPlan sibling_plan{};
  GemvPlan gemv{};
  std::uint32_t gemv_device_arch = 0;
  bool gemv_tuned = false;
  int rows = 0, k = 0, n = 0, logical_k = 0, logical_n = 0, bits = 0;
  int experts = 0, used = 0, tokens = 0, x_lanes = 0;
  std::uint64_t ids_stride = 0;
  // The fused MoE's (kCoop): k is W_pad, n is F_pad; bits/half_bit gate and up's.
  std::array<std::vector<TensorRef>, 3> coop_parts{};
  bool mixed_coop = false;
  std::array<std::array<std::vector<std::uint64_t>, 3>, 3> mixed_slice_addrs{};
  std::array<std::vector<std::uint8_t>, 3> mixed_k2{};
  int batch_count = 1;
  std::uint64_t batch_x_stride = 0, batch_y_stride = 0;
  std::array<std::vector<std::uint64_t>, 3> batch_slice_addrs{};
  std::vector<std::uint8_t> batch_slice_k2{};
  // The fused prefill MoE's (kMoeFused) expert groups, from the device's SMs,
  // and its heavy-expert bound (0: no heavy tier; HeavyExpertRows).
  int groups = 0;
  int heavy_rows = 0;
  bool fp8_prefill = false;
  std::uint64_t mxfp8_ws_bytes = 0;
  Mxfp8GluKind mxfp8_glu_kind = Mxfp8GluKind::kSwiGluClamp;
  bool x_prequantized = false;
  TensorRef up;
  struct DenseMxfp8SiblingSpec {
    std::vector<TensorRef> parts;
    TensorRef y;
    int n = 0;
    int bits = 0;
    format::Codebook codebook = format::Codebook::kNone;
    bool half_bit = false;
    Output output = Output::kF16;
    std::uint64_t ws_bytes = 0;
  };
  std::vector<DenseMxfp8SiblingSpec> mxfp8_siblings;
  std::uint64_t l2_cache_bytes = 0;
  std::array<std::array<std::uint64_t, 3>, 3> coop_pitches{};
  TensorRef routing;
  TensorRef scale;
  TensorRef g_bias, u_bias, d_bias;
  TensorRef y_init;
  bool bias_f32 = false;
  std::uint64_t routing_stride = 0;
  int bits_down = 0, activation = 0;
  float act_limit = 0.0F;
  bool half_down = false;
  std::array<std::uint64_t, 3> part_pitches{};
  format::Codebook codebook = format::Codebook::kNone;
  bool half_bit = false;
  Output output = Output::kF16;
  grouped::OutputType grouped_output = grouped::OutputType::kF32;
  std::vector<TensorRef> parts;
  TensorRef x;
  TensorRef ids;
  TensorRef y;
  TensorRef bias;
  GemmPlan plan{};
  std::vector<LtAlgorithm> algorithms;
};

bool Runtime::capturable(const kernels::SelectedCall& call) const {
  if (!launch || !launch->on_owner_thread() || launch->faulted() || call.owner() != owner())
    return false;
  switch (static_cast<const Call&>(call).kind) {
    case Kind::kGemm:
    case Kind::kGemv:
    case Kind::kMulti:
    case Kind::kSibling:
    case Kind::kBias:
    case Kind::kRouted:
    case Kind::kCoop:
      return true;
    case Kind::kMoeFused:
      return static_cast<const Call&>(call).heavy_rows == 0;
    default:
      return false;
  }
}

bool Dense(const SelectedOperand& operand, format::Encoding encoding) {
  return static_cast<bool>(operand.tensor) && operand.parts.empty() &&
         operand.desc.format.encoding == encoding &&
         operand.desc.format.layout == format::Layout::kDense && ir::IsContiguous(operand.desc) &&
         operand.desc.ne(2) == 1 && operand.desc.ne(3) == 1;
}
bool IsPrequantizedMxfp8(const TensorRef& tensor, int rows, int k) {
  if (!tensor) return false;
  const auto xf = tensor.facts();
  const std::uint64_t expected = DenseMxfp8InputScratchBytes(rows, k);
  return expected > 0 && xf.type == StorageType::kI8 && xf.contiguous && xf.bytes == expected &&
         xf.ne[0] == static_cast<std::int64_t>(expected) && xf.ne[1] == 1 && xf.ne[2] == 1 &&
         xf.ne[3] == 1;
}
constexpr std::array kF16 = {format::Encoding::kF16};
constexpr std::array kOutputs = {format::Encoding::kF16, format::Encoding::kF32};
constexpr std::array kGroupedOutputs = {format::Encoding::kF16, format::Encoding::kF32,
                                        format::Encoding::kBF16};
constexpr std::array kF32 = {format::Encoding::kF32};
constexpr std::array kI32 = {format::Encoding::kI32};
constexpr std::array kTrellis = {format::Encoding::kExl3Trellis};
constexpr std::array kTiles = {format::Layout::kExl3Tiles};
constexpr std::array kDense = {format::Layout::kDense};
constexpr std::array<execution::OperandRule, 3> kLinearRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF16, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 3> kF32LinearRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 4> kRoutedRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF16, .layouts = kDense},
    {.operand = 2, .encodings = kI32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 4> kF32RoutedRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF32, .layouts = kDense},
    {.operand = 2, .encodings = kI32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 4> kGroupedRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF16, .layouts = kDense},
    {.operand = 2, .encodings = kI32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kGroupedOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 4> kF32GroupedRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kF32, .layouts = kDense},
    {.operand = 2, .encodings = kI32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kGroupedOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 5> kPairRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kF16, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kF32, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 5> kSibling2Rules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kF16, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 7> kSibling3Rules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 3, .encodings = kF16, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 2, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 5> kMxfp8Sibling2Rules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 7> kMxfp8Sibling3Rules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 3, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 2, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 9> kMxfp8Sibling4Rules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 3, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 4, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 1, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 2, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand + 3, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 4> kMxfp8GluRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kOutputs, .layouts = kDense},
    {.operand = 2, .encodings = kOutputs, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kOutputs, .layouts = kDense},
}};
constexpr std::array<execution::OperandRule, 3> kBiasRules = {{
    {.operand = 0, .encodings = kF16, .layouts = kDense},
    {.operand = 1, .encodings = kF16, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kF16, .layouts = kDense},
}};
bool AcceptsRouted(const execution::CapabilityQuery& query) {
  if (!CompiledForDevice(query.arch) || query.op != ir::Primitive(ir::Op::kMatMulId)) {
    return false;
  }
  if (!query.params.empty()) {
    if (query.params.size() < sizeof(ir::ProductParams)) return false;
    ir::ProductParams params{};
    std::memcpy(&params, query.params.data(), sizeof(params));
    if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
        params.arithmetic != ir::ProductArithmetic::kImplementation ||
        params.reserved != decltype(params.reserved){} ||
        params.arithmetic_reserved != decltype(params.arithmetic_reserved){})
      return false;
  }
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(query.operands, id, &execution::OperandFormat::operand);
    return at == query.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride))
        return false;
    }
    return true;
  };
  const auto* w = operand(0);
  const auto* x = operand(1);
  const auto* ids = operand(2);
  const auto* y = operand(execution::kOutputOperand);
  if (!w || (w->memory && (w->memory->is_view || w->memory->view_offset != 0)) ||
      (w->params.half_bit && (w->params.codebook != format::Codebook::kMul1 ||
                              w->params.k_bits < 1 || w->params.k_bits > 3)) ||
      !RateCompiled(w->params.codebook, w->params.k_bits, w->params.half_bit)) {
    return false;
  }
  constexpr auto kIntMax = static_cast<std::uint64_t>(INT32_MAX);
  constexpr auto kSideMin = static_cast<std::uint64_t>(kHadamardBlock);
  constexpr auto kSideMax = static_cast<std::uint64_t>(kMaxDimension);
  if (w->ne[0] != 0) {
    if (!x || !ids) return false;
    const std::uint64_t k = w->ne[0];
    const std::uint64_t n = w->ne[1];
    const std::uint64_t experts = w->ne[2];
    const std::uint64_t used = ids->ne[0];
    const std::uint64_t tokens = ids->ne[1];
    std::uint64_t pairs = 0;
    if (__builtin_mul_overflow(used, tokens, &pairs) || k < kSideMin || n < kSideMin ||
        k > kSideMax || n > kSideMax || k % kSideMin != 0 || n % kSideMin != 0 || experts < 1 ||
        experts > static_cast<std::uint64_t>(kMaxRoutedExperts) || w->ne[3] != 1 || used < 1 ||
        tokens < 1 || pairs > static_cast<std::uint64_t>(kMaxRoutedPairs) || ids->ne[2] != 1 ||
        ids->ne[3] != 1 || x->ne[0] != k || (x->ne[1] != 1 && x->ne[1] != used) ||
        x->ne[2] != tokens || x->ne[3] != 1 ||
        !packed(*x, x->encoding == format::Encoding::kF32 ? 4 : 2)) {
      return false;
    }
    if (ids->memory && (ids->memory->nb[0] != sizeof(std::int32_t) ||
                        (tokens > 1 && (ids->memory->nb[1] % sizeof(std::int32_t) != 0 ||
                                        ids->memory->nb[1] / sizeof(std::int32_t) < used ||
                                        ids->memory->nb[1] / sizeof(std::int32_t) > kIntMax)))) {
      return false;
    }
    if (y && y->ne[0] != 0 &&
        (y->ne != std::array{n, used, tokens, std::uint64_t{1}} ||
         !packed(*y, y->encoding == format::Encoding::kF32 ? 4 : 2))) {
      return false;
    }
    if ((k / 16) * (n / 16) * ((16ULL * w->params.k_bits) + (w->params.half_bit ? 8ULL : 0ULL)) >
            kIntMax ||
        pairs * k > kIntMax || pairs * n > kIntMax) {
      return false;
    }
    return true;
  }
  return query.k >= kSideMin && query.n >= kSideMin && query.k <= kSideMax && query.n <= kSideMax &&
         query.rows >= 1 && query.rows <= static_cast<std::uint64_t>(kMaxRoutedPairs) &&
         (query.k / 16) * (query.n / 16) *
                 ((16ULL * w->params.k_bits) + (w->params.half_bit ? 8ULL : 0ULL)) <=
             kIntMax &&
         query.rows * query.k <= kIntMax && query.rows * query.n <= kIntMax;
}
// The grouped routed product: the per-pair product's operands, on the device
// its crossover was measured on (the GB10, sm_121; CUTLASS's Sm80 tensor-op
// GEMM runs on any sm_80 or later device, but elsewhere the per-pair product
// stays until a measurement there), one expert's reconstructed weights within
// int indexing, and GroupedRouted's pairs an expert. A query without operands
// cannot tell the expert count: the grouped product is offered only with them.
bool AcceptsGrouped(const execution::CapabilityQuery& query) {
  if ((query.features & execution::kF16Mma) == 0U || !AcceptsRouted(query)) return false;
  const auto at = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto it = std::ranges::find(query.operands, id, &execution::OperandFormat::operand);
    return it == query.operands.end() ? nullptr : &*it;
  };
  const auto* w = at(0);
  const auto* ids = at(2);
  if (!w || !ids || w->ne[0] == 0) return false;
  return w->ne[0] * w->ne[1] <= static_cast<std::uint64_t>(INT32_MAX) &&
         w->ne[2] <= static_cast<std::uint64_t>(grouped::kMaxExperts) &&
         GroupedRouted(ids->ne[1], ids->ne[0], w->ne[2]);
}
// The fused decode MoE (exl3.device.moe.coop) over ir::FusedKind::kRoutedExperts:
// gate [W, F, E], up [W, F, E], down [F, W, E] (one codebook; gate and up one
// rate), x [W, T] F16 or F32, ids [U, T] I32, weights [U, T] F32, an optional
// F32 scale [E]; F32 [W, T]. 1 to 8 tokens of at most 256 slots, the GLUs the
// kernel has (SwiGLU and tanh GELU) and W, F multiples of 128.
constexpr std::array kF16OrF32 = {format::Encoding::kF16, format::Encoding::kF32};
constexpr std::array<execution::OperandRule, 7> kCoopRules = {{
    {.operand = 0, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 1, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 2, .encodings = kTrellis, .layouts = kTiles},
    {.operand = 3, .encodings = kF16OrF32, .layouts = kDense},
    {.operand = 4, .encodings = kI32, .layouts = kDense},
    {.operand = 5, .encodings = kF32, .layouts = kDense},
    {.operand = execution::kOutputOperand, .encodings = kF32, .layouts = kDense},
}};
int CoopActivation(const ir::GluParams& glu) {
  if (glu.swapped || glu.reserved != decltype(glu.reserved){}) return -1;
  if (glu.kind == ir::GluKind::kSwiGlu && glu.limit == 0.0F) return 0;
  if (glu.kind == ir::GluKind::kGeGluTanh && glu.limit == 0.0F) return 1;
  if (glu.kind == ir::GluKind::kSwiGluOai && std::isfinite(glu.limit) && glu.limit > 0.0F) return 3;
  if (glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(glu.limit) && glu.limit > 0.0F)
    return 6;
  return -1;
}
// The fused MoEs over ir::FusedKind::kRoutedExperts: the decode MoE (coop,
// 1 to 8 tokens of at most 256 slots) or, `prefill`, the fused prefill MoE
// (exl3.device.moe.fused, patch 0011: from 9 tokens, at most 32 experts a
// token and kMoeFusedMaxAssignments assignments, the MCG and mul1 codebooks
// and the rates its instances compile).
bool AcceptsRoutedExperts(const execution::CapabilityQuery& query, bool prefill) {
  if (!CompiledForDevice(query.arch) || query.op != ir::Fused(ir::FusedKind::kRoutedExperts) ||
      query.params.size() < sizeof(ir::MoeExpertsParams))
    return false;
  ir::MoeExpertsParams params{};
  std::memcpy(&params, query.params.data(), sizeof(params));
  const bool fp8_prefill = params.glu.arithmetic == ir::ProductArithmetic::kMxfp8F32;
  if (params.glu.arithmetic != ir::ProductArithmetic::kImplementation && !fp8_prefill) {
    return false;
  }
  if (fp8_prefill && (!prefill || (query.features & execution::kHwFp8) == 0U ||
                      !Fp8PromptMoeCompiledForDevice(query.arch) || query.rows < 128U)) {
    return false;
  }
  if (prefill && (query.features & execution::kF16Mma) == 0U) return false;
  std::uint64_t min_tokens = 1U;
  if (prefill) {
    min_tokens = fp8_prefill ? 128U : 9U;
  }
  const std::uint64_t max_tokens = prefill ? static_cast<std::uint64_t>(kMoeFusedMaxAssignments)
                                           : static_cast<std::uint64_t>(kMoeCoopMaxTokens);
  if (CoopActivation(params.glu) < 0 || query.rows < min_tokens || query.rows > max_tokens)
    return false;
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(query.operands, id, &execution::OperandFormat::operand);
    return at == query.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if ((o.ne[d] > 1 && o.memory->nb[d] != stride) ||
          __builtin_mul_overflow(stride, o.ne[d], &stride))
        return false;
    }
    return true;
  };
  const auto* g = operand(0);
  const auto* u = operand(1);
  const auto* d = operand(2);
  const auto* x = operand(3);
  const auto* ids = operand(4);
  const auto* w = operand(5);
  const auto* scale = operand(6);
  const auto* g_bias = operand(7);
  const auto* u_bias = operand(8);
  const auto* d_bias = operand(9);
  const auto* y_init = operand(10);
  const auto* y = operand(execution::kOutputOperand);
  if (!g || !u || !d || !x || !ids || !w) return false;
  for (const auto* weight : {g, u, d}) {
    if ((weight->memory && (weight->memory->is_view || weight->memory->view_offset != 0)) ||
        weight->params.codebook != g->params.codebook ||
        !RateCompiled(weight->params.codebook, weight->params.k_bits, weight->params.half_bit))
      return false;
  }
  if (prefill && (u->params.k_bits != g->params.k_bits || u->params.half_bit != g->params.half_bit))
    return false;
  // The fused prefill MoE's codebooks and rates (its instances do not depend on
  // the widths beyond whole 128-wide blocks), also for a shape-free query.
  if (prefill) {
    const auto half_bits = [](const execution::OperandFormat& o) {
      return (2 * static_cast<int>(o.params.k_bits)) + (o.params.half_bit ? 1 : 0);
    };
    int cb = 0;
    if (g->params.codebook == format::Codebook::kMcg) {
      cb = 1;
    } else if (g->params.codebook == format::Codebook::kMul1) {
      cb = 2;
    }
    if (cb == 0 ||
        !llmp_exl3::MoeFusedSupported(half_bits(*g), half_bits(*u), half_bits(*d), cb, 128, 128))
      return false;
  }
  if (g->ne[0] == 0) return query.n % kHadamardBlock == 0;
  const std::uint64_t width = g->ne[0];
  const std::uint64_t hidden = g->ne[1];
  const std::uint64_t experts = g->ne[2];
  const std::uint64_t logical_width = x->ne[0];
  const std::uint64_t logical_hidden = params.hidden;
  const std::uint64_t used = ids->ne[0];
  const std::uint64_t tokens = ids->ne[1];
  const auto side = [](std::uint64_t v) {
    return v >= static_cast<std::uint64_t>(kHadamardBlock) &&
           v <= static_cast<std::uint64_t>(kMaxDimension) && v % kHadamardBlock == 0;
  };
  if (!side(width) || !side(hidden) || logical_width < 1 || logical_width > width ||
      (!prefill && logical_width % 4U != 0U) || logical_hidden < 1 || logical_hidden > hidden ||
      experts < 1 ||
      std::cmp_greater(experts, fp8_prefill ? kPromptMaxExperts : kMaxRoutedExperts) ||
      g->ne[3] != 1 || u->ne != g->ne ||
      d->ne != std::array{hidden, width, experts, std::uint64_t{1}} || used < 1 ||
      tokens < min_tokens || tokens > max_tokens ||
      (!prefill && used * tokens > static_cast<std::uint64_t>(kMoeCoopMaxSlots)) ||
      (prefill &&
       ((tokens <= static_cast<std::uint64_t>(kMoeCoopMaxTokens) &&
         used * tokens <= static_cast<std::uint64_t>(kMoeCoopMaxSlots)) ||
        used > 32 || used * tokens > static_cast<std::uint64_t>(kMoeFusedMaxAssignments))) ||
      ids->ne[2] != 1 || ids->ne[3] != 1 ||
      x->ne != std::array{logical_width, tokens, std::uint64_t{1}, std::uint64_t{1}} ||
      w->ne != ids->ne || !packed(*x, x->encoding == format::Encoding::kF32 ? 4 : 2))
    return false;
  if ((ids->memory && ids->memory->nb[0] != 4) || (w->memory && w->memory->nb[0] != 4))
    return false;
  if (scale &&
      (scale->encoding != format::Encoding::kF32 || scale->layout != format::Layout::kDense ||
       scale->ne != std::array{experts, std::uint64_t{1}, std::uint64_t{1}, std::uint64_t{1}} ||
       !packed(*scale, 4)))
    return false;
  std::optional<format::Encoding> bias_enc;
  const auto check_bias = [&](const execution::OperandFormat* b, std::uint64_t dim) {
    if (!b) return true;
    if ((b->encoding != format::Encoding::kF16 && b->encoding != format::Encoding::kF32) ||
        b->layout != format::Layout::kDense ||
        b->ne != std::array{dim, experts, std::uint64_t{1}, std::uint64_t{1}} ||
        !packed(*b, b->encoding == format::Encoding::kF32 ? 4 : 2))
      return false;
    if (bias_enc && *bias_enc != b->encoding) return false;
    bias_enc = b->encoding;
    return true;
  };
  if (!check_bias(g_bias, logical_hidden) || !check_bias(u_bias, logical_hidden) ||
      !check_bias(d_bias, logical_width))
    return false;
  if (y_init &&
      (!prefill || y_init->encoding != format::Encoding::kF32 ||
       y_init->layout != format::Layout::kDense ||
       y_init->ne != std::array{logical_width, tokens, std::uint64_t{1}, std::uint64_t{1}} ||
       !packed(*y_init, 4)))
    return false;
  if (y && y->ne[0] != 0 &&
      (y->ne != std::array{logical_width, tokens, std::uint64_t{1}, std::uint64_t{1}} ||
       !packed(*y, 4)))
    return false;
  for (const auto* weight : {g, d}) {
    const std::uint64_t k = weight->ne[0];
    const std::uint64_t n = weight->ne[1];
    if ((k / 16) * (n / 16) *
            ((16ULL * weight->params.k_bits) + (weight->params.half_bit ? 8ULL : 0ULL)) >
        static_cast<std::uint64_t>(INT32_MAX))
      return false;
  }
  // The kernel indexes the F16 input as int token * W (exl3_moe_kernel).
  return !prefill || width * tokens <= static_cast<std::uint64_t>(INT32_MAX);
}
bool AcceptsCoop(const execution::CapabilityQuery& query) {
  return AcceptsRoutedExperts(query, false);
}
bool AcceptsMoeFused(const execution::CapabilityQuery& query) {
  return AcceptsRoutedExperts(query, true);
}
ir::ProductArithmetic MoeFusedProductArithmetic(const execution::CapabilityQuery& q) {
  if (q.params.size() >= sizeof(ir::MoeExpertsParams)) {
    ir::MoeExpertsParams params{};
    std::memcpy(&params, q.params.data(), sizeof(params));
    if (params.glu.arithmetic == ir::ProductArithmetic::kMxfp8F32) {
      return ir::ProductArithmetic::kMxfp8F32;
    }
  }
  return ir::ProductArithmetic::kImplementation;
}
bool CompiledFor(std::uint32_t arch) { return CompiledForDevice(arch); }

bool AcceptsDenseMxfp8(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || !CompiledForBlockScaledMma(q.arch) ||
      !DenseMxfp8Supported(q.features) || q.op != ir::Primitive(ir::Op::kMatMul) ||
      q.params.size() < sizeof(ir::ProductParams)) {
    return false;
  }
  ir::ProductParams params{};
  std::memcpy(&params, q.params.data(), sizeof(params));
  if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
      params.arithmetic != ir::ProductArithmetic::kMxfp8F32 ||
      params.reserved != decltype(params.reserved){} ||
      params.arithmetic_reserved != decltype(params.arithmetic_reserved){}) {
    return false;
  }
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(q.operands, id, &execution::OperandFormat::operand);
    return at == q.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride)) {
        return false;
      }
    }
    return true;
  };
  const auto* w = operand(0);
  if (!w || (w->memory && (w->memory->is_view || w->memory->view_offset != 0)) ||
      (w->params.half_bit && (w->params.codebook != format::Codebook::kMul1 ||
                              w->params.k_bits < 1 || w->params.k_bits > 3)) ||
      !RateCompiled(w->params.codebook, w->params.k_bits, w->params.half_bit)) {
    return false;
  }
  if (w->ne[0] != 0) {
    const auto* x = operand(1);
    const auto* y = operand(execution::kOutputOperand);
    if (w->ne[2] != 1 || w->ne[3] != 1 || !x || x->ne[0] != w->ne[0] || x->ne[1] != q.rows ||
        x->ne[2] != 1 || x->ne[3] != 1 ||
        !packed(*x, x->encoding == format::Encoding::kF32 ? 4 : 2)) {
      return false;
    }
    if (y && (y->ne != std::array{w->ne[1], x->ne[1], std::uint64_t{1}, std::uint64_t{1}} ||
              !packed(*y, y->encoding == format::Encoding::kF32 ? 4 : 2))) {
      return false;
    }
  }
  constexpr auto kIntMax = static_cast<std::uint64_t>(INT32_MAX);
  constexpr auto kSideMin = static_cast<std::uint64_t>(kHadamardBlock);
  constexpr auto kSideMax = static_cast<std::uint64_t>(kMaxDimension);
  return q.rows >= 128U && q.rows <= static_cast<std::uint64_t>(kMaxRows) && q.k >= kSideMin &&
         q.n >= kSideMin && q.k <= kSideMax && q.n <= kSideMax && q.k % kSideMin == 0 &&
         q.n % kSideMin == 0 &&
         (q.k / 16) * (q.n / 16) *
                 ((16ULL * w->params.k_bits) + (w->params.half_bit ? 8ULL : 0ULL)) <=
             kIntMax &&
         q.rows * q.k <= kIntMax && q.rows * q.n <= kIntMax;
}
bool AcceptsDenseMxfp8Glu(const execution::CapabilityQuery& q) {
  if (!CompiledFor(q.arch) || !CompiledForBlockScaledMma(q.arch) ||
      !DenseMxfp8Supported(q.features) || q.op != ir::Fused(ir::FusedKind::kGluMatMul) ||
      q.params.size() < sizeof(ir::GluParams)) {
    return false;
  }
  ir::GluParams params{};
  std::memcpy(&params, q.params.data(), sizeof(params));
  if (params.swapped || params.arithmetic != ir::ProductArithmetic::kImplementation ||
      params.reserved != 0U) {
    return false;
  }
  if (params.kind != ir::GluKind::kSwiGlu && params.kind != ir::GluKind::kSwiGluClamp &&
      params.kind != ir::GluKind::kSwiGluOai) {
    return false;
  }
  if ((params.kind == ir::GluKind::kSwiGluClamp || params.kind == ir::GluKind::kSwiGluOai) &&
      (!std::isfinite(params.limit) || params.limit < 0.0F)) {
    return false;
  }
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(q.operands, id, &execution::OperandFormat::operand);
    return at == q.operands.end() ? nullptr : &*at;
  };
  if (operand(3) != nullptr) {
    return false;  // No residual add epilogue in dense MXFP8 GLU yet.
  }
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride)) {
        return false;
      }
    }
    return true;
  };
  const auto* w = operand(0);
  const auto* gate = operand(1);
  const auto* up = operand(2);
  const auto* y = operand(execution::kOutputOperand);
  if (!w || !gate || !up || gate->encoding != up->encoding ||
      (w->memory && (w->memory->is_view || w->memory->view_offset != 0)) ||
      (w->params.half_bit && (w->params.codebook != format::Codebook::kMul1 ||
                              w->params.k_bits < 1 || w->params.k_bits > 3)) ||
      !RateCompiled(w->params.codebook, w->params.k_bits, w->params.half_bit)) {
    return false;
  }
  if (w->ne[0] != 0) {
    const std::uint64_t in_elem = gate->encoding == format::Encoding::kF32 ? 4ULL : 2ULL;
    if (w->ne[2] != 1 || w->ne[3] != 1 || gate->ne[0] != w->ne[0] || gate->ne[1] != q.rows ||
        gate->ne[2] != 1 || gate->ne[3] != 1 || up->ne != gate->ne || !packed(*gate, in_elem) ||
        !packed(*up, in_elem)) {
      return false;
    }
    if (y && (y->ne != std::array{w->ne[1], gate->ne[1], std::uint64_t{1}, std::uint64_t{1}} ||
              !packed(*y, y->encoding == format::Encoding::kF32 ? 4ULL : 2ULL))) {
      return false;
    }
  }
  constexpr auto kIntMax = static_cast<std::uint64_t>(INT32_MAX);
  constexpr auto kSideMin = static_cast<std::uint64_t>(kHadamardBlock);
  constexpr auto kSideMax = static_cast<std::uint64_t>(kMaxDimension);
  return q.rows >= 128U && q.rows <= static_cast<std::uint64_t>(kMaxRows) && q.k >= kSideMin &&
         q.n >= kSideMin && q.k <= kSideMax && q.n <= kSideMax && q.k % kSideMin == 0 &&
         q.n % kSideMin == 0 &&
         (q.k / 16) * (q.n / 16) *
                 ((16ULL * w->params.k_bits) + (w->params.half_bit ? 8ULL : 0ULL)) <=
             kIntMax &&
         q.rows * q.k <= kIntMax && q.rows * q.n <= kIntMax;
}
template <int Count>
bool AcceptsDenseMxfp8Sibling(const execution::CapabilityQuery& q) {
  static_assert(Count >= 2 && Count <= 4);
  if (!CompiledFor(q.arch) || !CompiledForBlockScaledMma(q.arch) ||
      !DenseMxfp8Supported(q.features) || q.op != ir::Fused(ir::FusedKind::kPreparedProducts) ||
      q.params.size() < sizeof(ir::ProductParams)) {
    return false;
  }
  ir::ProductParams params{};
  std::memcpy(&params, q.params.data(), sizeof(params));
  if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
      params.arithmetic != ir::ProductArithmetic::kMxfp8F32 ||
      params.reserved != decltype(params.reserved){} ||
      params.arithmetic_reserved != decltype(params.arithmetic_reserved){}) {
    return false;
  }
  constexpr auto kIntMax = static_cast<std::uint64_t>(INT32_MAX);
  constexpr auto kSideMin = static_cast<std::uint64_t>(kHadamardBlock);
  constexpr auto kSideMax = static_cast<std::uint64_t>(kMaxDimension);
  if (q.rows < 128U || q.rows > static_cast<std::uint64_t>(kMaxRows)) {
    return false;
  }
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(q.operands, id, &execution::OperandFormat::operand);
    return at == q.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride)) {
        return false;
      }
    }
    return true;
  };
  const auto* x = operand(static_cast<std::uint8_t>(Count));
  if (!x || (x->encoding != format::Encoding::kF16 && x->encoding != format::Encoding::kF32) ||
      !packed(*x, x->encoding == format::Encoding::kF32 ? 4 : 2)) {
    return false;
  }
  const std::uint64_t k = x->ne[0];
  if (k < kSideMin || k > kSideMax || (k % kSideMin) != 0 || x->ne[1] != q.rows || x->ne[2] != 1 ||
      x->ne[3] != 1 || q.rows * k > kIntMax) {
    return false;
  }
  for (int i = 0; i < Count; ++i) {
    const auto* wi = operand(static_cast<std::uint8_t>(i));
    const auto* yi = operand(static_cast<std::uint8_t>(execution::kOutputOperand + i));
    if (!wi || !yi || (wi->memory && (wi->memory->is_view || wi->memory->view_offset != 0)) ||
        (wi->params.half_bit && (wi->params.codebook != format::Codebook::kMul1 ||
                                 wi->params.k_bits < 1 || wi->params.k_bits > 3)) ||
        !RateCompiled(wi->params.codebook, wi->params.k_bits, wi->params.half_bit) ||
        wi->ne[0] != k || wi->ne[1] < kSideMin || wi->ne[1] > kSideMax ||
        (wi->ne[1] % kSideMin) != 0 || wi->ne[2] != 1 || wi->ne[3] != 1 ||
        (k / 16) * (wi->ne[1] / 16) *
                ((16ULL * wi->params.k_bits) + (wi->params.half_bit ? 8ULL : 0ULL)) >
            kIntMax ||
        q.rows * wi->ne[1] > kIntMax ||
        (yi->encoding != format::Encoding::kF16 && yi->encoding != format::Encoding::kF32) ||
        yi->ne != std::array{wi->ne[1], q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
        !packed(*yi, yi->encoding == format::Encoding::kF32 ? 4 : 2)) {
      return false;
    }
  }
  return true;
}
bool AcceptsBias(const execution::CapabilityQuery& query) {
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(query.operands, id, &execution::OperandFormat::operand);
    return at == query.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& value) {
    if (!value.memory) return true;
    std::uint64_t stride = 2;
    for (std::size_t dimension = 0; dimension < 4; ++dimension) {
      if (value.ne[dimension] == 0 ||
          (value.ne[dimension] > 1 && value.memory->nb[dimension] != stride) ||
          __builtin_mul_overflow(stride, value.ne[dimension], &stride))
        return false;
    }
    return true;
  };
  const auto* x = operand(0);
  const auto* b = operand(1);
  const auto* y = operand(execution::kOutputOperand);
  return (query.features & execution::kF16Mma) != 0U && x && b && y && packed(*x) && packed(*b) &&
         packed(*y) && x->ne == y->ne && x->ne[0] >= 1 && x->ne[0] <= kMaxDimension &&
         x->ne[1] >= 1 && x->ne[1] <= kMaxRows && x->ne[2] == 1 && x->ne[3] == 1 &&
         b->ne[0] == x->ne[0] && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
         // CheckBias's (CheckExtent's) element bound, so a planned bias lowers.
         static_cast<std::uint64_t>(x->ne[0]) * static_cast<std::uint64_t>(x->ne[1]) <= INT32_MAX;
}
std::string_view ProfileName(FrozenCache cache) {
  switch (cache) {
    case FrozenCache::k40G:
      return "40g";
    case FrozenCache::k45G:
      return "45g";
    case FrozenCache::k40O:
      return "40o";
    case FrozenCache::k45O:
      return "45o";
  }
  return {};
}
bool Optimized(FrozenCache cache) {
  return cache == FrozenCache::k40O || cache == FrozenCache::k45O;
}
std::expected<std::vector<TensorRef>, Failure> PhysicalParts(const SelectedOperand& operand) {
  const auto extents = format::PartsOf(operand.desc.format);
  if (!extents || operand.parts.size() != extents->size())
    return Reject("EXL3 requires exactly its format-derived physical parts");
  constexpr std::array roles{format::PartRole::kCodes, format::PartRole::kInputSigns,
                             format::PartRole::kOutputSigns, format::PartRole::kCodebookMarker};
  std::vector<TensorRef> result(extents->size());
  for (std::size_t i = 0; i < extents->size(); ++i) {
    const auto found = std::ranges::find(operand.parts, roles[i], &SelectedPart::role);
    const auto extent = extents->Find(roles[i]);
    if (found == operand.parts.end() || !found->tensor || !extent ||
        std::ranges::count(operand.parts, roles[i], &SelectedPart::role) != 1 ||
        found->tensor.facts().bytes != extent->readable)
      return Reject("EXL3 has a missing, duplicate or incorrectly sized part");
    result[i] = found->tensor;
  }
  return result;
}
struct RoutedParts {
  std::vector<TensorRef> tensors;
  std::array<std::uint64_t, 3> pitches{};
};
std::expected<RoutedParts, Failure> RoutedPhysicalParts(const SelectedOperand& operand) {
  auto one = operand.desc.format;
  one.shape.rank = 2;
  one.shape.ne[2] = one.shape.ne[3] = 1;
  const auto extents = format::PartsOf(one);
  const std::uint64_t experts = operand.desc.ne(2);
  if (!extents || operand.parts.size() != extents->size() || experts < 1 ||
      experts > static_cast<std::uint64_t>(kMaxRoutedExperts))
    return Reject("EXL3 routed weight requires its format-derived physical parts");
  constexpr std::array roles{format::PartRole::kCodes, format::PartRole::kInputSigns,
                             format::PartRole::kOutputSigns, format::PartRole::kCodebookMarker};
  RoutedParts out;
  out.tensors.resize(extents->size());
  for (std::size_t i = 0; i < extents->size(); ++i) {
    const auto found = std::ranges::find(operand.parts, roles[i], &SelectedPart::role);
    const auto extent = extents->Find(roles[i]);
    if (found == operand.parts.end() || !found->tensor || !extent ||
        std::ranges::count(operand.parts, roles[i], &SelectedPart::role) != 1)
      return Reject("EXL3 routed weight has a missing or duplicate part");
    const auto facts = found->tensor.facts();
    const std::uint64_t single = extent->readable;
    std::uint64_t pitch = single;
    std::uint64_t expected_bytes = 0;
    const bool two_dim = std::cmp_equal(facts.ne[0], single) &&
                         std::cmp_equal(facts.ne[1], experts) && facts.ne[2] == 1 &&
                         facts.ne[3] == 1 && facts.nb[0] == 1 && facts.nb[1] >= single;
    const bool one_dim = !__builtin_mul_overflow(single, experts, &expected_bytes) &&
                         std::cmp_equal(facts.ne[0], expected_bytes) && facts.ne[1] == 1 &&
                         facts.ne[2] == 1 && facts.ne[3] == 1 && facts.nb[0] == 1 &&
                         facts.bytes == expected_bytes;
    if (two_dim) {
      pitch = experts > 1 ? facts.nb[1] : single;
      if (__builtin_mul_overflow(experts - 1, facts.nb[1], &expected_bytes) ||
          __builtin_add_overflow(expected_bytes, single, &expected_bytes) ||
          facts.bytes != expected_bytes)
        return Reject("EXL3 routed 2D part extent is inconsistent with its pitch");
    } else if (!one_dim) {
      return Reject("EXL3 routed part has an unexpected physical shape or byte extent");
    }
    if (i < 3 && found->slice_addresses.empty()) {
      const std::uint64_t align = i == 0 ? 16ULL : 8ULL;
      if (experts > 1 && pitch % align != 0)
        return Reject("EXL3 routed part pitch violates kernel alignment");
      out.pitches[i] = pitch;
    }
    out.tensors[i] = found->tensor;
  }
  return out;
}
// Upstream's GEMV plan for a product on a device whose co-resident block counts are `capacity`
// (exl3_gemv_cfg and exl3_gemv_try_launch; none where it keeps the GEMM kernel).
std::optional<GemvPlan> GemvPlanAt(const GemvCapacity& capacity, format::Codebook codebook,
                                   int rows, int k, int n, int bits, Output output) {
  const auto* const rate = std::ranges::find(kGemvVariants, Variant{bits, codebook});
  if (rows < 1 || rows > 8 || rate == kGemvVariants.end()) return {};
  const auto& counts = capacity.blocks[static_cast<std::size_t>(rate - kGemvVariants.begin())]
                                      [output == Output::kF32 ? 1 : 0][rows == 1 ? 0 : 1];
  return UpstreamGemvPlan(UpstreamCcClass(execution::FeaturesForArch(capacity.arch)), rows, k, n,
                          bits, UpstreamCodebook(codebook), counts[0], counts[1]);
}

// The generic source offers its GEMV exactly where GemvPlanAt plans one with the device's real
// counts, so a shape upstream keeps on the GEMM kernel (Muse's down projection, k 19,968 and
// n 6,656) goes to the GEMM instead of reaching a lowering with no plan. A capability's
// predicate is a plain function, so the counts of each generic source's device are registered
// here (one per architecture) and the broad predicate is the one the registry's declaration
// carried.
struct TunedGemvKey {
  std::uint32_t arch = 0;
  format::Codebook codebook = format::Codebook::kNone;
  int rows = 0;
  int k = 0;
  int n = 0;
  int bits = 0;
  bool half_bit = false;
  bool operator==(const TunedGemvKey&) const = default;
};
struct GenericGemvDevices {
  std::mutex mutex;
  std::vector<GemvCapacity> capacities;
  std::vector<TunedGemvKey> tuned_admitted;
  bool (*broad)(const execution::CapabilityQuery&) = nullptr;
};
GenericGemvDevices& GenericGemv() {
  static GenericGemvDevices devices;
  return devices;
}
struct GenericPackedDevices {
  std::mutex mutex;
  std::vector<PackedCapacity> capacities;
};
GenericPackedDevices& GenericPacked() {
  static GenericPackedDevices devices;
  return devices;
}
template <int Count>
bool AcceptsSibling(const execution::CapabilityQuery& q) {
  static_assert(Count == 2 || Count == 3);
  if ((q.features & execution::kF16Mma) == 0U ||
      q.op != ir::Fused(ir::FusedKind::kPreparedProducts) || q.rows < 1 || q.rows > 32) {
    return false;
  }
  if (!q.params.empty()) {
    if (q.params.size() < sizeof(ir::ProductParams)) return false;
    ir::ProductParams params{};
    std::memcpy(&params, q.params.data(), sizeof(params));
    if (params.accumulate != ir::Accumulate::kDefault || params.hint != ir::ProductHint::kNone ||
        params.arithmetic != ir::ProductArithmetic::kImplementation ||
        params.reserved != decltype(params.reserved){} ||
        params.arithmetic_reserved != decltype(params.arithmetic_reserved){}) {
      return false;
    }
  }
  const auto operand = [&](std::uint8_t id) -> const execution::OperandFormat* {
    const auto at = std::ranges::find(q.operands, id, &execution::OperandFormat::operand);
    return at == q.operands.end() ? nullptr : &*at;
  };
  const auto packed = [](const execution::OperandFormat& o, std::uint64_t element) {
    if (!o.memory) return true;
    std::uint64_t stride = element;
    for (std::size_t d = 0; d < 4; ++d) {
      if (o.memory->nb[d] != stride || __builtin_mul_overflow(stride, o.ne[d], &stride))
        return false;
    }
    return true;
  };
  const auto* w0 = operand(0);
  const auto* x = operand(static_cast<std::uint8_t>(Count));
  const auto* y0 = operand(execution::kOutputOperand);
  if (!w0 || !x || !y0 || x->encoding != format::Encoding::kF16 ||
      (y0->encoding != format::Encoding::kF16 && y0->encoding != format::Encoding::kF32) ||
      !packed(*x, 2)) {
    return false;
  }
  const int bits = w0->params.k_bits;
  const auto codebook = w0->params.codebook;
  const bool half_bit = w0->params.half_bit;
  if (!RateCompiled(codebook, bits, half_bit)) return false;
  if (w0->ne[0] == 0) return false;
  const std::uint64_t k = w0->ne[0];
  if (k < kHadamardBlock || k > kMaxDimension || (k % kHadamardBlock) != 0 || x->ne[0] != k ||
      x->ne[1] != q.rows || x->ne[2] != 1 || x->ne[3] != 1) {
    return false;
  }
  std::array<int, Count> ns{};
  int min_n = std::numeric_limits<int>::max();
  for (int i = 0; i < Count; ++i) {
    const auto* wi = operand(static_cast<std::uint8_t>(i));
    const auto* yi = operand(static_cast<std::uint8_t>(execution::kOutputOperand + i));
    if (!wi || !yi || (wi->memory && (wi->memory->is_view || wi->memory->view_offset != 0)) ||
        wi->params != w0->params || wi->ne[0] != k || wi->ne[2] != 1 || wi->ne[3] != 1 ||
        wi->ne[1] < kHadamardBlock || wi->ne[1] > kMaxDimension ||
        (wi->ne[1] % kHadamardBlock) != 0 || yi->encoding != y0->encoding ||
        yi->ne != std::array{wi->ne[1], q.rows, std::uint64_t{1}, std::uint64_t{1}} ||
        !packed(*yi, y0->encoding == format::Encoding::kF32 ? 4 : 2)) {
      return false;
    }
    ns[static_cast<std::size_t>(i)] = static_cast<int>(wi->ne[1]);
    min_n = std::min(min_n, static_cast<int>(wi->ne[1]));
  }
  // Q35-C6 measured 2 huge equal matrices (e.g. 5120x17408 gate+up) as neutral/slightly
  // slower when fused because each already saturates 48 SMs; 3 siblings (Q+K+V),
  // small/mid pairs (shared MLP gate+up), and unequal Q+K pairs (min_n <= 4096) win.
  // W10-A measured M=1 under PDL at 4096x12288 (5-bpw: 267.93 vs 2x140.27 us;
  // 6-bpw: 313.99 vs 2x163.38 us) as strictly faster when fused into 1 sibling launch,
  // while 4096x24576 remains slower (539.71 vs 2x264.55 us).
  if constexpr (Count == 2) {
    const int max_min_n = (q.rows == 1 && (q.features & execution::kPdl) != 0U) ? 12288 : 4096;
    if (min_n > max_min_n) return false;
  }
  auto& devices = GenericPacked();
  const std::scoped_lock lock(devices.mutex);
  for (const auto& cap : devices.capacities) {
    if (cap.arch != q.arch) continue;
    const auto plan = DefaultSiblingPlan(
        codebook, cap, static_cast<int>(q.rows), static_cast<int>(k), ns, bits,
        y0->encoding == format::Encoding::kF32 ? Output::kF32 : Output::kF16, half_bit);
    return plan.has_value();
  }
  return false;
}
// The generic fused reconstruction where the device's crossover depends on
// the weight's size (validate.h DeviceCrossover): above the row tiles from
// the weight's crossover, below every packed path before it.
std::uint16_t FusedAtDeviceCrossover(const execution::CapabilityQuery& q) {
  return std::cmp_greater_equal(q.rows, DeviceCrossover(q.arch, q.k, q.n).fused) ? 4 : 0;
}
// The generic unfused reconstruction likewise, within the weight's own
// unfused range only.
std::uint16_t UnfusedAtDeviceCrossover(const execution::CapabilityQuery& q) {
  const ReconstructCrossover at = DeviceCrossover(q.arch, q.k, q.n);
  return std::cmp_greater_equal(q.rows, at.reconstruct) && std::cmp_less(q.rows, at.fused) ? 4 : 0;
}

// Generic reconstruction accepts only where DevicePath selects the same path
// that Lower() enforces, so Candidates() never admits a shape Lower() rejects.
template <LinearPath Expected>
bool AcceptsDeviceReconstruct(const execution::CapabilityQuery& q) {
  if (!AcceptsDeviceLinear(q)) return false;
  if constexpr (Expected != LinearPath::kReconstructFused)
    for (const auto& op : q.operands)
      if (op.operand == 0 && op.ne[2] > 1) return false;
  if (q.rows < 1 || q.rows > static_cast<std::uint64_t>(kMaxRows)) return false;
  return DevicePath(q.arch, static_cast<int>(q.rows), q.k, q.n) == Expected;
}

// A pinned source's tuned unfused reconstruction (GB10 only) ranks above the
// generic paths (5) only where the device's measured crossover keeps the
// unfused path for the weight's size (DevicePath): where DevThresh measured
// the fused reconstruction or the row tiles faster (at 1,023 rows 35.9 us
// fused against the pinned unfused 50.7 at 896 x 896, 221 against 400 at
// 896 x 4,864 and 169 against 301 at 4,864 x 896), it ranks below them. A
// pinned-only (frozen) profile has no generic paths, so it keeps the pinned
// reconstruction there.
std::uint16_t PinnedUnfusedPriority(const execution::CapabilityQuery& q) {
  const int rows = static_cast<int>(std::min<std::uint64_t>(q.rows, kMaxRows));
  return DevicePath(121, rows, q.k, q.n) == LinearPath::kReconstruct ? 5 : 0;
}

bool AcceptsGemvAtDeviceOccupancy(const execution::CapabilityQuery& q) {
  auto& devices = GenericGemv();
  const std::scoped_lock lock(devices.mutex);
  if (devices.broad == nullptr || !devices.broad(q)) return false;
  const execution::OperandFormat* weight = nullptr;
  const execution::OperandFormat* output = nullptr;
  for (const auto& operand : q.operands) {
    if (operand.operand == 0) weight = &operand;
    if (operand.operand == execution::kOutputOperand) output = &operand;
  }
  if (weight == nullptr || output == nullptr) return false;
  const auto out = output->encoding == format::Encoding::kF32 ? Output::kF32 : Output::kF16;
  const auto* const rate = std::ranges::find(
      kGemvVariants,
      Variant{weight->params.k_bits, weight->params.codebook, weight->params.half_bit});
  if (q.rows < 1 || q.rows > static_cast<std::uint64_t>(kGemvMaxRows) ||
      rate == kGemvVariants.end()) {
    return false;
  }
  std::optional<bool> tuned_prefer_gemv;
  if (execution::HasMeasuredWinner(q, "exl3.device.linear.gemv") ||
      execution::HasMeasuredWinner(q, "exl3.linear.gemv")) {
    tuned_prefer_gemv = true;
  } else if (execution::HasMeasuredWinner(q, "exl3.device.linear.gemm") ||
             execution::HasMeasuredWinner(q, "exl3.linear.gemm")) {
    tuned_prefer_gemv = false;
  }
  for (const auto& capacity : devices.capacities) {
    if (capacity.arch != q.arch) continue;
    const auto& counts = capacity.blocks[static_cast<std::size_t>(rate - kGemvVariants.begin())]
                                        [out == Output::kF32 ? 1 : 0][q.rows == 1 ? 0 : 1];
    const auto plan =
        DeviceGemvPlan(q.arch, weight->params.codebook, static_cast<int>(q.rows),
                       static_cast<int>(q.k), static_cast<int>(q.n), weight->params.k_bits,
                       counts[0], counts[1], weight->params.half_bit, tuned_prefer_gemv);
    if (plan && tuned_prefer_gemv.value_or(false)) {
      const TunedGemvKey key{.arch = q.arch,
                             .codebook = weight->params.codebook,
                             .rows = static_cast<int>(q.rows),
                             .k = static_cast<int>(q.k),
                             .n = static_cast<int>(q.n),
                             .bits = weight->params.k_bits,
                             .half_bit = weight->params.half_bit};
      if (!std::ranges::contains(devices.tuned_admitted, key)) {
        devices.tuned_admitted.push_back(key);
      }
    }
    return plan.has_value();
  }
  return false;
}

class Source final : public kernels::SelectedSource {
 public:
  Source(FrozenCache cache, std::optional<GemvCapacity> capacity,
         std::optional<PackedCapacity> defaults, bool generic = false,
         bool device_gemv_declines = false, std::uint64_t l2_cache_bytes = 0)
      : cache_(cache),
        generic_(generic),
        device_gemv_declines_(device_gemv_declines),
        l2_cache_bytes_(l2_cache_bytes),
        capacity_(capacity),
        defaults_(defaults),
        canonical_(exl3::Implementations()),
        declarations_(canonical_) {
    const auto digest_counts = [](const auto& visit) {
      base::Sha256 hash;
      visit([&](int count) {
        const auto value = static_cast<std::int32_t>(count);
        hash.Update(std::as_bytes(std::span(&value, 1)));
      });
      return base::ToHex(hash.Finish());
    };
    const std::string packed_counts = defaults_ ? digest_counts([&](const auto& add) {
      for (const auto& table : {defaults_->gemm, defaults_->multi})
        for (const auto& output : table)
          for (const auto& rate : output)
            for (const auto count : rate) add(count);
    })
                                                : std::string{};
    const std::string gemv_counts = capacity_ ? digest_counts([&](const auto& add) {
      for (const auto& rate : capacity_->blocks)
        for (const auto& output : rate)
          for (const auto& rows : output)
            for (const auto count : rows) add(count);
    })
                                              : std::string{};
    for (auto& declaration : declarations_) {
      const auto native_name = declaration.name;
      declaration.name =
          generic ? std::format("exl3.device.{}", native_name.substr(5))
                  : std::format("exl3.pinned.{}.{}", ProfileName(cache), native_name.substr(5));
      declaration.variant +=
          generic ? "; actual-device occupancy defaults; no measured pins; GB10 plan rules X3K2 "
                    "(2-3 bpw wider tile on the 16-row tie, GEMV declines)"
                  : std::format("; frozen profile {}, exact cache keys; ordered shared IR",
                                ProfileName(cache));
      // The device's counts enter the identity as one digest each, not as text:
      // a declaration's identity is hashed at every lowering, and the full lists
      // (756 packed counts since v1.6.6's seven shapes) made planning measurably
      // slower (slice D2).
      if (defaults_) {
        declaration.variant += std::format("; default occupancy arch{} SMs{}; packed counts {}",
                                           defaults_->arch, defaults_->sms, packed_counts);
      }
      if (capacity_) {
        declaration.variant += std::format("; GEMV arch{} SMs{}; occupancy counts {}",
                                           capacity_->arch, capacity_->sms, gemv_counts);
      }
      std::uint32_t arch_bound = 121U;
      if (defaults_) {
        arch_bound = defaults_->arch;
      } else if (capacity_) {
        arch_bound = capacity_->arch;
      }
      if (native_name == "exl3.bias_add") {
        declaration.capability =
            execution::Capability{.op = ir::Primitive(ir::Op::kAdd),
                                  .operands = kBiasRules,
                                  .device = {.min_arch = arch_bound, .max_arch = arch_bound},
                                  .row_invariant = true,
                                  .capturable = true,
                                  .priority = 1,
                                  .accepts = &AcceptsBias};
      } else if (declaration.capability) {
        auto& capability = *declaration.capability;
        capability.row_invariant = false;
        // Pair() writes adjacent F32 results; Linear() permits F16 or F32.
        // Selection must reject other encodings before either lowering runs.
        capability.operands = native_name == "exl3.multi_linear.mgemm"
                                  ? std::span<const execution::OperandRule>(kPairRules)
                                  : std::span<const execution::OperandRule>(kLinearRules);
        capability.device.min_arch = 121;
        capability.device.max_arch = 121;
        capability.needs_tuning = true;
        // Above the generic source's fused reconstruction past its device
        // crossover (4, FusedAtDeviceCrossover) on the shapes the pinned
        // caches tuned; the unfused one only where the device's crossover
        // keeps the unfused path (PinnedUnfusedPriority).
        if (native_name.starts_with("exl3.linear.reconstruct")) {
          capability.priority = 5;
          if (native_name == "exl3.linear.reconstruct") {
            capability.priority_for = &PinnedUnfusedPriority;
          }
        } else {
          if (native_name == "exl3.linear.gemv") {
            capability.shape.max_rows = 8;
          } else if (native_name == "exl3.multi_linear.mgemm") {
            capability.shape.max_rows = 32;
          } else {
            capability.shape.max_rows = 144;
          }
        }
      }
      if (defaults_ && declaration.capability &&
          (native_name == "exl3.linear.gemm" || native_name == "exl3.multi_linear.mgemm")) {
        auto& capability = *declaration.capability;
        capability.device = {.min_arch = defaults_->arch, .max_arch = defaults_->arch};
        capability.needs_tuning = false;
        capability.shape.max_rows = kMaxRows;
        // Occupancy proves executable capacity, not a qualified replacement
        // for two separately selected products. Direct paired operations stay
        // available; automatic rewrites need their own measured preference.
        capability.fusion_needs_measurement = native_name == "exl3.multi_linear.mgemm";
      }
      if (native_name == "exl3.linear.gemv" && capacity_ && declaration.capability) {
        declaration.capability->device = {.min_arch = capacity_->arch, .max_arch = capacity_->arch};
      }
    }
    if (generic_) {
      for (std::size_t i = canonical_.size(); i-- > 0;) {
        if (canonical_[i].name == "exl3.linear.gemm" ||
            canonical_[i].name == "exl3.multi_linear.mgemm" ||
            (canonical_[i].name == "exl3.linear.gemv" && capacity_.has_value()) ||
            canonical_[i].name == "exl3.linear.reconstruct" ||
            canonical_[i].name == "exl3.linear.reconstruct_fused" ||
            canonical_[i].name == "exl3.bias_add")
          continue;
        canonical_.erase(canonical_.begin() + static_cast<std::ptrdiff_t>(i));
        declarations_.erase(declarations_.begin() + static_cast<std::ptrdiff_t>(i));
      }
      std::uint32_t dev_arch = 0U;
      if (defaults_) {
        dev_arch = defaults_->arch;
      } else if (capacity_) {
        dev_arch = capacity_->arch;
      }
      // Past upstream's AUTO_RECONSTRUCT_THRESHOLD (144 rows; exl3.py, v1.6.6) ExLlamaV3
      // reconstructs the weights into F16 workspace and multiplies with cuBLAS, fused from
      // 1,024 rows; the generic source follows the device's crossover (DeviceCrossover,
      // upstream's where unmeasured) and ranks those paths above the packed GEMM there
      // (slice D2f-1, docs/experiments/m35-d2f1-recon-prefill/; DevThresh). Their ranges
      // never meet the GEMV's (8 rows); by weight size they rank 4, above the row tiles
      // (3), within the weight's own range, still below the pinned sources' own
      // reconstructions (5; the unfused one only where the weight's crossover keeps
      // the unfused path), which DeviceSelectedSource composes with this one. They are
      // not row-invariant, so D-092 verify plans keep the packed GEMM at any row count.
      // The device's own crossover where it was measured (DeviceCrossover), else
      // upstream's; a device where no weight size has an unfused range
      // declares no unfused reconstruction.
      const ReconstructCrossover at = DeviceCrossoverLeast(dev_arch);
      const int unfused_end = DeviceUnfusedEnd(dev_arch);
      const bool by_size = at.reconstruct != DeviceCrossoverMost(dev_arch);
      for (std::size_t i = declarations_.size(); i-- > 0;) {
        if (declarations_[i].name.ends_with(".linear.reconstruct") && unfused_end == 0) {
          canonical_.erase(canonical_.begin() + static_cast<std::ptrdiff_t>(i));
          declarations_.erase(declarations_.begin() + static_cast<std::ptrdiff_t>(i));
        }
      }
      for (auto& declaration : declarations_) {
        if (!declaration.capability) continue;
        if (declaration.name.ends_with(".linear.reconstruct")) {
          if (declaration.capability->accepts != nullptr) {
            declaration.capability->accepts = &AcceptsDeviceReconstruct<LinearPath::kReconstruct>;
          }
          declaration.capability->device = {.min_arch = dev_arch, .max_arch = dev_arch};
          declaration.capability->shape.min_rows = static_cast<std::uint64_t>(at.reconstruct);
          declaration.capability->shape.max_rows = static_cast<std::uint64_t>(unfused_end - 1);
          declaration.capability->needs_tuning = false;
          declaration.capability->priority = 3;
          if (by_size) declaration.capability->priority_for = &UnfusedAtDeviceCrossover;
        } else if (declaration.name.ends_with(".linear.reconstruct_fused")) {
          if (declaration.capability->accepts != nullptr) {
            declaration.capability->accepts =
                &AcceptsDeviceReconstruct<LinearPath::kReconstructFused>;
          }
          declaration.capability->device = {.min_arch = dev_arch, .max_arch = dev_arch};
          declaration.capability->shape.min_rows = static_cast<std::uint64_t>(at.fused);
          // A crossover by weight size: preferred above the row tiles (3) from
          // the weight's own crossover only.
          if (by_size) declaration.capability->priority_for = &FusedAtDeviceCrossover;
          declaration.capability->shape.max_rows = kMaxRows;
          declaration.capability->needs_tuning = false;
          declaration.capability->priority = 3;
        } else {
          if (declaration.name.ends_with(".linear.gemv")) {
            declaration.capability->priority = 2;
          } else if (declaration.name.ends_with(".linear.gemm")) {
            declaration.capability->priority = 1;
          } else {
            declaration.capability->priority = 0;
          }
          if (declaration.name.ends_with(".linear.gemm") ||
              declaration.name.ends_with(".linear.gemv")) {
            declaration.capability->needs_tuning = false;
          }
          if (declaration.name.ends_with(".linear.gemv") && capacity_) {
            // No pinned shapes here: offer the GEMV only where upstream's heuristic plans
            // it with the device's real counts, else the GEMM kernel takes the product.
            auto& devices = GenericGemv();
            const std::scoped_lock lock(devices.mutex);
            if (devices.broad == nullptr) devices.broad = declaration.capability->accepts;
            // One counts table per architecture, the newest source's: a process has one
            // device per architecture, and a first-wins entry kept the counts of whichever
            // source was built earlier (RE-077).
            const auto same_arch =
                std::ranges::find(devices.capacities, capacity_->arch, &GemvCapacity::arch);
            if (same_arch != devices.capacities.end())
              *same_arch = *capacity_;
            else
              devices.capacities.push_back(*capacity_);
            declaration.capability->accepts = &AcceptsGemvAtDeviceOccupancy;
            declaration.variant +=
                "; only the shapes upstream's heuristic plans at the device's "
                "co-resident block counts";
          }
          if (declaration.name.ends_with(".linear.gemm") ||
              declaration.name.ends_with(".multi_linear.mgemm")) {
            declaration.capability->row_invariant = true;
          }
        }
      }
      if (defaults_) {
        const auto mgemm = std::ranges::find(canonical_, "exl3.multi_linear.mgemm",
                                             &execution::Implementation::name);
        if (mgemm != canonical_.end()) {
          execution::Implementation routed_canonical = *mgemm;
          execution::Implementation routed_decl =
              declarations_[static_cast<std::size_t>(mgemm - canonical_.begin())];
          routed_decl.name = "exl3.device.moe.matmul_id";
          routed_decl.operation = ir::Primitive(ir::Op::kMatMulId);
          routed_decl.variant +=
              "; routed MoE Op::kMatMulId over device-prepared expert pointer tables";
          routed_decl.capability = execution::Capability{
              .op = ir::Primitive(ir::Op::kMatMulId),
              .operands = kRoutedRules,
              .device = {.min_arch = defaults_->arch, .max_arch = defaults_->arch},
              .shape = {.min_rows = 1,
                        .max_rows = static_cast<std::uint64_t>(kMaxRoutedPairs),
                        .k_multiple = static_cast<std::uint64_t>(kHadamardBlock),
                        .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
              .rung = execution::Rung::kOnChipDecode,
              .expansion = execution::Expansion::kNone,
              .row_invariant = true,
              .capturable = true,
              .priority = 0,
              .needs_tuning = false,
              .accepts = &AcceptsRouted};
          // ExLlamaV3's fused decode MoE over the whole routed expert MLP
          // (slice D2f-2). Its k-split follows the slot count, so a row's
          // summation order depends on the batch: not row-invariant, and
          // D-092 verify plans and exact continuations keep the products
          // above.
          execution::Implementation coop_canonical = *mgemm;
          execution::Implementation coop_decl = routed_decl;
          coop_decl.name = "exl3.device.moe.coop";
          coop_decl.operation = ir::Fused(ir::FusedKind::kRoutedExperts);
          coop_decl.variant +=
              "; fused decode MoE (exl3_moe_coop): rotation, gate/up, GLU, down and the slot sum "
              "for 1 to 32 tokens";
          coop_decl.capability = execution::Capability{
              .op = ir::Fused(ir::FusedKind::kRoutedExperts),
              .operands = kCoopRules,
              .device = {.min_arch = defaults_->arch, .max_arch = defaults_->arch},
              .shape = {.min_rows = 1,
                        .max_rows = static_cast<std::uint64_t>(kMoeCoopMaxTokens),
                        .k_multiple = 1,
                        .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
              .rung = execution::Rung::kOnChipDecode,
              .expansion = execution::Expansion::kNone,
              .row_invariant = false,
              .capturable = true,
              .priority = 1,
              .needs_tuning = false,
              .accepts = &AcceptsCoop};
          // The grouped prefill product (slice D2f-2b): the pairs grouped by expert,
          // each expert reconstructed once to F16 and multiplied with all its rows by
          // CUTLASS's grouped GEMM, where GroupedRouted (selected_source.h) puts it:
          // from 4 routed pairs an expert, its measured crossover against the
          // per-pair product (docs/experiments/m35-d2f2b-moe-prefill/). Its
          // arithmetic is not the per-pair product's, so it is not row-invariant:
          // D-092 verify plans and exact continuations keep the per-pair product at
          // every row count.
          execution::Implementation grouped_canonical = *mgemm;
          execution::Implementation grouped_decl = routed_decl;
          grouped_decl.name = "exl3.device.moe.matmul_id.grouped";
          grouped_decl.variant += std::format(
              "; grouped by expert on the device, reconstruct_had_batch_kernel to F16, CUTLASS "
              "{} GemmGrouped 64/128x128x32x3 sm80 F16/F32/BF16, from {} tokens and {} pairs an "
              "expert",
              LLMP_EXL3_CUTLASS_TREE, kGroupedMinRows, kGroupedPairsPerExpert);
          grouped_decl.capability->operands = kGroupedRules;
          grouped_decl.capability->shape.min_rows = kGroupedMinRows;
          grouped_decl.capability->row_invariant = false;
          grouped_decl.capability->capturable = false;
          grouped_decl.capability->priority = 2;
          grouped_decl.capability->accepts = &AcceptsGrouped;
          const std::string routed_variant = routed_decl.variant;
          canonical_.push_back(std::move(routed_canonical));
          declarations_.push_back(std::move(routed_decl));
          canonical_.push_back(std::move(grouped_canonical));
          declarations_.push_back(std::move(grouped_decl));
          // ExLlamaV3's fused prefill MoE (slice F8b, patch 0011) over the
          // same fused node from 9 tokens: expert groups read each expert's
          // trellis in place and multiply all its rows, with no
          // reconstruction. Not row-invariant (its row tiles follow each
          // expert's row count), so D-092 verify plans and exact
          // continuations keep the products above.
          // (A copy of the coop's canonical: `mgemm` is invalidated by the
          // pushes above.)
          execution::Implementation fused_canonical = coop_canonical;
          execution::Implementation fused_decl = coop_decl;
          fused_decl.name = "exl3.device.moe.fused";
          fused_decl.variant =
              routed_variant +
              "; fused prefill MoE (exl3_moe): expert groups of 8 blocks, rotation, gate/up, "
              "GLU, down and rotation an expert, 64/32/16-row tiles (mul1), slots gathered in k "
              "order" +
              std::format(
                  "; heavy-expert tier above {} rows (MCG) or {} (mul1; 0 none): "
                  "llmp_reconstruct_live_kernel to F16 (rotated basis) and CUTLASS {} GemmGrouped "
                  "64/128x128x32x3 sm80 (gate/up and down F16 into F16 slots)",
                  kMoeHeavyRowsMcg, kMoeHeavyRowsMul1, LLMP_EXL3_CUTLASS_TREE);
          fused_decl.capability->shape.min_rows = 9U;
          fused_decl.capability->shape.max_rows =
              static_cast<std::uint64_t>(kMoeFusedMaxAssignments);
          fused_decl.capability->capturable = false;
          fused_decl.capability->priority = 3;
          fused_decl.capability->accepts = &AcceptsMoeFused;
          fused_decl.capability->product_arithmetic = &MoeFusedProductArithmetic;
          canonical_.push_back(std::move(coop_canonical));
          declarations_.push_back(std::move(coop_decl));
          canonical_.push_back(std::move(fused_canonical));
          declarations_.push_back(std::move(fused_decl));
          // Dense EXL3 MXFP8 reconstruction + CUTLASS block-scaled GEMM
          // (mxfp8_recon.h): strictly gated on ProductArithmetic::kMxfp8F32
          // (D-126) and queried device capabilities (kHwFp8 | kBlockScaledMma)
          // for prefill shapes (m >= 128, k % 128 == 0, n % 128 == 0).
          const auto recon_fused = std::ranges::find(canonical_, "exl3.linear.reconstruct_fused",
                                                     &execution::Implementation::name);
          if (recon_fused != canonical_.end()) {
            execution::Implementation mxfp8_canonical = *recon_fused;
            execution::Implementation mxfp8_decl =
                declarations_[static_cast<std::size_t>(recon_fused - canonical_.begin())];
            mxfp8_decl.name = "exl3.device.linear.mxfp8";
            mxfp8_decl.operation = ir::Primitive(ir::Op::kMatMul);
            mxfp8_decl.variant = std::format(
                "reconstruct_had_mxfp8_kernel + CUTLASS {} MXFP8 E4M3 block-scaled GEMM "
                "(m >= 128, k/n multiples of 128, D-126 kMxfp8F32); default occupancy arch{} SMs{}",
                LLMP_EXL3_CUTLASS_TREE, defaults_->arch, defaults_->sms);
            mxfp8_decl.capability = execution::Capability{
                .op = ir::Primitive(ir::Op::kMatMul),
                .operands = kLinearRules,
                .device = {.needs = execution::kHwFp8 | execution::kBlockScaledMma},
                .shape = {.min_rows = 128,
                          .max_rows = static_cast<std::uint64_t>(kMaxRows),
                          .k_multiple = static_cast<std::uint64_t>(kHadamardBlock),
                          .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
                .rung = execution::Rung::kOnChipDecode,
                .expansion = execution::Expansion::kTransientWorkspace,
                .row_invariant = false,
                .capturable = false,
                .priority = 6,
                .needs_tuning = false,
                .accepts = &AcceptsDenseMxfp8,
                .product_arithmetic = +[](const execution::CapabilityQuery&) {
                  return ir::ProductArithmetic::kMxfp8F32;
                }};
            canonical_.push_back(std::move(mxfp8_canonical));
            declarations_.push_back(std::move(mxfp8_decl));

            const auto recon_fused_glu = std::ranges::find(
                canonical_, "exl3.linear.reconstruct_fused", &execution::Implementation::name);
            execution::Implementation glu_mxfp8_canonical = *recon_fused_glu;
            execution::Implementation glu_mxfp8_decl =
                declarations_[static_cast<std::size_t>(recon_fused_glu - canonical_.begin())];
            glu_mxfp8_decl.name = "exl3.device.glu_linear.mxfp8";
            glu_mxfp8_decl.operation = ir::Fused(ir::FusedKind::kGluMatMul);
            glu_mxfp8_decl.variant = std::format(
                "GluToMxfp8Kernel + reconstruct_had_mxfp8_kernel + CUTLASS {} MXFP8 E4M3 "
                "block-scaled GEMM (m >= 128, k/n multiples of 128, D-126 kMxfp8F32); default "
                "occupancy arch{} SMs{}",
                LLMP_EXL3_CUTLASS_TREE, defaults_->arch, defaults_->sms);
            glu_mxfp8_decl.capability = execution::Capability{
                .op = ir::Fused(ir::FusedKind::kGluMatMul),
                .operands = kMxfp8GluRules,
                .device = {.needs = execution::kHwFp8 | execution::kBlockScaledMma},
                .shape = {.min_rows = 128,
                          .max_rows = static_cast<std::uint64_t>(kMaxRows),
                          .k_multiple = static_cast<std::uint64_t>(kHadamardBlock),
                          .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
                .rung = execution::Rung::kOnChipDecode,
                .expansion = execution::Expansion::kTransientWorkspace,
                .row_invariant = false,
                .capturable = false,
                .priority = 0,
                .needs_tuning = false,
                .accepts = &AcceptsDenseMxfp8Glu,
                .product_arithmetic = +[](const execution::CapabilityQuery&) {
                  return ir::ProductArithmetic::kMxfp8F32;
                }};
            canonical_.push_back(std::move(glu_mxfp8_canonical));
            declarations_.push_back(std::move(glu_mxfp8_decl));
          }
          // Register packed capacity for AcceptsSibling<2/3>.
          {
            auto& devices = GenericPacked();
            const std::scoped_lock lock(devices.mutex);
            const auto same_arch =
                std::ranges::find(devices.capacities, defaults_->arch, &PackedCapacity::arch);
            if (same_arch != devices.capacities.end())
              *same_arch = *defaults_;
            else
              devices.capacities.push_back(*defaults_);
          }
          const auto add_sibling = [&](int count, std::string_view decl_name,
                                       std::span<const execution::OperandRule> rules,
                                       bool (*accepts)(const execution::CapabilityQuery&)) {
            const auto mg = std::ranges::find(canonical_, "exl3.multi_linear.mgemm",
                                              &execution::Implementation::name);
            execution::Implementation sib_canonical = *mg;
            execution::Implementation sib_decl =
                declarations_[static_cast<std::size_t>(mg - canonical_.begin())];
            sib_decl.name = std::string(decl_name);
            sib_decl.operation = ir::Fused(ir::FusedKind::kPreparedProducts);
            sib_decl.variant += std::format(
                "; column-sliced {}-sibling decode multi-GEMM (exl3_mgemm_kernel)", count);
            sib_decl.capability = execution::Capability{
                .op = ir::Fused(ir::FusedKind::kPreparedProducts),
                .operands = rules,
                .device = {.min_arch = defaults_->arch, .max_arch = defaults_->arch},
                .shape = {.min_rows = 1,
                          .max_rows = 32,
                          .k_multiple = static_cast<std::uint64_t>(kHadamardBlock),
                          .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
                .rung = execution::Rung::kOnChipDecode,
                .expansion = execution::Expansion::kNone,
                .row_invariant = true,
                .capturable = true,
                .priority = 2,
                .needs_tuning = false,
                .accepts = accepts};
            canonical_.push_back(std::move(sib_canonical));
            declarations_.push_back(std::move(sib_decl));
          };
          add_sibling(2, "exl3.device.sibling2_linear.mgemm", kSibling2Rules, &AcceptsSibling<2>);
          add_sibling(3, "exl3.device.sibling3_linear.mgemm", kSibling3Rules, &AcceptsSibling<3>);
          const auto add_mxfp8_sibling = [&](int count, std::string_view decl_name,
                                             std::span<const execution::OperandRule> rules,
                                             bool (*accepts)(const execution::CapabilityQuery&)) {
            const auto mg = std::ranges::find(canonical_, "exl3.multi_linear.mgemm",
                                              &execution::Implementation::name);
            execution::Implementation sib_canonical = *mg;
            execution::Implementation sib_decl =
                declarations_[static_cast<std::size_t>(mg - canonical_.begin())];
            sib_decl.name = std::string(decl_name);
            sib_decl.operation = ir::Fused(ir::FusedKind::kPreparedProducts);
            sib_decl.variant = std::format(
                "reconstruct_had_mxfp8_kernel + CUTLASS {} MXFP8 E4M3 {}-sibling shared-input "
                "block-scaled GEMM (m >= 128, k/n multiples of 128, D-126 kMxfp8F32); default "
                "occupancy arch{} SMs{}",
                LLMP_EXL3_CUTLASS_TREE, count, defaults_->arch, defaults_->sms);
            sib_decl.capability = execution::Capability{
                .op = ir::Fused(ir::FusedKind::kPreparedProducts),
                .operands = rules,
                .device = {.needs = execution::kHwFp8 | execution::kBlockScaledMma},
                .shape = {.min_rows = 128,
                          .max_rows = static_cast<std::uint64_t>(kMaxRows),
                          .k_multiple = static_cast<std::uint64_t>(kHadamardBlock),
                          .n_multiple = static_cast<std::uint64_t>(kHadamardBlock)},
                .rung = execution::Rung::kOnChipDecode,
                .expansion = execution::Expansion::kTransientWorkspace,
                .row_invariant = false,
                .capturable = false,
                .priority = 6,
                .needs_tuning = false,
                .accepts = accepts,
                .product_arithmetic = +[](const execution::CapabilityQuery&) {
                  return ir::ProductArithmetic::kMxfp8F32;
                }};
            canonical_.push_back(std::move(sib_canonical));
            declarations_.push_back(std::move(sib_decl));
          };
          add_mxfp8_sibling(2, "exl3.device.sibling2_linear.mxfp8", kMxfp8Sibling2Rules,
                            &AcceptsDenseMxfp8Sibling<2>);
          add_mxfp8_sibling(3, "exl3.device.sibling3_linear.mxfp8", kMxfp8Sibling3Rules,
                            &AcceptsDenseMxfp8Sibling<3>);
          add_mxfp8_sibling(4, "exl3.device.sibling4_linear.mxfp8", kMxfp8Sibling4Rules,
                            &AcceptsDenseMxfp8Sibling<4>);
        }
      }
    }
    // The 32/48/64-row tiles (ExLlamaV3 v1.6.6 shapes 5 to 7) as companions
    // of the packed GEMM and multi-GEMM: past 16 rows a tile shares each
    // decoded weight fragment across its rows: 0.46x (GEMM) and 0.47x
    // (multi-GEMM) the 16-row passes' time on the GB10, over every compiled
    // rate (slice D2, docs/experiments/m35-d2-exllamav3/).
    // Their grid follows the row count, so a row's summation order does too:
    // they are not row-invariant, and D-092 verify plans keep the plain
    // declarations, whose plan is the same for every row count. The packed
    // GEMM's run to the device's largest crossover (below), the multi-GEMM's
    // to 144 rows.
    if (generic_ && defaults_) {
      const auto count = declarations_.size();
      for (std::size_t i = 0; i < count; ++i) {
        // The routed declarations (matmul_id, the fused MoE) share the
        // multi-GEMM's canonical, but their launches take no row tiles: a
        // companion there would run the same launch, declared row-dependent.
        if ((canonical_[i].name != "exl3.linear.gemm" &&
             canonical_[i].name != "exl3.multi_linear.mgemm") ||
            declarations_[i].operation == ir::Primitive(ir::Op::kMatMulId) ||
            declarations_[i].operation == ir::Fused(ir::FusedKind::kRoutedExperts) ||
            declarations_[i].name.contains(".sibling"))
          continue;
        auto companion = declarations_[i];
        companion.name += ".row_tiles";
        companion.variant += "; 32/48/64-row tiles past 16 rows, grid by row count";
        if (companion.capability) {
          companion.capability->row_invariant = false;
          companion.capability->shape.min_rows = 17;
          // The packed GEMM's to the device's largest crossover, where DevThresh
          // timed them against the reconstructions; the multi-GEMM's (no
          // reconstruction alternative) to D2's measured 144.
          companion.capability->shape.max_rows =
              declarations_[i].name.ends_with(".multi_linear.mgemm")
                  ? 144U
                  : static_cast<std::uint64_t>(DeviceCrossoverMost(defaults_->arch) - 1);
          companion.capability->priority = 3;
        }
        canonical_.push_back(canonical_[i]);
        declarations_.push_back(std::move(companion));
      }
    }
    // A source F32 product retains its original operand and performs the
    // native EXL3 input rounding in its own accounted scratch. The explicit
    // trellis_products rewrite can share that conversion across products; these
    // companions remain meaningful complete own alternatives without it.
    const auto native_count = declarations_.size();
    canonical_.reserve(native_count * 2);
    declarations_.reserve(native_count * 2);
    for (std::size_t i = 0; i < native_count; ++i) {
      const bool is_routed = declarations_[i].name.ends_with(".moe.matmul_id") ||
                             declarations_[i].name.ends_with(".moe.matmul_id.grouped");
      if ((!canonical_[i].name.starts_with("exl3.linear.") && !is_routed) ||
          declarations_[i].operation == ir::Fused(ir::FusedKind::kGluMatMul))
        continue;
      auto companion = declarations_[i];
      companion.name += ".f32_input";
      if (declarations_[i].name.ends_with(".linear.mxfp8")) {
        companion.variant += "; original packed F32 input; direct F32 -> MXFP8 E4M3 quantization";
      } else {
        companion.variant += std::format(
            "; original packed F32 input; mandatory RN F16 scratch conversion; converter {}",
            InputConversionSourceIdentity());
      }
      if (companion.capability) {
        const bool is_grouped = declarations_[i].name.ends_with(".moe.matmul_id.grouped");
        companion.capability->operands =
            is_grouped  ? std::span<const execution::OperandRule>(kF32GroupedRules)
            : is_routed ? std::span<const execution::OperandRule>(kF32RoutedRules)
                        : std::span<const execution::OperandRule>(kF32LinearRules);
        // The conversion is one more kernel on the owned stream: the companion
        // captures where its product does (inherited from declarations_[i]).
      }
      canonical_.push_back(canonical_[i]);
      declarations_.push_back(std::move(companion));
    }
    base::Sha256 hash;
    hash.Update("llmp-exl3-selected-v1;exact-caches-and-device-capacity;deferred-bind-resources");
    for (const auto& impl : declarations_) {
      const auto id = execution::IdentityOf(impl);
      hash.Update(std::as_bytes(std::span(id)));
    }
    identity_ = hash.Finish();
  }
  std::vector<execution::Implementation> Implementations() const override { return declarations_; }
  std::string_view Name(std::string_view native) const {
    const auto at = std::ranges::find(canonical_, native, &execution::Implementation::name);
    return at == canonical_.end()
               ? std::string_view{}
               : declarations_[static_cast<std::size_t>(at - canonical_.begin())].name;
  }
  std::vector<execution::TunedShape> Tuning(std::uint32_t arch) const override {
    if ((defaults_ && arch != defaults_->arch) || (capacity_ && arch != capacity_->arch)) return {};
    const bool pinned_device =
        (!defaults_ || defaults_->sms == kTunedSms) && (!capacity_ || capacity_->sms == kTunedSms);
    int sms = kTunedSms;
    if (defaults_) {
      sms = defaults_->sms;
    } else if (capacity_) {
      sms = capacity_->sms;
    }
    auto result =
        pinned_device ? ReconstructionTuning(arch, sms) : std::vector<execution::TunedShape>{};
    for (auto& fact : result) fact.implementation = Name(fact.implementation);
    // A declaration this source dropped (the generic unfused reconstruction
    // where the device's crossover has no unfused range) keeps no facts.
    std::erase_if(result,
                  [](const execution::TunedShape& fact) { return fact.implementation.empty(); });
    if (generic_ || !MeasuredTuningDevice(arch, sms)) return result;
    // Physical problems present in the authenticated caches, not model dispatch.
    constexpr std::array shapes{std::pair{896, 896}, std::pair{896, 128}, std::pair{896, 4864},
                                std::pair{4864, 896}, std::pair{896, 151936}};
    const auto add = [&](std::string_view implementation, int rows, int k, int n, Output output,
                         int bits) {
      const execution::TunedShape fact{.implementation = Name(implementation),
                                       .rows = static_cast<unsigned>(rows),
                                       .k = static_cast<unsigned>(k),
                                       .n = static_cast<unsigned>(n),
                                       .output_encoding = output == Output::kF32
                                                              ? format::Encoding::kF32
                                                              : format::Encoding::kF16,
                                       .weight_bits = static_cast<std::uint8_t>(bits),
                                       .weight_codebook = format::Codebook::kMcg};
      if (!std::ranges::contains(result, fact)) result.push_back(fact);
    };
    for (const auto [k, n] : shapes) {
      for (int rows = 1; rows <= 144; ++rows) {
        for (const auto output : {Output::kF16, Output::kF32}) {
          for (const int bits : {4, 5, 6, 8}) {
            if (FrozenGemmPlan(llmp::format::Codebook::kMcg, cache_, arch, sms, rows, k, n, bits,
                               output))
              add("exl3.linear.gemm", rows, k, n, output, bits);
            if (rows <= 32 && FrozenMultiGemmPlan(llmp::format::Codebook::kMcg, cache_, arch, sms,
                                                  rows, k, n, bits, output))
              add("exl3.multi_linear.mgemm", rows, k, n, output, bits);
          }
          if (Optimized(cache_) && capacity_ && rows <= 8 &&
              Gemv(format::Codebook::kMcg, rows, k, n, 4, output))
            add("exl3.linear.gemv", rows, k, n, output, 4);
        }
      }
    }
    const auto original_count = result.size();
    for (std::size_t i = 0; i < original_count; ++i) {
      const auto name = std::string(result[i].implementation) + ".f32_input";
      const auto companion =
          std::ranges::find(declarations_, name, &execution::Implementation::name);
      if (companion == declarations_.end()) continue;
      auto fact = result[i];
      fact.implementation = companion->name;
      result.push_back(fact);
    }
    return result;
  }
  bool Owns(std::string_view name) const override {
    return std::ranges::contains(declarations_, name, &execution::Implementation::name);
  }
  std::optional<GemvPlan> Gemv(format::Codebook codebook, int rows, int k, int n, int bits,
                               Output output) const {
    if (!capacity_) return {};
    auto plan = GemvPlanAt(*capacity_, codebook, rows, k, n, bits, output);
    if (plan && device_gemv_declines_ &&
        DeviceDeclinesGemv(capacity_->arch, bits, rows, k, n, *plan)) {
      return std::nullopt;
    }
    return plan;
  }
  std::uint64_t persistent_bytes() const override { return kPersistent; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& implementation, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto selected =
        std::ranges::find(declarations_, implementation.name, &execution::Implementation::name);
    if (selected == declarations_.end() ||
        execution::IdentityOf(*selected) != execution::IdentityOf(implementation))
      return Reject("foreign or changed selected EXL3 declaration");
    const auto index = static_cast<std::size_t>(selected - declarations_.begin());
    const auto& name = canonical_[index].name;
    const auto make = [&](Kind kind) {
      auto call = std::make_unique<Call>(this, kind, &canonical_[index],
                                         execution::IdentityOf(implementation));
      call->l2_cache_bytes = l2_cache_bytes_;
      return call;
    };
    if (selected->operation == ir::Primitive(ir::Op::kMatMulId)) {
      const bool grouped = implementation.name.contains(".grouped");
      return Routed(node, inputs, outputs, implementation.name.ends_with(".f32_input"),
                    make(grouped ? Kind::kGrouped : Kind::kRouted));
    }
    if (selected->operation == ir::Fused(ir::FusedKind::kRoutedExperts)) {
      return Coop(
          node, inputs, outputs,
          make(implementation.name.ends_with(".moe.fused") ? Kind::kMoeFused : Kind::kCoop));
    }
    if (selected->operation == ir::Fused(ir::FusedKind::kGluMatMul)) {
      return DenseMxfp8Glu(node, inputs, outputs, make(Kind::kDenseMxfp8Glu));
    }
    if (name == "exl3.multi_linear.mgemm") {
      if (implementation.name.ends_with(".mxfp8")) {
        return DenseMxfp8Sibling(node, inputs, outputs, make(Kind::kDenseMxfp8Sibling));
      }
      if (implementation.name.contains(".sibling")) {
        return Sibling(node, inputs, outputs, make(Kind::kSibling));
      }
      auto multi = make(Kind::kMulti);
      multi->row_tiles = implementation.name.contains(".row_tiles");
      return Pair(node, inputs, outputs, std::move(multi));
    }
    if (node.nout != 1 || outputs.size() != 1 || inputs.size() != 2)
      return Reject("EXL3 selected operation has an unsupported identity or arity");
    const auto& out = outputs[0];
    const bool bias = name == "exl3.bias_add";
    if (bias) {
      if (node.key != ir::Primitive(ir::Op::kAdd) || !Dense(inputs[0], format::Encoding::kF16) ||
          !Dense(inputs[1], format::Encoding::kF16) || !Dense(out, format::Encoding::kF16) ||
          inputs[0].desc.shape().ne != out.desc.shape().ne ||
          inputs[1].desc.ne(0) != out.desc.ne(0) || inputs[1].desc.ne(1) != 1 ||
          out.desc.ne(0) > kMaxDimension || out.desc.ne(1) > kMaxRows)
        return Reject("EXL3 bias requires contiguous F16 rows and one matching bias row");
      auto call = make(Kind::kBias);
      call->rows = static_cast<int>(out.desc.ne(1));
      call->n = static_cast<int>(out.desc.ne(0));
      call->x = inputs[0].tensor;
      call->bias = inputs[1].tensor;
      call->y = out.tensor;
      return call;
    }
    const auto& w = inputs[0];
    const auto& x = inputs[1];
    const bool convert_input = implementation.name.ends_with(".f32_input");
    const std::uint64_t batch = w.desc.ne(2);
    const bool dense_x_ok = static_cast<bool>(x.tensor) && x.parts.empty() &&
                            x.desc.format.encoding ==
                                (convert_input ? format::Encoding::kF32 : format::Encoding::kF16) &&
                            x.desc.format.layout == format::Layout::kDense &&
                            ir::IsContiguous(x.desc) && x.desc.ne(2) == batch && x.desc.ne(3) == 1;
    const bool dense_out_ok = static_cast<bool>(out.tensor) && out.parts.empty() &&
                              (out.desc.format.encoding == format::Encoding::kF16 ||
                               out.desc.format.encoding == format::Encoding::kF32) &&
                              out.desc.format.layout == format::Layout::kDense &&
                              ir::IsContiguous(out.desc) && out.desc.ne(2) == batch &&
                              out.desc.ne(3) == 1;
    if (node.key != ir::Primitive(ir::Op::kMatMul) || !dense_x_ok || !dense_out_ok ||
        w.desc.format.encoding != format::Encoding::kExl3Trellis ||
        w.desc.format.layout != format::Layout::kExl3Tiles || batch < 1 || w.desc.ne(3) != 1 ||
        !RateCompiled(w.desc.format.params.codebook, w.desc.format.params.k_bits,
                      w.desc.format.params.half_bit) ||
        w.desc.ne(0) != x.desc.ne(0) || w.desc.ne(1) != out.desc.ne(0) ||
        x.desc.ne(1) != out.desc.ne(1) || x.desc.ne(1) > kMaxRows || w.desc.ne(0) > kMaxDimension ||
        w.desc.ne(1) > kMaxDimension)
      return Reject("EXL3 product's logical format or physical shape is unsupported");
    const auto pp = node.Params<ir::ProductParams>();
    const bool is_dense_mxfp8 = implementation.name.contains(".linear.mxfp8");
    if (is_dense_mxfp8) {
      if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
          pp.arithmetic != ir::ProductArithmetic::kMxfp8F32 ||
          pp.reserved != decltype(pp.reserved){} ||
          pp.arithmetic_reserved != decltype(pp.arithmetic_reserved){}) {
        return Reject("EXL3 dense MXFP8 product requires ProductArithmetic::kMxfp8F32");
      }
      if (!defaults_ || !CompiledForDevice(defaults_->arch) ||
          !DenseMxfp8Supported(execution::FeaturesForArch(defaults_->arch), defaults_->arch)) {
        return Reject(
            "EXL3 dense MXFP8 requires hardware FP8, block-scaled MMA, and a compatible compiled "
            "kernel image");
      }
      if (x.desc.ne(1) < 128U || (w.desc.ne(0) % kHadamardBlock) != 0 ||
          (w.desc.ne(1) % kHadamardBlock) != 0) {
        return Reject("EXL3 dense MXFP8 requires m >= 128 and 128-aligned k, n");
      }
    } else if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
               pp.arithmetic != ir::ProductArithmetic::kImplementation ||
               pp.reserved != decltype(pp.reserved){} ||
               pp.arithmetic_reserved != decltype(pp.arithmetic_reserved){}) {
      return Reject("EXL3 product requires its native accumulation and no hint");
    }
    Kind kind = Kind::kFused;
    if (is_dense_mxfp8) {
      kind = Kind::kDenseMxfp8;
    } else if (name == "exl3.linear.gemv") {
      kind = Kind::kGemv;
    } else if (name == "exl3.linear.gemm") {
      kind = Kind::kGemm;
    } else if (name == "exl3.linear.reconstruct") {
      kind = Kind::kReconstruct;
    }
    auto call = make(kind);
    call->convert_input = convert_input;
    call->row_tiles = implementation.name.contains(".row_tiles");
    call->rows = static_cast<int>(x.desc.ne(1));
    call->k = static_cast<int>(w.desc.ne(0));
    call->n = static_cast<int>(w.desc.ne(1));
    call->bits = w.desc.format.params.k_bits;
    call->codebook = w.desc.format.params.codebook;
    call->half_bit = w.desc.format.params.half_bit;
    call->output = out.desc.format.encoding == format::Encoding::kF32 ? Output::kF32 : Output::kF16;
    call->x = x.tensor;
    call->y = out.tensor;
    if (batch > 1) {
      if (kind != Kind::kGemv && kind != Kind::kGemm &&
          (!generic_ || kind != Kind::kFused || call->n > kReconstructSliceColumns))
        return Reject("3D batched EXL3 reconstruction requires whole matrices and generic tuning");
      call->batch_count = static_cast<int>(batch);
      call->batch_x_stride = x.desc.nb[2];
      call->batch_y_stride = out.desc.nb[2];
      const auto rparts = RoutedPhysicalParts(w);
      if (!rparts) return std::unexpected(rparts.error());
      call->parts = rparts->tensors;
      call->part_pitches = rparts->pitches;
      constexpr std::array roles{format::PartRole::kCodes, format::PartRole::kInputSigns,
                                 format::PartRole::kOutputSigns};
      for (std::size_t p = 0; p < 3; ++p) {
        const auto found = std::ranges::find(w.parts, roles[p], &SelectedPart::role);
        if (found != w.parts.end() && !found->slice_addresses.empty()) {
          if (found->slice_addresses.size() != batch)
            return Reject("3D batched EXL3 MatMul slice_addresses size mismatch");
          call->batch_slice_addrs[p] = found->slice_addresses;
          if (p == 0 && !found->slice_k2.empty()) {
            if (found->slice_k2.size() != batch)
              return Reject("3D batched EXL3 MatMul slice_k2 size mismatch");
            call->batch_slice_k2 = found->slice_k2;
          }
        }
      }
    } else {
      const auto parts = PhysicalParts(w);
      if (!parts) return std::unexpected(parts.error());
      call->parts = *parts;
    }
    if (kind == Kind::kDenseMxfp8) {
      if (!defaults_) return Reject("EXL3 dense MXFP8 requires device defaults");
      call->x_prequantized = IsPrequantizedMxfp8(x.tensor, call->rows, call->k);
      call->mxfp8_ws_bytes =
          DenseMxfp8WorkspaceBytes(call->rows, call->n, call->k, call->output, defaults_->sms);
      return call;
    }
    if (kind == Kind::kGemv) {
      if (!GemvRateCompiled(call->codebook, call->bits, call->half_bit))
        return Reject("the EXL3 GEMV does not support this rate");
      std::optional<GemvPlan> plan;
      if (generic_ && capacity_) {
        const auto* const rate =
            std::ranges::find(kGemvVariants, Variant{call->bits, call->codebook, call->half_bit});
        if (rate != kGemvVariants.end() && call->rows >= 1 && call->rows <= kGemvMaxRows) {
          const auto& counts =
              capacity_->blocks[static_cast<std::size_t>(rate - kGemvVariants.begin())]
                               [call->output == Output::kF32 ? 1 : 0][call->rows == 1 ? 0 : 1];
          plan = DeviceGemvPlan(capacity_->arch, call->codebook, call->rows, call->k, call->n,
                                call->bits, counts[0], counts[1], call->half_bit);
          if (!plan) {
            const TunedGemvKey key{.arch = capacity_->arch,
                                   .codebook = call->codebook,
                                   .rows = call->rows,
                                   .k = call->k,
                                   .n = call->n,
                                   .bits = call->bits,
                                   .half_bit = call->half_bit};
            auto& devices = GenericGemv();
            const std::scoped_lock lock(devices.mutex);
            if (std::ranges::contains(devices.tuned_admitted, key)) {
              plan = DeviceGemvPlan(capacity_->arch, call->codebook, call->rows, call->k, call->n,
                                    call->bits, counts[0], counts[1], call->half_bit, true);
              call->gemv_tuned = plan.has_value();
            }
          }
          call->gemv_device_arch = capacity_->arch;
        }
      } else {
        plan = Gemv(call->codebook, call->rows, call->k, call->n, call->bits, call->output);
      }
      if (!plan) return Reject("the frozen O profile does not select this GEMV");
      call->gemv = *plan;
    } else if (kind == Kind::kGemm) {
      std::uint32_t arch = 121U;  // no device facts: the planning device
      if (defaults_) {
        arch = defaults_->arch;
      } else if (capacity_) {
        arch = capacity_->arch;
      }
      int sms = 48;
      if (defaults_) {
        sms = defaults_->sms;
      } else if (capacity_) {
        sms = capacity_->sms;
      }
      std::expected<GemmPlan, std::string> plan = std::unexpected("no measured GEMM pin");
      if (generic_) {
        if (!defaults_) return Reject("generic EXL3 GEMM requires device defaults");
        plan = DefaultGemmPlan(call->codebook, *defaults_, call->rows, call->k, call->n, call->bits,
                               call->output, false, call->half_bit, call->row_tiles);
      } else {
        plan = FrozenGemmPlan(call->codebook, cache_, arch, sms, call->rows, call->k, call->n,
                              call->bits, call->output, call->half_bit);
      }
      if (!plan && defaults_)
        plan = DefaultGemmPlan(call->codebook, *defaults_, call->rows, call->k, call->n, call->bits,
                               call->output, false, call->half_bit, call->row_tiles);
      if (!defaults_ && UpstreamPath(call->rows) != LinearPath::kPacked)
        return Reject("EXL3 packed product is outside the approved reference routing");
      if (!plan) return Reject(plan.error());
      call->plan = *plan;
      call->packed_defaults = defaults_ ? &*defaults_ : nullptr;
    } else {
      const auto expected =
          kind == Kind::kFused ? LinearPath::kReconstructFused : LinearPath::kReconstruct;
      std::uint32_t path_arch = 0U;
      if (defaults_) {
        path_arch = defaults_->arch;
      } else if (capacity_) {
        path_arch = capacity_->arch;
      }
      // The generic source's path for the weight's own size (DeviceCrossover).
      const LinearPath declared =
          DevicePath(path_arch, call->rows, static_cast<std::uint64_t>(call->k),
                     static_cast<std::uint64_t>(call->n));
      if ((generic_ ? declared : UpstreamPath(call->rows)) != expected)
        return Reject(
            "EXL3 selected reconstruction path disagrees with the approved row threshold");
      if (!generic_) {
        if ((defaults_ && !MeasuredTuningDevice(defaults_->arch, defaults_->sms)) ||
            (capacity_ && !MeasuredTuningDevice(capacity_->arch, capacity_->sms)))
          return Reject("reconstruction requires the measured device; use the packed default");
        auto algorithms =
            ReconstructionPins(call->codebook, call->rows, call->k, call->n, call->output);
        if (!algorithms) return Reject(algorithms.error());
        call->algorithms = std::move(*algorithms);
      } else {
        std::uint32_t dev_arch = 0U;
        int dev_sms = 0;
        if (defaults_) {
          dev_arch = defaults_->arch;
          dev_sms = defaults_->sms;
        } else if (capacity_) {
          dev_arch = capacity_->arch;
          dev_sms = capacity_->sms;
        }
        if (dev_arch == 0U)
          return Reject("generic EXL3 reconstruction requires a queried device architecture");
        if (auto pinned = ReconstructionAlgorithms(call->codebook, dev_arch, dev_sms, call->rows,
                                                   call->k, call->n, call->output);
            batch == 1 && pinned) {
          call->algorithms = std::move(*pinned);
        } else {
          for (const int columns : ReconstructSlices(call->n)) {
            call->algorithms.push_back(LtAlgorithm{.config = {},
                                                   .m = call->rows,
                                                   .k = call->k,
                                                   .n = columns,
                                                   .ldc = call->n,
                                                   .output = call->output});
          }
        }
      }
    }
    return call;
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    if (persistent.bytes != kPersistent || persistent.base == 0 || persistent.base % 256 != 0 ||
        persistent.base + persistent.bytes < persistent.base)
      return Reject("EXL3 persistent locks lack their declared aligned workspace");
    const auto facts = providers::QueryDeviceFacts(device);
    std::uint32_t arch = 121U;  // no device facts: the planning device
    if (defaults_) {
      arch = defaults_->arch;
    } else if (capacity_) {
      arch = capacity_->arch;
    }
    int sms = 48;
    if (defaults_) {
      sms = defaults_->sms;
    } else if (capacity_) {
      sms = capacity_->sms;
    }
    if (!facts || facts->architecture != arch * 10)
      return Reject("EXL3 source device differs from its queried architecture");
    if (defaults_) {
      const auto actual = QueryPackedCapacity(device);
      if (!actual || *actual != *defaults_) return Reject("EXL3 packed occupancy facts changed");
    }
    if (capacity_) {
      const auto actual = QueryGemvCapacity(device);
      if (!actual || *actual != *capacity_) return Reject("EXL3 GEMV occupancy facts changed");
    }
    auto native = execution.Submission(stream);
    if (!native) return Reject(native.error().detail);
    return std::make_unique<Runtime>(this, *native, device, execution, stream, persistent.base,
                                     sms);
  }

 private:
  std::expected<std::unique_ptr<SelectedCall>, Failure> Routed(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, bool convert_input,
      std::unique_ptr<Call> call) const {
    if (node.key != ir::Primitive(ir::Op::kMatMulId) || node.nsrc != 3 || node.nout != 1 ||
        inputs.size() != 3 || outputs.size() != 1 || !defaults_)
      return Reject("routed EXL3 product requires three inputs, one output and device defaults");
    const auto pp = node.Params<ir::ProductParams>();
    if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
        pp.arithmetic != ir::ProductArithmetic::kImplementation ||
        pp.reserved != decltype(pp.reserved){} ||
        pp.arithmetic_reserved != decltype(pp.arithmetic_reserved){})
      return Reject("routed EXL3 product requires its native accumulation and no hint");
    const auto& w = inputs[0];
    const auto& x = inputs[1];
    const auto& ids = inputs[2];
    const auto& out = outputs[0];
    const auto x_enc = convert_input ? format::Encoding::kF32 : format::Encoding::kF16;
    const bool is_grouped = call->kind == Kind::kGrouped;
    const auto out_enc = out.desc.format.encoding;
    const bool valid_out = out_enc == format::Encoding::kF16 || out_enc == format::Encoding::kF32 ||
                           (is_grouped && out_enc == format::Encoding::kBF16);
    if (!x.tensor || !x.parts.empty() || x.desc.format.encoding != x_enc ||
        x.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(x.desc) ||
        x.desc.ne(3) != 1 || !ids.tensor || !ids.parts.empty() ||
        ids.desc.format.encoding != format::Encoding::kI32 ||
        ids.desc.format.layout != format::Layout::kDense || ids.desc.ne(2) != 1 ||
        ids.desc.ne(3) != 1 || !out.tensor || !out.parts.empty() || !valid_out ||
        out.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(out.desc) ||
        out.desc.ne(3) != 1 || w.desc.format.encoding != format::Encoding::kExl3Trellis ||
        w.desc.format.layout != format::Layout::kExl3Tiles || w.desc.is_view() ||
        w.desc.view_offset != 0 || !format::Validate(w.desc.format) || w.desc.ne(3) != 1 ||
        !RateCompiled(w.desc.format.params.codebook, w.desc.format.params.k_bits,
                      w.desc.format.params.half_bit))
      return Reject("routed EXL3 product has an unsupported encoding or layout");
    const std::uint64_t k = w.desc.ne(0);
    const std::uint64_t n = w.desc.ne(1);
    const std::uint64_t experts = w.desc.ne(2);
    const std::uint64_t used = ids.desc.ne(0);
    const std::uint64_t tokens = ids.desc.ne(1);
    std::uint64_t pairs = 0;
    if (__builtin_mul_overflow(used, tokens, &pairs) || k < kHadamardBlock || n < kHadamardBlock ||
        k > kMaxDimension || n > kMaxDimension || k % kHadamardBlock != 0 ||
        n % kHadamardBlock != 0 || experts < 1 ||
        experts > static_cast<std::uint64_t>(kMaxRoutedExperts) || used < 1 || tokens < 1 ||
        pairs > static_cast<std::uint64_t>(kMaxRoutedPairs) || x.desc.ne(0) != k ||
        (x.desc.ne(1) != 1 && x.desc.ne(1) != used) || x.desc.ne(2) != tokens ||
        out.desc.ne(0) != n || out.desc.ne(1) != used || out.desc.ne(2) != tokens ||
        pairs * std::max(k, n) > static_cast<std::uint64_t>(INT32_MAX))
      return Reject("routed EXL3 product dimensions are out of bounds or mismatched");
    const auto idsf = ids.tensor.facts();
    if (ids.desc.nb[0] != sizeof(std::int32_t) || idsf.nb[0] != sizeof(std::int32_t) ||
        ids.desc.view_offset % sizeof(std::int32_t) != 0 ||
        (tokens > 1 &&
         (ids.desc.nb[1] < used * sizeof(std::int32_t) ||
          ids.desc.nb[1] % sizeof(std::int32_t) != 0 ||
          ids.desc.nb[1] / sizeof(std::int32_t) > INT32_MAX || idsf.nb[1] != ids.desc.nb[1])))
      return Reject("routed EXL3 IDs have an invalid pitch");
    const auto parts = RoutedPhysicalParts(w);
    if (!parts) return std::unexpected(parts.error());
    for (const auto& sp : w.parts) {
      if (!sp.slice_addresses.empty()) {
        return Reject("EXL3 Routed()/Grouped() does not support heterogeneous mixed-K2 experts");
      }
    }
    call->convert_input = convert_input;
    call->parts = parts->tensors;
    call->part_pitches = parts->pitches;
    call->x = x.tensor;
    call->ids = ids.tensor;
    call->y = out.tensor;
    call->k = static_cast<int>(k);
    call->n = static_cast<int>(n);
    call->experts = static_cast<int>(experts);
    call->used = static_cast<int>(used);
    call->tokens = static_cast<int>(tokens);
    call->x_lanes = static_cast<int>(x.desc.ne(1));
    call->rows = static_cast<int>(pairs);
    call->ids_stride = tokens > 1 ? ids.desc.nb[1] : used * sizeof(std::int32_t);
    call->bits = w.desc.format.params.k_bits;
    call->codebook = w.desc.format.params.codebook;
    call->half_bit = w.desc.format.params.half_bit;
    call->output = out_enc == format::Encoding::kF16 ? Output::kF16 : Output::kF32;
    if (out_enc == format::Encoding::kBF16) {
      call->grouped_output = grouped::OutputType::kBF16;
    } else if (out_enc == format::Encoding::kF16) {
      call->grouped_output = grouped::OutputType::kF16;
    } else {
      call->grouped_output = grouped::OutputType::kF32;
    }
    if (!is_grouped) {
      auto plan = DefaultMultiGemmPlan(call->codebook, *defaults_, 1, call->k, call->n, call->bits,
                                       call->output, call->half_bit);
      if (!plan) return Reject(plan.error());
      plan->concurrency = std::min(plan->concurrency, static_cast<int>(pairs));
      call->multi_plan = *plan;
    }
    return call;
  }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Coop(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, std::unique_ptr<Call> call) const {
    if (node.key != ir::Fused(ir::FusedKind::kRoutedExperts) || node.nsrc < 6 || node.nsrc > 11 ||
        inputs.size() != node.nsrc || outputs.size() != 1 || !defaults_)
      return Reject("the fused EXL3 MoE requires six to eleven inputs, one output and defaults");
    const bool prefill = call->kind == Kind::kMoeFused;
    const auto params = node.Params<ir::MoeExpertsParams>();
    const bool fp8_prefill = params.glu.arithmetic == ir::ProductArithmetic::kMxfp8F32;
    if (params.glu.arithmetic != ir::ProductArithmetic::kImplementation && !fp8_prefill) {
      return Reject("the fused EXL3 MoE supports only native or kMxfp8F32 arithmetic");
    }
    if (fp8_prefill &&
        (!prefill || (execution::FeaturesForArch(defaults_->arch) & execution::kHwFp8) == 0U ||
         !Fp8PromptMoeCompiledForDevice(defaults_->arch))) {
      return Reject(
          "EXL3 FP8 prefill MoE requires fused prefill, hardware FP8 support, and an sm_89+ "
          "compiled kernel image");
    }
    const int activation = CoopActivation(params.glu);
    if (activation < 0)
      return Reject("the fused EXL3 MoE has SiLU, tanh GELU and swiglu_oai GLUs only");
    const auto trellis = [](const SelectedOperand& w) {
      return w.desc.format.encoding == format::Encoding::kExl3Trellis &&
             w.desc.format.layout == format::Layout::kExl3Tiles && !w.desc.is_view() &&
             w.desc.view_offset == 0 && format::Validate(w.desc.format) && w.desc.ne(3) == 1 &&
             RateCompiled(w.desc.format.params.codebook, w.desc.format.params.k_bits,
                          w.desc.format.params.half_bit);
    };
    const auto dense = [](const SelectedOperand& o, format::Encoding encoding) {
      return static_cast<bool>(o.tensor) && o.parts.empty() && o.desc.format.encoding == encoding &&
             o.desc.format.layout == format::Layout::kDense && o.desc.ne(2) == 1 &&
             o.desc.ne(3) == 1;
    };
    const auto& gate = inputs[0];
    const auto& up = inputs[1];
    const auto& down = inputs[2];
    const auto& x = inputs[3];
    const auto& ids = inputs[4];
    const auto& weights = inputs[5];
    const auto& out = outputs[0];
    const bool f32 = x.desc.format.encoding == format::Encoding::kF32;
    if (!trellis(gate) || !trellis(up) || !trellis(down) ||
        gate.desc.format.params.codebook != up.desc.format.params.codebook ||
        gate.desc.format.params.codebook != down.desc.format.params.codebook ||
        (prefill && (gate.desc.format.params.k_bits != up.desc.format.params.k_bits ||
                     gate.desc.format.params.half_bit != up.desc.format.params.half_bit)) ||
        !dense(x, f32 ? format::Encoding::kF32 : format::Encoding::kF16) ||
        !ir::IsContiguous(x.desc) || !dense(ids, format::Encoding::kI32) ||
        !dense(weights, format::Encoding::kF32) || !dense(out, format::Encoding::kF32) ||
        !ir::IsContiguous(out.desc))
      return Reject("the fused EXL3 MoE has an unsupported encoding or layout");
    const std::uint64_t width = gate.desc.ne(0);
    const std::uint64_t hidden = gate.desc.ne(1);
    const std::uint64_t experts = gate.desc.ne(2);
    const std::uint64_t logical_width = x.desc.ne(0);
    const std::uint64_t logical_hidden = params.hidden;
    const std::uint64_t used = ids.desc.ne(0);
    const std::uint64_t tokens = ids.desc.ne(1);
    const auto side = [](std::uint64_t v) {
      return v >= static_cast<std::uint64_t>(kHadamardBlock) &&
             v <= static_cast<std::uint64_t>(kMaxDimension) && v % kHadamardBlock == 0;
    };
    if (!side(width) || !side(hidden) || logical_width < 1 || logical_width > width ||
        (!prefill && logical_width % 4U != 0U) || logical_hidden < 1 || logical_hidden > hidden ||
        experts < 1 || experts > static_cast<std::uint64_t>(kMaxRoutedExperts) ||
        up.desc.ne(0) != width || up.desc.ne(1) != hidden || up.desc.ne(2) != experts ||
        down.desc.ne(0) != hidden || down.desc.ne(1) != width || down.desc.ne(2) != experts ||
        used < 1 || tokens < 1 ||
        (!prefill && (tokens > static_cast<std::uint64_t>(kMoeCoopMaxTokens) ||
                      used * tokens > static_cast<std::uint64_t>(kMoeCoopMaxSlots))) ||
        (prefill &&
         ((tokens <= static_cast<std::uint64_t>(kMoeCoopMaxTokens) &&
           used * tokens <= static_cast<std::uint64_t>(kMoeCoopMaxSlots)) ||
          used > 32 || used * tokens > static_cast<std::uint64_t>(kMoeFusedMaxAssignments))) ||
        x.desc.ne(1) != tokens || weights.desc.ne(0) != used || weights.desc.ne(1) != tokens ||
        out.desc.ne(0) != logical_width || out.desc.ne(1) != tokens)
      return Reject("the fused EXL3 MoE's dimensions are out of bounds or mismatched");
    const auto row_pitch = [&](const SelectedOperand& o, std::uint64_t& pitch) {
      const auto facts = o.tensor.facts();
      if (o.desc.nb[0] != 4 || facts.nb[0] != 4 || o.desc.view_offset % 4 != 0) return false;
      pitch = tokens > 1 ? o.desc.nb[1] : used * 4U;
      return tokens == 1 || (pitch >= used * 4U && pitch % 4 == 0 && facts.nb[1] == pitch);
    };
    if (!row_pitch(ids, call->ids_stride) || !row_pitch(weights, call->routing_stride))
      return Reject("the fused EXL3 MoE's routing has an invalid pitch");
    if (node.nsrc > 6 && inputs[6].tensor) {
      const auto& scale = inputs[6];
      if (!dense(scale, format::Encoding::kF32) || !ir::IsContiguous(scale.desc) ||
          scale.desc.ne(0) != experts || scale.desc.ne(1) != 1)
        return Reject("the fused EXL3 MoE's scale is not F32 [experts]");
      call->scale = scale.tensor;
    }
    std::optional<format::Encoding> bias_enc;
    const auto take_bias = [&](std::size_t idx, std::uint64_t dim, TensorRef& dst) -> bool {
      if (node.nsrc <= idx || !inputs[idx].tensor) return true;
      const auto& b = inputs[idx];
      const auto enc = b.desc.format.encoding;
      if ((enc != format::Encoding::kF16 && enc != format::Encoding::kF32) || !dense(b, enc) ||
          !ir::IsContiguous(b.desc) || b.desc.ne(0) != dim || b.desc.ne(1) != experts)
        return false;
      if (bias_enc && *bias_enc != enc) return false;
      bias_enc = enc;
      dst = b.tensor;
      return true;
    };
    if (!take_bias(7, logical_hidden, call->g_bias) ||
        !take_bias(8, logical_hidden, call->u_bias) || !take_bias(9, logical_width, call->d_bias))
      return Reject("the fused EXL3 MoE's bias is not contiguous F16/F32 [dim, experts]");
    call->bias_f32 = bias_enc && *bias_enc == format::Encoding::kF32;
    if (node.nsrc > 10 && inputs[10].tensor) {
      if (!prefill) {
        return Reject("the fused decode EXL3 MoE does not support in-place y_init accumulation");
      }
      const auto& yi = inputs[10];
      if (!dense(yi, format::Encoding::kF32) || !ir::IsContiguous(yi.desc) ||
          yi.desc.ne(0) != logical_width || yi.desc.ne(1) != tokens) {
        return Reject("the fused EXL3 MoE's y_init is not contiguous F32 [width, tokens]");
      }
      call->y_init = yi.tensor;
    }
    bool any_het = false;
    for (std::size_t j = 0; j < 3; ++j) {
      const auto parts = RoutedPhysicalParts(inputs[j]);
      if (!parts) return std::unexpected(parts.error());
      if (parts->tensors.size() < 3) return Reject("the fused EXL3 MoE's weight lacks its parts");
      call->coop_parts[j] = parts->tensors;
      call->coop_pitches[j] = parts->pitches;
      constexpr std::array roles{format::PartRole::kCodes, format::PartRole::kInputSigns,
                                 format::PartRole::kOutputSigns};
      for (std::size_t p = 0; p < 3; ++p) {
        const auto found = std::ranges::find(inputs[j].parts, roles[p], &SelectedPart::role);
        if (found != inputs[j].parts.end() && !found->slice_addresses.empty()) {
          any_het = true;
          if (found->slice_addresses.size() != experts ||
              (p == 0 ? found->slice_k2.size() != experts
                      : (!found->slice_k2.empty() && found->slice_k2.size() != experts)))
            return Reject("heterogeneous EXL3 MoE slice metadata size mismatch");
          call->mixed_slice_addrs[j][p] = found->slice_addresses;
          if (p == 0) call->mixed_k2[j] = found->slice_k2;
        }
      }
    }
    if (any_het) {
      if (gate.desc.format.params.codebook != format::Codebook::kMul1)
        return Reject("heterogeneous mixed-K2 EXL3 MoE requires mul1 codebook (cb=2)");
      for (std::size_t j = 0; j < 3; ++j) {
        if (call->mixed_k2[j].size() != experts ||
            call->mixed_slice_addrs[j][0].size() != experts ||
            call->mixed_slice_addrs[j][1].size() != experts ||
            call->mixed_slice_addrs[j][2].size() != experts) {
          return Reject("heterogeneous EXL3 MoE requires per-slice metadata on all projections");
        }
      }
      if (prefill && call->mixed_k2[0] != call->mixed_k2[1])
        return Reject("mixed-K2 EXL3 prefill MoE requires gate K2 == up K2 per expert");
      call->mixed_coop = true;
    }
    call->convert_input = f32;
    call->x = x.tensor;
    call->ids = ids.tensor;
    call->routing = weights.tensor;
    call->y = out.tensor;
    call->k = static_cast<int>(width);
    call->n = static_cast<int>(hidden);
    call->logical_k = static_cast<int>(logical_width);
    call->logical_n = static_cast<int>(logical_hidden);
    call->experts = static_cast<int>(experts);
    call->used = static_cast<int>(used);
    call->tokens = static_cast<int>(tokens);
    call->rows = static_cast<int>(tokens);
    call->bits = gate.desc.format.params.k_bits;
    call->half_bit = gate.desc.format.params.half_bit;
    call->bits_down = down.desc.format.params.k_bits;
    call->half_down = down.desc.format.params.half_bit;
    call->codebook = gate.desc.format.params.codebook;
    call->activation = activation;
    call->act_limit = params.glu.limit;
    call->output = Output::kF32;
    if (prefill) {
      int cb = 0;
      if (call->codebook == format::Codebook::kMcg) {
        cb = 1;
      } else if (call->codebook == format::Codebook::kMul1) {
        cb = 2;
      }
      const int gu = (2 * call->bits) + (call->half_bit ? 1 : 0);
      const int d = (2 * call->bits_down) + (call->half_down ? 1 : 0);
      if (cb == 0 || !llmp_exl3::MoeFusedSupported(gu, gu, d, cb, call->k, call->n))
        return Reject("the fused prefill MoE has no kernel for these rates, codebook or widths");
      // Mixed-K2 EXL3 prefill MoE only has an F16 prompt kernel; when the
      // planner sealed kMxfp8F32 before per-expert slice metadata was visible,
      // fall back to higher-precision F16 activation prefill (skipping the
      // unused heavy tier as well).
      const bool effective_fp8_prefill = fp8_prefill && !call->mixed_coop;
      if (effective_fp8_prefill &&
          (tokens < 128U || experts > static_cast<std::uint64_t>(kPromptMaxExperts))) {
        return Reject("EXL3 FP8 prefill MoE requires rows >= 128 and experts <= kPromptMaxExperts");
      }
      call->fp8_prefill = effective_fp8_prefill;
      call->groups = llmp_exl3::MoeFusedGroups(defaults_->sms);
      if (call->groups < 1) return Reject("the device holds no fused prefill MoE expert group");
      const int rows =
          (effective_fp8_prefill || call->mixed_coop)
              ? 0
              : HeavyExpertRows(call->codebook, call->k, call->n, call->l2_cache_bytes);
      const std::uint64_t sub_tokens = static_cast<std::uint64_t>(call->SubTokens());
      // The heavy tier runs where an expert can pass its bound (a router's top-k
      // experts are distinct, so an expert holds at most one row a token; were
      // they not, the fused kernel still takes every expert of a call without
      // the tier) and its kernels exist.
      if (rows > 0 && std::cmp_greater(sub_tokens, rows) &&
          heavy::MaxHeavy(call->experts, used * sub_tokens, rows) > 0 &&
          width * hidden <= static_cast<std::uint64_t>(INT32_MAX) &&
          used * sub_tokens * width <= static_cast<std::uint64_t>(INT32_MAX) * 8ULL &&
          llmp_exl3::ReconstructLiveKernel(UpstreamCodebook(call->codebook), call->bits,
                                           call->half_bit) != nullptr &&
          llmp_exl3::ReconstructLiveKernel(UpstreamCodebook(call->codebook), call->bits_down,
                                           call->half_down) != nullptr)
        call->heavy_rows = rows;
    }
    return call;
  }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Pair(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, std::unique_ptr<Call> call) const {
    if (node.key != ir::Fused(ir::FusedKind::kPreparedProducts) || node.nsrc != 3 ||
        node.nout != 2 || inputs.size() != 3 || outputs.size() != 2)
      return Reject("paired EXL3 product requires two weights and one input, with two results");
    const auto& w = inputs[0];
    const auto& other = inputs[1];
    const auto& x = inputs[2];
    const auto& first = outputs[0];
    const auto& second = outputs[1];
    if (!Dense(x, format::Encoding::kF16) || !Dense(first, format::Encoding::kF32) ||
        !Dense(second, format::Encoding::kF32) || first.desc.format != second.desc.format ||
        w.desc.format != other.desc.format ||
        w.desc.format.encoding != format::Encoding::kExl3Trellis ||
        w.desc.format.layout != format::Layout::kExl3Tiles || !format::Validate(w.desc.format) ||
        w.desc.ne(2) != 1 || w.desc.ne(3) != 1 ||
        !RateCompiled(w.desc.format.params.codebook, w.desc.format.params.k_bits,
                      w.desc.format.params.half_bit) ||
        w.desc.ne(0) != x.desc.ne(0) || w.desc.ne(1) != first.desc.ne(0) ||
        x.desc.ne(1) != first.desc.ne(1) || x.desc.ne(1) < 1 ||
        x.desc.ne(1) > static_cast<std::uint64_t>(defaults_ ? kMaxRows : 32) ||
        w.desc.ne(0) > kMaxDimension || w.desc.ne(1) > kMaxDimension)
      return Reject("paired EXL3 operands violate the native complete-matrix contract");
    const auto first_parts = PhysicalParts(w);
    const auto second_parts = PhysicalParts(other);
    if (!first_parts) return std::unexpected(first_parts.error());
    if (!second_parts) return std::unexpected(second_parts.error());
    call->parts = *first_parts;
    call->second_parts = *second_parts;
    call->x = x.tensor;
    call->y = first.tensor;
    call->second_y = second.tensor;
    call->rows = static_cast<int>(x.desc.ne(1));
    call->k = static_cast<int>(w.desc.ne(0));
    call->n = static_cast<int>(w.desc.ne(1));
    call->bits = w.desc.format.params.k_bits;
    call->codebook = w.desc.format.params.codebook;
    call->half_bit = w.desc.format.params.half_bit;
    call->output = Output::kF32;
    std::uint32_t arch = 121U;  // no device facts: the planning device
    if (defaults_) {
      arch = defaults_->arch;
    } else if (capacity_) {
      arch = capacity_->arch;
    }
    int sms = 48;
    if (defaults_) {
      sms = defaults_->sms;
    } else if (capacity_) {
      sms = capacity_->sms;
    }
    std::expected<MultiGemmPlan, std::string> plan = std::unexpected("no measured multi-GEMM pin");
    if (!generic_)
      plan = FrozenMultiGemmPlan(call->codebook, cache_, arch, sms, call->rows, call->k, call->n,
                                 call->bits, call->output, call->half_bit);
    if (!plan && defaults_) {
      plan = DefaultMultiGemmPlan(call->codebook, *defaults_, call->rows, call->k, call->n,
                                  call->bits, call->output, call->half_bit, call->row_tiles);
    }
    if (!plan) return Reject(plan.error());
    call->multi_plan = *plan;
    return call;
  }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Sibling(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, std::unique_ptr<Call> call) const {
    const int count = static_cast<int>(outputs.size());
    if (node.key != ir::Fused(ir::FusedKind::kPreparedProducts) || (count != 2 && count != 3) ||
        inputs.size() != static_cast<std::size_t>(count) + 1 || !defaults_) {
      return Reject("sibling EXL3 product requires 2 or 3 weights, one F16 input and defaults");
    }
    const auto& x = inputs[static_cast<std::size_t>(count)];
    const auto out_enc = outputs[0].desc.format.encoding;
    if (!Dense(x, format::Encoding::kF16) ||
        (out_enc != format::Encoding::kF16 && out_enc != format::Encoding::kF32) ||
        x.desc.ne(1) < 1 || x.desc.ne(1) > 32) {
      return Reject("sibling EXL3 input/output encoding or rows out of bounds");
    }
    const auto& w0 = inputs[0];
    if (w0.desc.format.encoding != format::Encoding::kExl3Trellis ||
        w0.desc.format.layout != format::Layout::kExl3Tiles || !format::Validate(w0.desc.format) ||
        w0.desc.ne(0) < static_cast<std::uint64_t>(kHadamardBlock) ||
        w0.desc.ne(0) > static_cast<std::uint64_t>(kMaxDimension) || w0.desc.ne(2) != 1 ||
        w0.desc.ne(3) != 1 || w0.desc.ne(0) != x.desc.ne(0) ||
        !RateCompiled(w0.desc.format.params.codebook, w0.desc.format.params.k_bits,
                      w0.desc.format.params.half_bit)) {
      return Reject("sibling EXL3 weight 0 format is unsupported");
    }
    std::array<int, kMaxSiblings> ns{};
    for (int i = 0; i < count; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const auto& wi = inputs[idx];
      const auto& yi = outputs[idx];
      if (!Dense(yi, out_enc) || wi.desc.format.encoding != format::Encoding::kExl3Trellis ||
          wi.desc.format.layout != format::Layout::kExl3Tiles ||
          wi.desc.format.params != w0.desc.format.params || !format::Validate(wi.desc.format) ||
          wi.desc.ne(0) != w0.desc.ne(0) ||
          wi.desc.ne(1) < static_cast<std::uint64_t>(kHadamardBlock) ||
          wi.desc.ne(1) > static_cast<std::uint64_t>(kMaxDimension) || wi.desc.ne(2) != 1 ||
          wi.desc.ne(3) != 1 || yi.desc.ne(0) != wi.desc.ne(1) || yi.desc.ne(1) != x.desc.ne(1)) {
        return Reject("sibling EXL3 weight or output descriptor mismatch");
      }
      const auto parts = PhysicalParts(wi);
      if (!parts) return std::unexpected(parts.error());
      call->sibling_parts[idx] = *parts;
      call->sibling_y[idx] = yi.tensor;
      call->sibling_n[idx] = static_cast<int>(wi.desc.ne(1));
      ns[idx] = static_cast<int>(wi.desc.ne(1));
    }
    call->sibling_count = count;
    call->x = x.tensor;
    call->rows = static_cast<int>(x.desc.ne(1));
    call->k = static_cast<int>(w0.desc.ne(0));
    call->n = ns[0];
    call->bits = w0.desc.format.params.k_bits;
    call->codebook = w0.desc.format.params.codebook;
    call->half_bit = w0.desc.format.params.half_bit;
    call->output = out_enc == format::Encoding::kF32 ? Output::kF32 : Output::kF16;
    auto plan = DefaultSiblingPlan(call->codebook, *defaults_, call->rows, call->k,
                                   std::span<const int>(ns.data(), static_cast<std::size_t>(count)),
                                   call->bits, call->output, call->half_bit);
    if (!plan) return Reject(plan.error());
    call->sibling_plan = *plan;
    return call;
  }
  std::expected<std::unique_ptr<SelectedCall>, Failure> DenseMxfp8Sibling(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, std::unique_ptr<Call> call) const {
    const int count = static_cast<int>(outputs.size());
    if (node.key != ir::Fused(ir::FusedKind::kPreparedProducts) || count < 2 || count > 4 ||
        inputs.size() != static_cast<std::size_t>(count) + 1 || !defaults_) {
      return Reject(
          "EXL3 dense MXFP8 sibling product requires 2 to 4 weights, one input and defaults");
    }
    const auto pp = node.Params<ir::ProductParams>();
    if (pp.accumulate != ir::Accumulate::kDefault || pp.hint != ir::ProductHint::kNone ||
        pp.arithmetic != ir::ProductArithmetic::kMxfp8F32 ||
        pp.reserved != decltype(pp.reserved){} ||
        pp.arithmetic_reserved != decltype(pp.arithmetic_reserved){}) {
      return Reject("EXL3 dense MXFP8 sibling product requires ProductArithmetic::kMxfp8F32");
    }
    if (!CompiledForDevice(defaults_->arch) ||
        !DenseMxfp8Supported(execution::FeaturesForArch(defaults_->arch), defaults_->arch)) {
      return Reject(
          "EXL3 dense MXFP8 sibling requires hardware FP8, block-scaled MMA, and a compatible "
          "compiled kernel image");
    }
    const auto& x = inputs[static_cast<std::size_t>(count)];
    const bool x_is_f32 = x.desc.format.encoding == format::Encoding::kF32;
    if (!Dense(x, x_is_f32 ? format::Encoding::kF32 : format::Encoding::kF16) ||
        x.desc.ne(1) < 128U || x.desc.ne(1) > kMaxRows ||
        x.desc.ne(0) < static_cast<std::uint64_t>(kHadamardBlock) || x.desc.ne(0) > kMaxDimension ||
        (x.desc.ne(0) % kHadamardBlock) != 0) {
      return Reject("EXL3 dense MXFP8 sibling input encoding or shape is unsupported");
    }
    call->convert_input = x_is_f32;
    call->rows = static_cast<int>(x.desc.ne(1));
    call->k = static_cast<int>(x.desc.ne(0));
    call->x = x.tensor;
    call->x_prequantized = IsPrequantizedMxfp8(x.tensor, call->rows, call->k);
    call->mxfp8_siblings.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      const auto idx = static_cast<std::size_t>(i);
      const auto& wi = inputs[idx];
      const auto& yi = outputs[idx];
      const bool y_f32 = yi.desc.format.encoding == format::Encoding::kF32;
      if (!Dense(yi, y_f32 ? format::Encoding::kF32 : format::Encoding::kF16) ||
          wi.desc.format.encoding != format::Encoding::kExl3Trellis ||
          wi.desc.format.layout != format::Layout::kExl3Tiles ||
          !format::Validate(wi.desc.format) || wi.desc.ne(0) != x.desc.ne(0) ||
          wi.desc.ne(1) < static_cast<std::uint64_t>(kHadamardBlock) ||
          wi.desc.ne(1) > kMaxDimension || (wi.desc.ne(1) % kHadamardBlock) != 0 ||
          wi.desc.ne(2) != 1 || wi.desc.ne(3) != 1 || yi.desc.ne(0) != wi.desc.ne(1) ||
          yi.desc.ne(1) != x.desc.ne(1) ||
          !RateCompiled(wi.desc.format.params.codebook, wi.desc.format.params.k_bits,
                        wi.desc.format.params.half_bit)) {
        return Reject("EXL3 dense MXFP8 sibling weight or output descriptor is unsupported");
      }
      const auto parts = PhysicalParts(wi);
      if (!parts) return std::unexpected(parts.error());
      const int ni = static_cast<int>(wi.desc.ne(1));
      const Output out_type = y_f32 ? Output::kF32 : Output::kF16;
      const std::uint64_t ws =
          DenseMxfp8WorkspaceBytes(call->rows, ni, call->k, out_type, defaults_->sms);
      call->mxfp8_siblings.push_back(Call::DenseMxfp8SiblingSpec{
          .parts = *parts,
          .y = yi.tensor,
          .n = ni,
          .bits = wi.desc.format.params.k_bits,
          .codebook = wi.desc.format.params.codebook,
          .half_bit = wi.desc.format.params.half_bit,
          .output = out_type,
          .ws_bytes = ws,
      });
    }
    return call;
  }
  std::expected<std::unique_ptr<SelectedCall>, Failure> DenseMxfp8Glu(
      const ir::Node& node, std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs, std::unique_ptr<Call> call) const {
    if (node.key != ir::Fused(ir::FusedKind::kGluMatMul) || inputs.size() != 3 ||
        outputs.size() != 1 || !defaults_) {
      return Reject(
          "EXL3 dense MXFP8 GLU product requires weight, gate, up, one output and defaults");
    }
    if (!CompiledForDevice(defaults_->arch) ||
        !DenseMxfp8Supported(execution::FeaturesForArch(defaults_->arch), defaults_->arch)) {
      return Reject(
          "EXL3 dense MXFP8 GLU requires hardware FP8, block-scaled MMA, and a compatible compiled "
          "kernel image");
    }
    const auto gp = node.Params<ir::GluParams>();
    if (gp.swapped || gp.arithmetic != ir::ProductArithmetic::kImplementation ||
        gp.reserved != 0U) {
      return Reject("EXL3 dense MXFP8 GLU parameters are unsupported");
    }
    Mxfp8GluKind glu_kind = Mxfp8GluKind::kSwiGluClamp;
    if (gp.kind == ir::GluKind::kSwiGlu) {
      glu_kind = Mxfp8GluKind::kSwiGlu;
    } else if (gp.kind == ir::GluKind::kSwiGluClamp) {
      glu_kind = Mxfp8GluKind::kSwiGluClamp;
    } else if (gp.kind == ir::GluKind::kSwiGluOai) {
      glu_kind = Mxfp8GluKind::kSwiGluOai;
    } else {
      return Reject("EXL3 dense MXFP8 GLU supports SwiGLU, SwiGLU-clamp, and SwiGLU-OAI only");
    }
    if ((glu_kind == Mxfp8GluKind::kSwiGluClamp || glu_kind == Mxfp8GluKind::kSwiGluOai) &&
        (!std::isfinite(gp.limit) || gp.limit < 0.0F)) {
      return Reject("EXL3 dense MXFP8 GLU requires finite non-negative limit");
    }
    const auto& w = inputs[0];
    const auto& gate = inputs[1];
    const auto& up = inputs[2];
    const auto& out = outputs[0];
    const bool in_f32 = gate.desc.format.encoding == format::Encoding::kF32;
    const format::Encoding in_enc = in_f32 ? format::Encoding::kF32 : format::Encoding::kF16;
    const bool out_f32 = out.desc.format.encoding == format::Encoding::kF32;
    if (!Dense(gate, in_enc) || !Dense(up, in_enc) ||
        !Dense(out, out_f32 ? format::Encoding::kF32 : format::Encoding::kF16) ||
        w.desc.format.encoding != format::Encoding::kExl3Trellis ||
        w.desc.format.layout != format::Layout::kExl3Tiles || !format::Validate(w.desc.format) ||
        w.desc.ne(2) != 1 || w.desc.ne(3) != 1 ||
        !RateCompiled(w.desc.format.params.codebook, w.desc.format.params.k_bits,
                      w.desc.format.params.half_bit) ||
        gate.desc.ne(0) != w.desc.ne(0) || up.desc.ne(0) != w.desc.ne(0) ||
        gate.desc.ne(1) != up.desc.ne(1) || out.desc.ne(0) != w.desc.ne(1) ||
        out.desc.ne(1) != gate.desc.ne(1) || gate.desc.ne(1) < 128U || gate.desc.ne(1) > kMaxRows ||
        w.desc.ne(0) < static_cast<std::uint64_t>(kHadamardBlock) || w.desc.ne(0) > kMaxDimension ||
        (w.desc.ne(0) % kHadamardBlock) != 0 ||
        w.desc.ne(1) < static_cast<std::uint64_t>(kHadamardBlock) || w.desc.ne(1) > kMaxDimension ||
        (w.desc.ne(1) % kHadamardBlock) != 0) {
      return Reject("EXL3 dense MXFP8 GLU operand shape or format is unsupported");
    }
    const auto parts = PhysicalParts(w);
    if (!parts) return std::unexpected(parts.error());
    call->convert_input = in_f32;
    call->rows = static_cast<int>(gate.desc.ne(1));
    call->k = static_cast<int>(w.desc.ne(0));
    call->n = static_cast<int>(w.desc.ne(1));
    call->bits = w.desc.format.params.k_bits;
    call->codebook = w.desc.format.params.codebook;
    call->half_bit = w.desc.format.params.half_bit;
    call->output = out_f32 ? Output::kF32 : Output::kF16;
    call->mxfp8_glu_kind = glu_kind;
    call->act_limit = gp.limit;
    call->x = gate.tensor;
    call->up = up.tensor;
    call->y = out.tensor;
    call->parts = *parts;
    call->mxfp8_ws_bytes =
        DenseMxfp8WorkspaceBytes(call->rows, call->n, call->k, call->output, defaults_->sms);
    return call;
  }
  base::Sha256Digest identity_{};
  FrozenCache cache_;
  bool generic_ = false;
  bool device_gemv_declines_ = false;
  std::uint64_t l2_cache_bytes_ = 0;
  std::optional<GemvCapacity> capacity_;
  std::optional<PackedCapacity> defaults_;
  std::vector<execution::Implementation> canonical_;
  std::vector<execution::Implementation> declarations_;
};
}  // namespace

void SetHeavyExpertRowsOverride(int rows) { heavy_rows_override.store(rows < 0 ? -1 : rows); }
std::expected<GemvCapacity, std::string> QueryGemvCapacity(int device) {
  const auto facts = providers::QueryDeviceFacts(device);
  int current = -1;
  int sms = 0;
  cudaError_t error = cudaSuccess;
  if (!facts || facts->architecture < 800 || (error = cudaGetDevice(&current)) != cudaSuccess ||
      current != device ||
      (error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) !=
          cudaSuccess ||
      sms < 1) {
    // A failed query leaves the runtime's last error set, which the next
    // launch context's Begin would take for its own launch's.
    (void)cudaGetLastError();
    return std::unexpected(std::format(
        "GEMV occupancy requires a current CUDA device with compiled kernels ({})",
        !facts                 ? facts.error().text()
        : error != cudaSuccess ? std::string(cudaGetErrorName(error))
                               : std::format("architecture {}, device {} of {}, {} SMs",
                                             facts->architecture, current, device, sms)));
  }
  GemvCapacity result;
  result.arch = facts->architecture / 10;
  result.sms = sms;
  for (std::size_t rate = 0; rate < kGemvVariants.size(); ++rate) {
    for (std::size_t output = 0; output < 2; ++output) {
      for (std::size_t rows = 0; rows < 2; ++rows) {
        for (std::size_t config = 0; config < 2; ++config) {
          const void* kernel = llmp_exl3::GemvKernel(
              UpstreamCodebook(kGemvVariants[rate].codebook), kGemvVariants[rate].bits, output != 0,
              static_cast<int>(rows), static_cast<int>(config), kGemvVariants[rate].half_bit);
          int per_sm = 0;
          const cudaError_t queried =
              kernel == nullptr ? cudaSuccess
                                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                                      &per_sm, kernel, GemvThreads(static_cast<int>(config)), 0);
          if (kernel == nullptr || queried != cudaSuccess || per_sm < 1 || per_sm > 32) {
            (void)cudaGetLastError();
            return std::unexpected(std::format(
                "the frozen GEMV kernel occupancy query failed ({})",
                kernel == nullptr        ? std::string("no kernel")
                : queried != cudaSuccess ? std::string(cudaGetErrorName(queried))
                                         : std::format("{} blocks a multiprocessor", per_sm)));
          }
          result.blocks[rate][output][rows][config] = per_sm * sms;
        }
      }
    }
  }
  return result;
}
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> SelectedSource(
    FrozenCache cache, std::optional<GemvCapacity> capacity, std::optional<PackedCapacity> defaults,
    bool generic) {
  if (ProfileName(cache).empty() || (!generic && (Optimized(cache) != capacity.has_value())))
    return std::unexpected(
        "the frozen O profile requires queried GEMV capacities; G requires none");
  // The packed GEMM is the generic source's path past the GEMV and below
  // every reconstruction crossover (validate.h DeviceCrossover); without it a
  // row count between them would have no candidate, so it is required.
  if (generic && !defaults)
    return std::unexpected("generic EXL3 source requires queried packed capacities");
  if (capacity) {
    for (const auto& rate : capacity->blocks)
      for (const auto& output : rate)
        for (const auto& rows : output)
          for (const auto count : rows)
            if ((execution::FeaturesForArch(capacity->arch) & execution::kF16Mma) == 0U ||
                capacity->sms < 1 || count < capacity->sms || count > 32LL * capacity->sms ||
                count % capacity->sms != 0)
              return std::unexpected("invalid GEMV co-resident count");
  }
  if (defaults) {
    if ((execution::FeaturesForArch(defaults->arch) & execution::kF16Mma) == 0U ||
        defaults->sms < 1 ||
        (capacity && (capacity->arch != defaults->arch || capacity->sms != defaults->sms)))
      return std::unexpected("inconsistent EXL3 device capacities");
    // Every rate/output must have the universally divisible128-wide tile.
    // Without this, shape-only candidate declaration cannot prove a default.
    for (const auto& table : {defaults->gemm, defaults->multi})
      for (const auto& output : table)
        for (const auto& rate : output) {
          if (rate[0] < 1) return std::unexpected("no universally divisible packed EXL3 default");
          for (const auto count : rate)
            if (count < 0 || count > 32LL * defaults->sms || count % defaults->sms != 0)
              return std::unexpected("invalid packed EXL3 occupancy");
        }
  }
  return std::make_shared<Source>(cache, capacity, defaults, generic);
}
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> DeviceSelectedSource(
    int device) {
  const auto facts = providers::QueryDeviceFacts(device);
  if (!facts) return std::unexpected(facts.error().text());
  if (!CompiledForDevice(facts->architecture / 10)) return kernels::CompositeSelectedSource({});
  auto gemv = QueryGemvCapacity(device);
  if (!gemv) return std::unexpected(gemv.error());
  auto packed = QueryPackedCapacity(device);
  if (!packed) return std::unexpected(packed.error());
  std::vector<std::shared_ptr<const kernels::SelectedSource>> sources;
  for (const auto cache :
       {FrozenCache::k40G, FrozenCache::k45G, FrozenCache::k40O, FrozenCache::k45O}) {
    // G profiles retain their measured GEMM-only routing; occupancy facts
    // still identify their actual device and prevent borrowing 48-SM pins.
    // O profiles respect DeviceDeclinesGemv so GB10-declined shapes (e.g.
    // 896x4864, 4864x896) route to GEMM rather than slower narrow GEMV.
    sources.push_back(
        std::make_shared<Source>(cache, *gemv, std::nullopt, false, true, facts->l2_cache_bytes));
  }
  sources.push_back(std::make_shared<Source>(FrozenCache::k45O, *gemv, *packed, true, false,
                                             facts->l2_cache_bytes));
  return kernels::CompositeSelectedSource(std::move(sources));
}

}  // namespace llmp::kernels::exl3
