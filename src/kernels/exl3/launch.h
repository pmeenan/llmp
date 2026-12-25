// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's launchers of ExLlamaV3's kernels (K-L, D-053;
// docs/backend-proof.md, "EXL3-derived operations"), CUDA builds only. They
// replace upstream's ATen host wrappers: each checks its operands and plan
// on the host (validate.h), then launches the locked kernel
// (llmp_exl3_kernels.h) on a llmpalooza stream exactly as upstream's wrapper
// would at that plan, and returns a launch error as a fault instead of
// ending the process.
//
// A context holds what launch_contract.h requires of every launch:
// - the stream, a CUDA provider's (DeviceExecution::Submission), which
//   counts each launch as queued work, so the provider refuses to destroy
//   the stream until a fence after it has completed and been released;
// - a lock area the caller declared and charged (kLockBytes, the size of
//   upstream's per-device area), which the context zeroes on its stream
//   before its first launch, as upstream zeroes its own on first use. No two
//   live contexts may share lock slots: Create refuses an area overlapping
//   another live context's, and one context's launches run in its stream's
//   order. The registry knows only live contexts: a lock area passes to a
//   context on another stream only once a fence after the previous
//   holder's last launch has completed, or the new context's zeroing
//   races those launches. That is the rule for every operand whose memory
//   passes between streams (docs/async-model.md: retirement after a
//   completion proof), and it is kept where memory is reassigned, not
//   here: the registry cannot tell a lock area handed to another stream
//   from one freed after its fence and allocated again at the same
//   address, so refusing reuse here would refuse correct callers. A
//   launch that completes returns its slots to zero; one that faults
//   leaves them undetermined, so the context refuses every later launch,
//   and recovery zeroes the area again in a new context;
// - the co-resident block limit of each cooperative kernel on the device
//   (occupancy per SM times SMs), which bounds every cooperative grid
//   before launch. It is the whole device's, not a share of it: two
//   contexts on two streams launching grids at that limit back to back
//   both complete on GB10 (unit.Exl3LinearTest.
//   TwoContextsAtTheCoresidentLimitBothComplete), consistent with the
//   device admitting each cooperative grid whole. CUDA documents
//   co-residency per launch, not across streams, so that is a measured
//   behaviour of this driver and device, not a documented guarantee.
// The multi-GEMM kernel's selection state (launch_contract.h, rule 2) is
// never used: MultiGemm launches without expert indices, weights, ranges
// or sliced sources, where the kernel reads none of it.
//
// A launch only queues work; completion is the caller's, through a fence
// after the last launch. The lock area and every operand stay mapped and
// charged until that fence has completed (docs/async-model.md), including
// after the context is destroyed. One context per stream, used on the
// device submission lane only; the context must not outlive the provider
// or the stream.

#ifndef LLMP_KERNELS_EXL3_LAUNCH_H_
#define LLMP_KERNELS_EXL3_LAUNCH_H_

#include <atomic>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>

#include "kernels/exl3/launch_contract.h"
#include "kernels/exl3/mxfp8_recon.h"
#include "kernels/exl3/upstream_gemv.h"
#include "kernels/exl3/validate.h"
#include "providers/device_execution.h"

namespace llmp::kernels::exl3 {

class LaunchContext {
 public:
  // Launches on `stream`, a CUDA provider's stream on `device`, which must
  // be current on the calling thread, with the lock slots at `locks`
  // (kLockBytes, 256-byte aligned, mapped with access). Queues the zeroing
  // of the lock area.
  static std::expected<std::unique_ptr<LaunchContext>, KernelFailure> Create(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      std::uint64_t locks, bool defer_zero = false);
  // defer_zero retains construction without a device write: the first
  // eager Run, or Initialize before the first replay, zeros the locks in
  // stream order, as part of that completion-tracked job.

  LaunchContext(const LaunchContext&) = delete;
  LaunchContext& operator=(const LaunchContext&) = delete;
  LaunchContext(LaunchContext&&) = delete;
  LaunchContext& operator=(LaunchContext&&) = delete;
  ~LaunchContext();

  // exl3_gemm_kernel at `plan`: grid (blocks), kBlockDim[shape] threads,
  // kGemmSharedMemory bytes, cooperatively (exl3_gemm.cu's forced and tuned
  // launches alike).
  std::expected<void, KernelFailure> Gemm(const LinearOperands& operands, const GemmPlan& plan);
  // exl3_gemv_kernel at `plan`, cooperatively (exl3_gemv_try_launch):
  // mode 0 for one row, 1 for up to eight.
  std::expected<void, KernelFailure> Gemv(const LinearOperands& operands, const GemvPlan& plan);
  // exl3_mgemm_kernel at `plan`, cooperatively, as upstream's gated MLP
  // calls exl3_mgemm for gate and up: one input, two outputs, no indices,
  // weights, expert range or slices.
  std::expected<void, KernelFailure> MultiGemm(const MultiLinearOperands& operands,
                                               const MultiGemmPlan& plan);
  // Variable-width / column-sliced sibling products (2 or 3 weights sharing one
  // F16 input, e.g. Q/K/V or gate/up) in one cooperative exl3_mgemm_kernel
  // launch using size_n_list, c_list, n_stride_list and had_src_list. When
  // `prepare_tables` is false, the caller guarantees `operands.tables` has
  // already been populated in stream order (e.g. persistent per-Bound tables).
  std::expected<void, KernelFailure> SiblingGemm(const SiblingLinearOperands& operands,
                                                 const SiblingPlan& plan,
                                                 bool prepare_tables = true);
  // Populates `operands.tables` on this context's stream for a sibling GEMM.
  std::expected<void, KernelFailure> PrepareSiblingTables(const SiblingLinearOperands& operands,
                                                          const SiblingPlan& plan);
  // exl3_mgemm_kernel at `plan`, cooperatively, for routed MoE expert
  // products (Op::kMatMulId): prepares the device pointer tables (and
  // optional F32->F16 or token-broadcast input scratch) on this stream,
  // then launches exl3_mgemm_kernel across all `used * tokens` pairs.
  std::expected<void, KernelFailure> RoutedGemm(const RoutedLinearOperands& operands,
                                                const MultiGemmPlan& plan);
  // ExLlamaV3's fused decode MoE (exl3_moe_coop): the per-call preparation
  // (pointer tables, routing, F16 input, zeroed counters) on this stream,
  // then upstream's rotation, gate/up and down launches. `Prepare` opts its
  // kernels into their shared memory, before any capture.
  static std::expected<void, KernelFailure> PrepareMoeCoop(const MoeCoopOperands& operands);
  std::expected<void, KernelFailure> MoeCoop(const MoeCoopOperands& operands);
  // Mixed-K2 mul1 (cb=2) fused decode MoE (Pre-M4 Stream E Chunk E4).
  static std::expected<void, KernelFailure> PrepareMoeCoopMixed(int width);
  std::expected<void, KernelFailure> MoeCoopMixed(const MoeCoopMixedOperands& operands);
  // ExLlamaV3's fused prefill MoE (exl3_moe, patch 0011): the per-call
  // preparation (routing, pointer tables, F16 input) on this stream, then
  // upstream's fused launches over the expert groups and the slot gather.
  // `Prepare` opts its kernels into their shared memory, before any capture.
  // With operands.heavy_rows set, the fused tiers take the experts of at
  // most that many rows and `tier` (the heavy-expert tier, heavy_moe.h) the
  // rest: run on this stream after the fused launches and before the gather;
  // it returns "" or its failure, and whether it queued anything.
  struct HeavyTier {
    std::string (*plan)(const void* context, int tokens, std::uint64_t x_half, void* stream,
                        bool* queued) = nullptr;
    std::string (*run)(const void* context, int tokens, std::uint64_t x_half, void* stream,
                       bool* queued) = nullptr;
    const void* context = nullptr;
  };
  std::expected<void, KernelFailure> PrepareMoeFused(const MoeFusedOperands& operands) const;
  std::expected<void, KernelFailure> MoeFused(const MoeFusedOperands& operands,
                                              const HeavyTier* tier = nullptr);
  // Mixed-K2 mul1 (cb=2) prefill PromptMoE (Pre-M4 Stream E Chunk E4).
  std::expected<void, KernelFailure> PrepareMoeFusedMixed(int width, int hidden) const;
  std::expected<void, KernelFailure> PrepareMoeFusedRoutingOnly(const MoeFusedOperands& sort_o);
  std::expected<void, KernelFailure> MoeFusedMixed(const MoeFusedMixedOperands& operands);
  static void* AllocPinnedStaging(std::size_t bytes);
  static void FreePinnedStaging(void* ptr);
  std::expected<void, KernelFailure> WriteDeviceBytes(std::uint64_t dst, const void* pinned_src,
                                                      std::size_t bytes);
  // Fused reconstruction of consecutive whole matrices of one rate from three device pointer
  // arrays.
  std::expected<void, KernelFailure> ReconstructBatch(const Weights& weights, std::uint64_t dst,
                                                      std::uint64_t table, unsigned pitch,
                                                      unsigned count);
  // reconstruct_kernel (grid columns / 128 × k / 16, 256 threads) or
  // reconstruct_had_kernel (columns / 128 × k / 128, 256 threads), as
  // reconstruct_slice and reconstruct_had_slice launch them.
  std::expected<void, KernelFailure> Reconstruct(const ReconstructOperands& operands);
  // Dense EXL3 MXFP8 reconstruction + CUTLASS block-scaled GEMM (mxfp8_recon.h),
  // gated on execution::kHwFp8 | execution::kBlockScaledMma.
  std::expected<void, KernelFailure> DenseMxfp8(const DenseMxfp8Operands& operands);
  // had_{hf,ff}_r_128_kernel (grid rows × columns / 128, 32 threads), as
  // had_r_128 launches it with scale 1.
  std::expected<void, KernelFailure> Hadamard(const HadamardOperands& operands);
  // add_kernel_hhh (grid ceil(rows × columns / 1024), 1024 threads), as
  // add_gr launches it.
  std::expected<void, KernelFailure> Bias(const BiasOperands& operands);

  // The native input conversion for a source F32 product, on this context's
  // stream and completion/fault contract, into the call's accounted scratch.
  std::expected<void, KernelFailure> ConvertInputF32(std::uint64_t source,
                                                     std::uint64_t destination,
                                                     std::uint64_t elements);
  // Independent packed inputs and outputs, one rotation scratch row set per
  // head. An unsupported launch leaves the stream untouched for fallback.
  std::expected<bool, KernelFailure> TryBatchedGemv(const LinearOperands& first,
                                                    const GemmPlan& plan,
                                                    std::span<const Weights> heads,
                                                    std::uint64_t x_stride, std::uint64_t y_stride);
  // Whether Gemm() will dispatch to the PDL 128-column GEMV path (which
  // supports inline F32->FP16 input rounding via LinearOperands::x_is_f32).
  [[nodiscard]] bool PdlGemv128Eligible(int m, int bits, bool half_bit, int shape) const noexcept;

  // Uploads up to 8 64-bit pointers/words to device memory on this context's
  // stream using a small kernel launch, without pageable host-staging stalls.
  std::expected<void, KernelFailure> WritePointerTable(std::uint64_t dst_device_ptr,
                                                       std::span<const std::uint64_t> words);

  // Blocks of the kernel that fit on the device at once.
  std::expected<int, KernelFailure> GemmCoresident(format::Codebook codebook, int bits, int shape,
                                                   Output output, bool half_bit = false);
  std::expected<int, KernelFailure> MultiGemmCoresident(format::Codebook codebook, int bits,
                                                        int shape, Output output,
                                                        bool half_bit = false);
  std::expected<int, KernelFailure> GemvCoresident(format::Codebook codebook, int bits,
                                                   Output output, int m, int config,
                                                   bool half_bit = false);
  // Where upstream's EXL3-O profile would launch the GEMV (upstream_gemv.h),
  // with this device's class and co-resident limits.
  std::expected<std::optional<GemvPlan>, KernelFailure> UpstreamGemv(const Weights& weights,
                                                                     Output output, int m);

  // Runs `launch(stream)` for work of the caller's (the reconstruction
  // GEMM, lt.h) with the same stream accounting and fault handling as the
  // launchers: refused if the context is faulted or the provider refuses
  // the stream; a failure `launch` reports, or a CUDA error it leaves,
  // faults the context.
  template <typename Launch>
  std::expected<void, KernelFailure> Run(Launch&& launch) {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    return End(launch(*stream));
  }

  // The result of a later launch of an operation whose earlier launches
  // are already queued (a product's bias, a reconstruction's next slice,
  // the multi-GEMM after its table upload). A refusal there would tell the
  // caller that nothing was queued, and it might free the operands of the
  // queued work without a fence, so it faults the context and is reported
  // as a fault (kUnknown) instead.
  std::expected<void, KernelFailure> AfterQueued(std::expected<void, KernelFailure> result);

  int device() const { return device_; }
  int sm_count() const { return sm_count_; }
  std::uint64_t l2_bytes() const { return l2_bytes_; }
  CcClass cc_class() const { return cc_class_; }
  std::uint32_t arch() const { return arch_; }
  bool fp8_prompt_moe_compiled() const { return fp8_prompt_moe_compiled_; }
  std::uint64_t locks() const { return locks_; }
  bool faulted() const { return faulted_; }
  // The lock area's deferred zeroing is still owed. It is queued by the
  // first eager launch (Begin) or by Initialize before the first replay of
  // a recording, whichever comes first in stream order; never recorded:
  // a capture leaves it owed, so no replay repeats it.
  bool needs_zero() const { return needs_zero_; }
  // Queues the deferred zeroing if it is still owed, ahead of a recording's
  // replay on the owned stream, as part of the owned job that queues the
  // replay. Refused while the stream captures or off the owning thread;
  // a failed zeroing faults the context (it may have queued work).
  std::expected<void, KernelFailure> Initialize();
  // Threading contract (XM3c): a context is created, launched, initialized
  // and asked about capture on its device driver's thread. Only the driver
  // writes faulted_, which lookahead lowering may read. Begin and
  // Initialize refuse on another thread, and a capture query answers no.
  bool on_owner_thread() const { return owner_thread_ == std::this_thread::get_id(); }

 private:
  LaunchContext(int device, providers::DeviceExecution& execution, providers::StreamId stream,
                providers::NativeStream native, std::uint64_t locks, int sm_count,
                std::uint64_t l2_bytes, CcClass cc_class, std::uint32_t arch,
                std::uint32_t features, bool fp8_prompt_moe_compiled);

  std::expected<void*, KernelFailure> Begin();
  // `launched` is the launch call's own result.
  std::expected<void, KernelFailure> End(std::expected<void, KernelFailure> launched);
  std::expected<int, KernelFailure> Coresident(const void* kernel, int threads, int shared);

  int device_;
  providers::DeviceExecution& execution_;
  providers::StreamId stream_;
  providers::NativeStream native_;
  std::uint64_t locks_;
  int sm_count_;
  std::uint64_t l2_bytes_;
  CcClass cc_class_;
  std::uint32_t arch_ = 0U;
  std::uint32_t features_ = 0U;
  bool fp8_prompt_moe_compiled_ = false;
  std::atomic<bool> faulted_{false};
  bool needs_zero_ = false;
  std::thread::id owner_thread_ = std::this_thread::get_id();
  std::map<const void*, int> coresident_;
};

}  // namespace llmp::kernels::exl3

#endif  // LLMP_KERNELS_EXL3_LAUNCH_H_
