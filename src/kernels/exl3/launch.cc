// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/exl3/launch.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "execution/registry.h"
#include "kernels/exl3/implementations.h"
#include "kernels/exl3/input_conversion.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/pointer_table.h"
#include "kernels/exl3/upstream_gemv.h"
#include "kernels/exl3/validate.h"
#include "llmp_exl3_kernels.h"

namespace llmp::kernels::exl3 {
namespace {

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

std::unexpected<KernelFailure> Fault(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kUnknown, .detail = std::move(detail)});
}

std::expected<void, KernelFailure> Launched(cudaError_t error) {
  if (error != cudaSuccess) {
    return Fault(std::string("the launch failed: ") + cudaGetErrorString(error));
  }
  return {};
}

// The lock areas of live contexts, which no other context may share
// (launch_contract.h, rule 2).
std::mutex& LockAreasMutex() {
  static std::mutex mutex;
  return mutex;
}
std::vector<std::uint64_t>& LockAreas() {
  static std::vector<std::uint64_t> areas;
  return areas;
}

bool AreasOverlap(std::uint64_t a, std::uint64_t b) {
  return a < b + kLockBytes && b < a + kLockBytes;
}

// Kernel arguments: the CUDA runtime copies each from the address given.
// NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
void* Pointer(std::uint64_t address) { return reinterpret_cast<void*>(address); }
// NOLINTEND(performance-no-int-to-ptr)

// The addresses of a launch's arguments, in the kernel's parameter order.
template <typename... T>
std::array<void*, sizeof...(T)> Arguments(T&... values) {
  return {static_cast<void*>(&values)...};
}

// Eligibility for non-coop PDL 128-column GEMV (K = 5, 6, 8):
// Tensor-core capable GPUs cross over to cooperative 16-row exl3_gemm/mgemm past
// M = 8 (saving ~11 ms on M = 16 verification), and to >= 32-row shapes at
// M = 17..32 when a row-tile plan is active; M = 17..32 keeps PDL when the
// caller's plan uses a 16-row tile (avoids 2-pass GEMM and preserves row
// invariance). Non-tensor-core paths keep M = 1..32.
bool PdlGemv128EligibleForFeatures(int m, int bits, bool half_bit, std::uint32_t features,
                                   int tile_m) {
  if (half_bit || (bits != 8 && bits != 6 && bits != 5) || m < 1 || m > 32) {
    return false;
  }
  if ((features & execution::kF16Mma) == 0U) {
    return true;
  }
  return m <= 8 || (m > 16 && tile_m < 32);
}

}  // namespace

bool LaunchContext::PdlGemv128Eligible(int m, int bits, bool half_bit, int shape) const noexcept {
  if (shape < 1 || shape > kShapes) {
    return false;
  }
  return PdlGemv128EligibleForFeatures(m, bits, half_bit, features_,
                                       kTileM.at(static_cast<std::size_t>(shape)));
}

std::expected<void, KernelFailure> LaunchContext::ConvertInputF32(std::uint64_t source,
                                                                  std::uint64_t destination,
                                                                  std::uint64_t elements) {
  return Run(
      [&](void* stream) { return LaunchInputConversion(stream, source, destination, elements); });
}

std::expected<std::unique_ptr<LaunchContext>, KernelFailure> LaunchContext::Create(
    int device, providers::DeviceExecution& execution, providers::StreamId stream,
    std::uint64_t locks, bool defer_zero) {
  if (locks == 0 || locks % 256 != 0 || locks + kLockBytes < locks) {
    return Rejected("the lock area is not a 256-byte aligned device range");
  }
  // The host checks' constants are the kernels' (validate.h).
  if (llmp_exl3::GemmSharedMemory() != kGemmSharedMemory ||
      llmp_exl3::GemvMaxRows() != kGemvMaxRows) {
    return Rejected("the kernels' constants differ from the host checks'");
  }
  // Also makes the provider's context current, where the runtime binds.
  auto native = execution.Submission(stream);
  if (!native || native->handle == nullptr) {
    return Rejected("the provider refused the stream" +
                    (native ? std::string() : ": " + native.error().detail));
  }
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != device) {
    return Rejected(std::format("device {} is not current on this thread", device));
  }
  if (const cudaError_t stale = cudaGetLastError(); stale != cudaSuccess) {
    return Rejected(std::string("a CUDA error is pending: ") + cudaGetErrorString(stale));
  }
  int sm_count = 0;
  int l2_cache = 0;
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      sm_count < 1) {
    (void)cudaGetLastError();
    return Rejected(std::format("device {} does not report its SMs and capability", device));
  }
  if (cudaDeviceGetAttribute(&l2_cache, cudaDevAttrL2CacheSize, device) != cudaSuccess ||
      l2_cache < 0) {
    (void)cudaGetLastError();
    l2_cache = 0;
  }
  // Raise the dynamic shared memory opt-in to each (shape, bitrate) kernel's
  // exact footprint (exl3_gemm_smem_bytes_for_shape), rather than the 90 KiB
  // ceiling, so low-SMEM shapes (e.g. Shapes 8/9) can run 2 CTAs/SM.
  for (const auto [bits, codebook, half_bit] : kCompiledVariants) {
    for (int shape = 1; shape <= kShapes; ++shape) {
      const int gemm_smem = llmp_exl3::GemmShapeSharedMemory(shape, bits, half_bit, true);
      const int mgemm_smem = llmp_exl3::GemmShapeSharedMemory(shape, bits, half_bit, false);
      for (const bool fp32 : {false, true}) {
        const std::array<std::pair<const void*, int>, 2> specs{{
            {llmp_exl3::GemmKernel(UpstreamCodebook(codebook), bits, shape, fp32, half_bit),
             gemm_smem},
            {llmp_exl3::MultiGemmKernel(UpstreamCodebook(codebook), bits, shape, fp32, half_bit),
             mgemm_smem},
        }};
        for (const auto& [kernel, smem] : specs) {
          if (kernel == nullptr || smem <= 0 ||
              cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) !=
                  cudaSuccess) {
            (void)cudaGetLastError();
            return Rejected(std::format(
                "the K = {}{} shape {} GEMM kernels cannot take {} bytes of shared memory", bits,
                half_bit ? ".5" : "", shape, smem));
          }
        }
      }
    }
  }
  llmp_exl3::Gemv128PdlPrepare();
  {
    const std::scoped_lock lock(LockAreasMutex());
    std::vector<std::uint64_t>& areas = LockAreas();
    if (std::ranges::any_of(areas, [&](std::uint64_t area) { return AreasOverlap(area, locks); })) {
      return Rejected("the lock area overlaps a live launch context's");
    }
    // Queued before any launch: kernels require zeroed lock slots.
    if (const cudaError_t error =
            defer_zero ? cudaSuccess
                       // NOLINTNEXTLINE(performance-no-int-to-ptr): a device address.
                       : cudaMemsetAsync(reinterpret_cast<void*>(locks), 0, kLockBytes,
                                         static_cast<cudaStream_t>(native->handle));
        error != cudaSuccess) {
      (void)cudaGetLastError();
      return Rejected(std::string("zeroing the lock area failed: ") + cudaGetErrorString(error));
    }
    areas.push_back(locks);
  }
  const auto arch = static_cast<std::uint32_t>((major * 10) + minor);
  const std::uint32_t features = execution::FeaturesForArch(arch);
  bool fp8_prompt_moe_compiled = Fp8PromptMoeCompiledForDevice(arch);
  if (fp8_prompt_moe_compiled) {
    cudaFuncAttributes attr{};
    if (const void* probe_kernel = llmp_exl3::AddKernelHhh();
        probe_kernel == nullptr || cudaFuncGetAttributes(&attr, probe_kernel) != cudaSuccess) {
      (void)cudaGetLastError();
      fp8_prompt_moe_compiled = false;
    } else {
      const int effective_version = attr.ptxVersion > 0 ? attr.ptxVersion : attr.binaryVersion;
      fp8_prompt_moe_compiled = effective_version >= 89;
    }
  }
  auto result = std::unique_ptr<LaunchContext>(new LaunchContext(
      device, execution, stream, *native, locks, sm_count, static_cast<std::uint64_t>(l2_cache),
      UpstreamCcClass(features), arch, features, fp8_prompt_moe_compiled));
  result->needs_zero_ = defer_zero;
  return result;
}

LaunchContext::LaunchContext(int device, providers::DeviceExecution& execution,
                             providers::StreamId stream, providers::NativeStream native,
                             std::uint64_t locks, int sm_count, std::uint64_t l2_bytes,
                             CcClass cc_class, std::uint32_t arch, std::uint32_t features,
                             bool fp8_prompt_moe_compiled)
    : device_(device),
      execution_(execution),
      stream_(stream),
      native_(native),
      locks_(locks),
      sm_count_(sm_count),
      l2_bytes_(l2_bytes),
      cc_class_(cc_class),
      arch_(arch),
      features_(features),
      fp8_prompt_moe_compiled_(fp8_prompt_moe_compiled) {}

LaunchContext::~LaunchContext() {
  const std::scoped_lock lock(LockAreasMutex());
  std::vector<std::uint64_t>& areas = LockAreas();
  if (const auto found = std::ranges::find(areas, locks_); found != areas.end()) {
    areas.erase(found);
  }
}

std::expected<void*, KernelFailure> LaunchContext::Begin() {
  if (!on_owner_thread()) {
    return Rejected("an EXL3 launch context is used only on its device driver's thread");
  }
  if (faulted_) {
    return Rejected("the launch context faulted earlier; its stream awaits recovery");
  }
  // The launch is queued work on the stream, which the provider must know
  // of first.
  auto native = execution_.Submission(stream_);
  if (!native) {
    if (native.error().error == providers::ProviderError::kUnknown) {
      faulted_ = true;
      return Fault("the stream faulted: " + native.error().detail);
    }
    return Rejected("the provider refused the stream: " + native.error().detail);
  }
  if (native->handle != native_.handle) {
    return Rejected("the provider's stream changed its native handle");
  }
  // An error left by another runtime call on this thread would be taken
  // for the launch's.
  if (const cudaError_t stale = cudaGetLastError(); stale != cudaSuccess) {
    faulted_ = true;
    return Fault(std::string("a CUDA error before the launch: ") + cudaGetErrorString(stale));
  }
  if (needs_zero_) {
    // Initialization is queued only while running an owned, fenced job, and
    // never into a recording: a capture leaves it owed, and Initialize
    // queues it ahead of the recording's first replay (XM3c), so a plan's
    // capturability does not depend on whether an eager run came first.
    auto* const stream = static_cast<cudaStream_t>(native_.handle);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (const cudaError_t queried = cudaStreamIsCapturing(stream, &status);
        queried != cudaSuccess) {
      (void)cudaGetLastError();
      faulted_ = true;
      return Fault(std::string("reading the stream's capture state failed: ") +
                   cudaGetErrorString(queried));
    }
    if (status == cudaStreamCaptureStatusNone) {
      // Even failure may have queued work, so it faults and retains ownership.
      if (const auto error = cudaMemsetAsync(Pointer(locks_), 0, kLockBytes, stream);
          error != cudaSuccess) {
        (void)cudaGetLastError();
        faulted_ = true;
        return Fault(std::string("initializing EXL3 locks failed: ") + cudaGetErrorString(error));
      }
      needs_zero_ = false;
    }
  }
  return native_.handle;
}

std::expected<void, KernelFailure> LaunchContext::Initialize() {
  if (!on_owner_thread()) {
    return Rejected("an EXL3 launch context is used only on its device driver's thread");
  }
  if (!needs_zero_) return {};
  if (auto begun = Begin(); !begun) return std::unexpected(begun.error());
  if (needs_zero_) return Rejected("the EXL3 lock area cannot be zeroed inside a capture");
  return {};
}

std::expected<void, KernelFailure> LaunchContext::End(std::expected<void, KernelFailure> launched) {
  const cudaError_t error = cudaGetLastError();
  if (!launched) {
    faulted_ = true;
    return Fault(launched.error().detail);
  }
  if (error != cudaSuccess) {
    faulted_ = true;
    return Fault(std::string("the launch left a CUDA error: ") + cudaGetErrorString(error));
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::AfterQueued(
    std::expected<void, KernelFailure> result) {
  if (result || result.error().error == KernelError::kUnknown) {
    return result;
  }
  faulted_ = true;
  return Fault("refused after earlier launches were queued: " + result.error().detail);
}

std::expected<int, KernelFailure> LaunchContext::Coresident(const void* kernel, int threads,
                                                            int shared) {
  if (kernel == nullptr) {
    return Rejected("this build has no such kernel");
  }
  if (const auto found = coresident_.find(kernel); found != coresident_.end()) {
    return found->second;
  }
  int per_sm = 0;
  if (const cudaError_t error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, kernel, threads, static_cast<std::size_t>(shared));
      error != cudaSuccess) {
    (void)cudaGetLastError();
    return Rejected(std::string("the occupancy query failed: ") + cudaGetErrorString(error));
  }
  const int blocks = per_sm * sm_count_;
  coresident_.emplace(kernel, blocks);
  return blocks;
}

std::expected<int, KernelFailure> LaunchContext::GemmCoresident(format::Codebook codebook, int bits,
                                                                int shape, Output output,
                                                                bool half_bit) {
  if (shape < 1 || shape > kShapes) {
    return Rejected(std::format("tile shape {}", shape));
  }
  return Coresident(llmp_exl3::GemmKernel(UpstreamCodebook(codebook), bits, shape,
                                          output == Output::kF32, half_bit),
                    kBlockDim.at(static_cast<std::size_t>(shape)),
                    llmp_exl3::GemmShapeSharedMemory(shape, bits, half_bit, true));
}

std::expected<int, KernelFailure> LaunchContext::MultiGemmCoresident(format::Codebook codebook,
                                                                     int bits, int shape,
                                                                     Output output, bool half_bit) {
  if (shape < 1 || shape > kShapes) {
    return Rejected(std::format("tile shape {}", shape));
  }
  return Coresident(llmp_exl3::MultiGemmKernel(UpstreamCodebook(codebook), bits, shape,
                                               output == Output::kF32, half_bit),
                    kBlockDim.at(static_cast<std::size_t>(shape)),
                    llmp_exl3::GemmShapeSharedMemory(shape, bits, half_bit, false));
}

std::expected<int, KernelFailure> LaunchContext::GemvCoresident(format::Codebook codebook, int bits,
                                                                Output output, int m, int config,
                                                                bool half_bit) {
  return Coresident(llmp_exl3::GemvKernel(UpstreamCodebook(codebook), bits, output == Output::kF32,
                                          m == 1 ? 0 : 1, config, half_bit),
                    GemvThreads(config), 0);
}

std::expected<std::optional<GemvPlan>, KernelFailure> LaunchContext::UpstreamGemv(
    const Weights& weights, Output output, int m) {
  if (!GemvRateCompiled(weights.codebook, weights.bits, weights.half_bit) || m < 1 ||
      m > kGemvMaxRows) {
    return std::optional<GemvPlan>();  // no GEMV instance: upstream keeps the GEMM
  }
  auto narrow = GemvCoresident(weights.codebook, weights.bits, output, m, 0, weights.half_bit);
  if (!narrow) {
    return std::unexpected(narrow.error());
  }
  auto wide = GemvCoresident(weights.codebook, weights.bits, output, m, 1, weights.half_bit);
  if (!wide) {
    return std::unexpected(wide.error());
  }
  return UpstreamGemvPlan(cc_class_, m, weights.k, weights.n, weights.bits,
                          UpstreamCodebook(weights.codebook), *narrow, *wide, weights.half_bit);
}

std::expected<bool, KernelFailure> LaunchContext::TryBatchedGemv(const LinearOperands& first,
                                                                 const GemmPlan& plan,
                                                                 std::span<const Weights> heads,
                                                                 std::uint64_t x_stride,
                                                                 std::uint64_t y_stride) {
  llmp_exl3::Gemv128PdlArgs args{};
  const auto& w = first.weights;
  if (heads.size() < 2 || heads.size() > std::size(args.y) ||
      !PdlGemv128Eligible(first.m, w.bits, w.half_bit, plan.shape))
    return false;
  auto resident = GemmCoresident(w.codebook, w.bits, plan.shape, first.output, w.half_bit);
  if (!resident) return std::unexpected(resident.error());
  args.x = Pointer(first.x);
  args.x_stride = x_stride;
  args.x_is_f32 = first.x_is_f32;
  args.a_had = Pointer(first.a_had);
  args.locks = Pointer(locks_);
  args.size_m = first.m;
  args.size_k = w.k;
  args.count = static_cast<int>(heads.size());
  for (std::size_t i = 0; i < heads.size(); ++i) {
    const auto& h = heads[i];
    if (h.bits != w.bits || h.half_bit != w.half_bit || h.codebook != w.codebook || h.k != w.k ||
        h.n != w.n)
      return false;
    auto slice = first;
    slice.weights = h;
    slice.x += i * x_stride;
    slice.y += i * y_stride;
    slice.a_had += i * static_cast<unsigned>(w.k) * static_cast<unsigned>(first.m) * 2U;
    if (auto valid = CheckGemm(slice, plan, *resident, locks_); !valid)
      return std::unexpected(valid.error());
    args.trellis[i] = Pointer(h.trellis);
    args.suh[i] = Pointer(h.suh);
    args.svh[i] = Pointer(h.svh);
    args.y[i] = Pointer(slice.y);
    args.size_n[i] = h.n;
  }
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  const int status = llmp_exl3::Gemv128PdlLaunch(
      args, w.bits, UpstreamCodebook(w.codebook), first.output == Output::kF32, sm_count_,
      kLockBytes, (features_ & execution::kPdl) != 0U, *stream);
  if (status == 1) return false;
  auto done = End(status == 0 ? std::expected<void, KernelFailure>{}
                              : Fault("batched PDL GEMV launch failed"));
  if (!done) return std::unexpected(done.error());
  return true;
}

std::expected<void, KernelFailure> LaunchContext::Gemm(const LinearOperands& o,
                                                       const GemmPlan& plan) {
  auto coresident =
      GemmCoresident(o.weights.codebook, o.weights.bits, plan.shape, o.output, o.weights.half_bit);
  if (!coresident) {
    return std::unexpected(coresident.error());
  }
  if (auto checked = CheckGemm(o, plan, *coresident, locks_); !checked) {
    return checked;
  }
  if (PdlGemv128EligibleForFeatures(o.m, o.weights.bits, o.weights.half_bit, features_,
                                    kTileM.at(static_cast<std::size_t>(plan.shape)))) {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    llmp_exl3::Gemv128PdlArgs args{};
    args.x = Pointer(o.x);
    args.a_had = Pointer(o.a_had);
    args.locks = Pointer(locks_);
    args.size_m = o.m;
    args.size_k = o.weights.k;
    args.count = 1;
    args.x_is_f32 = o.x_is_f32;
    args.trellis[0] = Pointer(o.weights.trellis);
    args.suh[0] = Pointer(o.weights.suh);
    args.svh[0] = Pointer(o.weights.svh);
    args.y[0] = Pointer(o.y);
    args.size_n[0] = o.weights.n;
    const int status = llmp_exl3::Gemv128PdlLaunch(
        args, o.weights.bits, UpstreamCodebook(o.weights.codebook), o.output == Output::kF32,
        sm_count_, kLockBytes, (features_ & execution::kPdl) != 0U, *stream);
    if (status == 0) {
      return End({});
    }
    if (status == 2) {
      return End(Fault("the PDL GEMV launch failed"));
    }
  }
  if (o.x_is_f32) {
    return Rejected("EXL3 cooperative GEMM requires F16 input");
  }
  const void* kernel =
      llmp_exl3::GemmKernel(UpstreamCodebook(o.weights.codebook), o.weights.bits, plan.shape,
                            o.output == Output::kF32, o.weights.half_bit);
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  // exl3_gemm_kernel(EXL3_GEMM_ARGS).
  void* a = Pointer(o.x);
  void* b = Pointer(o.weights.trellis);
  void* c = Pointer(o.y);
  int size_m = o.m;
  int size_k = o.weights.k;
  int size_n = o.weights.n;
  void* locks = Pointer(locks_);
  void* suh = Pointer(o.weights.suh);
  void* a_had = Pointer(o.a_had);
  void* svh = Pointer(o.weights.svh);
  auto args = Arguments(a, b, c, size_m, size_k, size_n, locks, suh, a_had, svh);
  const int smem =
      llmp_exl3::GemmShapeSharedMemory(plan.shape, o.weights.bits, o.weights.half_bit, true);
  return End(Launched(cudaLaunchCooperativeKernel(
      kernel, dim3(static_cast<unsigned>(plan.blocks)),
      dim3(static_cast<unsigned>(kBlockDim.at(static_cast<std::size_t>(plan.shape)))), args.data(),
      static_cast<std::size_t>(smem), static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::Gemv(const LinearOperands& o,
                                                       const GemvPlan& plan) {
  if (plan.config != 0 && plan.config != 1) {
    return Rejected(std::format("GEMV configuration {}", plan.config));
  }
  if (o.m < 1) {
    return Rejected(std::format("{} rows", o.m));
  }
  auto coresident = GemvCoresident(o.weights.codebook, o.weights.bits, o.output, o.m, plan.config,
                                   o.weights.half_bit);
  if (!coresident) {
    return std::unexpected(coresident.error());
  }
  if (auto checked = CheckGemv(o, plan, *coresident, locks_); !checked) {
    return checked;
  }
  const void* kernel = llmp_exl3::GemvKernel(UpstreamCodebook(o.weights.codebook), o.weights.bits,
                                             o.output == Output::kF32, o.m == 1 ? 0 : 1,
                                             plan.config, o.weights.half_bit);
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  // exl3_gemv_kernel takes exl3_gemm_kernel's arguments (EXL3_GEMM_ARGS).
  void* a = Pointer(o.x);
  void* b = Pointer(o.weights.trellis);
  void* c = Pointer(o.y);
  int size_m = o.m;
  int size_k = o.weights.k;
  int size_n = o.weights.n;
  void* locks = Pointer(locks_);
  void* suh = Pointer(o.weights.suh);
  void* a_had = Pointer(o.a_had);
  void* svh = Pointer(o.weights.svh);
  auto args = Arguments(a, b, c, size_m, size_k, size_n, locks, suh, a_had, svh);
  return End(
      Launched(cudaLaunchCooperativeKernel(kernel, dim3(static_cast<unsigned>(plan.blocks)),
                                           dim3(static_cast<unsigned>(GemvThreads(plan.config))),
                                           args.data(), 0, static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::MultiGemm(const MultiLinearOperands& o,
                                                            const MultiGemmPlan& plan) {
  auto coresident =
      MultiGemmCoresident(o.first.codebook, o.first.bits, plan.shape, o.output, o.first.half_bit);
  if (!coresident) {
    return std::unexpected(coresident.error());
  }
  if (auto checked = CheckMultiGemm(o, plan, *coresident, locks_); !checked) {
    return checked;
  }
  if (PdlGemv128EligibleForFeatures(o.m, o.first.bits, o.first.half_bit, features_,
                                    kTileM.at(static_cast<std::size_t>(plan.shape)))) {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    const std::uint64_t matrix_bytes = static_cast<std::uint64_t>(o.m) *
                                       static_cast<std::uint64_t>(o.first.n) *
                                       static_cast<std::uint64_t>(OutputBytes(o.output));
    llmp_exl3::Gemv128PdlArgs args{};
    args.x = Pointer(o.x);
    args.a_had = Pointer(o.a_had);
    args.locks = Pointer(locks_);
    args.size_m = o.m;
    args.size_k = o.first.k;
    args.count = 2;
    args.trellis[0] = Pointer(o.first.trellis);
    args.suh[0] = Pointer(o.first.suh);
    args.svh[0] = Pointer(o.first.svh);
    args.y[0] = Pointer(o.y);
    args.size_n[0] = o.first.n;
    args.trellis[1] = Pointer(o.second.trellis);
    args.suh[1] = Pointer(o.second.suh);
    args.svh[1] = Pointer(o.second.svh);
    args.y[1] = Pointer(o.y + matrix_bytes);
    args.size_n[1] = o.second.n;
    const int status = llmp_exl3::Gemv128PdlLaunch(
        args, o.first.bits, UpstreamCodebook(o.first.codebook), o.output == Output::kF32, sm_count_,
        kLockBytes, (features_ & execution::kPdl) != 0U, *stream);
    if (status == 0) {
      return End({});
    }
    if (status == 2) {
      return End(Fault("the PDL multi-GEMV launch failed"));
    }
  }
  const void* kernel =
      llmp_exl3::MultiGemmKernel(UpstreamCodebook(o.first.codebook), o.first.bits, plan.shape,
                                 o.output == Output::kF32, o.first.half_bit);
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  // exl3_mgemm_kernel(EXL3_MGEMM_ARGS), as exl3_mgemm_gr passes them for
  // upstream's gated MLP: A (1 × m × k), C (2 × m × n), no indices, weights,
  // range, per-matrix widths or slices, one token.
  void* a = Pointer(o.x);
  void* b_list = Pointer(o.trellis_table);
  void* c = Pointer(o.y);
  int size_m = o.m;
  int size_k = o.first.k;
  int size_n = o.first.n;
  void* locks = Pointer(locks_);
  void* suh_list = Pointer(o.suh_table);
  void* a_had = Pointer(o.a_had);
  void* svh_list = Pointer(o.svh_table);
  void* indices = nullptr;
  void* weights = nullptr;
  int bszm_in = 1;
  int bszm_out = 2;
  int min_index = -1;
  int max_index = -1;
  int num_tokens = 1;
  void* size_n_list = nullptr;
  void* c_list = nullptr;
  void* n_stride_list = nullptr;
  void* had_src_list = nullptr;
  int num_had_src = 0;
  auto args = Arguments(a, b_list, c, size_m, size_k, size_n, locks, suh_list, a_had, svh_list,
                        indices, weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
                        size_n_list, c_list, n_stride_list, had_src_list, num_had_src);
  const int smem =
      llmp_exl3::GemmShapeSharedMemory(plan.shape, o.first.bits, o.first.half_bit, false);
  return End(Launched(cudaLaunchCooperativeKernel(
      kernel, dim3(static_cast<unsigned>(plan.blocks), 1, static_cast<unsigned>(plan.concurrency)),
      dim3(static_cast<unsigned>(kBlockDim.at(static_cast<std::size_t>(plan.shape)))), args.data(),
      static_cast<std::size_t>(smem), static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::PrepareSiblingTables(
    const SiblingLinearOperands& o, const SiblingPlan& plan) {
  if (o.count < 2 || o.count > kMaxSiblings || plan.slices < 2 || plan.slices > kMaxSiblingSlices ||
      o.tables == 0 || (o.tables % 16U) != 0U) {
    return Rejected("invalid sibling EXL3 table arguments");
  }
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  return End(LaunchPrepareSiblingTables(*stream, o, plan));
}

std::expected<void, KernelFailure> LaunchContext::SiblingGemm(const SiblingLinearOperands& o,
                                                              const SiblingPlan& plan,
                                                              bool prepare_tables) {
  const Weights& w0 = o.weights[0];
  auto coresident = MultiGemmCoresident(w0.codebook, w0.bits, plan.shape, o.output, w0.half_bit);
  if (!coresident) {
    return std::unexpected(coresident.error());
  }
  if (auto checked = CheckSiblingGemm(o, plan, *coresident, locks_); !checked) {
    return checked;
  }
  if (o.count >= 1 && o.count <= 4 &&
      PdlGemv128EligibleForFeatures(o.m, w0.bits, w0.half_bit, features_,
                                    kTileM.at(static_cast<std::size_t>(plan.shape)))) {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    llmp_exl3::Gemv128PdlArgs args{};
    args.x = Pointer(o.x);
    args.a_had = Pointer(o.a_had);
    args.locks = Pointer(locks_);
    args.size_m = o.m;
    args.size_k = w0.k;
    args.count = o.count;
    for (int s = 0; s < o.count; ++s) {
      const std::size_t idx = static_cast<std::size_t>(s);
      args.trellis[idx] = Pointer(o.weights[idx].trellis);
      args.suh[idx] = Pointer(o.weights[idx].suh);
      args.svh[idx] = Pointer(o.weights[idx].svh);
      args.y[idx] = Pointer(o.y[idx]);
      args.size_n[idx] = o.weights[idx].n;
    }
    const int status = llmp_exl3::Gemv128PdlLaunch(args, w0.bits, UpstreamCodebook(w0.codebook),
                                                   o.output == Output::kF32, sm_count_, kLockBytes,
                                                   (features_ & execution::kPdl) != 0U, *stream);
    if (status == 0) {
      return End({});
    }
    if (status == 2) {
      return End(Fault("the PDL sibling GEMV launch failed"));
    }
  }
  const void* kernel = llmp_exl3::MultiGemmKernel(
      UpstreamCodebook(w0.codebook), w0.bits, plan.shape, o.output == Output::kF32, w0.half_bit);
  if (prepare_tables) {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    if (auto prepared = End(LaunchPrepareSiblingTables(*stream, o, plan)); !prepared) {
      return prepared;
    }
  }
  auto stream = Begin();
  if (!stream) {
    return prepare_tables ? AfterQueued(std::unexpected(stream.error()))
                          : std::unexpected(stream.error());
  }
  void* a = Pointer(o.x);
  void* b_list = Pointer(o.tables + 0ULL);
  void* c = Pointer(o.y[0]);
  int size_m = o.m;
  int size_k = w0.k;
  int size_n = plan.max_slice_n;
  void* locks = Pointer(locks_);
  void* suh_list = Pointer(o.tables + 256ULL);
  void* a_had = Pointer(o.a_had);
  void* svh_list = Pointer(o.tables + 512ULL);
  void* indices = nullptr;
  void* weights = nullptr;
  int bszm_in = 1;
  int bszm_out = plan.slices;
  int min_index = -1;
  int max_index = -1;
  int num_tokens = 1;
  constexpr std::uint64_t kSlot = 256ULL;
  void* size_n_list = Pointer(o.tables + (4ULL * kSlot));
  void* c_list = Pointer(o.tables + (3ULL * kSlot));
  void* n_stride_list = Pointer(o.tables + (5ULL * kSlot));
  void* had_src_list = Pointer(o.tables + (6ULL * kSlot));
  int num_had_src = o.count;
  auto args = Arguments(a, b_list, c, size_m, size_k, size_n, locks, suh_list, a_had, svh_list,
                        indices, weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
                        size_n_list, c_list, n_stride_list, had_src_list, num_had_src);
  const int smem = llmp_exl3::GemmShapeSharedMemory(plan.shape, w0.bits, w0.half_bit, false);
  auto launched = End(Launched(cudaLaunchCooperativeKernel(
      kernel, dim3(static_cast<unsigned>(plan.blocks), 1, static_cast<unsigned>(plan.slices)),
      dim3(static_cast<unsigned>(kBlockDim.at(static_cast<std::size_t>(plan.shape)))), args.data(),
      static_cast<std::size_t>(smem), static_cast<cudaStream_t>(*stream))));
  return prepare_tables ? AfterQueued(std::move(launched)) : launched;
}

std::expected<void, KernelFailure> LaunchContext::RoutedGemm(const RoutedLinearOperands& o,
                                                             const MultiGemmPlan& plan) {
  auto coresident = MultiGemmCoresident(o.weights.codebook, o.weights.bits, plan.shape, o.output,
                                        o.weights.half_bit);
  if (!coresident) {
    return std::unexpected(coresident.error());
  }
  if (auto checked = CheckRoutedGemm(o, plan, *coresident, locks_); !checked) {
    return checked;
  }
  const void* kernel =
      llmp_exl3::MultiGemmKernel(UpstreamCodebook(o.weights.codebook), o.weights.bits, plan.shape,
                                 o.output == Output::kF32, o.weights.half_bit);
  {
    auto stream = Begin();
    if (!stream) {
      return std::unexpected(stream.error());
    }
    if (auto prepared = End(LaunchPrepareRoutedLinear(*stream, o)); !prepared) {
      return prepared;
    }
  }
  auto stream = Begin();
  if (!stream) {
    return AfterQueued(std::unexpected(stream.error()));
  }
  const int pairs = o.used * o.tokens;
  const bool single_input = (o.x_prepared == 0 && o.tokens == 1 && o.x_lanes == 1);
  void* a = Pointer(o.x_prepared != 0 ? o.x_prepared : o.x);
  void* b_list = Pointer(o.trellis_table);
  void* c = Pointer(o.y);
  int size_m = 1;
  int size_k = o.weights.k;
  int size_n = o.weights.n;
  void* locks = Pointer(locks_);
  void* suh_list = Pointer(o.suh_table);
  void* a_had = Pointer(o.a_had);
  void* svh_list = Pointer(o.svh_table);
  void* indices = nullptr;
  void* weights = nullptr;
  int bszm_in = single_input ? 1 : pairs;
  int bszm_out = pairs;
  int min_index = -1;
  int max_index = -1;
  int num_tokens = 1;
  void* size_n_list = nullptr;
  void* c_list = nullptr;
  void* n_stride_list = nullptr;
  void* had_src_list = nullptr;
  int num_had_src = 0;
  auto args = Arguments(a, b_list, c, size_m, size_k, size_n, locks, suh_list, a_had, svh_list,
                        indices, weights, bszm_in, bszm_out, min_index, max_index, num_tokens,
                        size_n_list, c_list, n_stride_list, had_src_list, num_had_src);
  const int smem =
      llmp_exl3::GemmShapeSharedMemory(plan.shape, o.weights.bits, o.weights.half_bit, false);
  return AfterQueued(End(Launched(cudaLaunchCooperativeKernel(
      kernel, dim3(static_cast<unsigned>(plan.blocks), 1, static_cast<unsigned>(plan.concurrency)),
      dim3(static_cast<unsigned>(kBlockDim.at(static_cast<std::size_t>(plan.shape)))), args.data(),
      static_cast<std::size_t>(smem), static_cast<cudaStream_t>(*stream)))));
}

namespace {
float CoopRate(int bits, bool half_bit) {
  return static_cast<float>(bits) + (half_bit ? 0.5F : 0.0F);
}
std::uint32_t CoopCounters(const MoeCoopOperands& o) {
  return static_cast<std::uint32_t>(
      llmp_exl3::MoeCoopCounterInts(o.slots_max, o.tokens, o.hidden, o.width));
}
// CheckMoeCoop, plus the counters' size: the prepare kernel zeroes every
// counter upstream's formula counts, whatever ctr_bytes says.
std::expected<void, KernelFailure> CheckCoop(const MoeCoopOperands& o) {
  if (auto checked = CheckMoeCoop(o); !checked) return checked;
  if (o.ctr_bytes < static_cast<std::uint64_t>(CoopCounters(o)) * 4U)
    return Rejected(std::format("the fused MoE's counters take {} bytes, not {}",
                                static_cast<std::uint64_t>(CoopCounters(o)) * 4U, o.ctr_bytes));
  return {};
}
llmp_exl3::MoeCoopArgs CoopArgs(const MoeCoopOperands& o) {
  // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
  const auto table = [&](int index) {
    return reinterpret_cast<const std::int64_t*>(o.tables) +
           (static_cast<std::ptrdiff_t>(index) * o.experts);
  };
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  llmp_exl3::MoeCoopArgs a;
  a.x = Pointer(o.x_is_f32 ? o.x_half : o.x);
  a.x_stride = lw;
  a.sel = reinterpret_cast<const int*>(o.sel);
  a.rw = reinterpret_cast<const float*>(o.rw);
  a.bsz = o.tokens;
  a.topk = o.used;
  a.H = lw;
  a.Hi = o.width;
  a.I = o.hidden;
  a.I_logical = lf;
  a.Ho = o.width;
  a.H_out = lw;
  a.g_trellis = table(0);
  a.g_suh = table(1);
  a.g_svh = table(2);
  a.u_trellis = table(3);
  a.u_suh = table(4);
  a.u_svh = table(5);
  a.d_trellis = table(6);
  a.d_suh = table(7);
  a.d_svh = table(8);
  a.g_bias = o.g_bias != 0 ? table(9) : nullptr;
  a.u_bias = o.u_bias != 0 ? table(10) : nullptr;
  a.d_bias = o.d_bias != 0 ? table(11) : nullptr;
  a.bias_f32 = o.bias_f32;
  a.n_local = o.experts;
  a.act = o.act;
  a.act_limit = o.act_limit;
  a.had_g = Pointer(o.had_g);
  a.had_u = Pointer(o.had_u);
  a.gu_g = static_cast<float*>(Pointer(o.gu_g));
  a.gu_u = static_cast<float*>(Pointer(o.gu_u));
  a.act_out = Pointer(o.act_out);
  a.d_out = static_cast<float*>(Pointer(o.d_out));
  a.ctr = static_cast<int*>(Pointer(o.ctr));
  a.slots_max = o.slots_max;
  a.rows_max = o.tokens;
  a.out = static_cast<float*>(Pointer(o.y));
  a.out_stride = lw;
  a.prepare_inline = true;
  a.x_is_f32 = o.x_is_f32;
  a.x_f32 = o.x_is_f32 ? static_cast<const float*>(Pointer(o.x)) : nullptr;
  a.ids = static_cast<const int*>(Pointer(o.ids));
  a.ids_stride = o.ids_stride;
  a.weights_in = static_cast<const float*>(Pointer(o.weights));
  a.weights_stride = o.weights_stride;
  a.scale = o.scale != 0 ? static_cast<const float*>(Pointer(o.scale)) : nullptr;
  for (std::size_t j = 0; j < 3; ++j) {
    a.trellis_base[j] = o.trellis[j];
    a.suh_base[j] = o.suh[j];
    a.svh_base[j] = o.svh[j];
    a.trellis_pitch[j] = o.trellis_pitch[j];
    a.suh_pitch[j] = o.suh_pitch[j];
    a.svh_pitch[j] = o.svh_pitch[j];
  }
  a.g_bias_base = o.g_bias;
  a.u_bias_base = o.u_bias;
  a.d_bias_base = o.d_bias;
  a.tables_out = reinterpret_cast<std::int64_t*>(o.tables);
  a.sel_out = static_cast<int*>(Pointer(o.sel));
  a.rw_out = static_cast<float*>(Pointer(o.rw));
  // NOLINTEND(performance-no-int-to-ptr)
  return a;
}
}  // namespace

std::expected<void, KernelFailure> LaunchContext::PrepareMoeCoop(const MoeCoopOperands& o) {
  if (auto checked = CheckCoop(o); !checked) return checked;
  const int status =
      llmp_exl3::MoeCoopPrepare(CoopRate(o.bits_gu, o.half_gu), CoopRate(o.bits_d, o.half_d),
                                UpstreamCodebook(o.codebook), o.width);
  if (status != 0) {
    (void)cudaGetLastError();
    return Rejected("the fused MoE kernels are not compiled or refused their shared memory");
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::MoeCoop(const MoeCoopOperands& o) {
  if (auto checked = CheckCoop(o); !checked) return checked;
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  const MoeCoopChoices choices = MoeCoopChoicesFor(features_);
  const int status = llmp_exl3::MoeCoopLaunch(
      CoopArgs(o), CoopRate(o.bits_gu, o.half_gu), CoopRate(o.bits_d, o.half_d),
      UpstreamCodebook(o.codebook), sm_count_,
      llmp_exl3::MoeCoopDevice{.narrow_short_k = choices.narrow_short_k, .pdl = choices.pdl},
      *stream);
  if (status == 1) return End(Rejected("the fused MoE refused its launch arguments"));
  return End(status == 0 ? std::expected<void, KernelFailure>{}
                         : Fault("the fused MoE launch failed"));
}

namespace {
int HalfBits(int bits, bool half_bit) { return (2 * bits) + (half_bit ? 1 : 0); }
llmp_exl3::MoeFusedArgs FusedArgs(const MoeFusedOperands& o, std::uint64_t locks) {
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  llmp_exl3::MoeFusedArgs a;
  a.x = Pointer((o.x_is_f32 || lw < o.width) ? o.x_half : o.x);
  // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
  a.count = reinterpret_cast<const std::int64_t*>(o.count);
  a.token_sorted = reinterpret_cast<const std::int64_t*>(o.token_sorted);
  a.weight_sorted = Pointer(o.weight_sorted);
  a.slot_base = reinterpret_cast<const std::int64_t*>(o.slot_base);
  a.tables = reinterpret_cast<const std::int64_t*>(o.tables);
  // NOLINTEND(performance-no-int-to-ptr)
  a.tokens = o.tokens;
  a.topk = o.used;
  a.experts = o.experts;
  a.H = o.width;
  a.I = o.hidden;
  a.H_logical = lw;
  a.I_logical = lf;
  a.act = o.act;
  a.act_limit = o.act_limit;
  a.g_bias = o.g_bias != 0 ? Pointer(o.g_bias) : nullptr;
  a.u_bias = o.u_bias != 0 ? Pointer(o.u_bias) : nullptr;
  a.d_bias = o.d_bias != 0 ? Pointer(o.d_bias) : nullptr;
  a.bias_f32 = o.bias_f32;
  a.groups = o.groups;
  a.rows_max = o.rows_max;
  a.state_g = o.state_g != 0 ? Pointer(o.state_g) : nullptr;
  a.state_u = o.state_u != 0 ? Pointer(o.state_u) : nullptr;
  a.interm_g = o.interm_g != 0 ? Pointer(o.interm_g) : nullptr;
  a.interm_u = o.interm_u != 0 ? Pointer(o.interm_u) : nullptr;
  a.scratch = o.slots != 0 ? Pointer(o.slots) : nullptr;
  a.out = o.heavy_rows == 0 ? Pointer(o.y) : nullptr;
  a.locks = static_cast<int*>(Pointer(locks));
  // NOLINTNEXTLINE(performance-no-int-to-ptr): device address.
  a.order = reinterpret_cast<const int*>(o.order);
  a.count_max = o.heavy_rows;
  a.prompt_xgu = o.prompt_xgu != 0 ? Pointer(o.prompt_xgu) : nullptr;
  a.prompt_xd = o.prompt_xd != 0 ? Pointer(o.prompt_xd) : nullptr;
  a.prompt_items = o.prompt_items != 0 ? Pointer(o.prompt_items) : nullptr;
  a.prompt_waves = o.prompt_waves != 0 ? Pointer(o.prompt_waves) : nullptr;
  a.prompt_counts = o.prompt_counts != 0 ? static_cast<int*>(Pointer(o.prompt_counts)) : nullptr;
  a.prompt_item_cap = o.prompt_item_cap;
  a.fp8_prefill = o.fp8_prefill;
  a.accumulate_out = o.accumulate_out;
  return a;
}
}  // namespace

std::expected<void, KernelFailure> LaunchContext::PrepareMoeFused(const MoeFusedOperands& o) const {
  const int sub = MoeFusedSubChunkTokens(o.tokens, o.used, o.experts, o.width, o.hidden, o.groups,
                                         o.rows_max, l2_bytes_);
  if (auto checked = CheckMoeFused(o, locks_, sub); !checked) return checked;
  const int gu = HalfBits(o.bits_gu, o.half_gu);
  const int d = HalfBits(o.bits_d, o.half_d);
  const int status =
      llmp_exl3::MoeFusedPrepare(gu, gu, d, UpstreamCodebook(o.codebook), o.width, o.hidden);
  if (status != 0) {
    (void)cudaGetLastError();
    return Rejected(
        "the fused prefill MoE kernels are not compiled or refused their shared memory");
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::MoeFused(const MoeFusedOperands& o,
                                                           const HeavyTier* tier) {
  const int sub = MoeFusedSubChunkTokens(o.tokens, o.used, o.experts, o.width, o.hidden, o.groups,
                                         o.rows_max, l2_bytes_);
  if (auto checked = CheckMoeFused(o, locks_, sub); !checked) return checked;
  // Experts above heavy_rows are the heavy tier's: without it they would be dropped.
  if (o.heavy_rows > 0 && (tier == nullptr || tier->run == nullptr))
    return Rejected("the fused prefill MoE's heavy experts have no tier to run them");
  if (o.groups > llmp_exl3::MoeFusedGroups(sm_count_))
    return Rejected(std::format("{} expert groups; the device holds {} co-resident", o.groups,
                                llmp_exl3::MoeFusedGroups(sm_count_)));
  if ((features_ & execution::kF16Mma) == 0U &&
      (o.state_g == 0 || o.state_u == 0 || o.interm_g == 0 || o.interm_u == 0 || o.slots == 0))
    return Rejected("the fused prefill MoE fallback requires F16 MMA or legacy scratch buffers");
  const bool has_hw_fp8 = (features_ & execution::kHwFp8) != 0U && fp8_prompt_moe_compiled_;
  if (o.fp8_prefill && !has_hw_fp8) {
    return Rejected(
        "the FP8 prefill MoE requires hardware FP8 support and an sm_89+ compiled kernel image");
  }
  const int gu = HalfBits(o.bits_gu, o.half_gu);
  const int d = HalfBits(o.bits_d, o.half_d);
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const bool need_x_half = o.x_is_f32 || lw < o.width;
  const std::uint64_t x_elem_bytes = o.x_is_f32 ? 4ULL : 2ULL;
  bool any_queued = false;
  for (int t0 = 0; t0 < o.tokens; t0 += sub) {
    const int bt = std::min(sub, o.tokens - t0);
    MoeFusedOperands sub_o = o;
    sub_o.tokens = bt;
    sub_o.x =
        o.x + (static_cast<std::uint64_t>(t0) * static_cast<std::uint64_t>(lw) * x_elem_bytes);
    sub_o.ids = o.ids + (static_cast<std::uint64_t>(t0) * o.ids_stride);
    sub_o.weights = o.weights + (static_cast<std::uint64_t>(t0) * o.weights_stride);
    sub_o.y = o.y + (static_cast<std::uint64_t>(t0) * static_cast<std::uint64_t>(lw) * 4ULL);
    const std::uint64_t x_half_addr = need_x_half ? sub_o.x_half : sub_o.x;
    const bool chunk_heavy = o.heavy_rows > 0 && bt > o.heavy_rows &&
                             (static_cast<std::uint64_t>(o.used) * static_cast<std::uint64_t>(bt)) >
                                 static_cast<std::uint64_t>(o.heavy_rows);
    if (!chunk_heavy) sub_o.heavy_rows = 0;
    {
      auto stream = Begin();
      if (!stream) {
        return any_queued ? AfterQueued(std::unexpected(stream.error()))
                          : std::unexpected(stream.error());
      }
      auto prepared = End(LaunchPrepareMoeFused(*stream, sub_o));
      if (!prepared) return any_queued ? AfterQueued(prepared) : prepared;
      any_queued = true;
    }
    auto stream = Begin();
    if (!stream) return AfterQueued(std::unexpected(stream.error()));
    if (chunk_heavy && tier->plan != nullptr) {
      bool queued = false;
      if (auto failed = tier->plan(tier->context, bt, x_half_addr, *stream, &queued);
          !failed.empty())
        return AfterQueued(End(Fault(failed)));
    }
    const bool has_pdl = (features_ & execution::kPdl) != 0U;
    const bool has_f16_mma = (features_ & execution::kF16Mma) != 0U;
    bool direct_out = false;
    int status = llmp_exl3::MoeFusedLaunch(FusedArgs(sub_o, locks_), gu, gu, d,
                                           UpstreamCodebook(sub_o.codebook), sm_count_, *stream,
                                           has_pdl, has_f16_mma, &direct_out, has_hw_fp8);
    if (status == 0 && chunk_heavy) {
      bool queued = false;
      // The prepare and fused launches are queued: any failure here is a fault.
      if (auto failed = tier->run(tier->context, bt, x_half_addr, *stream, &queued);
          !failed.empty())
        return AfterQueued(End(Fault(failed)));
    }
    if (status == 0 && !direct_out) {
      status = llmp_exl3::MoeFusedGather(
          static_cast<float*>(Pointer(sub_o.y)), Pointer(sub_o.slots),
          // NOLINTNEXTLINE(performance-no-int-to-ptr): device address.
          reinterpret_cast<const int*>(sub_o.slot_of), bt, sub_o.used, sub_o.width, *stream, lw,
          has_pdl && !chunk_heavy, sub_o.accumulate_out);
    }
    if (status == 1)
      return AfterQueued(Rejected("the fused prefill MoE refused its launch arguments"));
    if (auto done = AfterQueued(End(status == 0 ? std::expected<void, KernelFailure>{}
                                                : Fault("the fused prefill MoE launch failed")));
        !done)
      return done;
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::PrepareMoeCoopMixed(int width) {
  if (width < kHadamardBlock || width > kMaxDimension || width % kHadamardBlock != 0)
    return Rejected("mixed EXL3 MoeCoop: width must be a positive multiple of 128");
  const int status = llmp_exl3::MoeCoopMixedPrepare(width);
  if (status != 0) {
    (void)cudaGetLastError();
    return Rejected(
        "the mixed-K2 mul1 MoeCoop kernels are not compiled or refused their shared memory");
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::MoeCoopMixed(const MoeCoopMixedOperands& o) {
  if (auto checked = CheckMoeCoopMixed(o); !checked) return checked;
  if ((features_ & execution::kF16Mma) == 0U)
    return Rejected("mixed-K2 mul1 MoeCoop requires F16 MMA support");
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  llmp_exl3::MoeCoopArgs a;
  // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
  a.x = o.x_is_f32 ? nullptr : Pointer(o.x);
  a.x_f32 = o.x_is_f32 ? static_cast<const float*>(Pointer(o.x)) : nullptr;
  a.x_is_f32 = o.x_is_f32;
  a.x_stride = lw;
  a.sel = static_cast<const int*>(Pointer(o.ids));
  a.rw = static_cast<const float*>(Pointer(o.weights));
  a.bsz = o.tokens;
  a.topk = o.used;
  a.H = lw;
  a.Hi = o.width;
  a.I = o.hidden;
  a.I_logical = lf;
  a.Ho = o.width;
  a.H_out = lw;
  a.g_trellis = reinterpret_cast<const std::int64_t*>(o.trellis_ptrs[0]);
  a.g_suh = reinterpret_cast<const std::int64_t*>(o.suh_ptrs[0]);
  a.g_svh = reinterpret_cast<const std::int64_t*>(o.svh_ptrs[0]);
  a.u_trellis = reinterpret_cast<const std::int64_t*>(o.trellis_ptrs[1]);
  a.u_suh = reinterpret_cast<const std::int64_t*>(o.suh_ptrs[1]);
  a.u_svh = reinterpret_cast<const std::int64_t*>(o.svh_ptrs[1]);
  a.d_trellis = reinterpret_cast<const std::int64_t*>(o.trellis_ptrs[2]);
  a.d_suh = reinterpret_cast<const std::int64_t*>(o.suh_ptrs[2]);
  a.d_svh = reinterpret_cast<const std::int64_t*>(o.svh_ptrs[2]);
  a.n_local = o.experts;
  a.act = o.act;
  a.act_limit = o.act_limit;
  a.had_g = Pointer(o.had_g);
  a.had_u = Pointer(o.had_u);
  a.gu_g = static_cast<float*>(Pointer(o.gu_g));
  a.gu_u = static_cast<float*>(Pointer(o.gu_u));
  a.act_out = Pointer(o.act_out);
  a.d_out = static_cast<float*>(Pointer(o.d_out));
  a.ctr = static_cast<int*>(Pointer(o.ctr));
  a.slots_max = o.slots_max;
  a.rows_max = o.tokens;
  a.out = static_cast<float*>(Pointer(o.y));
  a.out_stride = lw;
  a.max_k2_gu = o.max_k2_gu;
  a.max_k2_d = o.max_k2_d;
  a.expert_k2_g = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[0]));
  a.expert_k2_u = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[1]));
  a.expert_k2_d = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[2]));
  // NOLINTEND(performance-no-int-to-ptr)
  const MoeCoopChoices choices = MoeCoopChoicesFor(features_);
  const int status = llmp_exl3::MoeCoopMixedLaunch(
      a, sm_count_,
      llmp_exl3::MoeCoopDevice{.narrow_short_k = choices.narrow_short_k, .pdl = choices.pdl},
      *stream);
  if (status == 1) return End(Rejected("the mixed-K2 mul1 MoeCoop refused its launch arguments"));
  return End(status == 0 ? std::expected<void, KernelFailure>{}
                         : Fault("the mixed-K2 mul1 MoeCoop launch failed"));
}

std::expected<void, KernelFailure> LaunchContext::PrepareMoeFusedMixed(int width,
                                                                       int hidden) const {
  const int status = llmp_exl3::MoeFusedMixedPrepare(width, hidden);
  if (status != 0) {
    (void)cudaGetLastError();
    return Rejected(
        "the mixed-K2 mul1 PromptMoE kernels are not compiled or refused their shared memory");
  }
  return {};
}

std::expected<void, KernelFailure> LaunchContext::PrepareMoeFusedRoutingOnly(
    const MoeFusedOperands& sort_o) {
  MoeFusedOperands copy = sort_o;
  copy.trellis[0] = copy.trellis[1] = copy.trellis[2] = 0;
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  return End(LaunchPrepareMoeFused(*stream, copy));
}

void* LaunchContext::AllocPinnedStaging(std::size_t bytes) {
  if (bytes == 0U) return nullptr;
  void* ptr = nullptr;
  if (cudaMallocHost(&ptr, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return ptr;
}

void LaunchContext::FreePinnedStaging(void* ptr) {
  if (ptr != nullptr) (void)cudaFreeHost(ptr);
}

std::expected<void, KernelFailure> LaunchContext::WriteDeviceBytes(std::uint64_t dst,
                                                                   const void* pinned_src,
                                                                   std::size_t bytes) {
  if (dst == 0 || pinned_src == nullptr || bytes == 0) {
    return Rejected("WriteDeviceBytes received null pointer or zero length");
  }
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  return End(Launched(cudaMemcpyAsync(Pointer(dst), pinned_src, bytes, cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::MoeFusedMixed(const MoeFusedMixedOperands& o) {
  if (auto checked = CheckMoeFusedMixed(o); !checked) return checked;
  if ((features_ & execution::kF16Mma) == 0U)
    return Rejected("mixed-K2 mul1 PromptMoE requires F16 MMA support");
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  const int lw = o.logical_width > 0 ? o.logical_width : o.width;
  const int lf = o.logical_hidden > 0 ? o.logical_hidden : o.hidden;
  llmp_exl3::MoeFusedArgs a;
  // NOLINTBEGIN(performance-no-int-to-ptr): device addresses.
  a.x = Pointer(o.x);
  a.count = reinterpret_cast<const std::int64_t*>(o.count);
  a.token_sorted = reinterpret_cast<const std::int64_t*>(o.token_sorted);
  a.weight_sorted = Pointer(o.weight_sorted);
  a.slot_base = reinterpret_cast<const std::int64_t*>(o.slot_base);
  a.tables = reinterpret_cast<const std::int64_t*>(o.tables);
  a.order = o.order != 0 ? reinterpret_cast<const int*>(o.order) : nullptr;
  a.tokens = o.tokens;
  a.topk = o.used;
  a.experts = o.experts;
  a.H = o.width;
  a.I = o.hidden;
  a.H_logical = lw;
  a.I_logical = lf;
  a.act = o.act;
  a.act_limit = o.act_limit;
  a.out = Pointer(o.y);
  a.prompt_xgu = Pointer(o.prompt_xgu);
  a.prompt_xd = Pointer(o.prompt_xd);
  a.prompt_items = Pointer(o.prompt_items);
  a.prompt_waves = Pointer(o.prompt_waves);
  a.prompt_counts = static_cast<int*>(Pointer(o.prompt_counts));
  a.prompt_item_cap = o.prompt_item_cap;
  a.accumulate_out = o.accumulate_out;
  a.expert_k2_g = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[0]));
  a.expert_k2_u = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[1]));
  a.expert_k2_d = static_cast<const std::uint8_t*>(Pointer(o.expert_k2[2]));
  // NOLINTEND(performance-no-int-to-ptr)
  const bool has_pdl = (features_ & execution::kPdl) != 0U;
  bool direct_out = false;
  const int status = llmp_exl3::MoeFusedMixedLaunch(a, sm_count_, *stream, has_pdl, &direct_out);
  if (status == 1) return End(Rejected("the mixed-K2 mul1 PromptMoE refused its launch arguments"));
  return End(status == 0 ? std::expected<void, KernelFailure>{}
                         : Fault("the mixed-K2 mul1 PromptMoE launch failed"));
}

std::expected<void, KernelFailure> LaunchContext::ReconstructBatch(const Weights& w,
                                                                   std::uint64_t dst,
                                                                   std::uint64_t table,
                                                                   unsigned pitch, unsigned count) {
  const void* kernel =
      llmp_exl3::ReconstructHadBatchKernel(UpstreamCodebook(w.codebook), w.bits, w.half_bit);
  if (!kernel || !count || count > pitch || pitch > kMaxRoutedExperts || !table || table % 8 ||
      (features_ & execution::kF16Mma) == 0U)
    return Rejected("invalid batched EXL3 reconstruction");
  if (auto ok = CheckReconstruct({.weights = w, .w = dst, .columns = w.n, .fused = true}); !ok)
    return ok;
  auto stream = Begin();
  if (!stream) return std::unexpected(stream.error());
  void* unpacked = Pointer(dst);
  void* packed = Pointer(table);
  void* suh = Pointer(table + 8ULL * pitch);
  void* svh = Pointer(table + 16ULL * pitch);
  int blocks = w.n / 16;
  std::size_t stride = static_cast<std::size_t>(w.k) * static_cast<unsigned>(w.n);
  auto args = Arguments(unpacked, packed, suh, svh, blocks, stride);
  return End(Launched(cudaLaunchKernel(
      kernel, dim3(static_cast<unsigned>(w.n / 128), static_cast<unsigned>(w.k / 128), count),
      dim3(256), args.data(), 0, static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::Reconstruct(const ReconstructOperands& o) {
  if (auto checked = CheckReconstruct(o); !checked) {
    return checked;
  }
  const void* kernel = o.fused
                           ? llmp_exl3::ReconstructHadKernel(UpstreamCodebook(o.weights.codebook),
                                                             o.weights.bits, o.weights.half_bit)
                           : llmp_exl3::ReconstructKernel(UpstreamCodebook(o.weights.codebook),
                                                          o.weights.bits, o.weights.half_bit);
  if (kernel == nullptr) {
    return Rejected(std::format("no reconstruction kernel for K = {}{}", o.weights.bits,
                                o.weights.half_bit ? ".5" : ""));
  }
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  void* unpacked = Pointer(o.w);
  void* packed = Pointer(o.weights.trellis);
  int packed_blocks_n = o.weights.n / 16;
  int packed_n_offset = o.column / 16;
  const auto columns = static_cast<unsigned>(o.columns / kHadamardBlock);
  if (o.fused) {
    // reconstruct_had_slice: svh pre-offset to the slice's first column.
    void* suh = Pointer(o.weights.suh);
    void* svh = Pointer(o.weights.svh + (static_cast<std::uint64_t>(o.column) * 2));
    auto args = Arguments(unpacked, packed, suh, svh, packed_blocks_n, packed_n_offset);
    return End(Launched(
        cudaLaunchKernel(kernel, dim3(columns, static_cast<unsigned>(o.weights.k / kHadamardBlock)),
                         dim3(256), args.data(), 0, static_cast<cudaStream_t>(*stream))));
  }
  auto args = Arguments(unpacked, packed, packed_blocks_n, packed_n_offset);
  return End(
      Launched(cudaLaunchKernel(kernel, dim3(columns, static_cast<unsigned>(o.weights.k / 16)),
                                dim3(256), args.data(), 0, static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::DenseMxfp8(const DenseMxfp8Operands& o) {
  if (!DenseMxfp8Supported(features_, arch_)) {
    return Rejected(
        "dense EXL3 MXFP8 requires hardware FP8, block-scaled MMA, and a compatible compiled "
        "kernel image");
  }
  if (auto checked = CheckDenseMxfp8(o); !checked) {
    return checked;
  }
  const std::uint64_t needed_ws =
      DenseMxfp8WorkspaceBytes(o.m, o.weights.n, o.weights.k, o.output, sm_count_, device_);
  if (needed_ws > o.workspace_bytes ||
      (needed_ws > 0 && (o.workspace == 0 || o.workspace % 256 != 0))) {
    return Rejected(
        std::format("dense EXL3 MXFP8 workspace {} < required {}", o.workspace_bytes, needed_ws));
  }
  return Run(
      [&](void* stream) { return LaunchDenseMxfp8(stream, device_, sm_count_, features_, o); });
}

std::expected<void, KernelFailure> LaunchContext::Hadamard(const HadamardOperands& o) {
  if (auto checked = CheckHadamard(o); !checked) {
    return checked;
  }
  const void* kernel =
      llmp_exl3::HadamardKernel(o.type == Output::kF32, o.input_scale, !o.input_scale);
  if (kernel == nullptr) {
    return Rejected("no such Hadamard kernel");
  }
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  void* input = Pointer(o.x);
  void* output = Pointer(o.y);
  void* scale = Pointer(o.scale);
  float r_scale = kHadamardScale;
  auto args = Arguments(input, output, scale, r_scale);
  return End(Launched(cudaLaunchKernel(
      kernel,
      dim3(static_cast<unsigned>(o.rows), static_cast<unsigned>(o.columns / kHadamardBlock)),
      dim3(32), args.data(), 0, static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::Bias(const BiasOperands& o) {
  if (auto checked = CheckBias(o); !checked) {
    return checked;
  }
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  void* x = Pointer(o.x);
  void* y = Pointer(o.bias);
  void* z = Pointer(o.y);
  std::uint64_t numel_x =
      static_cast<std::uint64_t>(o.rows) * static_cast<std::uint64_t>(o.columns);
  auto numel_y = static_cast<std::uint64_t>(o.columns);
  const auto blocks = static_cast<unsigned>((numel_x + kAddThreads - 1) / kAddThreads);
  auto args = Arguments(x, y, z, numel_x, numel_y);
  return End(Launched(cudaLaunchKernel(llmp_exl3::AddKernelHhh(), dim3(blocks), dim3(kAddThreads),
                                       args.data(), 0, static_cast<cudaStream_t>(*stream))));
}

std::expected<void, KernelFailure> LaunchContext::WritePointerTable(
    std::uint64_t dst_device_ptr, std::span<const std::uint64_t> words) {
  if (words.empty() || words.size() > 8 || dst_device_ptr == 0 ||
      (dst_device_ptr % alignof(std::uint64_t)) != 0) {
    return Rejected("invalid EXL3 pointer table arguments");
  }
  auto stream = Begin();
  if (!stream) {
    return std::unexpected(stream.error());
  }
  return End(LaunchWritePointerTable(*stream, dst_device_ptr, words));
}

std::expected<PackedCapacity, std::string> QueryPackedCapacity(int device) {
  int current = -1;
  int sms = 0;
  int major = 0;
  int minor = 0;
  cudaError_t error = cudaSuccess;
  if ((error = cudaGetDevice(&current)) != cudaSuccess || current != device ||
      (error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) !=
          cudaSuccess ||
      (error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device)) !=
          cudaSuccess ||
      (error = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device)) !=
          cudaSuccess ||
      sms < 1 ||
      (execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor)) &
       execution::kF16Mma) == 0U) {
    (void)cudaGetLastError();
    return std::unexpected(std::format(
        "packed EXL3 occupancy requires a current compiled CUDA device ({})",
        error != cudaSuccess
            ? std::string(cudaGetErrorName(error))
            : std::format("sm_{}{}, device {} of {}, {} SMs", major, minor, current, device, sms)));
  }
  PackedCapacity result{.arch = static_cast<std::uint32_t>((major * 10) + minor), .sms = sms};
  constexpr auto rates = kCompiledVariants;
  for (std::size_t output = 0; output < 2; ++output)
    for (std::size_t rate = 0; rate < rates.size(); ++rate)
      for (int shape = 1; shape <= kShapes; ++shape)
        for (const bool multi : {false, true}) {
          const void* kernel = multi ? llmp_exl3::MultiGemmKernel(
                                           UpstreamCodebook(rates[rate].codebook), rates[rate].bits,
                                           shape, output != 0, rates[rate].half_bit)
                                     : llmp_exl3::GemmKernel(UpstreamCodebook(rates[rate].codebook),
                                                             rates[rate].bits, shape, output != 0,
                                                             rates[rate].half_bit);
          const int smem = llmp_exl3::GemmShapeSharedMemory(shape, rates[rate].bits,
                                                            rates[rate].half_bit, !multi);
          int per_sm = 0;
          if (kernel != nullptr && smem > 0 &&
              cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) ==
                  cudaSuccess &&
              cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &per_sm, kernel, kBlockDim[static_cast<std::size_t>(shape)],
                  static_cast<std::size_t>(smem)) == cudaSuccess &&
              per_sm > 0 && per_sm <= 32 && sms <= INT32_MAX / per_sm)
            (multi ? result.multi
                   : result.gemm)[output][rate][static_cast<std::size_t>(shape - 1)] = per_sm * sms;
          else
            (void)cudaGetLastError();
        }
  return result;
}

}  // namespace llmp::kernels::exl3
