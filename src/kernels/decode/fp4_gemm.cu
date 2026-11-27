// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-FileCopyrightText: Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: BSD-3-Clause AND Apache-2.0

// fp4_gemm.h Run (slice NV4P): CUTLASS 4.8.1's SM120 block-scaled
// tensor-op GEMM, both operands NVFP4 (the kernel CUTLASS's example 79a
// builds), for sm_121a, with a per-row alpha in the epilogue
// (PerRowLinCombPerRowBiasEltAct, no bias, identity) and an F32 output:
// kernels/ggml/nvfp4_cutlass.cu's configuration (tile 128 x 128 x 256,
// ping-pong, tiles swizzled 8 along N from 4,096 rows), so the same sums.
// With a residual the epilogue's source is C at beta 1: D = 1 · C +
// (alpha · acc + 0), each step one F32 rounding, the product's value then
// the add's; without one beta is 0 and the source is not read. The CUTLASS kernel collective
// configuration adapts NVIDIA CUTLASS 4.7.1 example 79a under BSD-3-Clause
// (LICENSES/BSD-3-Clause.txt, NOTICE).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "kernels/decode/fp4_gemm.h"

namespace llmp::kernels::decode::fp4 {

#if defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

namespace {

using ElementAB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutD = cutlass::layout::RowMajor;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_256>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
constexpr int kAlignAB = 32;  // FP4 elements: 16 bytes

// D = alpha · acc (Plain: ElementC void, the source neither held in shared
// memory nor read: nvfp4_cutlass.cu's kernel) or D = 1 · C + alpha · acc
// (Residual: ElementC float, beta 1). Plain names the persistent tile
// scheduler that void selects (the same scheduler, so the same kernel and
// sums): instantiating with void would emit the very device symbol
// kernels/ggml/nvfp4_cutlass.cu does, whose duplicate in another unit leaves
// one copy without its shared-memory attribute (cudaLaunchKernel's invalid
// argument). A float source at beta 0 is not read either, but its epilogue
// keeps three C stages in shared memory; the plain products take the
// incumbent's configuration exactly.
template <class ElementC, class Scheduler, class ElementD = float>
struct Config {
  static constexpr int kAlignD = std::is_same_v<ElementD, cutlass::bfloat16_t> ? 8 : 4;
  using Fusion = cutlass::epilogue::fusion::PerRowLinCombPerRowBiasEltAct<
      cutlass::epilogue::thread::Identity, ElementD, float, float, float, float>;
  using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, LayoutD, kAlignD,
      ElementD, LayoutD, kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto,
      Fusion>::CollectiveOp;
  using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementAB, LayoutA, kAlignAB,
      ElementAB, LayoutB, kAlignAB, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename Epilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Mainloop,
                                                      Epilogue, Scheduler>;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using ScaleConfig = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using ElementSF = typename Kernel::CollectiveMainloop::ElementSF;
};
using Plain = Config<void, cutlass::gemm::PersistentScheduler, float>;
using PlainBf16 = Config<void, cutlass::gemm::PersistentScheduler, cutlass::bfloat16_t>;
using Residual = Config<float, void, float>;

// The rows past which the tiles are swizzled in groups along N, so that a
// wave's tiles share A and B rows in L2 (nvfp4_cutlass.cu's).
constexpr int kSwizzleRows = 4096;
constexpr int kSwizzle = 8;

struct Device {
  int id = 0;
  int sms = 0;
  int major = 0;
};
Device DeviceOf() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return {};
  if (device >= 64) {
    int sms = 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0 ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
      return {.id = device, .sms = 0, .major = 0};
    return {.id = device, .sms = sms, .major = major};
  }
  static std::atomic<int> sms_cache[64]{};
  static std::atomic<int> major_cache[64]{};
  int sms = sms_cache[device].load(std::memory_order_relaxed);
  int major = major_cache[device].load(std::memory_order_relaxed);
  if (sms == 0 || major == 0) {
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sms <= 0 ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
      return {.id = device, .sms = 0, .major = 0};
    sms_cache[device].store(sms, std::memory_order_relaxed);
    major_cache[device].store(major, std::memory_order_relaxed);
  }
  return {.id = device, .sms = sms, .major = major};
}

template <class C>
typename C::Op::Arguments ArgumentsOf(const Gemm& g, const Device& dev) {
  using Kernel = typename C::Kernel;
  using ElementSF = typename C::ElementSF;
  const int m = g.m, n = g.n, k = g.k;
  auto stride_d = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1});
  cute::get<0>(stride_d) = g.ldd;
  auto stride_c = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {m, n, 1});
  cute::get<0>(stride_c) = g.ldc;
  typename C::Op::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<const typename C::Op::ElementA*>(g.a),
       cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, k, 1}),
       static_cast<const typename C::Op::ElementB*>(g.b),
       cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, k, 1}),
       static_cast<const ElementSF*>(g.a_scales),
       C::ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1)),
       static_cast<const ElementSF*>(g.b_scales),
       C::ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1))},
      {{},
       static_cast<const typename C::Op::ElementC*>(g.c),
       stride_c,
       static_cast<typename C::Op::ElementD*>(g.d),
       stride_d}};
  auto& fusion = arguments.epilogue.thread;
  fusion.alpha_ptr = g.alpha;
  fusion.dAlpha = {bool(1), cute::_0{}, 0};  // a vector over m
  fusion.beta = g.c != nullptr ? 1.0f : 0.0f;
  arguments.hw_info.device_id = dev.id;
  arguments.hw_info.sm_count = dev.sms;
  // Swizzle 8 along N from 4,096 rows (measured in NV4-SPEED: 2.12-2.36x on
  // Qwen3.8-27B and Llama 3.3 70B down_proj, 1.81x on 70B gate_proj at 4,096
  // rows; neutral or slower below 4,096).
  if (m >= kSwizzleRows) {
    arguments.scheduler.max_swizzle_size = kSwizzle;
    arguments.scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  }
  return arguments;
}

template <class C>
int RunOf(const Gemm& g, const Device& dev, cudaStream_t stream) {
  const auto arguments = ArgumentsOf<C>(g, dev);
  typename C::Op op;
  cutlass::Status status = op.can_implement(arguments);
  if (status != cutlass::Status::kSuccess) return static_cast<int>(status) + 1;
  // initialize() may queue workspace setup and run() queues the kernel;
  // either failing leaves queued work undetermined, so it is negative.
  status = op.initialize(arguments, g.workspace, stream);
  if (status == cutlass::Status::kSuccess) status = op.run(stream);
  return status == cutlass::Status::kSuccess ? 0 : -(static_cast<int>(status) + 1);
}

// Narrow-M (1 <= m <= 4) W4A4 block-scaled vector kernel: eliminates CUTLASS's
// 128-row TMA tile padding waste on decode (e.g. down_proj 17408 -> 5120 at
// M=1..4) while executing the exact same SM120 hardware instruction
// (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3)
// in the exact same K order and F32 epilogue, with cold-weight L2::evict_first
// streaming and RE-069-safe PDL. Zero workspace, zero SMEM, bit-identical to
// CUTLASS W4A4.
constexpr int kNarrowMaxM = 4;
constexpr int kNarrowWarps = 2;

__device__ __forceinline__ std::uint32_t LoadU32EvictFirst(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  std::uint32_t v;
  asm volatile("ld.global.cs.L2::256B.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const std::uint32_t*>(ptr);
#endif
}

template <bool kResidual, bool kBf16Out>
__global__ void __launch_bounds__(kNarrowWarps * 32)
    Nvfp4BlockScaledVectorKernel(int m, int n, int k, const std::uint8_t* a,
                                 const std::uint8_t* a_scales, const std::uint8_t* b,
                                 const std::uint8_t* b_scales, const float* alpha, const float* c,
                                 std::int64_t ldc, void* d, std::int64_t ldd, bool cold) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  cudaGridDependencySynchronize();
  asm volatile("" : : : "memory");

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = ((static_cast<int>(blockIdx.x) * kNarrowWarps) + warp) * 16;
  if (n0 >= n) {
    cudaTriggerProgrammaticLaunchCompletion();
    return;
  }

  const int group = lane >> 2;  // 0..7
  const int qk = lane & 3;      // 0..3
  const int r0 = n0 + group;
  const int r1 = r0 + 8;
  const int r_sf = n0 + group + (8 * (lane & 1));
  const bool r0_ok = r0 < n;
  const bool r1_ok = r1 < n;
  const bool rsf_ok = r_sf < n;
  const bool a_ok = group < m;

  const std::uint64_t row_bytes = static_cast<std::uint64_t>(k) / 2U;
  const std::uint64_t blocks = static_cast<std::uint64_t>(k) / kBlock;
  const int k_chunks = k / 64;
  const std::uint8_t* b_row0 = r0_ok ? b + (static_cast<std::uint64_t>(r0) * row_bytes) : nullptr;
  const std::uint8_t* b_row1 = r1_ok ? b + (static_cast<std::uint64_t>(r1) * row_bytes) : nullptr;
  const std::uint8_t* a_row = a_ok ? a + (static_cast<std::uint64_t>(group) * row_bytes) : nullptr;

  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;

  constexpr std::uint16_t kZero = 0;
  for (int k64 = 0; k64 < k_chunks; ++k64) {
    const std::uint64_t col_off = static_cast<std::uint64_t>(k64) * 32U;
    const std::uint64_t blk0 = static_cast<std::uint64_t>(k64) * 4U;
    std::uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    std::uint32_t sfa0 = 0;
    if (cold) {
      if (r0_ok) {
        a0 = LoadU32EvictFirst(b_row0 + col_off + (qk * 4));
        a2 = LoadU32EvictFirst(b_row0 + col_off + 16 + (qk * 4));
      }
      if (r1_ok) {
        a1 = LoadU32EvictFirst(b_row1 + col_off + (qk * 4));
        a3 = LoadU32EvictFirst(b_row1 + col_off + 16 + (qk * 4));
      }
      if (rsf_ok) {
        sfa0 = LoadU32EvictFirst(b_scales +
                                 AtomOffset(static_cast<std::uint64_t>(r_sf), blk0, blocks));
      }
    } else {
      if (r0_ok) {
        a0 = *reinterpret_cast<const std::uint32_t*>(b_row0 + col_off + (qk * 4));
        a2 = *reinterpret_cast<const std::uint32_t*>(b_row0 + col_off + 16 + (qk * 4));
      }
      if (r1_ok) {
        a1 = *reinterpret_cast<const std::uint32_t*>(b_row1 + col_off + (qk * 4));
        a3 = *reinterpret_cast<const std::uint32_t*>(b_row1 + col_off + 16 + (qk * 4));
      }
      if (rsf_ok) {
        sfa0 = *reinterpret_cast<const std::uint32_t*>(
            b_scales + AtomOffset(static_cast<std::uint64_t>(r_sf), blk0, blocks));
      }
    }
    std::uint32_t b0 = 0, b1 = 0, sfb0 = 0;
    if (a_ok) {
      b0 = *reinterpret_cast<const std::uint32_t*>(a_row + col_off + (qk * 4));
      b1 = *reinterpret_cast<const std::uint32_t*>(a_row + col_off + 16 + (qk * 4));
      sfb0 = *reinterpret_cast<const std::uint32_t*>(
          a_scales + AtomOffset(static_cast<std::uint64_t>(group), blk0, blocks));
    }
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue4m3 "
        "{%0, %1, %2, %3},"
        "{%4, %5, %6, %7},"
        "{%8, %9},"
        "{%10, %11, %12, %13},"
        "{%14},"
        "{%15, %16},"
        "{%17},"
        "{%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa0), "h"(kZero), "h"(kZero), "r"(sfb0), "h"(kZero), "h"(kZero));
  }

  cudaTriggerProgrammaticLaunchCompletion();

  const int m0 = qk * 2;
  const int m1 = m0 + 1;
  const auto store = [&](int row_m, int col_n, float acc_val) {
    float val = __fmul_rn(alpha[row_m], acc_val);
    if constexpr (kResidual) {
      val = __fadd_rn(val, c[(static_cast<std::int64_t>(row_m) * ldc) + col_n]);
    }
    if constexpr (kBf16Out) {
      static_cast<__nv_bfloat16*>(d)[(static_cast<std::int64_t>(row_m) * ldd) + col_n] =
          __float2bfloat16_rn(val);
    } else {
      static_cast<float*>(d)[(static_cast<std::int64_t>(row_m) * ldd) + col_n] = val;
    }
  };
  if (m0 < m) {
    if (r0_ok) store(m0, r0, d0);
    if (r1_ok) store(m0, r1, d2);
  }
  if (m1 < m) {
    if (r0_ok) store(m1, r0, d1);
    if (r1_ok) store(m1, r1, d3);
  }
#endif
}

template <bool kResidual, bool kBf16Out>
int LaunchNarrowVector(const Gemm& g, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((g.n + (kNarrowWarps * 16) - 1) / (kNarrowWarps * 16)));
  const dim3 block(kNarrowWarps * 32);
  const bool cold = (static_cast<std::uint64_t>(g.n) * (static_cast<std::uint64_t>(g.k) / 2U)) >
                    (4ULL << 20);
  auto fn = Nvfp4BlockScaledVectorKernel<kResidual, kBf16Out>;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.stream = stream;
  config.attrs = &attr;
  config.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(
      &config, fn, g.m, g.n, g.k, static_cast<const std::uint8_t*>(g.a),
      static_cast<const std::uint8_t*>(g.a_scales), static_cast<const std::uint8_t*>(g.b),
      static_cast<const std::uint8_t*>(g.b_scales), g.alpha, g.c, g.ldc, g.d, g.ldd, cold);
  return err == cudaSuccess ? 0 : -static_cast<int>(err);
}

}  // namespace

bool Available() { return true; }

std::size_t Workspace(int m, int n, int k, bool residual, bool bf16_out) {
  if (residual && bf16_out) return 0;
  if (m >= 1 && m <= kNarrowMaxM && k > 0 && k % static_cast<int>(kKMultiple) == 0 && n > 0 &&
      n % 4 == 0)
    return 0;
  const Device dev = DeviceOf();
  static const float kAny = 0.0F;
  const Gemm g{.m = m,
               .n = n,
               .k = k,
               .ldd = n,
               .c = residual ? &kAny : nullptr,
               .ldc = n,
               .bf16_out = bf16_out};
  const std::size_t bytes =
      residual   ? Residual::Op::get_workspace_size(ArgumentsOf<Residual>(g, dev))
      : bf16_out ? PlainBf16::Op::get_workspace_size(ArgumentsOf<PlainBf16>(g, dev))
                 : Plain::Op::get_workspace_size(ArgumentsOf<Plain>(g, dev));
  return (bytes + 255) / 256 * 256;
}

int Run(const Gemm& gemm, void* stream) {
  const Device dev = DeviceOf();
  if (dev.sms <= 0) return 1;
  if (gemm.c != nullptr && gemm.bf16_out) return 1;
  if (gemm.bf16_out && (gemm.n % 8 != 0 || gemm.ldd % 8 != 0)) return 1;
  auto* s = static_cast<cudaStream_t>(stream);
  if (gemm.m >= 1 && gemm.m <= kNarrowMaxM && gemm.k > 0 &&
      gemm.k % static_cast<int>(kKMultiple) == 0 && gemm.n > 0 && gemm.n % 4 == 0) {
    if (dev.major < 12) return 1;
    if (gemm.c != nullptr) return LaunchNarrowVector<true, false>(gemm, s);
    return gemm.bf16_out ? LaunchNarrowVector<false, true>(gemm, s)
                         : LaunchNarrowVector<false, false>(gemm, s);
  }
  if (gemm.c != nullptr) return RunOf<Residual>(gemm, dev, s);
  return gemm.bf16_out ? RunOf<PlainBf16>(gemm, dev, s) : RunOf<Plain>(gemm, dev, s);
}

#else

bool Available() { return false; }
std::size_t Workspace(int /*m*/, int /*n*/, int /*k*/, bool /*residual*/, bool /*bf16_out*/) {
  return 0;
}
int Run(const Gemm& /*gemm*/, void* /*stream*/) { return 1; }

#endif  // defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

}  // namespace llmp::kernels::decode::fp4
