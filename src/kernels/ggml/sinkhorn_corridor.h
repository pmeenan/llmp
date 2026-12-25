// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Fused 4-stream Sinkhorn hyper-connection corridor:
//   optional HcPost -> RmsNorm(4 * W) -> fn[4 * W, 24] -> Sinkhorn(20 iters) ->
//   HcPre -> RmsNorm(W) * norm
// producing packed F32 outputs in a single byte-aligned blob tensor so
// downstream HcPost / Attention / FFN readers need no contiguous copy steps.
//
// Two schedule regimes, chosen by measured hardware crossover (and explicit
// schedule selection for unit benchmarks):
// - Split-K decode/verify (`tokens <= crossover`): saturates all SMs across
//   the 4 * W feature dimension for `fn` and optionally `HcPre` + `RmsNorm`
//   with programmatic dependent launch (PDL) when supported by the device.
// - Multi-row prefill corridor (`tokens > crossover`): one single-kernel pass
//   per token strip keeping `H_out` L2-resident and eliding `normalized` and
//   `folded` DRAM traffic entirely.

#ifndef LLMP_KERNELS_GGML_SINKHORN_CORRIDOR_H_
#define LLMP_KERNELS_GGML_SINKHORN_CORRIDOR_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

class LaunchContext;

inline constexpr std::string_view kSinkhornPreCorridorName = "llmp.hc.sinkhorn_pre_corridor";
inline constexpr std::string_view kSinkhornPostPreCorridorName =
    "llmp.hc.sinkhorn_post_pre_corridor";

inline constexpr std::uint32_t kSinkhornCorridorStreams = 4;
inline constexpr std::uint32_t kSinkhornCorridorMixes =
    kSinkhornCorridorStreams * (kSinkhornCorridorStreams + 2);

struct SinkhornCorridorParams {
  float rms_eps = 0.0F;
  float hc_eps = 0.0F;
  std::uint32_t streams = kSinkhornCorridorStreams;
  std::uint32_t iterations = 0;
  std::uint32_t has_post = 0;
  std::uint32_t f16_normed = 0;  // 0: F32, 1: F16, 2: Dual (F32 + F16)
  std::uint32_t bf16_h_out = 0;  // 0: F32 h_out, 1: BF16 h_out (only valid when has_post != 0)
  // 0: off
  // 1: replace primary `normed` with MXFP8 (F16-rounded source when f16_normed == 1, else F32)
  // 2: keep primary `normed` and add MXFP8 (same quantization source as 1)
  // 3: dual_normed only: replace `normed_f16` with MXFP8 (F16-rounded source)
  // 4: dual_normed only: keep `normed` + `normed_f16` and add MXFP8 (F16-rounded source)
  std::uint32_t mxfp8_normed = 0;
};
static_assert(sizeof(SinkhornCorridorParams) == 32);

struct SinkhornCorridorLayout {
  std::uint64_t width = 0;
  std::uint64_t streams = kSinkhornCorridorStreams;
  std::uint64_t mixes = kSinkhornCorridorMixes;
  std::uint64_t rows = 0;
  bool has_post = false;
  bool f16_normed = false;
  bool dual_normed = false;
  bool bf16_h_out = false;
  bool mxfp8_normed = false;
  bool dual_mxfp8_normed = false;
  std::uint64_t h_off = 0;             // [W, 4, T] F32 or BF16 (only valid when has_post == true)
  std::uint64_t normed_off = 0;        // [W, T] F32 or F16 (256-byte aligned)
  std::uint64_t normed_f16_off = 0;    // [W, T] F16 when dual_normed == true (256-byte aligned)
  std::uint64_t normed_mxfp8_off = 0;  // MXFP8 RowsLayout codes (256-byte aligned)
  std::uint64_t normed_mxfp8_scales_off = 0;  // MXFP8 RowsLayout swizzled E8M0 scales
  std::uint64_t post_off = 0;                 // [4, T] F32
  std::uint64_t comb_off = 0;                 // [4, 4, T] F32
  std::uint64_t next_pre_off = 0;             // [4,T] F32 for shifted inputs
  std::uint64_t output_bytes = 0;
};

// Schedule selector for automated tuning / ablation benchmarks; `kAuto` picks
// the measured crossover winner based on queried device capabilities and `rows`.
enum class SinkhornCorridorSchedule : std::uint8_t {
  kAuto,
  kPrefillStrip4,
  kPrefillStrip8,
  kPrefillStrip16,
  kSplitKSingleFinish,
  kSplitKMultiSmFinish,
};

// Computes packed 256-byte-aligned output blob offsets, or nullopt on invalid /
// overflowing dimensions. Supports any positive width, rows, and 4 streams.
std::optional<SinkhornCorridorLayout> SinkhornCorridorShape(
    std::uint64_t width, std::uint64_t streams, std::uint64_t rows, bool has_post,
    bool f16_normed = false, bool dual_normed = false, bool bf16_h_out = false,
    std::uint32_t mxfp8_normed = 0, bool shifted = false);

bool SinkhornCorridorWeightType(ggml_type type);

// Metadata-only custom node constructors (implemented in llmp_ops.cc alongside
// LlmpOp::kSinkhornCorridor tag registration).
ggml_tensor* SinkhornCorridorInit(ggml_context* context, ggml_tensor* x, ggml_tensor* fn,
                                  ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                  const SinkhornCorridorParams& params,
                                  ggml_tensor* previous = nullptr);

ggml_tensor* SinkhornCorridorPost(ggml_context* context, ggml_tensor* y, ggml_tensor* residual,
                                  ggml_tensor* post_in, ggml_tensor* comb_in, ggml_tensor* fn,
                                  ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                  const SinkhornCorridorParams& params,
                                  ggml_tensor* y_add = nullptr);

// Wrapper around SinkhornCorridorInit that sizes an unallocated blob tensor
// to match `params.mxfp8_normed` when direct MXFP8 normed output is active.
ggml_tensor* SinkhornCorridorInitCompact(ggml_context* context, ggml_tensor* x, ggml_tensor* fn,
                                         ggml_tensor* scale, ggml_tensor* base, ggml_tensor* norm,
                                         const SinkhornCorridorParams& params);

// Wrapper around SinkhornCorridorPost that sizes an unallocated blob tensor
// to match `params.bf16_h_out` and `params.mxfp8_normed` when active.
ggml_tensor* SinkhornCorridorPostCompact(ggml_context* context, ggml_tensor* y,
                                         ggml_tensor* residual, ggml_tensor* post_in,
                                         ggml_tensor* comb_in, ggml_tensor* fn, ggml_tensor* scale,
                                         ggml_tensor* base, ggml_tensor* norm,
                                         const SinkhornCorridorParams& params,
                                         ggml_tensor* y_add = nullptr);

SinkhornCorridorParams SinkhornCorridorParamsOf(const ggml_tensor* node);

std::expected<void, KernelFailure> CheckSinkhornCorridor(const ggml_tensor* node);

// Pool scratch bytes drawn by RunSinkhornCorridor on `launch`'s device
// (0 bytes for prefill; small reduction buffer for Split-K decode).
std::expected<std::uint64_t, KernelFailure> PlanSinkhornCorridor(const LaunchContext& launch,
                                                                 const ggml_tensor* node);

std::expected<void, KernelFailure> RunSinkhornCorridor(LaunchContext& launch, ggml_tensor* node);

// Explicit schedule variant used by unit tests / microbenchmarks to compare
// decode Split-K vs multi-row prefill schedules across token counts.
std::expected<void, KernelFailure> RunSinkhornCorridorWithSchedule(
    LaunchContext& launch, ggml_tensor* node, SinkhornCorridorSchedule schedule);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_SINKHORN_CORRIDOR_H_
