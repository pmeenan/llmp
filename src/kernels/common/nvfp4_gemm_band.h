// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The measured row band of llmp.nvfp4.gemm.cutlass (a checkpoint-declared
// W4A4 dense product on the GB10), shared by the GEMM's declaration
// (kernels/ggml/capabilities.cc) and the decode family's vector kernels
// (kernels/decode/implementations.cc), which give way to it where it is
// faster: a vector GLU that stayed fused there would keep its two products
// from the GEMM (the fusion forms wherever an implementation takes it).
// Decisions by encoding, shape and device only, never by model.
#ifndef LLMP_KERNELS_COMMON_NVFP4_GEMM_BAND_H_
#define LLMP_KERNELS_COMMON_NVFP4_GEMM_BAND_H_

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <string_view>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"

namespace llmp::kernels {

// The rows from which llmp.nvfp4.gemm.cutlass runs, by the weight's outputs
// N: the smallest measured count from which, at every measured count and
// shape of the class, it ran at least 1.05 times the faster W4A16 product
// over the weight's split layout (vector or tiles), and two of its products
// at least 1.05 times the fused vector GLU, with disjoint ranges, its time
// including the per-call scale atoms (benchmarks/decode_templates --case
// nvfp4_dense on the GB10: F7c's row-bands.json, Llama 4 Scout's and Llama
// 3.3 70B's linears, K 5120 to 28672). From N 5120 (measured 5120, 8192,
// 28672) it won from 4 rows (1.27x to 1.49x, GLUs 1.23x to 1.51x; at 3
// rows K 28672 N 8192 and two GLUs did not); below (measured N 1024) from 5
// (at 4 rows K 5120 N 1024 lost, 0.84x).
inline constexpr std::uint64_t kNvfp4GemmWideOutputs = 5120;
// NV4-SPEED: on stored scale atoms with K <= 8,192, StagedAtomsKernel beats
// the W4A4 GEMM at 4 rows (qwen27 gate/up 459 vs 485 us, lm_head 3,087 vs
// 3,211 us, llama70 gate/up 1,146 vs 1,251 us; GB10), while past 8,192 the
// GEMM wins (qwen27 down 217 vs 229 us, llama70 down 636 vs 1,106 us).
// For stored scale atoms with K > 8,192 and N >= 5,120: rows 1..4 take
// W4A8Kernel<W4A8Input::kFp4> (exact declared-W4A4, 218.3 us vs CUTLASS
// 253.2 us on 5120x17408 at M=2), and rows >= 5 take the CUTLASS W4A4 GEMM,
// keeping C1..C4 decode on the same W4A4 precision without padding M=1..4
// into 128-row TMA tiles.
inline constexpr std::uint64_t kNvfp4AtomsVectorMaxK = 8192;
constexpr std::uint64_t Nvfp4GemmMinRows(std::uint64_t outputs,
                                         format::Layout layout = format::Layout::kSplit,
                                         std::uint64_t k = 0) {
  if (layout == format::Layout::kScaleAtoms && k > kNvfp4AtomsVectorMaxK &&
      outputs >= kNvfp4GemmWideOutputs) {
    return 5U;
  }
  if (layout == format::Layout::kScaleAtoms && k != 0 && k <= kNvfp4AtomsVectorMaxK) return 5U;
  return outputs >= kNvfp4GemmWideOutputs ? 4U : 5U;
}

#ifndef LLMP_BLOCK_SCALED_MMA_ARCHITECTURES
#define LLMP_BLOCK_SCALED_MMA_ARCHITECTURES "120a-real,121a-real"
#endif

// Whether a comma-separated CUDA_ARCHITECTURES list (e.g. "121a-real") carries
// compiled SASS for `arch`. Mirrors the compiled-SASS check in capabilities.
inline bool CompiledForBlockScaledMma(std::uint32_t arch) {
  const std::string_view list = LLMP_BLOCK_SCALED_MMA_ARCHITECTURES;
  std::size_t at = 0;
  while (at < list.size()) {
    const std::size_t comma = std::min(list.find(',', at), list.size());
    const std::string_view entry = list.substr(at, comma - at);
    std::uint32_t compiled = 0;
    const auto [end, error] = std::from_chars(entry.data(), entry.data() + entry.size(), compiled);
    if (error == std::errc{} && compiled != 0) {
      const bool specific = end < entry.data() + entry.size() && *end == 'a';
      if (specific ? arch == compiled : (arch / 10 == compiled / 10 && arch >= compiled)) {
        return true;
      }
    }
    at = comma + (comma < list.size() ? 1 : 0);
  }
  return false;
}

// Whether a declared W4A4 product of weight `w` at the query's rows is one
// llmp.nvfp4.gemm.cutlass takes by its device, policy, band and weight (its
// AcceptsNvfp4Gemm's weight-side conditions; the input side is any packed
// F32 activation): the vector kernels refuse such a query so the GEMM, and
// not a fused vector GLU, runs it.
inline bool Nvfp4DeclaredGemmTakes(const execution::CapabilityQuery& q,
                                   const execution::OperandFormat& w) {
  constexpr std::uint32_t kFeatures =
      execution::kHwFp4 | execution::kBlockScaledMma | execution::kTma;
  return CompiledForBlockScaledMma(q.arch) && (q.features & kFeatures) == kFeatures &&
         q.policy.options &&
         std::ranges::contains(*q.policy.options, execution::kDeclaredFp4Inputs) &&
         w.encoding == format::Encoding::kNvfp4 &&
         (w.layout == format::Layout::kSplit || w.layout == format::Layout::kScaleAtoms) &&
         w.params.tensor_scale && w.params.fp4_inputs && w.stacked == 1 && w.ne[2] <= 1 &&
         w.ne[3] <= 1 && w.ne[0] % 64 == 0 && w.ne[1] % 4 == 0 &&
         (!w.memory || (!w.memory->is_view && w.memory->view_offset == 0)) &&
         q.rows >= Nvfp4GemmMinRows(w.ne[1], w.layout, w.ne[0]);
}

}  // namespace llmp::kernels

#endif  // LLMP_KERNELS_COMMON_NVFP4_GEMM_BAND_H_
