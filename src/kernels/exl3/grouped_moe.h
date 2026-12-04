// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The grouped routed EXL3 product for prefill-sized MoE steps (slice
// D2f-2b), CUDA builds only; this header holds no CUDA or CUTLASS type.
// Op::kMatMulId over EXL3 experts read in place (expert e's trellis, suh
// and svh at `base + e * pitch`), as ExLlamaV3's batched reconstruct tier
// runs its heavy experts: the pairs grouped by expert instead of one GEMV a
// (token, expert) pair, each expert's weights reconstructed once to F16 and
// multiplied with all its rows.
//
// Everything is built on the device from the router's IDs, with no host
// round trip, so the launches capture into a graph:
//   1. one block counts each expert's pairs, writes the experts' row
//      offsets (`offsets`, experts + 1 entries, ascending expert order,
//      empty experts an empty run), each sorted row's input row
//      (`pair_rows`: its token, or its pair where every pair has its own
//      input row) and each pair's sorted row (`slot_of`, -1 for a pair whose
//      ID lies outside [0, experts));
//   2. the input rows gathered to F16 in sorted order (`a`, RN rounding as
//      the native input conversion), and the per-expert pointer tables;
//   3. per batch of `batch` experts: upstream's reconstruct_had_batch_kernel
//      writes the batch's weights [k, n] (x · w, suh and svh applied) to
//      `w`, a small kernel the batch's group arguments, and CUTLASS's grouped
//      GEMM (F16 inputs, F32 accumulation and output, an empty group skipped)
//      writes each group's rows to `ys`;
//   4. every pair's output row copied from its sorted row (`ys`), converted
//      to the output's type; a dropped pair's row is zeros.
// A row's value depends only on its input row and its expert's weights (no
// split-k; a tile's rows accumulate in the same k order), so the product
// does not depend on how the pairs are grouped, but its arithmetic is not
// the per-pair path's: it is declared not row-invariant.
#ifndef LLMP_KERNELS_EXL3_GROUPED_MOE_H_
#define LLMP_KERNELS_EXL3_GROUPED_MOE_H_

#include <cstdint>
#include <string>

namespace llmp::kernels::exl3::grouped {

inline constexpr std::uint64_t kAlign = 256;
// Fallback bound for the reconstructed weights of one batch when device L2
// size is unknown (2/3 of 24 MiB = 16 MiB on GB10; at runtime BatchExperts
// scales this to 2/3 of the queried device L2 cache size).
inline constexpr std::uint64_t kWeightBatchBytes = 16ULL << 20;
inline constexpr int kMaxExperts = 4096;

constexpr std::uint64_t AlignUp(std::uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Experts a reconstruction batch: as few equal batches as the L2 weight budget
// allows (2/3 of l2_bytes when known, else kWeightBatchBytes; at least 1).
constexpr int BatchExperts(int experts, int k, int n, std::uint64_t l2_bytes = 0) {
  const std::uint64_t budget = l2_bytes > 0U ? (l2_bytes * 2U) / 3U : kWeightBatchBytes;
  const std::uint64_t one = static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(n) * 2U;
  std::uint64_t fit = 1;
  if (one != 0 && budget / one >= 1) {
    fit = budget / one;
  }
  const auto e = static_cast<std::uint64_t>(experts < 1 ? 1 : experts);
  const std::uint64_t batches = (e + fit - 1) / fit;
  return static_cast<int>((e + batches - 1) / batches);
}

enum class OutputType : std::uint8_t { kF32, kF16, kBF16 };

struct Layout {
  std::uint64_t offsets = 0, slot_of = 0, pair_rows = 0, tables = 0, problems = 0, ptrs = 0,
                lds = 0, a = 0, ys = 0, w = 0, total = 0;
};

constexpr Layout ScratchLayout(int experts, int used, int tokens, int k, int n, int batch,
                               OutputType y_type = OutputType::kF32) {
  const std::uint64_t pairs = static_cast<std::uint64_t>(used) * static_cast<std::uint64_t>(tokens);
  const auto e = static_cast<std::uint64_t>(experts);
  const auto b = static_cast<std::uint64_t>(batch);
  const std::uint64_t ys_elem = y_type == OutputType::kBF16 ? 2U : 4U;
  Layout l;
  std::uint64_t at = 0;
  const auto take = [&at](std::uint64_t bytes) {
    const std::uint64_t here = at;
    at += AlignUp(bytes);
    return here;
  };
  l.offsets = take((e + 1) * 4U);
  l.slot_of = take(pairs * 4U);
  l.pair_rows = take(pairs * 4U);
  l.tables = take(3U * e * 8U);  // trellis, suh, svh pointers of every expert
  l.problems = take(b * 12U);    // GemmCoord (m, n, k) a group
  l.ptrs = take(3U * b * 8U);    // A, B, D pointers a group
  l.lds = take(3U * b * 8U);     // lda, ldb, ldd a group
  l.a = take(pairs * static_cast<std::uint64_t>(k) * 2U);
  l.ys = take(pairs * static_cast<std::uint64_t>(n) * ys_elem);
  l.w = take(b * static_cast<std::uint64_t>(k) * static_cast<std::uint64_t>(n) * 2U);
  l.total = at;
  return l;
}

struct Operands {
  std::uint64_t trellis = 0, suh = 0, svh = 0;  // expert 0's parts
  std::uint64_t trellis_pitch = 0, suh_pitch = 0, svh_pitch = 0;
  int k = 0, n = 0, experts = 0;
  std::uint64_t ids = 0;         // I32 [used, tokens]
  std::uint64_t ids_stride = 0;  // elements between tokens' IDs
  int used = 0, tokens = 0;
  std::uint64_t x = 0;  // [k, x_lanes, tokens], F32 or F16, packed
  int x_lanes = 1;      // 1 (a token's row for all its pairs) or used
  bool x_f32 = true;
  std::uint64_t y = 0;  // [n, used, tokens], F32, F16 or BF16, packed
  OutputType y_type = OutputType::kF32;
  int batch = 0;  // BatchExperts(experts, k, n, l2_bytes)
  std::uint64_t l2_bytes = 0;
  std::uint64_t scratch = 0;  // ScratchLayout(...).total bytes, 256-byte aligned
  std::uint64_t scratch_bytes = 0;
  const void* reconstruct = nullptr;  // reconstruct_had_batch_kernel for the weights' rate
};

// Co-resident blocks per SM for the 128x128x32 and 64x128x32 grouped GEMMs
// (F32 output and BF16 output).
struct GemmBlocks {
  int m128 = 0;
  int m64 = 0;
  int bf16_128 = 0;
  int bf16_64 = 0;
};

// Host checks of the operands (bounds, alignment, scratch coverage).
std::string Check(const Operands& operands);
// Opts the GEMM kernels into their shared memory and writes their co-resident
// blocks a multiprocessor, or returns false on failure. Call before any capture.
bool Prepare(GemmBlocks* blocks);
// Queues the product on `stream` (a cudaStream_t). Returns "" or the
// failure; `queued` tells whether any work was queued before it.
std::string Run(const Operands& operands, int sms, GemmBlocks blocks, void* stream, bool* queued);

}  // namespace llmp::kernels::exl3::grouped

#endif  // LLMP_KERNELS_EXL3_GROUPED_MOE_H_
