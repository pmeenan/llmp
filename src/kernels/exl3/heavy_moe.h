// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The heavy-expert tier of the fused EXL3 MoE prefill (slice D2f-2e), CUDA
// builds only; this header holds no CUDA or CUTLASS type.
//
// ExLlamaV3's caller (block_sparse_mlp.py) runs an expert with up to
// `fused_rows` routed rows in its fused MoE kernel and the experts above it
// through its batched reconstruct tier (moe_batch_recon.py): the expert's
// weights reconstructed to F16 once and multiplied with all its rows by a
// library GEMM. The fused kernel multiplies an expert's rows in 16- to 64-row
// tiles inside one expert group, so a heavily routed expert holds its group
// for many passes while the rest of the device idles at the call's tail; the
// GEMM over reconstructed weights fills the device instead.
//
// Here the fused prefill MoE (LaunchContext::MoeFused) clamps its row tiers
// to `rows` (MoeFusedArgs::count_max) and this tier takes every expert routed
// more than `rows` rows, after the fused preparation (its counts, slots,
// sorted tokens and weights, pointer tables and F16 input) and before the
// slot gather. Everything is decided on the device (no host round trip):
//   1. one block lists the heavy experts (count > rows) in expert order, their
//      number (`live`) and their pointer tables;
//   2. each heavy expert's input rows are gathered into its own F32 slot rows
//      (which its down product overwrites last) as two F16 slabs, rotated into
//      gate's and up's bases as the fused kernel rotates them (suh, H128);
//   3. per batch of `batch` list entries, a launch for every batch the call
//      could fill (the most experts above `rows` its assignments allow):
//      gate and up reconstructed to F16 in the rotated basis (exact; upstream's
//      EXL3_MOE_RECON_FOLDED=0 form: folding the rotations into the weights
//      rounds them and about doubles the product's error), one CUTLASS grouped
//      GEMM for both (F32 accumulation, F16 out), the fused kernel's step
//      between its products (output rotations, GLU, down's input rotation),
//      down reconstructed into gate's slab, a grouped GEMM into each row's F32
//      slot, and down's output rotation times the row's routing weight. Entries
//      past `live` reconstruct nothing and are empty GEMM problems.
// A row's value depends only on its input row, its weight and its expert's
// weights (no split-k), so it does not depend on the batching, but it is not
// the fused kernel's arithmetic: like the fused MoE, not row-invariant.

#ifndef LLMP_KERNELS_EXL3_HEAVY_MOE_H_
#define LLMP_KERNELS_EXL3_HEAVY_MOE_H_

#include <algorithm>
#include <cstdint>
#include <string>

namespace llmp::kernels::exl3::heavy {

inline constexpr std::uint64_t kAlign = 256;
// A batch's reconstructed gate and up weights are bounded by this many bytes
// (half the prior 128 MiB slab: cuts scratch and L2 thrash without multiplying
// eager host launches; Wave 36C measured 12 MiB and 18 MiB slabs regressing
// Gemma-4 26B A4B PF8K by -8.3% and -5.9% due to empty-batch launch overhead
// and reduced inter-expert GEMM occupancy), unless one expert alone is larger:
// then one expert a batch. Down reuses gate's slab.
inline constexpr std::uint64_t kWeightBatchBytes = 64ULL << 20;
inline constexpr int kMaxBatch = 32;

constexpr std::uint64_t AlignUp(std::uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

// Experts a batch: as many as max(kWeightBatchBytes, l2_bytes) holds, at least
// 1, at most kMaxBatch and the expert count.
constexpr int BatchExperts(int experts, int width, int hidden, std::uint64_t l2_bytes = 0) {
  const std::uint64_t budget = std::max(kWeightBatchBytes, l2_bytes);
  const std::uint64_t one =
      4U * static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(hidden);
  std::uint64_t fit = one == 0 ? 1 : budget / one;
  fit = std::max<std::uint64_t>(fit, 1);
  if (fit > static_cast<std::uint64_t>(kMaxBatch)) fit = kMaxBatch;
  const auto e = static_cast<std::uint64_t>(experts < 1 ? 1 : experts);
  return static_cast<int>(fit < e ? fit : e);
}
// The most experts a call can route above `rows` rows.
constexpr int MaxHeavy(int experts, std::uint64_t assignments, int rows) {
  if (rows < 1) return 0;
  const std::uint64_t most = assignments / (static_cast<std::uint64_t>(rows) + 1U);
  const auto e = static_cast<std::uint64_t>(experts < 0 ? 0 : experts);
  return static_cast<int>(most < e ? most : e);
}
constexpr int Batches(int experts, std::uint64_t assignments, int rows, int batch) {
  const int most = MaxHeavy(experts, assignments, rows);
  return batch < 1 ? 0 : (most + batch - 1) / batch;
}

struct Layout {
  std::uint64_t list = 0, live = 0, live2 = 0, tables = 0, gu_packed = 0, batch_slot = 0,
                problems_gu = 0, ptrs_gu = 0, lds_gu = 0, problems_d = 0, ptrs_d = 0, lds_d = 0,
                a_g = 0, a_u = 0, g = 0, u = 0, w = 0, total = 0;
};
constexpr Layout ScratchLayout(int experts, std::uint64_t assignments, int width, int hidden,
                               int batch) {
  const auto e = static_cast<std::uint64_t>(experts);
  const auto b = static_cast<std::uint64_t>(batch);
  const auto w = static_cast<std::uint64_t>(width);
  const auto f = static_cast<std::uint64_t>(hidden);
  Layout l;
  std::uint64_t at = 0;
  const auto take = [&at](std::uint64_t bytes) {
    const std::uint64_t here = at;
    at += AlignUp(bytes);
    return here;
  };
  l.list = take(e * 4U);
  l.live = take(4U);
  l.live2 = take(4U);
  l.tables = take(9U * e * 8U);                      // g, u, d x trellis, suh, svh, by list entry
  l.gu_packed = take(2U * e * 8U);                   // interleaved [gate, up] trellis ptrs
  l.batch_slot = take(b * 8U);                       // per-batch row offsets into a_g/a_u/g/u
  l.problems_gu = take(2U * b * 12U);                // GemmCoord (m, n, k): gate's, then up's
  l.ptrs_gu = take(std::uint64_t{3} * 2U * b * 8U);  // A, B, D pointers
  l.lds_gu = take(std::uint64_t{3} * 2U * b * 8U);   // lda, ldb, ldd
  l.problems_d = take(b * 12U);
  l.ptrs_d = take(3U * b * 8U);
  l.lds_d = take(3U * b * 8U);
  l.a_g = take(assignments * w * 2U);  // F16, packed per batch: rotated gate inputs
  l.a_u = take(assignments * w * 2U);  // F16, packed per batch: rotated up inputs
  l.g = take(assignments * f * 2U);    // F16, packed per batch: gate's output, then the GLU's
  l.u = take(assignments * f * 2U);    // F16, packed per batch: up's output
  l.w = take(2U * b * w * f * 2U);     // gate's slabs (down's after the GLU), up's slabs
  l.total = at;
  return l;
}

struct Operands {
  int experts = 0, width = 0, hidden = 0, used = 0, tokens = 0;
  int logical_width = 0, logical_hidden = 0;  // 0 means width / hidden
  int act = 0;                                // 0 SiLU, 1 tanh GELU, 3 swiglu_oai, 6 swiglu_clamp
  float act_limit = 0.0F;
  std::uint64_t g_bias = 0, u_bias = 0, d_bias = 0;  // F16/F32 [logical_dim, experts], or 0
  bool bias_f32 = false;
  int rows = 0;   // experts above this many rows are this tier's
  int batch = 0;  // BatchExperts(experts, width, hidden, l2_bytes)
  std::uint64_t l2_bytes = 0;
  // The fused preparation's (MoeFusedOperands): I64 counts [experts + 1],
  // I64 first slots [experts], I64 sorted tokens and F16 sorted weights
  // [used * tokens], the 9 x experts pointer tables, the F16 input
  // [tokens, width] and the F16 slots [used * tokens, width].
  std::uint64_t count = 0, slot_base = 0, token_sorted = 0, weight_sorted = 0, tables = 0,
                x_half = 0, slots = 0;
  std::uint64_t scratch = 0;  // ScratchLayout(...).total bytes, 256-byte aligned
  std::uint64_t scratch_bytes = 0;
  // llmp_reconstruct_live_kernel (patch 0012) at gate/up's and down's rates.
  const void* reconstruct_gu = nullptr;
  const void* reconstruct_d = nullptr;
};

// Co-resident blocks per SM for the 128x128x32 and 64x128x32 gate/up and down GEMMs.
struct GemmBlocks {
  int gu_128 = 0;
  int d_128 = 0;
  int gu_64 = 0;
  int d_64 = 0;
};

// Host checks of the operands (bounds, alignment, scratch coverage).
std::string Check(const Operands& operands);
// Opts the GEMM kernels into their shared memory and writes the co-resident
// blocks a multiprocessor of the F16-output (gate/up) and F32-output (down)
// GEMMs (128x128x32 and 64x128x32), or returns false. Call before any capture.
bool Prepare(GemmBlocks* blocks);
// Queues PlanKernel (and optional async D2H of `live` into pinned `host_live`
// with `ready_event` recorded on `stream`) so the fused kernel can execute on
// the GPU while the host learns the exact heavy expert count.
std::string Plan(const Operands& operands, void* stream, bool* queued,
                 std::int32_t* host_live = nullptr, void* ready_event = nullptr);
// Runs the heavy batches prepared by Plan(). When `host_live` and `ready_event`
// are non-null (and the stream is not capturing), synchronizes on `ready_event`
// and launches only the ceil(*host_live / batch) non-empty batches (0 if none).
std::string RunPlanned(const Operands& operands, int sms, GemmBlocks blocks, void* stream,
                       bool* queued, const std::int32_t* host_live = nullptr,
                       void* ready_event = nullptr);
// Queues the tier on `stream` (a cudaStream_t): Plan + RunPlanned. Returns ""
// or the failure; `queued` tells whether any work was queued before it.
std::string Run(const Operands& operands, int sms, GemmBlocks blocks, void* stream, bool* queued);

}  // namespace llmp::kernels::exl3::heavy

#endif  // LLMP_KERNELS_EXL3_HEAVY_MOE_H_
