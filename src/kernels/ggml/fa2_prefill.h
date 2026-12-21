// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XM2: an FA2-class prefill attention (fa2_prefill_kernels.cu, a port of
// FlashAttention-2's forward kernel as vLLM builds it) for llmpalooza's
// attention node: F32 Q, F16 K/V with any GQA ratio, an F16 additive mask of
// any pattern or none, optional per-head F32 sinks, F32 output. A pre-pass
// classifies each (query tile, key tile) of the mask as hidden (every value
// -inf: skipped, as FA2 skips causal and sliding-window blocks), open (every
// value 0: no mask read), a band (0 or -inf by diagonal: a causal or window
// edge, applied by arithmetic as FA2 masks) or mixed (the mask's values added
// to the scores), so causal, sliding, chunked and block masks skip what they
// hide.
// Plain C++ interface: the kernels' unit includes CUTLASS's CuTe and nothing
// of GGML, and this header nothing of either.

#ifndef LLMP_KERNELS_GGML_FA2_PREFILL_H_
#define LLMP_KERNELS_GGML_FA2_PREFILL_H_

#include <cstddef>
#include <cstdint>

typedef struct CUstream_st* cudaStream_t;

namespace llmp::kernels::ggml::fa2 {

enum class OutputType : std::uint8_t { kF32 = 0, kBf16 = 1, kF16 = 2 };

enum class AnalyticalMaskKind : std::uint8_t {
  kNone = 0,
  kCausalRing = 1,
  kPositions = 2,
  kDecision = 3,
};

enum class PositionMaskMode : std::uint8_t {
  kCausal = 0,
  kWindow = 1,
  kAhead = 2,
  kBidirectional = 3,
  kBlock = 4,
};

struct AnalyticalMask {
  AnalyticalMaskKind kind = AnalyticalMaskKind::kNone;
  PositionMaskMode mode = PositionMaskMode::kCausal;
  bool chunked = false;
  const std::int32_t* q_pos = nullptr;
  const std::int32_t* cell_pos = nullptr;
  const std::int32_t* q_end = nullptr;
  const std::int32_t* q_tags = nullptr;     // kDecision: I32 [2, rows] (owner_id, q_id)
  const std::int32_t* cell_tags = nullptr;  // kDecision: I32 [2, cells] (owner_id, q_id)
  int first = 0;       // kCausalRing: base index into positions
  int row_offset = 0;  // kCausalRing: view row offset into mask
  int rows = 0;        // valid query rows in mask
  int capacity = 0;    // kCausalRing: ring/cache capacity
  int window = 0;      // sliding window (0 = none)
  int limit = 0;       // kCausalRing: context limit
  int policy = 0;      // kCausalRing: MaskPolicy (0=causal, 1=block/ahead, 2=frozen)
  int block = 0;       // kPositions kBlock: block size
};

struct Args {
  const void* q = nullptr;       // F32 or F16 [rows][heads][d] at the strides below (in elements)
  const void* k = nullptr;       // F16 [cells][kv_heads][d]
  const void* v = nullptr;       // F16 [cells][kv_heads][d]
  const void* mask = nullptr;    // F16 [rows][cells] or null (every cell visible, or analytical)
  const float* sinks = nullptr;  // [heads] or null
  void* o = nullptr;             // F32, BF16, or F16 [rows][heads][d] (strides in elements)
  std::uint32_t* classes = nullptr;  // scratch: TileClassBytes, when there is a mask
  std::int64_t q_row = 0, q_head = 0;
  std::int64_t k_row = 0, k_head = 0, v_row = 0, v_head = 0;
  std::int64_t mask_row = 0;
  std::int64_t o_row = 0, o_head = 0;
  // Several independent attentions of one geometry (grid z; an image batch,
  // slice IMGB): image i reads Q, K, V and the mask and writes O at i times
  // these strides (in each one's elements; a mask stride 0 shares one plane)
  // and, with a plane an image, classifies into its own TileClassBytes /
  // images of `classes`; a shared plane (mask_image 0) is classified once.
  // TileClassBytes takes the mask's planes, never the images.
  std::int64_t q_image = 0, k_image = 0, v_image = 0, mask_image = 0, o_image = 0;
  int images = 1;
  int rows = 0, cells = 0, heads = 0, kv_heads = 0;
  float scale = 0;
  float softcap = 0;  // 0: disabled; > 0: softcap * tanh(score * scale / softcap)
  // `classes` already holds this mask's classification at this tile geometry
  // (an earlier launch on the same mask wrote it): the pre-pass is skipped.
  bool classes_ready = false;
  bool q_is_f16 = false;
  OutputType o_type = OutputType::kF32;
  AnalyticalMask analytical_mask{};
  // Optional fused relative-position bias (either rel_table F32 [E, H, R], or
  // factored rel_states F32 [Dr, H, R] in rel_table + rel_proj F32 [Dr, E];
  // plus q_pos I32 [R], cell_pos I32 [C]) and per-row sinks (row_sinks F32
  // [H, R]) for LaunchBiased.
  const float* rel_table = nullptr;
  const float* rel_proj = nullptr;
  const std::int32_t* q_pos = nullptr;
  const std::int32_t* cell_pos = nullptr;
  const float* row_sinks = nullptr;
  int rel_extent = 0;
  int rel_dim = 0;
  std::int64_t rel_dist = 0, rel_head = 0, rel_row = 0;
  std::int64_t rel_proj_dim = 0, rel_proj_extent = 0;
  std::int64_t q_pos_stride = 0, cell_pos_stride = 0;
  std::int64_t row_sinks_head = 0, row_sinks_row = 0;
};

// The compiled tile geometry for head size `d` on a device of compute
// capability `cc` (major * 10 + minor), FA2's own choice for its forward kernel
// (flash_fwd_launch_template.h): block_m 0 where none is compiled.
struct Tile {
  int block_m = 0;
  int block_n = 0;
  int threads = 0;
  std::size_t shared_bytes = 0;
};
// The tile for head size `d` on a device of capability `cc` with `sms`
// multiprocessors, for `rows` query rows of `heads` heads, `masked` when the
// node has a mask (masked D256 picks its tile by how many 64-row tiles the grid
// holds against `sms`).
Tile TileFor(int d, int cc, int sms, int rows, int heads, bool masked);

// Scratch the mask classification needs (one word a tile pair an image).
std::size_t TileClassBytes(const Tile& tile, int rows, int cells, int images);

// Raises the kernel's dynamic shared memory limit on the current device.
bool Prepare(int d, int cc);
bool PrepareBiased(int d, int cc);

// Measured band for FA2 prefill (fa2_prefill.cu): fewest query rows from which
// FA2 beats GGML's attention on a device with the queried capability flags
// (`has_f16_mma`: Ampere-or-later F16 MMA; `has_tma`: Hopper/Blackwell-or-later
// TMA tier) for `(head, ratio)`; 0 means never.
inline constexpr std::int64_t BandMinRows(bool has_f16_mma, bool has_tma, std::int64_t head,
                                          std::int64_t ratio) {
  if (!has_f16_mma) return 0;
  struct Cell {
    std::int64_t head, ratio, tma_tier, base_tier;
  };
  constexpr Cell kCells[] = {
      {64, 1, 128, 1024},  {64, 2, 128, 0},     {64, 3, 128, 0},    {64, 4, 128, 0},
      {64, 5, 128, 0},     {64, 6, 128, 0},     {64, 7, 128, 0},    {64, 8, 128, 4096},
      {64, 16, 128, 0},    {96, 1, 256, 1024},  {96, 4, 128, 128},  {128, 1, 128, 1024},
      {128, 2, 128, 256},  {128, 3, 128, 1024}, {128, 4, 512, 512}, {128, 5, 128, 128},
      {128, 6, 128, 128},  {128, 7, 128, 128},  {128, 8, 512, 512}, {128, 16, 512, 512},
      {256, 1, 128, 1024}, {256, 2, 256, 256},  {256, 3, 256, 256}, {256, 4, 256, 256},
      {256, 6, 256, 256},  {256, 8, 256, 256},  {512, 1, 128, 128}, {512, 2, 128, 128},
      {512, 4, 128, 128},  {512, 8, 128, 128},
  };
  for (const Cell& cell : kCells) {
    if (cell.head == head && cell.ratio == ratio) return has_tma ? cell.tma_tier : cell.base_tier;
  }
  return 0;
}

// Queues the classification (with a mask) and the attention on `stream`, at
// TileFor(d, cc, sms, args.rows, args.heads, args.mask != nullptr). Returns false (queueing
// nothing) for a head size or device with no tile.
bool Launch(const Args& args, int d, int cc, int sms, cudaStream_t stream);
bool LaunchBiased(const Args& args, int d, int cc, int sms, cudaStream_t stream);

}  // namespace llmp::kernels::ggml::fa2

#endif  // LLMP_KERNELS_GGML_FA2_PREFILL_H_
