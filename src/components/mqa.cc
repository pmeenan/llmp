// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// attention.mqa, version 1: DeepSeek V4's attention (llama.cpp's
// deepseek4.cpp build_attention_impl, build_csa_lid_attention, build_*_
// compressed_kv_from_state and build_lid_top_k; the retired kernels/ggml/dsv4_graph.cc's
// reference form), inside hyper-connections (its input norm is its mix's).
// From the stream x:
//
//   - the query through a low rank: q_a · x, RMS-normed with its weight,
//     q_b · that ([head_dim, heads] a row); each head RMS-normed
//     (unweighted) and its last rope_dims values rotated (NORMAL pairs,
//     from value head_dim - rope_dims);
//   - one key that is also the value (multi-query, K = V): kv · x,
//     RMS-normed with its weight, its tail rotated the same way, stored F16
//     at the row's cell of the window cache (`cache`: "ring", a window
//     ring read whole; "full", a cell per position read through the step's
//     read cells; "injected", a block drafter's ring of `cells` cells its
//     target's steps also write, below);
//   - with a compression `ratio` (CSA or HCA): a compressor. Each row's
//     projections (comp_kv · x, and comp_gate · x plus its position's row of
//     the learned position embedding, `ape`, by p mod ratio) join the
//     compressor's ring of recent positions' (F32, ratio positions, twice
//     that with `overlap`); each block of `ratio` positions the rows
//     complete is pooled (ir::kPool's softmax: per channel, the softmax of
//     its scores weighting its values; with overlap a block pools the
//     previous block's positions' first halves beside its own positions'
//     second halves, a position before 0 reading a zero value under a -inf
//     score), RMS-normed with its weight, its tail rotated at the block's
//     first position, and stored F16 at the block's cell of the compressed
//     cache; a chunk completing fewer blocks than its plan has
//     (components::CompressorBlocks) pools a dummy block into the cache's
//     last cell, which no row sees; the rows' projections are kept in the
//     ring (its last min(rows, ring) rows);
//   - with the `indexer` (CSA's lightning indexer, which needs overlap):
//     the same compressor of its own weights over index_dim values, the
//     pooled rows multiplied by the normalized Hadamard matrix
//     (InputKind::kHadamard) before they are stored; its queries idx_q ·
//     (q_a · x normed) as indexer_heads heads, rotated and multiplied by
//     the Hadamard matrix, its head weights idx_proj · x scaled by 1 /
//     sqrt(index_dim · indexer_heads); each compressed row's score
//     Σ_h w_h · max(q_h · k, 0) (ir::kIndexScore) under the compressed
//     rows' causal mask, and the min(read, top_k) best (ir::kTopK);
//   - attention over the window cells (the window mask; a block drafter's:
//     its own block's rows too, ir::MaskKind::kAhead) and, with a ratio,
//     the compressed rows each row sees (with the indexer, those it
//     selects: a -inf fill with zeros stored at the selected cells, plus
//     the causal mask), at scale 1 / sqrt(head_dim) with each head's
//     learned sink in the softmax and F32 sums, K and V the same cells;
//   - each head's output rotated back, the heads in `o_groups` groups,
//     each group's values through its own matrix of out_a (to o_rank), the
//     groups' results joined and projected by out_b.
//
// Rotation: base `rope_base`; with a `rope_factor` above 1, YaRN (its
// original context `yarn_context` and betas); a mapping gives a
// compressed layer its compressed base and YaRN, a window layer neither.
//
// A block drafter's attention (`cache` "injected", window only; DSpark's)
// has an injection (ComponentDef::inject): in its target's steps it writes
// its ring at each segment's last rows: kv · (its injected input),
// RMS-normed, rotated at the rows' positions (the drafter's own blocks
// write the ring as above).
//
// The fragment emits what the retired dsv4_graph.cc's reference form recorded, in
// GGML's graph order: the compressors' stores and ring rows, the query,
// the key and its store, then attention (its key views, the indexer's
// selection within the mask) and the output; the multi-segment form runs
// the row-local products over every owner's rows and the stores,
// pooling, selection and attention per owner. The pooling is ir::kPool
// (whose primitive decomposition is the reference form's permutes,
// softmax, product and sum). The fast plan's fusions (llmp.mqa.qhead,
// compress, lid_topk, sparse_mask and the sparse gather, output-A) are
// the planner's patterns (G4b). It splits no way: one KV head, and its
// compressors' and indexer's state, whole on every device.
//
// Also here: components::CompressorBlocks and PlanCompressor (step.h), the
// compressor plan's port of llama.cpp's dsv4_build_comp_plan, which the
// step's compressor inputs use; and defs::YarnRotation and RotateNormal
// (defs.h), the references' rotation, ported from GGML's.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/rotation_reference.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

using format::Encoding;

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};
constexpr std::array<std::string_view, 3> kCaches{"ring", "full", "injected"};
constexpr std::array<std::string_view, 2> kKvEncodings{"f16", "q8_0"};

constexpr ParamSpec Optional(std::string_view name, ParamType type, double least, double most,
                             double fallback) {
  return {.name = name,
          .type = type,
          .required = false,
          .least = least,
          .most = most,
          .fallback = fallback};
}

constexpr std::array kParams{
    kNormZeroCentered,
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 2, .most = 4096},
    ParamSpec{.name = "rope_dims", .type = ParamType::kInt, .least = 2, .most = 4096},
    // The query's and the output's low ranks, and the output's groups.
    ParamSpec{.name = "q_rank", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    ParamSpec{.name = "o_rank", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    ParamSpec{.name = "o_groups", .type = ParamType::kInt, .least = 1, .most = 1024},
    // Positions a row sees of the window cache (its own included).
    ParamSpec{.name = "window", .type = ParamType::kInt, .least = 1, .most = 1 << 24},
    ParamSpec{.name = "rope_base", .type = ParamType::kReal, .least = 1e-30, .most = 1e12},
    Optional("rope_factor", ParamType::kReal, 1.0, 1e6, 1.0),
    Optional("yarn_context", ParamType::kInt, 0, 1 << 30, 0),
    Optional("beta_fast", ParamType::kReal, 0.0, 1e6, 0.0),
    Optional("beta_slow", ParamType::kReal, 0.0, 1e6, 0.0),
    // The compression ratio (0: the window alone), the overlap of its
    // blocks and the lightning indexer.
    Optional("ratio", ParamType::kInt, 0, 1024, 0),
    Optional("overlap", ParamType::kBool, 0, 1, 0),
    Optional("indexer", ParamType::kBool, 0, 1, 0),
    Optional("indexer_heads", ParamType::kInt, 0, 1024, 0),
    Optional("index_dim", ParamType::kInt, 0, 4096, 0),
    Optional("top_k", ParamType::kInt, 0, 1 << 24, 0),
    ParamSpec{.name = "cache", .type = ParamType::kName, .required = false, .choices = kCaches},
    // An injected ring's cells.
    Optional("cells", ParamType::kInt, 0, 1 << 24, 0),
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kKvEncodings},
    // DeepSeek-V4.1 CSA2 controls (defaults preserve DeepSeek-V4 behavior).
    Optional("q_post_norm", ParamType::kBool, 0, 1, 1),
    Optional("indexer_hadamard", ParamType::kBool, 0, 1, 1),
    Optional("yarn_unit_magnitude", ParamType::kBool, 0, 1, 0),
    Optional("compressor_ape", ParamType::kBool, 0, 1, 0),
    Optional("no_ape", ParamType::kBool, 0, 1, 0),
    Optional("kv_source_layer", ParamType::kInt, -1, 1024, -1),
    Optional("index_source_layer", ParamType::kInt, -1, 1024, -1),
    Optional("candidate_source_layer", ParamType::kInt, -1, 1024, -1),
    Optional("candidate_topk_blocks", ParamType::kInt, 0, 1 << 20, 0),
    Optional("candidate_block_size", ParamType::kInt, 0, 1024, 0),
};

enum : std::uint16_t {
  kQa,
  kQNorm,
  kQb,
  kKv,
  kKvNorm,
  kSinks,
  kOutA,
  kOutB,
  kCompKv,
  kCompGate,
  kCompApe,
  kCompNorm,
  kIdxQ,
  kIdxProj,
  kIdxKv,
  kIdxGate,
  kIdxApe,
  kIdxNorm,
  kNorm,
  kPostNorm,
};
constexpr std::array<Encoding, 3> kApe{Encoding::kF32, Encoding::kF16, Encoding::kBF16};
constexpr std::array kHeadRoles{
    RoleSplit{.role = kQa, .dim = 0xFF},      RoleSplit{.role = kQNorm, .dim = 0xFF},
    RoleSplit{.role = kQb, .dim = 1},         RoleSplit{.role = kKv, .dim = 0xFF},
    RoleSplit{.role = kKvNorm, .dim = 0xFF},  RoleSplit{.role = kSinks, .dim = 0},
    RoleSplit{.role = kOutA, .dim = 1},       RoleSplit{.role = kOutB, .dim = 0},
    RoleSplit{.role = kCompKv, .dim = 0xFF},  RoleSplit{.role = kCompGate, .dim = 0xFF},
    RoleSplit{.role = kCompApe, .dim = 0xFF}, RoleSplit{.role = kCompNorm, .dim = 0xFF},
    RoleSplit{.role = kIdxQ, .dim = 0xFF},    RoleSplit{.role = kIdxProj, .dim = 0xFF},
    RoleSplit{.role = kIdxKv, .dim = 0xFF},   RoleSplit{.role = kIdxGate, .dim = 0xFF},
    RoleSplit{.role = kIdxApe, .dim = 0xFF},  RoleSplit{.role = kIdxNorm, .dim = 0xFF},
    RoleSplit{.role = kNorm, .dim = 0xFF},    RoleSplit{.role = kPostNorm, .dim = 0xFF}};
// Prefer whole output groups when the checkpoint stores the group axis.
// A flat output projection has no axis 2 and uses the column split instead.
constexpr auto kGroupedRoles = [] {
  auto roles = kHeadRoles;
  for (auto& role : roles)
    if (role.role == kOutA) role.dim = 2;
  return roles;
}();
constexpr SplitOption HeadOption(std::span<const RoleSplit> roles) {
  return SplitOption{
      .kind = SplitKind::kHeads,
      .collective = ir::Op::kAllReduce,
      .units =
          [](const Instance& in) { return static_cast<std::uint32_t>(in.params.Int("o_groups")); },
      .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
        return 4ULL * s.rows * s.instance->stage.width;
      },
      .weights = roles,
      .state = {}};
}
constexpr auto kHeadOptions = [] {
  auto columns = HeadOption(kHeadRoles);
  columns.gather_bytes = [](const SplitStep& s) -> std::array<std::uint64_t, 2> {
    if (s.weights.size() <= kOutA || s.weights[kOutA].rank != 3) return {};
    const auto& ne = s.weights[kOutA].ne;
    return {4ULL * s.rows * ne[0] * ne[2], 4ULL * s.rows * ne[1] * ne[2]};
  };
  return std::array{columns, HeadOption(kGroupedRoles)};
}();
constexpr std::array kRoles{
    WeightRole{.name = "q_a"},
    WeightRole{.name = "q_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "q_b"},
    WeightRole{.name = "kv"},
    WeightRole{.name = "kv_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "sinks", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "out_a"},
    WeightRole{.name = "out_b"},
    WeightRole{.name = "comp_kv"},
    WeightRole{.name = "comp_gate"},
    WeightRole{.name = "comp_ape", .encodings = kApe},
    WeightRole{.name = "comp_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "idx_q"},
    WeightRole{.name = "idx_proj"},
    WeightRole{.name = "idx_kv"},
    WeightRole{.name = "idx_gate"},
    WeightRole{.name = "idx_ape", .encodings = kApe},
    WeightRole{.name = "idx_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
};

// The state's tensors, in its contract's order.
enum : std::uint16_t {
  kWindowKv,
  kCompressed,
  kCompressedKv,
  kCompressedScore,
  kIndex,
  kIndexKv,
  kIndexScore
};

enum class Cache : std::uint8_t { kRing, kFull, kInjected };

struct Dims {
  std::uint64_t width, heads, d, rope_dims, q_rank, o_rank, groups, window;
  std::uint32_t ratio;
  bool overlap, indexer;
  bool q_post_norm, indexer_hadamard, no_ape, compressor_ape;
  std::int32_t kv_source_layer, index_source_layer, candidate_source_layer;
  std::uint32_t candidate_topk_blocks, candidate_block_size;
  std::uint64_t ih, idim, top_k;
  Cache cache;
  std::uint64_t cells;
  float eps, base;
  std::string_view placement;
  YarnParams yarn;
  Encoding kv_encoding;
};
Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::string_view cache = p.Name("cache");
  return {.width = in.stage.width,
          .heads = static_cast<std::uint64_t>(p.Int("heads")),
          .d = static_cast<std::uint64_t>(p.Int("head_dim")),
          .rope_dims = static_cast<std::uint64_t>(p.Int("rope_dims")),
          .q_rank = static_cast<std::uint64_t>(p.Int("q_rank")),
          .o_rank = static_cast<std::uint64_t>(p.Int("o_rank")),
          .groups = static_cast<std::uint64_t>(p.Int("o_groups")),
          .window = static_cast<std::uint64_t>(p.Int("window")),
          .ratio = static_cast<std::uint32_t>(p.Int("ratio")),
          .overlap = p.Flag("overlap"),
          .indexer = p.Flag("indexer"),
          .q_post_norm = p.Flag("q_post_norm"),
          .indexer_hadamard = p.Flag("indexer_hadamard"),
          .no_ape = p.Flag("no_ape"),
          .compressor_ape = !p.Flag("no_ape") || p.Flag("compressor_ape"),
          .kv_source_layer = static_cast<std::int32_t>(p.Int("kv_source_layer")),
          .index_source_layer = static_cast<std::int32_t>(p.Int("index_source_layer")),
          .candidate_source_layer = static_cast<std::int32_t>(p.Int("candidate_source_layer")),
          .candidate_topk_blocks = static_cast<std::uint32_t>(p.Int("candidate_topk_blocks")),
          .candidate_block_size = static_cast<std::uint32_t>(p.Int("candidate_block_size")),
          .ih = static_cast<std::uint64_t>(p.Int("indexer_heads")),
          .idim = static_cast<std::uint64_t>(p.Int("index_dim")),
          .top_k = static_cast<std::uint64_t>(p.Int("top_k")),
          .cache =
              [&] {
                if (cache == "full") return Cache::kFull;
                if (cache == "injected") return Cache::kInjected;
                return Cache::kRing;
              }(),
          .cells = static_cast<std::uint64_t>(p.Int("cells")),
          .eps = F32(p.Real("eps")),
          .base = F32(p.Real("rope_base")),
          .placement = p.Name("placement"),
          .yarn = {.factor = F32(p.Real("rope_factor")),
                   .context = static_cast<std::uint32_t>(p.Int("yarn_context")),
                   .beta_fast = F32(p.Real("beta_fast")),
                   .beta_slow = F32(p.Real("beta_slow")),
                   .inverse_attn_scale = !p.Flag("yarn_unit_magnitude")},
          .kv_encoding = p.Name("kv_encoding") == "q8_0" ? Encoding::kQ8_0 : Encoding::kF16};
}

std::uint64_t Coff(const Dims& d) { return d.overlap ? 2 : 1; }
bool Yarned(const Dims& d) { return d.yarn.factor > 1.0F; }

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  if (NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  const Dims d = DimsOf(in);
  if (d.candidate_topk_blocks && (d.candidate_source_layer < 0 || !d.candidate_block_size))
    return std::unexpected("candidate filtering requires a source layer and block size");
  if (d.kv_encoding == Encoding::kQ8_0 && (d.d != 256 && d.d != 512)) {
    return std::unexpected("Q8_0 KV requires head_dim 256 or 512");
  }
  if (d.heads % d.groups != 0) return std::unexpected("heads are not a multiple of o_groups");
  if (d.rope_dims % 2 != 0 || d.rope_dims > d.d) {
    return std::unexpected("rope_dims is odd or past a head");
  }
  if (Yarned(d) && d.yarn.context == 0) return std::unexpected("YaRN without its original context");
  if (d.ratio == 0 && (d.overlap || d.indexer)) {
    return std::unexpected("overlap or an indexer without a compression ratio");
  }
  if (d.indexer && ((!d.overlap && !d.no_ape) || d.ih == 0 || d.idim < d.rope_dims ||
                    !std::has_single_bit(d.idim) || d.top_k == 0)) {
    return std::unexpected(
        "an indexer needs overlapping blocks (or CSA2 no_ape), heads, a power-of-two index_dim of "
        "at least rope_dims, and top_k");
  }
  if (!d.indexer && (in.params.Given("indexer_heads") || in.params.Given("index_dim") ||
                     in.params.Given("top_k"))) {
    return std::unexpected("an indexer's parameters without the indexer");
  }
  if ((d.cache == Cache::kInjected) != in.params.Given("cells") ||
      (d.cache == Cache::kInjected && (d.ratio != 0 || d.cells <= d.window))) {
    return std::unexpected("an injected ring's cells, above the window, of a window-only layer");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t hd = d.heads * d.d;
  std::vector<RoleShape> out{Role(kQa, {w, d.q_rank}),
                             Role(kQNorm, {d.q_rank}),
                             Role(kQb, {d.q_rank, hd}),
                             Role(kKv, {w, d.d}),
                             Role(kKvNorm, {d.d}),
                             Role(kSinks, {d.heads}),
                             Role(kOutA, {hd / d.groups, d.o_rank * d.groups}),
                             Role(kOutB, {d.o_rank * d.groups, w})};
  if (d.ratio != 0) {
    const bool owns_kv = d.kv_source_layer < 0 || std::cmp_equal(d.kv_source_layer, in.layer);
    if (owns_kv) {
      const std::uint64_t c = Coff(d) * d.d;
      out.push_back(Role(kCompKv, {w, c}));
      if (d.ratio > 1) {
        out.push_back(Role(kCompGate, {w, c}));
      }
      // A singleton block has a constant softmax, but some exports keep its phase weight.
      if (d.compressor_ape) out.push_back(Role(kCompApe, {c, d.ratio}));
      out.push_back(Role(kCompNorm, {d.d}));
    }
  }
  if (d.indexer) {
    const bool owns_idx_sel =
        d.index_source_layer < 0 || std::cmp_equal(d.index_source_layer, in.layer);
    const bool owns_idx_k = d.kv_source_layer < 0 || std::cmp_equal(d.kv_source_layer, in.layer);
    if (owns_idx_sel) {
      out.push_back(Role(kIdxQ, {d.q_rank, d.ih * d.idim}));
      out.push_back(Role(kIdxProj, {w, d.ih}));
    }
    if (owns_idx_k) {
      const std::uint64_t ic = (d.no_ape ? 1ULL : 2ULL) * d.idim;
      const std::uint64_t ik_in = d.no_ape ? d.d : w;
      out.push_back(Role(kIdxKv, {ik_in, ic}));
      if (!d.no_ape) {
        out.push_back(Role(kIdxGate, {w, ic}));
        out.push_back(Role(kIdxApe, {ic, d.ratio}));
      }
      out.push_back(Role(kIdxNorm, {d.idim}));
    }
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kNorm, {w}));
  }
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

std::uint32_t CompressedCellPad() {
  // The component's state contract and both geometry consumers share this
  // declaration; inspecting a shape never constructs an allocating State.
  return model::StateTensorContract{}.cell_pad;
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  const auto kv_cell_bytes = model::CellBytes(d.kv_encoding, d.d);
  base::Check(kv_cell_bytes.has_value(), "a cell of any width");
  model::StateContract c;
  switch (d.cache) {
    case Cache::kFull:
      c.tensors.push_back({.name = "kv",
                           .kind = model::StateKind::kKv,
                           .encoding = d.kv_encoding,
                           .cell_bytes = *kv_cell_bytes,
                           .rollback = model::Rollback::kSnapshot});
      break;
    case Cache::kRing:
      c.tensors.push_back({.name = "kv",
                           .kind = model::StateKind::kRing,
                           .encoding = d.kv_encoding,
                           .cell_bytes = *kv_cell_bytes,
                           .cells = model::CellRule::kRing,
                           .window = static_cast<std::uint32_t>(d.window),
                           .ring_reads_whole = true,
                           .rollback = model::Rollback::kSnapshot});
      break;
    case Cache::kInjected:
      // Its target's verify saves the cells its injection writes.
      c.tensors.push_back({.name = "kv",
                           .kind = model::StateKind::kDrafterRing,
                           .encoding = d.kv_encoding,
                           .cell_bytes = *kv_cell_bytes,
                           .cells = model::CellRule::kPositionRing,
                           .fixed_cells = static_cast<std::uint32_t>(d.cells),
                           .rollback = model::Rollback::kSnapshot,
                           .target_writes = true});
      break;
  }
  const auto compressor = [&](std::string_view name, model::StateKind kind, std::uint64_t dim) {
    const Encoding enc = kind == model::StateKind::kCompressed ? d.kv_encoding : Encoding::kF16;
    const auto bytes = model::CellBytes(enc, dim);
    base::Check(bytes.has_value(), "a cell of any width");
    const bool shared_kv = d.kv_source_layer >= 0 && !std::cmp_equal(d.kv_source_layer, in.layer);
    const std::uint32_t src_layer = shared_kv ? static_cast<std::uint32_t>(d.kv_source_layer) : 0U;
    c.tensors.push_back(
        {.name = std::string(name),
         .kind = kind,
         .encoding = enc,
         .cell_bytes = *bytes,
         .cells = model::CellRule::kPerBlock,
         .block_ratio = d.ratio,
         .cell_pad = CompressedCellPad(),
         .basis = model::BlockBasis::kPositions,
         .dummy_last = true,
         .rollback = model::Rollback::kSnapshot,
         .shared_in_stage = shared_kv,
         .shared_layer = src_layer,
         // The compressed cache follows the raw window: one bank (owner only).
         .bank_with_previous = kind == model::StateKind::kCompressed && !shared_kv});
    const std::uint64_t coff = kind == model::StateKind::kIndex ? 2 : Coff(d);
    const std::uint32_t base_ring = static_cast<std::uint32_t>(coff * d.ratio);
    // Size the position ring to at least 32 cells (rounded up to a multiple of
    // coff * ratio) so speculative verify steps up to 32 rows (e.g. 16-row
    // verify) never overwrite a ring cell twice before rollback, matching
    // mla.cc's indexer ring sizing.
    const std::uint32_t ring_cells =
        ((std::max<std::uint32_t>(base_ring, 32U) + base_ring - 1U) / base_ring) * base_ring;
    for (const char* part : {"_kv", "_score"}) {
      c.tensors.push_back({.name = std::string(name) + part,
                           .kind = model::StateKind::kCompressor,
                           .encoding = Encoding::kF32,
                           .cell_bytes = coff * dim * 4,
                           .cells = model::CellRule::kPositionRing,
                           .fixed_cells = ring_cells,
                           .rollback = model::Rollback::kSnapshot});
    }
  };
  if (d.ratio != 0) compressor("compressed", model::StateKind::kCompressed, d.d);
  if (d.indexer) compressor("index", model::StateKind::kIndex, d.idim);
  return c;
}

std::vector<MaskUse> Masks(const Instance& in) {
  const Dims d = DimsOf(in);
  std::vector<MaskUse> out{{.tensor = kWindowKv,
                            .window = static_cast<std::uint32_t>(d.window),
                            .ahead = d.cache == Cache::kInjected}};
  if (d.ratio != 0)
    out.push_back(
        {.tensor = kCompressed,
         .window = 0,
         .indexer_selected = d.indexer,
         .join_previous = true,
         .selection_bytes = static_cast<std::uint8_t>(d.indexer ? 4 : 0),
         .rounded_fusion_limit =
             d.candidate_topk_blocks && std::cmp_greater_equal(in.layer, d.candidate_source_layer)
                 ? d.candidate_topk_blocks * d.candidate_block_size
                 : UINT32_MAX});
  return out;
}

// The layer's rotation (the retired dsv4_graph.cc's Rope: YaRN where the mapping gives
// a factor, its attention factor reciprocal to YaRN's magnitude), over
// `head` values from head - rope_dims.
ir::RopeParams Rotation(const Dims& d, std::uint64_t head, bool inverse = false) {
  return MakeRopeParams(ir::RopeMode::kNormal, static_cast<std::uint32_t>(d.rope_dims),
                        static_cast<std::uint32_t>(head - d.rope_dims), 0, d.base, 1.0F, d.yarn, {},
                        inverse, 0.0F, 0.0F);
}

// ------------------------------------------------------------------ emit

class Emitter {
 public:
  explicit Emitter(Fragment& f)
      : f_(f), b_(f.b), d_(DimsOf(f.instance)), parameters_(f), in_stream_(f_.stream) {}

  std::expected<FragmentOut, std::string> Emit();
  std::expected<FragmentOut, std::string> Inject();

 private:
  // A segment's rows of a [n, rows] tensor (the tensor itself for one
  // segment), or of a [n, m, rows] one's.
  ir::TensorId Rows(ir::TensorId t, std::size_t s) {
    if (f_.step.segments().size() == 1) return t;
    const ir::TensorDesc td = Desc(b_, t);
    const SegmentRows& seg = f_.step.segments()[s];
    const bool three = td.ne(2) > 1 || td.format.shape.rank == 3;
    const format::Shape shape =
        three ? Shape({td.ne(0), td.ne(1), seg.rows}) : Shape({td.ne(0), seg.rows});
    return b_.View(t, shape, ViewStrides(td.nb[0], td.nb[1], three ? td.nb[2] : 0, shape),
                   std::uint64_t{seg.first_row} * (three ? td.nb[2] : td.nb[1]));
  }
  CellKey KeyOf(std::size_t s, std::uint16_t tensor) const {
    const std::uint64_t cap = Desc(b_, f_.State(s, tensor)).ne(1);
    switch (tensor) {
      case kWindowKv:
        if (d_.cache == Cache::kFull) return CellKey{.capacity = cap};
        if (d_.cache == Cache::kInjected) {
          return CellKey{.capacity = cap, .ring = true, .recent = true};
        }
        return CellKey{.capacity = cap, .ring = true};
      case kCompressed:
      case kIndex:
        return {.capacity = cap,
                .block = d_.ratio,
                .positions = true,
                .cell_pad = State(f_.instance).tensors[tensor].cell_pad};
      default:
        return {.capacity = cap, .ring = true, .recent = true};
    }
  }
  // A cache's first `cells` cells as attention reads them: [head, 1,
  // cells, 1] (llama_kv_cache::get_k).
  ir::TensorId CacheView(ir::TensorId cache, std::uint64_t cells) {
    const ir::TensorDesc cd = Desc(b_, cache);
    if (b_.tensor(cache).format.encoding == Encoding::kQ8_0) {
      const format::Shape shape = Shape({cd.ne(0), 1, cells, 1});
      auto format = b_.tensor(cache).format;
      format.shape = shape;
      return b_.View(cache, shape, ir::NaturalStrides(format), 0);
    }
    const std::uint64_t row = cd.nb[1];
    return b_.View(cache, Shape({cd.ne(0), 1, cells, 1}), {cd.nb[0], row, row, row * cd.ne(1)}, 0);
  }
  // A [n, rows] mask (or its exact rows of a padded one).
  ir::TensorId MaskRows(ir::TensorId mask, std::uint64_t rows) {
    const ir::TensorDesc md = Desc(b_, mask);
    const format::Shape shape = Shape({md.ne(0), rows});
    return b_.View(mask, shape, ViewStrides(md.nb[0], md.nb[1], 0, shape), 0);
  }

  // A compressor (its weights, its state tensors' indices and its value
  // width): each segment's blocks pooled and stored, then its ring rows.
  struct Comp {
    std::uint16_t kv, gate, ape, norm;
    std::uint16_t cache, ring_kv, ring_score;
    std::uint64_t dim;
    bool hadamard;
  };
  void Compressor(const Comp& c, std::size_t s);
  void StoreWindow(std::size_t s);
  ir::TensorId Query();
  ir::TensorId Key();
  ir::TensorId IndexerQueries();
  std::expected<ir::TensorId, std::string> Selection(std::size_t s, ir::TensorId mask,
                                                     ir::TensorId raw = {});
  std::expected<ir::TensorId, std::string> Attend(std::size_t s);
  ir::TensorId Hadamard(ir::TensorId t, std::uint64_t n);

  Fragment& f_;
  ir::Builder& b_;
  Dims d_;
  [[maybe_unused]] F32Parameters<kRoles.size()> parameters_;
  ir::TensorId in_stream_{};
  ir::TensorId q_{}, qr_{}, kv_{}, iq_{}, iw_{}, comp_kv_{}, comp_score_{}, idx_kv_{}, idx_score_{};
  std::vector<ir::TensorId> comp_latent_{};
};

ir::TensorId Emitter::Hadamard(ir::TensorId t, std::uint64_t n) {
  // llama_mul_mat_hadamard: the rows as [n, *], the product with the
  // Hadamard matrix, its shape back.
  const ir::TensorDesc td = Desc(b_, t);
  const std::uint64_t count = td.ne(0) * td.ne(1) * td.ne(2) * td.ne(3);
  const ir::TensorId flat = b_.Reshape(t, Shape({n, count / n}));
  const ir::TensorId h = f_.step.Hadamard(n);
  const ir::TensorId product = b_.MatMul(h, flat, {.hint = ir::ProductHint::kHadamard});
  return b_.Reshape(product, Shape({td.ne(0), td.ne(1), td.ne(2), td.ne(3)}));
}

void Emitter::Compressor(const Comp& c, std::size_t s) {
  const bool is_index = c.cache == kIndex;
  const ir::TensorId x = (is_index && d_.no_ape) ? comp_kv_ : in_stream_;
  const std::uint32_t ratio = d_.ratio;
  const bool overlap = is_index ? !d_.no_ape : d_.overlap;
  const std::uint64_t coff = overlap ? 2 : 1;
  const std::uint64_t dim = c.dim;
  const ir::RopeParams rope = Rotation(d_, dim);
  ir::TensorId kv = is_index ? idx_kv_ : comp_kv_;
  ir::TensorId score = is_index ? idx_score_ : comp_score_;
  // ratio == 1 or no_ape indexer: no gate/APE pooling; directly norm, rotate,
  // and store each row/block into the cache.
  if (ratio == 1 || (is_index && d_.no_ape)) {
    const SegmentRows& seg = f_.step.segments()[s];
    b_.SetOwner(static_cast<std::uint8_t>(s));
    ir::TensorId latent{};
    if (is_index && d_.no_ape) {
      const ir::TensorId src = comp_latent_.at(s);
      b_.SetOwner(static_cast<std::uint8_t>(s));
      const ir::TensorDesc sd = Desc(b_, src);
      const ir::TensorId flat = b_.Reshape(src, Shape({sd.ne(0), sd.ne(1) * sd.ne(2)}));
      const ir::TensorId projected = b_.MatMul(f_.Weight(c.kv), flat);
      latent = b_.Reshape(projected, Shape({dim, 1, sd.ne(2)}));
    } else {
      if (!kv.valid()) {
        b_.SetJoined();
        kv = b_.MatMul(f_.Weight(c.kv), x);
        comp_kv_ = kv;
        b_.SetOwner(static_cast<std::uint8_t>(s));
      }
      latent = b_.Reshape(Rows(kv, s), Shape({dim, 1, seg.rows}));
    }
    const ir::TensorId normed = EmitHeadNorm(b_, latent, d_.eps, parameters_.Norm(c.norm));
    if (!is_index && d_.no_ape) {
      if (comp_latent_.size() <= s) comp_latent_.resize(s + 1);
      comp_latent_[s] = normed;
    }
    ir::TensorId pooled =
        b_.Rope(normed,
                f_.step.HostInput(
                    {.def = &CompressorBlockStartsInput(), .ratio = ratio, .overlap = overlap}, s),
                {}, rope);
    if (c.hadamard) pooled = Hadamard(pooled, dim);
    const ir::TensorDesc cd = Desc(b_, pooled);
    const format::Shape rows_shape = Shape({cd.ne(0) * cd.ne(1), cd.ne(2)});
    const ir::TensorId stored =
        b_.View(pooled, rows_shape, ViewStrides(cd.nb[0], cd.nb[2], 0, rows_shape), 0);
    EmitKvCacheStore(
        b_, f_.State(s, c.cache), stored,
        f_.step.HostInput({.def = &CompressorBlockCellsInput(), .ratio = ratio, .overlap = overlap},
                          s, KeyOf(s, c.cache)),
        c.cache == kCompressed ? d_.kv_encoding : Encoding::kF16);
    b_.SetJoined();
    return;
  }
  {
    const SegmentRows& seg = f_.step.segments()[s];
    b_.SetOwner(static_cast<std::uint8_t>(s));
    const CellKey ring = KeyOf(s, c.ring_kv);
    const std::uint64_t blocks = CompressorBlocks(seg.rows, seg.past, ratio, overlap);
    const std::uint64_t reads = ratio * blocks;
    // [ring | the segment's rows (| a zero row)] of one side's values.
    const auto source = [&](std::uint16_t tensor, bool scores) {
      const ir::TensorId state = f_.State(s, tensor);
      const ir::TensorDesc sd = Desc(b_, state);
      const ir::TensorId whole =
          b_.View(state, Shape({sd.ne(0), sd.ne(1)}),
                  ViewStrides(sd.nb[0], sd.nb[1], 0, Shape({sd.ne(0), sd.ne(1)})), 0);
      if (scores && !score.valid()) {
        b_.SetJoined();
        const ir::TensorId gate = b_.MatMul(f_.Weight(c.gate), x);
        if (!d_.compressor_ape) {
          score = gate;
        } else {
          const ir::TensorId ape =
              b_.GetRows(f_.Weight(c.ape),
                         f_.step.HostInput({.def = &CompressorPhasesInput(), .ratio = ratio}));
          score = b_.Add(gate, ape);
        }
        b_.SetOwner(static_cast<std::uint8_t>(s));
      } else if (!scores && !kv.valid()) {
        b_.SetJoined();
        kv = b_.MatMul(f_.Weight(c.kv), x);
        if (!is_index) comp_kv_ = kv;
        b_.SetOwner(static_cast<std::uint8_t>(s));
      }
      ir::TensorId joined = b_.Concat(whole, Rows(scores ? score : kv, s), 1);
      if (overlap) {
        // dsv4_append_zero_row: a zero value (a -inf score) past the rows.
        const ir::TensorDesc jd = Desc(b_, joined);
        const ir::TensorId row =
            b_.Fill(Shape({jd.ne(0), 1}), scores ? -std::numeric_limits<float>::infinity() : 0.0F,
                    Encoding::kF32);
        joined = b_.Concat(joined, row, 1);
      }
      const ir::TensorId picked = b_.GetRows(
          joined,
          f_.step.HostInput(
              {.def = &CompressorPoolReadsInput(), .ratio = ratio, .overlap = overlap}, s, ring));
      if (!overlap) return b_.Reshape(picked, Shape({dim, ratio, blocks}));
      // The previous blocks' first halves, then the blocks' own second
      // halves, side by side per block.
      const ir::TensorDesc pd = Desc(b_, picked);
      const format::Shape half = Shape({dim, reads});
      ir::TensorId prev =
          b_.Cont(b_.View(picked, half, ViewStrides(pd.nb[0], pd.nb[1], 0, half), 0));
      prev = b_.Reshape(prev, Shape({dim, ratio, blocks}));
      ir::TensorId cur = b_.Cont(b_.View(picked, half, ViewStrides(pd.nb[0], pd.nb[1], 0, half),
                                         (reads * pd.nb[1]) + (dim * pd.nb[0])));
      cur = b_.Reshape(cur, Shape({dim, ratio, blocks}));
      return b_.Concat(prev, cur, 1);
    };
    const ir::TensorId values = source(c.ring_kv, false);
    const ir::TensorId scores = source(c.ring_score, true);
    ir::TensorId pooled = b_.Pool(
        values, scores,
        {.ratio = static_cast<std::uint32_t>(coff * ratio), .kind = ir::PoolKind::kSoftmax});
    const ir::TensorId normed = EmitHeadNorm(b_, pooled, d_.eps, parameters_.Norm(c.norm));
    if (!is_index && d_.no_ape) {
      if (comp_latent_.size() <= s) comp_latent_.resize(s + 1);
      comp_latent_[s] = normed;
    }
    pooled =
        b_.Rope(normed,
                f_.step.HostInput(
                    {.def = &CompressorBlockStartsInput(), .ratio = ratio, .overlap = overlap}, s),
                {}, rope);
    if (c.hadamard) pooled = Hadamard(pooled, dim);
    const ir::TensorDesc cd = Desc(b_, pooled);
    const format::Shape rows_shape = Shape({cd.ne(0) * cd.ne(1), cd.ne(2)});
    const ir::TensorId stored =
        b_.View(pooled, rows_shape, ViewStrides(cd.nb[0], cd.nb[2], 0, rows_shape), 0);
    EmitKvCacheStore(
        b_, f_.State(s, c.cache), stored,
        f_.step.HostInput({.def = &CompressorBlockCellsInput(), .ratio = ratio, .overlap = overlap},
                          s, KeyOf(s, c.cache)),
        c.cache == kCompressed ? d_.kv_encoding : Encoding::kF16);
    // The segment's last rows kept in the ring.
    const ir::TensorId kept_rows = f_.step.HostInput({.def = &CompressorKeptRowsInput()}, s, ring);
    const ir::TensorId kept_cells =
        f_.step.HostInput({.def = &CompressorKeptCellsInput()}, s, ring);
    b_.CacheStore(f_.State(s, c.ring_kv), b_.GetRows(Rows(kv, s), kept_rows), kept_cells);
    b_.CacheStore(f_.State(s, c.ring_score), b_.GetRows(Rows(score, s), kept_rows), kept_cells);
    b_.SetJoined();
  }
}

void Emitter::StoreWindow(std::size_t s) {
  const ir::TensorDesc kd = Desc(b_, kv_);
  const SegmentRows& seg = f_.step.segments()[s];
  b_.SetOwner(static_cast<std::uint8_t>(s));
  const format::Shape shape = Shape({d_.d, seg.rows});
  const ir::TensorId rows_of = b_.View(kv_, shape, ViewStrides(kd.nb[0], kd.nb[2], 0, shape),
                                       std::uint64_t{seg.first_row} * kd.nb[2]);
  EmitKvCacheStore(b_, f_.State(s, kWindowKv), rows_of, f_.step.StoreCells(s, KeyOf(s, kWindowKv)),
                   d_.kv_encoding);
  b_.SetJoined();
}

ir::TensorId Emitter::Query() {
  const std::uint64_t rows = f_.step.rows();
  qr_ = EmitHeadNorm(b_, b_.MatMul(f_.Weight(kQa), in_stream_), d_.eps, parameters_.Norm(kQNorm));
  const ir::TensorId q = b_.Reshape(b_.MatMul(f_.Weight(kQb), qr_), Shape({d_.d, d_.heads, rows}));
  if (!d_.q_post_norm) {
    return b_.Rope(q, f_.step.Positions(), {}, Rotation(d_, d_.d));
  }
  return EmitHeadNormRope(b_, q, d_.eps, {}, f_.step.Positions(), {}, Rotation(d_, d_.d));
}

ir::TensorId Emitter::Key() {
  const std::uint64_t rows = f_.step.rows();
  const ir::TensorId kv =
      EmitHeadNorm(b_, b_.MatMul(f_.Weight(kKv), in_stream_), d_.eps, parameters_.Norm(kKvNorm));
  return b_.Rope(b_.Reshape(kv, Shape({d_.d, 1, rows})), f_.step.Positions(), {},
                 Rotation(d_, d_.d));
}

ir::TensorId Emitter::IndexerQueries() {
  if (iq_.valid()) return iq_;
  const std::uint64_t rows = f_.step.rows();
  ir::TensorId q = b_.Reshape(b_.MatMul(f_.Weight(kIdxQ), qr_), Shape({d_.idim, d_.ih, rows}));
  q = b_.Rope(q, f_.step.Positions(), {}, Rotation(d_, d_.idim));
  iq_ = d_.indexer_hadamard ? Hadamard(q, d_.idim) : q;
  return iq_;
}

// Last completed cell's block, per query. Positions are runtime data even
// when a captured graph is reused with the same padded read length.
constexpr HostInputDef kLastBlock{
    .name = "last_candidate_block",
    .count = [](const HostInputSpec&, std::span<const SegmentRows> segs, std::uint8_t owner,
                const CellKey& key) -> std::uint64_t { return segs[owner].rows - key.first_row; },
    .emit = [](const StepInput& input, const planner::StepShape& shape,
               InputValueSink& out) -> std::expected<void, std::string> {
      const auto& c = input.cells;
      if (input.segment >= shape.segments.size() || !input.ratio || !c.block ||
          c.block > INT32_MAX || !c.capacity || c.capacity > INT32_MAX || !c.positions || c.ring ||
          c.frozen || c.fixed || c.per_row || c.recent || !c.cell_pad || input.sections != 1 ||
          input.overlap || input.ring != c.capacity)
        return std::unexpected("invalid candidate geometry");
      const auto& seg = shape.segments[input.segment];
      if (seg.packed || c.first_row >= seg.rows ||
          (std::uint64_t{seg.past} + seg.rows) / c.block > c.capacity)
        return std::unexpected("candidate rows outside position cache");
      for (std::uint64_t i = input.cells.first_row; i < seg.rows; ++i) {
        const auto visible = (seg.past + i + 1) / input.cells.block;
        out.push_back(static_cast<std::int64_t>((visible ? visible - 1 : 0) / input.ratio));
      }
      return out.Finish();
    }};

std::expected<ir::TensorId, std::string> Emitter::Selection(std::size_t s, ir::TensorId mask,
                                                            ir::TensorId raw) {
  const SegmentRows& seg = f_.step.segments()[s];
  const CellKey cells = KeyOf(s, kIndex);
  const std::uint64_t read = f_.step.ReadCells(s, cells);
  const std::uint64_t top = std::min(read, d_.top_k);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const bool rounded = f_.step.rounded_indexer_context() != 0;
  const bool owns_idx_sel =
      d_.index_source_layer < 0 || std::cmp_equal(d_.index_source_layer, f_.instance.layer);

  const std::uint64_t width = d_.candidate_block_size;
  const auto count = d_.candidate_topk_blocks;
  const auto source = d_.candidate_source_layer;
  const auto owner =
      owns_idx_sel ? static_cast<std::int32_t>(f_.instance.layer) : d_.index_source_layer;
  const bool hierarchy = count && read > width * count && owner >= source;
  const auto blocks = hierarchy ? (read + width - 1) / width : 0;
  ir::TensorId prior{};
  if (hierarchy && owner > source) {
    if (f_.shared_candidates) prior = f_.shared_candidates(source, s);
    if (!prior.valid() || Desc(b_, prior).ne(0) != blocks || Desc(b_, prior).ne(1) != seg.rows)
      return std::unexpected("missing or incompatible CSA2 candidate mask");
  }
  // TopK fills every slot even when the forced last block is partial. Intersect
  // the final mask with the candidates, including when reusing another layer's IDs.
  const auto finish = [&](ir::TensorId selected) {
    if (!prior.valid()) return selected;
    // Broadcast directly over the grouped mask. The rounded form also
    // includes a raw window prefix, which is outside candidate selection.
    if (rounded) {
      const auto desc = Desc(b_, selected);
      selected = b_.Cont(
          b_.View(selected, Shape({read, seg.rows}), desc.nb, Desc(b_, raw).ne(0) * desc.nb[0]));
    }
    if (width * blocks != read)
      selected = b_.Concat(
          selected, b_.Fill(Shape({width * blocks - read, seg.rows}), neg_inf, Encoding::kF16), 0);
    const auto grouped = b_.Reshape(selected, Shape({width, blocks, seg.rows}));
    const auto allowed =
        b_.Reshape(b_.Convert(prior, Encoding::kF16), Shape({1, blocks, seg.rows}));
    auto flat = b_.Reshape(b_.Add(grouped, allowed), Shape({width * blocks, seg.rows}));
    if (width * blocks != read)
      flat = b_.Cont(b_.View(flat, Shape({read, seg.rows}), Desc(b_, flat).nb, 0));
    return rounded ? b_.Concat(raw, flat, 0) : flat;
  };

  ir::TensorId best{};
  if (!owns_idx_sel) {
    if (!f_.shared_index_ids) {
      return std::unexpected(
          "attention.mqa: cross-layer CSA2 index consumer missing shared_index_ids callback");
    }
    best = f_.shared_index_ids(d_.index_source_layer, s);
    if (!best.valid()) {
      return std::unexpected(std::format(
          "attention.mqa: index source layer {} did not publish top-K ids for segment {}",
          d_.index_source_layer, s));
    }
    if (rounded) {
      return finish(b_.SelectedMask(raw, best,
                                    {.raw_cells = static_cast<std::uint32_t>(Desc(b_, raw).ne(0)),
                                     .cells = static_cast<std::uint32_t>(read)}));
    }
    const ir::TensorDesc bd = Desc(b_, best);
    const std::uint64_t shared_top = bd.ne(0);
    if (shared_top == 0 || shared_top > read || bd.ne(1) != seg.rows) {
      return std::unexpected(std::format(
          "attention.mqa: shared top-K ids from layer {} have incompatible shape [{}, {}] "
          "for read={} rows={}",
          d_.index_source_layer, shared_top, bd.ne(1), read, seg.rows));
    }
    const ir::TensorId zeros_shared =
        b_.Fill(Shape({1, shared_top, seg.rows, 1}), 0.0F, Encoding::kF16);
    const ir::TensorId best3 = b_.View(best, Shape({shared_top, seg.rows, 1, 1}),
                                       {bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]}, 0);
    const ir::TensorId all = b_.Fill(Shape({read, seg.rows}), neg_inf, Encoding::kF16);
    const ir::TensorDesc ad = Desc(b_, all);
    const ir::TensorId all4 =
        b_.View(all, Shape({1, read, seg.rows, 1}), {ad.nb[0], ad.nb[0], ad.nb[1], ad.nb[2]}, 0);
    const ir::TensorId masked = b_.CacheStore(all4, zeros_shared, best3);
    const ir::TensorDesc md = Desc(b_, masked);
    const ir::TensorId rows =
        b_.View(masked, Shape({read, seg.rows, 1, 1}), {md.nb[0], md.nb[2], md.nb[3], md.nb[3]}, 0);
    return finish(b_.Add(rows, mask));
  }

  // build_top_k_mask: zeros stored at the selected cells of a -inf fill of
  // the mask's shape, the causal mask added (in GGML's order: the stored
  // zeros, the selection, then the fill they are stored into).
  const ir::TensorId zeros =
      rounded ? ir::TensorId{} : b_.Fill(Shape({1, top, seg.rows, 1}), 0.0F, Encoding::kF16);
  // The indexer's selection: its queries (every owner's rows) and head
  // weights, the scores over this owner's index cells, the best.
  b_.SetJoined();
  const ir::TensorId queries = IndexerQueries();
  b_.SetOwner(static_cast<std::uint8_t>(s));
  const ir::TensorDesc qd = Desc(b_, queries);
  const format::Shape q_shape = Shape({d_.idim, d_.ih, seg.rows, 1});
  const ir::TensorId q =
      b_.View(queries, q_shape, {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * seg.rows},
              std::uint64_t{seg.first_row} * qd.nb[2]);
  const ir::TensorId keys = CacheView(f_.State(s, kIndex), read);
  if (!iw_.valid()) {
    b_.SetJoined();
    iw_ = b_.Scale(b_.MatMul(f_.Weight(kIdxProj), in_stream_),
                   1.0F / std::sqrt(static_cast<float>(d_.idim * d_.ih)));
    b_.SetOwner(static_cast<std::uint8_t>(s));
  }
  const ir::TensorDesc wd = Desc(b_, iw_);
  const format::Shape w_shape = Shape({d_.ih, seg.rows, 1, 1});
  const ir::TensorId weights = b_.View(iw_, w_shape, ViewStrides(wd.nb[0], wd.nb[1], 0, w_shape),
                                       std::uint64_t{seg.first_row} * wd.nb[1]);
  // The first indexer publishes the block mask but selects its own
  // cells from the original scores. Later indexers apply it before top-K.
  const auto filter = [&](ir::TensorId scores) -> std::expected<ir::TensorId, std::string> {
    if (!hierarchy) return scores;
    auto padded = scores;
    if (blocks * width != read)
      padded = b_.Concat(b_.Reshape(scores, Shape({read, seg.rows})),
                         b_.Fill(Shape({blocks * width - read, seg.rows}), neg_inf), 0);
    const auto grouped = b_.Reshape(padded, Shape({width, blocks, seg.rows}));
    if (std::cmp_greater(f_.instance.layer, source)) {
      // Broadcast the block mask across cells without retaining a second
      // context-sized score tensor for the lifetime of the consumer stack.
      const auto filtered = b_.Add(grouped, b_.Reshape(prior, Shape({1, blocks, seg.rows})));
      const auto flat = b_.Reshape(filtered, Shape({width * blocks, seg.rows}));
      if (width * blocks == read) return flat;
      return b_.Cont(b_.View(flat, Shape({read, seg.rows}), Desc(b_, flat).nb, 0));
    }
    if (!f_.publish_candidates) return std::unexpected("no CSA2 candidate publisher");
    const auto maxima =
        b_.GetRows(b_.Reshape(grouped, Shape({1, width, blocks, seg.rows})), b_.TopK(grouped, 1));
    auto last_cells = cells;
    last_cells.first_row = f_.step.skipped();
    const auto last = b_.Reshape(
        f_.step.HostInput({.def = &kLastBlock, .ratio = d_.candidate_block_size}, s, last_cells),
        Shape({1, seg.rows}));
    const auto forced = b_.CacheStore(b_.Reshape(maxima, Shape({1, blocks, seg.rows})),
                                      b_.Fill(Shape({1, 1, seg.rows}), -neg_inf), last);
    const auto ids = b_.TopK(b_.Reshape(forced, Shape({blocks, seg.rows})), count);
    const auto selected = b_.CacheStore(b_.Fill(Shape({1, blocks, seg.rows}), neg_inf),
                                        b_.Fill(Shape({1, count, seg.rows}), 0.0F), ids);
    f_.publish_candidates(source, s, b_.Reshape(selected, Shape({blocks, seg.rows})));
    return scores;
  };
  if (rounded) {
    // Completed blocks exclude the logical tail and all padding/dummy cells.
    // The selected IDs belong to these scores, not to the ordinary TopK path.
    auto counts =
        f_.step.VisibleCells(s, cells, read, f_.step.rounded_indexer_context() / d_.ratio);
    if (!counts) return std::unexpected(counts.error());
    auto score = filter(b_.RoundedIndexScore(q, keys, weights, *counts, f_.step.index_score));
    if (!score) return std::unexpected(score.error());
    best = b_.VisibleTopK(*score, *counts, static_cast<std::uint32_t>(top));
    if (f_.publish_index_ids) {
      f_.publish_index_ids(static_cast<std::int32_t>(f_.instance.layer), s, best);
    }
    return finish(b_.SelectedMask(raw, best,
                                  {.raw_cells = static_cast<std::uint32_t>(Desc(b_, raw).ne(0)),
                                   .cells = static_cast<std::uint32_t>(read)}));
  }
  auto score = filter(b_.IndexScore(q, keys, weights, mask, f_.step.index_score));
  if (!score) return std::unexpected(score.error());
  best = b_.Cont(b_.TopK(*score, static_cast<std::uint32_t>(top)));
  if (f_.publish_index_ids) {
    f_.publish_index_ids(static_cast<std::int32_t>(f_.instance.layer), s, best);
  }
  const ir::TensorDesc bd = Desc(b_, best);
  const ir::TensorId best3 =
      b_.View(best, Shape({top, seg.rows, 1, 1}), {bd.nb[0], bd.nb[1], bd.nb[2], bd.nb[3]}, 0);
  const ir::TensorId all = b_.Fill(Shape({read, seg.rows}), neg_inf, Encoding::kF16);
  const ir::TensorDesc ad = Desc(b_, all);
  const ir::TensorId all4 =
      b_.View(all, Shape({1, read, seg.rows, 1}), {ad.nb[0], ad.nb[0], ad.nb[1], ad.nb[2]}, 0);
  const ir::TensorId masked = b_.CacheStore(all4, zeros, best3);
  const ir::TensorDesc md = Desc(b_, masked);
  const ir::TensorId rows =
      b_.View(masked, Shape({read, seg.rows, 1, 1}), {md.nb[0], md.nb[2], md.nb[3], md.nb[3]}, 0);
  return finish(b_.Add(rows, mask));
}

std::expected<ir::TensorId, std::string> Emitter::Attend(std::size_t s) {
  const SegmentRows& seg = f_.step.segments()[s];
  b_.SetOwner(static_cast<std::uint8_t>(s));
  // Its rows' queries.
  const ir::TensorId queries =
      EmitSegmentQueries(b_, q_, d_.d, d_.heads, seg, /*elide_single=*/false, /*rank4_view=*/true);
  // Its window cells, then its compressed rows, as one K (and V).
  const CellKey window_cells = KeyOf(s, kWindowKv);
  const std::uint64_t window_read = f_.step.ReadCells(s, window_cells);
  if (d_.cache == Cache::kInjected && std::uint64_t{seg.rows} + d_.window > window_cells.capacity) {
    return std::unexpected(std::format("{} rows and a window of {} in a ring of {} cells", seg.rows,
                                       d_.window, window_cells.capacity));
  }
  ir::TensorId k = CacheView(f_.State(s, kWindowKv), window_read);
  std::uint64_t compressed_read = 0;
  if (d_.ratio != 0) {
    const CellKey cells = KeyOf(s, kCompressed);
    compressed_read = f_.step.ReadCells(s, cells);
    k = b_.Concat(k, CacheView(f_.State(s, kCompressed), compressed_read), 2);
  }
  const ir::TensorId keys = b_.Permute(k, {0, 2, 1, 3});
  const ir::TensorId values = b_.Permute(k, {0, 2, 1, 3});
  auto window_mask = f_.step.Mask(s, window_cells, static_cast<std::uint32_t>(d_.window),
                                  d_.cache == Cache::kInjected);
  if (!window_mask) return std::unexpected(window_mask.error());
  // Keep the original typed mask and take only its live queries. Padding
  // may have to be rebuilt when the dropped row count is not aligned.
  const auto suffix_mask = [&](ir::TensorId full) {
    const auto d = Desc(b_, full);
    auto suffix = b_.View(full, Shape({d.ne(0), seg.rows}), d.nb, d.nb[1] * f_.step.skipped());
    if (seg.rows >= 1024 && seg.rows % kMaskRowAlign) {
      suffix = b_.Concat(suffix,
                         b_.Fill(Shape({d.ne(0), kMaskRowAlign - seg.rows % kMaskRowAlign}),
                                 -std::numeric_limits<float>::infinity(), Encoding::kF16),
                         1);
    }
    return suffix;
  };
  if (f_.step.skipped()) {
    // Only this suffix was written. Hide all other window slots, including
    // stale ring entries for the discarded prefix.
    const auto written = b_.CacheStore(
        b_.Fill(Shape({1, window_read}), -std::numeric_limits<float>::infinity(), Encoding::kF16),
        b_.Fill(Shape({1, seg.rows}), 0.0F, Encoding::kF16), f_.step.StoreCells(s, window_cells));
    window_mask = b_.Add(suffix_mask(*window_mask), b_.Reshape(written, Shape({window_read, 1})));
  }
  ir::TensorId mask = *window_mask;
  std::uint32_t n_kv_max = 0;
  const bool rounded = f_.step.rounded_indexer_context() != 0;
  if (d_.ratio != 0) {
    if (d_.indexer) {
      n_kv_max = static_cast<std::uint32_t>(std::min(window_read, d_.window) +
                                            std::min(compressed_read, d_.top_k));
    } else if (rounded) {
      n_kv_max = static_cast<std::uint32_t>(std::min(window_read, d_.window) + compressed_read);
    }
    if (d_.indexer && rounded) {
      auto selected = Selection(s, ir::TensorId{}, MaskRows(*window_mask, seg.rows));
      if (!selected) return std::unexpected(selected.error());
      ir::TensorId rows_mask = *selected;
      const ir::TensorDesc rm_d = Desc(b_, rows_mask);
      if (rm_d.ne(0) != window_read + compressed_read)
        return std::unexpected("rounded indexer mask differs from the actual attention bank");
      if (seg.rows >= 1024 && seg.rows % kMaskRowAlign != 0) {
        const std::uint64_t padded_rows =
            ((std::uint64_t{seg.rows} + kMaskRowAlign - 1ULL) / kMaskRowAlign) * kMaskRowAlign;
        if (rm_d.ne(1) < padded_rows) {
          const ir::TensorId pad_rows =
              b_.Fill(Shape({rm_d.ne(0), padded_rows - rm_d.ne(1)}),
                      -std::numeric_limits<float>::infinity(), Encoding::kF16);
          rows_mask = b_.Concat(rows_mask, pad_rows, 1);
        }
      }
      mask = rows_mask;
    } else {
      auto compressed_mask = f_.step.Mask(s, KeyOf(s, kCompressed), 0);
      if (!compressed_mask) return std::unexpected(compressed_mask.error());
      if (f_.step.skipped()) compressed_mask = suffix_mask(*compressed_mask);
      const std::uint64_t mask_rows =
          seg.rows >= 1024 && seg.rows % kMaskRowAlign != 0
              ? ((std::uint64_t{seg.rows} + kMaskRowAlign - 1ULL) / kMaskRowAlign) * kMaskRowAlign
              : std::uint64_t{seg.rows};
      ir::TensorId rows_mask =
          MaskRows(*compressed_mask, d_.indexer ? std::uint64_t{seg.rows} : mask_rows);
      if (d_.indexer) {
        auto selected = Selection(s, rows_mask, ir::TensorId{});
        if (!selected) return std::unexpected(selected.error());
        rows_mask = *selected;
        const ir::TensorDesc cm_d = Desc(b_, *compressed_mask);
        const std::uint64_t cur_rows = b_.tensor(rows_mask).ne(1);
        if (cur_rows < mask_rows && cm_d.ne(1) >= mask_rows &&
            cm_d.ne(0) == b_.tensor(rows_mask).ne(0)) {
          const format::Shape pad_sh = Shape({cm_d.ne(0), mask_rows - cur_rows});
          const ir::TensorId pad_view =
              b_.View(*compressed_mask, pad_sh, ViewStrides(cm_d.nb[0], cm_d.nb[1], 0, pad_sh),
                      cur_rows * cm_d.nb[1]);
          rows_mask = b_.Concat(rows_mask, pad_view, 1);
        }
      }
      mask = b_.Concat(MaskRows(*window_mask, mask_rows), rows_mask, 0);
    }
  } else if (rounded && d_.cache == Cache::kRing) {
    n_kv_max = static_cast<std::uint32_t>(std::min(window_read, d_.window));
  }
  const bool sparse_any = rounded && (d_.d == 256 || d_.d == 512) && n_kv_max != 0;
  return EmitSegmentAttention(b_, queries, keys, values, mask, f_.Weight(kSinks),
                              {.scale = 1.0F / std::sqrt(static_cast<float>(d_.d)),
                               .sinks = true,
                               .accumulate = ir::Accumulate::kF32,
                               .sparse_any = sparse_any,
                               .n_kv_max = n_kv_max},
                              d_.d, d_.heads, seg.rows);
}

std::expected<FragmentOut, std::string> Emitter::Emit() {
  if (d_.placement == "pre" || d_.placement == "sandwich") {
    in_stream_ = b_.Mul(b_.RmsNorm(f_.stream, d_.eps), parameters_.Norm(kNorm));
  }
  const auto segments = f_.step.segments();
  const Comp comp_c{.kv = kCompKv,
                    .gate = kCompGate,
                    .ape = kCompApe,
                    .norm = kCompNorm,
                    .cache = kCompressed,
                    .ring_kv = kCompressedKv,
                    .ring_score = kCompressedScore,
                    .dim = d_.d,
                    .hadamard = false};
  const Comp idx_c{.kv = kIdxKv,
                   .gate = kIdxGate,
                   .ape = kIdxApe,
                   .norm = kIdxNorm,
                   .cache = kIndex,
                   .ring_kv = kIndexKv,
                   .ring_score = kIndexScore,
                   .dim = d_.idim,
                   .hadamard = d_.indexer_hadamard};
  std::vector<ir::TensorId> outs;
  outs.reserve(segments.size());
  const bool owns_kv = d_.ratio != 0 && (d_.kv_source_layer < 0 ||
                                         std::cmp_equal(d_.kv_source_layer, f_.instance.layer));
  const bool owns_idx_sel =
      d_.indexer &&
      (d_.index_source_layer < 0 || std::cmp_equal(d_.index_source_layer, f_.instance.layer));
  const bool owns_idx_k = d_.indexer && (d_.kv_source_layer < 0 ||
                                         std::cmp_equal(d_.kv_source_layer, f_.instance.layer));
  if (segments.size() > 1) {
    b_.SetJoined();
    if (owns_kv) {
      comp_kv_ = b_.MatMul(f_.Weight(kCompKv), in_stream_);
      if (d_.ratio > 1) {
        const ir::TensorId gate = b_.MatMul(f_.Weight(kCompGate), in_stream_);
        if (!d_.compressor_ape) {
          comp_score_ = gate;
        } else {
          const ir::TensorId ape =
              b_.GetRows(f_.Weight(kCompApe),
                         f_.step.HostInput({.def = &CompressorPhasesInput(), .ratio = d_.ratio}));
          comp_score_ = b_.Add(gate, ape);
        }
      }
    }
    if (owns_idx_k && !d_.no_ape) {
      idx_kv_ = b_.MatMul(f_.Weight(kIdxKv), in_stream_);
      const ir::TensorId gate = b_.MatMul(f_.Weight(kIdxGate), in_stream_);
      const ir::TensorId ape =
          b_.GetRows(f_.Weight(kIdxApe),
                     f_.step.HostInput({.def = &CompressorPhasesInput(), .ratio = d_.ratio}));
      idx_score_ = b_.Add(gate, ape);
    }
    if (f_.stream_needed) q_ = Query();
    kv_ = Key();
    if (f_.stream_needed && d_.ratio != 0 && owns_idx_sel) {
      (void)IndexerQueries();
      iw_ = b_.Scale(b_.MatMul(f_.Weight(kIdxProj), in_stream_),
                     1.0F / std::sqrt(static_cast<float>(d_.idim * d_.ih)));
    }
    for (std::size_t s = 0; s < segments.size(); ++s) {
      if (owns_kv) Compressor(comp_c, s);
      if (owns_idx_k) Compressor(idx_c, s);
      StoreWindow(s);
      if (f_.stream_needed) {
        auto one = Attend(s);
        b_.SetJoined();
        if (!one) return std::unexpected(one.error());
        outs.push_back(*one);
      }
    }
    if (!f_.stream_needed) return FragmentOut{.stream = f_.stream};
  } else {
    // The compressors' stores and ring rows first.
    if (owns_kv) Compressor(comp_c, 0);
    if (owns_idx_k) Compressor(idx_c, 0);
    if (const auto keep = f_.step.query_rows(); keep && keep < f_.step.rows()) {
      const auto suffix = [&](ir::TensorId id) {
        const auto d = Desc(b_, id);
        return b_.View(id, Shape({d.ne(0), keep}), d.nb, (d.ne(1) - keep) * d.nb[1]);
      };
      f_.stream = suffix(f_.stream);
      in_stream_ = suffix(in_stream_);
      f_.step.KeepSuffix(keep);
    }
    if (f_.stream_needed && !q_.valid()) q_ = Query();
    if (!kv_.valid()) kv_ = Key();
    StoreWindow(0);
    if (!f_.stream_needed) return FragmentOut{.stream = f_.stream};
    auto one = Attend(0);
    b_.SetJoined();
    if (!one) return std::unexpected(one.error());
    outs.push_back(*one);
  }
  const ir::TensorId joined = JoinSegmentOutputs(b_, outs);
  const std::uint64_t rows = f_.step.rows();
  // Each head rotated back, then the grouped output product.
  ir::TensorId out = b_.Reshape(joined, Shape({d_.d, d_.heads, rows}));
  out = b_.Rope(out, f_.step.Positions(), {}, Rotation(d_, d_.d, true));
  const std::uint64_t per = d_.heads / d_.groups * d_.d;
  out = b_.Permute(b_.Reshape(out, Shape({per, d_.groups, rows})), {0, 2, 1, 3});
  const ir::TensorId o_w = f_.Weight(kOutA);
  const auto o_desc = Desc(b_, o_w);
  const ir::TensorId groups = (o_desc.ne(0) == per && o_desc.ne(1) == d_.o_rank &&
                               o_desc.ne(2) == d_.groups && o_desc.ne(3) == 1)
                                  ? o_w
                                  : b_.Reshape(o_w, Shape({per, d_.o_rank, d_.groups}));
  // Permuting a singleton axis leaves the addressed sequence packed.
  // Canonicalize those strides with a view on both sides of the product.
  const bool trellis = o_desc.format.encoding == format::Encoding::kExl3Trellis;
  if (trellis) {
    const auto input = Desc(b_, out);
    out = ir::IsContiguous(input) ? b_.Reshape(out, input.shape()) : b_.Cont(out);
  }
  ir::TensorId low = b_.Permute(b_.MatMul(groups, out), {0, 2, 1, 3});
  const auto packed = Shape({d_.o_rank * d_.groups, rows});
  low = trellis && ir::IsContiguous(Desc(b_, low)) ? b_.Reshape(low, packed) : b_.Cont(low, packed);
  ir::TensorId projected = b_.MatMul(f_.Weight(kOutB), low);
  if (d_.placement == "sandwich") {
    projected = b_.Mul(b_.RmsNorm(projected, d_.eps), parameters_.Norm(kPostNorm));
  }
  if (d_.placement == "pre" || d_.placement == "sandwich") {
    projected = b_.Add(projected, f_.stream);
  }
  return FragmentOut{.stream = projected};
}

std::expected<FragmentOut, std::string> Emitter::Inject() {
  if (d_.cache != Cache::kInjected) return std::unexpected("an injection into no injected ring");
  const auto segments = f_.step.segments();
  const ir::TensorId input = f_.stream;
  const std::uint64_t injected = Desc(b_, input).ne(1);
  // The injected rows' positions: each segment's last rows.
  ir::TensorId positions = f_.step.Positions();
  std::uint64_t total = 0;
  std::vector<std::uint64_t> kept(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    kept[s] = std::min<std::uint64_t>(segments[s].rows, KeyOf(s, kWindowKv).capacity);
    total += kept[s];
  }
  if (total != injected) return std::unexpected("an injected input of other rows than its rings'");
  if (total != f_.step.rows()) {
    ir::TensorId joined{};
    for (std::size_t s = 0; s < segments.size(); ++s) {
      const SegmentRows& seg = segments[s];
      const format::Shape shape = Shape({kept[s]});
      const ir::TensorId one =
          b_.View(f_.step.Positions(), shape, {4, 4 * kept[s], 4 * kept[s], 4 * kept[s]},
                  4 * (std::uint64_t{seg.first_row} + seg.rows - kept[s]));
      joined = joined.valid() ? b_.Concat(joined, one, 0) : one;
    }
    positions = joined;
  }
  ir::TensorId kv =
      EmitHeadNorm(b_, b_.MatMul(f_.Weight(kKv), input), d_.eps, parameters_.Norm(kKvNorm));
  kv = b_.Rope(b_.Reshape(kv, Shape({d_.d, 1, injected})), positions, {}, Rotation(d_, d_.d));
  const ir::TensorDesc kd = Desc(b_, kv);
  std::uint64_t first = 0;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b_.SetOwner(static_cast<std::uint8_t>(s));
    const format::Shape shape = Shape({d_.d, kept[s]});
    const ir::TensorId rows =
        b_.View(kv, shape, ViewStrides(kd.nb[0], kd.nb[2], 0, shape), first * kd.nb[2]);
    const CellKey ring = KeyOf(s, kWindowKv);
    EmitKvCacheStore(b_, f_.State(s, kWindowKv), rows,
                     f_.step.HostInput({.def = &CompressorKeptCellsInput()}, s, ring),
                     d_.kv_encoding);
    b_.SetJoined();
    first += kept[s];
  }
  return FragmentOut{.stream = input};
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  Emitter e(f);
  return e.Emit();
}

std::expected<FragmentOut, std::string> Inject(Fragment& f) {
  Emitter e(f);
  return e.Inject();
}

// ------------------------------------------------------------- reference

// A position's cell in a ring of `cap` cells (or its own: a cell per
// position), and the position a cell holds once `end` positions are
// stored (-1: none).
std::int64_t Held(std::uint64_t c, std::uint64_t end, std::uint64_t cap, bool ring) {
  if (c >= end) return -1;
  if (!ring) return static_cast<std::int64_t>(c);
  return static_cast<std::int64_t>(c + (((end - 1 - c) / cap) * cap));
}

// The normalized Hadamard product of each run of `n` values.
void HadamardRows(std::span<double> v, std::uint64_t n) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(n));
  std::vector<double> out(n);
  for (std::size_t r = 0; r + n <= v.size(); r += n) {
    for (std::uint64_t i = 0; i < n; ++i) {
      double s = 0.0;
      for (std::uint64_t k = 0; k < n; ++k) {
        s += (std::popcount(i & k) % 2 == 0 ? scale : -scale) * v[r + k];
      }
      out[i] = s;
    }
    std::ranges::copy(out, v.begin() + static_cast<std::ptrdiff_t>(r));
  }
}

// One compressor's reference over a segment: its blocks pooled, normed,
// rotated (and multiplied by the Hadamard matrix) into its cache, then its
// ring rows kept. `kv` and `score` are the segment's rows' projections
// (the score with its position embedding's row).
std::expected<void, std::string> CompressorReference(
    const Dims& d, std::span<const double> kv, std::span<const double> score, std::uint64_t dim,
    bool overlap, bool hadamard, std::span<const float> norm, const RefSegment& seg,
    std::vector<double>& cache, std::uint64_t cache_cells, std::vector<double>& ring_kv,
    std::vector<double>& ring_score, std::uint64_t ring_cells,
    Encoding cache_encoding = Encoding::kF16, RowCodecFn store_row = nullptr,
    std::vector<double>* latent_out = nullptr) {
  const std::uint64_t ratio = d.ratio;
  const std::uint64_t width = (overlap ? 2 : 1) * dim;
  const std::uint64_t past = seg.past;
  const std::uint64_t end = past + seg.rows;
  const double neg_inf = -std::numeric_limits<double>::infinity();
  // A position's projection row: the segment's, the ring's, or (before 0)
  // a zero value under a -inf score.
  const auto value = [&](std::int64_t pos, std::uint64_t i, bool scores) -> double {
    if (pos < 0) return scores ? neg_inf : 0.0;
    const auto p = static_cast<std::uint64_t>(pos);
    if (p >= past && p < end) return (scores ? score : kv)[((p - past) * width) + i];
    return (scores ? ring_score : ring_kv)[((p % ring_cells) * width) + i];
  };
  // The blocks: those completed, then the dummy where the plan wants one.
  struct Block {
    std::int64_t start;
    std::uint64_t cell;
    bool dummy;
  };
  std::vector<Block> blocks;
  for (std::uint64_t pos = past; pos < end; ++pos) {
    if ((pos + 1) % ratio == 0) {
      blocks.push_back({.start = static_cast<std::int64_t>(pos + 1 - ratio),
                        .cell = pos / ratio,
                        .dummy = false});
    }
  }
  const std::uint64_t want = CompressorBlocks(seg.rows, seg.past, d.ratio, overlap);
  if (blocks.size() + 1 == want) {
    blocks.push_back({.start = 0, .cell = cache_cells - 1, .dummy = true});
  } else if (blocks.size() != want) {
    return std::unexpected("compressor reference: the blocks are not the plan's");
  }
  const ir::RopeParams rope = Rotation(d, dim);
  for (const Block& block : blocks) {
    if (block.cell >= cache_cells) return std::unexpected("compressor reference: past the cache");
    std::vector<double> pooled(dim);
    for (std::uint64_t c = 0; c < dim; ++c) {
      // Each pooled position's value and score of channel c.
      std::vector<std::pair<double, double>> runs;
      // With overlap, the previous block's positions' first halves.
      for (std::uint64_t j = 0; overlap && j < ratio; ++j) {
        const std::int64_t prev = block.dummy ? static_cast<std::int64_t>(past)
                                              : block.start - static_cast<std::int64_t>(ratio) +
                                                    static_cast<std::int64_t>(j);
        runs.emplace_back(value(prev, c, false), value(prev, c, true));
      }
      // The block's own positions' (second halves, with overlap).
      for (std::uint64_t j = 0; j < ratio; ++j) {
        const std::int64_t own = block.dummy ? static_cast<std::int64_t>(past)
                                             : block.start + static_cast<std::int64_t>(j);
        const std::uint64_t at = overlap ? dim + c : c;
        runs.emplace_back(value(own, at, false), value(own, at, true));
      }
      double top = neg_inf;
      for (const auto& r : runs) top = std::max(top, r.second);
      if (std::isinf(top)) continue;  // every score -inf: 0
      double sum = 0.0;
      double acc = 0.0;
      for (const auto& [v, sc] : runs) {
        const double e = std::exp(sc - top);
        sum += e;
        acc += e * v;
      }
      pooled[c] = acc / sum;
    }
    RmsRows(pooled, dim, d.eps, norm);
    if (latent_out != nullptr) {
      latent_out->insert(latent_out->end(), pooled.begin(), pooled.end());
    }
    RotateHeads(pooled, 1, dim, rope, block.start);
    if (hadamard) HadamardRows(pooled, dim);
    if (cache_encoding == Encoding::kQ8_0 && store_row == nullptr) {
      return std::unexpected("Q8_0 compressor reference state requires the block row codec");
    }
    if (auto stored =
            StoreKvCacheRow(cache, block.cell, pooled, 0, 1, dim, cache_encoding, store_row);
        !stored) {
      return stored;
    }
  }
  // The segment's last rows into the ring.
  const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, ring_cells);
  for (std::uint64_t i = seg.rows - kept; i < seg.rows; ++i) {
    const std::uint64_t cell = (past + i) % ring_cells;
    for (std::uint64_t c = 0; c < width; ++c) {
      ring_kv[(cell * width) + c] = Stored(Encoding::kF32, kv[(i * width) + c]);
      ring_score[(cell * width) + c] = Stored(Encoding::kF32, score[(i * width) + c]);
    }
  }
  return {};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  if (d.kv_encoding == Encoding::kQ8_0 && io.store_row == nullptr) {
    return std::unexpected("Q8_0 reference state requires the block row codec");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t rows = io.rows();
  std::size_t tensors = 1;
  if (d.ratio != 0) {
    tensors = d.indexer ? 7 : 4;
  }
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size() ||
      io.state_cells.size() != tensors) {
    return std::unexpected("mqa reference: a stream or state of another shape");
  }
  const bool owns_kv =
      d.ratio != 0 && (d.kv_source_layer < 0 || std::cmp_equal(d.kv_source_layer, in.layer));
  const bool owns_idx_sel =
      d.indexer && (d.index_source_layer < 0 || std::cmp_equal(d.index_source_layer, in.layer));
  const bool owns_idx_k =
      d.indexer && (d.kv_source_layer < 0 || std::cmp_equal(d.kv_source_layer, in.layer));
  if (d.indexer && !owns_idx_sel && !io.shared_index_ids) {
    return std::unexpected(
        "attention.mqa reference: cross-layer CSA2 index consumer missing shared_index_ids "
        "callback");
  }
  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (std::uint16_t role : {kQNorm, kKvNorm, kCompNorm, kIdxNorm, kNorm, kPostNorm}) {
      if (role >= io.weights.size() || io.weights.at(role).empty()) continue;
      adjusted[role].assign(io.weights.at(role).begin(), io.weights.at(role).end());
      for (float& value : adjusted[role]) value += 1.0F;
    }
  }
  const auto weight = [&](std::uint16_t role) {
    return std::span<const float>(adjusted[role].empty() ? io.weights.at(role) : adjusted[role]);
  };
  const std::vector<double> residual = io.stream;
  std::vector<double> in_stream = io.stream;
  if (d.placement == "pre" || d.placement == "sandwich") {
    RmsRows(in_stream, w, d.eps, weight(kNorm));
  }
  // Every row's projections.
  std::vector<double> qr = Product(weight(kQa), w, d.q_rank, in_stream);
  RmsRows(qr, d.q_rank, d.eps, weight(kQNorm));
  std::vector<double> q = Product(weight(kQb), d.q_rank, d.heads * d.d, qr);
  if (d.q_post_norm) RmsRows(q, d.d, d.eps, {});
  std::vector<double> kv = Product(weight(kKv), w, d.d, in_stream);
  RmsRows(kv, d.d, d.eps, weight(kKvNorm));
  const std::uint64_t coff = Coff(d);
  std::vector<double> ckv;
  std::vector<double> cscore;
  std::vector<double> ikv;
  std::vector<double> iscore;
  std::vector<double> iq;
  std::vector<double> iw;
  const auto projections =
      [&](std::uint16_t kv_role, std::uint16_t gate_role, std::uint16_t ape_role,
          std::uint64_t width, std::vector<double>& kv_out, std::vector<double>& score_out,
          bool use_gate, bool use_ape, std::span<const double> x_in, std::uint64_t x_width) {
        kv_out = Product(weight(kv_role), x_width, width, x_in);
        if (!use_gate) {
          score_out.assign(rows * width, 0.0);
          return;
        }
        score_out = Product(weight(gate_role), x_width, width, x_in);
        if (!use_ape) return;
        const std::span<const float> ape = weight(ape_role);
        std::uint64_t r = 0;
        for (const RefSegment& s : io.segments) {
          for (std::uint64_t i = 0; i < s.rows; ++i, ++r) {
            const std::uint64_t phase = (s.past + i) % d.ratio;
            for (std::uint64_t c = 0; c < width; ++c) {
              score_out[(r * width) + c] += static_cast<double>(ape[(phase * width) + c]);
            }
          }
        }
      };
  if (owns_kv) {
    projections(kCompKv, kCompGate, kCompApe, coff * d.d, ckv, cscore, d.ratio > 1,
                d.compressor_ape, in_stream, w);
  }
  if (owns_idx_k && !d.no_ape) {
    projections(kIdxKv, kIdxGate, kIdxApe, 2ULL * d.idim, ikv, iscore, true, true, in_stream, w);
  }
  if (owns_idx_sel) {
    iq = Product(weight(kIdxQ), d.q_rank, d.ih * d.idim, qr);
    iw = Product(weight(kIdxProj), w, d.ih, in_stream);
    const double scale = 1.0F / std::sqrt(static_cast<float>(d.idim * d.ih));
    for (double& v : iw) v *= scale;
  }
  const ir::RopeParams rope_d = Rotation(d, d.d);
  const ir::RopeParams rope_inv = Rotation(d, d.d, true);
  const ir::RopeParams rope_idim = Rotation(d, d.idim);
  const double attn_scale = 1.0 / std::sqrt(static_cast<double>(d.d));
  std::vector<double> attended(rows * d.heads * d.d, 0.0);
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& st = io.state[si];
    const std::uint64_t end = std::uint64_t{seg.past} + seg.rows;
    const auto rows_of = [&](const std::vector<double>& t, std::uint64_t width) {
      return std::span<const double>(t).subspan(first * width, std::uint64_t{seg.rows} * width);
    };
    std::vector<double> comp_latent;
    if (owns_kv) {
      auto ok = CompressorReference(d, rows_of(ckv, coff * d.d), rows_of(cscore, coff * d.d), d.d,
                                    d.overlap, false, weight(kCompNorm), seg, st.at(kCompressed),
                                    io.state_cells.at(kCompressed), st.at(kCompressedKv),
                                    st.at(kCompressedScore), io.state_cells.at(kCompressedKv),
                                    d.kv_encoding, io.store_row, d.no_ape ? &comp_latent : nullptr);
      if (!ok) return ok;
    }
    if (owns_idx_k) {
      if (d.no_ape) {
        const std::uint64_t nblocks = CompressorBlocks(seg.rows, seg.past, d.ratio, false);
        std::vector<double> idx_blocks = Product(weight(kIdxKv), d.d, d.idim, comp_latent);
        RmsRows(idx_blocks, d.idim, d.eps, weight(kIdxNorm));
        std::uint64_t b_idx = 0;
        for (std::uint64_t pos = seg.past; pos < end; ++pos) {
          if ((pos + 1) % d.ratio == 0) {
            const auto start = static_cast<std::int64_t>(pos + 1 - d.ratio);
            const std::uint64_t cell = pos / d.ratio;
            auto row = std::span(idx_blocks).subspan(b_idx * d.idim, d.idim);
            RotateHeads(row, 1, d.idim, rope_idim, start);
            if (d.indexer_hadamard) HadamardRows(row, d.idim);
            if (auto stored = StoreKvCacheRow(st.at(kIndex), cell, idx_blocks, b_idx, 1, d.idim,
                                              Encoding::kF16, io.store_row);
                !stored) {
              return stored;
            }
            ++b_idx;
          }
        }
        if (b_idx + 1 == nblocks) {
          const std::uint64_t cell = io.state_cells.at(kIndex) - 1;
          auto row = std::span(idx_blocks).subspan(b_idx * d.idim, d.idim);
          RotateHeads(row, 1, d.idim, rope_idim, 0);
          if (d.indexer_hadamard) HadamardRows(row, d.idim);
          if (auto stored = StoreKvCacheRow(st.at(kIndex), cell, idx_blocks, b_idx, 1, d.idim,
                                            Encoding::kF16, io.store_row);
              !stored) {
            return stored;
          }
        }
      } else {
        auto ok = CompressorReference(
            d, rows_of(ikv, 2ULL * d.idim), rows_of(iscore, 2ULL * d.idim), d.idim, true,
            d.indexer_hadamard, weight(kIdxNorm), seg, st.at(kIndex), io.state_cells.at(kIndex),
            st.at(kIndexKv), st.at(kIndexScore), io.state_cells.at(kIndexKv));
        if (!ok) return ok;
      }
    }
    // Rotations, then the key's store.
    const std::uint64_t window_cap = io.state_cells.at(kWindowKv);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = first + t;
      const auto pos = static_cast<std::int64_t>(seg.past + t);
      RotateHeads(std::span(q).subspan(r * d.heads * d.d, d.heads * d.d), d.heads, d.d, rope_d,
                  pos);
      RotateHeads(std::span(kv).subspan(r * d.d, d.d), 1, d.d, rope_d, pos);
      if (owns_idx_sel) {
        const auto row = std::span(iq).subspan(r * d.ih * d.idim, d.ih * d.idim);
        RotateHeads(row, d.ih, d.idim, rope_idim, pos);
        if (d.indexer_hadamard) HadamardRows(row, d.idim);
      }
      const std::uint64_t cell =
          d.cache == Cache::kFull ? seg.past + t : (seg.past + t) % window_cap;
      if (d.cache == Cache::kFull && cell >= window_cap) {
        return std::unexpected("mqa reference: a row past the cache");
      }
      if (auto stored =
              StoreKvCacheRow(st.at(kWindowKv), cell, kv, r, 1, d.d, d.kv_encoding, io.store_row);
          !stored) {
        return stored;
      }
    }
    // The cells each row reads: its window's, then its compressed rows'.
    const std::uint64_t window_read =
        d.cache == Cache::kFull ? std::min<std::uint64_t>(window_cap, seg.read_cells) : window_cap;
    std::uint64_t compressed_read = 0;
    if (d.ratio != 0) {
      compressed_read = std::min<std::uint64_t>(
          io.state_cells.at(kCompressed), CompressedReadCells(end, d.ratio, CompressedCellPad()));
    }
    const auto source = d.candidate_source_layer;
    const bool hierarchy =
        owns_idx_sel && source >= 0 && d.candidate_block_size && d.candidate_topk_blocks &&
        compressed_read > std::uint64_t{d.candidate_block_size} * d.candidate_topk_blocks;
    RefIO::Candidates candidates;
    const RefIO::Candidates* prior = nullptr;
    if (hierarchy && std::cmp_equal(in.layer, source)) {
      if (!io.publish_candidates) return std::unexpected("missing CSA2 candidate publisher");
      candidates.resize(seg.rows);
    } else if (hierarchy && std::cmp_greater(in.layer, source)) {
      prior = io.shared_candidates ? io.shared_candidates(source, si) : nullptr;
      if (!prior || prior->size() < seg.rows) return std::unexpected("missing CSA2 candidates");
    }
    std::vector<std::vector<std::int32_t>> seg_selected;
    if (owns_idx_sel && io.publish_index_ids) seg_selected.resize(seg.rows);
    const std::vector<std::vector<std::int32_t>>* shared_sel = nullptr;
    if (d.indexer && !owns_idx_sel) {
      shared_sel = io.shared_index_ids(d.index_source_layer, si);
      if (!shared_sel || shared_sel->size() < seg.rows) {
        return std::unexpected(std::format(
            "attention.mqa reference: index source layer {} missing shared top-K ids for segment "
            "{}",
            d.index_source_layer, si));
      }
    }
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = first + t;
      const std::uint64_t pos = seg.past + t;
      std::vector<std::pair<const std::vector<double>*, std::uint64_t>> cells;
      for (std::uint64_t c = 0; c < window_read; ++c) {
        const std::int64_t held = Held(c, end, window_cap, d.cache != Cache::kFull);
        if (held < 0) continue;
        const auto h = static_cast<std::uint64_t>(held);
        const bool seen = d.cache == Cache::kInjected ? (h > pos || pos - h < d.window)
                                                      : (h <= pos && pos - h < d.window);
        if (seen) cells.emplace_back(&st.at(kWindowKv), c);
      }
      if (d.ratio != 0) {
        const std::uint64_t visible = std::min<std::uint64_t>((pos + 1) / d.ratio, compressed_read);
        std::vector<bool> keep(visible, true);
        if (owns_idx_sel && (visible > d.top_k || prior || !candidates.empty())) {
          // The indexer's best top_k of the visible rows (the lower first
          // among equals).
          std::vector<std::pair<double, std::uint64_t>> scored;
          const auto& keys = st.at(kIndex);
          const auto* allowed = prior ? &(*prior)[prior->size() - seg.rows + t] : nullptr;
          if (allowed && allowed->size() != visible)
            return std::unexpected("incompatible CSA2 candidates");
          for (std::uint64_t c = 0; c < visible; ++c) {
            if (allowed && !(*allowed)[c]) continue;
            double s = 0.0;
            for (std::uint64_t h = 0; h < d.ih; ++h) {
              double dot = 0.0;
              for (std::uint64_t j = 0; j < d.idim; ++j) {
                dot += iq[(r * d.ih * d.idim) + (h * d.idim) + j] * keys[(c * d.idim) + j];
              }
              s += iw[(r * d.ih) + h] * std::max(dot, 0.0);
            }
            scored.emplace_back(s, c);
          }
          if (!candidates.empty()) {
            std::vector<float> logits;
            for (const auto& entry : scored) logits.push_back(static_cast<float>(entry.first));
            candidates[t] = SelectCandidateBlocks(logits, visible, d.candidate_topk_blocks,
                                                  d.candidate_block_size);
          }
          std::ranges::stable_sort(scored,
                                   [](const auto& a, const auto& b) { return a.first > b.first; });
          std::ranges::fill(keep, false);
          for (std::uint64_t i = 0; i < std::min<std::uint64_t>(d.top_k, scored.size()); ++i) {
            keep[scored[i].second] = true;
            if (!seg_selected.empty()) {
              seg_selected[t].push_back(static_cast<std::int32_t>(scored[i].second));
            }
          }
        } else if (owns_idx_sel && !seg_selected.empty()) {
          for (std::uint64_t c = 0; c < visible; ++c) {
            seg_selected[t].push_back(static_cast<std::int32_t>(c));
          }
        } else if (d.indexer && !owns_idx_sel) {
          std::ranges::fill(keep, false);
          for (const std::int32_t id : (*shared_sel)[shared_sel->size() - seg.rows + t]) {
            if (id >= 0 && static_cast<std::uint64_t>(id) < visible) {
              keep[static_cast<std::size_t>(id)] = true;
            }
          }
        }
        for (std::uint64_t c = 0; c < visible; ++c) {
          if (keep[c]) cells.emplace_back(&st.at(kCompressed), c);
        }
      }
      const auto out_row = std::span(attended).subspan(r * d.heads * d.d, d.heads * d.d);
      AttendGatheredCellsRow(std::span(q).subspan(r * d.heads * d.d, d.heads * d.d), cells, d.heads,
                             d.d, attn_scale, weight(kSinks), out_row);
      RotateHeads(out_row, d.heads, d.d, rope_inv, static_cast<std::int64_t>(pos));
    }
    if (!candidates.empty()) io.publish_candidates(source, si, candidates);
    if (owns_idx_sel && io.publish_index_ids) {
      io.publish_index_ids(static_cast<std::int32_t>(in.layer), si, seg_selected);
    }
    first += seg.rows;
  }
  // The grouped output product, then out_b.
  const std::uint64_t per = d.heads / d.groups * d.d;
  const std::span<const float> out_a = weight(kOutA);
  std::vector<double> low(rows * d.o_rank * d.groups, 0.0);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t g = 0; g < d.groups; ++g) {
      const double* x = &attended[(r * d.heads * d.d) + (g * per)];
      for (std::uint64_t j = 0; j < d.o_rank; ++j) {
        const float* m = &out_a[((g * d.o_rank) + j) * per];
        double s = 0.0;
        for (std::uint64_t k = 0; k < per; ++k) s += static_cast<double>(m[k]) * x[k];
        low[(r * d.o_rank * d.groups) + (g * d.o_rank) + j] = s;
      }
    }
  }
  std::vector<double> projected = Product(weight(kOutB), d.o_rank * d.groups, w, low);
  if (d.placement == "sandwich") {
    RmsRows(projected, w, d.eps, weight(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    for (std::size_t i = 0; i < projected.size(); ++i) {
      projected[i] += residual[i];
    }
  }
  io.stream = std::move(projected);
  return {};
}

// ShapeParameters' geometry (ComponentDef::shape_geometry): word 0 the
// compression ratio (0: none), 1 whether its blocks overlap.
ShapeGeometry ShapeGeometryOf(const Instance& in) {
  const Dims d = DimsOf(in);
  return {d.ratio, d.overlap ? 1U : 0U};
}

void ShapeParameters(const ShapeGeometry& g, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t read_align, model::ShapeParameterSink& out) {
  const auto ratio = static_cast<std::uint32_t>(g[0]);
  if (ratio == 0) return;
  out.push_back(CompressorBlockParameter(rows, past, ratio, g[1] != 0));
  const std::uint32_t cell_pad = CompressedReadCellPad(CompressedCellPad(), read_align, ratio);
  auto read = CompressedReadParameter(std::uint64_t{past} + rows, ratio, cell_pad);
  if (read.next) *read.next -= rows;  // The same end cutoff, in candidate past coordinates.
  out.push_back(read);
}

std::expected<void, std::string> AdmitOptions(const Instance& in, const StepOptions& options) {
  if (!options.rounded_indexer) return {};
  const Dims d = DimsOf(in);
  if (d.cache == Cache::kInjected) {
    return std::unexpected("rounded indexer does not admit injected attention");
  }
  if (!d.indexer) return {};
  if (d.ratio == 0 || !d.overlap || d.idim == 0 || !std::has_single_bit(d.idim) || d.ih == 0 ||
      d.top_k == 0 || d.top_k > 512) {
    return std::unexpected("rounded indexer requires the bounded ratio-four CSA geometry");
  }
  return {};
}

}  // namespace

const ComponentDef& AttentionMqa() {
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"q_a"},       std::string_view{"q_b"},     std::string_view{"kv"},
      std::string_view{"out_a"},     std::string_view{"out_b"},   std::string_view{"comp_kv"},
      std::string_view{"comp_gate"}, std::string_view{"idx_q"},   std::string_view{"idx_proj"},
      std::string_view{"idx_kv"},    std::string_view{"idx_gate"}};
  // The block32 signed-16 products' roles: the Q8_0 projections of DeepSeek
  // V4 and DSpark that D3a-h's evidence measured (idx_proj is F32 there),
  // without the compressor's comp_kv/comp_gate, which failed DSpark's
  // acceptance re-gate and keep the exact-F32 product.
  static constexpr std::array<std::string_view, 8> kI16ProductRoles{
      "q_a", "q_b", "kv", "out_a", "out_b", "idx_q", "idx_kv", "idx_gate"};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kPreparedWeightEncodings},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
  };
  static const ComponentDef def{
      .kind = "attention.mqa",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 7,

      .splits = kHeadOptions,
      .masks = Masks,
      .emit = Emit,
      .reference = Reference,
      .inject = Inject,
      .shape_parameters = ShapeParameters,
      .shape_geometry = ShapeGeometryOf,
      .shape_parameter_intervals = true,
      .admit_options = AdmitOptions,
  };
  return def;
}

}  // namespace llmp::components::defs

namespace llmp::components {

model::ShapeParameterFact CompressorBlockParameter(std::uint32_t rows, std::uint32_t /*past*/,
                                                   std::uint32_t ratio, bool /*overlap*/) {
  if (ratio == 0 || rows == 0) return {};
  // Always plan ceil(rows / ratio) blocks regardless of `past % ratio`. When
  // `rows % ratio != 0` and fewer than ceil(rows / ratio) blocks complete,
  // EmitCompressor appends one dummy block to `cache - 1` (safe because
  // `dummy_last` guarantees `end / ratio < cache` whenever a partial block
  // remains), keeping the plan key position-invariant across all `past`.
  return {.value = (std::uint64_t{rows} + ratio - 1) / ratio};
}

std::uint32_t CompressedReadCellPad(std::uint32_t cell_pad, std::uint32_t read_align,
                                    std::uint32_t ratio) {
  if (read_align == 0 || ratio == 0) return cell_pad;
  const auto align_cells =
      static_cast<std::uint32_t>((std::uint64_t{read_align} + ratio - 1) / ratio);
  return std::max(cell_pad, align_cells);
}

std::uint64_t CompressorBlocks(std::uint32_t rows, std::uint32_t past, std::uint32_t ratio,
                               bool overlap) {
  return CompressorBlockParameter(rows, past, ratio, overlap).value;
}

model::ShapeParameterFact CompressedReadParameter(std::uint64_t end, std::uint32_t ratio,
                                                  std::uint32_t cell_pad) {
  if (ratio == 0) return {};
  const auto align = std::uint64_t{std::max(cell_pad, 1U)};
  const auto blocks = end / ratio;
  // Division/remainder avoids overflow in the ceiling calculation.
  const auto groups = (blocks / align) + (blocks % align != 0 ? 1U : 0U);
  std::uint64_t rounded = 0;
  if (__builtin_mul_overflow(groups, align, &rounded))
    return {.value = UINT64_MAX};  // Outside every uint32 execution coordinate.
  model::ShapeParameterFact result{.value = std::max(align, rounded)};
  std::uint64_t next_blocks = 0;
  std::uint64_t next_end = 0;
  if (!__builtin_add_overflow(result.value, std::uint64_t{1}, &next_blocks) &&
      !__builtin_mul_overflow(next_blocks, std::uint64_t{ratio}, &next_end))
    result.next = next_end;
  return result;
}

std::uint64_t CompressedReadCells(std::uint64_t end, std::uint32_t ratio, std::uint32_t cell_pad) {
  return CompressedReadParameter(end, ratio, cell_pad).value;
}

namespace {

// llama.cpp's dsv4_build_comp_plan.
std::expected<void, std::string> EmitCompressor(std::uint32_t rows, std::uint32_t past,
                                                std::uint32_t ratio, bool overlap,
                                                std::uint64_t ring, std::uint64_t cache,
                                                InputValueSink* reads, InputValueSink* cells,
                                                InputValueSink* starts) {
  if (ratio == 0 || rows == 0 || ring < std::uint64_t{ratio} * (overlap ? 2 : 1) || cache == 0)
    return std::unexpected<std::string>("not a compressor's geometry");
  const std::uint64_t end = std::uint64_t{past} + rows;
  const auto completed = (end / ratio) - (past / ratio);
  const auto want = CompressorBlocks(rows, past, ratio, overlap);
  const bool dummy = completed + 1 == want;
  if (!dummy && completed != want)
    return std::unexpected<std::string>("a compressor's blocks are not its plan's");
  if (completed && ((end / ratio) - 1) >= cache)
    return std::unexpected<std::string>(
        std::format("block {} past a {}-cell cache", (end / ratio) - 1, cache));
  if (dummy && end / ratio >= cache)
    return std::unexpected<std::string>("the dummy block would overwrite a visible cell");
  const auto source = [&](std::int64_t pos) -> std::int64_t {
    if (pos < 0) return static_cast<std::int64_t>(ring + rows);
    const auto p = static_cast<std::uint64_t>(pos);
    if (p >= past && p < end) return static_cast<std::int64_t>(ring + (p - past));
    return static_cast<std::int64_t>(p % ring);
  };
  const auto blocks = [&](auto emit) {
    for (std::uint64_t block = past / ratio; block < end / ratio; ++block)
      emit(static_cast<std::int64_t>(block * ratio), block, false);
    if (dummy) emit(std::int64_t{0}, cache - 1, true);
  };
  blocks([&](std::int64_t start, std::uint64_t cell, bool) {
    if (cells) cells->push_back(static_cast<std::int64_t>(cell));
    if (starts) starts->push_back(start);
  });
  if (reads) {
    // Original overlapping order: all previous-block rows, then all own rows.
    if (overlap)
      blocks([&](std::int64_t start, std::uint64_t, bool is_dummy) {
        for (std::uint32_t j = 0; j < ratio; ++j)
          reads->push_back(is_dummy ? source(past) : source(start - ratio + j));
      });
    blocks([&](std::int64_t start, std::uint64_t, bool is_dummy) {
      for (std::uint32_t j = 0; j < ratio; ++j)
        reads->push_back(is_dummy ? source(past) : source(start + j));
    });
  }
  for (const auto* sink : {reads, cells, starts})
    if (sink)
      if (auto done = sink->Finish(); !done) return done;
  return {};
}

std::uint64_t CountAllRows(const HostInputSpec& /*spec*/, std::span<const SegmentRows> segments,
                           std::uint8_t /*segment*/, const CellKey& /*cells*/) {
  std::uint64_t rows = 0;
  for (const SegmentRows& s : segments) rows += s.rows;
  return rows;
}

std::expected<void, std::string> EmitPhases(const StepInput& input, const planner::StepShape& shape,
                                            InputValueSink& out) {
  if (input.ratio == 0) return std::unexpected("phases of no ratio");
  for (const planner::Segment& s : shape.segments) {
    for (std::uint32_t i = 0; i < s.rows; ++i) {
      out.push_back(static_cast<std::int64_t>((std::uint64_t{s.past} + i) % input.ratio));
    }
  }
  return out.Finish();
}

std::uint64_t CountKept(const HostInputSpec& /*spec*/, std::span<const SegmentRows> segments,
                        std::uint8_t segment, const CellKey& cells) {
  return std::min<std::uint64_t>(segments[segment].rows, cells.capacity);
}

std::expected<void, std::string> EmitKeptRows(const StepInput& input,
                                              const planner::StepShape& shape,
                                              InputValueSink& out) {
  if (input.segment >= shape.segments.size() || input.cells.capacity == 0) {
    return std::unexpected("an input of no segment of the shape");
  }
  const planner::Segment& s = shape.segments[input.segment];
  const std::uint64_t kept = std::min<std::uint64_t>(s.rows, input.cells.capacity);
  for (std::uint64_t i = s.rows - kept; i < s.rows; ++i) {
    out.push_back(static_cast<std::int64_t>(i));
  }
  return out.Finish();
}

std::expected<void, std::string> EmitKeptCells(const StepInput& input,
                                               const planner::StepShape& shape,
                                               InputValueSink& out) {
  if (input.segment >= shape.segments.size() || input.cells.capacity == 0) {
    return std::unexpected("an input of no segment of the shape");
  }
  const planner::Segment& s = shape.segments[input.segment];
  const std::uint64_t cap = input.cells.capacity;
  const std::uint64_t kept = std::min<std::uint64_t>(s.rows, cap);
  for (std::uint64_t i = s.rows - kept; i < s.rows; ++i) {
    out.push_back(static_cast<std::int64_t>((std::uint64_t{s.past} + i) % cap));
  }
  return out.Finish();
}

std::uint64_t CountPoolReads(const HostInputSpec& spec, std::span<const SegmentRows> segments,
                             std::uint8_t segment, const CellKey& /*cells*/) {
  const SegmentRows& seg = segments[segment];
  return std::uint64_t{spec.ratio} *
         CompressorBlocks(seg.rows, seg.past, spec.ratio, spec.overlap) * (spec.overlap ? 2 : 1);
}

std::expected<void, std::string> EmitPoolReads(const StepInput& input,
                                               const planner::StepShape& shape,
                                               InputValueSink& out) {
  if (input.segment >= shape.segments.size()) return std::unexpected("an input of no segment");
  const planner::Segment& s = shape.segments[input.segment];
  return EmitCompressor(s.rows, s.past, input.ratio, input.overlap, input.cells.capacity,
                        std::numeric_limits<std::uint32_t>::max(), &out, nullptr, nullptr);
}

std::uint64_t CountCompressorBlocks(const HostInputSpec& spec,
                                    std::span<const SegmentRows> segments, std::uint8_t segment,
                                    const CellKey& /*cells*/) {
  const SegmentRows& seg = segments[segment];
  return CompressorBlocks(seg.rows, seg.past, spec.ratio, spec.overlap);
}

std::expected<void, std::string> EmitBlockCells(const StepInput& input,
                                                const planner::StepShape& shape,
                                                InputValueSink& out) {
  if (input.segment >= shape.segments.size()) return std::unexpected("an input of no segment");
  const planner::Segment& s = shape.segments[input.segment];
  return EmitCompressor(s.rows, s.past, input.ratio, input.overlap,
                        std::uint64_t{input.ratio} * (input.overlap ? 2 : 1), input.cells.capacity,
                        nullptr, &out, nullptr);
}

std::expected<void, std::string> EmitBlockStarts(const StepInput& input,
                                                 const planner::StepShape& shape,
                                                 InputValueSink& out) {
  if (input.segment >= shape.segments.size()) return std::unexpected("an input of no segment");
  const planner::Segment& s = shape.segments[input.segment];
  return EmitCompressor(s.rows, s.past, input.ratio, input.overlap,
                        std::uint64_t{input.ratio} * (input.overlap ? 2 : 1),
                        std::numeric_limits<std::uint32_t>::max(), nullptr, nullptr, &out);
}

std::uint64_t CountTailCells(const HostInputSpec& spec, std::span<const SegmentRows> segments,
                             std::uint8_t segment, const CellKey& /*cells*/) {
  return std::uint64_t{segments[segment].rows} * (spec.ratio > 1 ? spec.ratio - 1 : 0);
}

std::expected<void, std::string> EmitTailCells(const StepInput& input,
                                               const planner::StepShape& shape,
                                               InputValueSink& out) {
  if (input.segment >= shape.segments.size() || input.ratio < 2) {
    return std::unexpected("tail cells of an invalid segment or ratio");
  }
  const planner::Segment& s = shape.segments[input.segment];
  const std::uint64_t ratio = input.ratio;
  for (std::uint32_t r = 0; r < s.rows; ++r) {
    const std::uint64_t pos = std::uint64_t{s.past} + r;
    const std::uint64_t base = ((pos + 1) / ratio) * ratio;
    for (std::uint64_t j = 0; j + 1 < ratio; ++j) {
      const std::uint64_t t = base + j;
      out.push_back(t <= pos ? static_cast<std::int64_t>(t + 1) : std::int64_t{0});
    }
  }
  return out.Finish();
}

std::expected<void, std::string> ValidateCompressorInput(const StepInput& input,
                                                         const planner::StepShape& shape) {
  const HostInputDef* def = input.host.def;
  const bool phases = def == &CompressorPhasesInput();
  const bool kept = def == &CompressorKeptRowsInput() || def == &CompressorKeptCellsInput();
  const bool pool = def == &CompressorPoolReadsInput();
  const bool block_cells = def == &CompressorBlockCellsInput();
  const bool tail = def == &CompressorTailCellsInput();
  const auto& cells = input.cells;
  constexpr auto max = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
  if (input.read != 0 || input.sections != 1 ||
      (phases ? input.segment != ir::kJoinedSegment : input.segment >= shape.segments.size()) ||
      cells.capacity > max || input.ring != cells.capacity || cells.frozen || cells.fixed ||
      cells.per_row || cells.first_row != 0 ||
      (kept ? input.ratio != 0 || input.overlap
            : (tail ? input.ratio < 2 || input.ratio > max || input.overlap
                    : input.ratio == 0 || input.ratio > max)) ||
      (kept || pool
           ? !cells.ring || !cells.recent || cells.positions || cells.block != 0 ||
                 cells.capacity == 0
           : cells.ring || cells.recent ||
                 (block_cells
                      ? !cells.positions || cells.block != input.ratio || cells.capacity == 0
                      : cells.positions || cells.block != 0 || cells.capacity != 0)) ||
      (phases && input.overlap)) {
    return std::unexpected<std::string>("a compressor input has invalid typed metadata");
  }
  if (!phases) {
    const auto& segment = shape.segments[input.segment];
    if (std::uint64_t{segment.past} + segment.rows > max ||
        (pool && cells.capacity + segment.rows > max)) {
      return std::unexpected<std::string>("a compressor input exceeds I32 positions or rows");
    }
  }
  return {};
}

}  // namespace

const HostInputDef& CompressorPhasesInput() {
  static constexpr HostInputDef kDef{
      .name = "phases",
      .encoding = format::Encoding::kI32,
      .joined = true,
      .count = CountAllRows,
      .validate = ValidateCompressorInput,
      .emit = EmitPhases,
  };
  return kDef;
}

const HostInputDef& CompressorKeptRowsInput() {
  static constexpr HostInputDef kDef{
      .name = "kept_rows",
      .encoding = format::Encoding::kI32,
      .count = CountKept,
      .validate = ValidateCompressorInput,
      .emit = EmitKeptRows,
  };
  return kDef;
}

const HostInputDef& CompressorKeptCellsInput() {
  static constexpr HostInputDef kDef{
      .name = "kept_cells",
      .encoding = format::Encoding::kI64,
      .count = CountKept,
      .validate = ValidateCompressorInput,
      .emit = EmitKeptCells,
  };
  return kDef;
}

const HostInputDef& CompressorPoolReadsInput() {
  static constexpr HostInputDef kDef{
      .name = "pool_reads",
      .encoding = format::Encoding::kI32,
      .count = CountPoolReads,
      .validate = ValidateCompressorInput,
      .emit = EmitPoolReads,
  };
  return kDef;
}

const HostInputDef& CompressorBlockCellsInput() {
  static constexpr HostInputDef kDef{
      .name = "block_cells",
      .encoding = format::Encoding::kI64,
      .count = CountCompressorBlocks,
      .validate = ValidateCompressorInput,
      .emit = EmitBlockCells,
  };
  return kDef;
}

const HostInputDef& CompressorBlockStartsInput() {
  static constexpr HostInputDef kDef{
      .name = "block_starts",
      .encoding = format::Encoding::kI32,
      .count = CountCompressorBlocks,
      .validate = ValidateCompressorInput,
      .emit = EmitBlockStarts,
  };
  return kDef;
}

const HostInputDef& CompressorTailCellsInput() {
  static constexpr HostInputDef kDef{
      .name = "tail_cells",
      .encoding = format::Encoding::kI32,
      .count = CountTailCells,
      .validate = ValidateCompressorInput,
      .emit = EmitTailCells,
  };
  return kDef;
}

}  // namespace llmp::components
