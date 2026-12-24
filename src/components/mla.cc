// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// attention.mla, version 1: Multi-Latent Attention (DeepSeek-V2/V3,
// Mistral Small 4, GLM-4.7-Flash, GLM-5.3-Flash, Kimi Linear). Supports
// both low-rank query projection (q_lora_rank > 0: q_a -> q_a_norm -> q_b)
// and direct query projection (q_lora_rank == 0: q), joint latent KV and
// decoupled RoPE key projection (kv_a -> kv_a_norm -> kv_b), optional
// NoPE MLA (qk_rope_dim == 0), and standard k/v KV cache storage.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/check.h"
#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/numerics.h"
#include "components/rotation_reference.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};
constexpr std::array<std::string_view, 2> kRopeStyles{"norm", "neox"};
constexpr std::array<std::string_view, 3> kKvEncodings{"f16", "q8_0", "fp8"};
constexpr std::array<std::string_view, 2> kRollbacks{"truncate", "snapshot"};
constexpr std::array<std::string_view, 3> kCacheStrategies{"auto", "latent", "expanded"};
constexpr std::uint64_t kMinDensePrefixRows = 64;

constexpr ParamSpec Flag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0.0};
}

constexpr std::array kParams{
    kNormZeroCentered,
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "q_lora_rank",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0.0},
    ParamSpec{.name = "kv_lora_rank", .type = ParamType::kInt, .least = 1, .most = 65536},
    ParamSpec{.name = "qk_nope_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "qk_rope_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0.0},
    ParamSpec{.name = "v_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "rope_base",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e12,
              .fallback = 10000.0},
    ParamSpec{
        .name = "rope_style", .type = ParamType::kName, .required = false, .choices = kRopeStyles},
    ParamSpec{.name = "kv_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kKvEncodings},
    ParamSpec{
        .name = "rollback", .type = ParamType::kName, .required = false, .choices = kRollbacks},
    ParamSpec{
        .name = "cache", .type = ParamType::kName, .required = false, .choices = kCacheStrategies},
    Flag("replayable"),
    Flag("split_kv_b"),
    Flag("nope"),
    // The YaRN mscale^2 (yarn_log_multiplier) stays out of the softmax scale,
    // which is plain 1/sqrt(qk_dim); YaRN's internal RoPE magnitude scaling is
    // cancelled to 1.0 even when yarn_log_multiplier is omitted (Mistral 4's
    // params.json sets yarn.apply_scale false without mscale/mscale_all_dim).
    // DeepSeek's folds mscale^2 into the softmax scale instead.
    Flag("plain_softmax"),
    ParamSpec{.name = "rope_factor",
              .type = ParamType::kReal,
              .required = false,
              .least = 1.0,
              .most = 1e6,
              .fallback = 1.0},
    ParamSpec{.name = "yarn_context",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1048576,
              .fallback = 0.0},
    ParamSpec{.name = "beta_fast",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 32.0},
    ParamSpec{.name = "beta_slow",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 1.0},
    ParamSpec{.name = "yarn_log_multiplier",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 10.0,
              .fallback = 0.0},
    // Position-dependent query scaling (Mistral Small 4's `llama_4_scaling`,
    // transformers' get_llama_4_attn_scale): the whole query, after RoPE, is
    // multiplied by 1 + attn_temp_scale * log(1 + floor(pos / attn_temp_length)).
    // Off unless both are positive.
    ParamSpec{.name = "attn_temp_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 10.0,
              .fallback = 0.0},
    // kv_a's output width when it carries trailing padded outputs (an EXL3
    // export pads a matrix's outputs to a multiple of 128; ExLlamaV3 trims
    // them, trim_padded_out): the latent and rotary key are its first
    // kv_lora_rank + qk_rope_dim outputs. Absent: exactly that width.
    ParamSpec{.name = "kv_a_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 1LL << 20,
              .fallback = 0.0},
    ParamSpec{.name = "attn_temp_length",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 30,
              .fallback = 0.0},
    // DeepSeek Sparse Attention (DSA) learned kpool indexer (GLM-5.3-Flash):
    // compresses non-overlapping groups of `index_kpool` tokens into one key,
    // scores complete causal groups with `index_heads` queries of width
    // `index_dim`, selects top `index_topk / index_kpool` groups expanded to
    // token positions, and optionally always selects the incomplete tail.
    Flag("indexer"),
    ParamSpec{.name = "index_heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0.0},
    ParamSpec{.name = "index_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0.0},
    ParamSpec{.name = "index_topk",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1LL << 20,
              .fallback = 0.0},
    ParamSpec{.name = "index_kpool",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0.0},
    Flag("index_select_tail"),
};

enum : std::uint16_t {
  kQ,
  kQa,
  kQaNorm,
  kQb,
  kKvA,
  kKvANorm,
  kKvB,
  kOutput,
  kNorm,
  kPostNorm,
  kKB,
  kVB,
  kIdxQ,
  kIdxK,
  kIdxKNorm,
  kIdxKNormBias,
  kIdxWeights,
  kIdxGate,
  kIdxApe,
};

constexpr std::array kRoles{
    WeightRole{.name = "q"},
    WeightRole{.name = "q_a"},
    WeightRole{.name = "q_a_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "q_b"},
    WeightRole{.name = "kv_a"},
    WeightRole{.name = "kv_a_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "kv_b", .import_transform = {.split_k = "k_b", .split_v = "v_b"}},
    WeightRole{.name = "output"},
    WeightRole{.name = "norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "k_b", .ordering_fold = "mla.kv_b_split"},
    WeightRole{.name = "v_b", .ordering_fold = "mla.kv_b_split"},
    WeightRole{.name = "idx_q"},
    WeightRole{.name = "idx_k"},
    WeightRole{.name = "idx_k_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_k_norm_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "idx_weights"},
    WeightRole{.name = "idx_gate"},
    WeightRole{.name = "idx_ape", .encodings = kNormEncodings, .f32_read = true},
};

struct Dims {
  std::uint64_t width = 0;
  std::uint64_t heads = 0;
  std::uint64_t q_lora_rank = 0;
  std::uint64_t kv_lora_rank = 0;
  std::uint64_t qk_nope_dim = 0;
  std::uint64_t qk_rope_dim = 0;
  std::uint64_t v_dim = 0;
  float eps = 1e-6F;
  float rope_base = 10000.0F;
  float rope_factor = 1.0F;
  std::uint32_t yarn_context = 0;
  float beta_fast = 32.0F;
  float beta_slow = 1.0F;
  float yarn_log_multiplier = 0.0F;
  float attn_temp_scale = 0.0F;
  std::uint64_t attn_temp_length = 0;
  std::uint64_t kv_a_width = 0;
  std::string_view placement;
  std::string_view rope_style;
  std::string_view kv_encoding;
  std::string_view rollback;
  std::string_view cache;
  bool replayable = false;
  bool split_kv_b = false;
  bool nope = false;
  bool plain_softmax = false;
  bool indexer = false;
  std::uint64_t index_heads = 0;
  std::uint64_t index_dim = 0;
  std::uint64_t index_topk = 0;
  std::uint32_t index_kpool = 0;
  bool index_select_tail = false;
  std::uint64_t qk_dim() const { return qk_nope_dim + qk_rope_dim; }
};

Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  return {
      .width = in.stage.width,
      .heads = static_cast<std::uint64_t>(p.Int("heads")),
      .q_lora_rank = static_cast<std::uint64_t>(p.Int("q_lora_rank")),
      .kv_lora_rank = static_cast<std::uint64_t>(p.Int("kv_lora_rank")),
      .qk_nope_dim = static_cast<std::uint64_t>(p.Int("qk_nope_dim")),
      .qk_rope_dim = static_cast<std::uint64_t>(p.Int("qk_rope_dim")),
      .v_dim = static_cast<std::uint64_t>(p.Int("v_dim")),
      .eps = F32(p.Real("eps")),
      .rope_base = F32(p.Real("rope_base")),
      .rope_factor = p.Given("rope_factor") ? F32(p.Real("rope_factor")) : 1.0F,
      .yarn_context =
          p.Given("yarn_context") ? static_cast<std::uint32_t>(p.Int("yarn_context")) : 0,
      .beta_fast = p.Given("beta_fast") ? F32(p.Real("beta_fast")) : 32.0F,
      .beta_slow = p.Given("beta_slow") ? F32(p.Real("beta_slow")) : 1.0F,
      .yarn_log_multiplier =
          p.Given("yarn_log_multiplier") ? F32(p.Real("yarn_log_multiplier")) : 0.0F,
      .attn_temp_scale = p.Given("attn_temp_scale") ? F32(p.Real("attn_temp_scale")) : 0.0F,
      .attn_temp_length =
          p.Given("attn_temp_length") ? static_cast<std::uint64_t>(p.Int("attn_temp_length")) : 0,
      .kv_a_width = p.Given("kv_a_width")
                        ? static_cast<std::uint64_t>(p.Int("kv_a_width"))
                        : static_cast<std::uint64_t>(p.Int("kv_lora_rank") + p.Int("qk_rope_dim")),
      .placement = p.Name("placement"),
      .rope_style = p.Name("rope_style"),
      .kv_encoding = p.Name("kv_encoding"),
      .rollback = p.Name("rollback"),
      .cache = p.Name("cache"),
      .replayable = p.Flag("replayable"),
      .split_kv_b = p.Flag("split_kv_b"),
      .nope = p.Flag("nope"),
      .plain_softmax = p.Flag("plain_softmax"),
      .indexer = p.Flag("indexer"),
      .index_heads = static_cast<std::uint64_t>(p.Int("index_heads")),
      .index_dim = static_cast<std::uint64_t>(p.Int("index_dim")),
      .index_topk = static_cast<std::uint64_t>(p.Int("index_topk")),
      .index_kpool = static_cast<std::uint32_t>(p.Int("index_kpool")),
      .index_select_tail = p.Flag("index_select_tail"),
  };
}

bool IsLatentCache(const Dims& d) {
  if (d.cache == "latent") return true;
  if (d.cache == "expanded") return false;
  return d.split_kv_b;
}

format::Encoding KvEncodingOf(std::string_view name) {
  if (name == "q8_0") return format::Encoding::kQ8_0;
  if (name == "fp8") return format::Encoding::kF8E4M3;
  return format::Encoding::kF16;
}

// 16B-aligned split-precision FP8 latent MLA cell:
//   [0, kv_lora_rank):                 c_kv as OCP E4M3 (per-128-ch F32 scale)
//   [kv_lora_rank, +2*qk_rope_dim):    k_rope as exact IEEE F16
//   [+2*qk_rope_dim, +4*(kv_lora/128)): per-128-ch F32 scales for c_kv
// Padded up to a multiple of 16 bytes for cp.async.cg alignment
// (656 B for D=576/512 vs 1,152 B = -43.1%; 400 B for D=320/256 vs 640 B = -37.5%).
constexpr std::uint64_t MlaFp8CellBytes(std::uint64_t kv_lora_rank, std::uint64_t qk_rope_dim) {
  const std::uint64_t blocks = kv_lora_rank / 128;
  const std::uint64_t raw = kv_lora_rank + (2 * qk_rope_dim) + (4 * blocks);
  return (raw + 15) / 16 * 16;
}

float AttentionScale(const Dims& d) {
  float scale = 1.0F / std::sqrt(static_cast<float>(d.qk_dim()));
  if (!d.plain_softmax && d.yarn_log_multiplier > 0.0F && d.rope_factor > 1.0F) {
    const float mscale = (0.1F * d.yarn_log_multiplier * std::log(d.rope_factor)) + 1.0F;
    scale *= (mscale * mscale);
  }
  return scale;
}

double AttentionScoreScale(const Dims& d) {
  double scale = 1.0 / std::sqrt(static_cast<double>(d.qk_dim()));
  if (!d.plain_softmax && d.yarn_log_multiplier > 0.0F && d.rope_factor > 1.0F) {
    const double mscale = (0.1 * static_cast<double>(d.yarn_log_multiplier) *
                           std::log(static_cast<double>(d.rope_factor))) +
                          1.0;
    scale *= (mscale * mscale);
  }
  return scale;
}

bool TemperatureScaled(const Dims& d) { return d.attn_temp_scale > 0.0F && d.attn_temp_length > 0; }

// The query scale at a position (1 when the scaling is off): HF's
// get_llama_4_attn_scale, computed in double and rounded once to F32.
float QueryTemperature(const Dims& d, std::uint64_t pos) {
  if (!TemperatureScaled(d)) return 1.0F;
  const std::uint64_t bucket = pos / d.attn_temp_length;
  return static_cast<float>(
      1.0 + (static_cast<double>(d.attn_temp_scale) * std::log1p(static_cast<double>(bucket))));
}

// A segment's query temperature when all its rows share one (a decode row, or
// a prefill chunk inside one bucket), else 1: the segment's attention takes it
// in its softmax scale ((t q) . k = t (q . k)), so the query needs no Scale.
float SegmentTemperature(const Dims& d, const SegmentRows& seg) {
  if (!TemperatureScaled(d) || seg.rows == 0) return 1.0F;
  const float first = QueryTemperature(d, seg.past);
  return QueryTemperature(d, std::uint64_t{seg.past} + seg.rows - 1) == first ? first : 1.0F;
}

// Scales the rows (dimension 2) of a contiguous [width, heads, rows, 1]
// query by their positions' temperatures where a segment's rows cross a
// bucket (SegmentTemperature folds the others into the attention), one Scale
// per run of equal scale; unchanged when every row's scale is 1.
ir::TensorId ScaleQueryRows(ir::Builder& b, const Dims& d, const StepContext& step,
                            ir::TensorId q) {
  if (!TemperatureScaled(d)) return q;
  const std::uint64_t rows = step.rows();
  std::vector<float> scales(rows, 1.0F);
  for (const SegmentRows& seg : step.segments()) {
    const float folded = SegmentTemperature(d, seg);
    for (std::uint32_t i = 0; i < seg.rows; ++i) {
      scales[seg.first_row + i] =
          folded != 1.0F ? 1.0F : QueryTemperature(d, std::uint64_t{seg.past} + i);
    }
  }
  if (std::ranges::all_of(scales, [&](float s) { return s == scales[0]; })) {
    return scales[0] == 1.0F ? q : b.Scale(q, scales[0]);
  }
  const auto desc = b.tensor(q);
  ir::TensorId acc{};
  std::uint64_t start = 0;
  while (start < rows) {
    std::uint64_t end = start + 1;
    while (end < rows && scales[end] == scales[start]) ++end;
    const format::Shape shape =
        Shape({desc.format.shape.ne[0], desc.format.shape.ne[1], end - start, 1});
    ir::TensorId piece = b.View(q, shape, ViewStrides(desc.nb[0], desc.nb[1], desc.nb[2], shape),
                                start * desc.nb[2]);
    if (scales[start] != 1.0F) piece = b.Scale(piece, scales[start]);
    acc = acc.valid() ? b.Concat(acc, piece, 2) : piece;
    start = end;
  }
  return b.Cont(acc);
}

ir::RopeParams MakeRopeParams(const Dims& d) {
  const YarnParams yarn{
      .factor = d.rope_factor,
      .context = d.yarn_context,
      .beta_fast = d.beta_fast,
      .beta_slow = d.beta_slow,
      .inverse_attn_scale = d.yarn_log_multiplier > 0.0F || d.plain_softmax,
  };
  const auto mode = d.rope_style == "neox" ? ir::RopeMode::kNeox : ir::RopeMode::kNormal;
  return MakeRopeParams(mode, static_cast<std::uint32_t>(d.qk_rope_dim), 0, d.yarn_context,
                        d.rope_base, 1.0F, yarn);
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.qk_rope_dim % 2 != 0) return std::unexpected("qk_rope_dim must be even");
  if (NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  if (d.eps <= 0.0F) {
    return std::unexpected("attention.mla requires eps > 0");
  }
  if (d.attn_temp_scale > 0.0F && d.attn_temp_length == 0) {
    return std::unexpected("attention.mla attn_temp_scale needs a positive attn_temp_length");
  }
  if (d.indexer) {
    if (d.q_lora_rank == 0 || d.index_heads == 0 || d.index_dim == 0 || d.index_topk == 0 ||
        d.index_kpool < 2 || d.index_topk % d.index_kpool != 0) {
      return std::unexpected(
          "attention.mla indexer requires q_lora_rank > 0, index_heads > 0, index_dim > 0, "
          "index_kpool >= 2, and index_topk a positive multiple of index_kpool");
    }
  } else if (in.params.Given("index_heads") || in.params.Given("index_dim") ||
             in.params.Given("index_topk") || in.params.Given("index_kpool") ||
             in.params.Given("index_select_tail")) {
    return std::unexpected("attention.mla indexer parameters require indexer=true");
  }
  if (const std::uint64_t used = d.kv_lora_rank + d.qk_rope_dim;
      d.kv_a_width != used && d.kv_a_width != (used + 127) / 128 * 128) {
    return std::unexpected(
        "attention.mla kv_a_width is neither kv_lora_rank + qk_rope_dim nor that padded to 128");
  }
  const auto enc = KvEncodingOf(d.kv_encoding);
  if (IsLatentCache(d)) {
    if (enc == format::Encoding::kF8E4M3) {
      const bool supported_fp8_geom = (d.kv_lora_rank == 512 || d.kv_lora_rank == 256) &&
                                      (d.qk_rope_dim == 64 || d.qk_rope_dim == 0);
      if (!supported_fp8_geom) {
        return std::unexpected(
            "attention.mla: FP8 latent KV cache requires kv_lora_rank in {256, 512} and "
            "qk_rope_dim in {0, 64}");
      }
      const auto k_cells = model::CellBytes(enc, MlaFp8CellBytes(d.kv_lora_rank, d.qk_rope_dim));
      if (!k_cells) {
        return std::unexpected("attention.mla: invalid FP8 KV cache geometry for latent cache");
      }
    } else {
      const auto k_cells = model::CellBytes(enc, d.kv_lora_rank + d.qk_rope_dim);
      const auto v_cells = model::CellBytes(enc, d.kv_lora_rank);
      if (!k_cells || !v_cells) {
        return std::unexpected("attention.mla: invalid KV cache geometry for latent cache");
      }
    }
  } else {
    if (enc == format::Encoding::kF8E4M3 && (d.qk_dim() % 2 != 0 || d.v_dim % 2 != 0)) {
      return std::unexpected("attention.mla: FP8 expanded KV cache requires even head dimensions");
    }
    const auto k_head_cells = model::CellBytes(enc, d.qk_dim());
    const auto v_head_cells = model::CellBytes(enc, d.v_dim);
    const auto k_cells = model::CellBytes(enc, d.heads * d.qk_dim());
    const auto v_cells = model::CellBytes(enc, d.heads * d.v_dim);
    if (!k_head_cells || !v_head_cells || !k_cells || !v_cells) {
      return std::unexpected("attention.mla: invalid KV cache geometry for expanded cache");
    }
  }
  const std::uint64_t w = d.width;
  const std::uint64_t qk_dim = d.qk_dim();
  std::vector<RoleShape> out;
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kNorm, {w}));
  }
  if (d.q_lora_rank == 0) {
    out.push_back(Role(kQ, {w, d.heads * qk_dim}));
  } else {
    out.push_back(Role(kQa, {w, d.q_lora_rank}));
    out.push_back(Role(kQaNorm, {d.q_lora_rank}));
    out.push_back(Role(kQb, {d.q_lora_rank, d.heads * qk_dim}));
  }
  out.push_back(Role(kKvA, {w, d.kv_a_width}));
  out.push_back(Role(kKvANorm, {d.kv_lora_rank}));
  if (d.split_kv_b) {
    out.push_back(Role(kKB, {d.qk_nope_dim, d.kv_lora_rank, d.heads}));
    out.push_back(Role(kVB, {d.kv_lora_rank, d.v_dim, d.heads}));
  } else {
    out.push_back(Role(kKvB, {d.kv_lora_rank, d.heads * (d.qk_nope_dim + d.v_dim)}));
  }
  out.push_back(Role(kOutput, {d.heads * d.v_dim, w}));
  if (d.indexer) {
    out.push_back(Role(kIdxQ, {d.q_lora_rank, d.index_heads * d.index_dim}));
    out.push_back(Role(kIdxK, {w, d.index_dim}));
    out.push_back(Role(kIdxKNorm, {d.index_dim}));
    out.push_back(Role(kIdxKNormBias, {d.index_dim}));
    out.push_back(Role(kIdxWeights, {w, d.index_heads}));
    out.push_back(Role(kIdxGate, {w, d.index_dim}));
    out.push_back(Role(kIdxApe, {d.index_dim, d.index_kpool}));
  }
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

std::uint32_t IndexStateBase(const Dims& d) { return IsLatentCache(d) ? 1U : 2U; }

std::uint32_t IndexCellPad() { return model::StateTensorContract{}.cell_pad; }

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  const auto enc = KvEncodingOf(d.kv_encoding);
  const auto rollback =
      d.rollback == "snapshot" ? model::Rollback::kSnapshot : model::Rollback::kTruncate;
  model::StateContract c;
  if (IsLatentCache(d)) {
    const std::uint64_t row_elems = enc == format::Encoding::kF8E4M3
                                        ? MlaFp8CellBytes(d.kv_lora_rank, d.qk_rope_dim)
                                        : (d.kv_lora_rank + d.qk_rope_dim);
    const auto k_cells = model::CellBytes(enc, row_elems);
    base::Check(k_cells.has_value(), "validated mla latent cell geometry");
    c.tensors.push_back(model::StateTensorContract{
        .name = "k",
        .kind = model::StateKind::kKv,
        .encoding = enc,
        .cell_bytes = *k_cells,
        .cells = model::CellRule::kPerPosition,
        .rollback = rollback,
        .replayable = d.replayable,
        .mla_fp8_split = (enc == format::Encoding::kF8E4M3),
    });
  } else {
    const auto k_cells = model::CellBytes(enc, d.heads * d.qk_dim());
    const auto v_cells = model::CellBytes(enc, d.heads * d.v_dim);
    base::Check(k_cells.has_value() && v_cells.has_value(), "validated mla expanded cell geometry");
    c.tensors.push_back(model::StateTensorContract{
        .name = "k",
        .kind = model::StateKind::kKv,
        .encoding = enc,
        .cell_bytes = *k_cells,
        .cells = model::CellRule::kPerPosition,
        .rollback = rollback,
        .replayable = d.replayable,
    });
    c.tensors.push_back(model::StateTensorContract{
        .name = "v",
        .kind = model::StateKind::kKv,
        .encoding = enc,
        .cell_bytes = *v_cells,
        .cells = model::CellRule::kPerPosition,
        .rollback = rollback,
        .replayable = d.replayable,
    });
  }
  if (d.indexer) {
    const auto idx_bytes = model::CellBytes(format::Encoding::kF16, d.index_dim);
    base::Check(idx_bytes.has_value(), "validated mla indexer cell geometry");
    c.tensors.push_back(model::StateTensorContract{
        .name = "index",
        .kind = model::StateKind::kIndex,
        .encoding = format::Encoding::kF16,
        .cell_bytes = *idx_bytes,
        .cells = model::CellRule::kPerBlock,
        .block_ratio = d.index_kpool,
        .cell_pad = IndexCellPad(),
        .basis = model::BlockBasis::kPositions,
        .dummy_last = true,
        .rollback = model::Rollback::kSnapshot,
    });
    // Size the position ring to at least 32 cells (rounded up to a multiple of
    // index_kpool) so speculative verify steps up to 32 rows (e.g. DFlash2's
    // 16-row verify) never overwrite a ring cell twice before rollback.
    const std::uint32_t ring_cells =
        ((std::max<std::uint32_t>(d.index_kpool, 32U) + d.index_kpool - 1U) / d.index_kpool) *
        d.index_kpool;
    for (const char* part : {"index_kv", "index_score"}) {
      c.tensors.push_back(model::StateTensorContract{
          .name = part,
          .kind = model::StateKind::kCompressor,
          .encoding = format::Encoding::kF32,
          .cell_bytes = d.index_dim * 4,
          .cells = model::CellRule::kPositionRing,
          .fixed_cells = ring_cells,
          .rollback = model::Rollback::kSnapshot,
      });
    }
  }
  return c;
}

std::vector<MaskUse> Masks(const Instance& in) {
  const Dims d = DimsOf(in);
  std::vector<MaskUse> out{{.tensor = 0, .window = 0}};
  if (d.indexer) {
    out.push_back({.tensor = static_cast<std::uint16_t>(IndexStateBase(d)), .window = 0});
  }
  return out;
}

CellKey CellsOf(const Fragment& f, std::size_t tensor) {
  return {.capacity = f.b.tensor(f.State(0, tensor)).ne(1), .ring = false, .frozen = false};
}

constexpr std::array kHeadRoles{
    RoleSplit{.role = kQ, .dim = 1},
    RoleSplit{.role = kQa, .dim = 0xFF},
    RoleSplit{.role = kQaNorm, .dim = 0xFF},
    RoleSplit{.role = kQb, .dim = 1},
    RoleSplit{.role = kKvA, .dim = 0xFF},
    RoleSplit{.role = kKvANorm, .dim = 0xFF},
    RoleSplit{.role = kKvB, .dim = 1},
    RoleSplit{.role = kOutput, .dim = 0},
    RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF},
    RoleSplit{.role = kKB, .dim = 2},
    RoleSplit{.role = kVB, .dim = 2},
    RoleSplit{.role = kIdxQ, .dim = 0xFF},
    RoleSplit{.role = kIdxK, .dim = 0xFF},
    RoleSplit{.role = kIdxKNorm, .dim = 0xFF},
    RoleSplit{.role = kIdxKNormBias, .dim = 0xFF},
    RoleSplit{.role = kIdxWeights, .dim = 0xFF},
    RoleSplit{.role = kIdxGate, .dim = 0xFF},
    RoleSplit{.role = kIdxApe, .dim = 0xFF},
};
// Expanded prompt groups can read arbitrary head ranges of a merged KV-B.
// Keep the complete matrix on each latent-cache rank across prompt and decode.
constexpr auto kLatentHeadRoles = [] {
  auto roles = kHeadRoles;
  for (auto& role : roles) {
    if (role.role == kKvB) role = {.role = kKvB, .dim = 0xFF, .view_dim = 1};
  }
  return roles;
}();
constexpr std::array kExpandedHeadState{StateSplit{.tensor = 0, .dim = 0},
                                        StateSplit{.tensor = 1, .dim = 0}};
std::uint32_t ExpandedHeadUnits(const Instance& in) {
  const Dims d = DimsOf(in);
  return IsLatentCache(d) ? 0U : static_cast<std::uint32_t>(d.heads);
}
std::uint32_t LatentHeadUnits(const Instance& in) {
  const Dims d = DimsOf(in);
  return IsLatentCache(d) ? static_cast<std::uint32_t>(d.heads) : 0U;
}
std::uint64_t StreamBytes(const SplitStep& s) { return s.instance->stage.width * s.rows * 4; }
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         .units = ExpandedHeadUnits,
                                         .bytes_per_step = StreamBytes,
                                         .weights = kHeadRoles,
                                         .state = kExpandedHeadState},
                             SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         .units = LatentHeadUnits,
                                         .bytes_per_step = StreamBytes,
                                         .weights = kLatentHeadRoles,
                                         .state = {}}};

// attention.mla's expanded prompt form (StepContext::mla_prefill; slice
// MLA-MHA, docs/experiments/m35-mla-mha/README.md). The absorbed form
// projects each query into the latent (W_kb) and attends the latent cells
// (K kv_lora + rope, V kv_lora, one KV head); the expanded form multiplies
// the read cells' latents by kv_b into per-head K_nope and V, appends the
// cells' shared rotary key to every head's K_nope, and runs plain
// multi-head attention at K qk_nope + rope, V v_dim (vLLM's, SGLang's and
// ExLlamaV3's prefill). Both are the same product (scores q_nope · W_kb^T c
// = (W_kb q_nope) · c; outputs W_vb (p · c) = p · (W_vb c)), rounded
// differently. The expansion costs the read cells times the heads' kv_b
// columns per chunk, so it wins only from enough rows a chunk; the crossover
// below gates it by device capability, head geometry, chunk size, and FLOP/memory
// budget (a shape outside the crossover keeps the absorbed form).
// General architectural and compute crossover for expanded MHA prefill:
// - Device must support FP16 Tensor-Core MMA (kF16Mma) for expanded flash attention.
// - Expanded per-head K/V dimensions must stay within flash-attention head
//   bounds (<= 256) and be strictly narrower than the absorbed latent width
//   (qk_nope_dim + v_dim < 2 * kv_lora_rank) so attention work actually drops.
// - Prompt chunk must be large enough (>= 512 rows) to amortize kv_b expansion
//   and fill MMA tiles, with read-to-rows ratio <= 8 so expansion bandwidth
//   stays bounded, and extra kv_b FLOPs over cached (read - rows) cells must
//   be strictly smaller than attention FLOPs saved.
enum class ExpandedKvbKind : std::uint8_t { kF32, kZeroCopyF16 };

bool ExpandedStrideFits(const Dims& d, std::uint64_t read, std::uint64_t group_heads,
                        ExpandedKvbKind kvb_kind) {
  const std::uint64_t elem_bytes = kvb_kind == ExpandedKvbKind::kZeroCopyF16 ? 2U : 4U;
  const std::uint64_t stride_width = std::max(d.qk_nope_dim + d.v_dim, d.qk_dim());
  return static_cast<unsigned __int128>(stride_width) * group_heads * read * elem_bytes <=
         static_cast<unsigned __int128>(std::numeric_limits<std::int32_t>::max());
}

bool ExpandedPrefillEligible(const Dims& d, const StepContext& step, const SegmentRows& seg,
                             std::uint64_t read, ExpandedKvbKind kvb_kind = ExpandedKvbKind::kF32) {
  constexpr std::uint64_t kMaxExpandedHeadDim = 256;
  constexpr std::uint64_t kMinExpandedRows = 512;
  constexpr std::uint64_t kMaxReadToRows = 8;
  if ((step.device_features() & execution::kF16Mma) == 0U) return false;
  if (d.qk_dim() > kMaxExpandedHeadDim || d.v_dim > kMaxExpandedHeadDim) return false;
  const std::uint64_t expanded_width = d.qk_nope_dim + d.v_dim;
  const std::uint64_t absorbed_width = 2 * d.kv_lora_rank;
  if (expanded_width >= absorbed_width) return false;
  if (seg.rows < kMinExpandedRows || read > seg.rows * kMaxReadToRows) return false;
  // Expanded K/V intermediate and per-head views carry a 4th-dim byte stride
  // `width * heads * read * elem_bytes` that must fit CheckIrIndexBounds (INT32_MAX).
  if (!ExpandedStrideFits(d, read, d.heads, kvb_kind)) return false;
  // Sparse DSA prefill with index_kpool > 1 (e.g. kpool=4) distributes selected
  // blocks across query rows so expanded FA2 still computes over almost every
  // non-hidden tile up to avg_dense_keys, whereas absorbed sparse attention
  // (via llmp.flash_attn_ext.mla_fp8 for rows <= 64, or decode-to-F16 +
  // ggml.flash_attn_ext.mma_mla for rows > 64) evaluates only the
  // causal-clamped average active top-k keys (<= min(avg_dense_keys, index_topk))
  // per row and avoids materializing expanded per-head KV. Switch back to
  // absorbed whenever sparse absorbed FLOPs do not exceed expanded FLOPs.
  const format::Encoding kv_enc = KvEncodingOf(d.kv_encoding);
  const bool sparse_absorbed_supported =
      d.kv_lora_rank == 512 &&
      (d.qk_rope_dim == 0 || (d.qk_rope_dim == 64 && (d.heads % 32U) == 0U));
  if (d.indexer && read > d.index_topk && sparse_absorbed_supported &&
      (kv_enc == format::Encoding::kF8E4M3 || kv_enc == format::Encoding::kF16) &&
      seg.rows <= 65535) {
    const std::uint64_t sparse_absorbed_width = (2 * d.kv_lora_rank) + d.qk_rope_dim;
    const std::uint64_t past = read > seg.rows ? (read - seg.rows) : 0;
    const std::uint64_t avg_dense_keys = (past + 1 + read) / 2;
    std::uint64_t avg_effective_topk = d.index_topk;
    if (past < d.index_topk) {
      const unsigned __int128 ramp_rows = d.index_topk - past;
      const unsigned __int128 full_rows = read - d.index_topk;
      const unsigned __int128 span = static_cast<unsigned __int128>(past) + 1 + d.index_topk;
      const unsigned __int128 total_sparse = ((ramp_rows * span) / 2) + (full_rows * d.index_topk);
      avg_effective_topk = static_cast<std::uint64_t>(total_sparse / seg.rows);
    }
    if (avg_dense_keys > avg_effective_topk) {
      const unsigned __int128 expanded_flops =
          (static_cast<unsigned __int128>(read) * d.kv_lora_rank * expanded_width) +
          (static_cast<unsigned __int128>(seg.rows) * avg_dense_keys * (d.qk_dim() + d.v_dim));
      const unsigned __int128 absorbed_flops =
          (static_cast<unsigned __int128>(seg.rows) * d.kv_lora_rank * expanded_width) +
          (static_cast<unsigned __int128>(seg.rows) * avg_effective_topk * sparse_absorbed_width);
      if (absorbed_flops <= expanded_flops) return false;
    }
  }
  if (read > seg.rows) {
    const std::uint64_t saved_width = absorbed_width - expanded_width;
    const unsigned __int128 extra_flops =
        static_cast<unsigned __int128>(read - seg.rows) * d.kv_lora_rank * expanded_width;
    const unsigned __int128 saved_flops =
        static_cast<unsigned __int128>(seg.rows) * read * saved_width;
    if (extra_flops >= saved_flops) return false;
  }
  return true;
}

ExpandedKvbKind ExpandedKvbMode(ir::Builder& b, const Dims& d, ir::TensorId kv_b_merged,
                                ir::TensorId w_kb, ir::TensorId w_vb) {
  if (d.qk_rope_dim != 0 || d.kv_lora_rank % 8 != 0 || d.qk_nope_dim % 8 != 0 || d.v_dim % 8 != 0) {
    return ExpandedKvbKind::kF32;
  }
  if (!d.split_kv_b) {
    return b.tensor(kv_b_merged).format.encoding == format::Encoding::kF16
               ? ExpandedKvbKind::kZeroCopyF16
               : ExpandedKvbKind::kF32;
  }
  const auto f16_or_decoded = [&](ir::TensorId t) {
    const auto& f = b.tensor(t).format;
    return f.encoding == format::Encoding::kF16 || ir::UnitElements(f) != 1;
  };
  return (f16_or_decoded(w_kb) && f16_or_decoded(w_vb)) ? ExpandedKvbKind::kZeroCopyF16
                                                        : ExpandedKvbKind::kF32;
}

bool ExpandedFa2F16QEligible(const Dims& d, const StepContext& step, const SegmentRows& seg,
                             std::uint64_t read) {
  constexpr std::uint64_t kMaxFa2HeadDim = 256;
  constexpr std::uint64_t kMaskCellMultiple = 128;
  return d.qk_rope_dim == 0 && (step.device_features() & execution::kF16Mma) != 0U &&
         d.qk_dim() == d.v_dim &&
         (d.qk_dim() == 64 || d.qk_dim() == 96 || d.qk_dim() == 128 ||
          d.qk_dim() == kMaxFa2HeadDim) &&
         d.qk_dim() % 8 == 0 && seg.rows > 0 && ((seg.rows + 63) / 64) <= 65535 &&
         (read % kMaskCellMultiple == 0);
}

// The transient bytes one head of the expanded form holds for `read` cells:
// when NoPE F16 K/V expansion applies (kZeroCopyF16), kvb outputs directly in
// F16 without F32 transients or Cont/Concat copies (read * (nope + v) * 2 B);
// otherwise full F32 expansion plus F16 K/V conversions.
std::uint64_t ExpandedHeadBytes(const Dims& d, std::uint64_t read,
                                ExpandedKvbKind kvb_kind = ExpandedKvbKind::kF32) {
  if (kvb_kind == ExpandedKvbKind::kZeroCopyF16) {
    return read * (d.qk_nope_dim + d.v_dim) * 2;
  }
  const std::uint64_t columns = (d.qk_nope_dim + d.v_dim) * 4 * (d.split_kv_b ? 1 : 2);
  return read * (columns + (d.qk_dim() * 6) + (d.v_dim * 2) + (d.qk_rope_dim * 4));
}

// Whether kv_b can be expanded over cells: merged kv_b is dense (the
// latent form requires it already); split k_b (read transposed) and v_b
// (read a head group at a time) are dense or GGML Q8_0/Q4_0/MXFP4 blocks,
// which are decoded to F16 first (a weight-sized pass a step).
bool DenseOrDecodable(ir::Builder& b, ir::TensorId t) {
  const auto& f = b.tensor(t).format;
  if (ir::UnitBytes(f) != 0 && ir::UnitElements(f) == 1) return true;
  return (f.encoding == format::Encoding::kQ8_0 || f.encoding == format::Encoding::kQ4_0 ||
          f.encoding == format::Encoding::kMxfp4) &&
         f.layout == format::Layout::kGgmlBlocks && f.shape.ne[0] % 32 == 0;
}
bool Expandable(ir::Builder& b, const Dims& d, ir::TensorId k_b, ir::TensorId v_b) {
  return !d.split_kv_b || (DenseOrDecodable(b, k_b) && DenseOrDecodable(b, v_b));
}

// The step-wide bytes the expanded form adds once, whatever its segments:
// split kv_b's operands decoded to F16 (quantized) and k_b's transposed
// copy (its dense encoding, F16 once decoded). Merged kv_b is read in place.
std::uint64_t ExpandedStepBytes(ir::Builder& b, const Dims& d, ir::TensorId k_b, ir::TensorId v_b) {
  if (!d.split_kv_b) return 0;
  const auto bytes = [&](ir::TensorId t, std::uint64_t elements, bool transposed) {
    const auto& f = b.tensor(t).format;
    const bool decoded = ir::UnitElements(f) != 1;
    const std::uint64_t unit = decoded ? 2 : ir::UnitBytes(f);
    return elements * ((decoded ? 2 : 0) + (transposed ? unit : 0));
  };
  return bytes(k_b, d.kv_lora_rank * d.qk_nope_dim * d.heads, true) +
         bytes(v_b, d.kv_lora_rank * d.v_dim * d.heads, false);
}

// The bytes for `rows` the absorbed form holds and the expanded form does
// not (rows x heads x F32): its latent query (kd), its latent attention
// (vd) and that attention projected out by W_vb (v_dim), the unit of the
// bound the expanded form's own bytes are held to (ExpandedBudget). These
// are not all live at once: the absorbed form's peak is max(2 kd, kd + vd)
// a row-head, so this lets the expanded form's workspace reach up to
// (kd + vd + v_dim) / max(...) of it (1.17x at GLM-4.7-Flash's 576/512, 1.10x
// at Mistral Small 4's 320/256), and ExpandedBudget's 1.5x about 1.75x and
// 1.65x: a few hundred MB a 4,096-row step, which GLM32K measured at
// 1.00-1.01x of main's whole-process peak (GLM's three GGUFs at 8K and 32K,
// Mistral Small 4 at 4,096 and 7,680 tokens; D-085's memory check).
std::uint64_t AbsorbedBytes(const Dims& d, std::uint64_t rows) {
  return rows * d.heads * ((2 * d.kv_lora_rank) + d.qk_rope_dim + d.v_dim) * 4;
}
// The bytes a segment's expanded form may hold: AbsorbedBytes times
// kExpandedBudget (GLM32K: 1 kept the deepest 4,096-row chunks of a 32,768-token
// GLM prompt absorbed and ran the others in one- or two-head groups).
inline constexpr std::uint64_t kExpandedBudgetNum = 3, kExpandedBudgetDen = 2;
std::uint64_t ExpandedBudget(const Dims& d, std::uint64_t rows) {
  return AbsorbedBytes(d, rows) / kExpandedBudgetDen * kExpandedBudgetNum;
}
// The expanded form's bytes for a segment of `rows` attending `read` cells in
// head groups of `group`: one group's transients (ExpandedHeadBytes), the
// read cells' latents and rotary keys widened to F32, the segment's whole
// query (q_full, F32), its per-head outputs (F32; twice while several
// groups' outputs are joined), and the step-wide kv_b copies (counted
// against every segment: conservative).
std::uint64_t ExpandedBytes(const Dims& d, std::uint64_t rows, std::uint64_t read,
                            std::uint64_t group, std::uint64_t step_bytes,
                            ExpandedKvbKind kvb_kind = ExpandedKvbKind::kF32, bool q_f16 = false) {
  const std::uint64_t outputs = rows * d.heads * d.v_dim * 4 * (group < d.heads ? 2 : 1);
  const std::uint64_t latent_bytes = kvb_kind == ExpandedKvbKind::kZeroCopyF16
                                         ? (read * d.kv_lora_rank * 2)
                                         : (read * (d.kv_lora_rank + d.qk_rope_dim) * 4);
  const std::uint64_t q_bytes = rows * d.heads * d.qk_dim() * (q_f16 ? 2 : 4);
  return (group * ExpandedHeadBytes(d, read, kvb_kind)) + latent_bytes + q_bytes + outputs +
         step_bytes;
}

// The head group a segment's expanded attention runs in (heads a group), or
// 0 for the absorbed form. A prompt segment (prefill or score, not
// row-invariant) takes the expanded form where the step's mode allows it
// and, in measured mode, where ExpandedPrefillEligible accepts its shape. Its
// bytes (ExpandedBytes: the group's K/V transients, its whole query and
// outputs, the step's kv_b copies) are bounded by those of the absorbed
// form it replaces times 1.5 (ExpandedBudget; up to about 1.75x of that
// form's peak transient, measured within D-085's memory check), so the
// step's workspace stays near the form it replaces: the heads run in the largest group (a
// divisor of heads) within that, the whole when it fits; none fitting keeps the absorbed form.
std::uint64_t ExpandedGroup(const Dims& d, const StepContext& step, const SegmentRows& seg,
                            std::uint64_t read, std::uint64_t step_bytes,
                            ExpandedKvbKind kvb_kind = ExpandedKvbKind::kF32) {
  if (step.mla_prefill() == MlaPrefill::kAbsorbed || step.row_invariant() || seg.rows < 2) {
    return 0;
  }
  const auto prompt = [](planner::Phase p) {
    return p == planner::Phase::kPrefill || p == planner::Phase::kScore;
  };
  if (!prompt(step.phase()) || (seg.origin_phase && !prompt(*seg.origin_phase))) return 0;
  if (step.mla_prefill() == MlaPrefill::kMeasured &&
      !ExpandedPrefillEligible(d, step, seg, read, kvb_kind)) {
    return 0;
  }
  const bool q_f16 = ExpandedFa2F16QEligible(d, step, seg, read);
  const std::uint64_t budget = ExpandedBudget(d, seg.rows);
  for (std::uint64_t g = d.heads; g >= 1; --g) {
    if (d.heads % g == 0 && ExpandedStrideFits(d, read, g, kvb_kind) &&
        ExpandedBytes(d, seg.rows, read, g, step_bytes, kvb_kind, q_f16) <= budget) {
      return g;
    }
  }
  return 0;
}

// A step whose segments take both forms holds both queries over every row
// (the latent query for the expanded rows, the whole query for the
// absorbed rows); that overhead must fit in the expanded segments' unused
// budget: with their chosen groups, else with one head a group (the least
// transient), else every segment keeps the absorbed form.
void BoundMixedStep(const Dims& d, const StepContext& step, const CellKey& cells,
                    std::uint64_t step_bytes, std::vector<std::uint64_t>& groups,
                    ExpandedKvbKind kvb_kind = ExpandedKvbKind::kF32) {
  const bool mixed = std::ranges::contains(groups, std::uint64_t{0}) &&
                     std::ranges::any_of(groups, [](std::uint64_t g) { return g != 0; });
  if (!mixed) return;
  const auto fits = [&](const std::vector<std::uint64_t>& g) {
    std::uint64_t slack = 0;
    std::uint64_t overhead = 0;
    for (std::size_t s = 0; s < g.size(); ++s) {
      const std::uint64_t rows = step.segments()[s].rows;
      if (g[s] == 0) {
        overhead += rows * d.heads * d.qk_dim() * 4;
        continue;
      }
      overhead += rows * d.heads * (d.kv_lora_rank + d.qk_rope_dim) * 4;
      // ExpandedGroup held each segment within its budget at its chosen
      // group; one head a group is not always smaller (its outputs are
      // joined), so a group past the budget does not fit (no underflow).
      const std::uint64_t budget = ExpandedBudget(d, rows);
      const std::uint64_t read = step.ReadCells(s, cells);
      const bool q_f16 = ExpandedFa2F16QEligible(d, step, step.segments()[s], read);
      const std::uint64_t bytes = ExpandedBytes(d, rows, read, g[s], step_bytes, kvb_kind, q_f16);
      if (bytes > budget) return false;
      slack += budget - bytes;
    }
    return overhead <= slack;
  };
  if (fits(groups)) return;
  std::vector<std::uint64_t> single(groups.size(), 0);
  for (std::size_t s = 0; s < groups.size(); ++s) single[s] = groups[s] != 0 ? 1 : 0;
  groups = fits(single) ? std::move(single) : std::vector<std::uint64_t>(groups.size(), 0);
}

void EmitIndexerCompressor(Fragment& f, const Dims& d, F32Parameters<kRoles.size()>& parameters,
                           ir::TensorId in_stream) {
  ir::Builder& b = f.b;
  const std::uint32_t idx_base = IndexStateBase(d);
  const std::uint32_t idx_cache = idx_base;
  const std::uint32_t idx_ring_kv = idx_base + 1;
  const std::uint32_t idx_ring_score = idx_base + 2;
  const std::uint32_t ratio = d.index_kpool;
  const std::uint64_t dim = d.index_dim;

  b.SetJoined();
  // Emit idx_k and idx_gate back-to-back before idx_k's LayerNorm consumer so
  // BF16/F16 sibling-product fusion merges them into one PDL launch.
  const ir::TensorId k_raw = b.MatMul(f.Weight(kIdxK), in_stream);
  const ir::TensorId idx_gate = b.MatMul(f.Weight(kIdxGate), in_stream);
  const ir::TensorId idx_kv =
      b.Add(b.Mul(b.LayerNorm(k_raw, 1e-6F), parameters.Get(kIdxKNorm, false)),
            parameters.Get(kIdxKNormBias, false));
  const ir::TensorId idx_ape =
      b.GetRows(parameters.Get(kIdxApe, false),
                f.step.HostInput({.def = &CompressorPhasesInput(), .ratio = ratio}));
  const ir::TensorId idx_score = b.Add(idx_gate, idx_ape);

  const auto seg_slice = [&](ir::TensorId t, const SegmentRows& seg) {
    const ir::TensorDesc td = Desc(b, t);
    const format::Shape sh = Shape({dim, seg.rows});
    return b.View(t, sh, ViewStrides(td.nb[0], td.nb[1], 0, sh),
                  std::uint64_t{seg.first_row} * td.nb[1]);
  };

  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    b.SetOwner(static_cast<std::uint8_t>(s));
    const CellKey ring_key{
        .capacity = b.tensor(f.State(s, idx_ring_kv)).ne(1), .ring = true, .recent = true};
    const CellKey cache_key{.capacity = b.tensor(f.State(s, idx_cache)).ne(1),
                            .block = ratio,
                            .positions = true,
                            .cell_pad = IndexCellPad()};
    const std::uint64_t blocks = CompressorBlocks(seg.rows, seg.past, ratio, /*overlap=*/false);
    const auto pool_input = [&](std::uint32_t ring_tensor, ir::TensorId seg_rows) {
      const ir::TensorId state = f.State(s, ring_tensor);
      const ir::TensorDesc sd = Desc(b, state);
      const format::Shape whole_sh = Shape({sd.ne(0), sd.ne(1)});
      const ir::TensorId whole =
          b.View(state, whole_sh, ViewStrides(sd.nb[0], sd.nb[1], 0, whole_sh), 0);
      const ir::TensorId joined = b.Concat(whole, seg_rows, 1);
      const ir::TensorId picked = b.GetRows(
          joined,
          f.step.HostInput({.def = &CompressorPoolReadsInput(), .ratio = ratio, .overlap = false},
                           s, ring_key));
      return b.Reshape(picked, Shape({dim, ratio, blocks}));
    };
    const ir::TensorId seg_kv = seg_slice(idx_kv, seg);
    const ir::TensorId seg_score = seg_slice(idx_score, seg);
    const ir::TensorId pooled =
        b.Pool(pool_input(idx_ring_kv, seg_kv), pool_input(idx_ring_score, seg_score),
               {.ratio = ratio, .kind = ir::PoolKind::kSoftmax});
    const ir::TensorId stored = b.Reshape(pooled, Shape({dim, blocks}));
    EmitKvCacheStore(
        b, f.State(s, idx_cache), stored,
        f.step.HostInput({.def = &CompressorBlockCellsInput(), .ratio = ratio, .overlap = false}, s,
                         cache_key),
        format::Encoding::kF16);
    const ir::TensorId kept_rows =
        f.step.HostInput({.def = &CompressorKeptRowsInput()}, s, ring_key);
    const ir::TensorId kept_cells =
        f.step.HostInput({.def = &CompressorKeptCellsInput()}, s, ring_key);
    b.CacheStore(f.State(s, idx_ring_kv), b.GetRows(seg_kv, kept_rows), kept_cells);
    b.CacheStore(f.State(s, idx_ring_score), b.GetRows(seg_score, kept_rows), kept_cells);
    b.SetJoined();
  }
}

std::expected<ir::TensorId, std::string> EmitIndexerSparseMask(
    Fragment& f, const Dims& d, std::size_t s, std::uint64_t read, ir::TensorId causal_mask,
    ir::TensorId idx_q, ir::TensorId idx_w, std::uint64_t row_offset = 0,
    std::uint64_t sub_rows = 0) {
  ir::Builder& b = f.b;
  const SegmentRows& seg = f.step.segments()[s];
  const std::uint64_t rows = sub_rows != 0 ? sub_rows : seg.rows;
  const std::uint32_t idx_cache = IndexStateBase(d);
  const std::uint32_t ratio = d.index_kpool;
  const CellKey cache_key{.capacity = b.tensor(f.State(s, idx_cache)).ne(1),
                          .block = ratio,
                          .positions = true,
                          .cell_pad = IndexCellPad()};
  const std::uint64_t read_groups = f.step.ReadCells(s, cache_key);
  auto group_mask_res = f.step.Mask(s, cache_key, 0);
  if (!group_mask_res) return std::unexpected(group_mask_res.error());
  const ir::TensorDesc gmd = Desc(b, *group_mask_res);
  const format::Shape gm_sh = Shape({gmd.ne(0), rows});
  const ir::TensorId gmask = b.View(
      *group_mask_res, gm_sh, ViewStrides(gmd.nb[0], gmd.nb[1], 0, gm_sh), row_offset * gmd.nb[1]);

  const ir::TensorId cache = f.State(s, idx_cache);
  const ir::TensorDesc cd = Desc(b, cache);
  const ir::TensorId keys = b.View(cache, Shape({cd.ne(0), 1, read_groups, 1}),
                                   {cd.nb[0], cd.nb[1], cd.nb[1], cd.nb[1] * cd.ne(1)}, 0);

  const ir::TensorDesc qd = Desc(b, idx_q);
  const ir::TensorId q_seg = b.View(idx_q, Shape({d.index_dim, d.index_heads, rows, 1}),
                                    {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * rows},
                                    (std::uint64_t{seg.first_row} + row_offset) * qd.nb[2]);
  const ir::TensorDesc wd = Desc(b, idx_w);
  const format::Shape w_sh = Shape({d.index_heads, rows, 1, 1});
  const ir::TensorId w_seg = b.View(idx_w, w_sh, ViewStrides(wd.nb[0], wd.nb[1], 0, w_sh),
                                    (std::uint64_t{seg.first_row} + row_offset) * wd.nb[1]);

  const ir::TensorId scores = b.IndexScore(q_seg, keys, w_seg, gmask, f.step.index_score);
  const std::uint64_t top_groups = std::min(read_groups, d.index_topk / ratio);
  const ir::TensorId best = b.Cont(b.TopK(scores, static_cast<std::uint32_t>(top_groups)));

  const ir::TensorDesc cm_d = Desc(b, causal_mask);
  const format::Shape cm_sh = Shape({cm_d.ne(0), rows});
  const ir::TensorId cm_rows = b.View(
      causal_mask, cm_sh, ViewStrides(cm_d.nb[0], cm_d.nb[1], 0, cm_sh), row_offset * cm_d.nb[1]);

  const ir::IndexerSparseMaskParams mask_params{
      .ratio = ratio,
      .read = static_cast<std::uint32_t>(read),
      .read_groups = static_cast<std::uint32_t>(read_groups),
      .select_tail = d.index_select_tail ? 1U : 0U,
  };
  if (d.index_select_tail) {
    const ir::TensorId full_tail =
        b.Reshape(f.step.HostInput({.def = &CompressorTailCellsInput(), .ratio = ratio}, s),
                  Shape({ratio - 1, seg.rows, 1, 1}));
    ir::TensorId tail_ids = full_tail;
    if (row_offset != 0 || rows != seg.rows) {
      const ir::TensorDesc td = Desc(b, full_tail);
      tail_ids = b.View(full_tail, Shape({ratio - 1, rows, 1, 1}),
                        {td.nb[0], td.nb[1], td.nb[2], td.nb[3]}, row_offset * td.nb[1]);
    }
    return b.Fused(ir::FusedKind::kIndexerSparseMask, std::array{best, gmask, cm_rows, tail_ids},
                   mask_params)[0];
  }
  return b.Fused(ir::FusedKind::kIndexerSparseMask, std::array{best, gmask, cm_rows},
                 mask_params)[0];
}

// Reference DSA kpool indexer: updates compressed index cache and rings for
// each segment, and populates `visible_per_row` (1 = attended, 0 = masked).
void RunIndexerReference(const RefIO& io, const Dims& d, const std::vector<double>& in_stream,
                         const std::vector<double>& q_resid, std::span<const float> w_idx_q,
                         std::span<const float> w_idx_k, std::span<const float> w_idx_knorm,
                         std::span<const float> w_idx_knorm_bias,
                         std::span<const float> w_idx_weights, std::span<const float> w_idx_gate,
                         std::span<const float> w_idx_ape,
                         std::vector<std::vector<std::uint8_t>>& visible_per_row) {
  const std::uint64_t rows = io.rows();
  const std::uint64_t dim = d.index_dim;
  const std::uint32_t ratio = d.index_kpool;
  const std::uint32_t idx_base = IndexStateBase(d);

  std::vector<double> k_all = Product(w_idx_k, d.width, dim, in_stream);
  LayerRows(k_all, dim, 1e-6, w_idx_knorm);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < dim; ++i) {
      k_all[(r * dim) + i] += static_cast<double>(w_idx_knorm_bias[i]);
    }
  }
  const std::vector<double> gate_all = Product(w_idx_gate, d.width, dim, in_stream);
  const std::vector<double> q_all = Product(w_idx_q, d.q_lora_rank, d.index_heads * dim, q_resid);
  const std::vector<double> w_all = Product(w_idx_weights, d.width, d.index_heads, in_stream);
  const double score_scale = 1.0 / std::sqrt(static_cast<double>(dim * d.index_heads));

  visible_per_row.resize(rows);
  std::uint64_t cur_row = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& idx_cache = const_cast<RefIO&>(io).state[si].at(idx_base);
    auto& ring_kv = const_cast<RefIO&>(io).state[si].at(idx_base + 1);
    auto& ring_score = const_cast<RefIO&>(io).state[si].at(idx_base + 2);

    const std::uint64_t end = seg.past + seg.rows;
    // Build score = gate + ape[pos % ratio] and update rings + completed blocks.
    std::vector<double> seg_scores(seg.rows * dim);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t phase = (seg.past + t) % ratio;
      for (std::uint64_t i = 0; i < dim; ++i) {
        seg_scores[(t * dim) + i] =
            gate_all[(r * dim) + i] + static_cast<double>(w_idx_ape[(phase * dim) + i]);
      }
    }
    const std::uint64_t ring_cap = ring_kv.size() / dim;
    const auto kv_at = [&](std::uint64_t pos, std::uint64_t i) -> double {
      if (pos >= seg.past && pos < end) {
        return k_all[((cur_row + (pos - seg.past)) * dim) + i];
      }
      return ring_kv[((pos % ring_cap) * dim) + i];
    };
    const auto sc_at = [&](std::uint64_t pos, std::uint64_t i) -> double {
      if (pos >= seg.past && pos < end) {
        return seg_scores[((pos - seg.past) * dim) + i];
      }
      return ring_score[((pos % ring_cap) * dim) + i];
    };
    for (std::uint64_t blk = seg.past / ratio; blk < end / ratio; ++blk) {
      const std::uint64_t start = blk * ratio;
      for (std::uint64_t i = 0; i < dim; ++i) {
        double mx = -std::numeric_limits<double>::infinity();
        for (std::uint32_t j = 0; j < ratio; ++j) mx = std::max(mx, sc_at(start + j, i));
        double denom = 0.0;
        std::array<double, 64> wts{};
        for (std::uint32_t j = 0; j < ratio; ++j) {
          wts[j] = std::exp(sc_at(start + j, i) - mx);
          denom += wts[j];
        }
        double acc = 0.0;
        for (std::uint32_t j = 0; j < ratio; ++j) {
          acc += (wts[j] / denom) * kv_at(start + j, i);
        }
        idx_cache[(blk * dim) + i] = Stored(format::Encoding::kF16, acc);
      }
    }
    const std::uint64_t completed = (end / ratio) - (seg.past / ratio);
    const std::uint64_t want = CompressorBlocks(seg.rows, seg.past, ratio, /*overlap=*/false);
    if (completed + 1 == want) {
      const std::uint64_t dummy_cell = (idx_cache.size() / dim) - 1;
      for (std::uint64_t i = 0; i < dim; ++i) {
        idx_cache[(dummy_cell * dim) + i] = Stored(format::Encoding::kF16, kv_at(seg.past, i));
      }
    }
    const std::uint64_t kept = std::min<std::uint64_t>(seg.rows, ring_cap);
    for (std::uint64_t t = seg.rows - kept; t < seg.rows; ++t) {
      const std::uint64_t slot = (seg.past + t) % ring_cap;
      for (std::uint64_t i = 0; i < dim; ++i) {
        ring_kv[(slot * dim) + i] =
            Stored(format::Encoding::kF32, k_all[((cur_row + t) * dim) + i]);
        ring_score[(slot * dim) + i] = Stored(format::Encoding::kF32, seg_scores[(t * dim) + i]);
      }
    }

    const std::uint64_t group_budget = d.index_topk / ratio;
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t pos = seg.past + t;
      const std::uint64_t read_cells = pos + 1;
      const std::uint64_t complete_groups = read_cells / ratio;
      if (d.index_select_tail && read_cells <= d.index_topk) {
        visible_per_row[r].assign(read_cells, 1);
        continue;
      }
      visible_per_row[r].assign(read_cells, 0);
      if (complete_groups <= group_budget) {
        for (std::uint64_t p = 0; p < complete_groups * ratio; ++p) visible_per_row[r][p] = 1;
      } else {
        std::vector<std::pair<double, std::uint64_t>> scored;
        scored.reserve(complete_groups);
        for (std::uint64_t g = 0; g < complete_groups; ++g) {
          double total = 0.0;
          for (std::uint64_t h = 0; h < d.index_heads; ++h) {
            double dot = 0.0;
            for (std::uint64_t i = 0; i < dim; ++i) {
              dot += q_all[(r * d.index_heads * dim) + (h * dim) + i] * idx_cache[(g * dim) + i];
            }
            if (dot > 0.0) {
              total += (w_all[(r * d.index_heads) + h] * score_scale) * dot;
            }
          }
          scored.emplace_back(total, g);
        }
        std::ranges::stable_sort(scored,
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
        for (std::uint64_t k = 0; k < group_budget; ++k) {
          const std::uint64_t g = scored[k].second;
          for (std::uint32_t j = 0; j < ratio; ++j) visible_per_row[r][(g * ratio) + j] = 1;
        }
      }
      if (d.index_select_tail) {
        for (std::uint64_t p = complete_groups * ratio; p < read_cells; ++p) {
          visible_per_row[r][p] = 1;
        }
      }
    }
    cur_row += seg.rows;
  }
}

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kNorm || role == kPostNorm || role == kQaNorm || role == kKvANorm) {
      return parameters.Norm(role);
    }
    return f.Weight(role);
  };
  const std::uint64_t rows = f.step.rows();
  const ir::TensorId x = f.stream;

  const ir::TensorId in_stream = (d.placement == "pre" || d.placement == "sandwich")
                                     ? b.Mul(b.RmsNorm(x, d.eps), parameters.Norm(kNorm))
                                     : x;
  const std::uint64_t qk_dim = d.qk_dim();

  if (IsLatentCache(d)) {
    ir::TensorId w_kb{};
    ir::TensorId merged_kb_t{};
    ir::TensorId w_vb{};
    if (f.stream_needed) {
      if (d.split_kv_b) {
        w_kb = w(kKB);
        w_vb = w(kVB);
      } else {
        const ir::TensorId kvb = w(kKvB);
        const auto kvb_desc = b.tensor(kvb);
        const std::uint64_t unit = ir::UnitBytes(kvb_desc.format);
        const std::uint64_t per = ir::UnitElements(kvb_desc.format);
        if (unit == 0 || per != 1) {
          return std::unexpected("attention.mla latent cache with merged kv_b requires dense kv_b");
        }
        const std::uint64_t row_bytes = d.kv_lora_rank * unit;
        const std::uint64_t head_bytes = (d.qk_nope_dim + d.v_dim) * row_bytes;
        const std::uint64_t total_bytes = d.heads * head_bytes;
        merged_kb_t = b.View(kvb, Shape({d.kv_lora_rank, d.qk_nope_dim, d.heads, 1}),
                             {unit, row_bytes, head_bytes, total_bytes}, 0);
        const ir::TensorId vb_view =
            b.View(kvb, Shape({d.kv_lora_rank, d.v_dim, d.heads, 1}),
                   {unit, row_bytes, head_bytes, total_bytes}, d.qk_nope_dim * row_bytes);
        w_vb = vb_view;
      }
    }

    // Each segment's form (ExpandedGroup): 0 the absorbed form, else the
    // expanded form's head group.
    const CellKey cells = CellsOf(f, 0);
    const auto kv_enc = KvEncodingOf(d.kv_encoding);
    const ir::TensorId kv_b_weight = !d.split_kv_b ? w(kKvB) : ir::TensorId{};
    const ExpandedKvbKind kvb_kind = ExpandedKvbMode(b, d, kv_b_weight, w_kb, w_vb);
    std::vector<std::uint64_t> groups(f.step.segments().size(), 0);
    bool any_expanded = false;
    bool any_absorbed = false;
    if (f.stream_needed) {
      const bool expandable =
          (kv_enc == format::Encoding::kF16 || kv_enc == format::Encoding::kF8E4M3) &&
          Expandable(b, d, w_kb, w_vb);
      if (expandable) {
        const std::uint64_t step_bytes = ExpandedStepBytes(b, d, w_kb, w_vb);
        for (std::size_t s = 0; s < groups.size(); ++s) {
          groups[s] = ExpandedGroup(d, f.step, f.step.segments()[s], f.step.ReadCells(s, cells),
                                    step_bytes, kvb_kind);
        }
        BoundMixedStep(d, f.step, cells, step_bytes, groups, kvb_kind);
      }
      for (const std::uint64_t g : groups) (g != 0 ? any_expanded : any_absorbed) = true;
    }

    // 1. Key/Value + Query projection: emit kv_a beside q_a (before q_a's
    // consumers) so BF16/F16 sibling-product fusion merges them into one
    // launch.
    const ir::TensorId kva = b.MatMul(w(kKvA), in_stream);
    ir::TensorId q_lat{};
    ir::TensorId q_full{};
    ir::TensorId q_resid{};
    if (f.stream_needed) {
      const bool f16_kb_in =
          (f.step.device_features() & execution::kF16Mma) != 0U && !f.step.row_invariant() &&
          rows >= 32 &&
          b.tensor(d.split_kv_b ? w_kb : merged_kb_t).format.encoding == format::Encoding::kF16;
      // Keep F32 q_b/q output for EXL3 weights: rounding to F16 compounds with EXL3
      // MXFP8 reconstruction and regresses long-context PPL.
      ir::TensorId q_raw{};
      if (d.q_lora_rank > 0) {
        q_resid = b.Mul(b.RmsNorm(b.MatMul(w(kQa), in_stream), d.eps), parameters.Norm(kQaNorm));
        q_raw = b.MatMul(w(kQb), q_resid);
      } else {
        q_raw = b.MatMul(w(kQ), in_stream);
      }

      // Emit the transposed k_b view immediately before its sole MatMul so
      // lowering fuses Cont(Permute(kb_t)) + MatMul into zero-copy CUBLAS_OP_N.
      const auto project_q_abs = [&](ir::TensorId q_nope) {
        const bool q_nope_is_f16 = b.tensor(q_nope).format.encoding == format::Encoding::kF16;
        const ir::TensorId q_nope_in =
            (!q_nope_is_f16 && f16_kb_in) ? b.Convert(q_nope, format::Encoding::kF16) : q_nope;
        const ir::TensorId kb_mat =
            d.split_kv_b ? w_kb : b.Cont(b.Permute(merged_kb_t, {1, 0, 2, 3}));
        return b.MatMul(kb_mat, b.Permute(q_nope_in, {0, 2, 1, 3}));
      };

      if (d.qk_rope_dim > 0) {
        const std::uint64_t el = 4;
        const std::uint64_t stride_head = qk_dim * el;
        const std::uint64_t stride_row = d.heads * qk_dim * el;
        const std::uint64_t stride_batch = stride_row * rows;
        const format::Shape shape_nope = Shape({d.qk_nope_dim, d.heads, rows, 1});
        const format::Shape shape_rope = Shape({d.qk_rope_dim, d.heads, rows, 1});
        // The query's nope columns stay a strided view: the absorbed
        // product reads them through their strides (llama.cpp's deepseek2
        // graph), and one concatenation writes the latent query
        // [kv_lora + rope, heads, rows] (slice GLM32K).
        const ir::TensorId q_nope =
            b.View(q_raw, shape_nope, {el, stride_head, stride_row, stride_batch}, 0);
        const ir::TensorId q_rope = b.Cont(b.View(
            q_raw, shape_rope, {el, stride_head, stride_row, stride_batch}, d.qk_nope_dim * el));
        ir::TensorId q_rot = q_rope;
        if (!d.nope) {
          q_rot = b.Rope(q_rope, f.step.Positions(), {}, MakeRopeParams(d));
        }
        if (any_absorbed) {
          q_lat = b.Concat(b.Permute(project_q_abs(q_nope), {0, 2, 1, 3}), q_rot, 0);
        }
        if (any_expanded) q_full = b.Concat(b.Cont(q_nope), q_rot, 0);
      } else {
        const ir::TensorId q_nope = b.Reshape(q_raw, Shape({d.qk_nope_dim, d.heads, rows, 1}));
        if (any_absorbed) {
          const ir::TensorId q_abs = project_q_abs(q_nope);
          const bool zero_copy_q_lat = !TemperatureScaled(d) && (d.kv_lora_rank % 4 == 0);
          q_lat = zero_copy_q_lat ? b.Permute(q_abs, {0, 2, 1, 3})
                                  : b.Cont(b.Permute(q_abs, {0, 2, 1, 3}));
        }
        if (any_expanded) q_full = q_nope;
      }
      // The query temperature scales the whole query; W_kb's absorption is
      // linear, so scaling the latent query is the same product.
      if (any_absorbed) q_lat = ScaleQueryRows(b, d, f.step, q_lat);
      if (any_expanded) q_full = ScaleQueryRows(b, d, f.step, q_full);
    }

    // 2. Key/Value prep
    const std::uint64_t el = 4;
    const std::uint64_t kva_stride = d.kv_a_width * el;
    const std::uint64_t kd = d.kv_lora_rank + d.qk_rope_dim;
    const std::uint64_t vd = d.kv_lora_rank;

    bool contiguous_segments = !f.step.segments().empty();
    std::uint64_t seg_row_cursor = 0;
    for (const SegmentRows& seg : f.step.segments()) {
      if (seg.rows == 0 || seg.first_row != seg_row_cursor) {
        contiguous_segments = false;
        break;
      }
      seg_row_cursor += seg.rows;
    }
    if (seg_row_cursor != rows) contiguous_segments = false;

    const bool fused_kv_prep =
        (kv_enc == format::Encoding::kF16 || kv_enc == format::Encoding::kF8E4M3) &&
        contiguous_segments;
    if (kv_enc == format::Encoding::kF8E4M3 && !fused_kv_prep) {
      return std::unexpected("attention.mla: FP8 latent KV cache requires contiguous segments");
    }
    ir::TensorId k_rows{};
    if (fused_kv_prep) {
      const ir::RopeParams rp = MakeRopeParams(d);
      const ir::MlaKvPrepParams prep_params{
          .kv_lora_rank = static_cast<std::uint32_t>(d.kv_lora_rank),
          .qk_rope_dim = static_cast<std::uint32_t>(d.qk_rope_dim),
          .original_context = rp.original_context,
          .eps = d.eps,
          .rope_base = rp.base,
          .rope_scale = rp.scale,
          .ext_factor = rp.ext_factor,
          .attn_factor = rp.attn_factor,
          .beta_fast = rp.beta_fast,
          .beta_slow = rp.beta_slow,
          .rope_mode = rp.mode,
          .nope = d.nope,
      };
      const ir::TensorId norm_w = parameters.Norm(kKvANorm);
      const ir::TensorId all_pos = f.step.Positions();
      const auto& segs = f.step.segments();
      for (std::size_t s0 = 0; s0 < segs.size(); s0 += ir::kMlaKvPrepOwnersMax) {
        const std::size_t s1 = std::min(segs.size(), s0 + std::size_t{ir::kMlaKvPrepOwnersMax});
        const std::uint64_t first_row = segs[s0].first_row;
        std::uint64_t chunk_rows = 0;
        for (std::size_t s = s0; s < s1; ++s) chunk_rows += segs[s].rows;
        ir::TensorId chunk_kva = kva;
        ir::TensorId chunk_pos = all_pos;
        if (s0 != 0 || s1 != segs.size()) {
          chunk_kva = b.View(kva, Shape({d.kv_a_width, chunk_rows}),
                             ViewStrides(el, kva_stride, 0, Shape({d.kv_a_width, chunk_rows})),
                             first_row * kva_stride);
          chunk_pos = b.View(all_pos, Shape({chunk_rows}),
                             ViewStrides(4, 0, 0, Shape({chunk_rows})), first_row * 4);
        }
        std::array<ir::TensorId, 3 + (2 * ir::kMlaKvPrepOwnersMax)> srcs{};
        std::size_t nsrc = 0;
        srcs[nsrc++] = chunk_kva;
        srcs[nsrc++] = norm_w;
        srcs[nsrc++] = chunk_pos;
        for (std::size_t s = s0; s < s1; ++s) {
          srcs[nsrc++] = f.State(s, 0);
          srcs[nsrc++] = f.step.StoreCells(s, cells);
        }
        b.Fused(ir::FusedKind::kMlaKvPrep, std::span(srcs).first(nsrc), prep_params);
      }
    } else {
      const ir::TensorId c_kv =
          b.Cont(b.View(kva, Shape({d.kv_lora_rank, rows}), {el, kva_stride}, 0));
      const ir::TensorId c_norm = b.Mul(b.RmsNorm(c_kv, d.eps), parameters.Norm(kKvANorm));

      if (d.qk_rope_dim > 0) {
        const ir::TensorId k_r = b.Cont(
            b.View(kva, Shape({d.qk_rope_dim, 1, rows, 1}),
                   {el, d.qk_rope_dim * el, kva_stride, kva_stride * rows}, d.kv_lora_rank * el));
        ir::TensorId k_r_rot = k_r;
        if (!d.nope) {
          k_r_rot = b.Rope(k_r, f.step.Positions(), {}, MakeRopeParams(d));
        }
        const ir::TensorId k_r_2d = b.Reshape(k_r_rot, Shape({d.qk_rope_dim, rows}));
        k_rows = b.Concat(c_norm, k_r_2d, 0);
      } else {
        k_rows = c_norm;
      }
    }

    // 3. KV Cache Store and Attention per segment
    ir::TensorId idx_q{};
    ir::TensorId idx_w{};
    if (d.indexer) {
      EmitIndexerCompressor(f, d, parameters, in_stream);
      if (f.stream_needed) {
        bool any_sparse = !d.index_select_tail;
        if (!any_sparse) {
          for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
            if (f.step.ReadCells(s, cells) > d.index_topk) {
              any_sparse = true;
              break;
            }
          }
        }
        if (any_sparse) {
          idx_q =
              b.Reshape(b.MatMul(w(kIdxQ), q_resid), Shape({d.index_dim, d.index_heads, rows, 1}));
          idx_w = b.Scale(b.MatMul(w(kIdxWeights), in_stream),
                          1.0F / std::sqrt(static_cast<float>(d.index_dim * d.index_heads)));
        }
      }
    }

    // The expanded form's kv_b operands, once a step: merged kv_b's rows
    // (a head's qk_nope K columns then its v_dim V columns); split, k_b
    // transposed to [kv_lora, qk_nope a head] and v_b as [kv_lora, v_dim a
    // head], each decoded to F16 first when quantized (a head group reads
    // dense rows).
    ir::TensorId kb_t{};
    ir::TensorId vb_2d{};
    if (any_expanded && d.split_kv_b) {
      const auto dense = [&](ir::TensorId t) {
        return ir::UnitElements(b.tensor(t).format) == 1 ? t : b.Convert(t, format::Encoding::kF16);
      };
      kb_t = b.Reshape(b.Cont(b.Permute(dense(w_kb), {1, 0, 2, 3})),
                       Shape({d.kv_lora_rank, d.qk_nope_dim * d.heads}));
      vb_2d = b.Reshape(dense(w_vb), Shape({d.kv_lora_rank, d.v_dim * d.heads}));
    }
    ir::TensorId q_full_f16{};
    if (any_expanded) {
      bool any_seg_f16_q = false;
      for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
        if (groups[s] != 0 &&
            ExpandedFa2F16QEligible(d, f.step, f.step.segments()[s], f.step.ReadCells(s, cells))) {
          any_seg_f16_q = true;
          break;
        }
      }
      if (any_seg_f16_q) {
        q_full_f16 = b.Convert(q_full, format::Encoding::kF16);
      }
    }

    const ir::TensorId kv_b_merged = any_expanded && !d.split_kv_b ? kv_b_weight : ir::TensorId{};
    // Rows [first, first + count) of a 2-D weight-like operand, as a view.
    const auto weight_rows = [&](ir::TensorId t, std::uint64_t first, std::uint64_t count) {
      const auto& desc = b.tensor(t);
      if (first == 0 && count == desc.ne(1)) return t;
      const format::Shape shape = Shape({desc.ne(0), count});
      return b.View(t, shape, ViewStrides(desc.nb[0], desc.nb[1], 0, shape), first * desc.nb[1]);
    };

    // A segment's expanded attention: per group of `group` heads, the read
    // cells' latents through the group's kv_b columns into K_nope and
    // V, K = [K_nope, the cells' rotary key], both F16, and multi-head
    // attention over them; the groups' outputs joined head-major. When
    // `kvb_kind` is kZeroCopyF16 (NoPE), latents stay half-precision,
    // kv_b emits directly in F16, and K/V are strided views of kv_b's
    // output with zero Cont/Concat/Convert copies.
    const auto expanded_attention = [&](std::size_t s, std::uint64_t group, std::uint64_t read,
                                        ir::TensorId mask,
                                        const ir::AttnParams& attn_params) -> ir::TensorId {
      const SegmentRows& seg = f.step.segments()[s];
      const ir::TensorId cache = f.State(s, 0);
      const std::uint64_t h16 = 2;
      ir::TensorId cache_f16 = cache;
      std::uint64_t cell = 0;
      if (kv_enc == format::Encoding::kF8E4M3) {
        const std::uint64_t fp8_cell = MlaFp8CellBytes(d.kv_lora_rank, d.qk_rope_dim);
        cache_f16 = b.Convert(
            b.View(cache, Shape({kd, read}), {1, fp8_cell, fp8_cell * read, fp8_cell * read}, 0),
            format::Encoding::kF16);
        cell = kd * h16;
      } else {
        const auto cell_bytes_opt = model::CellBytes(kv_enc, kd);
        base::Check(cell_bytes_opt.has_value(), "cell bytes validated in Shapes");
        cell = *cell_bytes_opt;
      }
      const bool seg_f16_q = q_full_f16.valid() && ExpandedFa2F16QEligible(d, f.step, seg, read);
      const ir::TensorId seg_q = seg_f16_q ? q_full_f16 : q_full;
      const ir::TensorDesc qd = Desc(b, seg_q);
      std::vector<ir::TensorId> parts;

      if (kvb_kind == ExpandedKvbKind::kZeroCopyF16) {
        const format::Shape lat_sh = Shape({d.kv_lora_rank, read});
        const ir::TensorId latent_f16 =
            (kv_enc == format::Encoding::kF8E4M3 && d.qk_rope_dim == 0)
                ? cache_f16
                : b.View(cache_f16, lat_sh, ViewStrides(h16, cell, 0, lat_sh), 0);
        ir::TensorDesc f16_req;
        f16_req.format.encoding = format::Encoding::kF16;
        f16_req.format.layout = format::Layout::kDense;
        const ir::ParamBytes mm_params = ir::ToBytes(ir::ProductParams{});
        for (std::uint64_t h0 = 0; h0 < d.heads; h0 += group) {
          ir::TensorId keys{};
          ir::TensorId values{};
          if (d.split_kv_b) {
            const ir::TensorId kb_g = weight_rows(kb_t, h0 * d.qk_nope_dim, group * d.qk_nope_dim);
            const ir::TensorId vb_g = weight_rows(vb_2d, h0 * d.v_dim, group * d.v_dim);
            const ir::TensorId k_raw =
                b.Emit(ir::Primitive(ir::Op::kMatMul), mm_params, std::array{kb_g, latent_f16},
                       std::span(&f16_req, 1))[0];
            const ir::TensorId v_raw =
                b.Emit(ir::Primitive(ir::Op::kMatMul), mm_params, std::array{vb_g, latent_f16},
                       std::span(&f16_req, 1))[0];
            keys =
                b.Permute(b.Reshape(k_raw, Shape({d.qk_nope_dim, group, read, 1})), {0, 2, 1, 3});
            values = b.Permute(b.Reshape(v_raw, Shape({d.v_dim, group, read, 1})), {0, 2, 1, 3});
          } else {
            const std::uint64_t per = d.qk_nope_dim + d.v_dim;
            const ir::TensorId kvb_f16 =
                b.Emit(ir::Primitive(ir::Op::kMatMul), mm_params,
                       std::array{weight_rows(kv_b_merged, h0 * per, group * per), latent_f16},
                       std::span(&f16_req, 1))[0];
            const std::array<std::uint64_t, format::kMaxDims> nb{h16, per * h16, group * per * h16,
                                                                 group * per * h16 * read};
            keys = b.Permute(b.View(kvb_f16, Shape({d.qk_nope_dim, group, read, 1}), nb, 0),
                             {0, 2, 1, 3});
            values = b.Permute(
                b.View(kvb_f16, Shape({d.v_dim, group, read, 1}), nb, d.qk_nope_dim * h16),
                {0, 2, 1, 3});
          }
          const ir::TensorId q_view =
              b.View(seg_q, Shape({qk_dim, group, seg.rows, 1}),
                     {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * seg.rows},
                     (std::uint64_t{seg.first_row} * qd.nb[2]) + (h0 * qd.nb[1]));
          const ir::TensorId queries = b.Permute(q_view, {0, 2, 1, 3});
          parts.push_back(EmitSegmentAttention(b, queries, keys, values, mask, {}, attn_params,
                                               d.v_dim, group, seg.rows));
        }
      } else {
        const ir::TensorId latent =
            b.Convert(b.View(cache_f16, Shape({d.kv_lora_rank, read}), {h16, cell}, 0),
                      format::Encoding::kF32);
        ir::TensorId rope{};
        if (d.qk_rope_dim > 0) {
          rope =
              b.Convert(b.View(cache_f16, Shape({d.qk_rope_dim, 1, read, 1}),
                               {h16, d.qk_rope_dim * h16, cell, cell * read}, d.kv_lora_rank * h16),
                        format::Encoding::kF32);
        }
        for (std::uint64_t h0 = 0; h0 < d.heads; h0 += group) {
          ir::TensorId k_nope{};
          ir::TensorId v{};
          if (d.split_kv_b) {
            const ir::TensorId kb_g = weight_rows(kb_t, h0 * d.qk_nope_dim, group * d.qk_nope_dim);
            const ir::TensorId vb_g = weight_rows(vb_2d, h0 * d.v_dim, group * d.v_dim);
            k_nope = b.Reshape(b.MatMul(kb_g, latent), Shape({d.qk_nope_dim, group, read, 1}));
            v = b.Reshape(b.MatMul(vb_g, latent), Shape({d.v_dim, group, read, 1}));
          } else {
            const std::uint64_t per = d.qk_nope_dim + d.v_dim;
            const ir::TensorId kvb =
                b.MatMul(weight_rows(kv_b_merged, h0 * per, group * per), latent);
            const std::array<std::uint64_t, format::kMaxDims> nb{el, per * el, group * per * el,
                                                                 group * per * el * read};
            k_nope = b.Cont(b.View(kvb, Shape({d.qk_nope_dim, group, read, 1}), nb, 0));
            v = b.Cont(b.View(kvb, Shape({d.v_dim, group, read, 1}), nb, d.qk_nope_dim * el));
          }
          ir::TensorId k = k_nope;
          if (d.qk_rope_dim > 0) {
            k = b.Concat(k_nope, b.Repeat(rope, Shape({d.qk_rope_dim, group, read, 1})), 0);
          }
          const ir::TensorId keys = b.Permute(b.Convert(k, format::Encoding::kF16), {0, 2, 1, 3});
          const ir::TensorId values = b.Permute(b.Convert(v, format::Encoding::kF16), {0, 2, 1, 3});
          const ir::TensorId q_view =
              b.View(seg_q, Shape({qk_dim, group, seg.rows, 1}),
                     {qd.nb[0], qd.nb[1], qd.nb[2], qd.nb[2] * seg.rows},
                     (std::uint64_t{seg.first_row} * qd.nb[2]) + (h0 * qd.nb[1]));
          const ir::TensorId queries = b.Permute(q_view, {0, 2, 1, 3});
          parts.push_back(EmitSegmentAttention(b, queries, keys, values, mask, {}, attn_params,
                                               d.v_dim, group, seg.rows));
        }
      }
      ir::TensorId joined = parts.front();
      for (std::size_t i = 1; i < parts.size(); ++i) joined = b.Concat(joined, parts[i], 0);
      return joined;
    };
    // An absorbed segment's attention projected out of the latent by W_vb:
    // [v_dim x heads, rows] (only when segments of both forms join).
    const auto project_latent = [&](ir::TensorId att, std::uint64_t seg_rows,
                                    bool f16_out = false) {
      const ir::TensorId att_4d = b.Reshape(att, Shape({vd, d.heads, seg_rows, 1}));
      const bool att_is_f16 = b.tensor(att_4d).format.encoding == format::Encoding::kF16;
      const bool f16_vb_in = (f.step.device_features() & execution::kF16Mma) != 0U &&
                             !f.step.row_invariant() && seg_rows >= 32 &&
                             b.tensor(w_vb).format.encoding == format::Encoding::kF16;
      const ir::TensorId att_in =
          (!att_is_f16 && f16_vb_in) ? b.Convert(att_4d, format::Encoding::kF16) : att_4d;
      const ir::TensorId perm_in = b.Permute(att_in, {0, 2, 1, 3});
      ir::TensorId v_out{};
      if (f16_out && f16_vb_in) {
        ir::TensorDesc f16_req;
        f16_req.format.encoding = format::Encoding::kF16;
        f16_req.format.layout = format::Layout::kDense;
        const ir::ProductParams prod{};
        v_out = b.Emit(ir::Primitive(ir::Op::kMatMul), ir::ToBytes(prod), std::array{w_vb, perm_in},
                       std::span(&f16_req, 1))[0];
      } else {
        v_out = b.MatMul(w_vb, perm_in);
      }
      const ir::TensorId v_out_perm = b.Cont(b.Permute(v_out, {0, 2, 1, 3}));
      return b.Reshape(v_out_perm, Shape({d.v_dim * d.heads, seg_rows}));
    };

    const bool project_per_segment = any_expanded;
    // On F16-MMA devices with F16 W_vb, absorbed NoPE D=512/512 prefill
    // (rows > 64) writes attention output directly in F16 from both FA2 and
    // MlaMmaSplitKernel, so split prefix/suffix join in F16 and feed one F16
    // W_vb strided-batched GEMM without F32ToF16 conversion.
    const bool f16_attn_out_base =
        f.stream_needed && (f.step.device_features() & execution::kF16Mma) != 0U &&
        !f.step.row_invariant() && kd == 512 && vd == 512 &&
        b.tensor(w_vb).format.encoding == format::Encoding::kF16 &&
        (kv_enc == format::Encoding::kF16 || kv_enc == format::Encoding::kF8E4M3 ||
         kv_enc == format::Encoding::kQ8_0);
    const bool joined_f16_attn_out =
        !project_per_segment && f16_attn_out_base && rows > 64 && rows <= 65535;
    const auto emit_absorbed_attn =
        [&](ir::TensorId queries, ir::TensorId keys, ir::TensorId values, ir::TensorId mask,
            const ir::AttnParams& params, std::uint64_t seg_rows, bool out_f16) -> ir::TensorId {
      if (!out_f16) {
        return EmitSegmentAttention(b, queries, keys, values, mask, {}, params, vd, d.heads,
                                    seg_rows);
      }
      ir::TensorDesc f16_req;
      f16_req.format.encoding = format::Encoding::kF16;
      f16_req.format.layout = format::Layout::kDense;
      const ir::TensorId attention =
          b.Emit(ir::Primitive(ir::Op::kAttention), ir::ToBytes(params),
                 std::array{queries, keys, values, mask}, std::span(&f16_req, 1))[0];
      return b.Reshape(attention, Shape({vd * d.heads, seg_rows}));
    };

    std::vector<ir::TensorId> outputs;
    for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
      const SegmentRows& seg = f.step.segments()[s];
      const auto slice = [&](ir::TensorId t, std::uint64_t width) {
        const auto nb = b.tensor(t).nb;
        const format::Shape shape = Shape({width, seg.rows});
        return b.View(t, shape, ViewStrides(nb[0], nb[1], 0, shape),
                      std::uint64_t{seg.first_row} * nb[1]);
      };
      if (!fused_kv_prep) {
        const ir::TensorId store = f.step.StoreCells(s, cells);
        EmitKvCacheStore(b, f.State(s, 0), slice(k_rows, kd), store, kv_enc);
      }
      if (!f.stream_needed) continue;

      const float scale = AttentionScale(d) * SegmentTemperature(d, seg);
      const ir::AttnParams attn_params{.scale = scale, .accumulate = ir::Accumulate::kF32};
      const std::uint64_t read = f.step.ReadCells(s, cells);
      auto mask = f.step.Mask(s, cells, 0);
      if (!mask) return std::unexpected(mask.error());

      b.SetOwner(static_cast<std::uint8_t>(s));
      const std::uint64_t dense_prefix_rows =
          (groups[s] == 0 && d.indexer && d.index_select_tail && !seg.spans && kd == 512 &&
           vd == 512 && (f.step.device_features() & execution::kF16Mma) != 0U &&
           read > d.index_topk && seg.past < d.index_topk)
              ? std::min<std::uint64_t>(seg.rows, d.index_topk - seg.past)
              : 0;
      const bool split_dense_prefix =
          dense_prefix_rows >= kMinDensePrefixRows && seg.rows > dense_prefix_rows;

      ir::TensorId attn_mask = *mask;
      if (!split_dense_prefix && d.indexer && (read > d.index_topk || !d.index_select_tail)) {
        auto sparse = EmitIndexerSparseMask(f, d, s, read, *mask, idx_q, idx_w);
        if (!sparse) return std::unexpected(sparse.error());
        attn_mask = *sparse;
        // Upstream ggml.flash_attn_ext.mma_mla (D=576/512 and D=320/256) runs a
        // mask pre-pass for rows >= 1024 that reads whole 16-row query tiles,
        // and expanded attention (groups[s] != 0) requires 32-row padded masks.
        // Pad the sparse mask from the causal mask's padded tail rows when
        // needed so non-aligned sparse prefill chunks route cleanly without
        // tail chunk splitting.
        if (seg.rows >= 1024) {
          const std::uint64_t align = groups[s] != 0 ? 32ULL : 16ULL;
          const std::uint64_t padded_rows =
              ((std::uint64_t{seg.rows} + align - 1ULL) / align) * align;
          const ir::TensorDesc cm_d = Desc(b, *mask);
          const std::uint64_t cur_rows = b.tensor(attn_mask).ne(1);
          if (cur_rows < padded_rows && cm_d.ne(1) >= padded_rows &&
              cm_d.ne(0) == b.tensor(attn_mask).ne(0)) {
            const std::uint64_t pad_rows = padded_rows - cur_rows;
            const format::Shape pad_sh = Shape({cm_d.ne(0), pad_rows});
            const ir::TensorId pad_view =
                b.View(*mask, pad_sh, ViewStrides(cm_d.nb[0], cm_d.nb[1], 0, pad_sh),
                       cur_rows * cm_d.nb[1]);
            attn_mask = b.Concat(attn_mask, pad_view, 1);
          }
        }
      }
      if (groups[s] != 0) {
        outputs.push_back(expanded_attention(s, groups[s], read, attn_mask, attn_params));
        b.SetJoined();
        continue;
      }
      // Q8_0 cells always decode into a transient F16 tensor first (D-108; no
      // kernel reads Q8_0 latents at D576/512). Split-precision FP8 cells
      // (656 B for D576/512, 528 B for NoPE D512/512, 400 B for D320/256) use
      // the direct absorbed-MLA Tensor-Core split-KV kernel
      // (llmp.flash_attn_ext.mla_fp8) on F16-MMA GPUs for small row counts
      // (<= 64 rows for D576/512, NoPE D512/512, and D320/256). Above 64 rows,
      // decode once into a transient F16 tensor via llmp.mla.kv_decode_fp8_f16
      // so FA2 prefill or mma_mla runs without per-tile FP8 unpacking.
      const bool direct_fp8_mla =
          kv_enc == format::Encoding::kF8E4M3 &&
          (f.step.device_features() & execution::kF16Mma) != 0U && seg.rows <= 64 &&
          ((kd == 512 && vd == 512) || (kd == 576 && vd == 512) || (kd == 320 && vd == 256));
      const bool decode_to_f16 = kv_enc == format::Encoding::kQ8_0 ||
                                 (kv_enc == format::Encoding::kF8E4M3 && !direct_fp8_mla);
      ir::TensorId latents = f.State(s, 0);
      if (decode_to_f16) {
        format::TensorFormat cell_format = b.tensor(latents).format;
        cell_format.shape = Shape({kd, 1, read});
        const std::uint64_t fp8_cell = kv_enc == format::Encoding::kF8E4M3
                                           ? MlaFp8CellBytes(d.kv_lora_rank, d.qk_rope_dim)
                                           : 0;
        const std::array<std::uint64_t, format::kMaxDims> view_nb =
            kv_enc == format::Encoding::kF8E4M3
                ? std::array<std::uint64_t, format::kMaxDims>{1, fp8_cell, fp8_cell,
                                                              fp8_cell * read}
                : ir::NaturalStrides(cell_format);
        latents = b.Convert(b.View(latents, cell_format.shape, view_nb, 0), format::Encoding::kF16);
      }
      const std::uint64_t h16 = 2;
      const std::uint64_t cell_stride = decode_to_f16
                                            ? kd * h16
                                            : (kv_enc == format::Encoding::kF8E4M3
                                                   ? MlaFp8CellBytes(d.kv_lora_rank, d.qk_rope_dim)
                                                   : model::CellBytes(kv_enc, kd).value_or(0));
      base::Check(cell_stride != 0, "cell bytes validated in Shapes");
      ir::TensorId keys{};
      if (decode_to_f16) {
        keys = b.Permute(latents, {0, 2, 1, 3});
      } else if (kv_enc == format::Encoding::kF8E4M3) {
        keys = b.Permute(
            b.View(latents, Shape({kd, 1, read, 1}), {1, kd, cell_stride, cell_stride * read}, 0),
            {0, 2, 1, 3});
      } else {
        keys = EmitKvCacheView(b, latents, kd, 1, read);
      }
      const std::uint64_t unit = decode_to_f16 ? h16 : ir::UnitBytes(b.tensor(latents).format);
      const std::uint64_t per = decode_to_f16 ? 1 : ir::UnitElements(b.tensor(latents).format);
      const std::uint64_t head_stride = unit * (vd / per);
      const std::array<std::uint64_t, format::kMaxDims> v_nb{
          unit,
          head_stride,
          cell_stride,
          cell_stride * read,
      };
      const format::Shape v_shape = Shape({vd, 1, read, 1});
      const ir::TensorId values = b.Permute(b.View(latents, v_shape, v_nb, 0), {0, 2, 1, 3});

      if (split_dense_prefix) {
        // Rows [0, dense_prefix_rows) have read_cells <= index_topk so they are
        // 100% dense causal; route them to FA2 [64, 32] prefill and run the
        // indexer + sparse attention only on the suffix rows.
        SegmentRows prefix_seg = seg;
        prefix_seg.rows = static_cast<std::uint32_t>(dense_prefix_rows);
        const ir::TensorId seg_pos = f.step.SegmentPositions(s);
        const format::Shape prefix_pos_sh = Shape({dense_prefix_rows});
        const ir::TensorId prefix_pos = b.View(
            seg_pos, prefix_pos_sh, ViewStrides(4, 4 * dense_prefix_rows, 0, prefix_pos_sh), 0);
        const std::uint64_t padded_prefix_rows = ((dense_prefix_rows + 31U) / 32U) * 32U;
        const ir::TensorId prefix_mask =
            b.MaskBuild(prefix_pos, f.step.HeldPositions(s, cells), padded_prefix_rows,
                        {.kind = ir::MaskKind::kCausal}, format::Encoding::kF16);
        const ir::TensorId prefix_q =
            EmitSegmentQueries(b, q_lat, kd, d.heads, prefix_seg, false, true);
        const bool prefix_out_f16 =
            joined_f16_attn_out || (project_per_segment && f16_attn_out_base &&
                                    dense_prefix_rows > 64 && dense_prefix_rows <= 65535);
        ir::TensorId att_prefix = emit_absorbed_attn(
            prefix_q, keys, values, prefix_mask, attn_params, dense_prefix_rows, prefix_out_f16);
        if (project_per_segment) att_prefix = project_latent(att_prefix, dense_prefix_rows);
        outputs.push_back(att_prefix);

        const std::uint64_t suffix_rows = seg.rows - dense_prefix_rows;
        SegmentRows suffix_seg = seg;
        suffix_seg.first_row = static_cast<std::uint32_t>(seg.first_row + dense_prefix_rows);
        suffix_seg.rows = static_cast<std::uint32_t>(suffix_rows);
        suffix_seg.past = static_cast<std::uint32_t>(seg.past + dense_prefix_rows);
        auto sparse = EmitIndexerSparseMask(f, d, s, read, *mask, idx_q, idx_w, dense_prefix_rows,
                                            suffix_rows);
        if (!sparse) return std::unexpected(sparse.error());
        const ir::TensorId suffix_q =
            EmitSegmentQueries(b, q_lat, kd, d.heads, suffix_seg, false, true);
        const bool suffix_out_f16 =
            joined_f16_attn_out ||
            (project_per_segment && f16_attn_out_base && suffix_rows > 64 && suffix_rows <= 65535);
        ir::TensorId att_suffix = emit_absorbed_attn(suffix_q, keys, values, *sparse, attn_params,
                                                     suffix_rows, suffix_out_f16);
        if (project_per_segment) att_suffix = project_latent(att_suffix, suffix_rows);
        outputs.push_back(att_suffix);
        b.SetJoined();
        continue;
      }

      const ir::TensorId queries = EmitSegmentQueries(b, q_lat, kd, d.heads, seg, false, true);
      const bool seg_out_f16 = joined_f16_attn_out || (project_per_segment && f16_attn_out_base &&
                                                       seg.rows > 64 && seg.rows <= 65535);
      ir::TensorId att =
          emit_absorbed_attn(queries, keys, values, attn_mask, attn_params, seg.rows, seg_out_f16);
      if (project_per_segment) att = project_latent(att, seg.rows);
      outputs.push_back(att);
      b.SetJoined();
    }

    // 4. Output projection
    if (!f.stream_needed) return FragmentOut{.stream = x};
    const ir::TensorId out = JoinSegmentOutputs(b, outputs);
    const auto out_w_enc = b.tensor(w(kOutput)).format.encoding;
    // Keep F32 w_vb output when w_o is EXL3: rounding to F16 compounds with EXL3
    // MXFP8 reconstruction and regresses long-context PPL.
    const bool f16_vb_out = !project_per_segment && out_w_enc == format::Encoding::kF16;
    ir::TensorId v_flat = project_per_segment ? out : project_latent(out, rows, f16_vb_out);
    ir::TensorId projected = b.MatMul(w(kOutput), v_flat);
    if (d.placement == "sandwich") {
      projected = b.Mul(b.RmsNorm(projected, d.eps), parameters.Norm(kPostNorm));
    }
    if (d.placement == "pre" || d.placement == "sandwich") {
      projected = b.Add(projected, x);
    }
    return FragmentOut{.stream = projected};
  }

  // 1. Query projection
  ir::TensorId q{};
  ir::TensorId q_resid{};
  if (f.stream_needed) {
    ir::TensorId q_raw{};
    if (d.q_lora_rank > 0) {
      q_resid = b.Mul(b.RmsNorm(b.MatMul(w(kQa), in_stream), d.eps), parameters.Norm(kQaNorm));
      q_raw = b.MatMul(w(kQb), q_resid);
    } else {
      q_raw = b.MatMul(w(kQ), in_stream);
    }

    if (d.qk_rope_dim > 0) {
      const std::uint64_t el = 4;
      const std::uint64_t stride_head = qk_dim * el;
      const std::uint64_t stride_row = d.heads * qk_dim * el;
      const std::uint64_t stride_batch = stride_row * rows;
      const format::Shape shape_nope = Shape({d.qk_nope_dim, d.heads, rows, 1});
      const format::Shape shape_rope = Shape({d.qk_rope_dim, d.heads, rows, 1});
      const ir::TensorId q_nope =
          b.Cont(b.View(q_raw, shape_nope, {el, stride_head, stride_row, stride_batch}, 0));
      const ir::TensorId q_rope = b.Cont(b.View(
          q_raw, shape_rope, {el, stride_head, stride_row, stride_batch}, d.qk_nope_dim * el));
      const ir::RopeParams rope_params = MakeRopeParams(d);
      const ir::TensorId q_rot =
          d.nope ? q_rope : b.Rope(q_rope, f.step.Positions(), {}, rope_params);
      q = b.Concat(q_nope, q_rot, 0);
    } else {
      q = b.Reshape(q_raw, Shape({qk_dim, d.heads, rows, 1}));
    }
    q = ScaleQueryRows(b, d, f.step, q);
  }

  // 2. Key/Value projection
  const ir::TensorId kva = b.MatMul(w(kKvA), in_stream);
  const std::uint64_t el = 4;
  const std::uint64_t kva_stride = d.kv_a_width * el;
  const ir::TensorId c_kv = b.Cont(b.View(kva, Shape({d.kv_lora_rank, rows}), {el, kva_stride}, 0));
  const ir::TensorId c_norm = b.Mul(b.RmsNorm(c_kv, d.eps), parameters.Norm(kKvANorm));
  ir::TensorId k_nope{};
  ir::TensorId v{};
  if (d.split_kv_b) {
    const auto kb_desc = b.tensor(w(kKB));
    if (ir::UnitBytes(kb_desc.format) == 0 || ir::UnitElements(kb_desc.format) != 1) {
      return std::unexpected("attention.mla expanded cache with split_kv_b requires dense k_b");
    }
    const ir::TensorId kb_2d = b.Reshape(b.Cont(b.Permute(w(kKB), {1, 0, 2, 3})),
                                         Shape({d.kv_lora_rank, d.qk_nope_dim * d.heads}));
    const ir::TensorId vb_2d = b.Reshape(w(kVB), Shape({d.kv_lora_rank, d.v_dim * d.heads}));
    k_nope = b.Reshape(b.MatMul(kb_2d, c_norm), Shape({d.qk_nope_dim, d.heads, rows, 1}));
    v = b.Reshape(b.MatMul(vb_2d, c_norm), Shape({d.v_dim, d.heads, rows, 1}));
  } else {
    const ir::TensorId kv_b = b.MatMul(w(kKvB), c_norm);
    const std::uint64_t kv_head_dim = d.qk_nope_dim + d.v_dim;
    const std::uint64_t stride_kv_head = kv_head_dim * el;
    const std::uint64_t stride_kv_row = d.heads * kv_head_dim * el;
    const std::uint64_t stride_kv_batch = stride_kv_row * rows;
    k_nope = b.Cont(b.View(kv_b, Shape({d.qk_nope_dim, d.heads, rows, 1}),
                           {el, stride_kv_head, stride_kv_row, stride_kv_batch}, 0));
    v = b.Cont(b.View(kv_b, Shape({d.v_dim, d.heads, rows, 1}),
                      {el, stride_kv_head, stride_kv_row, stride_kv_batch}, d.qk_nope_dim * el));
  }

  ir::TensorId k{};
  if (d.qk_rope_dim > 0) {
    const ir::TensorId k_r = b.Cont(b.View(kva, Shape({d.qk_rope_dim, 1, rows, 1}),
                                           {el, d.qk_rope_dim * el, kva_stride, kva_stride * rows},
                                           d.kv_lora_rank * el));
    const ir::RopeParams rope_params = MakeRopeParams(d);
    const ir::TensorId k_r_rot = d.nope ? k_r : b.Rope(k_r, f.step.Positions(), {}, rope_params);
    const ir::TensorId k_r_rep = b.Repeat(k_r_rot, Shape({d.qk_rope_dim, d.heads, rows, 1}));
    k = b.Concat(k_nope, k_r_rep, 0);
  } else {
    k = k_nope;
  }

  // 3. KV Cache Store and Attention per segment
  const std::uint64_t k_width = qk_dim * d.heads;
  const std::uint64_t v_width = d.v_dim * d.heads;
  const ir::TensorId k_rows = b.Reshape(k, Shape({k_width, rows}));
  const ir::TensorId v_rows = b.Reshape(v, Shape({v_width, rows}));
  const CellKey cells = CellsOf(f, 0);
  const auto kv_enc = KvEncodingOf(d.kv_encoding);

  ir::TensorId idx_q{};
  ir::TensorId idx_w{};
  if (d.indexer) {
    EmitIndexerCompressor(f, d, parameters, in_stream);
    if (f.stream_needed) {
      bool any_sparse = !d.index_select_tail;
      if (!any_sparse) {
        for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
          if (f.step.ReadCells(s, cells) > d.index_topk) {
            any_sparse = true;
            break;
          }
        }
      }
      if (any_sparse) {
        idx_q =
            b.Reshape(b.MatMul(w(kIdxQ), q_resid), Shape({d.index_dim, d.index_heads, rows, 1}));
        idx_w = b.Scale(b.MatMul(w(kIdxWeights), in_stream),
                        1.0F / std::sqrt(static_cast<float>(d.index_dim * d.index_heads)));
      }
    }
  }

  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    const auto slice = [&](ir::TensorId t, std::uint64_t width) {
      const auto nb = b.tensor(t).nb;
      const format::Shape shape = Shape({width, seg.rows});
      return b.View(t, shape, ViewStrides(nb[0], nb[1], 0, shape),
                    std::uint64_t{seg.first_row} * nb[1]);
    };
    const ir::TensorId store = f.step.StoreCells(s, cells);
    EmitKvCacheStore(b, f.State(s, 0), slice(k_rows, k_width), store, kv_enc);
    EmitKvCacheStore(b, f.State(s, 1), slice(v_rows, v_width), store, kv_enc);
    if (!f.stream_needed) continue;

    const float scale = AttentionScale(d) * SegmentTemperature(d, seg);
    const ir::AttnParams attn_params{.scale = scale, .accumulate = ir::Accumulate::kF32};
    const std::uint64_t read = f.step.ReadCells(s, cells);
    auto mask = f.step.Mask(s, cells, 0);
    if (!mask) return std::unexpected(mask.error());

    b.SetOwner(static_cast<std::uint8_t>(s));
    ir::TensorId attn_mask = *mask;
    if (d.indexer && (read > d.index_topk || !d.index_select_tail)) {
      auto sparse = EmitIndexerSparseMask(f, d, s, read, *mask, idx_q, idx_w);
      if (!sparse) return std::unexpected(sparse.error());
      attn_mask = *sparse;
      // Non-latent MLA attention requires 32-row padded masks for rows >= 1024
      // (CommonAttention's mask pre-pass reads whole query tiles).
      if (seg.rows >= 1024) {
        const std::uint64_t padded_rows =
            ((std::uint64_t{seg.rows} + kMaskRowAlign - 1ULL) / kMaskRowAlign) * kMaskRowAlign;
        const ir::TensorDesc cm_d = Desc(b, *mask);
        const std::uint64_t cur_rows = b.tensor(attn_mask).ne(1);
        if (cur_rows < padded_rows && cm_d.ne(1) >= padded_rows &&
            cm_d.ne(0) == b.tensor(attn_mask).ne(0)) {
          const std::uint64_t pad_rows = padded_rows - cur_rows;
          const format::Shape pad_sh = Shape({cm_d.ne(0), pad_rows});
          const ir::TensorId pad_view = b.View(
              *mask, pad_sh, ViewStrides(cm_d.nb[0], cm_d.nb[1], 0, pad_sh), cur_rows * cm_d.nb[1]);
          attn_mask = b.Concat(attn_mask, pad_view, 1);
        }
      }
    }
    const ir::TensorId queries = EmitSegmentQueries(b, q, qk_dim, d.heads, seg, false, true);
    const bool direct_fp8_vec = kv_enc == format::Encoding::kF8E4M3 && seg.rows == 1 &&
                                qk_dim == d.v_dim &&
                                (qk_dim == 64 || qk_dim == 128 || qk_dim == 256 || qk_dim == 512);
    const bool decode_f16 = kv_enc == format::Encoding::kF8E4M3 && !direct_fp8_vec;
    const ir::TensorId keys =
        EmitKvCacheView(b, f.State(s, 0), qk_dim, d.heads, read, false, 0, decode_f16);
    const ir::TensorId values =
        EmitKvCacheView(b, f.State(s, 1), d.v_dim, d.heads, read, false, 0, decode_f16);
    outputs.push_back(EmitSegmentAttention(b, queries, keys, values, attn_mask, {}, attn_params,
                                           d.v_dim, d.heads, seg.rows));
    b.SetJoined();
  }

  // 4. Output projection
  if (!f.stream_needed) return FragmentOut{.stream = x};
  ir::TensorId out = JoinSegmentOutputs(b, outputs);
  ir::TensorId projected = b.MatMul(w(kOutput), out);
  if (d.placement == "sandwich") {
    projected = b.Mul(b.RmsNorm(projected, d.eps), parameters.Norm(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    projected = b.Add(projected, x);
  }
  return FragmentOut{.stream = projected};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t w = d.width;
  const std::uint64_t qk_dim = d.qk_dim();
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("mla reference: stream or state shape mismatch");
  }

  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNorm, kPostNorm, kQaNorm, kKvANorm}) {
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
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

  // 1. Query
  std::vector<double> q_raw;
  std::vector<double> q_resid_ref;
  if (d.q_lora_rank > 0) {
    q_resid_ref = Product(weight(kQa), w, d.q_lora_rank, in_stream);
    RmsRows(q_resid_ref, d.q_lora_rank, d.eps, weight(kQaNorm));
    q_raw = Product(weight(kQb), d.q_lora_rank, d.heads * qk_dim, q_resid_ref);
  } else {
    q_raw = Product(weight(kQ), w, d.heads * qk_dim, in_stream);
  }

  std::vector<std::vector<std::uint8_t>> idx_visible;
  if (d.indexer) {
    RunIndexerReference(io, d, in_stream, q_resid_ref, weight(kIdxQ), weight(kIdxK),
                        weight(kIdxKNorm), weight(kIdxKNormBias), weight(kIdxWeights),
                        weight(kIdxGate), weight(kIdxApe), idx_visible);
  }

  // 2. Key/Value
  const std::vector<double> kva = Product(weight(kKvA), w, d.kv_a_width, in_stream);
  std::vector<double> c_kv(d.kv_lora_rank * rows);
  std::vector<double> k_r_all(d.qk_rope_dim * rows);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < d.kv_lora_rank; ++i) {
      c_kv[(r * d.kv_lora_rank) + i] = kva[(r * d.kv_a_width) + i];
    }
    for (std::uint64_t i = 0; i < d.qk_rope_dim; ++i) {
      k_r_all[(r * d.qk_rope_dim) + i] = kva[(r * d.kv_a_width) + d.kv_lora_rank + i];
    }
  }
  RmsRows(c_kv, d.kv_lora_rank, d.eps, weight(kKvANorm));

  const ir::RopeParams rope_params = MakeRopeParams(d);

  if (IsLatentCache(d)) {
    const std::uint64_t kd = d.kv_lora_rank + d.qk_rope_dim;
    const std::uint64_t vd = d.kv_lora_rank;
    std::vector<float> synth_kb;
    std::vector<float> synth_vb;
    if (!d.split_kv_b) {
      const std::span<const float> w_kvb = weight(kKvB);
      synth_kb.resize(d.heads * d.kv_lora_rank * d.qk_nope_dim);
      synth_vb.resize(d.heads * d.v_dim * d.kv_lora_rank);
      const std::uint64_t kv_dim = d.qk_nope_dim + d.v_dim;
      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const float* kvb_h = &w_kvb[h * kv_dim * d.kv_lora_rank];
        float* kb_h = &synth_kb[h * d.kv_lora_rank * d.qk_nope_dim];
        for (std::uint64_t k_idx = 0; k_idx < d.qk_nope_dim; ++k_idx) {
          for (std::uint64_t j = 0; j < d.kv_lora_rank; ++j) {
            kb_h[(j * d.qk_nope_dim) + k_idx] = kvb_h[(k_idx * d.kv_lora_rank) + j];
          }
        }
        std::copy_n(kvb_h + (d.qk_nope_dim * d.kv_lora_rank), d.v_dim * d.kv_lora_rank,
                    &synth_vb[h * d.v_dim * d.kv_lora_rank]);
      }
    }
    const std::span<const float> w_kb =
        d.split_kv_b ? weight(kKB) : std::span<const float>(synth_kb);
    const std::span<const float> w_vb =
        d.split_kv_b ? weight(kVB) : std::span<const float>(synth_vb);

    std::vector<double> q_lat(rows * d.heads * kd, 0.0);
    std::vector<double> k_lat(rows * kd, 0.0);

    std::uint64_t cur_row = 0;
    for (const RefSegment& seg : io.segments) {
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const auto pos = static_cast<std::int64_t>(seg.past + t);

        std::vector<double> k_r_token(d.qk_rope_dim);
        if (d.qk_rope_dim > 0) {
          std::copy_n(&k_r_all[r * d.qk_rope_dim], d.qk_rope_dim, k_r_token.begin());
          if (!d.nope) {
            RotateHeads(std::span(k_r_token), 1, d.qk_rope_dim, rope_params, pos);
          }
        }

        std::copy_n(&c_kv[r * d.kv_lora_rank], d.kv_lora_rank, &k_lat[r * kd]);
        if (d.qk_rope_dim > 0) {
          std::copy_n(k_r_token.begin(), d.qk_rope_dim, &k_lat[(r * kd) + d.kv_lora_rank]);
        }

        for (std::uint64_t h = 0; h < d.heads; ++h) {
          const double* q_nope_src = &q_raw[(r * d.heads * qk_dim) + (h * qk_dim)];
          double* q_dst = &q_lat[(r * d.heads * kd) + (h * kd)];
          const float* kb_h = &w_kb[h * (d.kv_lora_rank * d.qk_nope_dim)];
          for (std::uint64_t j = 0; j < d.kv_lora_rank; ++j) {
            const float* kb_row = &kb_h[j * d.qk_nope_dim];
            double s = 0.0;
            for (std::uint64_t k_idx = 0; k_idx < d.qk_nope_dim; ++k_idx) {
              s += static_cast<double>(kb_row[k_idx]) * q_nope_src[k_idx];
            }
            q_dst[j] = s;
          }
          if (d.qk_rope_dim > 0) {
            std::vector<double> q_rope_token(d.qk_rope_dim);
            std::copy_n(q_nope_src + d.qk_nope_dim, d.qk_rope_dim, q_rope_token.begin());
            if (!d.nope) {
              RotateHeads(std::span(q_rope_token), 1, d.qk_rope_dim, rope_params, pos);
            }
            std::copy_n(q_rope_token.begin(), d.qk_rope_dim, q_dst + d.kv_lora_rank);
          }
        }
      }
      cur_row += seg.rows;
    }

    const auto kv_enc = KvEncodingOf(d.kv_encoding);
    std::vector<double> attended(rows * d.heads * vd, 0.0);
    cur_row = 0;
    for (std::size_t si = 0; si < io.segments.size(); ++si) {
      const RefSegment& seg = io.segments[si];
      auto& k_cache = io.state[si].at(0);
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const std::uint64_t cell = seg.past + t;
        if (kv_enc == format::Encoding::kF8E4M3) {
          // Split-precision FP8 latent cell: per-128-ch scaled E4M3 c_kv + exact F16 k_rope.
          for (std::uint64_t blk = 0; blk < d.kv_lora_rank / 128; ++blk) {
            double amax = 0.0;
            for (std::uint64_t i = 0; i < 128; ++i) {
              amax = std::max(amax, std::abs(k_lat[(r * kd) + (blk * 128) + i]));
            }
            const double scale = amax / 448.0;
            const double inv_scale = amax > 0.0 ? (448.0 / amax) : 0.0;
            for (std::uint64_t i = 0; i < 128; ++i) {
              const double v = k_lat[(r * kd) + (blk * 128) + i];
              k_cache[(cell * kd) + (blk * 128) + i] = RoundF8E4M3(v * inv_scale) * scale;
            }
          }
          for (std::uint64_t i = 0; i < d.qk_rope_dim; ++i) {
            k_cache[(cell * kd) + d.kv_lora_rank + i] =
                Stored(format::Encoding::kF16, k_lat[(r * kd) + d.kv_lora_rank + i]);
          }
        } else {
          auto sk = StoreKvCacheRow(k_cache, cell, k_lat, r, 1, kd, kv_enc, io.store_row);
          if (!sk) return std::unexpected(sk.error());
        }
      }

      const double score_scale = AttentionScoreScale(d);
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const std::uint64_t read_cells = seg.past + t + 1;
        std::vector<std::uint8_t> visible =
            d.indexer ? idx_visible[r] : std::vector<std::uint8_t>(read_cells, 1);
        std::span<const double> q_row(q_lat.data() + (r * d.heads * kd), d.heads * kd);
        std::span<double> out_row(attended.data() + (r * d.heads * vd), d.heads * vd);
        std::vector<double> v_cache_view(read_cells * vd);
        for (std::uint64_t c = 0; c < read_cells; ++c) {
          std::copy_n(&k_cache[c * kd], vd, &v_cache_view[c * vd]);
        }
        AttendCacheRow(q_row, k_cache, v_cache_view, read_cells, visible, d.heads, 1, kd, vd, 1.0,
                       score_scale * QueryTemperature(d, seg.past + t), 0.0, {}, out_row);
      }
      cur_row += seg.rows;
    }

    std::vector<double> v_flat(rows * d.heads * d.v_dim, 0.0);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const double* att_h = &attended[(r * d.heads * vd) + (h * vd)];
        double* v_dst = &v_flat[(r * d.heads * d.v_dim) + (h * d.v_dim)];
        const float* vb_h = &w_vb[h * (d.v_dim * d.kv_lora_rank)];
        for (std::uint64_t m = 0; m < d.v_dim; ++m) {
          const float* vb_row = &vb_h[m * d.kv_lora_rank];
          double s = 0.0;
          for (std::uint64_t j = 0; j < d.kv_lora_rank; ++j) {
            s += static_cast<double>(vb_row[j]) * att_h[j];
          }
          v_dst[m] = s;
        }
      }
    }

    std::vector<double> projected = Product(weight(kOutput), d.heads * d.v_dim, w, v_flat);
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

  std::vector<float> synth_kvb;
  if (d.split_kv_b) {
    const std::span<const float> w_kb = weight(kKB);
    const std::span<const float> w_vb = weight(kVB);
    const std::uint64_t kv_dim = d.qk_nope_dim + d.v_dim;
    synth_kvb.resize(d.heads * kv_dim * d.kv_lora_rank);
    for (std::uint64_t h = 0; h < d.heads; ++h) {
      float* kvb_h = &synth_kvb[h * kv_dim * d.kv_lora_rank];
      const float* kb_h = &w_kb[h * d.kv_lora_rank * d.qk_nope_dim];
      for (std::uint64_t k_idx = 0; k_idx < d.qk_nope_dim; ++k_idx) {
        for (std::uint64_t j = 0; j < d.kv_lora_rank; ++j) {
          kvb_h[(k_idx * d.kv_lora_rank) + j] = kb_h[(j * d.qk_nope_dim) + k_idx];
        }
      }
      std::copy_n(&w_vb[h * d.v_dim * d.kv_lora_rank], d.v_dim * d.kv_lora_rank,
                  kvb_h + (d.qk_nope_dim * d.kv_lora_rank));
    }
  }
  const std::span<const float> w_kvb =
      d.split_kv_b ? std::span<const float>(synth_kvb) : weight(kKvB);
  const std::vector<double> kv_b =
      Product(w_kvb, d.kv_lora_rank, d.heads * (d.qk_nope_dim + d.v_dim), c_kv);

  std::vector<double> q(rows * d.heads * qk_dim);
  std::vector<double> k(rows * d.heads * qk_dim);
  std::vector<double> v(rows * d.heads * d.v_dim);

  std::uint64_t cur_row = 0;
  for (const RefSegment& seg : io.segments) {
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const auto pos = static_cast<std::int64_t>(seg.past + t);

      std::vector<double> k_r_token(d.qk_rope_dim);
      if (d.qk_rope_dim > 0) {
        std::copy_n(&k_r_all[r * d.qk_rope_dim], d.qk_rope_dim, k_r_token.begin());
        if (!d.nope) {
          RotateHeads(std::span(k_r_token), 1, d.qk_rope_dim, rope_params, pos);
        }
      }

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const double* q_src = &q_raw[(r * d.heads * qk_dim) + (h * qk_dim)];
        double* q_dst = &q[(r * d.heads * qk_dim) + (h * qk_dim)];
        std::copy_n(q_src, d.qk_nope_dim, q_dst);
        if (d.qk_rope_dim > 0) {
          std::vector<double> q_rope_token(d.qk_rope_dim);
          std::copy_n(q_src + d.qk_nope_dim, d.qk_rope_dim, q_rope_token.begin());
          if (!d.nope) {
            RotateHeads(std::span(q_rope_token), 1, d.qk_rope_dim, rope_params, pos);
          }
          std::copy_n(q_rope_token.begin(), d.qk_rope_dim, q_dst + d.qk_nope_dim);
        }

        const std::uint64_t kv_dim = d.qk_nope_dim + d.v_dim;
        const double* kv_src = &kv_b[(r * d.heads * kv_dim) + (h * kv_dim)];
        double* k_dst = &k[(r * d.heads * qk_dim) + (h * qk_dim)];
        double* v_dst = &v[(r * d.heads * d.v_dim) + (h * d.v_dim)];
        std::copy_n(kv_src, d.qk_nope_dim, k_dst);
        if (d.qk_rope_dim > 0) {
          std::copy_n(k_r_token.begin(), d.qk_rope_dim, k_dst + d.qk_nope_dim);
        }
        std::copy_n(kv_src + d.qk_nope_dim, d.v_dim, v_dst);
      }
    }
    cur_row += seg.rows;
  }

  const auto kv_enc = KvEncodingOf(d.kv_encoding);
  std::vector<double> attended(rows * d.heads * d.v_dim, 0.0);
  cur_row = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& k_cache = io.state[si].at(0);
    auto& v_cache = io.state[si].at(1);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t cell = seg.past + t;
      auto sk = StoreKvCacheRow(k_cache, cell, k, r, d.heads, qk_dim, kv_enc, io.store_row);
      if (!sk) return std::unexpected(sk.error());
      auto sv = StoreKvCacheRow(v_cache, cell, v, r, d.heads, d.v_dim, kv_enc, io.store_row);
      if (!sv) return std::unexpected(sv.error());
    }

    const double score_scale = AttentionScoreScale(d);
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::uint64_t read_cells = seg.past + t + 1;
      std::vector<std::uint8_t> visible =
          d.indexer ? idx_visible[r] : std::vector<std::uint8_t>(read_cells, 1);
      std::span<const double> q_row(q.data() + (r * d.heads * qk_dim), d.heads * qk_dim);
      std::span<double> out_row(attended.data() + (r * d.heads * d.v_dim), d.heads * d.v_dim);
      AttendCacheRow(q_row, k_cache, v_cache, read_cells, visible, d.heads, d.heads, qk_dim,
                     d.v_dim, 1.0, score_scale * QueryTemperature(d, seg.past + t), 0.0, {},
                     out_row);
    }
    cur_row += seg.rows;
  }

  std::vector<double> projected = Product(weight(kOutput), d.heads * d.v_dim, w, attended);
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

// ShapeParameters' geometry (ComponentDef::shape_geometry):
// - word 0: temperature length (0: no position-dependent query scale).
// - word 1: indexer kpool ratio (0: no indexer).
// - word 2: low 32 bits = index_topk, bit 32 = index_select_tail.
ShapeGeometry ShapeGeometryOf(const Instance& instance) {
  const Dims d = DimsOf(instance);
  ShapeGeometry g{};
  if (TemperatureScaled(d)) g[0] = d.attn_temp_length;
  if (d.indexer) {
    g[1] = d.index_kpool;
    g[2] = d.index_topk | (d.index_select_tail ? (1ULL << 32) : 0ULL);
  }
  return g;
}

// The query temperature is baked into the graph (ScaleQueryRows), so a
// segment's graph is keyed by its rows' temperature bucket: the bucket when
// every row shares it (changing once the last row reaches the next bucket),
// otherwise the segment's start (each crossing its own graph).
void ShapeParameters(const ShapeGeometry& g, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t read_align, model::ShapeParameterSink& out) {
  const std::uint64_t length = g[0];
  if (length != 0) {
    if (rows == 0) {
      out.push_back(model::ShapeParameterFact{.value = 0});
    } else {
      const std::uint64_t first = std::uint64_t{past} / length;
      const std::uint64_t last = (std::uint64_t{past} + rows - 1) / length;
      if (first == last) {
        out.push_back(model::ShapeParameterFact{.value = first << 1U,
                                                .next = ((first + 1) * length) - (rows - 1)});
      } else {
        out.push_back(model::ShapeParameterFact{.value = (std::uint64_t{past} << 1U) | 1ULL,
                                                .next = std::uint64_t{past} + 1ULL});
      }
    }
  }
  const auto ratio = static_cast<std::uint32_t>(g[1]);
  if (ratio != 0) {
    out.push_back(CompressorBlockParameter(rows, past, ratio, /*overlap=*/false));
    const std::uint32_t cell_pad = CompressedReadCellPad(IndexCellPad(), read_align, ratio);
    auto read = CompressedReadParameter(std::uint64_t{past} + rows, ratio, cell_pad);
    if (read.next) *read.next -= rows;
    out.push_back(read);
    const std::uint64_t topk = g[2] & 0xFFFFFFFFULL;
    const bool select_tail = (g[2] >> 32) != 0;
    if (select_tail) {
      const std::uint64_t align = std::max<std::uint64_t>(read_align, 1U);
      const std::uint64_t end = std::uint64_t{past} + rows;
      const std::uint64_t padded = ((end + align - 1) / align) * align;
      const bool sparse = padded > topk;
      model::ShapeParameterFact fact{.value = sparse ? 1U : 0U};
      if (!sparse) {
        const std::uint64_t cutoff_end = ((topk / align) * align) + 1;
        if (cutoff_end > rows) fact.next = cutoff_end - rows;
      }
      out.push_back(fact);
      // Emit may split dense prefix rows [0, topk - past) out of a sparse
      // select_tail prefill when at least kMinDensePrefixRows rows are dense
      // and at least one suffix row remains (rows > topk - past, which implies
      // end = past + rows > topk and therefore padded > topk / sparse).
      model::ShapeParameterFact split_dense{.value = 0};
      if (past < topk) {
        const std::uint64_t remaining = topk - past;
        if (remaining >= kMinDensePrefixRows) {
          if (rows > remaining) {
            split_dense.value = remaining;
            split_dense.next = std::uint64_t{past} + 1;
          } else if (rows > kMinDensePrefixRows) {
            split_dense.next = topk - rows + 1;
          }
        }
      }
      out.push_back(split_dense);
    }
  }
}

}  // namespace

const ComponentDef& AttentionMla() {
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"q"},     std::string_view{"q_a"},         std::string_view{"q_b"},
      std::string_view{"kv_a"},  std::string_view{"kv_b"},        std::string_view{"k_b"},
      std::string_view{"v_b"},   std::string_view{"output"},      std::string_view{"idx_q"},
      std::string_view{"idx_k"}, std::string_view{"idx_weights"}, std::string_view{"idx_gate"}};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kTrellisEncoding},
  };
  static const ComponentDef def{
      .kind = "attention.mla",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 5,
      .splits = kSplits,
      .masks = Masks,
      .emit = Emit,
      .reference = Reference,
      .shape_parameters = ShapeParameters,
      .shape_geometry = ShapeGeometryOf,
      .shape_parameter_intervals = true,
  };
  return def;
}

}  // namespace llmp::components::defs
