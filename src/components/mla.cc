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
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/check.h"
#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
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
constexpr std::array<std::string_view, 2> kKvEncodings{"f16", "q8_0"};
constexpr std::array<std::string_view, 2> kRollbacks{"truncate", "snapshot"};
constexpr std::array<std::string_view, 3> kCacheStrategies{"auto", "latent", "expanded"};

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
    // which is plain 1/sqrt(qk_dim); the RoPE magnitude it cancels is
    // unchanged. Mistral 4's own arithmetic (its transformers contribution
    // sets scaling = qk_head_dim ** -0.5; params.json yarn apply_scale false);
    // DeepSeek's folds it.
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
};

constexpr std::array kRoles{
    WeightRole{.name = "q"},
    WeightRole{.name = "q_a"},
    WeightRole{.name = "q_a_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "q_b"},
    WeightRole{.name = "kv_a"},
    WeightRole{.name = "kv_a_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "kv_b"},
    WeightRole{.name = "output"},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm", .encodings = kNormEncodings, .derived = kZeroCenteredNorm},
    WeightRole{.name = "k_b"},
    WeightRole{.name = "v_b"},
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
  };
}

bool IsLatentCache(const Dims& d) {
  if (d.cache == "latent") return true;
  if (d.cache == "expanded") return false;
  return d.split_kv_b;
}

float AttentionScale(const Dims& d) {
  float scale = 1.0F / std::sqrt(static_cast<float>(d.qk_dim()));
  if (!d.plain_softmax && d.yarn_log_multiplier > 0.0F && d.rope_factor > 1.0F) {
    const float mscale = 0.1F * d.yarn_log_multiplier * std::log(d.rope_factor) + 1.0F;
    scale *= (mscale * mscale);
  }
  return scale;
}

double AttentionScoreScale(const Dims& d) {
  double scale = 1.0 / std::sqrt(static_cast<double>(d.qk_dim()));
  if (!d.plain_softmax && d.yarn_log_multiplier > 0.0F && d.rope_factor > 1.0F) {
    const double mscale = 0.1 * static_cast<double>(d.yarn_log_multiplier) *
                              std::log(static_cast<double>(d.rope_factor)) +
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
  const double bucket = static_cast<double>(pos / d.attn_temp_length);
  return static_cast<float>(1.0 + static_cast<double>(d.attn_temp_scale) * std::log1p(bucket));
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
      .inverse_attn_scale = d.yarn_log_multiplier > 0.0F,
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
  if (const std::uint64_t used = d.kv_lora_rank + d.qk_rope_dim;
      d.kv_a_width != used && d.kv_a_width != (used + 127) / 128 * 128) {
    return std::unexpected(
        "attention.mla kv_a_width is neither kv_lora_rank + qk_rope_dim nor that padded to 128");
  }
  const auto enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
  if (IsLatentCache(d)) {
    const auto k_cells = model::CellBytes(enc, d.kv_lora_rank + d.qk_rope_dim);
    const auto v_cells = model::CellBytes(enc, d.kv_lora_rank);
    if (!k_cells || !v_cells) {
      return std::unexpected("attention.mla: invalid KV cache geometry for latent cache");
    }
    // A latent-cache step with Q8_0 cells fails planning (F5, GLM-4.7-Flash:
    // the planner refuses a convert node that casts a dense tensor to a dense
    // encoding), so it is refused here, at configuration, instead.
    if (enc == format::Encoding::kQ8_0) {
      return std::unexpected(
          "attention.mla: quantized KV (kv_encoding q8_0) is not implemented for the latent "
          "cache; use f16");
    }
  } else {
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
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  const auto enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
  const auto rollback =
      d.rollback == "snapshot" ? model::Rollback::kSnapshot : model::Rollback::kTruncate;
  if (IsLatentCache(d)) {
    const auto k_cells = model::CellBytes(enc, d.kv_lora_rank + d.qk_rope_dim);
    base::Check(k_cells.has_value(), "validated mla latent cell geometry");
    return {
        .tensors =
            {
                model::StateTensorContract{
                    .name = "k",
                    .kind = model::StateKind::kKv,
                    .encoding = enc,
                    .cell_bytes = *k_cells,
                    .cells = model::CellRule::kPerPosition,
                    .rollback = rollback,
                    .replayable = d.replayable,
                },
            },
    };
  }
  const auto k_cells = model::CellBytes(enc, d.heads * d.qk_dim());
  const auto v_cells = model::CellBytes(enc, d.heads * d.v_dim);
  base::Check(k_cells.has_value() && v_cells.has_value(), "validated mla expanded cell geometry");
  return {
      .tensors =
          {
              model::StateTensorContract{
                  .name = "k",
                  .kind = model::StateKind::kKv,
                  .encoding = enc,
                  .cell_bytes = *k_cells,
                  .cells = model::CellRule::kPerPosition,
                  .rollback = rollback,
                  .replayable = d.replayable,
              },
              model::StateTensorContract{
                  .name = "v",
                  .kind = model::StateKind::kKv,
                  .encoding = enc,
                  .cell_bytes = *v_cells,
                  .cells = model::CellRule::kPerPosition,
                  .rollback = rollback,
                  .replayable = d.replayable,
              },
          },
  };
}

std::vector<MaskUse> Masks(const Instance& /*in*/) { return {{.tensor = 0, .window = 0}}; }

CellKey CellsOf(const Fragment& f, std::size_t tensor) {
  return {.capacity = f.b.tensor(f.State(0, tensor)).ne(1), .ring = false, .frozen = false};
}

constexpr std::array kHeadRoles{
    RoleSplit{.role = kQ, .dim = 1},         RoleSplit{.role = kQa, .dim = 0xFF},
    RoleSplit{.role = kQaNorm, .dim = 0xFF}, RoleSplit{.role = kQb, .dim = 1},
    RoleSplit{.role = kKvA, .dim = 0xFF},    RoleSplit{.role = kKvANorm, .dim = 0xFF},
    RoleSplit{.role = kKvB, .dim = 1},       RoleSplit{.role = kOutput, .dim = 0},
    RoleSplit{.role = kNorm, .dim = 0xFF},   RoleSplit{.role = kPostNorm, .dim = 0xFF},
    RoleSplit{.role = kKB, .dim = 2},        RoleSplit{.role = kVB, .dim = 2},
};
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
                                         .weights = kHeadRoles,
                                         .state = {}}};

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
        const ir::TensorId kb_t = b.View(kvb, Shape({d.kv_lora_rank, d.qk_nope_dim, d.heads, 1}),
                                         {unit, row_bytes, head_bytes, total_bytes}, 0);
        w_kb = b.Cont(b.Permute(kb_t, {1, 0, 2, 3}));
        const ir::TensorId vb_view =
            b.View(kvb, Shape({d.kv_lora_rank, d.v_dim, d.heads, 1}),
                   {unit, row_bytes, head_bytes, total_bytes}, d.qk_nope_dim * row_bytes);
        w_vb = vb_view;
      }
    }

    // 1. Query projection
    ir::TensorId q_lat{};
    if (f.stream_needed) {
      ir::TensorId q_raw{};
      if (d.q_lora_rank > 0) {
        const ir::TensorId q_lat_in =
            b.Mul(b.RmsNorm(b.MatMul(w(kQa), in_stream), d.eps), parameters.Norm(kQaNorm));
        q_raw = b.MatMul(w(kQb), q_lat_in);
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
        ir::TensorId q_rot = q_rope;
        if (!d.nope) {
          q_rot = b.Rope(q_rope, f.step.Positions(), {}, MakeRopeParams(d));
        }
        const ir::TensorId q_nope_3d = b.Cont(b.Permute(q_nope, {0, 2, 1, 3}));
        const ir::TensorId q_abs = b.MatMul(w_kb, q_nope_3d);
        const ir::TensorId q_rope_3d = b.Cont(b.Permute(q_rot, {0, 2, 1, 3}));
        const ir::TensorId q_lat_3d = b.Concat(q_abs, q_rope_3d, 0);
        q_lat = b.Cont(b.Permute(q_lat_3d, {0, 2, 1, 3}));
      } else {
        const ir::TensorId q_nope = b.Reshape(q_raw, Shape({d.qk_nope_dim, d.heads, rows, 1}));
        const ir::TensorId q_nope_3d = b.Cont(b.Permute(q_nope, {0, 2, 1, 3}));
        const ir::TensorId q_abs = b.MatMul(w_kb, q_nope_3d);
        q_lat = b.Cont(b.Permute(q_abs, {0, 2, 1, 3}));
      }
      // The query temperature scales the whole query; W_kb's absorption is
      // linear, so scaling the latent query is the same product.
      q_lat = ScaleQueryRows(b, d, f.step, q_lat);
    }

    // 2. Key/Value projection
    const ir::TensorId kva = b.MatMul(w(kKvA), in_stream);
    const std::uint64_t el = 4;
    const std::uint64_t kva_stride = d.kv_a_width * el;
    const ir::TensorId c_kv =
        b.Cont(b.View(kva, Shape({d.kv_lora_rank, rows}), {el, kva_stride}, 0));
    const ir::TensorId c_norm = b.Mul(b.RmsNorm(c_kv, d.eps), parameters.Norm(kKvANorm));

    ir::TensorId k_rows{};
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

    // 3. KV Cache Store and Attention per segment
    const std::uint64_t kd = d.kv_lora_rank + d.qk_rope_dim;
    const std::uint64_t vd = d.kv_lora_rank;
    const CellKey cells = CellsOf(f, 0);
    const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;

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
      EmitKvCacheStore(b, f.State(s, 0), slice(k_rows, kd), store, kv_enc);
      if (!f.stream_needed) continue;

      const float scale = AttentionScale(d) * SegmentTemperature(d, seg);
      const ir::AttnParams attn_params{.scale = scale, .accumulate = ir::Accumulate::kF32};
      const std::uint64_t read = f.step.ReadCells(s, cells);
      auto mask = f.step.Mask(s, cells, 0);
      if (!mask) return std::unexpected(mask.error());

      b.SetOwner(static_cast<std::uint8_t>(s));
      const ir::TensorId queries = EmitSegmentQueries(b, q_lat, kd, d.heads, seg, false, true);
      const ir::TensorId keys = EmitKvCacheView(b, f.State(s, 0), kd, 1, read);
      const auto cache_desc = b.tensor(f.State(s, 0));
      const auto cell_bytes_opt = model::CellBytes(kv_enc, kd);
      base::Check(cell_bytes_opt.has_value(), "cell bytes validated in Shapes");
      const std::uint64_t cell_stride = *cell_bytes_opt;
      const std::uint64_t unit = ir::UnitBytes(cache_desc.format);
      const std::uint64_t per = ir::UnitElements(cache_desc.format);
      const std::uint64_t head_stride = unit * (vd / per);
      const std::array<std::uint64_t, format::kMaxDims> v_nb{
          unit,
          head_stride,
          cell_stride,
          cell_stride * read,
      };
      const format::Shape v_shape = Shape({vd, 1, read, 1});
      const ir::TensorId values = b.Permute(b.View(f.State(s, 0), v_shape, v_nb, 0), {0, 2, 1, 3});
      outputs.push_back(EmitSegmentAttention(b, queries, keys, values, *mask, {}, attn_params, vd,
                                             d.heads, seg.rows));
      b.SetJoined();
    }

    // 4. Output projection
    if (!f.stream_needed) return FragmentOut{.stream = x};
    const ir::TensorId out = JoinSegmentOutputs(b, outputs);
    const ir::TensorId out_4d = b.Reshape(out, Shape({vd, d.heads, rows, 1}));
    const ir::TensorId out_perm = b.Cont(b.Permute(out_4d, {0, 2, 1, 3}));
    const ir::TensorId v_out = b.MatMul(w_vb, out_perm);
    const ir::TensorId v_out_perm = b.Cont(b.Permute(v_out, {0, 2, 1, 3}));
    const ir::TensorId v_flat = b.Reshape(v_out_perm, Shape({d.v_dim * d.heads, rows}));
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
  if (f.stream_needed) {
    ir::TensorId q_raw{};
    if (d.q_lora_rank > 0) {
      const ir::TensorId q_lat =
          b.Mul(b.RmsNorm(b.MatMul(w(kQa), in_stream), d.eps), parameters.Norm(kQaNorm));
      q_raw = b.MatMul(w(kQb), q_lat);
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
  const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;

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
    const ir::TensorId queries = EmitSegmentQueries(b, q, qk_dim, d.heads, seg, false, true);
    const ir::TensorId keys = EmitKvCacheView(b, f.State(s, 0), qk_dim, d.heads, read);
    const ir::TensorId values = EmitKvCacheView(b, f.State(s, 1), d.v_dim, d.heads, read);
    outputs.push_back(EmitSegmentAttention(b, queries, keys, values, *mask, {}, attn_params,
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
  if (d.q_lora_rank > 0) {
    std::vector<double> q_lat = Product(weight(kQa), w, d.q_lora_rank, in_stream);
    RmsRows(q_lat, d.q_lora_rank, d.eps, weight(kQaNorm));
    q_raw = Product(weight(kQb), d.q_lora_rank, d.heads * qk_dim, q_lat);
  } else {
    q_raw = Product(weight(kQ), w, d.heads * qk_dim, in_stream);
  }

  // 2. Key/Value
  const std::vector<double> kva = Product(weight(kKvA), w, d.kv_a_width, in_stream);
  std::vector<double> c_kv(d.kv_lora_rank * rows);
  std::vector<double> k_r_all(d.qk_rope_dim * rows);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < d.kv_lora_rank; ++i) {
      c_kv[r * d.kv_lora_rank + i] = kva[r * d.kv_a_width + i];
    }
    for (std::uint64_t i = 0; i < d.qk_rope_dim; ++i) {
      k_r_all[r * d.qk_rope_dim + i] = kva[r * d.kv_a_width + d.kv_lora_rank + i];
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
            kb_h[j * d.qk_nope_dim + k_idx] = kvb_h[k_idx * d.kv_lora_rank + j];
          }
        }
        std::copy_n(kvb_h + d.qk_nope_dim * d.kv_lora_rank, d.v_dim * d.kv_lora_rank,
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
    for (std::size_t si = 0; si < io.segments.size(); ++si) {
      const RefSegment& seg = io.segments[si];
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const std::int64_t pos = static_cast<std::int64_t>(seg.past + t);

        std::vector<double> k_r_token(d.qk_rope_dim);
        if (d.qk_rope_dim > 0) {
          std::copy_n(&k_r_all[r * d.qk_rope_dim], d.qk_rope_dim, k_r_token.begin());
          if (!d.nope) {
            RotateHeads(std::span(k_r_token), 1, d.qk_rope_dim, rope_params, pos);
          }
        }

        std::copy_n(&c_kv[r * d.kv_lora_rank], d.kv_lora_rank, &k_lat[r * kd]);
        if (d.qk_rope_dim > 0) {
          std::copy_n(k_r_token.begin(), d.qk_rope_dim, &k_lat[r * kd + d.kv_lora_rank]);
        }

        for (std::uint64_t h = 0; h < d.heads; ++h) {
          const double* q_nope_src = &q_raw[r * d.heads * qk_dim + h * qk_dim];
          double* q_dst = &q_lat[r * d.heads * kd + h * kd];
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

    const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
    std::vector<double> attended(rows * d.heads * vd, 0.0);
    cur_row = 0;
    for (std::size_t si = 0; si < io.segments.size(); ++si) {
      const RefSegment& seg = io.segments[si];
      auto& k_cache = io.state[si].at(0);
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const std::uint64_t cell = seg.past + t;
        auto sk = StoreKvCacheRow(k_cache, cell, k_lat, r, 1, kd, kv_enc, io.store_row);
        if (!sk) return std::unexpected(sk.error());
      }

      const double score_scale = AttentionScoreScale(d);
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        const std::uint64_t r = cur_row + t;
        const std::uint64_t read_cells = seg.past + t + 1;
        std::vector<std::uint8_t> visible(read_cells, 1);
        std::span<const double> q_row(q_lat.data() + r * d.heads * kd, d.heads * kd);
        std::span<double> out_row(attended.data() + r * d.heads * vd, d.heads * vd);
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
        const double* att_h = &attended[r * d.heads * vd + h * vd];
        double* v_dst = &v_flat[r * d.heads * d.v_dim + h * d.v_dim];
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
          kvb_h[k_idx * d.kv_lora_rank + j] = kb_h[j * d.qk_nope_dim + k_idx];
        }
      }
      std::copy_n(&w_vb[h * d.v_dim * d.kv_lora_rank], d.v_dim * d.kv_lora_rank,
                  kvb_h + d.qk_nope_dim * d.kv_lora_rank);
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
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = cur_row + t;
      const std::int64_t pos = static_cast<std::int64_t>(seg.past + t);

      std::vector<double> k_r_token(d.qk_rope_dim);
      if (d.qk_rope_dim > 0) {
        std::copy_n(&k_r_all[r * d.qk_rope_dim], d.qk_rope_dim, k_r_token.begin());
        if (!d.nope) {
          RotateHeads(std::span(k_r_token), 1, d.qk_rope_dim, rope_params, pos);
        }
      }

      for (std::uint64_t h = 0; h < d.heads; ++h) {
        const double* q_src = &q_raw[r * d.heads * qk_dim + h * qk_dim];
        double* q_dst = &q[r * d.heads * qk_dim + h * qk_dim];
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
        const double* kv_src = &kv_b[r * d.heads * kv_dim + h * kv_dim];
        double* k_dst = &k[r * d.heads * qk_dim + h * qk_dim];
        double* v_dst = &v[r * d.heads * d.v_dim + h * d.v_dim];
        std::copy_n(kv_src, d.qk_nope_dim, k_dst);
        if (d.qk_rope_dim > 0) {
          std::copy_n(k_r_token.begin(), d.qk_rope_dim, k_dst + d.qk_nope_dim);
        }
        std::copy_n(kv_src + d.qk_nope_dim, d.v_dim, v_dst);
      }
    }
    cur_row += seg.rows;
  }

  const auto kv_enc = d.kv_encoding == "q8_0" ? format::Encoding::kQ8_0 : format::Encoding::kF16;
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
      std::vector<std::uint8_t> visible(read_cells, 1);
      std::span<const double> q_row(q.data() + r * d.heads * qk_dim, d.heads * qk_dim);
      std::span<double> out_row(attended.data() + r * d.heads * d.v_dim, d.heads * d.v_dim);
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

// ShapeParameters' geometry (ComponentDef::shape_geometry): word 0 the
// temperature length (0: no position-dependent query scale).
ShapeGeometry ShapeGeometryOf(const Instance& instance) {
  const Dims d = DimsOf(instance);
  ShapeGeometry g{};
  if (TemperatureScaled(d)) g[0] = d.attn_temp_length;
  return g;
}

// The query temperature is baked into the graph (ScaleQueryRows), so a
// segment's graph is keyed by its rows' temperature bucket: the bucket when
// every row shares it (changing once the last row reaches the next bucket),
// otherwise the segment's start (each crossing its own graph).
void ShapeParameters(const ShapeGeometry& g, std::uint32_t rows, std::uint32_t past,
                     std::uint32_t /*read_align*/, model::ShapeParameterSink& out) {
  const std::uint64_t length = g[0];
  if (length == 0) return;
  if (rows == 0) {
    out.push_back(model::ShapeParameterFact{.value = 0});
    return;
  }
  const std::uint64_t first = std::uint64_t{past} / length;
  const std::uint64_t last = (std::uint64_t{past} + rows - 1) / length;
  if (first == last) {
    out.push_back(
        model::ShapeParameterFact{.value = first << 1U, .next = (first + 1) * length - (rows - 1)});
  } else {
    out.push_back(model::ShapeParameterFact{.value = (std::uint64_t{past} << 1U) | 1ULL,
                                            .next = std::uint64_t{past} + 1ULL});
  }
}

}  // namespace

const ComponentDef& AttentionMla() {
  static const ComponentDef def{
      .kind = "attention.mla",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,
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
