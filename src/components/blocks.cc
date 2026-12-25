// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// norm.rms, version 1: rms_norm(x) · w over the stream (a final norm); a
// drafter's final norm may also give its output as the drafter's next
// feature (`features`: an MTP drafter whose feature is its target's final
// norm's output, llama.cpp's h_nextn).
// scale.learned, version 1: the stream times one learned value (Gemma 4's
// layer output scale), after the layer's residual add.
// embedding.token, version 1: rows of a token table, scaled (Gemma's
// sqrt(width)).
// embedding.projected, version 1: a drafter's input (Gemma 4's
// assistant): rows of a token table (its target's, bound by stage),
// scaled, beside a feature of the same width (the target's tap, or the
// drafter's own last feature: a step input the engine binds), projected
// to the stream. Its state is the tap the target's steps write for it
// (target_writes): each output row's feature, a ring of `tap_cells` cells
// by position, from which the engine binds a unit's first feature.
// head.linear, version 1: the output rows' product with the output matrix
// (tied or not; the rows gathered here unless the stream was narrowed to
// them), an optional final softcap applied as today's builders do (scale
// by 1 / cap, tanh, scale by cap), and on a greedy step each row's highest
// logit (the host-greedy flavor); a drafter's head reads every row
// (`gather` false: nothing to gather or narrow) and projects its rows back
// to its target's width (`features`: its next feature); it splits by the
// vocabulary. A step bounded at its tokenizer's vocabulary
// (StepOptions::vocabulary, RE-050) never chooses a row past it: its greedy
// tokens are the highest logit of each row's first rows (its logits keep
// every row). A block drafter's head (`markov`: DSpark's, llama.cpp's
// dflash.cpp build_dspark_markov_head) biases each of a segment's rows'
// logits by markov_w2 · markov_w1[previous] (the previous row's highest
// biased logit's token, the segment's first token for its first row), and
// a greedy step's tokens are each row's highest biased logit (llmp.argmax's
// flavor, which ignores NaN). A block drafter's candidate selector
// (`selector_top_k`: DFlash2's, vLLM's qwen3_dflash2.py CandidateSelector and
// its greedy walk, llama.cpp's build_dflash2_selector and draft()) leaves
// the logits as they are and makes a greedy step's tokens a walk over each
// segment's output rows (a block's mask rows, after its anchor row): row i's
// top-K candidates c by its logits l, scored l[c] + (prev[t] ⊙ (hidden ·
// h_i)) · next[c] for t the previous row's chosen token (the segment's first
// token, its anchor, for its first output row), the row's token the
// best-scored candidate.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/lilicorr_head.h"
#include "components/spatial_stream.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

// ------------------------------------------------------------------ norm.rms

constexpr std::array kNormParams{
    kNormZeroCentered,
    kNormKind,
    ParamSpec{.name = "channels",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "features",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // true: with `features`, emit the input stream before normalization
    // (EAGLE-3's hidden_prenorm carry when norm_output is false).
    ParamSpec{.name = "pre_norm_features",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // false: no learned scale (HF's RMSNorm with_scale=False, GGML's bare
    // ggml_rms_norm: Gemma 4's vision embedder's pre-projection norm); the
    // weight role is then absent.
    ParamSpec{.name = "scaled",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    // Normalized per group of channels / heads (a head's own RMS norm: a
    // ViT's per-head q and k norms, llama.cpp clip.cpp's norm_per_head),
    // the weight one group wide.
    ParamSpec{.name = "heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 65536,
              .fallback = 1},
};
constexpr std::array kNormRoles{WeightRole{
    .name = "weight", .encodings = kNormEncodings, .f32_read = true, .derived = kZeroCenteredNorm}};

std::uint64_t NormChannels(const Instance& in) {
  const auto explicit_width = in.params.Int("channels");
  return explicit_width == 0 ? in.stage.width : static_cast<std::uint64_t>(explicit_width);
}

std::expected<std::vector<RoleShape>, std::string> NormShapes(const Instance& in) {
  if (NormOffsetContradictsFold(in))
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  if (in.params.Flag("pre_norm_features") && !in.params.Flag("features"))
    return std::unexpected("pre_norm_features requires features");
  const auto width = NormChannels(in);
  if (width == 0 || width > kMaxStreamWidth)
    return std::unexpected("norm channels exceed stream width bound");
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  if (width % heads != 0) return std::unexpected("norm channels are not whole heads");
  if (heads != 1 && in.params.Name("norm") == "layer")
    return std::unexpected("a per-head norm is an RMS norm of its own weight");
  if (!in.params.Flag("scaled")) {
    if (in.params.Flag("norm_zero_centered"))
      return std::unexpected("an unscaled norm has no weight to center");
    return std::vector<RoleShape>{};
  }
  return std::vector<RoleShape>{Role(0, {width / heads})};
}

std::expected<FragmentOut, std::string> NormEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  if (f.b.tensor(f.stream).ne(0) != NormChannels(f.instance))
    return std::unexpected("norm stream width does not match configured channels");
  const float eps = F32(f.instance.params.Real("eps"));
  const auto heads = static_cast<std::uint64_t>(f.instance.params.Int("heads"));
  const bool emit_features = f.instance.params.Flag("features");
  const bool pre_norm = f.instance.params.Flag("pre_norm_features");
  if (heads != 1) {
    // Each head's channels a row of their own: [width / heads, heads ·
    // rows], normalized (and scaled) there, the stream's shape again.
    const auto& x = f.b.tensor(f.stream);
    const auto shape = x.shape();
    const auto rows = x.ne(1) * x.ne(2) * x.ne(3);
    const auto group = NormChannels(f.instance) / heads;
    auto out =
        f.b.RmsNorm(f.b.Reshape(f.b.Cont(f.stream), ir::ShapeOf({group, heads * rows})), eps);
    if (f.instance.params.Flag("scaled")) {
      ir::TensorId weight = NormScale(f.b, f.Weight(0));
      if (f.instance.params.Flag("norm_zero_centered")) weight = f.b.Scale(weight, 1.0F, 1.0F);
      out = f.b.Mul(out, weight);
    }
    FragmentOut result{.stream = f.b.Reshape(out, shape)};
    if (emit_features) result.features = pre_norm ? f.stream : result.stream;
    return result;
  }
  const ir::TensorId normed = f.instance.params.Name("norm") == "layer"
                                  ? f.b.LayerNorm(f.stream, eps)
                                  : f.b.RmsNorm(f.stream, eps);
  if (!f.instance.params.Flag("scaled")) {
    FragmentOut out{.stream = normed};
    if (emit_features) out.features = pre_norm ? f.stream : out.stream;
    return out;
  }
  ir::TensorId weight = NormScale(f.b, f.Weight(0));
  if (f.instance.params.Flag("norm_zero_centered")) weight = f.b.Scale(weight, 1.0F, 1.0F);
  FragmentOut out{.stream = f.b.Mul(normed, weight)};
  if (emit_features) out.features = pre_norm ? f.stream : out.stream;
  return out;
}

std::expected<void, std::string> NormReference(RefIO& io) {
  const Instance& in = *io.instance;
  const auto width = NormChannels(in);
  const bool scaled = in.params.Flag("scaled");
  const auto heads = static_cast<std::uint64_t>(in.params.Int("heads"));
  if (width == 0 || heads == 0 || width % heads != 0 || io.stream.size() != width * io.rows() ||
      (scaled && io.weights.at(0).size() != width / heads)) {
    return std::unexpected("norm reference: a stream of another shape");
  }
  const bool emit_features = in.params.Flag("features");
  const bool pre_norm = in.params.Flag("pre_norm_features");
  const std::vector<double> pre = emit_features && pre_norm ? io.stream : std::vector<double>{};
  if (heads != 1 || !scaled) {
    // Per head (rows of width / heads) or unweighted (RmsRows' empty w).
    if (in.params.Name("norm") == "layer" && heads != 1)
      return std::unexpected("norm reference: a per-head layer norm");
    std::vector<float> shifted;
    std::span<const float> w;
    if (scaled) {
      if (in.params.Flag("norm_zero_centered")) {
        shifted = io.weights.at(0);
        for (float& value : shifted) value += 1.0F;
        w = shifted;
      } else {
        w = io.weights.at(0);
      }
    }
    if (in.params.Name("norm") == "layer") {
      LayerRows(io.stream, width, F32(in.params.Real("eps")), w);
    } else {
      RmsRows(io.stream, width / heads, F32(in.params.Real("eps")), w);
    }
    if (emit_features) io.features_out = pre_norm ? pre : io.stream;
    return {};
  }
  auto weight = io.weights.at(0);
  if (in.params.Flag("norm_zero_centered"))
    for (float& value : weight) value += 1.0F;
  if (in.params.Name("norm") == "layer") {
    LayerRows(io.stream, width, F32(in.params.Real("eps")), weight);
  } else {
    RmsRows(io.stream, width, F32(in.params.Real("eps")), weight);
  }
  if (emit_features) io.features_out = pre_norm ? pre : io.stream;
  return {};
}

// ------------------------------------------------------------- scale.learned

constexpr std::array kScaleRoles{
    WeightRole{.name = "weight", .encodings = kNormEncodings, .f32_read = true}};

std::expected<std::vector<RoleShape>, std::string> ScaleShapes(const Instance& /*in*/) {
  return std::vector<RoleShape>{Role(0, {1})};
}

std::expected<FragmentOut, std::string> ScaleEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  return FragmentOut{.stream = f.b.Mul(f.stream, NormScale(f.b, f.Weight(0)))};
}

std::expected<void, std::string> ScaleReference(RefIO& io) {
  const Instance& in = *io.instance;
  if (io.stream.size() != in.stage.width * io.rows() || io.weights.at(0).size() != 1) {
    return std::unexpected("scale reference: a stream or weight of another shape");
  }
  const auto w = static_cast<double>(io.weights[0][0]);
  for (double& x : io.stream) x *= w;
  return {};
}

// ----------------------------------------------------------- embedding.token

constexpr std::array kEmbeddingParams{
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 1e-30,
              .most = 1e6,
              .fallback = 1.0},
    // An unweighted RMS norm of each row after the scale (Muse Glimmer's
    // embedding norm); 0: none.
    ParamSpec{.name = "norm_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
    // That norm times a learned weight per channel (role norm; Inkling 2's
    // embed_norm, Olmo2-style: weight · (x · rsqrt(mean(x²) + eps))).
    ParamSpec{.name = "norm_weight",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
constexpr std::array kEmbeddingRoles{
    WeightRole{.name = "table", .rows_on_demand = true, .import_transform = {.row_table = true}},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true}};

std::expected<std::vector<RoleShape>, std::string> EmbeddingShapes(const Instance& in) {
  std::vector<RoleShape> out{Role(0, {in.stage.width, 0})};
  if (in.params.Flag("norm_weight")) {
    if (!(F32(in.params.Real("norm_eps")) > 0.0F))
      return std::unexpected("embedding.token: a norm weight needs norm_eps above 0");
    out.push_back(Role(1, {in.stage.width}));
  }
  return out;
}

std::expected<FragmentOut, std::string> EmbeddingEmit(Fragment& f) {
  const ir::TensorId table = f.Weight(0);
  const ir::TensorId tokens =
      f.stream.valid()
          ? f.b.Reshape(f.stream, Shape({f.step.rows()}))
          : (f.step.paged_embedding() ? f.step.SideRows(f.instance.index, 1) : f.step.Tokens());
  const ir::TensorId rows = f.b.GetRows(table, tokens);
  // A scale of 1 is no node (Qwen3.8's rows are the stream as they are).
  const float scale = F32(f.instance.params.Real("scale"));
  const ir::TensorId scaled = scale == 1.0F ? rows : f.b.Scale(rows, scale);
  const float norm_eps = F32(f.instance.params.Real("norm_eps"));
  if (!(norm_eps > 0.0F)) return FragmentOut{.stream = scaled};
  const ir::TensorId normed = f.b.RmsNorm(scaled, norm_eps);
  if (!f.instance.params.Flag("norm_weight")) return FragmentOut{.stream = normed};
  F32Parameters<kEmbeddingRoles.size()> parameters(f);
  return FragmentOut{.stream = f.b.Mul(normed, parameters.Get(1))};
}

// Each token's row of `table` (`width` values a row) times `scale`.
std::expected<std::vector<double>, std::string> TableRows(std::span<const float> table,
                                                          std::uint64_t width,
                                                          std::span<const std::int32_t> tokens,
                                                          double scale) {
  const std::uint64_t vocab = table.size() / width;
  std::vector<double> out(width * tokens.size(), 0.0);
  for (std::size_t r = 0; r < tokens.size(); ++r) {
    const auto t = static_cast<std::uint64_t>(tokens[r]);
    if (tokens[r] < 0 || t >= vocab) return std::unexpected("embedding reference: a token");
    for (std::uint64_t i = 0; i < width; ++i) {
      out[(r * width) + i] = static_cast<double>(table[(t * width) + i]) * scale;
    }
  }
  return out;
}

std::expected<void, std::string> EmbeddingRows(const Instance& /*in*/,
                                               std::span<const std::int32_t> history,
                                               std::uint32_t position,
                                               std::span<std::int32_t> out) {
  if (position >= history.size() || out.size() != 1 || history[position] == -1) {
    return std::unexpected("embedding rows past the history, or of another count");
  }
  // Injected media rows carry negative media keys (< -1); their embedding
  // stream is overwritten right after EmbeddingEmit, so row 0 is safe.
  out[0] = history[position] < -1 ? 0 : history[position];
  return {};
}

std::uint64_t EmbeddingCount(const Instance& /*in*/) { return 1; }

std::expected<void, std::string> EmbeddingReference(RefIO& io) {
  const Instance& in = *io.instance;
  if (io.tokens.size() != io.rows()) return std::unexpected("embedding reference: tokens");
  auto rows = TableRows(io.weights.at(0), in.stage.width, io.tokens, F32(in.params.Real("scale")));
  if (!rows) return std::unexpected(rows.error());
  const float norm_eps = F32(in.params.Real("norm_eps"));
  if (norm_eps > 0.0F)
    RmsRows(*rows, in.stage.width, norm_eps,
            in.params.Flag("norm_weight") ? std::span<const float>(io.weights.at(1))
                                          : std::span<const float>{});
  io.stream = std::move(*rows);
  return {};
}

// ------------------------------------------------------- embedding.projected

constexpr std::array kProjectedParams{
    ParamSpec{.name = "scale", .type = ParamType::kReal, .least = 1e-30, .most = 1e6},
    // The feature's width: the token table's and the tap's (its target's).
    ParamSpec{.name = "feature", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
    // The tap of its target it reads (a spec read of that name).
    ParamSpec{.name = "tap", .type = ParamType::kName},
    // The tap's cells: positions in a ring, enough for a verify's rows.
    ParamSpec{.name = "tap_cells",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 4096,
              .fallback = 16},
};
enum : std::uint16_t { kTable, kProjection };
constexpr std::array kProjectedRoles{
    WeightRole{.name = "table", .import_transform = {.row_table = true}},
    WeightRole{.name = "projection"}};

std::uint64_t FeatureWidth(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("feature"));
}

std::expected<std::vector<RoleShape>, std::string> ProjectedShapes(const Instance& in) {
  const std::uint64_t f = FeatureWidth(in);
  return std::vector<RoleShape>{Role(kTable, {f, 0}), Role(kProjection, {2 * f, in.stage.width})};
}

model::StateContract ProjectedState(const Instance& in) {
  const std::uint64_t f = FeatureWidth(in);
  return {.tensors = {{.name = std::string(in.params.Name("tap")),
                       .kind = model::StateKind::kFeatures,
                       .encoding = format::Encoding::kF32,
                       .cell_bytes = f * 4,
                       .cells = model::CellRule::kPositionRing,
                       .fixed_cells = static_cast<std::uint32_t>(in.params.Int("tap_cells")),
                       // A rejected row's cell is never read: a unit reads
                       // only its committed last position's.
                       .rollback = model::Rollback::kTruncate,
                       .target_writes = true}}};
}

std::expected<FragmentOut, std::string> ProjectedEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const ir::TensorId table = f.Weight(kTable);
  const ir::TensorId tokens = f.step.Tokens();
  const ir::TensorId x = b.Scale(b.GetRows(table, tokens), F32(f.instance.params.Real("scale")));
  const ir::TensorId features = f.step.Features(FeatureWidth(f.instance));
  const ir::TensorId projection = f.Weight(kProjection);
  return FragmentOut{.stream =
                         Linear(b, projection, b.Concat(x, features, 0), f.instance.stage.width)};
}

std::expected<void, std::string> ProjectedReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t f = FeatureWidth(in);
  const std::uint64_t rows = io.rows();
  if (io.tokens.size() != rows || io.features.size() != f * rows) {
    return std::unexpected("projected embedding reference: tokens or features");
  }
  auto x = TableRows(io.weights.at(kTable), f, io.tokens, F32(in.params.Real("scale")));
  if (!x) return std::unexpected(x.error());
  std::vector<double> joined(2 * f * rows);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < f; ++i) {
      joined[(r * 2 * f) + i] = (*x)[(r * f) + i];
      joined[(r * 2 * f) + f + i] = io.features[(r * f) + i];
    }
  }
  io.stream = Product(io.weights.at(kProjection), 2 * f, in.stage.width, joined);
  return {};
}

// --------------------------------------------------------------- head.linear

constexpr std::array kHeadBaseParams{
    ParamSpec{.name = "bias_width",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 24,
              .fallback = 0},
    // The output rows gathered (each segment's last `outputs`); false: every
    // row is an output (a drafter's).
    ParamSpec{.name = "gather",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    // Its rows projected to this width as well (a drafter's next feature,
    // role projection); 0: none.
    ParamSpec{.name = "features",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0},
    // A selected head (an MTP drafter's draft vocabulary): its weight's
    // rows are some tokens' (role ids, I32 [1, rows]: each row's token,
    // strictly ascending), and a greedy row's token is its best row's id.
    ParamSpec{.name = "selected",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // A block drafter's Markov head (roles markov_w1, markov_w2: [rank,
    // vocabulary] each), over a head of every row.
    ParamSpec{.name = "markov",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // A verify's and a draft pass's tokens as GGML's argmax picks them (the
    // lowest index of the maximum, NaNs ignored), not as a sampled row's
    // host-greedy pick.
    ParamSpec{.name = "native_argmax",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // The weight's first rows alone (an MTP drafter's draft vocabulary: the
    // lowest token IDs, or a selected head's first); 0: every row.
    ParamSpec{.name = "rows",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 24,
              .fallback = 0.0},
    // Confidence projection of hidden states (optionally concatenated with
    // Markov token embeddings when markov is enabled and conf_proj has width +
    // markov_rank inputs).
    ParamSpec{.name = "confidence",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // Optional scalar bias on conf_proj (role conf_proj_bias [1]).
    ParamSpec{.name = "confidence_bias",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 1.0},
    // A candidate selector's candidates a row (roles selector_hidden
    // [width, rank], selector_prev and selector_next [rank, vocabulary]); 0:
    // none.
    ParamSpec{.name = "selector_top_k",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0},
    // A block drafter's recurrent Markov head (Inkling 2 DSpark `rnn_hidden`:
    // roles markov_w1, rnn_proj, rnn_bias, and either hidden_out +
    // hidden_out_bias or folded markov_fold_weight + markov_fold_bias).
    ParamSpec{.name = "markov_rnn",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    ParamSpec{.name = "markov_folded",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
constexpr auto kHeadParams = [] {
  std::array<ParamSpec, kHeadBaseParams.size() + kLiLiCorrParams.size()> out{};
  for (std::size_t i = 0; i < kHeadBaseParams.size(); ++i) out[i] = kHeadBaseParams[i];
  for (std::size_t i = 0; i < kLiLiCorrParams.size(); ++i) {
    out[kHeadBaseParams.size() + i] = kLiLiCorrParams[i];
  }
  return out;
}();
enum : std::uint16_t {
  kHeadWeight,
  kHeadProjection,
  kHeadIds,
  kMarkovW1,
  kMarkovW2,
  kConfProj,
  kConfProjBias,
  kSelectorHidden,
  kSelectorPrev,
  kSelectorNext,
  kRnnProj,
  kRnnBias,
  kHiddenOut,
  kHiddenOutBias,
  kMarkovFoldWeight,
  kMarkovFoldBias,
  kOutputBias,
  kLiLiCorrBaseRole
};
constexpr std::array<format::Encoding, 1> kI32Only{format::Encoding::kI32};
constexpr std::array kHeadBaseRoles{
    WeightRole{.name = "weight"},
    WeightRole{.name = "projection"},
    WeightRole{.name = "ids", .encodings = kI32Only},
    WeightRole{.name = "markov_w1"},
    WeightRole{.name = "markov_w2"},
    WeightRole{.name = "conf_proj"},
    WeightRole{.name = "conf_proj_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "selector_hidden"},
    WeightRole{.name = "selector_prev", .import_transform = {.row_table = true}},
    WeightRole{.name = "selector_next", .import_transform = {.row_table = true}},
    WeightRole{.name = "rnn_proj"},
    WeightRole{.name = "rnn_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "hidden_out"},
    WeightRole{.name = "hidden_out_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "markov_fold_weight"},
    WeightRole{.name = "markov_fold_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "bias", .encodings = kNormEncodings, .f32_read = true}};
constexpr auto kHeadRoles = [] {
  std::array<WeightRole, kHeadBaseRoles.size() + kLiLiCorrRoles.size()> out{};
  for (std::size_t i = 0; i < kHeadBaseRoles.size(); ++i) out[i] = kHeadBaseRoles[i];
  for (std::size_t i = 0; i < kLiLiCorrRoles.size(); ++i) {
    out[kHeadBaseRoles.size() + i] = kLiLiCorrRoles[i];
  }
  return out;
}();

// By the vocabulary: the output matrix by its rows, the logits gathered
// (each output row's logits, F32) where something needs them whole.
constexpr std::array kVocabRoles{RoleSplit{.role = kHeadWeight, .dim = 1},
                                 RoleSplit{.role = kHeadProjection, .dim = 0xFF},
                                 RoleSplit{.role = kOutputBias, .dim = 0}};
constexpr std::array kHeadSplits{
    SplitOption{.kind = SplitKind::kColumns,
                .collective = ir::Op::kAllGather,
                .units = nullptr,
                .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
                  if (s.greedy) return 8ULL * s.ways * s.outputs;
                  return s.weights.empty() ? 0 : s.weights[0].ne[1] * s.outputs * 4;
                },
                .weights = kVocabRoles,
                .state = {}}};

std::uint64_t HeadFeatures(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("features"));
}

std::expected<std::vector<RoleShape>, std::string> HeadShapes(const Instance& in) {
  if (in.stage.softcap.has_value() && !(*in.stage.softcap > 0.0)) {
    return std::unexpected("a final softcap above zero");
  }
  std::vector<RoleShape> out{Role(kHeadWeight, {in.stage.width, 0})};
  if (const auto n = static_cast<std::uint64_t>(in.params.Int("bias_width")); n != 0) {
    if (in.params.Int("rows") != 0 || in.params.Flag("markov_rnn") || in.params.Flag("selected"))
      return std::unexpected("output bias requires an unsliced linear head");
    out[0] = Role(kHeadWeight, {in.stage.width, n});
    out.push_back(Role(kOutputBias, {n}));
  }
  if (HeadFeatures(in) != 0) {
    out.push_back(Role(kHeadProjection, {in.stage.width, HeadFeatures(in)}));
  }
  if (in.params.Flag("selected")) out.push_back(Role(kHeadIds, {1, 0}));
  if (in.params.Flag("markov")) {
    if (in.params.Flag("selected") || in.params.Int("rows") != 0) {
      return std::unexpected("a Markov head requires the full, unselected vocabulary");
    }
    out.push_back(Role(kMarkovW1, {0, 0}));
    out.push_back(Role(kMarkovW2, {0, 0}));
  }
  if (in.params.Flag("confidence")) {
    out.push_back(Role(kConfProj, {0, 1}));
    if (in.params.Flag("confidence_bias")) {
      out.push_back(Role(kConfProjBias, {1}));
    }
  } else if (in.params.Flag("confidence_bias")) {
    return std::unexpected("confidence_bias requires confidence");
  }
  if (in.params.Int("selector_top_k") != 0) {
    if (in.params.Flag("markov") || in.params.Flag("markov_rnn") || in.params.Flag("selected") ||
        in.params.Int("rows") != 0 || !in.params.Flag("gather") || HeadFeatures(in) != 0) {
      return std::unexpected(
          "a candidate selector gathers its output rows of its full, unselected vocabulary");
    }
    out.push_back(Role(kSelectorHidden, {in.stage.width, 0}));
    out.push_back(Role(kSelectorPrev, {0, 0}));
    out.push_back(Role(kSelectorNext, {0, 0}));
  }
  if (in.params.Flag("markov_rnn")) {
    if (in.params.Flag("markov") || in.params.Flag("selected") || !in.params.Flag("gather") ||
        HeadFeatures(in) != 0) {
      return std::unexpected(
          "a recurrent Markov head gathers its output rows without markov/selected/features");
    }
    out.push_back(Role(kMarkovW1, {0, 0}));
    out.push_back(Role(kRnnProj, {0, 0}));
    out.push_back(Role(kRnnBias, {0}));
    if (in.params.Flag("markov_folded")) {
      out.push_back(Role(kMarkovFoldWeight, {0, 0}));
      out.push_back(Role(kMarkovFoldBias, {0}));
    } else {
      out.push_back(Role(kHiddenOut, {0, in.stage.width}));
      out.push_back(Role(kHiddenOutBias, {in.stage.width}));
    }
  } else if (in.params.Flag("markov_folded")) {
    return std::unexpected("markov_folded requires markov_rnn");
  }
  if (in.params.Int("lilicorr_topk") != 0) {
    if (in.params.Flag("markov") || in.params.Flag("markov_rnn") || in.params.Flag("selected") ||
        in.params.Int("selector_top_k") != 0 || in.params.Int("rows") != 0 ||
        !in.params.Flag("gather") || HeadFeatures(in) != 0) {
      return std::unexpected(
          "a LiLiCorr head gathers its output rows of its full, unselected vocabulary");
    }
    if (auto ok = LiLiCorrShapes(in, kLiLiCorrBaseRole, out); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return out;
}

struct SelectorOut {
  ir::TensorId greedy{};
  ir::TensorId confidence{};
};

// The candidate selector's walk (HeadShapes' selector_top_k): each output
// row's realized scores, its top-K candidates' at the walk's previous token,
// returning both the chosen token IDs (I32 [outputs]) and their full-vocabulary
// softmax confidences (F32 [1, outputs]).
std::expected<SelectorOut, std::string> SelectorWalk(Fragment& f, ir::TensorId logits,
                                                     ir::TensorId rows) {
  ir::Builder& b = f.b;
  const auto k = static_cast<std::uint64_t>(f.instance.params.Int("selector_top_k"));
  const ir::TensorDesc ld = Desc(b, logits);
  const std::uint64_t vocab = ld.ne(0);
  const std::uint64_t outputs = ld.ne(1);
  const ir::TensorDesc hd = Desc(b, f.Weight(kSelectorHidden));
  const ir::TensorDesc pd = Desc(b, f.Weight(kSelectorPrev));
  const ir::TensorDesc nd = Desc(b, f.Weight(kSelectorNext));
  const std::uint64_t rank = hd.ne(1);
  if (pd.ne(0) != rank || nd.ne(0) != rank || pd.ne(1) != vocab || nd.ne(1) != vocab || k > vocab) {
    return std::unexpected("a candidate selector's tables are not its rank and vocabulary");
  }
  if (ld.nb[1] != vocab * 4) return std::unexpected("a candidate selector's logits are not dense");
  // Every output row's candidates, their logits and successor codes, and
  // its hidden code (hidden · h).
  const ir::TensorId candidates = b.Cont(b.TopK(logits, static_cast<std::uint32_t>(k)));
  const ir::TensorId unary = b.Reshape(
      b.GetRows(b.Reshape(logits, Shape({1, vocab, outputs})), candidates), Shape({k, outputs}));
  const ir::TensorId successors =
      b.GetRows(f.Weight(kSelectorNext), b.Reshape(candidates, Shape({k * outputs})));
  const ir::TensorId gates = b.MatMul(f.Weight(kSelectorHidden), rows);
  const ir::TensorDesc gd = Desc(b, gates);
  const ir::TensorDesc sd = Desc(b, successors);
  const ir::TensorDesc ud = Desc(b, unary);
  ir::TensorId joined{};
  ir::TensorId all_scores{};
  ir::TensorId all_best{};
  std::uint64_t col = 0;
  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    if (seg.outputs == 0) continue;
    if (seg.outputs >= seg.rows) {
      return std::unexpected("a candidate selector's outputs follow their block's anchor row");
    }
    b.SetOwner(static_cast<std::uint8_t>(s));
    ir::TensorId prev =
        b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{seg.first_row} * 4);
    ir::TensorId walked{};
    ir::TensorId seg_scores{};
    ir::TensorId seg_best{};
    for (std::uint32_t i = 0; i < seg.outputs; ++i, ++col) {
      const format::Shape one = Shape({rank, 1});
      const ir::TensorId gate =
          b.View(gates, one, ViewStrides(gd.nb[0], gd.nb[1], 0, one), col * gd.nb[1]);
      const ir::TensorId conditioned = b.Mul(b.GetRows(f.Weight(kSelectorPrev), prev), gate);
      const format::Shape block = Shape({rank, k});
      const ir::TensorId succ =
          b.View(successors, block, ViewStrides(sd.nb[0], sd.nb[1], 0, block), col * k * sd.nb[1]);
      const format::Shape scores_shape = Shape({k, 1});
      const ir::TensorId unary_i = b.View(
          unary, scores_shape, ViewStrides(ud.nb[0], ud.nb[1], 0, scores_shape), col * ud.nb[1]);
      const ir::TensorId scores = b.Add(b.MatMul(succ, conditioned), unary_i);
      const ir::TensorId cand_i =
          b.View(candidates, Shape({1, k}), {4, 4, 4 * k, 4 * k}, col * k * 4);
      const ir::TensorId best = b.Argmax(scores, ir::ArgmaxNan::kIgnore);
      prev = b.Reshape(b.GetRows(cand_i, best), Shape({1}));
      walked = walked.valid() ? b.Concat(walked, prev, 0) : prev;
      if (k >= 2U) {
        seg_scores = seg_scores.valid() ? b.Concat(seg_scores, scores, 1) : scores;
        seg_best = seg_best.valid() ? b.Concat(seg_best, best, 0) : best;
      }
    }
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, walked, 0) : walked;
    if (k >= 2U) {
      all_scores = all_scores.valid() ? b.Concat(all_scores, seg_scores, 1) : seg_scores;
      all_best = all_best.valid() ? b.Concat(all_best, seg_best, 0) : seg_best;
    }
  }
  if (col != outputs) return std::unexpected("a candidate selector's outputs are not its rows'");
  ir::TensorId joined_conf{};
  if (k >= 2U) {
    constexpr float kSelectorScoreScale = 1.0F;
    const ir::TensorId cond_probs =
        b.SoftMax(all_scores, {}, {}, ir::SoftMaxParams{.scale = kSelectorScoreScale});
    const ir::TensorId best_idx = b.Reshape(all_best, Shape({1, outputs}));
    joined_conf = b.Reshape(b.GetRows(b.Reshape(cond_probs, Shape({1, k, outputs})), best_idx),
                            Shape({1, outputs}));
  } else {
    const ir::TensorId full_probs = b.SoftMax(logits, {}, {}, ir::SoftMaxParams{.scale = 1.0F});
    const ir::TensorId chosen_idx = b.Reshape(joined, Shape({1, outputs}));
    joined_conf =
        b.Reshape(b.GetRows(b.Reshape(full_probs, Shape({1, vocab, outputs})), chosen_idx),
                  Shape({1, outputs}));
  }
  return SelectorOut{.greedy = joined, .confidence = joined_conf};
}

struct MarkovOut {
  ir::TensorId logits{};
  ir::TensorId confidence{};
};

// The Markov head's bias of each segment's output rows (in their order):
// column i's logits plus w2 · w1[prev], prev seeded from the segment's first
// token (anchor), then the previous column's highest biased logit. Works with
// both gather=false (every row is an output) and gather=true (anchor row is
// skipped, outputs are rows 1..seg.rows-1). When confidence is enabled,
// computes sigmoid(conf_proj · [h_i; w1[prev]] + bias) (or conf_proj · h_i +
// bias when conf_proj has width inputs).
std::expected<MarkovOut, std::string> Markov(Fragment& f, ir::TensorId logits, ir::TensorId rows) {
  ir::Builder& b = f.b;
  const bool gather = f.instance.params.Flag("gather");
  const ir::TensorDesc ld = Desc(b, logits);
  const std::uint64_t outputs = ld.ne(1);
  const format::Shape column = Shape({ld.ne(0), 1});
  const bool conf = f.instance.params.Flag("confidence");
  const bool conf_bias = f.instance.params.Flag("confidence_bias");
  bool conf_with_markov = false;
  ir::TensorId conf_inp{};
  ir::TensorId conf_b{};
  ir::TensorDesc cd{};
  format::Shape conf_col{};
  if (conf) {
    const ir::TensorDesc cpd = Desc(b, f.Weight(kConfProj));
    const ir::TensorDesc w1d = Desc(b, f.Weight(kMarkovW1));
    if (cpd.ne(1) != 1 ||
        (cpd.ne(0) != f.instance.stage.width + w1d.ne(0) && cpd.ne(0) != f.instance.stage.width)) {
      return std::unexpected(
          "conf_proj width must equal stage width or stage width plus Markov rank");
    }
    conf_with_markov = cpd.ne(0) == f.instance.stage.width + w1d.ne(0);
    if (f.carry.valid()) {
      conf_inp = gather && !f.narrowed ? b.GetRows(f.carry, f.step.OutputRows()) : f.carry;
    } else {
      conf_inp = rows;
    }
    cd = Desc(b, conf_inp);
    if (cd.ne(0) != f.instance.stage.width || cd.ne(1) != outputs) {
      return std::unexpected("conf_inp shape must match stage width and step outputs");
    }
    conf_col = Shape({cd.ne(0), 1});
    if (conf_bias) conf_b = NormScale(b, f.Weight(kConfProjBias));
  }
  struct ActiveSeg {
    std::size_t seg_idx = 0;
    std::uint32_t first_row = 0;
    std::uint32_t steps = 0;
    std::uint64_t col0 = 0;
  };
  std::vector<ActiveSeg> active;
  std::uint64_t col_cursor = 0;
  const auto segs = f.step.segments();
  for (std::size_t s = 0; s < segs.size(); ++s) {
    const SegmentRows& seg = segs[s];
    const std::uint32_t steps = gather ? seg.outputs : seg.rows;
    if (steps == 0) continue;
    if (gather && seg.outputs >= seg.rows) {
      return std::unexpected("a gathered Markov head's outputs must follow their block's anchor");
    }
    active.push_back(
        ActiveSeg{.seg_idx = s, .first_row = seg.first_row, .steps = steps, .col0 = col_cursor});
    col_cursor += steps;
  }
  if (col_cursor != outputs || active.empty()) {
    return std::unexpected("a Markov head's outputs do not match its segments");
  }
  const auto apply_softcap = [&](ir::TensorId t) {
    if (!f.instance.stage.softcap.has_value()) return t;
    const float cap = F32(*f.instance.stage.softcap);
    t = b.Scale(t, 1.0F / cap);
    t = b.Unary(t, ir::UnaryFn::kTanh);
    return b.Scale(t, cap);
  };
  const auto apply_conf = [&](ir::TensorId h_i, ir::TensorId row) {
    const ir::TensorId feat = conf_with_markov ? b.Concat(h_i, row, 0) : h_i;
    ir::TensorId c = b.MatMul(f.Weight(kConfProj), feat);
    if (conf_bias) c = b.Add(c, conf_b);
    return b.Unary(c, ir::UnaryFn::kSigmoid);
  };
  const bool uniform = active.size() > 1 && std::ranges::all_of(active, [&](const ActiveSeg& a) {
                         return a.steps == active[0].steps;
                       });
  if (uniform) {
    // Batch each Markov step across all active segments so kMarkovW2 is read
    // once per draft position instead of once per (segment, position).
    const std::uint64_t s_count = active.size();
    const std::uint32_t steps = active[0].steps;
    ir::TensorId prev{};
    for (const ActiveSeg& a : active) {
      const ir::TensorId p =
          b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{a.first_row} * 4);
      prev = prev.valid() ? b.Concat(prev, p, 0) : p;
    }
    std::vector<ir::TensorId> step_cols;
    step_cols.reserve(steps);
    std::vector<ir::TensorId> step_confs;
    if (conf) step_confs.reserve(steps);
    for (std::uint32_t i = 0; i < steps; ++i) {
      ir::TensorId base_i{};
      for (const ActiveSeg& a : active) {
        const ir::TensorId c = b.View(logits, column, ViewStrides(ld.nb[0], ld.nb[1], 0, column),
                                      (a.col0 + i) * ld.nb[1]);
        base_i = base_i.valid() ? b.Concat(base_i, c, 1) : c;
      }
      const ir::TensorId row = b.GetRows(f.Weight(kMarkovW1), prev);
      const ir::TensorId bias = b.MatMul(f.Weight(kMarkovW2), row);
      const ir::TensorId col = apply_softcap(b.Add(base_i, bias));
      step_cols.push_back(col);
      if (conf) {
        ir::TensorId h_i{};
        for (const ActiveSeg& a : active) {
          const ir::TensorId h =
              b.View(conf_inp, conf_col, ViewStrides(cd.nb[0], cd.nb[1], 0, conf_col),
                     (a.col0 + i) * cd.nb[1]);
          h_i = h_i.valid() ? b.Concat(h_i, h, 1) : h;
        }
        step_confs.push_back(apply_conf(h_i, row));
      }
      if (i + 1 < steps) prev = b.Argmax(col);
    }
    ir::TensorId joined{};
    ir::TensorId joined_conf{};
    const format::Shape c1 = Shape({1, 1});
    for (std::uint64_t si = 0; si < s_count; ++si) {
      for (std::uint32_t i = 0; i < steps; ++i) {
        const ir::TensorDesc sd = Desc(b, step_cols[i]);
        const ir::TensorId c =
            b.View(step_cols[i], column, ViewStrides(sd.nb[0], sd.nb[1], 0, column), si * sd.nb[1]);
        joined = joined.valid() ? b.Concat(joined, c, 1) : c;
        if (conf) {
          const ir::TensorDesc scd = Desc(b, step_confs[i]);
          const ir::TensorId cc =
              b.View(step_confs[i], c1, ViewStrides(scd.nb[0], scd.nb[1], 0, c1), si * scd.nb[1]);
          joined_conf = joined_conf.valid() ? b.Concat(joined_conf, cc, 1) : cc;
        }
      }
    }
    return MarkovOut{.logits = joined, .confidence = joined_conf};
  }
  ir::TensorId joined{};
  ir::TensorId joined_conf{};
  for (const ActiveSeg& a : active) {
    b.SetOwner(static_cast<std::uint8_t>(a.seg_idx));
    ir::TensorId prev =
        b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{a.first_row} * 4);
    ir::TensorId col{};
    ir::TensorId biased{};
    ir::TensorId seg_conf{};
    for (std::uint32_t i = 0; i < a.steps; ++i) {
      const ir::TensorId base = b.View(logits, column, ViewStrides(ld.nb[0], ld.nb[1], 0, column),
                                       (a.col0 + i) * ld.nb[1]);
      if (i > 0) prev = b.Argmax(col);
      const ir::TensorId row = b.GetRows(f.Weight(kMarkovW1), prev);
      const ir::TensorId bias = b.MatMul(f.Weight(kMarkovW2), row);
      col = apply_softcap(b.Add(base, bias));
      biased = biased.valid() ? b.Concat(biased, col, 1) : col;
      if (conf) {
        const ir::TensorId h_i =
            b.View(conf_inp, conf_col, ViewStrides(cd.nb[0], cd.nb[1], 0, conf_col),
                   (a.col0 + i) * cd.nb[1]);
        const ir::TensorId c_i = apply_conf(h_i, row);
        seg_conf = seg_conf.valid() ? b.Concat(seg_conf, c_i, 1) : c_i;
      }
    }
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, biased, 1) : biased;
    if (conf) {
      joined_conf = joined_conf.valid() ? b.Concat(joined_conf, seg_conf, 1) : seg_conf;
    }
  }
  return MarkovOut{.logits = joined, .confidence = joined_conf};
}

// The recurrent Markov head (Inkling 2 DSpark `rnn_hidden`): for each draft
// step i in 0..outputs-1 across active segments in parallel, updates a rank-r
// gated state from [state, markov_w1[prev], hidden_i, f_rnn], maps tanh(out)
// through hidden_out (+ bias) into the hidden stream, projects by the target's
// LM head, applies optional scale and softcap, and feeds argmax to step i+1.
std::expected<ir::TensorId, std::string> MarkovRnn(Fragment& f, ir::TensorId weight,
                                                   ir::TensorId rows, float scale) {
  ir::Builder& b = f.b;
  const std::uint64_t width = f.instance.stage.width;
  const ir::TensorId f_rnn = f.Side("f_rnn");
  if (!f_rnn.valid()) {
    return std::unexpected("markov_rnn requires f_rnn features from embedding.inject");
  }
  const bool folded = f.instance.params.Flag("markov_folded");
  const ir::TensorDesc wd = Desc(b, weight);
  const std::uint64_t vocab = wd.ne(1);
  const ir::TensorDesc w1d = Desc(b, f.Weight(kMarkovW1));
  const ir::TensorDesc rpd = Desc(b, f.Weight(kRnnProj));
  const ir::TensorDesc rbd = Desc(b, f.Weight(kRnnBias));
  const std::uint64_t rank = w1d.ne(0);
  if (rank == 0 || rpd.ne(0) != (2 * rank) + (2 * width) || rpd.ne(1) != 3 * rank ||
      rbd.ne(0) != 3 * rank) {
    return std::unexpected("markov_rnn weight shapes are inconsistent with stage width and rank");
  }
  if (w1d.ne(1) < vocab) {
    return std::unexpected(
        "markov_rnn markov_w1 vocabulary rows are smaller than output vocabulary");
  }
  ir::TensorId hout_bias{};
  ir::TensorId fold_bias{};
  ir::TensorId base_logits{};
  ir::TensorDesc bld{};
  if (folded) {
    const ir::TensorDesc fwd = Desc(b, f.Weight(kMarkovFoldWeight));
    const ir::TensorDesc fbd = Desc(b, f.Weight(kMarkovFoldBias));
    if (fwd.ne(0) != rank || fwd.ne(1) != vocab || fbd.ne(0) != vocab) {
      return std::unexpected("markov_folded weight/bias shapes do not match rank and vocabulary");
    }
    fold_bias = b.Reshape(NormScale(b, f.Weight(kMarkovFoldBias)), Shape({vocab, 1}));
    // One batched LM-head projection for all output rows (reads unembed.weight once).
    base_logits = Linear(b, weight, rows);
    bld = Desc(b, base_logits);
  } else {
    const ir::TensorDesc hod = Desc(b, f.Weight(kHiddenOut));
    const ir::TensorDesc hbd = Desc(b, f.Weight(kHiddenOutBias));
    if (hod.ne(0) != rank || hod.ne(1) != width || hbd.ne(0) != width) {
      return std::unexpected("markov_rnn hidden_out shapes are inconsistent with width and rank");
    }
    hout_bias = b.Reshape(NormScale(b, f.Weight(kHiddenOutBias)), Shape({width, 1}));
  }
  const ir::TensorId rnn_bias = b.Reshape(NormScale(b, f.Weight(kRnnBias)), Shape({3 * rank, 1}));
  const ir::TensorDesc rd = Desc(b, rows);
  const ir::TensorDesc fd = Desc(b, f_rnn);
  const auto segments = f.step.segments();

  struct ActiveSeg {
    std::size_t seg_idx = 0;
    std::uint64_t col0 = 0;
    std::uint32_t first_row = 0;
    std::uint32_t outputs = 0;
  };
  std::vector<ActiveSeg> active;
  std::uint64_t col_off = 0;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const SegmentRows& seg = segments[s];
    if (seg.outputs > 0) {
      if (seg.outputs >= seg.rows) {
        return std::unexpected("markov_rnn outputs must follow their block's anchor row");
      }
      active.push_back({s, col_off, seg.first_row, seg.outputs});
      col_off += seg.outputs;
    }
  }
  if (active.empty()) return std::unexpected("markov_rnn requires at least one output row");

  const bool equal_steps = std::ranges::all_of(
      active, [&](const ActiveSeg& a) { return a.outputs == active.front().outputs; });
  const auto apply_scale_softcap = [&](ir::TensorId logits) {
    if (scale != 1.0F) logits = b.Scale(logits, scale);
    if (f.instance.stage.softcap.has_value()) {
      const float cap = F32(*f.instance.stage.softcap);
      logits = b.Scale(logits, 1.0F / cap);
      logits = b.Unary(logits, ir::UnaryFn::kTanh);
      logits = b.Scale(logits, cap);
    }
    return logits;
  };
  const auto apply_head = [&](ir::TensorId h_eff) {
    return apply_scale_softcap(Linear(b, weight, h_eff));
  };
  const auto slice_band = [&](ir::TensorId raw, std::uint64_t band, std::uint64_t cols) {
    const ir::TensorDesc rawd = Desc(b, raw);
    const format::Shape sh = Shape({rank, cols});
    if (cols == 1) {
      return b.View(raw, sh, ViewStrides(rawd.nb[0], rank * rawd.nb[0], 0, sh),
                    band * rank * rawd.nb[0]);
    }
    return b.Cont(
        b.View(raw, sh, ViewStrides(rawd.nb[0], rawd.nb[1], 0, sh), band * rank * rawd.nb[0]));
  };

  if (equal_steps) {
    const std::uint64_t s_count = active.size();
    const std::uint32_t steps = active.front().outputs;
    ir::TensorId prev{};
    ir::TensorId frnn_batch{};
    for (const ActiveSeg& a : active) {
      const ir::TensorId p =
          b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{a.first_row} * 4);
      prev = prev.valid() ? b.Concat(prev, p, 0) : p;
      const format::Shape fsh = Shape({width, 1});
      const ir::TensorId fr = b.View(f_rnn, fsh, ViewStrides(fd.nb[0], fd.nb[1], 0, fsh),
                                     std::uint64_t{a.seg_idx} * fd.nb[1]);
      frnn_batch = frnn_batch.valid() ? b.Concat(frnn_batch, fr, 1) : fr;
    }
    ir::TensorId state = b.Fill(Shape({rank, s_count}), 0.0F);
    const ir::TensorId ones = b.Fill(Shape({rank, s_count}), 1.0F);
    std::vector<ir::TensorId> step_logits;
    step_logits.reserve(steps);
    for (std::uint32_t i = 0; i < steps; ++i) {
      ir::TensorId h_i{};
      for (const ActiveSeg& a : active) {
        const format::Shape hsh = Shape({width, 1});
        const ir::TensorId h =
            b.View(rows, hsh, ViewStrides(rd.nb[0], rd.nb[1], 0, hsh), (a.col0 + i) * rd.nb[1]);
        h_i = h_i.valid() ? b.Concat(h_i, h, 1) : h;
      }
      const ir::TensorId tok_emb = b.GetRows(f.Weight(kMarkovW1), prev);
      const ir::TensorId rnn_in =
          b.Concat(b.Concat(b.Concat(state, tok_emb, 0), h_i, 0), frnn_batch, 0);
      const ir::TensorId raw = b.Add(b.MatMul(f.Weight(kRnnProj), rnn_in), rnn_bias);
      const ir::TensorId gate = b.Unary(slice_band(raw, 0, s_count), ir::UnaryFn::kSigmoid);
      const ir::TensorId cand = b.Unary(slice_band(raw, 1, s_count), ir::UnaryFn::kTanh);
      const ir::TensorId latent = b.Unary(slice_band(raw, 2, s_count), ir::UnaryFn::kTanh);
      state = b.Add(b.Mul(gate, state), b.Mul(b.Sub(ones, gate), cand));
      ir::TensorId logits_i{};
      if (folded) {
        ir::TensorId base_i{};
        const format::Shape bsh = Shape({vocab, 1});
        for (const ActiveSeg& a : active) {
          const ir::TensorId col =
              b.View(base_logits, bsh, ViewStrides(bld.nb[0], bld.nb[1], 0, bsh),
                     (a.col0 + i) * bld.nb[1]);
          base_i = base_i.valid() ? b.Concat(base_i, col, 1) : col;
        }
        const ir::TensorId bias_i = b.Add(b.MatMul(f.Weight(kMarkovFoldWeight), latent), fold_bias);
        logits_i = apply_scale_softcap(b.Add(base_i, bias_i));
      } else {
        const ir::TensorId delta_h = b.Add(b.MatMul(f.Weight(kHiddenOut), latent), hout_bias);
        logits_i = apply_head(b.Add(h_i, delta_h));
      }
      step_logits.push_back(logits_i);
      if (i + 1 < steps) prev = b.Argmax(logits_i, ir::ArgmaxNan::kIgnore);
    }
    if (s_count == 1) {
      ir::TensorId joined{};
      for (const ir::TensorId& l : step_logits) {
        joined = joined.valid() ? b.Concat(joined, l, 1) : l;
      }
      return joined;
    }
    const format::Shape lsh = Shape({vocab, 1});
    ir::TensorId joined{};
    for (std::uint64_t si = 0; si < s_count; ++si) {
      for (std::uint32_t i = 0; i < steps; ++i) {
        const ir::TensorDesc ld = Desc(b, step_logits[i]);
        const ir::TensorId col =
            b.View(step_logits[i], lsh, ViewStrides(ld.nb[0], ld.nb[1], 0, lsh), si * ld.nb[1]);
        joined = joined.valid() ? b.Concat(joined, col, 1) : col;
      }
    }
    return joined;
  }

  ir::TensorId joined{};
  for (const ActiveSeg& a : active) {
    b.SetOwner(static_cast<std::uint8_t>(a.seg_idx));
    ir::TensorId prev =
        b.View(f.step.Tokens(), Shape({1}), {4, 4, 4, 4}, std::uint64_t{a.first_row} * 4);
    const format::Shape fsh = Shape({width, 1});
    const ir::TensorId fr = b.View(f_rnn, fsh, ViewStrides(fd.nb[0], fd.nb[1], 0, fsh),
                                   std::uint64_t{a.seg_idx} * fd.nb[1]);
    ir::TensorId state = b.Fill(Shape({rank, 1}), 0.0F);
    const ir::TensorId ones = b.Fill(Shape({rank, 1}), 1.0F);
    ir::TensorId seg_logits{};
    for (std::uint32_t i = 0; i < a.outputs; ++i) {
      const format::Shape hsh = Shape({width, 1});
      const ir::TensorId h_i =
          b.View(rows, hsh, ViewStrides(rd.nb[0], rd.nb[1], 0, hsh), (a.col0 + i) * rd.nb[1]);
      const ir::TensorId tok_emb = b.GetRows(f.Weight(kMarkovW1), prev);
      const ir::TensorId rnn_in = b.Concat(b.Concat(b.Concat(state, tok_emb, 0), h_i, 0), fr, 0);
      const ir::TensorId raw = b.Add(b.MatMul(f.Weight(kRnnProj), rnn_in), rnn_bias);
      const ir::TensorId gate = b.Unary(slice_band(raw, 0, 1), ir::UnaryFn::kSigmoid);
      const ir::TensorId cand = b.Unary(slice_band(raw, 1, 1), ir::UnaryFn::kTanh);
      const ir::TensorId latent = b.Unary(slice_band(raw, 2, 1), ir::UnaryFn::kTanh);
      state = b.Add(b.Mul(gate, state), b.Mul(b.Sub(ones, gate), cand));
      ir::TensorId logits_i{};
      if (folded) {
        const format::Shape bsh = Shape({vocab, 1});
        const ir::TensorId base_i = b.View(
            base_logits, bsh, ViewStrides(bld.nb[0], bld.nb[1], 0, bsh), (a.col0 + i) * bld.nb[1]);
        const ir::TensorId bias_i = b.Add(b.MatMul(f.Weight(kMarkovFoldWeight), latent), fold_bias);
        logits_i = apply_scale_softcap(b.Add(base_i, bias_i));
      } else {
        const ir::TensorId delta_h = b.Add(b.MatMul(f.Weight(kHiddenOut), latent), hout_bias);
        logits_i = apply_head(b.Add(h_i, delta_h));
      }
      seg_logits = seg_logits.valid() ? b.Concat(seg_logits, logits_i, 1) : logits_i;
      if (i + 1 < a.outputs) prev = b.Argmax(logits_i, ir::ArgmaxNan::kIgnore);
    }
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, seg_logits, 1) : seg_logits;
  }
  return joined;
}

bool HeadGathers(const Instance& in) { return in.params.Flag("gather"); }

std::expected<FragmentOut, std::string> HeadEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const bool gather = f.instance.params.Flag("gather");
  if (!gather && f.step.outputs() != f.step.rows()) {
    return std::unexpected("a head of every row in a step whose rows are not all outputs");
  }
  // Its rows, unless it reads every row or what came before narrowed the
  // stream to them.
  const ir::TensorId rows =
      gather && !f.narrowed ? b.GetRows(f.stream, f.step.OutputRows()) : f.stream;
  // A prefix of the weight's rows.
  ir::TensorId weight = f.Weight(kHeadWeight);
  const auto prefix = static_cast<std::uint64_t>(f.instance.params.Int("rows"));
  const bool decision_selected = f.step.segments().size() == 1 && f.step.segments()[0].decision &&
                                 f.step.segments()[0].label_count > 0;
  if (decision_selected) {
    if (prefix != 0) {
      return std::unexpected("decision label selection cannot be combined with head rows prefix");
    }
    const ir::TensorDesc base_wd = Desc(b, weight);
    if (ir::UnitBytes(base_wd.format) == 0) {
      return std::unexpected("decision label selection requires a single-part head weight");
    }
    weight = b.GetRows(weight, f.step.LabelIds(0));
  }
  const ir::TensorDesc wd = Desc(b, weight);
  if (prefix > wd.ne(1)) return std::unexpected("head rows exceed the weight's vocabulary");
  bool slice_logits = false;
  if (prefix != 0 && prefix < wd.ne(1)) {
    if (ir::UnitBytes(wd.format) != 0) {
      const format::Shape shape = Shape({wd.ne(0), prefix});
      weight = b.View(weight, shape, ViewStrides(wd.nb[0], wd.nb[1], 0, shape), 0);
    } else {
      // Multi-part weights (e.g. affine) cannot be sliced by IR View;
      // slice the dense F32 logits after Linear instead.
      slice_logits = true;
    }
  }
  // Of a head wider than its tokenizer, the rows a greedy choice reads: none
  // past the tokenizer's vocabulary (f.vocabulary, RE-050), so a padding row
  // never wins on the device. A selected head's rows are mapped IDs, and a
  // drafter's Markov head proposes over its whole vocabulary (its target
  // verifies every proposal).
  const std::uint64_t kept = prefix != 0 ? prefix : wd.ne(1);
  const float scale = F32(f.instance.params.Real("scale"));
  if (f.instance.params.Flag("markov_rnn")) {
    if (slice_logits) {
      return std::unexpected("markov_rnn head cannot slice a multi-part weight");
    }
    auto logits = MarkovRnn(f, weight, rows, scale);
    if (!logits) return std::unexpected(logits.error());
    FragmentOut out{.stream = f.stream, .logits = *logits};
    if (f.step.greedy()) out.greedy = b.Argmax(*logits, ir::ArgmaxNan::kIgnore);
    return out;
  }
  const std::uint64_t bound = f.vocabulary != 0 && f.vocabulary < kept &&
                                      !f.instance.params.Flag("selected") &&
                                      !f.instance.params.Flag("markov")
                                  ? f.vocabulary
                                  : 0;
  ir::TensorId logits = Linear(b, weight, rows);
  if (f.instance.params.Int("bias_width") != 0) {
    if (Desc(b, f.Weight(kOutputBias)).ne(0) != kept)
      return std::unexpected("output bias width differs from the projected rows");
    logits = b.Add(logits, b.Reshape(NormScale(b, f.Weight(kOutputBias)), Shape({kept, 1})));
  }
  if (slice_logits) {
    const ir::TensorDesc ld = Desc(b, logits);
    const format::Shape shape = Shape({prefix, ld.ne(1)});
    logits = b.Cont(b.View(logits, shape, ViewStrides(ld.nb[0], ld.nb[1], 0, shape), 0));
  }
  if (scale != 1.0F) logits = b.Scale(logits, scale);
  const auto apply_softcap = [&](ir::TensorId t) {
    if (!f.instance.stage.softcap.has_value()) return t;
    const float cap = F32(*f.instance.stage.softcap);
    t = b.Scale(t, 1.0F / cap);
    t = b.Unary(t, ir::UnaryFn::kTanh);
    return b.Scale(t, cap);
  };
  if (f.instance.params.Flag("markov")) {
    auto markov = Markov(f, logits, rows);
    if (!markov) return std::unexpected(markov.error());
    FragmentOut out{.stream = f.stream, .logits = markov->logits};
    if (markov->confidence.valid()) out.confidence = markov->confidence;
    if (f.step.greedy()) out.greedy = b.Argmax(markov->logits, ir::ArgmaxNan::kIgnore);
    return out;
  }
  logits = apply_softcap(logits);
  if (f.instance.params.Int("lilicorr_topk") != 0) {
    FragmentOut out{.stream = f.stream, .logits = logits};
    if (f.step.greedy()) {
      auto walked = LiLiCorrWalk(f, logits, rows, kLiLiCorrBaseRole);
      if (!walked) return std::unexpected(walked.error());
      out.greedy = *walked;
    }
    return out;
  }
  if (f.instance.params.Int("selector_top_k") != 0) {
    FragmentOut out{.stream = f.stream, .logits = logits};
    if (f.step.greedy()) {
      auto walked = SelectorWalk(f, logits, rows);
      if (!walked) return std::unexpected(walked.error());
      out.greedy = walked->greedy;
      out.confidence = walked->confidence;
    }
    return out;
  }
  FragmentOut out{.stream = f.stream, .logits = logits};
  if (f.instance.params.Flag("confidence")) {
    const ir::TensorDesc cpd = Desc(b, f.Weight(kConfProj));
    if (cpd.ne(0) != f.instance.stage.width || cpd.ne(1) != 1) {
      return std::unexpected("conf_proj width must equal stage width without markov");
    }
    const ir::TensorId conf_inp =
        f.carry.valid()
            ? (gather && !f.narrowed ? b.GetRows(f.carry, f.step.OutputRows()) : f.carry)
            : rows;
    const ir::TensorDesc cd = Desc(b, conf_inp);
    if (cd.ne(0) != f.instance.stage.width || cd.ne(1) != Desc(b, logits).ne(1)) {
      return std::unexpected("conf_inp shape must match stage width and step outputs");
    }
    ir::TensorId c = b.MatMul(f.Weight(kConfProj), conf_inp);
    if (f.instance.params.Flag("confidence_bias")) {
      c = b.Add(c, NormScale(b, f.Weight(kConfProjBias)));
    }
    out.confidence = b.Unary(c, ir::UnaryFn::kSigmoid);
  }
  if (HeadFeatures(f.instance) != 0)
    out.features = Linear(b, f.Weight(kHeadProjection), rows, HeadFeatures(f.instance));
  if (f.step.greedy()) {
    // A verify's or a draft's tokens as GGML's argmax computes them where
    // the head says so (native_argmax); else as the host's greedy pick (a
    // NaN row's first column).
    const bool native =
        f.instance.params.Flag("native_argmax") &&
        (f.step.phase() == planner::Phase::kVerify || f.step.phase() == planner::Phase::kDraft ||
         std::ranges::any_of(f.step.segments(), [](const SegmentRows& s) {
           return s.origin_phase == planner::Phase::kVerify;
         }));
    // A bounded head's choices read each row's first `bound` logits in
    // place: a view of the head's rows at their own stride, which the argmax
    // reads row-strided (no copy, however many rows). The product and its
    // logits are the whole head's, unchanged.
    ir::TensorId choices = logits;
    if (bound != 0) {
      const ir::TensorDesc ld = Desc(b, logits);
      const format::Shape shape = Shape({bound, ld.ne(1)});
      choices = b.View(logits, shape, ViewStrides(ld.nb[0], ld.nb[1], 0, shape), 0);
    }
    out.greedy = b.Argmax(choices, native ? ir::ArgmaxNan::kIgnore : ir::ArgmaxNan::kFirstColumn);
    // A sampled step's draws over the same rows (T6a-2): a record a row
    // from its own parameters and key, a greedy segment's at temperature
    // 0, beside the argmax its greedy segments return.
    if (f.step.sampled()) {
      if (f.instance.params.Flag("selected"))
        return std::unexpected("a selected head's rows are mapped IDs: it does not sample");
      out.sampled = b.Sample(choices, f.step.SampleRows(), {.kind = ir::SampleKind::kRows});
    }
    // A selected head's rows to their tokens.
    if (f.instance.params.Flag("selected")) {
      out.greedy =
          b.Reshape(b.GetRows(f.Weight(kHeadIds), out.greedy), Shape({b.tensor(out.greedy).ne(0)}));
    }
  }
  return out;
}

std::expected<void, std::string> HeadReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  std::span<const float> w = io.weights.at(kHeadWeight);
  std::uint64_t vocab = w.size() / width;
  // A prefix of the weight's rows.
  const auto prefix = static_cast<std::uint64_t>(in.params.Int("rows"));
  if (prefix > vocab) return std::unexpected("head rows exceed the weight's vocabulary");
  if (prefix != 0 && prefix < vocab) {
    vocab = prefix;
    w = w.first(vocab * width);
  }
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("head reference: a stream of another shape");
  }
  // Each segment's last `outputs` rows, in row order (every row when it
  // does not gather).
  const bool gather = in.params.Flag("gather");
  std::vector<double> selected;
  std::uint64_t first = 0;
  for (const RefSegment& s : io.segments) {
    if (!gather && s.outputs != s.rows) {
      return std::unexpected("head reference: rows that are not all outputs");
    }
    for (std::uint64_t i = s.rows - s.outputs; i < s.rows; ++i) {
      const auto row = std::span(io.stream).subspan((first + i) * width, width);
      selected.insert(selected.end(), row.begin(), row.end());
    }
    first += s.rows;
  }
  const auto pick = [](std::span<const double> row, ir::ArgmaxNan nan) {
    std::size_t best = 0;
    bool found = false;
    for (std::size_t i = 0; i < row.size(); ++i) {
      if (nan == ir::ArgmaxNan::kIgnore) {
        if (!std::isnan(row[i]) && (!found || row[i] > row[best])) {
          best = i;
          found = true;
        }
      } else if (row[i] > row[best]) {
        best = i;
      }
    }
    return best;
  };
  if (in.params.Flag("markov_rnn")) {
    const bool folded = in.params.Flag("markov_folded");
    const std::span<const float> w1 = io.weights.at(kMarkovW1);
    const std::span<const float> rproj = io.weights.at(kRnnProj);
    const std::span<const float> rbias = io.weights.at(kRnnBias);
    const std::uint64_t rank = rbias.size() / 3;
    if (rank == 0 || rbias.size() != 3 * rank ||
        rproj.size() != ((2 * rank) + (2 * width)) * (3 * rank) ||
        io.side.size() != width * io.segments.size()) {
      return std::unexpected("head reference: markov_rnn weight or side shapes");
    }
    if (folded) {
      if (io.weights.at(kMarkovFoldWeight).size() != rank * vocab ||
          io.weights.at(kMarkovFoldBias).size() != vocab) {
        return std::unexpected("head reference: markov_folded weight or bias shapes");
      }
    } else if (io.weights.at(kHiddenOut).size() != rank * width ||
               io.weights.at(kHiddenOutBias).size() != width) {
      return std::unexpected("head reference: markov_rnn hidden_out shapes");
    }
    const double scale_val = in.params.Real("scale");
    io.logits.clear();
    io.tokens_out.clear();
    io.features_out.clear();
    std::uint64_t row0 = 0;
    std::uint64_t col = 0;
    for (std::size_t s = 0; s < io.segments.size(); ++s) {
      const RefSegment& seg = io.segments[s];
      if (seg.outputs == 0) {
        row0 += seg.rows;
        continue;
      }
      if (seg.outputs >= seg.rows) {
        return std::unexpected("head reference: markov_rnn outputs must follow anchor row");
      }
      std::vector<double> state(rank, 0.0);
      std::int64_t prev = io.tokens.at(row0);
      const std::span<const double> frnn = std::span(io.side).subspan(s * width, width);
      for (std::uint32_t i = 0; i < seg.outputs; ++i, ++col) {
        const std::span<const double> hi = std::span(selected).subspan(col * width, width);
        std::vector<double> rnn_in;
        rnn_in.reserve((2 * rank) + (2 * width));
        rnn_in.insert(rnn_in.end(), state.begin(), state.end());
        if (prev < 0 || (static_cast<std::uint64_t>(prev) * rank) + rank > w1.size()) {
          return std::unexpected("head reference: markov_rnn prev token out of range");
        }
        for (std::uint64_t j = 0; j < rank; ++j)
          rnn_in.push_back(static_cast<double>(w1[(static_cast<std::uint64_t>(prev) * rank) + j]));
        rnn_in.insert(rnn_in.end(), hi.begin(), hi.end());
        rnn_in.insert(rnn_in.end(), frnn.begin(), frnn.end());
        std::vector<double> raw = Product(rproj, (2 * rank) + (2 * width), 3 * rank, rnn_in);
        for (std::uint64_t j = 0; j < 3 * rank; ++j) raw[j] += static_cast<double>(rbias[j]);
        std::vector<double> latent(rank);
        for (std::uint64_t j = 0; j < rank; ++j) {
          const double g = 1.0 / (1.0 + std::exp(-raw[j]));
          const double c = std::tanh(raw[rank + j]);
          state[j] = (g * state[j]) + ((1.0 - g) * c);
          latent[j] = std::tanh(raw[(2 * rank) + j]);
        }
        std::vector<double> logits;
        if (folded) {
          logits = Product(w, width, vocab, hi);
          const std::vector<double> bias =
              Product(io.weights.at(kMarkovFoldWeight), rank, vocab, latent);
          const std::span<const float> fb = io.weights.at(kMarkovFoldBias);
          for (std::uint64_t j = 0; j < vocab; ++j) {
            logits[j] += bias[j] + static_cast<double>(fb[j]);
          }
        } else {
          const std::span<const float> hout = io.weights.at(kHiddenOut);
          const std::span<const float> hbias = io.weights.at(kHiddenOutBias);
          std::vector<double> delta_h = Product(hout, rank, width, latent);
          std::vector<double> h_eff(width);
          for (std::uint64_t j = 0; j < width; ++j)
            h_eff[j] = hi[j] + delta_h[j] + static_cast<double>(hbias[j]);
          logits = Product(w, width, vocab, h_eff);
        }
        if (scale_val != 1.0) {
          for (double& l : logits) l *= scale_val;
        }
        if (in.stage.softcap.has_value()) {
          const double cap = *in.stage.softcap;
          for (double& l : logits) l = cap * std::tanh(l / cap);
        }
        const std::size_t best = pick(logits, ir::ArgmaxNan::kIgnore);
        prev = static_cast<std::int64_t>(best);
        io.logits.insert(io.logits.end(), logits.begin(), logits.end());
        if (io.greedy) io.tokens_out.push_back(static_cast<std::int32_t>(best));
      }
      row0 += seg.rows;
    }
    return {};
  }
  io.logits = Product(w, width, vocab, selected);
  if (in.params.Int("bias_width") != 0) {
    const auto& bias = io.weights.at(kOutputBias);
    if (bias.size() != vocab) return std::unexpected("head reference: invalid bias width");
    for (std::size_t i = 0; i < io.logits.size(); ++i) io.logits[i] += bias[i % vocab];
  }
  const double scale = in.params.Real("scale");
  if (scale != 1.0) {
    for (double& l : io.logits) l *= scale;
  }
  if (in.params.Flag("markov")) {
    // Each segment's chain: its first token (anchor), then each output row's best.
    const bool conf = in.params.Flag("confidence");
    const bool conf_bias = in.params.Flag("confidence_bias");
    const std::span<const float> w1 = io.weights.at(kMarkovW1);
    const std::span<const float> w2 = io.weights.at(kMarkovW2);
    const std::uint64_t rank = w1.size() / vocab;
    const std::uint64_t n_out = selected.size() / width;
    std::span<const float> conf_proj{};
    double conf_b = 0.0;
    bool conf_with_markov = false;
    std::vector<double> conf_inp_vec;
    std::span<const double> conf_inp{};
    if (conf) {
      conf_proj = io.weights.at(kConfProj);
      if (conf_proj.size() != width + rank && conf_proj.size() != width) {
        return std::unexpected("head reference: conf_proj size must equal width or width + rank");
      }
      conf_with_markov = conf_proj.size() == width + rank;
      if (conf_bias) conf_b = static_cast<double>(io.weights.at(kConfProjBias).at(0));
      if (!io.carry.empty()) {
        if (gather) {
          std::uint64_t f0 = 0;
          for (const RefSegment& s : io.segments) {
            for (std::uint64_t i = s.rows - s.outputs; i < s.rows; ++i) {
              const auto row = std::span(io.carry).subspan((f0 + i) * width, width);
              conf_inp_vec.insert(conf_inp_vec.end(), row.begin(), row.end());
            }
            f0 += s.rows;
          }
          conf_inp = conf_inp_vec;
        } else {
          conf_inp = io.carry;
        }
      } else {
        conf_inp = selected;
      }
      if (conf_inp.size() != width * n_out) {
        return std::unexpected("head reference: conf_inp size must equal width * outputs");
      }
    }
    io.tokens_out.clear();
    io.features_out.clear();
    io.confidence_out.clear();
    std::uint64_t row0 = 0;
    std::uint64_t col = 0;
    for (const RefSegment& s : io.segments) {
      const std::uint32_t steps = gather ? s.outputs : s.rows;
      if (steps == 0) {
        row0 += s.rows;
        continue;
      }
      if (gather && s.outputs >= s.rows) {
        return std::unexpected("head reference: gathered Markov outputs must follow anchor row");
      }
      std::int64_t prev = io.tokens.at(row0);
      for (std::uint32_t i = 0; i < steps; ++i, ++col) {
        if (prev < 0 || std::cmp_greater_equal(prev, vocab)) {
          return std::unexpected("head reference: a Markov token past the vocabulary");
        }
        if (conf) {
          double dot = conf_b;
          for (std::uint64_t j = 0; j < width; ++j) {
            dot += static_cast<double>(conf_proj[j]) * conf_inp[(col * width) + j];
          }
          if (conf_with_markov) {
            for (std::uint64_t k = 0; k < rank; ++k) {
              dot += static_cast<double>(conf_proj[width + k]) *
                     static_cast<double>(w1[(static_cast<std::uint64_t>(prev) * rank) + k]);
            }
          }
          io.confidence_out.push_back(1.0 / (1.0 + std::exp(-dot)));
        }
        double* row = &io.logits[col * vocab];
        for (std::uint64_t v = 0; v < vocab; ++v) {
          double bias = 0.0;
          for (std::uint64_t k = 0; k < rank; ++k) {
            bias += static_cast<double>(w2[(v * rank) + k]) *
                    static_cast<double>(w1[(static_cast<std::uint64_t>(prev) * rank) + k]);
          }
          row[v] += bias;
          if (in.stage.softcap.has_value()) {
            const double cap = *in.stage.softcap;
            row[v] = cap * std::tanh(row[v] / cap);
          }
        }
        const std::size_t best = pick({row, vocab}, ir::ArgmaxNan::kIgnore);
        prev = static_cast<std::int64_t>(best);
        if (io.greedy) io.tokens_out.push_back(static_cast<std::int32_t>(best));
      }
      row0 += s.rows;
    }
    return {};
  }
  if (in.stage.softcap.has_value()) {
    const double cap = *in.stage.softcap;
    for (double& l : io.logits) l = cap * std::tanh(l / cap);
  }
  if (const auto k = static_cast<std::uint64_t>(in.params.Int("selector_top_k")); k != 0) {
    // Each segment's walk: its anchor (its first row's token), then each
    // output row's best-scored candidate and top-K softmax confidence.
    io.tokens_out.clear();
    io.features_out.clear();
    io.confidence_out.clear();
    if (!io.greedy) return {};
    const std::span<const float> hidden = io.weights.at(kSelectorHidden);
    const std::span<const float> prev_table = io.weights.at(kSelectorPrev);
    const std::span<const float> next_table = io.weights.at(kSelectorNext);
    const std::uint64_t rank = hidden.size() / width;
    if (rank == 0 || prev_table.size() != rank * vocab || next_table.size() != rank * vocab ||
        k > vocab)
      return std::unexpected("head reference: a candidate selector's tables");
    const std::vector<double> gates = Product(hidden, width, rank, selected);
    std::uint64_t row0 = 0;
    std::uint64_t col = 0;
    std::vector<std::size_t> order(vocab);
    for (const RefSegment& s : io.segments) {
      if (s.outputs == 0) {
        row0 += s.rows;
        continue;
      }
      if (s.outputs >= s.rows) return std::unexpected("head reference: a selector's anchor row");
      std::int64_t prev = io.tokens.at(row0);
      for (std::uint32_t i = 0; i < s.outputs; ++i, ++col) {
        if (prev < 0 || std::cmp_greater_equal(prev, vocab))
          return std::unexpected("head reference: a selector token past the vocabulary");
        const std::span<const double> row = std::span(io.logits).subspan(col * vocab, vocab);
        std::ranges::iota(order, std::size_t{0});
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k),
                          order.end(), [&](std::size_t a, std::size_t b) {
                            return row[a] > row[b] || (row[a] == row[b] && a < b);
                          });
        double best = -std::numeric_limits<double>::infinity();
        std::size_t chosen = order[0];
        std::vector<double> cand_scores(k);
        for (std::uint64_t c = 0; c < k; ++c) {
          const std::size_t t = order[c];
          double score = row[t];
          for (std::uint64_t j = 0; j < rank; ++j) {
            score +=
                static_cast<double>(prev_table[(static_cast<std::uint64_t>(prev) * rank) + j]) *
                gates[(col * rank) + j] * static_cast<double>(next_table[(t * rank) + j]);
          }
          cand_scores[c] = score;
          if (score > best || (score == best && t < chosen)) {
            best = score;
            chosen = t;
          }
        }
        if (k >= 2U) {
          constexpr double kSelectorScoreScale = 1.0;
          double denom = 0.0;
          for (const double s_val : cand_scores) {
            denom += std::exp((s_val - best) * kSelectorScoreScale);
          }
          io.confidence_out.push_back(denom > 0.0 ? (1.0 / denom) : 0.0);
        } else {
          double max_logit = row[0];
          for (const double v : row) max_logit = std::max(max_logit, v);
          double denom = 0.0;
          for (const double v : row) denom += std::exp(v - max_logit);
          io.confidence_out.push_back(denom > 0.0 ? (std::exp(row[chosen] - max_logit) / denom)
                                                  : 0.0);
        }
        prev = static_cast<std::int64_t>(chosen);
        io.tokens_out.push_back(static_cast<std::int32_t>(chosen));
      }
      row0 += s.rows;
    }
    return {};
  }
  if (in.params.Int("lilicorr_topk") != 0) {
    return LiLiCorrReference(io, io.logits, selected, vocab, kLiLiCorrBaseRole);
  }
  io.features_out.clear();
  io.confidence_out.clear();
  if (in.params.Flag("confidence")) {
    const std::span<const float> conf_proj = io.weights.at(kConfProj);
    if (conf_proj.size() != width) {
      return std::unexpected("head reference: conf_proj size must equal width without markov");
    }
    const double conf_b = in.params.Flag("confidence_bias")
                              ? static_cast<double>(io.weights.at(kConfProjBias).at(0))
                              : 0.0;
    std::vector<double> conf_inp_vec;
    std::span<const double> conf_inp{};
    if (!io.carry.empty()) {
      if (gather) {
        std::uint64_t f0 = 0;
        for (const RefSegment& s : io.segments) {
          for (std::uint64_t i = s.rows - s.outputs; i < s.rows; ++i) {
            const auto row = std::span(io.carry).subspan((f0 + i) * width, width);
            conf_inp_vec.insert(conf_inp_vec.end(), row.begin(), row.end());
          }
          f0 += s.rows;
        }
        conf_inp = conf_inp_vec;
      } else {
        conf_inp = io.carry;
      }
    } else {
      conf_inp = selected;
    }
    const std::uint64_t n_out = selected.size() / width;
    if (conf_inp.size() != width * n_out) {
      return std::unexpected("head reference: conf_inp size must equal width * outputs");
    }
    for (std::uint64_t r = 0; r < n_out; ++r) {
      double dot = conf_b;
      for (std::uint64_t j = 0; j < width; ++j) {
        dot += static_cast<double>(conf_proj[j]) * conf_inp[(r * width) + j];
      }
      io.confidence_out.push_back(1.0 / (1.0 + std::exp(-dot)));
    }
  }
  if (HeadFeatures(in) != 0) {
    io.features_out = Product(io.weights.at(kHeadProjection), width, HeadFeatures(in), selected);
  }
  io.tokens_out.clear();
  if (io.greedy) {
    const bool mapped = in.params.Flag("selected");
    for (std::size_t r = 0; r < io.logits.size() / vocab; ++r) {
      const std::size_t best = pick(std::span(io.logits).subspan(r * vocab, vocab), io.greedy_nan);
      io.tokens_out.push_back(mapped ? static_cast<std::int32_t>(io.weights.at(kHeadIds).at(best))
                                     : static_cast<std::int32_t>(best));
    }
  }
  return {};
}

std::expected<SpatialShape, std::string> RmsSpatialShape(const Instance& instance,
                                                         SpatialShape shape,
                                                         std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  const auto explicit_width = instance.params.Int("channels");
  const auto width =
      explicit_width == 0 ? instance.stage.width : static_cast<std::uint64_t>(explicit_width);
  if (auxiliary || shape.channels != width || !instance.def->shapes(instance))
    return std::unexpected("spatial norm input or auxiliary differs");
  return shape;
}

std::expected<SpatialShape, std::string> EmbeddingSpatialShape(
    const Instance& instance, SpatialShape shape, std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (instance.site != Site::kLayer || instance.params.Real("scale") != 1.0 || auxiliary ||
      shape.width != 1 || shape.channels != 1 || shape.images == 0 ||
      !SpatialElements({1, shape.height, instance.stage.width, shape.images}))
    return std::unexpected("spatial token embedding requires unit-scale row IDs");
  if (instance.params.Flag("norm_weight"))
    return std::unexpected("spatial token embedding has no weighted norm");
  return SpatialShape{1, shape.height, instance.stage.width, shape.images};
}

std::expected<void, std::string> EmbeddingSpatialReference(SpatialRefIO& io) {
  auto out = ValidateSpatialReference(io);
  if (!out) return std::unexpected(out.error());
  RefIO ref{.instance = &io.instance};

  std::span<const float> table;
  if (!io.kernel.empty()) {
    table = io.kernel;
  } else if (io.weights.size() == 1) {
    table = io.weights[0];
  }
  if (table.size() < out->channels || table.size() % out->channels != 0)
    return std::unexpected("spatial embedding reference table differs");
  const auto vocab = table.size() / out->channels;
  ref.segments = {{.rows = static_cast<std::uint32_t>(io.shape.height * io.shape.images)}};
  ref.tokens.reserve(io.input.size());
  for (double v : io.input) {
    if (!std::isfinite(v) || v < 0 || v != std::trunc(v) || static_cast<std::uint64_t>(v) >= vocab)
      return std::unexpected("spatial embedding token ID lies outside vocabulary");
    ref.tokens.push_back(static_cast<std::int32_t>(v));
  }
  ref.weights = {{table.begin(), table.end()}};
  if (auto r = io.instance.def->reference(ref); !r) return r;
  io.output = FromChannelRows(ref.stream, *out);
  return {};
}
const SpatialOps kNormRmsSpatial{.infer_shape = RmsSpatialShape,
                                 .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                                 .reference = RunSpatialStreamReference<>,
                                 // The channel-rows adapter's nodes and a
                                 // per-head norm's cont, two reshapes, norm,
                                 // convert, optional scale and mul.
                                 .max_nodes = 15};
const SpatialOps kEmbeddingTokenSpatial{
    .infer_shape = EmbeddingSpatialShape,
    .emit = EmitSpatialStream<SpatialStreamLayout::kWhcn, SpatialStreamLayout::kChannelRows>,
    .reference = EmbeddingSpatialReference,
    .max_nodes = 6,
    .input_encoding = format::Encoding::kI32};

}  // namespace

const ComponentDef& NormRms() {
  static const ComponentDef def{
      .kind = "norm.rms",
      .version = 1,
      .row_local = true,
      .params = kNormParams,
      .roles = kNormRoles,
      .shapes = NormShapes,

      .spatial = &kNormRmsSpatial,
      .emit = NormEmit,
      .reference = NormReference,
  };
  return def;
}

namespace {
std::expected<SpatialShape, std::string> ScaleSpatialShape(const Instance& /*in*/,
                                                           SpatialShape shape,
                                                           std::optional<SpatialShape> auxiliary) {
  if (auxiliary || !SpatialElements(shape))
    return std::unexpected("scale.learned takes one bounded spatial tensor");
  return shape;
}
}  // namespace
const SpatialOps kScaleSpatial{.infer_shape = ScaleSpatialShape,
                               .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                               .reference = RunSpatialStreamReference<>,
                               .max_nodes = 4};

const ComponentDef& ScaleLearned() {
  static const ComponentDef def{
      .kind = "scale.learned",
      .version = 1,
      .row_local = true,
      .roles = kScaleRoles,
      .shapes = ScaleShapes,
      .spatial = &kScaleSpatial,
      .emit = ScaleEmit,
      .reference = ScaleReference,
  };
  return def;
}

const ComponentDef& EmbeddingToken() {
  static const ComponentDef def{
      .kind = "embedding.token",
      .version = 1,
      .row_local = true,
      .side_media_rows = true,
      .params = kEmbeddingParams,
      .roles = kEmbeddingRoles,
      .shapes = EmbeddingShapes,

      .spatial = &kEmbeddingTokenSpatial,
      .emit = EmbeddingEmit,
      .reference = EmbeddingReference,
      .side_rows = EmbeddingRows,
      .side_count = EmbeddingCount,
  };
  return def;
}

const ComponentDef& EmbeddingProjected() {
  static const ComponentDef def{
      .kind = "embedding.projected",
      .version = 1,
      .params = kProjectedParams,
      .roles = kProjectedRoles,
      .shapes = ProjectedShapes,
      .state = ProjectedState,
      .max_state_tensors = 1,

      .emit = ProjectedEmit,
      .reference = ProjectedReference,
  };
  return def;
}

const ComponentDef& HeadLinear() {
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"weight"}, std::string_view{"projection"}, std::string_view{"markov_w1"},
      std::string_view{"markov_w2"}};
  static constexpr std::array<std::string_view, 1> kI16ProductRoles{"weight"};
  static constexpr std::array kAffineEncodings{format::Encoding::kAffine};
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
      NumericalSite{.semantic = "product.bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = kAffineEncodings},
  };
  static const ComponentDef def{
      .kind = "head.linear",
      .version = 1,
      .row_local = true,
      .params = kHeadParams,
      .roles = kHeadRoles,
      .numerical = kNumericalSites,
      .shapes = HeadShapes,

      .splits = kHeadSplits,

      .gathers = HeadGathers,
      .emit = HeadEmit,
      .reference = HeadReference,
  };
  return def;
}

}  // namespace llmp::components::defs
