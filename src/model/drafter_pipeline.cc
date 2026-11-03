// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/drafter_pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "ir/builder.h"
#include "kernels/reference/exec.h"

namespace llmp::model {
namespace {

namespace ref = kernels::reference;

bool BindF32Weight(ref::Executor& exec, ir::TensorId id, std::span<const float> data) {
  if (!id.valid()) return true;
  const std::array<ref::PartView, 1> parts = {
      ref::PartView{.role = format::PartRole::kData, .bytes = std::as_bytes(data)}};
  return exec.Bind(id, parts).has_value();
}

}  // namespace

std::expected<Eagle3FeatureFusionGraph, std::string> BuildEagle3FeatureFusionGraph(
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc, float eps) {
  if (hidden_size == 0 || num_aux_layers == 0) {
    return std::unexpected("invalid dimensions for BuildEagle3FeatureFusionGraph");
  }
  const std::uint64_t h = hidden_size;
  const std::uint64_t total_in = static_cast<std::uint64_t>(hidden_size) * num_aux_layers;

  ir::Builder b;
  const ir::TensorId aux_hidden_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({total_in, 1})), "aux_hidden");
  const ir::TensorId token_embed_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({h, 1})), "token_embed");

  ir::TensorId eff_aux = aux_hidden_in;
  ir::TensorId input_norm_w{};
  if (norm_before_fc) {
    input_norm_w = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({total_in})),
                            {.stage = 0, .component = 0, .role = 0}, "eagle3.input_norm");
    eff_aux = b.Mul(b.RmsNorm(aux_hidden_in, eps), input_norm_w);
  }

  const ir::TensorId fc_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({total_in, h})),
               {.stage = 0, .component = 0, .role = 1}, "eagle3.fc");
  const ir::TensorId fc_out = b.MatMul(fc_w, eff_aux);

  const ir::TensorId input_ln_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({h})),
               {.stage = 0, .component = 0, .role = 2}, "eagle3.input_ln");
  const ir::TensorId hidden_norm_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({h})),
               {.stage = 0, .component = 0, .role = 3}, "eagle3.hidden_norm");

  const ir::TensorId norm_embed = b.Mul(b.RmsNorm(token_embed_in, eps), input_ln_w);
  const ir::TensorId norm_fc = b.Mul(b.RmsNorm(fc_out, eps), hidden_norm_w);
  const ir::TensorId fused_out = b.Concat(norm_embed, norm_fc, 0);
  b.Output(fused_out);

  auto finished = std::move(b).Finish();
  if (!finished) {
    return std::unexpected(
        std::format("BuildEagle3FeatureFusionGraph failed: {}", finished.error().detail));
  }
  return Eagle3FeatureFusionGraph{
      .graph = std::move(*finished),
      .aux_hidden_in = aux_hidden_in,
      .token_embed_in = token_embed_in,
      .input_norm_w = input_norm_w,
      .fc_w = fc_w,
      .input_ln_w = input_ln_w,
      .hidden_norm_w = hidden_norm_w,
      .fused_out = fused_out,
  };
}

std::expected<std::vector<float>, std::string> ExecuteEagle3FeatureFusionGraph(
    std::span<const float> aux_hidden_states, std::span<const float> input_norm_weight,
    std::span<const float> fc_weight, std::span<const float> token_embed,
    std::span<const float> input_layernorm_weight, std::span<const float> hidden_norm_weight,
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc, float eps) {
  const std::size_t total_in = static_cast<std::size_t>(hidden_size) * num_aux_layers;
  if (hidden_size == 0 || num_aux_layers == 0 || aux_hidden_states.size() < total_in ||
      fc_weight.size() < static_cast<std::size_t>(hidden_size) * total_in ||
      token_embed.size() < hidden_size || input_layernorm_weight.size() < hidden_size ||
      hidden_norm_weight.size() < hidden_size) {
    return std::unexpected("invalid buffer sizes for ExecuteEagle3FeatureFusionGraph");
  }
  const bool use_in_norm = norm_before_fc && input_norm_weight.size() >= total_in;
  auto built = BuildEagle3FeatureFusionGraph(hidden_size, num_aux_layers, use_in_norm, eps);
  if (!built) return std::unexpected(built.error());

  auto exec = ref::Executor::Create(built->graph);
  if (!exec) return std::unexpected(exec.error().detail);

  if (use_in_norm &&
      !BindF32Weight(*exec, built->input_norm_w, input_norm_weight.subspan(0, total_in))) {
    return std::unexpected("failed to bind eagle3 input_norm_weight");
  }
  if (!BindF32Weight(*exec, built->fc_w,
                     fc_weight.subspan(0, static_cast<std::size_t>(hidden_size) * total_in)) ||
      !BindF32Weight(*exec, built->input_ln_w, input_layernorm_weight.subspan(0, hidden_size)) ||
      !BindF32Weight(*exec, built->hidden_norm_w, hidden_norm_weight.subspan(0, hidden_size))) {
    return std::unexpected("failed to bind eagle3 weights");
  }
  if (!exec->BindValues(built->aux_hidden_in, aux_hidden_states.subspan(0, total_in)) ||
      !exec->BindValues(built->token_embed_in, token_embed.subspan(0, hidden_size))) {
    return std::unexpected("failed to bind eagle3 inputs");
  }
  if (auto ran = exec->Run(); !ran) {
    return std::unexpected(ran.error().detail);
  }
  auto vals = exec->Values(built->fused_out);
  if (!vals) return std::unexpected(vals.error().detail);
  return std::vector<float>(vals->begin(), vals->end());
}


std::expected<DFlash2DynamicConvGraph, std::string> BuildDFlash2DynamicConvGraph(
    std::uint32_t num_tokens, std::uint32_t hidden_size, std::uint32_t factor_dim,
    std::uint32_t kernel_size, std::uint32_t group_size) {
  if (num_tokens == 0 || hidden_size == 0 || factor_dim == 0 || kernel_size == 0 ||
      group_size == 0 || (hidden_size % group_size) != 0) {
    return std::unexpected("invalid dimensions for BuildDFlash2DynamicConvGraph");
  }
  const std::uint32_t num_groups = hidden_size / group_size;
  const std::uint32_t expected_single = num_groups * kernel_size;
  const std::uint32_t expected_dual = 2U * num_groups * kernel_size;
  if (factor_dim != expected_single && factor_dim != expected_dual) {
    return std::unexpected("BuildDFlash2DynamicConvGraph factor_dim mismatch");
  }

  const std::uint64_t h = hidden_size;
  const std::uint64_t rows = num_tokens;
  const std::uint64_t fdim = factor_dim;
  const std::uint64_t gsize = group_size;
  const std::uint64_t ngroups = num_groups;

  ir::Builder b;
  const ir::TensorId input_seq =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({h, rows})), "conv.input");
  const ir::TensorId base_kernel_w = b.Weight(
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({h, 2ULL * kernel_size})),
      {.stage = 0, .component = 0, .role = 0}, "conv.base_kernel");
  const ir::TensorId kernel_proj_w = b.Weight(
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({h, fdim})),
      {.stage = 0, .component = 0, .role = 1}, "conv.kernel_proj");

  const ir::TensorId p_all = b.MatMul(kernel_proj_w, input_seq);

  std::optional<ir::TensorId> sum_taps;
  for (std::uint32_t k = 0; k < kernel_size; ++k) {
    const ir::TensorId w0_row =
        b.Reshape(b.View(base_kernel_w, ir::ShapeOf({h, 1}),
                         {sizeof(float), h * sizeof(float), h * sizeof(float), h * sizeof(float)},
                         (static_cast<std::uint64_t>(k) * 2ULL) * h * sizeof(float)),
                  ir::ShapeOf({h}));
    const ir::TensorId w1_row =
        b.Reshape(b.View(base_kernel_w, ir::ShapeOf({h, 1}),
                         {sizeof(float), h * sizeof(float), h * sizeof(float), h * sizeof(float)},
                         (static_cast<std::uint64_t>(k) * 2ULL + 1ULL) * h * sizeof(float)),
                  ir::ShapeOf({h}));
    const ir::TensorId w0 = b.Repeat(w0_row, ir::ShapeOf({h, rows}));
    const ir::TensorId w1 = b.Repeat(w1_row, ir::ShapeOf({h, rows}));

    ir::TensorId dyn_w{};
    if (factor_dim == expected_dual) {
      const ir::TensorId p0_tap = b.Cont(
          b.View(p_all, ir::ShapeOf({1, ngroups, rows}),
                 {sizeof(float), static_cast<std::uint64_t>(kernel_size) * sizeof(float),
                  fdim * sizeof(float), fdim * rows * sizeof(float)},
                 static_cast<std::uint64_t>(k) * sizeof(float)));
      const ir::TensorId p1_tap = b.Cont(
          b.View(p_all, ir::ShapeOf({1, ngroups, rows}),
                 {sizeof(float), static_cast<std::uint64_t>(kernel_size) * sizeof(float),
                  fdim * sizeof(float), fdim * rows * sizeof(float)},
                 (static_cast<std::uint64_t>(expected_single) + k) * sizeof(float)));
      const ir::TensorId p0_expanded =
          b.Reshape(b.Repeat(p0_tap, ir::ShapeOf({gsize, ngroups, rows})), ir::ShapeOf({h, rows}));
      const ir::TensorId p1_expanded =
          b.Reshape(b.Repeat(p1_tap, ir::ShapeOf({gsize, ngroups, rows})), ir::ShapeOf({h, rows}));
      dyn_w = b.Add(b.Mul(w0, b.Scale(p0_expanded, 1.0F, 1.0F)), b.Mul(w1, p1_expanded));
    } else {
      const ir::TensorId p_tap = b.Cont(
          b.View(p_all, ir::ShapeOf({1, ngroups, rows}),
                 {sizeof(float), static_cast<std::uint64_t>(kernel_size) * sizeof(float),
                  fdim * sizeof(float), fdim * rows * sizeof(float)},
                 static_cast<std::uint64_t>(k) * sizeof(float)));
      const ir::TensorId p_expanded =
          b.Reshape(b.Repeat(p_tap, ir::ShapeOf({gsize, ngroups, rows})), ir::ShapeOf({h, rows}));
      dyn_w = b.Add(w0, b.Mul(w1, p_expanded));
    }

    ir::TensorId shifted_x{};
    if (k == 0) {
      shifted_x = input_seq;
    } else if (k < num_tokens) {
      const std::uint64_t valid_rows = rows - k;
      const ir::TensorId x_prefix =
          b.Cont(b.View(input_seq, ir::ShapeOf({h, valid_rows}),
                        {sizeof(float), h * sizeof(float), h * valid_rows * sizeof(float),
                         h * valid_rows * sizeof(float)},
                        0));
      const ir::TensorId x_Zero =
          b.Scale(b.Cont(b.View(input_seq, ir::ShapeOf({h, k}),
                                {sizeof(float), h * sizeof(float), h * k * sizeof(float),
                                 h * k * sizeof(float)},
                                0)),
                  0.0F);
      shifted_x = b.Concat(x_Zero, x_prefix, 1);
    } else {
      shifted_x = b.Scale(input_seq, 0.0F);
    }

    const ir::TensorId term = b.Mul(dyn_w, shifted_x);
    sum_taps = sum_taps ? b.Add(*sum_taps, term) : term;
  }

  const ir::TensorId output_seq = *sum_taps;
  b.Output(output_seq);

  auto finished = std::move(b).Finish();
  if (!finished) {
    return std::unexpected(
        std::format("BuildDFlash2DynamicConvGraph failed: {}", finished.error().detail));
  }
  return DFlash2DynamicConvGraph{
      .graph = std::move(*finished),
      .input_seq = input_seq,
      .base_kernel_w = base_kernel_w,
      .kernel_proj_w = kernel_proj_w,
      .output_seq = output_seq,
  };
}

std::expected<std::vector<float>, std::string> ExecuteDFlash2DynamicConvGraph(
    std::span<const float> input_sequence, std::span<const float> base_kernel,
    std::span<const float> kernel_projection_weight, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t factor_dim, std::uint32_t kernel_size,
    std::uint32_t group_size) {
  auto built = BuildDFlash2DynamicConvGraph(num_tokens, hidden_size, factor_dim, kernel_size,
                                            group_size);
  if (!built) return std::unexpected(built.error());

  const std::size_t in_elems = static_cast<std::size_t>(num_tokens) * hidden_size;
  const std::size_t bk_elems = static_cast<std::size_t>(kernel_size) * 2U * hidden_size;
  const std::size_t kp_elems = static_cast<std::size_t>(factor_dim) * hidden_size;
  if (input_sequence.size() < in_elems || base_kernel.size() < bk_elems ||
      kernel_projection_weight.size() < kp_elems) {
    return std::unexpected("input or weight buffer too small for ExecuteDFlash2DynamicConvGraph");
  }

  auto exec = ref::Executor::Create(built->graph);
  if (!exec) return std::unexpected(exec.error().detail);

  if (!BindF32Weight(*exec, built->base_kernel_w, base_kernel.subspan(0, bk_elems)) ||
      !BindF32Weight(*exec, built->kernel_proj_w, kernel_projection_weight.subspan(0, kp_elems))) {
    return std::unexpected("failed to bind DFlash2 dynamic conv weights");
  }
  if (!exec->BindValues(built->input_seq, input_sequence.subspan(0, in_elems))) {
    return std::unexpected("failed to bind DFlash2 dynamic conv input");
  }
  if (auto ran = exec->Run(); !ran) {
    return std::unexpected(ran.error().detail);
  }
  auto vals = exec->Values(built->output_seq);
  if (!vals) return std::unexpected(vals.error().detail);
  return std::vector<float>(vals->begin(), vals->end());
}


std::expected<std::vector<std::pair<std::uint32_t, float>>, std::string>
ExecuteDFlash2CandidateSelectorGraph(std::span<const float> h,
                                     std::span<const float> hidden_proj_weight,
                                     std::span<const float> pred_codebook,
                                     std::span<const float> succ_codebook,
                                     std::uint32_t prev_token, std::uint32_t hidden_size,
                                     std::uint32_t vocab_size, std::uint32_t rank,
                                     std::uint32_t top_k) {
  if (rank == 0 || vocab_size == 0 || top_k == 0 || hidden_size == 0 || prev_token >= vocab_size) {
    return std::unexpected("invalid dimensions for ExecuteDFlash2CandidateSelectorGraph");
  }
  const std::size_t hp_elems = static_cast<std::size_t>(rank) * hidden_size;
  const std::size_t cb_elems = static_cast<std::size_t>(vocab_size) * rank;
  if (h.size() < hidden_size || hidden_proj_weight.size() < hp_elems ||
      pred_codebook.size() < cb_elems || succ_codebook.size() < cb_elems) {
    return std::unexpected("buffer too small for ExecuteDFlash2CandidateSelectorGraph");
  }

  ir::Builder b;
  const ir::TensorId h_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_size, 1})), "h");
  const ir::TensorId prev_tok_in =
      b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({1})), "prev_token");
  const ir::TensorId hp_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_size, rank})),
               {.stage = 0, .component = 0, .role = 0}, "selector.hidden_proj");
  const ir::TensorId pred_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({rank, vocab_size})),
               {.stage = 0, .component = 0, .role = 1}, "selector.pred_codebook");
  const ir::TensorId succ_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({rank, vocab_size})),
               {.stage = 0, .component = 0, .role = 2}, "selector.succ_codebook");

  const ir::TensorId q = b.Add(b.MatMul(hp_w, h_in), b.GetRows(pred_w, prev_tok_in));
  const ir::TensorId scores_out = b.MatMul(succ_w, q);
  b.Output(scores_out);

  auto graph = std::move(b).Finish();
  if (!graph) return std::unexpected(graph.error().detail);

  auto exec = ref::Executor::Create(*graph);
  if (!exec) return std::unexpected(exec.error().detail);

  if (!BindF32Weight(*exec, hp_w, hidden_proj_weight.subspan(0, hp_elems)) ||
      !BindF32Weight(*exec, pred_w, pred_codebook.subspan(0, cb_elems)) ||
      !BindF32Weight(*exec, succ_w, succ_codebook.subspan(0, cb_elems))) {
    return std::unexpected("failed to bind DFlash2 candidate selector weights");
  }
  const std::array<std::int64_t, 1> prev_tok_arr = {static_cast<std::int64_t>(prev_token)};
  if (!exec->BindValues(h_in, h.subspan(0, hidden_size)) ||
      !exec->BindInts(prev_tok_in, prev_tok_arr)) {
    return std::unexpected("failed to bind DFlash2 candidate selector inputs");
  }
  if (auto ran = exec->Run(); !ran) {
    return std::unexpected(ran.error().detail);
  }
  auto vals = exec->Values(scores_out);
  if (!vals) return std::unexpected(vals.error().detail);

  std::vector<std::pair<std::uint32_t, float>> candidates;
  candidates.reserve(vocab_size);
  for (std::uint32_t v = 0; v < vocab_size; ++v) {
    candidates.emplace_back(v, (*vals)[v]);
  }
  const std::size_t k = std::min<std::size_t>(top_k, candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(k),
                    candidates.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
  candidates.resize(k);
  return candidates;
}


std::expected<std::vector<float>, std::string> ExecuteLiLiCorrScorerGraph(
    std::span<const float> context_hidden, std::span<const float> pass_hidden,
    std::span<const float> token_hidden, const LiLiCorrScorerWeights& weights, float eps) {
  const std::uint64_t bw = weights.backbone_width;
  const std::uint64_t hs = weights.hidden_size;
  const std::uint64_t fd = weights.factor_dim;
  if (bw == 0 || hs == 0 || fd == 0 || context_hidden.size() < bw || pass_hidden.size() < bw ||
      token_hidden.size() < bw) {
    return std::unexpected("invalid dimensions for ExecuteLiLiCorrScorerGraph");
  }

  ir::Builder b;
  const ir::TensorId ctx_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({bw, 1})), "ctx_in");
  const ir::TensorId pass_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({bw, 1})), "pass_in");
  const ir::TensorId tok_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({bw, 1})), "tok_in");

  auto w_mat = [&](std::uint16_t role, std::uint64_t in_d, std::uint64_t out_d, std::string_view name) {
    return b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({in_d, out_d})),
                    {.stage = 0, .component = 0, .role = role}, name);
  };
  auto w_vec = [&](std::uint16_t role, std::uint64_t d, std::string_view name) {
    return b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({d})),
                    {.stage = 0, .component = 0, .role = role}, name);
  };

  const ir::TensorId ctx_proj_w = w_mat(0, bw, hs, "ctx_proj.w");
  const ir::TensorId ctx_proj_b = w_vec(1, hs, "ctx_proj.b");
  const ir::TensorId pass_proj_w = w_mat(2, bw, hs, "pass_proj.w");
  const ir::TensorId pass_proj_b = w_vec(3, hs, "pass_proj.b");
  const ir::TensorId tok_proj_w = w_mat(4, bw, hs, "tok_proj.w");
  const ir::TensorId tok_proj_b = w_vec(5, hs, "tok_proj.b");
  const ir::TensorId fac_proj_w = w_mat(6, 3ULL * hs, hs, "fac_proj.w");
  const ir::TensorId fac_proj_b = w_vec(7, hs, "fac_proj.b");
  const ir::TensorId in_head_w = w_mat(8, hs, fd, "in_head.w");
  const ir::TensorId in_head_b = w_vec(9, fd, "in_head.b");
  const ir::TensorId out_norm_w = w_vec(10, hs, "out_norm.w");
  const ir::TensorId out_head_w = w_mat(11, hs, fd, "out_head.w");
  const ir::TensorId out_head_b = w_vec(12, fd, "out_head.b");
  const ir::TensorId anc_norm_w = w_vec(13, hs, "anc_norm.w");
  const ir::TensorId anc_head_w = w_mat(14, hs, fd, "anc_head.w");
  const ir::TensorId anc_head_b = w_vec(15, fd, "anc_head.b");

  const ir::TensorId ctx_h = b.Unary(b.Add(b.MatMul(ctx_proj_w, ctx_in), ctx_proj_b), ir::UnaryFn::kSilu);
  const ir::TensorId pass_h = b.Unary(b.Add(b.MatMul(pass_proj_w, pass_in), pass_proj_b), ir::UnaryFn::kSilu);
  const ir::TensorId tok_h = b.Unary(b.Add(b.MatMul(tok_proj_w, tok_in), tok_proj_b), ir::UnaryFn::kSilu);

  const ir::TensorId cat_h = b.Concat(b.Concat(ctx_h, pass_h, 0), tok_h, 0);
  const ir::TensorId fac_h = b.Unary(b.Add(b.MatMul(fac_proj_w, cat_h), fac_proj_b), ir::UnaryFn::kSilu);

  const ir::TensorId in_factor = b.Add(b.MatMul(in_head_w, fac_h), in_head_b);
  const ir::TensorId out_normed = b.Mul(b.RmsNorm(fac_h, eps), out_norm_w);
  const ir::TensorId out_factor = b.Add(b.MatMul(out_head_w, out_normed), out_head_b);
  const ir::TensorId anc_normed = b.Mul(b.RmsNorm(ctx_h, eps), anc_norm_w);
  const ir::TensorId anc_factor = b.Add(b.MatMul(anc_head_w, anc_normed), anc_head_b);

  const ir::TensorId combined = b.Add(b.Add(in_factor, out_factor), anc_factor);
  b.Output(combined);

  auto graph = std::move(b).Finish();
  if (!graph) return std::unexpected(graph.error().detail);

  auto exec = ref::Executor::Create(*graph);
  if (!exec) return std::unexpected(exec.error().detail);

  if (!BindF32Weight(*exec, ctx_proj_w, weights.context_proj_weight) ||
      !BindF32Weight(*exec, ctx_proj_b, weights.context_proj_bias) ||
      !BindF32Weight(*exec, pass_proj_w, weights.pass_hidden_proj_weight) ||
      !BindF32Weight(*exec, pass_proj_b, weights.pass_hidden_proj_bias) ||
      !BindF32Weight(*exec, tok_proj_w, weights.token_proj_weight) ||
      !BindF32Weight(*exec, tok_proj_b, weights.token_proj_bias) ||
      !BindF32Weight(*exec, fac_proj_w, weights.factor_input_proj_weight) ||
      !BindF32Weight(*exec, fac_proj_b, weights.factor_input_proj_bias) ||
      !BindF32Weight(*exec, in_head_w, weights.in_head_weight) ||
      !BindF32Weight(*exec, in_head_b, weights.in_head_bias) ||
      !BindF32Weight(*exec, out_norm_w, weights.output_norm_weight) ||
      !BindF32Weight(*exec, out_head_w, weights.out_head_weight) ||
      !BindF32Weight(*exec, out_head_b, weights.out_head_bias) ||
      !BindF32Weight(*exec, anc_norm_w, weights.anchor_norm_weight) ||
      !BindF32Weight(*exec, anc_head_w, weights.anchor_out_head_weight) ||
      !BindF32Weight(*exec, anc_head_b, weights.anchor_out_head_bias)) {
    return std::unexpected("failed to bind LiLiCorr scorer weights");
  }
  if (!exec->BindValues(ctx_in, context_hidden.subspan(0, bw)) ||
      !exec->BindValues(pass_in, pass_hidden.subspan(0, bw)) ||
      !exec->BindValues(tok_in, token_hidden.subspan(0, bw))) {
    return std::unexpected("failed to bind LiLiCorr scorer inputs");
  }
  if (auto ran = exec->Run(); !ran) {
    return std::unexpected(ran.error().detail);
  }
  auto vals = exec->Values(combined);
  if (!vals) return std::unexpected(vals.error().detail);
  return std::vector<float>(vals->begin(), vals->end());
}

std::expected<std::vector<std::uint32_t>, std::string> ExecuteGemma4CentroidShortlistGraph(
    std::span<const float> query_vec, std::span<const float> centroids_weight,
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t hidden_size, std::uint32_t vocab_size, std::uint32_t centroid_top_k) {
  if (num_centroids == 0 || hidden_size == 0 || vocab_size == 0 || centroid_top_k == 0 ||
      (vocab_size % num_centroids) != 0) {
    return std::unexpected("invalid dimensions for ExecuteGemma4CentroidShortlistGraph");
  }
  const std::size_t c_elems = static_cast<std::size_t>(num_centroids) * hidden_size;
  if (query_vec.size() < hidden_size || centroids_weight.size() < c_elems ||
      token_ordering.size() < vocab_size) {
    return std::unexpected("buffer too small for ExecuteGemma4CentroidShortlistGraph");
  }

  ir::Builder b;
  const ir::TensorId q_in =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_size, 1})), "query");
  const ir::TensorId c_w =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_size, num_centroids})),
               {.stage = 0, .component = 0, .role = 0}, "centroids.weight");
  const ir::TensorId c_scores = b.MatMul(c_w, q_in);
  b.Output(c_scores);

  auto graph = std::move(b).Finish();
  if (!graph) return std::unexpected(graph.error().detail);

  auto exec = ref::Executor::Create(*graph);
  if (!exec) return std::unexpected(exec.error().detail);

  if (!BindF32Weight(*exec, c_w, centroids_weight.subspan(0, c_elems)) ||
      !exec->BindValues(q_in, query_vec.subspan(0, hidden_size))) {
    return std::unexpected("failed to bind Gemma 4 centroid inputs/weights");
  }
  if (auto ran = exec->Run(); !ran) {
    return std::unexpected(ran.error().detail);
  }
  auto vals = exec->Values(c_scores);
  if (!vals) return std::unexpected(vals.error().detail);

  const std::size_t cluster_size = vocab_size / num_centroids;
  std::vector<std::pair<std::uint32_t, float>> centroid_scores;
  centroid_scores.reserve(num_centroids);
  for (std::uint32_t c = 0; c < num_centroids; ++c) {
    centroid_scores.emplace_back(c, (*vals)[c]);
  }
  const std::size_t k = std::min<std::size_t>(centroid_top_k, centroid_scores.size());
  std::partial_sort(centroid_scores.begin(),
                    centroid_scores.begin() + static_cast<std::ptrdiff_t>(k), centroid_scores.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });

  std::vector<std::uint32_t> shortlist;
  shortlist.reserve(k * cluster_size);
  for (std::size_t i = 0; i < k; ++i) {
    const std::uint32_t c = centroid_scores[i].first;
    const std::size_t start = static_cast<std::size_t>(c) * cluster_size;
    for (std::size_t j = 0; j < cluster_size; ++j) {
      shortlist.push_back(static_cast<std::uint32_t>(token_ordering[start + j]));
    }
  }
  return shortlist;
}

}  // namespace llmp::model
