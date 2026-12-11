// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "components/lilicorr_head.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "components/defs.h"
#include "components/step.h"
#include "ir/builder.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr std::uint64_t kNumCandidateFeatures = 5;
constexpr float kFeatureNormEps = 1e-5F;  // PyTorch nn.LayerNorm default eps

struct LiLiCorrConfig {
  std::uint64_t width = 0;
  std::uint64_t topk = 0;
  std::uint64_t hidden = 0;
  std::uint64_t heads = 0;
  std::uint64_t head_dim = 0;
  std::uint64_t mlp_hidden = 0;
  std::uint64_t factor_dim = 0;
  std::uint64_t block_size = 0;
  std::uint64_t max_slots = 0;
  float eps = 1e-6F;
  float vector_eps = 1e-4F;
  float logit_scale = 8.0F;
  bool pre_attn_bias = false;
};

std::expected<LiLiCorrConfig, std::string> ReadConfig(const Instance& in) {
  const auto topk = static_cast<std::uint64_t>(in.params.Int("lilicorr_topk"));
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("lilicorr_hidden"));
  const auto heads = static_cast<std::uint64_t>(in.params.Int("lilicorr_heads"));
  const auto mlp_hidden = static_cast<std::uint64_t>(in.params.Int("lilicorr_mlp_hidden"));
  const auto factor_dim = static_cast<std::uint64_t>(in.params.Int("lilicorr_factor_dim"));
  const auto block_size = static_cast<std::uint64_t>(in.params.Int("lilicorr_block_size"));
  if (topk == 0 || topk > 16 || (topk & (topk - 1)) != 0) {
    return std::unexpected("lilicorr_topk must be a power of two in 1..16");
  }
  if (hidden == 0 || heads == 0 || hidden % heads != 0) {
    return std::unexpected("lilicorr_hidden must be a positive multiple of lilicorr_heads");
  }
  if (mlp_hidden == 0 || factor_dim == 0 || block_size < 2) {
    return std::unexpected("lilicorr requires positive mlp_hidden, factor_dim, and block_size >= 2");
  }
  const float eps = F32(in.params.Real("lilicorr_eps"));
  const float vector_eps = F32(in.params.Real("lilicorr_vector_eps"));
  const float logit_scale = F32(in.params.Real("lilicorr_logit_scale"));
  if (!(vector_eps > 0.0F) || !(logit_scale > 0.0F)) {
    return std::unexpected("lilicorr requires positive vector_eps and logit_scale");
  }
  return LiLiCorrConfig{
      .width = in.stage.width,
      .topk = topk,
      .hidden = hidden,
      .heads = heads,
      .head_dim = hidden / heads,
      .mlp_hidden = mlp_hidden,
      .factor_dim = factor_dim,
      .block_size = block_size,
      .max_slots = block_size - 1,
      .eps = eps,
      .vector_eps = vector_eps,
      .logit_scale = logit_scale,
      .pre_attn_bias = in.params.Flag("lilicorr_attn_bias"),
  };
}

ir::TensorId LinearBias(ir::Builder& b, ir::TensorId weight, ir::TensorId bias, ir::TensorId x) {
  return b.Add(Linear(b, weight, x), NormScale(b, bias));
}

// Build [L (key), L (query), heads] attention bias from relative_slot_bias
// [2*B-1, heads] and same_slot_bias [heads], matching vLLM's
// LiLiCorrHead._build_attention_bias.
ir::TensorId BuildRelativeAttnBias(ir::Builder& b, ir::TensorId rel_w, ir::TensorId same_w,
                                   const LiLiCorrConfig& cfg, std::uint64_t n_slots) {
  const std::uint64_t nh = cfg.heads;
  const std::uint64_t k = cfg.topk;
  const std::uint64_t L = n_slots * k;
  const ir::TensorId rel_f32 = NormScale(b, rel_w);
  const ir::TensorId same_f32 = b.Reshape(NormScale(b, same_w), Shape({nh, 1}));
  // Transpose [2*B-1, nh] -> [nh, 2*B-1] so each distance d is one contiguous column.
  const ir::TensorId rel_t = b.Cont(b.Transpose(rel_f32));
  const ir::TensorDesc rtd = Desc(b, rel_t);
  const format::Shape col_sh = Shape({nh, 1});
  const auto col_strides = ViewStrides(rtd.nb[0], rtd.nb[1], 0, col_sh);
  const auto offset = static_cast<std::int64_t>(cfg.block_size - 1);

  ir::TensorId slot_bias{};
  for (std::uint64_t qs = 0; qs < n_slots; ++qs) {
    ir::TensorId row_q{};
    for (std::uint64_t ks = 0; ks < n_slots; ++ks) {
      const auto dist = static_cast<std::uint64_t>(static_cast<std::int64_t>(qs) -
                                                   static_cast<std::int64_t>(ks) + offset);
      ir::TensorId cell = b.View(rel_t, col_sh, col_strides, dist * rtd.nb[1]);
      if (qs == ks) {
        cell = b.Add(cell, same_f32);
      }
      row_q = row_q.valid() ? b.Concat(row_q, cell, 1) : cell;
    }
    row_q = b.Reshape(row_q, Shape({nh, n_slots, 1}));
    slot_bias = slot_bias.valid() ? b.Concat(slot_bias, row_q, 2) : row_q;
  }
  // slot_bias is [nh, ks, qs]; permute to [ks, qs, nh] (ggml axes: old d -> new axes[d]).
  ir::TensorId sb = b.Cont(b.Permute(slot_bias, {2, 0, 1, 3}));
  if (k == 1) return sb;
  // Repeat each key slot k times: [1, n_slots, n_slots, nh] -> [k, n_slots, n_slots, nh] -> [L, n_slots, nh]
  sb = b.Reshape(b.Repeat(b.Reshape(sb, Shape({1, n_slots, n_slots, nh})),
                          Shape({k, n_slots, n_slots, nh})),
                 Shape({L, n_slots, nh}));
  // Permute to [n_slots (qs), L (ks), nh], repeat each query slot k times, permute back to [L (ks), L (qs), nh].
  sb = b.Cont(b.Permute(sb, {1, 0, 2, 3}));
  sb = b.Reshape(b.Repeat(b.Reshape(sb, Shape({1, n_slots, L, nh})),
                          Shape({k, n_slots, L, nh})),
                 Shape({L, L, nh}));
  return b.Cont(b.Permute(sb, {1, 0, 2, 3}));
}

void LinearBiasRef(std::span<const float> w, std::span<const float> bias,
                   std::span<const double> x, std::uint64_t in_dim, std::uint64_t out_dim,
                   std::uint64_t cols, std::vector<double>& out) {
  out.assign(cols * out_dim, 0.0);
  for (std::uint64_t c = 0; c < cols; ++c) {
    for (std::uint64_t o = 0; o < out_dim; ++o) {
      double acc = static_cast<double>(bias[o]);
      const std::uint64_t w_off = o * in_dim;
      const std::uint64_t x_off = c * in_dim;
      for (std::uint64_t i = 0; i < in_dim; ++i) {
        acc += static_cast<double>(w[w_off + i]) * x[x_off + i];
      }
      out[(c * out_dim) + o] = acc;
    }
  }
}

void L2NormRowsRef(std::vector<double>& x, std::uint64_t dim, double eps) {
  const std::uint64_t cols = x.size() / dim;
  for (std::uint64_t c = 0; c < cols; ++c) {
    double sum_sq = 0.0;
    for (std::uint64_t i = 0; i < dim; ++i) {
      const double v = x[(c * dim) + i];
      sum_sq += v * v;
    }
    const double denom = std::max(std::sqrt(sum_sq), eps);
    for (std::uint64_t i = 0; i < dim; ++i) {
      x[(c * dim) + i] /= denom;
    }
  }
}

}  // namespace

std::expected<void, std::string> LiLiCorrShapes(const Instance& in, std::uint16_t base_role,
                                                std::vector<RoleShape>& out) {
  auto cfg = ReadConfig(in);
  if (!cfg) return std::unexpected(cfg.error());
  const auto r = [&](LiLiCorrRoleOffset off) { return static_cast<std::uint16_t>(base_role + off); };
  const std::uint64_t w = cfg->width;
  const std::uint64_t h = cfg->hidden;
  const std::uint64_t mlp = cfg->mlp_hidden;
  const std::uint64_t fdim = cfg->factor_dim;
  const std::uint64_t nh = cfg->heads;
  const std::uint64_t k = cfg->topk;
  const std::uint64_t max_slots = cfg->max_slots;
  const std::uint64_t max_lattice = max_slots * k;

  out.push_back(Role(r(kLcTable), {w, 0}));
  out.push_back(Role(r(kLcTokenProj), {w, h}));
  out.push_back(Role(r(kLcTokenBias), {h}));
  out.push_back(Role(r(kLcPassProj), {w, h}));
  out.push_back(Role(r(kLcPassBias), {h}));
  out.push_back(Role(r(kLcFeatNormW), {kNumCandidateFeatures}));
  out.push_back(Role(r(kLcFeatNormB), {kNumCandidateFeatures}));
  out.push_back(Role(r(kLcFeatUpW), {kNumCandidateFeatures, h}));
  out.push_back(Role(r(kLcFeatUpB), {h}));
  out.push_back(Role(r(kLcFeatDownW), {h, h}));
  out.push_back(Role(r(kLcFeatDownB), {h}));
  out.push_back(Role(r(kLcSlotEmb), {h, max_slots}));
  out.push_back(Role(r(kLcRankEmb), {h, k}));
  if (cfg->pre_attn_bias) {
    out.push_back(Role(r(kLcAttnBias), {max_lattice, max_lattice, nh}));
  } else {
    out.push_back(Role(r(kLcRelBias), {(2 * cfg->block_size) - 1, nh}));
    out.push_back(Role(r(kLcSameBias), {nh}));
  }
  out.push_back(Role(r(kLcCtxProj), {w, h}));
  out.push_back(Role(r(kLcCtxBias), {h}));

  for (std::uint16_t layer = 0; layer < 2; ++layer) {
    const auto base = static_cast<std::uint16_t>(
        base_role + (layer == 0 ? kLcL0AttnNorm : kLcL1AttnNorm));
    out.push_back(Role(base + 0, {h}));            // attn_norm
    out.push_back(Role(base + 1, {h, 3 * h}));     // in_proj_w
    out.push_back(Role(base + 2, {3 * h}));        // in_proj_b
    out.push_back(Role(base + 3, {h, h}));         // out_proj_w
    out.push_back(Role(base + 4, {h}));            // out_proj_b
    out.push_back(Role(base + 5, {h}));            // mlp_norm
    out.push_back(Role(base + 6, {h, mlp}));       // mlp_up_w
    out.push_back(Role(base + 7, {mlp}));          // mlp_up_b
    out.push_back(Role(base + 8, {mlp, h}));       // mlp_down_w
    out.push_back(Role(base + 9, {h}));            // mlp_down_b
  }

  out.push_back(Role(r(kLcOutNorm), {h}));
  out.push_back(Role(r(kLcAnchorNorm), {h}));
  out.push_back(Role(r(kLcFactorW), {3 * h, h}));
  out.push_back(Role(r(kLcFactorB), {h}));
  out.push_back(Role(r(kLcOutHeadW), {h, fdim}));
  out.push_back(Role(r(kLcOutHeadB), {fdim}));
  out.push_back(Role(r(kLcInHeadW), {h, fdim}));
  out.push_back(Role(r(kLcInHeadB), {fdim}));
  out.push_back(Role(r(kLcAnchorOutW), {h, fdim}));
  out.push_back(Role(r(kLcAnchorOutB), {fdim}));
  return {};
}

std::expected<ir::TensorId, std::string> LiLiCorrWalk(Fragment& f, ir::TensorId logits,
                                                      ir::TensorId rows, std::uint16_t base_role) {
  auto cfg_or = ReadConfig(f.instance);
  if (!cfg_or) return std::unexpected(cfg_or.error());
  const LiLiCorrConfig cfg = *cfg_or;
  ir::Builder& b = f.b;
  const auto W = [&](LiLiCorrRoleOffset off) {
    return f.Weight(static_cast<std::uint16_t>(base_role + off));
  };

  const ir::TensorId f_rnn = f.Side("f_rnn");
  if (!f_rnn.valid()) {
    return std::unexpected("lilicorr requires f_rnn anchor features from embedding.inject");
  }
  const ir::TensorDesc ld = Desc(b, logits);
  const std::uint64_t vocab = ld.ne(0);
  const std::uint64_t outputs = ld.ne(1);
  if (outputs == 0) {
    return std::unexpected("lilicorr requires at least one output row");
  }
  if (cfg.topk > vocab) {
    return std::unexpected("lilicorr_topk exceeds vocabulary size");
  }
  if (ld.nb[1] != vocab * 4) {
    return std::unexpected("lilicorr logits must be dense");
  }
  const std::uint64_t k = cfg.topk;
  const std::uint64_t h_dim = cfg.hidden;
  const std::uint64_t nh = cfg.heads;
  const std::uint64_t hd = cfg.head_dim;
  const std::uint64_t fdim = cfg.factor_dim;

  // 1. Top-K candidates sorted by descending logit (lower ID wins ties, matching
  //    LiLiCorrReference) and exact log-softmax probabilities without an
  //    unmasked vocab-wide SoftMax (whose row exceeds shared memory at 131K+):
  //    log_softmax(z)[c] = (z[c] - z[top1]) - log(sum_v exp(z[v] - z[top1])).
  const ir::TensorId raw_candidates = b.Cont(b.TopK(logits, static_cast<std::uint32_t>(k)));
  const ir::TensorId raw_top_logits = b.Reshape(
      b.GetRows(b.Reshape(logits, Shape({1, vocab, outputs})), raw_candidates), Shape({k, outputs}));
  ir::TensorId candidates = raw_candidates;
  ir::TensorId top_logits = raw_top_logits;
  if (k > 1) {
    // llmp.top_k.stable emits indices in ascending token-ID order; descending
    // argsort puts rank 0 = top1 by descending logit.
    const ir::TensorId order = b.Argsort(raw_top_logits, /*descending=*/true);
    candidates = b.Reshape(
        b.GetRows(b.Reshape(raw_candidates, Shape({1, k, outputs})), order), Shape({k, outputs}));
    top_logits = b.Reshape(
        b.GetRows(b.Reshape(raw_top_logits, Shape({1, k, outputs})), order), Shape({k, outputs}));
  }
  const ir::TensorId top1_logit = b.Cont(b.View(top_logits, Shape({1, outputs}),
                                                {4, k * 4, 4 * k * outputs, 4 * k * outputs}, 0));
  const ir::TensorId shifted = b.Sub(logits, top1_logit);
  const ir::TensorId sum_exp = b.SumRows(b.Unary(shifted, ir::UnaryFn::kExp));
  const ir::TensorId lse_delta = b.Unary(sum_exp, ir::UnaryFn::kLog);
  const ir::TensorId delta_logits = b.Sub(top_logits, top1_logit);
  const ir::TensorId log_probs = b.Sub(delta_logits, lse_delta);
  const ir::TensorId cand_probs = b.Unary(log_probs, ir::UnaryFn::kExp);

  // 2. Five candidate features: [log_probs, exp(log_probs), log_probs - max, rank_frac, is_top1].
  ir::TensorId rank_frac_col{};
  for (std::uint64_t j = 0; j < k; ++j) {
    const float rf = k > 1 ? static_cast<float>(j) / static_cast<float>(k - 1) : 0.0F;
    const ir::TensorId rf_j = b.Fill(Shape({1, 1}), rf);
    rank_frac_col = rank_frac_col.valid() ? b.Concat(rank_frac_col, rf_j, 0) : rf_j;
  }
  const ir::TensorId is_top1_col =
      k > 1 ? b.Concat(b.Fill(Shape({1, 1}), 1.0F), b.Fill(Shape({k - 1, 1}), 0.0F), 0)
            : b.Fill(Shape({1, 1}), 1.0F);
  const ir::TensorId rank_frac = b.Repeat(rank_frac_col, Shape({k, outputs}));
  const ir::TensorId is_top1 = b.Repeat(is_top1_col, Shape({k, outputs}));

  const std::uint64_t total_cand = k * outputs;
  const format::Shape feat_row = Shape({1, total_cand});
  ir::TensorId features = b.Concat(b.Reshape(log_probs, feat_row), b.Reshape(cand_probs, feat_row), 0);
  features = b.Concat(features, b.Reshape(delta_logits, feat_row), 0);
  features = b.Concat(features, b.Reshape(rank_frac, feat_row), 0);
  features = b.Concat(features, b.Reshape(is_top1, feat_row), 0);

  // feature_norm (LayerNorm eps=1e-5) + feature_mlp (up -> silu -> down)
  const ir::TensorId fn =
      b.Add(b.Mul(b.LayerNorm(features, kFeatureNormEps), NormScale(b, W(kLcFeatNormW))),
            NormScale(b, W(kLcFeatNormB)));
  const ir::TensorId f_up =
      b.Unary(LinearBias(b, W(kLcFeatUpW), W(kLcFeatUpB), fn), ir::UnaryFn::kSilu);
  const ir::TensorId feat_states = LinearBias(b, W(kLcFeatDownW), W(kLcFeatDownB), f_up);

  // 3. Token embeddings + pass hidden projections across all output rows.
  const ir::TensorId tok_emb =
      b.GetRows(W(kLcTable), b.Reshape(candidates, Shape({total_cand})));
  const ir::TensorId tok_states = LinearBias(b, W(kLcTokenProj), W(kLcTokenBias), tok_emb);
  const ir::TensorId pass_states = LinearBias(b, W(kLcPassProj), W(kLcPassBias), rows);
  const ir::TensorId pass_rep = b.Reshape(
      b.Repeat(b.Reshape(pass_states, Shape({h_dim, 1, outputs})), Shape({h_dim, k, outputs})),
      Shape({h_dim, total_cand}));
  const ir::TensorId base_states = b.Add(b.Add(tok_states, pass_rep), feat_states);
  const ir::TensorDesc bsd = Desc(b, base_states);

  const ir::TensorId slot_emb_f32 = NormScale(b, W(kLcSlotEmb));
  const ir::TensorDesc sed = Desc(b, slot_emb_f32);
  const ir::TensorId rank_emb_f32 = NormScale(b, W(kLcRankEmb));
  const ir::TensorDesc frd = Desc(b, f_rnn);

  // 4. Per-segment 2-layer lattice transformer + factor heads + greedy walk.
  ir::TensorId joined{};
  std::uint64_t col = 0;
  for (std::size_t s = 0; s < f.step.segments().size(); ++s) {
    const SegmentRows& seg = f.step.segments()[s];
    if (seg.outputs == 0) continue;
    if (seg.outputs >= seg.rows) {
      return std::unexpected("lilicorr outputs must follow their block's anchor row");
    }
    const std::uint64_t n_slots = seg.outputs;
    if (n_slots > cfg.max_slots) {
      return std::unexpected("lilicorr segment outputs exceed trained block_size - 1");
    }
    const std::uint64_t L = n_slots * k;
    b.SetOwner(static_cast<std::uint8_t>(s));

    // Slice segment's candidate states [h_dim, L], add slot_embedding & rank_embedding.
    const format::Shape seg_sh = Shape({h_dim, L});
    ir::TensorId h = b.Cont(b.View(base_states, seg_sh, ViewStrides(bsd.nb[0], bsd.nb[1], 0, seg_sh),
                                   col * k * bsd.nb[1]));
    const format::Shape slot_sh = Shape({h_dim, n_slots});
    const ir::TensorId slot_slice =
        b.Cont(b.View(slot_emb_f32, slot_sh, ViewStrides(sed.nb[0], sed.nb[1], 0, slot_sh), 0));
    const ir::TensorId slot_rep = b.Reshape(
        b.Repeat(b.Reshape(slot_slice, Shape({h_dim, 1, n_slots})), Shape({h_dim, k, n_slots})),
        seg_sh);
    const ir::TensorId rank_rep = b.Reshape(
        b.Repeat(b.Reshape(rank_emb_f32, Shape({h_dim, k, 1})), Shape({h_dim, k, n_slots})),
        seg_sh);
    h = b.Add(b.Add(h, slot_rep), rank_rep);

    // Anchor context projection: [width, 1] -> [h_dim, 1].
    const format::Shape anchor_sh = Shape({cfg.width, 1});
    const ir::TensorId anchor_h = b.View(f_rnn, anchor_sh,
                                         ViewStrides(frd.nb[0], frd.nb[1], 0, anchor_sh),
                                         static_cast<std::uint64_t>(s) * frd.nb[1]);
    const ir::TensorId anchor_state = LinearBias(b, W(kLcCtxProj), W(kLcCtxBias), anchor_h);

    // Attention bias [L (key), L (query), nh].
    ir::TensorId attn_bias{};
    if (cfg.pre_attn_bias) {
      const ir::TensorId ab_f32 = NormScale(b, W(kLcAttnBias));
      const ir::TensorDesc abd = Desc(b, ab_f32);
      const format::Shape ab_sh = Shape({L, L, nh});
      attn_bias = b.Cont(b.View(ab_f32, ab_sh, ViewStrides(abd.nb[0], abd.nb[1], abd.nb[2], ab_sh),
                                0));
    } else {
      attn_bias = BuildRelativeAttnBias(b, W(kLcRelBias), W(kLcSameBias), cfg, n_slots);
    }

    // 2 Lattice transformer layers.
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(hd));
    for (std::uint16_t layer = 0; layer < 2; ++layer) {
      const auto lb = static_cast<std::uint16_t>(
          base_role + (layer == 0 ? kLcL0AttnNorm : kLcL1AttnNorm));
      const ir::TensorId x_norm = b.Mul(b.RmsNorm(h, cfg.eps), NormScale(b, f.Weight(lb + 0)));
      const ir::TensorId qkv = LinearBias(b, f.Weight(lb + 1), f.Weight(lb + 2), x_norm);
      const ir::TensorDesc qkvd = Desc(b, qkv);
      const auto qkv_strides = ViewStrides(qkvd.nb[0], qkvd.nb[1], 0, seg_sh);
      const ir::TensorId q = b.Cont(b.Permute(
          b.Reshape(b.Cont(b.View(qkv, seg_sh, qkv_strides, 0)), Shape({hd, nh, L})),
          {0, 2, 1, 3}));
      const ir::TensorId k_t = b.Cont(b.Permute(
          b.Reshape(b.Cont(b.View(qkv, seg_sh, qkv_strides, h_dim * qkvd.nb[0])),
                    Shape({hd, nh, L})),
          {0, 2, 1, 3}));
      const ir::TensorId v = b.Cont(b.Permute(
          b.Reshape(b.Cont(b.View(qkv, seg_sh, qkv_strides, 2 * h_dim * qkvd.nb[0])),
                    Shape({hd, nh, L})),
          {0, 2, 1, 3}));
      const ir::TensorId scores = b.MatMul(k_t, q);  // [L_k, L_q, nh]
      const ir::TensorId attn_w =
          b.SoftMax(scores, attn_bias, {}, ir::SoftMaxParams{.scale = attn_scale});
      const ir::TensorId v_t = b.Cont(b.Permute(v, {1, 0, 2, 3}));  // [L_k, hd, nh]
      const ir::TensorId attn_raw =
          b.Reshape(b.Cont(b.Permute(b.MatMul(v_t, attn_w), {0, 2, 1, 3})), seg_sh);
      h = b.Add(h, LinearBias(b, f.Weight(lb + 3), f.Weight(lb + 4), attn_raw));

      const ir::TensorId m_norm = b.Mul(b.RmsNorm(h, cfg.eps), NormScale(b, f.Weight(lb + 5)));
      const ir::TensorId m_up =
          b.Unary(LinearBias(b, f.Weight(lb + 6), f.Weight(lb + 7), m_norm), ir::UnaryFn::kSilu);
      h = b.Add(h, LinearBias(b, f.Weight(lb + 8), f.Weight(lb + 9), m_up));
    }

    // Output norm + anchor norm + factor projection + L2-normalized out/in/anchor vectors.
    h = b.Mul(b.RmsNorm(h, cfg.eps), NormScale(b, W(kLcOutNorm)));
    const ir::TensorId a = b.Mul(b.RmsNorm(anchor_state, cfg.eps), NormScale(b, W(kLcAnchorNorm)));
    const ir::TensorId a_rep = b.Repeat(a, seg_sh);
    const ir::TensorId factor_in = b.Concat(b.Concat(h, a_rep, 0), b.Mul(h, a_rep), 0);
    const ir::TensorId factor_h =
        b.Unary(LinearBias(b, W(kLcFactorW), W(kLcFactorB), factor_in), ir::UnaryFn::kSilu);
    const ir::TensorId out_vec =
        b.L2Norm(LinearBias(b, W(kLcOutHeadW), W(kLcOutHeadB), factor_h), cfg.vector_eps);
    const ir::TensorId in_vec =
        b.L2Norm(LinearBias(b, W(kLcInHeadW), W(kLcInHeadB), factor_h), cfg.vector_eps);
    const ir::TensorId anchor_out =
        b.L2Norm(LinearBias(b, W(kLcAnchorOutW), W(kLcAnchorOutB), a), cfg.vector_eps);

    // Greedy candidate walk across slots 0..n_slots-1.
    const ir::TensorDesc ovd = Desc(b, out_vec);
    const ir::TensorDesc ivd = Desc(b, in_vec);
    const format::Shape slot_vec_sh = Shape({fdim, k});
    const auto ov_strides = ViewStrides(ovd.nb[0], ovd.nb[1], 0, slot_vec_sh);
    const auto iv_strides = ViewStrides(ivd.nb[0], ivd.nb[1], 0, slot_vec_sh);

    ir::TensorId prev_idx{};
    ir::TensorId walked{};
    for (std::uint64_t i = 0; i < n_slots; ++i) {
      const ir::TensorId in_i = b.View(in_vec, slot_vec_sh, iv_strides, i * k * ivd.nb[1]);
      ir::TensorId pred_vec{};
      if (i == 0) {
        pred_vec = anchor_out;
      } else {
        const ir::TensorId out_prev =
            b.View(out_vec, slot_vec_sh, ov_strides, (i - 1) * k * ovd.nb[1]);
        pred_vec = b.GetRows(out_prev, prev_idx);
      }
      const ir::TensorId scores_i = b.Scale(b.MatMul(in_i, pred_vec), cfg.logit_scale);
      prev_idx = b.Argmax(scores_i, ir::ArgmaxNan::kIgnore);
      const ir::TensorId cand_i =
          b.View(candidates, Shape({1, k}), {4, 4, 4 * k, 4 * k}, (col + i) * k * 4);
      const ir::TensorId tok_i = b.Reshape(b.GetRows(cand_i, prev_idx), Shape({1}));
      walked = walked.valid() ? b.Concat(walked, tok_i, 0) : tok_i;
    }
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, walked, 0) : walked;
    col += n_slots;
  }
  if (col != outputs) {
    return std::unexpected("lilicorr outputs count does not match segment outputs");
  }
  return joined;
}

std::expected<void, std::string> LiLiCorrReference(RefIO& io, std::span<const double> logits_all,
                                                   std::span<const double> rows_all,
                                                   std::uint64_t vocab, std::uint16_t base_role) {
  auto cfg_or = ReadConfig(*io.instance);
  if (!cfg_or) return std::unexpected(cfg_or.error());
  const LiLiCorrConfig cfg = *cfg_or;
  const auto W = [&](LiLiCorrRoleOffset off) -> std::span<const float> {
    return io.weights.at(static_cast<std::size_t>(base_role + off));
  };
  if (io.side.size() != cfg.width * io.segments.size()) {
    return std::unexpected("lilicorr reference: anchor side shape mismatch");
  }
  if (cfg.topk > vocab) {
    return std::unexpected("lilicorr reference: topk exceeds vocab");
  }
  const std::uint64_t k = cfg.topk;
  const std::uint64_t h_dim = cfg.hidden;
  const std::uint64_t nh = cfg.heads;
  const std::uint64_t hd = cfg.head_dim;
  const std::uint64_t mlp = cfg.mlp_hidden;
  const std::uint64_t fdim = cfg.factor_dim;

  io.tokens_out.clear();
  io.features_out.clear();
  std::uint64_t col = 0;
  for (std::size_t s = 0; s < io.segments.size(); ++s) {
    const RefSegment& seg = io.segments[s];
    if (seg.outputs == 0) continue;
    if (seg.outputs >= seg.rows || seg.outputs > cfg.max_slots) {
      return std::unexpected("lilicorr reference: invalid segment output count");
    }
    const std::uint64_t n_slots = seg.outputs;
    const std::uint64_t L = n_slots * k;

    // 1. Top-K candidates and exact log-softmax per output slot.
    std::vector<std::uint64_t> cand_ids(L, 0);
    std::vector<double> cand_logp(L, 0.0);
    std::vector<double> feat_in(L * kNumCandidateFeatures, 0.0);
    for (std::uint64_t i = 0; i < n_slots; ++i) {
      const std::span<const double> row_l = logits_all.subspan((col + i) * vocab, vocab);
      std::vector<std::uint64_t> order(vocab);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k), order.end(),
                        [&](std::uint64_t a, std::uint64_t b) {
                          return row_l[a] > row_l[b] || (row_l[a] == row_l[b] && a < b);
                        });
      double max_l = row_l[order[0]];
      double sum_exp = 0.0;
      for (std::uint64_t v = 0; v < vocab; ++v) sum_exp += std::exp(row_l[v] - max_l);
      const double lse = max_l + std::log(sum_exp);
      for (std::uint64_t j = 0; j < k; ++j) {
        const std::uint64_t idx = (i * k) + j;
        cand_ids[idx] = order[j];
        const double lp = row_l[order[j]] - lse;
        cand_logp[idx] = lp;
        feat_in[(idx * kNumCandidateFeatures) + 0] = lp;
        feat_in[(idx * kNumCandidateFeatures) + 1] = std::exp(lp);
        feat_in[(idx * kNumCandidateFeatures) + 2] = lp - cand_logp[i * k];
        feat_in[(idx * kNumCandidateFeatures) + 3] =
            k > 1 ? static_cast<double>(j) / static_cast<double>(k - 1) : 0.0;
        feat_in[(idx * kNumCandidateFeatures) + 4] = j == 0 ? 1.0 : 0.0;
      }
    }

    // 2. feature_norm + feature_mlp
    LayerRows(feat_in, kNumCandidateFeatures, kFeatureNormEps, W(kLcFeatNormW));
    const std::span<const float> fn_bias = W(kLcFeatNormB);
    for (std::uint64_t idx = 0; idx < L; ++idx) {
      for (std::uint64_t f_i = 0; f_i < kNumCandidateFeatures; ++f_i) {
        feat_in[(idx * kNumCandidateFeatures) + f_i] += static_cast<double>(fn_bias[f_i]);
      }
    }
    std::vector<double> f_up;
    LinearBiasRef(W(kLcFeatUpW), W(kLcFeatUpB), feat_in, kNumCandidateFeatures, h_dim, L, f_up);
    for (double& v : f_up) v = Silu(v);
    std::vector<double> feat_states;
    LinearBiasRef(W(kLcFeatDownW), W(kLcFeatDownB), f_up, h_dim, h_dim, L, feat_states);

    // 3. Token embeddings + pass hidden + slot/rank embeddings.
    const std::span<const float> table = W(kLcTable);
    std::vector<double> tok_emb(L * cfg.width, 0.0);
    for (std::uint64_t idx = 0; idx < L; ++idx) {
      const std::uint64_t tid = cand_ids[idx];
      for (std::uint64_t d = 0; d < cfg.width; ++d) {
        tok_emb[(idx * cfg.width) + d] = static_cast<double>(table[(tid * cfg.width) + d]);
      }
    }
    std::vector<double> tok_states;
    LinearBiasRef(W(kLcTokenProj), W(kLcTokenBias), tok_emb, cfg.width, h_dim, L, tok_states);

    std::vector<double> pass_states;
    LinearBiasRef(W(kLcPassProj), W(kLcPassBias), rows_all.subspan(col * cfg.width, n_slots * cfg.width),
                  cfg.width, h_dim, n_slots, pass_states);

    const std::span<const float> slot_emb = W(kLcSlotEmb);
    const std::span<const float> rank_emb = W(kLcRankEmb);
    std::vector<double> h(L * h_dim, 0.0);
    for (std::uint64_t i = 0; i < n_slots; ++i) {
      for (std::uint64_t j = 0; j < k; ++j) {
        const std::uint64_t idx = (i * k) + j;
        for (std::uint64_t d = 0; d < h_dim; ++d) {
          h[(idx * h_dim) + d] = tok_states[(idx * h_dim) + d] +
                                 pass_states[(i * h_dim) + d] +
                                 feat_states[(idx * h_dim) + d] +
                                 static_cast<double>(slot_emb[(i * h_dim) + d]) +
                                 static_cast<double>(rank_emb[(j * h_dim) + d]);
        }
      }
    }

    // Anchor context projection.
    std::vector<double> anchor_state;
    LinearBiasRef(W(kLcCtxProj), W(kLcCtxBias), std::span(io.side).subspan(s * cfg.width, cfg.width),
                  cfg.width, h_dim, 1, anchor_state);

    // Attention bias [nh, L_q, L_k].
    std::vector<double> bias(nh * L * L, 0.0);
    if (cfg.pre_attn_bias) {
      const std::span<const float> ab = W(kLcAttnBias);
      const std::uint64_t max_L = cfg.max_slots * k;
      for (std::uint64_t head = 0; head < nh; ++head) {
        for (std::uint64_t q = 0; q < L; ++q) {
          for (std::uint64_t kk = 0; kk < L; ++kk) {
            bias[((head * L + q) * L) + kk] =
                static_cast<double>(ab[((head * max_L + q) * max_L) + kk]);
          }
        }
      }
    } else {
      const std::span<const float> rel = W(kLcRelBias);
      const std::span<const float> same = W(kLcSameBias);
      const std::uint64_t stride = (2 * cfg.block_size) - 1;
      const auto offset = static_cast<std::int64_t>(cfg.block_size - 1);
      for (std::uint64_t head = 0; head < nh; ++head) {
        for (std::uint64_t q = 0; q < L; ++q) {
          const std::uint64_t qs = q / k;
          for (std::uint64_t kk = 0; kk < L; ++kk) {
            const std::uint64_t ks = kk / k;
            const auto dist = static_cast<std::uint64_t>(static_cast<std::int64_t>(qs) -
                                                         static_cast<std::int64_t>(ks) + offset);
            double v = static_cast<double>(rel[(head * stride) + dist]);
            if (qs == ks) v += static_cast<double>(same[head]);
            bias[((head * L + q) * L) + kk] = v;
          }
        }
      }
    }

    // 2 Lattice transformer layers.
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(hd));
    for (std::uint16_t layer = 0; layer < 2; ++layer) {
      const auto lb = static_cast<std::size_t>(
          base_role + (layer == 0 ? kLcL0AttnNorm : kLcL1AttnNorm));
      std::vector<double> x_norm = h;
      RmsRows(x_norm, h_dim, cfg.eps, io.weights.at(lb + 0));
      std::vector<double> qkv;
      LinearBiasRef(io.weights.at(lb + 1), io.weights.at(lb + 2), x_norm, h_dim, 3 * h_dim, L, qkv);

      std::vector<double> attn_raw(L * h_dim, 0.0);
      for (std::uint64_t head = 0; head < nh; ++head) {
        for (std::uint64_t q = 0; q < L; ++q) {
          std::vector<double> sc(L, 0.0);
          double max_s = -std::numeric_limits<double>::infinity();
          for (std::uint64_t kk = 0; kk < L; ++kk) {
            double dot = 0.0;
            for (std::uint64_t d = 0; d < hd; ++d) {
              const double qv = qkv[(q * 3 * h_dim) + (head * hd) + d];
              const double kv = qkv[(kk * 3 * h_dim) + h_dim + (head * hd) + d];
              dot += qv * kv;
            }
            sc[kk] = (dot * attn_scale) + bias[((head * L + q) * L) + kk];
            max_s = std::max(max_s, sc[kk]);
          }
          double denom = 0.0;
          for (double& v : sc) {
            v = std::exp(v - max_s);
            denom += v;
          }
          for (std::uint64_t d = 0; d < hd; ++d) {
            double acc = 0.0;
            for (std::uint64_t kk = 0; kk < L; ++kk) {
              acc += (sc[kk] / denom) * qkv[(kk * 3 * h_dim) + (2 * h_dim) + (head * hd) + d];
            }
            attn_raw[(q * h_dim) + (head * hd) + d] = acc;
          }
        }
      }
      std::vector<double> attn_proj;
      LinearBiasRef(io.weights.at(lb + 3), io.weights.at(lb + 4), attn_raw, h_dim, h_dim, L,
                    attn_proj);
      for (std::size_t idx = 0; idx < h.size(); ++idx) h[idx] += attn_proj[idx];

      std::vector<double> m_norm = h;
      RmsRows(m_norm, h_dim, cfg.eps, io.weights.at(lb + 5));
      std::vector<double> m_up;
      LinearBiasRef(io.weights.at(lb + 6), io.weights.at(lb + 7), m_norm, h_dim, mlp, L, m_up);
      for (double& v : m_up) v = Silu(v);
      std::vector<double> m_down;
      LinearBiasRef(io.weights.at(lb + 8), io.weights.at(lb + 9), m_up, mlp, h_dim, L, m_down);
      for (std::size_t idx = 0; idx < h.size(); ++idx) h[idx] += m_down[idx];
    }

    // Output norm + anchor norm + factor projection + L2-normalized out/in/anchor vectors.
    RmsRows(h, h_dim, cfg.eps, W(kLcOutNorm));
    RmsRows(anchor_state, h_dim, cfg.eps, W(kLcAnchorNorm));
    std::vector<double> factor_in(L * 3 * h_dim, 0.0);
    for (std::uint64_t idx = 0; idx < L; ++idx) {
      for (std::uint64_t d = 0; d < h_dim; ++d) {
        const double hv = h[(idx * h_dim) + d];
        const double av = anchor_state[d];
        factor_in[(idx * 3 * h_dim) + d] = hv;
        factor_in[(idx * 3 * h_dim) + h_dim + d] = av;
        factor_in[(idx * 3 * h_dim) + (2 * h_dim) + d] = hv * av;
      }
    }
    std::vector<double> factor_h;
    LinearBiasRef(W(kLcFactorW), W(kLcFactorB), factor_in, 3 * h_dim, h_dim, L, factor_h);
    for (double& v : factor_h) v = Silu(v);

    std::vector<double> out_vec;
    LinearBiasRef(W(kLcOutHeadW), W(kLcOutHeadB), factor_h, h_dim, fdim, L, out_vec);
    L2NormRowsRef(out_vec, fdim, cfg.vector_eps);

    std::vector<double> in_vec;
    LinearBiasRef(W(kLcInHeadW), W(kLcInHeadB), factor_h, h_dim, fdim, L, in_vec);
    L2NormRowsRef(in_vec, fdim, cfg.vector_eps);

    std::vector<double> anchor_out;
    LinearBiasRef(W(kLcAnchorOutW), W(kLcAnchorOutB), anchor_state, h_dim, fdim, 1, anchor_out);
    L2NormRowsRef(anchor_out, fdim, cfg.vector_eps);

    // Greedy candidate walk across slots 0..n_slots-1.
    std::uint64_t prev_idx = 0;
    for (std::uint64_t i = 0; i < n_slots; ++i) {
      const std::span<const double> pred =
          i == 0 ? std::span<const double>(anchor_out)
                 : std::span<const double>(out_vec).subspan((((i - 1) * k) + prev_idx) * fdim, fdim);
      double best = -std::numeric_limits<double>::infinity();
      std::uint64_t best_j = 0;
      for (std::uint64_t j = 0; j < k; ++j) {
        const std::span<const double> inv =
            std::span<const double>(in_vec).subspan(((i * k) + j) * fdim, fdim);
        double dot = 0.0;
        for (std::uint64_t d = 0; d < fdim; ++d) dot += pred[d] * inv[d];
        const double sc = static_cast<double>(cfg.logit_scale) * dot;
        if (sc > best) {
          best = sc;
          best_j = j;
        }
      }
      prev_idx = best_j;
      if (io.greedy) {
        io.tokens_out.push_back(static_cast<std::int32_t>(cand_ids[(i * k) + best_j]));
      }
    }
    col += n_slots;
  }
  return {};
}

}  // namespace llmp::components::defs
