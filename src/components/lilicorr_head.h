// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// LiLiCorr 2-layer candidate-lattice corrector head (vLLM's lilicorr.py
// LiLiCorrHead + DFlash2Speculator greedy candidate walk): shared helper
// invoked by `head.linear` when `lilicorr_topk > 0`.
//
// Emits pure graph IR (TopK, exact log-softmax, 5 candidate features, LayerNorm,
// feature MLP, token/pass/context projections, 2-layer lattice transformer with
// relative/same-slot or pre-materialized attention bias, factor projection,
// L2-normalized out/in/anchor factors, and greedy candidate walk) so the entire
// trunk + corrector captures inside a single CUDA graph with zero host syncs,
// alongside an exact FP64 scalar reference.

#ifndef LLMP_COMPONENTS_LILICORR_HEAD_H_
#define LLMP_COMPONENTS_LILICORR_HEAD_H_

#include <array>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "ir/graph.h"

namespace llmp::components::defs {

inline constexpr std::array kLiLiCorrParams{
    // Candidate top-K per output slot (power of two in 1..16; 0 disables LiLiCorr).
    ParamSpec{.name = "lilicorr_topk",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 16,
              .fallback = 0},
    ParamSpec{.name = "lilicorr_hidden",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    ParamSpec{.name = "lilicorr_heads",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 256,
              .fallback = 0},
    ParamSpec{.name = "lilicorr_mlp_hidden",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 262144,
              .fallback = 0},
    ParamSpec{.name = "lilicorr_factor_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 65536,
              .fallback = 0},
    // Trained draft block size B (number of candidate slots = B - 1).
    ParamSpec{.name = "lilicorr_block_size",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 64,
              .fallback = 0},
    ParamSpec{.name = "lilicorr_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "lilicorr_vector_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-4},
    ParamSpec{.name = "lilicorr_logit_scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 8.0},
    // true: pre-materialized attention_bias [L, L, heads] (GGUF);
    // false: relative_slot_bias [2*B-1, heads] + same_slot_bias [heads] (native).
    ParamSpec{.name = "lilicorr_attn_bias",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};

enum LiLiCorrRoleOffset : std::uint16_t {
  kLcTable = 0,
  kLcTokenProj,
  kLcTokenBias,
  kLcPassProj,
  kLcPassBias,
  kLcFeatNormW,
  kLcFeatNormB,
  kLcFeatUpW,
  kLcFeatUpB,
  kLcFeatDownW,
  kLcFeatDownB,
  kLcSlotEmb,
  kLcRankEmb,
  kLcRelBias,
  kLcSameBias,
  kLcAttnBias,
  kLcCtxProj,
  kLcCtxBias,
  kLcL0AttnNorm,
  kLcL0InProjW,
  kLcL0InProjB,
  kLcL0OutProjW,
  kLcL0OutProjB,
  kLcL0MlpNorm,
  kLcL0MlpUpW,
  kLcL0MlpUpB,
  kLcL0MlpDownW,
  kLcL0MlpDownB,
  kLcL1AttnNorm,
  kLcL1InProjW,
  kLcL1InProjB,
  kLcL1OutProjW,
  kLcL1OutProjB,
  kLcL1MlpNorm,
  kLcL1MlpUpW,
  kLcL1MlpUpB,
  kLcL1MlpDownW,
  kLcL1MlpDownB,
  kLcOutNorm,
  kLcAnchorNorm,
  kLcFactorW,
  kLcFactorB,
  kLcOutHeadW,
  kLcOutHeadB,
  kLcInHeadW,
  kLcInHeadB,
  kLcAnchorOutW,
  kLcAnchorOutB,
  kLcRoleCount,
};

inline constexpr std::array<WeightRole, kLcRoleCount> kLiLiCorrRoles{
    WeightRole{.name = "lilicorr_table", .import_transform = {.row_table = true}},
    WeightRole{.name = "lilicorr_token_proj"},
    WeightRole{.name = "lilicorr_token_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_pass_proj"},
    WeightRole{.name = "lilicorr_pass_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_feat_norm_w", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_feat_norm_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_feat_up_w"},
    WeightRole{.name = "lilicorr_feat_up_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_feat_down_w"},
    WeightRole{.name = "lilicorr_feat_down_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_slot_emb",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_unit_axes = true}},
    WeightRole{.name = "lilicorr_rank_emb",
               .encodings = kNormEncodings,
               .f32_read = true,
               .import_transform = {.squeeze_unit_axes = true}},
    WeightRole{.name = "lilicorr_rel_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_same_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_attn_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_ctx_proj"},
    WeightRole{.name = "lilicorr_ctx_bias", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_attn_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_in_proj_w"},
    WeightRole{.name = "lilicorr_l0_in_proj_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_out_proj_w"},
    WeightRole{.name = "lilicorr_l0_out_proj_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_mlp_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_mlp_up_w"},
    WeightRole{.name = "lilicorr_l0_mlp_up_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l0_mlp_down_w"},
    WeightRole{.name = "lilicorr_l0_mlp_down_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_attn_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_in_proj_w"},
    WeightRole{.name = "lilicorr_l1_in_proj_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_out_proj_w"},
    WeightRole{.name = "lilicorr_l1_out_proj_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_mlp_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_mlp_up_w"},
    WeightRole{.name = "lilicorr_l1_mlp_up_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_l1_mlp_down_w"},
    WeightRole{.name = "lilicorr_l1_mlp_down_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_out_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_anchor_norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_factor_w"},
    WeightRole{.name = "lilicorr_factor_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_out_head_w"},
    WeightRole{.name = "lilicorr_out_head_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_in_head_w"},
    WeightRole{.name = "lilicorr_in_head_b", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "lilicorr_anchor_out_w"},
    WeightRole{.name = "lilicorr_anchor_out_b", .encodings = kNormEncodings, .f32_read = true},
};

std::expected<void, std::string> LiLiCorrShapes(const Instance& in, std::uint16_t base_role,
                                                std::vector<RoleShape>& out);

std::expected<ir::TensorId, std::string> LiLiCorrWalk(Fragment& f, ir::TensorId logits,
                                                      ir::TensorId rows, std::uint16_t base_role);

std::expected<void, std::string> LiLiCorrReference(RefIO& io, std::span<const double> logits_all,
                                                   std::span<const double> rows_all,
                                                   std::uint64_t vocab, std::uint16_t base_role);

}  // namespace llmp::components::defs

#endif  // LLMP_COMPONENTS_LILICORR_HEAD_H_
