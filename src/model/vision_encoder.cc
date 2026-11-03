// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/vision_encoder.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {

std::expected<Gemma4VisionGraphPlan, std::string> BuildGemma4VisionLayerAndAdapterGraph(
    std::uint32_t num_patches, std::uint32_t patch_dim, std::uint32_t hidden_size,
    std::uint32_t num_heads, std::uint32_t head_dim, std::uint32_t intermediate_size,
    std::uint32_t out_hidden_size, std::uint32_t max_position_buckets, float norm_eps) {
  if (num_patches == 0 || patch_dim == 0 || hidden_size == 0 || num_heads == 0 || head_dim == 0 ||
      intermediate_size == 0 || out_hidden_size == 0 || max_position_buckets == 0) {
    return std::unexpected("all Gemma 4 vision graph dimensions must be positive");
  }
  if (num_heads * head_dim != hidden_size) {
    return std::unexpected("num_heads * head_dim must equal hidden_size");
  }

  ir::Builder b;
  b.SetJoined();

  const ir::TensorId patches =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({patch_dim, num_patches})), "patches");
  const ir::TensorId pos_y =
      b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({num_patches})), "pos_y");
  const ir::TensorId pos_x =
      b.Input(ir::Dense(format::Encoding::kI32, ir::ShapeOf({num_patches})), "pos_x");

  auto weight = [&](std::initializer_list<std::uint64_t> ne, std::uint16_t role,
                    std::string_view name) {
    return b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                    ir::WeightRef{.stage = 0, .component = 0, .role = role, .layer = 0}, name);
  };

  const ir::TensorId input_proj_weight =
      weight({patch_dim, hidden_size}, 0, "model.vision_tower.patch_embedder.input_proj.weight");
  const ir::TensorId position_embedding_table =
      weight({hidden_size, max_position_buckets, 2}, 1,
             "model.vision_tower.patch_embedder.position_embedding_table");
  const ir::TensorId input_layernorm_weight =
      weight({hidden_size}, 2, "model.vision_tower.encoder.layers.0.input_layernorm.weight");
  const ir::TensorId q_proj_weight = weight(
      {hidden_size, hidden_size}, 3, "model.vision_tower.encoder.layers.0.self_attn.q_proj.weight");
  const ir::TensorId k_proj_weight = weight(
      {hidden_size, hidden_size}, 4, "model.vision_tower.encoder.layers.0.self_attn.k_proj.weight");
  const ir::TensorId v_proj_weight = weight(
      {hidden_size, hidden_size}, 5, "model.vision_tower.encoder.layers.0.self_attn.v_proj.weight");
  const ir::TensorId o_proj_weight = weight(
      {hidden_size, hidden_size}, 6, "model.vision_tower.encoder.layers.0.self_attn.o_proj.weight");
  const ir::TensorId q_norm_weight =
      weight({head_dim}, 7, "model.vision_tower.encoder.layers.0.self_attn.q_norm.weight");
  const ir::TensorId k_norm_weight =
      weight({head_dim}, 8, "model.vision_tower.encoder.layers.0.self_attn.k_norm.weight");
  const ir::TensorId post_attention_layernorm_weight = weight(
      {hidden_size}, 9, "model.vision_tower.encoder.layers.0.post_attention_layernorm.weight");
  const ir::TensorId pre_feedforward_layernorm_weight = weight(
      {hidden_size}, 10, "model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight");
  const ir::TensorId gate_proj_weight =
      weight({hidden_size, intermediate_size}, 11,
             "model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight");
  const ir::TensorId up_proj_weight =
      weight({hidden_size, intermediate_size}, 12,
             "model.vision_tower.encoder.layers.0.mlp.up_proj.linear.weight");
  const ir::TensorId down_proj_weight =
      weight({intermediate_size, hidden_size}, 13,
             "model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight");
  const ir::TensorId post_feedforward_layernorm_weight = weight(
      {hidden_size}, 14, "model.vision_tower.encoder.layers.0.post_feedforward_layernorm.weight");
  const ir::TensorId embedding_projection_weight =
      weight({hidden_size, out_hidden_size}, 15, "model.embed_vision.embedding_projection.weight");

  // 1. Patch embedding + 2D learned position embeddings
  const ir::TensorId patch_emb = b.MatMul(input_proj_weight, patches);
  const auto pos_table_shape = ir::ShapeOf({hidden_size, max_position_buckets});
  const auto pos_table_strides =
      ir::NaturalStrides(ir::Dense(format::Encoding::kF32, pos_table_shape));
  const ir::TensorId pos_table_y =
      b.View(position_embedding_table, pos_table_shape, pos_table_strides, 0);
  const ir::TensorId pos_table_x =
      b.View(position_embedding_table, pos_table_shape, pos_table_strides,
             static_cast<std::uint64_t>(hidden_size) * max_position_buckets * sizeof(float));
  const ir::TensorId pos_emb_y = b.GetRows(pos_table_y, pos_y);
  const ir::TensorId pos_emb_x = b.GetRows(pos_table_x, pos_x);
  const ir::TensorId h0 = b.Add(b.Add(patch_emb, pos_emb_y), pos_emb_x);

  // 2. Encoder layer 0 self-attention with per-head Q/K RMSNorm and post-attention RMSNorm
  const ir::TensorId norm_in = b.Mul(b.RmsNorm(h0, norm_eps), input_layernorm_weight);
  const ir::TensorId q_lin = b.MatMul(q_proj_weight, norm_in);
  const ir::TensorId k_lin = b.MatMul(k_proj_weight, norm_in);
  const ir::TensorId v_lin = b.MatMul(v_proj_weight, norm_in);

  const auto head_shape = ir::ShapeOf({head_dim, num_heads, num_patches});
  const ir::TensorId q_heads = b.Reshape(q_lin, head_shape);
  const ir::TensorId k_heads = b.Reshape(k_lin, head_shape);
  const ir::TensorId v_heads = b.Reshape(v_lin, head_shape);

  const ir::TensorId q_normed = b.Mul(b.RmsNorm(q_heads, norm_eps), q_norm_weight);
  const ir::TensorId k_normed = b.Mul(b.RmsNorm(k_heads, norm_eps), k_norm_weight);

  const ir::TensorId q_perm = b.Permute(q_normed, {0, 2, 1, 3});
  const ir::TensorId k_perm = b.Permute(k_normed, {0, 2, 1, 3});
  const ir::TensorId v_perm = b.Permute(v_heads, {0, 2, 1, 3});

  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  const ir::TensorId attn = b.Attention(q_perm, k_perm, v_perm, {}, {}, {.scale = attn_scale});
  const ir::TensorId attn_flat = b.Reshape(attn, ir::ShapeOf({hidden_size, num_patches}));
  const ir::TensorId attn_proj = b.MatMul(o_proj_weight, attn_flat);
  const ir::TensorId attn_post =
      b.Mul(b.RmsNorm(attn_proj, norm_eps), post_attention_layernorm_weight);
  const ir::TensorId h1 = b.Add(h0, attn_post);

  // 3. Encoder layer 0 GeGLU MLP with pre- and post-feedforward RMSNorm
  const ir::TensorId ffn_in = b.Mul(b.RmsNorm(h1, norm_eps), pre_feedforward_layernorm_weight);
  const ir::TensorId gate = b.MatMul(gate_proj_weight, ffn_in);
  const ir::TensorId up = b.MatMul(up_proj_weight, ffn_in);
  const ir::TensorId geglu = b.Glu(gate, up, {.kind = ir::GluKind::kGeGluTanh});
  const ir::TensorId ffn_down = b.MatMul(down_proj_weight, geglu);
  const ir::TensorId ffn_post =
      b.Mul(b.RmsNorm(ffn_down, norm_eps), post_feedforward_layernorm_weight);
  const ir::TensorId layer_output = b.Add(h1, ffn_post);

  // 4. Multimodal vision embedding adapter projection [768 -> 1536]
  const ir::TensorId projected_output = b.MatMul(embedding_projection_weight, layer_output);

  b.Output(layer_output);
  b.Output(projected_output);

  auto graph_res = std::move(b).Finish();
  if (!graph_res) {
    return std::unexpected(std::format(
        "BuildGemma4VisionLayerAndAdapterGraph failed at node {}: {} ({})", graph_res.error().node,
        ir::GraphErrorName(graph_res.error().error), graph_res.error().detail));
  }

  return Gemma4VisionGraphPlan{
      .graph = std::move(*graph_res),
      .patches = patches,
      .pos_y = pos_y,
      .pos_x = pos_x,
      .input_proj_weight = input_proj_weight,
      .position_embedding_table = position_embedding_table,
      .input_layernorm_weight = input_layernorm_weight,
      .q_proj_weight = q_proj_weight,
      .k_proj_weight = k_proj_weight,
      .v_proj_weight = v_proj_weight,
      .o_proj_weight = o_proj_weight,
      .q_norm_weight = q_norm_weight,
      .k_norm_weight = k_norm_weight,
      .post_attention_layernorm_weight = post_attention_layernorm_weight,
      .pre_feedforward_layernorm_weight = pre_feedforward_layernorm_weight,
      .gate_proj_weight = gate_proj_weight,
      .up_proj_weight = up_proj_weight,
      .down_proj_weight = down_proj_weight,
      .post_feedforward_layernorm_weight = post_feedforward_layernorm_weight,
      .embedding_projection_weight = embedding_projection_weight,
      .layer_output = layer_output,
      .projected_output = projected_output,
  };
}

std::expected<Gemma4VisionExecutionResult, std::string> ExecuteGemma4VisionLayerAndAdapterGraph(
    const Gemma4VisionLayerWeights& weights, std::span<const float> patches,
    std::span<const float> pos_y, std::span<const float> pos_x, std::uint32_t num_patches,
    float norm_eps) {
  if (num_patches == 0) {
    return std::unexpected("num_patches must be positive");
  }
  if (patches.size() != static_cast<std::size_t>(num_patches) * weights.patch_dim) {
    return std::unexpected("patches size does not match num_patches * patch_dim");
  }
  if (pos_y.size() != num_patches || pos_x.size() != num_patches) {
    return std::unexpected("pos_y and pos_x sizes must equal num_patches");
  }

  auto plan_res = BuildGemma4VisionLayerAndAdapterGraph(
      num_patches, weights.patch_dim, weights.hidden_size, weights.num_heads, weights.head_dim,
      weights.intermediate_size, weights.out_hidden_size, weights.max_position_buckets, norm_eps);
  if (!plan_res) {
    return std::unexpected(plan_res.error());
  }
  const auto& plan = *plan_res;
  if (auto verify_res = ir::Verify(plan.graph); !verify_res) {
    return std::unexpected(std::format(
        "Gemma 4 vision IR graph verification failed at node {}: {} ({})", verify_res.error().node,
        ir::GraphErrorName(verify_res.error().error), verify_res.error().detail));
  }

  auto exec_res = kernels::reference::Executor::Create(plan.graph);
  if (!exec_res) {
    return std::unexpected(exec_res.error().detail);
  }
  auto& exec = *exec_res;

  auto bind = [&](ir::TensorId id,
                  std::span<const float> vals) -> std::expected<void, std::string> {
    if (auto r = exec.BindValues(id, vals); !r) {
      return std::unexpected(r.error().detail);
    }
    return {};
  };

  if (auto r = bind(plan.patches, patches); !r) return std::unexpected(r.error());
  std::vector<std::int64_t> pos_y_i64(num_patches);
  std::vector<std::int64_t> pos_x_i64(num_patches);
  for (std::uint32_t i = 0; i < num_patches; ++i) {
    pos_y_i64[i] = static_cast<std::int64_t>(std::llround(pos_y[i]));
    pos_x_i64[i] = static_cast<std::int64_t>(std::llround(pos_x[i]));
  }
  if (auto r = exec.BindInts(plan.pos_y, pos_y_i64); !r) {
    return std::unexpected(r.error().detail);
  }
  if (auto r = exec.BindInts(plan.pos_x, pos_x_i64); !r) {
    return std::unexpected(r.error().detail);
  }
  if (auto r = bind(plan.input_proj_weight, weights.input_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.position_embedding_table, weights.position_embedding_table); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.input_layernorm_weight, weights.input_layernorm_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.q_proj_weight, weights.q_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.k_proj_weight, weights.k_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.v_proj_weight, weights.v_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.o_proj_weight, weights.o_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.q_norm_weight, weights.q_norm_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.k_norm_weight, weights.k_norm_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.post_attention_layernorm_weight, weights.post_attention_layernorm_weight);
      !r)
    return std::unexpected(r.error());
  if (auto r =
          bind(plan.pre_feedforward_layernorm_weight, weights.pre_feedforward_layernorm_weight);
      !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.gate_proj_weight, weights.gate_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.up_proj_weight, weights.up_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.down_proj_weight, weights.down_proj_weight); !r)
    return std::unexpected(r.error());
  if (auto r =
          bind(plan.post_feedforward_layernorm_weight, weights.post_feedforward_layernorm_weight);
      !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.embedding_projection_weight, weights.embedding_projection_weight); !r)
    return std::unexpected(r.error());

  if (auto run_res = exec.Run(); !run_res) {
    return std::unexpected(
        std::format("Gemma 4 vision IR graph execution failed: {}", run_res.error().detail));
  }

  auto layer_out = exec.Values(plan.layer_output);
  if (!layer_out) return std::unexpected(layer_out.error().detail);
  auto proj_out = exec.Values(plan.projected_output);
  if (!proj_out) return std::unexpected(proj_out.error().detail);

  return Gemma4VisionExecutionResult{
      .layer_output = std::move(*layer_out),
      .projected_output = std::move(*proj_out),
  };
}

}  // namespace llmp::model
