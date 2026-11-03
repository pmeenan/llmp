// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/video_pipeline.h"

#include <array>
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

std::expected<Ltx25VideoVaeStageGraphPlan, std::string> BuildLtx25VideoVaeStageGraph(
    std::uint32_t num_tokens, std::uint32_t latent_channels, std::uint32_t hidden_size,
    std::uint32_t num_heads, std::uint32_t head_dim, std::uint32_t intermediate_size,
    float norm_eps) {
  if (num_tokens == 0 || latent_channels == 0 || hidden_size == 0 || num_heads == 0 ||
      head_dim == 0 || intermediate_size == 0) {
    return std::unexpected("all LTX-2.5 video VAE stage graph dimensions must be positive");
  }
  if (num_heads * head_dim != hidden_size) {
    return std::unexpected("num_heads * head_dim must equal hidden_size");
  }

  ir::Builder b;
  b.SetJoined();

  const ir::TensorId latents = b.Input(
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({latent_channels, num_tokens})), "latents");

  auto weight = [&](std::initializer_list<std::uint64_t> ne, std::uint16_t role,
                    std::string_view name) {
    return b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                    ir::WeightRef{.stage = 0, .component = 0, .role = role, .layer = 0}, name);
  };

  const std::uint64_t qkv_dim = 3ULL * hidden_size;
  const ir::TensorId conv_in_weight =
      weight({latent_channels, hidden_size}, 0, "decoder.conv_in.weight");
  const ir::TensorId conv_in_bias = weight({hidden_size}, 1, "decoder.conv_in.bias");
  const ir::TensorId norm1_weight = weight({hidden_size}, 2, "decoder.det_stages.0.0.norm1.weight");
  const ir::TensorId qkv_weight =
      weight({hidden_size, qkv_dim}, 3, "decoder.det_stages.0.0.attn.qkv.weight");
  const ir::TensorId qkv_bias = weight({qkv_dim}, 4, "decoder.det_stages.0.0.attn.qkv.bias");
  const ir::TensorId q_norm_weight =
      weight({head_dim}, 5, "decoder.det_stages.0.0.attn.q_norm.weight");
  const ir::TensorId k_norm_weight =
      weight({head_dim}, 6, "decoder.det_stages.0.0.attn.k_norm.weight");
  const ir::TensorId proj_weight =
      weight({hidden_size, hidden_size}, 7, "decoder.det_stages.0.0.attn.proj.weight");
  const ir::TensorId proj_bias = weight({hidden_size}, 8, "decoder.det_stages.0.0.attn.proj.bias");
  const ir::TensorId norm2_weight = weight({hidden_size}, 9, "decoder.det_stages.0.0.norm2.weight");
  const ir::TensorId w_gate_weight =
      weight({hidden_size, intermediate_size}, 10, "decoder.det_stages.0.0.mlp.w_gate.weight");
  const ir::TensorId w_up_weight =
      weight({hidden_size, intermediate_size}, 11, "decoder.det_stages.0.0.mlp.w_up.weight");
  const ir::TensorId w_down_weight =
      weight({intermediate_size, hidden_size}, 12, "decoder.det_stages.0.0.mlp.w_down.weight");

  // 1. Latent channel projection: decoder.conv_in [128 -> 2048]
  const ir::TensorId conv_in_output = b.Add(b.MatMul(conv_in_weight, latents), conv_in_bias);

  // 2. Stage 0.0 self-attention with fused QKV projection + bias and per-head Q/K RMSNorm
  const ir::TensorId norm1_out = b.Mul(b.RmsNorm(conv_in_output, norm_eps), norm1_weight);
  const ir::TensorId qkv = b.Add(b.MatMul(qkv_weight, norm1_out), qkv_bias);

  const auto slice_shape = ir::ShapeOf({hidden_size, num_tokens});
  const std::uint64_t row_bytes = qkv_dim * sizeof(float);
  const std::array<std::uint64_t, 4> slice_strides{
      sizeof(float),
      row_bytes,
      row_bytes * num_tokens,
      row_bytes * num_tokens,
  };
  const ir::TensorId q_lin = b.Cont(b.View(qkv, slice_shape, slice_strides, 0));
  const ir::TensorId k_lin =
      b.Cont(b.View(qkv, slice_shape, slice_strides, hidden_size * sizeof(float)));
  const ir::TensorId v_lin =
      b.Cont(b.View(qkv, slice_shape, slice_strides, 2ULL * hidden_size * sizeof(float)));

  const auto head_shape = ir::ShapeOf({head_dim, num_heads, num_tokens});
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
  const ir::TensorId attn_flat = b.Reshape(attn, ir::ShapeOf({hidden_size, num_tokens}));
  const ir::TensorId attn_proj = b.Add(b.MatMul(proj_weight, attn_flat), proj_bias);
  const ir::TensorId h1 = b.Add(conv_in_output, attn_proj);

  // 3. Stage 0.0 SwiGLU MLP
  const ir::TensorId norm2_out = b.Mul(b.RmsNorm(h1, norm_eps), norm2_weight);
  const ir::TensorId gate = b.MatMul(w_gate_weight, norm2_out);
  const ir::TensorId up = b.MatMul(w_up_weight, norm2_out);
  const ir::TensorId swiglu = b.Glu(gate, up, {.kind = ir::GluKind::kSwiGlu});
  const ir::TensorId mlp_down = b.MatMul(w_down_weight, swiglu);
  const ir::TensorId stage_output = b.Add(h1, mlp_down);

  b.Output(conv_in_output);
  b.Output(stage_output);

  auto graph_res = std::move(b).Finish();
  if (!graph_res) {
    return std::unexpected(std::format(
        "BuildLtx25VideoVaeStageGraph failed at node {}: {} ({})", graph_res.error().node,
        ir::GraphErrorName(graph_res.error().error), graph_res.error().detail));
  }

  return Ltx25VideoVaeStageGraphPlan{
      .graph = std::move(*graph_res),
      .latents = latents,
      .conv_in_weight = conv_in_weight,
      .conv_in_bias = conv_in_bias,
      .norm1_weight = norm1_weight,
      .qkv_weight = qkv_weight,
      .qkv_bias = qkv_bias,
      .q_norm_weight = q_norm_weight,
      .k_norm_weight = k_norm_weight,
      .proj_weight = proj_weight,
      .proj_bias = proj_bias,
      .norm2_weight = norm2_weight,
      .w_gate_weight = w_gate_weight,
      .w_up_weight = w_up_weight,
      .w_down_weight = w_down_weight,
      .conv_in_output = conv_in_output,
      .stage_output = stage_output,
  };
}

std::expected<Ltx25VideoVaeStageExecutionResult, std::string> ExecuteLtx25VideoVaeStageGraph(
    const Ltx25VideoVaeStageWeights& weights, std::span<const float> latents,
    std::uint32_t num_tokens, float norm_eps) {
  if (num_tokens == 0) {
    return std::unexpected("num_tokens must be positive");
  }
  if (latents.size() != static_cast<std::size_t>(num_tokens) * weights.latent_channels) {
    return std::unexpected("latents size does not match num_tokens * latent_channels");
  }

  auto plan_res = BuildLtx25VideoVaeStageGraph(
      num_tokens, weights.latent_channels, weights.hidden_size, weights.num_heads, weights.head_dim,
      weights.intermediate_size, norm_eps);
  if (!plan_res) {
    return std::unexpected(plan_res.error());
  }
  const auto& plan = *plan_res;
  if (auto verify_res = ir::Verify(plan.graph); !verify_res) {
    return std::unexpected(
        std::format("LTX-2.5 video VAE stage IR graph verification failed at node {}: {} ({})",
                    verify_res.error().node, ir::GraphErrorName(verify_res.error().error),
                    verify_res.error().detail));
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

  if (auto r = bind(plan.latents, latents); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.conv_in_weight, weights.conv_in_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.conv_in_bias, weights.conv_in_bias); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.norm1_weight, weights.norm1_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.qkv_weight, weights.qkv_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.qkv_bias, weights.qkv_bias); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.q_norm_weight, weights.q_norm_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.k_norm_weight, weights.k_norm_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.proj_weight, weights.proj_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.proj_bias, weights.proj_bias); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.norm2_weight, weights.norm2_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.w_gate_weight, weights.w_gate_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.w_up_weight, weights.w_up_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.w_down_weight, weights.w_down_weight); !r)
    return std::unexpected(r.error());

  if (auto run_res = exec.Run(); !run_res) {
    return std::unexpected(std::format("LTX-2.5 video VAE stage IR graph execution failed: {}",
                                       run_res.error().detail));
  }

  auto conv_out = exec.Values(plan.conv_in_output);
  if (!conv_out) return std::unexpected(conv_out.error().detail);
  auto stage_out = exec.Values(plan.stage_output);
  if (!stage_out) return std::unexpected(stage_out.error().detail);

  return Ltx25VideoVaeStageExecutionResult{
      .conv_in_output = std::move(*conv_out),
      .stage_output = std::move(*stage_out),
  };
}

}  // namespace llmp::model
