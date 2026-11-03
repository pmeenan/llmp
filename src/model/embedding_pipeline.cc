// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/embedding_pipeline.h"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/verify.h"
#include "kernels/reference/exec.h"

namespace llmp::model {

std::expected<std::vector<float>, std::string> BuildEmbeddingPoolWeights(
    std::span<const std::uint8_t> attention_mask, std::uint32_t seq_len) {
  if (seq_len == 0) {
    return std::unexpected("seq_len must be positive");
  }
  if (!attention_mask.empty() && attention_mask.size() != seq_len) {
    return std::unexpected("attention_mask size does not match seq_len");
  }

  std::uint32_t active_count = 0;
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    if (attention_mask.empty() || attention_mask[t] != 0) {
      ++active_count;
    }
  }
  if (active_count == 0) {
    return std::unexpected("mean pooling active token count is zero");
  }

  const float inv_n = 1.0F / static_cast<float>(active_count);
  std::vector<float> weights(seq_len, 0.0F);
  for (std::uint32_t t = 0; t < seq_len; ++t) {
    if (attention_mask.empty() || attention_mask[t] != 0) {
      weights[t] = inv_n;
    }
  }
  return weights;
}

std::expected<EmbeddingGemma2HeadGraphPlan, std::string> BuildEmbeddingGemma2HeadGraph(
    std::uint32_t seq_len, std::uint32_t hidden_dim, std::uint32_t embedding_dim,
    std::uint32_t target_dim, bool apply_rms_norm, float norm_eps, float l2_eps) {
  if (seq_len == 0 || hidden_dim == 0 || embedding_dim == 0) {
    return std::unexpected("seq_len, hidden_dim, and embedding_dim must be positive");
  }
  if (target_dim == 0 || target_dim > embedding_dim) {
    return std::unexpected("target_dim must be in [1, embedding_dim]");
  }
  if (!IsSupportedMatryoshkaDim(target_dim) && target_dim != embedding_dim) {
    return std::unexpected(std::format("unsupported Matryoshka target dimension: {}", target_dim));
  }

  ir::Builder b;
  b.SetJoined();

  const ir::TensorId hidden_states = b.Input(
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_dim, seq_len})), "hidden_states");
  const ir::TensorId pool_weights =
      b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, seq_len})), "pool_weights");

  ir::TensorId norm_weight{};
  ir::TensorId x = hidden_states;
  if (apply_rms_norm) {
    norm_weight = b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_dim})),
                           ir::WeightRef{.stage = 0, .component = 0, .role = 0, .layer = 0},
                           "language_model.norm.weight");
    x = b.Mul(b.RmsNorm(x, norm_eps), norm_weight);
  }

  const ir::TensorId projection_weight =
      b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf({hidden_dim, embedding_dim})),
               ir::WeightRef{.stage = 0, .component = 0, .role = 1, .layer = 0},
               "language_model.embedding_projection.weight");

  const ir::TensorId weighted = b.Mul(x, pool_weights);
  const ir::TensorId pooled_mean =
      b.Pool(weighted, {}, {.ratio = seq_len, .kind = ir::PoolKind::kMean});
  const ir::TensorId pooled_output = b.Scale(pooled_mean, static_cast<float>(seq_len));
  const ir::TensorId projected_output = b.MatMul(projection_weight, pooled_output);

  ir::TensorId truncated = projected_output;
  if (target_dim < embedding_dim) {
    const auto trunc_shape = ir::ShapeOf({target_dim, 1});
    const auto trunc_strides = ir::NaturalStrides(ir::Dense(format::Encoding::kF32, trunc_shape));
    truncated = b.View(projected_output, trunc_shape, trunc_strides, 0);
  }
  const ir::TensorId normalized_output = b.L2Norm(truncated, l2_eps);

  b.Output(pooled_output);
  b.Output(projected_output);
  b.Output(normalized_output);

  auto graph_res = std::move(b).Finish();
  if (!graph_res) {
    return std::unexpected(std::format(
        "BuildEmbeddingGemma2HeadGraph failed at node {}: {} ({})", graph_res.error().node,
        ir::GraphErrorName(graph_res.error().error), graph_res.error().detail));
  }
  return EmbeddingGemma2HeadGraphPlan{
      .graph = std::move(*graph_res),
      .hidden_states = hidden_states,
      .pool_weights = pool_weights,
      .norm_weight = norm_weight,
      .projection_weight = projection_weight,
      .pooled_output = pooled_output,
      .projected_output = projected_output,
      .normalized_output = normalized_output,
  };
}

std::expected<std::vector<float>, std::string> ExecuteEmbeddingGemma2HeadGraph(
    const EmbeddingGemma2HeadWeights& weights, std::span<const float> hidden_states,
    std::span<const std::uint8_t> attention_mask, std::uint32_t seq_len, std::uint32_t target_dim,
    bool apply_rms_norm, float norm_eps, float l2_eps) {
  if (seq_len == 0 || weights.hidden_dim == 0 || weights.embedding_dim == 0) {
    return std::unexpected("seq_len, hidden_dim, and embedding_dim must be positive");
  }
  if (hidden_states.size() != static_cast<std::size_t>(seq_len) * weights.hidden_dim) {
    return std::unexpected("hidden_states size does not match seq_len * hidden_dim");
  }
  if (weights.embedding_projection_weight.size() !=
      static_cast<std::size_t>(weights.embedding_dim) * weights.hidden_dim) {
    return std::unexpected(
        "embedding_projection_weight size does not match embedding_dim * hidden_dim");
  }
  if (apply_rms_norm && weights.norm_weight.size() != weights.hidden_dim) {
    return std::unexpected("norm_weight size does not match hidden_dim");
  }

  auto pool_weights = BuildEmbeddingPoolWeights(attention_mask, seq_len);
  if (!pool_weights) {
    return std::unexpected(pool_weights.error());
  }

  auto plan_res = BuildEmbeddingGemma2HeadGraph(seq_len, weights.hidden_dim, weights.embedding_dim,
                                                target_dim, apply_rms_norm, norm_eps, l2_eps);
  if (!plan_res) {
    return std::unexpected(plan_res.error());
  }
  const auto& plan = *plan_res;
  if (auto verify_res = ir::Verify(plan.graph); !verify_res) {
    return std::unexpected(
        std::format("EmbeddingGemma 2 IR graph verification failed at node {}: {} ({})",
                    verify_res.error().node, ir::GraphErrorName(verify_res.error().error),
                    verify_res.error().detail));
  }

  auto exec_res = kernels::reference::Executor::Create(plan.graph);
  if (!exec_res) {
    return std::unexpected(exec_res.error().detail);
  }
  auto& exec = *exec_res;
  if (auto r = exec.BindValues(plan.hidden_states, hidden_states); !r) {
    return std::unexpected(r.error().detail);
  }
  if (auto r = exec.BindValues(plan.pool_weights, *pool_weights); !r) {
    return std::unexpected(r.error().detail);
  }
  if (auto r = exec.BindValues(plan.projection_weight, weights.embedding_projection_weight); !r) {
    return std::unexpected(r.error().detail);
  }
  if (apply_rms_norm) {
    if (auto r = exec.BindValues(plan.norm_weight, weights.norm_weight); !r) {
      return std::unexpected(r.error().detail);
    }
  }
  if (auto run_res = exec.Run(); !run_res) {
    return std::unexpected(
        std::format("EmbeddingGemma 2 IR graph execution failed: {}", run_res.error().detail));
  }
  auto out_res = exec.Values(plan.normalized_output);
  if (!out_res) {
    return std::unexpected(out_res.error().detail);
  }
  return std::move(*out_res);
}

}  // namespace llmp::model
