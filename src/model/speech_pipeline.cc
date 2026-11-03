// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "model/speech_pipeline.h"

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

std::expected<SpeechTokenizerResBlockGraphPlan, std::string> BuildSpeechTokenizerResBlockGraph(
    std::uint32_t num_frames, std::uint32_t in_channels, std::uint32_t pre_out_channels,
    std::uint32_t res_channels, std::uint32_t kernel_size) {
  if (num_frames == 0 || in_channels == 0 || pre_out_channels == 0 || res_channels == 0 ||
      kernel_size == 0 || res_channels > pre_out_channels) {
    return std::unexpected("invalid SpeechTokenizerResBlock graph dimensions");
  }

  ir::Builder b;
  b.SetJoined();

  const ir::TensorId latent_codes = b.Input(
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({num_frames, 1, in_channels})), "latent_codes");

  auto weight = [&](std::initializer_list<std::uint64_t> ne, std::uint16_t role,
                    std::string_view name) {
    return b.Weight(ir::Dense(format::Encoding::kF32, ir::ShapeOf(ne)),
                    ir::WeightRef{.stage = 0, .component = 0, .role = role, .layer = 0}, name);
  };

  const ir::TensorId decoder_0_conv_weight =
      weight({kernel_size, 1, in_channels, pre_out_channels}, 0, "decoder.decoder.0.conv.weight");
  const ir::TensorId decoder_0_conv_bias =
      weight({pre_out_channels}, 1, "decoder.decoder.0.conv.bias");
  const ir::TensorId act1_alpha =
      weight({1, 1, res_channels}, 2, "decoder.decoder.1.block.2.act1.alpha");
  const ir::TensorId act1_beta =
      weight({1, 1, res_channels}, 3, "decoder.decoder.1.block.2.act1.beta");
  const ir::TensorId conv1_weight = weight({kernel_size, 1, res_channels, res_channels}, 4,
                                           "decoder.decoder.1.block.2.conv1.conv.weight");
  const ir::TensorId conv1_bias =
      weight({res_channels}, 5, "decoder.decoder.1.block.2.conv1.conv.bias");
  const ir::TensorId act2_alpha =
      weight({1, 1, res_channels}, 6, "decoder.decoder.1.block.2.act2.alpha");
  const ir::TensorId act2_beta =
      weight({1, 1, res_channels}, 7, "decoder.decoder.1.block.2.act2.beta");
  const ir::TensorId conv2_weight =
      weight({1, 1, res_channels, res_channels}, 8, "decoder.decoder.1.block.2.conv2.conv.weight");
  const ir::TensorId conv2_bias =
      weight({res_channels}, 9, "decoder.decoder.1.block.2.conv2.conv.bias");

  const std::uint32_t pad = kernel_size - 1;

  // 1. Causal Conv1d stem: decoder.decoder.0.conv
  ir::TensorId dec0_in = latent_codes;
  if (pad > 0) {
    const ir::TensorId pad0 = b.Fill(ir::ShapeOf({pad, 1, in_channels}), 0.0F);
    dec0_in = b.Concat(pad0, latent_codes, 0);
  }
  const ir::TensorId pre_conv_output = b.Conv2d(decoder_0_conv_weight, dec0_in, decoder_0_conv_bias,
                                                {.stride = 1, .padding = 0, .dilation = 1});

  // Slice first res_channels [768] entering stage 1 residual block
  const auto res_shape = ir::ShapeOf({num_frames, 1, res_channels});
  const auto res_strides = ir::NaturalStrides(ir::Dense(format::Encoding::kF32, res_shape));
  const ir::TensorId x0 = b.View(pre_conv_output, res_shape, res_strides, 0);

  // SnakeBeta activation: x + (1 / exp(beta)) * sin(exp(alpha) * x)^2
  auto snake_beta = [&](ir::TensorId x, ir::TensorId alpha, ir::TensorId beta) {
    const ir::TensorId exp_alpha = b.Unary(alpha, ir::UnaryFn::kExp);
    const ir::TensorId exp_beta = b.Unary(beta, ir::UnaryFn::kExp);
    const ir::TensorId z = b.Mul(x, exp_alpha);
    const ir::TensorId z2 = b.Unary(z, ir::UnaryFn::kSqr);
    // 9th-order odd Taylor polynomial for sin(z) in Horner form:
    const ir::TensorId p3 = b.Scale(z2, 1.0F / 362880.0F, -1.0F / 5040.0F);
    const ir::TensorId p2 = b.Scale(b.Mul(z2, p3), 1.0F, 1.0F / 120.0F);
    const ir::TensorId p1 = b.Scale(b.Mul(z2, p2), 1.0F, -1.0F / 6.0F);
    const ir::TensorId p0 = b.Scale(b.Mul(z2, p1), 1.0F, 1.0F);
    const ir::TensorId sin_z = b.Mul(z, p0);
    const ir::TensorId sin2_z = b.Unary(sin_z, ir::UnaryFn::kSqr);
    return b.Add(x, b.Div(sin2_z, exp_beta));
  };

  // 2. Residual block: SnakeBeta1 -> Causal Conv1d (kernel=7) -> SnakeBeta2 -> Conv1d (kernel=1)
  const ir::TensorId act1_out = snake_beta(x0, act1_alpha, act1_beta);
  ir::TensorId conv1_in = act1_out;
  if (pad > 0) {
    const ir::TensorId pad1 = b.Fill(ir::ShapeOf({pad, 1, res_channels}), 0.0F);
    conv1_in = b.Concat(pad1, act1_out, 0);
  }
  const ir::TensorId conv1_out =
      b.Conv2d(conv1_weight, conv1_in, conv1_bias, {.stride = 1, .padding = 0, .dilation = 1});
  const ir::TensorId act2_out = snake_beta(conv1_out, act2_alpha, act2_beta);
  const ir::TensorId conv2_out =
      b.Conv2d(conv2_weight, act2_out, conv2_bias, {.stride = 1, .padding = 0, .dilation = 1});
  const ir::TensorId residual_output = b.Add(x0, conv2_out);

  b.Output(pre_conv_output);
  b.Output(residual_output);

  auto graph_res = std::move(b).Finish();
  if (!graph_res) {
    return std::unexpected(std::format(
        "BuildSpeechTokenizerResBlockGraph failed at node {}: {} ({})", graph_res.error().node,
        ir::GraphErrorName(graph_res.error().error), graph_res.error().detail));
  }

  return SpeechTokenizerResBlockGraphPlan{
      .graph = std::move(*graph_res),
      .latent_codes = latent_codes,
      .decoder_0_conv_weight = decoder_0_conv_weight,
      .decoder_0_conv_bias = decoder_0_conv_bias,
      .act1_alpha = act1_alpha,
      .act1_beta = act1_beta,
      .conv1_weight = conv1_weight,
      .conv1_bias = conv1_bias,
      .act2_alpha = act2_alpha,
      .act2_beta = act2_beta,
      .conv2_weight = conv2_weight,
      .conv2_bias = conv2_bias,
      .pre_conv_output = pre_conv_output,
      .residual_output = residual_output,
  };
}

std::expected<std::vector<float>, std::string> ExecuteSpeechTokenizerResBlockGraph(
    const SpeechTokenizerResBlockWeights& weights, std::span<const float> latent_codes,
    std::uint32_t num_frames) {
  if (num_frames == 0) {
    return std::unexpected("num_frames must be positive");
  }
  if (latent_codes.size() != static_cast<std::size_t>(num_frames) * weights.in_channels) {
    return std::unexpected("latent_codes size does not match num_frames * in_channels");
  }

  auto plan_res =
      BuildSpeechTokenizerResBlockGraph(num_frames, weights.in_channels, weights.pre_out_channels,
                                        weights.res_channels, weights.kernel_size);
  if (!plan_res) {
    return std::unexpected(plan_res.error());
  }
  const auto& plan = *plan_res;
  if (auto verify_res = ir::Verify(plan.graph); !verify_res) {
    return std::unexpected(
        std::format("SpeechTokenizerResBlock IR graph verification failed at node {}: {} ({})",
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

  if (auto r = bind(plan.latent_codes, latent_codes); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.decoder_0_conv_weight, weights.decoder_0_conv_weight); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.decoder_0_conv_bias, weights.decoder_0_conv_bias); !r)
    return std::unexpected(r.error());
  if (auto r = bind(plan.act1_alpha, weights.act1_alpha); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.act1_beta, weights.act1_beta); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.conv1_weight, weights.conv1_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.conv1_bias, weights.conv1_bias); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.act2_alpha, weights.act2_alpha); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.act2_beta, weights.act2_beta); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.conv2_weight, weights.conv2_weight); !r) return std::unexpected(r.error());
  if (auto r = bind(plan.conv2_bias, weights.conv2_bias); !r) return std::unexpected(r.error());

  if (auto run_res = exec.Run(); !run_res) {
    return std::unexpected(std::format("SpeechTokenizerResBlock IR graph execution failed: {}",
                                       run_res.error().detail));
  }

  auto out_res = exec.Values(plan.residual_output);
  if (!out_res) {
    return std::unexpected(out_res.error().detail);
  }
  return std::move(*out_res);
}

}  // namespace llmp::model
