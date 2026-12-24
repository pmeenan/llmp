// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// The feed-forward pieces (moe.h), and ffn.moe, version 1: a routed-expert
// feed-forward block with a dense GLU beside it (Gemma 4 26B-A4B's layer,
// llama.cpp's gemma4.cpp). Placement "parallel": the dense GLU of the
// RMS-normed stream, post-normed; the routed experts of the stream normed
// by their own norm, routed from the stream's unweighted, scaled norm
// (moe.h's router), reduced in slot order and post-normed; their sum
// post-normed and added to the stream. Placement "none" (Qwen3.8's layer,
// llama.cpp's qwen4exp.cpp, inside hyper-connections: no norm of its own):
// the routed experts of the stream, routed from the stream itself
// (router_input "stream"), each projection by its per-expert tensor scale
// where their individual scale flags are set (down's in the reduce), and the shared expert's
// GLU of the stream behind its sigmoid gate (`shared_gate`: the stream's
// product with the gate's row), added to them. The route and reduce shapes
// are its parameters (experts, used, the expert width), not constants.
// DeepSeek V4's layer (deepseek4.cpp's build_moe_ffn call): placement
// "none", the router over the stream summed in F32 (`router_f32`),
// sqrt(softplus) probabilities chosen by the highest plus a learned bias
// per expert (router "sqrt_softplus"), or in its first layers by a
// token-hash side input (router "hash", its side input `hash`), the
// selected weights renormalized and scaled (`route_scale`); the routed
// experts' and the ungated shared expert's clamped SwiGLU (activation
// "silu_clamp", `limit` and `shared_limit`).
//
// side.hash, version 1: a token-hash side input (DeepSeek V4's
// ffn_gate_tid2eid): each row's `used` experts, the row's token's row of a
// table I32 [used, vocabulary] that the engine reads by rows on demand (a
// host table: the engine checks every id it reads against `experts`
// before the step (runtime/component_admission.h's stored hash-table check), since the
// expert products index memory with them), as ids I32 [used, rows] that
// its layer's hash router reads.
//
// It splits by experts (expert parallelism): each device holds its own
// experts' matrices whole, the routing and the dense GLU whole on every
// device; the reduce's partial sums join in an all-reduce
// (planner/partition.h).

#include "components/moe.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/spatial.h"
#include "components/spatial_stream.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components {
namespace moe {

namespace {
float RoundBf16Val(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    if ((bits & 0x007FFFFFU) != 0U) bits |= 0x00400000U;
    bits &= 0xFFFF0000U;
  } else {
    bits = (bits + (0x00007FFFU + ((bits >> 16U) & 1U))) & 0xFFFF0000U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

double ClampedRelu2Of(double x, float clamp_scale) {
  if (clamp_scale > 0.0F) {
    const float clamped = clamp_scale * std::tanh(static_cast<float>(x) / clamp_scale);
    x = static_cast<double>(RoundBf16Val(clamped));
  }
  const double r = std::max(0.0, x);
  return r * r;
}

ir::TensorId EmitClampedRelu2(ir::Builder& b, ir::TensorId u, float clamp_scale) {
  if (clamp_scale > 0.0F) {
    // Use Scale -> Tanh -> Scale (matching blocks.cc softcap) so CUDA lowers cleanly.
    u = b.Scale(u, 1.0F / clamp_scale);
    u = b.Unary(u, ir::UnaryFn::kTanh);
    u = b.Scale(u, clamp_scale);
    u = b.Convert(b.Convert(u, format::Encoding::kBF16), format::Encoding::kF32);
  }
  const ir::TensorId r = b.Unary(u, ir::UnaryFn::kRelu);
  return b.Mul(r, r);
}
}  // namespace

ir::TensorId EmitGlu(ir::Builder& b, ir::TensorId h, ir::TensorId gate, ir::TensorId up,
                     ir::TensorId down, ir::GluKind kind, float limit, std::uint64_t hidden) {
  const std::uint64_t width = defs::Desc(b, h).ne(0);
  if (!gate.valid()) {
    const ir::TensorId pair = defs::Linear(b, up, h, hidden != 0 ? 2 * hidden : std::uint64_t{0});
    const ir::TensorDesc pd = defs::Desc(b, pair);
    const std::uint64_t half_dim = pd.ne(0) / 2;
    const std::uint64_t rows = pd.ne(1);
    const format::Shape half = defs::Shape({half_dim, rows});
    const ir::TensorId g =
        b.Cont(b.View(pair, half, defs::ViewStrides(pd.nb[0], pd.nb[1], 0, half), 0));
    const ir::TensorId u = b.Cont(
        b.View(pair, half, defs::ViewStrides(pd.nb[0], pd.nb[1], 0, half), half_dim * pd.nb[0]));
    return defs::Linear(b, down, b.Glu(g, u, {.kind = kind, .limit = limit}), width);
  }
  const ir::TensorId gu_in = defs::PadTrellisInput(b, gate, h);
  const ir::TensorId up_in = defs::Desc(b, gu_in).ne(0) == defs::Desc(b, up).ne(0)
                                 ? gu_in
                                 : defs::PadTrellisInput(b, up, h);
  const ir::TensorId g = defs::SliceTrellisOutput(b, gate, b.MatMul(gate, gu_in), hidden);
  const ir::TensorId u = defs::SliceTrellisOutput(b, up, b.MatMul(up, up_in), hidden);
  return defs::Linear(b, down, b.Glu(g, u, {.kind = kind, .limit = limit}), width);
}

double GluOf(ir::GluKind kind, double gate, double up, float limit) {
  switch (kind) {
    case ir::GluKind::kSwiGlu:
      return defs::Silu(gate) * up;
    case ir::GluKind::kSwiGluClamp: {
      const auto l = static_cast<double>(limit);
      return defs::Silu(std::min(gate, l)) * std::clamp(up, -l, l);
    }
    case ir::GluKind::kSwiGluOai: {
      const auto l = static_cast<double>(limit);
      const double x = std::min(gate, l);
      return x / (1.0 + std::exp(-static_cast<double>(ir::kSwiGluOaiAlpha) * x)) *
             (std::clamp(up, -l, l) + 1.0);
    }
    default:
      return defs::GeluTanh(gate) * up;
  }
}

std::vector<double> GluReference(std::span<const double> h, std::span<const float> gate,
                                 std::span<const float> up, std::span<const float> down,
                                 std::uint64_t width, std::uint64_t hidden, ir::GluKind kind,
                                 float limit) {
  if (gate.empty()) {
    const std::vector<double> pair = defs::Product(up, width, 2 * hidden, h);
    const std::size_t rows = h.size() / width;
    std::vector<double> u(rows * hidden);
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < hidden; ++i) {
        const double g_val = pair[(r * 2 * hidden) + i];
        const double u_val = pair[(r * 2 * hidden) + hidden + i];
        u[(r * hidden) + i] = GluOf(kind, g_val, u_val, limit);
      }
    }
    return defs::Product(down, hidden, width, u);
  }
  const std::vector<double> g = defs::Product(gate, width, hidden, h);
  std::vector<double> u = defs::Product(up, width, hidden, h);
  for (std::size_t i = 0; i < u.size(); ++i) u[i] = GluOf(kind, g[i], u[i], limit);
  return defs::Product(down, hidden, width, u);
}

namespace {
// The router's input scale (Gemma 4's 1 / sqrt(width), formed in F32 as
// the builders form it).
float InputScale(std::uint64_t width) { return 1.0F / std::sqrt(static_cast<float>(width)); }
}  // namespace

Routed EmitRouter(ir::Builder& b, ir::TensorId x, ir::TensorId router, ir::TensorId scale,
                  const RouterParams& p, ir::TensorId bias, ir::TensorId ids) {
  const std::uint64_t width = b.tensor(x).ne(0);
  const ir::TensorId in =
      p.rms_input ? b.Mul(b.Scale(b.RmsNorm(x, p.eps), InputScale(width)), scale) : x;
  ir::TensorId logits =
      defs::Linear(b, router, in, p.experts,
                   {.accumulate = p.f32 ? ir::Accumulate::kF32 : ir::Accumulate::kDefault});
  ir::TensorId route_bias = bias;
  if (bias.valid() && p.kind == ir::RouteKind::kSoftmaxTopK) {
    logits = b.Add(logits, bias);
    route_bias = {};
  }
  const ir::Outputs out = b.Route(logits, route_bias, ids, {},
                                  {.kind = p.kind,
                                   .normalize = p.normalize,
                                   .n_group = p.n_group,
                                   .topk_group = p.topk_group,
                                   .experts = p.experts,
                                   .used = p.used,
                                   .scale = p.route_scale});
  return {.ids = out[0], .weights = out[1]};
}

RoutedRef RouterReference(std::span<const double> x, std::uint64_t width,
                          std::span<const float> router, std::span<const float> scale,
                          const RouterParams& p, std::span<const float> bias,
                          std::span<const std::int64_t> ids) {
  std::vector<double> in(x.begin(), x.end());
  if (p.rms_input) {
    defs::RmsRows(in, width, p.eps, {});
    const auto s = static_cast<double>(InputScale(width));
    for (std::size_t i = 0; i < in.size(); ++i) {
      in[i] *= s * static_cast<double>(scale[i % width]);
    }
  }
  const std::vector<double> logits = defs::Product(router, width, p.experts, in);
  RoutedRef out;
  const std::size_t rows = in.size() / width;
  std::vector<double> probs(p.experts);
  std::vector<std::uint32_t> order(p.experts);
  std::vector<double> selection(p.experts);
  for (std::size_t t = 0; t < rows; ++t) {
    const auto row = std::span(logits).subspan(t * p.experts, p.experts);
    if (p.kind == ir::RouteKind::kSoftmaxTopK) {
      double top = -std::numeric_limits<double>::infinity();
      for (std::uint32_t e = 0; e < p.experts; ++e) {
        const double val = row[e] + (bias.empty() ? 0.0 : static_cast<double>(bias[e]));
        top = std::max(val, top);
      }
      double sum = 0.0;
      for (std::uint32_t e = 0; e < p.experts; ++e) {
        const double val = row[e] + (bias.empty() ? 0.0 : static_cast<double>(bias[e]));
        probs[e] = std::exp(val - top);
        sum += probs[e];
      }
      for (double& v : probs) v /= sum;
    } else if (p.kind == ir::RouteKind::kSigmoidTopK) {
      for (std::uint32_t e = 0; e < p.experts; ++e) {
        probs[e] = 1.0 / (1.0 + std::exp(-row[e]));
      }
    } else {
      // sqrt(softplus(x)) (DeepSeek V4's).
      for (std::uint32_t e = 0; e < p.experts; ++e) {
        const double softplus = row[e] > 20.0 ? row[e] : std::log1p(std::exp(row[e]));
        probs[e] = std::sqrt(softplus);
      }
    }
    for (std::uint32_t e = 0; e < p.experts; ++e) {
      selection[e] = probs[e] + (bias.empty() || p.kind == ir::RouteKind::kSoftmaxTopK
                                     ? 0.0
                                     : static_cast<double>(bias[e]));
    }
    if (p.n_group > 1 && p.topk_group > 0 && p.topk_group < p.n_group &&
        p.kind == ir::RouteKind::kSigmoidTopK) {
      const std::uint32_t ng = p.n_group;
      const std::uint32_t gsz = p.experts / ng;
      std::vector<double> gscores(ng, -std::numeric_limits<double>::infinity());
      for (std::uint32_t g = 0; g < ng; ++g) {
        double m1 = -std::numeric_limits<double>::infinity();
        double m2 = -std::numeric_limits<double>::infinity();
        for (std::uint32_t j = 0; j < gsz; ++j) {
          const double s = selection[(g * gsz) + j];
          if (s > m1) {
            m2 = m1;
            m1 = s;
          } else if (s > m2) {
            m2 = s;
          }
        }
        gscores[g] = m1 + m2;
      }
      std::vector<std::uint32_t> gorder(ng);
      std::ranges::iota(gorder, 0U);
      std::ranges::stable_sort(
          gorder, [&](std::uint32_t a, std::uint32_t b) { return gscores[a] > gscores[b]; });
      std::vector<bool> keep(ng, false);
      for (std::uint32_t k = 0; k < p.topk_group; ++k) keep[gorder[k]] = true;
      for (std::uint32_t g = 0; g < ng; ++g) {
        if (!keep[g]) {
          for (std::uint32_t j = 0; j < gsz; ++j) {
            selection[(g * gsz) + j] = -std::numeric_limits<double>::infinity();
          }
        }
      }
    }
    std::ranges::iota(order, 0U);
    if (p.kind == ir::RouteKind::kHash) {
      for (std::uint32_t u = 0; u < p.used; ++u) {
        order[u] = static_cast<std::uint32_t>(ids[(t * p.used) + u]);
      }
    } else {
      // The highest first; equals in index order.
      std::ranges::stable_sort(
          order, [&](std::uint32_t a, std::uint32_t b) { return selection[a] > selection[b]; });
    }
    double chosen = 0.0;
    for (std::uint32_t u = 0; u < p.used; ++u) chosen += probs[order[u]];
    for (std::uint32_t u = 0; u < p.used; ++u) {
      out.ids.push_back(order[u]);
      double w = probs[order[u]];
      if (p.normalize) w /= std::max(chosen, 0x1p-14);
      out.weights.push_back(w * static_cast<double>(p.route_scale));
    }
  }
  return out;
}

ir::TensorId EmitExperts(ir::Builder& b, ir::TensorId h, const Routed& routed, ir::TensorId gate,
                         ir::TensorId up, ir::TensorId down, ir::TensorId scale,
                         const ExpertParams& p, ir::TensorId gate_scale, ir::TensorId up_scale,
                         ir::TensorId gate_bias, ir::TensorId up_bias, ir::TensorId down_bias) {
  const std::uint64_t rows = b.tensor(h).ne(1);
  const std::uint64_t used = b.tensor(routed.ids).ne(0);
  // Each slot's expert scale, gathered as the builders gather it (the
  // scales repeated a row each, then each row's selected ones): [1, used,
  // rows].
  const auto gathered = [&](ir::TensorId s) {
    const std::uint64_t experts = b.tensor(s).ne(0);
    const ir::TensorId table =
        b.Repeat(b.Reshape(s, defs::Shape({1, experts, 1})), defs::Shape({1, experts, rows}));
    return b.GetRows(table, routed.ids);
  };
  const auto scaled = [&](ir::TensorId t, ir::TensorId s) {
    return s.valid() ? b.Mul(t, gathered(s)) : t;
  };
  const auto add_bias = [&](ir::TensorId t, ir::TensorId bias_2d) {
    if (!bias_2d.valid()) return t;
    if (b.tensor(bias_2d).format.encoding != b.tensor(t).format.encoding) {
      bias_2d = b.Convert(bias_2d, b.tensor(t).format.encoding);
    }
    const std::uint64_t dim = b.tensor(bias_2d).ne(0);
    const std::uint64_t experts = b.tensor(bias_2d).ne(1);
    const ir::TensorId bias_flat = b.Reshape(bias_2d, defs::Shape({dim, experts}));
    // Each slot's row plus its expert's bias row (fused.add_id; its
    // decomposition gathers the rows and adds them).
    const std::array<ir::TensorId, 3> sources{t, bias_flat, routed.ids};
    return b.Fused(ir::FusedKind::kAddId, sources).ids[0];
  };
  ir::TensorId in = b.Reshape(h, defs::Shape({p.width, 1, rows}));
  if (p.scale_expert_input) {
    const ir::TensorId rep = b.Repeat(in, defs::Shape({p.width, used, rows}));
    in = b.Mul(rep, b.Reshape(routed.weights, defs::Shape({1, used, rows})));
  }
  ir::TensorId act{};
  if (p.relu2) {
    if (p.ungated) {
      const ir::TensorId u = scaled(defs::LinearId(b, up, in, routed.ids, p.hidden), up_scale);
      act = EmitClampedRelu2(b, u, p.clamp_scale);
    } else {
      ir::TensorId g{};
      ir::TensorId u{};
      if (p.stacked) {
        const ir::TensorId pair = defs::LinearId(b, gate, in, routed.ids, 2 * p.hidden);
        const auto nb = b.tensor(pair).nb;
        const format::Shape half = defs::Shape({p.hidden, used, rows});
        const auto strides = defs::ViewStrides(nb[0], nb[1], nb[2], half);
        g = scaled(b.View(pair, half, strides, 0), gate_scale);
        u = scaled(b.View(pair, half, strides, p.hidden * nb[0]), up_scale);
      } else {
        const ir::TensorId gu_in = defs::PadTrellisInput(b, gate, in);
        const ir::TensorId up_in = defs::Desc(b, gu_in).ne(0) == defs::Desc(b, up).ne(0)
                                       ? gu_in
                                       : defs::PadTrellisInput(b, up, in);
        g = scaled(defs::SliceTrellisOutput(b, gate, b.MatMulId(gate, gu_in, routed.ids), p.hidden),
                   gate_scale);
        u = scaled(defs::SliceTrellisOutput(b, up, b.MatMulId(up, up_in, routed.ids), p.hidden),
                   up_scale);
      }
      const ir::TensorId r = b.Unary(g, ir::UnaryFn::kRelu);
      act = b.Mul(b.Mul(r, r), u);
    }
  } else {
    ir::TensorId g{};
    ir::TensorId u{};
    if (p.stacked) {
      const ir::TensorId pair = defs::LinearId(b, gate, in, routed.ids, 2 * p.hidden);
      const auto nb = b.tensor(pair).nb;
      const format::Shape half = defs::Shape({p.hidden, used, rows});
      const auto strides = defs::ViewStrides(nb[0], nb[1], nb[2], half);
      g = scaled(b.View(pair, half, strides, 0), gate_scale);
      u = scaled(b.View(pair, half, strides, p.hidden * nb[0]), up_scale);
    } else {
      const ir::TensorId gu_in = defs::PadTrellisInput(b, gate, in);
      const ir::TensorId up_in = defs::Desc(b, gu_in).ne(0) == defs::Desc(b, up).ne(0)
                                     ? gu_in
                                     : defs::PadTrellisInput(b, up, in);
      g = scaled(defs::SliceTrellisOutput(b, gate, b.MatMulId(gate, gu_in, routed.ids), p.hidden),
                 gate_scale);
      u = scaled(defs::SliceTrellisOutput(b, up, b.MatMulId(up, up_in, routed.ids), p.hidden),
                 up_scale);
    }
    g = add_bias(g, gate_bias);
    u = add_bias(u, up_bias);
    if (p.gate_softcap > 0.0F) {
      act = b.Glu(
          g, u,
          {.kind = ir::GluKind::kSwiGluSoftcap, .limit = p.gate_softcap, .up_limit = p.up_softcap});
    } else {
      // swiglu_oai is the IR's own GLU kind (ir::GluKind::kSwiGluOai): one
      // fused node, as every GLU here.
      act = b.Glu(g, u, {.kind = p.kind, .limit = p.limit});
    }
  }
  const ir::TensorId out = add_bias(defs::LinearId(b, down, act, routed.ids, p.width), down_bias);
  const ir::TensorId reduce_weights =
      p.scale_expert_input ? b.Fill(defs::Shape({used, rows}), 1.0F) : routed.weights;
  if (!scale.valid()) return b.ExpertReduce(out, reduce_weights, routed.ids, {});
  return b.ExpertReduce(out, reduce_weights, routed.ids, gathered(scale));
}

std::vector<double> ExpertsReference(std::span<const double> h, const RoutedRef& routed,
                                     std::span<const float> gate, std::span<const float> up,
                                     std::span<const float> down, std::span<const float> scale,
                                     const ExpertParams& p, std::span<const float> gate_scale,
                                     std::span<const float> up_scale,
                                     std::span<const float> gate_bias,
                                     std::span<const float> up_bias,
                                     std::span<const float> down_bias) {
  const std::uint64_t w = p.width;
  const std::uint64_t f = p.hidden;
  const std::size_t rows = h.size() / w;
  const std::size_t used = rows == 0 ? 0 : routed.ids.size() / rows;
  std::vector<double> out(w * rows, 0.0);
  for (std::size_t t = 0; t < rows; ++t) {
    const auto x = h.subspan(t * w, w);
    for (std::size_t s = 0; s < used; ++s) {
      const std::uint32_t e = routed.ids[(t * used) + s];
      const double weight = p.scale_expert_input ? 1.0 : routed.weights[(t * used) + s];
      const double in_weight = p.scale_expert_input ? routed.weights[(t * used) + s] : 1.0;
      std::vector<double> uv(f);
      if (p.relu2 && p.ungated) {
        for (std::uint64_t j = 0; j < f; ++j) {
          const std::size_t urow = (e * f) + j;
          double su = 0.0;
          for (std::uint64_t k = 0; k < w; ++k) {
            su += static_cast<double>(up[(urow * w) + k]) * (x[k] * in_weight);
          }
          if (!up_scale.empty()) su *= static_cast<double>(up_scale[e]);
          uv[j] = ClampedRelu2Of(su, p.clamp_scale);
        }
      } else {
        for (std::uint64_t j = 0; j < f; ++j) {
          const auto es = static_cast<std::size_t>(e);
          const std::size_t grow = p.stacked ? (es * 2 * f) + j : (es * f) + j;
          const std::size_t urow = p.stacked ? (es * 2 * f) + f + j : (es * f) + j;
          const std::span<const float> ug = p.stacked ? gate : up;
          double sg = 0.0;
          double su = 0.0;
          for (std::uint64_t k = 0; k < w; ++k) {
            const double val = x[k] * in_weight;
            sg += static_cast<double>(gate[(grow * w) + k]) * val;
            su += static_cast<double>(ug[(urow * w) + k]) * val;
          }
          if (!gate_scale.empty()) sg *= static_cast<double>(gate_scale[e]);
          if (!up_scale.empty()) su *= static_cast<double>(up_scale[e]);
          if (!gate_bias.empty()) sg += static_cast<double>(gate_bias[(e * f) + j]);
          if (!up_bias.empty()) su += static_cast<double>(up_bias[(e * f) + j]);
          if (p.gate_softcap > 0.0F) {
            const auto cg = static_cast<double>(p.gate_softcap);
            const auto cu = static_cast<double>(p.up_softcap);
            uv[j] =
                cg * std::tanh(sg / cg) * (1.0 / (1.0 + std::exp(-sg))) * cu * std::tanh(su / cu);
          } else if (p.swiglu_oai) {
            const double gc = std::min(sg, static_cast<double>(p.limit));
            const double uc =
                std::clamp(su, -static_cast<double>(p.limit), static_cast<double>(p.limit));
            uv[j] = gc * (1.0 / (1.0 + std::exp(-1.702 * gc))) * (uc + 1.0);
          } else if (p.relu2) {
            const double r = std::max(0.0, sg);
            uv[j] = (r * r) * su;
          } else {
            uv[j] = GluOf(p.kind, sg, su, p.limit);
          }
        }
      }
      const double factor = scale.empty() ? 1.0 : static_cast<double>(scale[e]);
      for (std::uint64_t i = 0; i < w; ++i) {
        double d = 0.0;
        for (std::uint64_t j = 0; j < f; ++j) {
          d += static_cast<double>(down[(((e * w) + i) * f) + j]) * uv[j];
        }
        if (!down_bias.empty()) d += static_cast<double>(down_bias[(e * w) + i]);
        out[(t * w) + i] += (d * factor) * weight;
      }
    }
  }
  return out;
}

}  // namespace moe

namespace defs {
namespace {

// "normed": the routed experts of the RMS-normed stream, routed from it,
// without the residual add (Inkling 2's, whose residual is block attention
// residuals', its own components).
constexpr std::array<std::string_view, 4> kPlacements{"parallel", "none", "pre", "normed"};
// "silu_clamp": SwiGLU with the gate clamped above and up both ways
// (DeepSeek V4's, at `limit` for the routed experts and `shared_limit` for
// the dense GLU). "swiglu_oai": OpenAI SwiGLU with gate clamped above at limit,
// up clamped both ways at limit, plus one on up, and gate activation
// min(gate, limit) * sigmoid(1.702 * min(gate, limit)) (gpt-oss).
// "silu_softcap": c_g tanh(g / c_g) · sigmoid(g) · c_u tanh(u / c_u), the
// sigmoid of the raw gate and softcaps `gate_softcap` and `up_softcap`
// (Inkling 2's Inkling2LoopSoftcappedSwiGLU, routed experts only).
constexpr std::array<std::string_view, 6> kActivations{"gelu_tanh", "silu",       "silu_clamp",
                                                       "relu2",     "swiglu_oai", "silu_softcap"};
// "sqrt_softplus": sqrt(softplus) probabilities, the highest plus a bias
// per expert chosen (role router_bias); "hash": each row's experts a
// token-hash side input names (`hash`); both DeepSeek V4's.
constexpr std::array<std::string_view, 4> kRouters{"softmax_topk", "sigmoid_topk", "sqrt_softplus",
                                                   "hash"};
constexpr std::array<std::string_view, 2> kRouterInputs{"rms_scaled", "stream"};

constexpr ParamSpec Real(std::string_view name, double fallback) {
  return {.name = name,
          .type = ParamType::kReal,
          .required = false,
          .least = 0.0,
          .most = 1e6,
          .fallback = fallback};
}

constexpr ParamSpec Flag(std::string_view name) {
  return {.name = name,
          .type = ParamType::kBool,
          .required = false,
          .least = 0,
          .most = 1,
          .fallback = 0.0};
}

constexpr std::array kParams{
    defs::kNormZeroCentered,
    ParamSpec{.name = "placement", .type = ParamType::kName, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "activation", .type = ParamType::kName, .choices = kActivations},
    // The dense GLU's width (the shared expert's, placement "none").
    ParamSpec{.name = "hidden",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 20,
              .fallback = 0},
    ParamSpec{.name = "experts", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "used", .type = ParamType::kInt, .least = 1, .most = 64},
    // An expert's GLU width.
    ParamSpec{.name = "expert_hidden", .type = ParamType::kInt, .least = 1, .most = 1 << 20},
    ParamSpec{.name = "router", .type = ParamType::kName, .choices = kRouters},
    ParamSpec{.name = "router_input", .type = ParamType::kName, .choices = kRouterInputs},
    // The selected weights renormalized to sum to 1.
    Flag("normalize"),
    // A learned scale per expert on its down product.
    Flag("expert_scales"),
    // One gate-up array (the gate's rows, then the up's) for the experts.
    Flag("stacked"),
    // A scale per expert on each of its products (NVFP4's tensor scales
    // kept beside the experts): roles gate_scale, up_scale, down_scale.
    Flag("projection_scales"),
    // Individual projections may have different source encodings and scales.
    Flag("gate_scale"),
    Flag("up_scale"),
    Flag("down_scale"),
    // The dense GLU (the shared expert) times sigmoid(x · shared_gate).
    Flag("shared_gate"),
    // The selected weights' scale (DeepSeek V4's expert_weights_scale).
    Real("route_scale", 1.0),
    // The router's product summed in F32.
    Flag("router_f32"),
    // The clamped SwiGLU's limits: the routed experts', the dense GLU's.
    Real("limit", 0.0),
    Real("shared_limit", 0.0),
    // The softcapped SwiGLU's softcaps (activation silu_softcap).
    Real("gate_softcap", 0.0),
    Real("up_softcap", 0.0),
    // A hash router's side input (spec.h SideInput: its ids).
    ParamSpec{.name = "hash", .type = ParamType::kName, .required = false},
    Flag("ungated"),
    ParamSpec{.name = "latent_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 20,
              .fallback = 0},
    Flag("router_bias"),
    Flag("scale_expert_input"),
    Flag("expert_bias"),
    ParamSpec{.name = "n_group",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 32,
              .fallback = 0},
    ParamSpec{.name = "topk_group",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 32,
              .fallback = 0},
    Flag("dual_router"),
    // Per-modality routing bias (DeepSeek-V4.1 `gate.bias_vl`): image-span
    // tokens select experts with `router_bias_vl` instead of `router_bias`
    // (bias affects top-k selection only, never the routing weights).
    Flag("router_bias_vl"),
    // Scales the MoE output before the residual add (uP / Granite
    // residual_scale); 1.0 is a no-op (no node emitted).
    Real("residual_scale", 1.0),
    // Tanh-clamped squared ReLU scale (e.g. 16.0 for NemoChonk); 0.0 = unclamped.
    Real("clamp_scale", 0.0),
    // Post-reduction RMSNorm on the latent vector before latent_out (NemoChonk).
    Flag("latent_rms_norm"),
    // Route and feed latent_in/routed experts from Fragment::carry (pre-mixer
    // shortcut) while the shared expert reads the post-mixer stream.
    Flag("shortcut_routed"),
};

enum : std::uint16_t {
  kNorm,
  kGate,
  kUp,
  kDown,
  kDensePostNorm,
  kRouter,
  kRouterScale,
  kRoutedNorm,
  kGateUpExperts,
  kGateExperts,
  kUpExperts,
  kDownExperts,
  kExpertScale,
  kRoutedPostNorm,
  kPostNorm,
  kGateScale,
  kUpScale,
  kDownScale,
  kSharedGate,
  kRouterBias,
  kLatentIn,
  kLatentOut,
  kGateExpertsBias,
  kUpExpertsBias,
  kDownExpertsBias,
  kImageRouter,
  kImageRouterBias,
  kLatentNorm,
  kRouterBiasVl,
};
constexpr std::array kRoles{
    WeightRole{.name = "norm",
               .encodings = defs::kNormEncodings,
               .f32_read = true,
               .derived = defs::kZeroCenteredNorm},
    WeightRole{.name = "gate"},
    WeightRole{.name = "up"},
    WeightRole{.name = "down"},
    WeightRole{.name = "dense_post_norm",
               .encodings = defs::kNormEncodings,
               .f32_read = true,
               .derived = defs::kZeroCenteredNorm},
    WeightRole{.name = "router"},
    WeightRole{.name = "router_scale", .encodings = defs::kNormEncodings, .f32_read = true},
    WeightRole{.name = "routed_norm",
               .encodings = defs::kNormEncodings,
               .f32_read = true,
               .derived = defs::kZeroCenteredNorm},
    // Each expert's gate rows, then its up rows (EmitExperts' views).
    WeightRole{.name = "gate_up_experts",
               .import_transform = {.expert = ExpertProjection::kGateUp}},
    WeightRole{
        .name = "gate_experts",
        .import_transform = {.expert = ExpertProjection::kGate, .stacked = "gate_up_experts"}},
    WeightRole{.name = "up_experts", .import_transform = {.expert = ExpertProjection::kUp}},
    WeightRole{.name = "down_experts", .import_transform = {.expert = ExpertProjection::kDown}},
    WeightRole{.name = "expert_scale", .encodings = defs::kNormEncodings, .f32_read = true},
    WeightRole{.name = "routed_post_norm",
               .encodings = defs::kNormEncodings,
               .f32_read = true,
               .derived = defs::kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = defs::kNormEncodings,
               .f32_read = true,
               .derived = defs::kZeroCenteredNorm},
    WeightRole{.name = "gate_scale", .encodings = kF32Only},
    WeightRole{.name = "up_scale", .encodings = kF32Only},
    WeightRole{.name = "down_scale", .encodings = kF32Only},
    // A converter's [1, width] gate matrix: the unit axis dropped.
    WeightRole{.name = "shared_gate",
               .import_transform = {.squeeze_rank = 2, .squeeze_axes = 0b010}},
    WeightRole{.name = "router_bias", .encodings = defs::kNormEncodings, .f32_read = true},
    WeightRole{.name = "latent_in"},
    WeightRole{.name = "latent_out"},
    WeightRole{
        .name = "gate_experts_bias", .encodings = defs::kBiasEncodings, .small_parameter = true},
    WeightRole{
        .name = "up_experts_bias", .encodings = defs::kBiasEncodings, .small_parameter = true},
    WeightRole{
        .name = "down_experts_bias", .encodings = defs::kBiasEncodings, .small_parameter = true},
    WeightRole{.name = "image_router"},
    WeightRole{.name = "image_router_bias", .encodings = defs::kNormEncodings, .f32_read = true},
    WeightRole{.name = "latent_norm", .encodings = defs::kNormEncodings, .f32_read = true},
    WeightRole{.name = "router_bias_vl", .encodings = defs::kNormEncodings, .f32_read = true},
};

struct Dims {
  std::uint64_t width, hidden, experts, used, expert_hidden, latent_dim;
  bool parallel, pre, normed, rms_router, normalize, expert_scales, stacked, gate_scale, up_scale,
      down_scale, shared_gate, ungated, relu2, router_bias, scale_expert_input, expert_bias,
      swiglu_oai, dual_router, latent_rms_norm, shortcut_routed, router_bias_vl;
  ir::GluKind kind;
  float eps;
  ir::RouteKind route;
  float route_scale, limit, shared_limit, clamp_scale;
  bool router_f32;
  float gate_softcap, up_softcap;
  std::uint8_t n_group, topk_group;
  float residual_scale;
};
ir::GluKind GluKindOf(std::string_view name) {
  if (name == "swiglu_oai") return ir::GluKind::kSwiGluOai;
  if (name == "silu") return ir::GluKind::kSwiGlu;
  if (name == "silu_clamp") return ir::GluKind::kSwiGluClamp;
  return ir::GluKind::kGeGluTanh;
}
ir::RouteKind RouteKindOf(std::string_view name) {
  if (name == "sigmoid_topk") return ir::RouteKind::kSigmoidTopK;
  if (name == "sqrt_softplus") return ir::RouteKind::kSqrtSoftplusBias;
  if (name == "hash") return ir::RouteKind::kHash;
  return ir::RouteKind::kSoftmaxTopK;
}
Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::string_view placement = p.Name("placement");
  const std::string_view act = p.Name("activation");
  return {.width = in.stage.width,
          .hidden = static_cast<std::uint64_t>(p.Int("hidden")),
          .experts = static_cast<std::uint64_t>(p.Int("experts")),
          .used = static_cast<std::uint64_t>(p.Int("used")),
          .expert_hidden = static_cast<std::uint64_t>(p.Int("expert_hidden")),
          .latent_dim = static_cast<std::uint64_t>(p.Int("latent_dim")),
          .parallel = placement == "parallel",
          .pre = placement == "pre" || placement == "normed",
          .normed = placement == "normed",
          .rms_router = p.Name("router_input") == "rms_scaled",
          .normalize = p.Flag("normalize"),
          .expert_scales = p.Flag("expert_scales"),
          .stacked = p.Flag("stacked"),
          .gate_scale = p.Flag("projection_scales") || p.Flag("gate_scale"),
          .up_scale = p.Flag("projection_scales") || p.Flag("up_scale"),
          .down_scale = p.Flag("projection_scales") || p.Flag("down_scale"),
          .shared_gate = p.Flag("shared_gate"),
          .ungated = p.Flag("ungated"),
          .relu2 = act == "relu2",
          .router_bias = p.Flag("router_bias"),
          .scale_expert_input = p.Flag("scale_expert_input"),
          .expert_bias = p.Flag("expert_bias"),
          .swiglu_oai = act == "swiglu_oai",
          .dual_router = p.Flag("dual_router"),
          .latent_rms_norm = p.Flag("latent_rms_norm"),
          .shortcut_routed = p.Flag("shortcut_routed"),
          .router_bias_vl = p.Flag("router_bias_vl"),
          .kind = GluKindOf(act),
          .eps = F32(p.Real("eps")),
          .route = RouteKindOf(p.Name("router")),
          .route_scale = F32(p.Real("route_scale")),
          .limit = F32(p.Real("limit")),
          .shared_limit = F32(p.Real("shared_limit")),
          .clamp_scale = F32(p.Real("clamp_scale")),
          .router_f32 = p.Flag("router_f32"),
          .gate_softcap = F32(p.Real("gate_softcap")),
          .up_softcap = F32(p.Real("up_softcap")),
          .n_group = static_cast<std::uint8_t>(p.Int("n_group")),
          .topk_group = static_cast<std::uint8_t>(p.Int("topk_group")),
          .residual_scale = F32(p.Real("residual_scale"))};
}

std::string_view HashInput(const Instance& in) {
  return in.params.Name("router") == "hash" ? in.params.Name("hash") : std::string_view{};
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  if (defs::NormOffsetContradictsFold(in)) {
    return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
  }
  const Dims d = DimsOf(in);
  if (d.parallel && d.hidden == 0) {
    return std::unexpected("parallel MoE requires a dense GLU (hidden > 0)");
  }
  if (d.hidden == 0 && (d.shared_gate || in.params.Given("shared_limit"))) {
    return std::unexpected("shared_gate and shared_limit require a shared expert (hidden > 0)");
  }
  if (d.used > d.experts) return std::unexpected("more experts used than there are");
  const bool has_clamp = d.kind == ir::GluKind::kSwiGluClamp || d.swiglu_oai;
  bool valid_limits = false;
  if (d.kind == ir::GluKind::kSwiGluClamp) {
    valid_limits = d.hidden > 0 ? (d.limit > 0.0F && d.shared_limit > 0.0F) : (d.limit > 0.0F);
  } else if (d.swiglu_oai) {
    valid_limits = d.limit > 0.0F && !in.params.Given("shared_limit");
  }
  if (has_clamp != valid_limits ||
      (!has_clamp && (in.params.Given("limit") || in.params.Given("shared_limit")))) {
    return std::unexpected("a clamped SwiGLU's limits, both above zero, and only its");
  }
  if (d.expert_bias && (d.stacked || d.ungated)) {
    return std::unexpected("expert_bias does not support stacked or ungated experts");
  }
  if ((d.route == ir::RouteKind::kHash) != in.params.Given("hash")) {
    return std::unexpected("a hash router's side input, and only its");
  }
  if ((d.route == ir::RouteKind::kSqrtSoftplusBias || d.route == ir::RouteKind::kHash) &&
      d.rms_router) {
    return std::unexpected("a DeepSeek router reads the stream itself");
  }
  if (d.ungated && (!d.relu2 || d.stacked || d.gate_scale)) {
    return std::unexpected("ungated MoE requires relu2 without stacked or gate_scale");
  }
  if (d.router_bias && d.route == ir::RouteKind::kHash) {
    return std::unexpected("a hash router does not admit router_bias");
  }
  if (d.router_bias_vl && d.route != ir::RouteKind::kSqrtSoftplusBias && !d.router_bias) {
    return std::unexpected("router_bias_vl requires router_bias or sqrt_softplus routing");
  }
  if (d.relu2 && (in.params.Given("limit") || in.params.Given("shared_limit"))) {
    return std::unexpected("relu2 activation does not admit clamp limits");
  }
  if (d.clamp_scale < 0.0F || (d.clamp_scale > 0.0F && (!d.relu2 || !d.ungated))) {
    return std::unexpected("clamp_scale applies to ungated relu2 activation only and must be >= 0");
  }
  if (d.latent_rms_norm && d.latent_dim == 0) {
    return std::unexpected("latent_rms_norm requires latent_dim > 0");
  }
  if (d.shortcut_routed && (d.parallel || d.dual_router)) {
    return std::unexpected(
        "shortcut_routed is incompatible with parallel placement or dual_router");
  }
  if (!(d.route_scale > 0.0F)) return std::unexpected("a route scale above zero");
  const bool softcapped = in.params.Name("activation") == "silu_softcap";
  if (softcapped != (d.gate_softcap > 0.0F && d.up_softcap > 0.0F) ||
      (!softcapped && (in.params.Given("gate_softcap") || in.params.Given("up_softcap")))) {
    return std::unexpected("a softcapped SwiGLU's softcaps, both above zero, and only its");
  }
  if (softcapped && (d.hidden > 0 || d.expert_bias || d.scale_expert_input)) {
    return std::unexpected(
        "a softcapped SwiGLU's routed experts alone, without expert biases or input scaling");
  }
  const std::uint64_t w = d.width;
  const std::uint64_t ew = d.latent_dim > 0 ? d.latent_dim : w;
  const std::uint64_t e = d.experts;
  const std::uint64_t f = d.expert_hidden;
  std::vector<RoleShape> out{Role(kRouter, {w, e}), Role(kDownExperts, {f, ew, e})};
  if (d.latent_dim > 0) {
    out.push_back(Role(kLatentIn, {w, d.latent_dim}));
    out.push_back(Role(kLatentOut, {d.latent_dim, w}));
    if (d.latent_rms_norm) out.push_back(Role(kLatentNorm, {d.latent_dim}));
  }
  if (d.hidden > 0) {
    if (!d.ungated) out.push_back(Role(kGate, {w, d.hidden}));
    out.push_back(Role(kUp, {w, d.hidden}));
    out.push_back(Role(kDown, {d.hidden, w}));
  }
  if (d.parallel) {
    // Gemma 4's norms around both branches and their sum.
    for (const std::uint16_t r : {kNorm, kDensePostNorm, kRoutedNorm, kRoutedPostNorm, kPostNorm}) {
      out.push_back(Role(r, {w}));
    }
  } else if (d.pre) {
    out.push_back(Role(kNorm, {w}));
  }
  if (d.rms_router) out.push_back(Role(kRouterScale, {w}));
  if (d.stacked) {
    out.push_back(Role(kGateUpExperts, {ew, 2 * f, e}));
  } else {
    if (!d.ungated) out.push_back(Role(kGateExperts, {ew, f, e}));
    out.push_back(Role(kUpExperts, {ew, f, e}));
  }
  if (d.expert_scales) out.push_back(Role(kExpertScale, {e}));
  if (d.gate_scale) out.push_back(Role(kGateScale, {e}));
  if (d.up_scale) out.push_back(Role(kUpScale, {e}));
  if (d.down_scale) out.push_back(Role(kDownScale, {e}));
  if (d.expert_bias) {
    out.push_back(Role(kGateExpertsBias, {f, e}));
    out.push_back(Role(kUpExpertsBias, {f, e}));
    out.push_back(Role(kDownExpertsBias, {ew, e}));
  }
  if (d.shared_gate) out.push_back(Role(kSharedGate, {w}));
  if (d.route == ir::RouteKind::kSqrtSoftplusBias || d.router_bias) {
    out.push_back(Role(kRouterBias, {e}));
  }
  if (d.router_bias_vl) {
    out.push_back(Role(kRouterBiasVl, {e}));
  }
  if (d.dual_router) {
    if (d.route != ir::RouteKind::kSigmoidTopK || d.rms_router)
      return std::unexpected("dual_router requires sigmoid_topk without rms_router");
    out.push_back(Role(kImageRouter, {w, e}));
    if (d.router_bias) out.push_back(Role(kImageRouterBias, {e}));
  }
  if (d.n_group > 1 && (d.route != ir::RouteKind::kSigmoidTopK || e % d.n_group != 0 ||
                        e / d.n_group < 2 || d.topk_group == 0 || d.topk_group > d.n_group)) {
    return std::unexpected("group-limited top-k routing parameters out of range");
  }
  if (d.n_group <= 1 && d.topk_group != 0) {
    return std::unexpected("topk_group requires n_group > 1");
  }
  return out;
}

// Expert parallelism: the expert arrays by their experts (each device its
// experts whole, with their products' scales); the routing and the dense
// GLU whole on every device.
constexpr std::array kExpertRoles{
    RoleSplit{.role = kGateUpExperts, .dim = 2},   RoleSplit{.role = kGateExperts, .dim = 2},
    RoleSplit{.role = kUpExperts, .dim = 2},       RoleSplit{.role = kDownExperts, .dim = 2},
    RoleSplit{.role = kExpertScale, .dim = 0},     RoleSplit{.role = kGateScale, .dim = 0},
    RoleSplit{.role = kUpScale, .dim = 0},         RoleSplit{.role = kDownScale, .dim = 0},
    RoleSplit{.role = kGateExpertsBias, .dim = 1}, RoleSplit{.role = kUpExpertsBias, .dim = 1},
    RoleSplit{.role = kDownExpertsBias, .dim = 1}, RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kGate, .dim = 0xFF},         RoleSplit{.role = kUp, .dim = 0xFF},
    RoleSplit{.role = kDown, .dim = 0xFF},         RoleSplit{.role = kDensePostNorm, .dim = 0xFF},
    RoleSplit{.role = kRouter, .dim = 0xFF},       RoleSplit{.role = kRouterScale, .dim = 0xFF},
    RoleSplit{.role = kRoutedNorm, .dim = 0xFF},   RoleSplit{.role = kRoutedPostNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF},     RoleSplit{.role = kSharedGate, .dim = 0xFF},
    RoleSplit{.role = kRouterBias, .dim = 0xFF},   RoleSplit{.role = kLatentIn, .dim = 0xFF},
    RoleSplit{.role = kLatentOut, .dim = 0xFF},    RoleSplit{.role = kLatentNorm, .dim = 0xFF},
    RoleSplit{.role = kImageRouter, .dim = 0xFF},  RoleSplit{.role = kImageRouterBias, .dim = 0xFF},
    RoleSplit{.role = kRouterBiasVl, .dim = 0xFF}};
constexpr auto kColumnRoles = [] {
  auto roles = kExpertRoles;
  for (auto& r : roles) {
    switch (r.role) {
      case kGate:
      case kUp:
      case kGateExperts:
      case kUpExperts:
      case kGateUpExperts:
        r.dim = 1;
        break;
      case kDown:
      case kDownExperts:
      case kGateExpertsBias:
      case kUpExpertsBias:
        r.dim = 0;
        break;
      default:
        r.dim = 0xFF;
        break;
    }
    if (r.role == kGateUpExperts) r.stacked = 2;
  }
  return roles;
}();
constexpr std::array kSplits{
    SplitOption{
        .kind = SplitKind::kExperts,
        .collective = ir::Op::kAllReduce,
        // Whole experts per device.
        .units =
            [](const Instance& in) { return static_cast<std::uint32_t>(in.params.Int("experts")); },
        .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
          return s.instance->stage.width * s.rows * 4;
        },
        .weights = kExpertRoles,
        .state = {}},
    SplitOption{.kind = SplitKind::kColumns,
                .collective = ir::Op::kAllReduce,
                .bytes_per_step = [](const SplitStep& s) -> std::uint64_t {
                  return 4ULL * s.instance->stage.width * s.rows;
                },
                .weights = kColumnRoles,
                .state = {}}};

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const Dims d = DimsOf(f.instance);
  defs::F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kNorm || role == kDensePostNorm || role == kRoutedNorm || role == kRoutedPostNorm ||
        role == kPostNorm) {
      return parameters.Norm(role);
    }
    if (role == kRouterScale || role == kExpertScale || role == kRouterBias ||
        role == kSharedGate || role == kImageRouterBias || role == kLatentNorm ||
        role == kRouterBiasVl) {
      return parameters.Get(role);
    }
    return f.Weight(role);
  };
  const ir::TensorId x = f.stream;
  const auto norm = [&](ir::TensorId t, std::uint16_t role) {
    return b.Mul(b.RmsNorm(t, d.eps), w(role));
  };
  // The builders' order: the routing, the routed experts and their reduce,
  // then the dense GLU, then the sums.
  ir::TensorId hashed{};
  if (d.route == ir::RouteKind::kHash) {
    hashed = f.Side(HashInput(f.instance));
    if (!hashed.valid()) return std::unexpected("a hash router without its side input");
  }
  const ir::TensorId in = d.pre ? norm(x, kNorm) : x;
  if (d.shortcut_routed && !f.carry.valid()) {
    return std::unexpected("shortcut_routed MoE requires valid pre-mixer carry");
  }
  const ir::TensorId route_src = d.shortcut_routed ? f.carry : in;
  // In parallel placement, emit the dense branch's pre-norm right beside the
  // router's norm on the same stream x so lowering can fuse both norms with
  // the preceding post-attention residual add in one pass.
  const ir::TensorId dense_in =
      (d.parallel && d.hidden > 0 && !d.relu2) ? norm(x, kNorm) : ir::TensorId{};
  // The router fusion is anchored before the shared expert. Materialize its
  // immutable gate parameter here so that the replacement never reads a
  // later Convert, including for source-native F16/BF16 gate rows.
  const ir::TensorId shared_gate = d.shared_gate ? w(kSharedGate) : ir::TensorId{};
  // Tag independent routed (branch 1 -> lane 0) and shared (branch 2 -> lane 1)
  // paths when a shared expert is present so decode/draft/verify waves can
  // overlap them in a CUDA-graph-native lane region. Pre-norm (`in`, `dense_in`)
  // stays before the region and the branch sum stays after it.
  const std::uint8_t prev_branch = b.branch();
  const bool tag_branches = d.hidden > 0;
  if (tag_branches) b.SetBranch(1);
  // When `!d.parallel && d.latent_dim > 0 && !d.rms_router`, emit `latent_in`
  // right before the router projection so both MatMuls on `route_src` sit
  // adjacent (with no intervening `Route` consumer) and fuse as BF16 siblings.
  const bool early_latent_in = !d.parallel && d.latent_dim > 0 && !d.rms_router;
  ir::TensorId early_expert_in =
      early_latent_in ? b.MatMul(w(kLatentIn), route_src) : ir::TensorId{};
  moe::Routed routed{};
  if (d.dual_router && f.carry.valid()) {
    const std::uint64_t rows = b.tensor(in).ne(1);
    const ir::Accumulate acc = d.router_f32 ? ir::Accumulate::kF32 : ir::Accumulate::kDefault;
    const ir::TensorId logits_t = defs::Linear(b, w(kRouter), in, d.experts, {.accumulate = acc});
    const ir::TensorId logits_i =
        defs::Linear(b, w(kImageRouter), in, d.experts, {.accumulate = acc});
    const ir::TensorId mask = b.Reshape(f.carry, defs::Shape({1, rows}));
    const ir::TensorId logits = b.Add(logits_t, b.Mul(b.Sub(logits_i, logits_t), mask));
    ir::TensorId bias_2d{};
    if (d.router_bias) {
      const ir::TensorId bt = w(kRouterBias);
      const ir::TensorId bi = w(kImageRouterBias);
      const ir::TensorId zeros = b.Scale(logits_t, 0.0F);
      const ir::TensorId bt_2d = b.Add(zeros, bt);
      const ir::TensorId diff_2d = b.Add(zeros, b.Sub(bi, bt));
      bias_2d = b.Add(bt_2d, b.Mul(diff_2d, mask));
    }
    const ir::Outputs out = b.Route(logits, bias_2d, {}, {},
                                    {.kind = d.route,
                                     .normalize = d.normalize,
                                     .n_group = d.n_group,
                                     .topk_group = d.topk_group,
                                     .experts = static_cast<std::uint32_t>(d.experts),
                                     .used = static_cast<std::uint32_t>(d.used),
                                     .scale = d.route_scale});
    routed = {.ids = out[0], .weights = out[1]};
  } else {
    ir::TensorId bias_t = (d.route == ir::RouteKind::kSqrtSoftplusBias || d.router_bias)
                              ? w(kRouterBias)
                              : ir::TensorId{};
    if (d.router_bias_vl && bias_t.valid() && f.image_mask.valid()) {
      const std::uint64_t rows = b.tensor(route_src).ne(1);
      const ir::TensorId mask = b.Reshape(f.image_mask, defs::Shape({1, rows}));
      const ir::TensorId b_text = bias_t;
      const ir::TensorId b_vl = w(kRouterBiasVl);
      const ir::TensorId zeros =
          b.Fill(defs::Shape({d.experts, rows}), 0.0F, format::Encoding::kF32);
      bias_t = b.Add(b.Add(zeros, b_text), b.Mul(b.Add(zeros, b.Sub(b_vl, b_text)), mask));
    }
    routed =
        moe::EmitRouter(b, route_src, w(kRouter), d.rms_router ? w(kRouterScale) : ir::TensorId{},
                        {.experts = static_cast<std::uint32_t>(d.experts),
                         .used = static_cast<std::uint32_t>(d.used),
                         .normalize = d.normalize,
                         .eps = d.eps,
                         .rms_input = d.rms_router,
                         .kind = d.route,
                         .route_scale = d.route_scale,
                         .f32 = d.router_f32,
                         .n_group = d.n_group,
                         .topk_group = d.topk_group},
                        bias_t, hashed);
  }
  ir::TensorId expert_gate;
  if (d.stacked) {
    expert_gate = w(kGateUpExperts);
  } else if (!d.ungated) {
    expert_gate = w(kGateExperts);
  }
  const ir::TensorId expert_up = d.stacked ? ir::TensorId{} : w(kUpExperts);
  ir::TensorId expert_scale;
  if (d.expert_scales && d.down_scale) {
    expert_scale = b.Mul(w(kExpertScale), w(kDownScale));
  } else if (d.expert_scales) {
    expert_scale = w(kExpertScale);
  } else if (d.down_scale) {
    expert_scale = w(kDownScale);
  }
  const ir::TensorId routed_in = d.parallel ? norm(x, kRoutedNorm) : route_src;
  const ir::TensorId expert_in =
      early_latent_in ? early_expert_in
                      : (d.latent_dim > 0 ? b.MatMul(w(kLatentIn), routed_in) : routed_in);
  ir::TensorId reduced_raw = moe::EmitExperts(
      b, expert_in, routed, expert_gate, expert_up, w(kDownExperts), expert_scale,
      {.width = d.latent_dim > 0 ? d.latent_dim : d.width,
       .hidden = d.expert_hidden,
       .stacked = d.stacked,
       .kind = d.kind,
       .limit = d.limit,
       .ungated = d.ungated,
       .relu2 = d.relu2,
       .scale_expert_input = d.scale_expert_input,
       .swiglu_oai = d.swiglu_oai,
       .gate_softcap = d.gate_softcap,
       .up_softcap = d.up_softcap,
       .clamp_scale = d.clamp_scale},
      d.gate_scale ? w(kGateScale) : ir::TensorId{}, d.up_scale ? w(kUpScale) : ir::TensorId{},
      d.expert_bias ? w(kGateExpertsBias) : ir::TensorId{},
      d.expert_bias ? w(kUpExpertsBias) : ir::TensorId{},
      d.expert_bias ? w(kDownExpertsBias) : ir::TensorId{});
  if (d.latent_rms_norm) {
    reduced_raw = norm(reduced_raw, kLatentNorm);
  }
  const ir::TensorId reduced =
      d.latent_dim > 0 ? defs::Linear(b, w(kLatentOut), reduced_raw, d.width) : reduced_raw;
  if (!d.parallel) {
    // Inside hyper-connections (Qwen3.8's, DeepSeek V4's) or pre-norm:
    // the experts' sum and optional shared expert.
    ir::TensorId out = reduced;
    if (d.hidden > 0) {
      b.SetBranch(2);
      ir::TensorId shared{};
      if (d.relu2) {
        if (d.ungated) {
          const ir::TensorId u = defs::Linear(b, w(kUp), in, d.hidden);
          shared = defs::Linear(b, w(kDown), moe::EmitClampedRelu2(b, u, d.clamp_scale), d.width);
        } else {
          const ir::TensorId g = defs::Linear(b, w(kGate), in, d.hidden);
          const ir::TensorId u = defs::Linear(b, w(kUp), in, d.hidden);
          const ir::TensorId r = b.Unary(g, ir::UnaryFn::kRelu);
          shared = defs::Linear(b, w(kDown), b.Mul(b.Mul(r, r), u), d.width);
        }
      } else {
        shared = moe::EmitGlu(b, in, w(kGate), w(kUp), w(kDown), d.kind, d.shared_limit, d.hidden);
      }
      if (d.shared_gate) {
        const ir::TensorId logit = f.b.tensor(shared_gate).format.layout == format::Layout::kDense
                                       ? b.SumRows(b.Mul(in, shared_gate))
                                       : defs::Linear(b, shared_gate, in, 1);
        shared = b.Mul(shared, b.Unary(logit, ir::UnaryFn::kSigmoid));
      }
      b.SetBranch(prev_branch);
      out = b.Add(reduced, shared);
    }
    if (d.pre && !d.normed) {
      out = b.Add(d.residual_scale == 1.0F ? out : b.Scale(out, d.residual_scale), x);
    }
    return FragmentOut{.stream = out};
  }
  // For prefill batches (rows > 16, where decode multi-stream lane regions are
  // inactive), emit both parallel post-norms outside the branch region right
  // before their sum so lowering fuses dense_post_norm + routed_post_norm +
  // sum + post_norm + residual (+ layer_output_scale + next attn pre-norm +
  // bf16) into llmp.parallel_post_norm. For decode/verify (rows <= 16), keep
  // each branch's post-norm inside its lane so Branch 1 and Branch 2 overlap.
  const bool fuse_parallel_post_norm = !d.shared_gate && b.tensor(x).ne(1) > 16;
  const ir::TensorId routed_out =
      fuse_parallel_post_norm ? ir::TensorId{} : norm(reduced, kRoutedPostNorm);
  if (tag_branches) b.SetBranch(2);
  ir::TensorId dense_raw{};
  if (d.relu2) {
    const ir::TensorId din = norm(x, kNorm);
    if (d.ungated) {
      const ir::TensorId u = defs::Linear(b, w(kUp), din, d.hidden);
      const ir::TensorId r = b.Unary(u, ir::UnaryFn::kRelu);
      dense_raw = defs::Linear(b, w(kDown), b.Mul(r, r), d.width);
    } else {
      const ir::TensorId g = defs::Linear(b, w(kGate), din, d.hidden);
      const ir::TensorId u = defs::Linear(b, w(kUp), din, d.hidden);
      const ir::TensorId r = b.Unary(g, ir::UnaryFn::kRelu);
      dense_raw = defs::Linear(b, w(kDown), b.Mul(b.Mul(r, r), u), d.width);
    }
  } else {
    dense_raw = moe::EmitGlu(b, dense_in.valid() ? dense_in : norm(x, kNorm), w(kGate), w(kUp),
                             w(kDown), d.kind, d.shared_limit, d.hidden);
  }
  ir::TensorId shared{};
  if (!fuse_parallel_post_norm) {
    const ir::TensorId dense = norm(dense_raw, kDensePostNorm);
    if (d.shared_gate) {
      const ir::TensorId logit = f.b.tensor(shared_gate).format.layout == format::Layout::kDense
                                     ? b.SumRows(b.Mul(x, shared_gate))
                                     : defs::Linear(b, shared_gate, x, 1);
      shared = b.Mul(dense, b.Unary(logit, ir::UnaryFn::kSigmoid));
    } else {
      shared = dense;
    }
  }
  if (tag_branches) b.SetBranch(prev_branch);
  if (fuse_parallel_post_norm) {
    shared = norm(dense_raw, kDensePostNorm);
  }
  const ir::TensorId sum =
      b.Add(shared, fuse_parallel_post_norm ? norm(reduced, kRoutedPostNorm) : routed_out);
  const ir::TensorId post = norm(sum, kPostNorm);
  return FragmentOut{
      .stream = b.Add(d.residual_scale == 1.0F ? post : b.Scale(post, d.residual_scale), x)};
}

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  if (io.stream.size() != d.width * io.rows()) {
    return std::unexpected("moe reference: a stream of another shape");
  }
  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kNorm, kDensePostNorm, kRoutedNorm, kRoutedPostNorm, kPostNorm}) {
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
    }
  }
  const auto w = [&](std::uint16_t role) -> std::span<const float> {
    return adjusted[role].empty() ? io.weights.at(role) : adjusted[role];
  };
  const auto normed = [&](std::span<const double> t, std::uint16_t role) {
    std::vector<double> out(t.begin(), t.end());
    RmsRows(out, d.width, d.eps, w(role));
    return out;
  };
  if (d.route == ir::RouteKind::kHash && (io.side_ids.size() != d.used * io.rows() ||
                                          !std::ranges::all_of(io.side_ids, [&](std::int64_t id) {
                                            return id >= 0 && std::cmp_less(id, d.experts);
                                          }))) {
    return std::unexpected("moe reference: a hash router's ids, each below the experts");
  }
  const std::vector<double> in_normed = d.pre ? normed(io.stream, kNorm) : std::vector<double>{};
  const std::span<const double> in_ref =
      d.pre ? std::span<const double>(in_normed) : std::span<const double>(io.stream);
  if (d.shortcut_routed && io.carry.size() != d.width * io.rows()) {
    return std::unexpected("shortcut_routed moe reference: carry shape mismatch");
  }
  const std::span<const double> route_ref =
      d.shortcut_routed ? std::span<const double>(io.carry) : in_ref;

  moe::RoutedRef routed = moe::RouterReference(
      route_ref, d.width, w(kRouter), d.rms_router ? w(kRouterScale) : std::span<const float>{},
      {.experts = static_cast<std::uint32_t>(d.experts),
       .used = static_cast<std::uint32_t>(d.used),
       .normalize = d.normalize,
       .eps = d.eps,
       .rms_input = d.rms_router,
       .kind = d.route,
       .route_scale = d.route_scale,
       .f32 = d.router_f32,
       .n_group = d.n_group,
       .topk_group = d.topk_group},
      (d.route == ir::RouteKind::kSqrtSoftplusBias || d.router_bias) ? w(kRouterBias)
                                                                     : std::span<const float>{},
      io.side_ids);
  if (d.router_bias_vl && !io.image_mask.empty() && !d.dual_router) {
    const moe::RoutedRef vl_routed = moe::RouterReference(
        in_ref, d.width, w(kRouter), d.rms_router ? w(kRouterScale) : std::span<const float>{},
        {.experts = static_cast<std::uint32_t>(d.experts),
         .used = static_cast<std::uint32_t>(d.used),
         .normalize = d.normalize,
         .eps = d.eps,
         .rms_input = d.rms_router,
         .kind = d.route,
         .route_scale = d.route_scale,
         .f32 = d.router_f32,
         .n_group = d.n_group,
         .topk_group = d.topk_group},
        w(kRouterBiasVl), io.side_ids);
    for (std::size_t t = 0; t < io.rows(); ++t) {
      if (t < io.image_mask.size() && io.image_mask[t] >= 0.5) {
        for (std::uint64_t u = 0; u < d.used; ++u) {
          routed.ids[(t * d.used) + u] = vl_routed.ids[(t * d.used) + u];
          routed.weights[(t * d.used) + u] = vl_routed.weights[(t * d.used) + u];
        }
      }
    }
  }
  if (d.dual_router && !io.carry.empty()) {
    const moe::RoutedRef img_routed =
        moe::RouterReference(in_ref, d.width, w(kImageRouter), {},
                             {.experts = static_cast<std::uint32_t>(d.experts),
                              .used = static_cast<std::uint32_t>(d.used),
                              .normalize = d.normalize,
                              .eps = d.eps,
                              .rms_input = false,
                              .kind = d.route,
                              .route_scale = d.route_scale,
                              .f32 = d.router_f32,
                              .n_group = d.n_group,
                              .topk_group = d.topk_group},
                             d.router_bias ? w(kImageRouterBias) : std::span<const float>{}, {});
    for (std::size_t t = 0; t < io.rows(); ++t) {
      if (t < io.carry.size() && io.carry[t] >= 0.5) {
        for (std::uint64_t u = 0; u < d.used; ++u) {
          routed.ids[(t * d.used) + u] = img_routed.ids[(t * d.used) + u];
          routed.weights[(t * d.used) + u] = img_routed.weights[(t * d.used) + u];
        }
      }
    }
  }
  std::vector<float> combined_scale;
  if (d.expert_scales && d.down_scale) {
    const auto es = w(kExpertScale);
    const auto ds = w(kDownScale);
    combined_scale.resize(std::min(es.size(), ds.size()));
    for (std::size_t i = 0; i < combined_scale.size(); ++i) combined_scale[i] = es[i] * ds[i];
  }
  const std::vector<double> routed_normed =
      d.parallel ? normed(io.stream, kRoutedNorm) : std::vector<double>{};
  const std::span<const double> routed_in =
      d.parallel ? std::span<const double>(routed_normed) : route_ref;
  std::vector<double> latent_in_buf;
  std::span<const double> expert_in = routed_in;
  if (d.latent_dim > 0) {
    latent_in_buf = defs::Product(w(kLatentIn), d.width, d.latent_dim, routed_in);
    expert_in = latent_in_buf;
  }
  std::span<const float> expert_gate;
  if (d.stacked) {
    expert_gate = w(kGateUpExperts);
  } else if (!d.ungated) {
    expert_gate = w(kGateExperts);
  }
  const std::span<const float> expert_up = d.stacked ? std::span<const float>{} : w(kUpExperts);
  std::span<const float> expert_scale;
  if (d.expert_scales && d.down_scale) {
    expert_scale = combined_scale;
  } else if (d.expert_scales) {
    expert_scale = w(kExpertScale);
  } else if (d.down_scale) {
    expert_scale = w(kDownScale);
  }
  std::vector<double> reduced_raw = moe::ExpertsReference(
      expert_in, routed, expert_gate, expert_up, w(kDownExperts), expert_scale,
      {.width = d.latent_dim > 0 ? d.latent_dim : d.width,
       .hidden = d.expert_hidden,
       .stacked = d.stacked,
       .kind = d.kind,
       .limit = d.limit,
       .ungated = d.ungated,
       .relu2 = d.relu2,
       .scale_expert_input = d.scale_expert_input,
       .swiglu_oai = d.swiglu_oai,
       .gate_softcap = d.gate_softcap,
       .up_softcap = d.up_softcap,
       .clamp_scale = d.clamp_scale},
      d.gate_scale ? w(kGateScale) : std::span<const float>{},
      d.up_scale ? w(kUpScale) : std::span<const float>{},
      d.expert_bias ? w(kGateExpertsBias) : std::span<const float>{},
      d.expert_bias ? w(kUpExpertsBias) : std::span<const float>{},
      d.expert_bias ? w(kDownExpertsBias) : std::span<const float>{});
  if (d.latent_rms_norm) {
    RmsRows(reduced_raw, d.latent_dim, d.eps, w(kLatentNorm));
  }
  std::vector<double> reduced =
      d.latent_dim > 0 ? defs::Product(w(kLatentOut), d.latent_dim, d.width, reduced_raw)
                       : std::move(reduced_raw);
  std::vector<double> shared{};
  if (d.hidden > 0) {
    const std::vector<double> shared_normed =
        d.parallel ? normed(io.stream, kNorm) : std::vector<double>{};
    const std::span<const double> sin =
        d.parallel ? std::span<const double>(shared_normed) : in_ref;
    if (d.relu2) {
      if (d.ungated) {
        const std::vector<double> u = defs::Product(w(kUp), d.width, d.hidden, sin);
        std::vector<double> sq(u.size());
        for (std::size_t i = 0; i < u.size(); ++i) {
          sq[i] = moe::ClampedRelu2Of(u[i], d.clamp_scale);
        }
        shared = defs::Product(w(kDown), d.hidden, d.width, sq);
      } else {
        const std::vector<double> g = defs::Product(w(kGate), d.width, d.hidden, sin);
        const std::vector<double> u = defs::Product(w(kUp), d.width, d.hidden, sin);
        std::vector<double> act_val(u.size());
        for (std::size_t i = 0; i < u.size(); ++i) {
          const double r = std::max(0.0, g[i]);
          act_val[i] = (r * r) * u[i];
        }
        shared = defs::Product(w(kDown), d.hidden, d.width, act_val);
      }
    } else {
      shared = moe::GluReference(sin, w(kGate), w(kUp), w(kDown), d.width, d.hidden, d.kind,
                                 d.shared_limit);
    }
    if (d.parallel) shared = normed(shared, kDensePostNorm);
    if (d.shared_gate) {
      const std::span<const float> g = w(kSharedGate);
      for (std::size_t t = 0; t < io.rows(); ++t) {
        double logit = 0.0;
        for (std::uint64_t i = 0; i < d.width; ++i) {
          logit += in_ref[(t * d.width) + i] * static_cast<double>(g[i]);
        }
        const double gate = 1.0 / (1.0 + std::exp(-logit));
        for (std::uint64_t i = 0; i < d.width; ++i) shared[(t * d.width) + i] *= gate;
      }
    }
  }
  if (!d.parallel) {
    std::vector<double> out = std::move(reduced);
    if (d.hidden > 0) {
      for (std::size_t i = 0; i < out.size(); ++i) out[i] += shared[i];
    }
    if (d.pre && !d.normed) {
      const auto res_scale = static_cast<double>(d.residual_scale);
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = (out[i] * res_scale) + io.stream[i];
    }
    io.stream = std::move(out);
    return {};
  }
  reduced = normed(reduced, kRoutedPostNorm);
  std::vector<double> sum(shared.size());
  for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = shared[i] + reduced[i];
  const std::vector<double> out = normed(sum, kPostNorm);
  const auto res_scale = static_cast<double>(d.residual_scale);
  for (std::size_t i = 0; i < out.size(); ++i) io.stream[i] += out[i] * res_scale;
  return {};
}

// ---------------------------------------------------------------- side.hash

constexpr std::array kHashParams{
    ParamSpec{.name = "experts", .type = ParamType::kInt, .least = 1, .most = 4096},
    ParamSpec{.name = "used", .type = ParamType::kInt, .least = 1, .most = 64},
};
constexpr std::array<format::Encoding, 1> kI32{format::Encoding::kI32};
constexpr std::array kHashRoles{WeightRole{.name = "table",
                                           .encodings = kI32,
                                           .rows_on_demand = true,
                                           .import_transform = {.row_table = true}}};

std::expected<std::vector<RoleShape>, std::string> HashShapes(const Instance& in) {
  if (in.params.Int("used") > in.params.Int("experts")) {
    return std::unexpected("more experts used than there are");
  }
  return std::vector<RoleShape>{Role(0, {static_cast<std::uint64_t>(in.params.Int("used")), 0})};
}

std::expected<FragmentOut, std::string> HashEmit(Fragment& f) {
  // Each row's token's row of the table: its experts' ids.
  return FragmentOut{.stream = f.b.GetRows(f.Weight(0), f.step.SideRows(f.instance.index, 1))};
}

// A row's lookup: its token.
std::expected<void, std::string> HashRows(const Instance& /*in*/,
                                          std::span<const std::int32_t> history,
                                          std::uint32_t position, std::span<std::int32_t> out) {
  if (position >= history.size() || out.size() != 1) {
    return std::unexpected("a token-hash row past the history, or of another count");
  }
  out[0] = history[position];
  return {};
}

std::uint64_t HashCount(const Instance& /*in*/) { return 1; }

std::expected<void, std::string> HashReference(RefIO& io) {
  const Instance& in = *io.instance;
  const auto used = static_cast<std::uint64_t>(in.params.Int("used"));
  const auto experts = static_cast<std::int64_t>(in.params.Int("experts"));
  const std::span<const float> table = io.weights.at(0);
  if (io.side_rows.size() != io.rows()) return std::unexpected("hash reference: its rows");
  io.side_ids.clear();
  for (const std::int64_t token : io.side_rows) {
    if (token < 0 || static_cast<std::uint64_t>(token + 1) * used > table.size()) {
      return std::unexpected("hash reference: a token past the table");
    }
    for (std::uint64_t u = 0; u < used; ++u) {
      const auto id =
          static_cast<std::int64_t>(table[(static_cast<std::uint64_t>(token) * used) + u]);
      if (id < 0 || id >= experts) return std::unexpected("hash reference: an id past the experts");
      io.side_ids.push_back(id);
    }
  }
  return {};
}

// Its stored table, before any routed work: I32 [used, tokens] of
// consistent, aligned bytes (read as I32: a table of any other encoding is
// never reinterpreted) whose every entry names one of its experts, read
// through admission's bounded windows (no whole-table copy).
std::expected<void, std::string> HashCheckStored(const Instance& in, const StoredWeight& weight) {
  const auto experts = in.params.Int("experts");
  const auto used = static_cast<std::uint64_t>(in.params.Int("used"));
  const format::TensorFormat& format = *weight.format;
  if (format.encoding != format::Encoding::kI32 || format.layout != format::Layout::kDense)
    return std::unexpected("stored hash-routing table is not dense I32");
  if (format.shape.rank != 2 || format.shape.ne[0] != used || format.shape.ne[1] == 0 ||
      format.shape.ne[1] > (std::uint64_t{1} << 32U))
    return std::unexpected("stored hash-routing table has another shape");
  if (weight.bytes != format.shape.ne[0] * format.shape.ne[1] * sizeof(std::int32_t))
    return std::unexpected("stored hash-routing table has an inconsistent byte count");
  // Aligned: each window holds whole entries (4,096 is a multiple of 4).
  if (weight.file_offset % sizeof(std::int32_t) != 0)
    return std::unexpected("stored hash-routing table is unaligned");
  bool invalid = false;
  auto read = weight.read(
      [&](std::uint64_t, std::span<const std::byte> bytes) -> std::expected<void, std::string> {
        for (std::size_t at = 0; at + sizeof(std::int32_t) <= bytes.size();
             at += sizeof(std::int32_t)) {
          std::int32_t expert = 0;
          std::memcpy(&expert, bytes.data() + at, sizeof(expert));
          if (expert < 0 || expert >= experts) {
            invalid = true;
            return std::unexpected("invalid");
          }
        }
        return {};
      });
  if (invalid) return std::unexpected("stored hash-routing table names an invalid expert");
  if (!read) return std::unexpected("reading stored hash-routing table: " + read.error());
  return {};
}

std::expected<SpatialShape, std::string> MoeSpatialShape(const Instance& instance,
                                                         SpatialShape shape,
                                                         std::optional<SpatialShape> auxiliary) {
  if (!SpatialElements(shape))
    return std::unexpected("spatial dimensions exceed representable storage");
  if (auxiliary || shape.width != 1 || shape.images == 0 ||
      shape.channels != instance.stage.width || !instance.def->shapes(instance))
    return std::unexpected("spatial FFN MoE input or parameters differ");
  return shape;
}

std::expected<SpatialShape, std::string> MoeSpatialShapeThree(const Instance& instance,
                                                              SpatialShape shape,
                                                              std::optional<SpatialShape> auxiliary,
                                                              std::optional<SpatialShape> carry) {
  auto out = MoeSpatialShape(instance, shape, auxiliary);
  if (!out) return out;
  if (carry) {
    if (!instance.params.Flag("dual_router") || carry->width != 1 ||
        carry->height != shape.height || carry->channels != 1 || carry->images != shape.images)
      return std::unexpected("spatial FFN MoE carry router mask shape differs");
  }
  return out;
}

std::uint64_t MoeSpatialTemporaries(const Instance& instance, SpatialShape shape) {
  const auto rows = shape.height * shape.images;
  const auto used = static_cast<std::uint64_t>(instance.params.Int("used"));
  const auto expert_hidden = static_cast<std::uint64_t>(instance.params.Int("expert_hidden"));
  const auto hidden = static_cast<std::uint64_t>(instance.params.Int("hidden"));
  return rows * ((3ULL * used * expert_hidden) + (3ULL * hidden) +
                 (4ULL * static_cast<std::uint64_t>(instance.params.Int("experts"))));
}

const SpatialOps kFfnMoeSpatial{.infer_shape = MoeSpatialShape,
                                .emit = EmitSpatialStream<SpatialStreamLayout::kChannelRows>,
                                .reference = RunSpatialStreamReference<>,
                                .max_nodes = 64,
                                .temporary_values = MoeSpatialTemporaries,
                                .optional_carry = true,
                                .infer_three = MoeSpatialShapeThree};

}  // namespace

const ComponentDef& SideHash() {
  static const ComponentDef def{
      .kind = "side.hash",
      .version = 1,
      .row_local = true,
      .side_source = true,
      .params = kHashParams,
      .roles = kHashRoles,
      .shapes = HashShapes,

      .emit = HashEmit,
      .reference = HashReference,
      .side_rows = HashRows,
      .side_count = HashCount,
      .check_stored = HashCheckStored,
  };
  return def;
}

const ComponentDef& FfnMoe() {
  static constexpr std::array<std::string_view, 5> kNumericalProductRoles{"gate", "up", "down",
                                                                          "router", "shared_gate"};
  static constexpr std::array<std::string_view, 7> kMxfp8NumericalProductRoles{
      "gate", "up", "down", "router", "shared_gate", "latent_in", "latent_out"};
  static constexpr std::array kNumericalExpertRoles{
      std::string_view{"gate_up_experts"}, std::string_view{"gate_experts"},
      std::string_view{"up_experts"}, std::string_view{"down_experts"}};
  static constexpr std::array kNumericalReduceRoles{std::string_view{"down_experts"}};
  // G5: the F32 products measured quality-neutral under TF32 multiplicands
  // (docs/experiments/m35-g5-tf32); the evidence names the roles and shapes.
  static constexpr std::array<std::string_view, 1> kTf32ProductRoles{"router"};
  static constexpr std::array<std::string_view, 3> kI16ProductRoles{"gate", "up", "down"};
  static constexpr std::array<std::string_view, 2> kBf16GluRoles{"gate", "up"};
  static constexpr std::array<std::string_view, 4> kBf16VectorRoles{"gate", "up", "down", "router"};
  static constexpr std::array kSelectedBf16ResultEncodings{
      format::Encoding::kAffine, format::Encoding::kFp8Scaled, format::Encoding::kNvfp4,
      format::Encoding::kQ2_K,   format::Encoding::kQ3_K,      format::Encoding::kQ4_K,
      format::Encoding::kQ5_K,   format::Encoding::kQ6_K,      format::Encoding::kQ8_0,
      format::Encoding::kIQ4_NL, format::Encoding::kIQ4_XS};
  static constexpr std::array kBf16ResultEncodings{format::Encoding::kF32, format::Encoding::kF16,
                                                   format::Encoding::kBF16,
                                                   format::Encoding::kNvfp4};
  static constexpr std::array kMxfp8InputEncodings{
      format::Encoding::kMxfp8, format::Encoding::kNvfp4, format::Encoding::kExl3Trellis};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kMxfp8NumericalProductRoles,
                    .encodings = kMxfp8InputEncodings},
      NumericalSite{.semantic = "product.selected_block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kExpertAnchors,
                    .roles = kNumericalExpertRoles,
                    .encodings = numerics::kBlockWeightEncodings},
      NumericalSite{.semantic = "product.selected_mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kExpertAnchors,
                    .roles = kNumericalExpertRoles,
                    .encodings = kMxfp8InputEncodings},
      NumericalSite{.semantic = "experts.nvfp4_intermediates",
                    .change = ir::NumericalChange::kNvfp4ExpertIntermediates,
                    .anchors = numerics::kReduceAnchors,
                    .roles = kNumericalReduceRoles,
                    .encodings = numerics::kNvfp4Encoding},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings},
      NumericalSite{.semantic = "product.tf32",
                    .change = ir::NumericalChange::kTf32ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kTf32ProductRoles,
                    .encodings = numerics::kFloatEncodings},
      NumericalSite{.semantic = "product.selected_bf16_result",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kExpertAnchors,
                    .roles = kNumericalReduceRoles,
                    .encodings = kSelectedBf16ResultEncodings},
      NumericalSite{.semantic = "product.bf16_input_and_result",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kBf16GluRoles,
                    .encodings = kBf16ResultEncodings},
      NumericalSite{.semantic = "product.bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kBf16VectorRoles,
                    .encodings = numerics::kAffineEncoding},
      NumericalSite{.semantic = "product.selected_bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kExpertAnchors,
                    .roles = kNumericalExpertRoles,
                    .encodings = numerics::kAffineEncoding},
  };
  static const ComponentDef def{
      .kind = "ffn.moe",
      .version = 1,
      .row_local = true,
      .side_input = HashInput,
      .params = kParams,
      .roles = kRoles,
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = nullptr,

      .batching = nullptr,
      .splits = kSplits,

      .masks = nullptr,
      .spatial = &kFfnMoeSpatial,
      .emit = Emit,
      .reference = Reference,
  };
  return def;
}

}  // namespace defs
}  // namespace llmp::components
