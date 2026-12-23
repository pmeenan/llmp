// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Wide residuals (Mistral 5 / NemoChonk `wide_residual.py`): a stage holds
// `streams` parallel residual lanes R [width, streams, rows] (e.g. streams=3,
// initialized by broadcasting the token embedding across all lanes via
// residual.hc with mix="wide").
//
// wide.read, version 1: reads one normalized single-stream activation from R:
//   alpha_s = BF16(sigmoid(F32(read_logit[s])))   (independent sigmoids,
//                                                  NO softmax, NO /streams)
//   m       = BF16(sum_{s=0..S-1} F32(alpha_s) * F32(R[s]))
//   y       = RMSNorm(m, norm, eps)
// When `shortcut` is true (and carry is needed), emits a second single-stream
// normalized activation `carry` from the SAME pre-mixer R using
// `shortcut_read_logit` and `shortcut_norm`. When site == kFinalNorm, gathers
// output rows and collapses [width, streams, rows] -> [width, outputs].
//
// wide.write, version 1: updates all residual lanes in place from a block
// output u [width, rows]:
//   w_s   = 2 * sigmoid(F32(write_logit[s]))
//   rho_s = 1 - max_forget * sigmoid(-F32(retention_logit[s]))
//   R'[s] = BF16(rho_s * F32(R[s]) + w_s * F32(u))

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "format/encoding.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

constexpr double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Exact IEEE-754 float -> BF16 round-to-nearest-even -> float value.
float RoundBf16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7F800000U) == 0x7F800000U) {
    if ((bits & 0x007FFFFFU) != 0U) bits |= 0x00400000U;  // quiet NaN
    bits &= 0xFFFF0000U;
  } else {
    const std::uint32_t rounding_bias = 0x00007FFFU + ((bits >> 16U) & 1U);
    bits = (bits + rounding_bias) & 0xFFFF0000U;
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

double RoundBf16D(double x) { return static_cast<double>(RoundBf16(static_cast<float>(x))); }

std::expected<void, std::string> CheckStreams(const Instance& in) {
  if (in.stage.streams < 2) return std::unexpected("wide residual requires at least 2 streams");
  return {};
}

ir::TensorId RoundBf16Node(ir::Builder& b, ir::TensorId x) {
  return b.Convert(b.Convert(x, format::Encoding::kBF16), format::Encoding::kF32);
}

// ----------------------------------------------------------------- wide.read

constexpr std::array kReadParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "shortcut",
              .type = ParamType::kBool,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
    ParamSpec{.name = "gather",
              .type = ParamType::kBool,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1.0},
};

enum : std::uint16_t {
  kReadLogit,
  kReadNorm,
  kShortcutReadLogit,
  kShortcutNorm,
};

constexpr std::array kReadRoles{
    WeightRole{.name = "read_logit", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "shortcut_read_logit", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "shortcut_norm", .encodings = kNormEncodings, .f32_read = true},
};

std::expected<std::vector<RoleShape>, std::string> ReadShapes(const Instance& in) {
  if (auto ok = CheckStreams(in); !ok) return std::unexpected(ok.error());
  if (in.params.Real("eps") <= 0.0) return std::unexpected("wide.read requires eps > 0");
  const bool head = in.site == Site::kFinalNorm;
  const bool shortcut = in.params.Flag("shortcut");
  if (shortcut && head) return std::unexpected("wide.read shortcut is not valid on final_norm");
  if (!in.params.Flag("gather") && !head) {
    return std::unexpected("wide.read gather=false is only valid on final_norm");
  }
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t w = in.stage.width;
  std::vector<RoleShape> out{Role(kReadLogit, {hc}), Role(kReadNorm, {w})};
  if (shortcut) {
    out.push_back(Role(kShortcutReadLogit, {hc}));
    out.push_back(Role(kShortcutNorm, {w}));
  }
  return out;
}

ir::TensorId EmitWeightedRead(ir::Builder& b, ir::TensorId x, ir::TensorId logits,
                              ir::TensorId norm_w, std::uint64_t w, std::uint64_t hc,
                              std::uint64_t rows, float eps) {
  const ir::TensorDesc xd = Desc(b, x);
  const format::Shape one = Shape({w, rows});
  const auto stream_view = [&](std::uint64_t s) {
    return b.View(x, one, ViewStrides(xd.nb[0], xd.nb[2], 0, one), s * xd.nb[1]);
  };
  const ir::TensorId alpha = RoundBf16Node(b, b.Unary(logits, ir::UnaryFn::kSigmoid));
  const ir::TensorDesc ad = Desc(b, alpha);
  const format::Shape scalar_shape = Shape({1});
  const auto alpha_s = [&](std::uint64_t s) {
    return b.View(alpha, scalar_shape, ViewStrides(ad.nb[0], ad.nb[0], 0, scalar_shape),
                  s * ad.nb[0]);
  };
  ir::TensorId sum = b.Mul(b.Cont(stream_view(0)), alpha_s(0));
  for (std::uint64_t s = 1; s < hc; ++s) {
    sum = b.Add(sum, b.Mul(b.Cont(stream_view(s)), alpha_s(s)));
  }
  const ir::TensorId mixed = RoundBf16Node(b, sum);
  return b.Mul(b.RmsNorm(mixed, eps), NormScale(b, norm_w));
}

std::expected<FragmentOut, std::string> ReadEmit(Fragment& f) {
  if (!f.stream_needed && !f.carry_needed) return FragmentOut{};
  if (!f.residual.valid()) return std::unexpected("wide.read without residual streams");
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const float eps = F32(in.params.Real("eps"));
  const bool head = in.site == Site::kFinalNorm;
  const bool gather = head && in.params.Flag("gather") && !f.narrowed && !f.keep_rows;
  ir::TensorId x = f.residual;
  if (gather) {
    const std::uint64_t rows = Desc(b, x).ne(2);
    ir::TensorId flat = b.Reshape(x, Shape({w * hc, rows}));
    flat = b.GetRows(flat, f.step.OutputRows());
    x = b.Reshape(flat, Shape({w, hc, f.step.outputs()}));
  }
  const std::uint64_t rows = Desc(b, x).ne(2);
  F32Parameters<kReadRoles.size()> params(f);
  FragmentOut out;
  out.narrowed = f.narrowed || gather;
  if (f.stream_needed) {
    out.stream =
        EmitWeightedRead(b, x, f.Weight(kReadLogit), params.Get(kReadNorm), w, hc, rows, eps);
  }
  if (in.params.Flag("shortcut") && f.carry_needed) {
    out.carry = EmitWeightedRead(b, x, f.Weight(kShortcutReadLogit), params.Get(kShortcutNorm), w,
                                 hc, rows, eps);
  }
  return out;
}

std::vector<double> ReadWeightedRef(std::span<const double> x, std::span<const float> logits,
                                    std::span<const float> norm_w, std::uint64_t w,
                                    std::uint64_t hc, std::uint64_t rows, double eps) {
  std::vector<double> alpha(hc);
  for (std::uint64_t s = 0; s < hc; ++s) {
    alpha[s] = RoundBf16D(Sigmoid(static_cast<double>(logits[s])));
  }
  std::vector<double> out(w * rows, 0.0);
  for (std::uint64_t t = 0; t < rows; ++t) {
    for (std::uint64_t i = 0; i < w; ++i) {
      double acc = 0.0;
      for (std::uint64_t s = 0; s < hc; ++s) {
        acc += alpha[s] * x[(((t * hc) + s) * w) + i];
      }
      out[(t * w) + i] = RoundBf16D(acc);
    }
  }
  RmsRows(out, w, eps, norm_w);
  return out;
}

std::expected<void, std::string> ReadReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t hw = w * hc;
  const double eps = static_cast<double>(F32(in.params.Real("eps")));
  if (io.residual.size() != hw * io.rows()) {
    return std::unexpected("wide.read reference: residual shape mismatch");
  }
  std::vector<double> x;
  if (in.site == Site::kFinalNorm && in.params.Flag("gather")) {
    std::uint64_t first = 0;
    for (const RefSegment& seg : io.segments) {
      for (std::uint64_t i = seg.rows - seg.outputs; i < seg.rows; ++i) {
        const auto row = std::span(io.residual).subspan((first + i) * hw, hw);
        x.insert(x.end(), row.begin(), row.end());
      }
      first += seg.rows;
    }
  } else {
    x = io.residual;
  }
  const std::uint64_t rows = x.size() / hw;
  io.stream =
      ReadWeightedRef(x, io.weights.at(kReadLogit), io.weights.at(kReadNorm), w, hc, rows, eps);
  if (in.params.Flag("shortcut")) {
    io.carry = ReadWeightedRef(x, io.weights.at(kShortcutReadLogit), io.weights.at(kShortcutNorm),
                               w, hc, rows, eps);
  }
  return {};
}

// ---------------------------------------------------------------- wide.write

constexpr std::array kWriteParams{
    ParamSpec{.name = "max_forget",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.1},
};

enum : std::uint16_t { kWriteLogit, kRetentionLogit };

constexpr std::array kWriteRoles{
    WeightRole{.name = "write_logit", .encodings = kF32Only, .small_parameter = true},
    WeightRole{.name = "retention_logit", .encodings = kF32Only, .small_parameter = true},
};

std::expected<std::vector<RoleShape>, std::string> WriteShapes(const Instance& in) {
  if (auto ok = CheckStreams(in); !ok) return std::unexpected(ok.error());
  const std::uint64_t hc = in.stage.streams;
  return std::vector<RoleShape>{Role(kWriteLogit, {hc}), Role(kRetentionLogit, {hc})};
}

std::expected<FragmentOut, std::string> WriteEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{};
  if (!f.residual.valid() || !f.stream.valid()) {
    return std::unexpected("wide.write without residual streams or block output");
  }
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t rows = Desc(b, f.residual).ne(2);
  const float max_forget = F32(in.params.Real("max_forget"));

  const ir::TensorId write_w = b.Reshape(
      b.Scale(b.Unary(f.Weight(kWriteLogit), ir::UnaryFn::kSigmoid), 2.0F), Shape({1, hc, 1}));
  const ir::TensorId ret_w = b.Reshape(
      b.Scale(b.Unary(b.Unary(f.Weight(kRetentionLogit), ir::UnaryFn::kNeg), ir::UnaryFn::kSigmoid),
              -max_forget, 1.0F),
      Shape({1, hc, 1}));
  const ir::TensorId u = b.Repeat(b.Reshape(f.stream, Shape({w, 1, rows})), Shape({w, hc, rows}));
  const ir::TensorId updated = RoundBf16Node(b, b.Add(b.Mul(f.residual, ret_w), b.Mul(u, write_w)));
  return FragmentOut{.stream = f.stream, .residual = updated};
}

std::expected<void, std::string> WriteReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t w = in.stage.width;
  const std::uint64_t hc = in.stage.streams;
  const std::uint64_t rows = io.rows();
  if (io.residual.size() != w * hc * rows || io.stream.size() != w * rows) {
    return std::unexpected("wide.write reference: shape mismatch");
  }
  const double max_forget = static_cast<double>(F32(in.params.Real("max_forget")));
  const std::span<const float> wl = io.weights.at(kWriteLogit);
  const std::span<const float> rl = io.weights.at(kRetentionLogit);
  std::vector<double> write_w(hc);
  std::vector<double> ret_w(hc);
  for (std::uint64_t s = 0; s < hc; ++s) {
    write_w[s] = 2.0 * Sigmoid(static_cast<double>(wl[s]));
    ret_w[s] = 1.0 - (max_forget * Sigmoid(-static_cast<double>(rl[s])));
  }
  for (std::uint64_t t = 0; t < rows; ++t) {
    for (std::uint64_t s = 0; s < hc; ++s) {
      for (std::uint64_t i = 0; i < w; ++i) {
        const std::size_t idx = (((t * hc) + s) * w) + i;
        const double val = (ret_w[s] * io.residual[idx]) + (write_w[s] * io.stream[(t * w) + i]);
        io.residual[idx] = RoundBf16D(val);
      }
    }
  }
  return {};
}

}  // namespace

const ComponentDef& WideRead() {
  static const ComponentDef def{
      .kind = "wide.read",
      .version = 1,
      .row_local = true,
      .params = kReadParams,
      .roles = kReadRoles,
      .shapes = ReadShapes,
      .emit = ReadEmit,
      .reference = ReadReference,
  };
  return def;
}

const ComponentDef& WideWrite() {
  static const ComponentDef def{
      .kind = "wide.write",
      .version = 1,
      .row_local = true,
      .params = kWriteParams,
      .roles = kWriteRoles,
      .shapes = WriteShapes,
      .emit = WriteEmit,
      .reference = WriteReference,
  };
  return def;
}

}  // namespace llmp::components::defs
