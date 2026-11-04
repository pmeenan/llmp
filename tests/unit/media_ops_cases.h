// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The media operations' golden cases (I1): docs/experiments/m35-media-ops/
// golden/media_ops_golden.json, written by tools/reference/media_ops_golden.py in
// the pinned reference container (upstream PyTorch's conv1d,
// conv_transpose1d, pad, sin, cos, nn.LSTM and istft, and Hugging Face
// transformers' Gemma 4 and Qwen3-VL vision rotary embeddings), read back
// with each case's inputs rebuilt from its recorded hash recipe (exact
// float32, so bit-identical to the generator's), and each case's IR graph:
// the op under test over staged inputs, as a component would emit it. The
// reference executor test (ir_media_ops_test.cc) and the GPU test
// (media_ops_gpu_test.cc) share these.

#ifndef LLMP_TESTS_UNIT_MEDIA_OPS_CASES_H_
#define LLMP_TESTS_UNIT_MEDIA_OPS_CASES_H_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "ir/signal.h"
#include "support/golden.h"

namespace llmp::test_media {

struct MediaTensor {
  std::vector<std::uint64_t> ne;
  std::vector<float> values;       // float inputs (and outputs, as F32)
  std::vector<double> expected;    // outputs, as the generator wrote them
  std::vector<std::int64_t> ints;  // integer inputs (positions)
  bool integer = false;
};

struct MediaCase {
  std::string name, op;
  std::map<std::string, double> number;  // numeric parameters
  std::map<std::string, std::string> text;
  std::map<std::string, std::vector<std::int64_t>> list;
  std::map<std::string, MediaTensor> inputs;
  MediaTensor output;
};

// value(i) = (((i * K + seed) mod 2^32) >> 8) - 2^23, times 2^(scale_log2 - 23).
inline std::vector<float> Hashed(std::size_t count, std::uint32_t multiplier, std::uint32_t seed,
                                 int scale_log2) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t h = (static_cast<std::uint32_t>(i) * multiplier) + seed;
    const auto centred = static_cast<std::int32_t>(h >> 8U) - (std::int32_t{1} << 23);
    out[i] = std::ldexp(static_cast<float>(centred), scale_log2 - 23);
  }
  return out;
}

// The golden, through the golden convention's loader (support/golden.h:
// its provenance, generator, registered image and output digest checked).
inline constexpr std::string_view kMediaExperiment = "m35-media-ops";
inline constexpr std::string_view kMediaGolden = "media_ops_golden.json";

inline std::expected<std::vector<MediaCase>, std::string> LoadMediaCases() {
  auto loaded = test_support::golden::LoadJson(kMediaExperiment, kMediaGolden);
  if (!loaded) return std::unexpected(loaded.error());
  const auto root = loaded->root();
  const auto recipe = root.find("inputs");
  const auto cases = root.find("cases");
  if (!recipe || !cases) return std::unexpected("a golden without its input recipe or cases");
  const auto multiplier_value = recipe->find("hash_multiplier");
  if (!multiplier_value || !multiplier_value->int64())
    return std::unexpected("a golden without its hash multiplier");
  const auto multiplier = static_cast<std::uint32_t>(*multiplier_value->int64());
  const auto shape = [](const base::json::Value& v) {
    std::vector<std::uint64_t> ne;
    for (std::size_t i = 0; i < v.size(); ++i)
      ne.push_back(static_cast<std::uint64_t>(v.at(i).int64().value_or(0)));
    return ne;
  };
  const auto count = [](const std::vector<std::uint64_t>& ne) {
    std::size_t n = 1;
    for (const auto d : ne) n *= static_cast<std::size_t>(d);
    return n;
  };
  std::vector<MediaCase> out;
  for (std::size_t i = 0; i < cases->size(); ++i) {
    const auto c = cases->at(i);
    MediaCase m;
    m.name = std::string(c.find("name")->string());
    m.op = std::string(c.find("op")->string());
    const auto params = *c.find("params");
    for (std::size_t p = 0; p < params.size(); ++p) {
      const auto v = params.member(p);
      const std::string key(params.key(p));
      if (v.is_number()) {
        m.number[key] = v.float64().value_or(0.0);
      } else if (v.is_string()) {
        m.text[key] = std::string(v.string());
      } else if (v.is_bool()) {
        m.number[key] = v.boolean() ? 1.0 : 0.0;
      } else if (v.is_array()) {
        for (std::size_t e = 0; e < v.size(); ++e)
          m.list[key].push_back(v.at(e).int64().value_or(0));
      }
    }
    const auto inputs = *c.find("inputs");
    for (std::size_t k = 0; k < inputs.size(); ++k) {
      const auto v = inputs.member(k);
      MediaTensor t;
      t.ne = shape(*v.find("ne"));
      if (const auto ints = v.find("ints")) {
        t.integer = true;
        for (std::size_t e = 0; e < ints->size(); ++e)
          t.ints.push_back(ints->at(e).int64().value_or(0));
      } else {
        const auto seed = static_cast<std::uint32_t>(v.find("seed")->int64().value_or(0));
        const auto scale = static_cast<int>(v.find("scale_log2")->int64().value_or(0));
        t.values = Hashed(count(t.ne), multiplier, seed, scale);
      }
      m.inputs.emplace(std::string(inputs.key(k)), std::move(t));
    }
    const auto y = c.find("outputs")->find("y");
    if (!y) return std::unexpected(m.name + " has no output y");
    m.output.ne = shape(*y->find("ne"));
    const auto values = *y->find("values");
    for (std::size_t e = 0; e < values.size(); ++e)
      m.output.expected.push_back(values.at(e).float64().value_or(NAN));
    if (m.output.expected.size() != count(m.output.ne))
      return std::unexpected(m.name + "'s output size differs from its shape");
    out.push_back(std::move(m));
  }
  return out;
}

inline format::Shape ShapeOfNe(const std::vector<std::uint64_t>& ne) {
  std::array<std::uint64_t, 4> d{1, 1, 1, 1};
  for (std::size_t i = 0; i < ne.size() && i < 4; ++i) d.at(i) = ne[i];
  return ir::ShapeOf({d[0], d[1], d[2], d[3]});
}

// A case's graph: every operand a staged input (F32, or I32 positions), and
// the values each input is bound to.
struct Bindings {
  std::vector<std::pair<ir::TensorId, std::vector<float>>> values;
  std::vector<std::pair<ir::TensorId, std::vector<std::int64_t>>> ints;
};
struct BuiltCase {
  ir::Graph graph;
  ir::TensorId out;
  Bindings bind;
};

inline std::expected<BuiltCase, std::string> BuildMediaCase(const MediaCase& c) {
  using format::Encoding;
  ir::Builder b;
  // One request's stage: its inputs and results owner segment 0 (a typed
  // stage's ports, as the spatial stages build them).
  b.SetOwner(0);
  Bindings built;
  const auto input = [&](const std::string& key) -> ir::TensorId {
    const auto it = c.inputs.find(key);
    if (it == c.inputs.end()) return {};
    const MediaTensor& t = it->second;
    const ir::TensorId id =
        b.Input(ir::Dense(t.integer ? Encoding::kI32 : Encoding::kF32, ShapeOfNe(t.ne)), key);
    if (t.integer) {
      built.ints.emplace_back(id, t.ints);
    } else {
      built.values.emplace_back(id, t.values);
    }
    return id;
  };
  const auto constant = [&](std::string_view name, const std::vector<std::uint64_t>& ne,
                            std::vector<float> v) {
    const ir::TensorId id = b.Input(ir::Dense(Encoding::kF32, ShapeOfNe(ne)), name);
    built.values.emplace_back(id, std::move(v));
    return id;
  };
  const auto num = [&](const std::string& key) {
    const auto it = c.number.find(key);
    return it == c.number.end() ? 0.0 : it->second;
  };
  const auto u32 = [&](const std::string& key) { return static_cast<std::uint32_t>(num(key)); };
  ir::TensorId y{};
  if (c.op == "unary") {
    y = b.Unary(input("x"), c.text.at("fn") == "sin" ? ir::UnaryFn::kSin : ir::UnaryFn::kCos);
  } else if (c.op == "pad") {
    ir::PadParams p{
        .mode = c.text.at("mode") == "reflect" ? ir::PadMode::kReflect : ir::PadMode::kConstant,
        .reserved = {},
        .value = static_cast<float>(num("value")),
        .lo = {},
        .hi = {}};
    for (std::size_t a = 0; a < 4; ++a) {
      p.lo.at(a) = static_cast<std::uint32_t>(c.list.at("lo").at(a));
      p.hi.at(a) = static_cast<std::uint32_t>(c.list.at("hi").at(a));
    }
    y = b.Pad(input("x"), p);
  } else if (c.op == "conv1d") {
    y = b.Conv1d(input("kernel"), input("x"), input("bias"),
                 ir::Conv1dParams{.stride = u32("stride"),
                                  .padding = u32("padding"),
                                  .dilation = u32("dilation"),
                                  .groups = u32("groups")});
  } else if (c.op == "conv_transpose1d") {
    y = b.ConvTranspose1d(input("kernel"), input("x"), input("bias"),
                          ir::ConvTranspose1dParams{.stride = u32("stride"),
                                                    .padding = u32("padding"),
                                                    .output_padding = u32("output_padding"),
                                                    .dilation = u32("dilation"),
                                                    .groups = u32("groups")});
  } else if (c.op == "lstm") {
    // nn.LSTM: the input product W_ih · x plus both biases, then the
    // recurrence; a bidirectional layer's directions concatenated.
    const ir::TensorId x = input("x");
    const auto direction = [&](const std::string& suffix, bool reverse) {
      ir::TensorId xp = b.MatMul(input("w_ih" + suffix), x,
                                 ir::ProductParams{.accumulate = ir::Accumulate::kF32});
      xp = b.Add(b.Add(xp, input("b_ih" + suffix)), input("b_hh" + suffix));
      std::vector<ir::TensorId> sources{xp, input("w_hh" + suffix)};
      if (c.inputs.contains("h0")) {
        sources.push_back(input("h0"));
        sources.push_back(input("c0"));
      }
      return b.Fused(
          ir::FusedKind::kLstm, sources,
          ir::LstmParams{.reverse = reverse, .reserved = {}, .hidden = u32("hidden")})[0];
    };
    y = direction("", false);
    if (num("bidirectional") != 0.0) y = b.Concat(y, direction("_reverse", true), 0);
  } else if (c.op == "istft") {
    // torch.istft(magnitude · exp(i · phase)) with a periodic Hann window.
    const std::uint32_t n_fft = u32("n_fft"), hop = u32("hop");
    const ir::TensorId mag = input("magnitude"), phase = input("phase");
    const std::uint64_t frames = c.inputs.at("magnitude").ne.at(1);
    std::vector<float> window(n_fft);
    for (std::uint32_t n = 0; n < n_fft; ++n)
      window[n] = static_cast<float>(
          0.5 - (0.5 * std::cos(2.0 * std::numbers::pi * n / static_cast<double>(n_fft))));
    auto k = ir::MakeIstftConstants(n_fft, hop, window, static_cast<std::uint32_t>(frames));
    if (!k) return std::unexpected(k.error());
    const std::uint64_t bins = (n_fft / 2) + 1;
    const ir::TensorId basis = constant("basis", {2 * bins, n_fft}, k->basis);
    const ir::TensorId overlap = constant("overlap", {n_fft, 1, n_fft}, k->overlap);
    const ir::TensorId envelope = constant("envelope", {k->envelope.size()}, k->envelope);
    const ir::TensorId re = b.Mul(mag, b.Unary(phase, ir::UnaryFn::kCos));
    const ir::TensorId im = b.Mul(mag, b.Unary(phase, ir::UnaryFn::kSin));
    y = b.Reshape(ir::Istft(b, re, im, basis, overlap, envelope, n_fft, hop),
                  ir::ShapeOf({k->envelope.size()}));
  } else if (c.op == "rope_gemma4_vision") {
    // Gemma 4's axial rotation as two NEOX rotations of half the head each:
    // x positions over the first half, y over the second (llama.cpp
    // gemma4v.cpp's add_pos).
    const std::uint32_t half = u32("head_dim") / 2;
    const auto theta = static_cast<float>(num("theta"));
    const ir::TensorId x = input("x");
    const ir::TensorId first = b.Rope(
        x, input("pos_x"), {},
        ir::RopeParams{.mode = ir::RopeMode::kNeox, .dims = half, .offset = 0, .base = theta});
    y = b.Rope(
        first, input("pos_y"), {},
        ir::RopeParams{.mode = ir::RopeMode::kNeox, .dims = half, .offset = half, .base = theta});
  } else if (c.op == "rope_qwen3_vl_vision") {
    // Qwen3-VL's: GGML's vision rotation, pairs (i, i + D / 2), sections of
    // D / 4 pairs reading h then w (llama.cpp qwen3vl.cpp's rope_multi).
    const std::uint32_t d = u32("head_dim");
    const auto& h = c.inputs.at("pos_h").ints;
    const auto& w = c.inputs.at("pos_w").ints;
    std::vector<std::int64_t> planes(4 * h.size(), 0);
    for (std::size_t i = 0; i < h.size(); ++i) {
      planes[i] = h[i];
      planes[h.size() + i] = w[i];
    }
    const ir::TensorId pos =
        b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({planes.size()})), "pos");
    built.ints.emplace_back(pos, std::move(planes));
    ir::RopeParams p{
        .mode = ir::RopeMode::kVision, .dims = d / 2, .base = static_cast<float>(num("theta"))};
    p.sections = {d / 4, d / 4, 0, 0};
    y = b.Rope(input("q"), pos, {}, p);
  } else {
    return std::unexpected("an unknown case op " + c.op);
  }
  b.Output(y);
  auto g = std::move(b).Finish();
  if (!g) return std::unexpected(c.name + ": " + g.error().detail);
  const ir::TensorId out = g->outputs()[0];
  return BuiltCase{.graph = std::move(*g), .out = out, .bind = std::move(built)};
}

}  // namespace llmp::test_media

#endif  // LLMP_TESTS_UNIT_MEDIA_OPS_CASES_H_
