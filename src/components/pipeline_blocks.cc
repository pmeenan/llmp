// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pipeline component definitions over the graph IR (D-107):
// - head.embedding (v1): output row gathering, optional linear projection,
//   Matryoshka dimension slicing, and L2 normalization (PipelineKind::kEmbedding).
// - head.decision (v1): output row gathering, optional criteria projection
//   with SiLU gating, option scoring logits, and greedy choice (PipelineKind::kDecision).
// - codec.speech (v1): pre-RMSNorm residual speech/audio codec bottleneck
//   projection over the stream (PipelineKind::kSpeech).
// - encoder.vision (v1): pre-RMSNorm GELU-tanh vision feature adapter with
//   residual connection over the stream.
// - encoder.audio (v1): pre-RMSNorm SiLU audio conformer adapter with
//   half-step residual connection over the stream.
// - diffusion.video (v1): pre-RMSNorm SwiGLU spatiotemporal video diffusion
//   block with residual connection over the stream (PipelineKind::kVideo).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"

namespace llmp::components::defs {
namespace {

// ------------------------------------------------------------ head.embedding

constexpr std::array kHeadEmbeddingParams{
    ParamSpec{.name = "gather",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    ParamSpec{.name = "eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 1e-6},
    ParamSpec{.name = "normalize",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    ParamSpec{.name = "dimensions",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0},
    ParamSpec{.name = "project",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
};
constexpr std::array kHeadEmbeddingRoles{WeightRole{.name = "weight"}};

std::expected<std::vector<RoleShape>, std::string> HeadEmbeddingShapes(const Instance& in) {
  std::vector<RoleShape> out;
  if (in.params.Flag("project")) {
    out.push_back(Role(0, {in.stage.width, 0}));
  }
  return out;
}

std::expected<FragmentOut, std::string> HeadEmbeddingEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const bool gather = f.instance.params.Flag("gather");
  if (!gather && f.step.outputs() != f.step.rows()) {
    return std::unexpected(
        "an embedding head of every row in a step whose rows are not all outputs");
  }
  ir::TensorId rows =
      gather && !f.narrowed ? b.GetRows(f.stream, f.step.OutputRows()) : f.stream;
  if (f.instance.params.Flag("project")) {
    rows = b.MatMul(f.Weight(0), rows);
  }
  const ir::TensorDesc rd = Desc(b, rows);
  const auto requested = static_cast<std::uint64_t>(f.instance.params.Int("dimensions"));
  if (requested > rd.ne(0)) {
    return std::unexpected("embedding head dimensions exceed output width");
  }
  const std::uint64_t out_dim = requested != 0 ? requested : rd.ne(0);
  if (out_dim < rd.ne(0)) {
    const format::Shape shape = Shape({out_dim, rd.ne(1)});
    rows = b.Cont(b.View(rows, shape, ViewStrides(rd.nb[0], rd.nb[1], 0, shape), 0));
  }
  if (f.instance.params.Flag("normalize")) {
    const float eps = F32(f.instance.params.Real("eps"));
    const float inv_sqrt_d = F32(1.0 / std::sqrt(static_cast<double>(out_dim)));
    rows = b.Scale(b.RmsNorm(rows, eps), inv_sqrt_d);
  }
  return FragmentOut{.stream = f.stream, .logits = rows};
}

std::expected<void, std::string> HeadEmbeddingReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("embedding head reference: a stream of another shape");
  }
  const bool gather = in.params.Flag("gather");
  std::vector<double> selected;
  std::uint64_t first = 0;
  for (const RefSegment& s : io.segments) {
    if (!gather && s.outputs != s.rows) {
      return std::unexpected("embedding head reference: rows that are not all outputs");
    }
    for (std::uint64_t i = s.rows - s.outputs; i < s.rows; ++i) {
      const auto row = std::span(io.stream).subspan((first + i) * width, width);
      selected.insert(selected.end(), row.begin(), row.end());
    }
    first += s.rows;
  }
  std::uint64_t full_dim = width;
  if (in.params.Flag("project")) {
    std::span<const float> w = io.weights.at(0);
    full_dim = w.size() / width;
    selected = Product(w, width, full_dim, selected);
  }
  const auto requested = static_cast<std::uint64_t>(in.params.Int("dimensions"));
  if (requested > full_dim) {
    return std::unexpected("embedding head reference: dimensions exceed output width");
  }
  const std::uint64_t out_dim = requested != 0 ? requested : full_dim;
  const std::size_t out_rows = selected.size() / full_dim;
  io.logits.assign(out_dim * out_rows, 0.0);
  for (std::size_t r = 0; r < out_rows; ++r) {
    for (std::uint64_t d = 0; d < out_dim; ++d) {
      io.logits[(r * out_dim) + d] = selected[(r * full_dim) + d];
    }
  }
  if (in.params.Flag("normalize")) {
    const std::vector<float> unit(out_dim, 1.0F);
    RmsRows(io.logits, out_dim, F32(in.params.Real("eps")), unit);
    const double inv_sqrt_d = F32(1.0 / std::sqrt(static_cast<double>(out_dim)));
    for (double& v : io.logits) v *= inv_sqrt_d;
  }
  io.features_out.clear();
  io.tokens_out.clear();
  return {};
}

// ------------------------------------------------------------- head.decision

constexpr std::array kHeadDecisionParams{
    ParamSpec{.name = "gather",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    ParamSpec{.name = "criteria",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1 << 16,
              .fallback = 0},
    ParamSpec{.name = "options",
              .type = ParamType::kInt,
              .required = true,
              .least = 1,
              .most = 1 << 20},
    ParamSpec{.name = "scale",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1e6,
              .fallback = 1.0},
};
enum : std::uint16_t { kDecisionWeight, kDecisionCriteria };
constexpr std::array kHeadDecisionRoles{WeightRole{.name = "weight"},
                                        WeightRole{.name = "criteria"}};

std::expected<std::vector<RoleShape>, std::string> HeadDecisionShapes(const Instance& in) {
  const auto criteria = static_cast<std::uint64_t>(in.params.Int("criteria"));
  const auto options = static_cast<std::uint64_t>(in.params.Int("options"));
  const std::uint64_t in_dim = criteria != 0 ? criteria : in.stage.width;
  std::vector<RoleShape> out{Role(kDecisionWeight, {in_dim, options})};
  if (criteria != 0) {
    out.push_back(Role(kDecisionCriteria, {in.stage.width, criteria}));
  }
  return out;
}

std::expected<FragmentOut, std::string> HeadDecisionEmit(Fragment& f) {
  ir::Builder& b = f.b;
  const bool gather = f.instance.params.Flag("gather");
  if (!gather && f.step.outputs() != f.step.rows()) {
    return std::unexpected(
        "a decision head of every row in a step whose rows are not all outputs");
  }
  const ir::TensorId rows =
      gather && !f.narrowed ? b.GetRows(f.stream, f.step.OutputRows()) : f.stream;
  const auto criteria = static_cast<std::uint64_t>(f.instance.params.Int("criteria"));
  ir::TensorId scored_input = rows;
  ir::TensorId features{};
  if (criteria != 0) {
    features = b.Unary(b.MatMul(f.Weight(kDecisionCriteria), rows), ir::UnaryFn::kSilu);
    scored_input = features;
  }
  ir::TensorId logits = b.MatMul(f.Weight(kDecisionWeight), scored_input);
  const float scale = F32(f.instance.params.Real("scale"));
  if (scale != 1.0F) logits = b.Scale(logits, scale);
  FragmentOut out{.stream = f.stream, .logits = logits, .features = features};
  if (f.step.greedy()) {
    out.greedy = b.Argmax(logits, ir::ArgmaxNan::kFirstColumn);
  }
  return out;
}

std::expected<void, std::string> HeadDecisionReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("decision head reference: a stream of another shape");
  }
  const bool gather = in.params.Flag("gather");
  std::vector<double> selected;
  std::uint64_t first = 0;
  for (const RefSegment& s : io.segments) {
    if (!gather && s.outputs != s.rows) {
      return std::unexpected("decision head reference: rows that are not all outputs");
    }
    for (std::uint64_t i = s.rows - s.outputs; i < s.rows; ++i) {
      const auto row = std::span(io.stream).subspan((first + i) * width, width);
      selected.insert(selected.end(), row.begin(), row.end());
    }
    first += s.rows;
  }
  const auto criteria = static_cast<std::uint64_t>(in.params.Int("criteria"));
  const auto options = static_cast<std::uint64_t>(in.params.Int("options"));
  io.features_out.clear();
  std::uint64_t in_dim = width;
  if (criteria != 0) {
    io.features_out = Product(io.weights.at(kDecisionCriteria), width, criteria, selected);
    for (double& v : io.features_out) v = Silu(v);
    selected = io.features_out;
    in_dim = criteria;
  }
  io.logits = Product(io.weights.at(kDecisionWeight), in_dim, options, selected);
  const double scale = F32(in.params.Real("scale"));
  if (scale != 1.0) {
    for (double& l : io.logits) l *= scale;
  }
  io.tokens_out.clear();
  if (io.greedy) {
    for (std::size_t r = 0; r < io.logits.size() / options; ++r) {
      const auto row = std::span(io.logits).subspan(r * options, options);
      std::size_t best = 0;
      for (std::size_t i = 1; i < options; ++i) {
        if (row[i] > row[best]) best = i;
      }
      io.tokens_out.push_back(static_cast<std::int32_t>(best));
    }
  }
  return {};
}

// -------------------------------------------------------------- codec.speech

constexpr std::array kCodecSpeechParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "codebooks", .type = ParamType::kInt, .least = 1, .most = 256},
    ParamSpec{.name = "codebook_dim", .type = ParamType::kInt, .least = 1, .most = 1 << 16},
};
enum : std::uint16_t { kSpeechNorm, kSpeechDown, kSpeechUp };
constexpr std::array kCodecSpeechRoles{
    WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "down"},
    WeightRole{.name = "up"},
};

std::uint64_t SpeechLatentWidth(const Instance& in) {
  return static_cast<std::uint64_t>(in.params.Int("codebooks")) *
         static_cast<std::uint64_t>(in.params.Int("codebook_dim"));
}

std::expected<std::vector<RoleShape>, std::string> CodecSpeechShapes(const Instance& in) {
  const std::uint64_t latent = SpeechLatentWidth(in);
  return std::vector<RoleShape>{Role(kSpeechNorm, {in.stage.width}),
                                Role(kSpeechDown, {in.stage.width, latent}),
                                Role(kSpeechUp, {latent, in.stage.width})};
}

std::expected<FragmentOut, std::string> CodecSpeechEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const float eps = F32(f.instance.params.Real("eps"));
  const ir::TensorId normed = b.Mul(b.RmsNorm(f.stream, eps), NormScale(b, f.Weight(kSpeechNorm)));
  const ir::TensorId codes = b.Unary(b.MatMul(f.Weight(kSpeechDown), normed), ir::UnaryFn::kSilu);
  const ir::TensorId recon = b.MatMul(f.Weight(kSpeechUp), codes);
  return FragmentOut{.stream = b.Add(f.stream, recon)};
}

std::expected<void, std::string> CodecSpeechReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const std::uint64_t latent = SpeechLatentWidth(in);
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("codec.speech reference: a stream of another shape");
  }
  std::vector<double> x = io.stream;
  RmsRows(x, width, F32(in.params.Real("eps")), io.weights.at(kSpeechNorm));
  std::vector<double> codes = Product(io.weights.at(kSpeechDown), width, latent, x);
  for (double& v : codes) v = Silu(v);
  const std::vector<double> recon = Product(io.weights.at(kSpeechUp), latent, width, codes);
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += recon[i];
  return {};
}

// ------------------------------------------------------------ encoder.vision

constexpr std::array kEncoderParams{
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "hidden", .type = ParamType::kInt, .least = 1, .most = 1 << 18},
};
enum : std::uint16_t { kEncNorm, kEncUp, kEncDown };
constexpr std::array kEncoderRoles{
    WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "up"},
    WeightRole{.name = "down"},
};

std::expected<std::vector<RoleShape>, std::string> EncoderShapes(const Instance& in) {
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  return std::vector<RoleShape>{Role(kEncNorm, {in.stage.width}),
                                Role(kEncUp, {in.stage.width, hidden}),
                                Role(kEncDown, {hidden, in.stage.width})};
}

std::expected<FragmentOut, std::string> EncoderVisionEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const float eps = F32(f.instance.params.Real("eps"));
  const ir::TensorId normed = b.Mul(b.RmsNorm(f.stream, eps), NormScale(b, f.Weight(kEncNorm)));
  const ir::TensorId h = b.Unary(b.MatMul(f.Weight(kEncUp), normed), ir::UnaryFn::kGeluTanh);
  const ir::TensorId proj = b.MatMul(f.Weight(kEncDown), h);
  return FragmentOut{.stream = b.Add(f.stream, proj)};
}

std::expected<void, std::string> EncoderVisionReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("encoder.vision reference: a stream of another shape");
  }
  std::vector<double> x = io.stream;
  RmsRows(x, width, F32(in.params.Real("eps")), io.weights.at(kEncNorm));
  std::vector<double> h = Product(io.weights.at(kEncUp), width, hidden, x);
  for (double& v : h) v = GeluTanh(v);
  const std::vector<double> proj = Product(io.weights.at(kEncDown), hidden, width, h);
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += proj[i];
  return {};
}

// ------------------------------------------------------------- encoder.audio

std::expected<FragmentOut, std::string> EncoderAudioEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const float eps = F32(f.instance.params.Real("eps"));
  const ir::TensorId normed = b.Mul(b.RmsNorm(f.stream, eps), NormScale(b, f.Weight(kEncNorm)));
  const ir::TensorId h = b.Unary(b.MatMul(f.Weight(kEncUp), normed), ir::UnaryFn::kSilu);
  const ir::TensorId proj = b.Scale(b.MatMul(f.Weight(kEncDown), h), 0.5F);
  return FragmentOut{.stream = b.Add(f.stream, proj)};
}

std::expected<void, std::string> EncoderAudioReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("encoder.audio reference: a stream of another shape");
  }
  std::vector<double> x = io.stream;
  RmsRows(x, width, F32(in.params.Real("eps")), io.weights.at(kEncNorm));
  std::vector<double> h = Product(io.weights.at(kEncUp), width, hidden, x);
  for (double& v : h) v = Silu(v);
  const std::vector<double> proj = Product(io.weights.at(kEncDown), hidden, width, h);
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += 0.5 * proj[i];
  return {};
}

// ----------------------------------------------------------- diffusion.video

enum : std::uint16_t { kVideoNorm, kVideoGate, kVideoUp, kVideoDown };
constexpr std::array kDiffusionVideoRoles{
    WeightRole{.name = "norm", .encodings = kNormEncodings},
    WeightRole{.name = "gate"},
    WeightRole{.name = "up"},
    WeightRole{.name = "down"},
};

std::expected<std::vector<RoleShape>, std::string> DiffusionVideoShapes(const Instance& in) {
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  return std::vector<RoleShape>{Role(kVideoNorm, {in.stage.width}),
                                Role(kVideoGate, {in.stage.width, hidden}),
                                Role(kVideoUp, {in.stage.width, hidden}),
                                Role(kVideoDown, {hidden, in.stage.width})};
}

std::expected<FragmentOut, std::string> DiffusionVideoEmit(Fragment& f) {
  if (!f.stream_needed) return FragmentOut{.stream = f.stream};
  ir::Builder& b = f.b;
  const float eps = F32(f.instance.params.Real("eps"));
  const ir::TensorId normed = b.Mul(b.RmsNorm(f.stream, eps), NormScale(b, f.Weight(kVideoNorm)));
  const ir::TensorId g = b.Unary(b.MatMul(f.Weight(kVideoGate), normed), ir::UnaryFn::kSilu);
  const ir::TensorId u = b.MatMul(f.Weight(kVideoUp), normed);
  const ir::TensorId proj = b.MatMul(f.Weight(kVideoDown), b.Mul(g, u));
  return FragmentOut{.stream = b.Add(f.stream, proj)};
}

std::expected<void, std::string> DiffusionVideoReference(RefIO& io) {
  const Instance& in = *io.instance;
  const std::uint64_t width = in.stage.width;
  const auto hidden = static_cast<std::uint64_t>(in.params.Int("hidden"));
  if (io.stream.size() != width * io.rows()) {
    return std::unexpected("diffusion.video reference: a stream of another shape");
  }
  std::vector<double> x = io.stream;
  RmsRows(x, width, F32(in.params.Real("eps")), io.weights.at(kVideoNorm));
  std::vector<double> g = Product(io.weights.at(kVideoGate), width, hidden, x);
  const std::vector<double> u = Product(io.weights.at(kVideoUp), width, hidden, x);
  for (std::size_t i = 0; i < g.size(); ++i) g[i] = Silu(g[i]) * u[i];
  const std::vector<double> proj = Product(io.weights.at(kVideoDown), hidden, width, g);
  for (std::size_t i = 0; i < io.stream.size(); ++i) io.stream[i] += proj[i];
  return {};
}

}  // namespace

const ComponentDef& CodecSpeech() {
  static const ComponentDef def{
      .kind = "codec.speech",
      .version = 1,
      .row_local = true,
      .params = kCodecSpeechParams,
      .roles = kCodecSpeechRoles,
      .shapes = CodecSpeechShapes,
      .emit = CodecSpeechEmit,
      .reference = CodecSpeechReference,
  };
  return def;
}

const ComponentDef& DiffusionVideo() {
  static const ComponentDef def{
      .kind = "diffusion.video",
      .version = 1,
      .row_local = true,
      .params = kEncoderParams,
      .roles = kDiffusionVideoRoles,
      .shapes = DiffusionVideoShapes,
      .emit = DiffusionVideoEmit,
      .reference = DiffusionVideoReference,
  };
  return def;
}

const ComponentDef& EncoderAudio() {
  static const ComponentDef def{
      .kind = "encoder.audio",
      .version = 1,
      .row_local = true,
      .params = kEncoderParams,
      .roles = kEncoderRoles,
      .shapes = EncoderShapes,
      .emit = EncoderAudioEmit,
      .reference = EncoderAudioReference,
  };
  return def;
}

const ComponentDef& EncoderVision() {
  static const ComponentDef def{
      .kind = "encoder.vision",
      .version = 1,
      .row_local = true,
      .params = kEncoderParams,
      .roles = kEncoderRoles,
      .shapes = EncoderShapes,
      .emit = EncoderVisionEmit,
      .reference = EncoderVisionReference,
  };
  return def;
}

const ComponentDef& HeadDecision() {
  static const ComponentDef def{
      .kind = "head.decision",
      .version = 1,
      .row_local = true,
      .params = kHeadDecisionParams,
      .roles = kHeadDecisionRoles,
      .shapes = HeadDecisionShapes,
      .emit = HeadDecisionEmit,
      .reference = HeadDecisionReference,
  };
  return def;
}

const ComponentDef& HeadEmbedding() {
  static const ComponentDef def{
      .kind = "head.embedding",
      .version = 1,
      .row_local = true,
      .params = kHeadEmbeddingParams,
      .roles = kHeadEmbeddingRoles,
      .shapes = HeadEmbeddingShapes,
      .emit = HeadEmbeddingEmit,
      .reference = HeadEmbeddingReference,
  };
  return def;
}

}  // namespace llmp::components::defs
