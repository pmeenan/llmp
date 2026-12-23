// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// attention.gdn, version 1: Gated DeltaNet linear attention (Qwen3.8's
// linear layers; llama.cpp's qwen4exp build_layer_attn_linear with the
// gated delta rule, kernels/ggml/qwen38_graph.cc's LinearAttention) inside
// hyper-connections: no norm or residual of its own (its mix and combine
// are hc.mix and hc.combine). From the stream x:
//
//   - the products: q, k and v heads' channels together (qkv), the output
//     gate z, beta and alpha (a value a value head);
//   - a causal depthwise convolution of the qkv rows over the last
//     `conv - 1` rows before them (the convolution state) and SiLU; the
//     convolution state becomes the last `conv - 1` rows;
//   - q and k L2-normalized per head (llama.cpp's build_gdn_l2_norm:
//     rms_norm(x, eps / d) / sqrt(d), which is x / sqrt(Σ x² + eps));
//   - the gated delta rule (ir::kGatedDeltaNet) over the recurrent state,
//     beta = sigmoid(beta), the decay's log g = softplus(alpha + dt_bias) ·
//     A: value head h reads key head h % k_heads where the value heads are
//     tiled (the gdn.value_heads_tiled fold), else the checkpoint's own
//     key-grouped order, key head h / (v_heads / k_heads): q and k are
//     repeated so before the recurrence (an import whose parts cannot be
//     permuted, EXL3's trellis among them, keeps that order). A is stored as
//     -exp(A_log) (the ssm.a_neg_exp fold); explicit a_log instead computes
//     -exp(A_log) in transient F32 storage;
//   - each head's output RMS-normed, times the norm weight and the declared
//     sigmoid(z) or SiLU(z),
//     and the output product.
//
// Its state is fixed: the convolution's history F32 [(conv - 1) ·
// channels] and the recurrent state [d · d · v_heads] in its
// state_encoding (F32, or F16 as ExLlamaV3 keeps it: computed in F32 and
// rounded once a pass, Q35-C8), one cell a request, rewritten whole by
// every step. A speculative verify never
// writes them (Rollback::kCommit): in a verify step its fragment reads the
// state and saves each row's convolution input (the qkv rows), the
// recurrence's q, k and v (its convolution's output, q and k L2-normed),
// gate and beta instead (StepContext::Save), from which
// the commit of the kept rows (BuildCommit) advances both.
//
// The fragment emits what the unfused form records, in GGML's graph order:
// the convolution's history first (its store's), the qkv product, the
// convolution and its store, then the recurrence's inputs and the
// recurrence with its state's store, then the gated output; the
// recurrence's attention and state are the two outputs of one node where
// GGML views one result. Its fusions (llmp.gdn.conv, .history, .step,
// .norm_gate, the gates; a prefill's convolution and recurrence as one
// llmp.gdn.chunk, GDNP2) are the planner's (G3b). Joined owners each run
// their own convolution and recurrence over their rows.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "components/attention_core.h"
#include "components/component.h"
#include "components/defs.h"
#include "components/step.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "model/state_contract.h"

namespace llmp::components::defs {
namespace {

constexpr std::array<std::string_view, 3> kPlacements{"none", "pre", "sandwich"};

constexpr std::array<std::string_view, 2> kOutputGates{"sigmoid", "silu"};

// The recurrent state's stored encoding (an alias's recurrent_state_encoding,
// components/state_encoding.h): every kernel computes in F32 and rounds the
// state once a pass. The first choice ("q16_0") is the default when
// head_dim % 128 == 0 (else "f32").
constexpr std::array<std::string_view, 3> kStateEncodings{"q16_0", "f32", "f16"};

constexpr std::array kParams{
    ParamSpec{.name = "output_gate",
              .type = ParamType::kName,
              .required = false,
              .choices = kOutputGates},
    kNormZeroCentered,
    ParamSpec{
        .name = "placement", .type = ParamType::kName, .required = false, .choices = kPlacements},
    ParamSpec{.name = "eps", .type = ParamType::kReal, .least = 0.0, .most = 1.0},
    ParamSpec{.name = "k_heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    ParamSpec{.name = "v_heads", .type = ParamType::kInt, .least = 1, .most = 1024},
    // A head's key width (and value width when v_head_dim is omitted).
    ParamSpec{.name = "head_dim", .type = ParamType::kInt, .least = 1, .most = 1024},
    // Optional value head width for rectangular state [head_dim, v_head_dim] (0: head_dim).
    ParamSpec{.name = "v_head_dim",
              .type = ParamType::kInt,
              .required = false,
              .least = 0,
              .most = 1024,
              .fallback = 0},
    // Optional L2-norm epsilon for q and k (0: fall back to `eps`).
    // Mistral 5 / NemoChonk GDP uses 1e-6 for q/k L2-norm and norm_eps=1e-5 for o_norm.
    ParamSpec{.name = "l2_norm_eps",
              .type = ParamType::kReal,
              .required = false,
              .least = 0.0,
              .most = 1.0,
              .fallback = 0.0},
    // Number of sequential Householder rank-1 delta updates per token (1: GDN; 3: GDP).
    ParamSpec{.name = "num_householder",
              .type = ParamType::kInt,
              .required = false,
              .least = 1,
              .most = 8,
              .fallback = 1},
    // Output gate ordering: true = RMSNorm(o) * w * gate(z); false = RMSNorm(o * gate(z)) * w.
    ParamSpec{.name = "norm_before_gate",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 1.0},
    // Source logarithmic A: compute -exp(A_log) in transient graph storage.
    ParamSpec{.name = "a_log",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // Separate q/k/v projections and q_conv/k_conv/v_conv weights (Mistral 5 GDP).
    ParamSpec{.name = "split_qkv",
              .type = ParamType::kBool,
              .required = false,
              .least = 0,
              .most = 1,
              .fallback = 0.0},
    // The convolution's kernel.
    ParamSpec{.name = "conv", .type = ParamType::kInt, .least = 2, .most = 64},
    ParamSpec{.name = "state_encoding",
              .type = ParamType::kName,
              .required = false,
              .choices = kStateEncodings},
};

enum : std::uint16_t {
  kQkv,
  kGate,
  kBeta,
  kAlpha,
  kDtBias,
  kA,
  kConv,
  kNorm,
  kOutput,
  kInputNorm,
  kPostNorm,
  kQ,
  kK,
  kV,
  kQConv,
  kKConv,
  kVConv,
};
// The checkpoint convention groups value heads by key head; the
// gdn.value_heads_tiled fold tiles them, which the importer applies where it
// can permute every part (else the stage keeps the grouped order, which the
// component runs too). Each role's head permutation: the
// fused q, k, v rows (and the convolution's channels) keep q's and k's two
// blocks of key heads in place; per-head scalars move one element a head.
constexpr ImportTransform Tiled(HeadAxis axis, bool head_width, std::uint8_t leading = 0) {
  return {.head_axis = axis, .head_width = head_width, .leading_key_heads = leading};
}
// A converter's [channels, 1, kernel] convolution: the unit axis dropped.
constexpr ImportTransform TiledConv() {
  ImportTransform t = Tiled(HeadAxis::kRows, true, 2);
  t.squeeze_rank = 3;
  t.squeeze_axes = 0b011;
  return t;
}
constexpr std::string_view kTiled = "gdn.value_heads_tiled";
constexpr std::array kRoles{
    WeightRole{.name = "qkv",
               .ordering_fold = kTiled,
               .import_transform = Tiled(HeadAxis::kRows, true, 2)},
    WeightRole{
        .name = "gate", .ordering_fold = kTiled, .import_transform = Tiled(HeadAxis::kRows, true)},
    WeightRole{
        .name = "beta", .ordering_fold = kTiled, .import_transform = Tiled(HeadAxis::kRows, false)},
    WeightRole{.name = "alpha",
               .ordering_fold = kTiled,
               .import_transform = Tiled(HeadAxis::kRows, false)},
    WeightRole{.name = "dt_bias",
               .encodings = kNormEncodings,
               .f32_read = true,
               .ordering_fold = kTiled,
               .import_transform = Tiled(HeadAxis::kColumns, false)},
    WeightRole{.name = "a",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kLogDecay,
               .ordering_fold = kTiled,
               .import_transform = Tiled(HeadAxis::kColumns, false)},
    WeightRole{.name = "conv",
               .encodings = kNormEncodings,
               .f32_read = true,
               .ordering_fold = kTiled,
               .import_transform = TiledConv()},
    WeightRole{.name = "norm", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "output",
               .ordering_fold = kTiled,
               .import_transform = Tiled(HeadAxis::kColumns, true)},
    WeightRole{.name = "input_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "post_norm",
               .encodings = kNormEncodings,
               .f32_read = true,
               .derived = kZeroCenteredNorm},
    WeightRole{.name = "q"},
    WeightRole{.name = "k"},
    WeightRole{.name = "v"},
    WeightRole{.name = "q_conv", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "k_conv", .encodings = kNormEncodings, .f32_read = true},
    WeightRole{.name = "v_conv", .encodings = kNormEncodings, .f32_read = true},
};

struct Dims {
  std::uint64_t width, hk, hv, d, dv, hh, conv;
  float eps, l2_norm_eps;
  bool norm_before_gate;
  bool split_qkv;
  std::string_view placement;
  format::Encoding state;  // the recurrent state's stored encoding (F32, F16, or Q16_0)
  std::uint64_t state_cell_bytes() const {
    if (state == format::Encoding::kQ16_0) return (d * dv * hv / 128) * 260;
    return d * dv * hv * (state == format::Encoding::kF16 ? 2 : 4);
  }
  std::uint64_t qk_channels() const { return hk * d; }
  std::uint64_t k_hh_channels() const { return hk * hh * d; }
  std::uint64_t v_hh_channels() const { return hv * hh * dv; }
  std::uint64_t beta_width() const { return hv * hh; }
  std::uint64_t channels() const { return qk_channels() + k_hh_channels() + v_hh_channels(); }
  bool is_standard() const { return hh == 1 && dv == d; }
};
Dims DimsOf(const Instance& in) {
  const Params& p = in.params;
  const std::uint64_t d = static_cast<std::uint64_t>(p.Int("head_dim"));
  const std::uint64_t raw_dv = static_cast<std::uint64_t>(p.Int("v_head_dim"));
  const std::uint64_t dv = raw_dv > 0 ? raw_dv : d;
  const std::uint64_t hh = static_cast<std::uint64_t>(p.Int("num_householder"));
  const bool explicit_enc = p.Given("state_encoding");
  const std::string_view enc = p.Name("state_encoding");
  format::Encoding state = format::Encoding::kF32;
  if (!explicit_enc) {
    state =
        (d % 128 == 0 && dv == d && hh == 1) ? format::Encoding::kQ16_0 : format::Encoding::kF32;
  } else if (enc == "f16") {
    state = format::Encoding::kF16;
  } else if (enc == "q16_0") {
    state = format::Encoding::kQ16_0;
  }
  return {.width = in.stage.width,
          .hk = static_cast<std::uint64_t>(p.Int("k_heads")),
          .hv = static_cast<std::uint64_t>(p.Int("v_heads")),
          .d = d,
          .dv = dv,
          .hh = hh,
          .conv = static_cast<std::uint64_t>(p.Int("conv")),
          .eps = F32(p.Real("eps")),
          .l2_norm_eps = F32(p.Real("l2_norm_eps") > 0.0 ? p.Real("l2_norm_eps") : p.Real("eps")),
          .norm_before_gate = p.Flag("norm_before_gate"),
          .split_qkv = p.Flag("split_qkv"),
          .placement = p.Name("placement"),
          .state = state};
}

bool Folded(const Instance& in, std::string_view fold) {
  return std::ranges::find(in.stage.folds, fold) != in.stage.folds.end();
}

// Value heads in the checkpoint's key-grouped order (no gdn.value_heads_tiled
// fold) with more value heads than key heads.
bool Grouped(const Instance& in, const Dims& d) { return d.hv != d.hk && !Folded(in, kTiled); }

// The recurrence's q or k [d, k_heads, n] for value heads in key-grouped
// order: each key head repeated v_heads / k_heads times in place
// ([d, v_heads, n]), so value head h reads key head h / (v_heads / k_heads).
// Packed by the copy that reshapes it: a fused convolution (llmp.gdn.conv)
// leaves q and k strided views of its output.
ir::TensorId GroupedKeys(ir::Builder& b, ir::TensorId t, const Dims& d, std::uint64_t n) {
  const ir::TensorId one = b.Cont(t, Shape({d.d, 1, d.hk, n}));
  return b.Reshape(b.Repeat(one, Shape({d.d, d.hv / d.hk, d.hk, n})), Shape({d.d, d.hv, n, 1}));
}

// The recurrent state as the recurrence reads it, F32 [d, d, v_heads, 1]: an
// F16 state widened by a conversion (which llmp.gdn.step and its owner
// cohort take into their loads; components/gdn.cc's state contract). The
// recurrence's new state is stored back by its cache store, rounded to the
// state's encoding once a pass.
ir::TensorId Widened(ir::Builder& b, ir::TensorId state, const Dims& d) {
  const ir::TensorId shaped = b.Reshape(state, Shape({d.d, d.dv, d.hv, 1}));
  return d.state == format::Encoding::kF32 ? shaped : b.Convert(shaped, format::Encoding::kF32);
}

// Runs the Householder-`hh` gated delta recurrence per token in strictly FP32:
// decay `exp(g)` is applied ONCE per token before `hh` sequential rank-1
// delta updates (updates `1..hh-1` use zero log-decay so `exp(0) == 1`).
ir::Outputs EmitHouseholderRecurrence(ir::Builder& b, ir::TensorId conv, ir::TensorId q_norm,
                                      ir::TensorId k_all_norm, ir::TensorId gate,
                                      ir::TensorId beta_hh, ir::TensorId state, const Dims& d,
                                      std::uint64_t n, bool grouped,
                                      ir::TensorId packed_conv = ir::TensorId{}) {
  const std::uint64_t ch = d.channels();
  const std::uint64_t v_off = d.qk_channels() + d.k_hh_channels();
  const ir::TensorDesc qd0 = Desc(b, q_norm);
  const std::uint64_t el = qd0.nb[0];
  if (d.state == format::Encoding::kF32 && (d.d * d.dv * 4ULL) <= ir::kGdpRecurrenceMaxSmemBytes) {
    ir::TensorId conv_in = packed_conv;
    if (!conv_in.valid()) {
      const ir::TensorId q_rows = b.Reshape(q_norm, Shape({d.qk_channels(), n}));
      const ir::TensorId k_rows = b.Reshape(k_all_norm, Shape({d.k_hh_channels(), n}));
      const ir::TensorId both = b.Concat(q_rows, k_rows, 0);
      const format::Shape v_shape = Shape({d.v_hh_channels(), n});
      const ir::TensorId v_rows =
          b.Cont(b.View(conv, v_shape, ViewStrides(el, ch * el, 0, v_shape), v_off * el));
      conv_in = b.Concat(both, v_rows, 0);
    }
    const ir::TensorId packed =
        b.Fused(ir::FusedKind::kGdpRecurrenceF32, std::array{conv_in, gate, beta_hh, state},
                ir::GdpRecurrenceParams{.k_heads = static_cast<std::uint32_t>(d.hk),
                                        .v_heads = static_cast<std::uint32_t>(d.hv),
                                        .k_head_dim = static_cast<std::uint32_t>(d.d),
                                        .v_head_dim = static_cast<std::uint32_t>(d.dv),
                                        .householder = static_cast<std::uint32_t>(d.hh),
                                        .grouped = grouped ? 1U : 0U})[0];
    const std::uint64_t attn_elems = d.dv * d.hv * n;
    const ir::TensorId attn_out = b.View(packed, Shape({d.dv, d.hv, n, 1}),
                                         {4, d.dv * 4, d.dv * d.hv * 4, attn_elems * 4}, 0);
    const ir::TensorId next_state =
        b.View(packed, Shape({d.d, d.dv, d.hv, 1}),
               {4, d.d * 4, d.d * d.dv * 4, d.d * d.dv * d.hv * 4}, attn_elems * 4);
    return {.ids = {attn_out, next_state}, .n = 2};
  }
  const ir::TensorId zero_g = b.Fill(Shape({1, d.hv, 1, 1}), 0.0F, format::Encoding::kF32);
  ir::TensorId cur = state;
  std::vector<ir::TensorId> outs;
  outs.reserve(n);
  for (std::uint64_t t = 0; t < n; ++t) {
    const ir::TensorDesc qd = Desc(b, q_norm);
    const ir::TensorId qt = b.Cont(b.View(q_norm, Shape({d.d, d.hk, 1, 1}), qd.nb, t * qd.nb[2]));
    const ir::TensorId q_rep = grouped ? GroupedKeys(b, qt, d, 1) : qt;
    const ir::TensorDesc gd = Desc(b, gate);
    const ir::TensorId gt = b.Cont(b.View(gate, Shape({1, d.hv, 1, 1}), gd.nb, t * gd.nb[2]));
    ir::TensorId step_out{};
    for (std::uint64_t u = 0; u < d.hh; ++u) {
      const format::Shape k_shape = Shape({d.d, d.hk, 1, 1});
      const ir::TensorId ku =
          b.Cont(b.View(k_all_norm, k_shape,
                        {el, d.hh * d.d * el, d.k_hh_channels() * el, d.k_hh_channels() * n * el},
                        ((t * d.k_hh_channels()) + (u * d.d)) * el));
      const ir::TensorId k_rep = grouped ? GroupedKeys(b, ku, d, 1) : ku;
      const format::Shape v_shape = Shape({d.dv, d.hv, 1, 1});
      const ir::TensorId vu =
          b.Cont(b.View(conv, v_shape, {el, d.hh * d.dv * el, ch * el, ch * n * el},
                        ((t * ch) + v_off + (u * d.dv)) * el));
      const format::Shape b_shape = Shape({1, d.hv, 1, 1});
      const ir::TensorId bu = b.Cont(b.View(
          beta_hh, b_shape, {d.hh * el, d.hh * el, d.beta_width() * el, d.beta_width() * n * el},
          ((t * d.beta_width()) + u) * el));
      const ir::Outputs ran = b.GatedDeltaNet(q_rep, k_rep, vu, u == 0 ? gt : zero_g, bu, cur);
      cur = ran[1];
      step_out = ran[0];
    }
    outs.push_back(step_out);
  }
  // Balanced binary concat tree (avoids O(n^2) left-folded Concat chain).
  while (outs.size() > 1) {
    std::vector<ir::TensorId> next;
    next.reserve((outs.size() + 1) / 2);
    for (std::size_t i = 0; i < outs.size(); i += 2) {
      next.push_back(i + 1 < outs.size() ? b.Concat(outs[i], outs[i + 1], 2) : outs[i]);
    }
    outs = std::move(next);
  }
  return {.ids = {outs.front(), cur}, .n = 2};
}

std::expected<std::vector<RoleShape>, std::string> Shapes(const Instance& in) {
  const Dims d = DimsOf(in);
  if (d.hv % d.hk != 0) return std::unexpected("v_heads are not a multiple of k_heads");
  if (d.state == format::Encoding::kQ16_0 && (d.d % 128 != 0 || !d.is_standard())) {
    return std::unexpected(
        "q16_0 state_encoding requires head_dim divisible by 128, v_head_dim == head_dim, and "
        "num_householder == 1");
  }
  if (!d.is_standard() && d.state != format::Encoding::kF32) {
    return std::unexpected("rectangular or Householder-N attention.gdn requires f32 state");
  }
  if (in.params.Flag("a_log") == Folded(in, "ssm.a_neg_exp"))
    return std::unexpected("logarithmic A and the ssm.a_neg_exp fold must be exclusive");
  if (d.placement == "none") {
    if (in.params.Flag("norm_zero_centered")) {
      return std::unexpected(
          "attention.gdn does not support norm_zero_centered when placement is none");
    }
  } else {
    if (NormOffsetContradictsFold(in)) {
      return std::unexpected("zero-centered norms contradict the norm.plus_one fold");
    }
    if (d.eps <= 0.0F) {
      return std::unexpected("placement requires eps > 0");
    }
  }
  const std::uint64_t w = d.width;
  std::vector<RoleShape> out;
  if (d.split_qkv) {
    out.push_back(Role(kQ, {w, d.qk_channels()}));
    out.push_back(Role(kK, {w, d.k_hh_channels()}));
    out.push_back(Role(kV, {w, d.v_hh_channels()}));
    out.push_back(Role(kQConv, {d.conv, d.qk_channels()}));
    out.push_back(Role(kKConv, {d.conv, d.k_hh_channels()}));
    out.push_back(Role(kVConv, {d.conv, d.v_hh_channels()}));
  } else {
    out.push_back(Role(kQkv, {w, d.channels()}));
    out.push_back(Role(kConv, {d.conv, d.channels()}));
  }
  out.push_back(Role(kGate, {w, d.hv * d.dv}));
  out.push_back(Role(kBeta, {w, d.beta_width()}));
  out.push_back(Role(kAlpha, {w, d.hv}));
  out.push_back(Role(kDtBias, {d.hv}));
  out.push_back(Role(kA, {d.hv}));
  out.push_back(Role(kNorm, {d.is_standard() ? d.d : (d.hv * d.dv)}));
  out.push_back(Role(kOutput, {d.hv * d.dv, w}));
  if (d.placement == "pre" || d.placement == "sandwich") {
    out.push_back(Role(kInputNorm, {w}));
  }
  if (d.placement == "sandwich") {
    out.push_back(Role(kPostNorm, {w}));
  }
  return out;
}

model::StateTensorContract Fixed(std::string name, model::StateKind kind, std::uint64_t bytes,
                                 format::Encoding encoding = format::Encoding::kF32) {
  return {.name = std::move(name),
          .kind = kind,
          .encoding = encoding,
          .cell_bytes = bytes,
          .cells = model::CellRule::kFixed,
          .fixed_cells = 1,
          .rollback = model::Rollback::kCommit};
}

model::StateContract State(const Instance& in) {
  const Dims d = DimsOf(in);
  return {
      .tensors = {Fixed("conv", model::StateKind::kConvolution, (d.conv - 1) * d.channels() * 4),
                  Fixed("recurrent", model::StateKind::kRecurrent, d.state_cell_bytes(), d.state)}};
}

// By heads: the gate/beta/alpha products' value-head columns, their
// per-head parameters and the output product's rows are split; the partial
// sums reduce after the output product. The fused qkv product, its
// convolution channels and the key heads are replicated on every device (q
// and k arrive whole), and each device keeps its value heads' recurrent
// state. It fits when the key-head count and the state's value heads divide
// by the ways.
constexpr std::array kHeadRoles{
    RoleSplit{.role = kQkv, .dim = 0xFF},      RoleSplit{.role = kGate, .dim = 1},
    RoleSplit{.role = kBeta, .dim = 1},        RoleSplit{.role = kAlpha, .dim = 1},
    RoleSplit{.role = kDtBias, .dim = 0},      RoleSplit{.role = kA, .dim = 0},
    RoleSplit{.role = kConv, .dim = 0xFF},     RoleSplit{.role = kNorm, .dim = 0xFF},
    RoleSplit{.role = kOutput, .dim = 0},      RoleSplit{.role = kInputNorm, .dim = 0xFF},
    RoleSplit{.role = kPostNorm, .dim = 0xFF}, RoleSplit{.role = kQ, .dim = 0xFF},
    RoleSplit{.role = kK, .dim = 0xFF},        RoleSplit{.role = kV, .dim = 0xFF},
    RoleSplit{.role = kQConv, .dim = 0xFF},    RoleSplit{.role = kKConv, .dim = 0xFF},
    RoleSplit{.role = kVConv, .dim = 0xFF},
};
constexpr std::uint32_t kState = 1;
constexpr std::array kHeadState{StateSplit{.tensor = kState, .dim = 2}};
std::uint32_t KeyHeadUnits(const Instance& in) {
  return static_cast<std::uint32_t>(in.params.Int("k_heads"));
}
std::uint64_t StreamBytes(const SplitStep& s) { return s.instance->stage.width * s.rows * 4; }
constexpr std::array kSplits{SplitOption{.kind = SplitKind::kHeads,
                                         .collective = ir::Op::kAllReduce,
                                         .units = KeyHeadUnits,
                                         .bytes_per_step = StreamBytes,
                                         .weights = kHeadRoles,
                                         .state = kHeadState}};

std::expected<FragmentOut, std::string> Emit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  F32Parameters<kRoles.size()> parameters(f);
  const auto w = [&](std::uint16_t role) {
    if (role == kInputNorm || role == kPostNorm) return parameters.Norm(role);
    if (role == kQConv || role == kKConv || role == kVConv) return parameters.Get(role);
    return role >= kDtBias && role <= kNorm
               ? parameters.Get(role, role == kA && in.params.Flag("a_log"))
               : f.Weight(role);
  };
  const ir::TensorId x = f.stream;
  // Emit alpha/beta weight leaves before input_norm so RmsNormPrepareFp8 can
  // fuse input_norm + FP8 prepare + alpha/beta without ordering hazards.
  const ir::TensorId w_alpha = w(kAlpha);
  const ir::TensorId w_beta = w(kBeta);
  const ir::TensorId in_stream = (d.placement == "pre" || d.placement == "sandwich")
                                     ? b.Mul(b.RmsNorm(x, d.eps), parameters.Norm(kInputNorm))
                                     : x;
  const std::uint64_t rows = f.step.rows();
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const auto segments = f.step.segments();
  const bool verify = f.step.phase() == planner::Phase::kVerify;
  const bool one = segments.size() == 1;
  // A segment's rows of a [.., rows, ..] tensor along `dim` (1 or 2): the
  // tensor itself for a lone segment.
  const auto rows_of = [&](ir::TensorId t, std::size_t s, std::size_t dim) {
    if (one) return t;
    const ir::TensorDesc td = Desc(b, t);
    format::Shape shape = td.shape();
    shape.ne.at(dim) = segments[s].rows;
    // The rows' own strides past `dim`: a packed view of a packed tensor.
    auto nb = td.nb;
    for (std::size_t d = dim + 1; d < nb.size(); ++d) nb.at(d) = nb.at(d - 1) * shape.ne.at(d - 1);
    return b.View(t, shape, nb, segments[s].first_row * td.nb.at(dim));
  };
  // The histories first (the convolution's stores read them first).
  std::vector<ir::TensorId> history(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    history[s] = b.Reshape(f.State(s, 0), Shape({hist, ch, 1}));
    b.SetJoined();
  }
  const ir::TensorId alpha_raw = b.MatMul(w_alpha, in_stream);
  const ir::TensorId beta_raw = b.MatMul(w_beta, in_stream);
  ir::TensorId q_raw{};
  ir::TensorId k_raw{};
  ir::TensorId v_raw{};
  ir::TensorId qkv_single{};
  if (d.split_qkv) {
    q_raw = b.MatMul(w(kQ), in_stream);
    k_raw = b.MatMul(w(kK), in_stream);
    v_raw = b.MatMul(w(kV), in_stream);
  } else {
    qkv_single = b.MatMul(w(kQkv), in_stream);
  }
  const ir::TensorId z_raw = f.stream_needed ? b.MatMul(w(kGate), in_stream) : ir::TensorId{};
  const ir::TensorId qkv_raw =
      d.split_qkv ? b.Concat(b.Concat(q_raw, k_raw, 0), v_raw, 0) : qkv_single;
  const ir::TensorId conv_w =
      d.split_qkv ? b.Concat(b.Concat(w(kQConv), w(kKConv), 1), w(kVConv), 1) : w(kConv);
  const ir::TensorId qkv = b.Reshape(qkv_raw, Shape({ch, rows, 1}));
  // Each owner's convolution input: its history, then its rows transposed
  // into packed rows; the new history its last `hist` columns.
  std::vector<ir::TensorId> inputs(segments.size());
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    if (seg_verify) {
      f.step.Save(in, "qkv", b.Reshape(rows_of(qkv, s, 1), Shape({ch, segments[s].rows})),
                  static_cast<std::uint8_t>(s));
    }
    const ir::TensorId cols = b.Cont(b.Transpose(rows_of(qkv, s, 1)));
    inputs[s] = b.Concat(history[s], cols, 0);
    if (!seg_verify) {
      const ir::TensorDesc it = Desc(b, inputs[s]);
      const ir::TensorId tail =
          b.View(inputs[s], Shape({hist, ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
                 (it.ne(0) - hist) * it.nb[0]);
      const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * ch, 1}));
      b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    }
    b.SetJoined();
  }
  // The recurrence's inputs, its run and its state's store, per owner; the
  // gates' products are joined (made at the first owner's). When several owners
  // share a wave with at least one multi-row segment (prefill or mixed), emit
  // each owner's gated output norm right after its recurrence so gdn_chunk_gate
  // and gdn_chunk_bf16_out fire per owner, then join the 2-D [d*hv, n] outputs
  // along dim 1 (fusable into one llmp.concat_rows pass). All-1-row decode
  // waves keep the dim-2 concat before the norm so gdn_owners fuses the cohort.
  // All-1-row decode waves and equal-small-row verify waves keep the dim-2
  // concat before the norm so gdn_owners fuses the cohort into one launch.
  const bool all_verify_equal_small =
      !one && segments.front().rows >= 1 && segments.front().rows <= 16 &&
      std::ranges::all_of(segments, [&](const SegmentRows& seg) {
        return (verify || seg.origin_phase == planner::Phase::kVerify) &&
               seg.rows == segments.front().rows;
      });
  const bool per_owner_gate =
      f.stream_needed && !one && !all_verify_equal_small &&
      std::ranges::any_of(segments, [](const SegmentRows& seg) { return seg.rows > 1; });
  const ir::UnaryFn gate_fn =
      in.params.Name("output_gate") == "silu" ? ir::UnaryFn::kSilu : ir::UnaryFn::kSigmoid;
  ir::TensorId gate{};
  ir::TensorId beta{};
  ir::TensorId z{};
  std::vector<ir::TensorId> outputs;
  for (std::size_t s = 0; s < segments.size(); ++s) {
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId conv = b.Unary(b.SsmConv(inputs[s], conv_w), ir::UnaryFn::kSilu);
    const std::uint64_t n = segments[s].rows;
    const std::uint64_t el = 4;
    const auto head = [&](std::uint64_t heads, std::uint64_t first) {
      const format::Shape shape = Shape({d.d, heads, n, 1});
      return b.View(conv, shape, {el, d.d * el, ch * el, ch * n * el}, first * el);
    };
    const auto l2 = [&](ir::TensorId t) {
      const auto dims = static_cast<float>(d.d);
      return b.Scale(b.RmsNorm(b.Cont(t), d.l2_norm_eps / dims), 1.0F / std::sqrt(dims));
    };
    const ir::TensorId q = l2(head(d.hk, 0));
    const ir::TensorId k =
        d.is_standard() ? l2(head(d.hk, d.hk * d.d)) : l2(head(d.hk * d.hh, d.hk * d.d));
    const ir::TensorId v = d.is_standard() ? head(d.hv, 2 * d.hk * d.d) : ir::TensorId{};
    const bool grouped = Grouped(in, d);
    const bool seg_verify = verify || segments[s].origin_phase == planner::Phase::kVerify;
    ir::TensorId packed_conv{};
    if (seg_verify) {
      // The recurrence's inputs, q and k normed, as one row a token [ch, n]
      // strictly in FP32 (ReplaySSM `all_rep_k` must never be BF16-rounded).
      const std::uint64_t qk = d.qk_channels();
      const std::uint64_t k_all = d.k_hh_channels();
      const ir::TensorId q_rows = b.Reshape(q, Shape({qk, n}));
      const ir::TensorId k_rows = b.Reshape(k, Shape({k_all, n}));
      const ir::TensorId both = b.Concat(q_rows, k_rows, 0);
      const std::uint64_t v_total = d.v_hh_channels();
      const format::Shape v_shape = Shape({v_total, n});
      const ir::TensorId v_view =
          b.View(conv, v_shape, ViewStrides(el, ch * el, 0, v_shape), (qk + k_all) * el);
      const ir::TensorId v_rows = b.Cont(v_view);
      packed_conv = b.Concat(both, v_rows, 0);
      f.step.Save(in, "conv", packed_conv, static_cast<std::uint8_t>(s));
    }
    b.SetJoined();
    if (!gate.valid()) {
      const ir::TensorId alpha = b.Reshape(alpha_raw, Shape({d.hv, rows, 1}));
      gate = b.Mul(b.Unary(b.Add(alpha, w(kDtBias)), ir::UnaryFn::kSoftplus), w(kA));
      gate = b.Reshape(gate, Shape({1, d.hv, rows, 1}));
      beta =
          b.Unary(b.Reshape(beta_raw, Shape({1, d.beta_width(), rows, 1})), ir::UnaryFn::kSigmoid);
      if (per_owner_gate) {
        z = b.Reshape(z_raw, Shape({d.dv, d.hv, rows, 1}));
      }
    }
    b.SetOwner(static_cast<std::uint8_t>(s));
    if (seg_verify) {
      const std::uint64_t kept = segments[s].rows;
      f.step.Save(in, "gate", b.Reshape(rows_of(gate, s, 2), Shape({d.hv, kept})),
                  static_cast<std::uint8_t>(s));
      f.step.Save(in, "beta", b.Reshape(rows_of(beta, s, 2), Shape({d.beta_width(), kept})),
                  static_cast<std::uint8_t>(s));
    }
    const ir::TensorId state = Widened(b, f.State(s, 1), d);
    const ir::Outputs ran =
        d.is_standard()
            ? b.GatedDeltaNet(grouped ? GroupedKeys(b, q, d, n) : q,
                              grouped ? GroupedKeys(b, k, d, n) : k, v, rows_of(gate, s, 2),
                              rows_of(beta, s, 2), state)
            : EmitHouseholderRecurrence(b, conv, q, k, rows_of(gate, s, 2), rows_of(beta, s, 2),
                                        state, d, n, grouped, packed_conv);
    const bool tag_post_scan = one && f.stream_needed && !seg_verify;
    const std::uint8_t prev_branch = b.branch();
    if (!seg_verify) {
      if (tag_post_scan) b.SetBranch(2);
      const ir::TensorId recurrent = b.Reshape(ran[1], Shape({d.d * d.dv * d.hv, 1}));
      b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    }
    if (tag_post_scan) b.SetBranch(1);
    if (per_owner_gate) {
      const ir::TensorId norm_w =
          d.is_standard() ? w(kNorm) : b.Reshape(w(kNorm), Shape({d.dv, d.hv, 1, 1}));
      ir::TensorId gated{};
      if (d.norm_before_gate) {
        const ir::TensorId normed = b.Mul(b.RmsNorm(ran[0], d.eps), norm_w);
        gated = b.Mul(normed, b.Unary(rows_of(z, s, 2), gate_fn));
      } else {
        const ir::TensorId pre = b.Mul(ran[0], b.Unary(rows_of(z, s, 2), gate_fn));
        gated = b.Mul(b.RmsNorm(pre, d.eps), norm_w);
      }
      outputs.push_back(b.Reshape(gated, Shape({d.dv * d.hv, n})));
    } else {
      outputs.push_back(ran[0]);
    }
    b.SetJoined();
    if (!tag_post_scan) b.SetBranch(prev_branch);
  }
  if (!f.stream_needed) return FragmentOut{.stream = x};
  const bool tagged_out = one && !verify && segments[0].origin_phase != planner::Phase::kVerify;
  ir::TensorId projected{};
  if (per_owner_gate) {
    projected = b.MatMul(w(kOutput), JoinSegmentOutputs(b, outputs));
  } else {
    ir::TensorId out = outputs.front();
    for (std::size_t s = 1; s < outputs.size(); ++s) out = b.Concat(out, outputs[s], 2);
    // The gated norm: each head's RMS norm times the weight and its declared gate.
    // Standard GDN shares `[d]` across heads; rectangular/Householder GDP uses
    // per-head `[hv * dv]` (verified on NemoChonk `o_norm.weight` [1536]).
    const ir::TensorId norm_w =
        d.is_standard() ? w(kNorm) : b.Reshape(w(kNorm), Shape({d.dv, d.hv, 1, 1}));
    z = b.Reshape(z_raw, Shape({d.dv, d.hv, rows, 1}));
    ir::TensorId gated{};
    if (d.norm_before_gate) {
      const ir::TensorId normed = b.Mul(b.RmsNorm(out, d.eps), norm_w);
      gated = b.Mul(normed, b.Unary(z, gate_fn));
    } else {
      const ir::TensorId pre = b.Mul(out, b.Unary(z, gate_fn));
      gated = b.Mul(b.RmsNorm(pre, d.eps), norm_w);
    }
    projected = b.MatMul(w(kOutput), b.Reshape(gated, Shape({d.dv * d.hv, rows})));
  }
  if (tagged_out) b.SetBranch(0);
  if (d.placement == "sandwich") {
    projected = b.Mul(b.RmsNorm(projected, d.eps), parameters.Norm(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    projected = b.Add(projected, x);
  }
  return FragmentOut{.stream = projected};
}

// The commit of a verify's kept rows: from each owner's saves of them, its
// convolution history (the old history, then the kept rows' qkv) and its
// recurrence over the kept rows' saved q, k and v, gate and beta.
std::expected<void, std::string> Commit(Fragment& f) {
  ir::Builder& b = f.b;
  const Instance& in = f.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const auto segments = f.step.segments();
  const bool runtime_keep =
      d.is_standard() && f.step.row_invariant() && !segments.empty() && d.d == 128 && hist == 3 &&
      std::ranges::all_of(segments, [&](const SegmentRows& seg) {
        return seg.rows == segments.front().rows && seg.rows > 0 && seg.rows <= 16;
      });
  if (runtime_keep) {
    const auto max_rows = static_cast<std::uint32_t>(segments.front().rows);
    const ir::TensorId pos = f.step.Positions();
    const bool grouped = Grouped(in, d);
    const std::size_t total = segments.size();
    b.SetJoined();
    for (std::size_t first = 0; first < total; first += ir::kGdnOwnersCommitHistMax) {
      const auto count = static_cast<std::uint32_t>(
          std::min<std::size_t>(ir::kGdnOwnersCommitHistMax, total - first));
      std::array<ir::TensorId, 1 + (2 * ir::kGdnOwnersCommitHistMax)> srcs{};
      srcs[0] = pos;
      for (std::uint32_t o = 0; o < count; ++o) {
        const std::size_t s = first + o;
        srcs[1 + (2 * o)] = f.State(s, 0);
        srcs[2 + (2 * o)] = f.step.Saved(in, "qkv", s, ch);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitHist,
              std::span(srcs).first(1 + (2 * std::size_t{count})),
              ir::GdnOwnersCommitHistParams{.owners = count,
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .taps = static_cast<std::uint32_t>(hist)});
    }
    for (std::size_t first = 0; first < total; first += ir::kGdnOwnersCommitStepMax) {
      const auto count = static_cast<std::uint32_t>(
          std::min<std::size_t>(ir::kGdnOwnersCommitStepMax, total - first));
      std::array<ir::TensorId, 1 + (4 * ir::kGdnOwnersCommitStepMax)> srcs{};
      srcs[0] = pos;
      for (std::uint32_t o = 0; o < count; ++o) {
        const std::size_t s = first + o;
        srcs[1 + (4 * o)] = f.State(s, 1);
        srcs[2 + (4 * o)] = f.step.Saved(in, "conv", s, ch);
        srcs[3 + (4 * o)] = f.step.Saved(in, "gate", s, d.hv);
        srcs[4 + (4 * o)] = f.step.Saved(in, "beta", s, d.hv);
      }
      b.Fused(ir::FusedKind::kGdnOwnersCommitStep,
              std::span(srcs).first(1 + (4 * std::size_t{count})),
              ir::GdnOwnersCommitStepParams{.owners = count,
                                            .k_heads = static_cast<std::uint32_t>(d.hk),
                                            .head = static_cast<std::uint32_t>(d.d),
                                            .max_rows = max_rows,
                                            .first_owner = static_cast<std::uint32_t>(first),
                                            .grouped = grouped});
    }
    return {};
  }
  for (std::size_t s = 0; s < segments.size(); ++s) {
    const std::uint64_t n = segments[s].rows;
    b.SetOwner(static_cast<std::uint8_t>(s));
    const ir::TensorId history = b.Reshape(f.State(s, 0), Shape({hist, ch, 1}));
    const ir::TensorId qkv = b.Reshape(f.step.Saved(in, "qkv", s, ch), Shape({ch, n, 1}));
    const ir::TensorId input = b.Concat(history, b.Cont(b.Transpose(qkv)), 0);
    const ir::TensorDesc it = Desc(b, input);
    const ir::TensorId tail =
        b.View(input, Shape({hist, ch, 1}), {it.nb[0], it.nb[1], it.nb[2], it.nb[2]},
               (it.ne(0) - hist) * it.nb[0]);
    const ir::TensorId kept = b.Reshape(b.Cont(tail), Shape({hist * ch, 1}));
    b.CacheStore(f.State(s, 0), kept, f.step.StateRow());
    // The recurrence's inputs as the verify saved them (strictly FP32 q, k, v).
    const ir::TensorId conv = f.step.Saved(in, "conv", s, ch);
    const auto head = [&](std::uint64_t heads, std::uint64_t first) {
      return b.View(conv, Shape({d.d, heads, n, 1}), {4, d.d * 4, ch * 4, ch * n * 4}, first * 4);
    };
    const bool grouped = Grouped(in, d);
    const ir::TensorId gate = b.Reshape(f.step.Saved(in, "gate", s, d.hv), Shape({1, d.hv, n, 1}));
    const ir::TensorId beta =
        b.Reshape(f.step.Saved(in, "beta", s, d.beta_width()), Shape({1, d.beta_width(), n, 1}));
    const ir::TensorId state = Widened(b, f.State(s, 1), d);
    ir::Outputs ran{};
    if (d.is_standard()) {
      const ir::TensorId q = grouped ? GroupedKeys(b, head(d.hk, 0), d, n) : head(d.hk, 0);
      const ir::TensorId k =
          grouped ? GroupedKeys(b, head(d.hk, d.hk * d.d), d, n) : head(d.hk, d.hk * d.d);
      const ir::TensorId v = head(d.hv, 2 * d.hk * d.d);
      ran = b.GatedDeltaNet(q, k, v, gate, beta, state);
    } else {
      const bool fused = d.state == format::Encoding::kF32 &&
                         (d.d * d.dv * 4ULL) <= ir::kGdpRecurrenceMaxSmemBytes;
      const ir::TensorId q = fused ? ir::TensorId{} : b.Cont(head(d.hk, 0));
      const ir::TensorId k_all =
          fused ? ir::TensorId{} : b.Cont(head(d.hk * d.hh, d.qk_channels()));
      ran = EmitHouseholderRecurrence(b, conv, q, k_all, gate, beta, state, d, n, grouped, conv);
    }
    const ir::TensorId recurrent = b.Reshape(ran[1], Shape({d.d * d.dv * d.hv, 1}));
    b.CacheStore(f.State(s, 1), recurrent, f.step.StateRow());
    b.SetJoined();
  }
  return {};
}

// ------------------------------------------------------------- reference

double Softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::expected<void, std::string> Reference(RefIO& io) {
  const Instance& in = *io.instance;
  const Dims d = DimsOf(in);
  const std::uint64_t w = d.width;
  const std::uint64_t ch = d.channels();
  const std::uint64_t hist = d.conv - 1;
  const std::uint64_t rows = io.rows();
  if (io.stream.size() != w * rows || io.state.size() != io.segments.size()) {
    return std::unexpected("gdn reference: a stream or state of another shape");
  }
  std::array<std::vector<float>, kRoles.size()> adjusted;
  if (in.params.Flag("norm_zero_centered")) {
    for (const auto role : {kInputNorm, kPostNorm}) {
      if (role < io.weights.size() && !io.weights.at(role).empty()) {
        adjusted[role] = io.weights.at(role);
        for (float& value : adjusted[role]) value += 1.0F;
      }
    }
  }
  const auto weight = [&](std::uint16_t role) {
    return std::span<const float>(adjusted[role].empty() ? io.weights.at(role) : adjusted[role]);
  };
  const std::vector<double> residual = io.stream;
  std::vector<double> in_stream = io.stream;
  if (d.placement == "pre" || d.placement == "sandwich") {
    RmsRows(in_stream, w, d.eps, weight(kInputNorm));
  }
  std::vector<double> qkv;
  std::vector<float> conv_w_buf;
  std::span<const float> conv_w;
  if (d.split_qkv) {
    const std::vector<double> qr = Product(weight(kQ), w, d.qk_channels(), in_stream);
    const std::vector<double> kr = Product(weight(kK), w, d.k_hh_channels(), in_stream);
    const std::vector<double> vr = Product(weight(kV), w, d.v_hh_channels(), in_stream);
    qkv.resize(rows * ch);
    for (std::uint64_t r = 0; r < rows; ++r) {
      std::copy_n(qr.data() + (r * d.qk_channels()), d.qk_channels(), qkv.data() + (r * ch));
      std::copy_n(kr.data() + (r * d.k_hh_channels()), d.k_hh_channels(),
                  qkv.data() + (r * ch) + d.qk_channels());
      std::copy_n(vr.data() + (r * d.v_hh_channels()), d.v_hh_channels(),
                  qkv.data() + (r * ch) + d.qk_channels() + d.k_hh_channels());
    }
    const auto qc = weight(kQConv);
    const auto kc = weight(kKConv);
    const auto vc = weight(kVConv);
    conv_w_buf.reserve(qc.size() + kc.size() + vc.size());
    conv_w_buf.insert(conv_w_buf.end(), qc.begin(), qc.end());
    conv_w_buf.insert(conv_w_buf.end(), kc.begin(), kc.end());
    conv_w_buf.insert(conv_w_buf.end(), vc.begin(), vc.end());
    conv_w = conv_w_buf;
  } else {
    qkv = Product(weight(kQkv), w, ch, in_stream);
    conv_w = weight(kConv);  // [conv, ch]: tap j of channel c at c · conv + j
  }
  const std::vector<double> z = Product(weight(kGate), w, d.hv * d.dv, in_stream);
  const std::vector<double> braw = Product(weight(kBeta), w, d.beta_width(), in_stream);
  const std::vector<double> araw = Product(weight(kAlpha), w, d.hv, in_stream);
  std::vector<double> out(rows * d.hv * d.dv, 0.0);
  std::uint64_t first = 0;
  for (std::size_t si = 0; si < io.segments.size(); ++si) {
    const RefSegment& seg = io.segments[si];
    auto& history = io.state[si].at(0);    // [hist, ch]: time fastest
    auto& recurrent = io.state[si].at(1);  // [d (key), dv (value), hv]
    // The convolution input: the history, then the rows, time fastest.
    std::vector<double> sx((hist + seg.rows) * ch);
    for (std::uint64_t c = 0; c < ch; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j)
        sx[(c * (hist + seg.rows)) + j] = history[(c * hist) + j];
      for (std::uint64_t t = 0; t < seg.rows; ++t) {
        sx[(c * (hist + seg.rows)) + hist + t] = qkv[((first + t) * ch) + c];
      }
    }
    for (std::uint64_t c = 0; c < ch; ++c) {
      for (std::uint64_t j = 0; j < hist; ++j) {
        history[(c * hist) + j] =
            Stored(format::Encoding::kF32, sx[(c * (hist + seg.rows)) + seg.rows + j]);
      }
    }
    for (std::uint64_t t = 0; t < seg.rows; ++t) {
      const std::uint64_t r = first + t;
      std::vector<double> conv(ch);
      for (std::uint64_t c = 0; c < ch; ++c) {
        double s = 0.0;
        for (std::uint64_t j = 0; j < d.conv; ++j) {
          s += sx[(c * (hist + seg.rows)) + t + j] * static_cast<double>(conv_w[(c * d.conv) + j]);
        }
        conv[c] = Silu(s);
      }
      const auto l2 = [&](std::uint64_t at) {
        double ss = 0.0;
        for (std::uint64_t i = 0; i < d.d; ++i) ss += conv[at + i] * conv[at + i];
        const double inv = 1.0 / std::sqrt(ss + static_cast<double>(d.l2_norm_eps));
        for (std::uint64_t i = 0; i < d.d; ++i) conv[at + i] *= inv;
      };
      for (std::uint64_t h = 0; h < d.hk * (1 + d.hh); ++h) l2(h * d.d);
      const std::uint64_t qk_off = d.qk_channels();
      const std::uint64_t v_off = qk_off + d.k_hh_channels();
      for (std::uint64_t h = 0; h < d.hv; ++h) {
        const std::uint64_t kh = Grouped(in, d) ? h / (d.hv / d.hk) : h % d.hk;
        const double* q = &conv[kh * d.d];
        const double g = Softplus(araw[(r * d.hv) + h] + static_cast<double>(weight(kDtBias)[h])) *
                         (in.params.Flag("a_log") ? -static_cast<double>(std::exp(weight(kA)[h]))
                                                  : static_cast<double>(weight(kA)[h]));
        const double decay = std::exp(g);
        double* s = &recurrent[h * d.d * d.dv];  // s[i + d · c]
        // Decay ONCE per token before the `hh` sequential rank-1 delta updates.
        for (std::uint64_t i = 0; i < d.d * d.dv; ++i) s[i] *= decay;
        for (std::uint64_t u = 0; u < d.hh; ++u) {
          const double* k = &conv[qk_off + (((kh * d.hh) + u) * d.d)];
          const double* v = &conv[v_off + (((h * d.hh) + u) * d.dv)];
          const double beta = Sigmoid(braw[(r * d.beta_width()) + (h * d.hh) + u]);
          for (std::uint64_t c = 0; c < d.dv; ++c) {
            double kv = 0.0;
            for (std::uint64_t i = 0; i < d.d; ++i) kv += s[i + (d.d * c)] * k[i];
            const double delta = beta * (v[c] - kv);
            for (std::uint64_t i = 0; i < d.d; ++i) s[i + (d.d * c)] += k[i] * delta;
          }
        }
        double* o = &out[(r * d.hv * d.dv) + (h * d.dv)];
        const double scale = 1.0 / std::sqrt(static_cast<double>(d.d));
        for (std::uint64_t c = 0; c < d.dv; ++c) {
          double a = 0.0;
          for (std::uint64_t i = 0; i < d.d; ++i) a += s[i + (d.d * c)] * q[i];
          o[c] = a * scale;
        }
      }
    }
    // The state as stored (F32, F16, or Q16_0), rounded once a pass.
    if (d.state == format::Encoding::kQ16_0) {
      for (std::size_t b = 0; b + 128 <= recurrent.size(); b += 128) {
        float amax = 0.0F;
        for (std::size_t i = 0; i < 128; ++i) {
          amax = std::max(amax, std::fabs(static_cast<float>(recurrent[b + i])));
        }
        if (amax > 1e-30F && std::isfinite(amax)) {
          const float sc = amax * (1.0F / 32767.0F);
          const float inv = 32767.0F / amax;
          for (std::size_t i = 0; i < 128; ++i) {
            const float vf = static_cast<float>(recurrent[b + i]);
            const float q = std::isfinite(vf)
                                ? std::nearbyint(std::clamp(vf * inv, -32767.0F, 32767.0F))
                                : 0.0F;
            recurrent[b + i] = static_cast<double>(q * sc);
          }
        } else {
          for (std::size_t i = 0; i < 128; ++i) recurrent[b + i] = 0.0;
        }
      }
    } else {
      for (double& v : recurrent) v = Stored(d.state, v);
    }
    first += seg.rows;
  }
  const bool use_silu = in.params.Name("output_gate") == "silu";
  const auto nw = weight(kNorm);
  if (d.is_standard()) {
    if (d.norm_before_gate) {
      RmsRows(out, d.d, d.eps, nw);
      for (std::size_t i = 0; i < out.size(); ++i) out[i] *= use_silu ? Silu(z[i]) : Sigmoid(z[i]);
    } else {
      for (std::size_t i = 0; i < out.size(); ++i) out[i] *= use_silu ? Silu(z[i]) : Sigmoid(z[i]);
      RmsRows(out, d.d, d.eps, nw);
    }
  } else {
    // Per-head norm weight `[hv * dv]` (e.g. NemoChonk `o_norm.weight` [1536]).
    const std::size_t row_w = static_cast<std::size_t>(d.hv * d.dv);
    if (d.norm_before_gate) {
      RmsRows(out, d.dv, d.eps, {});
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] *= static_cast<double>(nw[i % row_w]) * (use_silu ? Silu(z[i]) : Sigmoid(z[i]));
    } else {
      for (std::size_t i = 0; i < out.size(); ++i) out[i] *= use_silu ? Silu(z[i]) : Sigmoid(z[i]);
      RmsRows(out, d.dv, d.eps, {});
      for (std::size_t i = 0; i < out.size(); ++i) out[i] *= static_cast<double>(nw[i % row_w]);
    }
  }
  std::vector<double> projected = Product(weight(kOutput), d.hv * d.dv, w, out);
  if (d.placement == "sandwich") {
    RmsRows(projected, w, d.eps, weight(kPostNorm));
  }
  if (d.placement == "pre" || d.placement == "sandwich") {
    for (std::size_t i = 0; i < projected.size(); ++i) {
      projected[i] += residual[i];
    }
  }
  io.stream = std::move(projected);
  return {};
}

}  // namespace

const ComponentDef& AttentionGdn() {
  // Existing numerical evidence covers the sigmoid contract. A SiLU component
  // needs separately applicable evidence before those arithmetic rewrites.
  static constexpr std::array kSigmoidGate{
      NumericalCondition{.parameter = "output_gate", .choice = "sigmoid"}};
  static constexpr std::array kSiluGate{
      NumericalCondition{.parameter = "output_gate", .choice = "silu"}};
  static constexpr std::array kNumericalProductRoles{
      std::string_view{"qkv"}, std::string_view{"gate"}, std::string_view{"beta"},
      std::string_view{"alpha"}, std::string_view{"output"}};
  // These product results feed the convolution/history and output gate.
  // The stored matrices are MXFP8 (sigmoid) or FP8 scaled (SiLU); BF16 names
  // their rounded results.
  static constexpr std::array kBf16ResultRoles{std::string_view{"qkv"}, std::string_view{"gate"}};
  static constexpr std::array kBf16SiluResultRoles{
      std::string_view{"qkv"}, std::string_view{"gate"}, std::string_view{"output"}};
  static constexpr std::array kBf16ResultWeights{format::Encoding::kMxfp8};
  static constexpr std::array kBf16Fp8ResultWeights{
      format::Encoding::kFp8Scaled, format::Encoding::kAffine, format::Encoding::kNvfp4};
  static constexpr std::array<std::string_view, 2> kI16ProductRoles{"qkv", "gate"};
  // G5: the F32 products measured quality-neutral under TF32 multiplicands
  // (docs/experiments/m35-g5-tf32); the evidence names the roles and shapes.
  static constexpr std::array<std::string_view, 2> kTf32ProductRoles{"alpha", "beta"};
  static constexpr std::array kAffineEncodings{format::Encoding::kAffine};
  static constexpr std::array kNumericalSites{
      NumericalSite{.semantic = "product.block32_q8",
                    .change = ir::NumericalChange::kQ8VectorReduction,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kBlockWeightEncodings,
                    .when = kSigmoidGate},
      NumericalSite{.semantic = "product.mxfp8_input",
                    .change = ir::NumericalChange::kMxfp8ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = numerics::kPreparedWeightEncodings,
                    .when = kSigmoidGate},
      NumericalSite{.semantic = "gdn.product_bf16_intermediates",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kBf16ResultRoles,
                    .encodings = kBf16ResultWeights,
                    .when = kSigmoidGate},
      NumericalSite{.semantic = "gdn.product_bf16_intermediates",
                    .change = ir::NumericalChange::kBf16ProductInputAndResult,
                    .anchors = numerics::kProductAnchors,
                    .roles = kBf16SiluResultRoles,
                    .encodings = kBf16Fp8ResultWeights,
                    .when = kSiluGate},
      NumericalSite{.semantic = "product.block32_i16",
                    .change = ir::NumericalChange::kBlock32I16ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kI16ProductRoles,
                    .encodings = numerics::kI16WeightEncodings,
                    .when = kSigmoidGate},
      NumericalSite{.semantic = "product.tf32",
                    .change = ir::NumericalChange::kTf32ProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kTf32ProductRoles,
                    .encodings = numerics::kFloatEncodings,
                    .when = kSigmoidGate},
      NumericalSite{.semantic = "product.bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = kAffineEncodings,
                    .when = kSiluGate},
      NumericalSite{.semantic = "gdn.sigmoid_bf16_vector_input",
                    .change = ir::NumericalChange::kBf16VectorProductInput,
                    .anchors = numerics::kProductAnchors,
                    .roles = kNumericalProductRoles,
                    .encodings = kAffineEncodings,
                    .when = kSigmoidGate},
  };
  static const ComponentDef def{
      .kind = "attention.gdn",
      .version = 1,
      .params = kParams,
      .roles = kRoles,
      .head_ordering = {.fold = kTiled,
                        .keys = "k_heads",
                        .values = "v_heads",
                        .width = "head_dim",
                        .source_order_runs = true},
      .numerical = kNumericalSites,
      .shapes = Shapes,
      .state = State,
      .max_state_tensors = 2,

      .splits = kSplits,

      .emit = Emit,
      .reference = Reference,
      .commit = Commit,
      .max_commit_saves = 4,
  };
  return def;
}

}  // namespace llmp::components::defs
