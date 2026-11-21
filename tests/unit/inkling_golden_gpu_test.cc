// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Inkling 2 Mini's components on real weights (labels `gpu;models`): each
// INK-3 golden case (docs/experiments/m35-ink3/README.md: the module
// classes of transformers PR #51050 on thinkingmachines/Inkling-2-Mini@ed40e7da,
// FP32 truth with TF32 off and the reference's own BF16 run) through the
// catalog's GPU harness (catalog_token_gpu.h): weights, inputs and state from
// the dump, the GPU's output and the component's CPU reference each gated
// against the FP32 truth by the pre-registered rule, at least as close as
// the BF16 run on both max |a - b| / max |a| and RMS(a - b) / RMS(a).
//
// The dumps: $LLMP_INK3_GOLDEN, else <models>/references/m35-ink3/golden
// (<models>: $LLMP_TEST_MODELS, else ~/.local/share/llmp); skipped where
// they are absent.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog_token_gpu.h"
#include "component_catalog_cases.h"

namespace llmp::components {
namespace {

using test_catalog::B;
using test_catalog::CatalogTokenCase;
using test_catalog::I;
using test_catalog::MakeRef;
using test_catalog::MakeRoleFormat;
using test_catalog::N;
using test_catalog::P;
using test_catalog::R;
using test_catalog::Seg;
using test_gpu::RunCatalogTokenGpuCase;
using test_gpu::TokenFixture;

constexpr std::uint64_t kWidth = 2304;

std::filesystem::path GoldenDir() {
  const char* given = std::getenv("LLMP_INK3_GOLDEN");  // NOLINT(concurrency-mt-unsafe)
  if (given != nullptr && given[0] != '\0') return given;
  const char* models = std::getenv("LLMP_TEST_MODELS");  // NOLINT(concurrency-mt-unsafe)
  const char* home = std::getenv("HOME");                // NOLINT(concurrency-mt-unsafe)
  const std::filesystem::path base = models != nullptr && models[0] != '\0' ? models
                                     : home != nullptr
                                         ? std::filesystem::path(home) / ".local/share/llmp"
                                         : std::filesystem::path();
  return base / "references/m35-ink3/golden";
}

// A dump's F32 values (row-major as written), all of them or `count` from
// element `first`; empty when absent or short.
std::vector<float> ReadF32(const std::filesystem::path& path, std::size_t first = 0,
                           std::size_t count = 0) {
  std::ifstream file(path, std::ios::binary);
  if (!file) return {};
  file.seekg(0, std::ios::end);
  const auto bytes = static_cast<std::size_t>(file.tellg());
  if (count == 0) count = (bytes / 4) - std::min(first, bytes / 4);
  if ((first + count) * 4 > bytes) return {};
  std::vector<float> out(count);
  file.seekg(static_cast<std::streamoff>(first * 4));
  file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * 4));
  return file ? out : std::vector<float>{};
}

struct Distance {
  double max_rel = 0.0;  // max |a - b| / max |a|
  double rms_rel = 0.0;  // RMS(a - b) / RMS(a)
};
template <typename T>
Distance DistanceFrom(std::span<const float> truth, std::span<const T> got) {
  double max_diff = 0.0;
  double max_ref = 0.0;
  double diff2 = 0.0;
  double ref2 = 0.0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const double a = truth[i];
    const double d = static_cast<double>(got[i]) - a;
    max_diff = std::max(max_diff, std::abs(d));
    max_ref = std::max(max_ref, std::abs(a));
    diff2 += d * d;
    ref2 += a * a;
  }
  return {.max_rel = max_diff / max_ref, .rms_rel = std::sqrt(diff2 / ref2)};
}

// One output of a case against its truth and the BF16 run's distance from
// it: the GPU's and the CPU reference's, each within the BF16 distance on
// both metrics.
void Gate(std::string_view label, std::span<const float> truth, std::span<const float> bf16,
          std::span<const float> got, std::span<const double> want) {
  ASSERT_EQ(got.size(), truth.size()) << label;
  ASSERT_EQ(want.size(), truth.size()) << label;
  ASSERT_EQ(bf16.size(), truth.size()) << label;
  const Distance bound = DistanceFrom(truth, bf16);
  const Distance gpu = DistanceFrom(truth, got);
  const Distance cpu = DistanceFrom(truth, want);
  std::printf("ink3-gate %.*s: gpu %.4g / %.4g, reference %.4g / %.4g, bf16 bound %.4g / %.4g\n",
              static_cast<int>(label.size()), label.data(), gpu.max_rel, gpu.rms_rel, cpu.max_rel,
              cpu.rms_rel, bound.max_rel, bound.rms_rel);
  EXPECT_LE(gpu.max_rel, bound.max_rel) << label << " gpu";
  EXPECT_LE(gpu.rms_rel, bound.rms_rel) << label << " gpu";
  EXPECT_LE(cpu.max_rel, bound.max_rel) << label << " reference";
  EXPECT_LE(cpu.rms_rel, bound.rms_rel) << label << " reference";
}

// A case of F32 roles (the dump's weights are F32) at one segment.
CatalogTokenCase F32Case(std::string kind, std::vector<spec::Param> params, StageFacts stage, Site site,
                         std::vector<std::uint64_t> cells, planner::Segment segment,
                         planner::Phase phase, std::uint64_t table_rows = 40) {
  CatalogTokenCase tc{.label = "ink3",
                      .ref = MakeRef(std::move(kind), 1, std::move(params)),
                      .stage = stage,
                      .site = site,
                      .table_rows = table_rows,
                      .cells = std::move(cells),
                      .shape = {.phase = phase, .segments = {segment}}};
  auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
  EXPECT_TRUE(in.has_value()) << tc.ref.kind << ": " << in.error();
  if (!in.has_value()) return tc;
  const auto shapes = in->def->shapes(*in);
  EXPECT_TRUE(shapes.has_value()) << tc.ref.kind;
  if (!shapes.has_value()) return tc;
  tc.formats.assign(in->def->roles.size(), ir::Dense(format::Encoding::kF32, ir::ShapeOf({1})));
  for (const RoleShape& r : *shapes)
    tc.formats[r.role] = MakeRoleFormat(r, format::Encoding::kF32, table_rows);
  return tc;
}

class InklingGoldenGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dir_ = GoldenDir();
    if (!std::filesystem::exists(dir_ / "summary.json"))
      GTEST_SKIP() << "no INK-3 goldens at " << dir_;
  }
  std::filesystem::path Weight(std::string_view name) const {
    return dir_ / "weights" / (std::string(name) + ".f32");
  }
  std::filesystem::path dir_;
};

// Layer 0's attn_sconv (kernel 4, residual, 1 / sqrt(5)): the step's 4 rows
// after 60 (the history the dump's rows 57..59), and all 64 rows from an
// empty history.
TEST_F(InklingGoldenGpuTest, ShortConvolutionMatchesTheFp32Truth) {
  const auto case_dir = dir_ / "sconv0";
  const std::vector<float> weight = ReadF32(Weight("model.llm.layers.0.attn_sconv.weight"));
  ASSERT_EQ(weight.size(), kWidth * 4);
  const std::vector<float> hist_rows = ReadF32(case_dir / "hist.f32");  // [3][width]
  ASSERT_EQ(hist_rows.size(), 3 * kWidth);
  for (const bool tail : {true, false}) {
    const std::uint32_t past = tail ? 60 : 0;
    const std::uint32_t rows = tail ? 4 : 64;
    const std::size_t first = std::size_t{past} * kWidth;
    const std::size_t count = std::size_t{rows} * kWidth;
    const auto x = ReadF32(case_dir / "x.f32", first, count);
    const auto truth = ReadF32(case_dir / "y.f32", first, count);
    const auto bf16 = ReadF32(case_dir / "y_bf16.f32", first, count);
    ASSERT_FALSE(x.empty() || truth.empty() || bf16.empty());
    const CatalogTokenCase tc =
        F32Case("conv.short", {P("kernel", I(4)), P("residual", B(true)),
                               P("scale", R(1.0 / std::sqrt(5.0)))},
                {.width = kWidth, .context = 4096}, Site::kLayer, {1},
                Seg(0, rows, past, 4096, rows), planner::Phase::kPrefill);
    int checked = 0;
    TokenFixture fixture{
        .weight = [&](std::uint16_t, const format::TensorFormat&) { return weight; },
        .input = [&](InputKind kind, std::size_t) {
          return kind == InputKind::kStream ? x : std::vector<float>{};
        },
        .state = [&](const StepState&, std::size_t elements) {
          // [3][width] rows into the history's [width][3] (time fastest).
          std::vector<float> history(elements, 0.0F);
          if (!tail) return history;
          for (std::uint64_t c = 0; c < kWidth; ++c)
            for (std::uint64_t j = 0; j < 3; ++j) history[(c * 3) + j] = hist_rows[(j * kWidth) + c];
          return history;
        },
        .check = [&](std::string_view what, std::span<const float> got,
                     std::span<const double> want) {
          if (what == "stream") {
            ++checked;
            Gate(tail ? "sconv0 rows 60..63" : "sconv0 rows 0..63", truth, bf16, got, want);
            return;
          }
          if (what != "state 0") return;
          // The stored history: the input rows 61..63 (a copy), time fastest.
          ++checked;
          const auto kept = ReadF32(case_dir / "x.f32", 61 * kWidth, 3 * kWidth);
          ASSERT_EQ(got.size(), kept.size());
          ASSERT_EQ(want.size(), kept.size());
          for (std::uint64_t c = 0; c < kWidth; ++c) {
            for (std::uint64_t j = 0; j < 3; ++j) {
              const float row = kept[(j * kWidth) + c];
              EXPECT_EQ(got[(c * 3) + j], row) << "history c " << c << " j " << j;
              EXPECT_EQ(want[(c * 3) + j], static_cast<double>(row)) << "reference c " << c;
            }
          }
        }};
    RunCatalogTokenGpuCase(tc, false, nullptr, &fixture);
    EXPECT_EQ(checked, 2) << "the stream and the history";
  }
}

// embed + embed_norm (embedding.token, norm_eps 1e-6 with its learned
// weight) of 64 real token ids.
TEST_F(InklingGoldenGpuTest, NormedEmbeddingMatchesTheFp32Truth) {
  constexpr std::uint64_t kPadded = 201024;
  const auto case_dir = dir_ / "embed";
  const std::vector<float> table = ReadF32(Weight("model.llm.embed.weight"));
  const std::vector<float> norm = ReadF32(Weight("model.llm.embed_norm.weight"));
  ASSERT_EQ(table.size(), kPadded * kWidth);
  ASSERT_EQ(norm.size(), kWidth);
  const auto ids = ReadF32(case_dir / "ids.i32");  // I32 bits
  ASSERT_EQ(ids.size(), 64U);
  std::vector<std::int32_t> tokens(ids.size());
  std::memcpy(tokens.data(), ids.data(), ids.size() * 4);
  const auto truth = ReadF32(case_dir / "y.f32");
  const auto bf16 = ReadF32(case_dir / "y_bf16.f32");
  CatalogTokenCase tc = F32Case("embedding.token",
                                {P("norm_eps", R(1e-6)), P("norm_weight", B(true))},
                                {.width = kWidth, .context = 4096}, Site::kEmbedding, {},
                                Seg(0, 64, 0, 4096, 64), planner::Phase::kPrefill, kPadded);
  tc.tokens = tokens;
  bool checked = false;
  TokenFixture fixture{
      .weight = [&](std::uint16_t role, const format::TensorFormat&) {
        return role == 0 ? table : norm;
      },
      .input = {},
      .state = {},
      .check = [&](std::string_view what, std::span<const float> got,
                   std::span<const double> want) {
        if (what != "stream") return;
        checked = true;
        Gate("embed y", truth, bf16, got, want);
      }};
  RunCatalogTokenGpuCase(tc, false, nullptr, &fixture);
  EXPECT_TRUE(checked);
}

// Layer 0's MoE block on its normed input: the F32 sigmoid router with its
// bias (top 8 of 128), the selected scores normalized and scaled by 8, the
// softcapped SwiGLU (4, 25) of the PR-dequantized NVFP4 experts in F32
// (the CPU reference only, below).
TEST_F(InklingGoldenGpuTest, SoftcappedMoeMatchesTheFp32Truth) {
  constexpr std::uint64_t kExperts = 128;
  constexpr std::uint64_t kHidden = 1152;
  const auto case_dir = dir_ / "moe0";
  const std::string layer = "model.llm.layers.0.mlp.";
  const std::vector<float> router = ReadF32(Weight(layer + "gate.weight"));
  const std::vector<float> bias = ReadF32(Weight(layer + "gate.bias"));
  const std::vector<float> gate_up = ReadF32(Weight(layer + "experts.gate_up_proj"));
  const std::vector<float> down = ReadF32(Weight(layer + "experts.down_proj"));
  ASSERT_EQ(router.size(), kExperts * kWidth);
  ASSERT_EQ(bias.size(), kExperts);
  ASSERT_EQ(gate_up.size(), kExperts * 2 * kHidden * kWidth);
  ASSERT_EQ(down.size(), kExperts * kHidden * kWidth);
  const auto x = ReadF32(case_dir / "x.f32");
  const auto truth = ReadF32(case_dir / "y.f32");
  const auto bf16 = ReadF32(case_dir / "y_bf16.f32");
  ASSERT_EQ(x.size(), 64 * kWidth);
  const CatalogTokenCase tc = F32Case(
      "ffn.moe",
      {P("activation", N("silu_softcap")), P("eps", R(1e-6)),
       P("expert_hidden", I(static_cast<std::int64_t>(kHidden))),
       P("experts", I(static_cast<std::int64_t>(kExperts))), P("gate_softcap", R(4.0)),
       P("normalize", B(true)), P("placement", N("none")), P("route_scale", R(8.0)),
       P("router", N("sigmoid_topk")), P("router_bias", B(true)), P("router_f32", B(true)),
       P("router_input", N("stream")), P("stacked", B(true)), P("up_softcap", R(25.0)),
       P("used", I(8))},
      {.width = kWidth, .context = 4096}, Site::kLayer, {}, Seg(0, 64, 0, 4096, 64),
      planner::Phase::kPrefill);
  // GGML's routed products take quantized experts only (capabilities.cc's
  // kQuantExperts), so F32 experts gate the CPU reference alone; the GPU's
  // gate waits for the checkpoint's NVFP4 experts (INK-3b).
  auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
  ASSERT_TRUE(in.has_value()) << in.error();
  RefIO io{.instance = &*in};
  io.weights.resize(in->def->roles.size());
  io.weight_shapes.resize(in->def->roles.size());
  const auto set = [&](std::string_view name, std::vector<float> values) {
    const std::uint16_t r = *RoleIndex(*in->def, name);
    io.weights[r] = std::move(values);
    io.weight_shapes[r] = tc.formats[r].shape;
  };
  set("router", router);
  set("router_bias", bias);
  set("gate_up_experts", gate_up);
  set("down_experts", down);
  io.segments.push_back({.rows = 64, .past = 0, .read_cells = 4096, .outputs = 64});
  io.state.resize(1);
  io.stream.assign(x.begin(), x.end());
  ASSERT_TRUE(in->def->reference(io).has_value());
  ASSERT_EQ(io.stream.size(), truth.size());
  const Distance bound = DistanceFrom(truth, std::span<const float>(bf16));
  const Distance cpu = DistanceFrom(truth, std::span<const double>(io.stream));
  std::printf("ink3-gate moe0 y: reference %.4g / %.4g, bf16 bound %.4g / %.4g (no GPU: F32 experts)\n",
              cpu.max_rel, cpu.rms_rel, bound.max_rel, bound.rms_rel);
  EXPECT_LE(cpu.max_rel, bound.max_rel);
  EXPECT_LE(cpu.rms_rel, bound.rms_rel);
}

// The final logits over the unpadded vocabulary (head.linear's first 200,058
// rows of the padded 201,024, softcap 30) of the 4 rows the dump normed.
TEST_F(InklingGoldenGpuTest, UnpaddedHeadMatchesTheFp32Truth) {
  constexpr std::uint64_t kPadded = 201024;
  constexpr std::uint64_t kVocab = 200058;
  const auto case_dir = dir_ / "head";
  const std::vector<float> table = ReadF32(Weight("model.llm.unembed.weight"));
  ASSERT_EQ(table.size(), kPadded * kWidth);
  const auto x = ReadF32(case_dir / "x.f32");
  const auto truth = ReadF32(case_dir / "logits.f32");
  const auto bf16 = ReadF32(case_dir / "logits_bf16.f32");
  ASSERT_EQ(truth.size(), 4 * kVocab);
  const CatalogTokenCase tc = F32Case(
      "head.linear", {P("rows", I(static_cast<std::int64_t>(kVocab)))},
      {.width = kWidth, .context = 4096, .softcap = 30.0}, Site::kOutput, {},
      Seg(0, 4, 0, 4096, 4), planner::Phase::kPrefill, kPadded);
  bool checked = false;
  TokenFixture fixture{
      .weight = [&](std::uint16_t, const format::TensorFormat&) { return table; },
      .input = [&](InputKind kind, std::size_t) {
        return kind == InputKind::kStream ? x : std::vector<float>{};
      },
      .state = {},
      .check = [&](std::string_view what, std::span<const float> got,
                   std::span<const double> want) {
        if (what != "logits") return;
        checked = true;
        Gate("head logits", truth, bf16, got, want);
      }};
  RunCatalogTokenGpuCase(tc, false, nullptr, &fixture);
  EXPECT_TRUE(checked);
}

}  // namespace
}  // namespace llmp::components
