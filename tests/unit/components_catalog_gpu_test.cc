// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Every ComponentDef in Catalog() (token-stage and spatial-stage) and its
// supported weight encodings executed on the GPU through planner::Plan,
// kernels::ggml::LowerStep and kernels::ggml::BoundGraph::Run against the
// component's independent scalar CPU reference (Def::reference /
// SpatialOps::reference) and the IR reference executor on small synthetic
// fixtures (label `gpu`).

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "catalog_token_gpu.h"
#include "component_catalog_cases.h"
#include "components/component.h"
#include "components/spatial.h"
#include "components/step.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"
#include "model/state_contract.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"
#include "providers/device_runtime.h"
#include "spec/spec.h"

namespace llmp::components {
namespace {

using base::Bytes;
using format::Encoding;
using providers::DeviceExecution;
using providers::FenceState;
using providers::StreamId;
using test_catalog::CatalogSpatialCase;
using test_catalog::CatalogSpatialRecipe;
using test_catalog::CatalogSpatialRecipes;
using test_catalog::CatalogTokenCase;
using test_catalog::CatalogTokenRecipe;
using test_catalog::CatalogTokenRecipes;
using test_catalog::Gap;
using test_catalog::MakeSingleSpatialSpec;
using test_catalog::UnboundedSpatialPayment;

namespace ex = llmp::execution;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace ref = llmp::kernels::reference;

using test_gpu::CatalogGpuEnvironment;
using test_gpu::DeviceBufferScope;
using test_gpu::RunCatalogTokenGpuCase;

void RunCatalogSpatialGpuCase(const CatalogSpatialCase& sc) {
  auto& env = CatalogGpuEnvironment::Instance();
  DeviceBufferScope mem{env.execution(), env.stream(), {}};

  const spec::ModelSpec model = MakeSingleSpatialSpec(sc);
  const std::array<std::span<const BoundTensor>, 1> tables{sc.tensors};
  const std::array<SpatialOwner, 1> owners{sc.owner};
  auto graph = BuildSpatialStep(model, tables, owners, UnboundedSpatialPayment(),
                                {.links = sc.links, .inputs = sc.inputs});
  ASSERT_TRUE(graph.has_value()) << sc.ref.kind << " (" << sc.label << "): " << graph.error();

  if (sc.ref.kind == "projection.spatial" && sc.ref.weights.size() == 2) {
    const auto bias = std::ranges::find(graph->weights(), std::uint16_t{1},
                                        [](const StepWeight& weight) { return weight.ref.role; });
    ASSERT_NE(bias, graph->weights().end());
    const auto weight = std::ranges::find(graph->weights(), std::uint16_t{0},
                                          [](const StepWeight& item) { return item.ref.role; });
    ASSERT_NE(weight, graph->weights().end());
    std::size_t bias_converts = 0;
    std::size_t weight_converts = 0;
    for (const ir::Node& node : graph->graph().nodes()) {
      if (node.key.op != ir::Op::kConvert || node.nsrc != 1) continue;
      if (node.src[0] == bias->tensor) ++bias_converts;
      if (node.src[0] == weight->tensor) ++weight_converts;
    }
    const bool needs_bias_convert =
        graph->graph().tensor(bias->tensor).format.encoding != Encoding::kF32;
    EXPECT_EQ(bias_converts, needs_bias_convert ? 1U : 0U) << sc.label;
    EXPECT_EQ(weight_converts, 0U) << sc.label;
  }

  auto exec = ref::Executor::Create(graph->graph());
  ASSERT_TRUE(exec.has_value()) << sc.ref.kind << " (" << sc.label << "): " << exec.error().detail;

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> u(-0.6F, 0.6F);

  std::map<ir::WeightRef, std::uint64_t> weight_addrs;
  std::map<ir::WeightRef, std::vector<std::byte>> original_weight_bytes;
  std::vector<std::vector<float>> weights(graph->weights().size());
  std::vector<std::span<const float>> roles(32);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto& w = graph->weights()[i];
    const auto count = ir::Elements(graph->graph().tensor(w.tensor).shape());
    weights[i].resize(static_cast<std::size_t>(count));
    for (float& x : weights[i]) {
      x = u(rng);
      if (sc.ref.kind == "denorm.batch" && w.ref.role == 1) x = std::fabs(x) + 0.05F;
    }
    ASSERT_TRUE(exec->BindValues(w.tensor, weights[i]));
    auto decoded_weights = exec->Values(w.tensor);
    ASSERT_TRUE(decoded_weights.has_value());
    weights[i].assign(decoded_weights->begin(), decoded_weights->end());
    roles.at(w.ref.role) = weights[i];
    const auto wbytes = exec->Bytes(w.tensor);
    ASSERT_FALSE(wbytes.empty());
    const std::uint64_t addr = mem.Allocate(wbytes.size());
    mem.Upload(addr, wbytes);
    weight_addrs[w.ref] = addr;
    original_weight_bytes[w.ref] = std::vector<std::byte>(wbytes.begin(), wbytes.end());
  }

  const auto in_count = ir::Elements(graph->graph().tensor(graph->graph().inputs()[0]).shape());
  std::vector<float> input_f(static_cast<std::size_t>(in_count));
  for (float& x : input_f) x = u(rng);
  ASSERT_TRUE(exec->BindValues(graph->graph().inputs()[0], input_f));
  std::vector<double> input_d(input_f.begin(), input_f.end());

  std::vector<double> aux_d;
  std::optional<SpatialShape> aux_shape;
  std::vector<double> carry_d;
  std::optional<SpatialShape> carry_shape;
  std::vector<std::vector<double>> general_ports;
  if (sc.general) {
    general_ports = test_catalog::BindGeneralPorts(sc, graph->graph(), *exec, rng);
  } else if (!sc.inputs.empty()) {
    ASSERT_GE(graph->graph().inputs().size(), 2U);
    const auto aux_id = graph->graph().inputs()[1];
    const auto aux_count = ir::Elements(graph->graph().tensor(aux_id).shape());
    std::vector<float> aux_f(static_cast<std::size_t>(aux_count), 0.0F);
    for (float& x : aux_f) x = u(rng);
    ASSERT_TRUE(exec->BindValues(aux_id, aux_f));
    aux_d.assign(aux_f.begin(), aux_f.end());
    aux_shape = sc.inputs[0].shape;
    if (sc.inputs.size() >= 2U) {
      ASSERT_GE(graph->graph().inputs().size(), 3U);
      const auto carry_id = graph->graph().inputs()[2];
      const auto carry_count = ir::Elements(graph->graph().tensor(carry_id).shape());
      std::vector<float> carry_f(static_cast<std::size_t>(carry_count), 0.0F);
      for (float& x : carry_f) x = u(rng);
      ASSERT_TRUE(exec->BindValues(carry_id, carry_f));
      carry_d.assign(carry_f.begin(), carry_f.end());
      carry_shape = sc.inputs[1].shape;
    }
  }

  std::map<std::uint32_t, std::vector<std::byte>> input_bytes;
  for (const ir::TensorId in_id : graph->graph().inputs()) {
    const auto bytes = exec->Bytes(in_id);
    ASSERT_FALSE(bytes.empty());
    input_bytes[in_id.v] = std::vector<std::byte>(bytes.begin(), bytes.end());
  }

  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ran.error().detail;

  auto instances = InstancesOf(model, 0);
  ASSERT_TRUE(instances.has_value()) << instances.error();
  const Instance& instance = instances->layers[0][0];
  ASSERT_NE(instance.def->spatial, nullptr);
  ASSERT_NE(instance.def->spatial->reference, nullptr);

  SpatialRefIO oracle{
      .instance = instance,
      .shape = sc.owner.shape,
      .input = input_d,
      .kernel = roles[0],
      .bias = roles[1],
      .output = {},
      .auxiliary = aux_d,
      .auxiliary_shape = aux_shape,
      .carry = carry_d,
      .carry_shape = carry_shape,
  };
  if (sc.general) {
    auto want = test_catalog::GeneralSpatialOracle(sc, instance, input_d, general_ports, roles);
    ASSERT_TRUE(want.has_value()) << sc.ref.kind << " (" << sc.label << "): " << want.error();
    oracle.output = std::move(*want);
  } else if (sc.ref.kind == "projection.spatial" ||
             (sc.ref.kind == "conv.spatial" && instance.params.Flag("paired"))) {
    // Weights by role (a paired convolution's second kernel too).
    std::vector<std::span<const float>> bound_weights;
    bound_weights.reserve(instance.ref->weights.size());
    for (const spec::WeightBinding& binding : instance.ref->weights) {
      const auto role = std::ranges::find(instance.def->roles, binding.role, &WeightRole::name);
      ASSERT_NE(role, instance.def->roles.end());
      const auto role_index = static_cast<std::uint16_t>(role - instance.def->roles.begin());
      bound_weights.emplace_back(roles.at(role_index));
    }
    oracle.kernel = {};
    oracle.bias = {};
    oracle.weights = bound_weights;
    auto ref_st = RunSpatialReference(oracle);
    ASSERT_TRUE(ref_st.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ref_st.error();
  } else {
    auto ref_st = RunSpatialReference(oracle);
    ASSERT_TRUE(ref_st.has_value()) << sc.ref.kind << " (" << sc.label << "): " << ref_st.error();
  }

  const std::vector<ir::TensorId> staged(graph->graph().inputs().begin(),
                                         graph->graph().inputs().end());
  auto plan = pl::Plan(graph->graph().Clone(), env.registry(),
                       {.device_class = "sm_121", .arch = 121}, pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  ASSERT_TRUE(plan.has_value()) << sc.ref.kind << " (" << sc.label << "): " << plan.error().detail;

  kn::Addresses measure_addrs;
  measure_addrs.weight = [&](const ir::WeightRef& ref, format::PartRole) -> std::uint64_t {
    const auto it = weight_addrs.find(ref);
    return it != weight_addrs.end() ? it->second : 0;
  };
  measure_addrs.activations = 0;
  measure_addrs.activation_bytes = 0;
  measure_addrs.activation_alignment = 256;
  measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

  const auto choices = kg::DeviceChoicesOf(env.launch());
  const GraphBuildIO step_io{
      .graph = graph->graph(),
      .inputs = graph->graph().inputs(),
      .outputs = graph->graph().outputs(),
      .weights = graph->weights(),
  };
  auto measured = kg::LowerStep({*plan, step_io, measure_addrs}, env.registry(), choices);
  ASSERT_TRUE(measured.has_value())
      << sc.ref.kind << " (" << sc.label << "): " << measured.error().detail;

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;

  auto lowered = kg::LowerStep({*plan, step_io, bound_addrs}, env.registry(), choices);
  ASSERT_TRUE(lowered.has_value())
      << sc.ref.kind << " (" << sc.label << "): " << lowered.error().detail;

  // A causal 3-D kernel's first frame: conv.spatial with a temporal_kernel.
  const bool temporal = sc.ref.kind == "conv.spatial" && sc.ref.Find("temporal_kernel") != nullptr;
  if (temporal) {
    ASSERT_EQ(lowered->plan.steps.size(), 1U);
    EXPECT_EQ(lowered->plan.steps.front().implementation, kg::kConv2dStridedName);
    ASSERT_EQ(lowered->plan.steps.front().nodes.size(), 1U);
    const ggml_tensor* custom = lowered->plan.steps.front().nodes.front();
    EXPECT_EQ(custom->op, GGML_OP_CUSTOM);
    ASSERT_NE(custom->src[0], nullptr);
    ASSERT_NE(custom->src[0]->view_src, nullptr);
    EXPECT_GT(custom->src[0]->nb[2],
              custom->src[0]->nb[1] * static_cast<std::uint64_t>(custom->src[0]->ne[1]));
  }
  if (sc.ref.kind == "conv.spatial" && !temporal) {
    ASSERT_FALSE(lowered->plan.steps.empty());
    if (sc.ref.Find("paired") != nullptr) {
      // Its kernels converted to F32 and summed first, then one convolution
      // (a patch embedding's: strided by its kernel).
      EXPECT_TRUE(std::ranges::any_of(lowered->plan.steps, [](const auto& step) {
        return step.implementation == kg::kConv2dStridedName ||
               step.implementation == "ggml.conv2d.f32";
      }));
    } else {
      EXPECT_EQ(lowered->plan.steps.front().implementation, "ggml.conv2d.f32");
    }
  }

  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto it = input_bytes.find(slot.tensor.v);
    ASSERT_NE(it, input_bytes.end());
    ASSERT_EQ(it->second.size(), slot.bytes);
    mem.Upload(slot.device_address, it->second);
  }

  std::vector<float> initial_gpu_output;
  if (!lowered->plan.steps.empty()) {
    auto bound = kg::BoundGraph::Bind(env.registry(), lowered->plan);
    ASSERT_TRUE(bound.has_value())
        << sc.ref.kind << " (" << sc.label << "): " << bound.error().detail;
    auto gpu_ran = bound->Run(env.launch());
    ASSERT_TRUE(gpu_ran.has_value())
        << sc.ref.kind << " (" << sc.label << "): " << gpu_ran.error().detail;
    env.Finish();
    ASSERT_FALSE(lowered->keep.empty());
    initial_gpu_output = mem.ReadTensorValues(lowered->keep[0]);

    if (temporal) {
      std::vector<float> changed = input_f;
      for (float& value : changed) value += 0.125F;
      ASSERT_TRUE(exec->BindValues(graph->graph().inputs()[0], changed));
      const auto replay_input_span = exec->Bytes(graph->graph().inputs()[0]);
      const std::vector<std::byte> replay_input(replay_input_span.begin(), replay_input_span.end());
      bool uploaded = false;
      for (const kn::InputSlot& slot : lowered->inputs) {
        if (slot.tensor != graph->graph().inputs()[0]) continue;
        ASSERT_EQ(slot.bytes, replay_input.size());
        mem.Upload(slot.device_address, replay_input);
        uploaded = true;
      }
      ASSERT_TRUE(uploaded);
      auto replay = bound->Run(env.launch());
      ASSERT_TRUE(replay.has_value()) << sc.ref.kind << " replay: " << replay.error().detail;
      env.Finish();

      std::vector<double> changed_double(changed.begin(), changed.end());
      SpatialRefIO replay_oracle{
          .instance = instance,
          .shape = sc.owner.shape,
          .input = changed_double,
          .kernel = roles[0],
          .bias = roles[1],
          .output = {},
          .auxiliary = aux_d,
          .auxiliary_shape = aux_shape,
          .carry = carry_d,
          .carry_shape = carry_shape,
      };
      auto replay_reference = RunSpatialReference(replay_oracle);
      ASSERT_TRUE(replay_reference.has_value()) << replay_reference.error();
      const auto replay_output = mem.ReadTensorValues(lowered->keep[0]);
      EXPECT_LE(Gap(replay_output, replay_oracle.output), sc.tolerance) << sc.ref.kind << " replay";
      for (const auto& [ref, address] : weight_addrs)
        EXPECT_EQ(mem.DownloadBytes(address, original_weight_bytes.at(ref).size()),
                  original_weight_bytes.at(ref))
            << "source weight changed during replay";
    }
  }

  ASSERT_FALSE(lowered->keep.empty());
  const std::vector<float> got =
      initial_gpu_output.empty() ? mem.ReadTensorValues(lowered->keep[0]) : initial_gpu_output;
  EXPECT_LE(Gap(got, oracle.output), sc.tolerance)
      << sc.ref.kind << " (" << sc.label << ") actual[0]=" << (got.empty() ? 0.0F : got[0])
      << " expected[0]=" << (oracle.output.empty() ? 0.0 : oracle.output[0]);
}

TEST(ComponentsCatalogGpuTest, GenericQsaIndexerUsesSelectedProductionPlanAndPrimitiveReplay) {
  using namespace test_catalog;
  for (const auto [dim, heads] : {std::pair{96, 3}, {160, 7}, {640, 5}}) {
    for (const bool joined : {false, true}) {
      CatalogTokenCase tc{
          .label = std::format("indexer-{}x{}-joined-{}", dim, heads, joined),
          .ref = MakeRef(
              "attention.qsa", 1,
              {P("budget", I(4)), P("eps", R(1e-6)), P("head_dim", I(256)), P("heads", I(4)),
               P("indexer", N("fused")), P("indexer_dim", I(dim)), P("indexer_heads", I(heads)),
               P("kv_heads", I(2)), P("ratio", I(4)), P("rope_base", R(10000.0)),
               P("rope_dims", I(64)), P("rope_sections", L({11, 11, 10, 0}))}),
          .stage = {.width = 64, .context = 256, .streams = 4},
          .cells = {256, 256, 256, 64},
          .shape = {.phase = pl::Phase::kPrefill,
                    .segments = joined ? std::vector{Seg(0, 3, 0, 256, 3), Seg(1, 5, 0, 256, 5)}
                                       : std::vector{Seg(0, 20, 0, 256, 20)}}};
      auto instance = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
      ASSERT_TRUE(instance);
      auto shapes = instance->def->shapes(*instance);
      ASSERT_TRUE(shapes);
      tc.formats.resize(instance->def->roles.size());
      for (const auto& role : *shapes)
        tc.formats[role.role] = MakeRoleFormat(role, Encoding::kF32, tc.table_rows);
      SCOPED_TRACE(tc.label);
      RunCatalogTokenGpuCase(tc, true);
    }
  }
}

TEST(ComponentsCatalogGpuTest, EveryCatalogComponentAndFormatMatchesCpuReferenceOnGpu) {
  const auto token_recipes = CatalogTokenRecipes();
  const auto spatial_recipes = CatalogSpatialRecipes();

  std::set<std::pair<std::string_view, std::uint32_t>> covered;
  for (const CatalogTokenRecipe& recipe : token_recipes) {
    ASSERT_FALSE(recipe.cases.empty()) << recipe.kind;
    covered.emplace(recipe.kind, recipe.version);
    for (const CatalogTokenCase& tc : recipe.cases) {
      SCOPED_TRACE(std::format("{}/{} ({} parameters, first segment past {})", tc.ref.kind,
                               tc.label, tc.ref.params.size(),
                               tc.shape.segments.empty() ? 0 : tc.shape.segments[0].past));
      RunCatalogTokenGpuCase(tc);
    }
  }
  for (const CatalogSpatialRecipe& recipe : spatial_recipes) {
    ASSERT_FALSE(recipe.cases.empty()) << recipe.kind;
    covered.emplace(recipe.kind, recipe.version);
    for (const CatalogSpatialCase& sc : recipe.cases) {
      SCOPED_TRACE(std::string(sc.ref.kind) + "/" + sc.label);
      RunCatalogSpatialGpuCase(sc);
    }
  }

  for (const ComponentDef* def : Catalog()) {
    ASSERT_NE(def, nullptr);
    EXPECT_TRUE(covered.contains({def->kind, def->version}))
        << "Component " << def->kind << " v" << def->version
        << " is missing from ComponentsCatalogGpuTest";
  }
}

void RunScanGpuCase(std::uint64_t sk, std::uint64_t sv, std::uint64_t qk_heads, std::uint64_t heads,
                    std::uint64_t rows, bool ssd, bool channelwise_g, bool expect_fused = true) {
  auto& env = CatalogGpuEnvironment::Instance();
  DeviceBufferScope mem{env.execution(), env.stream(), {}};

  const auto f32 = [](std::initializer_list<std::uint64_t> dims) {
    format::Shape s{};
    s.rank = static_cast<std::uint8_t>(dims.size());
    std::size_t idx = 0;
    for (std::uint64_t d : dims) s.ne[idx++] = d;
    for (; idx < 4; ++idx) s.ne[idx] = 1;
    return ir::Dense(Encoding::kF32, s);
  };

  const std::uint64_t g_ch = channelwise_g ? sk : 1;
  ir::Builder b;
  b.SetOwner(0);
  const ir::TensorId q_id = b.Input(f32({sk, qk_heads, rows}));
  const ir::TensorId k_id = b.Input(f32({sk, qk_heads, rows}));
  const ir::TensorId v_id = b.Input(f32({sv, heads, rows}));
  const ir::TensorId g_id = b.Input(f32({g_ch, heads, rows}));
  const ir::TensorId beta_id = b.Input(f32({1, heads, rows}));
  const ir::TensorId state_id = b.Input(f32({sk, sv, heads}));

  ir::Outputs scan_out{};
  if (ssd) {
    const std::array<ir::TensorId, 6> srcs{q_id, k_id, v_id, g_id, beta_id, state_id};
    scan_out = b.Fused(ir::FusedKind::kSsmScan, srcs, ir::SsmScanParams{});
  } else {
    scan_out = b.GatedDeltaNet(q_id, k_id, v_id, g_id, beta_id, state_id);
  }
  b.Output(scan_out[0]);
  b.Output(scan_out[1]);
  auto g_res = std::move(b).Finish();
  ASSERT_TRUE(g_res.has_value());
  const ir::Graph& g = *g_res;

  std::mt19937 rng(static_cast<std::uint32_t>(sk * 131 + sv * 17 + qk_heads * 7 + heads * 3 +
                                              (ssd ? 1 : 0) + (channelwise_g ? 2 : 0)));
  std::uniform_real_distribution<float> dist(-0.35F, 0.35F);

  std::vector<float> q_val(sk * qk_heads * rows);
  std::vector<float> k_val(sk * qk_heads * rows);
  std::vector<float> v_val(sv * heads * rows);
  std::vector<float> g_val(g_ch * heads * rows);
  std::vector<float> beta_val(heads * rows);
  std::vector<float> state_val(sk * sv * heads);

  // Give each qk_head group distinct scale/offset so group mis-indexing is unmistakable.
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t gh = 0; gh < qk_heads; ++gh) {
      const float group_bias = static_cast<float>(gh + 1) * 0.25F;
      for (std::uint64_t j = 0; j < sk; ++j) {
        q_val[(r * qk_heads + gh) * sk + j] =
            dist(rng) + group_bias * ((j % 2 == 0) ? 1.0F : -0.7F);
        k_val[(r * qk_heads + gh) * sk + j] =
            dist(rng) + group_bias * ((j % 2 == 0) ? 0.8F : -1.1F);
      }
    }
  }
  for (float& x : v_val) x = dist(rng);
  // Give each channel j a distinct decay rate so scalar g[0] mis-indexing is unmistakable.
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t h = 0; h < heads; ++h) {
      for (std::uint64_t j = 0; j < g_ch; ++j) {
        const float ch_slope =
            channelwise_g ? (-0.05F - 1.6F * static_cast<float>(j) /
                                          static_cast<float>(std::max<std::uint64_t>(1, g_ch - 1)))
                          : -0.35F;
        g_val[(r * heads + h) * g_ch + j] = ch_slope + 0.05F * dist(rng);
      }
      beta_val[r * heads + h] =
          ssd ? (0.4F + 0.2F * std::abs(dist(rng))) : (0.25F + 0.5F * std::abs(dist(rng)));
    }
  }
  for (float& x : state_val) x = 0.4F * dist(rng);

  // Independent FP64 oracle for (1) correct contiguous/modulo group + channelwise decay,
  // (2) buggy modulo group for SSD, and (3) buggy scalar g[0] decay.
  const auto run_oracle = [&](bool force_modulo_group, bool force_scalar_g0) {
    std::vector<double> st(state_val.begin(), state_val.end());
    std::vector<double> out(sv * heads * rows, 0.0);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t h = 0; h < heads; ++h) {
        const std::uint64_t gh =
            (ssd && !force_modulo_group) ? (h / (heads / qk_heads)) : (h % qk_heads);
        double* s_h = st.data() + h * sk * sv;
        const float* q_hr = q_val.data() + (r * qk_heads + gh) * sk;
        const float* k_hr = k_val.data() + (r * qk_heads + gh) * sk;
        const float* v_hr = v_val.data() + (r * heads + h) * sv;
        const float* g_hr = g_val.data() + (r * heads + h) * g_ch;
        const double b_hr = beta_val[r * heads + h];
        double* out_hr = out.data() + (r * heads + h) * sv;

        for (std::uint64_t i = 0; i < sv; ++i) {
          double acc = 0.0;
          if (ssd) {
            for (std::uint64_t j = 0; j < sk; ++j) {
              const std::uint64_t gj = (!channelwise_g || force_scalar_g0) ? 0 : j;
              const double decay = std::exp(static_cast<double>(g_hr[gj]));
              s_h[i * sk + j] =
                  decay * s_h[i * sk + j] + b_hr * static_cast<double>(k_hr[j]) * v_hr[i];
              acc += s_h[i * sk + j] * static_cast<double>(q_hr[j]);
            }
          } else {
            double pred = 0.0;
            for (std::uint64_t j = 0; j < sk; ++j) {
              const std::uint64_t gj = (!channelwise_g || force_scalar_g0) ? 0 : j;
              const double decay = std::exp(static_cast<double>(g_hr[gj]));
              s_h[i * sk + j] *= decay;
              pred += s_h[i * sk + j] * static_cast<double>(k_hr[j]);
            }
            const double delta = b_hr * (static_cast<double>(v_hr[i]) - pred);
            for (std::uint64_t j = 0; j < sk; ++j) {
              s_h[i * sk + j] += static_cast<double>(k_hr[j]) * delta;
              acc += s_h[i * sk + j] * static_cast<double>(q_hr[j]);
            }
          }
          out_hr[i] = ssd ? acc : (acc / std::sqrt(static_cast<double>(sk)));
        }
      }
    }
    return std::pair{std::move(out), std::move(st)};
  };

  const auto [want_out, want_state] = run_oracle(false, false);

  const std::vector<ir::TensorId> staged(g.inputs().begin(), g.inputs().end());
  auto plan =
      pl::Plan(g.Clone(), env.registry(), {.device_class = "sm_121", .arch = 121}, pl::Policy{},
               {.staged = staged,
                .written = kg::WrittenBytes,
                .within = kg::WithinRoot,
                .activation_alignment = 256,
                .alignment_staged = staged});
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;

  kn::Addresses measure_addrs;
  measure_addrs.activations = 0;
  measure_addrs.activation_bytes = 0;
  measure_addrs.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(env.launch());
  const GraphBuildIO step_io{
      .graph = g,
      .inputs = g.inputs(),
      .outputs = g.outputs(),
      .weights = {},
  };
  auto measured = kg::LowerStep({*plan, step_io, measure_addrs}, env.registry(), choices);
  ASSERT_TRUE(measured.has_value()) << measured.error().detail;

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;

  auto lowered = kg::LowerStep({*plan, step_io, bound_addrs}, env.registry(), choices);
  ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

  bool found_fused = false;
  for (const kg::PlanStep& ps : lowered->plan.steps) {
    const std::string_view impl = ps.implementation;
    if (impl == kg::kSsmScanName || impl == kg::kGdnRectName ||
        impl == kg::kGatedDeltaNetColumnsName || impl == kg::kGatedDeltaNetLanesName ||
        impl == kg::kGatedDeltaNetChunkedName || impl == kg::kKdaStepName ||
        impl == kg::kKdaChunkName || impl == kg::kKdaFusedStepName ||
        impl == kg::kKdaFusedChunkName) {
      found_fused = true;
    }
  }
  EXPECT_EQ(found_fused, expect_fused)
      << "sk=" << sk << " sv=" << sv << " ssd=" << ssd << " channelwise_g=" << channelwise_g;

  const auto upload_floats = [&](ir::TensorId tid, std::span<const float> vals) {
    for (const kn::InputSlot& slot : lowered->inputs) {
      if (slot.tensor == tid) {
        ASSERT_EQ(slot.bytes, vals.size() * sizeof(float));
        mem.Upload(slot.device_address, std::as_bytes(vals));
        return;
      }
    }
    FAIL() << "Missing input slot for tensor " << tid.v;
  };
  upload_floats(q_id, q_val);
  upload_floats(k_id, k_val);
  upload_floats(v_id, v_val);
  upload_floats(g_id, g_val);
  upload_floats(beta_id, beta_val);
  upload_floats(state_id, state_val);

  auto bound = kg::BoundGraph::Bind(env.registry(), lowered->plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;
  auto gpu_ran = bound->Run(env.launch());
  ASSERT_TRUE(gpu_ran.has_value()) << gpu_ran.error().detail;
  env.Finish();

  ASSERT_EQ(lowered->keep.size(), 2U);
  const std::vector<float> got_out = mem.ReadTensorValues(lowered->keep[0]);
  const std::vector<float> got_state = mem.ReadTensorValues(lowered->keep[1]);

  double out_norm = 0.0;
  for (float v : got_out) out_norm += static_cast<double>(v) * v;
  EXPECT_GT(out_norm, 1e-4) << "sk=" << sk << " produced all-zero output";

  EXPECT_LE(Gap(got_out, want_out), 1e-4)
      << "sk=" << sk << " sv=" << sv << " ssd=" << ssd << " channelwise=" << channelwise_g;
  EXPECT_LE(Gap(got_state, want_state), 1e-4)
      << "sk=" << sk << " sv=" << sv << " ssd=" << ssd << " channelwise=" << channelwise_g;

  if (ssd && qk_heads > 1 && heads > qk_heads) {
    const auto [wrong_mod_out, _] = run_oracle(true, false);
    EXPECT_GT(Gap(got_out, wrong_mod_out), 1e-2)
        << "Contiguous group test must distinguish h/(heads/groups) from h%groups";
  }
  if (channelwise_g && sk > 1) {
    const auto [wrong_scalar_out, _] = run_oracle(false, true);
    EXPECT_GT(Gap(got_out, wrong_scalar_out), 1e-2)
        << "Channelwise decay test must distinguish g[j] from scalar g[0]";
  }
}

// MLA-MHA: attention.mla at its production head geometries, its prompt segments forced into each
// form (components/step.h MlaPrefill), planned, lowered and run on the device against the
// component's independent FP64 reference: K 320 / V 256 (Mistral Small 4: latent 256 + rotary 64,
// 32 heads, merged kv_b; expanded K 128 / V 128) and K 576 / V 512 (GLM-4.7-Flash: latent 512 +
// rotary 64, 20 heads, split k_b / v_b (Q8_0); expanded K 256 / V 256). A chunk from the start (512
// rows over 512 cells) and one at depth (512 rows after 512 cells of random latents). Both forms
// round Q, K, V and the probabilities to F16 in their tensor-core kernels. The expanded form is
// held to the pre-registered 4e-3 of the largest output (docs/experiments/m35-mla-mha/prereg.json);
// the incumbent absorbed form keeps the GPU catalog's 2e-2, because its production kernel itself
// measured 1.2e-2 at 576/512 on this fixture (GB10 job mlamha-ut1, sm_86 likewise; the expanded
// form 2.9e-3 there). The plan's attention kernels show the form: mma_mla absorbed, the group-one
// MMA expanded.
TEST(ComponentsCatalogGpuTest, MlaExpandedAndAbsorbedPrefillMatchFp64AtProductionHeads) {
  using test_catalog::B;
  using test_catalog::I;
  using test_catalog::MakeRef;
  using test_catalog::MakeRoleFormat;
  using test_catalog::N;
  using test_catalog::P;
  using test_catalog::R;
  using test_catalog::Seg;
  struct Geometry {
    const char* name;
    std::int64_t heads, kv_lora, rope, nope, v;
    bool split;
  };
  for (const Geometry& g : {Geometry{"320/256", 32, 256, 64, 64, 128, false},
                            Geometry{"576/512", 20, 512, 64, 192, 256, true}}) {
    // Split k_b and v_b in Q8_0 and in MXFP4 (GLM-4.7-Flash's MXFP4_MOE GGUF; slice GLM-MX),
    // which the expanded form decodes to F16 first.
    for (const Encoding kv_b :
         g.split ? std::vector{Encoding::kQ8_0, Encoding::kMxfp4} : std::vector{Encoding::kQ8_0})
      for (const MlaPrefill form : {MlaPrefill::kAbsorbed, MlaPrefill::kExpanded}) {
        for (const bool depth : {false, true}) {
          // F16 cells, then (absorbed only: a Q8_0 cache never expands) Q8_0 cells
          // decoded to F16 beside the same kernel (GLM-F5).
          for (const bool q8_kv : {false, true}) {
            if (q8_kv && form == MlaPrefill::kExpanded) continue;
            SCOPED_TRACE(std::format("{} {} {} {} {}", g.name,
                                     form == MlaPrefill::kExpanded ? "expanded" : "absorbed",
                                     depth ? "depth" : "start", q8_kv ? "q8_0 kv" : "f16 kv",
                                     kv_b == Encoding::kMxfp4 ? "mxfp4 k_b/v_b" : "q8_0 k_b/v_b"));
            CatalogTokenCase tc;
            tc.label = "mla-mha";
            tc.ref = MakeRef(
                "attention.mla", 1,
                {P("placement", N("pre")), P("eps", R(1e-6)), P("heads", I(g.heads)),
                 P("q_lora_rank", I(64)), P("kv_lora_rank", I(g.kv_lora)),
                 P("qk_nope_dim", I(g.nope)), P("qk_rope_dim", I(g.rope)), P("v_dim", I(g.v)),
                 P("rope_base", R(10000.0)), P("split_kv_b", B(g.split)), P("cache", N("latent")),
                 P("kv_encoding", N(q8_kv ? "q8_0" : "f16"))});
            tc.stage = {.width = 64, .context = 4096};
            tc.inputs = {.mla_prefill = form};
            tc.cells = {1024};
            tc.shape = {
                .segments = {depth ? Seg(0, 512, 512, 1024, 512) : Seg(0, 512, 0, 512, 512)}};
            tc.random_state = depth;
            tc.tolerance = form == MlaPrefill::kExpanded ? 4e-3 : 2e-2;
            tc.state_tolerance = 2e-2;
            auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
            ASSERT_TRUE(in.has_value()) << in.error();
            const auto shapes = in->def->shapes(*in);
            ASSERT_TRUE(shapes.has_value());
            tc.formats.assign(in->def->roles.size(), ir::Dense(Encoding::kF32, ir::ShapeOf({1})));
            for (const RoleShape& r : *shapes) {
              const bool split = g.split && r.rank == 3;  // k_b and v_b
              tc.formats[r.role] = MakeRoleFormat(r, split ? kv_b : Encoding::kF32, 0);
            }
            std::vector<std::string> implementations;
            RunCatalogTokenGpuCase(tc, false, &implementations);
            const auto uses = [&](std::string_view name) {
              return std::ranges::any_of(implementations,
                                         [&](const std::string& i) { return i == name; });
            };
            if (form == MlaPrefill::kAbsorbed) {
              EXPECT_TRUE(uses("ggml.flash_attn_ext.mma_mla"));
            } else {
              EXPECT_FALSE(uses("ggml.flash_attn_ext.mma_mla"));
              // A fused multi-head kernel: GGML's group-one MMA, or the FA2 port
              // where its measured band picks it (XM2).
              EXPECT_TRUE(uses("ggml.flash_attn_ext.mma_common") ||
                          uses("llmp.flash_attn_ext.fa2"));
              // Split quantized k_b and v_b decode on the device first.
              if (g.split) EXPECT_TRUE(uses("llmp.kv_decode.f16"));
            }
          }
        }
      }
  }
}

TEST(ComponentsCatalogGpuTest,
     SsmScanAndGdnRectDimensionsGroupsAndChannelwiseDecayMatchIndependentFp64OnGpu) {
  // P1-2: State dimensions sk in {32, 48, 64, 96, 128, 256, 512} for both SSD and GDN rect.
  for (const std::uint64_t sk : {32ULL, 48ULL, 64ULL, 96ULL, 128ULL, 256ULL, 512ULL}) {
    for (const bool ssd : {true, false}) {
      SCOPED_TRACE(std::format("dim_case sk={} ssd={}", sk, ssd));
      RunScanGpuCase(sk, /*sv=*/24, /*qk_heads=*/2, /*heads=*/4, /*rows=*/3, ssd,
                     /*channelwise_g=*/false, /*expect_fused=*/true);
    }
  }

  // P1-3: Multi-group Mamba2 contiguous group indexing h / (heads / groups), including
  // the real Nemotron-H Lightning ratio (64 heads, 8 groups).
  RunScanGpuCase(/*sk=*/64, /*sv=*/32, /*qk_heads=*/2, /*heads=*/8, /*rows=*/3, /*ssd=*/true,
                 /*channelwise_g=*/false, /*expect_fused=*/true);
  RunScanGpuCase(/*sk=*/128, /*sv=*/64, /*qk_heads=*/8, /*heads=*/64, /*rows=*/2, /*ssd=*/true,
                 /*channelwise_g=*/false, /*expect_fused=*/true);

  // P1-4: Channelwise decay g with shape [sk, heads, rows] for both SSD and GDN rect.
  for (const std::uint64_t sk : {48ULL, 64ULL, 128ULL}) {
    for (const bool ssd : {true, false}) {
      SCOPED_TRACE(std::format("channelwise_case sk={} ssd={}", sk, ssd));
      RunScanGpuCase(sk, /*sv=*/32, /*qk_heads=*/2, /*heads=*/4, /*rows=*/3, ssd,
                     /*channelwise_g=*/true, /*expect_fused=*/true);
    }
  }

  // Unsupported sk > 512 (e.g., 768) is rejected by capability predicates and falls back
  // cleanly to primitive decomposition without silently succeeding as a no-op kernel.
  RunScanGpuCase(/*sk=*/768, /*sv=*/16, /*qk_heads=*/2, /*heads=*/4, /*rows=*/2, /*ssd=*/true,
                 /*channelwise_g=*/false, /*expect_fused=*/false);
}

TEST(ComponentsCatalogGpuTest, SsmScanChunkedPrefillMatchesIndependentFp64OnGpu) {
  // Exact 64-token chunk, partial tail chunk (65), and multi-chunk (192) over
  // sk = 128, sv = 64 and sv = 128 with multi-group contiguous head assignment.
  for (const std::uint64_t rows : {64ULL, 65ULL, 192ULL}) {
    SCOPED_TRACE(std::format("chunked_ssd rows={}", rows));
    RunScanGpuCase(/*sk=*/128, /*sv=*/64, /*qk_heads=*/4, /*heads=*/16, rows, /*ssd=*/true,
                   /*channelwise_g=*/false, /*expect_fused=*/true);
  }
  RunScanGpuCase(/*sk=*/128, /*sv=*/128, /*qk_heads=*/2, /*heads=*/8, /*rows=*/130, /*ssd=*/true,
                 /*channelwise_g=*/false, /*expect_fused=*/true);
}

TEST(ComponentsCatalogGpuTest, Mamba2PrefillAndDecodeFusionsMatchIndependentFp64OnGpu) {
  using test_catalog::B;
  using test_catalog::I;
  using test_catalog::MakeRef;
  using test_catalog::MakeRoleFormat;
  using test_catalog::N;
  using test_catalog::P;
  using test_catalog::R;
  using test_catalog::Seg;

  const auto run_case = [&](std::string label, std::int64_t groups, bool conv_bias,
                            std::vector<planner::Segment> segments, bool random_state,
                            std::initializer_list<std::string_view> required_impls,
                            std::initializer_list<std::string_view> forbidden_impls) {
    SCOPED_TRACE(label);
    CatalogTokenCase tc;
    tc.label = std::move(label);
    tc.ref = MakeRef("attention.mamba2", 1,
                     {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(8)),
                      P("head_dim", I(64)), P("state_size", I(128)), P("groups", I(groups)),
                      P("conv", I(4)), P("a_log", B(true)), P("conv_bias", B(conv_bias))});
    tc.stage = {.width = 64, .context = 4096};
    tc.cells = {1, 1};
    tc.shape = {.segments = std::move(segments)};
    tc.random_state = random_state;
    tc.tolerance = 2e-3;
    tc.state_tolerance = 2e-3;
    auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value());
    tc.formats.assign(in->def->roles.size(), ir::Dense(Encoding::kF32, ir::ShapeOf({1})));
    for (const RoleShape& r : *shapes) {
      tc.formats[r.role] = MakeRoleFormat(r, Encoding::kF32, 0);
    }
    std::vector<std::string> implementations;
    RunCatalogTokenGpuCase(tc, false, &implementations);
    for (const std::string_view req : required_impls) {
      EXPECT_TRUE(
          std::ranges::any_of(implementations, [&](const std::string& i) { return i == req; }))
          << "missing expected implementation: " << req;
    }
    for (const std::string_view bad : forbidden_impls) {
      EXPECT_FALSE(
          std::ranges::any_of(implementations, [&](const std::string& i) { return i == bad; }))
          << "unexpected unfused implementation: " << bad;
    }
  };

  // 1. Prefill (65 tokens, grouped + conv_bias, non-zero initial state):
  //    must fuse to llmp.ssm.chunk + llmp.ssm.gate_norm.
  run_case("mamba2-prefill-grouped-bias-65", /*groups=*/2, /*conv_bias=*/true,
           {Seg(0, 65, 0, 1, 65)}, /*random_state=*/true, {"llmp.ssm.chunk", "llmp.ssm.gate_norm"},
           {"llmp.ssm.scan"});

  // 2. Prefill (64 tokens, ungrouped + no conv_bias):
  //    must fuse to llmp.ssm.chunk + llmp.ssm.gate_norm.
  run_case("mamba2-prefill-ungrouped-nobias-64", /*groups=*/1, /*conv_bias=*/false,
           {Seg(0, 64, 0, 1, 64)}, /*random_state=*/true, {"llmp.ssm.chunk", "llmp.ssm.gate_norm"},
           {"llmp.ssm.scan"});

  // 3. Single-owner decode (C1, grouped + conv_bias):
  //    must fuse to llmp.ssm.owners_conv_scan + llmp.ssm.gate_norm.
  run_case("mamba2-decode-c1", /*groups=*/2, /*conv_bias=*/true, {Seg(0, 1, 5, 1, 1)},
           /*random_state=*/true, {"llmp.ssm.owners_conv_scan", "llmp.ssm.gate_norm"},
           {"llmp.ssm.scan"});

  // 4. Multi-owner decode (C4, grouped + conv_bias, distinct states per owner):
  //    must fuse all 4 owners into one owners_conv_scan + gate_norm.
  run_case("mamba2-decode-c4", /*groups=*/2, /*conv_bias=*/true,
           {Seg(0, 1, 5, 1, 1), Seg(1, 1, 7, 1, 1), Seg(2, 1, 9, 1, 1), Seg(3, 1, 11, 1, 1)},
           /*random_state=*/true, {"llmp.ssm.owners_conv_scan", "llmp.ssm.gate_norm"},
           {"llmp.ssm.scan"});
}

TEST(ComponentsCatalogGpuTest, KdaProductionHeadDimAndMlaNoPeMatchFp64OnGpu) {
  using test_catalog::B;
  using test_catalog::I;
  using test_catalog::MakeRef;
  using test_catalog::MakeRoleFormat;
  using test_catalog::N;
  using test_catalog::P;
  using test_catalog::R;
  using test_catalog::Seg;

  // 1. attention.kda v1 at Kimi-Linear's production head_dim = 128, conv = 4, sigmoid output gate,
  // verifying the selected KDA recurrence on GPU against the FP64 CPU reference.
  for (const bool decode : {false, true}) {
    SCOPED_TRACE(decode ? "kda_128_decode" : "kda_128_prefill");
    CatalogTokenCase tc;
    tc.label = decode ? "kda-128-decode" : "kda-128-prefill";
    tc.ref = MakeRef("attention.kda", 1,
                     {P("placement", N("pre")), P("output_gate", N("sigmoid")), P("eps", R(1e-5)),
                      P("heads", I(4)), P("head_dim", I(128)), P("conv", I(4)), P("f_rank", I(32)),
                      P("g_rank", I(32)), P("a_log", B(false))});
    tc.stage = {.width = 64, .context = 4096, .streams = 4, .folds = test_catalog::KdaFolds()};
    tc.cells = {1, 1};
    tc.shape = {.segments = decode ? std::vector{Seg(0, 1, 3, 1, 1)}
                                   : std::vector{Seg(0, 4, 0, 1, 4), Seg(1, 2, 0, 1, 2)}};
    tc.random_state = decode;
    tc.tolerance = 2e-3;
    tc.state_tolerance = 2e-3;
    auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value());
    tc.formats.assign(in->def->roles.size(), ir::Dense(Encoding::kF32, ir::ShapeOf({1})));
    for (const RoleShape& r : *shapes) {
      tc.formats[r.role] = MakeRoleFormat(r, Encoding::kF32, 0);
    }
    std::vector<std::string> implementations;
    RunCatalogTokenGpuCase(tc, false, &implementations);
    EXPECT_TRUE(std::ranges::any_of(implementations, [decode](const std::string& i) {
      if (decode && (i == kg::kKdaOwnersStepName || i == kg::kKdaOwnersStepFusedName)) return true;
      return i == kg::kKdaStepName || i == kg::kKdaChunkName || i == kg::kKdaFusedStepName ||
             i == kg::kKdaFusedChunkName || i == "ggml.gated_delta_net";
    })) << ::testing::PrintToString(implementations);
  }

  // 2. attention.mla v1 at Kimi-Linear's NoPE split-k_b/v_b geometry (q_lora_rank = 0,
  // kv_lora_rank = 512, qk_nope_dim = 128, qk_rope_dim = 64, v_dim = 128, nope = true, Q8_0).
  for (const bool decode : {false, true}) {
    SCOPED_TRACE(decode ? "mla_nope_decode" : "mla_nope_prefill");
    CatalogTokenCase tc;
    tc.label = decode ? "mla-nope-decode" : "mla-nope-prefill";
    tc.ref = MakeRef(
        "attention.mla", 1,
        {P("placement", N("pre")), P("eps", R(1e-5)), P("heads", I(4)), P("q_lora_rank", I(0)),
         P("kv_lora_rank", I(512)), P("qk_nope_dim", I(128)), P("qk_rope_dim", I(64)),
         P("v_dim", I(128)), P("rope_base", R(10000.0)), P("split_kv_b", B(true)),
         P("nope", B(true)), P("cache", N("latent")), P("kv_encoding", N("f16"))});
    tc.stage = {.width = 64, .context = 4096};
    tc.cells = {256};
    tc.shape = {.segments = {decode ? Seg(0, 1, 5, 256, 1) : Seg(0, 4, 0, 256, 4)}};
    tc.random_state = decode;
    tc.tolerance = 2e-2;
    tc.state_tolerance = 2e-2;
    auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
    ASSERT_TRUE(in.has_value()) << in.error();
    const auto shapes = in->def->shapes(*in);
    ASSERT_TRUE(shapes.has_value());
    tc.formats.assign(in->def->roles.size(), ir::Dense(Encoding::kF32, ir::ShapeOf({1})));
    for (const RoleShape& r : *shapes) {
      const bool split = r.rank == 3;
      tc.formats[r.role] = MakeRoleFormat(r, split ? Encoding::kQ8_0 : Encoding::kF32, 0);
    }
    RunCatalogTokenGpuCase(tc, false);
  }
}

}  // namespace

TEST(ComponentsCatalogGpuTest, KdaFusedPipelineEndToEndMatchesReferenceOnGpu) {
  namespace md = llmp::model;
  namespace sp = llmp::spec;
  namespace co = llmp::components;

  const auto gpu_facts = llmp::providers::QueryDeviceFacts(0);
  ASSERT_TRUE(gpu_facts.has_value());
  const pl::DeviceFacts plan_facts{
      .device_class = std::format("sm_{}", gpu_facts->architecture),
      .arch = gpu_facts->architecture / 10U,
      .features = gpu_facts->bf16_mma ? std::uint32_t{ex::Feature::kBf16Mma} : 0U};

  constexpr std::uint32_t kContext = 256;
  constexpr std::uint32_t kMaxRows = 64;
  constexpr std::uint64_t kExtent = 256;
  constexpr std::uint64_t kWidth =
      256;  // >= 256 so [f_a, beta, g_a] hit llmp.mul_mat.bf16_siblings
  constexpr std::uint64_t kVocab = 64;
  constexpr std::uint64_t kHeads = 4;
  constexpr std::uint64_t kHeadDim = 128;
  constexpr std::uint64_t kHd = kHeads * kHeadDim;
  constexpr std::uint64_t kFRank = 32;
  constexpr std::uint64_t kGRank = 32;
  constexpr std::uint64_t kConv = 4;

  const auto make_t = [](std::string name, Encoding enc,
                         std::initializer_list<std::uint64_t> dims) {
    return co::BoundTensor{
        .name = std::move(name),
        .format = format::TensorFormat{
            .encoding = enc, .layout = format::Layout::kDense, .shape = ir::ShapeOf(dims)}};
  };

  sp::ModelSpec spec;
  spec.version = 1;
  spec.pipeline = sp::PipelineKind::kLlm;
  sp::Stage stage;
  stage.role = sp::StageRole::kTarget;
  stage.context = kContext;
  stage.stream.width = kWidth;
  stage.folds = {"ssm.a_neg_exp"};
  stage.embedding = sp::ComponentRef{
      .kind = "embedding.token", .version = 1, .weights = {{.role = "table", .tensor = "emb"}}};
  stage.heads.final_norm =
      sp::ComponentRef{.kind = "norm.rms",
                       .version = 1,
                       .params = {{.name = "eps", .value = 1e-5}},
                       .weights = {{.role = "weight", .tensor = "final_norm"}}};
  stage.heads.output = sp::ComponentRef{
      .kind = "head.linear", .version = 1, .weights = {{.role = "weight", .tensor = "lm_head"}}};
  stage.layers
      .push_back(
          sp::Layer{
              .components =
                  {
                      sp::ComponentRef{
                          .kind = "attention.kda",
                          .version = 1,
                          .params =
                              {
                                  {.name = "placement", .value = std::string("pre")},
                                  {.name = "output_gate", .value = std::string("sigmoid")},
                                  {.name = "eps", .value = 1e-5},
                                  {.name = "qk_eps", .value = 1e-6},
                                  {.name = "heads", .value = static_cast<std::int64_t>(kHeads)},
                                  {.name = "head_dim",
                                   .value =
                                       static_cast<std::int64_t>(kHeadDim)},
                                  {.name = "conv", .value = static_cast<std::int64_t>(kConv)},
                                  {.name = "f_rank", .value = static_cast<std::int64_t>(kFRank)},
                                  {.name = "g_rank", .value = static_cast<std::int64_t>(kGRank)},
                                  {.name = "a_log", .value = false},
                                  {.name = "fused_qkv", .value = true},
                                  {.name = "gate_lower_bound", .value = -5.0},
                              },
                          .weights =
                              {
                                  {.role = "input_norm", .tensor = "l0.input_norm"},
                                  {.role = "qkv", .tensor = "l0.qkv"},
                                  {.role = "conv", .tensor = "l0.conv"},
                                  {.role = "f_a", .tensor = "l0.f_a"},
                                  {.role = "f_b", .tensor = "l0.f_b"},
                                  {.role = "dt_bias", .tensor = "l0.dt_bias"},
                                  {.role = "a", .tensor = "l0.a"},
                                  {.role = "beta", .tensor = "l0.beta"},
                                  {.role = "g_a", .tensor = "l0.g_a"},
                                  {.role = "g_b", .tensor = "l0.g_b"},
                                  {.role = "norm", .tensor = "l0.norm"},
                                  {.role = "output", .tensor = "l0.out"},
                              },
                      }}});
  spec.stages.push_back(std::move(stage));

  const std::vector<co::BoundTensor> tensors{
      make_t("emb", Encoding::kF16, {kWidth, kVocab}),
      make_t("final_norm", Encoding::kF32, {kWidth}),
      make_t("lm_head", Encoding::kF16, {kWidth, kVocab}),
      make_t("l0.input_norm", Encoding::kF32, {kWidth}),
      make_t("l0.qkv", Encoding::kF16, {kWidth, 3 * kHd}),
      make_t("l0.conv", Encoding::kBF16, {kConv, 3 * kHd}),
      make_t("l0.f_a", Encoding::kF16, {kWidth, kFRank}),
      make_t("l0.f_b", Encoding::kF16, {kFRank, kHd}),
      make_t("l0.dt_bias", Encoding::kF32, {kHd}),
      make_t("l0.a", Encoding::kF32, {kHeads}),
      make_t("l0.beta", Encoding::kF16, {kWidth, kHeads}),
      make_t("l0.g_a", Encoding::kF16, {kWidth, kGRank}),
      make_t("l0.g_b", Encoding::kF16, {kGRank, kHd}),
      make_t("l0.norm", Encoding::kBF16, {kHeadDim}),
      make_t("l0.out", Encoding::kF16, {kHd, kWidth}),
  };

  auto contracts = co::StageContracts(spec, 0);
  ASSERT_TRUE(contracts.has_value()) << contracts.error();
  auto layout = md::Layout(*contracts, kContext, kMaxRows, kExtent);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  const std::vector<std::span<const co::BoundTensor>> tables{tensors};
  const std::vector<const md::StateLayoutDerived*> stages{&*layout};
  const co::Bindings bindings{
      .tensors = tables.at(0), .state = &*layout, .stages = stages, .artifacts = tables};

  auto& env = CatalogGpuEnvironment::Instance();
  DeviceBufferScope mem{env.execution(), env.stream(), {}};

  std::mt19937 rng(202657);
  std::uniform_real_distribution<float> u(-0.4F, 0.4F);
  std::map<std::string, std::vector<std::byte>> encoded_weights;
  std::map<std::string, std::uint64_t> weight_addrs_by_name;
  for (const co::BoundTensor& bt : tensors) {
    const std::uint64_t n_elems = ir::Elements(bt.format.shape);
    std::vector<float> vals(static_cast<std::size_t>(n_elems));
    const bool norm = bt.name.find("norm") != std::string::npos;
    const bool a_weight = bt.name == "l0.a";
    for (float& x : vals) {
      x = a_weight ? -std::exp(u(rng)) : norm ? (1.0F + 0.1F * u(rng)) : (0.35F * u(rng));
    }
    const auto parts = format::PartsOf(bt.format);
    ASSERT_TRUE(parts.has_value());
    std::vector<std::byte> bytes((*parts)[0].bytes);
    ASSERT_TRUE(ref::EncodeRows(bt.format, 0, 0, vals, bytes));
    const std::uint64_t addr = mem.Allocate(bytes.size() + 256);
    mem.Upload(addr, bytes);
    weight_addrs_by_name.emplace(bt.name, addr);
    encoded_weights.emplace(bt.name, std::move(bytes));
  }

  // Allocate independent F32 conv-history (tensor 0) and recurrent (tensor 1) device buffers
  // for slots 0 and 1, seeded with non-zero state so cross-slot isolation and rollbacks are tested.
  std::array<std::array<std::uint64_t, 2>, 2> gpu_state{};
  std::array<std::array<std::vector<std::byte>, 2>, 2> host_state{};
  ASSERT_EQ(layout->items.size(), 2U);
  for (std::size_t slot = 0; slot < 2; ++slot) {
    for (std::size_t ti = 0; ti < 2; ++ti) {
      const auto& item = layout->items[ti];
      const std::uint64_t elems = item.bytes / sizeof(float);
      std::vector<float> init(static_cast<std::size_t>(elems));
      for (float& x : init) x = 0.15F * u(rng);
      host_state[slot][ti].resize(init.size() * sizeof(float));
      std::memcpy(host_state[slot][ti].data(), init.data(), host_state[slot][ti].size());
      gpu_state[slot][ti] = mem.Allocate(host_state[slot][ti].size());
      mem.Upload(gpu_state[slot][ti], host_state[slot][ti]);
    }
  }

  const auto registry = ex::Registry::Create(kg::Implementations()).value();
  const auto choices = kg::DeviceChoicesOf(env.launch());

  using SaveKey = std::tuple<std::uint32_t, std::uint16_t, std::string, std::uint8_t>;
  std::map<SaveKey, std::uint64_t> save_addrs;
  std::map<SaveKey, std::vector<std::byte>> ref_saves;

  const auto bytes_to_f32 = [](std::span<const std::byte> b) {
    std::vector<float> out(b.size() / sizeof(float));
    std::memcpy(out.data(), b.data(), b.size());
    return out;
  };
  const auto expect_close = [](std::span<const float> got, std::span<const float> want, double tol,
                               std::string_view label) {
    ASSERT_EQ(got.size(), want.size()) << label;
    double err2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
      err2 += d * d;
      ref2 += static_cast<double>(want[i]) * static_cast<double>(want[i]);
      max_abs = std::max(max_abs, std::abs(d));
    }
    const double rel = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    EXPECT_LE(rel, tol) << label << " rel_l2=" << rel << " max_abs=" << max_abs;
  };

  struct StepExpectation {
    std::size_t gdn_conv = 0;
    std::size_t gdn_history = 0;
    std::size_t kda_fused_step = 0;
    std::size_t kda_chunk_norm_gate = 0;
    std::size_t kda_conv_chunk_norm_gate = 0;  // gdn.conv + kda.chunk_norm_gate in one launch
    std::size_t gdn_owners_conv = 0;           // equal-row owners' convolution
    std::size_t kda_owners_step = 0;           // equal-row owners' recurrence (fused or not)
    std::size_t gdn_norm_gate = 0;
    std::size_t bf16_siblings = 0;
    std::size_t recurrent_set_rows = 0;
    std::optional<std::int32_t> write_flag;
    std::optional<std::int32_t> state_only_flag;
    bool readonly_state = false;
  };

  const auto run_step = [&](const co::StepGraph& step, const pl::StepShape& shape,
                            std::span<const std::int32_t> tokens, const StepExpectation& want,
                            std::string_view tag) {
    SCOPED_TRACE(tag);
    auto exec = ref::Executor::Create(step.graph);
    ASSERT_TRUE(exec.has_value()) << exec.error().detail;

    std::map<ir::WeightRef, std::uint64_t> step_weights;
    for (const co::StepWeight& w : step.weights) {
      ASSERT_EQ(w.parts.size(), 1U);
      const std::string& wname = w.parts[0].first;
      const auto it = encoded_weights.find(wname);
      ASSERT_NE(it, encoded_weights.end()) << wname;
      const ref::PartView part{.role = w.parts[0].second, .bytes = it->second};
      ASSERT_TRUE(exec->Bind(w.tensor, std::span(&part, 1)));
      step_weights[w.ref] = weight_addrs_by_name.at(wname);
    }
    for (const co::StepState& st : step.state) {
      const std::uint8_t slot = shape.segments.at(st.ref.segment).slot;
      const ref::PartView part{.role = format::PartRole::kData,
                               .bytes = host_state[slot][st.ref.tensor]};
      ASSERT_TRUE(exec->Bind(st.tensor, std::span(&part, 1)));
    }

    std::map<std::uint32_t, std::vector<std::byte>> input_bytes;
    for (const co::StepInput& in : step.inputs) {
      if (in.kind == co::InputKind::kCommitRows) {
        const SaveKey key{in.layer, in.component, in.what, in.segment};
        const auto it = ref_saves.find(key);
        ASSERT_NE(it, ref_saves.end()) << in.what;
        const std::size_t need = ir::Elements(step.graph.tensor(in.tensor).shape()) * sizeof(float);
        ASSERT_GE(it->second.size(), need);
        const ref::PartView part{.role = format::PartRole::kData,
                                 .bytes = std::span(it->second).first(need)};
        ASSERT_TRUE(exec->Bind(in.tensor, std::span(&part, 1)));
      } else {
        auto vals = co::InputValues(in, shape, tokens);
        ASSERT_TRUE(vals.has_value()) << vals.error();
        ASSERT_TRUE(exec->BindInts(in.tensor, *vals));
      }
      const auto b = exec->Bytes(in.tensor);
      ASSERT_FALSE(b.empty());
      input_bytes[in.tensor.v].assign(b.begin(), b.end());
    }

    ASSERT_TRUE(exec->Run().has_value());

    std::vector<ir::TensorId> staged;
    for (const co::StepInput& in : step.inputs) {
      if (in.kind != co::InputKind::kCommitRows) staged.push_back(in.tensor);
    }
    auto plan = pl::Plan(step.graph.Clone(), registry, plan_facts, pl::Policy{},
                         {.capturable = true,
                          .staged = staged,
                          .written = &kg::WrittenBytes,
                          .within = &kg::WithinRoot,
                          .shape = &shape,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    for (const co::CommitSave& s : step.saves) {
      const SaveKey key{s.layer, s.component, s.what, s.segment};
      if (!save_addrs.contains(key)) {
        const std::size_t bytes = ir::Elements(step.graph.tensor(s.tensor).shape()) * sizeof(float);
        save_addrs[key] = mem.Allocate(bytes + 256);
      }
      // Executor::Values resolves view offsets/strides on per-segment views (Executor::Bytes reads
      // from root offset 0 and would alias segment 0 onto segment 1).
      auto sv = exec->Values(s.tensor);
      ASSERT_TRUE(sv.has_value()) << sv.error().detail;
      ref_saves[key].resize(sv->size() * sizeof(float));
      std::memcpy(ref_saves[key].data(), sv->data(), ref_saves[key].size());
    }

    kn::Addresses addrs;
    addrs.weight = [&](const ir::WeightRef& ref, format::PartRole) -> std::uint64_t {
      const auto it = step_weights.find(ref);
      return it != step_weights.end() ? it->second : 0;
    };
    addrs.state = [&](const ir::StateRef& ref) -> std::uint64_t {
      const std::uint8_t slot = shape.segments.at(ref.segment).slot;
      return gpu_state[slot][ref.tensor];
    };
    addrs.save = [&](std::uint32_t layer, std::uint16_t component, std::string_view what,
                     std::uint8_t segment) -> std::uint64_t {
      const auto it = save_addrs.find({layer, component, std::string(what), segment});
      return it != save_addrs.end() ? it->second : 0;
    };
    addrs.activation_alignment = 256;
    addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
    addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

    auto measured = kg::LowerStep({*plan, step, shape, addrs, kContext}, registry, choices);
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;
    addrs.activation_bytes = std::max<std::uint64_t>(measured->extent, 256);
    addrs.activations = mem.Allocate(addrs.activation_bytes);
    auto lowered = kg::LowerStep({*plan, step, shape, addrs, kContext}, registry, choices);
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;

    std::size_t gdn_conv = 0, gdn_history = 0, kda_fused_step = 0, kda_chunk_norm_gate = 0;
    std::size_t kda_conv_chunk_norm_gate = 0, gdn_owners_conv = 0, kda_owners_step = 0;
    std::size_t gdn_norm_gate = 0, bf16_siblings = 0, recurrent_set_rows = 0;
    for (const ggml_tensor* n : lowered->nodes) {
      if (n->op == GGML_OP_SET_ROWS && n->src[0] != nullptr &&
          ggml_nbytes(n->src[0]) >= kHeads * kHeadDim * kHeadDim * 4) {
        ++recurrent_set_rows;
      }
    }
    std::string implementations;  // Names the plan on a count mismatch.
    for (const kg::PlanStep& ls : lowered->plan.steps) {
      implementations.append(ls.implementation).append(" ");
      if (ls.implementation == kg::kGdnConvName) {
        ++gdn_conv;
      } else if (ls.implementation == kg::kGdnHistoryName) {
        ++gdn_history;
      } else if (ls.implementation == kg::kKdaFusedStepName) {
        ++kda_fused_step;
        if (want.write_flag) EXPECT_EQ(kg::LlmpOpInt(ls.nodes[0], 0), *want.write_flag);
        if (want.state_only_flag) EXPECT_EQ(kg::LlmpOpInt(ls.nodes[0], 1), *want.state_only_flag);
      } else if (ls.implementation == kg::kKdaChunkNormGateName) {
        ++kda_chunk_norm_gate;
        if (want.write_flag) EXPECT_EQ(kg::LlmpOpInt(ls.nodes[0], 0), *want.write_flag);
        if (want.state_only_flag) EXPECT_EQ(kg::LlmpOpInt(ls.nodes[0], 1), *want.state_only_flag);
      } else if (ls.implementation == kg::kKdaConvDecayChunkNormGateName) {
        // Nodes {conv, [decay,] chunk, norm_gate}: the chunk carries the flags.
        ++kda_conv_chunk_norm_gate;
        ASSERT_GE(ls.nodes.size(), 3U);
        const ggml_tensor* chunk = ls.nodes[ls.nodes.size() - 2];
        if (want.write_flag) EXPECT_EQ(kg::LlmpOpInt(chunk, 0), *want.write_flag);
        if (want.state_only_flag) EXPECT_EQ(kg::LlmpOpInt(chunk, 1), *want.state_only_flag);
      } else if (ls.implementation == kg::kGdnOwnersConvName) {
        ++gdn_owners_conv;
      } else if (ls.implementation == kg::kKdaOwnersStepName ||
                 ls.implementation == kg::kKdaOwnersStepFusedName) {
        ++kda_owners_step;
      } else if (ls.implementation == kg::kGdnNormGateName) {
        ++gdn_norm_gate;
      } else if (ls.implementation == kg::kMulMatBf16Siblings) {
        ++bf16_siblings;
      }
    }
    EXPECT_EQ(gdn_conv, want.gdn_conv) << implementations;
    EXPECT_EQ(gdn_history, want.gdn_history) << implementations;
    EXPECT_EQ(kda_fused_step, want.kda_fused_step) << implementations;
    EXPECT_EQ(kda_chunk_norm_gate, want.kda_chunk_norm_gate) << implementations;
    EXPECT_EQ(kda_conv_chunk_norm_gate, want.kda_conv_chunk_norm_gate) << implementations;
    EXPECT_EQ(gdn_owners_conv, want.gdn_owners_conv) << implementations;
    EXPECT_EQ(kda_owners_step, want.kda_owners_step) << implementations;
    EXPECT_EQ(gdn_norm_gate, want.gdn_norm_gate) << implementations;
    EXPECT_EQ(bf16_siblings, want.bf16_siblings) << implementations;
    EXPECT_EQ(recurrent_set_rows, want.recurrent_set_rows);

    for (const kn::InputSlot& slot : lowered->inputs) {
      mem.Upload(slot.device_address, input_bytes.at(slot.tensor.v));
    }

    std::array<std::array<std::vector<std::byte>, 2>, 2> pre_verify_gpu;
    if (want.readonly_state) {
      for (std::size_t slot = 0; slot < 2; ++slot) {
        for (std::size_t ti = 0; ti < 2; ++ti) {
          pre_verify_gpu[slot][ti] =
              mem.DownloadBytes(gpu_state[slot][ti], host_state[slot][ti].size());
        }
      }
    }

    auto bound = kg::BoundGraph::Bind(registry, lowered->plan, lowered->selected);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    ASSERT_TRUE(bound->Run(env.launch()).has_value());
    env.Finish();

    if (step.logits.valid()) {
      std::vector<float> got_logits;
      for (const kn::OutputSlot& out_slot : lowered->outputs) {
        if (out_slot.tensor != step.logits) continue;
        const auto seg_b = mem.DownloadBytes(out_slot.device_address, out_slot.bytes);
        const auto seg_f = bytes_to_f32(seg_b);
        got_logits.insert(got_logits.end(), seg_f.begin(), seg_f.end());
      }
      const std::vector<float> want_logits = bytes_to_f32(exec->Bytes(step.logits));
      expect_close(got_logits, want_logits, 5e-3, "logits");
    }

    if (want.readonly_state) {
      for (std::size_t slot = 0; slot < 2; ++slot) {
        for (std::size_t ti = 0; ti < 2; ++ti) {
          const auto got_b = mem.DownloadBytes(gpu_state[slot][ti], host_state[slot][ti].size());
          EXPECT_EQ(got_b, pre_verify_gpu[slot][ti])
              << "readonly verify modified slot=" << slot << " state=" << ti;
        }
      }
    } else {
      for (const co::StepState& st : step.state) {
        if (!st.written) continue;
        const std::uint8_t slot = shape.segments.at(st.ref.segment).slot;
        const auto ref_b = exec->Bytes(st.tensor);
        const auto got_b = mem.DownloadBytes(gpu_state[slot][st.ref.tensor], ref_b.size());
        expect_close(bytes_to_f32(got_b), bytes_to_f32(ref_b), 2e-3,
                     std::format("slot{}_state{}", slot, st.ref.tensor));
        host_state[slot][st.ref.tensor].assign(ref_b.begin(), ref_b.end());
      }
    }
  };

  // 1. Prefill (T=40 >= 32, slot 0): exercises gdn.conv + gdn.history + kda.chunk_norm_gate
  //    (fused into one kda.conv_decay_chunk_norm_gate launch with BF16 MMA).
  {
    const pl::StepShape prefill{
        .stage = 0,
        .phase = pl::Phase::kPrefill,
        .segments = {{.slot = 0, .rows = 40, .past = 0, .outputs = 1, .want_head = true}}};
    auto step = co::BuildStep(spec, 0, prefill, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    std::vector<std::int32_t> tokens(40);
    for (std::size_t i = 0; i < tokens.size(); ++i)
      tokens[i] = static_cast<std::int32_t>((i * 7 + 3) % kVocab);
    // With BF16 MMA the chunked recurrence also absorbs the convolution
    // (llmp.kda.conv_decay_chunk_norm_gate, 1f6b1ea0).
    run_step(*step, prefill, tokens,
             {.gdn_conv = gpu_facts->bf16_mma ? 0U : 1U,
              .gdn_history = 1,
              .kda_fused_step = gpu_facts->bf16_mma ? 0U : 1U,
              .kda_chunk_norm_gate = 0,
              .kda_conv_chunk_norm_gate = gpu_facts->bf16_mma ? 1U : 0U,
              .gdn_norm_gate = gpu_facts->bf16_mma ? 0U : 1U,
              .bf16_siblings = 0,
              .recurrent_set_rows = 0,
              .write_flag = 0,
              .state_only_flag = 0},
             "prefill_t40");
  }

  // 2. Decode (T=1, slot 0 chained from prefill): exercises the one-owner gdn.owners_conv (its
  //    history included) + kda.owners_step[_fused] + F16 siblings.
  {
    const pl::StepShape decode{
        .stage = 0,
        .phase = pl::Phase::kDecode,
        .segments = {{.slot = 0, .rows = 1, .past = 40, .outputs = 1, .want_head = true}}};
    auto step = co::BuildStep(spec, 0, decode, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    const std::array<std::int32_t, 1> tokens{19};
    run_step(*step, decode, tokens,
             {.gdn_conv = 0,
              .gdn_history = 0,
              .kda_fused_step = 0,
              .kda_chunk_norm_gate = 0,
              .gdn_owners_conv = 1,
              .kda_owners_step = 1,
              .gdn_norm_gate = 1,
              .bf16_siblings = gpu_facts->bf16_mma ? 1U : 0U,
              .recurrent_set_rows = 0,
              // The owners step carries no write or state-only flags.
              .write_flag = std::nullopt,
              .state_only_flag = std::nullopt},
             "decode_t1");
  }

  // 3. Multi-segment kVerify (slot 0 drafted=4, slot 1 drafted=3): read-only fused_step (write=1),
  //    saves written via MakeSaves, BOTH slot 0 & slot 1 GPU states untouched. Its 7 rows pass
  //    the BF16/F16 siblings' measured 4-row SIMT cutoff (652096a2), so no siblings.
  {
    const pl::StepShape verify{
        .stage = 0,
        .phase = pl::Phase::kVerify,
        .segments = {{.slot = 0, .rows = 4, .past = 41, .outputs = 4, .want_head = true},
                     {.slot = 1, .rows = 3, .past = 12, .outputs = 3, .want_head = true}}};
    auto step = co::BuildStep(spec, 0, verify, bindings);
    ASSERT_TRUE(step.has_value()) << step.error();
    const std::array<std::int32_t, 7> tokens{5, 11, 23, 31, 9, 41, 17};
    run_step(*step, verify, tokens,
             {.gdn_conv = 2,
              .gdn_history = 0,
              .kda_fused_step = 2,
              .kda_chunk_norm_gate = 0,
              .gdn_norm_gate = 1,
              .bf16_siblings = 0,
              .recurrent_set_rows = 0,
              .write_flag = 1,
              .state_only_flag = 0,
              .readonly_state = true},
             "verify_multi_owner");
  }

  // 4. Multi-segment Post-Verify BuildCommit (slot 0 kept=2 < 4, slot 1 kept=1 < 3):
  //    gdn.history + state_only kda.fused_step reading verify's GPU saves without tail leakage.
  {
    const pl::StepShape commit_shape{
        .stage = 0,
        .phase = pl::Phase::kVerify,
        .segments = {{.slot = 0, .rows = 2, .past = 41, .outputs = 0, .want_head = false},
                     {.slot = 1, .rows = 1, .past = 12, .outputs = 0, .want_head = false}}};
    auto commit = co::BuildCommit(spec, 0, commit_shape, bindings);
    ASSERT_TRUE(commit.has_value()) << commit.error();
    run_step(*commit, commit_shape, {},
             {.gdn_conv = 0,
              .gdn_history = 2,
              .kda_fused_step = 2,
              .kda_chunk_norm_gate = 0,
              .gdn_norm_gate = 0,
              .bf16_siblings = 0,
              .recurrent_set_rows = 0,
              .write_flag = 0,
              .state_only_flag = 1,
              .readonly_state = false},
             "commit_multi_owner_partial");
  }
}

TEST(ComponentsCatalogGpuTest, SelectorWalkFullVocabSoftmaxConfidenceMatchesCpuReferenceOnGpu) {
  std::size_t checked = 0;
  for (const CatalogTokenRecipe& recipe : CatalogTokenRecipes()) {
    for (const CatalogTokenCase& tc : recipe.cases) {
      if (!test_catalog::SelectorWalkChecked(tc)) continue;
      SCOPED_TRACE(std::format("{}/{}", tc.ref.kind, tc.label));
      RunCatalogTokenGpuCase(tc);
      ++checked;
    }
  }
  EXPECT_GT(checked, 0U);
}

}  // namespace llmp::components
