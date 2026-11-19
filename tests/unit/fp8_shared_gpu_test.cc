// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XM1: block-FP8 sibling products of one input share one activation
// quantization, through the real decode selected source, planner and step
// program: the q/k/v + residual + gate/up graph of
// decode_selected_products_test (Fp8SiblingProductsShareOneQuantization)
// at 33 and 1,024 rows, planned with and without `shared_fp8_inputs`
// (disabled by policy). The plans differ as the pattern says (2 prepares and
// 5 prepared products against none) and the outputs are byte-identical.
// sm_121a only (the FP8 GEMM's).
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "base/sha256.h"
#include "components/step.h"
#include "engine/execution_contract.h"
#include "engine/graph_plan.h"
#include "engine/step_runs.h"
#include "engine/support.h"
#include "expected_error.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "planner/policy.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runner_kernels.h"

namespace {
namespace en = llmp::engine;
namespace ir = llmp::ir;
namespace kn = llmp::kernels;
namespace ca = llmp::catalog;
namespace fm = llmp::format;
namespace sc = llmp::scheduler;
namespace co = llmp::components;
namespace pl = llmp::planner;
using llmp::base::Bytes;
using llmp::test_support::Failed;
constexpr std::uint64_t kMiB = 1ULL << 20U;
constexpr std::uint64_t kDomain = 512 * kMiB, kMetadata = 96 * kMiB;
constexpr std::uint64_t kConstruction = 96 * kMiB, kActivation = 128 * kMiB;
constexpr std::uint64_t kPool = 64 * kMiB, kPinned = 64 * kMiB, kWeights = 24 * kMiB;
constexpr std::uint64_t kOutputOffset = 16 * kMiB, kStageOffset = 40 * kMiB, kGuard = 256;
constexpr std::uint64_t kProgram = 4 * kMiB;
constexpr std::uint64_t kWeightOffset = kMiB;  // past the activation range's tail guard
constexpr std::uint64_t kK = 1024;
static_assert(kMetadata + kActivation + kWeights + kPool + kPinned + 64 * kMiB < kDomain);
en::Status Error(std::string message) { return std::unexpected(std::move(message)); }
int Arch() {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
    return 0;
  return 10 * major + minor;
}
struct Weight {
  fm::TensorFormat format;
  std::vector<std::pair<fm::PartRole, std::vector<std::uint8_t>>> parts;
  std::vector<std::uint64_t> addresses;
  ir::WeightRef ref;
};
fm::TensorFormat Fp8Format(std::uint64_t n) {
  fm::TensorFormat f{.encoding = fm::Encoding::kFp8Scaled,
                     .layout = fm::Layout::kSplit,
                     .stacked = 1,
                     .shape = ir::ShapeOf({kK, n})};
  f.params = fm::EncodingParams{.block_rows = 128, .block_cols = 128};
  f.params.fp8_inputs = true;
  return f;
}
struct Arm {
  std::unique_ptr<kn::StepProgram> program;
  en::StepPlanRuns runs;
  std::vector<std::string> names;
  std::vector<float> output;
};
struct Lifetime final : en::PagedModel {
  en::PagedNode node{{.compute_streams = 1, .slots = 1}};
  llmp::test_support::RunnerKernels kernels{node, 0, 0};
  std::shared_ptr<en::ExecutionMetadataAllowance> paid;
  std::unique_ptr<kn::StepLaunch> launch;
  std::vector<Weight> weights;
  std::optional<co::StepGraph> step;
  std::array<Arm, 2> arms;
  std::vector<float> x;
  std::uint64_t rows = 0;
  std::byte* host = nullptr;
  en::StepRuns step_runs{true};
  en::GraphStats stats;
  ca::Closure closure, empty;
  bool opened = false, attempted = false, retired = false;
  std::uint32_t stream() const override { return 0; }
  const ca::Closure& fence_closure() const override { return empty; }
  std::vector<ca::ExtentId> managed_extents() const override { return {}; }
  en::Status Release() override {
    for (auto& arm : arms) {
      arm.runs.DropGraph();
      arm.program.reset();
    }
    step_runs.SetLaunch(nullptr);
    launch.reset();
    std::vector<std::string> errors;
    kernels.Release(errors);
    return en::support::Joined(errors);
  }
  en::Status Retire() {
    if (!opened) return {};
    if (attempted) return retired ? en::Status{} : Error("first retirement unproven");
    attempted = true;
    const std::array<en::PagedModel*, 1> models{this};
    auto result = node.TearDown(models);
    retired = result.has_value();
    return result;
  }
};
struct Retire {
  void operator()(Lifetime* life) const {
    if (!life) return;
    auto done = life->Retire();
    EXPECT_TRUE(done) << Failed(done).value_or("");
    if (done) delete life;
  }
};
std::vector<float> Values(std::size_t n, std::mt19937& rng) {
  std::vector<float> v(n);
  for (auto& f : v) f = static_cast<float>(static_cast<int>(rng() % 2001) - 1000) / 1000.F;
  return v;
}
// The q/k/v + o_proj residual + gate/up graph of the plan test.
en::Status BuildStep(Lifetime& life, std::mt19937& rng) {
  ir::Builder b;
  b.SetOwner(0);
  const auto x = b.Input(ir::Dense(fm::Encoding::kF32, ir::ShapeOf({kK, life.rows})));
  struct Spec {
    std::uint64_t n;
  };
  const std::array<std::uint64_t, 6> n{1024, 256, 256, 1024, 2048, 2048};
  std::vector<ir::TensorId> tensors;
  for (std::size_t i = 0; i < n.size(); ++i) {
    Weight w;
    w.format = Fp8Format(n[i]);
    w.ref = ir::WeightRef{.layer = static_cast<std::uint16_t>(i)};
    const auto parts = fm::PartsOf(w.format);
    if (!parts) return Error("fp8 parts");
    for (const auto& e : parts->parts()) {
      std::vector<std::uint8_t> bytes(e.bytes);
      if (e.role == fm::PartRole::kBlockScales) {
        for (std::size_t j = 0; j + 3 < bytes.size(); j += 4) {
          const float v = 1e-3F * static_cast<float>(1 + (rng() % 64));
          std::memcpy(bytes.data() + j, &v, 4);
        }
      } else {
        for (auto& v : bytes) {
          v = static_cast<std::uint8_t>(rng());
          if ((v & 0x7FU) == 0x7FU) v = static_cast<std::uint8_t>(v & 0xFEU);  // no E4M3 NaN
        }
      }
      w.parts.emplace_back(e.role, std::move(bytes));
    }
    tensors.push_back(b.Weight(w.format, w.ref));
    life.weights.push_back(std::move(w));
  }
  const auto q = b.MatMul(tensors[0], x);
  const auto k = b.MatMul(tensors[1], x);
  const auto v = b.MatMul(tensors[2], x);
  const auto o = b.Add(x, b.MatMul(tensors[3], q));
  b.Output(k);
  b.Output(v);
  const auto gate = b.MatMul(tensors[4], o);
  const auto up = b.MatMul(tensors[5], o);
  b.Output(b.Glu(gate, up, ir::GluParams{}));
  auto graph = std::move(b).Finish();
  if (!graph) return Error(graph.error().detail);
  co::StepGraph step{.graph = std::move(*graph), .inputs = {}, .weights = {}, .state = {}};
  for (std::size_t i = 0; i < n.size(); ++i) {
    co::StepWeight w{.tensor = tensors[i], .ref = life.weights[i].ref, .parts = {}};
    for (const auto& [role, bytes] : life.weights[i].parts)
      w.parts.emplace_back(std::string(fm::PartRoleName(role)), role);
    step.weights.push_back(std::move(w));
  }
  life.step.emplace(std::move(step));
  return {};
}
kn::Addresses Addresses(Lifetime& life, bool measuring) {
  kn::Addresses a;
  a.activations = measuring ? 0 : life.node.activations().base + kGuard;
  a.activation_bytes = kActivation;
  a.activation_alignment = 256;
  const std::uint64_t base = life.node.activations().base + kGuard + kActivation + kWeightOffset;
  a.weight = [&life, base](const ir::WeightRef& ref, fm::PartRole role) -> std::uint64_t {
    std::uint64_t at = base;
    for (const auto& w : life.weights) {
      for (const auto& [r, bytes] : w.parts) {
        if (w.ref.layer == ref.layer && r == role) return at;
        at += (bytes.size() + 255) & ~std::uint64_t{255};
      }
    }
    return 0;
  };
  return a;
}
en::Status UploadWeights(Lifetime& life) {
  std::uint64_t at = life.node.activations().base + kGuard + kActivation + kWeightOffset;
  for (const auto& w : life.weights)
    for (const auto& [role, bytes] : w.parts) {
      if (bytes.size() > 8 * kMiB) return Error("weight staging");
      std::memcpy(life.host + kStageOffset, bytes.data(), bytes.size());
      if (auto r = life.node.Copy(0, life.closure, at, life.host + kStageOffset, bytes.size(),
                                  false, "fp8 weight upload");
          !r)
        return r;
      at += (bytes.size() + 255) & ~std::uint64_t{255};
    }
  return {};
}
std::vector<std::string> Names(const kn::StepProgram& program) {
  std::vector<std::string> names;
  if (const auto* bound = program.bound())
    for (std::size_t i = 0; i < bound->size(); ++i) names.push_back(std::string(bound->at(i).name));
  return names;
}
std::size_t Count(const std::vector<std::string>& names, std::string_view what) {
  return static_cast<std::size_t>(std::ranges::count_if(
      names, [&](const std::string& n) { return n.find(what) != std::string::npos; }));
}
en::Status SetupFixture(Lifetime& life, std::uint64_t rows) {
  life.rows = rows;
  auto available = llmp::platform::AvailableMemoryBytes();
  if (!available || *available < 8ULL * 1024 * kMiB) return Error("physical headroom");
  if (auto r = life.node.Open(); !r) return r;
  life.opened = true;
  life.node.SetHostFloor(0);
  auto paid = en::ExecutionMetadataAllowance::Admit(life.node.catalog(), life.node.domain(),
                                                    kMetadata, *available, 6ULL << 30U);
  if (!paid) return Error(paid.error());
  life.paid = *paid;
  if (!life.paid->Charge(kConstruction - 16 * kMiB)) return Error("preconstruction payment");
  std::mt19937 rng(91);
  life.x = Values(kK * rows, rng);
  if (auto r = BuildStep(life, rng); !r) return r;
  if (auto r = life.kernels.Create(); !r) return r;
  if (auto r = life.kernels->FundConstruction(
          [paid = life.paid](std::uint64_t n) { return paid->Charge(n); },
          [paid = life.paid](std::uint64_t n) { paid->Release(n); });
      !r)
    return r;
  if (auto r = life.kernels->Declare(
          std::span<const llmp::execution::TunedShape>{},
          [p = life.paid](auto n) { return p->Charge(n); },
          [p = life.paid](auto n) { p->Release(n); });
      !r)
    return Error(r.error());
  if (auto r = life.kernels.Bind("shared fp8 inputs"); !r) return r;
  const auto owned = life.kernels->Backend();
  if (!owned.owner || !owned.owner->Ready()) return Error("backend ownership");
  const auto& table = owned.owner->backend();
  std::array<pl::Policy, 2> policies;
  for (auto& policy : policies) policy.products.declared_fp8_inputs = true;
  policies[1].disabled = {"shared_fp8_inputs"};
  for (auto& policy : policies) pl::Canonicalize(policy);
  if (!pl::Disabled(policies[1], "shared_fp8_inputs") ||
      pl::Disabled(policies[0], "shared_fp8_inputs"))
    return Error("the pattern's policy switch");
  const auto io = co::GraphIO(*life.step);
  for (bool measuring : {true, false}) {
    if (!measuring) {
      if (auto r = life.node.MapWorkspace(kActivation + 2 * kGuard + kWeights, kPool + 2 * kGuard);
          !r)
        return r;
      auto launch = life.kernels->Launch({life.node.pool().base + kGuard, Bytes(0)});
      if (!launch) return Error(launch.error());
      life.launch = std::move(*launch);
    }
    for (std::size_t i = 0; i < 2; ++i) {
      auto program = en::BuildComponentProgram(
          io, table, policies[i], Addresses(life, measuring),
          {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
           .written = table.written,
           .within = table.within,
           .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end())});
      if (!program) return Error(program.error());
      if ((*program)->scratch_bytes() > kActivation || (*program)->pool_bytes() > kPool ||
          (*program)->host_bytes() > kProgram)
        return Error("program exceeds the paid envelope");
      if (!measuring) {
        (*program)->ConstructionPaid();
        life.arms[i].program = std::move(*program);
      }
    }
  }
  life.launch.reset();
  if (auto r = life.kernels.Rebind(); !r) return r;
  auto launch = life.kernels->Launch({life.node.pool().base + kGuard, Bytes(kPool)});
  if (!launch) return Error(launch.error());
  life.launch = std::move(*launch);
  for (auto& arm : life.arms) {
    if (auto r = arm.program->Bind(*life.launch); !r) return Error(r.error().detail);
    if (!arm.program->bound()) return Error("unbound program");
    arm.names = Names(*arm.program);
  }
  auto pinned = life.kernels.Pinned(kPinned);
  if (!pinned) return Error(pinned.error());
  life.host = static_cast<std::byte*>(*pinned);
  life.step_runs.SetStaging(life.host, 12 * kMiB);
  life.step_runs.SetLaunch(life.launch.get());
  if (auto r = life.node.Start(Bytes(kDomain)); !r) return r;
  auto extents = life.kernels.extents();
  for (const auto& more : {life.node.activations().extents, life.node.pool().extents})
    extents.insert(extents.end(), more.begin(), more.end());
  auto closure = life.node.catalog().ClosureOfExtents(extents);
  if (!closure) return Error("closure");
  life.closure = std::move(*closure);
  life.node.Run();
  return {};
}
en::Status Execute(Lifetime& life) {
  return life.node.WithRequest(0, life.closure, "shared fp8 inputs", [&]() -> en::Status {
    if (auto r = UploadWeights(life); !r) return r;
    for (auto& arm : life.arms) {
      const auto& program = *arm.program;
      if (program.inputs().size() != 1 || program.outputs().size() != 3)
        return Error("program ports");
      std::uint64_t total = 0;
      for (const auto& o : program.outputs()) total += o.bytes;
      if (total > 20 * kMiB) return Error("outputs exceed their staging");
      auto staged = life.step_runs.Stage(
          program.inputs(),
          [&](std::size_t slot, std::span<std::byte> out) -> en::Status {
            if (slot != 0 || out.size() != life.x.size() * 4) return Error("input port");
            std::memcpy(out.data(), life.x.data(), out.size());
            return {};
          },
          0);
      if (!staged) return Error(staged.error());
      std::vector<en::RunCopy> outputs;
      std::uint64_t offset = 0;
      for (const auto& o : program.outputs()) {
        outputs.push_back(
            {en::support::Address(life.host + kOutputOffset + offset), o.device_address, o.bytes});
        offset += o.bytes;
      }
      std::memset(life.host + kOutputOffset, 0x5a, total);
      en::StepQueued queued;
      auto done = life.node.Job(
          life.closure,
          [&](llmp::providers::NativeStream native) {
            queued = life.step_runs.Queue(arm.runs, *staged, {}, program, outputs,
                                          arm.runs.CaptureDue(true), life.stats, native);
            if (queued.result) return sc::JobResult::kQueued;
            return queued.before || queued.result.error().error == kn::StepError::kUnknown
                       ? sc::JobResult::kUnknown
                       : sc::JobResult::kNotStarted;
          },
          "fp8 sibling products", 0);
      if (!done) return done;
      if (!queued.result) return Error(queued.result.error().detail);
      arm.output.resize(total / 4);
      std::memcpy(arm.output.data(), life.host + kOutputOffset, total);
    }
    return {};
  });
}
TEST(SharedFp8InputsGpuTest, SharedAndSeparateQuantizationsGiveByteIdenticalOutputs) {
  if (Arch() != 121) GTEST_SKIP() << "the block-FP8 GEMM is sm_121a's";
  for (const std::uint64_t rows : {std::uint64_t{33}, std::uint64_t{1024}}) {
    SCOPED_TRACE(std::format("rows {}", rows));
    std::unique_ptr<Lifetime, Retire> life(new Lifetime);
    const auto setup = SetupFixture(*life, rows);
    ASSERT_TRUE(setup) << Failed(setup).value_or("");
    const auto& shared = life->arms[0].names;
    const auto& separate = life->arms[1].names;
    // x by q, k, v and o by gate and up: two quantizations, five products
    // over them (o_proj keeps its own, fused with the add from 1,024 rows).
    EXPECT_EQ(Count(shared, "prepare_fp8_rows"), 2U);
    EXPECT_EQ(Count(shared, "prepared_fp8_gemm"), 5U);
    EXPECT_EQ(Count(separate, "prepare_fp8_rows"), 0U);
    EXPECT_EQ(Count(separate, "prepared_fp8_gemm"), 0U);
    const auto result = Execute(*life);
    ASSERT_TRUE(result) << Failed(result).value_or("");
    const auto& a = life->arms[0].output;
    const auto& b = life->arms[1].output;
    ASSERT_FALSE(a.empty());
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * 4), 0) << "outputs differ";
    EXPECT_TRUE(std::ranges::all_of(a, [](float f) { return std::isfinite(f); }));
    EXPECT_TRUE(std::ranges::any_of(a, [](float f) { return f != 0.F; }));
    const auto retired = life->Retire();
    ASSERT_TRUE(retired) << Failed(retired).value_or("");
  }
}
}  // namespace
