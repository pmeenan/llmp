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
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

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

constexpr std::uint64_t kPoolBytes = 128ULL << 20;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

struct DeviceBufferScope {
  DeviceExecution& execution;
  StreamId stream;
  std::vector<void*> ptrs;

  // The work stream is non-blocking (CU_STREAM_NON_BLOCKING), so the legacy
  // default stream that plain cudaMemset/cudaMemcpy use is not ordered with
  // the kernels the test launches on it: a cudaMemset is asynchronous, and a
  // pageable host-to-device cudaMemcpy may return before its DMA lands.
  // Under concurrent GPU work that let a kernel read zeroed or stale inputs
  // (CatFlake), so every fill and copy here is queued on the work stream.
  cudaStream_t Native() {
    const auto native = execution.Submission(stream);
    EXPECT_TRUE(native.has_value());
    return native.has_value() ? static_cast<cudaStream_t>(native->handle) : nullptr;
  }

  ~DeviceBufferScope() {
    for (void* p : ptrs) {
      EXPECT_EQ(cudaFree(p), cudaSuccess);
    }
  }

  std::uint64_t Allocate(std::size_t bytes) {
    const std::size_t rounded = std::max<std::size_t>(((bytes + 255) / 256) * 256, 256);
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, rounded), cudaSuccess);
    EXPECT_EQ(cudaMemsetAsync(ptr, 0, rounded, Native()), cudaSuccess);
    ptrs.push_back(ptr);
    return reinterpret_cast<std::uintptr_t>(ptr);
  }

  void Upload(std::uint64_t dst, std::span<const std::byte> src) {
    if (src.empty()) return;
    const cudaStream_t native = Native();
    EXPECT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(dst), src.data(), src.size(),
                              cudaMemcpyHostToDevice, native),
              cudaSuccess);
    EXPECT_EQ(cudaStreamSynchronize(native), cudaSuccess);
  }

  std::vector<std::byte> DownloadBytes(std::uint64_t src, std::size_t bytes) {
    std::vector<std::byte> out(bytes);
    if (bytes != 0) {
      const cudaStream_t native = Native();
      EXPECT_EQ(cudaMemcpyAsync(out.data(), reinterpret_cast<const void*>(src), bytes,
                                cudaMemcpyDeviceToHost, native),
                cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(native), cudaSuccess);
    }
    return out;
  }

  std::vector<float> ReadTensorValues(const ggml_tensor* t) {
    const std::size_t span = static_cast<std::size_t>(t->ne[0] - 1) * t->nb[0] +
                             static_cast<std::size_t>(t->ne[1] - 1) * t->nb[1] +
                             static_cast<std::size_t>(t->ne[2] - 1) * t->nb[2] +
                             static_cast<std::size_t>(t->ne[3] - 1) * t->nb[3] + t->nb[0];
    const auto raw = DownloadBytes(reinterpret_cast<std::uintptr_t>(t->data), span);
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(ggml_nelements(t)));
    for (std::int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
      for (std::int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
        for (std::int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
          for (std::int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const std::size_t off =
                static_cast<std::size_t>(i0) * t->nb[0] + static_cast<std::size_t>(i1) * t->nb[1] +
                static_cast<std::size_t>(i2) * t->nb[2] + static_cast<std::size_t>(i3) * t->nb[3];
            if (t->type == GGML_TYPE_F32) {
              float v = 0.0F;
              std::memcpy(&v, raw.data() + off, sizeof(float));
              out.push_back(v);
            } else if (t->type == GGML_TYPE_F16) {
              ggml_fp16_t v = 0;
              std::memcpy(&v, raw.data() + off, sizeof(ggml_fp16_t));
              out.push_back(ggml_fp16_to_fp32(v));
            } else if (t->type == GGML_TYPE_BF16) {
              ggml_bf16_t v{};
              std::memcpy(&v, raw.data() + off, sizeof(ggml_bf16_t));
              out.push_back(ggml_bf16_to_fp32(v));
            } else {
              ADD_FAILURE() << "Unsupported float ggml_type: " << t->type;
              return out;
            }
          }
        }
      }
    }
    return out;
  }

  std::vector<std::int64_t> ReadTensorInts(const ggml_tensor* t) {
    const std::size_t span = static_cast<std::size_t>(t->ne[0] - 1) * t->nb[0] +
                             static_cast<std::size_t>(t->ne[1] - 1) * t->nb[1] +
                             static_cast<std::size_t>(t->ne[2] - 1) * t->nb[2] +
                             static_cast<std::size_t>(t->ne[3] - 1) * t->nb[3] + t->nb[0];
    const auto raw = DownloadBytes(reinterpret_cast<std::uintptr_t>(t->data), span);
    std::vector<std::int64_t> out;
    out.reserve(static_cast<std::size_t>(ggml_nelements(t)));
    for (std::int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
      for (std::int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
        for (std::int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
          for (std::int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const std::size_t off =
                static_cast<std::size_t>(i0) * t->nb[0] + static_cast<std::size_t>(i1) * t->nb[1] +
                static_cast<std::size_t>(i2) * t->nb[2] + static_cast<std::size_t>(i3) * t->nb[3];
            if (t->type == GGML_TYPE_I32) {
              std::int32_t v = 0;
              std::memcpy(&v, raw.data() + off, sizeof(std::int32_t));
              out.push_back(static_cast<std::int64_t>(v));
            } else {
              ADD_FAILURE() << "Unsupported int ggml_type: " << t->type;
              return out;
            }
          }
        }
      }
    }
    return out;
  }
};

class CatalogGpuEnvironment {
 public:
  static CatalogGpuEnvironment& Instance() {
    static CatalogGpuEnvironment env;
    return env;
  }

  DeviceExecution& execution() { return *execution_; }
  StreamId stream() const { return stream_; }
  kg::LaunchContext& launch() { return *launch_; }
  const ex::Registry& registry() const { return *registry_; }

  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

 private:
  CatalogGpuEnvironment() {
    execution_ = std::move(providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    EXPECT_EQ(cudaMalloc(&pool_ptr_, kPoolBytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&cublas_ptr_, kCublasBytes), cudaSuccess);
    const auto pool_base = reinterpret_cast<std::uintptr_t>(pool_ptr_);
    const auto cublas_base = reinterpret_cast<std::uintptr_t>(cublas_ptr_);
    cublas_ = std::move(kg::CublasHandle::Create(0, *execution_, stream_,
                                                 {.base = cublas_base, .size = Bytes(kCublasBytes)})
                            .value());
    launch_ = std::move(kg::LaunchContext::Create(0, *execution_, stream_,
                                                  {.base = pool_base, .size = Bytes(kPoolBytes)},
                                                  cublas_.get())
                            .value());
    registry_ = std::make_unique<ex::Registry>(ex::Registry::Create(kg::Implementations()).value());
  }

  ~CatalogGpuEnvironment() {
    // The harness's last copies follow the last Finish: fence them so the
    // stream can be destroyed.
    if (execution_) {
      if (const auto fence = execution_->Record(stream_); fence.has_value()) {
        while (execution_->Query(*fence).value_or(FenceState::kComplete) == FenceState::kPending)
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        (void)execution_->Release(*fence);
      }
    }
    launch_.reset();
    cublas_.reset();
    if (cublas_ptr_ != nullptr) (void)cudaFree(cublas_ptr_);
    if (pool_ptr_ != nullptr) (void)cudaFree(pool_ptr_);
    if (execution_) (void)execution_->DestroyStream(stream_);
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_{};
  void* pool_ptr_ = nullptr;
  void* cublas_ptr_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
};

// `implementations` (when given) receives the lowered plan's selected
// implementation of each step, in order.
void RunCatalogTokenGpuCase(const CatalogTokenCase& tc, bool check_qsa = false,
                            std::vector<std::string>* implementations = nullptr) {
  auto& env = CatalogGpuEnvironment::Instance();
  DeviceBufferScope mem{env.execution(), env.stream(), {}};

  auto in = MakeInstance(tc.ref, tc.stage, tc.site, 0, 1);
  ASSERT_TRUE(in.has_value()) << tc.ref.kind << ": " << in.error();
  const auto shapes = in->def->shapes(*in);
  ASSERT_TRUE(shapes.has_value()) << tc.ref.kind << ": " << shapes.error();

  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  RefIO io{.instance = &*in};
  io.store_row = &ref::StoreStateRow;
  io.weights.resize(in->def->roles.size());
  io.weight_shapes.resize(in->def->roles.size());
  std::vector<std::vector<std::byte>> encoded(in->def->roles.size());
  for (const RoleShape& r : *shapes) {
    const auto& f = tc.formats[r.role];
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    const auto range = tc.ranges.find(r.role);
    for (float& x : v) {
      x = range != tc.ranges.end() ? range->second.first + (range->second.second * (1.0F + u(rng)))
          : norm                   ? 1.0F + (0.25F * u(rng))
                                   : 0.3F * u(rng);
    }
    const auto parts = format::PartsOf(f);
    ASSERT_TRUE(parts.has_value());
    encoded[r.role].resize((*parts)[0].bytes);
    if (f.encoding == Encoding::kI32) {
      io.weights[r.role].resize(v.size());
      for (std::size_t i = 0; i < v.size(); ++i) {
        const auto id = static_cast<std::int32_t>((i * 5) % 8);
        std::memcpy(encoded[r.role].data() + (i * 4), &id, 4);
        io.weights[r.role][i] = static_cast<float>(id);
      }
      io.weight_shapes[r.role] = f.shape;
      continue;
    }
    const std::uint64_t matrices = format::Matrices(f);
    const std::size_t per = v.size() / matrices;
    io.weights[r.role].resize(v.size());
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::EncodeRows(f, m, 0, std::span(v).subspan(m * per, per), encoded[r.role]));
    }
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[r.role]};
    for (std::uint64_t m = 0; m < matrices; ++m) {
      ASSERT_TRUE(ref::DecodeRows(f, std::span(&part, 1), m, 0,
                                  f.shape.ne[1] * f.shape.ne[2] / matrices,
                                  std::span(io.weights[r.role]).subspan(m * per, per)));
    }
    io.weight_shapes[r.role] = f.shape;
  }

  const model::StateContract contract =
      in->def->state != nullptr ? in->def->state(*in) : model::StateContract{};
  io.state_cells.assign(tc.cells.begin(), tc.cells.end());

  auto graph = BuildComponent(*in, tc.shape, tc.formats, tc.cells, tc.inputs);
  ASSERT_TRUE(graph.has_value()) << tc.ref.kind << " (" << tc.label << "): " << graph.error();
  auto exec = ref::Executor::Create(graph->step.graph);
  ASSERT_TRUE(exec.has_value()) << tc.ref.kind << " (" << tc.label << "): " << exec.error().detail;

  std::map<ir::WeightRef, std::uint64_t> weight_addrs;
  for (const StepWeight& w : graph->step.weights) {
    const ref::PartView part{.role = format::PartRole::kData, .bytes = encoded[w.ref.role]};
    ASSERT_TRUE(exec->Bind(w.tensor, std::span(&part, 1)));
    const std::uint64_t addr = mem.Allocate(encoded[w.ref.role].size() + 4096);
    mem.Upload(addr, encoded[w.ref.role]);
    weight_addrs[w.ref] = addr;
  }

  std::map<ir::StateRef, std::pair<std::uint64_t, std::size_t>> state_addrs;
  std::map<ir::StateRef, std::vector<std::byte>> initial_state;
  std::map<std::uint8_t, std::vector<std::vector<double>>> ref_state;
  for (const StepState& st : graph->step.state) {
    const std::uint8_t slot = tc.shape.segments.at(st.ref.segment).slot;
    auto& start = ref_state[slot];
    if (start.empty()) start.resize(contract.tensors.size());
    std::vector<float> values(ir::Elements(graph->step.graph.tensor(st.tensor).shape()), 0.0F);
    if (tc.random_state) {
      for (float& x : values) x = 0.25F * u(rng);
    }
    ASSERT_TRUE(exec->BindValues(st.tensor, values));
    auto held = exec->Values(st.tensor);
    ASSERT_TRUE(held.has_value());
    start[st.ref.tensor].assign(held->begin(), held->end());

    const auto state_bytes = exec->Bytes(st.tensor);
    ASSERT_FALSE(state_bytes.empty());
    const std::uint64_t addr = mem.Allocate(state_bytes.size());
    mem.Upload(addr, state_bytes);
    state_addrs[st.ref] = {addr, state_bytes.size()};
    if (check_qsa) initial_state[st.ref] = {state_bytes.begin(), state_bytes.end()};
  }
  for (const planner::Segment& s : tc.shape.segments) {
    io.segments.push_back(
        {.rows = s.rows, .past = s.past, .read_cells = s.read_cells, .outputs = s.outputs});
    auto& st = ref_state[s.slot];
    if (st.empty()) st.resize(contract.tensors.size());
    io.state.push_back(st);
  }

  for (const StepInput& input : graph->step.inputs) {
    const auto random = [&](std::vector<double>& into, float scale) {
      std::vector<float> f(ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
      for (float& x : f) x = scale * u(rng);
      EXPECT_TRUE(exec->BindValues(input.tensor, f));
      into.assign(f.begin(), f.end());
    };
    switch (input.kind) {
      case InputKind::kStream:
        random(io.stream, 1.0F);
        continue;
      case InputKind::kResidual:
        random(io.residual, 1.0F);
        continue;
      case InputKind::kCarry:
        random(input.tensor == graph->carry2_in ? io.carry2 : io.carry, 1.0F);
        continue;
      case InputKind::kSide:
        random(io.side, 1.0F);
        continue;
      case InputKind::kFeatures:
        random(io.features, 1.0F);
        continue;
      case InputKind::kSideRows: {
        std::uniform_int_distribution<std::int64_t> pick(
            0, static_cast<std::int64_t>(tc.table_rows) - 1);
        std::vector<std::int64_t> rows(
            ir::Elements(graph->step.graph.tensor(input.tensor).shape()));
        for (auto& r : rows) r = pick(rng);
        ASSERT_TRUE(exec->BindInts(input.tensor, rows));
        io.side_rows = rows;
        continue;
      }
      default:
        break;
    }
    auto values = InputValues(input, tc.shape, tc.tokens);
    ASSERT_TRUE(values.has_value()) << values.error();
    ASSERT_TRUE(exec->BindInts(input.tensor, *values));
  }

  // Capture initial input bytes before exec->Run() mutates state in place.
  std::map<std::uint32_t, std::vector<std::byte>> input_bytes;
  for (const StepInput& input : graph->step.inputs) {
    const auto bytes = exec->Bytes(input.tensor);
    ASSERT_FALSE(bytes.empty());
    input_bytes[input.tensor.v] = std::vector<std::byte>(bytes.begin(), bytes.end());
  }

  auto ran = exec->Run();
  ASSERT_TRUE(ran.has_value()) << tc.ref.kind << " (" << tc.label << "): " << ran.error().detail;
  // Also capture any host-computed mask inputs produced during exec->Run().
  for (std::uint32_t tid = 0; tid < graph->step.graph.tensor_count(); ++tid) {
    if (input_bytes.contains(tid)) continue;
    const auto bytes = exec->Bytes(ir::TensorId{tid});
    if (!bytes.empty()) {
      input_bytes[tid] = std::vector<std::byte>(bytes.begin(), bytes.end());
    }
  }

  io.tokens = tc.tokens;
  io.greedy = graph->step.greedy.valid();
  ASSERT_NE(in->def->reference, nullptr) << tc.ref.kind;
  auto r = in->def->reference(io);
  ASSERT_TRUE(r.has_value()) << tc.ref.kind << " (" << tc.label << "): " << r.error();

  StepGraph& step = graph->step;
  std::vector<ir::TensorId> staged;
  for (StepInput& input : step.inputs) {
    if (input.kind == InputKind::kStream || input.kind == InputKind::kResidual ||
        input.kind == InputKind::kCarry || input.kind == InputKind::kSide) {
      input.kind = InputKind::kFeatures;
    }
    if (input.kind != InputKind::kCellPositions) {
      staged.push_back(input.tensor);
    }
  }

  auto plan = pl::Plan(step.graph.Clone(), env.registry(), {.device_class = "sm_121", .arch = 121},
                       pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .shape = &tc.shape,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  ASSERT_TRUE(plan.has_value()) << tc.ref.kind << " (" << tc.label << "): " << plan.error().detail;

  kn::Addresses measure_addrs;
  measure_addrs.weight = [&](const ir::WeightRef& ref, format::PartRole) -> std::uint64_t {
    const auto it = weight_addrs.find(ref);
    return it != weight_addrs.end() ? it->second : 0;
  };
  measure_addrs.state = [&](const ir::StateRef& ref) -> std::uint64_t {
    const auto it = state_addrs.find(ref);
    return it != state_addrs.end() ? it->second.first : 0;
  };
  measure_addrs.activations = 0;
  measure_addrs.activation_bytes = 0;
  measure_addrs.activation_alignment = 256;
  measure_addrs.state_alignment = [](const ir::StateRef&) { return 256ULL; };
  measure_addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };

  const auto choices = kg::DeviceChoicesOf(env.launch());
  auto measured = kg::LowerStep(
      {*plan, step, tc.shape, measure_addrs, static_cast<std::uint32_t>(tc.stage.context)},
      env.registry(), choices);
  ASSERT_TRUE(measured.has_value())
      << tc.ref.kind << " (" << tc.label << "): " << measured.error().detail;

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;

  auto lowered = kg::LowerStep(
      {*plan, step, tc.shape, bound_addrs, static_cast<std::uint32_t>(tc.stage.context)},
      env.registry(), choices);
  ASSERT_TRUE(lowered.has_value())
      << tc.ref.kind << " (" << tc.label << "): " << lowered.error().detail;
  if (implementations != nullptr) {
    for (const auto& operation : lowered->plan.steps)
      implementations->emplace_back(operation.implementation);
  }

  if (check_qsa) {
    std::size_t selections = 0;
    for (const auto& operation : lowered->plan.steps)
      for (const auto* node : operation.nodes)
        selections += kg::LlmpOpOf(node) == kg::LlmpOp::kQsaTopK;
    ASSERT_EQ(selections, tc.shape.segments.size());
    auto short_addresses = bound_addrs;
    ASSERT_GT(measured->extent, 0U);
    short_addresses.activation_bytes = measured->extent - 1;
    EXPECT_FALSE(kg::LowerStep(
        {*plan, step, tc.shape, short_addresses, static_cast<std::uint32_t>(tc.stage.context)},
        env.registry(), choices));
    for (auto& input : step.inputs) {
      if (input.kind != InputKind::kPositions || input.sections != 1) continue;
      const auto saved = input.segment;
      ASSERT_EQ(saved, ir::kJoinedSegment);
      input.segment = 0;
      ASSERT_NE(input.segment, saved);
      EXPECT_FALSE(kg::LowerStep(
          {*plan, step, tc.shape, bound_addrs, static_cast<std::uint32_t>(tc.stage.context)},
          env.registry(), choices));
      input.segment = saved;
      break;
    }
  }
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto it = input_bytes.find(slot.tensor.v);
    ASSERT_NE(it, input_bytes.end())
        << tc.ref.kind << " (" << tc.label << ") missing input tensor " << slot.tensor.v;
    ASSERT_EQ(it->second.size(), slot.bytes)
        << tc.ref.kind << " (" << tc.label << ") input size mismatch";
    mem.Upload(slot.device_address, it->second);
  }

  auto bound = kg::BoundGraph::Bind(env.registry(), lowered->plan);
  ASSERT_TRUE(bound.has_value()) << tc.ref.kind << " (" << tc.label
                                 << "): " << bound.error().detail;
  auto gpu_ran = bound->Run(env.launch());
  ASSERT_TRUE(gpu_ran.has_value())
      << tc.ref.kind << " (" << tc.label << "): " << gpu_ran.error().detail;
  env.Finish();

  const auto find_kept = [&](ir::TensorId t) -> const ggml_tensor* {
    if (!t.valid()) return nullptr;
    const auto& outs = graph->step.graph.outputs();
    for (std::size_t i = 0; i < outs.size(); ++i) {
      if (outs[i] == t) return lowered->keep.at(i);
    }
    return nullptr;
  };

  const auto check_gpu = [&](ir::TensorId t, std::span<const double> want, std::string_view what) {
    if (!t.valid()) return;
    const ggml_tensor* gt = find_kept(t);
    ASSERT_NE(gt, nullptr) << tc.ref.kind << " (" << tc.label << ") " << what;
    const std::vector<float> got = mem.ReadTensorValues(gt);
    // The MLA-MHA cases record each form's measured distance from FP64.
    if (tc.label == "mla-mha")
      std::printf("mla-mha %.*s gap %.3g\n", static_cast<int>(what.size()), what.data(),
                  Gap(got, want));
    EXPECT_LE(Gap(got, want), tc.tolerance) << tc.ref.kind << " (" << tc.label << ") " << what;
  };

  if (graph->step.logits.valid()) {
    check_gpu(graph->step.logits, io.logits, "logits");
  } else if (tc.ref.kind == "side.hash") {
    const ggml_tensor* gt = find_kept(graph->stream_out);
    ASSERT_NE(gt, nullptr);
    const std::vector<std::int64_t> got = mem.ReadTensorInts(gt);
    EXPECT_EQ(got, io.side_ids) << tc.ref.kind << " (" << tc.label << ")";
  } else {
    check_gpu(graph->stream_out, io.stream, "stream");
    check_gpu(graph->residual_out, io.residual, "residual");
    check_gpu(graph->carry_out, io.carry, "carry");
    check_gpu(graph->carry2_out, io.carry2, "carry2");
  }
  check_gpu(graph->step.features, io.features_out, "features");
  check_gpu(graph->step.confidence, io.confidence_out, "confidence");
  // A candidate selector's walk (its greedy tokens) against the reference's
  // (test_catalog::SelectorWalkChecked: F32 weights).
  if (test_catalog::SelectorWalkChecked(tc) && graph->step.greedy.valid()) {
    const ggml_tensor* gt = find_kept(graph->step.greedy);
    ASSERT_NE(gt, nullptr) << tc.ref.kind << " (" << tc.label << ") greedy";
    const std::vector<std::int64_t> want(io.tokens_out.begin(), io.tokens_out.end());
    EXPECT_EQ(mem.ReadTensorInts(gt), want) << tc.ref.kind << " (" << tc.label << ") selector walk";
  }

  for (const StepState& st : graph->step.state) {
    if (!st.written) continue;
    const auto& [addr, nbytes] = state_addrs.at(st.ref);
    const auto raw = mem.DownloadBytes(addr, nbytes);
    const ref::PartView part{.role = format::PartRole::kData, .bytes = raw};
    ASSERT_TRUE(exec->Bind(st.tensor, std::span(&part, 1)));
    auto values = exec->Values(st.tensor);
    ASSERT_TRUE(values.has_value());
    std::span<const float> got_span(*values);
    std::span<const double> want_span(io.state[st.ref.segment][st.ref.tensor]);
    if (tc.ref.kind == "attention.qsa" && st.ref.tensor == 3) {
      // Native pool writes only blocks completed by this owner's step.
      const auto& owner = tc.shape.segments.at(st.ref.segment);
      const auto dim = graph->step.graph.tensor(st.tensor).ne(0);
      const auto count = (owner.past + owner.rows) / 4 * dim;
      got_span = got_span.first(count);
      want_span = want_span.first(count);
    }
    EXPECT_LE(Gap(got_span, want_span), tc.state_tolerance)
        << tc.ref.kind << " (" << tc.label << ") state " << st.ref.tensor;
  }
  if (check_qsa) {
    // Same component with the selection fusion disabled is the portable
    // production oracle; all source weights, owner stores and typed staging
    // are shared. Restore state before each arm, including captured replay.
    auto fallback_plan =
        pl::Plan(step.graph.Clone(), env.registry(), {.device_class = "sm_121", .arch = 121},
                 pl::Policy{.disabled = {"block_sparse_attention"}},
                 {.staged = staged,
                  .written = kg::WrittenBytes,
                  .within = kg::WithinRoot,
                  .shape = &tc.shape,
                  .activation_alignment = 256,
                  .alignment_staged = staged});
    ASSERT_TRUE(fallback_plan);
    auto fallback_measure = kg::LowerStep({*fallback_plan, step, tc.shape, measure_addrs,
                                           static_cast<std::uint32_t>(tc.stage.context)},
                                          env.registry(), choices);
    ASSERT_TRUE(fallback_measure);
    auto fallback_addresses = measure_addrs;
    fallback_addresses.activation_bytes =
        std::max(fallback_measure->extent, fallback_plan->placement.extent);
    fallback_addresses.activations = mem.Allocate(fallback_addresses.activation_bytes);
    auto fallback = kg::LowerStep({*fallback_plan, step, tc.shape, fallback_addresses,
                                   static_cast<std::uint32_t>(tc.stage.context)},
                                  env.registry(), choices);
    ASSERT_TRUE(fallback);
    for (const auto& operation : fallback->plan.steps)
      for (const auto* node : operation.nodes) ASSERT_NE(kg::LlmpOpOf(node), kg::LlmpOp::kQsaTopK);
    auto fallback_bound = kg::BoundGraph::Bind(env.registry(), fallback->plan);
    ASSERT_TRUE(fallback_bound) << test_support::Failed(fallback_bound, [](const auto& error) {
                                     return error.detail;
                                   }).value_or("");
    auto captured =
        env.launch().Capture([&](kg::LaunchContext& context) { return bound->Run(context); });
    ASSERT_TRUE(captured);
    for (const int frame : {0, 1}) {
      for (const auto& input : step.inputs) {
        if (input.kind != InputKind::kFeatures || frame == 0) continue;
        auto& bytes = input_bytes.at(input.tensor.v);
        for (std::size_t at = 0; at < bytes.size(); at += sizeof(float)) {
          float value = 0.0F;
          std::memcpy(&value, bytes.data() + at, sizeof(value));
          value = value * 0.5F + 0.125F;
          std::memcpy(bytes.data() + at, &value, sizeof(value));
        }
      }
      const auto restore = [&](const auto& program) {
        for (const auto& [ref, bytes] : initial_state) mem.Upload(state_addrs.at(ref).first, bytes);
        for (const auto& slot : program.inputs)
          mem.Upload(slot.device_address, input_bytes.at(slot.tensor.v));
      };
      restore(*fallback);
      ASSERT_TRUE(fallback_bound->Run(env.launch()));
      env.Finish();
      ASSERT_EQ(fallback->keep.size(), lowered->keep.size());
      std::vector<std::vector<float>> expected;
      for (auto* output : fallback->keep) expected.push_back(mem.ReadTensorValues(output));
      restore(*lowered);
      ASSERT_TRUE(env.launch().Launch(*captured));
      env.Finish();
      for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto got = mem.ReadTensorValues(lowered->keep[i]);
        EXPECT_LE(Gap(got, std::vector<double>(expected[i].begin(), expected[i].end())), 2e-2);
      }
    }
  }
}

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
    for (float& x : weights[i]) x = u(rng);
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
    scan_out = b.Fused(ir::FusedKind::kSsmScan, srcs);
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
        impl == kg::kGatedDeltaNetChunkedName) {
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

}  // namespace
}  // namespace llmp::components
