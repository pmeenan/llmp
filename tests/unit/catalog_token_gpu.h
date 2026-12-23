// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GPU harness of a token-stage catalog case (components_catalog_gpu_test,
// inkling_golden_gpu_test): a component planned, lowered and run on the GPU
// beside its scalar CPU reference and the IR reference executor. A
// TokenFixture replaces the synthetic weights, inputs and state with given
// values (a real-weight golden) and receives every output instead of the
// tolerance checks.

#ifndef LLMP_TESTS_UNIT_CATALOG_TOKEN_GPU_H_
#define LLMP_TESTS_UNIT_CATALOG_TOKEN_GPU_H_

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
#include <functional>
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
#include "checked.h"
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
#include "kernels/common/selected_operation.h"
#include "kernels/common/step_program.h"
#include "kernels/decode/selected_source.h"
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

namespace llmp::components::test_gpu {

using base::Bytes;
using format::Encoding;
using llmp::test_support::Checked;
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

inline constexpr std::uint64_t kPoolBytes = 128ULL << 20;
inline constexpr std::uint64_t kCublasBytes = 32ULL << 20;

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
  // GGML's implementations and the build's resident decoder sources
  // (TokenFixture::decoders), with their launch on the stream, made once.
  const ex::Registry& decoder_registry() {
    MakeDecoders();
    return *decoder_registry_;
  }
  const kernels::SelectedSource* decoder_source() {
    MakeDecoders();
    return decoder_source_.get();
  }
  kernels::SelectedLaunch* decoder_launch() {
    MakeDecoders();
    return decoder_launch_.get();
  }

  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

 private:
  CatalogGpuEnvironment() {
    execution_ = Checked(providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    EXPECT_EQ(cudaMalloc(&pool_ptr_, kPoolBytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&cublas_ptr_, kCublasBytes), cudaSuccess);
    const auto pool_base = reinterpret_cast<std::uintptr_t>(pool_ptr_);
    const auto cublas_base = reinterpret_cast<std::uintptr_t>(cublas_ptr_);
    cublas_ = Checked(kg::CublasHandle::Create(0, *execution_, stream_,
                                               {.base = cublas_base, .size = Bytes(kCublasBytes)}));
    launch_ = Checked(kg::LaunchContext::Create(
        0, *execution_, stream_, {.base = pool_base, .size = Bytes(kPoolBytes)}, cublas_.get()));
    registry_ =
        std::make_unique<ex::Registry>(Checked(ex::Registry::Create(kg::Implementations())));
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
    decoder_launch_.reset();
    launch_.reset();
    cublas_.reset();
    if (cublas_ptr_ != nullptr) (void)cudaFree(cublas_ptr_);
    if (pool_ptr_ != nullptr) (void)cudaFree(pool_ptr_);
    if (execution_) (void)execution_->DestroyStream(stream_);
  }

  void MakeDecoders() {
    if (decoder_registry_) return;
    decoder_source_ = Checked(kernels::decode::DecodeResidentSelectedSource());
    auto all = kg::Implementations();
    const auto native = decoder_source_->Implementations();
    all.insert(all.end(), native.begin(), native.end());
    decoder_registry_ = std::make_unique<ex::Registry>(Checked(ex::Registry::Create(all)));
    decoder_launch_ = Checked(decoder_source_->Launch(0, *execution_, stream_, {}));
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_{};
  std::shared_ptr<const kernels::SelectedSource> decoder_source_;
  std::unique_ptr<ex::Registry> decoder_registry_;
  std::unique_ptr<kernels::SelectedLaunch> decoder_launch_;
  void* pool_ptr_ = nullptr;
  void* cublas_ptr_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
};

// Given values in place of the synthetic ones (each F32 in the tensor's ne
// order; an empty function or result keeps the synthetic values), and the
// outputs handed to `check` instead of the case's tolerances: `got` the
// GPU's, `want` the component's CPU reference's ("stream", "logits", ...,
// "state <n>").
struct TokenFixture {
  std::function<std::vector<float>(std::uint16_t role, const format::TensorFormat& format)> weight;
  std::function<std::vector<float>(InputKind kind, std::size_t elements)> input;
  std::function<std::vector<float>(const StepState& state, std::size_t elements)> state;
  std::function<void(std::string_view what, std::span<const float> got,
                     std::span<const double> want)>
      check;
  // A role's stored parts as given (a multi-part encoding: NVFP4's codes,
  // block scales and tensor scales), in place of `weight`'s values encoded
  // by the harness; the CPU reference reads them decoded.
  std::function<std::vector<std::pair<format::PartRole, std::vector<std::byte>>>(
      std::uint16_t role, const format::TensorFormat& format)>
      parts;
  // Lower with the build's resident decoder sources beside GGML's
  // implementations (kernels/decode: the split NVFP4 and affine products,
  // grouped routed experts included), as a serving backend lends them.
  bool decoders = false;
  // Given the bound step's replay (`n` runs, then a fence: microseconds a
  // run), after the checked run: a step-cost measurement.
  std::function<void(const std::function<double(int n)>& replay)> time;
};

// `implementations` (when given) receives the lowered plan's selected
// implementation of each step, in order.
inline void RunCatalogTokenGpuCase(const CatalogTokenCase& tc, bool check_qsa = false,
                                   std::vector<std::string>* implementations = nullptr,
                                   const TokenFixture* fixture = nullptr) {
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
  // Roles given as stored parts (TokenFixture::parts): each part's bytes.
  std::map<std::uint16_t, std::vector<std::pair<format::PartRole, std::vector<std::byte>>>>
      given_parts;
  const auto views_of = [&](std::uint16_t role) {
    std::vector<ref::PartView> views;
    if (const auto it = given_parts.find(role); it != given_parts.end()) {
      for (const auto& [part, bytes] : it->second) views.push_back({.role = part, .bytes = bytes});
    } else {
      views.push_back({.role = format::PartRole::kData, .bytes = encoded[role]});
    }
    return views;
  };
  for (const RoleShape& r : *shapes) {
    const auto& f = tc.formats[r.role];
    if (fixture != nullptr && fixture->parts) {
      if (auto stored = fixture->parts(r.role, f); !stored.empty()) {
        const auto list = format::PartsOf(f);
        ASSERT_TRUE(list.has_value());
        ASSERT_EQ(stored.size(), list->size()) << tc.ref.kind << ": role " << r.role;
        for (const auto& [part, bytes] : stored) {
          const auto want = list->Find(part);
          ASSERT_TRUE(want.has_value()) << tc.ref.kind << ": role " << r.role;
          ASSERT_EQ(bytes.size(), want->bytes) << tc.ref.kind << ": role " << r.role;
        }
        given_parts[r.role] = std::move(stored);
        const std::vector<ref::PartView> views = views_of(r.role);
        io.weights[r.role].resize(ir::Elements(f.shape));
        const std::uint64_t matrices = format::Matrices(f);
        const std::size_t per = io.weights[r.role].size() / matrices;
        for (std::uint64_t m = 0; m < matrices; ++m) {
          ASSERT_TRUE(ref::DecodeRows(f, views, m, 0, f.shape.ne[1],
                                      std::span(io.weights[r.role]).subspan(m * per, per)));
        }
        io.weight_shapes[r.role] = f.shape;
        continue;
      }
    }
    std::vector<float> v(ir::Elements(f.shape));
    const bool norm = f.shape.rank == 1;
    const auto range = tc.ranges.find(r.role);
    for (float& x : v) {
      x = range != tc.ranges.end() ? range->second.first + (range->second.second * (1.0F + u(rng)))
          : norm                   ? 1.0F + (0.25F * u(rng))
                                   : 0.3F * u(rng);
    }
    if (fixture != nullptr && fixture->weight) {
      if (auto given = fixture->weight(r.role, f); !given.empty()) {
        ASSERT_EQ(given.size(), v.size()) << tc.ref.kind << ": role " << r.role;
        v = std::move(given);
      }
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

  std::map<std::pair<ir::WeightRef, format::PartRole>, std::uint64_t> weight_addrs;
  for (const StepWeight& w : graph->step.weights) {
    const std::vector<ref::PartView> views = views_of(w.ref.role);
    ASSERT_TRUE(exec->Bind(w.tensor, views));
    for (const ref::PartView& part : views) {
      const std::uint64_t addr = mem.Allocate(part.bytes.size() + 4096);
      mem.Upload(addr, part.bytes);
      weight_addrs[{w.ref, part.role}] = addr;
    }
  }
  // An expert array's parts, each its experts' packed extents one after
  // another, as an opened artifact's slice binding names them (serving's
  // Addresses::expert_part): by stage and part name. Given stored parts
  // only (TokenFixture::parts, the experts packed at one pitch); a synthetic
  // case's encoded table binds no slices.
  std::map<std::pair<std::uint16_t, std::string>, kn::ExpertPartBinding> expert_parts;
  for (const StepWeight& w : graph->step.weights) {
    if (!w.ref.expert_array || !given_parts.contains(w.ref.role)) continue;
    const auto& f = graph->step.graph.tensor(w.tensor).format;
    auto one = f;
    one.shape.rank = 2;
    one.shape.ne[2] = one.shape.ne[3] = 1;
    const auto extents = format::PartsOf(one);
    ASSERT_TRUE(extents.has_value());
    const std::uint64_t matrices = format::Matrices(f);
    const std::vector<ref::PartView> views = views_of(w.ref.role);
    for (const auto& [name, role] : w.parts) {
      const auto view = std::ranges::find(views, role, &ref::PartView::role);
      const auto extent = extents->Find(role);
      ASSERT_TRUE(view != views.end() && extent.has_value() && matrices > 0);
      const std::uint64_t bytes = view->bytes.size();
      ASSERT_EQ(bytes % matrices, 0U);
      ASSERT_GE(bytes / matrices, extent->readable);
      expert_parts[{w.ref.stage, name}] = {.address = weight_addrs.at({w.ref, role}),
                                           .bytes = bytes,
                                           .pitch = bytes / matrices,
                                           .format = one,
                                           .role = role};
    }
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
    if (fixture != nullptr && fixture->state) {
      if (auto given = fixture->state(st, values.size()); !given.empty()) {
        ASSERT_EQ(given.size(), values.size()) << tc.ref.kind << ": state " << st.ref.tensor;
        values = std::move(given);
      }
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
      if (fixture != nullptr && fixture->input) {
        if (auto given = fixture->input(input.kind, f.size()); !given.empty()) {
          EXPECT_EQ(given.size(), f.size()) << tc.ref.kind << ": input";
          if (given.size() == f.size()) f = std::move(given);
        }
      }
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
        if (input.tensor == graph->image_mask_in) {
          const std::uint64_t n = ir::Elements(graph->step.graph.tensor(input.tensor).shape());
          std::vector<float> mask(static_cast<std::size_t>(n), 0.0F);
          for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = (i % 2 == 1) ? 1.0F : 0.0F;
          ASSERT_TRUE(exec->BindValues(input.tensor, mask));
          io.image_mask.assign(mask.begin(), mask.end());
          continue;
        }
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
    if (input.kind != InputKind::kCellPositions || input.values) {
      staged.push_back(input.tensor);
    }
  }

  const bool decoders = fixture != nullptr && fixture->decoders;
  const ex::Registry& registry = decoders ? env.decoder_registry() : env.registry();
  const kg::LowerOptions lower_options{.selected_source =
                                           decoders ? env.decoder_source() : nullptr};
  auto plan = pl::Plan(step.graph.Clone(), registry,
                       {.device_class = "sm_121",
                        .arch = 121,
                        .features = decoders ? std::uint32_t{ex::kBf16Mma} : 0U},
                       pl::Policy{},
                       {.staged = staged,
                        .written = kg::WrittenBytes,
                        .within = kg::WithinRoot,
                        .shape = &tc.shape,
                        .activation_alignment = 256,
                        .alignment_staged = staged});
  ASSERT_TRUE(plan.has_value()) << tc.ref.kind << " (" << tc.label << "): " << plan.error().detail;

  kn::Addresses measure_addrs;
  measure_addrs.weight = [&](const ir::WeightRef& ref, format::PartRole role) -> std::uint64_t {
    const auto it = weight_addrs.find({ref, role});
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
  if (!expert_parts.empty()) {
    measure_addrs.expert_part = [&](std::uint16_t stage,
                                    std::string_view name) -> std::optional<kn::ExpertPartBinding> {
      const auto it = expert_parts.find({stage, std::string(name)});
      if (it == expert_parts.end()) return std::nullopt;
      return it->second;
    };
  }

  const auto choices = kg::DeviceChoicesOf(env.launch());
  auto measured = kg::LowerStep(
      {*plan, step, tc.shape, measure_addrs, static_cast<std::uint32_t>(tc.stage.context)},
      registry, choices, lower_options);
  ASSERT_TRUE(measured.has_value())
      << tc.ref.kind << " (" << tc.label << "): " << measured.error().detail;

  const std::uint64_t act_bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  const std::uint64_t act_base = mem.Allocate(act_bytes);
  kn::Addresses bound_addrs = measure_addrs;
  bound_addrs.activations = act_base;
  bound_addrs.activation_bytes = act_bytes;

  auto lowered = kg::LowerStep(
      {*plan, step, tc.shape, bound_addrs, static_cast<std::uint32_t>(tc.stage.context)}, registry,
      choices, lower_options);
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
    if (slot.kind == kn::InputKind::kBlockPositions && slot.step_window) {
      // Lowering scopes fused QSA kBlockPositions to the O(chunk) step window
      // [first_block, first_block + slot.read) per section; slice from the
      // full-context reference input_bytes using the same first_block offset.
      ASSERT_LT(slot.segment, tc.shape.segments.size());
      ASSERT_GT(slot.cells.block, 0U);
      const std::uint32_t sections = std::max<std::uint32_t>(slot.sections, 1U);
      const std::size_t section_bytes = it->second.size() / sections;
      ASSERT_EQ(section_bytes * sections, it->second.size());
      const std::size_t total_blocks = section_bytes / sizeof(std::int32_t);
      const std::uint64_t first_block =
          std::uint64_t{tc.shape.segments[slot.segment].past} / slot.cells.block;
      ASSERT_LE(first_block + slot.read, total_blocks);
      const std::size_t window_section_bytes = slot.read * sizeof(std::int32_t);
      std::vector<std::byte> window(sections * window_section_bytes);
      for (std::uint32_t sec = 0; sec < sections; ++sec) {
        const std::size_t src_off = sec * section_bytes + first_block * sizeof(std::int32_t);
        std::memcpy(window.data() + sec * window_section_bytes, it->second.data() + src_off,
                    window_section_bytes);
      }
      ASSERT_EQ(window.size(), slot.bytes)
          << tc.ref.kind << " (" << tc.label << ") input size mismatch";
      it->second = std::move(window);
    }
    ASSERT_EQ(it->second.size(), slot.bytes)
        << tc.ref.kind << " (" << tc.label << ") input size mismatch";
    mem.Upload(slot.device_address, it->second);
  }

  auto bound = decoders ? kg::BoundGraph::Bind(
                              registry, lowered->plan, lowered->selected, env.decoder_launch(),
                              {env.launch().workspace().base, env.launch().scratch_size(0).value()})
                        : kg::BoundGraph::Bind(registry, lowered->plan);
  ASSERT_TRUE(bound.has_value()) << tc.ref.kind << " (" << tc.label
                                 << "): " << bound.error().detail;
  auto gpu_ran = bound->Run(env.launch());
  ASSERT_TRUE(gpu_ran.has_value())
      << tc.ref.kind << " (" << tc.label << "): " << gpu_ran.error().detail;
  env.Finish();
  if (fixture != nullptr && fixture->time) {
    // Each replay stages its inputs again, as serving stages every step's
    // (a plan may place an input where a later step's temporaries go, so a
    // replay without them reads stale cells); the staging alone is timed
    // and subtracted.
    const auto stage = [&] {
      for (const kn::InputSlot& slot : lowered->inputs)
        mem.Upload(slot.device_address, input_bytes.at(slot.tensor.v));
    };
    fixture->time([&](int n) {
      using Clock = std::chrono::steady_clock;
      env.Finish();
      const auto staged = Clock::now();
      for (int i = 0; i < n; ++i) stage();
      env.Finish();
      const auto start = Clock::now();
      for (int i = 0; i < n; ++i) {
        stage();
        auto again = bound->Run(env.launch());
        if (!again) {
          ADD_FAILURE() << tc.ref.kind << " (" << tc.label << ") replay " << i << ": "
                        << again.error().detail;
          return 0.0;
        }
      }
      env.Finish();
      const std::chrono::duration<double, std::micro> took = Clock::now() - start;
      const std::chrono::duration<double, std::micro> staging = start - staged;
      return std::max(0.0, took.count() - staging.count()) / std::max(n, 1);
    });
  }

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
    if (fixture != nullptr && fixture->check) {
      fixture->check(what, got, want);
      return;
    }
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
    if (fixture != nullptr && fixture->check) {
      fixture->check(std::format("state {}", st.ref.tensor), got_span, want_span);
      continue;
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

}  // namespace llmp::components::test_gpu

#endif  // LLMP_TESTS_UNIT_CATALOG_TOKEN_GPU_H_
