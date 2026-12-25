// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The remaining operations of the FP16 bridge's recorded plan under
// llmpalooza's launch context on a GB10 (label `gpu`; docs/backend-proof.md,
// P1; kernels/ggml/ops.h):
// - each is bit-identical in cudaMalloc memory, device VMM and host VMM
//   (BP-N3, D-034), and close to a CPU reference;
// - at Qwen2.5-0.5B's shapes each launches exactly what the bridge's
//   recorded plan launched there (docs/experiments/backend-proof-p0/
//   fp16-plan.json): the same kernel, grid, block and dynamic shared
//   memory, or the same copy, on the context's stream;
// - upstream's device-dependent fusion gate agrees with the fused kernels'
//   own selection, and the registry declares, binds and runs every new
//   implementation (D-053).
//
// Launches are recorded by tests/support's launch recorder, which wraps the
// CUDA runtime's launch and copy entry points when this test links
// (--wrap). GGML's `<<<>>>` launches reach the runtime through
// __cudaLaunchKernel, its programmatic-dependent launches through
// cudaLaunchKernelExC. The PDL attribute those carry is not compared, as
// the FP16 gate allows. The first seven launches of the fused decode step
// are also written as the recorder's JSON lines and must equal
// plan_record_sample.txt with the current pin's kernel names;
// with LLMP_TEST_PLAN_RECORD set they are also written to that file.

#include <cuda.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/fusion_ranks.h"
#include "execution/registry.h"
#include "execution/sampling.h"
#include "expected_error.h"
#include "ggml.h"
#include "ir/builder.h"
#include "kernels/common/device_backend.h"
#include "kernels/common/selected_operation.h"
#include "kernels/compose/kernel_set.h"
#include "kernels/ggml/capabilities.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/l2_prefetch.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/paging/paging.h"
#include "launch_recorder.h"
#include "legacy_stream.h"
#include "plan_record.h"
#include "planner/select.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/cuda/cuda_device_memory.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"

using llmp::test_support::Checked;

namespace {

using llmp::test_support::AwaitLegacySetup;

using llmp::base::Bytes;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::Access;
using llmp::providers::BackingKind;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::providers::VmmProvider;
using llmp::test_support::Event;
using llmp::test_support::EventKind;
using llmp::test_support::FailedCode;

// Qwen2.5-0.5B's shapes.
constexpr std::int64_t kWidth = 896;
constexpr std::int64_t kHead = 64;
constexpr std::int64_t kHeads = 14;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kKvWidth = kHead * kKvHeads;
constexpr std::int64_t kFfn = 4864;
constexpr std::int64_t kCells = 1024;
constexpr float kRopeBase = 1000000.0f;
constexpr float kScale = 0.125f;  // 64^-1/2

// The model's RoPE, as llama.cpp calls ggml_rope_ext for it.
ggml_tensor* QwenRope(ggml_context* context, ggml_tensor* x, ggml_tensor* positions) {
  return ggml_rope_ext(context, x, positions, nullptr, static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX,
                       32768, kRopeBase, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

enum class Memory : std::uint8_t { kCudaMalloc, kDeviceVmm, kHostVmm };

// Deterministic inputs in [-1, 1).
float Value(std::uint64_t seed, std::uint64_t i) {
  std::uint64_t x = (seed * 0x9E3779B97F4A7C15ULL) ^ (i + 0x632BE59BD9B4E019ULL);
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 29;
  return static_cast<float>(static_cast<double>(x >> 40) / static_cast<double>(1ULL << 23)) - 1.0f;
}

std::vector<float> Values(std::uint64_t seed, std::size_t count, float scale = 1.0f) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = Value(seed, i) * scale;
  }
  return values;
}

std::vector<ggml_fp16_t> Halves(std::uint64_t seed, std::size_t count, float scale) {
  std::vector<ggml_fp16_t> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = ggml_fp32_to_fp16(Value(seed, i) * scale);
  }
  return values;
}

// Bit patterns, so that +0 and -0 or two NaNs are told apart.
std::vector<std::uint32_t> Bits(const std::vector<float>& values) {
  std::vector<std::uint32_t> bits;
  bits.reserve(values.size());
  for (const float value : values) {
    bits.push_back(std::bit_cast<std::uint32_t>(value));
  }
  return bits;
}

void ExpectClose(const std::vector<float>& got, const std::vector<double>& want, double tolerance,
                 const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(std::isfinite(got[i])) << what << " at index " << i << " got non-finite " << got[i];
    ASSERT_TRUE(std::isfinite(want[i]))
        << what << " at index " << i << " expected non-finite " << want[i];
    worst = std::max(worst, std::abs(got[i] - want[i]) / (1.0 + std::abs(want[i])));
  }
  EXPECT_TRUE(std::isfinite(worst)) << what;
  EXPECT_LT(worst, tolerance) << what;
  std::cout << what << ": largest relative difference from the reference " << worst << "\n";
}

// The recorded plan's kernels these operations launch, by their id in
// fp16-plan.json's kernel table, with the mangled names recorded there.
std::string_view PlanKernel(int id) {
  switch (id) {
    case 3:
      return "_Z10cpy_scalarIXadL_ZN36_INTERNAL_ae89f889_6_cpy_cu_bfba63e212cpy_1_"
             "scalarIffEEvPKcPcE"
             "EEvS3_S4_lllllllllllllll";
    case 4:
      return "_Z11k_bin_bcastIXadL_ZN42_INTERNAL_d5c41c42_11_binbcast_cu_6840010b6op_"
             "addEffEEfffJPKf"
             "EEvPKT0_PKT1_PT2_jjj5uint3SB_SB_SB_SB_jjjjjjjjjjjDpT3_";
    case 6:
      return "_Z16k_get_rows_floatIffEvPKT_PKiPT0_ll5uint3mmmmmmmmm";
    case 7:
      return "_Z20k_get_rows_float_vecIfEvPKT_PKiPS0_ll5uint3mmmmmmmmm";
    case 8:
      return "_Z10k_set_rowsIfl6__halfEvPKT_PKT0_PT1_llllllllllllll5uint3S9_S9_S9_S9_";
    case 16:
      return "_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb0ELb0EffEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_"
             "args_devicePT6_i5uint3iiiSC_iiiSC_iiii";
    case 17:
      return "_Z13mul_mat_vec_fI6__halfS0_Li1ELi224ELb1ELb0EffEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_"
             "args_devicePT6_i5uint3iiiSC_iiiSC_iiii";
    case 18:
      return "_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb0ELb0EffEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_"
             "args_devicePT6_i5uint3iiiSC_iiiSC_iiii";
    case 19:
      return "_Z13mul_mat_vec_fI6__halfS0_Li1ELi256ELb1ELb0EffEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_"
             "args_devicePT6_i5uint3iiiSC_iiiSC_iiii";
    case 20:
      return "_Z13mul_mat_vec_fI6__halffLi1ELi224ELb1ELb0EffEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_"
             "args_devicePT6_i5uint3iiiSC_iiiSC_iiii";
    case 24:
      return "_Z9rope_neoxILb1ELb0Ef6__halfEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
    case 25:
      return "_Z9rope_neoxILb1ELb0EffEvPKT1_PT2_iiiiiiiiiiiPKifff14rope_corr_dimsfPKfPKlib";
    case 26:
      return "_Z12soft_max_f32ILb1ELi0ELi0EfEvPKfPKT2_S1_Pf15soft_max_params";
    case 27:
      return "_Z12soft_max_f32ILb1ELi256ELi256EfEvPKfPKT2_S1_Pf15soft_max_params";
    case 28:
      return "_Z21unary_gated_op_kernelIXadL_ZN38_INTERNAL_b65f5324_8_unary_cu_eb6d53667op_"
             "siluEfEEf"
             "EvPKT0_S3_PS1_llll";
    default:
      return "";
  }
}

// One launch of the recorded plan: a kernel by id with its grid, block and
// dynamic shared memory, or (id 0) a device-to-device copy of `bytes`.
struct Planned {
  int id = 0;
  std::array<unsigned, 3> grid{};
  std::array<unsigned, 3> block{};
  std::size_t shared = 0;
  std::size_t bytes = 0;
  // Where llmpalooza launches its own kernel instead of the recorded plan's:
  // the kernel's identifier, found in its mangled name (id is then -1).
  std::string_view own;
};

Planned PlanLaunch(int id, std::array<unsigned, 3> grid, std::array<unsigned, 3> block,
                   std::size_t shared = 0) {
  return {.id = id, .grid = grid, .block = block, .shared = shared, .bytes = 0, .own = {}};
}

Planned PlanCopy(std::size_t bytes) {
  return {.id = 0, .grid = {}, .block = {}, .shared = 0, .bytes = bytes, .own = {}};
}

Planned OwnLaunch(std::string_view kernel, std::array<unsigned, 3> grid,
                  std::array<unsigned, 3> block, std::size_t shared = 0) {
  return {.id = -1, .grid = grid, .block = block, .shared = shared, .bytes = 0, .own = kernel};
}

class GgmlOpsTest : public ::testing::Test {
 protected:
  static constexpr std::uint64_t kStaging = 64ULL << 20;

  void SetUp() override {
    memory_ = Checked(llmp::providers::cuda::OpenDeviceMemory(0));
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    staging_ = Vmm(BackingKind::kHost, Bytes(kStaging));
  }

  void TearDown() override {
    Finish();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : malloced_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
    for (const auto& [reservation, backing, size] : mapped_) {
      ASSERT_TRUE(memory_->Unmap(reservation, Bytes(0), size).has_value());
      ASSERT_TRUE(memory_->Release(backing).has_value());
      ASSERT_TRUE(memory_->Free(reservation).has_value());
    }
  }

  std::uint64_t Vmm(BackingKind kind, Bytes size) {
    const std::uint64_t granule = memory_->Granularity().value();
    const Bytes rounded((size.value() + granule - 1) / granule * granule);
    std::size_t kind_class = 0;
    for (std::size_t i = 0; i < memory_->Classes().size(); ++i) {
      if (memory_->Classes()[i].kind == kind) {
        kind_class = i;
      }
    }
    const auto reservation = Checked(memory_->Reserve(rounded));
    const auto backing = Checked(memory_->Create(kind_class, rounded));
    EXPECT_TRUE(memory_->Map(reservation, Bytes(0), backing).has_value());
    EXPECT_TRUE(memory_->SetAccess(reservation, Bytes(0), rounded, Access::kReadWrite).has_value());
    mapped_.push_back({reservation, backing, rounded});
    return Checked(memory_->RangeOf(reservation)).base;
  }

  std::uint64_t Allocate(Memory memory, std::size_t size) {
    switch (memory) {
      case Memory::kCudaMalloc: {
        void* pointer = nullptr;
        EXPECT_EQ(cudaMalloc(&pointer, size), cudaSuccess);
        malloced_.push_back(pointer);
        return reinterpret_cast<std::uintptr_t>(pointer);
      }
      case Memory::kDeviceVmm:
        return Vmm(BackingKind::kDevice, Bytes(size));
      case Memory::kHostVmm:
        return Vmm(BackingKind::kHost, Bytes(size));
    }
    return 0;
  }

  // Everything queued so far has run; the staging region is free again.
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
    staging_used_ = 0;
  }

  std::unique_ptr<LaunchContext> Launcher() {
    auto launch = LaunchContext::Create(0, *execution_, stream_, {.base = 0, .size = Bytes(0)});
    EXPECT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    return launch ? std::move(*launch) : nullptr;
  }

  // Copies host bytes into `address` through the staging region.
  void Upload(std::uint64_t address, const void* data, std::size_t size) {
    if (staging_used_ + size > kStaging) {
      Finish();
    }
    ASSERT_LE(size, kStaging);
    std::memcpy(reinterpret_cast<void*>(staging_ + staging_used_), data, size);  // NOLINT
    ASSERT_TRUE(
        execution_->Copy(stream_, address, staging_ + staging_used_, Bytes(size)).has_value());
    staging_used_ += (size + 255) / 256 * 256;
  }

  // Binds `tensor` to new memory of `memory` kind, holding `data` if given.
  template <typename T = float>
  ggml_tensor* Place(Memory memory, ggml_tensor* tensor, const std::vector<T>& data = {}) {
    const std::size_t size = ggml_nbytes(tensor);
    TensorArena::Bind(tensor, Allocate(memory, size));
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), size);
      Upload(reinterpret_cast<std::uintptr_t>(tensor->data), data.data(), size);
    }
    return tensor;
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    const std::size_t size = ggml_nbytes(tensor);
    Finish();
    EXPECT_LE(size, kStaging);
    EXPECT_TRUE(
        execution_
            ->Copy(stream_, staging_, reinterpret_cast<std::uintptr_t>(tensor->data), Bytes(size))
            .has_value());
    Finish();
    std::vector<T> values(size / sizeof(T));
    std::memcpy(values.data(), reinterpret_cast<const void*>(staging_), size);  // NOLINT
    return values;
  }

  // What `run` launched, on this context's stream.
  template <typename Run>
  std::vector<Event> Record(Run&& run) {
    std::vector<Event> launched;
    {
      llmp::test_support::Recording recording;
      std::forward<Run>(run)();
      launched = recording.Take();
    }
    const void* native = Checked(execution_->Submission(stream_)).handle;
    for (const Event& launch : launched) {
      EXPECT_EQ(launch.stream, native) << launch.name;
    }
    return launched;
  }

  std::unique_ptr<VmmProvider> memory_;
  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::uint64_t staging_ = 0;
  std::uint64_t staging_used_ = 0;
  std::vector<void*> malloced_;
  struct Mapped {
    llmp::providers::ReservationId reservation;
    llmp::providers::BackingId backing;
    Bytes size;
  };
  std::vector<Mapped> mapped_;
};

void Launched(const std::expected<void, KernelFailure>& result, const char* what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
}

// Every operation's outputs in one kind of memory.
struct Outputs {
  std::vector<float> picked;               // get_rows, the scalar kernel
  std::vector<float> picked_vec;           // get_rows, the vector kernel
  std::vector<ggml_fp16_t> cache;          // set_rows into a poisoned F16 cache
  std::vector<float> rotated;              // RoPE of Q
  std::vector<ggml_fp16_t> fused_cache;    // RoPE of K fused with its write
  std::vector<ggml_fp16_t> unfused_cache;  // RoPE of K, then set_rows
  std::vector<float> probabilities;        // soft_max over 256 cells
  std::vector<float> probabilities_wide;   // over 768 cells
  std::vector<float> merged;               // cont of permuted heads
  std::vector<float> merged_row;           // the same for one row: a copy
  std::vector<float> glu;                  // SwiGLU
  std::vector<float> biased;               // MMVF fused with a bias
  std::vector<float> biased_unfused;       // MMVF, then add
  std::vector<float> gated;                // MMVF fused gate, up and SwiGLU
  std::vector<float> gated_unfused;        // MMVF twice, then SwiGLU
};

constexpr std::int64_t kRows = 5;
constexpr std::array<std::int32_t, kRows> kPositions = {0, 1, 5, 76, 576};
constexpr std::array<std::int32_t, kRows> kPicks = {7, 0, 3, 3, 6};
constexpr std::array<std::int64_t, kRows> kSlots = {9, 2, 15, 0, 4};
constexpr std::uint16_t kPoisonHalf = 0x7e00;  // an F16 NaN no kernel writes

// The live registry's coarse fusion measurements (rank_data.h FusionRank)
// decide only whether the fused candidate stays first: a measured loss
// excludes it, and anything else (unmeasured, stale, neutral, a win) keeps
// the incumbent fusion first.
TEST_F(GgmlOpsTest, LiveFusionPreferencesDecideTheFusedCandidate) {
  namespace ex = llmp::execution;
  namespace ir = llmp::ir;
  namespace pl = llmp::planner;
  namespace kg = llmp::kernels::ggml;
  const char* module = kg::ModuleSourcesDigest();
  if (const char* expected = std::getenv("LLMP_TEST_EXPECT_MODULE_DIGEST")) {
    EXPECT_STREQ(module, expected);
  }
  std::uint64_t charged = 0;
  constexpr std::uint64_t budget = 64ULL << 20U;
  static_cast<void>(llmp::kernels::RegisterBuildKernels());
  auto created = llmp::kernels::CreateDeviceBackend(0, *execution_, stream_);
  ASSERT_TRUE(created.has_value());
  struct BackendLifetime {
    std::unique_ptr<llmp::kernels::DeviceBackend> backend;
    ~BackendLifetime() { backend->ReleaseWorkspaces(); }
  } life{std::move(*created)};
  const auto charge = [&](std::uint64_t bytes) {
    if (bytes > budget - charged) return false;
    charged += bytes;
    return true;
  };
  const auto refund = [&](std::uint64_t bytes) {
    EXPECT_LE(bytes, charged);
    charged -= bytes;
  };
  ASSERT_TRUE(life.backend->FundConstruction(charge, refund).has_value());
  ASSERT_TRUE(life.backend->Declare({}, charge, refund).has_value());
  std::vector<std::uint64_t> workspaces{
      Allocate(Memory::kCudaMalloc, life.backend->library_workspace_bytes())};
  if (life.backend->persistent_bytes() != 0) {
    workspaces.push_back(Allocate(Memory::kCudaMalloc, life.backend->persistent_bytes()));
  }
  ASSERT_TRUE(life.backend->BindWorkspaces(workspaces).has_value());
  // A second bind without a release lends the new library handle before the
  // old one is destroyed (the old one's live borrower would abort), and the
  // backend works through the new one.
  workspaces[0] = Allocate(Memory::kCudaMalloc, life.backend->library_workspace_bytes());
  ASSERT_TRUE(life.backend->BindWorkspaces(workspaces).has_value());
  const auto owned = life.backend->Backend();
  ASSERT_TRUE(owned.owner && owned.owner->Ready());
  const auto& table = owned.owner->backend();
  const auto& registry = *table.registry;
  const auto fused = registry.Find("ggml.rms_norm_mul.fused");
  ASSERT_TRUE(fused.has_value());
  EXPECT_NE(registry.at(*fused).revision.find(module), std::string::npos);
  const pl::Policy policy;
  pl::SelectionView selection(registry, table.device, policy, false, true, {}, {},
                              {.base = 256, .offset = 256, .within = table.within});
  const auto inspect = [&](std::uint64_t width, std::uint64_t rows) {
    SCOPED_TRACE(std::format("{}x{}", width, rows));
    ir::Builder builder;
    builder.SetOwner(0);
    const auto x =
        builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width, rows})));
    const auto weight =
        builder.Input(ir::Dense(llmp::format::Encoding::kF32, ir::ShapeOf({width})));
    const std::array operands{x, weight};
    builder.Output(
        builder.Fused(ir::FusedKind::kRmsNormMul, operands, ir::NormParams{.eps = 1e-6F})[0]);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph.has_value());
    const auto& node = graph->nodes().back();
    ex::FusionPreference preference = ex::FusionPreference::kUnmeasured;
    bool inspected = false;
    selection.Inspect(*graph, node, [&](const ex::CapabilityQuery& query) {
      inspected = true;
      preference = ex::FusionPreferenceFor(registry, query, "ggml.rms_norm_mul.fused");
    });
    ASSERT_TRUE(inspected);
    const auto candidates = selection.Candidates(*graph, node, node.key);
    ASSERT_FALSE(candidates.empty());
    if (preference == ex::FusionPreference::kDecomposition) {
      EXPECT_EQ(std::ranges::find(candidates, *fused), candidates.end());
    } else {
      EXPECT_EQ(candidates.front(), *fused);  // Stale/missing/neutral retain the incumbent.
    }
    std::cout << "fusion preference " << width << 'x' << rows << ' ' << static_cast<int>(preference)
              << "\n";
  };
  for (std::uint64_t width : {256U, 512U, 1024U, 4096U}) {
    for (std::uint64_t rows : {1U, 4U, 32U, 256U}) inspect(width, rows);
  }
}

// Each scratch planner (executor.cc kScratchPlanners) names an
// implementation this backend declares, once: a renamed or deleted kernel
// cannot leave a planner that never runs while its pool draw goes unpaid.
TEST(GgmlScratchPlannersTest, EachNamesOneDeclaredImplementation) {
  const auto implementations = llmp::kernels::ggml::Implementations();
  std::vector<std::string_view> seen;
  for (const std::string_view name : llmp::kernels::ggml::ScratchPlannedImplementations()) {
    EXPECT_TRUE(std::ranges::any_of(implementations, [&](const auto& i) { return i.name == name; }))
        << name;
    EXPECT_EQ(std::ranges::count(seen, name), 0) << name;
    seen.push_back(name);
  }
  EXPECT_FALSE(seen.empty());
}

TEST_F(GgmlOpsTest, NormMulWrapperPreservesStandaloneLaunchesAndOutputs) {
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  for (const std::int64_t width : {1, 1024}) {
    SCOPED_TRACE(width);
    auto arena = Checked(TensorArena::Create(16));
    auto* c = arena.context();
    constexpr std::int64_t rows = 3;
    const auto values = Values(41, static_cast<std::size_t>(width * rows));
    const auto weights = Values(53, static_cast<std::size_t>(width));
    auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows), values);
    auto* w = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, width), weights);
    auto* norm = Place(Memory::kCudaMalloc, ggml_rms_norm(c, x, 1e-6F));
    auto* output = Place(Memory::kCudaMalloc, ggml_mul(c, norm, w));
    Finish();
    const auto separate = Record([&] {
      EXPECT_TRUE(llmp::kernels::ggml::RmsNorm(*launch, norm));
      EXPECT_TRUE(llmp::kernels::ggml::Mul(*launch, output));
    });
    const auto reference = Download(output);
    const auto wrapped =
        Record([&] { EXPECT_TRUE(llmp::kernels::ggml::RmsNormThenMul(*launch, norm, output)); });
    EXPECT_EQ(Download(output), reference);
    EXPECT_EQ(Download(x), values);
    EXPECT_EQ(Download(w), weights);
    ASSERT_EQ(separate.size(), 2U);
    ASSERT_EQ(wrapped.size(), separate.size());
    for (std::size_t i = 0; i < separate.size(); ++i) {
      EXPECT_EQ(wrapped[i].kind, separate[i].kind);
      EXPECT_EQ(wrapped[i].name, separate[i].name);
      EXPECT_EQ(wrapped[i].grid, separate[i].grid);
      EXPECT_EQ(wrapped[i].block, separate[i].block);
      EXPECT_EQ(wrapped[i].shared, separate[i].shared);
      EXPECT_EQ(wrapped[i].stream, separate[i].stream);
    }
  }
}

TEST_F(GgmlOpsTest, F16ApeRowsWidenExactlyAcrossMemoryDomains) {
  const auto source = Halves(29, kWidth * 8, 4.0f);
  const std::vector<std::int32_t> picks(kPicks.begin(), kPicks.end());
  std::vector<float> want;
  for (const auto row : picks) {
    for (std::int64_t col = 0; col < kWidth; ++col) {
      want.push_back(ggml_fp16_to_fp32(source[static_cast<std::size_t>((row * kWidth) + col)]));
    }
  }
  for (const auto memory : {Memory::kCudaMalloc, Memory::kDeviceVmm, Memory::kHostVmm}) {
    auto arena = Checked(TensorArena::Create(8));
    auto launch = Launcher();
    auto* rows =
        Place(memory, ggml_new_tensor_2d(arena.context(), GGML_TYPE_F16, kWidth, 8), source);
    auto* ids = Place(memory, ggml_new_tensor_1d(arena.context(), GGML_TYPE_I32, kRows), picks);
    auto* gathered = Place(memory, ggml_get_rows(arena.context(), rows, ids));
    Launched(llmp::kernels::ggml::GetRows(*launch, gathered), "F16 APE gather");
    EXPECT_EQ(Bits(Download(gathered)), Bits(want));
  }
}

// Overlapping source rows are valid views, but cannot use cudaMemcpy2D.
TEST_F(GgmlOpsTest, ContCopiesOverlappingRowsWithoutFaultingTheContext) {
  auto arena = Checked(TensorArena::Create(8));
  auto* c = arena.context();
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  // GGML checks the dense element count before installing the view's
  // pitch, so the root holds 12 floats although the view reads only eight.
  const std::vector<float> values{0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1, -1};
  auto* root = Place(Memory::kDeviceVmm, ggml_new_tensor_1d(c, GGML_TYPE_F32, 12), values);
  auto* view = ggml_view_2d(c, root, 4, 3, 2 * sizeof(float), 0);
  auto* result = Place(Memory::kDeviceVmm, ggml_cont(c, view));
  ASSERT_TRUE(llmp::kernels::ggml::Cont(*launch, result));
  EXPECT_EQ(Download(result), (std::vector<float>{0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7}));
  EXPECT_FALSE(launch->faulted());
}

// I1: the output of MMVF needs only F32 alignment. 33 rows of F32 make a
// 132-byte column stride: 4 bytes, not 8, past a multiple of 8.
TEST_F(GgmlOpsTest, MulMatVecFWritesAFourNotEightByteOutputStride) {
  constexpr std::int64_t kRowsOut = 33;
  constexpr std::int64_t kColumns = 3;
  const auto weights = Halves(61, static_cast<std::size_t>(kWidth * kRowsOut), 0.1f);
  const auto input = Values(62, static_cast<std::size_t>(kWidth * kColumns));
  auto arena = Checked(TensorArena::Create(8));
  auto* c = arena.context();
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  auto* w =
      Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kRowsOut), weights);
  auto* x =
      Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, kColumns), input);
  auto* product = Place(Memory::kDeviceVmm, ggml_mul_mat(c, w, x));
  ASSERT_EQ(product->nb[1] % 8, 4U);
  Launched(llmp::kernels::ggml::MulMatVecF(*launch, product), "MMVF into a 4-not-8-byte stride");
  std::vector<double> want;
  for (std::int64_t col = 0; col < kColumns; ++col) {
    for (std::int64_t row = 0; row < kRowsOut; ++row) {
      double sum = 0.0;
      for (std::int64_t k = 0; k < kWidth; ++k) {
        sum += static_cast<double>(
                   ggml_fp16_to_fp32(weights[static_cast<std::size_t>(row * kWidth + k)])) *
               input[static_cast<std::size_t>(col * kWidth + k)];
      }
      want.push_back(sum);
    }
  }
  ExpectClose(Download(product), want, 1e-3, "MMVF with a 132-byte output stride");
  EXPECT_FALSE(launch->faulted());
}

TEST_F(GgmlOpsTest, GroupedStoresMatchPrimitiveFullBuffersAndChangedCapturedIndices) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(256));
  auto* c = arena.context();
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  const auto declared = kg::Implementations();
  const auto declaration =
      std::ranges::find(declared, kg::kSetRowsGroupedName, &llmp::execution::Implementation::name);
  ASSERT_NE(declaration, declared.end());
  const auto kernel = kg::Kernel::Bind(*declaration);
  ASSERT_TRUE(kernel);
  EXPECT_EQ(kernel->arity(), 0U);
  struct Operand {
    ggml_tensor *source, *ids, *ordinary_root, *grouped_root, *ordinary, *grouped;
    std::vector<float> values;
    std::vector<std::int64_t> indices;
    std::vector<ggml_fp16_t> poison;
  };
  std::vector<Operand> operands;
  std::vector<ggml_tensor*> grouped;
  const std::array<float, 12> special{0.0f,
                                      -0.0f,
                                      1.00048828125f,
                                      -1.00048828125f,
                                      65504.0f,
                                      65520.0f,
                                      std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity(),
                                      std::bit_cast<float>(0x7fc12345U),
                                      std::bit_cast<float>(0xffc12345U),
                                      0x1p-25f,
                                      -0x1p-25f};
  for (std::size_t index = 0; index < kg::kSetRowsGroupMax; ++index) {
    const std::int64_t width = index == 0 ? 257 : static_cast<std::int64_t>(1 + index * 3);
    const std::int64_t rows = static_cast<std::int64_t>(1 + index % 5);
    const std::int64_t planes = index == 0 ? 2 : 1;
    const std::int64_t batches = index == 0 ? 3 : 1;
    auto* source_root = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, rows + 2, planes, batches);
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(source_root)));
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = special[(i + index) % special.size()];
    source_root = Place(Memory::kCudaMalloc, source_root, values);
    auto* source = ggml_view_4d(c, source_root, width, rows, planes, batches, source_root->nb[1],
                                source_root->nb[2], source_root->nb[3], source_root->nb[1]);
    std::vector<std::int64_t> indices(static_cast<std::size_t>(rows));
    for (std::size_t row = 0; row < indices.size(); ++row)
      indices[row] = static_cast<std::int64_t>((row * 7 + index) % 37);
    auto* ids = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_I64, rows), indices);
    // Guard columns/rows and nonpacked per-plane strides stay poisoned.
    auto* ordinary_root = ggml_new_tensor_4d(c, GGML_TYPE_F16, width + 4, 39, planes, batches);
    std::vector<ggml_fp16_t> poison(static_cast<std::size_t>(ggml_nelements(ordinary_root)),
                                    std::bit_cast<ggml_fp16_t>(std::uint16_t{0x3555}));
    ordinary_root = Place(Memory::kDeviceVmm, ordinary_root, poison);
    auto* grouped_root =
        Place(Memory::kDeviceVmm,
              ggml_new_tensor_4d(c, GGML_TYPE_F16, width + 4, 39, planes, batches), poison);
    const auto destination = [&](ggml_tensor* root) {
      return ggml_view_4d(c, root, width, 37, planes, batches, root->nb[1], root->nb[2],
                          root->nb[3], root->nb[1] + sizeof(ggml_fp16_t));
    };
    auto* ordinary = ggml_set_rows(c, destination(ordinary_root), source, ids);
    auto* group = ggml_set_rows(c, destination(grouped_root), source, ids);
    grouped.push_back(group);
    operands.push_back({source_root, ids, ordinary_root, grouped_root, ordinary, group,
                        std::move(values), std::move(indices), std::move(poison)});
  }
  Finish();
  // Empty/over-capacity checks refuse without queuing any work.
  EXPECT_FALSE(kernel->Run(*launch, {}));
  auto too_many = grouped;
  too_many.push_back(grouped.front());
  EXPECT_FALSE(kernel->Run(*launch, too_many));
  const auto compare = [&]() {
    for (const auto& operand : operands) {
      const auto ordinary = Download<ggml_fp16_t>(operand.ordinary_root);
      const auto candidate = Download<ggml_fp16_t>(operand.grouped_root);
      EXPECT_EQ(
          std::memcmp(ordinary.data(), candidate.data(), ordinary.size() * sizeof(ggml_fp16_t)), 0);
      EXPECT_EQ(std::bit_cast<std::uint16_t>(candidate.front()), 0x3555U);
      EXPECT_EQ(std::bit_cast<std::uint16_t>(candidate.back()), 0x3555U);
    }
  };
  for (const auto& operand : operands) ASSERT_TRUE(kg::SetRows(*launch, operand.ordinary));
  const auto launches = Record([&] { EXPECT_TRUE(kernel->Run(*launch, grouped)); });
  ASSERT_EQ(launches.size(), 1U);
  EXPECT_EQ(launches.front().grid[1], kg::kSetRowsGroupMax);
  std::cout << "GROUPED_STORES_ORACLE descriptors=" << grouped.size()
            << " launches=" << launches.size() << " registers=" << launches.front().registers
            << " local_bytes=" << launches.front().local
            << " static_shared=" << launches.front().static_shared << '\n';
  compare();
  auto capture = launch->Capture([&](kg::LaunchContext& l) { return kernel->Run(l, grouped); });
  ASSERT_TRUE(capture);
  EXPECT_EQ(capture->nodes(), 1U);
  for (auto& operand : operands) {
    for (auto& value : operand.values) value = std::isfinite(value) ? value * -0.5f : value;
    for (auto& row : operand.indices) row = (row + 11) % 37;
    Upload(reinterpret_cast<std::uintptr_t>(operand.source->data), operand.values.data(),
           operand.values.size() * sizeof(float));
    Upload(reinterpret_cast<std::uintptr_t>(operand.ids->data), operand.indices.data(),
           operand.indices.size() * sizeof(std::int64_t));
    Upload(reinterpret_cast<std::uintptr_t>(operand.ordinary_root->data), operand.poison.data(),
           operand.poison.size() * sizeof(ggml_fp16_t));
    Upload(reinterpret_cast<std::uintptr_t>(operand.grouped_root->data), operand.poison.data(),
           operand.poison.size() * sizeof(ggml_fp16_t));
    ASSERT_TRUE(kg::SetRows(*launch, operand.ordinary));
  }
  Finish();
  ASSERT_TRUE(launch->Launch(*capture));
  compare();
  EXPECT_EQ(launch->scratch_peak().value(), 0U);
  EXPECT_FALSE(launch->faulted());
}

class GgmlOpsMemoryTest : public GgmlOpsTest {
 protected:
  Outputs Run(Memory memory) {
    auto arena = Checked(TensorArena::Create(128));
    ggml_context* c = arena.context();
    auto launch = Launcher();
    Outputs out;

    // get_rows: five ids of eight rows, and 128 ids of 130 rows.
    ggml_tensor* rows =
        Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 8), Values(1, kWidth * 8));
    ggml_tensor* ids = Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows),
                             std::vector<std::int32_t>(kPicks.begin(), kPicks.end()));
    ggml_tensor* picked = Place(memory, ggml_get_rows(c, rows, ids));
    ggml_tensor* many_rows =
        Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 130), Values(2, kWidth * 130));
    std::vector<std::int32_t> many(128);
    for (std::size_t i = 0; i < many.size(); ++i) {
      many[i] = static_cast<std::int32_t>((i * 37) % 130);
    }
    ggml_tensor* many_ids = Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_I32, 128), many);
    ggml_tensor* picked_vec = Place(memory, ggml_get_rows(c, many_rows, many_ids));
    EXPECT_FALSE(llmp::kernels::ggml::GetRowsVectorized(picked));
    EXPECT_TRUE(llmp::kernels::ggml::GetRowsVectorized(picked_vec));
    Launched(llmp::kernels::ggml::GetRows(*launch, picked), "get_rows");
    Launched(llmp::kernels::ggml::GetRows(*launch, picked_vec), "get_rows (vector)");

    // set_rows: five K rows into a 16-cell cache.
    const std::vector<ggml_fp16_t> poison(kKvWidth * 16, std::bit_cast<ggml_fp16_t>(kPoisonHalf));
    ggml_tensor* cache = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kKvWidth, 16), poison);
    ggml_tensor* values = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, kKvWidth, kRows),
                                Values(3, kKvWidth * kRows, 4.0f));
    ggml_tensor* slots = Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_I64, kRows),
                               std::vector<std::int64_t>(kSlots.begin(), kSlots.end()));
    Launched(llmp::kernels::ggml::SetRows(*launch, ggml_set_rows(c, cache, values, slots)),
             "set_rows");

    // RoPE of Q, and of K fused with its write or not.
    ggml_tensor* positions = Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_I32, kRows),
                                   std::vector<std::int32_t>(kPositions.begin(), kPositions.end()));
    ggml_tensor* q = Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, kHead, kHeads, kRows),
                           Values(4, kHead * kHeads * kRows, 2.0f));
    ggml_tensor* rotated = Place(memory, QwenRope(c, q, positions));
    Launched(llmp::kernels::ggml::Rope(*launch, rotated), "rope");
    ggml_tensor* k = Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, kHead, kKvHeads, kRows),
                           Values(5, kKvWidth * kRows, 2.0f));
    ggml_tensor* fused_cache =
        Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kKvWidth, 16), poison);
    ggml_tensor* fused_rope = QwenRope(c, k, positions);  // never written
    ggml_tensor* fused_write = ggml_set_rows(
        c, fused_cache, ggml_view_2d(c, fused_rope, kKvWidth, kRows, fused_rope->nb[2], 0), slots);
    Launched(llmp::kernels::ggml::RopeSetRows(*launch, fused_rope, fused_write),
             "rope fused with set_rows");
    ggml_tensor* unfused_cache =
        Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kKvWidth, 16), poison);
    ggml_tensor* k_rope = Place(memory, QwenRope(c, k, positions));
    ggml_tensor* unfused_write = ggml_set_rows(
        c, unfused_cache, ggml_view_2d(c, k_rope, kKvWidth, kRows, k_rope->nb[2], 0), slots);
    Launched(llmp::kernels::ggml::Rope(*launch, k_rope), "rope of K");
    Launched(llmp::kernels::ggml::SetRows(*launch, unfused_write), "set_rows of K");

    // soft_max over 256 and 768 cells, with a causal mask.
    ggml_tensor* probabilities = nullptr;
    ggml_tensor* probabilities_wide = nullptr;
    for (const std::int64_t cells : {256, 768}) {
      std::vector<float> mask(static_cast<std::size_t>(cells * kRows));
      for (std::int64_t r = 0; r < kRows; ++r) {
        for (std::int64_t col = 0; col < cells; ++col) {
          mask[static_cast<std::size_t>((r * cells) + col)] =
              col <= kPositions[static_cast<std::size_t>(r)]
                  ? 0.0f
                  : -std::numeric_limits<float>::infinity();
        }
      }
      ggml_tensor* scores =
          Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, cells, kRows, kHeads),
                Values(6, static_cast<std::size_t>(cells * kRows * kHeads), 8.0f));
      ggml_tensor* mask_tensor =
          Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, cells, kRows), mask);
      ggml_tensor* soft = Place(memory, ggml_soft_max_ext(c, scores, mask_tensor, kScale, 0.0f));
      Launched(llmp::kernels::ggml::SoftMax(*launch, soft), "soft_max");
      (cells == 256 ? probabilities : probabilities_wide) = soft;
    }

    // cont of the attention's heads: the scalar kernel, and for one row a
    // copy.
    ggml_tensor* heads = Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, kHead, kRows, kHeads),
                               Values(7, kHead * kRows * kHeads));
    ggml_tensor* merged =
        Place(memory, ggml_cont_2d(c, ggml_permute(c, heads, 0, 2, 1, 3), kWidth, kRows));
    Launched(llmp::kernels::ggml::Cont(*launch, merged), "cont");
    ggml_tensor* head_row = Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, kHead, 1, kHeads),
                                  Values(8, kHead * kHeads));
    ggml_tensor* merged_row =
        Place(memory, ggml_cont_2d(c, ggml_permute(c, head_row, 0, 2, 1, 3), kWidth, 1));
    Launched(llmp::kernels::ggml::Cont(*launch, merged_row), "cont of one row");

    // SwiGLU.
    ggml_tensor* gate_in = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, kFfn, kRows),
                                 Values(9, kFfn * kRows, 6.0f));
    ggml_tensor* up_in = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, kFfn, kRows),
                               Values(10, kFfn * kRows, 2.0f));
    ggml_tensor* glu = Place(memory, ggml_swiglu_split(c, gate_in, up_in));
    Launched(llmp::kernels::ggml::SwiGlu(*launch, glu), "swiglu");

    // MMVF with a bias, fused and not.
    ggml_tensor* x =
        Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth), Values(11, kWidth));
    ggml_tensor* w = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kWidth),
                           Halves(12, kWidth * kWidth, 0.1f));
    ggml_tensor* bias =
        Place(memory, ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth), Values(13, kWidth));
    ggml_tensor* product = ggml_mul_mat(c, w, x);  // never written
    ggml_tensor* biased = Place(memory, ggml_add(c, product, bias));
    Launched(llmp::kernels::ggml::MulMatVecBias(*launch, product, biased), "fused bias");
    ggml_tensor* product_unfused = Place(memory, ggml_mul_mat(c, w, x));
    ggml_tensor* biased_unfused = Place(memory, ggml_add(c, product_unfused, bias));
    Launched(llmp::kernels::ggml::MulMatVecF(*launch, product_unfused), "MMVF");
    Launched(llmp::kernels::ggml::Add(*launch, biased_unfused), "add");

    // MMVF with gate, up and SwiGLU, fused and not.
    ggml_tensor* w_gate = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kFfn),
                                Halves(14, kWidth * kFfn, 0.1f));
    ggml_tensor* w_up = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kFfn),
                              Halves(15, kWidth * kFfn, 0.1f));
    ggml_tensor* gate = ggml_mul_mat(c, w_gate, x);  // never written
    ggml_tensor* up = ggml_mul_mat(c, w_up, x);      // never written
    ggml_tensor* gated = Place(memory, ggml_swiglu_split(c, gate, up));
    Launched(llmp::kernels::ggml::MulMatVecGlu(*launch, gate, up, gated), "fused gate and up");
    ggml_tensor* gate_unfused = Place(memory, ggml_mul_mat(c, w_gate, x));
    ggml_tensor* up_unfused = Place(memory, ggml_mul_mat(c, w_up, x));
    ggml_tensor* gated_unfused = Place(memory, ggml_swiglu_split(c, gate_unfused, up_unfused));
    Launched(llmp::kernels::ggml::MulMatVecF(*launch, gate_unfused), "MMVF gate");
    Launched(llmp::kernels::ggml::MulMatVecF(*launch, up_unfused), "MMVF up");
    Launched(llmp::kernels::ggml::SwiGlu(*launch, gated_unfused), "swiglu of the products");
    EXPECT_EQ(launch->scratch_peak(), Bytes(0));
    EXPECT_FALSE(launch->faulted());

    out.picked = Download(picked);
    out.picked_vec = Download(picked_vec);
    out.cache = Download<ggml_fp16_t>(cache);
    out.rotated = Download(rotated);
    out.fused_cache = Download<ggml_fp16_t>(fused_cache);
    out.unfused_cache = Download<ggml_fp16_t>(unfused_cache);
    out.probabilities = Download(probabilities);
    out.probabilities_wide = Download(probabilities_wide);
    out.merged = Download(merged);
    out.merged_row = Download(merged_row);
    out.glu = Download(glu);
    out.biased = Download(biased);
    out.biased_unfused = Download(biased_unfused);
    out.gated = Download(gated);
    out.gated_unfused = Download(gated_unfused);
    return out;
  }
};

std::vector<std::uint16_t> HalfBits(const std::vector<ggml_fp16_t>& values) {
  std::vector<std::uint16_t> bits;
  bits.reserve(values.size());
  for (const ggml_fp16_t value : values) {
    bits.push_back(std::bit_cast<std::uint16_t>(value));
  }
  return bits;
}

// RoPE NEOX in double: position p rotates the pair (i, i + 32) of a head
// by p * base^(-2i/64).
std::vector<double> ReferenceRope(const std::vector<float>& x, std::int64_t heads) {
  std::vector<double> out(x.size());
  for (std::int64_t t = 0; t < kRows; ++t) {
    const double position = kPositions[static_cast<std::size_t>(t)];
    for (std::int64_t h = 0; h < heads; ++h) {
      const std::int64_t base = ((t * heads) + h) * kHead;
      for (std::int64_t i = 0; i < kHead / 2; ++i) {
        const double theta = position * std::pow(static_cast<double>(kRopeBase),
                                                 -2.0 * static_cast<double>(i) / kHead);
        const double x0 = x[static_cast<std::size_t>(base + i)];
        const double x1 = x[static_cast<std::size_t>(base + i + (kHead / 2))];
        out[static_cast<std::size_t>(base + i)] = (x0 * std::cos(theta)) - (x1 * std::sin(theta));
        out[static_cast<std::size_t>(base + i + (kHead / 2))] =
            (x0 * std::sin(theta)) + (x1 * std::cos(theta));
      }
    }
  }
  return out;
}

std::vector<double> ReferenceSoftMax(std::int64_t cells) {
  const std::vector<float> scores =
      Values(6, static_cast<std::size_t>(cells * kRows * kHeads), 8.0f);
  std::vector<double> out(scores.size());
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t r = 0; r < kRows; ++r) {
      const std::int64_t row = ((h * kRows) + r) * cells;
      const std::int64_t visible = kPositions[static_cast<std::size_t>(r)] + 1;
      double top = -std::numeric_limits<double>::infinity();
      for (std::int64_t col = 0; col < std::min(visible, cells); ++col) {
        top = std::max(top, scores[static_cast<std::size_t>(row + col)] * double{kScale});
      }
      double sum = 0.0;
      for (std::int64_t col = 0; col < std::min(visible, cells); ++col) {
        sum += std::exp((scores[static_cast<std::size_t>(row + col)] * double{kScale}) - top);
      }
      for (std::int64_t col = 0; col < cells; ++col) {
        out[static_cast<std::size_t>(row + col)] =
            col < visible
                ? std::exp((scores[static_cast<std::size_t>(row + col)] * double{kScale}) - top) /
                      sum
                : 0.0;
      }
    }
  }
  return out;
}

double Silu(double x) { return x / (1.0 + std::exp(-x)); }

// A product of F16 weights (as stored) and F32 activations, in double.
std::vector<double> ReferenceProduct(std::uint64_t seed, std::int64_t outputs,
                                     const std::vector<float>& x) {
  const std::vector<ggml_fp16_t> w = Halves(seed, static_cast<std::size_t>(kWidth * outputs), 0.1f);
  std::vector<double> out(static_cast<std::size_t>(outputs));
  for (std::int64_t o = 0; o < outputs; ++o) {
    double sum = 0.0;
    for (std::int64_t i = 0; i < kWidth; ++i) {
      sum += static_cast<double>(ggml_fp16_to_fp32(w[static_cast<std::size_t>((o * kWidth) + i)])) *
             x[static_cast<std::size_t>(i)];
    }
    out[static_cast<std::size_t>(o)] = sum;
  }
  return out;
}

// Fused and unfused outputs: reported, not judged; each is exact against
// its own bridge arm in P2 (BP-S1).
void ReportDifferences(const std::vector<float>& fused, const std::vector<float>& unfused,
                       const char* what) {
  std::size_t differ = 0;
  for (std::size_t i = 0; i < fused.size(); ++i) {
    differ +=
        std::bit_cast<std::uint32_t>(fused[i]) != std::bit_cast<std::uint32_t>(unfused[i]) ? 1 : 0;
  }
  std::cout << what << ": fused and unfused differ in " << differ << " of " << fused.size()
            << " elements\n";
}

TEST_F(GgmlOpsMemoryTest, EachOperationIsExactAcrossMemoryAndCloseToAReference) {
  const Outputs control = Run(Memory::kCudaMalloc);
  for (const Memory memory : {Memory::kDeviceVmm, Memory::kHostVmm}) {
    const Outputs got = Run(memory);
    EXPECT_EQ(Bits(got.picked), Bits(control.picked));
    EXPECT_EQ(Bits(got.picked_vec), Bits(control.picked_vec));
    EXPECT_EQ(HalfBits(got.cache), HalfBits(control.cache));
    EXPECT_EQ(Bits(got.rotated), Bits(control.rotated));
    EXPECT_EQ(HalfBits(got.fused_cache), HalfBits(control.fused_cache));
    EXPECT_EQ(HalfBits(got.unfused_cache), HalfBits(control.unfused_cache));
    EXPECT_EQ(Bits(got.probabilities), Bits(control.probabilities));
    EXPECT_EQ(Bits(got.probabilities_wide), Bits(control.probabilities_wide));
    EXPECT_EQ(Bits(got.merged), Bits(control.merged));
    EXPECT_EQ(Bits(got.merged_row), Bits(control.merged_row));
    EXPECT_EQ(Bits(got.glu), Bits(control.glu));
    EXPECT_EQ(Bits(got.biased), Bits(control.biased));
    EXPECT_EQ(Bits(got.biased_unfused), Bits(control.biased_unfused));
    EXPECT_EQ(Bits(got.gated), Bits(control.gated));
    EXPECT_EQ(Bits(got.gated_unfused), Bits(control.gated_unfused));
  }

  // Copies are exact: gathered rows, permuted heads, and F32 rounded once
  // to F16 in the cache, which is untouched elsewhere.
  const std::vector<float> rows = Values(1, kWidth * 8);
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::int64_t i = 0; i < kWidth; ++i) {
      ASSERT_EQ(control.picked[(r * kWidth) + static_cast<std::size_t>(i)],
                rows[(static_cast<std::size_t>(kPicks[r]) * kWidth) + static_cast<std::size_t>(i)]);
    }
  }
  const std::vector<float> many_rows = Values(2, kWidth * 130);
  for (std::size_t r = 0; r < 128; ++r) {
    for (std::int64_t i = 0; i < kWidth; ++i) {
      ASSERT_EQ(control.picked_vec[(r * kWidth) + static_cast<std::size_t>(i)],
                many_rows[(((r * 37) % 130) * kWidth) + static_cast<std::size_t>(i)]);
    }
  }
  const std::vector<float> values = Values(3, kKvWidth * kRows, 4.0f);
  for (std::size_t cell = 0; cell < 16; ++cell) {
    const auto* slot = std::ranges::find(kSlots, static_cast<std::int64_t>(cell));
    for (std::int64_t i = 0; i < kKvWidth; ++i) {
      const auto got = std::bit_cast<std::uint16_t>(
          control.cache[(cell * kKvWidth) + static_cast<std::size_t>(i)]);
      const std::uint16_t want =
          slot == kSlots.end()
              ? kPoisonHalf
              : std::bit_cast<std::uint16_t>(ggml_fp32_to_fp16(
                    values[(static_cast<std::size_t>(slot - kSlots.begin()) * kKvWidth) +
                           static_cast<std::size_t>(i)]));
      ASSERT_EQ(got, want) << cell << " " << i;
    }
  }
  const std::vector<float> heads = Values(7, kHead * kRows * kHeads);
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t i = 0; i < kHead; ++i) {
        ASSERT_EQ(control.merged[static_cast<std::size_t>((r * kWidth) + (h * kHead) + i)],
                  heads[static_cast<std::size_t>((((h * kRows) + r) * kHead) + i)]);
      }
    }
  }
  EXPECT_EQ(Bits(control.merged_row), Bits(Values(8, kHead * kHeads)));

  // RoPE under fast math: sinf and cosf of angles up to 576 radians, from
  // a single-precision power (6.5e-5 on spark-b, 2026-09-27).
  ExpectClose(control.rotated, ReferenceRope(Values(4, kHead * kHeads * kRows, 2.0f), kHeads), 5e-4,
              "rope");
  // The fused K write is the RoPE of K rounded to F16, as the unfused one.
  const std::vector<double> k_rope = ReferenceRope(Values(5, kKvWidth * kRows, 2.0f), kKvHeads);
  for (const auto* cache : {&control.fused_cache, &control.unfused_cache}) {
    std::vector<float> written;
    std::vector<double> want;
    for (std::size_t r = 0; r < kRows; ++r) {
      for (std::int64_t i = 0; i < kKvWidth; ++i) {
        written.push_back(
            ggml_fp16_to_fp32((*cache)[(static_cast<std::size_t>(kSlots[r]) * kKvWidth) +
                                       static_cast<std::size_t>(i)]));
        want.push_back(k_rope[(r * kKvWidth) + static_cast<std::size_t>(i)]);
      }
    }
    ExpectClose(written, want, 1e-3, cache == &control.fused_cache ? "fused K write" : "K write");
  }
  std::cout << "rope then set_rows and the fused write: "
            << (HalfBits(control.fused_cache) == HalfBits(control.unfused_cache) ? "identical"
                                                                                 : "differ")
            << "\n";

  ExpectClose(control.probabilities, ReferenceSoftMax(256), 1e-6, "soft_max, 256 cells");
  ExpectClose(control.probabilities_wide, ReferenceSoftMax(768), 1e-6, "soft_max, 768 cells");

  const std::vector<float> gate_in = Values(9, kFfn * kRows, 6.0f);
  const std::vector<float> up_in = Values(10, kFfn * kRows, 2.0f);
  std::vector<double> glu(gate_in.size());
  for (std::size_t i = 0; i < glu.size(); ++i) {
    glu[i] = Silu(gate_in[i]) * up_in[i];
  }
  ExpectClose(control.glu, glu, 1e-6, "swiglu");

  // The products: F16 weights, so a few units in the third place.
  const std::vector<float> x = Values(11, kWidth);
  const std::vector<float> bias = Values(13, kWidth);
  std::vector<double> biased = ReferenceProduct(12, kWidth, x);
  for (std::size_t i = 0; i < biased.size(); ++i) {
    biased[i] += bias[i];
  }
  ExpectClose(control.biased, biased, 2e-2, "fused bias");
  ExpectClose(control.biased_unfused, biased, 2e-2, "MMVF then add");
  ReportDifferences(control.biased, control.biased_unfused, "bias");
  const std::vector<double> gate = ReferenceProduct(14, kFfn, x);
  const std::vector<double> up = ReferenceProduct(15, kFfn, x);
  std::vector<double> gated(gate.size());
  for (std::size_t i = 0; i < gated.size(); ++i) {
    gated[i] = Silu(gate[i]) * up[i];
  }
  // Fused, F16 weights accumulate in F32 (the GLU's parameters are read as
  // the precision), so the fused products are far closer.
  ExpectClose(control.gated, gated, 1e-4, "fused gate and up");
  ExpectClose(control.gated_unfused, gated, 2e-2, "MMVF, MMVF, then swiglu");
  ReportDifferences(control.gated, control.gated_unfused, "gate and up");
}

// Each operation at Qwen2.5-0.5B's shapes launches what the bridge's
// recorded plan launched there. The shapes are llama.cpp's graph at the
// pin, built the same way; the rows are the recorded chunks' (1 for
// decode, 16, 17, 32 and 512 for prefill), and the recorded plan's
// sequences named are control-fused (CF), control-unfused (CU),
// heldout-fused (HF) and heldout-unfused (HU), with their sequence ids.
class GgmlOpsPlanMatchTest : public GgmlOpsTest {
 protected:
  // Compares what was recorded with the plan's launches, by kernel name
  // (normalized), grid, block and dynamic shared memory, or copy size.
  static void Matches(const std::vector<Event>& got, const std::vector<Planned>& want,
                      const std::string& what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (want[i].id == 0) {
        EXPECT_EQ(got[i].kind, EventKind::kCopy) << what << ": " << got[i].name;
        EXPECT_EQ(got[i].bytes, want[i].bytes) << what;
        continue;
      }
      if (!want[i].own.empty()) {
        EXPECT_EQ(got[i].kind, EventKind::kKernel) << what << ": " << got[i].name;
        EXPECT_NE(got[i].name.find(want[i].own), std::string::npos)
            << what << ": " << got[i].name << " is not " << want[i].own;
      } else {
        EXPECT_EQ(llmp::test_support::NormalizedKernelName(got[i].name),
                  llmp::test_support::NormalizedKernelName(PlanKernel(want[i].id)))
            << what << ": kernel " << want[i].id;
      }
      EXPECT_EQ(got[i].grid, want[i].grid) << what << ": kernel " << want[i].id;
      EXPECT_EQ(got[i].block, want[i].block) << what << ": kernel " << want[i].id;
      EXPECT_EQ(got[i].shared, want[i].shared) << what << ": kernel " << want[i].id;
    }
  }

  // A tensor in cudaMalloc memory; only indices need contents here.
  template <typename T = float>
  ggml_tensor* At(ggml_tensor* tensor, const std::vector<T>& data = {}) {
    return Place(Memory::kCudaMalloc, tensor, data);
  }

  template <typename T>
  static std::vector<T> Iota(std::int64_t count) {
    std::vector<T> values(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<T>(i);
    }
    return values;
  }

  static unsigned U(std::int64_t value) { return static_cast<unsigned>(value); }
};

TEST_F(GgmlOpsPlanMatchTest, PrefillAndDecodeOperationsLaunchAsRecorded) {
  auto launch = Launcher();
  for (const std::int64_t n : {1, 16, 17, 32, 512}) {
    auto arena = Checked(TensorArena::Create(64));
    ggml_context* c = arena.context();
    const std::string rows = std::to_string(n) + " rows";

    // get_rows over the last layer's rows (CF/CU 0 and 1, HF/HU 0-4): the
    // scalar kernel at [n, 4, 1], the vector kernel at 512 rows.
    ggml_tensor* hidden = At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, n));
    ggml_tensor* out_ids = At(ggml_new_tensor_1d(c, GGML_TYPE_I32, n), Iota<std::int32_t>(n));
    ggml_tensor* picked = At(ggml_get_rows(c, hidden, out_ids));
    Matches(Record([&] { Launched(llmp::kernels::ggml::GetRows(*launch, picked), "get_rows"); }),
            {n == 512 ? PlanLaunch(7, {512, 1, 1}, {256, 1, 1})
                      : PlanLaunch(6, {U(n), 4, 1}, {256, 1, 1})},
            "get_rows, " + rows);

    // Q's RoPE; K's RoPE and its KV write, unfused (CU, HU) and fused (CF,
    // HF); V's write of one element per row into the transposed cache.
    ggml_tensor* positions = At(ggml_new_tensor_1d(c, GGML_TYPE_I32, n), Iota<std::int32_t>(n));
    ggml_tensor* q =
        ggml_reshape_3d(c, At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, n)), kHead, kHeads, n);
    ggml_tensor* q_rope = At(QwenRope(c, q, positions));
    Matches(Record([&] { Launched(llmp::kernels::ggml::Rope(*launch, q_rope), "rope"); }),
            {PlanLaunch(25, {U(kHeads * n), 1, 1}, {1, 256, 1})}, "Q rope, " + rows);
    ggml_tensor* k = ggml_reshape_3d(c, At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kKvWidth, n)),
                                     kHead, kKvHeads, n);
    ggml_tensor* k_cache = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kKvWidth, kCells));
    ggml_tensor* k_ids = At(ggml_new_tensor_1d(c, GGML_TYPE_I64, n), Iota<std::int64_t>(n));
    ggml_tensor* k_rope = At(QwenRope(c, k, positions));
    ggml_tensor* k_write =
        ggml_set_rows(c, k_cache, ggml_view_2d(c, k_rope, kKvWidth, n, k_rope->nb[2], 0), k_ids);
    const unsigned write_blocks = U(((kKvWidth * n) + 255) / 256);
    Matches(Record([&] {
              Launched(llmp::kernels::ggml::Rope(*launch, k_rope), "rope");
              Launched(llmp::kernels::ggml::SetRows(*launch, k_write), "set_rows");
            }),
            {PlanLaunch(25, {U(kKvHeads * n), 1, 1}, {1, 256, 1}),
             PlanLaunch(8, {write_blocks, 1, 1}, {256, 1, 1})},
            "K rope then write, " + rows);
    ggml_tensor* fused_rope = QwenRope(c, k, positions);
    ggml_tensor* fused_write = ggml_set_rows(
        c, k_cache, ggml_view_2d(c, fused_rope, kKvWidth, n, fused_rope->nb[2], 0), k_ids);
    Matches(Record([&] {
              Launched(llmp::kernels::ggml::RopeSetRows(*launch, fused_rope, fused_write),
                       "rope_set_rows");
            }),
            {PlanLaunch(24, {U(kKvHeads * n), 1, 1}, {1, 256, 1})},
            "K rope fused with its write, " + rows);
    ggml_tensor* v_cache = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kCells, kKvWidth));
    ggml_tensor* v =
        ggml_reshape_2d(c, At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kKvWidth, n)), 1, kKvWidth * n);
    ggml_tensor* v_ids =
        At(ggml_new_tensor_1d(c, GGML_TYPE_I64, kKvWidth * n), Iota<std::int64_t>(kKvWidth * n));
    ggml_tensor* v_write =
        ggml_set_rows(c, ggml_reshape_2d(c, v_cache, 1, kCells * kKvWidth), v, v_ids);
    Matches(Record([&] { Launched(llmp::kernels::ggml::SetRows(*launch, v_write), "set_rows"); }),
            {PlanLaunch(8, {write_blocks, 1, 1}, {256, 1, 1})}, "V write, " + rows);

    // soft_max over 256 cells (CF/CU 0 and 1, HF/HU 0-2) and 768 (HF/HU 3
    // and 4, whose chunks run at 512 rows and at one).
    for (const std::int64_t cells : {256, 768}) {
      if ((cells == 256 && n == 512) || (cells == 768 && n != 1 && n != 512)) {
        continue;
      }
      ggml_tensor* scores = At(ggml_new_tensor_3d(c, GGML_TYPE_F32, cells, n, kHeads));
      ggml_tensor* mask = At(ggml_new_tensor_2d(c, GGML_TYPE_F32, cells, n));
      ggml_tensor* soft = At(ggml_soft_max_ext(c, scores, mask, kScale, 0.0f));
      Matches(Record([&] { Launched(llmp::kernels::ggml::SoftMax(*launch, soft), "soft_max"); }),
              {cells == 256 ? PlanLaunch(27, {U(n), 14, 1}, {256, 1, 1}, 1152)
                            : PlanLaunch(26, {U(n), 14, 1}, {1024, 1, 1}, 3200)},
              "soft_max over " + std::to_string(cells) + " cells, " + rows);
    }

    // The heads merged back: a 3,584-byte copy at one row (CF/CU 1, HF/HU 2
    // and 4). Over more rows, Cont copies a 16-byte-aligned F32 view with
    // contiguous dim-0 by Copy4dContigDim0Vec4Kernel (ops.cu): 16x16 float4
    // threads cover 64 values x 14 heads per z-slice, grid [1, 1, n].
    ggml_tensor* kqv = At(ggml_new_tensor_3d(c, GGML_TYPE_F32, kHead, n, kHeads));
    ggml_tensor* merged = At(ggml_cont_2d(c, ggml_permute(c, kqv, 0, 2, 1, 3), kWidth, n));
    Matches(Record([&] { Launched(llmp::kernels::ggml::Cont(*launch, merged), "cont"); }),
            {n == 1 ? PlanCopy(kWidth * sizeof(float))
                    : OwnLaunch("Copy4dContigDim0Vec4Kernel", {1, 1, U(n)}, {16, 16, 1})},
            "cont, " + rows);

    // SwiGLU: decode (n == 1) uses the recorded GGML scalar kernel (28);
    // multi-row aligned F32 SwiGLU uses GluF32Vec4Kernel (ops.cu) with 256
    // float4 threads per block (1024 elements/block along ne0) and grid.y = n.
    ggml_tensor* glu = At(ggml_swiglu_split(c, At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kFfn, n)),
                                            At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kFfn, n))));
    Matches(
        Record([&] { Launched(llmp::kernels::ggml::SwiGlu(*launch, glu), "swiglu"); }),
        {n == 1 ? PlanLaunch(28, {U(((kFfn * n) + 255) / 256), 1, 1}, {256, 1, 1})
                : OwnLaunch("GluF32Vec4Kernel", {U((kFfn + 1023) / 1024), U(n), 1}, {256, 1, 1})},
        "swiglu, " + rows);
    Finish();
  }
  EXPECT_FALSE(launch->faulted());
}

// The decode step's matrix products (CF 1, HF 2 and 4 fused; CU 1, HU 2 and
// 4 unfused).
TEST_F(GgmlOpsPlanMatchTest, DecodeProductsLaunchAsRecordedFusedAndNot) {
  auto launch = Launcher();
  auto arena = Checked(TensorArena::Create(64));
  ggml_context* c = arena.context();
  ggml_tensor* x = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth));
  ggml_tensor* ffn_x = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kFfn));
  ggml_tensor* wq = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kWidth));
  ggml_tensor* wk = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kKvWidth));
  ggml_tensor* w_gate = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kFfn));
  ggml_tensor* w_up = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kFfn));
  ggml_tensor* w_down = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kFfn, kWidth));
  ggml_tensor* bq = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth));
  ggml_tensor* bk = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kKvWidth));
  ggml_tensor* residual = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth));

  // Fused: Q (and O with the residual) and K, V with their biases at
  // [896] and [128] (kernel 17); down with the residual (19); gate, up and
  // SwiGLU (20, whose F16 weights accumulate in F32).
  ggml_tensor* q = ggml_mul_mat(c, wq, x);
  ggml_tensor* q_biased = At(ggml_add(c, q, bq));
  ggml_tensor* k = ggml_mul_mat(c, wk, x);
  ggml_tensor* k_biased = At(ggml_add(c, k, bk));
  ggml_tensor* down = ggml_mul_mat(c, w_down, ffn_x);
  ggml_tensor* out = At(ggml_add(c, down, residual));
  ggml_tensor* gate = ggml_mul_mat(c, w_gate, x);
  ggml_tensor* up = ggml_mul_mat(c, w_up, x);
  ggml_tensor* glu = At(ggml_swiglu_split(c, gate, up));
  for (ggml_tensor* product : {q, k, down, gate, up}) {
    EXPECT_TRUE(llmp::kernels::ggml::MulMatVecFusible(*launch, product));
  }
  Matches(
      Record([&] {
        Launched(llmp::kernels::ggml::MulMatVecBias(*launch, q, q_biased), "Q");
        Launched(llmp::kernels::ggml::MulMatVecBias(*launch, k, k_biased), "K");
        Launched(llmp::kernels::ggml::MulMatVecBias(*launch, down, out), "down");
        Launched(llmp::kernels::ggml::MulMatVecGlu(*launch, gate, up, glu), "gate and up");
      }),
      {PlanLaunch(17, {896, 1, 1}, {224, 1, 1}, 256), PlanLaunch(17, {128, 1, 1}, {224, 1, 1}, 256),
       PlanLaunch(19, {896, 1, 1}, {256, 1, 1}, 256),
       PlanLaunch(20, {4864, 1, 1}, {224, 1, 1}, 256)},
      "fused decode products");

  // Unfused: MMVF (16, and 18 for down) and the bias add at [4, 1, 1] (4).
  ggml_tensor* q_written = At(ggml_mul_mat(c, wq, x));
  ggml_tensor* q_added = At(ggml_add(c, q_written, bq));
  ggml_tensor* k_written = At(ggml_mul_mat(c, wk, x));
  ggml_tensor* down_written = At(ggml_mul_mat(c, w_down, ffn_x));
  ggml_tensor* gate_written = At(ggml_mul_mat(c, w_gate, x));
  Matches(
      Record([&] {
        Launched(llmp::kernels::ggml::MulMatVecF(*launch, q_written), "Q");
        Launched(llmp::kernels::ggml::Add(*launch, q_added), "bias");
        Launched(llmp::kernels::ggml::MulMatVecF(*launch, k_written), "K");
        Launched(llmp::kernels::ggml::MulMatVecF(*launch, down_written), "down");
        Launched(llmp::kernels::ggml::MulMatVecF(*launch, gate_written), "gate");
      }),
      {PlanLaunch(16, {896, 1, 1}, {224, 1, 1}, 128), PlanLaunch(4, {4, 1, 1}, {128, 1, 1}),
       PlanLaunch(16, {128, 1, 1}, {224, 1, 1}, 128), PlanLaunch(18, {896, 1, 1}, {256, 1, 1}, 128),
       PlanLaunch(16, {4864, 1, 1}, {224, 1, 1}, 128)},
      "unfused decode products");

  // Upstream fuses only one column: at two, the device's gate refuses, and
  // so does the fused implementation.
  ggml_tensor* two = At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 2));
  ggml_tensor* q2 = ggml_mul_mat(c, wq, two);
  EXPECT_FALSE(llmp::kernels::ggml::MulMatVecFusible(*launch, q2));
  EXPECT_EQ(
      FailedCode(llmp::kernels::ggml::MulMatVecBias(
          *launch, q2, At(ggml_add(c, q2, At(ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, 2)))))),
      KernelError::kRejected);
  EXPECT_FALSE(launch->faulted());
}

// The fused decode step's first seven launches (CF 1 from token 6: the
// attention norm, Q with its bias, Q's RoPE, K and V with theirs, K's RoPE
// with its write, V's write), recorded and written as the recorder's JSON
// lines, equal plan_record_sample.txt with the current pin's kernel names.
// Registers and shared memory are the runtime's. The recording
// covers the whole test, the inputs' uploads before the chunk included, so
// that an nsys trace of this test alone lines up with it (plan_compare.py
// --nsys).
TEST_F(GgmlOpsPlanMatchTest, DecodeStepStartRecordsAsTheSample) {
  llmp::test_support::Recording recording;
  auto launch = Launcher();
  auto arena = Checked(TensorArena::Create(64));
  ggml_context* c = arena.context();
  ggml_tensor* x = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth));
  ggml_tensor* norm_weight = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth));
  ggml_tensor* norm = At(ggml_rms_norm(c, x, 1e-6f));
  ggml_tensor* normed = At(ggml_mul(c, norm, norm_weight));
  auto biased = [&](std::int64_t width) {
    ggml_tensor* weight = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, width));
    ggml_tensor* bias = At(ggml_new_tensor_1d(c, GGML_TYPE_F32, width));
    ggml_tensor* product = ggml_mul_mat(c, weight, normed);
    return std::pair{product, At(ggml_add(c, product, bias))};
  };
  const auto [q, q_biased] = biased(kWidth);
  const auto [k, k_biased] = biased(kKvWidth);
  const auto [v, v_biased] = biased(kKvWidth);
  ggml_tensor* positions = At(ggml_new_tensor_1d(c, GGML_TYPE_I32, 1), Iota<std::int32_t>(1));
  ggml_tensor* q_rope = At(QwenRope(c, ggml_reshape_3d(c, q_biased, kHead, kHeads, 1), positions));
  ggml_tensor* k_cache = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kKvWidth, kCells));
  ggml_tensor* k_ids = At(ggml_new_tensor_1d(c, GGML_TYPE_I64, 1), Iota<std::int64_t>(1));
  ggml_tensor* k_rope = QwenRope(c, ggml_reshape_3d(c, k_biased, kHead, kKvHeads, 1), positions);
  ggml_tensor* k_write =
      ggml_set_rows(c, k_cache, ggml_view_2d(c, k_rope, kKvWidth, 1, k_rope->nb[2], 0), k_ids);
  ggml_tensor* v_cache = At(ggml_new_tensor_2d(c, GGML_TYPE_F16, kCells, kKvWidth));
  ggml_tensor* v_ids =
      At(ggml_new_tensor_1d(c, GGML_TYPE_I64, kKvWidth), Iota<std::int64_t>(kKvWidth));
  ggml_tensor* v_write = ggml_set_rows(c, ggml_reshape_2d(c, v_cache, 1, kCells * kKvWidth),
                                       ggml_reshape_2d(c, v_biased, 1, kKvWidth), v_ids);
  const std::vector<Event> uploads = recording.Take();
  Launched(llmp::kernels::ggml::RmsNormMul(*launch, norm, normed), "attention norm");
  Launched(llmp::kernels::ggml::MulMatVecBias(*launch, q, q_biased), "Q");
  Launched(llmp::kernels::ggml::Rope(*launch, q_rope), "Q's RoPE");
  Launched(llmp::kernels::ggml::MulMatVecBias(*launch, k, k_biased), "K");
  Launched(llmp::kernels::ggml::MulMatVecBias(*launch, v, v_biased), "V");
  Launched(llmp::kernels::ggml::RopeSetRows(*launch, k_rope, k_write), "K's RoPE and write");
  Launched(llmp::kernels::ggml::SetRows(*launch, v_write), "V's write");
  std::vector<Event> events = recording.Take();
  Finish();
  EXPECT_FALSE(launch->faulted());
  EXPECT_TRUE(recording.Take().empty());

  // Everything on the context's stream: the uploads are the provider's copies.
  const void* native = Checked(execution_->Submission(stream_)).handle;
  std::string outside;
  for (const Event& upload : uploads) {
    EXPECT_EQ(upload.kind, EventKind::kCopy);
    EXPECT_EQ(upload.api, "driver");
    EXPECT_EQ(upload.stream, native);
    outside += llmp::test_support::EventLine(upload);
  }
  std::string lines = llmp::test_support::ChunkLine(
      llmp::test_support::Chunk{.evaluation = 1, .chunk = 1, .rows = 1, .n_past = 32});
  for (Event& event : events) {
    EXPECT_EQ(event.stream, native) << event.name;
    event.stream = reinterpret_cast<const void*>(0x10);  // NOLINT(performance-no-int-to-ptr)
    lines += llmp::test_support::EventLine(event);
  }
  lines += llmp::test_support::EndChunkLine();
  const std::string_view sample = llmp::test_support::PlanRecordSample();
  EXPECT_EQ(lines, sample.substr(sample.find('\n') + 1));

  // For plan_compare.py by hand: the recording with this build's libraries.
  if (const char* out = std::getenv("LLMP_TEST_PLAN_RECORD")) {  // NOLINT(concurrency-mt-unsafe)
    std::ofstream file(out);
    file << llmp::test_support::HeaderLine("ggml_ops_test: the decode step's first launches",
                                           llmp::test_support::LoadedCublas())
         << outside << lines;
    EXPECT_TRUE(file.good()) << out;
  }
}

// The registry declares every new implementation, binds it by identity and
// runs it over its nodes (D-053); a stale or foreign declaration binds none.
TEST_F(GgmlOpsTest, TheRegistryDeclaresBindsAndRunsEveryNewImplementation) {
  const std::vector<llmp::execution::Implementation> declared =
      llmp::kernels::ggml::Implementations();
  const auto registry = Checked(llmp::execution::Registry::Create(declared));
  const std::array<std::pair<const char*, llmp::ir::OpKey>, 10> expected = {{
      {"ggml.get_rows", llmp::ir::Primitive(llmp::ir::Op::kGetRows)},
      {"ggml.set_rows", llmp::ir::Primitive(llmp::ir::Op::kCacheStore)},
      {"ggml.rope.neox", llmp::ir::Primitive(llmp::ir::Op::kRope)},
      {"ggml.rope_set_rows.fused", llmp::ir::Fused(llmp::ir::FusedKind::kRopeStore)},
      {"ggml.soft_max", llmp::ir::Primitive(llmp::ir::Op::kSoftMax)},
      {"ggml.cont", llmp::ir::Primitive(llmp::ir::Op::kCont)},
      {"ggml.swiglu", llmp::ir::Primitive(llmp::ir::Op::kGlu)},
      {"ggml.mul_mat_add.mmvf_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd)},
      {"llmp.mul_mat_add.bf16_vec", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulAdd)},
      {"ggml.mul_mat_glu.mmvf_fused", llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu)},
  }};
  for (const auto& [name, operation] : expected) {
    const std::size_t index = registry.Find(name).value_or(registry.size());
    ASSERT_LT(index, registry.size()) << name;
    EXPECT_EQ(registry.at(index).operation, operation) << name;
    const std::vector<llmp::execution::Choice> choices = {
        {.operation = operation, .implementation = name}};
    const auto plan = Checked(llmp::execution::Plan::Build(registry, choices));
    const auto bound = Checked(llmp::execution::Resolve(registry, plan));
    const auto kernel = llmp::kernels::ggml::Kernel::Bind(bound.at(0));
    ASSERT_TRUE(kernel.has_value()) << name;
    EXPECT_EQ(kernel->name(), name);
    EXPECT_EQ(kernel->operation(), operation);
  }
  // RMSNorm-mul's declarations are RmsNormMulKernel's, not Kernel's.
  EXPECT_FALSE(llmp::kernels::ggml::Kernel::Bind(declared[0]).has_value());
  // A declaration from a build with another module digest binds nothing.
  llmp::execution::Implementation stale = declared.back();
  stale.revision = "ggml tree 0; llmp module 0";
  EXPECT_EQ(FailedCode(llmp::kernels::ggml::Kernel::Bind(stale)), KernelError::kRejected);

  // A bound kernel runs its operation over its nodes, as the operation
  // does, and refuses the wrong number of nodes before any launch.
  const auto swiglu = Checked(
      llmp::kernels::ggml::Kernel::Bind(declared[registry.Find("ggml.swiglu").value_or(0)]));
  EXPECT_EQ(swiglu.arity(), 1U);
  auto arena = Checked(TensorArena::Create(8));
  ggml_context* c = arena.context();
  ggml_tensor* gate =
      Place(Memory::kDeviceVmm, ggml_new_tensor_1d(c, GGML_TYPE_F32, kFfn), Values(21, kFfn, 6.0f));
  ggml_tensor* up =
      Place(Memory::kDeviceVmm, ggml_new_tensor_1d(c, GGML_TYPE_F32, kFfn), Values(22, kFfn, 2.0f));
  ggml_tensor* by_kernel = Place(Memory::kDeviceVmm, ggml_swiglu_split(c, gate, up));
  ggml_tensor* direct = Place(Memory::kDeviceVmm, ggml_swiglu_split(c, gate, up));
  auto launch = Launcher();
  const std::array<ggml_tensor*, 1> nodes = {by_kernel};
  EXPECT_TRUE(swiglu.Check(std::span<const ggml_tensor* const>(nodes.data(), 1)).has_value());
  Launched(swiglu.Run(*launch, nodes), "swiglu by kernel");
  Launched(llmp::kernels::ggml::SwiGlu(*launch, direct), "swiglu");
  EXPECT_EQ(Bits(Download(by_kernel)), Bits(Download(direct)));
  const std::array<ggml_tensor*, 2> two = {by_kernel, direct};
  EXPECT_EQ(FailedCode(swiglu.Run(*launch, two)), KernelError::kRejected);
  EXPECT_FALSE(launch->faulted());
}

TEST_F(GgmlOpsTest, UnaryCapabilityMatchesItsLaunchDomain) {
  namespace ir = llmp::ir;
  namespace kg = llmp::kernels::ggml;
  namespace ex = llmp::execution;
  const auto* unary = kg::CapabilityOf("ggml.unary");
  ASSERT_NE(unary, nullptr);
  const std::array operands{ex::OperandFormat{.operand = 0,
                                              .encoding = llmp::format::Encoding::kF32,
                                              .layout = llmp::format::Layout::kDense}};
  const auto accepts = [&](ir::UnaryFn fn) {
    const ir::UnaryParams params{.fn = fn};
    const ex::CapabilityQuery query{.op = ir::Primitive(ir::Op::kUnary),
                                    .operands = operands,
                                    .arch = 121,
                                    .params = std::as_bytes(std::span(&params, 1))};
    return unary->accepts(query);
  };
  for (const auto fn :
       {ir::UnaryFn::kAbs, ir::UnaryFn::kSgn, ir::UnaryFn::kNeg, ir::UnaryFn::kSilu,
        ir::UnaryFn::kGeluTanh, ir::UnaryFn::kTanh, ir::UnaryFn::kRelu, ir::UnaryFn::kSigmoid,
        ir::UnaryFn::kExp, ir::UnaryFn::kSoftplus, ir::UnaryFn::kSqrt, ir::UnaryFn::kGeluErf,
        ir::UnaryFn::kSin, ir::UnaryFn::kCos, ir::UnaryFn::kLog})
    EXPECT_TRUE(accepts(fn)) << static_cast<int>(fn);
  EXPECT_FALSE(accepts(ir::UnaryFn::kSqr));
}

// The pinned GGML definition uses the tanh approximation, rather than ERF.
double GemmaGelu(double x) {
  return 0.5 * x * (1.0 + std::tanh(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x)));
}

TEST_F(GgmlOpsTest, GemmaGeGluMatchesTanhGeluAcrossRowsViewsAndMemoryDomains) {
  namespace kg = llmp::kernels::ggml;
  const std::array<float, 14> values{0.0f,
                                     -0.0f,
                                     1e-8f,
                                     -1e-8f,
                                     0.1f,
                                     -0.1f,
                                     1.0f,
                                     -1.0f,
                                     4.0f,
                                     -4.0f,
                                     100.0f,
                                     -100.0f,
                                     std::numeric_limits<float>::max(),
                                     -std::numeric_limits<float>::max()};
  for (const auto memory : {Memory::kCudaMalloc, Memory::kDeviceVmm, Memory::kHostVmm}) {
    auto arena = Checked(TensorArena::Create(192));
    auto* c = arena.context();
    auto launch = Launcher();
    for (const std::int64_t width : {2112, 704}) {
      const std::int64_t used = width == 704 ? 8 : 1;
      constexpr std::int64_t rows = 4;
      std::vector<float> both(static_cast<std::size_t>(2 * width * used * rows));
      std::vector<double> want;
      for (std::int64_t row = 0; row < used * rows; ++row) {
        for (std::int64_t j = 0; j < width; ++j) {
          const auto ix = static_cast<std::size_t>(row * 2 * width + j);
          const float gate = values[static_cast<std::size_t>(row + j) % values.size()];
          const float up = static_cast<float>((row + j) % 5 - 2) * 0.25f;
          both[ix] = gate;
          both[ix + static_cast<std::size_t>(width)] = up;
          want.push_back(GemmaGelu(gate) * up);
        }
      }
      auto* packed =
          Place(memory, ggml_new_tensor_3d(c, GGML_TYPE_F32, 2 * width, used, rows), both);
      auto* gate = ggml_view_3d(c, packed, width, used, rows, packed->nb[1], packed->nb[2], 0);
      auto* up = ggml_view_3d(c, packed, width, used, rows, packed->nb[1], packed->nb[2],
                              static_cast<std::size_t>(width) * sizeof(float));
      auto* glu = Place(memory, ggml_geglu_split(c, gate, up));
      Launched(kg::GeGlu(*launch, glu), "batched strided Gemma GeGLU");
      const auto got = Download(glu);
      for (const auto value : got) {
        EXPECT_TRUE(std::isfinite(value));
      }
      ExpectClose(got, want, 3e-6, "Gemma GeGLU tanh reference");
      for (std::int64_t row = 0; row < used * rows; ++row) {
        auto* g = ggml_view_1d(c, packed, width, static_cast<std::size_t>(row) * packed->nb[1]);
        auto* u = ggml_view_1d(c, packed, width,
                               static_cast<std::size_t>(row) * packed->nb[1] +
                                   static_cast<std::size_t>(width) * sizeof(float));
        auto* solo = Place(memory, ggml_geglu_split(c, g, u));
        Launched(kg::GeGlu(*launch, solo), "solo Gemma GeGLU");
        const auto begin = got.begin() + row * width;
        EXPECT_EQ(Bits(Download(solo)), Bits(std::vector<float>(begin, begin + width)));
      }
      // A packed gate/up pair can be overwritten exactly in place.
      auto* g = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows),
                      Values(90, static_cast<std::size_t>(width * rows), 7));
      auto* u = Place(memory, ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows),
                      Values(91, static_cast<std::size_t>(width * rows)));
      auto* ordinary = Place(memory, ggml_geglu_split(c, g, u));
      Launched(kg::GeGlu(*launch, ordinary), "packed GeGLU");
      const auto expected = Download(ordinary);
      auto* inplace = ggml_geglu_split(c, g, u);
      TensorArena::Bind(inplace, reinterpret_cast<std::uintptr_t>(g->data));
      Launched(kg::GeGlu(*launch, inplace), "GeGLU in place over gate");
      EXPECT_EQ(Bits(Download(inplace)), Bits(expected));
      EXPECT_EQ(launch->scratch_peak(), Bytes(0));
    }
  }
}

TEST_F(GgmlOpsTest, GemmaGeluUnaryAndRegistryUseTheTanhPrimitive) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(16));
  auto* c = arena.context();
  auto launch = Launcher();
  std::vector<float> input = Values(87, 2112 * 4, 8);
  input[0] = std::numeric_limits<float>::max();
  input[1] = -input[0];
  input[2] = -0.0f;
  input[3] = 1e-8f;
  auto* x = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, 2112, 4), input);
  auto* gelu = Place(Memory::kDeviceVmm, ggml_gelu(c, x));
  Launched(kg::Unary(*launch, gelu), "Gemma GELU-tanh");
  std::vector<double> want;
  for (const float v : input) {
    want.push_back(GemmaGelu(v));
  }
  const auto expected = Download(gelu);
  for (const auto value : expected) {
    EXPECT_TRUE(std::isfinite(value));
  }
  ExpectClose(expected, want, 1e-5, "Gemma GELU-tanh reference");
  auto* inplace = ggml_gelu_inplace(c, x);
  Launched(kg::Unary(*launch, inplace), "GELU-tanh in place");
  EXPECT_EQ(Bits(Download(inplace)), Bits(expected));
  auto* up = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, 2112, 4),
                   Values(88, input.size()));
  auto* glu = Place(Memory::kDeviceVmm, ggml_geglu_split(c, x, up));
  const auto registry = Checked(llmp::execution::Registry::Create(kg::Implementations()));
  const auto ix = registry.Find("ggml.geglu");
  ASSERT_TRUE(ix);
  const std::array<llmp::execution::Choice, 1> choices{
      {{.operation = llmp::ir::Primitive(llmp::ir::Op::kGlu), .implementation = "ggml.geglu"}}};
  const auto plan = Checked(llmp::execution::Plan::Build(registry, choices));
  const auto bound = Checked(llmp::execution::Resolve(registry, plan));
  auto kernel = Checked(kg::Kernel::Bind(bound.at(0)));
  const std::array<ggml_tensor*, 1> nodes{glu};
  Launched(kernel.Run(*launch, nodes), "GeGLU registry");
  const auto by_registry = Download(glu);
  Launched(kg::GeGlu(*launch, glu), "GeGLU direct");
  EXPECT_EQ(Bits(Download(glu)), Bits(by_registry));
  auto* erf = Place(Memory::kDeviceVmm, ggml_geglu_erf_split(c, x, up));
  EXPECT_EQ(FailedCode(kg::GeGlu(*launch, erf)), KernelError::kRejected);
  EXPECT_FALSE(launch->faulted());
}

TEST_F(GgmlOpsTest, GemmaFloatingGeGluFusionMatchesItsPrimitiveFallbackAndRefusesBatchFusion) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(48));
  auto* c = arena.context();
  auto launch = Launcher();
  for (const std::int64_t width : {2112, 704}) {
    auto* wg = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F16, 2816, width),
                     Halves(82, static_cast<std::size_t>(2816 * width), 0.025f));
    auto* wu = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F16, 2816, width),
                     Halves(83, static_cast<std::size_t>(2816 * width), 0.025f));
    for (const std::int64_t rows : {1, 4}) {
      auto* x = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, 2816, rows),
                      Values(84, static_cast<std::size_t>(2816 * rows)));
      auto* gate = Place(Memory::kDeviceVmm, ggml_mul_mat(c, wg, x));
      auto* up = Place(Memory::kDeviceVmm, ggml_mul_mat(c, wu, x));
      ggml_prec_set_acc(gate, GGML_PREC_F32);
      ggml_prec_set_acc(up, GGML_PREC_F32);
      auto* glu = Place(Memory::kDeviceVmm, ggml_geglu_split(c, gate, up));
      const auto fallback = [&] {
        Launched(rows == 1 ? kg::MulMatVecF(*launch, gate) : kg::MulMatF(*launch, gate),
                 "Gemma floating gate");
        Launched(rows == 1 ? kg::MulMatVecF(*launch, up) : kg::MulMatF(*launch, up),
                 "Gemma floating up");
        Launched(kg::GeGlu(*launch, glu), "Gemma floating GeGLU fallback");
      };
      fallback();
      const auto want = Download(glu);
      const auto measure = [&](bool fused) {
        cudaEvent_t start{}, end{};
        EXPECT_EQ(cudaEventCreate(&start), cudaSuccess);
        EXPECT_EQ(cudaEventCreate(&end), cudaSuccess);
        auto stream =
            reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
        for (int i = 0; i < 8; ++i) {
          if (fused) {
            Launched(kg::MulMatVecGeGlu(*launch, gate, up, glu), "fusion warmup");
          } else {
            fallback();
          }
        }
        EXPECT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < 64; ++i) {
          if (fused) {
            Launched(kg::MulMatVecGeGlu(*launch, gate, up, glu), "fusion timing");
          } else {
            fallback();
          }
        }
        EXPECT_EQ(cudaEventRecord(end, stream), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(end), cudaSuccess);
        float ms = 0;
        EXPECT_EQ(cudaEventElapsedTime(&ms, start, end), cudaSuccess);
        EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
        EXPECT_EQ(cudaEventDestroy(end), cudaSuccess);
        return ms * 1000 / 64;
      };
      if (rows == 4) {
        EXPECT_EQ(FailedCode(kg::MulMatVecGeGlu(*launch, gate, up, glu)), KernelError::kRejected);
        if (std::getenv("LLMP_GEMMA_ACTIVATION_TIMING") != nullptr &&
            (width == 704 || std::getenv("LLMP_GEMMA_ACTIVATION_TIMING_N704_ONLY") == nullptr)) {
          const auto a1 = measure(false), a2 = measure(false);
          std::cout << "GEMMA_GEGLU_FLOAT k=2816 n=" << width << " rows=4 fallback1_us=" << a1
                    << " fallback2_us=" << a2 << " fused=unsupported\n";
        }
        continue;
      }
      ASSERT_TRUE(kg::MulMatVecFusible(*launch, up));
      Launched(kg::MulMatVecGeGlu(*launch, gate, up, glu), "Gemma floating fused GeGLU");
      const auto got = Download(glu);
      std::vector<double> reference(want.begin(), want.end());
      ExpectClose(got, reference, 3e-6, "fused versus primitive GeGLU");
      const auto registry = Checked(llmp::execution::Registry::Create(kg::Implementations()));
      const std::array<llmp::execution::Choice, 1> choices{
          {{.operation = llmp::ir::Fused(llmp::ir::FusedKind::kMatMulGlu),
            .implementation = "ggml.mul_mat_geglu.mmvf_fused"}}};
      const auto plan = Checked(llmp::execution::Plan::Build(registry, choices));
      const auto bound = Checked(llmp::execution::Resolve(registry, plan));
      auto kernel = Checked(kg::Kernel::Bind(bound.at(0)));
      const std::array<ggml_tensor*, 3> nodes{gate, up, glu};
      Launched(kernel.Run(*launch, nodes), "fused GeGLU registry");
      EXPECT_EQ(Bits(Download(glu)), Bits(got));
      if (std::getenv("LLMP_GEMMA_ACTIVATION_TIMING") != nullptr &&
          (width == 704 || std::getenv("LLMP_GEMMA_ACTIVATION_TIMING_N704_ONLY") == nullptr)) {
        // Include both products and the activation; inputs/weights stay resident.
        const auto a1 = measure(false), b = measure(true), a2 = measure(false);
        std::cout << "GEMMA_GEGLU_FLOAT k=2816 n=" << width << " rows=1 fallback1_us=" << a1
                  << " fused_us=" << b << " fallback2_us=" << a2 << "\n";
      }
    }
  }
}

TEST_F(GgmlOpsTest, GemmaAdversarialOddRowsAndUpOverwritePreserveEveryElement) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(32));
  auto* c = arena.context();
  auto launch = Launcher();
  constexpr std::int64_t width = 257;
  constexpr std::int64_t row_width = 2 * width + 7;
  constexpr std::int64_t rows = 6;
  const std::array<float, 12> gates{-0.0f,
                                    0.0f,
                                    std::numeric_limits<float>::denorm_min(),
                                    -std::numeric_limits<float>::denorm_min(),
                                    -6.0f,
                                    -5.0f,
                                    -4.0f,
                                    std::nextafter(-4.0f, 0.0f),
                                    1e-20f,
                                    -1e-20f,
                                    std::numeric_limits<float>::max(),
                                    -std::numeric_limits<float>::max()};
  std::vector<float> input(static_cast<std::size_t>(row_width * rows), 12345.0f);
  std::vector<double> want;
  for (std::int64_t row = 0; row < rows; ++row) {
    for (std::int64_t column = 0; column < width; ++column) {
      const auto at = static_cast<std::size_t>(row * row_width + column);
      const float gate = gates[static_cast<std::size_t>(row + column) % gates.size()];
      const float up = static_cast<float>((row + column) % 7 - 3) / 8.0f;
      input[at] = gate;
      input[at + width] = up;
      want.push_back(GemmaGelu(gate) * up);
    }
  }
  auto* storage =
      Place(Memory::kDeviceVmm, ggml_new_tensor_4d(c, GGML_TYPE_F32, row_width, 1, 3, 2), input);
  auto* gate =
      ggml_view_4d(c, storage, width, 1, 3, 2, storage->nb[1], storage->nb[2], storage->nb[3], 0);
  auto* up = ggml_view_4d(c, storage, width, 1, 3, 2, storage->nb[1], storage->nb[2],
                          storage->nb[3], width * sizeof(float));
  auto* glu = Place(Memory::kDeviceVmm, ggml_geglu_split(c, gate, up));
  const auto events = Record([&] { Launched(kg::GeGlu(*launch, glu), "odd padded GeGLU"); });
  ASSERT_EQ(events.size(), 1U);
  const auto got = Download(glu);
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_TRUE(std::isfinite(got[i])) << i;
    EXPECT_LE(std::abs(static_cast<double>(got[i]) - want[i]), 1e-5 * (1 + std::abs(want[i]))) << i;
  }
  EXPECT_EQ(Bits(Download(storage)), Bits(input));  // including row-padding canaries
  auto* packed_gate = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows),
                            Values(101, got.size()));
  auto* packed_up = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, width, rows),
                          Values(102, got.size()));
  auto* separate = Place(Memory::kDeviceVmm, ggml_geglu_split(c, packed_gate, packed_up));
  Launched(kg::GeGlu(*launch, separate), "independent GeGLU output");
  const auto expected = Download(separate);
  auto* overwrite_up = ggml_geglu_split(c, packed_gate, packed_up);
  TensorArena::Bind(overwrite_up, reinterpret_cast<std::uintptr_t>(packed_up->data));
  Launched(kg::GeGlu(*launch, overwrite_up), "overwrite packed up");
  EXPECT_EQ(Bits(Download(overwrite_up)), Bits(expected));
}

TEST_F(GgmlOpsTest, GemmaAdversarialRefusalsSubmitNoGpuWorkOrOutputWrites) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(32));
  auto* c = arena.context();
  auto launch = Launcher();
  auto* gate = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, 257, 3));
  auto* up = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F32, 257, 3));
  const std::vector<float> canary(257 * 3, -12345.0f);
  auto* glu = Place(Memory::kDeviceVmm, ggml_geglu_split(c, gate, up), canary);
  auto* old_view = ggml_view_2d(c, gate, 257, 3, gate->nb[1], 0);
  void* output = glu->data;
  Finish();
  const auto events = Record([&] {
    ++up->ne[1];
    EXPECT_EQ(FailedCode(kg::GeGlu(*launch, glu)), KernelError::kRejected);
    --up->ne[1];
    glu->data = static_cast<char*>(gate->data) + sizeof(float);
    EXPECT_EQ(FailedCode(kg::GeGlu(*launch, glu)), KernelError::kRejected);
    glu->data = output;
    gate->nb[0] += sizeof(float);
    EXPECT_EQ(FailedCode(kg::GeGlu(*launch, glu)), KernelError::kRejected);
    gate->nb[0] -= sizeof(float);
    glu->op_params[1] = 1;
    EXPECT_EQ(FailedCode(kg::GeGlu(*launch, glu)), KernelError::kRejected);
    glu->op_params[1] = 0;
    void* original_gate = gate->data;
    gate->data = up->data;
    glu->src[0] = old_view;
    EXPECT_EQ(FailedCode(kg::GeGlu(*launch, glu)), KernelError::kRejected);
    gate->data = original_gate;
    glu->src[0] = gate;
  });
  EXPECT_TRUE(events.empty());
  EXPECT_EQ(Bits(Download(glu)), Bits(canary));
  EXPECT_FALSE(launch->faulted());

  auto* x = Place(Memory::kDeviceVmm, ggml_new_tensor_1d(c, GGML_TYPE_F32, 32));
  auto* wg = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F16, 32, 64));
  auto* wu = Place(Memory::kDeviceVmm, ggml_new_tensor_2d(c, GGML_TYPE_F16, 32, 64));
  auto* g = ggml_mul_mat(c, wg, x);
  auto* u = ggml_mul_mat(c, wu, x);
  auto* fused = Place(Memory::kDeviceVmm, ggml_geglu_split(c, g, u));
  Finish();
  const auto precision_events = Record([&] {
    ggml_prec_set_acc(g, GGML_PREC_F32);
    EXPECT_EQ(FailedCode(kg::MulMatVecGeGlu(*launch, g, u, fused)), KernelError::kRejected);
    ggml_prec_set_acc(g, GGML_PREC_UNDEFINED);
    ggml_prec_set_acc(u, GGML_PREC_F32);
    EXPECT_EQ(FailedCode(kg::MulMatVecGeGlu(*launch, g, u, fused)), KernelError::kRejected);
    ggml_prec_set_acc(g, GGML_PREC_F32);
    void* saved = fused->data;
    fused->data = wg->data;
    EXPECT_EQ(FailedCode(kg::MulMatVecGeGlu(*launch, g, u, fused)), KernelError::kRejected);
    fused->data = saved;
  });
  EXPECT_TRUE(precision_events.empty());
  EXPECT_FALSE(launch->faulted());
  const auto registry = Checked(llmp::execution::Registry::Create(kg::Implementations()));
  const std::array<llmp::execution::Choice, 1> wrong{
      {{.operation = llmp::ir::Primitive(llmp::ir::Op::kAdd), .implementation = "ggml.geglu"}}};
  EXPECT_FALSE(llmp::execution::Plan::Build(registry, wrong));
}

TEST_F(GgmlOpsTest, GemmaAdversarialF32AndBf16FusionPreserveBroadcastChannels) {
  namespace kg = llmp::kernels::ggml;
  auto arena = Checked(TensorArena::Create(32));
  auto* c = arena.context();
  auto launch = Launcher();
  constexpr std::int64_t k = 64;
  constexpr std::int64_t n = 64;
  for (const auto type : {GGML_TYPE_F32, GGML_TYPE_BF16}) {
    auto* wg = ggml_new_tensor_2d(c, type, k, n);
    auto* wu = ggml_new_tensor_2d(c, type, k, n);
    const auto gv = Values(103, k * n, 0.5f);
    const auto uv = Values(104, k * n, 0.5f);
    if (type == GGML_TYPE_F32) {
      Place(Memory::kDeviceVmm, wg, gv);
      Place(Memory::kDeviceVmm, wu, uv);
    } else {
      std::vector<ggml_bf16_t> gb, ub;
      for (std::size_t i = 0; i < gv.size(); ++i) {
        gb.push_back(ggml_fp32_to_bf16(gv[i]));
        ub.push_back(ggml_fp32_to_bf16(uv[i]));
      }
      Place(Memory::kDeviceVmm, wg, gb);
      Place(Memory::kDeviceVmm, wu, ub);
    }
    auto* x = Place(Memory::kDeviceVmm, ggml_new_tensor_3d(c, GGML_TYPE_F32, k, 1, 3),
                    Values(105, k * 3));
    auto* g = Place(Memory::kDeviceVmm, ggml_mul_mat(c, wg, x));
    auto* u = Place(Memory::kDeviceVmm, ggml_mul_mat(c, wu, x));
    auto* glu = Place(Memory::kDeviceVmm, ggml_geglu_split(c, g, u));
    // F32/BF16 defaults already use F32 accumulation. Weights broadcast
    // across three independent input channels, with one column per channel.
    ASSERT_TRUE(kg::MulMatVecFusible(*launch, u));
    Launched(kg::MulMatVecF(*launch, g), "broadcast gate fallback");
    Launched(kg::MulMatVecF(*launch, u), "broadcast up fallback");
    Launched(kg::GeGlu(*launch, glu), "broadcast activation fallback");
    const auto expected = Download(glu);
    Launched(kg::MulMatVecGeGlu(*launch, g, u, glu), "broadcast GeGLU fusion");
    EXPECT_EQ(Bits(Download(glu)), Bits(expected)) << ggml_type_name(type);
  }
}

// llmp.sample (T6a): the device sampler against an exact FP64 reference.
// The draw's quality: a chi-square of many keyed draws against the exact
// distribution (the host sampler's draws held to the same bound beside it)
// and no draw outside the kept support; greedy rows exactly the host's
// token; scores within twice an F32 log-softmax's error of FP64 truth.
// Bounds: docs/experiments/m35-t6a-device-sampling/prereg.json.
namespace sample_rows {

using llmp::execution::SamplingKey;
using llmp::execution::SamplingParams;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr double kChiSquareZ = 4.75;  // one-sided p of about 1e-6

// The exact distribution SampleRow defines, in double: temperature, top-k,
// min-p and top-p by full sorts, ties to the lower ID.
std::vector<double> ExactDistribution(std::span<const float> row, const SamplingParams& p) {
  std::vector<double> prob(row.size(), 0.0);
  double max = -std::numeric_limits<double>::infinity();
  std::vector<std::int32_t> ids;
  for (std::size_t i = 0; i < row.size(); ++i) {
    if (row[i] > kNegInf) {
      max = std::max(max, static_cast<double>(row[i]));
      ids.push_back(static_cast<std::int32_t>(i));
    }
  }
  const auto at = [&](std::int32_t id) {
    return static_cast<double>(row[static_cast<std::size_t>(id)]);
  };
  std::ranges::stable_sort(ids, [&](std::int32_t a, std::int32_t b) { return at(a) > at(b); });
  if (p.temperature == 0 || p.top_k == 1) {
    prob[static_cast<std::size_t>(ids.front())] = 1;
    return prob;
  }
  if (p.top_k != 0 && p.top_k < ids.size()) ids.resize(p.top_k);
  std::vector<std::pair<double, std::int32_t>> kept;
  for (const std::int32_t id : ids) {
    const double w = std::exp((at(id) - max) / static_cast<double>(p.temperature));
    if (w >= static_cast<double>(p.min_p)) kept.emplace_back(w, id);
  }
  std::ranges::stable_sort(kept, [](const auto& a, const auto& b) { return a.first > b.first; });
  if (p.top_p < 1) {
    double total = 0;
    for (const auto& k : kept) total += k.first;
    const double target = static_cast<double>(p.top_p) * total;
    double cumulative = 0;
    std::size_t n = 0;
    while (n < kept.size()) {
      cumulative += kept[n++].first;
      if (cumulative >= target) break;
    }
    kept.resize(n);
  }
  double total = 0;
  for (const auto& k : kept) total += k.first;
  for (const auto& k : kept) prob[static_cast<std::size_t>(k.second)] = k.first / total;
  return prob;
}

struct Fit {
  double z = 0;             // Wilson-Hilferty's normal deviate of the chi-square
  std::size_t outside = 0;  // draws of a token the distribution excludes
};
Fit ChiSquare(const std::vector<double>& prob, std::span<const std::int32_t> draws) {
  std::vector<double> counts(prob.size(), 0.0);
  Fit fit;
  for (const std::int32_t d : draws) {
    if (d < 0 || std::cmp_greater_equal(d, prob.size()) || prob[static_cast<std::size_t>(d)] == 0) {
      ++fit.outside;
      continue;
    }
    counts[static_cast<std::size_t>(d)] += 1;
  }
  const auto n = static_cast<double>(draws.size());
  double x = 0;
  double pooled_e = 0;
  double pooled_o = 0;
  std::size_t buckets = 0;
  for (std::size_t i = 0; i < prob.size(); ++i) {
    const double e = n * prob[i];
    if (e >= 5) {
      x += (counts[i] - e) * (counts[i] - e) / e;
      ++buckets;
    } else if (prob[i] > 0) {
      pooled_e += e;
      pooled_o += counts[i];
    }
  }
  if (pooled_e > 0) {
    x += (pooled_o - pooled_e) * (pooled_o - pooled_e) / pooled_e;
    ++buckets;
  }
  if (buckets < 2) return fit;
  const double df = static_cast<double>(buckets - 1);
  const double v = 2.0 / (9.0 * df);
  fit.z = (std::cbrt(x / df) - (1 - v)) / std::sqrt(v);
  return fit;
}

// FP64 truth, and a plain F32 log-softmax's, of token `id`; the logsumexp.
struct Scores {
  double truth = 0;
  double f32 = 0;
  double lse = 0;
  double lse_f32 = 0;
};
Scores ScoresOf(std::span<const float> row, std::int32_t id) {
  double max = -std::numeric_limits<double>::infinity();
  float fmax = kNegInf;
  for (const float v : row) {
    max = std::max(max, static_cast<double>(v));
    fmax = std::max(fmax, v);
  }
  double sum = 0;
  float fsum = 0;
  for (const float v : row) {
    if (v > kNegInf) {
      sum += std::exp(static_cast<double>(v) - max);
      fsum += std::exp(v - fmax);
    }
  }
  const double lse = max + std::log(sum);
  const float lse_f32 = fmax + std::log(fsum);
  const float x = row[static_cast<std::size_t>(id)];
  return {.truth = static_cast<double>(x) - lse,
          .f32 = static_cast<double>(x - lse_f32),
          .lse = lse,
          .lse_f32 = static_cast<double>(lse_f32)};
}

// A row shaped like a language model's: spread logits with a few leading
// tokens; `ties` rounds them to half units, so boundaries fall on ties.
std::vector<float> Row(std::uint64_t seed, std::size_t n, bool ties, std::size_t padding = 0) {
  std::vector<float> row = Values(seed, n, 6.0F);
  for (std::size_t i = 0; i < n; ++i) {
    if (i % 97 == 3) row[i] += 6.0F;
    if (ties) row[i] = std::round(row[i] * 2.0F) / 2.0F;
  }
  for (std::size_t i = n - padding; i < n; ++i) row[i] = kNegInf;
  return row;
}

}  // namespace sample_rows

// BP-20: parallel GPU speculative rejection verification kernel parity:
//  1) P == Q guarantees 100.000% acceptance across top-p / temp sampling.
//  2) P != Q matches target marginal TV distance, strictly emits y_r != d_r on
//     rejection, and passes randomized PIT uniformity (Kolmogorov-Smirnov).
//  3) Point-mass drafts, bonus rows, greedy rows, and T6a-3 score_top match host.
TEST_F(GgmlOpsTest, VerifySampledDraftRowsMatchesReferenceAndUniformPit) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  using llmp::execution::kDraftStream;
  using llmp::execution::kSampleRecordWords;
  using llmp::kernels::paging::SampledVerifyRowDesc;
  using llmp::kernels::paging::VerifySampledDraftRows;

  auto launch = Launcher();
  ASSERT_TRUE(launch);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() { cudaStreamDestroy(s); }
  } stream_guard{stream};

  const auto upload_floats = [](const std::vector<float>& host) {
    float* dev = nullptr;
    EXPECT_EQ(cudaMalloc(&dev, host.size() * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    return dev;
  };
  const auto run_descs = [&](const std::vector<SampledVerifyRowDesc>& host_descs) {
    SampledVerifyRowDesc* dev_descs = nullptr;
    std::int32_t* dev_out = nullptr;
    const std::size_t count = host_descs.size();
    const std::size_t out_words = count * kSampleRecordWords;
    EXPECT_EQ(cudaMalloc(&dev_descs, count * sizeof(SampledVerifyRowDesc)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dev_out, out_words * sizeof(std::int32_t)), cudaSuccess);
    std::vector<SampledVerifyRowDesc> patched = host_descs;
    for (std::size_t i = 0; i < count; ++i) {
      patched[i].out_record = reinterpret_cast<std::uint64_t>(dev_out + (i * kSampleRecordWords));
    }
    EXPECT_EQ(cudaMemcpy(dev_descs, patched.data(), count * sizeof(SampledVerifyRowDesc),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_TRUE(VerifySampledDraftRows(dev_descs, static_cast<std::uint32_t>(count), stream));
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<std::int32_t> host_out(out_words);
    EXPECT_EQ(cudaMemcpy(host_out.data(), dev_out, out_words * sizeof(std::int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    cudaFree(dev_descs);
    cudaFree(dev_out);
    std::vector<llmp::execution::SampleRecord> recs;
    recs.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      recs.push_back(llmp::execution::UnpackSampleRecord(
          std::span(host_out).subspan(i * kSampleRecordWords).first<kSampleRecordWords>()));
    }
    return recs;
  };

  std::vector<llmp::execution::SamplingCandidate> scratch;

  // 1. P == Q => 100.000% acceptance.
  {
    constexpr int kVocab = 2048;
    const SamplingParams params{.temperature = 0.7F, .top_p = 0.95F};
    const std::vector<float> p_host = Row(123, kVocab, false, 64);
    float* dev_p = upload_floats(p_host);
    constexpr std::size_t kTrials = 128;
    std::vector<SampledVerifyRowDesc> descs;
    std::vector<std::int32_t> drafts;
    descs.reserve(kTrials);
    drafts.reserve(kTrials);
    for (std::size_t t = 0; t < kTrials; ++t) {
      const SamplingKey draft_key{.seed = 777, .stream = kDraftStream, .position = t};
      auto d = llmp::execution::Sample(p_host, params, draft_key, scratch);
      ASSERT_TRUE(d.has_value());
      drafts.push_back(*d);
      descs.push_back({.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
                       .q_logits = reinterpret_cast<std::uint64_t>(dev_p),
                       .seed = 777,
                       .stream = 0,
                       .position = t,
                       .n = kVocab,
                       .draft_token = *d,
                       .temperature = params.temperature,
                       .top_k = params.top_k,
                       .top_p = params.top_p,
                       .min_p = params.min_p,
                       .score_top = (t % 3 == 0) ? 10U : (t % 3 == 1 ? 2U : 0U)});
    }
    const auto recs = run_descs(descs);
    for (std::size_t t = 0; t < kTrials; ++t) {
      ASSERT_EQ(recs[t].status, 0);
      EXPECT_EQ(recs[t].token, drafts[t]) << "P == Q must accept draft at trial " << t;
      if (descs[t].score_top > 0) {
        const auto want = llmp::execution::SampleRow(p_host, params, {.seed = 777, .position = t},
                                                     scratch, recs[t].token, descs[t].score_top);
        EXPECT_EQ(recs[t].count, want.count);
        EXPECT_EQ(recs[t].rank, want.rank);
        for (std::uint32_t k = 0; k < want.count; ++k) {
          EXPECT_EQ(recs[t].top[k].id, want.top[k].id);
        }
      }
    }
    cudaFree(dev_p);
  }

  // 2. P != Q: marginal TV distance + strict y_r != d_r on rejection + PIT KS uniformity.
  {
    constexpr int kVocab = 32;
    const SamplingParams params{.temperature = 0.85F, .top_p = 0.95F};
    std::vector<float> p_host(kVocab, 0.0F);
    std::vector<float> q_host(kVocab, 0.0F);
    for (std::size_t i = 0; i < static_cast<std::size_t>(kVocab); ++i) {
      p_host[i] = -0.18F * static_cast<float>(i) + (i == 5 ? 1.8F : 0.0F);
      q_host[i] = -0.15F * static_cast<float>(static_cast<std::size_t>(kVocab) - 1 - i) +
                  (i == 2 ? 1.4F : 0.0F);
    }
    float* dev_p = upload_floats(p_host);
    float* dev_q = upload_floats(q_host);
    const auto exact_p = ExactDistribution(p_host, params);
    constexpr std::size_t kSamples = 4096;
    std::vector<SampledVerifyRowDesc> descs;
    std::vector<std::int32_t> drafts;
    descs.reserve(kSamples);
    drafts.reserve(kSamples);
    for (std::size_t i = 0; i < kSamples; ++i) {
      const SamplingKey draft_key{.seed = 9001, .stream = kDraftStream, .position = i};
      auto d = llmp::execution::Sample(q_host, params, draft_key, scratch);
      ASSERT_TRUE(d.has_value());
      drafts.push_back(*d);
      descs.push_back({.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
                       .q_logits = reinterpret_cast<std::uint64_t>(dev_q),
                       .seed = 9001,
                       .stream = 0,
                       .position = i,
                       .n = kVocab,
                       .draft_token = *d,
                       .temperature = params.temperature,
                       .top_k = params.top_k,
                       .top_p = params.top_p,
                       .min_p = params.min_p});
    }
    const auto recs = run_descs(descs);
    std::vector<std::size_t> counts(kVocab, 0);
    std::vector<double> pits;
    pits.reserve(kSamples);
    std::size_t out_of_support = 0;
    std::size_t rejected = 0;
    for (std::size_t i = 0; i < kSamples; ++i) {
      ASSERT_EQ(recs[i].status, 0);
      ASSERT_GE(recs[i].token, 0);
      ASSERT_LT(recs[i].token, kVocab);
      ++counts[static_cast<std::size_t>(recs[i].token)];
      if (recs[i].token != drafts[i]) ++rejected;
      auto pit = llmp::execution::RandomizedPit(
          p_host, recs[i].token, params, {.seed = 9001, .stream = 0, .position = i}, scratch);
      if (pit) {
        pits.push_back(*pit);
      } else {
        ++out_of_support;
      }
    }
    EXPECT_GT(rejected, 0U);
    EXPECT_EQ(out_of_support, 0U);
    double tv = 0.0;
    for (std::size_t v = 0; v < static_cast<std::size_t>(kVocab); ++v) {
      const double emp = static_cast<double>(counts[v]) / static_cast<double>(kSamples);
      tv += std::abs(emp - exact_p[v]);
    }
    tv *= 0.5;
    EXPECT_LT(tv, 0.05) << "total variation distance too high: " << tv;
    const auto ks = llmp::execution::EvaluatePitUniformity(pits, out_of_support, 1e-4);
    EXPECT_TRUE(ks.passed) << "KS=" << ks.ks_statistic << " bound=" << ks.bound;

    // 3. Bonus row, point-mass draft, and greedy parity.
    std::vector<SampledVerifyRowDesc> extra{
        {.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
         .q_logits = 0,
         .seed = 11,
         .stream = 0,
         .position = 5,
         .n = kVocab,
         .draft_token = -1,
         .temperature = params.temperature,
         .top_p = params.top_p,
         .score_top = 5},
        {.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
         .q_logits = 0,
         .seed = 11,
         .stream = 0,
         .position = 6,
         .n = kVocab,
         .draft_token = 5,
         .temperature = 0.0F,
         .top_p = 1.0F,
         .score_top = 3},
        {.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
         .q_logits = 0,
         .seed = 11,
         .stream = 0,
         .position = 7,
         .n = kVocab,
         .draft_token = 3,
         .temperature = params.temperature,
         .top_p = params.top_p,
         .score_top = 2},
    };
    const auto extra_recs = run_descs(extra);
    ASSERT_EQ(extra_recs[0].status, 0);
    EXPECT_GT(exact_p[static_cast<std::size_t>(extra_recs[0].token)], 0.0);
    EXPECT_EQ(extra_recs[0].count, 5U);
    ASSERT_EQ(extra_recs[1].status, 0);
    EXPECT_EQ(extra_recs[1].token, 5);
    EXPECT_EQ(extra_recs[1].rank, 1U);
    ASSERT_EQ(extra_recs[2].status, 0);
    EXPECT_GT(exact_p[static_cast<std::size_t>(extra_recs[2].token)], 0.0);
    EXPECT_EQ(extra_recs[2].count, 2U);

    // 4. Greedy Q validation parity: NaN -> status 2, all -inf -> status 1.
    std::vector<float> q_nan(kVocab, 0.0F);
    q_nan[7] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> q_ninf(kVocab, -std::numeric_limits<float>::infinity());
    float* dev_q_nan = nullptr;
    float* dev_q_ninf = nullptr;
    ASSERT_EQ(cudaMalloc(&dev_q_nan, kVocab * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dev_q_ninf, kVocab * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dev_q_nan, q_nan.data(), kVocab * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dev_q_ninf, q_ninf.data(), kVocab * sizeof(float), cudaMemcpyHostToDevice),
              cudaSuccess);
    std::vector<SampledVerifyRowDesc> q_bad{
        {.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
         .q_logits = reinterpret_cast<std::uint64_t>(dev_q_nan),
         .seed = 11,
         .stream = 0,
         .position = 8,
         .n = kVocab,
         .draft_token = 5,
         .temperature = 0.0F,
         .top_p = 1.0F},
        {.p_logits = reinterpret_cast<std::uint64_t>(dev_p),
         .q_logits = reinterpret_cast<std::uint64_t>(dev_q_ninf),
         .seed = 11,
         .stream = 0,
         .position = 9,
         .n = kVocab,
         .draft_token = 5,
         .temperature = 0.0F,
         .top_p = 1.0F},
    };
    const auto q_bad_recs = run_descs(q_bad);
    EXPECT_EQ(q_bad_recs[0].status, 2);
    EXPECT_EQ(q_bad_recs[1].status, 1);
    cudaFree(dev_q_nan);
    cudaFree(dev_q_ninf);

    cudaFree(dev_p);
    cudaFree(dev_q);
  }
}

TEST_F(GgmlOpsTest, SampleRowsKeepsHostChoicesStatusesAndScores) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  constexpr std::int64_t kVocab = 248'320;
  constexpr std::int64_t kHeadWidth = kVocab + 243;  // a padded head, read through a view
  const std::vector<std::pair<SamplingParams, int>> cases = {
      {{.temperature = 0}, 0},                                 // greedy
      {{.temperature = 0.7F, .top_k = 1}, 0},                  // greedy by top-k 1
      {{.temperature = 0.7F, .top_p = 0.95F}, 0},              // the plan's request
      {{.temperature = 1, .top_k = 40, .min_p = 0.05F}, 0},    // top-k and min-p
      {{.temperature = 1.3F, .top_k = 50, .top_p = 0.9F}, 1},  // on ties
      {{.temperature = 1}, 2},                                 // a NaN
      {{.temperature = 1}, 3},                                 // +infinity
      {{.temperature = 1}, 4},                                 // every logit padding
      {{.temperature = 1, .top_p = 0}, 0},                     // refused parameters
      {{.temperature = 0}, 5},                                 // greedy over tied maxima
  };
  const auto rows = static_cast<std::int64_t>(cases.size());
  std::vector<float> host(static_cast<std::size_t>(kHeadWidth * rows), 1e30F);
  std::vector<std::vector<float>> logical;
  std::vector<std::int32_t> words;
  for (std::size_t r = 0; r < cases.size(); ++r) {
    std::vector<float> row = Row(7 + r, kVocab, cases[r].second == 1, 5000);
    if (cases[r].second == 2) row[1000] = std::numeric_limits<float>::quiet_NaN();
    if (cases[r].second == 3) row[77] = std::numeric_limits<float>::infinity();
    if (cases[r].second == 4) std::ranges::fill(row, kNegInf);
    if (cases[r].second == 5) {
      row[10] = 40;
      row[20] = 40;
    }
    std::ranges::copy(row, host.begin() + static_cast<std::ptrdiff_t>(r * kHeadWidth));
    logical.push_back(std::move(row));
    const auto packed = llmp::execution::PackSampleRow(
        cases[r].first, SamplingKey{.seed = 99, .stream = r, .position = 1000 + r});
    words.insert(words.end(), packed.begin(), packed.end());
  }
  auto arena = Checked(TensorArena::Create(16));
  auto* c = arena.context();
  auto* full =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kHeadWidth, rows), host);
  auto* view = ggml_view_2d(c, full, kVocab, rows, full->nb[1], 0);
  auto* params = Place(
      Memory::kCudaMalloc,
      ggml_new_tensor_2d(c, GGML_TYPE_I32, llmp::kernels::ggml::kSampleRowWords, rows), words);
  auto* record = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(c, view, params));
  ASSERT_TRUE(llmp::kernels::ggml::CheckSampleRows(record).has_value());
  Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "llmp.sample");
  const auto first = Download<std::int32_t>(record);
  Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "llmp.sample again");
  EXPECT_EQ(Download<std::int32_t>(record), first) << "a row's record is a function of its inputs";
  std::vector<llmp::execution::SamplingCandidate> scratch;
  for (std::size_t r = 0; r < cases.size(); ++r) {
    SCOPED_TRACE(r);
    const auto got =
        llmp::execution::UnpackSampleRecord(std::span(first)
                                                .subspan(r * llmp::execution::kSampleRecordWords)
                                                .first<llmp::execution::kSampleRecordWords>());
    const auto want = llmp::execution::SampleRow(
        logical[r], cases[r].first, SamplingKey{.seed = 99, .stream = r, .position = 1000 + r},
        scratch);
    ASSERT_EQ(got.status, want.status);
    if (want.status != 0) {
      EXPECT_EQ(got.token, 0);
      continue;
    }
    const auto exact = ExactDistribution(logical[r], cases[r].first);
    EXPECT_GT(exact[static_cast<std::size_t>(got.token)], 0) << "a token outside the kept support";
    if (cases[r].first.temperature == 0 || cases[r].first.top_k == 1) {
      EXPECT_EQ(got.token, want.token);
    }
    const Scores scores = ScoresOf(logical[r], got.token);
    EXPECT_LE(std::abs(got.logprob - scores.truth),
              (2 * std::abs(scores.f32 - scores.truth)) + 1e-6)
        << got.logprob << " against " << scores.truth << " (F32 " << scores.f32 << ")";
    EXPECT_LE(std::abs(got.logsumexp - scores.lse),
              (2 * std::abs(scores.lse_f32 - scores.lse)) + 1e-6)
        << got.logsumexp << " against " << scores.lse << " (F32 " << scores.lse_f32 << ")";
  }
}

// T6a-3: forced tokens, the token's rank and the top pairs
// (prereg-scores.json's op_scores gate).
TEST_F(GgmlOpsTest, SampleRowsScoresForcedTokensAndTopPairs) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  using llmp::execution::kSampleRecordWords;
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  constexpr std::int64_t kVocab = 248'320;
  constexpr std::int64_t kHeadWidth = kVocab + 243;
  struct Case {
    SamplingParams params;
    std::int32_t forced = -1;
    std::uint32_t top = 0;
    int shape = 0;  // 0 spread, 1 ties, 2 a short finite row, 3 bad forced, 4 two finite
    int status = 0;
  };
  const std::vector<Case> cases = {
      {.params = {.temperature = 0}, .forced = 1234, .top = 5},
      {.params = {.temperature = 0}, .forced = 7, .top = 1},
      {.params = {.temperature = 0}, .forced = 99, .top = 20},
      {.params = {.temperature = 0}, .forced = 500, .top = 0},
      {.params = {.temperature = 0}, .forced = 3, .top = 20, .shape = 1},
      {.params = {.temperature = 0}, .top = 2},
      {.params = {.temperature = 0}, .top = 2, .shape = 1},
      {.params = {.temperature = 0.7F, .top_p = 0.95F}, .top = 2},
      {.params = {.temperature = 0.7F, .top_k = 40, .top_p = 0.95F}, .top = 2, .shape = 1},
      {.params = {.temperature = 0}, .top = 5},
      {.params = {.temperature = 0.7F, .top_p = 0.95F}, .top = 5},
      {.params = {.temperature = 1.3F, .top_k = 50, .top_p = 0.9F}, .top = 20, .shape = 1},
      {.params = {.temperature = 1}, .top = 20, .shape = 2},
      {.params = {.temperature = 0}, .forced = 12, .top = 5, .shape = 2},
      {.params = {.temperature = 0}, .top = 5, .shape = 4},
      {.params = {.temperature = 0}, .forced = 5, .top = 5, .shape = 3, .status = 2},
      {.params = {.temperature = 0}, .forced = static_cast<std::int32_t>(kVocab), .status = 3},
      {.params = {.temperature = 0}, .top = 21, .status = 3},
  };
  const auto rows = static_cast<std::int64_t>(cases.size());
  std::vector<float> host(static_cast<std::size_t>(kHeadWidth * rows), 1e30F);
  std::vector<std::vector<float>> logical;
  std::vector<std::int32_t> words;
  for (std::size_t r = 0; r < cases.size(); ++r) {
    std::vector<float> row = Row(31 + r, kVocab, cases[r].shape == 1);
    if (cases[r].shape == 1) {
      row[3] = row[4] = row[5] = 9.5F;  // a tie at the forced token
    }
    if (cases[r].shape == 2) {
      std::ranges::fill(row, kNegInf);
      for (std::size_t i = 0; i < 9; ++i) row[(i * 3001) + 12] = static_cast<float>(i % 4);
    }
    if (cases[r].shape == 3) row[5] = kNegInf;
    if (cases[r].shape == 4) {
      std::ranges::fill(row, kNegInf);
      row[42] = 3.5F;
      row[100'003] = 7.25F;
    }
    std::ranges::copy(row, host.begin() + static_cast<std::ptrdiff_t>(r * kHeadWidth));
    logical.push_back(std::move(row));
    const auto packed = llmp::execution::PackSampleRow(
        cases[r].params, SamplingKey{.seed = 7, .stream = r, .position = 40 + r}, cases[r].forced,
        cases[r].top);
    words.insert(words.end(), packed.begin(), packed.end());
  }
  auto arena = Checked(TensorArena::Create(16));
  auto* c = arena.context();
  auto* full =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kHeadWidth, rows), host);
  auto* view = ggml_view_2d(c, full, kVocab, rows, full->nb[1], 0);
  auto* params = Place(
      Memory::kCudaMalloc,
      ggml_new_tensor_2d(c, GGML_TYPE_I32, llmp::kernels::ggml::kSampleRowWords, rows), words);
  auto* record = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(c, view, params));
  Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "llmp.sample");
  const auto all = Download<std::int32_t>(record);
  // Each row alone too (XM6): a cluster of 8 a row where the device runs
  // clusters, against the whole launch's split; the same words but the
  // logsumexp's (2, 3, 8, 9), which only round apart.
  for (std::int64_t r = 0; r < rows; ++r) {
    SCOPED_TRACE(r);
    auto part = Checked(TensorArena::Create(4));
    auto* pc = part.context();
    auto* xs =
        ggml_view_2d(pc, full, kVocab, 1, full->nb[1], static_cast<std::size_t>(r) * full->nb[1]);
    auto* ps = ggml_view_2d(pc, params, llmp::kernels::ggml::kSampleRowWords, 1, params->nb[1],
                            static_cast<std::size_t>(r) * params->nb[1]);
    auto* rs = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(pc, xs, ps));
    Launched(llmp::kernels::ggml::RunSampleRows(*launch, rs), "llmp.sample, one row");
    const auto one = Download<std::int32_t>(rs);
    for (std::size_t w = 0; w < kSampleRecordWords; ++w) {
      if (w == 2 || w == 3 || w == 8 || w == 9) continue;
      EXPECT_EQ(one[w], all[(static_cast<std::size_t>(r) * kSampleRecordWords) + w])
          << "word " << w;
    }
  }
  std::vector<llmp::execution::SamplingCandidate> scratch;
  for (std::size_t r = 0; r < cases.size(); ++r) {
    SCOPED_TRACE(r);
    const auto& cs = cases[r];
    const auto span = std::span(all).subspan(r * kSampleRecordWords).first<kSampleRecordWords>();
    const auto got = llmp::execution::UnpackSampleRecord(span);
    const auto want = llmp::execution::SampleRow(
        logical[r], cs.params, SamplingKey{.seed = 7, .stream = r, .position = 40 + r}, scratch,
        cs.forced, cs.top);
    ASSERT_EQ(got.status, cs.status);
    ASSERT_EQ(want.status, cs.status);
    if (cs.status != 0) {
      for (std::size_t i = 0; i < kSampleRecordWords; ++i)
        EXPECT_EQ(span[i], i == 1 ? cs.status : 0) << "word " << i;
      continue;
    }
    const auto& row = logical[r];
    if (cs.forced >= 0) {
      EXPECT_EQ(got.token, cs.forced);
    } else if (cs.params.temperature == 0) {
      EXPECT_EQ(got.token, want.token);
    }
    // The exact order: finite logits, more likely first, ties to the lower ID.
    std::vector<std::int32_t> order;
    for (std::size_t i = 0; i < row.size(); ++i)
      if (row[i] > kNegInf) order.push_back(static_cast<std::int32_t>(i));
    std::ranges::stable_sort(order, [&](std::int32_t a, std::int32_t b) {
      return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)];
    });
    const float logit = row[static_cast<std::size_t>(got.token)];
    EXPECT_EQ(got.logit, logit);
    const Scores truth = ScoresOf(row, got.token);
    const double bound_lse = (2 * std::abs(truth.lse_f32 - truth.lse)) + 1e-6;
    EXPECT_LE(std::abs(got.lse - truth.lse), bound_lse) << got.lse << " against " << truth.lse;
    if (cs.top == 0) {
      EXPECT_EQ(got.rank, 0U);
      EXPECT_EQ(got.count, 0U);
      continue;
    }
    std::uint32_t above = 0;
    for (const float v : row) above += static_cast<std::uint32_t>(v > logit);
    EXPECT_EQ(got.rank, above + 1);
    // The host's record is its own draw's (the same token where forced or
    // greedy); its pairs are the row's either way.
    const bool same_token = got.token == want.token;
    if (same_token) EXPECT_EQ(got.rank, want.rank);
    const auto count = std::min<std::size_t>(cs.top, order.size());
    ASSERT_EQ(got.count, count);
    ASSERT_EQ(want.count, count);
    for (std::size_t j = 0; j < count; ++j) {
      EXPECT_EQ(got.top[j].id, order[j]) << "pair " << j;
      EXPECT_EQ(got.top[j].logit, row[static_cast<std::size_t>(order[j])]) << "pair " << j;
      EXPECT_EQ(got.top[j].id, want.top[j].id) << "pair " << j;
    }
    // Every reported logprob within T6a-1's bound of FP64.
    const auto scores = llmp::execution::ScoresOf(got);
    const auto host_scores = llmp::execution::ScoresOf(want);
    if (same_token) ASSERT_EQ(scores.top.size(), host_scores.top.size());
    const auto check = [&](std::int32_t id, double logprob) {
      const Scores s = ScoresOf(row, id);
      EXPECT_LE(std::abs(logprob - s.truth), (2 * std::abs(s.f32 - s.truth)) + 1e-6)
          << "token " << id << ": " << logprob << " against " << s.truth;
    };
    check(got.token, scores.logprob);
    for (std::size_t j = 0; j < scores.top.size(); ++j) {
      check(scores.top[j].id, scores.top[j].logprob);
      if (!same_token) continue;
      EXPECT_EQ(scores.top[j].id, host_scores.top[j].id);
      EXPECT_EQ(scores.top[j].rank, host_scores.top[j].rank);
    }
  }
}

TEST_F(GgmlOpsTest, SampleRowsDrawsTheExactDistribution) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  enum class Shape : std::uint8_t { kSpread, kTies, kTiedMaxima, kSignedZero };
  struct Case {
    SamplingParams params;
    Shape shape = Shape::kSpread;
    std::size_t padding = 0;
    std::int64_t vocab = 2000;
    std::int64_t draws = 4096;
  };
  const std::vector<Case> cases = {
      {.params = {.temperature = 1}},
      {.params = {.temperature = 0.7F, .top_p = 0.95F}},
      {.params = {.temperature = 0.7F, .top_p = 0.95F}, .shape = Shape::kTies, .padding = 300},
      {.params = {.temperature = 0.7F, .top_k = 40}},
      {.params = {.temperature = 1, .top_k = 7}, .shape = Shape::kTies},
      {.params = {.temperature = 1.3F, .top_k = 50, .top_p = 0.9F, .min_p = 0.05F}},
      {.params = {.temperature = 0.5F, .min_p = 0.1F}, .padding = 300},
      {.params = {.temperature = 1, .top_p = 0.5F}, .shape = Shape::kTies},
      {.params = {.temperature = 2, .top_p = 0.3F}},
      // Many walk iterations a warp and ties ranked across them and the
      // warps (17,000 logits: 544 a warp).
      {.params = {.temperature = 1, .top_k = 50, .top_p = 0.9F},
       .shape = Shape::kTies,
       .padding = 700,
       .vocab = 17'000,
       .draws = 900},
      {.params = {.temperature = 1, .top_p = 0.5F},
       .shape = Shape::kTies,
       .padding = 700,
       .vocab = 17'000,
       .draws = 900},
      {.params = {.temperature = 1e-39F}, .shape = Shape::kTiedMaxima},  // 1 / T is infinite
      {.params = {.temperature = 1}, .shape = Shape::kTiedMaxima},
      {.params = {.temperature = 1, .min_p = 1}},
      {.params = {.temperature = 1, .top_k = 1699}, .padding = 300},  // finite - 1
      {.params = {.temperature = 1, .top_k = 1700}, .padding = 300},  // finite: off
      {.params = {.temperature = 1, .top_p = 0.8F}, .vocab = 20},
      {.params = {.temperature = 1}, .vocab = 1},
      {.params = {.temperature = 1, .top_k = 2}, .shape = Shape::kSignedZero, .vocab = 4},
  };
  std::vector<llmp::execution::SamplingCandidate> scratch;
  for (std::size_t k = 0; k < cases.size(); ++k) {
    SCOPED_TRACE(k);
    const Case& cs = cases[k];
    std::vector<float> row =
        Row(31 + k, static_cast<std::size_t>(cs.vocab), cs.shape == Shape::kTies, cs.padding);
    if (cs.shape == Shape::kTiedMaxima) {
      row[5] = row[500] = row[900] = 30;
    } else if (cs.shape == Shape::kSignedZero) {
      row = {1.0F, -0.0F, 0.0F, -1.0F};
    }
    std::vector<float> host;
    host.reserve(static_cast<std::size_t>(cs.vocab * cs.draws));
    std::vector<std::int32_t> words;
    std::vector<std::int32_t> host_draws;
    for (std::int64_t d = 0; d < cs.draws; ++d) {
      host.insert(host.end(), row.begin(), row.end());
      const SamplingKey key{
          .seed = 1234 + k, .stream = 0, .position = static_cast<std::uint64_t>(d)};
      const auto packed = llmp::execution::PackSampleRow(cs.params, key);
      words.insert(words.end(), packed.begin(), packed.end());
      host_draws.push_back(Checked(llmp::execution::Sample(row, cs.params, key, scratch)));
    }
    auto arena = Checked(TensorArena::Create(16));
    auto* c = arena.context();
    auto* x =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, cs.vocab, cs.draws), host);
    auto* params =
        Place(Memory::kCudaMalloc,
              ggml_new_tensor_2d(c, GGML_TYPE_I32, llmp::kernels::ggml::kSampleRowWords, cs.draws),
              words);
    auto* record = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(c, x, params));
    Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "llmp.sample");
    const auto records = Download<std::int32_t>(record);
    // The same rows a few at a time (XM6): where the device runs clusters,
    // a launch of few rows splits each row over a cluster of 8, 4 or 2
    // blocks, and a launch of many takes a block a row, as above. Both draw
    // the same token, status, rank and top pairs for every key; only the
    // logsumexp's double sums run in another order.
    {
      constexpr std::array<std::int64_t, 6> kChunks = {1, 3, 6, 7, 12, 24};
      std::int64_t d = 0;
      for (std::size_t i = 0; d < cs.draws; ++i) {
        const std::int64_t rows = std::min(kChunks[i % kChunks.size()], cs.draws - d);
        auto part = Checked(TensorArena::Create(4));
        auto* pc = part.context();
        auto* xs =
            ggml_view_2d(pc, x, cs.vocab, rows, x->nb[1], static_cast<std::size_t>(d) * x->nb[1]);
        auto* ps = ggml_view_2d(pc, params, llmp::kernels::ggml::kSampleRowWords, rows,
                                params->nb[1], static_cast<std::size_t>(d) * params->nb[1]);
        auto* rs = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(pc, xs, ps));
        Launched(llmp::kernels::ggml::RunSampleRows(*launch, rs), "llmp.sample, few rows");
        const auto got = Download<std::int32_t>(rs);
        for (std::int64_t r = 0; r < rows; ++r) {
          const auto at = static_cast<std::size_t>(r) * llmp::execution::kSampleRecordWords;
          const auto want = static_cast<std::size_t>(d + r) * llmp::execution::kSampleRecordWords;
          for (std::size_t w = 0; w < llmp::execution::kSampleRecordWords; ++w) {
            if (w == 2 || w == 3 || w == 8 || w == 9) continue;  // the logsumexp's
            ASSERT_EQ(got[at + w], records[want + w]) << "row " << d + r << " word " << w;
          }
          for (const std::size_t w : {std::size_t{2}, std::size_t{3}}) {
            float a = 0;
            float b = 0;
            std::memcpy(&a, &got[at + w], sizeof(a));
            std::memcpy(&b, &records[want + w], sizeof(b));
            EXPECT_NEAR(a, b, 1e-5F * std::max(1.0F, std::abs(b))) << "row " << d + r;
          }
        }
        d += rows;
      }
    }
    std::vector<std::int32_t> device_draws;
    for (std::int64_t d = 0; d < cs.draws; ++d) {
      EXPECT_EQ(records[(static_cast<std::size_t>(d) * llmp::execution::kSampleRecordWords) + 1],
                0);
      device_draws.push_back(
          records[(static_cast<std::size_t>(d) * llmp::execution::kSampleRecordWords)]);
    }
    const auto exact = ExactDistribution(row, cs.params);
    const Fit device = ChiSquare(exact, device_draws);
    const Fit reference = ChiSquare(exact, host_draws);
    // Both walk every token in ID order without truncation: one key, one
    // token, but for a boundary float rounding moves (the Philox port's
    // word order shows here, never in a distribution).
    const std::size_t finite =
        static_cast<std::size_t>(std::ranges::count_if(row, [](float v) { return v > kNegInf; }));
    const bool dense = (cs.params.top_k == 0 || cs.params.top_k >= finite) && cs.params.top_p == 1;
    std::int64_t same = 0;
    for (std::int64_t d = 0; d < cs.draws; ++d) {
      same += static_cast<std::int64_t>(device_draws[static_cast<std::size_t>(d)] ==
                                        host_draws[static_cast<std::size_t>(d)]);
    }
    std::cout << "llmp.sample case " << k << ": device z " << device.z << ", host z " << reference.z
              << ", same token " << same << " of " << cs.draws << (dense ? " (dense)" : "") << "\n";
    EXPECT_EQ(device.outside, 0U);
    EXPECT_EQ(reference.outside, 0U);
    EXPECT_LE(device.z, kChiSquareZ);
    EXPECT_LE(reference.z, kChiSquareZ);
    if (dense) EXPECT_GE(same, cs.draws - 4);
  }
}

// Reproducible at Gemma 4's shapes (XM6): 262,144 softcapped logits
// (30 tanh(x / 30), so the leaders crowd below the cap and round into ties),
// the A/B client's parameters (temperature 0.7, top-p 0.95, top-k 40, with
// and without 5 top pairs), top-p alone and greedy. Every launch shape
// (1-24 rows: clusters of 8, 4 and 2 where the device runs them, a block a
// row past them) runs six times. Each repeat gives the same words as the
// first, logsumexp included (a fixed composition is an exact invariant), and
// every shape the one-block launch's token, status, rank and top pairs.
TEST_F(GgmlOpsTest, SampleRowsRepeatsAtGemmaShapes) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  constexpr std::int64_t kVocab = 262'144;
  constexpr float kCap = 30.0F;
  const std::array<std::pair<SamplingParams, std::uint32_t>, 5> requests = {{
      {{.temperature = 0.7F, .top_k = 40, .top_p = 0.95F}, 0},
      {{.temperature = 0.7F, .top_k = 40, .top_p = 0.95F}, 5},
      {{.temperature = 1.0F, .top_p = 0.95F}, 0},
      {{.temperature = 0.7F, .top_p = 0.99F}, 5},
      {{.temperature = 0}, 5},
  }};
  // A launch of 48 rows takes a block a row below 96 SMs (the GB10 has 48):
  // the reference. 48 MiB of logits, within the test's staging.
  constexpr std::int64_t rows = 48;
  std::vector<float> host;
  std::vector<std::int32_t> words;
  for (std::int64_t r = 0; r < rows; ++r) {
    std::vector<float> row = Values(500 + static_cast<std::uint64_t>(r), kVocab, 8.0F);
    // A few leaders, some far above the cap (they saturate together).
    for (std::size_t i = 0; i < 24; ++i) {
      row[(static_cast<std::size_t>(r) * 7919U + i * 10'007U) % kVocab] +=
          20.0F + (6.0F * static_cast<float>(i));
    }
    for (float& v : row) v = kCap * std::tanh(v / kCap);
    host.insert(host.end(), row.begin(), row.end());
    const auto& [params, top] = requests[static_cast<std::size_t>(r) % requests.size()];
    const auto packed =
        llmp::execution::PackSampleRow(params,
                                       SamplingKey{.seed = 1000 + static_cast<std::uint64_t>(r % 4),
                                                   .stream = static_cast<std::uint64_t>(r),
                                                   .position = 512 + static_cast<std::uint64_t>(r)},
                                       -1, top);
    words.insert(words.end(), packed.begin(), packed.end());
  }
  auto arena = Checked(TensorArena::Create(16));
  auto* c = arena.context();
  auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kVocab, rows), host);
  auto* params = Place(
      Memory::kCudaMalloc,
      ggml_new_tensor_2d(c, GGML_TYPE_I32, llmp::kernels::ggml::kSampleRowWords, rows), words);
  auto* record = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(c, x, params));
  Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "llmp.sample, a block a row");
  const auto reference = Download<std::int32_t>(record);
  constexpr std::size_t kWords = llmp::execution::kSampleRecordWords;
  for (const std::int64_t chunk : {1, 2, 3, 4, 6, 12, 24}) {
    SCOPED_TRACE(chunk);
    std::vector<std::int32_t> first;
    for (int repeat = 0; repeat < 6; ++repeat) {
      std::vector<std::int32_t> got;
      for (std::int64_t d = 0; d < rows; d += chunk) {
        const std::int64_t n = std::min(chunk, rows - d);
        auto part = Checked(TensorArena::Create(4));
        auto* pc = part.context();
        auto* xs = ggml_view_2d(pc, x, kVocab, n, x->nb[1], static_cast<std::size_t>(d) * x->nb[1]);
        auto* ps = ggml_view_2d(pc, params, llmp::kernels::ggml::kSampleRowWords, n, params->nb[1],
                                static_cast<std::size_t>(d) * params->nb[1]);
        auto* rs = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(pc, xs, ps));
        Launched(llmp::kernels::ggml::RunSampleRows(*launch, rs), "llmp.sample, a chunk");
        const auto part_words = Download<std::int32_t>(rs);
        got.insert(got.end(), part_words.begin(), part_words.end());
      }
      if (repeat == 0) {
        first = got;
        for (std::int64_t r = 0; r < rows; ++r) {
          for (std::size_t w = 0; w < kWords; ++w) {
            if (w == 2 || w == 3 || w == 8 || w == 9) continue;  // the logsumexp's
            const std::size_t i = (static_cast<std::size_t>(r) * kWords) + w;
            ASSERT_EQ(got[i], reference[i]) << "row " << r << " word " << w;
          }
        }
      } else {
        for (std::size_t i = 0; i < got.size(); ++i) {
          ASSERT_EQ(got[i], first[i])
              << "repeat " << repeat << " row " << i / kWords << " word " << i % kWords;
        }
      }
    }
  }
}

// Informational (no bound): the kernel's time a step at the plan's request
// (temperature 0.7, top-p 0.95), and without top-p, with top-k and greedy,
// beside the host sampler's on the same rows.
TEST_F(GgmlOpsTest, SampleRowsReportsItsTime) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  std::vector<llmp::execution::SamplingCandidate> scratch;
  const auto stream = static_cast<cudaStream_t>(
      const_cast<void*>(Checked(execution_->Submission(stream_)).handle));  // NOLINT
  const std::array<SamplingParams, 4> requests = {{{.temperature = 0.7F, .top_p = 0.95F},
                                                   {.temperature = 0.7F},
                                                   {.temperature = 0.7F, .top_k = 40},
                                                   {.temperature = 0}}};
  for (const SamplingParams& request : requests)
    for (const std::int64_t vocab : {129'280, 248'320}) {
      for (const std::int64_t rows : {1, 4, 8}) {
        std::vector<float> host;
        std::vector<std::int32_t> words;
        for (std::int64_t r = 0; r < rows; ++r) {
          const auto row =
              Row(51 + static_cast<std::uint64_t>(r), static_cast<std::size_t>(vocab), false);
          host.insert(host.end(), row.begin(), row.end());
          const auto packed = llmp::execution::PackSampleRow(
              request, {.seed = 5, .stream = static_cast<std::uint64_t>(r), .position = 9});
          words.insert(words.end(), packed.begin(), packed.end());
        }
        auto arena = Checked(TensorArena::Create(16));
        auto* c = arena.context();
        auto* x =
            Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, vocab, rows), host);
        auto* params =
            Place(Memory::kCudaMalloc,
                  ggml_new_tensor_2d(c, GGML_TYPE_I32, llmp::kernels::ggml::kSampleRowWords, rows),
                  words);
        auto* record = Place(Memory::kCudaMalloc, llmp::kernels::ggml::SampleRows(c, x, params));
        Finish();
        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
        ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
        constexpr int kRepeats = 50;
        Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "warm");
        Finish();
        // Captured, as a step's graph runs it: the device's time, not the
        // host's enqueueing.
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
        for (int i = 0; i < kRepeats; ++i) {
          Launched(llmp::kernels::ggml::RunSampleRows(*launch, record), "timed");
        }
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0;
        ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < kRepeats; ++i) {
          for (std::int64_t r = 0; r < rows; ++r) {
            const auto row = std::span(host).subspan(static_cast<std::size_t>(r * vocab),
                                                     static_cast<std::size_t>(vocab));
            EXPECT_TRUE(llmp::execution::Sample(row, request, {.seed = 5, .position = 9}, scratch));
          }
        }
        const double host_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                .count();
        std::cout << "llmp.sample T " << request.temperature << " top-k " << request.top_k
                  << " top-p " << request.top_p << ", vocabulary " << vocab << ", rows " << rows
                  << ": device " << ms / kRepeats << " ms a step, host " << host_ms / kRepeats
                  << " ms\n";
      }
    }
}

// Informational (no bound): llmp.argmax's time a step at the large
// vocabularies (XM6), captured as a step's graph runs it.
TEST_F(GgmlOpsTest, ArgmaxReportsItsTime) {
  using namespace sample_rows;  // NOLINT(google-build-using-namespace)
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  const auto stream = static_cast<cudaStream_t>(
      const_cast<void*>(Checked(execution_->Submission(stream_)).handle));  // NOLINT
  for (const std::int64_t vocab : {128'256, 201'088, 262'144}) {
    for (const std::int64_t rows : {1, 4}) {
      std::vector<float> host;
      for (std::int64_t r = 0; r < rows; ++r) {
        const auto row =
            Row(71 + static_cast<std::uint64_t>(r), static_cast<std::size_t>(vocab), false);
        host.insert(host.end(), row.begin(), row.end());
      }
      auto arena = Checked(TensorArena::Create(16));
      auto* c = arena.context();
      auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, vocab, rows), host);
      auto* out = Place(Memory::kCudaMalloc, llmp::kernels::ggml::Argmax(c, x));
      Finish();
      constexpr int kRepeats = 50;
      Launched(llmp::kernels::ggml::RunArgmax(*launch, out), "warm");
      Finish();
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      for (int i = 0; i < kRepeats; ++i) {
        Launched(llmp::kernels::ggml::RunArgmax(*launch, out), "timed");
      }
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      cudaEvent_t start = nullptr;
      cudaEvent_t stop = nullptr;
      ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
      ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
      ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
      float ms = 0;
      ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
      cudaEventDestroy(start);
      cudaEventDestroy(stop);
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      const auto got = Download<std::int32_t>(out);
      for (std::int64_t r = 0; r < rows; ++r) {
        const auto row = std::span(host).subspan(static_cast<std::size_t>(r * vocab),
                                                 static_cast<std::size_t>(vocab));
        EXPECT_EQ(got[static_cast<std::size_t>(r)],
                  static_cast<std::int32_t>(std::ranges::max_element(row) - row.begin()));
      }
      std::cout << "llmp.argmax vocabulary " << vocab << ", rows " << rows << ": device "
                << 1000.0F * ms / kRepeats << " us a step\n";
    }
  }
}

TEST_F(GgmlOpsTest, TransformerPostPlanFusionsMatchReference) {
  int major = 0, minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const Bytes lt_bytes =
      llmp::kernels::ggml::CublasHandle::UpstreamWorkspace((100 * major) + (10 * minor));
  void* lt_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&lt_ws, lt_bytes.value()), cudaSuccess);
  malloced_.push_back(lt_ws);
  auto cublas = llmp::kernels::ggml::CublasHandle::Create(
      0, *execution_, stream_, {.base = reinterpret_cast<std::uintptr_t>(lt_ws), .size = lt_bytes});
  ASSERT_TRUE(cublas.has_value()) << cublas.error().detail;
  const Bytes scratch_bytes = Bytes(8ULL << 20U);
  void* scratch_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&scratch_ws, scratch_bytes.value()), cudaSuccess);
  malloced_.push_back(scratch_ws);
  auto launch_res = LaunchContext::Create(
      0, *execution_, stream_,
      {.base = reinterpret_cast<std::uintptr_t>(scratch_ws), .size = scratch_bytes}, cublas->get());
  ASSERT_TRUE(launch_res.has_value()) << launch_res.error().detail;
  auto launch = std::move(*launch_res);
  auto arena = Checked(TensorArena::Create(128));
  auto* c = arena.context();

  auto make_vec = [](std::size_t n, float scale, float offset) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = offset + scale * std::sin(static_cast<float>(i) * 0.17f + 0.3f);
    }
    return v;
  };
  auto to_f16 = [](const std::vector<float>& src) {
    std::vector<ggml_fp16_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = ggml_fp32_to_fp16(src[i]);
    return dst;
  };

  // 1. llmp.layer_norm_affine
  {
    constexpr std::int64_t kD = 64, kR = 16;
    const auto hx = make_vec(kD * kR, 1.5f, 0.2f);
    const auto hw = make_vec(kD, 0.5f, 1.0f);
    const auto hb = make_vec(kD, 0.3f, -0.1f);
    auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kD, kR), hx);
    auto* w = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, kD), hw);
    auto* b = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, kD), hb);
    auto* norm = Place(Memory::kCudaMalloc, ggml_norm(c, x, 1e-5f));
    auto* mul = Place(Memory::kCudaMalloc, ggml_mul(c, norm, w));
    auto* add = Place(Memory::kCudaMalloc, ggml_add(c, mul, b));
    Launched(llmp::kernels::ggml::RunLayerNormAffine(*launch, norm, mul, add), "layer_norm_affine");
    Finish();
    const auto got = Download<float>(add);
    for (std::int64_t r = 0; r < kR; ++r) {
      double mean = 0.0, sq = 0.0;
      for (std::int64_t d = 0; d < kD; ++d) {
        const double v = hx[static_cast<std::size_t>(r * kD + d)];
        mean += v;
        sq += v * v;
      }
      mean /= static_cast<double>(kD);
      const double inv =
          1.0 / std::sqrt(std::max(0.0, sq / static_cast<double>(kD) - mean * mean) + 1e-5);
      for (std::int64_t d = 0; d < kD; ++d) {
        const double ref = (hx[static_cast<std::size_t>(r * kD + d)] - mean) * inv *
                               hw[static_cast<std::size_t>(d)] +
                           hb[static_cast<std::size_t>(d)];
        EXPECT_NEAR(got[static_cast<std::size_t>(r * kD + d)], static_cast<float>(ref), 1e-4f);
      }
    }
  }

  // 2. llmp.add_bias_gelu_erf & llmp.add_vec4
  {
    constexpr std::int64_t kD = 64, kR = 32;
    const auto hx = make_vec(kD * kR, 2.0f, 0.0f);
    const auto hb = make_vec(kD, 0.5f, 0.1f);
    const auto hy = make_vec(kD * kR, 1.0f, -0.5f);
    auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kD, kR), hx);
    auto* b = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, kD), hb);
    auto* y = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kD, kR), hy);
    auto* add = Place(Memory::kCudaMalloc, ggml_add(c, x, b));
    auto* gelu = Place(Memory::kCudaMalloc, ggml_gelu_erf(c, add));
    auto* sum = Place(Memory::kCudaMalloc, ggml_add(c, x, y));
    Launched(llmp::kernels::ggml::RunAddBiasGeluErf(*launch, add, gelu), "add_bias_gelu_erf");
    Launched(llmp::kernels::ggml::RunAddVec4(*launch, sum), "add_vec4");
    Finish();
    const auto got_g = Download<float>(gelu);
    const auto got_s = Download<float>(sum);
    for (std::int64_t r = 0; r < kR; ++r) {
      for (std::int64_t d = 0; d < kD; ++d) {
        const std::size_t idx = static_cast<std::size_t>(r * kD + d);
        const double z = hx[idx] + hb[static_cast<std::size_t>(d)];
        const double ref_g = 0.5 * z * (1.0 + std::erf(z * 0.7071067811865475));
        EXPECT_NEAR(got_g[idx], static_cast<float>(ref_g), 1e-4f);
        EXPECT_NEAR(got_s[idx], hx[idx] + hy[idx], 1e-6f);
      }
    }
  }

  // 3. llmp.mul_mat_cublas_bias, llmp.bias_gelu_mul_mat_bias, llmp.mlp_gelu_f16
  {
    constexpr std::int64_t kK = 64, kM1 = 128, kM2 = 64, kN = 64;
    const auto hw1_f = make_vec(kK * kM1, 0.2f, 0.0f);
    const auto hw2_f = make_vec(kM1 * kM2, 0.2f, 0.0f);
    const auto hx = make_vec(kK * kN, 0.5f, 0.05f);
    const auto hb1 = make_vec(kM1, 0.2f, 0.0f);
    const auto hb2 = make_vec(kM2, 0.2f, 0.0f);
    const auto hw1 = to_f16(hw1_f);
    const auto hw2 = to_f16(hw2_f);
    auto* w1 = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F16, kK, kM1), hw1);
    auto* w2 = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F16, kM1, kM2), hw2);
    auto* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(c, GGML_TYPE_F32, kK, kN), hx);
    auto* b1 = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, kM1), hb1);
    auto* b2 = Place(Memory::kCudaMalloc, ggml_new_tensor_1d(c, GGML_TYPE_F32, kM2), hb2);

    auto* fc1 = Place(Memory::kCudaMalloc, ggml_mul_mat(c, w1, x));
    auto* add1 = Place(Memory::kCudaMalloc, ggml_add(c, fc1, b1));
    Launched(llmp::kernels::ggml::RunMulMatCublasBias(*launch, fc1, add1), "mul_mat_cublas_bias");

    auto* fc1_raw = Place(Memory::kCudaMalloc, ggml_mul_mat(c, w1, x));
    auto* add1_erf = Place(Memory::kCudaMalloc, ggml_add(c, fc1_raw, b1));
    auto* gelu_erf = Place(Memory::kCudaMalloc, ggml_gelu_erf(c, add1_erf));
    auto* fc2_erf = Place(Memory::kCudaMalloc, ggml_mul_mat(c, w2, gelu_erf));
    auto* add2_erf = Place(Memory::kCudaMalloc, ggml_add(c, fc2_erf, b2));
    Launched(llmp::kernels::ggml::MulMatCublas(*launch, fc1_raw), "fc1_raw");
    Launched(
        llmp::kernels::ggml::RunBiasGeluMulMatBias(*launch, add1_erf, gelu_erf, fc2_erf, add2_erf),
        "bias_gelu_mul_mat_bias");

    auto* fc1_m = Place(Memory::kCudaMalloc, ggml_mul_mat(c, w1, x));
    auto* add1_m = Place(Memory::kCudaMalloc, ggml_add(c, fc1_m, b1));
    auto* gelu_t = Place(Memory::kCudaMalloc, ggml_gelu(c, add1_m));
    auto* fc2_m = Place(Memory::kCudaMalloc, ggml_mul_mat(c, w2, gelu_t));
    auto* add2_m = Place(Memory::kCudaMalloc, ggml_add(c, fc2_m, b2));
    Launched(llmp::kernels::ggml::RunMlpGeluF16(*launch, fc1_m, add1_m, gelu_t, fc2_m, add2_m),
             "mlp_gelu_f16");
    Finish();

    const auto got_mm1 = Download<float>(add1);
    const auto got_erf = Download<float>(add2_erf);
    const auto got_mlp = Download<float>(add2_m);

    std::vector<double> h_erf(kM1 * kN), h_tanh(kM1 * kN);
    for (std::int64_t n = 0; n < kN; ++n) {
      for (std::int64_t m = 0; m < kM1; ++m) {
        double acc = hb1[static_cast<std::size_t>(m)];
        for (std::int64_t k = 0; k < kK; ++k) {
          acc += static_cast<double>(ggml_fp16_to_fp32(hw1[static_cast<std::size_t>(m * kK + k)])) *
                 static_cast<double>(ggml_fp16_to_fp32(
                     ggml_fp32_to_fp16(hx[static_cast<std::size_t>(n * kK + k)])));
        }
        const std::size_t idx = static_cast<std::size_t>(n * kM1 + m);
        EXPECT_NEAR(got_mm1[idx], static_cast<float>(acc), 5e-3f);
        h_erf[idx] = 0.5 * acc * (1.0 + std::erf(acc * 0.7071067811865475));
        h_tanh[idx] =
            0.5 * acc * (1.0 + std::tanh(0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)));
      }
    }
    for (std::int64_t n = 0; n < kN; ++n) {
      for (std::int64_t m = 0; m < kM2; ++m) {
        double acc_e = hb2[static_cast<std::size_t>(m)];
        double acc_t = hb2[static_cast<std::size_t>(m)];
        for (std::int64_t k = 0; k < kM1; ++k) {
          const double w =
              static_cast<double>(ggml_fp16_to_fp32(hw2[static_cast<std::size_t>(m * kM1 + k)]));
          acc_e += w * h_erf[static_cast<std::size_t>(n * kM1 + k)];
          acc_t += w * h_tanh[static_cast<std::size_t>(n * kM1 + k)];
        }
        const std::size_t idx = static_cast<std::size_t>(n * kM2 + m);
        EXPECT_NEAR(got_erf[idx], static_cast<float>(acc_e), 1e-2f);
        EXPECT_NEAR(got_mlp[idx], static_cast<float>(acc_t), 1e-2f);
      }
    }
  }

  // 4. llmp.copy3d_f16 & llmp.transpose_add_transpose
  {
    constexpr std::int64_t kD = 16, kH = 4, kT = 32;
    const auto hsrc = make_vec(kD * kH * kT, 1.0f, 0.0f);
    auto* src = Place(Memory::kCudaMalloc, ggml_new_tensor_3d(c, GGML_TYPE_F32, kD, kH, kT), hsrc);
    auto* perm = ggml_permute(c, src, 0, 2, 1, 3);  // [kD, kT, kH]
    auto* cont = Place(Memory::kCudaMalloc, ggml_cont(c, perm));
    auto* dst = Place(Memory::kCudaMalloc, ggml_new_tensor_3d(c, GGML_TYPE_F16, kD, kT, kH));
    auto* cpy = ggml_cpy(c, cont, dst);
    Launched(llmp::kernels::ggml::RunCopy3dF16(*launch, cont, cpy), "copy3d_f16");
    Finish();
    const auto got = Download<ggml_fp16_t>(dst);
    for (std::int64_t h = 0; h < kH; ++h) {
      for (std::int64_t t = 0; t < kT; ++t) {
        for (std::int64_t d = 0; d < kD; ++d) {
          const float ref = hsrc[static_cast<std::size_t>((t * kH + h) * kD + d)];
          const float actual =
              ggml_fp16_to_fp32(got[static_cast<std::size_t>((h * kT + t) * kD + d)]);
          EXPECT_NEAR(actual, ref, 1e-3f);
        }
      }
    }
  }
  {
    constexpr std::int64_t kR = 64, kC = 48;
    const auto hbase = make_vec(kR * kC, 1.0f, 0.1f);
    const auto hres = make_vec(kC * kR, 0.8f, -0.2f);
    auto* base =
        Place(Memory::kCudaMalloc, ggml_new_tensor_4d(c, GGML_TYPE_F32, kR, kC, 1, 1), hbase);
    auto* perm1 = ggml_permute(c, base, 2, 0, 1, 3);  // [kC, 1, kR, 1]
    auto* t1 = Place(Memory::kCudaMalloc, ggml_cont(c, perm1));
    auto* res =
        Place(Memory::kCudaMalloc, ggml_new_tensor_4d(c, GGML_TYPE_F32, kC, 1, kR, 1), hres);
    auto* add = Place(Memory::kCudaMalloc, ggml_add(c, res, t1));
    auto* perm2 = ggml_permute(c, add, 1, 2, 0, 3);  // [kR, kC, 1, 1]
    auto* t2 = Place(Memory::kCudaMalloc, ggml_cont(c, perm2));
    Launched(llmp::kernels::ggml::RunTransposeAddTranspose(*launch, t1, add, t2),
             "transpose_add_transpose");
    Finish();
    const auto got_add = Download<float>(add);
    const auto got_t2 = Download<float>(t2);
    for (std::int64_t r = 0; r < kR; ++r) {
      for (std::int64_t col = 0; col < kC; ++col) {
        const float expected = hres[static_cast<std::size_t>(r * kC + col)] +
                               hbase[static_cast<std::size_t>(col * kR + r)];
        EXPECT_NEAR(got_add[static_cast<std::size_t>(r * kC + col)], expected, 1e-6f);
        EXPECT_NEAR(got_t2[static_cast<std::size_t>(col * kR + r)], expected, 1e-6f);
      }
    }
  }
}

TEST_F(GgmlOpsTest, MulMatTransposedWMatchesReference) {
  EXPECT_TRUE(llmp::kernels::ggml::UsesCublas(llmp::kernels::ggml::kMulMatTransposedWName));
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  const Bytes lt_bytes = llmp::kernels::ggml::CublasHandle::UpstreamWorkspace(cc);
  void* lt_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&lt_ws, lt_bytes.value()), cudaSuccess);
  malloced_.push_back(lt_ws);
  auto cublas = llmp::kernels::ggml::CublasHandle::Create(
      0, *execution_, stream_, {.base = reinterpret_cast<std::uintptr_t>(lt_ws), .size = lt_bytes});
  ASSERT_TRUE(cublas.has_value()) << cublas.error().detail;

  const Bytes scratch_bytes = Bytes(8ULL << 20U);
  void* scratch_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&scratch_ws, scratch_bytes.value()), cudaSuccess);
  malloced_.push_back(scratch_ws);
  auto launch_res = LaunchContext::Create(
      0, *execution_, stream_,
      {.base = reinterpret_cast<std::uintptr_t>(scratch_ws), .size = scratch_bytes}, cublas->get());
  ASSERT_TRUE(launch_res.has_value()) << launch_res.error().detail;
  auto& launch = *launch_res;

  struct Case {
    const char* name;
    ggml_type w_type;
    ggml_type x_type;
    std::int64_t kv_rank;
    std::int64_t qk_nope;
    std::int64_t w_heads;
    std::int64_t x_heads;
    std::int64_t rows;
    std::int64_t extra_cols;
    double tol;
    int min_cc;
  };
  const std::array<Case, 6> cases{{
      {"mla_f16_f32_rows1", GGML_TYPE_F16, GGML_TYPE_F32, 512, 64, 64, 64, 1, 128, 1e-2, 530},
      {"mla_f16_f32_rows4", GGML_TYPE_F16, GGML_TYPE_F32, 512, 64, 64, 64, 4, 128, 1e-2, 530},
      {"f16_f16_direct", GGML_TYPE_F16, GGML_TYPE_F16, 64, 32, 8, 8, 4, 16, 1e-2, 700},
      {"bf16_f32_strided", GGML_TYPE_BF16, GGML_TYPE_F32, 64, 32, 8, 8, 4, 16, 5e-2, 800},
      {"f32_f32_direct", GGML_TYPE_F32, GGML_TYPE_F32, 64, 32, 8, 8, 4, 16, 1e-4, 0},
      {"broadcast_w_heads", GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 1, 8, 4, 16, 1e-2, 530},
  }};

  std::uint64_t seed = 100;
  for (const Case& tc : cases) {
    if (cc < tc.min_cc) continue;
    SCOPED_TRACE(tc.name);
    auto case_arena = Checked(TensorArena::Create(16));
    ggml_context* case_c = case_arena.context();

    const std::int64_t raw_cols = tc.kv_rank + tc.extra_cols;
    const std::size_t raw_elems = static_cast<std::size_t>(raw_cols * tc.qk_nope * tc.w_heads);
    const std::vector<float> raw_f32 = Values(seed++, raw_elems, 0.25f);
    std::vector<double> w_ref(raw_elems);

    ggml_tensor* kvb_raw = ggml_new_tensor_2d(case_c, tc.w_type, raw_cols, tc.qk_nope * tc.w_heads);
    if (tc.w_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> raw_f16(raw_elems);
      for (std::size_t i = 0; i < raw_elems; ++i) {
        raw_f16[i] = ggml_fp32_to_fp16(raw_f32[i]);
        w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(raw_f16[i]));
      }
      Place(Memory::kCudaMalloc, kvb_raw, raw_f16);
    } else if (tc.w_type == GGML_TYPE_BF16) {
      std::vector<ggml_bf16_t> raw_bf16(raw_elems);
      for (std::size_t i = 0; i < raw_elems; ++i) {
        raw_bf16[i] = ggml_fp32_to_bf16(raw_f32[i]);
        w_ref[i] = static_cast<double>(ggml_bf16_to_fp32(raw_bf16[i]));
      }
      Place(Memory::kCudaMalloc, kvb_raw, raw_bf16);
    } else {
      for (std::size_t i = 0; i < raw_elems; ++i) w_ref[i] = static_cast<double>(raw_f32[i]);
      Place(Memory::kCudaMalloc, kvb_raw, raw_f32);
    }

    const std::size_t w_elem = ggml_type_size(tc.w_type);
    const std::size_t row_bytes = static_cast<std::size_t>(raw_cols) * w_elem;
    const std::size_t head_bytes = static_cast<std::size_t>(tc.qk_nope) * row_bytes;
    ggml_tensor* merged_kb_t =
        ggml_view_4d(case_c, kvb_raw, tc.kv_rank, tc.qk_nope, tc.w_heads, 1, row_bytes, head_bytes,
                     head_bytes * static_cast<std::size_t>(tc.w_heads), 0);
    ggml_tensor* perm_w = ggml_permute(case_c, merged_kb_t, 1, 0, 2, 3);

    // Poison `cont`'s GPU buffer with NaNs to verify RunMulMatTransposedW reads `w` directly.
    const std::size_t cont_elems = static_cast<std::size_t>(tc.qk_nope * tc.kv_rank * tc.w_heads);
    ggml_tensor* cont = ggml_cont(case_c, perm_w);
    if (tc.w_type == GGML_TYPE_F16) {
      Place(Memory::kCudaMalloc, cont, std::vector<std::uint16_t>(cont_elems, kPoisonHalf));
    } else if (tc.w_type == GGML_TYPE_BF16) {
      Place(Memory::kCudaMalloc, cont, std::vector<std::uint16_t>(cont_elems, 0x7fc0U));
    } else {
      Place(Memory::kCudaMalloc, cont,
            std::vector<float>(cont_elems, std::numeric_limits<float>::quiet_NaN()));
    }

    const std::size_t q_elems = static_cast<std::size_t>(tc.qk_nope * tc.x_heads * tc.rows);
    const std::vector<float> q_f32 = Values(seed++, q_elems, 0.25f);
    std::vector<double> q_ref(q_elems);
    ggml_tensor* q_nope = ggml_new_tensor_3d(case_c, tc.x_type, tc.qk_nope, tc.x_heads, tc.rows);
    if (tc.x_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> q_f16(q_elems);
      for (std::size_t i = 0; i < q_elems; ++i) {
        q_f16[i] = ggml_fp32_to_fp16(q_f32[i]);
        q_ref[i] = static_cast<double>(ggml_fp16_to_fp32(q_f16[i]));
      }
      Place(Memory::kCudaMalloc, q_nope, q_f16);
    } else {
      for (std::size_t i = 0; i < q_elems; ++i) q_ref[i] = static_cast<double>(q_f32[i]);
      Place(Memory::kCudaMalloc, q_nope, q_f32);
    }
    ggml_tensor* x = ggml_permute(case_c, q_nope, 0, 2, 1, 3);
    ggml_tensor* mul = Place(Memory::kCudaMalloc, ggml_mul_mat(case_c, cont, x));

    Launched(llmp::kernels::ggml::RunMulMatTransposedW(*launch, cont, mul), tc.name);
    Finish();

    const std::vector<float> got = Download(mul);
    std::vector<double> want(static_cast<std::size_t>(tc.kv_rank * tc.rows * tc.x_heads), 0.0);
    for (std::int64_t h = 0; h < tc.x_heads; ++h) {
      const std::int64_t hw = (tc.w_heads == 1) ? 0 : h;
      for (std::int64_t row = 0; row < tc.rows; ++row) {
        for (std::int64_t r = 0; r < tc.kv_rank; ++r) {
          double acc = 0.0;
          for (std::int64_t d = 0; d < tc.qk_nope; ++d) {
            const double w_val =
                w_ref[static_cast<std::size_t>(r + ((d + (hw * tc.qk_nope)) * raw_cols))];
            const double x_val =
                q_ref[static_cast<std::size_t>(d + ((h + (row * tc.x_heads)) * tc.qk_nope))];
            acc += w_val * x_val;
          }
          want[static_cast<std::size_t>(r + ((row + (h * tc.rows)) * tc.kv_rank))] = acc;
        }
      }
    }
    ExpectClose(got, want, tc.tol, tc.name);
  }
}

TEST_F(GgmlOpsTest, MulMatAddBf16VecMatchesFp64AndEnforcesBitExactC1ToC12) {
  auto launch = Launcher();

  const auto run_case = [&](ggml_type w_type, std::int64_t k, std::int64_t n, bool broadcast_bias) {
    auto arena = Checked(TensorArena::Create(32));
    auto* ctx = arena.context();
    const std::size_t w_elems = static_cast<std::size_t>(k * n);
    const std::vector<float> wf = Values(910 + static_cast<std::uint64_t>(k + n), w_elems, 0.1f);
    std::vector<double> w_ref(w_elems);
    ggml_tensor* tw = ggml_new_tensor_2d(ctx, w_type, k, n);
    if (w_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> wh(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        wh[i] = ggml_fp32_to_fp16(wf[i]);
        w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(wh[i]));
      }
      Place(Memory::kCudaMalloc, tw, wh);
    } else if (w_type == GGML_TYPE_BF16) {
      std::vector<ggml_bf16_t> wb(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        wb[i] = ggml_fp32_to_bf16(wf[i]);
        w_ref[i] = static_cast<double>(ggml_bf16_to_fp32(wb[i]));
      }
      Place(Memory::kCudaMalloc, tw, wb);
    } else {
      for (std::size_t i = 0; i < w_elems; ++i) w_ref[i] = static_cast<double>(wf[i]);
      Place(Memory::kCudaMalloc, tw, wf);
    }

    const std::vector<float> x_all =
        Values(920 + static_cast<std::uint64_t>(k + n), static_cast<std::size_t>(k * 12), 0.25f);
    const std::vector<float> b_all =
        Values(930 + static_cast<std::uint64_t>(k + n), static_cast<std::size_t>(n * 12), 0.3f);

    std::vector<float> c1_out;
    for (const std::int64_t rows : {1, 2, 4, 8, 12}) {
      std::vector<float> xr(x_all.begin(), x_all.begin() + (k * rows));
      const std::int64_t b_rows = broadcast_bias ? 1 : rows;
      std::vector<float> br(b_all.begin(), b_all.begin() + (n * b_rows));
      ggml_tensor* tx =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows), xr);
      ggml_tensor* tb =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, b_rows), br);
      ggml_tensor* mm = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx));
      ggml_tensor* add = Place(Memory::kCudaMalloc, ggml_add(ctx, mm, tb));
      ASSERT_TRUE(llmp::kernels::ggml::CheckMulMatAddBf16Vec(mm, add).has_value());
      Launched(llmp::kernels::ggml::MulMatAddBf16Vec(*launch, mm, add), "mul_mat_add_bf16_vec");
      Finish();

      const std::vector<float> got = Download(add);
      std::vector<double> want(static_cast<std::size_t>(n * rows), 0.0);
      for (std::int64_t r = 0; r < rows; ++r) {
        const std::int64_t br_row = broadcast_bias ? 0 : r;
        for (std::int64_t o = 0; o < n; ++o) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < k; ++j) {
            acc += w_ref[static_cast<std::size_t>(o * k + j)] *
                   static_cast<double>(xr[static_cast<std::size_t>(r * k + j)]);
          }
          want[static_cast<std::size_t>(r * n + o)] =
              acc + static_cast<double>(br[static_cast<std::size_t>(br_row * n + o)]);
        }
      }
      const double tol = (w_type == GGML_TYPE_F32) ? 5e-4 : 2e-3;
      ExpectClose(got, want, tol, "mul_mat_add_bf16_vec");
      if (rows == 1) {
        c1_out = got;
      } else {
        EXPECT_EQ(
            std::memcmp(got.data(), c1_out.data(), static_cast<std::size_t>(n) * sizeof(float)), 0)
            << "D-092 C1..C12 bit-exact mismatch k=" << k << " n=" << n << " rows=" << rows
            << " broadcast=" << broadcast_bias;
      }
    }
  };

  for (const ggml_type w_type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
    for (const bool broadcast_bias : {true, false}) {
      run_case(w_type, 128, 64, broadcast_bias);
      run_case(w_type, 2048, 256, broadcast_bias);
      if (w_type != GGML_TYPE_F32) {
        run_case(w_type, 4096, 288, broadcast_bias);
        run_case(w_type, 4096, 512, broadcast_bias);
      }
    }
  }

  // Fallback / unaligned path check (`k % 16 != 0` falls back to 64-bit / non-128 path or refuses):
  // Test valid K=80 (16B aligned, non-32-aligned) and invalid rejection cases.
  run_case(GGML_TYPE_F16, 80, 64, true);

  {
    auto neg_arena = Checked(TensorArena::Create(16));
    auto* ctx = neg_arena.context();
    auto* tw = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 64));
    auto* tx = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4));
    auto* mm = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx));
    auto* bad_bias = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2));
    auto* bad_add = Place(Memory::kCudaMalloc, ggml_add(ctx, mm, bad_bias));
    EXPECT_FALSE(llmp::kernels::ggml::CheckMulMatAddBf16Vec(mm, bad_add).has_value());

    // Swapped / mismatched op and over-max rows rejected.
    auto* bad_op = Place(Memory::kCudaMalloc, ggml_scale(ctx, mm, 1.0f));
    EXPECT_FALSE(llmp::kernels::ggml::CheckMulMatAddBf16Vec(mm, bad_op).has_value());

    auto* tx_too_many = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 33));
    auto* mm_too_many = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx_too_many));
    auto* b1 = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1));
    auto* add_too_many = Place(Memory::kCudaMalloc, ggml_add(ctx, mm_too_many, b1));
    EXPECT_FALSE(llmp::kernels::ggml::CheckMulMatAddBf16Vec(mm_too_many, add_too_many).has_value());
  }
}

TEST_F(GgmlOpsTest, Router288GemvBenchmark) {
  auto launch = Launcher();
  auto* stream = reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
  constexpr std::int64_t kK = 4096;
  constexpr std::int64_t kN = 288;
  constexpr int kRing = 24;  // 24 * 2.25 MiB = 54 MiB > L2

  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);

  for (const std::int64_t rows : {1, 4}) {
    auto arena = Checked(TensorArena::Create(256));
    auto* ctx = arena.context();
    const std::vector<float> wf = Values(951, static_cast<std::size_t>(kK * kN), 0.1f);
    std::vector<ggml_bf16_t> wb(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) wb[i] = ggml_fp32_to_bf16(wf[i]);
    const std::vector<float> xf = Values(952, static_cast<std::size_t>(kK * rows), 0.25f);
    const std::vector<float> bf = Values(953, static_cast<std::size_t>(kN), 0.3f);

    ggml_tensor* tx =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, rows), xf);
    ggml_tensor* tb = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, 1), bf);
    std::vector<ggml_tensor*> mms(kRing);
    std::vector<ggml_tensor*> adds(kRing);
    for (int r = 0; r < kRing; ++r) {
      ggml_tensor* tw =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, kK, kN), wb);
      mms[static_cast<std::size_t>(r)] = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx));
      adds[static_cast<std::size_t>(r)] =
          Place(Memory::kCudaMalloc, ggml_add(ctx, mms[static_cast<std::size_t>(r)], tb));
      ASSERT_TRUE(llmp::kernels::ggml::CheckMulMatAddBf16Vec(mms[static_cast<std::size_t>(r)],
                                                             adds[static_cast<std::size_t>(r)])
                      .has_value());
    }
    for (int i = 0; i < kRing; ++i) {
      Launched(llmp::kernels::ggml::MulMatAddBf16Vec(*launch, mms[static_cast<std::size_t>(i)],
                                                     adds[static_cast<std::size_t>(i)]),
               "router288_warmup");
    }
    Finish();
    constexpr int kIters = 96;
    ASSERT_EQ(cudaEventRecord(ev0, stream), cudaSuccess);
    for (int i = 0; i < kIters; ++i) {
      Launched(
          llmp::kernels::ggml::MulMatAddBf16Vec(*launch, mms[static_cast<std::size_t>(i % kRing)],
                                                adds[static_cast<std::size_t>(i % kRing)]),
          "router288_bench");
    }
    ASSERT_EQ(cudaEventRecord(ev1, stream), cudaSuccess);
    Finish();
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
    const double gbps = (static_cast<double>(kK * kN * 2) / 1e9) / (us / 1e6);
    std::printf("Bench COLD Router288 BF16 K=4096 N=288 C%lld : %6.2f us (%5.1f GB/s)\n",
                static_cast<long long>(rows), us, gbps);
  }
  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(GgmlOpsTest, F16Vec128K128ParityAndBenchmark) {
  auto launch = Launcher();
  auto* stream = reinterpret_cast<cudaStream_t>(Checked(execution_->Submission(stream_)).handle);
  constexpr std::int64_t kK = 128;

  // 1. Bit-exact 0.0F parity across M = 1..8 vs M = 1 for both N = 8192 (KDA f_b/g_b)
  //    and non-multiple-of-8 N = 131, both unfused (MulMatVecFRows) and fused bias
  //    (RunMulMatF16VecBias), plus FP64 accuracy check.
  for (const std::int64_t kN : {std::int64_t{8192}, std::int64_t{131}}) {
    auto arena = Checked(TensorArena::Create(256));
    auto* ctx = arena.context();
    const std::vector<float> wf = Values(961, static_cast<std::size_t>(kK * kN), 0.25f);
    std::vector<ggml_fp16_t> wh(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) wh[i] = ggml_fp32_to_fp16(wf[i]);
    const std::vector<float> xf = Values(962, static_cast<std::size_t>(kK * 8), 0.35f);
    const std::vector<float> bf = Values(963, static_cast<std::size_t>(kN), 0.15f);

    ggml_tensor* tw =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), wh);
    ggml_tensor* tb = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, 1), bf);

    // Reference M = 1 outputs for each individual row 0..7.
    std::vector<float> ref_no_bias(static_cast<std::size_t>(kN * 8));
    std::vector<float> ref_bias(static_cast<std::size_t>(kN * 8));
    for (int r = 0; r < 8; ++r) {
      std::vector<float> x1(xf.begin() + (r * kK), xf.begin() + ((r + 1) * kK));
      ggml_tensor* tx1 =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x1);
      ggml_tensor* mm1 = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx1));
      Launched(llmp::kernels::ggml::MulMatVecFRows(*launch, mm1), "f16_k128_m1");
      Finish();
      const auto got1 = Download(mm1);
      std::ranges::copy(got1, ref_no_bias.begin() + (r * kN));

      ggml_tensor* mm1b = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx1));
      ggml_tensor* add1 = Place(Memory::kCudaMalloc, ggml_add(ctx, mm1b, tb));
      Launched(llmp::kernels::ggml::RunMulMatF16VecBias(*launch, mm1b, add1), "f16_k128_m1_bias");
      Finish();
      const auto got1b = Download(add1);
      std::ranges::copy(got1b, ref_bias.begin() + (r * kN));
    }

    // FP64 check on row 0.
    for (std::int64_t n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (std::int64_t k = 0; k < kK; ++k) {
        acc += static_cast<double>(ggml_fp16_to_fp32(wh[static_cast<std::size_t>((n * kK) + k)])) *
               static_cast<double>(xf[static_cast<std::size_t>(k)]);
      }
      ASSERT_NEAR(ref_no_bias[static_cast<std::size_t>(n)], static_cast<float>(acc), 1e-4f);
      ASSERT_NEAR(ref_bias[static_cast<std::size_t>(n)],
                  static_cast<float>(acc) + bf[static_cast<std::size_t>(n)], 1e-4f);
    }

    // Bit-exact 0.0F parity for M = 2..8 against M = 1.
    for (int m = 2; m <= 8; ++m) {
      std::vector<float> xm(xf.begin(), xf.begin() + (m * kK));
      ggml_tensor* txm =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, m), xm);
      ggml_tensor* mmm = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, txm));
      Launched(llmp::kernels::ggml::MulMatVecFRows(*launch, mmm), "f16_k128_multi");
      Finish();
      const auto gotm = Download(mmm);
      for (std::size_t i = 0; i < gotm.size(); ++i) {
        ASSERT_EQ(gotm[i], ref_no_bias[i]) << "N=" << kN << " M=" << m << " idx=" << i;
      }

      ggml_tensor* mmmb = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, txm));
      ggml_tensor* addm = Place(Memory::kCudaMalloc, ggml_add(ctx, mmmb, tb));
      Launched(llmp::kernels::ggml::RunMulMatF16VecBias(*launch, mmmb, addm),
               "f16_k128_multi_bias");
      Finish();
      const auto gotmb = Download(addm);
      for (std::size_t i = 0; i < gotmb.size(); ++i) {
        ASSERT_EQ(gotmb[i], ref_bias[i]) << "bias N=" << kN << " M=" << m << " idx=" << i;
      }
    }
  }

  // 2. COLD benchmark on KDA f_b/g_b shape [128, 8192] F16 x F32 -> F32 for M = 1, 2, 4, 5, 8.
  constexpr std::int64_t kN = 8192;
  constexpr int kRing = 24;  // 24 * 2 MiB = 48 MiB > L2
  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  for (const std::int64_t rows : {1, 2, 4, 5, 8}) {
    auto arena = Checked(TensorArena::Create(256));
    auto* ctx = arena.context();
    const std::vector<float> wf = Values(971, static_cast<std::size_t>(kK * kN), 0.1f);
    std::vector<ggml_fp16_t> wh(wf.size());
    for (std::size_t i = 0; i < wf.size(); ++i) wh[i] = ggml_fp32_to_fp16(wf[i]);
    const std::vector<float> xf = Values(972, static_cast<std::size_t>(kK * rows), 0.25f);
    ggml_tensor* tx =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, rows), xf);
    std::vector<ggml_tensor*> mms(kRing);
    for (int r = 0; r < kRing; ++r) {
      ggml_tensor* tw =
          Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), wh);
      mms[static_cast<std::size_t>(r)] = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, tw, tx));
    }
    for (int i = 0; i < kRing; ++i) {
      Launched(llmp::kernels::ggml::MulMatVecFRows(*launch, mms[static_cast<std::size_t>(i)]),
               "f16_k128_warmup");
    }
    Finish();
    constexpr int kIters = 96;
    ASSERT_EQ(cudaEventRecord(ev0, stream), cudaSuccess);
    for (int i = 0; i < kIters; ++i) {
      Launched(
          llmp::kernels::ggml::MulMatVecFRows(*launch, mms[static_cast<std::size_t>(i % kRing)]),
          "f16_k128_bench");
    }
    ASSERT_EQ(cudaEventRecord(ev1, stream), cudaSuccess);
    Finish();
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
    const double gbps = (static_cast<double>(kK * kN * 2) / 1e9) / (us / 1e6);
    std::cout << "Bench COLD F16Vec128 K=128 N=8192 M=" << rows << " : " << us << " us (" << gbps
              << " GB/s)\n";
  }
  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(GgmlOpsTest, ContPermutedU16ParityAndBenchmark) {
  auto launch = Launcher();
  ASSERT_NE(launch, nullptr);

  // 1. Bit-exact parity for F16 and BF16 across aligned 3D/4D and unaligned fallback shapes.
  struct ShapeCase {
    const char* name;
    ggml_type type;
    std::int64_t ne0;
    std::int64_t ne1;
    std::int64_t ne2;
    std::int64_t ne3;
  };
  const std::array<ShapeCase, 6> cases{{
      {"f16_256x64x32", GGML_TYPE_F16, 256, 64, 32, 1},
      {"bf16_256x64x32", GGML_TYPE_BF16, 256, 64, 32, 1},
      {"f16_64x16x16", GGML_TYPE_F16, 64, 16, 16, 1},
      {"bf16_128x8x4x3", GGML_TYPE_BF16, 128, 8, 4, 3},
      {"f16_128x8x4x3", GGML_TYPE_F16, 128, 8, 4, 3},
      {"f16_24x8x4_fallback", GGML_TYPE_F16, 24, 8, 4, 1},
  }};
  for (const ShapeCase& tc : cases) {
    SCOPED_TRACE(tc.name);
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    const std::size_t total = static_cast<std::size_t>(tc.ne0 * tc.ne1 * tc.ne2 * tc.ne3);
    std::vector<std::uint16_t> host_src(total);
    for (std::size_t i = 0; i < total; ++i) {
      host_src[i] = static_cast<std::uint16_t>((i * 2654435761ULL) >> 16U);
    }
    // Source stored as [ne0, ne2, ne1, ne3], permuted {0, 2, 1, 3} -> [ne0, ne1, ne2, ne3].
    ggml_tensor* raw =
        Place(Memory::kCudaMalloc, ggml_new_tensor_4d(ctx, tc.type, tc.ne0, tc.ne2, tc.ne1, tc.ne3),
              host_src);
    ggml_tensor* perm = ggml_permute(ctx, raw, 0, 2, 1, 3);
    ggml_tensor* dst = Place(Memory::kCudaMalloc, ggml_cont(ctx, perm),
                             std::vector<std::uint16_t>(total, 0xDEADU));
    Launched(llmp::kernels::ggml::Cont(*launch, dst), tc.name);
    Finish();
    std::vector<std::uint16_t> got(total);
    ASSERT_EQ(
        cudaMemcpy(got.data(), dst->data, total * sizeof(std::uint16_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (std::int64_t i3 = 0; i3 < tc.ne3; ++i3) {
      for (std::int64_t i2 = 0; i2 < tc.ne2; ++i2) {
        for (std::int64_t i1 = 0; i1 < tc.ne1; ++i1) {
          for (std::int64_t i0 = 0; i0 < tc.ne0; ++i0) {
            const std::size_t dst_idx =
                static_cast<std::size_t>(i0 + (tc.ne0 * (i1 + (tc.ne1 * (i2 + (tc.ne2 * i3))))));
            const std::size_t src_idx =
                static_cast<std::size_t>(i0 + (tc.ne0 * (i2 + (tc.ne2 * (i1 + (tc.ne1 * i3))))));
            ASSERT_EQ(got[dst_idx], host_src[src_idx])
                << "mismatch at (" << i0 << "," << i1 << "," << i2 << "," << i3 << ")";
          }
        }
      }
    }
  }

  // 2. Benchmark [256, 64, 8192] permuted F16 contiguous copy (MLA w_vb 8K PF).
  constexpr std::int64_t kNe0 = 256;
  constexpr std::int64_t kNe1 = 64;
  constexpr std::int64_t kNe2 = 8192;
  const std::size_t bytes = static_cast<std::size_t>(kNe0 * kNe1 * kNe2) * sizeof(std::uint16_t);
  auto arena = Checked(TensorArena::Create(16));
  ggml_context* ctx = arena.context();
  void* d_src = nullptr;
  void* d_dst = nullptr;
  ASSERT_EQ(cudaMalloc(&d_src, bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&d_dst, bytes), cudaSuccess);
  malloced_.push_back(d_src);
  malloced_.push_back(d_dst);
  ASSERT_EQ(cudaMemset(d_src, 0x3C, bytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(d_dst, 0x00, bytes), cudaSuccess);
  AwaitLegacySetup();
  ggml_tensor* raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kNe0, kNe2, kNe1, 1);
  raw->data = d_src;
  ggml_tensor* perm = ggml_permute(ctx, raw, 0, 2, 1, 3);
  ggml_tensor* dst = ggml_cont(ctx, perm);
  dst->data = d_dst;

  for (int i = 0; i < 3; ++i) {
    Launched(llmp::kernels::ggml::Cont(*launch, dst), "cont_f16_warmup");
  }
  Finish();
  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  auto cu_stream = static_cast<cudaStream_t>(launch->native_stream().handle);
  constexpr int kIters = 10;
  ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
  for (int i = 0; i < kIters; ++i) {
    Launched(llmp::kernels::ggml::Cont(*launch, dst), "cont_f16_bench");
  }
  ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
  Finish();
  float ms = 0.0f;
  ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
  const double avg_ms = static_cast<double>(ms) / static_cast<double>(kIters);
  const double gbps = (2.0 * static_cast<double>(bytes) / 1e9) / (avg_ms / 1e3);
  std::cout << "Bench Cont Permuted F16 [256, 64, 8192] : " << avg_ms << " ms (" << gbps
            << " GB/s)\n";
  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(GgmlOpsTest, MulMatTransposedW512x128x64ColdBenchmark) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  if (cc < 800) GTEST_SKIP() << "requires sm_80+";

  const Bytes lt_bytes = llmp::kernels::ggml::CublasHandle::UpstreamWorkspace(cc);
  void* lt_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&lt_ws, lt_bytes.value()), cudaSuccess);
  malloced_.push_back(lt_ws);
  auto cublas = llmp::kernels::ggml::CublasHandle::Create(
      0, *execution_, stream_, {.base = reinterpret_cast<std::uintptr_t>(lt_ws), .size = lt_bytes});
  ASSERT_TRUE(cublas.has_value()) << cublas.error().detail;

  const Bytes scratch_bytes = Bytes(8ULL << 20U);
  void* scratch_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&scratch_ws, scratch_bytes.value()), cudaSuccess);
  malloced_.push_back(scratch_ws);
  auto launch_res = LaunchContext::Create(
      0, *execution_, stream_,
      {.base = reinterpret_cast<std::uintptr_t>(scratch_ws), .size = scratch_bytes}, cublas->get());
  ASSERT_TRUE(launch_res.has_value()) << launch_res.error().detail;
  auto& launch = *launch_res;

  // 1. Parity checks for m >= 256 (exact multiple and tail) across F16/BF16 and n=1,2,4.
  struct ParityCase {
    const char* name;
    ggml_type w_type;
    ggml_type x_type;
    std::int64_t m;
    std::int64_t k;
    std::int64_t heads;
    std::int64_t n;
    double tol;
  };
  const std::array<ParityCase, 5> pcases{{
      {"f16_f32_512x128x64_n1", GGML_TYPE_F16, GGML_TYPE_F32, 512, 128, 64, 1, 1e-2},
      {"f16_f32_512x128x64_n4", GGML_TYPE_F16, GGML_TYPE_F32, 512, 128, 64, 4, 1e-2},
      {"f16_f16_512x128x64_n2", GGML_TYPE_F16, GGML_TYPE_F16, 512, 128, 64, 2, 1e-2},
      {"bf16_f32_320x128x8_n1", GGML_TYPE_BF16, GGML_TYPE_F32, 320, 128, 8, 1, 5e-2},
      {"f16_f32_256x512x64_n1", GGML_TYPE_F16, GGML_TYPE_F32, 256, 512, 64, 1, 2e-2},
  }};
  std::uint64_t seed = 512;
  for (const ParityCase& tc : pcases) {
    SCOPED_TRACE(tc.name);
    auto arena = Checked(TensorArena::Create(16));
    ggml_context* ctx = arena.context();
    const std::size_t w_elems = static_cast<std::size_t>(tc.m * tc.k * tc.heads);
    const std::vector<float> wf = Values(seed++, w_elems, 0.2f);
    std::vector<double> w_ref(w_elems);
    ggml_tensor* w_raw = ggml_new_tensor_3d(ctx, tc.w_type, tc.m, tc.k, tc.heads);
    if (tc.w_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> wh(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        wh[i] = ggml_fp32_to_fp16(wf[i]);
        w_ref[i] = static_cast<double>(ggml_fp16_to_fp32(wh[i]));
      }
      Place(Memory::kCudaMalloc, w_raw, wh);
    } else {
      std::vector<ggml_bf16_t> wb(w_elems);
      for (std::size_t i = 0; i < w_elems; ++i) {
        wb[i] = ggml_fp32_to_bf16(wf[i]);
        w_ref[i] = static_cast<double>(ggml_bf16_to_fp32(wb[i]));
      }
      Place(Memory::kCudaMalloc, w_raw, wb);
    }
    ggml_tensor* perm_w = ggml_permute(ctx, w_raw, 1, 0, 2, 3);
    ggml_tensor* cont = Place(Memory::kCudaMalloc, ggml_cont(ctx, perm_w),
                              std::vector<std::uint16_t>(w_elems, kPoisonHalf));

    const std::size_t x_elems = static_cast<std::size_t>(tc.k * tc.heads * tc.n);
    const std::vector<float> xf = Values(seed++, x_elems, 0.25f);
    std::vector<double> x_ref(x_elems);
    ggml_tensor* x_raw = ggml_new_tensor_3d(ctx, tc.x_type, tc.k, tc.heads, tc.n);
    if (tc.x_type == GGML_TYPE_F16) {
      std::vector<ggml_fp16_t> xh(x_elems);
      for (std::size_t i = 0; i < x_elems; ++i) {
        xh[i] = ggml_fp32_to_fp16(xf[i]);
        x_ref[i] = static_cast<double>(ggml_fp16_to_fp32(xh[i]));
      }
      Place(Memory::kCudaMalloc, x_raw, xh);
    } else {
      for (std::size_t i = 0; i < x_elems; ++i) x_ref[i] = static_cast<double>(xf[i]);
      Place(Memory::kCudaMalloc, x_raw, xf);
    }
    ggml_tensor* x = ggml_permute(ctx, x_raw, 0, 2, 1, 3);
    ggml_tensor* mul = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, cont, x));
    Launched(llmp::kernels::ggml::RunMulMatTransposedW(*launch, cont, mul), tc.name);
    Finish();

    const std::vector<float> got = Download(mul);
    for (std::int64_t h = 0; h < tc.heads; ++h) {
      for (std::int64_t col = 0; col < tc.n; ++col) {
        for (std::int64_t row = 0; row < tc.m; ++row) {
          double acc = 0.0;
          for (std::int64_t d = 0; d < tc.k; ++d) {
            const double wv = w_ref[static_cast<std::size_t>(row + (tc.m * (d + (tc.k * h))))];
            const double xv = x_ref[static_cast<std::size_t>(d + (tc.k * (h + (tc.heads * col))))];
            acc += wv * xv;
          }
          const std::size_t idx = static_cast<std::size_t>(row + (tc.m * (col + (tc.n * h))));
          ASSERT_NEAR(got[idx], static_cast<float>(acc), tc.tol) << "idx=" << idx;
        }
      }
    }
  }

  // 2. COLD benchmark on [512, 128, 64] x [128, 1, 64] and [256, 512, 64] x [512, 1, 64].
  struct BenchShape {
    const char* name;
    std::int64_t m;
    std::int64_t k;
    std::int64_t heads;
    int ring;
  };
  const std::array<BenchShape, 2> bshapes{{
      {"[512, 128, 64] x [128, 1, 64]", 512, 128, 64, 8},
      {"[256, 512, 64] x [512, 1, 64]", 256, 512, 64, 4},
  }};
  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  for (const BenchShape& bs : bshapes) {
    auto arena = Checked(TensorArena::Create(128));
    ggml_context* ctx = arena.context();
    const std::size_t w_elems = static_cast<std::size_t>(bs.m * bs.k * bs.heads);
    const std::size_t x_elems = static_cast<std::size_t>(bs.k * bs.heads);
    const std::vector<float> xf = Values(seed++, x_elems, 0.25f);
    ggml_tensor* x_raw =
        Place(Memory::kCudaMalloc, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bs.k, bs.heads, 1), xf);
    ggml_tensor* x = ggml_permute(ctx, x_raw, 0, 2, 1, 3);
    std::vector<ggml_tensor*> conts(static_cast<std::size_t>(bs.ring));
    std::vector<ggml_tensor*> muls(static_cast<std::size_t>(bs.ring));
    const std::size_t w_bytes = w_elems * sizeof(std::uint16_t);
    void* d_c = nullptr;
    ASSERT_EQ(cudaMalloc(&d_c, w_bytes), cudaSuccess);
    malloced_.push_back(d_c);
    for (int r = 0; r < bs.ring; ++r) {
      void* d_w = nullptr;
      ASSERT_EQ(cudaMalloc(&d_w, w_bytes), cudaSuccess);
      malloced_.push_back(d_w);
      ASSERT_EQ(cudaMemset(d_w, 0x38, w_bytes), cudaSuccess);
      ggml_tensor* w_raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, bs.m, bs.k, bs.heads);
      w_raw->data = d_w;
      ggml_tensor* perm_w = ggml_permute(ctx, w_raw, 1, 0, 2, 3);
      ggml_tensor* cont = ggml_cont(ctx, perm_w);
      cont->data = d_c;
      conts[static_cast<std::size_t>(r)] = cont;
      muls[static_cast<std::size_t>(r)] = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, cont, x));
    }
    AwaitLegacySetup();
    for (int i = 0; i < bs.ring; ++i) {
      Launched(llmp::kernels::ggml::RunMulMatTransposedW(
                   *launch, conts[static_cast<std::size_t>(i)], muls[static_cast<std::size_t>(i)]),
               "mmtw_warmup");
    }
    Finish();
    constexpr int kIters = 64;
    auto cu_stream = static_cast<cudaStream_t>(launch->native_stream().handle);
    ASSERT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    for (int i = 0; i < kIters; ++i) {
      const auto slot = static_cast<std::size_t>(i % bs.ring);
      Launched(llmp::kernels::ggml::RunMulMatTransposedW(*launch, conts[slot], muls[slot]),
               "mmtw_bench");
    }
    ASSERT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    Finish();
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    const double us = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
    const double gbps = (static_cast<double>(w_bytes) / 1e9) / (us / 1e6);
    std::cout << "Bench COLD MulMatTransposedW " << bs.name << " : " << us << " us (" << gbps
              << " GB/s)\n";
  }
  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

TEST_F(GgmlOpsTest, L2PrefetchSideStreamCudaGraphBenchmark) {
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  const std::uint64_t l2_bytes = llmp::kernels::ggml::QueryL2PrefetchCacheBytes(launch->device());
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());
  const auto facts = llmp::providers::QueryDeviceFacts(launch->device());
  ASSERT_TRUE(facts.has_value());
  EXPECT_EQ(eligible, !facts->unified && l2_bytes >= llmp::kernels::ggml::kL2PrefetchMinL2Bytes);
  using llmp::kernels::ggml::L2PrefetchBudget;
  EXPECT_EQ(L2PrefetchBudget(64ULL << 20, true), 0U);
  EXPECT_EQ(L2PrefetchBudget(8ULL << 20, false), 0U);
  EXPECT_EQ(L2PrefetchBudget(16ULL << 20, false), 8ULL << 20);
  EXPECT_EQ(L2PrefetchBudget(64ULL << 20, false), 16ULL << 20);

  // Part A: End-to-end BoundGraph executor test (low-BW RouteKernel window
  // followed by 2.45 MB F16 Float16Vec256 GEMV, rows == 1).
  {
    auto arena = Checked(TensorArena::Create(32));
    ggml_context* ctx = arena.context();
    constexpr std::int64_t kK = 5120;
    constexpr std::int64_t kN = 240;  // 5120 * 240 * 2 = 2,457,600 B (~2.34 MiB)
    constexpr std::int64_t kExperts = 256;
    constexpr std::int64_t kUsed = 8;

    const auto logits_h = Values(701, static_cast<std::size_t>(kExperts), 1.0F);
    const auto bias_h = Values(702, static_cast<std::size_t>(kExperts), 0.1F);
    const auto x_h = Values(703, static_cast<std::size_t>(kK), 0.25F);
    const auto w_h = Halves(704, static_cast<std::size_t>(kK * kN), 0.25F);

    ggml_tensor* logits =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, 1), logits_h);
    ggml_tensor* bias =
        Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
    ggml_tensor* route = Place(Memory::kCudaMalloc,
                               llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr,
                                                              kUsed, true, 0.0F, 1.0F));
    ggml_tensor* w =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
    ggml_tensor* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x_h);
    ggml_tensor* y = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w, x));
    ASSERT_NE(route, nullptr);
    ASSERT_NE(y, nullptr);
    Finish();

    auto registry = llmp::execution::Registry::Create(llmp::kernels::ggml::Implementations());
    ASSERT_TRUE(registry.has_value()) << registry.error().detail;
    llmp::kernels::ggml::GraphPlan plan;
    plan.steps.push_back(llmp::kernels::ggml::PlanStep{
        .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
        .implementation = llmp::kernels::ggml::kDsv4RouteName,
        .nodes = {route},
    });
    plan.steps.push_back(llmp::kernels::ggml::PlanStep{
        .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
        .implementation = llmp::kernels::ggml::kMulMatBf16Vec,
        .nodes = {y},
    });
    auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;

    // Eager run must not fork side-stream prefetch.
    llmp::kernels::ggml::ResetL2PrefetchForkCount();
    ASSERT_TRUE(bound->Run(*launch).has_value());
    Finish();
    EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), 0U);
    const std::vector<float> eager_y = Download(y);

    // CUDA-graph capture must fork once when L2 >= 16 MiB and match bit-for-bit.
    llmp::kernels::ggml::ResetL2PrefetchForkCount();
    auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;
    const std::uint64_t executor_forks = llmp::kernels::ggml::L2PrefetchForkCount();
    EXPECT_EQ(executor_forks, eligible ? 1U : 0U);

    ASSERT_EQ(cudaMemset(y->data, 0, ggml_nbytes(y)), cudaSuccess);
    AwaitLegacySetup();
    ASSERT_TRUE(launch->Launch(*graph).has_value());
    Finish();
    const std::vector<float> graph_y = Download(y);
    ASSERT_EQ(graph_y.size(), eager_y.size());
    for (std::size_t idx = 0; idx < eager_y.size(); ++idx) {
      ASSERT_EQ(graph_y[idx], eager_y[idx]) << "bit-exact mismatch at idx=" << idx;
    }
    std::cout << "L2Prefetch executor test: l2_bytes=" << l2_bytes
              << " eligible=" << (eligible ? 1 : 0) << " forks=" << executor_forks
              << " graph_nodes=" << graph->nodes() << "\n";
  }

  // Part B: Standalone cold-ring CUDA-graph microbenchmark simulating a ~10 us
  // low-BW compute window followed by a 2.45 MB F16 Float16Vec256 GEMV.
  constexpr std::int64_t kK = 5120;
  constexpr std::int64_t kN = 240;  // 2,457,600 B per weight matrix
  constexpr std::int64_t kExperts = 256;
  constexpr std::int64_t kUsed = 8;
  constexpr int kRing = 16;  // 16 * 2.45 MB = 39.3 MB > 24 MiB L2 (strictly cold)
  constexpr int kWindowOps = 3;
  constexpr int kReplays = 16;

  auto arena = Checked(TensorArena::Create(128));
  ggml_context* ctx = arena.context();

  const auto logits_h = Values(801, static_cast<std::size_t>(kExperts), 1.0F);
  const auto bias_h = Values(802, static_cast<std::size_t>(kExperts), 0.1F);
  const auto x_h = Values(803, static_cast<std::size_t>(kK), 0.25F);
  ggml_tensor* logits =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, 1), logits_h);
  ggml_tensor* bias =
      Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
  ggml_tensor* route = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x_h);

  std::vector<ggml_tensor*> weights(static_cast<std::size_t>(kRing));
  std::vector<ggml_tensor*> outputs_base(static_cast<std::size_t>(kRing));
  std::vector<ggml_tensor*> outputs_pref(static_cast<std::size_t>(kRing));
  for (int r = 0; r < kRing; ++r) {
    const auto w_h =
        Halves(900ULL + static_cast<std::uint64_t>(r), static_cast<std::size_t>(kK * kN), 0.25F);
    weights[static_cast<std::size_t>(r)] =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
    outputs_base[static_cast<std::size_t>(r)] =
        Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, weights[static_cast<std::size_t>(r)], x));
    outputs_pref[static_cast<std::size_t>(r)] =
        Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, weights[static_cast<std::size_t>(r)], x));
  }
  Finish();

  auto run_window = [&](LaunchContext& lc) -> std::expected<void, KernelFailure> {
    for (int w = 0; w < kWindowOps; ++w) {
      if (auto r = llmp::kernels::ggml::RunDsv4Route(lc, route); !r) return r;
    }
    return {};
  };

  auto window_graph = launch->Capture([&](LaunchContext& lc) -> std::expected<void, KernelFailure> {
    for (int r = 0; r < kRing; ++r) {
      if (auto res = run_window(lc); !res) return res;
    }
    return {};
  });
  ASSERT_TRUE(window_graph.has_value()) << window_graph.error().detail;

  auto baseline_graph =
      launch->Capture([&](LaunchContext& lc) -> std::expected<void, KernelFailure> {
        for (int r = 0; r < kRing; ++r) {
          if (auto res = run_window(lc); !res) return res;
          if (auto res =
                  llmp::kernels::ggml::MulMatBf16Vec(lc, outputs_base[static_cast<std::size_t>(r)]);
              !res) {
            return res;
          }
        }
        return {};
      });
  ASSERT_TRUE(baseline_graph.has_value()) << baseline_graph.error().detail;

  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto prefetch_graph =
      launch->Capture([&](LaunchContext& lc) -> std::expected<void, KernelFailure> {
        for (int r = 0; r < kRing; ++r) {
          const ggml_tensor* w_t = weights[static_cast<std::size_t>(r)];
          const std::array<llmp::kernels::ggml::L2PrefetchSpan, 1> spans{
              llmp::kernels::ggml::L2PrefetchSpan{.data = w_t->data, .bytes = ggml_nbytes(w_t)},
          };
          auto forked = llmp::kernels::ggml::ForkL2Prefetch(lc, spans);
          if (!forked) return std::unexpected(forked.error());
          auto res = run_window(lc);
          if (*forked) {
            auto joined = llmp::kernels::ggml::JoinL2Prefetch(lc);
            if (!res) return res;
            if (!joined) return joined;
          } else if (!res) {
            return res;
          }
          if (auto mm =
                  llmp::kernels::ggml::MulMatBf16Vec(lc, outputs_pref[static_cast<std::size_t>(r)]);
              !mm) {
            return mm;
          }
        }
        return {};
      });
  ASSERT_TRUE(prefetch_graph.has_value()) << prefetch_graph.error().detail;
  const std::uint64_t bench_forks = llmp::kernels::ggml::L2PrefetchForkCount();
  EXPECT_EQ(bench_forks, eligible ? static_cast<std::uint64_t>(kRing) : 0U);

  // Verify exact bit-for-bit output match across all kRing slots.
  ASSERT_TRUE(launch->Launch(*baseline_graph).has_value());
  ASSERT_TRUE(launch->Launch(*prefetch_graph).has_value());
  Finish();
  for (int r = 0; r < kRing; ++r) {
    const std::vector<float> ref = Download(outputs_base[static_cast<std::size_t>(r)]);
    const std::vector<float> got = Download(outputs_pref[static_cast<std::size_t>(r)]);
    ASSERT_EQ(got.size(), ref.size());
    for (std::size_t idx = 0; idx < ref.size(); ++idx) {
      ASSERT_EQ(got[idx], ref[idx]) << "slot=" << r << " idx=" << idx;
    }
  }

  // Warmup + interleaved ABBA CUDA-graph timing.
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(launch->Launch(*window_graph).has_value());
    ASSERT_TRUE(launch->Launch(*baseline_graph).has_value());
    ASSERT_TRUE(launch->Launch(*prefetch_graph).has_value());
  }
  Finish();

  cudaEvent_t ev0{};
  cudaEvent_t ev1{};
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  auto* const cu_stream = static_cast<cudaStream_t>(launch->native_stream().handle);

  auto measure_us = [&](const llmp::kernels::ggml::CapturedGraph& g) -> double {
    EXPECT_EQ(cudaEventRecord(ev0, cu_stream), cudaSuccess);
    for (int i = 0; i < kReplays; ++i) {
      EXPECT_TRUE(launch->Launch(g).has_value());
    }
    EXPECT_EQ(cudaEventRecord(ev1, cu_stream), cudaSuccess);
    Finish();
    float ms = 0.0F;
    EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kReplays * kRing);
  };

  const double window_us = measure_us(*window_graph);
  const double base_a = measure_us(*baseline_graph);
  const double pref_a = measure_us(*prefetch_graph);
  const double pref_b = measure_us(*prefetch_graph);
  const double base_b = measure_us(*baseline_graph);
  const double base_total_us = 0.5 * (base_a + base_b);
  const double pref_total_us = 0.5 * (pref_a + pref_b);
  const double base_gemv_us = std::max(0.01, base_total_us - window_us);
  const double pref_gemv_us = std::max(0.01, pref_total_us - window_us);
  const double gemv_speedup_pct = ((base_gemv_us - pref_gemv_us) / base_gemv_us) * 100.0;
  const double total_speedup_pct = ((base_total_us - pref_total_us) / base_total_us) * 100.0;

  std::cout << std::format(
      "Bench COLD CUDA-Graph L2Prefetch (2.45 MB F16 Float16Vec256, ring={}, forks={}): "
      "window={:.2f} us | baseline={:.2f} us (gemv={:.2f} us) | prefetch={:.2f} us "
      "(gemv={:.2f} us) | gemv_speedup={:.1f}% | total_speedup={:.1f}%\n",
      kRing, bench_forks, window_us, base_total_us, base_gemv_us, pref_total_us, pref_gemv_us,
      gemv_speedup_pct, total_speedup_pct);

  ASSERT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(ev1), cudaSuccess);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(GgmlOpsTest, L2PrefetchVerifyBatchAndScaledCap) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int cc = (100 * major) + (10 * minor);
  const Bytes lt_bytes = llmp::kernels::ggml::CublasHandle::UpstreamWorkspace(cc);
  void* lt_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&lt_ws, lt_bytes.value()), cudaSuccess);
  malloced_.push_back(lt_ws);
  auto cublas = llmp::kernels::ggml::CublasHandle::Create(
      0, *execution_, stream_, {.base = reinterpret_cast<std::uintptr_t>(lt_ws), .size = lt_bytes});
  ASSERT_TRUE(cublas.has_value()) << cublas.error().detail;
  auto launch_res =
      LaunchContext::Create(0, *execution_, stream_, {.base = 0, .size = Bytes(0)}, cublas->get());
  ASSERT_TRUE(launch_res.has_value()) << launch_res.error().detail;
  auto launch = std::move(*launch_res);
  const std::uint64_t l2_bytes = llmp::kernels::ggml::QueryL2PrefetchCacheBytes(launch->device());
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());
  const std::uint64_t max_bytes = llmp::kernels::ggml::L2PrefetchMaxWeightBytes(launch->device());
  const std::uint64_t expected_max =
      eligible
          ? std::min<std::uint64_t>(l2_bytes / 2, llmp::kernels::ggml::kL2PrefetchMaxWeightCapBytes)
          : 0U;
  EXPECT_EQ(max_bytes, expected_max);

  auto registry = llmp::execution::Registry::Create(llmp::kernels::ggml::Implementations());
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  // Verify batches must never fork. Use a 6.25 MiB F16 weight (5120 x 640 x 2 B) to also verify the
  // capability-scaled cap above the old 4 MiB limit on >= 16 MiB L2 devices.
  constexpr std::int64_t kK = 5120;
  constexpr std::int64_t kN = 640;  // 5120 * 640 * 2 = 6,553,600 B (6.25 MiB)
  constexpr std::int64_t kExperts = 256;
  constexpr std::int64_t kUsed = 8;

  for (const std::int64_t rows : {1, 4, 6, 8, 16, 17}) {
    auto arena = Checked(TensorArena::Create(32));
    ggml_context* ctx = arena.context();

    const auto logits_h = Values(901ULL + static_cast<std::uint64_t>(rows),
                                 static_cast<std::size_t>(kExperts * rows), 1.0F);
    const auto bias_h = Values(902, static_cast<std::size_t>(kExperts), 0.1F);
    const auto x_h = Values(903ULL + static_cast<std::uint64_t>(rows),
                            static_cast<std::size_t>(kK * rows), 0.25F);
    const auto w_h = Halves(904, static_cast<std::size_t>(kK * kN), 0.25F);

    ggml_tensor* logits = Place(Memory::kCudaMalloc,
                                ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, rows), logits_h);
    ggml_tensor* bias =
        Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
    ggml_tensor* route = Place(Memory::kCudaMalloc,
                               llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr,
                                                              kUsed, true, 0.0F, 1.0F));
    ggml_tensor* w =
        Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
    ggml_tensor* x =
        rows <= 16
            ? Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, rows), x_h)
            : Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, rows),
                    Halves(903ULL + static_cast<std::uint64_t>(rows),
                           static_cast<std::size_t>(kK * rows), 0.25F));
    ggml_tensor* y =
        Place(Memory::kCudaMalloc,
              rows <= 16 ? ggml_mul_mat(ctx, w, x) : llmp::kernels::ggml::GemmBf16(ctx, w, x));
    ASSERT_NE(route, nullptr);
    ASSERT_NE(y, nullptr);
    Finish();

    llmp::kernels::ggml::GraphPlan plan;
    plan.steps.push_back(llmp::kernels::ggml::PlanStep{
        .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
        .implementation = llmp::kernels::ggml::kDsv4RouteName,
        .nodes = {route},
    });
    plan.steps.push_back(llmp::kernels::ggml::PlanStep{
        .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
        .implementation = rows <= 4 ? llmp::kernels::ggml::kMulMatBf16Vec
                                    : (rows <= 16 ? llmp::kernels::ggml::kMulMatTensorCore
                                                  : llmp::kernels::ggml::kGemmBf16Name),
        .nodes = {y},
    });
    auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan);
    ASSERT_TRUE(bound.has_value()) << "rows=" << rows << ": " << bound.error().detail;

    // Eager run never forks.
    llmp::kernels::ggml::ResetL2PrefetchForkCount();
    auto eager_run = bound->Run(*launch);
    ASSERT_TRUE(eager_run.has_value()) << "rows=" << rows << ": " << eager_run.error().detail;
    Finish();
    EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), 0U) << "rows=" << rows;
    const std::vector<float> eager_y = Download(y);

    // CUDA-graph capture forks for one row when weight fits capability-scaled L2 cap.
    llmp::kernels::ggml::ResetL2PrefetchForkCount();
    auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
    ASSERT_TRUE(graph.has_value()) << "rows=" << rows << ": " << graph.error().detail;
    const std::uint64_t forks = llmp::kernels::ggml::L2PrefetchForkCount();
    const bool expect_fork = eligible && rows <= llmp::kernels::ggml::kL2PrefetchMaxBatchRows &&
                             ggml_nbytes(w) <= max_bytes;
    EXPECT_EQ(forks, expect_fork ? 1U : 0U)
        << "rows=" << rows << " l2_bytes=" << l2_bytes << " max_bytes=" << max_bytes;

    ASSERT_EQ(cudaMemset(y->data, 0, ggml_nbytes(y)), cudaSuccess);
    AwaitLegacySetup();
    ASSERT_TRUE(launch->Launch(*graph).has_value()) << "rows=" << rows;
    Finish();
    const std::vector<float> graph_y = Download(y);
    ASSERT_EQ(graph_y.size(), eager_y.size());
    for (std::size_t idx = 0; idx < eager_y.size(); ++idx) {
      ASSERT_EQ(graph_y[idx], eager_y[idx]) << "rows=" << rows << " mismatch at idx=" << idx;
    }
    std::cout << "L2Prefetch kVerify rows=" << rows
              << " weight_mib=" << (static_cast<double>(ggml_nbytes(w)) / (1024.0 * 1024.0))
              << " max_mib=" << (static_cast<double>(max_bytes) / (1024.0 * 1024.0))
              << " forks=" << forks << "\n";
  }
}

TEST_F(GgmlOpsTest, L2PrefetchForksWithRowInvariantStepAndSelectedCall) {
  auto launch_res = LaunchContext::Create(0, *execution_, stream_, {.base = 0, .size = Bytes(0)});
  ASSERT_TRUE(launch_res.has_value()) << launch_res.error().detail;
  auto launch = std::move(*launch_res);
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());

  struct MockBoundSelected final : llmp::kernels::BoundSelectedCall {
    const void* span_ptr = nullptr;
    std::size_t span_bytes = 0;
    std::expected<void, KernelFailure> Run(llmp::providers::NativeStream) const override {
      return {};
    }
    std::size_t PrefetchSpans(std::int64_t, std::uint64_t max_weight_bytes,
                              std::span<llmp::kernels::SelectedPrefetchSpan> out) const override {
      if (span_ptr == nullptr || span_bytes == 0 || out.empty()) return 0;
      out[0] = {
          .data = span_ptr,
          .bytes = static_cast<std::size_t>(std::min<std::uint64_t>(span_bytes, max_weight_bytes))};
      return 1;
    }
  };
  struct MockSelectedCall final : llmp::kernels::SelectedCall {
    const void* span_ptr = nullptr;
    std::size_t span_bytes = 0;
    MockSelectedCall(const void* p, std::size_t b)
        : llmp::kernels::SelectedCall(nullptr), span_ptr(p), span_bytes(b) {}
    std::uint64_t scratch_bytes() const override { return 0; }
    std::uint64_t host_bytes() const override { return 0; }
    std::uint64_t launches() const override { return 0; }
    bool capturable(const llmp::kernels::SelectedLaunch&) const override { return true; }
    std::expected<std::unique_ptr<llmp::kernels::BoundSelectedCall>, KernelFailure> Bind(
        const llmp::execution::Implementation&, llmp::kernels::SelectedLaunch&,
        llmp::kernels::SelectedWorkspace) const override {
      auto b = std::make_unique<MockBoundSelected>();
      b->span_ptr = span_ptr;
      b->span_bytes = span_bytes;
      return b;
    }
  };
  struct MockSelectedLaunch final : llmp::kernels::SelectedLaunch {
    explicit MockSelectedLaunch(llmp::providers::NativeStream s)
        : llmp::kernels::SelectedLaunch(nullptr, s) {}
    bool faulted() const override { return false; }
    bool capturable() const override { return true; }
    bool capturable(const llmp::kernels::SelectedCall&) const override { return true; }
  };

  auto impls = llmp::kernels::ggml::Implementations();
  llmp::execution::Implementation fake_sel;
  fake_sel.name = "test.selected.mock";
  fake_sel.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul);
  fake_sel.capability = llmp::execution::Capability{.capturable = true};
  impls.push_back(fake_sel);
  auto registry = llmp::execution::Registry::Create(std::move(impls));
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;
  const auto fake_sel_idx = registry->Find("test.selected.mock");
  ASSERT_TRUE(fake_sel_idx.has_value());
  const llmp::execution::Implementation* fake_sel_ptr = &registry->at(*fake_sel_idx);

  constexpr std::int64_t kK = 256;
  constexpr std::int64_t kN = 256;
  constexpr std::int64_t kTestRows = 4;
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 4;

  auto arena = Checked(TensorArena::Create(32));
  ggml_context* ctx = arena.context();
  const auto logits_h = Values(911, static_cast<std::size_t>(kExperts * kTestRows), 1.0F);
  const auto bias_h = Values(912, static_cast<std::size_t>(kExperts), 0.1F);
  const auto x_h = Values(913, static_cast<std::size_t>(kK * kTestRows), 0.25F);
  const auto w_h = Halves(914, static_cast<std::size_t>(kK * kN), 0.25F);

  ggml_tensor* logits = Place(
      Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, kTestRows), logits_h);
  ggml_tensor* bias =
      Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
  ggml_tensor* route1 = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* route2 = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* w = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
  ggml_tensor* x =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, kTestRows), x_h);
  ggml_tensor* y_rows = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w, x));
  ggml_tensor* sel_out_hit =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, kTestRows));
  ggml_tensor* sel_out_skip =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kN, kTestRows));
  Finish();

  // Graph has:
  //   0: kMulMatVecFRows (row-invariant step — must NOT disable graph-wide prefetch!)
  //   1: kDsv4RouteName (low-BW window)
  //   2: selected step returning 128 KiB span (must fork 1 prefetch!)
  //   3: kDsv4RouteName (low-BW window)
  //   4: selected step returning 0 spans (lookahead barrier, must NOT fork!)
  llmp::kernels::ggml::GraphPlan plan;
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = llmp::kernels::ggml::kMulMatVecFRows,
      .nodes = {y_rows},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route1},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = "test.selected.mock",
      .nodes = {sel_out_hit},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route2},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = "test.selected.mock",
      .nodes = {sel_out_skip},
  });

  std::vector<llmp::kernels::ggml::SelectedNode> selected;
  selected.push_back(llmp::kernels::ggml::SelectedNode{
      .tensor = sel_out_hit,
      .implementation = fake_sel_ptr,
      .call = std::make_unique<MockSelectedCall>(w->data, ggml_nbytes(w)),
  });
  selected.push_back(llmp::kernels::ggml::SelectedNode{
      .tensor = sel_out_skip,
      .implementation = fake_sel_ptr,
      .call = std::make_unique<MockSelectedCall>(nullptr, 0),
  });
  MockSelectedLaunch mock_launch(Checked(execution_->Submission(stream_)));

  auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan, selected, &mock_launch);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;

  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), eligible ? 1U : 0U);
  ASSERT_TRUE(launch->Launch(*graph).has_value());
  Finish();
}

TEST_F(GgmlOpsTest, L2PrefetchDeferredJoinAcrossIntermediateStepBitExact) {
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());

  auto arena = Checked(TensorArena::Create(32));
  ggml_context* ctx = arena.context();
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 256;  // 1024 * 256 * 2 = 512 KiB
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 4;

  const auto logits_h = Values(941, static_cast<std::size_t>(kExperts), 1.0F);
  const auto bias_h = Values(942, static_cast<std::size_t>(kExperts), 0.1F);
  const auto x_h = Values(943, static_cast<std::size_t>(kK), 0.25F);
  const auto w_h = Halves(944, static_cast<std::size_t>(kK * kN), 0.25F);

  ggml_tensor* logits =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, 1), logits_h);
  ggml_tensor* bias =
      Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
  ggml_tensor* route = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x_h);
  ggml_tensor* x_norm = Place(Memory::kCudaMalloc, ggml_rms_norm(ctx, x, 1e-5F));
  ggml_tensor* w = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
  ggml_tensor* y = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w, x_norm));
  ggml_tensor* y_out = Place(Memory::kCudaMalloc, ggml_rms_norm(ctx, y, 1e-5F));
  ASSERT_NE(route, nullptr);
  ASSERT_NE(x_norm, nullptr);
  ASSERT_NE(y, nullptr);
  ASSERT_NE(y_out, nullptr);
  Finish();

  auto registry = llmp::execution::Registry::Create(llmp::kernels::ggml::Implementations());
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;
  // Step 0: Dsv4Route (low-BW window) -> looks ahead past step 1 (rms_norm) to step 2 (bf16_vec)
  // and defers JoinL2Prefetch until after step 2 completes, before step 3.
  llmp::kernels::ggml::GraphPlan plan;
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
      .implementation = "ggml.rms_norm",
      .nodes = {x_norm},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = llmp::kernels::ggml::kMulMatBf16Vec,
      .nodes = {y},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
      .implementation = "ggml.rms_norm",
      .nodes = {y_out},
  });
  auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;

  ASSERT_TRUE(bound->Run(*launch).has_value());
  Finish();
  const std::vector<float> eager_y = Download(y_out);

  // BoundGraph::Run capture + replay.
  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), eligible ? 1U : 0U);
  ASSERT_EQ(cudaMemset(y->data, 0, ggml_nbytes(y)), cudaSuccess);
  ASSERT_EQ(cudaMemset(y_out->data, 0, ggml_nbytes(y_out)), cudaSuccess);
  AwaitLegacySetup();
  ASSERT_TRUE(launch->Launch(*graph).has_value());
  Finish();
  const std::vector<float> graph_y = Download(y_out);
  ASSERT_EQ(graph_y.size(), eager_y.size());
  for (std::size_t idx = 0; idx < eager_y.size(); ++idx) {
    ASSERT_EQ(graph_y[idx], eager_y[idx]) << "Run bit-exact mismatch at idx=" << idx;
  }

  // BoundGraph::RunSkipping capture + replay (skip trailing step 3).
  const std::array<std::size_t, 1> skip{3};
  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto skip_graph =
      launch->Capture([&](LaunchContext& lc) { return bound->RunSkipping(lc, skip); });
  ASSERT_TRUE(skip_graph.has_value()) << skip_graph.error().detail;
  EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), eligible ? 1U : 0U);
  ASSERT_EQ(cudaMemset(y->data, 0, ggml_nbytes(y)), cudaSuccess);
  AwaitLegacySetup();
  ASSERT_TRUE(launch->Launch(*skip_graph).has_value());
  Finish();
  const std::vector<float> skip_y = Download(y);
  const std::vector<float> eager_raw_y = [&] {
    EXPECT_TRUE(bound->RunSkipping(*launch, skip).has_value());
    Finish();
    return Download(y);
  }();
  ASSERT_EQ(skip_y.size(), eager_raw_y.size());
  for (std::size_t idx = 0; idx < eager_raw_y.size(); ++idx) {
    ASSERT_EQ(skip_y[idx], eager_raw_y[idx]) << "RunSkipping bit-exact mismatch at idx=" << idx;
  }
}

TEST_F(GgmlOpsTest, L2PrefetchExtendedLookaheadAndJoinBeforeConsumerBitExact) {
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());

  auto arena = Checked(TensorArena::Create(64));
  ggml_context* ctx = arena.context();
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 256;  // 1024 * 256 * 2 = 512 KiB
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 4;

  const auto logits_h = Values(951, static_cast<std::size_t>(kExperts), 1.0F);
  const auto bias_h = Values(952, static_cast<std::size_t>(kExperts), 0.1F);
  const auto x_h = Values(953, static_cast<std::size_t>(kK), 0.25F);
  const auto w1_h = Halves(954, static_cast<std::size_t>(kK * kN), 0.25F);
  const auto w2_h = Halves(955, static_cast<std::size_t>(kK * kN), 0.25F);

  ggml_tensor* logits =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, 1), logits_h);
  ggml_tensor* bias =
      Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
  ggml_tensor* route1 = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x_h);
  // 5 intermediate rms_norm steps between route1 (step 0) and y1 (step 6),
  // exercising lookahead distance 6 (> old kMaxLookahead = 4, <= new 8).
  ggml_tensor* cur = x;
  std::array<ggml_tensor*, 5> norms{};
  for (std::size_t k = 0; k < norms.size(); ++k) {
    cur = Place(Memory::kCudaMalloc, ggml_rms_norm(ctx, cur, 1e-5F));
    norms[k] = cur;
  }
  ggml_tensor* w1 =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w1_h);
  ggml_tensor* y1 = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w1, cur));
  ggml_tensor* route2 = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* w2 =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w2_h);
  ggml_tensor* y2 = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w2, cur));
  Finish();

  auto registry = llmp::execution::Registry::Create(llmp::kernels::ggml::Implementations());
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  llmp::kernels::ggml::GraphPlan plan;
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route1},
  });
  for (ggml_tensor* n : norms) {
    plan.steps.push_back(llmp::kernels::ggml::PlanStep{
        .operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
        .implementation = "ggml.rms_norm",
        .nodes = {n},
    });
  }
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = llmp::kernels::ggml::kMulMatBf16Vec,
      .nodes = {y1},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route2},
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = llmp::kernels::ggml::kMulMatBf16Vec,
      .nodes = {y2},
  });

  auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;

  ASSERT_TRUE(bound->Run(*launch).has_value());
  Finish();
  const std::vector<float> eager_y1 = Download(y1);
  const std::vector<float> eager_y2 = Download(y2);

  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), eligible ? 2U : 0U);

  ASSERT_EQ(cudaMemset(y1->data, 0, ggml_nbytes(y1)), cudaSuccess);
  ASSERT_EQ(cudaMemset(y2->data, 0, ggml_nbytes(y2)), cudaSuccess);
  AwaitLegacySetup();
  ASSERT_TRUE(launch->Launch(*graph).has_value());
  Finish();
  const std::vector<float> graph_y1 = Download(y1);
  const std::vector<float> graph_y2 = Download(y2);
  ASSERT_EQ(graph_y1, eager_y1);
  ASSERT_EQ(graph_y2, eager_y2);
}

TEST_F(GgmlOpsTest, L2PrefetchRunLanesRangeLookaheadIntoUnopenedRegionBitExact) {
  auto launch = Launcher();
  ASSERT_TRUE(launch);
  ASSERT_TRUE(launch->ConfigureLanes(1, Bytes(0)).has_value());
  const bool eligible = llmp::kernels::ggml::L2PrefetchDeviceEligible(launch->device());

  auto arena = Checked(TensorArena::Create(32));
  ggml_context* ctx = arena.context();
  constexpr std::int64_t kK = 1024;
  constexpr std::int64_t kN = 256;  // 1024 * 256 * 2 = 512 KiB
  constexpr std::int64_t kExperts = 64;
  constexpr std::int64_t kUsed = 4;

  const auto logits_h = Values(961, static_cast<std::size_t>(kExperts), 1.0F);
  const auto bias_h = Values(962, static_cast<std::size_t>(kExperts), 0.1F);
  const auto x_h = Values(963, static_cast<std::size_t>(kK), 0.25F);
  const auto w_h = Halves(964, static_cast<std::size_t>(kK * kN), 0.25F);

  ggml_tensor* logits =
      Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kExperts, 1), logits_h);
  ggml_tensor* bias =
      Place(Memory::kCudaMalloc, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kExperts), bias_h);
  ggml_tensor* route = Place(
      Memory::kCudaMalloc,
      llmp::kernels::ggml::Dsv4Route(ctx, logits, bias, nullptr, nullptr, kUsed, true, 0.0F, 1.0F));
  ggml_tensor* x = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kK, 1), x_h);
  ggml_tensor* x_norm = Place(Memory::kCudaMalloc, ggml_rms_norm(ctx, x, 1e-5F));
  ggml_tensor* w = Place(Memory::kCudaMalloc, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kK, kN), w_h);
  ggml_tensor* y = Place(Memory::kCudaMalloc, ggml_mul_mat(ctx, w, x));
  Finish();

  auto registry = llmp::execution::Registry::Create(llmp::kernels::ggml::Implementations());
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;

  // Step 0 (lane 0, outside region): Dsv4Route -> looks ahead into unopened region [1..2]
  // containing step 2 (lane 1, MulMatBf16Vec) and joins on lane 0 before fork() at step 1.
  llmp::kernels::ggml::GraphPlan plan;
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRoute),
      .implementation = llmp::kernels::ggml::kDsv4RouteName,
      .nodes = {route},
      .lane = 0,
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kRmsNorm),
      .implementation = "ggml.rms_norm",
      .nodes = {x_norm},
      .lane = 0,
  });
  plan.steps.push_back(llmp::kernels::ggml::PlanStep{
      .operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
      .implementation = llmp::kernels::ggml::kMulMatBf16Vec,
      .nodes = {y},
      .lane = 1,
  });
  plan.regions.push_back({.first = 1, .last = 2});

  auto bound = llmp::kernels::ggml::BoundGraph::Bind(*registry, plan);
  ASSERT_TRUE(bound.has_value()) << bound.error().detail;

  ASSERT_TRUE(bound->Run(*launch).has_value());
  Finish();
  const std::vector<float> eager_norm = Download(x_norm);
  const std::vector<float> eager_y = Download(y);

  llmp::kernels::ggml::ResetL2PrefetchForkCount();
  auto graph = launch->Capture([&](LaunchContext& lc) { return bound->Run(lc); });
  ASSERT_TRUE(graph.has_value()) << graph.error().detail;
  EXPECT_EQ(llmp::kernels::ggml::L2PrefetchForkCount(), eligible ? 1U : 0U);

  ASSERT_EQ(cudaMemset(x_norm->data, 0, ggml_nbytes(x_norm)), cudaSuccess);
  ASSERT_EQ(cudaMemset(y->data, 0, ggml_nbytes(y)), cudaSuccess);
  AwaitLegacySetup();
  ASSERT_TRUE(launch->Launch(*graph).has_value());
  Finish();
  const std::vector<float> graph_norm = Download(x_norm);
  const std::vector<float> graph_y = Download(y);
  ASSERT_EQ(graph_norm, eager_norm);
  ASSERT_EQ(graph_y, eager_y);
}

}  // namespace
