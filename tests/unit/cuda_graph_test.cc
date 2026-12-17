// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Decode graphs (D-090; kernels/ggml/launch.h Capture and Launch) on a GB10,
// over a small GGML plan on the paged node (tests/support/paged_node.h):
// the token's embedding row (get_rows), the unfused RMSNorm-mul, a Q8_0
// product (MMVQ, with pool scratch) and an F16 one (MMVF), their sum, RoPE
// and the write of the result into an F16 cache (set_rows). The token, its
// position and its cache cell vary per step as input data, copied from
// pinned staging inside the graph, as the DeepSeek runner's are.
// - A captured graph replays bit for bit what launching the plan step by
//   step computes, and the cache it writes is the same; so do the plan's
//   two products on concurrent lanes (graph_plan.h AssignLanes).
// - After full swaps A→B→A, with and without the handoff (A's cache written
//   back and restored, its weights paged in again into backing that is not
//   what they had), A's places are the pinned ones, and its graph, never
//   captured again, still replays bit for bit what a control that was never
//   swapped computes.
// - A capture that cannot be made is refused cleanly: the context is neither
//   faulted nor left capturing and runs as before; a graph replays only on
//   the context that captured it; a faulted context captures nothing.
// - RE-029: a graph of 1,500 kernels takes one entry of its stream's queue,
//   not 1,500 (the probe reports how many replays the stream holds).

#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "catalog/catalog.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "ggml.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/selected_operation.h"
#include "kernels/decode/selected_products.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "legacy_stream.h"
#include "paged_node.h"
#include "paged_programs.h"
#include "providers/device_runtime.h"
#include "scheduler/commands.h"
#include "scheduler/scheduler.h"

// GGML's error hook (ggml_support.cu), to leave an error pending.
void ggml_cuda_error(const char* stmt, const char* func, const char* file, int line,
                     const char* msg);

namespace {

using llmp::test_support::AwaitLegacySetup;

namespace kg = llmp::kernels::ggml;
namespace sc = llmp::scheduler;
namespace ts = llmp::test_support;
using llmp::base::Bytes;
using llmp::catalog::ExtentId;
using llmp::catalog::MemoryClass;
using llmp::catalog::Recovery;

// Binding checks descriptors only; these aligned, distinct addresses are never
// dereferenced or submitted. Repeated declarations must not cache their operands.
class GgmlBindingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto created = kg::TensorArena::Create(24);
    ASSERT_TRUE(created.has_value());
    arena_.emplace(std::move(*created));
  }
  ggml_tensor* Bind(ggml_tensor* tensor) {
    kg::TensorArena::Bind(tensor, next_);
    next_ += 65536;
    return tensor;
  }
  std::optional<kg::TensorArena> arena_;
  std::uint64_t next_ = 0x1000000000ULL;
};

TEST_F(GgmlBindingTest, RepeatedMixedWrappersCheckEveryOccurrenceAndEveryBind) {
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  auto* c = arena_->context();
  kg::GraphPlan plan;
  ggml_tensor *last_mul = nullptr, *last_add = nullptr;
  for (int i = 0; i < 2; ++i) {
    auto* x = Bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, 32, 2));
    auto* w = Bind(ggml_new_tensor_1d(c, GGML_TYPE_F32, 32));
    auto* norm = Bind(ggml_rms_norm(c, x, 1e-6f));
    auto* mul = Bind(ggml_mul(c, norm, w));
    auto* add = Bind(ggml_add(c, mul, x));
    plan.steps.push_back({.operation = llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMul),
                          .implementation = kg::kRmsNormMulFused,
                          .nodes = {norm, mul}});
    plan.steps.push_back({.operation = llmp::ir::Primitive(llmp::ir::Op::kAdd),
                          .implementation = kg::kAddName,
                          .nodes = {add}});
    last_mul = mul;
    last_add = add;
  }
  ASSERT_TRUE(kg::BoundGraph::Bind(*registry, plan).has_value());
  const auto rejected_at = [&](std::string_view step) {
    auto bound = kg::BoundGraph::Bind(*registry, plan);
    ASSERT_FALSE(bound.has_value());
    EXPECT_EQ(bound.error().error, kg::KernelError::kRejected);
    EXPECT_NE(bound.error().detail.find(step), std::string::npos);
  };
  last_mul->type = GGML_TYPE_I32;
  rejected_at("step 2");
  last_mul->type = GGML_TYPE_F32;
  plan.steps[2].nodes.pop_back();
  rejected_at("step 2: RMSNorm-mul takes two nodes");
  plan.steps[2].nodes.push_back(last_mul);
  last_add->type = GGML_TYPE_I32;
  rejected_at("step 3");
  last_add->type = GGML_TYPE_F32;
  plan.steps[3].nodes.clear();
  rejected_at("step 3");
  plan.steps[3].nodes.push_back(last_add);
  EXPECT_TRUE(kg::BoundGraph::Bind(*registry, plan).has_value());

  for (const auto name : {kg::kRmsNormMulFused, kg::kAddName}) {
    auto declarations = kg::Implementations();
    for (auto& declaration : declarations) {
      if (declaration.name == name) declaration.revision = "stale binding declaration";
    }
    auto stale = llmp::execution::Registry::Create(std::move(declarations));
    ASSERT_TRUE(stale.has_value());
    auto rejected = kg::BoundGraph::Bind(*stale, plan);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error().error, kg::KernelError::kRejected);
    EXPECT_TRUE(kg::BoundGraph::Bind(*registry, plan).has_value());
  }
}

TEST_F(GgmlBindingTest, RepeatedCublasWrapperStillChecksTheLaterLaneAndOperands) {
  auto registry = llmp::execution::Registry::Create(kg::Implementations());
  ASSERT_TRUE(registry.has_value());
  auto* c = arena_->context();
  kg::GraphPlan plan;
  ggml_tensor* last = nullptr;
  for (int i = 0; i < 2; ++i) {
    auto* w = Bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, 32, 16));
    auto* x = Bind(ggml_new_tensor_2d(c, GGML_TYPE_F32, 32, 2));
    last = Bind(ggml_mul_mat(c, w, x));
    plan.steps.push_back({.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
                          .implementation = kg::kMulMatCublas,
                          .nodes = {last}});
  }
  ASSERT_TRUE(kg::BoundGraph::Bind(*registry, plan).has_value());
  plan.steps[1].lane = 1;
  auto lane = kg::BoundGraph::Bind(*registry, plan);
  ASSERT_FALSE(lane.has_value());
  EXPECT_EQ(lane.error().error, kg::KernelError::kRejected);
  EXPECT_NE(lane.error().detail.find("step 1"), std::string::npos);
  EXPECT_NE(lane.error().detail.find("borrows cuBLAS"), std::string::npos);
  plan.steps[1].lane = 0;
  last->type = GGML_TYPE_I32;
  auto operands = kg::BoundGraph::Bind(*registry, plan);
  ASSERT_FALSE(operands.has_value());
  EXPECT_EQ(operands.error().error, kg::KernelError::kRejected);
  EXPECT_NE(operands.error().detail.find("step 1"), std::string::npos);
  last->type = GGML_TYPE_F32;
  EXPECT_TRUE(kg::BoundGraph::Bind(*registry, plan).has_value());
}

constexpr std::uint64_t kExtent = ts::kPagedExtent;
constexpr std::int64_t kWidth = 512;  // quantized rows are whole 512-element steps
constexpr std::int64_t kVocab = 64;
constexpr std::int64_t kOut = 512;
constexpr std::int64_t kHead = 64;
constexpr std::int64_t kCells = 16;
constexpr int kSteps = 12;  // at most kCells: each step writes its own cell
constexpr float kEps = 1e-6f;

// The weights' file: the table, the norm and the Q8_0 matrix in its first
// extent, the F16 matrix in its second.
constexpr std::uint64_t kTableAt = 0;      // F32 [kWidth, kVocab]
constexpr std::uint64_t kNormAt = 131072;  // F32 [kWidth]
constexpr std::uint64_t kQ8At = 135168;    // Q8_0 [kWidth, kOut]
constexpr std::uint64_t kF16At = kExtent;  // F16 [kWidth, kOut]
constexpr std::uint64_t kWeightBytes = 2 * kExtent;
// The activations region: the three inputs, then the computed tensors.
constexpr std::uint64_t kComputedAt = 1024;

void* Pointer(std::uint64_t address) {
  return reinterpret_cast<void*>(address);  // NOLINT(performance-no-int-to-ptr)
}
std::uint64_t Address(const void* pointer) { return reinterpret_cast<std::uintptr_t>(pointer); }

// Deterministic values in [-1, 1).
float Value(std::uint64_t seed, std::uint64_t i) {
  std::uint64_t x = (seed * 0x9E3779B97F4A7C15ULL) ^ (i + 0x632BE59BD9B4E019ULL);
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 29;
  return static_cast<float>(static_cast<double>(x >> 40) / static_cast<double>(1ULL << 23)) - 1.0f;
}

std::filesystem::path Scratch() {
  const char* scratch = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  std::filesystem::path directory = scratch != nullptr
                                        ? std::filesystem::path(scratch)
                                        : std::filesystem::path(::testing::TempDir());
  std::filesystem::create_directories(directory);
  return directory;
}

// An unnamed direct-I/O file holding `bytes` (a multiple of 4 KiB).
int DirectFile(const std::vector<std::byte>& bytes) {
  const int fd = ::open(Scratch().c_str(), O_TMPFILE | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
  if (fd < 0 || bytes.empty()) {
    return fd;
  }
  auto* aligned =
      static_cast<std::byte*>(std::aligned_alloc(4096, bytes.size()));  // NOLINT(*-no-malloc)
  std::memcpy(aligned, bytes.data(), bytes.size());
  const ssize_t written = ::pwrite(fd, aligned, bytes.size(), 0);
  std::free(aligned);  // NOLINT(cppcoreguidelines-no-malloc)
  if (std::cmp_not_equal(written, bytes.size())) {
    (void)::close(fd);
    return -1;
  }
  return fd;
}

sc::PageSource Landed(int fd, std::uint64_t offset, std::uint64_t address,
                      llmp::providers::ReservationId reservation, std::uint64_t at,
                      std::size_t allocation_class, bool write_back) {
  return sc::PageSource{.read = {.fd = fd, .offset = offset, .memory = nullptr, .length = kExtent},
                        .landed = true,
                        .destination = address,
                        .backing = sc::BackingPlace{.reservation = reservation,
                                                    .offset = Bytes(at),
                                                    .size = Bytes(kExtent),
                                                    .allocation_class = allocation_class},
                        .write_back = write_back};
}

enum class Mode : std::uint8_t { kEager, kCapture, kReplay };

// Step 0 launch by launch, step 1 captured, the later steps replayed.
Mode ModeOf(int k) {
  if (k == 0) {
    return Mode::kEager;
  }
  return k == 1 ? Mode::kCapture : Mode::kReplay;
}

// What a capture or a replay returned, kept past the job.
struct Outcome {
  bool ran = false;   // the call was made
  bool made = false;  // it succeeded
  kg::KernelFailure failure{};
};
template <typename T>
Outcome OutcomeOf(const std::expected<T, kg::KernelFailure>& result) {
  Outcome outcome{.ran = true, .made = result.has_value()};
  if (!result) {
    outcome.failure = result.error();
  }
  return outcome;
}

// Model A: the plan above over two weight extents and a one-extent cache,
// both at pinned places (D-090), on stream 0.
class GraphModel final : public ts::PagedModel {
 public:
  explicit GraphModel(ts::PagedNode& node) : node_(node) {}

  void Setup() {
    std::vector<std::byte> file(kWeightBytes);
    const auto put = [&](std::uint64_t at, const void* data, std::size_t bytes) {
      std::memcpy(file.data() + at, data, bytes);
    };
    std::vector<float> table(static_cast<std::size_t>(kWidth * kVocab));
    for (std::size_t i = 0; i < table.size(); ++i) {
      table[i] = Value(1, i) * 3.0f;
    }
    put(kTableAt, table.data(), table.size() * sizeof(float));
    std::vector<float> norm(static_cast<std::size_t>(kWidth));
    for (std::size_t i = 0; i < norm.size(); ++i) {
      norm[i] = Value(2, i) + 1.0f;
    }
    put(kNormAt, norm.data(), norm.size() * sizeof(float));
    std::vector<float> matrix(static_cast<std::size_t>(kWidth * kOut));
    for (std::size_t i = 0; i < matrix.size(); ++i) {
      matrix[i] = Value(3, i) * 0.1f;
    }
    std::vector<std::byte> q8(ggml_row_size(GGML_TYPE_Q8_0, kWidth) * kOut);
    ASSERT_EQ(
        ggml_quantize_chunk(GGML_TYPE_Q8_0, matrix.data(), q8.data(), 0, kOut, kWidth, nullptr),
        q8.size());
    ASSERT_LE(kQ8At + q8.size(), kExtent);
    put(kQ8At, q8.data(), q8.size());
    std::vector<ggml_fp16_t> f16(static_cast<std::size_t>(kWidth * kOut));
    for (std::size_t i = 0; i < f16.size(); ++i) {
      f16[i] = ggml_fp32_to_fp16(Value(4, i) * 0.1f);
    }
    put(kF16At, f16.data(), f16.size() * sizeof(ggml_fp16_t));
    fd_ = DirectFile(file);
    ASSERT_GE(fd_, 0);
    spill_ = DirectFile({});
    ASSERT_GE(spill_, 0);

    auto& memory = node_.memory();
    place_ = memory.Reserve(Bytes(kWeightBytes)).value();
    base_ = memory.RangeOf(place_).value().base;
    for (std::uint32_t i = 0; i < kWeightBytes / kExtent; ++i) {
      weights_.push_back(node_.catalog()
                             .AddExtent({.domain = node_.domain(),
                                         .memory_class = MemoryClass::kWeights,
                                         .recovery = Recovery::kFromArtifact,
                                         .size = Bytes(kExtent),
                                         .content = {.artifact = {7}, .group = 0, .chunk = i}})
                             .value());
    }
    ASSERT_TRUE(node_
                    .MapResident(cache_, "the cache", kOut * kCells * sizeof(ggml_fp16_t),
                                 llmp::providers::BackingKind::kDevice, MemoryClass::kLiveState,
                                 Recovery::kPreserve, 0)
                    .has_value());
    auto staging = node_.Pinned(std::uint64_t{64} * 1024, 0, staging_);
    ASSERT_TRUE(staging.has_value());
    staging_bytes_ = static_cast<std::byte*>(*staging);
  }

  // Sources, the places pinned, the closure; after Start, before Run.
  void Register() {
    for (std::size_t i = 0; i < weights_.size(); ++i) {
      sources_.push_back(Landed(fd_, i * kExtent, base_ + (i * kExtent), place_, i * kExtent,
                                node_.device_class(), false));
      ASSERT_TRUE(node_.scheduler().SetSource(weights_[i], sources_.back()).has_value());
    }
    sources_.push_back(Landed(spill_, 0, cache_.base, cache_.reservation, 0, node_.device_class(),
                              /*write_back=*/true));
    ASSERT_TRUE(node_.scheduler().SetSource(cache_.extents.at(0), sources_.back()).has_value());
    cache_.backings.clear();  // the VMM lane's from now on
    ASSERT_TRUE(node_.scheduler().PinPlaces(managed_extents()).has_value());
    std::vector<ExtentId> all = managed_extents();
    for (const ts::Mapped* mapped : {&node_.activations(), &node_.pool()}) {
      all.insert(all.end(), mapped->extents.begin(), mapped->extents.end());
    }
    all.insert(all.end(), staging_.begin(), staging_.end());
    closure_ = node_.catalog().ClosureOfExtents(all).value();
    fence_ = node_.catalog().ClosureOfExtents(staging_).value();
  }

  // The launch context, the graph, its plan, bound; after Run.
  void Bind() {
    const std::uint64_t pool = node_.pool().base;
    const std::uint64_t pool_bytes = node_.pool().bytes;
    ASSERT_TRUE(node_
                    .Job(
                        fence_,
                        [&](llmp::providers::NativeStream) {
                          auto launch =
                              kg::LaunchContext::Create(0, node_.execution(), node_.stream(0),
                                                        {.base = pool, .size = Bytes(pool_bytes)});
                          if (!launch) {
                            return sc::JobResult::kNotStarted;
                          }
                          launch_ = std::move(*launch);
                          return sc::JobResult::kQueued;
                        },
                        "making the launch context", 0)
                    .has_value());
    ASSERT_NE(launch_, nullptr);
    auto registry = llmp::execution::Registry::Create(kg::Implementations());
    ASSERT_TRUE(registry.has_value());
    registry_ = std::make_unique<llmp::execution::Registry>(std::move(*registry));
    auto arena = kg::TensorArena::Create(32);
    ASSERT_TRUE(arena.has_value());
    arena_.emplace(std::move(*arena));
    ggml_context* c = arena_->context();
    const std::uint64_t act = node_.activations().base;
    ids_ = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    pos_ = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
    cell_ = ggml_new_tensor_1d(c, GGML_TYPE_I64, 1);
    kg::TensorArena::Bind(ids_, act);
    kg::TensorArena::Bind(pos_, act + 256);
    kg::TensorArena::Bind(cell_, act + 512);
    ggml_tensor* table = ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, kVocab);
    ggml_tensor* norm = ggml_new_tensor_1d(c, GGML_TYPE_F32, kWidth);
    ggml_tensor* wq = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, kWidth, kOut);
    ggml_tensor* wf = ggml_new_tensor_2d(c, GGML_TYPE_F16, kWidth, kOut);
    ggml_tensor* cache = ggml_new_tensor_2d(c, GGML_TYPE_F16, kOut, kCells);
    kg::TensorArena::Bind(table, base_ + kTableAt);
    kg::TensorArena::Bind(norm, base_ + kNormAt);
    kg::TensorArena::Bind(wq, base_ + kQ8At);
    kg::TensorArena::Bind(wf, base_ + kF16At);
    kg::TensorArena::Bind(cache, cache_.base);
    ggml_tensor* x = ggml_get_rows(c, table, ids_);
    ggml_tensor* n = ggml_rms_norm(c, x, kEps);
    ggml_tensor* s = ggml_mul(c, n, norm);
    ggml_tensor* q = ggml_mul_mat(c, wq, s);
    ggml_tensor* f = ggml_mul_mat(c, wf, s);
    ggml_tensor* a = ggml_add(c, q, f);
    // The sum against every cell of the cache: what earlier steps wrote,
    // restored after a swap, is read.
    scores_ = ggml_mul_mat(c, cache, a);
    ggml_tensor* heads = ggml_reshape_3d(c, a, kHead, kOut / kHead, 1);
    out_ = ggml_rope(c, heads, pos_, static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX);
    ggml_tensor* rows = ggml_reshape_2d(c, out_, kOut, 1);
    ggml_tensor* write = ggml_set_rows(c, cache, rows, cell_);
    nodes_ = {x, n, s, q, f, a, scores_, heads, out_, rows, write};
    q_ = q;
    f_ = f;
    sum_ = a;
    std::uint64_t next_act = act + kComputedAt;
    for (ggml_tensor* node : nodes_) {
      if (node->view_src == nullptr && node->data == nullptr) {
        kg::TensorArena::Bind(node, next_act);
        next_act += (ggml_nbytes(node) + 255) / 256 * 256 + 256;
      }
    }
    kg::BindViews(nodes_);
    ASSERT_LT(Address(out_->data) + ggml_nbytes(out_), act + node_.activations().bytes);
    kg::GraphPlan plan;
    plan.steps = {
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kGetRows),
         .implementation = kg::kGetRowsName,
         .nodes = {x}},
        {.operation = llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMul),
         .implementation = kg::kRmsNormMulUnfused,
         .nodes = {n, s}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
         .implementation = kg::kMulMatVecQ,
         .nodes = {q}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
         .implementation = kg::kMulMatVector,
         .nodes = {f}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kAdd),
         .implementation = kg::kAddName,
         .nodes = {a}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kMatMul),
         .implementation = kg::kMulMatVector,
         .nodes = {scores_}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kRope),
         .implementation = kg::kRopeName,
         .nodes = {out_}},
        {.operation = llmp::ir::Primitive(llmp::ir::Op::kCacheStore),
         .implementation = kg::kSetRowsName,
         .nodes = {write}},
    };
    steps_ = plan.steps.size();
    auto scratch = kg::PlanScratch(*launch_, plan);
    ASSERT_TRUE(scratch.has_value());
    EXPECT_GT(*scratch, 0U);  // MMVQ's quantized activations: pool addresses in the graph
    ASSERT_LE(*scratch, pool_bytes);
    auto bound = kg::BoundGraph::Bind(*registry_, plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    bound_.emplace(std::move(*bound));
    plan_ = std::move(plan);
  }

  // Concurrent lanes (graph_plan.h AssignLanes; executor.h BoundGraph::Run):
  // the Q8_0 product on lane 1, the F16 one on lane 2 and their sum on the
  // stream, one region; the context's lanes made, the plan bound again and
  // any graph dropped, so the next capture records the lanes' fork and join.
  void UseLanes() {
    if (!plan_.has_value()) {
      FAIL() << "the plan is bound first";
    }
    kg::GraphPlan lanes = *plan_;
    kg::AssignLanes(lanes, {{q_, {.lane = 1, .region = 1}},
                            {f_, {.lane = 2, .region = 1}},
                            {sum_, {.lane = 0, .region = 1}}});
    ASSERT_EQ(lanes.regions.size(), 1U);
    auto lane_scratch = kg::PlanLaneScratch(*launch_, lanes);
    ASSERT_TRUE(lane_scratch.has_value());
    EXPECT_GT(*lane_scratch, 0U);  // MMVQ's quantized activations, from lane 1's pool
    ASSERT_TRUE(node_
                    .Job(
                        fence_,
                        [&](llmp::providers::NativeStream) {
                          return launch_->ConfigureLanes(kg::kMaxLanes, Bytes(*lane_scratch))
                                     ? sc::JobResult::kQueued
                                     : sc::JobResult::kNotStarted;
                        },
                        "making the lanes", 0)
                    .has_value());
    ASSERT_EQ(launch_->lanes(), kg::kMaxLanes);
    auto scratch = kg::PlanScratch(*launch_, lanes);
    ASSERT_TRUE(scratch.has_value());
    ASSERT_LE(*scratch, launch_->scratch_size(0).value());
    auto bound = kg::BoundGraph::Bind(*registry_, lanes);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    EXPECT_TRUE(bound->has_lanes());
    graph_.reset();
    bound_.emplace(std::move(*bound));
  }

  // One step: the token, position and cell of step k staged, then copied,
  // run and the output copied out, launch by launch, captured then
  // replayed, or replayed. The output, bit patterns.
  std::expected<std::vector<std::uint32_t>, std::string> Step(int k, Mode mode) {
    std::string failed;
    auto job = [&, k, mode](llmp::providers::NativeStream native) -> sc::JobResult {
      auto* const stream = static_cast<cudaStream_t>(native.handle);
      const auto token = static_cast<std::int32_t>(((k * 7) + 3) % kVocab);
      const std::int32_t position = k;
      const std::int64_t cell = k % kCells;
      std::memcpy(staging_bytes_, &token, sizeof(token));
      std::memcpy(staging_bytes_ + 256, &position, sizeof(position));
      std::memcpy(staging_bytes_ + 512, &cell, sizeof(cell));
      const auto queue = [&](kg::LaunchContext& launch) -> std::expected<void, kg::KernelFailure> {
        for (const auto& [tensor, at] : std::array<std::pair<ggml_tensor*, std::uint64_t>, 3>{
                 {{ids_, 0}, {pos_, 256}, {cell_, 512}}}) {
          if (cudaMemcpyAsync(tensor->data, staging_bytes_ + at, ggml_nbytes(tensor),
                              cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return std::unexpected(
                kg::KernelFailure{.error = kg::KernelError::kUnknown, .detail = "an input copy"});
          }
        }
        if (auto r = bound_->Run(launch); !r) {
          return r;
        }
        if (cudaMemcpyAsync(staging_bytes_ + 4096, out_->data, ggml_nbytes(out_),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(staging_bytes_ + 4096 + ggml_nbytes(out_), scores_->data,
                            ggml_nbytes(scores_), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return std::unexpected(
              kg::KernelFailure{.error = kg::KernelError::kUnknown, .detail = "the output copy"});
        }
        return {};
      };
      std::expected<void, kg::KernelFailure> ran;
      if (mode == Mode::kCapture) {
        auto captured = launch_->Capture(queue);
        if (!captured) {
          failed = "capture: " + captured.error().detail;
          return captured.error().error == kg::KernelError::kUnknown ? sc::JobResult::kUnknown
                                                                     : sc::JobResult::kNotStarted;
        }
        graph_.emplace(std::move(*captured));
        ++captures_;
      }
      ran = mode == Mode::kEager ? queue(*launch_) : launch_->Launch(graph_.value());
      if (!ran) {
        failed = ran.error().detail;
        return ran.error().error == kg::KernelError::kUnknown ? sc::JobResult::kUnknown
                                                              : sc::JobResult::kFailed;
      }
      return sc::JobResult::kQueued;
    };
    if (auto r = node_.Job(closure_, std::move(job), "a step", 0); !r || !failed.empty()) {
      return std::unexpected(failed.empty() ? r.error() : failed);
    }
    std::vector<std::uint32_t> bits(static_cast<std::size_t>(kOut + kCells));
    std::memcpy(bits.data(), staging_bytes_ + 4096, bits.size() * sizeof(float));
    return bits;
  }

  // The cache's bytes, read back.
  std::vector<std::uint16_t> Cache() {
    const std::uint64_t bytes = kOut * kCells * sizeof(ggml_fp16_t);
    std::byte* at = staging_bytes_ + 8192;
    const std::uint64_t base = cache_.base;
    EXPECT_TRUE(node_
                    .Job(
                        closure_,
                        [=](llmp::providers::NativeStream native) {
                          return cudaMemcpyAsync(at, Pointer(base), bytes, cudaMemcpyDeviceToHost,
                                                 static_cast<cudaStream_t>(native.handle)) ==
                                         cudaSuccess
                                     ? sc::JobResult::kQueued
                                     : sc::JobResult::kUnknown;
                        },
                        "reading the cache", 0)
                    .has_value());
    std::vector<std::uint16_t> cache(bytes / sizeof(std::uint16_t));
    std::memcpy(cache.data(), at, bytes);
    return cache;
  }

  void ClearCache() {
    const std::uint64_t base = cache_.base;
    EXPECT_TRUE(node_
                    .Job(
                        closure_,
                        [=](llmp::providers::NativeStream native) {
                          return cudaMemsetAsync(Pointer(base), 0, kExtent,
                                                 static_cast<cudaStream_t>(native.handle)) ==
                                         cudaSuccess
                                     ? sc::JobResult::kQueued
                                     : sc::JobResult::kUnknown;
                        },
                        "clearing the cache", 0)
                    .has_value());
  }

  // Every managed extent is at the place registered for it, and pinned.
  bool AtItsPlaces() {
    bool same = true;
    EXPECT_TRUE(node_
                    .Call(
                        [&]() -> ts::Status {
                          const std::vector<ExtentId> managed = managed_extents();
                          for (std::size_t i = 0; i < managed.size(); ++i) {
                            const sc::PageSource* now = node_.scheduler().SourceOf(managed[i]);
                            same = same && now != nullptr && sc::SamePlace(*now, sources_.at(i)) &&
                                   node_.scheduler().PlacePinned(managed[i]);
                          }
                          return {};
                        },
                        "checking the places")
                    .has_value());
    return same;
  }

  // What is mapped at each managed extent's place now (with the lanes idle).
  std::vector<std::optional<llmp::providers::BackingId>> Backings() {
    std::vector<std::optional<llmp::providers::BackingId>> out;
    out.reserve(weights_.size() + 1);
    for (std::size_t i = 0; i < weights_.size(); ++i) {
      out.push_back(node_.memory().MappedAt(place_, Bytes(i * kExtent)));
    }
    out.push_back(node_.memory().MappedAt(cache_.reservation, Bytes(0)));
    return out;
  }

  kg::LaunchContext& launch() { return *launch_; }
  const kg::CapturedGraph* graph() const { return graph_ ? &*graph_ : nullptr; }
  bool captured() const { return graph_.has_value(); }
  int captures() const { return captures_; }
  std::size_t steps() const { return steps_; }
  const llmp::catalog::Closure& closure() const { return closure_; }
  std::vector<ExtentId> weights() const { return weights_; }
  std::vector<ExtentId> all_out() const { return managed_extents(); }

  std::uint32_t stream() const override { return 0; }
  const llmp::catalog::Closure& fence_closure() const override { return fence_; }
  std::vector<ExtentId> managed_extents() const override {
    std::vector<ExtentId> all = weights_;
    all.push_back(cache_.extents.at(0));
    return all;
  }
  ts::Status Release() override {
    graph_.reset();  // before the context, and before its memory goes
    bound_.reset();
    launch_.reset();
    auto& memory = node_.memory();
    const bool freed =
        memory.Free(place_).has_value() && memory.Free(cache_.reservation).has_value();
    for (const int fd : {fd_, spill_}) {
      if (fd >= 0) {
        (void)::close(fd);
      }
    }
    return freed ? ts::Status{} : std::unexpected("a place still has mappings");
  }

 private:
  ts::PagedNode& node_;
  int fd_ = -1;
  int spill_ = -1;
  llmp::providers::ReservationId place_;
  std::uint64_t base_ = 0;
  std::vector<ExtentId> weights_;
  ts::Mapped cache_;
  std::vector<sc::PageSource> sources_;  // by managed extent
  std::vector<ExtentId> staging_;
  std::byte* staging_bytes_ = nullptr;
  llmp::catalog::Closure closure_;
  llmp::catalog::Closure fence_;
  std::unique_ptr<llmp::execution::Registry> registry_;
  std::optional<kg::TensorArena> arena_;
  std::vector<ggml_tensor*> nodes_;
  ggml_tensor* ids_ = nullptr;
  ggml_tensor* pos_ = nullptr;
  ggml_tensor* cell_ = nullptr;
  ggml_tensor* out_ = nullptr;
  ggml_tensor* scores_ = nullptr;
  ggml_tensor* q_ = nullptr;
  ggml_tensor* f_ = nullptr;
  ggml_tensor* sum_ = nullptr;
  std::optional<kg::GraphPlan> plan_;
  std::size_t steps_ = 0;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::optional<kg::BoundGraph> bound_;
  std::optional<kg::CapturedGraph> graph_;  // destroyed before launch_
  int captures_ = 0;
};

// Model B: three weight extents, which a swap to it pages in.
class OtherModel final : public ts::PagedModel {
 public:
  explicit OtherModel(ts::PagedNode& node) : node_(node) {}

  void Setup() {
    std::vector<std::byte> file(3 * kExtent);
    for (std::size_t i = 0; i < file.size(); ++i) {
      file[i] = static_cast<std::byte>((i * 13) + 5);
    }
    fd_ = DirectFile(file);
    ASSERT_GE(fd_, 0);
    place_ = node_.memory().Reserve(Bytes(file.size())).value();
    base_ = node_.memory().RangeOf(place_).value().base;
    for (std::uint32_t i = 0; i < 3; ++i) {
      weights_.push_back(node_.catalog()
                             .AddExtent({.domain = node_.domain(),
                                         .memory_class = MemoryClass::kWeights,
                                         .recovery = Recovery::kFromArtifact,
                                         .size = Bytes(kExtent),
                                         .content = {.artifact = {8}, .group = 0, .chunk = i}})
                             .value());
    }
    auto staging = node_.Pinned(4096, 1, staging_);
    ASSERT_TRUE(staging.has_value());
  }
  void Register() {
    for (std::size_t i = 0; i < weights_.size(); ++i) {
      ASSERT_TRUE(
          node_.scheduler()
              .SetSource(weights_[i], Landed(fd_, i * kExtent, base_ + (i * kExtent), place_,
                                             i * kExtent, node_.device_class(), false))
              .has_value());
    }
    closure_ = node_.catalog().ClosureOfExtents(weights_).value();
    fence_ = node_.catalog().ClosureOfExtents(staging_).value();
  }
  const llmp::catalog::Closure& closure() const { return closure_; }
  std::vector<ExtentId> weights() const { return weights_; }

  std::uint32_t stream() const override { return 1; }
  const llmp::catalog::Closure& fence_closure() const override { return fence_; }
  std::vector<ExtentId> managed_extents() const override { return weights_; }
  ts::Status Release() override {
    const bool freed = node_.memory().Free(place_).has_value();
    if (fd_ >= 0) {
      (void)::close(fd_);
    }
    return freed ? ts::Status{} : std::unexpected("B's place still has mappings");
  }

 private:
  ts::PagedNode& node_;
  int fd_ = -1;
  llmp::providers::ReservationId place_;
  std::uint64_t base_ = 0;
  std::vector<ExtentId> weights_;
  std::vector<ExtentId> staging_;
  llmp::catalog::Closure closure_;
  llmp::catalog::Closure fence_;
};

// A node with A and B, under a budget that holds only one of them.
class CudaGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_TRUE(node_.Open().has_value());
    a_.Setup();
    b_.Setup();
    ASSERT_TRUE(node_.MapWorkspace(kExtent, kExtent).has_value());
    const std::uint64_t fixed = node_.catalog().OccupancyOf(node_.domain()).Total().value();
    ASSERT_TRUE(node_.Start(Bytes(fixed + (3 * kExtent))).has_value());
    a_.Register();
    b_.Register();
    node_.Run();
    std::vector<ts::LoadStats> log;
    ASSERT_TRUE(node_.Load(a_.weights(), "A's weights", log).has_value());
    a_.Bind();
  }
  void TearDown() override {
    const std::array<ts::PagedModel*, 2> models = {&a_, &b_};
    const ts::Status finished = node_.TearDown(models);
    EXPECT_TRUE(finished.has_value()) << finished.error();
  }

  // Waits until no eviction is left (backing no load took, released).
  void Settle() {
    std::size_t left = 1;
    for (int i = 0; i < 5000 && left > 0; ++i) {
      ASSERT_TRUE(node_
                      .Call(
                          [&]() -> ts::Status {
                            left = node_.scheduler().evictions();
                            return {};
                          },
                          "counting evictions")
                      .has_value());
    }
    ASSERT_EQ(left, 0U);
  }

  // Every step launch by launch from a cleared cache: the outputs, and the
  // cache at the end.
  std::vector<std::vector<std::uint32_t>> Control(std::vector<std::uint16_t>& cache) {
    a_.ClearCache();
    std::vector<std::vector<std::uint32_t>> outputs;
    for (int k = 0; k < kSteps; ++k) {
      auto out = a_.Step(k, Mode::kEager);
      EXPECT_TRUE(out.has_value()) << out.error();
      outputs.push_back(out.value_or(std::vector<std::uint32_t>{}));
    }
    cache = a_.Cache();
    return outputs;
  }

  ts::PagedNode node_{{.compute_streams = 2, .slots = 4, .inline_lanes = false, .coalesce = false}};
  GraphModel a_{node_};
  OtherModel b_{node_};
};

// A captured graph replays bit for bit what launching the plan computes,
// step after step, as the token, position and cell change.
TEST_F(CudaGraphTest, AReplayEqualsTheStepLaunchedLaunchByLaunch) {
  std::vector<std::uint16_t> control_cache;
  const auto control = Control(control_cache);
  ASSERT_EQ(control.size(), static_cast<std::size_t>(kSteps));
  EXPECT_NE(control[1], control[2]);  // the inputs vary, and so do the outputs

  a_.ClearCache();
  for (int k = 0; k < kSteps; ++k) {
    auto out = a_.Step(k, ModeOf(k));
    ASSERT_TRUE(out.has_value()) << "step " << k << ": " << out.error();
    EXPECT_EQ(*out, control[static_cast<std::size_t>(k)]) << "step " << k;
  }
  EXPECT_EQ(a_.Cache(), control_cache);
  EXPECT_EQ(a_.captures(), 1);
  // The plan's kernels (MMVQ quantizes first) and the five copies, as one
  // graph.
  const kg::CapturedGraph* graph = a_.graph();
  ASSERT_NE(graph, nullptr);
  EXPECT_GE(graph->nodes(), a_.steps() + 5);
  std::println(
      "graph: {} nodes for {} plan steps; captured in {:.1f} us, instantiated and "
      "uploaded in {:.1f} us",
      graph->nodes(), a_.steps(), graph->capture_seconds() * 1e6,
      graph->instantiate_seconds() * 1e6);
}

// Concurrent lanes compute bit for bit what the stream alone computes,
// launch by launch, captured (the lanes' fork and join in the graph) and
// replayed, and the cache they write is the same.
TEST_F(CudaGraphTest, LanesComputeWhatTheStreamAloneComputes) {
  std::vector<std::uint16_t> control_cache;
  const auto control = Control(control_cache);
  ASSERT_EQ(control.size(), static_cast<std::size_t>(kSteps));
  a_.UseLanes();
  a_.ClearCache();
  for (int k = 0; k < kSteps; ++k) {
    auto out = a_.Step(k, ModeOf(k));
    ASSERT_TRUE(out.has_value()) << "step " << k << ": " << out.error();
    EXPECT_EQ(*out, control[static_cast<std::size_t>(k)]) << "step " << k;
  }
  EXPECT_EQ(a_.Cache(), control_cache);
  EXPECT_EQ(a_.captures(), 1);
  EXPECT_FALSE(a_.launch().faulted());
}

// A→B→A twice, with the handoff and without: A's cache written back and
// restored, its weights paged in again, the second time into backing
// created anew. A's places are the pinned ones, and the graph captured
// before the swaps, never captured again, replays bit for bit what the
// never-swapped control computes.
TEST_F(CudaGraphTest, AGraphReplaysAfterSwapsThatRestoreEveryAddress) {
  std::vector<std::uint16_t> control_cache;
  const auto control = Control(control_cache);
  a_.ClearCache();
  int k = 0;
  const auto steps = [&](int until) {
    for (; k < until; ++k) {
      auto out = a_.Step(k, ModeOf(k));
      ASSERT_TRUE(out.has_value()) << "step " << k << ": " << out.error();
      EXPECT_EQ(*out, control[static_cast<std::size_t>(k)]) << "step " << k;
    }
  };
  steps(4);
  for (const bool handoff : {true, false}) {
    Settle();
    const auto before = a_.Backings();
    for (const auto& backing : before) {
      ASSERT_TRUE(backing.has_value());
    }
    ts::SwapReport out;
    ASSERT_TRUE(node_.Swap(a_.all_out(), b_.closure(), handoff, out).has_value());
    Settle();
    for (const auto& backing : a_.Backings()) {
      EXPECT_FALSE(backing.has_value());  // A's places are empty while B is resident
    }
    ts::SwapReport back;
    ASSERT_TRUE(node_.Swap(b_.weights(), a_.closure(), handoff, back).has_value());
    Settle();
    EXPECT_TRUE(a_.AtItsPlaces()) << "handoff " << handoff;
    const auto after = a_.Backings();
    for (std::size_t i = 0; i < after.size(); ++i) {
      ASSERT_TRUE(after[i].has_value()) << i;  // mapped at its place again
      if (!handoff) {
        EXPECT_NE(after[i], before[i]) << i;  // over backing made anew
      }
    }
    steps(handoff ? 8 : kSteps);
  }
  EXPECT_EQ(a_.Cache(), control_cache);
  EXPECT_EQ(a_.captures(), 1);  // captured once, before the swaps
}

TEST_F(CudaGraphTest, LanesWithDelayInjectionAndPoisonOnRemapReplayAfterSwaps) {
  std::vector<std::uint16_t> control_cache;
  const auto control = Control(control_cache);
  node_.memory().SetPoisonOnRemap(true);
  a_.launch().SetLaneDelayCycles(50000);
  a_.UseLanes();
  a_.ClearCache();
  int k = 0;
  const auto steps = [&](int until) {
    for (; k < until; ++k) {
      auto out = a_.Step(k, ModeOf(k));
      ASSERT_TRUE(out.has_value()) << "step " << k << ": " << out.error();
      EXPECT_EQ(*out, control[static_cast<std::size_t>(k)]) << "step " << k;
    }
  };
  steps(4);
  for (const bool handoff : {true, false}) {
    Settle();
    const auto before = a_.Backings();
    for (const auto& backing : before) {
      ASSERT_TRUE(backing.has_value());
    }
    ts::SwapReport out;
    ASSERT_TRUE(node_.Swap(a_.all_out(), b_.closure(), handoff, out).has_value());
    Settle();
    for (const auto& backing : a_.Backings()) {
      EXPECT_FALSE(backing.has_value());
    }
    ts::SwapReport back;
    ASSERT_TRUE(node_.Swap(b_.weights(), a_.closure(), handoff, back).has_value());
    Settle();
    EXPECT_TRUE(a_.AtItsPlaces()) << "handoff " << handoff;
    const auto after = a_.Backings();
    for (std::size_t i = 0; i < after.size(); ++i) {
      ASSERT_TRUE(after[i].has_value()) << i;
      if (!handoff) {
        EXPECT_NE(after[i], before[i]) << i;
      }
    }
    steps(handoff ? 8 : kSteps);
  }
  EXPECT_EQ(a_.Cache(), control_cache);
  EXPECT_EQ(a_.captures(), 1);
  EXPECT_GT(a_.launch().lane_delays_injected(), 0U);
  EXPECT_GT(node_.memory().poisoned_remaps(), 0U);
}

// A capture that cannot be made is refused, and the context is as it was:
// not faulted, not capturing, and it runs the step as before. A nested
// capture is refused and leaves the outer one to finish; a graph replays
// only on the context that captured it; a faulted context captures
// nothing.
TEST_F(CudaGraphTest, ACaptureThatCannotBeMadeIsRefusedCleanly) {
  std::vector<std::uint16_t> control_cache;
  const auto control = Control(control_cache);
  kg::LaunchContext& launch = a_.launch();
  Outcome synchronizing;
  Outcome refusing;
  Outcome nested;
  Outcome inner;
  bool faulted = true;
  bool capturing = true;
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusActive;
  ASSERT_TRUE(node_
                  .Job(
                      a_.fence_closure(),
                      [&](llmp::providers::NativeStream native) {
                        auto* const stream = static_cast<cudaStream_t>(native.handle);
                        // A synchronization inside the capture: refused, and
                        // the rest of the record fails.
                        synchronizing = OutcomeOf(launch.Capture(
                            [&](kg::LaunchContext& l) -> std::expected<void, kg::KernelFailure> {
                              (void)cudaStreamSynchronize(stream);
                              return l.Run(Bytes(0), [](ggml_backend_cuda_context&) {});
                            }));
                        // A record that fails on its own, before any launch.
                        refusing = OutcomeOf(launch.Capture(
                            [&](kg::LaunchContext& l) -> std::expected<void, kg::KernelFailure> {
                              return l.Run(Bytes(std::uint64_t{1} << 40U),
                                           [](ggml_backend_cuda_context&) {});
                            }));
                        // A capture inside a capture.
                        nested = OutcomeOf(launch.Capture(
                            [&](kg::LaunchContext& l) -> std::expected<void, kg::KernelFailure> {
                              inner = OutcomeOf(l.Capture([](kg::LaunchContext&) {
                                return std::expected<void, kg::KernelFailure>{};
                              }));
                              return l.Run(Bytes(0), [](ggml_backend_cuda_context&) {});
                            }));
                        faulted = launch.faulted();
                        capturing = launch.capturing();
                        (void)cudaStreamIsCapturing(stream, &status);
                        return sc::JobResult::kQueued;
                      },
                      "refused captures", 0)
                  .has_value());
  ASSERT_TRUE(synchronizing.ran && refusing.ran && nested.ran && inner.ran);
  EXPECT_FALSE(synchronizing.made);
  EXPECT_EQ(synchronizing.failure.error, kg::KernelError::kRejected)
      << synchronizing.failure.detail;
  EXPECT_FALSE(refusing.made);
  EXPECT_EQ(refusing.failure.error, kg::KernelError::kRejected);
  EXPECT_FALSE(inner.made);
  EXPECT_EQ(inner.failure.error, kg::KernelError::kRejected);
  EXPECT_TRUE(nested.made) << nested.failure.detail;
  EXPECT_FALSE(faulted);
  EXPECT_FALSE(capturing);
  EXPECT_EQ(status, cudaStreamCaptureStatusNone);

  // The context runs as before.
  a_.ClearCache();
  for (int k = 0; k < 3; ++k) {
    auto out = a_.Step(k, ModeOf(k));
    ASSERT_TRUE(out.has_value()) << out.error();
    EXPECT_EQ(*out, control[static_cast<std::size_t>(k)]) << k;
  }

  // Another context (on B's stream) replays none of A's graphs, and a
  // faulted one captures nothing.
  const kg::CapturedGraph* graph = a_.graph();
  ASSERT_NE(graph, nullptr);
  Outcome foreign;
  Outcome after_fault;
  bool other_faulted = false;
  ASSERT_TRUE(node_
                  .Job(
                      b_.fence_closure(),
                      [&](llmp::providers::NativeStream) {
                        auto other =
                            kg::LaunchContext::Create(0, node_.execution(), node_.stream(1), {});
                        if (!other) {
                          return sc::JobResult::kNotStarted;
                        }
                        foreign = OutcomeOf((*other)->Launch(*graph));
                        other_faulted = (*other)->faulted();
                        ggml_cuda_error("scripted", "a test", __FILE__, __LINE__, "a fault");
                        EXPECT_FALSE(
                            (*other)->Run(Bytes(0), [](ggml_backend_cuda_context&) {}).has_value());
                        after_fault = OutcomeOf((*other)->Capture([](kg::LaunchContext&) {
                          return std::expected<void, kg::KernelFailure>{};
                        }));
                        return sc::JobResult::kQueued;
                      },
                      "another context", 1)
                  .has_value());
  ASSERT_TRUE(foreign.ran && after_fault.ran);
  EXPECT_FALSE(foreign.made);
  EXPECT_EQ(foreign.failure.error, kg::KernelError::kRejected);
  EXPECT_FALSE(other_faulted);
  EXPECT_FALSE(after_fault.made);
  EXPECT_EQ(after_fault.failure.error, kg::KernelError::kRejected);
  EXPECT_NE(after_fault.failure.detail.find("faulted"), std::string::npos)
      << after_fault.failure.detail;
}

// RE-029: a stream holds about 1,020 pending operations, and a launch into
// a full one blocks. A graph of 1,500 kernels, replayed behind a wait on a
// host flag, takes one entry: the stream holds many replays before one
// blocks (the probe prints how many).
TEST_F(CudaGraphTest, AGraphOfManyKernelsIsOneOperationInItsStream) {
  constexpr int kKernels = 1500;
  constexpr int kReplays = 1100;
  const std::uint64_t act = node_.activations().base;
  auto arena = kg::TensorArena::Create(kKernels + 4);
  ASSERT_TRUE(arena.has_value());
  ggml_context* c = arena->context();
  ggml_tensor* x = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
  ggml_tensor* y = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
  kg::TensorArena::Bind(x, act);
  kg::TensorArena::Bind(y, act + 1024);
  std::vector<ggml_tensor*> sums;
  for (int i = 0; i < kKernels; ++i) {
    sums.push_back(ggml_add(c, x, y));
    kg::TensorArena::Bind(sums.back(), act + 2048);
  }
  void* flag = nullptr;
  ASSERT_EQ(cudaHostAlloc(&flag, sizeof(std::uint32_t), cudaHostAllocMapped), cudaSuccess);
  std::atomic_ref<std::uint32_t>(*static_cast<std::uint32_t*>(flag)).store(0);
  void* device_flag = nullptr;
  ASSERT_EQ(cudaHostGetDevicePointer(&device_flag, flag, 0), cudaSuccess);
  kg::LaunchContext& launch = a_.launch();
  std::optional<kg::CapturedGraph> graph;
  std::size_t nodes = 0;
  std::atomic<int> replayed{0};
  std::string failed;
  ts::Done done;
  const std::uint64_t request = node_.Submit(std::make_unique<ts::RunProgram>(
      done, a_.closure(),
      [&](llmp::providers::NativeStream native) {
        auto captured = launch.Capture([&](kg::LaunchContext& l) {
          for (ggml_tensor* sum : sums) {
            if (auto r = kg::Add(l, sum); !r) {
              return r;
            }
          }
          return std::expected<void, kg::KernelFailure>{};
        });
        if (!captured) {
          failed = captured.error().detail;
          return sc::JobResult::kNotStarted;
        }
        const kg::CapturedGraph& made = graph.emplace(std::move(*captured));
        nodes = made.nodes();
        if (cuStreamWaitValue32(static_cast<CUstream>(native.handle),
                                reinterpret_cast<CUdeviceptr>(device_flag), 1,
                                CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) {
          return sc::JobResult::kUnknown;
        }
        for (int i = 0; i < kReplays; ++i) {
          if (auto r = launch.Launch(made); !r) {
            failed = r.error().detail;
            return sc::JobResult::kUnknown;
          }
          replayed.store(i + 1);
        }
        return sc::JobResult::kQueued;
      },
      0));
  // Until the first replay is queued (the job waits for its turn, and
  // captures first), then until the replays stop coming (a launch
  // blocked) or all are queued.
  for (int i = 0; i < 2000 && replayed.load() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  int seen = -1;
  for (int i = 0; i < 400 && replayed.load() != seen; ++i) {
    seen = replayed.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  const int held = replayed.load();
  std::atomic_ref<std::uint32_t>(*static_cast<std::uint32_t*>(flag)).store(1);
  const ts::Status job = node_.Await(done, "the gated replays", request);
  EXPECT_TRUE(job.has_value()) << job.error();
  EXPECT_TRUE(failed.empty()) << failed;
  ASSERT_TRUE(graph.has_value());
  EXPECT_EQ(nodes, static_cast<std::size_t>(kKernels));
  // Each replay one entry: far more than one 1,500-kernel replay fits.
  EXPECT_GE(held, 64);
  EXPECT_EQ(replayed.load(), kReplays);
  std::println(
      "behind a closed gate, the stream took {} of {} replays of a {}-kernel graph "
      "before a launch blocked",
      held, kReplays, kKernels);
  graph.reset();
  (void)cudaFreeHost(flag);
}

// Multi-stream MoE+shared-expert overlap with a lane-safe BoundSelectedCall on
// lane 1: single-lane eager, dual-lane eager, and dual-lane CUDA graph capture
// + replay must agree bit for bit (memcmp == 0).
TEST_F(CudaGraphTest, SelectedCallOnLaneOneMatchesSingleLaneAndReplaysCapturedGraph) {
  namespace de = llmp::kernels::decode;
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;
  namespace ir = llmp::ir;
  namespace kn = llmp::kernels;

  constexpr std::int64_t kDim = 256;
  const auto source = de::ProductsSelectedSource();
  ASSERT_TRUE(source.has_value()) << source.error();
  const auto source_impls = (*source)->Implementations();
  const auto selected_it =
      std::ranges::find(source_impls, "llmp.decode.vector.f16.dense", &ex::Implementation::name);
  ASSERT_NE(selected_it, source_impls.end());
  EXPECT_TRUE((*source)->LaneSafe(selected_it->name));

  std::vector<ex::Implementation> impls = kg::Implementations();
  impls.push_back(*selected_it);
  auto reg = ex::Registry::Create(std::move(impls));
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  auto arena = kg::TensorArena::Create(16);
  ASSERT_TRUE(arena.has_value());
  ggml_context* c = arena->context();
  ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, kDim, 1);
  ggml_tensor* w0 = ggml_new_tensor_2d(c, GGML_TYPE_F16, kDim, kDim);
  ggml_tensor* w1 = ggml_new_tensor_2d(c, GGML_TYPE_F16, kDim, kDim);
  ggml_tensor* b0 = ggml_mul_mat(c, w0, x);
  ggml_tensor* b1 = ggml_mul_mat(c, w1, x);
  ggml_tensor* sum = ggml_add(c, b0, b1);

  const std::uint64_t base = node_.activations().base;
  auto place = [offset = std::uint64_t{0}, base](ggml_tensor* t) mutable {
    offset = (offset + 255ULL) & ~255ULL;
    const std::uint64_t addr = base + offset;
    kg::TensorArena::Bind(t, addr);
    offset += ggml_nbytes(t);
    return addr;
  };
  place(x);
  place(w0);
  place(w1);
  place(b0);
  place(b1);
  place(sum);

  // Initialize deterministic host data and upload to device.
  std::vector<float> hx(kDim);
  std::vector<ggml_fp16_t> hw0(kDim * kDim);
  std::vector<ggml_fp16_t> hw1(kDim * kDim);
  for (std::int64_t i = 0; i < kDim; ++i)
    hx[static_cast<std::size_t>(i)] = 0.01F * static_cast<float>(i - 120);
  for (std::int64_t i = 0; i < kDim * kDim; ++i) {
    hw0[static_cast<std::size_t>(i)] =
        ggml_fp32_to_fp16(0.005F * static_cast<float>((i % 37) - 18));
    hw1[static_cast<std::size_t>(i)] =
        ggml_fp32_to_fp16(0.005F * static_cast<float>((i % 29) - 14));
  }
  ASSERT_EQ(cudaMemcpy(x->data, hx.data(), ggml_nbytes(x), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(w0->data, hw0.data(), ggml_nbytes(w0), cudaMemcpyHostToDevice), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(w1->data, hw1.data(), ggml_nbytes(w1), cudaMemcpyHostToDevice), cudaSuccess);
  AwaitLegacySetup();

  // Lower branch 1 (`b1`) through the real SelectedSource.
  ggml_tensor* w1_raw =
      ggml_new_tensor_1d(c, GGML_TYPE_I8, static_cast<std::int64_t>(ggml_nbytes(w1)));
  kg::TensorArena::Bind(w1_raw, reinterpret_cast<std::uint64_t>(w1->data));
  auto make_operand = [&](ggml_tensor* t, fmt::TensorFormat f, ir::Role role) {
    kn::SelectedOperand op;
    op.desc.role = role;
    op.desc.format = f;
    op.desc.nb = ir::NaturalStrides(f);
    if (role == ir::Role::kWeight) {
      op.tensor = kg::Ref(w1_raw);
      op.parts.push_back({fmt::PartRole::kData, kg::Ref(w1_raw)});
    } else {
      op.tensor = kg::Ref(t);
    }
    return op;
  };
  const fmt::TensorFormat w_fmt{
      .encoding = fmt::Encoding::kF16,
      .layout = fmt::Layout::kDense,
      .shape = ir::ShapeOf({static_cast<std::uint64_t>(kDim), static_cast<std::uint64_t>(kDim)})};
  const fmt::TensorFormat v_fmt =
      ir::Dense(fmt::Encoding::kF32, ir::ShapeOf({static_cast<std::uint64_t>(kDim), 1}));
  ir::Node mm_node;
  mm_node.key = ir::Primitive(ir::Op::kMatMul);
  mm_node.nsrc = 2;
  mm_node.nout = 1;
  std::array<kn::SelectedOperand, 2> mm_in{make_operand(w1, w_fmt, ir::Role::kWeight),
                                           make_operand(x, v_fmt, ir::Role::kActivation)};
  std::array<kn::SelectedOperand, 1> mm_out{make_operand(b1, v_fmt, ir::Role::kActivation)};
  auto call = (*source)->Lower(*selected_it, mm_node, mm_in, mm_out);
  ASSERT_TRUE(call.has_value()) << call.error().detail;
  EXPECT_TRUE((*call)->lane_safe());

  const auto impl_idx = reg->Find(selected_it->name);
  ASSERT_TRUE(impl_idx.has_value());
  std::vector<kg::SelectedNode> selected_nodes;
  selected_nodes.push_back(
      {.tensor = b1, .implementation = &reg->at(*impl_idx), .call = std::move(*call)});

  kg::GraphPlan single_plan;
  single_plan.steps = {
      {.operation = ir::Primitive(ir::Op::kMatMul),
       .implementation = kg::kMulMatVector,
       .nodes = {b0},
       .lane = 0},
      {.operation = ir::Primitive(ir::Op::kMatMul),
       .implementation = selected_it->name,
       .nodes = {b1},
       .lane = 0},
      {.operation = ir::Primitive(ir::Op::kAdd),
       .implementation = kg::kAddName,
       .nodes = {sum},
       .lane = 0},
  };

  kg::GraphPlan dual_plan = single_plan;
  dual_plan.steps[0].lane = 0;  // routed branch on main stream
  dual_plan.steps[1].lane = 1;  // shared branch (SelectedCall) on lane 1
  dual_plan.steps[2].lane = 0;  // join Add after r.last
  dual_plan.regions = {{.first = 0, .last = 1}};

  auto& launch = a_.launch();
  auto selected_launch = (*source)->Launch(0, node_.execution(), node_.stream(0), {});
  ASSERT_TRUE(selected_launch.has_value()) << selected_launch.error().detail;

  const auto run_and_read = [&](const kg::BoundGraph& bound, bool capture) {
    std::vector<float> out(kDim, 0.0F);
    std::string err;
    std::optional<kg::CapturedGraph> cap;
    const auto status = node_.Job(
        a_.closure(),
        [&](llmp::providers::NativeStream) {
          if (capture) {
            auto g = launch.Capture([&](kg::LaunchContext& l) { return bound.Run(l); });
            if (!g) {
              err = g.error().detail;
              return sc::JobResult::kNotStarted;
            }
            cap.emplace(std::move(*g));
            if (auto r = launch.Launch(*cap); !r) {
              err = r.error().detail;
              return sc::JobResult::kUnknown;
            }
            return sc::JobResult::kQueued;
          }
          if (auto r = bound.Run(launch); !r) {
            err = r.error().detail;
            return sc::JobResult::kNotStarted;
          }
          return sc::JobResult::kQueued;
        },
        "dual-stream selected run", 0);
    EXPECT_TRUE(status.has_value()) << (status ? "" : status.error()) << " " << err;
    EXPECT_TRUE(err.empty()) << err;
    EXPECT_EQ(cudaMemcpy(out.data(), sum->data, ggml_nbytes(sum), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  };

  // 1. Single-lane eager reference.
  auto bound_single = kg::BoundGraph::Bind(
      *reg, single_plan, selected_nodes, selected_launch->get(),
      {.base = launch.workspace().base, .bytes = launch.scratch_size(0).value()});
  ASSERT_TRUE(bound_single.has_value()) << bound_single.error().detail;
  const std::vector<float> ref = run_and_read(*bound_single, false);

  // 2. Configure 2 lanes and register lane streams on SelectedLaunch.
  auto lane_scratch = kg::PlanLaneScratch(launch, dual_plan, selected_nodes);
  ASSERT_TRUE(lane_scratch.has_value()) << lane_scratch.error().detail;
  const std::uint64_t each_lane = std::max<std::uint64_t>(*lane_scratch, 4096ULL);
  const auto cfg_status = node_.Job(
      a_.closure(),
      [&](llmp::providers::NativeStream) -> sc::JobResult {
        return launch.ConfigureLanes(2, Bytes(each_lane)) ? sc::JobResult::kQueued
                                                          : sc::JobResult::kNotStarted;
      },
      "configure 2 lanes", 0);
  ASSERT_TRUE(cfg_status.has_value()) << cfg_status.error();
  ASSERT_EQ(launch.lanes(), 2U);
  const std::array<llmp::providers::NativeStream, 2> lane_streams{
      {{.handle = launch.StreamOf(1)}, {.handle = launch.StreamOf(2)}}};
  (*selected_launch)->SetLaneStreams(lane_streams);
  const std::array<kn::SelectedWorkspace, 2> lane_ws{{
      {.base = launch.lane_workspace(1).base, .bytes = launch.lane_workspace(1).size.value()},
      {.base = launch.lane_workspace(2).base, .bytes = launch.lane_workspace(2).size.value()},
  }};

  auto bound_dual = kg::BoundGraph::Bind(
      *reg, dual_plan, selected_nodes, selected_launch->get(),
      {.base = launch.workspace().base, .bytes = launch.scratch_size(0).value()}, lane_ws);
  ASSERT_TRUE(bound_dual.has_value()) << bound_dual.error().detail;
  EXPECT_TRUE(bound_dual->has_lanes());

  // 3. Dual-lane eager vs single-lane eager: bit-exact (memcmp == 0).
  ASSERT_EQ(cudaMemset(sum->data, 0, ggml_nbytes(sum)), cudaSuccess);
  AwaitLegacySetup();
  const std::vector<float> dual_eager = run_and_read(*bound_dual, false);
  EXPECT_EQ(std::memcmp(ref.data(), dual_eager.data(), ref.size() * sizeof(float)), 0);

  // 4. Dual-lane CUDA graph capture + replay vs single-lane eager: bit-exact (memcmp == 0).
  ASSERT_EQ(cudaMemset(sum->data, 0, ggml_nbytes(sum)), cudaSuccess);
  AwaitLegacySetup();
  const std::vector<float> dual_graph = run_and_read(*bound_dual, true);
  EXPECT_EQ(std::memcmp(ref.data(), dual_graph.data(), ref.size() * sizeof(float)), 0);
}

TEST(CudaConditionalGraphTest, GuardAndRelaySemanticsOnDevice) {
  ASSERT_TRUE(llmp::providers::SupportsConditionalReplay());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  const llmp::providers::NativeStream native{.handle = stream};

  // Device buffers: params, ran_flag, head_out[2] (2x int32 each for sampled),
  // token_in[2], state_sentinel_src (0x12345678), state_sentinel_dst (written
  // ONLY when the conditional body executes!).
  llmp::providers::ConditionalRelayParams* params_dev = nullptr;
  std::uint32_t* ran_flag_dev = nullptr;
  std::int32_t* head_out_dev = nullptr;
  std::int32_t* token_in_dev = nullptr;
  std::uint32_t* state_src_dev = nullptr;
  std::uint32_t* state_dst_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&params_dev, sizeof(*params_dev)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ran_flag_dev, sizeof(*ran_flag_dev)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&head_out_dev, 4 * sizeof(std::int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&token_in_dev, 2 * sizeof(std::int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&state_src_dev, sizeof(std::uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&state_dst_dev, sizeof(std::uint32_t)), cudaSuccess);

  auto cancel_pinned = llmp::providers::AllocatePinned(sizeof(std::uint32_t));
  ASSERT_TRUE(cancel_pinned.has_value());
  auto* cancel_host = static_cast<std::uint32_t*>(*cancel_pinned);
  *cancel_host = 0;
  auto cancel_dev = llmp::providers::PinnedDeviceAddress(cancel_host);
  ASSERT_TRUE(cancel_dev.has_value());

  const std::uint32_t kMutated = 0x12345678U;
  ASSERT_EQ(cudaMemcpy(state_src_dev, &kMutated, sizeof(kMutated), cudaMemcpyHostToDevice),
            cudaSuccess);

  // Capture body: copies state_src_dev -> state_dst_dev.
  ASSERT_TRUE(llmp::providers::BeginRecording(native).ok());
  ASSERT_EQ(cudaMemcpyAsync(state_dst_dev, state_src_dev, sizeof(std::uint32_t),
                            cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  std::size_t nodes = 0;
  auto recorded = llmp::providers::EndRecordingConditional(native, params_dev, &nodes);
  ASSERT_TRUE(recorded.has_value()) << recorded.error().text();
  EXPECT_GE(nodes, 3U);

  const auto run_case = [&](const llmp::providers::ConditionalRelayParams& params,
                            std::uint32_t& out_ran, std::uint32_t& out_state,
                            std::array<std::int32_t, 2>& out_tokens) {
    ASSERT_EQ(cudaMemsetAsync(state_dst_dev, 0, sizeof(std::uint32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(token_in_dev, 0, 2 * sizeof(std::int32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &params, sizeof(params), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*recorded, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&out_ran, ran_flag_dev, sizeof(out_ran), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&out_state, state_dst_dev, sizeof(out_state), cudaMemcpyDeviceToHost,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(out_tokens.data(), token_in_dev, 2 * sizeof(std::int32_t),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  };

  auto base_params = [&]() {
    llmp::providers::ConditionalRelayParams p{};
    p.mode = 1;
    p.segment_count = 1;
    p.stop_count = 2;
    p.vocab_size = 1000;
    p.ran_flag_dev = reinterpret_cast<std::uint64_t>(ran_flag_dev);
    p.cancel_flag_host = *cancel_dev;
    p.head_out_dev[0] = reinterpret_cast<std::uint64_t>(head_out_dev);
    p.head_out_dev[1] = reinterpret_cast<std::uint64_t>(head_out_dev + 2);
    p.token_in_dev[0] = reinterpret_cast<std::uint64_t>(token_in_dev);
    p.token_in_dev[1] = reinterpret_cast<std::uint64_t>(token_in_dev + 1);
    p.stop_tokens[0] = 2;    // EOS
    p.stop_tokens[1] = 500;  // EOT
    return p;
  };

  std::uint32_t ran = 0;
  std::uint32_t state = 0;
  std::array<std::int32_t, 2> relayed{};

  // 1. mode = 0 (always run): executes body even if head_out holds EOS.
  {
    const std::array<std::int32_t, 4> heads{2, 0, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto p = base_params();
    p.mode = 0;
    run_case(p, ran, state, relayed);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
  }

  // 2. mode = 1, normal token (42): relays token and executes body.
  {
    const std::array<std::int32_t, 4> heads{42, 0, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    run_case(base_params(), ran, state, relayed);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
    EXPECT_EQ(relayed[0], 42);
  }

  // 3. mode = 1, EOS token (2): SKIPS body completely (state == 0)!
  {
    const std::array<std::int32_t, 4> heads{2, 0, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    run_case(base_params(), ran, state, relayed);
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
    EXPECT_EQ(relayed[0], 0);
  }

  // 4. mode = 1, host cancel_flag = 1: SKIPS body completely!
  {
    const std::array<std::int32_t, 4> heads{42, 0, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    *cancel_host = 1;
    run_case(base_params(), ran, state, relayed);
    *cancel_host = 0;
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
  }

  // 5. mode = 1, sampled segment with status != 0: SKIPS body completely!
  {
    const std::array<std::int32_t, 4> heads{42, 1 /*error status*/, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto p = base_params();
    p.sampled[0] = 1;
    run_case(p, ran, state, relayed);
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
  }

  // 6. mode = 1, out-of-vocab token (1000): SKIPS body completely!
  {
    const std::array<std::int32_t, 4> heads{1000, 0, 0, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    run_case(base_params(), ran, state, relayed);
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
  }

  // 7. mode = 1, C2 multi-segment: seg 0 normal (42), seg 1 EOT (500) -> SKIPS!
  {
    const std::array<std::int32_t, 4> heads{42, 0, 500, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto p = base_params();
    p.segment_count = 2;
    run_case(p, ran, state, relayed);
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
  }

  // 8. mode = 1, C2 multi-segment: both normal (42, 77) -> relays both & executes!
  {
    const std::array<std::int32_t, 4> heads{42, 0, 77, 0};
    ASSERT_EQ(cudaMemcpy(head_out_dev, heads.data(), sizeof(heads), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto p = base_params();
    p.segment_count = 2;
    run_case(p, ran, state, relayed);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
    EXPECT_EQ(relayed[0], 42);
    EXPECT_EQ(relayed[1], 77);
  }

  recorded->Reset();
  llmp::providers::FreePinned(cancel_host);
  (void)cudaFree(params_dev);
  (void)cudaFree(ran_flag_dev);
  (void)cudaFree(head_out_dev);
  (void)cudaFree(token_in_dev);
  (void)cudaFree(state_src_dev);
  (void)cudaFree(state_dst_dev);
  (void)cudaStreamDestroy(stream);
}

// 30 decode-shaped steps, unpipelined and then queued one step ahead. Every
// pipelined step must run. `bound_gap` adds the GPU idle-gap bounds, which
// hold only on an unshared GPU.
void RunPipelinedConditionalSteps(bool bound_gap) {
  ASSERT_TRUE(llmp::providers::SupportsConditionalReplay());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  const llmp::providers::NativeStream native{.handle = stream};

  // Build a 1,400-node CUDA graph (~inkling-2-mini's 1,423 nodes) of small D2D
  // copies so each step executes ~1-2 ms on GPU.
  constexpr int kNodes = 1400;
  constexpr std::size_t kBufBytes = 64 * 1024;
  void* buf_a = nullptr;
  void* buf_b = nullptr;
  llmp::providers::ConditionalRelayParams* params_dev = nullptr;
  std::uint32_t* ran_flag_dev = nullptr;
  std::int32_t* head_out_dev = nullptr;
  std::int32_t* token_in_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&buf_a, kBufBytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&buf_b, kBufBytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&params_dev, sizeof(*params_dev)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ran_flag_dev, sizeof(*ran_flag_dev)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&head_out_dev, sizeof(std::int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&token_in_dev, sizeof(std::int32_t)), cudaSuccess);
  const std::int32_t kNormalTok = 42;
  ASSERT_EQ(cudaMemcpy(head_out_dev, &kNormalTok, sizeof(kNormalTok), cudaMemcpyHostToDevice),
            cudaSuccess);

  // Capture plain graph (baseline) and conditional graph (pipelined).
  ASSERT_TRUE(llmp::providers::BeginRecording(native).ok());
  for (int i = 0; i < kNodes; ++i) {
    ASSERT_EQ(cudaMemcpyAsync((i & 1) ? buf_a : buf_b, (i & 1) ? buf_b : buf_a, kBufBytes,
                              cudaMemcpyDeviceToDevice, stream),
              cudaSuccess);
  }
  auto plain_graph = llmp::providers::EndRecording(native);
  ASSERT_TRUE(plain_graph.has_value()) << plain_graph.error().text();

  ASSERT_TRUE(llmp::providers::BeginRecording(native).ok());
  for (int i = 0; i < kNodes; ++i) {
    ASSERT_EQ(cudaMemcpyAsync((i & 1) ? buf_a : buf_b, (i & 1) ? buf_b : buf_a, kBufBytes,
                              cudaMemcpyDeviceToDevice, stream),
              cudaSuccess);
  }
  auto cond_graph = llmp::providers::EndRecordingConditional(native, params_dev);
  ASSERT_TRUE(cond_graph.has_value()) << cond_graph.error().text();

  auto pinned_ctrl = llmp::providers::AllocatePinned(2 * sizeof(llmp::providers::ConditionalRelayParams) +
                                                     3 * sizeof(std::uint32_t));
  ASSERT_TRUE(pinned_ctrl.has_value());
  auto* params_host = static_cast<llmp::providers::ConditionalRelayParams*>(*pinned_ctrl);
  auto* ran_host = reinterpret_cast<std::uint32_t*>(params_host + 2);
  auto* cancel_host = ran_host + 2;
  *cancel_host = 0;
  auto cancel_dev = llmp::providers::PinnedDeviceAddress(cancel_host);
  ASSERT_TRUE(cancel_dev.has_value());
  for (int s = 0; s < 2; ++s) {
    params_host[s] = llmp::providers::ConditionalRelayParams{};
    params_host[s].mode = 1;
    params_host[s].segment_count = 1;
    params_host[s].stop_count = 1;
    params_host[s].vocab_size = 1000;
    params_host[s].ran_flag_dev = reinterpret_cast<std::uint64_t>(ran_flag_dev);
    params_host[s].cancel_flag_host = *cancel_dev;
    params_host[s].head_out_dev[0] = reinterpret_cast<std::uint64_t>(head_out_dev);
    params_host[s].token_in_dev[0] = reinterpret_cast<std::uint64_t>(token_in_dev);
    params_host[s].stop_tokens[0] = 2;
  }

  constexpr std::size_t kPipeSteps = 30;
  std::array<cudaEvent_t, kPipeSteps> start_ev{};
  std::array<cudaEvent_t, kPipeSteps> end_ev{};
  for (std::size_t i = 0; i < kPipeSteps; ++i) {
    ASSERT_EQ(cudaEventCreate(&start_ev[i]), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&end_ev[i]), cudaSuccess);
  }

  // Simulated 250 us host inter-step work (Settle+Publish+Apply+Prepare+Stage).
  const auto host_work = []() {
    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(250);
    while (std::chrono::steady_clock::now() < until) {
    }
  };

  // Warmup both graphs.
  ASSERT_TRUE(llmp::providers::Replay(*plain_graph, native).ok());
  ASSERT_EQ(cudaMemcpyAsync(params_dev, &params_host[0], sizeof(params_host[0]),
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  ASSERT_TRUE(llmp::providers::Replay(*cond_graph, native).ok());
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  // 1. Baseline (unpipelined): Launch -> Record -> Sync -> host_work -> next Launch.
  const auto base_t0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < kPipeSteps; ++i) {
    ASSERT_EQ(cudaEventRecord(start_ev[i], stream), cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*plain_graph, native).ok());
    ASSERT_EQ(cudaEventRecord(end_ev[i], stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(end_ev[i]), cudaSuccess);
    host_work();
  }
  const double base_wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - base_t0).count();
  double base_gap_ms = 0.0;
  for (std::size_t i = 1; i < kPipeSteps; ++i) {
    float gap = 0.0F;
    ASSERT_EQ(cudaEventElapsedTime(&gap, end_ev[i - 1], start_ev[i]), cudaSuccess);
    base_gap_ms += gap;
  }
  base_gap_ms /= static_cast<double>(kPipeSteps - 1);

  // 2. Pipelined: queue step i+1 BEFORE syncing step i!
  const auto pipe_t0 = std::chrono::steady_clock::now();
  const auto submit_cond = [&](std::size_t i) {
    const std::size_t slot = i & 1U;
    // The slot's previous step has been waited for; only this step sets it.
    ran_host[slot] = 0;
    ASSERT_EQ(cudaEventRecord(start_ev[i], stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &params_host[slot], sizeof(params_host[slot]),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*cond_graph, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&ran_host[slot], ran_flag_dev, sizeof(std::uint32_t),
                              cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaEventRecord(end_ev[i], stream), cudaSuccess);
  };
  submit_cond(0);
  for (std::size_t i = 0; i < kPipeSteps; ++i) {
    if (i + 1 < kPipeSteps) {
      submit_cond(i + 1);
    }
    ASSERT_EQ(cudaEventSynchronize(end_ev[i]), cudaSuccess);
    EXPECT_EQ(ran_host[i & 1U], 1U);
    host_work();
  }
  const double pipe_wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pipe_t0).count();
  double pipe_gap_ms = 0.0;
  for (std::size_t i = 1; i < kPipeSteps; ++i) {
    float gap = 0.0F;
    ASSERT_EQ(cudaEventElapsedTime(&gap, end_ev[i - 1], start_ev[i]), cudaSuccess);
    pipe_gap_ms += gap;
  }
  pipe_gap_ms /= static_cast<double>(kPipeSteps - 1);

  std::println("1400-node graph ({} steps): baseline gap={:.3f} ms/step (wall={:.2f} ms), "
               "pipelined gap={:.3f} ms/step (wall={:.2f} ms)",
               kPipeSteps, base_gap_ms, base_wall_ms, pipe_gap_ms, pipe_wall_ms);

  if (bound_gap) {
    // Pipelining must eliminate almost the entire inter-step GPU idle gap.
    EXPECT_LT(pipe_gap_ms, 0.05);
    EXPECT_LT(pipe_gap_ms, base_gap_ms * 0.25);
  }

  for (std::size_t i = 0; i < kPipeSteps; ++i) {
    (void)cudaEventDestroy(start_ev[i]);
    (void)cudaEventDestroy(end_ev[i]);
  }
  plain_graph->Reset();
  cond_graph->Reset();
  llmp::providers::FreePinned(*pinned_ctrl);
  (void)cudaFree(buf_a);
  (void)cudaFree(buf_b);
  (void)cudaFree(params_dev);
  (void)cudaFree(ran_flag_dev);
  (void)cudaFree(head_out_dev);
  (void)cudaFree(token_in_dev);
  (void)cudaStreamDestroy(stream);
}

TEST(CudaConditionalGraphTest, PipelinedConditionalGraphRunsEveryQueuedStep) {
  RunPipelinedConditionalSteps(/*bound_gap=*/false);
}

// Label `timing`: the gap is measured in GPU time, which other jobs' work
// stretches.
TEST(CudaConditionalGraphTest, PipelinedConditionalGraphEliminatesInterStepGap) {
  RunPipelinedConditionalSteps(/*bound_gap=*/true);
}

TEST(CudaConditionalGraphTest, GuardAndRelayRowTableCopiesBlockStraddlingRowAndSkipsOnMiss) {
  ASSERT_TRUE(llmp::providers::SupportsConditionalReplay());
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  const llmp::providers::NativeStream native{.handle = stream};

  // Row table geometry: 8 rows x 8192 bytes at an unaligned file_offset = 128.
  // Token 1 starts at 128 + 8192 = 8320 (4KiB blocks 2, 3, 4; ends at 16512),
  // straddling multiple blocks and requiring > 128 parallel word copies.
  constexpr std::uint64_t kBlockBytes = 4096;
  constexpr std::uint64_t kFileOffset = 128;
  constexpr std::uint64_t kRowBytes = 8192;
  constexpr std::uint32_t kNumRows = 7;
  constexpr std::uint32_t kNumBlocks = 16;
  constexpr std::uint64_t kFileBytes = kNumBlocks * kBlockBytes;
  constexpr std::uint32_t kCacheSlots = 4;
  constexpr std::uint32_t kMissBlockSlot = std::numeric_limits<std::uint32_t>::max();
  constexpr std::uint32_t kMutated = 0x12345678U;
  constexpr std::uint8_t kSentinel = 0x5AU;

  llmp::providers::ConditionalRelayParams* params_dev = nullptr;
  std::uint32_t* ran_flag_dev = nullptr;
  std::int32_t* head_out_dev = nullptr;
  std::int32_t* token_in_dev = nullptr;
  std::uint32_t* state_src_dev = nullptr;
  std::uint32_t* state_dst_dev = nullptr;
  void* slots_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&params_dev, sizeof(llmp::providers::ConditionalRelayParams)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&ran_flag_dev, sizeof(std::uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&head_out_dev, 2 * sizeof(std::int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&token_in_dev, sizeof(std::int32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&state_src_dev, sizeof(std::uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&state_dst_dev, sizeof(std::uint32_t)), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&slots_dev, kRowBytes), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(state_src_dev, &kMutated, sizeof(kMutated), cudaMemcpyHostToDevice),
            cudaSuccess);

  auto cancel_pinned = llmp::providers::AllocatePinned(sizeof(std::uint32_t));
  ASSERT_TRUE(cancel_pinned.has_value());
  auto* cancel_host = static_cast<std::uint32_t*>(*cancel_pinned);
  *cancel_host = 0;
  auto cancel_dev = llmp::providers::PinnedDeviceAddress(cancel_host);
  ASSERT_TRUE(cancel_dev.has_value());

  auto buffer_pinned = llmp::providers::AllocatePinned(kCacheSlots * kBlockBytes);
  ASSERT_TRUE(buffer_pinned.has_value());
  auto* buffer_host = static_cast<std::uint8_t*>(*buffer_pinned);
  auto buffer_dev = llmp::providers::PinnedDeviceAddress(buffer_host);
  ASSERT_TRUE(buffer_dev.has_value());

  for (std::uint32_t slot = 0; slot < kCacheSlots; ++slot) {
    auto* words = reinterpret_cast<std::uint32_t*>(buffer_host + (slot * kBlockBytes));
    for (std::size_t w = 0; w < kBlockBytes / sizeof(std::uint32_t); ++w) {
      words[w] = 0xA0000000U | (slot << 16U) | static_cast<std::uint32_t>(w);
    }
  }

  auto block_slots_pinned = llmp::providers::AllocatePinned(kNumBlocks * sizeof(std::uint32_t));
  ASSERT_TRUE(block_slots_pinned.has_value());
  auto* block_slots_host = static_cast<std::uint32_t*>(*block_slots_pinned);
  auto block_slots_dev = llmp::providers::PinnedDeviceAddress(block_slots_host);
  ASSERT_TRUE(block_slots_dev.has_value());
  std::fill_n(block_slots_host, kNumBlocks, kMissBlockSlot);

  ASSERT_TRUE(llmp::providers::BeginRecording(native).ok());
  ASSERT_EQ(cudaMemcpyAsync(state_dst_dev, state_src_dev, sizeof(std::uint32_t),
                            cudaMemcpyDeviceToDevice, stream),
            cudaSuccess);
  auto recorded = llmp::providers::EndRecordingConditional(native, params_dev);
  ASSERT_TRUE(recorded.has_value()) << recorded.error().text();

  auto make_params = [&]() {
    llmp::providers::ConditionalRelayParams p{};
    p.mode = 1;
    p.segment_count = 1;
    p.stop_count = 0;
    p.vocab_size = 1000;
    p.ran_flag_dev = reinterpret_cast<std::uint64_t>(ran_flag_dev);
    p.cancel_flag_host = *cancel_dev;
    p.head_out_dev[0] = reinterpret_cast<std::uint64_t>(head_out_dev);
    p.token_in_dev[0] = reinterpret_cast<std::uint64_t>(token_in_dev);
    p.row_table_count = 1;
    p.row_tables[0].slots_dev = reinterpret_cast<std::uint64_t>(slots_dev);
    p.row_tables[0].buffer_dev = *buffer_dev;
    p.row_tables[0].block_slots_dev = *block_slots_dev;
    p.row_tables[0].file_offset = kFileOffset;
    p.row_tables[0].file_bytes = kFileBytes;
    p.row_tables[0].row_bytes = kRowBytes;
    p.row_tables[0].num_rows = kNumRows;
    p.row_tables[0].num_blocks = kNumBlocks;
    return p;
  };

  std::array<std::uint8_t, kRowBytes> expected{};
  const auto fill_expected = [&](std::uint32_t token) {
    const std::uint64_t start = kFileOffset + (static_cast<std::uint64_t>(token) * kRowBytes);
    for (std::uint64_t i = 0; i < kRowBytes; ++i) {
      const std::uint64_t file_pos = start + i;
      const std::uint32_t slot = block_slots_host[file_pos >> 12U];
      const std::uint64_t off_in_blk = file_pos & (kBlockBytes - 1U);
      expected[i] = buffer_host[(static_cast<std::uint64_t>(slot) << 12U) + off_in_blk];
    }
  };

  const std::array<std::int32_t, 2> tok1{1, 0};
  ASSERT_EQ(cudaMemcpy(head_out_dev, tok1.data(), sizeof(tok1), cudaMemcpyHostToDevice),
            cudaSuccess);

  std::uint32_t ran = 0;
  std::uint32_t state = 0;
  std::int32_t relayed = 0;
  std::array<std::uint8_t, kRowBytes> got{};

  // 1. Cache hit on all 3 straddling blocks (2 -> slot 3, 3 -> slot 0, 4 -> slot 2).
  block_slots_host[2] = 3;
  block_slots_host[3] = 0;
  block_slots_host[4] = 2;
  fill_expected(1);
  {
    const auto p = make_params();
    ASSERT_EQ(cudaMemsetAsync(slots_dev, 0, kRowBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(state_dst_dev, 0, sizeof(std::uint32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(token_in_dev, 0, sizeof(std::int32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &p, sizeof(p), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*recorded, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&ran, ran_flag_dev, sizeof(ran), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&state, state_dst_dev, sizeof(state), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(
        cudaMemcpyAsync(&relayed, token_in_dev, sizeof(relayed), cudaMemcpyDeviceToHost, stream),
        cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(got.data(), slots_dev, kRowBytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
    EXPECT_EQ(relayed, 1);
    EXPECT_EQ(got, expected);
  }

  // 2. Cache miss on middle block 3 -> SKIPS body and leaves slots_dev sentinel intact.
  block_slots_host[3] = kMissBlockSlot;
  {
    const auto p = make_params();
    ASSERT_EQ(cudaMemsetAsync(slots_dev, kSentinel, kRowBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(state_dst_dev, 0, sizeof(std::uint32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(token_in_dev, 0, sizeof(std::int32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &p, sizeof(p), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*recorded, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&ran, ran_flag_dev, sizeof(ran), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&state, state_dst_dev, sizeof(state), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(got.data(), slots_dev, kRowBytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(ran, 0U);
    EXPECT_EQ(state, 0U);
    EXPECT_TRUE(std::ranges::all_of(got, [](std::uint8_t b) { return b == kSentinel; }));
  }

  // 3. Cache re-populated on block 3 -> slot 1 -> hits again with new slot contents.
  block_slots_host[3] = 1;
  fill_expected(1);
  {
    const auto p = make_params();
    ASSERT_EQ(cudaMemsetAsync(slots_dev, 0, kRowBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(state_dst_dev, 0, sizeof(std::uint32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &p, sizeof(p), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*recorded, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&ran, ran_flag_dev, sizeof(ran), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&state, state_dst_dev, sizeof(state), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(got.data(), slots_dev, kRowBytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
    EXPECT_EQ(got, expected);
  }

  // 4. Paged-embedding mode (token_in_dev[0] == 0, row_tables only): copies row and runs body.
  {
    auto p = make_params();
    p.token_in_dev[0] = 0;
    ASSERT_EQ(cudaMemsetAsync(slots_dev, 0, kRowBytes, stream), cudaSuccess);
    ASSERT_EQ(cudaMemsetAsync(state_dst_dev, 0, sizeof(std::uint32_t), stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(params_dev, &p, sizeof(p), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_TRUE(llmp::providers::Replay(*recorded, native).ok());
    ASSERT_EQ(cudaMemcpyAsync(&ran, ran_flag_dev, sizeof(ran), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(&state, state_dst_dev, sizeof(state), cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(got.data(), slots_dev, kRowBytes, cudaMemcpyDeviceToHost, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    EXPECT_EQ(ran, 1U);
    EXPECT_EQ(state, kMutated);
    EXPECT_EQ(got, expected);
  }

  recorded->Reset();
  llmp::providers::FreePinned(cancel_host);
  llmp::providers::FreePinned(buffer_host);
  llmp::providers::FreePinned(block_slots_host);
  (void)cudaFree(slots_dev);
  (void)cudaFree(params_dev);
  (void)cudaFree(ran_flag_dev);
  (void)cudaFree(head_out_dev);
  (void)cudaFree(token_in_dev);
  (void)cudaFree(state_src_dev);
  (void)cudaFree(state_dst_dev);
  (void)cudaStreamDestroy(stream);
}

}  // namespace
