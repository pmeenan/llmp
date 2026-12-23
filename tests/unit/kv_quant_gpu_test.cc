// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-quantized KV caches (kernels/ggml/kv_quant.h) under llmpalooza's
// launch context, on a GB10 (label `gpu`) and on a discrete GPU
// (`gpu-discrete`):
// - the quantizing stores (one store, a group, and NEOX RoPE fused with
//   one) write exactly the bytes of kernels/reference EncodeRows (GGML's
//   reference quantizers) for every stored row, I32 and I64 indices,
//   broadcast indices, and blocks at the quantizers' rounding boundaries,
//   and leave every other row's bytes as they were; the fused RoPE store's
//   rows are GGML's RoPE output (ggml.rope.neox) stored so, byte for byte;
//   upstream's own fast-math store (set-rows.cu) is run beside them and how
//   often its blocks differ is printed, not judged; in blocks below F32's
//   normal range the codes may differ, and only where both scales are F16
//   zeros;
//   Llama 3's primitive decomposition is compared with the independent
//   reference at the quantizer's error plus the existing RoPE RMS allowance;
//   its untouched rows remain byte-exact;
// - the quantized vector attention at decode (1 and 2 query rows) and
//   prefill shapes (odd rows, 1,024 and 1,025 rows with the mask pre-pass),
//   D 64 and 256, Q8_0 and Q4_0, no GQA and GQA 2, 7 and 8, with and
//   without softcap, against
//   the reference executor (kernels/reference/exec.h: the same K and V
//   bytes decoded exactly, attention in F64) within upstream's own bound
//   for flash attention (test-backend-ops.cpp's NMSE 5e-4; Q8_0 quantizes Q
//   to Q8_1 for the K product, Q4_0 keeps Q in F32 with paired nibble unpack
//   on NVIDIA CUDA, and both accumulate V in F16);
// - the checks refuse what the kernels would not take, before any launch;
// - the registry declares the five implementations with their capabilities,
//   and Candidates() finds each for its formats only.

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

using llmp::test_support::Checked;

// Upstream's own quantizing store (set-rows.cu), for comparison only.
struct ggml_backend_cuda_context;
void ggml_cuda_op_set_rows(ggml_backend_cuda_context& ctx, ggml_tensor* dst);

namespace {

using llmp::base::Bytes;
using llmp::format::Encoding;
using llmp::format::Layout;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::KernelFailure;
using llmp::kernels::ggml::LaunchContext;
using llmp::kernels::ggml::TensorArena;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::test_support::FailedCode;
namespace kg = llmp::kernels::ggml;
namespace ref = llmp::kernels::reference;
namespace ir = llmp::ir;

constexpr double kFlashAttnNmse = 5e-4;  // test-backend-ops.cpp's bound for flash attention
constexpr std::uint64_t kWorkspace = 256ULL << 20U;
constexpr std::size_t kBlock = 32;

std::size_t N(std::int64_t n) { return static_cast<std::size_t>(n); }

Encoding EncodingOf(ggml_type type) {
  if (type == GGML_TYPE_MXFP4) return Encoding::kMxfp4;
  return type == GGML_TYPE_Q8_0 ? Encoding::kQ8_0 : Encoding::kQ4_0;
}

std::vector<float> Normal(std::uint64_t seed, std::size_t count, float sigma = 1.0f) {
  std::mt19937_64 random(seed);
  std::normal_distribution<float> normal(0.0f, sigma);
  std::vector<float> values(count);
  for (float& v : values) {
    v = normal(random);
  }
  return values;
}

// Values whose blocks reach the quantizers' edges: a zero block, ties in
// magnitude of opposite sign (Q4_0 takes the first), codes exactly at a
// rounding boundary (amax 127 or vmax -8: d is 1), tiny and huge blocks,
// and ordinary normal values of several scales elsewhere.
std::vector<float> StoreValues(std::uint64_t seed, std::size_t count) {
  std::vector<float> v = Normal(seed, count);
  std::mt19937_64 random(seed + 1);
  for (std::size_t b = 0; b + kBlock <= count; b += kBlock) {
    float* x = v.data() + b;
    switch ((b / kBlock) % 9) {
      case 0:
        std::fill(x, x + kBlock, 0.0f);
        break;
      case 1:
        x[3] = 3.0f;
        x[9] = -3.0f;
        x[20] = 3.0f;
        for (std::size_t j = 0; j < kBlock; ++j) {
          if (j != 3 && j != 9 && j != 20) x[j] = std::clamp(x[j], -2.9f, 2.9f);
        }
        break;
      case 2:  // Q8_0: d = 1, codes k + 0.5 round away from zero
        for (std::size_t j = 0; j < kBlock; ++j) {
          x[j] = static_cast<float>(static_cast<int>(random() % 252) - 126) + 0.5f;
        }
        x[7] = -127.0f;
        break;
      case 3:  // Q4_0: d = 1, x + 8.5 lands on integers and halves
        for (std::size_t j = 0; j < kBlock; ++j) {
          x[j] = static_cast<float>(static_cast<int>(random() % 15) - 7) +
                 ((random() % 2) != 0 ? 0.5f : 0.0f);
        }
        x[0] = -8.0f;
        break;
      case 4:
        for (std::size_t j = 0; j < kBlock; ++j) x[j] *= 1e-20f;
        break;
      case 5:
        for (std::size_t j = 0; j < kBlock; ++j) x[j] *= 1e20f;
        break;
      case 6:
        for (std::size_t j = 0; j < kBlock; ++j) x[j] *= 37.0f;
        break;
      default:
        break;
    }
  }
  return v;
}

// One row of `values` in a block encoding, as EncodeRows writes it.
std::vector<std::byte> EncodeRow(ggml_type type, std::span<const float> values) {
  const auto shape = llmp::format::ShapeOf(std::array{std::uint64_t{values.size()}});
  const llmp::format::TensorFormat f{
      .encoding = EncodingOf(type), .layout = Layout::kGgmlBlocks, .shape = *shape};
  std::vector<std::byte> bytes(ggml_row_size(type, static_cast<std::int64_t>(values.size())));
  EXPECT_TRUE(ref::EncodeRows(f, 0, 0, values, bytes).has_value());
  return bytes;
}

double Nmse(const std::vector<float>& got, const std::vector<float>& want) {
  EXPECT_EQ(got.size(), want.size());
  double error = 0.0;
  double norm = 0.0;
  for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    error += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return norm > 0.0 ? error / norm : error;
}

// Blocks of `got` that differ from `want` (block_bytes each).
std::size_t DifferingBlocks(std::span<const std::byte> got, std::span<const std::byte> want,
                            std::size_t block_bytes) {
  std::size_t differing = 0;
  for (std::size_t b = 0; b + block_bytes <= std::min(got.size(), want.size()); b += block_bytes) {
    differing += std::memcmp(got.data() + b, want.data() + b, block_bytes) != 0 ? 1 : 0;
  }
  return differing;
}

void Launched(const std::expected<void, KernelFailure>& result, const std::string& what) {
  EXPECT_TRUE(result.has_value()) << what << ": " << (result ? "" : result.error().detail);
}

class KvQuantTest : public ::testing::Test {
 protected:
  void SetUp() override {
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    const std::uint64_t workspace = Allocate(kWorkspace);
    auto launch = LaunchContext::Create(0, *execution_, stream_,
                                        {.base = workspace, .size = Bytes(kWorkspace)});
    ASSERT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    launch_ = std::move(*launch);
    arena_ = std::make_unique<TensorArena>(Checked(TensorArena::Create(512)));
  }

  void TearDown() override {
    Finish();
    launch_.reset();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    for (void* pointer : device_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
  }

  void Finish() {
    const auto fence = Checked(execution_->Record(stream_));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

  std::uint64_t Allocate(std::size_t bytes) {
    void* pointer = nullptr;
    EXPECT_EQ(cudaMalloc(&pointer, std::max<std::size_t>(bytes, 256)), cudaSuccess);
    device_.push_back(pointer);
    return reinterpret_cast<std::uintptr_t>(pointer);
  }

  ggml_context* c() const { return arena_->context(); }
  LaunchContext& launch() { return *launch_; }

  // Binds `tensor` to new device memory holding `data` (its bytes) if given.
  template <typename T = float>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& data = {}) {
    const std::size_t size = ggml_nbytes(tensor);
    const std::uint64_t address = Allocate(size);
    TensorArena::Bind(tensor, address);
    if (!data.empty()) {
      EXPECT_EQ(data.size() * sizeof(T), size);
      Upload(tensor, data);
    }
    return tensor;
  }

  template <typename T>
  void Upload(const ggml_tensor* tensor, const std::vector<T>& data) {
    Finish();
    EXPECT_EQ(cudaMemcpy(tensor->data, data.data(), data.size() * sizeof(T),  // NOLINT
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    // A copy from pageable memory may return before its DMA lands, and the
    // provider's stream does not wait for the legacy stream.
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  template <typename T = float>
  std::vector<T> Download(const ggml_tensor* tensor) {
    Finish();
    std::vector<T> values(ggml_nbytes(tensor) / sizeof(T));
    EXPECT_EQ(cudaMemcpy(values.data(), tensor->data, ggml_nbytes(tensor), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return values;
  }

  static int ComputeCapability() {
    int major = 0;
    int minor = 0;
    EXPECT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    EXPECT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    return (10 * major) + minor;
  }

  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::vector<void*> device_;
  std::unique_ptr<LaunchContext> launch_;
  std::unique_ptr<TensorArena> arena_;
};

// A cache's bytes before a store: a fixed pattern, so that untouched rows
// are seen untouched.
std::vector<std::byte> Pattern(std::size_t bytes) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::byte>((i * 131U + 7U) & 0xFFU);
  }
  return out;
}

struct StoreCase {
  std::int64_t width = 0;  // values a row
  std::int64_t rows = 0;
  std::int64_t planes = 1;  // values' ne[2]
  std::int64_t id_planes = 1;
  std::int64_t cells = 0;
};

TEST_F(KvQuantTest, StoresWriteExactlyTheReferenceEncodersBytes) {
  const std::array<StoreCase, 4> cases = {{
      {.width = 1024, .rows = 1, .cells = 512},   // decode: four heads of 256
      {.width = 1024, .rows = 77, .cells = 512},  // prefill
      {.width = 128, .rows = 33, .cells = 64},    // two heads of 64
      {.width = 64, .rows = 5, .planes = 6, .id_planes = 2, .cells = 16},  // broadcast ids
  }};
  std::size_t upstream_blocks = 0;
  std::size_t upstream_differing = 0;
  std::uint64_t seed = 100;
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    const std::size_t block_bytes = ggml_type_size(type);
    for (const ggml_type id_type : {GGML_TYPE_I32, GGML_TYPE_I64}) {
      for (const StoreCase& sc : cases) {
        SCOPED_TRACE(std::format("{} ids {} width {} rows {} planes {}", ggml_type_name(type),
                                 ggml_type_name(id_type), sc.width, sc.rows, sc.planes));
        const auto values = StoreValues(++seed, N(sc.width * sc.rows * sc.planes));
        // Distinct cells for each row of each index plane.
        std::vector<std::int64_t> ids(N(sc.rows * sc.id_planes));
        std::mt19937_64 random(seed);
        for (std::int64_t p = 0; p < sc.id_planes; ++p) {
          std::vector<std::int64_t> cells(N(sc.cells));
          for (std::int64_t i = 0; i < sc.cells; ++i) cells[N(i)] = i;
          std::shuffle(cells.begin(), cells.end(), random);
          std::copy_n(cells.begin(), sc.rows, ids.begin() + (p * sc.rows));
        }
        const auto row_bytes = ggml_row_size(type, sc.width);
        const std::size_t plane_bytes = row_bytes * N(sc.cells);
        const auto before = Pattern(plane_bytes * N(sc.planes));
        std::vector<std::byte> want = before;
        for (std::int64_t p = 0; p < sc.planes; ++p) {
          for (std::int64_t r = 0; r < sc.rows; ++r) {
            const auto cell = ids[N(((p % sc.id_planes) * sc.rows) + r)];
            const auto row = EncodeRow(
                type, std::span(values).subspan(N(((p * sc.rows) + r) * sc.width), N(sc.width)));
            std::ranges::copy(
                row, want.begin() +
                         static_cast<std::ptrdiff_t>((N(p) * plane_bytes) + (N(cell) * row_bytes)));
          }
        }
        auto* v =
            Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, sc.width, sc.rows, sc.planes), values);
        ggml_tensor* index = ggml_new_tensor_2d(c(), id_type, sc.rows, sc.id_planes);
        if (id_type == GGML_TYPE_I64) {
          Place(index, ids);
        } else {
          Place(index, std::vector<std::int32_t>(ids.begin(), ids.end()));
        }
        for (const bool upstream : {false, true}) {
          auto* cache = Place(ggml_new_tensor_3d(c(), type, sc.width, sc.cells, sc.planes), before);
          auto* store = ggml_set_rows(c(), cache, v, index);
          TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
          ASSERT_TRUE(kg::CheckSetRowsQuant(store));
          if (upstream) {
            Launched(launch().Run(Bytes(0),
                                  [store](ggml_backend_cuda_context& context) {
                                    ggml_cuda_op_set_rows(context, store);
                                  }),
                     "upstream's set_rows");
          } else {
            Launched(kg::SetRowsQuant(launch(), store), "the quantizing store");
          }
          const auto got = Download<std::byte>(cache);
          if (upstream) {
            upstream_blocks += got.size() / block_bytes;
            upstream_differing += DifferingBlocks(got, want, block_bytes);
          } else {
            ASSERT_EQ(got.size(), want.size());
            EXPECT_EQ(DifferingBlocks(got, want, block_bytes), 0U);
            EXPECT_TRUE(got == want);
          }
        }
      }
    }
  }
  std::cout << "upstream's fast-math set_rows: " << upstream_differing << " of " << upstream_blocks
            << " cache blocks differ from the reference encoder\n";
}

TEST_F(KvQuantTest, GroupedStoresWriteWhatEachStoreWrites) {
  constexpr std::int64_t kWidth = 512;
  constexpr std::int64_t kRows = 9;
  constexpr std::int64_t kCells = 256;
  struct One {
    ggml_type type;
    ggml_type ids;
  };
  const std::array<One, 3> stores = {{{GGML_TYPE_Q8_0, GGML_TYPE_I64},
                                      {GGML_TYPE_Q4_0, GGML_TYPE_I64},
                                      {GGML_TYPE_Q8_0, GGML_TYPE_I32}}};
  std::vector<ggml_tensor*> nodes;
  std::vector<ggml_tensor*> caches;
  std::vector<std::vector<std::byte>> wants;
  for (std::size_t s = 0; s < stores.size(); ++s) {
    const auto values = StoreValues(500 + s, N(kWidth * kRows));
    std::vector<std::int64_t> ids(N(kRows));
    for (std::int64_t r = 0; r < kRows; ++r) ids[N(r)] = (r * 37 + 11) % kCells;
    const auto row_bytes = ggml_row_size(stores[s].type, kWidth);
    const auto before = Pattern(row_bytes * N(kCells));
    auto want = before;
    for (std::int64_t r = 0; r < kRows; ++r) {
      const auto row =
          EncodeRow(stores[s].type, std::span(values).subspan(N(r * kWidth), N(kWidth)));
      std::ranges::copy(row, want.begin() + static_cast<std::ptrdiff_t>(N(ids[N(r)]) * row_bytes));
    }
    auto* v = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kRows), values);
    ggml_tensor* index = ggml_new_tensor_1d(c(), stores[s].ids, kRows);
    if (stores[s].ids == GGML_TYPE_I64) {
      Place(index, ids);
    } else {
      Place(index, std::vector<std::int32_t>(ids.begin(), ids.end()));
    }
    auto* cache = Place(ggml_new_tensor_2d(c(), stores[s].type, kWidth, kCells), before);
    auto* store = ggml_set_rows(c(), cache, v, index);
    TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
    nodes.push_back(store);
    caches.push_back(cache);
    wants.push_back(std::move(want));
  }
  Launched(kg::SetRowsQuantGroup(launch(), nodes), "the grouped quantizing store");
  for (std::size_t s = 0; s < stores.size(); ++s) {
    EXPECT_TRUE(Download<std::byte>(caches[s]) == wants[s]) << "store " << s;
  }
  // A group of one, or of overlapping stores, is refused before any launch.
  EXPECT_EQ(FailedCode(kg::SetRowsQuantGroup(launch(), std::span(nodes).first(1))),
            KernelError::kRejected);
  const std::array<ggml_tensor*, 2> twice = {nodes[0], nodes[0]};
  EXPECT_EQ(FailedCode(kg::SetRowsQuantGroup(launch(), twice)), KernelError::kRejected);
}

TEST_F(KvQuantTest, ProportionalRotationMatchesReferenceAndPreservesInactivePairs) {
  constexpr std::int64_t heads = 2, tokens = 3;
  const std::vector<std::int32_t> positions{1, 31, 4096};
  const std::vector<std::int64_t> wide_positions(positions.begin(), positions.end());
  for (const std::uint32_t dims : {32U, 64U, 256U}) {
    const auto values = Normal(753 + dims, static_cast<std::size_t>(dims * heads * tokens));
    for (const double factor : {0.0, 0.3, 0.75, 1.0}) {
      for (const bool neox : {false, true}) {
        for (const bool inverse : {false, true}) {
          SCOPED_TRACE(
              std::format("dims {} factor {} neox {} inverse {}", dims, factor, neox, inverse));
          const auto active = 2U * static_cast<std::uint32_t>(std::floor(factor * dims / 2));
          const ir::RopeParams params{.mode = neox ? ir::RopeMode::kNeox : ir::RopeMode::kNormal,
                                      .inverse = inverse,
                                      .dims = dims,
                                      .base = 10000.0F,
                                      .rotated_dims = active};
          ir::Builder b;
          const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({dims, heads, tokens})));
          const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tokens})));
          const auto out = b.Rope(x, pos, {}, params);
          b.Output(out);
          auto graph = std::move(b).Finish();
          ASSERT_TRUE(graph);
          auto reference = ref::Executor::Create(*graph);
          ASSERT_TRUE(reference);
          ASSERT_TRUE(reference->BindValues(x, values));
          ASSERT_TRUE(reference->BindInts(pos, wide_positions));
          ASSERT_TRUE(reference->Run());
          const auto want = reference->Values(out);
          ASSERT_TRUE(want);
          auto* gx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, dims, heads, tokens), values);
          auto* gp = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tokens), positions);
          const auto rope = inverse ? ggml_rope_ext_back : ggml_rope_ext;
          auto* rotated = Place(rope(c(), gx, gp, nullptr, static_cast<int>(dims),
                                     neox ? GGML_ROPE_TYPE_NEOX : 0, 0, params.base, params.scale,
                                     0.0F, 1.0F, 32.0F, 1.0F));
          rotated->op_params[11] = static_cast<int>(active) + 1;
          Launched(kg::RopeExt(launch(), rotated), "proportional RoPE");
          const auto got = Download(rotated);
          EXPECT_LT(Nmse(got, *want), 1e-7);
          for (std::size_t i = 0; i < got.size(); ++i) {
            const auto channel = i % dims;
            const auto pair = neox ? channel % (dims / 2) : channel / 2;
            if (pair >= active / 2) EXPECT_EQ(got[i], values[i]) << i;
          }
          if (neox && !inverse) {
            const std::int64_t width = dims * heads;
            auto* flat = ggml_view_2d(c(), rotated, width, tokens, rotated->nb[2], 0);
            TensorArena::Bind(flat, reinterpret_cast<std::uintptr_t>(rotated->data));
            auto* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tokens), wide_positions);
            for (const auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
              auto* cache = Place(ggml_new_tensor_2d(c(), type, width, 8192));
              auto* store = ggml_set_rows(c(), cache, flat, ids);
              TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
              EXPECT_FALSE(type == GGML_TYPE_F16 ? kg::CheckRopeSetRows(rotated, store)
                                                 : kg::CheckRopeSetRowsQuant(rotated, store));
            }
          }
        }
      }
    }
  }
}

TEST_F(KvQuantTest, Llama3RotationMatchesTheIndependentReference) {
  constexpr std::int64_t head = 64, heads = 2, tokens = 3;
  const auto values = Normal(731, N(head * heads * tokens));
  const std::vector<std::int32_t> positions{1, 31, 4096};
  // Llama 3.1's smoothing band (high 4, low 1, factor 8), then Llama 4
  // Scout's equal factors (both 1, factor 16): a step with no band.
  for (const auto& [fast, slow, scale] :
       {std::tuple{4.0F, 1.0F, 0.125F}, std::tuple{1.0F, 1.0F, 1.0F / 16.0F}}) {
    SCOPED_TRACE(std::format("beta_fast {} beta_slow {}", fast, slow));
    const ir::RopeParams params{.mode = ir::RopeMode::kNeox,
                                .llama3 = true,
                                .dims = head,
                                .original_context = 8192,
                                .base = 500000.0F,
                                .scale = scale,
                                .beta_fast = fast,
                                .beta_slow = slow};
    ir::Builder b;
    const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({head, heads, tokens})));
    const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tokens})));
    const auto out = b.Rope(x, pos, {}, params);
    b.Output(out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph);
    auto reference = ref::Executor::Create(*graph);
    ASSERT_TRUE(reference);
    ASSERT_TRUE(reference->BindValues(x, values));
    const std::vector<std::int64_t> wide_positions(positions.begin(), positions.end());
    ASSERT_TRUE(reference->BindInts(pos, wide_positions));
    ASSERT_TRUE(reference->Run());
    const auto want = reference->Values(out);
    ASSERT_TRUE(want);
    auto* gx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, head, heads, tokens), values);
    auto* gp = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tokens), positions);
    auto* rotated =
        Place(ggml_rope_ext(c(), gx, gp, nullptr, head, GGML_ROPE_TYPE_NEOX, 8192, params.base,
                            params.scale, -1.0F, 1.0F, params.beta_fast, params.beta_slow));
    Launched(kg::Rope(launch(), rotated), "Llama 3 RoPE");
    EXPECT_LT(Nmse(Download(rotated), *want), 1e-7);
  }
}

// gpt-oss's YaRN over the unrounded correction range (op word 12, the
// owned launcher): queries rotate through kg::Rope (ops.cu, which hands the
// node to rope_ext's fast-math unit) and keys through the F16 rope-store
// (ops.cu itself); both must rotate a position alike, bit for bit, at long
// positions too, and match the reference executor's yarn_unrounded.
TEST_F(KvQuantTest, UnroundedYarnRotatesQueriesAndStoredKeysAlike) {
  constexpr std::int64_t head = 64, heads = 8, tokens = 6, cells = 256;
  const auto values = Normal(733, N(head * heads * tokens));
  const std::vector<std::int32_t> positions{1, 127, 4095, 33000, 99999, 131071};
  const ir::RopeParams params{.mode = ir::RopeMode::kNeox,
                              .yarn_unrounded = true,
                              .dims = head,
                              .original_context = 4096,
                              .base = 150000.0F,
                              .scale = 1.0F / 32.0F,
                              .ext_factor = 1.0F,
                              .beta_fast = 32.0F,
                              .beta_slow = 1.0F};
  ir::Builder b;
  const auto x = b.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({head, heads, tokens})));
  const auto pos = b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({tokens})));
  const auto out = b.Rope(x, pos, {}, params);
  b.Output(out);
  auto graph = std::move(b).Finish();
  ASSERT_TRUE(graph);
  auto reference = ref::Executor::Create(*graph);
  ASSERT_TRUE(reference);
  ASSERT_TRUE(reference->BindValues(x, values));
  const std::vector<std::int64_t> wide_positions(positions.begin(), positions.end());
  ASSERT_TRUE(reference->BindInts(pos, wide_positions));
  ASSERT_TRUE(reference->Run());
  const auto want = reference->Values(out);
  ASSERT_TRUE(want);
  const auto make = [&] {
    auto* gx = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, head, heads, tokens), values);
    auto* gp = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tokens), positions);
    auto* rope = ggml_rope_ext(c(), gx, gp, nullptr, head, GGML_ROPE_TYPE_NEOX, 4096, 150000.0F,
                               1.0F / 32.0F, 1.0F, 1.0F, 32.0F, 1.0F);
    rope->op_params[12] = 1;  // lower.cc's yarn_unrounded
    return Place(rope);
  };
  auto* query = make();
  Launched(kg::Rope(launch(), query), "the queries' rotation");
  const auto rotated = Download(query);
  // Written before the first run (F4, 2026-11-04): F32 angle formation
  // against the reference's, at positions to 131,071 (about 0.008 radians
  // of F32 angle there, op.h).
  EXPECT_LT(Nmse(rotated, *want), 1e-5);
  auto* keys = make();
  std::vector<std::int64_t> ids(N(tokens));
  for (std::int64_t t = 0; t < tokens; ++t) ids[N(t)] = (t * 37 + 3) % cells;
  auto* index = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tokens), ids);
  auto* cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, head * heads, cells));
  auto* flat = ggml_view_2d(c(), keys, head * heads, tokens, keys->nb[2], 0);
  TensorArena::Bind(flat, reinterpret_cast<std::uintptr_t>(keys->data));
  auto* store = ggml_set_rows(c(), cache, flat, index);
  TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
  ASSERT_TRUE(kg::CheckRopeSetRows(keys, store));
  Launched(kg::RopeSetRows(launch(), keys, store), "the keys' rotating store");
  const auto stored = Download<ggml_fp16_t>(cache);
  std::size_t differing = 0;
  for (std::int64_t t = 0; t < tokens; ++t) {
    for (std::int64_t i = 0; i < head * heads; ++i) {
      const ggml_fp16_t q = ggml_fp32_to_fp16(rotated[N((t * head * heads) + i)]);
      const ggml_fp16_t k = stored[N((ids[N(t)] * head * heads) + i)];
      differing += q != k ? 1 : 0;
    }
  }
  EXPECT_EQ(differing, 0U) << "queries and keys rotate a position differently";
}

struct RopeCase {
  std::int64_t head = 0;
  std::int64_t heads = 0;
  std::int64_t tokens = 0;
  int n_dims = 0;
  bool factors = false;
  float freq_scale = 1.0f;
  float ext_factor = 0.0f;
  std::int32_t position = 100000;
};

TEST_F(KvQuantTest, RopeStoreWritesGgmlsRopeRowsAsTheStoreWould) {
  const std::array<RopeCase, 11> cases = {{
      {.head = 256, .heads = 4, .tokens = 1, .n_dims = 256},
      {.head = 256, .heads = 4, .tokens = 37, .n_dims = 256, .factors = true},
      {.head = 64, .heads = 2, .tokens = 19, .n_dims = 64},
      // Partial rotation with YaRN: the rest of each head passes through.
      {.head = 64, .heads = 2, .tokens = 23, .n_dims = 32, .freq_scale = 0.25f, .ext_factor = 1.0f},
      // Llama 3's scaled-frequency launch uses a separate quantized store.
      {.head = 64,
       .heads = 2,
       .tokens = 7,
       .n_dims = 64,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f},
      {.head = 128,
       .heads = 8,
       .tokens = 1,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 131071},
      {.head = 128,
       .heads = 8,
       .tokens = 37,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 131071},
      {.head = 128,
       .heads = 8,
       .tokens = 128,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 131071},
      {.head = 128,
       .heads = 8,
       .tokens = 1,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 1000000},
      {.head = 128,
       .heads = 8,
       .tokens = 37,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 1000000},
      {.head = 128,
       .heads = 8,
       .tokens = 128,
       .n_dims = 128,
       .freq_scale = 0.125f,
       .ext_factor = -1.0f,
       .position = 1000000},
  }};
  constexpr std::int64_t kCells = 1024;
  std::uint64_t seed = 700;
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    for (const RopeCase& rc : cases) {
      SCOPED_TRACE(std::format("{} head {} tokens {} dims {} position {}", ggml_type_name(type),
                               rc.head, rc.tokens, rc.n_dims, rc.position));
      const std::int64_t width = rc.head * rc.heads;
      const auto values = Normal(++seed, N(width * rc.tokens), 3.0f);
      auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, rc.head, rc.heads, rc.tokens), values);
      std::vector<std::int32_t> positions(N(rc.tokens));
      for (std::int64_t t = 0; t < rc.tokens; ++t) {
        positions[N(t)] = static_cast<std::int32_t>(rc.position + (t * 977) % 30000);
      }
      auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, rc.tokens), positions);
      ggml_tensor* factors = nullptr;
      if (rc.factors) {
        std::vector<float> f(N(rc.n_dims / 2));
        for (std::size_t i = 0; i < f.size(); ++i) f[i] = 1.0f + (0.37f * static_cast<float>(i));
        factors = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, rc.n_dims / 2), f);
      }
      auto* rope = ggml_rope_ext(c(), x, pos, factors, rc.n_dims, GGML_ROPE_TYPE_NEOX, 4096,
                                 1000000.0f, rc.freq_scale, rc.ext_factor, 1.0f, 32.0f, 1.0f);
      Place(rope);
      Launched(kg::Rope(launch(), rope), "GGML's RoPE");
      const auto rotated = Download(rope);
      std::vector<std::int64_t> ids(N(rc.tokens));
      for (std::int64_t t = 0; t < rc.tokens; ++t) ids[N(t)] = (t * 131 + 5) % kCells;
      auto* index = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, rc.tokens), ids);
      const auto row_bytes = ggml_row_size(type, width);
      const auto before = Pattern(row_bytes * N(kCells));
      auto want = before;
      for (std::int64_t t = 0; t < rc.tokens; ++t) {
        const auto row = EncodeRow(type, std::span(rotated).subspan(N(t * width), N(width)));
        std::ranges::copy(row,
                          want.begin() + static_cast<std::ptrdiff_t>(N(ids[N(t)]) * row_bytes));
      }
      auto* cache = Place(ggml_new_tensor_2d(c(), type, width, kCells), before);
      auto* flat = ggml_view_2d(c(), rope, width, rc.tokens, rope->nb[2], 0);
      TensorArena::Bind(flat, reinterpret_cast<std::uintptr_t>(rope->data));
      auto* store = ggml_set_rows(c(), cache, flat, index);
      TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
      if (rc.ext_factor < 0.0f) {
        // The accurate primitive plus quantized store wins over the accurate
        // fused candidate on GB10. Both capability and launch validation
        // leave this scaling mode on the primitive decomposition.
        EXPECT_FALSE(kg::CheckRopeSetRowsQuant(rope, store));
        EXPECT_FALSE(kg::RopeSetRowsQuant(launch(), rope, store));
        Launched(kg::SetRowsQuant(launch(), store), "Llama 3's separate quantized store");
      } else {
        ASSERT_TRUE(kg::CheckRopeSetRowsQuant(rope, store));
        Launched(kg::RopeSetRowsQuant(launch(), rope, store), "the RoPE quantizing store");
      }
      const auto got = Download<std::byte>(cache);
      if (rc.ext_factor >= 0.0f) {
        EXPECT_EQ(DifferingBlocks(got, want, ggml_type_size(type)), 0U);
        EXPECT_TRUE(got == want);
        continue;
      }
      // Judge Llama 3 against its independent IR formula and the encoding's
      // own error, without requiring identical block codes.
      ir::Builder b;
      const auto input = b.Input(
          ir::Dense(Encoding::kF32, ir::ShapeOf({std::uint64_t(rc.head), std::uint64_t(rc.heads),
                                                 std::uint64_t(rc.tokens)})));
      const auto position =
          b.Input(ir::Dense(Encoding::kI32, ir::ShapeOf({std::uint64_t(rc.tokens)})));
      const auto output = b.Rope(input, position, {},
                                 {.mode = ir::RopeMode::kNeox,
                                  .llama3 = true,
                                  .dims = static_cast<std::uint32_t>(rc.n_dims),
                                  .original_context = 4096,
                                  .base = 1000000.0F,
                                  .scale = rc.freq_scale,
                                  .beta_fast = 32.0F,
                                  .beta_slow = 1.0F});
      b.Output(output);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph);
      auto reference = ref::Executor::Create(*graph);
      ASSERT_TRUE(reference);
      ASSERT_TRUE(reference->BindValues(input, values));
      const std::vector<std::int64_t> wide_positions(positions.begin(), positions.end());
      ASSERT_TRUE(reference->BindInts(position, wide_positions));
      ASSERT_TRUE(reference->Run());
      const auto oracle = reference->Values(output);
      ASSERT_TRUE(oracle);
      const llmp::format::TensorFormat format{
          .encoding = EncodingOf(type),
          .layout = Layout::kGgmlBlocks,
          .shape = ir::ShapeOf({std::uint64_t(width), std::uint64_t(rc.tokens)})};
      std::vector<std::byte> reference_bytes(row_bytes * N(rc.tokens)),
          stored(reference_bytes.size());
      ASSERT_TRUE(ref::EncodeRows(format, 0, 0, *oracle, reference_bytes));
      for (std::int64_t cell = 0; cell < kCells; ++cell) {
        const auto at = std::ranges::find(ids, cell);
        const auto row = std::span(got).subspan(N(cell) * row_bytes, row_bytes);
        if (at == ids.end()) {
          EXPECT_TRUE(
              std::ranges::equal(row, std::span(before).subspan(N(cell) * row_bytes, row_bytes)))
              << "unwritten cell " << cell;
        } else {
          const auto offset = static_cast<std::size_t>(at - ids.begin()) * row_bytes;
          std::ranges::copy(row, stored.begin() + static_cast<std::ptrdiff_t>(offset));
        }
      }
      std::vector<float> decoded(stored.size() / row_bytes * N(width)), quantized(decoded.size());
      const std::array reference_part{ref::PartView{.bytes = reference_bytes}};
      const std::array stored_part{ref::PartView{.bytes = stored}};
      ASSERT_TRUE(ref::DecodeRows(format, reference_part, 0, 0, N(rc.tokens), quantized));
      ASSERT_TRUE(ref::DecodeRows(format, stored_part, 0, 0, N(rc.tokens), decoded));
      const double quantization_error = Nmse(quantized, *oracle);
      // Triangle inequality in RMS: the existing 1e-7 RoPE NMSE allowance
      // is additional to the independently encoded reference's own error.
      const double rms_bound = std::sqrt(quantization_error) + std::sqrt(1e-7);
      const double stored_error = Nmse(decoded, *oracle);
      std::cout << std::format(
          "{} Llama3: primitive_nmse={} reference_quant_nmse={} "
          "stored_nmse={} bound={} differing_blocks={}\n",
          ggml_type_name(type), Nmse(rotated, *oracle), quantization_error, stored_error,
          rms_bound * rms_bound, DifferingBlocks(got, want, ggml_type_size(type)));
      EXPECT_LE(stored_error, rms_bound * rms_bound);
    }
  }
}

// Blocks whose values or scale lie below F32's normal range (kv_quant.h):
// the reference's reciprocal scale may overflow (its integer conversion of
// an infinite product is then undefined in C) and the fast-math RoPE store
// flushes subnormal operands, so their codes may differ; every block that
// differs stores an F16 zero scale on both sides and decodes to zeros.
TEST_F(KvQuantTest, BlocksBelowTheNormalRangeDifferOnlyWithAZeroScale) {
  constexpr std::int64_t kHead = 64;
  constexpr std::int64_t kHeads = 2;
  constexpr std::int64_t kWidth = kHead * kHeads;
  constexpr std::int64_t kTokens = 14;
  constexpr std::int64_t kCells = 32;
  // Token t's values at about 2^-(96 + 4t): normal, scales at the edge of
  // the normal range, subnormal values, and blocks of zeros and subnormals.
  std::vector<float> values = Normal(1300, N(kWidth * kTokens));
  for (std::int64_t t = 0; t < kTokens; ++t) {
    for (std::int64_t i = 0; i < kWidth; ++i) {
      float& v = values[N((t * kWidth) + i)];
      v = std::ldexp(v, -static_cast<int>(96 + (4 * t)));
    }
  }
  std::vector<std::int64_t> ids(N(kTokens));
  for (std::int64_t t = 0; t < kTokens; ++t) ids[N(t)] = (t * 7 + 3) % kCells;
  const auto scale_is_zero = [](std::span<const std::byte> bytes, std::size_t at) {
    std::uint16_t scale = 0;
    std::memcpy(&scale, bytes.data() + at, sizeof(scale));
    return (scale & 0x7FFFU) == 0;
  };
  // Every differing block's scales are F16 zeros; returns how many differ.
  const auto zero_where_different = [&](std::span<const std::byte> got,
                                        std::span<const std::byte> want, std::size_t block_bytes) {
    std::size_t differing = 0;
    EXPECT_EQ(got.size(), want.size());
    for (std::size_t b = 0; b + block_bytes <= std::min(got.size(), want.size());
         b += block_bytes) {
      if (std::memcmp(got.data() + b, want.data() + b, block_bytes) == 0) continue;
      ++differing;
      EXPECT_TRUE(scale_is_zero(got, b) && scale_is_zero(want, b)) << "block at byte " << b;
    }
    return differing;
  };
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    SCOPED_TRACE(ggml_type_name(type));
    const std::size_t block_bytes = ggml_type_size(type);
    const auto row_bytes = ggml_row_size(type, kWidth);
    const auto before = Pattern(row_bytes * N(kCells));
    const auto expected = [&](const std::vector<float>& rows) {
      auto want = before;
      for (std::int64_t t = 0; t < kTokens; ++t) {
        const auto row = EncodeRow(type, std::span(rows).subspan(N(t * kWidth), N(kWidth)));
        std::ranges::copy(row,
                          want.begin() + static_cast<std::ptrdiff_t>(N(ids[N(t)]) * row_bytes));
      }
      return want;
    };
    auto* index = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, kTokens), ids);

    // The plain store.
    auto* v = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kTokens), values);
    auto* cache = Place(ggml_new_tensor_2d(c(), type, kWidth, kCells), before);
    auto* store = ggml_set_rows(c(), cache, v, index);
    TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
    Launched(kg::SetRowsQuant(launch(), store), "the quantizing store");
    const std::size_t plain =
        zero_where_different(Download<std::byte>(cache), expected(values), block_bytes);

    // The RoPE store, half of each head rotated (the rest passes through,
    // subnormal values unchanged), against GGML's RoPE and the reference.
    auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kHead, kHeads, kTokens), values);
    std::vector<std::int32_t> positions(N(kTokens));
    for (std::int64_t t = 0; t < kTokens; ++t) positions[N(t)] = static_cast<std::int32_t>(t * 31);
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, kTokens), positions);
    auto* rope = ggml_rope_ext(c(), x, pos, nullptr, kHead / 2, GGML_ROPE_TYPE_NEOX, 4096, 10000.0f,
                               1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Place(rope);
    Launched(kg::Rope(launch(), rope), "GGML's RoPE");
    const auto rotated = Download(rope);
    auto* rope_cache = Place(ggml_new_tensor_2d(c(), type, kWidth, kCells), before);
    auto* flat = ggml_view_2d(c(), rope, kWidth, kTokens, rope->nb[2], 0);
    TensorArena::Bind(flat, reinterpret_cast<std::uintptr_t>(rope->data));
    auto* rope_store = ggml_set_rows(c(), rope_cache, flat, index);
    TensorArena::Bind(rope_store, reinterpret_cast<std::uintptr_t>(rope_cache->data));
    Launched(kg::RopeSetRowsQuant(launch(), rope, rope_store), "the RoPE quantizing store");
    const std::size_t fused =
        zero_where_different(Download<std::byte>(rope_cache), expected(rotated), block_bytes);
    std::cout << std::format(
        "{}: {} plain and {} RoPE-store blocks of {} differ, each a zero scale\n",
        ggml_type_name(type), plain, fused, kWidth / 32 * kTokens);
  }
}

struct AttentionCase {
  std::int64_t head = 0;
  std::int64_t heads = 0;
  std::int64_t kv_heads = 0;
  std::int64_t rows = 0;
  std::int64_t cells = 0;
  float softcap = 0.0f;
  // gpt-oss-like keys and queries (RE-0xx): one dimension of each K row
  // carries an outlier of about this many standard deviations (varying by
  // cell), the queries a quarter of it, and each query head has a sink.
  float outlier = 0.0f;
};

TEST_F(KvQuantTest, AttentionMatchesTheReferenceExecutorAtDecodeAndPrefillShapes) {
  const std::array<AttentionCase, 27> cases = {{
      {.head = 128, .heads = 14, .kv_heads = 2, .rows = 1, .cells = 512},
      {.head = 128, .heads = 4, .kv_heads = 2, .rows = 2, .cells = 512, .softcap = 30.0f},
      {.head = 128, .heads = 14, .kv_heads = 2, .rows = 33, .cells = 768},
      {.head = 128, .heads = 2, .kv_heads = 2, .rows = 1025, .cells = 1280},
      {.head = 128, .heads = 2, .kv_heads = 2, .rows = 1, .cells = 256},
      // Long-context GQA >= 3 decode (exercises GQA-packed split-K MMA decode + combine).
      {.head = 128, .heads = 14, .kv_heads = 2, .rows = 1, .cells = 1024},
      {.head = 128, .heads = 16, .kv_heads = 4, .rows = 4, .cells = 1024},
      {.head = 128, .heads = 14, .kv_heads = 2, .rows = 2, .cells = 1024, .softcap = 30.0f},
      {.head = 128, .heads = 8, .kv_heads = 2, .rows = 1, .cells = 1024, .outlier = 24.0f},
      {.head = 64, .heads = 14, .kv_heads = 2, .rows = 1, .cells = 1024},
      {.head = 64, .heads = 16, .kv_heads = 2, .rows = 2, .cells = 1024, .outlier = 24.0f},
      {.head = 64, .heads = 14, .kv_heads = 2, .rows = 1, .cells = 512},
      // No GQA; and from 1,024 odd rows, the pre-pass reading a padding row.
      {.head = 64, .heads = 2, .kv_heads = 2, .rows = 1, .cells = 256},
      {.head = 64, .heads = 2, .kv_heads = 2, .rows = 1025, .cells = 1280},
      {.head = 256, .heads = 4, .kv_heads = 4, .rows = 3, .cells = 512, .softcap = 30.0f},
      {.head = 64, .heads = 14, .kv_heads = 2, .rows = 2, .cells = 512},
      {.head = 64, .heads = 14, .kv_heads = 2, .rows = 33, .cells = 768},
      {.head = 64, .heads = 4, .kv_heads = 2, .rows = 1024, .cells = 1280},  // the pre-pass
      {.head = 256, .heads = 8, .kv_heads = 4, .rows = 1, .cells = 1024},
      {.head = 256, .heads = 8, .kv_heads = 4, .rows = 2, .cells = 512, .softcap = 50.0f},
      {.head = 256, .heads = 8, .kv_heads = 4, .rows = 1, .cells = 512, .softcap = 30.0f},
      {.head = 256, .heads = 8, .kv_heads = 4, .rows = 17, .cells = 512},
      {.head = 256, .heads = 16, .kv_heads = 2, .rows = 1, .cells = 2048},
      // Q4_0's code offset: Q's rounding must not scale with a block's outlier.
      {.head = 64, .heads = 16, .kv_heads = 2, .rows = 1, .cells = 512, .outlier = 24.0f},
      {.head = 64, .heads = 16, .kv_heads = 2, .rows = 33, .cells = 512, .outlier = 24.0f},
      {.head = 128, .heads = 8, .kv_heads = 2, .rows = 2, .cells = 512, .outlier = 24.0f},
      {.head = 256, .heads = 8, .kv_heads = 4, .rows = 1, .cells = 512, .outlier = 24.0f},
  }};
  std::uint64_t seed = 900;
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    for (const AttentionCase& ac : cases) {
      SCOPED_TRACE(std::format("{} D {} heads {}/{} rows {} cells {} softcap {} outlier {}",
                               ggml_type_name(type), ac.head, ac.heads, ac.kv_heads, ac.rows,
                               ac.cells, ac.softcap, ac.outlier));
      const std::int64_t d = ac.head;
      const auto row_bytes = ggml_row_size(type, d);
      // K and V: each (KV head, cell) row quantized once; the device cache
      // holds a cell's heads together ([D · KV heads, cells]), the
      // reference's tensor each head's cells together ([D, cells, heads]).
      std::vector<std::byte> k_cache(row_bytes * N(ac.kv_heads * ac.cells));
      std::vector<std::byte> v_cache(k_cache.size());
      std::vector<std::byte> k_ref(k_cache.size());
      std::vector<std::byte> v_ref(k_cache.size());
      auto keys = Normal(++seed, N(d * ac.kv_heads * ac.cells));
      const auto vals = Normal(++seed, N(d * ac.kv_heads * ac.cells));
      if (ac.outlier != 0.0f) {
        const auto spread = Normal(++seed, N(ac.kv_heads * ac.cells), 0.25f);
        for (std::size_t row = 0; row < spread.size(); ++row)
          keys[(row * N(d)) + 5] += ac.outlier * (1.0f + spread[row]);
      }
      for (std::int64_t h = 0; h < ac.kv_heads; ++h) {
        for (std::int64_t cell = 0; cell < ac.cells; ++cell) {
          const std::size_t at = N(((h * ac.cells) + cell) * d);
          const auto k = EncodeRow(type, std::span(keys).subspan(at, N(d)));
          const auto v = EncodeRow(type, std::span(vals).subspan(at, N(d)));
          const std::size_t device = ((N(cell) * N(ac.kv_heads)) + N(h)) * row_bytes;
          const std::size_t host = ((N(h) * N(ac.cells)) + N(cell)) * row_bytes;
          std::ranges::copy(k, k_cache.begin() + static_cast<std::ptrdiff_t>(device));
          std::ranges::copy(v, v_cache.begin() + static_cast<std::ptrdiff_t>(device));
          std::ranges::copy(k, k_ref.begin() + static_cast<std::ptrdiff_t>(host));
          std::ranges::copy(v, v_ref.begin() + static_cast<std::ptrdiff_t>(host));
        }
      }
      auto queries = Normal(++seed, N(d * ac.rows * ac.heads));
      std::vector<float> sink_values;
      if (ac.outlier != 0.0f) {
        for (std::size_t row = 0; row < N(ac.rows * ac.heads); ++row)
          queries[(row * N(d)) + 5] += ac.outlier / 4.0f;
        sink_values = Normal(++seed, N(ac.heads), 2.0f);
        for (float& sink : sink_values)
          sink += ac.outlier * ac.outlier / 4.0f / std::sqrt(float(d));
      }
      // Causal over the filled cells: row r at position filled - rows + r.
      const std::int64_t mask_rows = ac.rows + (ac.rows % 2);
      const std::int64_t filled = ac.cells - 37;
      std::vector<float> mask(N(ac.cells * mask_rows), -std::numeric_limits<float>::infinity());
      for (std::int64_t r = 0; r < mask_rows; ++r) {
        const std::int64_t position = std::min(filled - 1, filled - ac.rows + r);
        ASSERT_GE(position, 0);  // every row sees a cell (a row that sees none is 0 / 0)
        for (std::int64_t cell = 0; cell <= position; ++cell) {
          mask[N((r * ac.cells) + cell)] = (cell % 5 == 1) ? -0.75f : 0.0f;
        }
      }
      const float scale = 1.0f / std::sqrt(static_cast<float>(d));

      // The reference executor.
      ir::Builder b;
      const auto shape = [](std::initializer_list<std::uint64_t> ne) {
        return llmp::format::ShapeOf(std::vector<std::uint64_t>(ne)).value();
      };
      const ir::TensorId q_id = b.Input(
          ir::Dense(Encoding::kF32,
                    shape({std::uint64_t(d), std::uint64_t(ac.rows), std::uint64_t(ac.heads)})));
      const llmp::format::TensorFormat kv_format{
          .encoding = EncodingOf(type),
          .layout = Layout::kGgmlBlocks,
          .shape = shape({std::uint64_t(d), std::uint64_t(ac.cells), std::uint64_t(ac.kv_heads)})};
      const ir::TensorId k_id = b.Input(kv_format);
      const ir::TensorId v_id = b.Input(kv_format);
      const ir::TensorId mask_id = b.Input(
          ir::Dense(Encoding::kF16, shape({std::uint64_t(ac.cells), std::uint64_t(mask_rows)})));
      ir::TensorId sinks_id{};
      if (!sink_values.empty())
        sinks_id = b.Input(ir::Dense(Encoding::kF32, shape({std::uint64_t(ac.heads)})));
      const ir::TensorId out_id = b.Attention(
          q_id, k_id, v_id, mask_id, sinks_id,
          ir::AttnParams{.scale = scale, .softcap = ac.softcap, .sinks = !sink_values.empty()});
      b.Output(out_id);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value());
      auto executor = ref::Executor::Create(*graph);
      ASSERT_TRUE(executor.has_value());
      ASSERT_TRUE(executor->BindValues(q_id, queries).has_value());
      const ref::PartView k_part{.bytes = k_ref};
      const ref::PartView v_part{.bytes = v_ref};
      ASSERT_TRUE(executor->Bind(k_id, std::span(&k_part, 1)).has_value());
      ASSERT_TRUE(executor->Bind(v_id, std::span(&v_part, 1)).has_value());
      ASSERT_TRUE(executor->BindValues(mask_id, mask).has_value());
      if (!sink_values.empty())
        ASSERT_TRUE(executor->BindValues(sinks_id, sink_values).has_value());
      ASSERT_TRUE(executor->Run().has_value());
      const auto want = Checked(executor->Values(out_id));

      // The device.
      auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, ac.rows, ac.heads), queries);
      auto* k_root = Place(ggml_new_tensor_2d(c(), type, d * ac.kv_heads, ac.cells), k_cache);
      auto* v_root = Place(ggml_new_tensor_2d(c(), type, d * ac.kv_heads, ac.cells), v_cache);
      auto* k = ggml_view_3d(c(), k_root, d, ac.cells, ac.kv_heads, k_root->nb[1], row_bytes, 0);
      auto* v = ggml_view_3d(c(), v_root, d, ac.cells, ac.kv_heads, v_root->nb[1], row_bytes, 0);
      TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(k_root->data));
      TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(v_root->data));
      std::vector<ggml_fp16_t> mask_bits(mask.size());
      for (std::size_t i = 0; i < mask.size(); ++i) mask_bits[i] = ggml_fp32_to_fp16(mask[i]);
      auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, ac.cells, mask_rows), mask_bits);
      auto* node = ggml_flash_attn_ext(c(), q, k, v, m, scale, 0.0f, ac.softcap);
      if (!sink_values.empty())
        ggml_flash_attn_ext_set_sinks(
            node, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, ac.heads), sink_values));
      ggml_prec_set_acc(node, GGML_PREC_F32);
      Place(node);
      ASSERT_TRUE(kg::CheckFlashAttnVecQuant(node));
      const auto plan = kg::PlanFlashAttnVecQuant(launch(), node);
      ASSERT_TRUE(plan.has_value());
      EXPECT_EQ(plan->columns_per_block, ac.rows == 1 ? 1 : 2);
      EXPECT_EQ(plan->mask_prepass, ac.rows >= 1024);
      Launched(kg::FlashAttnVecQuant(launch(), node), "the quantized vector attention");
      const auto got = Download(node);
      const double nmse = Nmse(got, want);
      EXPECT_LE(nmse, kFlashAttnNmse);
      EXPECT_TRUE(std::ranges::all_of(got, [](float x) { return std::isfinite(x); }));
      std::cout << std::format(
          "{} D {} heads {}/{} rows {} cells {} softcap {} outlier {}: NMSE {:.3e}\n",
          ggml_type_name(type), ac.head, ac.heads, ac.kv_heads, ac.rows, ac.cells, ac.softcap,
          ac.outlier, nmse);
    }
  }
}

// llmp.kv_decode.f16: a cache's read cells (a view at a whole cell) decoded
// to F16 equal the reference executor's decode of the same blocks, value
// for value (each d * q exact, rounded once to F16 on both sides); MXFP4 too
// (a weight's blocks: attention.mla's split k_b and v_b, slice GLM-MX).
TEST_F(KvQuantTest, BlockDecodeEqualsTheReferenceDecodeExactly) {
  struct DecodeCase {
    std::int64_t head, kv_heads, cells, first;
  };
  constexpr std::array<DecodeCase, 4> cases = {
      {{.head = 64, .kv_heads = 8, .cells = 37, .first = 5},
       {.head = 128, .kv_heads = 2, .cells = 300, .first = 0},
       {.head = 256, .kv_heads = 4, .cells = 17, .first = 3},
       {.head = 32, .kv_heads = 1, .cells = 1, .first = 9}}};
  std::uint64_t seed = 1300;
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_MXFP4}) {
    for (const DecodeCase& dc : cases) {
      SCOPED_TRACE(std::format("{} D {} KV heads {} cells {} from {}", ggml_type_name(type),
                               dc.head, dc.kv_heads, dc.cells, dc.first));
      const std::int64_t width = dc.head * dc.kv_heads;
      const std::int64_t total = dc.first + dc.cells;
      const auto row_bytes = ggml_row_size(type, width);
      auto values = Normal(++seed, N(width * total), 3.0f);
      // An outlier per row, and a block of zeros (a zero scale).
      for (std::int64_t cell = 0; cell < total; ++cell) values[N((cell * width) + 7)] += 40.0f;
      std::fill_n(values.begin() + static_cast<std::ptrdiff_t>(width * (total - 1)), 32, 0.0f);
      std::vector<std::byte> cache;
      for (std::int64_t cell = 0; cell < total; ++cell) {
        const auto row = EncodeRow(type, std::span(values).subspan(N(cell * width), N(width)));
        cache.insert(cache.end(), row.begin(), row.end());
      }
      // MXFP4: scales at the ends of F16's range (e 0 and 1 underflow, 110
      // subnormal, 143 and 150 overflow to infinity) and codes of both signs
      // in a read cell's first blocks; 0xFF (NaN) never occurs in a weight.
      if (type == GGML_TYPE_MXFP4) {
        constexpr std::array<std::uint8_t, 6> kScales{0, 1, 110, 127, 143, 150};
        const std::size_t blocks = N(width) / kBlock;
        for (std::size_t k = 0; k < kScales.size() && k < blocks; ++k) {
          std::byte* block = cache.data() + (row_bytes * N(dc.first)) + (k * 17);
          block[0] = std::byte{kScales[k]};
          for (std::size_t q = 0; q < 16; ++q) block[1 + q] = std::byte(((q ^ k) << 4U) | q);
        }
      }
      // The reference: the read cells' blocks, decoded to F16.
      ir::Builder b;
      const auto shape = [](std::initializer_list<std::uint64_t> ne) {
        return llmp::format::ShapeOf(std::vector<std::uint64_t>(ne)).value();
      };
      const ir::TensorId in = b.Input(llmp::format::TensorFormat{
          .encoding = EncodingOf(type),
          .layout = Layout::kGgmlBlocks,
          .shape = shape({std::uint64_t(width), std::uint64_t(dc.cells)})});
      const ir::TensorId out = b.Convert(in, Encoding::kF16);
      b.Output(out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value());
      auto executor = ref::Executor::Create(*graph);
      ASSERT_TRUE(executor.has_value());
      const std::span<const std::byte> read =
          std::span(cache).subspan(row_bytes * N(dc.first), row_bytes * N(dc.cells));
      const ref::PartView part{.bytes = read};
      ASSERT_TRUE(executor->Bind(in, std::span(&part, 1)).has_value());
      ASSERT_TRUE(executor->Run().has_value());
      const auto want = Checked(executor->Values(out));

      // The device: [D, KV heads, cells] of the cache from cell `first`.
      auto* root = Place(ggml_new_tensor_2d(c(), type, width, total), cache);
      auto* view =
          ggml_view_3d(c(), root, dc.head, dc.kv_heads, dc.cells, ggml_row_size(type, dc.head),
                       root->nb[1], root->nb[1] * N(dc.first));
      TensorArena::Bind(view,
                        reinterpret_cast<std::uintptr_t>(root->data) + (root->nb[1] * N(dc.first)));
      auto* destination =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, dc.head, dc.kv_heads, dc.cells));
      auto* node = ggml_cpy(c(), view, destination);
      TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(destination->data));
      ASSERT_TRUE(kg::CheckKvDecodeF16(node));
      Launched(kg::KvDecodeF16(launch(), node), "the block decode");
      const auto bits = Download<ggml_fp16_t>(destination);
      ASSERT_EQ(bits.size(), want.size());
      std::size_t differ = 0;
      for (std::size_t i = 0; i < bits.size(); ++i) {
        if (ggml_fp16_to_fp32(bits[i]) != static_cast<float>(want[i])) ++differ;
      }
      EXPECT_EQ(differ, 0U);
      // And GGML's own CPU decode (dequantize_row_*), rounded once to F16.
      {
        std::vector<float> ggml_values(bits.size());
        ggml_get_type_traits(type)->to_float(read.data(), ggml_values.data(),
                                             static_cast<std::int64_t>(ggml_values.size()));
        std::size_t differ_ggml = 0;
        for (std::size_t i = 0; i < bits.size(); ++i) {
          const float rounded = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ggml_values[i]));
          if (ggml_fp16_to_fp32(bits[i]) != rounded) ++differ_ggml;
        }
        EXPECT_EQ(differ_ggml, 0U);
      }

      // Also exercise the 2-byte-aligned (non-8-byte-aligned) fallback path.
      {
        const std::size_t bytes = ggml_nbytes(destination);
        const std::uint64_t unaligned_addr = Allocate(bytes + 2) + 2;
        auto* unaligned_dst =
            ggml_new_tensor_3d(c(), GGML_TYPE_F16, dc.head, dc.kv_heads, dc.cells);
        TensorArena::Bind(unaligned_dst, unaligned_addr);
        auto* unaligned_node = ggml_cpy(c(), view, unaligned_dst);
        TensorArena::Bind(unaligned_node, unaligned_addr);
        ASSERT_TRUE(kg::CheckKvDecodeF16(unaligned_node));
        Launched(kg::KvDecodeF16(launch(), unaligned_node), "the unaligned block decode");
        EXPECT_EQ(Download<ggml_fp16_t>(unaligned_dst), bits);
      }

      // A view skipping a KV head between cells is not contiguous.
      if (dc.kv_heads > 1 && dc.cells > 1) {
        auto* gappy = ggml_view_3d(c(), root, dc.head, dc.kv_heads - 1, dc.cells,
                                   ggml_row_size(type, dc.head), root->nb[1], 0);
        TensorArena::Bind(gappy, reinterpret_cast<std::uintptr_t>(root->data));
        auto* small =
            Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, dc.head, dc.kv_heads - 1, dc.cells));
        auto* refused = ggml_cpy(c(), gappy, small);
        TensorArena::Bind(refused, reinterpret_cast<std::uintptr_t>(small->data));
        EXPECT_FALSE(kg::CheckKvDecodeF16(refused));
      }
    }
  }
}

TEST_F(KvQuantTest, ChecksRefuseWhatTheKernelsWouldNotTake) {
  const auto attention = [&](ggml_type k_type, ggml_type v_type, std::int64_t d, std::int64_t cells,
                             float softcap) {
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, 1, 4));
    auto* k = Place(ggml_new_tensor_3d(c(), k_type, d, cells, 2));
    auto* v = Place(ggml_new_tensor_3d(c(), v_type, d, cells, 2));
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, cells, 1));
    auto* node = ggml_flash_attn_ext(c(), q, k, v, m, 0.125f, 0.0f, softcap);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    return Place(node);
  };
  EXPECT_TRUE(kg::CheckFlashAttnVecQuant(attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 0)));
  EXPECT_TRUE(kg::CheckFlashAttnVecQuant(attention(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 256, 256, 9)));
  for (const auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) {
    EXPECT_TRUE(kg::CheckFlashAttnVecQuant(attention(type, type, 128, 256, 0)));
    EXPECT_TRUE(kg::CheckFlashAttnVecQuant(attention(type, type, 128, 256, 9)));
  }
  // An otherwise valid equal-length indexed mask must not enter a native
  // contiguous-KV plan, regardless of the map's contents.
  auto* indexed = attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 0);
  ASSERT_TRUE(kg::CheckFlashAttnVecQuant(indexed));
  indexed->src[5] = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 256));
  EXPECT_FALSE(kg::CheckFlashAttnVecQuant(indexed));
  EXPECT_EQ(FailedCode(kg::FlashAttnVecQuant(launch(), indexed)), KernelError::kRejected);
  indexed->src[5] = nullptr;
  EXPECT_TRUE(kg::CheckFlashAttnVecQuant(indexed));
  // Mixed encodings, an F16 V, D 192, softcap at D 64, unpadded cells.
  for (ggml_tensor* node : {attention(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, 64, 256, 0),
                            attention(GGML_TYPE_Q8_0, GGML_TYPE_F16, 64, 256, 0),
                            attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 192, 256, 0),
                            attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 5),
                            attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 320, 0)}) {
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(node));
    EXPECT_EQ(FailedCode(kg::FlashAttnVecQuant(launch(), node)), KernelError::kRejected);
  }
  // A K view whose head stride is not whole blocks.
  {
    auto* node = attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 0);
    auto* k = node->src[1];
    k->nb[2] += 2;
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(node));
    k->nb[2] -= 2;
  }
  // Sinks: one F32 sink per query head is taken (the vector kernel reads
  // them, fattn-vec.cuh); another count or encoding is not.
  {
    auto* node = attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 0);
    auto* sinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, 4));
    ggml_flash_attn_ext_set_sinks(node, sinks);
    EXPECT_TRUE(kg::CheckFlashAttnVecQuant(node));
  }
  for (const auto& [type, count] :
       {std::pair{GGML_TYPE_F32, std::int64_t{3}}, std::pair{GGML_TYPE_F16, std::int64_t{4}}}) {
    auto* node = attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 64, 256, 0);
    // ggml_flash_attn_ext_add_sinks asserts both, so attach them directly.
    node->src[4] = Place(ggml_new_tensor_1d(c(), type, count));
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(node));
    EXPECT_EQ(FailedCode(kg::FlashAttnVecQuant(launch(), node)), KernelError::kRejected);
  }
  // D 512 is compiled for Q8_0 (Gemma 4's global layers), not for Q4_0.
  EXPECT_TRUE(kg::CheckFlashAttnVecQuant(attention(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 512, 256, 0)));
  {
    auto* node = attention(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 512, 256, 0);
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(node));
    EXPECT_EQ(FailedCode(kg::FlashAttnVecQuant(launch(), node)), KernelError::kRejected);
  }

  const auto store = [&](ggml_type values, ggml_type dest, ggml_type ids) {
    auto* v = Place(ggml_new_tensor_2d(c(), values, 64, 2));
    auto* cache = Place(ggml_new_tensor_2d(c(), dest, 64, 16));
    auto* index = Place(ggml_new_tensor_1d(c(), ids, 2));
    auto* node = ggml_set_rows(c(), cache, v, index);
    TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(cache->data));
    return node;
  };
  EXPECT_TRUE(kg::CheckSetRowsQuant(store(GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_I32)));
  for (ggml_tensor* node : {store(GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_I64),
                            store(GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_I64),
                            store(GGML_TYPE_F32, GGML_TYPE_Q5_0, GGML_TYPE_I64)}) {
    EXPECT_FALSE(kg::CheckSetRowsQuant(node));
    EXPECT_EQ(FailedCode(kg::SetRowsQuant(launch(), node)), KernelError::kRejected);
  }
  // A destination overlapping its rows.
  {
    auto* node = store(GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_I64);
    TensorArena::Bind(node->src[0], reinterpret_cast<std::uintptr_t>(node->data));
    EXPECT_FALSE(kg::CheckSetRowsQuant(node));
  }

  const auto rope_store = [&](int mode, ggml_type dest, std::int64_t head) {
    auto* x = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, head, 2, 3));
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, 3));
    auto* rope = ggml_rope_ext(c(), x, pos, nullptr, static_cast<int>(head), mode, 4096, 10000.0f,
                               1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    Place(rope);
    auto* flat = ggml_view_2d(c(), rope, head * 2, 3, rope->nb[2], 0);
    TensorArena::Bind(flat, reinterpret_cast<std::uintptr_t>(rope->data));
    auto* cache = Place(ggml_new_tensor_2d(c(), dest, head * 2, 64));
    auto* index = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, 3));
    auto* node = ggml_set_rows(c(), cache, flat, index);
    TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(cache->data));
    return std::pair{rope, node};
  };
  {
    const auto [rope, node] = rope_store(GGML_ROPE_TYPE_NEOX, GGML_TYPE_Q8_0, 64);
    EXPECT_TRUE(kg::CheckRopeSetRowsQuant(rope, node));
  }
  for (const auto& [rope, node] : {rope_store(GGML_ROPE_TYPE_NORMAL, GGML_TYPE_Q8_0, 64),
                                   rope_store(GGML_ROPE_TYPE_NEOX, GGML_TYPE_F16, 64),
                                   rope_store(GGML_ROPE_TYPE_NEOX, GGML_TYPE_Q8_0, 80)}) {
    EXPECT_FALSE(kg::CheckRopeSetRowsQuant(rope, node));
    EXPECT_EQ(FailedCode(kg::RopeSetRowsQuant(launch(), rope, node)), KernelError::kRejected);
  }
}

TEST_F(KvQuantTest, TheRegistryDeclaresEachWithItsCapability) {
  namespace ex = llmp::execution;
  const std::vector<ex::Implementation> declared = kg::Implementations();
  const auto registry = Checked(ex::Registry::Create(declared));
  for (const std::string_view name :
       {kg::kFlashAttnVecQ8Name, kg::kFlashAttnVecQ4Name, kg::kFlashAttnVecQ4_1Name,
        kg::kFlashAttnVecNvfp4Name, kg::kSetRowsQuantName, kg::kSetRowsQuantGroupName,
        kg::kRopeSetRowsQuantName}) {
    const std::size_t index = registry.Find(name).value_or(registry.size());
    ASSERT_LT(index, registry.size()) << name;
    const ex::Implementation& implementation = registry.at(index);
    ASSERT_TRUE(implementation.capability.has_value()) << name;
    const bool is_attn = name == kg::kFlashAttnVecQ8Name || name == kg::kFlashAttnVecQ4Name ||
                         name == kg::kFlashAttnVecQ4_1Name || name == kg::kFlashAttnVecNvfp4Name;
    EXPECT_EQ(implementation.capability->rung,
              is_attn ? ex::Rung::kOnChipDecode : ex::Rung::kNative);
    EXPECT_EQ(implementation.capability->expansion, ex::Expansion::kNone);
    EXPECT_FALSE(implementation.capability->lossy);
    const auto kernel = kg::Kernel::Bind(implementation);
    ASSERT_TRUE(kernel.has_value()) << name;
    EXPECT_EQ(kernel->name(), name);
  }
  const auto arch = static_cast<std::uint32_t>(ComputeCapability());
  const auto names = [&](const ex::CapabilityQuery& query) {
    std::vector<std::string> out;
    for (const std::size_t i : ex::Candidates(registry, query)) {
      out.push_back(registry.at(i).name);
    }
    return out;
  };
  using Of = std::vector<std::string>;
  const auto dense = [](std::uint8_t operand, Encoding e) {
    return ex::OperandFormat{.operand = operand, .encoding = e, .layout = Layout::kDense};
  };
  const auto blocks = [](std::uint8_t operand, Encoding e) {
    return ex::OperandFormat{.operand = operand, .encoding = e, .layout = Layout::kGgmlBlocks};
  };
  const auto attention = [&](Encoding kv, std::uint64_t d, std::uint64_t rows, std::uint32_t on) {
    const std::array<ex::OperandFormat, 4> operands = {dense(0, Encoding::kF32), blocks(1, kv),
                                                       blocks(2, kv), dense(3, Encoding::kF16)};
    return names({.op = ir::Primitive(ir::Op::kAttention),
                  .operands = operands,
                  .rows = rows,
                  .k = d,
                  .n = d,
                  .arch = on,
                  .features = ex::FeaturesForArch(on),
                  .capturable = true});
  };
  // Decode and prefill rows alike: nothing expands.
  for (const std::uint64_t rows : {1U, 2U, 512U}) {
    EXPECT_EQ(attention(Encoding::kQ8_0, 256, rows, arch),
              Of{std::string(kg::kFlashAttnVecQ8Name)});
    EXPECT_EQ(attention(Encoding::kQ4_0, 64, rows, arch), Of{std::string(kg::kFlashAttnVecQ4Name)});
    EXPECT_EQ(attention(Encoding::kQ8_0, 128, rows, arch),
              Of{std::string(kg::kFlashAttnVecQ8Name)});
    EXPECT_EQ(attention(Encoding::kQ4_0, 128, rows, arch),
              Of{std::string(kg::kFlashAttnVecQ4Name)});
  }
  EXPECT_EQ(attention(Encoding::kQ8_0, 192, 1, arch), Of{});
  EXPECT_EQ(attention(Encoding::kQ4_0, 192, 1, arch), Of{});
  // D 512 (Gemma 4's global layers) is compiled for Q8_0 alone.
  EXPECT_EQ(attention(Encoding::kQ8_0, 512, 1, arch), Of{std::string(kg::kFlashAttnVecQ8Name)});
  EXPECT_EQ(attention(Encoding::kQ4_0, 512, 1, arch), Of{});
  EXPECT_EQ(attention(Encoding::kQ5_0, 256, 1, arch), Of{});
  EXPECT_EQ(attention(Encoding::kQ8_0, 256, 1, 75), Of{});  // no SASS/PTX for sm_75
  // Q4_1 and NVFP4 native MMA attention: D 64/128 on FP16-MMA GPUs, no softcap.
  const auto nvfp4_blocks = [](std::uint8_t operand) {
    return ex::OperandFormat{
        .operand = operand, .encoding = Encoding::kNvfp4, .layout = Layout::kGgmlNvfp4Blocks};
  };
  const auto nvfp4_attn = [&](std::uint64_t d, std::uint64_t rows, std::uint32_t on,
                              std::uint32_t features = ex::kF16Mma) {
    const std::array<ex::OperandFormat, 4> operands = {dense(0, Encoding::kF32), nvfp4_blocks(1),
                                                       nvfp4_blocks(2), dense(3, Encoding::kF16)};
    return names({.op = ir::Primitive(ir::Op::kAttention),
                  .operands = operands,
                  .rows = rows,
                  .k = d,
                  .n = d,
                  .arch = on,
                  .features = features,
                  .capturable = true});
  };
  for (const std::uint64_t rows : {1U, 4U, 16U}) {
    EXPECT_EQ(attention(Encoding::kQ4_1, 64, rows, arch),
              Of{std::string(kg::kFlashAttnVecQ4_1Name)});
    EXPECT_EQ(attention(Encoding::kQ4_1, 128, rows, arch),
              Of{std::string(kg::kFlashAttnVecQ4_1Name)});
    EXPECT_EQ(nvfp4_attn(64, rows, arch), Of{std::string(kg::kFlashAttnVecNvfp4Name)});
    EXPECT_EQ(nvfp4_attn(128, rows, arch), Of{std::string(kg::kFlashAttnVecNvfp4Name)});
  }
  EXPECT_EQ(attention(Encoding::kQ4_1, 256, 1, arch), Of{});
  EXPECT_EQ(nvfp4_attn(256, 1, arch), Of{});
  EXPECT_EQ(nvfp4_attn(128, 1, arch, /*features=*/0), Of{});
  EXPECT_EQ(nvfp4_attn(128, 1, 75), Of{});
  // F32 sinks are taken; sinks in another encoding are not.
  for (const auto& [sink, want] :
       {std::pair{Encoding::kF32, Of{std::string(kg::kFlashAttnVecQ8Name)}},
        std::pair{Encoding::kF16, Of{}}}) {
    const std::array<ex::OperandFormat, 5> with_sinks = {
        dense(0, Encoding::kF32), blocks(1, Encoding::kQ8_0), blocks(2, Encoding::kQ8_0),
        dense(3, Encoding::kF16), dense(4, sink)};
    EXPECT_EQ(names({.op = ir::Primitive(ir::Op::kAttention),
                     .operands = with_sinks,
                     .rows = 1,
                     .k = 256,
                     .n = 256,
                     .arch = arch}),
              want);
  }
  const std::array<ex::OperandFormat, 3> store = {
      blocks(0, Encoding::kQ4_0), dense(1, Encoding::kF32), dense(2, Encoding::kI32)};
  EXPECT_EQ(names({.op = ir::Primitive(ir::Op::kCacheStore),
                   .operands = store,
                   .rows = 7,
                   .k = 1024,
                   .arch = arch,
                   .row_invariant = true}),
            Of{std::string(kg::kSetRowsQuantName)});
  EXPECT_EQ(names({.op = ir::Primitive(ir::Op::kCacheStore),
                   .operands = store,
                   .rows = 7,
                   .k = 48,
                   .arch = arch}),
            Of{});
  // The grouped store is a batch: a member store's query under the
  // grouped_stores key, two to sixteen of them (the planner's batch).
  const std::array<ex::OperandFormat, 3> member = {
      blocks(0, Encoding::kQ8_0), dense(1, Encoding::kF32), dense(2, Encoding::kI64)};
  EXPECT_EQ(names({.op = ir::Fused(ir::FusedKind::kGroupedStores),
                   .operands = member,
                   .rows = 3,
                   .k = 1024,
                   .arch = arch}),
            Of{std::string(kg::kSetRowsQuantGroupName)});
  EXPECT_EQ(registry.at(registry.Find(kg::kSetRowsQuantGroupName).value()).capability->batch, 16U);
  const std::array<ex::OperandFormat, 5> rope = {
      dense(0, Encoding::kF32), dense(1, Encoding::kI32), blocks(2, Encoding::kQ8_0),
      dense(3, Encoding::kI64), dense(4, Encoding::kF32)};
  // Missing parameters cannot establish the fusion's rotation contract.
  EXPECT_EQ(names({.op = ir::Fused(ir::FusedKind::kRopeStore),
                   .operands = rope,
                   .rows = 1,
                   .k = 1024,
                   .arch = arch}),
            Of{});
  ir::RopeParams rope_params{.mode = ir::RopeMode::kNeox, .dims = 256};
  EXPECT_EQ(names({.op = ir::Fused(ir::FusedKind::kRopeStore),
                   .operands = rope,
                   .rows = 1,
                   .k = 1024,
                   .arch = arch,
                   .params = std::as_bytes(std::span(&rope_params, 1))}),
            Of{std::string(kg::kRopeSetRowsQuantName)});
  rope_params.llama3 = true;
  EXPECT_EQ(names({.op = ir::Fused(ir::FusedKind::kRopeStore),
                   .operands = rope,
                   .rows = 1,
                   .k = 1024,
                   .arch = arch,
                   .params = std::as_bytes(std::span(&rope_params, 1))}),
            Of{});
  rope_params.llama3 = false;
  const std::array<ex::OperandFormat, 4> f16_rope = {
      dense(0, Encoding::kF32), dense(1, Encoding::kI32), dense(2, Encoding::kF16),
      dense(3, Encoding::kI64)};
  EXPECT_EQ(names({.op = ir::Fused(ir::FusedKind::kRopeStore),
                   .operands = f16_rope,
                   .rows = 1,
                   .k = 1024,
                   .arch = arch,
                   .params = std::as_bytes(std::span(&rope_params, 1))}),
            Of{"ggml.rope_set_rows.fused"});
}

TEST_F(KvQuantTest, Fp8KvStoreDecodeAndFlashAttnMatchesReference) {
  struct Case {
    std::int64_t d;
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t cells;
    std::int64_t rows;
    float softcap;
    bool use_sinks;
    bool ids32 = false;
    bool all_masked = false;
  };
  const std::array<Case, 10> cases = {{
      {.d = 64,
       .heads = 4,
       .kv_heads = 2,
       .cells = 256,
       .rows = 1,
       .softcap = 0.0F,
       .use_sinks = false},
      {.d = 128,
       .heads = 8,
       .kv_heads = 2,
       .cells = 1024,
       .rows = 1,
       .softcap = 0.0F,
       .use_sinks = true},
      {.d = 128,
       .heads = 4,
       .kv_heads = 2,
       .cells = 512,
       .rows = 2,
       .softcap = 50.0F,
       .use_sinks = false,
       .ids32 = true},
      {.d = 256,
       .heads = 4,
       .kv_heads = 2,
       .cells = 256,
       .rows = 1,
       .softcap = 30.0F,
       .use_sinks = false},
      {.d = 512,
       .heads = 4,
       .kv_heads = 2,
       .cells = 256,
       .rows = 1,
       .softcap = 0.0F,
       .use_sinks = false},
      {.d = 128,
       .heads = 4,
       .kv_heads = 2,
       .cells = 512,
       .rows = 1,
       .softcap = 0.0F,
       .use_sinks = false,
       .all_masked = true},
      // GQA-packed split-K MMA decode (cells >= 1024, gqa >= 3, D=64/128).
      {.d = 64,
       .heads = 12,
       .kv_heads = 2,
       .cells = 1280,
       .rows = 1,
       .softcap = 0.0F,
       .use_sinks = false},
      {.d = 128,
       .heads = 14,
       .kv_heads = 2,
       .cells = 1280,
       .rows = 3,
       .softcap = 30.0F,
       .use_sinks = true,
       .ids32 = true},
      // On-chip dequant Tensor-Core MMA prefill (rows >= 16, D=64/128, tail rows & tail cells).
      {.d = 64,
       .heads = 8,
       .kv_heads = 2,
       .cells = 173,
       .rows = 71,
       .softcap = 0.0F,
       .use_sinks = false},
      {.d = 128,
       .heads = 8,
       .kv_heads = 2,
       .cells = 192,
       .rows = 80,
       .softcap = 50.0F,
       .use_sinks = true},
  }};
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(
        std::format("case={} d={} cells={} rows={} softcap={} sinks={} ids32={} all_masked={}", ci,
                    tc.d, tc.cells, tc.rows, tc.softcap, tc.use_sinks, tc.ids32, tc.all_masked));
    const std::int64_t kv_width = tc.kv_heads * tc.d;
    const auto k_src_vals = Normal(1100 + ci * 10, N(kv_width * tc.cells));
    const auto v_src_vals = Normal(1101 + ci * 10, N(kv_width * tc.cells));
    auto* k_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kv_width, tc.cells), k_src_vals);
    auto* v_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kv_width, tc.cells), v_src_vals);
    ggml_tensor* id_t = nullptr;
    if (tc.ids32) {
      std::vector<std::int32_t> ids32(N(tc.cells));
      for (std::int64_t i = 0; i < tc.cells; ++i) ids32[N(i)] = static_cast<std::int32_t>(i);
      id_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tc.cells), ids32);
    } else {
      std::vector<std::int64_t> ids64(N(tc.cells));
      for (std::int64_t i = 0; i < tc.cells; ++i) ids64[N(i)] = i;
      id_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tc.cells), ids64);
    }
    const std::vector<std::byte> zeros(N(kv_width * tc.cells), std::byte{0});
    auto* k_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, kv_width, tc.cells), zeros);
    auto* v_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, kv_width, tc.cells), zeros);

    auto* k_store = ggml_set_rows(c(), k_cache, k_src, id_t);
    auto* v_store = ggml_set_rows(c(), v_cache, v_src, id_t);
    TensorArena::Bind(k_store, reinterpret_cast<std::uintptr_t>(k_cache->data));
    TensorArena::Bind(v_store, reinterpret_cast<std::uintptr_t>(v_cache->data));
    Launched(kg::SetRowsFp8(launch(), k_store), "SetRowsFp8 K");
    Launched(kg::SetRowsFp8(launch(), v_store), "SetRowsFp8 V");

    // Decode FP8 K and V caches to F16 on GPU and download as ground truth for attention.
    auto* k_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kv_width, tc.cells),
                            std::vector<ggml_fp16_t>(N(kv_width * tc.cells), ggml_fp32_to_fp16(0)));
    auto* v_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kv_width, tc.cells),
                            std::vector<ggml_fp16_t>(N(kv_width * tc.cells), ggml_fp32_to_fp16(0)));
    auto* k_dec = ggml_cpy(c(), k_cache, k_f16_dst);
    auto* v_dec = ggml_cpy(c(), v_cache, v_f16_dst);
    TensorArena::Bind(k_dec, reinterpret_cast<std::uintptr_t>(k_f16_dst->data));
    TensorArena::Bind(v_dec, reinterpret_cast<std::uintptr_t>(v_f16_dst->data));
    Launched(kg::KvDecodeFp8F16(launch(), k_dec), "KvDecodeFp8F16 K");
    Launched(kg::KvDecodeFp8F16(launch(), v_dec), "KvDecodeFp8F16 V");
    const auto k_f16 = Download<ggml_fp16_t>(k_f16_dst);
    const auto v_f16 = Download<ggml_fp16_t>(v_f16_dst);

    // Verify decoded FP8 values stay close to original F32 values (E4M3 3-bit mantissa).
    double max_quant_err = 0.0;
    for (std::size_t i = 0; i < k_src_vals.size(); ++i) {
      const double ref_v = k_src_vals[i];
      const double got_v = ggml_fp16_to_fp32(k_f16[i]);
      const double tol = std::max(0.08 * std::abs(ref_v), 0.01);
      EXPECT_LE(std::abs(got_v - ref_v), tol);
      max_quant_err = std::max(max_quant_err, std::abs(got_v - ref_v));
    }
    EXPECT_LT(max_quant_err, 0.5);

    // Run direct FP8 vector flash attention.
    const auto q_vals = Normal(1102 + ci * 10, N(tc.d * tc.rows * tc.heads));
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.rows, tc.heads), q_vals);
    auto* k_3d =
        ggml_view_3d(c(), k_cache, tc.d, tc.kv_heads, tc.cells, static_cast<std::size_t>(tc.d),
                     static_cast<std::size_t>(kv_width), 0);
    auto* v_3d =
        ggml_view_3d(c(), v_cache, tc.d, tc.kv_heads, tc.cells, static_cast<std::size_t>(tc.d),
                     static_cast<std::size_t>(kv_width), 0);
    auto* k_perm = ggml_permute(c(), k_3d, 0, 2, 1, 3);
    auto* v_perm = ggml_permute(c(), v_3d, 0, 2, 1, 3);
    TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
    TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(v_cache->data));
    TensorArena::Bind(k_perm, reinterpret_cast<std::uintptr_t>(k_cache->data));
    TensorArena::Bind(v_perm, reinterpret_cast<std::uintptr_t>(v_cache->data));

    std::vector<ggml_fp16_t> mask_vals(N(tc.cells * tc.rows));
    const std::int64_t visible = tc.all_masked ? 0 : tc.cells - 17;
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      for (std::int64_t cell = 0; cell < tc.cells; ++cell) {
        const float mv = cell < visible ? 0.0F : -std::numeric_limits<float>::infinity();
        mask_vals[N(r * tc.cells + cell)] = ggml_fp32_to_fp16(mv);
      }
    }
    auto* mask = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.cells, tc.rows), mask_vals);
    std::vector<float> sink_vals;
    ggml_tensor* sinks = nullptr;
    if (tc.use_sinks) {
      sink_vals = Normal(1103 + ci * 10, N(tc.heads));
      sinks = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, tc.heads), sink_vals);
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(tc.d));
    auto* out = Place(ggml_flash_attn_ext(c(), q, k_perm, v_perm, mask, scale, 0.0F, tc.softcap),
                      std::vector<float>(N(tc.d * tc.heads * tc.rows), 0.0F));
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (sinks != nullptr) ggml_flash_attn_ext_set_sinks(out, sinks);
    Launched(kg::FlashAttnVecFp8(launch(), out), "FlashAttnVecFp8");
    const auto got = Download<float>(out);

    // Exact CPU F32 reference over the FP8-decoded K and V values.
    const std::int64_t gqa = tc.heads / tc.kv_heads;
    double max_attn_err = 0.0;
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        const float* qr = q_vals.data() + ((h * tc.rows + r) * tc.d);
        std::vector<double> scores(N(tc.cells), -std::numeric_limits<double>::infinity());
        double m = tc.use_sinks ? static_cast<double>(sink_vals[N(h)])
                                : -std::numeric_limits<double>::infinity();
        for (std::int64_t cell = 0; cell < visible; ++cell) {
          double dot = 0.0;
          for (std::int64_t j = 0; j < tc.d; ++j) {
            const double kv = ggml_fp16_to_fp32(k_f16[N((cell * tc.kv_heads + kvh) * tc.d + j)]);
            dot += static_cast<double>(qr[j]) * kv;
          }
          double sc = dot * static_cast<double>(scale);
          if (tc.softcap > 0.0F) {
            sc = static_cast<double>(tc.softcap) * std::tanh(sc / static_cast<double>(tc.softcap));
          }
          scores[N(cell)] = sc;
          m = std::max(m, sc);
        }
        double denom = tc.use_sinks ? std::exp(static_cast<double>(sink_vals[N(h)]) - m) : 0.0;
        for (std::int64_t cell = 0; cell < visible; ++cell) {
          scores[N(cell)] = std::exp(scores[N(cell)] - m);
          denom += scores[N(cell)];
        }
        for (std::int64_t j = 0; j < tc.d; ++j) {
          double acc = 0.0;
          for (std::int64_t cell = 0; cell < visible; ++cell) {
            const double vv = ggml_fp16_to_fp32(v_f16[N((cell * tc.kv_heads + kvh) * tc.d + j)]);
            acc += scores[N(cell)] * vv;
          }
          const double ref_out = denom > 0.0 ? acc / denom : 0.0;
          const double got_out = got[N(((r * tc.heads + h) * tc.d) + j)];
          max_attn_err = std::max(max_attn_err, std::abs(got_out - ref_out));
        }
      }
    }
    EXPECT_LT(max_attn_err, 1e-3);
  }
}

TEST_F(KvQuantTest, QsaAttnFp8MatchesReference) {
  struct Case {
    std::int64_t d;
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t cells;
    std::int64_t rows;
    std::int64_t kept;  // finite selected cells per row (<= row_stride)
    std::int64_t row_stride;
  };
  const std::array<Case, 6> cases = {{
      // Legacy MMA path (d == 256, heads/kv_heads <= 16), decode t=1 with split-K shares > 1.
      {.d = 256,
       .heads = 16,
       .kv_heads = 2,
       .cells = 1024,
       .rows = 1,
       .kept = 240,
       .row_stride = 256},
      // Legacy MMA path, multi-row t=4 with partial gather and -1 sentinels.
      {.d = 256, .heads = 8, .kv_heads = 2, .cells = 512, .rows = 4, .kept = 73, .row_stride = 96},
      // Prefill t=96 (shares == 1, L2-grouped grid), kGroupLe8 == true, non-32-aligned row_stride.
      {.d = 256,
       .heads = 16,
       .kv_heads = 2,
       .cells = 512,
       .rows = 96,
       .kept = 113,
       .row_stride = 144},
      // Prefill t=67 (t % 4 == 3 tail CTA, sorted 4-way merge + refill), group == 4.
      {.d = 256,
       .heads = 8,
       .kv_heads = 2,
       .cells = 512,
       .rows = 67,
       .kept = 96,
       .row_stride = 112},
      // Prefill t=96 (shares == 1, L2-grouped grid), kGroupLe8 == false (group == 12).
      {.d = 256,
       .heads = 24,
       .kv_heads = 2,
       .cells = 512,
       .rows = 96,
       .kept = 105,
       .row_stride = 112},
      // Generic path (d == 128).
      {.d = 128, .heads = 8, .kv_heads = 2, .cells = 512, .rows = 2, .kept = 55, .row_stride = 64},
  }};
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(std::format("case={} d={} heads={} kv_heads={} rows={} kept={}", ci, tc.d,
                             tc.heads, tc.kv_heads, tc.rows, tc.kept));
    const std::int64_t kv_width = tc.kv_heads * tc.d;
    const auto k_src_vals = Normal(2100 + ci * 10, N(kv_width * tc.cells));
    const auto v_src_vals = Normal(2101 + ci * 10, N(kv_width * tc.cells));
    auto* k_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kv_width, tc.cells), k_src_vals);
    auto* v_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kv_width, tc.cells), v_src_vals);
    std::vector<std::int64_t> ids64(N(tc.cells));
    for (std::int64_t i = 0; i < tc.cells; ++i) ids64[N(i)] = i;
    auto* id_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tc.cells), ids64);

    const std::vector<std::byte> zeros(N(kv_width * tc.cells), std::byte{0});
    auto* k_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, kv_width, tc.cells), zeros);
    auto* v_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, kv_width, tc.cells), zeros);
    auto* k_store = ggml_set_rows(c(), k_cache, k_src, id_t);
    auto* v_store = ggml_set_rows(c(), v_cache, v_src, id_t);
    TensorArena::Bind(k_store, reinterpret_cast<std::uintptr_t>(k_cache->data));
    TensorArena::Bind(v_store, reinterpret_cast<std::uintptr_t>(v_cache->data));
    Launched(kg::SetRowsFp8(launch(), k_store), "SetRowsFp8 K");
    Launched(kg::SetRowsFp8(launch(), v_store), "SetRowsFp8 V");

    // Decode FP8 K and V caches to F16 on GPU as exact reference values.
    auto* k_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kv_width, tc.cells),
                            std::vector<ggml_fp16_t>(N(kv_width * tc.cells), ggml_fp32_to_fp16(0)));
    auto* v_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kv_width, tc.cells),
                            std::vector<ggml_fp16_t>(N(kv_width * tc.cells), ggml_fp32_to_fp16(0)));
    auto* k_dec = ggml_cpy(c(), k_cache, k_f16_dst);
    auto* v_dec = ggml_cpy(c(), v_cache, v_f16_dst);
    TensorArena::Bind(k_dec, reinterpret_cast<std::uintptr_t>(k_f16_dst->data));
    TensorArena::Bind(v_dec, reinterpret_cast<std::uintptr_t>(v_f16_dst->data));
    Launched(kg::KvDecodeFp8F16(launch(), k_dec), "KvDecodeFp8F16 K");
    Launched(kg::KvDecodeFp8F16(launch(), v_dec), "KvDecodeFp8F16 V");
    const auto k_f16 = Download<ggml_fp16_t>(k_f16_dst);
    const auto v_f16 = Download<ggml_fp16_t>(v_f16_dst);

    // Selected cell indices [row_stride, rows], -1 padded after kept.
    std::vector<std::int32_t> idx_vals(N(tc.row_stride * tc.rows), -1);
    std::mt19937_64 rng(2200 + ci);
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      std::vector<std::int32_t> perm(N(tc.cells));
      for (std::int64_t i = 0; i < tc.cells; ++i) perm[N(i)] = static_cast<std::int32_t>(i);
      std::shuffle(perm.begin(), perm.end(), rng);
      if (ci == 3) {
        std::sort(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(tc.kept));
      }
      for (std::int64_t i = 0; i < tc.kept; ++i) {
        idx_vals[N(r * tc.row_stride + i)] = perm[N(i)];
      }
    }
    auto* idx = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I32, tc.row_stride, tc.rows), idx_vals);
    const auto q_vals = Normal(2102 + ci * 10, N(tc.d * tc.heads * tc.rows));
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.d, tc.heads, tc.rows), q_vals);
    const float scale = 1.0F / std::sqrt(static_cast<float>(tc.d));
    auto* out = Place(kg::QsaAttn(c(), q, k_cache, v_cache, idx, scale),
                      std::vector<float>(N(tc.d * tc.heads * tc.rows), 0.0F));
    ASSERT_TRUE(kg::CheckQsaAttn(out).has_value());
    Launched(kg::RunQsaAttn(launch(), out), "RunQsaAttn FP8");
    const auto got = Download<float>(out);

    const std::int64_t gqa = tc.heads / tc.kv_heads;
    double max_attn_err = 0.0;
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const std::int64_t kvh = h / gqa;
        const float* qr = q_vals.data() + ((r * tc.heads + h) * tc.d);
        std::vector<double> scores(N(tc.kept), -std::numeric_limits<double>::infinity());
        double m = -std::numeric_limits<double>::infinity();
        for (std::int64_t i = 0; i < tc.kept; ++i) {
          const std::int32_t cell = idx_vals[N(r * tc.row_stride + i)];
          double dot = 0.0;
          for (std::int64_t j = 0; j < tc.d; ++j) {
            const double kv = ggml_fp16_to_fp32(k_f16[N((cell * tc.kv_heads + kvh) * tc.d + j)]);
            dot += static_cast<double>(qr[j]) * kv;
          }
          const double sc = dot * static_cast<double>(scale);
          scores[N(i)] = sc;
          m = std::max(m, sc);
        }
        double denom = 0.0;
        for (std::int64_t i = 0; i < tc.kept; ++i) {
          scores[N(i)] = std::exp(scores[N(i)] - m);
          denom += scores[N(i)];
        }
        for (std::int64_t j = 0; j < tc.d; ++j) {
          double acc = 0.0;
          for (std::int64_t i = 0; i < tc.kept; ++i) {
            const std::int32_t cell = idx_vals[N(r * tc.row_stride + i)];
            const double vv = ggml_fp16_to_fp32(v_f16[N((cell * tc.kv_heads + kvh) * tc.d + j)]);
            acc += scores[N(i)] * vv;
          }
          const double ref_out = denom > 0.0 ? acc / denom : 0.0;
          const double got_out = got[N(((r * tc.heads + h) * tc.d) + j)];
          max_attn_err = std::max(max_attn_err, std::abs(got_out - ref_out));
        }
      }
    }
    EXPECT_LT(max_attn_err, 1e-3);
  }
}

TEST_F(KvQuantTest, MlaKvPrepFp8MatchesReference) {
  struct Case {
    std::int64_t kv_lora;
    std::int64_t rope;
    std::vector<std::int64_t> owner_rows;
    bool neox;
    bool nope;
    bool ids_i32;
    float freq_scale;
    float ext_factor;
  };
  const std::array<Case, 3> cases = {{
      {.kv_lora = 512,
       .rope = 64,
       .owner_rows = {5},
       .neox = false,
       .nope = false,
       .ids_i32 = false,
       .freq_scale = 1.0F,
       .ext_factor = 0.0F},
      {.kv_lora = 512,
       .rope = 64,
       .owner_rows = {3, 1, 4},
       .neox = true,
       .nope = false,
       .ids_i32 = true,
       .freq_scale = 0.25F,
       .ext_factor = 1.0F},
      {.kv_lora = 256,
       .rope = 64,
       .owner_rows = {6},
       .neox = false,
       .nope = true,
       .ids_i32 = false,
       .freq_scale = 1.0F,
       .ext_factor = 0.0F},
  }};
  constexpr std::int64_t kCells = 64;
  constexpr float kEps = 1e-6F;
  constexpr float kRopeBase = 1000000.0F;

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    const std::int64_t kd = tc.kv_lora + tc.rope;
    const std::int64_t cell_bytes = static_cast<std::int64_t>(kg::MlaFp8CellBytes(
        static_cast<std::uint64_t>(tc.kv_lora), static_cast<std::uint64_t>(tc.rope)));
    std::int64_t total_rows = 0;
    for (std::int64_t r : tc.owner_rows) total_rows += r;
    SCOPED_TRACE(std::format("case={} kd={} cell_bytes={} owners={} rows={}", ci, kd, cell_bytes,
                             tc.owner_rows.size(), total_rows));

    const auto kva_vals = Normal(3100 + ci * 10, N(kd * total_rows), 1.5F);
    const auto norm_vals = Normal(3101 + ci * 10, N(tc.kv_lora), 1.0F);
    std::vector<std::int32_t> pos_vals(N(total_rows));
    for (std::int64_t r = 0; r < total_rows; ++r) {
      pos_vals[N(r)] = static_cast<std::int32_t>(17 + r * 31);
    }

    auto* kva = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kd, total_rows), kva_vals);
    auto* norm = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, tc.kv_lora), norm_vals);
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, total_rows), pos_vals);

    std::vector<ggml_tensor*> pairs;
    std::vector<ggml_tensor*> caches;
    std::vector<std::vector<std::int64_t>> owner_ids;
    const std::vector<std::byte> sentinel(N(cell_bytes * kCells), std::byte{0x5A});
    for (std::size_t o = 0; o < tc.owner_rows.size(); ++o) {
      const std::int64_t seg_rows = tc.owner_rows[o];
      auto* cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, cell_bytes, kCells), sentinel);
      caches.push_back(cache);
      std::vector<std::int64_t> ids64(N(seg_rows));
      std::vector<std::int32_t> ids32(N(seg_rows));
      for (std::int64_t r = 0; r < seg_rows; ++r) {
        const std::int64_t cell = (r * 7 + static_cast<std::int64_t>(o) * 3 + 2) % kCells;
        ids64[N(r)] = cell;
        ids32[N(r)] = static_cast<std::int32_t>(cell);
      }
      owner_ids.push_back(ids64);
      ggml_tensor* id_t = tc.ids_i32
                              ? Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, seg_rows), ids32)
                              : Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, seg_rows), ids64);
      pairs.push_back(cache);
      pairs.push_back(id_t);
    }

    auto* prep = Place(kg::MlaKvPrep(c(), kva, norm, pos, pairs, kEps, kRopeBase, tc.freq_scale,
                                     tc.ext_factor, 1.0F, 1.0F, 32.0F, tc.neox, tc.nope,
                                     static_cast<std::int32_t>(tc.rope)));
    ASSERT_TRUE(kg::CheckMlaKvPrep(prep).has_value());
    Launched(kg::RunMlaKvPrep(launch(), prep), "RunMlaKvPrep FP8");

    // Verify each owner's written cells via MlaKvDecodeFp8F16 vs CPU reference, and untouched
    // cells.
    std::int64_t row_cursor = 0;
    for (std::size_t o = 0; o < tc.owner_rows.size(); ++o) {
      const auto raw_bytes = Download<std::byte>(caches[o]);
      auto* k_view = ggml_view_2d(c(), caches[o], kd, kCells, caches[o]->nb[1], 0);
      TensorArena::Bind(k_view, reinterpret_cast<std::uintptr_t>(caches[o]->data));
      auto* f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kd, kCells),
                            std::vector<ggml_fp16_t>(N(kd * kCells), ggml_fp32_to_fp16(0)));
      auto* dec = ggml_cpy(c(), k_view, f16_dst);
      kg::SetMlaFp8Split(dec);
      TensorArena::Bind(dec, reinterpret_cast<std::uintptr_t>(f16_dst->data));
      ASSERT_TRUE(kg::CheckMlaKvDecodeFp8F16(dec).has_value());
      ASSERT_FALSE(kg::CheckKvDecodeFp8F16(dec).has_value());
      Launched(kg::MlaKvDecodeFp8F16(launch(), dec), "MlaKvDecodeFp8F16");
      const auto decoded = Download<ggml_fp16_t>(f16_dst);

      // Single-cell (read == 1) 2D and 3D views must also route strictly to MlaKvDecodeFp8F16,
      // never to unscaled KvDecodeFp8F16.
      if (o == 0) {
        auto* v2d_1 = ggml_view_2d(c(), caches[o], kd, 1, caches[o]->nb[1], 0);
        TensorArena::Bind(v2d_1, reinterpret_cast<std::uintptr_t>(caches[o]->data));
        auto* dst_2d_1 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kd, 1),
                               std::vector<ggml_fp16_t>(N(kd), ggml_fp32_to_fp16(0)));
        auto* cpy_2d_1 = ggml_cpy(c(), v2d_1, dst_2d_1);
        kg::SetMlaFp8Split(cpy_2d_1);
        TensorArena::Bind(cpy_2d_1, reinterpret_cast<std::uintptr_t>(dst_2d_1->data));
        EXPECT_TRUE(kg::CheckMlaKvDecodeFp8F16(cpy_2d_1).has_value());
        EXPECT_FALSE(kg::CheckKvDecodeFp8F16(cpy_2d_1).has_value());

        auto* v3d_1 = ggml_view_3d(c(), caches[o], kd, 1, 1, N(kd), caches[o]->nb[1], 0);
        TensorArena::Bind(v3d_1, reinterpret_cast<std::uintptr_t>(caches[o]->data));
        auto* dst_3d_1 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, kd, 1, 1),
                               std::vector<ggml_fp16_t>(N(kd), ggml_fp32_to_fp16(0)));
        auto* cpy_3d_1 = ggml_cpy(c(), v3d_1, dst_3d_1);
        kg::SetMlaFp8Split(cpy_3d_1);
        TensorArena::Bind(cpy_3d_1, reinterpret_cast<std::uintptr_t>(dst_3d_1->data));
        EXPECT_TRUE(kg::CheckMlaKvDecodeFp8F16(cpy_3d_1).has_value());
        EXPECT_FALSE(kg::CheckKvDecodeFp8F16(cpy_3d_1).has_value());
      }

      const std::int64_t seg_rows = tc.owner_rows[o];
      for (std::int64_t cell = 0; cell < kCells; ++cell) {
        const auto it = std::ranges::find(owner_ids[o], cell);
        if (it == owner_ids[o].end()) {
          for (std::int64_t j = 0; j < cell_bytes; ++j) {
            EXPECT_EQ(raw_bytes[N(cell * cell_bytes + j)], std::byte{0x5A});
          }
          continue;
        }
        const std::int64_t local_r = static_cast<std::int64_t>(it - owner_ids[o].begin());
        const std::int64_t r = row_cursor + local_r;
        double sum_sq = 0.0;
        for (std::int64_t j = 0; j < tc.kv_lora; ++j) {
          const double v = kva_vals[N(r * kd + j)];
          sum_sq += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(tc.kv_lora) + kEps);
        double max_rel = 0.0;
        for (std::int64_t j = 0; j < tc.kv_lora; ++j) {
          const double want = kva_vals[N(r * kd + j)] * inv_rms * norm_vals[N(j)];
          const double got = ggml_fp16_to_fp32(decoded[N(cell * kd + j)]);
          const double scale_ref = std::max(1.0, std::abs(want));
          max_rel = std::max(max_rel, std::abs(got - want) / scale_ref);
        }
        // Per-128-ch scaled OCP E4M3 has 3 mantissa bits (max relative error ~6.25%).
        EXPECT_LT(max_rel, 0.08);

        // k_rope is stored as exact IEEE F16 -> tight tolerance (< 2e-3)!
        if (tc.nope) {
          for (std::int64_t j = 0; j < tc.rope; ++j) {
            const double want = kva_vals[N(r * kd + tc.kv_lora + j)];
            const double got = ggml_fp16_to_fp32(decoded[N(cell * kd + tc.kv_lora + j)]);
            EXPECT_LT(std::abs(got - want) / std::max(1.0, std::abs(want)), 2e-3);
          }
        } else {
          const std::int64_t pairs_n = tc.rope / 2;
          const double p = static_cast<double>(pos_vals[N(r)]);
          for (std::int64_t pr = 0; pr < pairs_n; ++pr) {
            const std::int64_t i0 = tc.neox ? pr : 2 * pr;
            const std::int64_t i1 = tc.neox ? (pr + pairs_n) : (2 * pr + 1);
            const double freq =
                1.0 / std::pow(static_cast<double>(kRopeBase),
                               (2.0 * static_cast<double>(pr)) / static_cast<double>(tc.rope));
            const double theta_extrap = p * freq;
            const double theta_interp = static_cast<double>(tc.freq_scale) * theta_extrap;
            double theta = theta_interp;
            double mag = 1.0;
            if (tc.ext_factor != 0.0F) {
              const double y = (static_cast<double>(pr) - 1.0) / 31.0;
              const double ramp = (1.0 - std::min(1.0, std::max(0.0, y))) * tc.ext_factor;
              theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp;
              mag *= 1.0 + 0.1 * std::log(1.0 / static_cast<double>(tc.freq_scale));
            }
            const double c_val = std::cos(theta) * mag;
            const double s_val = std::sin(theta) * mag;
            const double x0 = kva_vals[N(r * kd + tc.kv_lora + i0)];
            const double x1 = kva_vals[N(r * kd + tc.kv_lora + i1)];
            const double w0 = x0 * c_val - x1 * s_val;
            const double w1 = x0 * s_val + x1 * c_val;
            const double g0 = ggml_fp16_to_fp32(decoded[N(cell * kd + tc.kv_lora + i0)]);
            const double g1 = ggml_fp16_to_fp32(decoded[N(cell * kd + tc.kv_lora + i1)]);
            EXPECT_LT(std::abs(g0 - w0) / std::max(1.0, std::abs(w0)), 2e-3);
            EXPECT_LT(std::abs(g1 - w1) / std::max(1.0, std::abs(w1)), 2e-3);
          }
        }
      }
      row_cursor += seg_rows;
    }
  }
}

TEST_F(KvQuantTest, FlashAttnMlaFp8MatchesReference) {
  struct Case {
    std::int64_t dk;
    std::int64_t dv;
    std::int64_t heads;
    std::int64_t rows;
    std::int64_t cells;
    std::int64_t visible;
  };
  const std::array<Case, 5> cases = {{
      // GLM-4.7-Flash: D=576/512, H=20, R=1, short context.
      {.dk = 576, .dv = 512, .heads = 20, .rows = 1, .cells = 256, .visible = 137},
      // GLM-4.7-Flash: D=576/512, H=20, R=4, multi-token batch + split-KV combine.
      {.dk = 576, .dv = 512, .heads = 20, .rows = 4, .cells = 4096, .visible = 3901},
      // Small head group (kGroups=1): D=576/512, H=16, R=2.
      {.dk = 576, .dv = 512, .heads = 16, .rows = 2, .cells = 512, .visible = 411},
      // Mistral Small 4: D=320/256, H=32, R=1, split-KV combine.
      {.dk = 320, .dv = 256, .heads = 32, .rows = 1, .cells = 2048, .visible = 1800},
      // Mistral Small 4: D=320/256, H=32, R=3, non-256-aligned cells.
      {.dk = 320, .dv = 256, .heads = 32, .rows = 3, .cells = 300, .visible = 213},
  }};

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    const std::int64_t rope = tc.dk - tc.dv;
    const std::int64_t cell_bytes = static_cast<std::int64_t>(
        kg::MlaFp8CellBytes(static_cast<std::uint64_t>(tc.dv), static_cast<std::uint64_t>(rope)));
    SCOPED_TRACE(std::format("case={} dk={} dv={} cell_bytes={} heads={} rows={} cells={}", ci,
                             tc.dk, tc.dv, cell_bytes, tc.heads, tc.rows, tc.cells));

    // Populate split-precision FP8 cache via MlaKvPrep (with varied scales across cells).
    const auto kva_vals = Normal(3200 + ci * 10, N(tc.dk * tc.cells), 2.5F);
    const auto norm_vals = Normal(3202 + ci * 10, N(tc.dv), 1.5F);
    std::vector<std::int32_t> pos_vals(N(tc.cells));
    std::vector<std::int64_t> ids64(N(tc.cells));
    for (std::int64_t i = 0; i < tc.cells; ++i) {
      pos_vals[N(i)] = static_cast<std::int32_t>(i);
      ids64[N(i)] = i;
    }
    auto* kva = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.dk, tc.cells), kva_vals);
    auto* norm = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, tc.dv), norm_vals);
    auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tc.cells), pos_vals);
    auto* id_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tc.cells), ids64);

    auto* k_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, cell_bytes, tc.cells),
                          std::vector<std::byte>(N(cell_bytes * tc.cells), std::byte{0}));
    std::array<ggml_tensor*, 2> pairs{k_cache, id_t};
    auto* prep =
        Place(kg::MlaKvPrep(c(), kva, norm, pos, pairs, 1e-6F, 1000000.0F, 1.0F, 0.0F, 1.0F, 0.0F,
                            0.0F, false, false, static_cast<std::int32_t>(rope)));
    ASSERT_TRUE(kg::CheckMlaKvPrep(prep).has_value());
    Launched(kg::RunMlaKvPrep(launch(), prep), "RunMlaKvPrep FP8 for Attn");

    // Unpack split-precision FP8 cache to F16 on GPU as exact reference values.
    auto* k_view_2d = ggml_view_2d(c(), k_cache, tc.dk, tc.cells, k_cache->nb[1], 0);
    TensorArena::Bind(k_view_2d, reinterpret_cast<std::uintptr_t>(k_cache->data));
    auto* k_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.dk, tc.cells),
                            std::vector<ggml_fp16_t>(N(tc.dk * tc.cells), ggml_fp32_to_fp16(0)));
    auto* k_dec = ggml_cpy(c(), k_view_2d, k_f16_dst);
    kg::SetMlaFp8Split(k_dec);
    TensorArena::Bind(k_dec, reinterpret_cast<std::uintptr_t>(k_f16_dst->data));
    ASSERT_TRUE(kg::CheckMlaKvDecodeFp8F16(k_dec).has_value());
    Launched(kg::MlaKvDecodeFp8F16(launch(), k_dec), "MlaKvDecodeFp8F16 MLA K");
    const auto k_f16 = Download<ggml_fp16_t>(k_f16_dst);

    // K is [dk, cells, 1, 1] with nb[1] == cell_bytes, V is prefix view [dv, cells, 1, 1] of K.
    auto* k_3d = ggml_view_3d(c(), k_cache, tc.dk, tc.cells, 1, k_cache->nb[1],
                              k_cache->nb[1] * N(tc.cells), 0);
    auto* v_3d = ggml_view_3d(c(), k_cache, tc.dv, tc.cells, 1, k_cache->nb[1],
                              k_cache->nb[1] * N(tc.cells), 0);
    TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
    TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));

    const auto q_vals = Normal(3201 + ci * 10, N(tc.dk * tc.rows * tc.heads), 1.0F);
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.dk, tc.rows, tc.heads), q_vals);

    std::vector<ggml_fp16_t> mask_vals(N(tc.cells * tc.rows),
                                       ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      const std::int64_t vis = std::min(tc.cells, tc.visible + r);
      for (std::int64_t j = 0; j < vis; ++j) {
        mask_vals[N(r * tc.cells + j)] = ggml_fp32_to_fp16(0.0F);
      }
    }
    auto* mask = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.cells, tc.rows), mask_vals);

    const float scale = 1.0F / std::sqrt(static_cast<float>(tc.dk));
    auto* out = ggml_flash_attn_ext(c(), q, k_3d, v_3d, mask, scale, 0.0F, 0.0F);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    kg::SetMlaFp8Split(out);
    Place(out);

    ASSERT_TRUE(kg::CheckFlashAttnMlaFp8(out).has_value());
    ASSERT_TRUE(kg::PlanFlashAttnMlaFp8(launch(), out).has_value());
    Launched(kg::FlashAttnMlaFp8(launch(), out), "FlashAttnMlaFp8");
    const auto got = Download<float>(out);

    // Reference in F64 over exact decoded FP8 values.
    double max_err = 0.0;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      const std::int64_t vis = std::min(tc.cells, tc.visible + r);
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const float* qr = q_vals.data() + ((h * tc.rows + r) * tc.dk);
        std::vector<double> scores(N(vis));
        double m = -std::numeric_limits<double>::infinity();
        for (std::int64_t j = 0; j < vis; ++j) {
          double dot = 0.0;
          for (std::int64_t d = 0; d < tc.dk; ++d) {
            dot += static_cast<double>(qr[d]) * ggml_fp16_to_fp32(k_f16[N(j * tc.dk + d)]);
          }
          scores[N(j)] = dot * static_cast<double>(scale);
          m = std::max(m, scores[N(j)]);
        }
        double denom = 0.0;
        for (std::int64_t j = 0; j < vis; ++j) {
          scores[N(j)] = std::exp(scores[N(j)] - m);
          denom += scores[N(j)];
        }
        for (std::int64_t d = 0; d < tc.dv; ++d) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < vis; ++j) {
            acc += scores[N(j)] * ggml_fp16_to_fp32(k_f16[N(j * tc.dk + d)]);
          }
          const double ref_v = denom > 0.0 ? acc / denom : 0.0;
          // Output layout of ggml_flash_attn_ext is [dv, heads, rows].
          const double got_v = got[N(((r * tc.heads + h) * tc.dv) + d)];
          const double diff = got_v - ref_v;
          max_err = std::max(max_err, std::abs(diff));
          sq_err += diff * diff;
          sq_ref += ref_v * ref_v;
        }
      }
    }
    const double nmse = sq_ref > 0.0 ? (sq_err / sq_ref) : sq_err;
    EXPECT_LT(nmse, 1e-4);
    EXPECT_LT(max_err, 5e-3);
  }
}

TEST_F(KvQuantTest, FlashAttnMlaDecodeKGroups4MatchesReference) {
  struct Case {
    std::int64_t dk;
    std::int64_t dv;
    std::int64_t heads;
    std::int64_t rows;
    std::int64_t cells;
    std::int64_t visible;
    bool fp8;
  };
  const std::array<Case, 6> cases = {{
      // H=64 and H=128 (kGroups=4 -> 64 heads/CTA), F16 & FP8, R=1..4, D=576/512 & D=320/256.
      {.dk = 576, .dv = 512, .heads = 64, .rows = 1, .cells = 512, .visible = 413, .fp8 = false},
      {.dk = 576, .dv = 512, .heads = 128, .rows = 1, .cells = 1024, .visible = 877, .fp8 = false},
      {.dk = 576, .dv = 512, .heads = 128, .rows = 4, .cells = 512, .visible = 389, .fp8 = false},
      {.dk = 576, .dv = 512, .heads = 64, .rows = 2, .cells = 512, .visible = 401, .fp8 = true},
      {.dk = 576, .dv = 512, .heads = 128, .rows = 3, .cells = 1024, .visible = 911, .fp8 = true},
      {.dk = 320, .dv = 256, .heads = 128, .rows = 2, .cells = 512, .visible = 433, .fp8 = false},
  }};

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    SCOPED_TRACE(std::format("case={} dk={} dv={} heads={} rows={} cells={} fp8={}", ci, tc.dk,
                             tc.dv, tc.heads, tc.rows, tc.cells, tc.fp8));
    const auto q_vals = Normal(4100 + ci * 10, N(tc.dk * tc.rows * tc.heads), 1.0F);
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, tc.dk, tc.rows, tc.heads), q_vals);

    std::vector<ggml_fp16_t> mask_vals(N(tc.cells * tc.rows),
                                       ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      const std::int64_t vis = std::min(tc.cells, tc.visible + r);
      for (std::int64_t j = 0; j < vis; ++j) {
        mask_vals[N(r * tc.cells + j)] = ggml_fp32_to_fp16(0.0F);
      }
    }
    auto* mask = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.cells, tc.rows), mask_vals);
    const float scale = 1.0F / std::sqrt(static_cast<float>(tc.dk));

    std::vector<ggml_fp16_t> k_f16;
    std::vector<float> got;
    if (!tc.fp8) {
      const auto k_f32 = Normal(4101 + ci * 10, N(tc.dk * tc.cells), 1.0F);
      k_f16.resize(k_f32.size());
      for (std::size_t i = 0; i < k_f32.size(); ++i) k_f16[i] = ggml_fp32_to_fp16(k_f32[i]);
      auto* k_3d = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, tc.dk, tc.cells, 1), k_f16);
      auto* v_3d = ggml_view_3d(c(), k_3d, tc.dv, tc.cells, 1, k_3d->nb[1], k_3d->nb[2], 0);
      TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_3d->data));
      auto* out = ggml_flash_attn_ext(c(), q, k_3d, v_3d, mask, scale, 0.0F, 0.0F);
      ggml_prec_set_acc(out, GGML_PREC_F32);
      Place(out);
      auto plan = kg::PlanFlashAttnMlaDecode(launch(), out);
      ASSERT_TRUE(plan.has_value());
      EXPECT_EQ(plan->group, 64);
      Launched(kg::FlashAttnMlaDecode(launch(), out), "FlashAttnMlaDecode kGroups=4");
      got = Download<float>(out);
    } else {
      const std::int64_t rope = tc.dk - tc.dv;
      const std::int64_t cell_bytes = static_cast<std::int64_t>(
          kg::MlaFp8CellBytes(static_cast<std::uint64_t>(tc.dv), static_cast<std::uint64_t>(rope)));
      const auto kva_vals = Normal(4101 + ci * 10, N(tc.dk * tc.cells), 2.5F);
      const auto norm_vals = Normal(4102 + ci * 10, N(tc.dv), 1.5F);
      std::vector<std::int32_t> pos_vals(N(tc.cells));
      std::vector<std::int64_t> ids64(N(tc.cells));
      for (std::int64_t i = 0; i < tc.cells; ++i) {
        pos_vals[N(i)] = static_cast<std::int32_t>(i);
        ids64[N(i)] = i;
      }
      auto* kva = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, tc.dk, tc.cells), kva_vals);
      auto* norm = Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, tc.dv), norm_vals);
      auto* pos = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I32, tc.cells), pos_vals);
      auto* id_t = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, tc.cells), ids64);
      auto* k_cache = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, cell_bytes, tc.cells),
                            std::vector<std::byte>(N(cell_bytes * tc.cells), std::byte{0}));
      std::array<ggml_tensor*, 2> pairs{k_cache, id_t};
      auto* prep =
          Place(kg::MlaKvPrep(c(), kva, norm, pos, pairs, 1e-6F, 1000000.0F, 1.0F, 0.0F, 1.0F, 0.0F,
                              0.0F, false, false, static_cast<std::int32_t>(rope)));
      ASSERT_TRUE(kg::CheckMlaKvPrep(prep).has_value());
      Launched(kg::RunMlaKvPrep(launch(), prep), "RunMlaKvPrep FP8 kGroups=4");
      auto* k_view_2d = ggml_view_2d(c(), k_cache, tc.dk, tc.cells, k_cache->nb[1], 0);
      TensorArena::Bind(k_view_2d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      auto* k_f16_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, tc.dk, tc.cells),
                              std::vector<ggml_fp16_t>(N(tc.dk * tc.cells), ggml_fp32_to_fp16(0)));
      auto* k_dec = ggml_cpy(c(), k_view_2d, k_f16_dst);
      kg::SetMlaFp8Split(k_dec);
      TensorArena::Bind(k_dec, reinterpret_cast<std::uintptr_t>(k_f16_dst->data));
      Launched(kg::MlaKvDecodeFp8F16(launch(), k_dec), "MlaKvDecodeFp8F16 kGroups=4");
      k_f16 = Download<ggml_fp16_t>(k_f16_dst);
      auto* k_3d = ggml_view_3d(c(), k_cache, tc.dk, tc.cells, 1, k_cache->nb[1],
                                k_cache->nb[1] * N(tc.cells), 0);
      auto* v_3d = ggml_view_3d(c(), k_cache, tc.dv, tc.cells, 1, k_cache->nb[1],
                                k_cache->nb[1] * N(tc.cells), 0);
      TensorArena::Bind(k_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      TensorArena::Bind(v_3d, reinterpret_cast<std::uintptr_t>(k_cache->data));
      auto* out = ggml_flash_attn_ext(c(), q, k_3d, v_3d, mask, scale, 0.0F, 0.0F);
      ggml_prec_set_acc(out, GGML_PREC_F32);
      kg::SetMlaFp8Split(out);
      Place(out);
      ASSERT_TRUE(kg::PlanFlashAttnMlaFp8(launch(), out).has_value());
      Launched(kg::FlashAttnMlaFp8(launch(), out), "FlashAttnMlaFp8 kGroups=4");
      got = Download<float>(out);
    }

    double max_err = 0.0;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (std::int64_t r = 0; r < tc.rows; ++r) {
      const std::int64_t vis = std::min(tc.cells, tc.visible + r);
      for (std::int64_t h = 0; h < tc.heads; ++h) {
        const float* qr = q_vals.data() + ((h * tc.rows + r) * tc.dk);
        std::vector<double> scores(N(vis));
        double m = -std::numeric_limits<double>::infinity();
        for (std::int64_t j = 0; j < vis; ++j) {
          double dot = 0.0;
          for (std::int64_t d = 0; d < tc.dk; ++d) {
            dot += static_cast<double>(qr[d]) * ggml_fp16_to_fp32(k_f16[N(j * tc.dk + d)]);
          }
          scores[N(j)] = dot * static_cast<double>(scale);
          m = std::max(m, scores[N(j)]);
        }
        double denom = 0.0;
        for (std::int64_t j = 0; j < vis; ++j) {
          scores[N(j)] = std::exp(scores[N(j)] - m);
          denom += scores[N(j)];
        }
        for (std::int64_t d = 0; d < tc.dv; ++d) {
          double acc = 0.0;
          for (std::int64_t j = 0; j < vis; ++j) {
            acc += scores[N(j)] * ggml_fp16_to_fp32(k_f16[N(j * tc.dk + d)]);
          }
          const double ref_v = denom > 0.0 ? acc / denom : 0.0;
          const double got_v = got[N(((r * tc.heads + h) * tc.dv) + d)];
          const double diff = got_v - ref_v;
          max_err = std::max(max_err, std::abs(diff));
          sq_err += diff * diff;
          sq_ref += ref_v * ref_v;
        }
      }
    }
    const double nmse = sq_ref > 0.0 ? (sq_err / sq_ref) : sq_err;
    EXPECT_LT(nmse, 1e-4);
    EXPECT_LT(max_err, 5e-3);
  }
}

TEST_F(KvQuantTest, PaddedPlainFp8ViewNotMisroutedToMlaScaleDecoder) {
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;
  auto reg = ex::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  constexpr std::uint64_t kKd = 576;
  constexpr std::uint64_t kCell = kg::MlaFp8CellBytes(512, 64);
  constexpr std::uint64_t kCells = 2;

  const auto query_arch = static_cast<std::uint32_t>(ComputeCapability());
  const auto run_query = [&](std::uint64_t kd, std::uint64_t cell, ex::OperandSource source,
                             bool is_view, bool mla_fp8_split) {
    fmt::EncodingParams params{};
    params.mla_fp8_split = mla_fp8_split;
    const std::array<ex::OperandFormat, 2> ops{
        ex::OperandFormat{
            .operand = 0,
            .encoding = fmt::Encoding::kF8E4M3,
            .layout = fmt::Layout::kDense,
            .params = params,
            .binding = {.source = source},
            .ne = {kd, kCells, 1, 1},
            .memory = ex::OperandMemory{.nb = {1, cell, cell * kCells, cell * kCells},
                                        .view_offset = 0,
                                        .root_alignment = 16,
                                        .is_view = is_view ? 1U : 0U},
        },
        ex::OperandFormat{
            .operand = ex::kOutputOperand,
            .encoding = fmt::Encoding::kF16,
            .layout = fmt::Layout::kDense,
            .ne = {kd, kCells, 1, 1},
        },
    };
    ex::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kConvert);
    q.operands = ops;
    q.arch = query_arch;
    q.features = ex::FeaturesForArch(query_arch);
    std::vector<std::string_view> names;
    for (const auto id : ex::Candidates(*reg, q)) names.push_back(reg->at(id).name);
    return names;
  };

  // Ordinary padded FP8 views (even kState views!) without explicit mla_fp8_split
  // layout identity must NEVER route to llmp.mla.kv_decode_fp8_f16.
  const auto plain_view = run_query(kKd, kCell, ex::OperandSource::kOther, true, false);
  EXPECT_FALSE(std::ranges::contains(plain_view, kg::kMlaKvDecodeFp8F16Name));
  const auto unknown_view = run_query(kKd, kCell, ex::OperandSource::kUnknown, true, false);
  EXPECT_FALSE(std::ranges::contains(unknown_view, kg::kMlaKvDecodeFp8F16Name));
  const auto non_view_state = run_query(kKd, kCell, ex::OperandSource::kState, false, true);
  EXPECT_FALSE(std::ranges::contains(non_view_state, kg::kMlaKvDecodeFp8F16Name));
  const auto plain_state_view_256 =
      run_query(256, kg::MlaFp8CellBytes(256, 0), ex::OperandSource::kState, true, false);
  EXPECT_FALSE(std::ranges::contains(plain_state_view_256, kg::kMlaKvDecodeFp8F16Name));
  EXPECT_TRUE(std::ranges::contains(plain_state_view_256, kg::kKvDecodeFp8F16Name));

  // State view with explicit split-precision layout identity IS accepted (and plain FP8 decode is
  // not).
  const auto mla_state_view = run_query(kKd, kCell, ex::OperandSource::kState, true, true);
  EXPECT_TRUE(std::ranges::contains(mla_state_view, kg::kMlaKvDecodeFp8F16Name));
  EXPECT_FALSE(std::ranges::contains(mla_state_view, kg::kKvDecodeFp8F16Name));
  const auto mla_state_view_256 =
      run_query(256, kg::MlaFp8CellBytes(256, 0), ex::OperandSource::kState, true, true);
  EXPECT_TRUE(std::ranges::contains(mla_state_view_256, kg::kMlaKvDecodeFp8F16Name));

  // GPU regression: a valid 256-channel padded FP8 state view (272-byte row stride,
  // E4M3 1.0 = 0x38 in data and 0x00 in the 16-byte padding tail) WITHOUT the
  // explicit MLA split-precision tag must be rejected by CheckMlaKvDecodeFp8F16,
  // and MUST plan, lower, and execute through the production registry + GGML
  // lowerer/executor to decode E4M3 1.0 -> 1.0F (not 0.0F) at both aligned (0)
  // and unaligned (byte offset 1) view offsets.
  {
    namespace kn = llmp::kernels;
    namespace pl = llmp::planner;
    constexpr std::uint64_t kWidth = 256;
    constexpr std::uint64_t kPaddedStride = kg::MlaFp8CellBytes(256, 0);  // 272 bytes
    static_assert(kPaddedStride == 272);

    int sms = 0, major = 0, minor = 0;
    ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
    ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
    const auto arch = static_cast<std::uint32_t>(10 * major + minor);

    for (const std::uint64_t view_offset : {0ULL, 1ULL}) {
      SCOPED_TRACE(std::format("padded plain FP8 view_offset={}", view_offset));
      const std::uint64_t raw_bytes = view_offset + (kPaddedStride * kCells);
      std::vector<std::byte> padded_host(static_cast<std::size_t>(raw_bytes), std::byte{0});
      for (std::uint64_t row = 0; row < kCells; ++row) {
        for (std::uint64_t col = 0; col < kWidth; ++col) {
          padded_host[static_cast<std::size_t>(view_offset + (row * kPaddedStride) + col)] =
              std::byte{0x38};
        }
      }

      ir::Builder b;
      b.SetOwner(0);
      const auto raw_in = b.Input(ir::Dense(fmt::Encoding::kF8E4M3, ir::ShapeOf({raw_bytes})));
      const auto padded_view =
          b.View(raw_in, ir::ShapeOf({kWidth, kCells}),
                 {1, kPaddedStride, kPaddedStride * kCells, kPaddedStride * kCells}, view_offset);
      const auto decoded_out = b.Convert(padded_view, fmt::Encoding::kF16);
      b.Output(decoded_out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;

      const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
      auto plan = pl::Plan(graph->Clone(), *reg,
                           {.device_class = std::format("sm_{}", arch),
                            .arch = arch,
                            .features = ex::FeaturesForArch(arch),
                            .multiprocessors = static_cast<std::uint32_t>(sms)},
                           pl::Policy{},
                           {.staged = staged,
                            .written = kg::WrittenBytes,
                            .within = kg::WithinRoot,
                            .activation_alignment = 256,
                            .alignment_staged = staged});
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;

      bool saw_plain_fp8_decode = false;
      bool saw_mla_fp8_decode = false;
      for (const auto& step : plan->steps) {
        const auto name = reg->at(step.implementation).name;
        if (name == kg::kKvDecodeFp8F16Name) saw_plain_fp8_decode = true;
        if (name == kg::kMlaKvDecodeFp8F16Name) saw_mla_fp8_decode = true;
      }
      EXPECT_TRUE(saw_plain_fp8_decode);
      EXPECT_FALSE(saw_mla_fp8_decode);

      const llmp::components::GraphBuildIO io{
          .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
      kn::Addresses addresses;
      addresses.weight = [](const ir::WeightRef&, fmt::PartRole) -> std::uint64_t { return 0; };
      addresses.weight_alignment = [](const ir::WeightRef&, fmt::PartRole) { return 256ULL; };
      addresses.activations = 0;
      addresses.activation_bytes = 0;
      addresses.activation_alignment = 256;
      const auto choices = kg::DeviceChoicesOf(launch());
      auto measured = kg::LowerStep({*plan, io, addresses}, *reg, choices);
      ASSERT_TRUE(measured.has_value()) << measured.error().detail;

      const std::uint64_t act_bytes =
          std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
      void* act_dev = nullptr;
      ASSERT_EQ(cudaMalloc(&act_dev, static_cast<std::size_t>(act_bytes)), cudaSuccess);
      auto free_act = std::unique_ptr<void, decltype(&cudaFree)>(act_dev, &cudaFree);
      addresses.activations = reinterpret_cast<std::uintptr_t>(act_dev);
      addresses.activation_bytes = act_bytes;
      auto lowered = kg::LowerStep({*plan, io, addresses}, *reg, choices);
      ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
      ASSERT_EQ(lowered->inputs.size(), 1U);
      ASSERT_EQ(lowered->inputs[0].bytes, padded_host.size());
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(lowered->inputs[0].device_address),
                           padded_host.data(), padded_host.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      auto bound = kg::BoundGraph::Bind(*reg, lowered->plan);
      ASSERT_TRUE(bound.has_value()) << bound.error().detail;
      auto ran = bound->Run(launch());
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      ASSERT_EQ(lowered->keep.size(), 1U);
      const ggml_tensor* out_t = lowered->keep[0];
      ASSERT_EQ(out_t->type, GGML_TYPE_F16);
      std::vector<ggml_fp16_t> decoded(static_cast<std::size_t>(ggml_nelements(out_t)));
      ASSERT_EQ(cudaMemcpy(decoded.data(), out_t->data, decoded.size() * sizeof(ggml_fp16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (std::size_t i = 0; i < decoded.size(); ++i) {
        EXPECT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[i]), 1.0F) << "index=" << i;
      }
    }

    // Also verify a tagged mla_fp8_split view starting 16 bytes into a 272-byte
    // cell is rejected by CheckMlaKvDecodeFp8F16 (physical cell boundary check).
    auto* misaligned_buf =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kPaddedStride), 3),
              std::vector<std::byte>(static_cast<std::size_t>(kPaddedStride * 3), std::byte{0}));
    auto* misaligned_view = ggml_view_2d(c(), misaligned_buf, static_cast<std::int64_t>(kWidth),
                                         static_cast<std::int64_t>(kCells), kPaddedStride, 16);
    TensorArena::Bind(misaligned_view,
                      reinterpret_cast<std::uintptr_t>(misaligned_buf->data) + 16U);
    auto* dst_256 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kWidth),
                                             static_cast<std::int64_t>(kCells)),
                          std::vector<ggml_fp16_t>(N(kWidth * kCells), ggml_fp32_to_fp16(0)));
    auto* misaligned_cpy = ggml_cpy(c(), misaligned_view, dst_256);
    kg::SetMlaFp8Split(misaligned_cpy);
    TensorArena::Bind(misaligned_cpy, reinterpret_cast<std::uintptr_t>(dst_256->data));
    EXPECT_FALSE(kg::CheckMlaKvDecodeFp8F16(misaligned_cpy).has_value());

    // And a tagged mla_fp8_split attention view starting 16 bytes into a 384-byte
    // D320/256 cell is rejected by CheckFlashAttnMlaFp8.
    constexpr std::uint64_t kCell320 = kg::MlaFp8CellBytes(256, 64);
    auto* attn_buf =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kCell320), 3),
              std::vector<std::byte>(static_cast<std::size_t>(kCell320 * 3), std::byte{0}));
    auto* k_mis = ggml_view_3d(c(), attn_buf, 320, static_cast<std::int64_t>(kCells), 1, kCell320,
                               kCell320 * kCells, 16);
    auto* v_mis = ggml_view_3d(c(), attn_buf, 256, static_cast<std::int64_t>(kCells), 1, kCell320,
                               kCell320 * kCells, 16);
    TensorArena::Bind(k_mis, reinterpret_cast<std::uintptr_t>(attn_buf->data) + 16U);
    TensorArena::Bind(v_mis, reinterpret_cast<std::uintptr_t>(attn_buf->data) + 16U);
    auto* q_mis =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 320, 1, 2), std::vector<float>(320 * 2, 0.0F));
    auto* m_mis =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kCells), 1),
              std::vector<ggml_fp16_t>(N(kCells), ggml_fp32_to_fp16(0)));
    auto* attn_mis = Place(ggml_flash_attn_ext(c(), q_mis, k_mis, v_mis, m_mis, 1.0F, 0.0F, 0.0F));
    ggml_prec_set_acc(attn_mis, GGML_PREC_F32);
    kg::SetMlaFp8Split(attn_mis);
    EXPECT_FALSE(kg::CheckFlashAttnMlaFp8(attn_mis).has_value());

    // A tagged 656-byte-cell root (D576/512) must reject views claiming a different
    // split cell pitch (e.g. 256-wide / 272-byte decode view or 320/256 / 384-byte
    // attention view), so latent bytes are never misread as scale tails.
    auto* root_656 =
        Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kCell), 4),
              std::vector<std::byte>(static_cast<std::size_t>(kCell * 4), std::byte{0}));
    auto* wrong_pitch_256 = ggml_view_2d(c(), root_656, static_cast<std::int64_t>(kWidth),
                                         static_cast<std::int64_t>(kCells), kPaddedStride, 0);
    TensorArena::Bind(wrong_pitch_256, reinterpret_cast<std::uintptr_t>(root_656->data));
    auto* wrong_pitch_cpy = ggml_cpy(c(), wrong_pitch_256, dst_256);
    kg::SetMlaFp8Split(wrong_pitch_cpy);
    TensorArena::Bind(wrong_pitch_cpy, reinterpret_cast<std::uintptr_t>(dst_256->data));
    EXPECT_FALSE(kg::CheckMlaKvDecodeFp8F16(wrong_pitch_cpy).has_value());

    auto* k_wrong_pitch = ggml_view_3d(c(), root_656, 320, static_cast<std::int64_t>(kCells), 1,
                                       kCell320, kCell320 * kCells, 0);
    auto* v_wrong_pitch = ggml_view_3d(c(), root_656, 256, static_cast<std::int64_t>(kCells), 1,
                                       kCell320, kCell320 * kCells, 0);
    TensorArena::Bind(k_wrong_pitch, reinterpret_cast<std::uintptr_t>(root_656->data));
    TensorArena::Bind(v_wrong_pitch, reinterpret_cast<std::uintptr_t>(root_656->data));
    auto* attn_wrong_pitch = Place(
        ggml_flash_attn_ext(c(), q_mis, k_wrong_pitch, v_wrong_pitch, m_mis, 1.0F, 0.0F, 0.0F));
    ggml_prec_set_acc(attn_wrong_pitch, GGML_PREC_F32);
    kg::SetMlaFp8Split(attn_wrong_pitch);
    EXPECT_FALSE(kg::CheckFlashAttnMlaFp8(attn_wrong_pitch).has_value());
  }

  // Runtime check rejects a 2-row padded FP8 view whose backing buffer ends right after row 1's
  // 576 values (1232 B < 2 * 656 B), preventing OOB reads into missing RoPE/scale tails.
  auto* short_buf =
      Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kCell + kKd)),
            std::vector<std::byte>(N(kCell + kKd), std::byte{0}));
  auto* short_view = ggml_view_2d(c(), short_buf, static_cast<std::int64_t>(kKd),
                                  static_cast<std::int64_t>(kCells), kCell, 0);
  TensorArena::Bind(short_view, reinterpret_cast<std::uintptr_t>(short_buf->data));
  auto* dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kKd),
                                       static_cast<std::int64_t>(kCells)),
                    std::vector<ggml_fp16_t>(N(kKd * kCells), ggml_fp32_to_fp16(0)));
  auto* short_cpy = ggml_cpy(c(), short_view, dst);
  kg::SetMlaFp8Split(short_cpy);
  TensorArena::Bind(short_cpy, reinterpret_cast<std::uintptr_t>(dst->data));
  EXPECT_FALSE(kg::CheckMlaKvDecodeFp8F16(short_cpy).has_value());

  // Runtime check also rejects a non-view tensor with manually inflated nb[1].
  auto* raw_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kKd),
                                           static_cast<std::int64_t>(kCells)),
                        std::vector<std::byte>(N(kKd * kCells), std::byte{0}));
  raw_src->nb[1] = kCell;
  raw_src->nb[2] = kCell * kCells;
  raw_src->nb[3] = kCell * kCells;
  auto* raw_cpy = ggml_cpy(c(), raw_src, dst);
  kg::SetMlaFp8Split(raw_cpy);
  TensorArena::Bind(raw_cpy, reinterpret_cast<std::uintptr_t>(dst->data));
  EXPECT_FALSE(kg::CheckMlaKvDecodeFp8F16(raw_cpy).has_value());
}

TEST_F(KvQuantTest, PermutedFp8WithSingletonAxisDecodesCorrectly) {
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;

  auto reg = ex::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  int sms = 0;
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);

  // Distinct exact E4M3 byte encodings (positive and negative powers/multiples).
  // 0x38 = 1.0, 0x3C = 1.5, 0x40 = 2.0, 0x44 = 3.0, 0xB8 = -1.0, 0xBC = -1.5, 0xC0 = -2.0, 0xC4 =
  // -3.0.
  constexpr std::array<std::uint8_t, 8> kFp8Codes{0x38, 0x3C, 0x40, 0x44, 0xB8, 0xBC, 0xC0, 0xC4};
  constexpr std::array<float, 8> kFp8Values{1.0F, 1.5F, 2.0F, 3.0F, -1.0F, -1.5F, -2.0F, -3.0F};
  constexpr std::uint64_t kWidth = 256;
  constexpr std::uint64_t kRows = 2;

  // Test both packed [256, 2, 1] -> [256, 1, 2] (nb = [1, 512, 256, 512]) and
  // strided/padded [256, 2, 1] (nb1 = 272) -> [256, 1, 2] (nb = [1, 544, 272, 544]).
  for (const std::uint64_t row_stride : {kWidth, kWidth + 16}) {
    SCOPED_TRACE(std::format("row_stride={}", row_stride));
    const std::uint64_t raw_bytes = row_stride * kRows;
    std::vector<std::byte> host_in(static_cast<std::size_t>(raw_bytes), std::byte{0});
    std::vector<float> expected(static_cast<std::size_t>(kWidth * kRows));
    for (std::uint64_t r = 0; r < kRows; ++r) {
      for (std::uint64_t c = 0; c < kWidth; ++c) {
        const std::size_t code_idx = static_cast<std::size_t>((r * 3 + c) % kFp8Codes.size());
        host_in[static_cast<std::size_t>(r * row_stride + c)] =
            static_cast<std::byte>(kFp8Codes[code_idx]);
        expected[static_cast<std::size_t>(r * kWidth + c)] = kFp8Values[code_idx];
      }
    }

    ir::Builder b;
    b.SetOwner(0);
    const ir::TensorId src =
        (row_stride == kWidth)
            ? b.Input(ir::Dense(fmt::Encoding::kF8E4M3, ir::ShapeOf({kWidth, kRows, 1})))
            : b.View(b.Input(ir::Dense(fmt::Encoding::kF8E4M3, ir::ShapeOf({raw_bytes}))),
                     ir::ShapeOf({kWidth, kRows, 1}),
                     {1, row_stride, row_stride * kRows, row_stride * kRows}, 0);
    const auto permuted = b.Permute(src, {0, 2, 1, 3});
    const auto decoded_out = b.Convert(permuted, fmt::Encoding::kF16);
    b.Output(decoded_out);
    auto graph = std::move(b).Finish();
    ASSERT_TRUE(graph.has_value()) << graph.error().detail;

    const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
    auto plan = pl::Plan(graph->Clone(), *reg,
                         {.device_class = std::format("sm_{}", arch),
                          .arch = arch,
                          .features = ex::FeaturesForArch(arch),
                          .multiprocessors = static_cast<std::uint32_t>(sms)},
                         pl::Policy{},
                         {.staged = staged,
                          .written = kg::WrittenBytes,
                          .within = kg::WithinRoot,
                          .activation_alignment = 256,
                          .alignment_staged = staged});
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;

    bool saw_plain_fp8_decode = false;
    for (const auto& step : plan->steps) {
      if (reg->at(step.implementation).name == kg::kKvDecodeFp8F16Name) {
        saw_plain_fp8_decode = true;
      }
    }
    EXPECT_TRUE(saw_plain_fp8_decode);

    const llmp::components::GraphBuildIO io{
        .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
    kn::Addresses addresses;
    addresses.weight = [](const ir::WeightRef&, fmt::PartRole) -> std::uint64_t { return 0; };
    addresses.weight_alignment = [](const ir::WeightRef&, fmt::PartRole) { return 256ULL; };
    addresses.activations = 0;
    addresses.activation_bytes = 0;
    addresses.activation_alignment = 256;
    const auto choices = kg::DeviceChoicesOf(launch());
    auto measured = kg::LowerStep({*plan, io, addresses}, *reg, choices);
    ASSERT_TRUE(measured.has_value()) << measured.error().detail;

    const std::uint64_t act_bytes =
        std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
    void* act_dev = nullptr;
    ASSERT_EQ(cudaMalloc(&act_dev, static_cast<std::size_t>(act_bytes)), cudaSuccess);
    auto free_act = std::unique_ptr<void, decltype(&cudaFree)>(act_dev, &cudaFree);
    addresses.activations = reinterpret_cast<std::uintptr_t>(act_dev);
    addresses.activation_bytes = act_bytes;
    auto lowered = kg::LowerStep({*plan, io, addresses}, *reg, choices);
    ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
    ASSERT_EQ(lowered->inputs.size(), 1U);
    ASSERT_EQ(lowered->inputs[0].bytes, host_in.size());
    ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(lowered->inputs[0].device_address), host_in.data(),
                         host_in.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto bound = kg::BoundGraph::Bind(*reg, lowered->plan);
    ASSERT_TRUE(bound.has_value()) << bound.error().detail;
    auto ran = bound->Run(launch());
    ASSERT_TRUE(ran.has_value()) << ran.error().detail;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_EQ(lowered->keep.size(), 1U);
    const ggml_tensor* out_t = lowered->keep[0];
    ASSERT_EQ(out_t->type, GGML_TYPE_F16);
    ASSERT_EQ(out_t->ne[0], static_cast<std::int64_t>(kWidth));
    ASSERT_EQ(out_t->ne[1], 1);
    ASSERT_EQ(out_t->ne[2], static_cast<std::int64_t>(kRows));
    ASSERT_EQ(ggml_nelements(out_t), static_cast<std::int64_t>(kWidth * kRows));
    std::vector<ggml_fp16_t> decoded(static_cast<std::size_t>(ggml_nelements(out_t)));
    ASSERT_EQ(cudaMemcpy(decoded.data(), out_t->data, decoded.size() * sizeof(ggml_fp16_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
      EXPECT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[i]), expected[i]) << "index=" << i;
    }
  }
}

TEST_F(KvQuantTest, StridedAndPermutedFp8SpanValidationAndDecode) {
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;
  namespace kn = llmp::kernels;
  namespace pl = llmp::planner;

  auto reg = ex::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  int sms = 0;
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);

  const auto selector_accepts = [&](std::array<std::uint64_t, 4> ne,
                                    std::array<std::uint64_t, 4> nb) {
    const std::array<ex::OperandFormat, 2> ops{
        ex::OperandFormat{
            .operand = 0,
            .encoding = fmt::Encoding::kF8E4M3,
            .layout = fmt::Layout::kDense,
            .ne = ne,
            .memory =
                ex::OperandMemory{.nb = nb, .view_offset = 0, .root_alignment = 16, .is_view = 1U},
        },
        ex::OperandFormat{
            .operand = ex::kOutputOperand,
            .encoding = fmt::Encoding::kF16,
            .layout = fmt::Layout::kDense,
            .ne = ne,
        },
    };
    ex::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kConvert);
    q.operands = ops;
    q.arch = arch;
    q.features = ex::FeaturesForArch(arch);
    for (const auto id : ex::Candidates(*reg, q)) {
      if (reg->at(id).name == kg::kKvDecodeFp8F16Name) return true;
    }
    return false;
  };

  // Positive capability selector cases:
  // 1) [256, 2, 2] with row pitch 272 and plane pitch 528 (occupied span of plane 0 is
  // 256+272=528).
  EXPECT_TRUE(selector_accepts({256, 2, 2, 1}, {1, 272, 528, 1056}));
  // 2) Packed outer-axis permutation [256, 2, 2] with nb = [1, 512, 256].
  EXPECT_TRUE(selector_accepts({256, 2, 2, 1}, {1, 512, 256, 1024}));
  // 3) Disjoint interleaved planes via GCD fast path: [256, 3, 2], nb = [1, 512, 768].
  EXPECT_TRUE(selector_accepts({256, 3, 2, 1}, {1, 512, 768, 2048}));
  // 4) Disjoint interleaved planes via exact offset-sort fallback: [256, 2, 2], nb = [1, 512, 770].
  EXPECT_TRUE(selector_accepts({256, 2, 2, 1}, {1, 512, 770, 1538}));

  // Negative capability selector cases (overlapping views, odd-width permuted view,
  // overlapping interleaved views, and strides > INT64_MAX on both live and singleton axes):
  EXPECT_FALSE(selector_accepts({256, 2, 2, 1}, {1, 272, 527, 1054}));
  EXPECT_FALSE(selector_accepts({256, 2, 2, 1}, {1, 256, 256, 512}));
  EXPECT_FALSE(selector_accepts({256, 2, 2, 1}, {1, 200, 528, 1056}));
  EXPECT_FALSE(selector_accepts({256, 3, 2, 1}, {1, 512, 767, 2048}));
  EXPECT_FALSE(selector_accepts({256, 4, 3, 1}, {1, 512, 768, 4096}));
  EXPECT_FALSE(selector_accepts({3, 2, 2, 1}, {1, 6, 3, 12}));
  EXPECT_FALSE(selector_accepts({256, 2, 1, 1}, {1, (1ULL << 63), 0, 0}));
  EXPECT_FALSE(selector_accepts({256, 1, 1, 1}, {1, (1ULL << 63), 0, 0}));

  // Direct launch validation negative cases (overlapping views):
  {
    auto* raw = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, 4096),
                      std::vector<std::byte>(4096, std::byte{0}));
    struct BadCase {
      std::int64_t ne1;
      std::int64_t ne2;
      std::size_t nb1;
      std::size_t nb2;
    };
    const std::array<BadCase, 5> bad_cases{{
        {.ne1 = 2, .ne2 = 2, .nb1 = 272, .nb2 = 527},
        {.ne1 = 2, .ne2 = 2, .nb1 = 256, .nb2 = 256},
        {.ne1 = 2, .ne2 = 2, .nb1 = 200, .nb2 = 528},
        {.ne1 = 3, .ne2 = 2, .nb1 = 512, .nb2 = 767},
        {.ne1 = 4, .ne2 = 3, .nb1 = 512, .nb2 = 768},
    }};
    for (const auto& bc : bad_cases) {
      SCOPED_TRACE(
          std::format("bad view [256,{},{}] nb1={} nb2={}", bc.ne1, bc.ne2, bc.nb1, bc.nb2));
      auto* dst = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 256, bc.ne1, bc.ne2),
                        std::vector<ggml_fp16_t>(static_cast<std::size_t>(256 * bc.ne1 * bc.ne2),
                                                 ggml_fp32_to_fp16(0.0F)));
      auto* view = ggml_view_3d(c(), raw, 256, bc.ne1, bc.ne2, bc.nb1, bc.nb2, 0);
      TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
      auto* cpy = ggml_cpy(c(), view, dst);
      TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));
      EXPECT_FALSE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    }
  }

  // Positive GPU decode + full planner/lowerer/executor tests for all valid views.
  constexpr std::array<std::uint8_t, 8> kFp8Codes{0x38, 0x3C, 0x40, 0x44, 0xB8, 0xBC, 0xC0, 0xC4};
  constexpr std::array<float, 8> kFp8Values{1.0F, 1.5F, 2.0F, 3.0F, -1.0F, -1.5F, -2.0F, -3.0F};
  struct ValidCase {
    const char* name;
    std::uint64_t ne1;
    std::uint64_t ne2;
    std::uint64_t nb1;
    std::uint64_t nb2;
    std::uint64_t raw_bytes;
  };
  const std::array<ValidCase, 4> valid_cases{{
      {.name = "tight_plane_pitch", .ne1 = 2, .ne2 = 2, .nb1 = 272, .nb2 = 528, .raw_bytes = 1056},
      {.name = "outer_axis_permutation",
       .ne1 = 2,
       .ne2 = 2,
       .nb1 = 512,
       .nb2 = 256,
       .raw_bytes = 1024},
      {.name = "interleaved_gcd_planes",
       .ne1 = 3,
       .ne2 = 2,
       .nb1 = 512,
       .nb2 = 768,
       .raw_bytes = 2048},
      {.name = "interleaved_non_gcd_planes",
       .ne1 = 2,
       .ne2 = 2,
       .nb1 = 512,
       .nb2 = 770,
       .raw_bytes = 1538},
  }};

  for (const auto& vc : valid_cases) {
    SCOPED_TRACE(vc.name);
    const std::size_t total_elems = static_cast<std::size_t>(256 * vc.ne1 * vc.ne2);
    std::vector<std::byte> host_in(static_cast<std::size_t>(vc.raw_bytes), std::byte{0});
    std::vector<float> expected(total_elems, 0.0F);
    for (std::uint64_t i2 = 0; i2 < vc.ne2; ++i2) {
      for (std::uint64_t i1 = 0; i1 < vc.ne1; ++i1) {
        for (std::uint64_t i0 = 0; i0 < 256; ++i0) {
          const std::size_t code_idx =
              static_cast<std::size_t>((i2 * 5 + i1 * 3 + i0) % kFp8Codes.size());
          const std::size_t src_off = static_cast<std::size_t>(i2 * vc.nb2 + i1 * vc.nb1 + i0);
          host_in[src_off] = static_cast<std::byte>(kFp8Codes[code_idx]);
          expected[static_cast<std::size_t>((i2 * vc.ne1 + i1) * 256 + i0)] = kFp8Values[code_idx];
        }
      }
    }

    // 1) Direct launch validation + kernel launch.
    {
      auto* raw = Place(
          ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(vc.raw_bytes)), host_in);
      auto* view = ggml_view_3d(c(), raw, 256, static_cast<std::int64_t>(vc.ne1),
                                static_cast<std::int64_t>(vc.ne2), vc.nb1, vc.nb2, 0);
      TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
      auto* dst =
          Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 256, static_cast<std::int64_t>(vc.ne1),
                                   static_cast<std::int64_t>(vc.ne2)),
                std::vector<ggml_fp16_t>(total_elems, ggml_fp32_to_fp16(0.0F)));
      auto* cpy = ggml_cpy(c(), view, dst);
      TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));
      ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
      Launched(kg::KvDecodeFp8F16(launch(), cpy), vc.name);
      const auto decoded = Download<ggml_fp16_t>(dst);
      ASSERT_EQ(decoded.size(), total_elems);
      for (std::size_t i = 0; i < decoded.size(); ++i) {
        EXPECT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[i]), expected[i]) << "direct index=" << i;
      }
    }

    // 2) Full planner -> lowerer -> BoundGraph execution.
    {
      ir::Builder b;
      b.SetOwner(0);
      const auto raw_in = b.Input(ir::Dense(fmt::Encoding::kF8E4M3, ir::ShapeOf({vc.raw_bytes})));
      const auto view =
          b.View(raw_in, ir::ShapeOf({256, vc.ne1, vc.ne2}), {1, vc.nb1, vc.nb2, vc.raw_bytes}, 0);
      const auto decoded_out = b.Convert(view, fmt::Encoding::kF16);
      b.Output(decoded_out);
      auto graph = std::move(b).Finish();
      ASSERT_TRUE(graph.has_value()) << graph.error().detail;

      const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
      auto plan = pl::Plan(graph->Clone(), *reg,
                           {.device_class = std::format("sm_{}", arch),
                            .arch = arch,
                            .features = ex::FeaturesForArch(arch),
                            .multiprocessors = static_cast<std::uint32_t>(sms)},
                           pl::Policy{},
                           {.staged = staged,
                            .written = kg::WrittenBytes,
                            .within = kg::WithinRoot,
                            .activation_alignment = 256,
                            .alignment_staged = staged});
      ASSERT_TRUE(plan.has_value()) << plan.error().detail;

      bool saw_plain_fp8_decode = false;
      for (const auto& step : plan->steps) {
        if (reg->at(step.implementation).name == kg::kKvDecodeFp8F16Name) {
          saw_plain_fp8_decode = true;
        }
      }
      EXPECT_TRUE(saw_plain_fp8_decode);

      const llmp::components::GraphBuildIO io{
          .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
      kn::Addresses addresses;
      addresses.weight = [](const ir::WeightRef&, fmt::PartRole) -> std::uint64_t { return 0; };
      addresses.weight_alignment = [](const ir::WeightRef&, fmt::PartRole) { return 256ULL; };
      addresses.activations = 0;
      addresses.activation_bytes = 0;
      addresses.activation_alignment = 256;
      const auto choices = kg::DeviceChoicesOf(launch());
      auto measured = kg::LowerStep({*plan, io, addresses}, *reg, choices);
      ASSERT_TRUE(measured.has_value()) << measured.error().detail;

      const std::uint64_t act_bytes =
          std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
      void* act_dev = nullptr;
      ASSERT_EQ(cudaMalloc(&act_dev, static_cast<std::size_t>(act_bytes)), cudaSuccess);
      auto free_act = std::unique_ptr<void, decltype(&cudaFree)>(act_dev, &cudaFree);
      addresses.activations = reinterpret_cast<std::uintptr_t>(act_dev);
      addresses.activation_bytes = act_bytes;
      auto lowered = kg::LowerStep({*plan, io, addresses}, *reg, choices);
      ASSERT_TRUE(lowered.has_value()) << lowered.error().detail;
      ASSERT_EQ(lowered->inputs.size(), 1U);
      ASSERT_EQ(lowered->inputs[0].bytes, host_in.size());
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(lowered->inputs[0].device_address),
                           host_in.data(), host_in.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      auto bound = kg::BoundGraph::Bind(*reg, lowered->plan);
      ASSERT_TRUE(bound.has_value()) << bound.error().detail;
      auto ran = bound->Run(launch());
      ASSERT_TRUE(ran.has_value()) << ran.error().detail;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      ASSERT_EQ(lowered->keep.size(), 1U);
      const ggml_tensor* out_t = lowered->keep[0];
      ASSERT_EQ(out_t->type, GGML_TYPE_F16);
      ASSERT_EQ(ggml_nelements(out_t), static_cast<std::int64_t>(total_elems));
      std::vector<ggml_fp16_t> decoded(total_elems);
      ASSERT_EQ(cudaMemcpy(decoded.data(), out_t->data, decoded.size() * sizeof(ggml_fp16_t),
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      for (std::size_t i = 0; i < decoded.size(); ++i) {
        EXPECT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[i]), expected[i]) << "planned index=" << i;
      }
    }
  }
}

TEST_F(KvQuantTest, LargeInterleavedFp8ViewsAndExactOverlapCrossCheck) {
  namespace ex = llmp::execution;
  namespace fmt = llmp::format;

  auto reg = ex::Registry::Create(kg::Implementations());
  ASSERT_TRUE(reg.has_value()) << reg.error().detail;

  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const auto arch = static_cast<std::uint32_t>(10 * major + minor);

  const auto selector_accepts = [&](std::array<std::uint64_t, 4> ne,
                                    std::array<std::uint64_t, 4> nb) {
    const std::array<ex::OperandFormat, 2> ops{
        ex::OperandFormat{
            .operand = 0,
            .encoding = fmt::Encoding::kF8E4M3,
            .layout = fmt::Layout::kDense,
            .ne = ne,
            .memory =
                ex::OperandMemory{.nb = nb, .view_offset = 0, .root_alignment = 16, .is_view = 1U},
        },
        ex::OperandFormat{
            .operand = ex::kOutputOperand,
            .encoding = fmt::Encoding::kF16,
            .layout = fmt::Layout::kDense,
            .ne = ne,
        },
    };
    ex::CapabilityQuery q;
    q.op = ir::Primitive(ir::Op::kConvert);
    q.operands = ops;
    q.arch = arch;
    q.features = ex::FeaturesForArch(arch);
    for (const auto id : ex::Candidates(*reg, q)) {
      if (reg->at(id).name == kg::kKvDecodeFp8F16Name) return true;
    }
    return false;
  };

  // 1) [64, 32769, 2] with pitches 256 and 385: 65,538 disjoint rows in 8,389,057 bytes.
  {
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kN1 = 32769;
    constexpr std::uint64_t kN2 = 2;
    constexpr std::uint64_t kS1 = 256;
    constexpr std::uint64_t kS2 = 385;
    constexpr std::uint64_t kRawBytes = kW + ((kN1 - 1) * kS1) + ((kN2 - 1) * kS2);
    static_assert(kRawBytes == 8389057ULL);

    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, 1}, {1, kS1, kS2, kRawBytes}));
    EXPECT_TRUE(selector_accepts({kW, kN1, kN2, 1}, {1, kS1, kS2, kRawBytes}));

    constexpr std::array<std::uint8_t, 8> kFp8Codes{0x38, 0x3C, 0x40, 0x44, 0xB8, 0xBC, 0xC0, 0xC4};
    constexpr std::array<float, 8> kFp8Values{1.0F, 1.5F, 2.0F, 3.0F, -1.0F, -1.5F, -2.0F, -3.0F};
    std::vector<std::byte> host_in(static_cast<std::size_t>(kRawBytes), std::byte{0});
    for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
      for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
        const std::size_t row_off = static_cast<std::size_t>((i2 * kS2) + (i1 * kS1));
        for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
          const std::size_t code_idx = static_cast<std::size_t>((i2 * 5 + i1 * 3 + i0) % 8);
          host_in[row_off + static_cast<std::size_t>(i0)] =
              static_cast<std::byte>(kFp8Codes[code_idx]);
        }
      }
    }

    auto* raw =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kRawBytes)), host_in);
    auto* view =
        ggml_view_3d(c(), raw, static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kN1),
                     static_cast<std::int64_t>(kN2), kS1, kS2, 0);
    TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
    constexpr std::size_t kTotalElems = static_cast<std::size_t>(kW * kN1 * kN2);
    auto* dst =
        Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kW),
                                 static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2)),
              std::vector<ggml_fp16_t>(kTotalElems, ggml_fp32_to_fp16(0.0F)));
    auto* cpy = ggml_cpy(c(), view, dst);
    TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));

    ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    // Repeated validation exercises the unchanged-descriptor cache.
    ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    Launched(kg::KvDecodeFp8F16(launch(), cpy), "large_interleaved_65538_rows");
    const auto decoded = Download<ggml_fp16_t>(dst);
    ASSERT_EQ(decoded.size(), kTotalElems);
    for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
      for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
        const std::size_t out_row = static_cast<std::size_t>(((i2 * kN1) + i1) * kW);
        for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
          const std::size_t code_idx = static_cast<std::size_t>((i2 * 5 + i1 * 3 + i0) % 8);
          ASSERT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[out_row + static_cast<std::size_t>(i0)]),
                          kFp8Values[code_idx])
              << "i2=" << i2 << " i1=" << i1 << " i0=" << i0;
        }
      }
    }
  }

  // 2) Negative overlapping large interleaved cases.
  {
    // [64, 32769, 2] with nb = [1, 256, 319]: row (1, 0) at 256..320 overlaps row (0, 1) at 319.
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({64, 32769, 2, 1}, {1, 256, 319, 8388991}));
    EXPECT_FALSE(selector_accepts({64, 32769, 2, 1}, {1, 256, 319, 8388991}));

    // [64, 1000, 1000] with colliding/overlapping interleaved strides.
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({64, 1000, 1000, 1}, {1, 256, 385, 641000}));
    EXPECT_FALSE(selector_accepts({64, 1000, 1000, 1}, {1, 256, 385, 641000}));
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({64, 1000, 1000, 1}, {1, 256, 320, 576000}));
    EXPECT_FALSE(selector_accepts({64, 1000, 1000, 1}, {1, 256, 320, 576000}));

    // Direct CheckKvDecodeFp8F16 rejection for [64, 32769, 2] nb=[1, 256, 319].
    constexpr std::uint64_t kBadRawBytes = 64 + (32768ULL * 256) + 319;
    auto* raw =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kBadRawBytes)));
    auto* view = ggml_view_3d(c(), raw, 64, 32769, 2, 256, 319, 0);
    TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
    auto* dst = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 64, 32769, 2));
    auto* cpy = ggml_cpy(c(), view, dst);
    TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));
    EXPECT_FALSE(kg::CheckKvDecodeFp8F16(cpy).has_value());

    // Direct CheckKvDecodeFp8F16 rejection for [64, 1000, 1000] nb=[1, 256, 385].
    constexpr std::uint64_t kRaw1000 = 64 + (999ULL * 256) + (999ULL * 385);
    auto* raw2 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kRaw1000)));
    auto* view2 = ggml_view_3d(c(), raw2, 64, 1000, 1000, 256, 385, 0);
    TensorArena::Bind(view2, reinterpret_cast<std::uintptr_t>(raw2->data));
    auto* dst2 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F16, 64, 1000, 1000));
    auto* cpy2 = ggml_cpy(c(), view2, dst2);
    TensorArena::Bind(cpy2, reinterpret_cast<std::uintptr_t>(dst2->data));
    EXPECT_FALSE(kg::CheckKvDecodeFp8F16(cpy2).has_value());
  }

  // 2b) 4-D interleaved view [64, 257, 2, 2] with nb = [1, 256, 320, 384]:
  //     1,028 disjoint rows (65,792 values) in 66,304 bytes, plus negative
  //     overlapping 4-D variants.
  {
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kN1 = 257;
    constexpr std::uint64_t kN2 = 2;
    constexpr std::uint64_t kN3 = 2;
    constexpr std::uint64_t kS1 = 256;
    constexpr std::uint64_t kS2 = 320;
    constexpr std::uint64_t kS3 = 384;
    constexpr std::uint64_t kRawBytes =
        kW + ((kN1 - 1) * kS1) + ((kN2 - 1) * kS2) + ((kN3 - 1) * kS3);
    static_assert(kRawBytes == 66304ULL);

    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3}));
    EXPECT_TRUE(selector_accepts({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3}));
    // Permuted axis order where the large axis is not nb[1].
    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN2, kN1, kN3}, {1, kS2, kS1, kS3}));
    // Very large n1 with small outer planes (n2 * n3 = 4 <= 1024).
    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, 100000, kN2, kN3}, {1, kS1, kS2, kS3}));

    constexpr std::array<std::uint8_t, 8> kFp8Codes{0x38, 0x3C, 0x40, 0x44, 0xB8, 0xBC, 0xC0, 0xC4};
    constexpr std::array<float, 8> kFp8Values{1.0F, 1.5F, 2.0F, 3.0F, -1.0F, -1.5F, -2.0F, -3.0F};
    std::vector<std::byte> host_in(static_cast<std::size_t>(kRawBytes), std::byte{0});
    for (std::uint64_t i3 = 0; i3 < kN3; ++i3) {
      for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
        for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
          const std::size_t row_off =
              static_cast<std::size_t>((i3 * kS3) + (i2 * kS2) + (i1 * kS1));
          for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
            const std::size_t code_idx =
                static_cast<std::size_t>((i3 * 7 + i2 * 5 + i1 * 3 + i0) % 8);
            host_in[row_off + static_cast<std::size_t>(i0)] =
                static_cast<std::byte>(kFp8Codes[code_idx]);
          }
        }
      }
    }

    auto* raw =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kRawBytes)), host_in);
    auto* view = ggml_view_4d(c(), raw, static_cast<std::int64_t>(kW),
                              static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                              static_cast<std::int64_t>(kN3), kS1, kS2, kS3, 0);
    TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
    constexpr std::size_t kTotalElems = static_cast<std::size_t>(kW * kN1 * kN2 * kN3);
    static_assert(kTotalElems == 65792U);
    auto* dst =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kW),
                                 static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                                 static_cast<std::int64_t>(kN3)),
              std::vector<ggml_fp16_t>(kTotalElems, ggml_fp32_to_fp16(0.0F)));
    auto* cpy = ggml_cpy(c(), view, dst);
    TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));

    ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    Launched(kg::KvDecodeFp8F16(launch(), cpy), "interleaved_4d_1028_rows");
    const auto decoded = Download<ggml_fp16_t>(dst);
    ASSERT_EQ(decoded.size(), kTotalElems);
    for (std::uint64_t i3 = 0; i3 < kN3; ++i3) {
      for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
        for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
          const std::size_t out_row =
              static_cast<std::size_t>(((((i3 * kN2) + i2) * kN1) + i1) * kW);
          for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
            const std::size_t code_idx =
                static_cast<std::size_t>((i3 * 7 + i2 * 5 + i1 * 3 + i0) % 8);
            ASSERT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[out_row + static_cast<std::size_t>(i0)]),
                            kFp8Values[code_idx])
                << "i3=" << i3 << " i2=" << i2 << " i1=" << i1 << " i0=" << i0;
          }
        }
      }
    }

    // Negative overlapping 4-D cases: nb=[1, 256, 319, 384] and nb=[1, 256, 320, 383].
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, 256, 319, 384}));
    EXPECT_FALSE(selector_accepts({kW, kN1, kN2, kN3}, {1, 256, 319, 384}));
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, 256, 320, 383}));
    EXPECT_FALSE(selector_accepts({kW, kN1, kN2, kN3}, {1, 256, 320, 383}));

    auto* bad_view = ggml_view_4d(c(), raw, static_cast<std::int64_t>(kW),
                                  static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                                  static_cast<std::int64_t>(kN3), 256, 319, 384, 0);
    TensorArena::Bind(bad_view, reinterpret_cast<std::uintptr_t>(raw->data));
    auto* bad_cpy = ggml_cpy(c(), bad_view, dst);
    TensorArena::Bind(bad_cpy, reinterpret_cast<std::uintptr_t>(dst->data));
    EXPECT_FALSE(kg::CheckKvDecodeFp8F16(bad_cpy).has_value());
  }

  // 2c) 4-D interleaved view above 1,024 planes: [64, 33, 32, 33] with
  //     nb = [1, 67584, 67648, 69632] (1,056 planes, 34,848 disjoint rows,
  //     2,230,272 values), exercising the exact O(1)-memory fallback.
  {
    constexpr std::uint64_t kW = 64;
    constexpr std::uint64_t kN1 = 33;
    constexpr std::uint64_t kN2 = 32;
    constexpr std::uint64_t kN3 = 33;
    constexpr std::uint64_t kS1 = 67584;
    constexpr std::uint64_t kS2 = 67648;
    constexpr std::uint64_t kS3 = 69632;
    constexpr std::uint64_t kRawBytes =
        kW + ((kN1 - 1) * kS1) + ((kN2 - 1) * kS2) + ((kN3 - 1) * kS3);
    constexpr std::size_t kTotalElems = static_cast<std::size_t>(kW * kN1 * kN2 * kN3);
    static_assert(kN2 * kN3 == 1056ULL);
    static_assert(kTotalElems == 2230272U);

    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3}));
    EXPECT_TRUE(selector_accepts({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3}));
    // Permuted axis orders exercise non-0 max_axis selection in the >1024-plane path.
    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN2, kN1, kN3}, {1, kS2, kS1, kS3}));
    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({kW, kN3, kN2, kN1}, {1, kS3, kS2, kS1}));

    constexpr std::array<std::uint8_t, 8> kFp8Codes{0x38, 0x3C, 0x40, 0x44, 0xB8, 0xBC, 0xC0, 0xC4};
    constexpr std::array<float, 8> kFp8Values{1.0F, 1.5F, 2.0F, 3.0F, -1.0F, -1.5F, -2.0F, -3.0F};
    std::vector<std::byte> host_in(static_cast<std::size_t>(kRawBytes), std::byte{0});
    for (std::uint64_t i3 = 0; i3 < kN3; ++i3) {
      for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
        for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
          const std::size_t row_off =
              static_cast<std::size_t>((i3 * kS3) + (i2 * kS2) + (i1 * kS1));
          for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
            const std::size_t code_idx =
                static_cast<std::size_t>((i3 * 7 + i2 * 5 + i1 * 3 + i0) % 8);
            host_in[row_off + static_cast<std::size_t>(i0)] =
                static_cast<std::byte>(kFp8Codes[code_idx]);
          }
        }
      }
    }

    auto* raw =
        Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kRawBytes)), host_in);
    auto* view = ggml_view_4d(c(), raw, static_cast<std::int64_t>(kW),
                              static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                              static_cast<std::int64_t>(kN3), kS1, kS2, kS3, 0);
    TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(raw->data));
    auto* dst =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kW),
                                 static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                                 static_cast<std::int64_t>(kN3)),
              std::vector<ggml_fp16_t>(kTotalElems, ggml_fp32_to_fp16(0.0F)));
    auto* cpy = ggml_cpy(c(), view, dst);
    TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));

    ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    ASSERT_TRUE(kg::CheckKvDecodeFp8F16(cpy).has_value());
    Launched(kg::KvDecodeFp8F16(launch(), cpy), "interleaved_4d_1056_planes");
    const auto decoded = Download<ggml_fp16_t>(dst);
    ASSERT_EQ(decoded.size(), kTotalElems);
    for (std::uint64_t i3 = 0; i3 < kN3; ++i3) {
      for (std::uint64_t i2 = 0; i2 < kN2; ++i2) {
        for (std::uint64_t i1 = 0; i1 < kN1; ++i1) {
          const std::size_t out_row =
              static_cast<std::size_t>(((((i3 * kN2) + i2) * kN1) + i1) * kW);
          for (std::uint64_t i0 = 0; i0 < kW; ++i0) {
            const std::size_t code_idx =
                static_cast<std::size_t>((i3 * 7 + i2 * 5 + i1 * 3 + i0) % 8);
            ASSERT_FLOAT_EQ(ggml_fp16_to_fp32(decoded[out_row + static_cast<std::size_t>(i0)]),
                            kFp8Values[code_idx])
                << "i3=" << i3 << " i2=" << i2 << " i1=" << i1 << " i0=" << i0;
          }
        }
      }
    }

    // Negative overlapping >1,024-plane 4-D views:
    // - nb=[1, 67584, 67647, 69632]: axis 1/2 overlap by 1 byte (67647 - 67584 = 63 < 64).
    // - nb=[1, 67584, 67648, 69631]: dc=1, db=-31 overlaps at distance 63 < 64.
    // - ne=[64, 33, 33, 33] nb=[1, 67584, 67648, 69632]: (a=0, b=32, c=0) collides with
    //   (a=31, b=0, c=1) because 32 * 67648 == 31 * 67584 + 69632.
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, kS1, kS2 - 1, kS3}));
    EXPECT_FALSE(selector_accepts({kW, kN1, kN2, kN3}, {1, kS1, kS2 - 1, kS3}));
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3 - 1}));
    EXPECT_FALSE(selector_accepts({kW, kN1, kN2, kN3}, {1, kS1, kS2, kS3 - 1}));
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({kW, 33, 33, 33}, {1, kS1, kS2, kS3}));
    EXPECT_FALSE(selector_accepts({kW, 33, 33, 33}, {1, kS1, kS2, kS3}));

    auto* bad_view1 = ggml_view_4d(c(), raw, static_cast<std::int64_t>(kW),
                                   static_cast<std::int64_t>(kN1), static_cast<std::int64_t>(kN2),
                                   static_cast<std::int64_t>(kN3), kS1, kS2 - 1, kS3, 0);
    TensorArena::Bind(bad_view1, reinterpret_cast<std::uintptr_t>(raw->data));
    auto* bad_cpy1 = ggml_cpy(c(), bad_view1, dst);
    TensorArena::Bind(bad_cpy1, reinterpret_cast<std::uintptr_t>(dst->data));
    EXPECT_FALSE(kg::CheckKvDecodeFp8F16(bad_cpy1).has_value());

    constexpr std::uint64_t kRaw33 = kW + (32ULL * kS1) + (32ULL * kS2) + (32ULL * kS3);
    auto* raw33 = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I8, static_cast<std::int64_t>(kRaw33)));
    auto* bad_view2 =
        ggml_view_4d(c(), raw33, static_cast<std::int64_t>(kW), 33, 33, 33, kS1, kS2, kS3, 0);
    TensorArena::Bind(bad_view2, reinterpret_cast<std::uintptr_t>(raw33->data));
    auto* dst33 =
        Place(ggml_new_tensor_4d(c(), GGML_TYPE_F16, static_cast<std::int64_t>(kW), 33, 33, 33));
    auto* bad_cpy2 = ggml_cpy(c(), bad_view2, dst33);
    TensorArena::Bind(bad_cpy2, reinterpret_cast<std::uintptr_t>(dst33->data));
    EXPECT_FALSE(kg::CheckKvDecodeFp8F16(bad_cpy2).has_value());
  }

  // 3) Exhaustive brute-force cross-check of Fp8KvDecodeStridesValid against exact
  //    offset sorting across 1,000+ random 2D and 4D interleaved shapes.
  {
    const auto brute_force_disjoint = [](std::uint64_t w, std::uint64_t n0, std::uint64_t s0,
                                         std::uint64_t n1, std::uint64_t s1, std::uint64_t n2,
                                         std::uint64_t s2) {
      std::vector<std::uint64_t> offsets;
      offsets.reserve(static_cast<std::size_t>(n0 * n1 * n2));
      for (std::uint64_t i2 = 0; i2 < n2; ++i2) {
        for (std::uint64_t i1 = 0; i1 < n1; ++i1) {
          for (std::uint64_t i0 = 0; i0 < n0; ++i0) {
            offsets.push_back((i0 * s0) + (i1 * s1) + (i2 * s2));
          }
        }
      }
      std::sort(offsets.begin(), offsets.end());
      for (std::size_t k = 1; k < offsets.size(); ++k) {
        if (offsets[k] - offsets[k - 1] < w) return false;
      }
      return true;
    };

    std::mt19937_64 rng(0x5EED49CULL);
    // Edge case: q == n0 - 1 where (n0 * s0) is not a valid row.
    EXPECT_TRUE(kg::Fp8KvDecodeStridesValid({64, 2, 2, 1}, {1, 100, 164, 400}));
    EXPECT_FALSE(kg::Fp8KvDecodeStridesValid({64, 2, 2, 1}, {1, 100, 163, 400}));

    // 800 random 2D interleaved cases (including large max_db exercising Euclidean O(log s)).
    for (int iter = 0; iter < 800; ++iter) {
      const std::uint64_t w = 2ULL * (1ULL + (rng() % 32));
      const std::uint64_t n0 = 2ULL + (rng() % 200);
      const std::uint64_t n1 = 2ULL + (rng() % 200);
      const std::uint64_t s0 = w + (rng() % (w * 12 + 1));
      const std::uint64_t s1 = s0 + (rng() % (s0 * 6 + 1));
      const std::uint64_t outer = w + ((n0 - 1) * s0) + ((n1 - 1) * s1);
      const bool want = brute_force_disjoint(w, n0, s0, n1, s1, 1, outer);
      const bool got = kg::Fp8KvDecodeStridesValid({w, n0, n1, 1}, {1, s0, s1, outer});
      ASSERT_EQ(got, want) << "2D iter=" << iter << " w=" << w << " n0=" << n0 << " s0=" << s0
                           << " n1=" << n1 << " s1=" << s1;
      // Also check swapped axis order.
      const bool got_swapped = kg::Fp8KvDecodeStridesValid({w, n1, n0, 1}, {1, s1, s0, outer});
      ASSERT_EQ(got_swapped, want) << "2D swapped iter=" << iter;
    }

    // 400 random 4D (3 live axes) cases: both <= 1024 total rows and > 1024 total
    // rows where the two smaller axes have product <= 1024, exercising the exact
    // modulo-stride plane-residue check (fast gap path + sliding-window path).
    for (int iter = 0; iter < 400; ++iter) {
      const std::uint64_t w = 2ULL * (1ULL + (rng() % 16));
      const std::uint64_t n0 = (iter < 200) ? (2ULL + (rng() % 8)) : (100ULL + (rng() % 250));
      const std::uint64_t n1 = 2ULL + (rng() % 7);
      const std::uint64_t n2 = 2ULL + (rng() % 7);
      const std::uint64_t s0 = w + (rng() % (w * 8 + 1));
      const std::uint64_t s1 = s0 + (rng() % (s0 * 4 + 1));
      const std::uint64_t span01 = w + ((n0 - 1) * s0) + ((n1 - 1) * s1);
      const std::uint64_t s2 =
          (iter % 3 == 0) ? (span01 + (rng() % (w * 4 + 1))) : (s1 + (rng() % (s1 * 3 + 1)));
      const bool want = brute_force_disjoint(w, n0, s0, n1, s1, n2, s2);
      const bool got = kg::Fp8KvDecodeStridesValid({w, n0, n1, n2}, {1, s0, s1, s2});
      ASSERT_EQ(got, want) << "4D iter=" << iter << " w=" << w << " n=[" << n0 << "," << n1 << ","
                           << n2 << "] s=[" << s0 << "," << s1 << "," << s2 << "]";
      // Permuted axis order exercises max_axis selection for non-0 indices.
      const bool got_perm = kg::Fp8KvDecodeStridesValid({w, n1, n2, n0}, {1, s1, s2, s0});
      ASSERT_EQ(got_perm, want) << "4D permuted iter=" << iter;
    }

    // 80 random 4D cases with n_b * n_c > 1024 (all three live extents >= 33 so
    // every axis choice exceeds kMaxExact3AxisPlanes), verifying the exact O(1)-memory
    // fallback across disjoint, overlapping, and db_lo/db_hi clamping boundary cases.
    int high_plane_disjoint = 0;
    int high_plane_overlap = 0;
    for (int iter = 0; iter < 80; ++iter) {
      const std::uint64_t w = 2ULL * (1ULL + (rng() % 32));
      const std::uint64_t n0 = 33ULL + (rng() % 10);
      const std::uint64_t n1 = 33ULL + (rng() % 10);
      const std::uint64_t n2 = 33ULL + (rng() % 10);
      std::uint64_t s0 = 0;
      std::uint64_t s1 = 0;
      std::uint64_t s2 = 0;
      if (iter % 3 == 0) {
        // Near-boundary interleaved modular packing (produces both disjoint and 1-byte overlaps).
        const std::uint64_t step1 = w + (rng() % 3) - ((iter % 6 == 0) ? 0ULL : 1ULL);
        const std::uint64_t step2 = (n1 * w) + (rng() % 5) - ((iter % 6 == 0) ? 0ULL : 2ULL);
        s0 = (n1 * n2 * w) + (rng() % (w * 4 + 1));
        s1 = s0 + step1;
        s2 = s0 + step2;
      } else if (iter % 3 == 1) {
        // Wide stride spread to exercise db_lo/db_hi clamping and max_dc truncation.
        s0 = (n1 * w) + (rng() % (w * 8 + 1));
        s1 = s0 + w + (rng() % (w * 6 + 1));
        const std::uint64_t max_a_span = ((n0 - 1) * s0) + w;
        s2 = (max_a_span / 2) + (rng() % (max_a_span + 1));
      } else {
        // Arbitrary interleaved strides (small and medium multiples of w).
        s0 = w + (rng() % (w * 64 + 1));
        s1 = s0 + (rng() % (s0 * 3 + 1));
        s2 = s1 + (rng() % (s1 * 3 + 1));
      }
      const bool want = brute_force_disjoint(w, n0, s0, n1, s1, n2, s2);
      if (want) {
        ++high_plane_disjoint;
      } else {
        ++high_plane_overlap;
      }
      const bool got = kg::Fp8KvDecodeStridesValid({w, n0, n1, n2}, {1, s0, s1, s2});
      ASSERT_EQ(got, want) << "4D >1024-plane iter=" << iter << " w=" << w << " n=[" << n0 << ","
                           << n1 << "," << n2 << "] s=[" << s0 << "," << s1 << "," << s2 << "]";
      const bool got_perm = kg::Fp8KvDecodeStridesValid({w, n2, n0, n1}, {1, s2, s0, s1});
      ASSERT_EQ(got_perm, want) << "4D >1024-plane permuted iter=" << iter;
    }
    EXPECT_GT(high_plane_disjoint, 0);
    EXPECT_GT(high_plane_overlap, 0);
  }
}

TEST_F(KvQuantTest, HybridGlobalQ4_1AndNvfp4StoreAndDecodeRoundTrip) {
  constexpr std::int64_t kWidth = 256;
  constexpr std::int64_t kRows = 8;
  constexpr std::int64_t kCells = 64;
  for (const ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_NVFP4}) {
    SCOPED_TRACE(ggml_type_name(type));
    auto values = StoreValues(type == GGML_TYPE_NVFP4 ? 912 : 911, N(kWidth * kRows));
    if (type == GGML_TYPE_Q4_1) {
      // block_q4_1 stores d and m in FP16 (max 65504), so StoreValues' 1e20f
      // stress block overflows both GPU and reference into inf + (-inf) = NaN.
      for (float& x : values) x = std::clamp(x, -1000.0f, 1000.0f);
    }
    std::vector<std::int64_t> ids(N(kRows));
    for (std::int64_t r = 0; r < kRows; ++r) ids[N(r)] = (r * 7 + 3) % kCells;
    const auto row_bytes = ggml_row_size(type, kWidth);
    std::vector<std::byte> zero_cache(row_bytes * N(kCells), std::byte{0});
    auto* v = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kRows), values);
    auto* index = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, kRows), ids);
    auto* cache = Place(ggml_new_tensor_2d(c(), type, kWidth, kCells), zero_cache);
    auto* store = ggml_set_rows(c(), cache, v, index);
    TensorArena::Bind(store, reinterpret_cast<std::uintptr_t>(cache->data));
    ASSERT_TRUE(kg::CheckSetRowsQuant(store));
    Launched(kg::SetRowsQuant(launch(), store), "hybrid 4-bit store");

    // Decode all cells back to F16 via KvDecodeF16 and verify written rows match StoreStateRow.
    auto* dst = ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCells);
    std::vector<std::uint16_t> empty_dst(N(kWidth * kCells), 0);
    Place(dst, empty_dst);
    auto* cpy = ggml_cpy(c(), cache, dst);
    TensorArena::Bind(cpy, reinterpret_cast<std::uintptr_t>(dst->data));
    ASSERT_TRUE(kg::CheckKvDecodeF16(cpy));
    Launched(kg::KvDecodeF16(launch(), cpy), "hybrid 4-bit decode to f16");

    const auto got_f16 = Download<ggml_fp16_t>(dst);
    const auto enc = type == GGML_TYPE_NVFP4 ? Encoding::kNvfp4 : Encoding::kQ4_1;
    std::vector<double> src_row(N(kWidth));
    std::vector<double> ref_row(N(kWidth));
    for (std::int64_t r = 0; r < kRows; ++r) {
      for (std::int64_t j = 0; j < kWidth; ++j) src_row[N(j)] = values[N((r * kWidth) + j)];
      ASSERT_TRUE(ref::StoreStateRow(enc, src_row, ref_row));
      const std::size_t off = N(ids[N(r)] * kWidth);
      double mse = 0.0;
      double ref_energy = 0.0;
      for (std::int64_t j = 0; j < kWidth; ++j) {
        const double g = ggml_fp16_to_fp32(got_f16[off + N(j)]);
        const double w = ref_row[N(j)];
        mse += (g - w) * (g - w);
        ref_energy += w * w;
      }
      EXPECT_LT(mse / std::max(ref_energy, 1e-12), 1e-3) << "row " << r;
    }
  }
}

TEST_F(KvQuantTest, HybridGlobalQ4_1AndNvfp4NativeFlashAttnMatchesReference) {
  struct AttnCase {
    std::int64_t head;
    std::int64_t heads;
    std::int64_t kv_heads;
    std::int64_t rows;
    std::int64_t cells;
    bool with_sinks;
  };
  constexpr std::array<AttnCase, 6> kCases = {{
      {.head = 64, .heads = 8, .kv_heads = 1, .rows = 1, .cells = 256, .with_sinks = false},
      {.head = 128, .heads = 32, .kv_heads = 2, .rows = 1, .cells = 256, .with_sinks = false},
      {.head = 128, .heads = 32, .kv_heads = 2, .rows = 1, .cells = 2048, .with_sinks = false},
      {.head = 128, .heads = 32, .kv_heads = 2, .rows = 4, .cells = 2048, .with_sinks = true},
      {.head = 128, .heads = 16, .kv_heads = 1, .rows = 16, .cells = 512, .with_sinks = false},
      {.head = 128, .heads = 2, .kv_heads = 2, .rows = 1, .cells = 256, .with_sinks = false},
  }};
  const auto decode_q4_1_block = [](const std::byte* p, double* out) {
    ggml_fp16_t dm[2];
    std::memcpy(dm, p, 4);
    const double d = ggml_fp16_to_fp32(dm[0]);
    const double m = ggml_fp16_to_fp32(dm[1]);
    for (int j = 0; j < 16; ++j) {
      const auto b = std::to_integer<std::uint8_t>(p[4 + j]);
      out[j] = d * static_cast<double>(b & 0x0FU) + m;
      out[j + 16] = d * static_cast<double>(b >> 4U) + m;
    }
  };
  const auto decode_nvfp4_block = [](const std::byte* p, double* out) {
    for (int sb = 0; sb < 4; ++sb) {
      const auto u = std::to_integer<std::uint8_t>(p[sb]);
      const std::uint32_t e = (u >> 3U) & 15U;
      const std::uint32_t m = u & 7U;
      const double scale =
          e != 0U ? std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7)
                  : static_cast<double>(m) * 0.001953125;
      for (int j = 0; j < 8; ++j) {
        const auto b = std::to_integer<std::uint8_t>(p[4 + sb * 8 + j]);
        out[sb * 16 + j] = ref::E2m1ToF32(b & 0x0FU) * scale;
        out[sb * 16 + j + 8] = ref::E2m1ToF32(b >> 4U) * scale;
      }
    }
  };
  std::uint64_t seed = 20261222;
  for (const ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_NVFP4}) {
    const std::size_t block_elems = type == GGML_TYPE_NVFP4 ? 64 : 32;
    const std::size_t block_bytes = ggml_type_size(type);
    for (const AttnCase& ac : kCases) {
      SCOPED_TRACE(std::format("{} D{} {}/{} rows={} cells={} sinks={}", ggml_type_name(type),
                               ac.head, ac.heads, ac.kv_heads, ac.rows, ac.cells, ac.with_sinks));
      const std::int64_t d = ac.head;
      const std::int64_t width = d * ac.kv_heads;
      const auto row_bytes = ggml_row_size(type, width);
      const auto head_bytes = ggml_row_size(type, d);
      const float scale = 1.0f / std::sqrt(static_cast<float>(d));
      const auto queries = Normal(++seed, N(d * ac.rows * ac.heads), 1.0f);
      const auto k_f32 = Normal(++seed, N(width * ac.cells), 1.0f);
      const auto v_f32 = Normal(++seed, N(width * ac.cells), 1.0f);
      std::vector<std::int64_t> all_ids(N(ac.cells));
      for (std::int64_t i = 0; i < ac.cells; ++i) all_ids[N(i)] = i;
      std::vector<std::byte> zero_cache(row_bytes * N(ac.cells), std::byte{0});

      // Populate quantized K and V caches using SetRowsQuant (the live write path).
      auto* k_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, ac.cells), k_f32);
      auto* v_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, width, ac.cells), v_f32);
      auto* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, ac.cells), all_ids);
      auto* k_root = Place(ggml_new_tensor_2d(c(), type, width, ac.cells), zero_cache);
      auto* v_root = Place(ggml_new_tensor_2d(c(), type, width, ac.cells), zero_cache);
      auto* k_store = ggml_set_rows(c(), k_root, k_src, ids);
      auto* v_store = ggml_set_rows(c(), v_root, v_src, ids);
      TensorArena::Bind(k_store, reinterpret_cast<std::uintptr_t>(k_root->data));
      TensorArena::Bind(v_store, reinterpret_cast<std::uintptr_t>(v_root->data));
      ASSERT_TRUE(kg::CheckSetRowsQuant(k_store));
      ASSERT_TRUE(kg::CheckSetRowsQuant(v_store));
      Launched(kg::SetRowsQuant(launch(), k_store), "store K");
      Launched(kg::SetRowsQuant(launch(), v_store), "store V");

      // Download quantized K/V bytes and decode exactly on CPU for F64 reference attention.
      const auto k_bytes = Download<std::byte>(k_root);
      const auto v_bytes = Download<std::byte>(v_root);
      std::vector<double> k_dec(N(ac.cells * width));
      std::vector<double> v_dec(N(ac.cells * width));
      for (std::int64_t cell = 0; cell < ac.cells; ++cell) {
        const std::byte* kp = k_bytes.data() + N(cell) * row_bytes;
        const std::byte* vp = v_bytes.data() + N(cell) * row_bytes;
        double* kd = k_dec.data() + N(cell * width);
        double* vd = v_dec.data() + N(cell * width);
        for (std::int64_t off = 0, b = 0; off < width;
             off += static_cast<std::int64_t>(block_elems), ++b) {
          if (type == GGML_TYPE_NVFP4) {
            decode_nvfp4_block(kp + static_cast<std::size_t>(b) * block_bytes, kd + off);
            decode_nvfp4_block(vp + static_cast<std::size_t>(b) * block_bytes, vd + off);
          } else {
            decode_q4_1_block(kp + static_cast<std::size_t>(b) * block_bytes, kd + off);
            decode_q4_1_block(vp + static_cast<std::size_t>(b) * block_bytes, vd + off);
          }
        }
      }

      // Causal-ish mask leaving some trailing cells masked to exercise tile skipping.
      std::vector<float> mask(N(ac.cells * ac.rows), 0.0f);
      for (std::int64_t r = 0; r < ac.rows; ++r) {
        const std::int64_t valid = ac.cells - 73 - (ac.rows - 1 - r);
        for (std::int64_t cell = valid; cell < ac.cells; ++cell) {
          mask[N(r * ac.cells + cell)] = -std::numeric_limits<float>::infinity();
        }
      }
      std::vector<float> sink_values;
      if (ac.with_sinks) sink_values = Normal(++seed, N(ac.heads), 1.5f);

      // Exact F64 reference attention over the decoded K/V bytes.
      std::vector<float> want(N(d * ac.heads * ac.rows), 0.0f);
      const std::int64_t gqa = ac.heads / ac.kv_heads;
      for (std::int64_t r = 0; r < ac.rows; ++r) {
        for (std::int64_t h = 0; h < ac.heads; ++h) {
          const std::int64_t kvh = h / gqa;
          const float* qp = queries.data() + N((h * ac.rows + r) * d);
          std::vector<double> scores(N(ac.cells));
          double max_s = ac.with_sinks ? static_cast<double>(sink_values[N(h)])
                                       : -std::numeric_limits<double>::infinity();
          for (std::int64_t cell = 0; cell < ac.cells; ++cell) {
            const float mv = mask[N(r * ac.cells + cell)];
            if (std::isinf(mv) && mv < 0.0f) {
              scores[N(cell)] = -std::numeric_limits<double>::infinity();
              continue;
            }
            const double* kp = k_dec.data() + N(cell * width + kvh * d);
            double dot = 0.0;
            for (std::int64_t j = 0; j < d; ++j) dot += static_cast<double>(qp[j]) * kp[j];
            const double s = dot * static_cast<double>(scale) + static_cast<double>(mv);
            scores[N(cell)] = s;
            if (s > max_s) max_s = s;
          }
          double denom =
              ac.with_sinks ? std::exp(static_cast<double>(sink_values[N(h)]) - max_s) : 0.0;
          std::vector<double> out_d(N(d), 0.0);
          for (std::int64_t cell = 0; cell < ac.cells; ++cell) {
            if (std::isinf(scores[N(cell)]) && scores[N(cell)] < 0.0) continue;
            const double p = std::exp(scores[N(cell)] - max_s);
            denom += p;
            const double* vp = v_dec.data() + N(cell * width + kvh * d);
            for (std::int64_t j = 0; j < d; ++j) out_d[N(j)] += p * vp[j];
          }
          float* dst = want.data() + N((r * ac.heads + h) * d);
          for (std::int64_t j = 0; j < d; ++j) dst[j] = static_cast<float>(out_d[N(j)] / denom);
        }
      }

      // Run native 4-bit KV FlashAttention on device.
      auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, d, ac.rows, ac.heads), queries);
      auto* k = ggml_view_3d(c(), k_root, d, ac.cells, ac.kv_heads, k_root->nb[1], head_bytes, 0);
      auto* v = ggml_view_3d(c(), v_root, d, ac.cells, ac.kv_heads, v_root->nb[1], head_bytes, 0);
      TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(k_root->data));
      TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(v_root->data));
      std::vector<ggml_fp16_t> mask_bits(mask.size());
      for (std::size_t i = 0; i < mask.size(); ++i) mask_bits[i] = ggml_fp32_to_fp16(mask[i]);
      auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, ac.cells, ac.rows), mask_bits);
      auto* node = ggml_flash_attn_ext(c(), q, k, v, m, scale, 0.0f, 0.0f);
      if (ac.with_sinks) {
        ggml_flash_attn_ext_set_sinks(
            node, Place(ggml_new_tensor_1d(c(), GGML_TYPE_F32, ac.heads), sink_values));
      }
      ggml_prec_set_acc(node, GGML_PREC_F32);
      Place(node);
      ASSERT_TRUE(kg::CheckFlashAttnVecQuant(node));
      const auto plan = kg::PlanFlashAttnVecQuant(launch(), node);
      ASSERT_TRUE(plan.has_value());
      EXPECT_FALSE(plan->mask_prepass);
      Launched(kg::FlashAttnVecQuant(launch(), node), "native 4-bit KV flash attention");
      const auto got = Download(node);
      const double nmse = Nmse(got, want);
      EXPECT_LE(nmse, kFlashAttnNmse);
      EXPECT_TRUE(std::ranges::all_of(got, [](float x) { return std::isfinite(x); }));
      std::cout << std::format("native {} D{} heads {}/{} rows={} cells={} sinks={}: NMSE {:.3e}\n",
                               ggml_type_name(type), ac.head, ac.heads, ac.kv_heads, ac.rows,
                               ac.cells, ac.with_sinks, nmse);
    }
  }

  // Finite high-dynamic-range regression for QuantDecode4BitVecD128Kernel
  // (gqa=1, rows=1, D=128): q_scaled * k products exceeding FP16 max (65,504)
  // overflow FP16 to inf -> NaN unless the dot product stays in FP32.
  for (const ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_NVFP4}) {
    SCOPED_TRACE(std::format("high-dynamic-range {}", ggml_type_name(type)));
    constexpr std::int64_t kD = 128;
    constexpr std::int64_t kHeads = 2;
    constexpr std::int64_t kCells = 256;
    constexpr std::int64_t kWidth = kD * kHeads;
    const auto row_bytes = ggml_row_size(type, kWidth);
    const auto head_bytes = ggml_row_size(type, kD);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));
    // Construct queries and keys where q_scaled * k reaches ~67,320 > FP16 max
    // (65,504) on alternating lanes while cancelling to dot=0 in FP32. Both Q4_1
    // (d=16, q=15, m=0) and NVFP4 (ue4m3=40, e2m1=6) represent 240.0f exactly.
    std::vector<float> q_h(N(kD * kHeads), 0.0f);
    std::vector<float> k_f32(N(kWidth * kCells), 0.0f);
    std::vector<float> v_f32(N(kWidth * kCells), 0.0f);
    for (std::int64_t h = 0; h < kHeads; ++h) {
      q_h[N(h * kD + 0)] = 2200.0f;
      q_h[N(h * kD + 1)] = -2200.0f;
      q_h[N(h * kD + 2)] = 2200.0f;
      q_h[N(h * kD + 3)] = -2200.0f;
    }
    for (std::int64_t cell = 0; cell < kCells; ++cell) {
      for (std::int64_t h = 0; h < kHeads; ++h) {
        k_f32[N(cell * kWidth + h * kD + 0)] = 240.0f;
        k_f32[N(cell * kWidth + h * kD + 1)] = 240.0f;
        k_f32[N(cell * kWidth + h * kD + 2)] = 240.0f;
        k_f32[N(cell * kWidth + h * kD + 3)] = 240.0f;
        for (std::int64_t j = 0; j < kD; ++j) {
          v_f32[N(cell * kWidth + h * kD + j)] = (cell % 2 == 0) ? 1.0f : -1.0f;
        }
      }
    }
    std::vector<std::int64_t> all_ids(N(kCells));
    for (std::int64_t i = 0; i < kCells; ++i) all_ids[N(i)] = i;
    std::vector<std::byte> zero_cache(row_bytes * N(kCells), std::byte{0});
    auto* k_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kCells), k_f32);
    auto* v_src = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F32, kWidth, kCells), v_f32);
    auto* ids = Place(ggml_new_tensor_1d(c(), GGML_TYPE_I64, kCells), all_ids);
    auto* k_root = Place(ggml_new_tensor_2d(c(), type, kWidth, kCells), zero_cache);
    auto* v_root = Place(ggml_new_tensor_2d(c(), type, kWidth, kCells), zero_cache);
    auto* k_store = ggml_set_rows(c(), k_root, k_src, ids);
    auto* v_store = ggml_set_rows(c(), v_root, v_src, ids);
    TensorArena::Bind(k_store, reinterpret_cast<std::uintptr_t>(k_root->data));
    TensorArena::Bind(v_store, reinterpret_cast<std::uintptr_t>(v_root->data));
    Launched(kg::SetRowsQuant(launch(), k_store), "store hdr K");
    Launched(kg::SetRowsQuant(launch(), v_store), "store hdr V");
    // Verify quantized/decoded K retains exact 240.0f on active lanes so
    // q_scaled * k genuinely exceeds FP16 max (65,504).
    auto* k_dec_dst = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kWidth, kCells));
    auto* k_dec = ggml_cpy(c(), k_root, k_dec_dst);
    TensorArena::Bind(k_dec, reinterpret_cast<std::uintptr_t>(k_dec_dst->data));
    Launched(kg::KvDecodeF16(launch(), k_dec), "decode hdr K");
    const auto k_dec_f16 = Download<ggml_fp16_t>(k_dec_dst);
    ASSERT_EQ(k_dec_f16.size(), N(kWidth * kCells));
    for (std::int64_t cell = 0; cell < kCells; ++cell) {
      for (std::int64_t h = 0; h < kHeads; ++h) {
        for (std::int64_t j = 0; j < 4; ++j) {
          EXPECT_FLOAT_EQ(ggml_fp16_to_fp32(k_dec_f16[N(cell * kWidth + h * kD + j)]), 240.0f);
        }
      }
    }
    auto* q = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, kD, 1, kHeads), q_h);
    auto* k = ggml_view_3d(c(), k_root, kD, kCells, kHeads, k_root->nb[1], head_bytes, 0);
    auto* v = ggml_view_3d(c(), v_root, kD, kCells, kHeads, v_root->nb[1], head_bytes, 0);
    TensorArena::Bind(k, reinterpret_cast<std::uintptr_t>(k_root->data));
    TensorArena::Bind(v, reinterpret_cast<std::uintptr_t>(v_root->data));
    std::vector<ggml_fp16_t> mask_bits(N(kCells), ggml_fp32_to_fp16(0.0f));
    auto* m = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, kCells, 1), mask_bits);
    auto* node = ggml_flash_attn_ext(c(), q, k, v, m, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(node, GGML_PREC_F32);
    Place(node);
    ASSERT_TRUE(kg::CheckFlashAttnVecQuant(node));
    Launched(kg::FlashAttnVecQuant(launch(), node), "native 4-bit HDR flash attention");
    const auto got = Download(node);
    ASSERT_EQ(got.size(), N(kD * kHeads));
    for (float x : got) {
      ASSERT_TRUE(std::isfinite(x));
      EXPECT_NEAR(x, 0.0f, 1e-3f);
    }
  }

  // Rejection checks: D=256 and softcap > 0 are refused for Q4_1 / NVFP4.
  for (const ggml_type type : {GGML_TYPE_Q4_1, GGML_TYPE_NVFP4}) {
    auto* q256 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 256, 1, 2));
    auto* k256 = Place(ggml_new_tensor_3d(c(), type, 256, 256, 2));
    auto* v256 = Place(ggml_new_tensor_3d(c(), type, 256, 256, 2));
    auto* m256 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 1));
    auto* n256 = ggml_flash_attn_ext(c(), q256, k256, v256, m256, 1.0f / 16.0f, 0.0f, 0.0f);
    ggml_prec_set_acc(n256, GGML_PREC_F32);
    Place(n256);
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(n256));

    auto* q128 = Place(ggml_new_tensor_3d(c(), GGML_TYPE_F32, 128, 1, 2));
    auto* k128 = Place(ggml_new_tensor_3d(c(), type, 128, 256, 2));
    auto* v128 = Place(ggml_new_tensor_3d(c(), type, 128, 256, 2));
    auto* m128 = Place(ggml_new_tensor_2d(c(), GGML_TYPE_F16, 256, 1));
    auto* ncap = ggml_flash_attn_ext(c(), q128, k128, v128, m128, 1.0f / 11.3f, 0.0f, 30.0f);
    ggml_prec_set_acc(ncap, GGML_PREC_F32);
    Place(ncap);
    EXPECT_FALSE(kg::CheckFlashAttnVecQuant(ncap));
  }
}

}  // namespace
