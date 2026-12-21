// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Structured decision attention (MaskKind::kDecision, llmp.decision.mask,
// FA2 AnalyticalMaskKind::kDecision) and Llama4QueryScale GPU parity tests.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "ggml.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

using llmp::test_support::Checked;

namespace llmp {
namespace {

namespace kg = llmp::kernels::ggml;
namespace fa2 = llmp::kernels::ggml::fa2;

bool DecisionVisible(std::int32_t owner_r, std::int32_t q_r, std::int32_t owner_c,
                     std::int32_t q_c) {
  return (owner_r >= 0) && (owner_r == owner_c) && (q_r == -2 || q_c < 0 || q_r == q_c);
}

double Llama4ScaleCpu(std::int32_t pos, float beta, std::int32_t orig_ctx) {
  if (beta <= 0.0f || orig_ctx <= 0 || pos < orig_ctx) return 1.0;
  return 1.0 + static_cast<double>(beta) *
                   std::log1p(std::floor(static_cast<double>(pos) / static_cast<double>(orig_ctx)));
}

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t count = 0;
  explicit DeviceBuf(std::size_t n) : count(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
    }
  }
  ~DeviceBuf() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  void Upload(const std::vector<T>& host) {
    ASSERT_EQ(host.size(), count);
    if (count > 0) {
      ASSERT_EQ(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
  }
  std::vector<T> Download() const {
    std::vector<T> host(count);
    if (count > 0) {
      EXPECT_EQ(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    return host;
  }
};

struct GpuCtx {
  std::unique_ptr<providers::DeviceExecution> execution;
  providers::StreamId stream_id{};
  std::unique_ptr<kg::LaunchContext> launch;
  std::uint64_t pool_addr = 0;
  cudaStream_t stream = nullptr;
  int device = 0;
  int cc = 0;
  int sms = 0;

  static GpuCtx& Get() {
    static GpuCtx ctx;
    return ctx;
  }

  GpuCtx() {
    EXPECT_EQ(cudaGetDevice(&device), cudaSuccess);
    cudaDeviceProp prop{};
    EXPECT_EQ(cudaGetDeviceProperties(&prop, device), cudaSuccess);
    cc = (prop.major * 10) + prop.minor;
    sms = prop.multiProcessorCount;
    execution = Checked(providers::cuda::OpenDeviceExecution(device));
    stream_id = Checked(execution->CreateStream());
    EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    void* raw = nullptr;
    constexpr std::uint64_t kPool = 16ULL << 20U;
    EXPECT_EQ(cudaMalloc(&raw, kPool), cudaSuccess);
    pool_addr = reinterpret_cast<std::uintptr_t>(raw);
    launch = Checked(kg::LaunchContext::Create(
        device, *execution, stream_id, {.base = pool_addr, .size = base::Bytes(kPool)}));
  }
  ~GpuCtx() {
    launch.reset();
    if (pool_addr != 0) cudaFree(reinterpret_cast<void*>(static_cast<std::uintptr_t>(pool_addr)));
    if (stream != nullptr) cudaStreamDestroy(stream);
  }
  void Sync() {
    const auto fence = Checked(execution->Record(stream_id));
    while (Checked(execution->Query(fence)) == providers::FenceState::kPending) {
    }
    EXPECT_TRUE(execution->Release(fence).has_value());
    EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  }
};

// CPU reference GQA attention [rows, heads, D] over F16 K/V [cells, kv_heads, D].
std::vector<float> CpuDecisionAttention(const std::vector<float>& q,
                                        const std::vector<std::uint16_t>& k_f16,
                                        const std::vector<std::uint16_t>& v_f16,
                                        const std::vector<std::int32_t>& q_tags,
                                        const std::vector<std::int32_t>& c_tags, std::size_t rows,
                                        std::size_t cells, std::size_t heads, std::size_t kv_heads,
                                        std::size_t d, float scale) {
  const std::size_t gqa = heads / kv_heads;
  std::vector<float> out(rows * heads * d, 0.0f);
  std::vector<double> scores(cells);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::int32_t orow = q_tags[2 * r];
    const std::int32_t qrow = q_tags[(2 * r) + 1];
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t kvh = h / gqa;
      double max_s = -std::numeric_limits<double>::infinity();
      for (std::size_t c = 0; c < cells; ++c) {
        if (!DecisionVisible(orow, qrow, c_tags[2 * c], c_tags[(2 * c) + 1])) {
          scores[c] = -std::numeric_limits<double>::infinity();
          continue;
        }
        double dot = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
          const float qv = q[(((r * heads) + h) * d) + i];
          const float kv = __half2float(std::bit_cast<half>(k_f16[(((c * kv_heads) + kvh) * d) + i]));
          dot += static_cast<double>(qv) * static_cast<double>(kv);
        }
        scores[c] = dot * static_cast<double>(scale);
        max_s = std::max(max_s, scores[c]);
      }
      if (!std::isfinite(max_s)) continue;
      double sum = 0.0;
      for (std::size_t c = 0; c < cells; ++c) {
        if (std::isfinite(scores[c])) {
          scores[c] = std::exp(scores[c] - max_s);
          sum += scores[c];
        } else {
          scores[c] = 0.0;
        }
      }
      for (std::size_t i = 0; i < d; ++i) {
        double acc = 0.0;
        for (std::size_t c = 0; c < cells; ++c) {
          if (scores[c] == 0.0) continue;
          const float vv = __half2float(std::bit_cast<half>(v_f16[(((c * kv_heads) + kvh) * d) + i]));
          acc += scores[c] * static_cast<double>(vv);
        }
        out[(((r * heads) + h) * d) + i] = static_cast<float>(acc / sum);
      }
    }
  }
  return out;
}

TEST(DecisionMaskGpuTest, MaterializedMaskMatchesCpuReference) {
  auto& gpu = GpuCtx::Get();
  constexpr std::size_t kRows = 47;
  constexpr std::size_t kPaddedRows = 64;
  constexpr std::size_t kCells = 128;

  std::vector<std::int32_t> q_tags(kPaddedRows * 2, -1);
  std::vector<std::int32_t> c_tags(kCells * 2);
  for (std::size_t r = 0; r < kRows; ++r) {
    if (r < 12) {
      q_tags[2 * r] = 0;
      q_tags[(2 * r) + 1] = -1;  // state_sees_no_questions
    } else if (r < 22) {
      q_tags[2 * r] = 0;
      q_tags[(2 * r) + 1] = static_cast<std::int32_t>((r - 12) / 5);  // questions 0, 1
    } else if (r < 34) {
      q_tags[2 * r] = 1;
      q_tags[(2 * r) + 1] = -2;  // state_sees_all_questions / own_question
    } else if (r < 42) {
      q_tags[2 * r] = 1;
      q_tags[(2 * r) + 1] = static_cast<std::int32_t>((r - 34) / 4);
    } else {
      q_tags[2 * r] = -1;
      q_tags[(2 * r) + 1] = -1;
    }
  }
  for (std::size_t c = 0; c < kCells; ++c) {
    if (c < 42) {
      c_tags[2 * c] = q_tags[2 * c];
      c_tags[(2 * c) + 1] = q_tags[(2 * c) + 1];
    } else {
      c_tags[2 * c] = -1;
      c_tags[(2 * c) + 1] = -1;
    }
  }

  DeviceBuf<std::int32_t> d_q(q_tags.size());
  DeviceBuf<std::int32_t> d_c(c_tags.size());
  DeviceBuf<std::uint16_t> d_m16(kPaddedRows * kCells);
  DeviceBuf<float> d_m32(kPaddedRows * kCells);
  d_q.Upload(q_tags);
  d_c.Upload(c_tags);

  std::vector<std::byte> arena(1ULL << 16U);
  ggml_init_params init{.mem_size = arena.size(), .mem_buffer = arena.data(), .no_alloc = true};
  ggml_context* ctx = ggml_init(init);
  ASSERT_NE(ctx, nullptr);

  ggml_tensor* t_q = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, static_cast<std::int64_t>(kPaddedRows));
  ggml_tensor* t_c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, static_cast<std::int64_t>(kCells));
  t_q->data = d_q.ptr;
  t_c->data = d_c.ptr;
  ggml_tensor* m16 = kg::DecisionMask(ctx, t_q, t_c, static_cast<std::int64_t>(kPaddedRows),
                                      static_cast<std::int64_t>(kCells), GGML_TYPE_F16);
  ggml_tensor* m32 = kg::DecisionMask(ctx, t_q, t_c, static_cast<std::int64_t>(kPaddedRows),
                                      static_cast<std::int64_t>(kCells), GGML_TYPE_F32);
  m16->data = d_m16.ptr;
  m32->data = d_m32.ptr;

  ASSERT_TRUE(kg::RunDecisionMask(*gpu.launch, m16).has_value());
  ASSERT_TRUE(kg::RunDecisionMask(*gpu.launch, m32).has_value());
  gpu.Sync();

  const auto h16 = d_m16.Download();
  const auto h32 = d_m32.Download();
  for (std::size_t r = 0; r < kPaddedRows; ++r) {
    for (std::size_t c = 0; c < kCells; ++c) {
      const bool vis = r < kRows && DecisionVisible(q_tags[2 * r], q_tags[(2 * r) + 1],
                                                    c_tags[2 * c], c_tags[(2 * c) + 1]);
      const std::size_t idx = (r * kCells) + c;
      EXPECT_EQ(h16[idx], vis ? std::uint16_t{0x0000U} : std::uint16_t{0xFC00U})
          << "F16 mismatch at r=" << r << " c=" << c;
      EXPECT_EQ(h32[idx], vis ? 0.0f : -std::numeric_limits<float>::infinity())
          << "F32 mismatch at r=" << r << " c=" << c;
    }
  }
  ggml_free(ctx);
}

TEST(DecisionMaskGpuTest, Fa2AnalyticalMatchesMaterializedAndCpu) {
  auto& gpu = GpuCtx::Get();
  constexpr std::size_t kD = 128;
  constexpr std::size_t kHeads = 8;
  constexpr std::size_t kKvHeads = 2;
  constexpr float kScale = 1.0f / 11.3137085f;  // 1 / sqrt(128)
  ASSERT_TRUE(fa2::Prepare(static_cast<int>(kD), gpu.cc));

  struct Case {
    const char* name;
    std::size_t rows;
    std::size_t cells;
    int mode;  // 0: no_questions cold, 1: no_questions warm, 2: own_question packed, 3: all_q
  };
  const Case cases[] = {
      {"no_questions_cold_boundary", 193, 256, 0},
      {"no_questions_warm_hit", 37, 2048, 1},
      {"own_question_packed", 160, 256, 2},
      {"all_questions_mixed_tiles", 210, 512, 3},
  };

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    std::vector<float> q(tc.rows * kHeads * kD);
    std::vector<std::uint16_t> k_h(tc.cells * kKvHeads * kD);
    std::vector<std::uint16_t> v_h(tc.cells * kKvHeads * kD);
    for (float& x : q) x = dist(rng);
    for (auto& x : k_h) x = std::bit_cast<std::uint16_t>(__float2half(dist(rng)));
    for (auto& x : v_h) x = std::bit_cast<std::uint16_t>(__float2half(dist(rng)));

    std::vector<std::int32_t> q_tags(tc.rows * 2, -1);
    std::vector<std::int32_t> c_tags(tc.cells * 2, -1);
    if (tc.mode == 0) {
      for (std::size_t i = 0; i < 100; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = -1;
      }
      for (std::size_t i = 100; i < 145; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = 0;
      }
      for (std::size_t i = 145; i < tc.rows; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = 1;
      }
      for (std::size_t i = 0; i < tc.rows; ++i) {
        c_tags[2 * i] = q_tags[2 * i];
        c_tags[(2 * i) + 1] = q_tags[(2 * i) + 1];
      }
    } else if (tc.mode == 1) {
      for (std::size_t c = 0; c < 1800; ++c) {
        c_tags[2 * c] = 0;
        c_tags[(2 * c) + 1] = -1;
      }
      for (std::size_t r = 0; r < tc.rows; ++r) {
        const std::int32_t qid = r < 19 ? 0 : 1;
        q_tags[2 * r] = 0;
        q_tags[(2 * r) + 1] = qid;
        c_tags[2 * (1800 + r)] = 0;
        c_tags[(2 * (1800 + r)) + 1] = qid;
      }
    } else if (tc.mode == 2) {
      for (std::size_t i = 0; i < 80; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = -2;
      }
      for (std::size_t i = 80; i < 160; ++i) {
        q_tags[2 * i] = 1;
        q_tags[(2 * i) + 1] = -2;
      }
      for (std::size_t i = 0; i < tc.rows; ++i) {
        c_tags[2 * i] = q_tags[2 * i];
        c_tags[(2 * i) + 1] = q_tags[(2 * i) + 1];
      }
    } else {
      for (std::size_t i = 0; i < 60; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = -2;
      }
      for (std::size_t i = 60; i < 85; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = 0;
      }
      for (std::size_t i = 85; i < 110; ++i) {
        q_tags[2 * i] = 0;
        q_tags[(2 * i) + 1] = 1;
      }
      for (std::size_t i = 110; i < 165; ++i) {
        q_tags[2 * i] = 1;
        q_tags[(2 * i) + 1] = -2;
      }
      for (std::size_t i = 165; i < 190; ++i) {
        q_tags[2 * i] = 1;
        q_tags[(2 * i) + 1] = 0;
      }
      for (std::size_t i = 190; i < tc.rows; ++i) {
        q_tags[2 * i] = 1;
        q_tags[(2 * i) + 1] = 1;
      }
      for (std::size_t i = 0; i < tc.rows; ++i) {
        c_tags[2 * i] = q_tags[2 * i];
        c_tags[(2 * i) + 1] = q_tags[(2 * i) + 1];
      }
    }

    DeviceBuf<float> d_q(q.size());
    DeviceBuf<std::uint16_t> d_k(k_h.size());
    DeviceBuf<std::uint16_t> d_v(v_h.size());
    DeviceBuf<std::int32_t> d_qtags(q_tags.size());
    DeviceBuf<std::int32_t> d_ctags(c_tags.size());
    DeviceBuf<std::uint16_t> d_mask(tc.rows * tc.cells);
    DeviceBuf<float> d_o_ana(q.size());
    DeviceBuf<float> d_o_mat(q.size());
    d_q.Upload(q);
    d_k.Upload(k_h);
    d_v.Upload(v_h);
    d_qtags.Upload(q_tags);
    d_ctags.Upload(c_tags);

    const fa2::Tile tile =
        fa2::TileFor(static_cast<int>(kD), gpu.cc, gpu.sms, static_cast<int>(tc.rows),
                     static_cast<int>(kHeads), true);
    ASSERT_GT(tile.block_m, 0);
    const std::size_t cls_bytes =
        fa2::TileClassBytes(tile, static_cast<int>(tc.rows), static_cast<int>(tc.cells), 1);
    DeviceBuf<std::uint32_t> d_cls_ana((cls_bytes + 3U) / 4U);
    DeviceBuf<std::uint32_t> d_cls_mat((cls_bytes + 3U) / 4U);

    std::vector<std::byte> arena(1ULL << 16U);
    ggml_init_params init{.mem_size = arena.size(), .mem_buffer = arena.data(), .no_alloc = true};
    ggml_context* ctx = ggml_init(init);
    ggml_tensor* t_q =
        ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, static_cast<std::int64_t>(tc.rows));
    ggml_tensor* t_c =
        ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, static_cast<std::int64_t>(tc.cells));
    t_q->data = d_qtags.ptr;
    t_c->data = d_ctags.ptr;
    ggml_tensor* m16 = kg::DecisionMask(ctx, t_q, t_c, static_cast<std::int64_t>(tc.rows),
                                        static_cast<std::int64_t>(tc.cells), GGML_TYPE_F16);
    m16->data = d_mask.ptr;
    ASSERT_TRUE(kg::RunDecisionMask(*gpu.launch, m16).has_value());
    gpu.Sync();
    ggml_free(ctx);

    fa2::Args common{};
    common.q = d_q.ptr;
    common.k = d_k.ptr;
    common.v = d_v.ptr;
    common.q_head = static_cast<std::int64_t>(kD);
    common.q_row = static_cast<std::int64_t>(kHeads * kD);
    common.k_head = static_cast<std::int64_t>(kD);
    common.k_row = static_cast<std::int64_t>(kKvHeads * kD);
    common.v_head = static_cast<std::int64_t>(kD);
    common.v_row = static_cast<std::int64_t>(kKvHeads * kD);
    common.o_head = static_cast<std::int64_t>(kD);
    common.o_row = static_cast<std::int64_t>(kHeads * kD);
    common.rows = static_cast<int>(tc.rows);
    common.cells = static_cast<int>(tc.cells);
    common.heads = static_cast<int>(kHeads);
    common.kv_heads = static_cast<int>(kKvHeads);
    common.scale = kScale;

    fa2::Args a_ana = common;
    a_ana.o = d_o_ana.ptr;
    a_ana.classes = d_cls_ana.ptr;
    a_ana.analytical_mask.kind = fa2::AnalyticalMaskKind::kDecision;
    a_ana.analytical_mask.q_tags = d_qtags.ptr;
    a_ana.analytical_mask.cell_tags = d_ctags.ptr;
    a_ana.analytical_mask.rows = static_cast<int>(tc.rows);
    ASSERT_TRUE(fa2::Launch(a_ana, static_cast<int>(kD), gpu.cc, gpu.sms, gpu.stream));

    fa2::Args a_mat = common;
    a_mat.o = d_o_mat.ptr;
    a_mat.mask = d_mask.ptr;
    a_mat.mask_row = static_cast<std::int64_t>(tc.cells);
    a_mat.classes = d_cls_mat.ptr;
    ASSERT_TRUE(fa2::Launch(a_mat, static_cast<int>(kD), gpu.cc, gpu.sms, gpu.stream));

    ASSERT_EQ(cudaStreamSynchronize(gpu.stream), cudaSuccess);

    const auto o_ana = d_o_ana.Download();
    const auto o_mat = d_o_mat.Download();
    const auto o_cpu = CpuDecisionAttention(q, k_h, v_h, q_tags, c_tags, tc.rows, tc.cells, kHeads,
                                            kKvHeads, kD, kScale);

    float max_ana_vs_mat = 0.0f;
    float max_ana_vs_cpu = 0.0f;
    for (std::size_t i = 0; i < o_cpu.size(); ++i) {
      ASSERT_TRUE(std::isfinite(o_ana[i])) << "non-finite o_ana at index " << i;
      ASSERT_TRUE(std::isfinite(o_mat[i])) << "non-finite o_mat at index " << i;
      ASSERT_TRUE(std::isfinite(o_cpu[i])) << "non-finite o_cpu at index " << i;
      max_ana_vs_mat = std::max(max_ana_vs_mat, std::abs(o_ana[i] - o_mat[i]));
      max_ana_vs_cpu = std::max(max_ana_vs_cpu, std::abs(o_ana[i] - o_cpu[i]));
    }
    EXPECT_EQ(max_ana_vs_mat, 0.0f) << "analytical vs materialized FA2 must match bit-for-bit";
    EXPECT_LT(max_ana_vs_cpu, 2e-3f) << "analytical FA2 vs CPU reference";
  }
}

TEST(DecisionMaskGpuTest, Llama4QueryScaleMatchesCpuAcross16kBoundary) {
  auto& gpu = GpuCtx::Get();
  const std::vector<std::int32_t> pos{0, 100, 16383, 16384, 19234, 32767, 32768, 65536};
  constexpr std::size_t kD = 128;
  constexpr std::size_t kHeads = 4;
  constexpr float kBeta = 0.1f;
  constexpr std::uint32_t kOrigCtx = 16384;
  const std::size_t rows = pos.size();

  std::vector<float> q(rows * kHeads * kD);
  for (std::size_t i = 0; i < q.size(); ++i) {
    q[i] = static_cast<float>(static_cast<int>(i % 97U) - 48) * 0.0625f;
  }

  DeviceBuf<float> d_q(q.size());
  DeviceBuf<std::int32_t> d_pos(pos.size());
  DeviceBuf<float> d_out(q.size());
  d_q.Upload(q);
  d_pos.Upload(pos);

  std::vector<std::byte> arena(1ULL << 16U);
  ggml_init_params init{.mem_size = arena.size(), .mem_buffer = arena.data(), .no_alloc = true};
  ggml_context* ctx = ggml_init(init);
  ggml_tensor* t_q =
      ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                         static_cast<std::int64_t>(kHeads), static_cast<std::int64_t>(rows));
  ggml_tensor* t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<std::int64_t>(rows));
  t_q->data = d_q.ptr;
  t_pos->data = d_pos.ptr;
  ggml_tensor* out = kg::Llama4QueryScale(ctx, t_q, t_pos, kBeta, kOrigCtx);
  out->data = d_out.ptr;
  ASSERT_TRUE(kg::RunLlama4QueryScale(*gpu.launch, out).has_value());
  gpu.Sync();

  const auto got = d_out.Download();
  for (std::size_t r = 0; r < rows; ++r) {
    const float scale = static_cast<float>(Llama4ScaleCpu(pos[r], kBeta, kOrigCtx));
    for (std::size_t i = 0; i < kHeads * kD; ++i) {
      const std::size_t idx = (r * kHeads * kD) + i;
      EXPECT_NEAR(got[idx], q[idx] * scale, 1e-6f) << "row=" << r << " pos=" << pos[r];
    }
  }
  ggml_free(ctx);
}

TEST(DecisionMaskGpuTest, FusedRopeLlama4QueryScaleMatchesCpuF32AndF16) {
  auto& gpu = GpuCtx::Get();
  const std::vector<std::int32_t> pos{0, 100, 16383, 16384, 19234, 32767, 32768, 65536};
  constexpr std::size_t kD = 128;
  constexpr std::size_t kHeads = 4;
  constexpr float kBeta = 0.1f;
  constexpr std::int32_t kOrigCtx = 16384;
  const std::size_t rows = pos.size();

  std::vector<float> x(rows * kHeads * kD);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>(static_cast<int>(i % 97U) - 48) * 0.03125f;
  }

  DeviceBuf<float> d_x(x.size());
  DeviceBuf<std::int32_t> d_pos(pos.size());
  DeviceBuf<float> d_out_f32(x.size());
  DeviceBuf<float> d_out_f16_raw(x.size());
  d_x.Upload(x);
  d_pos.Upload(pos);

  std::vector<std::byte> arena(1ULL << 16U);
  ggml_init_params init{.mem_size = arena.size(), .mem_buffer = arena.data(), .no_alloc = true};
  ggml_context* ctx = ggml_init(init);
  ggml_tensor* t_x =
      ggml_new_tensor_3d(ctx, GGML_TYPE_F32, static_cast<std::int64_t>(kD),
                         static_cast<std::int64_t>(kHeads), static_cast<std::int64_t>(rows));
  ggml_tensor* t_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<std::int64_t>(rows));
  t_x->data = d_x.ptr;
  t_pos->data = d_pos.ptr;

  ggml_tensor* rope_f32 = ggml_rope_ext(ctx, t_x, t_pos, nullptr, static_cast<int>(kD),
                                        GGML_ROPE_TYPE_NEOX, kOrigCtx, 1000000.0f, 1.0f, 0.0f,
                                        1.0f, 32.0f, 1.0f);
  std::memcpy(&rope_f32->op_params[13], &kBeta, sizeof(float));
  rope_f32->op_params[14] = kOrigCtx;
  rope_f32->data = d_out_f32.ptr;
  ASSERT_TRUE(kg::RopeExt(*gpu.launch, rope_f32).has_value());

  // Compare against the exact CPU formula (matching ScaledRopeKernel's non-fast-math
  // powf/cosf/sinf; ggml_cuda_op_rope uses -use_fast_math __sinf/__cosf).
  std::vector<float> expected_f32(x.size(), 0.0f);
  constexpr int kHalf = static_cast<int>(kD / 2);
  for (std::size_t r = 0; r < rows; ++r) {
    const float pf = static_cast<float>(pos[r]);
    const float scale = static_cast<float>(Llama4ScaleCpu(pos[r], kBeta, kOrigCtx));
    for (std::size_t h = 0; h < kHeads; ++h) {
      for (int pr = 0; pr < kHalf; ++pr) {
        const float base_theta = std::pow(1000000.0f, (2.0f * static_cast<float>(pr)) /
                                                          static_cast<float>(kD));
        const float freq = 1.0f / base_theta;
        const float theta = pf * freq;
        const float c_val = std::cos(theta);
        const float s_val = std::sin(theta);
        const std::size_t idx0 = ((r * kHeads) + h) * kD + static_cast<std::size_t>(pr);
        const std::size_t idx1 = idx0 + static_cast<std::size_t>(kHalf);
        const float x0 = x[idx0];
        const float x1 = x[idx1];
        expected_f32[idx0] = (x0 * c_val - x1 * s_val) * scale;
        expected_f32[idx1] = (x0 * s_val + x1 * c_val) * scale;
      }
    }
  }

  ggml_tensor* rope_f16 = ggml_rope_ext(ctx, t_x, t_pos, nullptr, static_cast<int>(kD),
                                        GGML_ROPE_TYPE_NEOX, kOrigCtx, 1000000.0f, 1.0f, 0.0f,
                                        1.0f, 32.0f, 1.0f);
  std::memcpy(&rope_f16->op_params[13], &kBeta, sizeof(float));
  rope_f16->op_params[14] = kOrigCtx;
  rope_f16->data = d_out_f16_raw.ptr;
  ASSERT_TRUE(kg::RopeScaledF16(*gpu.launch, rope_f16).has_value());
  gpu.Sync();

  const auto got_f32 = d_out_f32.Download();
  const auto got_f16_words = d_out_f16_raw.Download();
  const auto* got_f16 = reinterpret_cast<const ggml_fp16_t*>(got_f16_words.data());
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t h = 0; h < kHeads; ++h) {
      for (std::size_t d = 0; d < kD; ++d) {
        const std::size_t idx = ((r * kHeads) + h) * kD + d;
        const float expected = expected_f32[idx];
        // Allow small libdevice-vs-libm powf/trig drift scaled by position (<= 2.5e-4 at pos=65536).
        EXPECT_NEAR(got_f32[idx], expected, 2.5e-4f) << "r=" << r << " pos=" << pos[r];
        EXPECT_NEAR(ggml_fp16_to_fp32(got_f16[idx]), expected, 2e-3f)
            << "f16 r=" << r << " pos=" << pos[r];
      }
    }
  }
  ggml_free(ctx);
}

}  // namespace
}  // namespace llmp
