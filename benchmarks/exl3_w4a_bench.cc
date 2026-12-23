// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Wave 4A isolated CUDA microbenchmark on GB10 / discrete NVIDIA GPUs for:
// 1. exl3_moe_coop 2.5-bpw mul1 decode MoE (GLM-5.3-Flash: Hi=4096, I=2048,
//    experts=288, topk=8, kSwiGluClamp=10.0F) across T = 1, 2, 4, 8, 16;
// 2. Gemv128Pdl vs Tensor-Core exl3_gemm / exl3_mgemm M = 1..32 crossover on
//    GLM-5.3 dense shapes (5-bpw & 6-bpw);
// 3. PromptMoE (MoeFused with heavy_rows=0) 2.5-bpw mul1 at M = 4096, 8192;
// 4. reconstruct_had<5> on GLM-5.3 dense shapes.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <memory>
#include <numeric>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "execution/registry.h"
#include "kernels/decode/tfq6_moe.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/validate.h"
#include "llmp_exl3_kernels.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {

namespace ex = llmp::kernels::exl3;
namespace pr = llmp::providers;

void Require(bool ok, std::string_view what) {
  if (!ok) {
    std::println(stderr, "failed: {}", what);
    std::_Exit(1);
  }
}

void Cuda(cudaError_t err) { Require(err == cudaSuccess, cudaGetErrorString(err)); }

void CheckResult(const std::expected<void, ex::KernelFailure>& res, std::string_view what) {
  if (!res) {
    std::println(stderr, "failed {}: {}", what, res.error().detail);
    std::_Exit(1);
  }
}

class Buffer {
 public:
  explicit Buffer(std::size_t bytes) : bytes_(bytes) {
    if (bytes_ > 0) Cuda(cudaMalloc(&ptr_, bytes_));
  }
  template <typename T>
  explicit Buffer(const std::vector<T>& values) : Buffer(values.size() * sizeof(T)) {
    if (bytes_ > 0) {
      Cuda(cudaMemcpy(ptr_, values.data(), bytes_, cudaMemcpyHostToDevice));
      Cuda(cudaStreamSynchronize(nullptr));
    }
  }
  ~Buffer() {
    if (ptr_ != nullptr) cudaFree(ptr_);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) = delete;
  Buffer& operator=(Buffer&&) = delete;

  std::uint64_t address() const { return reinterpret_cast<std::uint64_t>(ptr_); }
  void* ptr() const { return ptr_; }
  void ZeroAsync(cudaStream_t stream) const {
    if (bytes_ > 0) Cuda(cudaMemsetAsync(ptr_, 0, bytes_, stream));
  }
  std::vector<float> ReadF32(std::size_t count) const {
    std::vector<float> out(count);
    Cuda(cudaMemcpy(out.data(), ptr_, count * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
  }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

std::uint64_t Align256(std::uint64_t bytes) { return (bytes + 255ULL) & ~255ULL; }

void* DevicePtr(std::uint64_t address) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr): device address offset.
  return reinterpret_cast<void*>(address);
}

template <typename T>
void* KernelArg(T& value) {
  return static_cast<void*>(&value);
}

std::vector<std::uint16_t> Halves(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint16_t> values(count);
  for (auto& value : values) {
    seed = (seed * 1664525U) + 1013904223U;
    value = static_cast<std::uint16_t>(0x3400U | (seed & 0x83ffU));
  }
  return values;
}

std::vector<std::uint32_t> PackedWords(std::size_t words_count, std::uint32_t seed) {
  std::vector<std::uint32_t> words(words_count);
  for (auto& word : words) {
    seed = (seed * 1664525U) + 1013904223U;
    word = seed;
  }
  return words;
}

double RelativeRms(std::span<const float> a, std::span<const float> b) {
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    const auto r = static_cast<double>(b[i]);
    diff_sq += d * d;
    ref_sq += r * r;
  }
  return ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
}

std::vector<float> ReadOutputAsF32(const Buffer& buf, ex::Output out_type, std::size_t count) {
  if (out_type == ex::Output::kF32) return buf.ReadF32(count);
  std::vector<std::uint16_t> raw(count);
  Cuda(cudaMemcpy(raw.data(), buf.ptr(), count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t h = raw[i];
    const std::uint32_t sign = (h & 0x8000U) << 16U;
    const std::uint32_t exp = (h >> 10U) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    std::uint32_t bits = 0;
    if (exp == 0) {
      if (mant != 0) {
        std::uint32_t m = mant;
        std::uint32_t e = 127U - 14U;
        while ((m & 0x400U) == 0U) {
          m <<= 1U;
          --e;
        }
        bits = sign | (e << 23U) | ((m & 0x3FFU) << 13U);
      } else {
        bits = sign;
      }
    } else if (exp == 31U) {
      bits = sign | 0x7F800000U | (mant << 13U);
    } else {
      bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
    std::memcpy(&out[i], &bits, sizeof(float));
  }
  return out;
}

template <typename Fn>
std::array<double, 3> TimeKernelUs(cudaStream_t stream, int warmup, int batches, int repeats,
                                   Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn(i);
  Cuda(cudaStreamSynchronize(stream));
  cudaEvent_t start = nullptr;
  cudaEvent_t end = nullptr;
  Cuda(cudaEventCreate(&start));
  Cuda(cudaEventCreate(&end));
  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(batches));
  int iter = 0;
  for (int b = 0; b < batches; ++b) {
    Cuda(cudaEventRecord(start, stream));
    for (int r = 0; r < repeats; ++r) {
      fn(iter++);
    }
    Cuda(cudaEventRecord(end, stream));
    Cuda(cudaEventSynchronize(end));
    float ms = 0.0F;
    Cuda(cudaEventElapsedTime(&ms, start, end));
    times.push_back(1000.0 * static_cast<double>(ms) / static_cast<double>(repeats));
  }
  Cuda(cudaEventDestroy(start));
  Cuda(cudaEventDestroy(end));
  std::ranges::sort(times);
  return {times[times.size() / 2], times.front(), times.back()};
}

void Finish(pr::DeviceExecution& execution, pr::StreamId stream) {
  const auto fence = execution.Record(stream);
  Require(fence.has_value(), "record fence");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  for (;;) {
    const auto state = execution.Query(*fence);
    Require(state.has_value(), "query fence");
    if (*state == pr::FenceState::kComplete) break;
    Require(*state == pr::FenceState::kPending && std::chrono::steady_clock::now() < deadline,
            "complete fence");
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  Require(execution.Release(*fence).has_value(), "release fence");
}

struct MoeWeightPool {
  static constexpr int kExperts = 288;
  static constexpr int kUsed = 8;
  static constexpr int kWidth = 4096;
  static constexpr int kHidden = 2048;
  static constexpr int kBits = 2;
  static constexpr bool kHalfBit = true;
  static constexpr llmp::format::Codebook kCodebook = llmp::format::Codebook::kMul1;
  static constexpr int kActClamp = 6;
  static constexpr float kActLimit = 10.0F;

  std::array<std::unique_ptr<Buffer>, 3> trellis;
  std::array<std::unique_ptr<Buffer>, 3> suh;
  std::array<std::unique_ptr<Buffer>, 3> svh;
  std::array<std::uint64_t, 3> trellis_pitch{};
  std::array<std::uint64_t, 3> suh_pitch{};
  std::array<std::uint64_t, 3> svh_pitch{};
  std::uint64_t bytes_per_expert = 0;

  MoeWeightPool() {
    for (std::size_t j = 0; j < 3; ++j) {
      const bool down = (j == 2);
      const ex::Weights w{.k = down ? kHidden : kWidth,
                          .n = down ? kWidth : kHidden,
                          .bits = kBits,
                          .codebook = kCodebook,
                          .half_bit = kHalfBit};
      const std::uint64_t t_bytes = ex::TrellisBytes(w);
      const std::uint64_t suh_bytes = static_cast<std::uint64_t>(w.k) * 2ULL;
      const std::uint64_t svh_bytes = static_cast<std::uint64_t>(w.n) * 2ULL;
      trellis_pitch[j] = Align256(t_bytes);
      suh_pitch[j] = Align256(suh_bytes);
      svh_pitch[j] = Align256(svh_bytes);
      bytes_per_expert += t_bytes + suh_bytes + svh_bytes;

      const auto t_total_words = static_cast<std::size_t>(static_cast<std::uint64_t>(kExperts) *
                                                          trellis_pitch[j] / sizeof(std::uint32_t));
      const auto suh_total_halves = static_cast<std::size_t>(static_cast<std::uint64_t>(kExperts) *
                                                             suh_pitch[j] / sizeof(std::uint16_t));
      const auto svh_total_halves = static_cast<std::size_t>(static_cast<std::uint64_t>(kExperts) *
                                                             svh_pitch[j] / sizeof(std::uint16_t));

      const auto ju = static_cast<std::uint32_t>(j);
      trellis[j] = std::make_unique<Buffer>(PackedWords(t_total_words, 1009U + (ju * 97U)));
      suh[j] = std::make_unique<Buffer>(Halves(suh_total_halves, 3001U + (ju * 31U)));
      svh[j] = std::make_unique<Buffer>(Halves(svh_total_halves, 5003U + (ju * 53U)));
    }
  }
};

// Quantile sample of the 40 x 384 expert rate histograms in the E6 store.
// Rotate 24 disjoint top-6 sets per timing batch. Count packed codes, signs
// and TFQ6 block scales once per selected projection.
void RunMixedDecode(cudaStream_t stream, ex::LaunchContext& launch, bool tf, unsigned batch) {
  namespace dq = llmp::kernels::decode;
  constexpr unsigned w = 5120, f = 2304, n = 144, k = 6;
  constexpr auto cap = ex::kMoeCoopMaxSlots;
  const Buffer arena(1024ULL << 20U);
  const Buffer scratch(32ULL << 20U);
  Cuda(cudaMemsetAsync(arena.ptr(), 0x35, 1024ULL << 20U, stream));
  scratch.ZeroAsync(stream);
  std::uint64_t bytes = 0;
  auto take = [&](unsigned size) {
    auto addr = arena.address() + bytes;
    bytes += size;
    return addr;
  };
  std::vector<dq::Tfq6ExpertDesc> desc(n);
  std::vector<std::uint64_t> tables(9 * n);
  std::vector<std::uint8_t> rates(3 * n);
  std::vector<std::int32_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  for (unsigned j = 0; j < 3; ++j) {
    for (unsigned i = 0; i < n; ++i) {
      unsigned q = ((i * 61 + j * (tf ? 37 : 0)) % n) * 15360 / n + 53;
      const unsigned r =
          tf ? (j == 2 ? 1 + (q >= 6024) + (q >= 8821) + (q >= 12143) + (q >= 14164) +
                             (q >= 14964) + (q >= 15206) + (q >= 15265) + (q >= 15290)
                       : 1 + (q >= 8240) + (q >= 11693) + (q >= 14168) + (q >= 15025) +
                             (q >= 15242) + (q >= 15305) + (q >= 15330) + (q >= 15340))
             : (j == 2 ? 2 + (q >= 2432) + (q >= 9563) + (q >= 12603)
                       : 2 + (q >= 3384) + (q >= 13199) + (q >= 14898));
      unsigned rows = j == 2 ? w : f, cols = j == 2 ? f : w;
      auto code = take(w * f * r / 16), su = take(cols * 2), sv = take(rows * 2);
      if (tf) {
        auto& mat = j == 0 ? desc[i].gate : j == 1 ? desc[i].up : desc[i].down;
        mat = {reinterpret_cast<const std::uint32_t*>(code),
               reinterpret_cast<const std::uint16_t*>(take(w * f / 8192)),
               reinterpret_cast<const std::uint16_t*>(su),
               reinterpret_cast<const std::uint16_t*>(sv),
               rows,
               cols,
               r};
      } else {
        rates[j * n + i] = static_cast<std::uint8_t>(r);
        tables[3 * j * n + i] = code;
        tables[(3 * j + 1) * n + i] = su;
        tables[(3 * j + 2) * n + i] = sv;
      }
    }
  }
  Require(bytes <= (1024ULL << 20U), "weight arena");
  const Buffer tbl(tables), rs(rates), ds(desc), sel(ids),
      weights(std::vector<float>(k * batch, 1.0F / k)), input(std::vector<float>(w * batch, 0.01F));
  ex::MoeCoopMixedOperands o{};
  o.max_k2_gu = o.max_k2_d = 5;
  for (unsigned j = 0; j < 3; ++j) {
    o.trellis_ptrs[j] = tbl.address() + 3 * j * n * 8;
    o.suh_ptrs[j] = o.trellis_ptrs[j] + n * 8;
    o.svh_ptrs[j] = o.suh_ptrs[j] + n * 8;
    o.expert_k2[j] = rs.address() + j * n;
    o.expert_k2_host[j] = {rates.data() + j * n, n};
  }
  o.width = w;
  o.hidden = f;
  o.experts = n;
  o.tokens = static_cast<int>(batch);
  o.used = k;
  o.slots_max = cap;
  o.x = input.address();
  o.x_is_f32 = true;
  o.weights = weights.address();
  o.y = scratch.address();
  o.had_g = o.y + (1 << 20);
  o.had_u = o.had_g + (3 << 20);
  o.gu_g = o.had_u + (3 << 20);
  o.gu_u = o.gu_g + (3 << 20);
  o.act_out = o.gu_u + (3 << 20);
  o.d_out = o.act_out + (3 << 20);
  o.ctr = o.d_out + (6 << 20);
  o.ctr_bytes = 1 << 20;
  if (!tf) CheckResult(ex::LaunchContext::PrepareMoeCoopMixed(w), "mixed prepare");
  auto stats = TimeKernelUs(stream, 24, 9, 48, [&](int iter) {
    o.ids = sel.address() + (static_cast<unsigned>(iter) * batch % 24) * k * 4;
    if (tf) {
      Require(
          dq::LaunchTfq6MoeForward(
              0, static_cast<const dq::Tfq6ExpertDesc*>(ds.ptr()), n,
              static_cast<const float*>(input.ptr()), reinterpret_cast<const std::int32_t*>(o.ids),
              static_cast<const float*>(weights.ptr()), reinterpret_cast<float*>(o.gu_g),
              reinterpret_cast<float*>(o.d_out), static_cast<float*>(scratch.ptr()), batch, k, w, f,
              dq::Tfq6MoeActMode::kSwigluClamp, 10, 0, dq::Tfq6KernelMode::kA8Dp4a, stream,
              DevicePtr(o.ctr)) == 0,
          "TFQ6 decode");
    } else
      CheckResult(launch.MoeCoopMixed(o), "mixed decode");
  });
  std::println("{} C{} rotation={} bytes us={:.2f} [{:.2f},{:.2f}] GB/s={:.2f}",
               tf ? "TFQ6" : "EXL3", batch, bytes, stats[0], stats[1], stats[2],
               static_cast<double>(bytes) * batch / (24000 * stats[0]));
}

void RunMoeCoopBench(pr::DeviceExecution& execution, pr::StreamId stream_id, cudaStream_t native,
                     ex::LaunchContext& launch, const MoeWeightPool& pool) {
  std::println("\n=== Target 1: exl3_moe_coop 2.5-bpw (Hi=4096, I=2048, E=288, topk=8) ===");
  std::println("per_expert_bytes={} ({:.3f} MiB)", pool.bytes_per_expert,
               static_cast<double>(pool.bytes_per_expert) / (1024.0 * 1024.0));
  std::println(
      "mode,tokens,slots,uniq_experts,us_med,us_min,us_max,42x_ms_med,slot_GBps,uniq_GBps");

  constexpr int kLayers = 42;
  constexpr int kMaxIdsBufs = 16;
  constexpr int kMaxTokens = 16;
  const int rows = ex::kMoeCoopMaxSlots;

  const auto w = static_cast<std::uint64_t>(MoeWeightPool::kWidth);
  const auto f = static_cast<std::uint64_t>(MoeWeightPool::kHidden);
  const auto e = static_cast<std::uint64_t>(MoeWeightPool::kExperts);
  const auto slots_cap = static_cast<std::uint64_t>(rows);

  std::uint64_t at = 0;
  const auto take = [&](std::uint64_t bytes) {
    const std::uint64_t off = at;
    at += Align256(bytes);
    return off;
  };
  const std::uint64_t off_tables = take(9ULL * e * 8ULL);
  const std::uint64_t off_sel = take(slots_cap * 4ULL);
  const std::uint64_t off_rw = take(slots_cap * 4ULL);
  const std::uint64_t off_had_g = take(slots_cap * w * 2ULL);
  const std::uint64_t off_had_u = take(slots_cap * w * 2ULL);
  const std::uint64_t off_gu_g = take(slots_cap * f * 4ULL);
  const std::uint64_t off_gu_u = take(slots_cap * f * 4ULL);
  const std::uint64_t off_act_out = take(slots_cap * f * 2ULL);
  const std::uint64_t off_d_out = take(slots_cap * w * 4ULL);
  const int slots_max = rows;
  const std::uint64_t ctr_bytes =
      static_cast<std::uint64_t>(llmp_exl3::MoeCoopCounterInts(
          slots_max, kMaxTokens, MoeWeightPool::kHidden, MoeWeightPool::kWidth)) *
      4ULL;
  const std::uint64_t off_ctr = take(ctr_bytes);
  const Buffer scratch(at);
  scratch.ZeroAsync(native);
  Cuda(cudaStreamSynchronize(native));

  const Buffer x(Halves(static_cast<std::size_t>(kMaxTokens) * MoeWeightPool::kWidth, 4242U));
  const Buffer y(static_cast<std::size_t>(kMaxTokens) * MoeWeightPool::kWidth * sizeof(float));

  for (const int tokens : {1, 2, 4, 8, 16}) {
    const int slots = tokens * MoeWeightPool::kUsed;
    std::vector<float> rw_host(static_cast<std::size_t>(slots), 0.125F);
    const Buffer rw_buf(rw_host);

    for (const bool realistic_collision : {false, true}) {
      std::vector<std::unique_ptr<Buffer>> ids_bufs;
      std::vector<int> uniq_counts;
      ids_bufs.reserve(kMaxIdsBufs);
      for (int b = 0; b < kMaxIdsBufs; ++b) {
        std::vector<std::int32_t> ids(static_cast<std::size_t>(slots));
        std::unordered_set<std::int32_t> uniq;
        for (int t = 0; t < tokens; ++t) {
          std::unordered_set<std::int32_t> tok_seen;
          for (int k = 0; k < MoeWeightPool::kUsed; ++k) {
            std::int32_t eid = 0;
            if (!realistic_collision) {
              eid = ((b * slots) + (t * MoeWeightPool::kUsed) + k) % MoeWeightPool::kExperts;
            } else {
              std::uint32_t h = (static_cast<std::uint32_t>(t) * 2654435761U) ^
                                (static_cast<std::uint32_t>(k) * 2246822519U) ^
                                (static_cast<std::uint32_t>(b) * 3266489917U);
              h ^= h >> 16U;
              h *= 0x7FEB352DU;
              h ^= h >> 15U;
              eid = static_cast<std::int32_t>(h %
                                              static_cast<std::uint32_t>(MoeWeightPool::kExperts));
              while (!tok_seen.insert(eid).second) {
                eid = (eid + 1) % MoeWeightPool::kExperts;
              }
            }
            ids[(static_cast<std::size_t>(t) * static_cast<std::size_t>(MoeWeightPool::kUsed)) +
                static_cast<std::size_t>(k)] = eid;
            uniq.insert(eid);
          }
        }
        uniq_counts.push_back(static_cast<int>(uniq.size()));
        ids_bufs.push_back(std::make_unique<Buffer>(ids));
      }

      const double avg_uniq =
          static_cast<double>(std::accumulate(uniq_counts.begin(), uniq_counts.end(), 0)) /
          static_cast<double>(uniq_counts.size());

      auto make_op = [&](int idx) {
        ex::MoeCoopOperands o{};
        for (std::size_t j = 0; j < 3; ++j) {
          o.trellis[j] = pool.trellis[j]->address();
          o.suh[j] = pool.suh[j]->address();
          o.svh[j] = pool.svh[j]->address();
          o.trellis_pitch[j] = pool.trellis_pitch[j];
          o.suh_pitch[j] = pool.suh_pitch[j];
          o.svh_pitch[j] = pool.svh_pitch[j];
        }
        o.experts = MoeWeightPool::kExperts;
        o.codebook = MoeWeightPool::kCodebook;
        o.bits_gu = MoeWeightPool::kBits;
        o.bits_d = MoeWeightPool::kBits;
        o.half_gu = MoeWeightPool::kHalfBit;
        o.half_d = MoeWeightPool::kHalfBit;
        o.width = MoeWeightPool::kWidth;
        o.hidden = MoeWeightPool::kHidden;
        o.used = MoeWeightPool::kUsed;
        o.tokens = tokens;
        o.act = MoeWeightPool::kActClamp;
        o.act_limit = MoeWeightPool::kActLimit;
        o.x = x.address();
        o.ids = ids_bufs[static_cast<std::size_t>(idx % kMaxIdsBufs)]->address();
        o.ids_stride = static_cast<std::uint64_t>(MoeWeightPool::kUsed) * 4ULL;
        o.weights = rw_buf.address();
        o.weights_stride = static_cast<std::uint64_t>(MoeWeightPool::kUsed) * 4ULL;
        o.y = y.address();
        o.tables = scratch.address() + off_tables;
        o.sel = scratch.address() + off_sel;
        o.rw = scratch.address() + off_rw;
        o.had_g = scratch.address() + off_had_g;
        o.had_u = scratch.address() + off_had_u;
        o.gu_g = scratch.address() + off_gu_g;
        o.gu_u = scratch.address() + off_gu_u;
        o.act_out = scratch.address() + off_act_out;
        o.d_out = scratch.address() + off_d_out;
        o.ctr = scratch.address() + off_ctr;
        o.ctr_bytes = ctr_bytes;
        o.slots_max = rows;
        return o;
      };

      CheckResult(ex::LaunchContext::PrepareMoeCoop(make_op(0)), "PrepareMoeCoop");
      CheckResult(launch.MoeCoop(make_op(0)), "MoeCoop sanity");
      Cuda(cudaStreamSynchronize(native));

      const auto stats = TimeKernelUs(native, 5, 5, 20, [&](int iter) {
        CheckResult(launch.MoeCoop(make_op(iter)), "MoeCoop bench");
      });
      const double slot_bytes =
          static_cast<double>(slots) * static_cast<double>(pool.bytes_per_expert);
      const double uniq_bytes = avg_uniq * static_cast<double>(pool.bytes_per_expert);
      const double slot_gbps = slot_bytes / (stats[0] * 1000.0);
      const double uniq_gbps = uniq_bytes / (stats[0] * 1000.0);
      std::println("{},{},{},{:.1f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}",
                   realistic_collision ? "uniform" : "distinct", tokens, slots, avg_uniq, stats[0],
                   stats[1], stats[2], stats[0] * kLayers / 1000.0, slot_gbps, uniq_gbps);
    }
  }
  (void)execution;
  (void)stream_id;
}

void RunGemvGemmCrossover(cudaStream_t native, const ex::PackedCapacity& cap,
                          std::uint64_t locks_addr) {
  std::println("\n=== Target 2: Gemv128Pdl vs exl3_gemm / exl3_mgemm Crossover (M=1..32) ===");
  std::println(
      "bits,k,n,out,m,pdl1_us,gemm_noRT_us,gemm_RT_us,pdl2_us,mgemm_noRT_us,mgemm_RT_us,"
      "best1_kernel,best2_kernel");

  struct Shape {
    int k;
    int n;
    int bits;
    ex::Output out;
    int copies;
  };
  const std::vector<Shape> shapes = {
      {.k = 4096, .n = 1536, .bits = 5, .out = ex::Output::kF16, .copies = 32},
      {.k = 4096, .n = 2048, .bits = 5, .out = ex::Output::kF16, .copies = 32},
      {.k = 4096, .n = 4096, .bits = 5, .out = ex::Output::kF16, .copies = 16},
      {.k = 4096, .n = 6144, .bits = 5, .out = ex::Output::kF16, .copies = 16},
      {.k = 4096, .n = 8192, .bits = 5, .out = ex::Output::kF16, .copies = 16},
      {.k = 4096, .n = 12288, .bits = 5, .out = ex::Output::kF16, .copies = 8},
      {.k = 4096, .n = 24576, .bits = 5, .out = ex::Output::kF16, .copies = 4},
      {.k = 4096, .n = 6144, .bits = 6, .out = ex::Output::kF16, .copies = 16},
      {.k = 4096, .n = 8192, .bits = 6, .out = ex::Output::kF16, .copies = 16},
      {.k = 4096, .n = 12288, .bits = 6, .out = ex::Output::kF16, .copies = 8},
      {.k = 4096, .n = 154880, .bits = 6, .out = ex::Output::kF32, .copies = 2},
      {.k = 6144, .n = 4096, .bits = 5, .out = ex::Output::kF16, .copies = 16},
      {.k = 8192, .n = 4096, .bits = 5, .out = ex::Output::kF16, .copies = 16},
      {.k = 12288, .n = 4096, .bits = 5, .out = ex::Output::kF16, .copies = 8},
      {.k = 16384, .n = 4096, .bits = 5, .out = ex::Output::kF16, .copies = 8},
      {.k = 4096, .n = 6144, .bits = 8, .out = ex::Output::kF16, .copies = 16},
  };
  const std::vector<int> ms = {1, 2, 4, 6, 8, 9, 10, 12, 16, 17, 20, 24, 32};

  void* locks_ptr = DevicePtr(locks_addr);
  Cuda(cudaMemsetAsync(locks_ptr, 0, ex::kLockBytes, native));
  Cuda(cudaStreamSynchronize(native));

  for (const auto& s : shapes) {
    const ex::Weights proto{
        .k = s.k, .n = s.n, .bits = s.bits, .codebook = llmp::format::Codebook::kMul1};
    const std::uint64_t trellis_bytes = ex::TrellisBytes(proto);
    std::vector<std::unique_ptr<Buffer>> codes;
    codes.reserve(static_cast<std::size_t>(s.copies));
    for (int c = 0; c < s.copies; ++c) {
      codes.push_back(
          std::make_unique<Buffer>(PackedWords(static_cast<std::size_t>(trellis_bytes / 4ULL),
                                               7919U + (static_cast<std::uint32_t>(c) * 131U))));
    }
    const Buffer suh(Halves(static_cast<std::size_t>(s.k), 17U));
    const Buffer svh(Halves(static_cast<std::size_t>(s.n), 41U));

    const int pairs = s.copies / 2;
    std::vector<std::unique_ptr<Buffer>> mgemm_tables;
    for (int p = 0; p < pairs; ++p) {
      ex::Weights w0 = proto;
      w0.trellis = codes[2U * static_cast<std::size_t>(p)]->address();
      w0.suh = suh.address();
      w0.svh = svh.address();
      ex::Weights w1 = proto;
      w1.trellis = codes[(2U * static_cast<std::size_t>(p)) + 1U]->address();
      w1.suh = suh.address();
      w1.svh = svh.address();
      const auto t = ex::MultiGemmTables(w0, w1);
      mgemm_tables.push_back(
          std::make_unique<Buffer>(std::vector<std::uint64_t>(t.begin(), t.end())));
    }

    const int max_m = 32;
    const Buffer x(Halves(static_cast<std::size_t>(max_m) * static_cast<std::size_t>(s.k), 555U));
    const Buffer a_had(2ULL * static_cast<std::size_t>(max_m) * static_cast<std::size_t>(s.k) *
                       2ULL);
    const std::size_t elem_out = (s.out == ex::Output::kF32) ? 4ULL : 2ULL;
    const Buffer y1(static_cast<std::size_t>(max_m) * static_cast<std::size_t>(s.n) * elem_out);
    const Buffer y2(2ULL * static_cast<std::size_t>(max_m) * static_cast<std::size_t>(s.n) *
                    elem_out);

    const int repeats = (s.n >= 150000) ? 10 : 40;
    const int batches = 5;

    for (const int m : ms) {
      const std::size_t m_y1_bytes =
          static_cast<std::size_t>(m) * static_cast<std::size_t>(s.n) * elem_out;
      const auto run_pdl1 = [&](int iter) {
        const int idx = iter % s.copies;
        llmp_exl3::Gemv128PdlArgs args{};
        args.x = x.ptr();
        args.a_had = a_had.ptr();
        args.locks = locks_ptr;
        args.size_m = m;
        args.size_k = s.k;
        args.count = 1;
        args.trellis[0] = codes[static_cast<std::size_t>(idx)]->ptr();
        args.suh[0] = suh.ptr();
        args.svh[0] = svh.ptr();
        args.y[0] = y1.ptr();
        args.size_n[0] = s.n;
        const int st = llmp_exl3::Gemv128PdlLaunch(
            args, s.bits, 2, s.out == ex::Output::kF32, cap.sms, ex::kLockBytes,
            (llmp::execution::FeaturesForArch(cap.arch) & llmp::execution::kPdl) != 0U, native);
        Require(st == 0, "Gemv128PdlLaunch count=1");
      };

      const auto gemm_plan_no_rt = ex::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap, m, s.k,
                                                       s.n, s.bits, s.out, false, false, false);
      const auto gemm_plan_rt = ex::DefaultGemmPlan(llmp::format::Codebook::kMul1, cap, m, s.k, s.n,
                                                    s.bits, s.out, false, false, true);
      Require(gemm_plan_no_rt.has_value() && gemm_plan_rt.has_value(), "DefaultGemmPlan");

      auto run_gemm = [&](const ex::GemmPlan& plan, int iter) {
        const int idx = iter % s.copies;
        const void* kernel =
            llmp_exl3::GemmKernel(2, s.bits, plan.shape, s.out == ex::Output::kF32, false);
        Require(kernel != nullptr, "GemmKernel");
        void* a = x.ptr();
        void* b = codes[static_cast<std::size_t>(idx)]->ptr();
        void* c = y1.ptr();
        int size_m = m;
        int size_k = s.k;
        int size_n = s.n;
        void* l = locks_ptr;
        void* sh = suh.ptr();
        void* ah = a_had.ptr();
        void* sv = svh.ptr();
        std::array<void*, 10> kargs{KernelArg(a),  KernelArg(b), KernelArg(c), &size_m,
                                    &size_k,       &size_n,      KernelArg(l), KernelArg(sh),
                                    KernelArg(ah), KernelArg(sv)};
        const int smem = llmp_exl3::GemmShapeSharedMemory(plan.shape, s.bits, false, true);
        Cuda(cudaLaunchCooperativeKernel(
            kernel, dim3(static_cast<unsigned>(plan.blocks)),
            dim3(static_cast<unsigned>(ex::kBlockDim.at(static_cast<std::size_t>(plan.shape)))),
            kargs.data(), static_cast<std::size_t>(smem), native));
      };

      const auto run_pdl2 = [&](int iter) {
        const int p = iter % pairs;
        llmp_exl3::Gemv128PdlArgs args{};
        args.x = x.ptr();
        args.a_had = a_had.ptr();
        args.locks = locks_ptr;
        args.size_m = m;
        args.size_k = s.k;
        args.count = 2;
        args.trellis[0] = codes[2U * static_cast<std::size_t>(p)]->ptr();
        args.suh[0] = suh.ptr();
        args.svh[0] = svh.ptr();
        args.y[0] = y2.ptr();
        args.size_n[0] = s.n;
        args.trellis[1] = codes[(2U * static_cast<std::size_t>(p)) + 1U]->ptr();
        args.suh[1] = suh.ptr();
        args.svh[1] = svh.ptr();
        args.y[1] = DevicePtr(y2.address() + m_y1_bytes);
        args.size_n[1] = s.n;
        const int st = llmp_exl3::Gemv128PdlLaunch(
            args, s.bits, 2, s.out == ex::Output::kF32, cap.sms, ex::kLockBytes,
            (llmp::execution::FeaturesForArch(cap.arch) & llmp::execution::kPdl) != 0U, native);
        Require(st == 0, "Gemv128PdlLaunch count=2");
      };

      const auto mgemm_no_rt = ex::DefaultMultiGemmPlan(llmp::format::Codebook::kMul1, cap, m, s.k,
                                                        s.n, s.bits, s.out, false, false);
      const auto mgemm_rt = ex::DefaultMultiGemmPlan(llmp::format::Codebook::kMul1, cap, m, s.k,
                                                     s.n, s.bits, s.out, false, true);
      Require(mgemm_no_rt.has_value() && mgemm_rt.has_value(), "DefaultMultiGemmPlan");

      auto run_mgemm = [&](const ex::MultiGemmPlan& plan, int iter) {
        const int p = iter % pairs;
        const void* kernel =
            llmp_exl3::MultiGemmKernel(2, s.bits, plan.shape, s.out == ex::Output::kF32, false);
        Require(kernel != nullptr, "MultiGemmKernel");
        const std::uint64_t tbl = mgemm_tables[static_cast<std::size_t>(p)]->address();
        void* a = x.ptr();
        void* b_list = DevicePtr(tbl);
        void* c = y2.ptr();
        int size_m = m;
        int size_k = s.k;
        int size_n = s.n;
        void* l = locks_ptr;
        void* suh_list = DevicePtr(tbl + 16ULL);
        void* ah = a_had.ptr();
        void* svh_list = DevicePtr(tbl + 32ULL);
        void* indices = nullptr;
        void* weights = nullptr;
        int bszm_in = 1;
        int bszm_out = 2;
        int min_idx = -1;
        int max_idx = -1;
        int num_tok = 1;
        void* size_n_list = nullptr;
        void* c_list = nullptr;
        void* n_stride_list = nullptr;
        void* had_src_list = nullptr;
        int num_had_src = 0;
        std::array<void*, 22> kargs{KernelArg(a),
                                    KernelArg(b_list),
                                    KernelArg(c),
                                    &size_m,
                                    &size_k,
                                    &size_n,
                                    KernelArg(l),
                                    KernelArg(suh_list),
                                    KernelArg(ah),
                                    KernelArg(svh_list),
                                    KernelArg(indices),
                                    KernelArg(weights),
                                    &bszm_in,
                                    &bszm_out,
                                    &min_idx,
                                    &max_idx,
                                    &num_tok,
                                    KernelArg(size_n_list),
                                    KernelArg(c_list),
                                    KernelArg(n_stride_list),
                                    KernelArg(had_src_list),
                                    &num_had_src};
        const int smem = llmp_exl3::GemmShapeSharedMemory(plan.shape, s.bits, false, false);
        Cuda(cudaLaunchCooperativeKernel(
            kernel,
            dim3(static_cast<unsigned>(plan.blocks), 1U, static_cast<unsigned>(plan.concurrency)),
            dim3(static_cast<unsigned>(ex::kBlockDim.at(static_cast<std::size_t>(plan.shape)))),
            kargs.data(), static_cast<std::size_t>(smem), native));
      };

      // Quick correctness sanity check on first row count.
      if (m == 1 || m == 16) {
        const std::size_t out_count = static_cast<std::size_t>(m) * static_cast<std::size_t>(s.n);
        run_pdl1(0);
        Cuda(cudaStreamSynchronize(native));
        const auto ref = ReadOutputAsF32(y1, s.out, out_count);
        run_gemm(*gemm_plan_rt, 0);
        Cuda(cudaStreamSynchronize(native));
        const auto got = ReadOutputAsF32(y1, s.out, out_count);
        const double rel = RelativeRms(got, ref);
        Require(rel < 1e-2, std::format("Gemm vs Gemv128Pdl rel={}", rel));
      }

      const double pdl1_us = TimeKernelUs(native, 3, batches, repeats, run_pdl1)[0];
      const double gemm_no_rt_us = TimeKernelUs(native, 3, batches, repeats,
                                                [&](int it) { run_gemm(*gemm_plan_no_rt, it); })[0];
      const double gemm_rt_us = (gemm_plan_rt->shape == gemm_plan_no_rt->shape &&
                                 gemm_plan_rt->blocks == gemm_plan_no_rt->blocks)
                                    ? gemm_no_rt_us
                                    : TimeKernelUs(native, 3, batches, repeats,
                                                   [&](int it) { run_gemm(*gemm_plan_rt, it); })[0];

      const double pdl2_us = TimeKernelUs(native, 3, batches, repeats, run_pdl2)[0];
      const double mgemm_no_rt_us = TimeKernelUs(native, 3, batches, repeats,
                                                 [&](int it) { run_mgemm(*mgemm_no_rt, it); })[0];
      const double mgemm_rt_us =
          (mgemm_rt->shape == mgemm_no_rt->shape && mgemm_rt->blocks == mgemm_no_rt->blocks &&
           mgemm_rt->concurrency == mgemm_no_rt->concurrency)
              ? mgemm_no_rt_us
              : TimeKernelUs(native, 3, batches, repeats,
                             [&](int it) { run_mgemm(*mgemm_rt, it); })[0];

      const double best_gemm = std::min(gemm_no_rt_us, gemm_rt_us);
      std::string best1;
      if (pdl1_us <= best_gemm) {
        best1 = "pdl";
      } else if (gemm_rt_us < gemm_no_rt_us) {
        best1 = std::format("gemm_s{}", gemm_plan_rt->shape);
      } else {
        best1 = std::format("gemm_s{}", gemm_plan_no_rt->shape);
      }
      const double best_mgemm = std::min(mgemm_no_rt_us, mgemm_rt_us);
      const std::string_view best2 = pdl2_us <= best_mgemm ? "pdl" : "mgemm";

      std::println("{},{},{},{},{},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f},{},{}", s.bits, s.k,
                   s.n, s.out == ex::Output::kF32 ? "f32" : "f16", m, pdl1_us, gemm_no_rt_us,
                   gemm_rt_us, pdl2_us, mgemm_no_rt_us, mgemm_rt_us, best1, best2);
    }
  }
}

void RunPromptMoeBench(cudaStream_t native, ex::LaunchContext& launch, const MoeWeightPool& pool) {
  std::println(
      "\n=== Target 3: PromptMoE 2.5-bpw (M=4096, 8192, Hi=4096, I=2048, E=288, topk=8) ===");
  std::println("mode,tokens,sub_chunk,groups,ms_med,ms_min,ms_max,42x_ms_med");

  const int groups = llmp_exl3::MoeFusedGroups(launch.sm_count());
  constexpr int kMaxTokens = 8192;
  constexpr int kLayers = 42;
  const int rows_max = ex::kMoeFusedRows;
  const int max_sub = ex::MoeFusedSubChunkTokens(
      kMaxTokens, MoeWeightPool::kUsed, MoeWeightPool::kExperts, MoeWeightPool::kWidth,
      MoeWeightPool::kHidden, groups, rows_max, launch.l2_bytes());

  const auto a =
      static_cast<std::uint64_t>(MoeWeightPool::kUsed) * static_cast<std::uint64_t>(max_sub);
  const auto e = static_cast<std::uint64_t>(MoeWeightPool::kExperts);
  const auto w = static_cast<std::uint64_t>(MoeWeightPool::kWidth);
  const auto f = static_cast<std::uint64_t>(MoeWeightPool::kHidden);
  const auto temp = static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(rows_max);
  const int item_cap =
      ex::MoeFusedPromptItemCap(max_sub, MoeWeightPool::kUsed, MoeWeightPool::kExperts);

  std::uint64_t at = 0;
  const auto take = [&](std::uint64_t bytes) {
    const std::uint64_t off = at;
    at += Align256(bytes);
    return off;
  };
  const std::uint64_t off_tables = take(9ULL * e * 8ULL);
  const std::uint64_t off_count = take((e + 1ULL) * 8ULL);
  const std::uint64_t off_slot_base = take(e * 8ULL);
  const std::uint64_t off_tok_sorted = take(a * 8ULL);
  const std::uint64_t off_w_sorted = take(a * 2ULL);
  const std::uint64_t off_slot_of = take(a * 4ULL);
  const std::uint64_t off_order = take(e * 4ULL);
  const std::uint64_t off_state_g = take(temp * w * 2ULL);
  const std::uint64_t off_state_u = take(temp * w * 2ULL);
  const std::uint64_t off_interm_g = take(temp * f * 2ULL);
  const std::uint64_t off_interm_u = take(temp * f * 2ULL);
  const std::uint64_t off_slots = take(a * w * 2ULL);
  const std::uint64_t xgu_bytes = std::max(
      ex::MoeFusedPromptXguBytes(max_sub, MoeWeightPool::kUsed, MoeWeightPool::kWidth, false),
      ex::MoeFusedPromptXguBytes(max_sub, MoeWeightPool::kUsed, MoeWeightPool::kWidth, true));
  const std::uint64_t xd_bytes = std::max(
      ex::MoeFusedPromptXdBytes(max_sub, MoeWeightPool::kUsed, MoeWeightPool::kHidden, false),
      ex::MoeFusedPromptXdBytes(max_sub, MoeWeightPool::kUsed, MoeWeightPool::kHidden, true));
  const std::uint64_t off_pxgu = take(xgu_bytes);
  const std::uint64_t off_pxd = take(xd_bytes);
  const std::uint64_t off_pitems = take(static_cast<std::uint64_t>(item_cap) * 16ULL);
  const std::uint64_t off_pwaves = take(256ULL);
  const std::uint64_t off_pcounts = take(256ULL);
  const Buffer scratch(at);

  const Buffer x(Halves(static_cast<std::size_t>(kMaxTokens) * MoeWeightPool::kWidth, 9191U));
  const Buffer y(static_cast<std::size_t>(kMaxTokens) * MoeWeightPool::kWidth * sizeof(float));

  std::vector<double> zipf_cdf(MoeWeightPool::kExperts, 0.0);
  double zsum = 0.0;
  for (int i = 0; i < MoeWeightPool::kExperts; ++i) {
    zsum += 1.0 / std::pow(static_cast<double>(i + 4), 0.85);
    zipf_cdf[static_cast<std::size_t>(i)] = zsum;
  }
  for (double& c : zipf_cdf) c /= zsum;

  for (const bool skewed : {false, true}) {
    for (const int tokens : {4096, 8192}) {
      const int sub = ex::MoeFusedSubChunkTokens(
          tokens, MoeWeightPool::kUsed, MoeWeightPool::kExperts, MoeWeightPool::kWidth,
          MoeWeightPool::kHidden, groups, rows_max, launch.l2_bytes());
      const int total_slots = tokens * MoeWeightPool::kUsed;
      std::vector<std::int32_t> ids_host(static_cast<std::size_t>(total_slots));
      std::vector<float> rw_host(static_cast<std::size_t>(total_slots), 0.125F);
      for (int t = 0; t < tokens; ++t) {
        std::unordered_set<std::int32_t> seen;
        for (int k = 0; k < MoeWeightPool::kUsed; ++k) {
          std::uint32_t h = (static_cast<std::uint32_t>(t) * 2654435761U) ^
                            (static_cast<std::uint32_t>(k) * 2246822519U);
          h ^= h >> 16U;
          h *= 0x7FEB352DU;
          h ^= h >> 15U;
          std::int32_t eid = 0;
          if (skewed) {
            const double u = static_cast<double>(h & 0xffffffU) / static_cast<double>(0x1000000U);
            const auto it = std::ranges::lower_bound(zipf_cdf, u);
            eid = static_cast<std::int32_t>(
                std::min<std::ptrdiff_t>(it - zipf_cdf.begin(), MoeWeightPool::kExperts - 1));
          } else {
            eid =
                static_cast<std::int32_t>(h % static_cast<std::uint32_t>(MoeWeightPool::kExperts));
          }
          while (!seen.insert(eid).second) {
            eid = (eid + 1) % MoeWeightPool::kExperts;
          }
          ids_host[(static_cast<std::size_t>(t) * static_cast<std::size_t>(MoeWeightPool::kUsed)) +
                   static_cast<std::size_t>(k)] = eid;
        }
      }
      const Buffer ids_buf(ids_host);
      const Buffer rw_buf(rw_host);

      ex::MoeFusedOperands o{};
      for (std::size_t j = 0; j < 3; ++j) {
        o.trellis[j] = pool.trellis[j]->address();
        o.suh[j] = pool.suh[j]->address();
        o.svh[j] = pool.svh[j]->address();
        o.trellis_pitch[j] = pool.trellis_pitch[j];
        o.suh_pitch[j] = pool.suh_pitch[j];
        o.svh_pitch[j] = pool.svh_pitch[j];
      }
      o.experts = MoeWeightPool::kExperts;
      o.codebook = MoeWeightPool::kCodebook;
      o.bits_gu = MoeWeightPool::kBits;
      o.bits_d = MoeWeightPool::kBits;
      o.half_gu = MoeWeightPool::kHalfBit;
      o.half_d = MoeWeightPool::kHalfBit;
      o.width = MoeWeightPool::kWidth;
      o.hidden = MoeWeightPool::kHidden;
      o.used = MoeWeightPool::kUsed;
      o.tokens = tokens;
      o.act = MoeWeightPool::kActClamp;
      o.act_limit = MoeWeightPool::kActLimit;
      o.x = x.address();
      o.ids = ids_buf.address();
      o.ids_stride = static_cast<std::uint64_t>(MoeWeightPool::kUsed) * 4ULL;
      o.weights = rw_buf.address();
      o.weights_stride = static_cast<std::uint64_t>(MoeWeightPool::kUsed) * 4ULL;
      o.y = y.address();
      o.tables = scratch.address() + off_tables;
      o.count = scratch.address() + off_count;
      o.slot_base = scratch.address() + off_slot_base;
      o.token_sorted = scratch.address() + off_tok_sorted;
      o.weight_sorted = scratch.address() + off_w_sorted;
      o.slot_of = scratch.address() + off_slot_of;
      o.order = scratch.address() + off_order;
      o.state_g = scratch.address() + off_state_g;
      o.state_u = scratch.address() + off_state_u;
      o.interm_g = scratch.address() + off_interm_g;
      o.interm_u = scratch.address() + off_interm_u;
      o.slots = scratch.address() + off_slots;
      o.prompt_xgu = scratch.address() + off_pxgu;
      o.prompt_xd = scratch.address() + off_pxd;
      o.prompt_items = scratch.address() + off_pitems;
      o.prompt_waves = scratch.address() + off_pwaves;
      o.prompt_counts = scratch.address() + off_pcounts;
      o.groups = groups;
      o.rows_max = rows_max;
      o.prompt_item_cap = item_cap;
      o.heavy_rows = 0;

      CheckResult(launch.PrepareMoeFused(o), "PrepareMoeFused");
      CheckResult(launch.MoeFused(o), "MoeFused sanity");
      Cuda(cudaStreamSynchronize(native));
      const std::vector<float> y_f16 =
          y.ReadF32(static_cast<std::size_t>(tokens) * MoeWeightPool::kWidth);

      const auto stats = TimeKernelUs(
          native, 2, 3, 5, [&](int) { CheckResult(launch.MoeFused(o), "MoeFused bench"); });
      std::println("{},{},{},{},{:.3f},{:.3f},{:.3f},{:.1f}", skewed ? "zipf" : "uniform", tokens,
                   sub, groups, stats[0] / 1000.0, stats[1] / 1000.0, stats[2] / 1000.0,
                   stats[0] * kLayers / 1000.0);

      ex::MoeFusedOperands o_fp8 = o;
      o_fp8.fp8_prefill = true;
      const auto fp8_sanity = launch.MoeFused(o_fp8);
      if (fp8_sanity.has_value()) {
        Cuda(cudaStreamSynchronize(native));
        const std::vector<float> y_fp8 =
            y.ReadF32(static_cast<std::size_t>(tokens) * MoeWeightPool::kWidth);
        double dot = 0.0;
        double n0 = 0.0;
        double n1 = 0.0;
        for (std::size_t i = 0; i < y_f16.size(); ++i) {
          const auto a0 = static_cast<double>(y_f16[i]);
          const auto a1 = static_cast<double>(y_fp8[i]);
          dot += a0 * a1;
          n0 += a0 * a0;
          n1 += a1 * a1;
        }
        const double cos_sim = (n0 > 0.0 && n1 > 0.0) ? (dot / std::sqrt(n0 * n1)) : 0.0;
        const auto fp8_stats = TimeKernelUs(native, 2, 3, 5, [&](int) {
          CheckResult(launch.MoeFused(o_fp8), "MoeFused FP8 bench");
        });
        std::println("{}_fp8,{},{},{},{:.3f},{:.3f},{:.3f},{:.1f},cos={:.6f}",
                     skewed ? "zipf" : "uniform", tokens, sub, groups, fp8_stats[0] / 1000.0,
                     fp8_stats[1] / 1000.0, fp8_stats[2] / 1000.0, fp8_stats[0] * kLayers / 1000.0,
                     cos_sim);
      }
    }
  }
}

void RunReconstructBench(cudaStream_t native, ex::LaunchContext& launch) {
  std::println("\n=== Target 3b: reconstruct_had<5> on GLM-5.3 dense shapes ===");
  std::println("bits,k,n,us_med,us_min,us_max,read_GBps,write_GBps");
  for (const auto [k, n, bits] :
       {std::tuple{4096, 6144, 5}, std::tuple{4096, 8192, 5}, std::tuple{4096, 12288, 5},
        std::tuple{6144, 4096, 5}, std::tuple{8192, 4096, 5}, std::tuple{12288, 4096, 5},
        std::tuple{4096, 12288, 6}}) {
    const ex::Weights proto{
        .k = k, .n = n, .bits = bits, .codebook = llmp::format::Codebook::kMul1};
    const std::uint64_t t_bytes = ex::TrellisBytes(proto);
    const int copies = 8;
    std::vector<std::unique_ptr<Buffer>> codes;
    codes.reserve(static_cast<std::size_t>(copies));
    for (int c = 0; c < copies; ++c) {
      codes.push_back(std::make_unique<Buffer>(
          PackedWords(static_cast<std::size_t>(t_bytes / 4ULL), 4242U + static_cast<unsigned>(c))));
    }
    const Buffer suh(Halves(static_cast<std::size_t>(k), 17U));
    const Buffer svh(Halves(static_cast<std::size_t>(n), 41U));
    const Buffer out(static_cast<std::size_t>(k) * static_cast<std::size_t>(n) * 2ULL);

    const auto stats = TimeKernelUs(native, 3, 5, 25, [&](int iter) {
      ex::Weights w = proto;
      w.trellis = codes[static_cast<std::size_t>(iter % copies)]->address();
      w.suh = suh.address();
      w.svh = svh.address();
      ex::ReconstructOperands r{
          .weights = w, .w = out.address(), .column = 0, .columns = n, .fused = true};
      CheckResult(launch.Reconstruct(r), "ReconstructHad");
    });
    const double read_gbps = static_cast<double>(t_bytes) / (stats[0] * 1000.0);
    const double write_bytes = static_cast<double>(k) * static_cast<double>(n) * 2.0;
    const double write_gbps = write_bytes / (stats[0] * 1000.0);
    std::println("{},{},{},{:.2f},{:.2f},{:.2f},{:.2f},{:.2f}", bits, k, n, stats[0], stats[1],
                 stats[2], read_gbps, write_gbps);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool mixed = false;
  bool run_moe_coop = false;
  bool run_gemv_gemm = false;
  bool run_prompt_moe = false;
  bool run_recon = false;
  if (argc <= 1) {
    run_moe_coop = run_gemv_gemm = run_prompt_moe = run_recon = true;
  } else {
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg == "--mixed-decode")
        mixed = true;
      else if (arg == "--all") {
        run_moe_coop = run_gemv_gemm = run_prompt_moe = run_recon = true;
      } else if (arg == "--moe-coop") {
        run_moe_coop = true;
      } else if (arg == "--gemv-gemm") {
        run_gemv_gemm = true;
      } else if (arg == "--prompt-moe") {
        run_prompt_moe = true;
      } else if (arg == "--recon") {
        run_recon = true;
      } else {
        std::println(stderr, "unknown arg: {}", arg);
        return 2;
      }
    }
  }

  Cuda(cudaSetDevice(0));
  cudaDeviceProp prop{};
  Cuda(cudaGetDeviceProperties(&prop, 0));
  std::println("# device={},sm={}{},sms={}", prop.name, prop.major, prop.minor,
               prop.multiProcessorCount);

  auto opened = pr::cuda::OpenDeviceExecution(0);
  Require(opened.has_value(), "open execution");
  auto execution = std::move(*opened);
  const auto stream = execution->CreateStream();
  Require(stream.has_value(), "create stream");
  auto sub = execution->Submission(*stream);
  Require(sub.has_value(), "stream submission");
  auto* native = static_cast<cudaStream_t>(sub->handle);

  const Buffer locks(ex::kLockBytes);
  auto created = ex::LaunchContext::Create(0, *execution, *stream, locks.address());
  Require(created.has_value(), "create launch context");
  auto launch = std::move(*created);
  llmp_exl3::Gemv128PdlPrepare();

  auto cap = ex::QueryPackedCapacity(0);
  Require(cap.has_value(), "query packed capacity");

  if (mixed)
    for (unsigned batch : {1U, 2U, 4U})
      for (bool tf : {false, true}) RunMixedDecode(native, *launch, tf, batch);
  if (run_moe_coop || run_prompt_moe) {
    MoeWeightPool pool;
    if (run_moe_coop) RunMoeCoopBench(*execution, *stream, native, *launch, pool);
    if (run_prompt_moe) RunPromptMoeBench(native, *launch, pool);
  }
  if (run_gemv_gemm) RunGemvGemmCrossover(native, *cap, locks.address());
  if (run_recon) RunReconstructBench(native, *launch);

  Finish(*execution, *stream);
  Cuda(cudaStreamSynchronize(native));
  launch.reset();
  Require(execution->DestroyStream(*stream).has_value(), "destroy stream");
  return 0;
}
