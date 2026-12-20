// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's dense quantized tile product (MulMatQ, ggml.mul_mat.mmq) across
// the step's row count M at fixed weights (K x N), for slice K1's
// per-row slowdown of wide prefill steps (docs/experiments/m35-k1-mmq-width/).
// For each shape and M it times, alternating, with a 512 MiB write
// displacing L2 before each sample:
//   whole    one MulMatQ over all M rows (quantize, tile kernel, fixup),
//            the launcher's own stream-k tile order (patch 0014's
//            L2-derived column groups; `group` gives its choice);
//   upstream whole in upstream's tile order (the patch's override);
//   splitS   the same product as M/S MulMatQ launches of S rows each, on
//            column views of the same operands;
//   quant    the activation quantization alone (quantize_mmq_q8_1);
//   gG       whole, with the stream-k tile order taking the column tiles
//            G at a time (the patch's override).
// Each sample runs every arm once, in a rotating order; an arm's time is
// its median over the samples (nine by default) after two warmups, and
// `vs_upstream` is the median of its per-sample ratio to the same sample's
// upstream time, with the 10th and 90th percentiles of that ratio.
// Synthetic finite operands: the time does not depend on the values;
// correctness is the op tests' job. Needs a CUDA device and about 2.5 GB.
// The override in force when an arm starts (LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP
// included) is restored after it.
//
//   llmp_mmq_width_bench [--only TEXT] [--rows M,...] [--splits S,...] [--groups G,...]
//                        [--samples N]

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <functional>
#include <memory>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "mmq_width_quant.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
using llmp::base::Bytes;

constexpr std::size_t kScratch = std::size_t{512} << 20U;
constexpr std::size_t kFlush = std::size_t{512} << 20U;
constexpr std::int64_t kMaxRows = 8192;
constexpr std::int64_t kMaxInner = 17408;
constexpr std::int64_t kMaxOut = 17408;

void Check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::println(stderr, "CUDA: {}", cudaGetErrorString(result));
    std::abort();
  }
}

void Check(const std::expected<void, kg::KernelFailure>& result) {
  if (!result) {
    std::println(stderr, "kernel: {}", result.error().detail);
    std::abort();
  }
}

struct Shape {
  ggml_type type;
  std::int64_t inner;  // K
  std::int64_t out;    // N
  const char* role;
};

// Qwen3.8-27B Q4_K_M's dense products (its GGUF's tensor types), plus the
// other K-quant at the FFN shapes.
constexpr std::array kShapes = {
    Shape{GGML_TYPE_Q8_0, 5120, 10240, "qkv"},
    Shape{GGML_TYPE_Q8_0, 5120, 12288, "q"},
    Shape{GGML_TYPE_Q8_0, 5120, 6144, "gate"},
    Shape{GGML_TYPE_Q8_0, 6144, 5120, "ssm_out"},
    Shape{GGML_TYPE_Q6_K, 6144, 5120, "attn_out"},
    Shape{GGML_TYPE_Q4_K, 5120, 17408, "ffn_up"},
    Shape{GGML_TYPE_Q4_K, 17408, 5120, "ffn_down"},
    Shape{GGML_TYPE_Q6_K, 17408, 5120, "ffn_down"},
    Shape{GGML_TYPE_Q6_K, 5120, 17408, "ffn_up"},
    Shape{GGML_TYPE_Q8_0, 5120, 17408, "ffn_up"},
    Shape{GGML_TYPE_Q5_K, 5120, 17408, "q5k_up"},
    Shape{GGML_TYPE_Q5_K, 17408, 5120, "q5k_down"},
    Shape{GGML_TYPE_IQ4_NL, 5120, 17408, "iq4nl_up"},
    Shape{GGML_TYPE_IQ4_NL, 17408, 5120, "iq4nl_down"},
    Shape{GGML_TYPE_IQ4_XS, 5120, 17408, "iq4xs_up"},
    Shape{GGML_TYPE_IQ4_XS, 17408, 5120, "iq4xs_down"},
    Shape{GGML_TYPE_Q2_K, 5120, 17408, "q2k_up"},
    Shape{GGML_TYPE_Q2_K, 17408, 5120, "q2k_down"},
    Shape{GGML_TYPE_Q3_K, 5120, 17408, "q3k_up"},
    Shape{GGML_TYPE_Q3_K, 17408, 5120, "q3k_down"},
};

class Bench {
 public:
  Bench() {
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    native_ = static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
    scratch_ = Allocate(kScratch);
    flush_ = Allocate(kFlush);
    x_ = Allocate(static_cast<std::size_t>(kMaxInner * kMaxRows) * sizeof(float));
    dst_ = Allocate(static_cast<std::size_t>(kMaxOut * kMaxRows) * sizeof(float));
    q8_ = Allocate(static_cast<std::size_t>(kMaxInner * kMaxRows) * 2);
    launch_ = kg::LaunchContext::Create(
                  0, *execution_, stream_,
                  {.base = reinterpret_cast<std::uintptr_t>(scratch_), .size = Bytes(kScratch)})
                  .value();
    Check(cudaEventCreate(&start_));
    Check(cudaEventCreate(&stop_));
    std::vector<float> values(static_cast<std::size_t>(kMaxInner * kMaxRows));
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<float>(static_cast<int>((i * 7919U) % 201U) - 100) / 400.0f;
    }
    Check(cudaMemcpy(x_, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
    int l2 = 0;
    Check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    int sms = 0;
    Check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::println("# device L2 {} bytes, {} SMs", l2, sms);
  }
  Bench(const Bench&) = delete;
  Bench& operator=(const Bench&) = delete;
  Bench(Bench&&) = delete;
  Bench& operator=(Bench&&) = delete;
  ~Bench() {
    Check(cudaStreamSynchronize(native_));
    const auto fence = execution_->Record(stream_).value();
    Check(cudaStreamSynchronize(native_));
    if (execution_->Query(fence).value() != llmp::providers::FenceState::kComplete ||
        !execution_->Release(fence)) {
      std::abort();
    }
    launch_.reset();
    Check(cudaEventDestroy(start_));
    Check(cudaEventDestroy(stop_));
    for (void* memory : allocations_) {
      Check(cudaFree(memory));
    }
    if (!execution_->DestroyStream(stream_)) {
      std::abort();
    }
  }

  void* Allocate(std::size_t bytes) {
    void* memory = nullptr;
    Check(cudaMalloc(&memory, bytes));
    allocations_.push_back(memory);
    return memory;
  }
  void Release(void* memory) {
    Check(cudaDeviceSynchronize());
    Check(cudaFree(memory));
    std::erase(allocations_, memory);
  }
  kg::LaunchContext& launch() { return *launch_; }
  cudaStream_t native() const { return native_; }
  void* x() const { return x_; }
  void* dst() const { return dst_; }
  void* q8() const { return q8_; }

  // Each arm's samples in milliseconds, in sample order.
  std::vector<std::vector<float>> Measure(const std::vector<std::function<void()>>& arms,
                                          int count) {
    std::vector<std::vector<float>> samples(arms.size());
    for (int sample = -2; sample < count; ++sample) {
      for (std::size_t order = 0; order < arms.size(); ++order) {
        const auto arm = (order + static_cast<std::size_t>(sample + 2)) % arms.size();
        Check(cudaMemsetAsync(flush_, sample & 0xff, kFlush, native_));
        Check(cudaEventRecord(start_, native_));
        arms[arm]();
        Check(cudaEventRecord(stop_, native_));
        Check(cudaEventSynchronize(stop_));
        float ms = 0;
        Check(cudaEventElapsedTime(&ms, start_, stop_));
        if (sample >= 0) {
          samples[arm].push_back(ms);
        }
      }
    }
    return samples;
  }

 private:
  std::unique_ptr<llmp::providers::DeviceExecution> execution_;
  llmp::providers::StreamId stream_;
  cudaStream_t native_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
  void* scratch_ = nullptr;
  void* flush_ = nullptr;
  void* x_ = nullptr;
  void* dst_ = nullptr;
  void* q8_ = nullptr;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::vector<void*> allocations_;
};

std::vector<std::uint8_t> Weights(ggml_type type, std::int64_t inner, std::int64_t out) {
  std::vector<float> row(static_cast<std::size_t>(inner));
  std::vector<std::uint8_t> bytes(ggml_row_size(type, inner) * static_cast<std::size_t>(out));
  const std::size_t row_bytes = ggml_row_size(type, inner);
  // Sixteen distinct rows, repeated: the kernel's time does not depend on
  // the values.
  std::vector<std::uint8_t> block(row_bytes * 16);
  for (int r = 0; r < 16; ++r) {
    for (std::size_t i = 0; i < row.size(); ++i) {
      row[i] = static_cast<float>(
                   static_cast<int>((i * 31U + static_cast<std::size_t>(r) * 17U) % 97U) - 48) /
               300.0f;
    }
    if (ggml_quantize_chunk(type, row.data(),
                            block.data() + row_bytes * static_cast<std::size_t>(r), 0, 1, inner,
                            nullptr) != row_bytes) {
      std::abort();
    }
  }
  for (std::size_t i = 0; i < bytes.size(); i += block.size()) {
    std::copy_n(block.begin(), std::min(block.size(), bytes.size() - i),
                bytes.begin() + static_cast<std::ptrdiff_t>(i));
  }
  return bytes;
}

std::vector<std::int64_t> ParseList(std::string_view text) {
  std::vector<std::int64_t> out;
  while (!text.empty()) {
    const auto comma = text.find(',');
    const auto item = text.substr(0, comma);
    std::int64_t value = 0;
    const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != item.data() + item.size() || value <= 0 ||
        value > kMaxRows) {
      std::println(stderr, "bad list item '{}'", item);
      std::exit(2);
    }
    out.push_back(value);
    text = comma == std::string_view::npos ? std::string_view{} : text.substr(comma + 1);
  }
  return out;
}

float Quantile(std::vector<float> values, double q) {
  std::ranges::sort(values);
  const auto at = static_cast<std::size_t>(q * static_cast<double>(values.size() - 1) + 0.5);
  return values[std::min(at, values.size() - 1)];
}

// Runs `launch` under column-group override `group`, then restores the one
// in force before.
void WithGroup(int group, const std::function<void()>& launch) {
  const int before = kg::MmqColumnGroupOverride();
  kg::SetMmqColumnGroupOverride(group);
  launch();
  kg::SetMmqColumnGroupOverride(before);
}

void Run(Bench& b, const Shape& s, const std::vector<std::int64_t>& rows,
         const std::vector<std::int64_t>& splits, const std::vector<std::int64_t>& groups,
         int samples) {
  const auto weights = Weights(s.type, s.inner, s.out);
  void* w = b.Allocate(weights.size());
  Check(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
  for (const std::int64_t m : rows) {
    auto arena = kg::TensorArena::Create(256).value();
    auto* c = arena.context();
    auto* wt = ggml_new_tensor_2d(c, s.type, s.inner, s.out);
    kg::TensorArena::Bind(wt, reinterpret_cast<std::uintptr_t>(w));
    auto* xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, s.inner, m);
    kg::TensorArena::Bind(xt, reinterpret_cast<std::uintptr_t>(b.x()));
    auto* whole = ggml_mul_mat(c, wt, xt);
    kg::TensorArena::Bind(whole, reinterpret_cast<std::uintptr_t>(b.dst()));
    std::vector<std::string> names = {"whole", "upstream", "quant"};
    std::vector<std::function<void()>> arms = {
        [&b, whole] { Check(kg::MulMatQ(b.launch(), whole)); },
        [&b, whole] { WithGroup(-1, [&b, whole] { Check(kg::MulMatQ(b.launch(), whole)); }); },
        [&b, &s, m] {
          llmp::benchmarks::mmq_width::QuantizeQ8(s.type, static_cast<const float*>(b.x()), b.q8(),
                                                  static_cast<long>(s.inner), static_cast<long>(m),
                                                  b.native());
          Check(cudaGetLastError());
        }};
    std::vector<std::vector<ggml_tensor*>> parts;
    for (const std::int64_t split : splits) {
      if (split >= m || m % split != 0) continue;
      std::vector<ggml_tensor*> nodes;
      for (std::int64_t first = 0; first < m; first += split) {
        auto* view = ggml_view_2d(c, xt, s.inner, split, xt->nb[1],
                                  static_cast<std::size_t>(first) * xt->nb[1]);
        auto* node = ggml_mul_mat(c, wt, view);
        kg::TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(b.dst()) +
                                        static_cast<std::uintptr_t>(first * s.out) * sizeof(float));
        nodes.push_back(node);
      }
      parts.push_back(std::move(nodes));
      names.push_back("split" + std::to_string(split));
    }
    for (const auto& nodes : parts) {
      arms.emplace_back([&b, &nodes] {
        for (auto* node : nodes) Check(kg::MulMatQ(b.launch(), node));
      });
    }
    for (const std::int64_t group : groups) {
      names.push_back("g" + std::to_string(group));
      arms.emplace_back([&b, whole, group] {
        WithGroup(static_cast<int>(group), [&b, whole] { Check(kg::MulMatQ(b.launch(), whole)); });
      });
    }
    const auto all = b.Measure(arms, samples);
    std::vector<float> ms;
    for (const auto& values : all) ms.push_back(Quantile(values, 0.5));
    // Every product here is J = 128 (mul_mat_q_switch_J at these row counts).
    const int column_tiles = static_cast<int>((m + 127) / 128);
    const int chosen = kg::MmqDenseColumnGroup(b.launch().device(), column_tiles, 128, s.inner);
    const double flop =
        2.0 * static_cast<double>(s.inner) * static_cast<double>(s.out) * static_cast<double>(m);
    const double q8_mb =
        static_cast<double>(m) * static_cast<double>(s.inner) * 1.125 / (1024.0 * 1024.0);
    for (std::size_t i = 0; i < arms.size(); ++i) {
      std::vector<float> ratio;
      for (std::size_t k = 0; k < all[i].size(); ++k) ratio.push_back(all[i][k] / all[1][k]);
      std::println("{},{},{},{},{},{},{:.4f},{:.3f},{:.2f},{:.1f},{},{},{:.4f},{:.4f},{:.4f}",
                   ggml_type_name(s.type), s.role, s.inner, s.out, m, names[i], ms[i],
                   1000.0 * ms[i] / static_cast<double>(m), flop / (ms[i] * 1e9), q8_mb,
                   column_tiles, chosen, Quantile(ratio, 0.5), Quantile(ratio, 0.1),
                   Quantile(ratio, 0.9));
    }
    std::fflush(stdout);
  }
  b.Release(w);
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view only;
  std::vector<std::int64_t> rows = {512, 1024, 2048, 4096, 8192};
  std::vector<std::int64_t> splits = {512, 1024, 2048};
  std::vector<std::int64_t> groups;
  int samples = 9;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
    } else if (arg == "--rows" && i + 1 < argc) {
      rows = ParseList(argv[++i]);
    } else if (arg == "--splits" && i + 1 < argc) {
      splits = ParseList(argv[++i]);
    } else if (arg == "--groups" && i + 1 < argc) {
      groups = ParseList(argv[++i]);
    } else if (arg == "--samples" && i + 1 < argc) {
      const std::string_view text = argv[++i];
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), samples);
      if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || samples < 1 ||
          samples > 1000) {
        std::println(stderr, "bad --samples '{}'", text);
        return 2;
      }
    } else {
      std::println(stderr,
                   "usage: llmp_mmq_width_bench [--only TEXT] [--rows M,...] [--splits S,...] "
                   "[--groups G,...] [--samples N]");
      return 2;
    }
  }
  Bench b;
  std::println(
      "type,role,K,N,M,arm,ms,us_per_row,tflops,act_q8_mib,column_tiles,group,vs_upstream,"
      "vs_upstream_p10,vs_upstream_p90");
  for (const auto& s : kShapes) {
    const std::string name = std::string(ggml_type_name(s.type)) + "-" + s.role + "-" +
                             std::to_string(s.inner) + "x" + std::to_string(s.out);
    if (only.empty() || name.contains(only)) {
      Run(b, s, rows, splits, groups, samples);
    }
  }
  return 0;
}
