// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// MXFP4 weights' tile products (MulMatQ: activation packing, tile kernel,
// fixup) under each activation packing GGML's MMQ takes for them on a GB10
// (slice G6a, docs/experiments/m35-g6a-mxfp8-mma/):
//   q8_1   the default (D-130): Q8_1 activations, MXFP4 codes widened to
//          INT8 for the integer MMA and a float scale step per 32 values;
//   fp4    the lossy opt-in: FP4 activations, the W4A4 block-scaled MMA;
//   mxfp8  MXFP8 activations (E4M3, one E8M0 scale per 32) into the
//          E2M1 x E4M3 block-scaled MMA (GGML patch 0015).
// The shapes are gpt-oss-120b's MXFP4 experts (gate and up read one
// broadcast activation row per token, down one row per selected expert;
// K = N = 2,880, 128 experts, 4 per token) and DeepSeek V4 Flash 0731's
// two MXFP4 expert-down tensors (K 2,048, N 4,096, 256 experts, 6 per
// token), with random distinct experts per token, plus one dense product
// at gpt-oss's expert dimensions. Slice G6b (docs/experiments/
// m35-g6b-mmq-loop/) adds dense Q4_K and Q8_0 products at Qwen3.8-27B's
// FFN dimensions (K 5,120, N 17,408) and Gemma 4 26B-A4B's routed experts
// (Q4_K gate, K 2,816, N 704, and Q8_0 down, K 704, N 2,816; 128 experts,
// 8 per token), which take Q8_1 activations only and so run the `q8_1` arm
// alone: their times compare builds, not arms. Each sample runs every arm
// once, in a
// rotating order, after a 512 MiB write displacing L2; an arm's time is
// its median over the samples (nine by default) after two warmups, and
// `vs_q8_1` the median of its per-sample ratio to the same sample's q8_1
// time, with that ratio's 10th and 90th percentiles. Synthetic finite
// operands: the time does not depend on the values; correctness is the op
// tests' job (GgmlExtOpsTest). Needs a CUDA device and about 6 GB.
//
//   llmp_fp4_activation_bench [--only TEXT] [--rows M,...] [--samples N]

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
#include <numeric>
#include <print>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate_ext.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
using llmp::base::Bytes;

constexpr std::size_t kScratch = std::size_t{1} << 30U;
constexpr std::size_t kFlush = std::size_t{512} << 20U;
constexpr std::int64_t kMaxRows = 8192;
constexpr std::int64_t kMaxSlots = 8;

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
  const char* model;
  const char* role;
  std::int64_t inner;    // K
  std::int64_t out;      // N
  std::int64_t experts;  // 0: a dense product
  std::int64_t used;     // experts per token
  bool broadcast;        // one activation row per token (gate, up)
  ggml_type type = GGML_TYPE_MXFP4;
  std::int64_t heads = 0;  // a dense product batched over this many heads (MLA's k_b, v_b)
};

constexpr std::array kShapes = {
    Shape{"gpt-oss-120b", "gate_up", 2880, 2880, 128, 4, true},
    Shape{"gpt-oss-120b", "down", 2880, 2880, 128, 4, false},
    Shape{"dsv4-flash", "down", 2048, 4096, 256, 6, false},
    Shape{"gpt-oss-120b", "dense", 2880, 2880, 0, 0, false},
    Shape{"qwen3.8-27b", "q4_k-up", 5120, 17408, 0, 0, false, GGML_TYPE_Q4_K},
    Shape{"qwen3.8-27b", "q8_0-up", 5120, 17408, 0, 0, false, GGML_TYPE_Q8_0},
    Shape{"gemma-4-26b", "q4_k-gate", 2816, 704, 128, 8, true, GGML_TYPE_Q4_K},
    Shape{"gemma-4-26b", "q8_0-down", 704, 2816, 128, 8, false, GGML_TYPE_Q8_0},
    // Slice GLM-MX (docs/experiments/m35-glm-mx/): GLM-4.7-Flash MXFP4_MOE's routed experts
    // (K 2,048, N 1,536 gate and up; K 1,536, N 2,048 down; 64 experts, 4 per token) and its
    // MXFP4 MLA k_b / v_b (20 heads, batched: K 192, N 512 and K 512, N 256).
    Shape{"glm-4.7-flash", "gate_up", 2048, 1536, 64, 4, true},
    Shape{"glm-4.7-flash", "down", 1536, 2048, 64, 4, false},
    Shape{"glm-4.7-flash", "k_b", 192, 512, 0, 0, false, GGML_TYPE_MXFP4, 20},
    Shape{"glm-4.7-flash", "v_b", 512, 256, 0, 0, false, GGML_TYPE_MXFP4, 20},
};

// The largest activation and destination row over the shapes, in values.
constexpr std::int64_t MaxOver(bool activation) {
  std::int64_t most = 0;
  for (const Shape& s : kShapes) {
    const std::int64_t slots = s.experts == 0 ? std::max<std::int64_t>(s.heads, 1) : s.used;
    most = std::max(most, activation ? s.inner * (s.broadcast ? 1 : slots) : s.out * slots);
  }
  return most;
}
constexpr std::int64_t kMaxX = MaxOver(true) * kMaxRows;
constexpr std::int64_t kMaxDst = MaxOver(false) * kMaxRows;

struct Arm {
  const char* name;
  ggml_prec precision;
};
constexpr std::array kArms = {Arm{"q8_1", GGML_PREC_UNDEFINED}, Arm{"fp4", GGML_PREC_Q4},
                              Arm{"mxfp8", GGML_PREC_F8}};

class Bench {
 public:
  Bench() {
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    native_ = static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
    scratch_ = Allocate(kScratch);
    flush_ = Allocate(kFlush);
    x_ = Allocate(static_cast<std::size_t>(kMaxX) * sizeof(float));
    dst_ = Allocate(static_cast<std::size_t>(kMaxDst) * sizeof(float));
    ids_ = Allocate(static_cast<std::size_t>(kMaxRows * kMaxSlots) * sizeof(std::int32_t));
    launch_ = kg::LaunchContext::Create(
                  0, *execution_, stream_,
                  {.base = reinterpret_cast<std::uintptr_t>(scratch_), .size = Bytes(kScratch)})
                  .value();
    Check(cudaEventCreate(&start_));
    Check(cudaEventCreate(&stop_));
    std::vector<float> values(static_cast<std::size_t>(kMaxX));
    for (std::size_t i = 0; i < values.size(); ++i) {
      values[i] = static_cast<float>(static_cast<int>((i * 7919U) % 201U) - 100) / 400.0f;
    }
    Check(cudaMemcpy(x_, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
    int sms = 0;
    Check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    std::println("# device {} SMs", sms);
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
  void* x() const { return x_; }
  void* dst() const { return dst_; }
  void* ids() const { return ids_; }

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
  void* ids_ = nullptr;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::vector<void*> allocations_;
};

// Weights of `type`, `rows` rows of `inner` values: sixteen distinct rows,
// repeated (the kernel's time does not depend on the values).
std::vector<std::uint8_t> Weights(ggml_type type, std::int64_t inner, std::int64_t rows) {
  const std::size_t row_bytes = ggml_row_size(type, inner);
  std::vector<float> row(static_cast<std::size_t>(inner));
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
  std::vector<std::uint8_t> bytes(row_bytes * static_cast<std::size_t>(rows));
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

void Run(Bench& b, const Shape& s, const std::vector<std::int64_t>& rows, int samples) {
  const std::int64_t experts = std::max({s.experts, s.heads, std::int64_t{1}});
  const auto weights = Weights(s.type, s.inner, s.out * experts);
  // A row padding's worth of readable bytes past the last row (the tile
  // kernel reads whole 512-value steps of K = 2,880's last block).
  void* w = b.Allocate(weights.size() + (std::size_t{1} << 20U));
  Check(cudaMemset(w, 0, weights.size() + (std::size_t{1} << 20U)));
  Check(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
  for (const std::int64_t m : rows) {
    auto arena = kg::TensorArena::Create(64).value();
    auto* c = arena.context();
    ggml_tensor* wt = s.experts == 0 && s.heads == 0
                          ? ggml_new_tensor_2d(c, s.type, s.inner, s.out)
                          : ggml_new_tensor_3d(c, s.type, s.inner, s.out, experts);
    kg::TensorArena::Bind(wt, reinterpret_cast<std::uintptr_t>(w));
    kg::MarkRowPaddingReadable(wt);
    ggml_tensor* xt = nullptr;
    ggml_tensor* idt = nullptr;
    if (s.heads != 0) {
      xt = ggml_new_tensor_3d(c, GGML_TYPE_F32, s.inner, m, s.heads);
    } else if (s.experts == 0) {
      xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, s.inner, m);
    } else {
      xt = ggml_new_tensor_3d(c, GGML_TYPE_F32, s.inner, s.broadcast ? 1 : s.used, m);
      idt = ggml_new_tensor_2d(c, GGML_TYPE_I32, s.used, m);
      std::mt19937 random(static_cast<unsigned>(101 + m));
      std::vector<std::int32_t> ids;
      std::vector<std::int32_t> all(static_cast<std::size_t>(s.experts));
      std::iota(all.begin(), all.end(), 0);
      for (std::int64_t t = 0; t < m; ++t) {
        std::shuffle(all.begin(), all.end(), random);
        ids.insert(ids.end(), all.begin(), all.begin() + s.used);
      }
      Check(cudaMemcpy(b.ids(), ids.data(), ids.size() * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice));
      kg::TensorArena::Bind(idt, reinterpret_cast<std::uintptr_t>(b.ids()));
    }
    kg::TensorArena::Bind(xt, reinterpret_cast<std::uintptr_t>(b.x()));
    std::vector<std::function<void()>> arms;
    // Only FP4 weights take another activation packing.
    const std::size_t narms = s.type == GGML_TYPE_MXFP4 ? kArms.size() : 1;
    for (std::size_t a = 0; a < narms; ++a) {
      const Arm& arm = kArms[a];
      ggml_tensor* node =
          s.experts == 0 ? ggml_mul_mat(c, wt, xt) : ggml_mul_mat_id(c, wt, xt, idt);
      kg::TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(b.dst()));
      if (!ggml_prec_set_src(node, arm.precision, 1)) std::abort();
      auto path = kg::SelectMulMatQ(b.launch(), node);
      if (!path || *path != kg::QuantMulMatPath::kTile) {
        std::println(stderr, "{} {} M={} {}: not the tile kernel", s.model, s.role, m, arm.name);
        std::abort();
      }
      arms.emplace_back([&b, node] { Check(kg::MulMatQ(b.launch(), node)); });
    }
    const auto all = b.Measure(arms, samples);
    const double slots =
        static_cast<double>(s.experts == 0 ? std::max<std::int64_t>(s.heads, 1) : s.used);
    const double flop = 2.0 * static_cast<double>(s.inner) * static_cast<double>(s.out) *
                        static_cast<double>(m) * slots;
    for (std::size_t i = 0; i < arms.size(); ++i) {
      std::vector<float> ratio;
      for (std::size_t k = 0; k < all[i].size(); ++k) ratio.push_back(all[i][k] / all[0][k]);
      const float ms = Quantile(all[i], 0.5);
      std::println("{},{},{},{},{},{},{},{},{:.4f},{:.2f},{:.4f},{:.4f},{:.4f}", s.model, s.role,
                   s.inner, s.out, s.experts, s.used, m, kArms[i].name, ms, flop / (ms * 1e9),
                   Quantile(ratio, 0.5), Quantile(ratio, 0.1), Quantile(ratio, 0.9));
    }
    std::fflush(stdout);
  }
  b.Release(w);
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view only;
  std::vector<std::int64_t> rows = {512, 1024, 2048, 4096};
  int samples = 9;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
    } else if (arg == "--rows" && i + 1 < argc) {
      rows = ParseList(argv[++i]);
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
                   "usage: llmp_fp4_activation_bench [--only TEXT] [--rows M,...] "
                   "[--samples N]");
      return 2;
    }
  }
  Bench b;
  std::println("model,role,K,N,experts,used,M,arm,ms,tflops,vs_q8_1,vs_q8_1_p10,vs_q8_1_p90");
  for (const auto& s : kShapes) {
    const std::string name = std::string(s.model) + "-" + s.role;
    if (only.empty() || name.contains(only)) {
      Run(b, s, rows, samples);
    }
  }
  return 0;
}
