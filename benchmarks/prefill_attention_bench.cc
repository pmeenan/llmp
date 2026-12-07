// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// XM2: prefill attention at served models' shapes, timed through the same
// kernel entry points lowering selects (lower.cc's attention member choice):
// the common-head MMA for D64-D192 and one-group D256, group2 MMA for D256 at
// two query heads a KV head, the grouped MMA otherwise. Shapes come from a
// file of lines `name D DV HQ HKV ROWS CELLS WINDOW SINKS [LAYERS]`, the chunk's rows
// ending at the last cell (bottom-right causal), WINDOW 0 for full causal, -1 for no mask (every
// cell visible), SINKS 1 for per-head F32 sinks; the mask is an F16 [cells, rows padded to 32]
// plane as the framework builds it; LAYERS (XM2c), the step's nodes on that mask, adds the
// fa2-layers (each classifies) and fa2-shared (the first classifies) arms, per node. The fa2
// arms take the tile the product would (XM2d: D256's by the grid against this device's
// multiprocessors, fa2::TileFor). F32 Q, F16
// K/V, F32 accumulation. Median of N samples after two warmups, each after a 512 MiB L2-displacing
// write; prints `name,llmp,median,min,max,tflops,kernel` where TFLOP/s count only the visible (row,
// cell) pairs (QK and PV), as ref_attention.py does. Synthetic operands; correctness is the
// operation tests' job. Usage: llmp_prefill_attention_bench SHAPES [REPEATS]

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <print>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/fa2_prefill.h"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
using llmp::base::Bytes;

constexpr std::size_t kScratch = std::size_t{512} << 20U;
constexpr std::size_t kFlush = std::size_t{512} << 20U;

void Check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::println(stderr, "CUDA: {}", cudaGetErrorString(result));
    std::abort();
  }
}

struct Shape {
  std::string name;
  int d = 0, dv = 0, hq = 0, hkv = 0, rows = 0, cells = 0, window = 0;
  bool sinks = false;
  int layers = 0;  // XM2c: layers on the mask (an optional tenth field)
};

// The device's compute capability as major * 10 + minor (fa2_prefill.h).
int Capability() {
  cudaDeviceProp prop{};
  Check(cudaGetDeviceProperties(&prop, 0));
  return prop.major * 10 + prop.minor;
}

int Multiprocessors() {
  cudaDeviceProp prop{};
  Check(cudaGetDeviceProperties(&prop, 0));
  return prop.multiProcessorCount;
}

double VisiblePairs(const Shape& s) {
  if (s.window < 0) return static_cast<double>(s.rows) * s.cells;  // no mask
  const std::int64_t off = s.cells - s.rows;
  double total = 0;
  for (std::int64_t r = 0; r < s.rows; ++r) {
    const std::int64_t hi = off + r + 1;
    const std::int64_t lo = s.window > 0 ? std::max<std::int64_t>(0, hi - s.window) : 0;
    total += static_cast<double>(hi - lo);
  }
  return total;
}

class Fixture {
 public:
  Fixture() {
    execution_ = std::move(llmp::providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    native_ = static_cast<cudaStream_t>(execution_->Submission(stream_).value().handle);
    auto* scratch = Allocate(kScratch);
    flush_ = Allocate(kFlush);
    launch_ = kg::LaunchContext::Create(
                  0, *execution_, stream_,
                  {.base = reinterpret_cast<std::uintptr_t>(scratch), .size = Bytes(kScratch)})
                  .value();
    Check(cudaEventCreate(&start_));
    Check(cudaEventCreate(&stop_));
  }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;
  Fixture(Fixture&&) = delete;
  Fixture& operator=(Fixture&&) = delete;
  ~Fixture() {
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
    for (void* memory : allocations_) Check(cudaFree(memory));
    if (!execution_->DestroyStream(stream_)) std::abort();
  }
  void* Allocate(std::size_t bytes) {
    void* memory = nullptr;
    Check(cudaMalloc(&memory, bytes));
    allocations_.push_back(memory);
    return memory;
  }
  template <class T>
  ggml_tensor* Place(ggml_tensor* tensor, const std::vector<T>& values) {
    void* memory = Allocate(ggml_nbytes(tensor));
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(memory));
    Check(cudaMemcpy(memory, values.data(), ggml_nbytes(tensor), cudaMemcpyHostToDevice));
    return tensor;
  }
  ggml_tensor* Place(ggml_tensor* tensor) {
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(Allocate(ggml_nbytes(tensor))));
    return tensor;
  }
  kg::LaunchContext& launch() { return *launch_; }
  cudaStream_t native() const { return native_; }
  void* flush() const { return flush_; }
  cudaEvent_t start() const { return start_; }
  cudaEvent_t stop() const { return stop_; }
  // XM2c: `layers` launches a sample, each after its own L2-displacing
  // write (as other layers' weights displace it between a step's attention
  // nodes), timed alone and summed; the median, min and max of the sums.
  std::array<float, 3> MeasureLayers(int repeats, int layers, const std::function<bool(int)>& arm) {
    std::vector<float> samples;
    for (int sample = -2; sample < repeats; ++sample) {
      float total = 0;
      for (int layer = 0; layer < layers; ++layer) {
        Check(cudaMemsetAsync(flush_, 0, kFlush, native_));
        Check(cudaEventRecord(start_, native_));
        if (!arm(layer)) return {-1, -1, -1};
        Check(cudaEventRecord(stop_, native_));
        Check(cudaEventSynchronize(stop_));
        float ms = 0;
        Check(cudaEventElapsedTime(&ms, start_, stop_));
        total += ms;
      }
      if (sample >= 0) samples.push_back(total);
    }
    std::ranges::sort(samples);
    return {samples[samples.size() / 2], samples.front(), samples.back()};
  }

  // Median, min, max in ms.
  std::array<float, 3> Measure(int repeats, const std::function<bool()>& arm) {
    std::vector<float> samples;
    for (int sample = -2; sample < repeats; ++sample) {
      Check(cudaMemsetAsync(flush_, 0, kFlush, native_));
      Check(cudaEventRecord(start_, native_));
      if (!arm()) return {-1, -1, -1};
      Check(cudaEventRecord(stop_, native_));
      Check(cudaEventSynchronize(stop_));
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, start_, stop_));
      if (sample >= 0) samples.push_back(ms);
    }
    std::ranges::sort(samples);
    return {samples[samples.size() / 2], samples.front(), samples.back()};
  }

 private:
  std::unique_ptr<llmp::providers::DeviceExecution> execution_;
  llmp::providers::StreamId stream_;
  cudaStream_t native_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
  void* flush_ = nullptr;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::vector<void*> allocations_;
};

std::vector<float> Random(std::size_t size, float scale, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> values(size);
  for (auto& v : values) v = dist(rng);
  return values;
}

std::vector<ggml_fp16_t> Halves(const std::vector<float>& values) {
  std::vector<ggml_fp16_t> out(values.size());
  std::ranges::transform(values, out.begin(), ggml_fp32_to_fp16);
  return out;
}

void Run(Fixture& f, const Shape& s, int repeats, bool screen_0026) {
  auto arena = kg::TensorArena::Create(16).value();
  auto* c = arena.context();
  std::mt19937 rng(1);
  const auto sz = [](auto... n) { return (static_cast<std::size_t>(n) * ...); };
  auto* q = f.Place(ggml_new_tensor_4d(c, GGML_TYPE_F32, s.d, s.rows, s.hq, 1),
                    Random(sz(s.d, s.rows, s.hq), 0.5f, rng));
  auto* k = f.Place(ggml_new_tensor_4d(c, GGML_TYPE_F16, s.d, s.cells, s.hkv, 1),
                    Halves(Random(sz(s.d, s.cells, s.hkv), 0.5f, rng)));
  ggml_tensor* v = nullptr;
  if (s.d == 576 && s.dv == 512) {
    // MLA D576/512 requires V to be a view of K's first 512 columns.
    v = ggml_view_4d(c, k, s.dv, s.cells, s.hkv, 1, k->nb[1], k->nb[2], k->nb[3], 0);
  } else {
    v = f.Place(ggml_new_tensor_4d(c, GGML_TYPE_F16, s.dv, s.cells, s.hkv, 1),
                Halves(Random(sz(s.dv, s.cells, s.hkv), 0.5f, rng)));
  }
  const int mask_rows = (s.rows + 31) / 32 * 32;
  std::vector<float> mask(sz(s.cells, mask_rows), -std::numeric_limits<float>::infinity());
  if (s.window == -2) {
    // Non-causal full-visible mask (every cell visible, padded rows -inf).
    for (int r = 0; r < s.rows; ++r) {
      for (int cell = 0; cell < s.cells; ++cell)
        mask[sz(r, s.cells) + static_cast<std::size_t>(cell)] = 0;
    }
  } else {
    const int off = s.cells - s.rows;
    for (int r = 0; r < s.rows; ++r) {
      const int hi = off + r + 1;
      const int lo = s.window > 0 ? std::max(0, hi - s.window) : 0;
      for (int cell = lo; cell < hi; ++cell)
        mask[sz(r, s.cells) + static_cast<std::size_t>(cell)] = 0;
    }
  }
  ggml_tensor* m = nullptr;
  if (s.window >= 0 || s.window == -2)
    m = f.Place(ggml_new_tensor_4d(c, GGML_TYPE_F16, s.cells, mask_rows, 1, 1), Halves(mask));
  auto* node =
      f.Place(ggml_flash_attn_ext(c, q, k, v, m, 1.0f / std::sqrt(static_cast<float>(s.d)), 0, 0));
  ggml_prec_set_acc(node, GGML_PREC_F32);
  if (s.window >= 0) kg::SetFlashAttnCausalMask(node);
  if (s.sinks) {
    auto* sinks = f.Place(ggml_new_tensor_1d(c, GGML_TYPE_F32, s.hq), Random(sz(s.hq), 1.0f, rng));
    ggml_flash_attn_ext_set_sinks(node, sinks);
  }
  const bool mla = s.d == 576 || s.d == 320;
  const bool common = !mla && (s.d != 256 || s.hq == s.hkv) && s.d != 512;
  const bool gqa2 = !mla && s.d == 256 && s.hq == 2 * s.hkv;
  std::string kernel = mla ? "mma_mla" : common ? "mma_common" : gqa2 ? "mma_gqa2" : "mma";
  auto plan = mla      ? kg::PlanFlashAttnMmaMla(f.launch(), node)
              : common ? kg::PlanFlashAttnMmaCommon(f.launch(), node)
              : gqa2   ? kg::PlanFlashAttnMmaGqa2(f.launch(), node)
                       : kg::PlanFlashAttnMma(f.launch(), node, false);
  if (!plan) {
    std::println("{},llmp,ERR,{}", s.name, plan.error().detail);
    return;
  }
  kernel += "/g" + std::to_string(plan->group) + "c" + std::to_string(plan->columns) +
            (plan->mask_prepass ? "p" : "") + "b" + std::to_string(plan->blocks);
  const auto run_once = [&]() {
    const auto r = mla      ? kg::FlashAttnMmaMla(f.launch(), node)
                   : common ? kg::FlashAttnMmaCommon(f.launch(), node)
                   : gqa2   ? kg::FlashAttnMmaGqa2(f.launch(), node)
                            : kg::FlashAttnMma(f.launch(), node);
    if (!r) std::println("{},llmp,ERR,{}", s.name, r.error().detail);
    return r.has_value();
  };
  if (screen_0026) {
    // Alternated stream-K (op_params[9]=0) vs whole-tile (op_params[9]=1) on the same tensors.
    std::vector<float> sk_ms, wt_ms;
    for (int sample = -2; sample < repeats; ++sample) {
      for (int arm = 0; arm < 2; ++arm) {
        const bool whole = ((sample + arm) & 1) != 0;
        node->op_params[kg::kFlashAttnCausalMaskParam] = whole ? 1 : 0;
        Check(cudaMemsetAsync(f.flush(), 0, kFlush, f.native()));
        Check(cudaEventRecord(f.start(), f.native()));
        if (!run_once()) return;
        Check(cudaEventRecord(f.stop(), f.native()));
        Check(cudaEventSynchronize(f.stop()));
        float ms = 0;
        Check(cudaEventElapsedTime(&ms, f.start(), f.stop()));
        if (sample >= 0) (whole ? wt_ms : sk_ms).push_back(ms);
      }
    }
    std::ranges::sort(sk_ms);
    std::ranges::sort(wt_ms);
    const float sk_med = sk_ms[sk_ms.size() / 2];
    const float wt_med = wt_ms[wt_ms.size() / 2];
    const float speedup = sk_med / wt_med;
    const bool disjoint = wt_ms.back() < sk_ms.front() || sk_ms.back() < wt_ms.front();
    std::println(
        "{},screen0026,sk={:.4f}[{:.4f}-{:.4f}],wt={:.4f}[{:.4f}-{:.4f}],ratio={:.4f}x,{},{}",
        s.name, sk_med, sk_ms.front(), sk_ms.back(), wt_med, wt_ms.front(), wt_ms.back(), speedup,
        disjoint ? "DISJOINT" : "OVERLAP", kernel);
    std::fflush(stdout);
    return;
  }
  const auto t = f.Measure(repeats, run_once);
  const double flops = 2.0 * (s.d + s.dv) * s.hq * VisiblePairs(s);
  if (t[0] >= 0) {
    std::println("{},llmp,{:.4f},{:.4f},{:.4f},{:.2f},{}", s.name, t[0], t[1], t[2],
                 flops / t[0] / 1e9, kernel);
  }
  // XM2's FA2-class kernel, where its check takes the node.
  if (kg::PlanFlashAttnFa2(f.launch(), node)) {
    const auto u = f.Measure(repeats, [&] {
      const auto r = kg::FlashAttnFa2(f.launch(), node);
      if (!r) std::println("{},fa2-llmp,ERR,{}", s.name, r.error().detail);
      return r.has_value();
    });
    if (u[0] >= 0) {
      std::println("{},fa2-llmp,{:.4f},{:.4f},{:.4f},{:.2f},fa2", s.name, u[0], u[1], u[2],
                   flops / u[0] / 1e9);
    }
    // The attention alone, its mask classification computed once beforehand
    // (XM2b: what a classification shared by a step's layers leaves).
    if (m != nullptr) {
      const kg::fa2::Tile tile =
          kg::fa2::TileFor(s.d, Capability(), Multiprocessors(), s.rows, s.hq, true);
      auto* classes = static_cast<std::uint32_t*>(
          f.Allocate(std::max<std::size_t>(1, kg::fa2::TileClassBytes(tile, s.rows, s.cells, 1))));
      kg::fa2::Args a;
      a.q = static_cast<const float*>(q->data);
      a.k = k->data;
      a.v = v->data;
      a.mask = m->data;
      a.sinks = node->src[4] != nullptr ? static_cast<const float*>(node->src[4]->data) : nullptr;
      a.o = static_cast<float*>(node->data);
      a.classes = classes;
      a.q_row = static_cast<std::int64_t>(q->nb[1] / sizeof(float));
      a.q_head = static_cast<std::int64_t>(q->nb[2] / sizeof(float));
      a.k_row = static_cast<std::int64_t>(k->nb[1] / 2);
      a.k_head = static_cast<std::int64_t>(k->nb[2] / 2);
      a.v_row = static_cast<std::int64_t>(v->nb[1] / 2);
      a.v_head = static_cast<std::int64_t>(v->nb[2] / 2);
      a.mask_row = static_cast<std::int64_t>(m->nb[1] / 2);
      a.o_head = static_cast<std::int64_t>(node->nb[1] / sizeof(float));
      a.o_row = static_cast<std::int64_t>(node->nb[2] / sizeof(float));
      a.rows = s.rows;
      a.cells = s.cells;
      a.heads = s.hq;
      a.kv_heads = s.hkv;
      a.scale = 1.0f / std::sqrt(static_cast<float>(s.d));
      const int cc = Capability();
      const int sms = Multiprocessors();
      if (!kg::fa2::Launch(a, s.d, cc, sms, f.native())) std::abort();
      a.classes_ready = true;
      const auto w =
          f.Measure(repeats, [&] { return kg::fa2::Launch(a, s.d, cc, sms, f.native()); });
      if (w[0] >= 0) {
        std::println("{},fa2-fwd,{:.4f},{:.4f},{:.4f},{:.2f},fa2", s.name, w[0], w[1], w[2],
                     flops / w[0] / 1e9);
      }
      // XM2c: a step's `layers` nodes on this mask as the shared plan runs
      // them (the first classifies, the others read its classes) and as
      // main's did (each classifies), per node.
      if (s.layers > 1) {
        const auto layered = [&](bool shared) {
          return f.MeasureLayers(repeats, s.layers, [&](int layer) {
            a.classes_ready = shared && layer != 0;
            return kg::fa2::Launch(a, s.d, cc, sms, f.native());
          });
        };
        const auto per_layer = layered(false);
        const auto shared = layered(true);
        for (const auto& [arm, x] : {std::pair{"fa2-layers", per_layer}, {"fa2-shared", shared}}) {
          if (x[0] < 0) continue;
          const float n = static_cast<float>(s.layers);
          std::println("{},{},{:.4f},{:.4f},{:.4f},{:.2f},fa2 x{}", s.name, arm, x[0] / n, x[1] / n,
                       x[2] / n, flops * n / x[0] / 1e9, s.layers);
        }
      }
    }
  } else {
    std::println("{},fa2-llmp,ERR,{}", s.name,
                 kg::PlanFlashAttnFa2(f.launch(), node).error().detail);
  }
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::println(stderr, "usage: llmp_prefill_attention_bench SHAPES [REPEATS] [--screen-0026]");
    return 2;
  }
  int repeats = 9;
  bool screen_0026 = false;
  for (int i = 2; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--screen-0026") {
      screen_0026 = true;
    } else {
      repeats = std::atoi(argv[i]);
    }
  }
  std::ifstream in(argv[1]);
  std::string line;
  while (std::getline(in, line)) {
    if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
    std::istringstream fields(line);
    Shape s;
    int sinks = 0;
    if (!(fields >> s.name >> s.d >> s.dv >> s.hq >> s.hkv >> s.rows >> s.cells >> s.window >>
          sinks))
      continue;
    s.sinks = sinks != 0;
    if (!(fields >> s.layers)) s.layers = 0;
    Fixture f;  // per shape, so operands do not accumulate
    Run(f, s, repeats, screen_0026);
  }
  return 0;
}
