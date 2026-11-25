// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Decode-row screen of the EXL3 packed products' launch plans (slice D2f-1c,
// docs/experiments/m35-d2f1c/). For each case (codebook, rate, k, n, output)
// given on the command line and each decode row count, it times every plan
// the generic source could launch for one product on the same operands:
// the GEMV at both configurations (where compiled and admitted) and the GEMM
// at every 16-row tile shape that divides, over grids of 2, 4, ... blocks up
// to the kernel's co-resident limit and the shape's slice count. It reports
// each plan's time and marks the one the generic source launches today (the
// GEMV where upstream's heuristic takes it, else DefaultGemmPlan). Every
// timed plan's output must be within 2^-7 relative RMS of the first plan's
// (each is within 2^-8 of the exact product, exl3_trellis_test), or the
// screen stops: a timed launch is a correct one.
//
//   llmp_exl3_decode_screen [--rows 1,2,4] CASE...
//   CASE = codebook:bits:k:n:output, codebook mcg|mul1|3inst, output f16|f32
//
// SCREEN_PAIR=1 times only the current plan, and for F32 outputs the gate
// and up of one input as two such launches against one exl3_mgemm_kernel
// at DefaultMultiGemmPlan (slice Q35-C6, docs/experiments/m35-q35c6/).
// SCREEN_CHECK_ONLY=1 keeps the GEMV configurations and each GEMM tile's
// 48-block grid only; SCREEN_BATCHES=N times N batches instead of 5 (slice
// X3K2, docs/experiments/m35-x3k2/: a precise A/B of those few plans).
//
// Decode reads each weight once per step from memory, never from L2, so
// each plan's launches rotate over enough copies of the weights (random
// trellis words, real EXL3 operands: every word decodes) to span at least
// 256 MiB. No checkpoint or model quality is measured here.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <memory>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "format/tensor_format.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/validate.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace ex = llmp::kernels::exl3;
namespace pr = llmp::providers;
using llmp::format::Codebook;

void Require(bool ok, std::string_view what) {
  if (!ok) {
    std::println(stderr, "failed: {}", what);
    std::exit(1);
  }
}
void Cuda(cudaError_t result) { Require(result == cudaSuccess, cudaGetErrorString(result)); }
void Launch(const std::expected<void, ex::KernelFailure>& result) {
  if (!result) Require(false, result.error().detail);
}

class Buffer {
 public:
  explicit Buffer(std::size_t bytes) : bytes_(bytes) { Cuda(cudaMalloc(&ptr_, bytes)); }
  template <typename T>
  explicit Buffer(const std::vector<T>& values) : Buffer(values.size() * sizeof(T)) {
    Cuda(cudaMemcpy(ptr_, values.data(), bytes_, cudaMemcpyHostToDevice));
  }
  ~Buffer() { Cuda(cudaFree(ptr_)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  std::uint64_t address() const { return reinterpret_cast<std::uint64_t>(ptr_); }
  std::vector<std::uint8_t> Read() const {
    std::vector<std::uint8_t> values(bytes_);
    Cuda(cudaMemcpy(values.data(), ptr_, bytes_, cudaMemcpyDeviceToHost));
    return values;
  }

 private:
  void* ptr_ = nullptr;
  std::size_t bytes_ = 0;
};

std::vector<std::uint16_t> Halves(std::size_t count, std::uint32_t seed) {
  std::vector<std::uint16_t> values(count);
  for (auto& value : values) {
    seed = seed * 1664525U + 1013904223U;
    value = static_cast<std::uint16_t>(0x3400U | (seed & 0x83ffU));
  }
  return values;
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

struct Case {
  Codebook codebook = Codebook::kNone;
  int bits = 0, k = 0, n = 0;
  bool half_bit = false;
  ex::Output output = ex::Output::kF32;
  std::string text;
};

std::optional<Case> ParseCase(std::string_view text) {
  std::vector<std::string> parts;
  std::string part;
  for (const char c : text) {
    if (c == ':') {
      parts.push_back(part);
      part.clear();
    } else {
      part += c;
    }
  }
  parts.push_back(part);
  if (parts.size() != 5) return std::nullopt;
  Case c{.text = std::string(text)};
  if (parts[0] == "mcg")
    c.codebook = Codebook::kMcg;
  else if (parts[0] == "mul1")
    c.codebook = Codebook::kMul1;
  else if (parts[0] == "3inst")
    c.codebook = Codebook::k3Inst;
  else
    return std::nullopt;
  if (parts[1].ends_with(".5")) {
    c.half_bit = true;
    c.bits = std::atoi(parts[1].substr(0, parts[1].size() - 2).c_str());
  } else {
    c.bits = std::atoi(parts[1].c_str());
  }
  c.k = std::atoi(parts[2].c_str());
  c.n = std::atoi(parts[3].c_str());
  if (parts[4] == "f16")
    c.output = ex::Output::kF16;
  else if (parts[4] != "f32")
    return std::nullopt;
  return c;
}

std::vector<int> ParseList(std::string_view text) {
  std::vector<int> values;
  int value = 0;
  bool any = false;
  for (const char c : text) {
    if (c == ',') {
      if (any) values.push_back(value);
      value = 0;
      any = false;
    } else {
      value = value * 10 + (c - '0');
      any = true;
    }
  }
  if (any) values.push_back(value);
  return values;
}

std::vector<float> Floats(const Buffer& y, ex::Output output, std::size_t count) {
  const auto raw = y.Read();
  std::vector<float> out(count);
  if (output == ex::Output::kF32) {
    const auto* f = reinterpret_cast<const float*>(raw.data());
    for (std::size_t i = 0; i < count; ++i) out[i] = f[i];
  } else {
    const auto* h = reinterpret_cast<const __half*>(raw.data());
    for (std::size_t i = 0; i < count; ++i) out[i] = __half2float(h[i]);
  }
  return out;
}

double RelativeRms(const std::vector<float>& got, const std::vector<float>& want) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    Require(std::isfinite(got[i]), "finite output");
    const double d = static_cast<double>(got[i]) - want[i];
    num += d * d;
    den += static_cast<double>(want[i]) * want[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

struct Plan {
  bool gemv = false;
  int shape = 0;  // GEMM shape, or GEMV config
  int blocks = 0;
  bool current = false;
  std::vector<double> times;
};
}  // namespace

int main(int argc, char** argv) {
  // SCREEN_BATCHES raises the batch count for a precise A/B of a few plans (slice X3K2).
  const int kBatches = std::getenv("SCREEN_BATCHES") != nullptr
                           ? std::max(1, std::atoi(std::getenv("SCREEN_BATCHES")))
                           : 5;
  constexpr int kRepeats = 40;
  constexpr double kMaxRelativeRms = 0x1p-7;
  constexpr std::uint64_t kSpan = 256ULL << 20;
  std::vector<int> rows_list{1, 2, 4};
  const bool pair = std::getenv("SCREEN_PAIR") != nullptr;
  std::vector<Case> cases;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--rows" && i + 1 < argc) {
      rows_list = ParseList(argv[++i]);
      continue;
    }
    const auto c = ParseCase(arg);
    Require(c.has_value(), "case codebook:bits:k:n:f16|f32");
    cases.push_back(*c);
  }
  Require(!cases.empty() && !rows_list.empty(), "at least one case and row count");
  Cuda(cudaSetDevice(0));
  cudaDeviceProp prop{};
  Cuda(cudaGetDeviceProperties(&prop, 0));
  std::println("# exl3_decode_screen v1 device={},sm={}{},sms={},batches={},repeats={},span={}MiB",
               prop.name, prop.major, prop.minor, prop.multiProcessorCount, kBatches, kRepeats,
               kSpan >> 20);
  auto opened = pr::cuda::OpenDeviceExecution(0);
  Require(opened.has_value(), "open execution");
  auto execution = std::move(*opened);
  const auto stream = execution->CreateStream();
  Require(stream.has_value(), "create stream");
  const Buffer locks(ex::kLockBytes);
  auto created = ex::LaunchContext::Create(0, *execution, *stream, locks.address());
  Require(created.has_value(), "create launch context");
  auto launch = std::move(*created);
  auto capacity = ex::QueryPackedCapacity(0);
  Require(capacity.has_value(), "query packed capacity");
  std::println("case,rows,plan,shape_or_config,blocks,current,us_median,us_min,us_max");
  for (const auto& c : cases) {
    Require(ex::RateCompiled(c.codebook, c.bits, c.half_bit), "rate compiled");
    const ex::Weights shape_only{
        .k = c.k, .n = c.n, .bits = c.bits, .codebook = c.codebook, .half_bit = c.half_bit};
    const auto bytes = ex::TrellisBytes(shape_only);
    const int copies = static_cast<int>(std::max<std::uint64_t>(2, (kSpan + bytes - 1) / bytes));
    std::vector<std::unique_ptr<Buffer>> codes;
    std::uint32_t seed = 7919U;
    for (int i = 0; i < copies; ++i) {
      std::vector<std::uint32_t> words(bytes / 4);
      for (auto& word : words) {
        seed = seed * 1664525U + 1013904223U;
        word = seed;
      }
      codes.push_back(std::make_unique<Buffer>(words));
    }
    const Buffer suh(Halves(static_cast<unsigned>(c.k), 17)),
        svh(Halves(static_cast<unsigned>(c.n), 41));
    for (const int rows : rows_list) {
      const auto elements = static_cast<std::size_t>(rows) * static_cast<unsigned>(c.k);
      const Buffer input(Halves(elements, 101U + static_cast<unsigned>(rows))),
          scratch(elements * 2), y(static_cast<std::size_t>(rows) * static_cast<unsigned>(c.n) * 4);
      const auto operands = [&](int copy) {
        ex::Weights weights = shape_only;
        weights.trellis = codes[static_cast<std::size_t>(copy)]->address();
        weights.suh = suh.address();
        weights.svh = svh.address();
        return ex::LinearOperands{.weights = weights,
                                  .x = input.address(),
                                  .a_had = scratch.address(),
                                  .y = y.address(),
                                  .output = c.output,
                                  .m = rows};
      };
      // What the generic source launches today: upstream's GEMV where its
      // heuristic takes it and the device keeps it (DeviceDeclinesGemv), else
      // DefaultGemmPlan.
      std::optional<ex::GemvPlan> current_gemv;
      if (ex::GemvRateCompiled(c.codebook, c.bits, c.half_bit)) {
        auto narrow = launch->GemvCoresident(c.codebook, c.bits, c.output, rows, 0);
        auto wide = launch->GemvCoresident(c.codebook, c.bits, c.output, rows, 1);
        Require(narrow.has_value() && wide.has_value(), "GEMV coresident");
        current_gemv = ex::DeviceGemvPlan(capacity->arch, c.codebook, rows, c.k, c.n, c.bits,
                                          *narrow, *wide, c.half_bit);
      }
      const auto current_gemm = ex::DefaultGemmPlan(c.codebook, *capacity, rows, c.k, c.n, c.bits,
                                                    c.output, false, c.half_bit, false);
      Require(current_gemm.has_value(), "default GEMM plan");
      std::vector<Plan> plans;
      if (ex::GemvRateCompiled(c.codebook, c.bits, c.half_bit) && rows <= ex::kGemvMaxRows) {
        for (const int config : {0, 1}) {
          if (c.n % ex::GemvColumns(config)) continue;
          auto resident = launch->GemvCoresident(c.codebook, c.bits, c.output, rows, config);
          if (!resident || *resident < 1) continue;
          const int blocks = std::min(c.n / ex::GemvColumns(config), *resident);
          plans.push_back({.gemv = true,
                           .shape = config,
                           .blocks = blocks,
                           .current = current_gemv && current_gemv->config == config &&
                                      current_gemv->blocks == blocks,
                           .times = {}});
        }
      }
      for (int shape = 1; shape <= ex::kShapes; ++shape) {
        const auto at = static_cast<std::size_t>(shape);
        if (ex::kTileM[at] != 16 || c.k % ex::kTileK[at] || c.n % ex::kTileN[at]) continue;
        auto resident = launch->GemmCoresident(c.codebook, c.bits, shape, c.output, c.half_bit);
        if (!resident || *resident < 1) continue;
        const int slices = (c.k / ex::kTileK[at]) * (c.n / ex::kTileN[at]);
        const int most = std::min(*resident, slices);
        std::vector<int> grids;
        for (int blocks = 2; blocks < most; blocks += 2) grids.push_back(blocks);
        grids.push_back(most);
        for (const int blocks : grids)
          plans.push_back({.gemv = false,
                           .shape = shape,
                           .blocks = blocks,
                           .current = !current_gemv && current_gemm->shape == shape &&
                                      current_gemm->blocks == blocks,
                           .times = {}});
      }
      int copy = 0;
      const auto run = [&](const Plan& plan) {
        const auto ops = operands(copy);
        copy = (copy + 1) % copies;
        if (plan.gemv)
          Launch(launch->Gemv(ops, {.config = plan.shape, .blocks = plan.blocks}));
        else
          Launch(launch->Gemm(ops, {.shape = plan.shape, .blocks = plan.blocks}));
      };
      std::vector<float> reference;
      const auto count = static_cast<std::size_t>(rows) * static_cast<unsigned>(c.n);
      // The reference is the current plan's output; a plan whose output
      // differs is reported and not timed.
      std::ranges::stable_partition(plans, [](const Plan& plan) { return plan.current; });
      Require(!plans.empty() && plans.front().current, "the current plan is among the timed ones");
      if (pair) std::erase_if(plans, [](const Plan& plan) { return !plan.current; });
      if (std::getenv("SCREEN_CHECK_ONLY") != nullptr) {
        std::erase_if(plans, [](const Plan& plan) {
          return !plan.gemv && plan.blocks != 48 && !plan.current;
        });
      }
      std::vector<Plan> valid;
      for (auto& plan : plans) {
        copy = 0;
        // NaN in every output word first, so a plan that writes only part
        // of the output cannot pass on the previous plan's results (the
        // kernels write C whole and never read it first).
        Cuda(cudaMemset(reinterpret_cast<void*>(y.address()), 0xFF,
                        static_cast<std::size_t>(rows) * static_cast<unsigned>(c.n) * 4));
        // cudaMemset may return before it completes, and the provider stream does not
        // wait for the legacy stream: finish it before the plan launches.
        Cuda(cudaDeviceSynchronize());
        run(plan);
        Cuda(cudaDeviceSynchronize());
        const auto got = Floats(y, c.output, count);
        const auto unwritten =
            std::ranges::count_if(got, [](float v) { return !std::isfinite(v); });
        if (unwritten != 0) {
          std::println("{},{},{},{},{},wrong,{} of {} outputs not finite", c.text, rows,
                       plan.gemv ? "gemv" : "gemm", plan.shape, plan.blocks, unwritten, count);
          std::fflush(stdout);
          continue;
        }
        if (reference.empty()) reference = got;
        const double rel = RelativeRms(got, reference);
        if (rel > kMaxRelativeRms) {
          std::println("{},{},{},{},{},wrong,relative RMS {:.3g}", c.text, rows,
                       plan.gemv ? "gemv" : "gemm", plan.shape, plan.blocks, rel);
          continue;
        }
        valid.push_back(std::move(plan));
      }
      plans = std::move(valid);
      for (const auto& plan : plans)
        for (int warm = 0; warm < 2; ++warm) run(plan);
      cudaEvent_t start, end;
      Cuda(cudaEventCreate(&start));
      Cuda(cudaEventCreate(&end));
      auto submission = execution->Submission(*stream);
      Require(submission.has_value(), "stream submission");
      auto* native = static_cast<cudaStream_t>(submission->handle);
      for (int batch = 0; batch < kBatches; ++batch) {
        for (std::size_t i = 0; i < plans.size(); ++i) {
          auto& plan = plans[batch % 2 == 0 ? i : plans.size() - 1 - i];
          Cuda(cudaEventRecord(start, native));
          for (int r = 0; r < kRepeats; ++r) run(plan);
          Cuda(cudaEventRecord(end, native));
          Cuda(cudaEventSynchronize(end));
          float ms = 0;
          Cuda(cudaEventElapsedTime(&ms, start, end));
          plan.times.push_back(1000.0 * ms / kRepeats);
        }
      }
      // SCREEN_PAIR (slice Q35-C6): the gate and up of one input as the
      // planner runs them today (two launches of the current plan over two
      // weights) against upstream's fused gate/up, one exl3_mgemm_kernel at
      // the generic source's DefaultMultiGemmPlan. The fused second output
      // must match the second product alone within the same bound; then the
      // two arms are timed alternately over rotating weight pairs.
      if (pair && c.output == ex::Output::kF32 && !plans.empty() && plans.front().current) {
        const auto multi_plan =
            ex::DefaultMultiGemmPlan(c.codebook, *capacity, rows, c.k, c.n, c.bits, c.output);
        Require(multi_plan.has_value(), "default multi-GEMM plan");
        const Plan current = plans.front();
        const int pairs = copies / 2;
        const auto weights_of = [&](int index) {
          ex::Weights w = shape_only;
          w.trellis = codes[static_cast<std::size_t>(index)]->address();
          w.suh = suh.address();
          w.svh = svh.address();
          return w;
        };
        std::vector<std::unique_ptr<Buffer>> tables;
        for (int p = 0; p < pairs; ++p) {
          const auto t = ex::MultiGemmTables(weights_of(2 * p), weights_of((2 * p) + 1));
          tables.push_back(
              std::make_unique<Buffer>(std::vector<std::uint64_t>(t.begin(), t.end())));
        }
        const Buffer multi_scratch(2 * elements * 2),
            multi_y(2 * static_cast<std::size_t>(rows) * static_cast<unsigned>(c.n) * 4);
        int at = 0;
        const auto run_two = [&]() {
          for (int half = 0; half < 2; ++half) {
            const auto ops = operands((2 * at) + half);
            if (current.gemv)
              Launch(launch->Gemv(ops, {.config = current.shape, .blocks = current.blocks}));
            else
              Launch(launch->Gemm(ops, {.shape = current.shape, .blocks = current.blocks}));
          }
          at = (at + 1) % pairs;
        };
        const auto run_multi = [&]() {
          const std::uint64_t table = tables[static_cast<std::size_t>(at)]->address();
          const ex::MultiLinearOperands ops{
              .first = weights_of(2 * at),
              .second = weights_of((2 * at) + 1),
              .trellis_table = table,
              .suh_table = table + 16,
              .svh_table = table + 32,
              .written = ex::MultiGemmTables(weights_of(2 * at), weights_of((2 * at) + 1)),
              .x = input.address(),
              .a_had = multi_scratch.address(),
              .y = multi_y.address(),
              .output = c.output,
              .m = rows};
          Launch(launch->MultiGemm(ops, *multi_plan));
          at = (at + 1) % pairs;
        };
        // y holds the second product of pair 0 after run_two.
        at = 0;
        Cuda(cudaDeviceSynchronize());
        run_two();
        Cuda(cudaDeviceSynchronize());
        const auto want = Floats(y, c.output, count);
        at = 0;
        run_multi();
        Cuda(cudaDeviceSynchronize());
        const auto both = Floats(multi_y, c.output, 2 * count);
        const std::vector<float> got(both.begin() + static_cast<std::ptrdiff_t>(count), both.end());
        const double rel = RelativeRms(got, want);
        Require(rel <= kMaxRelativeRms, "the multi-GEMM's second output differs");
        for (int warm = 0; warm < 2; ++warm) {
          run_two();
          run_multi();
        }
        auto pair_submission = execution->Submission(*stream);
        Require(pair_submission.has_value(), "stream submission");
        auto* pair_native = static_cast<cudaStream_t>(pair_submission->handle);
        std::vector<double> two_times, multi_times;
        for (int batch = 0; batch < 2 * kBatches; ++batch) {
          for (int arm = 0; arm < 2; ++arm) {
            const bool multi = (arm + batch) % 2 == 1;
            Cuda(cudaEventRecord(start, pair_native));
            for (int r = 0; r < kRepeats; ++r) multi ? run_multi() : run_two();
            Cuda(cudaEventRecord(end, pair_native));
            Cuda(cudaEventSynchronize(end));
            float ms = 0;
            Cuda(cudaEventElapsedTime(&ms, start, end));
            (multi ? multi_times : two_times).push_back(1000.0 * ms / kRepeats);
          }
        }
        std::ranges::sort(two_times);
        std::ranges::sort(multi_times);
        std::println("{},{},pair_two,{},{},1,{:.2f},{:.2f},{:.2f}", c.text, rows, current.shape,
                     current.blocks, two_times[two_times.size() / 2], two_times.front(),
                     two_times.back());
        std::println("{},{},pair_mgemm,{}x{},{},0,{:.2f},{:.2f},{:.2f},rel {:.3g}", c.text, rows,
                     multi_plan->shape, multi_plan->concurrency, multi_plan->blocks,
                     multi_times[multi_times.size() / 2], multi_times.front(), multi_times.back(),
                     rel);
      }
      Cuda(cudaEventDestroy(start));
      Cuda(cudaEventDestroy(end));
      for (auto& plan : plans) {
        std::ranges::sort(plan.times);
        std::println("{},{},{},{},{},{},{:.2f},{:.2f},{:.2f}", c.text, rows,
                     plan.gemv ? "gemv" : "gemm", plan.shape, plan.blocks, plan.current ? 1 : 0,
                     plan.times[plan.times.size() / 2], plan.times.front(), plan.times.back());
      }
      Finish(*execution, *stream);
    }
  }
  Finish(*execution, *stream);
  launch.reset();
  Require(execution->DestroyStream(*stream).has_value(), "destroy stream");
}
