// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Prospective primitive/common operation comparison; no whole-model claim.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "base/bytes.h"
#include "base/sha256.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "ir/builder.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/lower.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "spec/mappings/gemma2.h"

namespace {
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;
namespace pl = llmp::planner;
using llmp::base::Bytes;
using llmp::format::Encoding;
constexpr int kNodes = 8, kReplays = 16, kWarmups = 3, kSamples = 7;
struct Case {
  std::uint64_t d, heads, kv, owners, rows, cells;
  float cap;
};
constexpr std::array<Case, 1> kCases{{{256, 8, 4, 4, 1, 512, 50}}};
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "corridor: {}", message);
  std::abort();
}
void Check(bool ok, std::string_view what) {
  if (!ok) Fail(what);
}
void Cuda(cudaError_t error) {
  if (error != cudaSuccess) Fail(cudaGetErrorString(error));
}
template <class T, class E>
T Must(std::expected<T, E> value) {
  if (!value) {
    if constexpr (requires { value.error().detail; })
      Fail(value.error().detail);
    else
      Fail("expected result");
  }
  if constexpr (!std::is_void_v<T>) return std::move(*value);
}
auto Dense(Encoding e, std::initializer_list<std::uint64_t> dims) {
  return ir::Dense(e, ir::ShapeOf(dims));
}
// The exact component pattern: joined Q -> per-owner views, real state roots,
// per-owner MaskBuild, attention, reshaped result rows, joined results.
void AssertProductionSelection(const Case& s, const llmp::execution::Registry& registry,
                               unsigned arch) {
  ir::Builder b;
  b.SetJoined();
  const auto q = b.Input(Dense(Encoding::kF32, {s.d, s.heads, s.rows * s.owners}));
  ir::TensorId joined;
  pl::StepShape shape;
  std::vector<ir::TensorId> masks;
  // BuildStep emits every mask before the attention groups and pads nonexact
  // mask rows to32, including one-row decode (components/step.cc).
  for (std::uint64_t o = 0; o < s.owners; ++o) {
    b.SetOwner(static_cast<std::uint8_t>(o));
    const auto pos = b.Input(Dense(Encoding::kI32, {s.rows}));
    const auto cells = b.Input(Dense(Encoding::kI32, {s.cells}));
    masks.push_back(b.MaskBuild(pos, cells, (s.rows + 31) / 32 * 32, {}));
  }
  for (std::uint64_t o = 0; o < s.owners; ++o) {
    b.SetOwner(static_cast<std::uint8_t>(o));
    const auto mask = masks[o];
    const auto queries = b.Permute(b.View(q, ir::ShapeOf({s.d, s.heads, s.rows}), b.tensor(q).nb,
                                          o * s.rows * b.tensor(q).nb[2]),
                                   {0, 2, 1, 3});
    std::array<ir::TensorId, 2> kv;
    for (std::uint16_t i = 0; i < 2; ++i) {
      const auto root = b.State(Dense(Encoding::kF16, {s.d, s.kv, s.cells}),
                                {.tensor = i, .segment = static_cast<std::uint8_t>(o)});
      kv[i] = b.Permute(b.View(root, ir::ShapeOf({s.d, s.kv, s.cells}), b.tensor(root).nb, 0),
                        {0, 2, 1, 3});
    }
    const auto a = b.Attention(queries, kv[0], kv[1], mask, {},
                               {.scale = 1, .softcap = s.cap, .accumulate = ir::Accumulate::kF32});
    const auto rows = b.Reshape(a, ir::ShapeOf({s.d * s.heads, s.rows}));
    b.SetJoined();
    joined = joined.valid() ? b.Concat(joined, rows, 1) : rows;
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(o),
                              .rows = static_cast<std::uint32_t>(s.rows),
                              .read_cells = static_cast<std::uint32_t>(s.cells),
                              .outputs = 1});
  }
  b.Output(joined);
  auto graph = Must(std::move(b).Finish());
  const auto& mapping = llmp::spec::mappings::Gemma2Mapping();
  auto policy = Must(pl::ParsePolicy(mapping.policies.front().text));
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan =
      Must(pl::Plan(graph.Clone(), registry, {.device_class = "corridor", .arch = arch}, policy,
                    {.staged = staged, .written = kg::WrittenBytes, .shape = &shape}));
  Check(std::ranges::count(plan.applied, "owner_attention", &pl::Applied::pattern) == 1,
        "production owner pattern absent");
  std::size_t selected = 0;
  for (const auto& step : plan.steps)
    selected += registry.at(step.implementation).name == kg::kFlashAttnOwnersCommonName;
  Check(selected == 1, "production common selection absent");
  std::println("{{\"event\":\"production_selection\",\"recipe\":\"{}\",\"prompts_alone\":{}}}",
               kg::kFlashAttnOwnersCommonName, false);
}
void Run(std::size_t index, bool common, std::string_view output_prefix) {
  const auto s = kCases[index];
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  auto probe =
      Must(kg::LaunchContext::Create(0, *execution, stream, {.base = 0, .size = Bytes(0)}));
  auto registry = Must(llmp::execution::Registry::Create(kg::Implementations()));
  cudaDeviceProp props{};
  Cuda(cudaGetDeviceProperties(&props, 0));
  const auto arch = static_cast<unsigned>(props.major * 10 + props.minor);
  AssertProductionSelection(s, registry, arch);
  ir::Builder b;
  b.SetOwner(0);
  const auto q = b.Input(Dense(Encoding::kF32, {s.d, s.heads, s.rows, s.owners}));
  const auto mask_rows = (s.rows + 31) / 32 * 32;
  const auto mask = b.Input(Dense(Encoding::kF16, {s.cells, mask_rows, 1, s.owners}));
  std::vector<ir::TensorId> parents, kv;
  for (std::uint64_t n = 0; n < 2 * s.owners; ++n) {
    const auto p = b.Input(Dense(Encoding::kF16, {s.d, s.kv, s.cells + 1}));
    parents.push_back(p);
    kv.push_back(
        b.Permute(b.View(p, ir::ShapeOf({s.d, s.kv, s.cells}), b.tensor(p).nb, s.d * s.kv * 2),
                  {0, 2, 1, 3}));
  }
  ir::TensorId result;
  if (common) {
    std::vector<ir::TensorId> sources{b.Permute(q, {0, 2, 1, 3}), mask};
    sources.insert(sources.end(), kv.begin(), kv.end());
    result = b.Fused(ir::FusedKind::kOwnerAttention, sources,
                     ir::OwnerAttnParams{
                         .attn = {.scale = 1, .softcap = s.cap, .accumulate = ir::Accumulate::kF32},
                         .owners = static_cast<std::uint32_t>(s.owners),
                         .cohort = static_cast<std::uint32_t>(s.owners)})[0];
  } else
    for (std::uint64_t o = 0; o < s.owners; ++o) {
      const auto qo = b.Permute(
          b.View(q, ir::ShapeOf({s.d, s.heads, s.rows, 1}), b.tensor(q).nb, o * b.tensor(q).nb[3]),
          {0, 2, 1, 3});
      const auto mo = b.View(mask, ir::ShapeOf({s.cells, mask_rows, 1, 1}), b.tensor(mask).nb,
                             o * b.tensor(mask).nb[3]);
      const auto a =
          b.Attention(qo, kv[o], kv[s.owners + o], mo, {},
                      {.scale = 1, .softcap = s.cap, .accumulate = ir::Accumulate::kF32});
      result = result.valid() ? b.Concat(result, a, 3) : a;
    }
  // Every captured operation reuses these staged values. Keep their roots
  // live through the whole plan so later primitive outputs cannot reuse them.
  b.Keep(q);
  b.Keep(mask);
  for (const auto parent : parents) b.Keep(parent);
  b.Output(result);
  auto graph = Must(std::move(b).Finish());
  const std::vector<ir::TensorId> staged(graph.inputs().begin(), graph.inputs().end());
  auto plan = Must(pl::Plan(graph.Clone(), registry, {.device_class = "corridor", .arch = arch}, {},
                            {.staged = staged,
                             .written = kg::WrittenBytes,
                             .within = kg::WithinRoot,
                             .activation_alignment = 256,
                             .alignment_staged = staged}));
  const llmp::components::GraphBuildIO io{graph, graph.inputs(), graph.outputs(), {}};
  llmp::kernels::Addresses addresses{};
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(*probe);
  auto measured = Must(kg::LowerStep({plan, io, addresses}, registry, choices));
  std::vector<void*> allocations;
  auto allocate = [&](std::size_t bytes) {
    void* p = nullptr;
    Cuda(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)));
    allocations.push_back(p);
    return reinterpret_cast<std::uintptr_t>(p);
  };
  addresses.activation_bytes = std::max(plan.placement.extent, measured.extent);
  addresses.activations = allocate(addresses.activation_bytes);
  auto lowered = Must(kg::LowerStep({plan, io, addresses}, registry, choices));
  for (const auto& step : lowered.plan.steps)
    std::println("{{\"event\":\"selected\",\"recipe\":\"{}\",\"nodes\":{}}}", step.implementation,
                 step.nodes.size());
  if (common)
    Check(lowered.plan.steps.size() == 1 &&
              lowered.plan.steps[0].implementation == kg::kFlashAttnOwnersCommonName,
          "common actual selection");
  else
    Check(std::ranges::none_of(lowered.plan.steps,
                               [](const auto& step) {
                                 return step.implementation == kg::kFlashAttnOwnersCommonName;
                               }),
          "primitive route changed");
  const auto scratch = Must(kg::PlanScratch(*probe, lowered.plan));
  const auto workspace = allocate(scratch);
  auto paid = Must(kg::LaunchContext::Create(0, *execution, stream,
                                             {.base = workspace, .size = Bytes(scratch)}));
  auto bound = Must(kg::BoundGraph::Bind(registry, lowered.plan));
  auto run = [&](kg::LaunchContext& launch) { return bound.Run(launch); };
  if (scratch) {
    auto short_paid = Must(kg::LaunchContext::Create(
        0, *execution, stream, {.base = workspace, .size = Bytes(scratch - 1)}));
    Check(!run(*short_paid) && !short_paid->faulted(), "short workspace refusal");
  }
  auto* output = lowered.plan.steps.back().nodes.back();
  const auto output_start = reinterpret_cast<std::uintptr_t>(output->data);
  const auto output_bytes = s.d * s.heads * s.rows * s.owners * sizeof(float);
  for (const auto& input : lowered.inputs)
    Check(input.device_address + input.bytes <= output_start ||
              output_start + output_bytes <= input.device_address,
          "preserved input/output overlap");
  const auto finish = [&] {
    auto fence = Must(execution->Record(stream));
    Cuda(cudaStreamSynchronize(cuda_stream));
    Check(Must(execution->Query(fence)) == llmp::providers::FenceState::kComplete, "completion");
    Must(execution->Release(fence));
  };
  const auto read = [&] {
    std::vector<float> x(s.d * s.heads * s.rows * s.owners);
    Cuda(cudaMemcpy(x.data(), output->data, x.size() * 4, cudaMemcpyDeviceToHost));
    return x;
  };
  std::optional<kg::CapturedGraph> capture(
      Must(paid->Capture([&](kg::LaunchContext& l) -> std::expected<void, kg::KernelFailure> {
        for (int i = 0; i < kNodes; ++i)
          if (auto r = run(l); !r) return r;
        return {};
      })));
  std::vector<float> previous, expected;
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> qs(s.d * s.heads * s.rows * s.owners);
    for (std::size_t i = 0; i < qs.size(); ++i)
      qs[i] = static_cast<float>(
                  static_cast<int>((i * 7 + static_cast<std::size_t>(pass) * 13) % 37) - 18) *
              0.013F;
    std::vector<std::vector<ggml_fp16_t>> caches(2 * s.owners);
    for (std::size_t n = 0; n < caches.size(); ++n) {
      auto& x = caches[n];
      x.resize(s.d * s.kv * (s.cells + 1));
      for (std::uint64_t cell = 0; cell <= s.cells; ++cell)
        for (std::uint64_t h = 0; h < s.kv; ++h)
          for (std::uint64_t d = 0; d < s.d; ++d) {
            const auto phase = (cell + 15) % 16;
            const auto value = static_cast<int>((phase * 11 + d * 3 + h * 5 + n * 7 +
                                                 static_cast<std::uint64_t>(pass) * 17) %
                                                43) -
                               21;
            x[(cell * s.kv + h) * s.d + d] = ggml_fp32_to_fp16(static_cast<float>(value) * 0.011F);
          }
    }
    std::vector<ggml_fp16_t> masks(s.cells * mask_rows * s.owners, ggml_fp32_to_fp16(-INFINITY));
    for (std::uint64_t o = 0; o < s.owners; ++o)
      for (std::uint64_t r = 0; r < s.rows; ++r)
        std::fill_n(masks.begin() + static_cast<std::ptrdiff_t>((o * mask_rows + r) * s.cells),
                    s.cells - s.rows + r + 1 - static_cast<std::uint64_t>(pass) * 3,
                    ggml_fp16_t{0});
    llmp::base::Sha256 fixture;
    auto upload = [&](ir::TensorId id, const auto& data) {
      const auto at = std::ranges::find(lowered.inputs, id, &llmp::kernels::InputSlot::tensor);
      Check(at != lowered.inputs.end() && at->bytes == data.size() * sizeof(data[0]),
            "input placement");
      fixture.Update(std::as_bytes(std::span(data)));
      Cuda(cudaMemcpy(reinterpret_cast<void*>(at->device_address), data.data(), at->bytes,
                      cudaMemcpyHostToDevice));
    };
    upload(q, qs);
    upload(mask, masks);
    for (std::size_t n = 0; n < parents.size(); ++n) upload(parents[n], caches[n]);
    Cuda(cudaDeviceSynchronize());
    Must(run(*paid));
    finish();
    expected = read();
    std::vector<double> want(expected.size());
    for (std::uint64_t o = 0; o < s.owners; ++o)
      for (std::uint64_t r = 0; r < s.rows; ++r)
        for (std::uint64_t h = 0; h < s.heads; ++h) {
          const auto visible = s.cells - s.rows + r + 1 - static_cast<std::uint64_t>(pass) * 3;
          const auto qoff = ((o * s.rows + r) * s.heads + h) * s.d;
          std::array<double, 16> logits{};
          for (std::uint64_t phase = 0; phase < 16; ++phase) {
            const auto off = ((phase + 1) * s.kv + h / (s.heads / s.kv)) * s.d;
            double dot = 0;
            for (std::uint64_t d = 0; d < s.d; ++d)
              dot += static_cast<double>(qs[qoff + d]) * ggml_fp16_to_fp32(caches[o][off + d]);
            logits[phase] = s.cap != 0 ? s.cap * std::tanh(dot / s.cap) : dot;
          }
          const auto maximum = *std::ranges::max_element(logits);
          double sum = 0;
          for (std::uint64_t phase = 0; phase < 16; ++phase) {
            logits[phase] = std::exp(logits[phase] - maximum) *
                            static_cast<double>((visible + 15 - phase) / 16);
            sum += logits[phase];
          }
          for (std::uint64_t phase = 0; phase < 16; ++phase) {
            const auto off = ((phase + 1) * s.kv + h / (s.heads / s.kv)) * s.d;
            for (std::uint64_t d = 0; d < s.d; ++d)
              want[qoff + d] +=
                  logits[phase] / sum * ggml_fp16_to_fp32(caches[s.owners + o][off + d]);
          }
        }
    double error = 0, power = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      Check(std::isfinite(expected[i]), "nonfinite output");
      error += std::pow(expected[i] - want[i], 2);
      power += want[i] * want[i];
    }
    const auto nmse = error / std::max(power, 1e-30);
    Check(nmse <= 5e-4, "FP64 NMSE");
    Cuda(cudaMemset(reinterpret_cast<void*>(workspace), 0xFF, scratch));
    Cuda(cudaMemset(output->data, 0xFF, expected.size() * 4));
    Cuda(cudaDeviceSynchronize());
    Must(paid->Launch(*capture));
    finish();
    Check(read() == expected, "poisoned replay");
    if (pass) Check(previous != expected, "changed input");
    previous = expected;
    const auto output_path = std::string(output_prefix) + ".pass" + std::to_string(pass) + ".f32";
    auto* file = std::fopen(output_path.c_str(), "wb");
    Check(file != nullptr, "open raw output receipt");
    Check(std::fwrite(expected.data(), sizeof(float), expected.size(), file) == expected.size(),
          "write raw output receipt");
    Check(std::fclose(file) == 0, "close raw output receipt");
    llmp::base::Sha256 hash;
    hash.Update(std::as_bytes(std::span(expected)));
    std::println(
        "{{\"event\":\"oracle\",\"case\":{},\"common\":{},\"pass\":{},\"nmse\":{},\"fixture_"
        "sha256\":\"{}\",\"output_sha256\":\"{}\"}}",
        index, common, pass, nmse, llmp::base::ToHex(fixture.Finish()),
        llmp::base::ToHex(hash.Finish()));
  }
  Check(paid->scratch_peak().value() <= scratch, "workspace overrun");
  std::println(
      "{{\"event\":\"work\",\"case\":{},\"common\":{},\"d\":{},\"heads\":{},\"kv\":{},\"owners\":{}"
      ",\"rows\":{},\"cells\":{},\"cap\":{},\"scale\":1,\"output_elements\":{},\"activation_"
      "bytes\":{},\"scratch_bytes\":{},\"scratch_peak\":{},\"capture_nodes\":{},\"operations\":{},"
      "\"replays\":{},\"registry_digest\":\"{}\"}}",
      index, common, s.d, s.heads, s.kv, s.owners, s.rows, s.cells, s.cap, expected.size(),
      addresses.activation_bytes, scratch, paid->scratch_peak().value(), capture->nodes(), kNodes,
      kReplays, llmp::base::ToHex(registry.Digest()));
  cudaEvent_t start = nullptr, stop = nullptr;
  Cuda(cudaEventCreate(&start));
  Cuda(cudaEventCreate(&stop));
  for (int sample = -kWarmups; sample < kSamples; ++sample) {
    Cuda(cudaEventRecord(start, cuda_stream));
    for (int i = 0; i < kReplays; ++i) Must(paid->Launch(*capture));
    Cuda(cudaEventRecord(stop, cuda_stream));
    Cuda(cudaEventSynchronize(stop));
    float ms = 0;
    Cuda(cudaEventElapsedTime(&ms, start, stop));
    finish();
    Check(read() == expected && ms > 0 && std::isfinite(ms), "timed completion/output");
    if (sample >= 0)
      std::println("{{\"event\":\"sample\",\"us\":{}}}", ms * 1000 / (kNodes * kReplays));
  }
  Cuda(cudaEventDestroy(start));
  Cuda(cudaEventDestroy(stop));
  // Capture/context destruction precedes stream and backing destruction.
  capture.reset();
  paid.reset();
  probe.reset();
  Must(execution->DestroyStream(stream));
  for (auto* p : allocations) Cuda(cudaFree(p));
  std::println("{{\"event\":\"complete\",\"case\":{},\"common\":{}}}", index, common);
}
}  // namespace
int main(int argc, char** argv) {
  if (argc != 4) return 2;
  std::size_t index = 0;
  const std::string_view arg(argv[1]);
  const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), index);
  if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || index >= kCases.size())
    return 2;
  const std::string_view arm(argv[2]);
  if (arm != "common" && arm != "primitive") return 2;
  Run(index, arm == "common", argv[3]);
}
