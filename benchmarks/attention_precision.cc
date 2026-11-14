// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice G4 (RE-068): flash attention's P·V accumulation at long context.
// One IR attention node (F32 Q, F16 K/V/mask, Accumulate::kF32) is planned,
// lowered and run on the device as served prefill runs it, at 32K-262K
// cells, and its output is compared with a direct FP64 evaluation of op.h's
// kAttention on sampled query rows (the independent truth). The same file
// runs in both builds of the A/B (the stock GGML tree, whose tensor-core
// kernels keep the P·V accumulator in F16, and the F32-accumulator tree), so
// the reported gaps and timings are the two arms'.
//
//   llmp_attention_precision precision [--cases a,b] [--cells 32768,...] [--rows 64]
//                                     [--sample 8] [--data flat,sharp,coherent] [--hide N]
//                                     [--window W]
//   llmp_attention_precision speed [--cases a,b] [--cells 32768,...] [--rows 1024]
//                                  [--repeats 7]
//   llmp_attention_precision segments --cases clef-d256-gqa6 --seqs 169,258 [--data ...]
//
// Output: one JSON object a line (case, data, cells, rows, implementation,
// gaps or timings). docs/experiments/m35-g4-fa-accumulation/README.md.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <print>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "components/graph_io.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "ggml.h"
#include "ir/builder.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/ggml/cublas.h"
#include "kernels/ggml/executor.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/device_execution.h"

namespace {

namespace ex = llmp::execution;
namespace kg = llmp::kernels::ggml;
namespace kn = llmp::kernels;
namespace pl = llmp::planner;
namespace ir = llmp::ir;
namespace format = llmp::format;
namespace providers = llmp::providers;
namespace base = llmp::base;
namespace components = llmp::components;

constexpr std::uint64_t kPoolBytes = 512ULL << 20;
// Cells at the end hidden from every row (--hide): a partial last KV tile.
std::uint64_t g_hide = 0;
// A sliding window (--window): row r sees only its last W cells; 0: all.
std::uint64_t g_window = 0;
constexpr std::uint64_t kCublasBytes = 32ULL << 20;

[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "attention precision: {}", message);
  std::exit(1);
}
void Check(cudaError_t error, std::string_view what) {
  if (error != cudaSuccess) Fail(std::format("{}: {}", what, cudaGetErrorString(error)));
}

// The served shapes (model-support.md): head size, query heads, KV heads,
// a learned sink per head, the score scale.
struct Case {
  std::string_view name;
  std::uint64_t head;
  std::uint64_t heads;
  std::uint64_t kv_heads;
  bool sinks;
  float scale;
};
constexpr Case kCases[] = {
    {"d64-gqa8-sinks", 64, 64, 8, true, 0.125F},    // gpt-oss-120b
    {"d64-gqa4", 64, 32, 8, false, 0.125F},         // Llama 3.2 1B
    {"d128-gqa4", 128, 32, 8, false, 0.08838835F},  // Llama/Qwen-class D128
    {"d256-gqa2", 256, 8, 4, false, 0.0625F},       // Gemma 3 4B global
    {"d512-gqa8", 512, 8, 1, false, 0.04419417F},   // Gemma 4 E2B global
    // Gemma 4 31B's own head configuration (its config.json): sliding D256 at 32
    // query heads over 16 KV heads, global D512 at 32 over 4.
    {"g31-d256-sliding", 256, 32, 16, false, 0.0625F},
    {"g31-d512-global", 512, 32, 4, false, 0.04419417F},
    // Clef's full-attention layers (Cloudflare/clef config.json, qwen3_5_text):
    // D256 at 24 query heads over 4 KV heads (GQA 6).
    {"clef-d256-gqa6", 256, 24, 4, false, 0.0625F},
    // K2 and I2D256's 4-head tiles: Gemma 4 E4B (8 query heads over 2 KV heads
    // at D256 and D512, its config.json), Qwen3.5-9B and Clef-Flash (D256 at
    // 16 over 4), and a group of 3 (a partial head tile).
    {"e4b-d256-gqa4", 256, 8, 2, false, 0.0625F},
    {"e4b-d512-gqa4", 512, 8, 2, false, 0.04419417F},
    {"q35-d256-gqa4", 256, 16, 4, false, 0.0625F},
    {"d256-gqa3", 256, 6, 2, false, 0.0625F},
    {"d512-gqa3", 512, 6, 2, false, 0.04419417F},
};

class Gpu {
 public:
  Gpu() {
    execution_ = std::move(providers::cuda::OpenDeviceExecution(0).value());
    stream_ = execution_->CreateStream().value();
    Check(cudaMalloc(&pool_, kPoolBytes), "pool");
    Check(cudaMalloc(&cublas_memory_, kCublasBytes), "cublas");
    cublas_ = std::move(
        kg::CublasHandle::Create(0, *execution_, stream_,
                                 {.base = reinterpret_cast<std::uintptr_t>(cublas_memory_),
                                  .size = base::Bytes(kCublasBytes)})
            .value());
    launch_ = std::move(kg::LaunchContext::Create(0, *execution_, stream_,
                                                  {.base = reinterpret_cast<std::uintptr_t>(pool_),
                                                   .size = base::Bytes(kPoolBytes)},
                                                  cublas_.get())
                            .value());
    registry_ = std::make_unique<ex::Registry>(ex::Registry::Create(kg::Implementations()).value());
  }
  kg::LaunchContext& launch() { return *launch_; }
  const ex::Registry& registry() const { return *registry_; }
  void Finish() {
    const auto fence = execution_->Record(stream_).value();
    providers::FenceState state = providers::FenceState::kPending;
    while ((state = execution_->Query(fence).value()) == providers::FenceState::kPending)
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    if (state != providers::FenceState::kComplete) Fail("fence");
    (void)execution_->Release(fence);
  }

 private:
  std::unique_ptr<providers::DeviceExecution> execution_;
  providers::StreamId stream_{};
  void* pool_ = nullptr;
  void* cublas_memory_ = nullptr;
  std::unique_ptr<kg::CublasHandle> cublas_;
  std::unique_ptr<kg::LaunchContext> launch_;
  std::unique_ptr<ex::Registry> registry_;
};

struct Inputs {
  std::vector<float> q, k, v, mask, sinks;  // K/V already rounded to F16
};

// One planned, lowered and bound attention graph, runnable repeatedly.
struct Bound {
  std::set<std::string> implementations;
  std::vector<void*> blocks;
  // The graph, its plan and the lowered step (which owns the tensors the
  // bound graph reads) live as long as the bound graph.
  std::shared_ptr<void> graph_owner, plan_owner;
  std::unique_ptr<kg::LoweredStep> lowered;
  std::unique_ptr<kg::BoundGraph> graph;
  const ggml_tensor* out = nullptr;
  std::vector<const ggml_tensor*> outs;  // one per attention node, in node order
  ~Bound() {
    for (void* p : blocks) cudaFree(p);
  }
};

// One sequence's attention call: its rows, the cells it reads, its mask's
// rows (at least `rows`: served masks pad rows to 32) and its values.
struct Sequence {
  std::uint64_t cells, rows, mask_rows;
  const Inputs* in;
};

// One graph holding one attention node per sequence, in the given order (as
// a joined prefill step emits them, one per segment over its own cache).
std::unique_ptr<Bound> Prepare(Gpu& gpu, const Case& c, std::span<const Sequence> seqs,
                               std::uint32_t vector_rows) {
  ir::Builder b;
  b.SetOwner(0);
  struct Ids {
    ir::TensorId q, k, v, m, sinks;
  };
  std::vector<Ids> ids;
  for (const Sequence& s : seqs) {
    Ids t;
    t.q = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.head, s.rows, c.heads})));
    t.k = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.head, s.cells, c.kv_heads})));
    t.v = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({c.head, s.cells, c.kv_heads})));
    t.m = b.Input(ir::Dense(format::Encoding::kF16, ir::ShapeOf({s.cells, s.mask_rows})));
    if (c.sinks) t.sinks = b.Input(ir::Dense(format::Encoding::kF32, ir::ShapeOf({c.heads})));
    b.Output(b.Attention(t.q, t.k, t.v, t.m, t.sinks,
                         {.scale = c.scale, .sinks = c.sinks, .accumulate = ir::Accumulate::kF32}));
    ids.push_back(t);
  }
  auto built = std::move(b).Finish();
  if (!built) Fail("graph: " + built.error().detail);
  auto bound = std::make_unique<Bound>();
  auto graph_holder = std::make_shared<std::decay_t<decltype(*built)>>(std::move(*built));
  bound->graph_owner = graph_holder;
  auto* graph = graph_holder.get();
  auto exec = kn::reference::Executor::Create(*graph);
  if (!exec) Fail("executor");
  for (std::size_t i = 0; i < seqs.size(); ++i) {
    const Inputs& in = *seqs[i].in;
    const Ids& t = ids[i];
    if (!exec->BindValues(t.q, in.q) || !exec->BindValues(t.k, in.k) ||
        !exec->BindValues(t.v, in.v) || !exec->BindValues(t.m, in.mask) ||
        (c.sinks && !exec->BindValues(t.sinks, in.sinks)))
      Fail("bind");
  }
  const std::vector<ir::TensorId> staged(graph->inputs().begin(), graph->inputs().end());
  pl::Policy policy;
  policy.vector_rows = vector_rows;
  auto planned =
      pl::Plan(graph->Clone(), gpu.registry(), {.device_class = "sm_121", .arch = 121}, policy,
               {.staged = staged,
                .written = kg::WrittenBytes,
                .within = kg::WithinRoot,
                .activation_alignment = 256,
                .alignment_staged = staged});
  if (!planned) Fail("plan: " + planned.error().detail);
  auto plan_holder = std::make_shared<std::decay_t<decltype(*planned)>>(std::move(*planned));
  bound->plan_owner = plan_holder;
  auto* plan = plan_holder.get();
  const components::GraphBuildIO io{
      .graph = *graph, .inputs = graph->inputs(), .outputs = graph->outputs(), .weights = {}};
  kn::Addresses addresses;
  addresses.weight = [](const ir::WeightRef&, format::PartRole) -> std::uint64_t { return 0; };
  addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256ULL; };
  addresses.activations = 0;
  addresses.activation_bytes = 0;
  addresses.activation_alignment = 256;
  const auto choices = kg::DeviceChoicesOf(gpu.launch());
  auto measured = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!measured) Fail("measure: " + measured.error().detail);
  const std::uint64_t bytes =
      std::max<std::uint64_t>(std::max(plan->placement.extent, measured->extent), 256);
  void* block = nullptr;
  Check(cudaMalloc(&block, ((bytes + 255) / 256) * 256), "activations");
  Check(cudaMemset(block, 0, ((bytes + 255) / 256) * 256), "activations");
  bound->blocks.push_back(block);
  addresses.activations = reinterpret_cast<std::uintptr_t>(block);
  addresses.activation_bytes = bytes;
  auto lowered = kg::LowerStep({*plan, io, addresses}, gpu.registry(), choices);
  if (!lowered) Fail("lower: " + lowered.error().detail);
  for (const auto& step : lowered->plan.steps)
    bound->implementations.insert(std::string(step.implementation));
  for (const kn::InputSlot& slot : lowered->inputs) {
    const auto staged_bytes = exec->Bytes(slot.tensor);
    if (staged_bytes.size() != slot.bytes) Fail("an input slot's size differs");
    Check(cudaMemcpy(reinterpret_cast<void*>(slot.device_address), staged_bytes.data(),
                     staged_bytes.size(), cudaMemcpyHostToDevice),
          "stage");
  }
  bound->lowered = std::make_unique<kg::LoweredStep>(std::move(*lowered));
  auto graph_bound = kg::BoundGraph::Bind(gpu.registry(), bound->lowered->plan);
  if (!graph_bound) Fail("bind: " + graph_bound.error().detail);
  bound->graph = std::make_unique<kg::BoundGraph>(std::move(*graph_bound));
  if (bound->lowered->keep.size() != seqs.size()) Fail("kept outputs differ from the nodes");
  bound->outs.assign(bound->lowered->keep.begin(), bound->lowered->keep.end());
  bound->out = bound->outs[0];
  return bound;
}

std::unique_ptr<Bound> Prepare(Gpu& gpu, const Case& c, std::uint64_t cells, std::uint64_t rows,
                               const Inputs& in, std::uint32_t vector_rows) {
  const Sequence one{.cells = cells, .rows = rows, .mask_rows = rows, .in = &in};
  return Prepare(gpu, c, std::span(&one, 1), vector_rows);
}

std::vector<float> Read(const ggml_tensor* t) {
  std::vector<float> out(static_cast<std::size_t>(ggml_nelements(t)));
  Check(cudaMemcpy(out.data(), t->data, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "read");
  return out;
}

std::vector<float> RunOnce(Gpu& gpu, Bound& bound) {
  if (auto run = bound.graph->Run(gpu.launch()); !run) Fail("run: " + run.error().detail);
  gpu.Finish();
  return Read(bound.out);
}

std::vector<std::vector<float>> RunAll(Gpu& gpu, Bound& bound) {
  if (auto run = bound.graph->Run(gpu.launch()); !run) Fail("run: " + run.error().detail);
  gpu.Finish();
  std::vector<std::vector<float>> outs;
  for (const ggml_tensor* t : bound.outs) outs.push_back(Read(t));
  return outs;
}

float Half(float x) { return __half2float(__float2half(x)); }

// The data: Q at query_scale times N(0, 1); K N(0, 1); V N(0, 1) plus,
// for "coherent", a per-channel mean drawn N(0, 1) (values that add up
// across cells rather than cancel); sinks N(0, 2). Query rows sit at the
// end of the cells (row r sees cells 0 .. cells - rows + r), as a prefill
// chunk's last rows do.
Inputs MakeInputs(const Case& c, std::uint64_t cells, std::uint64_t rows, std::string_view data,
                  std::uint64_t seed = 4) {
  std::mt19937_64 random(seed);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const float query_scale = data == "sharp" ? 4.0F : 1.0F;
  Inputs in;
  in.q.resize(c.head * rows * c.heads);
  for (float& x : in.q) x = normal(random) * query_scale;
  in.k.resize(c.head * cells * c.kv_heads);
  for (float& x : in.k) x = Half(normal(random));
  std::vector<float> mean(c.head * c.kv_heads, 0.0F);
  if (data == "coherent")
    for (float& x : mean) x = normal(random);
  in.v.resize(c.head * cells * c.kv_heads);
  for (std::uint64_t h = 0; h < c.kv_heads; ++h)
    for (std::uint64_t cell = 0; cell < cells; ++cell)
      for (std::uint64_t d = 0; d < c.head; ++d)
        in.v[((h * cells + cell) * c.head) + d] = Half(mean[(h * c.head) + d] + normal(random));
  in.mask.assign(cells * rows, -std::numeric_limits<float>::infinity());
  for (std::uint64_t r = 0; r < rows; ++r)
    for (std::uint64_t cell = 0; cell + g_hide <= cells - rows + r; ++cell)
      if (g_window == 0 || cell + g_window > cells - rows + r - g_hide)
        in.mask[(r * cells) + cell] = 0;
  if (c.sinks) {
    in.sinks.resize(c.heads);
    for (float& x : in.sinks) x = normal(random) * 2.0F;
  }
  return in;
}

struct Gap {
  double worst = 0, sq = 0, ref_sq = 0, worst_rel_row = 0;
  std::uint64_t count = 0, nonfinite = 0;
  void Add(const Gap& o) {
    worst = std::max(worst, o.worst);
    worst_rel_row = std::max(worst_rel_row, o.worst_rel_row);
    sq += o.sq;
    ref_sq += o.ref_sq;
    count += o.count;
    nonfinite += o.nonfinite;
  }
};

// FP64 kAttention for (row, head): softmax over the row's visible cells and
// the sink. With f16_operands, Q and each P rounded to F16 first (the
// tensor-core kernels' operand precision, with exact sums): the floor that
// F16 operands alone set.
std::vector<double> Exact(const Case& c, std::uint64_t cells, std::uint64_t rows, const Inputs& in,
                          std::uint64_t r, std::uint64_t h, bool f16_operands,
                          std::uint64_t seen_cells = 0) {
  const std::uint64_t kvh = h / (c.heads / c.kv_heads);
  const std::uint64_t seen = seen_cells != 0 ? seen_cells : cells - rows + r + 1 - g_hide;
  // The first visible cell under a sliding window.
  const std::uint64_t first = g_window != 0 && seen > g_window ? seen - g_window : 0;
  std::vector<double> qrow(c.head);
  for (std::uint64_t d = 0; d < c.head; ++d) {
    const float x = in.q[((h * rows + r) * c.head) + d];
    qrow[d] = f16_operands ? Half(x) : x;
  }
  std::vector<double> scores(seen);
  double top = c.sinks ? in.sinks[h] : -INFINITY;
  for (std::uint64_t cell = first; cell < seen; ++cell) {
    const float* key = &in.k[(kvh * cells + cell) * c.head];
    double dot = 0;
    for (std::uint64_t d = 0; d < c.head; ++d) dot += qrow[d] * key[d];
    scores[cell] = dot * c.scale;
    top = std::max(top, scores[cell]);
  }
  double sum = c.sinks ? std::exp(in.sinks[h] - top) : 0.0;
  std::vector<double> acc(c.head, 0.0);
  for (std::uint64_t cell = first; cell < seen; ++cell) {
    double p = std::exp(scores[cell] - top);
    sum += p;
    if (f16_operands) p = Half(static_cast<float>(p));
    const float* value = &in.v[(kvh * cells + cell) * c.head];
    for (std::uint64_t d = 0; d < c.head; ++d) acc[d] += p * value[d];
  }
  for (double& x : acc) x /= sum;
  return acc;
}

std::vector<std::string_view> Split(std::string_view s) {
  std::vector<std::string_view> out;
  while (!s.empty()) {
    const auto comma = s.find(',');
    out.push_back(s.substr(0, comma));
    if (comma == std::string_view::npos) break;
    s.remove_prefix(comma + 1);
  }
  return out;
}

std::string Joined(const std::set<std::string>& names) {
  std::string out;
  for (const auto& n : names) out += (out.empty() ? "" : " ") + n;
  return out;
}

void Precision(Gpu& gpu, const Case& c, std::uint64_t cells, std::uint64_t rows,
               std::uint64_t sample, std::string_view data) {
  const Inputs in = MakeInputs(c, cells, rows, data);
  // vector_rows 8: rows beyond 8 take the tensor-core kernels (served prefill).
  auto bound = Prepare(gpu, c, cells, rows, in, 8);
  const std::vector<float> got = RunOnce(gpu, *bound);
  if (got.size() != c.head * c.heads * rows) Fail("output size");
  // Sampled rows: `sample` evenly spaced, the last included; every head.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> work;
  for (std::uint64_t i = 0; i < sample; ++i) {
    const std::uint64_t r = rows - 1 - (i * rows / sample);
    for (std::uint64_t h = 0; h < c.heads; ++h) work.emplace_back(r, h);
  }
  const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
  std::vector<Gap> device(threads), floor(threads);
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      for (std::size_t i = t; i < work.size(); i += threads) {
        const auto [r, h] = work[i];
        const auto exact = Exact(c, cells, rows, in, r, h, false);
        const auto f16 = Exact(c, cells, rows, in, r, h, true);
        Gap dg, fg;
        double ref = 0, dsq = 0, fsq = 0;
        for (std::uint64_t d = 0; d < c.head; ++d) {
          // Output [Dv, H, Nq]: head h of row r.
          const double g = got[((r * c.heads + h) * c.head) + d];
          if (!std::isfinite(g)) {
            ++dg.nonfinite;
            continue;
          }
          const double e = std::abs(g - exact[d]);
          const double f = std::abs(f16[d] - exact[d]);
          dg.worst = std::max(dg.worst, e);
          fg.worst = std::max(fg.worst, f);
          dsq += e * e;
          fsq += f * f;
          ref += exact[d] * exact[d];
        }
        dg.sq = dsq;
        fg.sq = fsq;
        dg.ref_sq = fg.ref_sq = ref;
        dg.count = fg.count = c.head;
        dg.worst_rel_row = ref > 0 ? std::sqrt(dsq / ref) : 0;
        fg.worst_rel_row = ref > 0 ? std::sqrt(fsq / ref) : 0;
        device[t].Add(dg);
        floor[t].Add(fg);
      }
    });
  }
  for (auto& th : pool) th.join();
  Gap d, f;
  for (unsigned t = 0; t < threads; ++t) {
    d.Add(device[t]);
    f.Add(floor[t]);
  }
  const auto rms = [](const Gap& g) {
    return std::sqrt(g.sq / std::max(1.0, static_cast<double>(g.count)));
  };
  const auto rel = [](const Gap& g) { return g.ref_sq > 0 ? std::sqrt(g.sq / g.ref_sq) : 0.0; };
  std::println(
      "{{\"mode\":\"precision\",\"case\":\"{}\",\"data\":\"{}\",\"cells\":{},\"rows\":{},"
      "\"sampled_rows\":{},\"implementation\":\"{}\",\"device\":{{\"worst\":{:.4e},\"rms\":{:.4e},"
      "\"rel_rms\":{:.4e},\"worst_row_rel\":{:.4e},\"nonfinite\":{}}},\"f16_operand_floor\":{{"
      "\"worst\":{:.4e},\"rms\":{:.4e},\"rel_rms\":{:.4e},\"worst_row_rel\":{:.4e}}},"
      "\"exact_rms\":{:.4e}}}",
      c.name, data, cells, rows, sample, Joined(bound->implementations), d.worst, rms(d), rel(d),
      d.worst_rel_row, d.nonfinite, f.worst, rms(f), rel(f), f.worst_rel_row,
      std::sqrt(d.ref_sq / std::max(1.0, static_cast<double>(d.count))));
  std::fflush(stdout);
}

// A joined prefill's attention calls (Clef's decision batches): one node per
// sequence over its own cache, past 0, read cells rounded up to 256 and an
// F16 causal mask of Pad(rows, 32) rows (components/step.cc), as served.
// Each sequence runs solo (its own graph) and inside one graph holding
// every sequence's node, in the given order and reversed. Every row and
// head is scored against FP64; batched outputs are compared with solo bit
// for bit (prereg-verify.json amendment 7).
void Segments(Gpu& gpu, const Case& c, std::span<const std::uint64_t> lengths,
              std::string_view data) {
  const auto round_up = [](std::uint64_t x, std::uint64_t a) { return ((x + a - 1) / a) * a; };
  const std::size_t n = lengths.size();
  std::string label;
  for (const auto x : lengths) label += (label.empty() ? "" : ",") + std::to_string(x);
  std::vector<Inputs> ins(n);
  std::vector<Sequence> seqs(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint64_t rows = lengths[i], cells = round_up(rows, 256),
                        mask_rows = round_up(rows, 32);
    ins[i] = MakeInputs(c, cells, rows, data, 100 + i);
    ins[i].mask.assign(cells * mask_rows, -std::numeric_limits<float>::infinity());
    for (std::uint64_t r = 0; r < rows; ++r)
      for (std::uint64_t cell = 0; cell <= r; ++cell) ins[i].mask[(r * cells) + cell] = 0;
    seqs[i] = {.cells = cells, .rows = rows, .mask_rows = mask_rows, .in = &ins[i]};
  }
  std::vector<std::vector<float>> solo(n);
  std::set<std::string> names;
  for (std::size_t i = 0; i < n; ++i) {
    auto bound = Prepare(gpu, c, std::span(&seqs[i], 1), 8);
    names.insert(bound->implementations.begin(), bound->implementations.end());
    solo[i] = RunOnce(gpu, *bound);
  }
  std::vector<std::vector<float>> forward, reverse(n);
  {
    auto bound = Prepare(gpu, c, seqs, 8);
    forward = RunAll(gpu, *bound);
  }
  {
    std::vector<Sequence> reversed(seqs.rbegin(), seqs.rend());
    auto bound = Prepare(gpu, c, reversed, 8);
    auto outs = RunAll(gpu, *bound);
    for (std::size_t i = 0; i < n; ++i) reverse[n - 1 - i] = std::move(outs[i]);
  }
  for (std::size_t i = 0; i < n; ++i) {
    const Sequence& s = seqs[i];
    // FP64 and the F16-operand floor for every (row, head), computed once.
    std::vector<std::vector<double>> exact(s.rows * c.heads), f16(s.rows * c.heads);
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        for (std::size_t w = t; w < exact.size(); w += threads) {
          const std::uint64_t r = w / c.heads, h = w % c.heads;
          exact[w] = Exact(c, s.cells, s.rows, *s.in, r, h, false, r + 1);
          f16[w] = Exact(c, s.cells, s.rows, *s.in, r, h, true, r + 1);
        }
      });
    for (auto& th : pool) th.join();
    struct Score {
      double worst = 0, sq = 0, ref = 0;
      std::uint64_t nonfinite = 0;
      double rel() const { return ref > 0 ? std::sqrt(sq / ref) : 0.0; }
    };
    const auto score = [&](const std::vector<float>& got) {
      Score out;
      if (got.size() != c.head * c.heads * s.rows) Fail("output size");
      for (std::uint64_t r = 0; r < s.rows; ++r)
        for (std::uint64_t h = 0; h < c.heads; ++h)
          for (std::uint64_t d = 0; d < c.head; ++d) {
            const double g = got[((r * c.heads + h) * c.head) + d];
            const double e = exact[(r * c.heads) + h][d];
            out.ref += e * e;
            if (!std::isfinite(g)) {
              ++out.nonfinite;
              continue;
            }
            out.worst = std::max(out.worst, std::abs(g - e));
            out.sq += (g - e) * (g - e);
          }
      return out;
    };
    Score floor;
    for (std::uint64_t w = 0; w < exact.size(); ++w)
      for (std::uint64_t d = 0; d < c.head; ++d) {
        const double e = exact[w][d], f = f16[w][d];
        floor.ref += e * e;
        floor.sq += (f - e) * (f - e);
        floor.worst = std::max(floor.worst, std::abs(f - e));
      }
    const auto differ = [&](const std::vector<float>& a) {
      double worst = 0;
      for (std::size_t j = 0; j < a.size(); ++j)
        worst = std::max(worst, std::abs(static_cast<double>(a[j]) - solo[i][j]));
      return worst;
    };
    const auto same = [&](const std::vector<float>& a) {
      return a.size() == solo[i].size() &&
             std::memcmp(a.data(), solo[i].data(), a.size() * sizeof(float)) == 0;
    };
    const Score so = score(solo[i]), fw = score(forward[i]), rv = score(reverse[i]);
    std::println(
        "{{\"mode\":\"segments\",\"case\":\"{}\",\"data\":\"{}\",\"sequences\":\"{}\","
        "\"index\":{},\"rows\":{},\"cells\":{},\"mask_rows\":{},\"implementation\":\"{}\","
        "\"solo\":{{\"rel_rms\":{:.4e},\"worst\":{:.4e},\"nonfinite\":{}}},"
        "\"batched\":{{\"rel_rms\":{:.4e},\"worst\":{:.4e},\"nonfinite\":{},\"bits_equal_solo\":{},"
        "\"max_diff_solo\":{:.4e}}},"
        "\"reversed\":{{\"rel_rms\":{:.4e},\"worst\":{:.4e},\"nonfinite\":{},\"bits_equal_solo\":{}"
        ","
        "\"max_diff_solo\":{:.4e}}},"
        "\"f16_operand_floor\":{{\"rel_rms\":{:.4e},\"worst\":{:.4e}}}}}",
        c.name, data, label, i, s.rows, s.cells, s.mask_rows, Joined(names), so.rel(), so.worst,
        so.nonfinite, fw.rel(), fw.worst, fw.nonfinite, same(forward[i]), differ(forward[i]),
        rv.rel(), rv.worst, rv.nonfinite, same(reverse[i]), differ(reverse[i]), floor.rel(),
        floor.worst);
    std::fflush(stdout);
  }
}

void Speed(Gpu& gpu, const Case& c, std::uint64_t cells, std::uint64_t rows, int repeats) {
  const Inputs in = MakeInputs(c, cells, rows, "flat");
  auto bound = Prepare(gpu, c, cells, rows, in, 8);
  for (int i = 0; i < 3; ++i) (void)RunOnce(gpu, *bound);  // warm-up
  std::vector<double> ms;
  for (int i = 0; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    if (auto run = bound->graph->Run(gpu.launch()); !run) Fail("run");
    gpu.Finish();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count());
  }
  std::ranges::sort(ms);
  std::println(
      "{{\"mode\":\"speed\",\"case\":\"{}\",\"cells\":{},\"rows\":{},\"implementation\":\"{}\","
      "\"repeats\":{},\"median_ms\":{:.4f},\"min_ms\":{:.4f},\"max_ms\":{:.4f}}}",
      c.name, cells, rows, Joined(bound->implementations), repeats, ms[ms.size() / 2], ms.front(),
      ms.back());
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) Fail("usage: precision|speed [options]");
  const std::string_view mode = argv[1];
  std::string_view cases = "d64-gqa8-sinks,d64-gqa4,d128-gqa4,d256-gqa2,d512-gqa8";
  std::string_view cells_arg = "32768,65536,131072,262144";
  std::string_view data_arg = "flat,sharp,coherent";
  std::uint64_t rows = mode == "speed" ? 1024 : 64, sample = 8;
  int repeats = 7;
  std::string_view seqs_arg;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string_view key = argv[i], value = argv[i + 1];
    if (key == "--cases")
      cases = value;
    else if (key == "--cells")
      cells_arg = value;
    else if (key == "--data")
      data_arg = value;
    else if (key == "--rows")
      rows = std::strtoull(argv[i + 1], nullptr, 10);
    else if (key == "--sample")
      sample = std::strtoull(argv[i + 1], nullptr, 10);
    else if (key == "--repeats")
      repeats = std::atoi(argv[i + 1]);
    else if (key == "--hide")
      g_hide = std::strtoull(argv[i + 1], nullptr, 10);
    else if (key == "--window")
      g_window = std::strtoull(argv[i + 1], nullptr, 10);
    else if (key == "--seqs")
      seqs_arg = value;
    else
      Fail(std::format("unknown option {}", key));
  }
  Gpu gpu;
  for (const auto name : Split(cases)) {
    const Case* c = nullptr;
    for (const Case& k : kCases)
      if (k.name == name) c = &k;
    if (!c) Fail(std::format("unknown case {}", name));
    if (mode == "segments") {
      if (seqs_arg.empty()) Fail("segments needs --seqs a,b,...");
      std::vector<std::uint64_t> lengths;
      for (const auto t : Split(seqs_arg))
        lengths.push_back(std::strtoull(std::string(t).c_str(), nullptr, 10));
      for (const auto data : Split(data_arg)) Segments(gpu, *c, lengths, data);
      continue;
    }
    for (const auto cells_text : Split(cells_arg)) {
      const std::uint64_t cells = std::strtoull(std::string(cells_text).c_str(), nullptr, 10);
      if (cells < rows) Fail("fewer cells than rows");
      if (mode == "precision") {
        for (const auto data : Split(data_arg)) Precision(gpu, *c, cells, rows, sample, data);
      } else if (mode == "speed") {
        Speed(gpu, *c, cells, rows, repeats);
      } else {
        Fail("mode is precision or speed");
      }
    }
  }
  return 0;
}
