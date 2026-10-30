// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded D128 native/upstream vector comparison, with an F16 vector control.
// Different cache encodings are lossy alternatives, not quality-equivalent arms.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <print>
#include <random>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "ggml.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

template <int D, ggml_type K, ggml_type V>
void ggml_cuda_flash_attn_ext_vec_case(ggml_backend_cuda_context&, ggml_tensor*);

namespace {
namespace kg = llmp::kernels::ggml;
constexpr int kHead = 128, kHeads = 14, kKvHeads = 2, kCells = 1280;
constexpr int kNodes = 8, kReplays = 8, kSamples = 5;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "D128 attention screen failed: {}", message);
  std::abort();
}
void Check(cudaError_t result) {
  if (result != cudaSuccess) Fail(cudaGetErrorString(result));
}
template <class T, class E>
T Must(std::expected<T, E> result) {
  if (!result) Fail("provider or kernel operation failed");
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void Run(ggml_type type, int rows) {
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  auto arena = Must(kg::TensorArena::Create(16));
  std::vector<void*> memory;
  const auto allocate = [&](std::size_t bytes) {
    void* p = nullptr;
    Check(cudaMalloc(&p, bytes));
    memory.push_back(p);
    Check(cudaMemset(p, 0, bytes));
    return p;
  };
  const auto place = [&](ggml_tensor* tensor) {
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(allocate(ggml_nbytes(tensor))));
    return tensor;
  };
  auto* q = place(ggml_new_tensor_3d(arena.context(), GGML_TYPE_F32, kHead, rows, kHeads));
  auto* k_root = place(ggml_new_tensor_2d(arena.context(), type, kHead * kKvHeads, kCells));
  auto* v_root = place(ggml_new_tensor_2d(arena.context(), type, kHead * kKvHeads, kCells));
  const auto head_bytes = ggml_row_size(type, kHead);
  const auto view = [&](ggml_tensor* root) {
    auto* tensor =
        ggml_view_3d(arena.context(), root, kHead, kCells, kKvHeads, root->nb[1], head_bytes, 0);
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(root->data));
    return tensor;
  };
  auto* k = view(k_root);
  auto* v = view(v_root);
  auto* mask = place(ggml_new_tensor_2d(arena.context(), GGML_TYPE_F16, kCells, rows + rows % 2));
  auto* node = place(
      ggml_flash_attn_ext(arena.context(), q, k, v, mask, 1.0F / std::sqrt(float(kHead)), 0, 0));
  ggml_prec_set_acc(node, GGML_PREC_F32);
  std::mt19937 random(714);
  std::normal_distribution<float> normal(0, 0.25F);
  for (auto* t : {q, k_root, v_root}) {
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(t)));
    for (auto& value : values) value = normal(random);
    std::vector<std::byte> encoded(ggml_nbytes(t));
    const auto count = ggml_quantize_chunk(t->type, values.data(), encoded.data(), 0, ggml_nrows(t),
                                           t->ne[0], nullptr);
    if (count != encoded.size()) Fail("quantizer byte count differs");
    Check(cudaMemcpy(t->data, encoded.data(), encoded.size(), cudaMemcpyHostToDevice));
  }
  std::vector<ggml_fp16_t> visibility(static_cast<std::size_t>(ggml_nelements(mask)),
                                      ggml_fp32_to_fp16(-INFINITY));
  for (int r = 0; r < rows; ++r)
    for (int cell = 0; cell <= kCells - rows - 1 + r; ++cell)
      visibility[static_cast<std::size_t>(r * kCells + cell)] = ggml_fp32_to_fp16(0);
  Check(cudaMemcpy(mask->data, visibility.data(), ggml_nbytes(mask), cudaMemcpyHostToDevice));
  constexpr std::size_t reserve = 16U << 20U;
  void* scratch = allocate(reserve);
  auto launch = Must(kg::LaunchContext::Create(
      0, *execution, stream,
      {.base = reinterpret_cast<std::uintptr_t>(scratch), .size = llmp::base::Bytes(reserve)}));
  const auto plan = Must(type == GGML_TYPE_F16 ? kg::PlanFlashAttnVecCommon(*launch, node)
                                               : kg::PlanFlashAttnVecQuant(*launch, node));
  if (plan.scratch > reserve) Fail("scratch not paid");
  const auto finish = [&] {
    const auto fence = Must(execution->Record(stream));
    Check(cudaStreamSynchronize(cuda_stream));
    if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
      Fail("unfinished provider fence");
    Must(execution->Release(fence));
  };
  const auto read = [&] {
    std::vector<float> values(static_cast<std::size_t>(ggml_nelements(node)));
    Check(cudaMemcpy(values.data(), node->data, ggml_nbytes(node), cudaMemcpyDeviceToHost));
    if (!std::ranges::all_of(values, [](float x) { return std::isfinite(x); }))
      Fail("nonfinite attention output");
    return values;
  };
  const auto run = [&](kg::LaunchContext& context, bool direct) {
    if (!direct)
      return type == GGML_TYPE_F16 ? kg::FlashAttnVecCommon(context, node)
                                   : kg::FlashAttnVecQuant(context, node);
    return context.Run(llmp::base::Bytes(plan.scratch), [&](ggml_backend_cuda_context& ctx) {
      if (type == GGML_TYPE_Q8_0)
        ggml_cuda_flash_attn_ext_vec_case<128, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, node);
      else if (type == GGML_TYPE_Q4_0)
        ggml_cuda_flash_attn_ext_vec_case<128, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, node);
      else
        ggml_cuda_flash_attn_ext_vec_case<128, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, node);
    });
  };
  Must(run(*launch, true));
  finish();
  const auto expected = read();
  // Bookends compare recorded GPU work and drift. Host validation runs during
  // capture and is outside the CUDA-event timing.
  for (const bool direct : {true, false, true}) {
    auto graph = Must(
        launch->Capture([&](kg::LaunchContext& captured) -> std::expected<void, kg::KernelFailure> {
          for (int i = 0; i < kNodes; ++i)
            if (auto result = run(captured, direct); !result) return result;
          return {};
        }));
    Check(cudaMemset(node->data, 0x7b, ggml_nbytes(node)));
    Check(cudaDeviceSynchronize());
    Must(launch->Launch(graph));
    finish();
    if (read() != expected) Fail("captured result differs from upstream direct result");
    cudaEvent_t begin = nullptr, end = nullptr;
    Check(cudaEventCreate(&begin));
    Check(cudaEventCreate(&end));
    std::vector<float> samples;
    for (int sample = -2; sample < kSamples; ++sample) {
      Check(cudaEventRecord(begin, cuda_stream));
      for (int replay = 0; replay < kReplays; ++replay) Must(launch->Launch(graph));
      Check(cudaEventRecord(end, cuda_stream));
      Check(cudaEventSynchronize(end));
      finish();
      float ms = 0;
      Check(cudaEventElapsedTime(&ms, begin, end));
      if (sample >= 0) samples.push_back(ms * 1000 / float(kNodes * kReplays));
    }
    std::ranges::sort(samples);
    std::println(
        "type={} rows={} direct={} median_us={:.3f} min_us={:.3f} max_us={:.3f} "
        "kv_bytes={} scratch_bytes={} graph_nodes={}",
        ggml_type_name(type), rows, direct, samples[kSamples / 2], samples.front(), samples.back(),
        2 * ggml_nbytes(k_root), plan.scratch, graph.nodes());
    Check(cudaEventDestroy(begin));
    Check(cudaEventDestroy(end));
  }
  launch.reset();
  Must(execution->DestroyStream(stream));
  for (void* p : memory) Check(cudaFree(p));
}
}  // namespace
int main() {
  int driver = 0, runtime = 0;
  Check(cudaDriverGetVersion(&driver));
  Check(cudaRuntimeGetVersion(&runtime));
  cudaDeviceProp device{};
  Check(cudaGetDeviceProperties(&device, 0));
  std::println(
      "device={} driver={} runtime={} D={} heads={} kv_heads={} cells={} samples={} "
      "nodes={} replays={}",
      device.name, driver, runtime, kHead, kHeads, kKvHeads, kCells, kSamples, kNodes, kReplays);
  for (const int rows : {1, 33, 1025})
    for (const auto type : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0}) Run(type, rows);
}
