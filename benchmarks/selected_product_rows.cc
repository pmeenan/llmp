// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Identical old/new collector: docs/experiments/selected-product-rows/README.md.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <print>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "ir/builder.h"
#include "kernels/decode/selected_products.h"
#include "kernels/ggml/tensors.h"
#include "providers/cuda/cuda_device_execution.h"

namespace {
namespace kg = llmp::kernels::ggml;
namespace ir = llmp::ir;
namespace fmt = llmp::format;
[[noreturn]] void Fail(std::string_view message) {
  std::println(stderr, "selected product screen failed: {}", message);
  std::abort();
}
void Check(cudaError_t status) {
  if (status != cudaSuccess) Fail(cudaGetErrorString(status));
}
template <class T, class E>
T Must(std::expected<T, E> result) {
  if (!result) Fail("provider or selected operation refused");
  if constexpr (!std::is_void_v<T>) return std::move(*result);
}
void Run(int rows) {
  constexpr std::uint64_t k = 512, n = 256, matrices = 2;
  constexpr int repeats = 64, samples = 7;
  auto execution = Must(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Must(execution->CreateStream());
  const auto native = Must(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  auto source = Must(llmp::kernels::decode::ProductsSelectedSource());
  auto launch = Must(source->Launch(0, *execution, stream, {}));
  auto arena = Must(kg::TensorArena::Create(8));
  auto* context = arena.context();
  const auto operand = [&](fmt::Encoding encoding, ggml_type type, std::uint64_t width,
                           std::uint64_t count, std::uint64_t groups) {
    kg::SelectedOperand out;
    out.desc.format = ir::Dense(encoding, ir::ShapeOf({width, count, groups}));
    out.desc.nb = ir::NaturalStrides(out.desc.format);
    auto* tensor =
        ggml_new_tensor_3d(context, type, static_cast<std::int64_t>(width),
                           static_cast<std::int64_t>(count), static_cast<std::int64_t>(groups));
    void* storage = nullptr;
    Check(cudaMalloc(&storage, ggml_nbytes(tensor)));
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(storage));
    out.tensor = kg::Ref(tensor);
    return out;
  };
  const std::array inputs{
      operand(fmt::Encoding::kBF16, GGML_TYPE_BF16, k, n, matrices),
      operand(fmt::Encoding::kF32, GGML_TYPE_F32, k, static_cast<std::uint64_t>(rows), matrices)};
  const std::array outputs{
      operand(fmt::Encoding::kF32, GGML_TYPE_F32, n, static_cast<std::uint64_t>(rows), matrices)};
  const std::vector<std::uint16_t> weights(k * n * matrices, 0x3F80);  // BF16 one
  const std::vector<float> x(k * static_cast<std::uint64_t>(rows) * matrices, 1.0F / k);
  auto* w_data = inputs[0].tensor.facts().data;
  auto* x_data = inputs[1].tensor.facts().data;
  auto* y_data = outputs[0].tensor.facts().data;
  Check(cudaMemcpy(w_data, weights.data(), weights.size() * sizeof(weights[0]),
                   cudaMemcpyHostToDevice));
  Check(cudaMemcpy(x_data, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
  ir::Node node;
  node.key = ir::Primitive(ir::Op::kMatMul);
  node.nsrc = 2;
  node.nout = 1;
  const auto implementations = source->Implementations();
  const auto name = rows == 8 ? "llmp.decode.vector.bf16.dense" : "llmp.decode.matrix.bf16.dense";
  const auto at = std::ranges::find(implementations, name, &llmp::execution::Implementation::name);
  if (at == implementations.end()) Fail("missing named implementation");
  auto call = Must(source->Lower(*at, node, inputs, outputs));
  if (call->scratch_bytes() || call->launches() != matrices) Fail("unexpected funding or launches");
  auto bound = Must(call->Bind(*at, *launch, {}));
  std::vector<float> result(n * static_cast<std::uint64_t>(rows) * matrices);
  const auto validate = [&] {
    Check(cudaStreamSynchronize(cuda_stream));
    Check(cudaMemcpy(result.data(), y_data, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::ranges::all_of(result, [](float value) { return value == 1.0F; }))
      Fail("output does not equal the independent constant formula");
  };
  for (int i = 0; i < 4; ++i) Must(bound->Run(native));
  validate();
  std::array<double, samples> micros{};
  for (auto& elapsed : micros) {
    Check(cudaMemsetAsync(y_data, 0xFF, result.size() * sizeof(float), cuda_stream));
    Check(cudaStreamSynchronize(cuda_stream));
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeats; ++r) Must(bound->Run(native));
    Check(cudaStreamSynchronize(cuda_stream));
    elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                  .count() /
              repeats;
    validate();
  }
  std::ranges::sort(micros);
  std::println(
      R"({{"implementation":"{}","rows":{},"k":{},"n":{},"matrices":{},"repeats":{},"samples":{},"median_us":{},"scratch_bytes":0,"output_value":1}})",
      name, rows, k, n, matrices, repeats, samples, micros[samples / 2]);
  const auto fence = Must(execution->Record(stream));
  Check(cudaStreamSynchronize(cuda_stream));
  if (Must(execution->Query(fence)) != llmp::providers::FenceState::kComplete)
    Fail("completion is not established");
  Must(execution->Release(fence));
  bound.reset();
  call.reset();
  launch.reset();
  Must(execution->DestroyStream(stream));
  Check(cudaFree(y_data));
  Check(cudaFree(x_data));
  Check(cudaFree(w_data));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || (std::string_view(argv[1]) != "8" && std::string_view(argv[1]) != "64")) {
    std::println(stderr, "usage: llmp_selected_product_rows 8|64");
    return 2;
  }
  Run(std::string_view(argv[1]) == "8" ? 8 : 64);
}
