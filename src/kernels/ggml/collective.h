// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_COLLECTIVE_H_
#define LLMP_KERNELS_GGML_COLLECTIVE_H_
#include <string_view>

#include "kernels/common/selected_operation.h"
#include "providers/collective.h"
struct ggml_tensor;
namespace llmp::kernels::ggml {
class LaunchContext;
constexpr bool IsCollective(std::string_view name) {
  return name == "llmp.all_reduce" || name == "llmp.all_gather" || name == "llmp.send" ||
         name == "llmp.recv";
}
// Carried by a custom descriptor. Resolve the tensor addresses at submission
// so a slot rebind cannot leave stale input or output pointers in a call.
struct CollectiveDescriptor {
  providers::CollectiveProvider* provider;
  std::uint64_t phase, scratch, row_bytes;
  std::uint32_t ordinal, ranks;
  providers::CollectiveOp op;
  providers::CollectiveElement element;
  std::uint8_t root;
};
void SetCollective(ggml_tensor* node, const CollectiveDescriptor& descriptor);
CollectiveDescriptor GetCollective(const ggml_tensor* node);
std::expected<void, KernelFailure> CheckCollective(const ggml_tensor* node);
using CopyBands = bool (*)(providers::NativeStream, std::uint64_t destination, std::uint64_t pitch,
                           std::uint64_t source, std::uint64_t width, std::uint64_t rows);
std::expected<void, KernelFailure> QueueCollective(providers::NativeStream stream,
                                                   const ggml_tensor* node, CopyBands copy,
                                                   bool* any_collective_queued = nullptr);
std::expected<void, KernelFailure> RunCollective(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml
#endif
