// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/collective.h"

#include <cstring>

#include "ggml.h"

namespace llmp::kernels::ggml {
namespace {
char collective_tag;
}  // namespace

void SetCollective(ggml_tensor* node, const CollectiveDescriptor& descriptor) {
  static_assert(sizeof(descriptor) <= sizeof(node->op_params));
  node->op = GGML_OP_CUSTOM;
  node->extra = &collective_tag;
  std::memcpy(node->op_params, &descriptor, sizeof(descriptor));
}
CollectiveDescriptor GetCollective(const ggml_tensor* node) {
  CollectiveDescriptor d{};
  std::memcpy(&d, node->op_params, sizeof(d));
  return d;
}
std::expected<void, KernelFailure> CheckCollective(const ggml_tensor* node) {
  if (!node || node->op != GGML_OP_CUSTOM || node->extra != &collective_tag || !node->data ||
      !ggml_is_contiguous(node))
    return std::unexpected(KernelFailure{.detail = "invalid collective descriptor"});
  const auto d = GetCollective(node);
  const auto* x = node->src[0];
  using Op = providers::CollectiveOp;
  const bool gather = d.op == Op::kAllGather;
  if (!d.provider || !d.phase || d.phase % 64 || !d.ranks || d.root >= d.ranks ||
      (d.op != Op::kAllReduceSum && !gather && d.op != Op::kBroadcast) ||
      ((d.row_bytes != 0) != (d.scratch != 0)) ||
      (d.scratch &&
       (!gather || !x || ggml_nbytes(x) % d.row_bytes || d.row_bytes > ggml_nbytes(x))) ||
      (x && gather && ggml_nbytes(x) > UINT64_MAX / d.ranks) ||
      (!x && d.op != providers::CollectiveOp::kBroadcast) ||
      (x && (!x->data || !ggml_is_contiguous(x) || x->type != node->type ||
             ggml_nbytes(node) !=
                 ggml_nbytes(x) * (d.op == providers::CollectiveOp::kAllGather ? d.ranks : 1U))))
    return std::unexpected(KernelFailure{.detail = "invalid collective operands"});
  return {};
}

std::expected<void, KernelFailure> QueueCollective(providers::NativeStream stream,
                                                   const ggml_tensor* node, CopyBands copy,
                                                   bool* any_collective_queued) {
  if (auto valid = CheckCollective(node); !valid) return valid;
  const auto d = GetCollective(node);
  const auto* x = node->src[0];
  if (d.scratch && !copy) return std::unexpected(KernelFailure{.detail = "missing gather copy"});
  const auto output = reinterpret_cast<std::uint64_t>(node->data);
  const providers::CollectiveCall call{
      .op = d.op,
      .element = d.element,
      .root = d.root,
      .ordinal = d.ordinal,
      .count = static_cast<std::uint64_t>(ggml_nelements(x ? x : node)),
      .input = x ? reinterpret_cast<std::uint64_t>(x->data) : 0,
      .output = d.scratch ? d.scratch : output,
      .phase = d.phase};
  if (auto queued = d.provider->Queue(stream, call); !queued) {
    const bool uncertain = queued.error().error == providers::ProviderError::kUnknown;
    if (uncertain && any_collective_queued) *any_collective_queued = true;
    return std::unexpected(KernelFailure{uncertain ? KernelError::kUnknown : KernelError::kRejected,
                                         queued.error().detail});
  }
  if (any_collective_queued) *any_collective_queued = true;
  if (d.scratch) {
    // One rank-major exchange, then interleave rank bands in device memory.
    const auto bytes = ggml_nbytes(x);
    for (std::uint32_t rank = 0; rank < d.ranks; ++rank) {
      if (!copy(stream, output + rank * d.row_bytes, d.ranks * d.row_bytes,
                d.scratch + rank * bytes, d.row_bytes, bytes / d.row_bytes))
        return std::unexpected(
            KernelFailure{KernelError::kUnknown, "collective gather unpack failed"});
    }
  }
  return {};
}

}  // namespace llmp::kernels::ggml
