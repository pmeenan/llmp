// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

#include "ir/op.h"
#include "kernels/decode/products.h"

namespace llmp::kernels::decode::i16 {
// Explicit approximate activation contract; never the exact F32 vector API.
// A negative d means this entire block must read original F32 activations.
struct alignas(8) I16Block {
  float d;
  std::uint32_t padding;
  std::int32_t hi[8], lo[8];
};
static_assert(sizeof(I16Block) == ir::kI16PreparedBlockBytes && alignof(I16Block) == 8);
struct Input {
  const float* x = nullptr;
  std::uint64_t k = 0, rows = 0, stride = 0;  // float elements
};
std::expected<std::uint64_t, std::string> WorkspaceBytes(const Input& input);
// Queues exactly one launch. The explicit graph activation payload is paid,
// immutable for each reader, and disjoint from raw X, W and Y through completion.
Status RunPrepare(const Input& input, void* prepared, std::uint64_t bytes, Stream stream);
Status RunPrepared(const Product& product, const void* prepared, std::uint64_t bytes,
                   Stream stream);
std::expected<std::uint64_t, std::string> WorkspaceBytes(const Product& product);
// Y must be disjoint from X and every weight part. Workspace must be
// eight-byte-aligned and disjoint from all operands through completion.
// No allocation, no capture-time host synchronization; queues prepare then dot.
Status Run(const Product& product, void* workspace, std::uint64_t bytes, Stream stream);
}  // namespace llmp::kernels::decode::i16
