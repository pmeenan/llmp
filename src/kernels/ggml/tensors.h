// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML tensor descriptors over llmpalooza memory (D-053;
// docs/backend-proof.md#ggml-llamacpp-b29c606e2). An arena holds the
// metadata of a bounded number of tensors in a buffer llmpalooza owns, in a
// GGML context that never allocates tensor data (no_alloc). Operation
// nodes are built with GGML's own graph functions on context(), so their
// shapes, strides and operation parameters are upstream's, and Bind points
// each tensor at memory the caller owns and keeps valid. Tensors carry no
// GGML backend buffer: llmpalooza's launchers never read one.
//
// GGML aborts when a context runs out of room, so callers check Reserve
// before building nodes. Every build profile has this; only CUDA builds
// launch anything on it.

#ifndef LLMP_KERNELS_GGML_TENSORS_H_
#define LLMP_KERNELS_GGML_TENSORS_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ggml.h"
#include "kernels/common/selected_operation.h"

namespace llmp::kernels::ggml {

using kernels::BoundSelectedCall;
using kernels::KernelError;
using kernels::KernelFailure;
using kernels::SelectedCall;
using kernels::SelectedLaunch;
using kernels::SelectedOperand;
using kernels::SelectedPart;
using kernels::SelectedRoute;
using kernels::SelectedRouteBuffers;
using kernels::SelectedRowRange;
using kernels::SelectedSource;
using kernels::SelectedWeightRegroup;
using kernels::SelectedWorkspace;
using kernels::StorageType;
using kernels::TensorFacts;
using kernels::TensorRef;

// The vendor-free view of a descriptor that a selected source reads
// (kernels/common/tensor_ref.h); null for a null tensor.
TensorRef Ref(const ggml_tensor* tensor);
// The descriptor behind a reference made by Ref; null for an empty
// reference or one another backend made.
ggml_tensor* TensorOf(const TensorRef& ref);
// The source-facing storage type of a GGML type (kOther when no source
// reads it).
StorageType StorageOf(ggml_type type);

// A selected call's marker is an ordinary dense output with all physical
// inputs attached. It is never submitted to a third-party graph dispatcher.
struct SelectedNode {
  ggml_tensor* tensor = nullptr;
  const execution::Implementation* implementation = nullptr;
  std::unique_ptr<SelectedCall> call;
  // Separate non-view outputs beyond `tensor` (multi_separate selected calls)
  // so concurrent lane ordering tracks their write hazards too.
  std::vector<const ggml_tensor*> extra_outputs{};
};

class TensorArena {
 public:
  // Room for `tensors` tensors, views and operation nodes.
  static std::expected<TensorArena, KernelFailure> Create(std::size_t tensors);
  // Exactly `bytes` of metadata (at least one tensor's): what an earlier
  // build of the same graph used (a sized arena), standing
  // for the `stands_for` bytes that build was checked against (Reserve
  // answers as it did there; 0: for itself).
  static std::expected<TensorArena, KernelFailure> CreateBytes(std::size_t bytes,
                                                               std::size_t stands_for = 0);
  // Every tensor forgotten: the arena is empty again (a scratch arena's
  // reuse). Nothing built on it may be used afterwards.
  void Reset();
  // Ends a sized arena's standing for its estimate (CreateBytes), once the
  // identical build is done: later checks see its own room.
  void Seal() { stands_for_ = 0; }

  TensorArena(TensorArena&& other) noexcept;
  TensorArena& operator=(TensorArena&& other) noexcept;
  TensorArena(const TensorArena&) = delete;
  TensorArena& operator=(const TensorArena&) = delete;
  ~TensorArena();

  // The context GGML's graph functions build on.
  ggml_context* context() const { return context_.get(); }
  // The host bytes it holds: metadata and bounded graph traversal scratch.
  std::size_t bytes() const { return capacity_ + (visited_.size() * sizeof(ggml_tensor*)); }
  // Per-arena graph traversal scratch. GraphOrder clears it before use;
  // independent or concurrent traversals need independent arenas.
  std::span<ggml_tensor*> graph_visited() { return visited_; }
  std::size_t graph_capacity() const { return graph_capacity_; }
  // The bytes its tensors use of them (GGML's used memory).
  std::size_t used() const;
  // Refused unless `tensors` more fit.
  std::expected<void, KernelFailure> Reserve(std::size_t tensors) const;

  // Points tensor at `address`, which must hold ggml_nbytes(tensor) bytes
  // that the caller owns until every launch reading or writing them has
  // completed. Views made afterwards follow it; make them after binding.
  static void Bind(ggml_tensor* tensor, std::uint64_t address);

 private:
  struct Free {
    void operator()(ggml_context* context) const;
  };
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): uninitialized arena backing
  TensorArena(std::unique_ptr<std::byte[]> buffer, ggml_context* context, std::size_t capacity,
              std::vector<ggml_tensor*> visited, std::size_t graph_capacity);

  // The metadata, before the context that uses it. Not zeroed: GGML
  // writes every object it makes there in full (its own contexts take
  // malloc's memory), and a plan's estimate is several times what its
  // build uses, so zeroing it was most of an arena's cost.
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): uninitialized arena backing
  std::unique_ptr<std::byte[]> buffer_;
  std::unique_ptr<ggml_context, Free> context_;
  std::size_t capacity_ = 0;
  std::size_t stands_for_ = 0;         // CreateBytes
  std::vector<ggml_tensor*> visited_;  // counted by bytes(), retained through Seal
  std::size_t graph_capacity_ = 0;     // every reached tensor, including omitted leaves
};

// The GGML type of a type name (an artifact index's "Q8_0" or GGML's own
// "q8_0"), if GGML has one.
std::expected<ggml_type, KernelFailure> GgmlTypeOf(std::string_view name);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_TENSORS_H_
