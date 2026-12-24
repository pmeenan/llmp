// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/common/sharded_program.h"

#include <algorithm>

#include "planner/partition.h"
namespace llmp::kernels {
std::expected<std::unique_ptr<ShardedProgram>, std::string> ShardedProgram::Lower(
    const ir::Graph& graph, std::span<const planner::CollectiveGroup> groups,
    ShardBinding binding) {
  using Op = ir::Op;
  using El = providers::CollectiveElement;
  using Wire = providers::CollectiveOp;
  const auto facts = binding.provider.Facts();
  if (!binding.phase || binding.phase % 64 || !binding.address || !binding.local ||
      facts.limits != binding.limits || facts.world_size != binding.limits.world_size ||
      facts.rank >= facts.world_size)
    return std::unexpected("invalid rank binding");
  std::unique_ptr<ShardedProgram> result(new ShardedProgram(std::move(binding)));
  auto& b = result->binding_;
  result->nodes_ = graph.nodes().size();
  for (std::size_t i = 0; i < result->nodes_; ++i) {
    const auto& n = graph.nodes()[i];
    const auto op = n.key.op;
    if (op == Op::kAllToAll)
      return std::unexpected("all-to-all needs a separate exchange schedule");
    if (op != Op::kAllGather && op != Op::kAllReduce && op != Op::kSend && op != Op::kRecv)
      continue;
    const auto params = n.Params<ir::CollectiveParams>();
    const auto group = std::ranges::find(groups, params.group, &planner::CollectiveGroup::group);
    if (group == groups.end() || group->devices.size() != facts.world_size ||
        std::ranges::count(groups, params.group, &planner::CollectiveGroup::group) != 1)
      return std::unexpected("missing or ambiguous collective group");
    for (std::size_t rank = 0; rank < group->devices.size(); ++rank)
      if (group->devices[rank] != rank)
        return std::unexpected("collective group differs from provider rank order");
    const bool recv = op == Op::kRecv, send = op == Op::kSend;
    const auto id = recv ? n.out[0] : n.src[0];
    const auto& t = graph.tensor(id);
    const auto& output = send ? t : graph.tensor(n.out[0]);
    if (!ir::IsContiguous(t) || !ir::IsContiguous(output))
      return std::unexpected("collective needs dense buffers");
    providers::CollectiveCall c{.op = Wire::kAllReduceSum,
                                .element = El::kByte,
                                .count = 1,
                                .input = recv ? 0 : b.address(id),
                                .output = send ? 0 : b.address(n.out[0]),
                                .phase = b.phase};
    if (send) c.output = c.input;  // In-place broadcast roots never write back.
    if (!c.output || (!recv && !c.input)) return std::unexpected("missing collective operand");
    std::uint64_t width = 4;
    switch (t.format.encoding) {
      case format::Encoding::kF32:
        c.element = El::kF32;
        break;
      case format::Encoding::kI32:
        c.element = El::kI32;
        break;
      case format::Encoding::kF16:
        c.element = El::kF16;
        width = 2;
        break;
      case format::Encoding::kBF16:
        c.element = El::kBf16;
        width = 2;
        break;
      default:
        return std::unexpected("unsupported collective element");
    }
    if (send || recv) {
      if (facts.world_size != 2 || params.peer != 1 - facts.rank)
        return std::unexpected("point transfer needs a two-rank group");
      // The root keeps its input, the peer receives. Both lower to the same digest.
      c.op = Wire::kBroadcast;
      c.root = static_cast<std::uint8_t>(recv ? params.peer : facts.rank);
    }
    std::uint64_t rows = 1;
    for (std::size_t d = 0; d < t.shape().ne.size(); ++d) {
      auto size = t.ne(d);
      if (op == Op::kAllGather) {
        c.op = Wire::kAllGather;
        if (d == params.dim &&
            (size > UINT64_MAX / facts.world_size || output.ne(d) != size * facts.world_size))
          return std::unexpected("gather width");
      }
      auto& product = op == Op::kAllGather && d > params.dim ? rows : c.count;
      if (!size || product > UINT64_MAX / size) return std::unexpected("collective size overflow");
      product *= size;
    }
    const auto wires = providers::WireOpsFor(c, b.limits);
    if (!wires || rows > (UINT32_MAX - result->wires_) / wires)
      return std::unexpected("invalid wire schedule");
    if (c.count > UINT64_MAX / width / (op == Op::kAllGather ? facts.world_size : 1U))
      return std::unexpected("collective stride overflow");
    const auto stride = c.count * width;
    const auto out_stride = op == Op::kAllGather ? stride * facts.world_size : stride;
    if (rows > (UINT64_MAX - c.output) / out_stride || rows > (UINT64_MAX - c.input) / stride)
      return std::unexpected("collective address overflow");
    const auto covered = [&](std::uint64_t address, std::uint64_t bytes) {
      return std::ranges::any_of(b.tensors, [&](const TensorUse& use) {
        return use.address && use.address <= address && use.bytes <= UINT64_MAX - use.address &&
               bytes <= use.bytes && address - use.address <= use.bytes - bytes;
      });
    };
    if ((!recv && !covered(c.input, rows * stride)) || !covered(c.output, rows * out_stride))
      return std::unexpected("uncovered collective operand");
    for (std::uint64_t row = 0; row < rows; ++row) {
      c.ordinal = static_cast<std::uint32_t>(result->wires_);
      result->calls_.push_back(c);
      result->positions_.push_back(i);
      result->wires_ += wires;
      c.input += stride;
      c.output += out_stride;
    }
  }
  if (!result->wires_) return std::unexpected("no collectives in partition");
  b.address = {};  // Only the local kernel ranges need their bindings at run time.
  b.inputs.push_back({.device_address = b.phase,
                      .bytes = sizeof(providers::PhaseControl),
                      .kind = InputKind::kStepBytes,
                      .phase_control = true});
  b.tensors.push_back(
      {.address = b.phase, .bytes = sizeof(providers::PhaseControl), .role = ir::Role::kInput});
  return result;
}
std::uint64_t ShardedProgram::host_bytes() const {
  return sizeof(*this) + binding_.descriptor_bytes + calls_.capacity() * sizeof(calls_[0]) +
         positions_.capacity() * sizeof(positions_[0]) +
         binding_.inputs.capacity() * sizeof(InputSlot) +
         binding_.outputs.capacity() * sizeof(OutputSlot) +
         binding_.tensors.capacity() * sizeof(TensorUse);
}
std::expected<void, StepFailure> ShardedProgram::Run(StepLaunch&,
                                                     providers::NativeStream stream) const {
  if (!AllowsStream(stream))
    return std::unexpected(StepFailure{.detail = "collective on auxiliary stream"});
  auto& provider = binding_.provider;
  if (!provider.Health().connected)
    return std::unexpected(StepFailure{StepError::kRejected, "collective disconnected"});
  bool any_collective_queued = false;
  const auto fail = [&](std::string detail) {
    if (any_collective_queued) provider.Abort(providers::CollectiveError::kLocalAbort);
    return std::unexpected(StepFailure{StepError::kUnknown, std::move(detail)});
  };
  std::size_t start = 0;
  for (std::size_t i = 0; i < calls_.size(); ++i) {
    if (start < positions_[i] && !binding_.local(stream, start, positions_[i]))
      return fail("local rank kernel");
    if (auto queued = provider.Queue(stream, calls_[i]); !queued) {
      if (!any_collective_queued && !provider.Health().connected)
        return std::unexpected(StepFailure{StepError::kRejected, queued.error().detail});
      return fail(queued.error().detail);
    }
    any_collective_queued = true;
    start = positions_[i] + 1;
  }
  if (start < nodes_ && !binding_.local(stream, start, nodes_)) return fail("local rank tail");
  return {};
}
}  // namespace llmp::kernels
