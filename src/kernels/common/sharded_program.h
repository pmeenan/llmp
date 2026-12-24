// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_COMMON_SHARDED_PROGRAM_H_
#define LLMP_KERNELS_COMMON_SHARDED_PROGRAM_H_
#include "kernels/common/step_program.h"
#include "providers/collective_schedule.h"

namespace llmp::planner {
struct CollectiveGroup;
}
namespace llmp::kernels {
// Local kernels run in IR order on the same stream. The binding owns their
// descriptors and supplies contiguous physical operands for communication.
struct ShardBinding {
  providers::CollectiveProvider& provider;
  providers::CollectiveLimits limits;
  providers::NativeStream main;
  std::uint64_t phase;
  std::function<std::uint64_t(ir::TensorId)> address;
  std::function<bool(providers::NativeStream, std::size_t, std::size_t)> local;
  std::vector<InputSlot> inputs{};
  std::vector<OutputSlot> outputs{};
  std::vector<TensorUse> tensors{};
  std::uint64_t scratch = 0, descriptor_bytes = 0;
};
class ShardedProgram final : public StepProgram {
 public:
  static std::expected<std::unique_ptr<ShardedProgram>, std::string> Lower(
      const ir::Graph&, std::span<const planner::CollectiveGroup>, ShardBinding);
  std::uint64_t wire_ops() const override { return wires_; }
  providers::CollectiveProvider* collective() const override { return &binding_.provider; }
  base::Sha256Digest schedule_digest() const override { return digest(); }
  base::Sha256Digest digest() const {
    return providers::ScheduleDigest(calls_, binding_.provider.Facts().backend_name,
                                     binding_.limits);
  }
  std::span<const providers::CollectiveCall> calls() const { return calls_; }
  std::uint64_t scratch_bytes() const override { return binding_.scratch; }
  std::uint64_t host_bytes() const override;
  std::uint64_t launches() const override { return nodes_ + 2 * wires_; }
  bool AllowsStream(providers::NativeStream s) const override {
    return s.handle == binding_.main.handle;
  }
  bool capturable() const override { return binding_.provider.Facts().supports_graph_capture; }
  std::span<const InputSlot> inputs() const override { return binding_.inputs; }
  std::span<const OutputSlot> outputs() const override { return binding_.outputs; }
  std::span<const TensorUse> tensors() const override { return binding_.tensors; }
  std::expected<void, StepFailure> Bind(StepLaunch&) override { return {}; }
  std::expected<void, StepFailure> Run(StepLaunch&, providers::NativeStream) const override;

 private:
  explicit ShardedProgram(ShardBinding binding) : binding_(std::move(binding)) {}
  ShardBinding binding_;
  std::vector<providers::CollectiveCall> calls_;
  std::vector<std::size_t> positions_;
  std::uint64_t wires_ = 0;
  std::size_t nodes_ = 0;
};
}  // namespace llmp::kernels
#endif
