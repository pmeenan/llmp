// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Plans across slots (slice J1c; docs/engine-components.md, "Plans across
// slots"). A step's lowering depends on its slots only through the state and
// verify-save addresses it binds (kernels/common/step_program.h Rebind), so
// one lowered program serves every slot assignment of a shape: the runner
// keeps it as a SharedProgram, and each assignment's plan-cache entry holds
// a SlotProgram over it. A SlotProgram binds the shared program to its own
// assignment whenever it binds, runs, positions or records it, so the
// descriptors always hold the slots of the step being queued; its tensor
// uses (the coverage check's) are its own assignment's. Each entry keeps its
// own recordings: a captured graph holds the addresses it was captured
// with, its entry's assignment, and is replayed only for that entry.
//
// Part of the engine core: vendor-free.

#ifndef LLMP_ENGINE_PLAN_SHARE_H_
#define LLMP_ENGINE_PLAN_SHARE_H_

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "kernels/common/step_program.h"

namespace llmp::engine {

// What sharing did (ModelRunner::share_stats), for the runner's report.
struct PlanShareStats {
  std::uint64_t lowered = 0;   // programs lowered and kept for sharing
  std::uint64_t shared = 0;    // plans made from a kept program instead of lowered
  std::uint64_t refused = 0;   // sharings refused (each planned by a lowering instead)
  std::uint64_t rebinds = 0;   // shared programs moved to another assignment
  double lowered_seconds = 0;  // the kept programs' planning: what a shared plan saves each time
  double shared_seconds = 0;   // making the shared plans
  double rebind_seconds = 0;   // the rebinds (and their binds)
};

// One lowered program and the slot assignment its descriptors hold.
struct SharedProgram {
  std::unique_ptr<kernels::StepProgram> program;
  std::vector<std::uint8_t> slots;             // the assignment it is bound for
  const kernels::StepLaunch* bound = nullptr;  // bound on since its last rebind; null: not
  std::vector<std::uint64_t> residues;         // ModelRunner::Residues of its first assignment
};

class SlotProgram final : public kernels::StepProgram {
 public:
  // `table`: `shared`'s RebindTable for `slots`. `stats` outlives it.
  SlotProgram(std::shared_ptr<SharedProgram> shared, std::vector<std::uint8_t> slots,
              std::vector<std::uint64_t> table, PlanShareStats* stats,
              bool owns_shared_bytes = true);

  // The shared program bound for this assignment on `launch`: rebound (if
  // another assignment holds it) and bound. Host work, between the queueing
  // of runs; refused with nothing queued.
  std::expected<void, kernels::StepFailure> Ensure(kernels::StepLaunch& launch) const;
  // This assignment's tensor uses, read from the shared program (after an
  // Ensure for it).
  std::expected<void, std::string> TakeTensors();
  // The same assignment at other addresses (a slot's state moved to
  // another region, R3e2): `table`, the shared program's RebindTable for
  // them, replaces this one's in place; the shared program, if bound for
  // it, is rebound at its next Ensure. False, nothing changed, for a table
  // of another length.
  bool Retable(std::span<const std::uint64_t> table);
  // Set by ModelRunner::RebindPlansOf after Retable so Ensure/TakeTensors/
  // BindPrepared run lazily on the plan's next use instead of thrashing the
  // shared program across every cached plan on each region move (M6 P4g).
  bool needs_rebind() const { return needs_rebind_; }
  void MarkNeedsRebind() { needs_rebind_ = true; }
  void ClearNeedsRebind() { needs_rebind_ = false; }
  const SharedProgram& shared() const { return *shared_; }
  std::span<const std::uint8_t> slots() const { return slots_; }

  void ConstructionPaid() override;
  base::Sha256Digest schedule_digest() const override { return program().schedule_digest(); }
  providers::CollectiveProvider* collective() const override { return program().collective(); }
  bool AllowsStream(providers::NativeStream stream) const override {
    return program().AllowsStream(stream);
  }
  std::uint64_t wire_ops() const override { return program().wire_ops(); }
  std::span<const PartitionConstant> partition_constants() const override {
    return program().partition_constants();
  }
  std::uint64_t scratch_bytes() const override { return program().scratch_bytes(); }
  std::uint64_t pool_bytes() const override { return program().pool_bytes(); }
  std::uint64_t private_pool_bytes() const override { return program().private_pool_bytes(); }
  std::uint64_t lane_scratch_bytes() const override { return program().lane_scratch_bytes(); }
  // Host bytes owned by this assignment wrapper: program bytes when primary,
  // rebind/wrapper tables only on shared aliases.
  std::uint64_t host_bytes() const override;
  bool owns_shared_bytes() const { return owns_shared_bytes_; }
  void set_owns_shared_bytes(bool owns) { owns_shared_bytes_ = owns; }
  std::uint64_t wrapper_host_bytes() const;
  std::uint64_t launches() const override { return program().launches(); }
  void ReportPlan(const kernels::PlanReportSink& sink) const override {
    program().ReportPlan(sink);
  }
  void StreamPlanReport(const kernels::PlanReportSink& sink) const override {
    program().StreamPlanReport(sink);
  }
  kernels::PlanCoverage plan_coverage() const override { return program().plan_coverage(); }
  std::span<const kernels::InputSlot> inputs() const override { return program().inputs(); }
  std::span<const kernels::OutputSlot> outputs() const override { return program().outputs(); }
  std::span<const kernels::OutputSlot> retained() const override { return program().retained(); }
  std::span<const kernels::TensorUse> tensors() const override { return tensors_; }
  const execution::BoundPlan* bound() const override { return program().bound(); }
  bool capturable() const override { return program().capturable(); }
  std::optional<std::span<const kernels::RoutedWeight>> weight_reads() const override {
    return program().weight_reads();
  }
  std::expected<void, kernels::StepFailure> Bind(kernels::StepLaunch& launch) override;
  std::expected<void, kernels::StepFailure> Position(std::span<const std::uint32_t> past) override;
  std::expected<void, kernels::StepFailure> Run(kernels::StepLaunch& launch,
                                                providers::NativeStream stream) const override;
  bool warm() const override { return program().warm(); }
  std::expected<void, kernels::StepFailure> RunWarm(kernels::StepLaunch& launch,
                                                    providers::NativeStream stream) const override;
  std::expected<std::unique_ptr<kernels::Recorded>, kernels::StepFailure> Record(
      kernels::StepLaunch& launch, providers::NativeStream stream,
      const kernels::StepLaunch::Body& body) const override;

 private:
  const kernels::StepProgram& program() const { return *shared_->program; }

  std::shared_ptr<SharedProgram> shared_;
  std::vector<std::uint8_t> slots_;
  std::vector<std::uint64_t> table_;
  std::vector<kernels::TensorUse> tensors_;
  kernels::StepLaunch* launch_ = nullptr;  // Bind's: Position's binding
  PlanShareStats* stats_;
  bool owns_shared_bytes_ = true;
  bool needs_rebind_ = false;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_PLAN_SHARE_H_
