// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_ENGINE_BATCH_EXECUTION_H_
#define LLMP_ENGINE_BATCH_EXECUTION_H_

// Internal driver-owned implementation shared by the batch factory and actual
// step transaction. No caller can construct a batch or publish retirement.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "engine/batch_inventory.h"
#include "engine/batch_resources.h"
#include "engine/model_runner.h"
#include "engine/plan_account.h"
#include "engine/program_lifecycle.h"
#include "engine/runner_memory.h"
#include "engine/unproven_work.h"

namespace llmp::engine {
class StepTransaction;

struct PromptBatch::Data final : kernels::ResourceDependency,  // NOLINT(misc-multiple-inheritance)
                                 PagedModel {
  struct Backing final : kernels::ResourceDependency {
    Backing(HostPayment paid, PagedNode& node, int owner, std::uint32_t stream)
        : payment(std::move(paid)), memory(node, owner, stream) {}
    kernels::ResourceKeep Publish() { return Adopt(); }
    bool ready() const override { return open; }
    HostPayment payment, host_inputs_payment;
    std::unique_ptr<std::byte[]> host_inputs;  // NOLINT(modernize-avoid-c-arrays)
    Mapped activations, pool;
    RunnerMemory memory;
    bool open = true;

   protected:
    void Destroy() override;
  };
  struct Entry {
    // Host payment precedes the program, every plan descriptor and result.
    HostPayment payment, frame_payment;
    std::unique_ptr<kernels::StepProgram> built_program;
    double build_seconds = 0;
    ModelRunner::Plans::Entry plan;
    ModelRunner::Plans::Entry* cached = nullptr;
    ModelRunner::Plans::Entry& selected() { return cached ? *cached : plan; }
    StepAhead ahead;
    ProgramEnvelope measured;
    std::uint64_t inputs_first = 0;
    // A batch preallocates its transaction/control permission storage before
    // any numeric child. It is consumed exactly once at actual mint/use.
    std::shared_ptr<StepTransaction> transaction;
    std::shared_ptr<ModelRunner::RoutedFlight> route;
    bool consumed = false;
  };
  Data(HostPayment paid, ModelRunner& runner, PromptBatchInventory preview);
  kernels::ResourceKeep Publish() { return Adopt(); }
  bool ready() const override;
  std::uint32_t stream() const override;
  const catalog::Closure& fence_closure() const override { return empty; }
  std::vector<catalog::ExtentId> managed_extents() const override { return {}; }
  Status Release() override;
  Status Close();
  std::expected<std::size_t, std::string> Find(const ModelRunner& runner,
                                               const planner::StepShape& shape) const;

  bool Matches(std::size_t index, const planner::StepShape& shape) const;

  HostPayment payment;
  RunnerOwner owner;
  PromptBatchInventory inventory;
  kernels::ParentResources retained_parent;
  kernels::ResourceKeep backing_keep;
  Backing* backing = nullptr;
  std::vector<kernels::ExecutionResources> views;
  std::vector<Entry> entries;
  StepRuns runs{false};
  RequestExtension extension;
  RetainedModelRoot registered;
  catalog::Closure empty;
  PagedNode& node;
  const std::uint32_t stream_index;
  std::uint64_t output_first = 0, route_first = 0, route_bytes = 0, pinned_bytes = 0, pending = 0;
  std::byte* pinned = nullptr;
  bool private_resources = true, owns_request = false, closing = false, closed = false,
       published = false;
  // A batch step's end unproven (unproven_work.h): cleared by its fence.
  UnprovenMark unproven;
  // Every plan used from before the batch's first lookup to its close (its
  // lookups and installs among them) is spared by a reclaim; the runner's
  // plans not used since stay candidates for what the batch pays while it
  // owns the runner (F63). Released by every close that gets past the
  // batch's work in flight, a refused one too (F67).
  std::optional<PlanHold> hold;

 protected:
  void Destroy() override;

 private:
  // Close's releases, in order, up to the runner's ownership: a refusal
  // leaves the rest for a later close.
  Status Dismantle();
  // This callback is inaccessible as a caller-asserted drain override.
  Status RetireAfterFence(const FenceProof& proof) override;
  // A recovery's fence (PagedNode::RecoverAfterFence) retires it the same
  // way: the batch closes, its runner stays in service.
  Status AcknowledgeFence(const FenceProof& proof) override { return RetireAfterFence(proof); }
};
}  // namespace llmp::engine
#endif  // LLMP_ENGINE_BATCH_EXECUTION_H_
