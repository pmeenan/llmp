// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/plan_share.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>

namespace llmp::engine {

namespace kn = llmp::kernels;

SlotProgram::SlotProgram(std::shared_ptr<SharedProgram> shared, std::vector<std::uint8_t> slots,
                         std::vector<std::uint64_t> table, PlanShareStats* stats,
                         bool owns_shared_bytes)
    : shared_(std::move(shared)),
      slots_(std::move(slots)),
      table_(std::move(table)),
      stats_(stats),
      owns_shared_bytes_(owns_shared_bytes) {}

std::expected<void, kn::StepFailure> SlotProgram::Ensure(kn::StepLaunch& launch) const {
  SharedProgram& shared = *shared_;
  if (shared.slots == slots_ && shared.bound == &launch) return {};
  const auto started = std::chrono::steady_clock::now();
  if (shared.slots != slots_) {
    // Refused, the program is as it was: still another assignment's.
    if (auto moved = shared.program->Rebind(table_); !moved) return moved;
    shared.slots = slots_;
    shared.bound = nullptr;
    if (stats_ != nullptr) ++stats_->rebinds;
  }
  shared.bound = nullptr;
  if (auto bound = shared.program->Bind(launch); !bound) return bound;
  shared.bound = &launch;
  if (stats_ != nullptr)
    stats_->rebind_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return {};
}

std::expected<void, std::string> SlotProgram::TakeTensors() {
  if (shared_->slots != slots_)
    return std::unexpected("a shared program's tensor uses are another assignment's");
  const auto uses = program().tensors();
  tensors_.assign(uses.begin(), uses.end());
  return {};
}

bool SlotProgram::Retable(std::span<const std::uint64_t> table) {
  if (table.size() != table_.size()) return false;
  std::ranges::copy(table, table_.begin());
  if (shared_->slots == slots_) {
    shared_->slots.clear();
    shared_->bound = nullptr;
  }
  return true;
}

void SlotProgram::ConstructionPaid() {
  shared_->program->ConstructionPaid();
  kn::StepProgram::ConstructionPaid();
}

std::uint64_t SlotProgram::wrapper_host_bytes() const {
  return sizeof(*this) + (slots_.capacity() * sizeof(std::uint8_t)) +
         (table_.capacity() * sizeof(std::uint64_t)) +
         (tensors_.capacity() * sizeof(kn::TensorUse));
}

std::uint64_t SlotProgram::host_bytes() const {
  return (owns_shared_bytes_ ? program().host_bytes() + sizeof(SharedProgram) : 0ULL) +
         wrapper_host_bytes();
}

std::expected<void, kn::StepFailure> SlotProgram::Bind(kn::StepLaunch& launch) {
  launch_ = &launch;
  return Ensure(launch);
}

std::expected<void, kn::StepFailure> SlotProgram::Position(std::span<const std::uint32_t> past) {
  if (launch_ == nullptr)
    return std::unexpected(kn::StepFailure{.detail = "a shared step is positioned before binding"});
  if (auto ensured = Ensure(*launch_); !ensured) return ensured;
  return shared_->program->Position(past);
}

std::expected<void, kn::StepFailure> SlotProgram::Run(kn::StepLaunch& launch,
                                                      providers::NativeStream stream) const {
  if (auto ensured = Ensure(launch); !ensured) return ensured;
  return program().Run(launch, stream);
}

std::expected<void, kn::StepFailure> SlotProgram::RunWarm(kn::StepLaunch& launch,
                                                          providers::NativeStream stream) const {
  if (auto ensured = Ensure(launch); !ensured) return ensured;
  return program().RunWarm(launch, stream);
}

std::expected<std::unique_ptr<kn::Recorded>, kn::StepFailure> SlotProgram::Record(
    kn::StepLaunch& launch, providers::NativeStream stream,
    const kn::StepLaunch::Body& body) const {
  if (auto ensured = Ensure(launch); !ensured) return std::unexpected(ensured.error());
  return program().Record(launch, stream, body);
}

}  // namespace llmp::engine
