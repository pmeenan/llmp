// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/file_transfers.h"

#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/support.h"
#include "platform/direct_io.h"
#include "providers/direct_reader.h"
#include "scheduler/commands.h"
#include "scheduler/programs.h"

namespace llmp::engine {
namespace {
namespace sc = llmp::scheduler;
using support::Error;

// One transfer: submitted once its slot's lease is taken, finished once
// the storage lane proved its end (StorageResult says how).
class TransferProgram final : public sc::ReportingProgram {
 public:
  TransferProgram(sc::ProgramDone& done, catalog::Closure closure, providers::ReadSpec spec,
                  std::shared_ptr<sc::StorageResult> result)
      : ReportingProgram(done),
        closure_(std::move(closure)),
        spec_(spec),
        result_(std::move(result)) {}

  sc::Step Advance(sc::TaskContext& context) override {
    if (submitted_) {
      std::ignore = context.TakeFailure();  // the result says what failed
      const bool done = result_->concluded && result_->started &&
                        result_->outcome == sc::Outcome::kSucceeded &&
                        result_->bytes == spec_.length;
      return sc::Step::Finish(done ? sc::TaskOutcome::kSucceeded : sc::TaskOutcome::kFailed);
    }
    const auto submitted = context.SubmitStorage(closure_, spec_, result_);
    if (!submitted) {
      if (submitted.error() == sc::WorkError::kBusy) {
        return sc::Step::Yield();  // no mailbox now: again next turn
      }
      return Fail(submitted.error());
    }
    submitted_ = true;
    return sc::Step::Wait();
  }

 private:
  catalog::Closure closure_;
  providers::ReadSpec spec_;
  std::shared_ptr<sc::StorageResult> result_;
  bool submitted_ = false;
};

}  // namespace

FileTransfers::FileTransfers(PagedNode& node) : node_(node) {}

FileTransfers::~FileTransfers() {
  for (std::uint32_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].busy) std::ignore = Wait(i);
  }
}

std::uint32_t FileTransfers::usable_slots() const {
  std::uint32_t n = 0;
  for (const Slot& s : slots_) n += s.lost ? 0U : 1U;
  return n;
}

Status FileTransfers::Open(std::uint32_t count, std::uint64_t slot_bytes) {
  if (!slots_.empty()) return Error("file transfers' staging is set apart once");
  if (count == 0 || slot_bytes == 0 || slot_bytes % platform::kDirectIoAlignment != 0) {
    return Error("file transfers need slots, each a whole number of direct-I/O blocks");
  }
  slot_bytes_ = slot_bytes;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::vector<catalog::ExtentId> extents;
    auto pinned = node_.Pinned(slot_bytes + platform::kDirectIoAlignment, kShared, extents);
    if (!pinned) return std::unexpected(pinned.error());
    Slot slot;
    slot.base = *pinned;
    slot.memory = static_cast<std::byte*>(support::Pointer(
        support::Round(reinterpret_cast<std::uintptr_t>(slot.base), platform::kDirectIoAlignment)));
    if (extents.size() != 1) {
      // Not cataloged in the device domain (a discrete GPU's host domain):
      // nothing a closure could lease, so it is not used.
      std::ignore = node_.FreePinned(slot.base);
      return Error("file transfers' staging is not a leasable extent");
    }
    const auto closure_of = [&]() -> Status {
      auto closure = node_.catalog().ClosureOfExtents(extents);
      if (!closure) return Error("the file transfers' staging has no closure");
      slot.closure = std::move(*closure);
      return {};
    };
    // The catalog is the scheduler thread's once the node runs.
    if (auto made =
            node_.threaded() ? node_.Call(closure_of, "the file transfers' staging") : closure_of();
        !made) {
      std::ignore = node_.FreePinned(slot.base);
      return made;
    }
    slots_.push_back(std::move(slot));
  }
  return {};
}

Status FileTransfers::Start(std::uint32_t slot, int fd, std::uint64_t offset, std::uint64_t bytes,
                            bool write) {
  if (slot >= slots_.size() || slots_[slot].busy || slots_[slot].lost) {
    return Error("a file transfer's slot is busy or lost");
  }
  if (fd < 0 || bytes == 0 || bytes > slot_bytes_ || bytes % platform::kDirectIoAlignment != 0 ||
      offset % platform::kDirectIoAlignment != 0) {
    return Error("a file transfer off its slot or the direct-I/O alignment");
  }
  Slot& s = slots_[slot];
  s.done = std::make_shared<sc::ProgramDone>();
  s.result = std::make_shared<sc::StorageResult>();
  const providers::ReadSpec spec{
      .fd = fd,
      .offset = offset,
      .memory = s.memory,
      .length = bytes,
      .kind = write ? providers::IoKind::kWrite : providers::IoKind::kRead,
      .background = false};
  s.request = node_.Submit(std::make_unique<TransferProgram>(*s.done, s.closure, spec, s.result));
  s.bytes = bytes;
  s.busy = true;
  ++started_;
  return {};
}

FileTransfers::Result FileTransfers::Wait(std::uint32_t slot) {
  if (slot >= slots_.size() || !slots_[slot].busy) return {};
  Slot& s = slots_[slot];
  // Until its program is gone: the storage lane proved the transfer's end
  // (or it never started), and nothing touches the slot any more.
  const Status awaited = node_.Await(*s.done, "a file transfer", s.request);
  s.busy = false;
  const sc::StorageResult r = *s.result;
  s.done.reset();
  s.result.reset();
  Result out;
  if (!r.concluded || !r.started) {
    out.why = awaited ? "it was not started" : awaited.error();
    return out;
  }
  out.bytes = r.bytes;
  if (r.outcome == sc::Outcome::kSucceeded && r.bytes == s.bytes) {
    out.outcome = Outcome::kDone;
    moved_bytes_ += r.bytes;
    return out;
  }
  out.outcome = Outcome::kFailed;
  if (r.outcome == sc::Outcome::kCancelled) {
    out.why = "it was cancelled";
  } else if (r.outcome == sc::Outcome::kSucceeded) {
    out.why = std::format("it moved {} of {} bytes", r.bytes, s.bytes);
  } else {
    out.why = std::format("an I/O error after {} of {} bytes", r.bytes, s.bytes);
  }
  return out;
}

void FileTransfers::Lose(std::uint32_t slot) {
  if (slot >= slots_.size() || slots_[slot].lost) return;
  slots_[slot].lost = true;
  node_.KeepPinned(slots_[slot].base);
}

}  // namespace llmp::engine
