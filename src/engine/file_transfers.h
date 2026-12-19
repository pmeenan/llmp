// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Host-file transfers on the node's storage lane (M6 R5b2e; D-034, D-048):
// a few slots of pinned staging, each cataloged (kStaging), between which
// and a direct-I/O descriptor the storage lane moves bytes while the driver
// goes on. The entry spill store's writes and restores pipeline through it
// (runtime/entry_spill.cc): the driver copies a block into a free slot and
// starts its write, then the next, and waits only for a slot it needs again
// or for the last transfer.
//
// Each transfer is a task program (scheduler::TaskContext::SubmitStorage)
// that leases its slot's extent until the storage lane proved the
// transfer's end: the slot is reused only once that program is gone, and a
// failed, cancelled or short transfer is reported as such, never as done. A
// transfer whose end is never proven keeps its program, its lease and its
// slot to the process's end, and the driver's wait for it is the hang
// ladder's (PagedNode::Await's patience; D-102). A device copy into or out
// of a slot whose end is unproven loses the slot (Lose): it goes to the
// node's quarantine and is never used again.
//
// The driver's (the node's one driving thread). The slots are set apart
// once, at the runtime's start (as the turn checkpoints' staging is), so a
// budget full of reclaimable state never starves a spill made to relieve it.

#ifndef LLMP_ENGINE_FILE_TRANSFERS_H_
#define LLMP_ENGINE_FILE_TRANSFERS_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "catalog/catalog.h"
#include "engine/paged_node.h"

namespace llmp::scheduler {
struct ProgramDone;
struct StorageResult;
}  // namespace llmp::scheduler

namespace llmp::engine {

class FileTransfers {
 public:
  enum class Outcome : std::uint8_t {
    kNotStarted,  // it never reached the file (refused, or cancelled before its submission)
    kDone,        // every byte moved
    kFailed,      // ended (an error, cancelled or short): it touches the file and slot no more
  };
  struct Result {
    Outcome outcome = Outcome::kNotStarted;
    std::uint64_t bytes = 0;  // moved
    std::string why;          // when not done
  };

  explicit FileTransfers(PagedNode& node);
  FileTransfers(const FileTransfers&) = delete;
  FileTransfers& operator=(const FileTransfers&) = delete;
  FileTransfers(FileTransfers&&) = delete;
  FileTransfers& operator=(FileTransfers&&) = delete;
  // Waits for every transfer still in flight; the slots' memory is the
  // node's (freed at its teardown).
  ~FileTransfers();

  // Sets apart `count` slots of `slot_bytes` each (aligned for direct I/O).
  Status Open(std::uint32_t count, std::uint64_t slot_bytes);
  std::uint32_t slots() const { return static_cast<std::uint32_t>(slots_.size()); }
  std::uint64_t slot_bytes() const { return slot_bytes_; }
  // Whether the slot may be used (not lost).
  bool usable(std::uint32_t slot) const { return slot < slots_.size() && !slots_[slot].lost; }
  std::uint32_t usable_slots() const;
  bool busy(std::uint32_t slot) const { return slot < slots_.size() && slots_[slot].busy; }
  std::byte* memory(std::uint32_t slot) const { return slots_.at(slot).memory; }

  // Starts moving `bytes` (a multiple of the direct-I/O alignment, at most
  // slot_bytes) between the slot's memory and `fd` at `offset`, without
  // waiting: a write from the slot, or a read into it. Refused (nothing
  // started) for a busy or lost slot or bad arguments.
  Status Start(std::uint32_t slot, int fd, std::uint64_t offset, std::uint64_t bytes, bool write);
  // Waits for the slot's transfer to end (proven by the storage lane), and
  // says how it ended. A slot with none ended says kNotStarted.
  Result Wait(std::uint32_t slot);
  // A device copy into or out of the slot's memory whose end is unproven:
  // the slot is never used again (the node's quarantine keeps it).
  void Lose(std::uint32_t slot);

  // Transfers started and the bytes they moved whole (counts only).
  std::uint64_t started() const { return started_; }
  std::uint64_t moved_bytes() const { return moved_bytes_; }

 private:
  struct Slot {
    void* base = nullptr;
    std::byte* memory = nullptr;
    catalog::Closure closure;
    bool busy = false;
    bool lost = false;
    std::uint64_t request = 0;
    std::uint64_t bytes = 0;
    std::shared_ptr<scheduler::ProgramDone> done;
    std::shared_ptr<scheduler::StorageResult> result;
  };

  PagedNode& node_;
  std::uint64_t slot_bytes_ = 0;
  std::vector<Slot> slots_;
  std::uint64_t started_ = 0;
  std::uint64_t moved_bytes_ = 0;
};

}  // namespace llmp::engine

#endif  // LLMP_ENGINE_FILE_TRANSFERS_H_
