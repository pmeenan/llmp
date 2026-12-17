// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The entry spill store (D-055 as amended 2026-12-17;
// docs/retention-policy.md#victims-spill-and-exhaustion, "As built: the
// spill store"): where retained entries' state lives on disk, block by
// block, and the one durable format that carries it across a restart.
//
// - Slots in slabs. State is spilled in slots of one state block each
//   (2 MiB, the catalog's extent) in a few slab files beneath the spill
//   role (`entries/slab-<N>.spill`, the directory 0700, files 0600, D-014),
//   each made whole and its space allocated before anything is written
//   (slab_slots slots, 1 GiB by default; the last only as many as the
//   spill capacity S_spill leaves), at most S_spill in all. A slot freed is punched (its space
//   returned) once every transfer touching it has retired, and allocated again before it is written
//   again.
// - Block identity and sharing. A shared block is identified by its
//   catalog lineage and content generation (BlockKey): spilling another
//   entry that names a block already on disk (or being written) writes
//   nothing and takes a reference; a slot is freed when no entry refers to
//   it. A restored block keeps its slot: Bind adds the lineage it is
//   claimed under again, so evicting it once more writes nothing. An
//   entry's private blocks (its partial tail block and mutable snapshot,
//   in order) are its alone. Only newly written bytes are charged to the
//   spill write budget (memory/spill_budget.h), before any space is
//   reserved: a refused spill allocates nothing. The budget's level is kept
//   beside `entries/` (`write-budget`, unsynced, rewritten before each
//   charge) whether or not entries are, so a restart cannot refill it.
// - Writes. The store hands out where to write (Transfer); its owner moves
//   the bytes (the storage lane, direct I/O) and reports each write's
//   outcome once its I/O has retired, with the XXH3-128 of the bytes it
//   wrote. A slot is published only then. A write that never started
//   frees it and its charge is refunded; a known failure frees it; an
//   uncertain one (it may still change the slot) quarantines it: never
//   reused, never published, counted against S_spill, and its slab kept
//   open, until the process ends. An entry is restorable (kSpilled) once
//   every slot it needs is published; one whose write fails ends.
// - Reads. A restore's transfers carry each slot's digest; Verify checks
//   the bytes as they landed in host memory before any device copy. A
//   mismatch is an integrity failure (Corrupt): every entry using that
//   block ends, and its owner recomputes. A slot read is freed (and
//   punched) only after EndRead says its read retired.
// - Durability (keep_across_restart, D-105): no write is synced. Persist,
//   at idle or a graceful stop, writes one manifest (`entries/manifest`):
//   versioned, sealed with its own XXH3-128 (durable_record.h), written
//   atomically (a synced temporary file renamed over it, the directory
//   synced), recording the build, the slab files' identities, every spilled
//   entry's identity (artifact, layout), tokens and last use, and its blocks
//   with their digests; the slabs' data is synced first, so a manifest
//   that survives a power loss names blocks that did too. The next process
//   adopts the entries a valid manifest names (within retention, a last use
//   past the start's clock counting as now, their digests checked at restore);
//   slab files it does not name are removed, and slots no adopted entry
//   uses are punched. Without
//   keep_across_restart, or with a manifest that does not validate, startup
//   removes `entries/` whole (a crashed write's `manifest.tmp` goes either
//   way). The first slot freed, or entry it names ended, after a manifest
//   was written or adopted withdraws it (removed, the directory synced), so
//   an entry ended is never adopted again, even after a power loss; were a crash to beat that, the
//   digests still refuse what a reused slot holds since.
//
// The driver thread owns the store: no lock, and its own file operations
// (a slab's creation and allocation, a punch, the manifest) are short
// system calls at the points named; transfers are the owner's, on its
// storage lane. No prompt, token or state content is logged (D-014).

#ifndef LLMP_RUNTIME_SPILL_STORE_H_
#define LLMP_RUNTIME_SPILL_STORE_H_

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/xxh3.h"
#include "config/storage_roles.h"
#include "memory/spill_budget.h"
#include "platform/kept_files.h"

namespace llmp::runtime::spill {

inline constexpr std::string_view kFormat = "llmp-spill-store";
inline constexpr std::uint32_t kVersion = 1;
inline constexpr std::string_view kDirectory = config::kSpillEntriesDirectory;
inline constexpr std::string_view kManifest = "manifest";
// The write budget's kept level, beside kDirectory in the spill role.
inline constexpr std::string_view kBudgetRecord = "write-budget";
inline constexpr std::uint64_t kSlotBytes = std::uint64_t{2} << 20U;  // one state block
inline constexpr std::uint32_t kSlabSlots = 512;                      // 1 GiB slabs
// The largest manifest written or read. Every entry repeats its whole token
// list, so a store of many long entries can outgrow it: Persist then keeps
// the most recently used entries that fit (StoreSettings::most_manifest_bytes).
inline constexpr std::size_t kMostManifestBytes = std::size_t{256} << 20U;

using Digest = base::Xxh3Digest;
using EntryId = std::uint64_t;  // never 0, never reused within a process

// A shared block's identity: its catalog lineage (never reissued while the
// catalog lives) and content generation.
struct BlockKey {
  std::uint64_t lineage = 0;
  std::uint64_t generation = 0;
  auto operator<=>(const BlockKey&) const = default;
};

// A slot, at one use of it: `serial` changes each time the slot is
// reserved, so a stale reference is never mistaken for a current one.
struct SlotRef {
  std::uint32_t slot = 0;  // slab * slab_slots + index
  std::uint64_t serial = 0;
  bool operator==(const SlotRef&) const = default;
};

// One slot's transfer for the owner to make: `bytes` at `offset` of the
// direct-I/O descriptor `fd` (the store's; valid while the transfer is
// outstanding). For a restore, the digest the bytes must have. `shared`
// and `index`: which of the entry's blocks it is (its shared lineage's,
// or its private blob's).
struct Transfer {
  SlotRef slot;
  int fd = -1;
  std::uint64_t offset = 0;
  std::uint64_t bytes = 0;
  Digest digest{};
  bool shared = false;
  std::uint32_t index = 0;
};

struct EntrySpec {
  std::string artifact;  // the state's identity (retention-policy.md "Identity")
  std::string layout;
  std::vector<std::int32_t> tokens;
  std::int64_t used_unix_ms = 0;
  std::vector<BlockKey> shared;      // the exact shared-block lineage, in order
  std::uint32_t private_blocks = 0;  // its private tail and snapshot, in slots
};

enum class EntryState : std::uint8_t {
  kWriting,  // some of its slots are still being written
  kSpilled,  // every slot published: restorable
};

struct SpilledEntry {
  std::string artifact;
  std::string layout;
  std::vector<std::int32_t> tokens;
  std::int64_t used_unix_ms = 0;
  std::uint32_t shared_blocks = 0;
  std::uint32_t private_blocks = 0;
  EntryState state = EntryState::kWriting;
  bool adopted = false;  // from an earlier process's manifest
};

// Why a spill is refused (the miss reasons it becomes: retention-policy.md
// "Misses, fallback and reporting").
enum class Refusal : std::uint8_t {
  kWriteBudget,  // the write budget is disabled or cannot cover the new bytes
  kSpillFull,    // S_spill, or the filesystem, has no room for them
  kIo,           // a slab could not be made or allocated, or the budget's level kept
  kUnknownEntry,
  kNotSpilled,  // a restore of an entry still being written
};
std::string_view ToString(Refusal refusal);

enum class WriteOutcome : std::uint8_t {
  kNotStarted,  // never submitted: nothing changed, its charge refunded
  kDone,        // the whole slot was written
  kFailed,      // known failure: it changes the slot no more
  kUnknown,     // it may have started and may still change the slot
};

struct SpillPlan {
  EntryId entry = 0;
  std::vector<Transfer> writes;  // the slots to write (newly charged)
  std::uint64_t written_bytes = 0;
  std::uint64_t shared_bytes = 0;  // claimed from blocks already on disk
};

struct StoreSettings {
  std::uint64_t capacity_bytes = 0;  // S_spill
  std::uint64_t slot_bytes = kSlotBytes;
  std::uint32_t slab_slots = kSlabSlots;
  // What a manifest must name to be adopted (the executable's identity).
  std::string build;
  bool keep_across_restart = false;
  // Adoption: entries last used at or before now - retention are not kept.
  std::int64_t now_unix_ms = 0;
  std::int64_t retention_ms = 0;
  std::size_t most_manifest_bytes = kMostManifestBytes;
};

class SpillStore {
 public:
  // Opens the store beneath the open spill directory `spill` (its marker
  // and safety checked by config::PrepareRuntimeRoles), adopting a valid
  // manifest's entries or removing what is left (above). `notes` gets why
  // a manifest was not adopted. errno text on failure.
  static std::expected<std::unique_ptr<SpillStore>, std::string> Open(
      int spill, const StoreSettings& settings, std::vector<std::string>* notes = nullptr);

  SpillStore(const SpillStore&) = delete;
  SpillStore& operator=(const SpillStore&) = delete;
  SpillStore(SpillStore&&) = delete;
  SpillStore& operator=(SpillStore&&) = delete;
  // A slab with a quarantined slot or a transfer outstanding stays open
  // (its descriptor is never reused under I/O that may still run).
  ~SpillStore();

  // The write budget's level an earlier process kept (memory::
  // SpillWriteBudget::Restore), as Open read it: none on a node's first
  // start; empty at this start's time if the record did not validate.
  const std::optional<memory::SpillBudgetLevel>& kept_budget() const { return kept_budget_; }

  // Starts spilling an entry: claims the shared blocks already on disk or
  // being written, charges the budget for the other blocks (keeping its
  // level first, stamped `now_unix_ms`), then reserves (and allocates) a
  // slot for each, all or nothing.
  std::expected<SpillPlan, Refusal> BeginSpill(EntrySpec spec, memory::SpillWriteBudget& budget,
                                               memory::SpillWriteBudget::Clock::time_point now,
                                               std::int64_t now_unix_ms);

  // A write's outcome once its I/O retired (or, kNotStarted, that it was
  // never submitted), with the digest of the bytes written (kDone): the
  // budget counts the bytes written (kDone) or refunds the charge
  // (kNotStarted). Returns the entries that became restorable and those
  // that ended because a slot they need failed. A stale or unknown slot is
  // ignored.
  struct Settled {
    std::vector<EntryId> spilled;
    std::vector<EntryId> failed;
  };
  Settled FinishWrite(SlotRef ref, WriteOutcome outcome, memory::SpillWriteBudget& budget,
                      const Digest& digest = {});

  // Reads of a spilled entry's blocks, its shared lineage then its private
  // blob; each counts as outstanding until EndRead.
  std::expected<std::vector<Transfer>, Refusal> BeginRestore(EntryId id);
  // Whether `bytes`, a restore transfer's slot as it landed, is what was
  // written there (its size and digest), for a slot still current.
  bool Verify(const Transfer& transfer, std::span<const std::byte> bytes) const;
  // A read's I/O retired (whatever its outcome).
  void EndRead(SlotRef ref);
  // An integrity failure: the slot's block is not what was written. Every
  // entry using it ends (returned); the slot is freed once its reads retire.
  std::vector<EntryId> Corrupt(SlotRef ref);

  // Ends an entry (released, expired, evicted, or not wanted after
  // adoption): its slots no other entry uses are freed. False if unknown.
  bool Drop(EntryId entry);
  // Ends the entries last used at or before now - retention.
  std::vector<EntryId> SweepExpired(std::int64_t now_unix_ms, std::int64_t retention_ms);
  void Touch(EntryId entry, std::int64_t used_unix_ms);
  // A published shared block (a restore transfer's slot) is also known by
  // `key` from now on (its lineage once claimed again).
  bool Bind(SlotRef ref, BlockKey key);

  // At idle and at a graceful stop: keeps the budget's level (refunds
  // since the last charge included), then, with keep_across_restart, syncs
  // the slabs' data and writes the manifest of every spilled entry, the
  // most recently used first, as many as fit within most_manifest_bytes
  // (the rest are not kept). A Touch since is not kept until the next.
  std::expected<void, std::string> Persist(memory::SpillWriteBudget& budget,
                                           memory::SpillWriteBudget::Clock::time_point now,
                                           std::int64_t now_unix_ms);

  const SpilledEntry* Find(EntryId entry) const;
  std::vector<EntryId> entries() const;  // in ID order
  std::uint64_t capacity_bytes() const { return capacity_slots_ * settings_.slot_bytes; }
  // Slots in use: published, being written, quarantined, or freed with a
  // read still outstanding.
  std::uint64_t used_bytes() const { return used_ * settings_.slot_bytes; }
  std::uint64_t quarantined_bytes() const { return quarantined_ * settings_.slot_bytes; }
  // Writes and reads whose I/O has not been reported retired.
  std::size_t outstanding() const { return writing_ + reads_; }
  std::size_t slabs() const { return slabs_.size(); }
  std::uint64_t punch_failures() const { return punch_failures_; }

 private:
  enum class SlotState : std::uint8_t {
    kFree,
    kWriting,
    kPublished,
    kQuarantined,
    kDraining,  // freed while a read is outstanding: punched once it retires
    kAbsent,    // past the end of a short last slab: never used
  };
  struct Slot {
    SlotState state = SlotState::kFree;
    bool allocated = false;  // its space is allocated (not punched)
    bool shared = false;
    std::uint64_t serial = 0;
    std::uint32_t reads = 0;
    Digest digest{};
    std::vector<EntryId> users;  // entries that need it (its references)
    std::vector<BlockKey> keys;  // shared: the keys it dedupes under
  };
  struct Slab {
    std::string name;
    int fd = -1;
    platform::FileIdentity identity;
  };
  struct Entry {
    SpilledEntry info;
    std::vector<std::uint32_t> shared;    // slots, in lineage order
    std::vector<std::uint32_t> privates;  // slots, in blob order
    std::uint32_t pending = 0;            // slots still being written
    bool persisted = false;               // named by the manifest on disk
  };

  SpillStore(int dir, StoreSettings settings);
  std::expected<void, std::string> Adopt(std::string_view text, std::vector<std::string>* notes);
  std::expected<std::uint32_t, Refusal> Reserve();
  std::expected<void, Refusal> AddSlab();
  void Unreserve(std::uint32_t slot);  // a reserved slot never written
  void Unuse(std::uint32_t slot, EntryId entry);
  void Free(std::uint32_t slot);
  void Punch(std::uint32_t slot);
  void EndEntries(std::uint32_t slot, std::vector<EntryId>& ended);
  void DropEntry(EntryId entry);
  void Withdraw();
  Transfer TransferOf(std::uint32_t slot, bool shared, std::uint32_t index) const;
  Slot* Current(SlotRef ref);
  const Slot* Current(SlotRef ref) const;

  int dir_ = -1;
  StoreSettings settings_;
  std::uint64_t capacity_slots_ = 0;
  std::vector<Slab> slabs_;
  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_allocated_;  // free slots with their space
  std::vector<std::uint32_t> free_punched_;    // free slots without it
  std::map<BlockKey, std::uint32_t> keys_;     // shared blocks by identity
  std::map<EntryId, Entry> entries_;
  EntryId next_entry_ = 1;
  std::uint64_t next_serial_ = 1;
  std::uint64_t used_ = 0;
  std::uint64_t quarantined_ = 0;
  std::size_t writing_ = 0;
  std::size_t reads_ = 0;
  std::uint64_t punch_failures_ = 0;
  bool manifest_ = false;  // a manifest on disk names entries still held
  int budget_fd_ = -1;     // the kept write-budget level, in the spill role
  std::optional<memory::SpillBudgetLevel> kept_budget_;
};

}  // namespace llmp::runtime::spill

#endif  // LLMP_RUNTIME_SPILL_STORE_H_
