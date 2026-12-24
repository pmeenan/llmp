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
//   claimed under again (given the digest of its bytes as they are now:
//   only a slot holding those bytes is bound), so evicting it once more
//   writes nothing. An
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
// - Durability (keep_across_restart, D-105): no write is synced. Each
//   spilled entry is kept by a record of its own (`entries/entry-<N>.rec`,
//   the one durable format, shared with D-105's kept conversations through
//   durable_record.h): versioned, sealed with its own XXH3-128, written
//   atomically (a synced temporary file renamed over it, the directory
//   synced), naming the build, the slab files its blocks are in (their
//   identities), the entry's identity (artifact, layout), tokens and last
//   use, and its blocks with their digests. Persist, at idle and at a
//   graceful stop, writes the records of entries spilled (or touched)
//   since, never the others again, after syncing the slabs' data, so a
//   record that survives a power loss names blocks that did too. An entry
//   that ends has its record removed (the directory synced) before any of
//   its slots is freed, so an entry ended is never adopted again, even
//   after a power loss; if that removal fails, its slots stay held (never
//   freed or reused) and each Persist retries it. The next process adopts each record that
//   validates on its own (within retention, a last use past the start's
//   clock counting as now, its blocks' digests checked at restore): one
//   that does not (cut short, edited, another build, a slab that is not
//   the file it names, a block another record holds otherwise, past the
//   spill capacity) is removed alone, never the others. Slab files no
//   adopted record needs are removed (or punched, below the last needed),
//   as are slots no adopted entry uses. Without keep_across_restart,
//   startup removes `entries/` whole; a crashed write's `*.tmp` goes
//   either way.
//
// The driver thread owns the store: no lock, and its own file operations
// (a slab's creation and allocation, a punch, a record) are short
// system calls at the points named; transfers are the owner's, on its
// storage lane. No prompt, token or state content is logged (D-014).

#ifndef LLMP_RUNTIME_SPILL_STORE_H_
#define LLMP_RUNTIME_SPILL_STORE_H_

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/xxh3.h"
#include "config/storage_roles.h"
#include "memory/spill_budget.h"
#include "platform/kept_files.h"
#include "runtime/entry_meta.h"

namespace llmp::runtime::spill {

inline constexpr std::string_view kFormat = "llmp-spill-entry";
inline constexpr std::uint32_t kVersion = 3;
inline constexpr std::string_view kDirectory = config::kSpillEntriesDirectory;
// The write budget's kept level, beside kDirectory in the spill role.
inline constexpr std::string_view kBudgetRecord = "write-budget";
inline constexpr std::uint64_t kSlotBytes = std::uint64_t{2} << 20U;  // one state block
inline constexpr std::uint32_t kSlabSlots = 512;                      // 1 GiB slabs
// The largest entry record written or read: an entry repeats its whole
// token list, so one past it is not kept (StoreSettings::most_record_bytes).
inline constexpr std::size_t kMostRecordBytes = std::size_t{64} << 20U;

using Digest = base::Xxh3Digest;
using EntryId = std::uint64_t;  // never 0, never reused within a process

// A shared block's identity: the issuing catalog's incarnation (unique in
// the process: catalog::Catalog::incarnation), its lineage there (never
// reissued while that catalog lives) and content generation. A block
// adopted from an earlier process has no key until Bind gives it one, so
// a lineage a new catalog reissues never matches it.
struct BlockKey {
  std::uint64_t incarnation = 0;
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
  // The owner's own description of the entry (R5b2c: its retention
  // identity and where each block lies in its state), kept verbatim in its
  // record and handed back at adoption; never a prompt's text.
  std::string meta{};  // NOLINT(readability-redundant-member-init)
};

enum class EntryState : std::uint8_t {
  kAwaitingPeer,
  kWriting,  // some of its slots are still being written
  kSpilled,  // every slot published: restorable
};

struct SpilledEntry {
  std::optional<PairEntry> pair{};
  std::string artifact;
  std::string layout;
  std::vector<std::int32_t> tokens;
  std::int64_t used_unix_ms = 0;
  std::uint32_t shared_blocks = 0;
  std::uint32_t private_blocks = 0;
  EntryState state = EntryState::kWriting;
  bool adopted = false;  // from an earlier process's record
  std::string meta{};    // EntrySpec::meta  NOLINT(readability-redundant-member-init)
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

// What a restore reads of an entry (SpillStore::BeginRestore).
// `blocks`, when not empty, names exactly the blocks read instead, each by
// its place in the entry (its shared lineage's, then its private blob's:
// index < shared_blocks names a shared block), ascending and unique: a
// partial prefix whose blocks are not a prefix of the lineage (R5b2c).
struct RestoreScope {
  std::uint32_t shared_blocks = std::numeric_limits<std::uint32_t>::max();
  bool with_private = true;
  std::vector<std::uint32_t> blocks{};  // NOLINT(readability-redundant-member-init)
};

struct StoreSettings {
  std::uint64_t capacity_bytes = 0;  // S_spill
  std::uint64_t slot_bytes = kSlotBytes;
  std::uint32_t slab_slots = kSlabSlots;
  // What a record must name to be adopted (the executable's identity).
  std::string build;
  bool keep_across_restart = false;
  // Adoption: entries last used at or before now - retention are not kept.
  std::int64_t now_unix_ms = 0;
  std::int64_t retention_ms = 0;
  std::size_t most_record_bytes = kMostRecordBytes;
};

class SpillStore {
 public:
  // Opens the store beneath the open spill directory `spill` (its marker
  // and safety checked by config::PrepareRuntimeRoles), adopting the
  // entries valid records name and removing what is left (above). `notes`
  // gets why a record was not adopted. errno text on failure.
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

  // Charges `bytes` about to be newly written to the spill directory by
  // anything else (a slot's write-back, a checkpoint): all or nothing, the
  // level less the charge kept first (a crash cannot forget it), as
  // BeginSpill charges. False (nothing charged): the budget is disabled,
  // cannot cover them, or its level could not be kept.
  bool Charge(memory::SpillWriteBudget& budget, std::uint64_t bytes,
              memory::SpillWriteBudget::Clock::time_point now, std::int64_t now_unix_ms);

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

  // Bytes the store's files hold on disk beneath `spill` (allocated, not
  // sized): what sizing S_spill counts as free, since the store may reuse
  // it (EffectiveSpillBytes). 0 without the directory.
  static std::uint64_t OnDiskBytes(int spill);

  // Reads of a spilled entry's blocks, its shared lineage then its private
  // blob; each counts as outstanding until EndRead. A partial prefix's
  // restore asks only for the first `shared_blocks` of its shared lineage
  // (at most its length) and, `with_private` false, none of its private
  // blob: only the slots it reads are held (RestoreScope).
  std::expected<std::vector<Transfer>, Refusal> BeginRestore(EntryId id, RestoreScope scope = {});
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
  // A missing vote (including a failed write) withdraws the local half.
  bool ConfirmPairedEntry(EntryId id, const std::optional<PairEntry>& peer);
  std::optional<PairEntry> PairVote(EntryId id) const;
  EntryId PairedId(std::uint64_t pair_entry_id) const;
  bool ConfirmPairedRestore(EntryId id, const std::optional<PairEntry>& peer);
  std::optional<PairEntry> RestoreVote(EntryId id) const;
  void ReconcilePairedEntries(std::span<const std::uint64_t> peer_entry_ids);
  // Verify the entire entry on host before either rank begins device copies.
  struct DroppedEntry {
    EntryId id;
    std::optional<PairEntry> pair;
  };
  std::expected<void, std::vector<DroppedEntry>> VerifyPairedEntry(
      EntryId id, std::span<std::byte> aligned_slot);
  // Ends unpaired entries last used at or before now - retention. Paired entries expire by
  // coordinated drop.
  std::vector<EntryId> SweepExpired(std::int64_t now_unix_ms, std::int64_t retention_ms);
  void Touch(EntryId entry, std::int64_t used_unix_ms);
  // A published shared block (a restore transfer's slot) is also known by
  // `key` from now on (its lineage once claimed again), if `content` (the
  // XXH3-128 of the block's bytes now, padded as a slot is) is the slot's
  // digest: a block's writer may change it unseen by its content
  // generation while no claim holds it (catalog.h), so only its bytes
  // prove it unchanged.
  bool Bind(SlotRef ref, BlockKey key, const Digest& content);

  // A spill about to be gated (R5b2d): the shared blocks it names that are
  // on disk already (published or being written) held, so making room for
  // its new blocks (deleting other entries) never frees one it would claim
  // (FreedInOrder credits a held slot to no one); and what it would newly
  // write: its distinct shared blocks not known here plus its private
  // ones, in slots' bytes. Unhold after BeginSpill took its references (or
  // the spill was refused). A slot an integrity failure or a failed write
  // frees while held loses the hold (its next BeginSpill writes it again).
  struct Held {
    std::vector<SlotRef> slots;
    std::uint64_t new_bytes = 0;
  };
  Held Hold(std::span<const BlockKey> shared, std::uint32_t private_blocks);
  void Unhold(std::span<const SlotRef> slots);

  // At idle and at a graceful stop: keeps the budget's level (refunds
  // since the last charge included), then, with keep_across_restart, syncs
  // the slabs' data and writes the record of every spilled entry that has
  // none or whose last use changed since (one past most_record_bytes is
  // not kept). A Touch since is not kept until the next.
  std::expected<void, std::string> Persist(memory::SpillWriteBudget& budget,
                                           memory::SpillWriteBudget::Clock::time_point now,
                                           std::int64_t now_unix_ms);

  const SpilledEntry* Find(EntryId entry) const;
  std::vector<EntryId> entries() const;  // in ID order
  std::uint64_t capacity_bytes() const { return capacity_slots_ * settings_.slot_bytes; }
  std::uint64_t slot_bytes() const { return settings_.slot_bytes; }
  // Ending the entries `order` names, in that order, frees what for each:
  // the bytes of the slots whose every user is among them and ended no
  // later than it (a slot another entry still uses frees nothing). Unknown
  // entries free nothing.
  std::vector<std::uint64_t> FreedInOrder(std::span<const EntryId> order) const;
  // Slots in use: published, being written, quarantined, or freed with a
  // read still outstanding.
  std::uint64_t used_bytes() const { return used_ * settings_.slot_bytes; }
  std::uint64_t quarantined_bytes() const { return quarantined_ * settings_.slot_bytes; }
  // Writes and reads whose I/O has not been reported retired.
  std::size_t outstanding() const { return writing_ + reads_; }
  std::size_t slabs() const { return slabs_.size(); }
  // Entries kept by a record on disk.
  std::size_t recorded() const;
  // Ended entries whose record could not be removed yet (their slots held).
  std::size_t withdrawing() const { return withdrawing_.size(); }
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
    std::uint32_t holds = 0;  // Hold's: kept while users end, credited to no one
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
    bool locally_verified = false;
    bool restore_allowed = false;
    std::vector<std::uint32_t> shared;    // slots, in lineage order
    std::vector<std::uint32_t> privates;  // slots, in blob order
    std::uint32_t pending = 0;            // slots still being written
    std::string record;                   // its record's name; empty: none on disk
    std::int64_t recorded_used_ms = 0;    // the last use its record holds
    bool unrecordable = false;            // its record is past most_record_bytes
  };

  std::expected<std::vector<Transfer>, Refusal> HoldReads(EntryId id, RestoreScope scope);
  SpillStore(int dir, StoreSettings settings);
  void Adopt(std::vector<std::string>* notes);
  std::string RecordOf(const Entry& e) const;
  std::expected<std::uint32_t, Refusal> Reserve();
  std::expected<void, Refusal> AddSlab(bool allocate = true);
  void Unreserve(std::uint32_t slot);  // a reserved slot never written
  void Unuse(std::uint32_t slot, EntryId entry);
  void Free(std::uint32_t slot);
  void Punch(std::uint32_t slot);
  void EndEntries(std::uint32_t slot, std::vector<EntryId>& ended);
  void DropEntry(EntryId entry);
  // Removes an ended entry's record (the directory synced); false if that
  // failed, the record possibly still on disk.
  bool Withdraw(const std::string& record);
  // Its slots released (an entry ended whose record is gone).
  void Release(EntryId id, const Entry& e);
  // Withdrawals that failed, retried at each Persist: until one succeeds
  // its entry's slots stay held (never freed or reused), so a record that
  // survives names only what it wrote.
  std::vector<std::pair<EntryId, Entry>> withdrawing_;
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
  std::uint64_t next_record_ = 1;  // past every adopted record's number
  std::uint64_t used_ = 0;
  std::uint64_t quarantined_ = 0;
  std::size_t writing_ = 0;
  std::size_t reads_ = 0;
  std::uint64_t punch_failures_ = 0;
  int budget_fd_ = -1;  // the kept write-budget level, in the spill role
  std::optional<memory::SpillBudgetLevel> kept_budget_;
};

// A spill's holds (SpillStore::Hold) as a move-only owner (M6 R5b2e):
// released when it goes, or at Release, on every exit of the spill that
// took them (refused, abandoned, written or failed), so none is left held.
// It must not outlive its store (a plan does not outlive the driver turn
// it was made in).
class Holding {
 public:
  Holding() = default;
  Holding(SpillStore& store, SpillStore::Held held)
      : new_bytes(held.new_bytes), store_(&store), slots_(std::move(held.slots)) {}
  Holding(const Holding&) = delete;
  Holding& operator=(const Holding&) = delete;
  Holding(Holding&& other) noexcept
      : new_bytes(other.new_bytes),
        store_(std::exchange(other.store_, nullptr)),
        slots_(std::move(other.slots_)) {
    other.slots_.clear();
  }
  Holding& operator=(Holding&& other) noexcept {
    if (this != &other) {
      Release();
      new_bytes = other.new_bytes;
      store_ = std::exchange(other.store_, nullptr);
      slots_ = std::move(other.slots_);
      other.slots_.clear();
    }
    return *this;
  }
  ~Holding() { Release(); }
  void Release() {
    if (store_ != nullptr) store_->Unhold(slots_);
    store_ = nullptr;
    slots_.clear();
  }
  std::span<const SlotRef> slots() const { return slots_; }
  // What the spill would newly write (SpillStore::Held::new_bytes).
  std::uint64_t new_bytes = 0;

 private:
  SpillStore* store_ = nullptr;
  std::vector<SlotRef> slots_;
};

}  // namespace llmp::runtime::spill

#endif  // LLMP_RUNTIME_SPILL_STORE_H_
