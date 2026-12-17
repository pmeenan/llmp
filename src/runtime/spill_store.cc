// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/spill_store.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/xxh3.h"
#include "platform/direct_io.h"
#include "platform/kept_files.h"
#include "runtime/durable_record.h"

namespace llmp::runtime::spill {
namespace {

namespace json = base::json;

std::string Errno(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

std::string SlabName(std::size_t slab) { return std::format("slab-{}.spill", slab); }

// The slab a name gives (slab-<N>.spill), if it is one.
std::optional<std::size_t> SlabOf(std::string_view name) {
  constexpr std::string_view kPrefix = "slab-";
  constexpr std::string_view kSuffix = ".spill";
  if (!name.starts_with(kPrefix) || !name.ends_with(kSuffix) ||
      name.size() <= kPrefix.size() + kSuffix.size()) {
    return std::nullopt;
  }
  const std::string_view digits =
      name.substr(kPrefix.size(), name.size() - kPrefix.size() - kSuffix.size());
  if (digits.size() > 9 || (digits.size() > 1 && digits.front() == '0') ||
      !std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) {
    return std::nullopt;
  }
  std::size_t out = 0;
  for (const char c : digits) {
    out = (out * 10) + static_cast<std::size_t>(c - '0');
  }
  return out;
}

std::unexpected<std::string> Bad(std::string_view what) {
  return std::unexpected(std::format("the spill manifest: {}", what));
}

//   {"format":"llmp-spill-write-budget","version":1,"bytes":N,"unix_ms":N,
//    "digest":"xxh3"}
constexpr std::string_view kBudgetFormat = "llmp-spill-write-budget";
constexpr std::size_t kMostBudgetRecordBytes = 4096;

std::string BudgetRecord(const memory::SpillBudgetLevel& level) {
  std::string out = "{";
  durable::AppendKey("format", out);
  base::json::AppendQuoted(kBudgetFormat, out);
  out += ',';
  durable::AppendKey("version", out);
  durable::AppendNumber(kVersion, out);
  out += ',';
  durable::AppendKey("bytes", out);
  durable::AppendNumber(level.bytes, out);
  out += ',';
  durable::AppendKey("unix_ms", out);
  durable::AppendSigned(level.unix_ms, out);
  out += '}';
  durable::Seal(out);
  return out;
}

std::optional<memory::SpillBudgetLevel> ParseBudgetRecord(std::string_view text) {
  if (!durable::CheckSeal(text)) {
    return std::nullopt;
  }
  base::json::Limits limits;
  limits.max_bytes = kMostBudgetRecordBytes;
  limits.max_depth = 2;
  limits.max_values = 16;
  auto parsed = base::json::Parse(text, limits);
  if (!parsed) {
    return std::nullopt;
  }
  using durable::At;
  const base::json::Value root = parsed->root();
  if (!durable::HasExactly(root, {"format", "version", "bytes", "unix_ms", "digest"}) ||
      !At(root, "format").is_string() || At(root, "format").string() != kBudgetFormat ||
      durable::Unsigned(At(root, "version")) != std::optional<std::uint64_t>(kVersion) ||
      !At(root, "unix_ms").is_integer()) {
    return std::nullopt;
  }
  const auto bytes = durable::Unsigned(At(root, "bytes"));
  const auto unix_ms = At(root, "unix_ms").int64();
  if (!bytes || !unix_ms) {
    return std::nullopt;
  }
  return memory::SpillBudgetLevel{.bytes = *bytes, .unix_ms = *unix_ms};
}

// Keeps the budget's level in its record: unsynced (a crash of the process
// keeps it; a torn write, at a power loss, reads as empty), written in
// place, then cut to its length.
bool KeepBudget(int fd, const memory::SpillBudgetLevel& level) {
  const std::string record = BudgetRecord(level);
  const ::ssize_t written = ::pwrite(fd, record.data(), record.size(), 0);
  return written >= 0 && static_cast<std::size_t>(written) == record.size() &&
         ::ftruncate(fd, static_cast<::off_t>(record.size())) == 0;
}

}  // namespace

std::string_view ToString(Refusal refusal) {
  switch (refusal) {
    case Refusal::kWriteBudget:
      return "write budget";
    case Refusal::kSpillFull:
      return "spill full";
    case Refusal::kIo:
      return "spill I/O";
    case Refusal::kUnknownEntry:
      return "unknown entry";
    case Refusal::kNotSpilled:
      return "not spilled";
  }
  return "unknown";
}

SpillStore::SpillStore(int dir, StoreSettings settings)
    : dir_(dir),
      settings_(std::move(settings)),
      capacity_slots_(settings_.slot_bytes == 0 ? 0
                                                : settings_.capacity_bytes / settings_.slot_bytes) {
}

SpillStore::~SpillStore() {
  for (std::size_t s = 0; s < slabs_.size(); ++s) {
    const std::size_t first = s * settings_.slab_slots;
    if (first + settings_.slab_slots > slots_.size()) {
      if (slabs_[s].fd >= 0) {
        (void)::close(slabs_[s].fd);  // opened by an adoption refused before its slots
      }
      continue;
    }
    const bool busy =
        std::any_of(slots_.begin() + static_cast<std::ptrdiff_t>(first),
                    slots_.begin() + static_cast<std::ptrdiff_t>(first + settings_.slab_slots),
                    [](const Slot& slot) {
                      return slot.state == SlotState::kWriting ||
                             slot.state == SlotState::kQuarantined || slot.reads != 0;
                    });
    if (!busy && slabs_[s].fd >= 0) {
      (void)::close(slabs_[s].fd);
    }
  }
  if (dir_ >= 0) {
    (void)::close(dir_);
  }
  if (budget_fd_ >= 0) {
    (void)::close(budget_fd_);
  }
}

std::expected<std::unique_ptr<SpillStore>, std::string> SpillStore::Open(
    int spill, const StoreSettings& settings, std::vector<std::string>* notes) {
  if (settings.slot_bytes == 0 || settings.slot_bytes % platform::kDirectIoAlignment != 0 ||
      settings.slab_slots == 0 ||
      settings.slot_bytes > std::numeric_limits<std::uint64_t>::max() / settings.slab_slots) {
    return std::unexpected(std::string("the spill store's slot or slab size is not usable"));
  }
  // Slots are numbered in 32 bits, slab after slab.
  if (settings.capacity_bytes / settings.slot_bytes >
      std::uint64_t{std::numeric_limits<std::uint32_t>::max()} - settings.slab_slots) {
    return std::unexpected(std::string("the spill capacity is more slots than the store numbers"));
  }
  // The write budget's kept level, whether or not entries are kept: absent
  // (or empty: made, never charged) on a node's first start; one that does
  // not validate (a torn write) counts as empty now.
  const std::string budget_name(kBudgetRecord);
  std::optional<memory::SpillBudgetLevel> kept_budget;
  if (auto record = platform::ReadPrivateFile(spill, budget_name.c_str(), kMostBudgetRecordBytes);
      record && !record->empty()) {
    kept_budget = ParseBudgetRecord(*record);
    if (!kept_budget) {
      kept_budget = memory::SpillBudgetLevel{.bytes = 0, .unix_ms = settings.now_unix_ms};
      if (notes != nullptr) {
        notes->emplace_back("the spill write budget's record is unreadable; it starts empty");
      }
    }
  } else if (!record && record.error() != ENOENT) {
    kept_budget = memory::SpillBudgetLevel{.bytes = 0, .unix_ms = settings.now_unix_ms};
    if (notes != nullptr) {
      notes->push_back(std::format("the spill write budget's record: {}; it starts empty",
                                   Errno(record.error())));
    }
  }
  const std::string name(kDirectory);
  // Without keeping, nothing an earlier process left is used: removed.
  if (!settings.keep_across_restart) {
    if (auto removed = platform::RemovePrivate(spill, name.c_str()); !removed) {
      return std::unexpected(std::format("removing {}: {}", name, Errno(removed.error())));
    }
  }
  auto dir = platform::OpenPrivateDirectory(spill, name.c_str());
  if (!dir) {
    return std::unexpected(std::format("{}: {}", name, Errno(dir.error())));
  }
  std::unique_ptr<SpillStore> store(new SpillStore(*dir, settings));
  store->kept_budget_ = kept_budget;
  auto budget =
      platform::OpenPrivateFile(spill, budget_name.c_str(), {.write = true, .create = true});
  if (!budget) {
    return std::unexpected(std::format("{}: {}", budget_name, Errno(budget.error())));
  }
  store->budget_fd_ = budget->fd;
  if (!settings.keep_across_restart) {
    return store;
  }
  // A crashed replacement's temporary file is no manifest.
  (void)::unlinkat(*dir, (std::string(kManifest) + ".tmp").c_str(), 0);
  auto text =
      platform::ReadPrivateFile(*dir, std::string(kManifest).c_str(), settings.most_manifest_bytes);
  std::string problem;
  if (text) {
    auto adopted = store->Adopt(*text, notes);
    if (adopted) {
      return store;
    }
    problem = adopted.error();
  } else if (text.error() != ENOENT) {
    problem = std::format("the spill manifest: {}", Errno(text.error()));
  }
  if (!problem.empty() && notes != nullptr) {
    notes->push_back(problem + "; its entries are not kept");
  }
  // Nothing adopted: whatever an earlier process left goes, whole.
  const int budget_fd = std::exchange(store->budget_fd_, -1);
  store.reset();  // closes the directory and any slab it opened
  if (auto removed = platform::RemovePrivate(spill, name.c_str()); !removed) {
    (void)::close(budget_fd);
    return std::unexpected(std::format("removing {}: {}", name, Errno(removed.error())));
  }
  dir = platform::OpenPrivateDirectory(spill, name.c_str());
  if (!dir) {
    (void)::close(budget_fd);
    return std::unexpected(std::format("{}: {}", name, Errno(dir.error())));
  }
  store.reset(new SpillStore(*dir, settings));
  store->kept_budget_ = kept_budget;
  store->budget_fd_ = budget_fd;
  return store;
}

// ------------------------------------------------------------------ slots

std::expected<void, Refusal> SpillStore::AddSlab() {
  const std::size_t index = slabs_.size();
  // The last slab holds only the slots S_spill leaves. (An adopted short
  // last slab's absent tail still counts against S_spill's slab count
  // until a start that adopts nothing: no slab is added past it.)
  const std::uint64_t first_slot = std::uint64_t{index} * settings_.slab_slots;
  if (first_slot >= capacity_slots_) {
    return std::unexpected(Refusal::kSpillFull);
  }
  const auto count = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(settings_.slab_slots, capacity_slots_ - first_slot));
  const std::uint64_t bytes = settings_.slot_bytes * count;
  const std::string name = SlabName(index);
  auto file = platform::OpenPrivateFile(
      dir_, name.c_str(), {.write = true, .create = true, .truncate = true, .direct = true});
  if (!file) {
    return std::unexpected(Refusal::kIo);
  }
  // Its space before anything is written there (D-055).
  if (auto allocated = platform::AllocateFileRange(file->fd, 0, bytes); !allocated) {
    (void)::close(file->fd);
    std::ignore = platform::RemovePrivate(dir_, name.c_str());
    return std::unexpected(allocated.error() == ENOSPC ? Refusal::kSpillFull : Refusal::kIo);
  }
  slabs_.push_back({.name = name, .fd = file->fd, .identity = file->identity});
  const auto first = static_cast<std::uint32_t>(slots_.size());
  slots_.resize(slots_.size() + settings_.slab_slots);
  for (std::uint32_t i = count; i < settings_.slab_slots; ++i) {
    slots_[first + i].state = SlotState::kAbsent;
  }
  // Taken from the back: the slab's slots in order.
  for (std::uint32_t i = count; i > 0; --i) {
    slots_[first + i - 1].allocated = true;
    free_allocated_.push_back(first + i - 1);
  }
  return {};
}

std::expected<std::uint32_t, Refusal> SpillStore::Reserve() {
  if (used_ >= capacity_slots_) {
    return std::unexpected(Refusal::kSpillFull);
  }
  std::uint32_t slot = 0;
  if (!free_allocated_.empty()) {
    slot = free_allocated_.back();
    free_allocated_.pop_back();
  } else if (!free_punched_.empty()) {
    slot = free_punched_.back();
    const Slab& slab = slabs_[slot / settings_.slab_slots];
    const std::uint64_t offset = std::uint64_t{slot % settings_.slab_slots} * settings_.slot_bytes;
    if (auto allocated = platform::AllocateFileRange(slab.fd, offset, settings_.slot_bytes);
        !allocated) {
      return std::unexpected(allocated.error() == ENOSPC ? Refusal::kSpillFull : Refusal::kIo);
    }
    free_punched_.pop_back();
    slots_[slot].allocated = true;
  } else {
    if (auto added = AddSlab(); !added) {
      return std::unexpected(added.error());
    }
    slot = free_allocated_.back();
    free_allocated_.pop_back();
  }
  Slot& s = slots_[slot];
  s.state = SlotState::kWriting;
  s.serial = next_serial_++;
  s.reads = 0;
  s.digest = {};
  s.shared = false;
  s.users.clear();
  s.keys.clear();
  ++used_;
  ++writing_;
  return slot;
}

void SpillStore::Unreserve(std::uint32_t slot) {
  Slot& s = slots_[slot];
  s.state = SlotState::kFree;
  --used_;
  --writing_;
  free_allocated_.push_back(slot);  // nothing was written: its space stays
}

void SpillStore::Punch(std::uint32_t slot) {
  Slot& s = slots_[slot];
  s.state = SlotState::kFree;
  s.users.clear();
  --used_;
  const Slab& slab = slabs_[slot / settings_.slab_slots];
  const std::uint64_t offset = std::uint64_t{slot % settings_.slab_slots} * settings_.slot_bytes;
  if (platform::DiscardFileRange(slab.fd, offset, settings_.slot_bytes)) {
    s.allocated = false;
    free_punched_.push_back(slot);
  } else {
    ++punch_failures_;  // its space stays allocated; the slot is free all the same
    free_allocated_.push_back(slot);
  }
}

void SpillStore::Withdraw() {
  if (manifest_) {
    manifest_ = false;
    // Synced: an entry ended (or a slot freed) must not return after a power
    // loss either. Were the sync to fail, the digests still refuse a reused
    // slot's contents.
    (void)::unlinkat(dir_, std::string(kManifest).c_str(), 0);
    std::ignore = platform::SyncDirectory(dir_);
  }
}

void SpillStore::Free(std::uint32_t slot) {
  Withdraw();
  Slot& s = slots_[slot];
  for (const BlockKey& key : s.keys) {
    if (const auto found = keys_.find(key); found != keys_.end() && found->second == slot) {
      keys_.erase(found);
    }
  }
  s.keys.clear();
  if (s.reads != 0) {
    s.state = SlotState::kDraining;  // punched once its reads retire
    return;
  }
  Punch(slot);
}

void SpillStore::Unuse(std::uint32_t slot, EntryId entry) {
  Slot& s = slots_[slot];
  if (const auto found = std::ranges::find(s.users, entry); found != s.users.end()) {
    s.users.erase(found);
  }
  // A slot being written is freed when its write retires; a failing one by
  // whoever is ending its users.
  if (s.users.empty() && s.state == SlotState::kPublished) {
    Free(slot);
  }
}

void SpillStore::DropEntry(EntryId entry) {
  const auto found = entries_.find(entry);
  if (found == entries_.end()) {
    return;
  }
  const Entry e = std::move(found->second);
  entries_.erase(found);
  if (e.persisted) {
    Withdraw();  // a restart must not bring it back
  }
  for (const std::uint32_t slot : e.shared) {
    Unuse(slot, entry);
  }
  for (const std::uint32_t slot : e.privates) {
    Unuse(slot, entry);
  }
}

void SpillStore::EndEntries(std::uint32_t slot, std::vector<EntryId>& ended) {
  // The slot's state is already one Unuse leaves alone.
  const std::vector<EntryId> users = slots_[slot].users;
  for (const EntryId entry : users) {
    if (entries_.contains(entry)) {
      ended.push_back(entry);
      DropEntry(entry);
    }
  }
  slots_[slot].users.clear();
}

SpillStore::Slot* SpillStore::Current(SlotRef ref) {
  if (ref.slot >= slots_.size() || slots_[ref.slot].serial != ref.serial) {
    return nullptr;
  }
  return &slots_[ref.slot];
}

const SpillStore::Slot* SpillStore::Current(SlotRef ref) const {
  if (ref.slot >= slots_.size() || slots_[ref.slot].serial != ref.serial) {
    return nullptr;
  }
  return &slots_[ref.slot];
}

Transfer SpillStore::TransferOf(std::uint32_t slot, bool shared, std::uint32_t index) const {
  const Slot& s = slots_[slot];
  return {.slot = {.slot = slot, .serial = s.serial},
          .fd = slabs_[slot / settings_.slab_slots].fd,
          .offset = std::uint64_t{slot % settings_.slab_slots} * settings_.slot_bytes,
          .bytes = settings_.slot_bytes,
          .digest = s.digest,
          .shared = shared,
          .index = index};
}

// ------------------------------------------------------------------ writes

std::expected<SpillPlan, Refusal> SpillStore::BeginSpill(
    EntrySpec spec, memory::SpillWriteBudget& budget,
    memory::SpillWriteBudget::Clock::time_point now, std::int64_t now_unix_ms) {
  // Which shared blocks are new and which are on disk already (a key
  // named twice is one block). A spill that writes nothing passes even a
  // disabled budget.
  std::set<BlockKey> fresh;
  std::set<BlockKey> existing;
  for (const BlockKey& key : spec.shared) {
    (keys_.contains(key) ? existing : fresh).insert(key);
  }
  const std::uint64_t needed = fresh.size() + spec.private_blocks;
  if (used_ + needed > capacity_slots_) {
    return std::unexpected(Refusal::kSpillFull);
  }
  // Charged only for what is written, all or nothing, before any space is
  // reserved; the level kept first, so a crash cannot forget the charge.
  const std::uint64_t charge = needed * settings_.slot_bytes;
  if (charge != 0) {
    if (!budget.Covers(charge, now)) {
      std::ignore = budget.TryCharge(charge, now);  // counted as refused
      return std::unexpected(Refusal::kWriteBudget);
    }
    memory::SpillBudgetLevel level = budget.Level(now, now_unix_ms);
    level.bytes -= charge;
    if (!KeepBudget(budget_fd_, level)) {
      return std::unexpected(Refusal::kIo);
    }
    std::ignore = budget.TryCharge(charge, now);
  }
  std::vector<std::uint32_t> reserved;
  reserved.reserve(needed);
  for (std::uint64_t i = 0; i < needed; ++i) {
    auto slot = Reserve();
    if (!slot) {
      for (const std::uint32_t r : reserved) {
        Unreserve(r);
      }
      budget.Refund(charge);  // nothing started
      if (charge != 0) {
        std::ignore = KeepBudget(budget_fd_, budget.Level(now, now_unix_ms));  // the refund kept
      }
      return std::unexpected(slot.error());
    }
    reserved.push_back(*slot);
  }
  const EntryId id = next_entry_++;
  Entry entry;
  entry.info = {.artifact = std::move(spec.artifact),
                .layout = std::move(spec.layout),
                .tokens = std::move(spec.tokens),
                .used_unix_ms = spec.used_unix_ms,
                .shared_blocks = static_cast<std::uint32_t>(spec.shared.size()),
                .private_blocks = spec.private_blocks,
                .state = EntryState::kWriting,
                .adopted = false};
  SpillPlan plan{.entry = id,
                 .writes = {},
                 .written_bytes = needed * settings_.slot_bytes,
                 .shared_bytes = existing.size() * settings_.slot_bytes};
  std::size_t next = 0;
  for (std::uint32_t i = 0; i < spec.shared.size(); ++i) {
    const BlockKey& key = spec.shared[i];
    std::uint32_t slot = 0;
    if (const auto found = keys_.find(key); found != keys_.end()) {
      slot = found->second;
    } else {
      slot = reserved[next++];
      Slot& s = slots_[slot];
      s.shared = true;
      s.keys.push_back(key);
      keys_.emplace(key, slot);
      plan.writes.push_back(TransferOf(slot, true, i));
    }
    entry.shared.push_back(slot);
  }
  for (std::uint32_t i = 0; i < spec.private_blocks; ++i) {
    const std::uint32_t slot = reserved[next++];
    entry.privates.push_back(slot);
    plan.writes.push_back(TransferOf(slot, false, i));
  }
  for (const auto& list : {entry.shared, entry.privates}) {
    for (const std::uint32_t slot : list) {
      Slot& s = slots_[slot];
      if (std::ranges::find(s.users, id) != s.users.end()) {
        continue;  // a block it names twice is one reference
      }
      s.users.push_back(id);
      if (s.state == SlotState::kWriting) {
        ++entry.pending;
      }
    }
  }
  if (entry.pending == 0) {
    entry.info.state = EntryState::kSpilled;
  }
  entries_.emplace(id, std::move(entry));
  return plan;
}

SpillStore::Settled SpillStore::FinishWrite(SlotRef ref, WriteOutcome outcome,
                                            memory::SpillWriteBudget& budget,
                                            const Digest& digest) {
  Settled settled;
  Slot* s = Current(ref);
  if (s == nullptr || s->state != SlotState::kWriting) {
    return settled;
  }
  if (outcome == WriteOutcome::kNotStarted) {
    // Nothing reached the slot: its charge back, its space kept for reuse.
    budget.Refund(settings_.slot_bytes);
    const std::uint32_t slot = ref.slot;
    s->state = SlotState::kQuarantined;  // left alone by Unuse while its users end
    for (const BlockKey& key : s->keys) {
      keys_.erase(key);
    }
    slots_[slot].keys.clear();
    EndEntries(slot, settled.failed);
    Unreserve(slot);
    return settled;
  }
  --writing_;
  if (outcome == WriteOutcome::kDone) {
    budget.Wrote(settings_.slot_bytes);
    s->state = SlotState::kPublished;
    s->digest = digest;
    for (const EntryId id : s->users) {
      Entry& e = entries_.at(id);
      if (--e.pending == 0) {
        e.info.state = EntryState::kSpilled;
        settled.spilled.push_back(id);
      }
    }
    if (s->users.empty()) {
      Free(ref.slot);  // every entry that wanted it ended while it was written
    }
    return settled;
  }
  // Never published: no entry that needs it can be restored.
  const std::uint32_t slot = ref.slot;
  slots_[slot].state = SlotState::kQuarantined;  // left alone by Unuse meanwhile
  for (const BlockKey& key : slots_[slot].keys) {
    keys_.erase(key);
  }
  slots_[slot].keys.clear();
  EndEntries(slot, settled.failed);
  if (outcome == WriteOutcome::kUnknown) {
    ++quarantined_;  // never reused: the write may still change it
  } else {
    Punch(slot);  // its write retired: whatever it left is discarded
  }
  return settled;
}

// ------------------------------------------------------------------ reads

std::expected<std::vector<Transfer>, Refusal> SpillStore::BeginRestore(EntryId id) {
  const auto found = entries_.find(id);
  if (found == entries_.end()) {
    return std::unexpected(Refusal::kUnknownEntry);
  }
  const Entry& e = found->second;
  if (e.info.state != EntryState::kSpilled) {
    return std::unexpected(Refusal::kNotSpilled);
  }
  std::vector<Transfer> reads;
  reads.reserve(e.shared.size() + e.privates.size());
  for (std::uint32_t i = 0; i < e.shared.size(); ++i) {
    reads.push_back(TransferOf(e.shared[i], true, i));
  }
  for (std::uint32_t i = 0; i < e.privates.size(); ++i) {
    reads.push_back(TransferOf(e.privates[i], false, i));
  }
  for (const Transfer& t : reads) {
    ++slots_[t.slot.slot].reads;
    ++reads_;
  }
  return reads;
}

bool SpillStore::Verify(const Transfer& transfer, std::span<const std::byte> bytes) const {
  const Slot* s = Current(transfer.slot);
  return s != nullptr && s->state == SlotState::kPublished &&
         bytes.size() == settings_.slot_bytes && s->digest == transfer.digest &&
         base::Xxh3_128(bytes) == s->digest;
}

void SpillStore::EndRead(SlotRef ref) {
  Slot* s = Current(ref);
  if (s == nullptr || s->reads == 0) {
    return;
  }
  --s->reads;
  --reads_;
  if (s->reads == 0 && s->state == SlotState::kDraining) {
    Punch(ref.slot);
  }
}

std::vector<EntryId> SpillStore::Corrupt(SlotRef ref) {
  std::vector<EntryId> ended;
  Slot* s = Current(ref);
  if (s == nullptr || s->state != SlotState::kPublished) {
    return ended;
  }
  s->state = SlotState::kQuarantined;  // left alone by Unuse while its users end
  EndEntries(ref.slot, ended);
  slots_[ref.slot].state = SlotState::kPublished;
  Free(ref.slot);
  return ended;
}

// ------------------------------------------------------------------ entries

bool SpillStore::Drop(EntryId entry) {
  if (!entries_.contains(entry)) {
    return false;
  }
  DropEntry(entry);
  return true;
}

std::vector<EntryId> SpillStore::SweepExpired(std::int64_t now_unix_ms, std::int64_t retention_ms) {
  std::vector<EntryId> ended;
  for (const auto& [id, e] : entries_) {
    if (e.info.used_unix_ms <= now_unix_ms - retention_ms) {
      ended.push_back(id);
    }
  }
  for (const EntryId id : ended) {
    DropEntry(id);
  }
  return ended;
}

// A Touch after the last Persist is not in the manifest: after a crash, the
// entry's older last use can end it early, by at most the time since.
void SpillStore::Touch(EntryId entry, std::int64_t used_unix_ms) {
  if (const auto found = entries_.find(entry); found != entries_.end()) {
    found->second.info.used_unix_ms = std::max(found->second.info.used_unix_ms, used_unix_ms);
  }
}

bool SpillStore::Bind(SlotRef ref, BlockKey key) {
  const Slot* s = Current(ref);
  if (s == nullptr || s->state != SlotState::kPublished || !s->shared || keys_.contains(key)) {
    return false;
  }
  keys_.emplace(key, ref.slot);
  slots_[ref.slot].keys.push_back(key);
  return true;
}

const SpilledEntry* SpillStore::Find(EntryId entry) const {
  const auto found = entries_.find(entry);
  return found == entries_.end() ? nullptr : &found->second.info;
}

std::vector<EntryId> SpillStore::entries() const {
  std::vector<EntryId> out;
  out.reserve(entries_.size());
  for (const auto& [id, e] : entries_) {
    out.push_back(id);
  }
  return out;
}

// ------------------------------------------------------------------ manifest
//
//   {"format":"llmp-spill-store","version":1,"build":B,"slot_bytes":N,
//    "slab_slots":N,
//    "slabs":[{"file":F,"device":N,"inode":N,"generation":N|null},...],
//    "blocks":[[slot,shared(0|1),"xxh3"],...],
//    "entries":[{"artifact":A,"layout":L,"used_unix_ms":N,"tokens":[N,...],
//      "shared":[block,...],"private":[block,...]},...],
//    "digest":"xxh3"}
//
// A slot is slab * slab_slots + index; a block is an index into "blocks".

std::expected<void, std::string> SpillStore::Persist(
    memory::SpillWriteBudget& budget, memory::SpillWriteBudget::Clock::time_point now,
    std::int64_t now_unix_ms) {
  // The budget's level first, with entries kept or not: refunds since the
  // last charge (a write that never started) are not lost to a restart.
  if (!KeepBudget(budget_fd_, budget.Level(now, now_unix_ms))) {
    return std::unexpected(std::string("keeping the spill write budget's level failed"));
  }
  if (!settings_.keep_across_restart) {
    return {};
  }
  // The blocks it names reach the device before it does: no write is
  // synced on the way, and a manifest outliving its blocks would only cost
  // integrity failures at restore.
  for (const Slab& slab : slabs_) {
    if (auto synced = platform::SyncFileData(slab.fd); !synced) {
      return std::unexpected(
          std::format("syncing {} for the spill manifest: {}", slab.name, Errno(synced.error())));
    }
  }
  std::string out = "{";
  durable::AppendKey("format", out);
  json::AppendQuoted(kFormat, out);
  out += ',';
  durable::AppendKey("version", out);
  durable::AppendNumber(kVersion, out);
  out += ',';
  durable::AppendKey("build", out);
  json::AppendQuoted(settings_.build, out);
  out += ',';
  durable::AppendKey("slot_bytes", out);
  durable::AppendNumber(settings_.slot_bytes, out);
  out += ',';
  durable::AppendKey("slab_slots", out);
  durable::AppendNumber(settings_.slab_slots, out);
  out += ',';
  durable::AppendKey("slabs", out);
  out += '[';
  for (std::size_t i = 0; i < slabs_.size(); ++i) {
    const platform::FileIdentity& id = slabs_[i].identity;
    out += i == 0 ? "{" : ",{";
    durable::AppendKey("file", out);
    json::AppendQuoted(slabs_[i].name, out);
    out += ',';
    durable::AppendKey("device", out);
    durable::AppendNumber(id.device, out);
    out += ',';
    durable::AppendKey("inode", out);
    durable::AppendNumber(id.inode, out);
    out += ',';
    durable::AppendKey("generation", out);
    if (id.generation) {
      durable::AppendNumber(*id.generation, out);
    } else {
      out += "null";
    }
    out += '}';
  }
  out += "],";
  // The spilled entries, the most recently used first, each with the
  // blocks it adds, as many as fit (the rest are not kept).
  std::vector<Entry*> order;
  for (auto& [id, e] : entries_) {
    e.persisted = false;
    if (e.info.state == EntryState::kSpilled) {
      order.push_back(&e);
    }
  }
  std::vector<Entry*> kept;
  std::ranges::stable_sort(order, [](const Entry* a, const Entry* b) {
    return a->info.used_unix_ms > b->info.used_unix_ms;
  });
  constexpr std::string_view kTail = R"("blocks":[],"entries":[]})";
  const std::size_t fixed = out.size() + kTail.size() + durable::kSuffixBytes;
  std::map<std::uint32_t, std::size_t> blocks;  // slot -> its index in "blocks"
  std::string block_list;
  std::string list;
  for (Entry* e : order) {
    std::map<std::uint32_t, std::size_t> added;
    std::string more;
    const auto index_of = [&](std::uint32_t slot) {
      if (const auto found = blocks.find(slot); found != blocks.end()) {
        return found->second;
      }
      const auto [at, fresh] = added.emplace(slot, blocks.size() + added.size());
      if (fresh) {
        const Slot& s = slots_[slot];
        more += block_list.empty() && more.empty() ? "[" : ",[";
        durable::AppendNumber(slot, more);
        more += s.shared ? ",1,\"" : ",0,\"";
        more += base::ToHex(s.digest);
        more += "\"]";
      }
      return at->second;
    };
    const auto slot_list = [&](const std::vector<std::uint32_t>& slots, std::string& text) {
      text += '[';
      for (std::size_t i = 0; i < slots.size(); ++i) {
        if (i != 0) {
          text += ',';
        }
        durable::AppendNumber(index_of(slots[i]), text);
      }
      text += ']';
    };
    std::string one = list.empty() ? "{" : ",{";
    durable::AppendKey("artifact", one);
    json::AppendQuoted(e->info.artifact, one);
    one += ',';
    durable::AppendKey("layout", one);
    json::AppendQuoted(e->info.layout, one);
    one += ',';
    durable::AppendKey("used_unix_ms", one);
    durable::AppendSigned(e->info.used_unix_ms, one);
    one += ',';
    durable::AppendKey("tokens", one);
    one += '[';
    for (std::size_t i = 0; i < e->info.tokens.size(); ++i) {
      if (i != 0) {
        one += ',';
      }
      durable::AppendSigned(e->info.tokens[i], one);
    }
    one += "],";
    durable::AppendKey("shared", one);
    slot_list(e->shared, one);
    one += ',';
    durable::AppendKey("private", one);
    slot_list(e->privates, one);
    one += '}';
    if (fixed + block_list.size() + more.size() + list.size() + one.size() >
        settings_.most_manifest_bytes) {
      continue;  // past the bound: not kept
    }
    blocks.insert(added.begin(), added.end());
    block_list += more;
    list += one;
    kept.push_back(e);
  }
  durable::AppendKey("blocks", out);
  out += '[';
  out += block_list;
  out += "],";
  durable::AppendKey("entries", out);
  out += '[';
  out += list;
  out += "]}";
  durable::Seal(out);
  // Were the replacement to fail after its rename, a manifest is there all
  // the same: the next slot freed withdraws it.
  manifest_ = true;
  for (Entry* e : kept) {
    e->persisted = true;
  }
  if (auto written = platform::ReplacePrivateFile(dir_, std::string(kManifest).c_str(), out);
      !written) {
    return std::unexpected(std::format("writing the spill manifest: {}", Errno(written.error())));
  }
  return {};
}

std::expected<void, std::string> SpillStore::Adopt(std::string_view text,
                                                   std::vector<std::string>* notes) {
  if (auto sealed = durable::CheckSeal(text); !sealed) {
    return Bad(sealed.error());
  }
  json::Limits limits;
  limits.max_bytes = settings_.most_manifest_bytes;
  limits.max_depth = 8;
  // Every value takes a byte and a separator: the byte bound is the bound.
  limits.max_values = settings_.most_manifest_bytes / 2;
  auto parsed = json::Parse(text, limits);
  if (!parsed) {
    return Bad(parsed.error().ToString());
  }
  using durable::At;
  const json::Value root = parsed->root();
  if (!durable::HasExactly(root, {"format", "version", "build", "slot_bytes", "slab_slots", "slabs",
                                  "blocks", "entries", "digest"})) {
    return Bad("it is not an object of its fields");
  }
  const auto number = [](json::Value v) { return durable::Unsigned(v); };
  if (!At(root, "format").is_string() || At(root, "format").string() != kFormat ||
      number(At(root, "version")) != std::optional<std::uint64_t>(kVersion)) {
    return Bad(std::format("it is not version {} of {}", kVersion, kFormat));
  }
  if (!At(root, "build").is_string() || At(root, "build").string() != settings_.build) {
    return Bad("another build wrote it");
  }
  if (number(At(root, "slot_bytes")) != std::optional<std::uint64_t>(settings_.slot_bytes) ||
      number(At(root, "slab_slots")) != std::optional<std::uint64_t>(settings_.slab_slots)) {
    return Bad("its slots are not this build's");
  }
  // The slabs: each the very file named, whole.
  const json::Value slabs = At(root, "slabs");
  if (!slabs.is_array() || slabs.size() > (capacity_slots_ / settings_.slab_slots) + 1) {
    return Bad("its slabs are not a list within the spill capacity");
  }
  const std::uint64_t slab_bytes = settings_.slot_bytes * settings_.slab_slots;
  for (std::size_t i = 0; i < slabs.size(); ++i) {
    const json::Value slab = slabs.at(i);
    if (!durable::HasExactly(slab, {"file", "device", "inode", "generation"}) ||
        !At(slab, "file").is_string() || At(slab, "file").string() != SlabName(i)) {
      return Bad("a slab is not named in order");
    }
    platform::FileIdentity expected;
    const auto device = number(At(slab, "device"));
    const auto inode = number(At(slab, "inode"));
    if (!device || !inode) {
      return Bad("a slab's identity is not numbers");
    }
    expected.device = *device;
    expected.inode = *inode;
    if (!At(slab, "generation").is_null()) {
      const auto generation = number(At(slab, "generation"));
      if (!generation) {
        return Bad("a slab's generation is not a number");
      }
      expected.generation = generation;
    }
    const std::string name = SlabName(i);
    auto file = platform::OpenPrivateFile(dir_, name.c_str(), {.write = true, .direct = true});
    if (!file) {
      return Bad(std::format("{}: {}", name, Errno(file.error())));
    }
    slabs_.push_back({.name = name, .fd = file->fd, .identity = file->identity});
    // Whole slots; every slab whole but the last (S_spill may cut it short).
    const bool last = i + 1 == slabs.size();
    if (file->identity != expected || file->bytes == 0 || file->bytes % settings_.slot_bytes != 0 ||
        file->bytes > slab_bytes || (!last && file->bytes != slab_bytes)) {
      return Bad(std::format("{} is not the file it names", name));
    }
    slots_.resize(slabs_.size() * settings_.slab_slots);
    for (std::uint64_t slot = file->bytes / settings_.slot_bytes; slot < settings_.slab_slots;
         ++slot) {
      slots_[(i * settings_.slab_slots) + slot].state = SlotState::kAbsent;
    }
  }
  slots_.resize(slabs_.size() * settings_.slab_slots);
  // The blocks.
  const json::Value blocks = At(root, "blocks");
  if (!blocks.is_array() || blocks.size() > slots_.size() || blocks.size() > capacity_slots_) {
    return Bad("its blocks are not a list within its slabs");
  }
  std::vector<std::uint32_t> block_slots;
  block_slots.reserve(blocks.size());
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    const json::Value b = blocks.at(i);
    if (!b.is_array() || b.size() != 3) {
      return Bad("a block is not [slot, shared, digest]");
    }
    const auto slot = number(b.at(0));
    const auto shared = number(b.at(1));
    const auto digest = b.at(2).is_string() ? durable::ParseDigest(b.at(2).string()) : std::nullopt;
    if (!slot || *slot >= slots_.size() || !shared || *shared > 1 || !digest ||
        slots_[*slot].state != SlotState::kFree) {
      return Bad("a block names no slot of its slabs once, or no digest");
    }
    Slot& s = slots_[*slot];
    s.state = SlotState::kPublished;
    s.shared = *shared == 1;
    s.digest = *digest;
    s.serial = next_serial_++;
    s.allocated = true;
    block_slots.push_back(static_cast<std::uint32_t>(*slot));
  }
  // The entries: within retention, each block an index; private ones its own.
  const json::Value entries = At(root, "entries");
  if (!entries.is_array()) {
    return Bad("its entries are not a list");
  }
  std::vector<std::uint32_t> private_users(slots_.size(), 0);
  std::size_t expired = 0;
  std::vector<Entry> adopted;
  for (std::size_t i = 0; i < entries.size(); ++i) {
    const json::Value v = entries.at(i);
    if (!durable::HasExactly(
            v, {"artifact", "layout", "used_unix_ms", "tokens", "shared", "private"}) ||
        !At(v, "artifact").is_string() || !At(v, "layout").is_string() ||
        !At(v, "used_unix_ms").is_integer() || !At(v, "used_unix_ms").int64() ||
        !At(v, "tokens").is_array() || !At(v, "shared").is_array() ||
        !At(v, "private").is_array()) {
      return Bad("an entry is not an object of its fields");
    }
    Entry e;
    e.info.artifact = std::string(At(v, "artifact").string());
    e.info.layout = std::string(At(v, "layout").string());
    // A last use past this start's clock (it was stepped back) counts as
    // now, so retention still ends it.
    e.info.used_unix_ms = std::min(*At(v, "used_unix_ms").int64(), settings_.now_unix_ms);
    e.info.state = EntryState::kSpilled;
    e.info.adopted = true;
    e.persisted = true;
    const json::Value tokens = At(v, "tokens");
    e.info.tokens.reserve(tokens.size());
    for (std::size_t t = 0; t < tokens.size(); ++t) {
      const auto token = tokens.at(t).int64();
      if (!tokens.at(t).is_integer() || !token || *token < 0 ||
          *token > std::numeric_limits<std::int32_t>::max()) {
        return Bad("an entry's token is not a token ID");
      }
      e.info.tokens.push_back(static_cast<std::int32_t>(*token));
    }
    for (const auto& [field, shared] : {std::pair{"shared", true}, std::pair{"private", false}}) {
      const json::Value list = At(v, field);
      auto& slots = shared ? e.shared : e.privates;
      for (std::size_t b = 0; b < list.size(); ++b) {
        const auto block = number(list.at(b));
        if (!block || *block >= block_slots.size() ||
            slots_[block_slots[*block]].shared != shared) {
          return Bad("an entry names a block it cannot have");
        }
        const std::uint32_t slot = block_slots[*block];
        if (!shared && ++private_users[slot] > 1) {
          return Bad("two entries name one private block");
        }
        slots.push_back(slot);
      }
    }
    e.info.shared_blocks = static_cast<std::uint32_t>(e.shared.size());
    e.info.private_blocks = static_cast<std::uint32_t>(e.privates.size());
    if (e.info.used_unix_ms <= settings_.now_unix_ms - settings_.retention_ms) {
      ++expired;
      continue;
    }
    adopted.push_back(std::move(e));
  }
  // Valid: the state becomes the store's. Every block counts as used until
  // the entries that need it are in; then the unwanted ones are freed.
  used_ = block_slots.size();
  for (Entry& e : adopted) {
    const EntryId id = next_entry_++;
    for (const auto& list : {e.shared, e.privates}) {
      for (const std::uint32_t slot : list) {
        if (std::ranges::find(slots_[slot].users, id) == slots_[slot].users.end()) {
          slots_[slot].users.push_back(id);
        }
      }
    }
    entries_.emplace(id, std::move(e));
  }
  manifest_ = true;
  // What free slots hold goes (D-014), a run of them at a time.
  for (std::uint32_t slot = 0; slot < slots_.size();) {
    if (slots_[slot].state != SlotState::kFree) {
      ++slot;
      continue;
    }
    std::uint32_t end = slot;
    while (end < slots_.size() && slots_[end].state == SlotState::kFree &&
           (end == slot || end % settings_.slab_slots != 0)) {
      ++end;
    }
    const bool punched = platform::DiscardFileRange(
                             slabs_[slot / settings_.slab_slots].fd,
                             std::uint64_t{slot % settings_.slab_slots} * settings_.slot_bytes,
                             std::uint64_t{end - slot} * settings_.slot_bytes)
                             .has_value();
    if (!punched) {
      ++punch_failures_;
    }
    for (std::uint32_t free = slot; free < end; ++free) {
      slots_[free].allocated = !punched;
      (punched ? free_punched_ : free_allocated_).push_back(free);
    }
    slot = end;
  }
  for (std::uint32_t slot = 0; slot < slots_.size(); ++slot) {
    if (slots_[slot].state == SlotState::kPublished && slots_[slot].users.empty()) {
      Free(slot);  // an expired entry's: withdraws the manifest
    }
  }
  // Slab files past those named are not this store's any more.
  if (auto listed = platform::ListPrivateDirectory(dir_); listed) {
    for (const platform::DirectoryEntry& entry : *listed) {
      if (const auto slab = SlabOf(entry.name); slab && *slab >= slabs_.size()) {
        std::ignore = platform::RemovePrivate(dir_, entry.name.c_str());
      }
    }
  }
  if (notes != nullptr && expired != 0) {
    notes->push_back(std::format("{} spilled entries past their retention were not kept", expired));
  }
  return {};
}

}  // namespace llmp::runtime::spill
