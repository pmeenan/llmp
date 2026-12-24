// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/spill_store.h"

#include <fcntl.h>
#include <sys/stat.h>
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

// The number a name gives (<prefix><N><suffix>, N decimal without leading
// zeros, at most 9 digits), if it is one.
std::optional<std::size_t> NumberIn(std::string_view name, std::string_view kPrefix,
                                    std::string_view kSuffix) {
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

// The slab a name gives (slab-<N>.spill), if it is one.
std::optional<std::size_t> SlabOf(std::string_view name) {
  return NumberIn(name, "slab-", ".spill");
}

std::string RecordName(std::uint64_t number) { return std::format("entry-{}.rec", number); }
// The record a name gives (entry-<N>.rec), if it is one.
std::optional<std::size_t> RecordOfName(std::string_view name) {
  return NumberIn(name, "entry-", ".rec");
}

std::unexpected<std::string> Bad(std::string_view what) {
  return std::unexpected(std::string(what));
}

//   {"format":"llmp-spill-write-budget","version":1,"bytes":N,"unix_ms":N,
//    "digest":"xxh3"}
constexpr std::string_view kBudgetFormat = "llmp-spill-write-budget";
// Its own version: the entry records' (kVersion) moving leaves it valid.
constexpr std::uint32_t kBudgetVersion = 1;
constexpr std::size_t kMostBudgetRecordBytes = 4096;

std::string BudgetRecord(const memory::SpillBudgetLevel& level) {
  std::string out = "{";
  durable::AppendKey("format", out);
  base::json::AppendQuoted(kBudgetFormat, out);
  out += ',';
  durable::AppendKey("version", out);
  durable::AppendNumber(kBudgetVersion, out);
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
      durable::Unsigned(At(root, "version")) != std::optional<std::uint64_t>(kBudgetVersion) ||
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
  store->Adopt(notes);
  return store;
}

std::uint64_t SpillStore::OnDiskBytes(int spill) {
  const std::string name(kDirectory);
  const int dir = ::openat(spill, name.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dir < 0) {
    return 0;
  }
  std::uint64_t bytes = 0;
  if (auto listed = platform::ListPrivateDirectory(dir); listed) {
    for (const platform::DirectoryEntry& entry : *listed) {
      struct stat st{};
      if (entry.regular && SlabOf(entry.name) &&
          ::fstatat(dir, entry.name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 && st.st_blocks > 0) {
        bytes += static_cast<std::uint64_t>(st.st_blocks) * 512U;
      }
    }
  }
  (void)::close(dir);
  return bytes;
}

// ------------------------------------------------------------------ slots

std::expected<void, Refusal> SpillStore::AddSlab(bool allocate) {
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
  // Its space before anything is written there (D-055); sparse (each
  // slot's allocated as it is reserved) for one made at adoption.
  std::expected<void, int> made;
  if (allocate) {
    made = platform::AllocateFileRange(file->fd, 0, bytes);
  } else if (::ftruncate(file->fd, static_cast<off_t>(bytes)) != 0) {
    made = std::unexpected(errno);
  }
  if (!made) {
    (void)::close(file->fd);
    std::ignore = platform::RemovePrivate(dir_, name.c_str());
    return std::unexpected(made.error() == ENOSPC ? Refusal::kSpillFull : Refusal::kIo);
  }
  slabs_.push_back({.name = name, .fd = file->fd, .identity = file->identity});
  const auto first = static_cast<std::uint32_t>(slots_.size());
  slots_.resize(slots_.size() + settings_.slab_slots);
  for (std::uint32_t i = count; i < settings_.slab_slots; ++i) {
    slots_[first + i].state = SlotState::kAbsent;
  }
  // Taken from the back: the slab's slots in order.
  for (std::uint32_t i = count; i > 0; --i) {
    slots_[first + i - 1].allocated = allocate;
    (allocate ? free_allocated_ : free_punched_).push_back(first + i - 1);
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
  s.holds = 0;
  --used_;
  --writing_;
  free_allocated_.push_back(slot);  // nothing was written: its space stays
}

void SpillStore::Punch(std::uint32_t slot) {
  Slot& s = slots_[slot];
  s.state = SlotState::kFree;
  s.users.clear();
  s.holds = 0;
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

void SpillStore::Free(std::uint32_t slot) {
  Slot& s = slots_[slot];
  for (const BlockKey& key : s.keys) {
    if (const auto found = keys_.find(key); found != keys_.end() && found->second == slot) {
      keys_.erase(found);
    }
  }
  s.keys.clear();
  s.holds = 0;  // its block is gone: a holder writes it again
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
  // whoever is ending its users; a held one once its holds end.
  if (s.users.empty() && s.holds == 0 && s.state == SlotState::kPublished) {
    Free(slot);
  }
}

bool SpillStore::Withdraw(const std::string& record) {
  if (::unlinkat(dir_, record.c_str(), 0) != 0 && errno != ENOENT) {
    return false;
  }
  return platform::SyncDirectory(dir_).has_value();
}

void SpillStore::Release(EntryId id, const Entry& e) {
  for (const std::uint32_t slot : e.shared) {
    Unuse(slot, id);
  }
  for (const std::uint32_t slot : e.privates) {
    Unuse(slot, id);
  }
}

void SpillStore::DropEntry(EntryId entry) {
  const auto found = entries_.find(entry);
  if (found == entries_.end()) {
    return;
  }
  Entry e = std::move(found->second);
  entries_.erase(found);
  // Its record gone before any of its slots is freed, and synced: a
  // restart, even after a power loss, never brings it back. Until that
  // succeeds its slots stay held (retried at each Persist): a record that
  // outlives it names only blocks still as it wrote them.
  if (!e.record.empty() && !Withdraw(e.record)) {
    withdrawing_.emplace_back(entry, std::move(e));
    return;
  }
  Release(entry, e);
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

bool SpillStore::Charge(memory::SpillWriteBudget& budget, std::uint64_t bytes,
                        memory::SpillWriteBudget::Clock::time_point now, std::int64_t now_unix_ms) {
  if (bytes == 0) {
    return true;
  }
  if (!budget.Covers(bytes, now)) {
    std::ignore = budget.TryCharge(bytes, now);  // counted as refused
    return false;
  }
  memory::SpillBudgetLevel level = budget.Level(now, now_unix_ms);
  level.bytes -= bytes;
  if (!KeepBudget(budget_fd_, level)) {
    return false;
  }
  return budget.TryCharge(bytes, now);
}

std::expected<SpillPlan, Refusal> SpillStore::BeginSpill(
    EntrySpec spec, memory::SpillWriteBudget& budget,
    memory::SpillWriteBudget::Clock::time_point now, std::int64_t now_unix_ms) {
  std::optional<PairEntry> pair;
  if (spec.meta.find("\"pair_entry_id\":") != std::string::npos) {
    auto meta = ParseEntryMeta(spec.meta);
    if (!meta || !meta->pair) return std::unexpected(Refusal::kIo);
    pair = meta->pair;
    for (const auto& [id, e] : entries_)
      if (e.info.pair && e.info.pair->pair_entry_id == pair->pair_entry_id)
        return std::unexpected(Refusal::kIo);
  }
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
    if (!Charge(budget, charge, now, now_unix_ms)) {
      return std::unexpected(Refusal::kIo);
    }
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
                .adopted = false,
                .meta = std::move(spec.meta)};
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
  entry.info.pair = std::move(pair);
  if (entry.pending == 0) {
    entry.info.state = entry.info.pair ? EntryState::kAwaitingPeer : EntryState::kSpilled;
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
        e.info.state = e.info.pair ? EntryState::kAwaitingPeer : EntryState::kSpilled;
        if (!e.info.pair) settled.spilled.push_back(id);
      }
    }
    if (s->users.empty() && s->holds == 0) {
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

std::expected<std::vector<Transfer>, Refusal> SpillStore::BeginRestore(EntryId id,
                                                                       RestoreScope scope) {
  auto it = entries_.find(id);
  if (it != entries_.end() && it->second.info.pair &&
      !std::exchange(it->second.restore_allowed, false))
    return std::unexpected(Refusal::kNotSpilled);
  return HoldReads(id, std::move(scope));
}
std::expected<std::vector<Transfer>, Refusal> SpillStore::HoldReads(EntryId id,
                                                                    RestoreScope scope) {
  const auto found = entries_.find(id);
  if (found == entries_.end()) {
    return std::unexpected(Refusal::kUnknownEntry);
  }
  const Entry& e = found->second;
  if (e.info.state != EntryState::kSpilled) {
    return std::unexpected(Refusal::kNotSpilled);
  }
  std::vector<Transfer> reads;
  if (!scope.blocks.empty()) {
    const std::size_t total = e.shared.size() + e.privates.size();
    for (std::size_t i = 0; i < scope.blocks.size(); ++i) {
      if (scope.blocks[i] >= total || (i != 0 && scope.blocks[i] <= scope.blocks[i - 1])) {
        return std::unexpected(Refusal::kUnknownEntry);  // names no block of the entry
      }
    }
    reads.reserve(scope.blocks.size());
    for (const std::uint32_t b : scope.blocks) {
      if (b < e.shared.size()) {
        reads.push_back(TransferOf(e.shared[b], true, b));
      } else {
        const auto p = static_cast<std::uint32_t>(b - e.shared.size());
        reads.push_back(TransferOf(e.privates[p], false, p));
      }
    }
  } else {
    const auto shared =
        static_cast<std::uint32_t>(std::min<std::size_t>(scope.shared_blocks, e.shared.size()));
    reads.reserve(shared + (scope.with_private ? e.privates.size() : 0));
    for (std::uint32_t i = 0; i < shared; ++i) {
      reads.push_back(TransferOf(e.shared[i], true, i));
    }
    for (std::uint32_t i = 0; scope.with_private && i < e.privates.size(); ++i) {
      reads.push_back(TransferOf(e.privates[i], false, i));
    }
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

std::optional<PairEntry> SpillStore::PairVote(EntryId id) const {
  const auto* e = Find(id);
  return e && e->state != EntryState::kWriting ? e->pair : std::nullopt;
}

bool SpillStore::ConfirmPairedEntry(EntryId id, const std::optional<PairEntry>& peer) {
  auto local = PairVote(id);
  if (local) local->rank ^= 1U;
  if (!local || local != peer) {
    if (const auto* e = Find(id); e && e->pair) Drop(id);
    return false;
  }
  auto& e = entries_.at(id);
  e.locally_verified = e.restore_allowed = false;
  e.info.state = EntryState::kSpilled;
  return true;
}

void SpillStore::ReconcilePairedEntries(std::span<const std::uint64_t> peer_entry_ids) {
  const std::set<std::uint64_t> ids(peer_entry_ids.begin(), peer_entry_ids.end());
  for (auto id : entries()) {
    const auto& p = entries_.at(id).info.pair;
    if (p && !ids.contains(p->pair_entry_id)) Drop(id);
  }
}

std::expected<void, std::vector<SpillStore::DroppedEntry>> SpillStore::VerifyPairedEntry(
    EntryId id, std::span<std::byte> buffer) {
  std::vector<DroppedEntry> dropped;
  if (!PairVote(id) || buffer.size() != slot_bytes()) return std::unexpected(std::move(dropped));
  entries_.at(id).locally_verified = false;
  entries_.at(id).restore_allowed = false;
  auto reads = HoldReads(id, {});
  if (!reads) return std::unexpected(std::move(dropped));
  bool valid = true;
  for (const auto& t : *reads) {
    if (!platform::TransferDirectFile(t.fd, t.offset, buffer, false) || !Verify(t, buffer)) {
      valid = false;
      std::map<EntryId, std::optional<PairEntry>> identities;
      if (auto* slot = Current(t.slot))
        for (auto user : slot->users)
          if (auto* info = Find(user)) identities.emplace(user, info->pair);
      for (auto ended : Corrupt(t.slot)) dropped.push_back({ended, identities.at(ended)});
    }
    EndRead(t.slot);
  }
  if (valid) entries_.at(id).locally_verified = true;
  if (!valid) return std::unexpected(std::move(dropped));
  return {};
}

EntryId SpillStore::PairedId(std::uint64_t pair_entry_id) const {
  for (const auto& [id, e] : entries_)
    if (e.info.pair && e.info.pair->pair_entry_id == pair_entry_id) return id;
  return 0;
}

std::optional<PairEntry> SpillStore::RestoreVote(EntryId id) const {
  auto it = entries_.find(id);
  return it != entries_.end() && it->second.locally_verified ? it->second.info.pair : std::nullopt;
}

bool SpillStore::ConfirmPairedRestore(EntryId id, const std::optional<PairEntry>& peer) {
  auto local = RestoreVote(id);
  if (local) local->rank ^= 1U;
  if (!local || local != peer) {
    if (auto* e = Find(id); e && e->pair) Drop(id);
    return false;
  }
  auto& e = entries_.at(id);
  e.locally_verified = false;
  e.restore_allowed = true;
  return true;
}

std::vector<EntryId> SpillStore::SweepExpired(std::int64_t now_unix_ms, std::int64_t retention_ms) {
  std::vector<EntryId> ended;
  for (const auto& [id, e] : entries_) {
    if (e.info.pair) continue;
    if (e.info.used_unix_ms <= now_unix_ms - retention_ms) {
      ended.push_back(id);
    }
  }
  for (const EntryId id : ended) {
    DropEntry(id);
  }
  return ended;
}

// A Touch after the last Persist is not in its record: after a crash, the
// entry's older last use can end it early, by at most the time since.
void SpillStore::Touch(EntryId entry, std::int64_t used_unix_ms) {
  if (const auto found = entries_.find(entry); found != entries_.end()) {
    found->second.info.used_unix_ms = std::max(found->second.info.used_unix_ms, used_unix_ms);
  }
}

bool SpillStore::Bind(SlotRef ref, BlockKey key, const Digest& content) {
  const Slot* s = Current(ref);
  if (s == nullptr || s->state != SlotState::kPublished || !s->shared || s->digest != content ||
      keys_.contains(key)) {
    return false;
  }
  keys_.emplace(key, ref.slot);
  slots_[ref.slot].keys.push_back(key);
  return true;
}

SpillStore::Held SpillStore::Hold(std::span<const BlockKey> shared, std::uint32_t private_blocks) {
  Held held;
  std::set<BlockKey> fresh;
  std::set<std::uint32_t> taken;
  for (const BlockKey& key : shared) {
    const auto found = keys_.find(key);
    if (found == keys_.end()) {
      fresh.insert(key);
      continue;
    }
    if (!taken.insert(found->second).second) {
      continue;  // a block named twice is held once
    }
    Slot& s = slots_[found->second];
    ++s.holds;
    held.slots.push_back({.slot = found->second, .serial = s.serial});
  }
  held.new_bytes = (fresh.size() + std::uint64_t{private_blocks}) * settings_.slot_bytes;
  return held;
}

void SpillStore::Unhold(std::span<const SlotRef> slots) {
  for (const SlotRef ref : slots) {
    Slot* s = Current(ref);
    if (s == nullptr || s->holds == 0) {
      continue;  // freed meanwhile (an integrity failure, a failed write)
    }
    if (--s->holds == 0 && s->users.empty() && s->state == SlotState::kPublished) {
      Free(ref.slot);
    }
  }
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

// ------------------------------------------------------------------ records
//
//   {"format":"llmp-spill-entry","version":3,"build":B,"slot_bytes":N,
//    "slab_slots":N,
//    "slabs":[{"slab":N,"device":N,"inode":N,"generation":N|null},...],
//    "artifact":A,"layout":L,"meta":M,"used_unix_ms":N,"tokens":[N,...],
//    "shared":[[slot,"xxh3"],...],"private":[[slot,"xxh3"],...],
//    "digest":"xxh3"}
//
// A slot is slab * slab_slots + index; "slabs" names each slab its blocks
// are in, once, in slab order.

std::string SpillStore::RecordOf(const Entry& e) const {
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
  std::set<std::size_t> used;
  for (const auto& list : {e.shared, e.privates}) {
    for (const std::uint32_t slot : list) {
      used.insert(slot / settings_.slab_slots);
    }
  }
  durable::AppendKey("slabs", out);
  out += '[';
  for (const std::size_t slab : used) {
    const platform::FileIdentity& id = slabs_[slab].identity;
    out += out.back() == '[' ? "{" : ",{";
    durable::AppendKey("slab", out);
    durable::AppendNumber(slab, out);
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
  durable::AppendKey("artifact", out);
  json::AppendQuoted(e.info.artifact, out);
  out += ',';
  durable::AppendKey("layout", out);
  json::AppendQuoted(e.info.layout, out);
  out += ',';
  durable::AppendKey("meta", out);
  json::AppendQuoted(e.info.meta, out);
  out += ',';
  durable::AppendKey("used_unix_ms", out);
  durable::AppendSigned(e.info.used_unix_ms, out);
  out += ',';
  durable::AppendKey("tokens", out);
  out += '[';
  for (std::size_t i = 0; i < e.info.tokens.size(); ++i) {
    if (i != 0) {
      out += ',';
    }
    durable::AppendSigned(e.info.tokens[i], out);
  }
  out += "],";
  const auto blocks = [&](std::string_view key, const std::vector<std::uint32_t>& slots) {
    durable::AppendKey(key, out);
    out += '[';
    for (std::size_t i = 0; i < slots.size(); ++i) {
      out += i == 0 ? "[" : ",[";
      durable::AppendNumber(slots[i], out);
      out += ",\"";
      out += base::ToHex(slots_[slots[i]].digest);
      out += "\"]";
    }
    out += ']';
  };
  blocks("shared", e.shared);
  out += ',';
  blocks("private", e.privates);
  out += '}';
  durable::Seal(out);
  return out;
}

std::vector<std::uint64_t> SpillStore::FreedInOrder(std::span<const EntryId> order) const {
  std::vector<std::uint64_t> freed(order.size(), 0);
  std::map<EntryId, std::size_t> at;
  for (std::size_t i = 0; i < order.size(); ++i) at.try_emplace(order[i], i);
  std::set<std::uint32_t> seen;
  for (const EntryId id : order) {
    const auto it = entries_.find(id);
    if (it == entries_.end()) continue;
    for (const auto* list : {&it->second.shared, &it->second.privates}) {
      for (const std::uint32_t slot : *list) {
        if (slot >= slots_.size() || !seen.insert(slot).second) continue;
        // Freed with the last of its users to end; never while another
        // entry, outside `order`, still uses it.
        std::size_t last = 0;
        bool all = !slots_[slot].users.empty() && slots_[slot].holds == 0;
        for (const EntryId user : slots_[slot].users) {
          const auto found = at.find(user);
          if (found == at.end()) {
            all = false;
            break;
          }
          last = std::max(last, found->second);
        }
        if (all) freed[last] += settings_.slot_bytes;
      }
    }
  }
  return freed;
}

std::size_t SpillStore::recorded() const {
  return static_cast<std::size_t>(
      std::ranges::count_if(entries_, [](const auto& e) { return !e.second.record.empty(); }));
}

std::expected<void, std::string> SpillStore::Persist(
    memory::SpillWriteBudget& budget, memory::SpillWriteBudget::Clock::time_point now,
    std::int64_t now_unix_ms) {
  // The budget's level first, with entries kept or not: refunds since the
  // last charge (a write that never started) are not lost to a restart.
  if (!KeepBudget(budget_fd_, budget.Level(now, now_unix_ms))) {
    return std::unexpected(std::string("keeping the spill write budget's level failed"));
  }
  // Withdrawals that failed before, again: their slots go once they did.
  std::erase_if(withdrawing_, [&](auto& pending) {
    if (!Withdraw(pending.second.record)) return false;
    Release(pending.first, pending.second);
    return true;
  });
  if (!settings_.keep_across_restart) {
    return {};
  }
  // Each due record's text first: one past the bound is never kept (and
  // never asked again), so it costs no sync.
  std::vector<std::pair<Entry*, std::string>> due;
  for (auto& [id, e] : entries_) {
    if (e.info.state == EntryState::kSpilled && !e.unrecordable &&
        (e.record.empty() || e.recorded_used_ms != e.info.used_unix_ms)) {
      std::string text = RecordOf(e);
      if (text.size() > settings_.most_record_bytes) {
        e.unrecordable = true;  // not kept (an older record of it still names it)
        continue;
      }
      due.emplace_back(&e, std::move(text));
    }
  }
  if (due.empty()) {
    return {};
  }
  // The blocks a record names reach the device before it does: no write
  // is synced on the way, and a record outliving its blocks would only
  // cost integrity failures at restore.
  for (const Slab& slab : slabs_) {
    if (slab.fd < 0) {
      continue;
    }
    if (auto synced = platform::SyncFileData(slab.fd); !synced) {
      return std::unexpected(
          std::format("syncing {} for the spill records: {}", slab.name, Errno(synced.error())));
    }
  }
  for (auto& [e, text] : due) {
    const std::string name = e->record.empty() ? RecordName(next_record_++) : e->record;
    if (auto written = platform::ReplacePrivateFile(dir_, name.c_str(), text); !written) {
      return std::unexpected(std::format("writing {}: {}", name, Errno(written.error())));
    }
    e->record = name;
    e->recorded_used_ms = e->info.used_unix_ms;
  }
  return {};
}

namespace {

// One record as read: its blocks by slot, the slabs it names.
struct ReadRecord {
  std::string name;
  SpilledEntry info;
  std::vector<std::pair<std::uint32_t, Digest>> shared;
  std::vector<std::pair<std::uint32_t, Digest>> privates;
  std::map<std::size_t, platform::FileIdentity> slabs;
};

std::expected<ReadRecord, std::string> ParseRecord(std::string_view text,
                                                   const StoreSettings& settings,
                                                   std::uint64_t capacity_slots) {
  if (auto sealed = durable::CheckSeal(text); !sealed) {
    return Bad(sealed.error());
  }
  json::Limits limits;
  limits.max_bytes = settings.most_record_bytes;
  limits.max_depth = 8;
  // Every value takes a byte and a separator: the byte bound is the bound.
  limits.max_values = settings.most_record_bytes / 2;
  auto parsed = json::Parse(text, limits);
  if (!parsed) {
    return Bad(parsed.error().ToString());
  }
  using durable::At;
  const json::Value root = parsed->root();
  if (!durable::HasExactly(
          root, {"format", "version", "build", "slot_bytes", "slab_slots", "slabs", "artifact",
                 "layout", "meta", "used_unix_ms", "tokens", "shared", "private", "digest"})) {
    return Bad("it is not an object of its fields");
  }
  const auto number = [](json::Value v) { return durable::Unsigned(v); };
  if (!At(root, "format").is_string() || At(root, "format").string() != kFormat ||
      number(At(root, "version")) != std::optional<std::uint64_t>(kVersion)) {
    return Bad(std::format("it is not version {} of {}", kVersion, kFormat));
  }
  if (!At(root, "build").is_string() || At(root, "build").string() != settings.build) {
    return Bad("another build wrote it");
  }
  if (number(At(root, "slot_bytes")) != std::optional<std::uint64_t>(settings.slot_bytes) ||
      number(At(root, "slab_slots")) != std::optional<std::uint64_t>(settings.slab_slots)) {
    return Bad("its slots are not this build's");
  }
  ReadRecord out;
  const json::Value slabs = At(root, "slabs");
  if (!slabs.is_array()) {
    return Bad("its slabs are not a list");
  }
  for (std::size_t i = 0; i < slabs.size(); ++i) {
    const json::Value slab = slabs.at(i);
    if (!durable::HasExactly(slab, {"slab", "device", "inode", "generation"})) {
      return Bad("a slab is not an object of its fields");
    }
    const auto index = number(At(slab, "slab"));
    const auto device = number(At(slab, "device"));
    const auto inode = number(At(slab, "inode"));
    if (!index || !device || !inode || *index > capacity_slots / settings.slab_slots ||
        (!out.slabs.empty() && out.slabs.rbegin()->first >= *index)) {
      return Bad("a slab is not one of the spill capacity's, in order");
    }
    platform::FileIdentity id;
    id.device = *device;
    id.inode = *inode;
    if (!At(slab, "generation").is_null()) {
      const auto generation = number(At(slab, "generation"));
      if (!generation) {
        return Bad("a slab's generation is not a number");
      }
      id.generation = generation;
    }
    out.slabs.emplace(*index, id);
  }
  if (!At(root, "artifact").is_string() || !At(root, "layout").is_string() ||
      !At(root, "meta").is_string() || !At(root, "used_unix_ms").is_integer() ||
      !At(root, "used_unix_ms").int64() || !At(root, "tokens").is_array() ||
      !At(root, "shared").is_array() || !At(root, "private").is_array()) {
    return Bad("its entry is not of its fields' types");
  }
  out.info.artifact = std::string(At(root, "artifact").string());
  out.info.layout = std::string(At(root, "layout").string());
  out.info.meta = std::string(At(root, "meta").string());
  // A last use past this start's clock (it was stepped back) counts as
  // now, so retention still ends it.
  out.info.used_unix_ms = std::min(*At(root, "used_unix_ms").int64(), settings.now_unix_ms);
  out.info.state = EntryState::kSpilled;
  if (out.info.meta.find("\"pair_entry_id\":") != std::string::npos) {
    auto meta = ParseEntryMeta(out.info.meta);
    if (!meta || !meta->pair) return Bad("invalid pair metadata");
    out.info.pair = meta->pair;
    out.info.state = EntryState::kAwaitingPeer;
  }
  out.info.adopted = true;
  const json::Value tokens = At(root, "tokens");
  out.info.tokens.reserve(tokens.size());
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    const auto token = tokens.at(t).int64();
    if (!tokens.at(t).is_integer() || !token || *token < 0 ||
        *token > std::numeric_limits<std::int32_t>::max()) {
      return Bad("a token is not a token ID");
    }
    out.info.tokens.push_back(static_cast<std::int32_t>(*token));
  }
  for (const auto& [field, list] :
       {std::pair{"shared", &out.shared}, std::pair{"private", &out.privates}}) {
    const json::Value blocks = At(root, field);
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      const json::Value block = blocks.at(b);
      if (!block.is_array() || block.size() != 2) {
        return Bad("a block is not [slot, digest]");
      }
      const auto slot = number(block.at(0));
      const auto digest =
          block.at(1).is_string() ? durable::ParseDigest(block.at(1).string()) : std::nullopt;
      if (!slot || *slot >= capacity_slots || !digest ||
          !out.slabs.contains(*slot / settings.slab_slots)) {
        return Bad("a block names no slot of its slabs, or no digest");
      }
      list->emplace_back(static_cast<std::uint32_t>(*slot), *digest);
    }
  }
  if (out.shared.empty() && out.privates.empty()) {
    return Bad("it names no block");
  }
  out.info.shared_blocks = static_cast<std::uint32_t>(out.shared.size());
  out.info.private_blocks = static_cast<std::uint32_t>(out.privates.size());
  return out;
}

}  // namespace

void SpillStore::Adopt(std::vector<std::string>* notes) {
  const auto note = [&](std::string text) {
    if (notes != nullptr) {
      notes->push_back(std::move(text));
    }
  };
  auto listed = platform::ListPrivateDirectory(dir_);
  if (!listed) {
    note(std::format("{}: {}; no spilled entry is kept", kDirectory, Errno(listed.error())));
    return;  // its slabs are made anew (truncated) as they are needed
  }
  // The records, each on its own: one that does not validate goes alone.
  std::vector<ReadRecord> records;
  std::set<std::size_t> slab_files;
  std::size_t expired = 0;
  for (const platform::DirectoryEntry& entry : *listed) {
    if (entry.name.ends_with(".tmp")) {
      std::ignore = platform::RemovePrivate(dir_, entry.name.c_str());  // a crashed write's
      continue;
    }
    if (const auto slab = SlabOf(entry.name); slab && entry.regular) {
      slab_files.insert(*slab);
      continue;
    }
    const auto number = RecordOfName(entry.name);
    if (!number) {
      continue;
    }
    next_record_ = std::max<std::uint64_t>(next_record_, std::uint64_t{*number} + 1);
    auto text = platform::ReadPrivateFile(dir_, entry.name.c_str(), settings_.most_record_bytes);
    auto record = text ? ParseRecord(*text, settings_, capacity_slots_)
                       : std::expected<ReadRecord, std::string>(Bad(Errno(text.error())));
    if (record && !record->info.pair &&
        record->info.used_unix_ms <= settings_.now_unix_ms - settings_.retention_ms) {
      ++expired;
      record = Bad("expired");
    } else if (!record) {
      note(std::format("{}: {}; its entry is not kept", entry.name, record.error()));
    }
    if (!record) {
      std::ignore = platform::RemovePrivate(dir_, entry.name.c_str());
      continue;
    }
    record->name = entry.name;
    records.push_back(std::move(*record));
  }
  // The slabs records name, opened once each (never created here).
  std::map<std::size_t, platform::PrivateFile> opened;
  for (const ReadRecord& r : records) {
    for (const auto& [slab, id] : r.slabs) {
      if (opened.contains(slab) || !slab_files.contains(slab)) {
        continue;
      }
      const std::string name = SlabName(slab);
      if (auto file =
              platform::OpenPrivateFile(dir_, name.c_str(), {.write = true, .direct = true});
          file) {
        opened.emplace(slab, *file);
      }
    }
  }
  // Each record against the slabs and the records adopted before it: its
  // slabs the very files, its slots within them, a slot one shared block
  // (one digest) or one entry's private block.
  struct Held {
    bool shared = false;
    Digest digest{};
  };
  const std::uint64_t slab_bytes = settings_.slot_bytes * settings_.slab_slots;
  const auto whole = [&](const platform::PrivateFile& f) {
    return f.bytes != 0 && f.bytes <= slab_bytes && f.bytes % settings_.slot_bytes == 0;
  };
  std::map<std::uint32_t, Held> held;
  std::vector<ReadRecord> adopted;
  for (ReadRecord& r : records) {
    std::string why;
    for (const auto& [slab, id] : r.slabs) {
      const auto file = opened.find(slab);
      if (file == opened.end() || file->second.identity != id || !whole(file->second)) {
        why = std::format("{} is not the file it names", SlabName(slab));
        break;
      }
    }
    std::map<std::uint32_t, Held> mine;
    for (const auto& [list, shared] : {std::pair{&r.shared, true}, std::pair{&r.privates, false}}) {
      for (const auto& [slot, digest] : *list) {
        if (!why.empty()) {
          break;
        }
        const std::uint64_t within =
            std::uint64_t{slot % settings_.slab_slots + 1} * settings_.slot_bytes;
        const auto file = opened.find(slot / settings_.slab_slots);
        const auto other = held.find(slot);
        const auto again = mine.find(slot);
        if (file == opened.end() || within > file->second.bytes) {
          why = "a block is past its slab's end";
        } else if (other != held.end() &&
                   (!shared || !other->second.shared || other->second.digest != digest)) {
          why = "a block another entry holds otherwise";
        } else if (again != mine.end() &&
                   (!shared || !again->second.shared || again->second.digest != digest)) {
          why = "it names a block twice";
        }
        mine.emplace(slot, Held{.shared = shared, .digest = digest});
      }
    }
    if (!why.empty()) {
      note(std::format("{}: {}; its entry is not kept", r.name, why));
      std::ignore = platform::RemovePrivate(dir_, r.name.c_str());
      continue;
    }
    held.insert(mine.begin(), mine.end());
    adopted.push_back(std::move(r));
  }
  // The slabs up to the last an adopted entry needs, in order: a slab file
  // no entry needs is used as free space if it is whole slots, a sparse one
  // made in its place otherwise; those past it go.
  std::size_t needed = 0;
  for (const auto& [slot, h] : held) {
    needed = std::max<std::size_t>(needed, (slot / settings_.slab_slots) + 1);
  }
  std::vector<bool> from_file;
  for (std::size_t i = 0; i < needed; ++i) {
    if (!opened.contains(i) && slab_files.contains(i)) {
      if (auto file =
              platform::OpenPrivateFile(dir_, SlabName(i).c_str(), {.write = true, .direct = true});
          file) {
        opened.emplace(i, *file);
      }
    }
    if (const auto file = opened.find(i); file != opened.end()) {
      const platform::PrivateFile f = file->second;
      opened.erase(file);
      if (whole(f)) {
        slabs_.push_back({.name = SlabName(i), .fd = f.fd, .identity = f.identity});
        from_file.push_back(true);
        const auto first = static_cast<std::uint32_t>(slots_.size());
        slots_.resize(slots_.size() + settings_.slab_slots);
        // Only the slots its file holds within this start's S_spill (it
        // may have shrunk since: those past it are never used, and what
        // they hold goes, D-014; no adopted block is there).
        const std::uint64_t within =
            std::min<std::uint64_t>(f.bytes / settings_.slot_bytes, capacity_slots_ - first);
        for (std::uint64_t slot = within; slot < settings_.slab_slots; ++slot) {
          slots_[first + slot].state = SlotState::kAbsent;
        }
        if (within * settings_.slot_bytes < f.bytes &&
            !platform::DiscardFileRange(f.fd, within * settings_.slot_bytes,
                                        f.bytes - (within * settings_.slot_bytes))) {
          ++punch_failures_;
        }
        continue;
      }
      (void)::close(f.fd);  // no adopted block is in it (whole() held for those)
    }
    from_file.push_back(false);
    if (auto added = AddSlab(/*allocate=*/false); !added) {
      // Never used: its slots absent (it numbers the slabs after it).
      slabs_.push_back({.name = SlabName(i), .fd = -1, .identity = {}});
      slots_.resize(slots_.size() + settings_.slab_slots);
      for (std::size_t slot = slots_.size() - settings_.slab_slots; slot < slots_.size(); ++slot) {
        slots_[slot].state = SlotState::kAbsent;
      }
    }
  }
  for (auto& [slab, file] : opened) {
    (void)::close(file.fd);
  }
  for (const std::size_t slab : slab_files) {
    if (slab >= needed) {
      std::ignore = platform::RemovePrivate(dir_, SlabName(slab).c_str());
    }
  }
  // The adopted entries' blocks.
  for (const auto& [slot, h] : held) {
    Slot& s = slots_[slot];
    s.state = SlotState::kPublished;
    s.shared = h.shared;
    s.digest = h.digest;
    s.serial = next_serial_++;
    s.allocated = true;
    ++used_;
  }
  for (ReadRecord& r : adopted) {
    const EntryId id = next_entry_++;
    Entry e;
    e.info = std::move(r.info);
    e.record = std::move(r.name);
    e.recorded_used_ms = e.info.used_unix_ms;
    for (const auto& [list, slots] :
         {std::pair{&r.shared, &e.shared}, std::pair{&r.privates, &e.privates}}) {
      for (const auto& [slot, digest] : *list) {
        slots->push_back(slot);
        auto& users = slots_[slot].users;
        if (std::ranges::find(users, id) == users.end()) {
          users.push_back(id);
        }
      }
    }
    entries_.emplace(id, std::move(e));
  }
  // What free slots of the slabs found hold goes (D-014), a run of them at
  // a time (a slab made here listed its own).
  for (std::uint32_t slot = 0; slot < slots_.size();) {
    if (slots_[slot].state != SlotState::kFree || !from_file[slot / settings_.slab_slots]) {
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
  if (expired != 0) {
    note(std::format("{} spilled entries past their retention were not kept", expired));
  }
}

}  // namespace llmp::runtime::spill
