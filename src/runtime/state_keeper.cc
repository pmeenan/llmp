// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/state_keeper.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/xxh3.h"
#include "platform/direct_io.h"
#include "platform/kept_files.h"

namespace llmp::runtime {
namespace {

struct FreeAligned {
  void operator()(std::byte* p) const { std::free(p); }  // NOLINT(cppcoreguidelines-no-malloc)
};

std::string Errno(int error) { return std::system_category().message(error); }

kept::FileId IdOf(const platform::FileIdentity& id) {
  return {.device = id.device, .inode = id.inode, .generation = id.generation};
}

}  // namespace

std::vector<std::optional<kept::Digest>> HashPlaces(int fd, std::span<const kept::Place> places,
                                                    std::size_t threads,
                                                    std::atomic<std::uint64_t>* hashed,
                                                    const std::function<bool()>& go_on,
                                                    bool background) {
  std::vector<std::optional<kept::Digest>> digests(places.size());
  std::atomic<std::size_t> next{0};
  std::atomic<bool> stopped{false};
  const auto work = [&](bool helper) {
    if (background && helper) {
      (void)platform::LowerThreadPriority();
    }
    // NOLINTNEXTLINE(cppcoreguidelines-no-malloc)
    std::unique_ptr<std::byte, FreeAligned> buffer(static_cast<std::byte*>(
        std::aligned_alloc(platform::kDirectIoAlignment, kept::kExtentBytes)));
    if (buffer == nullptr) {
      return;
    }
    for (std::size_t i = next.fetch_add(1); i < places.size(); i = next.fetch_add(1)) {
      if (stopped.load(std::memory_order_relaxed) || (go_on && !go_on())) {
        stopped.store(true, std::memory_order_relaxed);
        return;
      }
      const kept::Place& place = places[i];
      if (place.bytes == 0 || place.bytes > kept::kExtentBytes ||
          place.bytes % platform::kDirectIoAlignment != 0 ||
          place.offset % platform::kDirectIoAlignment != 0) {
        continue;
      }
      const std::span<std::byte> bytes(buffer.get(), static_cast<std::size_t>(place.bytes));
      if (!platform::TransferDirectFile(fd, place.offset, bytes, false)) {
        continue;
      }
      digests[i] = base::Xxh3_128(bytes);
      if (hashed != nullptr) {
        hashed->fetch_add(place.bytes, std::memory_order_relaxed);
      }
    }
  };
  const std::size_t helpers = std::min(std::max<std::size_t>(threads, 1), places.size());
  std::vector<std::jthread> pool;
  for (std::size_t i = 1; i < helpers; ++i) {
    pool.emplace_back(work, true);
  }
  work(false);
  pool.clear();  // joined
  return digests;
}

std::string EmptyUnlisted(int dir, const kept::Record& record) {
  // Every file opened and found to be the one named before any is emptied:
  // a record refused for one stage's file changes none of the others.
  std::vector<int> fds;
  const auto close_all = [&fds] {
    for (const int fd : fds) (void)::close(fd);
  };
  for (const kept::StateFile& state : record.files) {
    auto file = platform::OpenPrivateFile(dir, state.name.c_str(),
                                          {.write = true, .create = false, .truncate = false});
    if (!file) {
      close_all();
      return std::format("{}: {}", state.name, Errno(file.error()));
    }
    fds.push_back(file->fd);
    if (IdOf(file->identity) != state.id || file->bytes != state.bytes) {
      close_all();
      return std::format("{} is not the file its record was made for", state.name);
    }
  }
  for (std::size_t f = 0; f < fds.size(); ++f) {
    for (const kept::Place& place : kept::UnlistedPlaces(record, f)) {
      if (auto emptied = platform::DiscardFileRange(fds[f], place.offset, place.bytes); !emptied) {
        close_all();
        return std::format("{}: emptying what its record does not list: {}", record.files[f].name,
                           Errno(emptied.error()));
      }
    }
  }
  close_all();
  return {};
}

std::string VerifyKeptFile(int dir, const std::string& name, const kept::FileId& id,
                           std::uint64_t bytes, std::span<const kept::Place> places,
                           std::span<const kept::Digest> digests) {
  if (places.size() != digests.size()) {
    return std::format("{}: its record's places and digests differ in number", name);
  }
  auto file = platform::OpenPrivateFile(
      dir, name.c_str(), {.write = false, .create = false, .truncate = false, .direct = true});
  if (!file) {
    return std::format("{}: {}", name, Errno(file.error()));
  }
  const int fd = file->fd;
  const bool same = IdOf(file->identity) == id && file->bytes == bytes;
  const auto hashed = same ? HashPlaces(fd, places, 8) : std::vector<std::optional<kept::Digest>>{};
  (void)::close(fd);
  if (!same) {
    return std::format("{} is not the file its record was made for", name);
  }
  for (std::size_t i = 0; i < hashed.size(); ++i) {
    const auto& digest = hashed[i];
    if (!digest || *digest != digests[i]) {
      return std::format("{} does not hold what its record says (its digests differ)", name);
    }
  }
  return {};
}

std::string VerifyKeptState(int dir, const kept::Record& record) {
  for (const kept::Extent& extent : record.extents) {
    if (kept::ExtentPlace(record, extent).file >= record.files.size()) {
      return "an extent lies in no file its record names";
    }
  }
  for (std::size_t f = 0; f < record.files.size(); ++f) {
    std::vector<kept::Place> places;
    std::vector<kept::Digest> digests;
    for (const kept::Extent& extent : record.extents) {
      const kept::ExtentAt at = kept::ExtentPlace(record, extent);
      if (at.file != f) {
        continue;
      }
      places.push_back({.offset = at.offset, .bytes = kept::kExtentBytes});
      digests.push_back(extent.digest);
    }
    const kept::StateFile& file = record.files[f];
    if (std::string why = VerifyKeptFile(dir, file.name, file.id, file.bytes, places, digests);
        !why.empty()) {
      return why;
    }
  }
  return {};
}

StateKeeper::StateKeeper(std::size_t threads, Log log)
    : threads_(std::max<std::size_t>(threads, 1)),
      log_(std::move(log)),
      worker_([this](const std::stop_token& stop) { Work(stop); }) {}

StateKeeper::~StateKeeper() {
  {
    const std::scoped_lock lock(mutex_);
    // A stop-aware wait still returns true with stop requested when its
    // predicate is true. Remove queued records explicitly: only the one
    // the worker already owns may finish during destruction.
    queue_.clear();
  }
  worker_.request_stop();
  ready_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  for (const int fd : models_) {
    (void)::close(fd);
  }
}

void StateKeeper::Say(std::string_view line) const {
  if (log_) {
    log_(line);
  }
}

std::size_t StateKeeper::AddModel(int directory) {
  const std::scoped_lock lock(mutex_);
  models_.push_back(directory);
  return models_.size() - 1;
}

void StateKeeper::Invalidate(std::size_t model, std::uint32_t slot) {
  bool remove = false;
  {
    const std::scoped_lock lock(mutex_);
    SlotState& state = slots_[{model, slot}];
    ++state.sequence;
    invalidations_.fetch_add(1, std::memory_order_release);
    // The worker may be yielding to prompt or swap work for a long time.
    // Drop stale token/checkpoint copies now instead of retaining them
    // until it catches up; the one it already owns still checks its
    // sequence.
    stats_.stale += std::erase_if(
        queue_, [&](const Job& job) { return job.model == model && job.record.slot == slot; });
    if (queue_.empty() && !busy_) {
      idle_.notify_all();
    }
    // A record on disk, or one the worker is renaming into place now (it
    // removes that one again itself once it sees this Invalidate).
    remove = state.kept || state.committing;
    state.kept = false;
  }
  if (!remove) {
    return;
  }
  // Removed off the lock: a drive that holds the removal holds neither the
  // worker nor a drain (the last resort's, which has a deadline). Only the
  // driver calls Invalidate and Keep, so no record of a later Keep can be
  // put in place before this returns.
  const std::string name = kept::RecordFileName(slot);
  if (auto removed = platform::RemovePrivate(models_.at(model), name.c_str()); !removed) {
    {
      // A record that cannot be removed would describe a file about to
      // change: tried again at the next Invalidate (the next start refuses
      // it if its digests no longer match, as they then will not).
      const std::scoped_lock lock(mutex_);
      slots_[{model, slot}].kept = true;
    }
    Say(std::format("a kept conversation's record {} could not be removed: {}", name,
                    Errno(removed.error())));
  }
}

void StateKeeper::Keep(std::size_t model, kept::Record record, MemoryCharge tokens) {
  {
    const std::scoped_lock lock(mutex_);
    const SlotState& state = slots_[{model, record.slot}];
    // Only the latest record for a slot is useful. In particular, repeated
    // spills must not accumulate whole conversation copies while hashing
    // is quiet or slower than the driver.
    stats_.stale += std::erase_if(queue_, [&](const Job& job) {
      return job.model == model && job.record.slot == record.slot;
    });
    queue_.emplace_back(model, state.sequence, std::move(record), std::move(tokens));
  }
  ready_.notify_one();
}

void StateKeeper::Adopted(std::size_t model, const kept::Record& record) {
  const std::scoped_lock lock(mutex_);
  slots_[{model, record.slot}].kept = true;
  for (const kept::Checkpoint& c : record.checkpoints) {
    checkpoint_digests_[{model, c.file}] = {c.id, c.digests};
  }
}

bool StateKeeper::Kept(std::size_t model, std::uint32_t slot) const {
  const std::scoped_lock lock(mutex_);
  const auto found = slots_.find({model, slot});
  return found != slots_.end() && found->second.kept;
}

bool StateKeeper::Drain(Clock::time_point deadline) {
  draining_.store(true, std::memory_order_release);
  // The lock with the deadline too: nothing waits on a drive under it, but
  // the last resort's drain must end at its deadline regardless.
  std::unique_lock lock(mutex_, std::defer_lock);
  if (!lock.try_lock_until(deadline)) {
    return false;
  }
  return idle_.wait_until(lock, deadline, [this] { return queue_.empty() && !busy_; });
}

void StateKeeper::Unquiet() {
  const auto until = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         (Clock::now() + kLinger).time_since_epoch())
                         .count();
  quiet_until_ns_.store(until, std::memory_order_release);
  quiet_.fetch_sub(1, std::memory_order_acq_rel);
}

bool StateKeeper::GoOn(const Job& job, std::uint64_t seen, const std::stop_token& stop) {
  for (;;) {
    if (invalidations_.load(std::memory_order_acquire) != seen) {
      const std::scoped_lock lock(mutex_);
      const auto found = slots_.find({job.model, job.record.slot});
      if (found != slots_.end() && found->second.sequence != job.sequence) {
        return false;  // stale: its file may change; stop reading it now
      }
    }
    const auto now =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
            .count();
    // The node's requests count as a Quiet, with its linger once they end.
    const bool busy = node_busy_ && node_busy_();
    if (busy) {
      was_busy_.store(true, std::memory_order_relaxed);
    } else if (was_busy_.exchange(false, std::memory_order_relaxed)) {
      quiet_until_ns_.store(
          std::max(quiet_until_ns_.load(std::memory_order_acquire),
                   static_cast<std::int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 (Clock::now() + kLinger).time_since_epoch())
                                                 .count())),
          std::memory_order_release);
    }
    const bool quiet = busy || quiet_.load(std::memory_order_acquire) > 0 ||
                       now < quiet_until_ns_.load(std::memory_order_acquire);
    // Stopping finishes the record being made, unyielding: one cut short
    // would leave its slot's files (or its checkpoints') unlisted, and the
    // next start removes what no record lists.
    if (!quiet || draining_.load(std::memory_order_acquire) || stop.stop_requested()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

StateKeeper::Stats StateKeeper::stats() const {
  const std::scoped_lock lock(mutex_);
  Stats stats = stats_;
  stats.hashed_bytes = hashed_.load(std::memory_order_relaxed);
  return stats;
}

std::size_t StateKeeper::pending() const {
  const std::scoped_lock lock(mutex_);
  return queue_.size() + (busy_ ? 1 : 0);
}

bool StateKeeper::Hash(Job& job, std::uint64_t seen, const std::stop_token& stop, std::string& why,
                       bool& stale) {
  kept::Record& r = job.record;
  const int dir = models_.at(job.model);
  const auto started = Clock::now();
  const std::function<bool()> go_on = [&]() { return GoOn(job, seen, stop); };
  stale = false;
  // Each spill file (version 2: one a stage), and the extents it holds.
  for (std::size_t f = 0; f < r.files.size(); ++f) {
    const kept::StateFile& state = r.files[f];
    auto file = platform::OpenPrivateFile(
        dir, state.name.c_str(),
        {.write = false, .create = false, .truncate = false, .direct = true});
    if (!file) {
      why = std::format("{}: {}", state.name, Errno(file.error()));
      return false;
    }
    const int fd = file->fd;
    const auto close = [fd] { (void)::close(fd); };
    if (IdOf(file->identity) != state.id || file->bytes != state.bytes) {
      close();
      why = std::format("{} is not the file the record was made for", state.name);
      return false;
    }
    // What the writes put there reaches the device before a record says so.
    if (auto synced = platform::SyncFileData(fd); !synced) {
      close();
      why = std::format("{}: {}", state.name, Errno(synced.error()));
      return false;
    }
    std::vector<kept::Place> places;
    std::vector<std::size_t> of;  // each place's extent
    for (std::size_t i = 0; i < r.extents.size(); ++i) {
      const kept::ExtentAt at = kept::ExtentPlace(r, r.extents[i]);
      if (at.file != f) {
        continue;
      }
      places.push_back({.offset = at.offset, .bytes = kept::kExtentBytes});
      of.push_back(i);
    }
    const auto digests = HashPlaces(fd, places, threads_, &hashed_, go_on, true);
    close();
    for (std::size_t i = 0; i < digests.size(); ++i) {
      const std::optional<kept::Digest>& digest = digests[i];
      if (!digest.has_value()) {
        if (!go_on()) {
          stale = true;  // stopped: invalidated
          return false;
        }
        why = std::format("{} could not be read whole", state.name);
        return false;
      }
      r.extents[of[i]].digest = *digest;
    }
  }
  // Each checkpoint once: its pages never change after its capture.
  std::vector<kept::Checkpoint> checkpoints;
  for (kept::Checkpoint& c : r.checkpoints) {
    {
      const std::scoped_lock lock(mutex_);
      const auto known = checkpoint_digests_.find({job.model, c.file});
      if (known != checkpoint_digests_.end() && known->second.first == c.id &&
          known->second.second.size() == c.ranges.size()) {
        c.digests = known->second.second;
        checkpoints.push_back(std::move(c));
        continue;
      }
    }
    auto file = platform::OpenPrivateFile(
        dir, c.file.c_str(), {.write = false, .create = false, .truncate = false, .direct = true});
    if (!file) {
      continue;  // dropped since (its turn rolled back past it): kept without it
    }
    const int fd = file->fd;
    if (IdOf(file->identity) != c.id || file->bytes != c.file_bytes ||
        !platform::SyncFileData(fd)) {
      (void)::close(fd);
      continue;
    }
    const std::vector<kept::Place> places = kept::CheckpointPlaces(c);
    const bool inline_digests =
        c.digests.size() == places.size() &&
        std::ranges::any_of(c.digests, [](const kept::Digest& d) { return d != kept::Digest{}; });
    if (inline_digests) {
      (void)::close(fd);
      {
        const std::scoped_lock lock(mutex_);
        checkpoint_digests_[{job.model, c.file}] = {c.id, c.digests};
      }
      checkpoints.push_back(std::move(c));
      continue;
    }
    const auto digests = HashPlaces(fd, places, threads_, &hashed_, go_on, true);
    (void)::close(fd);
    c.digests.clear();
    for (const std::optional<kept::Digest>& digest : digests) {
      if (!digest.has_value()) {
        break;
      }
      c.digests.push_back(*digest);
    }
    if (c.digests.size() != digests.size()) {
      if (!go_on()) {
        stale = true;  // stopped: invalidated
        return false;
      }
      continue;  // a page could not be read whole: kept without it
    }
    {
      const std::scoped_lock lock(mutex_);
      checkpoint_digests_[{job.model, c.file}] = {c.id, c.digests};
    }
    checkpoints.push_back(std::move(c));
  }
  r.checkpoints = std::move(checkpoints);
  {
    const std::scoped_lock lock(mutex_);
    stats_.hash_seconds += std::chrono::duration<double>(Clock::now() - started).count();
  }
  return true;
}

void StateKeeper::Work(const std::stop_token& stop) {
  // Background work: the model's reads and the driver's cores come first.
  (void)platform::LowerThreadPriority();
  for (;;) {
    Job job;
    // The Invalidates so far, read with the job's sequence check (both
    // under the lock, as Invalidate changes them): one after the check is
    // seen by the hashing, which then stops at its next place.
    std::uint64_t seen = 0;
    {
      std::unique_lock lock(mutex_);
      if (!ready_.wait(lock, stop, [this] { return !queue_.empty(); })) {
        return;  // stopping
      }
      job = std::move(queue_.front());
      queue_.pop_front();
      if (slots_[{job.model, job.record.slot}].sequence != job.sequence) {
        ++stats_.stale;
        if (queue_.empty()) {
          idle_.notify_all();
        }
        continue;
      }
      seen = invalidations_.load(std::memory_order_acquire);
      busy_ = true;
    }
    std::string why;
    bool stale = false;
    const bool hashed = Hash(job, seen, stop, why, stale);
    const int dir = models_.at(job.model);
    const std::string name = kept::RecordFileName(job.record.slot);
    // The record written and synced beside its name off the lock: a sync
    // can wait long on a busy disk, and the driver's Invalidate (a turn
    // restoring the slot) takes the lock.
    std::optional<int> unwritten;
    std::optional<platform::PrivateReplacement> prepared;  // the temporary file written
    if (hashed && !stale) {
      if (auto written =
              platform::WritePrivateReplacement(dir, name.c_str(), kept::Encode(job.record));
          written) {
        prepared = std::move(*written);
      } else {
        unwritten = written.error();
      }
    }
    // Whether the record goes in place, decided under the lock; the rename
    // itself, the removals and the log lines off it (a drive that holds
    // one holds neither the driver's Invalidate nor a drain).
    std::string line;
    bool commit = false;
    {
      const std::scoped_lock lock(mutex_);
      SlotState& state = slots_[{job.model, job.record.slot}];
      if (stale || state.sequence != job.sequence) {
        ++stats_.stale;
      } else if (!hashed) {
        ++stats_.failed;
        line = std::format("a kept conversation's record was not written: {}", why);
      } else if (!prepared) {
        ++stats_.failed;
        line = std::format("a kept conversation's record {} was not written: {}", name,
                           Errno(unwritten.value_or(EIO)));
      } else {
        // An Invalidate from here on removes the record (state.kept or
        // this), and this worker removes it again if one came meanwhile.
        state.committing = true;
        commit = true;
      }
    }
    bool committed = false;
    bool undo = false;
    if (commit) {
      const auto renamed = platform::CommitPrivateReplacement(dir, name.c_str(), *prepared);
      const std::scoped_lock lock(mutex_);
      SlotState& state = slots_[{job.model, job.record.slot}];
      state.committing = false;
      if (!renamed) {
        // Nothing moved (a rename is atomic, and never of a temporary file
        // other than the one written, which every failure but another
        // writer's file in its place removed): whatever stood there stands.
        ++stats_.failed;
        line = std::format("a kept conversation's record {} was not written: {}", name,
                           Errno(renamed.error()));
      } else if (state.sequence != job.sequence) {
        // An Invalidate came while it was renamed: its removal may have
        // come first, so the record goes again here (before any later
        // record of this slot, which only this worker writes).
        ++stats_.stale;
        undo = true;
      } else {
        committed = true;
        state.kept = true;
        ++stats_.written;
        // The slot's checkpoints the record does not name are gone.
        const std::string prefix = std::format("slot-{}.turn-", job.record.slot);
        std::erase_if(checkpoint_digests_, [&](const auto& entry) {
          return entry.first.first == job.model && entry.first.second.starts_with(prefix) &&
                 std::ranges::none_of(job.record.checkpoints, [&](const kept::Checkpoint& c) {
                   return c.file == entry.first.second;
                 });
        });
      }
    }
    if (!line.empty()) {
      Say(line);
    }
    if (prepared && !commit) {
      // Gone stale meanwhile: no temporary file of this write stays;
      // another's in its place is left to it.
      platform::AbandonPrivateReplacement(dir, name.c_str(), *prepared);
    }
    if (undo) {
      if (auto removed = platform::RemovePrivate(dir, name.c_str()); !removed) {
        {
          const std::scoped_lock lock(mutex_);
          slots_[{job.model, job.record.slot}].kept = true;  // the next Invalidate tries again
        }
        Say(std::format("a kept conversation's record {} could not be removed: {}", name,
                        Errno(removed.error())));
      }
    }
    if (committed) {
      // The rename made durable, off the lock. An Invalidate racing it
      // (between the rename and this sync, or during it) has removed the
      // record (it saw it kept, or being renamed); a crash before either reaches
      // the device can leave the record in place, describing a file a
      // later turn may have written since. That is the case of any
      // removal not yet on disk: the next start refuses the record if its
      // extents no longer match, and adopting it empties every extent it
      // does not list (D-105).
      if (auto synced = platform::SyncDirectory(dir); !synced) {
        Say(
            std::format("a kept conversation's record {} may not survive a crash: syncing its "
                        "directory: {}",
                        name, Errno(synced.error())));
      }
    }
    {
      const std::scoped_lock lock(mutex_);
      busy_ = false;
    }
    idle_.notify_all();
  }
}

}  // namespace llmp::runtime
