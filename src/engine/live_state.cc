// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/live_state.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <format>
#include <limits>
#include <system_error>
#include <utility>

#include "engine/plan_account.h"
#include "engine/runner_memory.h"
#include "engine/support.h"
#include "kernels/paging/paging.h"
#include "platform/direct_io.h"
#include "providers/device_runtime.h"
#include "scheduler/commands.h"

namespace llmp::engine {

namespace {

namespace paging = llmp::kernels::paging;
namespace sc = llmp::scheduler;
using base::Bytes;
using catalog::ExtentId;
using support::Error;
using support::Pointer;
using support::Round;

constexpr std::uint64_t kExtent = kPagedExtent;

bool SameZeroSource(const sc::PageSource* actual, const sc::PageSource& initial) {
  return actual != nullptr && initial.zero && !initial.write_back && actual->zero &&
         !actual->write_back && actual->landed && actual->piece_count == 0 && actual->backing &&
         sc::SamePlace(*actual, initial) && actual->read.fd == initial.read.fd &&
         actual->read.offset == initial.read.offset && actual->read.memory == initial.read.memory &&
         actual->read.length == initial.read.length;
}

}  // namespace

struct LiveState::Preparation {
  PagedNode* node = nullptr;
  sc::ProgramDone done, drain_done;
  sc::AcquireReport report;
  catalog::Closure closure;
  std::vector<std::pair<std::size_t, std::size_t>> fresh;
  std::vector<ExtentId> ids;
  std::uint64_t request = 0, drain_request = 0, allowance = 0;
  bool acquisition_counted = false, cancellation_requested = false;
};

LiveState::LiveState(std::string model) : model_(std::move(model)) {}

LiveState::~LiveState() {
  // A destructor is not a completion proof. The driver or node teardown must
  // drain first, while the complete state/source owner still exists.
  base::Check(!preparation_, "destroying live state with preparation in flight");
}

std::expected<bool, std::string> LiveState::Prepare(PagedNode& node,
                                                    std::span<const Range> ranges) {
  ++preparation_stats_.attempted;
  if (preparation_ || node.job_active_ || node.torn_down_ || !node.threaded() || quarantined_)
    return Error("state preparation requires an idle healthy driver and no pending ticket");
  // Validate/count without allocating. Duplicate ranges may overestimate the
  // descriptor allowance; this is optional headroom, never forced/reclaimed.
  std::uint64_t count = 0;
  for (const auto& range : ranges) {
    if (range.region >= regions_.size()) return Error("a prepared range names no region");
    const auto& r = regions_[range.region];
    if (range.offset > r.bytes || range.bytes > r.bytes - range.offset)
      return Error("a prepared range is outside its layout");
    if (!r.growing) return Error("preparation requires growing regions");
    if (range.bytes == 0) continue;
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (auto i = first; i <= last; ++i) {
      if (r.used[i] || r.kept[i]) continue;
      // An adopted restart file is authoritative even for currently unpublished
      // ranges. Never turn it into a zero source or disposable prepared page.
      if (i >= r.sources.size() || !r.sources[i].zero || r.sources[i].write_back) {
        ++preparation_stats_.refused;
        return false;
      }
      if (count == UINT64_MAX) return Error("state preparation descriptor count overflow");
      ++count;
    }
  }
  if (count == 0) return false;
  // Covers the stable ticket/two Done records, fresh indices/IDs, both closure
  // copies and the AcquireProgram/materialization planner's transient vectors.
  // A drain borrows these IDs; its fixed program fits the 4096-byte envelope.
  // No-victim planning allocates no global victim list. Actual page
  // backing remains separately charged by the scheduler under B.
  constexpr std::uint64_t kDescriptorBytes = 256;
  constexpr std::uint64_t kTicketBytes = 4096;
  if (count > SIZE_MAX || count > (UINT64_MAX - kTicketBytes) / kDescriptorBytes)
    return Error("state preparation descriptor allowance overflow");
  const auto allowance = kTicketBytes + (count * kDescriptorBytes);
  if (!node.TryChargeHost(allowance)) {
    ++preparation_stats_.refused;
    return false;
  }
  auto pending = std::make_unique<Preparation>();
  pending->node = &node;
  pending->allowance = allowance;
  pending->fresh.reserve(static_cast<std::size_t>(count));
  for (const auto& range : ranges) {
    if (range.bytes == 0) continue;
    const auto& r = regions_[range.region];
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (auto i = first; i <= last; ++i)
      if (!r.used[i] && !r.kept[i]) pending->fresh.emplace_back(range.region, i);
  }
  std::ranges::sort(pending->fresh);
  const auto duplicate = std::ranges::unique(pending->fresh);
  pending->fresh.erase(duplicate.begin(), duplicate.end());
  bool eligible = true;
  auto checked = node.Call(
      [&]() -> Status {
        // Whole-source/identity validation precedes any optional page-in. Only
        // nonresident fresh state is selected; another owner or in-flight use
        // cannot become a preparation side effect.
        auto& ids = pending->ids;
        ids.reserve(pending->fresh.size());
        for (const auto& [ri, i] : pending->fresh) {
          const auto& r = regions_[ri];
          const auto id = r.mapped.extents[i];
          const auto view = node.catalog().Describe(id);
          const auto* source = node.scheduler().SourceOf(id);
          const auto& original = r.sources[i];
          if (!view || view->descriptor.domain != node.domain() ||
              view->descriptor.memory_class != catalog::MemoryClass::kLiveState ||
              view->descriptor.recovery != catalog::Recovery::kPreserve ||
              view->descriptor.size != Bytes(kExtent) || view->discarded || view->preserved ||
              view->state != catalog::ExtentState::kNonresident || view->leases != 0 ||
              view->registrations != 0 || !SameZeroSource(source, original)) {
            eligible = false;
            return {};
          }
          ids.push_back(id);
        }
        auto closure = node.catalog().ClosureOfExtents(ids);
        if (!closure) return Error("forming the state preparation closure");
        pending->closure = std::move(*closure);
        const auto plan = memory::PlanMaterialization(node.catalog(), node.domain(), node.budget(),
                                                      pending->closure, {}, false);
        eligible = plan.feasible && plan.shortfall.value() == 0;
        return {};
      },
      "checking optional state preparation");
  if (!checked || !eligible) {
    pending.reset();  // destroy all descriptors before returning their charge
    node.UnchargeHost(allowance);
    ++preparation_stats_.refused;
    return checked ? std::expected<bool, std::string>{false} : Error(checked.error());
  }
  preparation_ = std::move(pending);
  next_preparing_ = node.preparing_state_;
  node.preparing_state_ = this;
  preparation_->request = node.Submit(
      std::make_unique<sc::AcquireProgram>(preparation_->done, preparation_->closure, node.domain(),
                                           preparation_->report, std::vector<ExtentId>{}, false));
  ++preparation_stats_.submitted;
  return true;
}

LiveState::Status LiveState::FinishPreparation(bool cancel) {
  if (!preparation_) return {};
  auto& pending = *preparation_;
  auto& node = *pending.node;
  if (node.job_active_) return Error("state preparation settles only after the current Job");
  if (cancel && !pending.cancellation_requested) {
    if (!pending.done.gone.load()) node.Cancel(pending.request);
    pending.cancellation_requested = true;
    ++preparation_stats_.cancel_requested;
  }
  const auto acquired = node.Await(pending.done, "optional state preparation", pending.request);
  if (!pending.acquisition_counted) {
    if (!acquired) ++preparation_stats_.failed;
    pending.acquisition_counted = true;
  }
  // Acquire gone proves destruction of that program, not retirement of the
  // independent page-ins it withdrew from. A scoped waiter joins those loads
  // without starting absent pages. Keep the complete owner/charge/link until
  // the program is gone AND each scoped load has a positive no-access proof.
  bool retired = false;
  const auto check_retired = [&]() -> Status {
    return node.Call(
        [&]() -> Status {
          const auto result = node.scheduler().PageInsRetired(pending.ids);
          if (!result) return Error("prepared page-in retirement is unproven");
          retired = *result;
          return {};
        },
        "checking prepared page-in retirement");
  };
  auto proof = check_retired();
  if (proof && !retired) {
    if (pending.drain_request == 0 || pending.drain_done.gone.load()) {
      pending.drain_done.outcome.store(-1);
      pending.drain_done.retired.store(false);
      pending.drain_done.error.store(-1);
      pending.drain_done.gone.store(false);
      pending.drain_request =
          node.Submit(std::make_unique<sc::DrainPageInsProgram>(pending.drain_done, pending.ids));
    }
    const auto drained =
        node.Await(pending.drain_done, "prepared page-in drain", pending.drain_request);
    if (!drained) {
      Quarantine();
      return Error(drained.error());  // cancellation is not a retirement proof
    }
    proof = check_retired();
  }
  if (!proof || !retired) {
    Quarantine();
    return Error(proof ? "prepared page-ins have not retired" : proof.error());
  }
  for (const auto& [ri, i] : pending.fresh) regions_[ri].kept[i] = 2;
  auto collected = node.Call(
      [&]() -> Status {
        bool invalid = false;
        for (const auto& [ri, i] : pending.fresh) {
          const auto& r = regions_[ri];
          const auto id = r.mapped.extents[i];
          const auto expected = std::ranges::lower_bound(pending.closure.extents, id, {},
                                                         [](const auto& e) { return e.first; });
          const auto view = node.catalog().Describe(id);
          const auto* source = node.scheduler().SourceOf(id);
          if (expected == pending.closure.extents.end() || expected->first != id || !view ||
              view->content_generation != expected->second || view->discarded ||
              !SameZeroSource(source, r.sources[i])) {
            invalid = true;
            continue;  // changed authority: retain, never discard its contents here
          }
          if (view->state == catalog::ExtentState::kNonresident) continue;
          if (view->state != catalog::ExtentState::kResident ||
              (!view->discarded && !node.catalog().InvalidateContents(id))) {
            invalid = true;
            continue;
          }
          ++preparation_stats_.completed_extents;
        }
        return invalid ? Error("state preparation completion is uncertain; state quarantined")
                       : Status{};
      },
      "collecting unpublished prepared state");
  if (!collected) Quarantine();
  // Unlink only after all operations retired and partial backing is owned by
  // kept_extents(), including any uncertain extent that must survive teardown.
  auto** link = &node.preparing_state_;
  while (*link != this) link = &(*link)->next_preparing_;
  *link = next_preparing_;
  next_preparing_ = nullptr;
  const auto allowance = pending.allowance;
  preparation_.reset();
  node.UnchargeHost(allowance);
  return collected;
}

// ------------------------------------------------------------------ regions

LiveState::Status LiveState::Add(PagedNode& node, std::string name, std::uint64_t bytes,
                                 int owner) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  Region& region = regions_.emplace_back();
  region.bytes = bytes;
  auto mapped =
      node.MapResident(region.mapped, std::move(name), bytes, providers::BackingKind::kDevice,
                       catalog::MemoryClass::kLiveState, catalog::Recovery::kPreserve, owner);
  region.used.assign(region.mapped.extents.size(), 1);
  SizeTables(region);
  return mapped;
}

LiveState::Status LiveState::AddGrowing(PagedNode& node, std::string name, std::uint64_t bytes,
                                        int owner) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  Region& region = regions_.emplace_back();
  region.bytes = bytes;
  auto reserved = node.ReserveState(region.mapped, std::move(name), bytes, owner);
  region.growing = true;
  region.used.assign(region.mapped.extents.size(), 0);
  SizeTables(region);
  return reserved;
}

std::uint64_t LiveState::base(std::size_t region) const {
  return region < regions_.size() ? regions_[region].mapped.base : 0;
}

std::uint64_t LiveState::bytes(std::size_t region) const {
  return region < regions_.size() ? regions_[region].bytes : 0;
}

std::uint64_t LiveState::total_bytes() const {
  std::uint64_t total = 0;
  for (const Region& r : regions_) {
    total += r.bytes;
  }
  return total;
}

std::vector<ExtentId> LiveState::extents() const {
  std::vector<ExtentId> all;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      if (r.used[i] != 0) {
        all.push_back(Holding(r, i));
      }
    }
  }
  return all;
}

void LiveState::SplitExtents(std::span<const Range> changed, std::vector<ExtentId>& written,
                             std::vector<ExtentId>& unchanged) const {
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      // Another branch's block is not this state's to write back (Unshare).
      if (r.used[i] == 0 || r.aliases[i].block.valid()) {
        continue;
      }
      const std::uint64_t begin = i * kExtent;
      const std::uint64_t end = begin + kExtent;
      const bool touched = std::ranges::any_of(changed, [&](const Range& c) {
        return c.region == ri && c.bytes != 0 && c.offset < end && begin < c.offset + c.bytes;
      });
      (touched ? written : unchanged).push_back(r.mapped.extents[i]);
    }
  }
}

std::uint64_t LiveState::spill_file_bytes() const {
  struct stat st{};
  if (spill_fd_ < 0 || ::fstat(spill_fd_, &st) != 0 || st.st_blocks <= 0) return 0;
  return static_cast<std::uint64_t>(st.st_blocks) * 512U;
}

LiveState::Status LiveState::ReleaseSpillFile(PagedNode& node) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  if (spill_fd_ < 0) return {};
  std::uint64_t file_bytes = 0;
  for (const Region& r : regions_) file_bytes += r.mapped.bytes;
  // Its own extents: a block mapped from another branch saves nothing here.
  std::vector<ExtentId> used;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.used.size(); ++i) {
      if (r.used[i] != 0 && !r.aliases[i].block.valid()) used.push_back(r.mapped.extents[i]);
    }
  }
  // On the scheduler's thread, where every eviction begins: none can start
  // writing the file back between the check and the truncation.
  return node.Call(
      [&]() -> Status {
        for (const ExtentId id : used) {
          const auto view = node.catalog().Describe(id);
          if (!view || view->state != catalog::ExtentState::kResident) {
            return Error("a state its spill file may hold is not resident");
          }
        }
        // The file no longer holds what a write-back saved: no eviction may
        // trust it (EvictOptions::unchanged), whatever its owner says.
        for (const ExtentId id : used) {
          if (!node.catalog().ForgetSaved(id)) {
            return Error("forgetting what a resident state's spill file saved");
          }
        }
        if (::ftruncate(spill_fd_, 0) != 0 ||
            ::ftruncate(spill_fd_, static_cast<off_t>(file_bytes)) != 0) {
          return Error("releasing a resident state's spill file");
        }
        return {};
      },
      "releasing a resident state's spill file");
}

std::vector<ExtentId> LiveState::kept_extents() const {
  std::vector<ExtentId> all;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      if (r.kept[i] != 0) {
        all.push_back(r.mapped.extents[i]);
      }
    }
  }
  return all;
}

std::expected<void, std::string> LiveState::CheckInvariants() const {
  // No allocation unless something disagrees: SetPositions runs this after a
  // step's publication, where the step path promises none
  // (step_transaction.cc).
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    const std::size_t extents = r.mapped.extents.size();
    const auto where = [&] {
      return std::format("{} state region {} ({})", model_, ri, r.mapped.name);
    };
    // The tables are sized once, with the region; this guards the loop's
    // indexing rather than claiming anything that could drift.
    if (r.used.size() != extents || r.kept.size() != extents || r.aliases.size() != extents ||
        r.shared.size() != extents || r.detached.size() != extents) {
      return std::unexpected(
          std::format("KV state invariant: {} has {} extents but {} used flags and {} kept flags",
                      where(), extents, r.used.size(), r.kept.size()));
    }
    for (std::size_t i = 0; i < extents; ++i) {
      if (r.used[i] != 0 && r.kept[i] != 0) {
        return std::unexpected(
            std::format("KV state invariant: {} extent {} ({}) is both used and kept", where(), i,
                        r.mapped.extents[i].ToString()));
      }
      // A block mapped here is used; a detached own extent is neither used
      // nor kept, nor mapped over (D-146).
      if ((r.aliases[i].block.valid() && (r.used[i] == 0 || r.detached[i] != 0)) ||
          (r.detached[i] != 0 && (r.used[i] != 0 || r.kept[i] != 0))) {
        return std::unexpected(std::format(
            "KV state invariant: {} extent {} ({}) is {} but {}used and {}kept", where(), i,
            r.mapped.extents[i].ToString(), r.detached[i] != 0 ? "detached" : "mapped from a block",
            r.used[i] != 0 ? "" : "not ", r.kept[i] != 0 ? "" : "not "));
      }
    }
  }
  return {};
}

std::expected<void, std::string> LiveState::CheckResidency(const catalog::Catalog& catalog,
                                                           const scheduler::Scheduler& scheduler,
                                                           Residency residency) const {
  // A quarantined state is unusable until cleared: a failed job, spill or
  // registration may have left its books and the catalog apart, which is
  // what the quarantine records. Nothing is claimed about it.
  if (quarantined_) return {};
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    const auto where = [&](std::size_t i) {
      return std::format("{} state region {} ({}) extent {} ({})", model_, ri, r.mapped.name, i,
                         r.mapped.extents[i].ToString());
    };
    for (std::size_t i = 0; i < r.mapped.extents.size(); ++i) {
      const ExtentId id = r.mapped.extents[i];
      const auto view = catalog.Describe(id);
      if (!view) {
        return std::unexpected(
            std::format("KV state invariant: {} is not in the catalog", where(i)));
      }
      if (view->descriptor.memory_class != catalog::MemoryClass::kLiveState ||
          view->descriptor.recovery != catalog::Recovery::kPreserve) {
        return std::unexpected(std::format(
            "KV state invariant: {} is class {} recovery {}, not live state to preserve", where(i),
            static_cast<int>(view->descriptor.memory_class),
            static_cast<int>(view->descriptor.recovery)));
      }
      // Only the used extents hold conversation state. Kept zero pages and
      // untouched extents may be reclaimed, prefetched fresh or mid-
      // preparation at any boundary; their code tolerates each, so nothing
      // is claimed about them here.
      if (i >= r.used.size() || r.used[i] == 0) continue;
      if (r.aliases[i].block.valid()) {
        // Another branch's block mapped here (D-146): its own extent stays
        // nonresident, and the block is live state held at its place.
        if (view->state != catalog::ExtentState::kNonresident) {
          return std::unexpected(std::format(
              "KV state invariant: {} maps another branch's block but is itself in state {}",
              where(i), static_cast<int>(view->state)));
        }
        const auto block = catalog.Describe(r.aliases[i].block);
        if (!block || block->state != catalog::ExtentState::kResident || block->discarded ||
            block->places == 0 ||
            block->descriptor.memory_class != catalog::MemoryClass::kLiveState) {
          return std::unexpected(std::format(
              "KV state invariant: {} maps block {} which is not resident live state at a place",
              where(i), r.aliases[i].block.ToString()));
        }
        if (residency != Residency::kActive) {
          return std::unexpected(std::format(
              "KV state invariant: {} belongs to a spilled slot but still maps a block", where(i)));
        }
        continue;
      }
      // Its contents are never lost: resident, on their way in or out, or
      // written back whole by an eviction, and any eviction of them writes
      // them back (their place is a write-back one).
      const sc::PageSource* source = scheduler.SourceOf(id);
      if (source == nullptr || !source->write_back) {
        return std::unexpected(
            std::format("KV state invariant: {} is used but its page source {} write-back place",
                        where(i), source == nullptr ? "is missing, so it has no" : "is not a"));
      }
      if (view->discarded) {
        return std::unexpected(std::format(
            "KV state invariant: {} is used but the catalog holds its contents discarded",
            where(i)));
      }
      if (view->state == catalog::ExtentState::kNonresident && !view->preserved) {
        return std::unexpected(std::format(
            "KV state invariant: {} is used but nonresident with no preserved contents (content "
            "generation {})",
            where(i), view->content_generation));
      }
      if (residency == Residency::kActive) continue;
      // A block other branches hold stays resident through a spill, left to
      // them (LeaveShared): its leases and places are theirs.
      if (view->places != 0 || view->claims != 0) continue;
      // A spilled slot's state is out of every closure (RefreshClosures).
      if (view->leases != 0 || view->registrations != 0) {
        return std::unexpected(
            std::format("KV state invariant: {} belongs to a spilled slot but has {} leases and {} "
                        "registrations",
                        where(i), view->leases, view->registrations));
      }
      // Just spilled: every eviction completed and wrote it back.
      if (residency == Residency::kJustSpilled &&
          (view->state != catalog::ExtentState::kNonresident || !view->preserved)) {
        return std::unexpected(std::format(
            "KV state invariant: {} was just spilled but its state is {} and it is {}preserved",
            where(i), static_cast<int>(view->state), view->preserved ? "" : "not "));
      }
    }
  }
  return {};
}

std::vector<ExtentId> LiveState::reserved_extents() const {
  std::vector<ExtentId> all;
  for (const Region& r : regions_) {
    all.insert(all.end(), r.mapped.extents.begin(), r.mapped.extents.end());
  }
  return all;
}

std::vector<LiveState::Range> LiveState::used_ranges() const {
  std::vector<Range> ranges;
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    for (std::size_t i = 0; i < r.used.size(); ++i) {
      const std::uint64_t offset = i * kExtent;
      if (r.used[i] != 0 && offset < r.bytes) {
        ranges.push_back(
            {.region = ri, .offset = offset, .bytes = std::min(kExtent, r.bytes - offset)});
      }
    }
  }
  return ranges;
}

std::uint64_t LiveState::used_bytes() const {
  std::uint64_t total = 0;
  for (const Region& r : regions_) {
    for (std::size_t i = 0; i < r.used.size(); ++i) {
      const std::uint64_t offset = i * kExtent;
      if (r.used[i] != 0 && offset < r.bytes) {
        total += std::min(kExtent, r.bytes - offset);
      }
    }
  }
  return total;
}

std::expected<std::uint64_t, std::string> LiveState::UsedBytesOf(
    std::span<const Range> ranges) const {
  std::vector<std::pair<std::size_t, std::size_t>> extents;
  for (const Range& range : ranges) {
    if (range.region >= regions_.size()) {
      return Error("a used state range names no region");
    }
    const Region& r = regions_[range.region];
    if (range.offset > r.bytes || range.bytes > r.bytes - range.offset) {
      return Error("a used state range is outside its layout");
    }
    if (range.bytes == 0) {
      continue;
    }
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (std::size_t i = first; i <= last; ++i) {
      extents.emplace_back(range.region, i);
    }
  }
  std::ranges::sort(extents);
  const auto [begin, end] = std::ranges::unique(extents);
  extents.erase(begin, end);
  std::uint64_t total = 0;
  for (const auto& [ri, i] : extents) {
    const std::uint64_t offset = i * kExtent;
    total += std::min(kExtent, regions_[ri].bytes - offset);
  }
  return total;
}

LiveState::Status LiveState::CheckUsed(std::span<const Range> ranges) const {
  if (auto usable = Usable(); !usable) return usable;
  if (preparation_) return Error("prepaid state still has a preparation in flight");
  for (const auto& range : ranges) {
    if (range.region >= regions_.size()) return Error("prepaid state names no region");
    const auto& region = regions_[range.region];
    if (range.offset > region.bytes || range.bytes > region.bytes - range.offset)
      return Error("prepaid state passes its real layout");
    if (range.bytes == 0) continue;
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (auto i = first; i <= last; ++i)
      if (region.used[i] == 0) return Error("prepaid state lost initialized backing");
  }
  return {};
}

std::expected<bool, std::string> LiveState::Use(PagedNode& node, std::span<const Range> ranges,
                                                const catalog::Closure* keep, bool* over_budget) {
  if (over_budget != nullptr) {
    *over_budget = false;
  }
  if (auto finished = FinishPreparation(); !finished) return Error(finished.error());
  if (quarantined_) return Error("state growth requires clearing quarantined state");
  // Validate the complete request before making any range resident.
  std::vector<std::pair<std::size_t, std::size_t>> fresh;
  for (const Range& range : ranges) {
    if (range.region >= regions_.size()) {
      return Error("a used state range names no region");
    }
    const Region& r = regions_[range.region];
    if (range.offset > r.bytes || range.bytes > r.bytes - range.offset) {
      return Error("a used state range is outside its layout");
    }
    if (range.bytes == 0) {
      continue;
    }
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (std::size_t i = first; i <= last; ++i) {
      if (r.used[i] == 0) {
        fresh.emplace_back(range.region, i);
      }
    }
  }
  std::ranges::sort(fresh);
  const auto [begin, end] = std::ranges::unique(fresh);
  fresh.erase(begin, end);
  if (fresh.empty()) {
    return false;
  }
  // An offset whose block a clear left to other holders grows only once
  // they ended (D-146's slot recycling rule): never over their bytes.
  const auto detached = [&](const auto& f) { return regions_[f.first].detached[f.second] != 0; };
  if (std::ranges::any_of(fresh, detached)) {
    if (auto collected = CollectDetached(node); !collected) return Error(collected.error());
    if (std::ranges::any_of(fresh, detached)) {
      return Error(
          "state growth meets a block other branches still hold; the branch needs a fresh "
          "region (D-146)");
    }
  }
  InvalidatePlaces();
  zeroed_ = false;
  // Kept zeroed backing still resident is taken back as it is: nothing can
  // have written a discarded extent (no lease or registration takes one).
  // One reclaimed meanwhile grows from the zero source like any other (its
  // eviction cleared it and its source). One still being evicted would
  // leave the closure below stale and refuse this growth cleanly; the
  // driver's evictions all complete before it grows state again.
  if (std::ranges::any_of(fresh, [&](const auto& f) { return regions_[f.first].kept[f.second]; })) {
    auto took = node.Call(
        [&]() -> Status {
          for (const auto& [ri, i] : fresh) {
            Region& r = regions_[ri];
            if (r.kept[i] == 0) {
              continue;
            }
            const bool prepared = r.kept[i] == 2;
            r.kept[i] = 0;
            const ExtentId id = r.mapped.extents[i];
            const auto view = node.catalog().Describe(id);
            if (!view || view->state != catalog::ExtentState::kResident || !view->discarded ||
                !node.catalog().ReviveDiscarded(id)) {
              continue;
            }
            r.used[i] = 1;
            r.sources[i].write_back = true;
            if (auto set = node.scheduler().SetSource(id, r.sources[i]); !set) {
              return Error(std::format("a state's initialized write-back place: {}",
                                       sc::ToString(set.error())));
            }
            preparation_stats_.adopted_extents += prepared;
          }
          return {};
        },
        "taking back kept conversation state");
    if (!took) {
      Quarantine();
      return std::unexpected(took.error());
    }
    std::erase_if(fresh, [&](const auto& f) { return regions_[f.first].used[f.second] != 0; });
    if (fresh.empty()) {
      return true;
    }
  }
  std::vector<ExtentId> loading = extents();
  if (keep != nullptr) {
    for (const auto& [id, generation] : keep->extents) {
      (void)generation;
      loading.push_back(id);
    }
  }
  for (const auto& [ri, i] : fresh) {
    if (regions_[ri].sources.size() != regions_[ri].mapped.extents.size()) {
      return Error("a growing region has no registered zero source");
    }
    loading.push_back(regions_[ri].mapped.extents[i]);
  }
  catalog::Closure closure;
  auto described = node.Call(
      [&]() -> Status {
        auto of = node.catalog().ClosureOfExtents(loading);
        if (!of) {
          return Error("a growing state's closure");
        }
        closure = std::move(*of);
        return {};
      },
      "describing growing state");
  if (!described) {
    return std::unexpected(described.error());
  }
  sc::AcquireReport report;
  bool refused_for_budget = false;
  auto loaded =
      node.Acquire(closure, report, "initializing conversation state", &refused_for_budget);
  // A kPreserve extent with no write-back source cannot be reclaimed
  // here: its initial load is complete, and no job has used it yet.
  // Switch to preservation before exposing it to a model's closure.
  auto registered = node.Call(
      [&]() -> Status {
        for (const auto& [ri, i] : fresh) {
          Region& r = regions_[ri];
          const auto view = node.catalog().Describe(r.mapped.extents[i]);
          if (!view || view->state == catalog::ExtentState::kQuarantined) {
            Quarantine();
          }
          if (!view || view->state != catalog::ExtentState::kResident) {
            continue;  // a failed load may have initialized only some extents
          }
          r.used[i] = 1;  // retain completed pages for clearing and teardown
          r.sources[i].write_back = true;
          auto set = node.scheduler().SetSource(r.mapped.extents[i], r.sources[i]);
          if (!set) {
            return Error(std::format("a state's initialized write-back place: {}",
                                     sc::ToString(set.error())));
          }
        }
        return {};
      },
      "registering initialized conversation state");
  if (!registered) {
    Quarantine();
    return std::unexpected(registered.error());
  }
  if (!loaded) {
    // A clean capacity refusal precedes model dispatch. Existing state
    // remains valid; completed fresh zero pages are registered above.
    if (over_budget != nullptr) {
      *over_budget = refused_for_budget && !quarantined_;
    }
    refused_bytes_ = refused_for_budget ? fresh.size() * kExtent : 0;
    return std::unexpected(loaded.error());
  }
  return true;
}

std::uint64_t LiveState::mapped_bytes(std::size_t region) const {
  return region < regions_.size() ? regions_[region].mapped.bytes : 0;
}

std::string_view LiveState::region_name(std::size_t region) const {
  return region < regions_.size() ? std::string_view(regions_[region].mapped.name)
                                  : std::string_view();
}

LiveState::Status LiveState::RegisterSpill(PagedNode& node,
                                           const std::filesystem::path& directory) {
  return RegisterSpill(node,
                       SpillPlace{.directory = directory, .dir = -1, .name = {}, .keep = false});
}

LiveState::Status LiveState::RegisterSpill(PagedNode& node, const SpillPlace& place) {
  // A source is registered once. Refusal must not settle preparation or
  // change backing that still belongs to the original spill file.
  if (spill_fd_ >= 0) return Error("state spill source is already registered");
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  std::uint64_t file_bytes = 0;
  for (const Region& r : regions_) {
    if (r.mapped.bytes >
        static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - file_bytes) {
      return Error("the state's spill file exceeds its offset range");
    }
    file_bytes += r.mapped.bytes;
  }
  bool keep = place.keep;
  bool named = place.dir >= 0;
  if (named) {
    // A named file kept across a restart (D-105): created owner-only; one
    // adopted is used as found (a link followed), any other replaced by a
    // new empty file; its contents kept only when adopted, and then exactly
    // whole. One adopted is the very file the start checked: one put in its
    // name's place since (another file, another size, or one that cannot be
    // opened) is not used, and the name gets a new file, which the adoption
    // then refuses.
    auto opened = platform::OpenPrivateFile(
        place.dir, place.name.c_str(),
        {.write = true, .create = true, .truncate = !keep, .direct = true});
    if (keep && (!opened || (place.expect && opened->identity != *place.expect) ||
                 opened->bytes != file_bytes)) {
      if (opened) {
        (void)::close(opened->fd);
      }
      keep = false;
      opened = platform::OpenPrivateFile(
          place.dir, place.name.c_str(),
          {.write = true, .create = true, .truncate = true, .direct = true});
    }
    if (opened) {
      spill_fd_ = opened->fd;
      spill_identity_ = opened->identity;
    } else {
      std::string why = std::format("the spill file {}: {}", place.name,
                                    std::generic_category().message(opened.error()));
      if (place.directory.empty()) {
        return Error(std::move(why));
      }
      // A name that cannot be given a file (its directory no longer
      // writable since the start looked, or a name it may not replace):
      // this slot spills to an unnamed file in `directory` and keeps nothing
      // across a restart, as a model whose directory the start found
      // unwritable.
      named = false;
      spill_note_ = std::move(why);
    }
  }
  if (!named) {
    std::filesystem::create_directories(place.directory);
    const auto opened = platform::OpenUnnamedDirectFile(place.directory);
    if (!opened) {
      return Error(std::format("the spill file in {}: {}", place.directory.string(),
                               std::generic_category().message(opened.error())));
    }
    spill_fd_ = *opened;
  }
  if (::ftruncate(spill_fd_, static_cast<off_t>(file_bytes)) != 0) {
    return Error("sizing the sparse conversation spill file");
  }
  // Fresh extents are zeroed on the device only when the file is holes
  // beneath them: never for a kept file, whose adopted extents (D-105) grow
  // from what the process before wrote there, though nothing is written
  // back yet.
  const bool zero = node.zero_state() && !keep;
  if (auto registered = node.WithScheduler(
          [&]() -> Status {
            std::uint64_t slot = 0;
            for (Region& region : regions_) {
              Mapped& mapped = region.mapped;
              region.sources.clear();
              for (std::size_t i = 0; i < mapped.extents.size(); ++i, ++slot) {
                const sc::PageSource source{
                    .read = {.fd = spill_fd_,
                             .offset = slot * kExtent,
                             .memory = nullptr,
                             .length = kExtent},
                    .landed = true,
                    .destination = mapped.base + (i * kExtent),
                    .backing = sc::BackingPlace{.reservation = mapped.reservation,
                                                .offset = Bytes(i * kExtent),
                                                .size = Bytes(kExtent),
                                                .allocation_class = node.device_class()},
                    .write_back = region.used[i] != 0,
                    .zero = zero};
                auto set = node.scheduler().SetSource(mapped.extents[i], source);
                if (!set) {
                  return Error(
                      std::format("the state's write-back place: {}", sc::ToString(set.error())));
                }
                region.sources.push_back(source);
              }
              mapped.backings.clear();  // the VMM lane releases them on eviction (D-033)
            }
            return {};
          },
          "registering state spill places");
      !registered) {
    return registered;
  }
  return {};
}

LiveState::Status LiveState::Retain(PagedNode& node, std::span<const Range> ranges) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  zeroed_ = false;
  std::vector<std::vector<std::uint8_t>> wanted;
  wanted.reserve(regions_.size());
  for (const Region& r : regions_) {
    wanted.emplace_back(r.used.size(), 0);
  }
  for (const Range& range : ranges) {
    if (range.region >= regions_.size()) {
      return Error("a retained state range names no region");
    }
    const Region& r = regions_[range.region];
    if (range.offset > r.bytes || range.bytes > r.bytes - range.offset) {
      return Error("a retained state range is outside its layout");
    }
    if (range.bytes == 0) {
      continue;
    }
    const auto first = static_cast<std::size_t>(range.offset / kExtent);
    const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
    for (std::size_t i = first; i <= last; ++i) {
      if (r.used[i] == 0) {
        return Error("a retained state range was not initialized");
      }
      wanted[range.region][i] = 1;
    }
  }
  std::vector<std::pair<std::size_t, std::size_t>> removed;
  std::vector<ExtentId> drop;
  for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
    const Region& r = regions_[ri];
    for (std::size_t i = 0; i < r.used.size(); ++i) {
      if (r.used[i] != 0 && wanted[ri][i] == 0) {
        removed.emplace_back(ri, i);
        drop.push_back(r.mapped.extents[i]);
      }
    }
  }
  // D-146: a block mapped from another branch is unmapped, its place
  // removed; an own block other holders keep is left to them.
  std::vector<At> aliases;
  std::erase_if(removed, [&](const At& at) {
    if (!regions_[at.first].aliases[at.second].block.valid()) return false;
    aliases.push_back(at);
    return true;
  });
  if (!aliases.empty()) {
    if (auto dropped = DropAliases(node, aliases); !dropped) return dropped;
  }
  if (auto detached = Detach(node, removed); !detached) return detached;
  drop.clear();
  for (const auto& [ri, i] : removed) drop.push_back(regions_[ri].mapped.extents[i]);
  if (drop.empty()) {
    return {};
  }
  auto invalidated = node.Call(
      [&]() -> Status {
        for (const ExtentId id : drop) {
          const auto view = node.catalog().Describe(id);
          if (!view || view->leases != 0 || view->registrations != 0 ||
              (view->state != catalog::ExtentState::kResident &&
               view->state != catalog::ExtentState::kNonresident)) {
            return Error("a state being trimmed is held or has an operation in flight");
          }
        }
        for (const ExtentId id : drop) {
          if (node.catalog().Describe(id)->state == catalog::ExtentState::kResident &&
              !node.catalog().InvalidateContents(id)) {
            return Error("invalidating a state's discarded tail");
          }
        }
        return {};
      },
      "trimming conversation state");
  if (!invalidated) {
    return invalidated;
  }
  quarantined_ = true;
  if (auto evicted = node.Evict(drop); !evicted) {
    return evicted;
  }
  for (const auto& [ri, i] : removed) {
    if (!platform::DiscardFileRange(spill_fd_, regions_[ri].sources[i].read.offset, kExtent)) {
      return Error("discarding a state's saved tail");
    }
  }
  auto forgotten = node.Call(
      [&]() -> Status {
        for (const auto& [ri, i] : removed) {
          Region& r = regions_[ri];
          if (!node.catalog().ForgetPreserved(r.mapped.extents[i])) {
            return Error("forgetting a state's discarded tail");
          }
          r.sources[i].write_back = false;
          if (!node.scheduler().SetSource(r.mapped.extents[i], r.sources[i])) {
            return Error("restoring the initial source of a discarded state tail");
          }
          r.used[i] = 0;
          r.shared[i] = 0;  // no holder kept it (Detach): nothing to guard
        }
        return {};
      },
      "forgetting discarded conversation state");
  if (!forgotten) {
    return forgotten;
  }
  quarantined_ = false;
  return {};
}

LiveState::Status LiveState::Copy(PagedNode& node, const catalog::Closure& fence,
                                  std::uint32_t stream, void* host, std::span<const Range> ranges,
                                  bool to_host, CopyRetirement* retirement,
                                  const std::function<void()>& meanwhile) {
  if (retirement != nullptr) *retirement = CopyRetirement::kProven;
  if (auto finished = FinishPreparation(); !finished) return finished;
  if (!to_host) {
    InvalidatePlaces();
    zeroed_ = false;
  }
  if (retirement != nullptr) {
    *retirement = CopyRetirement::kProven;
  }
  std::uint64_t total = 0;
  std::vector<At> hinted;  // own extents a restore writes that may be held
  for (const Range& range : ranges) {
    if (range.region >= regions_.size() || range.offset > bytes(range.region) ||
        range.bytes > bytes(range.region) - range.offset ||
        range.bytes > std::numeric_limits<std::uint64_t>::max() - total) {
      return Error("a state snapshot range is outside its layout");
    }
    if (range.bytes != 0) {
      const Region& r = regions_[range.region];
      const auto first = static_cast<std::size_t>(range.offset / kExtent);
      const auto last = static_cast<std::size_t>((range.offset + range.bytes - 1) / kExtent);
      for (std::size_t i = first; i <= last; ++i) {
        if (r.used[i] == 0) {
          return Error("a state snapshot would touch an unused extent");
        }
        if (!to_host && r.aliases[i].block.valid()) {
          return Error("a state restore would write a shared state block in place (Guard first)");
        }
        if (!to_host && r.shared[i] != 0) hinted.emplace_back(range.region, i);
      }
    }
    total += range.bytes;
  }
  if (total == 0) {
    return {};
  }
  // The hint may outlive its holders (an entry expired): the catalog says
  // whether one still keeps the block, as for Guard.
  if (auto alone = RefuseHeld(node, hinted, stream); !alone) return alone;
  if (host == nullptr) {
    return Error("a state snapshot has no host buffer");
  }
  JobReport report;
  auto posted = node.Job(
      fence,
      [&, host, to_host](providers::NativeStream native) {
        std::uint64_t at = 0;
        for (const Range& range : ranges) {
          if (range.bytes == 0) {
            continue;
          }
          void* device = Pointer(base(range.region) + range.offset);
          auto* pinned = static_cast<std::byte*>(host) + at;
          const auto copied = to_host ? providers::CopyAsync(native, pinned, device, range.bytes,
                                                             providers::CopyKind::kDeviceToHost)
                                      : providers::CopyAsync(native, device, pinned, range.bytes,
                                                             providers::CopyKind::kHostToDevice);
          if (!copied.ok()) {
            return sc::JobResult::kUnknown;
          }
          at += range.bytes;
        }
        return sc::JobResult::kQueued;
      },
      to_host ? "saving used conversation state" : "restoring used conversation state", stream,
      meanwhile, &report);
  // Refused before anything was submitted, or a failure whose fence was
  // seen: nothing can reach the buffer any more, which stays the caller's.
  // Otherwise the node quarantines it until a fence of this stream.
  if (!posted && report.retirement == JobReport::Retirement::kUnproven) {
    node.KeepPinned(host, stream);
    if (retirement != nullptr) {
      *retirement = CopyRetirement::kUnproven;
    }
  }
  return posted;
}

void LiveState::CheckPlaces(const sc::Scheduler& scheduler, PlaceCheck& check) const {
  (void)CheckPlacesImpl(scheduler, check);
}

bool LiveState::CheckPlacesImpl(const sc::Scheduler& scheduler, PlaceCheck& check) const {
  const auto stamp = scheduler.placement_stamp();
  if (stamp.cacheable() && checked_places_ == stamp) return true;
  InvalidatePlaces();
  const auto before = check.moved;
  for (const Region& region : regions_) {
    if (region.sources.size() != region.mapped.extents.size()) {
      check.Missing(std::format("{}'s write-back places", region.mapped.name));
    }
    for (std::size_t i = 0; i < region.mapped.extents.size() && i < region.sources.size(); ++i) {
      check.Check(scheduler, region.mapped.extents[i], region.sources[i]);
    }
  }
  if (stamp.cacheable() && check.moved == before) checked_places_ = stamp;
  return false;
}

LiveState::Status LiveState::DiscardGrowingState(PagedNode& node, bool keep_zeroed) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  if (regions_.empty() ||
      !std::ranges::all_of(regions_, [](const Region& r) { return r.growing; })) {
    return Error("discarding requires nonempty growing state");
  }
  // Asked for, and zeroed for reuse just before with nothing changed since
  // (ZeroForReuse): resident extents keep their backing, invalidated.
  // Otherwise backing kept by an earlier clear is released with the rest.
  const bool keep = keep_zeroed && zeroed_;
  zeroed_ = false;
  quarantined_ = true;
  // D-146 first: blocks mapped from other branches unmapped and their
  // places removed; own blocks other holders keep left to them (detached).
  {
    std::vector<At> aliases;
    std::vector<At> own;
    for (std::size_t ri = 0; ri < regions_.size(); ++ri) {
      for (std::size_t i = 0; i < regions_[ri].used.size(); ++i) {
        if (regions_[ri].used[i] == 0) continue;
        (regions_[ri].aliases[i].block.valid() ? aliases : own).emplace_back(ri, i);
      }
    }
    if (!aliases.empty()) {
      if (auto dropped = DropAliases(node, aliases); !dropped) return dropped;
    }
    if (auto detached = Detach(node, own); !detached) return detached;
  }
  const auto used = extents();
  std::vector<ExtentId> all = used;
  const auto kept = kept_extents();
  all.insert(all.end(), kept.begin(), kept.end());
  std::vector<ExtentId> release = keep ? used : all;
  std::vector<std::uint8_t> resident(used.size(), 0);
  bool fast_kept = false;
  auto discarded = node.Call(
      [&]() -> Status {
        for (const ExtentId id : all) {
          auto view = node.catalog().Describe(id);
          if (!view || view->leases != 0 || view->registrations != 0 ||
              (view->state != catalog::ExtentState::kResident &&
               view->state != catalog::ExtentState::kNonresident)) {
            return Error("a state being cleared is held or has an operation in flight");
          }
        }
        for (std::size_t k = 0; k < all.size(); ++k) {
          const auto view = node.catalog().Describe(all[k]);
          if (view->state == catalog::ExtentState::kResident) {
            if (k < used.size()) resident[k] = 1;
            // A refused preparation invalidation remains owned but unusable.
            // After the hold is released, Clear can discard that unused page.
            if (!view->discarded && !node.catalog().InvalidateContents(all[k])) {
              return Error("invalidating a conversation state");
            }
          }
        }
        // When keeping zeroed backing and every used extent stayed resident,
        // nothing needs eviction or ForgetPreserved: reset only the sources
        // that were switched to write-back in this same scheduler call.
        if (keep && std::ranges::all_of(resident, [](std::uint8_t r) { return r != 0; })) {
          for (Region& r : regions_) {
            for (std::size_t i = 0; i < r.sources.size(); ++i) {
              // A detached block keeps its write-back place: live contents its
              // holders read, written back when evicted like any other.
              if (!r.sources[i].write_back || r.detached[i] != 0) continue;
              auto initial = r.sources[i];
              initial.write_back = false;
              if (!node.scheduler().SetSource(r.mapped.extents[i], initial)) {
                return Error("restoring a growing state's initial source");
              }
              r.sources[i].write_back = false;
            }
          }
          fast_kept = true;
        }
        return {};
      },
      "discarding conversation state");
  if (!discarded) {
    return discarded;
  }
  if (!fast_kept) {
    if (keep) {
      std::erase_if(release, [&](ExtentId id) {
        const auto at = std::ranges::find(used, id);
        return at != used.end() && resident[static_cast<std::size_t>(at - used.begin())] != 0;
      });
    }
    if (!release.empty()) {
      if (auto evicted = node.Evict(release); !evicted) {
        return evicted;
      }
    }
    auto forgotten = node.Call(
        [&]() -> Status {
          for (std::size_t k = 0; k < used.size(); ++k) {
            if ((!keep || resident[k] == 0) && !node.catalog().ForgetPreserved(used[k])) {
              return Error("forgetting a conversation state's saved contents");
            }
          }
          for (Region& r : regions_) {
            for (std::size_t i = 0; i < r.sources.size(); ++i) {
              if (!r.sources[i].write_back || r.detached[i] != 0) continue;  // as above
              auto initial = r.sources[i];
              initial.write_back = false;
              if (!node.scheduler().SetSource(r.mapped.extents[i], initial)) {
                return Error("restoring a growing state's initial source");
              }
              r.sources[i].write_back = false;
            }
          }
          return {};
        },
        "forgetting conversation state");
    if (!forgotten) {
      return forgotten;
    }
  }
  std::uint64_t file_bytes = 0;
  for (const Region& r : regions_) {
    file_bytes += r.mapped.bytes;
  }
  struct stat st{};
  const bool clean_sparse = spill_fd_ >= 0 && ::fstat(spill_fd_, &st) == 0 && st.st_blocks == 0 &&
                            std::cmp_equal(st.st_size, file_bytes);
  if (!clean_sparse && (::ftruncate(spill_fd_, 0) != 0 ||
                        ::ftruncate(spill_fd_, static_cast<off_t>(file_bytes)) != 0)) {
    return Error("clearing the sparse conversation spill file");
  }
  for (Region& r : regions_) {
    for (std::size_t i = 0; i < r.used.size(); ++i) {
      if (!keep) {
        r.kept[i] = 0;
      } else if (r.used[i] != 0) {
        const auto at = std::ranges::find(used, r.mapped.extents[i]);
        r.kept[i] = resident[static_cast<std::size_t>(at - used.begin())];
      }
      r.used[i] = 0;
    }
  }
  for (Region& r : regions_) std::ranges::fill(r.shared, 0);
  sharing_ = false;  // every alias dropped above, every mark cleared
  share_bound_ = 0;
  restore_count_ = 0;
  commit_keep_ = 0;
  save_count_ = 0;
  saved_.clear();
  verify_rows_ = 0;
  quarantined_ = false;
  return {};
}

std::expected<bool, std::string> LiveState::ZeroForReuse(PagedNode& node,
                                                         const catalog::Closure& fence,
                                                         std::uint32_t stream) {
  if (auto finished = FinishPreparation(); !finished) return Error(finished.error());
  InvalidatePlaces();
  zeroed_ = false;
  if (regions_.empty() ||
      !std::ranges::all_of(regions_, [](const Region& r) { return r.growing; })) {
    return Error("zeroing for reuse requires nonempty growing state");
  }
  // Bytes shared with other branches are never zeroed in place: the
  // discard leaves them to their holders (D-146).
  if (quarantined_ || aliased() || std::ranges::any_of(regions_, [](const Region& r) {
        return std::ranges::find(r.shared, 1) != r.shared.end();
      })) {
    return false;
  }
  const auto used = extents();
  bool covered = true;
  auto checked = node.Call(
      [&]() -> Status {
        for (const ExtentId id : used) {
          const auto view = node.catalog().Describe(id);
          const auto held = std::ranges::lower_bound(fence.extents, id, {},
                                                     [](const auto& e) { return e.first; });
          if (!view || view->state != catalog::ExtentState::kResident || view->discarded ||
              held == fence.extents.end() || held->first != id ||
              held->second != view->content_generation) {
            covered = false;
            return {};
          }
        }
        return {};
      },
      "checking conversation state for reuse");
  if (!checked) {
    return std::unexpected(checked.error());
  }
  if (!covered) {
    return false;
  }
  std::vector<std::pair<std::uint64_t, std::uint64_t>> zeroed;
  for (const Range& range : used_ranges()) {
    zeroed.emplace_back(base(range.region) + range.offset, range.bytes);
  }
  if (!zeroed.empty()) {
    // Unusable until zeroed; a failure keeps the quarantine.
    quarantined_ = true;
    auto cleared = node.Job(
        fence,
        [zeroed](providers::NativeStream native) {
          for (const auto& [base, bytes] : zeroed) {
            if (!providers::FillAsync(native, Pointer(base), 0, bytes).ok()) {
              return sc::JobResult::kUnknown;
            }
          }
          return sc::JobResult::kQueued;
        },
        "zeroing conversation state for reuse", stream);
    if (!cleared) {
      return std::unexpected(cleared.error());
    }
    quarantined_ = false;
  }
  zeroed_ = true;
  return true;
}

LiveState::Status LiveState::Clear(PagedNode& node, const catalog::Closure& fence,
                                   std::uint32_t stream, std::string_view what) {
  if (auto finished = FinishPreparation(); !finished) return finished;
  InvalidatePlaces();
  zeroed_ = false;
  if (!regions_.empty() &&
      std::ranges::all_of(regions_, [](const Region& r) { return r.growing; })) {
    // Jobs have completed before this call. End the request's lease before
    // invalidating its state; do not reload an evicted conversation to clear it.
    if (node.InRequest(stream)) {
      if (auto ended = node.EndRequest(stream); !ended) {
        return ended;
      }
    }
    return DiscardGrowingState(node);
  }
  std::vector<std::pair<std::uint64_t, std::uint64_t>> zeroed;
  zeroed.reserve(regions_.size());
  for (const Range& range : used_ranges()) {
    zeroed.emplace_back(base(range.region) + range.offset, range.bytes);
  }
  restore_count_ = 0;
  commit_keep_ = 0;
  save_count_ = 0;
  saved_.clear();
  verify_rows_ = 0;
  // Unusable until zeroed; a quarantine lifts once the clear has run.
  quarantined_ = true;
  auto cleared = node.Job(
      fence,
      [zeroed](providers::NativeStream native) {
        for (const auto& [base, bytes] : zeroed) {
          if (!providers::FillAsync(native, Pointer(base), 0, bytes).ok()) {
            return sc::JobResult::kUnknown;
          }
        }
        return sc::JobResult::kQueued;
      },
      what, stream);
  if (!cleared) {
    return cleared;
  }
  quarantined_ = false;
  return {};
}

bool LiveState::LiftIfPreserved(PagedNode& node) {
  if (!quarantined_) {
    return true;
  }
  const std::vector<ExtentId> used = extents();
  bool preserved = true;
  auto checked = node.Call(
      [&]() -> Status {
        for (const ExtentId id : used) {
          const auto view = node.catalog().Describe(id);
          if (!view || view->state != catalog::ExtentState::kNonresident || !view->preserved) {
            preserved = false;
          }
        }
        return {};
      },
      "checking a spilled state untouched");
  if (!checked || !preserved) {
    return false;
  }
  quarantined_ = false;
  return true;
}

LiveState::Status LiveState::Usable() const {
  if (quarantined_) {
    return Error(
        std::format("the {} state is quarantined: a job failed after it may have written it "
                    "(Clear first)",
                    model_));
  }
  return {};
}

// ------------------------------------------------------------------ speculation

LiveState::Status LiveState::AllocateSnapshot(RunnerMemory& memory, std::uint32_t capacity,
                                              bool reserve_saves) {
  if (reserve_saves) {
    saved_.reserve(capacity);
    if (saved_.capacity() > capacity) return Error("verify saved metadata exceeds funded capacity");
  }
  auto save = memory.Pinned(capacity * sizeof(paging::RangeCopy));
  auto restore = memory.Pinned(capacity * sizeof(paging::RangeCopy));
  if (!save || !restore) {
    return Error(std::format("pinned staging for {}'s verify snapshot", model_));
  }
  capacity_ = capacity;
  save_ = static_cast<paging::RangeCopy*>(*save);
  restore_ = static_cast<paging::RangeCopy*>(*restore);
  return {};
}

void LiveState::BeginSaves() {
  saved_.clear();
  save_count_ = 0;
  save_at_ = 0;
}

LiveState::Status LiveState::Save(std::uint64_t address, std::uint64_t bytes, std::int64_t row) {
  if (save_count_ == capacity_ || save_at_ + bytes > snapshot_bytes_) {
    return Error("a verify writes more than its snapshot holds");
  }
  // Only this state's own bytes: what a verify owes is this state's
  // (owed(), its quarantine, its spill file's standing in SpillTrack), so a
  // range of another state would be restored behind that state's back.
  const bool own = std::ranges::any_of(regions_, [&](const Region& r) {
    return r.mapped.base != 0 && address >= r.mapped.base && bytes <= r.bytes &&
           address - r.mapped.base <= r.bytes - bytes;
  });
  if (!own) {
    return Error(std::format("a {} verify saves bytes outside its own state", model_));
  }
  const std::uint64_t saved = snapshot_base_ + save_at_;
  saved_.push_back({.address = address, .saved = saved, .bytes = bytes, .row = row});
  save_[save_count_++] = {.from = address, .to = saved, .bytes = bytes};
  save_at_ += Round(bytes, 256);
  return {};
}

namespace {

// The range copies on `stream`: refused, with nothing queued, unless the
// descriptors are valid; of unknown effect if the launch failed.
LiveState::Queued CopyRanges(const paging::RangeCopy* ranges, std::uint32_t count,
                             providers::NativeStream stream) {
  if (!paging::RangeCopiesValid(ranges, count)) {
    return std::unexpected(LiveState::QueueFailure{
        .unknown = false,
        .detail = "range copies: none given, or too many, or not 16-byte aligned multiples"});
  }
  if (!paging::CopyRanges(ranges, count, stream.handle)) {
    return std::unexpected(
        LiveState::QueueFailure{.unknown = true, .detail = "range copies: the launch failed"});
  }
  return {};
}

}  // namespace

LiveState::Queued LiveState::QueueSaves(providers::NativeStream stream) const {
  return CopyRanges(save_, save_count_, stream);
}

LiveState::Status LiveState::AwaitingAccept() const {
  if (verify_rows_ != 0) {
    return Error("the last verify awaits its Accept");
  }
  return {};
}

LiveState::Status LiveState::Accept(std::uint32_t keep) {
  if (auto usable = Usable(); !usable) {
    return usable;
  }
  if (verify_rows_ == 0 || keep == 0 || keep > verify_rows_) {
    return Error(std::format("accepting {} rows of a verify of {}", keep, verify_rows_));
  }
  std::uint32_t count = 0;
  for (const Saved& s : saved_) {
    if (s.row < 0 || std::cmp_greater_equal(s.row, keep)) {
      restore_[count++] = {.from = s.saved, .to = s.address, .bytes = s.bytes};
    }
  }
  restore_count_ = count;
  commit_keep_ = commit_ ? keep : 0;
  verify_rows_ = 0;
  return {};
}

LiveState::Queued LiveState::QueueRestoreOnly(providers::NativeStream stream) {
  if (restore_count_ == 0) return {};
  InvalidatePlaces();
  if (auto r = CopyRanges(restore_, restore_count_, stream); !r) {
    return r;
  }
  restore_count_ = 0;
  return {};
}

LiveState::Queued LiveState::QueueOwed(providers::NativeStream stream) {
  if (owed()) InvalidatePlaces();
  bool restored = false;
  if (restore_count_ != 0) {
    // Still owed until the copy is queued.
    if (auto r = CopyRanges(restore_, restore_count_, stream); !r) {
      return r;
    }
    restore_count_ = 0;
    restored = true;
  }
  if (commit_keep_ != 0) {
    if (auto r = commit_(stream, commit_keep_); !r) {
      // Never "nothing queued" once the restore is.
      r.error().unknown = r.error().unknown || restored;
      return r;
    }
    commit_keep_ = 0;
  }
  return {};
}

LiveState::Status LiveState::Rollback(PagedNode& node, const catalog::Closure& closure,
                                      std::uint32_t stream, std::string_view what) {
  if (auto usable = Usable(); !usable) {
    return usable;
  }
  if (!owed()) {
    return {};
  }
  const PlanStep step;
  if (auto prepared = PrepareOwed(); !prepared) return prepared;
  std::string failed;
  auto posted = node.Job(
      closure,
      [&](providers::NativeStream native) {
        if (auto r = QueueOwed(native); !r) {
          // A refused commit may follow a queued restore: unknown either way.
          failed = r.error().detail;
          return sc::JobResult::kUnknown;
        }
        return sc::JobResult::kQueued;
      },
      what, stream);
  if (!posted || !failed.empty()) {
    // What was not queued stays owed; what was has completed (the job
    // retired); a failed queueing quarantines.
    Settle(false, false, !failed.empty());
    return Error(failed.empty() ? posted.error() : failed);
  }
  return {};
}

bool LiveState::Settle(bool saved, bool wrote, bool unknown) {
  verify_rows_ = 0;
  if (unknown) {
    quarantined_ = true;
    return false;
  }
  if (saved) {
    // The whole verify undone: every range it saved, before the next job's
    // own work (its queued work has completed: the job has retired), and
    // nothing committed.
    std::uint32_t count = 0;
    for (const Saved& s : saved_) {
      restore_[count++] = {.from = s.saved, .to = s.address, .bytes = s.bytes};
    }
    restore_count_ = count;
    commit_keep_ = 0;
    return true;
  }
  if (wrote) {
    quarantined_ = true;
  }
  return false;
}

void LiveState::Release(providers::VmmProvider& memory, std::vector<std::string>& problems) {
  if (preparation_) {
    problems.emplace_back("state preparation was not drained; complete owner retained");
    return;
  }
  InvalidatePlaces();
  for (Region& r : regions_) {
    if (!ReleaseMapped(memory, r.mapped)) {
      problems.push_back(std::format("{} could not be released", r.mapped.name));
    }
  }
  if (spill_fd_ >= 0) {
    // An unnamed file goes with it; a named one stays for the next process
    // to adopt or empty (D-105).
    (void)::close(spill_fd_);
    spill_fd_ = -1;
  }
}

}  // namespace llmp::engine
