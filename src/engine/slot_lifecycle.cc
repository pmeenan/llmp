// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "engine/slot_lifecycle.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <format>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "base/check.h"
#include "base/invariant.h"
#include "engine/checkpoint_file.h"
#include "engine/paged_weights.h"
#include "engine/plan_account.h"
#include "engine/support.h"
#include "model/state_contract.h"
#include "providers/device_runtime.h"
#include "scheduler/programs.h"
#include "scheduler/scheduler.h"

namespace llmp::engine {

namespace sc = llmp::scheduler;

namespace {
using catalog::ExtentId;
using support::Error;
using Range = LiveState::Range;

// Its write-back place holds its current contents (an eviction declared
// unchanged writes nothing: scheduler::EvictOptions::unchanged).
bool SavedCurrent(const catalog::ExtentView& view) {
  return view.saved_generation != 0 && view.saved_generation == view.content_generation;
}

// A stage's ranges at the slot's interface (`region` the stage) as its own
// live state's (region 0), in their order.
std::vector<Range> OfStage(std::span<const Range> ranges, std::size_t stage) {
  std::vector<Range> out;
  for (const Range& r : ranges) {
    if (r.region == stage) out.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
  }
  return out;
}

// A stage's spill file now holds it as it is: an incremental spill may
// skip what nothing recorded since. Not while a verify in any of the slot's
// stages awaits its Accept or owes a restore or commit (`settled` false):
// what runs those later may be a job of its own (LiveState::Rollback) that
// records no write, and a stage's commit is the model's code, which may
// write another stage's state (a stage's saves are its own: LiveState::Save),
// so the next spill writes every stage whole. Every place that marks a file
// current goes through here.
void FileHolds(bool settled, SpillTrack& track) {
  if (settled) {
    track.Saved();
  } else {
    track.Lost();
  }
}

std::vector<Range> AsRanges(std::span<const model::StateRange> ranges) {
  std::vector<Range> out;
  out.reserve(ranges.size());
  for (const auto& r : ranges) out.push_back({.region = 0, .offset = r.offset, .bytes = r.bytes});
  return out;
}

}  // namespace

SlotLifecycle::SlotLifecycle(PagedNode& node, SlotLifecycleOptions options, int owner,
                             std::uint32_t stream)
    : node_(node),
      options_(std::move(options)),
      owner_(owner),
      stream_(stream),
      cohort_(options_.model) {}

SlotLifecycle::~SlotLifecycle() = default;

std::unexpected<std::string> SlotLifecycle::Refuse(std::string_view what) const {
  return Error(std::format("{} {}", options_.model, what));
}

// ------------------------------------------------------------ the runner's life

Status SlotLifecycle::Setup() {
  if (setup_ || released_) return Refuse("slot setup is not repeatable");
  if (options_.slots == 0 || options_.slots > kMaxRequestSlots || options_.stages.empty() ||
      options_.read_align == 0 || options_.read_align % 256 != 0) {
    return Refuse("slots need 1 to 16 slots, a target stage and a read alignment of 256s");
  }
  for (std::size_t s = 0; s < options_.stages.size(); ++s) {
    const StageState& stage = options_.stages[s];
    if (stage.read_align % 256 != 0) {
      return Refuse(std::format("stage {}'s read alignment is not of 256s", stage.name));
    }
    // A borrowed tensor is a drafter's view of the target's, which must
    // hold it.
    for (const auto& borrowed : stage.layout.borrowed) {
      if (s == 0 || model::BorrowedItem(options_.stages.front().layout, borrowed) == nullptr) {
        return Refuse(std::format("stage {} borrows {}, which the target does not hold", stage.name,
                                  borrowed.contract.name));
      }
    }
  }
  std::vector<model::StateLayoutDerived> layouts;
  layouts.reserve(options_.stages.size());
  for (const StageState& stage : options_.stages) layouts.push_back(stage.layout);
  kept_layout_id_ = model::KeptLayoutId(options_.spec, layouts);
  cohort_.set_slots(options_.slots);
  slots_.resize(options_.slots);
  pool_.resize(options_.stages.size());
  for (std::uint32_t i = 0; i < options_.slots; ++i) {
    Slot& slot = slots_[i];
    slot.index = i;
    slot.stages.resize(options_.stages.size());
    for (std::size_t s = 0; s < options_.stages.size(); ++s) {
      slot.stages[s].live = std::make_unique<LiveState>(options_.model);
      if (options_.stages[s].layout.bytes != 0) {
        if (auto added = slot.stages[s].live->AddGrowing(
                node_,
                std::format("{} {} state slot {}", options_.model, options_.stages[s].name, i),
                options_.stages[s].layout.bytes, owner_);
            !added) {
          return added;
        }
      }
    }
  }
  setup_ = true;
  return {};
}

Status SlotLifecycle::SealExecutionIdentity(const std::optional<base::Sha256Digest>& identity) {
  if (!setup_ || registered_ || released_ || execution_sealed_)
    return Refuse("execution identity must be sealed once before registration");
  if (identity) {
    constexpr std::string_view prefix = "llmp-state-v2:";
    if (!kept_layout_id_.starts_with(prefix) || kept_layout_id_.size() != prefix.size() + 64)
      return Refuse("execution identity requires the complete state layout");
    static_assert(sizeof(base::Sha256) <= 128);
    base::Sha256 hash;
    hash.Update("llmp-state-execution-v1");
    hash.Update(kept_layout_id_);
    hash.Update(std::as_bytes(std::span(*identity)));
    const auto digest = hash.Finish();
    // Reuse the existing 64-character digest storage. The only transient
    // ownership is fixed stack SHA state, with no second string allocation.
    constexpr std::string_view hex = "0123456789abcdef";
    for (std::size_t i = 0; i < digest.size(); ++i) {
      kept_layout_id_[prefix.size() + (2 * i)] = hex[digest[i] / 16U];
      kept_layout_id_[prefix.size() + (2 * i) + 1] = hex[digest[i] % 16U];
    }
  }
  execution_sealed_ = true;
  return {};
}

Status SlotLifecycle::Register() {
  if (!setup_ || registered_ || released_) return Refuse("slot registration order");
  for (Slot& slot : slots_) {
    for (std::uint32_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      const LiveState::SpillPlace place =
          options_.spill_place
              ? options_.spill_place(slot.index, s)
              : LiveState::SpillPlace{
                    .directory = options_.spill_directory, .dir = -1, .name = {}, .keep = false};
      if (auto registered = slot.stages[s].live->RegisterSpill(node_, place); !registered) {
        return registered;
      }
    }
  }
  registered_ = true;
  return {};
}

std::vector<ExtentId> SlotLifecycle::reserved_extents() const {
  std::vector<ExtentId> all;
  for (const Slot& slot : slots_) {
    for (const Stage& stage : slot.stages) {
      const auto reserved = stage.live->reserved_extents();
      all.insert(all.end(), reserved.begin(), reserved.end());
    }
  }
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) {
      const auto reserved = holder->reserved_extents();
      all.insert(all.end(), reserved.begin(), reserved.end());
    }
  }
  return all;
}

Status SlotLifecycle::Bind(std::vector<ExtentId> shared, std::vector<const PagedWeights*> weights,
                           std::vector<ExtentId> target_read_drafter_extents) {
  if (!registered_ || bound_ || released_) return Refuse("slot bind order");
  shared_ = std::move(shared);
  weights_ = std::move(weights);
  target_read_drafter_extents_ = std::move(target_read_drafter_extents);
  std::ranges::sort(target_read_drafter_extents_);
  target_read_drafter_extents_.erase(std::ranges::unique(target_read_drafter_extents_).begin(),
                                     target_read_drafter_extents_.end());
  drafter_weight_extents_.clear();
  if (weights_.size() > 1) {
    std::vector<ExtentId> target_extents;
    if (weights_[0] != nullptr) {
      target_extents = weights_[0]->extents();
      std::ranges::sort(target_extents);
    }
    for (std::size_t i = 1; i < weights_.size(); ++i) {
      if (weights_[i] == nullptr) continue;
      for (const ExtentId ext : weights_[i]->extents()) {
        if (!std::ranges::binary_search(target_extents, ext) &&
            !std::ranges::binary_search(target_read_drafter_extents_, ext)) {
          drafter_weight_extents_.push_back(ext);
        }
      }
    }
    std::ranges::sort(drafter_weight_extents_);
    drafter_weight_extents_.erase(std::ranges::unique(drafter_weight_extents_).begin(),
                                  drafter_weight_extents_.end());
  }
  bound_ = true;
  if (auto refreshed = RefreshClosures(); !refreshed) {
    bound_ = false;
    return refreshed;
  }
  return {};
}

Status SlotLifecycle::TryExtendShared(std::span<const ExtentId> additional, bool* over_budget) {
  if (over_budget) *over_budget = false;
  if (!bound_ || released_ || cohort_.faulted()) return Refuse("shared growth needs usable slots");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), false);
        !ok) {
      return ok;
    }
  }
  if (!node_.InRequest(stream_) && std::popcount(cohort_.active()) > 1) {
    cohort_.Fault(AllStates());
    return Refuse("multiple active owners need a held request before shared growth");
  }
  // Pay before copying either the old or candidate closure inventory. Bounds
  // include geometrically grown temporary vectors, closure extent/generation
  // pairs, domain-map nodes and allocation headers. State reservations bound
  // initialized extents without allocating a temporary extent list.
  std::uint64_t shared = 0;
  std::uint64_t states = 0;
  std::uint64_t bytes = 0;
  std::uint64_t state_bytes = 0;
  if (__builtin_add_overflow(std::uint64_t{shared_.size()}, std::uint64_t{additional.size()},
                             &shared))
    return Refuse("shared growth inventory overflows");
  for (const Slot& slot : slots_)
    for (const Stage& stage : slot.stages)
      for (std::size_t region = 0; region < stage.live->regions(); ++region)
        if (__builtin_add_overflow(states, stage.live->mapped_bytes(region) / kPagedExtent,
                                   &states))
          return Refuse("shared growth state inventory overflows");
  // Eight shared and sixteen state extent/generation units cover simultaneous
  // candidate/output inventories plus the temporary lists in Cohort::Build.
  constexpr auto unit = sizeof(decltype(catalog::Closure::extents)::value_type);
  constexpr std::uint64_t metadata = ((2 * kMaxRequestSlots) + 24) * 256;
  if (__builtin_mul_overflow(shared, std::uint64_t{8 * unit}, &bytes) ||
      __builtin_mul_overflow(states, std::uint64_t{16 * unit}, &state_bytes) ||
      __builtin_add_overflow(bytes, state_bytes, &bytes) ||
      __builtin_add_overflow(bytes, metadata, &bytes))
    return Refuse("shared growth metadata overflows");
  auto paid = node_.PrepayHost(bytes);
  if (!paid) {
    if (over_budget) *over_budget = true;
    return Refuse(paid.error());
  }
  auto payment = std::make_shared<HostPayment>(std::move(*paid));
  std::vector<ExtentId> next;
  next.reserve(static_cast<std::size_t>(shared));
  next.insert(next.end(), shared_.begin(), shared_.end());
  next.insert(next.end(), additional.begin(), additional.end());
  std::ranges::sort(next);
  next.erase(std::ranges::unique(next).begin(), next.end());
  RequestCohort::Closures candidate;
  catalog::Closure candidate_target_everything;
  auto built = node_.Call(
      [&]() -> Status {
        std::array<std::vector<ExtentId>, kMaxRequestSlots> extents;
        std::array<const std::vector<ExtentId>*, kMaxRequestSlots> of{};
        for (const Slot& slot : slots_) {
          if (slot.spilled) continue;
          for (const Stage& stage : slot.stages) {
            const auto live = stage.live->extents();
            extents[slot.index].insert(extents[slot.index].end(), live.begin(), live.end());
          }
          of[slot.index] = &extents[slot.index];
        }
        auto made = cohort_.Build(node_.catalog(), next, of, cohort_.active());
        if (!made) return Refuse(made.error());
        candidate = std::move(*made);
        if (drafter_deferred_ && !drafter_weight_extents_.empty()) {
          std::vector<ExtentId> target_shared;
          target_shared.reserve(next.size());
          for (const ExtentId ext : next) {
            if (!std::ranges::binary_search(drafter_weight_extents_, ext)) {
              target_shared.push_back(ext);
            }
          }
          auto target = cohort_.Build(node_.catalog(), target_shared, of, cohort_.active());
          if (!target) return Refuse(target.error());
          candidate_target_everything = std::move(target->everything);
          candidate.execution = std::move(target->execution);
        }
        return {};
      },
      "preparing grown workspace closures");
  if (!built) return built;
  candidate.execution.revision = catalog::Closure::NextRevision();
  if (node_.InRequest(stream_)) {
    bool capacity = false;
    if (auto admitted = node_.TryRefreshRequest(stream_, candidate.execution, &capacity);
        !admitted) {
      if (over_budget) *over_budget = capacity;
      if (!capacity) cohort_.Fault(AllStates());
      return admitted;
    }
  } else {
    // A single active owner may execute without a persistent request lease.
    // Its new workspace still needs actual physical admission before any
    // closure or high-water publication. Acquire protects the stable shared
    // workspace and refuses while earlier device work is unretired.
    scheduler::AcquireReport report;
    bool capacity = false;
    if (auto admitted = node_.Acquire(candidate.execution, report,
                                      "admitting a single-owner workspace", &capacity);
        !admitted) {
      if (over_budget) *over_budget = capacity;
      if (!capacity) cohort_.Fault(AllStates());
      return admitted;
    }
  }
  // No failure follows replacement. Old vectors die before their old payment.
  {
    auto old_shared = std::move(shared_);
    auto old_everything = std::move(everything_);
    auto old_target_everything = std::move(target_everything_);
    auto old_fence = std::move(fence_);
    auto old_execution = std::move(execution_);
    shared_ = std::move(next);
    everything_ = std::move(candidate.everything);
    target_everything_ = std::move(candidate_target_everything);
    fence_ = std::move(candidate.fence);
    execution_ = std::move(candidate.execution);
    for (Slot& slot : slots_) slot.fence = std::move(candidate.slot_fences[slot.index]);
  }
  shared_payment_ = std::move(payment);
  places_clean_.reset();
  return {};
}

void SlotLifecycle::Release(providers::VmmProvider& memory, std::vector<std::string>& problems) {
  if (released_) return;
  released_ = true;
  for (Slot& slot : slots_) {
    for (Stage& stage : slot.stages) {
      if (stage.live) stage.live->Release(memory, problems);
    }
  }
  for (auto& holders : pool_) {
    for (auto& holder : holders) holder->Release(memory, problems);
  }
  for (auto& holder : unusable_) holder->Release(memory, problems);
}

// ---------------------------------------------------------------------- views

std::expected<SlotLifecycle::Slot*, std::string> SlotLifecycle::Find(std::uint32_t slot) {
  if (released_ || slot >= slots_.size()) return Refuse(std::format("slot {} unavailable", slot));
  return &slots_[slot];
}

std::expected<const SlotLifecycle::Slot*, std::string> SlotLifecycle::Find(
    std::uint32_t slot) const {
  if (released_ || slot >= slots_.size()) return Refuse(std::format("slot {} unavailable", slot));
  return &slots_[slot];
}

const catalog::Closure& SlotLifecycle::slot_fence(std::uint32_t slot) const {
  return slots_.at(slot).fence;
}

LiveState& SlotLifecycle::live(std::uint32_t slot, std::size_t stage) {
  return *slots_.at(slot).stages.at(stage).live;
}
const LiveState& SlotLifecycle::live(std::uint32_t slot, std::size_t stage) const {
  return *slots_.at(slot).stages.at(stage).live;
}

std::vector<LiveState*> SlotLifecycle::AllStates() {
  std::vector<LiveState*> all;
  for (Slot& slot : slots_) {
    for (Stage& stage : slot.stages) all.push_back(stage.live.get());
  }
  return all;
}

std::vector<LiveState*> SlotLifecycle::StatesOf(Slot& slot) {
  std::vector<LiveState*> all;
  all.reserve(slot.stages.size());
  for (Stage& stage : slot.stages) all.push_back(stage.live.get());
  return all;
}

std::vector<ExtentId> SlotLifecycle::state() const {
  std::vector<ExtentId> all;
  for (const Slot& slot : slots_) {
    for (const Stage& stage : slot.stages) {
      const auto extents = stage.live->extents();
      all.insert(all.end(), extents.begin(), extents.end());
    }
  }
  return all;
}

std::vector<ExtentId> SlotLifecycle::kept_state() const {
  std::vector<ExtentId> all;
  for (const Slot& slot : slots_) {
    for (const Stage& stage : slot.stages) {
      const auto kept = stage.live->kept_extents();
      all.insert(all.end(), kept.begin(), kept.end());
    }
  }
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) {
      const auto kept = holder->kept_extents();
      all.insert(all.end(), kept.begin(), kept.end());
    }
  }
  return all;
}

std::vector<ExtentId> SlotLifecycle::detached_state() const {
  std::vector<ExtentId> all;
  for (const Slot& slot : slots_) {
    for (const Stage& stage : slot.stages) {
      const auto detached = stage.live->detached_extents();
      all.insert(all.end(), detached.begin(), detached.end());
    }
  }
  // Retired regions' blocks, which their other holders keep: never
  // victims, evicted with the rest at teardown.
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) {
      const auto detached = holder->detached_extents();
      all.insert(all.end(), detached.begin(), detached.end());
    }
  }
  return all;
}

std::vector<ExtentId> SlotLifecycle::retired_extents() const {
  std::vector<ExtentId> all;
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) {
      const auto detached = holder->detached_extents();
      all.insert(all.end(), detached.begin(), detached.end());
    }
  }
  return all;
}

void SlotLifecycle::CollectRetiredState() {
  for (std::size_t s = 0; s < pool_.size(); ++s) CollectRetired(s);
}

bool SlotLifecycle::PerPositionOnly(const model::StateLayoutDerived& layout) {
  return !layout.items.empty() && std::ranges::all_of(layout.items, [](const auto& item) {
    return item.contract.cells == model::CellRule::kPerPosition && !item.contract.replayable;
  });
}

std::size_t SlotLifecycle::region_holders(std::size_t stage) const {
  return stage < pool_.size() ? pool_[stage].size() : 0;
}

std::size_t SlotLifecycle::retired_regions(std::size_t stage) const {
  if (stage >= pool_.size()) return 0;
  return static_cast<std::size_t>(std::ranges::count_if(
      pool_[stage], [](const auto& holder) { return holder->has_detached(); }));
}

std::size_t SlotLifecycle::snapshot_packs() const {
  std::size_t out = 0;
  for (const auto& holders : pool_) {
    out += static_cast<std::size_t>(
        std::ranges::count_if(holders, [](const auto& holder) { return holder->snapshot_pack(); }));
  }
  return out;
}

std::size_t SlotLifecycle::snapshot_pack_extents() const {
  std::size_t out = 0;
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) {
      if (holder->snapshot_pack()) out += holder->detached_extents().size();
    }
  }
  return out;
}

std::vector<ExtentId> SlotLifecycle::unchanged_state() const {
  std::vector<ExtentId> all;
  for (const Slot& slot : slots_) {
    if (slot.spilled) continue;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      std::vector<ExtentId> written;
      SplitForSpill(slot.index, s, written, all);
    }
  }
  return all;
}

std::uint32_t SlotLifecycle::positions(std::uint32_t slot) const {
  return slots_.at(slot).positions;
}
bool SlotLifecycle::spilled(std::uint32_t slot) const { return slots_.at(slot).spilled; }
bool SlotLifecycle::adopted(std::uint32_t slot) const {
  return std::ranges::any_of(slots_.at(slot).stages,
                             [](const Stage& s) { return !s.adopted.empty(); });
}
bool SlotLifecycle::restoring(std::uint32_t slot) const {
  return slots_.at(slot).restoring.has_value();
}
bool SlotLifecycle::Borrowed(const Slot& slot) {
  return std::ranges::any_of(slot.stages, [](const Stage& s) { return s.borrows != 0; });
}
bool SlotLifecycle::borrowed(std::uint32_t slot) const { return Borrowed(slots_.at(slot)); }
bool SlotLifecycle::maps_spilled_home(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  std::vector<std::vector<ExtentId>> mapped(s.stages.size());
  bool any = false;
  for (std::size_t i = 0; i < s.stages.size(); ++i) {
    if (!s.stages[i].live->aliased()) continue;
    mapped[i] = s.stages[i].live->mapped_blocks();
    any = true;
  }
  return any && !SpilledHomes(slot, mapped).empty();
}
bool SlotLifecycle::borrowed(std::uint32_t index, std::size_t stage) const {
  const auto& slot = slots_.at(index);
  auto readers = slot.stages.at(stage).borrows;
  if (stage == 0) {
    // Pending guards prevent writes but grant no ordinary readable snapshot.
    for (const auto& reader : slot.stages)
      if (reader.ordered_borrow && !reader.ordered_borrow->active && readers != 0) --readers;
  }
  return readers != 0;
}
bool SlotLifecycle::verify_pending(std::uint32_t slot) const {
  return std::ranges::any_of(slots_.at(slot).stages,
                             [](const Stage& s) { return s.live->verify_rows() != 0; });
}
std::uint32_t SlotLifecycle::verify_rows(std::uint32_t slot) const {
  std::uint32_t rows = 0;
  for (const Stage& s : slots_.at(slot).stages) rows = std::max(rows, s.live->verify_rows());
  return rows;
}
std::vector<std::size_t> SlotLifecycle::GrownBy(std::size_t stage) const {
  std::vector<std::size_t> out;
  for (std::size_t s = 0; s < options_.stages.size(); ++s) {
    if (stage == 0 || s == stage) out.push_back(s);
  }
  return out;
}
bool SlotLifecycle::owed(std::uint32_t slot) const {
  return std::ranges::any_of(slots_.at(slot).stages, [](const Stage& s) { return s.live->owed(); });
}
bool SlotLifecycle::Settled(const Slot& slot) {
  return std::ranges::none_of(
      slot.stages, [](const Stage& s) { return s.live->owed() || s.live->verify_rows() != 0; });
}
bool SlotLifecycle::state_refused(std::uint32_t slot) const {
  return slots_.at(slot).state_refused;
}
void SlotLifecycle::ForgetRefusal(std::uint32_t slot) { slots_.at(slot).state_refused = false; }

bool SlotLifecycle::Usable(const Slot& slot) const {
  return !cohort_.faulted() &&
         std::ranges::none_of(slot.stages, [](const Stage& s) { return s.live->quarantined(); });
}
bool SlotLifecycle::usable(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  return Usable(s) && !s.restoring;
}
bool SlotLifecycle::restorable(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  return s.spilled && s.positions != 0 && Usable(s) && !s.restoring && !Borrowed(s) &&
         !verify_pending(slot) && !owed(slot);
}
bool SlotLifecycle::held(std::uint32_t slot) const {
  return cohort_.IsActive(slot) && node_.InRequest(stream_);
}

bool SlotLifecycle::kept_whole(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  if (!Usable(s) || s.restoring || !Settled(s)) return false;
  bool any = false;
  for (const Stage& stage : s.stages) {
    // Written since its file last held it: the file is behind the state.
    if (!stage.track.on_disk || !stage.adopted.empty() ||
        stage.track.written_from != SpillTrack::kUnwritten || !stage.track.written.empty()) {
      return false;
    }
    any = any || !stage.live->extents().empty();
  }
  return any;
}

std::uint64_t SlotLifecycle::used_bytes(std::uint32_t slot) const {
  std::uint64_t total = 0;
  for (const Stage& stage : slots_.at(slot).stages) total += stage.live->used_bytes();
  return total;
}
std::uint64_t SlotLifecycle::refused_bytes(std::uint32_t slot) const {
  std::uint64_t total = 0;
  for (const Stage& stage : slots_.at(slot).stages) total += stage.live->refused_bytes();
  return total;
}
std::uint64_t SlotLifecycle::spilled_bytes(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  if (!s.spilled) return 0;
  std::uint64_t total = 0;
  for (const Stage& stage : s.stages) {
    total += (stage.adopted.empty() ? stage.live->extents().size() : stage.adopted.size()) *
             kPagedExtent;
  }
  return total;
}
std::uint64_t SlotLifecycle::retained_spill_bytes(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  if (s.spilled) return 0;
  std::uint64_t total = 0;
  for (const Stage& stage : s.stages) total += stage.live->spill_file_bytes();
  return total;
}
std::uint64_t SlotLifecycle::spill_write_bytes(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  if (s.spilled) return 0;
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < s.stages.size(); ++i) {
    std::vector<ExtentId> written;
    std::vector<ExtentId> unchanged;
    SplitForSpill(slot, i, written, unchanged);
    total += written.size() * kPagedExtent;
  }
  return total;
}

std::expected<LiveState::SpillSizes, std::string> SlotLifecycle::SizeSpill(
    std::uint32_t slot, std::span<const catalog::ClaimId> own) const {
  const Slot& s = slots_.at(slot);
  LiveState::SpillSizes total;
  if (s.spilled) return total;
  for (std::size_t i = 0; i < s.stages.size(); ++i) {
    std::vector<ExtentId> written;
    std::vector<ExtentId> unchanged;
    SplitForSpill(slot, i, written, unchanged);
    auto sized = s.stages[i].live->SizeSpill(node_, written, unchanged, own);
    if (!sized) return std::unexpected(sized.error());
    total.writes += sized->writes;
    total.frees += sized->frees;
    total.restores += sized->restores;
    total.file += sized->file;
  }
  // M6 R5b2e (an R5b2a residual): a block it maps from a spilled branch
  // whose only holders are its place here and its own entries' claims
  // (dropped before the spill, as LiveState::SizeSpill counts them) is
  // released by its spill (ReleaseOrphanedHomes), so it is credited to
  // this slot: no longer to no one. That release writes it back to its
  // home's file only when the file does not hold it (its home's spill
  // changed it since and so left it unsaved, LeaveShared): that write is
  // charged (D-055: every spill write on the budget); a block the file
  // holds is written by no one, never twice.
  std::vector<std::vector<ExtentId>> mapped(s.stages.size());
  bool any = false;
  for (std::size_t i = 0; i < s.stages.size(); ++i) {
    if (!s.stages[i].live->aliased()) continue;
    mapped[i] = s.stages[i].live->mapped_blocks();
    any = true;
  }
  if (!any) return total;
  const std::vector<ExtentId> homes = SpilledHomes(slot, mapped);
  if (homes.empty()) return total;
  std::uint64_t freed = 0;
  std::uint64_t writes = 0;
  auto counted = node_.Call(
      [&]() -> Status {
        const auto& catalog = node_.catalog();
        std::map<ExtentId, std::uint32_t> mine;
        for (const catalog::ClaimId claim : own) {
          const auto closure = catalog.ClaimClosure(claim);
          if (!closure) continue;  // ended meanwhile: it holds nothing
          for (const auto& [extent, generation] : closure->extents) {
            (void)generation;
            ++mine[extent];
          }
        }
        for (const ExtentId id : homes) {
          const auto view = catalog.Describe(id);
          if (!view || view->state != catalog::ExtentState::kResident || view->places != 1 ||
              view->registrations != 0) {
            continue;
          }
          const auto at = mine.find(id);
          if (view->claims > (at == mine.end() ? 0U : at->second)) continue;
          freed += view->descriptor.size.value();
          if (!SavedCurrent(*view)) writes += view->descriptor.size.value();
        }
        return {};
      },
      "sizing a spilled branch's blocks a fork alone keeps");
  if (!counted) return std::unexpected(counted.error());
  total.frees += freed;
  total.writes += writes;
  total.orphaned_writes += writes;
  return total;
}

SlotLifecycle::LiveBlockSets SlotLifecycle::LiveBlocksOf(std::uint32_t slot) const {
  LiveBlockSets out;
  if (slot >= slots_.size()) return out;
  const Slot& s = slots_[slot];
  if (s.spilled || !Usable(s)) return out;
  for (const Stage& stage : s.stages) {
    const std::vector<ExtentId> mapped = stage.live->mapped_blocks();
    for (const ExtentId id : stage.live->extents()) {
      if (stage.live->Locate(id)) {
        out.own.push_back(id);
      }
    }
    out.mapped.insert(out.mapped.end(), mapped.begin(), mapped.end());
  }
  std::ranges::sort(out.own);
  out.own.erase(std::ranges::unique(out.own).begin(), out.own.end());
  std::ranges::sort(out.mapped);
  out.mapped.erase(std::ranges::unique(out.mapped).begin(), out.mapped.end());
  return out;
}
std::uint64_t SlotLifecycle::spill_file_bytes(std::uint32_t slot) const {
  const Slot& s = slots_.at(slot);
  if (s.spilled) return 0;
  std::uint64_t total = 0;
  for (const Stage& stage : s.stages) total += stage.live->extents().size() * kPagedExtent;
  return total;
}

// ------------------------------------------------------------------ closures

Status SlotLifecycle::SetDrafterDeferred(bool deferred) {
  if (!bound_ || released_) return Refuse("slots are not bound");
  if (drafter_deferred_ == deferred) return {};
  const bool previous = drafter_deferred_;
  drafter_deferred_ = deferred;
  if (auto refreshed = RefreshClosures(); !refreshed) {
    drafter_deferred_ = previous;
    return refreshed;
  }
  return {};
}

Status SlotLifecycle::RefreshClosures(SlotMask protect) {
  places_clean_.reset();
  auto refreshed = node_.Call(
      [&]() -> Status {
        std::array<std::vector<ExtentId>, kMaxRequestSlots> extents;
        std::array<const std::vector<ExtentId>*, kMaxRequestSlots> of{};
        for (const Slot& slot : slots_) {
          if (slot.spilled) continue;  // in no closure until Restore
          for (const Stage& stage : slot.stages) {
            const auto live = stage.live->extents();
            extents[slot.index].insert(extents[slot.index].end(), live.begin(), live.end());
          }
          of[slot.index] = &extents[slot.index];
        }
        auto closures = cohort_.Build(node_.catalog(), shared_, of, protect);
        if (!closures) return std::unexpected(closures.error());
        everything_ = std::move(closures->everything);
        fence_ = std::move(closures->fence);
        if (drafter_deferred_ && !drafter_weight_extents_.empty()) {
          std::vector<ExtentId> target_shared;
          target_shared.reserve(shared_.size());
          for (const ExtentId ext : shared_) {
            if (!std::ranges::binary_search(drafter_weight_extents_, ext)) {
              target_shared.push_back(ext);
            }
          }
          auto target = cohort_.Build(node_.catalog(), target_shared, of, protect);
          if (!target) return std::unexpected(target.error());
          target_everything_ = std::move(target->everything);
          execution_ = std::move(target->execution);
        } else {
          target_everything_ = {};
          execution_ = std::move(closures->execution);
        }
        execution_.revision = catalog::Closure::NextRevision();
        for (Slot& slot : slots_) slot.fence = std::move(closures->slot_fences[slot.index]);
        return {};
      },
      "refreshing the slots' closures");
  const auto states = AllStates();
  if (!refreshed) {
    cohort_.Fault(states);
    return refreshed;
  }
  auto held = cohort_.Hold(node_, stream_, execution_, states);
  if (held) LLMP_INVARIANT_PASS(ResidencyPass(std::nullopt));
  return held;
}

Status SlotLifecycle::KeepFor(const Slot& slot, catalog::Closure& keep,
                              std::span<const PendingMove> pending) {
  std::vector<ExtentId> ids;
  for (const auto& [id, generation] : execution_.extents) {
    (void)generation;
    ids.push_back(id);
  }
  for (const Stage& stage : slot.stages) {
    const auto live = stage.live->extents();
    ids.insert(ids.end(), live.begin(), live.end());
  }
  for (const PendingMove& move : pending) {
    const auto old = move.from->extents();
    ids.insert(ids.end(), old.begin(), old.end());
  }
  return node_.Call(
      [&]() -> Status {
        auto of = node_.catalog().ClosureOfExtents(ids);
        if (!of) return Refuse("slot state is no longer cataloged");
        keep = std::move(*of);
        return {};
      },
      "describing a slot's protected state");
}

void SlotLifecycle::InvalidateReserved(Slot& slot) {
  for (Stage& stage : slot.stages) {
    stage.reserved_through = 0;
    stage.reserved_align = 0;
  }
}

void SlotLifecycle::Quarantine(Slot& slot) {
  InvalidateReserved(slot);
  for (Stage& stage : slot.stages) {
    stage.live->Quarantine();
  }
}

void SlotLifecycle::QuarantineOwners(std::span<const std::uint32_t> indices) {
  for (const auto index : indices) {
    base::Check(index < slots_.size(), "quarantined owner is admitted");
    Quarantine(slots_[index]);
  }
}

void SlotLifecycle::Fault() { cohort_.Fault(AllStates()); }

void SlotLifecycle::CheckFailedJob() {
  const auto states = AllStates();
  cohort_.CheckFailedJob(node_, stream_, execution_, states);
}

Status SlotLifecycle::ResetSlot(Slot& slot) {
  InvalidateReserved(slot);
  slot.spilled = false;
  slot.positions = 0;
  slot.state_refused = false;
  slot.restoring.reset();
  slot.restore_needed.clear();
  slot.restored_bytes.clear();
  for (Stage& stage : slot.stages) stage.adopted.clear();
  return {};
}

// ---------------------------------------------------------------------- verbs

Status SlotLifecycle::CheckActive(std::uint32_t index) const {
  return Ready(index, /*within_restore=*/false);
}

Status SlotLifecycle::Ready(std::uint32_t index, bool within_restore) const {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  const Slot& slot = **found;
  if (!bound_ || slot.spilled) return Refuse(std::format("slot {} is not ready", index));
  // Between a checkpoint restore's Prepare and Complete the state is part
  // old, part checkpoint: only the restore's own copies and completion.
  if (slot.restoring && !within_restore) {
    return Refuse(std::format("slot {} is mid-restore: complete it first", index));
  }
  if (auto active = cohort_.Check(node_, stream_, index); !active) return active;
  for (const Stage& stage : slot.stages) {
    if (auto usable = stage.live->Usable(); !usable) return usable;
  }
  return {};
}

Status SlotLifecycle::SelectSlots(std::span<const std::uint32_t> slots) {
  if (!bound_ || released_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  auto mask = cohort_.MaskOf(slots);
  if (!mask) return std::unexpected(mask.error());
  for (const Slot& slot : slots_) {
    if ((*mask & (SlotMask{1} << slot.index)) != 0) continue;
    // A cold kept peer owns only its hydration ticket, not active work.
    // It may remain unselected until that peer's own request restores it.
    if (slot.restoring || Borrowed(slot) || verify_pending(slot.index)) {
      return Refuse(std::format(
          "selection cannot drop slot {}: a restore, borrow or verify still needs it", slot.index));
    }
  }
  // An unchanged selection within an open request keeps its closure; state
  // growth, clears and restores still refresh it.
  if (*mask == cohort_.active() && node_.InRequest(stream_)) return {};
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), false);
        !ok) {
      return ok;
    }
  }
  cohort_.Select(*mask);
  return RefreshClosures();
}

Status SlotLifecycle::Clear(std::uint32_t index) { return ClearMany({&index, 1}); }

Status SlotLifecycle::ClearMany(std::span<const std::uint32_t> indices) {
  if (indices.empty()) return {};
  SlotMask retiring = 0;
  for (const auto index : indices) {
    auto found = Find(index);
    if (!found) return std::unexpected(found.error());
    const auto bit = SlotMask{1} << index;
    if (retiring & bit) return Refuse("duplicate slot in clear");
    retiring |= bit;
    if (Borrowed(**found) || verify_pending(index))
      return Refuse("state cannot clear while borrowed or while a verify awaits its Accept");
    if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
    if (auto active = cohort_.Check(node_, stream_, index); !active) return active;
  }
  if (options_.before_content_change) {
    for (const auto index : indices)
      if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  // Keep every lease until the last zeroing job has completed. A failed
  // job makes earlier zeroed owners unusable as well, even before discard.
  std::vector<SlotMask> keep(options_.stages.size());
  for (const auto index : indices) {
    auto& slot = slots_[index];
    if (options_.invalidate) options_.invalidate(index);
    if (options_.content_changed) options_.content_changed(index);
    for (Stage& stage : slot.stages) stage.track.Lost();
    if (slot.spilled) continue;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      auto zeroed = slot.stages[s].live->ZeroForReuse(node_, slot.fence, stream_);
      if (!zeroed) {
        QuarantineOwners(indices);
        CheckFailedJob();
        return std::unexpected(zeroed.error());
      }
      if (*zeroed) keep[s] |= SlotMask{1} << index;
    }
  }
  if (auto others = RefreshClosures(cohort_.active() & ~retiring); !others) return others;
  Status result;
  for (const auto index : indices) {
    auto& slot = slots_[index];
    InvalidateReserved(slot);
    const auto unmapped = CaptureMapped(slot);
    Status cleared;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      auto discarded =
          slot.stages[s].live->DiscardGrowingState(node_, (keep[s] & (SlotMask{1} << index)) != 0);
      if (!discarded && cleared) cleared = discarded;
    }
    // Blocks others hold stay where they are, in the old region (R3e2):
    // this slot's next conversation grows in another, or (that cheaper, or
    // the move refused) their sharers copy them. Best effort: a slot whose
    // sharers' copies failed keeps them detached, and growth over them
    // refuses until their holders end.
    if (cleared) std::ignore = MoveOffHeld(slot, retiring);
    if (cleared) cleared = ResetSlot(slot);
    // M6 F79: best effort once reset; clean orphaned blocks only (no
    // uncharged write-back on an active slot's Clear).
    if (cleared && !unmapped.empty()) {
      std::ignore = ReleaseOrphanedHomes(index, unmapped, /*may_write=*/false);
    }
    if (!cleared) {
      Quarantine(slot);
      if (result) result = std::move(cleared);
    }
  }
  // What this slot held of retired regions may have been the last holder.
  for (std::size_t s = 0; s < pool_.size(); ++s) {
    if (!pool_[s].empty()) CollectRetired(s);
  }
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  return result;
}

Status SlotLifecycle::ClearIdle(std::uint32_t index, bool may_write) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  // Leased by the request open on the stream: cleared within it (Clear).
  if (held(index)) return Refuse("active slot is cleared within its own request");
  if (Borrowed(slot) || verify_pending(index)) {
    return Refuse("state cannot clear while borrowed or while a verify awaits its Accept");
  }
  slot.state_refused = false;
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  if (options_.invalidate) options_.invalidate(index);
  if (options_.content_changed) options_.content_changed(index);
  // Outside the stream's lease, which keeps protecting every active state;
  // the catalog refuses the discard if anything still holds or operates on
  // this state's extents (LiveState::DiscardGrowingState).
  InvalidateReserved(slot);
  const auto unmapped = CaptureMapped(slot);
  Status cleared;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    if (options_.stages[s].layout.bytes == 0) continue;
    auto discarded = slot.stages[s].live->DiscardGrowingState(node_);
    slot.stages[s].track.Lost();
    if (!discarded && cleared) cleared = discarded;
  }
  if (cleared) std::ignore = MoveOffHeld(slot);  // as Clear's
  if (cleared) cleared = ResetSlot(slot);
  // M6 F79: best effort once the slot itself is discarded and reset — a
  // failure on another slot's spill file must not mark this reset slot
  // dirty or abort a swap/reclaim. Clean blocks are always released
  // unwritten; dirty blocks are written back only when `may_write` is true
  // (accounted for by the caller under D-055).
  if (cleared && !unmapped.empty()) {
    std::ignore = ReleaseOrphanedHomes(index, unmapped, may_write);
  }
  for (std::size_t s = 0; s < pool_.size(); ++s) {
    if (!pool_[s].empty()) CollectRetired(s);
  }
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  return cleared;
}

void SlotLifecycle::SplitForSpill(std::uint32_t index, std::size_t s,
                                  std::vector<ExtentId>& written,
                                  std::vector<ExtentId>& unchanged) const {
  const Slot& slot = slots_.at(index);
  const Stage& stage = slot.stages.at(s);
  std::vector<Range> changed = stage.track.written;
  bool known = stage.track.on_disk;
  if (known && stage.track.written_from != SpillTrack::kUnwritten) {
    // What writes from that position may change: the contract's mutable
    // ranges from it (a turn checkpoint's).
    auto writes = model::CheckpointWrites(
        options_.stages[s].layout,
        std::min(stage.track.written_from, options_.stages[s].layout.context));
    if (writes) {
      const auto ranges = AsRanges(*writes);
      changed.insert(changed.end(), ranges.begin(), ranges.end());
    } else {
      known = false;
    }
  }
  if (!known) {
    const auto all = stage.live->extents();
    written.insert(written.end(), all.begin(), all.end());
    return;
  }
  stage.live->SplitExtents(changed, written, unchanged);
}

Status SlotLifecycle::Spill(std::uint32_t index) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (slot.restoring) return Refuse("restore must complete before spill");
  if (Borrowed(slot)) return Refuse("borrowed state cannot spill");
  if (slot.spilled) return {};
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, true); !ok) return ok;
  }
  for (const Stage& stage : slot.stages) {
    if (auto usable = stage.live->Usable(); !usable) return usable;
    if (auto settled = stage.live->AwaitingAccept(); !settled) return settled;
  }
  if (std::ranges::all_of(slot.stages, [](const Stage& s) { return s.live->extents().empty(); })) {
    return {};  // nothing initialized: nothing to spill
  }
  // Until R5's block-granular spill (D-146): blocks mapped from other
  // branches are made private first and written back with the rest; own
  // blocks other holders keep stay resident, left to them.
  // The copies run as jobs of their own, so the cohort's held request ends
  // first (as a growing state's Clear ends it); the next step opens one.
  std::vector<std::vector<ExtentId>> unmapped(slot.stages.size());
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    Stage& stage = slot.stages[s];
    if (!stage.live->aliased()) continue;
    unmapped[s] = stage.live->mapped_blocks();
    if (options_.before_unshare) options_.before_unshare(index);
    if (node_.InRequest(stream_)) {
      if (auto ended = node_.EndRequest(stream_); !ended) return ended;
    }
    if (auto unshared = stage.live->Unshare(node_, stream_, &stage.track); !unshared) {
      return unshared;
    }
  }
  // M6 R5b2e (an R5b2a residual): a block this slot mapped from a spilled
  // branch was left resident by that branch's spill to this slot's place
  // (LeaveShared); unmapped now, one no other holder keeps is written back
  // to its home's spill file and released, never left resident with no
  // holder.
  if (auto released = ReleaseOrphanedHomes(index, unmapped, /*may_write=*/true); !released) {
    return released;
  }
  std::vector<std::vector<ExtentId>> written(slot.stages.size());
  std::vector<std::vector<ExtentId>> unchanged(slot.stages.size());
  std::vector<std::vector<Range>> left(slot.stages.size());  // changed, not written back
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    SplitForSpill(index, s, written[s], unchanged[s]);
    if (auto kept = slot.stages[s].live->LeaveShared(node_, written[s], unchanged[s], left[s]);
        !kept) {
      return kept;
    }
  }
  // Out of every closure first, so the held request no longer leases it
  // (its peers stay protected); then written back and released. A restore
  // or commit a verify still owes stays owed: its snapshot is runtime
  // memory, not spilled.
  InvalidateReserved(slot);
  slot.spilled = true;
  if (auto refreshed = RefreshClosures(); !refreshed) {
    slot.spilled = false;
    return refreshed;
  }
  // Spilled from here, written back whole or not. Its logical cells remain.
  if (options_.invalidate) options_.invalidate(index);
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    // Only what changed since the spill file last held it is written; the
    // rest is released with the file's copy kept (the catalog checks the
    // place saved its current generation).
    for (const auto& [extents, same] :
         {std::pair{&written[s], false}, std::pair{&unchanged[s], true}}) {
      if (extents->empty()) continue;
      if (auto evicted = node_.Evict(*extents, {.unchanged = same}); !evicted) {
        // Some extents written back, others not: still spilled, so Restore
        // brings back whichever are not resident.
        slot.stages[s].track.Lost();
        return evicted;
      }
    }
    // An empty stage's file holds nothing either. What was left to other
    // holders unwritten stays behind it, recorded as written since.
    FileHolds(Settled(slot), slot.stages[s].track);
    if (slot.stages[s].track.on_disk) slot.stages[s].track.Wrote(left[s]);
  }
  LLMP_INVARIANT_PASS(ResidencyPass(index));
  return {};
}

std::vector<ExtentId> SlotLifecycle::SpilledHomes(
    std::uint32_t index, std::span<const std::vector<ExtentId>> mapped) const {
  std::vector<ExtentId> homes;
  for (std::size_t s = 0; s < mapped.size(); ++s) {
    for (const ExtentId id : mapped[s]) {
      // Its home: an own extent (any region) of the same stage in another
      // slot that is spilled (a live branch's blocks are its own to keep).
      for (const Slot& other : slots_) {
        if (other.index == index || !other.spilled || s >= other.stages.size()) continue;
        if (other.stages[s].live->Locate(id)) {
          homes.push_back(id);
          break;
        }
      }
    }
  }
  return homes;
}

std::vector<std::vector<ExtentId>> SlotLifecycle::CaptureMapped(const Slot& slot) const {
  std::vector<std::vector<ExtentId>> out;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    if (options_.stages[s].layout.bytes == 0 || !slot.stages[s].live->aliased()) continue;
    if (out.empty()) out.resize(slot.stages.size());
    out[s] = slot.stages[s].live->mapped_blocks();
  }
  return out;
}

Status SlotLifecycle::ReleaseOrphanedHomes(std::uint32_t index,
                                           std::span<const std::vector<ExtentId>> unmapped,
                                           bool may_write) {
  struct Home {
    ExtentId id;
    Slot* owner;
    std::size_t stage;
    Range range;
  };
  std::vector<Home> homes;
  for (std::size_t s = 0; s < unmapped.size(); ++s) {
    for (const ExtentId id : unmapped[s]) {
      for (Slot& other : slots_) {
        if (other.index == index || !other.spilled || s >= other.stages.size()) continue;
        if (const auto at = other.stages[s].live->Locate(id)) {
          homes.push_back({.id = id,
                           .owner = &other,
                           .stage = s,
                           .range = {.region = at->first,
                                     .offset = at->second * kPagedExtent,
                                     .bytes = kPagedExtent}});
          break;
        }
      }
    }
  }
  if (homes.empty()) return {};
  // Only one nothing holds any more (no claim, place, lease or
  // registration) and still resident, released to the place its home's
  // spill file keeps for it: a block the file holds (its home unchanged
  // since the file saved it: a spilled branch writes nothing, and a fork
  // copies a shared block before it writes it, never in place) is released
  // unchanged, written by no one; one its home's spill left unsaved
  // (changed since, LeaveShared) is written back only when `may_write` is
  // true (caller accounted for it under D-055). Sized alike (SizeSpill).
  std::vector<ExtentId> clean;
  std::vector<ExtentId> dirty_ids;
  std::vector<Home> dirty;
  auto checked = node_.Call(
      [&]() -> Status {
        const auto& catalog = node_.catalog();
        for (const Home& home : homes) {
          const auto view = catalog.Describe(home.id);
          if (!view || view->state != catalog::ExtentState::kResident || view->places != 0 ||
              view->claims != 0 || view->leases != 0 || view->registrations != 0) {
            continue;
          }
          if (SavedCurrent(*view)) {
            clean.push_back(home.id);
          } else if (may_write) {
            dirty_ids.push_back(home.id);
            dirty.push_back(home);
          }
        }
        return {};
      },
      "finding a spilled branch's blocks no holder keeps");
  if (!checked) return checked;
  if (!clean.empty()) {
    if (auto evicted = node_.Evict(clean, {.unchanged = true}); !evicted) return evicted;
  }
  if (!dirty_ids.empty()) {
    if (auto evicted = node_.Evict(dirty_ids, {.unchanged = false}); !evicted) {
      for (const Home& home : dirty) home.owner->stages[home.stage].track.Lost();
      return evicted;
    }
    for (const Home& home : dirty) home.owner->stages[home.stage].track.ClearWritten(home.range);
  }
  return {};
}

Status SlotLifecycle::ReleaseSpillFiles(std::uint32_t index) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (slot.spilled || slot.restoring) return Refuse("a spilled state's files hold it");
  if (Borrowed(slot) || verify_pending(index)) {
    return Refuse("state cannot change files while borrowed or while a verify awaits its Accept");
  }
  for (Stage& stage : slot.stages) {
    // Lost first: whatever the release leaves, the next spill writes whole.
    stage.track.Lost();
    if (auto released = stage.live->ReleaseSpillFile(node_); !released) return released;
  }
  return {};
}

Status SlotLifecycle::Restore(std::uint32_t index) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  slot.state_refused = false;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (!Usable(slot)) return Refuse("quarantined state cannot restore");
  if (slot.restoring) return Refuse("restore must complete before a disk restore");
  if (!slot.spilled) return {};
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  // Stages spilled here: read back at the generations they were written at
  // (invariant 4), under the budget. Their spill files still hold them as
  // they are, if the spill completed (SpillTrack).
  std::vector<ExtentId> spilled;
  for (const Stage& stage : slot.stages) {
    if (!stage.adopted.empty()) continue;
    const auto extents = stage.live->extents();
    spilled.insert(spilled.end(), extents.begin(), extents.end());
  }
  if (!spilled.empty()) {
    catalog::Closure closure;
    if (auto described = node_.Call(
            [&]() -> Status {
              auto of = node_.catalog().ClosureOfExtents(spilled);
              if (!of) return Refuse("spilled state is no longer cataloged");
              closure = std::move(*of);
              return {};
            },
            "describing a spilled state");
        !described) {
      return described;
    }
    scheduler::AcquireReport report;
    bool over_budget = false;
    if (auto acquired = node_.Acquire(closure, report, "restoring a spilled state", &over_budget);
        !acquired) {
      slot.state_refused = over_budget && Usable(slot);
      return acquired;
    }
  }
  // Stages kept from the process before (D-105): their first load reads
  // them from the named spill file, each beside the execution closure and
  // the slot's other stages; a clean refusal leaves the slot spilled.
  for (Stage& stage : slot.stages) {
    if (stage.adopted.empty()) continue;
    catalog::Closure keep;
    if (auto described = KeepFor(slot, keep); !described) return described;
    bool over_budget = false;
    if (auto used = stage.live->Use(node_, stage.adopted, &keep, &over_budget); !used) {
      if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
      slot.state_refused = over_budget && Usable(slot);
      return std::unexpected(used.error());
    }
    stage.adopted.clear();
    FileHolds(Settled(slot), stage.track);  // read from its file
  }
  slot.spilled = false;
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  return {};
}

Status SlotLifecycle::ReserveStateThrough(std::uint32_t index, std::uint32_t positions,
                                          std::uint32_t read_align, std::size_t stage) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (stage >= options_.stages.size()) return Refuse(std::format("no stage {}", stage));
  if (slot.restoring) return Refuse("restore must complete before state growth");
  const auto grows = [&](std::size_t s) { return stage == 0 || s == stage; };
  if (verify_pending(index)) {
    return Refuse("state cannot grow while borrowed or while a verify awaits its Accept");
  }
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    if (grows(s) && slot.stages[s].borrows != 0) {
      return Refuse("state cannot grow while borrowed or while a verify awaits its Accept");
    }
  }
  slot.state_refused = false;
  if (auto active = CheckActive(index); !active) return active;
  // Fast path: every grown stage already proved backing through at least
  // `positions` at this alignment (and no async preparation or quarantine is
  // pending), so `UsedThrough` + `LiveState::Use` would allocate and return
  // false.
  if (positions <= options_.stages[stage].layout.context) {
    bool already_reserved = true;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (!grows(s)) continue;
      const std::uint32_t align = s == stage && read_align != 0 ? read_align : this->read_align(s);
      const model::StateLayoutDerived& layout = options_.stages[s].layout;
      const std::uint32_t pos = s == stage ? positions : std::min(positions, layout.context);
      const Stage& st = slot.stages[s];
      if (st.live->quarantined() || st.live->preparation_active() || st.reserved_align == 0 ||
          st.reserved_align != align || pos > st.reserved_through) {
        already_reserved = false;
        break;
      }
    }
    if (already_reserved) return {};
  }
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  const std::vector<std::size_t> grown = GrownBy(stage);
  // The step's stage at its reads' alignment; any other stage it writes at
  // its own, through its own context at most.
  std::vector<std::vector<Range>> ranges(slot.stages.size());
  for (const std::size_t s : grown) {
    const std::uint32_t align = s == stage && read_align != 0 ? read_align : this->read_align(s);
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    auto used = model::UsedThrough(
        layout, s == stage ? positions : std::min(positions, layout.context), align);
    if (!used) return std::unexpected(used.error());
    ranges[s] = AsRanges(*used);
  }
  bool grew = false;
  bool over_budget = false;
  Status failed;
  for (const std::size_t s : grown) {
    if (!failed) break;
    // A later stage grows beside an earlier one's fresh extents, which the
    // execution closure does not hold yet.
    catalog::Closure keep;
    const catalog::Closure* protect = &execution_;
    if (grew) {
      if (auto described = KeepFor(slot, keep); !described) {
        failed = described;
        break;
      }
      protect = &keep;
    }
    auto used = slot.stages[s].live->Use(node_, ranges[s], protect, &over_budget);
    if (!used) {
      failed = std::unexpected(used.error());
    } else {
      grew = grew || *used;
    }
  }
  // Even a partial clean refusal may have initialized fresh extents.
  if (!failed || grew) {
    if (auto refreshed = RefreshClosures(); !refreshed) {
      Quarantine(slot);
      return Refuse(std::format("state growth{}; {}",
                                failed ? std::string() : ": " + failed.error(), refreshed.error()));
    }
  }
  if (!failed) {
    // Only a clean refusal that left the state usable and the cohort
    // healthy may be retried once leased state is freed.
    slot.state_refused = over_budget && Usable(slot);
    return failed;
  }
  for (const std::size_t s : grown) {
    const std::uint32_t align = s == stage && read_align != 0 ? read_align : this->read_align(s);
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    const std::uint32_t pos = s == stage ? positions : std::min(positions, layout.context);
    Stage& st = slot.stages[s];
    if (st.reserved_align == align) {
      st.reserved_through = std::max(st.reserved_through, pos);
    } else {
      st.reserved_align = align;
      st.reserved_through = pos;
    }
  }
  return {};
}

std::expected<bool, std::string> SlotLifecycle::PrepareThrough(std::uint32_t index,
                                                               std::uint32_t positions,
                                                               std::uint32_t read_align,
                                                               std::size_t stage) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  const Slot& slot = **found;
  if (stage >= options_.stages.size()) return Refuse(std::format("no stage {}", stage));
  const std::vector<std::size_t> grown = GrownBy(stage);
  // Preparation overlaps the current job only on a threaded node.
  if (!node_.threaded() || slot.restoring || verify_pending(index) || !Usable(slot) ||
      std::ranges::any_of(grown, [&](std::size_t s) { return slot.stages[s].borrows != 0; })) {
    return false;
  }
  if (auto active = CheckActive(index); !active) return false;
  bool submitted = false;
  for (const std::size_t s : grown) {
    const std::uint32_t align = s == stage && read_align != 0 ? read_align : this->read_align(s);
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    auto used = model::UsedThrough(
        layout, s == stage ? positions : std::min(positions, layout.context), align);
    if (!used) return std::unexpected(used.error());
    const auto ranges = AsRanges(*used);
    auto prepared = slot.stages[s].live->Prepare(node_, ranges);
    if (!prepared) return std::unexpected(prepared.error());
    submitted = submitted || *prepared;
  }
  return submitted;
}

Status SlotLifecycle::FinishPreparations(bool cancel) {
  Status first;
  for (Slot& slot : slots_) {
    for (Stage& stage : slot.stages) {
      if (auto finished = stage.live->FinishPreparation(cancel); !finished && first) {
        first = std::unexpected(finished.error());
      }
    }
  }
  return first;
}

std::expected<std::vector<Range>, std::string> SlotLifecycle::CheckpointRanges(
    std::uint32_t index, std::uint32_t positions) const {
  if (auto active = CheckActive(index); !active) return std::unexpected(active.error());
  const Slot& slot = slots_[index];
  if (slot.restoring || verify_pending(index) || owed(index)) {
    return Refuse("checkpoint needs a settled state: no restore or verify pending");
  }
  std::vector<Range> out;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    auto writes = model::CheckpointWrites(options_.stages[s].layout,
                                          std::min(positions, options_.stages[s].layout.context));
    if (!writes) return std::unexpected(writes.error());
    auto pages = CheckpointPages(slot.stages[s].live->used_ranges(), AsRanges(*writes));
    if (!pages) return std::unexpected(pages.error());
    for (Range& page : *pages) {
      page.region = s;
      out.push_back(page);
    }
  }
  return out;
}

std::expected<std::vector<Range>, std::string> SlotLifecycle::MutableCheckpointRanges(
    std::uint32_t index, std::uint32_t positions) const {
  if (auto active = CheckActive(index); !active) return std::unexpected(active.error());
  const Slot& slot = slots_[index];
  if (slot.restoring || verify_pending(index) || owed(index)) {
    return Refuse("checkpoint needs a settled state: no restore or verify pending");
  }
  std::vector<Range> out;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    auto writes = model::CheckpointWrites(options_.stages[s].layout,
                                          std::min(positions, options_.stages[s].layout.context));
    if (!writes) return std::unexpected(writes.error());
    auto ranges = CheckpointMutableRanges(slot.stages[s].live->used_ranges(), AsRanges(*writes));
    if (!ranges) return std::unexpected(ranges.error());
    for (Range& r : *ranges) {
      r.region = s;
      out.push_back(r);
    }
  }
  return out;
}

Status SlotLifecycle::ValidateFootprint(std::uint32_t positions,
                                        std::span<const Range> footprint) const {
  std::size_t previous_stage = 0;
  std::uint64_t previous_end = 0;
  for (const Range& r : footprint) {
    if (r.region >= options_.stages.size()) return Refuse("restored footprint names no stage");
    const std::uint64_t bytes = options_.stages[r.region].layout.bytes;
    if (r.offset >= bytes || r.offset % kPagedExtent != 0 ||
        r.bytes != std::min(kPagedExtent, bytes - r.offset) || r.region < previous_stage ||
        (r.region == previous_stage && r.offset < previous_end)) {
      return Refuse("restored footprint is not an ordered initialized extent set");
    }
    previous_stage = r.region;
    previous_end = r.offset + r.bytes;
  }
  if (positions == 0) {
    if (!footprint.empty()) return Refuse("empty restore has backing");
    return {};
  }
  for (std::size_t s = 0; s < options_.stages.size(); ++s) {
    const auto& layout = options_.stages[s].layout;
    if (s == 0 && positions > layout.context) return Refuse("restored positions pass the context");
    const std::uint32_t stage_positions = std::min(positions, layout.context);
    auto needed = model::UsedThrough(layout, stage_positions);
    if (!needed) return std::unexpected(needed.error());
    for (const auto& r : *needed) {
      if (r.bytes == 0) continue;
      for (std::uint64_t e = r.offset / kPagedExtent; e <= (r.offset + r.bytes - 1) / kPagedExtent;
           ++e) {
        if (std::ranges::none_of(footprint, [&](const Range& got) {
              return got.region == s && got.offset / kPagedExtent == e;
            })) {
          return Refuse("restored footprint does not fund its completed positions");
        }
      }
    }
  }
  return {};
}

Status SlotLifecycle::PrepareRestore(std::uint32_t index, std::uint32_t positions,
                                     std::span<const Range> footprint,
                                     std::string_view source_layout, bool full_footprint,
                                     bool mutable_ranges, std::span<const Range> needed_override) {
  if (source_layout.empty() || source_layout != kept_layout_id_) {
    return Refuse("checkpoint source layout differs");
  }
  if (auto valid = ValidateFootprint(positions, footprint); !valid) return valid;
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  // A restore or commit a verify still owes would run after the restore,
  // over the checkpoint's bytes (or into its dropped tail): settled first.
  if (Borrowed(slot) || verify_pending(index) || owed(index)) {
    return Refuse(
        "state cannot restore while borrowed or while a verify awaits its Accept or owes a "
        "restore or commit");
  }
  if (auto active = CheckActive(index); !active) return active;
  if (slot.restoring) return Refuse("restore is already pending");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  // D-146: marks whose holders all ended cleared first. A stage that still
  // shares below what the restore writes (every extent for a full one;
  // from its count on otherwise: a block shareable at n is one no write
  // from n changes) moves off to another region (R3e2), its shared blocks
  // left where they are for their other holders, never copied by them.
  // The old region stays whole until the restore's growth is granted
  // (R3e2b): any refusal before then moves the slot back, its state as it
  // was (a capacity refusal one to retry); only a move that cannot be
  // undone loses it (quarantined, recomputed).
  std::vector<PendingMove> pending;
  bool rebound = false;
  bool over_budget = false;
  // The moves undone (false: not possible, the state lost).
  const auto undo = [&]() { return pending.empty() || UndoMoves(slot, pending, rebound); };
  // The state lost: quarantined, what its runner derived from it forgotten.
  const auto lose = [&]() {
    Quarantine(slot);
    if (options_.invalidate) options_.invalidate(index);
    if (options_.content_changed) options_.content_changed(index);
  };
  {
    std::vector<std::size_t> reach;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      LiveState& live = *slot.stages[s].live;
      if (auto unhinted = live.Unhint(node_, stream_); !unhinted) return unhinted;
      if (live.may_share() &&
          (full_footprint ||
           std::min(positions, options_.stages[s].layout.context) < live.share_bound())) {
        reach.push_back(s);
      }
    }
    if (!reach.empty()) {
      if (auto ready = MoveForRestore(slot, reach, positions, footprint, full_footprint, pending,
                                      rebound, over_budget);
          !ready) {
        const bool kept = undo();
        slot.state_refused = kept && over_budget && Usable(slot);
        if (!kept) lose();
        return ready;
      }
    }
  }
  // Retain needs this destination unleased; every selected peer stays held.
  if (auto others = RefreshClosures(cohort_.active() & ~(SlotMask{1} << index)); !others) {
    if (!undo()) lose();
    return others;
  }
  slot.state_refused = false;
  // Every stage grown to the footprint first, so a clean refusal leaves the
  // state as it was (with fresh zero pages; a moved stage back in its old
  // region), and what its runner derived from it with it; only then the
  // newer tail dropped (and a moved stage's old region), which replaces it.
  bool described = true;
  const auto grow = [&]() -> Status {
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      catalog::Closure keep;
      if (auto kept = KeepFor(slot, keep, pending); !kept) {
        described = false;
        return kept;
      }
      if (auto used = slot.stages[s].live->Use(node_, OfStage(footprint, s), &keep, &over_budget);
          !used) {
        return std::unexpected(used.error());
      }
    }
    return {};
  };
  Status prepared = grow();
  // A whole restore keeps nothing of the old state, which it replaces: a
  // growth refused for room beside it makes the move final (the old
  // region's remainder released) and asks once more, as a restore that
  // never kept it would; refused again, the state is lost (recomputed).
  bool final_move = false;
  if (!prepared && described && over_budget && full_footprint && !pending.empty()) {
    CommitMoves(slot, pending);
    ++release_stats_.committed_to_fit;
    final_move = true;
    over_budget = false;
    prepared = grow();
  }
  if (!prepared) {
    const bool kept = undo();
    slot.state_refused = kept && described && !final_move && over_budget && Usable(slot);
    if (!slot.state_refused) Quarantine(slot);
  }
  if (!slot.state_refused && options_.invalidate) options_.invalidate(index);
  if (!slot.state_refused && options_.content_changed) options_.content_changed(index);
  if (prepared) {
    CommitMoves(slot, pending);
    InvalidateReserved(slot);
    for (Stage& stage : slot.stages) stage.track.Lost();
    for (std::size_t s = 0; s < slot.stages.size() && prepared; ++s) {
      prepared = slot.stages[s].live->Retain(node_, OfStage(footprint, s));
      if (!prepared) Quarantine(slot);
    }
  }
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  if (!prepared) return prepared;
  // What the checkpoint holds: the footprint's pages later positions could
  // have written (CheckpointRanges at its capture), or the complete footprint
  // for a full cross-branch restore.
  std::vector<Range> needed;
  if (full_footprint) {
    needed.assign(footprint.begin(), footprint.end());
  } else if (!needed_override.empty()) {
    needed.assign(needed_override.begin(), needed_override.end());
  } else {
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      const std::uint32_t stage_positions = std::min(positions, options_.stages[s].layout.context);
      auto writes = model::CheckpointWrites(options_.stages[s].layout, stage_positions);
      if (!writes) return std::unexpected(writes.error());
      auto pages = mutable_ranges
                       ? CheckpointMutableRanges(OfStage(footprint, s), AsRanges(*writes))
                       : CheckpointPages(OfStage(footprint, s), AsRanges(*writes));
      if (!pages) return std::unexpected(pages.error());
      for (Range& page : *pages) {
        page.region = s;
        needed.push_back(page);
      }
    }
  }
  slot.restore_needed = std::move(needed);
  slot.restored_bytes.assign(slot.restore_needed.size(), 0);
  slot.restoring = positions;
  return {};
}

Status SlotLifecycle::CompleteRestore(std::uint32_t index, std::uint32_t positions) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (verify_pending(index) || owed(index)) {
    return Refuse("a verify awaits its Accept or owes a restore or commit");
  }
  if (auto active = Ready(index, /*within_restore=*/true); !active) return active;
  if (!slot.restoring || *slot.restoring != positions) {
    return Refuse("restore completion differs from its checked metadata");
  }
  for (std::size_t i = 0; i < slot.restore_needed.size(); ++i) {
    if (slot.restored_bytes[i] != slot.restore_needed[i].bytes) {
      return Refuse("restore has not completed every checkpoint page");
    }
  }
  if (options_.invalidate) options_.invalidate(index);
  if (options_.content_changed) options_.content_changed(index);
  slot.positions = positions;
  slot.restoring.reset();
  slot.restore_needed.clear();
  slot.restored_bytes.clear();
  return {};
}

Status SlotLifecycle::CopyState(std::uint32_t index, void* pinned, std::span<const Range> ranges,
                                bool to_host, CopyRetirement* retirement,
                                const std::function<void()>& meanwhile) {
  if (retirement != nullptr) *retirement = CopyRetirement::kProven;
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (to_host == slot.restoring.has_value()) {
    return Refuse("copy direction differs from the restore state");
  }
  // Out, the bytes would not be the kept rows' state; in, a settle that
  // follows would overwrite the pages copied (and completion accept them).
  if (verify_pending(index) || owed(index)) {
    return Refuse("a verify awaits its Accept or owes a restore or commit");
  }
  if (!to_host && Borrowed(slot)) return Refuse("borrowed state cannot be overwritten");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, to_host); !ok) return ok;
  }
  if (auto active = Ready(index, /*within_restore=*/!to_host); !active) return active;
  for (const Range& r : ranges) {
    if (r.region >= slot.stages.size()) return Refuse("a copied range names no stage");
    const std::uint64_t stage_bytes = options_.stages[r.region].layout.bytes;
    if (r.bytes == 0 || r.offset >= stage_bytes || r.bytes > stage_bytes - r.offset) {
      return Refuse("a copied range is outside the stage's state bytes");
    }
  }
  if (!to_host) {
    if (auto recorded = RecordWrite(index, ranges); !recorded) return recorded;
    if (options_.invalidate) options_.invalidate(index);
    if (options_.content_changed) options_.content_changed(index);
  }
  // Packed in their order: each run of one stage's ranges is one copy.
  auto* host = static_cast<std::byte*>(pinned);
  Status copied;
  CopyRetirement completed = CopyRetirement::kProven;
  bool ran_meanwhile = false;
  auto once_meanwhile = [&]() {
    if (!ran_meanwhile && meanwhile) {
      ran_meanwhile = true;
      meanwhile();
    }
  };
  for (std::size_t at = 0; at < ranges.size() && copied;) {
    std::size_t end = at;
    std::uint64_t bytes = 0;
    std::vector<Range> run;
    while (end < ranges.size() && ranges[end].region == ranges[at].region) {
      run.push_back({.region = 0, .offset = ranges[end].offset, .bytes = ranges[end].bytes});
      bytes += ranges[end].bytes;
      ++end;
    }
    copied = slot.stages[ranges[at].region].live->Copy(
        node_, slot.fence, stream_, host, run, to_host, &completed,
        meanwhile ? std::function<void()>(once_meanwhile) : std::function<void()>{});
    host += bytes;
    at = end;
  }
  if (retirement != nullptr) *retirement = completed;
  if (!copied) {
    // A copy in may have written part of the state.
    if (!to_host) Quarantine(slot);
    CheckFailedJob();
    if (completed == CopyRetirement::kUnproven) Fault();
    return copied;
  }
  if (!to_host && slot.restoring) {
    // A checkpoint's pages are copied in order: each advances its page's
    // progress only from where it stands.
    for (std::size_t i = 0; i < slot.restore_needed.size(); ++i) {
      const Range& needed = slot.restore_needed[i];
      for (const Range& r : ranges) {
        const std::uint64_t at = needed.offset + slot.restored_bytes[i];
        if (r.region == needed.region && r.offset <= at && r.bytes > at - r.offset) {
          slot.restored_bytes[i] = std::min(needed.bytes, r.offset + r.bytes - needed.offset);
        }
      }
    }
  }
  return {};
}

void SlotLifecycle::CollectRetired(std::size_t stage) {
  for (auto& holder : pool_[stage]) {
    // A state no slot uses (a restore's self-fork whose discard of the old
    // region failed): released again, its held blocks detached.
    if (!holder->extents().empty()) std::ignore = holder->DiscardGrowingState(node_);
    // Best effort: a block still held, or an operation in flight on one,
    // stays for the next collection.
    if (holder->has_detached()) std::ignore = holder->CollectDetached(node_);
  }
  // Free regions beyond one for each slot that may move off shared state
  // (its state shares) are released (no fixed count, D-102): no graph
  // names them, since a moved slot's plans were rebound or dropped.
  std::size_t spare = static_cast<std::size_t>(std::ranges::count_if(
      slots_, [stage](const Slot& slot) { return slot.stages[stage].live->may_share(); }));
  auto& holders = pool_[stage];
  // One empty snapshot pack kept besides (R5b4): the next entry's snapshot
  // packs into it instead of making a region on its turn's first step.
  bool pack_kept = false;
  for (std::size_t i = 0; i < holders.size();) {
    LiveState& holder = *holders[i];
    const bool free = !holder.has_detached() && holder.extents().empty() && !holder.quarantined();
    if (free && holder.snapshot_pack() && !pack_kept) {
      pack_kept = true;
      ++i;
      continue;
    }
    if (!free || spare != 0) {
      if (free) --spare;
      ++i;
      continue;
    }
    if (!holder.kept_extents().empty() && !holder.DiscardGrowingState(node_)) {
      ++i;
      continue;
    }
    if (auto released = holder.ReleaseRegions(node_); !released) {
      // Refused as it was: kept. One no longer whole stays out of use,
      // released at teardown.
      if (!holder.quarantined()) {
        ++i;
        continue;
      }
      unusable_.push_back(std::move(holders[i]));
    }
    holders.erase(holders.begin() + static_cast<std::ptrdiff_t>(i));
  }
}

void SlotLifecycle::Retire(std::unique_ptr<LiveState> holder) {
  // Whatever state it has discarded first (a quarantined one's too: it is
  // released here, never used again), then its regions released, their
  // catalog proof the node's (PagedNode::ReleaseState). Kept for teardown
  // only where that is refused.
  if (holder->quarantined() || !holder->extents().empty() || !holder->kept_extents().empty()) {
    std::ignore = holder->DiscardGrowingState(node_);
  }
  if (holder->has_detached()) std::ignore = holder->CollectDetached(node_);
  if (auto released = holder->ReleaseRegions(node_); released) return;
  unusable_.push_back(std::move(holder));
}

std::expected<LiveState*, std::string> SlotLifecycle::FreeHolder(
    std::size_t stage, const std::filesystem::path& directory, std::size_t pack_extents) {
  // Packs hold whole blocks. A short layout may have no whole block at
  // all. Keep enlarged packs out of ordinary slot swaps (exact layout).
  const auto bytes = std::max(options_.stages[stage].layout.bytes, pack_extents * kPagedExtent);
  // A free holder: none of its blocks held, nothing used, no zero backing
  // kept (an adoption and a spill file's replacement start empty).
  CollectRetired(stage);
  LiveState* free = nullptr;
  for (auto& holder : pool_[stage]) {
    if (holder->bytes(0) != bytes || holder->has_detached() || !holder->extents().empty()) continue;
    if (!holder->kept_extents().empty() || holder->quarantined()) {
      if (!holder->DiscardGrowingState(node_)) continue;
    }
    free = holder.get();
    break;
  }
  // An empty snapshot pack is any free region again (R5b4).
  if (free != nullptr) free->set_snapshot_pack(false);
  if (free == nullptr) {
    // Another region: a virtual reservation (no memory until used), its
    // own spill file, its places pinned as the slots' are at registration.
    auto made = std::make_unique<LiveState>(options_.model);
    if (auto added = made->AddGrowing(
            node_,
            std::format("{} {} state region {}", options_.model, options_.stages[stage].name,
                        options_.slots + pool_[stage].size()),
            bytes, owner_);
        !added) {
      // Its reservation, where the node kept one it could not take back,
      // released again or kept for teardown.
      Retire(std::move(made));
      return std::unexpected(added.error());
    }
    const LiveState::SpillPlace unnamed{
        .directory = directory.empty() ? options_.spill_directory : directory,
        .dir = -1,
        .name = {},
        .keep = false};
    // A region that failed to register or pin is never used: released
    // (its sources and pins forgotten with its extents), so repeated
    // refusals accumulate nothing.
    if (auto registered = made->RegisterSpill(node_, unnamed); !registered) {
      Retire(std::move(made));
      return std::unexpected(registered.error());
    }
    const std::vector<ExtentId> reserved = made->reserved_extents();
    if (auto pinned = node_.WithScheduler(
            [&]() -> Status {
              if (auto p = node_.scheduler().PinPlaces(reserved); !p) {
                return Refuse(std::format("pinning a state region's places: {}",
                                          scheduler::ToString(p.error())));
              }
              return {};
            },
            "pinning a state region's places");
        !pinned) {
      Retire(std::move(made));
      return std::unexpected(pinned.error());
    }
    pool_[stage].push_back(std::move(made));
    free = pool_[stage].back().get();
  }
  return free;
}

std::expected<LiveState*, std::string> SlotLifecycle::MoveOff(Slot& slot, std::size_t stage,
                                                              LiveState::SpillPlace* name_later) {
  LiveState& live = *slot.stages[stage].live;
  if (Borrowed(slot) || live.preparing() || live.owed() || live.verify_rows() != 0) {
    return Refuse("a borrowed, preparing or verifying stage cannot move");
  }
  if (refuse_moves_) return Refuse("moves refused (a diagnostic)");
  const LiveState::SpillPlace place =
      options_.spill_place
          ? options_.spill_place(slot.index, static_cast<std::uint32_t>(stage))
          : LiveState::SpillPlace{
                .directory = options_.spill_directory, .dir = -1, .name = {}, .keep = false};
  auto holder = FreeHolder(stage, place.directory);
  if (!holder) return std::unexpected(holder.error());
  LiveState* free = *holder;
  // The runner first settles what binds the old addresses (no batch or
  // flight open, any pipelined step drained); a refusal moves nothing.
  if (options_.region_moving) {
    if (auto ready = options_.region_moving(slot.index); !ready) {
      return std::unexpected(ready.error());
    }
  }
  // A named place (D-105) follows the slot: the old region keeps its file
  // open, unnamed, the name's file as it was if the replacement fails.
  // Named later (a restore's move, R3e2b): the new file stays under its
  // temporary name until the caller commits the move (NameSpill) or undoes
  // it (ForgetSpillName), the name's file the old region's until then.
  if (name_later != nullptr) *name_later = place;
  if (place.dir >= 0) {
    if (auto replaced = free->ReplaceSpill(node_, place, /*rename=*/name_later == nullptr);
        !replaced) {
      // A holder whose sources changed in part (quarantined) is released,
      // never used again (a discard would make it look free).
      if (free->quarantined()) {
        auto& holders = pool_[stage];
        const auto at = std::ranges::find_if(
            holders, [free](const std::unique_ptr<LiveState>& h) { return h.get() == free; });
        if (at != holders.end()) {
          std::unique_ptr<LiveState> retired = std::move(*at);
          holders.erase(at);
          Retire(std::move(retired));
        }
      }
      return std::unexpected(replaced.error());
    }
  }
  if (auto swapped = live.SwapRegions(*free); !swapped) {
    // A file left under its temporary name (no pending move names it) is
    // removed: the holder a free region again.
    if (name_later != nullptr && place.dir >= 0) free->ForgetSpillName(place);
    return std::unexpected(swapped.error());
  }
  slot.stages[stage].track.Lost();
  InvalidateReserved(slot);
  places_clean_.reset();
  return free;
}

Status SlotLifecycle::MoveOffHeld(Slot& slot, SlotMask retiring) {
  Status moved;
  std::vector<std::size_t> held;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    LiveState& live = *slot.stages[s].live;
    if (!live.has_detached()) continue;
    // Holders that already let go: taken back in place, nothing moves.
    if (auto collected = live.CollectDetached(node_); !collected && moved) moved = collected;
    if (live.has_detached()) held.push_back(s);
  }
  if (held.empty()) return moved;
  // Always a move (R3e2, the owner's decision: it measured faster than
  // the sharers' copy in every cell timed, and costs no memory per
  // sharer); the copy only where a move is refused.
  bool stayed = false;
  bool any = false;
  for (const std::size_t s : held) {
    if (auto off = MoveOff(slot, s); !off) {
      if (moved) moved = std::unexpected(off.error());
      stayed = true;
    } else {
      any = true;
    }
  }
  // Its plans follow it to the new addresses (rebound, or dropped), once
  // for all its stages.
  if (any && options_.region_moved) options_.region_moved(slot.index);
  // A stage that could not move: the slots mapping its blocks copy them
  // (R3e1), so its next growth is not refused while they live.
  if (stayed) return ReleaseSharers(slot, retiring);
  ++release_stats_.moved;
  return moved;
}

Status SlotLifecycle::ReleaseSharers(Slot& slot, SlotMask retiring) {
  bool copied = false;
  bool held = false;
  Status failed;
  std::size_t copies = 0;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    LiveState& live = *slot.stages[s].live;
    if (!live.has_detached()) continue;
    if (auto collected = live.CollectDetached(node_); !collected) {
      if (failed) failed = collected;
      break;
    }
    if (!live.has_detached()) continue;
    std::vector<ExtentId> blocks = live.detached_extents();
    std::ranges::sort(blocks);
    // Retained entries' claims on them end (R5b2b: an entry outlives its
    // branch only in a region the branch moved off); the sharers mapping
    // them copy their own below.
    if (options_.release_claims) {
      options_.release_claims(blocks);
      if (auto collected = live.CollectDetached(node_); !collected) {
        if (failed) failed = collected;
        break;
      }
      if (!live.has_detached()) continue;
      blocks = live.detached_extents();
      std::ranges::sort(blocks);
    }
    for (Slot& other : slots_) {
      if (&other == &slot || other.spilled) continue;
      Stage& stage = other.stages[s];
      if (!stage.live->MapsAny(blocks)) continue;
      if (!copied) {
        if (options_.before_content_change) {
          if (auto ok =
                  options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), true);
              !ok) {
            return ok;  // nothing copied yet
          }
        }
        held = node_.InRequest(stream_);
        if (held) {
          if (auto ended = node_.EndRequest(stream_); !ended) return ended;
        }
        copied = true;
      }
      if (options_.before_unshare) {
        options_.before_unshare(static_cast<std::uint32_t>(&other - slots_.data()));
      }
      for (const ExtentId id : stage.live->extents()) copies += stage.live->Maps(id) ? 1 : 0;
      // Same addresses and bytes: its runner's derived state stays valid.
      // A failed copy loses that slot's state (quarantined), not the
      // others' copies: every sharer is still released.
      if (auto unshared = stage.live->Unshare(node_, stream_, &stage.track); !unshared) {
        InvalidateReserved(other);
        if (failed) failed = std::move(unshared);
      }
    }
    if (live.has_detached()) {
      if (auto collected = live.CollectDetached(node_); !collected && failed) failed = collected;
    }
  }
  if (!copied) return failed;
  // ClearMany still has owners to discard. Keep their leases released.
  auto refreshed = RefreshClosures(cohort_.active() & ~retiring);
  Reopen(held && refreshed.has_value(), "a cohort's request after its sharers' copies");
  if (failed && refreshed && copies != 0) ++release_stats_.copied;
  if (!refreshed) return refreshed;
  return failed;
}

Status SlotLifecycle::MoveForRestore(Slot& slot, std::span<const std::size_t> stages,
                                     std::uint32_t positions, std::span<const Range> footprint,
                                     bool whole, std::vector<PendingMove>& pending, bool& rebound,
                                     bool& over_budget) {
  // The adoption leases and copies on its own (no request open on its
  // stream); the held request opens again once it is done.
  const bool held = node_.InRequest(stream_);
  if (held) {
    if (auto ended = node_.EndRequest(stream_); !ended) return ended;
  }
  Status moved = [&]() -> Status {
    for (const std::size_t s : stages) {
      LiveState::SpillPlace place;
      // The file's standing (what a spill would write) goes back with the
      // old region if the move is undone; the new region's file has none.
      SpillTrack track = slot.stages[s].track;
      auto holder = MoveOff(slot, s, &place);
      if (!holder) return std::unexpected(holder.error());
      pending.push_back(
          {.stage = s, .from = *holder, .place = std::move(place), .track = std::move(track)});
      LiveState& old = **holder;
      LiveState& live = *slot.stages[s].live;
      const model::StateLayoutDerived& layout = options_.stages[s].layout;
      const auto fork_itself = [&]() -> Status {
        // A fork of itself at the restore's count: what the restore keeps
        // of the footprint, its blocks shareable there mapped from the old
        // region, the rest copied (the restore then writes its pages).
        std::vector<std::uint64_t> extents;
        for (const Range& r : old.used_ranges()) {
          for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes;
               ++e) {
            const bool in = std::ranges::any_of(OfStage(footprint, s), [&](const Range& f) {
              return f.bytes != 0 && f.offset < (e + 1) * kPagedExtent &&
                     e * kPagedExtent < f.offset + f.bytes;
            });
            if (in && (extents.empty() || extents.back() != e)) extents.push_back(e);
          }
        }
        if (!extents.empty()) {
          const std::uint32_t n = std::min(positions, layout.context);
          std::vector<std::uint64_t> shared;
          std::vector<Range> copies;
          // A drafter's count is its cursor's, which the runtime resets
          // after a restore: its stage shares nothing here, copied whole.
          const std::uint32_t count = s == 0 && layout.extent == kPagedExtent ? n : 0;
          if (count != 0) {
            auto shareable = model::ShareableExtents(layout, count);
            if (!shareable) return std::unexpected(shareable.error());
            std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
          }
          if (layout.extent == kPagedExtent) {
            auto fork = model::ForkCopies(layout, n, extents, shared);
            if (!fork) return std::unexpected(fork.error());
            copies = AsRanges(*fork);
          }
          std::vector<Range> blocks;
          std::vector<Range> used;
          for (const std::uint64_t e : extents) {
            const Range one{.region = 0,
                            .offset = e * kPagedExtent,
                            .bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent))};
            auto& into = std::ranges::binary_search(shared, e) ? blocks : used;
            if (!into.empty() && into.back().offset + into.back().bytes == one.offset) {
              into.back().bytes += one.bytes;
            } else {
              into.push_back(one);
            }
          }
          if (layout.extent != kPagedExtent) copies = used;  // no grain: every byte
          for (Range& r : copies) r.region = 0;
          for (Range& r : blocks) {
            r.bytes = (r.bytes + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
          }
          if (auto adopted = live.Adopt(node_, {.from = &old,
                                                .shared = blocks,
                                                .used = used,
                                                .copies = copies,
                                                .entry = {},
                                                .stream = stream_,
                                                .over_budget = &over_budget,
                                                .count = count});
              !adopted) {
            return adopted;
          }
        }
        return {};
      };
      // The old region stays whole (the caller commits or undoes the move).
      if (!whole) {
        if (auto forked = fork_itself(); !forked) return forked;
      }
    }
    return {};
  }();
  // Its plans follow it to the new addresses (rebound, or dropped), once
  // for all its stages; a failure leaves them where they were for the
  // caller's undo.
  if (moved && !pending.empty() && options_.region_moved) {
    options_.region_moved(slot.index);
    rebound = true;
  }
  auto refreshed = RefreshClosures();
  Reopen(held && refreshed.has_value(), "a cohort's request after a slot moved off shared state");
  if (!moved) return moved;
  return refreshed;
}

bool SlotLifecycle::UndoMoves(Slot& slot, std::vector<PendingMove>& pending, bool rebound) {
  // Still inside the restore's preparation: nothing ran on the runner
  // since it settled for the move (region_moving), so its plans go back
  // with the slot as they came.
  const bool held = node_.InRequest(stream_);
  bool undone = !held || node_.EndRequest(stream_).has_value();
  // In reverse: each stage's old region back, the new one's state
  // discarded (its mapped blocks unmapped, its own extents released) and
  // its file's temporary name removed: a free region again.
  bool swapped = false;
  while (undone && !pending.empty()) {
    PendingMove& move = pending.back();
    if (!slot.stages[move.stage].live->SwapRegions(*move.from)) {
      undone = false;
      break;
    }
    swapped = true;
    slot.stages[move.stage].track = std::move(move.track);
    if (move.place.dir >= 0) move.from->ForgetSpillName(move.place);
    // Best effort: a state left in it is released by the next collection
    // (CollectRetired).
    if (!move.from->extents().empty() || !move.from->kept_extents().empty()) {
      std::ignore = move.from->DiscardGrowingState(node_);
    }
    pending.pop_back();
  }
  // What could not go back stays moved, its old region's state released:
  // the slot's state is lost then (the caller quarantines it).
  const bool lost = !pending.empty();
  if (lost) CommitMoves(slot, pending);
  InvalidateReserved(slot);
  places_clean_.reset();
  if ((rebound ? swapped : lost) && options_.region_moved) options_.region_moved(slot.index);
  auto refreshed = RefreshClosures();
  Reopen(held && refreshed.has_value(), "a cohort's request after a slot's move was undone");
  return !lost;
}

void SlotLifecycle::CommitMoves(Slot& slot, std::vector<PendingMove>& pending) {
  for (PendingMove& move : pending) {
    // The new file takes the slot's name (D-105), whose old file the old
    // region keeps open, unnamed; a failed rename leaves the new one
    // unnamed (the conversation kept across no restart).
    if (move.place.dir >= 0) std::ignore = slot.stages[move.stage].live->NameSpill(move.place);
    // The old region's state released, its blocks other holders keep left
    // to them: no region holder keeps a state no slot uses. Best effort: a
    // failure is released by the next collection (CollectRetired).
    LiveState& old = *move.from;
    if (!old.extents().empty() || !old.kept_extents().empty()) {
      std::ignore = old.DiscardGrowingState(node_);
    }
  }
  pending.clear();
}

void SlotLifecycle::Reopen(bool held, std::string_view what) {
  // Best effort: the caller sees its request as it left it; a refusal
  // leaves none open, which the next step's transaction opens again.
  if (held && !node_.InRequest(stream_))
    std::ignore = node_.BeginRequest(stream_, execution_, what);
}

std::expected<std::vector<SlotLifecycle::EntryExtent>, std::string> SlotLifecycle::EntryExtents(
    catalog::ClaimId entry, std::uint32_t sealed, std::span<const std::uint32_t> stage_counts) {
  if (options_.stages.empty() || options_.stages[0].layout.extent != kPagedExtent) {
    return Refuse("an entry's spill needs state blocks");
  }
  if (stage_counts.empty()) {
    if (options_.stages.size() != 1) {
      return Refuse("an entry's spill needs one stage of state blocks");
    }
  } else if (stage_counts.size() != options_.stages.size() || stage_counts[0] != sealed) {
    return Refuse("an entry's spill names every stage's sealed count");
  }
  const auto sealed_of = [&](std::size_t s) -> std::uint32_t {
    return stage_counts.empty() ? sealed : stage_counts[s];
  };
  if (!entry.valid() || sealed == 0 || sealed > options_.stages[0].layout.context) {
    return Refuse("an entry's spill of no state, or past the context");
  }
  const std::size_t stage_count = options_.stages.size();
  std::vector<std::vector<LiveState*>> stage_owners(stage_count);
  for (std::size_t s = 0; s < stage_count; ++s) {
    for (Slot& slot : slots_) stage_owners[s].push_back(slot.stages[s].live.get());
    for (auto& holder : pool_[s]) stage_owners[s].push_back(holder.get());
  }
  std::vector<std::map<std::uint64_t, EntryExtent>> at(stage_count);
  std::vector<std::map<std::uint64_t, EntryExtent>> packed_at(stage_count);
  std::vector<LiveState*> pack(stage_count, nullptr);
  auto resolved = node_.Call(
      [&]() -> Status {
        auto closure = node_.catalog().ClaimClosure(entry);
        if (!closure) return Refuse("the entry is gone");
        for (const auto& [id, generation] : closure->extents) {
          std::optional<std::pair<std::size_t, std::size_t>> where;
          LiveState* found = nullptr;
          std::size_t found_stage = 0;
          for (std::size_t s = 0; s < stage_count && found == nullptr; ++s) {
            for (LiveState* owner : stage_owners[s]) {
              if ((where = owner->Locate(id))) {
                found = owner;
                found_stage = s;
                break;
              }
            }
          }
          if (!where || found == nullptr) {
            return Refuse("an entry's extent lies in no region of its model");
          }
          if (where->first != 0) return Refuse("an entry's extent outside its state's region");
          const auto view = node_.catalog().Describe(id);
          if (!view) return Refuse("an entry's extent is no longer cataloged");
          if (view->state != catalog::ExtentState::kResident ||
              view->content_generation != generation) {
            return Refuse("an entry's extent is not resident at the generation it claims");
          }
          if (found->snapshot_pack()) {
            if (pack[found_stage] != nullptr && pack[found_stage] != found) {
              return Refuse("an entry's pack in two regions");
            }
            pack[found_stage] = found;
            packed_at[found_stage][where->second] =
                EntryExtent{.stage = static_cast<std::uint32_t>(found_stage),
                            .index = where->second,
                            .id = id,
                            .bytes = 0,
                            .whole = false,
                            .packed = true,
                            .lineage = 0,
                            .generation = generation};
          } else {
            at[found_stage][where->second] =
                EntryExtent{.stage = static_cast<std::uint32_t>(found_stage),
                            .index = where->second,
                            .id = id,
                            .bytes = 0,
                            .whole = false,
                            .packed = false,
                            .lineage = view->lineage,
                            .generation = generation};
          }
        }
        return {};
      },
      "finding a retained entry's state for its spill");
  if (!resolved) return std::unexpected(resolved.error());
  std::vector<EntryExtent> out;
  for (std::size_t s = 0; s < stage_count; ++s) {
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    const std::uint32_t s_sealed = sealed_of(s);
    if (s != 0 && (s_sealed == 0 || layout.bytes == 0 || layout.extent != kPagedExtent)) {
      if (!at[s].empty() || !packed_at[s].empty()) {
        return Refuse("an entry's claim holds an unsealed stage's extent");
      }
      continue;
    }
    if (s_sealed == 0 || s_sealed > layout.context) {
      return Refuse("an entry's stage sealed count is invalid");
    }
    auto used = model::UsedThrough(layout, s_sealed);
    if (!used) return std::unexpected(used.error());
    std::vector<std::uint64_t> extents;
    for (const Range& r : AsRanges(*used)) {
      for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes; ++e) {
        if (extents.empty() || extents.back() != e) extents.push_back(e);
      }
    }
    std::ranges::sort(extents);
    extents.erase(std::ranges::unique(extents).begin(), extents.end());
    auto shareable = model::ShareableExtents(layout, s_sealed);
    if (!shareable) return std::unexpected(shareable.error());
    if (PerPositionOnly(layout) && pack[s] == nullptr) {
      for (const std::uint64_t e : extents) {
        const auto it = at[s].find(e);
        if (it == at[s].end()) return Refuse("the entry's claim does not hold its whole footprint");
        EntryExtent x = it->second;
        x.bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent));
        x.whole = std::ranges::binary_search(*shareable, e) && x.lineage != 0;
        out.push_back(x);
      }
      continue;
    }
    // Snapshot contract (R5b5) or packed shared-prefix entry (R5b6): shared
    // whole blocks in layout order, then the packed private extents in
    // pack-extent order (matching ForkEntry).
    std::vector<std::uint64_t> shared;
    std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
    for (const std::uint64_t e : shared) {
      const auto it = at[s].find(e);
      if (it == at[s].end() || it->second.lineage == 0) {
        return Refuse("the snapshot entry's claim does not hold its shared blocks");
      }
      EntryExtent x = it->second;
      x.bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent));
      x.whole = true;
      out.push_back(x);
    }
    auto fork = model::ForkCopies(layout, s_sealed, extents, shared);
    if (!fork) return std::unexpected(fork.error());
    const std::vector<PackedCopy> packed = PackSnapshot(AsRanges(*fork));
    const std::size_t pack_extents = PackedExtents(packed);
    if (packed_at[s].size() != pack_extents) {
      return Refuse("an entry's packed part is not its count's");
    }
    const std::uint64_t pack_end = packed.empty() ? 0 : packed.back().pack + packed.back().bytes;
    std::size_t p = 0;
    for (auto& [region_index, x] : packed_at[s]) {
      x.bytes = std::min(kPagedExtent, pack_end - (p * kPagedExtent));
      out.push_back(x);
      ++p;
    }
  }
  return out;
}

Status SlotLifecycle::CopyEntryExtent(const EntryExtent& extent, void* pinned,
                                      CopyRetirement* retirement) {
  if (retirement != nullptr) *retirement = CopyRetirement::kProven;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (extent.stage >= options_.stages.size()) return Refuse("an entry's extent names no stage");
  const std::size_t s = extent.stage;
  LiveState* from = nullptr;
  std::size_t index = 0;
  const auto find = [&](LiveState* owner) {
    if (from != nullptr) return;
    if (const auto where = owner->Locate(extent.id); where && where->first == 0) {
      from = owner;
      index = where->second;
    }
  };
  for (Slot& slot : slots_) find(slot.stages[s].live.get());
  for (auto& holder : pool_[s]) find(holder.get());
  if (from == nullptr || index != extent.index)
    return Refuse("the entry's extent moved or is gone");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), true);
        !ok) {
      return ok;
    }
  }
  if (node_.InRequest(stream_)) {
    if (auto ended = node_.EndRequest(stream_); !ended) return ended;
  }
  return from->CopyExtentOut(node_, stream_, 0, index, pinned, extent.bytes, retirement);
}

std::expected<SlotLifecycle::EntryRestore, std::string> SlotLifecycle::EntryRestorePlan(
    std::uint32_t positions, bool force_packed) const {
  if (options_.stages.size() != 1) {
    return Refuse("an entry's restore needs one stage of state blocks");
  }
  return EntryRestorePlan(0, positions, force_packed);
}

std::expected<SlotLifecycle::EntryRestore, std::string> SlotLifecycle::EntryRestorePlan(
    std::uint32_t stage, std::uint32_t positions, bool force_packed) const {
  if (stage >= options_.stages.size() || options_.stages[stage].layout.extent != kPagedExtent) {
    return Refuse("an entry's restore needs a stage of state blocks");
  }
  const model::StateLayoutDerived& layout = options_.stages[stage].layout;
  const bool per_position = PerPositionOnly(layout);
  if (positions == 0 || positions > layout.context) {
    return Refuse("an entry's restore of no positions, or past the context");
  }
  auto used = model::UsedThrough(layout, positions);
  if (!used) return std::unexpected(used.error());
  std::vector<std::uint64_t> extents;
  for (const Range& r : AsRanges(*used)) {
    for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes; ++e) {
      extents.push_back(e);
    }
  }
  std::ranges::sort(extents);
  extents.erase(std::ranges::unique(extents).begin(), extents.end());
  auto shareable = model::ShareableExtents(layout, positions);
  if (!shareable) return std::unexpected(shareable.error());
  std::vector<std::uint64_t> shared;
  std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
  auto fork = model::ForkCopies(layout, positions, extents, shared);
  if (!fork) return std::unexpected(fork.error());
  const std::vector<Range> copies = AsRanges(*fork);
  EntryRestore out;
  out.is_packed = !per_position || force_packed;
  if (out.is_packed) {
    out.packed = PackSnapshot(copies);
    out.pack_extents = PackedExtents(out.packed);
  }
  for (const std::uint64_t e : extents) {
    const Range whole{.region = stage,
                      .offset = e * kPagedExtent,
                      .bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent))};
    out.footprint.push_back(whole);
    out.extents.push_back(e);
    const bool is_whole = std::ranges::binary_search(shared, e);
    out.whole.push_back(is_whole);
    std::vector<Range> keeps;
    if (is_whole) {
      keeps.push_back(whole);
    } else if (!out.is_packed) {
      for (const Range& c : copies) {
        const std::uint64_t lo = std::max(c.offset, whole.offset);
        const std::uint64_t hi = std::min(c.offset + c.bytes, whole.offset + whole.bytes);
        if (lo < hi) keeps.push_back({.region = stage, .offset = lo, .bytes = hi - lo});
      }
    }
    out.keeps.push_back(std::move(keeps));
  }
  return out;
}

std::expected<std::vector<std::pair<catalog::ExtentId, std::uint64_t>>, std::string>
SlotLifecycle::BlockGenerations(std::uint32_t index, std::span<const std::uint64_t> extents,
                                std::uint32_t stage) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  if (stage >= (*found)->stages.size()) return Refuse("restored blocks of no stage");
  // By region index: every mapped extent, the stage's region first
  // (extents() lists only the used ones, compacted, so it is no index).
  const LiveState& live = *(*found)->stages[stage].live;
  if (live.regions() != 1) return Refuse("restored blocks of a state of more than one region");
  const std::vector<ExtentId> all = live.reserved_extents();
  std::vector<std::pair<catalog::ExtentId, std::uint64_t>> out;
  for (const std::uint64_t e : extents) {
    if (e >= all.size()) return Refuse("a block past its state's region");
    out.emplace_back(all[e], 0);
  }
  auto described = node_.Call(
      [&]() -> Status {
        for (auto& [id, generation] : out) {
          const auto view = node_.catalog().Describe(id);
          if (!view) return Refuse("a restored block is no longer cataloged");
          generation = view->content_generation;
        }
        return {};
      },
      "reading restored blocks' generations");
  if (!described) return std::unexpected(described.error());
  return out;
}

std::vector<bool> SlotLifecycle::Cataloged(std::span<const catalog::ExtentId> ids) {
  std::vector<bool> out(ids.size(), false);
  std::ignore = node_.Call(
      [&]() -> Status {
        for (std::size_t i = 0; i < ids.size(); ++i) {
          out[i] = node_.catalog().Describe(ids[i]).has_value();
        }
        return {};
      },
      "checking which blocks are still cataloged");
  return out;
}

Status SlotLifecycle::Unshare(std::uint32_t index) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  // Nothing mapped, nothing to do (a swap asks of every branch, faulted
  // cohorts included: refusing would release state it never shared).
  if (slot.spilled ||
      std::ranges::none_of(slot.stages, [](const Stage& st) { return st.live->aliased(); })) {
    return {};
  }
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, true); !ok) return ok;
  }
  return UnshareSlot(index, slot);
}

Status SlotLifecycle::UnshareSlot(std::uint32_t index, Slot& slot) {
  if (options_.before_unshare) options_.before_unshare(index);
  const bool held = node_.InRequest(stream_);
  if (held) {
    if (auto ended = node_.EndRequest(stream_); !ended) return ended;
  }
  Status unshared;
  for (Stage& stage : slot.stages) {
    if (!stage.live->aliased()) continue;
    unshared = stage.live->Unshare(node_, stream_, &stage.track);
    if (!unshared) break;
  }
  if (!unshared) InvalidateReserved(slot);
  // Retired regions' blocks only this slot mapped are no one's now: evicted
  // here (a swap's eviction, R5b1, never writes or charges them: they are
  // no branch's state), not left resident until the next clear.
  for (std::size_t s = 0; s < pool_.size(); ++s) {
    if (!pool_[s].empty()) CollectRetired(s);
  }
  auto refreshed = RefreshClosures();
  Reopen(held && refreshed.has_value(), "a cohort's request after a slot's copies");
  if (!refreshed) return refreshed;
  return unshared;
}

Status SlotLifecycle::DropMappedAfterFence() {
  Status dropped;
  for (Slot& slot : slots_) {
    for (Stage& stage : slot.stages) {
      if (!stage.live || !stage.live->aliased()) continue;
      stage.track.Lost();
      if (auto r = stage.live->DropMapped(node_); !r && dropped) dropped = r;
    }
  }
  for (auto& holders : pool_) {
    for (auto& holder : holders) {
      if (!holder->aliased()) continue;
      if (auto r = holder->DropMapped(node_); !r && dropped) dropped = r;
    }
  }
  return dropped;
}

Status SlotLifecycle::Fork(std::uint32_t index, std::uint32_t from,
                           std::span<const std::uint32_t> settled) {
  if (index == from) return Refuse("a fork adopts another slot's state");
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  auto source = Find(from);
  if (!source) return std::unexpected(source.error());
  Slot& slot = **found;
  const Slot& src = **source;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (settled.size() != slot.stages.size()) return Refuse("a fork names every stage's count");
  if (Borrowed(slot) || verify_pending(index) || owed(index) || slot.restoring) {
    return Refuse("a fork's destination is borrowed, restoring or owes a verify");
  }
  if (auto active = CheckActive(index); !active) return active;
  if (src.spilled || src.restoring || !Usable(src) || !Settled(src) || src.positions == 0) {
    return Refuse("a fork's source is not resident, usable, settled state");
  }
  const std::uint32_t positions = src.positions;
  if (std::ranges::any_of(settled, [&](std::uint32_t n) { return n > positions; })) {
    return Refuse("a stage's count passes the fork's positions");
  }
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(from, true); !ok) return ok;
    if (auto ok = options_.before_content_change(index, false); !ok) return ok;
  }
  if (options_.invalidate) options_.invalidate(index);
  if (options_.content_changed) options_.content_changed(index);
  // The adoption leases and copies on its own (LiveState::Adopt runs with
  // no request open on its stream): the held request ends first, as a
  // spill's copy on write ends it, and opens again once the fork is done.
  const bool held = node_.InRequest(stream_);
  if (held) {
    if (auto ended = node_.EndRequest(stream_); !ended) return ended;
  }
  InvalidateReserved(slot);
  for (Stage& stage : slot.stages) stage.track.Lost();
  bool over_budget = false;
  Status forked = [&]() -> Status {
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      LiveState& live = *slot.stages[s].live;
      if (!live.extents().empty() || !live.kept_extents().empty()) {
        if (auto discarded = live.DiscardGrowingState(node_); !discarded) return discarded;
      }
    }
    if (auto moved = MoveOffHeld(slot); !moved) return moved;
    if (auto reset = ResetSlot(slot); !reset) return reset;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      const model::StateLayoutDerived& layout = options_.stages[s].layout;
      if (layout.bytes == 0) continue;
      LiveState& from_live = *src.stages[s].live;
      const std::vector<Range> footprint = from_live.used_ranges();
      if (footprint.empty()) continue;
      std::vector<std::uint64_t> extents;
      for (const Range& r : footprint) {
        for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes;
             ++e) {
          if (extents.empty() || extents.back() != e) extents.push_back(e);
        }
      }
      std::vector<std::uint64_t> shared;
      std::vector<Range> copies;
      const std::uint32_t n = std::min(positions, layout.context);
      std::uint32_t count = 0;  // nothing shared without the extent grain
      if (layout.extent == kPagedExtent) {
        count = std::min(settled[s], n);
        auto shareable = model::ShareableExtents(layout, count);
        if (!shareable) return std::unexpected(shareable.error());
        std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
        auto fork = model::ForkCopies(layout, n, extents, shared);
        if (!fork) return std::unexpected(fork.error());
        copies = AsRanges(*fork);
      } else {
        copies = footprint;  // no extent grain: every initialized byte
      }
      std::vector<Range> blocks;
      std::vector<Range> used;
      for (const std::uint64_t e : extents) {
        const Range whole{.region = 0,
                          .offset = e * kPagedExtent,
                          .bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent))};
        auto& into = std::ranges::binary_search(shared, e) ? blocks : used;
        if (!into.empty() && into.back().offset + into.back().bytes == whole.offset) {
          into.back().bytes += whole.bytes;
        } else {
          into.push_back(whole);
        }
      }
      for (Range& r : copies) r.region = 0;
      // A shared run is whole extents (Adopt's rule), even past the layout.
      for (Range& r : blocks) r.bytes = (r.bytes + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
      if (auto adopted = slot.stages[s].live->Adopt(node_, {.from = &from_live,
                                                            .shared = blocks,
                                                            .used = used,
                                                            .copies = copies,
                                                            .entry = {},
                                                            .stream = stream_,
                                                            .over_budget = &over_budget,
                                                            .count = count});
          !adopted) {
        return adopted;
      }
    }
    slot.positions = positions;
    return {};
  }();
  if (!forked) {
    slot.positions = 0;
    if (std::ranges::any_of(slot.stages, [](const Stage& st) { return st.live->quarantined(); })) {
      Quarantine(slot);
    } else {
      // A miss: the stages adopted before the failure are dropped too.
      for (std::size_t s = 0; s < slot.stages.size(); ++s) {
        LiveState& live = *slot.stages[s].live;
        if (options_.stages[s].layout.bytes == 0 || live.extents().empty()) continue;
        if (auto discarded = live.DiscardGrowingState(node_); !discarded) Quarantine(slot);
      }
      slot.state_refused = over_budget && Usable(slot);
    }
  }
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  Reopen(held, "a cohort's request after a fork");
  return forked;
}

Status SlotLifecycle::ForkEntry(std::uint32_t index, catalog::ClaimId entry,
                                std::uint32_t positions, std::uint32_t sealed,
                                std::span<const std::uint32_t> stage_sealed) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (stage_sealed.empty()) {
    if (slot.stages.size() != 1) {
      return Refuse("a fork from an entry needs one stage of state blocks");
    }
  } else if (stage_sealed.size() != slot.stages.size() || stage_sealed[0] != sealed) {
    return Refuse("a fork from an entry names every stage's sealed count");
  }
  const auto sealed_of = [&](std::size_t s) -> std::uint32_t {
    return stage_sealed.empty() ? sealed : stage_sealed[s];
  };
  if (options_.stages[0].layout.extent != kPagedExtent) {
    return Refuse("a fork from an entry needs state blocks");
  }
  if (!entry.valid() || positions == 0) return Refuse("a fork from no entry, or of no positions");
  if (positions > sealed) return Refuse("a fork from an entry past its sealed count");
  // A snapshot contract (rings, recurrent, compressed state: R5b3) holds
  // its state at its own count alone: a shorter prefix is no state of it.
  if (positions != sealed && !PerPositionOnly(options_.stages[0].layout)) {
    return Refuse("a snapshot contract's entry forks only at its own count");
  }
  if (Borrowed(slot) || verify_pending(index) || owed(index) || slot.restoring) {
    return Refuse("a fork's destination is borrowed, restoring or owes a verify");
  }
  if (auto active = CheckActive(index); !active) return active;
  if (positions > options_.stages[0].layout.context) {
    return Refuse("a fork from an entry passes the context");
  }
  // Per-stage footprint, shareable extents, and ForkCopies.
  struct StagePlan {
    bool run = false;
    std::uint32_t pos = 0;
    std::uint32_t sealed = 0;
    std::vector<std::uint64_t> extents;
    std::vector<std::uint64_t> shared;
    std::vector<Range> copies;
  };
  std::vector<StagePlan> plans(slot.stages.size());
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    const std::uint32_t s_sealed = sealed_of(s);
    if (s != 0) {
      if (s_sealed == 0 || layout.bytes == 0 || layout.extent != kPagedExtent) continue;
    }
    const std::uint32_t pos = std::min({positions, s_sealed, layout.context});
    if (pos == 0) continue;
    if (s != 0 && pos != s_sealed && !PerPositionOnly(layout)) continue;
    auto used = model::UsedThrough(layout, pos);
    if (!used) return std::unexpected(used.error());
    std::vector<std::uint64_t> extents;
    for (const Range& r : AsRanges(*used)) {
      for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes; ++e) {
        if (extents.empty() || extents.back() != e) extents.push_back(e);
      }
    }
    std::ranges::sort(extents);
    extents.erase(std::ranges::unique(extents).begin(), extents.end());
    if (extents.empty()) {
      if (s == 0) return Refuse("a fork from an entry of no state");
      continue;
    }
    auto shareable = model::ShareableExtents(layout, pos);
    if (!shareable) return std::unexpected(shareable.error());
    std::vector<std::uint64_t> shared;
    std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
    auto fork = model::ForkCopies(layout, pos, extents, shared);
    if (!fork) return std::unexpected(fork.error());
    std::vector<Range> copies = AsRanges(*fork);
    for (Range& r : copies) r.region = 0;
    plans[s] = StagePlan{.run = true,
                         .pos = pos,
                         .sealed = s_sealed,
                         .extents = std::move(extents),
                         .shared = std::move(shared),
                         .copies = std::move(copies)};
  }
  if (!plans[0].run) return Refuse("a fork from an entry of no state");
  // Every slot's pipelined step drained: the entry's private part may be
  // a live slot's own tail (rows below the entry's count, which no write
  // of that slot reaches, but read on the same stream).
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), true);
        !ok) {
      return ok;
    }
  }
  if (options_.invalidate) options_.invalidate(index);
  if (options_.content_changed) options_.content_changed(index);
  const bool held = node_.InRequest(stream_);
  if (held) {
    if (auto ended = node_.EndRequest(stream_); !ended) return ended;
  }
  InvalidateReserved(slot);
  for (Stage& stage : slot.stages) stage.track.Lost();
  bool over_budget = false;
  Status forked = [&]() -> Status {
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      LiveState& live = *slot.stages[s].live;
      if (!live.extents().empty() || !live.kept_extents().empty()) {
        if (auto discarded = live.DiscardGrowingState(node_); !discarded) return discarded;
      }
    }
    // The destination leaves whatever others hold (the entry's own
    // blocks, when it forks its own branch's earlier turn) for a fresh
    // region before the entry's extents are found.
    if (auto moved = MoveOffHeld(slot); !moved) return moved;
    if (auto reset = ResetSlot(slot); !reset) return reset;
    // Where the entry's state lives: each claimed extent's region and
    // index, in a slot's state or a retired holder's.
    std::vector<ExtentId> claimed;
    auto resolved = node_.Call(
        [&]() -> Status {
          auto closure = node_.catalog().ClaimClosure(entry);
          if (!closure) return Refuse("the entry is gone (a miss)");
          for (const auto& [id, generation] : closure->extents) claimed.push_back(id);
          return {};
        },
        "finding a retained entry's state");
    if (!resolved) return resolved;
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      const StagePlan& plan = plans[s];
      if (!plan.run) continue;
      const model::StateLayoutDerived& layout = options_.stages[s].layout;
      LiveState& live = *slot.stages[s].live;
      std::vector<LiveState*> owners;
      for (Slot& other : slots_) owners.push_back(other.stages[s].live.get());
      for (auto& holder : pool_[s]) owners.push_back(holder.get());
      std::map<std::uint64_t, std::pair<ExtentId, LiveState*>> at;  // index -> (extent, owner)
      // A snapshot entry's packed private part (R5b4): its pack's extents,
      // by index, laid out by pack offset (never at the layout's).
      std::vector<std::uint64_t> packed_at;
      LiveState* pack = nullptr;
      for (const ExtentId id : claimed) {
        for (LiveState* owner : owners) {
          const auto where = owner->Locate(id);
          if (!where) continue;
          if (where->first != 0) return Refuse("an entry's extent outside its state's region");
          if (owner->snapshot_pack()) {
            if (pack != nullptr && pack != owner) return Refuse("an entry's pack in two regions");
            pack = owner;
            packed_at.push_back(where->second);
          } else {
            at.emplace(where->second, std::pair{id, owner});
          }
          break;
        }
      }
      std::ranges::sort(packed_at);
      // Its packing is its own count's (PackSnapshot at `plan.sealed`): a
      // shorter fork would read the pack at another count's offsets.
      if (pack != nullptr && plan.pos != plan.sealed) {
        if (s == 0) return Refuse("a packed snapshot entry forks only at its own count");
        continue;
      }
      std::vector<ExtentId> blocks;
      for (const std::uint64_t e : plan.shared) {
        const auto it = at.find(e);
        if (it == at.end()) return Refuse("the entry holds no block where the fork shares one");
        blocks.push_back(it->second.first);
      }
      // Each copy reads the region holding its extent (R5b3): an entry's
      // private part may rest in several (a shorter fork of an already
      // forked entry whose tensors' cells differ in size: one tensor's tail
      // extent a block its branch mapped from the first, another's its own),
      // each resolved here and leased in Adopt's one transaction. Split at
      // extents, so every piece has one source.
      std::vector<Range> privates;
      for (const std::uint64_t e : plan.extents) {
        if (std::ranges::binary_search(plan.shared, e)) continue;
        privates.push_back({.region = 0,
                            .offset = e * kPagedExtent,
                            .bytes = std::min(kPagedExtent, layout.bytes - (e * kPagedExtent))});
      }
      std::vector<Range> pieces;
      std::vector<LiveState*> sources;
      std::vector<std::uint64_t> from_offsets;
      if (pack != nullptr) {
        // Packed: every copy read from the pack, where PackSnapshot laid it
        // at the entry's count (its pack extents exactly what it needs).
        const std::vector<PackedCopy> packed = PackSnapshot(plan.copies);
        if (PackedExtents(packed) != packed_at.size()) {
          return Refuse("an entry's packed part is not its count's");
        }
        for (const PackedCopy& c : packed) {
          pieces.push_back({.region = 0, .offset = c.offset, .bytes = c.bytes});
          sources.push_back(pack);
          from_offsets.push_back((packed_at[c.pack / kPagedExtent] * kPagedExtent) +
                                 (c.pack % kPagedExtent));
        }
      }
      for (const Range& r :
           pack != nullptr ? std::span<const Range>() : std::span<const Range>(plan.copies)) {
        for (std::uint64_t offset = r.offset; offset < r.offset + r.bytes;) {
          const std::uint64_t e = offset / kPagedExtent;
          const std::uint64_t end = std::min(r.offset + r.bytes, (e + 1) * kPagedExtent);
          const auto each = at.find(e);
          if (each == at.end()) return Refuse("the entry holds no extent a fork copies");
          if (each->second.second == &live) return Refuse("the entry's state was not found");
          if (!pieces.empty() && sources.back() == each->second.second &&
              pieces.back().offset + pieces.back().bytes == offset) {
            pieces.back().bytes += end - offset;
          } else {
            pieces.push_back({.region = 0, .offset = offset, .bytes = end - offset});
            sources.push_back(each->second.second);
          }
          offset = end;
        }
      }
      // Adopt's layout checks: any region of the entry's.
      LiveState* from = sources.empty() ? nullptr : sources.front();
      if (from == nullptr && !at.empty()) from = at.begin()->second.second;
      if (from == nullptr || from == &live) return Refuse("the entry's state was not found");
      std::vector<Range> runs;
      for (const std::uint64_t e : plan.shared) {
        const Range whole{.region = 0, .offset = e * kPagedExtent, .bytes = kPagedExtent};
        if (!runs.empty() && runs.back().offset + runs.back().bytes == whole.offset) {
          runs.back().bytes += whole.bytes;
        } else {
          runs.push_back(whole);
        }
      }
      if (auto adopted = live.Adopt(node_, {.from = from,
                                            .shared = runs,
                                            .used = privates,
                                            .copies = pieces,
                                            .entry = entry,
                                            .blocks = blocks,
                                            .sources = sources,
                                            .from_offsets = from_offsets,
                                            .stream = stream_,
                                            .over_budget = &over_budget,
                                            .count = plan.pos});
          !adopted) {
        return adopted;
      }
    }
    return {};
  }();
  if (forked) {
    slot.positions = positions;
  } else {
    slot.positions = 0;
    if (std::ranges::any_of(slot.stages, [](const Stage& st) { return st.live->quarantined(); })) {
      Quarantine(slot);
    } else {
      for (std::size_t s = 0; s < slot.stages.size(); ++s) {
        LiveState& live = *slot.stages[s].live;
        if (options_.stages[s].layout.bytes == 0 || live.extents().empty()) continue;
        if (auto discarded = live.DiscardGrowingState(node_); !discarded) Quarantine(slot);
      }
      slot.state_refused = over_budget && Usable(slot);
    }
  }
  if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  Reopen(held, "a cohort's request after a fork from an entry");
  return forked;
}

std::vector<SlotLifecycle::PackedCopy> SlotLifecycle::PackSnapshot(std::span<const Range> copies) {
  std::vector<PackedCopy> out;
  std::uint64_t pack = 0;
  for (const Range& r : copies) {
    if (r.bytes == 0) continue;
    pack = (pack + kPackAlign - 1) / kPackAlign * kPackAlign;
    for (std::uint64_t done = 0; done < r.bytes;) {
      const std::uint64_t room = kPagedExtent - (pack % kPagedExtent);
      const std::uint64_t bytes = std::min(r.bytes - done, room);
      out.push_back({.offset = r.offset + done, .pack = pack, .bytes = bytes});
      done += bytes;
      pack += bytes;
    }
  }
  return out;
}

std::size_t SlotLifecycle::PackedExtents(std::span<const PackedCopy> packed) {
  if (packed.empty()) return 0;
  const std::uint64_t end = packed.back().pack + packed.back().bytes;
  return static_cast<std::size_t>((end + kPagedExtent - 1) / kPagedExtent);
}

std::expected<catalog::ClaimId, std::string> SlotLifecycle::SnapshotEntry(std::uint32_t index,
                                                                          std::uint64_t max_bytes) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  if ((*found)->stages.size() != 1) {
    return Refuse("an entry's snapshot needs one stage of state blocks");
  }
  const std::uint32_t pos = (*found)->positions;
  return SnapshotEntry(index, std::span(&pos, 1), max_bytes);
}

std::expected<catalog::ClaimId, std::string> SlotLifecycle::SnapshotEntry(
    std::uint32_t index, std::span<const std::uint32_t> settled, std::uint64_t max_bytes) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || cohort_.faulted()) return Refuse("cohort requires retirement");
  if (settled.size() != slot.stages.size()) {
    return Refuse("an entry's snapshot names every stage's settled count");
  }
  if (options_.stages[0].layout.extent != kPagedExtent) {
    return Refuse("an entry's snapshot needs state blocks");
  }
  if (slot.spilled || slot.restoring || !Usable(slot) || !Settled(slot) || slot.positions == 0 ||
      Borrowed(slot) || verify_pending(index) || owed(index)) {
    return Refuse("an entry's snapshot needs resident, usable, settled state");
  }
  if (std::ranges::any_of(settled, [&](std::uint32_t n) { return n > slot.positions; })) {
    return Refuse("a stage's settled count passes the snapshot's positions");
  }
  if (settled[0] == 0) return Refuse("an entry's snapshot of no state");
  // Per-stage footprint, shareable extents, and packed private part.
  struct StageSnap {
    std::size_t stage = 0;
    std::uint32_t count = 0;
    std::vector<Range> blocks;
    std::vector<PackedCopy> packed;
    std::size_t pack_extents = 0;
  };
  std::vector<StageSnap> snaps;
  std::size_t total_extents = 0;
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    if (layout.bytes == 0 || layout.extent != kPagedExtent || settled[s] == 0) continue;
    const std::uint32_t positions = std::min(settled[s], layout.context);
    if (positions == 0) continue;
    // The footprint at `positions` (ForkEntry's), what is shareable there
    // (left in place, claimed), and the rest's ranges a fork keeps: the
    // committed cells and the mutable snapshot (ForkCopies), copied.
    auto used = model::UsedThrough(layout, positions);
    if (!used) return std::unexpected(used.error());
    std::vector<std::uint64_t> extents;
    for (const Range& r : AsRanges(*used)) {
      for (std::uint64_t e = r.offset / kPagedExtent; e * kPagedExtent < r.offset + r.bytes; ++e) {
        if (extents.empty() || extents.back() != e) extents.push_back(e);
      }
    }
    std::ranges::sort(extents);
    extents.erase(std::ranges::unique(extents).begin(), extents.end());
    if (extents.empty()) {
      if (s == 0) return Refuse("an entry's snapshot of no state");
      continue;
    }
    auto shareable = model::ShareableExtents(layout, positions);
    if (!shareable) return std::unexpected(shareable.error());
    std::vector<std::uint64_t> shared;
    std::ranges::set_intersection(*shareable, extents, std::back_inserter(shared));
    auto fork = model::ForkCopies(layout, positions, extents, shared);
    if (!fork) return std::unexpected(fork.error());
    std::vector<Range> copies = AsRanges(*fork);
    for (Range& r : copies) r.region = 0;
    // The private part as its used cells, packed (R5b4): what the claim
    // holds is the shared blocks and the pack's extents.
    std::vector<PackedCopy> packed = PackSnapshot(copies);
    const std::size_t pack_extents = PackedExtents(packed);
    total_extents += shared.size() + pack_extents;
    std::vector<Range> blocks;
    for (const std::uint64_t e : shared) {
      const Range whole{.region = 0, .offset = e * kPagedExtent, .bytes = kPagedExtent};
      if (!blocks.empty() && blocks.back().offset + blocks.back().bytes == whole.offset) {
        blocks.back().bytes += whole.bytes;
      } else {
        blocks.push_back(whole);
      }
    }
    snaps.push_back(StageSnap{.stage = s,
                              .count = positions,
                              .blocks = std::move(blocks),
                              .packed = std::move(packed),
                              .pack_extents = pack_extents});
  }
  if (total_extents > max_bytes / kPagedExtent) {
    return Refuse("an entry's snapshot passes the retained-state cap");
  }
  if (total_extents == 0) return Refuse("an entry's snapshot of no blocks");
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(index, true); !ok)
      return std::unexpected(ok.error());
  }
  const bool held = node_.InRequest(stream_);
  if (held) {
    if (auto ended = node_.EndRequest(stream_); !ended) return std::unexpected(ended.error());
  }
  struct AdoptedPack {
    std::size_t stage = 0;
    LiveState* pack = nullptr;
    std::vector<Range> fresh;
    std::uint32_t count = 0;
    bool created = false;
  };
  std::vector<AdoptedPack> adopted_packs;
  std::vector<LiveState::PublishPart> parts;
  auto retire_empty_pack = [&](std::size_t stage, LiveState* pack) {
    if (pack == nullptr || pack->has_detached()) return;
    pack->set_snapshot_pack(false);
    auto& holders = pool_[stage];
    const auto it = std::ranges::find_if(
        holders, [&](const std::unique_ptr<LiveState>& h) { return h.get() == pack; });
    if (it != holders.end()) {
      std::unique_ptr<LiveState> retired = std::move(*it);
      holders.erase(it);
      Retire(std::move(retired));
    }
  };
  auto discard_packs = [&](bool retire_created = false) -> Status {
    Status first;
    for (const AdoptedPack& ap : adopted_packs) {
      if (auto discarded = ap.pack->DiscardGrowingState(node_); !discarded && first) {
        first = discarded;
      }
      if (retire_created && ap.created) retire_empty_pack(ap.stage, ap.pack);
    }
    return first;
  };
  std::expected<catalog::ClaimId, std::string> claim =
      [&]() -> std::expected<catalog::ClaimId, std::string> {
    for (const StageSnap& snap : snaps) {
      LiveState& source = *slot.stages[snap.stage].live;
      if (!snap.blocks.empty()) {
        parts.push_back({.state = &source, .blocks = snap.blocks, .count = snap.count});
      }
      if (snap.pack_extents == 0) continue;
      // A pack with room for it (its free whole extents), else a fresh
      // region holder made one.
      LiveState* pack = nullptr;
      bool created_pack = false;
      std::vector<std::size_t> at;
      const auto find = [&]() {
        for (auto& holder : pool_[snap.stage]) {
          if (!holder->snapshot_pack() || holder->quarantined()) continue;
          at = holder->FreeWholeExtents(0, snap.pack_extents);
          if (at.size() == snap.pack_extents) {
            pack = holder.get();
            return;
          }
        }
      };
      find();
      if (pack == nullptr) {
        // Ended entries' pack extents collected first: room in a pack beats
        // another region on the turn's path.
        CollectRetired(snap.stage);
        find();
      }
      if (pack == nullptr) {
        auto made = FreeHolder(snap.stage, {}, snap.pack_extents);
        if (!made) {
          (void)discard_packs(/*retire_created=*/true);
          return std::unexpected(made.error());
        }
        pack = *made;
        created_pack = true;
        at = pack->FreeWholeExtents(0, snap.pack_extents);
        if (at.size() != snap.pack_extents) {
          retire_empty_pack(snap.stage, pack);
          (void)discard_packs(/*retire_created=*/true);
          return Refuse("an entry's snapshot passes its region");
        }
        pack->set_snapshot_pack(true);
      }
      // Its fresh extents, and each packed copy's place in them.
      std::vector<Range> fresh;
      for (const std::size_t i : at) {
        const Range whole{.region = 0, .offset = i * kPagedExtent, .bytes = kPagedExtent};
        if (!fresh.empty() && fresh.back().offset + fresh.back().bytes == whole.offset) {
          fresh.back().bytes += whole.bytes;
        } else {
          fresh.push_back(whole);
        }
      }
      std::vector<Range> into;
      std::vector<std::uint64_t> from;
      into.reserve(snap.packed.size());
      from.reserve(snap.packed.size());
      for (const PackedCopy& c : snap.packed) {
        into.push_back(
            {.region = 0,
             .offset = (at[c.pack / kPagedExtent] * kPagedExtent) + (c.pack % kPagedExtent),
             .bytes = c.bytes});
        from.push_back(c.offset);
      }
      if (auto copied = pack->Adopt(node_, {.from = &source,
                                            .shared = {},
                                            .used = fresh,
                                            .copies = into,
                                            .entry = {},
                                            .from_offsets = from,
                                            .beside_detached = true,
                                            .stream = stream_,
                                            .over_budget = nullptr,
                                            .count = snap.count});
          !copied) {
        if (pack->quarantined() && !pack->has_detached()) {
          // Nothing else in it: released, never used again.
          retire_empty_pack(snap.stage, pack);
        } else if (created_pack) {
          retire_empty_pack(snap.stage, pack);
        }
        // Holding other entries' parts (untouched: its copies wrote only
        // the new extents), it stays a pack in the pool, skipped while
        // quarantined: CollectRetired discards the new extents once that is
        // safe and collects the others' as they end (retired, they would be
        // held until teardown, their forks missing).
        (void)discard_packs(/*retire_created=*/true);
        return std::unexpected(copied.error());
      }
      adopted_packs.push_back(AdoptedPack{.stage = snap.stage,
                                          .pack = pack,
                                          .fresh = std::move(fresh),
                                          .count = snap.count,
                                          .created = created_pack});
    }
    for (const AdoptedPack& ap : adopted_packs) {
      parts.push_back({.state = ap.pack, .blocks = ap.fresh, .count = ap.count});
    }
    auto published = LiveState::Publish(node_, parts);
    // Each pack lets go of its new extents: the claim keeps them, detached
    // beside its other entries'; nothing claimed, they are discarded.
    const Status discarded = discard_packs(/*retire_created=*/!published);
    if (!published) return published;
    if (!discarded) {
      (void)node_.Call(
          [&]() -> Status {
            (void)node_.catalog().DropClaim(*published);
            return {};
          },
          "dropping an unkept snapshot's claim");
      CollectRetiredState();
      return std::unexpected(discarded.error());
    }
    return published;
  }();
  if (auto refreshed = RefreshClosures(); !refreshed && claim) {
    (void)node_.Call(
        [&]() -> Status {
          (void)node_.catalog().DropClaim(*claim);
          return {};
        },
        "dropping an unkept snapshot's claim");
    CollectRetiredState();
    claim = std::unexpected(refreshed.error());
  }
  Reopen(held, "a cohort's request after an entry's snapshot");
  return claim;
}

Status SlotLifecycle::Adopt(std::uint32_t index, std::uint32_t positions,
                            std::span<const Range> footprint, std::string_view source_layout) {
  if (source_layout.empty() || source_layout != kept_layout_id_) {
    return Refuse("kept state's layout differs");
  }
  if (auto valid = ValidateFootprint(positions, footprint); !valid) return valid;
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  if (!bound_ || !Usable(slot) || positions == 0 || footprint.empty() || slot.positions != 0 ||
      slot.spilled || used_bytes(index) != 0 || slot.restoring || Borrowed(slot) || held(index)) {
    return Refuse("adopts kept state only into an empty, idle, healthy slot");
  }
  // Zeroed backing a clear kept would be taken back by the restore's
  // growth instead of the file's bytes being read.
  if (std::ranges::any_of(slot.stages,
                          [](const Stage& s) { return !s.live->kept_extents().empty(); })) {
    return Refuse("adopts kept state only into a slot holding no kept backing");
  }
  for (std::size_t s = 0; s < slot.stages.size(); ++s) {
    slot.stages[s].adopted = OfStage(footprint, s);
    slot.stages[s].track.Lost();
  }
  // Spilled, outside every closure, until Restore reads it from the files.
  InvalidateReserved(slot);
  slot.spilled = true;
  slot.positions = positions;
  if (options_.invalidate) options_.invalidate(index);
  if (options_.content_changed) options_.content_changed(index);
  return RefreshClosures();
}

Status SlotLifecycle::CheckPlaces() {
  if (!bound_ || released_) return Refuse("slots are not bound");
  const std::uint64_t changes = node_.scheduler().placement_changes();
  if (places_clean_ == changes) return {};
  PlaceCheck check;
  auto checked = node_.Call(
      [&]() -> Status {
        for (std::size_t i = 0; i < weights_.size(); ++i) {
          if (weights_[i] == nullptr) continue;
          if (drafter_deferred_ && i > 0) {
            if (!target_read_drafter_extents_.empty()) {
              weights_[i]->CheckGroupPlaces(node_.scheduler(), target_read_drafter_extents_, check);
            }
            continue;
          }
          weights_[i]->CheckPlaces(node_.scheduler(), check);
        }
        for (const Slot& slot : slots_) {
          for (const Stage& stage : slot.stages) {
            stage.live->CheckPlaces(node_.scheduler(), check);
          }
        }
        return {};
      },
      "checking the slots' places");
  if (!checked) return checked;
  if (check.moved != 0) {
    if (options_.drop_plans) options_.drop_plans();
    return Refuse(std::format("{} places moved (first: {}); every graph was dropped", check.moved,
                              check.first));
  }
  places_clean_ = changes;
  return {};
}

Status SlotLifecycle::CheckDrafterPlaces() {
  if (!bound_ || released_) return Refuse("slots are not bound");
  if (weights_.size() <= 1) return {};
  std::size_t unpinned = 0;
  PlaceCheck check;
  auto checked = node_.Call(
      [&]() -> Status {
        for (const ExtentId extent : drafter_weight_extents_) {
          if (!node_.scheduler().PlacePinned(extent)) ++unpinned;
        }
        for (std::size_t i = 1; i < weights_.size(); ++i) {
          if (weights_[i] != nullptr) weights_[i]->CheckPlaces(node_.scheduler(), check);
        }
        return {};
      },
      "checking deferred drafter weight places");
  if (!checked) return checked;
  if (unpinned != 0) {
    return Refuse(
        std::format("{} drafter weight extents are not pinned at their places", unpinned));
  }
  if (check.moved != 0) {
    return Refuse(
        std::format("{} drafter weight places moved (first: {})", check.moved, check.first));
  }
  return {};
}

void SlotLifecycle::StateWrittenBack(bool whole) {
  for (Slot& slot : slots_) {
    if (slot.spilled) continue;
    const bool saved = whole && Usable(slot) && !slot.restoring;
    for (Stage& stage : slot.stages) FileHolds(saved && Settled(slot), stage.track);
  }
}

std::expected<SlotMask, std::string> SlotLifecycle::RecoverInPlace(
    const std::function<void(std::uint32_t slot)>& before_discard) {
  if (released_ || !bound_) return Refuse("slots are not bound");
  if (node_.InRequest(stream_) || node_.HasUnprovenWork(stream_))
    return Refuse("a request or unproven work is still open on the stream");
  const bool faulted = cohort_.faulted();
  cohort_.Recover();
  SlotMask discarded = 0;
  // The stream fenced and no request open: no reader still holds a borrow,
  // whose Return the failure may have skipped; one returned later returns
  // nothing (its epoch is gone).
  ++borrow_epoch_;
  const bool stateless =
      std::ranges::all_of(options_.stages, [](const StageState& s) { return s.layout.bytes == 0; });
  for (Slot& slot : slots_) {
    for (Stage& stage : slot.stages) {
      stage.borrows = 0;
      stage.ordered_borrow.reset();
    }
    // Likewise a verify's Accept or a checkpoint restore's last copies:
    // the slot goes whole (kept, outside the default selection, it would
    // refuse every selection that drops it).
    const bool interrupted = slot.restoring.has_value() || verify_pending(slot.index);
    // On disk since before the failure, and nothing ran on it (or holding
    // nothing at all, and owing nothing: no positions, or no state to hold
    // them; a branch whose copy on write failed once its blocks were
    // unmapped holds no extent but still its positions, its state lost):
    // kept. Every stage must be, or the slot goes whole.
    const bool empty =
        std::ranges::all_of(slot.stages, [](const Stage& s) { return s.live->extents().empty(); });
    if (!interrupted && (slot.spilled || (empty && (slot.positions == 0 || stateless)))) {
      bool preserved = true;
      for (Stage& stage : slot.stages) preserved = stage.live->LiftIfPreserved(node_) && preserved;
      if (preserved) continue;
    }
    const bool touched =
        interrupted || faulted ||
        std::ranges::any_of(slot.stages, [](const Stage& s) { return s.live->quarantined(); });
    if (!touched) continue;  // untouched by the failed work
    if (before_discard) before_discard(slot.index);
    if (options_.invalidate) options_.invalidate(slot.index);
    if (options_.content_changed) options_.content_changed(slot.index);
    for (std::size_t s = 0; s < slot.stages.size(); ++s) {
      if (options_.stages[s].layout.bytes == 0) continue;
      auto cleared = slot.stages[s].live->DiscardGrowingState(node_);
      slot.stages[s].track.Lost();
      if (!cleared) {
        Fault();
        return Refuse(std::format("discarding slot {}'s state: {}", slot.index, cleared.error()));
      }
    }
    if (auto reset = ResetSlot(slot); !reset) {
      Fault();
      return std::unexpected(reset.error());
    }
    discarded |= SlotMask{1} << slot.index;
  }
  if (options_.drop_plans) options_.drop_plans();
  if (auto refreshed = RefreshClosures(); !refreshed) return std::unexpected(refreshed.error());
  return discarded;
}

// ---------------------------------------------------------- what steps tell

// A spilled slot (an adopted one among them) is in no closure, so no job
// may write it: a record then means a step the runner should have refused
// (CheckActive), and an adopted slot's Restore would drop it unseen (its
// files hold the state then). Mid-restore a record is harmless: Prepare
// left every stage's file behind, and the restore's copies record theirs.
Status SlotLifecycle::RecordWrite(std::uint32_t index, std::uint32_t position, std::size_t stage) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  if ((*found)->spilled) return Refuse(std::format("slot {} is spilled: nothing writes it", index));
  // D-146's copy-on-write guard, for a slot that shares: nothing a write
  // from `position` may change (CheckpointWrites, a superset of the job's)
  // is a block another branch holds. Shared blocks lie below every stage's
  // count, so this refuses only a write that rewinds into one (the
  // request open on the stream cannot copy on write: refused, never
  // written in place). A step of one stage writes the others only from
  // the positions on (a verify's rows) or in mutable state (owed
  // commits): a drafter's catch-up from its cursor rewinds its own stage
  // alone, never the target's blocks below the positions.
  const std::uint32_t positions = (*found)->positions;
  bool copied = false;
  for (std::size_t s = 0; s < (*found)->stages.size(); ++s) {
    LiveState& live = *(*found)->stages[s].live;
    if (!live.may_share()) continue;
    const std::uint32_t from =
        stage == kEveryStage || s == stage ? position : std::max(position, positions);
    // An append (from the positions on) starts at or above every count
    // the stage shared at: no shared block in reach, one compare.
    if (from >= live.share_bound()) continue;
    const model::StateLayoutDerived& layout = options_.stages[s].layout;
    auto writes = model::CheckpointWrites(layout, std::min(from, layout.context));
    auto guarded = writes ? live.Guard(node_, AsRanges(*writes), stream_)
                          : std::expected<bool, std::string>(std::unexpected(writes.error()));
    if (!guarded) {
      // An earlier stage's copy on write changed the closures all the same.
      if (copied) std::ignore = RefreshClosures();
      return std::unexpected(guarded.error());
    }
    copied = copied || *guarded;
  }
  // A copy on write replaced mapped blocks with the slot's own extents.
  if (copied) {
    if (auto refreshed = RefreshClosures(); !refreshed) return refreshed;
  }
  for (Stage& st : (*found)->stages) st.track.Wrote(position);
  return {};
}

Status SlotLifecycle::RecordWrite(std::uint32_t index, std::span<const Range> ranges) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& s = **found;
  if (s.spilled) return Refuse(std::format("slot {} is spilled: nothing writes it", index));
  for (const Range& r : ranges) {
    if (r.region >= s.stages.size()) return Refuse("a written range names no stage");
  }
  for (std::size_t i = 0; i < s.stages.size(); ++i) {
    const auto of = OfStage(ranges, i);
    if (!of.empty()) s.stages[i].track.Wrote(of);
  }
  return {};
}

Status SlotLifecycle::CheckPositions(std::uint32_t index, std::uint32_t positions) const {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  if (positions > options_.stages.front().layout.context) {
    return Refuse("positions pass the context");
  }
  if (Borrowed(**found) && positions != (*found)->positions)
    return Refuse("borrowed target positions cannot change");
  if ((*found)->restoring) return Refuse("restore must complete first");
  // Spilled (or adopted, not yet read back): no step ran on it; its
  // positions are what its files hold.
  if ((*found)->spilled) return Refuse("a spilled slot's positions are its files'");
  return {};
}

std::expected<void, std::string> SlotLifecycle::CheckInvariants() const {
  // The driver's books only, and no allocation unless something disagrees:
  // SetPositions runs this after a step's publication.
  for (const Slot& slot : slots_) {
    if (slot.stages.size() != options_.stages.size()) {
      return std::unexpected(
          std::format("slot invariant: slot {} has {} stage states, the options name {}",
                      slot.index, slot.stages.size(), options_.stages.size()));
    }
    for (std::size_t stage = 0; stage < slot.stages.size(); ++stage) {
      const LiveState* live = slot.stages[stage].live.get();
      if (live == nullptr) continue;  // before setup
      if (auto audit = live->CheckInvariants(); !audit) {
        return std::unexpected(
            std::format("slot {} stage {}: {}", slot.index, stage, audit.error()));
      }
    }
  }
  return {};
}

std::expected<void, std::string> SlotLifecycle::CheckResidency(
    const catalog::Catalog& catalog, const scheduler::Scheduler& scheduler,
    std::optional<std::uint32_t> just_spilled) const {
  std::vector<std::pair<catalog::ExtentId, std::pair<std::size_t, std::size_t>>> owners;
  for (const Slot& slot : slots_) {
    // A checkpoint restore in progress may leave a spilled slot's state
    // partly in place: only the contents rule applies to it then.
    const auto residency = [&]() {
      if (!slot.spilled || slot.restoring) return LiveState::Residency::kActive;
      return just_spilled == slot.index ? LiveState::Residency::kJustSpilled
                                        : LiveState::Residency::kSpilled;
    }();
    for (std::size_t stage = 0; stage < slot.stages.size(); ++stage) {
      const LiveState* live = slot.stages[stage].live.get();
      if (live == nullptr) continue;  // before setup
      if (auto audit = live->CheckResidency(catalog, scheduler, residency); !audit) {
        return std::unexpected(std::format("slot {} stage {}{}: {}", slot.index, stage,
                                           slot.spilled ? " (spilled)" : "", audit.error()));
      }
      for (const catalog::ExtentId id : live->reserved_extents()) {
        owners.push_back({id, {slot.index, stage}});
      }
    }
  }
  // A region holder's (R3e2) are its own: no slot uses them.
  constexpr std::size_t kHolder = std::numeric_limits<std::size_t>::max();
  for (std::size_t stage = 0; stage < pool_.size(); ++stage) {
    for (const auto& holder : pool_[stage]) {
      if (auto audit = holder->CheckInvariants(); !audit) {
        return std::unexpected(std::format("a stage {} region holder: {}", stage, audit.error()));
      }
      for (const catalog::ExtentId id : holder->reserved_extents()) {
        owners.push_back({id, {kHolder, stage}});
      }
    }
  }
  std::ranges::sort(owners);
  const auto twice = std::ranges::adjacent_find(
      owners, [](const auto& a, const auto& b) { return a.first == b.first; });
  if (twice != owners.end()) {
    const auto& second = *(twice + 1);
    return std::unexpected(
        std::format("slot invariant: {} is owned by slot {} stage {} and by slot {} stage {}",
                    twice->first.ToString(), twice->second.first, twice->second.second,
                    second.second.first, second.second.second));
  }
  for (const catalog::ExtentId id : shared_) {
    const auto at = std::ranges::lower_bound(owners, id, {}, [](const auto& o) { return o.first; });
    if (at != owners.end() && at->first == id) {
      return std::unexpected(
          std::format("slot invariant: {} is shared by every slot and owned by slot {} stage {}",
                      id.ToString(), at->second.first, at->second.second));
    }
  }
  // Every alias place on these regions' blocks is a branch's here (D-146),
  // retired regions' blocks included.
  std::vector<const LiveState*> states;
  for (const Slot& slot : slots_) {
    for (const Stage& stage : slot.stages) {
      if (stage.live != nullptr) states.push_back(stage.live.get());
    }
  }
  for (const auto& holders : pool_) {
    for (const auto& holder : holders) states.push_back(holder.get());
  }
  return LiveState::CheckAliases(catalog, states);
}

std::expected<void, std::string> SlotLifecycle::ResidencyPass(
    std::optional<std::uint32_t> just_spilled) const {
  // Bound (so the node runs a scheduler) and healthy: a faulted cohort's
  // states are quarantined until retired, and say nothing.
  if (!bound_ || released_ || cohort_.faulted()) return {};
  std::optional<std::string> violation;
  // On the catalog's thread, while this driver waits: the only place where
  // both the slots' books and the catalog hold still (paged_node.h).
  const auto ran = node_.Call(
      [&]() -> Status {
        if (auto audit = CheckResidency(node_.catalog(), node_.scheduler(), just_spilled); !audit)
          violation = std::move(audit.error());
        return {};
      },
      "the slot state invariant pass");
  (void)ran;  // a node that cannot run a Call now audits nothing
  if (violation) return std::unexpected(std::move(*violation));
  return {};
}

Status SlotLifecycle::SetPositions(std::uint32_t index, std::uint32_t positions) {
  const std::pair cursor{index, positions};
  return SetPositions(std::span(&cursor, 1));
}

Status SlotLifecycle::SetPositions(
    std::span<const std::pair<std::uint32_t, std::uint32_t>> positions) {
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const auto [index, count] = positions[i];
    if (std::ranges::any_of(positions.first(i),
                            [&](const auto& prior) { return prior.first == index; }))
      return Refuse("cursor publication owners are duplicated");
    if (auto checked = CheckPositions(index, count); !checked) return checked;
  }
  for (const auto [index, count] : positions) slots_[index].positions = count;
  LLMP_INVARIANT_PASS(CheckInvariants());
  return {};
}

std::expected<StateBorrow, std::string> SlotLifecycle::Borrow(std::uint32_t index,
                                                              std::size_t stage) {
  if (auto active = CheckActive(index); !active) return std::unexpected(active.error());
  Slot& slot = slots_[index];
  if (stage >= slot.stages.size()) return Refuse(std::format("no stage {} to borrow", stage));
  if (slot.restoring) return Refuse("restore must complete before a borrow");
  // Until a verify is accepted and what it owes has run, the state holds
  // rows that may be rejected (a ring's overwritten cells, a recurrent
  // state not yet committed), and the owed work would write it while
  // frozen: settled first.
  if (verify_pending(index) || owed(index)) {
    return Refuse(
        "state cannot be borrowed while a verify awaits its Accept or owes a restore "
        "or commit");
  }
  if (slot.stages[stage].borrows == UINT32_MAX) return Refuse("state borrow count overflows");
  ++slot.stages[stage].borrows;
  StateBorrow borrow;
  borrow.owner_ = this;
  borrow.slot_ = index;
  borrow.stage_ = stage;
  borrow.epoch_ = borrow_epoch_;
  return borrow;
}

std::expected<StateBorrow, std::string> SlotLifecycle::BorrowAfterOwed(std::uint32_t index,
                                                                       std::size_t reader,
                                                                       std::uint32_t past,
                                                                       std::uint32_t rows) {
  return ReserveOrderedBorrow(index, reader, past, rows);
}

std::expected<StateBorrow, std::string> SlotLifecycle::ReserveOrderedBorrow(std::uint32_t index,
                                                                            std::size_t reader,
                                                                            std::uint32_t past,
                                                                            std::uint32_t rows) {
  if (auto active = CheckActive(index); !active) return std::unexpected(active.error());
  Slot& slot = slots_.at(index);
  if (reader == 0 || reader >= slot.stages.size() || layout(reader).borrowed.empty())
    return Refuse("ordered borrow has no declared target reader");
  if (slot.restoring || verify_pending(index) || !owed(index))
    return Refuse("ordered borrow needs one accepted, unsettled prefix");
  Stage& stage = slot.stages[reader];
  if (stage.ordered_borrow) return Refuse("ordered borrow reader already has a reservation");
  if (rows == 0 || past > context(reader) || rows > context(reader) - past)
    return Refuse("ordered borrow reader coordinates exceed its context");
  if (slot.stages[0].borrows == UINT32_MAX || borrow_identity_ == UINT64_MAX)
    return Refuse("state borrow identity or count overflows");
  stage.ordered_borrow = Stage::OrderedBorrow{.identity = ++borrow_identity_,
                                              .prefix_epoch = slot.accepted_epoch,
                                              .positions = slot.positions,
                                              .past = past,
                                              .rows = rows};
  ++slot.stages[0].borrows;
  StateBorrow borrow;
  borrow.owner_ = this;
  borrow.slot_ = index;
  borrow.stage_ = 0;
  borrow.epoch_ = borrow_epoch_;
  borrow.ordered_reader_ = reader;
  StateBorrowPermit permit;
  permit.owner_ = this;
  permit.slot_ = index;
  permit.reader_ = reader;
  permit.identity_ = stage.ordered_borrow->identity;
  borrow.permit_ = permit;
  return borrow;
}

Status SlotLifecycle::CheckBorrowPermit(const StateBorrowPermit& permit, std::uint32_t index,
                                        std::size_t reader, std::uint32_t past,
                                        std::uint32_t rows) const {
  if (permit.owner_ != this || permit.slot_ != index || permit.reader_ != reader)
    return Refuse("ordered borrow permit has a different lifecycle, owner or reader");
  if (auto active = CheckActive(index); !active) return active;
  const auto& slot = slots_.at(index);
  if (reader == 0 || reader >= slot.stages.size()) return Refuse("ordered reader has no stage");
  const auto& reservation = slot.stages[reader].ordered_borrow;
  if (!reservation || reservation->active || reservation->identity != permit.identity_ ||
      reservation->prefix_epoch != slot.accepted_epoch ||
      reservation->positions != slot.positions || reservation->past != past ||
      reservation->rows != rows)
    return Refuse("ordered borrow permit differs from its exact accepted prefix and first reader");
  return {};
}

void SlotLifecycle::Return(std::uint32_t index, std::size_t stage, std::uint64_t epoch,
                           std::optional<std::size_t> ordered_reader) {
  // A recovery drops all old guards and changes the epoch before reuse.
  if (epoch != borrow_epoch_ || index >= slots_.size() || stage >= slots_[index].stages.size())
    return;
  auto& slot = slots_[index];
  if (ordered_reader) {
    if (*ordered_reader >= slot.stages.size()) return;
    auto& reservation = slot.stages[*ordered_reader].ordered_borrow;
    if (!reservation) return;
    // A returned stack handle cannot revoke an unproven queued reader/prefix.
    // Recovery owns that guard after the slot/ledger is quarantined.
    if (!Usable(slot)) return;
    reservation.reset();
  }
  std::uint32_t& borrows = slot.stages[stage].borrows;
  if (borrows != 0) --borrows;
}

StateBorrow& StateBorrow::operator=(StateBorrow&& other) noexcept {
  if (this != &other) {
    Return();
    owner_ = other.owner_;
    slot_ = other.slot_;
    stage_ = other.stage_;
    epoch_ = other.epoch_;
    ordered_reader_ = std::exchange(other.ordered_reader_, std::nullopt);
    permit_ = std::exchange(other.permit_, std::nullopt);
    other.owner_ = nullptr;
  }
  return *this;
}

void StateBorrow::Return() {
  if (owner_ == nullptr) return;
  owner_->Return(slot_, stage_, epoch_, ordered_reader_);
  owner_ = nullptr;
  ordered_reader_.reset();
  permit_.reset();
}

// ------------------------------------------------------------------ a verify

Status SlotLifecycle::Accept(std::uint32_t index, std::uint32_t keep) {
  auto found = Find(index);
  if (!found) return std::unexpected(found.error());
  Slot& slot = **found;
  const std::uint32_t rows = verify_rows(index);
  if (rows == 0) return Refuse(std::format("slot {} has no verify awaiting its Accept", index));
  if (keep == 0 || keep > rows) {
    return Refuse(std::format("accepting {} rows of a verify of {}", keep, rows));
  }
  // Every verifying stage first: none accepts unless all can.
  for (const Stage& stage : slot.stages) {
    if (auto usable = stage.live->Usable(); !usable) return usable;
    if (stage.live->verify_rows() != 0 && stage.live->verify_rows() != rows) {
      return Refuse(std::format("slot {}'s stages verified different rows", index));
    }
  }
  if (slot.spilled || slot.restoring || !Usable(slot)) {
    return Refuse(std::format("slot {} cannot accept now", index));
  }
  if (std::uint64_t{slot.positions} + keep > options_.stages.front().layout.context) {
    return Refuse("accepted positions pass the context");
  }
  if (Borrowed(slot) || slot.accepted_epoch == UINT64_MAX)
    return Refuse("accepted prefix is guarded or its identity overflows");
  ++slot.accepted_epoch;  // Checked before the first accepted data/control mutation.
  for (Stage& stage : slot.stages) {
    if (stage.live->verify_rows() == 0) continue;
    if (auto accepted = stage.live->Accept(keep); !accepted) {
      // Checked above; a stage that took its Accept and one that did not
      // would leave the slot's stages at different rows.
      Quarantine(slot);
      return accepted;
    }
  }
  slot.positions += keep;
  return {};
}

Status SlotLifecycle::DiscardVerify(std::uint32_t index) {
  if (auto active = CheckActive(index); !active) return active;
  if (!verify_pending(index)) {
    return Refuse(std::format("slot {} has no verify awaiting its Accept", index));
  }
  for (Stage& stage : slots_[index].stages) {
    // Every saved range owed back, nothing committed.
    if (stage.live->verify_rows() != 0) (void)stage.live->Settle(true, false, false);
  }
  return Settle(index);
}

Status SlotLifecycle::Settle(std::uint32_t index) {
  return FlushOwed(std::span(&index, 1), "settling a verify");
}

Status SlotLifecycle::FlushOwed(std::span<const std::uint32_t> indices, std::string_view boundary) {
  constexpr auto kOwners = std::numeric_limits<SlotMask>::digits;
  if (indices.size() > kOwners) return Refuse("owed flush exceeds its cohort mask capacity");
  std::array<std::uint32_t, kOwners> pending{};
  std::array<std::uint32_t, kOwners> completed{};
  std::array<std::uint32_t, kOwners> partial{};
  std::size_t pending_count = 0;
  std::size_t completed_count = 0;
  std::size_t partial_count = 0;
  for (std::size_t i = 0; i < indices.size(); ++i) {
    const auto index = indices[i];
    if (std::ranges::find(indices.first(i), index) != indices.first(i).end())
      return Refuse("owed flush owners are duplicated");
    if (auto active = CheckActive(index); !active) return active;
    if (owed(index)) pending[pending_count++] = index;
  }
  if (pending_count == 0) return {};
  if (options_.before_content_change) {
    if (auto ok = options_.before_content_change(std::numeric_limits<std::uint32_t>::max(), false);
        !ok) {
      return ok;
    }
  }
  const PlanStep step;
  for (const auto index : std::span(pending).first(pending_count))
    if (auto prepared = PrepareOwed(index); !prepared) return prepared;
  std::string failure;
  bool wrote = false;
  JobReport report;
  const auto posted = node_.Job(
      execution_,
      [&](providers::NativeStream native) {
        for (const auto index : std::span(pending).first(pending_count)) {
          const auto queued = QueueOwed(index, native);
          wrote = wrote || queued.wrote;
          if (!queued.result) {
            if (queued.wrote || queued.result.error().unknown) partial[partial_count++] = index;
            failure = queued.result.error().detail;
            return [&]() {
              if (queued.result.error().unknown) return sc::JobResult::kUnknown;
              return wrote ? sc::JobResult::kFailed : sc::JobResult::kNotStarted;
            }();
          }
          completed[completed_count++] = index;
        }
        return sc::JobResult::kQueued;
      },
      boundary, stream_, {}, &report);
  const bool retired = report.retirement == JobReport::Retirement::kRetired;
  const auto retirement = retired ? CopyRetirement::kProven : CopyRetirement::kUnproven;
  const auto published =
      CompleteOwed(std::span(completed).first(completed_count), retired, retirement);
  if (partial_count != 0) {
    const auto owners = std::span(partial).first(partial_count);
    [[maybe_unused]] const auto completed_owed =
        CompleteOwed(owners, false, CopyRetirement::kUnproven);
    QuarantineOwners(owners);
  }
  if (!posted || !failure.empty() || !published) {
    CheckFailedJob();
    if (!failure.empty()) return Error(failure);
    if (!published) return published;
    return posted;
  }
  return {};
}

std::uint32_t SlotLifecycle::OwedCommitKeep(std::uint32_t index, std::uint16_t stage) const {
  if (index >= slots_.size() || stage >= slots_[index].stages.size()) return 0;
  return slots_[index].stages[stage].live->commit_keep();
}

Status SlotLifecycle::PrepareOwed(std::uint32_t index) {
  return PrepareOwedExcluding(index, std::numeric_limits<std::uint16_t>::max());
}

Status SlotLifecycle::PrepareOwedExcluding(std::uint32_t index, std::uint16_t skip_stage) {
  if (auto active = CheckActive(index); !active) {
    CheckFailedJob();
    return active;
  }
  Slot& slot = slots_[index];
  for (std::size_t st = 0; st < slot.stages.size(); ++st) {
    if (st == skip_stage) continue;
    if (auto prepared = slot.stages[st].live->PrepareOwed(); !prepared) return prepared;
  }
  return {};
}

SlotLifecycle::OwedQueued SlotLifecycle::QueueOwed(std::uint32_t index,
                                                   providers::NativeStream stream) {
  return QueueOwedExcluding(index, std::numeric_limits<std::uint16_t>::max(), stream, true);
}

SlotLifecycle::OwedQueued SlotLifecycle::QueueOwedExcluding(std::uint32_t index,
                                                            std::uint16_t skip_stage,
                                                            providers::NativeStream stream,
                                                            bool mark_borrowed) {
  Slot& slot = slots_.at(index);
  OwedQueued out;
  const auto refuse = [&](std::string what, bool unknown = false) {
    out.result =
        std::unexpected(LiveState::QueueFailure{.unknown = unknown, .detail = std::move(what)});
    return out;
  };
  for (const Stage& stage : slot.stages) {
    if (stage.ordered_borrow && !stage.ordered_borrow->active) {
      const auto& reservation = *stage.ordered_borrow;
      if (reservation.prefix_epoch != slot.accepted_epoch ||
          reservation.positions != slot.positions || !owed(index))
        return refuse("ordered target borrow lost its exact accepted prefix");
    }
  }
  for (std::size_t st = 0; st < slot.stages.size(); ++st) {
    Stage& stage = slot.stages[st];
    if (!stage.live->owed()) continue;
    if (st == skip_stage) {
      if (!stage.live->has_restore()) continue;
      if (auto queued = stage.live->QueueRestoreOnly(stream); !queued) {
        out.result = std::move(queued);
        return out;
      }
      out.wrote = true;
      continue;
    }
    if (auto queued = stage.live->QueueOwed(stream); !queued) {
      out.result = std::move(queued);
      return out;
    }
    out.wrote = true;
  }
  if (mark_borrowed) {
    for (auto& stage : slot.stages)
      if (stage.ordered_borrow && !stage.ordered_borrow->active)
        stage.ordered_borrow->prefix_queued = true;
  }
  return out;
}

void SlotLifecycle::FinishBatchedCommit(std::uint32_t index, std::uint16_t stage) {
  Slot& slot = slots_.at(index);
  if (stage < slot.stages.size()) {
    slot.stages[stage].live->ClearCommitKeep();
  }
  for (auto& st : slot.stages) {
    if (st.ordered_borrow && !st.ordered_borrow->active) st.ordered_borrow->prefix_queued = true;
  }
}

Status SlotLifecycle::CompleteOwed(std::uint32_t index, bool success, CopyRetirement retirement) {
  return CompleteOwed(std::span(&index, 1), success, retirement);
}

Status SlotLifecycle::CompleteOwed(std::span<const std::uint32_t> indices, bool success,
                                   CopyRetirement retirement) {
  for (std::size_t i = 0; i < indices.size(); ++i) {
    if (indices[i] >= slots_.size() ||
        std::ranges::find(indices.first(i), indices[i]) != indices.first(i).end())
      return Refuse("owed completion owners are invalid or duplicated");
  }
  bool failed = false;
  for (const auto index : indices) {
    Slot& slot = slots_[index];
    for (Stage& stage : slot.stages) {
      if (stage.ordered_borrow && !stage.ordered_borrow->active) {
        const auto& reservation = *stage.ordered_borrow;
        failed = failed || !success || retirement == CopyRetirement::kUnproven ||
                 !reservation.prefix_queued || reservation.prefix_epoch != slot.accepted_epoch ||
                 reservation.positions != slot.positions;
      }
    }
  }
  if (failed) {
    for (const auto index : indices) Quarantine(slots_[index]);
    return Refuse("owed publication or discard has no matching completed transition");
  }
  for (const auto index : indices)
    for (auto& stage : slots_[index].stages)
      if (stage.ordered_borrow) stage.ordered_borrow->active = true;
  return {};
}

}  // namespace llmp::engine
