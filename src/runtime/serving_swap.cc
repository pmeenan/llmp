// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "base/trace.h"
#include "memory/reclaim.h"
#include "platform/interfaces.h"
#include "platform/memory_pressure.h"
#include "runtime/serving.h"
#include "runtime/serving_internal.h"
#include "runtime/serving_support.h"
#include "runtime/serving_trace.h"
#include "runtime/swap_room.h"

namespace llmp::runtime {
namespace {
using serving_detail::SwapPhaseTimer;
using serving_support::Error;
using serving_support::Seconds;
}  // namespace
std::expected<SwapParts, std::string> SwapParts::Create(engine::PagedNode& node,
                                                        std::string_view from,
                                                        std::string_view to) {
  std::size_t names_bytes = 0;
  std::uint64_t observer_bytes = 0;
  // One observer/list entry and one exact-size character allocation. Unlike
  // growing strings, this payload cannot acquire an unpaid spare capacity.
  constexpr std::uint64_t kMetadata = sizeof(SwapParts) + (2 * sizeof(void*)) + 64;
  if (__builtin_add_overflow(from.size(), to.size(), &names_bytes) ||
      __builtin_add_overflow(static_cast<std::uint64_t>(names_bytes), kMetadata, &observer_bytes))
    return Error("swap observer names overflow their host payment");
  auto receipt = node.NewEvictionReceipt(observer_bytes);
  if (!receipt) return std::unexpected(receipt.error());
  SwapParts result;
  result.receipt_ = std::move(*receipt);
  if (names_bytes != 0) {
    result.names_.reset(new (std::nothrow) char[names_bytes]);
    if (!result.names_) return Error("allocating prepaid swap observer names failed");
    if (!from.empty()) (void)from.copy(result.names_.get(), from.size());
    if (!to.empty()) (void)to.copy(result.names_.get() + from.size(), to.size());
    result.from = {result.names_.get(), from.size()};
    result.to = {result.names_.get() + from.size(), to.size()};
  }
  return result;
}

std::expected<bool, std::string> Server::PollSwap(SwapParts& parts) {
  if (parts.capture_failed_)
    return Error("the swap's release measurement could not be funded or sealed");
  if (parts.finished_ || !parts.receipt_) return true;
  scheduler::EvictionReceipt::Snapshot snapshot;
  bool stalled = false;
  if (auto read = node_.Call(
          [&]() -> Status {
            snapshot = parts.receipt_->Read();
            // Judge this observation while owned progress is serialized with
            // it. A delayed driver must not age an obsolete pending snapshot.
            stalled = snapshot.Stalled(Clock::now(), node_.quiet());
            return {};
          },
          "reading an activation's release receipt");
      !read)
    return std::unexpected(read.error());
  if (stalled)
    return Error("the swap's own backing releases made no progress for the node's quiet time");
  if (!snapshot.complete) return false;
  if (snapshot.quarantined != 0) return Error("the swap's backing release was quarantined");
  parts.release = Seconds(snapshot.TailAfter(parts.ended_));
  parts.handed_off = snapshot.handed_off;
  parts.released_unused = snapshot.released_unused;
  parts.occupancy_released = snapshot.occupancy;
  parts.finished_ = true;
  return true;
}

Status Server::FinishSwap(SwapParts& parts) {
  for (;;) {
    const auto finished = PollSwap(parts);
    if (!finished) return std::unexpected(finished.error());
    if (*finished) return {};
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

std::expected<Server::KeptBacking, std::string> Server::ListKeptBacking(
    std::uint64_t needed, const Served* last, std::span<const catalog::ExtentId> protect) {
  const std::set<catalog::ExtentId> protected_ids(protect.begin(), protect.end());
  std::vector<catalog::ExtentId> kept;
  for (const bool running : {false, true}) {
    for (const auto& m : models_) {
      if ((m.get() == last) != running) {
        continue;
      }
      const std::vector<catalog::ExtentId> own = m->kept_state();
      kept.insert(kept.end(), own.begin(), own.end());
    }
  }
  KeptBacking listed;
  if (kept.empty()) {
    return listed;
  }
  auto read = node_.Call(
      [&]() -> Status {
        const catalog::Catalog& catalog = node_.catalog();
        for (const catalog::ExtentId extent : kept) {
          if (protected_ids.contains(extent)) continue;
          if (listed.bytes >= needed) {
            break;
          }
          if (const auto view = catalog.Describe(extent);
              view && view->state == catalog::ExtentState::kResident && view->discarded &&
              view->leases == 0 && view->registrations == 0) {
            listed.extents.push_back(extent);
            listed.bytes += view->descriptor.size.value();
          }
        }
        return {};
      },
      "listing kept state backing");
  if (!read) return std::unexpected(read.error());
  return listed;
}

std::uint64_t Server::ReleaseKept(std::uint64_t needed, const Served* last,
                                  std::span<const catalog::ExtentId> protect) {
  auto listed = ListKeptBacking(needed, last, protect);
  if (!listed || listed->extents.empty() || !node_.Evict(listed->extents)) {
    return 0;
  }
  return listed->bytes;
}

Status Server::EvictPaged(Served& m, bool weights, std::uint64_t* evicted) {
  // Only what a swap moves: its weights and its conversation state (the
  // shared workspace and its own pinned runtime memory stay where they
  // are), with the zeroed backing its clears kept. State is written back
  // to its places, its entries' claims dropped first (R4: claimed blocks
  // refuse eviction; the entries follow the write-back).
  // Each write-back is charged to the spill write budget first, or its
  // state dropped (ChargeWriteBacks), as a swap's.
  WriteBacks charged;
  if (m.llm()) {
    auto& l = static_cast<Llm&>(m);
    // A forked branch's blocks mapped from another refuse eviction (D-146):
    // each made its own first, until R5's block-granular spill, as a swap
    // does before it charges, so the charge counts the private copies
    // written back too. The copies are device copies, never charged; a
    // branch whose copy failed was released and is charged nothing.
    l.UnshareState();
    auto writes = ChargeWriteBacks(l);
    if (!writes) return std::unexpected(writes.error());
    charged = *writes;
    if (charged.dropped + charged.paused != 0) {
      Log(
          std::format("evicting {}: {} idle conversations and {} paused requests' state dropped, "
                      "not written back (the spill write budget): paused requests prefill again",
                      m.name(), charged.dropped, charged.paused));
    }
    for (std::size_t i = 0; i < l.branches(); ++i) {
      if (auto b = l.branch(i); b) l.SourceChanged(**b, SourceChange::kSpilled);
    }
    // Entries that outlived their branches are spilled onto the entry
    // store where it admits them (R5b2c), else end with the model's state,
    // and the blocks only they held (retired regions', never in its
    // state's list) are evicted now, not left resident while the model is
    // out.
    if (ServingRetention* retention = retention_entries()) {
      // Its write-backs to come count in S_spill (EvictPaged charged them
      // above; those the write budget refused were dropped).
      SpillEntries(l, retention->Outlived(&l), /*pressure=*/true, {.out = &m});
      retention->Departs(&l);
      // What their room-making deleted of its conversations is not
      // written back: its charge goes back (D-055: never charged unwritten).
      RefundDeleted(l, charged);
    }
    if (const Status collected = l.CollectDetached(); !collected) {
      Log(std::format("evicting {}: {}", m.name(), collected.error()));
    }
  }
  std::vector<catalog::ExtentId> own = weights ? m.weights() : std::vector<catalog::ExtentId>{};
  // What nothing wrote since its spill file last held it is released
  // without writing (as a swap's incremental write-back): only the rest
  // is charged, and only the rest is written.
  const std::vector<catalog::ExtentId> unchanged = m.unchanged_state();
  for (const catalog::ExtentId extent : m.state()) {
    if (std::ranges::find(unchanged, extent) == unchanged.end()) own.push_back(extent);
  }
  const std::vector<catalog::ExtentId> kept = m.kept_state();
  own.insert(own.end(), kept.begin(), kept.end());
  std::vector<catalog::ExtentId> resident;
  std::vector<catalog::ExtentId> clean;
  auto listed = node_.Call(
      [&]() -> Status {
        const catalog::Catalog& catalog = node_.catalog();
        const auto collect = [&](std::span<const catalog::ExtentId> from,
                                 std::vector<catalog::ExtentId>& to) {
          for (const catalog::ExtentId extent : from) {
            if (const auto view = catalog.Describe(extent);
                view && view->state == catalog::ExtentState::kResident) {
              to.push_back(extent);
            }
          }
        };
        collect(own, resident);
        collect(unchanged, clean);
        return {};
      },
      "listing a model's resident extents");
  if (!listed) {
    spill_writes_.Refund(charged.charged);  // nothing started
    return listed;
  }
  if (evicted != nullptr) *evicted = resident.size() + clean.size();
  if (!clean.empty()) {
    if (auto released = node_.Evict(clean, {.unchanged = true}); !released) {
      spill_writes_.Refund(charged.charged);  // releases without writing: nothing written
      return released;
    }
  }
  if (resident.empty()) {
    spill_writes_.Refund(charged.charged);  // nothing to write
    return {};
  }
  // A failed eviction that submitted a write may have written some: its
  // charge stays; one that submitted none gives it back.
  const std::uint64_t writes_before =
      node_.counting().write_submitted_bytes.load(std::memory_order_relaxed);
  auto written = node_.Evict(resident);
  if (!written &&
      node_.counting().write_submitted_bytes.load(std::memory_order_relaxed) == writes_before) {
    spill_writes_.Refund(charged.charged);
  }
  if (written) spill_writes_.Wrote(charged.charged);
  return written;
}

std::set<const Llm::Branch*> Server::PlannedDrops(std::span<Llm* const> models) {
  std::set<const Llm::Branch*> drops;
  std::uint64_t admitted = 0;  // what the bucket must cover for those before
  for (Llm* const l : models) {
    for (std::size_t i = 0; i < l->branches(); ++i) {
      auto b = l->branch(i);
      if (!b || l->ResidentStateBytes(**b) == 0) continue;
      const std::uint64_t bytes = l->SpillWriteBytes(**b);
      if (bytes == 0) continue;
      if (SpillWriteAdmits(*l, **b, bytes, std::max(bytes, l->ResidentStateBytes(**b))) &&
          spill_writes_.Covers(admitted + bytes, Clock::now())) {
        admitted += bytes;
      } else {
        drops.insert(*b);
      }
    }
  }
  return drops;
}

void Server::RefundDeleted(const Llm& l, WriteBacks& charged) {
  std::erase_if(charged.charges, [&](const auto& charge) {
    if (l.ResidentStateBytes(*charge.first) != 0) return false;
    spill_writes_.Refund(charge.second);
    charged.charged -= charge.second;
    return true;
  });
}

bool Server::LiveDrop(const std::set<const Llm::Branch*>& drops) {
  return std::ranges::any_of(drops,
                             [](const Llm::Branch* b) { return !b->model().BranchIdle(*b); });
}

std::expected<Server::WriteBacks, std::string> Server::ChargeWriteBacks(Llm& l) {
  WriteBacks out;
  std::set<const Llm::Branch*> refused;
  for (std::size_t i = 0; i < l.branches(); ++i) {
    auto b = l.branch(i);
    if (!b || l.ResidentStateBytes(**b) == 0) continue;
    const std::uint64_t bytes = l.SpillWriteBytes(**b);
    if (ChargeSpillWrite(l, **b, bytes, std::max(bytes, l.ResidentStateBytes(**b)))) {
      out.charged += bytes;
      out.charges.emplace_back(*b, bytes);
      continue;
    }
    refused.insert(*b);
  }
  // A live request's state (its session open, its branch not idle) is
  // never dropped under it: the write-back is refused whole, nothing
  // dropped and nothing charged.
  if (LiveDrop(refused)) {
    spill_writes_.Refund(out.charged);
    return std::unexpected(std::format(
        "the spill write budget refuses the write-back of a live request's state on {}", l.name()));
  }
  for (std::size_t i = 0; i < l.branches(); ++i) {
    auto b = l.branch(i);
    if (!b || !refused.contains(*b)) continue;
    const bool held = (*b)->HeldByContinuation();
    if (auto released = (*b)->DropUnwritten(); !released) {
      spill_writes_.Refund(out.charged);  // nothing written yet
      return std::unexpected(released.error());
    }
    ++(held ? out.paused : out.dropped);
  }
  return out;
}

std::expected<std::vector<catalog::ExtentId>, std::string> Server::SpareWorkspace(
    const Served& in) {
  std::vector<catalog::ExtentId> spare;
  if (!node_.workspace_pageable()) return spare;
  std::set<catalog::ExtentId> named;
  for (const auto& [extent, generation] : in.everything().extents) {
    (void)generation;
    named.insert(extent);
  }
  const std::vector<catalog::ExtentId> workspace = node_.workspace_extents();
  auto listed = node_.Call(
      [&]() -> Status {
        for (const catalog::ExtentId extent : workspace) {
          if (named.contains(extent)) continue;
          if (const auto view = node_.catalog().Describe(extent);
              view && view->state == catalog::ExtentState::kResident)
            spare.push_back(extent);
        }
        return {};
      },
      "listing the workspace the incoming model does not use");
  if (!listed) return std::unexpected(listed.error());
  return spare;
}

void AddDisplaced(std::vector<DisplacedWeights>& record, std::string_view model,
                  std::uint64_t extents, std::uint64_t bytes) {
  if (extents == 0) return;
  auto at = std::ranges::find(record, model, &DisplacedWeights::model);
  if (at == record.end()) {
    record.push_back(DisplacedWeights{.model = std::string(model)});
    at = std::prev(record.end());
  }
  at->extents += extents;
  at->bytes += bytes;
}

void Server::WroteBack(Served& m) {
  if (!m.llm()) return;
  m.StateWrittenBack(true);
  m.residency_.written_back = true;
  auto& l = static_cast<Llm&>(m);
  for (std::size_t i = 0; i < l.branches(); ++i) {
    if (auto b = l.branch(i); b && !(*b)->spilled()) l.KeepBranch(**b);
  }
}

Status Server::FenceModel(Served& m) {
  // A request still open on its stream may have ended with the
  // cancellation: ending it only frees what it held (PagedNode::FenceStream).
  return node_.FenceStream(m.paged().stream());
}

void Server::RunDeferredPrewarm(const std::function<bool()>& stop) {
  Served* const m = deferred_prewarm_;
  // Another model became resident since (its own activation decided its
  // prewarm), or this one went out: what it would have built is moot.
  if (m == nullptr || resident() != m) {
    deferred_prewarm_ = nullptr;
    return;
  }
  if (stop()) return;
  bool stopped = false;
  const std::uint64_t started = base::trace::Enabled() ? base::trace::Now() : 0;
  auto r = m->Prewarm(stop, &stopped);
  if (base::trace::Enabled() && started != 0) {
    // One idle-time prewarm call (M6 P5b): a request that arrived during
    // it waited for its end past the arrival (the item in flight).
    base::trace::RecordSpan(base::trace::Track::kPlan, "prewarm", m->name(), started,
                            base::trace::Now(), {{"stopped", stopped ? 1U : 0U}});
  }
  if (!r) {
    deferred_prewarm_ = nullptr;
    // As a failed swap's prewarm would have refused it: a hard capture
    // fault leaves the model unusable, so it recovers and loads whole at
    // its next activation (its requests are not running: the node is idle).
    Log(std::format("model {}: its deferred prewarm failed: {}", m->name(), r.error()));
    if (auto recovered = RecoverModel(*m); !recovered) {
      Log(std::format("model {}: recovering after its deferred prewarm failed: {}", m->name(),
                      recovered.error()));
    }
    return;
  }
  if (!stopped) deferred_prewarm_ = nullptr;
}

Status Server::RecoverModel(Served& m) {
  if (!NodeHealthy()) {
    return Error("the node's scheduler faulted");
  }
  // The fence, acknowledged by the model's runner: a step or route the hang
  // left unproven no longer refuses its next steps, and its plans go.
  if (auto fenced = node_.RecoverAfterFence(m.paged()); !fenced) {
    return Error(std::format("its stream could not be fenced: {}", fenced.error()));
  }
  if (auto recovered = m.RecoverInPlace(); !recovered) {
    return recovered;
  }
  if (m.llm()) {
    // The hung unit may have been timed: no calibration counts it (D-103).
    static_cast<Llm&>(m).calibration_samples().Forget();
  }
  // Evicted, so its next activation loads it whole: its weights, and the
  // state it kept (idle conversations) written back.
  if (auto evicted = EvictPaged(m); !evicted) {
    return Error(std::format("evicting it: {}", evicted.error()));
  }
  if (m.residency().active) {
    Deactivate(m);
  }
  DeactivateIdleModels();  // its weight files close: it pages in again only once activated
  if (m.llm() && m.HasRetainedState() && !m.residency().written_back) {
    // As a swap's write-back: the conversations it kept are wholly on disk.
    WroteBack(m);
  }
  return {};
}

Status Server::ActivateFiles(const Served& m) {
  const auto index = [this](const Served* model) {
    return static_cast<int>(std::ranges::find_if(models_, [&](const auto& owned) {
                              return owned.get() == model;
                            }) -
                            models_.begin());
  };
  const int owner = index(&m);
  if (owner == static_cast<int>(models_.size())) return {};
  // The descriptors are a real resource (D-102): an active model that does
  // not run gives its files up before the incoming model's would pass the
  // reserve, the least recently activated first; it stays active (its
  // weights and state where they are) and opens them again when it next
  // runs. A model whose files alone pass the reserve opens them anyway, as
  // a single resident model always did.
  // The reserve: what the runtime keeps for itself beside the chat route's
  // connections (they take the open-file limit less kReservedFiles,
  // serve_api.cc), at most half the limit, less one directory descriptor a
  // registered model's artifact and a small fixed overhead (spill and
  // state files, the log, the drivers' own), at least one.
  constexpr std::uint64_t kNodeOverheadFiles = 32;
  const std::uint64_t own = std::min<std::uint64_t>(platform::OpenFileLimit() / 2, kReservedFiles);
  const std::uint64_t taken = models_.size() + kNodeOverheadFiles;
  const std::size_t reserve = options_.diagnostic_weight_file_reserve.value_or(
      static_cast<std::size_t>(own > taken + 1 ? own - taken : 1));
  std::vector<const Served*> closable;
  for (const Served* other : active_)
    if (other != &m && !Runs(*other) && node_.open_weight_files(index(other)) != 0)
      closable.push_back(other);
  const auto close_next = [&]() {
    if (closable.empty()) return false;
    std::ignore = node_.SetActive(index(closable.front()), false);
    closable.erase(closable.begin());
    return true;
  };
  const std::size_t needed =
      node_.weight_files(owner) - node_.open_weight_files(owner);
  while (node_.open_weight_files() + needed > reserve && close_next()) {
  }
  auto opened = node_.SetActive(owner, true);
  // Refused anyway (the process's descriptors spent elsewhere): the rest of
  // them give theirs up, and it tries once more.
  if (!opened && !closable.empty()) {
    while (close_next()) {
    }
    opened = node_.SetActive(owner, true);
  }
  if (!opened) {
    return Error(std::format("model {}: its weights cannot be read: {}", m.name(), opened.error()));
  }
  lifecycle_.SetResidentChunks(m.name(), true);
  return {};
}

void Server::DeactivateIdleModels() {
  for (std::size_t i = 0; i < models_.size(); ++i) {
    if (!models_[i]->residency().active) {
      // Never refused: a file a read still uses closes at a later sync.
      std::ignore = node_.SetActive(static_cast<int>(i), false);
      // Release any revocable lifecycle detail F reservation for idle models
      // (M5-10) once weight files are deactivated.
      lifecycle_.SetResidentChunks(models_[i]->name(), false);
      (void)lifecycle_.DropIdleDetail(models_[i]->name());
    }
  }
}

Status Server::UndoSwap(Served& out, Served& in, std::span<const catalog::ExtentId> preexisting) {
  const std::set<catalog::ExtentId> kept(preexisting.begin(), preexisting.end());
  std::vector<catalog::ExtentId> newly_resident;
  if (auto listed = node_.Call(
          [&]() -> Status {
            for (const auto& [extent, generation] : in.everything().extents) {
              (void)generation;
              const auto view = node_.catalog().Describe(extent);
              if (!kept.contains(extent) && view && view->state == catalog::ExtentState::kResident)
                newly_resident.push_back(extent);
            }
            return {};
          },
          "listing only newly loaded extents of a failed swap");
      !listed)
    return listed;
  if (!newly_resident.empty())
    if (auto evicted = node_.Evict(newly_resident); !evicted) return evicted;
  for (const auto& [extent, generation] : out.everything().extents) {
    (void)generation;
    activation_protect_.push_back(extent);
  }
  if (auto room = MakeRoomForSwap(out, {}); !room) return room;
  std::vector<catalog::ExtentId> again;
  auto listed = node_.Call(
      [&]() -> Status {
        const catalog::Catalog& catalog = node_.catalog();
        for (const auto& [extent, generation] : out.everything().extents) {
          (void)generation;
          if (const auto view = catalog.Describe(extent);
              view && view->state != catalog::ExtentState::kResident) {
            again.push_back(extent);
          }
        }
        return {};
      },
      "listing a failed swap's extents");
  if (!listed) {
    return listed;
  }
  if (!again.empty()) {
    std::vector<engine::LoadStats> log;
    if (auto r = node_.Load(again, std::format("{} back after a failed swap", out.name()), log);
        !r) {
      return r;
    }
  }
  return out.AfterLoad();  // its checks after a load, as after a swap
}

// Driver-owned activation transaction. Catalog snapshots and eligibility checks
// run through node.Call; transfers and recovery wait only outside those calls.
// The saved closures survive every phase so rollback removes only new backing.
struct Server::Activation {
  Server& server;
  Served& m;
  SwapParts& parts;
  std::optional<bool> spill_state;
  Served* outgoing_model;
  std::size_t protected_before;
  std::vector<catalog::ExtentId> preexisting;
  catalog::Closure saved_state;
  bool state_was_spilled = true;
  PendingWeightEvictions pending;
  std::uint64_t completed_before = 0;
  std::uint64_t submitted_before = 0;
  bool restoring = false;
  // The incoming placement fits beside the active models (M6 P4): they stay
  // active, nothing of theirs is evicted or written back.
  bool co_resident = false;
  // The incoming model was active beside the outgoing one (a switch back to
  // a co-resident model that no longer fits beside the rest): its state is
  // resident and stays so through a failed swap's undo.
  bool incoming_was_active = false;
  bool outgoing_ended = false;
  bool outgoing_published = false;
  catalog::Closure saved_outgoing;
  // The whole-model control's victims (ServingOptions::whole_model_control):
  // every other model's resident weights, and whose they are.
  std::vector<catalog::ExtentId> whole;
  std::vector<std::pair<std::size_t, std::uint64_t>> whole_owners;  // model index, bytes
  // What of the incoming closure is not resident: reported as reloaded only
  // once the swap commits.
  std::uint64_t reloading_extents = 0;
  std::uint64_t reloading_bytes = 0;
  std::vector<catalog::ExtentId> extents;
  std::vector<catalog::ExtentId> unchanged;
  // What the outgoing state's write-back newly writes, charged to the
  // spill write budget: counted written once the swap retired it; given
  // back if the swap fails before it starts (RefundWriteBack); kept by a
  // swap that fails once it may have started (memory/spill_budget.h).
  std::uint64_t write_back_bytes = 0;
  WriteBacks write_backs;
  std::set<const Llm::Branch*> planned_drops;
  Clock::time_point evicted;
  Clock::time_point loaded;

  Activation(Server& owner, Served& incoming, SwapParts& measurement, std::optional<bool> spill)
      : server(owner),
        m(incoming),
        parts(measurement),
        spill_state(spill),
        outgoing_model(owner.resident()),
        protected_before(owner.activation_protect_.size()),
        evicted(measurement.requested) {
    server.displacing_ = &parts;
  }
  Activation(const Activation&) = delete;
  Activation& operator=(const Activation&) = delete;
  Activation(Activation&&) = delete;
  Activation& operator=(Activation&&) = delete;
  ~Activation() {
    server.displacing_ = nullptr;
    server.activation_protect_.resize(protected_before);
  }

  Status SnapshotIncoming() {
    auto before = server.node_.Stats();
    if (!before) {
      return std::unexpected(before.error());
    }
    parts.occupancy_requested = before->catalog_occupancy_bytes;
    for (const auto& [extent, generation] : m.everything().extents) {
      (void)generation;
      server.activation_protect_.push_back(extent);
    }
    if (auto snapshot = server.node_.Call(
            [&]() -> Status {
              for (const auto& [extent, generation] : m.everything().extents) {
                const auto view = server.node_.catalog().Describe(extent);
                if (!view || view->content_generation != generation || view->discarded ||
                    view->state == catalog::ExtentState::kQuarantined)
                  return Error("the incoming activation closure is stale or invalid");
                if (view->state == catalog::ExtentState::kResident) {
                  preexisting.push_back(extent);
                } else if (view->state == catalog::ExtentState::kNonresident) {
                  // Paged in from its source (an extent still parked from an
                  // eviction returns without a read and is not counted).
                  ++reloading_extents;
                  reloading_bytes += view->descriptor.size.value();
                }
              }
              for (const auto extent : m.state()) {
                const auto view = server.node_.catalog().Describe(extent);
                if (!view) return Error("the incoming state extent is absent");
                saved_state.extents.emplace_back(extent, view->content_generation);
                state_was_spilled =
                    state_was_spilled && view->state == catalog::ExtentState::kNonresident;
              }
              const std::set<catalog::ExtentId> cached(preexisting.begin(), preexisting.end());
              for (const auto extent : m.weights()) {
                if (cached.contains(extent))
                  parts.retained_incoming_weight_bytes +=
                      server.node_.catalog().Describe(extent)->descriptor.size.value();
              }
              return {};
            },
            "snapshotting incoming cache and saved state before activation");
        !snapshot)
      return snapshot;
    completed_before = server.node_.counting().read_completed_bytes.load();
    submitted_before = server.node_.counting().read_submitted_bytes.load();
    restoring = m.residency().written_back;
    incoming_was_active = m.residency().active;
    return {};
  }

  // A swap that failed: `current` runs again once its undo restored it
  // (none: the next activation loads one whole). An incoming model that
  // was active before keeps its place, its state never moved: no inactive
  // model holds state the reclaim order cannot reach.
  void Revert(Served* current) {
    server.SetResident(current);
    if (!incoming_was_active) return;
    server.AddResident(m);
    if (current != nullptr)
      server.AddResident(*current);
    else
      server.current_ = nullptr;
  }

  // The incoming model failed its checks after a load: its state, resident
  // since before when it was active, goes out written back, as an inactive
  // model's does.
  void WriteBackIncoming(std::string& error) {
    if (auto out = server.EvictPaged(m, /*weights=*/false); !out)
      error += std::format("; writing its state back: {}", out.error());
    else if (m.HasRetainedState() && !m.residency().written_back)
      Server::WroteBack(m);
  }

  // Remove restart records only once admission permits a load. Idle branches
  // spilled by reclaim retain their records until their own restore.
  void UnkeepIncoming() {
    if (m.llm()) {
      auto& in = static_cast<Llm&>(m);
      for (std::size_t i = 0; i < in.branches(); ++i) {
        if (auto b = in.branch(i); b && !(*b)->spilled()) {
          in.Unkeep(**b);
        }
      }
    }
  }

  void RekeepIncoming() {
    if (!restoring || !state_was_spilled || saved_state.extents.empty() || !m.llm()) return;
    bool intact = true;
    const auto checked = server.node_.Call(
        [&]() -> Status {
          for (const auto& [extent, generation] : saved_state.extents) {
            const auto view = server.node_.catalog().Describe(extent);
            intact = intact && view && view->content_generation == generation &&
                     view->state == catalog::ExtentState::kNonresident && !view->discarded;
          }
          return {};
        },
        "proving a failed incoming load still has whole saved generations");
    if (!checked || !intact) return;
    Server::WroteBack(m);
  }

  Status DiscardNewIncoming() {
    std::vector<catalog::ExtentId> newly_loaded;
    const std::set<catalog::ExtentId> cached(preexisting.begin(), preexisting.end());
    if (auto listed = server.node_.Call(
            [&]() -> Status {
              for (const auto& [extent, generation] : m.everything().extents) {
                (void)generation;
                const auto view = server.node_.catalog().Describe(extent);
                if (!cached.contains(extent) && view &&
                    view->state == catalog::ExtentState::kResident)
                  newly_loaded.push_back(extent);
              }
              return {};
            },
            "listing only additions to the incoming activation cache");
        !listed)
      return listed;
    return newly_loaded.empty() ? Status{} : server.node_.Evict(newly_loaded);
  }

  void AccountPendingWeights() {
    // One reclaim per model whose weights went, at their highest priority,
    // as memory::RunReclaim counts a weight batch: a model's weights are one
    // thing to restore, however many 2 MiB extents they span. The
    // whole-model control's weights are displaced, not reclaims: the
    // control evicts them whole, not through the order.
    std::vector<std::optional<double>> priorities(server.models_.size());
    std::vector<DisplacedWeights> by_model(server.models_.size());
    std::ignore = server.node_.Call(
        [&]() -> Status {
          const auto gone = [&](catalog::ExtentId extent,
                                std::optional<std::uint64_t> generation) {
            const auto view = server.node_.catalog().Describe(extent);
            return view && (!generation || view->content_generation == *generation) &&
                   (view->state == catalog::ExtentState::kNonresident ||
                    server.node_.scheduler().EvictionUnmapped(extent));
          };
          for (const auto& selected : pending.selected) {
            if (!gone(selected.extent, selected.generation)) continue;
            parts.evicted_weight_bytes += selected.candidate.bytes;
            if (const auto owner = selected.candidate.owner; owner < by_model.size()) {
              ++by_model[owner].extents;
              by_model[owner].bytes += selected.candidate.bytes;
              priorities[owner] =
                  std::max(priorities[owner].value_or(selected.priority), selected.priority);
            }
          }
          for (std::size_t i = 0; i < whole.size(); ++i) {
            if (!gone(whole[i], std::nullopt)) continue;
            const auto [owner, bytes] = whole_owners[i];
            parts.evicted_weight_bytes += bytes;
            ++by_model[owner].extents;
            by_model[owner].bytes += bytes;
          }
          return {};
        },
        "accounting only completed or parked weight evictions");
    for (const auto& priority : priorities)
      if (priority) memory::RaiseReclaimInflation(*priority);
    for (std::size_t i = 0; i < by_model.size(); ++i)
      AddDisplaced(parts.displaced, server.models_[i]->name(), by_model[i].extents,
                   by_model[i].bytes);
  }

  // The whole-model control (D-036, D-055): every other model's resident
  // weights go with the swap, whatever the reclaim order would keep.
  Status CollectWhole() {
    whole.clear();
    whole_owners.clear();
    if (!server.options_.whole_model_control) return {};
    const std::set<catalog::ExtentId> incoming = [&] {
      std::set<catalog::ExtentId> ids;
      for (const auto& [extent, generation] : m.everything().extents) ids.insert(extent);
      return ids;
    }();
    return server.node_.Call(
        [&]() -> Status {
          for (std::size_t i = 0; i < server.models_.size(); ++i) {
            if (server.models_[i].get() == &m) continue;
            for (const auto extent : server.models_[i]->weights()) {
              const auto view = server.node_.catalog().Describe(extent);
              if (view && view->state == catalog::ExtentState::kResident &&
                  !incoming.contains(extent)) {
                whole.push_back(extent);
                whole_owners.emplace_back(i, view->descriptor.size.value());
              }
            }
          }
          return {};
        },
        "listing the whole-model control's weights");
  }

  void PublishOutgoing() {
    if (outgoing_published || outgoing_model == nullptr || !parts.with_state) return;
    outgoing_published = true;
    // Every conversation dropped instead (the spill write budget refused
    // their write-backs): nothing of it is on disk to restore.
    if (outgoing_model->HasRetainedState()) {
      Server::WroteBack(*outgoing_model);
    } else {
      outgoing_model->StateWrittenBack(false);
      Server::ClearWrittenBack(*outgoing_model);
    }
  }

  void RefundWriteBack() { server.spill_writes_.Refund(std::exchange(write_back_bytes, 0)); }

  void KeepOutgoingAfterFailedUndo() {
    if (outgoing_model == nullptr || !parts.with_state || saved_outgoing.extents.empty()) return;
    std::vector<catalog::ExtentId> restored;
    auto proved = server.node_.Call(
        [&]() -> Status {
          for (const auto& [extent, generation] : saved_outgoing.extents) {
            const auto view = server.node_.catalog().Describe(extent);
            const auto* source = server.node_.scheduler().SourceOf(extent);
            if (!view || view->content_generation != generation ||
                view->saved_generation != generation || view->discarded || source == nullptr ||
                !source->write_back ||
                (view->state != catalog::ExtentState::kResident &&
                 view->state != catalog::ExtentState::kNonresident))
              return Error("outgoing saved generations cannot be proven after failed undo");
            if (view->state == catalog::ExtentState::kResident)
              restored.push_back(extent);
            else if (!view->preserved)
              return Error("outgoing saved state is not preserved");
          }
          return {};
        },
        "proving the completed outgoing spill after failed undo");
    // Every extent is proven saved at its snapshot generation. An undo only
    // restored it; no outgoing request ran. Release that restored subset
    // unchanged before advertising the model as wholly spilled again.
    if (proved && !restored.empty()) proved = server.node_.Evict(restored, {.unchanged = true});
    if (proved)
      proved = server.node_.Call(
          [&]() -> Status {
            for (const auto& [extent, generation] : saved_outgoing.extents) {
              const auto view = server.node_.catalog().Describe(extent);
              if (!view || view->content_generation != generation ||
                  view->saved_generation != generation || !view->preserved ||
                  view->state != catalog::ExtentState::kNonresident)
                return Error("outgoing state did not retire wholly to its saved generations");
            }
            return {};
          },
          "checking whole outgoing spill retirement after failed undo");
    if (proved)
      PublishOutgoing();
    else
      server.Log(std::format("failed undo's outgoing state was not kept: {}", proved.error()));
  }

  Status PartitionBacking(std::span<const catalog::ExtentId> selected,
                          std::vector<catalog::ExtentId>& release) {
    if (!server.handoff_) return {};
    const SwapPhaseTimer timer(server.options_.diagnostic_budget_cap_bytes
                                   ? &server.swap_host_phases_.partition_seconds
                                   : nullptr);
    std::vector<SwapBackingExtent> missing;
    std::vector<SwapBackingExtent> donors;
    std::uint64_t occupancy = 0;
    const auto listed = server.node_.Call(
        [&]() -> Status {
          const auto describe =
              [&](catalog::ExtentId extent) -> std::expected<SwapBackingExtent, std::string> {
            const auto view = server.node_.catalog().Describe(extent);
            const auto* source = server.node_.scheduler().SourceOf(extent);
            if (!view || source == nullptr)
              return Error("a swap extent has no descriptor or source");
            SwapBackingExtent result{
                .extent = extent, .bytes = view->descriptor.size.value(), .backing = std::nullopt};
            if (source->backing && source->backing->size.value() == result.bytes)
              result.backing = SwapBackingKey{.domain = view->descriptor.domain,
                                              .allocation_class = source->backing->allocation_class,
                                              .size = source->backing->size.value()};
            return result;
          };
          for (const auto& [extent, generation] : m.everything().extents) {
            (void)generation;
            const auto view = server.node_.catalog().Describe(extent);
            if (view && view->state != catalog::ExtentState::kResident) {
              auto entry = describe(extent);
              if (!entry) return std::unexpected(entry.error());
              missing.push_back(*entry);
            }
          }
          for (const auto extent : selected) {
            const auto view = server.node_.catalog().Describe(extent);
            if (view && view->state == catalog::ExtentState::kResident) {
              auto entry = describe(extent);
              if (!entry) return std::unexpected(entry.error());
              donors.push_back(*entry);
            }
          }
          occupancy = server.node_.catalog().OccupancyOf(server.node_.domain()).Total().value();
          return {};
        },
        "partitioning selected donor backing by actual class and size");
    if (!listed) return listed;
    const auto partition = ReleaseForHandoff(server.node_.domain(), occupancy,
                                             server.node_.budget().value(), missing, donors);
    if (!partition) return std::unexpected(partition.error());
    release = *partition;
    return {};
  }

  catalog::Closure SelectedWeights() {
    catalog::Closure closure;
    for (const auto& selected : pending.selected)
      closure.extents.emplace_back(selected.extent, selected.generation);
    return closure;
  }

  void RecordEvictionSplit(const scheduler::SwapReport& report) {
    if (!parts.diagnostic.enabled || report.started == Clock::time_point{}) return;
    parts.diagnostic.eviction_split_available = true;
    const auto ns = [](Clock::time_point at) {
      return static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count());
    };
    parts.diagnostic.scheduler_started_ns = ns(report.started);
    parts.diagnostic.scheduler_evicted_ns = ns(report.evicted);
    parts.diagnostic.scheduler_loaded_ns = ns(report.loaded);
    parts.diagnostic.eviction_prepare_seconds = Seconds(report.started - parts.requested);
    parts.diagnostic.eviction_retire_seconds = Seconds(report.evicted - report.started);
  }

  // A failed post-load check must never leave an unchecked incoming model
  // available: a swap restores the old model and its cached backing; a first
  // load removes only what it added.
  Status UnloadInvalidIncoming(std::string error) {
    if (co_resident) {
      // Only what it added comes out; the models beside it never moved, and
      // the one that ran before runs again. Its own state goes out written
      // back, as an inactive model's does.
      if (auto cleaned = DiscardNewIncoming(); !cleaned)
        error += std::format("; cleaning its new extents: {}", cleaned.error());
      server.Deactivate(m);
      WriteBackIncoming(error);
      if (outgoing_model != nullptr) server.AddResident(*outgoing_model);
      RekeepIncoming();
      return Error(std::move(error));
    }
    if (outgoing_model != nullptr) {
      if (auto undone = server.UndoSwap(*outgoing_model, m, preexisting); undone) {
        server.SetResident(outgoing_model);
      } else {
        error += std::format("; undoing it: {}", undone.error());
        server.SetResident(nullptr);
        KeepOutgoingAfterFailedUndo();
      }
      if (incoming_was_active) WriteBackIncoming(error);
      RekeepIncoming();
      return Error(std::move(error));
    }
    if (auto cleaned = DiscardNewIncoming(); !cleaned)
      error += std::format("; cleaning its new extents: {}", cleaned.error());
    server.SetResident(nullptr);
    // Active before (left beside a recovered model): its state goes out.
    if (incoming_was_active) WriteBackIncoming(error);
    RekeepIncoming();
    return Error(std::move(error));
  }

  Status PrepareFirstLoad() {
    // Nothing resident: the first load of its weights (its state is
    // resident since setup, or written back by a swap that failed and
    // could not be undone: restored with them).
    // A co-resident model left active when the running one was recovered
    // goes out as a swap's co-residents do (within the spill budget, all of
    // them admitted before any moves); then whatever another model still
    // holds from a swap that failed and could not be undone (state written
    // back).
    if (auto retired = RetireCoResidents(); !retired) return retired;
    for (const auto& other : server.models_) {
      if (other.get() != &m) {
        if (auto r = server.EvictPaged(*other, /*weights=*/false); !r) return r;
        if (other->HasRetainedState() && !other->residency().written_back)
          Server::WroteBack(*other);
      }
    }
    // And the workspace only they used: the incoming closure names its own.
    auto spare = server.SpareWorkspace(m);
    if (!spare) return std::unexpected(spare.error());
    if (!spare->empty()) {
      if (auto r = server.node_.Evict(std::move(*spare)); !r) return r;
    }
    // Every model's plans and graphs stay charged inside the budget: room
    // for the whole load is made through the reclaim order first, as a
    // swap's is, or a load after a failed swap (or a recovery) could be
    // refused for room again and again with nothing to free it.
    if (auto r = CollectWhole(); !r) return r;
    return server.MakeRoomForSwap(m, whole, &pending);
  }

  Status LoadFirst() {
    std::vector<catalog::ExtentId> victims = whole;
    for (const auto& selected : pending.selected) victims.push_back(selected.extent);
    std::vector<catalog::ExtentId> release;
    if (auto partition = PartitionBacking(victims, release); !partition) return partition;
    scheduler::SwapReport report;
    UnkeepIncoming();
    const Status loaded_result =
        server.node_.Swap(std::move(victims), m.everything(), server.handoff_, report,
                          std::move(release), SelectedWeights());
    AccountPendingWeights();
    if (loaded_result) RecordEvictionSplit(report);
    evicted = report.evicted == Clock::time_point{} ? evicted : report.evicted;
    parts.evicted += report.evictions;
    parts.loaded = report.loads;
    if (!loaded_result) {
      if (auto cleaned = DiscardNewIncoming(); !cleaned)
        server.Log(
            std::format("failed first-load additions could not be cleaned: {}", cleaned.error()));
      RekeepIncoming();
      return loaded_result;
    }
    loaded = Clock::now();
    return {};
  }

  // The outgoing model stops running: its pipelined work drained, its
  // request on its stream ended and its weights' use recorded. Once. The
  // caller yields only at a completed unit: its request is released even
  // when the incoming closure is cached and no weight victim is needed.
  // A model in a lane (M6 P4b) keeps its request: its cohort goes on beside
  // the incoming one, which only a co-resident placement brings in.
  Status EndOutgoing() {
    if (outgoing_ended) return {};
    Served& out = *outgoing_model;
    if (out.llm()) {
      if (auto drained = static_cast<Llm&>(out).DrainPipelined(/*discard_if_ran=*/false);
          !drained) {
        return drained;
      }
    }
    if (!server.InLane(out) && server.node_.InRequest(out.paged().stream())) {
      if (auto ended = server.node_.EndRequest(out.paged().stream()); !ended) return ended;
    }
    if (auto used = server.RecordWeightUse(out); !used) return used;
    outgoing_ended = true;
    return {};
  }

  // Whether the incoming placement fits beside every active model (M6 P4),
  // once the outgoing model stopped running (EndOutgoing, before either way):
  // room for what of its closure is missing, made from the budget's free
  // room and the reclaim order without any active model's weights,
  // workspace or state (plans, graphs and inactive models' weights may go).
  // Then the activation only loads (LoadFirst), and the models beside it
  // stay active with their state resident. Not for the whole-model control
  // (a measurement arm that displaces whole models) or a caller that asks
  // for the outgoing state written back. A refusal leaves nothing selected:
  // the swap (time-slicing) follows.
  bool PrepareCoResident() {
    if (server.options_.whole_model_control || server.options_.single_resident_control ||
        spill_state.value_or(false))
      return false;
    // Tried only when it can succeed from the free room, what an earlier
    // activation's release tail is still evicting (MakeRoomForSwap waits for
    // it; the incoming model's own evicting extents free nothing for it) and
    // inactive models' resident weights alone, so a placement that cannot
    // fit takes no plan or graph before the swap (which may not need them).
    std::uint64_t room = 0;
    if (auto free = server.node_.FreeBytes(); free)
      room = *free;
    else
      return false;
    if (reloading_bytes > room) {
      std::vector<catalog::ExtentId> idle;
      for (const auto& other : server.models_) {
        if (other.get() == &m || other->residency().active) continue;
        const auto weights = other->weights();
        idle.insert(idle.end(), weights.begin(), weights.end());
      }
      const auto counted = server.node_.Call(
          [&]() -> Status {
            const auto& catalog = server.node_.catalog();
            std::uint64_t evicting = catalog.OccupancyOf(server.node_.domain()).evicting.value();
            for (const auto& [extent, generation] : m.everything().extents) {
              (void)generation;
              const auto view = catalog.Describe(extent);
              if (view && view->state == catalog::ExtentState::kEvicting)
                evicting -= std::min(evicting, view->descriptor.size.value());
            }
            room += evicting;
            for (const auto extent : idle) {
              const auto view = catalog.Describe(extent);
              if (view && view->state == catalog::ExtentState::kResident &&
                  catalog::Catalog::Evictable(*view))
                room += view->descriptor.size.value();
            }
            return {};
          },
          "sizing inactive weights and release tails for a co-resident placement");
      if (!counted || reloading_bytes > room) return false;
    }
    const std::size_t mark = server.activation_protect_.size();
    for (const Served* other : server.active_) {
      if (other == &m) continue;
      for (const auto& [extent, generation] : other->everything().extents) {
        (void)generation;
        server.activation_protect_.push_back(extent);
      }
      for (const auto extent : other->state()) server.activation_protect_.push_back(extent);
      for (const auto extent : other->kept_state()) server.activation_protect_.push_back(extent);
    }
    const Status made = server.MakeRoomForSwap(m, {}, &pending);
    server.activation_protect_.resize(mark);
    if (!made) {
      pending = {};
      return false;
    }
    co_resident = true;
    return true;
  }

  // The swap's other way out (time-slicing): every active model other than
  // the outgoing one goes out with it, its conversation state written back
  // (PrepareFirstLoad's rule), so no inactive model keeps state the
  // reclaim order cannot reach. Within the spill budget, as the outgoing
  // model's write-back: all of them counted whole (with the outgoing
  // model's, when its state goes too), a swap they would not fit refused
  // before any of them moves.
  Status RetireCoResidents() {
    std::vector<Served*> retiring;
    for (Served* other : server.active_)
      if (other != &m && other != outgoing_model) retiring.push_back(other);
    if (retiring.empty()) return {};
    // Less what the spill write budget will drop instead of writing back
    // (EvictPaged's ChargeWriteBacks): the retiring models' write-backs are
    // charged first, in this order, then the outgoing model's (its own
    // preflight, PrepareOutgoing's, asks again once these are charged).
    std::vector<Llm*> charged;
    for (Served* other : retiring)
      if (other->llm()) charged.push_back(&static_cast<Llm&>(*other));
    if (parts.with_state) charged.push_back(&static_cast<Llm&>(*outgoing_model));
    const std::set<const Llm::Branch*> dropping = server.PlannedDrops(charged);
    if (Server::LiveDrop(dropping))
      return Error("the spill write budget refuses the write-back of a live request's state");
    if (!server.SpillBudgetFits(0, {.out = parts.with_state ? outgoing_model : nullptr,
                                    .in = &m,
                                    .retiring = retiring,
                                    .dropping = &dropping}))
      return Error("the swap's retained request state exceeds the spill budget");
    for (Served* other : retiring) {
      if (other->llm()) {
        auto& l = static_cast<Llm&>(*other);
        if (auto drained = l.DrainPipelined(/*discard_if_ran=*/false); !drained) return drained;
        // Kept across a restart (D-105): as the outgoing model's, each
        // conversation's owed restore first, so the write-back holds it.
        if (l.keeps()) {
          for (std::size_t i = 0; i < l.branches(); ++i) {
            if (auto b = l.branch(i); b && l.ResidentStateBytes(**b) != 0) (void)l.SettleIdle(**b);
          }
        }
      }
      if (server.node_.InRequest(other->paged().stream())) {
        if (auto ended = server.node_.EndRequest(other->paged().stream()); !ended) return ended;
      }
      std::uint64_t written = 0;
      if (other->llm()) {
        if (!server.KeepWithinSpillBudget(0, {.out = other, .in = &m, .dropping = &dropping}))
          return Error("the swap's retained request state exceeds the spill budget");
        auto& l = static_cast<Llm&>(*other);
        for (std::size_t i = 0; i < l.branches(); ++i)
          if (auto b = l.branch(i); b) written += l.ResidentStateBytes(**b);
      }
      std::uint64_t sent = 0;
      if (auto r = server.EvictPaged(*other, /*weights=*/false, &sent); !r) return r;
      parts.spilled_bytes += written;
      parts.evicted += sent;
      if (other->HasRetainedState() && !other->residency().written_back) Server::WroteBack(*other);
      server.Deactivate(*other);
    }
    return {};
  }

  Status PrepareOutgoing() {
    Served& out = *outgoing_model;
    if (auto ended = EndOutgoing(); !ended) return ended;
    const bool conversation = out.llm() && out.HasRetainedState();
    parts.with_state = out.llm() && spill_state.value_or(conversation);
    if (auto retired = RetireCoResidents(); !retired) return retired;
    const SpillView view{.out = &out, .in = &m};
    if (parts.with_state) {
      auto& l = static_cast<Llm&>(out);
      // The spill budget holds a swap's write-back too, counted as the swap
      // leaves it: all the outgoing model's state on disk, the incoming
      // model's resident (its conversations, which then stop counting, are
      // never deleted for it). Past it, the least recently used spilled
      // conversations are deleted first, the outgoing model's among them,
      // but only once the swap's room is made below: one a request holds
      // is not, and a swap that would not fit even with every other one
      // deleted is refused here, before anything moves or is deleted.
      // Less what the spill write budget will drop instead (applied below,
      // once the room is made): a paused request too large to write back
      // past it never blocks the switch.
      const std::array<Llm*, 1> charged{&l};
      planned_drops = server.PlannedDrops(charged);
      if (Server::LiveDrop(planned_drops)) {
        return Error(std::format(
            "the spill write budget refuses the write-back of a live request's state on {}",
            out.name()));
      }
      if (!server.SpillBudgetFits(0, {.out = &out, .in = &m, .dropping = &planned_drops})) {
        return Error("the swap's retained request state exceeds the spill budget");
      }
      // Kept across a restart (D-105): each conversation's last verify's
      // owed restore runs first (no request holds the stream during a
      // swap), so the write-back holds it whole. Before the room is sized:
      // whatever it charges is counted there.
      if (l.keeps()) {
        for (std::size_t i = 0; i < l.branches(); ++i) {
          if (auto b = l.branch(i); b && l.ResidentStateBytes(**b) != 0) {
            (void)l.SettleIdle(**b);
          }
        }
      }
      // A fork's blocks mapped from another branch refuse eviction, and
      // would be counted and written back twice: each branch's made its own
      // first (D-146, as EvictPaged does), before the generations are
      // captured and the room is sized, so both see the private copies.
      // The copies grow under the budget; one refused releases its branch
      // (its next turn prefills), which frees its state for the swap too.
      l.UnshareState();
    }
    // Its plans and graphs stay (D-090 as amended 2026-10-02): charged
    // inside the budget, they go only when the reclaim order needs their
    // room, here first if the incoming model does not fit beside them. The
    // room is checked again after each reclaim, and a swap it cannot make
    // room for is refused before anything moves. What goes out is its kept
    // state and, with its conversation state, all of that (how much a
    // write-back writes, and whether the budget deletes some of it, does
    // not change what the swap frees; the reclaim order spills no idle
    // state here); of its weights, only what the reclaim order selects
    // (partial eviction), or all of them under the whole-model control.
    const std::vector<catalog::ExtentId> kept = out.kept_state();
    // What of the shared workspace only the outgoing model used goes out
    // with it (scratch: nothing is written back), so the incoming
    // model's closure, which names its own prefix, fits beside the rest.
    auto spare = server.SpareWorkspace(m);
    if (!spare) return std::unexpected(spare.error());
    const std::uint64_t graphs_before = out.graphs().kept + m.graphs().kept;
    {
      if (auto r = CollectWhole(); !r) return r;
      std::vector<catalog::ExtentId> going = kept;
      going.insert(going.end(), whole.begin(), whole.end());
      going.insert(going.end(), spare->begin(), spare->end());
      if (parts.with_state) {
        const std::vector<catalog::ExtentId> state = out.state();
        going.insert(going.end(), state.begin(), state.end());
        for (const catalog::ExtentId extent : out.unchanged_state()) {
          if (std::ranges::find(state, extent) == state.end()) {
            going.push_back(extent);
          }
        }
      }
      if (auto room = server.MakeRoomForSwap(m, going, &pending); !room) return room;
    }
    if (parts.with_state) {
      auto& l = static_cast<Llm&>(out);
      // The room is made, so the swap goes ahead unless the node fails it.
      // Each conversation's write-back is worth its writes and within the
      // spill write budget (D-055 as amended 2026-12-17), or its state is
      // dropped now (the miss reason `write budget`), never written past
      // the budget nor charged in part: after the swap's refusals, so a
      // swap refused keeps every state resident. A paused request's state
      // too: its continuation keeps every token and input (ChatResume), so
      // it prefills them again when it resumes. Its charge goes back if
      // the swap fails before its write-back starts (SwapResident).
      auto charged = server.ChargeWriteBacks(l);
      if (!charged) return std::unexpected(charged.error());
      write_backs = std::move(*charged);
      write_back_bytes = write_backs.charged;
      if (write_backs.dropped + write_backs.paused != 0) {
        server.Log(std::format(
            "swap {} -> {}: {} idle conversations and {} paused requests' state dropped, not "
            "written back (the spill write budget): paused requests prefill again",
            out.name(), m.name(), write_backs.dropped, write_backs.paused));
      }
      // The generations it saves (a failed undo proves them), once the
      // drops above changed what it holds.
      if (auto saved = server.node_.Call(
              [&]() -> Status {
                for (const auto extent : out.state()) {
                  const auto view = server.node_.catalog().Describe(extent);
                  if (!view) return Error("the settled outgoing state extent is absent");
                  saved_outgoing.extents.emplace_back(extent, view->content_generation);
                }
                return {};
              },
              "snapshotting settled outgoing state generations");
          !saved) {
        RefundWriteBack();
        return saved;
      }
      // The budget's deletions now, which the check above found enough
      // (nothing since spilled or restored; a deletion that fails still
      // refuses the swap before anything moves).
      if (!server.KeepWithinSpillBudget(0, view)) {
        RefundWriteBack();
        return Error("the swap's retained request state exceeds the spill budget");
      }
      // What it deleted of the outgoing model's own is not written back.
      server.RefundDeleted(l, write_backs);
      write_back_bytes = write_backs.charged;
      // The swap moves its state from here: its entries' claims drop (R4;
      // claimed blocks are not evicted), and until R5 an entry's state
      // follows its branch's write-back. A swap refused above, before
      // anything moved, left them claimed.
      for (std::size_t i = 0; i < l.branches(); ++i) {
        if (auto b = l.branch(i); b) l.SourceChanged(**b, SourceChange::kSpilled);
      }
      // Entries that outlived their branches are spilled onto the entry
      // store where it admits them (R5b2c), else go with it, the blocks
      // only they held evicted now (EvictPaged's).
      if (ServingRetention* retention = server.retention_entries()) {
        server.SpillEntries(l, retention->Outlived(&l), /*pressure=*/true, view);
        retention->Departs(&l);
        // Their room-making may delete its conversations charged above:
        // those are not written back, their charges go back.
        server.RefundDeleted(l, write_backs);
        write_back_bytes = write_backs.charged;
      }
      if (const Status collected = l.CollectDetached(); !collected) {
        server.Log(std::format("swapping out {}: {}", l.name(), collected.error()));
      }
      // Its state first, so its write-backs start first; what nothing wrote
      // since its slot's spill file last held it is released without
      // writing (an incremental spill), before the swap.
      unchanged = out.unchanged_state();
      for (const catalog::ExtentId extent : out.state()) {
        if (std::ranges::find(unchanged, extent) == unchanged.end()) {
          extents.push_back(extent);
        }
      }
      // What it writes back: its resident state (a conversation the reclaim
      // order spilled already is on disk, and passed over).
      for (std::size_t i = 0; i < l.branches(); ++i) {
        if (auto b = l.branch(i); b) {
          parts.spilled_bytes += l.ResidentStateBytes(**b);
        }
      }
    }
    extents.insert(extents.end(), kept.begin(), kept.end());
    extents.insert(extents.end(), whole.begin(), whole.end());
    for (const auto& selected : pending.selected) extents.push_back(selected.extent);
    extents.insert(extents.end(), spare->begin(), spare->end());
    const std::uint64_t graphs_after = out.graphs().kept + m.graphs().kept;
    parts.dropped_graphs = graphs_before > graphs_after ? graphs_before - graphs_after : 0;
    return {};
  }

  Status SwapResident() {
    Served& out = *outgoing_model;
    UnkeepIncoming();
    if (!unchanged.empty()) {
      if (auto r = server.node_.Evict(unchanged, {.unchanged = true}); !r) {
        RefundWriteBack();  // releases without writing: nothing written yet
        out.StateWrittenBack(false);
        if (auto undone = server.UndoSwap(out, m, preexisting); !undone) {
          Revert(nullptr);  // the next activation loads one whole
        }
        RekeepIncoming();
        return r;
      }
    }
    scheduler::SwapReport report;
    std::vector<catalog::ExtentId> release;
    if (auto partition = PartitionBacking(extents, release); !partition) {
      RefundWriteBack();
      if (auto undone = server.UndoSwap(out, m, preexisting); !undone) Revert(nullptr);
      RekeepIncoming();
      return partition;
    }
    const std::uint64_t writes_before =
        server.node_.counting().write_submitted_bytes.load(std::memory_order_relaxed);
    const auto swapped = server.node_.Swap(std::move(extents), m.everything(), server.handoff_,
                                           report, std::move(release), SelectedWeights());
    AccountPendingWeights();
    if (!swapped) {
      const auto& r = swapped;
      // No write submitted: the charge goes back; otherwise it stays.
      if (server.node_.counting().write_submitted_bytes.load(std::memory_order_relaxed) ==
          writes_before) {
        RefundWriteBack();
      }
      if (parts.with_state) {
        out.StateWrittenBack(false);
      }
      // Never the process: whatever of the incoming model came in goes out
      // again and the outgoing one comes back whole, so both stay usable and
      // only the request that needed the swap fails.
      if (auto undone = server.UndoSwap(out, m, preexisting); undone) {
        server.Log(std::format("swap {} -> {} failed and was undone: {}", out.name(), m.name(),
                               r.error()));
      } else {
        server.Log(
            std::format("swap {} -> {} failed ({}) and could not be undone ({}): no model is "
                        "resident until the next one loads whole",
                        out.name(), m.name(), r.error(), undone.error()));
        KeepOutgoingAfterFailedUndo();
        Revert(nullptr);
      }
      RekeepIncoming();
      return r;
    }
    RecordEvictionSplit(report);
    if (parts.with_state) server.spill_writes_.Wrote(write_back_bytes);
    evicted = report.evicted;
    loaded = report.loaded;
    parts.evicted += report.evictions;
    parts.loaded = report.loads;
    return {};
  }

  void AccountTransfer() {
    if (parts.diagnostic.enabled)
      parts.diagnostic.creates_loaded = server.node_.backing_create_counts();
    parts.evict = Seconds(evicted - parts.requested);
    Clock::time_point restored = evicted;
    if (restoring) {
      restored = std::max(restored, server.times_.Latest(m.state()));
      parts.restore = Seconds(restored - evicted);
    }
    parts.page_in = Seconds(loaded - restored);
    parts.read_bytes = server.node_.counting().read_completed_bytes.load() - completed_before;
    parts.read_submitted_bytes =
        server.node_.counting().read_submitted_bytes.load() - submitted_before;
  }

  Status ValidateIncoming() {
    if (co_resident)
      server.AddResident(m);
    else
      server.SetResident(&m);
    // A switch to a model that stayed active with its whole closure resident
    // (M6 P4b): nothing of it was loaded since its last activation checked
    // it, so its checks after a load and its prewarm are not repeated. Its
    // places are still checked (cached on the scheduler's placement changes,
    // so nearly free when nothing moved): an idle active model's state can
    // change places while another runs (the reclaim order, R3e's shared
    // blocks), and a moved place under a kept graph must never run.
    const bool warm = server.options_.coresident_switch_skip && co_resident &&
                      incoming_was_active && !restoring &&
                      preexisting.size() == m.everything().extents.size();
    if (!warm) {
      if (auto r = m.AfterLoad(); !r) {
        return UnloadInvalidIncoming(std::format("{} after its load: {}", m.name(), r.error()));
      }
    }
    // Its places still pinned where it registered them (D-090).
    std::size_t unpinned = 0;
    const std::vector<catalog::ExtentId> managed = m.paged().managed_extents();
    if (auto r = server.node_.Call(
            [&]() -> Status {
              for (const catalog::ExtentId extent : managed) {
                unpinned += server.node_.scheduler().PlacePinned(extent) ? 0 : 1;
              }
              return {};
            },
            "checking places");
        !r) {
      return UnloadInvalidIncoming(std::format("checking incoming places failed: {}", r.error()));
    }
    if (unpinned != 0) {
      return UnloadInvalidIncoming(
          std::format("{} of {}'s {} extents are not pinned at their places", unpinned, m.name(),
                      managed.size()));
    }
    if (auto r = m.CheckPlaces(); !r) {
      return UnloadInvalidIncoming(std::format("{}'s places: {}", m.name(), r.error()));
    }
    // Synchronous prewarm runs before Commit() so swap readiness timestamps
    // and elapsed totals include it, and any hard capture fault aborts activation.
    if (warm) return {};
    // Off the request's path (M6 P5): a swap's prewarm waits for the node's
    // idle time (Server::RunDeferredPrewarm); the request's units lower
    // only the plans they use. A first load with nothing resident keeps it.
    if (server.options_.deferred_prewarm && outgoing_model != nullptr) {
      server.deferred_prewarm_ = &m;
      return {};
    }
    if (server.deferred_prewarm_ == &m) server.deferred_prewarm_ = nullptr;
    if (auto r = m.Prewarm(); !r) {
      return UnloadInvalidIncoming(std::format("{}'s prewarm: {}", m.name(), r.error()));
    }
    return {};
  }

  Status Commit() {
    PublishOutgoing();
    parts.reloaded_extents = reloading_extents;
    parts.reloaded_bytes = reloading_bytes;
    // After the prewarm, which may displace more of the outgoing weights:
    // what stays resident and what the record displaced add up to what was.
    if (outgoing_model != nullptr) {
      std::ignore = server.node_.Call(
          [&]() -> Status {
            for (const auto extent : outgoing_model->weights()) {
              const auto view = server.node_.catalog().Describe(extent);
              if (view && view->state == catalog::ExtentState::kResident)
                parts.retained_outgoing_weight_bytes += view->descriptor.size.value();
            }
            return {};
          },
          "measuring actual retained outgoing weights");
    }
    if (restoring) Server::ClearWrittenBack(m);
    server.page_read_bytes_ += parts.read_bytes;
    server.page_read_seconds_ += parts.page_in + parts.restore;
    if (parts.read_bytes > 0 && (parts.page_in + parts.restore) > 0.0) {
      server.pager_tuning_.ObserveWeightReadTransfer(parts.read_bytes,
                                                     parts.page_in + parts.restore);
    }
    parts.ready = Clock::now();
    parts.setup = Seconds(parts.ready - loaded);
    parts.total = Seconds(parts.ready - parts.requested);
    if (parts.diagnostic.enabled) {
      parts.diagnostic.ready = server.swap_host_phases_;
      parts.diagnostic.creates_ready = server.node_.backing_create_counts();
    }
    return {};
  }
};

Status Server::Activate(Served& m, SwapParts& parts, std::optional<bool> spill_state) {
  // Records' hashing waits while a swap moves the models (StateKeeper::
  // Quiet): their reads and the swap's share the drive.
  const StateKeeper::Quiet quiet(keeper_.get());
  parts = SwapParts{};
  last_activity_ = Clock::now();
  if (pool_released_) {
    // A release of the working set kept the node pool empty until the
    // runtime serves again (ReleaseWorkingSet): it grows back lazily now,
    // unless pressure from outside still holds it.
    pool_released_ = false;
    if (!pool_pressed_) node_.RestorePool();
  }
  if (resident() == &m) {
    return {};
  }
  const Served* const outgoing = resident();
  auto observer = SwapParts::Create(
      node_, outgoing != nullptr ? std::string_view(outgoing->name()) : std::string_view{},
      m.name());
  if (!observer) return std::unexpected(observer.error());
  parts = std::move(*observer);
  parts.requested = Clock::now();
  struct Measurement {
    Measurement(Server& s, SwapParts& p, std::shared_ptr<scheduler::EvictionReceipt> prev)
        : server(s), parts(p), previous(std::move(prev)) {}
    Measurement(const Measurement&) = delete;
    Measurement& operator=(const Measurement&) = delete;
    Measurement(Measurement&&) = delete;
    Measurement& operator=(Measurement&&) = delete;
    Server& server;
    SwapParts& parts;
    std::shared_ptr<scheduler::EvictionReceipt> previous;
    ~Measurement() {
      parts.ended_ = parts.ready == Clock::time_point{} ? Clock::now() : parts.ready;
      if (base::trace::Enabled()) TraceSwap(parts, parts.ended_);
      if (parts.diagnostic.enabled) {
        // Freeze driver phases and cumulative lane snapshots at activation
        // end. Observing this receipt after another activation never extends
        // these diagnostic intervals to include that activation.
        parts.diagnostic.finished = server.swap_host_phases_;
        parts.diagnostic.creates_finished = server.node_.backing_create_counts();
      }
      (void)server.node_.SetEvictionReceipt(std::move(previous));
      // Every issuing program has retired; resource-service evictions may
      // still be in flight. Seal without waiting for any of those events.
      const auto sealed = server.node_.Call(
          [&]() -> Status {
            parts.receipt_->Seal(
                server.node_.catalog().OccupancyOf(server.node_.domain()).Total().value());
            return {};
          },
          "sealing an activation's release receipt");
      parts.capture_failed_ = parts.capture_failed_ || !sealed;
      // The next activation short of room waits for this one's releases
      // still in flight before it reclaims (MakeRoomForSwap).
      if (sealed) server.release_tail_ = parts.receipt_;
    }
  } measurement{*this, parts, node_.SetEvictionReceipt(parts.receipt_)};
  // The activation is the incoming model's page-in need: its weight files
  // open now (inside the swap's timing), and whichever model is not
  // resident when this returns has its closed (the outgoing one's once its
  // weights are out).
  if (auto files = ActivateFiles(m); !files) {
    return files;
  }
  struct IdleFiles {
    explicit IdleFiles(Server& s) : server(s) {}
    IdleFiles(const IdleFiles&) = delete;
    IdleFiles& operator=(const IdleFiles&) = delete;
    IdleFiles(IdleFiles&&) = delete;
    IdleFiles& operator=(IdleFiles&&) = delete;
    Server& server;
    ~IdleFiles() { server.DeactivateIdleModels(); }
  } idle_files{*this};
  if (options_.diagnostic_budget_cap_bytes) {
    parts.diagnostic.enabled = true;
    parts.diagnostic.requested = swap_host_phases_;
    parts.diagnostic.creates_requested = node_.backing_create_counts();
    parts.diagnostic.requested_ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(parts.requested.time_since_epoch())
            .count());
  }
  Activation activation(*this, m, parts, spill_state);
  if (auto prepared = activation.SnapshotIncoming(); !prepared) return prepared;
  if (outgoing == nullptr) {
    if (auto prepared = activation.PrepareFirstLoad(); !prepared) return prepared;
    if (auto loaded = activation.LoadFirst(); !loaded) return loaded;
  } else if (auto ended = activation.EndOutgoing(); !ended) {
    return ended;
  } else if (activation.PrepareCoResident()) {
    if (auto loaded = activation.LoadFirst(); !loaded) return loaded;
  } else if (std::ranges::any_of(lanes_, [&](const Served* lane) { return lane != &m; })) {
    // Concurrent cohorts (M6 P4b): the other lanes' members hold their
    // state and requests mid-way, so no swap sends their models out. The
    // activation is refused before anything moved (the co-resident try took
    // nothing): its requests fail for room, to retry.
    return Error(std::format("{} does not fit beside the models whose cohorts run", m.name()));
  } else {
    if (auto prepared = activation.PrepareOutgoing(); !prepared) return prepared;
    if (auto swapped = activation.SwapResident(); !swapped) return swapped;
  }
  activation.AccountTransfer();
  if (auto valid = activation.ValidateIncoming(); !valid) return valid;
  return activation.Commit();
}

}  // namespace llmp::runtime
