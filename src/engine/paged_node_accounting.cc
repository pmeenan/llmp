// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <optional>

#include "engine/execution_contract.h"
#include "engine/paged_node_internal.h"

namespace llmp::engine {

bool PagedNode::Recharge(std::uint64_t total, bool force, std::uint64_t* shortfall) {
  const std::uint64_t past = total > host_floor_ ? total - host_floor_ : 0;
  return ChargeRuntime(host_extent_, host_charged_, past, force, shortfall, "plans and graphs",
                       host_domain_);
}

bool PagedNode::RechargeDeviceGraph(std::uint64_t total, bool force, std::uint64_t* shortfall) {
  const std::uint64_t past = total > device_graph_floor_ ? total - device_graph_floor_ : 0;
  return ChargeRuntime(device_graph_extent_, device_graph_charged_, past, force, shortfall,
                       "captured CUDA graphs", domain_);
}

bool PagedNode::SetTokenCharge(std::uint64_t bytes, std::uint64_t* shortfall) {
  return ChargeRuntime(token_extent_, token_charged_, bytes, bytes <= token_charged_, shortfall,
                       "native token histories", host_domain_);
}

bool PagedNode::SetRequestCharge(std::uint64_t bytes, std::uint64_t* shortfall) {
  return ChargeRuntime(request_extent_, request_charged_, bytes, bytes <= request_charged_,
                       shortfall, "request memory", host_domain_);
}

bool PagedNode::ChargeRuntime(catalog::ExtentId& held, std::uint64_t& charged, std::uint64_t bytes,
                              bool force, std::uint64_t* shortfall, std::string_view what,
                              catalog::DomainId target_domain) {
  const bool in_device_domain = target_domain == domain_;
  const std::uint64_t charge = (bytes + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
  if (charge == charged) {
    return true;
  }
  // Before the scheduler runs, or once it stopped, there is nothing to
  // charge against in the catalog, but a configured budget still bounds
  // non-forced pre-start growth.
  if (scheduler_ == nullptr || torn_down_) {
    const std::uint64_t cap = in_device_domain ? budget_.value() : host_budget_.value();
    const bool check_cap = in_device_domain ? cap > 0 : host_budget_set_;
    if (!torn_down_ && !force && charge > charged && check_cap) {
      const std::uint64_t occupancy = catalog_.OccupancyOf(target_domain).Total().value();
      const std::uint64_t pending =
          in_device_domain && !unified_memory_
              ? (device_graph_charged_ - charged)
              : (host_charged_ + token_charged_ + request_charged_ - charged);
      const std::uint64_t others = occupancy + pending;
      if (occupancy > cap || pending > cap - occupancy || charge > cap - others) {
        if (shortfall != nullptr) {
          *shortfall = others + charge - cap;
        }
        return false;
      }
    }
    charged = charge;
    return true;
  }
  // The catalog's charge, `size` (0: none), in place of what `held` books.
  const auto book = [&](std::uint64_t size) -> Status {
    if (size != 0) {
      auto extent = catalog_.AddExtent({.domain = target_domain,
                                        .memory_class = MemoryClass::kRuntime,
                                        .recovery = catalog::Recovery::kPinned,
                                        .size = Bytes(size),
                                        .content = {}},
                                       true);
      if (!extent) {
        return Error(std::format("charging the {}", what));
      }
      if (held.valid()) {
        if (!catalog_.ReleasePinned(held) || !catalog_.RemoveExtent(held)) {
          [[maybe_unused]] const auto released = catalog_.ReleasePinned(*extent);
          [[maybe_unused]] const auto removed = catalog_.RemoveExtent(*extent);
          return Error(std::format("forgetting the {}' charge", what));
        }
      }
      held = *extent;
    } else if (held.valid()) {
      if (!catalog_.ReleasePinned(held) || !catalog_.RemoveExtent(held)) {
        return Error(std::format("forgetting the {}' charge", what));
      }
      held = {};
    }
    return {};
  };
  bool fits = true;
  auto changed = RegionCatalog(
      [&]() -> Status {
        ForgetStaleCharges();
        const std::uint64_t occupancy = catalog_.OccupancyOf(target_domain).Total().value();
        const std::uint64_t others = occupancy - std::min(occupancy, charged);
        const std::uint64_t cap = in_device_domain ? budget().value() : host_budget_.value();
        const bool check_cap = in_device_domain || host_budget_set_;
        if (charge > charged && !force && check_cap && (others > cap || charge > cap - others)) {
          fits = false;
          if (shortfall != nullptr) {
            *shortfall = others + charge - cap;
          }
          return {};
        }
        if (auto booked = book(charge); !booked) return booked;
        // A larger device-domain charge displaces the pool's empty handles:
        // shed them now, so the caller's allocation follows their release.
        if (in_device_domain && charge > charged) scheduler_->RebalancePool();
        return {};
      },
      std::format("charging {}", what));
  if (!changed) {
    // Only the count is kept; the catalog's charge is what it was.
    return force;
  }
  if (in_device_domain && fits && charge > charged) {
    // The caller allocates what it was charged for (host memory, outside
    // the pool) when this returns: the handles the larger charge displaced
    // are released first, so physical use stays within the budget at that
    // allocation, not only once the lane's next turn sheds them (G3). If
    // the pool could not give them back, the charge is refused (forced, it
    // stands, counted and logged).
    std::uint64_t excess = 0;
    if (!SettleShed(what, &excess) && !force) {
      if (shortfall != nullptr) *shortfall = excess;
      if (RegionCatalog([&]() -> Status { return book(charged); },
                        std::format("returning the refused {}' charge", what))) {
        return false;
      }
      // The larger charge stays booked: its count follows it.
      charged = charge;
      return false;
    }
  }
  if (fits) {
    charged = charge;
  }
  return fits;
}

std::uint64_t PagedNode::host_reclaimable() const {
  if (host_asking_ == 0) return host_charged_;
  // The charge Recharge would book for the asking charge (ChargeHostFor
  // checked it cannot overflow): what its shortfall counts.
  const std::uint64_t total = host_counted() + host_asking_;
  const std::uint64_t past = total > host_floor_ ? total - host_floor_ : 0;
  return (past + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
}

std::uint64_t PagedNode::device_graph_reclaimable() const {
  if (device_graph_asking_ == 0) return device_graph_charged_;
  const std::uint64_t total = device_graph_total_ + device_graph_asking_;
  const std::uint64_t past = total > device_graph_floor_ ? total - device_graph_floor_ : 0;
  return (past + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
}

bool PagedNode::ChargeDeviceGraph(std::uint64_t bytes, bool required) {
  if (unified_memory_) {
    return ChargeHost(bytes, required);
  }
  if (bytes > UINT64_MAX - device_graph_total_ ||
      device_graph_total_ + bytes > UINT64_MAX - (kPagedExtent - 1)) {
    return false;
  }
  if (bytes == 0) {
    return true;
  }
  std::uint64_t shortfall = 0;
  if (RechargeDeviceGraph(device_graph_total_ + bytes, false, &shortfall)) {
    device_graph_total_ += bytes;
    return true;
  }
  for (int attempt = 0; attempt < 3 && shortfall != 0; ++attempt) {
    const std::uint64_t ask = (shortfall + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
    device_graph_asking_ = bytes;
    const std::uint64_t freed = AskReclaim(ask, ReclaimFor::kGraph);
    device_graph_asking_ = 0;
    if (freed == 0) {
      break;
    }
    shortfall = 0;
    if (RechargeDeviceGraph(device_graph_total_ + bytes, false, &shortfall)) {
      device_graph_total_ += bytes;
      return true;
    }
  }
  if (!required) {
    return false;
  }
  ++host_overcharges_;
  (void)RechargeDeviceGraph(device_graph_total_ + bytes, true, nullptr);
  device_graph_total_ += bytes;
  return true;
}

void PagedNode::UnchargeDeviceGraph(std::uint64_t bytes) {
  if (unified_memory_) {
    UnchargeHost(bytes);
    return;
  }
  device_graph_total_ -= std::min(bytes, device_graph_total_);
  (void)RechargeDeviceGraph(device_graph_total_, true, nullptr);
}

bool PagedNode::ChargeHost(std::uint64_t bytes, bool required) {
  return ChargeHostFor(bytes, required ? ReclaimFor::kPlan : ReclaimFor::kGraph, required);
}

bool PagedNode::ChargeHostFor(std::uint64_t bytes, ReclaimFor what, bool required) {
  CollectHostReleases();
  if (bytes > UINT64_MAX - host_total_ || host_total_ + bytes > UINT64_MAX - (kPagedExtent - 1))
    return false;
  if (bytes == 0) {
    return true;
  }
  std::uint64_t shortfall = 0;
  if (Recharge(host_total_ + bytes, false, &shortfall)) {
    host_total_ += bytes;
    return true;
  }
  // What the charge lacks (all of it or nothing), from other plans and
  // graphs only (a graph's only from what costs less to restore than a
  // graph). The charge moves in whole extents past the floor, so the ask is
  // the shortfall in whole extents, and the room is checked again after
  // each reclaim. The reclaimer offers and credits plans and graphs by what
  // they take off this charge (host_reclaimable), not only off the current
  // one (RE-155).
  for (int attempt = 0; attempt < 3 && shortfall != 0; ++attempt) {
    const std::uint64_t ask = (shortfall + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
    host_asking_ = bytes;
    const std::uint64_t freed = AskReclaim(ask, what);
    host_asking_ = 0;
    if (freed == 0) {
      break;
    }
    shortfall = 0;
    if (Recharge(host_total_ + bytes, false, &shortfall)) {
      host_total_ += bytes;
      return true;
    }
  }
  if (!required) {
    return false;
  }
  ++host_overcharges_;
  (void)Recharge(host_total_ + bytes, true, nullptr);
  host_total_ += bytes;
  return true;
}

namespace {

// What a refused metadata charge asks the reclaim order for: its shortfall
// in whole extents (the order frees whole candidates).
std::uint64_t MetadataAsk(std::uint64_t shortfall) {
  return shortfall > UINT64_MAX - (kPagedExtent - 1)
             ? shortfall
             : (shortfall + kPagedExtent - 1) / kPagedExtent * kPagedExtent;
}

}  // namespace

std::expected<std::shared_ptr<ExecutionMetadataAllowance>, std::string> PagedNode::AdmitMetadata(
    std::uint64_t bytes, std::uint64_t cap) {
  if (scheduler_ == nullptr || torn_down_)
    return Error("execution metadata admission needs a started node");
  std::string refused = "execution metadata admission did not complete";
  for (int attempt = 0; attempt < 3; ++attempt) {
    std::uint64_t shortfall = 0;
    std::optional<std::expected<std::shared_ptr<ExecutionMetadataAllowance>, std::string>> done;
    const auto posted = Call(
        [&]() -> Status {
          done = ExecutionMetadataAllowance::AdmitInBudget(
              catalog_, domain_, bytes, std::min(cap, budget().value()), &shortfall);
          return *done ? Status{} : Status{Error(done->error())};
        },
        "admitting retained execution metadata payment");
    // A completed admission is authoritative even when the call reports
    // otherwise (its catalog change was made).
    if (done && *done) return std::move(*done);
    refused = [&]() -> std::string {
      if (done) return done->error();
      return posted ? refused : posted.error();
    }();
    if (!done || shortfall == 0 || job_active_ ||
        AskReclaim(MetadataAsk(shortfall), ReclaimFor::kPlan) == 0)
      break;
  }
  return Error(std::move(refused));
}

Status PagedNode::ChargeMetadata(ExecutionMetadataAllowance& allowance, std::uint64_t bytes,
                                 std::uint64_t cap) {
  if (scheduler_ == nullptr || torn_down_)
    return Error("execution metadata growth needs a started node");
  Status result = Error("execution metadata growth did not complete");
  for (int attempt = 0; attempt < 3; ++attempt) {
    std::uint64_t shortfall = 0;
    std::optional<Status> done;
    const auto posted = Call(
        [&]() -> Status {
          done = allowance.ChargeOrGrowInBudget(catalog_, domain_, bytes,
                                                std::min(cap, budget().value()), &shortfall);
          return *done;
        },
        "growing retained execution metadata payment");
    // A completed charge is authoritative even when the call reports
    // otherwise (its catalog change was made).
    result = done ? *done : posted;
    if (result || !done || shortfall == 0 || job_active_ ||
        AskReclaim(MetadataAsk(shortfall), ReclaimFor::kPlan) == 0)
      break;
  }
  return result;
}

Status PagedNode::TrimMetadata(ExecutionMetadataAllowance& allowance) {
  if (scheduler_ == nullptr || torn_down_)
    return Error("execution metadata trim needs a started node");
  std::optional<Status> done;
  const auto posted = Call(
      [&]() -> Status {
        done = allowance.Trim(catalog_, domain_);
        return *done;
      },
      "trimming retained execution metadata payment");
  return done ? *done : posted;
}

bool PagedNode::TryChargeHost(std::uint64_t bytes) {
  if (job_active_ || torn_down_) return false;
  CollectHostReleases();
  if (bytes > UINT64_MAX - host_total_ || host_total_ + bytes > UINT64_MAX - (kPagedExtent - 1))
    return false;
  const std::uint64_t cap = unified_memory_ ? budget_.value() : host_budget_.value();
  const bool check_cap = unified_memory_ ? cap > 0 : host_budget_set_;
  if (scheduler_ == nullptr && check_cap && bytes > 0) {
    const std::uint64_t occupancy = catalog_.OccupancyOf(host_domain_).Total().value();
    if (occupancy > cap) return false;
    std::uint64_t remaining = cap - occupancy;
    if (host_total_ > remaining) return false;
    remaining -= host_total_;
    if (token_charged_ > remaining) return false;
    remaining -= token_charged_;
    if (request_charged_ > remaining) return false;
    remaining -= request_charged_;
    if (bytes > remaining) return false;
  }
  if (!Recharge(host_total_ + bytes, false, nullptr)) return false;
  host_total_ += bytes;
  return true;
}

std::uint64_t PagedNode::AskReclaim(std::uint64_t needed, ReclaimFor what,
                                    std::span<const ExtentId> protect) {
  if (!reclaimer_ || reclaiming_ || needed == 0) {
    return 0;
  }
  reclaiming_ = true;
  const std::uint64_t freed = reclaimer_(needed, what, protect);
  reclaiming_ = false;
  return freed;
}

std::uint64_t PagedNode::Shortfall(std::uint64_t bytes) const {
  const std::uint64_t occupancy = catalog_.OccupancyOf(domain_).Total().value();
  const std::uint64_t current_budget = budget().value();
  return occupancy > current_budget || bytes > current_budget - occupancy
             ? occupancy + bytes - current_budget
             : 0;
}

void PagedNode::CollectHostReleases() {
  if (!host_releases_) return;
  const auto bytes = host_releases_->bytes.exchange(0, std::memory_order_acq_rel);
  if (bytes != 0) UnchargeHost(bytes);
}

std::expected<HostPayment, std::string> PagedNode::PrepayHost(std::uint64_t bytes) {
  if (job_active_ || torn_down_ || !memory_)
    return Error("host result payment needs a live node outside a job");
  if (bytes == 0) return HostPayment{};
  if (!host_releases_) {
    // Allocate once, on the first nonempty result. Its original metadata
    // receipt stays with this shared owner even when a result outlives the
    // node. No node methods are needed to destroy that residual paid account.
    constexpr std::uint64_t kAllocationMetadataBytes = 64;
    constexpr auto kMetadata = sizeof(HostPayment::Releases) + kAllocationMetadataBytes;
    std::uint64_t charge = 0;
    if (__builtin_add_overflow(bytes, std::uint64_t{kMetadata}, &charge) ||
        !ChargeHostFor(charge, ReclaimFor::kPlan, false))
      return Error("owned host result bytes do not fit");
    auto* counter = new (std::nothrow) HostPayment::Releases(kMetadata);
    if (!counter) {
      UnchargeHost(charge);
      return Error("allocating paid host result release metadata failed");
    }
    host_releases_.reset(counter);
  } else if (!ChargeHostFor(bytes, ReclaimFor::kPlan, false)) {
    return Error("owned host result bytes do not fit");
  }
  return HostPayment(host_releases_.get(), bytes);
}

void PagedNode::UnchargeHost(std::uint64_t bytes) {
  host_total_ -= std::min(bytes, host_total_);
  (void)Recharge(host_total_, true, nullptr);
}

std::expected<std::uint64_t, std::string> PagedNode::FreeBytes() {
  CollectHostReleases();
  std::uint64_t free = 0;
  auto read = Call(
      [&]() -> Status {
        const std::uint64_t occupancy = catalog_.OccupancyOf(domain_).Total().value();
        free = occupancy < budget().value() ? budget().value() - occupancy : 0;
        return {};
      },
      "reading the free budget");
  if (!read) {
    return std::unexpected(read.error());
  }
  return free;
}

Status PagedNode::Load(std::vector<ExtentId> extents, std::string what,
                       std::vector<LoadStats>& log) {
  if (auto files = SyncWeightFiles(); !files) {
    return files;
  }
  LoadStats stats{.what = std::move(what), .extents = 0, .seconds = 0, .requests = 0, .pieces = 0};
  // The catalog is the scheduler's: read on its thread, where no eviction
  // or page-in changes it meanwhile.
  std::optional<catalog::Closure> closure;
  if (auto described = Call(
          [&]() -> Status {
            for (const ExtentId extent : extents) {
              const auto view = catalog_.Describe(extent);
              if (!view) return Error("a load names an extent the catalog does not hold");
              if (view->state != catalog::ExtentState::kResident) ++stats.extents;
            }
            auto of = catalog_.ClosureOfExtents(extents);
            if (!of) return Error("a load's closure");
            closure = std::move(*of);
            return {};
          },
          "describing a load");
      !described) {
    return described;
  }
  if (!closure) return Error("a load's closure");
  Done done;
  const std::uint64_t requests = counting_->requests.load(std::memory_order_relaxed);
  const std::uint64_t pieces = counting_->pieces.load(std::memory_order_relaxed);
  const auto start = std::chrono::steady_clock::now();
  if (auto posted =
          Post(std::make_unique<RunProgram>(done, *closure, sc::DeviceJob{}), done, stats.what);
      !posted) {
    return posted;
  }
  stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  // The load's reads have all completed, so their counts were made before.
  stats.requests = counting_->requests.load(std::memory_order_relaxed) - requests;
  stats.pieces = counting_->pieces.load(std::memory_order_relaxed) - pieces;
  log.push_back(std::move(stats));
  return {};
}

std::expected<std::shared_ptr<sc::EvictionReceipt>, std::string> PagedNode::NewEvictionReceipt(
    std::uint64_t observer_bytes) {
  struct PaidReceipt final : sc::EvictionReceipt {
    explicit PaidReceipt(HostPayment paid) : payment(std::move(paid)) {}
    HostPayment payment;
  };
  // Receipt/control block and observer allocation overhead, in addition to
  // the concrete observer payload. Its payment survives task/node teardown.
  constexpr std::uint64_t kMetadata = sizeof(PaidReceipt) + 128;
  if (observer_bytes > UINT64_MAX - kMetadata) return Error("eviction receipt metadata overflows");
  auto paid = PrepayHost(observer_bytes + kMetadata);
  if (!paid) return std::unexpected(paid.error());
  return std::make_shared<PaidReceipt>(std::move(*paid));
}

Status PagedNode::Evict(std::vector<ExtentId> extents, sc::EvictOptions options) {
  if (!options.receipt) options.receipt = eviction_receipt_;
  if (auto ended = EndRequestsOver(extents); !ended) {
    return std::unexpected(ended.error());
  }
  Done done;
  return Post(std::make_unique<EvictProgram>(done, std::move(extents), options), done,
              "an eviction");
}

Status PagedNode::Swap(std::vector<ExtentId> out, const catalog::Closure& in, bool handoff,
                       SwapReport& report, std::vector<ExtentId> release,
                       catalog::Closure weights) {
  if (auto files = SyncWeightFiles(); !files) {
    return files;
  }
  // Asked for between a request's steps: the requests holding what goes
  // out end first, since the swap would wait for their leases.
  if (!weights.extents.empty()) {
    auto checked = Call(
        [&]() -> Status {
          for (const auto& [extent, generation] : weights.extents) {
            const auto view = catalog_.Describe(extent);
            if (!view || view->content_generation != generation ||
                !catalog::Catalog::Evictable(*view))
              return Error("a selected idle weight is stale or held");
          }
          return {};
        },
        "validating selected idle weights before request retirement");
    if (!checked) return checked;
  }
  auto ended = EndRequestsOver(out);
  if (!ended) {
    return std::unexpected(ended.error());
  }
  Done done;
  auto swapped =
      Post(std::make_unique<SwapProgram>(done, std::move(out), in, handoff, report,
                                         std::move(release), std::move(weights), eviction_receipt_),
           done, "a swap");
  report.requests_ended = *ended;
  return swapped;
}

Status PagedNode::SubmitSwap(AsyncSwapHandle& handle, bool handoff) {
  if (auto files = SyncWeightFiles(); !files) {
    return files;
  }
  if (!handle.weights.extents.empty()) {
    auto checked = Call(
        [&]() -> Status {
          for (const auto& [extent, generation] : handle.weights.extents) {
            const auto view = catalog_.Describe(extent);
            if (!view || view->content_generation != generation ||
                !catalog::Catalog::Evictable(*view))
              return Error("a selected idle weight is stale or held");
          }
          return {};
        },
        "validating selected idle weights before request retirement");
    if (!checked) return checked;
  }
  auto ended = EndRequestsOver(handle.out);
  if (!ended) {
    return std::unexpected(ended.error());
  }
  handle.requests_ended = *ended;
  auto program = std::make_unique<SwapProgram>(handle.done, handle.out, handle.in, handoff,
                                               handle.report, handle.release, handle.weights,
                                               eviction_receipt_, handle.groups, handle.progress);
  if (!threads_.empty()) {
    handle.request_id = Submit(std::move(program));
  } else {
    handle.request_id = ++request_;
    if (!scheduler_->Start(handle.request_id, std::move(program), 1)) {
      return Error("a grouped swap was not admitted");
    }
  }
  handle.submitted = true;
  return {};
}

Status PagedNode::AwaitSwap(AsyncSwapHandle& handle) {
  if (!handle.submitted || handle.awaited) {
    return {};
  }
  Status result = Await(handle.done, "a swap", handle.request_id);
  handle.report.requests_ended = handle.requests_ended;
  handle.awaited = true;
  return result;
}

void PagedNode::CancelSwap(AsyncSwapHandle& handle) {
  if (handle.submitted && !handle.awaited) {
    Cancel(handle.request_id);
  }
}

std::expected<sc::SchedulerStats, std::string> PagedNode::Stats() {
  sc::SchedulerStats stats;
  if (auto r = Call(
          [&]() -> Status {
            stats = scheduler_->stats();
            stats.catalog_occupancy_bytes = catalog_.OccupancyOf(domain_).Total().value();
            return {};
          },
          "reading the scheduler's counters");
      !r) {
    return std::unexpected(r.error());
  }
  stats.backing_creates = backing_create_stats();
  stats.shed_waits = shed_wait_counts();
  stats.pool_churn = pool_churn();
  return stats;
}

std::expected<std::uint64_t, std::string> PagedNode::EndRequestsOver(
    std::span<const ExtentId> extents) {
  std::vector<std::uint32_t> holding;
  for (const auto& [stream, open] : requests_) {
    const auto& held = open->closure.extents;  // sorted by extent
    if (std::ranges::any_of(extents, [&held](ExtentId extent) {
          const auto at = std::ranges::lower_bound(held, extent, {},
                                                   &std::pair<ExtentId, std::uint64_t>::first);
          return at != held.end() && at->first == extent;
        })) {
      holding.push_back(stream);
    }
  }
  for (const std::uint32_t stream : holding) {
    if (auto ended = EndRequest(stream); !ended) {
      return std::unexpected(ended.error());
    }
  }
  return holding.size();
}

}  // namespace llmp::engine
