// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/pair_serving.h"

#include "runtime/pair_codec.h"
namespace llmp::runtime::pair {
bool ServingHooks::Add(Shard shard) {
  const auto& r = shard.ready;
  if (!shard.model || r.rank != rank_ || r.base_model_id.empty() || r.assignment_sha256.empty() ||
      r.artifact_digest.empty() || r.state_layout_hash.empty() || r.graph_io_schema_hash.empty())
    return false;
  Key key{r.base_model_id, r.assignment_sha256};
  return shards_.emplace(std::move(key), std::move(shard)).second;
}
const SwapReady* ServingHooks::Lookup(const Served& model) const {
  for (const auto& [key, s] : shards_)
    if (s.model == &model) return &s.ready;
  return nullptr;
}
Bytes ServingHooks::Offer(std::uint64_t session) {
  session_ = session;
  wire::Writer out;
  wire::Writer inventory;
  if (store)
    for (auto id : store->entries())
      if (auto p = store->PairVote(id)) {
        if (!inventory(p->pair_entry_id, p->pair_digest, p->rank, p->positions_hash)) return {};
      }
  if (!out(inventory.bytes)) return {};
  for (auto& [key, s] : shards_) {
    s.ready.session = session;
    auto msg = EncodeMessage(s.ready);
    if (!msg || !out(*msg)) return {};
  }
  return std::move(out.bytes);
}
bool ServingHooks::Join(const TransportOffer& offer) {
  peer_.clear();
  wire::Reader in{offer.offer_bytes};
  Bytes inventory;
  if (!in(inventory)) return false;
  wire::Reader records{inventory};
  std::map<std::uint64_t, PairEntry> votes;
  while (!records.bytes.empty()) {
    PairEntry p;
    if (!records(p.pair_entry_id, p.pair_digest, p.rank, p.positions_hash) ||
        p.rank != (rank_ ^ 1U) || !votes.emplace(p.pair_entry_id, p).second)
      return false;
  }
  while (!in.bytes.empty()) {
    Bytes frame;
    if (!in(frame)) return false;
    auto msg = DecodeMessage(frame);
    auto* r = msg ? std::get_if<SwapReady>(&*msg) : nullptr;
    if (!r || r->rank != (rank_ ^ 1U) || r->session != session_) return false;
    if (!peer_.emplace(Key{r->base_model_id, r->assignment_sha256}, *r).second) return false;
  }
  if (peer_.empty() || session_ != offer.session) return false;
  if (store) {
    for (auto id : store->entries()) {
      auto local = store->PairVote(id);
      if (!local) continue;
      auto peer = votes.find(local->pair_entry_id);
      if (!store->ConfirmPairedEntry(
              id, peer == votes.end() ? std::nullopt : std::optional(peer->second)) &&
          notify)
        notify(id, MissReason::kIncompatibleIdentity);
    }
  }
  return true;
}
bool ServingHooks::MatchesShard(const SwapReady& r) {
  if (!pending_) return false;
  const auto& expected =
      r.rank == rank_
          ? pending_->ready
          : peer_.at({pending_->ready.base_model_id, pending_->ready.assignment_sha256});
  return r.artifact_digest == expected.artifact_digest &&
         r.state_layout_hash == expected.state_layout_hash &&
         r.graph_io_schema_hash == expected.graph_io_schema_hash;
}
PrecheckReply ServingHooks::PrecheckActivate(const Precheck& p) {
  Key key{p.base_model_id, p.assignment_sha256};
  auto it = shards_.find(key);
  if (pending_ || it == shards_.end() || !peer_.contains(key) ||
      peer_.at(key).graph_io_schema_hash != it->second.ready.graph_io_schema_hash)
    return {p.txn_id, false, 0, "missing or incompatible shard"};
  const auto& s = it->second;
  if (!s.ready.slots || !s.ready.available_kv_capacity ||
      s.model->pool_needed() > node_.budget().value())
    return {p.txn_id, false, 0, "no rank capacity"};
  return {p.txn_id, true, s.ready.available_kv_capacity, {}};
}
Status ServingHooks::Release() {
  if (active_) {
    if (auto f = node_.FenceStream(active_->model->paged().stream()); !f) return f;
  }
  std::vector<catalog::ExtentId> resident;
  auto listed = node_.Call(
      [&]() -> Status {
        auto& cat = node_.catalog();
        if (lease_) {
          if (!cat.ReleaseLease(*lease_)) return std::unexpected("cannot release pair lease");
          lease_.reset();
        }
        for (auto id : owned_) {
          auto v = cat.Describe(id);
          if (v && v->state == catalog::ExtentState::kResident) resident.push_back(id);
        }
        return {};
      },
      "release paired shard");
  if (!listed) return listed;
  if (active_) {
    active_->model->SetPairLimits(UINT32_MAX, UINT32_MAX);
    publish_(nullptr);
    active_ = nullptr;
    agreed_ = {};
  }
  if (resident.empty()) return {};
  return node_.Evict(std::move(resident));
}
Preparation ServingHooks::PrepareActivate(const PrepareSwap& p) {
  auto& s = shards_.at({p.base_model_id, p.assignment_sha256});
  auto& m = *s.model;
  const auto& closure = m.activation_closure();
  if (!pending_) {
    pending_ = &s;
    if (auto r = Release(); !r) return SwapAbort{p.txn_id, r.error()};
    owned_.clear();
    cumulative_.clear();
    loaded_ = 0;
    if (open_files) {
      if (auto r = open_files(m); !r) return SwapAbort{p.txn_id, r.error()};
    }
    auto listed = node_.Call(
        [&]() -> Status {
          std::uint64_t bytes = 0;
          for (const auto& [id, generation] : closure.extents) {
            auto v = node_.catalog().Describe(id);
            if (!v) return std::unexpected("unknown paired extent");
            if (v->state == catalog::ExtentState::kNonresident) {
              owned_.push_back(id);
              bytes += v->descriptor.size.value();
              cumulative_.push_back(bytes);
            }
          }
          return {};
        },
        "snapshot paired backing");
    if (!listed) return SwapAbort{p.txn_id, listed.error()};
  }
  // Return to the control loop between batches. Only completed extent bytes
  // advance the inactivity deadline, including on the slower rank.
  constexpr std::size_t kBatch = 128;
  auto batch = std::span(owned_).subspan(loaded_, std::min(kBatch, owned_.size() - loaded_));
  if (auto loaded = Load(batch); !loaded) return SwapAbort{p.txn_id, loaded.error()};
  loaded_ += batch.size();
  if (loaded_ < owned_.size())
    return SwapProgress{p.txn_id, cumulative_[loaded_ - 1], cumulative_.back()};
  if (auto held = Admit(closure); !held) return SwapAbort{p.txn_id, held.error()};
  if (auto r = m.AfterLoad(); !r) return SwapAbort{p.txn_id, r.error()};
  if (auto r = m.CheckPlaces(); !r) return SwapAbort{p.txn_id, r.error()};
  auto ready = s.ready;
  ready.txn_id = p.txn_id;
  return ready;
}
Status ServingHooks::Load(std::span<const catalog::ExtentId> ids) {
  std::vector<engine::LoadStats> log;
  return node_.Load({ids.begin(), ids.end()}, "paired shard", log);
}
Status ServingHooks::Admit(const catalog::Closure& closure) {
  return node_.Call(
      [&]() -> Status {
        auto grant = node_.catalog().AcquireLease(closure);
        if (!grant) return std::unexpected("pair admission failed");
        lease_ = *grant;
        return {};
      },
      "lease paired shard");
}
void ServingHooks::CommitActivate(const SwapCommit& c) {
  agreed_ = c;
  active_ = std::exchange(pending_, nullptr);
  active_->model->SetPairLimits(c.agreed_kv_capacity, c.agreed_slots);
  publish_(active_->model);
}
SwapAbortAck ServingHooks::AbortActivate(const SwapAbort& a) {
  SwapAbortAck ack{a.txn_id, 0, std::vector<std::uint64_t>(catalog::kMemoryClassCount)};
  if (!pending_) return ack;
  auto fenced = node_.FenceStream(pending_->model->paged().stream());
  if (fenced) fenced = Release();
  auto measured = node_.Call(
      [&]() -> Status {
        for (auto id : owned_) {
          auto v = node_.catalog().Describe(id);
          if (!v) return std::unexpected("lost paired extent");
          if (v->state == catalog::ExtentState::kNonresident)
            ack.released_bytes += v->descriptor.size.value();
          else
            ack.held_bytes_by_class[static_cast<std::size_t>(catalog::AccountedClass(*v))] +=
                v->descriptor.size.value();
        }
        return {};
      },
      "measure paired abort");
  if (!measured || !fenced) ack.txn_id = 0;
  if (Released(ack, a.txn_id)) {
    pending_ = nullptr;
    publish_(nullptr);
    owned_.clear();
  }
  return ack;
}
PhaseVote ServingHooks::Vote(const PhaseBegin& phase, const Record& record) {
  const auto* state = std::get_if<StateRecord>(&record);
  if (state && state->verb == Verb::kReleaseModel) return {phase.phase_id, active_ != nullptr, {}};
  if (!state || state->pair_entry_ids.size() != 1 || !store)
    return {phase.phase_id, false, "unsupported paired phase"};
  if (state->verb == Verb::kDrop || state->verb == Verb::kDropCorrupt)
    return {phase.phase_id, true, {}};
  auto id = store->PairedId(state->pair_entry_ids.front());
  auto p = store->PairVote(id);
  if (!p || p->rank != rank_ || p->pair_digest != phase.schedule_digest ||
      p->positions_hash != phase.positions_hash)
    return {phase.phase_id, false, "paired entry missing or mismatched"};
  if (state->verb == Verb::kSpill) return {phase.phase_id, true, {}};
  PhaseVote vote{phase.phase_id, false, "paired verification failed"};
  if (state->verb == Verb::kRestore) {
    auto verified = store->VerifyPairedEntry(id, verification_slot);
    if (verified) return {phase.phase_id, true, {}};
    for (const auto& ended : verified.error()) {
      if (ended.pair) vote.dropped.push_back(ended.pair->pair_entry_id);
      if (notify) notify(ended.id, MissReason::kIntegrityFailure);
    }
  }
  return vote;
}

PhaseDone ServingHooks::Execute(const PhaseBegin& phase, const Record& record) {
  const auto& state = std::get<StateRecord>(record);
  if (state.verb == Verb::kReleaseModel)
    return {phase.phase_id, Release().has_value(), phase.positions_hash, {}};
  const auto key = state.pair_entry_ids.front();
  const auto id = store->PairedId(key);
  // Go proves the peer voted for this exact identity and positions.
  const PairEntry peer{key, phase.schedule_digest, rank_ ^ 1U, phase.positions_hash};
  bool ok = false;
  if (state.verb == Verb::kDrop || state.verb == Verb::kDropCorrupt) {
    if (id && store->Drop(id) && notify)
      notify(id, state.verb == Verb::kDropCorrupt ? MissReason::kIntegrityFailure
                                                  : MissReason::kExpired);
    ok = true;
  } else if (state.verb == Verb::kSpill)
    ok = store->ConfirmPairedEntry(id, peer);
  else if (state.verb == Verb::kRestore)
    ok = store->ConfirmPairedRestore(id, peer);
  return {phase.phase_id, ok, phase.positions_hash, {}};
}

bool ServingHooks::CoordinateEntry(Conductor& root, std::uint64_t& sequence, Verb verb,
                                   const PairEntry& entry) {
  if (!root.active()) return false;
  std::vector<std::uint64_t> dropped;
  auto phase = [&](Verb action, std::uint64_t key) {
    auto bytes = EncodeRecord(StateRecord{
        .verb = action, .pair_entry_ids = {key}, .positions_hash = entry.positions_hash});
    if (!bytes) return false;
    ++sequence;
    return root.Phase(
        {sequence, sequence, entry.pair_digest, entry.positions_hash, std::move(*bytes)},
        action == Verb::kRestore ? &dropped : nullptr);
  };
  if (phase(verb, entry.pair_entry_id)) return true;
  if (verb == Verb::kDrop) return false;
  if (std::ranges::find(dropped, entry.pair_entry_id) == dropped.end())
    dropped.push_back(entry.pair_entry_id);
  for (auto key : dropped) {
    if (root.active() && phase(Verb::kDropCorrupt, key)) continue;
    if (store) {
      auto id = store->PairedId(key);
      if (id && store->Drop(id) && notify) notify(id, MissReason::kIntegrityFailure);
    }
  }
  return false;
}

void ServingHooks::StopIntakeAndDrain() {
  if (pending_) (void)AbortActivate({1, "shutdown"});
}
}  // namespace llmp::runtime::pair
