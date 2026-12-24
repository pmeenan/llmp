// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/pair_serving.h"

#include "providers/collective_schedule.h"
#include "runtime/pair_codec.h"
#include "runtime/serving_support.h"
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
  Bytes transport;
  if (collective) {
    if (!session || session > UINT16_MAX || collective->Facts().rank != rank_ ||
        !node_.CommunicationPool(collective, collective->Facts().limits))
      return {};
    auto data = collective->Offer(static_cast<std::uint16_t>(session));
    if (!data || data->empty()) return {};
    for (auto byte : *data) transport.push_back(std::to_integer<std::uint8_t>(byte));
  }
  if (!out(transport, inventory.bytes)) return {};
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
  Bytes transport, inventory;
  if (!in(transport, inventory) || transport.empty() != !collective) return false;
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
  if (collective) {
    if (!collective->Connect(std::as_bytes(std::span(transport)))) return false;
    seq_base_ = providers::MakeSeqBase(static_cast<std::uint16_t>(session_), 0);
  }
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
namespace {
std::optional<std::string> HistoryDigest(Llm& model, const planner::StepShape& shape) {
  base::Sha256 hash;
  for (const auto& segment : shape.segments) {
    auto branch = model.branch(segment.slot);
    if (!branch) return {};
    auto tokens = model.PairHistory(**branch);
    if (tokens.size() < segment.past) return {};
    hash.Update(std::as_bytes(tokens.first(segment.past)));
  }
  return base::ToHex(hash.Finish());
}
}  // namespace
std::uint64_t PositionsHash(const StepRecord& record) {
  auto digest = base::Sha256()
                    .Update(record.history_digest)
                    .Update(std::as_bytes(std::span(record.slot_ids)))
                    .Update(std::as_bytes(std::span(record.segment_rows)))
                    .Update(std::as_bytes(std::span(record.positions)))
                    .Finish();
  std::uint64_t value = 0;
  for (unsigned i = 0; i < 8; ++i) value = (value << 8) | digest[i];
  return value;
}

std::expected<planner::StepShape, std::string> ServingHooks::Shape(const StepRecord& record) const {
  if (!active_ || !collective || !collective->Health().connected || !record.batch ||
      record.batch > agreed_.agreed_slots || record.rows != record.token_ids.size() ||
      record.rows != record.positions.size() || record.slot_ids.size() != record.batch ||
      record.segment_rows.size() != record.batch || record.segment_outputs.size() != record.batch ||
      record.read_cells.size() != record.batch || record.flags.size() != record.batch ||
      record.positions_hash != PositionsHash(record))
    return std::unexpected("invalid paired step");
  planner::StepShape shape{
      .phase = record.decode ? planner::Phase::kDecode : planner::Phase::kPrefill,
      .segments = {},
      .row_invariant = record.row_invariant,
      .read_align = record.read_align};
  std::size_t offset = 0;
  for (std::size_t i = 0; i < record.batch; ++i) {
    auto rows = record.segment_rows[i], slot = record.slot_ids[i], flags = record.flags[i];
    if ((i && slot <= record.slot_ids[i - 1]) || !rows || rows > record.rows - offset ||
        slot >= agreed_.agreed_slots || slot > UINT8_MAX || flags > 1023 ||
        record.segment_outputs[i] > rows)
      return std::unexpected("invalid paired segment");
    auto past = record.positions[offset];
    if (std::uint64_t{past} + rows > agreed_.agreed_kv_capacity)
      return std::unexpected("paired segment exceeds negotiated context");
    for (std::uint32_t j = 0; j < rows; ++j)
      if (record.positions[offset + j] != past + j || record.token_ids[offset + j] > INT32_MAX)
        return std::unexpected("invalid paired input");
    shape.segments.push_back({.slot = static_cast<std::uint8_t>(slot),
                              .rows = rows,
                              .past = past,
                              .read_cells = record.read_cells[i],
                              .outputs = record.segment_outputs[i],
                              .group = static_cast<std::uint8_t>(flags >> 2),
                              .want_head = (flags & 1) != 0,
                              .greedy = (flags & 2) != 0});
    offset += rows;
  }
  if (offset != record.rows || record.outputs != shape.outputs())
    return std::unexpected("paired row count mismatch");
  return shape;
}

engine::ModelRunner::StepResult ServingHooks::RunStep(Conductor& root, std::uint64_t& sequence,
                                                      const engine::StepRequest& request) {
  const auto& shape = request.shape;
  if (!active_ || !collective || shape.stage || request.batch || !request.advance ||
      shape.segments.empty() || shape.segments.size() != request.work.size() ||
      (shape.phase != planner::Phase::kDecode && shape.phase != planner::Phase::kPrefill))
    return std::unexpected(engine::StepRefusal{"unsupported paired step"});
  StepRecord record{.rows = shape.rows(),
                    .outputs = shape.outputs(),
                    .batch = static_cast<std::uint32_t>(shape.segments.size()),
                    .greedy = shape.segments.front().greedy,
                    .decode = shape.phase == planner::Phase::kDecode,
                    .read_align = shape.read_align,
                    .row_invariant = shape.row_invariant};
  for (std::size_t i = 0; i < request.work.size(); ++i) {
    const auto& s = shape.segments[i];
    const auto& work = request.work[i];
    if (s.sampled || s.hidden || s.embeds || s.spans || s.packed || s.decision || s.origin_phase ||
        work.tokens.size() != s.rows || !work.side.empty() || !work.rotary.empty())
      return std::unexpected(engine::StepRefusal{"unsupported paired inputs"});
    record.slot_ids.push_back(s.slot);
    record.segment_rows.push_back(s.rows);
    record.segment_outputs.push_back(s.outputs);
    record.read_cells.push_back(s.read_cells);
    record.flags.push_back((std::uint32_t{s.group} << 2) | (s.greedy ? 2U : 0U) |
                           (s.want_head ? 1U : 0U));
    record.pair_entry_ids.push_back(0);
    for (std::uint32_t j = 0; j < s.rows; ++j) {
      record.token_ids.push_back(static_cast<std::uint32_t>(work.tokens[j]));
      record.positions.push_back(s.past + j);
    }
  }
  auto history = HistoryDigest(*active_->model, shape);
  if (!history) return std::unexpected(engine::StepRefusal{"paired history unavailable"});
  record.history_digest = std::move(*history);
  record.positions_hash = PositionsHash(record);
  auto bytes = EncodeRecord(record);
  if (!bytes) return std::unexpected(engine::StepRefusal{"cannot encode paired step"});
  auto plan = active_->model->runner().CollectivePlan(shape);
  if (!plan) return std::unexpected(engine::StepRefusal{plan.error()});
  local_request_ = &request;
  local_result_.reset();
  bool ok = root.Phase({++sequence, seq_base_, base::ToHex((*plan)->schedule_digest()),
                        record.positions_hash, std::move(*bytes)});
  local_request_ = nullptr;
  auto result = std::exchange(local_result_, std::nullopt);
  if (!ok || !result || !*result || !collective->Health().connected)
    return std::unexpected(engine::StepRefusal{"paired phase failed", root.pair_ready()});
  seq_base_ = *providers::AdvanceSeqBase(seq_base_, (*result)->wire_ops);
  return std::move(*result);
}

PhaseDone ServingHooks::ExecuteStep(const PhaseBegin& phase, const StepRecord& record) {
  auto shape = Shape(record);
  if (!shape || (!rank_ && !local_request_)) return {phase.phase_id, false, 0, "lost paired step"};
  auto& model = *active_->model;
  auto& runner = model.runner();
  auto run = [&]() -> Status {
    if (rank_) {
      for (auto& s : shape->segments) {
        if (!s.past && runner.slots().positions(s.slot)) {
          if (auto cleared = runner.slots().Clear(s.slot); !cleared) return cleared;
        }
      }
    }
    std::vector<std::int32_t> tokens(record.token_ids.begin(), record.token_ids.end());
    std::vector<engine::SegmentWork> work;
    std::size_t offset = 0;
    for (const auto& s : shape->segments) {
      work.push_back({.tokens = std::span(tokens).subspan(offset, s.rows)});
      offset += s.rows;
    }
    engine::StepRequest request;
    if (rank_) {
      request.shape = *shape;
      request.work = work;
    } else
      request = *local_request_;
    request.pipeline = {};
    request.ahead = {};
    providers::PhaseControl control{.seq_base = phase.seq_base, .phase_id = phase.phase_id};
    request.collective_phase = &control;
    auto plan = runner.CollectivePlan(*shape);
    if (!plan || (*plan)->collective() != collective.get() ||
        phase.schedule_digest != base::ToHex((*plan)->schedule_digest()))
      return std::unexpected("paired plan changed");
    std::vector<engine::StepRequest::PartitionConstant> bindings;
    for (const auto& c : (*plan)->partition_constants()) bindings.push_back({c.tensor, c.bytes});
    request.partition_constants = bindings;
    auto result = runner.RunStep(request);
    if (!result) return std::unexpected(result.error().what);
    if (!collective->Health().connected) return std::unexpected("collective disconnected");
    for (const auto& s : shape->segments)
      if (runner.slots().positions(s.slot) != s.past + s.rows)
        return std::unexpected("paired step did not advance");
    if (rank_) {
      for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& segment = shape->segments[i];
        if (auto saved = model.RecordFollowerTokens(segment.slot, segment.past, work[i].tokens);
            !saved)
          return saved;
      }
    }
    if (rank_)
      seq_base_ = *providers::AdvanceSeqBase(seq_base_, result->wire_ops);
    else
      local_result_ = std::move(result);
    return {};
  };
  auto status =
      rank_ ? node_.WithRequest(model.paged().stream(), model.request_closure(), "paired step", run)
            : run();
  if (!status) AbortCollective();
  return {phase.phase_id, status.has_value(), record.positions_hash,
          status ? std::string{} : status.error()};
}

PhaseVote ServingHooks::Vote(const PhaseBegin& phase, const Record& record) {
  if (auto* step = std::get_if<StepRecord>(&record)) {
    auto shape = Shape(*step);
    if (!shape) return {phase.phase_id, false, shape.error()};
    auto& runner = active_->model->runner();
    if (HistoryDigest(*active_->model, *shape) != step->history_digest)
      return {phase.phase_id, false, "rank token history differs"};
    if (rank_ && !runner.slots().SelectSlots(step->slot_ids))
      return {phase.phase_id, false, "follower slot selection failed"};
    for (const auto& segment : shape->segments)
      if ((segment.past || !rank_) && runner.slots().positions(segment.slot) != segment.past)
        return {phase.phase_id, false, "rank state position differs"};
    auto plan = runner.CollectivePlan(*shape);
    if (!plan || (*plan)->collective() != collective.get() || phase.seq_base != seq_base_ ||
        !providers::AdvanceSeqBase(seq_base_, (*plan)->wire_ops()) ||
        phase.schedule_digest != base::ToHex((*plan)->schedule_digest()))
      return {phase.phase_id, false, "rank collective schedule differs"};
    return {phase.phase_id, true, {}};
  }
  const auto* state = std::get_if<StateRecord>(&record);
  if (state && state->verb == Verb::kReleaseModel) return {phase.phase_id, active_ != nullptr, {}};
  if (state && state->verb == Verb::kClear) {
    bool valid = active_ && collective && state->slot_ids.size() == 1 &&
                 state->slot_ids.front() < agreed_.agreed_slots &&
                 active_->model->branch(state->slot_ids.front()).has_value();
    return {phase.phase_id, valid, {}};
  }
  if (!state || state->pair_entry_ids.size() != 1 || !store)
    return {phase.phase_id, false, "unsupported paired phase"};
  if (state->verb == Verb::kDrop || state->verb == Verb::kDropCorrupt)
    return {phase.phase_id, true, {}};
  auto id = store->PairedId(state->pair_entry_ids.front());
  if (rank_ && collective && active_ && state->verb == Verb::kSpill) {
    auto& model = *active_->model;
    auto owner = model.branch(phase.positions_hash >> 32);
    if (!owner) return {phase.phase_id, false, owner.error()};
    if (id && ((*owner)->store_entry() != id || !(*owner)->store_entry_clean() ||
               (*owner)->store_entry_evicted()))
      return {phase.phase_id, false, "stale follower spill"};
    auto plan = model.PrepareBranchSpill(**owner, serving_support::NowUnixMs());
    if (!plan) return {phase.phase_id, false, plan.error()};
    auto written = model.WriteBranchSpill(**owner, std::move(*plan), false);
    id = store->PairedId(state->pair_entry_ids.front());
    if (!id || written.store != id) {
      if (written.store) {
        (void)store->Drop(written.store);
        model.StoreEntryEnded(written.store, MissReason::kEvicted);
      }
      return {phase.phase_id, false, "follower spill differs"};
    }
  }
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
  if (auto* step = std::get_if<StepRecord>(&record)) return ExecuteStep(phase, *step);
  const auto& state = std::get<StateRecord>(record);
  if (state.verb == Verb::kReleaseModel)
    return {phase.phase_id, Release().has_value(), phase.positions_hash, {}};
  if (state.verb == Verb::kClear) {
    auto owner = active_->model->branch(state.slot_ids.front());
    return {
        phase.phase_id, owner && (*owner)->DropUnwritten().has_value(), phase.positions_hash, {}};
  }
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
  if (ok && collective && active_ && (state.verb == Verb::kSpill || state.verb == Verb::kRestore)) {
    auto& model = *active_->model;
    auto slot = static_cast<std::uint32_t>(phase.positions_hash >> 32);
    auto owner = model.branch(slot);
    if (!owner || ((rank_ || state.verb == Verb::kRestore) && (*owner)->store_entry() != id))
      return {phase.phase_id, false, 0, "wrong paired branch"};
    if (state.verb == Verb::kSpill) {
      ok = model.CommitPairedSpill(**owner, id);
    } else {
      auto restore = [&]() -> Status {
        auto restored = model.RestoreLocalBranch(**owner);
        if (!restored || !*restored) return std::unexpected("paired restore failed");
        return {};
      };
      // Rank zero already holds its request and slot selection.
      ok = rank_ ? model.runner().slots().SelectSlots(std::span(&slot, 1)).has_value() &&
                       node_
                           .WithRequest(model.paged().stream(), model.request_closure(),
                                        "paired restore", restore)
                           .has_value()
                 : restore().has_value();
    }
  }
  return {phase.phase_id, ok, phase.positions_hash, {}};
}

bool ServingHooks::CoordinateEntry(Conductor& root, std::uint64_t& sequence, Verb verb,
                                   const PairEntry& entry) {
  if (!root.active()) return false;
  if (verb == Verb::kClear) {
    auto bytes = EncodeRecord(
        StateRecord{.verb = verb,
                    .slot_ids = {static_cast<std::uint32_t>(entry.positions_hash >> 32)},
                    .positions_hash = entry.positions_hash});
    return bytes && root.Phase({++sequence, sequence, entry.pair_digest, entry.positions_hash,
                                std::move(*bytes)});
  }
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

void ServingHooks::AbortCollective() {
  if (collective && session_) collective->Abort(providers::CollectiveError::kLocalAbort);
}
bool ServingHooks::FenceAfterStop() {
  AbortCollective();
  if (!Release()) return false;
  if (collective && session_) collective->Disconnect();
  session_ = 0;
  return true;
}
void ServingHooks::StopIntakeAndDrain() {
  if (pending_) (void)AbortActivate({1, "shutdown"});
}
}  // namespace llmp::runtime::pair
