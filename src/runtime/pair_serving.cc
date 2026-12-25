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
  // Cooperative admission may claim branches before the activation unit.
  // Bound those claims by the same inventory used to agree the swap.
  for (const auto& [key, shard] : shards_) {
    const auto it = peer_.find(key);
    if (it != peer_.end())
      shard.model->SetPairLimits(
          std::min(shard.ready.available_kv_capacity, it->second.available_kv_capacity),
          std::min(shard.ready.slots, it->second.slots));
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
  if (pending_ || it == shards_.end() || !peer_.contains(key))
    return {p.txn_id, false, 0, "missing shard or incompatible placement"};
  if (peer_.at(key).graph_io_schema_hash != it->second.ready.graph_io_schema_hash)
    return {p.txn_id, false, 0, "incompatible index or graph schema"};
  const auto& s = it->second;
  if (!s.ready.slots || !s.ready.available_kv_capacity ||
      s.model->pool_needed() > node_.budget().value())
    return {p.txn_id, false, 0, "no rank capacity"};
  return {p.txn_id, true, s.ready.available_kv_capacity, {}};
}
Status ServingHooks::CloseDecode() {
  if (!decode_open_) return {};
  const auto stream = active_->model->paged().stream();
  if (node_.InRequest(stream)) {
    if (auto closed = node_.EndRequest(stream); !closed) return closed;
  }
  decode_open_ = false;
  return {};
}
Status ServingHooks::Release() {
  prefixes_.clear();
  if (active_) {
    auto& model = *active_->model;
    if (auto f = node_.FenceStream(model.paged().stream()); !f) return f;
    decode_open_ = false;
    model.InvalidatePairHistory();
    // The link can die between verify and its verdict. Roll back locally
    // while the shard is still leased, without another wire phase.
    auto& runner = model.runner();
    for (const auto& [slot, tentative] : verifies_) {
      if (!runner.slots().verify_pending(slot)) continue;
      auto discard = [&]() -> Status {
        if (auto s = runner.slots().DiscardVerify(slot); !s) return s;
        return runner.RestoreTapRows(slot, tentative.before);
      };
      auto status = node_.WithRequest(model.paged().stream(), model.request_closure(),
                                      "discard abandoned paired verify", discard);
      if (!status) return status;
    }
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
    publish_(nullptr);
    active_ = nullptr;
    agreed_ = {};
    selected_ = 0;
    verifies_.clear();
    taps_.clear();
  }
  if (resident.empty()) return {};
  return node_.Evict(std::move(resident));
}
Preparation ServingHooks::PrepareActivate(const PrepareSwap& p, Deadline end) {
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
  // Spend at most half the remaining inactivity window on optional plans.
  const auto now = Clock::now();
  if (collective && now < end) {
    const auto until = now + (end - now) / 2;
    auto warmed = node_.WithRequest(m.paged().stream(), m.request_closure(), "paired warmup", [&] {
      return m.PrewarmPaired([&] { return Clock::now() >= until; });
    });
    if (!warmed) std::fprintf(stderr, "skipped paired warmup: %s\n", warmed.error().c_str());
  }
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
        // On reactivation the model closure also contains old conversations.
        // Their request leases must be able to shrink for a clear or restore.
        auto& catalog = node_.catalog();
        std::vector<catalog::ExtentId> fixed;
        for (auto [id, generation] : closure.extents) {
          auto view = catalog.Describe(id);
          if (!view || view->content_generation != generation)
            return std::unexpected("stale paired activation");
          if (view->descriptor.memory_class != catalog::MemoryClass::kLiveState &&
              view->descriptor.memory_class != catalog::MemoryClass::kRetainedState)
            fixed.push_back(id);
        }
        auto shard = catalog.ClosureOfExtents(fixed);
        if (!shard) return std::unexpected("invalid pair closure");
        auto grant = catalog.AcquireLease(*shard);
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
std::optional<std::string> ServingHooks::HistoryDigest(Llm& model,
                                                       const planner::StepShape& shape) {
  base::Sha256 hash;
  for (const auto& segment : shape.segments) {
    auto branch = model.branch(segment.slot);
    if (!branch) return {};
    auto tokens = model.PairHistory(**branch);
    auto prefix = shape.stage ? model.runner().slots().positions(segment.slot) : segment.past;
    if (tokens.size() < prefix) return {};
    tokens = tokens.first(prefix);
    auto& cached = prefixes_[segment.slot];
    // A branch may have been replaced even at the same cursor. Compare
    // retained bytes before extending the SHA state (also catches rewinds).
    if (!std::ranges::starts_with(tokens, cached.tokens)) {
      cached.hash = {};
      cached.tokens.clear();
    }
    auto incremental = cached.hash;
    incremental.Update(std::as_bytes(tokens.subspan(cached.tokens.size())));
    if (tokens.size() > cached.tokens.capacity()) {
      const auto capacity = std::max(tokens.size(), 2 * cached.tokens.capacity());
      if (auto paid = node_.PrepayHost(capacity * sizeof(std::int32_t))) {
        cached.tokens.reserve(capacity);
        cached.charge = std::move(*paid);
      }
    }
    if (tokens.size() <= cached.tokens.capacity()) {
      cached.tokens.insert(cached.tokens.end(), tokens.subspan(cached.tokens.size()).begin(),
                           tokens.end());
      cached.hash = incremental;
    }
    const auto digest = incremental.Finish();
    if (shape.segments.size() == 1) return base::ToHex(digest);
    hash.Update(std::as_bytes(std::span(&prefix, 1))).Update(std::as_bytes(std::span(digest)));
  }
  return base::ToHex(hash.Finish());
}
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
      record.stage >= active_->model->runner().slots().stages() ||
      record.batch > agreed_.agreed_slots || record.rows != record.token_ids.size() ||
      record.rows != record.positions.size() || record.slot_ids.size() != record.batch ||
      record.segment_rows.size() != record.batch || record.segment_outputs.size() != record.batch ||
      record.read_cells.size() != record.batch || record.flags.size() != record.batch ||
      (!record.history_sizes.empty() && record.history_sizes.size() != record.batch) ||
      (record.stage && (record.feature_kind.size() != record.batch ||
                        record.feature_position.size() != record.batch)) ||
      record.positions_hash != PositionsHash(record))
    return std::unexpected("invalid paired step");
  planner::StepShape shape{.stage = record.stage,
                           .phase = record.phase,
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
    if (record.stage) {
      const auto& slots = active_->model->runner().slots();
      auto end = std::uint64_t{past} + rows;
      auto committed = slots.positions(slot);
      if (((flags & 1U) && end < committed) ||
          end > std::uint64_t{committed} + slots.layout(record.stage).max_rows ||
          (record.feature_kind[i] == static_cast<std::uint32_t>(engine::FeatureFrom::Kind::kTap) &&
           record.feature_position[i] >= agreed_.agreed_kv_capacity))
        return std::unexpected("invalid paired draft cursor");
    }
    if ((!record.history_sizes.empty() &&
         std::uint64_t{record.stage ? active_->model->runner().slots().positions(slot) : past} +
                 record.history_sizes[i] >
             agreed_.agreed_kv_capacity) ||
        std::uint64_t{past} + rows > agreed_.agreed_kv_capacity)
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
  if (!active_ || !collective || request.batch || !request.step_bytes.empty() ||
      !request.side_rows.empty() || shape.segments.empty() ||
      shape.segments.size() != request.work.size() ||
      shape.stage >= active_->model->runner().slots().stages())
    return std::unexpected(engine::StepRefusal{"unsupported paired step"});
  StepRecord record{.rows = shape.rows(),
                    .outputs = shape.outputs(),
                    .batch = static_cast<std::uint32_t>(shape.segments.size()),
                    .greedy = shape.segments.front().greedy,
                    .phase = shape.phase,
                    .read_align = shape.read_align,
                    .row_invariant = shape.row_invariant,
                    .stage = shape.stage,
                    .advance = request.advance,
                    .txn_id = sequence + 1};
  for (std::size_t i = 0; i < request.work.size(); ++i) {
    const auto& s = shape.segments[i];
    const auto& work = request.work[i];
    if (s.slot >= agreed_.agreed_slots || s.sampled || s.hidden || s.embeds || s.spans ||
        s.packed || s.decision || s.origin_phase || work.tokens.size() != s.rows ||
        !work.side.empty() || !work.rotary.empty() || work.sampled_verify || !work.sample.empty() ||
        work.draft_stash_row >= 0 || !work.bytes.empty() || !work.positions.empty() ||
        !work.output_rows.empty())
      return std::unexpected(engine::StepRefusal{"unsupported paired inputs"});
    if (shape.stage) {
      record.feature_kind.push_back(static_cast<std::uint32_t>(work.feature.kind));
      record.feature_position.push_back(work.feature.position);
    }
    if (active_->model->runner().ReadsHistory(shape.stage)) {
      auto prefix = shape.stage ? active_->model->runner().slots().positions(s.slot) : s.past;
      if (prefix > agreed_.agreed_kv_capacity || work.history.size() < prefix ||
          work.history.size() - prefix > agreed_.agreed_kv_capacity - prefix)
        return std::unexpected(engine::StepRefusal{"invalid paired history"});
      record.history_sizes.push_back(static_cast<std::uint32_t>(work.history.size() - prefix));
      auto branch = active_->model->branch(s.slot);
      if (!branch || !std::ranges::starts_with(active_->model->PairHistory(**branch),
                                               work.history.first(prefix)))
        return std::unexpected(engine::StepRefusal{"paired history differs from step input"});
      auto suffix = work.history.subspan(prefix);
      record.history_tokens.insert(record.history_tokens.end(), suffix.begin(), suffix.end());
    }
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
  if (shape.phase == planner::Phase::kPrefill && request.ahead.build) {
    std::uint32_t sent = 0;
    for (const auto& next : request.ahead.shapes()) {
      if (sent == std::min(request.ahead.build, 2U)) break;
      if (!next || next->stage || next->segments.empty() ||
          (next->phase != planner::Phase::kPrefill && next->phase != planner::Phase::kVerify &&
           next->phase != planner::Phase::kDecode))
        continue;
      if (std::ranges::any_of(next->segments, [](const auto& s) {
            return s.sampled || s.hidden || s.embeds || s.spans || s.packed || s.decision ||
                   s.origin_phase.has_value();
          }))
        continue;
      record.ahead.insert(
          record.ahead.end(),
          {next->read_align,
           (next->row_invariant ? 1U : 0U) | (next->phase == planner::Phase::kVerify ? 2U : 0U) |
               (next->phase == planner::Phase::kDecode ? 4U : 0U),
           static_cast<std::uint32_t>(next->segments.size())});
      for (const auto& s : next->segments) {
        record.ahead.insert(
            record.ahead.end(),
            {s.slot, s.past, s.rows, s.outputs, s.read_cells,
             (std::uint32_t{s.group} << 2) | (s.greedy ? 2U : 0U) | (s.want_head ? 1U : 0U)});
      }
      ++sent;
    }
  }
  auto history = HistoryDigest(*active_->model, shape);
  if (!history) return std::unexpected(engine::StepRefusal{"paired history unavailable"});
  record.history_digest = std::move(*history);
  record.positions_hash = PositionsHash(record);
  auto bytes = EncodeRecord(record);
  if (!record.ahead.empty() && (!bytes || bytes->size() + 128 > kMaxPayload)) {
    record.ahead.clear();
    bytes = EncodeRecord(record);
  }
  if (!bytes) return std::unexpected(engine::StepRefusal{"cannot encode paired step"});
  local_request_ = &request;
  local_result_.reset();
  bool ok =
      root.Phase({++sequence, seq_base_, "paired step", record.positions_hash, std::move(*bytes)});
  local_request_ = nullptr;
  auto result = std::exchange(local_result_, std::nullopt);
  if (!ok || !result || !*result || !collective->Health().connected)
    return std::unexpected(engine::StepRefusal{"paired phase failed", root.pair_ready()});
  seq_base_ = *providers::AdvanceSeqBase(seq_base_, (*result)->wire_ops);
  return std::move(*result);
}

PhaseDone ServingHooks::ExecuteReady(const PhaseBegin& phase, const Record& record,
                                     const std::function<bool()>& ready) {
  if (auto* step = std::get_if<StepRecord>(&record)) return ExecuteStep(phase, *step, ready);
  return Hooks::ExecuteReady(phase, record, ready);
}
PhaseDone ServingHooks::ExecuteStep(const PhaseBegin& phase, const StepRecord& record,
                                    const std::function<bool()>& ready) {
  auto shape = Shape(record);
  if (decode_open_ && !node_.InRequest(active_->model->paged().stream())) decode_open_ = false;
  if (!shape || (!rank_ && !local_request_)) return {phase.phase_id, false, 0, "lost paired step"};
  auto& model = *active_->model;
  auto& runner = model.runner();
  auto run = [&]() -> Status {
    if (rank_ && record.advance) {
      for (auto& s : shape->segments) {
        if (!s.past && runner.slots().positions(s.slot)) {
          if (auto cleared = runner.slots().Clear(s.slot); !cleared) return cleared;
        }
      }
    }
    std::vector<std::int32_t> tokens(record.token_ids.begin(), record.token_ids.end());
    std::vector<engine::SegmentWork> work;
    std::vector<std::vector<std::int32_t>> histories(record.batch);
    std::vector<engine::StateBorrow> borrows;
    std::size_t history_offset = 0;
    std::size_t offset = 0;
    for (const auto& s : shape->segments) {
      auto i = work.size();
      work.push_back({.tokens = std::span(tokens).subspan(offset, s.rows)});
      if (record.stage) {
        work.back().feature = {static_cast<engine::FeatureFrom::Kind>(record.feature_kind[i]),
                               record.feature_position[i]};
        if (rank_ && !runner.slots().layout(record.stage).borrowed.empty()) {
          if (auto settled = runner.slots().Settle(s.slot); !settled) return settled;
          auto borrow = runner.slots().Borrow(s.slot, 0);
          if (!borrow) return std::unexpected(borrow.error());
          borrows.push_back(std::move(*borrow));
        }
      }
      if (rank_ && !record.history_sizes.empty()) {
        auto branch = model.branch(s.slot);
        if (!branch) return std::unexpected(branch.error());
        auto prefix = record.stage ? runner.slots().positions(s.slot) : s.past;
        auto history = model.PairHistory(**branch);
        if (prefix > history.size()) return std::unexpected("short paired history");
        histories[i].assign(history.begin(), history.begin() + prefix);
        auto suffix =
            std::span(record.history_tokens).subspan(history_offset, record.history_sizes[i]);
        histories[i].insert(histories[i].end(), suffix.begin(), suffix.end());
        history_offset += suffix.size();
        work.back().history = histories[i];
      }
      if (record.phase == planner::Phase::kVerify) {
        auto rows = work.back().tokens;
        verifies_.emplace(
            s.slot,
            Tentative{
                record.txn_id, s.past, {rows.begin(), rows.end()}, runner.SaveTapRows(s.slot)});
      }
      offset += s.rows;
    }
    engine::StepRequest request;
    if (rank_) {
      request.shape = *shape;
      request.work = work;
      request.advance = record.advance;
    } else
      request = *local_request_;
    request.pipeline = {};
    // Only lower here. Capture and state growth require the actual phase's
    // bindings and transaction. A prediction can always be discarded.
    request.ahead = {};
    auto remaining = std::span(record.ahead);
    std::array<std::optional<planner::StepShape>, 2> predictions;
    std::uint32_t count = 0;
    while (record.phase == planner::Phase::kPrefill && count < predictions.size() &&
           remaining.size() >= 3 && remaining[0] && remaining[0] % 256 == 0 && remaining[1] <= 5 &&
           remaining[2] && remaining[2] <= agreed_.agreed_slots &&
           remaining[2] <= (remaining.size() - 3) / 6) {
      const auto hint = remaining.first(3 + 6 * remaining[2]);
      remaining = remaining.subspan(hint.size());
      using enum planner::Phase;
      std::optional<planner::StepShape> next{planner::StepShape{
          .phase = (hint[1] & 4U) ? kDecode : ((hint[1] & 2U) ? kVerify : kPrefill),
          .segments = {},
          .row_invariant = (hint[1] & 1U) != 0,
          .read_align = hint[0]}};
      std::uint64_t rows = 0;
      for (std::size_t i = 3; i < hint.size(); i += 6) {
        rows += hint[i + 2];
        if (hint[i] >= agreed_.agreed_slots || (i > 3 && hint[i] <= hint[i - 6]) || !hint[i + 2] ||
            rows > UINT32_MAX || hint[i + 3] > hint[i + 2] ||
            std::uint64_t{hint[i + 1]} + hint[i + 2] > agreed_.agreed_kv_capacity ||
            hint[i + 4] > runner.slots().context(0) || hint[i + 5] > 1023) {
          next.reset();
          break;
        }
        next->segments.push_back({.slot = static_cast<std::uint8_t>(hint[i]),
                                  .rows = hint[i + 2],
                                  .past = hint[i + 1],
                                  .read_cells = hint[i + 4],
                                  .outputs = hint[i + 3],
                                  .group = static_cast<std::uint8_t>(hint[i + 5] >> 2),
                                  .want_head = bool(hint[i + 5] & 1U),
                                  .greedy = bool(hint[i + 5] & 2U)});
      }
      if (!next) break;
      predictions[count++] = std::move(next);
    }
    if (count && remaining.empty()) {
      if (auto prediction = runner.Predict(std::span(predictions).first(count), count))
        request.ahead = std::move(*prediction);
    }

    providers::PhaseControl control{.seq_base = phase.seq_base, .phase_id = phase.phase_id};

    auto plan = runner.CollectivePlan(*shape);
    if (!plan || ((*plan)->collective() && (*plan)->collective() != collective.get()) ||
        voted_schedule_ != base::ToHex((*plan)->schedule_digest()))
      return std::unexpected("paired plan changed");
    // Side-table lookups use the complete token prefix including this step.
    // Keep the follower's committed branch untouched until execution succeeds.
    if (rank_ && record.history_sizes.empty() &&
        std::ranges::any_of((*plan)->inputs(), [](const auto& input) {
          return input.kind == kernels::InputKind::kSideRows;
        })) {
      for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& segment = shape->segments[i];
        auto branch = model.branch(segment.slot);
        if (!branch) return std::unexpected("missing follower branch");
        auto past = model.PairHistory(**branch);
        if (past.size() < segment.past) return std::unexpected("short follower history");
        auto& history = histories[i];
        history.assign(past.begin(), past.begin() + segment.past);
        history.insert(history.end(), work[i].tokens.begin(), work[i].tokens.end());
        work[i].history = history;
      }
    }
    std::vector<engine::StepRequest::PartitionConstant> bindings;
    for (const auto& c : (*plan)->partition_constants()) bindings.push_back({c.tensor, c.bytes});
    request.partition_constants = bindings;
    request.collective_phase = (*plan)->collective() ? &control : nullptr;
    if (!ready()) return std::unexpected("failed Go echo");
    auto result = runner.RunCoordinatedStep(request);
    if (!result) return std::unexpected(result.error().what);
    if (!collective->Health().connected) return std::unexpected("collective disconnected");
    for (const auto& s : shape->segments)
      if ((!record.stage &&
           runner.slots().positions(s.slot) != s.past + (record.advance ? s.rows : 0)) ||
          (record.phase == planner::Phase::kVerify && runner.slots().verify_rows(s.slot) != s.rows))
        return std::unexpected("paired step published inconsistent state");
    if (rank_ && record.advance) {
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
      rank_ && !decode_open_
          ? node_.WithRequest(model.paged().stream(), model.request_closure(), "paired step", run)
          : run();
  if (!status) AbortCollective();
  return {phase.phase_id, status.has_value(), record.positions_hash,
          status ? std::string{} : status.error()};
}

namespace {
bool StateVerb(Verb verb) {
  return verb == Verb::kSelectSlots || verb == Verb::kAccept || verb == Verb::kDiscardVerify ||
         verb == Verb::kSettle || verb == Verb::kSaveTapRows || verb == Verb::kRestoreTapRows;
}
}  // namespace
Status ServingHooks::CoordinateState(Conductor& root, std::uint64_t& sequence,
                                     engine::ModelRunner::StateAction action,
                                     std::span<const std::uint32_t> ids, std::uint32_t keep) {
  using enum engine::ModelRunner::StateAction;
  if (!active_ || !collective) return std::unexpected("inactive paired state");
  StateRecord state{.slot_ids = {ids.begin(), ids.end()}, .txn_id = agreed_.txn_id};
  engine::SlotMask mask = 0;
  switch (action) {
    case kSelect: {
      auto& model = *active_->model;
      auto& slots = model.runner().slots();
      for (auto id : ids) {
        if (id >= agreed_.agreed_slots || id >= engine::kMaxRequestSlots)
          return std::unexpected("invalid paired slot");
        mask |= engine::SlotMask{1} << id;
      }
      if (ids.empty() || mask == selected_) return slots.SelectSlots(ids);
      state.verb = Verb::kSelectSlots;
      break;
    }
    case kSettle:
      state.verb = Verb::kSettle;
      break;
    case kAccept:
    case kDiscard: {
      if (ids.size() != 1 || !verifies_.contains(ids.front()))
        return std::unexpected("missing paired verify");
      const auto& v = verifies_.at(ids.front());
      state.txn_id = v.txn;
      state.rows = static_cast<std::uint32_t>(v.tokens.size());
      state.verb = action == kAccept ? Verb::kAccept : Verb::kDiscardVerify;
      if (action == kAccept) state.keep = {keep};
      break;
    }
  }
  auto bytes = EncodeRecord(state);
  if (!bytes ||
      !root.Phase({++sequence, seq_base_, "paired state", state.positions_hash, std::move(*bytes)}))
    return std::unexpected("paired state refused");
  if (action == kSelect) selected_ = mask;
  return {};
}
Status ServingHooks::ExecuteState(const StateRecord& state) {
  if (decode_open_ && !node_.InRequest(active_->model->paged().stream())) decode_open_ = false;
  auto& model = *active_->model;
  auto& runner = model.runner();
  auto& slots = runner.slots();
  if (state.verb == Verb::kSelectSlots) return slots.SelectSlots(state.slot_ids);
  auto run = [&]() -> Status {
    for (std::size_t i = 0; i < state.slot_ids.size(); ++i) {
      auto slot = state.slot_ids[i];
      if (state.verb == Verb::kSaveTapRows) {
        taps_[slot] = runner.SaveTapRows(slot);
        continue;
      }
      if (state.verb == Verb::kRestoreTapRows) {
        if (auto s = runner.RestoreTapRows(slot, taps_.at(slot)); !s) return s;
        taps_.erase(slot);
        continue;
      }
      if (state.verb == Verb::kSettle) {
        if (auto s = slots.Settle(slot); !s) return s;
        continue;
      }
      const auto& v = verifies_.at(slot);
      if (state.verb == Verb::kAccept) {
        if (auto s = slots.Accept(slot, state.keep[i]); !s) return s;
        if (auto s = slots.Settle(slot); !s) return s;
        if (rank_) {
          if (auto s = model.RecordFollowerTokens(slot, v.past,
                                                  std::span(v.tokens).first(state.keep[i]));
              !s)
            return s;
        }
      } else {
        if (auto s = slots.DiscardVerify(slot); !s) return s;
        if (auto s = runner.RestoreTapRows(slot, v.before); !s) return s;
      }
      verifies_.erase(slot);
    }
    return {};
  };
  return rank_ && !decode_open_ ? node_.WithRequest(model.paged().stream(), model.request_closure(),
                                                    "paired verdict", run)
                                : run();
}

PhaseVote ServingHooks::Vote(const PhaseBegin& phase, const Record& record) {
  auto vote = PrepareVote(phase, record);
  if (!vote.ok) {
    if (auto closed = CloseDecode(); !closed) vote.error = closed.error();
  }
  return vote;
}

PhaseVote ServingHooks::PrepareVote(const PhaseBegin& phase, const Record& record) {
  if (decode_open_ && !node_.InRequest(active_->model->paged().stream())) decode_open_ = false;
  auto* step = std::get_if<StepRecord>(&record);
  const auto* state = std::get_if<StateRecord>(&record);
  using enum planner::Phase;
  const bool persistent = step && (step->phase == kDecode || step->phase == kVerify ||
                                   step->phase == kDraft || step->phase == kCommit);
  if (!persistent && !(state && StateVerb(state->verb))) {
    if (auto closed = CloseDecode(); !closed) return {phase.phase_id, false, closed.error()};
  }
  if (step) {
    auto shape = Shape(*step);
    if (!shape) return {phase.phase_id, false, shape.error()};
    auto& runner = active_->model->runner();
    if (HistoryDigest(*active_->model, *shape) != step->history_digest)
      return {phase.phase_id, false, "rank token history differs"};
    if (step->txn_id != phase.phase_id ||
        runner.ReadsHistory(step->stage) != !step->history_sizes.empty())
      return {phase.phase_id, false, "invalid paired transaction or history"};
    for (const auto& segment : shape->segments)
      if (verifies_.contains(segment.slot) ||
          (!step->stage && (segment.past || !rank_ || !step->advance) &&
           runner.slots().positions(segment.slot) != segment.past))
        return {phase.phase_id, false, "rank state position differs"};
    auto& model = *active_->model;
    auto prepare = [&]() -> Status {
      if (step->phase == kDecode || step->phase == kVerify) {
        for (const auto& s : shape->segments) {
          if (auto backed = runner.slots().ReserveStateThrough(
                  s.slot, std::max(s.past + s.rows, s.read_cells), shape->read_align);
              !backed)
            return backed;
        }
      }
      auto plan = runner.CollectivePlan(*shape);
      if (!plan) return std::unexpected(plan.error());
      voted_schedule_ = base::ToHex((*plan)->schedule_digest());
      if (((*plan)->collective() && (*plan)->collective() != collective.get()) ||
          phase.seq_base != seq_base_ ||
          !providers::AdvanceSeqBase(seq_base_, (*plan)->wire_ops()) ||
          (phase.schedule_digest != "paired step" && phase.schedule_digest != voted_schedule_))
        return std::unexpected("rank collective schedule differs");
      return {};
    };
    const auto stream = model.paged().stream();
    if (rank_ && persistent && !decode_open_) {
      auto opened = node_.BeginRequest(stream, model.request_closure(), "paired decode");
      if (!opened) return {phase.phase_id, false, opened.error()};
      decode_open_ = true;
    }
    auto prepared = rank_ && !decode_open_
                        ? node_.WithRequest(stream, model.request_closure(), "paired vote", prepare)
                        : prepare();
    if (!prepared) return {phase.phase_id, false, prepared.error()};
    return {phase.phase_id, true, {}, {}, voted_schedule_};
  }
  if (state && StateVerb(state->verb)) {
    if (!active_ || !collective || !collective->Health().connected || phase.seq_base != seq_base_ ||
        phase.schedule_digest != "paired state" || state->slot_ids.empty() ||
        state->slot_ids.size() > agreed_.agreed_slots)
      return {phase.phase_id, false, "invalid paired state"};
    auto& slots = active_->model->runner().slots();
    for (std::size_t i = 0; i < state->slot_ids.size(); ++i) {
      auto slot = state->slot_ids[i];
      if (slot >= agreed_.agreed_slots ||
          std::ranges::contains(std::span(state->slot_ids).first(i), slot))
        return {phase.phase_id, false, "invalid paired slot"};
      if (state->verb == Verb::kAccept || state->verb == Verb::kDiscardVerify) {
        auto it = verifies_.find(slot);
        if (it == verifies_.end() || it->second.txn != state->txn_id ||
            it->second.tokens.size() != state->rows || slots.verify_rows(slot) != state->rows ||
            slots.positions(slot) != it->second.past ||
            (state->verb == Verb::kAccept && (state->keep.size() != state->slot_ids.size() ||
                                              !state->keep[i] || state->keep[i] > state->rows)))
          return {phase.phase_id, false, "invalid paired verdict"};
      } else if (state->txn_id != agreed_.txn_id ||
                 (state->verb == Verb::kRestoreTapRows && !taps_.contains(slot)))
        return {phase.phase_id, false, "stale paired state"};
    }
    return {phase.phase_id, true, {}};
  }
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
  if (auto* step = std::get_if<StepRecord>(&record))
    return ExecuteStep(phase, *step, [] { return true; });
  const auto& state = std::get<StateRecord>(record);
  if (StateVerb(state.verb)) {
    auto status = ExecuteState(state);
    return {phase.phase_id, status.has_value(), phase.positions_hash,
            status ? std::string{} : status.error()};
  }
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
      auto& slots = model.runner().slots();
      std::vector<std::uint32_t> selected{slot};
      for (std::uint32_t i = 0; i < slots.slots(); ++i)
        if (i != slot && (slots.active() & (engine::SlotMask{1} << i))) selected.push_back(i);
      ok = rank_ ? slots.SelectSlots(selected).has_value() &&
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
  for (const auto& item : shards_) item.second.model->SetPairLimits(UINT32_MAX, UINT32_MAX);
  session_ = 0;
  return true;
}
void ServingHooks::StopIntakeAndDrain() {
  if (pending_) (void)AbortActivate({1, "shutdown"});
}
}  // namespace llmp::runtime::pair
