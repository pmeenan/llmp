// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/pair_conductor.h"

#include <algorithm>
#include <cstdio>
namespace llmp::runtime::pair {
bool Released(const SwapAbortAck& ack, std::uint64_t txn) {
  return ack.txn_id == txn &&
         std::ranges::all_of(ack.held_bytes_by_class, [](auto bytes) { return bytes == 0; });
}
bool ValidHello(const Hello& h, const Identity& self, std::uint32_t rank) {
  return h.protocol == kProtocol && h.world_size == 2 && h.rank == rank && h.incarnation &&
         self.incarnation && !self.build_id.empty() && h.build_id == self.build_id;
}
bool ValidReady(const SwapReady& r, const PrepareSwap& p, std::uint32_t rank, std::uint64_t session,
                Hooks& hooks) {
  return r.txn_id == p.txn_id && r.rank == rank && r.session == session &&
         r.base_model_id == p.base_model_id && r.assignment_sha256 == p.assignment_sha256 &&
         !r.artifact_digest.empty() && !r.state_layout_hash.empty() &&
         !r.graph_io_schema_hash.empty() && r.available_kv_capacity && r.slots &&
         hooks.MatchesShard(r);
}
bool ValidRecord(const PhaseBegin& p, const Record& r) {
  return !p.schedule_digest.empty() &&
         std::visit([&](const auto& v) { return p.positions_hash == v.positions_hash; }, r);
}
std::uint64_t Transaction(const Message& m) {
  return std::visit(
      [](const auto& v) -> std::uint64_t {
        if constexpr (requires { v.txn_id; })
          return v.txn_id;
        else
          return 0;
      },
      m);
}
bool Conductor::Rendezvous(PairTransport& link, std::uint64_t session) {
  if (ready_ || stopped_ || !session || session == session_ || timeout_ <= Timeout::zero())
    return false;
  if (held_ && (!local_release_ || !Released(*local_release_, high_))) return false;
  if (!link.Send(Hello{kProtocol, self_.build_id, 0, self_.incarnation, 2}, End())) return false;
  auto m = link.Receive(End());
  auto* h = m ? std::get_if<Hello>(&*m) : nullptr;
  if (!h || !ValidHello(*h, self_, 1) || (held_ && peer_ == h->incarnation)) return false;
  auto incarnation = h->incarnation;
  if (!link.Send(TransportOffer{session, hooks_.Offer(session)}, End())) return false;
  m = link.Receive(End());
  auto* offer = m ? std::get_if<TransportOffer>(&*m) : nullptr;
  if (!offer || offer->session != session || !hooks_.Join(*offer) ||
      !link.Send(PairUp{session}, End()))
    return false;
  m = link.Receive(End());
  if (!m || *m != Message{PairUp{session}}) return false;
  link_ = &link;
  session_ = session;
  peer_ = incarnation;
  peer_release_.reset();
  held_ = false;
  active_ = false;
  ready_ = true;
  return true;
}
std::optional<Message> Conductor::Next(Deadline end) {
  while (Clock::now() < end) {
    auto m = link_->Receive(end);
    if (!m) return {};
    auto id = Transaction(*m);
    if (id && id < high_) continue;
    if (id == high_ && id && !held_) continue;
    return m;
  }
  return {};
}
bool Conductor::ReleaseActive(std::uint64_t phase) {
  if (!active()) return hooks_.FenceAfterStop();
  auto record = EncodeRecord(StateRecord{.verb = Verb::kReleaseModel});
  if (!record || !Phase({phase, phase, "release paired model", 0, std::move(*record)}))
    return ready_ ? Fence() : false;
  active_ = false;
  return true;
}
bool Conductor::Fence() {
  ready_ = active_ = false;
  link_->Close();
  (void)hooks_.FenceAfterStop();
  return false;
}
bool Conductor::AwaitRelease() {
  if (stopped_ || !held_ || !local_release_ || local_release_->txn_id != high_) return false;
  auto end = End();
  while (auto m = Next(end)) {
    if (auto* ack = std::get_if<SwapAbortAck>(&*m); ack && ack->txn_id == high_) {
      peer_release_ = std::move(*ack);
      if (!Released(*local_release_, high_)) return false;
      if (!Released(*peer_release_, high_)) continue;
      held_ = false;
      ready_ = true;
      return true;
    }
    if (Transaction(*m) != high_) break;
  }
  return false;
}
bool Conductor::Abort(std::string reason) {
  ready_ = false;
  SwapAbort abort{high_, std::move(reason)};
  bool sent = link_->Send(abort, End());
  local_release_ = hooks_.Abort(abort);
  if (sent && local_release_->txn_id == high_) AwaitRelease();
  return false;
}
bool Conductor::Swap(const PrepareSwap& p) {
  if (!ready_ || p.txn_id <= high_ || p.phase_id <= phase_ || p.base_model_id.empty() ||
      p.assignment_sha256.empty())
    return false;
  high_ = p.txn_id;
  phase_ = p.phase_id;
  held_ = true;
  local_release_.reset();
  peer_release_.reset();
  Precheck check{high_, p.base_model_id, p.assignment_sha256};
  if (!link_->Send(check, End())) return Abort("precheck send");
  auto local = hooks_.Check(check);
  auto reply = Next(End());
  auto* remote = reply ? std::get_if<PrecheckReply>(&*reply) : nullptr;
  if (!local.ok || local.txn_id != high_ || !remote || remote->txn_id != high_ || !remote->ok)
    return Abort("precheck");
  active_ = false;
  if (!link_->Send(p, End())) return Abort("prepare send");
  std::optional<SwapReady> a, b;
  auto local_end = End(), peer_end = local_end;
  std::uint64_t loaded = 0, received = 0;
  while (!a || !b) {
    if ((!a && Clock::now() >= local_end) || (!b && Clock::now() >= peer_end))
      return Abort("no progress");
    if (!a) {
      auto result = hooks_.Prepare(p, local_end);
      if (Clock::now() >= local_end) return Abort("local timeout");
      if (auto* error = std::get_if<SwapAbort>(&result)) return Abort(error->reason);
      if (auto* progress = std::get_if<SwapProgress>(&result);
          progress && progress->txn_id == high_ && progress->bytes_loaded > loaded &&
          progress->bytes_loaded <= progress->bytes_total) {
        loaded = progress->bytes_loaded;
        local_end = End();
        if (!link_->Send(*progress, local_end)) return Abort("progress send");
      }
      if (auto* r = std::get_if<SwapReady>(&result)) {
        if (!ValidReady(*r, p, 0, session_, hooks_)) return Abort("local identity");
        a = *r;
      }
    }
    if (a && b) break;
    auto end = a ? peer_end : std::min(local_end, Clock::now() + Timeout(1));
    if (!b) end = std::min(end, peer_end);
    if (!link_->Readable(end)) continue;
    auto m = link_->Receive(b ? local_end : (a ? peer_end : std::min(peer_end, local_end)));
    if (!m) return Abort("prepare receive");
    if (Transaction(*m) < high_ && Transaction(*m)) continue;
    if (auto* progress = std::get_if<SwapProgress>(&*m); progress && progress->txn_id == high_) {
      if (progress->bytes_loaded > received && progress->bytes_loaded <= progress->bytes_total) {
        received = progress->bytes_loaded;
        peer_end = End();
      }
      continue;
    }
    auto* r = std::get_if<SwapReady>(&*m);
    if (!r || b || !ValidReady(*r, p, 1, session_, hooks_))
      return Abort("peer preparation or identity");
    b = *r;
  }
  if (a->graph_io_schema_hash != b->graph_io_schema_hash) return Abort("graph schema");
  SwapCommit commit{high_, std::min(a->available_kv_capacity, b->available_kv_capacity),
                    std::min(a->slots, b->slots)};
  if (!link_->Send(commit, End())) return Abort("commit send");
  auto done = Next(End());
  if (!done || *done != Message{SwapCommitted{high_}}) {
    local_release_ = hooks_.Abort({high_, "uncertain commit"});
    return Fence();
  }
  hooks_.Commit(commit);
  held_ = false;
  active_ = true;
  return true;
}
bool Conductor::Phase(const PhaseBegin& p, std::vector<std::uint64_t>* dropped) {
  if (!ready_ || !active_ || p.phase_id <= phase_) return false;
  // Check the entire frame payload, including the envelope around the record.
  if (!EncodeMessage(p)) return false;
  auto record = DecodeRecord(p.step_record_bytes);
  if (!record || !ValidRecord(p, *record)) return false;
  phase_ = p.phase_id;
  const bool parallel =
      std::holds_alternative<StepRecord>(*record) && p.schedule_digest == "paired step";
  if (parallel && !link_->Send(p, End())) return Fence();
  auto local = hooks_.Vote(p, *record);
  if (!parallel && (!local.ok || local.phase_id != phase_)) {
    // A transport failure may be visible to the collective before the
    // control socket. A local refusal then never attempts a socket write.
    if (!hooks_.Connected()) return Fence();
    if (dropped) *dropped = std::move(local.dropped);
    return false;
  }
  if (!parallel && !link_->Send(p, End())) return Fence();
  auto m = Next(End());
  auto* vote = m ? std::get_if<PhaseVote>(&*m) : nullptr;
  if (!vote || vote->phase_id != phase_) return Fence();
  if (parallel &&
      (!local.ok || local.phase_id != phase_ || !vote->ok || local.schedule_digest.empty() ||
       local.schedule_digest != vote->schedule_digest)) {
    std::fprintf(stderr, "paired vote failed (root %s, follower %s)\n", local.error.c_str(),
                 vote->error.c_str());
    if (vote->ok && !link_->Send(PhaseGo{phase_, true}, End())) return Fence();
    return hooks_.Connected() ? false : Fence();
  }
  if (!vote->ok) {
    if (!hooks_.Connected()) return Fence();
    if (dropped) *dropped = std::move(vote->dropped);
    return false;
  }
  auto abort_phase = [&] {
    hooks_.AbortCollective();
    return Fence();
  };
  if (!link_->Send(PhaseGo{phase_}, End())) return abort_phase();
  // The echo proves the follower received Go before local submission.
  m = Next(End());
  if (!m || *m != Message{PhaseGo{phase_}}) {
    if (auto* failed = m ? std::get_if<PhaseDone>(&*m) : nullptr)
      std::fprintf(stderr, "paired follower setup failed: %s\n", failed->error.c_str());
    return abort_phase();
  }
  if (parallel) {
    if (!reader_.joinable())
      reader_ = std::jthread([this](std::stop_token stop) {
        for (;;) {
          receive_.acquire();
          if (stop.stop_requested()) return;
          // Read failures must wake a blocked collective immediately. An
          // idle socket is normal while both ranks are still computing.
          completion_.reset();
          for (;;) {
            auto end = completion_end_.load();
            if (Clock::now() >= end) break;
            if (!link_->Readable(std::min(end, Clock::now() + Timeout(1)))) continue;
            completion_ = Next(std::min(completion_end_.load(), End()));
            break;
          }
          auto* done = completion_ ? std::get_if<PhaseDone>(&*completion_) : nullptr;
          if (!done || !done->ok || done->phase_id != phase_) hooks_.AbortCollective();
          received_.release();
        }
      });
    completion_end_.store(Deadline::max());
    receive_.release();
  }
  auto result = hooks_.Execute(p, *record);
  if (parallel) {
    completion_end_.store(End());
    received_.acquire();
    m = std::move(completion_);
  } else
    m = Next(End());
  auto* done = m ? std::get_if<PhaseDone>(&*m) : nullptr;
  if (!result.ok) std::fprintf(stderr, "paired root failed: %s\n", result.error.c_str());
  if (done && !done->ok) std::fprintf(stderr, "paired follower failed: %s\n", done->error.c_str());
  if (!result.ok || result.phase_id != phase_ || !done || !done->ok || done->phase_id != phase_ ||
      done->positions_hash != result.positions_hash)
    return abort_phase();
  return true;
}
bool Conductor::Ping(std::uint64_t now) {
  if (!ready_) return false;
  if (!link_->Send(Heartbeat{now}, End()) || Next(End()) != Message{HeartbeatAck{now}})
    return Fence();
  return true;
}
bool Conductor::Shutdown() {
  if (stopped_) return false;
  stopped_ = true;
  ready_ = active_ = false;
  hooks_.StopIntakeAndDrain();
  if (!link_) return true;
  bool ok = false;
  if (link_->Send(Stop{"shutdown"}, End())) {
    auto end = End();
    while (auto m = Next(end)) {
      if (std::holds_alternative<StopAck>(*m)) {
        ok = true;
        break;
      }
    }
  }
  const bool fenced = hooks_.FenceAfterStop();
  link_->Close();
  return ok && fenced;
}
}  // namespace llmp::runtime::pair
