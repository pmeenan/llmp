// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/pair_follower.h"

#include <algorithm>
#include <cstdio>
namespace llmp::runtime::pair {
bool Follower::Release(const SwapAbort& abort) {
  if (pending_) {
    ack_ = hooks_.Abort(abort);
    pending_ = false;
    checked_.reset();
    ready_.reset();
  }
  return !ack_ || link_->Send(*ack_, End());
}
bool Follower::Prepare(const PrepareSwap& p) {
  if (!pending_ || !checked_ || ready_ || checked_->base_model_id != p.base_model_id ||
      checked_->assignment_sha256 != p.assignment_sha256 || p.phase_id <= phase_)
    return false;
  active_ = false;
  phase_ = p.phase_id;
  auto end = End();
  std::uint64_t loaded = 0;
  while (Clock::now() < end) {
    auto result = hooks_.Prepare(p, end);
    if (Clock::now() >= end) break;
    if (auto* r = std::get_if<SwapReady>(&result)) {
      if (!ValidReady(*r, p, 1, session_, hooks_)) break;
      ready_ = *r;
      return link_->Send(*r, End());
    }
    if (auto* e = std::get_if<SwapAbort>(&result)) {
      return link_->Send(SwapAbort{high_, e->reason}, End()) && Release({high_, e->reason});
    }
    if (auto* progress = std::get_if<SwapProgress>(&result);
        progress && progress->txn_id == high_ && progress->bytes_loaded > loaded &&
        progress->bytes_loaded <= progress->bytes_total) {
      loaded = progress->bytes_loaded;
      end = End();
      if (!link_->Send(*progress, end)) return false;
    }
    if (link_->Readable(std::min(end, Clock::now() + Timeout(1)))) {
      auto m = link_->Receive(end);
      if (!m) return false;
      if (Transaction(*m) && Transaction(*m) < high_) continue;
      if (auto* abort = std::get_if<SwapAbort>(&*m); abort && abort->txn_id == high_)
        return Release(*abort);
      auto* progress = std::get_if<SwapProgress>(&*m);
      if (!progress || progress->txn_id != high_) return false;
      if (progress->bytes_loaded <= progress->bytes_total)
        received_ = std::max(received_, progress->bytes_loaded);
    }
  }
  SwapAbort failure{high_, "invalid readiness or timeout"};
  return link_->Send(failure, End()) && Release(failure);
}
bool Follower::Handle(const Message& m) {
  auto id = Transaction(m);
  if (id && id < high_) return true;
  // An in-flight progress report can cross a terminal decision.
  if (!pending_ && id == high_ && std::holds_alternative<SwapProgress>(m)) return true;
  if (auto* h = std::get_if<Heartbeat>(&m))
    return link_->Send(HeartbeatAck{h->monotonic_ns}, End());
  if (auto* p = std::get_if<Precheck>(&m)) {
    if (id <= high_) return true;
    if (pending_ || begin_ || (ack_ && !Released(*ack_, high_)) || p->base_model_id.empty() ||
        p->assignment_sha256.empty())
      return false;
    high_ = id;
    received_ = 0;
    pending_ = true;
    ack_.reset();
    auto reply = hooks_.Check(*p);
    if (reply.ok) checked_ = *p;
    return reply.txn_id == id && link_->Send(reply, End());
  }
  if (id != high_ &&
      (id || std::holds_alternative<SwapAbort>(m) || std::holds_alternative<PrepareSwap>(m) ||
       std::holds_alternative<SwapCommit>(m)))
    return false;
  if (auto* abort = std::get_if<SwapAbort>(&m)) return Release(*abort);
  if (auto* p = std::get_if<PrepareSwap>(&m)) return !pending_ || Prepare(*p);
  if (auto* c = std::get_if<SwapCommit>(&m)) {
    if (!pending_) return true;
    if (!ready_ || !c->agreed_kv_capacity || !c->agreed_slots ||
        c->agreed_kv_capacity > ready_->available_kv_capacity || c->agreed_slots > ready_->slots)
      return false;
    hooks_.Commit(*c);
    pending_ = false;
    active_ = true;
    ready_.reset();
    checked_.reset();
    return link_->Send(SwapCommitted{id}, End());
  }
  if (auto* p = std::get_if<PhaseBegin>(&m)) {
    if (pending_ || !active_ || begin_ || p->phase_id <= phase_) return false;
    phase_ = p->phase_id;
    auto record = DecodeRecord(p->step_record_bytes);
    if (!record || !ValidRecord(*p, *record))
      return hooks_.CancelVote() && link_->Send(PhaseVote{phase_, false, "invalid record"}, End());
    auto vote = hooks_.Vote(*p, *record);
    if (vote.phase_id != phase_) return false;
    if (vote.ok) {
      begin_ = *p;
      record_ = std::move(record);
    } else if (!hooks_.CancelVote()) {
      return false;
    }
    return link_->Send(vote, End());
  }
  if (auto* go = std::get_if<PhaseGo>(&m)) {
    if (!begin_ || go->phase_id != phase_) return false;
    if (go->cancel) {
      record_.reset();
      begin_.reset();
      return hooks_.CancelVote();
    }
    auto done = hooks_.ExecuteReady(*begin_, *record_, [&] { return link_->Send(*go, End()); });
    if (!done.ok) std::fprintf(stderr, "paired follower failed: %s\n", done.error.c_str());
    if (auto* state = std::get_if<StateRecord>(&*record_);
        state && state->verb == Verb::kReleaseModel)
      active_ = false;
    record_.reset();
    begin_.reset();
    return link_->Send(done, End()) && done.ok && done.phase_id == phase_;
  }
  return false;
}
bool Follower::Run(PairTransport& link, Timeout idle) {
  link_ = &link;
  auto serve = [&] {
    auto m = link.Receive(End());
    auto* h = m ? std::get_if<Hello>(&*m) : nullptr;
    if (!h || !ValidHello(*h, self_, 0) ||
        !link.Send(Hello{kProtocol, self_.build_id, 1, self_.incarnation, 2}, End()))
      return false;
    if (ack_ && !Released(*ack_, high_)) return false;
    if (h->incarnation != peer_) {
      session_ = high_ = phase_ = 0;
      peer_ = h->incarnation;
      ack_.reset();
    }
    m = link.Receive(End());
    auto* offer = m ? std::get_if<TransportOffer>(&*m) : nullptr;
    if (!offer || !offer->session || offer->session == session_) return false;
    session_ = offer->session;
    if (!link.Send(TransportOffer{session_, hooks_.Offer(session_)}, End()) ||
        !hooks_.Join(*offer) || link.Receive(End()) != Message{PairUp{session_}} ||
        !link.Send(PairUp{session_}, End()))
      return false;
    auto end = Clock::now() + idle;
    for (;;) {
      auto msg = link.Receive(end);
      if (!msg) {
        // Both clocks can expire together. Roll back now and cache the ack
        // for the conductor's crossing abort instead of tearing down the link.
        if (!pending_ || Clock::now() < end || !Release({high_, "decision timeout"})) return false;
        end = Clock::now() + idle;
        continue;
      }
      if (std::holds_alternative<Stop>(*msg)) {
        if (pending_ || begin_) return false;
        hooks_.StopIntakeAndDrain();
        return hooks_.FenceAfterStop() && link.Send(StopAck{}, End());
      }
      if (auto* progress = std::get_if<SwapProgress>(&*msg);
          progress && progress->txn_id == high_ && ready_) {
        if (progress->bytes_loaded > received_ && progress->bytes_loaded <= progress->bytes_total) {
          received_ = progress->bytes_loaded;
          end = End();
        }
        continue;
      }
      bool was_pending = pending_;
      if (!Handle(*msg)) return false;
      if (!pending_) {
        end = Clock::now() + idle;
      } else if (!was_pending ||
                 (std::holds_alternative<PrepareSwap>(*msg) && Transaction(*msg) == high_))
        end = End();
    }
  };
  bool ok = serve();
  if (pending_) {
    ack_ = hooks_.Abort({high_, "link lost"});
    pending_ = false;
  }
  if (!ok) {
    hooks_.StopIntakeAndDrain();
    (void)hooks_.FenceAfterStop();
  }
  checked_.reset();
  ready_.reset();
  begin_.reset();
  record_.reset();
  active_ = false;
  link.Close();
  return ok;
}
}  // namespace llmp::runtime::pair
