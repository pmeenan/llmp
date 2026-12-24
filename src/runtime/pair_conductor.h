// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_PAIR_CONDUCTOR_H_
#define LLMP_RUNTIME_PAIR_CONDUCTOR_H_

#include <atomic>
#include <functional>
#include <semaphore>
#include <thread>

#include "runtime/pair_link.h"
#include "runtime/step_record.h"
namespace llmp::runtime::pair {
using Timeout = std::chrono::milliseconds;
using Preparation = std::variant<std::monostate, SwapProgress, SwapReady, SwapAbort>;
// Single owner on each rank. Prepare starts or polls asynchronous work and
// returns promptly (monostate while pending). Abort cancels and drains it.
// Commit publishes an already prepared grant and cannot fail. Vote may prepare resources but never
// submit a step. Execute is the sole place allowed to queue a phase.
struct Hooks {
  virtual ~Hooks() = default;
  virtual Bytes Offer(std::uint64_t session) = 0;
  virtual bool Join(const TransportOffer&) = 0;
  virtual PrecheckReply Check(const Precheck&) = 0;
  virtual Preparation Prepare(const PrepareSwap&, Deadline) = 0;
  // Rank-specific artifact and layout digests come from the assignment.
  virtual bool MatchesShard(const SwapReady&) = 0;
  virtual void Commit(const SwapCommit&) = 0;
  virtual SwapAbortAck Abort(const SwapAbort&) = 0;
  virtual PhaseVote Vote(const PhaseBegin&, const Record&) = 0;
  virtual bool CancelVote() { return true; }
  virtual PhaseDone Execute(const PhaseBegin&, const Record&) = 0;
  virtual PhaseDone ExecuteReady(const PhaseBegin& p, const Record& r,
                                 const std::function<bool()>& ready) {
    if (!ready()) return {p.phase_id, false, 0, "failed Go echo"};
    return Execute(p, r);
  }
  // Unblock the peer if Go may have reached it before the control link failed.
  virtual void AbortCollective() {}
  virtual bool Connected() const { return true; }
  virtual void StopIntakeAndDrain() = 0;
  virtual bool FenceAfterStop() { return true; }
};
struct Identity {
  std::string build_id;
  std::uint64_t incarnation;
};
bool Released(const SwapAbortAck&, std::uint64_t txn);
bool ValidHello(const Hello&, const Identity&, std::uint32_t rank);
bool ValidReady(const SwapReady&, const PrepareSwap&, std::uint32_t rank, std::uint64_t session,
                Hooks&);
bool ValidRecord(const PhaseBegin&, const Record&);
std::uint64_t Transaction(const Message&);
class Conductor {
 public:
  Conductor(Hooks& hooks, Identity self, Timeout timeout = std::chrono::seconds(30))
      : hooks_(hooks), self_(std::move(self)), timeout_(timeout) {}
  ~Conductor() {
    if (reader_.joinable()) {
      reader_.request_stop();
      receive_.release();
    }
  }
  bool Rendezvous(PairTransport&, std::uint64_t session);
  bool Swap(const PrepareSwap&);
  bool Phase(const PhaseBegin&, std::vector<std::uint64_t>* dropped = nullptr);
  bool active() const { return ready_ && active_; }
  bool ReleaseActive(std::uint64_t phase);
  bool Ping(std::uint64_t now);
  bool Shutdown();
  bool pair_ready() const { return ready_; }
  bool peer_held() const { return held_; }
  const auto& local_release() const { return local_release_; }
  const auto& peer_release() const { return peer_release_; }
  // A late ack can prove reclaim on the original link.
  bool AwaitRelease();

 private:
  Deadline End() const { return Clock::now() + timeout_; }
  bool Abort(std::string reason);
  bool Fence();
  std::optional<Message> Next(Deadline);
  Hooks& hooks_;
  Identity self_;
  Timeout timeout_;
  PairTransport* link_ = nullptr;
  std::uint64_t session_ = 0, peer_ = 0, high_ = 0, phase_ = 0;
  bool held_ = false, ready_ = false, active_ = false, stopped_ = false;
  std::optional<SwapAbortAck> local_release_, peer_release_;
  // During step execution only the reader owns the socket. AbortCollective
  // is the provider's thread-safe wakeup for a GPU blocked on a failed peer.
  std::binary_semaphore receive_{0}, received_{0};
  std::optional<Message> completion_;
  std::atomic<Deadline> completion_end_{};
  std::jthread reader_;
};
}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_PAIR_CONDUCTOR_H_
