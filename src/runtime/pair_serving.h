// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_RUNTIME_PAIR_SERVING_H_
#define LLMP_RUNTIME_PAIR_SERVING_H_
#include "runtime/pair_conductor.h"
#include "runtime/serving.h"
namespace llmp::runtime::pair {
std::uint64_t PositionsHash(const StepRecord& record);
// Owned by the driver. Only CommitActivate publishes the prepared model.
inline RegistrationRefusal Unavailable() {
  return {{503, "service_unavailable", "pair is not ready", "model", "pair_unavailable"}, 1};
}
// A cohort belongs to one transport session even when a replacement
// follower already has the same shard active. Preserve completed responses.
inline bool LoseCohort(std::uint16_t expected, std::uint16_t active, const auto& cohort) {
  if (active && active == expected) return false;
  for (auto* frame : cohort)
    if (frame && !frame->terminal() && !frame->error) frame->error = Unavailable().error;
  return true;
}
class ServingHooks : public Hooks {
 public:
  struct Shard {
    Llm* model;
    SwapReady ready;
  };
  ServingHooks(engine::PagedNode& node, std::uint32_t rank, std::function<void(Served*)> publish)
      : node_(node), rank_(rank), publish_(std::move(publish)) {}
  std::function<Status(Llm&)> open_files;
  spill::SpillStore* store = nullptr;
  std::function<void(spill::EntryId, MissReason)> notify;
  bool Add(Shard shard);
  Bytes Offer(std::uint64_t session) override;
  bool Join(const TransportOffer&) override;
  PrecheckReply Check(const Precheck& p) override { return PrecheckActivate(p); }
  Preparation Prepare(const PrepareSwap& p, Deadline end) override {
    return PrepareActivate(p, end);
  }
  void Commit(const SwapCommit& c) override { CommitActivate(c); }
  SwapAbortAck Abort(const SwapAbort& a) override { return AbortActivate(a); }
  PrecheckReply PrecheckActivate(const Precheck&);
  Preparation PrepareActivate(const PrepareSwap&, Deadline);
  bool CancelVote() override { return CloseDecode().has_value(); }
  void CommitActivate(const SwapCommit&);
  SwapAbortAck AbortActivate(const SwapAbort&);
  bool MatchesShard(const SwapReady&) override;
  std::span<std::byte> verification_slot{};
  PhaseVote Vote(const PhaseBegin&, const Record&) override;
  PhaseDone ExecuteReady(const PhaseBegin&, const Record&, const std::function<bool()>&) override;
  PhaseDone Execute(const PhaseBegin&, const Record&) override;
  // Rank zero orders the same terminal action on both sides even on a local miss.
  bool CoordinateEntry(Conductor&, std::uint64_t& sequence, Verb, const PairEntry&);
  void StopIntakeAndDrain() override;
  std::shared_ptr<providers::CollectiveProvider> collective;
  engine::ModelRunner::StepResult RunStep(Conductor&, std::uint64_t& sequence,
                                          const engine::StepRequest&);
  Status CoordinateState(Conductor&, std::uint64_t&, engine::ModelRunner::StateAction,
                         std::span<const std::uint32_t>, std::uint32_t);
  void AbortCollective() override;
  bool Connected() const override { return !collective || collective->Health().connected; }
  bool FenceAfterStop() override;
  const SwapCommit& agreed() const { return agreed_; }
  const SwapReady* Lookup(const Served&) const;

 protected:
  virtual Status Load(std::span<const catalog::ExtentId> ids);
  virtual Status Admit(const catalog::Closure& closure);

 private:
  using Key = std::pair<std::string, std::string>;
  Status Release();
  engine::PagedNode& node_;
  std::uint32_t rank_;
  std::function<void(Served*)> publish_;
  std::map<Key, Shard> shards_;
  std::map<Key, SwapReady> peer_;
  std::uint64_t session_ = 0;
  Shard* pending_ = nullptr;
  Shard* active_ = nullptr;
  std::optional<catalog::LeaseId> lease_;
  std::vector<catalog::ExtentId> owned_;
  std::vector<std::uint64_t> cumulative_;
  std::size_t loaded_ = 0;
  SwapCommit agreed_;
  engine::SlotMask selected_ = 0;  // Last selection acknowledged by the follower.
  std::uint64_t seq_base_ = 0;
  struct Tentative {
    std::uint64_t txn;
    std::uint32_t past;
    std::vector<std::int32_t> tokens;
    engine::SlotTapRows before;
  };
  std::map<std::uint32_t, Tentative> verifies_;
  std::map<std::uint32_t, engine::SlotTapRows> taps_;
  Status ExecuteState(const StateRecord&);
  const engine::StepRequest* local_request_ = nullptr;
  std::optional<engine::ModelRunner::StepResult> local_result_;
  std::expected<planner::StepShape, std::string> Shape(const StepRecord&) const;
  PhaseDone ExecuteStep(const PhaseBegin&, const StepRecord&, const std::function<bool()>&);
  PhaseVote PrepareVote(const PhaseBegin&, const Record&);
  Status CloseDecode();
  bool decode_open_ = false;
  std::string voted_schedule_;
  struct Prefix {
    engine::HostPayment charge;
    std::vector<std::int32_t> tokens;
    base::Sha256 hash;
  };
  std::map<std::uint32_t, Prefix> prefixes_;
  std::optional<std::string> HistoryDigest(Llm&, const planner::StepShape&);
};
}  // namespace llmp::runtime::pair
#endif
