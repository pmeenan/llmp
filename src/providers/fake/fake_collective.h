// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PROVIDERS_FAKE_FAKE_COLLECTIVE_H_
#define LLMP_PROVIDERS_FAKE_FAKE_COLLECTIVE_H_
#include <memory>

#include "providers/collective.h"
namespace llmp::providers::fake {
enum class FaultKind : std::uint8_t {
  kDropFlag,
  kDelayFlag,
  kReorderFlag,
  kDuplicateFlag,
  kCorruptPayload,
  kKillRank,
  kFailRail,
  kStaleSession
};
struct CollectiveFault {
  FaultKind kind;
  std::uint32_t rank = 0;
  std::uint32_t ordinal = 0;
  std::uint64_t delay_ns = 0;
};
// One ordered stream per rank. A clock tick can release a delayed flag or
// expire an incomplete rendezvous. No worker thread or wall clock is used.
class FakeFabric {
 public:
  explicit FakeFabric(CollectiveLimits limits = {});
  void Inject(CollectiveFault fault);
  void AdvanceTime(std::uint64_t ns);

 private:
  friend class FakeCollectiveProvider;
  struct State;
  std::shared_ptr<State> state_;
};
// Register a host-addressable pool (first word is an aligned uint32_t
// sticky error, polled with atomic_ref and acquire ordering).
// Offer on every rank, then Connect with the concatenated offers of all
// other ranks in any order. Disconnect all ranks before rotating sessions.
// Each new offer must change the previous session ID.
// Seed arbitrary counters through PhaseControl::seq_base at execution time.
class FakeCollectiveProvider final : public CollectiveProvider {
 public:
  FakeCollectiveProvider(FakeFabric& fabric, std::uint32_t rank);
  ~FakeCollectiveProvider() override;
  FakeCollectiveProvider(const FakeCollectiveProvider&) = delete;
  FakeCollectiveProvider& operator=(const FakeCollectiveProvider&) = delete;
  CollectiveFacts Facts() const override;
  std::uint64_t PoolBytes(CollectiveLimits limits) const override;
  std::expected<void, Failure> Register(CollectivePool pool) override;
  std::expected<std::vector<std::byte>, Failure> Offer(std::uint16_t session) override;
  std::expected<void, Failure> Connect(std::span<const std::byte> peer) override;
  std::expected<void, Failure> Queue(NativeStream stream, const CollectiveCall& call) override;
  LinkHealth Health() const override;
  void Abort(CollectiveError error) override;
  void Disconnect() override;

 private:
  std::shared_ptr<FakeFabric::State> state_;
  std::uint32_t rank_;
};
}  // namespace llmp::providers::fake
#endif
