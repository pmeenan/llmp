// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/fake/fake_collective.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <optional>

#include "base/check.h"
#include "providers/collective_schedule.h"
#include "providers/fake/fake_device_execution.h"
namespace llmp::providers::fake {
namespace {
using Error = CollectiveError;
using Op = CollectiveOp;
using Element = CollectiveElement;
std::unexpected<Failure> Invalid(const char* message) {
  return std::unexpected(Failure{ProviderError::kInvalid, message});
}
std::byte* Address(std::uint64_t address) {
  return reinterpret_cast<std::byte*>(address);  // NOLINT(performance-no-int-to-ptr)
}
template <class T>
T Read(const std::byte* p) {
  T value;
  std::memcpy(&value, p, sizeof(T));
  return value;
}
// Integer addition is modulo the storage width. Round each floating
// addition to the wire type before consuming the next rank.
template <class T>
void Add(std::byte* dest, const std::byte* src) {
  const auto sum = static_cast<T>(Read<T>(dest) + Read<T>(src));
  std::memcpy(dest, &sum, sizeof(T));
}
void AddBf16(std::byte* dest, const std::byte* src) {
  auto decode = [](const std::byte* p) {
    return std::bit_cast<float>(std::uint32_t{Read<std::uint16_t>(p)} << 16);
  };
  const float sum = decode(dest) + decode(src);
  auto bits = std::bit_cast<std::uint32_t>(sum);
  if (std::isnan(sum))
    bits |= 0x400000U;
  else
    bits += 0x7fffU + ((bits >> 16) & 1U);
  const auto out = static_cast<std::uint16_t>(bits >> 16);
  std::memcpy(dest, &out, sizeof(out));
}
void Sum(Element element, std::byte* dest, const std::byte* src) {
  switch (element) {
    case Element::kByte:
      Add<std::uint8_t>(dest, src);
      break;
    case Element::kI32:
      Add<std::uint32_t>(dest, src);
      break;
    case Element::kF32:
      Add<float>(dest, src);
      break;
    case Element::kF16:
      Add<_Float16>(dest, src);
      break;
    case Element::kBf16:
      AddBf16(dest, src);
      break;
  }
}
struct Rank {
  LinkHealth health;
  CollectivePool pool;
  std::vector<std::byte> offer;
  std::optional<CollectiveCall> pending;
  std::uint64_t generation = 0;
  std::optional<std::uint16_t> last_session;
  std::size_t queued = 0;
  std::vector<std::optional<std::uint64_t>> flags;
  bool owned = false;
  void Publish(Error error) {
    health.error = error;
    const auto word = static_cast<std::uint32_t>(error);
    std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(pool.host))
        .store(word, std::memory_order_release);
  }
};
std::atomic<std::uint64_t> next_offer{1};
}  // namespace
struct FakeFabric::State {
  explicit State(CollectiveLimits l) : limits(l), ranks(l.world_size) {}
  const CollectiveLimits limits;
  std::mutex mutex;
  std::vector<Rank> ranks;
  std::optional<CollectiveFault> fault;
  bool awaiting_payload = false;
  std::uint64_t elapsed = 0;
  std::uint64_t timeout = 0;
  std::uint64_t phase_id = 0;
  std::uint64_t seq = 0;
  std::optional<std::uint64_t> last_seq;
  std::size_t arrivals = 0;
  void Reset() {
    for (auto& r : ranks) r.pending.reset();
    arrivals = 0;
    elapsed = 0;
  }
  void Fail(Error error, std::optional<std::uint32_t> origin = {}) {
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      auto& r = ranks[i];
      if (!r.offer.empty() && r.health.error == Error::kNone) {
        r.Publish(origin && *origin != i ? Error::kPeerAbort : error);
        r.health.connected = false;
      }
    }
    Reset();
    fault.reset();
  }
  // Snapshot inputs before any output write, including in-place gather and exchange.
  Error Execute(std::optional<CollectiveFault> corrupt) {
    const auto& c = *ranks.front().pending;
    if (c.op == Op::kBarrier) return Error::kNone;
    const auto bytes = PlanChunks(c, limits)->bytes;
    std::vector<std::byte> data(bytes * ranks.size());
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      if (c.op != Op::kBroadcast || i == c.root)
        std::memcpy(data.data() + i * bytes, Address(ranks[i].pending->input), bytes);
    }
    if (corrupt) {
      const auto chunk = PlanChunks(c, limits)->At(corrupt->ordinal - c.ordinal);
      const auto sender = c.op == Op::kBroadcast ? c.root : corrupt->rank;
      auto* received = data.data() + sender * bytes + chunk.offset;
      *received ^= std::byte{1};
      const auto input = ranks[sender].pending->input;
      if (!input || std::memcmp(received, Address(input) + chunk.offset, chunk.bytes) != 0)
        return Error::kDesync;
    }
    if (c.op == Op::kAllReduceSum) {
      const auto width = bytes / c.count;
      for (std::size_t i = 1; i < ranks.size(); ++i) {
        for (std::size_t j = 0; j < bytes; j += width)
          Sum(c.element, data.data() + j, data.data() + i * bytes + j);
      }
    } else if (c.op == Op::kVocabArgmax) {
      std::array<VocabCandidate, 16> row{};
      for (std::size_t j = 0; j < bytes; j += sizeof(VocabCandidate)) {
        for (std::size_t i = 0; i < ranks.size(); ++i)
          row[i] = Read<VocabCandidate>(data.data() + i * bytes + j);
        const auto best = VocabArgmaxReduce(std::span(row).first(ranks.size()));
        std::memcpy(data.data() + j, &best, sizeof(best));
      }
    }
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      std::size_t source = 0;
      if (c.op == Op::kBroadcast) {
        if (i == c.root && ranks[i].pending->input == ranks[i].pending->output) continue;
        source = c.root;
      }
      if (c.op == Op::kSendRecv) source = (i + ranks.size() - 1) % ranks.size();
      std::memcpy(Address(ranks[i].pending->output), data.data() + source * bytes,
                  c.op == Op::kAllGather ? data.size() : bytes);
    }
    return Error::kNone;
  }
  void Progress() {
    if (!arrivals) return;
    if (timeout && elapsed >= timeout) {
      Fail(Error::kTimeout);
      return;
    }
    if (arrivals != ranks.size()) return;
    const auto& c = *ranks.front().pending;
    const auto wires = WireOpsFor(c, limits);
    std::optional<CollectiveFault> corrupt;
    if (fault && awaiting_payload && c.op != Op::kBarrier) fault->ordinal = c.ordinal;
    if (fault && fault->ordinal >= c.ordinal && fault->ordinal - c.ordinal < wires) {
      const auto f = *fault;
      switch (f.kind) {
        case FaultKind::kDropFlag:
          return;
        case FaultKind::kDelayFlag:
          if (elapsed < f.delay_ns) return;
          break;
        case FaultKind::kKillRank:
          Fail(Error::kLocalAbort, f.rank);
          return;
        case FaultKind::kFailRail:
          Fail(Error::kLinkDown);
          return;
        case FaultKind::kCorruptPayload:
          if (c.op != Op::kBarrier)
            corrupt = f;
          else
            awaiting_payload = true;
          break;
        default:
          break;
      }
    }
    // Each receiver consumes exactly one full sequence tag per wire.
    // A second delivery before consumption would overwrite an occupied slot.
    for (std::uint64_t wire = 0; wire < wires; ++wire) {
      const auto expected = seq + wire;
      for (std::size_t i = 0; i < ranks.size(); ++i) {
        auto& flags = ranks[i].flags;
        auto deliver = [&](std::uint64_t tag) {
          auto& slot = flags[RingSlot(tag, limits)];
          if (slot) return false;
          slot = tag;
          return true;
        };
        const bool inject = fault && fault->ordinal == c.ordinal + wire && fault->rank == i;
        auto tag = expected;
        if (inject && fault->kind == FaultKind::kReorderFlag) ++tag;
        if (inject && fault->kind == FaultKind::kStaleSession) tag ^= 1ULL << 48;
        auto& received = flags[RingSlot(expected, limits)];
        if (!deliver(tag) ||
            (inject && fault->kind == FaultKind::kDuplicateFlag && !deliver(tag)) ||
            received != expected) {
          Fail(Error::kDesync);
          return;
        }
        received.reset();
        if (inject && (fault->kind != FaultKind::kCorruptPayload || corrupt)) fault.reset();
      }
    }
    if (const auto error = Execute(corrupt); error != Error::kNone) {
      Fail(error);
      return;
    }
    last_seq = seq + wires - 1;
    for (auto& r : ranks) ++r.health.completed_ops;
    Reset();
  }
  bool Poll(std::uint32_t rank, std::uint64_t generation, const CollectiveCall& call,
            std::optional<std::uint64_t>& ticket) {
    const std::scoped_lock lock(mutex);
    auto& r = ranks[rank];
    if (generation != r.generation || !r.health.connected) return true;
    if (ticket) return *ticket != r.health.completed_ops;
    --r.queued;
    const auto phase = Read<PhaseControl>(Address(call.phase));
    const auto first = AdvanceSeqBase(phase.seq_base, call.ordinal);
    if (!phase.timeout_ns || r.pending || SeqSession(phase.seq_base) != r.health.session ||
        !first || !AdvanceSeqBase(*first, WireOpsFor(call, limits) - 1) ||
        (last_seq && *first <= *last_seq)) {
      Fail(Error::kDesync);
      return true;
    }
    if (arrivals == 0) {
      seq = *first;
      phase_id = phase.phase_id;
      timeout = phase.timeout_ns;
    } else {
      const auto& other = *std::ranges::find_if(ranks, [](const Rank& peer) {
                             return peer.pending.has_value();
                           })->pending;
      if (*first != seq || phase_id != phase.phase_id || timeout != phase.timeout_ns ||
          other.ordinal != call.ordinal || other.op != call.op || other.count != call.count ||
          other.root != call.root || other.element != call.element) {
        Fail(Error::kDesync);
        return true;
      }
    }
    ticket = r.health.completed_ops;
    r.pending = call;
    ++arrivals;
    Progress();
    return !r.health.connected || *ticket != r.health.completed_ops;
  }
};
FakeFabric::FakeFabric(CollectiveLimits limits) {
  base::Check(limits.world_size >= 2 && limits.world_size <= 16,
              "fake fabric requires 2..16 ranks");
  state_ = std::make_shared<State>(limits);
}
void FakeFabric::Inject(CollectiveFault f) {
  const std::scoped_lock lock(state_->mutex);
  base::Check(f.rank < state_->ranks.size(), "invalid fault rank");
  state_->fault = f;
  state_->awaiting_payload = false;
}
void FakeFabric::AdvanceTime(std::uint64_t ns) {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->arrivals) return;
  // Process a released flag before a later deadline even if a single
  // clock tick crosses both events.
  auto target = state_->elapsed + std::min(ns, UINT64_MAX - state_->elapsed);
  if (state_->fault && state_->fault->kind == FaultKind::kDelayFlag &&
      state_->fault->delay_ns > state_->elapsed && state_->fault->delay_ns < target) {
    state_->elapsed = state_->fault->delay_ns;
    state_->Progress();
    if (!state_->arrivals) return;
  }
  state_->elapsed = target;
  state_->Progress();
}
FakeCollectiveProvider::FakeCollectiveProvider(FakeFabric& fabric, std::uint32_t rank)
    : state_(fabric.state_), rank_(rank) {
  const std::scoped_lock lock(state_->mutex);
  base::Check(rank < state_->ranks.size() && !state_->ranks[rank].owned,
              "invalid or occupied rank");
  state_->ranks[rank].owned = true;
}
FakeCollectiveProvider::~FakeCollectiveProvider() {
  Disconnect();
  const std::scoped_lock lock(state_->mutex);
  state_->ranks[rank_].owned = false;
}
CollectiveFacts FakeCollectiveProvider::Facts() const {
  return {.backend_name = "fake",
          .rank = rank_,
          .world_size = state_->limits.world_size,
          .limits = state_->limits};
}
std::uint64_t FakeCollectiveProvider::PoolBytes(CollectiveLimits) const {
  return sizeof(std::uint32_t);
}
std::expected<void, Failure> FakeCollectiveProvider::Register(CollectivePool pool) {
  const std::scoped_lock lock(state_->mutex);
  auto& r = state_->ranks[rank_];
  if (r.pool.host && r.pool.host == pool.host && r.pool.device == pool.device &&
      r.pool.bytes == pool.bytes)
    return {};
  if (!pool.host || reinterpret_cast<std::uintptr_t>(pool.host) % alignof(std::uint32_t) != 0 ||
      pool.bytes < PoolBytes(state_->limits) || !r.offer.empty())
    return Invalid("invalid or busy collective pool");
  r.pool = pool;
  r.Publish(Error::kNone);
  return {};
}
std::expected<std::vector<std::byte>, Failure> FakeCollectiveProvider::Offer(
    std::uint16_t session) {
  const std::scoped_lock lock(state_->mutex);
  auto& r = state_->ranks[rank_];
  if (!r.pool.host || !r.offer.empty()) return Invalid("offer requires idle registered pool");
  if (session == r.last_session) return Invalid("session reuse");
  for (const auto& peer : state_->ranks) {
    if (!peer.offer.empty() &&
        (session != peer.health.session || peer.health.error != Error::kNone))
      return Invalid("session mismatch");
  }
  r.last_session = session;
  r.flags.assign(state_->limits.ring_slots, std::nullopt);
  r.health = {.session = session};
  const std::array<std::uint64_t, 3> fields{next_offer++, rank_, session};
  const auto bytes = std::as_bytes(std::span(fields));
  r.offer.assign(bytes.begin(), bytes.end());
  return r.offer;
}
std::expected<void, Failure> FakeCollectiveProvider::Connect(std::span<const std::byte> peer) {
  const std::scoped_lock lock(state_->mutex);
  auto& r = state_->ranks[rank_];
  const auto size = r.offer.size();
  if (!size || r.health.connected || r.health.error != Error::kNone ||
      peer.size() != size * (state_->ranks.size() - 1))
    return Invalid("invalid peer offers");
  std::array<bool, 16> seen{};
  seen[rank_] = true;
  while (!peer.empty()) {
    const auto id = Read<std::uint64_t>(peer.data() + sizeof(std::uint64_t));
    if (id >= state_->ranks.size() || seen[id] ||
        !std::ranges::equal(peer.first(size), state_->ranks[id].offer))
      return Invalid("unknown or duplicate peer");
    seen[id] = true;
    peer = peer.subspan(size);
  }
  r.health.connected = true;
  return {};
}
std::expected<void, Failure> FakeCollectiveProvider::Queue(NativeStream stream,
                                                           const CollectiveCall& c) {
  const auto plan = PlanChunks(c, state_->limits);
  if (!plan || !c.phase || !Read<PhaseControl>(Address(c.phase)).timeout_ns ||
      plan->bytes > SIZE_MAX / state_->ranks.size() ||
      (plan->bytes && (!c.output || (!c.input && (c.op != Op::kBroadcast || c.root == rank_)))))
    return Invalid("invalid collective buffers or shape");
  std::uint64_t generation = 0;
  {
    const std::scoped_lock lock(state_->mutex);
    auto& r = state_->ranks[rank_];
    if (!r.health.connected) return Invalid("rank disconnected");
    generation = r.generation;
    ++r.queued;
  }
  // Never enter the stream registry or execution lock under the fabric lock.
  auto result =
      FakeDeviceExecution::LaunchWhen(stream, [state = state_, rank = rank_, generation, c,
                                               ticket = std::optional<std::uint64_t>{}]() mutable {
        return state->Poll(rank, generation, c, ticket);
      });
  if (!result) {
    const std::scoped_lock lock(state_->mutex);
    auto& r = state_->ranks[rank_];
    if (generation == r.generation) --r.queued;
  }
  return result;
}
LinkHealth FakeCollectiveProvider::Health() const {
  const std::scoped_lock lock(state_->mutex);
  const auto& rank = state_->ranks[rank_];
  auto health = rank.health;
  if (rank.pool.host && health.error == Error::kNone)
    health.error =
        static_cast<Error>(std::atomic_ref(*reinterpret_cast<std::uint32_t*>(rank.pool.host))
                               .load(std::memory_order_acquire));
  return health;
}
void FakeCollectiveProvider::Abort(Error error) {
  const std::scoped_lock lock(state_->mutex);
  if (!state_->ranks[rank_].offer.empty())
    state_->Fail(error == Error::kNone ? Error::kLocalAbort : error, rank_);
}
void FakeCollectiveProvider::Disconnect() {
  const std::scoped_lock lock(state_->mutex);
  auto& r = state_->ranks[rank_];
  if (!r.offer.empty()) {
    if (state_->arrivals ||
        std::ranges::any_of(state_->ranks, [](const Rank& peer) { return peer.queued != 0; }))
      state_->Fail(Error::kLocalAbort, rank_);
    for (auto& peer : state_->ranks) peer.health.connected = false;
    r.offer.clear();
  }
  r.queued = 0;
  ++r.generation;
  r.pool = {};
  if (std::ranges::none_of(state_->ranks, [](const Rank& peer) { return !peer.offer.empty(); })) {
    state_->last_seq.reset();
    state_->fault.reset();
  }
}
}  // namespace llmp::providers::fake
