// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PROVIDERS_COLLECTIVE_H_
#define LLMP_PROVIDERS_COLLECTIVE_H_
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "providers/device_execution.h"
#include "providers/device_memory.h"
namespace llmp::providers {
enum class CollectiveOp : std::uint8_t {
  kAllReduceSum,
  kAllGather,
  kBroadcast,
  kSendRecv,
  kBarrier,
  kVocabArgmax
};
enum class CollectiveElement : std::uint8_t { kByte, kI32, kF16, kBf16, kF32 };
enum class CollectiveError : std::uint32_t {
  kNone,
  kTimeout,
  kPeerAbort,
  kLinkDown,
  kDesync,
  kLocalAbort
};
// A NaN, positive infinity or all-masked (-infinity) row yields {NaN, kInvalidArgmaxId}.
inline constexpr std::uint32_t kInvalidArgmaxId = std::numeric_limits<std::uint32_t>::max();
struct alignas(64) PhaseControl {
  std::uint64_t seq_base = 0;  // High 16 bits session, low 48 bits wire counter.
  std::uint64_t phase_id = 0;
  std::uint64_t timeout_ns = 5'000'000'000ULL;  // Queue rejects zero (unbounded wait).
  std::uint64_t reserved[5] = {};
};
static_assert(sizeof(PhaseControl) == 64);
struct CollectivePool {
  std::byte* host = nullptr;
  std::uint64_t device = 0;
  std::uint64_t bytes = 0;
};
struct CollectiveLimits {
  std::uint32_t world_size = 2;
  std::uint64_t max_chunk_bytes = 2 * 1024 * 1024;
  std::uint32_t pipeline_depth = 2;
  std::uint32_t ring_slots = 4;
  bool operator==(const CollectiveLimits&) const = default;
};
struct CollectiveFacts {
  std::string backend_name;
  std::uint32_t rank = 0;
  std::uint32_t world_size = 1;
  bool graphs_survive_reconnect = false;
  bool supports_graph_capture = false;
  CollectiveLimits limits{};  // Actual chunking used by Queue, including captured calls.
};
struct LinkHealth {
  bool connected = false;
  CollectiveError error = CollectiveError::kNone;
  std::uint16_t session = 0;
  std::uint64_t completed_ops = 0;
};
// Count is per rank. Gather concatenates by rank, send/recv sends to the
// next rank and receives from the previous rank (modulo world size).
// Vocab argmax counts F32 value/global-id pairs. Barrier has no payload.
// Ordinal is the first wire offset from the phase's base. All addresses
// (including the PhaseControl at phase) stay live through stream completion.
struct CollectiveCall {
  CollectiveOp op;
  CollectiveElement element;
  std::uint8_t root = 0;
  std::uint32_t ordinal = 0;
  std::uint64_t count = 0;
  std::uint64_t input = 0;
  std::uint64_t output = 0;
  std::uint64_t phase = 0;
};
class CollectiveProvider {
 public:
  virtual ~CollectiveProvider() = default;
  virtual CollectiveFacts Facts() const = 0;
  virtual std::uint64_t PoolBytes(CollectiveLimits limits) const = 0;
  // The caller owns both views of the same pool through Disconnect.
  // Re-registering the same pool is idempotent, including during an active session.
  virtual std::expected<void, Failure> Register(CollectivePool pool) = 0;
  virtual std::expected<std::vector<std::byte>, Failure> Offer(std::uint16_t session) = 0;
  virtual std::expected<void, Failure> Connect(std::span<const std::byte> peer) = 0;
  virtual std::expected<void, Failure> Queue(NativeStream stream, const CollectiveCall& call) = 0;
  // After the stream fence this includes the device-visible sticky error.
  virtual LinkHealth Health() const = 0;
  virtual void Abort(CollectiveError error) = 0;
  virtual void Disconnect() = 0;
};
}  // namespace llmp::providers
#endif
