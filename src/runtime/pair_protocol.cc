// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/pair_protocol.h"

#include "runtime/pair_codec.h"
namespace llmp::runtime::pair {
namespace {
struct Fields {
  template <class Codec, class Value>
  bool operator()(Codec& codec, Value& v) const {
    using T = std::remove_const_t<Value>;
    if constexpr (std::is_same_v<T, Hello>)
      return codec(v.protocol, v.build_id, v.rank, v.incarnation, v.world_size);
    if constexpr (std::is_same_v<T, TransportOffer>) return codec(v.session, v.offer_bytes);
    if constexpr (std::is_same_v<T, PairUp>) return codec(v.session);
    if constexpr (std::is_same_v<T, Precheck>)
      return codec(v.txn_id, v.base_model_id, v.assignment_sha256);
    if constexpr (std::is_same_v<T, PrecheckReply>)
      return codec(v.txn_id, v.ok, v.predicted_kv_capacity, v.error);
    if constexpr (std::is_same_v<T, PrepareSwap>)
      return codec(v.txn_id, v.base_model_id, v.assignment_sha256, v.phase_id);
    if constexpr (std::is_same_v<T, SwapProgress>)
      return codec(v.txn_id, v.bytes_loaded, v.bytes_total);
    if constexpr (std::is_same_v<T, SwapReady>)
      return codec(v.txn_id, v.rank, v.base_model_id, v.assignment_sha256, v.artifact_digest,
                   v.state_layout_hash, v.graph_io_schema_hash, v.available_kv_capacity, v.slots,
                   v.session);
    if constexpr (std::is_same_v<T, SwapCommit>)
      return codec(v.txn_id, v.agreed_kv_capacity, v.agreed_slots);
    if constexpr (std::is_same_v<T, SwapCommitted>) return codec(v.txn_id);
    if constexpr (std::is_same_v<T, SwapAbort>) return codec(v.txn_id, v.reason);
    if constexpr (std::is_same_v<T, SwapAbortAck>)
      return codec(v.txn_id, v.released_bytes, v.held_bytes_by_class);
    if constexpr (std::is_same_v<T, PhaseBegin>)
      return codec(v.phase_id, v.seq_base, v.schedule_digest, v.positions_hash,
                   v.step_record_bytes);
    if constexpr (std::is_same_v<T, PhaseVote>)
      return codec(v.phase_id, v.ok, v.error, v.dropped, v.schedule_digest);
    if constexpr (std::is_same_v<T, PhaseGo>) return codec(v.phase_id, v.cancel);
    if constexpr (std::is_same_v<T, PhaseDone>)
      return codec(v.phase_id, v.ok, v.positions_hash, v.error);
    if constexpr (std::is_same_v<T, Heartbeat>) return codec(v.monotonic_ns);
    if constexpr (std::is_same_v<T, HeartbeatAck>) return codec(v.monotonic_ns);
    if constexpr (std::is_same_v<T, Stop>) return codec(v.reason);
    if constexpr (std::is_same_v<T, StopAck>) return true;
  }
};

}  // namespace
std::optional<Bytes> EncodeMessage(const Message& value) { return wire::Encode(value, Fields{}); }
std::optional<Message> DecodeMessage(std::span<const std::uint8_t> bytes) {
  auto value = wire::Decode<Message>(bytes, Fields{});

  return value;
}
std::optional<std::size_t> PayloadSize(std::span<const std::uint8_t> prefix) {
  wire::Reader reader{prefix};
  std::uint32_t n = 0;
  if (!reader(n) || !reader.bytes.empty() || n == 0 || n > kMaxPayload) return {};
  return n;
}
}  // namespace llmp::runtime::pair
