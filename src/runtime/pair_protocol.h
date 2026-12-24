// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_RUNTIME_PAIR_PROTOCOL_H_
#define LLMP_RUNTIME_PAIR_PROTOCOL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>
namespace llmp::runtime::pair {
inline constexpr char kProtocol[] = "llmp-dev-pair/4";
inline constexpr std::size_t kMaxPayload = 4U << 20;
using Bytes = std::vector<std::uint8_t>;
struct Hello {
  std::string protocol{};
  std::string build_id{};
  std::uint32_t rank{};
  std::uint64_t incarnation{};
  std::uint32_t world_size{};
  bool operator==(const Hello&) const = default;
};
struct TransportOffer {
  std::uint64_t session{};
  Bytes offer_bytes{};
  bool operator==(const TransportOffer&) const = default;
};
struct PairUp {
  std::uint64_t session{};
  bool operator==(const PairUp&) const = default;
};
struct Precheck {
  std::uint64_t txn_id{};
  std::string base_model_id{};
  std::string assignment_sha256{};
  bool operator==(const Precheck&) const = default;
};
struct PrecheckReply {
  std::uint64_t txn_id{};
  bool ok{};
  std::uint64_t predicted_kv_capacity{};
  std::string error{};
  bool operator==(const PrecheckReply&) const = default;
};
struct PrepareSwap {
  std::uint64_t txn_id{};
  std::string base_model_id{};
  std::string assignment_sha256{};
  std::uint64_t phase_id{};
  bool operator==(const PrepareSwap&) const = default;
};
struct SwapProgress {
  std::uint64_t txn_id{};
  std::uint64_t bytes_loaded{};
  std::uint64_t bytes_total{};
  bool operator==(const SwapProgress&) const = default;
};
struct SwapReady {
  std::uint64_t txn_id{};
  std::uint32_t rank{};
  std::string base_model_id{};
  std::string assignment_sha256{};
  std::string artifact_digest{};
  std::string state_layout_hash{};
  std::string graph_io_schema_hash{};
  std::uint64_t available_kv_capacity{};
  std::uint32_t slots{};
  std::uint64_t session{};
  bool operator==(const SwapReady&) const = default;
};
struct SwapCommit {
  std::uint64_t txn_id{};
  std::uint64_t agreed_kv_capacity{};
  std::uint32_t agreed_slots{};
  bool operator==(const SwapCommit&) const = default;
};
struct SwapCommitted {
  std::uint64_t txn_id{};
  bool operator==(const SwapCommitted&) const = default;
};
struct SwapAbort {
  std::uint64_t txn_id{};
  std::string reason{};
  bool operator==(const SwapAbort&) const = default;
};
struct SwapAbortAck {
  std::uint64_t txn_id{};
  std::uint64_t released_bytes{};
  std::vector<std::uint64_t> held_bytes_by_class{};
  bool operator==(const SwapAbortAck&) const = default;
};
struct PhaseBegin {
  std::uint64_t phase_id{};
  std::uint64_t seq_base{};
  std::string schedule_digest{};
  std::uint64_t positions_hash{};
  Bytes step_record_bytes{};
  bool operator==(const PhaseBegin&) const = default;
};
struct PhaseVote {
  std::uint64_t phase_id{};
  bool ok{};
  std::string error{};
  std::vector<std::uint64_t> dropped{};
  std::string schedule_digest{};
  bool operator==(const PhaseVote&) const = default;
};
struct PhaseGo {
  std::uint64_t phase_id{};
  bool cancel{};
  bool operator==(const PhaseGo&) const = default;
};
struct PhaseDone {
  std::uint64_t phase_id{};
  bool ok{};
  std::uint64_t positions_hash{};
  std::string error{};
  bool operator==(const PhaseDone&) const = default;
};
struct Heartbeat {
  std::uint64_t monotonic_ns{};
  bool operator==(const Heartbeat&) const = default;
};
struct HeartbeatAck {
  std::uint64_t monotonic_ns{};
  bool operator==(const HeartbeatAck&) const = default;
};
struct Stop {
  std::string reason{};
  bool operator==(const Stop&) const = default;
};
struct StopAck {
  bool operator==(const StopAck&) const = default;
};
// Variant order is the wire tag in version 1.
using Message =
    std::variant<Hello, TransportOffer, PairUp, Precheck, PrecheckReply, PrepareSwap, SwapProgress,
                 SwapReady, SwapCommit, SwapCommitted, SwapAbort, SwapAbortAck, PhaseBegin,
                 PhaseVote, PhaseGo, PhaseDone, Heartbeat, HeartbeatAck, Stop, StopAck>;
std::optional<Bytes> EncodeMessage(const Message& value);
std::optional<Message> DecodeMessage(std::span<const std::uint8_t> bytes);
std::optional<std::size_t> PayloadSize(std::span<const std::uint8_t> prefix);
}  // namespace llmp::runtime::pair
#endif  // LLMP_RUNTIME_PAIR_PROTOCOL_H_
