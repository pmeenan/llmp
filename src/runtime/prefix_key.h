// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Chained 128-bit XXH3 prefix keys over 64-token blocks, independent
// shared-prefix retention and bucket lookup (PrefixBucketTable), shared transfer
// coordination (SharedPrefixTransfers), renderer-agnostic message prefix
// boundaries, and differential reply divergence discovery (D-031, D-055, M3.5).

#ifndef LLMP_RUNTIME_PREFIX_KEY_H_
#define LLMP_RUNTIME_PREFIX_KEY_H_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/xxh3.h"
#include "chat/chat.h"
#include "runtime/turn_reuse.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {

inline constexpr std::size_t kPrefixBlockTokens = 64;

struct ConditioningInput {
  std::uint32_t position = 0;  // token position where conditioning applies
  std::string digest;          // e.g., image / media content digest

  bool operator==(const ConditioningInput& other) const noexcept = default;
};

// Full D-055 prefix identity (not model identity alone): artifact,
// state-producing plan and non-text conditioning inputs at their positions
// (a media model also keys its media into the tokens, Llm::MediaKey). No
// caller identity: a shared prefix is node-wide per model, across API keys
// (owner, 2026-11-13; D-055).
struct PrefixDomain {
  std::string artifact_id;
  std::string plan_id;
  std::vector<ConditioningInput> conditioning;

  bool operator==(const PrefixDomain& other) const noexcept = default;
};

base::Xxh3Digest ComputePrefixDomainDigest(const PrefixDomain& domain);

struct PrefixEndpointKey {
  base::Xxh3Digest domain_digest{};
  base::Xxh3Digest parent_digest{};    // domain_digest for block 0, else block_digest[b - 1]
  base::Xxh3Digest endpoint_digest{};  // block_digest[b] if full block, else hash of parent + tail
  std::size_t token_count = 0;         // total tokens covered (> 0)
  std::size_t block_index = 0;         // (token_count - 1) / kPrefixBlockTokens
  std::uint8_t tail_count = 0;         // 0 when token_count % 64 == 0, else 1..63
  std::array<std::int32_t, kPrefixBlockTokens> tail_tokens{};
  base::Xxh3Digest tail_conditioning_digest{};

  bool operator==(const PrefixEndpointKey& other) const noexcept = default;
};

// Computes the chained 128-bit digest for each complete 64-token block in `tokens`.
std::vector<base::Xxh3Digest> ComputePrefixBlockChain(const PrefixDomain& domain,
                                                      std::span<const std::int32_t> tokens);

// Computes the exact PrefixEndpointKey for `tokens.first(endpoint_tokens)`.
PrefixEndpointKey ComputePrefixEndpointKey(const PrefixDomain& domain,
                                           std::span<const std::int32_t> tokens,
                                           std::size_t endpoint_tokens);

struct PrefixEntry {
  PrefixEndpointKey key;
  std::uint64_t handle = 0;  // opaque snapshot/state handle
  std::chrono::steady_clock::time_point created;
  std::chrono::steady_clock::time_point last_used;
  std::uint64_t reuses = 0;
};

struct PrefixLookupHit {
  PrefixEndpointKey key;
  std::uint64_t handle = 0;
  std::uint64_t reuses = 0;
  std::size_t bucket_probes = 0;
};

class PrefixBucketTable {
 public:
  PrefixBucketTable() = default;

  void Insert(const PrefixEndpointKey& key, std::uint64_t handle,
              std::chrono::steady_clock::time_point now);
  void Insert(const PrefixEndpointKey& key, std::uint64_t handle,
              std::chrono::steady_clock::time_point created,
              std::chrono::steady_clock::time_point last_used, std::uint64_t reuses);

  std::optional<PrefixLookupHit> LookupLongest(
      const PrefixDomain& domain, std::span<const std::int32_t> prompt_tokens,
      std::chrono::steady_clock::time_point now,
      std::chrono::steady_clock::duration retention = kTurnCheckpointRetention);

  std::optional<PrefixLookupHit> FindLongest(
      const PrefixDomain& domain, std::span<const std::int32_t> prompt_tokens,
      std::chrono::steady_clock::time_point now,
      std::chrono::steady_clock::duration retention = kTurnCheckpointRetention) const;

  std::optional<std::uint64_t> FindExact(
      const PrefixEndpointKey& key, std::chrono::steady_clock::time_point now,
      std::chrono::steady_clock::duration retention = kTurnCheckpointRetention) const;

  std::size_t Size() const noexcept;
  void Clear() noexcept;

 private:
  struct Xxh3DigestHash {
    std::size_t operator()(const base::Xxh3Digest& d) const noexcept {
      std::size_t val = 0;
      std::memcpy(&val, d.data(), sizeof(val));
      return val;
    }
  };

  std::unordered_map<base::Xxh3Digest, std::vector<PrefixEntry>, Xxh3DigestHash> buckets_;
};

struct TransferAcquire {
  std::uint64_t ticket_id = 0;
  bool is_leader = false;
};

class SharedPrefixTransfers {
 public:
  SharedPrefixTransfers() = default;

  TransferAcquire Acquire(const base::Xxh3Digest& endpoint_digest);
  bool Complete(std::uint64_t ticket_id, bool succeeded,
                std::optional<std::uint32_t> source_slot = std::nullopt);
  bool Fail(std::uint64_t ticket_id) noexcept { return Complete(ticket_id, false, std::nullopt); }
  bool Cancel(std::uint64_t ticket_id) noexcept { return Fail(ticket_id); }
  bool Join(std::uint64_t ticket_id, std::optional<std::uint32_t>* source_slot_out = nullptr);
  void ReleaseFollower(std::uint64_t ticket_id) noexcept;
  std::size_t ActiveTransfers() const noexcept;
  bool HasPendingWaiters() const noexcept;
  std::size_t WaitersOn(std::uint64_t ticket_id) const noexcept;

 private:
  struct TicketState {
    base::Xxh3Digest endpoint_digest{};
    std::size_t waiters = 0;
    std::size_t active_followers = 0;
    bool completed = false;
    bool succeeded = false;
    bool failed = false;
    std::optional<std::uint32_t> source_slot;
  };

  struct Xxh3DigestHash {
    std::size_t operator()(const base::Xxh3Digest& d) const noexcept {
      std::size_t val = 0;
      std::memcpy(&val, d.data(), sizeof(val));
      return val;
    }
  };

  mutable std::mutex mutex_;
  std::uint64_t next_ticket_id_ = 0;
  std::unordered_map<base::Xxh3Digest, std::uint64_t, Xxh3DigestHash> in_flight_;
  std::unordered_map<std::uint64_t, TicketState> tickets_;
};

struct MessagePrefixBoundary {
  std::size_t message_count = 0;
  std::size_t token_count = 0;
  PrefixEndpointKey key;
};

// Optional encode/charge hook for boundary discovery so callers holding a
// request memory budget can charge temporary encode scratch and enforce
// token/cancellation limits without depending on intake_limits.h.
using BoundaryEncodeFn = std::function<bool(std::string_view text,
                                            std::span<const tokenizer::SpecialSpan> specials,
                                            std::vector<tokenizer::TokenId>& out)>;

std::expected<std::vector<MessagePrefixBoundary>, std::string> DiscoverMessagePrefixBoundaries(
    const PrefixDomain& domain, const chat::Conversation& conversation,
    const chat::ChatTemplate& chat_template, const tokenizer::Tokenizer& tokenizer,
    std::span<const std::int32_t> full_prompt_tokens, const BoundaryEncodeFn& encode = {},
    const std::function<bool()>* cancelled = nullptr);

struct ReplyDivergenceBoundary {
  std::size_t open_turn_tokens = 0;
  std::size_t next_turn_stable_tokens = 0;
  bool diverges_from_open_turn = false;
};

std::expected<ReplyDivergenceBoundary, std::string> DiscoverReplyDivergenceBoundary(
    const chat::Conversation& completed_turn, const chat::ChatTemplate& chat_template,
    const tokenizer::Tokenizer& tokenizer, std::span<const std::int32_t> open_turn_tokens,
    const BoundaryEncodeFn& encode = {}, const std::function<bool()>* cancelled = nullptr,
    const std::optional<chat::jinja::CivilTime>& now = std::nullopt);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_PREFIX_KEY_H_
