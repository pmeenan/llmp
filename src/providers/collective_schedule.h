// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PROVIDERS_COLLECTIVE_SCHEDULE_H_
#define LLMP_PROVIDERS_COLLECTIVE_SCHEDULE_H_
#include <optional>
#include <string_view>

#include "base/sha256.h"
#include "providers/collective.h"
namespace llmp::providers {
inline constexpr std::uint64_t kMaxSeqCounter = (1ULL << 48) - 1;
std::uint64_t MakeSeqBase(std::uint16_t session, std::uint64_t counter);
constexpr std::uint16_t SeqSession(std::uint64_t seq) {
  return static_cast<std::uint16_t>(seq >> 48);
}
constexpr std::uint64_t SeqCounter(std::uint64_t seq) { return seq & kMaxSeqCounter; }
std::optional<std::uint64_t> AdvanceSeqBase(std::uint64_t seq, std::uint64_t increment);
std::uint32_t RingSlot(std::uint64_t seq, CollectiveLimits limits);
struct Chunk {
  std::uint64_t offset;
  std::uint64_t bytes;
};
struct PipelineStep {
  bool start;
  std::uint64_t chunk;
  bool operator==(const PipelineStep&) const = default;
};
// Indexed to avoid allocating a list proportional to a potentially huge count.
struct ChunkPlan {
  std::uint64_t bytes, chunk_bytes, chunks;
  std::uint32_t depth;
  Chunk At(std::uint64_t index) const;
  PipelineStep Step(std::uint64_t index) const;
};
std::optional<ChunkPlan> PlanChunks(const CollectiveCall& call, CollectiveLimits limits);
// One wire ordinal per chunk, including a single flag for a barrier.
// Zero means invalid shape or limits.
std::uint64_t WireOpsFor(const CollectiveCall& call, CollectiveLimits limits);
base::Sha256Digest ScheduleDigest(std::span<const CollectiveCall> calls,
                                  std::string_view backend_name, CollectiveLimits limits);
struct VocabCandidate {
  float value;
  std::uint32_t global_id;
};
VocabCandidate VocabArgmaxReduce(std::span<const VocabCandidate> candidates);
}  // namespace llmp::providers
#endif
