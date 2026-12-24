// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "providers/collective_schedule.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "base/check.h"
namespace llmp::providers {
std::uint64_t MakeSeqBase(std::uint16_t session, std::uint64_t counter) {
  base::Check(counter <= kMaxSeqCounter, "invalid collective counter");
  return (std::uint64_t{session} << 48) | counter;
}
std::optional<std::uint64_t> AdvanceSeqBase(std::uint64_t seq, std::uint64_t increment) {
  if (increment > kMaxSeqCounter - SeqCounter(seq)) return {};
  return seq + increment;
}
std::uint32_t RingSlot(std::uint64_t seq, CollectiveLimits limits) {
  base::Check(limits.pipeline_depth > 0 && limits.pipeline_depth <= limits.ring_slots / 2,
              "insufficient collective ring slots");
  return static_cast<std::uint32_t>(SeqCounter(seq) % limits.ring_slots);
}
Chunk ChunkPlan::At(std::uint64_t index) const {
  base::Check(index < chunks, "invalid chunk");
  const auto offset = index * chunk_bytes;
  return {offset, std::min(bytes - offset, chunk_bytes)};
}
PipelineStep ChunkPlan::Step(std::uint64_t index) const {
  base::Check(index < 2 * chunks, "invalid pipeline step");
  const auto fill = std::min<std::uint64_t>(chunks, depth);
  if (index < fill) return {true, index};
  if (index >= 2 * chunks - fill) return {false, index - chunks};
  const auto i = index - fill;
  return i % 2 == 0 ? PipelineStep{false, i / 2} : PipelineStep{true, fill + i / 2};
}
std::optional<ChunkPlan> PlanChunks(const CollectiveCall& c, CollectiveLimits l) {
  if (l.world_size < 2 || !l.pipeline_depth || l.pipeline_depth > l.ring_slots / 2 ||
      !l.max_chunk_bytes || c.root >= l.world_size || c.op > CollectiveOp::kVocabArgmax ||
      c.element > CollectiveElement::kF32)
    return {};
  if (c.op == CollectiveOp::kBarrier) return ChunkPlan{0, 0, 1, l.pipeline_depth};
  std::uint64_t width = 1;
  switch (c.element) {
    case CollectiveElement::kByte:
      break;
    case CollectiveElement::kI32:
    case CollectiveElement::kF32:
      width = 4;
      break;
    case CollectiveElement::kF16:
    case CollectiveElement::kBf16:
      width = 2;
      break;
  }
  if (c.op == CollectiveOp::kVocabArgmax) {
    if (c.element != CollectiveElement::kF32) return {};
    width = sizeof(VocabCandidate);
  }
  const auto chunk = l.max_chunk_bytes / width * width;
  if (!chunk || !c.count || c.count > UINT64_MAX / width) return {};
  const auto bytes = c.count * width;
  if (c.op == CollectiveOp::kAllGather && bytes > UINT64_MAX / l.world_size) return {};
  const auto chunks = 1 + (bytes - 1) / chunk;
  if (chunks > kMaxSeqCounter) return {};
  return ChunkPlan{bytes, chunk, chunks, l.pipeline_depth};
}
std::uint64_t WireOpsFor(const CollectiveCall& c, CollectiveLimits l) {
  const auto p = PlanChunks(c, l);
  return p ? p->chunks : 0;
}
base::Sha256Digest ScheduleDigest(std::span<const CollectiveCall> calls,
                                  std::string_view backend_name, CollectiveLimits l) {
  base::Sha256 hash;
  hash.Update("llmp-collective-v1");
  // Fixed-width little-endian fields, excluding local pointers and padding.
  auto put = [&](std::uint64_t n) {
    std::byte bytes[8];
    for (auto& b : bytes) {
      b = static_cast<std::byte>(n & 255);
      n >>= 8;
    }
    hash.Update(bytes);
  };
  put(backend_name.size());
  hash.Update(backend_name);
  put(l.world_size);
  put(l.max_chunk_bytes);
  put(l.pipeline_depth);
  put(l.ring_slots);
  put(calls.size());
  for (const auto& c : calls) {
    put(static_cast<unsigned>(c.op));
    put(static_cast<unsigned>(c.element));
    put(c.root);
    put(c.ordinal);
    put(c.count);
  }
  return hash.Finish();
}
VocabCandidate VocabArgmaxReduce(std::span<const VocabCandidate> candidates) {
  VocabCandidate best{-std::numeric_limits<float>::infinity(), UINT32_MAX};
  for (auto c : candidates) {
    if (std::isnan(c.value) || c.value == std::numeric_limits<float>::infinity())
      return VocabCandidate{std::numeric_limits<float>::quiet_NaN(), kInvalidArgmaxId};
    if (c.value > best.value || (c.value == best.value && c.global_id < best.global_id)) best = c;
  }
  if (!std::isfinite(best.value))
    return VocabCandidate{std::numeric_limits<float>::quiet_NaN(), kInvalidArgmaxId};
  return best;
}
}  // namespace llmp::providers
