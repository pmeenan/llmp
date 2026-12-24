// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_COLLECTIVE_RING_H_
#define LLMP_COLLECTIVE_RING_H_
#include "providers/collective_schedule.h"
namespace llmp::providers {
struct alignas(64) RingSlotControl {
  uint64_t doorbell, bytes;
  alignas(64) uint64_t tx_free_seq;
  alignas(64) uint64_t rx[2];
  alignas(64) unsigned blocks;
};
// Followed by four TX then four RX chunks, each max_chunk_bytes long.
// Zero is the unpublished tag. Wire sessions start at one.
struct alignas(64) CollectiveRing {
  // Each domain performs read-modify-write only on its own sticky word.
  uint32_t gpu_error, host_error;
  unsigned session;
  uint64_t last;
  RingSlotControl slots[4];
};
inline constexpr unsigned kStripeThreshold = 16384;
bool LaunchCollective(NativeStream stream, CollectiveCall call, ChunkPlan plan, uint64_t pool,
                      unsigned rank, uint64_t stride);
}  // namespace llmp::providers
#endif
