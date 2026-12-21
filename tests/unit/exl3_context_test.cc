// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The locked ExLlamaV3 headers' sizes for the GEMM kernels' device context
// (every profile; docs/backend-proof.md, "Extension state"): upstream v1.7.5
// allocates a 12,591,376-byte lock + partial-sum slot area and a 16 MiB
// workspace per device (exl3_devctx.cu, not kept). A new pin that changes
// them fails here. This header is the component's only use in a profile
// without CUDA.

#include <gtest/gtest.h>

#include <cstddef>

#include "quant/exl3_devctx.cuh"

namespace {

TEST(Exl3ContextTest, LockAreaAndWorkspaceSizes) {
  // The lock + partial-sum slot area: one per output tile, two barrier
  // counters per group, the MoE scheduler's state, 2 grid-barrier ints, and
  // EXL3_SLOT_FLOATS partial-sum floats, as v1.7.5 exl3_devctx.cu sizes them.
  constexpr std::size_t kLockInts = EXL3_SLOT_OFFSET + EXL3_SLOT_FLOATS;
  EXPECT_EQ(kLockInts * sizeof(int), 12'591'376U);
  // The barriers follow the tile locks, the scheduler the barriers, and the
  // partial-sum slots follow the scheduler + 2 grid-barrier ints.
  EXPECT_EQ(BARRIER_LOCKS_OFFSET, MAX_TILES_C);
  EXPECT_EQ(MOE_SCHED_OFFSET, MAX_TILES_C + (2 * MAX_BARRIERS));
  EXPECT_EQ(EXL3_SLOT_OFFSET, MOE_SCHED_OFFSET + MOE_SCHED_INTS + 2);
  EXPECT_EQ(WORKSPACE_SIZE, 16 * 1024 * 1024);
  EXPECT_EQ((kLockInts * sizeof(int)) + WORKSPACE_SIZE, 29'368'592U);
}

}  // namespace
