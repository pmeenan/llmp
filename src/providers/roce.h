// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_ROCE_H_
#define LLMP_ROCE_H_
#include <array>
#include <memory>

#include "providers/collective.h"
namespace llmp::providers {
// One ordered stream per link, with contiguous wire ordinals (including
// across phase boundaries). Skipping slots can overwrite an unread RX.
// Both peers agree on the schedule and exchange offers on a trusted channel.
// Use the same limits for construction, pool sizing and wire counting.
// P=2, K=4, with a positive multiple of 16 bytes per chunk.
// Both ranks must finish Connect before either submits the first operation.
// The Wave 3 conductor propagates peer aborts over the control channel.
// Retire stream work before Disconnect, which drains published writes.
// Preserve pool addresses across re-registration for graph replay.
// Session IDs must be positive and strictly increasing per provider.
std::unique_ptr<CollectiveProvider> MakeRoceProvider(unsigned rank, CollectiveLimits limits = {},
                                                     std::array<std::string, 2> devices = {
                                                         "rocep1s0f1", "roceP2p1s0f1"});
}  // namespace llmp::providers
#endif
