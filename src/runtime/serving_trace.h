// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The serving node's trace events (D-147; base/trace.h): a swap with its
// parts and a reclaim decision, recorded where they end. Each returns at
// once unless a capture records.

#ifndef LLMP_RUNTIME_SERVING_TRACE_H_
#define LLMP_RUNTIME_SERVING_TRACE_H_

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#include "memory/reclaim.h"
#include "runtime/serving.h"

namespace llmp::runtime {

// A swap from its request to `ended` (its setup's end, or its failure),
// on the swaps row, with its evict, restore, page-in and setup parts
// nested in it, and one `displaced` event per model whose weights it
// displaced (SwapParts::displaced).
void TraceSwap(const SwapParts& parts, Clock::time_point ended);

// A switch's displacement record for a log line: each model's displaced
// weights, then what the incoming model reloaded ("displaced nothing" when
// it displaced no weights).
std::string DescribeDisplacement(const SwapParts& parts);

// A reclaim from `began_ns` (base::trace::Now(), 0 if no capture recorded
// then) to now: what it needed for `why`, what it freed, by kind.
void TraceReclaim(std::uint64_t began_ns, std::string_view why, std::uint64_t needed,
                  std::uint64_t freed,
                  const std::array<std::uint64_t, memory::kReclaimKinds>& count,
                  const std::array<std::uint64_t, memory::kReclaimKinds>& freed_by);

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_SERVING_TRACE_H_
