// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What a request may retain (D-041, D-045, D-148; docs/retention-policy.md
// "Retention, release and expiry"): the API sets it from a request's
// `llmp-retain` header or Claude Code's request class, and the release
// ledger (retention_release.h) acts on it.

#ifndef LLMP_RUNTIME_RETAIN_MODE_H_
#define LLMP_RUNTIME_RETAIN_MODE_H_

#include <cstdint>

namespace llmp::runtime {

// kFinal (the final-request flag) publishes no continuation and releases
// the active tip it continued at retirement; kNoRetain (the no-retain hint,
// and Claude Code's `auxiliary` request class by default) withholds only its
// own continuation. Neither refreshes the continuation it reuses; both still
// use, create and refresh shared prefixes.
enum class RetainMode : std::uint8_t { kRetain, kFinal, kNoRetain };

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_RETAIN_MODE_H_
