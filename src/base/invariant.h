// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The debug-build invariant pass (M3.5 V1, docs/architecture.md "Step-boundary
// invariant pass"). The module that owns some accounting state also provides
// a read-only `CheckInvariants() const` returning
// `std::expected<void, std::string>`: the first disagreement between a
// running total and the records it summarises, naming the invariant and the
// values. This macro runs one at a step boundary, on the thread that owns
// the state it reads, holding no lock (D-007), and ends the process (Fatal,
// D-066) on a violation. A check that reads state two threads own (a paged
// node's driver-side slot books against its catalog) runs inside a
// PagedNode::Call, on the catalog's thread while the driver waits.
//
// Compiled in only when the build defines LLMP_INVARIANT_CHECKS: the
// sanitizer presets (LLMP_SANITIZE: `check:full`, `check:spark`) and Debug
// builds, or LLMP_INVARIANT_CHECKS=ON explicitly (CMakeLists.txt).
// Otherwise the expression is still compiled (so a renamed check breaks
// every build) but never evaluated, and costs nothing. The
// CheckInvariants() functions themselves always exist, so unit tests
// exercise them in every build.

#ifndef LLMP_BASE_INVARIANT_H_
#define LLMP_BASE_INVARIANT_H_

#include "base/check.h"

#ifdef LLMP_INVARIANT_CHECKS
#define LLMP_INVARIANT_PASS(expression)                    \
  do {                                                     \
    if (const auto llmp_pass_ = (expression); !llmp_pass_) \
      ::llmp::base::Fatal(llmp_pass_.error());             \
  } while (false)
#else
#define LLMP_INVARIANT_PASS(expression)                        \
  do {                                                         \
    if (false) {                                               \
      [[maybe_unused]] const auto llmp_unused_ = (expression); \
    }                                                          \
  } while (false)
#endif

#endif  // LLMP_BASE_INVARIANT_H_
