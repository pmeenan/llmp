// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/thread_affinity.h"

#include <sched.h>
namespace llmp::platform {
bool PinCurrentThread() {
  int cpu = sched_getcpu();
  if (cpu < 0 || cpu >= CPU_SETSIZE) return false;
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(static_cast<unsigned>(cpu), &mask);
  return sched_setaffinity(0, sizeof(mask), &mask) == 0;
}
}  // namespace llmp::platform
