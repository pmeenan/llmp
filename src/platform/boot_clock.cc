// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "platform/boot_clock.h"

#include <ctime>

namespace llmp::platform {

std::chrono::nanoseconds SinceBoot() noexcept {
  timespec now{};
  if (clock_gettime(CLOCK_BOOTTIME, &now) != 0) return {};  // only for an unknown clock
  return std::chrono::seconds(now.tv_sec) + std::chrono::nanoseconds(now.tv_nsec);
}

}  // namespace llmp::platform
