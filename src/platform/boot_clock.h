// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_PLATFORM_BOOT_CLOCK_H_
#define LLMP_PLATFORM_BOOT_CLOCK_H_

#include <chrono>

namespace llmp::platform {

// Time since boot, suspend included (CLOCK_BOOTTIME): for idle caps that keep
// counting while the machine sleeps (D-055), unlike the steady clock.
std::chrono::nanoseconds SinceBoot() noexcept;

}  // namespace llmp::platform

#endif  // LLMP_PLATFORM_BOOT_CLOCK_H_
