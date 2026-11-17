// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_CLI_STORE_H_
#define LLMP_CLI_STORE_H_
#include <cstdio>
#include <span>
#include <string_view>
namespace llmp::cli {
// `llmp store reseal` (import/reseal.h).
int Store(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
}  // namespace llmp::cli
#endif  // LLMP_CLI_STORE_H_
