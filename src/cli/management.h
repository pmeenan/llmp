// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CLI wrappers for the local management HTTP API (D-064; slice M5-09):
// `llmp health`, `llmp models [ID]`, `llmp jobs [ID | cancel ID | retry ID]`,
// and `llmp rm <ID>`.

#ifndef LLMP_CLI_MANAGEMENT_H_
#define LLMP_CLI_MANAGEMENT_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

int Health(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Models(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Jobs(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Remove(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_MANAGEMENT_H_
