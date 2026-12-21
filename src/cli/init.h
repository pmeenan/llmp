// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// First-run onboarding wizard (`llmp init`).

#ifndef LLMP_CLI_INIT_H_
#define LLMP_CLI_INIT_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

// `llmp init [--yes] [--config FILE] [--store DIR] [--model SHORT_NAME]
//            [--tailscale] [--no-start] [--skip-model] [--help]`
int RunInit(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_INIT_H_
