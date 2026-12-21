// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Secrets & API key management CLI:
// - `llmp auth hf [set|status|clear] [--stdin] [--file PATH] [--config FILE] [--json]`
// - `llmp auth key create [--role inference|admin] [--label TEXT] [--file PATH] [--json]`
// - `llmp auth key revoke <id-or-prefix> [--file PATH] [--config FILE]`
// - `llmp auth key list [--file PATH] [--config FILE] [--json]`

#ifndef LLMP_CLI_AUTH_H_
#define LLMP_CLI_AUTH_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

int Auth(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_AUTH_H_
