// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `llmp tls` subcommand (D-065): export the node's local name-constrained CA.
#ifndef LLMP_CLI_TLS_H_
#define LLMP_CLI_TLS_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

int Tls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_TLS_H_
