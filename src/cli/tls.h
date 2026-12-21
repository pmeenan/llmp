// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `llmp tls` subcommand (D-065):
// - `llmp tls export-ca [--config FILE] [--out FILE]`
// - `llmp tls ca-install [--config FILE] [--ca-file PATH] [--os windows|macos|linux|all]
//                       [--inline] [--uninstall] [--url BASE_URL]`
#ifndef LLMP_CLI_TLS_H_
#define LLMP_CLI_TLS_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

int Tls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_TLS_H_
