// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// `llmp client` and `llmp client skill`: emit ready-to-run client CLI
// commands, configuration snippets, and live SKILL.md install commands backed
// by `llmp_client_docs` (M3.11 Step 7). Never accepts or echoes raw secrets.

#ifndef LLMP_CLI_CLIENT_CMD_H_
#define LLMP_CLI_CLIENT_CMD_H_

#include <cstdio>
#include <span>
#include <string>
#include <string_view>

namespace llmp::cli {

// True when `base_url` is an HTTPS endpoint on a non-Tailscale host/IP where
// `local_ca` clients should be reminded to run `llmp tls ca-install`.
bool NeedsLocalCaReminder(std::string_view base_url, bool local_ca_enabled);

int ClientCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_CLIENT_CMD_H_
