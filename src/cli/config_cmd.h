// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CLI configuration, model routing, and Tailscale integration commands:
// - `llmp config show|get|set|unset|check|reset [--config FILE] [--json]`
// - `llmp config tailscale enable|disable|status [--mode serve|cert]
//                          [--https PORT] [--service NAME] [--config FILE] [--json]`
// - `llmp model enable|disable|set|default|alias ... [--config FILE]`

#ifndef LLMP_CLI_CONFIG_CMD_H_
#define LLMP_CLI_CONFIG_CMD_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

int Config(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int ModelCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_CONFIG_CMD_H_
