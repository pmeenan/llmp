// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Self-documenting CLI help topics, shell completions, and JSON version
// reporting (`llmp help [topic]`, `llmp completion bash|zsh|fish`,
// `llmp --version --json`).

#ifndef LLMP_CLI_HELP_H_
#define LLMP_CLI_HELP_H_

#include <cstdio>
#include <span>
#include <string>
#include <string_view>

#include "base/build_info.h"

namespace llmp::cli {

// Returns the list of supported `llmp help <topic>` topic names
// (run, batch, models, config, service, tailscale, tls, mcp, clients, auth,
// env, exit-codes).
std::span<const std::string_view> HelpTopics();

// Returns the help text for a topic or subcommand name, or empty if unknown.
std::string_view HelpTopicText(std::string_view topic);

// Generates a shell completion script for "bash", "zsh", or "fish".
// Returns empty string for unknown shells.
std::string CompletionScript(std::string_view shell);

// Formats `llmp --version --json` including live device/capability summary.
std::string VersionJson(const base::BuildInfo& info);

int HelpCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int CompletionCmd(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_HELP_H_
