// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CLI root self-discovery (`llmp describe [--json]`) and CLI/HTTP `SKILL.md`
// emitter (`llmp skill [cli|http]`).

#ifndef LLMP_CLI_DESCRIBE_CMD_H_
#define LLMP_CLI_DESCRIBE_CMD_H_

#include <cstdio>
#include <span>
#include <string>
#include <string_view>

namespace llmp::cli {

// Builds the dedicated CLI-mode SKILL.md (distinct from HTTP/web SKILL.md).
std::string GenerateCliSkillMarkdown();

// `llmp describe [--json] [--config FILE]`
int RunDescribe(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

// `llmp skill [cli|http] [--url URL] [--config FILE]`
int RunSkill(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

// `llmp archive ls|list|info <repo|id> [--json] [--config FILE] [--archive DIR] [--store DIR]`
int RunArchiveDiscovery(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_DESCRIBE_CMD_H_
