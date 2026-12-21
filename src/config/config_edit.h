// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Atomic, drop-in-aware editor for node configuration TOML files.
// Every mutation parses and validates the full resulting configuration
// (including sibling main/drop-in files) through ParseNodeConfig in memory
// before replacing the target file via temp-file + fsync + rename.

#ifndef LLMP_CONFIG_CONFIG_EDIT_H_
#define LLMP_CONFIG_CONFIG_EDIT_H_

#include <expected>
#include <filesystem>
#include <string>
#include <string_view>

#include "config/node_config.h"

namespace llmp::config {

inline constexpr std::string_view kMinimalDefaultConfig = "schema_version = 2\n";
inline constexpr std::string_view kRedactedValue = "<redacted>";

// Reads the effective configuration (main file plus sibling drop-ins) and
// returns the value at `dotted_key` formatted as TOML (or JSON when `as_json`
// is true). Inline `client.api_keys` secrets are redacted.
std::expected<std::string, std::string> GetConfigValue(
    const std::filesystem::path& path, std::string_view dotted_key, bool as_json = false,
    const std::filesystem::path& anchor = kDefaultAnchor);

// Parses `path` (or starts from `kMinimalDefaultConfig` when missing), applies
// `raw_value` at `dotted_key`, validates the full resulting document (with
// sibling drop-ins) via ParseNodeConfig, and atomically writes `path` only if
// validation passes.
std::expected<void, std::string> SetConfigValue(
    const std::filesystem::path& path, std::string_view dotted_key, std::string_view raw_value,
    const std::filesystem::path& anchor = kDefaultAnchor);

// Removes `dotted_key` from `path` (pruning parent sub-tables that become
// empty), validates the full resulting document via ParseNodeConfig, and
// atomically writes `path` only if validation passes.
std::expected<void, std::string> UnsetConfigValue(
    const std::filesystem::path& path, std::string_view dotted_key,
    const std::filesystem::path& anchor = kDefaultAnchor);

// Validates `default_toml` through ParseNodeConfig and atomically writes it
// to `path` preserving existing file mode (or 0644 if creating).
std::expected<void, std::string> ResetConfig(
    const std::filesystem::path& path, std::string_view default_toml = kMinimalDefaultConfig,
    const std::filesystem::path& anchor = kDefaultAnchor);

// Formats the effective configuration (main file plus sibling drop-ins) as
// TOML or JSON, redacting any inline `client.api_keys` secrets.
std::expected<std::string, std::string> FormatConfigShow(
    const std::filesystem::path& path, bool as_json = false,
    const std::filesystem::path& anchor = kDefaultAnchor);

}  // namespace llmp::config

#endif  // LLMP_CONFIG_CONFIG_EDIT_H_
