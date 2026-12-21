// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Role-scoped API key store for `client.api_key_file`.
//
// Line format (blank lines and '#' comments ignored):
//   <id>:<role>:<secret> [# <label>]
//   <role>:<secret>      [# <label>]
//   <secret>             [# <label>]   (legacy; defaults to inference role)
//
// Roles: "inference" or "admin" (admin satisfies inference too).

#ifndef LLMP_CONFIG_API_KEYS_H_
#define LLMP_CONFIG_API_KEYS_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::config {

enum class KeyRole : std::uint8_t { kInference, kAdmin };

std::string_view ToString(KeyRole role);
std::optional<KeyRole> KeyRoleOf(std::string_view text);
bool RoleSatisfies(KeyRole granted, KeyRole required);

struct ApiKeyEntry {
  std::string id;
  KeyRole role = KeyRole::kInference;
  std::string secret;
  std::string label;
};

struct CreatedApiKey {
  std::string id;
  KeyRole role = KeyRole::kInference;
  std::string label;
  std::string prefix;  // Masked display prefix (e.g. "llmp_adm_ab12...").
  std::string secret;  // Full secret, returned once at creation.
};

struct ApiKeySummary {
  std::string id;
  KeyRole role = KeyRole::kInference;
  std::string label;
  std::string prefix;  // Masked display prefix; full secret is never exposed.
};

// Masks an API key secret for display (never returns the full secret).
std::string MaskApiKeyPrefix(std::string_view secret);

// Parses entries from an API key file. Returns an error on I/O failure or
// malformed lines.
std::expected<std::vector<ApiKeyEntry>, std::string> LoadApiKeyEntries(
    const std::filesystem::path& path);

// Matches `presented_token` against `entries` in constant time without
// short-circuiting on length mismatch or first hit. Returns the matched role
// (upgrading to kAdmin if any matching entry grants kAdmin), or nullopt.
std::optional<KeyRole> MatchApiKey(std::span<const ApiKeyEntry> entries,
                                   std::string_view presented_token);

// Generates a 256-bit CSPRNG key (`llmp_inf_<base64url>` or
// `llmp_adm_<base64url>`), atomically appends it to `path` (preserving mode,
// defaulting to 0600 on creation), and returns the newly created key once.
std::expected<CreatedApiKey, std::string> CreateApiKey(const std::filesystem::path& path,
                                                       KeyRole role, std::string_view label = {});

// Atomically removes the single key matching `id_or_prefix` (exact ID, or
// prefix of at least 8 characters / masked prefix ending in "...").
std::expected<void, std::string> RevokeApiKey(const std::filesystem::path& path,
                                              std::string_view id_or_prefix);

// Returns metadata and masked prefixes for all keys in `path`; never returns
// full secrets.
std::expected<std::vector<ApiKeySummary>, std::string> ListApiKeys(
    const std::filesystem::path& path);

}  // namespace llmp::config

#endif  // LLMP_CONFIG_API_KEYS_H_
