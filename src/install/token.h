// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Hugging Face token loading and redaction (D-063, D-114).
// Tokens are read from a configured credential file ([hub] token_file),
// HF_TOKEN in the environment, or an ignored .env file. They are NEVER
// printed, logged, written to the archive, or passed on argv.

#ifndef LLMP_INSTALL_TOKEN_H_
#define LLMP_INSTALL_TOKEN_H_

#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace llmp::install {

struct TokenLoadResult {
  std::optional<std::string> token;
  std::string warning;  // non-empty if credential file mode is looser than 0600
};

// Loads the HF token from `token_file` (if set), else `HF_TOKEN` env var,
// else `dotenv_path` (if set and present). Emits a warning (without the token)
// if a credential file has group or world permission bits set.
std::expected<TokenLoadResult, std::string> LoadHfToken(
    const std::optional<std::filesystem::path>& token_file,
    const std::optional<std::filesystem::path>& dotenv_path = std::nullopt);

// Replaces every occurrence of `token` in `text` with `<token>`.
std::string RedactToken(std::string_view text, std::string_view token);

}  // namespace llmp::install

#endif  // LLMP_INSTALL_TOKEN_H_
