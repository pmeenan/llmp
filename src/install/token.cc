// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "install/token.h"

#include <sys/stat.h>

#include <cctype>
#include <cstdlib>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace llmp::install {
namespace {

std::string_view Trim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front())) != 0) {
    s.remove_prefix(1);
  }
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back())) != 0) {
    s.remove_suffix(1);
  }
  return s;
}

bool IsSafeToken(std::string_view tok) {
  for (const char ch : tok) {
    const auto c = static_cast<unsigned char>(ch);
    if (c == '\r' || c == '\n' || c == '\0') return false;
  }
  return true;
}

std::string CheckModeWarning(const std::filesystem::path& path) {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) {
    return {};
  }
  if ((st.st_mode & 0077) != 0) {
    return std::format("warning: credential file '{}' has mode {:04o} (looser than 0600)",
                       path.string(), static_cast<unsigned>(st.st_mode & 0777));
  }
  return {};
}

std::expected<std::optional<std::string>, std::string> ReadTokenFile(
    const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return std::unexpected(std::format("cannot open HF token file '{}'", path.string()));
  }
  std::string line;
  while (std::getline(in, line)) {
    std::string_view trimmed = Trim(line);
    if (trimmed.empty() || trimmed.front() == '#') {
      continue;
    }
    if (!IsSafeToken(trimmed)) {
      return std::unexpected("HF token file contains invalid control characters");
    }
    return std::string(trimmed);
  }
  return std::nullopt;
}

std::optional<std::string> ReadDotenvToken(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    return std::nullopt;
  }
  std::string line;
  while (std::getline(in, line)) {
    std::string_view trimmed = Trim(line);
    if (trimmed.empty() || trimmed.front() == '#') {
      continue;
    }
    if (trimmed.starts_with("export ")) {
      trimmed = Trim(trimmed.substr(7));
    }
    if (!trimmed.starts_with("HF_TOKEN=")) {
      continue;
    }
    std::string_view value = Trim(trimmed.substr(9));
    if (value.size() >= 2 && ((value.front() == '"' && value.back() == '"') ||
                              (value.front() == '\'' && value.back() == '\''))) {
      value = value.substr(1, value.size() - 2);
    }
    if (!value.empty()) {
      return std::string(value);
    }
  }
  return std::nullopt;
}

}  // namespace

std::expected<TokenLoadResult, std::string> LoadHfToken(
    const std::optional<std::filesystem::path>& token_file,
    const std::optional<std::filesystem::path>& dotenv_path) {
  TokenLoadResult result;
  if (token_file) {
    result.warning = CheckModeWarning(*token_file);
    auto tok = ReadTokenFile(*token_file);
    if (!tok) {
      return std::unexpected(tok.error());
    }
    result.token = std::move(*tok);
    return result;
  }
  if (const char* env = std::getenv("HF_TOKEN"); env != nullptr && env[0] != '\0') {
    const std::string_view trimmed = Trim(env);
    if (!IsSafeToken(trimmed)) {
      return std::unexpected("HF_TOKEN environment variable contains invalid control characters");
    }
    if (!trimmed.empty()) {
      result.token = std::string(trimmed);
    }
    return result;
  }
  if (dotenv_path) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(*dotenv_path, ec) && !ec) {
      result.warning = CheckModeWarning(*dotenv_path);
      result.token = ReadDotenvToken(*dotenv_path);
      if (result.token) {
        return result;
      }
    }
  }
  // Fallback to XDG default token path written by `llmp auth hf set`.
  std::optional<std::filesystem::path> xdg_token_path;
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && xdg[0] != '\0') {
    xdg_token_path = std::filesystem::path(xdg) / "llmp" / "hf_token";
  } else if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    xdg_token_path = std::filesystem::path(home) / ".config" / "llmp" / "hf_token";
  }
  if (xdg_token_path) {
    struct stat st{};
    if (::lstat(xdg_token_path->c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
      if ((st.st_mode & 0077) != 0) {
        result.warning = CheckModeWarning(*xdg_token_path);
        return result;
      }
      auto tok = ReadTokenFile(*xdg_token_path);
      if (!tok) {
        return std::unexpected(tok.error());
      }
      result.token = std::move(*tok);
    }
  }
  return result;
}

std::string RedactToken(std::string_view text, std::string_view token) {
  if (token.empty() || text.find(token) == std::string_view::npos) {
    return std::string(text);
  }
  std::string out;
  out.reserve(text.size());
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t hit = text.find(token, pos);
    if (hit == std::string_view::npos) {
      out.append(text.substr(pos));
      break;
    }
    out.append(text.substr(pos, hit - pos));
    out.append("<token>");
    pos = hit + token.size();
  }
  return out;
}

}  // namespace llmp::install
