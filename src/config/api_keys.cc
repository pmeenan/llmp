// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "config/api_keys.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "base/report.h"
#include "config/node_config.h"

namespace llmp::config {

std::string_view ToString(KeyRole role) {
  switch (role) {
    case KeyRole::kInference:
      return "inference";
    case KeyRole::kAdmin:
      return "admin";
  }
  return "inference";
}

std::optional<KeyRole> KeyRoleOf(std::string_view text) {
  if (text == "inference") {
    return KeyRole::kInference;
  }
  if (text == "admin") {
    return KeyRole::kAdmin;
  }
  return std::nullopt;
}

bool RoleSatisfies(KeyRole granted, KeyRole required) {
  if (granted == KeyRole::kAdmin) {
    return true;
  }
  return required == KeyRole::kInference;
}

std::string MaskApiKeyPrefix(std::string_view secret) {
  if (secret.starts_with("llmp_inf_") || secret.starts_with("llmp_adm_")) {
    constexpr std::size_t kVisible = 13;  // e.g. "llmp_adm_ab12"
    if (secret.size() > kVisible) {
      return std::string(secret.substr(0, kVisible)) + "...";
    }
    return std::string(secret.substr(0, 9)) + "...";
  }
  if (secret.size() > 8) {
    return std::string(secret.substr(0, 4)) + "...";
  }
  return "****";
}

namespace {

namespace fs = std::filesystem;

constexpr std::size_t kMaxKeyFileBytes = std::size_t{256} * 1024;
constexpr std::size_t kSecretRandomBytes = 32;  // 256 bits
constexpr std::size_t kIdRandomBytes = 4;       // 8 hex chars
constexpr std::size_t kMinRevokePrefixLen = 8;

std::string ErrnoMsg(int err) { return std::strerror(err); }  // NOLINT(concurrency-mt-unsafe)

std::string_view Trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
    s.remove_suffix(1);
  }
  return s;
}

bool IsValidKeyId(std::string_view id) {
  return !id.empty() && id.size() <= 64 && std::ranges::all_of(id, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.';
  });
}

bool HasWhitespace(std::string_view s) {
  return std::ranges::any_of(s, [](char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  });
}

std::expected<void, std::string> ReadRandomBytes(std::span<std::uint8_t> out) {
  const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open /dev/urandom: {}", ErrnoMsg(errno)));
  }
  std::size_t filled = 0;
  while (filled < out.size()) {
    const ssize_t n = ::read(fd, out.data() + filled, out.size() - filled);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("cannot read /dev/urandom: {}", ErrnoMsg(err)));
    }
    if (n == 0) {
      (void)::close(fd);
      return std::unexpected("unexpected EOF reading /dev/urandom");
    }
    filled += static_cast<std::size_t>(n);
  }
  (void)::close(fd);
  return {};
}

std::string Base64UrlEncode(std::span<const std::uint8_t> bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  std::string out;
  out.reserve((bytes.size() * 4 + 2) / 3);
  std::size_t i = 0;
  while (i + 2 < bytes.size()) {
    const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16) |
                            (static_cast<std::uint32_t>(bytes[i + 1]) << 8) |
                            static_cast<std::uint32_t>(bytes[i + 2]);
    out.push_back(kAlphabet[(v >> 18) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 6) & 0x3FU]);
    out.push_back(kAlphabet[v & 0x3FU]);
    i += 3;
  }
  if (i < bytes.size()) {
    std::uint32_t v = static_cast<std::uint32_t>(bytes[i]) << 16;
    if (i + 1 < bytes.size()) {
      v |= static_cast<std::uint32_t>(bytes[i + 1]) << 8;
    }
    out.push_back(kAlphabet[(v >> 18) & 0x3FU]);
    out.push_back(kAlphabet[(v >> 12) & 0x3FU]);
    if (i + 1 < bytes.size()) {
      out.push_back(kAlphabet[(v >> 6) & 0x3FU]);
    }
  }
  return out;
}

std::string HexEncode(std::span<const std::uint8_t> bytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (const std::uint8_t b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0FU]);
    out.push_back(kHex[b & 0x0FU]);
  }
  return out;
}

std::expected<std::optional<ApiKeyEntry>, std::string> ParseKeyLine(std::string_view raw_line,
                                                                    std::size_t line_no) {
  const std::string_view trimmed = Trim(raw_line);
  if (trimmed.empty() || trimmed.starts_with('#')) {
    return std::optional<ApiKeyEntry>{std::nullopt};
  }

  std::string_view body = trimmed;
  std::string_view label;
  for (std::size_t i = 0; i < trimmed.size(); ++i) {
    if (trimmed[i] == '#' && i > 0 && (trimmed[i - 1] == ' ' || trimmed[i - 1] == '\t')) {
      body = Trim(trimmed.substr(0, i));
      label = Trim(trimmed.substr(i + 1));
      break;
    }
  }
  if (body.empty()) {
    return std::optional<ApiKeyEntry>{std::nullopt};
  }

  ApiKeyEntry entry;
  entry.label = std::string(label);

  const std::size_t c1 = body.find(':');
  if (c1 == std::string_view::npos) {
    entry.role = KeyRole::kInference;
    entry.secret = std::string(body);
  } else {
    const std::string_view p1 = body.substr(0, c1);
    const std::string_view rest = body.substr(c1 + 1);
    const std::size_t c2 = rest.find(':');
    if (c2 != std::string_view::npos) {
      const std::string_view role_str = rest.substr(0, c2);
      const std::string_view secret = rest.substr(c2 + 1);
      const auto role = KeyRoleOf(role_str);
      if (!role) {
        return std::unexpected(
            std::format("line {}: unknown API key role '{}'", line_no, role_str));
      }
      if (!IsValidKeyId(p1)) {
        return std::unexpected(std::format("line {}: invalid API key id '{}'", line_no, p1));
      }
      entry.id = std::string(p1);
      entry.role = *role;
      entry.secret = std::string(secret);
    } else if (const auto role = KeyRoleOf(p1)) {
      entry.role = *role;
      entry.secret = std::string(rest);
    } else {
      // Legacy plain key that happens to contain ':'.
      entry.role = KeyRole::kInference;
      entry.secret = std::string(body);
    }
  }

  if (entry.secret.empty() || entry.secret.size() > kMaxApiKeyBytes ||
      HasWhitespace(entry.secret) || base::Printable(entry.secret) != entry.secret) {
    return std::unexpected(std::format("line {}: invalid API key secret", line_no));
  }
  return std::optional<ApiKeyEntry>{std::move(entry)};
}

std::expected<std::string, std::string> ReadKeyFile(const fs::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOCTTY);
  if (fd < 0) {
    return std::unexpected(std::format("cannot open {}: {}", path.string(), ErrnoMsg(errno)));
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    (void)::close(fd);
    return std::unexpected(std::format("cannot stat {}: {}", path.string(), ErrnoMsg(err)));
  }
  if (!S_ISREG(st.st_mode)) {
    (void)::close(fd);
    return std::unexpected(std::format("{} is not a regular file", path.string()));
  }
  if (st.st_size < 0 || static_cast<std::size_t>(st.st_size) > kMaxKeyFileBytes) {
    (void)::close(fd);
    return std::unexpected(
        std::format("{} exceeds maximum API key file size ({} bytes)", path.string(),
                    kMaxKeyFileBytes));
  }
  std::string content(static_cast<std::size_t>(st.st_size), '\0');
  std::size_t total = 0;
  while (total < content.size()) {
    const ssize_t n = ::read(fd, content.data() + total, content.size() - total);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("cannot read {}: {}", path.string(), ErrnoMsg(err)));
    }
    if (n == 0) {
      break;
    }
    total += static_cast<std::size_t>(n);
  }
  (void)::close(fd);
  content.resize(total);
  return content;
}

std::vector<std::string> SplitLines(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t nl = text.find('\n', start);
    if (nl == std::string_view::npos) {
      lines.emplace_back(text.substr(start));
      break;
    }
    lines.emplace_back(text.substr(start, nl - start));
    start = nl + 1;
  }
  return lines;
}

std::expected<void, std::string> WriteKeyFileAtomic(const fs::path& path,
                                                    std::string_view contents) {
  std::error_code ec;
  const fs::path normalized = fs::absolute(path, ec).lexically_normal();
  if (ec) {
    return std::unexpected(std::format("cannot normalize path {}: {}", path.string(), ec.message()));
  }
  const fs::path parent = normalized.parent_path();
  if (!parent.empty()) {
    fs::create_directories(parent, ec);
    if (ec) {
      return std::unexpected(
          std::format("cannot create directory {}: {}", parent.string(), ec.message()));
    }
  }
  mode_t mode = 0600;
  struct stat st{};
  if (::stat(normalized.c_str(), &st) == 0) {
    mode = static_cast<mode_t>(st.st_mode & 0777);
  } else if (errno != ENOENT) {
    return std::unexpected(
        std::format("cannot stat {}: {}", normalized.string(), ErrnoMsg(errno)));
  }

  fs::path tmp;
  int fd = -1;
  for (int attempt = 0; attempt < 16; ++attempt) {
    std::array<std::uint8_t, 16> rand_bytes{};
    if (auto ok = ReadRandomBytes(rand_bytes); !ok) {
      return std::unexpected(ok.error());
    }
    tmp = std::format("{}.tmp.{}", normalized.string(), HexEncode(rand_bytes));
    fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode);
    if (fd >= 0) {
      break;
    }
    if (errno != EEXIST) {
      return std::unexpected(
          std::format("cannot create temp file {}: {}", tmp.string(), ErrnoMsg(errno)));
    }
  }
  if (fd < 0) {
    return std::unexpected(
        std::format("cannot create unique temp file next to {}", normalized.string()));
  }
  const auto cleanup_fail = [&](std::string msg) -> std::expected<void, std::string> {
    (void)::close(fd);
    (void)::unlink(tmp.c_str());
    return std::unexpected(std::move(msg));
  };
  if (::fchmod(fd, mode) != 0) {
    return cleanup_fail(
        std::format("cannot set mode on {}: {}", tmp.string(), ErrnoMsg(errno)));
  }
  std::size_t written = 0;
  while (written < contents.size()) {
    const ssize_t n = ::write(fd, contents.data() + written, contents.size() - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return cleanup_fail(std::format("cannot write {}: {}", tmp.string(), ErrnoMsg(errno)));
    }
    written += static_cast<std::size_t>(n);
  }
  int sync_rc = 0;
  while ((sync_rc = ::fsync(fd)) != 0 && errno == EINTR) {
  }
  if (sync_rc != 0) {
    return cleanup_fail(std::format("cannot sync {}: {}", tmp.string(), ErrnoMsg(errno)));
  }
  if (::close(fd) != 0) {
    const int err = errno;
    (void)::unlink(tmp.c_str());
    return std::unexpected(std::format("cannot close {}: {}", tmp.string(), ErrnoMsg(err)));
  }
  if (::rename(tmp.c_str(), normalized.c_str()) != 0) {
    const int err = errno;
    (void)::unlink(tmp.c_str());
    return std::unexpected(std::format("cannot rename {} to {}: {}", tmp.string(),
                                       normalized.string(), ErrnoMsg(err)));
  }
  if (!parent.empty()) {
    const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
      while (::fsync(dfd) != 0 && errno == EINTR) {
      }
      (void)::close(dfd);
    }
  }
  return {};
}

bool MatchesRevokeQuery(const ApiKeyEntry& entry, std::string_view query) {
  if (!entry.id.empty() && entry.id == query) {
    return true;
  }
  if (query.ends_with("...")) {
    const std::string_view stem = query.substr(0, query.size() - 3);
    return !stem.empty() && entry.secret.starts_with(stem);
  }
  if (query.size() >= kMinRevokePrefixLen) {
    return entry.secret.starts_with(query);
  }
  return false;
}

}  // namespace

std::expected<std::vector<ApiKeyEntry>, std::string> LoadApiKeyEntries(const fs::path& path) {
  auto content = ReadKeyFile(path);
  if (!content) {
    return std::unexpected(content.error());
  }
  const auto lines = SplitLines(*content);
  std::vector<ApiKeyEntry> entries;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    auto parsed = ParseKeyLine(lines[i], i + 1);
    if (!parsed) {
      return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
    }
    if (*parsed) {
      if (entries.size() >= kMaxApiKeys) {
        return std::unexpected(
            std::format("{} exceeds maximum of {} API keys", path.string(), kMaxApiKeys));
      }
      entries.push_back(std::move(**parsed));
    }
  }
  return entries;
}

std::optional<KeyRole> MatchApiKey(std::span<const ApiKeyEntry> entries,
                                   std::string_view presented_token) {
  if (presented_token.empty()) {
    return std::nullopt;
  }
  volatile std::uint8_t matched_inf = 0;
  volatile std::uint8_t matched_adm = 0;
  for (const ApiKeyEntry& entry : entries) {
    volatile std::size_t diff = entry.secret.size() ^ presented_token.size();
    const std::size_t max_len = std::max(entry.secret.size(), presented_token.size());
    for (std::size_t i = 0; i < max_len; ++i) {
      const auto a =
          i < entry.secret.size() ? static_cast<unsigned char>(entry.secret[i]) : 0U;
      const auto b =
          i < presented_token.size() ? static_cast<unsigned char>(presented_token[i]) : 0U;
      diff = diff | static_cast<std::size_t>(a ^ b);
    }
    const std::uint8_t eq = (diff == 0U) ? 1U : 0U;
    if (entry.role == KeyRole::kAdmin) {
      matched_adm = static_cast<std::uint8_t>(matched_adm | eq);
    } else {
      matched_inf = static_cast<std::uint8_t>(matched_inf | eq);
    }
  }
  if (matched_adm != 0U) {
    return KeyRole::kAdmin;
  }
  if (matched_inf != 0U) {
    return KeyRole::kInference;
  }
  return std::nullopt;
}

std::expected<CreatedApiKey, std::string> CreateApiKey(const fs::path& path, KeyRole role,
                                                       std::string_view label) {
  if (base::Printable(label) != label || label.find('\n') != std::string_view::npos ||
      label.find('\r') != std::string_view::npos) {
    return std::unexpected("API key label must not contain control characters");
  }
  const std::string_view clean_label = Trim(label);

  std::string existing_text;
  std::vector<ApiKeyEntry> existing_entries;
  struct stat st{};
  if (::stat(path.c_str(), &st) == 0) {
    auto text = ReadKeyFile(path);
    if (!text) {
      return std::unexpected(text.error());
    }
    existing_text = std::move(*text);
    const auto lines = SplitLines(existing_text);
    for (std::size_t i = 0; i < lines.size(); ++i) {
      auto parsed = ParseKeyLine(lines[i], i + 1);
      if (!parsed) {
        return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
      }
      if (*parsed) {
        existing_entries.push_back(std::move(**parsed));
      }
    }
    if (existing_entries.size() >= kMaxApiKeys) {
      return std::unexpected(
          std::format("{} already contains the maximum of {} API keys", path.string(), kMaxApiKeys));
    }
  } else if (errno != ENOENT) {
    return std::unexpected(std::format("cannot stat {}: {}", path.string(), ErrnoMsg(errno)));
  }

  std::array<std::uint8_t, kSecretRandomBytes> secret_bytes{};
  if (auto ok = ReadRandomBytes(secret_bytes); !ok) {
    return std::unexpected(ok.error());
  }
  const std::string secret =
      std::format("{}{}", role == KeyRole::kAdmin ? "llmp_adm_" : "llmp_inf_",
                  Base64UrlEncode(secret_bytes));

  std::string id;
  for (int attempt = 0; attempt < 16; ++attempt) {
    std::array<std::uint8_t, kIdRandomBytes> id_bytes{};
    if (auto ok = ReadRandomBytes(id_bytes); !ok) {
      return std::unexpected(ok.error());
    }
    std::string candidate = std::format("key_{}", HexEncode(id_bytes));
    const bool taken = std::ranges::any_of(existing_entries, [&](const ApiKeyEntry& e) {
      return e.id == candidate;
    });
    if (!taken) {
      id = std::move(candidate);
      break;
    }
  }
  if (id.empty()) {
    return std::unexpected("failed to generate a unique API key ID");
  }

  std::string updated = existing_text;
  if (!updated.empty() && updated.back() != '\n') {
    updated.push_back('\n');
  }
  if (clean_label.empty()) {
    updated += std::format("{}:{}:{}\n", id, ToString(role), secret);
  } else {
    updated += std::format("{}:{}:{} # {}\n", id, ToString(role), secret, clean_label);
  }
  if (updated.size() > kMaxKeyFileBytes) {
    return std::unexpected(std::format("{} would exceed maximum API key file size ({} bytes)",
                                       path.string(), kMaxKeyFileBytes));
  }
  if (auto written = WriteKeyFileAtomic(path, updated); !written) {
    return std::unexpected(written.error());
  }

  return CreatedApiKey{
      .id = id,
      .role = role,
      .label = std::string(clean_label),
      .prefix = MaskApiKeyPrefix(secret),
      .secret = secret,
  };
}

std::expected<void, std::string> RevokeApiKey(const fs::path& path,
                                              std::string_view id_or_prefix) {
  if (id_or_prefix.empty()) {
    return std::unexpected("API key ID or prefix must not be empty");
  }
  auto content = ReadKeyFile(path);
  if (!content) {
    return std::unexpected(content.error());
  }
  const auto lines = SplitLines(*content);
  std::vector<std::size_t> matches;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    auto parsed = ParseKeyLine(lines[i], i + 1);
    if (!parsed) {
      return std::unexpected(std::format("{}: {}", path.string(), parsed.error()));
    }
    if (*parsed && MatchesRevokeQuery(**parsed, id_or_prefix)) {
      matches.push_back(i);
    }
  }
  if (matches.empty()) {
    return std::unexpected(std::format("no API key matching '{}'", id_or_prefix));
  }
  if (matches.size() > 1) {
    return std::unexpected(
        std::format("ambiguous API key selector '{}': matches {} keys", id_or_prefix,
                    matches.size()));
  }
  const std::size_t drop = matches.front();
  std::string updated;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i == drop) {
      continue;
    }
    updated += lines[i];
    updated.push_back('\n');
  }
  return WriteKeyFileAtomic(path, updated);
}

std::expected<std::vector<ApiKeySummary>, std::string> ListApiKeys(const fs::path& path) {
  auto entries = LoadApiKeyEntries(path);
  if (!entries) {
    return std::unexpected(entries.error());
  }
  std::vector<ApiKeySummary> summaries;
  summaries.reserve(entries->size());
  for (const ApiKeyEntry& entry : *entries) {
    summaries.push_back({
        .id = entry.id,
        .role = entry.role,
        .label = entry.label,
        .prefix = MaskApiKeyPrefix(entry.secret),
    });
  }
  return summaries;
}

}  // namespace llmp::config
