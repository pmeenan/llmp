// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "config/config_edit.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <toml++/toml.hpp>
#include <utility>
#include <vector>

namespace llmp::config {
namespace {

namespace fs = std::filesystem;

std::string ErrnoMsg(int err) { return std::strerror(err); }  // NOLINT(concurrency-mt-unsafe)

std::string JoinDiagnostics(const std::vector<Diagnostic>& diagnostics) {
  std::string out;
  for (std::size_t i = 0; i < diagnostics.size(); ++i) {
    if (i != 0) {
      out += '\n';
    }
    out += FormatDiagnostic(diagnostics[i]);
  }
  return out;
}

std::expected<std::string, std::string> ReadRegularFile(const fs::path& path,
                                                        std::size_t limit = kDocumentLimit) {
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
  const std::size_t initial = std::min(static_cast<std::size_t>(std::max<off_t>(st.st_size, 0)), limit);
  std::string text(initial + 1, '\0');
  std::size_t size = 0;
  while (size < text.size()) {
    const ssize_t got = ::read(fd, text.data() + size, text.size() - size);
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      const int err = errno;
      (void)::close(fd);
      return std::unexpected(std::format("cannot read {}: {}", path.string(), ErrnoMsg(err)));
    }
    if (got == 0) {
      break;
    }
    size += static_cast<std::size_t>(got);
    if (size == text.size() && size <= limit) {
      text.resize(std::min(text.size() * 2, limit + 1));
    }
  }
  (void)::close(fd);
  if (size > limit) {
    return std::unexpected(
        std::format("{} exceeds the {}-byte configuration limit", path.string(), limit));
  }
  text.resize(size);
  return text;
}

std::expected<void, std::string> FsyncDir(const fs::path& dir) {
  const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dfd < 0) {
    return std::unexpected(
        std::format("cannot open directory {} for sync: {}", dir.string(), ErrnoMsg(errno)));
  }
  int rc = 0;
  while ((rc = ::fsync(dfd)) != 0 && errno == EINTR) {
  }
  const int err = errno;
  (void)::close(dfd);
  if (rc != 0) {
    return std::unexpected(
        std::format("cannot sync directory {}: {}", dir.string(), ErrnoMsg(err)));
  }
  return {};
}

std::expected<std::string, std::string> RandomHexSuffix() {
  std::uint8_t bytes[16]{};
  const int rfd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
  if (rfd < 0) {
    return std::unexpected(std::format("cannot open /dev/urandom: {}", ErrnoMsg(errno)));
  }
  std::size_t filled = 0;
  while (filled < sizeof(bytes)) {
    const ssize_t n = ::read(rfd, bytes + filled, sizeof(bytes) - filled);
    if (n < 0) {
      if (errno == EINTR) continue;
      const int err = errno;
      (void)::close(rfd);
      return std::unexpected(std::format("cannot read /dev/urandom: {}", ErrnoMsg(err)));
    }
    if (n == 0) {
      (void)::close(rfd);
      return std::unexpected("unexpected EOF reading /dev/urandom");
    }
    filled += static_cast<std::size_t>(n);
  }
  (void)::close(rfd);
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(sizeof(bytes) * 2);
  for (const std::uint8_t b : bytes) {
    out.push_back(kHex[(b >> 4) & 0x0FU]);
    out.push_back(kHex[b & 0x0FU]);
  }
  return out;
}

bool TableHasClientApiKeys(const toml::table& root) {
  const auto* client = root.get_as<toml::table>("client");
  return client != nullptr && client->contains("api_keys");
}

std::expected<void, std::string> WriteFileAtomic(const fs::path& path, std::string_view contents,
                                                 mode_t default_mode = 0644) {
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

  mode_t mode = default_mode;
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
    auto suffix = RandomHexSuffix();
    if (!suffix) {
      return std::unexpected(suffix.error());
    }
    tmp = std::format("{}.tmp.{}", normalized.string(), *suffix);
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
      return cleanup_fail(
          std::format("cannot write {}: {}", tmp.string(), ErrnoMsg(errno)));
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
    if (auto synced = FsyncDir(parent); !synced) {
      return std::unexpected(synced.error());
    }
  }
  return {};
}

std::expected<std::vector<std::string>, std::string> ParseDottedKey(std::string_view key) {
  if (key.empty()) {
    return std::unexpected("configuration key must not be empty");
  }
  std::vector<std::string> parts;
  std::size_t pos = 0;
  while (pos < key.size()) {
    if (key[pos] == '"' || key[pos] == '\'') {
      const char quote = key[pos++];
      std::string part;
      bool closed = false;
      while (pos < key.size()) {
        const char c = key[pos++];
        if (quote == '"' && c == '\\' && pos < key.size()) {
          const char esc = key[pos++];
          switch (esc) {
            case '"':
            case '\\':
              part.push_back(esc);
              break;
            case 'n':
              part.push_back('\n');
              break;
            case 'r':
              part.push_back('\r');
              break;
            case 't':
              part.push_back('\t');
              break;
            default:
              return std::unexpected(std::format("unsupported escape '\\{}' in key {}", esc, key));
          }
        } else if (c == quote) {
          closed = true;
          break;
        } else {
          part.push_back(c);
        }
      }
      if (!closed || part.empty()) {
        return std::unexpected(std::format("invalid quoted key segment in {}", key));
      }
      parts.push_back(std::move(part));
    } else {
      const std::size_t dot = key.find('.', pos);
      const std::string_view seg =
          dot == std::string_view::npos ? key.substr(pos) : key.substr(pos, dot - pos);
      if (seg.empty()) {
        return std::unexpected(std::format("empty key segment in {}", key));
      }
      if (seg.find('"') != std::string_view::npos || seg.find('\'') != std::string_view::npos) {
        return std::unexpected(std::format("unexpected quote in key segment {}", seg));
      }
      parts.emplace_back(seg);
      pos = dot == std::string_view::npos ? key.size() : dot;
    }
    if (pos < key.size()) {
      if (key[pos] != '.') {
        return std::unexpected(std::format("expected '.' in key {}", key));
      }
      ++pos;
      if (pos == key.size()) {
        return std::unexpected(std::format("trailing '.' in key {}", key));
      }
    }
  }
  return parts;
}

bool IsBareTomlKey(std::string_view key) {
  return !key.empty() && std::ranges::all_of(key, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
  });
}

std::string EscapeQuotedString(std::string_view s, bool for_json) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (const char c : s) {
    const auto b = static_cast<unsigned char>(c);
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (b < 0x20 || (!for_json && b == 0x7F)) {
          out += std::format("\\u{:04x}", b);
        } else {
          out.push_back(c);
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

std::string FormatTomlKey(std::string_view key) {
  return IsBareTomlKey(key) ? std::string(key) : EscapeQuotedString(key, false);
}

std::string FormatTomlHeader(const std::vector<std::string>& path) {
  std::string out;
  for (std::size_t i = 0; i < path.size(); ++i) {
    if (i != 0) {
      out.push_back('.');
    }
    out += FormatTomlKey(path[i]);
  }
  return out;
}

std::string FormatFloat(double v, bool for_json) {
  if (!std::isfinite(v)) {
    if (for_json) {
      return "null";
    }
    if (std::isnan(v)) return "nan";
    return v < 0 ? "-inf" : "inf";
  }
  char buf[64]{};
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  if (ec != std::errc{}) {
    return std::format("{}", v);
  }
  std::string s(buf, ptr);
  if (!for_json && s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

bool IsArrayOfTables(const toml::array& arr) {
  if (arr.empty()) {
    return false;
  }
  return std::ranges::all_of(arr, [](const toml::node& item) {
    const auto* tbl = item.as_table();
    return tbl != nullptr && !tbl->is_inline();
  });
}

bool IsTableSection(const toml::node& node) {
  return node.is_table();
}

std::string SerializeTomlNode(const toml::node& node);

std::string SerializeTomlInlineTable(const toml::table& tbl) {
  if (tbl.empty()) {
    return "{}";
  }
  std::vector<std::string> keys;
  keys.reserve(tbl.size());
  for (const auto& [k, v] : tbl) {
    (void)v;
    keys.emplace_back(k.str());
  }
  std::ranges::sort(keys);
  std::string out = "{ ";
  for (std::size_t i = 0; i < keys.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += FormatTomlKey(keys[i]);
    out += " = ";
    out += SerializeTomlNode(*tbl.get(keys[i]));
  }
  out += " }";
  return out;
}

std::string SerializeTomlNode(const toml::node& node) {
  switch (node.type()) {
    case toml::node_type::string:
      return EscapeQuotedString(node.as_string()->get(), false);
    case toml::node_type::integer:
      return std::to_string(node.as_integer()->get());
    case toml::node_type::floating_point:
      return FormatFloat(node.as_floating_point()->get(), false);
    case toml::node_type::boolean:
      return node.as_boolean()->get() ? "true" : "false";
    case toml::node_type::array: {
      const auto& arr = *node.as_array();
      std::string out = "[";
      for (std::size_t i = 0; i < arr.size(); ++i) {
        if (i != 0) {
          out += ", ";
        }
        out += SerializeTomlNode(arr[i]);
      }
      out.push_back(']');
      return out;
    }
    case toml::node_type::table:
      return SerializeTomlInlineTable(*node.as_table());
    case toml::node_type::date: {
      const auto d = node.as_date()->get();
      return std::format("{:04d}-{:02d}-{:02d}", d.year, d.month, d.day);
    }
    case toml::node_type::time: {
      const auto t = node.as_time()->get();
      return std::format("{:02d}:{:02d}:{:02d}", t.hour, t.minute, t.second);
    }
    case toml::node_type::date_time: {
      const auto dt = node.as_date_time()->get();
      return std::format("{:04d}-{:02d}-{:02d}T{:02d}:{:02d}:{:02d}Z", dt.date.year, dt.date.month,
                         dt.date.day, dt.time.hour, dt.time.minute, dt.time.second);
    }
    case toml::node_type::none:
      break;
  }
  return "\"\"";
}

void EmitTomlTable(const toml::table& table, std::vector<std::string>& prefix, std::string& out) {
  std::vector<std::string> scalars;
  std::vector<std::string> subtables;
  std::vector<std::string> table_arrays;
  for (const auto& [k, v] : table) {
    std::string key(k.str());
    if (IsTableSection(v)) {
      subtables.push_back(std::move(key));
    } else if (const auto* arr = v.as_array(); arr != nullptr && IsArrayOfTables(*arr)) {
      table_arrays.push_back(std::move(key));
    } else {
      scalars.push_back(std::move(key));
    }
  }
  std::ranges::sort(scalars);
  if (prefix.empty()) {
    const auto it = std::ranges::find(scalars, "schema_version");
    if (it != scalars.end()) {
      scalars.erase(it);
      scalars.insert(scalars.begin(), "schema_version");
    }
  }
  std::ranges::sort(subtables);
  std::ranges::sort(table_arrays);

  if (!prefix.empty() && (!scalars.empty() || (subtables.empty() && table_arrays.empty()))) {
    if (!out.empty() && out.back() != '\n') {
      out.push_back('\n');
    }
    if (!out.empty()) {
      out.push_back('\n');
    }
    out += std::format("[{}]\n", FormatTomlHeader(prefix));
  }

  for (const std::string& key : scalars) {
    out += std::format("{} = {}\n", FormatTomlKey(key), SerializeTomlNode(*table.get(key)));
  }

  for (const std::string& key : table_arrays) {
    prefix.push_back(key);
    const auto& arr = *table.get(key)->as_array();
    for (const toml::node& item : arr) {
      if (!out.empty()) {
        out.push_back('\n');
      }
      out += std::format("[[{}]]\n", FormatTomlHeader(prefix));
      const auto& sub = *item.as_table();
      std::vector<std::string> sub_keys;
      sub_keys.reserve(sub.size());
      for (const auto& [sk, sv] : sub) {
        (void)sv;
        sub_keys.emplace_back(sk.str());
      }
      std::ranges::sort(sub_keys);
      for (const std::string& sk : sub_keys) {
        out += std::format("{} = {}\n", FormatTomlKey(sk), SerializeTomlNode(*sub.get(sk)));
      }
    }
    prefix.pop_back();
  }

  for (const std::string& key : subtables) {
    prefix.push_back(key);
    EmitTomlTable(*table.get(key)->as_table(), prefix, out);
    prefix.pop_back();
  }
}

std::string SerializeTomlDocument(const toml::table& table) {
  std::string out;
  std::vector<std::string> prefix;
  EmitTomlTable(table, prefix, out);
  return out;
}

void EmitJsonNode(const toml::node& node, int indent, std::string& out) {
  const auto pad = [&out](int n) { out.append(static_cast<std::size_t>(n) * 2, ' '); };
  switch (node.type()) {
    case toml::node_type::string:
      out += EscapeQuotedString(node.as_string()->get(), true);
      return;
    case toml::node_type::integer:
      out += std::to_string(node.as_integer()->get());
      return;
    case toml::node_type::floating_point:
      out += FormatFloat(node.as_floating_point()->get(), true);
      return;
    case toml::node_type::boolean:
      out += node.as_boolean()->get() ? "true" : "false";
      return;
    case toml::node_type::array: {
      const auto& arr = *node.as_array();
      if (arr.empty()) {
        out += "[]";
        return;
      }
      out += "[\n";
      for (std::size_t i = 0; i < arr.size(); ++i) {
        pad(indent + 1);
        EmitJsonNode(arr[i], indent + 1, out);
        if (i + 1 < arr.size()) {
          out.push_back(',');
        }
        out.push_back('\n');
      }
      pad(indent);
      out.push_back(']');
      return;
    }
    case toml::node_type::table: {
      const auto& tbl = *node.as_table();
      if (tbl.empty()) {
        out += "{}";
        return;
      }
      std::vector<std::string> keys;
      keys.reserve(tbl.size());
      for (const auto& [k, v] : tbl) {
        (void)v;
        keys.emplace_back(k.str());
      }
      std::ranges::sort(keys);
      out += "{\n";
      for (std::size_t i = 0; i < keys.size(); ++i) {
        pad(indent + 1);
        out += EscapeQuotedString(keys[i], true);
        out += ": ";
        EmitJsonNode(*tbl.get(keys[i]), indent + 1, out);
        if (i + 1 < keys.size()) {
          out.push_back(',');
        }
        out.push_back('\n');
      }
      pad(indent);
      out.push_back('}');
      return;
    }
    case toml::node_type::date:
    case toml::node_type::time:
    case toml::node_type::date_time:
      out += EscapeQuotedString(SerializeTomlNode(node), true);
      return;
    case toml::node_type::none:
      out += "null";
      return;
  }
}

std::string SerializeJsonDocument(const toml::node& node) {
  std::string out;
  EmitJsonNode(node, 0, out);
  out.push_back('\n');
  return out;
}

void RedactApiKeys(toml::table& root) {
  toml::table* client = root.get_as<toml::table>("client");
  if (client == nullptr) {
    return;
  }
  toml::array* keys = client->get_as<toml::array>("api_keys");
  if (keys == nullptr) {
    return;
  }
  toml::array redacted;
  redacted.reserve(keys->size());
  for (std::size_t i = 0; i < keys->size(); ++i) {
    redacted.push_back(std::string(kRedactedValue));
  }
  client->insert_or_assign("api_keys", std::move(redacted));
}

void MergeTables(toml::table& dst, const toml::table& src) {
  for (const auto& [k, v] : src) {
    const std::string_view key = k.str();
    if (key == "schema_version" && dst.contains("schema_version")) {
      continue;
    }
    if (const auto* src_tbl = v.as_table()) {
      if (auto* dst_tbl = dst.get_as<toml::table>(key)) {
        MergeTables(*dst_tbl, *src_tbl);
      } else {
        dst.insert_or_assign(key, toml::table(*src_tbl));
      }
    } else if (const auto* src_arr = v.as_array()) {
      dst.insert_or_assign(key, toml::array(*src_arr));
    } else if (const auto* s = v.as_string()) {
      dst.insert_or_assign(key, s->get());
    } else if (const auto* i = v.as_integer()) {
      dst.insert_or_assign(key, i->get());
    } else if (const auto* f = v.as_floating_point()) {
      dst.insert_or_assign(key, f->get());
    } else if (const auto* b = v.as_boolean()) {
      dst.insert_or_assign(key, b->get());
    } else if (const auto* d = v.as_date()) {
      dst.insert_or_assign(key, d->get());
    } else if (const auto* t = v.as_time()) {
      dst.insert_or_assign(key, t->get());
    } else if (const auto* dt = v.as_date_time()) {
      dst.insert_or_assign(key, dt->get());
    }
  }
}

bool AssignNodeFromParsed(toml::table& target, std::string_view key, const toml::node& value) {
  if (const auto* s = value.as_string()) {
    target.insert_or_assign(key, s->get());
  } else if (const auto* i = value.as_integer()) {
    target.insert_or_assign(key, i->get());
  } else if (const auto* f = value.as_floating_point()) {
    target.insert_or_assign(key, f->get());
  } else if (const auto* b = value.as_boolean()) {
    target.insert_or_assign(key, b->get());
  } else if (const auto* a = value.as_array()) {
    target.insert_or_assign(key, toml::array(*a));
  } else if (const auto* t = value.as_table()) {
    target.insert_or_assign(key, toml::table(*t));
  } else if (const auto* d = value.as_date()) {
    target.insert_or_assign(key, d->get());
  } else if (const auto* tm = value.as_time()) {
    target.insert_or_assign(key, tm->get());
  } else if (const auto* dt = value.as_date_time()) {
    target.insert_or_assign(key, dt->get());
  } else {
    return false;
  }
  return true;
}

bool ParseStrictInt64(std::string_view raw, std::int64_t& out) {
  if (raw.empty()) {
    return false;
  }
  std::string_view digits = raw;
  if (digits.front() == '-') {
    digits.remove_prefix(1);
  }
  if (digits.empty()) {
    return false;
  }
  if (digits.size() > 1 && digits.front() == '0') {
    return false;
  }
  if (!std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; })) {
    return false;
  }
  std::int64_t v = 0;
  const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), v);
  if (ec != std::errc{} || ptr != raw.data() + raw.size()) {
    return false;
  }
  out = v;
  return true;
}

std::expected<void, std::string> ApplyRawValue(toml::table& target, std::string_view key,
                                               std::string_view raw) {
  if (raw == "true") {
    target.insert_or_assign(key, true);
    return {};
  }
  if (raw == "false") {
    target.insert_or_assign(key, false);
    return {};
  }
  if (raw.empty()) {
    target.insert_or_assign(key, std::string());
    return {};
  }
  const bool looks_structured =
      (raw.size() >= 2 && raw.front() == '[' && raw.back() == ']') ||
      (raw.size() >= 2 && raw.front() == '{' && raw.back() == '}') ||
      (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') ||
      (raw.size() >= 2 && raw.front() == '\'' && raw.back() == '\'');
  if (looks_structured) {
    const std::string snippet = std::format("v = {}", raw);
    toml::parse_result parsed = toml::parse(snippet);
    if (!parsed) {
      return std::unexpected(
          std::format("invalid value '{}': {}", raw, parsed.error().description()));
    }
    const toml::node* node = parsed.table().get("v");
    if (node == nullptr || !AssignNodeFromParsed(target, key, *node)) {
      return std::unexpected(std::format("unsupported value '{}'", raw));
    }
    return {};
  }
  std::int64_t int_val = 0;
  if (ParseStrictInt64(raw, int_val)) {
    target.insert_or_assign(key, int_val);
    return {};
  }
  if (raw.find('.') != std::string_view::npos || raw.find('e') != std::string_view::npos ||
      raw.find('E') != std::string_view::npos) {
    const std::string snippet = std::format("v = {}", raw);
    toml::parse_result parsed = toml::parse(snippet);
    if (parsed) {
      if (const auto* f = parsed.table().get_as<double>("v")) {
        target.insert_or_assign(key, f->get());
        return {};
      }
    }
  }
  target.insert_or_assign(key, std::string(raw));
  return {};
}

struct ConfigFamily {
  fs::path main_file;
  fs::path dropin_dir;
  fs::path target;
};

std::expected<ConfigFamily, std::string> ResolveFamily(const fs::path& path) {
  std::error_code ec;
  const fs::path normalized = fs::absolute(path, ec).lexically_normal();
  if (ec || normalized.extension() != ".toml" || normalized.filename() == ".toml") {
    return std::unexpected(
        std::format("configuration path '{}' must end in .toml", path.string()));
  }
  ConfigFamily fam;
  fam.target = normalized;
  const fs::path parent = normalized.parent_path();
  if (parent.extension() == ".d" && parent.filename() != ".d") {
    fam.dropin_dir = parent;
    fam.main_file = parent.parent_path() / (parent.stem().string() + ".toml");
  } else {
    fam.main_file = normalized;
    fam.dropin_dir = normalized;
    fam.dropin_dir.replace_extension(".d");
  }
  return fam;
}

std::expected<std::vector<std::string>, std::string> ListDropInNames(const fs::path& dir) {
  std::vector<std::string> names;
  struct stat st{};
  if (::stat(dir.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      return names;
    }
    return std::unexpected(std::format("cannot stat {}: {}", dir.string(), ErrnoMsg(errno)));
  }
  if (!S_ISDIR(st.st_mode)) {
    return std::unexpected(std::format("{} is not a directory", dir.string()));
  }
  DIR* stream = ::opendir(dir.c_str());
  if (stream == nullptr) {
    return std::unexpected(std::format("cannot open {}: {}", dir.string(), ErrnoMsg(errno)));
  }
  errno = 0;
  while (const dirent* entry = ::readdir(stream)) {  // NOLINT(concurrency-mt-unsafe)
    const std::string name = entry->d_name;
    if (!name.starts_with('.') && name.size() > 5 && name.ends_with(".toml")) {
      names.push_back(name);
    }
  }
  const int err = errno;
  (void)::closedir(stream);
  if (err != 0) {
    return std::unexpected(std::format("cannot list {}: {}", dir.string(), ErrnoMsg(err)));
  }
  std::ranges::sort(names);
  return names;
}

std::expected<std::vector<SourceText>, std::string> GatherSources(
    const ConfigFamily& fam, std::optional<std::string> target_override) {
  std::vector<SourceText> sources;
  const bool override_main = target_override.has_value() && fam.target == fam.main_file;
  if (override_main) {
    sources.push_back({.name = fam.main_file.string(), .text = *target_override});
  } else {
    struct stat st{};
    if (::stat(fam.main_file.c_str(), &st) == 0) {
      auto text = ReadRegularFile(fam.main_file);
      if (!text) {
        return std::unexpected(text.error());
      }
      sources.push_back({.name = fam.main_file.string(), .text = std::move(*text)});
    } else if (errno != ENOENT) {
      return std::unexpected(
          std::format("cannot stat {}: {}", fam.main_file.string(), ErrnoMsg(errno)));
    }
  }

  auto names = ListDropInNames(fam.dropin_dir);
  if (!names) {
    return std::unexpected(names.error());
  }
  const bool override_dropin = target_override.has_value() && fam.target != fam.main_file;
  if (override_dropin) {
    const std::string target_name = fam.target.filename().string();
    if (!std::ranges::contains(*names, target_name)) {
      names->push_back(target_name);
      std::ranges::sort(*names);
    }
  }
  for (const std::string& name : *names) {
    const fs::path full = fam.dropin_dir / name;
    if (override_dropin && full == fam.target) {
      sources.push_back({.name = full.string(), .text = *target_override});
      continue;
    }
    auto text = ReadRegularFile(full);
    if (!text) {
      return std::unexpected(text.error());
    }
    sources.push_back({.name = full.string(), .text = std::move(*text)});
  }
  return sources;
}

std::expected<toml::table, std::string> LoadMergedEffectiveTable(const fs::path& path,
                                                                 const fs::path& anchor) {
  auto fam = ResolveFamily(path);
  if (!fam) {
    return std::unexpected(fam.error());
  }
  auto sources = GatherSources(*fam, std::nullopt);
  if (!sources) {
    return std::unexpected(sources.error());
  }
  auto validated = ParseNodeConfig(*sources, anchor);
  if (!validated) {
    return std::unexpected(JoinDiagnostics(validated.error()));
  }
  toml::table merged;
  merged.insert_or_assign("schema_version", static_cast<std::int64_t>(kSchemaVersion));
  for (const SourceText& src : *sources) {
    toml::parse_result parsed = toml::parse(std::string_view(src.text), std::string_view(src.name));
    if (!parsed) {
      return std::unexpected(
          std::format("{}: {}", src.name, parsed.error().description()));
    }
    MergeTables(merged, parsed.table());
  }
  return merged;
}

std::expected<toml::table, std::string> LoadSingleTableOrDefault(const fs::path& path) {
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      toml::table empty;
      empty.insert_or_assign("schema_version", static_cast<std::int64_t>(kSchemaVersion));
      return empty;
    }
    return std::unexpected(std::format("cannot stat {}: {}", path.string(), ErrnoMsg(errno)));
  }
  auto text = ReadRegularFile(path);
  if (!text) {
    return std::unexpected(text.error());
  }
  toml::parse_result parsed = toml::parse(std::string_view(*text), path.string());
  if (!parsed) {
    return std::unexpected(
        std::format("{}:{}:{}: {}", path.string(), parsed.error().source().begin.line,
                    parsed.error().source().begin.column, parsed.error().description()));
  }
  toml::table tbl = std::move(parsed).table();
  if (!tbl.contains("schema_version")) {
    tbl.insert_or_assign("schema_version", static_cast<std::int64_t>(kSchemaVersion));
  }
  return tbl;
}

bool RemoveRecursive(toml::table& tbl, const std::vector<std::string>& parts, std::size_t depth) {
  if (depth + 1 == parts.size()) {
    return tbl.erase(parts[depth]) > 0;
  }
  toml::table* child = tbl.get_as<toml::table>(parts[depth]);
  if (child == nullptr) {
    return false;
  }
  const bool removed = RemoveRecursive(*child, parts, depth + 1);
  if (removed && child->empty()) {
    tbl.erase(parts[depth]);
  }
  return removed;
}

std::optional<std::size_t> ParseIndex(std::string_view s) {
  if (s.empty() || !std::ranges::all_of(s, [](char c) { return c >= '0' && c <= '9'; })) {
    return std::nullopt;
  }
  std::size_t idx = 0;
  const auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), idx);
  if (ec != std::errc{} || ptr != s.data() + s.size()) {
    return std::nullopt;
  }
  return idx;
}

}  // namespace

std::expected<std::string, std::string> GetConfigValue(const fs::path& path,
                                                       std::string_view dotted_key, bool as_json,
                                                       const fs::path& anchor) {
  auto parts = ParseDottedKey(dotted_key);
  if (!parts) {
    return std::unexpected(parts.error());
  }
  auto merged = LoadMergedEffectiveTable(path, anchor);
  if (!merged) {
    return std::unexpected(merged.error());
  }
  RedactApiKeys(*merged);

  const toml::node* current = &(*merged);
  for (const std::string& part : *parts) {
    if (const auto* tbl = current->as_table()) {
      current = tbl->get(part);
      if (current == nullptr) {
        return std::unexpected(std::format("key not set: {}", dotted_key));
      }
    } else if (const auto* arr = current->as_array()) {
      const auto idx = ParseIndex(part);
      if (!idx || *idx >= arr->size()) {
        return std::unexpected(std::format("key not set: {}", dotted_key));
      }
      current = arr->get(*idx);
    } else {
      return std::unexpected(std::format("key not set: {}", dotted_key));
    }
  }
  if (as_json) {
    return SerializeJsonDocument(*current);
  }
  return SerializeTomlNode(*current);
}

std::expected<void, std::string> SetConfigValue(const fs::path& path, std::string_view dotted_key,
                                                std::string_view raw_value,
                                                const fs::path& anchor) {
  auto fam = ResolveFamily(path);
  if (!fam) {
    return std::unexpected(fam.error());
  }
  auto parts = ParseDottedKey(dotted_key);
  if (!parts) {
    return std::unexpected(parts.error());
  }
  auto table = LoadSingleTableOrDefault(fam->target);
  if (!table) {
    return std::unexpected(table.error());
  }

  toml::table* cursor = &(*table);
  for (std::size_t i = 0; i + 1 < parts->size(); ++i) {
    const std::string& seg = (*parts)[i];
    if (toml::node* existing = cursor->get(seg)) {
      toml::table* sub = existing->as_table();
      if (sub == nullptr) {
        return std::unexpected(
            std::format("cannot set {}: parent key {} is not a table", dotted_key, seg));
      }
      cursor = sub;
    } else {
      toml::table created;
      auto [it, inserted] = cursor->insert_or_assign(seg, std::move(created));
      (void)inserted;
      cursor = it->second.as_table();
    }
  }
  if (auto applied = ApplyRawValue(*cursor, parts->back(), raw_value); !applied) {
    return std::unexpected(applied.error());
  }

  const std::string proposed = SerializeTomlDocument(*table);
  auto sources = GatherSources(*fam, proposed);
  if (!sources) {
    return std::unexpected(sources.error());
  }
  auto validated = ParseNodeConfig(*sources, anchor);
  if (!validated) {
    return std::unexpected(JoinDiagnostics(validated.error()));
  }
  const mode_t default_mode = TableHasClientApiKeys(*table) ? 0600 : 0644;
  return WriteFileAtomic(fam->target, proposed, default_mode);
}

std::expected<void, std::string> UnsetConfigValue(const fs::path& path, std::string_view dotted_key,
                                                  const fs::path& anchor) {
  auto fam = ResolveFamily(path);
  if (!fam) {
    return std::unexpected(fam.error());
  }
  auto parts = ParseDottedKey(dotted_key);
  if (!parts) {
    return std::unexpected(parts.error());
  }
  if (parts->size() == 1 && (*parts)[0] == "schema_version") {
    return std::unexpected("cannot unset schema_version");
  }
  struct stat st{};
  if (::stat(fam->target.c_str(), &st) != 0) {
    if (errno == ENOENT) {
      return std::unexpected(std::format("key not set: {}", dotted_key));
    }
    return std::unexpected(
        std::format("cannot stat {}: {}", fam->target.string(), ErrnoMsg(errno)));
  }
  auto table = LoadSingleTableOrDefault(fam->target);
  if (!table) {
    return std::unexpected(table.error());
  }
  if (!RemoveRecursive(*table, *parts, 0)) {
    return std::unexpected(std::format("key not set: {}", dotted_key));
  }

  const std::string proposed = SerializeTomlDocument(*table);
  auto sources = GatherSources(*fam, proposed);
  if (!sources) {
    return std::unexpected(sources.error());
  }
  auto validated = ParseNodeConfig(*sources, anchor);
  if (!validated) {
    return std::unexpected(JoinDiagnostics(validated.error()));
  }
  const mode_t default_mode = TableHasClientApiKeys(*table) ? 0600 : 0644;
  return WriteFileAtomic(fam->target, proposed, default_mode);
}

std::expected<void, std::string> ResetConfig(const fs::path& path, std::string_view default_toml,
                                             const fs::path& anchor) {
  auto fam = ResolveFamily(path);
  if (!fam) {
    return std::unexpected(fam.error());
  }
  const std::string text(default_toml.empty() ? kMinimalDefaultConfig : default_toml);
  auto sources = GatherSources(*fam, text);
  if (!sources) {
    return std::unexpected(sources.error());
  }
  auto validated = ParseNodeConfig(*sources, anchor);
  if (!validated) {
    return std::unexpected(JoinDiagnostics(validated.error()));
  }
  mode_t default_mode = 0644;
  if (toml::parse_result parsed = toml::parse(std::string_view(text), fam->target.string());
      parsed && TableHasClientApiKeys(parsed.table())) {
    default_mode = 0600;
  }
  return WriteFileAtomic(fam->target, text, default_mode);
}

std::expected<std::string, std::string> FormatConfigShow(const fs::path& path, bool as_json,
                                                         const fs::path& anchor) {
  auto merged = LoadMergedEffectiveTable(path, anchor);
  if (!merged) {
    return std::unexpected(merged.error());
  }
  RedactApiKeys(*merged);
  if (as_json) {
    return SerializeJsonDocument(*merged);
  }
  return SerializeTomlDocument(*merged);
}

}  // namespace llmp::config
