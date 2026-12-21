// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/management.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/json.h"
#include "cli/catalog.h"
#include "cli/cli.h"
#include "config/node_config.h"
#include "platform/files.h"
#include "platform/sockets.h"

namespace llmp::cli {
namespace {

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

bool IsHexLower64(std::string_view s) {
  if (s.size() != 64) return false;
  return std::ranges::all_of(
      s, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

std::string FormatBytesShort(std::uint64_t bytes) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  constexpr double kMib = 1024.0 * 1024.0;
  if (bytes >= (std::uint64_t{1} << 30U)) {
    return std::format("{:.2f} GiB", static_cast<double>(bytes) / kGib);
  }
  if (bytes >= (std::uint64_t{1} << 20U)) {
    return std::format("{:.1f} MiB", static_cast<double>(bytes) / kMib);
  }
  if (bytes >= 1024) {
    return std::format("{:.1f} KiB", static_cast<double>(bytes) / 1024.0);
  }
  return std::format("{} B", bytes);
}

std::uint64_t PathSizeBytes(const std::filesystem::path& p) {
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(p, ec);
  if (ec) return 0;
  if (std::filesystem::is_regular_file(st)) {
    return std::filesystem::file_size(p, ec);
  }
  if (!std::filesystem::is_directory(st)) {
    return 0;
  }
  std::uint64_t total = 0;
  for (std::filesystem::recursive_directory_iterator it(
           p, std::filesystem::directory_options::skip_permission_denied, ec);
       it != std::filesystem::recursive_directory_iterator() && !ec; it.increment(ec)) {
    const auto est = std::filesystem::symlink_status(it->path(), ec);
    if (!ec && std::filesystem::is_regular_file(est)) {
      total += std::filesystem::file_size(it->path(), ec);
    }
  }
  return total;
}

struct Endpoint {
  std::string host = "127.0.0.1";
  std::uint16_t port = 8115;
};

std::expected<Endpoint, std::string> ParseEndpoint(std::string_view url) {
  if (url.starts_with("https://")) {
    return std::unexpected("https:// is not supported by the raw HTTP management client; use "
                           "http://127.0.0.1:<port>");
  }
  if (url.starts_with("http://")) {
    url.remove_prefix(7);
  }
  if (const std::size_t slash = url.find('/'); slash != std::string_view::npos) {
    url = url.substr(0, slash);
  }
  Endpoint ep;
  if (url.starts_with('[')) {
    const std::size_t rb = url.find(']');
    if (rb == std::string_view::npos) return std::unexpected("invalid bracketed IPv6 endpoint");
    ep.host = std::string(url.substr(1, rb - 1));
    if (rb + 1 < url.size() && url[rb + 1] == ':') {
      const std::string_view pstr = url.substr(rb + 2);
      unsigned long p = 0;
      for (char c : pstr) {
        if (c < '0' || c > '9') return std::unexpected("invalid port");
        p = p * 10 + static_cast<unsigned long>(c - '0');
        if (p > 65535) return std::unexpected("port out of range");
      }
      if (p == 0) return std::unexpected("port must be 1-65535");
      ep.port = static_cast<std::uint16_t>(p);
    }
    return ep;
  }
  const std::size_t colon = url.find(':');
  if (colon == std::string_view::npos) {
    ep.host = std::string(url);
    return ep;
  }
  ep.host = std::string(url.substr(0, colon));
  const std::string_view pstr = url.substr(colon + 1);
  if (pstr.empty()) return std::unexpected("empty port");
  unsigned long p = 0;
  for (char c : pstr) {
    if (c < '0' || c > '9') return std::unexpected("invalid port");
    p = p * 10 + static_cast<unsigned long>(c - '0');
    if (p > 65535) return std::unexpected("port out of range");
  }
  if (p == 0) return std::unexpected("port must be 1-65535");
  ep.port = static_cast<std::uint16_t>(p);
  return ep;
}

std::expected<ManagementHttpResponse, std::string> CallManagementApi(const Endpoint& ep,
                                                                     std::string_view method,
                                                                     std::string_view path,
                                                                     std::string_view body = {}) {
  const std::string connect_ip = ep.host == "localhost" ? "127.0.0.1" : ep.host;
  const bool is_v6 = connect_ip.find(':') != std::string::npos;
  const int fd = ::socket(is_v6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return std::unexpected(std::format("socket() failed: {}", std::strerror(errno)));
  }
  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) ::close(fd);
    }
  } guard{fd};

  if (is_v6) {
    sockaddr_in6 addr{};
    addr.sin6_family = AF_INET6;
    addr.sin6_port = htons(ep.port);
    if (::inet_pton(AF_INET6, connect_ip.c_str(), &addr.sin6_addr) != 1) {
      return std::unexpected(std::format("invalid IPv6 address '{}'", connect_ip));
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      return std::unexpected(std::format("cannot connect to API [{}]:{}: {}", connect_ip, ep.port,
                                         std::strerror(errno)));
    }
  } else {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(ep.port);
    if (::inet_pton(AF_INET, connect_ip.c_str(), &addr.sin_addr) != 1) {
      return std::unexpected(std::format("invalid IPv4 address '{}'", connect_ip));
    }
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
      return std::unexpected(
          std::format("cannot connect to API {}:{}: {}", connect_ip, ep.port, std::strerror(errno)));
    }
  }

  const std::string host_hdr =
      is_v6 ? std::format("[{}]:{}", ep.host, ep.port) : std::format("{}:{}", ep.host, ep.port);
  std::string req =
      std::format("{} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n", method, path, host_hdr);
  if (const char* api_key = std::getenv("LLMP_API_KEY"); api_key != nullptr && api_key[0] != '\0') {
    req += std::format("Authorization: Bearer {}\r\n", api_key);
  }
  if (method == "POST" || method == "DELETE" || method == "PUT" || method == "PATCH") {
    req += "Content-Type: application/json\r\n";
    req += std::format("Content-Length: {}\r\n", body.size());
  }
  req += "\r\n";
  req.append(body);

  std::size_t off = 0;
  while (off < req.size()) {
    const ssize_t n = platform::SendNoSignal(fd, req.data() + off, req.size() - off, true);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return std::unexpected(std::format("send() failed: {}", std::strerror(errno)));
    }
    off += static_cast<std::size_t>(n);
  }

  std::string raw;
  std::array<char, 4096> buf{};
  while (true) {
    const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return std::unexpected(std::format("recv() failed: {}", std::strerror(errno)));
    }
    if (n == 0) break;
    raw.append(buf.data(), static_cast<std::size_t>(n));
  }

  const std::size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    return std::unexpected("malformed HTTP response from API");
  }
  const std::string_view head(raw.data(), sep);
  const std::size_t sp1 = head.find(' ');
  if (sp1 == std::string_view::npos || sp1 + 4 > head.size()) {
    return std::unexpected("malformed HTTP status line from API");
  }
  int status = 0;
  for (std::size_t i = 0; i < 3; ++i) {
    const char c = head[sp1 + 1 + i];
    if (c < '0' || c > '9') return std::unexpected("invalid HTTP status code");
    status = status * 10 + (c - '0');
  }
  return ManagementHttpResponse{.status = status, .body = raw.substr(sep + 4)};
}

std::expected<Endpoint, std::string> ExtractEndpoint(std::span<const std::string_view> args,
                                                     std::vector<std::string_view>& positional) {
  std::string url = "http://127.0.0.1:8115";
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    url = env;
  }
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        return std::unexpected("--management-url requires a URL");
      }
      url = std::string(args[++i]);
    } else {
      positional.push_back(args[i]);
    }
  }
  return ParseEndpoint(url);
}

std::string DefaultClientUrl() {
  if (const char* env = std::getenv("LLMP_URL"); env != nullptr && env[0] != '\0') {
    return env;
  }
  config::LoadOptions opts;
  opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
  opts.main_file_optional = true;
  if (auto cfg = config::LoadNodeConfig(opts)) {
    return std::format("http://127.0.0.1:{}", cfg->client.port);
  }
  return std::format("http://127.0.0.1:{}", config::kDefaultClientPort);
}

std::optional<config::NodeConfig> TryLoadConfig(
    const std::optional<std::filesystem::path>& config_file) {
  config::LoadOptions opts;
  if (config_file) {
    opts.main_file = *config_file;
    opts.main_file_optional = false;
  } else {
    opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    opts.main_file_optional = true;
  }
  auto cfg = config::LoadNodeConfig(opts);
  if (!cfg) return std::nullopt;
  return std::move(*cfg);
}

int EmitApiResult(const std::expected<ManagementHttpResponse, std::string>& res,
                  std::string_view cmd, std::FILE* out, std::FILE* err) {
  if (!res) {
    WriteText(err, std::format("llmp {}: {}\n", cmd, res.error()));
    return kExitFailure;
  }
  if (res->status >= 200 && res->status < 300) {
    WriteText(out, res->body);
    return kExitOk;
  }
  WriteText(err, std::format("llmp {}: HTTP {}: {}", cmd, res->status, res->body));
  return kExitFailure;
}

std::string FormatPsTable(std::string_view json_body) {
  auto doc = base::json::Parse(json_body);
  if (!doc || !doc->root().is_object()) {
    return std::string(json_body);
  }
  const auto& root = doc->root();
  std::string out;
  if (const auto mem = root.find("memory"); mem && mem->is_object()) {
    std::string line = "Memory:";
    if (const auto u = mem->find("used_bytes"); u && u->uint64()) {
      line += std::format(" used {}", FormatBytesShort(*u->uint64()));
    }
    if (const auto t = mem->find("budget_bytes"); t && t->uint64()) {
      line += std::format(" / budget {}", FormatBytesShort(*t->uint64()));
    } else if (const auto t2 = mem->find("total_bytes"); t2 && t2->uint64()) {
      line += std::format(" / total {}", FormatBytesShort(*t2->uint64()));
    }
    if (const auto s = mem->find("spill_bytes"); s && s->uint64()) {
      line += std::format(" | spill {}", FormatBytesShort(*s->uint64()));
    }
    out += line + "\n";
  } else {
    std::uint64_t spill_b = 0;
    if (const auto s = root.find("spill_bytes"); s && s->uint64()) {
      spill_b = *s->uint64();
      out += std::format("Spill: {}\n", FormatBytesShort(spill_b));
    }
  }

  const auto models = root.find("models");
  if (!models || !models->is_array()) {
    out += std::string(json_body);
    if (!out.ends_with('\n')) out.push_back('\n');
    return out;
  }

  out += std::format("{:<28} {:<12} {:>10} {:>7} {:>10} {}\n", "MODEL", "STATE", "VRAM/RAM",
                     "SLOTS", "LAST SWAP", "SPILL");
  out += std::string(80, '-') + "\n";
  for (std::size_t i = 0; i < models->size(); ++i) {
    const auto m = models->at(i);
    if (!m.is_object()) continue;
    std::string name = "-";
    if (const auto n = m.find("name"); n && n->is_string()) {
      name = std::string(n->string());
    } else if (const auto id = m.find("id"); id && id->is_string()) {
      name = std::string(id->string());
    }
    std::string state = "unknown";
    if (const auto st = m.find("state"); st && st->is_string()) {
      state = std::string(st->string());
    } else if (const auto res = m.find("resident"); res && res->is_bool()) {
      state = res->boolean() ? "resident" : "paged-out";
    }
    std::string bytes = "-";
    if (const auto b = m.find("resident_bytes"); b && b->uint64()) {
      bytes = FormatBytesShort(*b->uint64());
    } else if (const auto b2 = m.find("vram_bytes"); b2 && b2->uint64()) {
      bytes = FormatBytesShort(*b2->uint64());
    }
    std::string slots = "-";
    if (const auto sl = m.find("active_slots"); sl && sl->uint64()) {
      slots = std::to_string(*sl->uint64());
    }
    std::string swap = "-";
    if (const auto sw = m.find("last_swap_ms"); sw && sw->float64()) {
      swap = std::format("{:.0f} ms", *sw->float64());
    }
    std::string spill = "-";
    if (const auto sp = m.find("spill_bytes"); sp && sp->uint64()) {
      spill = FormatBytesShort(*sp->uint64());
    }
    out += std::format("{:<28} {:<12} {:>10} {:>7} {:>10} {}\n", name, state, bytes, slots, swap,
                       spill);
  }
  return out;
}

void CollectHexLower64Strings(const base::json::Value& val, std::set<std::string>& out) {
  if (val.is_string()) {
    const std::string_view s = val.string();
    if (IsHexLower64(s)) {
      out.emplace(s);
    }
    return;
  }
  if (val.is_array()) {
    for (std::size_t i = 0; i < val.size(); ++i) {
      CollectHexLower64Strings(val.at(i), out);
    }
  } else if (val.is_object()) {
    for (std::size_t i = 0; i < val.size(); ++i) {
      CollectHexLower64Strings(val.member(i), out);
    }
  }
}

bool IsProtectedStoreEntry(std::string_view name) {
  return name == "native-import.lock" || name.starts_with("replace-backup-");
}

struct ModelMeta {
  std::string format = "unknown";
  std::string repo;
  std::string huggingface_url;
  std::string modality_tag = "chat";
  std::vector<std::string> modalities;
  std::vector<std::string> supported_parameters;
};

ModelMeta InspectModelMeta(const std::filesystem::path& store_dir, std::string_view artifact_id,
                           std::string_view model_name) {
  ModelMeta meta;
  if (!store_dir.empty() && !artifact_id.empty()) {
    const std::filesystem::path spec_path = store_dir / artifact_id / "spec.json";
    if (auto spec_text = platform::ReadSmallFile(spec_path, 1024 * 1024)) {
      if (auto doc = base::json::Parse(*spec_text); doc && doc->root().is_object()) {
        const auto& root = doc->root();
        if (const auto f = root.find("format"); f && f->is_string()) {
          meta.format = std::string(f->string());
        } else if (const auto a = root.find("architecture"); a && a->is_string()) {
          meta.format = std::string(a->string());
        }
        if (const auto u = root.find("huggingface_url"); u && u->is_string()) {
          meta.huggingface_url = std::string(u->string());
        }
        if (const auto r = root.find("repo"); r && r->is_string()) {
          meta.repo = std::string(r->string());
        } else if (const auto s = root.find("source"); s && s->is_string()) {
          const std::string_view sv = s->string();
          if (sv.find('/') != std::string_view::npos && !sv.starts_with('/')) {
            meta.repo = std::string(sv);
          }
        } else if (const auto src = root.find("source"); src && src->is_object()) {
          if (const auto sr = src->find("repo"); sr && sr->is_string()) {
            meta.repo = std::string(sr->string());
          }
        }
        if (const auto m = root.find("modality"); m && m->is_string()) {
          meta.modality_tag = std::string(m->string());
        } else if (const auto ms = root.find("modalities"); ms && ms->is_array()) {
          for (std::size_t i = 0; i < ms->size(); ++i) {
            if (ms->at(i).is_string()) {
              meta.modalities.emplace_back(ms->at(i).string());
            }
          }
        }
      }
    }
  }
  std::optional<CatalogEntry> cat;
  if (!meta.repo.empty()) {
    cat = FindCatalogByRepo(meta.repo);
  }
  if (!cat && !model_name.empty()) {
    cat = ResolveCatalogShortName(model_name);
  }
  if (cat) {
    if (meta.repo.empty()) meta.repo = std::string(cat->repo);
    if (meta.modality_tag == "chat" && !cat->modality.empty()) {
      meta.modality_tag = std::string(cat->modality);
    }
    if (meta.format == "unknown" && !cat->format.empty()) {
      meta.format = std::string(cat->format);
    }
  }
  if (meta.huggingface_url.empty() && !meta.repo.empty()) {
    meta.huggingface_url = HuggingFaceUrl(meta.repo);
  }
  if (meta.modalities.empty()) {
    for (std::string_view mod : CatalogModalities(meta.modality_tag)) {
      meta.modalities.emplace_back(mod);
    }
  }
  for (std::string_view param : CatalogSupportedParameters(meta.modality_tag)) {
    meta.supported_parameters.emplace_back(param);
  }
  return meta;
}

void AppendStringArrayJson(const std::vector<std::string>& items, std::string& out) {
  out.push_back('[');
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out.push_back(',');
    base::json::AppendQuoted(items[i], out);
  }
  out.push_back(']');
}

}  // namespace

std::expected<ManagementHttpResponse, std::string> PostManagementJson(std::string_view base_url,
                                                                      std::string_view path,
                                                                      std::string_view json_body) {
  auto ep = ParseEndpoint(base_url);
  if (!ep) return std::unexpected(ep.error());
  return CallManagementApi(*ep, "POST", path, json_body);
}

int Health(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp health: {}\n", ep.error()));
    return kExitUsage;
  }
  if (!pos.empty()) {
    WriteText(err, std::format("llmp health: unexpected argument '{}'\n", pos.front()));
    return kExitUsage;
  }
  return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/health"), "health", out, err);
}

int Models(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp models: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.empty()) {
    return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/models"), "models", out, err);
  }
  if (pos.size() == 1) {
    return EmitApiResult(CallManagementApi(*ep, "GET", std::format("/llmp/v1/models/{}", pos[0])),
                         "models", out, err);
  }
  WriteText(err, "Usage: llmp models [ARTIFACT_ID] [--management-url URL]\n");
  return kExitUsage;
}

int Ls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool as_json = false;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> store_override;
  std::string mgmt_url = "http://127.0.0.1:8115";
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    mgmt_url = env;
  }

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--json") {
      as_json = true;
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp ls: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp ls: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp ls: --management-url requires a URL\n");
        return kExitUsage;
      }
      mgmt_url = std::string(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out,
                       "Usage: llmp ls [--json] [--config FILE] [--store DIR] [--management-url "
                       "URL]\n")
                 ? kExitOk
                 : kExitFailure;
    } else {
      WriteText(err, std::format("llmp ls: unknown argument '{}'\n", arg));
      return kExitUsage;
    }
  }

  // Prefer live management API when --store was not explicitly forced.
  if (!store_override) {
    if (auto ep = ParseEndpoint(mgmt_url)) {
      if (auto res = CallManagementApi(*ep, "GET", "/llmp/v1/models");
          res && res->status >= 200 && res->status < 300) {
        if (as_json) {
          return WriteText(out, res->body) ? kExitOk : kExitFailure;
        }
        return WriteText(out, res->body) ? kExitOk : kExitFailure;
      }
    }
  }

  // Offline inventory from config + store directory.
  const auto cfg = TryLoadConfig(config_file);
  const std::filesystem::path store_dir =
      store_override.value_or(cfg ? cfg->storage.installed : std::filesystem::path());

  struct Row {
    std::string id;
    std::string name;
    bool enabled = true;
    bool is_default = false;
    std::uint64_t bytes = 0;
  };
  std::vector<Row> rows;
  std::set<std::string> seen_ids;

  if (cfg) {
    for (const auto& m : cfg->models) {
      const std::string id = m.artifact.value_or(m.composition.value_or(""));
      if (!id.empty()) seen_ids.insert(id);
      std::uint64_t bytes = 0;
      if (!store_dir.empty() && !id.empty()) {
        bytes = PathSizeBytes(store_dir / id);
      }
      rows.push_back({.id = id,
                      .name = m.name,
                      .enabled = m.enabled,
                      .is_default = (cfg->client.default_model == m.name),
                      .bytes = bytes});
    }
  }

  std::error_code ec;
  if (!store_dir.empty() && std::filesystem::is_directory(store_dir, ec) && !ec) {
    for (const auto& entry : std::filesystem::directory_iterator(store_dir, ec)) {
      if (ec) break;
      const std::string id = entry.path().filename().string();
      if (!IsHexLower64(id) || seen_ids.contains(id)) continue;
      if (!entry.is_directory(ec) || ec) continue;
      rows.push_back({.id = id,
                      .name = "",
                      .enabled = false,
                      .is_default = false,
                      .bytes = PathSizeBytes(entry.path())});
    }
  }

  if (as_json) {
    std::string j = "{\"source\":\"offline\",\"models\":[";
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (i > 0) j.push_back(',');
      const auto& r = rows[i];
      const ModelMeta meta = InspectModelMeta(store_dir, r.id, r.name);
      j.append("{\"name\":");
      base::json::AppendQuoted(r.name, j);
      j.append(",\"id\":");
      base::json::AppendQuoted(r.id, j);
      bool imported = false;
      if (!store_dir.empty() && !r.id.empty()) {
        std::error_code dir_ec;
        imported = std::filesystem::is_directory(store_dir / r.id, dir_ec) && !dir_ec;
      }
      j.append(std::format(",\"enabled\":{},\"active\":{},\"imported\":{},\"default\":{},\"bytes\":{}",
                           r.enabled ? "true" : "false", r.enabled ? "true" : "false",
                           imported ? "true" : "false",
                           r.is_default ? "true" : "false", r.bytes));
      j.append(",\"huggingface_url\":");
      base::json::AppendQuoted(meta.huggingface_url, j);
      j.append(",\"modalities\":");
      AppendStringArrayJson(meta.modalities, j);
      j.append(",\"supported_parameters\":");
      AppendStringArrayJson(meta.supported_parameters, j);
      j.push_back('}');
    }
    j.append("]}\n");
    return WriteText(out, j) ? kExitOk : kExitFailure;
  }
  if (rows.empty()) {
    return WriteText(out, "no models installed or configured\n") ? kExitOk : kExitFailure;
  }
  std::string text = std::format("{:<24} {:<16} {:<8} {:<10} {}\n", "NAME", "ID", "ENABLED", "SIZE",
                                 "DEFAULT");
  text += std::string(70, '-') + "\n";
  for (const auto& r : rows) {
    const std::string short_id = r.id.size() > 12 ? r.id.substr(0, 12) : r.id;
    text += std::format("{:<24} {:<16} {:<8} {:<10} {}\n", r.name.empty() ? "-" : r.name, short_id,
                        r.enabled ? "yes" : "no", FormatBytesShort(r.bytes),
                        r.is_default ? "*" : "");
  }
  return WriteText(out, text) ? kExitOk : kExitFailure;
}

int Info(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool as_json = false;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::string_view> target;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--json") {
      as_json = true;
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp info: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp info: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out, "Usage: llmp info <MODEL> [--json] [--config FILE] [--store DIR]\n")
                 ? kExitOk
                 : kExitFailure;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp info: unknown option '{}'\n", arg));
      return kExitUsage;
    } else if (!target) {
      target = arg;
    } else {
      WriteText(err, std::format("llmp info: unexpected argument '{}'\n", arg));
      return kExitUsage;
    }
  }
  if (!target) {
    WriteText(err, "Usage: llmp info <MODEL> [--json] [--config FILE] [--store DIR]\n");
    return kExitUsage;
  }

  const auto cfg = TryLoadConfig(config_file);
  const std::filesystem::path store_dir =
      store_override.value_or(cfg ? cfg->storage.installed : std::filesystem::path());

  std::string resolved_name(*target);
  if (cfg) {
    if (const auto ait = cfg->client.aliases.find(resolved_name); ait != cfg->client.aliases.end()) {
      resolved_name = ait->second;
    }
  }

  const config::ModelEntry* found = nullptr;
  std::vector<std::string> aliases;
  if (cfg) {
    for (const auto& m : cfg->models) {
      if (m.name == resolved_name || m.artifact == resolved_name ||
          m.composition == resolved_name) {
        found = &m;
        break;
      }
    }
    if (found) {
      for (const auto& [k, v] : cfg->client.aliases) {
        if (v == found->name) aliases.push_back(k);
      }
    }
  }

  std::string artifact_id;
  if (found) {
    artifact_id = found->artifact.value_or(found->composition.value_or(""));
  } else if (IsHexLower64(*target)) {
    artifact_id = std::string(*target);
  }

  std::filesystem::path artifact_dir;
  bool on_disk = false;
  std::uint64_t bytes = 0;
  if (!store_dir.empty() && !artifact_id.empty()) {
    artifact_dir = store_dir / artifact_id;
    std::error_code ec;
    on_disk = std::filesystem::is_directory(artifact_dir, ec) && !ec;
    if (on_disk) {
      bytes = PathSizeBytes(artifact_dir);
    }
  }

  if (!found && !on_disk) {
    WriteText(err, std::format("llmp info: model '{}' not found in config or store\n", *target));
    return kExitFailure;
  }

  const bool enabled = found ? found->enabled : false;
  const bool is_default = found && cfg && cfg->client.default_model == found->name;
  const std::string name = found ? found->name : artifact_id;
  const ModelMeta meta = InspectModelMeta(store_dir, artifact_id, name);
  const std::string& format = meta.format;
  const std::string drafter = (found && found->drafter) ? *found->drafter : "";
  const std::optional<std::int64_t> ctx = found ? found->Integer("context") : std::nullopt;
  const std::optional<std::int64_t> slots = found ? found->Integer("max_slots") : std::nullopt;

  if (as_json) {
    std::string j = "{\"name\":";
    base::json::AppendQuoted(name, j);
    j.append(",\"artifact_id\":");
    base::json::AppendQuoted(artifact_id, j);
    j.append(",\"format\":");
    base::json::AppendQuoted(format, j);
    j.append(",\"huggingface_url\":");
    base::json::AppendQuoted(meta.huggingface_url, j);
    j.append(",\"modalities\":");
    AppendStringArrayJson(meta.modalities, j);
    j.append(",\"supported_parameters\":");
    AppendStringArrayJson(meta.supported_parameters, j);
    j.append(std::format(",\"on_disk\":{},\"imported\":{},\"bytes\":{},\"enabled\":{},\"active\":{},\"default\":{}",
                         on_disk ? "true" : "false", on_disk ? "true" : "false", bytes,
                         enabled ? "true" : "false", enabled ? "true" : "false",
                         is_default ? "true" : "false"));
    if (ctx) j.append(std::format(",\"context\":{}", *ctx));
    if (slots) j.append(std::format(",\"max_slots\":{}", *slots));
    j.append(",\"drafter\":");
    base::json::AppendQuoted(drafter, j);
    j.append(",\"aliases\":[");
    for (std::size_t i = 0; i < aliases.size(); ++i) {
      if (i > 0) j.push_back(',');
      base::json::AppendQuoted(aliases[i], j);
    }
    j.append("]}\n");
    return WriteText(out, j) ? kExitOk : kExitFailure;
  }

  std::string text;
  text += std::format("name:        {}\n", name);
  text += std::format("artifact:    {}\n", artifact_id.empty() ? "-" : artifact_id);
  text += std::format("format:      {}\n", format);
  text += std::format("on disk:     {} ({})\n", on_disk ? "yes" : "no", FormatBytesShort(bytes));
  text += std::format("enabled:     {}\n", enabled ? "yes" : "no");
  text += std::format("default:     {}\n", is_default ? "yes" : "no");
  if (ctx) text += std::format("context:     {}\n", *ctx);
  if (slots) text += std::format("max_slots:   {}\n", *slots);
  if (!drafter.empty()) text += std::format("drafter:     {}\n", drafter);
  if (!aliases.empty()) {
    text += "aliases:     ";
    for (std::size_t i = 0; i < aliases.size(); ++i) {
      if (i > 0) text += ", ";
      text += aliases[i];
    }
    text.push_back('\n');
  }
  return WriteText(out, text) ? kExitOk : kExitFailure;
}

int Jobs(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp jobs: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.empty()) {
    return EmitApiResult(CallManagementApi(*ep, "GET", "/llmp/v1/jobs"), "jobs", out, err);
  }
  if (pos.size() == 1) {
    return EmitApiResult(CallManagementApi(*ep, "GET", std::format("/llmp/v1/jobs/{}", pos[0])),
                         "jobs", out, err);
  }
  if (pos.size() == 2 && (pos[0] == "cancel" || pos[0] == "retry")) {
    return EmitApiResult(
        CallManagementApi(*ep, "POST", std::format("/llmp/v1/jobs/{}/{}", pos[1], pos[0])), "jobs",
        out, err);
  }
  WriteText(err,
            "Usage: llmp jobs [JOB_ID | cancel JOB_ID | retry JOB_ID] [--management-url URL]\n");
  return kExitUsage;
}

int Remove(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::vector<std::string_view> pos;
  auto ep = ExtractEndpoint(args, pos);
  if (!ep) {
    WriteText(err, std::format("llmp rm: {}\n", ep.error()));
    return kExitUsage;
  }
  if (pos.size() != 1) {
    WriteText(err, "Usage: llmp rm <ARTIFACT_ID> [--management-url URL]\n");
    return kExitUsage;
  }
  return EmitApiResult(CallManagementApi(*ep, "DELETE", std::format("/llmp/v1/models/{}", pos[0])),
                       "rm", out, err);
}

int Prune(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool dry_run = false;
  bool as_json = false;
  std::optional<std::filesystem::path> config_file;
  std::optional<std::filesystem::path> store_override;
  std::optional<std::filesystem::path> spill_override;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--dry-run") {
      dry_run = true;
    } else if (arg == "--json") {
      as_json = true;
    } else if (arg == "--config") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp prune: --config requires a file\n");
        return kExitUsage;
      }
      config_file = std::filesystem::path(args[++i]);
    } else if (arg == "--store") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp prune: --store requires a directory\n");
        return kExitUsage;
      }
      store_override = std::filesystem::path(args[++i]);
    } else if (arg == "--spill") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp prune: --spill requires a directory\n");
        return kExitUsage;
      }
      spill_override = std::filesystem::path(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out,
                       "Usage: llmp prune [--dry-run] [--json] [--config FILE] [--store DIR] "
                       "[--spill DIR]\n")
                 ? kExitOk
                 : kExitFailure;
    } else {
      WriteText(err, std::format("llmp prune: unknown option '{}'\n", arg));
      return kExitUsage;
    }
  }

  config::LoadOptions load_opts;
  if (config_file) {
    load_opts.main_file = *config_file;
    load_opts.main_file_optional = false;
  } else {
    load_opts.main_file = std::filesystem::path(config::kDefaultConfigFile);
    load_opts.main_file_optional = true;
  }
  const auto cfg = config::LoadNodeConfig(load_opts);
  if (!cfg) {
    for (const config::Diagnostic& d : cfg.error()) {
      WriteText(err, std::format("llmp prune: {}\n", config::FormatDiagnostic(d)));
    }
    return kExitFailure;
  }

  const std::filesystem::path store_dir = store_override.value_or(cfg->storage.installed);
  const std::filesystem::path spill_dir = spill_override.value_or(cfg->storage.spill);
  const std::uint32_t retention_hours = cfg->memory.retention_hours;

  std::set<std::string> referenced_ids;
  for (const auto& m : cfg->models) {
    if (m.artifact) referenced_ids.insert(*m.artifact);
    if (m.composition) referenced_ids.insert(*m.composition);
    if (m.drafter) referenced_ids.insert(*m.drafter);
    for (const auto& enc : m.encoders) {
      referenced_ids.insert(enc);
    }
  }

  // Expand configured composition models into their component artifact IDs so
  // DiT/VAE/encoder artifacts of configured models are never pruned.
  if (!store_dir.empty()) {
    std::vector<std::string> worklist(referenced_ids.begin(), referenced_ids.end());
    std::set<std::string> visited = referenced_ids;
    while (!worklist.empty()) {
      const std::string id = std::move(worklist.back());
      worklist.pop_back();
      const std::filesystem::path comp_path = store_dir / id / "composition.json";
      std::error_code comp_ec;
      const auto comp_st = std::filesystem::symlink_status(comp_path, comp_ec);
      if (comp_ec == std::errc::no_such_file_or_directory) {
        continue;
      }
      if (comp_ec) {
        WriteText(err, std::format("llmp prune: cannot inspect '{}': {}\n", comp_path.string(),
                                   comp_ec.message()));
        return kExitFailure;
      }
      if (std::filesystem::is_symlink(comp_st) || !std::filesystem::is_regular_file(comp_st)) {
        WriteText(err, std::format("llmp prune: refusing non-regular composition manifest '{}'\n",
                                   comp_path.string()));
        return kExitFailure;
      }
      auto text = platform::ReadSmallFile(comp_path, std::size_t{4} << 20U);
      if (!text) {
        WriteText(err, std::format("llmp prune: cannot read '{}': {}\n", comp_path.string(),
                                   text.error().message()));
        return kExitFailure;
      }
      auto doc = base::json::Parse(*text);
      if (!doc) {
        WriteText(err, std::format("llmp prune: corrupt composition manifest '{}': {}\n",
                                   comp_path.string(), doc.error().ToString()));
        return kExitFailure;
      }
      std::set<std::string> comp_ids;
      CollectHexLower64Strings(doc->root(), comp_ids);
      for (const auto& cid : comp_ids) {
        referenced_ids.insert(cid);
        if (visited.insert(cid).second) {
          worklist.push_back(cid);
        }
      }
    }
  }

  struct Candidate {
    std::string kind;  // "staging", "spill", "artifact"
    std::filesystem::path path;
    std::uint64_t bytes = 0;
  };
  std::vector<Candidate> candidates;
  std::error_code ec;

  // 1. `.staging/` and stray partial/temp files in store.
  if (!store_dir.empty() && std::filesystem::is_directory(store_dir, ec) && !ec) {
    const std::filesystem::path staging = store_dir / ".staging";
    ec.clear();
    const auto staging_st = std::filesystem::symlink_status(staging, ec);
    if (!ec && !std::filesystem::is_symlink(staging_st) &&
        std::filesystem::is_directory(staging_st)) {
      ec.clear();
      for (std::filesystem::directory_iterator it(staging, ec), end; !ec && it != end;
           it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (IsProtectedStoreEntry(name)) continue;
        candidates.push_back(
            {.kind = "staging", .path = it->path(), .bytes = PathSizeBytes(it->path())});
      }
    }
    ec.clear();
    for (std::filesystem::directory_iterator it(store_dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      const std::string name = it->path().filename().string();
      if (IsProtectedStoreEntry(name)) continue;
      if (name.find(".llmp-partial.") != std::string::npos ||
          name.find(".llmp-tmp.") != std::string::npos) {
        candidates.push_back(
            {.kind = "staging", .path = it->path(), .bytes = PathSizeBytes(it->path())});
      }
    }
    // 2. Unreferenced, unpinned artifacts (only non-symlink 64-hex dirs without `.llmp-keep`).
    ec.clear();
    for (std::filesystem::directory_iterator it(store_dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      std::error_code est_ec;
      const auto est = std::filesystem::symlink_status(it->path(), est_ec);
      if (est_ec || std::filesystem::is_symlink(est) || !std::filesystem::is_directory(est)) {
        continue;
      }
      const std::string name = it->path().filename().string();
      if (IsProtectedStoreEntry(name)) continue;
      if (!IsHexLower64(name)) continue;
      if (referenced_ids.contains(name)) continue;
      std::error_code keep_ec;
      (void)std::filesystem::symlink_status(it->path() / ".llmp-keep", keep_ec);
      if (!keep_ec || keep_ec != std::errc::no_such_file_or_directory) continue;
      candidates.push_back(
          {.kind = "artifact", .path = it->path(), .bytes = PathSizeBytes(it->path())});
    }
  }

  // 3. Expired individual spill files older than retention_hours. Never remove
  // top-level directories (`conversations/`, `entries/`) or `write-budget`.
  ec.clear();
  if (!spill_dir.empty() && std::filesystem::is_directory(spill_dir, ec) && !ec) {
    const auto now_fs = std::filesystem::file_time_type::clock::now();
    const auto cutoff = std::chrono::hours(retention_hours);
    ec.clear();
    for (std::filesystem::directory_iterator it(spill_dir, ec), end; !ec && it != end;
         it.increment(ec)) {
      const std::string name = it->path().filename().string();
      if (name == "conversations" || name == "entries" || name == "write-budget") {
        continue;
      }
      std::error_code est_ec;
      const auto est = std::filesystem::symlink_status(it->path(), est_ec);
      if (est_ec || std::filesystem::is_symlink(est) || !std::filesystem::is_regular_file(est)) {
        continue;
      }
      const auto mtime = std::filesystem::last_write_time(it->path(), est_ec);
      if (est_ec) continue;
      if (now_fs > mtime && (now_fs - mtime) > cutoff) {
        candidates.push_back(
            {.kind = "spill", .path = it->path(), .bytes = PathSizeBytes(it->path())});
      }
    }
  }

  std::uint64_t total_bytes = 0;
  std::uint64_t removed_count = 0;
  std::uint64_t reclaimed_bytes = 0;
  std::uint64_t failed_count = 0;
  std::vector<std::string> errors;
  for (const auto& c : candidates) {
    total_bytes += c.bytes;
    if (!dry_run) {
      std::error_code rm_ec;
      if (c.kind == "spill") {
        std::filesystem::remove(c.path, rm_ec);
      } else {
        std::filesystem::remove_all(c.path, rm_ec);
      }
      if (!rm_ec) {
        ++removed_count;
        reclaimed_bytes += c.bytes;
      } else {
        ++failed_count;
        errors.push_back(std::format("failed to remove '{}': {}", c.path.string(), rm_ec.message()));
      }
    }
  }

  const int exit_code = failed_count > 0 ? kExitFailure : kExitOk;

  if (as_json) {
    std::string j = std::format("{{\"dry_run\":{},\"total_bytes\":{},\"removed_count\":{},"
                                "\"reclaimed_bytes\":{},\"failed_count\":{},\"candidates\":[",
                                dry_run ? "true" : "false", total_bytes, removed_count,
                                reclaimed_bytes, failed_count);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (i > 0) j.push_back(',');
      j.append("{\"kind\":");
      base::json::AppendQuoted(candidates[i].kind, j);
      j.append(",\"path\":");
      base::json::AppendQuoted(candidates[i].path.string(), j);
      j.append(std::format(",\"bytes\":{}}}", candidates[i].bytes));
    }
    j.append("]");
    if (!errors.empty()) {
      j.append(",\"errors\":[");
      for (std::size_t i = 0; i < errors.size(); ++i) {
        if (i > 0) j.push_back(',');
        base::json::AppendQuoted(errors[i], j);
      }
      j.append("]");
    }
    j.append("}\n");
    if (!WriteText(out, j)) return kExitFailure;
    return exit_code;
  }

  if (candidates.empty()) {
    return WriteText(out, "nothing to prune\n") ? kExitOk : kExitFailure;
  }
  std::string text;
  for (const auto& c : candidates) {
    text += std::format("{} [{:<8}] {:>10}  {}\n", dry_run ? "would remove" : "removed     ",
                        c.kind, FormatBytesShort(c.bytes), c.path.string());
  }
  for (const auto& e : errors) {
    WriteText(err, std::format("llmp prune: {}\n", e));
  }
  text += std::format("\n{} {} item(s), {}\n", dry_run ? "would reclaim" : "reclaimed",
                      dry_run ? candidates.size() : removed_count,
                      FormatBytesShort(dry_run ? total_bytes : reclaimed_bytes));
  if (failed_count > 0) {
    text += std::format("failed to remove {} item(s)\n", failed_count);
  }
  if (!WriteText(out, text)) return kExitFailure;
  return exit_code;
}

int Warm(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::optional<std::string_view> model;
  std::optional<std::string_view> conversation;
  std::string url = DefaultClientUrl();

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--conversation") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp warm: --conversation requires a handle\n");
        return kExitUsage;
      }
      conversation = args[++i];
    } else if (arg == "--url" || arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp warm: --url requires a URL\n");
        return kExitUsage;
      }
      url = std::string(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out,
                       "Usage: llmp warm <MODEL> [--conversation HANDLE] [--url URL]\n")
                 ? kExitOk
                 : kExitFailure;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp warm: unknown option '{}'\n", arg));
      return kExitUsage;
    } else if (!model) {
      model = arg;
    } else {
      WriteText(err, std::format("llmp warm: unexpected argument '{}'\n", arg));
      return kExitUsage;
    }
  }
  if (!model) {
    WriteText(err, "Usage: llmp warm <MODEL> [--conversation HANDLE] [--url URL]\n");
    return kExitUsage;
  }
  auto ep = ParseEndpoint(url);
  if (!ep) {
    WriteText(err, std::format("llmp warm: {}\n", ep.error()));
    return kExitUsage;
  }
  std::string body = "{\"model\":";
  base::json::AppendQuoted(*model, body);
  if (conversation) {
    body.append(",\"conversation_handle\":");
    base::json::AppendQuoted(*conversation, body);
  }
  body.push_back('}');
  return EmitApiResult(CallManagementApi(*ep, "POST", "/llmp/v1/warm", body), "warm", out, err);
}

int Unload(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  std::optional<std::string_view> model;
  std::string url = DefaultClientUrl();

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--url" || arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp unload: --url requires a URL\n");
        return kExitUsage;
      }
      url = std::string(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out, "Usage: llmp unload <MODEL> [--url URL]\n") ? kExitOk : kExitFailure;
    } else if (arg.starts_with('-')) {
      WriteText(err, std::format("llmp unload: unknown option '{}'\n", arg));
      return kExitUsage;
    } else if (!model) {
      model = arg;
    } else {
      WriteText(err, std::format("llmp unload: unexpected argument '{}'\n", arg));
      return kExitUsage;
    }
  }
  if (!model) {
    WriteText(err, "Usage: llmp unload <MODEL> [--url URL]\n");
    return kExitUsage;
  }
  auto ep = ParseEndpoint(url);
  if (!ep) {
    WriteText(err, std::format("llmp unload: {}\n", ep.error()));
    return kExitUsage;
  }
  std::string body = "{\"model\":";
  base::json::AppendQuoted(*model, body);
  body.push_back('}');
  return EmitApiResult(CallManagementApi(*ep, "POST", "/llmp/v1/release", body), "unload", out, err);
}

int Ps(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool as_json = false;
  std::string client_url = DefaultClientUrl();
  std::string mgmt_url = "http://127.0.0.1:8115";
  if (const char* env = std::getenv("LLMP_MANAGEMENT_URL"); env != nullptr && env[0] != '\0') {
    mgmt_url = env;
  }

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--json") {
      as_json = true;
    } else if (arg == "--url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp ps: --url requires a URL\n");
        return kExitUsage;
      }
      client_url = std::string(args[++i]);
    } else if (arg == "--management-url") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp ps: --management-url requires a URL\n");
        return kExitUsage;
      }
      mgmt_url = std::string(args[++i]);
    } else if (arg == "--help" || arg == "-h") {
      return WriteText(out, "Usage: llmp ps [--json] [--url URL] [--management-url URL]\n")
                 ? kExitOk
                 : kExitFailure;
    } else {
      WriteText(err, std::format("llmp ps: unknown option '{}'\n", arg));
      return kExitUsage;
    }
  }

  std::expected<ManagementHttpResponse, std::string> res =
      std::unexpected("not attempted");
  if (auto ep = ParseEndpoint(client_url)) {
    res = CallManagementApi(*ep, "GET", "/llmp/v1/status");
  }
  if (!res || res->status < 200 || res->status >= 300) {
    if (auto mep = ParseEndpoint(mgmt_url)) {
      auto fallback = CallManagementApi(*mep, "GET", "/llmp/v1/node/status");
      if (fallback && fallback->status >= 200 && fallback->status < 300) {
        res = std::move(fallback);
      } else if (!res) {
        res = std::move(fallback);
      }
    }
  }
  if (!res) {
    WriteText(err, std::format("llmp ps: {}\n", res.error()));
    return kExitFailure;
  }
  if (res->status < 200 || res->status >= 300) {
    WriteText(err, std::format("llmp ps: HTTP {}: {}\n", res->status, res->body));
    return kExitFailure;
  }
  if (as_json) {
    return WriteText(out, res->body) ? kExitOk : kExitFailure;
  }
  return WriteText(out, FormatPsTable(res->body)) ? kExitOk : kExitFailure;
}

}  // namespace llmp::cli
