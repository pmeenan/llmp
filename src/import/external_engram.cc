// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/external_engram.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "artifact/schema.h"
#include "base/json.h"
#include "base/sha256.h"
#include "import/engram_token_map.h"
#include "import/error.h"
#include "import/files.h"

namespace llmp::import {
namespace {

namespace fs = std::filesystem;
namespace json = base::json;

constexpr std::uint64_t kMaxExternalManifestBytes = std::uint64_t{1} << 20U;
constexpr std::uint64_t kMaxExternalShaBytes = std::uint64_t{64} << 10U;
constexpr std::uint64_t kMaxArchiveManifestBytes = std::uint64_t{16} << 20U;
constexpr std::size_t kHashChunkBytes = std::size_t{1} << 20U;
constexpr std::size_t kMaxScanEntries = 4096;

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file = kNoItem) {
  return std::unexpected(Error{.rule = rule, .reason = reason, .file = file});
}

bool IsLowerHex(std::string_view text, std::size_t len) {
  return text.size() == len && std::ranges::all_of(text, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::optional<base::Sha256Digest> ParseHexDigest(std::string_view text) {
  if (!IsLowerHex(text, 64)) return std::nullopt;
  auto nibble = [](char c) -> unsigned {
    return static_cast<unsigned>(c <= '9' ? c - '0' : c - 'a' + 10);
  };
  base::Sha256Digest out{};
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<std::uint8_t>((nibble(text[2 * i]) << 4U) | nibble(text[(2 * i) + 1]));
  }
  return out;
}

bool ValidShardFilename(std::string_view name) {
  return !name.empty() && name.size() <= 255 && name.ends_with(".safetensors") && name != "." &&
         name != ".." && !name.contains('/') && !name.contains('\\') && !name.contains('\0') &&
         artifact::schema::IsFileName(name);
}

bool RepoPart(std::string_view text) {
  const auto alpha = [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
  };
  return !text.empty() && text.size() <= 96 && alpha(text.front()) &&
         std::ranges::all_of(text,
                             [&](char c) { return alpha(c) || c == '.' || c == '_' || c == '-'; });
}

bool ValidRepo(std::string_view text) {
  const auto slash = text.find('/');
  return slash != std::string_view::npos && !text.contains("..") &&
         RepoPart(text.substr(0, slash)) && RepoPart(text.substr(slash + 1));
}

const ExternalShardPin* FindPin(std::span<const ExternalShardPin> pins, std::string_view filename) {
  for (const auto& pin : pins) {
    if (pin.filename == filename) return &pin;
  }
  return nullptr;
}

// Parses `layers.<digits>.engram.*` to extract the layer ID.
std::optional<std::uint32_t> EngramLayerOfTensor(std::string_view name) {
  constexpr std::string_view kPrefix = "layers.";
  constexpr std::string_view kMid = ".engram.";
  if (!name.starts_with(kPrefix)) return std::nullopt;
  const std::size_t mid = name.find(kMid, kPrefix.size());
  if (mid == std::string_view::npos || mid == kPrefix.size()) return std::nullopt;
  const std::string_view digits = name.substr(kPrefix.size(), mid - kPrefix.size());
  std::uint64_t val = 0;
  for (const char c : digits) {
    if (c < '0' || c > '9') return std::nullopt;
    val = (val * 10U) + static_cast<std::uint64_t>(c - '0');
    if (val > 65535U) return std::nullopt;
  }
  return static_cast<std::uint32_t>(val);
}

// Selects exactly one known pin set (1214 vs 1017) when callers do not pass
// explicit pins. Never guesses from filename + size alone.
// Extracts the repo/directory basename and strips any trailing `/` or
// `@<commit>` suffix so commit hashes or parent dirs containing `1017`/`1214`
// never influence revision disambiguation.
std::string_view RepoNameHint(std::string_view source_hint) {
  while (!source_hint.empty() && source_hint.back() == '/') {
    source_hint.remove_suffix(1);
  }
  if (const std::size_t slash = source_hint.rfind('/'); slash != std::string_view::npos) {
    source_hint = source_hint.substr(slash + 1);
  }
  if (const std::size_t at = source_hint.rfind('@'); at != std::string_view::npos) {
    source_hint = source_hint.substr(0, at);
  }
  return source_hint;
}

std::expected<std::span<const ExternalShardPin>, Error> SelectKnownPinSet(
    const std::map<std::string, ExpectedExternalShard, std::less<>>& shards,
    const std::map<std::string, base::Sha256Digest, std::less<>>* sha_list,
    std::string_view source_hint) {
  const std::string_view repo_hint = RepoNameHint(source_hint);
  const bool mentions_1214 = repo_hint.contains("1214");
  const bool mentions_1017 = repo_hint.contains("1017");
  if (mentions_1214 && mentions_1017) {
    return Fail(Rule::kShards, "external engram source ambiguously names both 1017 and 1214");
  }

  const std::array<std::span<const ExternalShardPin>, 2> candidates = {
      kDsv41_1214EngramShards,
      kDsv41_1017EngramShards,
  };
  // 1. If authoritative SHA-256 declarations are present, every declared shard
  //    must match one consistent known revision (rejects mixed 1017/1214,
  //    unknown hashes, or conflicts with `repo_hint`).
  if (sha_list != nullptr && !sha_list->empty()) {
    std::optional<std::size_t> matched_idx;
    for (std::size_t c = 0; c < candidates.size(); ++c) {
      const auto pin_set = candidates[c];
      bool all_match = true;
      for (const auto& [name, shard] : shards) {
        (void)shard;
        const auto sha_it = sha_list->find(name);
        const ExternalShardPin* pin = FindPin(pin_set, name);
        if (sha_it == sha_list->end() || pin == nullptr ||
            base::ToHex(sha_it->second) != pin->sha256_hex) {
          all_match = false;
          break;
        }
      }
      if (all_match) {
        if (matched_idx.has_value()) {
          return Fail(Rule::kShards,
                      "external engram SHA-256 list matches multiple known revisions");
        }
        matched_idx = c;
      }
    }
    if (!matched_idx) {
      return Fail(Rule::kContainer,
                  "external engram SHA-256 list does not match one consistent pinned revision");
    }
    if ((*matched_idx == 0 && mentions_1017) || (*matched_idx == 1 && mentions_1214)) {
      return Fail(Rule::kContainer,
                  "external engram SHA-256 revision disagrees with declared source revision");
    }
    return candidates[*matched_idx];
  }

  // 2. Otherwise require explicit revision provenance from the repo name
  //    (with `@<commit>` and parent directories stripped). `config_sha256` is
  //    identical between 1017 and 1214 and MUST NOT be used.
  if (mentions_1214) {
    return std::span<const ExternalShardPin>(kDsv41_1214EngramShards);
  }
  if (mentions_1017) {
    return std::span<const ExternalShardPin>(kDsv41_1017EngramShards);
  }
  return Fail(Rule::kShards,
              "ambiguous external engram revision (1017 and 1214 share shard filenames, sizes, "
              "and config.json); supply external_engram.sha256, llmp-archive.json digests, or "
              "an explicit revision name");
}

// Parses standard `sha256sum` lines: `<64-hex>  <filename>` or `<64-hex> <filename>`.
std::expected<std::map<std::string, base::Sha256Digest, std::less<>>, Error> ParseSha256List(
    std::string_view text) {
  std::map<std::string, base::Sha256Digest, std::less<>> out;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t eol = text.find('\n', pos);
    if (eol == std::string_view::npos) eol = text.size();
    std::string_view line = text.substr(pos, eol - pos);
    pos = eol < text.size() ? eol + 1 : text.size();
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) continue;
    if (line.size() < 66 || !IsLowerHex(line.substr(0, 64), 64) || line[64] != ' ') {
      return Fail(Rule::kConfig, "invalid line in external_engram.sha256");
    }
    std::string_view rest = line.substr(65);
    if (!rest.empty() && (rest[0] == ' ' || rest[0] == '*')) rest.remove_prefix(1);
    if (!ValidShardFilename(rest)) {
      return Fail(Rule::kConfig, "invalid shard filename in external_engram.sha256");
    }
    const auto digest = ParseHexDigest(line.substr(0, 64));
    if (!digest) return Fail(Rule::kConfig, "invalid SHA-256 digest in external_engram.sha256");
    const auto [it, inserted] = out.emplace(std::string(rest), *digest);
    if (!inserted && it->second != *digest) {
      return Fail(Rule::kConfig, "conflicting SHA-256 entries in external_engram.sha256");
    }
  }
  return out;
}

bool ValidateArchiveRootMarker(const fs::path& root) {
  auto opened = OpenCheckpointFileIfPresent(root / "llmp-archive-root.json", kNoItem);
  if (!opened || !*opened) return false;
  auto text = ReadDocument(**opened, 4096, kNoItem);
  if (!text) return false;
  auto doc = json::Parse(
      *text, {.max_bytes = 4096, .max_depth = 8, .max_values = 256, .max_string_bytes = 4096});
  if (!doc || !doc->root().is_object()) return false;
  const auto fmt = doc->root().find("format");
  const auto ver = doc->root().find("format_version");
  return fmt && fmt->is_string() && fmt->string() == "llmp-archive-root" && ver &&
         ver->int64() == 1;
}

std::vector<fs::path> CollectArchiveRoots(const fs::path& checkpoint_dir,
                                          std::span<const fs::path> extra_roots) {
  std::vector<fs::path> roots;
  std::set<fs::path> seen;
  const auto add = [&](const fs::path& p) {
    std::error_code ec;
    const fs::path norm = fs::canonical(p, ec);
    if (!ec && fs::is_directory(norm, ec) && !ec && ValidateArchiveRootMarker(norm) &&
        seen.insert(norm).second) {
      roots.push_back(norm);
    }
  };
  for (const auto& r : extra_roots) add(r);

  std::error_code ec;
  const fs::path canon_ckpt = fs::canonical(checkpoint_dir, ec);
  if (ec) return roots;
  // Never trust `llmp-archive-root.json` at or below `checkpoint_dir`. Only
  // accept a strict ancestor root when `checkpoint_dir` itself sits at
  // canonical `<root>/hf/<org>/<repo>@<commit>`.
  const fs::path rev_name = canon_ckpt.filename();
  const fs::path org_dir = canon_ckpt.parent_path();
  const fs::path hf_dir = org_dir.parent_path();
  const fs::path ancestor = hf_dir.parent_path();
  if (org_dir != canon_ckpt && hf_dir != org_dir && ancestor != hf_dir &&
      hf_dir.filename() == "hf" && rev_name.string().contains('@')) {
    add(ancestor);
  }
  return roots;
}

std::vector<fs::path> CollectStagedRoots(const fs::path& checkpoint_dir,
                                         std::span<const fs::path> extra_roots) {
  std::vector<fs::path> roots;
  std::set<fs::path> seen;
  const auto add = [&](const fs::path& p) {
    if (p.empty()) return;
    std::error_code ec;
    const fs::path norm = fs::canonical(p, ec);
    if (!ec && fs::is_directory(norm, ec) && !ec && seen.insert(norm).second) {
      roots.push_back(norm);
    }
  };
  for (const auto& r : extra_roots) add(r);
  if (const char* env_models = std::getenv("LLMP_TEST_MODELS");
      env_models != nullptr && env_models[0] != '\0') {
    add(fs::path(env_models));
  }
  if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
    add(fs::path(home) / ".local/share/llmp/models");
  }
  // Sibling `<models>/<org>/<repo>@<commit>/` root relative to checkpoint_dir.
  std::error_code ec;
  const fs::path abs_ckpt = fs::absolute(checkpoint_dir, ec).lexically_normal();
  if (!ec && abs_ckpt.has_parent_path() && abs_ckpt.parent_path().has_parent_path()) {
    add(abs_ckpt.parent_path().parent_path());
  }
  return roots;
}

struct ArchiveCandidate {
  fs::path path;
  bool archive_authenticated = false;
  std::uint64_t expected_dev = 0;
  std::uint64_t expected_ino = 0;
};

// Strictly validates canonical `<archive_root>/hf/<org>/<repo>@<commit>` and
// `llmp-archive.json` before returning a candidate authorized to skip hashing.
std::optional<ArchiveCandidate> FindShardInArchiveRoots(std::span<const fs::path> archive_roots,
                                                        std::string_view shard_name,
                                                        const ExpectedExternalShard& expected) {
  if (!expected.bytes || !expected.sha256) return std::nullopt;
  const std::string want_hex = base::ToHex(*expected.sha256);
  for (const auto& root : archive_roots) {
    if (!ValidateArchiveRootMarker(root)) continue;
    std::error_code ec;
    const fs::path hf_dir = root / "hf";
    if (!fs::is_directory(hf_dir, ec) || ec) continue;
    std::size_t org_count = 0;
    for (fs::directory_iterator org_it(hf_dir, ec);
         !ec && org_it != fs::directory_iterator() && org_count < kMaxScanEntries;
         org_it.increment(ec)) {
      ++org_count;
      std::error_code org_ec;
      if (!org_it->is_directory(org_ec) || org_ec) continue;
      std::size_t rev_count = 0;
      for (fs::directory_iterator rev_it(org_it->path(), org_ec);
           !org_ec && rev_it != fs::directory_iterator() && rev_count < kMaxScanEntries;
           rev_it.increment(org_ec)) {
        ++rev_count;
        std::error_code rev_ec;
        if (!rev_it->is_directory(rev_ec) || rev_ec) continue;
        const fs::path rev_dir = fs::canonical(rev_it->path(), rev_ec);
        if (rev_ec) continue;
        const fs::path manifest_path = rev_dir / "llmp-archive.json";
        auto opened = OpenCheckpointFileIfPresent(manifest_path, kNoItem);
        if (!opened || !*opened) continue;
        auto text = ReadDocument(**opened, kMaxArchiveManifestBytes, kNoItem);
        if (!text) continue;
        auto doc =
            json::Parse(*text, {.max_bytes = static_cast<std::size_t>(kMaxArchiveManifestBytes),
                                .max_depth = 32,
                                .max_values = 1U << 21U,
                                .max_string_bytes = 64U << 20U});
        if (!doc || !doc->root().is_object()) continue;
        const json::Value v = doc->root();
        const auto fmt = v.find("format");
        const auto ver = v.find("format_version");
        const auto origin = v.find("origin");
        const auto repo = v.find("repo");
        const auto commit = v.find("commit");
        const auto files = v.find("files");
        if (!fmt || !fmt->is_string() || fmt->string() != "llmp-archive-checkpoint" || !ver ||
            ver->int64() != 1 || !origin || !origin->is_string() || origin->string() != "hf" ||
            !repo || !repo->is_string() || !ValidRepo(repo->string()) || !commit ||
            !commit->is_string() || !IsLowerHex(commit->string(), 40) || !files ||
            !files->is_array()) {
          continue;
        }
        // Enforce canonical `<root>/hf/<org>/<repo>@<commit>` location.
        const std::size_t slash = repo->string().find('/');
        const fs::path expected_rev =
            root / "hf" / repo->string().substr(0, slash) /
            (std::string(repo->string().substr(slash + 1)) + "@" + std::string(commit->string()));
        if (rev_dir != expected_rev) continue;

        for (std::size_t i = 0; i < files->size(); ++i) {
          const auto entry = files->at(i);
          if (!entry.is_object()) continue;
          const auto p = entry.find("path");
          const auto sz = entry.find("size");
          const auto present = entry.find("present");
          const auto sha = entry.find("sha256");
          if (!p || !p->is_string() || p->string() != shard_name) continue;
          if (!sz || sz->int64() != static_cast<std::int64_t>(*expected.bytes)) continue;
          if (!present || !present->is_bool() || !present->boolean()) continue;
          if (!sha || !sha->is_string() || sha->string() != want_hex) continue;
          const fs::path candidate = rev_dir / shard_name;
          struct stat st{};
          if (::lstat(candidate.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
              static_cast<std::uint64_t>(st.st_size) == *expected.bytes) {
            return ArchiveCandidate{
                .path = candidate,
                .archive_authenticated = true,
                .expected_dev = static_cast<std::uint64_t>(st.st_dev),
                .expected_ino = static_cast<std::uint64_t>(st.st_ino),
            };
          }
        }
      }
    }
  }
  return std::nullopt;
}

// Scans staged Spark checkpoint directories `<root>/<org>/<repo>@<commit>/`
// using non-throwing directory iteration and returns all size-matching regular
// candidates. Staged candidates are ALWAYS stream-hashed against
// `expected.sha256` before acceptance.
std::vector<fs::path> FindShardsInStagedRoots(std::span<const fs::path> staged_roots,
                                              std::string_view shard_name,
                                              const ExpectedExternalShard& expected) {
  std::vector<fs::path> out;
  if (!expected.bytes || !expected.sha256) return out;
  std::set<fs::path> seen;
  for (const auto& root : staged_roots) {
    std::error_code ec;
    std::size_t org_count = 0;
    for (fs::directory_iterator org_it(root, ec);
         !ec && org_it != fs::directory_iterator() && org_count < kMaxScanEntries;
         org_it.increment(ec)) {
      ++org_count;
      std::error_code org_ec;
      if (!org_it->is_directory(org_ec) || org_ec) continue;
      std::size_t rev_count = 0;
      for (fs::directory_iterator rev_it(org_it->path(), org_ec);
           !org_ec && rev_it != fs::directory_iterator() && rev_count < kMaxScanEntries;
           rev_it.increment(org_ec)) {
        ++rev_count;
        std::error_code rev_ec;
        if (!rev_it->is_directory(rev_ec) || rev_ec) continue;
        const std::string dir_name = rev_it->path().filename().string();
        if (!dir_name.contains('@')) continue;
        const fs::path candidate = rev_it->path() / shard_name;
        struct stat st{};
        if (::lstat(candidate.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
            static_cast<std::uint64_t>(st.st_size) == *expected.bytes) {
          std::error_code canon_ec;
          const fs::path norm = fs::canonical(candidate, canon_ec);
          if (!canon_ec && seen.insert(norm).second) {
            out.push_back(candidate);
          }
        }
      }
    }
  }
  return out;
}

}  // namespace

bool IsEngramTensor(std::string_view tensor_name) {
  return EngramLayerOfTensor(tensor_name).has_value();
}

bool IsEngramTableTensor(std::string_view tensor_name) {
  return IsEngramTensor(tensor_name) && (tensor_name.ends_with(".engram.embed.weight") ||
                                         tensor_name.ends_with(".engram.embed.scale"));
}

bool IsEngramProjectionTensor(std::string_view tensor_name) {
  return IsEngramTensor(tensor_name) && !IsEngramTableTensor(tensor_name);
}

std::expected<ExternalEngramSpec, Error> ParseExternalEngramManifest(
    std::string_view manifest_json, std::optional<std::string_view> sha256_text,
    std::span<const ExternalShardPin> pins) {
  if (manifest_json.size() > kMaxExternalManifestBytes) {
    return Fail(Rule::kBounds, "external_engram.json exceeds maximum size cap");
  }
  auto doc = json::Parse(manifest_json,
                         {.max_bytes = static_cast<std::size_t>(kMaxExternalManifestBytes),
                          .max_depth = 16,
                          .max_values = 65536,
                          .max_string_bytes = static_cast<std::size_t>(kMaxExternalManifestBytes)});
  if (!doc || !doc->root().is_object()) {
    return Fail(Rule::kConfig, "external_engram.json is not a valid JSON object");
  }
  const auto wm = doc->root().find("weight_map");
  if (!wm || !wm->is_object() || wm->size() == 0) {
    return Fail(Rule::kConfig, "external_engram.json has no non-empty weight_map");
  }
  ExternalEngramSpec spec;
  spec.tables_only = true;
  if (const auto src = doc->root().find("source"); src && src->is_string()) {
    spec.source = std::string(src->string());
  }
  for (std::size_t i = 0; i < wm->size(); ++i) {
    const std::string_view tensor = wm->key(i);
    const json::Value val = wm->member(i);
    if (!IsEngramTensor(tensor)) {
      return Fail(Rule::kConfig, "external_engram.json declares a non-engram tensor");
    }
    if (!val.is_string() || !ValidShardFilename(val.string())) {
      return Fail(Rule::kConfig, "external_engram.json names an invalid shard filename");
    }
    if (!IsEngramTableTensor(tensor)) {
      spec.tables_only = false;
    }
    const auto layer = EngramLayerOfTensor(tensor);
    const std::string shard_name(val.string());
    if (!spec.weight_map.emplace(std::string(tensor), shard_name).second) {
      return Fail(Rule::kConfig, "external_engram.json lists a duplicate tensor");
    }
    auto& shard = spec.shards[shard_name];
    if (shard.layer_id && layer && *shard.layer_id != *layer) {
      return Fail(Rule::kConfig, "external_engram.json mixes multiple layers in one shard");
    }
    shard.layer_id = layer;
  }

  std::optional<std::map<std::string, base::Sha256Digest, std::less<>>> sha_list;
  if (sha256_text) {
    auto parsed = ParseSha256List(*sha256_text);
    if (!parsed) return std::unexpected(parsed.error());
    for (const auto& [name, shard] : spec.shards) {
      (void)shard;
      if (!parsed->contains(name)) {
        return Fail(Rule::kConfig, "external_engram.sha256 omits a declared external shard");
      }
    }
    sha_list = std::move(*parsed);
  }

  std::span<const ExternalShardPin> active_pins = pins;
  if (active_pins.empty()) {
    auto selected = SelectKnownPinSet(spec.shards, sha_list ? &*sha_list : nullptr, spec.source);
    if (!selected) return std::unexpected(selected.error());
    active_pins = *selected;
  }

  for (auto& [name, shard] : spec.shards) {
    const ExternalShardPin* pin = FindPin(active_pins, name);
    if (pin != nullptr) {
      const auto digest = ParseHexDigest(pin->sha256_hex);
      if (!digest) return Fail(Rule::kConfig, "internal external engram pin has invalid SHA-256");
      shard.bytes = pin->bytes;
      shard.sha256 = *digest;
      if (shard.layer_id && *shard.layer_id != pin->layer_id) {
        return Fail(Rule::kShards, "external_engram.json maps a layer to the wrong pinned shard");
      }
      shard.layer_id = pin->layer_id;
    }
    if (sha_list) {
      const auto it = sha_list->find(name);
      if (shard.sha256 && *shard.sha256 != it->second) {
        return Fail(Rule::kContainer,
                    "external_engram.sha256 disagrees with trusted shard SHA-256 pin");
      }
      shard.sha256 = it->second;
    }
    if (!shard.sha256) {
      return Fail(Rule::kContainer,
                  "external engram shard has no pinned or declared SHA-256 digest");
    }
  }
  return spec;
}

std::expected<std::optional<ExternalEngramSpec>, Error> ReadExternalEngramManifest(
    const fs::path& checkpoint_dir, std::span<const ExternalShardPin> pins) {
  const fs::path manifest_path = checkpoint_dir / "external_engram.json";
  std::error_code ec;
  const auto manifest_st = fs::symlink_status(manifest_path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return Fail(Rule::kIo, "cannot inspect external_engram.json");
  }
  if (manifest_st.type() == fs::file_type::not_found) {
    return std::optional<ExternalEngramSpec>{};
  }
  if (!ResolvesInside(checkpoint_dir, manifest_path)) {
    return Fail(Rule::kEscape, "external_engram.json resolves outside the checkpoint tree");
  }
  auto manifest = OpenCheckpointFile(manifest_path, kNoItem);
  if (!manifest) return std::unexpected(manifest.error());
  auto manifest_text = ReadDocument(*manifest, kMaxExternalManifestBytes, kNoItem);
  if (!manifest_text) return std::unexpected(manifest_text.error());

  std::optional<std::string> sha_text;
  const fs::path sha_path = checkpoint_dir / "external_engram.sha256";
  const auto sha_st = fs::symlink_status(sha_path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return Fail(Rule::kIo, "cannot inspect external_engram.sha256");
  }
  if (sha_st.type() != fs::file_type::not_found) {
    if (!ResolvesInside(checkpoint_dir, sha_path)) {
      return Fail(Rule::kEscape, "external_engram.sha256 resolves outside the checkpoint tree");
    }
    auto sha_file = OpenCheckpointFile(sha_path, kNoItem);
    if (!sha_file) return std::unexpected(sha_file.error());
    auto read = ReadDocument(*sha_file, kMaxExternalShaBytes, kNoItem);
    if (!read) return std::unexpected(read.error());
    sha_text = std::move(*read);
  }
  auto spec = ParseExternalEngramManifest(*manifest_text, sha_text, pins);
  if (!spec) return std::unexpected(spec.error());
  return std::optional<ExternalEngramSpec>(std::move(*spec));
}

std::expected<std::map<std::string, base::Sha256Digest, std::less<>>, Error>
ReadDeclaredExternalShardDigests(const fs::path& checkpoint_dir,
                                 const std::set<std::string, std::less<>>& shard_names) {
  std::map<std::string, base::Sha256Digest, std::less<>> out;
  if (shard_names.empty()) return out;

  // 1. Optional `external_engram.sha256`.
  std::error_code ec;
  const fs::path sha_path = checkpoint_dir / "external_engram.sha256";
  const auto sha_st = fs::symlink_status(sha_path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return Fail(Rule::kIo, "cannot inspect external_engram.sha256");
  }
  if (sha_st.type() != fs::file_type::not_found) {
    if (!ResolvesInside(checkpoint_dir, sha_path)) {
      return Fail(Rule::kEscape, "external_engram.sha256 resolves outside the checkpoint tree");
    }
    auto sha_file = OpenCheckpointFile(sha_path, kNoItem);
    if (!sha_file) return std::unexpected(sha_file.error());
    auto read = ReadDocument(*sha_file, kMaxExternalShaBytes, kNoItem);
    if (!read) return std::unexpected(read.error());
    auto parsed = ParseSha256List(*read);
    if (!parsed) return std::unexpected(parsed.error());
    for (const auto& [name, digest] : *parsed) {
      if (shard_names.contains(name)) out.emplace(name, digest);
    }
  }

  // 2. Optional `llmp-archive.json` entries for non-present external shards.
  const fs::path arch_path = checkpoint_dir / "llmp-archive.json";
  const auto arch_st = fs::symlink_status(arch_path, ec);
  if (ec && ec != std::errc::no_such_file_or_directory) {
    return Fail(Rule::kIo, "cannot inspect llmp-archive.json");
  }
  if (arch_st.type() != fs::file_type::not_found) {
    if (!ResolvesInside(checkpoint_dir, arch_path)) {
      return Fail(Rule::kEscape, "llmp-archive.json resolves outside the checkpoint tree");
    }
    auto opened = OpenCheckpointFile(arch_path, kNoItem);
    if (!opened) return std::unexpected(opened.error());
    auto text = ReadDocument(*opened, kMaxArchiveManifestBytes, kNoItem);
    if (!text) return std::unexpected(text.error());
    auto doc = json::Parse(*text, {.max_bytes = static_cast<std::size_t>(kMaxArchiveManifestBytes),
                                   .max_depth = 32,
                                   .max_values = 1U << 21U,
                                   .max_string_bytes = 64U << 20U});
    if (doc && doc->root().is_object()) {
      const auto files = doc->root().find("files");
      if (files && files->is_array()) {
        for (std::size_t i = 0; i < files->size(); ++i) {
          const auto entry = files->at(i);
          if (!entry.is_object()) continue;
          const auto p = entry.find("path");
          const auto present = entry.find("present");
          const auto sha = entry.find("sha256");
          if (!p || !p->is_string() || !shard_names.contains(p->string())) continue;
          if (!present || !present->is_bool() || present->boolean()) continue;
          if (!sha || !sha->is_string()) continue;
          const auto digest = ParseHexDigest(sha->string());
          if (!digest) {
            return Fail(Rule::kContainer,
                        "invalid SHA-256 for external shard in llmp-archive.json");
          }
          const auto [it, inserted] = out.emplace(std::string(p->string()), *digest);
          if (!inserted && it->second != *digest) {
            return Fail(Rule::kContainer,
                        "external_engram.sha256 disagrees with llmp-archive.json");
          }
        }
      }
    }
  }
  return out;
}

bool HasEngramRevisionHint(std::string_view source_hint) {
  const auto repo = RepoNameHint(source_hint);
  return repo.contains("1017") || repo.contains("1214");
}

std::expected<ExternalEngramSpec, Error> BuildExternalEngramSpecFromIndex(
    const std::map<std::string, std::string, std::less<>>& missing_entries,
    std::span<const ExternalShardPin> pins,
    const std::map<std::string, base::Sha256Digest, std::less<>>* shard_sha256s,
    std::string_view source_hint) {
  if (missing_entries.empty()) {
    return Fail(Rule::kShards, "no missing external engram entries");
  }
  ExternalEngramSpec spec;
  spec.source = source_hint.empty() ? "model.safetensors.index.json" : std::string(source_hint);
  spec.tables_only = true;
  for (const auto& [tensor, shard_name] : missing_entries) {
    if (!IsEngramTensor(tensor)) {
      return Fail(Rule::kShards, "missing shard index entry is not an external engram tensor");
    }
    if (!ValidShardFilename(shard_name)) {
      return Fail(Rule::kShards, "external engram shard filename is invalid");
    }
    if (!IsEngramTableTensor(tensor)) {
      spec.tables_only = false;
    }
    const auto layer = EngramLayerOfTensor(tensor);
    spec.weight_map.emplace(tensor, shard_name);
    auto& shard = spec.shards[shard_name];
    if (shard.layer_id && layer && *shard.layer_id != *layer) {
      return Fail(Rule::kShards, "index maps multiple engram layers to one external shard");
    }
    shard.layer_id = layer;
  }

  std::span<const ExternalShardPin> active_pins = pins;
  if (active_pins.empty()) {
    auto selected = SelectKnownPinSet(spec.shards, shard_sha256s, source_hint);
    if (!selected) return std::unexpected(selected.error());
    active_pins = *selected;
  }

  for (auto& [name, shard] : spec.shards) {
    const ExternalShardPin* pin = FindPin(active_pins, name);
    if (pin == nullptr) {
      return Fail(Rule::kShards, "external engram shard has no pinned SHA-256 identity");
    }
    const auto digest = ParseHexDigest(pin->sha256_hex);
    if (!digest) return Fail(Rule::kConfig, "internal external engram pin has invalid SHA-256");
    if (shard_sha256s != nullptr) {
      if (const auto it = shard_sha256s->find(name);
          it != shard_sha256s->end() && it->second != *digest) {
        return Fail(Rule::kContainer,
                    "declared external engram shard SHA-256 disagrees with trusted pin");
      }
    }
    shard.bytes = pin->bytes;
    shard.sha256 = *digest;
    if (shard.layer_id && *shard.layer_id != pin->layer_id) {
      return Fail(Rule::kShards, "index maps an engram layer to the wrong pinned shard");
    }
    shard.layer_id = pin->layer_id;
  }
  return spec;
}

std::expected<base::Sha256Digest, Error> HashFileSha256(int fd, std::uint64_t expected_bytes,
                                                        std::uint64_t file_index) {
  base::Sha256 hasher;
  std::vector<std::byte> buf(kHashChunkBytes);
  std::uint64_t offset = 0;
  while (offset < expected_bytes) {
    const std::size_t want =
        static_cast<std::size_t>(std::min<std::uint64_t>(buf.size(), expected_bytes - offset));
    std::size_t done = 0;
    while (done < want) {
      const ssize_t n =
          ::pread(fd, buf.data() + done, want - done, static_cast<off_t>(offset + done));
      if (n < 0) {
        if (errno == EINTR) continue;
        return Fail(Rule::kIo, "failed reading external engram shard for SHA-256", file_index);
      }
      if (n == 0) {
        return Fail(Rule::kContainer, "external engram shard truncated during SHA-256", file_index);
      }
      done += static_cast<std::size_t>(n);
    }
    hasher.Update(std::span(buf).first(want));
    offset += want;
  }
  return hasher.Finish();
}

std::expected<std::map<std::string, ResolvedExternalShard, std::less<>>, Error>
ResolveExternalEngramShards(const fs::path& checkpoint_dir, const ExternalEngramSpec& spec,
                            const ExternalEngramResolveOptions& options) {
  // Fail closed: every external shard must carry a pinned/expected SHA-256.
  for (const auto& [shard_name, expected] : spec.shards) {
    (void)shard_name;
    if (!expected.sha256) {
      return Fail(Rule::kContainer,
                  "refusing external engram shard without a pinned SHA-256 digest");
    }
  }

  std::map<std::string, ResolvedExternalShard, std::less<>> resolved;
  const std::vector<fs::path> archive_roots =
      options.explicit_dir ? std::vector<fs::path>{}
                           : CollectArchiveRoots(checkpoint_dir, options.archive_roots);
  const std::vector<fs::path> staged_roots =
      options.explicit_dir ? std::vector<fs::path>{}
                           : CollectStagedRoots(checkpoint_dir, options.staged_roots);

  for (const auto& [shard_name, expected] : spec.shards) {
    std::optional<ArchiveCandidate> chosen;
    std::optional<OpenFile> preopened;
    bool archive_ok = false;
    base::Sha256Digest actual_sha{};
    if (options.explicit_dir) {
      const fs::path explicit_path = *options.explicit_dir / shard_name;
      std::error_code ec;
      const auto st = fs::symlink_status(explicit_path, ec);
      if (ec && ec != std::errc::no_such_file_or_directory) {
        return Fail(Rule::kIo, "cannot inspect explicit --engram shard");
      }
      if (st.type() == fs::file_type::not_found) {
        return Fail(Rule::kShards,
                    "explicit --engram directory does not contain required external engram shard");
      }
      // Explicit --engram is NEVER allowed to skip SHA-256 verification.
      chosen = ArchiveCandidate{.path = explicit_path, .archive_authenticated = false};
    } else {
      chosen = FindShardInArchiveRoots(archive_roots, shard_name, expected);
      if (!chosen) {
        const auto staged_candidates = FindShardsInStagedRoots(staged_roots, shard_name, expected);
        if (staged_candidates.empty()) {
          return Fail(Rule::kShards,
                      "missing external engram shard; supply --engram <dir> or archive/stage the "
                      "base checkpoint");
        }
        // Try every size-matching staged candidate until one matches the
        // expected SHA-256 (handles both 1017 and 1214 staged side by side).
        std::optional<Error> last_err;
        for (const auto& cand : staged_candidates) {
          auto opened_cand = OpenCheckpointFile(cand, kNoItem);
          if (!opened_cand) {
            last_err = opened_cand.error();
            continue;
          }
          if (expected.bytes && opened_cand->bytes != *expected.bytes) {
            last_err = Error{.rule = Rule::kContainer,
                             .reason =
                                 "external engram shard size differs from expected pinned "
                                 "byte length"};
            continue;
          }
          auto hashed = HashFileSha256(opened_cand->fd.get(), opened_cand->bytes);
          if (!hashed) {
            last_err = hashed.error();
            continue;
          }
          if (*hashed == *expected.sha256) {
            actual_sha = *hashed;
            preopened = std::move(*opened_cand);
            break;
          }
          last_err = Error{.rule = Rule::kContainer,
                           .reason =
                               "external engram shard SHA-256 mismatch (corrupt or swapped "
                               "shard)"};
        }
        if (!preopened) {
          return std::unexpected(
              last_err ? *last_err
                       : Error{.rule = Rule::kShards,
                               .reason = "no staged external engram shard matched expected "
                                         "SHA-256"});
        }
      }
    }

    if (!preopened) {
      auto opened = OpenCheckpointFile(chosen->path, kNoItem);
      if (!opened) return std::unexpected(opened.error());
      if (expected.bytes && opened->bytes != *expected.bytes) {
        return Fail(Rule::kContainer,
                    "external engram shard size differs from expected pinned byte length");
      }
      const bool dev_ino_match = chosen->archive_authenticated &&
                                 opened->device == chosen->expected_dev &&
                                 opened->inode == chosen->expected_ino;
      if (!options.explicit_dir && !options.force_verify_sha256 && dev_ino_match) {
        archive_ok = true;
        actual_sha = *expected.sha256;
      } else {
        auto hashed = HashFileSha256(opened->fd.get(), opened->bytes);
        if (!hashed) return std::unexpected(hashed.error());
        if (*hashed != *expected.sha256) {
          return Fail(Rule::kContainer,
                      "external engram shard SHA-256 mismatch (corrupt or swapped shard)");
        }
        actual_sha = *hashed;
      }
      preopened = std::move(*opened);
    }

    resolved.emplace(shard_name, ResolvedExternalShard{
                                     .filename = shard_name,
                                     .path = preopened->path,
                                     .bytes = preopened->bytes,
                                     .device = preopened->device,
                                     .inode = preopened->inode,
                                     .sha256 = actual_sha,
                                     .archive_authenticated = archive_ok,
                                 });
  }
  return resolved;
}

std::expected<void, Error> ValidateExternalShardTensors(
    const ExternalEngramSpec& spec, std::string_view shard_filename,
    std::span<const std::string_view> present_tensors, std::uint64_t file_index) {
  const auto shard_it = spec.shards.find(shard_filename);
  if (shard_it == spec.shards.end()) {
    return Fail(Rule::kShards, "unexpected external engram shard", file_index);
  }
  const auto expected_layer = shard_it->second.layer_id;
  std::set<std::string_view> present;
  for (const std::string_view name : present_tensors) {
    if (!IsEngramTensor(name)) {
      return Fail(Rule::kShards, "external engram shard contains a non-engram tensor", file_index);
    }
    const auto layer = EngramLayerOfTensor(name);
    if (expected_layer && layer && *layer != *expected_layer) {
      return Fail(Rule::kShards, "external engram shard contains wrong layer (swapped shard)",
                  file_index);
    }
    if (!present.insert(name).second) {
      return Fail(Rule::kShards, "external engram shard contains duplicate tensor", file_index);
    }
  }
  for (const auto& [tensor, target_shard] : spec.weight_map) {
    if (target_shard != shard_filename) continue;
    if (!present.contains(tensor)) {
      return Fail(Rule::kShards, "external engram shard is missing a declared tensor", file_index);
    }
  }
  return {};
}

std::expected<artifact::ExternalTableRef, Error> WriteSlicedExternalEngramTable(
    const artifact::ExternalTableRef& global, const std::filesystem::path& source,
    const std::filesystem::path& store, std::span<const std::uint64_t> boundaries,
    std::uint32_t rank, std::uint32_t ways, std::vector<std::filesystem::path>* created) {
  if (rank >= ways || ways < 2 || !global.segments.empty() ||
      !artifact::ValidateExternalTableRef(global) || boundaries.size() < 2 ||
      (boundaries.size() - 1) % ways || boundaries.size() - 1 > UINT32_MAX ||
      boundaries.front() != 0 || boundaries.back() > global.rows ||
      std::ranges::adjacent_find(boundaries, std::greater_equal<>()) != boundaries.end())
    return Fail(Rule::kConfig, "invalid external head partition");
  auto ref = global;
  auto& segment = ref.segments.emplace_back();
  segment.head_count = static_cast<std::uint32_t>((boundaries.size() - 1) / ways);
  segment.first_head = rank * segment.head_count;
  segment.first_row = boundaries[segment.first_head];
  segment.valid_rows = boundaries[segment.first_head + segment.head_count] - segment.first_row;
  ref.rows = 0;
  for (std::size_t i = 0; i + segment.head_count < boundaries.size(); i += segment.head_count)
    ref.rows = std::max(ref.rows, boundaries[i + segment.head_count] - boundaries[i]);
  for (auto row : boundaries.subspan(segment.first_head, segment.head_count + 1))
    segment.offsets.push_back(row - segment.first_row);
  ref.row_data_offset = 0;
  ref.row_data_bytes = ref.rows * ref.data_row_bytes;
  ref.scale_offset = ref.row_data_bytes;
  ref.scale_bytes = ref.rows * ref.scale_row_bytes;
  ref.file_bytes = artifact::Bytes(ref.row_data_bytes + ref.scale_bytes);
  auto directory = store / artifact::kSharedTablesDir;
  auto staging = store / ".staging";
  for (const auto& dir : {directory, staging})
    if (auto ok = CreateImportDirectory(dir, true); !ok) return std::unexpected(ok.error());
  artifact::FileDescriptor input(::open(source.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  struct stat status{};
  if (!input.valid() || ::fstat(input.get(), &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_size < 0 || static_cast<std::uint64_t>(status.st_size) != global.file_bytes.value())
    return Fail(Rule::kIo, "cannot open regular external shard of expected size");
  auto temp = (staging / "slice-XXXXXX").string();
  artifact::FileDescriptor file(::mkstemp(temp.data()));
  if (!file.valid()) return Fail(Rule::kIo, "cannot create external slice");
  struct Remove {
    const std::string& name;
    ~Remove() { ::unlink(name.c_str()); }
  } remove{temp};
  std::vector<std::byte> buffer(1U << 20U);
  // Hash the same buffers we copy, including all gaps and unselected rows
  // in the source digest. A second read could see different bytes.
  base::Sha256 source_hash, hash;
  std::uint64_t cursor = 0;
  auto emit = [&](std::span<const std::byte> bytes) {
    hash.Update(bytes);
    while (!bytes.empty()) {
      auto n = ::write(file.get(), bytes.data(), bytes.size());
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      bytes = bytes.subspan(static_cast<std::size_t>(n));
    }
    return true;
  };
  auto consume = [&](std::uint64_t end, bool keep) {
    while (cursor < end) {
      auto want = std::min<std::uint64_t>(buffer.size(), end - cursor);
      auto n = ::pread(input.get(), buffer.data(), want, static_cast<off_t>(cursor));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      auto bytes = std::span(buffer).first(static_cast<std::size_t>(n));
      source_hash.Update(bytes);
      if (keep && !emit(bytes)) return false;
      cursor += bytes.size();
    }
    return true;
  };
  auto copy = [&](std::uint64_t offset, std::uint64_t stride) {
    auto start = offset + segment.first_row * stride;
    if (!consume(start, false) || !consume(start + segment.valid_rows * stride, true)) return false;
    auto padding = (ref.rows - segment.valid_rows) * stride;
    std::fill_n(buffer.begin(), std::min<std::uint64_t>(padding, buffer.size()), std::byte{});
    while (padding) {
      auto n = std::min<std::uint64_t>(padding, buffer.size());
      if (!emit(std::span(buffer).first(n))) return false;
      padding -= n;
    }
    return true;
  };
  const bool scales_first = global.scale_offset < global.row_data_offset;
  if (scales_first) {
    ref.scale_offset = 0;
    ref.row_data_offset = ref.scale_bytes;
  }
  if ((scales_first && !copy(global.scale_offset, ref.scale_row_bytes)) ||
      !copy(global.row_data_offset, ref.data_row_bytes) ||
      (!scales_first && !copy(global.scale_offset, ref.scale_row_bytes)) ||
      !consume(global.file_bytes.value(), false))
    return Fail(Rule::kIo, "cannot copy external table slice");
  if (source_hash.Finish() != global.file_sha256)
    return Fail(Rule::kContainer, "external engram shard SHA-256 mismatch");
  auto sync = [](int fd) {
    while (::fsync(fd) != 0)
      if (errno != EINTR) return false;
    return true;
  };
  if (!sync(file.get())) return Fail(Rule::kIo, "cannot sync external slice file");
  ref.file_sha256 = hash.Finish();
  segment.sha256 = ref.file_sha256;
  auto path = artifact::SharedExternalTablePath(store, ref.file_sha256);
  // The import lock serializes this check with publication and rollback.
  struct stat existing{};
  const bool absent = created && ::lstat(path.c_str(), &existing) != 0;
  if (absent && errno != ENOENT) return Fail(Rule::kIo, "cannot inspect external table slice");
  if (::rename(temp.c_str(), path.c_str()) != 0)
    return Fail(Rule::kIo, "cannot publish external table slice");
  if (absent) created->push_back(path);
  artifact::FileDescriptor dir(::open(directory.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC));
  if (!dir.valid() || !sync(dir.get())) return Fail(Rule::kIo, "cannot sync external table slice");
  return ref;
}
}  // namespace llmp::import
