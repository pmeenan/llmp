// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native Hugging Face Hub HTTP/HTTPS client using libcurl (D-114; slice M5-09).
// Linked ONLY into the `llmp` CLI and install job, never `llmp-runtime`.

#ifndef LLMP_INSTALL_HF_CLIENT_H_
#define LLMP_INSTALL_HF_CLIENT_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::install {

struct HfFileEntry {
  std::string path;
  std::uint64_t size = 0;
  std::string git_oid;
  bool lfs = false;
  std::optional<std::string> sha256;  // set by Hub for LFS files
};

struct HfRevisionInfo {
  std::string repo;
  std::string requested;
  std::string commit;
  std::string last_modified;
  std::string gated;  // "false", "auto", or "manual"
  bool is_private = false;
  std::string license;
  std::string pipeline_tag;
  std::string library_name;
  std::vector<std::string> tags;
  std::vector<HfFileEntry> files;
};

struct HfClientOptions {
  std::string endpoint = "https://huggingface.co";
  std::optional<std::string> token;  // never logged or placed on argv
  long connect_timeout_seconds = 30;
  long low_speed_limit = 1024;
  long low_speed_time = 60;
  std::uint32_t max_retries = 8;
};

// Validates `<org>/<name>` per docs/model-archive.md.
bool IsValidRepoId(std::string_view repo);

// Validates a repository-relative file path per docs/model-archive.md.
bool IsValidArchiveRelativePath(std::string_view path);

// Parses `<org>/<repo>[@<rev>]`. Default revision is "main".
struct ParsedRepoSpec {
  std::string repo;
  std::string revision;
};
std::expected<ParsedRepoSpec, std::string> ParseRepoSpec(std::string_view spec);

class HfClient {
 public:
  explicit HfClient(HfClientOptions options);
  ~HfClient();

  HfClient(const HfClient&) = delete;
  HfClient& operator=(const HfClient&) = delete;

  // Queries `<endpoint>/api/models/<repo>/revision/<rev>?blobs=true` and
  // validates all file paths and commit identity.
  std::expected<HfRevisionInfo, std::string> FetchRevision(std::string_view repo,
                                                           std::string_view rev) const;

  // Downloads `file` from `rev` into `partial_path` (resuming with HTTP Range
  // if `partial_path` already holds a prefix), hashing inline (SHA-256 and Git
  // blob OID), verifying exact size and hash, flushing, and atomically renaming
  // to `final_path`. Returns the verified lowercase hex SHA-256 of the file.
  // On hash or size mismatch, deletes `partial_path` and returns an error.
  std::expected<std::string, std::string> DownloadFile(
      const HfRevisionInfo& rev, const HfFileEntry& file, const std::filesystem::path& partial_path,
      const std::filesystem::path& final_path,
      const std::function<void(std::uint64_t done, std::uint64_t total)>& progress = nullptr) const;

 private:
  HfClientOptions options_;
};

}  // namespace llmp::install

#endif  // LLMP_INSTALL_HF_CLIENT_H_
