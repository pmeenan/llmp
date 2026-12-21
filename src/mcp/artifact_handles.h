// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Bounded, TTL-evicted in-memory artifact handle store for MCP media payloads.
// Keeps MCP tool responses compact by returning short handles ("art_<hex>")
// instead of multi-megabyte inline base64 blobs, while allowing bounded chunk
// retrieval (get_artifact) and handle reuse across tool calls.

#ifndef LLMP_MCP_ARTIFACT_HANDLES_H_
#define LLMP_MCP_ARTIFACT_HANDLES_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llmp::mcp {

constexpr std::string_view kArtifactHandlePrefix = "art_";
constexpr std::string_view kArtifactUriPrefix = "llmp-artifact://";

struct ArtifactLimits {
  std::size_t max_total_bytes = std::size_t{64} << 20U;  // 64 MiB
  std::size_t max_entry_bytes = std::size_t{32} << 20U;  // 32 MiB
  std::size_t max_entries = 256;
  std::chrono::seconds ttl = std::chrono::minutes(15);
  std::size_t default_chunk_bytes = std::size_t{192} << 10U;  // ~256 KiB base64
};

struct ArtifactMeta {
  std::string handle;
  std::string mime_type;
  std::string filename;
  std::size_t byte_size = 0;
  std::int64_t expires_at_unix = 0;
};

struct ArtifactSlice {
  ArtifactMeta meta;
  std::size_t offset = 0;
  std::vector<std::uint8_t> bytes;
  bool has_more = false;
  std::size_t next_offset = 0;
};

struct ArtifactStats {
  std::size_t entry_count = 0;
  std::size_t total_bytes = 0;
  std::size_t evicted_count = 0;
};

struct ResolvedMedia {
  std::string data_or_uri;  // data URI or raw base64 suitable for /v1/* payloads
  std::string mime_type;
  bool from_handle = false;
};

// Returns true when `value` looks like a syntactically valid artifact handle
// (with or without the "llmp-artifact://" URI prefix).
bool IsArtifactHandleRef(std::string_view value);

// Strips an optional "llmp-artifact://" URI prefix and validates syntax.
std::optional<std::string_view> ExtractArtifactHandle(std::string_view value);

class ArtifactStore {
 public:
  using ClockFn = std::function<std::chrono::steady_clock::time_point()>;

  explicit ArtifactStore(ArtifactLimits limits = {}, ClockFn clock = nullptr);

  // Stores bytes and returns handle metadata. Evicts expired and oldest
  // entries to stay within configured byte/entry bounds. Fails if `bytes`
  // exceeds `max_entry_bytes` or entropy generation fails.
  std::expected<ArtifactMeta, std::string> Put(std::span<const std::uint8_t> bytes,
                                               std::string_view mime_type,
                                               std::string_view filename = {});

  // Reads the entire stored payload for `handle` (refreshing recency).
  std::expected<std::pair<ArtifactMeta, std::vector<std::uint8_t>>, std::string> GetFull(
      std::string_view handle);

  // Reads a bounded slice starting at `offset`, capped at `max_bytes`
  // (defaults to `limits.default_chunk_bytes`).
  std::expected<ArtifactSlice, std::string> GetSlice(std::string_view handle,
                                                     std::size_t offset = 0,
                                                     std::size_t max_bytes = 0);

  // Removes `handle` if present. Returns true when an entry was removed.
  bool Remove(std::string_view handle);

  // Drops all expired entries immediately.
  std::size_t PurgeExpired();

  // Returns current occupancy statistics after purging expired entries.
  ArtifactStats Stats();

  const ArtifactLimits& limits() const noexcept { return limits_; }

 private:
  struct Entry {
    std::string handle;
    std::string mime_type;
    std::string filename;
    std::vector<std::uint8_t> bytes;
    std::chrono::steady_clock::time_point expires_at;
    std::chrono::steady_clock::time_point last_used;
    std::int64_t expires_at_unix = 0;
  };

  std::chrono::steady_clock::time_point Now() const;
  std::size_t PurgeExpiredLocked(std::chrono::steady_clock::time_point now);
  void EvictToFitLocked(std::size_t incoming_bytes);
  void EraseLocked(std::unordered_map<std::string, Entry>::iterator it);

  ArtifactLimits limits_;
  ClockFn clock_;
  std::mutex mutex_;
  std::unordered_map<std::string, Entry> entries_;
  std::deque<std::string> lru_order_;  // front = oldest, back = most recent
  std::size_t total_bytes_ = 0;
  std::size_t evicted_count_ = 0;
};

// Resolves a media reference supplied to an MCP tool:
// - If `value` is an artifact handle ("art_..." or "llmp-artifact://art_..."),
//   loads it from `store` and returns a data URI ("data:<mime>;base64,...").
// - If `value` is already a "data:" URI or raw base64 string, returns it as-is.
std::expected<ResolvedMedia, std::string> ResolveMediaRef(std::string_view value,
                                                          ArtifactStore* store,
                                                          std::string_view default_mime = {});

}  // namespace llmp::mcp

#endif  // LLMP_MCP_ARTIFACT_HANDLES_H_
