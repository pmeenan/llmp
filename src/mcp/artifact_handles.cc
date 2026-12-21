// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "mcp/artifact_handles.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/media.h"
#include "platform/sockets.h"

namespace llmp::mcp {
namespace {

constexpr std::size_t kHandleRandomBytes = 16;  // 128-bit unguessable handle
constexpr std::size_t kHandleHexLen = kHandleRandomBytes * 2;
constexpr char kHexDigits[] = "0123456789abcdef";

bool IsLowerHex(char c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

std::string MakeRandomHandle() {
  std::array<std::byte, kHandleRandomBytes> rand_bytes{};
  if (!platform::FillRandom(rand_bytes)) {
    return {};
  }
  std::string out;
  out.reserve(kArtifactHandlePrefix.size() + kHandleHexLen);
  out.append(kArtifactHandlePrefix);
  for (std::byte b : rand_bytes) {
    const auto v = static_cast<unsigned int>(b);
    out.push_back(kHexDigits[(v >> 4U) & 0x0FU]);
    out.push_back(kHexDigits[v & 0x0FU]);
  }
  return out;
}

std::int64_t ComputeUnixExpiry(std::chrono::seconds ttl) {
  const auto now_sys = std::chrono::system_clock::now();
  return std::chrono::duration_cast<std::chrono::seconds>((now_sys + ttl).time_since_epoch())
      .count();
}

std::string_view MimeFromDataUri(std::string_view uri) {
  if (!uri.starts_with("data:")) return {};
  const std::string_view rest = uri.substr(5);
  const std::size_t cut = rest.find_first_of(";,");
  if (cut == std::string_view::npos) return {};
  return rest.substr(0, cut);
}

}  // namespace

std::optional<std::string_view> ExtractArtifactHandle(std::string_view value) {
  if (value.starts_with(kArtifactUriPrefix)) {
    value.remove_prefix(kArtifactUriPrefix.size());
  }
  if (!value.starts_with(kArtifactHandlePrefix)) {
    return std::nullopt;
  }
  const std::string_view hex = value.substr(kArtifactHandlePrefix.size());
  if (hex.size() != kHandleHexLen) {
    return std::nullopt;
  }
  if (!std::ranges::all_of(hex, IsLowerHex)) {
    return std::nullopt;
  }
  return value;
}

bool IsArtifactHandleRef(std::string_view value) {
  return ExtractArtifactHandle(value).has_value();
}

ArtifactStore::ArtifactStore(ArtifactLimits limits, ClockFn clock)
    : limits_(limits), clock_(std::move(clock)) {}

std::chrono::steady_clock::time_point ArtifactStore::Now() const {
  return clock_ ? clock_() : std::chrono::steady_clock::now();
}

void ArtifactStore::EraseLocked(std::unordered_map<std::string, Entry>::iterator it) {
  const std::string key = it->first;
  total_bytes_ -= it->second.bytes.size();
  entries_.erase(it);
  std::erase(lru_order_, key);
}

std::size_t ArtifactStore::PurgeExpiredLocked(std::chrono::steady_clock::time_point now) {
  std::size_t removed = 0;
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (now >= it->second.expires_at) {
      const std::string key = it->first;
      total_bytes_ -= it->second.bytes.size();
      it = entries_.erase(it);
      std::erase(lru_order_, key);
      ++evicted_count_;
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}

void ArtifactStore::EvictToFitLocked(std::size_t incoming_bytes) {
  while (!lru_order_.empty() && (entries_.size() >= limits_.max_entries ||
                                 total_bytes_ + incoming_bytes > limits_.max_total_bytes)) {
    const std::string oldest = lru_order_.front();
    lru_order_.pop_front();
    auto it = entries_.find(oldest);
    if (it != entries_.end()) {
      total_bytes_ -= it->second.bytes.size();
      entries_.erase(it);
      ++evicted_count_;
    }
  }
}

std::expected<ArtifactMeta, std::string> ArtifactStore::Put(std::span<const std::uint8_t> bytes,
                                                            std::string_view mime_type,
                                                            std::string_view filename) {
  if (bytes.size() > limits_.max_entry_bytes) {
    return std::unexpected(std::format("artifact size ({} bytes) exceeds max_entry_bytes ({})",
                                       bytes.size(), limits_.max_entry_bytes));
  }
  if (bytes.size() > limits_.max_total_bytes) {
    return std::unexpected(std::format("artifact size ({} bytes) exceeds max_total_bytes ({})",
                                       bytes.size(), limits_.max_total_bytes));
  }
  std::string handle = MakeRandomHandle();
  if (handle.empty()) {
    return std::unexpected("failed to generate random artifact handle");
  }

  const auto now = Now();
  const std::string clean_mime =
      mime_type.empty() ? "application/octet-stream" : std::string(mime_type);
  const std::int64_t exp_unix = ComputeUnixExpiry(limits_.ttl);

  std::scoped_lock lock(mutex_);
  PurgeExpiredLocked(now);
  EvictToFitLocked(bytes.size());

  Entry entry{
      .handle = handle,
      .mime_type = clean_mime,
      .filename = std::string(filename),
      .bytes = std::vector<std::uint8_t>(bytes.begin(), bytes.end()),
      .expires_at = now + limits_.ttl,
      .last_used = now,
      .expires_at_unix = exp_unix,
  };
  total_bytes_ += entry.bytes.size();
  lru_order_.push_back(handle);
  entries_.emplace(handle, std::move(entry));

  return ArtifactMeta{
      .handle = std::move(handle),
      .mime_type = clean_mime,
      .filename = std::string(filename),
      .byte_size = bytes.size(),
      .expires_at_unix = exp_unix,
  };
}

std::expected<std::pair<ArtifactMeta, std::vector<std::uint8_t>>, std::string>
ArtifactStore::GetFull(std::string_view handle) {
  const auto normalized = ExtractArtifactHandle(handle);
  if (!normalized) {
    return std::unexpected("invalid artifact handle format");
  }
  const auto now = Now();
  std::scoped_lock lock(mutex_);
  PurgeExpiredLocked(now);

  auto it = entries_.find(std::string(*normalized));
  if (it == entries_.end()) {
    return std::unexpected(std::format("artifact '{}' not found or expired", *normalized));
  }
  it->second.last_used = now;
  std::erase(lru_order_, it->first);
  lru_order_.push_back(it->first);

  ArtifactMeta meta{
      .handle = it->second.handle,
      .mime_type = it->second.mime_type,
      .filename = it->second.filename,
      .byte_size = it->second.bytes.size(),
      .expires_at_unix = it->second.expires_at_unix,
  };
  return std::pair{std::move(meta), it->second.bytes};
}

std::expected<ArtifactSlice, std::string> ArtifactStore::GetSlice(std::string_view handle,
                                                                  std::size_t offset,
                                                                  std::size_t max_bytes) {
  const auto normalized = ExtractArtifactHandle(handle);
  if (!normalized) {
    return std::unexpected("invalid artifact handle format");
  }
  const std::size_t cap = max_bytes == 0 ? limits_.default_chunk_bytes
                                         : std::min(max_bytes, limits_.default_chunk_bytes);
  const auto now = Now();
  std::scoped_lock lock(mutex_);
  PurgeExpiredLocked(now);

  auto it = entries_.find(std::string(*normalized));
  if (it == entries_.end()) {
    return std::unexpected(std::format("artifact '{}' not found or expired", *normalized));
  }
  it->second.last_used = now;
  std::erase(lru_order_, it->first);
  lru_order_.push_back(it->first);

  const std::size_t total = it->second.bytes.size();
  if (offset > total) {
    return std::unexpected(
        std::format("offset {} exceeds artifact size {}", offset, total));
  }
  const std::size_t count = std::min(cap, total - offset);
  const std::size_t next = offset + count;
  ArtifactSlice slice{
      .meta =
          ArtifactMeta{
              .handle = it->second.handle,
              .mime_type = it->second.mime_type,
              .filename = it->second.filename,
              .byte_size = total,
              .expires_at_unix = it->second.expires_at_unix,
          },
      .offset = offset,
      .bytes = std::vector<std::uint8_t>(
          it->second.bytes.begin() + static_cast<std::ptrdiff_t>(offset),
          it->second.bytes.begin() + static_cast<std::ptrdiff_t>(next)),
      .has_more = next < total,
      .next_offset = next,
  };
  return slice;
}

bool ArtifactStore::Remove(std::string_view handle) {
  const auto normalized = ExtractArtifactHandle(handle);
  if (!normalized) return false;
  std::scoped_lock lock(mutex_);
  auto it = entries_.find(std::string(*normalized));
  if (it == entries_.end()) return false;
  EraseLocked(it);
  return true;
}

std::size_t ArtifactStore::PurgeExpired() {
  const auto now = Now();
  std::scoped_lock lock(mutex_);
  return PurgeExpiredLocked(now);
}

ArtifactStats ArtifactStore::Stats() {
  const auto now = Now();
  std::scoped_lock lock(mutex_);
  PurgeExpiredLocked(now);
  return ArtifactStats{
      .entry_count = entries_.size(),
      .total_bytes = total_bytes_,
      .evicted_count = evicted_count_,
  };
}

std::expected<ResolvedMedia, std::string> ResolveMediaRef(std::string_view value,
                                                          ArtifactStore* store,
                                                          std::string_view default_mime) {
  if (value.empty()) {
    return std::unexpected("media reference must not be empty");
  }
  if (auto handle = ExtractArtifactHandle(value)) {
    if (store == nullptr) {
      return std::unexpected("artifact handle store is not available");
    }
    auto loaded = store->GetFull(*handle);
    if (!loaded) {
      return std::unexpected(loaded.error());
    }
    const std::string mime =
        loaded->first.mime_type.empty() ? std::string(default_mime) : loaded->first.mime_type;
    const std::string b64 = base::Base64Encode(loaded->second);
    return ResolvedMedia{
        .data_or_uri =
            std::format("data:{};base64,{}", mime.empty() ? "application/octet-stream" : mime, b64),
        .mime_type = mime,
        .from_handle = true,
    };
  }
  if (value.starts_with("data:")) {
    return ResolvedMedia{
        .data_or_uri = std::string(value),
        .mime_type = std::string(MimeFromDataUri(value)),
        .from_handle = false,
    };
  }
  return ResolvedMedia{
      .data_or_uri = std::string(value),
      .mime_type = std::string(default_mime),
      .from_handle = false,
  };
}

}  // namespace llmp::mcp
