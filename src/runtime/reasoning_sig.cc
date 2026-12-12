// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/reasoning_sig.h"

#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "base/check.h"
#include "base/sha256.h"
#include "base/surface_versions.h"
#include "platform/kept_files.h"
#include "platform/sockets.h"

namespace llmp::runtime::api {
namespace {

const std::array<std::uint8_t, 32>& EphemeralReasoningSecret() {
  static const std::array<std::uint8_t, 32> secret = [] {
    std::array<std::uint8_t, 32> out{};
    const bool ok = platform::FillRandom(std::as_writable_bytes(std::span(out)));
    base::Check(ok, "failed to generate ephemeral reasoning signing secret");
    return out;
  }();
  return secret;
}

std::mutex& ConfiguredKeyMutex() {
  static std::mutex mu;
  return mu;
}

std::vector<std::uint8_t>& ConfiguredKeyStorage() {
  static std::vector<std::uint8_t> key;
  return key;
}

std::array<std::uint8_t, 64> NormalizeHmacKey(std::span<const std::uint8_t> raw_key) {
  std::array<std::uint8_t, 64> block{};
  if (raw_key.size() > 64) {
    const base::Sha256Digest hashed =
        base::Sha256().Update(std::as_bytes(raw_key)).Finish();
    for (std::size_t i = 0; i < hashed.size(); ++i) {
      block[i] = hashed[i];
    }
  } else {
    for (std::size_t i = 0; i < raw_key.size(); ++i) {
      block[i] = raw_key[i];
    }
  }
  return block;
}

std::array<std::uint8_t, 64> ActiveHmacKey(std::span<const std::uint8_t> secret_override) {
  if (!secret_override.empty()) {
    return NormalizeHmacKey(secret_override);
  }
  {
    const std::scoped_lock lock(ConfiguredKeyMutex());
    const auto& configured = ConfiguredKeyStorage();
    if (!configured.empty()) {
      return NormalizeHmacKey(configured);
    }
  }
  return NormalizeHmacKey(EphemeralReasoningSecret());
}

void UpdateU32Le(base::Sha256& h, std::uint32_t v) {
  const std::array<std::byte, 4> bytes = {
      static_cast<std::byte>(v & 0xFFU),
      static_cast<std::byte>((v >> 8U) & 0xFFU),
      static_cast<std::byte>((v >> 16U) & 0xFFU),
      static_cast<std::byte>((v >> 24U) & 0xFFU),
  };
  h.Update(bytes);
}

void UpdateLenPrefixed(base::Sha256& h, std::string_view s) {
  const auto len = static_cast<std::uint64_t>(s.size());
  const std::array<std::byte, 8> bytes = {
      static_cast<std::byte>(len & 0xFFU),
      static_cast<std::byte>((len >> 8U) & 0xFFU),
      static_cast<std::byte>((len >> 16U) & 0xFFU),
      static_cast<std::byte>((len >> 24U) & 0xFFU),
      static_cast<std::byte>((len >> 32U) & 0xFFU),
      static_cast<std::byte>((len >> 40U) & 0xFFU),
      static_cast<std::byte>((len >> 48U) & 0xFFU),
      static_cast<std::byte>((len >> 56U) & 0xFFU),
  };
  h.Update(bytes);
  h.Update(s);
}

base::Sha256Digest ComputeMac(const ReasoningSigContext& ctx, std::string_view content,
                              std::span<const std::uint8_t> secret_override) {
  const std::array<std::uint8_t, 64> key = ActiveHmacKey(secret_override);
  std::array<std::byte, 64> ipad{};
  std::array<std::byte, 64> opad{};
  for (std::size_t i = 0; i < 64; ++i) {
    ipad[i] = static_cast<std::byte>(key[i] ^ 0x36U);
    opad[i] = static_cast<std::byte>(key[i] ^ 0x5CU);
  }
  base::Sha256 inner;
  inner.Update(ipad);
  inner.Update("llmp.reasoning.sig");
  UpdateU32Le(inner, surface::kReasoningSignatureVersion);
  UpdateLenPrefixed(inner, ctx.principal_scope);
  UpdateLenPrefixed(inner, ctx.conversation_scope);
  UpdateLenPrefixed(inner, content);
  const base::Sha256Digest inner_digest = inner.Finish();

  base::Sha256 outer;
  outer.Update(opad);
  outer.Update(std::as_bytes(std::span(inner_digest)));
  return outer.Finish();
}

int HexNibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  return -1;
}

bool DecodeHexDigest(std::string_view hex, base::Sha256Digest& out) {
  if (hex.size() != 64) return false;
  for (std::size_t i = 0; i < 32; ++i) {
    const int hi = HexNibble(hex[2 * i]);
    const int lo = HexNibble(hex[(2 * i) + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<std::uint8_t>((static_cast<unsigned>(hi) << 4U) |
                                       static_cast<unsigned>(lo));
  }
  return true;
}

bool ConstantTimeEqual(const base::Sha256Digest& a, const base::Sha256Digest& b) {
  std::uint8_t diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff |= static_cast<std::uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0;
}

std::string SignaturePrefix() {
  return std::format("llmp.rsig.v{}.", surface::kReasoningSignatureVersion);
}

}  // namespace

std::string MakeConversationScope(std::string_view model, std::string_view session_id) {
  return std::format("{}:{}:{}:{}", model.size(), model, session_id.size(), session_id);
}

std::string SignReasoningBlock(const ReasoningSigContext& ctx, std::string_view content,
                               std::span<const std::uint8_t> secret_override) {
  const base::Sha256Digest mac = ComputeMac(ctx, content, secret_override);
  return SignaturePrefix() + base::ToHex(mac);
}

bool VerifyReasoningBlock(const ReasoningSigContext& ctx, std::string_view content,
                          std::string_view signature,
                          std::span<const std::uint8_t> secret_override) {
  const std::string prefix = SignaturePrefix();
  if (!signature.starts_with(prefix)) return false;
  const std::string_view hex = signature.substr(prefix.size());
  base::Sha256Digest provided{};
  if (!DecodeHexDigest(hex, provided)) return false;
  const base::Sha256Digest expected = ComputeMac(ctx, content, secret_override);
  return ConstantTimeEqual(provided, expected);
}

void SetReasoningSigningKey(std::span<const std::uint8_t> key) {
  const std::scoped_lock lock(ConfiguredKeyMutex());
  ConfiguredKeyStorage().assign(key.begin(), key.end());
}

std::expected<void, std::string> InitPersistentReasoningSigningKey(
    const std::filesystem::path& spill_dir) {
  if (spill_dir.empty()) {
    return std::unexpected("spill directory is empty");
  }
  struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f) : fd(f) {}
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ~ScopedFd() {
      if (fd >= 0) (void)::close(fd);
    }
  };
  constexpr std::size_t kKeyBytes = 32;
  const std::string spill_str = spill_dir.string();
  auto spill_fd = platform::OpenPrivateDirectory(-1, spill_str.c_str());
  if (!spill_fd) {
    return std::unexpected(std::format("open {}: {}", spill_str,
                                       std::system_category().message(spill_fd.error())));
  }
  const ScopedFd spill_guard(*spill_fd);
  auto conv_fd = platform::OpenPrivateDirectory(*spill_fd, "conversations");
  if (!conv_fd) {
    return std::unexpected(std::format("open {}/conversations: {}", spill_str,
                                       std::system_category().message(conv_fd.error())));
  }
  const ScopedFd conv_guard(*conv_fd);
  const std::string key_name(kReasoningSigKeyFilename);
  auto existing = platform::ReadPrivateFile(*conv_fd, key_name.c_str(), kKeyBytes + 1);
  if (existing) {
    if (existing->size() != kKeyBytes) {
      return std::unexpected(std::format("{}/conversations/{}: expected {} bytes, found {}",
                                         spill_str, key_name, kKeyBytes, existing->size()));
    }
    std::array<std::uint8_t, kKeyBytes> key{};
    for (std::size_t i = 0; i < kKeyBytes; ++i) {
      key[i] = static_cast<std::uint8_t>((*existing)[i]);
    }
    SetReasoningSigningKey(key);
    return {};
  }
  if (existing.error() != ENOENT) {
    return std::unexpected(std::format("read {}/conversations/{}: {}", spill_str, key_name,
                                       std::system_category().message(existing.error())));
  }
  std::array<std::uint8_t, kKeyBytes> key{};
  if (!platform::FillRandom(std::as_writable_bytes(std::span(key)))) {
    return std::unexpected("failed to generate random reasoning signing key");
  }
  const std::string_view key_view(reinterpret_cast<const char*>(key.data()), key.size());
  if (auto written = platform::ReplacePrivateFile(*conv_fd, key_name.c_str(), key_view); !written) {
    return std::unexpected(std::format("write {}/conversations/{}: {}", spill_str, key_name,
                                       std::system_category().message(written.error())));
  }
  SetReasoningSigningKey(key);
  return {};
}

}  // namespace llmp::runtime::api
