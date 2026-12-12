// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// HMAC-SHA256 signing and verification for reasoning/thinking blocks (D-043, D-046, D-047).
//
// Signatures carry llmpalooza's identity and `surface::kReasoningSignatureVersion`
// (version 1) and are bound to (principal_scope, conversation/model scope, content)
// using a runtime ephemeral secret (or configured key). Any signature of an unknown
// version, foreign provider, different scope, or tampered content fails verification.

#ifndef LLMP_RUNTIME_REASONING_SIG_H_
#define LLMP_RUNTIME_REASONING_SIG_H_

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace llmp::runtime::api {

// Filename of the persisted 0600 32-byte signing key beneath
// `<spill_dir>/conversations/` (D-105 restart continuity).
inline constexpr std::string_view kReasoningSigKeyFilename = ".reasoning_sig_key";

struct ReasoningSigContext {
  std::string_view principal_scope;
  std::string_view conversation_scope;
};

// Builds a canonical conversation/model scope string from model and optional
// session identifier (length-delimited so fields cannot collide).
std::string MakeConversationScope(std::string_view model, std::string_view session_id = {});

// Signs a reasoning/thinking block and returns an opaque signature carrying
// llmpalooza's identity and kReasoningSignatureVersion:
//   "llmp.rsig.v1.<64-hex-hmac-sha256>"
std::string SignReasoningBlock(const ReasoningSigContext& ctx, std::string_view content,
                               std::span<const std::uint8_t> secret_override = {});

// Verifies an opaque reasoning block signature in constant time.
// Returns true only when prefix, version, hex encoding, and HMAC-SHA256 match.
bool VerifyReasoningBlock(const ReasoningSigContext& ctx, std::string_view content,
                          std::string_view signature,
                          std::span<const std::uint8_t> secret_override = {});

// Configures a process-wide signing key (empty reverts to the process-ephemeral
// random secret). Thread-safe.
void SetReasoningSigningKey(std::span<const std::uint8_t> key);

// Loads or creates a persistent 0600 32-byte binary signing key at
// `<spill_dir>/conversations/.reasoning_sig_key` and installs it via
// SetReasoningSigningKey() so reasoning signatures remain verifiable across
// service restarts (D-105).
std::expected<void, std::string> InitPersistentReasoningSigningKey(
    const std::filesystem::path& spill_dir);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_REASONING_SIG_H_
