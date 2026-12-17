// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What the runtime's durable records share (D-105's kept conversations,
// runtime/kept_record.h; D-055's spill manifest, runtime/spill_store.h):
// strict JSON objects written whole, sealed with the XXH3-128 of their text
// as a final `"digest"` member (a corruption and consistency check, not a
// MAC), and read back member by member with every field's type checked.
// Vendor-free and host-only.

#ifndef LLMP_RUNTIME_DURABLE_RECORD_H_
#define LLMP_RUNTIME_DURABLE_RECORD_H_

#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

#include "base/json.h"
#include "base/xxh3.h"

namespace llmp::runtime::durable {

// `,"digest":"` + 32 hex digits + `"}`: what Seal appends in place of the
// closing brace.
inline constexpr std::string_view kDigestKey = R"(,"digest":")";
inline constexpr std::size_t kSuffixBytes = kDigestKey.size() + 32 + 2;

// `object` is a whole JSON object ending in '}': its digest is appended as
// its last member.
void Seal(std::string& object);
// Whether `text` ends with a digest member (Seal's suffix).
bool HasSeal(std::string_view text);
// The text's seal checked against its contents; an error saying how not.
std::expected<void, std::string> CheckSeal(std::string_view text);

void AppendNumber(std::uint64_t value, std::string& out);
void AppendSigned(std::int64_t value, std::string& out);
void AppendKey(std::string_view key, std::string& out);  // `"key":`

// 32 lower-case hexadecimal digits.
std::optional<base::Xxh3Digest> ParseDigest(std::string_view hex);
// A non-negative integer JSON number in 64 bits.
std::optional<std::uint64_t> Unsigned(base::json::Value value);
// The member `key` of an object (the object itself if absent, which no
// typed reader accepts).
base::json::Value At(base::json::Value object, std::string_view key);
// Whether `value` is an object whose keys are exactly `keys`, in order.
bool HasExactly(base::json::Value value, std::initializer_list<std::string_view> keys);

}  // namespace llmp::runtime::durable

#endif  // LLMP_RUNTIME_DURABLE_RECORD_H_
