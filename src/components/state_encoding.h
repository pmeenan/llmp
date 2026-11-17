// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_COMPONENTS_STATE_ENCODING_H_
#define LLMP_COMPONENTS_STATE_ENCODING_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>

#include "format/encoding.h"
#include "spec/spec.h"

namespace llmp::components {

// The KV cache encodings an alias may select (`kv_cache_encoding`, D-117):
// "f16" (the default, exact contract), and the lossy opt-ins "q8_0" and
// "q4_0" (GGML block layouts). Each component that declares kv_encoding lists
// the subset its kernels take; any other choice refuses at construction.
std::optional<format::Encoding> KvCacheEncodingOf(std::string_view name);
std::string_view KvCacheEncodingName(format::Encoding encoding);

// Additional retained parameter storage and serial validation scratch. No
// mutation or inventory allocation. The caller admits this before Apply.
std::expected<std::uint64_t, std::string> KvCacheEncodingBytes(const spec::ModelSpec& model,
                                                               format::Encoding encoding);

// An alias-wide choice for an already owned, validated source spec. This does
// not replace spec/component validation. F16 preserves the
// default spec bytes. Any component declaring a kv_encoding parameter receives
// the selected quantized encoding's name ("q8_0" or "q4_0"), while components
// without kv_encoding are left unchanged; a component whose choices lack it
// refuses the whole transform (never a per-component fallback). Encoding
// eligibility precedes mutation. The caller retains the quoted metadata
// allowance for the transformed spec's lifetime.
std::expected<void, std::string> ApplyKvCacheEncoding(spec::ModelSpec& model,
                                                      format::Encoding encoding,
                                                      std::uint64_t metadata_bytes);

// The source spec a quantized ApplyKvCacheEncoding was applied to: `model`
// with every component's "q8_0" or "q4_0" kv_encoding parameter removed. Stored specs carry
// no kv_encoding (F16 is its absence), so this is the admitted spec whose
// identity numerical grants bind to (runtime AdmittedNumerics). A copy of
// the spec, within the caller's temporary spec allowance.
spec::ModelSpec WithoutKvCacheEncoding(const spec::ModelSpec& model);

}  // namespace llmp::components
#endif  // LLMP_COMPONENTS_STATE_ENCODING_H_
