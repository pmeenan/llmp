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
// "f16" (the default, exact contract), the lossy opt-ins "q8_0", "q4_0"
// (GGML block layouts), "fp8" (OCP E4M3), and the global-only hybrid 4-bit
// opt-ins "nvfp4" (GGML block_nvfp4, 36 B / 64 elems, unit super-scale 1.0)
// and "q4_1" (GGML block_q4_1, 20 B / 32 elems), which leave SWA layers
// (window > 0) in F16/BF16. Each component that declares kv_encoding lists
// the subset its kernels take; any other choice refuses at construction.
std::optional<format::Encoding> KvCacheEncodingOf(std::string_view name);
std::string_view KvCacheEncodingName(format::Encoding encoding);

// Additional retained parameter storage and serial validation scratch. No
// mutation or inventory allocation. The caller admits this before Apply.
std::expected<std::uint64_t, std::string> KvCacheEncodingBytes(const spec::ModelSpec& model,
                                                               format::Encoding encoding);

// An alias-wide choice for an already owned, validated source spec. This does
// not replace spec/component validation. F16 preserves the
// default spec bytes. Any target component declaring a kv_encoding parameter
// receives the selected quantized encoding's name ("q8_0", "q4_0", "fp8",
// "nvfp4", or "q4_1") unless it keeps no KV cache (`stateless = true`), uses
// a dedicated F16 injected ring (`cache = "injected"`), or is a sliding-window
// layer (`window > 0`) under a global-only encoding ("nvfp4"/"q4_1"). Preceding
// encoder stages and trailing drafter stages are left unchanged. Components
// without kv_encoding are left unchanged; a component whose choices lack the
// selected encoding refuses the whole transform (never a per-component fallback). Encoding
// eligibility precedes mutation. The caller retains the quoted metadata allowance for the
// transformed spec's lifetime.
std::expected<void, std::string> ApplyKvCacheEncoding(spec::ModelSpec& model,
                                                      format::Encoding encoding,
                                                      std::uint64_t metadata_bytes);

// The recurrent-state encodings an alias may select
// (`recurrent_state_encoding`, Q35-C8): "f32", "f16", or "q16_0" for every
// component declaring a state_encoding parameter (attention.gdn and
// attention.mamba2 recurrent states, computed in F32 by every kernel and
// rounded to it once a pass). The component's first choice is its default.
std::optional<format::Encoding> RecurrentStateEncodingOf(std::string_view name);
// The parameter bytes ApplyRecurrentStateEncoding may add (one parameter a
// declaring component); zero when no component declares it.
std::expected<std::uint64_t, std::string> RecurrentStateEncodingBytes(const spec::ModelSpec& model);
// Sets every declaring component's state_encoding to `encoding`'s name, or
// removes the parameter where `encoding` is the component's default (stored
// specs carry none, so the default leaves the spec's bytes unchanged). The
// caller has admitted RecurrentStateEncodingBytes. A component of the
// catalog that does not take the encoding refuses the whole transform.
std::expected<void, std::string> ApplyRecurrentStateEncoding(spec::ModelSpec& model,
                                                             format::Encoding encoding);

// The source spec ApplyKvCacheEncoding and ApplyRecurrentStateEncoding were
// applied to: `model` with every component's quantized ("q8_0", "q4_0",
// "fp8", "nvfp4", or "q4_1") kv_encoding parameter and every state_encoding
// parameter removed. Stored specs carry neither (F16 KV and the default state
// encoding are their absence), so this is the admitted spec whose identity
// numerical grants bind to (runtime AdmittedNumerics). A copy of the spec, within the caller's
// temporary spec allowance.
spec::ModelSpec WithoutKvCacheEncoding(const spec::ModelSpec& model);

}  // namespace llmp::components
#endif  // LLMP_COMPONENTS_STATE_ENCODING_H_
