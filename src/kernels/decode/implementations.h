// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The decode module's entries in the implementation registry (D-053,
// D-108; execution/registry.h), CUDA builds only: every template over
// every decoder that supports its arithmetic, named
//
//   llmp.decode.<template>.<encoding>.<layout>
//
// with template one of vector, vector_glu, matrix, matrix_fma, grouped
// and rows (products.h), and for a GLU over two decoders
// llmp.decode.vector_glu.<gate encoding>.<gate layout>.<up encoding>.<up layout>.
// Each declares its capability: the IR operation (vector, matrix and
// matrix_fma mul_mat; vector_glu fused.mul_mat_glu; grouped mul_mat_id;
// rows get_rows), operand 0 (and a GLU's 1) the weight in its encoding
// and layout, the input F32 dense and a grouped product's or a gather's
// ids I32 dense; rung kNative for BF16 and F16 weights and kOnChipDecode
// for every other encoding (on-chip decode to the device's F32 or BF16/F16
// matrix path, on devices with or without a native kernel for the
// encoding); no expansion; row-invariant and capturable. vector and
// vector_glu take 1 to 16 rows, matrix and matrix_fma 1 to
// kMaxMatrixRows; matrix and MMA grouped need BF16 mma.sync
// (sm_80 on); F32-only decoders expose matrix_fma and F32 grouped instead.
// K is a multiple of the decoder's segment, blocks and scale
// atoms (DecoderKMultiple). Each accepts only the device architectures the
// build has SASS for (CompiledFor), K below 2^30 and N below 2^31.
//
// Each identity covers llmpalooza's code in the module (a digest of every
// file in src/kernels/decode, written at build time, module_digest.cmake),
// the SDK, target, device architectures, build type and sanitizers, and a
// variant naming the kernel, its tiles and its decoder.

#ifndef LLMP_KERNELS_DECODE_IMPLEMENTATIONS_H_
#define LLMP_KERNELS_DECODE_IMPLEMENTATIONS_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "execution/registry.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"

namespace llmp::kernels::decode {

std::vector<execution::Implementation> Implementations();

// The digest of the module's own files, generated at build time.
std::string_view ModuleSourcesDigest();

std::string_view TemplateName(Template t);

// What a declaration names: its template and decoders (`up` is `gate`
// except for a GLU over two decoders), and for an affine vector or
// vector_glu, whether the tensor-core form is chosen by rows too
// (VectorPath::kAutoRows: the `.rows` declaration, not row-invariant, which
// every other plan prefers; D-092 verify plans keep the row-blind one).
struct Bound {
  Template tmpl = Template::kVector;
  DecoderId gate = DecoderId::kBf16Dense;
  DecoderId up = DecoderId::kBf16Dense;
  bool by_rows = false;
  // An NVFP4 vector or vector_glu's integer form (nvfp4_w4a8.h, XM8c): its
  // input quantized to int8 (the per-alias opt-in, `.w4a8`) or to the
  // declared W4A4 FP4 (`.w4a4`), the dp4a product over the weight's codes.
  // NOLINTNEXTLINE(readability-redundant-member-init) -- needed for designated initializers
  std::optional<W4A8Input> w4a8{};
  // FP8 dequant_gemm / dequant_gemm_glu declared W8A8 form (requires
  // execution::kDeclaredFp8Inputs in policy options; false keeps W8A16).
  bool fp8_w8a8 = false;
  bool operator==(const Bound&) const = default;
};
std::string ImplementationName(const Bound& bound);

// The declaration `implementation` names, refused unless this module
// declares it, identity and all.
std::expected<Bound, std::string> Bind(const execution::Implementation& implementation);

// Whether this build has SASS or forward-compatible PTX that runs on a device
// of architecture `arch` (CUDA's major · 10 + minor). When
// `required_image_features` is non-zero, the matching compiled image must also
// advertise those `execution::Feature` bits (e.g. `kHwFp8` for FP8 MMA).
bool CompiledFor(std::uint32_t arch, std::uint32_t required_image_features = 0U);

// Whether this build's SM120-family CUTLASS unit (llmp_decode_cutlass) has
// SASS for `arch`.
bool CompiledForBlockScaledMma(std::uint32_t arch);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_IMPLEMENTATIONS_H_
