// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// A Hugging Face checkpoint's quantization (D-108, D-109): recognized from
// config.json's `quantization_config` and ModelOpt's hf_quant_config.json,
// and applied to the safetensors reader's tensors by pairing each quantized
// weight's parts into one tensor format. Recognized and described, never
// relaid out: each part keeps its own bytes.
//
// Described: NVIDIA ModelOpt's NVFP4 (quant_algo NVFP4 or W4A16_NVFP4,
// group 16), MXFP8 (MXFP8, group 32) and MXFP4 (MXFP4, W4A16_MXFP4 or
// W4A8_MXFP4_FP8, group 32), alone or per module
// (MIXED_PRECISION with `quantized_layers`, as Qwen3.8 Flash Next's native
// checkpoint has). A weight `M.weight` with block scales `M.weight_scale`
// is quantized:
//
//   - NVFP4: M.weight U8 [N, K / 2] (two E2M1 codes a byte, value 2i in the
//     low nibble), M.weight_scale F8_E4M3 [N, K / 16], and when present
//     M.weight_scale_2 F32, BF16 or F16 with one value: the format {nvfp4, kSplit,
//     [K, N]} with a tensor scale, its parts kCodes, kBlockScales and
//     kTensorScale (a narrower source scalar is converted to F32 at import).
//     Without M.weight_scale_2, the nearest ancestor module
//     A with A.weight_scale_2 and no A.weight_scale gives the tensor scale
//     (a table stored as row shards under one scale, as Qwen3.8's n-gram
//     table): that tensor is the kTensorScale part of each such weight,
//     whose formats must then be equal;
//   - MXFP8: M.weight F8_E4M3 [N, K], M.weight_scale U8 or F8_E8M0
//     [N, K / 32]: {mxfp8, kSplit, [K, N]}, parts kCodes and kBlockScales.
//   - MXFP4: M.weight U8 [N, K / 2] (even-index E2M1 codes in the low
//     nibble, odd-index codes in the high nibble), M.weight_scale U8 or
//     F8_E8M0 [N, K / 32]: {mxfp4, kSplit, [K, N]}, parts kCodes and
//     kBlockScales. W4A8_MXFP4_FP8's input_scale remains a separate dense
//     source tensor, as it does for other ModelOpt algorithms.
//   - HF FineGrainedFP8 (`quant_method: fp8`, `weight_block_size: [rows, cols]`):
//     M.weight F8_E4M3 [N,K] and M.weight_scale_inv F32
//     [ceil(N/rows),ceil(K/cols)], whose values multiply the E4M3 codes. The
//     fp8_scaled encoding retains both physical parts and their bytes; an
//     `activation_scheme` of "dynamic" (or none) records fp8_inputs.
//
// The scheme is the module's in `quantized_layers` (the longest module
// name that is M or an ancestor of it), or the single algorithm's unless an
// exclusion pattern (`ignore`, `exclude_modules`; '*' and '?' wildcards)
// names M (at most 4,096 patterns of at most 1,024 bytes, all matching of
// a checkpoint, literal comparisons and the walk up M's ancestors
// included, within a fixed budget of steps). A scaled weight no scheme
// covers (excluded, or in no configured module) takes the scheme its
// dtypes and shapes match under ModelOpt's conventions (Qwen3.8's n-gram
// table, which the config leaves out); one that matches neither is
// refused, since its scales could not be described. A configured scheme
// whose dtypes or part sizes the pair does not have is refused too. Every
// other tensor (activation scales `input_scale`, a `weight_scale` with no
// weight beside it, a tensor scale no weight takes, a weight without block
// scales even in a configured module) stays dense: the reader refuses
// only what it cannot describe correctly.
//
// ModelOpt FP8 (a MIXED_PRECISION module with quant_algo FP8): M.weight
// F8_E4M3 [N, K] with one F32 M.weight_scale (a scalar) that multiplies the
// codes: {fp8_scaled, kSplit, [K, N]} with a single block the size of the
// matrix (block_rows N, block_cols K), parts kCodes and kBlockScales.
//
// Recognized and refused, naming why: compressed-tensors other than
// `dense` (its NVFP4 global scale is the reciprocal of NVFP4's tensor
// scale, so describing it needs a fold), AWQ and GPTQ (the affine
// encoding with zero points, but packed across output columns, AWQ's in
// its own nibble order: no layout yet), ModelOpt algorithms outside those
// described here, MLX's `quantization` object (the MLX
// reader's), EXL3 (the EXL3 reader's), and any other method. With no
// quantization config every tensor is dense.

#ifndef LLMP_IMPORT_READERS_HF_QUANT_H_
#define LLMP_IMPORT_READERS_HF_QUANT_H_

#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "base/json.h"
#include "import/checkpoint.h"
#include "import/error.h"

namespace llmp::import {

enum class QuantScheme : std::uint8_t {
  kNvfp4,
  kMxfp4,
  kMxfp8,
  kFp8Scaled,
  kAwq,
  kGptq,
  kCompressedNvfp4,
  kCompressedPack,
  kCompressedMixed,
  // ModelOpt's FP8 (quant_algo FP8, per module of a MIXED_PRECISION export):
  // M.weight F8_E4M3 [N, K] and one F32 M.weight_scale for the whole matrix
  // (a scalar), described as kFp8Scaled with one block, N x K. The module's
  // static activation scale (M.input_scale) stays a separate dense tensor.
  kFp8Tensor,
  // Weight-only per-row FP8 (e.g. Ideogram 4 FP8): M.weight F8_E4M3 [N, K]
  // and F32 M.weight_scale [N], described as kFp8Scaled with block 1 x K and
  // fp8_inputs = false.
  kFp8Row,
  // ModelOpt's GGML-packed weights (quant_algo Q8_0 or IQ2_XXS with
  // packing "ggml", per module of a MIXED_PRECISION export): M.weight U8
  // [N, K / block_elements, block_bytes] holding raw GGML block bytes.
  kGgmlQ8_0,
  kGgmlIQ2_XXS,
  // Packed fractional Q4 (quant_method "fractional_q4", e.g. Muse Glimmer 1.5
  // INT4): M.weight_packed U8 [N, K / 2] (low nibble = even col),
  // M.weight_scale F16 [N, K / group], M.weight_offset F16 [N, K / group]
  // decoded as (q + offset) * scale; optional vision PTQ int4_affine
  // (M.weight_packed + M.weight_scale + M.weight_min, decoded as q * scale +
  // weight_min).
  kFractionalQ4,
};

// NOLINTBEGIN(readability-redundant-member-init)
struct CompressedPackGroup {
  std::uint8_t bits = 0;
  std::uint32_t group_size = 0;
  bool symmetric = false;
  std::vector<std::string> targets{};
  std::vector<std::string> exclude{};
  bool operator==(const CompressedPackGroup&) const = default;
};

struct CompressedMixedGroup {
  QuantScheme scheme = QuantScheme::kFp8Scaled;
  std::uint32_t block_rows = 0;
  std::uint32_t block_cols = 0;
  bool fp8_dynamic_inputs = false;
  std::vector<std::string> targets{};
  std::vector<std::string> exclude{};
  bool operator==(const CompressedMixedGroup&) const = default;
};

struct Quantization {
  std::string method{};                         // "modelopt"
  std::string algorithm{};                      // NVFP4, W4A16_NVFP4, MXFP8, MXFP4, W4A16_MXFP4,
                                                // W4A8_MXFP4_FP8 or MIXED_PRECISION
  std::optional<QuantScheme> scheme{};          // a single algorithm's
  std::map<std::string, QuantScheme> layers{};  // MIXED_PRECISION's modules
  // Parameter-group tensors whose required_activation_quantization declares
  // NVFP4 (e.g. Inkling 2's per-token nvfp4_e2m1), recorded as fp4_inputs.
  std::set<std::string> fp4_inputs{};
  std::vector<std::string> exclude{};            // a single algorithm's exclusions
  std::uint32_t block_rows = 0, block_cols = 0;  // HF fine-grained FP8 only
  // HF fine-grained FP8: `activation_scheme` "dynamic" (or absent, which
  // transformers' FineGrainedFP8Config takes as dynamic): activations
  // quantized per row and 128-value group at run time, recorded as each
  // weight's fp8_inputs.
  bool fp8_dynamic_inputs = false;
  // Mistral 5 params.json `converted.PackMxfp4RoutedExperts`: routed experts
  // stored as per-expert U8 packed E2M1 + U8 E8M0 scales (non-gated w1/w2).
  bool mistral_mxfp4_experts = false;
  // HF fine-grained FP8 with `scale_fmt: "ue8m0"` (DeepSeek-V4.1): E8M0
  // block scales carried under `<stem>.scale` instead of `.weight_scale_inv`.
  bool ue8m0_scales = false;
  // HF fine-grained FP8 with `expert_dtype: "fp4"` (DeepSeek-V4.1): packed
  // E2M1x2 (`I8` or `U8`) experts with E8M0 per-32 `.scale` described as MXFP4.
  bool fp4_experts = false;
  std::uint8_t bits = 0;
  std::uint32_t group_size = 0;
  bool zero_point = true;
  bool symmetric = false;
  bool desc_act = false;
  bool gptq_v2 = false;
  bool i8_inputs = false;
  std::vector<CompressedPackGroup> pack_groups{};
  std::vector<CompressedMixedGroup> mixed_groups{};
  bool operator==(const Quantization&) const = default;
};
// NOLINTEND(readability-redundant-member-init)

// The quantization config.json's root (`config`) and hf_quant_config.json
// (`hf`, when present) describe: none, or the one both agree on (kConfig
// when they differ); refused as above.
std::expected<std::optional<Quantization>, Error> RecognizeQuantization(
    base::json::Value config, const base::json::Value* hf);

// Pairs the tensors' parts as `quantization` says (formats and parts set
// in place). Under a quantization, a part of zero elements among `skipped`
// (any `weight_scale` or `weight_scale_2`, or a `weight` whose
// `weight_scale` is present) is refused: read as absent, it would change
// the pairing.
std::expected<void, Error> ApplyQuantization(const std::optional<Quantization>& quantization,
                                             std::vector<Tensor>& tensors,
                                             std::span<const SkippedTensor> skipped);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_READERS_HF_QUANT_H_
