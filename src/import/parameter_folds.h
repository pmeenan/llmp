// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The importer's parameter folds (D-108 as amended, D-113): a small
// per-channel value a component would otherwise derive at every step from
// its stored one, because its instance's flag asks (components::
// WeightRole::derived: a zero-centered norm's 1 + w, a logarithmic decay's
// -exp(A)), stored derived instead, in F32, computed on the host in double
// and rounded once (FoldBf16). The growth is negligible (vectors of a
// layer's width at most), the run-time work and its rounding go away.
// Chosen by the role each tensor binds, never by architecture: what the
// importer folds is exactly what the synthesized spec's components would
// derive. Bulk weights never widen: only whole dense BF16 vectors (rank 1,
// at most 1 MiB in F32) of one copied source qualify.

#ifndef LLMP_IMPORT_PARAMETER_FOLDS_H_
#define LLMP_IMPORT_PARAMETER_FOLDS_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "import/error.h"
#include "import/indexed_parts.h"
#include "spec/spec.h"

namespace llmp::import {

// A fold an importer applied (spec.h's catalog) and the outputs it folded,
// in output order.
// NOLINTBEGIN(readability-redundant-member-init)
struct AppliedParameterFold {
  std::string fold{};
  std::vector<std::uint32_t> outputs{};
};
// NOLINTEND(readability-redundant-member-init)

// Folds into `outputs` every tensor of `stage` (a spec's stage synthesized
// from these outputs unfolded, a dense output's data part named as it)
// that a component's role derives because its instance's flag is set:
// each such output becomes F32 with its fold (under its head permutation,
// if it has one). A fold covers all the flagged tensors it governs or none:
// a non-derived role of the same fold may stay unfolded when its component
// explicitly sets the derived flag to false (so components::FoldTensors and
// ValidateFoldReceipts exclude it once the stage carries the fold); if any
// unflagged role omits the flag, or if any flagged tensor is not a whole
// dense BF16/F16/F32 vector within the size bound above of one copied
// source, lives in another stage's artifact, or is bound to a role that does
// not derive it too, that fold is not applied. The caller records the
// applied folds in its source's folds (which the mapping's
// ParamRule::unless_fold reads) and in the artifact. Refused for a derived
// role whose fold this importer cannot compute.
// `allowed`, when not empty, limits it to those folds (a spatial mapping's
// FoldRules); a derived role of another fold stays run-time.
std::expected<std::vector<AppliedParameterFold>, Error> FoldDerivedParameters(
    const spec::Stage& stage, std::vector<TensorAssembly>& outputs,
    std::span<const std::string_view> allowed = {});

// Widens to F32 (ScalarFold::kIdentity, exact) every parameter of `stage`
// whose roles all carry components::WeightRole::small_parameter (biases,
// sinks, rotary frequencies), whose stored encoding a role does not declare
// and whose roles all take F32: a safetensors checkpoint's BF16 attention
// biases and sinks. Also (NV4P-GLIM) every parameter whose roles all carry
// components::WeightRole::f32_read (norm scales and the other per-channel
// parameters a component reads as F32 only, through a per-step convert) and
// take F32, whatever encodings they declare, up to kMaxFoldedBytes as F32:
// the convert is done once here instead of at every step (Muse Glimmer 30B
// NVFP4: 209 converts a decode step). Chosen by the roles each tensor binds and its encoding
// (and, for f32_read, the 1 MiB cap), never by architecture, and done once here rather than at
// every step. It runs where the normalizer applies import folds (normalize.cc) and in the image
// component planner (image_pipeline.cc PlanComponent, RE-088, as CopyRoute::fold); an import that
// takes no fold there (EXL3 without part rules, GGUF, whose norms are F32) keeps its encodings.
// Only whole dense BF16 or F16 tensors of one copied source qualify (or, where a role refuses
// the stored encoding, of one source its role's squeeze reshapes); a kernel or bulk weight
// carries no marker and never widens. Not a catalog fold (the values are unchanged): the returned
// outputs, in order, are those now F32. `sources` are the checkpoint's tensors the outputs' parts
// name; a source read through a transform (a deinterleave, a scalar or CSF decode) is not widened.
std::expected<std::vector<std::uint32_t>, Error> WidenUndeclaredParameters(
    const spec::Stage& stage, std::span<const Tensor> sources,
    std::vector<TensorAssembly>& outputs);

// Trims 128-aligned zero padding from EXL3 companion small_parameter dense
// tensors (such as biases of N-padded EXL3 linears and expert tables) back to
// their component role's logical dim 0. Each trimmed output sets
// TensorAssembly::trim_zero_tail so the route verifies every dropped byte is
// zero during import.
std::expected<std::vector<std::uint32_t>, Error> TrimPaddedExl3Parameters(
    const spec::Stage& stage, std::vector<TensorAssembly>& outputs);

// Opt-in lossy quantization (D-108 Clause 4): transcodes eligible 2D dense
// F16/BF16/F32 linear projection weights of `stage` into `target` (`kQ4_K`,
// `kQ4_0`, or `kQ4_1`, `kGgmlBlocks`). Refuses if any output in `outputs` is
// already quantized (`Rule::kQuantization`). Preserves 1D norms/biases, 3D
// kernels, embeddings/row tables (`row_table`), `lm_head` (`output.weight`),
// `small_parameter` / `f32_read` roles, roles whose accepted encodings omit
// `target`, and any matrix whose inner dimension `ne[0]` is not a multiple of
// the target block size (256 for Q4_K, 32 for Q4_0 and Q4_1). Returns the
// transcoded output indices in order.
std::expected<std::vector<std::uint32_t>, Error> TranscodeLinearWeights(
    const spec::Stage& stage, std::span<const Tensor> sources, format::Encoding target,
    std::vector<TensorAssembly>& outputs);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_PARAMETER_FOLDS_H_
