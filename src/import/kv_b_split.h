// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The importer's split of a merged MLA kv_b (D-108, D-113): a checkpoint
// that stores one kv_b matrix (HF kv_b_proj: each head's `nope` K rows then
// its `v` V rows, one latent-wide row each) is stored as the k_b and v_b
// roles other MLA checkpoints already use (llama.cpp's converter writes
// them), k_b with each head's K block transposed (latent by nope), so the
// absorbed form reads it as it is instead of rebuilding the transpose in
// every decode step. Chosen by the role's declared transform
// (components::ImportTransform::split_k/split_v), never by architecture.
// Lossless: the elements of a dense F16/BF16/F32 matrix move, none changes
// (route.h PartRoutePlan::KvbSplit). A kv_b in a quantized encoding cannot be
// transposed on block boundaries and stays merged, with the whole stage.

#ifndef LLMP_IMPORT_KV_B_SPLIT_H_
#define LLMP_IMPORT_KV_B_SPLIT_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "import/error.h"
#include "import/indexed_parts.h"
#include "spec/spec.h"

namespace llmp::import {

// The canonical tensor name of the role `role` for the layer of `merged` (a
// merged tensor's name), or none: the mapping's rule for it.
using SplitRoleName =
    std::function<std::optional<std::string>(std::string_view merged, std::string_view role)>;

// Replaces, in `outputs`, every output a component of `stage` binds to a
// role carrying a split transform: the K output takes its place, the V
// output is appended, both reading the merged tensor's source. All or none:
// when any such tensor cannot be split (not whole dense F16/BF16/F32 of one
// copied source, geometry the instance does not state or that disagrees),
// nothing changes. Returns the outputs written (K and V of each), in order;
// empty when none was split. `sources` are the checkpoint's tensors the
// outputs' parts name.
std::expected<std::vector<std::uint32_t>, Error> SplitMergedKvB(
    const spec::Stage& stage, std::span<const Tensor> sources, const SplitRoleName& name_of,
    std::vector<TensorAssembly>& outputs);

}  // namespace llmp::import

#endif  // LLMP_IMPORT_KV_B_SPLIT_H_
