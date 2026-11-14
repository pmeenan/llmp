// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_DECODE_SELECTED_ROWS_H_
#define LLMP_KERNELS_DECODE_SELECTED_ROWS_H_
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "format/encoding.h"
#include "kernels/common/selected_operation.h"
namespace llmp::kernels::decode {
// Every decoder over resident tables; split layouts over the runner's
// authenticated multipart row slots, and GGML-block layouts over one native
// slot tensor. Batched resident IDs follow IR GetRows.
// Does not admit models or advertise products. The source outlives all calls.
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> RowsSelectedSource(
    std::optional<format::Encoding> encoding = std::nullopt);
}  // namespace llmp::kernels::decode
#endif  // LLMP_KERNELS_DECODE_SELECTED_ROWS_H_
