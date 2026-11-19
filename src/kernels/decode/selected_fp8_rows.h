// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <expected>
#include <memory>
#include <string>

#include "kernels/common/selected_operation.h"
namespace llmp::kernels::decode {
// XM1: the selected source of prepare_fp8_rows (Template::kPrepareFp8Rows,
// products.h RunFp8Prepare): one quantization of an input that every
// prepared_fp8_product of it reads.
std::expected<std::shared_ptr<const SelectedSource>, std::string> Fp8RowsPrepareSelectedSource();
}  // namespace llmp::kernels::decode
