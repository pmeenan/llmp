// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_DECODE_SELECTED_FP8_ROWS_H_
#define LLMP_KERNELS_DECODE_SELECTED_FP8_ROWS_H_
#include <expected>
#include <memory>
#include <string>

#include "kernels/common/selected_operation.h"
namespace llmp::kernels::decode {
// XM1: the selected source of prepare_fp8_rows (Template::kPrepareFp8Rows,
// products.h RunFp8Prepare): one quantization of an input that every
// prepared_fp8_product of it reads.
std::expected<std::shared_ptr<const SelectedSource>, std::string> Fp8RowsPrepareSelectedSource();
// NV4P: prepare_fp4_rows's (Template::kPrepareFp4Rows, products.h
// RunFp4Prepare), the declared-W4A4 NVFP4 rows every prepared_fp4_product of
// the input reads.
std::expected<std::shared_ptr<const SelectedSource>, std::string> Fp4RowsPrepareSelectedSource();
// Fused rms_norm_mul + prepare_fp8_rows (Template::kRmsNormPrepareFp8,
// products.h RunRmsNormFp8Prepare).
std::expected<std::shared_ptr<const SelectedSource>, std::string> RmsNormFp8PrepareSelectedSource();
// Fused rms_norm_mul + prepare_fp4_rows (Template::kRmsNormPrepareFp4,
// products.h RunRmsNormFp4Prepare).
std::expected<std::shared_ptr<const SelectedSource>, std::string> RmsNormFp4PrepareSelectedSource();
// Shared bit-transposed Q8_1 rows for sibling Q1_0 decode products
// (Template::kPrepareQ8Rows, products.h RunQ8Prepare).
std::expected<std::shared_ptr<const SelectedSource>, std::string> Q8RowsPrepareSelectedSource();
}  // namespace llmp::kernels::decode
#endif  // LLMP_KERNELS_DECODE_SELECTED_FP8_ROWS_H_
