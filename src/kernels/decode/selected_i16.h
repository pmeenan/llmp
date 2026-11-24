// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef LLMP_KERNELS_DECODE_SELECTED_I16_H_
#define LLMP_KERNELS_DECODE_SELECTED_I16_H_
#include <expected>
#include <memory>
#include <string>

#include "kernels/common/selected_operation.h"
namespace llmp::kernels::decode {
std::expected<std::shared_ptr<const SelectedSource>, std::string> I16PrepareSelectedSource();
}
#endif  // LLMP_KERNELS_DECODE_SELECTED_I16_H_
