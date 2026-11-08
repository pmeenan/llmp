// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <expected>
#include <memory>
#include <string>

#include "kernels/common/selected_operation.h"
namespace llmp::kernels::decode {
std::expected<std::shared_ptr<const SelectedSource>, std::string> I16PrepareSelectedSource();
}
