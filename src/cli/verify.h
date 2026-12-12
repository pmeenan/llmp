// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_CLI_VERIFY_H_
#define LLMP_CLI_VERIFY_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

// Deep-verifies a prepared artifact directory or every artifact in a store.
int Verify(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_VERIFY_H_
