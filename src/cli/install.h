// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_CLI_INSTALL_H_
#define LLMP_CLI_INSTALL_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

// `llmp install <hf-repo>[@rev] [--store DIR] [--archive DIR] [--quant GLOB]
//               [--init-root] [--config FILE] [--endpoint URL] [--archive-only]`
int Install(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_INSTALL_H_
