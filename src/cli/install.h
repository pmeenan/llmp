// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_CLI_INSTALL_H_
#define LLMP_CLI_INSTALL_H_

#include <cstdio>
#include <span>
#include <string_view>

namespace llmp::cli {

// `llmp install <short-name|hf-repo[@rev]|local-path> [--store DIR] [--archive DIR]
//               [--quant GLOB] [--init-root] [--config FILE] [--endpoint URL]
//               [--archive-only] [--no-cache] [--hf-cache DIR] [--background]
//               [--management-url URL] [--yes]`
// When `archive_only_default` is true (used by `llmp download` / `llmp archive`),
// skips native import and only downloads/archives.
int Install(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
            bool archive_only_default = false);

}  // namespace llmp::cli

#endif  // LLMP_CLI_INSTALL_H_
