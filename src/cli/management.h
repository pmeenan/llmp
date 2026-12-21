// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// CLI wrappers for the local management and front-door lifecycle APIs
// (D-064; M3.11):
// `llmp health`, `llmp models [ID]`, `llmp ls`, `llmp info <MODEL>`,
// `llmp jobs [ID | cancel ID | retry ID]`, `llmp rm <ID>`, `llmp prune`,
// `llmp warm <MODEL>`, `llmp unload <MODEL>`, and `llmp ps`.

#ifndef LLMP_CLI_MANAGEMENT_H_
#define LLMP_CLI_MANAGEMENT_H_

#include <cstdio>
#include <expected>
#include <span>
#include <string>
#include <string_view>

namespace llmp::cli {

struct ManagementHttpResponse {
  int status = 0;
  std::string body;
};

// Sends a JSON POST request to the given HTTP management endpoint URL.
std::expected<ManagementHttpResponse, std::string> PostManagementJson(std::string_view base_url,
                                                                      std::string_view path,
                                                                      std::string_view json_body);

int Health(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Models(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Ls(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Info(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Jobs(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Remove(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Prune(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Warm(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Unload(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);
int Ps(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_MANAGEMENT_H_
