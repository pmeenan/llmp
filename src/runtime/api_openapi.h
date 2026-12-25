// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Root web self-discovery (GET / with content negotiation, GET /llms.txt),
// OpenAPI 3.1.0 schema (GET /llmp/v1/openapi.json), curated model catalog
// (GET /llmp/v1/catalog, GET /llmp/v1/catalog/{id}), active & imported model
// inventory (GET /llmp/v1/models, GET /llmp/v1/models/{id}), and checkpoint
// archive discovery (GET /llmp/v1/archive, GET /llmp/v1/archive/{repo...}) for
// llmpalooza (M3.11 Wave 5). Vendor-free and secret-free: never embeds raw API
// keys or credentials, never links curl, and never touches weight payloads.
#ifndef LLMP_RUNTIME_API_OPENAPI_H_
#define LLMP_RUNTIME_API_OPENAPI_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "runtime/api.h"

namespace llmp::runtime::api {

enum class RootFormat : std::uint8_t {
  kMarkdown,
  kJson,
  kHtml,
};

// Returns "https://huggingface.co/<org>/<repo>" when `repo` is a strict
// `<org>/<repo>` slug (single slash, safe characters, no traversal); empty
// string otherwise.
std::string HuggingFaceUrlForRepo(std::string_view repo);

// Looks up a curated Hugging Face repo ID or format summary for a configured
// model name (exact match, case-insensitive). Empty when unknown.
std::string_view LookupCatalogRepoForModel(std::string_view model_name);
std::string_view LookupCatalogFormatForModel(std::string_view model_name);

// Negotiates the response format for GET / and HEAD / from the `?format=`
// query parameter and HTTP `Accept` header. Defaults to Markdown (ideal for
// curl and coding agents).
RootFormat NegotiateRootFormat(std::string_view target, std::string_view accept_header);

// Content-negotiated root discovery bodies (unauthenticated; never leak keys).
std::string RootDiscoveryJson(std::string_view base_url, std::string_view version,
                              bool auth_required, std::string_view default_model,
                              std::size_t installed_models_count, bool translation);
std::string RootDiscoveryHtml(std::string_view base_url, std::string_view version,
                              bool auth_required, std::string_view default_model,
                              std::size_t installed_models_count);
std::string RootDiscoveryMarkdown(std::string_view base_url, std::string_view version,
                                  bool auth_required, std::string_view default_model,
                                  std::span<const ModelInfo> models);

// Standard agent root index (GET /llms.txt).
std::string LlmsTxtMarkdown(std::string_view base_url, std::string_view version, bool auth_required,
                            std::string_view default_model, std::span<const ModelInfo> models);

// Complete OpenAPI 3.1.0 specification (GET /llmp/v1/openapi.json).
std::string OpenApiJson(std::string_view base_url, std::string_view version, bool auth_required,
                        bool translation);

// Curated available model catalog cross-referenced against installed models
// and (optionally) the configured checkpoint archive (GET /llmp/v1/catalog,
// GET /llmp/v1/catalog/{id}).
std::string CatalogJson(std::span<const ModelInfo> installed_models,
                        const std::filesystem::path& archive_dir = {});
std::expected<std::string, Error> CatalogByIdJson(std::string_view id,
                                                  std::span<const ModelInfo> installed_models,
                                                  const std::filesystem::path& archive_dir = {});

// Active + imported model inventory (GET /llmp/v1/models,
// GET /llmp/v1/models/{id}). Separate from OpenAI-compatible GET /v1/models.
std::string LlmpModelsJson(std::span<const ModelInfo> active_models,
                           const std::filesystem::path& store_dir);
std::expected<std::string, Error> LlmpModelByIdJson(std::string_view id,
                                                    std::span<const ModelInfo> active_models,
                                                    const std::filesystem::path& store_dir);

// Checkpoint archive discovery (GET /llmp/v1/archive,
// GET /llmp/v1/archive/{repo...}). Returns 200 OK with `"available":false` when
// `archive_dir` is unset or unmounted.
std::string ArchiveListJson(const std::filesystem::path& archive_dir,
                            std::span<const ModelInfo> active_models,
                            const std::filesystem::path& store_dir);
std::expected<std::string, Error> ArchiveEntryJson(std::string_view target,
                                                   const std::filesystem::path& archive_dir,
                                                   std::span<const ModelInfo> active_models,
                                                   const std::filesystem::path& store_dir);

}  // namespace llmp::runtime::api

#endif  // LLMP_RUNTIME_API_OPENAPI_H_
