// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Curated hardware-aware model catalog (`llmp catalog`) and short-name
// resolution for `llmp install <short-name>`.

#ifndef LLMP_CLI_CATALOG_H_
#define LLMP_CLI_CATALOG_H_

#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llmp::cli {

struct CatalogEntry {
  std::string_view short_name;
  std::string_view display_name;
  std::string_view repo;
  std::string_view revision;
  std::string_view format;        // "NVFP4", "EXL3", "GGUF", "FP8", "BF16", "MLX"
  std::string_view quant_filter;  // optional pattern for multi-quant repos
  std::uint32_t approx_vram_gib;  // conservative VRAM/unified-memory estimate
  std::string_view drafter;       // compatible drafter short-name, or empty
  std::string_view modality;      // "chat", "vlm", "decision", "image", "speech", "asr",
                                  // "embedding", "rerank", "moderation", "video", "drafter"
  std::string_view status;        // "qualified", "structural"
  std::string_view summary;
};

// Returns all curated catalog entries.
std::span<const CatalogEntry> CuratedCatalog();

// Resolves a catalog short-name (case-insensitive) to its catalog entry.
std::optional<CatalogEntry> ResolveCatalogShortName(std::string_view name);

// Finds the first curated catalog entry matching a Hugging Face repo id
// (case-insensitive), or std::nullopt if absent.
std::optional<CatalogEntry> FindCatalogByRepo(std::string_view repo);

// Returns `https://huggingface.co/<repo>`, or an empty string if `repo` is empty
// or already starts with `http://` / `https://` (returned unchanged).
std::string HuggingFaceUrl(std::string_view repo);

// Returns the advertised modalities for a catalog modality tag.
std::vector<std::string_view> CatalogModalities(std::string_view modality);

// Returns the supported HTTP/CLI request parameters for a catalog modality tag.
std::vector<std::string_view> CatalogSupportedParameters(std::string_view modality);

// Detects the host's usable memory/VRAM budget in GiB (best-effort via device
// telemetry and host memory probes). Returns 0 when unavailable.
std::uint32_t DetectBudgetGib();

// `llmp catalog [--json] [--all] [--budget-gib N] [--modality TYPE]`
int Catalog(std::span<const std::string_view> args, std::FILE* out, std::FILE* err);

}  // namespace llmp::cli

#endif  // LLMP_CLI_CATALOG_H_
