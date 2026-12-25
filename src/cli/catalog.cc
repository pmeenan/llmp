// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "cli/catalog.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"
#include "cli/cli.h"
#include "platform/host_probe.h"
#include "providers/device_probe.h"

namespace llmp::cli {
namespace {

constexpr std::uint64_t kBytesPerGib = std::uint64_t{1} << 30U;

// Curated checkpoints verified against docs/model-support.md,
// docs/model-archive-initial-set.md, and src/runtime/approvals.cc.
constexpr auto kCatalog = std::to_array<CatalogEntry>({
    {.short_name = "qwen4-35b-a3b-nvfp4",
     .display_name = "Qwen4-35B-A3B NVFP4",
     .repo = "RadixArk/Qwen4-35B-A3B-NVFP4",
     .revision = "b5e5f103",
     .format = "NVFP4",
     .quant_filter = "",
     .approx_vram_gib = 24,
     .drafter = "qwen4-35b-a3b-dflash2",
     .modality = "chat",
     .status = "qualified",
     .summary = "Fastest Spark/Blackwell MoE daily driver; pair with DFlash2"},
    {.short_name = "qwen4-35b-a3b-exl3",
     .display_name = "Qwen4-35B-A3B EXL3 4.17bpw",
     .repo = "turboderp/Qwen4-35B-A3B-exl3",
     .revision = "e13beea6",
     .format = "EXL3",
     .quant_filter = "",
     .approx_vram_gib = 22,
     .drafter = "qwen4-35b-a3b-dflash2",
     .modality = "vlm",
     .status = "qualified",
     .summary = "High-throughput EXL3 4.17 bpw MoE with ViT & 0 B-VRAM PLE"},
    {.short_name = "qwen4-35b-a3b-exl3-small",
     .display_name = "Qwen4-35B-A3B EXL3 2.65bpw",
     .repo = "turboderp/Qwen4-35B-A3B-exl3",
     .revision = "dde56d75",
     .format = "EXL3",
     .quant_filter = "",
     .approx_vram_gib = 13,
     .drafter = "",
     .modality = "chat",
     .status = "structural",
     .summary = "Compact 2.65 bpw build sized for 16 GB discrete GPUs"},
    {.short_name = "qwen4-35b-a3b-gguf",
     .display_name = "Qwen4-35B-A3B GGUF UD-Q4_K_XL",
     .repo = "unsloth/Qwen4-35B-A3B-GGUF",
     .revision = "252c8a4e",
     .format = "GGUF",
     .quant_filter = "*UD-Q4_K_XL*",
     .approx_vram_gib = 24,
     .drafter = "",
     .modality = "vlm",
     .status = "structural",
     .summary = "Portable GGUF UD-Q4_K_XL with bundled NextN MTP and mmproj"},
    {.short_name = "qwen4-35b-a3b-iq3",
     .display_name = "Qwen4-35B-A3B IQ3_XXS",
     .repo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
     .revision = "5ad37d06",
     .format = "GGUF",
     .quant_filter = "*IQ3_XXS*",
     .approx_vram_gib = 14,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Ultra-compact GSQ-RCO IQ3_XXS for 16 GB discrete GPUs"},
    {.short_name = "qwen4-35b-a3b-fp8",
     .display_name = "Qwen4-35B-A3B FP8",
     .repo = "Qwen/Qwen4-35B-A3B-FP8",
     .revision = "aeea6b31",
     .format = "FP8",
     .quant_filter = "",
     .approx_vram_gib = 40,
     .drafter = "",
     .modality = "vlm",
     .status = "structural",
     .summary = "Official block-FP8 weights with native 1207 MTP and ViT"},
    {.short_name = "qwen4-35b-a3b-mlx",
     .display_name = "Qwen4-35B-A3B MLX 4-bit",
     .repo = "unsloth/Qwen4-35B-A3B-MLX-4bit",
     .revision = "ee9d2107",
     .format = "MLX",
     .quant_filter = "",
     .approx_vram_gib = 24,
     .drafter = "",
     .modality = "vlm",
     .status = "structural",
     .summary = "Mixed 4/5/8-bit affine weights with MTP and ViT"},
    {.short_name = "qwen4-35b-a3b-dflash2",
     .display_name = "Qwen4-35B-A3B DFlash2 drafter",
     .repo = "RadixArk/Qwen4-35B-A3B-Dflash2",
     .revision = "162f0a55",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 3,
     .drafter = "",
     .modality = "drafter",
     .status = "qualified",
     .summary = "Block-8 speculative drafter for Qwen4-35B-A3B NVFP4/EXL3"},
    {.short_name = "qwen3.8-flash-next-nvfp4",
     .display_name = "Qwen3.8-Flash-Next NVFP4",
     .repo = "Mia-AiLab/Qwen3.8-Flash-Next-NVFP4",
     .revision = "925d7be6",
     .format = "NVFP4",
     .quant_filter = "",
     .approx_vram_gib = 62,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "High-capability ModelOpt NVFP4 flagship for Spark"},
    {.short_name = "qwen3.8-flash-next-mlx",
     .display_name = "Qwen3.8-Flash-Next MLX 4-bit MTP",
     .repo = "Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP",
     .revision = "dadefa80",
     .format = "MLX",
     .quant_filter = "",
     .approx_vram_gib = 54,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "MLX 4-bit affine checkpoint with folded MTP"},
    {.short_name = "gemma-4-26b-a4b-nvfp4",
     .display_name = "Gemma-4-26B-A4B NVFP4",
     .repo = "nvidia/Gemma-4-26B-A4B-NVFP4",
     .revision = "a19cfe00",
     .format = "NVFP4",
     .quant_filter = "",
     .approx_vram_gib = 18,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Fast NVFP4 MoE Gemma-4 checkpoint"},
    {.short_name = "gemma-4-26b-a4b-gguf",
     .display_name = "Gemma-4-26B-A4B GGUF Q8_0",
     .repo = "unsloth/gemma-4-26B-A4B-it-GGUF",
     .revision = "c099eb48",
     .format = "GGUF",
     .quant_filter = "*Q8_0*",
     .approx_vram_gib = 29,
     .drafter = "mtp-gemma-4-26b-a4b",
     .modality = "chat",
     .status = "qualified",
     .summary = "High-precision Q8_0 GGUF; pair with MTP assistant"},
    {.short_name = "gemma-4-31b-nvfp4",
     .display_name = "Gemma-4-31B NVFP4",
     .repo = "nvidia/Gemma-4-31B-IT-NVFP4",
     .revision = "4135a98a",
     .format = "NVFP4",
     .quant_filter = "",
     .approx_vram_gib = 21,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Dense 31B Gemma-4 in ModelOpt NVFP4"},
    {.short_name = "gemma-4-31b-gguf",
     .display_name = "Gemma-4-31B GGUF Q8_0",
     .repo = "unsloth/gemma-4-31B-it-GGUF",
     .revision = "c1ac76e9",
     .format = "GGUF",
     .quant_filter = "*Q8_0*",
     .approx_vram_gib = 34,
     .drafter = "mtp-gemma-4-31b",
     .modality = "chat",
     .status = "qualified",
     .summary = "Dense 31B GGUF Q8_0; pair with MTP drafter"},
    {.short_name = "gemma-4-12b-gguf",
     .display_name = "Gemma-4-12B GGUF Q8_0",
     .repo = "unsloth/gemma-4-12b-it-GGUF",
     .revision = "fc034cff",
     .format = "GGUF",
     .quant_filter = "*Q8_0*",
     .approx_vram_gib = 14,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Mid-size dense Gemma-4 Q8_0 (fits 16 GB GPUs)"},
    {.short_name = "gemma-4-12b-qat",
     .display_name = "Gemma-4-12B QAT Q4_0",
     .repo = "google/gemma-4-12B-it-qat-q4_0-gguf",
     .revision = "29d09777",
     .format = "GGUF",
     .quant_filter = "*.gguf",
     .approx_vram_gib = 8,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Google QAT Q4_0 checkpoint (great 8-16 GB starter)"},
    {.short_name = "gemma-4-e4b-gguf",
     .display_name = "Gemma-4-E4B GGUF Q8_0",
     .repo = "unsloth/gemma-4-E4B-it-GGUF",
     .revision = "bfc15c38",
     .format = "GGUF",
     .quant_filter = "*Q8_0*",
     .approx_vram_gib = 9,
     .drafter = "",
     .modality = "vlm",
     .status = "qualified",
     .summary = "Multimodal small model (vision + audio encoders)"},
    {.short_name = "gemma-4-e2b-gguf",
     .display_name = "Gemma-4-E2B GGUF Q8_0",
     .repo = "unsloth/gemma-4-E2B-it-GGUF",
     .revision = "0314792d",
     .format = "GGUF",
     .quant_filter = "*Q8_0*",
     .approx_vram_gib = 5,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Fast lightweight smoke-test model"},
    {.short_name = "mtp-gemma-4-26b-a4b",
     .display_name = "Gemma-4-26B-A4B MTP assistant",
     .repo = "google/gemma-4-26B-A4B-it-assistant",
     .revision = "6e5aaaf4",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 2,
     .drafter = "",
     .modality = "drafter",
     .status = "qualified",
     .summary = "Official speculative assistant for Gemma-4-26B-A4B"},
    {.short_name = "mtp-gemma-4-31b",
     .display_name = "Gemma-4-31B MTP Q8_0",
     .repo = "unsloth/gemma-4-31B-it-GGUF",
     .revision = "c1ac76e9",
     .format = "GGUF",
     .quant_filter = "*MTP*Q8_0*",
     .approx_vram_gib = 2,
     .drafter = "",
     .modality = "drafter",
     .status = "qualified",
     .summary = "Speculative MTP drafter for Gemma-4-31B Q8_0"},
    {.short_name = "deepseek-v4-flash",
     .display_name = "DeepSeek-V4-Flash 0731 UD-Q2_K_XL",
     .repo = "unsloth/DeepSeek-V4-Flash-0731-GGUF",
     .revision = "fbbb5b93",
     .format = "GGUF",
     .quant_filter = "*UD-Q2_K_XL*",
     .approx_vram_gib = 88,
     .drafter = "",
     .modality = "chat",
     .status = "qualified",
     .summary = "Large frontier MoE for 128 GB DGX Spark"},
    {.short_name = "nemotron-decision-8b-nvfp4",
     .display_name = "NVIDIA-Nemotron-3.5-Decision-8B NVFP4",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
     .revision = "ef1a265d",
     .format = "NVFP4",
     .quant_filter = "",
     .approx_vram_gib = 7,
     .drafter = "",
     .modality = "decision",
     .status = "qualified",
     .summary = "Structured /v1/systemone decision model (NVFP4)"},
    {.short_name = "nemotron-decision-8b-bf16",
     .display_name = "NVIDIA-Nemotron-3.5-Decision-8B BF16",
     .repo = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
     .revision = "23d5cfcf",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 17,
     .drafter = "",
     .modality = "decision",
     .status = "qualified",
     .summary = "Structured /v1/systemone decision model (BF16)"},
    {.short_name = "clef-flash",
     .display_name = "Clef-Flash BF16",
     .repo = "Cloudflare/clef-flash",
     .revision = "17f0b0ad64efb65d273590632833508766b2aae6",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 19,
     .drafter = "",
     .modality = "decision",
     .status = "structural",
     .summary = "Multimodal /v1/systemone decision model with vision"},
    {.short_name = "clef-2",
     .display_name = "Clef-2 BF16",
     .repo = "Cloudflare/clef-2",
     .revision = "0fe0dd34811ce7402715d7f37ea48ae3147394df",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 72,
     .drafter = "",
     .modality = "decision",
     .status = "qualified",
     .summary = "Frontier /v1/systemone decision model for Spark"},
    {.short_name = "qwen-image-2.1",
     .display_name = "Qwen-Image-2.1 BF16",
     .repo = "Qwen/Qwen-Image-2.1",
     .revision = "790c9263",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 42,
     .drafter = "",
     .modality = "image",
     .status = "qualified",
     .summary = "Image generation composition on /v1/images/generations"},
    {.short_name = "flux-2-klein-9b",
     .display_name = "FLUX.2-klein-9B BF16",
     .repo = "black-forest-labs/FLUX.2-klein-9B",
     .revision = "92196c8e11f7b6cf2b7493e037d8c5345c559216",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 22,
     .drafter = "",
     .modality = "image",
     .status = "qualified",
     .summary = "Fast distilled image generation on /v1/images/generations"},
    {.short_name = "bge-reranker-v2-m3",
     .display_name = "BGE Reranker v2 M3",
     .repo = "BAAI/bge-reranker-v2-m3",
     .revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
     .format = "F32",
     .quant_filter = "",
     .approx_vram_gib = 3,
     .drafter = "",
     .modality = "rerank",
     .status = "structural",
     .summary = "Multilingual cross-encoder document reranking"},
    {.short_name = "qwen3-reranker-0.6b",
     .display_name = "Qwen3-Reranker-0.6B",
     .repo = "Qwen/Qwen3-Reranker-0.6B",
     .revision = "e61197ed45024b0ed8a2d74b80b4d909f1255473",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 2,
     .drafter = "",
     .modality = "rerank",
     .status = "structural",
     .summary = "Cross-encoder document reranking"},
    {.short_name = "qwen3guard-gen-0.6b",
     .display_name = "Qwen3Guard-Gen-0.6B",
     .repo = "Qwen/Qwen3Guard-Gen-0.6B",
     .revision = "fada3b2f655b89601929198343c94cd2f64d93cc",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 2,
     .drafter = "",
     .modality = "moderation",
     .status = "structural",
     .summary = "Single-user safety classification"},
    {.short_name = "qwen3-tts-0.6b",
     .display_name = "Qwen3-TTS-12Hz-0.6B CustomVoice",
     .repo = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
     .revision = "85e237c12c027371202489a0ec509ded67b5e4b5",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 3,
     .drafter = "",
     .modality = "speech",
     .status = "qualified",
     .summary = "Compact 12 Hz TTS with built-in voices (/v1/audio/speech)"},
    {.short_name = "qwen3-tts-1.7b",
     .display_name = "Qwen3-TTS-12Hz-1.7B Base",
     .repo = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
     .revision = "fd4b254389122332181a7c3db7f27e918eec64e3",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 5,
     .drafter = "",
     .modality = "speech",
     .status = "qualified",
     .summary = "Voice-cloning 12 Hz TTS (/v1/audio/speech)"},
    {.short_name = "whisper-large-v3-turbo",
     .display_name = "Whisper-large-v3-turbo",
     .repo = "openai/whisper-large-v3-turbo",
     .revision = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 3,
     .drafter = "",
     .modality = "asr",
     .status = "qualified",
     .summary = "Speech transcription on /v1/audio/transcriptions"},
    {.short_name = "embeddinggemma-2",
     .display_name = "EmbeddingGemma-2",
     .repo = "google/embeddinggemma-2",
     .revision = "914f7f89142e33e77833254d9c9b90c3cef7303b",
     .format = "BF16",
     .quant_filter = "",
     .approx_vram_gib = 2,
     .drafter = "",
     .modality = "embedding",
     .status = "qualified",
     .summary = "Batched Matryoshka text embeddings (/v1/embeddings)"},
});

constexpr std::string_view kCatalogUsage =
    "Usage: llmp catalog [--json] [--all] [--budget-gib N] [--modality TYPE]\n";

bool WriteText(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

std::string LowerAscii(std::string_view s) {
  std::string out(s);
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::optional<std::uint32_t> ParseU32(std::string_view s) {
  if (s.empty()) return std::nullopt;
  std::uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return std::nullopt;
    val = (val * 10) + static_cast<std::uint64_t>(c - '0');
    if (val > 1048576) return std::nullopt;
  }
  return static_cast<std::uint32_t>(val);
}

int FormatRank(std::string_view fmt) {
  if (fmt == "NVFP4") return 0;
  if (fmt == "EXL3") return 1;
  if (fmt == "FP8") return 2;
  if (fmt == "MLX") return 3;
  if (fmt == "GGUF") return 4;
  if (fmt == "BF16") return 5;
  return 6;
}

std::uint32_t DrafterVramGib(std::string_view drafter_name) {
  if (drafter_name.empty()) return 0;
  if (const auto d = ResolveCatalogShortName(drafter_name)) {
    return d->approx_vram_gib;
  }
  return 0;
}

bool FitsBudget(const CatalogEntry& e, std::uint32_t budget_gib) {
  if (budget_gib == 0) return true;
  return e.approx_vram_gib <= budget_gib;
}

bool Recommended(const CatalogEntry& e, std::uint32_t budget_gib) {
  if (budget_gib == 0) return e.status == "qualified";
  // Prefer entries that leave comfortable room for context/KV cache (~20% or >= 2 GiB).
  const std::uint32_t with_drafter = e.approx_vram_gib + DrafterVramGib(e.drafter);
  const std::uint32_t usable =
      budget_gib > 4 ? budget_gib - std::max<std::uint32_t>(2, budget_gib / 10) : budget_gib;
  return e.status == "qualified" && e.approx_vram_gib <= usable &&
         (e.drafter.empty() || with_drafter <= usable);
}

std::string SerializeCatalogJson(const std::vector<CatalogEntry>& entries, std::uint32_t budget_gib,
                                 bool show_all) {
  std::string out = std::format(R"({{"budget_gib":{},"show_all":{},"models":[)", budget_gib,
                                show_all ? "true" : "false");
  for (std::size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) out.push_back(',');
    const CatalogEntry& e = entries[i];
    const bool fits = FitsBudget(e, budget_gib);
    const bool rec = Recommended(e, budget_gib);
    out.append("{\"short_name\":");
    base::json::AppendQuoted(e.short_name, out);
    out.append(",\"display_name\":");
    base::json::AppendQuoted(e.display_name, out);
    out.append(",\"repo\":");
    base::json::AppendQuoted(e.repo, out);
    out.append(",\"huggingface_url\":");
    base::json::AppendQuoted(HuggingFaceUrl(e.repo), out);
    out.append(",\"revision\":");
    base::json::AppendQuoted(e.revision, out);
    out.append(",\"format\":");
    base::json::AppendQuoted(e.format, out);
    out.append(",\"quant_filter\":");
    base::json::AppendQuoted(e.quant_filter, out);
    out.append(std::format(",\"approx_vram_gib\":{}", e.approx_vram_gib));
    out.append(",\"drafter\":");
    base::json::AppendQuoted(e.drafter, out);
    out.append(",\"modality\":");
    base::json::AppendQuoted(e.modality, out);
    out.append(",\"modalities\":[");
    const auto modalities = CatalogModalities(e.modality);
    for (std::size_t j = 0; j < modalities.size(); ++j) {
      if (j > 0) out.push_back(',');
      base::json::AppendQuoted(modalities[j], out);
    }
    out.append("],\"supported_parameters\":[");
    const auto params = CatalogSupportedParameters(e.modality);
    for (std::size_t j = 0; j < params.size(); ++j) {
      if (j > 0) out.push_back(',');
      base::json::AppendQuoted(params[j], out);
    }
    out.append("],\"status\":");
    base::json::AppendQuoted(e.status, out);
    out.append(std::format(R"(,"default":false,"fits":{},"recommended":{})",
                           fits ? "true" : "false", rec ? "true" : "false"));
    out.append(",\"summary\":");
    base::json::AppendQuoted(e.summary, out);
    out.push_back('}');
  }
  out.append("]}\n");
  return out;
}

std::string FormatCatalogTable(const std::vector<CatalogEntry>& entries, std::uint32_t budget_gib,
                               bool show_all) {
  std::string out;
  if (budget_gib > 0) {
    out += std::format("Curated model catalog (detected/selected budget: {} GiB{})\n", budget_gib,
                       show_all ? ", showing all" : ", filtered to fit");
  } else {
    out += "Curated model catalog (memory budget unknown; showing all)\n";
  }
  out += std::format("{:<28} {:<7} {:>6} {:<10} {:<10} {:<4} {}\n", "SHORT NAME", "FORMAT", "VRAM",
                     "MODALITY", "STATUS", "REC", "DRAFTER / REPO");
  out += std::string(100, '-') + "\n";
  for (const CatalogEntry& e : entries) {
    const std::string vram = std::format("{}G", e.approx_vram_gib);
    const auto* mark = FitsBudget(e, budget_gib) ? "" : "!";
    const std::string rec = Recommended(e, budget_gib) ? "*" : mark;
    const std::string tail =
        e.drafter.empty()
            ? std::format("{}@{}", e.repo,
                          e.revision.substr(0, std::min<std::size_t>(8, e.revision.size())))
            : std::format("+{} ({})", e.drafter, e.repo);
    out += std::format("{:<28} {:<7} {:>6} {:<10} {:<10} {:<4} {}\n", e.short_name, e.format, vram,
                       e.modality, e.status, rec, tail);
  }
  out += "\nInstall with: llmp install <short-name>\n";
  return out;
}

}  // namespace

std::span<const CatalogEntry> CuratedCatalog() { return kCatalog; }

std::optional<CatalogEntry> ResolveCatalogShortName(std::string_view name) {
  const std::string needle = LowerAscii(name);
  for (const CatalogEntry& e : kCatalog) {
    if (LowerAscii(e.short_name) == needle) {
      return e;
    }
  }
  return std::nullopt;
}

std::optional<CatalogEntry> FindCatalogByRepo(std::string_view repo) {
  if (repo.empty()) return std::nullopt;
  const std::string needle = LowerAscii(repo);
  for (const CatalogEntry& e : kCatalog) {
    if (LowerAscii(e.repo) == needle) {
      return e;
    }
  }
  return std::nullopt;
}

std::string HuggingFaceUrl(std::string_view repo) {
  if (repo.empty()) return {};
  if (repo.starts_with("https://") || repo.starts_with("http://")) {
    return std::string(repo);
  }
  return std::format("https://huggingface.co/{}", repo);
}

std::vector<std::string_view> CatalogModalities(std::string_view modality) {
  const std::string m = LowerAscii(modality);
  if (m == "vlm") return {"text", "image"};
  if (m == "decision") return {"text", "decision"};
  if (m == "image") return {"image"};
  if (m == "speech") return {"audio"};
  if (m == "asr") return {"audio", "text"};
  if (m == "rerank") return {"text", "rerank"};
  if (m == "moderation") return {"text", "moderation"};
  if (m == "embedding") return {"text", "embedding"};
  if (m == "video") return {"video"};
  if (m == "drafter") return {"drafter"};
  return {"text"};
}

std::vector<std::string_view> CatalogSupportedParameters(std::string_view modality) {
  const std::string m = LowerAscii(modality);
  if (m == "vlm") {
    return {"temperature",     "top_p",       "top_k", "max_tokens",  "stop", "stream",
            "response_format", "json_schema", "tools", "tool_choice", "input"};
  }
  if (m == "decision") {
    return {"state", "questions", "decision_attention_layout", "temperature", "max_tokens"};
  }
  if (m == "image") {
    return {"prompt", "negative_prompt", "size", "n", "num_inference_steps", "guidance_scale",
            "seed",   "response_format"};
  }
  if (m == "speech") {
    return {"input", "voice", "speed", "response_format", "reference_audio", "reference_text"};
  }
  if (m == "asr") {
    return {"file", "language", "prompt", "response_format"};
  }
  if (m == "rerank") return {"query", "documents", "top_n", "return_documents", "truncate"};
  if (m == "moderation") return {"input"};
  if (m == "embedding") {
    return {"input", "dimensions", "encoding_format"};
  }
  if (m == "video") {
    return {"prompt",         "size", "seconds", "fps", "num_inference_steps",
            "guidance_scale", "seed", "image"};
  }
  if (m == "drafter") {
    return {};
  }
  return {"temperature", "top_p",           "top_k",       "max_tokens", "stop",
          "stream",      "response_format", "json_schema", "tools",      "tool_choice"};
}

std::uint32_t DetectBudgetGib() {
  const auto devices = providers::ProbeDeviceTelemetry();
  if (!devices.empty()) {
    std::uint64_t best_bytes = 0;
    for (const auto& d : devices) {
      if (d.mem_total_bytes && *d.mem_total_bytes > best_bytes) {
        best_bytes = *d.mem_total_bytes;
      }
    }
    if (best_bytes > 0) {
      return static_cast<std::uint32_t>(best_bytes / kBytesPerGib);
    }
  }
  if (const auto avail = platform::AvailableMemoryBytes(); avail && *avail > 0) {
    return static_cast<std::uint32_t>(*avail / kBytesPerGib);
  }
  if (const auto total = platform::TotalMemoryBytes(); total && *total > 0) {
    return static_cast<std::uint32_t>(*total / kBytesPerGib);
  }
  return 0;
}

int Catalog(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  bool as_json = false;
  bool show_all = false;
  std::optional<std::uint32_t> budget_override;
  std::optional<std::string> modality_filter;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      return WriteText(out, kCatalogUsage) ? kExitOk : kExitFailure;
    }
    if (arg == "--json") {
      as_json = true;
    } else if (arg == "--all") {
      show_all = true;
    } else if (arg == "--budget-gib") {
      if (i + 1 >= args.size()) {
        WriteText(err, "llmp catalog: --budget-gib requires a positive integer\n");
        return kExitUsage;
      }
      const auto parsed = ParseU32(args[++i]);
      if (!parsed || *parsed == 0) {
        WriteText(err, "llmp catalog: --budget-gib must be a positive integer\n");
        return kExitUsage;
      }
      budget_override = parsed;
    } else if (arg == "--modality") {
      if (i + 1 >= args.size() || args[i + 1].empty()) {
        WriteText(err, "llmp catalog: --modality requires a value\n");
        return kExitUsage;
      }
      modality_filter = LowerAscii(args[++i]);
    } else {
      WriteText(err, std::format("llmp catalog: unknown option '{}'\n{}", arg, kCatalogUsage));
      return kExitUsage;
    }
  }

  const std::uint32_t budget_gib = budget_override.value_or(DetectBudgetGib());
  std::vector<CatalogEntry> entries;
  entries.reserve(kCatalog.size());
  for (const CatalogEntry& e : kCatalog) {
    if (modality_filter && LowerAscii(e.modality) != *modality_filter) {
      continue;
    }
    if (!show_all && budget_gib > 0 && !FitsBudget(e, budget_gib)) {
      continue;
    }
    entries.push_back(e);
  }

  // Rank recommended entries first, then by status (qualified first), then format
  // preference (NVFP4 > EXL3 > FP8 > MLX > GGUF > BF16), then fitting size descending.
  std::ranges::stable_sort(entries, [&](const CatalogEntry& a, const CatalogEntry& b) {
    const bool ra = Recommended(a, budget_gib);
    const bool rb = Recommended(b, budget_gib);
    if (ra != rb) return ra;
    const bool qa = (a.status == "qualified");
    const bool qb = (b.status == "qualified");
    if (qa != qb) return qa;
    const int fa = FormatRank(a.format);
    const int fb = FormatRank(b.format);
    if (fa != fb) return fa < fb;
    if (a.approx_vram_gib != b.approx_vram_gib) return a.approx_vram_gib > b.approx_vram_gib;
    return a.short_name < b.short_name;
  });

  const std::string text = as_json ? SerializeCatalogJson(entries, budget_gib, show_all)
                                   : FormatCatalogTable(entries, budget_gib, show_all);
  if (!WriteText(out, text)) {
    WriteText(err, "llmp catalog: cannot write to standard output\n");
    return kExitFailure;
  }
  return kExitOk;
}

}  // namespace llmp::cli
