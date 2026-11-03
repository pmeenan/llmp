// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/drafter_pipeline.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "format/encoding.h"
#include "ir/builder.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"

namespace llmp::model {
namespace {

namespace fs = std::filesystem;
namespace ref = kernels::reference;

std::optional<std::uint32_t> GetUint32(const base::json::Value& obj, std::string_view key) {
  const auto val = obj.find(key);
  if (!val) return std::nullopt;
  const auto i = val->int64();
  if (!i || *i < 0) return std::nullopt;
  return static_cast<std::uint32_t>(*i);
}

std::optional<bool> GetBool(const base::json::Value& obj, std::string_view key) {
  const auto val = obj.find(key);
  if (!val || !val->is_bool()) return std::nullopt;
  return val->boolean();
}

std::optional<std::string_view> GetString(const base::json::Value& obj, std::string_view key) {
  const auto val = obj.find(key);
  if (!val || !val->is_string()) return std::nullopt;
  return val->string();
}

std::vector<std::uint32_t> GetUint32Array(const base::json::Value& obj, std::string_view key) {
  std::vector<std::uint32_t> res;
  const auto val = obj.find(key);
  if (!val || !val->is_array()) return res;
  const std::size_t sz = val->size();
  res.reserve(sz);
  for (std::size_t i = 0; i < sz; ++i) {
    const auto item = val->at(i);
    const auto int_val = item.int64();
    if (int_val && *int_val >= 0) {
      res.push_back(static_cast<std::uint32_t>(*int_val));
    }
  }
  return res;
}

// Convert 16-bit bfloat16 to 32-bit float.
inline float DecodeBf16(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
  return std::bit_cast<float>(u);
}

// Convert 16-bit IEEE 754 half-precision float to 32-bit float.
inline float DecodeF16(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h >> 15U) & 1U;
  std::uint32_t exp = static_cast<std::uint32_t>(h >> 10U) & 0x1FU;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3FFU;
  std::uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign << 31U;
    } else {
      while ((mant & 0x400U) == 0) {
        mant <<= 1U;
        exp--;
      }
      exp++;
      mant &= 0x3FFU;
      f = (sign << 31U) | ((exp + (127 - 15)) << 23U) | (mant << 13U);
    }
  } else if (exp == 31) {
    f = (sign << 31U) | 0x7F800000U | (mant << 13U);
  } else {
    f = (sign << 31U) | ((exp + (127 - 15)) << 23U) | (mant << 13U);
  }
  return std::bit_cast<float>(f);
}

// Computes Root Mean Square Layer Normalization: y = (x / rms(x)) * weight.
std::vector<float> ComputeRmsNorm(std::span<const float> x, std::span<const float> weight,
                                  float eps) {
  const std::size_t n = x.size();
  if (n == 0) return {};
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + eps));
  std::vector<float> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    const float w = (i < weight.size()) ? weight[i] : 1.0f;
    y[i] = x[i] * scale * w;
  }
  return y;
}

std::expected<std::vector<float>, std::string> ReadFloatTensorSlice(
    std::ifstream& f, const base::SafetensorsFileHeader& hdr,
    const base::SafetensorsTensorHeader& th, std::size_t elem_offset, std::size_t elem_count) {
  std::uint64_t elem_bytes = 0;
  if (th.dtype == "BF16" || th.dtype == "F16") {
    elem_bytes = sizeof(std::uint16_t);
  } else if (th.dtype == "F32") {
    elem_bytes = sizeof(float);
  } else {
    return std::unexpected(std::format("unsupported tensor dtype {} for {}", th.dtype, th.name));
  }
  const std::uint64_t total_bytes = elem_count * elem_bytes;
  const std::uint64_t byte_start = th.data_begin + elem_offset * elem_bytes;
  if (byte_start + total_bytes > th.data_end || hdr.data_base + byte_start + total_bytes > hdr.file_size) {
    return std::unexpected(std::format("tensor slice out of bounds for {}", th.name));
  }
  f.seekg(static_cast<std::streamoff>(hdr.data_base + byte_start));
  if (!f.good()) {
    return std::unexpected(std::format("failed to seek to tensor {}", th.name));
  }
  std::vector<float> out(elem_count);
  if (th.dtype == "BF16") {
    std::vector<std::uint16_t> raw(elem_count);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != total_bytes) {
      return std::unexpected(std::format("failed to read tensor {}", th.name));
    }
    for (std::size_t i = 0; i < elem_count; ++i) {
      out[i] = DecodeBf16(raw[i]);
    }
  } else if (th.dtype == "F16") {
    std::vector<std::uint16_t> raw(elem_count);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(total_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != total_bytes) {
      return std::unexpected(std::format("failed to read tensor {}", th.name));
    }
    for (std::size_t i = 0; i < elem_count; ++i) {
      out[i] = DecodeF16(raw[i]);
    }
  } else {
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(total_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != total_bytes) {
      return std::unexpected(std::format("failed to read tensor {}", th.name));
    }
  }
  return out;
}

std::expected<std::vector<float>, std::string> ReadFullFloatTensor(
    std::ifstream& f, const base::SafetensorsFileHeader& hdr,
    const base::SafetensorsTensorHeader& th) {
  std::size_t count = 1;
  for (std::uint64_t d : th.shape) {
    count *= static_cast<std::size_t>(d);
  }
  if (th.dtype == "U8") {
    const auto* scale_th = hdr.FindTensor(std::string(th.name) + "_scale");
    if (!scale_th || scale_th->dtype != "F8_E4M3") {
      return std::unexpected(std::format("unsupported U8 tensor {} without F8_E4M3 scale", th.name));
    }
    const std::uint64_t code_bytes = count;
    const std::uint64_t scale_bytes = code_bytes / 8ULL;
    if (th.data_begin + code_bytes > th.data_end ||
        scale_th->data_begin + scale_bytes > scale_th->data_end) {
      return std::unexpected(std::format("NVFP4 tensor or scale out of bounds for {}", th.name));
    }
    std::vector<std::uint8_t> codes(code_bytes);
    f.seekg(static_cast<std::streamoff>(hdr.data_base + th.data_begin));
    f.read(reinterpret_cast<char*>(codes.data()), static_cast<std::streamsize>(code_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != code_bytes) {
      return std::unexpected(std::format("failed to read NVFP4 codes for {}", th.name));
    }
    std::vector<std::uint8_t> scales(scale_bytes);
    f.seekg(static_cast<std::streamoff>(hdr.data_base + scale_th->data_begin));
    f.read(reinterpret_cast<char*>(scales.data()), static_cast<std::streamsize>(scale_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != scale_bytes) {
      return std::unexpected(std::format("failed to read NVFP4 scales for {}", th.name));
    }
    float tensor_scale = 1.0F;
    if (const auto* scale2_th = hdr.FindTensor(std::string(th.name) + "_scale_2");
        scale2_th && scale2_th->dtype == "F32") {
      f.seekg(static_cast<std::streamoff>(hdr.data_base + scale2_th->data_begin));
      f.read(reinterpret_cast<char*>(&tensor_scale), sizeof(float));
    }
    std::vector<float> out(code_bytes * 2ULL);
    for (std::size_t i = 0; i < code_bytes; ++i) {
      const float s = ref::Ue4m3ToF32(scales[i / 8U]) * tensor_scale;
      const std::uint8_t byte = codes[i];
      out[2U * i + 0U] = ref::E2m1ToF32(static_cast<std::uint8_t>(byte & 0x0FU)) * s;
      out[2U * i + 1U] = ref::E2m1ToF32(static_cast<std::uint8_t>(byte >> 4U)) * s;
    }
    return out;
  }
  return ReadFloatTensorSlice(f, hdr, th, 0, count);
}

}  // namespace

std::expected<DrafterFamilyKind, std::string> ClassifyDrafterArchitecture(
    std::string_view architecture, std::string_view model_type) {
  if (architecture == "LlamaForCausalLMEagle3" || architecture == "EagleForCausalLM" ||
      architecture == "MiniMaxText01ForCausalLMEagle3" ||
      architecture == "MiniMaxM1ForCausalLMEagle3") {
    return DrafterFamilyKind::kEagle3;
  }
  if (architecture == "MistralEagleForCausalLM") {
    return DrafterFamilyKind::kMistralEagle;
  }
  if (architecture == "EagleCohereForCausalLM" ||
      (architecture.empty() && model_type == "cohere2")) {
    return DrafterFamilyKind::kCohereEagle;
  }
  if (architecture == "Gemma4AssistantForCausalLM" ||
      architecture == "Gemma4UnifiedAssistantForCausalLM" ||
      (architecture.empty() &&
       (model_type == "gemma4_assistant" || model_type == "gemma4_unified_assistant"))) {
    return DrafterFamilyKind::kGemma4Assistant;
  }
  if (architecture == "DFlash2DraftModel") {
    return DrafterFamilyKind::kDFlash2;
  }
  if (architecture == "DFlashLagunaForCausalLM" ||
      (architecture.empty() && model_type == "laguna")) {
    return DrafterFamilyKind::kDFlashLaguna;
  }
  if (architecture == "LiLiCorrDraftModel" || architecture == "DFlashLiLiCorr") {
    return DrafterFamilyKind::kDFlashLiLiCorr;
  }
  if (architecture == "DFlashDraftModel") {
    return DrafterFamilyKind::kDFlash;
  }
  if (architecture == "MuseGlimmerAssistantModel" ||
      (architecture.empty() && model_type == "muse_glimmer_assistant")) {
    return DrafterFamilyKind::kMuseGlimmerAssistant;
  }
  return std::unexpected(
      std::format("unknown or unsupported drafter architecture: '{}' (model_type '{}')",
                  architecture, model_type));
}

std::expected<DrafterConfigInfo, std::string> InspectDrafterConfig(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected(std::format("failed to parse JSON: {}", doc.error().ToString()));
  }

  const auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("config root is not an object");
  }

  DrafterConfigInfo info{};

  // Check architectures array
  const auto arch_val = root.find("architectures");
  std::vector<std::string> archs;
  if (arch_val && arch_val->is_array()) {
    for (std::size_t i = 0; i < arch_val->size(); ++i) {
      const auto a = arch_val->at(i);
      if (a.is_string()) {
        archs.emplace_back(a.string());
      }
    }
  }
  if (!archs.empty()) {
    info.architecture = archs[0];
  }

  const auto model_type_str = GetString(root, "model_type").value_or("");

  // Determine drafter family kind
  const bool has_dim = root.find("dim").has_value();
  const bool has_llama4_scaling = root.find("llama_4_scaling").has_value();
  const bool has_q_lora = root.find("q_lora_rank").has_value();
  const bool has_params_structure =
      has_dim && (has_llama4_scaling || has_q_lora || root.find("n_heads").has_value());

  if (has_params_structure && model_type_str.empty() && info.architecture.empty()) {
    info.family = DrafterFamilyKind::kMistralEagle;
    info.architecture = "MistralEagleForCausalLM";
  } else if (root.find("dflash_config").has_value() && root.find("dflash_config")->is_object() &&
             (GetString(*root.find("dflash_config"), "projector_type") == "lilicorr" ||
              GetBool(*root.find("dflash_config"), "lilicorr_enabled") == true) &&
             (info.architecture.empty() || info.architecture == "LiLiCorrDraftModel" ||
              info.architecture == "DFlashLiLiCorr" || info.architecture == "DFlashDraftModel")) {
    info.family = DrafterFamilyKind::kDFlashLiLiCorr;
  } else if (auto classified = ClassifyDrafterArchitecture(info.architecture, model_type_str)) {
    info.family = *classified;
  } else if (info.architecture.empty() &&
             (root.find("eagle_config").has_value() ||
              root.find("eagle_aux_hidden_state_layer_ids").has_value())) {
    info.family = DrafterFamilyKind::kEagle3;
  } else {
    return std::unexpected(classified.error());
  }

  // Nested text_config if present (e.g. Gemma 4 assistant)
  const auto text_config = root.find("text_config");

  // Read num_layers
  if (auto nl1 = GetUint32(root, "num_hidden_layers")) {
    info.num_layers = *nl1;
  } else if (auto nl2 = GetUint32(root, "n_layers")) {
    info.num_layers = *nl2;
  } else if (text_config && text_config->is_object()) {
    if (auto nl3 = GetUint32(*text_config, "num_hidden_layers")) {
      info.num_layers = *nl3;
    }
  }

  // Read hidden_size
  if (auto hs1 = GetUint32(root, "hidden_size")) {
    info.hidden_size = *hs1;
  } else if (auto hs2 = GetUint32(root, "dim")) {
    info.hidden_size = *hs2;
  } else if (text_config && text_config->is_object()) {
    if (auto hs3 = GetUint32(*text_config, "hidden_size")) {
      info.hidden_size = *hs3;
    }
  }

  // Read backbone_hidden_size
  if (auto bhs = GetUint32(root, "backbone_hidden_size")) {
    info.backbone_hidden_size = *bhs;
  }

  // Read intermediate_size
  if (auto is1 = GetUint32(root, "intermediate_size")) {
    info.intermediate_size = *is1;
  } else if (auto is2 = GetUint32(root, "hidden_dim")) {
    info.intermediate_size = *is2;
  } else if (text_config && text_config->is_object()) {
    if (auto is3 = GetUint32(*text_config, "intermediate_size")) {
      info.intermediate_size = *is3;
    }
  }

  // Read num_attention_heads
  if (auto ah1 = GetUint32(root, "num_attention_heads")) {
    info.num_attention_heads = *ah1;
  } else if (auto ah2 = GetUint32(root, "n_heads")) {
    info.num_attention_heads = *ah2;
  } else if (text_config && text_config->is_object()) {
    if (auto ah3 = GetUint32(*text_config, "num_attention_heads")) {
      info.num_attention_heads = *ah3;
    }
  }

  // Read num_kv_heads
  if (auto kvh1 = GetUint32(root, "num_key_value_heads")) {
    info.num_kv_heads = *kvh1;
  } else if (auto kvh2 = GetUint32(root, "n_kv_heads")) {
    info.num_kv_heads = *kvh2;
  } else if (text_config && text_config->is_object()) {
    if (auto kvh3 = GetUint32(*text_config, "num_key_value_heads")) {
      info.num_kv_heads = *kvh3;
    }
  }

  // Read head_dim
  if (auto hd1 = GetUint32(root, "head_dim")) {
    info.head_dim = *hd1;
  } else if (text_config && text_config->is_object()) {
    if (auto hd2 = GetUint32(*text_config, "head_dim")) {
      info.head_dim = *hd2;
    }
  } else if (info.num_attention_heads > 0 && info.hidden_size > 0) {
    info.head_dim = info.hidden_size / info.num_attention_heads;
  }

  // Read vocab_size
  if (auto vs1 = GetUint32(root, "vocab_size")) {
    info.vocab_size = *vs1;
  } else if (text_config && text_config->is_object()) {
    if (auto vs2 = GetUint32(*text_config, "vocab_size")) {
      info.vocab_size = *vs2;
    }
  }

  // Read draft_vocab_size
  if (auto dvs = GetUint32(root, "draft_vocab_size")) {
    info.draft_vocab_size = *dvs;
  } else {
    info.draft_vocab_size = info.vocab_size;
  }

  // DFlash config inspection
  const auto dflash_cfg = root.find("dflash_config");
  if (dflash_cfg && dflash_cfg->is_object()) {
    if (auto bs = GetUint32(*dflash_cfg, "block_size")) info.block_size = *bs;
    if (auto mt = GetUint32(*dflash_cfg, "mask_token_id")) info.mask_token_id = *mt;
    if (auto cgs = GetUint32(*dflash_cfg, "conv_group_size")) info.conv_group_size = *cgs;
    if (auto cks = GetUint32(*dflash_cfg, "conv_kernel_size")) info.conv_kernel_size = *cks;
    if (auto sr = GetUint32(*dflash_cfg, "selector_rank")) info.selector_rank = *sr;
    if (auto stk = GetUint32(*dflash_cfg, "selector_top_k")) info.selector_top_k = *stk;
    auto tlayers = GetUint32Array(*dflash_cfg, "target_layer_ids");
    if (!tlayers.empty()) info.target_layer_ids = std::move(tlayers);
    if (auto le = GetBool(*dflash_cfg, "lilicorr_enabled")) info.lilicorr_enabled = *le;
    if (auto ctk = GetUint32(*dflash_cfg, "lilicorr_candidate_topk"))
      info.lilicorr_candidate_topk = *ctk;
    if (auto lhs = GetUint32(*dflash_cfg, "lilicorr_hidden_size")) info.lilicorr_hidden_size = *lhs;
    if (auto lnl = GetUint32(*dflash_cfg, "lilicorr_num_layers")) info.lilicorr_num_layers = *lnl;
    if (auto lnh = GetUint32(*dflash_cfg, "lilicorr_num_heads")) info.lilicorr_num_heads = *lnh;
    if (auto lfd = GetUint32(*dflash_cfg, "lilicorr_factor_dim")) info.lilicorr_factor_dim = *lfd;
    if (const auto val = dflash_cfg->find("lilicorr_mlp_ratio")) {
      if (const auto f = val->float64()) info.lilicorr_mlp_ratio = static_cast<float>(*f);
    }
    if (const auto val = dflash_cfg->find("lilicorr_vector_eps")) {
      if (const auto f = val->float64()) info.lilicorr_vector_eps = static_cast<float>(*f);
    }
    if (const auto val = dflash_cfg->find("lilicorr_logit_scale")) {
      if (const auto f = val->float64()) info.lilicorr_logit_scale = static_cast<float>(*f);
    }
    if (auto asb = GetBool(*dflash_cfg, "attention_sink_bias")) info.attention_sink_bias = *asb;
  }

  if (auto asb = GetBool(root, "attention_sink_bias")) info.attention_sink_bias = *asb;

  if (info.block_size == 0) {
    if (auto bs = GetUint32(root, "block_size")) info.block_size = *bs;
  }
  if (info.mask_token_id == 0) {
    if (auto mt = GetUint32(root, "mask_token_id")) info.mask_token_id = *mt;
  }

  // Target layer IDs from root
  if (info.target_layer_ids.empty()) {
    auto tlayers = GetUint32Array(root, "eagle_aux_hidden_state_layer_ids");
    if (!tlayers.empty()) {
      info.target_layer_ids = std::move(tlayers);
    } else {
      tlayers = GetUint32Array(root, "target_layer_ids");
      if (!tlayers.empty()) {
        info.target_layer_ids = std::move(tlayers);
      }
    }
  }

  // Eagle config & norm_before_fc
  const auto eagle_cfg = root.find("eagle_config");
  if (eagle_cfg && eagle_cfg->is_object()) {
    if (auto nbf = GetBool(*eagle_cfg, "norm_before_fc")) info.norm_before_fc = *nbf;
    if (info.target_layer_ids.empty()) {
      auto tlayers = GetUint32Array(*eagle_cfg, "eagle_aux_hidden_state_layer_ids");
      if (!tlayers.empty()) info.target_layer_ids = std::move(tlayers);
    }
  }
  if (auto nbf = GetBool(root, "norm_before_fc")) {
    info.norm_before_fc = *nbf;
  }

  // Centroids for Gemma 4
  if (auto nc = GetUint32(root, "num_centroids")) {
    info.num_centroids = *nc;
  }
  if (auto ctk1 = GetUint32(root, "centroid_intermediate_top_k")) {
    info.centroid_top_k = *ctk1;
  } else if (auto ctk2 = GetUint32(root, "centroid_top_k")) {
    info.centroid_top_k = *ctk2;
  }

  // MLA parameters (Mistral Small 4 Eagle)
  if (auto qlr = GetUint32(root, "q_lora_rank")) {
    info.q_lora_rank = *qlr;
  }
  if (auto klr = GetUint32(root, "kv_lora_rank")) {
    info.kv_lora_rank = *klr;
  }

  return info;
}

std::expected<DrafterInspectionResult, std::string> InspectDrafterSafetensorsHeader(
    std::string_view safetensors_path, const DrafterConfigInfo& info) {
  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) {
    return std::unexpected(hdr.error());
  }

  const auto& tensors = hdr->tensors;
  DrafterInspectionResult result{};
  result.config = info;
  result.safetensors_path = std::string(safetensors_path);
  result.tensor_names.reserve(tensors.size());

  auto FindTensor = [&](std::string_view name) -> const base::SafetensorsTensorHeader* {
    return hdr->FindTensor(name);
  };

  for (const auto& th : tensors) {
    result.tensor_names.push_back(th.name);
    result.total_tensor_bytes += th.TotalBytes();
  }

  // Family-specific structure verification
  switch (info.family) {
    case DrafterFamilyKind::kEagle3: {
      const auto* fc = FindTensor("fc.weight");
      if (!fc) fc = FindTensor("eagle_linear.weight");
      if (!fc) {
        return std::unexpected("EAGLE-3 missing fc.weight projection tensor");
      }
      if (info.norm_before_fc) {
        if (!FindTensor("input_norm.weight")) {
          return std::unexpected("EAGLE-3 norm_before_fc=true missing input_norm.weight");
        }
      }
      const bool has_hidden_norm = FindTensor("hidden_norm.weight") ||
                                   FindTensor("midlayer.hidden_norm.weight") ||
                                   FindTensor("layers.0.hidden_norm.weight");
      if (!has_hidden_norm) {
        return std::unexpected("EAGLE-3 missing hidden_norm.weight");
      }
      break;
    }

    case DrafterFamilyKind::kMistralEagle: {
      const auto* el = FindTensor("eagle_linear.weight");
      if (!el) {
        return std::unexpected("Mistral EAGLE missing eagle_linear.weight projection tensor");
      }
      if (info.q_lora_rank > 0) {
        const bool has_mla = FindTensor("layers.0.attention.wq_a.weight") ||
                             FindTensor("layers.0.attention.q_a_norm.weight") ||
                             FindTensor("layers.0.attention.kv_a_norm.weight");
        if (!has_mla) {
          return std::unexpected("Mistral Small 4 EAGLE missing MLA attention projections");
        }
      }
      break;
    }

    case DrafterFamilyKind::kCohereEagle: {
      const auto* fc = FindTensor("model.fc.weight");
      if (!fc) fc = FindTensor("fc.weight");
      if (!fc) {
        return std::unexpected("Cohere EAGLE missing fc.weight projection tensor");
      }
      break;
    }

    case DrafterFamilyKind::kGemma4Assistant: {
      const auto* pre_proj = FindTensor("pre_projection.weight");
      const auto* post_proj = FindTensor("post_projection.weight");
      if (!pre_proj || !post_proj) {
        return std::unexpected(
            "Gemma 4 Assistant missing pre_projection or post_projection weights");
      }
      if (info.num_centroids > 0) {
        const auto* centroids = FindTensor("masked_embedding.centroids.weight");
        const auto* ordering = FindTensor("masked_embedding.token_ordering");
        if (centroids && !ordering) {
          return std::unexpected("Gemma 4 Assistant has centroids but missing token_ordering");
        }
      }
      break;
    }

    case DrafterFamilyKind::kDFlash: {
      if (!FindTensor("fc.weight") || !FindTensor("hidden_norm.weight")) {
        return std::unexpected("DFlash missing fc.weight or hidden_norm.weight");
      }
      break;
    }

    case DrafterFamilyKind::kDFlashLaguna: {
      if (!FindTensor("fc.weight") || !FindTensor("hidden_norm.weight")) {
        return std::unexpected("Laguna DFlash missing fc.weight or hidden_norm.weight");
      }
      if (!FindTensor("aux_hidden_norms.0.weight")) {
        return std::unexpected("Laguna DFlash missing aux_hidden_norms.0.weight");
      }
      break;
    }

    case DrafterFamilyKind::kDFlash2: {
      if (!FindTensor("fc.weight") || !FindTensor("hidden_norm.weight")) {
        return std::unexpected("DFlash2 missing fc.weight or hidden_norm.weight");
      }
      if (!FindTensor("candidate_selector.hidden_projection.weight") ||
          !FindTensor("candidate_selector.predecessor_codebook") ||
          !FindTensor("candidate_selector.successor_codebook")) {
        return std::unexpected("DFlash2 missing candidate_selector codebooks or projection");
      }
      if (!FindTensor("layers.0.attention_conv.base_kernel") ||
          !FindTensor("layers.0.mlp_conv.base_kernel")) {
        return std::unexpected("DFlash2 missing dynamic conv base_kernel weights");
      }
      break;
    }

    case DrafterFamilyKind::kDFlashLiLiCorr: {
      if (!FindTensor("fc.weight") || !FindTensor("hidden_norm.weight")) {
        return std::unexpected("LiLiCorr missing fc.weight or hidden_norm.weight");
      }
      for (std::uint32_t i = 0; i < info.num_layers; ++i) {
        const std::string attn_conv = std::format("layers.{}.attention_conv.base_kernel", i);
        const std::string attn_proj =
            std::format("layers.{}.attention_conv.kernel_projection.weight", i);
        const std::string mlp_conv = std::format("layers.{}.mlp_conv.base_kernel", i);
        const std::string mlp_proj = std::format("layers.{}.mlp_conv.kernel_projection.weight", i);
        if (!FindTensor(attn_conv) || !FindTensor(attn_proj) || !FindTensor(mlp_conv) ||
            !FindTensor(mlp_proj)) {
          return std::unexpected(
              std::format("LiLiCorr missing conv kernel tensors in layer {}", i));
        }
        if (info.attention_sink_bias) {
          const std::string sink = std::format("layers.{}.self_attn.attention_sink_bias", i);
          if (!FindTensor(sink)) {
            return std::unexpected(
                std::format("LiLiCorr missing attention_sink_bias in layer {}", i));
          }
        }
      }
      if (info.lilicorr_enabled) {
        if (!FindTensor("lilicorr.anchor_norm.weight") ||
            !FindTensor("lilicorr.anchor_out_head.weight") ||
            !FindTensor("lilicorr.factor_input_proj.weight") ||
            !FindTensor("lilicorr.in_head.weight") || !FindTensor("lilicorr.out_head.weight")) {
          return std::unexpected("LiLiCorr missing core lilicorr projection tensors");
        }
      }
      break;
    }

    case DrafterFamilyKind::kMuseGlimmerAssistant: {
      if (!FindTensor("encoder.fc.weight") || !FindTensor("encoder.output_norm_enc.weight")) {
        return std::unexpected("Muse Glimmer Assistant missing encoder.fc or output_norm_enc");
      }
      break;
    }
  }

  return result;
}

std::expected<DrafterInspectionResult, std::string> InspectDrafterDirectory(
    std::string_view dir_path) {
  const fs::path root(dir_path);
  if (!fs::exists(root) || !fs::is_directory(root)) {
    return std::unexpected(std::format("directory does not exist: {}", dir_path));
  }

  fs::path config_file = root / "config.json";
  if (!fs::exists(config_file)) {
    config_file = root / "params.json";
  }
  if (!fs::exists(config_file)) {
    return std::unexpected(
        std::format("neither config.json nor params.json found in {}", dir_path));
  }

  std::ifstream cfg_in(config_file);
  if (!cfg_in.is_open()) {
    return std::unexpected(std::format("failed to open config file: {}", config_file.string()));
  }

  std::string cfg_text((std::istreambuf_iterator<char>(cfg_in)), std::istreambuf_iterator<char>());

  auto info = InspectDrafterConfig(cfg_text);
  if (!info) {
    return std::unexpected(info.error());
  }

  // Find safetensors file
  fs::path st_file = root / "model.safetensors";
  if (!fs::exists(st_file)) {
    st_file = root / "consolidated.safetensors";
  }
  if (!fs::exists(st_file)) {
    st_file = root / "worker-000-000.safetensors";
  }
  if (!fs::exists(st_file)) {
    for (const auto& entry : fs::directory_iterator(root)) {
      if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
        st_file = entry.path();
        break;
      }
    }
  }

  if (!fs::exists(st_file)) {
    return std::unexpected(std::format("no .safetensors file found in {}", dir_path));
  }

  auto inspection = InspectDrafterSafetensorsHeader(st_file.string(), *info);
  if (!inspection) {
    return std::unexpected(inspection.error());
  }

  inspection->config_path = config_file.string();
  return inspection;
}

std::expected<MaskedEmbeddingCentroidData, std::string> LoadMaskedEmbeddingCentroids(
    std::string_view safetensors_path, std::uint32_t num_centroids, std::uint32_t hidden_size,
    std::uint32_t vocab_size) {
  if (num_centroids == 0 || hidden_size == 0 || vocab_size == 0 ||
      vocab_size % num_centroids != 0) {
    return std::unexpected("invalid centroid dimensions");
  }

  std::size_t total_c_elements = 0;
  if (__builtin_mul_overflow(static_cast<std::size_t>(num_centroids),
                             static_cast<std::size_t>(hidden_size), &total_c_elements)) {
    return std::unexpected("centroid element count overflow");
  }

  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) return std::unexpected(hdr.error());

  const base::SafetensorsTensorHeader* c_hdr = hdr->FindTensor("masked_embedding.centroids.weight");
  const base::SafetensorsTensorHeader* o_hdr = hdr->FindTensor("masked_embedding.token_ordering");

  if (!c_hdr || !o_hdr) {
    return std::unexpected("safetensors missing masked_embedding centroids or token_ordering");
  }

  if (c_hdr->shape.size() != 2 || c_hdr->shape[0] != num_centroids ||
      c_hdr->shape[1] != hidden_size) {
    return std::unexpected("masked_embedding.centroids.weight shape mismatch");
  }
  if (o_hdr->shape.size() != 1 || o_hdr->shape[0] != vocab_size) {
    return std::unexpected("masked_embedding.token_ordering shape mismatch");
  }

  std::uint64_t c_elem_bytes = 0;
  if (c_hdr->dtype == "BF16" || c_hdr->dtype == "F16") {
    c_elem_bytes = sizeof(std::uint16_t);
  } else if (c_hdr->dtype == "F32") {
    c_elem_bytes = sizeof(float);
  } else {
    return std::unexpected(std::format("unsupported centroid dtype: {}", c_hdr->dtype));
  }

  std::uint64_t o_elem_bytes = 0;
  if (o_hdr->dtype == "I64") {
    o_elem_bytes = sizeof(std::int64_t);
  } else if (o_hdr->dtype == "I32") {
    o_elem_bytes = sizeof(std::int32_t);
  } else {
    return std::unexpected(std::format("unsupported token_ordering dtype: {}", o_hdr->dtype));
  }

  std::uint64_t expected_c_bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(total_c_elements), c_elem_bytes,
                             &expected_c_bytes)) {
    return std::unexpected("centroid byte size overflow");
  }
  std::uint64_t expected_o_bytes = 0;
  if (__builtin_mul_overflow(static_cast<std::uint64_t>(vocab_size), o_elem_bytes,
                             &expected_o_bytes)) {
    return std::unexpected("token_ordering byte size overflow");
  }

  if (c_hdr->data_end < c_hdr->data_begin ||
      c_hdr->data_end - c_hdr->data_begin != expected_c_bytes) {
    return std::unexpected("centroid data_offsets length mismatch");
  }
  if (o_hdr->data_end < o_hdr->data_begin ||
      o_hdr->data_end - o_hdr->data_begin != expected_o_bytes) {
    return std::unexpected("token_ordering data_offsets length mismatch");
  }

  const std::uint64_t base_offset = hdr->data_base;
  const std::uint64_t file_size = hdr->file_size;
  if (base_offset > file_size || c_hdr->data_end > file_size - base_offset ||
      o_hdr->data_end > file_size - base_offset) {
    return std::unexpected("centroid or token_ordering offsets exceed safetensors file size");
  }

  std::ifstream f(std::string(safetensors_path), std::ios::binary);
  if (!f.is_open()) {
    return std::unexpected("failed to open safetensors file");
  }

  MaskedEmbeddingCentroidData data{};
  data.num_centroids = num_centroids;
  data.hidden_size = hidden_size;
  data.vocab_size = vocab_size;
  data.centroids.resize(total_c_elements);

  f.seekg(static_cast<std::streamoff>(base_offset + c_hdr->data_begin));
  if (!f.good()) {
    return std::unexpected("failed to seek to centroids tensor");
  }
  if (c_hdr->dtype == "BF16") {
    std::vector<std::uint16_t> raw(total_c_elements);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expected_c_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != expected_c_bytes) {
      return std::unexpected("failed to read centroids tensor");
    }
    for (std::size_t i = 0; i < total_c_elements; ++i) {
      data.centroids[i] = DecodeBf16(raw[i]);
    }
  } else if (c_hdr->dtype == "F16") {
    std::vector<std::uint16_t> raw(total_c_elements);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(expected_c_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != expected_c_bytes) {
      return std::unexpected("failed to read centroids tensor");
    }
    for (std::size_t i = 0; i < total_c_elements; ++i) {
      data.centroids[i] = DecodeF16(raw[i]);
    }
  } else {
    f.read(reinterpret_cast<char*>(data.centroids.data()),
           static_cast<std::streamsize>(expected_c_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != expected_c_bytes) {
      return std::unexpected("failed to read centroids tensor");
    }
  }

  data.token_ordering.resize(vocab_size);
  f.seekg(static_cast<std::streamoff>(base_offset + o_hdr->data_begin));
  if (!f.good()) {
    return std::unexpected("failed to seek to token_ordering tensor");
  }
  if (o_hdr->dtype == "I64") {
    f.read(reinterpret_cast<char*>(data.token_ordering.data()),
           static_cast<std::streamsize>(expected_o_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != expected_o_bytes) {
      return std::unexpected("failed to read token_ordering tensor");
    }
  } else {
    std::vector<std::int32_t> raw32(vocab_size);
    f.read(reinterpret_cast<char*>(raw32.data()), static_cast<std::streamsize>(expected_o_bytes));
    if (static_cast<std::uint64_t>(f.gcount()) != expected_o_bytes) {
      return std::unexpected("failed to read token_ordering tensor");
    }
    for (std::size_t i = 0; i < vocab_size; ++i) {
      data.token_ordering[i] = raw32[i];
    }
  }

  auto lookup = BuildMaskedEmbeddingCentroidLookup(data.token_ordering, num_centroids, vocab_size);
  if (!lookup) {
    return std::unexpected(lookup.error());
  }
  data.token_to_centroid = std::move(*lookup);

  return data;
}

std::expected<std::vector<std::uint32_t>, std::string> BuildMaskedEmbeddingCentroidLookup(
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t vocab_size) {
  if (num_centroids == 0 || vocab_size == 0 || (vocab_size % num_centroids) != 0) {
    return std::unexpected("invalid centroid or vocabulary dimensions");
  }
  if (token_ordering.size() != vocab_size) {
    return std::unexpected("token_ordering size does not match vocab_size");
  }
  const std::size_t cluster_size = vocab_size / num_centroids;
  std::vector<std::uint8_t> seen(vocab_size, 0);
  std::vector<std::uint32_t> token_to_centroid(vocab_size, 0);
  for (std::size_t idx = 0; idx < vocab_size; ++idx) {
    const std::int64_t val = token_ordering[idx];
    if (val < 0 || val >= static_cast<std::int64_t>(vocab_size)) {
      return std::unexpected("token_ordering entry out of vocab bounds");
    }
    const auto uval = static_cast<std::size_t>(val);
    if (seen[uval] != 0) {
      return std::unexpected("token_ordering contains duplicate token ID (not a permutation)");
    }
    seen[uval] = 1;
    token_to_centroid[uval] = static_cast<std::uint32_t>(idx / cluster_size);
  }
  return token_to_centroid;
}

std::optional<std::uint32_t> LookupMaskedEmbeddingCentroid(
    std::uint32_t token_id, const MaskedEmbeddingCentroidData& table) {
  if (token_id >= table.token_to_centroid.size()) {
    return std::nullopt;
  }
  return table.token_to_centroid[token_id];
}

std::optional<std::uint32_t> LookupMaskedEmbeddingCentroid(
    std::uint32_t token_id, std::span<const std::int64_t> token_ordering,
    std::uint32_t num_centroids) {
  if (num_centroids == 0 || token_ordering.empty() ||
      (token_ordering.size() % num_centroids) != 0) {
    return std::nullopt;
  }
  const std::size_t cluster_size = token_ordering.size() / num_centroids;
  if (cluster_size == 0) return std::nullopt;

  for (std::size_t idx = 0; idx < token_ordering.size(); ++idx) {
    if (token_ordering[idx] == static_cast<std::int64_t>(token_id)) {
      return static_cast<std::uint32_t>(idx / cluster_size);
    }
  }
  return std::nullopt;
}

std::vector<std::uint32_t> EvaluateGemma4CentroidShortlist(
    std::span<const float> query_vec, std::span<const float> centroids_weight,
    std::span<const std::int64_t> token_ordering, std::uint32_t num_centroids,
    std::uint32_t hidden_size, std::uint32_t vocab_size, std::uint32_t centroid_top_k) {
  if (num_centroids == 0 || hidden_size == 0 || vocab_size == 0 || centroid_top_k == 0) {
    return {};
  }
  if (query_vec.size() < hidden_size ||
      centroids_weight.size() < static_cast<std::size_t>(num_centroids) * hidden_size ||
      token_ordering.size() < vocab_size) {
    return {};
  }

  const std::size_t cluster_size = vocab_size / num_centroids;
  if (cluster_size == 0) return {};

  std::vector<std::pair<std::uint32_t, float>> centroid_scores;
  centroid_scores.reserve(num_centroids);

  for (std::uint32_t c = 0; c < num_centroids; ++c) {
    double dot = 0.0;
    const std::size_t c_offset = static_cast<std::size_t>(c) * hidden_size;
    for (std::uint32_t j = 0; j < hidden_size; ++j) {
      dot +=
          static_cast<double>(query_vec[j]) * static_cast<double>(centroids_weight[c_offset + j]);
    }
    centroid_scores.emplace_back(c, static_cast<float>(dot));
  }

  const std::size_t k = std::min<std::size_t>(centroid_top_k, centroid_scores.size());
  std::partial_sort(centroid_scores.begin(),
                    centroid_scores.begin() + static_cast<std::ptrdiff_t>(k), centroid_scores.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });

  std::vector<std::uint32_t> shortlist;
  shortlist.reserve(k * cluster_size);

  for (std::size_t i = 0; i < k; ++i) {
    const std::uint32_t c = centroid_scores[i].first;
    const std::size_t start = static_cast<std::size_t>(c) * cluster_size;
    for (std::size_t j = 0; j < cluster_size; ++j) {
      shortlist.push_back(static_cast<std::uint32_t>(token_ordering[start + j]));
    }
  }

  return shortlist;
}

std::vector<float> ExecuteEagle3ConcatFc(std::span<const float> aux_hidden_states,
                                         std::span<const float> input_norm_weight,
                                         std::span<const float> fc_weight,
                                         std::uint32_t hidden_size, std::uint32_t num_aux_layers,
                                         bool norm_before_fc, float eps) {
  if (hidden_size == 0 || num_aux_layers == 0) return {};
  const std::size_t total_in = static_cast<std::size_t>(hidden_size) * num_aux_layers;
  if (aux_hidden_states.size() < total_in ||
      fc_weight.size() < static_cast<std::size_t>(hidden_size) * total_in) {
    return {};
  }

  std::vector<float> norm_aux;
  std::span<const float> effective_in = aux_hidden_states.subspan(0, total_in);
  if (norm_before_fc && !input_norm_weight.empty()) {
    norm_aux = ComputeRmsNorm(effective_in, input_norm_weight, eps);
    effective_in = norm_aux;
  }

  std::vector<float> fc_out(hidden_size, 0.0f);
  for (std::uint32_t i = 0; i < hidden_size; ++i) {
    double sum = 0.0;
    const std::size_t row_offset = static_cast<std::size_t>(i) * total_in;
    for (std::size_t j = 0; j < total_in; ++j) {
      sum += static_cast<double>(fc_weight[row_offset + j]) * static_cast<double>(effective_in[j]);
    }
    fc_out[i] = static_cast<float>(sum);
  }
  return fc_out;
}

std::vector<float> EvaluateEagle3FeatureFusion(
    std::span<const float> aux_hidden_states, std::span<const float> input_norm_weight,
    std::span<const float> fc_weight, std::span<const float> token_embed,
    std::span<const float> input_layernorm_weight, std::span<const float> hidden_norm_weight,
    std::uint32_t hidden_size, std::uint32_t num_aux_layers, bool norm_before_fc, float eps) {
  if (hidden_size == 0) return {};
  auto fc_out = ExecuteEagle3ConcatFc(aux_hidden_states, input_norm_weight, fc_weight, hidden_size,
                                      num_aux_layers, norm_before_fc, eps);
  if (fc_out.empty()) return {};
  if (token_embed.size() < hidden_size) return {};

  auto norm_embed =
      ComputeRmsNorm(token_embed.subspan(0, hidden_size), input_layernorm_weight, eps);
  auto norm_fc = ComputeRmsNorm(fc_out, hidden_norm_weight, eps);

  std::vector<float> fused(2 * hidden_size);
  std::copy(norm_embed.begin(), norm_embed.end(), fused.begin());
  std::copy(norm_fc.begin(), norm_fc.end(),
            fused.begin() + static_cast<std::ptrdiff_t>(hidden_size));
  return fused;
}

std::vector<float> ExecuteDFlashHiddenContextFc(std::span<const float> target_hidden_states,
                                                std::span<const float> fc_weight,
                                                std::span<const float> hidden_norm_weight,
                                                std::span<const float> aux_norms_weights,
                                                std::uint32_t hidden_size,
                                                std::uint32_t num_target_layers, float eps) {
  if (hidden_size == 0 || num_target_layers == 0) return {};
  const std::size_t total_in = static_cast<std::size_t>(hidden_size) * num_target_layers;
  if (target_hidden_states.size() < total_in ||
      fc_weight.size() < static_cast<std::size_t>(hidden_size) * total_in) {
    return {};
  }

  std::vector<float> norm_in;
  std::span<const float> in_span = target_hidden_states.subspan(0, total_in);
  if (!aux_norms_weights.empty() && aux_norms_weights.size() >= total_in) {
    norm_in.resize(total_in);
    for (std::uint32_t k = 0; k < num_target_layers; ++k) {
      const std::size_t offset = static_cast<std::size_t>(k) * hidden_size;
      auto slice_norm = ComputeRmsNorm(in_span.subspan(offset, hidden_size),
                                       aux_norms_weights.subspan(offset, hidden_size), eps);
      std::copy(slice_norm.begin(), slice_norm.end(),
                norm_in.begin() + static_cast<std::ptrdiff_t>(offset));
    }
    in_span = norm_in;
  }

  std::vector<float> fc_out(hidden_size, 0.0f);
  for (std::uint32_t i = 0; i < hidden_size; ++i) {
    double sum = 0.0;
    const std::size_t row_offset = static_cast<std::size_t>(i) * total_in;
    for (std::size_t j = 0; j < total_in; ++j) {
      sum += static_cast<double>(fc_weight[row_offset + j]) * static_cast<double>(in_span[j]);
    }
    fc_out[i] = static_cast<float>(sum);
  }

  if (!hidden_norm_weight.empty()) {
    fc_out = ComputeRmsNorm(fc_out, hidden_norm_weight, eps);
  }
  return fc_out;
}

std::vector<std::pair<std::uint32_t, float>> EvaluateDFlash2CandidateSelector(
    std::span<const float> h, std::span<const float> hidden_proj_weight,
    std::span<const float> pred_codebook, std::span<const float> succ_codebook,
    std::uint32_t prev_token, std::uint32_t hidden_size, std::uint32_t vocab_size,
    std::uint32_t rank, std::uint32_t top_k) {
  if (rank == 0 || vocab_size == 0 || top_k == 0 || hidden_size == 0) return {};
  if (h.size() < hidden_size ||
      hidden_proj_weight.size() < static_cast<std::size_t>(rank) * hidden_size) {
    return {};
  }
  if (succ_codebook.size() < static_cast<std::size_t>(vocab_size) * rank) return {};

  std::vector<float> q(rank, 0.0f);
  for (std::uint32_t r = 0; r < rank; ++r) {
    double sum = 0.0;
    const std::size_t row_offset = static_cast<std::size_t>(r) * hidden_size;
    for (std::uint32_t j = 0; j < hidden_size; ++j) {
      sum += static_cast<double>(hidden_proj_weight[row_offset + j]) * static_cast<double>(h[j]);
    }
    q[r] = static_cast<float>(sum);
  }

  if (prev_token < vocab_size &&
      pred_codebook.size() >= static_cast<std::size_t>(vocab_size) * rank) {
    const std::size_t pred_offset = static_cast<std::size_t>(prev_token) * rank;
    for (std::uint32_t r = 0; r < rank; ++r) {
      q[r] += pred_codebook[pred_offset + r];
    }
  }

  std::vector<std::pair<std::uint32_t, float>> candidates;
  candidates.reserve(vocab_size);

  for (std::uint32_t v = 0; v < vocab_size; ++v) {
    double dot = 0.0;
    const std::size_t succ_offset = static_cast<std::size_t>(v) * rank;
    for (std::uint32_t r = 0; r < rank; ++r) {
      dot += static_cast<double>(q[r]) * static_cast<double>(succ_codebook[succ_offset + r]);
    }
    candidates.emplace_back(v, static_cast<float>(dot));
  }

  const std::size_t k = std::min<std::size_t>(top_k, candidates.size());
  std::partial_sort(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(k),
                    candidates.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
  candidates.resize(k);
  return candidates;
}

std::expected<std::uint32_t, std::string> MapDrafterToTargetVocab(
    std::uint32_t draft_token, std::uint32_t draft_vocab_size, std::uint32_t target_vocab_size,
    std::span<const std::uint32_t> vocab_map) {
  if (draft_token >= draft_vocab_size) {
    return std::unexpected(
        std::format("draft token {} exceeds draft vocab size {}", draft_token, draft_vocab_size));
  }
  if (!vocab_map.empty()) {
    if (draft_token >= vocab_map.size()) {
      return std::unexpected(
          std::format("draft token {} out of vocab_map range {}", draft_token, vocab_map.size()));
    }
    const std::uint32_t mapped = vocab_map[draft_token];
    if (mapped >= target_vocab_size) {
      return std::unexpected(
          std::format("mapped token {} exceeds target vocab size {}", mapped, target_vocab_size));
    }
    return mapped;
  }
  if (draft_token >= target_vocab_size) {
    return std::unexpected(
        std::format("draft token {} exceeds target vocab size {}", draft_token, target_vocab_size));
  }
  return draft_token;
}

std::vector<float> ComputeMtpStageLogits(std::span<const float> hidden_state,
                                         std::span<const float> norm_weight,
                                         std::span<const float> head_weight,
                                         std::uint32_t hidden_size, std::uint32_t vocab_size,
                                         float eps) {
  if (hidden_size == 0 || vocab_size == 0) return {};
  if (hidden_state.size() < hidden_size) return {};
  if (head_weight.size() < static_cast<std::size_t>(vocab_size) * hidden_size) return {};

  auto norm_h = ComputeRmsNorm(hidden_state.subspan(0, hidden_size), norm_weight, eps);
  std::vector<float> logits(vocab_size, 0.0f);

  for (std::uint32_t v = 0; v < vocab_size; ++v) {
    double dot = 0.0;
    const std::size_t head_offset = static_cast<std::size_t>(v) * hidden_size;
    for (std::uint32_t j = 0; j < hidden_size; ++j) {
      dot += static_cast<double>(head_weight[head_offset + j]) * static_cast<double>(norm_h[j]);
    }
    logits[v] = static_cast<float>(dot);
  }

  return logits;
}

std::expected<void, std::string> VerifyDrafterTargetAlignment(const DrafterConfigInfo& drafter,
                                                              std::uint32_t target_hidden_size,
                                                              std::uint32_t target_num_layers,
                                                              std::uint32_t target_vocab_size) {
  if (drafter.backbone_hidden_size > 0 && drafter.backbone_hidden_size != target_hidden_size) {
    return std::unexpected(
        std::format("drafter backbone_hidden_size {} does not match target hidden_size {}",
                    drafter.backbone_hidden_size, target_hidden_size));
  }

  if (drafter.family == DrafterFamilyKind::kEagle3 ||
      drafter.family == DrafterFamilyKind::kDFlash ||
      drafter.family == DrafterFamilyKind::kDFlash2 ||
      drafter.family == DrafterFamilyKind::kDFlashLaguna ||
      drafter.family == DrafterFamilyKind::kDFlashLiLiCorr ||
      drafter.family == DrafterFamilyKind::kMuseGlimmerAssistant) {
    if (drafter.hidden_size != target_hidden_size) {
      return std::unexpected(
          std::format("drafter hidden_size {} does not match target hidden_size {}",
                      drafter.hidden_size, target_hidden_size));
    }
  }

  for (const auto layer : drafter.target_layer_ids) {
    if (layer >= target_num_layers) {
      return std::unexpected(std::format(
          "drafter target layer index {} exceeds target layer count {}", layer, target_num_layers));
    }
  }

  if (drafter.draft_vocab_size > 0 && drafter.draft_vocab_size > target_vocab_size) {
    return std::unexpected(std::format("drafter draft_vocab_size {} exceeds target_vocab_size {}",
                                       drafter.draft_vocab_size, target_vocab_size));
  }

  return {};
}

std::expected<std::vector<float>, std::string> EvaluateLiLiCorrDynamicConv(
    std::span<const float> input_sequence, std::span<const float> base_kernel,
    std::span<const float> kernel_projection_weight, std::uint32_t num_tokens,
    std::uint32_t hidden_size, std::uint32_t factor_dim, std::uint32_t kernel_size,
    std::uint32_t group_size) {
  if (num_tokens == 0 || hidden_size == 0 || factor_dim == 0 || kernel_size == 0 ||
      group_size == 0 || (hidden_size % group_size) != 0) {
    return std::unexpected("invalid dynamic convolution dimensions or non-divisible group_size");
  }
  const std::uint32_t num_groups = hidden_size / group_size;
  const std::uint32_t expected_single = num_groups * kernel_size;
  const std::uint32_t expected_dual = 2U * num_groups * kernel_size;
  if (factor_dim != expected_single && factor_dim != expected_dual) {
    return std::unexpected(std::format(
        "dynamic convolution factor_dim {} does not match num_groups * kernel_size ({}) or "
        "2 * num_groups * kernel_size ({})",
        factor_dim, expected_single, expected_dual));
  }
  if (input_sequence.size() < static_cast<std::size_t>(num_tokens) * hidden_size ||
      base_kernel.size() < static_cast<std::size_t>(kernel_size) * 2U * hidden_size ||
      kernel_projection_weight.size() < static_cast<std::size_t>(factor_dim) * hidden_size) {
    return std::unexpected("dynamic convolution input or weight buffer too small");
  }

  std::vector<float> out(static_cast<std::size_t>(num_tokens) * hidden_size, 0.0f);
  std::vector<float> p(factor_dim, 0.0f);

  for (std::uint32_t t = 0; t < num_tokens; ++t) {
    const float* xt = input_sequence.data() + static_cast<std::size_t>(t) * hidden_size;
    for (std::uint32_t j = 0; j < factor_dim; ++j) {
      double sum = 0.0;
      const float* row =
          kernel_projection_weight.data() + static_cast<std::size_t>(j) * hidden_size;
      for (std::uint32_t c = 0; c < hidden_size; ++c) {
        sum += static_cast<double>(row[c]) * static_cast<double>(xt[c]);
      }
      p[j] = static_cast<float>(sum);
    }

    float* yt = out.data() + static_cast<std::size_t>(t) * hidden_size;
    for (std::uint32_t c = 0; c < hidden_size; ++c) {
      const std::uint32_t g = c / group_size;
      double accum = 0.0;
      for (std::uint32_t k = 0; k < kernel_size; ++k) {
        if (t >= k) {
          const std::size_t factor_idx0 = static_cast<std::size_t>(g) * kernel_size + k;
          const std::size_t base_idx0 = (static_cast<std::size_t>(k) * 2U + 0U) * hidden_size + c;
          const std::size_t base_idx1 = (static_cast<std::size_t>(k) * 2U + 1U) * hidden_size + c;
          const float w0 = base_kernel[base_idx0];
          const float w1 = base_kernel[base_idx1];
          float dyn_w = 0.0f;
          if (factor_dim == expected_dual) {
            const std::size_t factor_idx1 =
                static_cast<std::size_t>(expected_single) + factor_idx0;
            dyn_w = w0 * (1.0f + p[factor_idx0]) + w1 * p[factor_idx1];
          } else {
            dyn_w = w0 + w1 * p[factor_idx0];
          }
          const float prev_x = input_sequence[(static_cast<std::size_t>(t - k) * hidden_size) + c];
          accum += static_cast<double>(dyn_w) * static_cast<double>(prev_x);
        }
      }
      yt[c] = static_cast<float>(accum);
    }
  }
  return out;
}

std::vector<float> ExecuteLiLiCorrDynamicConv1d(std::span<const float> input_sequence,
                                                std::span<const float> base_kernel,
                                                std::span<const float> kernel_projection_weight,
                                                std::uint32_t num_tokens, std::uint32_t hidden_size,
                                                std::uint32_t factor_dim, std::uint32_t kernel_size,
                                                std::uint32_t group_size) {
  auto res = EvaluateLiLiCorrDynamicConv(input_sequence, base_kernel, kernel_projection_weight,
                                         num_tokens, hidden_size, factor_dim, kernel_size,
                                         group_size);
  if (!res) return {};
  return std::move(*res);
}

std::expected<NemotronBoltConfigInfo, std::string> InspectNemotronBoltPuzzleConfig(
    std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) {
    return std::unexpected(std::format("failed to parse JSON: {}", doc.error().ToString()));
  }

  const auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("config root is not an object");
  }

  NemotronBoltConfigInfo info{};
  info.model_type = GetString(root, "model_type").value_or("");

  const auto llm = root.find("llm_config");
  if (!llm || !llm->is_object()) {
    return std::unexpected("missing llm_config in Nemotron-Bolt config");
  }

  info.llm_model_type = GetString(*llm, "model_type").value_or("");
  info.moe_latent_size = GetUint32(*llm, "moe_latent_size").value_or(0);
  info.moe_shared_expert_intermediate_size =
      GetUint32(*llm, "moe_shared_expert_intermediate_size").value_or(0);
  info.n_shared_experts = GetUint32(*llm, "n_shared_experts").value_or(0);
  info.num_experts = GetUint32(*llm, "num_experts").value_or(0);

  const auto lbt = llm->find("layers_block_type");
  if (lbt && lbt->is_array()) {
    const std::size_t sz = lbt->size();
    info.layers_block_type.reserve(sz);
    for (std::size_t i = 0; i < sz; ++i) {
      const auto item = lbt->at(i);
      if (item.is_string()) {
        const std::string_view s = item.string();
        info.layers_block_type.emplace_back(s);
        if (s == "mamba") {
          info.num_mamba_layers++;
        } else if (s == "moe") {
          info.num_moe_layers++;
        } else if (s == "attention") {
          info.num_attention_layers++;
        }
      }
    }
  }
  info.num_layers = static_cast<std::uint32_t>(info.layers_block_type.size());

  const auto bc = llm->find("block_configs");
  if (bc && bc->is_array()) {
    const std::size_t sz = bc->size();
    info.block_configs.reserve(sz);
    for (std::size_t i = 0; i < sz; ++i) {
      const auto item = bc->at(i);
      if (item.is_object()) {
        NemotronBoltBlockConfig b{};
        b.block_type = GetString(item, "block_type").value_or("");
        b.moe_intermediate_size = GetUint32(item, "moe_intermediate_size").value_or(0);
        b.n_routed_experts = GetUint32(item, "n_routed_experts").value_or(0);
        b.num_experts_per_tok = GetUint32(item, "num_experts_per_tok").value_or(0);
        info.block_configs.push_back(std::move(b));
      }
    }
  }

  return info;
}

std::expected<NemotronBoltConfigInfo, std::string> InspectNemotronBoltDirectory(
    std::string_view dir_path) {
  const fs::path root(dir_path);
  if (!fs::exists(root) || !fs::is_directory(root)) {
    return std::unexpected(std::format("directory does not exist: {}", dir_path));
  }

  const fs::path config_file = root / "config.json";
  if (!fs::exists(config_file)) {
    return std::unexpected(std::format("config.json not found in {}", dir_path));
  }

  bool has_weights =
      fs::exists(root / "model.safetensors.index.json") || fs::exists(root / "model.safetensors");
  if (!has_weights) {
    for (const auto& entry : fs::directory_iterator(root)) {
      if (entry.path().extension() == ".safetensors") {
        has_weights = true;
        break;
      }
    }
  }
  if (!has_weights) {
    return std::unexpected(std::format("no safetensors weights found in {}", dir_path));
  }

  std::ifstream cfg_in(config_file);
  if (!cfg_in.is_open()) {
    return std::unexpected(std::format("failed to open {}", config_file.string()));
  }
  std::string json_text((std::istreambuf_iterator<char>(cfg_in)), std::istreambuf_iterator<char>());
  cfg_in.close();

  return InspectNemotronBoltPuzzleConfig(json_text);
}

// -----------------------------------------------------------------------------
// Production IR Graph Builders, Reference Executor Runners & Safetensors Loaders
// -----------------------------------------------------------------------------

std::expected<Eagle3FeatureFusionWeights, std::string> LoadEagle3FeatureFusionSafetensors(
    std::string_view safetensors_path, std::uint32_t token_id) {
  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) return std::unexpected(hdr.error());

  const auto* fc_hdr = hdr->FindTensor("fc.weight");
  if (!fc_hdr) fc_hdr = hdr->FindTensor("model.fc.weight");
  if (!fc_hdr) fc_hdr = hdr->FindTensor("eagle_linear.weight");
  if (!fc_hdr || fc_hdr->shape.size() != 2 || fc_hdr->shape[0] == 0 ||
      (fc_hdr->shape[1] % fc_hdr->shape[0]) != 0) {
    return std::unexpected("EAGLE-3 safetensors missing valid 2D fc.weight");
  }

  const auto hidden_size = static_cast<std::uint32_t>(fc_hdr->shape[0]);
  const auto num_aux_layers = static_cast<std::uint32_t>(fc_hdr->shape[1] / fc_hdr->shape[0]);

  const auto* in_ln_hdr = hdr->FindTensor("midlayer.input_layernorm.weight");
  if (!in_ln_hdr) in_ln_hdr = hdr->FindTensor("layers.0.input_layernorm.weight");
  if (!in_ln_hdr) in_ln_hdr = hdr->FindTensor("model.layers.0.input_layernorm.weight");
  if (!in_ln_hdr) in_ln_hdr = hdr->FindTensor("layers.0.attention_norm.weight");

  const auto* hid_norm_hdr = hdr->FindTensor("midlayer.hidden_norm.weight");
  if (!hid_norm_hdr) hid_norm_hdr = hdr->FindTensor("layers.0.hidden_norm.weight");
  if (!hid_norm_hdr) hid_norm_hdr = hdr->FindTensor("hidden_norm.weight");

  if (!in_ln_hdr || !hid_norm_hdr) {
    return std::unexpected("EAGLE-3 safetensors missing input_layernorm or hidden_norm");
  }

  std::ifstream f(std::string(safetensors_path), std::ios::binary);
  if (!f.is_open()) {
    return std::unexpected("failed to open EAGLE-3 safetensors file");
  }

  Eagle3FeatureFusionWeights w{};
  w.hidden_size = hidden_size;
  w.num_aux_layers = num_aux_layers;

  auto fc = ReadFullFloatTensor(f, *hdr, *fc_hdr);
  if (!fc) return std::unexpected(fc.error());
  w.fc_weight = std::move(*fc);

  auto in_ln = ReadFullFloatTensor(f, *hdr, *in_ln_hdr);
  if (!in_ln) return std::unexpected(in_ln.error());
  w.input_layernorm_weight = std::move(*in_ln);

  auto hid_n = ReadFullFloatTensor(f, *hdr, *hid_norm_hdr);
  if (!hid_n) return std::unexpected(hid_n.error());
  w.hidden_norm_weight = std::move(*hid_n);

  if (const auto* in_norm_hdr = hdr->FindTensor("input_norm.weight")) {
    auto in_norm = ReadFullFloatTensor(f, *hdr, *in_norm_hdr);
    if (!in_norm) return std::unexpected(in_norm.error());
    w.input_norm_weight = std::move(*in_norm);
    w.norm_before_fc = true;
  }

  const auto* emb_hdr = hdr->FindTensor("embed_tokens.weight");
  if (!emb_hdr) emb_hdr = hdr->FindTensor("model.embed_tokens.weight");
  if (emb_hdr && emb_hdr->shape.size() == 2 && emb_hdr->shape[1] == hidden_size &&
      token_id < emb_hdr->shape[0]) {
    auto emb = ReadFloatTensorSlice(f, *hdr, *emb_hdr,
                                    static_cast<std::size_t>(token_id) * hidden_size, hidden_size);
    if (!emb) return std::unexpected(emb.error());
    w.token_embedding = std::move(*emb);
  } else {
    w.token_embedding.assign(hidden_size, 0.25f);
  }

  return w;
}


std::expected<DFlash2DynamicConvWeights, std::string> LoadDFlash2DynamicConvSafetensors(
    std::string_view safetensors_path, std::uint32_t layer_index, bool mlp_branch,
    std::uint32_t group_size) {
  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) return std::unexpected(hdr.error());

  const std::string prefix = std::format("layers.{}.{}_conv.", layer_index,
                                         mlp_branch ? "mlp" : "attention");
  const auto* bk_hdr = hdr->FindTensor(prefix + "base_kernel");
  const auto* kp_hdr = hdr->FindTensor(prefix + "kernel_projection.weight");
  if (!bk_hdr || !kp_hdr || bk_hdr->shape.size() != 3 || kp_hdr->shape.size() != 2) {
    return std::unexpected("DFlash2 safetensors missing dynamic conv tensors");
  }

  std::ifstream f(std::string(safetensors_path), std::ios::binary);
  if (!f.is_open()) {
    return std::unexpected("failed to open DFlash2 safetensors file");
  }

  DFlash2DynamicConvWeights w{};
  w.kernel_size = static_cast<std::uint32_t>(bk_hdr->shape[0]);
  w.hidden_size = static_cast<std::uint32_t>(bk_hdr->shape[2]);
  w.group_size = group_size;
  w.factor_dim = static_cast<std::uint32_t>(kp_hdr->shape[0]);

  auto bk = ReadFullFloatTensor(f, *hdr, *bk_hdr);
  if (!bk) return std::unexpected(bk.error());
  w.base_kernel = std::move(*bk);

  auto kp = ReadFullFloatTensor(f, *hdr, *kp_hdr);
  if (!kp) return std::unexpected(kp.error());
  w.kernel_projection_weight = std::move(*kp);

  return w;
}


std::expected<DFlash2CandidateSelectorWeights, std::string> LoadDFlash2CandidateSelectorSafetensors(
    std::string_view safetensors_path, std::uint32_t max_vocab_rows) {
  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) return std::unexpected(hdr.error());

  const auto* hp_hdr = hdr->FindTensor("candidate_selector.hidden_projection.weight");
  const auto* pred_hdr = hdr->FindTensor("candidate_selector.predecessor_codebook");
  const auto* succ_hdr = hdr->FindTensor("candidate_selector.successor_codebook");
  if (!hp_hdr || !pred_hdr || !succ_hdr || hp_hdr->shape.size() != 2 ||
      pred_hdr->shape.size() != 2 || succ_hdr->shape.size() != 2) {
    return std::unexpected("DFlash2 safetensors missing candidate_selector tensors");
  }

  const auto rank = static_cast<std::uint32_t>(hp_hdr->shape[0]);
  const auto hidden_size = static_cast<std::uint32_t>(hp_hdr->shape[1]);
  const auto full_vocab = static_cast<std::uint32_t>(succ_hdr->shape[0]);
  const std::uint32_t vocab_rows =
      max_vocab_rows > 0 ? std::min(full_vocab, max_vocab_rows) : full_vocab;

  std::ifstream f(std::string(safetensors_path), std::ios::binary);
  if (!f.is_open()) {
    return std::unexpected("failed to open DFlash2 safetensors file");
  }

  DFlash2CandidateSelectorWeights w{};
  w.hidden_size = hidden_size;
  w.rank = rank;
  w.vocab_size = vocab_rows;

  auto hp = ReadFullFloatTensor(f, *hdr, *hp_hdr);
  if (!hp) return std::unexpected(hp.error());
  w.hidden_projection = std::move(*hp);

  auto pred =
      ReadFloatTensorSlice(f, *hdr, *pred_hdr, 0, static_cast<std::size_t>(vocab_rows) * rank);
  if (!pred) return std::unexpected(pred.error());
  w.predecessor_codebook = std::move(*pred);

  auto succ =
      ReadFloatTensorSlice(f, *hdr, *succ_hdr, 0, static_cast<std::size_t>(vocab_rows) * rank);
  if (!succ) return std::unexpected(succ.error());
  w.successor_codebook = std::move(*succ);

  return w;
}


std::expected<LiLiCorrScorerWeights, std::string> LoadLiLiCorrScorerSafetensors(
    std::string_view safetensors_path) {
  auto hdr = base::ReadSafetensorsFileHeader(safetensors_path, 100ULL * 1024ULL * 1024ULL);
  if (!hdr) return std::unexpected(hdr.error());

  std::ifstream f(std::string(safetensors_path), std::ios::binary);
  if (!f.is_open()) {
    return std::unexpected("failed to open LiLiCorr safetensors file");
  }

  auto read_named = [&](std::string_view name,
                        std::vector<std::uint64_t>* shape_out = nullptr)
      -> std::expected<std::vector<float>, std::string> {
    const auto* th = hdr->FindTensor(name);
    if (!th) return std::unexpected(std::format("missing tensor {}", name));
    if (shape_out) {
      *shape_out = th->shape;
      if (th->dtype == "U8" && !shape_out->empty()) {
        shape_out->back() *= 2ULL;
      }
    }
    return ReadFullFloatTensor(f, *hdr, *th);
  };

  LiLiCorrScorerWeights w{};
  std::vector<std::uint64_t> ctx_shape;
  auto ctx_w = read_named("lilicorr.context_proj.weight", &ctx_shape);
  if (!ctx_w || ctx_shape.size() != 2) return std::unexpected("invalid context_proj.weight");
  w.hidden_size = static_cast<std::uint32_t>(ctx_shape[0]);
  w.backbone_width = static_cast<std::uint32_t>(ctx_shape[1]);
  w.context_proj_weight = std::move(*ctx_w);

  std::vector<std::uint64_t> in_head_shape;
  auto in_w = read_named("lilicorr.in_head.weight", &in_head_shape);
  if (!in_w || in_head_shape.size() != 2) return std::unexpected("invalid in_head.weight");
  w.factor_dim = static_cast<std::uint32_t>(in_head_shape[0]);
  w.in_head_weight = std::move(*in_w);

  auto load_into = [&](std::string_view name, std::vector<float>& dst) -> std::expected<void, std::string> {
    auto v = read_named(name);
    if (!v) return std::unexpected(v.error());
    dst = std::move(*v);
    return {};
  };

  if (auto r = load_into("lilicorr.context_proj.bias", w.context_proj_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.pass_hidden_proj.weight", w.pass_hidden_proj_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.pass_hidden_proj.bias", w.pass_hidden_proj_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.token_proj.weight", w.token_proj_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.token_proj.bias", w.token_proj_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.factor_input_proj.weight", w.factor_input_proj_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.factor_input_proj.bias", w.factor_input_proj_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.in_head.bias", w.in_head_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.output_norm.weight", w.output_norm_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.out_head.weight", w.out_head_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.out_head.bias", w.out_head_bias); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.anchor_norm.weight", w.anchor_norm_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.anchor_out_head.weight", w.anchor_out_head_weight); !r) return std::unexpected(r.error());
  if (auto r = load_into("lilicorr.anchor_out_head.bias", w.anchor_out_head_bias); !r) return std::unexpected(r.error());

  return w;
}


}  // namespace llmp::model
