// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "support/embedding_reference.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/json.h"

namespace llmp::model {
namespace {

std::optional<std::uint32_t> GetUint32(const base::json::Value& obj, std::string_view key) {
  const auto val = obj.find(key);
  if (!val) return std::nullopt;
  const auto i = val->int64();
  if (!i || *i < 0) return std::nullopt;
  return static_cast<std::uint32_t>(*i);
}

std::optional<double> GetDouble(const base::json::Value& obj, std::string_view key) {
  const auto val = obj.find(key);
  if (!val) return std::nullopt;
  return val->float64();
}

float Bf16ToF32(std::uint16_t u) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16U;
  float f = 0.0F;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

float F16ToF32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
  const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
  const std::uint32_t fraction = bits & 0x03FFU;
  std::uint32_t encoded = sign;
  if (exponent == 31) {
    encoded |= 0x7F800000U;
    if (fraction != 0) {
      encoded |= (fraction << 13U) | (1U << 22U);
    }
  } else if (exponent != 0) {
    encoded |= ((exponent + 112U) << 23U) | (fraction << 13U);
  } else if (fraction != 0) {
    const auto high = static_cast<unsigned>(31 - std::countl_zero(fraction));
    encoded |= (static_cast<std::uint32_t>(high + 103U) << 23U) |
               ((fraction ^ (1U << high)) << (23U - high));
  }
  float f = 0.0F;
  std::memcpy(&f, &encoded, sizeof(float));
  return f;
}

std::expected<void, std::string> ReadSafetensorsTensorF32(
    std::ifstream& ifs, std::uint64_t data_base, const base::json::Value& root,
    std::string_view name, std::span<const std::uint64_t> expected_shape, std::vector<float>& out) {
  const auto t_val = root.find(name);
  if (!t_val || !t_val->is_object()) {
    return std::unexpected(std::format("missing tensor '{}' in safetensors header", name));
  }
  const auto dtype_val = t_val->find("dtype");
  if (!dtype_val || !dtype_val->is_string()) {
    return std::unexpected(std::format("missing dtype for tensor '{}'", name));
  }
  const std::string_view dtype = dtype_val->string();

  const auto shape_val = t_val->find("shape");
  if (!shape_val || !shape_val->is_array() || shape_val->size() != expected_shape.size()) {
    return std::unexpected(std::format("unexpected rank for tensor '{}'", name));
  }
  std::size_t elem_count = 1;
  for (std::size_t d = 0; d < expected_shape.size(); ++d) {
    const auto dim_i = shape_val->at(d).int64();
    if (!dim_i || static_cast<std::uint64_t>(*dim_i) != expected_shape[d]) {
      return std::unexpected(std::format("shape mismatch on dim {} for tensor '{}'", d, name));
    }
    elem_count *= static_cast<std::size_t>(*dim_i);
  }

  const auto offsets_val = t_val->find("data_offsets");
  if (!offsets_val || !offsets_val->is_array() || offsets_val->size() != 2) {
    return std::unexpected(std::format("missing data_offsets for tensor '{}'", name));
  }
  const auto start_opt = offsets_val->at(0).int64();
  const auto end_opt = offsets_val->at(1).int64();
  if (!start_opt || !end_opt || *start_opt < 0 || *end_opt < *start_opt) {
    return std::unexpected(std::format("invalid data_offsets for tensor '{}'", name));
  }
  const auto byte_len = static_cast<std::size_t>(*end_opt - *start_opt);
  const std::size_t elem_bytes = (dtype == "F32") ? 4 : (dtype == "BF16" || dtype == "F16") ? 2 : 0;
  if (elem_bytes == 0 || byte_len != elem_count * elem_bytes) {
    return std::unexpected(
        std::format("unsupported dtype '{}' or byte length mismatch for '{}'", dtype, name));
  }

  ifs.seekg(static_cast<std::streamoff>(data_base + static_cast<std::uint64_t>(*start_opt)),
            std::ios::beg);
  out.resize(elem_count);
  if (dtype == "F32") {
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
  } else {
    std::vector<std::uint16_t> raw(elem_count);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(byte_len));
    if (!ifs) {
      return std::unexpected(std::format("failed reading data for tensor '{}'", name));
    }
    if (dtype == "BF16") {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = Bf16ToF32(raw[i]);
      }
    } else {
      for (std::size_t i = 0; i < elem_count; ++i) {
        out[i] = F16ToF32(raw[i]);
      }
    }
  }
  return {};
}

}  // namespace

std::expected<EmbeddingGemma2ConfigInfo, std::string> InspectEmbeddingGemma2Config(
    std::string_view config_json) {
  auto doc = base::json::Parse(config_json);
  if (!doc) {
    return std::unexpected("failed to parse config JSON: " + doc.error().ToString());
  }

  const auto root = doc->root();
  if (!root.is_object()) {
    return std::unexpected("config root is not an object");
  }

  EmbeddingGemma2ConfigInfo info{};

  const auto model_type_val = root.find("model_type");
  if (!model_type_val || !model_type_val->is_string()) {
    return std::unexpected("missing or invalid model_type in config.json");
  }
  info.model_type = std::string(model_type_val->string());
  if (info.model_type != "embedding_gemma2") {
    return std::unexpected("unexpected model_type: " + info.model_type +
                           " (expected embedding_gemma2)");
  }

  info.boi_token_id = GetUint32(root, "boi_token_id").value_or(0);
  info.eoi_token_id = GetUint32(root, "eoi_token_id").value_or(0);
  info.image_token_id = GetUint32(root, "image_token_id").value_or(0);
  info.boa_token_id = GetUint32(root, "boa_token_id").value_or(0);
  info.eoa_token_id =
      GetUint32(root, "eoa_token_id").value_or(GetUint32(root, "eoa_token_index").value_or(0));
  info.audio_token_id = GetUint32(root, "audio_token_id").value_or(0);
  info.video_token_id = GetUint32(root, "video_token_id").value_or(0);

  const auto text_cfg = root.find("text_config");
  if (!text_cfg || !text_cfg->is_object()) {
    return std::unexpected("missing or invalid text_config in config.json");
  }

  info.text_layers = GetUint32(*text_cfg, "num_hidden_layers").value_or(0);
  info.text_hidden_size = GetUint32(*text_cfg, "hidden_size").value_or(0);
  info.text_intermediate_size = GetUint32(*text_cfg, "intermediate_size").value_or(0);
  info.embedding_dim = GetUint32(*text_cfg, "embedding_dim").value_or(0);
  info.ple_hidden_size = GetUint32(*text_cfg, "hidden_size_per_layer_input").value_or(0);
  info.vocab_size = GetUint32(*text_cfg, "vocab_size").value_or(0);
  info.max_position_embeddings = GetUint32(*text_cfg, "max_position_embeddings").value_or(0);
  info.sliding_window = GetUint32(*text_cfg, "sliding_window").value_or(0);
  info.sliding_head_dim = GetUint32(*text_cfg, "head_dim").value_or(0);
  info.sliding_num_heads = GetUint32(*text_cfg, "num_attention_heads").value_or(0);
  info.sliding_num_kv_heads = GetUint32(*text_cfg, "num_key_value_heads").value_or(0);

  const auto rope_params = text_cfg->find("rope_parameters");
  if (rope_params && rope_params->is_object()) {
    const auto sliding_rope = rope_params->find("sliding_attention");
    if (sliding_rope && sliding_rope->is_object()) {
      info.sliding_rope_theta = GetDouble(*sliding_rope, "rope_theta").value_or(0.0);
    }
    const auto full_rope = rope_params->find("full_attention");
    if (full_rope && full_rope->is_object()) {
      info.full_rope_theta = GetDouble(*full_rope, "rope_theta").value_or(0.0);
    }
  }

  const auto layer_types = text_cfg->find("layer_types");
  if (layer_types && layer_types->is_array()) {
    for (std::size_t i = 0; i < layer_types->size(); ++i) {
      const auto elem = layer_types->at(i);
      if (elem.is_string() && elem.string() == "full_attention") {
        info.full_attention_layers.push_back(static_cast<std::uint32_t>(i));
      }
    }
  }

  const auto per_layer_cfg = text_cfg->find("per_layer_config");
  if (per_layer_cfg && per_layer_cfg->is_object()) {
    for (std::size_t i = 0; i < per_layer_cfg->size(); ++i) {
      const auto layer_obj = per_layer_cfg->member(i);
      if (layer_obj.is_object()) {
        const auto hd = GetUint32(layer_obj, "head_dim");
        if (hd) info.full_head_dim = *hd;
        const auto nkv = GetUint32(layer_obj, "num_key_value_heads");
        if (nkv) info.full_num_kv_heads = *nkv;
      }
    }
  }

  const auto vision_cfg = root.find("vision_config");
  if (vision_cfg && vision_cfg->is_object()) {
    info.vision_layers = GetUint32(*vision_cfg, "num_hidden_layers").value_or(0);
    info.vision_hidden_size = GetUint32(*vision_cfg, "hidden_size").value_or(0);
    info.vision_patch_size = GetUint32(*vision_cfg, "patch_size").value_or(0);
    info.vision_pooling_kernel_size = GetUint32(*vision_cfg, "pooling_kernel_size").value_or(0);
    info.vision_default_output_length = GetUint32(*vision_cfg, "default_output_length").value_or(0);
  }

  const auto audio_cfg = root.find("audio_config");
  if (audio_cfg && audio_cfg->is_object()) {
    info.audio_layers = GetUint32(*audio_cfg, "num_hidden_layers").value_or(0);
    info.audio_hidden_size = GetUint32(*audio_cfg, "hidden_size").value_or(0);
    info.audio_output_proj_dims = GetUint32(*audio_cfg, "output_proj_dims").value_or(0);
    info.audio_chunk_size = GetUint32(*audio_cfg, "attention_chunk_size").value_or(0);
    info.audio_context_left = GetUint32(*audio_cfg, "attention_context_left").value_or(0);
    info.audio_conv_kernel_size = GetUint32(*audio_cfg, "conv_kernel_size").value_or(0);
  }

  if (info.text_layers == 0 || info.text_hidden_size == 0 || info.embedding_dim == 0) {
    return std::unexpected("text configuration dimensions must be positive");
  }
  if (info.sliding_window != 512) {
    return std::unexpected("expected sliding_window == 512, got " +
                           std::to_string(info.sliding_window));
  }

  return info;
}

std::expected<std::string, std::string> ResolveEmbeddingTaskPrefix(
    std::string_view task_name, std::string_view document_title) {
  if (task_name == "Retrieval-query" || task_name == "query" || task_name == "SearchQuery" ||
      task_name == "Retrieval" || task_name == "Reranking" || task_name == "BitextMining") {
    return "task: search result | query: ";
  }

  if (task_name == "Retrieval-document" || task_name == "Document" || task_name == "document") {
    if (document_title.empty()) {
      return "title: none | text: ";
    }
    return "title: " + std::string(document_title) + " | text: ";
  }

  if (task_name == "CodeRetrieval" || task_name == "InstructionRetrieval") {
    return "task: code retrieval | query: ";
  }

  if (task_name == "Classification" || task_name == "MultilabelClassification") {
    return "task: classification | query: ";
  }

  if (task_name == "Clustering") {
    return "task: clustering | query: ";
  }

  if (task_name == "FactChecking") {
    return "task: fact checking | query: ";
  }

  if (task_name == "QuestionAnswering") {
    return "task: question answering | query: ";
  }

  if (task_name == "STS" || task_name == "PairClassification" ||
      task_name == "SentenceSimilarity" || task_name == "Summarization") {
    return "task: sentence similarity | query: ";
  }

  return std::unexpected("unknown embedding task name: " + std::string(task_name));
}

std::expected<EmbeddingGemma2HeadWeights, std::string> LoadEmbeddingGemma2HeadSafetensors(
    std::string_view path, std::uint32_t hidden_dim, std::uint32_t embedding_dim) {
  if (hidden_dim == 0 || embedding_dim == 0) {
    return std::unexpected("hidden_dim and embedding_dim must be positive");
  }
  std::ifstream ifs{std::string(path), std::ios::binary};
  if (!ifs.is_open()) {
    return std::unexpected(std::format("failed to open safetensors file: {}", path));
  }

  std::uint64_t header_len = 0;
  ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
  if (!ifs || header_len == 0 || header_len > 64ULL * 1024ULL * 1024ULL) {
    return std::unexpected("invalid safetensors header length");
  }

  std::string header_json(header_len, '\0');
  ifs.read(header_json.data(), static_cast<std::streamsize>(header_len));
  if (!ifs) {
    return std::unexpected("failed to read safetensors header JSON");
  }

  auto doc = base::json::Parse(header_json);
  if (!doc || !doc->root().is_object()) {
    return std::unexpected("failed to parse safetensors header JSON");
  }

  const std::uint64_t data_base = sizeof(header_len) + header_len;
  const auto root = doc->root();

  EmbeddingGemma2HeadWeights weights;
  weights.hidden_dim = hidden_dim;
  weights.embedding_dim = embedding_dim;

  const std::uint64_t norm_shape[1] = {hidden_dim};
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root, "language_model.norm.weight",
                                        norm_shape, weights.norm_weight);
      !r) {
    return std::unexpected(r.error());
  }

  const std::uint64_t proj_shape[2] = {embedding_dim, hidden_dim};
  if (auto r = ReadSafetensorsTensorF32(ifs, data_base, root,
                                        "language_model.embedding_projection.weight", proj_shape,
                                        weights.embedding_projection_weight);
      !r) {
    return std::unexpected(r.error());
  }

  return weights;
}

std::expected<std::vector<float>, std::string> MeanPoolHiddenStates(
    std::span<const float> hidden_states, std::span<const std::uint8_t> attention_mask,
    std::uint32_t seq_len, std::uint32_t hidden_dim) {
  if (seq_len == 0 || hidden_dim == 0) {
    return std::unexpected("seq_len and hidden_dim must be positive");
  }
  const auto expected_total = static_cast<std::size_t>(seq_len) * hidden_dim;
  if (hidden_states.size() != expected_total) {
    return std::unexpected("hidden_states size (" + std::to_string(hidden_states.size()) +
                           ") does not match seq_len * hidden_dim (" +
                           std::to_string(expected_total) + ")");
  }
  if (!attention_mask.empty() && attention_mask.size() != seq_len) {
    return std::unexpected("attention_mask size (" + std::to_string(attention_mask.size()) +
                           ") does not match seq_len (" + std::to_string(seq_len) + ")");
  }

  std::vector<float> pooled(hidden_dim, 0.0F);
  std::uint32_t active_count = 0;

  for (std::uint32_t t = 0; t < seq_len; ++t) {
    if (!attention_mask.empty() && attention_mask[t] == 0) {
      continue;
    }
    ++active_count;
    const auto* token_hidden = hidden_states.data() + static_cast<std::size_t>(t) * hidden_dim;
    for (std::uint32_t i = 0; i < hidden_dim; ++i) {
      pooled[i] += token_hidden[i];
    }
  }

  if (active_count == 0) {
    return std::unexpected("mean pooling active token count is zero");
  }

  const float inv_n = 1.0F / static_cast<float>(active_count);
  for (std::uint32_t i = 0; i < hidden_dim; ++i) {
    pooled[i] *= inv_n;
  }

  return pooled;
}

std::expected<std::vector<float>, std::string> ProjectMeanPooledEmbedding(
    std::span<const float> pooled_hidden, std::span<const float> projection_weight,
    std::uint32_t hidden_dim, std::uint32_t embedding_dim) {
  if (hidden_dim == 0 || embedding_dim == 0) {
    return std::unexpected("hidden_dim and embedding_dim must be positive");
  }
  if (pooled_hidden.size() != hidden_dim) {
    return std::unexpected("pooled_hidden size (" + std::to_string(pooled_hidden.size()) +
                           ") does not match hidden_dim (" + std::to_string(hidden_dim) + ")");
  }
  const auto expected_weights = static_cast<std::size_t>(embedding_dim) * hidden_dim;
  if (projection_weight.size() != expected_weights) {
    return std::unexpected("projection_weight size (" + std::to_string(projection_weight.size()) +
                           ") does not match embedding_dim * hidden_dim (" +
                           std::to_string(expected_weights) + ")");
  }

  std::vector<float> projected(embedding_dim, 0.0F);
  for (std::uint32_t o = 0; o < embedding_dim; ++o) {
    double sum = 0.0;
    const auto* row = projection_weight.data() + static_cast<std::size_t>(o) * hidden_dim;
    for (std::uint32_t i = 0; i < hidden_dim; ++i) {
      sum += static_cast<double>(row[i]) * static_cast<double>(pooled_hidden[i]);
    }
    projected[o] = static_cast<float>(sum);
  }

  return projected;
}

std::expected<std::vector<float>, std::string> TruncateAndNormalizeEmbedding(
    std::span<const float> embedding, std::uint32_t target_dim, float eps) {
  if (target_dim == 0 || target_dim > embedding.size()) {
    return std::unexpected("target_dim must be positive and <= embedding.size()");
  }
  if (!IsSupportedMatryoshkaDim(target_dim) && target_dim != embedding.size()) {
    return std::unexpected("unsupported Matryoshka target dimension: " +
                           std::to_string(target_dim));
  }

  double sum_sq = 0.0;
  for (std::uint32_t i = 0; i < target_dim; ++i) {
    const double val = static_cast<double>(embedding[i]);
    sum_sq += val * val;
  }

  const double norm = std::max(std::sqrt(sum_sq), static_cast<double>(eps));
  const double inv_norm = 1.0 / norm;

  std::vector<float> out(target_dim);
  for (std::uint32_t i = 0; i < target_dim; ++i) {
    out[i] = static_cast<float>(static_cast<double>(embedding[i]) * inv_norm);
  }

  return out;
}

std::expected<float, std::string> CosineSimilarity(std::span<const float> a,
                                                   std::span<const float> b, float eps) {
  if (a.empty() || a.size() != b.size()) {
    return std::unexpected("vectors must be non-empty and of equal size");
  }

  double dot = 0.0;
  double norm_a_sq = 0.0;
  double norm_b_sq = 0.0;

  for (std::size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    norm_a_sq += va * va;
    norm_b_sq += vb * vb;
  }

  const double norm_a = std::max(std::sqrt(norm_a_sq), static_cast<double>(eps));
  const double norm_b = std::max(std::sqrt(norm_b_sq), static_cast<double>(eps));

  return static_cast<float>(dot / (norm_a * norm_b));
}

}  // namespace llmp::model
