// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/mappings/mistral5.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/json.h"
#include "spec/mappings/rules.h"

namespace llmp::spec::mappings {
namespace {
using enum ValueType;

std::optional<std::uint32_t> ParseUint32Strict(std::string_view text) {
  if (text.empty()) return std::nullopt;
  if (text.size() > 1 && text[0] == '0') return std::nullopt;  // reject leading zeros (e.g. "05")
  std::uint32_t v = 0;
  const auto [ptr, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec != std::errc{} || ptr != text.data() + text.size()) return std::nullopt;
  return v;
}

std::optional<std::uint32_t> JsonUint32(base::json::Value obj, std::string_view key,
                                        bool required = true) {
  const auto v = obj.find(key);
  if (!v || v->is_null()) return required ? std::nullopt : std::optional<std::uint32_t>(0);
  if (!v->is_number() || !v->is_integer()) return std::nullopt;
  const auto u = v->uint64();
  if (!u || *u > std::numeric_limits<std::uint32_t>::max()) return std::nullopt;
  return static_cast<std::uint32_t>(*u);
}

bool ReadOptionalUint32(base::json::Value obj, std::string_view key, std::uint32_t& out,
                        std::string& err) {
  const auto v = obj.find(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number() || !v->is_integer()) {
    err = std::format("params.json field '{}' must be an integer", key);
    return false;
  }
  const auto u = v->uint64();
  if (!u || *u > std::numeric_limits<std::uint32_t>::max()) {
    err = std::format("params.json field '{}' is out of uint32 range", key);
    return false;
  }
  out = static_cast<std::uint32_t>(*u);
  return true;
}

bool ReadOptionalBool(base::json::Value obj, std::string_view key, bool& out, std::string& err) {
  const auto v = obj.find(key);
  if (!v || v->is_null()) return true;
  if (!v->is_bool()) {
    err = std::format("params.json field '{}' must be a boolean", key);
    return false;
  }
  out = v->boolean();
  return true;
}

bool ReadOptionalString(base::json::Value obj, std::string_view key, std::string& out,
                        std::string& err) {
  const auto v = obj.find(key);
  if (!v || v->is_null()) return true;
  if (!v->is_string()) {
    err = std::format("params.json field '{}' must be a string", key);
    return false;
  }
  out = std::string(v->string());
  return true;
}

bool ReadOptionalDouble(base::json::Value obj, std::string_view key, double& out,
                        std::string& err) {
  const auto v = obj.find(key);
  if (!v || v->is_null()) return true;
  if (!v->is_number()) {
    err = std::format("params.json field '{}' must be a number", key);
    return false;
  }
  const auto d = v->float64();
  if (!d || !std::isfinite(*d)) {
    err = std::format("params.json field '{}' must be finite", key);
    return false;
  }
  out = *d;
  return true;
}

bool IsGlobalTensor(std::string_view name) {
  return name == "tok_embeddings.weight" || name == "output.weight" || name == "norm.weight" ||
         name == "wide_residual_readout.read_logit";
}

bool IsGdpTensor(std::string_view suffix) {
  return suffix == "attention.wq.weight" || suffix == "attention.wk.weight" ||
         suffix == "attention.wv.weight" || suffix == "attention.q_conv1d.weight" ||
         suffix == "attention.k_conv1d.weight" || suffix == "attention.v_conv1d.weight" ||
         suffix == "attention.w_beta.weight" || suffix == "attention.w_decay.weight" ||
         suffix == "attention.decay.A_log" || suffix == "attention.decay.dt_bias" ||
         suffix == "attention.wo_gate.weight" || suffix == "attention.o_norm.weight" ||
         suffix == "attention.wo.weight";
}

bool IsDsaCoreTensor(std::string_view suffix) {
  return suffix == "attention.wq.weight" || suffix == "attention.wq.qscale_weight" ||
         suffix == "attention.wk.weight" || suffix == "attention.wk.qscale_weight" ||
         suffix == "attention.wv.weight" || suffix == "attention.wv.qscale_weight" ||
         suffix == "attention.wo.weight" || suffix == "attention.wo.qscale_weight";
}

bool IsDsaIndexerTensor(std::string_view suffix) {
  return suffix == "attention.indexer.wq_b.weight" ||
         suffix == "attention.indexer.wq_b.qscale_weight" ||
         suffix == "attention.indexer.wk.weight" ||
         suffix == "attention.indexer.weights_proj.weight" ||
         suffix == "attention.indexer.q_input_norm.weight" ||
         suffix == "attention.indexer.q_input_norm.bias" ||
         suffix == "attention.indexer.k_norm.weight" || suffix == "attention.indexer.k_norm.bias";
}

bool IsAttentionConnectionTensor(std::string_view suffix) {
  return suffix == "attention_norm.weight" || suffix == "attention_connection.reader.read_logit" ||
         suffix == "attention_connection.writer.write_logit" ||
         suffix == "attention_connection.writer.discount.retention_logit";
}

bool IsFfnConnectionTensor(std::string_view suffix) {
  return suffix == "ffn_norm.weight" || suffix == "ffn_connection.reader.read_logit" ||
         suffix == "ffn_connection.writer.write_logit" ||
         suffix == "ffn_connection.writer.discount.retention_logit";
}

bool IsDenseFfnWeightTensor(std::string_view suffix) {
  return suffix == "ffn.ffn.w1.weight" || suffix == "ffn.ffn.w1.qscale_weight" ||
         suffix == "ffn.ffn.w2.weight" || suffix == "ffn.ffn.w2.qscale_weight";
}

bool IsMoeNonExpertTensor(std::string_view suffix) {
  return suffix == "gate.weight" || suffix == "router_biases" ||
         suffix == "shortcut_moe_pre_norm.weight" || suffix == "routed_expert_down_proj.weight" ||
         suffix == "routed_expert_norm.weight" || suffix == "routed_expert_up_proj.weight" ||
         suffix == "shared_experts.w1.weight" || suffix == "shared_experts.w1.qscale_weight" ||
         suffix == "shared_experts.w2.weight" || suffix == "shared_experts.w2.qscale_weight";
}

bool IsExpertTensor(std::string_view suffix, std::uint32_t num_experts) {
  constexpr std::string_view kPrefix = "experts.";
  if (!suffix.starts_with(kPrefix)) return false;
  const std::string_view rest = suffix.substr(kPrefix.size());
  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return false;
  const auto id = ParseUint32Strict(rest.substr(0, dot));
  if (!id || *id >= num_experts) return false;
  const std::string_view leaf = rest.substr(dot + 1);
  return leaf == "w1.weight" || leaf == "w1.weight_scale" || leaf == "w2.weight" ||
         leaf == "w2.weight_scale";
}

bool IsVisionTensor(std::string_view name, std::uint32_t vision_layers) {
  if (name == "vision_encoder.patch_conv.weight" || name == "vision_encoder.ln_pre.weight" ||
      name == "pre_mm_projector_norm.weight" || name == "patch_merger.merging_layer.weight" ||
      name == "vision_language_adapter.w_in.weight" ||
      name == "vision_language_adapter.w_out.weight") {
    return true;
  }
  constexpr std::string_view kPrefix = "vision_encoder.transformer.layers.";
  if (!name.starts_with(kPrefix)) return false;
  const std::string_view rest = name.substr(kPrefix.size());
  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return false;
  const auto idx = ParseUint32Strict(rest.substr(0, dot));
  if (!idx || *idx >= vision_layers) return false;
  const std::string_view leaf = rest.substr(dot + 1);
  return leaf == "attention_norm.weight" || leaf == "attention.wq.weight" ||
         leaf == "attention.wk.weight" || leaf == "attention.wv.weight" ||
         leaf == "attention.wo.weight" || leaf == "ffn_norm.weight" ||
         leaf == "feed_forward.w1.weight" || leaf == "feed_forward.w2.weight" ||
         leaf == "feed_forward.w3.weight";
}

// ------------------------------------------------------------ Mapping skeleton
// Declarative Mapping registered for `mistral_large5` (safetensors).
// Execution components for GDP, wide_residual, shortcut latent MoE, and DSA
// indexed MQA land in Chunk D2; this skeleton satisfies ValidateMapping and
// establishes the shared source dialect for both Nano (95B-A7B) and Flash
// (422B-A24B).

constexpr std::array<std::string_view, 1> kMistral5Containers{"safetensors"};

constexpr std::array kMistral5LayerTypeCodes{
    LayerTypeCode{.value = 0, .type = 'g', .label = "gdp", .symbol = 'M'},
    LayerTypeCode{.value = 1, .type = 's', .label = "dsa", .symbol = '*'},
    LayerTypeCode{.value = 2, .type = 'e', .label = "moe", .symbol = 'E'},
    LayerTypeCode{.value = 3, .type = 'd', .label = "mlp", .symbol = '-'},
};

constexpr std::array kMistral5Slots = {
    SlotRule{.slot = "embedding", .site = Site::kEmbedding, .kind = "embedding.token"},
    SlotRule{.slot = "gdp", .site = Site::kLayer, .kind = "attention.gdn", .layer_types = "g"},
    SlotRule{.slot = "dsa", .site = Site::kLayer, .kind = "attention.dsa", .layer_types = "s"},
    SlotRule{.slot = "moe",
             .site = Site::kLayer,
             .kind = "ffn.moe",
             .layer_types = "e",
             .gate = "moe.num_experts"},
    SlotRule{.slot = "ffn", .site = Site::kLayer, .kind = "ffn.glu", .layer_types = "d"},
    SlotRule{.slot = "final_norm", .site = Site::kFinalNorm, .kind = "norm.rms"},
    SlotRule{.slot = "output", .site = Site::kOutput, .kind = "head.linear"},
};

constexpr std::array kMistral5Tensors = {
    TensorRule{
        .pattern = "tok_embeddings.weight", .slot = "embedding", .role = "table", .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention_norm.weight",
               .slot = "gdp",
               .role = "input_norm",
               .layer_types = "g"},
    TensorRule{.pattern = "layers.{layer}.attention.wq.weight",
               .slot = "gdp",
               .role = "q",
               .layer_types = "g",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wk.weight",
               .slot = "gdp",
               .role = "k",
               .layer_types = "g",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wv.weight",
               .slot = "gdp",
               .role = "v",
               .layer_types = "g",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wo.weight",
               .slot = "gdp",
               .role = "output",
               .layer_types = "g",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention_norm.weight",
               .slot = "dsa",
               .role = "norm",
               .layer_types = "s"},
    TensorRule{.pattern = "layers.{layer}.attention.wq.weight",
               .slot = "dsa",
               .role = "q",
               .layer_types = "s",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wk.weight",
               .slot = "dsa",
               .role = "k",
               .layer_types = "s",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wv.weight",
               .slot = "dsa",
               .role = "v",
               .layer_types = "s",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.attention.wo.weight",
               .slot = "dsa",
               .role = "output",
               .layer_types = "s",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.ffn_norm.weight",
               .slot = "ffn",
               .role = "norm",
               .layer_types = "d"},
    TensorRule{.pattern = "layers.{layer}.ffn.ffn.w1.weight",
               .slot = "ffn",
               .role = "up",
               .layer_types = "d",
               .any_part = true},
    TensorRule{.pattern = "layers.{layer}.ffn.ffn.w2.weight",
               .slot = "ffn",
               .role = "down",
               .layer_types = "d",
               .any_part = true},
    // Megatron `E` sublayers store MoE parameters under the preceding mixer's
    // index (`L - 1`), expressed declaratively via `layer_offset = -1`.
    TensorRule{.pattern = "layers.{layer}.gate.weight",
               .slot = "moe",
               .role = "router",
               .layer_types = "e",
               .any_part = true,
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.router_biases",
               .slot = "moe",
               .role = "router_bias",
               .optional = true,
               .layer_types = "e",
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.shared_experts.w1.weight",
               .slot = "moe",
               .role = "up",
               .optional = true,
               .layer_types = "e",
               .any_part = true,
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.shared_experts.w2.weight",
               .slot = "moe",
               .role = "down",
               .optional = true,
               .layer_types = "e",
               .any_part = true,
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.routed_expert_down_proj.weight",
               .slot = "moe",
               .role = "latent_in",
               .optional = true,
               .layer_types = "e",
               .any_part = true,
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.routed_expert_norm.weight",
               .slot = "moe",
               .role = "latent_norm",
               .optional = true,
               .layer_types = "e",
               .layer_offset = -1},
    TensorRule{.pattern = "layers.{layer}.routed_expert_up_proj.weight",
               .slot = "moe",
               .role = "latent_out",
               .optional = true,
               .layer_types = "e",
               .any_part = true,
               .layer_offset = -1},
    TensorRule{.pattern = "norm.weight", .slot = "final_norm", .role = "weight"},
    TensorRule{.pattern = "output.weight", .slot = "output", .role = "weight", .any_part = true},
};

constexpr std::array kMistral5Params = {
    ParamRule{
        .slot = kStageSlot, .param = "context", .key = "max_position_embeddings", .type = kInt},
    ParamRule{.slot = kStreamSlot, .param = "width", .key = "dim", .type = kInt},
    ParamRule{.slot = kStreamSlot,
              .param = "streams",
              .key = "residual.wide_residual.num_residuals",
              .type = kInt},
    ParamRule{.slot = "embedding", .param = "vocabulary", .key = "vocab_size", .type = kInt},
    ParamRule{.slot = "final_norm", .param = "eps", .key = "norm_eps", .type = kReal},
    ParamRule{.slot = "output", .param = "vocabulary", .key = "vocab_size", .type = kInt},
    ParamRule{.slot = "dsa", .param = "heads", .key = "n_heads", .type = kInt},
    ParamRule{.slot = "dsa", .param = "kv_heads", .key = "n_kv_heads", .type = kInt},
    ParamRule{.slot = "dsa", .param = "head_dim", .key = "head_dim", .type = kInt},
    ParamRule{.slot = "dsa", .param = "topk", .key = "dsa.topk", .type = kInt},
    ParamRule{.slot = "gdp", .param = "qk_heads", .key = "gdp.n_qk_heads", .type = kInt},
    ParamRule{.slot = "gdp", .param = "v_heads", .key = "gdp.n_v_heads", .type = kInt},
    ParamRule{.slot = "gdp", .param = "head_dim", .key = "gdp.qk_head_dim", .type = kInt},
    ParamRule{.slot = "gdp", .param = "v_head_dim", .key = "gdp.v_head_dim", .type = kInt},
    ParamRule{.slot = "gdp", .param = "householder", .key = "gdp.num_householder", .type = kInt},
    ParamRule{.slot = "moe", .param = "experts", .key = "moe.num_experts", .type = kInt},
    ParamRule{.slot = "moe", .param = "active", .key = "moe.num_experts_per_tok", .type = kInt},
    ParamRule{.slot = "moe", .param = "expert_dim", .key = "moe.expert_hidden_dim", .type = kInt},
    ParamRule{.slot = "moe", .param = "latent_dim", .key = "moe.expert_latent_dim", .type = kInt},
    ParamRule{.slot = "ffn", .param = "hidden", .key = "hidden_dim", .type = kInt},
};

constexpr std::array kMistral5Auxiliary = {
    AuxiliaryNamespace{"model_type", "synthesized params.json architecture tag"},
    AuxiliaryNamespace{"rope_theta", "global RoPE base retained as metadata"},
    AuxiliaryNamespace{"tied_embeddings", "embedding/head tying declaration"},
    AuxiliaryNamespace{"unemb_logits_in_fp32", "FP32 logit output declaration"},
    AuxiliaryNamespace{"ffn_type", "FFN activation family name"},
    AuxiliaryNamespace{"squared_relu_tanh_clamp_scale", "clamped squared-ReLU scale"},
    AuxiliaryNamespace{"layer_naming_convention", "Megatron sublayer naming convention"},
    AuxiliaryNamespace{"ssmax_scaling", "scaling option retained as metadata"},
    AuxiliaryNamespace{"lerope", "RoPE variant flag retained as metadata"},
    AuxiliaryNamespace{"vision_encoder.", "Pixtral vision encoder metadata"},
    AuxiliaryNamespace{"mtp.", "embedded MTP drafter metadata"},
    AuxiliaryNamespace{"quantization.", "block-32 UE8M0 quantization metadata"},
    AuxiliaryNamespace{"converted.", "checkpoint conversion provenance flags"},
};

constexpr Mapping kMistral5Mapping{
    .architecture = "mistral_large5",
    .unprefixed_keys = true,
    .layer_count_key = "n_layers",
    .context_key = "max_position_embeddings",
    .layer_types = "gsed",
    .layer_type_key = "hybrid_layer_pattern",
    .layer_type_codes = kMistral5LayerTypeCodes,
    .slots = kMistral5Slots,
    .tensors = kMistral5Tensors,
    .params = kMistral5Params,
    .containers = kMistral5Containers,
    .auxiliary = kMistral5Auxiliary,
    .extended_components = true,
};

}  // namespace

std::expected<std::vector<MegatronBlock>, std::string> ResolveMegatronHybridSchedule(
    std::string_view pattern, std::string_view dsa_sharing) {
  if (pattern.empty() || pattern.size() > kMaxLayerTypes) {
    return std::unexpected("Mistral 5 hybrid_layer_pattern is empty or exceeds limit");
  }

  std::vector<DsaSharingMode> sharing;
  if (!dsa_sharing.empty()) {
    std::size_t pos = 0;
    while (true) {
      const std::size_t comma = dsa_sharing.find(',', pos);
      const std::string_view tok = comma == std::string_view::npos
                                       ? dsa_sharing.substr(pos)
                                       : dsa_sharing.substr(pos, comma - pos);
      if (tok == "off") {
        sharing.push_back(DsaSharingMode::kOff);
      } else if (tok == "full") {
        sharing.push_back(DsaSharingMode::kFull);
      } else if (tok == "shared") {
        sharing.push_back(DsaSharingMode::kShared);
      } else {
        return std::unexpected(std::format("unknown dsa.sharing mode '{}'", tok));
      }
      if (comma == std::string_view::npos) break;
      pos = comma + 1;
    }
    if (sharing.size() != pattern.size()) {
      return std::unexpected(std::format("dsa.sharing length ({}) disagrees with pattern ({})",
                                         sharing.size(), pattern.size()));
    }
  }

  std::vector<MegatronBlock> blocks;
  std::optional<std::uint32_t> last_full_dsa;
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    const char ch = pattern[i];
    if (ch == 'M' || ch == '*') {
      MegatronBlock block;
      block.block_index = static_cast<std::uint32_t>(blocks.size());
      block.mixer_source = static_cast<std::uint32_t>(i);
      block.mixer_kind = (ch == 'M') ? MegatronMixerKind::kGdp : MegatronMixerKind::kDsa;
      if (!sharing.empty()) {
        const DsaSharingMode mode = sharing[i];
        if (ch == 'M' && mode != DsaSharingMode::kOff) {
          return std::unexpected(std::format("GDP sublayer {} has non-'off' dsa.sharing mode", i));
        }
        if (ch == '*' && mode == DsaSharingMode::kOff) {
          return std::unexpected(std::format("DSA sublayer {} cannot have dsa.sharing 'off'", i));
        }
        block.dsa_sharing = mode;
        if (mode == DsaSharingMode::kFull) {
          last_full_dsa = block.block_index;
        } else if (mode == DsaSharingMode::kShared) {
          if (!last_full_dsa) {
            return std::unexpected(
                std::format("DSA sublayer {} is 'shared' with no preceding 'full' producer", i));
          }
          block.dsa_producer_block = *last_full_dsa;
        }
      } else if (ch == '*') {
        block.dsa_sharing = DsaSharingMode::kFull;
        last_full_dsa = block.block_index;
      }
      blocks.push_back(block);
    } else if (ch == '-' || ch == 'E') {
      if (blocks.empty()) {
        return std::unexpected(
            std::format("FFN sublayer '{}' at index {} has no preceding mixer", ch, i));
      }
      if (blocks.back().ffn_kind != MegatronFfnKind::kNone) {
        return std::unexpected(std::format("consecutive FFN sublayer '{}' at index {}", ch, i));
      }
      if (!sharing.empty() && sharing[i] != DsaSharingMode::kOff) {
        return std::unexpected(std::format("FFN sublayer {} has non-'off' dsa.sharing mode", i));
      }
      MegatronBlock& block = blocks.back();
      block.ffn_pattern_index = static_cast<std::uint32_t>(i);
      if (ch == '-') {
        block.ffn_kind = MegatronFfnKind::kDense;
        block.ffn_source = static_cast<std::uint32_t>(i);
      } else {
        // Critical Megatron storage quirk: `E` stores MoE parameters under
        // the preceding mixer's index, never under index `i`.
        block.ffn_kind = MegatronFfnKind::kMoe;
        block.ffn_source = block.mixer_source;
      }
    } else {
      return std::unexpected(
          std::format("unknown hybrid_layer_pattern symbol '{}' at index {}", ch, i));
    }
  }
  return blocks;
}

std::expected<Mistral5Params, std::string> ParseMistral5Params(std::string_view json_text) {
  auto doc = base::json::Parse(json_text);
  if (!doc) return std::unexpected("params.json parse error: " + doc.error().ToString());
  const base::json::Value root = doc->root();
  if (!root.is_object()) return std::unexpected("params.json root is not an object");

  Mistral5Params p;
  const auto dim = JsonUint32(root, "dim");
  const auto n_layers = JsonUint32(root, "n_layers");
  const auto head_dim = JsonUint32(root, "head_dim");
  const auto hidden_dim = JsonUint32(root, "hidden_dim");
  const auto n_heads = JsonUint32(root, "n_heads");
  const auto n_kv_heads = JsonUint32(root, "n_kv_heads");
  const auto vocab_size = JsonUint32(root, "vocab_size");
  const auto max_pos = JsonUint32(root, "max_position_embeddings");
  if (!dim || *dim == 0 || !n_layers || *n_layers == 0 || !head_dim || *head_dim == 0 ||
      !hidden_dim || *hidden_dim == 0 || !n_heads || *n_heads == 0 || !n_kv_heads ||
      *n_kv_heads == 0 || !vocab_size || *vocab_size == 0 || !max_pos || *max_pos == 0) {
    return std::unexpected("params.json lacks required positive integer dimensions");
  }
  p.dim = *dim;
  p.n_layers = *n_layers;
  p.head_dim = *head_dim;
  p.hidden_dim = *hidden_dim;
  p.n_heads = *n_heads;
  p.n_kv_heads = *n_kv_heads;
  p.vocab_size = *vocab_size;
  p.max_position_embeddings = *max_pos;

  std::string err;
  if (!ReadOptionalDouble(root, "norm_eps", p.norm_eps, err)) return std::unexpected(err);
  if (p.norm_eps <= 0.0) return std::unexpected("params.json norm_eps must be positive");
  if (!ReadOptionalBool(root, "tied_embeddings", p.tied_embeddings, err))
    return std::unexpected(err);
  if (!ReadOptionalBool(root, "unemb_logits_in_fp32", p.unemb_logits_in_fp32, err))
    return std::unexpected(err);
  if (!ReadOptionalString(root, "ffn_type", p.ffn_type, err)) return std::unexpected(err);
  if (!ReadOptionalDouble(root, "squared_relu_tanh_clamp_scale", p.squared_relu_tanh_clamp_scale,
                          err))
    return std::unexpected(err);
  if (p.squared_relu_tanh_clamp_scale < 0.0)
    return std::unexpected("params.json squared_relu_tanh_clamp_scale must be non-negative");

  const auto pattern_val = root.find("hybrid_layer_pattern");
  if (!pattern_val || !pattern_val->is_string() || pattern_val->string().size() != p.n_layers) {
    return std::unexpected("params.json hybrid_layer_pattern missing or length != n_layers");
  }
  p.hybrid_layer_pattern = std::string(pattern_val->string());

  const auto conv_val = root.find("layer_naming_convention");
  if (!conv_val || !conv_val->is_string() || conv_val->string() != "megatron") {
    return std::unexpected("params.json layer_naming_convention must be 'megatron'");
  }
  p.layer_naming_convention = std::string(conv_val->string());

  // DSA
  const auto dsa = root.find("dsa");
  if (!dsa || !dsa->is_object()) return std::unexpected("params.json lacks dsa object");
  const auto topk = JsonUint32(*dsa, "topk");
  const auto dsa_h = JsonUint32(*dsa, "n_heads");
  const auto dsa_d = JsonUint32(*dsa, "head_dim");
  if (!topk || *topk == 0 || !dsa_h || *dsa_h == 0 || !dsa_d || *dsa_d == 0) {
    return std::unexpected("params.json dsa lacks required positive dimensions");
  }
  p.dsa_topk = *topk;
  p.dsa_n_heads = *dsa_h;
  p.dsa_head_dim = *dsa_d;
  if (!ReadOptionalUint32(*dsa, "rope_head_dim", p.dsa_rope_head_dim, err))
    return std::unexpected(err);
  if (!ReadOptionalDouble(*dsa, "norm_eps", p.dsa_norm_eps, err)) return std::unexpected(err);
  if (p.dsa_norm_eps <= 0.0) return std::unexpected("params.json dsa.norm_eps must be positive");
  if (!ReadOptionalString(*dsa, "sharing", p.dsa_sharing, err)) return std::unexpected(err);
  if (!ReadOptionalBool(*dsa, "fp8_indexer", p.dsa_fp8_indexer, err)) return std::unexpected(err);
  if (!ReadOptionalBool(*dsa, "fp8_kv_cache", p.dsa_fp8_kv_cache, err)) return std::unexpected(err);

  auto blocks = ResolveMegatronHybridSchedule(p.hybrid_layer_pattern, p.dsa_sharing);
  if (!blocks) return std::unexpected(blocks.error());
  p.blocks = std::move(*blocks);

  // GDP
  const auto gdp = root.find("gdp");
  if (!gdp || !gdp->is_object()) return std::unexpected("params.json lacks gdp object");
  const auto qkh = JsonUint32(*gdp, "n_qk_heads");
  const auto vh = JsonUint32(*gdp, "n_v_heads");
  const auto qkd = JsonUint32(*gdp, "qk_head_dim");
  const auto vd = JsonUint32(*gdp, "v_head_dim");
  const auto ck = JsonUint32(*gdp, "conv_kernel_size");
  const auto nh = JsonUint32(*gdp, "num_householder");
  if (!qkh || *qkh == 0 || !vh || *vh == 0 || !qkd || *qkd == 0 || !vd || *vd == 0 || !ck ||
      *ck == 0 || !nh || *nh == 0) {
    return std::unexpected("params.json gdp lacks required positive dimensions");
  }
  p.gdp_n_qk_heads = *qkh;
  p.gdp_n_v_heads = *vh;
  p.gdp_qk_head_dim = *qkd;
  p.gdp_v_head_dim = *vd;
  p.gdp_conv_kernel_size = *ck;
  p.gdp_num_householder = *nh;
  if (!ReadOptionalString(*gdp, "output_gate", p.gdp_output_gate, err)) return std::unexpected(err);

  // MoE
  const auto moe = root.find("moe");
  if (!moe || !moe->is_object()) return std::unexpected("params.json lacks moe object");
  const auto ne = JsonUint32(*moe, "num_experts");
  const auto tk = JsonUint32(*moe, "num_experts_per_tok");
  const auto ehd = JsonUint32(*moe, "expert_hidden_dim");
  const auto ld = JsonUint32(*moe, "expert_latent_dim");
  const auto sh_e = JsonUint32(*moe, "num_shared_experts", false);
  if (!ne || *ne == 0 || !tk || *tk == 0 || *tk > *ne || !ehd || *ehd == 0 || !ld || *ld == 0 ||
      !sh_e) {
    return std::unexpected("params.json moe dimensions are missing or invalid");
  }
  p.moe_num_experts = *ne;
  p.moe_top_k = *tk;
  p.moe_expert_hidden_dim = *ehd;
  p.moe_latent_dim = *ld;
  p.moe_shared_experts = *sh_e;
  if (!ReadOptionalDouble(*moe, "routed_scale", p.moe_routed_scale, err))
    return std::unexpected(err);
  if (!ReadOptionalBool(*moe, "expert_latent_rms_norm", p.moe_latent_rms_norm, err))
    return std::unexpected(err);
  if (!ReadOptionalBool(*moe, "shortcut_moe_pos1", p.moe_shortcut_pos1, err))
    return std::unexpected(err);
  if (!ReadOptionalString(*moe, "experts_fake_quant", p.moe_experts_fake_quant, err))
    return std::unexpected(err);
  if (!ReadOptionalString(*moe, "renorm_strategy", p.moe_renorm_strategy, err))
    return std::unexpected(err);
  if (!ReadOptionalBool(*moe, "use_load_balancing_bias", p.moe_use_load_balancing_bias, err))
    return std::unexpected(err);
  if (!ReadOptionalString(*moe, "router_bias_space", p.moe_router_bias_space, err))
    return std::unexpected(err);

  // Wide residual
  if (const auto res = root.find("residual"); res && !res->is_null()) {
    if (!res->is_object()) return std::unexpected("params.json residual must be an object");
    if (const auto wr = res->find("wide_residual"); wr && !wr->is_null()) {
      if (!wr->is_object())
        return std::unexpected("params.json residual.wide_residual must be an object");
      const auto nr = JsonUint32(*wr, "num_residuals");
      if (!nr || *nr == 0)
        return std::unexpected("params.json wide_residual.num_residuals must be positive");
      p.wide_num_residuals = *nr;
      if (const auto ret = wr->find("retention"); ret && !ret->is_null()) {
        if (!ret->is_object())
          return std::unexpected("params.json wide_residual.retention must be an object");
        if (!ReadOptionalDouble(*ret, "max_forget", p.wide_max_forget, err))
          return std::unexpected(err);
        if (p.wide_max_forget < 0.0 || p.wide_max_forget > 1.0)
          return std::unexpected("params.json wide_residual.retention.max_forget must be in [0,1]");
      }
    }
  }

  // Vision encoder (optional)
  if (const auto vis = root.find("vision_encoder"); vis && !vis->is_null()) {
    if (!vis->is_object()) return std::unexpected("params.json vision_encoder must be an object");
    const auto vl = JsonUint32(*vis, "num_hidden_layers");
    const auto vh_sz = JsonUint32(*vis, "hidden_size");
    const auto vi = JsonUint32(*vis, "intermediate_size");
    const auto va = JsonUint32(*vis, "num_attention_heads");
    const auto vp = JsonUint32(*vis, "patch_size");
    const auto vm = JsonUint32(*vis, "max_image_size");
    const auto vsm = JsonUint32(*vis, "spatial_merge_size");
    if (!vl || *vl == 0 || !vh_sz || *vh_sz == 0 || !vi || *vi == 0 || !va || *va == 0 || !vp ||
        *vp == 0 || !vm || *vm == 0 || !vsm || *vsm == 0) {
      return std::unexpected("params.json vision_encoder lacks required positive dimensions");
    }
    p.has_vision = true;
    p.vision_layers = *vl;
    p.vision_hidden_size = *vh_sz;
    p.vision_intermediate_size = *vi;
    p.vision_heads = *va;
    p.vision_patch_size = *vp;
    p.vision_max_image_size = *vm;
    p.vision_spatial_merge_size = *vsm;
    if (!ReadOptionalUint32(*vis, "image_token_id", p.image_token_id, err) ||
        !ReadOptionalUint32(*vis, "image_break_token_id", p.image_break_token_id, err) ||
        !ReadOptionalUint32(*vis, "image_end_token_id", p.image_end_token_id, err))
      return std::unexpected(err);
  }

  // MTP (optional)
  if (const auto mtp = root.find("mtp"); mtp && !mtp->is_null()) {
    if (!mtp->is_object()) return std::unexpected("params.json mtp must be an object");
    const auto ml = JsonUint32(*mtp, "n_layers");
    const auto md = JsonUint32(*mtp, "depth");
    if (!ml || *ml == 0 || !md || *md == 0) {
      return std::unexpected("params.json mtp requires positive n_layers and depth");
    }
    p.has_mtp = true;
    p.mtp_layers = *ml;
    p.mtp_depth = *md;
    p.mtp_uses_wide_residual = false;
    if (!ReadOptionalString(*mtp, "target_activation_layers", p.mtp_target_activation_layers,
                            err) ||
        !ReadOptionalString(*mtp, "norm_strategy", p.mtp_norm_strategy, err) ||
        !ReadOptionalBool(*mtp, "is_moe", p.mtp_is_moe, err) ||
        !ReadOptionalBool(*mtp, "shortcut_moe", p.mtp_shortcut_moe, err))
      return std::unexpected(err);
    if (const auto mdsa = mtp->find("dsa"); mdsa && !mdsa->is_null()) {
      if (!mdsa->is_object()) return std::unexpected("params.json mtp.dsa must be an object");
      if (!ReadOptionalBool(*mdsa, "fp8_indexer", p.mtp_fp8_indexer, err))
        return std::unexpected(err);
      const auto fk = mdsa->find("fp8_kv_cache");
      if (!fk || !fk->is_bool())
        return std::unexpected("params.json mtp.dsa lacks fp8_kv_cache boolean");
      p.mtp_fp8_kv_cache = fk->boolean();
    }
  }

  // Quantization / conversion flags
  if (const auto q = root.find("quantization"); q && !q->is_null()) {
    if (!q->is_object()) return std::unexpected("params.json quantization must be an object");
    if (!ReadOptionalBool(*q, "use_ue8m0_for_qscales", p.use_ue8m0_for_qscales, err))
      return std::unexpected(err);
  }
  if (const auto c = root.find("converted"); c && !c->is_null()) {
    if (!c->is_object()) return std::unexpected("params.json converted must be an object");
    if (!ReadOptionalBool(*c, "PackMxfp4RoutedExperts", p.pack_mxfp4_routed_experts, err))
      return std::unexpected(err);
  }
  return p;
}

std::expected<Mistral5TensorBinding, std::string> BindMistral5Tensor(const Mistral5Params& params,
                                                                     std::string_view name) {
  const bool is_qscale = name.ends_with(".qscale_weight");
  if (IsGlobalTensor(name)) {
    return Mistral5TensorBinding{.role = Mistral5TensorRole::kGlobal};
  }
  if (params.has_vision && IsVisionTensor(name, params.vision_layers)) {
    return Mistral5TensorBinding{.role = Mistral5TensorRole::kVision};
  }
  if (params.has_mtp && name.starts_with("mtp_")) {
    if (name == "mtp_linear.weight" || name == "mtp_linear.qscale_weight" ||
        name == "mtp_norm.weight" || name == "mtp_norm_e.weight" || name == "mtp_norm_h.weight") {
      return Mistral5TensorBinding{.role = Mistral5TensorRole::kMtp, .is_mxfp8_scale = is_qscale};
    }
    constexpr std::string_view kMtpPrefix = "mtp_layers.";
    if (!name.starts_with(kMtpPrefix)) {
      return std::unexpected(std::format("unknown MTP tensor '{}'", name));
    }
    const std::string_view rest = name.substr(kMtpPrefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos) {
      return std::unexpected(std::format("malformed MTP tensor '{}'", name));
    }
    const auto idx = ParseUint32Strict(rest.substr(0, dot));
    if (!idx || *idx >= params.mtp_layers) {
      return std::unexpected(std::format("MTP layer index out of range in '{}'", name));
    }
    const std::string_view suffix = rest.substr(dot + 1);
    // MTP uses a single-stream residual (no wide_residual connections or shortcut_moe_reader).
    if (suffix.contains("_connection.") || suffix.starts_with("shortcut_moe_reader.")) {
      return std::unexpected(
          std::format("MTP layer must not carry wide-residual tensor '{}'", name));
    }
    const bool is_exp = IsExpertTensor(suffix, params.moe_num_experts);
    if (IsDsaCoreTensor(suffix) || IsDsaIndexerTensor(suffix) ||
        suffix == "attention_norm.weight" || suffix == "ffn_norm.weight" ||
        (params.mtp_is_moe && (IsMoeNonExpertTensor(suffix) || is_exp))) {
      return Mistral5TensorBinding{.role = Mistral5TensorRole::kMtp,
                                   .source_layer = *idx,
                                   .is_expert = is_exp,
                                   .is_mxfp8_scale = is_qscale};
    }
    return std::unexpected(std::format("unexpected MTP tensor '{}'", name));
  }

  constexpr std::string_view kLayerPrefix = "layers.";
  if (!name.starts_with(kLayerPrefix)) {
    return std::unexpected(std::format("unrecognized Mistral 5 tensor '{}'", name));
  }
  const std::string_view rest = name.substr(kLayerPrefix.size());
  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) {
    return std::unexpected(std::format("malformed layer tensor '{}'", name));
  }
  const auto src_idx = ParseUint32Strict(rest.substr(0, dot));
  if (!src_idx || *src_idx >= params.n_layers) {
    return std::unexpected(std::format("layer index out of range in '{}'", name));
  }
  const std::string_view suffix = rest.substr(dot + 1);

  for (const MegatronBlock& b : params.blocks) {
    if (b.mixer_source == *src_idx) {
      if (b.mixer_kind == MegatronMixerKind::kGdp &&
          (IsGdpTensor(suffix) || IsAttentionConnectionTensor(suffix))) {
        return Mistral5TensorBinding{.role = Mistral5TensorRole::kGdpMixer,
                                     .block_index = b.block_index,
                                     .source_layer = *src_idx,
                                     .is_mxfp8_scale = is_qscale};
      }
      if (b.mixer_kind == MegatronMixerKind::kDsa &&
          (IsDsaCoreTensor(suffix) || IsAttentionConnectionTensor(suffix) ||
           (b.dsa_sharing == DsaSharingMode::kFull && IsDsaIndexerTensor(suffix)))) {
        return Mistral5TensorBinding{.role = Mistral5TensorRole::kDsaMixer,
                                     .block_index = b.block_index,
                                     .source_layer = *src_idx,
                                     .is_mxfp8_scale = is_qscale};
      }
      // Co-located MoE parameters stored under the preceding mixer's index!
      if (b.ffn_kind == MegatronFfnKind::kMoe && b.ffn_source == *src_idx) {
        const bool is_exp = IsExpertTensor(suffix, params.moe_num_experts);
        if (IsFfnConnectionTensor(suffix) || suffix == "shortcut_moe_reader.read_logit" ||
            IsMoeNonExpertTensor(suffix) || is_exp) {
          return Mistral5TensorBinding{.role = Mistral5TensorRole::kMoeFfn,
                                       .block_index = b.block_index,
                                       .source_layer = *src_idx,
                                       .is_expert = is_exp,
                                       .is_mxfp8_scale = is_qscale};
        }
      }
      return std::unexpected(
          std::format("unexpected tensor '{}' on mixer sublayer {}", name, *src_idx));
    }
    if (b.ffn_kind == MegatronFfnKind::kDense && b.ffn_source == *src_idx) {
      if (IsFfnConnectionTensor(suffix) || IsDenseFfnWeightTensor(suffix)) {
        return Mistral5TensorBinding{.role = Mistral5TensorRole::kDenseFfn,
                                     .block_index = b.block_index,
                                     .source_layer = *src_idx,
                                     .is_mxfp8_scale = is_qscale};
      }
      return std::unexpected(
          std::format("unexpected tensor '{}' on dense FFN sublayer {}", name, *src_idx));
    }
    if (b.ffn_kind == MegatronFfnKind::kMoe && b.ffn_pattern_index == *src_idx) {
      return std::unexpected(std::format(
          "tensor '{}' erroneously placed under empty Megatron MoE sublayer {}", name, *src_idx));
    }
  }
  return std::unexpected(std::format("tensor '{}' matches no Megatron block", name));
}

std::expected<Mistral5InventorySummary, std::string> ValidateMistral5Inventory(
    const Mistral5Params& params, std::span<const std::string_view> tensor_names) {
  if (tensor_names.empty()) {
    return std::unexpected("Mistral 5 tensor inventory is empty");
  }
  Mistral5InventorySummary sum;
  sum.block_count = static_cast<std::uint32_t>(params.blocks.size());
  for (const MegatronBlock& b : params.blocks) {
    if (b.mixer_kind == MegatronMixerKind::kGdp)
      ++sum.gdp_blocks;
    else
      ++sum.dsa_blocks;
    if (b.ffn_kind == MegatronFfnKind::kDense)
      ++sum.dense_ffn_blocks;
    else if (b.ffn_kind == MegatronFfnKind::kMoe)
      ++sum.moe_blocks;
    else
      ++sum.mixer_only_blocks;
  }
  // Track exact completeness of unique tensor names and routed expert sets.
  std::unordered_set<std::string_view> seen;
  seen.reserve(tensor_names.size());
  const std::uint64_t expected_exp_per_layer =
      static_cast<std::uint64_t>(params.moe_num_experts) * 4ULL;
  std::unordered_map<std::uint32_t, std::uint64_t> moe_exp_counts;
  std::unordered_map<std::uint32_t, std::uint64_t> mtp_exp_counts;

  for (const std::string_view name : tensor_names) {
    if (!seen.insert(name).second) {
      return std::unexpected(std::format("duplicate tensor '{}' in Mistral 5 inventory", name));
    }
    auto bound = BindMistral5Tensor(params, name);
    if (!bound) return std::unexpected(bound.error());
    ++sum.total_tensors;
    if (bound->is_mxfp8_scale) ++sum.mxfp8_scale_tensors;
    switch (bound->role) {
      case Mistral5TensorRole::kGlobal:
        ++sum.global_tensors;
        break;
      case Mistral5TensorRole::kGdpMixer:
        ++sum.gdp_tensors;
        break;
      case Mistral5TensorRole::kDsaMixer:
        ++sum.dsa_tensors;
        break;
      case Mistral5TensorRole::kDenseFfn:
        ++sum.dense_ffn_tensors;
        break;
      case Mistral5TensorRole::kMoeFfn:
        if (bound->is_expert) {
          ++sum.moe_expert_tensors;
          ++moe_exp_counts[bound->source_layer];
        } else {
          ++sum.moe_non_expert_tensors;
        }
        break;
      case Mistral5TensorRole::kVision:
        ++sum.vision_tensors;
        break;
      case Mistral5TensorRole::kMtp:
        if (bound->is_expert) {
          ++sum.mtp_expert_tensors;
          ++mtp_exp_counts[bound->source_layer];
        } else {
          ++sum.mtp_non_expert_tensors;
        }
        break;
    }
  }
  // Verify required global tensors and exact `.qscale_weight` <-> `.weight` pairing.
  for (const std::string_view req : {"tok_embeddings.weight", "norm.weight", "output.weight"}) {
    if (!seen.contains(req)) {
      return std::unexpected(
          std::format("missing required global tensor '{}' in Mistral 5 inventory", req));
    }
  }
  if (params.wide_num_residuals > 1 && !seen.contains("wide_residual_readout.read_logit")) {
    return std::unexpected(
        "missing required wide-residual readout tensor 'wide_residual_readout.read_logit'");
  }
  for (const std::string_view name : seen) {
    if (name.ends_with(".qscale_weight")) {
      const std::string weight_name =
          std::string(name.substr(0, name.size() - std::string_view(".qscale_weight").size())) +
          ".weight";
      if (!seen.contains(weight_name)) {
        return std::unexpected(
            std::format("orphan scale tensor '{}' has no matching '{}'", name, weight_name));
      }
    }
  }
  // Verify required per-block non-expert tensors (mixer, wide-residual, dense/MoE FFN).
  const auto require_layer = [&](std::uint32_t layer, std::string_view suffix,
                                 std::uint32_t block_idx) -> std::expected<void, std::string> {
    const std::string full = std::format("layers.{}.{}", layer, suffix);
    if (!seen.contains(full)) {
      return std::unexpected(std::format("block {} missing required tensor '{}'", block_idx, full));
    }
    return {};
  };
  for (const MegatronBlock& b : params.blocks) {
    if (auto ok = require_layer(b.mixer_source, "attention_norm.weight", b.block_index); !ok)
      return std::unexpected(ok.error());
    for (const std::string_view proj : {"attention.wq.weight", "attention.wk.weight",
                                        "attention.wv.weight", "attention.wo.weight"}) {
      if (auto ok = require_layer(b.mixer_source, proj, b.block_index); !ok)
        return std::unexpected(ok.error());
    }
    if (b.mixer_kind == MegatronMixerKind::kGdp) {
      for (const std::string_view gdp :
           {"attention.decay.A_log", "attention.decay.dt_bias", "attention.k_conv1d.weight",
            "attention.o_norm.weight", "attention.q_conv1d.weight", "attention.v_conv1d.weight",
            "attention.w_beta.weight", "attention.w_decay.weight", "attention.wo_gate.weight"}) {
        if (auto ok = require_layer(b.mixer_source, gdp, b.block_index); !ok)
          return std::unexpected(ok.error());
      }
    } else if (b.dsa_sharing == DsaSharingMode::kFull) {
      for (const std::string_view idx_t :
           {"attention.indexer.k_norm.bias", "attention.indexer.k_norm.weight",
            "attention.indexer.q_input_norm.bias", "attention.indexer.q_input_norm.weight",
            "attention.indexer.weights_proj.weight", "attention.indexer.wk.weight",
            "attention.indexer.wq_b.weight"}) {
        if (auto ok = require_layer(b.mixer_source, idx_t, b.block_index); !ok)
          return std::unexpected(ok.error());
      }
    }
    if (params.wide_num_residuals > 1) {
      for (const std::string_view conn : {"attention_connection.reader.read_logit",
                                          "attention_connection.writer.discount.retention_logit",
                                          "attention_connection.writer.write_logit"}) {
        if (auto ok = require_layer(b.mixer_source, conn, b.block_index); !ok)
          return std::unexpected(ok.error());
      }
    }
    if (b.ffn_kind == MegatronFfnKind::kDense && b.ffn_source) {
      for (const std::string_view ffn :
           {"ffn_norm.weight", "ffn.ffn.w1.weight", "ffn.ffn.w2.weight"}) {
        if (auto ok = require_layer(*b.ffn_source, ffn, b.block_index); !ok)
          return std::unexpected(ok.error());
      }
      if (params.wide_num_residuals > 1) {
        for (const std::string_view conn :
             {"ffn_connection.reader.read_logit", "ffn_connection.writer.discount.retention_logit",
              "ffn_connection.writer.write_logit"}) {
          if (auto ok = require_layer(*b.ffn_source, conn, b.block_index); !ok)
            return std::unexpected(ok.error());
        }
      }
    } else if (b.ffn_kind == MegatronFfnKind::kMoe && b.ffn_source) {
      for (const std::string_view moe : {"ffn_norm.weight", "gate.weight"}) {
        if (auto ok = require_layer(*b.ffn_source, moe, b.block_index); !ok)
          return std::unexpected(ok.error());
      }
      if (params.wide_num_residuals > 1) {
        for (const std::string_view conn :
             {"ffn_connection.reader.read_logit", "ffn_connection.writer.discount.retention_logit",
              "ffn_connection.writer.write_logit", "shortcut_moe_pre_norm.weight",
              "shortcut_moe_reader.read_logit"}) {
          if (auto ok = require_layer(*b.ffn_source, conn, b.block_index); !ok)
            return std::unexpected(ok.error());
        }
      }
      const auto it = moe_exp_counts.find(*b.ffn_source);
      const std::uint64_t got = it == moe_exp_counts.end() ? 0ULL : it->second;
      if (got != expected_exp_per_layer) {
        return std::unexpected(
            std::format("MoE block {} (layers.{}) has {} expert tensors, expected {}",
                        b.block_index, *b.ffn_source, got, expected_exp_per_layer));
      }
    }
  }
  if (params.has_mtp && params.mtp_is_moe) {
    for (std::uint32_t ml = 0; ml < params.mtp_layers; ++ml) {
      const auto it = mtp_exp_counts.find(ml);
      const std::uint64_t got = it == mtp_exp_counts.end() ? 0ULL : it->second;
      if (got != expected_exp_per_layer) {
        return std::unexpected(std::format("MTP layer {} has {} expert tensors, expected {}", ml,
                                           got, expected_exp_per_layer));
      }
    }
  }
  return sum;
}

const Mapping& Mistral5Mapping() { return kMistral5Mapping; }

}  // namespace llmp::spec::mappings
