// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Declarative Mistral 5 / NemoChonk mapping skeleton (shared by Nano 95B-A7B
// and Flash 422B-A24B).
//
// Megatron hybrid sublayer layout (`layer_naming_convention: "megatron"`):
//   `hybrid_layer_pattern` lists `n_layers` sublayers:
//     'M' = GDP linear-attention mixer (own index `layers.{s}.*`)
//     '*' = DSA sparse-MQA mixer (own index `layers.{s}.*`)
//     '-' = dense FFN (retains its own index `layers.{s+1}.*`)
//     'E' = shortcut latent MoE (stored UNDER the preceding mixer's index
//           `layers.{s}.*`; index `s+1` has NO tensors in safetensors).
//
// `dsa.sharing` (optional, comma-separated, length == `n_layers`):
//   "off" on non-'*' sublayers; "full" or "shared" on '*' sublayers. A "shared"
//   DSA layer reuses the preceding "full" DSA layer's top-k indices.
//
// Note on D-107 / Chunk D1: this file registers the declarative mapping
// skeleton plus reusable Megatron schedule, params.json, and tensor-inventory
// validators. GPU components/kernels for Householder-3 GDP, wide residuals,
// shortcut latent MoE, and DSA indexed MQA land in Chunk D2.

#ifndef LLMP_SPEC_MAPPINGS_MISTRAL5_H_
#define LLMP_SPEC_MAPPINGS_MISTRAL5_H_

#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "spec/mapping.h"

namespace llmp::spec::mappings {

enum class MegatronMixerKind : std::uint8_t { kGdp, kDsa };
enum class MegatronFfnKind : std::uint8_t { kNone, kDense, kMoe };
enum class DsaSharingMode : std::uint8_t { kOff, kFull, kShared };

struct MegatronBlock {
  std::uint32_t block_index = 0;   // logical decoder block (0..39 Nano, 0..51 Flash)
  std::uint32_t mixer_source = 0;  // source sublayer index of 'M' or '*'
  MegatronMixerKind mixer_kind = MegatronMixerKind::kGdp;
  DsaSharingMode dsa_sharing = DsaSharingMode::kOff;
  std::optional<std::uint32_t> dsa_producer_block{};  // set only for kShared
  // Source `layers.{i}.*` index holding this block's FFN parameters:
  //   kDense ('-') -> mixer_source + 1
  //   kMoe   ('E') -> mixer_source (co-located!)
  //   kNone        -> nullopt
  std::optional<std::uint32_t> ffn_source{};
  // Position of the FFN character in `hybrid_layer_pattern` (mixer_source + 1
  // for both '-' and 'E'; no tensors exist under this index for 'E').
  std::optional<std::uint32_t> ffn_pattern_index{};
  MegatronFfnKind ffn_kind = MegatronFfnKind::kNone;

  bool operator==(const MegatronBlock&) const = default;
};

struct Mistral5Params {
  std::uint32_t dim = 0;
  std::uint32_t n_layers = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t hidden_dim = 0;
  std::uint32_t n_heads = 0;
  std::uint32_t n_kv_heads = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t max_position_embeddings = 0;
  double norm_eps = 1e-5;
  bool tied_embeddings = false;
  bool unemb_logits_in_fp32 = false;
  std::string ffn_type;
  double squared_relu_tanh_clamp_scale = 0.0;
  std::string hybrid_layer_pattern;
  std::string layer_naming_convention;

  // DSA
  std::uint32_t dsa_topk = 0;
  std::uint32_t dsa_n_heads = 0;
  std::uint32_t dsa_head_dim = 0;
  std::uint32_t dsa_rope_head_dim = 0;
  double dsa_norm_eps = 1e-6;
  std::string dsa_sharing;
  bool dsa_fp8_indexer = false;
  bool dsa_fp8_kv_cache = false;

  // GDP
  std::uint32_t gdp_n_qk_heads = 0;
  std::uint32_t gdp_n_v_heads = 0;
  std::uint32_t gdp_qk_head_dim = 0;
  std::uint32_t gdp_v_head_dim = 0;
  std::uint32_t gdp_conv_kernel_size = 0;
  std::uint32_t gdp_num_householder = 0;
  std::string gdp_output_gate;

  // MoE
  std::uint32_t moe_num_experts = 0;
  std::uint32_t moe_top_k = 0;
  std::uint32_t moe_expert_hidden_dim = 0;
  std::uint32_t moe_latent_dim = 0;
  std::uint32_t moe_shared_experts = 0;
  double moe_routed_scale = 1.0;
  bool moe_latent_rms_norm = false;
  bool moe_shortcut_pos1 = false;
  std::string moe_experts_fake_quant;
  std::string moe_renorm_strategy;
  bool moe_use_load_balancing_bias = false;
  std::string moe_router_bias_space;

  // Wide residual
  std::uint32_t wide_num_residuals = 1;
  double wide_max_forget = 0.0;

  // Optional vision encoder
  bool has_vision = false;
  std::uint32_t vision_layers = 0;
  std::uint32_t vision_hidden_size = 0;
  std::uint32_t vision_intermediate_size = 0;
  std::uint32_t vision_heads = 0;
  std::uint32_t vision_patch_size = 0;
  std::uint32_t vision_max_image_size = 0;
  std::uint32_t vision_spatial_merge_size = 0;
  std::uint32_t image_token_id = 0;
  std::uint32_t image_break_token_id = 0;
  std::uint32_t image_end_token_id = 0;

  // Optional MTP
  bool has_mtp = false;
  std::uint32_t mtp_layers = 0;
  std::uint32_t mtp_depth = 0;
  std::string mtp_target_activation_layers;
  std::string mtp_norm_strategy;
  bool mtp_is_moe = false;
  bool mtp_shortcut_moe = false;
  bool mtp_fp8_indexer = false;
  bool mtp_fp8_kv_cache = false;
  bool mtp_uses_wide_residual = false;  // always false on NemoChonk

  // Quantization / conversion flags
  bool pack_mxfp4_routed_experts = false;
  bool use_ue8m0_for_qscales = false;

  std::vector<MegatronBlock> blocks;
};

enum class Mistral5TensorRole : std::uint8_t {
  kGlobal,
  kGdpMixer,
  kDsaMixer,
  kDenseFfn,
  kMoeFfn,
  kVision,
  kMtp,
};

struct Mistral5TensorBinding {
  Mistral5TensorRole role = Mistral5TensorRole::kGlobal;
  std::optional<std::uint32_t> block_index{};
  std::uint32_t source_layer = 0;
  bool is_expert = false;
  bool is_mxfp8_scale = false;
};

struct Mistral5InventorySummary {
  std::uint64_t total_tensors = 0;
  std::uint64_t global_tensors = 0;
  std::uint64_t gdp_tensors = 0;
  std::uint64_t dsa_tensors = 0;
  std::uint64_t dense_ffn_tensors = 0;
  std::uint64_t moe_non_expert_tensors = 0;
  std::uint64_t moe_expert_tensors = 0;
  std::uint64_t vision_tensors = 0;
  std::uint64_t mtp_non_expert_tensors = 0;
  std::uint64_t mtp_expert_tensors = 0;
  std::uint64_t mxfp8_scale_tensors = 0;
  std::uint32_t block_count = 0;
  std::uint32_t gdp_blocks = 0;
  std::uint32_t dsa_blocks = 0;
  std::uint32_t dense_ffn_blocks = 0;
  std::uint32_t moe_blocks = 0;
  std::uint32_t mixer_only_blocks = 0;
};

// Resolves a Megatron `hybrid_layer_pattern` (and optional comma-separated
// `dsa.sharing` string of the same length) into logical decoder blocks.
std::expected<std::vector<MegatronBlock>, std::string> ResolveMegatronHybridSchedule(
    std::string_view pattern, std::string_view dsa_sharing = {});

// Parses and validates a Mistral 5 / NemoChonk `params.json` document.
std::expected<Mistral5Params, std::string> ParseMistral5Params(std::string_view json_text);

// Classifies a single checkpoint tensor name against a resolved Mistral 5
// parameter spec. Refuses unknown names, tensors placed under empty `E`
// sublayer indices, wrong block archetypes, wide-residual tensors on MTP, and
// out-of-range expert or vision layer indices.
std::expected<Mistral5TensorBinding, std::string> BindMistral5Tensor(const Mistral5Params& params,
                                                                     std::string_view tensor_name);

// Validates and summarizes a complete safetensors tensor-name inventory
// (e.g. all 60,861 tensors from consolidated.safetensors.index.json).
std::expected<Mistral5InventorySummary, std::string> ValidateMistral5Inventory(
    const Mistral5Params& params, std::span<const std::string_view> tensor_names);

// Declarative Pixtral image processor policy for Mistral 5 / NemoChonk
// (verified against `mistral-common` `image.py` and `params.json`:
// RGB + white alpha composition, longest side <= 1540, round up to 28-pixel
// multiples, area resize, CLIP normalization, max_cells = 55x55 = 3025).
struct Mistral5PixtralPolicy {
  std::uint32_t patch_size = 14;
  std::uint32_t spatial_merge_size = 2;
  std::uint32_t max_image_size = 1540;
  std::uint32_t align = 28;        // patch_size * spatial_merge_size
  std::uint32_t max_cells = 3025;  // (1540 / 28)^2
  std::uint64_t max_pixels = 3025ULL * 28ULL * 28ULL;
  std::uint32_t vision_layers = 30;
  std::uint32_t hidden_size = 2048;
  std::uint32_t intermediate_size = 6144;
  std::uint32_t heads = 16;
  std::uint32_t image_token_id = 10;
  std::uint32_t image_break_token_id = 12;
  std::uint32_t image_end_token_id = 13;
  std::string_view filter = "area";
  std::string_view pad = "none";
  bool white_alpha_bg = true;
  bool gelu_tanh = true;
  bool pre_mm_projector_norm = true;
  bool adapter_bias = false;
  double mean[3] = {0.48145466, 0.4578275, 0.40821073};
  double std[3] = {0.26862954, 0.26130258, 0.27577711};
};

// Derives and validates the Pixtral policy directly from parsed Mistral 5 params.
std::expected<Mistral5PixtralPolicy, std::string> DeriveMistral5PixtralPolicy(
    const Mistral5Params& params);

// Canonical declarative Mapping registered in spec/mapping.cc.
const Mapping& Mistral5Mapping();
// Companion 30-layer native safetensors Pixtral vision encoder mapping.
const Mapping& Mistral5PixtralMapping();
// Companion 1-layer, depth=3 single-stream MoE+DSA MTP drafter mapping.
const Mapping& Mistral5MtpMapping();

}  // namespace llmp::spec::mappings

#endif  // LLMP_SPEC_MAPPINGS_MISTRAL5_H_
