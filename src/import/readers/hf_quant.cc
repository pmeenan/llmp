// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/hf_quant.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/error.h"

namespace llmp::import {
namespace {

namespace json = base::json;
using format::Encoding;
using format::PartRole;

constexpr std::size_t kMaxQuantizedLayers = std::size_t{1} << 18U;
constexpr std::size_t kMaxExclusions = 4096;
constexpr std::size_t kMaxPatternBytes = kMaxKeyBytes;
// The steps all exclusion matching of one checkpoint may take (a literal
// comparison and a module look-up charged by the bytes they read): a
// wildcard pattern against a name backtracks,
// quadratic in the name at worst, so many hostile patterns against many
// scaled weights could otherwise run for hours; real configurations take
// at most a few hundred million.
constexpr std::uint64_t kMatchBudget = std::uint64_t{1} << 31U;

std::unexpected<Error> Refuse(Rule rule, std::string_view reason) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}

std::unexpected<Error> RefuseTensor(Rule rule, std::string_view reason, const Tensor& t,
                                    std::size_t index) {
  return std::unexpected(Error{.rule = rule,
                               .reason = reason,
                               .file = t.extent.file,
                               .kind = ItemKind::kTensor,
                               .item = index});
}

std::optional<std::string_view> StringMember(json::Value object, std::string_view name) {
  const auto v = object.find(name);
  if (!v || !v->is_string()) {
    return std::nullopt;
  }
  return v->string();
}

// A ModelOpt algorithm's scheme and group size.
std::optional<std::pair<QuantScheme, std::int64_t>> SchemeOf(std::string_view algorithm) {
  if (algorithm == "NVFP4" || algorithm == "W4A16_NVFP4") {
    return std::pair(QuantScheme::kNvfp4, std::int64_t{16});
  }
  if (algorithm == "MXFP8") {
    return std::pair(QuantScheme::kMxfp8, std::int64_t{32});
  }
  if (algorithm == "MXFP4" || algorithm == "W4A16_MXFP4" || algorithm == "W4A8_MXFP4_FP8") {
    return std::pair(QuantScheme::kMxfp4, std::int64_t{32});
  }
  return std::nullopt;
}

// The scheme of {quant_algo, group_size}: the group, when given, must be
// the algorithm's.
std::expected<QuantScheme, Error> LayerScheme(std::string_view algorithm,
                                              std::optional<json::Value> group) {
  const auto scheme = SchemeOf(algorithm);
  if (!scheme) {
    return Refuse(Rule::kUnsupported, "a ModelOpt algorithm the format layer cannot describe");
  }
  if (group && (!group->int64() || *group->int64() != scheme->second)) {
    return Refuse(Rule::kConfig, "a ModelOpt group size other than its algorithm's");
  }
  return scheme->first;
}

constexpr std::size_t kMaxRegexAtoms = 64;

bool ValidExclusionPattern(std::string_view p) {
  if (p.empty() || p.size() > kMaxPatternBytes) return false;
  if (p.starts_with("re:")) {
    const std::string_view re = p.substr(3);
    if (re.empty()) return false;
    bool in_class = false;
    bool escaped = false;
    int paren_depth = 0;
    std::size_t atoms = 0;
    for (std::size_t i = 0; i < re.size(); ++i) {
      const char c = re[i];
      if (escaped) {
        escaped = false;
        if (!in_class && ++atoms > kMaxRegexAtoms) return false;
        continue;
      }
      if (c == '\\') {
        escaped = true;
        continue;
      }
      if (in_class) {
        if (c == ']') {
          in_class = false;
          if (++atoms > kMaxRegexAtoms) return false;
        }
        continue;
      }
      if (c == '[') {
        in_class = true;
      } else if (c == '(') {
        ++paren_depth;
        if (i + 2 < re.size() && re[i + 1] == '?' && re[i + 2] == ':') {
          i += 2;
        }
      } else if (c == ')') {
        if (--paren_depth < 0) return false;
      } else if (c == '^' || c == '$' || c == '|' || c == '*' || c == '+' || c == '?') {
        continue;
      } else {
        if (++atoms > kMaxRegexAtoms) return false;
      }
    }
    return !escaped && !in_class && paren_depth == 0;
  }
  return !p.contains('[');
}

std::expected<std::vector<std::string>, Error> Patterns(json::Value object) {
  std::vector<std::string> out;
  for (const std::string_view key : {"ignore", "exclude_modules", "modules_to_not_convert"}) {
    const auto list = object.find(key);
    if (!list || list->is_null()) {
      continue;
    }
    if (!list->is_array() || list->size() > kMaxExclusions) {
      return Refuse(Rule::kConfig, "a quantization exclusion list that is not a list of names");
    }
    for (std::size_t i = 0; i < list->size(); ++i) {
      const json::Value p = list->at(i);
      if (!p.is_string() || !ValidExclusionPattern(p.string())) {
        return Refuse(Rule::kConfig,
                      "a quantization exclusion that is not a name with '*' and '?' wildcards");
      }
      out.emplace_back(p.string());
    }
  }
  std::ranges::sort(out);
  const auto [first, last] = std::ranges::unique(out);
  out.erase(first, last);
  return out;
}

// ModelOpt's description: its algorithm (one, or per module) and
// exclusions, from an object holding quant_algo (config.json's
// quantization_config, or hf_quant_config.json's root or its
// `quantization` object).
// ModelOpt's parameter-group description (Inkling 2's hf_quant_config.json:
// sections such as `model` and `mtp`, each with `parameter_groups`, a list
// of {compute_dtype, tensors, ...}): each listed tensor's scheme by its
// group's compute dtype, "nvfp4" (1 x 16 blocks, `weight_scale_format`
// "amax_denominator": an F32 `amax` per expert over a stored
// `outer_scale_denominator`) or "mxfp8"; a group of any other compute dtype
// whose `weight_transform` is "cast" stays dense. Algorithm
// kParameterGroups, the schemes in `layers` by tensor name.
constexpr std::string_view kParameterGroups = "PARAMETER_GROUPS";

bool HasParameterGroups(json::Value object) {
  for (std::size_t i = 0; i < object.size(); ++i) {
    const json::Value section = object.member(i);
    if (section.is_object() && section.find("parameter_groups")) return true;
  }
  return false;
}

std::expected<Quantization, Error> ParameterGroups(json::Value object) {
  Quantization q{.method = "modelopt", .algorithm = std::string(kParameterGroups)};
  // Every listed name, cast groups' too: a tensor two groups describe is
  // ambiguous, whichever their schemes.
  std::set<std::string_view> named;
  for (std::size_t i = 0; i < object.size(); ++i) {
    const json::Value section = object.member(i);
    if (!section.is_object()) continue;  // quant_method and other scalars
    const auto groups = section.find("parameter_groups");
    if (!groups) continue;
    if (!groups->is_array() || groups->size() > kMaxQuantizedLayers)
      return Refuse(Rule::kConfig, "parameter_groups that are not a list");
    for (std::size_t g = 0; g < groups->size(); ++g) {
      const json::Value group = groups->at(g);
      const auto compute = group.is_object() ? StringMember(group, "compute_dtype") : std::nullopt;
      const auto tensors = group.is_object() ? group.find("tensors") : std::nullopt;
      if (!compute || !tensors || !tensors->is_array() ||
          named.size() + tensors->size() > kMaxQuantizedLayers)
        return Refuse(Rule::kConfig, "a parameter group without a compute dtype or tensor list");
      std::optional<QuantScheme> scheme;
      bool declared_fp4 = false;
      if (*compute == "nvfp4") {
        const auto block = group.find("weight_block_shape");
        if (StringMember(group, "weight_scale_format") != "amax_denominator" || !block ||
            !block->is_array() || block->size() != 2 || block->at(0).int64() != 1 ||
            block->at(1).int64() != 16)
          return Refuse(Rule::kUnsupported,
                        "an NVFP4 parameter group other than 1 x 16 blocks over an amax "
                        "denominator");
        scheme = QuantScheme::kNvfp4;
        if (const auto act_q = group.find("required_activation_quantization");
            act_q && act_q->is_object() && StringMember(*act_q, "format") == "nvfp4_e2m1") {
          declared_fp4 = true;
        }
      } else if (*compute == "mxfp8") {
        scheme = QuantScheme::kMxfp8;
      } else if (StringMember(group, "weight_transform") != "cast") {
        return Refuse(Rule::kUnsupported, "a parameter group's compute dtype is not described");
      }
      for (std::size_t t = 0; t < tensors->size(); ++t) {
        const json::Value name = tensors->at(t);
        if (!name.is_string() || name.string().empty())
          return Refuse(Rule::kConfig, "a parameter group's tensor that is not a name");
        if (!named.insert(name.string()).second)
          return Refuse(Rule::kConfig, "a tensor in two parameter groups");
        if (scheme) q.layers.emplace(std::string(name.string()), *scheme);
        if (declared_fp4) q.fp4_inputs.emplace(name.string());
      }
    }
  }
  return q;
}

std::expected<Quantization, Error> ModelOpt(json::Value object) {
  if (!object.find("quant_algo") && HasParameterGroups(object)) return ParameterGroups(object);
  Quantization q{.method = "modelopt"};
  const auto algorithm = StringMember(object, "quant_algo");
  if (!algorithm) {
    return Refuse(Rule::kConfig, "a ModelOpt quantization without quant_algo");
  }
  q.algorithm = *algorithm;
  if (q.algorithm == "MIXED_PRECISION") {
    const auto layers = object.find("quantized_layers");
    if (!layers || !layers->is_object() || layers->size() > kMaxQuantizedLayers) {
      return Refuse(Rule::kConfig, "a MIXED_PRECISION quantization without quantized_layers");
    }
    for (std::size_t i = 0; i < layers->size(); ++i) {
      const json::Value layer = layers->member(i);
      const auto layer_algorithm =
          layer.is_object() ? StringMember(layer, "quant_algo") : std::nullopt;
      if (layers->key(i).empty() || !layer_algorithm) {
        return Refuse(Rule::kConfig, "a quantized layer without a name or quant_algo");
      }
      if (layer.is_object()) {
        if (const auto val = layer.find("weight_scale_encoding"); val && !val->is_string()) {
          return Refuse(Rule::kConfig, "weight_scale_encoding must be a string");
        }
      }
      const auto layer_scale_enc =
          layer.is_object() ? StringMember(layer, "weight_scale_encoding") : std::nullopt;
      if (layer_scale_enc) {
        if (*layer_scale_enc != "csf") {
          return Refuse(Rule::kUnsupported, "an unknown weight_scale_encoding");
        }
        if (*layer_algorithm != "NVFP4" && *layer_algorithm != "MXFP8" &&
            *layer_algorithm != "MXFP4") {
          return Refuse(Rule::kUnsupported,
                        "weight_scale_encoding is supported only for NVFP4 and MXFP8");
        }
      }
      if (*layer_algorithm == "FP8") {
        q.layers.emplace(std::string(layers->key(i)), QuantScheme::kFp8Tensor);
      } else if (*layer_algorithm == "Q8_0" || *layer_algorithm == "IQ2_XXS") {
        const bool is_q8 = *layer_algorithm == "Q8_0";
        if (const auto val = layer.find("packing"); val && !val->is_string()) {
          return Refuse(Rule::kConfig, "packing must be a string");
        }
        const auto packing = StringMember(layer, "packing");
        if (packing && *packing != "ggml") {
          return Refuse(Rule::kUnsupported, "a GGML quantization algorithm with non-ggml packing");
        }
        const auto group = layer.find("group_size");
        const std::int64_t expected_group = is_q8 ? 32 : 256;
        if (group && (!group->int64() || *group->int64() != expected_group)) {
          return Refuse(Rule::kConfig, "a ModelOpt GGML group size other than its algorithm's");
        }
        const auto payload = layer.find("block_payload_bytes");
        const std::int64_t expected_payload = is_q8 ? 34 : 66;
        if (payload && (!payload->int64() || *payload->int64() != expected_payload)) {
          return Refuse(Rule::kConfig,
                        "a ModelOpt GGML block_payload_bytes other than its algorithm's");
        }
        q.layers.emplace(std::string(layers->key(i)),
                         is_q8 ? QuantScheme::kGgmlQ8_0 : QuantScheme::kGgmlIQ2_XXS);
      } else {
        auto scheme = LayerScheme(*layer_algorithm, layer.find("group_size"));
        if (!scheme) {
          return std::unexpected(scheme.error());
        }
        q.layers.emplace(std::string(layers->key(i)), *scheme);
      }
    }
  } else {
    if (const auto val = object.find("weight_scale_encoding"); val && !val->is_string()) {
      return Refuse(Rule::kConfig, "weight_scale_encoding must be a string");
    }
    const auto scale_enc = StringMember(object, "weight_scale_encoding");
    if (scale_enc) {
      if (*scale_enc != "csf") {
        return Refuse(Rule::kUnsupported, "an unknown weight_scale_encoding");
      }
      if (q.algorithm != "NVFP4" && q.algorithm != "MXFP8" && q.algorithm != "MXFP4") {
        return Refuse(Rule::kUnsupported,
                      "weight_scale_encoding is supported only for NVFP4 and MXFP8");
      }
    }
    if (q.algorithm == "FP8") {
      q.scheme = QuantScheme::kFp8Tensor;  // every module: ModelOpt per-tensor FP8
    } else {
      auto scheme = LayerScheme(q.algorithm, object.find("group_size"));
      if (!scheme) {
        return std::unexpected(scheme.error());
      }
      q.scheme = *scheme;
    }
  }
  auto exclude = Patterns(object);
  if (!exclude) {
    return std::unexpected(exclude.error());
  }
  if (q.scheme) {
    q.exclude = std::move(*exclude);
  }
  return q;
}

// One config's quantization: none for compressed-tensors' `dense`.
std::expected<std::optional<Quantization>, Error> Normalize(json::Value object) {
  if (!object.is_object()) {
    return Refuse(Rule::kConfig, "a quantization config that is not an object");
  }
  // A parameter-group description describes itself: read as such without a
  // quant_method or under one no other reader knows (Inkling 2's
  // "inkling2"; ModelOpt's own is read by ModelOpt below), never in place of
  // a known method's own description.
  const auto method = object.find("quant_method");
  const auto groups = [&]() -> std::expected<std::optional<Quantization>, Error> {
    auto q = ParameterGroups(object);
    if (!q) return std::unexpected(q.error());
    return std::optional<Quantization>(std::move(*q));
  };
  const bool described = !object.find("quant_algo") && HasParameterGroups(object);
  if (described && !method) return groups();
  if (method) {
    if (!method->is_string()) {
      return Refuse(Rule::kConfig, "a quant_method that is not a string");
    }
    const std::string_view m = method->string();
    if (m == "modelopt" || m == "modelopt_fp4" || m == "modelopt_mixed") {
      auto q = ModelOpt(object);
      if (!q) {
        return std::unexpected(q.error());
      }
      return std::optional<Quantization>(std::move(*q));
    }
    if (m == "fp8") {
      const auto block = object.find("weight_block_size");
      if (!block || !block->is_array() || block->size() != 2 || !block->at(0).int64() ||
          !block->at(1).int64() || *block->at(0).int64() <= 0 || *block->at(1).int64() <= 0 ||
          std::cmp_greater(*block->at(0).int64(), std::numeric_limits<std::uint32_t>::max()) ||
          std::cmp_greater(*block->at(1).int64(), std::numeric_limits<std::uint32_t>::max())) {
        return Refuse(Rule::kConfig, "an HF fp8 config without two positive block dimensions");
      }
      const auto scale_fmt_raw = object.find("scale_fmt");
      const auto expert_dtype_raw = object.find("expert_dtype");
      if (scale_fmt_raw && !scale_fmt_raw->is_string()) {
        return Refuse(Rule::kConfig, "an HF fp8 scale_fmt that is not a string");
      }
      if (expert_dtype_raw && !expert_dtype_raw->is_string()) {
        return Refuse(Rule::kConfig, "an HF fp8 expert_dtype that is not a string");
      }
      const auto scale_fmt = StringMember(object, "scale_fmt");
      const auto expert_dtype = StringMember(object, "expert_dtype");
      if ((scale_fmt && *scale_fmt != "float" && *scale_fmt != "ue8m0") ||
          (expert_dtype && *expert_dtype != "fp8" && *expert_dtype != "fp4")) {
        return Refuse(Rule::kUnsupported,
                      "an HF fp8 scale or expert format outside F32/UE8M0 block scales and "
                      "E4M3/FP4 weights");
      }
      if (expert_dtype == "fp4" && scale_fmt != "ue8m0") {
        return Refuse(Rule::kUnsupported, "an HF fp8 expert_dtype fp4 without scale_fmt ue8m0");
      }
      Quantization q{.method = "fp8", .algorithm = "fp8", .scheme = QuantScheme::kFp8Scaled};
      q.block_rows = static_cast<std::uint32_t>(*block->at(0).int64());
      q.block_cols = static_cast<std::uint32_t>(*block->at(1).int64());
      const auto scheme = object.find("activation_scheme");
      if (scheme && !scheme->is_string())
        return Refuse(Rule::kConfig, "an HF fp8 activation_scheme that is not a string");
      q.fp8_dynamic_inputs = !scheme || scheme->string() == "dynamic";
      q.ue8m0_scales = scale_fmt == "ue8m0";
      q.fp4_experts = expert_dtype == "fp4";
      return std::optional<Quantization>(std::move(q));
    }
    if (m == "compressed-tensors") {
      const auto fmt = StringMember(object, "format");
      if (fmt == "dense") {
        return std::optional<Quantization>();
      }
      if (fmt == "nvfp4-pack-quantized") {
        auto exclude = Patterns(object);
        if (!exclude) return std::unexpected(exclude.error());
        Quantization q{
            .method = "compressed-tensors",
            .algorithm = "nvfp4-pack-quantized",
            .scheme = QuantScheme::kCompressedNvfp4,
            .exclude = std::move(*exclude),
        };
        return std::optional<Quantization>(std::move(q));
      }
      if (fmt == "pack-quantized") {
        const auto cfg_groups = object.find("config_groups");
        if (!cfg_groups || !cfg_groups->is_object() || cfg_groups->size() == 0 ||
            cfg_groups->size() > kMaxQuantizedLayers) {
          return Refuse(Rule::kConfig, "compressed-tensors pack-quantized requires config_groups");
        }
        auto exclude = Patterns(object);
        if (!exclude) return std::unexpected(exclude.error());
        std::vector<CompressedPackGroup> pack_groups;
        pack_groups.reserve(cfg_groups->size());
        for (std::size_t g = 0; g < cfg_groups->size(); ++g) {
          const json::Value grp = cfg_groups->member(g);
          if (!grp.is_object()) {
            return Refuse(Rule::kConfig, "compressed-tensors config group must be an object");
          }
          const auto weights_obj = grp.find("weights");
          if (!weights_obj || !weights_obj->is_object()) {
            return Refuse(Rule::kConfig, "compressed-tensors config group missing weights");
          }
          const auto num_bits = weights_obj->find("num_bits");
          if (!num_bits || !num_bits->int64() ||
              (*num_bits->int64() != 4 && *num_bits->int64() != 8)) {
            return Refuse(Rule::kConfig,
                          "compressed-tensors pack-quantized num_bits must be 4 or 8");
          }
          const auto grp_size = weights_obj->find("group_size");
          if (!grp_size || !grp_size->int64() ||
              (*grp_size->int64() != 32 && *grp_size->int64() != 64 && *grp_size->int64() != 128)) {
            return Refuse(Rule::kConfig,
                          "compressed-tensors pack-quantized group_size must be 32, 64, or 128");
          }
          const auto strategy = StringMember(*weights_obj, "strategy");
          if (strategy && *strategy != "group") {
            return Refuse(Rule::kUnsupported,
                          "compressed-tensors pack-quantized strategy must be group");
          }
          bool grp_sym = false;
          if (const auto sym = weights_obj->find("symmetric"); sym && sym->is_bool()) {
            grp_sym = sym->boolean();
          }
          const auto grp_bits = static_cast<std::uint8_t>(*num_bits->int64());
          const auto grp_gsize = static_cast<std::uint32_t>(*grp_size->int64());
          auto grp_exclude = Patterns(grp);
          if (!grp_exclude) return std::unexpected(grp_exclude.error());
          std::vector<std::string> grp_targets;
          if (const auto targets = grp.find("targets"); targets && !targets->is_null()) {
            if (!targets->is_array() || targets->size() > kMaxExclusions) {
              return Refuse(Rule::kConfig,
                            "compressed-tensors config group targets must be a list of strings");
            }
            for (std::size_t t = 0; t < targets->size(); ++t) {
              const json::Value tv = targets->at(t);
              if (!tv.is_string() || !ValidExclusionPattern(tv.string())) {
                return Refuse(Rule::kConfig,
                              "compressed-tensors config group target is not a valid pattern");
              }
              grp_targets.emplace_back(tv.string());
            }
          }
          const bool has_specific_targets =
              !grp_targets.empty() &&
              std::ranges::none_of(grp_targets, [](const std::string& t) { return t == "Linear"; });
          if (!has_specific_targets) {
            exclude->insert(exclude->end(), grp_exclude->begin(), grp_exclude->end());
          }
          pack_groups.push_back(CompressedPackGroup{
              .bits = grp_bits,
              .group_size = grp_gsize,
              .symmetric = grp_sym,
              .targets = std::move(grp_targets),
              .exclude = std::move(*grp_exclude),
          });
        }
        if (exclude->size() > kMaxExclusions) {
          return Refuse(Rule::kBounds, "compressed-tensors exclusions exceed maximum cap");
        }
        std::ranges::sort(*exclude);
        const auto [first, last] = std::ranges::unique(*exclude);
        exclude->erase(first, last);
        const auto& first_grp = pack_groups.front();
        Quantization q{
            .method = "compressed-tensors",
            .algorithm = "pack-quantized",
            .scheme = QuantScheme::kCompressedPack,
            .exclude = std::move(*exclude),
            .bits = first_grp.bits,
            .group_size = first_grp.group_size,
            .zero_point = !first_grp.symmetric,
            .symmetric = first_grp.symmetric,
            .pack_groups = std::move(pack_groups),
        };
        return std::optional<Quantization>(std::move(q));
      }
      if (fmt == "mixed-precision") {
        const auto cfg_groups = object.find("config_groups");
        if (!cfg_groups || !cfg_groups->is_object() || cfg_groups->size() == 0 ||
            cfg_groups->size() > kMaxQuantizedLayers) {
          return Refuse(Rule::kConfig, "compressed-tensors mixed-precision requires config_groups");
        }
        auto exclude = Patterns(object);
        if (!exclude) return std::unexpected(exclude.error());
        std::vector<CompressedMixedGroup> mixed_groups;
        mixed_groups.reserve(cfg_groups->size());
        for (std::size_t g = 0; g < cfg_groups->size(); ++g) {
          const json::Value grp = cfg_groups->member(g);
          if (!grp.is_object()) {
            return Refuse(Rule::kConfig, "compressed-tensors config group must be an object");
          }
          const auto grp_fmt = StringMember(grp, "format");
          const auto weights_obj = grp.find("weights");
          if (!grp_fmt || !weights_obj || !weights_obj->is_object()) {
            return Refuse(Rule::kConfig,
                          "compressed-tensors mixed-precision group missing format or weights");
          }
          auto grp_exclude = Patterns(grp);
          if (!grp_exclude) return std::unexpected(grp_exclude.error());
          std::vector<std::string> grp_targets;
          if (const auto targets = grp.find("targets"); targets && !targets->is_null()) {
            if (!targets->is_array() || targets->size() > kMaxExclusions) {
              return Refuse(Rule::kConfig,
                            "compressed-tensors config group targets must be a list of strings");
            }
            for (std::size_t t = 0; t < targets->size(); ++t) {
              const json::Value tv = targets->at(t);
              if (!tv.is_string() || !ValidExclusionPattern(tv.string())) {
                return Refuse(Rule::kConfig,
                              "compressed-tensors config group target is not a valid pattern");
              }
              grp_targets.emplace_back(tv.string());
            }
          }
          if (*grp_fmt == "float-quantized") {
            const auto w_type = StringMember(*weights_obj, "type");
            const auto num_bits = weights_obj->find("num_bits");
            const auto strategy = StringMember(*weights_obj, "strategy");
            const auto block = weights_obj->find("block_structure");
            if (w_type != "float" || !num_bits || num_bits->int64() != 8 || strategy != "block" ||
                !block || !block->is_array() || block->size() != 2 || !block->at(0).int64() ||
                !block->at(1).int64() || *block->at(0).int64() <= 0 || *block->at(1).int64() <= 0 ||
                std::cmp_greater(*block->at(0).int64(),
                                 std::numeric_limits<std::uint32_t>::max()) ||
                std::cmp_greater(*block->at(1).int64(),
                                 std::numeric_limits<std::uint32_t>::max())) {
              return Refuse(Rule::kUnsupported,
                            "compressed-tensors float-quantized group must be 8-bit block FP8");
            }
            bool fp8_dyn = false;
            if (const auto act = grp.find("input_activations"); act && act->is_object()) {
              const auto dyn = act->find("dynamic");
              const auto a_bits = act->find("num_bits");
              if (dyn && dyn->is_bool() && dyn->boolean() &&
                  StringMember(*act, "type") == "float" && a_bits && a_bits->int64() == 8) {
                fp8_dyn = true;
              }
            }
            mixed_groups.push_back(CompressedMixedGroup{
                .scheme = QuantScheme::kFp8Scaled,
                .block_rows = static_cast<std::uint32_t>(*block->at(0).int64()),
                .block_cols = static_cast<std::uint32_t>(*block->at(1).int64()),
                .fp8_dynamic_inputs = fp8_dyn,
                .targets = std::move(grp_targets),
                .exclude = std::move(*grp_exclude),
            });
          } else if (*grp_fmt == "nvfp4-pack-quantized") {
            const auto w_type = StringMember(*weights_obj, "type");
            const auto num_bits = weights_obj->find("num_bits");
            const auto grp_size = weights_obj->find("group_size");
            if (w_type != "float" || !num_bits || num_bits->int64() != 4 ||
                (grp_size && (!grp_size->int64() || *grp_size->int64() != 16))) {
              return Refuse(Rule::kUnsupported,
                            "compressed-tensors nvfp4-pack-quantized group must be 4-bit group 16");
            }
            mixed_groups.push_back(CompressedMixedGroup{
                .scheme = QuantScheme::kCompressedNvfp4,
                .targets = std::move(grp_targets),
                .exclude = std::move(*grp_exclude),
            });
          } else {
            return Refuse(Rule::kUnsupported,
                          "a compressed-tensors mixed-precision group format the reader cannot "
                          "describe");
          }
        }
        Quantization q{
            .method = "compressed-tensors",
            .algorithm = "mixed-precision",
            .scheme = QuantScheme::kCompressedMixed,
            .exclude = std::move(*exclude),
            .mixed_groups = std::move(mixed_groups),
        };
        return std::optional<Quantization>(std::move(q));
      }
      return Refuse(Rule::kUnsupported, "a compressed-tensors format the reader cannot describe");
    }
    if (m == "mxfp4") {
      auto exclude = Patterns(object);
      if (!exclude) return std::unexpected(exclude.error());
      Quantization q{
          .method = "mxfp4",
          .algorithm = "mxfp4",
          .scheme = QuantScheme::kMxfp4,
          .exclude = std::move(*exclude),
      };
      return std::optional<Quantization>(std::move(q));
    }
    if (m == "awq") {
      std::int64_t bits = 0;
      if (const auto b = object.find("bits"); b && b->int64()) {
        bits = *b->int64();
      } else if (const auto wb = object.find("w_bit"); wb && wb->int64()) {
        bits = *wb->int64();
      }
      if (bits != 4) {
        return Refuse(Rule::kUnsupported, "AWQ bits must be 4");
      }
      std::int64_t grp = 0;
      if (const auto g = object.find("group_size"); g && g->int64()) {
        grp = *g->int64();
      } else if (const auto qg = object.find("q_group_size"); qg && qg->int64()) {
        grp = *qg->int64();
      }
      if (grp != 32 && grp != 64 && grp != 128) {
        return Refuse(Rule::kUnsupported, "AWQ group_size must be 32, 64, or 128");
      }
      if (const auto zp = object.find("zero_point"); zp && zp->is_bool() && !zp->boolean()) {
        return Refuse(Rule::kUnsupported, "AWQ requires zero_point true");
      }
      if (const auto v = StringMember(object, "version"); v && *v != "gemm") {
        return Refuse(Rule::kUnsupported, "AWQ version must be gemm");
      }
      auto exclude = Patterns(object);
      if (!exclude) return std::unexpected(exclude.error());
      Quantization q{
          .method = "awq",
          .algorithm = "gemm",
          .scheme = QuantScheme::kAwq,
          .exclude = std::move(*exclude),
          .bits = 4,
          .group_size = static_cast<std::uint32_t>(grp),
          .zero_point = true,
      };
      return std::optional<Quantization>(std::move(q));
    }
    if (m == "gptq") {
      const auto b = object.find("bits");
      if (!b || !b->int64() || (*b->int64() != 4 && *b->int64() != 8)) {
        return Refuse(Rule::kUnsupported, "GPTQ bits must be 4 or 8");
      }
      const auto g = object.find("group_size");
      if (!g || !g->int64() || (*g->int64() != 32 && *g->int64() != 64 && *g->int64() != 128)) {
        return Refuse(Rule::kUnsupported, "GPTQ group_size must be 32, 64, or 128");
      }
      bool desc_act = false;
      if (const auto da = object.find("desc_act"); da && da->is_bool()) {
        desc_act = da->boolean();
      }
      const bool gptq_v2 = (StringMember(object, "checkpoint_format") == "gptq_v2" ||
                            StringMember(object, "format") == "gptq_v2");
      auto exclude = Patterns(object);
      if (!exclude) return std::unexpected(exclude.error());
      Quantization q{
          .method = "gptq",
          .algorithm = gptq_v2 ? "gptq_v2" : "gptq",
          .scheme = QuantScheme::kGptq,
          .exclude = std::move(*exclude),
          .bits = static_cast<std::uint8_t>(*b->int64()),
          .group_size = static_cast<std::uint32_t>(*g->int64()),
          .zero_point = true,
          .desc_act = desc_act,
          .gptq_v2 = gptq_v2,
      };
      return std::optional<Quantization>(std::move(q));
    }
    if (m == "fractional_q4") {
      const auto b = object.find("bits");
      if (!b || !b->int64() || *b->int64() != 4) {
        return Refuse(Rule::kUnsupported, "fractional_q4 bits must be 4");
      }
      const auto g = object.find("group_size");
      if (!g || !g->int64() || *g->int64() <= 0 || (*g->int64() % 8) != 0 || *g->int64() > 4096) {
        return Refuse(Rule::kUnsupported,
                      "fractional_q4 group_size must be a positive multiple of 8 up to 4096");
      }
      const auto fmt = StringMember(object, "format");
      if (fmt && *fmt != "packed") {
        return Refuse(Rule::kUnsupported, "fractional_q4 format must be packed");
      }
      auto exclude = Patterns(object);
      if (!exclude) return std::unexpected(exclude.error());
      Quantization q{
          .method = "fractional_q4",
          .algorithm = "packed",
          .scheme = QuantScheme::kFractionalQ4,
          .exclude = std::move(*exclude),
          .bits = 4,
          .group_size = static_cast<std::uint32_t>(*g->int64()),
          .zero_point = false,
          .symmetric = false,
      };
      return std::optional<Quantization>(std::move(q));
    }
    if (m == "exl3") {
      return Refuse(Rule::kUnsupported, "an EXL3 quantization, which the EXL3 reader reads");
    }
    if (described) return groups();
    return Refuse(Rule::kUnsupported, "an unknown quantization method");
  }
  // hf_quant_config.json: ModelOpt's older form nests the description.
  if (const auto nested = object.find("quantization"); nested && nested->is_object()) {
    auto q = ModelOpt(*nested);
    if (!q) {
      return std::unexpected(q.error());
    }
    return std::optional<Quantization>(std::move(*q));
  }
  if (object.find("quant_algo")) {
    auto q = ModelOpt(object);
    if (!q) {
      return std::unexpected(q.error());
    }
    return std::optional<Quantization>(std::move(*q));
  }
  return Refuse(Rule::kUnsupported, "a quantization config of no known form");
}

// fnmatch's '*' and '?' over the whole name, each step charged to
// `budget` (none once it is spent).
std::optional<bool> Matches(std::string_view pattern, std::string_view name,
                            std::uint64_t& budget) {
  std::size_t p = 0;
  std::size_t n = 0;
  std::size_t star = std::string_view::npos;
  std::size_t resume = 0;
  while (n < name.size()) {
    if (budget == 0) {
      return std::nullopt;
    }
    --budget;
    if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == name[n])) {
      ++p;
      ++n;
    } else if (p < pattern.size() && pattern[p] == '*') {
      star = p++;
      resume = n;
    } else if (star != std::string_view::npos) {
      p = star + 1;
      n = ++resume;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

// NOLINTBEGIN(readability-redundant-member-init)
struct Covered {
  std::optional<QuantScheme> scheme{};  // none: excluded, or no module configured
};
// NOLINTEND(readability-redundant-member-init)

// Charges `steps` to `budget`: false when it does not hold them.
bool Charge(std::uint64_t& budget, std::uint64_t steps) {
  if (steps > budget) {
    budget = 0;
    return false;
  }
  budget -= steps;
  return true;
}

bool MatchEscapedClass(char code, char c) {
  switch (code) {
    case 'd':
      return c >= '0' && c <= '9';
    case 'D':
      return c < '0' || c > '9';
    case 'w':
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    case 'W':
      return (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') && (c < '0' || c > '9') && c != '_';
    case 's':
      return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    case 'S':
      return c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v';
    default:
      return c == code;
  }
}

bool MatchCharClass(std::string_view cls, char c) {
  bool negate = false;
  std::size_t i = 0;
  if (!cls.empty() && cls[0] == '^') {
    negate = true;
    ++i;
  }
  bool matched = false;
  while (i < cls.size()) {
    if (cls[i] == '\\' && i + 1 < cls.size()) {
      if (MatchEscapedClass(cls[i + 1], c)) matched = true;
      i += 2;
      continue;
    }
    if (i + 2 < cls.size() && cls[i + 1] == '-' && cls[i + 2] != '\\') {
      if (static_cast<unsigned char>(c) >= static_cast<unsigned char>(cls[i]) &&
          static_cast<unsigned char>(c) <= static_cast<unsigned char>(cls[i + 2])) {
        matched = true;
      }
      i += 3;
      continue;
    }
    if (cls[i] == c) matched = true;
    ++i;
  }
  return negate ? !matched : matched;
}

// Bounded regex matcher for `re:` exclusion patterns (`^`, `$`, `.`, `\d`,
// `\w`, `\s`, escaped literals, `[...]`, `(...)`, `|`, `*`, `+`, `?`).
std::optional<bool> MatchesRegexHere(std::string_view pat, std::string_view text, std::size_t pos,
                                     std::uint64_t& budget, unsigned depth = 0,
                                     bool exact_end = false) {
  if (depth > kMaxRegexAtoms) return std::nullopt;
  if (!Charge(budget, pat.size() + 1)) return std::nullopt;

  // Handle top-level alternation `a|b`.
  {
    int paren = 0;
    bool in_cls = false;
    bool esc = false;
    for (std::size_t i = 0; i < pat.size(); ++i) {
      if (esc) {
        esc = false;
        continue;
      }
      if (pat[i] == '\\') {
        esc = true;
        continue;
      }
      if (in_cls) {
        if (pat[i] == ']') in_cls = false;
        continue;
      }
      if (pat[i] == '[') {
        in_cls = true;
      } else if (pat[i] == '(') {
        ++paren;
      } else if (pat[i] == ')') {
        --paren;
      } else if (pat[i] == '|' && paren == 0) {
        const auto left =
            MatchesRegexHere(pat.substr(0, i), text, pos, budget, depth + 1, exact_end);
        if (!left) return std::nullopt;
        if (*left) return true;
        return MatchesRegexHere(pat.substr(i + 1), text, pos, budget, depth + 1, exact_end);
      }
    }
  }

  if (pat.empty()) return exact_end ? (pos == text.size()) : true;

  if (pat[0] == '^') {
    if (pos != 0) return false;
    return MatchesRegexHere(pat.substr(1), text, pos, budget, depth + 1, exact_end);
  }
  if (pat[0] == '$') {
    if (pat.size() == 1) return pos == text.size();
    if (pos != text.size()) return false;
    return MatchesRegexHere(pat.substr(1), text, pos, budget, depth + 1, exact_end);
  }

  // Parse one atom from `pat[0..atom_end)`.
  std::size_t atom_end = 1;
  if (pat[0] == '\\') {
    atom_end = std::min<std::size_t>(2, pat.size());
  } else if (pat[0] == '[') {
    bool esc = false;
    while (atom_end < pat.size()) {
      if (esc) {
        esc = false;
      } else if (pat[atom_end] == '\\') {
        esc = true;
      } else if (pat[atom_end] == ']') {
        ++atom_end;
        break;
      }
      ++atom_end;
    }
  } else if (pat[0] == '(') {
    int paren = 1;
    bool in_cls = false;
    bool esc = false;
    while (atom_end < pat.size() && paren > 0) {
      if (esc) {
        esc = false;
      } else if (pat[atom_end] == '\\') {
        esc = true;
      } else if (in_cls) {
        if (pat[atom_end] == ']') in_cls = false;
      } else if (pat[atom_end] == '[') {
        in_cls = true;
      } else if (pat[atom_end] == '(') {
        ++paren;
      } else if (pat[atom_end] == ')') {
        --paren;
      }
      ++atom_end;
    }
  }

  const std::string_view atom = pat.substr(0, atom_end);
  char quant = '\0';
  std::size_t rest_start = atom_end;
  if (rest_start < pat.size() &&
      (pat[rest_start] == '*' || pat[rest_start] == '+' || pat[rest_start] == '?')) {
    quant = pat[rest_start];
    ++rest_start;
    if (rest_start < pat.size() && pat[rest_start] == '?') {
      ++rest_start;  // non-greedy modifier
    }
  }
  const std::string_view rest = pat.substr(rest_start);

  const auto match_single = [&](std::size_t at) -> std::optional<bool> {
    if (at >= text.size()) return false;
    if (!Charge(budget, 1)) return std::nullopt;
    const char c = text[at];
    if (atom[0] == '.') return c != '\n';
    if (atom[0] == '\\') {
      return atom.size() >= 2 ? MatchEscapedClass(atom[1], c) : (c == '\\');
    }
    if (atom[0] == '[') {
      return MatchCharClass(atom.substr(1, atom.size() >= 2 ? atom.size() - 2 : 0), c);
    }
    return c == atom[0];
  };

  if (atom[0] == '(') {
    std::string_view inner = atom.substr(1, atom.size() >= 2 ? atom.size() - 2 : 0);
    if (inner.starts_with("?:")) inner.remove_prefix(2);
    if (quant == '\0' || quant == '?') {
      if (quant == '?') {
        const auto skip = MatchesRegexHere(rest, text, pos, budget, depth + 1, exact_end);
        if (!skip) return std::nullopt;
        if (*skip) return true;
      }
      // Try matching `inner` on a prefix `text[pos..mid)` followed by `rest` at `mid`.
      for (std::size_t mid = pos; mid <= text.size(); ++mid) {
        const auto m1 = MatchesRegexHere(inner, text.substr(0, mid), pos, budget, depth + 1, true);
        if (!m1) return std::nullopt;
        if (*m1) {
          const auto m2 = MatchesRegexHere(rest, text, mid, budget, depth + 1, exact_end);
          if (!m2) return std::nullopt;
          if (*m2) return true;
        }
      }
      return false;
    }
    // For `*` or `+` on a group:
    if (quant == '*') {
      const auto skip = MatchesRegexHere(rest, text, pos, budget, depth + 1, exact_end);
      if (!skip) return std::nullopt;
      if (*skip) return true;
    }
    for (std::size_t mid = pos + 1; mid <= text.size(); ++mid) {
      const auto m1 = MatchesRegexHere(inner, text.substr(0, mid), pos, budget, depth + 1, true);
      if (!m1) return std::nullopt;
      if (*m1) {
        const auto m2 = MatchesRegexHere(rest, text, mid, budget, depth + 1, exact_end);
        if (!m2) return std::nullopt;
        if (*m2) return true;
        const auto m3 = MatchesRegexHere(pat, text, mid, budget, depth + 1, exact_end);
        if (!m3) return std::nullopt;
        if (*m3) return true;
      }
    }
    return false;
  }

  if (quant == '\0') {
    const auto ok = match_single(pos);
    if (!ok) return std::nullopt;
    if (!*ok) return false;
    return MatchesRegexHere(rest, text, pos + 1, budget, depth + 1, exact_end);
  }
  if (quant == '?') {
    const auto ok = match_single(pos);
    if (!ok) return std::nullopt;
    if (*ok) {
      const auto m1 = MatchesRegexHere(rest, text, pos + 1, budget, depth + 1, exact_end);
      if (!m1) return std::nullopt;
      if (*m1) return true;
    }
    return MatchesRegexHere(rest, text, pos, budget, depth + 1, exact_end);
  }
  // `*` or `+` on a single-char atom.
  std::size_t max_end = pos;
  while (max_end < text.size()) {
    const auto ok = match_single(max_end);
    if (!ok) return std::nullopt;
    if (!*ok) break;
    ++max_end;
  }
  const std::size_t min_end = (quant == '+') ? (pos + 1) : pos;
  if (max_end < min_end) return false;
  for (std::size_t cur = max_end; cur >= min_end; --cur) {
    const auto m = MatchesRegexHere(rest, text, cur, budget, depth + 1, exact_end);
    if (!m) return std::nullopt;
    if (*m) return true;
    if (cur == min_end) break;
  }
  return false;
}

std::optional<bool> MatchesRegex(std::string_view pattern, std::string_view name,
                                 std::uint64_t& budget) {
  if (pattern.starts_with('^')) {
    return MatchesRegexHere(pattern.substr(1), name, 0, budget);
  }
  return MatchesRegexHere(pattern, name, 0, budget);
}

std::optional<bool> MatchesPatternList(std::span<const std::string> patterns, std::string_view m,
                                       std::uint64_t& budget) {
  for (const std::string& p : patterns) {
    if (p.starts_with("re:")) {
      const auto matched = MatchesRegex(std::string_view(p).substr(3), m, budget);
      if (!matched) {
        return std::nullopt;
      }
      if (*matched) {
        return true;
      }
      continue;
    }
    if (!p.contains('*') && !p.contains('?')) {
      // A comparison reads up to the shorter name and one byte more.
      if (!Charge(budget, std::min(p.size(), m.size()) + 1)) {
        return std::nullopt;
      }
      if (p == m) {
        return true;
      }
      continue;
    }
    const auto matched = Matches(p, m, budget);
    if (!matched) {
      return std::nullopt;
    }
    if (*matched) {
      return true;
    }
  }
  return false;
}

// The configured scheme of module `m` (none when matching spent the budget).
std::optional<Covered> Configured(const Quantization& q, std::string_view m,
                                  std::uint64_t& budget) {
  if (q.scheme) {
    const auto excluded = MatchesPatternList(q.exclude, m, budget);
    if (!excluded) {
      return std::nullopt;
    }
    if (*excluded) {
      return Covered{};
    }
    return Covered{.scheme = q.scheme};
  }
  // The longest configured module that is m or an ancestor of it: each
  // look-up builds the prefix and compares it down the map's depth.
  const std::uint64_t depth = static_cast<std::uint64_t>(std::bit_width(q.layers.size())) + 1;
  std::string_view prefix = m;
  while (true) {
    if (!Charge(budget, (prefix.size() + 1) * depth)) {
      return std::nullopt;
    }
    if (const auto found = q.layers.find(std::string(prefix)); found != q.layers.end()) {
      return Covered{.scheme = found->second};
    }
    const std::size_t dot = prefix.rfind('.');
    if (dot == std::string_view::npos) {
      return Covered{};
    }
    prefix = prefix.substr(0, dot);
  }
}

std::uint64_t Elements(const Tensor& t) {
  std::uint64_t n = 1;
  for (const std::uint64_t d : t.dims) {
    n *= d;  // the reader checked the product
  }
  return n;
}

bool Is(const Tensor& t, std::string_view dtype, std::size_t rank) {
  return t.dtype == dtype && t.dims.size() == rank;
}

// The scheme a scaled weight's dtypes and shapes match under ModelOpt's
// conventions.
std::optional<QuantScheme> Inferred(const Tensor& w, const Tensor& s) {
  // K = 2 · w.dims[1] values a row (a file's size bounds every dimension
  // below 2^63, so the doubling cannot wrap).
  if (Is(w, "U8", 2) && Is(s, "F8_E4M3", 2) && w.dims[0] == s.dims[0] &&
      (w.dims[1] * 2) % 16 == 0 && s.dims[1] == w.dims[1] * 2 / 16) {
    return QuantScheme::kNvfp4;
  }
  if (Is(w, "F8_E4M3", 2) && (Is(s, "U8", 2) || Is(s, "F8_E8M0", 2)) && w.dims[0] == s.dims[0] &&
      w.dims[1] % 32 == 0 && s.dims[1] == w.dims[1] / 32) {
    return QuantScheme::kMxfp8;
  }
  // ModelOpt MXFP4 stores two E2M1 codes per byte and one U8/E8M0 scale
  // per 32 logical inputs. NVFP4 remains distinguishable by its E4M3 scales.
  if (Is(w, "U8", 2) && (Is(s, "U8", 2) || Is(s, "F8_E8M0", 2)) && w.dims[0] == s.dims[0] &&
      w.dims[1] % 16 == 0 && s.dims[1] == w.dims[1] / 16) {
    return QuantScheme::kMxfp4;
  }
  return std::nullopt;
}

// NOLINTBEGIN(readability-redundant-member-init)
struct Pair {
  std::size_t weight = 0;
  std::size_t scale = 0;
  std::optional<std::size_t> tensor_scale{};
  std::uint32_t block_rows = 0, block_cols = 0;
  bool fp8_inputs = false;  // HF fine-grained FP8's dynamic activations
  bool ue8m0_scales = false;
  bool fp4_experts = false;
};
// NOLINTEND(readability-redundant-member-init)

// The pair's format under `scheme`, every part's bytes checked.
std::expected<format::TensorFormat, Error> Describe(QuantScheme scheme, const Pair& p,
                                                    const std::vector<Tensor>& tensors) {
  const Tensor& w = tensors[p.weight];
  const Tensor& s = tensors[p.scale];
  const auto refuse = [&](std::string_view reason) {
    return RefuseTensor(Rule::kQuantization, reason, w, p.weight);
  };
  if (scheme == QuantScheme::kGgmlQ8_0 || scheme == QuantScheme::kGgmlIQ2_XXS) {
    return refuse("a GGML-packed weight cannot have scale companions");
  }
  if (scheme == QuantScheme::kFp8Tensor) {
    if (w.dims.size() != 2 || w.dtype != "F8_E4M3" ||
        (s.dtype != "F32" && s.dtype != "BF16" && s.dtype != "F16") || Elements(s) != 1 ||
        s.dims.size() > 2 || p.tensor_scale ||
        w.dims[0] > std::numeric_limits<std::uint32_t>::max() ||
        w.dims[1] > std::numeric_limits<std::uint32_t>::max()) {
      return refuse(
          "a per-tensor FP8 weight that is not E4M3 codes [N, K] with one F32, BF16 or F16 scale");
    }
    // One block the size of the matrix: the scale grid is 1 x 1. A module
    // with its static `input_scale` declares FP8 activations (W8A8; NV4P,
    // D-130 as amended), recorded as the format's fp8_inputs.
    format::TensorFormat f{.layout = format::Layout::kSplit};
    f.encoding = Encoding::kFp8Scaled;
    f.params.fp8_inputs = p.fp8_inputs;
    f.shape = {.ne = {w.dims[1], w.dims[0], 1, 1}, .rank = 2};
    f.params.block_rows = static_cast<std::uint32_t>(w.dims[0]);
    f.params.block_cols = static_cast<std::uint32_t>(w.dims[1]);
    const auto grid = format::Fp8ScaleShapeOf(f);
    const auto parts = format::PartsOf(f);
    const auto codes_part = parts ? parts->Find(PartRole::kCodes) : std::nullopt;
    const auto scales_part = parts ? parts->Find(PartRole::kBlockScales) : std::nullopt;
    if (!grid || grid->ne[0] != 1 || grid->ne[1] != 1 || !codes_part || !scales_part) {
      return refuse("a ModelOpt FP8 weight whose scale grid is not one block");
    }
    const std::uint64_t expected_scale_bytes =
        s.dtype == "F32" ? scales_part->bytes : scales_part->bytes / 2;
    if (codes_part->bytes != w.extent.bytes || expected_scale_bytes != s.extent.bytes) {
      return refuse("a ModelOpt FP8 weight whose part sizes disagree with its source");
    }
    return f;
  }
  if (scheme == QuantScheme::kFp8Row) {
    if (w.dims.size() != 2 || w.dtype != "F8_E4M3" || s.dtype != "F32" || p.tensor_scale ||
        !((s.dims.size() == 1 && s.dims[0] == w.dims[0]) ||
          (s.dims.size() == 2 && s.dims[0] == w.dims[0] && s.dims[1] == 1)) ||
        w.dims[0] > std::numeric_limits<std::uint32_t>::max() ||
        w.dims[1] > std::numeric_limits<std::uint32_t>::max()) {
      return refuse("a per-row FP8 weight that is not E4M3 codes [N, K] with F32 [N] scales");
    }
    format::TensorFormat f{.layout = format::Layout::kSplit};
    f.encoding = Encoding::kFp8Scaled;
    f.params.fp8_inputs = false;
    f.shape = {.ne = {w.dims[1], w.dims[0], 1, 1}, .rank = 2};
    f.params.block_rows = 1;
    f.params.block_cols = static_cast<std::uint32_t>(w.dims[1]);
    const auto grid = format::Fp8ScaleShapeOf(f);
    const auto parts = format::PartsOf(f);
    const auto codes_part = parts ? parts->Find(PartRole::kCodes) : std::nullopt;
    const auto scales_part = parts ? parts->Find(PartRole::kBlockScales) : std::nullopt;
    if (!grid || grid->ne[0] != 1 || grid->ne[1] != w.dims[0] || !codes_part || !scales_part) {
      return refuse("a per-row FP8 weight whose scale grid is not [1, N]");
    }
    if (codes_part->bytes != w.extent.bytes || scales_part->bytes != s.extent.bytes) {
      return refuse("a per-row FP8 weight whose part sizes disagree with its source");
    }
    return f;
  }
  if (w.dims.size() != 2 || s.dims.size() != 2) {
    return refuse("a scaled weight or its scales of other than two dimensions");
  }
  const std::uint64_t n = w.dims[0];
  format::TensorFormat f{.layout = format::Layout::kSplit};
  std::uint64_t k = 0;
  if (scheme == QuantScheme::kNvfp4) {
    if (w.dtype != "U8" || s.dtype != "F8_E4M3") {
      return refuse("NVFP4 codes that are not U8 or block scales that are not F8_E4M3");
    }
    f.encoding = Encoding::kNvfp4;
    k = w.dims[1] * 2;
    f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
    if (p.tensor_scale) {
      const Tensor& s2 = tensors[*p.tensor_scale];
      if ((s2.dtype != "F32" && s2.dtype != "BF16" && s2.dtype != "F16") || Elements(s2) != 1 ||
          s2.dims.size() > 1) {
        return refuse("an NVFP4 tensor scale that is not one F32, BF16 or F16 value");
      }
      f.params.tensor_scale = true;
    }
  } else if (scheme == QuantScheme::kMxfp4) {
    const bool signed_ok = p.fp4_experts && w.dtype == "I8";
    if ((w.dtype != "U8" && !signed_ok) || (s.dtype != "U8" && s.dtype != "F8_E8M0")) {
      return refuse("MXFP4 codes that are not U8 or block scales that are not E8M0 bytes");
    }
    if (p.tensor_scale) {
      return refuse("an MXFP4 weight with a tensor scale");
    }
    k = w.dims[1] * 2;
    f.encoding = Encoding::kMxfp4;
    f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  } else if (scheme == QuantScheme::kFp8Scaled) {
    const bool valid_scale = p.ue8m0_scales
                                 ? (s.dtype == "F8_E8M0")
                                 : (s.dtype == "F32" || s.dtype == "BF16" || s.dtype == "F16");
    if (w.dtype != "F8_E4M3" || !valid_scale || p.tensor_scale || p.block_rows == 0 ||
        p.block_cols == 0) {
      return refuse(
          "HF block FP8 requires E4M3 codes and F32, BF16, F16 or UE8M0 multiplicative block "
          "scales");
    }
    f.encoding = Encoding::kFp8Scaled;
    k = w.dims[1];
    f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
    f.params.block_rows = p.block_rows;
    f.params.block_cols = p.block_cols;
    f.params.fp8_inputs = p.fp8_inputs;
  } else {
    if (w.dtype != "F8_E4M3" || (s.dtype != "U8" && s.dtype != "F8_E8M0")) {
      return refuse("MXFP8 codes that are not F8_E4M3 or block scales that are not E8M0 bytes");
    }
    if (p.tensor_scale) {
      return refuse("an MXFP8 weight with a tensor scale");
    }
    f.encoding = Encoding::kMxfp8;
    k = w.dims[1];
    f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  }
  const std::uint64_t group = scheme == QuantScheme::kNvfp4 ? 16U : 32U;
  if (scheme == QuantScheme::kFp8Scaled) {
    const auto physical = format::Fp8ScaleShapeOf(f);
    if (!physical || s.dims[0] != physical->ne[1] || s.dims[1] != physical->ne[0]) {
      return refuse("an HF FP8 scale grid whose physical dimensions disagree with block geometry");
    }
  } else {
    if (k % group != 0 || s.dims[0] != n || s.dims[1] != k / group) {
      return refuse("a scaled weight's physical dimensions disagree with its block geometry");
    }
  }
  const auto parts = format::PartsOf(f);
  if (!parts) {
    return refuse("a scaled weight whose rows are not whole blocks");
  }
  const auto bytes = [&](PartRole role) { return parts->Find(role)->bytes; };
  bool scales_bytes_match = false;
  if (s.csf) {
    const std::uint64_t expected_csf = s.csf->codec == CsfCodec::kNvfp4Csf
                                           ? n + ((n * (k / group)) / 2)
                                           : n + ((n * (k / group)) / 8);
    scales_bytes_match = expected_csf == s.extent.bytes;
  } else if (scheme == QuantScheme::kFp8Scaled && s.dtype == "F8_E8M0") {
    // HF block FP8 UE8M0 scales widen losslessly to exact F32 powers of two.
    scales_bytes_match = bytes(PartRole::kBlockScales) == s.extent.bytes * 4;
  } else if (scheme == QuantScheme::kFp8Scaled && s.dtype != "F32") {
    // HF block FP8's BF16 or F16 scales widen exactly to the F32 part.
    scales_bytes_match = bytes(PartRole::kBlockScales) == s.extent.bytes * 2;
  } else {
    scales_bytes_match = bytes(PartRole::kBlockScales) == s.extent.bytes;
  }
  if (bytes(PartRole::kCodes) != w.extent.bytes || !scales_bytes_match ||
      (p.tensor_scale && (tensors[*p.tensor_scale].dtype == "F32" ? 4U : 2U) !=
                             tensors[*p.tensor_scale].extent.bytes)) {
    return refuse("a scaled weight's parts are not the sizes its format gives them");
  }
  return f;
}

}  // namespace

std::expected<std::optional<Quantization>, Error> RecognizeQuantization(json::Value config,
                                                                        const json::Value* hf) {
  if (const auto qobj = config.find("quantization"); qobj && qobj->is_object()) {
    if (const auto qfmt = StringMember(*qobj, "qformat_weight")) {
      if (hf != nullptr) {
        return Refuse(Rule::kConfig,
                      "Mistral params.json quantization and hf_quant_config.json cannot both "
                      "appear");
      }
      const auto scheme_w_val = qobj->find("qscheme_weight");
      const auto scheme_w = StringMember(*qobj, "qscheme_weight");
      if (scheme_w_val && !scheme_w_val->is_null() &&
          (!scheme_w || (*scheme_w != "BLOCK" && *scheme_w != "TENSOR"))) {
        return Refuse(Rule::kUnsupported, "an unsupported Mistral qscheme_weight value");
      }
      const auto act_val = qobj->find("qscheme_act");
      if (scheme_w && *scheme_w == "BLOCK") {
        const auto act_fmt = StringMember(*qobj, "qformat_act");
        const auto bs_out = qobj->find("block_size_out");
        const auto bs_in = qobj->find("block_size_in");
        const auto ue8m0 = qobj->find("use_ue8m0_for_qscales");
        const auto dyn_act = qobj->find("qdynamic_act");
        bool fp8_dyn = false;
        if (dyn_act && !dyn_act->is_null()) {
          if (!dyn_act->is_bool()) {
            return Refuse(Rule::kConfig, "Mistral qdynamic_act flag is not a boolean");
          }
          fp8_dyn = dyn_act->boolean();
        }
        if (*qfmt != "fp8_e4m3" || !act_val || !act_val->is_string() ||
            act_val->string() != "BLOCK" || !act_fmt || *act_fmt != "fp8_e4m3" || !bs_out ||
            !bs_out->int64() || *bs_out->int64() != 1 || !bs_in || !bs_in->int64() ||
            *bs_in->int64() != 32 || !ue8m0 || !ue8m0->is_bool() || !ue8m0->boolean()) {
          return Refuse(Rule::kUnsupported,
                        "an unsupported Mistral BLOCK quantization configuration");
        }
        bool packed_mxfp4 = false;
        if (const auto conv = config.find("converted"); conv && !conv->is_null()) {
          if (!conv->is_object()) {
            return Refuse(Rule::kConfig, "Mistral params.json 'converted' is not an object");
          }
          if (const auto pack = conv->find("PackMxfp4RoutedExperts")) {
            if (!pack->is_bool()) {
              return Refuse(Rule::kConfig, "Mistral PackMxfp4RoutedExperts flag is not a boolean");
            }
            packed_mxfp4 = pack->boolean();
          }
        }
        return Quantization{
            .method = "mistral_mxfp",
            .algorithm = "MXFP8",
            .scheme = QuantScheme::kMxfp8,
            .block_rows = 1,
            .block_cols = 32,
            .fp8_dynamic_inputs = fp8_dyn,
            .mistral_mxfp4_experts = packed_mxfp4,
        };
      }
      const bool bad_act = act_val && !act_val->is_null() &&
                           (!act_val->is_string() || act_val->string() != "TENSOR");
      if (*qfmt != "fp8_e4m3" || bad_act) {
        return Refuse(Rule::kUnsupported, "an unsupported Mistral quantization format");
      }
      return Quantization{
          .method = "mistral_fp8", .algorithm = "FP8", .scheme = QuantScheme::kFp8Tensor};
    }
    return Refuse(Rule::kUnsupported, "an MLX quantization, which the MLX reader reads");
  }
  const auto qc = config.find("quantization_config");
  const bool has_config = qc && !qc->is_null();
  std::optional<Quantization> from_config;
  if (has_config) {
    auto q = Normalize(*qc);
    if (!q) {
      return std::unexpected(q.error());
    }
    from_config = std::move(*q);
  } else if (const auto fp8_wo = config.find("ideogram_fp8_weight_only");
             fp8_wo && fp8_wo->is_bool() && fp8_wo->boolean()) {
    from_config =
        Quantization{.method = "fp8", .algorithm = "row_fp8", .scheme = QuantScheme::kFp8Row};
  }
  if (hf == nullptr) {
    return from_config;
  }
  auto from_hf = Normalize(*hf);
  if (!from_hf) {
    return std::unexpected(from_hf.error());
  }
  // A parameter-group description refines config.json's single ModelOpt
  // algorithm, which must be one of its groups' schemes.
  if (has_config && *from_hf && (**from_hf).algorithm == kParameterGroups) {
    if (!from_config || from_config->method != "modelopt" || !from_config->scheme ||
        std::ranges::none_of((**from_hf).layers,
                             [&](const auto& l) { return l.second == *from_config->scheme; }))
      return Refuse(Rule::kConfig,
                    "config.json and hf_quant_config.json describe different quantizations");
    return from_hf;
  }
  if (has_config && *from_hf != from_config) {
    // ModelOpt 0.37 MIXED_PRECISION checkpoints can list extra quantized
    // modules (e.g. MTP drafter layers) in hf_quant_config.json that
    // config.json's quantization_config omits; accept when hf_quant_config.json
    // is a conflict-free superset of config.json's layer map.
    const bool compatible_layers =
        (*from_hf).has_value() && from_config.has_value() &&
        ((**from_hf).layers == from_config->layers ||
         ((**from_hf).algorithm == "MIXED_PRECISION" &&
          (**from_hf).layers.size() >= from_config->layers.size() &&
          std::ranges::all_of(from_config->layers, [&](const auto& kv) {
            const auto it = (**from_hf).layers.find(kv.first);
            return it != (**from_hf).layers.end() && it->second == kv.second;
          })));
    const bool compatible_exclusions = (*from_hf).has_value() && from_config.has_value() &&
                                       (**from_hf).method == from_config->method &&
                                       (**from_hf).algorithm == from_config->algorithm &&
                                       (**from_hf).scheme == from_config->scheme &&
                                       compatible_layers &&
                                       (**from_hf).block_rows == from_config->block_rows &&
                                       (**from_hf).block_cols == from_config->block_cols &&
                                       (**from_hf).ue8m0_scales == from_config->ue8m0_scales &&
                                       (**from_hf).fp4_experts == from_config->fp4_experts &&
                                       (**from_hf).bits == from_config->bits &&
                                       (**from_hf).group_size == from_config->group_size &&
                                       (**from_hf).zero_point == from_config->zero_point &&
                                       (**from_hf).symmetric == from_config->symmetric &&
                                       (**from_hf).desc_act == from_config->desc_act &&
                                       (**from_hf).gptq_v2 == from_config->gptq_v2 &&
                                       (**from_hf).i8_inputs == from_config->i8_inputs &&
                                       (**from_hf).pack_groups == from_config->pack_groups &&
                                       (**from_hf).mixed_groups == from_config->mixed_groups;
    if (!compatible_exclusions) {
      return Refuse(Rule::kConfig,
                    "config.json and hf_quant_config.json describe different quantizations");
    }
  }
  return from_hf;
}

// NOLINTNEXTLINE(readability-function-size)
std::expected<void, Error> ApplyQuantization(const std::optional<Quantization>& quantization,
                                             std::vector<Tensor>& tensors,
                                             std::span<const SkippedTensor> skipped) {
  if (!quantization) {
    return {};
  }
  const Quantization& q = *quantization;
  std::map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    index.emplace(tensors[i].name, i);
  }
  const auto find = [&](const std::string& name) -> std::optional<std::size_t> {
    const auto found = index.find(name);
    return found == index.end() ? std::nullopt : std::optional(found->second);
  };
  if (q.scheme == QuantScheme::kFp8Scaled) {
    for (const Tensor& t : tensors) {
      const std::array<std::string_view, 2> conflicting =
          q.ue8m0_scales ? std::array<std::string_view, 2>{".weight_scale", ".weight_scale_inv"}
                         : std::array<std::string_view, 2>{".weight_scale", ".scale"};
      for (const std::string_view suffix : conflicting) {
        if (t.name.ends_with(suffix) &&
            find(std::string(t.name.substr(0, t.name.size() - suffix.size())) + ".weight")) {
          return RefuseTensor(Rule::kQuantization,
                              "an HF fp8 weight with a conflicting scale companion", t,
                              static_cast<std::size_t>(&t - tensors.data()));
        }
      }
    }
  }
  const std::string_view kScale =
      (q.method == "mistral_fp8" || q.method == "mistral_mxfp")
          ? ".qscale_weight"
          : (q.scheme == QuantScheme::kFp8Scaled ? (q.ue8m0_scales ? ".scale" : ".weight_scale_inv")
                                                 : ".weight_scale");
  // A part recorded as empty (zero elements: skipped by the safetensors
  // reader) would read as absent, and change the pairing: an empty block
  // scale would leave its weight dense, an empty tensor scale would drop
  // it or take an ancestor's. Each is refused.
  for (const SkippedTensor& t : skipped) {
    const std::string_view name = t.name;
    if (name.ends_with(".weight_scale.nvfp4_csf_fixed") ||
        name.ends_with(".weight_scale.mxfp4_csf_fixed") ||
        name.ends_with(".scale.mxfp4_csf_fixed") || name.ends_with(".scale.nvfp4_csf_fixed")) {
      return Refuse(Rule::kQuantization, "a quantized weight with an empty part");
    }
    if (name.ends_with(".weight_scale.nvfp4_csf_exceptions") ||
        name.ends_with(".weight_scale.mxfp4_csf_exceptions") ||
        name.ends_with(".scale.mxfp4_csf_exceptions") ||
        name.ends_with(".scale.nvfp4_csf_exceptions")) {
      if (t.dims.size() == 1 && t.dims[0] == 0) {
        continue;
      }
      return Refuse(Rule::kQuantization, "a quantized weight with an empty part");
    }
    const bool scale = name.ends_with(kScale) || name.ends_with(".weight_scale") ||
                       name.ends_with(".weight_scale_inv") || name.ends_with(".weight_scale_2") ||
                       name.ends_with(".qscale_weight") ||
                       (q.ue8m0_scales && name.ends_with(".scale"));
    const bool weight =
        name.ends_with(".weight") &&
        (find(std::string(name.substr(0, name.size() - 7)) + ".weight_scale") ||
         find(std::string(name.substr(0, name.size() - 7)) + ".weight_scale_inv") ||
         (q.ue8m0_scales && find(std::string(name.substr(0, name.size() - 7)) + ".scale")) ||
         find(std::string(name.substr(0, name.size() - 7)) + ".qscale_weight") ||
         find(std::string(name.substr(0, name.size() - 7)) + ".weight_scale.nvfp4_csf_fixed") ||
         find(std::string(name.substr(0, name.size() - 7)) + ".weight_scale.mxfp4_csf_fixed") ||
         find(std::string(name.substr(0, name.size() - 7)) + ".scale.mxfp4_csf_fixed") ||
         find(std::string(name.substr(0, name.size() - 7)) + ".scale.nvfp4_csf_fixed"));
    const bool awq_gptq_part =
        name.ends_with(".weight_packed") || name.ends_with(".weight_global_scale") ||
        name.ends_with(".weight_offset") || name.ends_with(".weight_min") ||
        name.ends_with(".qweight") || name.ends_with(".scales") || name.ends_with(".qzeros") ||
        name.ends_with(".weight_zero_point") || name.ends_with(".g_idx") || name == "g_idx" ||
        name.ends_with(".weight_g_idx") || name.ends_with(".weight_shape") ||
        name.ends_with("_blocks") || name.ends_with("_scales") || name.ends_with("_bias");
    const bool ggml_weight = name.ends_with(".weight") && [&]() {
      const auto it = q.layers.find(std::string(name.substr(0, name.size() - 7)));
      return it != q.layers.end() &&
             (it->second == QuantScheme::kGgmlQ8_0 || it->second == QuantScheme::kGgmlIQ2_XXS);
    }();
    if (scale || weight || awq_gptq_part || ggml_weight) {
      return Refuse(Rule::kQuantization, "a quantized weight with an empty part");
    }
  }

  if (q.method == "mistral_mxfp") {
    constexpr std::string_view kQscale = ".qscale_weight";
    constexpr std::string_view kExpScale = ".weight_scale";
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      if (name.ends_with(kQscale) && name.size() > kQscale.size()) {
        const std::string module(name.substr(0, name.size() - kQscale.size()));
        if (find(module + ".weight_scale") || find(module + ".weight_scale_inv")) {
          return RefuseTensor(Rule::kQuantization,
                              "a Mistral MXFP8 weight with conflicting scale companions",
                              tensors[i], i);
        }
        const auto wi = find(module + ".weight");
        if (!wi) {
          return RefuseTensor(Rule::kQuantization,
                              "an orphan Mistral .qscale_weight without .weight companion",
                              tensors[i], i);
        }
        Tensor& w = tensors[*wi];
        Tensor& s = tensors[i];
        if (w.dtype != "BF16" || s.dtype != "F32" || w.dims.size() != 2 || s.dims.size() != 2 ||
            w.dims[0] == 0 || w.dims[1] == 0 || (w.dims[1] % 32U) != 0 || s.dims[0] != w.dims[0] ||
            s.dims[1] != w.dims[1] / 32U) {
          return RefuseTensor(Rule::kQuantization,
                              "a Mistral MXFP8 pair disagrees with BF16 [N, K] + F32 [N, K/32]", w,
                              *wi);
        }
        const std::uint64_t n = w.dims[0];
        const std::uint64_t k = w.dims[1];
        format::TensorFormat f{
            .encoding = Encoding::kMxfp8,
            .layout = format::Layout::kSplit,
            .shape = {.ne = {k, n, 1, 1}, .rank = 2},
        };
        w.format = f;
        w.part = PartRole::kCodes;
        w.experts = false;
        w.mistral_bf16_mxfp8 = true;
        s.format = f;
        s.part = PartRole::kBlockScales;
        s.experts = false;
        s.mistral_bf16_mxfp8 = true;
        const auto expected_w = SourcePartBytes(w);
        const auto expected_s = SourcePartBytes(s);
        if (!expected_w || w.extent.bytes != *expected_w || !expected_s ||
            s.extent.bytes != *expected_s) {
          return RefuseTensor(Rule::kQuantization,
                              "a Mistral MXFP8 pair's physical byte sizes disagree with shape", w,
                              *wi);
        }
      } else if (name.ends_with(kExpScale) && name.size() > kExpScale.size()) {
        const std::string module(name.substr(0, name.size() - kExpScale.size()));
        const bool is_ungated_expert =
            module.contains(".experts.") && (module.ends_with(".w1") || module.ends_with(".w2"));
        if (!q.mistral_mxfp4_experts || !is_ungated_expert) {
          return RefuseTensor(Rule::kQuantization,
                              "an unexpected Mistral .weight_scale outside PackMxfp4RoutedExperts",
                              tensors[i], i);
        }
        const auto wi = find(module + ".weight");
        if (!wi) {
          return RefuseTensor(Rule::kQuantization,
                              "an orphan Mistral MXFP4 expert weight_scale without .weight",
                              tensors[i], i);
        }
        Tensor& w = tensors[*wi];
        Tensor& s = tensors[i];
        if (w.dtype != "U8" || (s.dtype != "U8" && s.dtype != "F8_E8M0") || w.dims.size() != 2 ||
            s.dims.size() != 2 || w.dims[0] == 0 || w.dims[1] == 0 || (w.dims[1] % 16U) != 0 ||
            s.dims[0] != w.dims[0] || s.dims[1] != w.dims[1] / 16U) {
          return RefuseTensor(Rule::kQuantization,
                              "a Mistral MXFP4 expert pair disagrees with U8 [N, K/2] + U8 "
                              "[N, K/32]",
                              w, *wi);
        }
        const std::uint64_t n = w.dims[0];
        const std::uint64_t k = w.dims[1] * 2U;
        format::TensorFormat f{
            .encoding = Encoding::kMxfp4,
            .layout = format::Layout::kSplit,
            .shape = {.ne = {k, n, 1, 1}, .rank = 2},
        };
        const auto parts = format::PartsOf(f);
        if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
            parts->Find(PartRole::kBlockScales)->bytes != s.extent.bytes) {
          return RefuseTensor(Rule::kQuantization,
                              "a Mistral MXFP4 expert pair's byte sizes disagree with format", w,
                              *wi);
        }
        w.format = f;
        w.part = PartRole::kCodes;
        w.experts = false;  // rank-2 single-expert matrix, never a 3D stacked expert array
        w.mistral_mxfp4_packed = true;
        s.format = f;
        s.part = PartRole::kBlockScales;
        s.experts = false;
        s.mistral_mxfp4_packed = true;
      } else if (name.ends_with(".weight") && tensors[i].dtype == "U8" &&
                 name.contains(".experts.")) {
        const std::string module(name.substr(0, name.size() - 7U));
        if (!find(module + ".weight_scale")) {
          return RefuseTensor(Rule::kQuantization,
                              "an unpaired Mistral MXFP4 expert .weight without .weight_scale",
                              tensors[i], i);
        }
      } else if (name.ends_with(".weight_scale_inv")) {
        return RefuseTensor(Rule::kQuantization,
                            "a conflicting .weight_scale_inv in a Mistral MXFP checkpoint",
                            tensors[i], i);
      }
    }
    return {};
  }

  if (q.algorithm == kParameterGroups) {
    // A parameter group's stacked routed experts (Inkling 2's
    // `<m>.<p>_weight`, output-major rows a plane, one plane an expert):
    //   NVFP4: U8 codes [E, N, K / 2] (even element in the low nibble),
    //   `_weight_scale` F8_E4M3 [E, N, K / 16], `_weight_amax` F32 [E] and
    //   `_weight_outer_scale_denominator` F32 [1]: each expert's tensor
    //   scale amax[e] / denominator (one F32 division at import, as the
    //   reference's dequantization; the denominator's value is read then);
    //   MXFP8: F8_E4M3 codes [E, N, K], `_weight_scale` U8 (UE8M0) [E, N, K / 32].
    // Read as `<m>.<p>.weight` and its parts. A fused gate-and-up `w13`
    // (w1 and w3 by row: gate row i at 2i, up row i at 2i + 1) is relaid
    // out per expert into the stacked convention, its gate rows then its up
    // rows (kDeinterleavePlanes). A listed tensor this file lacks is
    // another file's (the drafter's `mtp.safetensors`).
    for (const auto& [listed, scheme] : q.layers) {
      constexpr std::string_view kWeight = "_weight";
      const auto wi = find(listed);
      if (!wi) continue;
      if (!listed.ends_with(kWeight) || listed.size() == kWeight.size())
        return RefuseTensor(Rule::kQuantization,
                            "a parameter group's quantized tensor that is not a `_weight`",
                            tensors[*wi], *wi);
      const std::string stem = listed.substr(0, listed.size() - kWeight.size());
      const auto si = find(listed + "_scale");
      const bool nvfp4 = scheme == QuantScheme::kNvfp4;
      const auto ai = nvfp4 ? find(listed + "_amax") : std::nullopt;
      const auto di = nvfp4 ? find(listed + "_outer_scale_denominator") : std::nullopt;
      Tensor& w = tensors[*wi];
      const auto refuse = [&](std::string_view reason) {
        return RefuseTensor(Rule::kQuantization, reason, w, *wi);
      };
      if (!si || (nvfp4 && (!ai || !di)) || w.dims.size() != 3 || tensors[*si].dims.size() != 3)
        return refuse("parameter-group experts without their scales or a rank-3 shape");
      Tensor& sc = tensors[*si];
      const std::uint64_t E = w.dims[0];
      const std::uint64_t N = w.dims[1];
      const std::uint64_t K = nvfp4 ? 2 * w.dims[2] : w.dims[2];
      const std::uint64_t block = nvfp4 ? 16 : 32;
      if (E == 0 || N == 0 || K == 0 || K % block != 0 || sc.dims[0] != E || sc.dims[1] != N ||
          sc.dims[2] != K / block)
        return refuse("parameter-group experts whose scales disagree with their blocks");
      if (nvfp4 ? (w.dtype != "U8" || sc.dtype != "F8_E4M3")
                : (w.dtype != "F8_E4M3" || (sc.dtype != "U8" && sc.dtype != "F8_E8M0")))
        return refuse("parameter-group experts of other than their scheme's dtypes");
      const bool fused = stem.ends_with(".w13");
      if (fused && N % 2 != 0) return refuse("fused w13 experts of an odd row count");
      format::TensorFormat f{.encoding = nvfp4 ? Encoding::kNvfp4 : Encoding::kMxfp8,
                             .layout = format::Layout::kSplit,
                             .shape = {.ne = {K, N, E, 1}, .rank = 3}};
      f.params.tensor_scale = nvfp4;
      f.params.fp4_inputs = nvfp4 && q.fp4_inputs.contains(listed);
      const auto parts = format::PartsOf(f);
      if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
          parts->Find(PartRole::kBlockScales)->bytes != sc.extent.bytes)
        return refuse("parameter-group experts whose parts are not the sizes their format gives");
      const std::string module = stem.substr(0, stem.rfind('.'));
      const std::string out = module + "." + stem.substr(stem.rfind('.') + 1);
      const auto planes = [&](std::uint64_t row_bytes) -> std::optional<AffinePackInfo> {
        if (!fused) return std::nullopt;
        return AffinePackInfo{.kind = AffinePackKind::kDeinterleavePlanes,
                              .k = N / 2,
                              .n = row_bytes,
                              .scale_bytes = 1,
                              .planes = E};
      };
      const auto bind = [&](Tensor& t, PartRole role, std::string name,
                            const std::optional<AffinePackInfo>& ap) {
        t.name = std::move(name);
        t.format = f;
        t.part = role;
        t.experts = role != PartRole::kTensorScale;
        t.affine_pack = ap;
      };
      bind(w, PartRole::kCodes, out + ".weight", planes(nvfp4 ? K / 2 : K));
      bind(sc, PartRole::kBlockScales, out + ".weight_scale", planes(K / block));
      if (nvfp4) {
        Tensor& amax = tensors[*ai];
        Tensor& den = tensors[*di];
        if (amax.dtype != "F32" || amax.dims != std::vector<std::uint64_t>{E} ||
            amax.extent.bytes != 4 * E || den.dtype != "F32" || Elements(den) != 1 ||
            den.dims.size() > 1 || den.extent.bytes != 4)
          return refuse(
              "NVFP4 parameter-group experts without an F32 amax an expert and one F32 "
              "denominator");
        bind(amax, PartRole::kTensorScale, out + ".weight_scale_2", std::nullopt);
        amax.scalar_storage = Encoding::kF32;
        amax.scalar_fold = ScalarFold::kDivide;
        amax.scalar_divisor_tensor = di;
        den.divisor = true;
      }
    }
    return {};
  }

  if (q.scheme == QuantScheme::kMxfp4) {
    std::uint64_t mxfp4_budget = kMatchBudget;
    std::vector<Tensor> synthesized_mxfp4;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kDownScales = ".down_proj_scales";
      constexpr std::string_view kGateUpScales = ".gate_up_proj_scales";
      if (name.ends_with(kDownScales) && name.size() > kDownScales.size()) {
        const std::string module(name.substr(0, name.size() - kDownScales.size()));
        const auto covered = Configured(q, module, mxfp4_budget);
        if (!covered) {
          return Refuse(Rule::kBounds,
                        "quantization exclusions beyond the reader's matching budget");
        }
        if (covered->scheme && !find(module + ".down_proj_blocks")) {
          return RefuseTensor(Rule::kQuantization, "MXFP4 scales missing blocks companion",
                              tensors[i], i);
        }
      } else if (name.ends_with(kGateUpScales) && name.size() > kGateUpScales.size()) {
        const std::string module(name.substr(0, name.size() - kGateUpScales.size()));
        const auto covered = Configured(q, module, mxfp4_budget);
        if (!covered) {
          return Refuse(Rule::kBounds,
                        "quantization exclusions beyond the reader's matching budget");
        }
        if (covered->scheme && !find(module + ".gate_up_proj_blocks")) {
          return RefuseTensor(Rule::kQuantization, "MXFP4 scales missing blocks companion",
                              tensors[i], i);
        }
      }
    }
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kDownBlocks = ".down_proj_blocks";
      constexpr std::string_view kGateUpBlocks = ".gate_up_proj_blocks";
      const bool is_down = name.ends_with(kDownBlocks) && name.size() > kDownBlocks.size();
      const bool is_gate_up =
          !is_down && name.ends_with(kGateUpBlocks) && name.size() > kGateUpBlocks.size();
      if (!is_down && !is_gate_up) continue;

      const std::string module(
          name.substr(0, name.size() - (is_down ? kDownBlocks.size() : kGateUpBlocks.size())));
      const auto covered = Configured(q, module, mxfp4_budget);
      if (!covered) {
        return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
      }
      if (!covered->scheme) continue;

      const std::string scale_name =
          module + (is_down ? ".down_proj_scales" : ".gate_up_proj_scales");
      const std::string bias_name = module + (is_down ? ".down_proj_bias" : ".gate_up_proj_bias");
      const auto scale_idx = find(scale_name);
      if (!scale_idx) {
        return RefuseTensor(Rule::kQuantization, "MXFP4 blocks missing scales companion",
                            tensors[i], i);
      }
      const auto bias_idx = find(bias_name);

      Tensor& w = tensors[i];
      Tensor& s = tensors[*scale_idx];
      if (w.dtype != "U8" || (s.dtype != "U8" && s.dtype != "F8_E8M0")) {
        return RefuseTensor(Rule::kQuantization,
                            "MXFP4 blocks must be U8 and scales must be U8 or F8_E8M0", w, i);
      }
      if (w.dims.size() != 4 || s.dims.size() != 3 || w.dims[3] != 16 || w.dims[0] == 0 ||
          w.dims[1] == 0 || w.dims[2] == 0 || s.dims[0] != w.dims[0] || s.dims[1] != w.dims[1] ||
          s.dims[2] != w.dims[2]) {
        return RefuseTensor(Rule::kQuantization,
                            "MXFP4 blocks and scales dimensions disagree with 32-element blocks", w,
                            i);
      }
      const std::uint64_t E = w.dims[0];
      const std::uint64_t rows = w.dims[1];
      const std::uint64_t G = w.dims[2];
      const std::uint64_t K = G * 32;

      if (is_down) {
        format::TensorFormat f{
            .encoding = Encoding::kMxfp4,
            .layout = format::Layout::kSplit,
            .shape = {.ne = {K, rows, E, 1}, .rank = 3},
        };
        const auto parts = format::PartsOf(f);
        if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
            parts->Find(PartRole::kBlockScales)->bytes != s.extent.bytes) {
          return RefuseTensor(Rule::kQuantization,
                              "MXFP4 down_proj extents disagree with format size", w, i);
        }
        w.name = module + ".down_proj.weight";
        w.dims = {E, rows, G * 16};
        w.format = f;
        w.part = PartRole::kCodes;
        w.experts = true;

        s.name = module + ".down_proj.scales";
        s.dims = {E, rows, G};
        s.format = f;
        s.part = PartRole::kBlockScales;
        s.experts = true;

        if (bias_idx) {
          Tensor& b = tensors[*bias_idx];
          if (b.dims.size() != 2 || b.dims[0] != E || b.dims[1] != rows) {
            return RefuseTensor(Rule::kQuantization,
                                "MXFP4 down_proj_bias dimensions disagree with experts and rows", b,
                                *bias_idx);
          }
          b.name = module + ".down_proj.bias";
          b.experts = false;
        }
      } else {
        if (rows % 2 != 0) {
          return RefuseTensor(Rule::kQuantization,
                              "MXFP4 gate_up_proj rows must be even for gate/up deinterleaving", w,
                              i);
        }
        const std::uint64_t F = rows / 2;
        format::TensorFormat f{
            .encoding = Encoding::kMxfp4,
            .layout = format::Layout::kSplit,
            .shape = {.ne = {K, F, E, 1}, .rank = 3},
        };
        const auto parts = format::PartsOf(f);
        if (!parts || parts->Find(PartRole::kCodes)->bytes * 2 != w.extent.bytes ||
            parts->Find(PartRole::kBlockScales)->bytes * 2 != s.extent.bytes) {
          return RefuseTensor(Rule::kQuantization,
                              "MXFP4 gate_up_proj extents disagree with format size", w, i);
        }
        w.name = module + ".gate_proj.weight";
        w.dims = {E, F, G * 16};
        w.format = f;
        w.part = PartRole::kCodes;
        w.experts = true;
        w.affine_pack = AffinePackInfo{
            .kind = AffinePackKind::kDeinterleaveRows,
            .k = F * E,
            .n = G * 16,
            .group = 1,
            .bits = 4,
            .scale_bytes = 1,
            .odd_rows = false,
        };
        Tensor w_up = w;
        w_up.name = module + ".up_proj.weight";
        w_up.affine_pack->odd_rows = true;
        synthesized_mxfp4.push_back(std::move(w_up));

        s.name = module + ".gate_proj.scales";
        s.dims = {E, F, G};
        s.format = f;
        s.part = PartRole::kBlockScales;
        s.experts = true;
        s.affine_pack = AffinePackInfo{
            .kind = AffinePackKind::kDeinterleaveRows,
            .k = F * E,
            .n = G,
            .group = 1,
            .bits = 4,
            .scale_bytes = 1,
            .odd_rows = false,
        };
        Tensor s_up = s;
        s_up.name = module + ".up_proj.scales";
        s_up.affine_pack->odd_rows = true;
        synthesized_mxfp4.push_back(std::move(s_up));

        if (bias_idx) {
          Tensor& b = tensors[*bias_idx];
          const auto b_enc = format::EncodingOfDtype(b.dtype);
          std::uint8_t b_elem_bytes = 0U;
          if (b.dtype == "F32")
            b_elem_bytes = 4U;
          else if (b.dtype == "BF16" || b.dtype == "F16")
            b_elem_bytes = 2U;
          if (!b_enc || b_elem_bytes == 0 || b.dims.size() != 2 || b.dims[0] != E ||
              b.dims[1] != 2 * F || b.extent.bytes != 2 * F * E * b_elem_bytes) {
            return RefuseTensor(Rule::kQuantization,
                                "MXFP4 gate_up_proj_bias dimensions or dtype invalid", b,
                                *bias_idx);
          }
          format::TensorFormat bf{
              .encoding = *b_enc,
              .layout = format::Layout::kDense,
              .shape = {.ne = {F, E, 1, 1}, .rank = 2},
          };
          b.name = module + ".gate_proj.bias";
          b.dims = {E, F};
          b.format = bf;
          b.part = PartRole::kData;
          b.experts = false;
          b.affine_pack = AffinePackInfo{
              .kind = AffinePackKind::kDeinterleaveRows,
              .k = F * E,
              .n = 1,
              .group = 1,
              .bits = 4,
              .scale_bytes = b_elem_bytes,
              .odd_rows = false,
          };
          Tensor b_up = b;
          b_up.name = module + ".up_proj.bias";
          b_up.affine_pack->odd_rows = true;
          synthesized_mxfp4.push_back(std::move(b_up));
        }
      }
    }
    if (!synthesized_mxfp4.empty()) {
      tensors.insert(tensors.end(), std::make_move_iterator(synthesized_mxfp4.begin()),
                     std::make_move_iterator(synthesized_mxfp4.end()));
    }
  }

  if (q.scheme == QuantScheme::kNvfp4) {
    // ModelOpt's stacked routed experts of a fused-MoE module (Llama 4):
    // `<m>.gate_up_proj` and `<m>.down_proj`, U8 codes [E, K / 2, N] and
    // E4M3 block scales `<m>.<p>_weight_scale` [E, K / 16, N] stored
    // input-major (a plane a matrix), one scalar tensor scale
    // `<m>.<p>_weight_scale_2` for every expert. Each is read as one
    // output-major table (rows N, K / 2 codes and K / 16 scales a row;
    // kTransposePlanes over all N columns), named `<m>.<p>.weight` and its
    // parts. The fused projection's N columns are the mapping's
    // gate_up_experts role whole: its rows keep the source's column order,
    // so the component's gate and up halves (components/moe.cc) are the
    // source's own convention, not this reader's.
    std::uint64_t budget = kMatchBudget;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kDown = ".down_proj";
      constexpr std::string_view kGateUp = ".gate_up_proj";
      const bool is_down = name.ends_with(kDown) && name.size() > kDown.size();
      const bool is_gate_up = !is_down && name.ends_with(kGateUp) && name.size() > kGateUp.size();
      if (!is_down && !is_gate_up) continue;
      const auto scale_idx = find(std::string(name) + "_weight_scale");
      const auto tensor_scale_idx = find(std::string(name) + "_weight_scale_2");
      if (!scale_idx) continue;
      const std::string module(name.substr(0, name.size() - (is_down ? kDown : kGateUp).size()));
      const auto covered = Configured(q, module, budget);
      if (!covered) {
        return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
      }
      if (covered->scheme != QuantScheme::kNvfp4) continue;
      if (!tensor_scale_idx || tensors[i].dims.size() != 3)
        return RefuseTensor(Rule::kQuantization,
                            "stacked NVFP4 experts without a scalar tensor scale or a rank-3 shape",
                            tensors[i], i);
      Tensor& w = tensors[i];
      Tensor& sc = tensors[*scale_idx];
      Tensor& ts = tensors[*tensor_scale_idx];
      const auto refuse = [&](std::string_view reason) {
        return RefuseTensor(Rule::kQuantization, reason, w, i);
      };
      if (w.dtype != "U8" || sc.dtype != "F8_E4M3" || sc.dims.size() != 3 || ts.dtype != "F32" ||
          Elements(ts) != 1 || ts.dims.size() > 1)
        return refuse(
            "stacked NVFP4 experts with other than U8 codes, E4M3 block scales and one "
            "scalar tensor scale");
      const std::uint64_t E = w.dims[0];
      const std::uint64_t R = w.dims[1];
      const std::uint64_t N = w.dims[2];
      if (E == 0 || R == 0 || N == 0 || (2 * R) % 16 != 0 || sc.dims[0] != E ||
          sc.dims[1] != (2 * R) / 16 || sc.dims[2] != N)
        return refuse("stacked NVFP4 experts whose scales disagree with 16-element blocks");
      const std::uint64_t K = 2 * R;
      format::TensorFormat f{.encoding = Encoding::kNvfp4,
                             .layout = format::Layout::kSplit,
                             .shape = {.ne = {K, N, E, 1}, .rank = 3}};
      f.params.tensor_scale = true;
      const auto parts = format::PartsOf(f);
      if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
          parts->Find(PartRole::kBlockScales)->bytes != sc.extent.bytes || ts.extent.bytes != 4)
        return refuse("stacked NVFP4 experts whose parts are not the sizes their format gives");
      const auto pack = [&](std::uint64_t rows) {
        return AffinePackInfo{.kind = AffinePackKind::kTransposePlanes,
                              .k = rows,
                              .n = N,
                              .scale_bytes = 1,
                              .planes = E,
                              .col_begin = 0,
                              .cols_taken = N};
      };
      const std::string weight(name);
      const auto bind = [&](Tensor& t, PartRole role, std::string new_name,
                            std::vector<std::uint64_t> dims,
                            const std::optional<AffinePackInfo>& ap) {
        t.name = std::move(new_name);
        t.dims = std::move(dims);
        t.format = f;
        t.part = role;
        t.experts = role != PartRole::kTensorScale;
        t.affine_pack = ap;
      };
      bind(w, PartRole::kCodes, weight + ".weight", {E, N, R}, pack(R));
      bind(sc, PartRole::kBlockScales, weight + ".weight_scale", {E, N, K / 16}, pack(K / 16));
      bind(ts, PartRole::kTensorScale, weight + ".weight_scale_2", {E},
           AffinePackInfo{.kind = AffinePackKind::kBroadcastScalar,
                          .k = 1,
                          .n = 1,
                          .scale_bytes = 4,
                          .planes = E});
    }
    index.clear();
    for (std::size_t i = 0; i < tensors.size(); ++i) index.emplace(tensors[i].name, i);
  }

  // Pairs sharded 2D F8_E4M3 tables (e.g. Qwen4's 128-shard n-gram PLE table)
  // that share a single scalar `<ancestor>.weight_scale` (F32, BF16 or F16)
  // with no `<ancestor>.weight` of its own.
  const auto apply_shared_fp8_scalar_shards =
      [&](std::vector<bool>& described) -> std::expected<void, Error> {
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      if (described[i] || tensors[i].part != PartRole::kData || tensors[i].dtype != "F8_E4M3" ||
          tensors[i].dims.size() != 2) {
        continue;
      }
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kWeightSuffix = ".weight";
      if (name.size() <= kWeightSuffix.size() || !name.ends_with(kWeightSuffix)) continue;
      const std::string_view module = name.substr(0, name.size() - kWeightSuffix.size());
      std::optional<std::size_t> scale_idx;
      for (std::size_t dot = module.rfind('.'); dot != std::string_view::npos && dot != 0;
           dot = module.rfind('.', dot - 1)) {
        const std::string ancestor(module.substr(0, dot));
        if (const auto s = find(ancestor + ".weight_scale")) {
          if (!find(ancestor + ".weight") && Elements(tensors[*s]) == 1 &&
              tensors[*s].dims.size() <= 2 &&
              (tensors[*s].dtype == "F32" || tensors[*s].dtype == "BF16" ||
               tensors[*s].dtype == "F16")) {
            scale_idx = s;
          }
          break;
        }
      }
      if (!scale_idx) continue;
      const Pair pair{.weight = i, .scale = *scale_idx, .fp8_inputs = false};
      auto f = Describe(QuantScheme::kFp8Tensor, pair, tensors);
      if (!f) return std::unexpected(f.error());
      tensors[i].format = *f;
      tensors[i].part = PartRole::kCodes;
      tensors[i].experts = false;
      described[i] = true;

      Tensor& sc = tensors[*scale_idx];
      if (described[*scale_idx]) {
        if (sc.part != PartRole::kBlockScales || sc.format.encoding != Encoding::kFp8Scaled ||
            sc.format.shape.ne[0] != f->shape.ne[0]) {
          return RefuseTensor(Rule::kQuantization,
                              "a shared FP8 scalar scale whose shards disagree on row width", sc,
                              *scale_idx);
        }
      } else {
        sc.format = *f;
        sc.part = PartRole::kBlockScales;
        sc.dims = {1, 1};
        sc.experts = false;
        if (sc.dtype == "BF16") sc.scalar_storage = Encoding::kBF16;
        if (sc.dtype == "F16") sc.scalar_storage = Encoding::kF16;
        described[*scale_idx] = true;
      }
    }
    return {};
  };

  const auto apply_compressed_nvfp4_one =
      [&](std::size_t i, const std::string& module) -> std::expected<void, Error> {
    const auto scale_idx = find(module + ".weight_scale");
    const auto s2_idx = find(module + ".weight_global_scale");
    if (!scale_idx || !s2_idx) {
      return RefuseTensor(
          Rule::kQuantization,
          "compressed-tensors nvfp4 missing weight_scale or weight_global_scale companion",
          tensors[i], i);
    }
    Tensor& w = tensors[i];
    Tensor& s = tensors[*scale_idx];
    Tensor& s2 = tensors[*s2_idx];
    if (w.dtype != "U8" || s.dtype != "F8_E4M3") {
      return RefuseTensor(Rule::kQuantization,
                          "NVFP4 codes that are not U8 or block scales that are not F8_E4M3", w, i);
    }
    if ((s2.dtype != "F32" && s2.dtype != "BF16" && s2.dtype != "F16") || Elements(s2) != 1 ||
        s2.dims.size() > 1) {
      return RefuseTensor(Rule::kQuantization,
                          "an NVFP4 tensor scale that is not one F32, BF16 or F16 value", s2,
                          *s2_idx);
    }
    if (w.dims.size() != 2 || s.dims.size() != 2) {
      return RefuseTensor(Rule::kQuantization,
                          "a scaled weight or its scales of other than two dimensions", w, i);
    }
    const std::uint64_t n = w.dims[0];
    const std::uint64_t k = w.dims[1] * 2;
    if (k % 16 != 0 || s.dims[0] != n || s.dims[1] != k / 16) {
      return RefuseTensor(Rule::kQuantization,
                          "a scaled weight's physical dimensions disagree with its block geometry",
                          w, i);
    }
    format::TensorFormat f{
        .encoding = Encoding::kNvfp4,
        .params = {.tensor_scale = true},
        .layout = format::Layout::kSplit,
        .shape = {.ne = {k, n, 1, 1}, .rank = 2},
    };
    const auto parts = format::PartsOf(f);
    if (!parts) {
      return RefuseTensor(Rule::kQuantization, "a scaled weight whose rows are not whole blocks", w,
                          i);
    }
    if (parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
        parts->Find(PartRole::kBlockScales)->bytes != s.extent.bytes) {
      return RefuseTensor(Rule::kQuantization,
                          "a scaled weight's parts are not the sizes its format gives them", w, i);
    }
    const std::uint64_t s2_bytes = s2.dtype == "F32" ? 4U : 2U;
    if (s2.extent.bytes != s2_bytes) {
      return RefuseTensor(Rule::kQuantization,
                          "a scaled weight's parts are not the sizes its format gives them", s2,
                          *s2_idx);
    }
    w.name = module + ".weight";
    w.format = f;
    w.part = PartRole::kCodes;
    w.experts = false;

    s.format = f;
    s.part = PartRole::kBlockScales;
    s.experts = false;

    s2.name = module + ".weight_scale_2";
    s2.format = f;
    s2.part = PartRole::kTensorScale;
    s2.experts = false;
    s2.scalar_storage = format::EncodingOfDtype(s2.dtype);
    s2.scalar_fold = ScalarFold::kReciprocal;
    return {};
  };

  if (q.scheme == QuantScheme::kCompressedNvfp4) {
    std::uint64_t budget = kMatchBudget;
    std::vector<bool> described(tensors.size(), false);
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kSuffix = ".weight_packed";
      if (!name.ends_with(kSuffix) || name.size() <= kSuffix.size()) {
        continue;
      }
      const std::string module(name.substr(0, name.size() - kSuffix.size()));
      const auto covered = Configured(q, module, budget);
      if (!covered) {
        return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
      }
      if (!covered->scheme) {
        continue;
      }
      if (auto ok = apply_compressed_nvfp4_one(i, module); !ok) return ok;
      described[i] = true;
      described[*find(module + ".weight_scale")] = true;
      described[*find(module + ".weight_global_scale")] = true;
    }
    return apply_shared_fp8_scalar_shards(described);
  }

  if (q.scheme == QuantScheme::kCompressedMixed) {
    std::uint64_t budget = kMatchBudget;
    std::vector<bool> described(tensors.size(), false);
    const auto match_mixed_group =
        [&](std::string_view module,
            QuantScheme want) -> std::expected<const CompressedMixedGroup*, Error> {
      const auto top_excl = MatchesPatternList(q.exclude, module, budget);
      if (!top_excl) {
        return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
      }
      if (*top_excl) return nullptr;
      for (const CompressedMixedGroup& grp : q.mixed_groups) {
        if (grp.scheme != want) continue;
        const auto grp_excl = MatchesPatternList(grp.exclude, module, budget);
        if (!grp_excl) {
          return Refuse(Rule::kBounds,
                        "quantization exclusions beyond the reader's matching budget");
        }
        if (*grp_excl) continue;
        const bool specific =
            !grp.targets.empty() &&
            std::ranges::none_of(grp.targets, [](const std::string& t) { return t == "Linear"; });
        if (specific) {
          const auto grp_tgt = MatchesPatternList(grp.targets, module, budget);
          if (!grp_tgt) {
            return Refuse(Rule::kBounds,
                          "quantization exclusions beyond the reader's matching budget");
          }
          if (!*grp_tgt) continue;
        }
        return &grp;
      }
      return nullptr;
    };
    // Pass 1: NVFP4 packed modules.
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kSuffix = ".weight_packed";
      if (!name.ends_with(kSuffix) || name.size() <= kSuffix.size()) continue;
      const std::string module(name.substr(0, name.size() - kSuffix.size()));
      auto grp = match_mixed_group(module, QuantScheme::kCompressedNvfp4);
      if (!grp) return std::unexpected(grp.error());
      if (*grp == nullptr) continue;
      if (auto ok = apply_compressed_nvfp4_one(i, module); !ok) return ok;
      described[i] = true;
      described[*find(module + ".weight_scale")] = true;
      described[*find(module + ".weight_global_scale")] = true;
    }
    // Pass 2: block-FP8 modules (`.weight` + `.weight_scale` or `.weight_scale_inv`).
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      if (described[i]) continue;
      const std::string_view name = tensors[i].name;
      std::string module;
      if (name.ends_with(".weight_scale") && name.size() > 13) {
        module = std::string(name.substr(0, name.size() - 13));
      } else if (name.ends_with(".weight_scale_inv") && name.size() > 17) {
        module = std::string(name.substr(0, name.size() - 17));
      } else {
        continue;
      }
      const auto weight = find(module + ".weight");
      if (!weight || described[*weight]) continue;
      auto grp = match_mixed_group(module, QuantScheme::kFp8Scaled);
      if (!grp) return std::unexpected(grp.error());
      if (*grp == nullptr) continue;
      const Pair pair{
          .weight = *weight,
          .scale = i,
          .block_rows = (*grp)->block_rows,
          .block_cols = (*grp)->block_cols,
          .fp8_inputs = (*grp)->fp8_dynamic_inputs,
      };
      auto f = Describe(QuantScheme::kFp8Scaled, pair, tensors);
      if (!f) return std::unexpected(f.error());
      tensors[*weight].format = *f;
      tensors[*weight].part = PartRole::kCodes;
      tensors[*weight].experts = false;
      described[*weight] = true;

      tensors[i].format = *f;
      tensors[i].part = PartRole::kBlockScales;
      tensors[i].experts = false;
      if (tensors[i].dtype == "BF16") tensors[i].scalar_storage = Encoding::kBF16;
      if (tensors[i].dtype == "F16") tensors[i].scalar_storage = Encoding::kF16;
      described[i] = true;
    }
    return apply_shared_fp8_scalar_shards(described);
  }

  if (q.scheme == QuantScheme::kFractionalQ4) {
    // Packed fractional_q4: M.weight_packed U8 [N, K / 2] (low nibble = even
    // col), M.weight_scale F16 [N, K / group], and either:
    //   - M.weight_offset F16 [N, K / group]: (q + offset) * scale (LLM QAT),
    //   - M.weight_min F16 [N, K / group]: q * scale + min (vision PTQ int4_affine).
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kPacked = ".weight_packed";
      if (!name.ends_with(kPacked) || name.size() <= kPacked.size()) continue;
      const std::string module(name.substr(0, name.size() - kPacked.size()));
      const auto scale_idx = find(module + ".weight_scale");
      const auto offset_idx = find(module + ".weight_offset");
      const auto min_idx = find(module + ".weight_min");
      if (!scale_idx || (offset_idx.has_value() == min_idx.has_value())) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 weight must have weight_scale and exactly one of "
                            "weight_offset or weight_min",
                            tensors[i], i);
      }
      Tensor& w = tensors[i];
      Tensor& s = tensors[*scale_idx];
      const bool is_fractional = offset_idx.has_value();
      Tensor& o = tensors[is_fractional ? *offset_idx : *min_idx];
      if (w.dtype != "U8" || w.dims.size() != 2 || s.dtype != "F16" || s.dims.size() != 2 ||
          o.dtype != "F16" || o.dims.size() != 2) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 parts must be U8 [N, K/2] and F16 [N, K/group]", w, i);
      }
      const std::uint64_t n = w.dims[0];
      if (n == 0 || w.dims[1] == 0 || w.dims[1] > (std::numeric_limits<std::uint64_t>::max() / 2)) {
        return RefuseTensor(Rule::kBounds, "fractional_q4 weight dimensions are invalid", w, i);
      }
      const std::uint64_t k = w.dims[1] * 2;
      if (s.dims[0] != n || o.dims[0] != n || s.dims[1] == 0 || s.dims[1] != o.dims[1] ||
          k % s.dims[1] != 0) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 scale/offset shape disagrees with weight shape", w, i);
      }
      const std::uint64_t group = k / s.dims[1];
      if (group == 0 || (group % 8) != 0 || group > 4096) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 inferred group_size must be a multiple of 8 up to 4096",
                            w, i);
      }
      if (is_fractional && group != q.group_size) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 group_size disagrees with quantization_config", w, i);
      }
      const bool is_embed = (module == "embed_tokens" || module.ends_with(".embed_tokens"));
      format::TensorFormat f{
          .encoding = Encoding::kAffine,
          .params = {.bits = 4,
                     .group = static_cast<std::uint32_t>(group),
                     .scale = format::AffineScale::kF16,
                     .zero_point = false,
                     .symmetric = false,
                     .fractional_offset = is_fractional,
                     .i8_inputs = is_fractional && q.i8_inputs && !is_embed},
          .layout = format::Layout::kSplit,
          .shape = {.ne = {k, n, 1, 1}, .rank = 2},
      };
      const auto parts = format::PartsOf(f);
      if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
          parts->Find(PartRole::kBlockScales)->bytes != s.extent.bytes ||
          parts->Find(PartRole::kBiases)->bytes != o.extent.bytes) {
        return RefuseTensor(Rule::kQuantization,
                            "fractional_q4 part byte extents disagree with format", w, i);
      }
      w.name = module + ".weight";
      w.format = f;
      w.part = PartRole::kCodes;
      w.experts = false;

      s.name = module + ".weight_scale";
      s.format = f;
      s.part = PartRole::kBlockScales;
      s.experts = false;

      o.name = module + ".weight_bias";
      o.format = f;
      o.part = PartRole::kBiases;
      o.experts = false;
    }
    // Vision PTQ int8_symmetric (e.g. Muse Glimmer 1.5 INT4 shard 4):
    // M.weight I8 [N, K] (signed [-127, 127]) + M.weight_scale F16 [N, K / group],
    // decoded as int8(q) * scale without zero-point/bias part or widening (D-108).
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      constexpr std::string_view kWeight = ".weight";
      if (!name.ends_with(kWeight) || name.size() <= kWeight.size()) continue;
      if (tensors[i].dtype != "I8" || tensors[i].part != PartRole::kData) continue;
      const std::string module(name.substr(0, name.size() - kWeight.size()));
      const auto scale_idx = find(module + ".weight_scale");
      if (!scale_idx) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric weight is missing its weight_scale companion",
                            tensors[i], i);
      }
      if (find(module + ".weight_offset") || find(module + ".weight_min") ||
          find(module + ".weight_zero_point") || find(module + ".weight_bias")) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric weight cannot carry an offset, min, zero, or bias part",
                            tensors[i], i);
      }
      Tensor& w = tensors[i];
      Tensor& s = tensors[*scale_idx];
      if (w.dims.size() != 2 || s.dtype != "F16" || s.dims.size() != 2) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric parts must be I8 [N, K] and F16 [N, K/group]", w, i);
      }
      const std::uint64_t n = w.dims[0];
      const std::uint64_t k = w.dims[1];
      if (n == 0 || k == 0 || s.dims[0] != n || s.dims[1] == 0 || k % s.dims[1] != 0) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric scale shape disagrees with weight shape", w, i);
      }
      const std::uint64_t group = k / s.dims[1];
      if (group == 0 || (group % 8) != 0 || group > 4096) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric inferred group_size must be a multiple of 8 up to 4096",
                            w, i);
      }
      format::TensorFormat f{
          .encoding = Encoding::kAffine,
          .params = {.bits = 8,
                     .group = static_cast<std::uint32_t>(group),
                     .scale = format::AffineScale::kF16,
                     .zero_point = true,
                     .symmetric = true,
                     .signed_codes = true},
          .layout = format::Layout::kSplit,
          .shape = {.ne = {k, n, 1, 1}, .rank = 2},
      };
      const auto parts = format::PartsOf(f);
      if (!parts || parts->Find(PartRole::kCodes)->bytes != w.extent.bytes ||
          parts->Find(PartRole::kBlockScales)->bytes != s.extent.bytes) {
        return RefuseTensor(Rule::kQuantization,
                            "int8_symmetric part byte extents disagree with format", w, i);
      }
      w.format = f;
      w.part = PartRole::kCodes;
      w.experts = false;

      s.format = f;
      s.part = PartRole::kBlockScales;
      s.experts = false;
    }
    return {};
  }

  if (q.scheme == QuantScheme::kAwq || q.scheme == QuantScheme::kGptq ||
      q.scheme == QuantScheme::kCompressedPack) {
    std::uint64_t budget = kMatchBudget;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const std::string_view name = tensors[i].name;
      std::string module;
      if (name.ends_with(".qweight") && name.size() > 8) {
        module = std::string(name.substr(0, name.size() - 8));
      } else if (name.ends_with(".weight_packed") && name.size() > 14) {
        module = std::string(name.substr(0, name.size() - 14));
      } else {
        continue;
      }
      const auto covered = Configured(q, module, budget);
      if (!covered) {
        return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
      }
      if (!covered->scheme) {
        continue;
      }
      std::vector<const CompressedPackGroup*> matched_groups;
      if (q.scheme == QuantScheme::kCompressedPack && !q.pack_groups.empty()) {
        for (int pass = 0; pass < 2 && matched_groups.empty(); ++pass) {
          for (const CompressedPackGroup& grp : q.pack_groups) {
            const bool specific =
                !grp.targets.empty() && std::ranges::none_of(grp.targets, [](const std::string& t) {
                  return t == "Linear";
                });
            if ((pass == 0) != specific) continue;
            const auto grp_excl = MatchesPatternList(grp.exclude, module, budget);
            if (!grp_excl) {
              return Refuse(Rule::kBounds,
                            "quantization exclusions beyond the reader's matching budget");
            }
            if (*grp_excl) continue;
            if (specific) {
              const auto grp_tgt = MatchesPatternList(grp.targets, module, budget);
              if (!grp_tgt) {
                return Refuse(Rule::kBounds,
                              "quantization exclusions beyond the reader's matching budget");
              }
              if (!*grp_tgt) continue;
            }
            matched_groups.push_back(&grp);
          }
        }
        if (matched_groups.empty()) {
          continue;
        }
      }
      std::optional<std::size_t> scale_idx = find(module + ".scales");
      if (!scale_idx) {
        scale_idx = find(module + ".weight_scale");
      }
      if (!scale_idx) {
        return RefuseTensor(Rule::kQuantization, "quantized weight missing scale companion",
                            tensors[i], i);
      }
      std::optional<std::size_t> zero_idx = find(module + ".qzeros");
      if (!zero_idx) {
        zero_idx = find(module + ".weight_zero_point");
      }
      std::uint32_t group = q.group_size;
      std::uint8_t bits = q.bits;
      bool symmetric = q.symmetric;
      if (!matched_groups.empty()) {
        const CompressedPackGroup* chosen = matched_groups.front();
        if (matched_groups.size() > 1 && tensors[i].dims.size() == 2 &&
            tensors[*scale_idx].dims.size() == 2) {
          const Tensor& wt = tensors[i];
          const Tensor& st = tensors[*scale_idx];
          for (const CompressedPackGroup* cand : matched_groups) {
            if (!zero_idx && !cand->symmetric) continue;
            if (zero_idx && cand->symmetric) continue;
            const std::uint64_t pack = 32U / cand->bits;
            if (cand->group_size < pack) continue;
            const std::uint64_t ratio = cand->group_size / pack;
            const bool shape_ok = (wt.dims[0] == st.dims[0] && wt.dims[1] == st.dims[1] * ratio) ||
                                  (wt.dims[1] == st.dims[1] && wt.dims[0] == st.dims[0] * ratio);
            if (shape_ok) {
              chosen = cand;
              break;
            }
          }
        }
        bits = chosen->bits;
        group = chosen->group_size;
        symmetric = chosen->symmetric;
      }
      if (!zero_idx) {
        if (!(q.scheme == QuantScheme::kCompressedPack && symmetric)) {
          return RefuseTensor(Rule::kQuantization, "quantized weight missing zero companion",
                              tensors[i], i);
        }
      }
      std::optional<std::size_t> g_idx = find(module + ".g_idx");
      if (!g_idx) {
        g_idx = find(module + ".weight_g_idx");
      }
      if (q.desc_act && !g_idx) {
        return RefuseTensor(Rule::kQuantization, "GPTQ with desc_act requires g_idx companion",
                            tensors[i], i);
      }
      std::optional<std::size_t> shape_idx = find(module + ".weight_shape");
      if (shape_idx) {
        const Tensor& st = tensors[*shape_idx];
        if (st.dims.size() != 1 || st.dims[0] != 2 || (st.dtype != "I64" && st.dtype != "I32")) {
          return RefuseTensor(Rule::kQuantization,
                              "weight_shape companion must be 1D with 2 elements and I64 or I32",
                              st, *shape_idx);
        }
      }

      Tensor& w = tensors[i];
      Tensor& s = tensors[*scale_idx];

      if (w.dims.size() != 2 || s.dims.size() != 2 ||
          (zero_idx && tensors[*zero_idx].dims.size() != 2)) {
        return RefuseTensor(Rule::kQuantization,
                            "a quantized weight or companions of other than two dimensions", w, i);
      }

      std::uint64_t K = 0;
      std::uint64_t N = 0;
      AffinePackKind w_kind = AffinePackKind::kAwqCodes;
      AffinePackKind s_kind = AffinePackKind::kTransposeScales;
      AffinePackKind z_kind = AffinePackKind::kAwqZeros;
      bool s_needs_transpose = true;
      bool gptq_v1_offset = false;

      if (q.scheme == QuantScheme::kAwq) {
        if (w.dtype != "I32" || (zero_idx && tensors[*zero_idx].dtype != "I32")) {
          return RefuseTensor(Rule::kQuantization, "AWQ weights and zeros must be I32", w, i);
        }
        K = w.dims[0];
        N = w.dims[1] * 8;
        bits = 4;
        w_kind = AffinePackKind::kAwqCodes;
        s_kind = AffinePackKind::kTransposeScales;
        z_kind = AffinePackKind::kAwqZeros;
      } else if (q.scheme == QuantScheme::kGptq) {
        if (w.dtype != "I32" || (zero_idx && tensors[*zero_idx].dtype != "I32")) {
          return RefuseTensor(Rule::kQuantization, "GPTQ weights and zeros must be I32", w, i);
        }
        const std::uint64_t pack = 32U / bits;
        K = w.dims[0] * pack;
        N = w.dims[1];
        w_kind = AffinePackKind::kGptqCodes;
        s_kind = AffinePackKind::kTransposeScales;
        z_kind = AffinePackKind::kGptqZeros;
        gptq_v1_offset = !q.gptq_v2;
      } else {
        // kCompressedPack
        if (w.dtype != "I32" || (zero_idx && tensors[*zero_idx].dtype != "I32")) {
          return RefuseTensor(Rule::kQuantization,
                              "compressed-tensors pack-quantized weight and zeros must be I32", w,
                              i);
        }
        const std::uint64_t pack = 32U / bits;
        if (group == 0 || group < pack) {
          return RefuseTensor(Rule::kQuantization, "group size must be >= 32 / bits", w, i);
        }
        const std::uint64_t ratio = group / pack;
        if (w.dims[0] == s.dims[0] && w.dims[1] == s.dims[1] * ratio) {
          N = w.dims[0];
          K = w.dims[1] * pack;
          w_kind = AffinePackKind::kRowPackedCodes;
          s_needs_transpose = false;
        } else if (w.dims[1] == s.dims[1] && w.dims[0] == s.dims[0] * ratio) {
          K = w.dims[0] * pack;
          N = w.dims[1];
          w_kind = AffinePackKind::kGptqCodes;
          s_kind = AffinePackKind::kTransposeScales;
          s_needs_transpose = true;
        } else {
          return RefuseTensor(
              Rule::kQuantization,
              "compressed-tensors pack-quantized weight and scale dimensions mismatch", w, i);
        }
        z_kind = AffinePackKind::kGptqZeros;
        gptq_v1_offset = false;
      }

      if (K == 0 || N == 0 || group == 0 || K % group != 0) {
        return RefuseTensor(Rule::kQuantization,
                            "a quantized weight's dimensions disagree with group geometry", w, i);
      }
      const std::uint64_t G = K / group;

      format::AffineScale scale_type = format::AffineScale::kNone;
      std::uint8_t scale_bytes = 2;
      if (s.dtype == "BF16") {
        scale_type = format::AffineScale::kBF16;
        scale_bytes = 2;
      } else if (s.dtype == "F16") {
        scale_type = format::AffineScale::kF16;
        scale_bytes = 2;
      } else if (s.dtype == "F32") {
        scale_type = format::AffineScale::kF32;
        scale_bytes = 4;
      } else {
        return RefuseTensor(Rule::kQuantization, "unsupported scale dtype for affine quantization",
                            s, *scale_idx);
      }

      if (s_needs_transpose) {
        if (s.dims[0] != G || s.dims[1] != N) {
          return RefuseTensor(Rule::kQuantization,
                              "quantized scale dimensions disagree with K and N", s, *scale_idx);
        }
      } else {
        if (s.dims[0] != N || s.dims[1] != G) {
          return RefuseTensor(Rule::kQuantization,
                              "quantized scale dimensions disagree with K and N", s, *scale_idx);
        }
      }

      bool z_row_packed = false;
      if (zero_idx) {
        Tensor& z = tensors[*zero_idx];
        if (q.scheme == QuantScheme::kAwq) {
          if (z.dims[0] != G || z.dims[1] != N / 8) {
            return RefuseTensor(Rule::kQuantization, "AWQ zero dimensions disagree with G and N", z,
                                *zero_idx);
          }
        } else {
          const std::uint64_t pack = 32U / bits;
          const bool g_by_n = (z.dims[0] == G && z.dims[1] == N / pack);
          const bool n_by_g =
              (q.scheme == QuantScheme::kCompressedPack && z.dims[0] == N / pack && z.dims[1] == G);
          if (!g_by_n && !n_by_g) {
            return RefuseTensor(Rule::kQuantization,
                                "quantized zero dimensions disagree with G and N", z, *zero_idx);
          }
          if (q.scheme == QuantScheme::kCompressedPack) {
            z_row_packed = (G == N / pack) ? !s_needs_transpose : n_by_g;
          }
        }
      }

      if (g_idx) {
        const Tensor& gt = tensors[*g_idx];
        if (gt.dtype != "I32" || Elements(gt) != K || gt.extent.bytes != K * 4) {
          return RefuseTensor(Rule::kQuantization, "GPTQ g_idx extent does not match K elements",
                              gt, *g_idx);
        }
      }

      format::TensorFormat f{
          .encoding = format::Encoding::kAffine,
          .params =
              {
                  .bits = bits,
                  .group = group,
                  .scale = scale_type,
                  .zero_point = true,
                  .symmetric = !zero_idx.has_value(),
              },
          .layout = format::Layout::kSplit,
          .shape = {.ne = {K, N, 1, 1}, .rank = 2},
      };

      const auto parts = format::PartsOf(f);
      if (!parts) {
        return RefuseTensor(Rule::kQuantization, "invalid affine format", w, i);
      }

      w.name = module + ".weight";
      w.dims = {N, K * bits / 8};
      w.dtype = "U8";
      w.format = f;
      w.part = format::PartRole::kCodes;
      w.experts = false;
      w.affine_pack = AffinePackInfo{
          .kind = w_kind,
          .k = K,
          .n = N,
          .group = group,
          .bits = bits,
          .scale_bytes = scale_bytes,
          .gptq_v1_offset = gptq_v1_offset,
          .g_idx_tensor_index = g_idx,
      };

      s.name = module + ".weight_scale";
      s.dims = {N, G};
      s.format = f;
      s.part = format::PartRole::kBlockScales;
      s.experts = false;
      if (s_needs_transpose) {
        s.affine_pack = AffinePackInfo{
            .kind = s_kind,
            .k = K,
            .n = N,
            .group = group,
            .bits = bits,
            .scale_bytes = scale_bytes,
            .gptq_v1_offset = gptq_v1_offset,
        };
      }

      if (zero_idx) {
        Tensor& z = tensors[*zero_idx];
        z.name = module + ".weight_zero";
        z.dims = {N, ((G * bits) + 7) / 8};
        z.dtype = "U8";
        z.format = f;
        z.part = format::PartRole::kZeros;
        z.experts = false;
        z.affine_pack = AffinePackInfo{
            .kind = z_kind,
            .k = K,
            .n = N,
            .group = group,
            .bits = bits,
            .scale_bytes = scale_bytes,
            .gptq_v1_offset = gptq_v1_offset,
            .row_packed_zeros = z_row_packed,
        };
      }
    }
    return {};
  }
  // An NVFP4 weight without a tensor scale of its own takes its nearest
  // ancestor module's, when that module has one and no block scales (a
  // table stored as row shards under one scale, as Qwen3.8's n-gram
  // table): the shared tensor is then the tensor-scale part of each.
  const auto inherited = [&](std::string_view module) -> std::optional<std::size_t> {
    for (std::size_t dot = module.rfind('.'); dot != std::string_view::npos && dot != 0;
         dot = module.rfind('.', dot - 1)) {
      const std::string ancestor(module.substr(0, dot));
      if (const auto s2 = find(ancestor + ".weight_scale_2")) {
        return find(ancestor + std::string(kScale)) ? std::nullopt : s2;
      }
    }
    return std::nullopt;
  };
  std::uint64_t budget = kMatchBudget;
  std::vector<bool> described(tensors.size(), false);
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string_view name = tensors[i].name;
    bool is_csf = false;
    CsfCodec codec = CsfCodec::kNvfp4Csf;
    std::string module;
    std::string exc_name;
    if (tensors[i].affine_pack && tensors[i].affine_pack->kind == AffinePackKind::kTransposePlanes)
      continue;  // stacked experts, described above

    constexpr std::string_view kWeightScaleNvfp4Csf = ".weight_scale.nvfp4_csf_fixed";
    constexpr std::string_view kWeightScaleMxfp4Csf = ".weight_scale.mxfp4_csf_fixed";
    constexpr std::string_view kScaleMxfp4Csf = ".scale.mxfp4_csf_fixed";
    constexpr std::string_view kScaleNvfp4Csf = ".scale.nvfp4_csf_fixed";

    constexpr std::string_view kWeightScaleInv = ".weight_scale_inv";
    bool from_scale_inv = false;
    if (name.ends_with(kWeightScaleNvfp4Csf) && name.size() > kWeightScaleNvfp4Csf.size()) {
      is_csf = true;
      codec = CsfCodec::kNvfp4Csf;
      module = std::string(name.substr(0, name.size() - kWeightScaleNvfp4Csf.size()));
      exc_name = module + ".weight_scale.nvfp4_csf_exceptions";
    } else if (name.ends_with(kWeightScaleMxfp4Csf) && name.size() > kWeightScaleMxfp4Csf.size()) {
      is_csf = true;
      codec = CsfCodec::kMxfp4Csf;
      module = std::string(name.substr(0, name.size() - kWeightScaleMxfp4Csf.size()));
      exc_name = module + ".weight_scale.mxfp4_csf_exceptions";
    } else if (name.ends_with(kScaleMxfp4Csf) && name.size() > kScaleMxfp4Csf.size()) {
      is_csf = true;
      codec = CsfCodec::kMxfp4Csf;
      module = std::string(name.substr(0, name.size() - kScaleMxfp4Csf.size()));
      exc_name = module + ".scale.mxfp4_csf_exceptions";
    } else if (name.ends_with(kScaleNvfp4Csf) && name.size() > kScaleNvfp4Csf.size()) {
      is_csf = true;
      codec = CsfCodec::kNvfp4Csf;
      module = std::string(name.substr(0, name.size() - kScaleNvfp4Csf.size()));
      exc_name = module + ".scale.nvfp4_csf_exceptions";
    } else if (name.ends_with(kScale) && name.size() > kScale.size()) {
      module = std::string(name.substr(0, name.size() - kScale.size()));
    } else if (q.scheme != QuantScheme::kFp8Scaled && q.method != "mistral_fp8" &&
               name.ends_with(kWeightScaleInv) && name.size() > kWeightScaleInv.size() &&
               (tensors[i].dtype == "U8" || tensors[i].dtype == "F8_E8M0")) {
      // ModelOpt MIXED_PRECISION MXFP8 layers (e.g. Muse Glimmer 1.5 ViT)
      // spell their E8M0 block scales `.weight_scale_inv` instead of
      // `.weight_scale`; polarity is still multiplicative 2^(e - 127).
      module = std::string(name.substr(0, name.size() - kWeightScaleInv.size()));
      from_scale_inv = true;
    } else {
      continue;
    }

    if (!is_csf) {
      if (q.scheme == QuantScheme::kFp8Scaled && q.ue8m0_scales) {
        if (find(module + ".weight_scale") || find(module + ".weight_scale_inv")) {
          return Refuse(Rule::kQuantization, "a weight with ambiguous scale companion spellings");
        }
      } else {
        const std::string_view competing = (q.scheme == QuantScheme::kFp8Scaled || from_scale_inv)
                                               ? ".weight_scale"
                                               : ".weight_scale_inv";
        if (find(module + std::string(competing))) {
          return Refuse(Rule::kQuantization, "a weight with ambiguous scale companion spellings");
        }
      }
    } else {
      if (find(module + ".weight_scale") || find(module + ".scale") ||
          find(module + ".weight_scale_inv")) {
        return Refuse(Rule::kQuantization, "a weight with ambiguous scale companion spellings");
      }
      if (tensors[i].dtype != "U8") {
        return Refuse(Rule::kQuantization, "CSF fixed scale tensor must have U8 dtype");
      }
    }
    const auto weight = find(module + ".weight");
    if (!weight) continue;
    const auto covered = Configured(q, module, budget);
    if (!covered) {
      return Refuse(Rule::kBounds, "quantization exclusions beyond the reader's matching budget");
    }
    if (!is_csf && Elements(tensors[i]) <= 1 && tensors[*weight].dtype == "F8_E4M3" &&
        covered->scheme != QuantScheme::kFp8Tensor) {
      continue;  // not a weight's block scales: a tensor of its own, dense
    }

    std::optional<std::size_t> exc_index{};
    if (is_csf) {
      if (const auto found_exc = find(exc_name)) {
        const auto& exc = tensors[*found_exc];
        if (exc.dtype != "U32") {
          return Refuse(Rule::kQuantization, "CSF exceptions tensor must have U32 dtype");
        }
        exc_index = found_exc;
      } else {
        const auto sk =
            std::ranges::find_if(skipped, [&](const auto& s) { return s.name == exc_name; });
        if (sk != skipped.end()) {
          if (sk->dims.size() != 1 || sk->dims[0] != 0) {
            return Refuse(Rule::kQuantization, "a quantized weight with an empty part");
          }
          exc_index = std::nullopt;
        } else {
          return Refuse(Rule::kQuantization, "a CSF scale tensor without an exceptions companion");
        }
      }
    }

    std::optional<QuantScheme> scheme;
    if (is_csf) {
      if (covered->scheme) {
        scheme = covered->scheme;
      } else if (codec == CsfCodec::kNvfp4Csf) {
        scheme = QuantScheme::kNvfp4;
      } else if (tensors[*weight].dtype == "F8_E4M3") {
        scheme = QuantScheme::kMxfp8;
      } else {
        scheme = QuantScheme::kMxfp4;
      }
    } else if (q.scheme == QuantScheme::kFp8Scaled && q.ue8m0_scales && q.fp4_experts &&
               (tensors[*weight].dtype == "I8" || tensors[*weight].dtype == "U8") &&
               tensors[i].dtype == "F8_E8M0") {
      scheme = QuantScheme::kMxfp4;
    } else if (q.scheme == QuantScheme::kFp8Scaled && q.ue8m0_scales &&
               tensors[*weight].dtype == "F8_E4M3" && tensors[i].dtype == "F8_E8M0" &&
               tensors[*weight].dims.size() == 2 && tensors[i].dims.size() == 2 &&
               tensors[i].dims[0] == tensors[*weight].dims[0] &&
               tensors[*weight].dims[1] % 32 == 0 &&
               tensors[i].dims[1] == tensors[*weight].dims[1] / 32 &&
               tensors[*weight].dims[0] !=
                   ((tensors[*weight].dims[0] + q.block_rows - 1) / q.block_rows)) {
      scheme = QuantScheme::kMxfp8;
    } else {
      scheme = covered->scheme ? covered->scheme : Inferred(tensors[*weight], tensors[i]);
    }
    if (!scheme) {
      return RefuseTensor(Rule::kQuantization,
                          "a scaled weight the quantization config does not describe",
                          tensors[*weight], *weight);
    }
    if (from_scale_inv && *scheme != QuantScheme::kMxfp8) {
      return RefuseTensor(Rule::kQuantization,
                          "a non-MXFP8 weight cannot use U8/E8M0 .weight_scale_inv scales",
                          tensors[*weight], *weight);
    }

    if (is_csf) {
      const Tensor& w = tensors[*weight];
      if (w.dims.size() != 2) {
        return RefuseTensor(Rule::kQuantization, "a scaled weight of other than two dimensions", w,
                            *weight);
      }
      const std::uint64_t rows = w.dims[0];
      std::uint64_t cols = 0;
      if (*scheme == QuantScheme::kNvfp4) {
        cols = (w.dims[1] * 2) / 16;
      } else if (*scheme == QuantScheme::kMxfp8) {
        cols = w.dims[1] / 32;
      } else {
        cols = (w.dims[1] * 2) / 32;
      }
      if (rows == 0 || rows % 16 != 0) {
        return Refuse(Rule::kQuantization, "CSF scale rows must be a multiple of 16");
      }
      if (codec == CsfCodec::kNvfp4Csf) {
        if (cols == 0 || cols % 2 != 0) {
          return Refuse(Rule::kQuantization, "NVFP4 CSF scale cols must be a multiple of 2");
        }
      } else {
        if (cols == 0 || cols % 8 != 0) {
          return Refuse(Rule::kQuantization, "MXFP4 CSF scale cols must be a multiple of 8");
        }
      }
      if (rows * cols > 0x00ffffffu) {
        return Refuse(Rule::kQuantization, "CSF scale elements exceed 24-bit exception indexing");
      }
      const std::uint64_t expected_fixed = (codec == CsfCodec::kNvfp4Csf)
                                               ? (rows + ((rows * cols) / 2))
                                               : (rows + ((rows * cols) / 8));
      if (tensors[i].extent.bytes != expected_fixed) {
        return Refuse(Rule::kQuantization,
                      "a CSF scale tensor extent disagrees with its compressed size");
      }
      tensors[i].csf = CsfScaleInfo{.codec = codec, .exceptions_tensor_index = exc_index};
      tensors[i].dims = {rows, cols};
      tensors[i].dtype = (codec == CsfCodec::kNvfp4Csf) ? "F8_E4M3" : "F8_E8M0";
    }
    Pair pair{.weight = *weight,
              .scale = i,
              .tensor_scale = q.scheme == QuantScheme::kFp8Scaled
                                  ? std::nullopt
                                  : find(module + ".weight_scale_2"),
              .block_rows = q.block_rows,
              .block_cols = q.block_cols,
              .fp8_inputs =
                  *scheme == QuantScheme::kFp8Tensor
                      ? find(module + (q.method == "mistral_fp8" ? ".qscale_act" : ".input_scale"))
                            .has_value()
                      : q.fp8_dynamic_inputs,
              .ue8m0_scales = q.ue8m0_scales,
              .fp4_experts = q.fp4_experts};
    if (!pair.tensor_scale && *scheme == QuantScheme::kNvfp4) {
      pair.tensor_scale = inherited(module);
    }
    auto f = Describe(*scheme, pair, tensors);
    if (!f) {
      return std::unexpected(f.error());
    }
    const auto set = [&](std::size_t t, PartRole role) {
      tensors[t].format = *f;
      tensors[t].part = role;
      tensors[t].experts = false;
      described[t] = true;
    };
    set(*weight, PartRole::kCodes);
    set(i, PartRole::kBlockScales);
    // HF block FP8's and per-tensor FP8's narrower scales, widened exactly to F32
    // at import (never a bulk weight).
    if ((*scheme == QuantScheme::kFp8Scaled || *scheme == QuantScheme::kFp8Tensor) &&
        tensors[i].dtype == "BF16")
      tensors[i].scalar_storage = Encoding::kBF16;
    if ((*scheme == QuantScheme::kFp8Scaled || *scheme == QuantScheme::kFp8Tensor) &&
        tensors[i].dtype == "F16")
      tensors[i].scalar_storage = Encoding::kF16;
    if (*scheme == QuantScheme::kFp8Scaled && tensors[i].dtype == "F8_E8M0")
      tensors[i].scalar_storage = Encoding::kE8M0;
    // One scalar scale is the 1 x 1 grid of the matrix's single block: the same
    // four bytes, described with the grid's two dimensions.
    if (*scheme == QuantScheme::kFp8Tensor) tensors[i].dims = {1, 1};
    // Per-row F32 scale [N] is the [N, 1] grid of 1 x K blocks.
    if (*scheme == QuantScheme::kFp8Row) tensors[i].dims = {tensors[*weight].dims[0], 1};
    if (pair.tensor_scale) {
      const std::size_t s2 = *pair.tensor_scale;
      if (described[s2] && tensors[s2].format != *f) {
        return RefuseTensor(Rule::kQuantization,
                            "a shared tensor scale whose weights' formats differ", tensors[s2], s2);
      }
      set(s2, PartRole::kTensorScale);
      if (tensors[s2].dtype == "BF16") tensors[s2].scalar_storage = Encoding::kBF16;
      if (tensors[s2].dtype == "F16") tensors[s2].scalar_storage = Encoding::kF16;
    }
  }
  // ModelOpt MIXED_PRECISION GGML-packed weights (Q8_0, IQ2_XXS): single U8
  // tensor [N, K / block_elements, block_bytes] with no scale companions.
  for (const auto& [module, scheme] : q.layers) {
    if (scheme != QuantScheme::kGgmlQ8_0 && scheme != QuantScheme::kGgmlIQ2_XXS) continue;
    const auto wi = find(module + ".weight");
    if (!wi) continue;
    Tensor& w = tensors[*wi];
    if (described[*wi]) {
      return RefuseTensor(Rule::kQuantization,
                          "a GGML-packed weight already described by another scheme", w, *wi);
    }
    const Encoding enc = scheme == QuantScheme::kGgmlQ8_0 ? Encoding::kQ8_0 : Encoding::kIQ2_XXS;
    const auto info = format::Info(enc);
    if (w.dtype != "U8" || w.dims.size() != 3 || w.dims[0] == 0 || w.dims[1] == 0 ||
        w.dims[2] != info.block_bytes) {
      return RefuseTensor(Rule::kQuantization,
                          "a GGML-packed safetensors weight does not match U8 [N, blocks, "
                          "block_bytes]",
                          w, *wi);
    }
    const std::uint64_t rows = w.dims[0];
    std::uint64_t cols = 0;
    if (__builtin_mul_overflow(w.dims[1], std::uint64_t{info.block_elements}, &cols)) {
      return RefuseTensor(Rule::kBounds, "a GGML-packed safetensors weight width overflows", w,
                          *wi);
    }
    const format::TensorFormat f{
        .encoding = enc,
        .layout = format::Layout::kGgmlBlocks,
        .shape = {.ne = {cols, rows, 1, 1}, .rank = 2},
    };
    const auto parts = format::PartsOf(f);
    const auto data_part = parts ? parts->Find(PartRole::kData) : std::nullopt;
    if (!data_part || data_part->bytes != w.extent.bytes) {
      return RefuseTensor(Rule::kQuantization,
                          "a GGML-packed safetensors weight extent disagrees with its format size",
                          w, *wi);
    }
    w.format = f;
    w.part = PartRole::kData;
    w.experts = false;
    described[*wi] = true;
  }

  return apply_shared_fp8_scalar_shards(described);
}

}  // namespace llmp::import
