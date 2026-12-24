// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/readers/safetensors.h"

#include <sys/types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/schema.h"
#include "base/json.h"
#include "base/sha256.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/checkpoint.h"
#include "import/engram_token_map.h"
#include "import/error.h"
#include "import/external_engram.h"
#include "import/files.h"
#include "import/reader.h"
#include "import/readers/hf_quant.h"
#include "import/readers/mlx.h"
#include "import/readers/pytorch_zip.h"
#include "import/sampling_defaults.h"

namespace llmp::import {
namespace {

namespace json = base::json;
using format::Encoding;

constexpr std::string_view kConfigName = "config.json";
constexpr std::string_view kParamsName = "params.json";
constexpr std::string_view kHfQuantName = "hf_quant_config.json";
constexpr std::string_view kQatSpecName = "qat_quantization_spec.json";
// The weights' base names: HF layouts (transformers/diffusers) and Mistral's
// consolidated layout.
constexpr std::array<std::string_view, 2> kHfWeightBases = {"model", "diffusion_pytorch_model"};
constexpr std::array<std::string_view, 1> kConsolidatedWeightBases = {"consolidated"};
constexpr std::array<std::string_view, 3> kWeightBases = {"model", "diffusion_pytorch_model",
                                                          "consolidated"};
constexpr std::string_view kShardSuffix = ".safetensors";
constexpr std::string_view kIndexSuffix = ".safetensors.index.json";
constexpr std::size_t kMaxShardName = 255;
constexpr std::size_t kMaxVariant = 64;
// Entries listed looking for a variant's weights.
constexpr std::size_t kMaxDirectoryEntries = 4 * kMaxShards;

struct Dtype {
  std::string_view name;
  Encoding encoding;
  std::uint64_t bytes;
};

constexpr std::array<Dtype, 16> kDtypes = {{
    {"BOOL", Encoding::kBool, 1},
    {"U8", Encoding::kU8, 1},
    {"I8", Encoding::kI8, 1},
    {"F8_E5M2", Encoding::kF8E5M2, 1},
    {"F8_E4M3", Encoding::kF8E4M3, 1},
    {"F8_E8M0", Encoding::kE8M0, 1},
    {"I16", Encoding::kI16, 2},
    {"U16", Encoding::kU16, 2},
    {"F16", Encoding::kF16, 2},
    {"BF16", Encoding::kBF16, 2},
    {"I32", Encoding::kI32, 4},
    {"U32", Encoding::kU32, 4},
    {"F32", Encoding::kF32, 4},
    {"I64", Encoding::kI64, 8},
    {"U64", Encoding::kU64, 8},
    {"F64", Encoding::kF64, 8},
}};

std::unexpected<Error> Fail(Rule rule, std::string_view reason, std::uint64_t file = kNoItem,
                            ItemKind kind = ItemKind::kNone, std::uint64_t item = kNoItem) {
  return std::unexpected(
      Error{.rule = rule, .reason = reason, .file = file, .kind = kind, .item = item});
}

const Dtype* FindDtype(std::string_view name) {
  const Dtype* const found = std::ranges::find(kDtypes, name, &Dtype::name);
  return found == kDtypes.end() ? nullptr : &*found;
}

bool PlainName(std::string_view name) {
  return !name.empty() && name.size() <= kMaxShardName && name != "." && name != ".." &&
         !name.contains('/') && !name.contains('\\') && !name.contains('\0') &&
         NoControlCharacters(name);
}

bool ShardName(std::string_view name) {
  return PlainName(name) || (name.starts_with("tensors/") && PlainName(name.substr(8)));
}

bool TensorName(std::string_view name) {
  return !name.empty() && name.size() <= kMaxNameBytes && NoControlCharacters(name);
}

std::optional<std::uint64_t> NonNegative(json::Value v) {
  if (!v.is_number() || !v.is_integer()) {
    return std::nullopt;
  }
  const auto i = v.int64();
  if (!i || *i < 0) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(*i);
}

// ------------------------------------------------------------- config.json

std::expected<void, Error> Insert(std::string key, MetaValue value,
                                  std::map<std::string, MetaValue, std::less<>>& out) {
  if (key.size() > kMaxKeyBytes) {
    return Fail(Rule::kBounds, "a config.json key longer than the reader's cap");
  }
  if (out.size() >= kMaxMetadata) {
    return Fail(Rule::kBounds, "more config.json values than the reader's cap");
  }
  if (!out.emplace(std::move(key), std::move(value)).second) {
    return Fail(Rule::kConfig, "config.json flattens two members to one key");
  }
  return {};
}

MetaValue ListOf(json::Value list) {
  const std::size_t n = list.size();
  bool integers = true;
  bool numbers = true;
  bool strings = true;
  bool flags = n > 0;
  for (std::size_t i = 0; i < n; ++i) {
    const json::Value v = list.at(i);
    integers = integers && v.is_number() && v.is_integer() && v.int64().has_value();
    numbers = numbers && v.is_number() && v.float64() && std::isfinite(*v.float64());
    strings = strings && v.is_string();
    flags = flags && (v.kind() == json::Kind::kTrue || v.kind() == json::Kind::kFalse);
  }
  // A list of flags as integers 0 and 1 (as a GGUF bool array reads).
  if (flags) {
    std::vector<std::int64_t> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back(list.at(i).boolean() ? 1 : 0);
    return out;
  }
  if (integers) {
    std::vector<std::int64_t> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      out.push_back(list.at(i).int64().value_or(0));  // every one an integer (above)
    }
    return out;
  }
  if (numbers) {
    std::vector<double> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      out.push_back(list.at(i).float64().value_or(0.0));  // every one finite (above)
    }
    return out;
  }
  if (strings) {
    std::vector<std::string> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      out.emplace_back(list.at(i).string());
    }
    return out;
  }
  return {};
}

// `v` flattened under `key` (the root, with `skip`'s members left out,
// when `at_root`). A member named "" is refused: it has no dotted key. A
// member whose name holds a '.' is left out with everything beneath it:
// its dotted key could not be told from a nested member's (transformers
// reads it only under its literal name, never as a nested value, as in
// the `base_model_ep_plan` patterns some configs carry).
std::expected<void, Error> Flatten(json::Value v, const std::string& key, bool at_root,
                                   std::span<const std::string_view> skip,
                                   std::map<std::string, MetaValue, std::less<>>& out) {
  switch (v.kind()) {
    case json::Kind::kObject:
      for (std::size_t i = 0; i < v.size(); ++i) {
        const std::string_view name = v.key(i);
        if (at_root && std::ranges::contains(skip, name)) {
          continue;
        }
        if (name.empty()) {
          return Fail(Rule::kConfig, "a configuration member with an empty name");
        }
        if (name.contains('.')) {
          continue;
        }
        std::string member = at_root ? std::string(name) : key + "." + std::string(name);
        if (member.size() > kMaxKeyBytes) {
          return Fail(Rule::kBounds, "a config.json key longer than the reader's cap");
        }
        if (auto ok = Flatten(v.member(i), member, false, skip, out); !ok) {
          return ok;
        }
      }
      return {};
    case json::Kind::kArray:
      // A non-empty array of JSON objects (such as per-layer block_configs):
      // project each uniform scalar field across the array into a per-layer
      // list `<key>.<field>` (absent entries filled with 0 / 0.0 / "").
      if (v.size() > 0) {
        bool all_objects = true;
        for (std::size_t i = 0; i < v.size(); ++i) {
          if (!v.at(i).is_object()) {
            all_objects = false;
            break;
          }
        }
        if (all_objects) {
          constexpr std::size_t kMaxObjectArrayEntries = 4096;
          constexpr std::size_t kMaxObjectArrayFields = 64;
          if (v.size() > kMaxObjectArrayEntries) {
            return Fail(Rule::kBounds, "a config.json object array exceeds the reader's cap");
          }
          std::set<std::string_view> fields;
          for (std::size_t i = 0; i < v.size(); ++i) {
            const json::Value obj = v.at(i);
            for (std::size_t m = 0; m < obj.size(); ++m) {
              const std::string_view fname = obj.key(m);
              if (fname.empty()) {
                return Fail(Rule::kConfig, "a configuration member with an empty name");
              }
              if (fname.contains('.')) continue;
              fields.insert(fname);
              if (fields.size() > kMaxObjectArrayFields) {
                return Fail(Rule::kBounds,
                            "a config.json object array has more fields than the reader's cap");
              }
            }
          }
          for (const std::string_view fname : fields) {
            bool integers = true;
            bool numbers = true;
            bool strings = true;
            bool flags = true;
            bool any_present = false;
            for (std::size_t i = 0; i < v.size(); ++i) {
              const auto fv = v.at(i).find(fname);
              if (!fv || fv->is_null()) continue;
              any_present = true;
              integers = integers && fv->is_number() && fv->is_integer() && fv->int64().has_value();
              numbers =
                  numbers && fv->is_number() && fv->float64() && std::isfinite(*fv->float64());
              strings = strings && fv->is_string();
              flags =
                  flags && (fv->kind() == json::Kind::kTrue || fv->kind() == json::Kind::kFalse);
            }
            if (!any_present) continue;
            if (!flags && !integers && !numbers && !strings) {
              return Fail(Rule::kConfig,
                          "a config.json object array field is not a uniform scalar type");
            }
            const std::string field_key = key + "." + std::string(fname);
            if (field_key.size() > kMaxKeyBytes) {
              return Fail(Rule::kBounds, "a config.json key longer than the reader's cap");
            }
            if (flags) {
              std::vector<std::int64_t> col(v.size(), 0);
              for (std::size_t i = 0; i < v.size(); ++i) {
                if (const auto fv = v.at(i).find(fname); fv && fv->is_bool()) {
                  col[i] = fv->boolean() ? 1 : 0;
                }
              }
              if (auto ok = Insert(field_key, std::move(col), out); !ok) return ok;
            } else if (integers) {
              std::vector<std::int64_t> col(v.size(), 0);
              for (std::size_t i = 0; i < v.size(); ++i) {
                if (const auto fv = v.at(i).find(fname); fv && fv->int64()) {
                  col[i] = *fv->int64();
                }
              }
              if (auto ok = Insert(field_key, std::move(col), out); !ok) return ok;
            } else if (numbers) {
              std::vector<double> col(v.size(), 0.0);
              for (std::size_t i = 0; i < v.size(); ++i) {
                if (const auto fv = v.at(i).find(fname); fv && fv->float64()) {
                  col[i] = *fv->float64();
                }
              }
              if (auto ok = Insert(field_key, std::move(col), out); !ok) return ok;
            } else if (strings) {
              std::vector<std::string> col(v.size());
              for (std::size_t i = 0; i < v.size(); ++i) {
                if (const auto fv = v.at(i).find(fname); fv && fv->is_string()) {
                  col[i] = std::string(fv->string());
                }
              }
              if (auto ok = Insert(field_key, std::move(col), out); !ok) return ok;
            }
          }
          return {};
        }
      }
      if (v.size() <= 16) {
        for (std::size_t i = 0; i < v.size(); ++i) {
          const json::Value elem = v.at(i);
          std::optional<MetaValue> elem_val;
          if (elem.is_integer()) {
            if (const auto iv = elem.int64()) {
              elem_val = *iv;
            }
          } else if (elem.is_number()) {
            if (const auto d = elem.float64(); d && std::isfinite(*d)) {
              elem_val = *d;
            }
          } else if (elem.is_string()) {
            elem_val = std::string(elem.string());
          } else if (elem.is_bool()) {
            elem_val = elem.boolean();
          }
          if (elem_val) {
            const std::string elem_key = key + "." + std::to_string(i);
            if (elem_key.size() > kMaxKeyBytes) {
              return Fail(Rule::kBounds, "a config.json key longer than the reader's cap");
            }
            if (auto ok = Insert(elem_key, std::move(*elem_val), out); !ok) {
              return ok;
            }
          }
        }
      }
      return Insert(key, ListOf(v), out);
    case json::Kind::kNumber: {
      if (v.is_integer()) {
        if (const auto i = v.int64()) {
          return Insert(key, *i, out);
        }
      }
      const auto d = v.float64();
      return Insert(key, d && std::isfinite(*d) ? MetaValue(*d) : MetaValue(), out);
    }
    case json::Kind::kString:
      return Insert(key, std::string(v.string()), out);
    case json::Kind::kTrue:
    case json::Kind::kFalse:
      return Insert(key, v.boolean(), out);
    case json::Kind::kNull:
      return Insert(key, MetaValue(nullptr), out);
  }
  return {};
}

json::Limits DocumentLimits(std::uint64_t bytes, std::size_t depth, std::size_t values) {
  return {.max_bytes = static_cast<std::size_t>(bytes),
          .max_depth = depth,
          .max_values = values,
          .max_string_bytes = static_cast<std::size_t>(bytes)};
}

// A config document (config.json, hf_quant_config.json) within its cap.
std::expected<json::Document, Error> ParseConfigDocument(std::string_view text,
                                                         std::string_view large,
                                                         std::string_view invalid) {
  if (text.size() > kMaxConfigBytes) {
    return Fail(Rule::kBounds, large);
  }
  auto doc =
      json::Parse(text, DocumentLimits(kMaxConfigBytes, kMaxConfigDepth, std::size_t{1} << 20U));
  if (!doc) {
    return Fail(Rule::kConfig, invalid, kNoItem, ItemKind::kByte, doc.error().offset);
  }
  return std::move(*doc);
}

bool ArchitectureName(json::Value v) {
  return v.is_string() && !v.string().empty() && v.string().size() <= kMaxArchitecture &&
         NoControlCharacters(v.string());
}

// The root members config.json's metadata leaves out: the quantization
// the readers describe as tensor formats.
constexpr std::array<std::string_view, 2> kQuantizationMembers = {"quantization_config",
                                                                  "quantization"};

// config.json and hf_quant_config.json parsed, and what config.json says
// of every checkpoint: its architecture and metadata.
// NOLINTBEGIN(readability-redundant-member-init)
struct Config {
  json::Document document{};
  std::optional<json::Document> hf{};
  std::string architecture{};
  std::vector<MetaEntry> metadata{};
};
// NOLINTEND(readability-redundant-member-init)

std::expected<Config, Error> ParseConfig(std::string_view text,
                                         std::optional<std::string_view> hf_text) {
  auto doc = ParseConfigDocument(text, "a config.json larger than its cap",
                                 "config.json is not valid JSON within the reader's limits");
  if (!doc) {
    return std::unexpected(doc.error());
  }
  Config c{.document = std::move(*doc)};
  const json::Value root = c.document.root();
  if (!root.is_object()) {
    return Fail(Rule::kConfig, "config.json is not an object");
  }
  // A transformers model's model_type, or a diffusers component's
  // _class_name when it has none.
  const auto model_type = root.find("model_type");
  const auto name = model_type ? model_type : root.find("_class_name");
  const auto positive_int = [&](std::string_view key) {
    const auto v = root.find(key);
    const auto n = v ? NonNegative(*v) : std::nullopt;
    return n.has_value() && *n > 0;
  };
  bool synthesize_model_type = false;
  if (name && ArchitectureName(*name)) {
    c.architecture = std::string(name->string());
  } else if (!name && root.find("diffusion_c_input_dim") &&
             root.find("use_vlm_directvlm_condition")) {
    c.architecture = "MingConditionMlp";
  } else if (!name && positive_int("dim") && positive_int("n_layers") &&
             positive_int("kv_lora_rank") && positive_int("q_lora_rank") && root.find("moe") &&
             root.find("moe")->is_object()) {
    c.architecture = "mistral4";
    synthesize_model_type = true;
  } else if (!name && positive_int("dim") && positive_int("n_layers") &&
             positive_int("kv_lora_rank") && positive_int("q_lora_rank") && root.find("moe") &&
             root.find("moe")->is_null()) {
    c.architecture = "mistral4_eagle";
    synthesize_model_type = true;
  } else if (!name && positive_int("dim") && positive_int("n_layers") &&
             root.find("hybrid_layer_pattern") && root.find("hybrid_layer_pattern")->is_string() &&
             root.find("gdp") && root.find("gdp")->is_object() && root.find("dsa") &&
             root.find("dsa")->is_object() && root.find("moe") && root.find("moe")->is_object()) {
    const auto pattern = root.find("hybrid_layer_pattern")->string();
    const auto n_layers = NonNegative(*root.find("n_layers"));
    if (!n_layers || pattern.empty() || pattern.size() != *n_layers) {
      return Fail(Rule::kConfig, "Mistral 5 hybrid_layer_pattern length disagrees with n_layers");
    }
    if (!positive_int("head_dim") || !positive_int("n_heads") || !positive_int("n_kv_heads") ||
        !positive_int("vocab_size")) {
      return Fail(Rule::kConfig, "Mistral 5 params.json lacks required positive dimensions");
    }
    if (const auto conv = root.find("layer_naming_convention");
        conv && (!conv->is_string() || conv->string() != "megatron")) {
      return Fail(Rule::kUnsupported,
                  "Mistral 5 params.json requires layer_naming_convention 'megatron'");
    }
    c.architecture = "mistral_large5";
    synthesize_model_type = true;
  } else {
    return Fail(Rule::kConfig,
                "config.json has no model_type (or _class_name) string of 1 to 200 bytes");
  }
  if (hf_text) {
    auto hf =
        ParseConfigDocument(*hf_text, "an hf_quant_config.json larger than its cap",
                            "hf_quant_config.json is not valid JSON within the reader's limits");
    if (!hf) {
      return std::unexpected(hf.error());
    }
    c.hf = std::move(*hf);
  }
  auto metadata = FlattenMetadata(root, kQuantizationMembers);
  if (!metadata) {
    return std::unexpected(metadata.error());
  }
  if (synthesize_model_type) {
    metadata->push_back({.key = "model_type", .value = c.architecture});
    std::ranges::sort(*metadata, {}, &MetaEntry::key);
  }
  c.metadata = std::move(*metadata);
  return c;
}

// ------------------------------------------------------------- shards

// What a shard's `__metadata__.format` says wrote it: nothing, MLX
// ("mlx"), or another library ("pt", "tf", ...).
enum class ShardFormat : std::uint8_t { kNone, kMlx, kOther };

// The tensors of one shard's header (`header`, which follows its 8-byte
// length), whose data section starts at `data` in a file of `size` bytes,
// and the format its metadata names.
std::expected<std::vector<Tensor>, Error> ParseHeader(std::string_view header, std::uint64_t data,
                                                      std::uint64_t size, std::uint32_t file,
                                                      ShardFormat& format,
                                                      std::vector<SkippedTensor>& skipped) {
  format = ShardFormat::kNone;
  // Depth 4: an entry's members may hold one more level, which is ignored.
  const auto doc = json::Parse(header, DocumentLimits(header.size(), 4, std::size_t{1} << 23U));
  if (!doc) {
    return Fail(Rule::kContainer, "a safetensors header that is not valid JSON within the limits",
                file, ItemKind::kByte, doc.error().offset + 8);
  }
  const json::Value root = doc->root();
  if (!root.is_object()) {
    return Fail(Rule::kContainer, "a safetensors header that is not an object", file);
  }
  if (root.size() > kMaxTensors + 1) {
    return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
  }
  struct Entry {
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
    std::size_t member = 0;
  };
  std::vector<Entry> entries;
  std::vector<Tensor> tensors;
  std::set<std::string_view> seen_names;
  entries.reserve(root.size());
  tensors.reserve(root.size());
  for (std::size_t i = 0; i < root.size(); ++i) {
    const std::string_view name = root.key(i);
    const json::Value v = root.member(i);
    const auto refuse = [&](Rule rule, std::string_view reason) {
      return Fail(rule, reason, file, ItemKind::kTensor, i);
    };
    if (!seen_names.insert(name).second) {
      return refuse(Rule::kContainer, "duplicate tensor name in safetensors header");
    }
    if (name == "__metadata__") {
      // Free text, but for the writer's `format`: MLX's arrays keep their
      // own axis order (readers/mlx.h).
      const auto f = v.is_object() ? v.find("format") : std::nullopt;
      if (f && f->is_string()) {
        format = f->string() == "mlx" ? ShardFormat::kMlx : ShardFormat::kOther;
      }
      continue;
    }
    if (skipped.size() + tensors.size() == kMaxTensors)
      return refuse(Rule::kBounds, "more tensors than the reader's cap");
    if (!TensorName(name)) {
      return refuse(Rule::kContainer, "a tensor name empty, too long or with control characters");
    }
    const auto dtype_v = v.is_object() ? v.find("dtype") : std::nullopt;
    const auto shape_v = v.is_object() ? v.find("shape") : std::nullopt;
    const auto offsets_v = v.is_object() ? v.find("data_offsets") : std::nullopt;
    if (!dtype_v || !shape_v || !offsets_v || !dtype_v->is_string() || !shape_v->is_array() ||
        !offsets_v->is_array() || offsets_v->size() != 2) {
      return refuse(Rule::kContainer,
                    "a tensor entry without a dtype, a shape and two data offsets");
    }
    const Dtype* dtype = FindDtype(dtype_v->string());
    if (dtype == nullptr) {
      return refuse(Rule::kUnsupported, "a dtype the reader does not know");
    }
    if (shape_v->size() > kMaxRank) {
      return refuse(Rule::kBounds, "a tensor of more dimensions than the reader's cap");
    }
    Tensor t{.name = std::string(name), .dtype = dtype->name};
    std::uint64_t elements = 1;
    for (std::size_t d = 0; d < shape_v->size(); ++d) {
      const auto n = NonNegative(shape_v->at(d));
      if (!n) {
        return refuse(Rule::kContainer, "a dimension that is not a non-negative integer");
      }
      if (__builtin_mul_overflow(elements, *n, &elements)) {
        return refuse(Rule::kBounds, "a tensor beyond 64-bit sizes");
      }
      t.dims.push_back(*n);
    }
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(elements, dtype->bytes, &bytes)) {
      return refuse(Rule::kBounds, "a tensor beyond 64-bit sizes");
    }
    const auto begin = NonNegative(offsets_v->at(0));
    const auto end = NonNegative(offsets_v->at(1));
    if (!begin || !end || *end < *begin || *end - *begin != bytes) {
      return refuse(Rule::kContainer, "data offsets that do not span the tensor's bytes");
    }
    if (elements == 0) {
      if (*end > size - data) return refuse(Rule::kContainer, "empty tensor offset past file");
      skipped.push_back({.name = std::string(name),
                         .file = file,
                         .reason = "zero-element tensor",
                         .dims = std::move(t.dims)});
      continue;
    }
    // GGML's order, dimensions past the fourth folded into ne[3].
    format::TensorFormat& f = t.format;
    f.encoding = dtype->encoding;
    f.layout = format::Layout::kDense;
    const std::size_t rank = t.dims.size();
    f.shape.rank = static_cast<std::uint8_t>(std::min(rank, format::kMaxDims));
    for (std::size_t d = 0; d < rank; ++d) {
      std::uint64_t& ne = f.shape.ne.at(std::min(d, format::kMaxDims - 1));
      const std::uint64_t dim = t.dims[rank - 1 - d];
      ne = d < format::kMaxDims ? dim : ne * dim;  // the product was checked
    }
    const auto parts = format::PartsOf(f);
    if (!parts || (*parts)[0].bytes != bytes) {
      return refuse(Rule::kContainer, "a tensor the size rule does not size as its dtype");
    }
    t.experts = rank == 3 && HasComponent(t.name, "experts");
    entries.push_back({.begin = *begin, .end = *end, .member = tensors.size()});
    tensors.push_back(std::move(t));
  }
  std::ranges::stable_sort(entries, {}, &Entry::begin);
  // Every tensor inside the data section and none overlapping another
  // (safetensors' own reader also wants them to tile it with no gap and no
  // byte left over; gaps and trailing bytes leave every tensor described).
  const std::uint64_t section = size - data;
  std::uint64_t previous = 0;
  std::vector<Tensor> ordered;
  ordered.reserve(tensors.size());
  for (const Entry& e : entries) {
    if (e.end > section) {
      return Fail(Rule::kContainer, "a tensor's data past the end of its file", file,
                  ItemKind::kTensor, e.member);
    }
    if (e.begin < previous) {
      return Fail(Rule::kContainer, "two tensors' data overlap", file, ItemKind::kTensor, e.member);
    }
    previous = e.end;
    Tensor& t = tensors[e.member];
    t.extent = {.file = file, .offset = data + e.begin, .bytes = e.end - e.begin};
    ordered.push_back(std::move(t));
  }
  return ordered;
}

std::uint64_t HeaderLength(std::span<const std::byte, 8> length) {
  std::uint64_t n = 0;
  for (std::size_t i = 0; i < length.size(); ++i) {
    n |= static_cast<std::uint64_t>(std::to_integer<std::uint8_t>(length[i])) << (8U * i);
  }
  return n;
}

// One shard's tensors from its open file, and its format.
std::expected<std::vector<Tensor>, Error> ReadShard(OpenFile& f, std::uint32_t file,
                                                    ShardFormat& format,
                                                    std::vector<SkippedTensor>& skipped) {
  std::array<std::byte, 8> length{};
  if (f.bytes < length.size()) {
    return Fail(Rule::kContainer, "a safetensors file shorter than its header length", file);
  }
  if (auto ok = ReadExactly(f.fd.get(), 0, length, file); !ok) {
    return std::unexpected(ok.error());
  }
  const std::uint64_t n = HeaderLength(length);
  if (n > kMaxHeaderBytes) {
    return Fail(Rule::kBounds, "a safetensors header beyond its cap", file);
  }
  if (n > f.bytes - 8) {
    return Fail(Rule::kContainer, "a safetensors header past the end of its file", file);
  }
  std::string header(static_cast<std::size_t>(n), '\0');
  if (auto ok = ReadExactly(f.fd.get(), 8, std::as_writable_bytes(std::span(header)), file); !ok) {
    return std::unexpected(ok.error());
  }
  f.parsed = {8 + n, base::Sha256().Update(length).Update(header).Finish()};
  return ParseHeader(header, 8 + n, f.bytes, file, format, skipped);
}

// The index's weight map: tensor name to shard name.
std::expected<std::map<std::string, std::string, std::less<>>, Error> ParseIndex(
    std::string_view text) {
  const auto doc = json::Parse(text, DocumentLimits(kMaxIndexBytes, 8, std::size_t{1} << 22U));
  if (!doc) {
    return Fail(Rule::kConfig, "the shard index is not valid JSON within the reader's limits",
                kNoItem, ItemKind::kByte, doc.error().offset);
  }
  const json::Value root = doc->root();
  // Other members (`metadata`, a writer's own) describe nothing read here.
  const auto map = root.is_object() ? root.find("weight_map") : std::nullopt;
  if (!map || !map->is_object()) {
    return Fail(Rule::kConfig, "the shard index has no weight_map object");
  }
  if (map->size() > kMaxTensors) {
    return Fail(Rule::kBounds, "more tensors than the reader's cap");
  }
  std::map<std::string, std::string, std::less<>> out;
  for (std::size_t i = 0; i < map->size(); ++i) {
    const json::Value shard = map->member(i);
    if (!TensorName(map->key(i)) || !shard.is_string() || !ShardName(shard.string()) ||
        !shard.string().ends_with(kShardSuffix)) {
      return Fail(Rule::kConfig, "a shard index entry that is not a tensor and a shard file name",
                  kNoItem, ItemKind::kKey, i);
    }
    if (!out.emplace(std::string(map->key(i)), std::string(shard.string())).second) {
      return Fail(Rule::kConfig, "duplicate tensor name in shard index", kNoItem, ItemKind::kKey,
                  i);
    }
  }
  return out;
}

// The weights' files beneath a directory under one base name and variant:
// its index, its single file, either or both, by name.
// NOLINTBEGIN(readability-redundant-member-init)
struct Weights {
  std::string index_name{};
  std::string single_name{};
  std::optional<OpenFile> index{};
  std::optional<OpenFile> single{};
};
// NOLINTEND(readability-redundant-member-init)

// A variant's name (diffusers' and transformers' `variant`: "fp16", "bf16",
// "non_ema"): letters, digits and '_', which a sharded file's
// "-00001-of-00002" never is.
bool VariantName(std::string_view v) {
  return !v.empty() && v.size() <= kMaxVariant && std::ranges::all_of(v, [](char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
  });
}

// The variant `name` holds weights of under `base`: <base>.<v>.safetensors
// or <base>.safetensors.index.<v>.json (both libraries' `_add_variant`,
// the variant before the last extension), or none.
std::optional<std::string_view> VariantOf(std::string_view name, std::string_view base) {
  if (!name.starts_with(base) || !name.substr(base.size()).starts_with('.')) {
    return std::nullopt;
  }
  name.remove_prefix(base.size() + 1);
  constexpr std::string_view kIndexStem = "safetensors.index.";
  constexpr std::string_view kJson = ".json";
  std::string_view v;
  if (name.size() > kIndexStem.size() + kJson.size() && name.starts_with(kIndexStem) &&
      name.ends_with(kJson)) {
    v = name.substr(kIndexStem.size(), name.size() - kIndexStem.size() - kJson.size());
  } else if (name.size() > kShardSuffix.size() && name.ends_with(kShardSuffix)) {
    v = name.substr(0, name.size() - kShardSuffix.size());
  } else {
    return std::nullopt;
  }
  return VariantName(v) ? std::optional(v) : std::nullopt;
}

// The files of `base` under `variant` (none: the default names), opened
// when present.
std::expected<Weights, Error> OpenWeights(const std::filesystem::path& root, std::string_view base,
                                          std::string_view variant) {
  Weights w;
  if (variant.empty()) {
    w.index_name = std::string(base) + std::string(kIndexSuffix);
    w.single_name = std::string(base) + std::string(kShardSuffix);
  } else {
    w.index_name = std::format("{}.safetensors.index.{}.json", base, variant);
    w.single_name = std::format("{}.{}{}", base, variant, kShardSuffix);
  }
  auto index = OpenCheckpointFileIfPresent(root / w.index_name, kNoItem);
  if (!index) {
    return std::unexpected(index.error());
  }
  auto single = OpenCheckpointFileIfPresent(root / w.single_name, 0);
  if (!single) {
    return std::unexpected(single.error());
  }
  w.index = std::move(*index);
  w.single = std::move(*single);
  return w;
}

// The weights a directory holds: under the default names of one base, or,
// with none, under the one variant of one base it holds (as a library
// loading it without a variant would, or could only, read). When config.json
// was selected (`!used_params`), prefer HF weight bases over a sibling
// Mistral `consolidated` layout; when params.json was selected (`used_params`),
// prefer `consolidated` over HF bases. Weights under several bases within the
// preferred layout, or several variants and no default, are ambiguous.
std::expected<Weights, Error> FindWeights(const std::filesystem::path& root, bool used_params) {
  const auto find_default =
      [&](std::span<const std::string_view> bases) -> std::expected<std::optional<Weights>, Error> {
    std::optional<Weights> found;
    for (const std::string_view base : bases) {
      auto w = OpenWeights(root, base, {});
      if (!w) {
        return std::unexpected(w.error());
      }
      if (!w->index && !w->single) {
        continue;
      }
      if (found) {
        return Fail(Rule::kShards, "weights under several base names");
      }
      found = std::move(*w);
    }
    return found;
  };
  const std::span<const std::string_view> primary =
      used_params ? std::span<const std::string_view>(kConsolidatedWeightBases)
                  : std::span<const std::string_view>(kHfWeightBases);
  const std::span<const std::string_view> fallback =
      used_params ? std::span<const std::string_view>(kHfWeightBases)
                  : std::span<const std::string_view>(kConsolidatedWeightBases);
  if (auto found = find_default(primary); !found) {
    return std::unexpected(found.error());
  } else if (*found) {
    return std::move(**found);
  }
  if (auto found = find_default(fallback); !found) {
    return std::unexpected(found.error());
  } else if (*found) {
    return std::move(**found);
  }
  std::error_code error;
  std::filesystem::directory_iterator it(root, error);
  if (error) {
    return Fail(Rule::kIo, "cannot list a checkpoint's directory");
  }
  std::set<std::pair<std::string_view, std::string>> variants;  // base, variant
  std::size_t entries = 0;
  while (it != std::filesystem::directory_iterator()) {
    if (++entries > kMaxDirectoryEntries) {
      return Fail(Rule::kBounds, "a checkpoint directory of more entries than the reader's cap");
    }
    const std::string name = it->path().filename().string();
    for (const std::string_view base : kWeightBases) {
      if (const auto v = VariantOf(name, base)) {
        variants.emplace(base, std::string(*v));
      }
    }
    it.increment(error);
    if (error) {
      return Fail(Rule::kIo, "cannot list a checkpoint's directory");
    }
  }
  const auto has_primary = std::ranges::any_of(variants, [&](const auto& item) {
    return std::ranges::find(primary, item.first) != primary.end();
  });
  if (has_primary) {
    std::erase_if(variants, [&](const auto& item) {
      return std::ranges::find(primary, item.first) == primary.end();
    });
  }
  if (variants.empty()) {
    return Fail(Rule::kFileType, "no model.safetensors and no shard index");
  }
  if (variants.size() > 1) {
    return Fail(Rule::kShards, "weights under several variants and no default, or both bases");
  }
  return OpenWeights(root, variants.begin()->first, variants.begin()->second);
}

}  // namespace

bool HasComponent(std::string_view name, std::string_view component) {
  std::size_t start = 0;
  while (true) {
    const std::size_t dot = name.find('.', start);
    if (name.substr(start, dot == std::string_view::npos ? dot : dot - start) == component) {
      return true;
    }
    if (dot == std::string_view::npos) {
      return false;
    }
    start = dot + 1;
  }
}

std::expected<std::vector<MetaEntry>, Error> FlattenMetadata(
    json::Value root, std::span<const std::string_view> skip) {
  if (!root.is_object()) {
    return Fail(Rule::kConfig, "a configuration document that is not an object");
  }
  std::map<std::string, MetaValue, std::less<>> flat;
  if (auto ok = Flatten(root, {}, true, skip, flat); !ok) {
    return std::unexpected(ok.error());
  }
  std::vector<MetaEntry> out;
  out.reserve(flat.size());
  for (auto& [key, value] : flat) {
    out.push_back({.key = key, .value = std::move(value)});
  }
  return out;
}

// Merge flattened keys from a kept auxiliary JSON config document (e.g.
// preprocessor_config.json) under `<prefix>.<key>` without overwriting keys
// already present in config.json.
void MergeAuxiliaryConfig(std::string_view prefix, std::string_view text,
                          std::vector<MetaEntry>& metadata) {
  if (text.size() > kMaxConfigBytes) return;
  auto doc = ParseConfigDocument(text, {}, {});
  if (!doc || !doc->root().is_object()) return;
  std::map<std::string, MetaValue, std::less<>> flat;
  if (!Flatten(doc->root(), std::string(prefix), /*at_root=*/false, {}, flat)) return;
  if (flat.empty()) return;
  std::map<std::string, MetaValue, std::less<>> merged;
  for (auto& entry : metadata) merged.emplace(std::move(entry.key), std::move(entry.value));
  for (auto& [key, value] : flat) {
    if (merged.size() >= kMaxMetadata) break;
    merged.try_emplace(std::move(key), std::move(value));
  }
  metadata.clear();
  metadata.reserve(merged.size());
  for (auto& [key, value] : merged) {
    metadata.push_back({.key = key, .value = std::move(value)});
  }
}

std::expected<void, Error> CollectHfAuxiliaryDocuments(const std::filesystem::path& root,
                                                       std::vector<SourceFile>& sources,
                                                       std::vector<SkippedFile>& skipped_files,
                                                       std::vector<MetaEntry>& metadata) {
  const auto keep_doc = [&](std::string_view name, const OpenFile& f,
                            std::uint64_t limit) -> std::expected<std::string, Error> {
    auto text = ReadDocument(f, limit, kNoItem);
    if (!text) return std::unexpected(text.error());
    sources.push_back({.name = std::string(name),
                       .path = f.path,
                       .bytes = f.bytes,
                       .device = f.device,
                       .inode = f.inode,
                       .parsed = {f.bytes, base::Sha256().Update(*text).Finish()}});
    return std::move(*text);
  };
  std::error_code compat_error;
  const auto compat_dir = root / "tokenizer-compat";
  const auto compat_status = std::filesystem::status(compat_dir, compat_error);
  if (compat_error && compat_error != std::errc::no_such_file_or_directory)
    return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer-compat");
  const bool has_compat = !compat_error && std::filesystem::is_directory(compat_status) &&
                          ResolvesInside(root, compat_dir);
  std::error_code fast_error;
  bool fast_tokenizer = std::filesystem::exists(root / "tokenizer.json", fast_error);
  if (fast_error) return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer.json");
  if (fast_tokenizer) fast_tokenizer = ResolvesInside(root, root / "tokenizer.json");
  if (!fast_tokenizer && has_compat) {
    fast_tokenizer = std::filesystem::exists(compat_dir / "tokenizer.json", fast_error);
    if (fast_error)
      return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer-compat/tokenizer.json");
    if (fast_tokenizer) fast_tokenizer = ResolvesInside(root, compat_dir / "tokenizer.json");
  }
  std::set<std::string_view> kept_names;
  for (const auto* const name :
       {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "generation_config.json", "chat_template.jinja", "chat_template.json", "tokenizer.model",
        "decision.json", "decision_template.jinja", "preprocessor_config.json",
        "processor_config.json", "image_processor_config.json", "video_preprocessor_config.json",
        "feature_extractor_config.json", "vocab.json", "merges.txt", "tiktoken.model"}) {
    const auto path = root / name;
    if ((std::string_view(name) == "vocab.json" || std::string_view(name) == "merges.txt" ||
         std::string_view(name) == "tiktoken.model") &&
        fast_tokenizer)
      continue;
    auto file = OpenCheckpointFileIfPresent(path, kNoItem);
    if (!file) return std::unexpected(file.error());
    if (!*file) continue;
    if (!ResolvesInside(root, path)) {
      skipped_files.push_back({name, "kept document resolves outside the checkpoint tree"});
      continue;
    }
    auto text = keep_doc(name, **file, artifact::kMaxMetadataBytes);
    if (!text) return std::unexpected(text.error());
    if (std::string_view(name) == "preprocessor_config.json") {
      MergeAuxiliaryConfig("preprocessor_config", *text, metadata);
    }
    kept_names.insert(name);
  }
  if (has_compat) {
    for (const auto* const name :
         {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
          "chat_template.jinja", "chat_template.json"}) {
      if (kept_names.contains(name)) continue;
      const auto path = compat_dir / name;
      auto file = OpenCheckpointFileIfPresent(path, kNoItem);
      if (!file) return std::unexpected(file.error());
      if (!*file) continue;
      if (!ResolvesInside(root, path)) {
        skipped_files.push_back({std::string("tokenizer-compat/") + name,
                                 "kept document resolves outside the checkpoint tree"});
        continue;
      }
      auto text = keep_doc(name, **file, artifact::kMaxMetadataBytes);
      if (!text) return std::unexpected(text.error());
    }
  }
  return {};
}

std::optional<json::Document> PeekConfig(const std::filesystem::path& directory) {
  auto f = OpenCheckpointFileIfPresent(directory / kConfigName, kNoItem);
  if (!f || !f->has_value()) {
    return std::nullopt;
  }
  auto text = ReadDocument(**f, kMaxConfigBytes, kNoItem);
  if (!text) {
    return std::nullopt;
  }
  auto doc = ParseConfigDocument(*text, {}, {});
  if (!doc || !doc->root().is_object()) {
    return std::nullopt;
  }
  return std::move(*doc);
}

std::expected<HfDirectory, Error> ReadHfDirectory(const std::filesystem::path& directory) {
  return ReadHfDirectory(directory, ReadOptions{});
}

std::expected<HfDirectory, Error> ReadHfDirectory(const std::filesystem::path& directory,
                                                  const ReadOptions& options) {
  auto root = CheckpointDirectory(directory);
  if (!root) {
    return std::unexpected(root.error());
  }
  std::vector<SourceFile> sources;
  // A document beside the shards, when present; it follows them in the
  // checkpoint's file order. Each file is open only while it is read.
  const auto keep = [&](std::string_view name, const OpenFile& opened,
                        std::uint64_t limit) -> std::expected<std::string, Error> {
    auto text = ReadDocument(opened, limit, kNoItem);
    if (!text) {
      return std::unexpected(text.error());
    }
    sources.push_back({.name = std::string(name),
                       .path = opened.path,
                       .bytes = opened.bytes,
                       .device = opened.device,
                       .inode = opened.inode,
                       .parsed = {opened.bytes, base::Sha256().Update(*text).Finish()}});
    return std::move(*text);
  };
  const auto document =
      [&](std::string_view name,
          std::uint64_t limit) -> std::expected<std::optional<std::string>, Error> {
    auto f = OpenCheckpointFileIfPresent(*root / name, kNoItem);
    if (!f) {
      return std::unexpected(f.error());
    }
    if (!f->has_value()) {
      return std::optional<std::string>();
    }
    auto text = keep(name, **f, limit);
    if (!text) {
      return std::unexpected(text.error());
    }
    return std::optional<std::string>(std::move(*text));
  };
  bool used_params = false;
  auto config_text = document(kConfigName, kMaxConfigBytes);
  if (!config_text) {
    return std::unexpected(config_text.error());
  }
  if (!config_text->has_value()) {
    config_text = document(kParamsName, kMaxConfigBytes);
    if (!config_text) {
      return std::unexpected(config_text.error());
    }
    used_params = config_text->has_value();
  }
  if (!config_text->has_value()) {
    return Fail(Rule::kConfig, "the checkpoint has no config.json");
  }
  auto hf_text = document(kHfQuantName, kMaxConfigBytes);
  if (!hf_text) {
    return std::unexpected(hf_text.error());
  }
  std::optional<std::string_view> hf;
  if (hf_text->has_value()) {
    hf = **hf_text;
  }
  auto qat_text = document(kQatSpecName, kMaxConfigBytes);
  if (!qat_text) {
    return std::unexpected(qat_text.error());
  }
  bool qat_i8_inputs = false;
  if (qat_text->has_value()) {
    auto qat_doc = ParseConfigDocument(
        **qat_text, "a qat_quantization_spec.json larger than its cap",
        "qat_quantization_spec.json is not valid JSON within the reader's limits");
    if (!qat_doc) {
      return std::unexpected(qat_doc.error());
    }
    const json::Value qroot = qat_doc->root();
    if (!qroot.is_object()) {
      return Fail(Rule::kConfig, "qat_quantization_spec.json is not an object");
    }
    if (const auto act = qroot.find("activations"); act && act->is_object()) {
      const auto fmt = act->find("format");
      const auto gran = act->find("granularity");
      const auto sym = act->find("symmetry");
      qat_i8_inputs = fmt && fmt->is_string() && fmt->string() == "int8" && gran &&
                      gran->is_string() && gran->string() == "dynamic_per_token" && sym &&
                      sym->is_string() && sym->string() == "symmetric";
    }
  }
  auto config = ParseConfig(**config_text, hf);
  if (!config) {
    return std::unexpected(config.error());
  }
  std::vector<SkippedFile> skipped_files;
  // Auxiliary documents travel with the prepared artifact, so it serves
  // without its source (owner, 2026-11-16: self-contained artifacts): the
  // tokenizer and its maps, generation defaults, chat templates, and the
  // processor configurations of multimodal and media checkpoints, kept by
  // role whatever the model. Never follow a kept-file link outside the
  // checkpoint tree (HF cache blobs count).
  bool has_generation_config = false;
  std::error_code compat_error;
  const auto compat_dir = *root / "tokenizer-compat";
  const auto compat_status = std::filesystem::status(compat_dir, compat_error);
  if (compat_error && compat_error != std::errc::no_such_file_or_directory)
    return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer-compat");
  const bool has_compat = !compat_error && std::filesystem::is_directory(compat_status) &&
                          ResolvesInside(*root, compat_dir);
  std::error_code fast_error;
  bool fast_tokenizer = std::filesystem::exists(*root / "tokenizer.json", fast_error);
  if (fast_error) return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer.json");
  if (fast_tokenizer) fast_tokenizer = ResolvesInside(*root, *root / "tokenizer.json");
  if (!fast_tokenizer && has_compat) {
    fast_tokenizer = std::filesystem::exists(compat_dir / "tokenizer.json", fast_error);
    if (fast_error)
      return Fail(Rule::kIo, "cannot stat the checkpoint's tokenizer-compat/tokenizer.json");
    if (fast_tokenizer) fast_tokenizer = ResolvesInside(*root, compat_dir / "tokenizer.json");
  }
  std::set<std::string_view> kept_names;
  std::optional<base::Sha256Digest> config_sha256;
  std::optional<base::Sha256Digest> tokenizer_sha256;
  std::optional<std::string> tokenizer_json_text;
  if (!sources.empty() && sources[0].name == kConfigName) {
    config_sha256 = sources[0].parsed.sha256;
  }
  for (const auto* const name :
       {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
        "generation_config.json", "chat_template.jinja", "chat_template.json", "tokenizer.model",
        "decision.json", "decision_template.jinja", "preprocessor_config.json",
        "processor_config.json", "image_processor_config.json", "video_preprocessor_config.json",
        "feature_extractor_config.json",
        // A slow, tiktoken or Tekken tokenizer's files, kept only where the
        // checkpoint has no tokenizer.json (runtime ReadChatAssets reads them then).
        "vocab.json", "merges.txt", "tiktoken.model", "tekken.json"}) {
    const auto path = *root / name;
    if ((std::string_view(name) == "vocab.json" || std::string_view(name) == "merges.txt" ||
         std::string_view(name) == "tiktoken.model" || std::string_view(name) == "tekken.json") &&
        fast_tokenizer)
      continue;
    auto file = OpenCheckpointFileIfPresent(path, kNoItem);
    if (!file) return std::unexpected(file.error());
    if (!*file) continue;
    if (std::string_view(name) == "generation_config.json") {
      has_generation_config = true;
    }
    if (!ResolvesInside(*root, path)) {
      skipped_files.push_back({name, "kept document resolves outside the checkpoint tree"});
      continue;
    }
    auto text = keep(name, **file, artifact::kMaxMetadataBytes);
    if (!text) return std::unexpected(text.error());
    if (std::string_view(name) == "tokenizer.json") {
      tokenizer_sha256 = sources.back().parsed.sha256;
      tokenizer_json_text = *text;
    }
    if (std::string_view(name) == "preprocessor_config.json") {
      MergeAuxiliaryConfig("preprocessor_config", *text, config->metadata);
    }
    kept_names.insert(name);
  }
  // Standard HF compatibility subfolder (e.g. Qwen4's `tokenizer-compat/`):
  // fill in any missing root tokenizer or chat template documents under their
  // standard flat metadata names so prepared artifacts serve without overrides.
  if (has_compat) {
    for (const auto* const name :
         {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
          "chat_template.jinja", "chat_template.json"}) {
      if (kept_names.contains(name)) continue;
      const auto path = compat_dir / name;
      auto file = OpenCheckpointFileIfPresent(path, kNoItem);
      if (!file) return std::unexpected(file.error());
      if (!*file) continue;
      if (!ResolvesInside(*root, path)) {
        skipped_files.push_back({std::string("tokenizer-compat/") + name,
                                 "kept document resolves outside the checkpoint tree"});
        continue;
      }
      auto text = keep(name, **file, artifact::kMaxMetadataBytes);
      if (!text) return std::unexpected(text.error());
      kept_names.insert(name);
    }
  }

  const auto is_sampling_key = [](std::string_view k) {
    constexpr std::array<std::string_view, 5> keys = {"temperature", "top_p", "top_k", "min_p",
                                                      "do_sample"};
    return std::ranges::any_of(keys, [&](std::string_view name) {
      return k == name ||
             (k.ends_with(name) && k.size() > name.size() && k[k.size() - name.size() - 1] == '.');
    });
  };
  const bool has_config_sampling = std::ranges::any_of(
      config->metadata, [&](const MetaEntry& e) { return is_sampling_key(e.key); });

  if (!has_generation_config && !has_config_sampling) {
    const auto readme_path = *root / "README.md";
    auto file = OpenCheckpointFileIfPresent(readme_path, kNoItem);
    if (!file) return std::unexpected(file.error());
    if (*file) {
      if (!ResolvesInside(*root, readme_path)) {
        skipped_files.push_back(
            {"README.md", "kept document resolves outside the checkpoint tree"});
      } else if ((*file)->bytes <= artifact::kMaxMetadataBytes) {
        auto text = ReadDocument(**file, artifact::kMaxMetadataBytes, kNoItem);
        if (!text) return std::unexpected(text.error());
        const auto card = ParseModelCardSamplingDefaults(*text);
        if (!card.empty()) {
          sources.push_back({.name = "README.md",
                             .path = readme_path,
                             .bytes = (*file)->bytes,
                             .device = (*file)->device,
                             .inode = (*file)->inode,
                             .parsed = {(*file)->bytes, base::Sha256().Update(*text).Finish()}});
        }
      }
    }
  }
  auto weights = FindWeights(*root, used_params);
  if (!weights) {
    return std::unexpected(weights.error());
  }
  const std::string& single_name = weights->single_name;
  std::optional<std::map<std::string, std::string, std::less<>>> index;
  std::vector<std::string> shards;
  if (weights->index) {
    auto text = keep(weights->index_name, *weights->index, kMaxIndexBytes);
    weights->index.reset();  // closed
    if (!text) {
      return std::unexpected(text.error());
    }
    auto parsed = ParseIndex(*text);
    if (!parsed) {
      return std::unexpected(parsed.error());
    }
    index = std::move(*parsed);
    std::set<std::string> names;
    for (const auto& [tensor, shard] : *index) {
      names.insert(shard);
    }
    if (names.size() > kMaxShards) {
      return Fail(Rule::kBounds, "more shards than the reader's cap");
    }
    shards.assign(names.begin(), names.end());
  }
  std::optional<OpenFile>& single = weights->single;
  if (single && index) {
    // The single file beside an index is one of its shards, or a stray
    // that makes the checkpoint ambiguous.
    if (!std::ranges::binary_search(shards, single_name)) {
      return Fail(Rule::kShards, "both model.safetensors and a shard index that does not name it");
    }
    single.reset();
  }
  if (single) {
    shards.push_back(single_name);
  }
  // Validate and retain packed engram-token-map.bin when shipped alongside
  // the checkpoint (e.g. DeepSeek-V4.1 TFQ-Micro).
  bool have_engram_map = false;
  std::optional<base::Sha256Digest> verified_engram_config_sha;
  {
    constexpr std::string_view kEngramMapName = "engram-token-map.bin";
    const auto map_path = *root / kEngramMapName;
    auto map_file = OpenCheckpointFileIfPresent(map_path, kNoItem);
    if (!map_file) return std::unexpected(map_file.error());
    if (*map_file) {
      if (!ResolvesInside(*root, map_path)) {
        return Fail(Rule::kEscape, "engram-token-map.bin resolves outside the checkpoint tree");
      }
      auto map_text = keep(kEngramMapName, **map_file, kMaxEngramMapBytes);
      if (!map_text) return std::unexpected(map_text.error());
      EngramMapExpectations exp{
          .packed_sha256 = std::nullopt,
          .tokenizer_sha256 = tokenizer_sha256,
          .config_sha256 = config_sha256,
          .vocab_start_for_derivation = std::nullopt,
      };
      // Enforce pinned packed SHA-256 when matching DeepSeek-V4.1-1214's config.
      if (config_sha256 && base::ToHex(*config_sha256) == kDsv41EngramConfigSha256) {
        base::Sha256Digest pinned{};
        if (auto parsed = artifact::schema::DigestFromHex(kDsv41EngramTokenMapSha256)) {
          pinned = *parsed;
          exp.packed_sha256 = pinned;
        }
      }
      const auto find_vocab_start = [](json::Value root_obj) -> std::optional<std::uint32_t> {
        if (!root_obj.is_object()) return std::nullopt;
        if (const auto v = root_obj.find("engram_vocab_size");
            v && v->int64() && *v->int64() > 0 && *v->int64() <= UINT32_MAX) {
          return static_cast<std::uint32_t>(*v->int64());
        }
        return std::nullopt;
      };
      if (auto vs = find_vocab_start(config->document.root())) {
        exp.vocab_start_for_derivation = *vs;
      } else if (const auto tc = config->document.root().find("text_config")) {
        exp.vocab_start_for_derivation = find_vocab_start(*tc);
      }
      auto parsed_map = ParseEngramTokenMap(std::as_bytes(std::span(*map_text)), exp);
      if (!parsed_map) {
        return std::unexpected(parsed_map.error());
      }
      verified_engram_config_sha = parsed_map->config_sha256;
      have_engram_map = true;
    }
  }
  // External Engram resolution for checkpoints that keep the 203 GB Engram
  // shards out-of-tree:
  //   - TFQ-Micro: `model.safetensors.index.json` references all 12 missing
  //     `*.engram.*` tensors (including ~0.293 GiB resident projections).
  //   - Mia One-DGX-Spark: `external_engram.json` references only the 4
  //     `embed.{weight,scale}` tables (Mia includes its own projections).
  std::map<std::string, std::string, std::less<>> missing_indexed_engram;
  std::set<std::string> external_index_shards;
  if (index) {
    for (const auto& [tensor_name, shard_name] : *index) {
      if (!IsEngramTensor(tensor_name)) continue;
      std::error_code sh_ec;
      const auto sh_st = std::filesystem::symlink_status(*root / shard_name, sh_ec);
      if (sh_ec && sh_ec != std::errc::no_such_file_or_directory) {
        return Fail(Rule::kIo, "cannot inspect indexed engram shard");
      }
      if (sh_st.type() == std::filesystem::file_type::not_found) {
        missing_indexed_engram.emplace(tensor_name, shard_name);
        external_index_shards.insert(shard_name);
      }
    }
    if (!external_index_shards.empty()) {
      // Ensure no shard mixes local and missing external tensors.
      for (const auto& [tensor_name, shard_name] : *index) {
        if (external_index_shards.contains(shard_name) && !IsEngramTensor(tensor_name)) {
          return Fail(Rule::kShards,
                      "a missing shard index entry is not an external engram tensor");
        }
      }
      std::erase_if(shards,
                    [&](const std::string& s) { return external_index_shards.contains(s); });
    }
  }
  std::vector<Tensor> tensors;
  std::set<std::string_view> seen;
  bool mlx = false;
  bool other = false;
  // The shards come first in the checkpoint's file order; each is open
  // only while its header is read.
  std::vector<SourceFile> shard_files;
  std::vector<SkippedTensor> skipped;
  for (std::size_t s = 0; s < shards.size(); ++s) {
    const auto file = static_cast<std::uint32_t>(s);
    // The single file was opened above; an index's shards are opened here.
    std::expected<OpenFile, Error> f = single ? std::expected<OpenFile, Error>(std::move(*single))
                                              : OpenCheckpointFile(*root / shards[s], file);
    if (!f) {
      return std::unexpected(f.error());
    }
    ShardFormat format = ShardFormat::kNone;
    const auto first_skipped = skipped.size();
    auto shard = ReadShard(*f, file, format, skipped);
    if (!shard) {
      return std::unexpected(shard.error());
    }
    mlx = mlx || format == ShardFormat::kMlx;
    other = other || format == ShardFormat::kOther;
    if (mlx && other) {
      return Fail(Rule::kShards, "shards in MLX's format and in another's", file);
    }
    if (tensors.size() + shard->size() + skipped.size() > kMaxTensors) {
      return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
    }
    for (std::size_t t = 0; t < shard->size(); ++t) {
      const std::string& name = (*shard)[t].name;
      if (index) {
        const auto found = index->find(name);
        if (found == index->end() || found->second != shards[s]) {
          return Fail(Rule::kShards, "a shard holds a tensor the index does not place in it", file,
                      ItemKind::kTensor, t);
        }
      }
    }
    for (std::size_t t = first_skipped; t < skipped.size(); ++t) {
      if (index) {
        const auto found = index->find(skipped[t].name);
        if (found == index->end() || found->second != shards[s])
          return Fail(Rule::kShards, "a skipped tensor is not placed by the shard index", file);
      }
    }
    std::ranges::move(*shard, std::back_inserter(tensors));
    shard_files.push_back({.name = shards[s],
                           .path = f->path,
                           .bytes = f->bytes,
                           .device = f->device,
                           .inode = f->inode,
                           .parsed = f->parsed});
  }
  // Resolve and validate external Engram shards (either index-referenced
  // TFQ-style 12 tensors, or manifest-declared Mia-style 4 embedding tables).
  std::size_t external_manifest_tensors = 0;
  std::optional<ExternalEngramSpec> external_spec;
  if (!missing_indexed_engram.empty()) {
    std::set<std::string, std::less<>> missing_shards;
    for (const auto& [tensor_name, shard_name] : missing_indexed_engram) {
      (void)tensor_name;
      missing_shards.insert(shard_name);
    }
    auto declared_digests = ReadDeclaredExternalShardDigests(*root, missing_shards);
    if (!declared_digests) return std::unexpected(declared_digests.error());
    const std::string dir_hint = root->filename().string();
    auto built = BuildExternalEngramSpecFromIndex(
        missing_indexed_engram, options.engram_pins,
        declared_digests->empty() ? nullptr : &*declared_digests, dir_hint);
    if (!built) return std::unexpected(built.error());
    external_spec = std::move(*built);
  } else {
    auto manifest_spec = ReadExternalEngramManifest(*root, options.engram_pins);
    if (!manifest_spec) return std::unexpected(manifest_spec.error());
    external_spec = std::move(*manifest_spec);
  }
  const auto is_exl3 = [&] {
    const auto q = config->document.root().find("quantization_config");
    const auto m = q && q->is_object() ? q->find("quant_method") : std::nullopt;
    return m && m->is_string() && m->string() == "exl3";
  }();
  // EXL3_SKIP_ENGRAM_COPY may omit both the table entries and the
  // manifest. Require the full configured layer list and local projections,
  // then use the same revision selection and pinned hashes as an index.
  bool unresolved_tables = false;
  if (!external_spec && is_exl3 && index) {
    const auto text = config->document.root().find("text_config");
    const auto layers = text && text->is_object() ? text->find("engram_layer_ids") : std::nullopt;
    if (layers && layers->is_array() && layers->size() == kDsv41EngramShards.size()) {
      std::map<std::string, std::string, std::less<>> tables;
      for (std::size_t i = 0; i < layers->size(); ++i) {
        const auto& pin = kDsv41EngramShards[i];
        const auto prefix = std::format("layers.{}.engram.", pin.layer_id);
        if (layers->at(i).int64() != pin.layer_id || !index->contains(prefix + "q_weight") ||
            !index->contains(prefix + "k_weight") || index->contains(prefix + "embed.weight") ||
            index->contains(prefix + "embed.scale"))
          break;
        tables.emplace(prefix + "embed.weight", pin.filename);
        tables.emplace(prefix + "embed.scale", pin.filename);
      }
      if (tables.size() == 2 * layers->size()) {
        std::set<std::string, std::less<>> filenames;
        for (const auto& pin : kDsv41EngramShards) filenames.emplace(pin.filename);
        auto digests = ReadDeclaredExternalShardDigests(*root, filenames);
        if (!digests) return std::unexpected(digests.error());
        const auto hint = root->filename().string();
        // Omission alone does not identify a revision. Metadata and draft
        // readers can proceed without tables, while target binding needs them.
        if (!options.engram_pins.empty() || !digests->empty() || HasEngramRevisionHint(hint)) {
          auto built = BuildExternalEngramSpecFromIndex(
              tables, options.engram_pins, digests->empty() ? nullptr : &*digests, hint);
          if (!built) return std::unexpected(built.error());
          external_spec = std::move(*built);
        } else {
          unresolved_tables = true;
        }
      }
    }
  }
  if (external_spec) {
    // Refuse if any declared external tensor already exists locally (prevents
    // Mia's native/EXL3 Engram projections from colliding with external ones).
    std::set<std::string_view> local_names;
    for (const auto& t : tensors) local_names.insert(t.name);
    for (const auto& t : skipped) local_names.insert(t.name);
    for (const auto& [tname, sname] : external_spec->weight_map) {
      (void)sname;
      if (local_names.contains(tname)) {
        return Fail(Rule::kShards,
                    "external engram tensor duplicates a tensor already present locally");
      }
    }
    ExternalEngramResolveOptions resolve_opts{
        .explicit_dir = options.engram_path,
        .archive_roots = options.archive_roots,
        .staged_roots = {},
        .force_verify_sha256 = options.verify_external_sha256,
        .pins = options.engram_pins,
    };
    auto resolved_shards = ResolveExternalEngramShards(*root, *external_spec, resolve_opts);
    if (!resolved_shards) return std::unexpected(resolved_shards.error());
    for (const auto& [shard_name, res] : *resolved_shards) {
      if (shard_files.size() >= kMaxShards) {
        return Fail(Rule::kBounds, "more shards than the reader's cap");
      }
      const auto file = static_cast<std::uint32_t>(shard_files.size());
      auto f = OpenCheckpointFile(res.path, file);
      if (!f) return std::unexpected(f.error());
      if (f->bytes != res.bytes || f->device != res.device || f->inode != res.inode) {
        return Fail(Rule::kContainer,
                    "external engram shard changed identity between validation and header read",
                    file);
      }
      ShardFormat format = ShardFormat::kNone;
      std::vector<SkippedTensor> ext_skipped;
      auto shard = ReadShard(*f, file, format, ext_skipped);
      if (!shard) return std::unexpected(shard.error());
      if (!ext_skipped.empty()) {
        return Fail(Rule::kContainer, "external engram shard contains an empty tensor", file);
      }
      std::vector<std::string_view> present_names;
      present_names.reserve(shard->size());
      for (const auto& t : *shard) present_names.push_back(t.name);
      if (auto ok = ValidateExternalShardTensors(*external_spec, shard_name, present_names, file);
          !ok) {
        return std::unexpected(ok.error());
      }
      // For Mia (`tables_only`), select ONLY the declared external tensors
      // (embed.weight, embed.scale) so local native/EXL3 projections stay intact.
      // For TFQ (`!tables_only`), take every tensor mapped by the index.
      for (auto& t : *shard) {
        const auto wm_it = external_spec->weight_map.find(t.name);
        if (wm_it == external_spec->weight_map.end() || wm_it->second != shard_name) {
          continue;
        }
        if (tensors.size() + skipped.size() >= kMaxTensors) {
          return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
        }
        t.external_row_table = IsEngramTableTensor(t.name);
        if (missing_indexed_engram.empty()) {
          ++external_manifest_tensors;
        }
        tensors.push_back(std::move(t));
      }
      shard_files.push_back({.name = shard_name,
                             .path = f->path,
                             .bytes = f->bytes,
                             .device = f->device,
                             .inode = f->inode,
                             .parsed = f->parsed,
                             .external = true,
                             .expected_sha256 = res.sha256});
    }
  } else if (!unresolved_tables && options.engram_path.has_value()) {
    return Fail(Rule::kConfig,
                "--engram was supplied, but this checkpoint does not use external Engram shards");
  }
  // When an external-Engram checkpoint omits `engram-token-map.bin` (e.g. Mia
  // One-DGX-Spark), synthesize DSENGR01 natively from tokenizer.json + config.
  if (external_spec && !have_engram_map) {
    if (!tokenizer_json_text || !tokenizer_sha256 || !config_sha256) {
      return Fail(Rule::kConfig,
                  "external Engram checkpoint omits engram-token-map.bin and lacks "
                  "tokenizer.json or config.json digest required to synthesize it");
    }
    const json::Value cfg_root = config->document.root();
    const auto tc = cfg_root.find("text_config");
    const json::Value engram_obj = (tc && tc->is_object()) ? *tc : cfg_root;
    const auto read_u32 = [&](std::string_view k,
                              bool allow_zero = false) -> std::optional<std::uint32_t> {
      const auto v = engram_obj.find(k);
      const std::int64_t min_val = allow_zero ? 0 : 1;
      if (!v || !v->int64() || *v->int64() < min_val || *v->int64() > UINT32_MAX) {
        return std::nullopt;
      }
      return static_cast<std::uint32_t>(*v->int64());
    };
    const auto read_u32_vec = [&](std::string_view k) -> std::optional<std::vector<std::uint32_t>> {
      const auto v = engram_obj.find(k);
      if (!v || !v->is_array() || v->size() == 0) return std::nullopt;
      std::vector<std::uint32_t> vec;
      vec.reserve(v->size());
      for (std::size_t i = 0; i < v->size(); ++i) {
        const auto item = v->at(i).int64();
        if (!item || *item < 0 || *item > UINT32_MAX) return std::nullopt;
        vec.push_back(static_cast<std::uint32_t>(*item));
      }
      return vec;
    };
    const auto layer_ids = read_u32_vec("engram_layer_ids");
    const auto num_embeddings = read_u32_vec("engram_num_embeddings");
    const auto order = read_u32("engram_max_ngram_size");
    const auto heads = read_u32("engram_n_heads");
    const auto vocab_start = read_u32("engram_vocab_size");
    const auto pad_id = read_u32("engram_pad_token_id", /*allow_zero=*/true);
    const auto comp_vocab = read_u32("engram_compressed_vocab_size");
    if (!layer_ids) return Fail(Rule::kConfig, "invalid or missing engram_layer_ids");
    if (!num_embeddings) return Fail(Rule::kConfig, "invalid or missing engram_num_embeddings");
    if (!order) return Fail(Rule::kConfig, "invalid or missing engram_max_ngram_size");
    if (!heads) return Fail(Rule::kConfig, "invalid or missing engram_n_heads");
    if (!vocab_start) return Fail(Rule::kConfig, "invalid or missing engram_vocab_size");
    if (!pad_id) return Fail(Rule::kConfig, "invalid or missing engram_pad_token_id");
    if (!comp_vocab) return Fail(Rule::kConfig, "invalid or missing engram_compressed_vocab_size");
    if (sources.size() >= kMaxSourceFiles) {
      return Fail(Rule::kBounds, "more source files than the reader's cap");
    }
    auto built_map = BuildEngramTokenMap(BuildEngramTokenMapParams{
        .tokenizer_json = *tokenizer_json_text,
        .tokenizer_sha256 = *tokenizer_sha256,
        .config_sha256 = *config_sha256,
        .layer_ids = *layer_ids,
        .num_embeddings = *num_embeddings,
        .order = *order,
        .heads = *heads,
        .vocab_start = *vocab_start,
        .pad_token_id = *pad_id,
        .expected_compressed_vocab = *comp_vocab,
    });
    if (!built_map) return std::unexpected(built_map.error());
    const auto map_sha = base::Sha256().Update(*built_map).Finish();
    sources.push_back(SourceFile{
        .name = "engram-token-map.bin",
        .bytes = built_map->size(),
        .parsed = {.bytes = built_map->size(), .sha256 = map_sha},
        .expected_sha256 = map_sha,
        .embedded_bytes = std::move(*built_map),
    });
    have_engram_map = true;
  }
  // EXL3 checkpoints may split indexed `mtp.*` tensors out into a sibling
  // `mtp*.safetensors` file and store hashed n-gram trellis shards in a
  // standalone `ngram_embedding.safetensors` sidecar. Load both strictly:
  // every tensor in `mtp*.safetensors` must match an indexed `mtp.*` tensor
  // missing from the indexed shards, and no `ngram_embedding.safetensors`
  // tensor may collide with the index or another shard.
  std::size_t unindexed_sidecar_tensors = 0;
  if (is_exl3 && index) {
    // Track which indexed tensors were found in the indexed shards (excluding
    // unindexed external manifest tensors so they cannot mask missing mtp.*).
    std::set<std::string_view> present;
    for (const auto& t : tensors) {
      if (index->contains(t.name)) present.insert(t.name);
    }
    for (const auto& t : skipped) {
      if (index->contains(t.name)) present.insert(t.name);
    }
    if (present.size() < index->size()) {
      std::set<std::string_view> missing;
      bool all_mtp = true;
      for (const auto& [name, shard_name] : *index) {
        (void)shard_name;
        if (!present.contains(name)) {
          if (!name.starts_with("mtp.")) {
            all_mtp = false;
            break;
          }
          missing.insert(name);
        }
      }
      if (all_mtp && !missing.empty()) {
        std::vector<std::string> mtp_candidates;
        std::error_code dir_ec;
        std::filesystem::directory_iterator it(*root, dir_ec);
        std::size_t entries = 0;
        while (!dir_ec && it != std::filesystem::directory_iterator()) {
          if (++entries > kMaxDirectoryEntries) {
            return Fail(Rule::kBounds,
                        "a checkpoint directory of more entries than the reader's cap");
          }
          const std::string fname = it->path().filename().string();
          if (fname.starts_with("mtp") && fname.ends_with(kShardSuffix) &&
              !std::ranges::contains(shards, fname)) {
            mtp_candidates.push_back(fname);
          }
          it.increment(dir_ec);
        }
        if (mtp_candidates.size() == 1 && shard_files.size() < kMaxShards) {
          const std::string& mtp_name = mtp_candidates.front();
          const auto file = static_cast<std::uint32_t>(shard_files.size());
          auto f = OpenCheckpointFile(*root / mtp_name, file);
          if (!f) return std::unexpected(f.error());
          ShardFormat format = ShardFormat::kNone;
          const auto first_skipped = skipped.size();
          auto shard = ReadShard(*f, file, format, skipped);
          if (!shard) return std::unexpected(shard.error());
          if (tensors.size() + shard->size() + skipped.size() > kMaxTensors) {
            return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
          }
          for (std::size_t t = 0; t < shard->size(); ++t) {
            if (!missing.contains((*shard)[t].name)) {
              return Fail(Rule::kShards,
                          "an EXL3 MTP shard holds a tensor not missing from the shard index", file,
                          ItemKind::kTensor, t);
            }
          }
          for (std::size_t t = first_skipped; t < skipped.size(); ++t) {
            if (!missing.contains(skipped[t].name)) {
              return Fail(Rule::kShards,
                          "an EXL3 MTP shard holds a skipped tensor not missing from the index",
                          file);
            }
          }
          std::ranges::move(*shard, std::back_inserter(tensors));
          shard_files.push_back({.name = mtp_name,
                                 .path = f->path,
                                 .bytes = f->bytes,
                                 .device = f->device,
                                 .inode = f->inode,
                                 .parsed = f->parsed});
        }
      }
    }
    constexpr std::string_view kNgramFile = "ngram_embedding.safetensors";
    if (!std::ranges::contains(shards, kNgramFile)) {
      const auto file = static_cast<std::uint32_t>(shard_files.size());
      auto f = OpenCheckpointFileIfPresent(*root / std::string(kNgramFile), file);
      if (!f) return std::unexpected(f.error());
      if (*f) {
        if (shard_files.size() >= kMaxShards) {
          return Fail(Rule::kBounds, "more shards than the reader's cap");
        }
        ShardFormat format = ShardFormat::kNone;
        const auto first_skipped = skipped.size();
        auto shard = ReadShard(**f, file, format, skipped);
        if (!shard) return std::unexpected(shard.error());
        if (tensors.size() + shard->size() + skipped.size() > kMaxTensors) {
          return Fail(Rule::kBounds, "more tensors than the reader's cap", file);
        }
        for (std::size_t t = 0; t < shard->size(); ++t) {
          if (index->contains((*shard)[t].name)) {
            return Fail(Rule::kShards,
                        "ngram_embedding.safetensors duplicates a tensor in the shard index", file,
                        ItemKind::kTensor, t);
          }
        }
        for (std::size_t t = first_skipped; t < skipped.size(); ++t) {
          if (index->contains(skipped[t].name)) {
            return Fail(Rule::kShards,
                        "ngram_embedding.safetensors duplicates a skipped tensor in the index",
                        file);
          }
        }
        unindexed_sidecar_tensors = shard->size() + (skipped.size() - first_skipped);
        std::ranges::move(*shard, std::back_inserter(tensors));
        shard_files.push_back({.name = std::string(kNgramFile),
                               .path = (*f)->path,
                               .bytes = (*f)->bytes,
                               .device = (*f)->device,
                               .inode = (*f)->inode,
                               .parsed = (*f)->parsed});
      }
    }
  }
  // Names borrow their owning vectors only once every shard has been appended.
  for (const auto& tensor : skipped)
    if (!seen.insert(tensor.name).second)
      return Fail(Rule::kShards, "a tensor name in two shards", tensor.file);
  for (std::size_t t = 0; t < tensors.size(); ++t) {
    if (!seen.insert(tensors[t].name).second) {
      return Fail(Rule::kShards, "a tensor name in two shards", tensors[t].extent.file,
                  ItemKind::kTensor, t);
    }
  }
  if (shard_files.size() > 1) {
    struct PhysicalSpan {
      std::size_t physical = 0;
      std::uint64_t begin = 0;
      std::uint64_t end = 0;
      std::uint32_t file = 0;
      std::size_t tensor = 0;
    };
    std::vector<std::size_t> physical(shard_files.size());
    for (std::size_t i = 0; i < shard_files.size(); ++i) {
      physical[i] = i;
      for (std::size_t j = 0; j < i; ++j) {
        if ((!shard_files[i].path.empty() && shard_files[i].path == shard_files[j].path) ||
            (shard_files[i].inode != 0 && shard_files[i].device == shard_files[j].device &&
             shard_files[i].inode == shard_files[j].inode)) {
          physical[i] = physical[j];
          break;
        }
      }
    }
    std::vector<PhysicalSpan> spans;
    spans.reserve(tensors.size());
    for (std::size_t t = 0; t < tensors.size(); ++t) {
      const Extent& e = tensors[t].extent;
      spans.push_back({.physical = physical[e.file],
                       .begin = e.offset,
                       .end = e.offset + e.bytes,
                       .file = e.file,
                       .tensor = t});
    }
    std::ranges::stable_sort(spans, [](const PhysicalSpan& a, const PhysicalSpan& b) {
      return std::tie(a.physical, a.begin) < std::tie(b.physical, b.begin);
    });
    for (std::size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].physical == spans[i - 1].physical && spans[i].begin < spans[i - 1].end) {
        return Fail(Rule::kContainer, "two tensors' data overlap", spans[i].file, ItemKind::kTensor,
                    spans[i].tensor);
      }
    }
  }
  if (index && index->size() + unindexed_sidecar_tensors + external_manifest_tensors !=
                   tensors.size() + skipped.size()) {
    return Fail(Rule::kShards, "the shard index names a tensor no shard holds");
  }
  HfDirectory out{.config = std::move(config->document),
                  .hf_quant = std::move(config->hf),
                  .mlx = mlx,
                  .qat_i8_inputs = qat_i8_inputs};
  Checkpoint& c = out.checkpoint;
  c.container = "safetensors";
  c.architecture = std::move(config->architecture);
  c.metadata = std::move(config->metadata);
  c.tensors = std::move(tensors);
  c.skipped_tensors = std::move(skipped);
  c.skipped = std::move(skipped_files);
  // Shards, then the documents (their extents name only shards).
  c.files = std::move(shard_files);
  std::ranges::move(sources, std::back_inserter(c.files));
  return out;
}

std::expected<HfDirectory, Error> ParseHfShard(std::span<const std::byte> shard,
                                               std::string_view config,
                                               std::string_view hf_quant_config) {
  auto parsed = ParseConfig(config, hf_quant_config.empty()
                                        ? std::nullopt
                                        : std::optional<std::string_view>(hf_quant_config));
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (shard.size() < 8) {
    return Fail(Rule::kContainer, "a safetensors file shorter than its header length", 0);
  }
  const std::uint64_t n = HeaderLength(shard.first<8>());
  if (n > kMaxHeaderBytes) {
    return Fail(Rule::kBounds, "a safetensors header beyond its cap", 0);
  }
  if (n > shard.size() - 8) {
    return Fail(Rule::kContainer, "a safetensors header past the end of its file", 0);
  }
  const std::string_view header(reinterpret_cast<const char*>(shard.data() + 8),
                                static_cast<std::size_t>(n));
  ShardFormat format = ShardFormat::kNone;
  std::vector<SkippedTensor> skipped;
  auto tensors = ParseHeader(header, 8 + n, shard.size(), 0, format, skipped);
  if (!tensors) {
    return std::unexpected(tensors.error());
  }
  HfDirectory out{.config = std::move(parsed->document),
                  .hf_quant = std::move(parsed->hf),
                  .mlx = format == ShardFormat::kMlx};
  Checkpoint& c = out.checkpoint;
  c.container = "safetensors";
  c.architecture = std::move(parsed->architecture);
  c.metadata = std::move(parsed->metadata);
  c.tensors = std::move(*tensors);
  c.skipped_tensors = std::move(skipped);
  c.files.push_back({.name = "memory", .bytes = shard.size()});
  return out;
}

namespace {

// An act-order weight (codes tensor `codes`, its g_idx `g_idx_ti`) in
// format::Layout::kPermutedSplit: its codes, scales and zero points take the
// layout, its codes route stores the K axis in `order`, and its g_idx
// becomes the kInputOrder part, routed from the g_idx bytes.
std::expected<void, Error> PermuteActOrder(Checkpoint& c, std::size_t codes, std::size_t g_idx_ti,
                                           std::vector<std::uint32_t> order) {
  Tensor& w = c.tensors[codes];
  constexpr std::string_view kWeight = ".weight";
  if (!w.name.ends_with(kWeight) || w.format.layout != format::Layout::kSplit ||
      w.part != format::PartRole::kCodes || !w.affine_pack ||
      (w.affine_pack->kind != AffinePackKind::kGptqCodes &&
       w.affine_pack->kind != AffinePackKind::kRowPackedCodes)) {
    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    return Fail(Rule::kQuantization, "act-order g_idx on a weight that is not packed affine codes",
                kNoItem, ItemKind::kTensor, codes);
  }
  const std::string module = w.name.substr(0, w.name.size() - kWeight.size());
  const format::TensorFormat split = w.format;
  format::TensorFormat permuted = split;
  permuted.layout = format::Layout::kPermutedSplit;
  if (!format::PartsOf(permuted)) {
    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    return Fail(Rule::kQuantization, "act-order weight has no permuted affine format", kNoItem,
                ItemKind::kTensor, codes);
  }
  const auto shared = std::make_shared<const std::vector<std::uint32_t>>(std::move(order));
  std::size_t moved = 0;
  for (Tensor& t : c.tensors) {
    if (t.format != split ||
        (t.name != w.name && t.name != module + ".weight_scale" &&
         t.name != module + ".weight_zero" && t.name != module + ".weight_bias"))
      continue;
    t.format = permuted;
    ++moved;
  }
  // Codes, scales, and (unless symmetric) zero points or biases.
  const std::size_t expected_parts = split.params.symmetric ? 2U : 3U;
  if (moved != expected_parts) {
    // NOLINTNEXTLINE(readability-suspicious-call-argument)
    return Fail(Rule::kQuantization, "act-order weight lacks its scale or zero-point part", kNoItem,
                ItemKind::kTensor, codes);
  }
  AffinePackInfo& w_pack = *w.affine_pack;  // NOLINT(bugprone-unchecked-optional-access)
  w_pack.g_idx_tensor_index.reset();
  w_pack.g_idx_sha256.reset();
  w_pack.input_order = shared;
  const AffinePackInfo pack = w_pack;
  Tensor& g = c.tensors[g_idx_ti];
  g.name = module + ".weight_input_order";
  g.format = permuted;
  g.part = format::PartRole::kInputOrder;
  g.dtype = "U8";
  g.dims = {pack.k * 4};
  g.experts = false;
  g.affine_pack = AffinePackInfo{
      .kind = AffinePackKind::kInputOrder,
      .k = pack.k,
      .n = pack.n,
      .group = pack.group,
      .bits = pack.bits,
      .scale_bytes = pack.scale_bytes,
      .input_order = shared,
  };
  return {};
}

// Resolves every GPTQ g_idx companion: static group order is checked and
// recorded (the weight stays kSplit); an act-order g_idx (whole groups of
// the group size in another order) puts its weight in kPermutedSplit
// (PermuteActOrder). Anything else is refused.
std::expected<void, Error> ResolveGidx(Checkpoint& c,
                                       std::span<const std::byte> memory_shard = {}) {
  std::vector<bool> permuted(c.tensors.size(), false);
  std::optional<std::uint32_t> cached_file_idx;
  std::optional<OpenFile> cached_file;
  std::optional<std::size_t> cached_g_idx_ti;
  std::vector<std::byte> cached_g_bytes;
  std::optional<base::Sha256Digest> cached_sha256;
  for (std::size_t i = 0; i < c.tensors.size(); ++i) {
    auto& tensor = c.tensors[i];
    if (!tensor.affine_pack || !tensor.affine_pack->g_idx_tensor_index) {
      continue;
    }
    const std::size_t g_idx_ti = *tensor.affine_pack->g_idx_tensor_index;
    if (g_idx_ti >= c.tensors.size()) {
      return Fail(Rule::kBounds, "GPTQ g_idx tensor index out of range", kNoItem, ItemKind::kTensor,
                  i);
    }
    const auto& g_tensor = c.tensors[g_idx_ti];
    const std::uint64_t k = tensor.affine_pack->k;
    const std::uint32_t group = tensor.affine_pack->group;
    if (group == 0 || g_tensor.extent.bytes != k * sizeof(std::int32_t)) {
      return Fail(Rule::kBounds, "GPTQ g_idx extent does not match K elements",
                  g_tensor.extent.file, ItemKind::kTensor, g_idx_ti);
    }
    if (g_tensor.extent.file >= c.files.size()) {
      return Fail(Rule::kBounds, "GPTQ g_idx file index out of range", g_tensor.extent.file,
                  ItemKind::kTensor, g_idx_ti);
    }
    if (cached_g_idx_ti != g_idx_ti) {
      const auto& file = c.files[g_tensor.extent.file];
      cached_g_bytes.resize(static_cast<std::size_t>(g_tensor.extent.bytes));
      if (!file.path.empty()) {
        if (cached_file_idx != g_tensor.extent.file || !cached_file) {
          auto opened = OpenCheckpointFile(file.path, g_tensor.extent.file);
          if (!opened) {
            return std::unexpected(opened.error());
          }
          cached_file = std::move(*opened);
          cached_file_idx = g_tensor.extent.file;
        }
        auto ok = ReadExactly(cached_file->fd.get(), g_tensor.extent.offset, cached_g_bytes,
                              g_tensor.extent.file);
        if (!ok) {
          return std::unexpected(ok.error());
        }
      } else if (!memory_shard.empty() && g_tensor.extent.offset <= memory_shard.size() &&
                 g_tensor.extent.bytes <= memory_shard.size() - g_tensor.extent.offset) {
        std::memcpy(cached_g_bytes.data(), memory_shard.data() + g_tensor.extent.offset,
                    g_tensor.extent.bytes);
      } else {
        // Neither a file nor the parsed shard holds it: never judge stale bytes.
        return Fail(Rule::kBounds, "GPTQ g_idx bytes are outside their source",
                    g_tensor.extent.file, ItemKind::kTensor, g_idx_ti);
      }
      cached_sha256 = base::Sha256{}.Update(cached_g_bytes).Finish();
      cached_g_idx_ti = g_idx_ti;
    }
    if (permuted[g_idx_ti]) {
      return Fail(Rule::kUnsupported, "an act-order g_idx shared by several weights",
                  g_tensor.extent.file, ItemKind::kTensor, g_idx_ti);
    }
    if (HasStaticGidxOrder(cached_g_bytes, k, group)) {
      tensor.affine_pack->g_idx_sha256 = cached_sha256;
      continue;
    }
    auto order = GidxInputOrder(cached_g_bytes, k, group);
    if (!order) {
      return Fail(Rule::kQuantization,
                  "GPTQ g_idx is neither static group order nor whole groups of the group size",
                  g_tensor.extent.file, ItemKind::kTensor, g_idx_ti);
    }
    if (std::ranges::any_of(c.tensors, [&](const Tensor& t) {
          return &t != &tensor && t.affine_pack && t.affine_pack->g_idx_tensor_index == g_idx_ti;
        })) {
      return Fail(Rule::kUnsupported, "an act-order g_idx shared by several weights",
                  g_tensor.extent.file, ItemKind::kTensor, g_idx_ti);
    }
    if (auto ok = PermuteActOrder(c, i, g_idx_ti, std::move(*order)); !ok) {
      return ok;
    }
    permuted[g_idx_ti] = true;
  }
  return {};
}

// The checkpoint with the quantization config.json and
// hf_quant_config.json describe applied (hf_quant.h).
std::expected<Checkpoint, Error> Quantized(HfDirectory dir,
                                           std::span<const std::byte> memory_shard = {}) {
  const std::optional<json::Value> hf =
      dir.hf_quant ? std::optional<json::Value>(dir.hf_quant->root()) : std::nullopt;
  auto quantization = RecognizeQuantization(dir.config.root(), hf ? &*hf : nullptr);
  if (!quantization) {
    return std::unexpected(quantization.error());
  }
  Checkpoint& c = dir.checkpoint;
  // Weight-only per-row FP8 checkpoints (e.g. diffusers Ideogram 4 FP8
  // transformers) omit quantization_config and store E4M3 [N, K] `.weight`
  // tensors alongside F32 [N] `.weight_scale` siblings.
  if (!*quantization) {
    bool has_row_fp8 = false;
    for (const Tensor& t : c.tensors) {
      if (t.dtype == "F8_E4M3" && t.dims.size() == 2 && t.name.ends_with(".weight") &&
          t.name.size() > 7) {
        const std::string scale_name = t.name.substr(0, t.name.size() - 7) + ".weight_scale";
        const auto s = std::ranges::find(c.tensors, scale_name, &Tensor::name);
        if (s != c.tensors.end() && s->dtype == "F32" && s->dims.size() == 1 &&
            s->dims[0] == t.dims[0] && t.dims[0] > 1) {
          has_row_fp8 = true;
          break;
        }
      }
    }
    if (has_row_fp8) {
      *quantization =
          Quantization{.method = "fp8", .algorithm = "row_fp8", .scheme = QuantScheme::kFp8Row};
    }
  }
  if (*quantization && (*quantization)->scheme == QuantScheme::kFractionalQ4 && dir.qat_i8_inputs) {
    (*quantization)->i8_inputs = true;
  }
  if (auto ok = ApplyQuantization(*quantization, c.tensors, c.skipped_tensors); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = ResolveGidx(c, memory_shard); !ok) {
    return std::unexpected(ok.error());
  }
  MarkF16Activations(dir.config.root(), c.tensors);
  if (*quantization) {
    if ((*quantization)->algorithm.empty() ||
        (*quantization)->algorithm == (*quantization)->method) {
      c.quantization = (*quantization)->method;
    } else {
      c.quantization = (*quantization)->method + " " + (*quantization)->algorithm;
    }
  }
  return std::move(c);
}

}  // namespace

bool ComputesInF16(json::Value config) {
  const auto named = [](json::Value object) -> std::optional<std::string_view> {
    if (!object.is_object()) return std::nullopt;
    for (const std::string_view key : {"dtype", "torch_dtype"}) {
      if (const auto v = object.find(key); v && v->is_string()) return v->string();
    }
    return std::nullopt;
  };
  auto dtype = named(config);
  if (!dtype && config.is_object()) {
    if (const auto text = config.find("text_config")) dtype = named(*text);
  }
  return dtype == "float16";
}

void MarkF16Activations(json::Value config, std::vector<Tensor>& tensors) {
  if (!ComputesInF16(config)) return;
  for (Tensor& t : tensors) {
    if (t.format.encoding == format::Encoding::kAffine) t.format.params.f16_activations = true;
  }
}

std::expected<Checkpoint, Error> ReadSafetensorsSidecar(const std::filesystem::path& directory,
                                                        std::string_view weights,
                                                        std::string_view config,
                                                        std::string_view architecture) {
  const auto plain = [](std::string_view name) {
    return !name.empty() && name != "." && name != ".." && !name.contains('/') &&
           NoControlCharacters(name);
  };
  if (!plain(weights) || !plain(config) || !weights.ends_with(kShardSuffix) ||
      architecture.empty() || architecture.size() > kMaxArchitecture)
    return Fail(Rule::kConfig, "a sidecar names a weights file, a document and an architecture");
  auto root = CheckpointDirectory(directory);
  if (!root) return std::unexpected(root.error());
  auto document = OpenCheckpointFile(*root / std::string(config), 1);
  if (!document) return std::unexpected(document.error());
  auto text = ReadDocument(*document, kMaxConfigBytes, 1);
  if (!text) return std::unexpected(text.error());
  auto parsed =
      ParseConfigDocument(*text, "a sidecar document larger than its cap",
                          "a sidecar document is not valid JSON within the reader's limits");
  if (!parsed) return std::unexpected(parsed.error());
  auto metadata = FlattenMetadata(parsed->root(), kQuantizationMembers);
  if (!metadata) return std::unexpected(metadata.error());
  auto file = OpenCheckpointFile(*root / std::string(weights), 0);
  if (!file) return std::unexpected(file.error());
  ShardFormat format = ShardFormat::kNone;
  std::vector<SkippedTensor> skipped;
  auto tensors = ReadShard(*file, 0, format, skipped);
  if (!tensors) return std::unexpected(tensors.error());
  if (format == ShardFormat::kMlx) return Fail(Rule::kShards, "a sidecar in MLX's format", 0);
  if (tensors->size() + skipped.size() > kMaxTensors)
    return Fail(Rule::kBounds, "more tensors than the reader's cap", 0);
  std::set<std::string_view> seen;
  for (std::size_t t = 0; t < tensors->size(); ++t)
    if (!seen.insert((*tensors)[t].name).second)
      return Fail(Rule::kShards, "a tensor name twice", 0, ItemKind::kTensor, t);
  Checkpoint c;
  c.container = "safetensors";
  c.architecture = std::string(architecture);
  c.metadata = std::move(*metadata);
  c.tensors = std::move(*tensors);
  c.skipped_tensors = std::move(skipped);
  c.files.push_back({.name = std::string(weights),
                     .path = file->path,
                     .bytes = file->bytes,
                     .device = file->device,
                     .inode = file->inode,
                     .parsed = file->parsed});
  c.files.push_back({.name = std::string(config),
                     .path = document->path,
                     .bytes = document->bytes,
                     .device = document->device,
                     .inode = document->inode,
                     .parsed = {document->bytes, base::Sha256().Update(*text).Finish()}});
  return c;
}

std::expected<Checkpoint, Error> ReadSafetensors(const std::filesystem::path& directory) {
  return ReadSafetensors(directory, ReadOptions{});
}

std::expected<Checkpoint, Error> ReadSafetensors(const std::filesystem::path& directory,
                                                 const ReadOptions& options) {
  std::error_code ec;
  if (std::filesystem::exists(directory / "kokoro-v1_0.pth", ec) &&
      !std::filesystem::exists(directory / "model.safetensors", ec) &&
      !std::filesystem::exists(directory / "model.safetensors.index.json", ec)) {
    if (options.engram_path.has_value()) {
      return Fail(Rule::kConfig, "--engram is not supported for kokoro checkpoints");
    }
    return ReadKokoroDirectory(directory);
  }
  auto dir = ReadHfDirectory(directory, options);
  if (!dir) {
    return std::unexpected(dir.error());
  }
  if (dir->mlx) {
    return MlxCheckpoint(std::move(*dir));  // MLX's, though unquantized
  }
  return Quantized(std::move(*dir));
}

std::expected<Checkpoint, Error> ParseSafetensors(std::span<const std::byte> shard,
                                                  std::string_view config,
                                                  std::string_view hf_quant_config) {
  auto dir = ParseHfShard(shard, config, hf_quant_config);
  if (!dir) {
    return std::unexpected(dir.error());
  }
  if (dir->mlx) {
    return MlxCheckpoint(std::move(*dir));
  }
  return Quantized(std::move(*dir), shard);
}

std::expected<Checkpoint, Error> ReadSingleSafetensorsFile(const std::filesystem::path& file_path,
                                                           std::string_view metadata_key,
                                                           std::string_view subkey) {
  auto opened = OpenCheckpointFile(file_path, 0);
  if (!opened) return std::unexpected(opened.error());
  std::array<std::byte, 8> length{};
  if (opened->bytes < length.size()) {
    return Fail(Rule::kContainer, "a safetensors file shorter than its header length", 0);
  }
  if (auto ok = ReadExactly(opened->fd.get(), 0, length, 0); !ok) {
    return std::unexpected(ok.error());
  }
  const std::uint64_t n = HeaderLength(length);
  if (n > kMaxHeaderBytes) {
    return Fail(Rule::kBounds, "a safetensors header beyond its cap", 0);
  }
  if (n > opened->bytes - 8) {
    return Fail(Rule::kContainer, "a safetensors header past the end of its file", 0);
  }
  std::string header(static_cast<std::size_t>(n), '\0');
  if (auto ok = ReadExactly(opened->fd.get(), 8, std::as_writable_bytes(std::span(header)), 0);
      !ok) {
    return std::unexpected(ok.error());
  }
  opened->parsed = {8 + n, base::Sha256().Update(length).Update(header).Finish()};

  ShardFormat format = ShardFormat::kNone;
  std::vector<SkippedTensor> skipped;
  auto tensors = ParseHeader(header, 8 + n, opened->bytes, 0, format, skipped);
  if (!tensors) return std::unexpected(tensors.error());

  // Extract embedded JSON config from __metadata__[metadata_key].
  const auto hdr_doc =
      json::Parse(header, DocumentLimits(kMaxHeaderBytes, kMaxConfigDepth, std::size_t{1} << 22U));
  if (!hdr_doc || !hdr_doc->root().is_object()) {
    return Fail(Rule::kContainer, "safetensors header is not a valid JSON object", 0);
  }
  const auto meta_obj = hdr_doc->root().find("__metadata__");
  if (!meta_obj || !meta_obj->is_object()) {
    return Fail(Rule::kConfig, "single-file safetensors lacks __metadata__", 0);
  }
  const auto cfg_str = meta_obj->find(metadata_key);
  if (!cfg_str || !cfg_str->is_string() || cfg_str->string().size() > kMaxConfigBytes) {
    return Fail(Rule::kConfig, "single-file safetensors lacks its embedded JSON config", 0);
  }
  const auto cfg_doc = json::Parse(
      cfg_str->string(), DocumentLimits(kMaxConfigBytes, kMaxConfigDepth, std::size_t{1} << 20U));
  if (!cfg_doc || !cfg_doc->root().is_object()) {
    return Fail(Rule::kConfig, "embedded JSON config is not a valid object", 0);
  }
  json::Value cfg_root = cfg_doc->root();
  if (!subkey.empty()) {
    const auto sub = cfg_root.find(subkey);
    if (!sub || !sub->is_object()) {
      return Fail(Rule::kConfig, "embedded JSON config lacks its expected subkey object", 0);
    }
    cfg_root = *sub;
  }
  std::string arch;
  if (const auto mt = cfg_root.find("model_type");
      mt && mt->is_string() && !mt->string().empty() && mt->string().size() <= kMaxArchitecture) {
    arch = std::string(mt->string());
  } else if (const auto cn = cfg_root.find("_class_name");
             cn && cn->is_string() && !cn->string().empty() &&
             cn->string().size() <= kMaxArchitecture) {
    arch = std::string(cn->string());
  } else {
    return Fail(Rule::kConfig, "embedded JSON config has neither model_type nor _class_name", 0);
  }
  auto flat_meta = FlattenMetadata(cfg_root);
  if (!flat_meta) return std::unexpected(flat_meta.error());

  Checkpoint c{.container = "safetensors", .architecture = std::move(arch)};
  c.metadata = std::move(*flat_meta);
  c.files.push_back({.name = file_path.filename().string(),
                     .path = opened->path,
                     .bytes = opened->bytes,
                     .device = opened->device,
                     .inode = opened->inode,
                     .parsed = opened->parsed});
  c.tensors = std::move(*tensors);
  c.skipped_tensors = std::move(skipped);
  return c;
}

}  // namespace llmp::import
