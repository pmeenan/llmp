// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "import/image_pipeline.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "base/json.h"
#include "components/step.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "import/files.h"
#include "import/parameter_folds.h"
#include "import/readers/diffusers.h"
#include "import/readers/safetensors.h"
#include "import/source_mapping.h"
#include "import/stage_recipe.h"
#include "ir/graph.h"
#include "model/image_pipeline.h"
#include "spec/image_family.h"
#include "spec/image_spatial.h"
#include "spec/mappings/minimax_h3.h"

namespace llmp::import {
namespace {
// What PlanComponent's widening pass holds for one tensor besides its name
// copies: a TensorAssembly with its one part and source index, an output
// index and a reading record, rounded up.
constexpr std::uint64_t kWidenWorkBytes =
    sizeof(TensorAssembly) + sizeof(PartAssembly) + (std::uint64_t{3} * 64) + 256;

std::unexpected<Error> Bad(std::string_view reason, Rule rule = Rule::kConfig) {
  return std::unexpected(Error{.rule = rule, .reason = reason});
}

const Checkpoint* FindComponent(const Checkpoint& source, std::string_view role) {
  for (const auto& comp : source.components) {
    if (comp.role == role) return &comp;
  }
  return nullptr;
}

// FlattenMetadata keeps dotted keys in a map, then a metadata vector, and
// ValuesOf copies those into a growing SourceValue table. Count the parsed
// tree without constructing any keys or values; shared object prefixes can
// otherwise amplify a tiny JSON file into a large flattened inventory.
std::optional<std::uint64_t> FlatBytes(base::json::Value value, std::uint64_t key_bytes = 0) {
  std::uint64_t total = 0;
  const auto add = [&](std::uint64_t bytes) {
    return !__builtin_add_overflow(total, bytes, &total);
  };
  if (value.is_object()) {
    for (std::size_t i = 0; i < value.size(); ++i) {
      const auto name = value.key(i);
      if (name.contains('.')) continue;
      const auto size = key_bytes + (key_bytes != 0 ? 1 : 0) + name.size();
      if (size > kMaxKeyBytes) return std::nullopt;
      const auto bytes = FlatBytes(value.member(i), size);
      if (!bytes || !add(*bytes)) return std::nullopt;
    }
  } else {
    if (!add(4 * (key_bytes + 1 + sizeof(MetaEntry) + sizeof(spec::SourceValue) + 64)))
      return std::nullopt;
    if (value.is_string()) {
      if (!add(4 * (value.string().size() + 1))) return std::nullopt;
    } else if (value.is_array()) {
      // Even a string list (not read by ValuesOf) is materialized by the
      // flattener. Mixed arrays allocate no more than this same bound.
      if (!add(value.size() * 4 * sizeof(std::string))) return std::nullopt;
      for (std::size_t i = 0; i < value.size(); ++i)
        if (value.at(i).is_string() && !add(4 * (value.at(i).string().size() + 1)))
          return std::nullopt;
    }
  }
  return total;
}

// A kept pipeline file's members as source values (flattened as a
// config.json's), re-checking its identity and recording its parsed receipt.
std::expected<std::vector<spec::SourceValue>, Error> FileValues(
    std::vector<SourceFile>& pipeline_files, std::string_view name, std::uint64_t metadata_limit,
    std::uint64_t& file_metadata) {
  const auto found = std::ranges::find(pipeline_files, name, &SourceFile::name);
  if (found == pipeline_files.end()) return Bad("the pipeline lacks a file its mapping reads");
  const auto index = static_cast<std::uint64_t>(found - pipeline_files.begin());
  auto opened = OpenCheckpointFile(found->path, index);
  if (!opened) return std::unexpected(opened.error());
  if (opened->bytes != found->bytes || opened->device != found->device ||
      opened->inode != found->inode) {
    return std::unexpected(Error{.rule = Rule::kIo,
                                 .reason = "a pipeline file changed identity or size after listing",
                                 .file = index});
  }
  auto text = ReadDocument(*opened, kMaxPipelineFileBytes, index);
  if (!text) return std::unexpected(text.error());
  const auto digest = base::Sha256().Update(*text).Finish();
  if (found->parsed.bytes != 0 &&
      (found->parsed.bytes != opened->bytes || digest != found->parsed.sha256)) {
    return std::unexpected(Error{.rule = Rule::kIo,
                                 .reason = "a pipeline file changed content after parsing",
                                 .file = index});
  }
  found->parsed = {.bytes = opened->bytes, .sha256 = digest};
  auto doc = base::json::Parse(*text, {.max_bytes = text->size(),
                                       .max_depth = 8,
                                       .max_values = std::size_t{1} << 16U,
                                       .max_string_bytes = text->size()});
  if (!doc) return Bad("a pipeline file its mapping reads is not valid JSON");
  const auto bytes = FlatBytes(doc->root());
  if (!bytes || __builtin_add_overflow(file_metadata, *bytes, &file_metadata) ||
      file_metadata > metadata_limit)
    return Bad("flattened pipeline metadata exceeds normalization limits", Rule::kBounds);
  auto metadata = FlattenMetadata(doc->root());
  if (!metadata) return std::unexpected(metadata.error());
  Checkpoint flat;
  flat.metadata = std::move(*metadata);
  return ValuesOf(flat);
}

// The family spec of the pipeline (the mapping's), from its components'
// configs and the kept files the mapping reads.
std::expected<spec::ModelSpec, Error> Family(const Checkpoint& source,
                                             const spec::ImageMapping& mapping,
                                             std::vector<SourceFile>& pipeline_files,
                                             std::uint64_t metadata_limit,
                                             std::uint64_t& file_metadata) {
  std::vector<std::vector<spec::SourceValue>> values;
  std::vector<spec::ImageComponentSource> components;
  values.reserve(mapping.components.size());
  for (const auto& rule : mapping.components) {
    const auto* comp = FindComponent(source, rule.role);
    if (comp == nullptr) return Bad("the pipeline lacks a component its mapping names");
    values.push_back(ValuesOf(*comp));
  }
  for (std::size_t i = 0; i < mapping.components.size(); ++i) {
    const auto* comp = FindComponent(source, mapping.components[i].role);
    components.push_back(
        {.role = comp->role, .architecture = comp->architecture, .values = values[i]});
  }
  std::vector<std::string_view> names;
  for (const auto& r : mapping.params)
    if (!r.file.empty() && !std::ranges::contains(names, r.file)) names.push_back(r.file);
  for (const auto& r : mapping.requirements)
    if (!r.file.empty() && !std::ranges::contains(names, r.file)) names.push_back(r.file);
  std::vector<std::vector<spec::SourceValue>> file_values;
  file_values.reserve(names.size());
  std::vector<spec::ImageSource> files;
  for (const auto name : names) {
    auto read = FileValues(pipeline_files, name, metadata_limit, file_metadata);
    if (!read) return std::unexpected(read.error());
    file_values.push_back(std::move(*read));
    files.push_back({.name = name, .values = file_values.back()});
  }
  auto family = spec::SynthesizeImageFamily(mapping, components, files);
  if (!family) return Bad("the pipeline's configs do not give its image mapping's family");
  return std::move(*family);
}

// A null recipe is the text encoder's (spec/image_family.h
// ImageComponentRule::recipe): its stored spec is the family profile's
// ImageTextSpec at a minimal geometry (one prompt row), over its tensors.
bool TextEncoderRule(const spec::ImageComponentRule& rule) {
  return spec::ImportOf(rule).recipe == nullptr && !rule.kinds.empty() &&
         rule.kinds.front() == spec::kImageTextKind;
}

// The text encoder's groups, as its spec binds them: the token table, then
// one group a layer.
std::vector<ComponentGroup> TextEncoderGroups(std::span<const model::ImageTensor> tensors) {
  constexpr auto kPerLayer = static_cast<std::size_t>(model::TextTensor::kCount);
  std::vector<ComponentGroup> out(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i)
    out[i] = i == 0 ? ComponentGroup{.kind = ComponentGroup::Kind::kTable}
                    : ComponentGroup{.kind = ComponentGroup::Kind::kLayer,
                                     .layer = static_cast<std::uint32_t>((i - 1) / kPerLayer)};
  return out;
}

// The environment names a stage recipe reads, each once (its config keys
// among them: stage_recipe.h RecipeValueNames).
std::expected<std::set<std::string_view>, Error> RecipeKeys(const spec::StageRecipe& recipe) {
  auto names = RecipeValueNames(recipe);
  if (!names) return Bad("an image component's stage recipe is invalid");
  return std::move(*names);
}

// Every key of a safetensors component's config.json is classified, as an
// LLM source's are (D-125 as amended): read (`read`: its mapping's
// parameters and requirements of its role, its recipe's source keys), left
// out with its reason (`auxiliary`), absent or null as required
// (`null_keys`), or shared provenance (spec::HfProvenanceKeys,
// DiffusersProvenanceKeys). Any other key could change the stage's math
// unread: refused.
std::expected<void, Error> ClassifyComponentConfig(
    const Checkpoint& comp, const std::set<std::string_view>& read,
    std::span<const spec::AuxiliaryNamespace> auxiliary,
    std::span<const std::string_view> null_keys) {
  if (comp.container != "safetensors") return {};
  for (std::size_t i = 0; i < comp.metadata.size(); ++i) {
    const auto& entry = comp.metadata[i];
    const std::string_view key = entry.key;
    const auto refuse = [&](std::string_view reason) {
      return std::unexpected(
          Error{.rule = Rule::kConfig, .reason = reason, .kind = ItemKind::kKey, .item = i});
    };
    if (std::ranges::contains(null_keys, key)) {
      if (!std::holds_alternative<std::nullptr_t>(entry.value))
        return refuse("an image component configuration key its mapping requires absent or null");
      continue;
    }
    // A small array is flattened to `key.0`, `key.1`, ... by the reader: an
    // element is classified by its parent key, as the LLM path does
    // (FlattenedArrayParent, shared with normalize.cc Classify).
    const auto classified = [&](std::string_view k) {
      return read.contains(k) ||
             std::ranges::any_of(auxiliary,
                                 [&](const spec::AuxiliaryNamespace& a) {
                                   return a.prefix.ends_with('.') ? k.starts_with(a.prefix)
                                                                  : k == a.prefix;
                                 }) ||
             spec::ProvenanceIndex(spec::DiffusersProvenanceKeys(), k) ||
             spec::ProvenanceIndex(spec::HfProvenanceKeys(), k);
    };
    bool ok = classified(key);
    for (auto parent = FlattenedArrayParent(key); !ok && parent;
         parent = FlattenedArrayParent(*parent))
      ok = classified(*parent);
    if (ok) continue;
    return refuse("an image component configuration key its mapping neither reads nor classifies");
  }
  return {};
}

// A pipeline component's read keys: its role's parameters and requirements,
// and its recipe's source keys.
std::expected<std::set<std::string_view>, Error> ReadKeys(const spec::ImageMapping& mapping,
                                                          const spec::ImageComponentRule& rule) {
  std::set<std::string_view> keys;
  if (const auto* recipe = spec::ImportOf(rule).recipe) {
    auto read = RecipeKeys(*recipe);
    if (!read) return std::unexpected(read.error());
    keys = std::move(*read);
  }
  for (const auto& param : mapping.params) {
    if (param.role != rule.role) continue;
    const auto visited =
        spec::VisitExpr(param.value, [&](const spec::Expr& e) -> std::expected<void, std::string> {
          if (e.kind == spec::ExprKind::kValue) keys.insert(e.name);
          return {};
        });
    if (!visited) return Bad("failed to inspect image mapping parameter expression");
  }
  for (const auto& requirement : mapping.requirements)
    if (requirement.role == rule.role && !requirement.key.empty()) keys.insert(requirement.key);
  return keys;
}

}  // namespace

bool IsImagePipeline(const Checkpoint& source) {
  return source.container == "diffusers" && spec::FindImageMapping(source.architecture) != nullptr;
}

namespace image_pipeline_detail {
std::expected<ComponentPlan, Error> PlanComponent(
    const Checkpoint& comp, std::span<const model::ImageTensor> expected_tensors,
    std::span<const std::string_view> ignored, const spec::ModelSpec& spec,
    std::vector<ComponentGroup> groups, std::span<const std::string_view> ignored_prefixes,
    std::span<const spec::RecipeExpansion::Tensor> recipe_inventory,
    std::span<const components::SpatialBuildOptions::Borrowed> lent,
    std::span<const std::string_view> import_folds) {
  if (comp.container != "safetensors" && comp.container != "gguf" && comp.container != "mlx" &&
      comp.container != "exl3" && comp.container != "pytorch_zip")
    return Bad("image component uses an unsupported source container", Rule::kContainer);
  if (!groups.empty() && groups.size() != expected_tensors.size())
    return Bad("component groups do not name every expected tensor", Rule::kConfig);
  struct PhysicalExtent {
    std::uint32_t file = 0;
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
  };
  std::vector<std::uint32_t> physical_files(comp.files.size());
  std::ranges::iota(physical_files, 0U);
  for (std::size_t i = 0; i < comp.files.size(); ++i) {
    for (std::size_t j = 0; j < i; ++j) {
      const auto& a = comp.files[i];
      const auto& b = comp.files[j];
      const bool aliases = (!a.path.empty() && a.path == b.path) ||
                           (a.inode != 0 && a.device == b.device && a.inode == b.inode);
      if (!aliases) continue;
      if (a.bytes != b.bytes || a.device != b.device || a.inode != b.inode)
        return Bad("aliased image source files disagree", Rule::kConfig);
      physical_files[i] = physical_files[j];
      break;
    }
  }
  std::vector<PhysicalExtent> source_extents;
  source_extents.reserve(comp.tensors.size());
  std::map<std::string_view, const Tensor*, std::less<>> source_names;
  for (std::size_t i = 0; i < comp.tensors.size(); ++i) {
    const auto& tensor = comp.tensors[i];
    if (tensor.name.empty() || !NoControlCharacters(tensor.name) ||
        !source_names.emplace(tensor.name, &tensor).second ||
        tensor.extent.file >= comp.files.size())
      return std::unexpected(
          Error{.rule = Rule::kBounds,
                .reason = "an image source tensor has an invalid or duplicate name/file",
                .file = tensor.extent.file,
                .kind = ItemKind::kTensor,
                .item = i});
    if (tensor.extent.offset > UINT64_MAX - tensor.extent.bytes ||
        tensor.extent.offset + tensor.extent.bytes > comp.files[tensor.extent.file].bytes)
      return std::unexpected(Error{.rule = Rule::kBounds,
                                   .reason = "an image source tensor extent exceeds its file",
                                   .file = tensor.extent.file,
                                   .kind = ItemKind::kTensor,
                                   .item = i});
    const auto source_bytes = SourcePartBytes(tensor);
    if (!source_bytes || *source_bytes != tensor.extent.bytes)
      return std::unexpected(
          Error{.rule = Rule::kContainer,
                .reason = "an image source tensor format disagrees with its extent",
                .file = tensor.extent.file,
                .kind = ItemKind::kTensor,
                .item = i});
    source_extents.push_back({.file = physical_files[tensor.extent.file],
                              .begin = tensor.extent.offset,
                              .end = tensor.extent.offset + tensor.extent.bytes});
  }
  std::ranges::sort(source_extents, [](const PhysicalExtent& a, const PhysicalExtent& b) {
    return a.file != b.file ? a.file < b.file : a.begin < b.begin;
  });
  for (std::size_t i = 1; i < source_extents.size(); ++i)
    if (source_extents[i].file == source_extents[i - 1].file &&
        source_extents[i].begin < source_extents[i - 1].end)
      return Bad("image source tensor extents overlap", Rule::kContainer);

  // Every tensor is one the stage reads or one its mapping leaves out by
  // name: another (an extra norm or bias of a variant) would run with
  // different math than the checkpoint's, as the LLM route refuses.
  constexpr std::string_view kExpertsStem = ".experts.";
  const auto is_stacked_expert = [&](std::size_t idx, const model::ImageTensor& need) {
    return idx < recipe_inventory.size() && recipe_inventory[idx].experts &&
           !source_names.contains(need.name) && need.name.contains(kExpertsStem);
  };
  const auto expert_source_name = [&](const std::string& canonical_name, std::uint64_t e) {
    const auto at = canonical_name.find(kExpertsStem);
    std::string expanded = canonical_name;
    expanded.insert(at + kExpertsStem.size(), std::to_string(e) + ".");
    return expanded;
  };
  std::vector<std::string> expanded_expert_names;
  std::size_t total_expanded = 0;
  for (std::size_t idx = 0; idx < expected_tensors.size(); ++idx) {
    const auto& need = expected_tensors[idx];
    if (is_stacked_expert(idx, need)) {
      if (need.shape.size() != 3 || need.shape[0] == 0)
        return Bad("a stacked expert image tensor must be rank 3 with positive expert count");
      if (need.shape[0] > std::numeric_limits<std::size_t>::max() ||
          __builtin_add_overflow(total_expanded, static_cast<std::size_t>(need.shape[0]),
                                 &total_expanded))
        return Bad("stacked expert image tensor name count overflows");
    }
  }
  expanded_expert_names.reserve(total_expanded);
  std::map<std::string_view, format::PartRole, std::less<>> read;
  for (std::size_t idx = 0; idx < expected_tensors.size(); ++idx) {
    const auto& need = expected_tensors[idx];
    if (is_stacked_expert(idx, need)) {
      for (std::uint64_t e = 0; e < need.shape[0]; ++e) {
        expanded_expert_names.push_back(expert_source_name(need.name, e));
        if (!read.emplace(expanded_expert_names.back(), need.part).second)
          return Bad("an image stage binds one physical source tensor more than once");
      }
    } else if (!read.emplace(need.name, need.part).second) {
      return Bad("an image stage binds one physical source tensor more than once");
    }
  }
  const auto logical_weight_name = [](std::string_view name, format::PartRole part) -> std::string {
    if (part == format::PartRole::kData || part == format::PartRole::kCodes)
      return std::string(name);
    for (std::string_view suffix :
         {".weight_scale_2", ".weight_scale_inv", ".weight_scale", ".weight_bias"}) {
      if (name.ends_with(suffix) && name.size() > suffix.size())
        return std::string(name.substr(0, name.size() - suffix.size())) + ".weight";
    }
    for (std::string_view suffix : {".suh", ".svh", ".mcg", ".mul1"}) {
      if (name.ends_with(suffix) && name.size() > suffix.size())
        return std::string(name.substr(0, name.size() - suffix.size())) + ".trellis";
    }
    return std::string(name);
  };
  for (std::size_t i = 0; i < comp.tensors.size(); ++i) {
    const std::string_view name = comp.tensors[i].name;
    const bool consumed =
        read.contains(name) || (comp.tensors[i].part != format::PartRole::kData &&
                                read.contains(logical_weight_name(name, comp.tensors[i].part)));
    const bool omitted = IgnoredTensor(ignored, ignored_prefixes, name);
    if (consumed && omitted)
      return std::unexpected(
          Error{.rule = Rule::kContainer,
                .reason = "an image mapping both reads and omits a source tensor",
                .file = comp.tensors[i].extent.file,
                .kind = ItemKind::kTensor,
                .item = i});
    if (consumed || omitted) continue;
    return std::unexpected(Error{.rule = Rule::kContainer,
                                 .reason = "a component tensor its image mapping neither reads "
                                           "nor leaves out",
                                 .file = comp.tensors[i].extent.file,
                                 .kind = ItemKind::kTensor,
                                 .item = i});
  }
  spec::Source canonical{.architecture = comp.architecture, .container = comp.container};
  canonical.tensors.reserve(expected_tensors.size());
  std::vector<CopyRoute> routes;
  routes.reserve(expected_tensors.size());
  std::vector<ComponentGroup> out_groups;
  if (!groups.empty()) out_groups.reserve(expected_tensors.size());
  std::map<std::string, std::vector<std::pair<std::string, format::PartRole>>, std::less<>>
      split_parts;
  std::uint64_t payload = 0;

  // The roles' declared squeezes, by the tensors they bind.
  std::map<std::string_view, components::ImportTransform, std::less<>> squeezes;
  for (const auto& stage : spec.stages)
    for (const auto& layer : stage.layers)
      for (const auto& ref : layer.components) {
        const auto* def = components::Find(ref.kind, ref.version);
        if (def == nullptr) continue;
        for (const auto& w : ref.weights) {
          const auto role = components::RoleIndex(*def, w.role);
          if (role && def->roles[*role].import_transform.squeeze_rank != 0 && w.stage.empty())
            squeezes.emplace(w.tensor, def->roles[*role].import_transform);
        }
      }
  std::vector<std::pair<std::string_view, std::size_t>> squeezed;
  std::vector<bool> routed(comp.tensors.size(), false);
  for (std::size_t idx = 0; idx < expected_tensors.size(); ++idx) {
    const auto& need = expected_tensors[idx];
    if (is_stacked_expert(idx, need)) {
      if (need.shape.size() != 3 || need.shape[0] == 0)
        return Bad("a stacked expert image tensor must be rank 3 with positive expert count");
      const std::uint64_t experts = need.shape[0];
      CopyRoute route;
      route.stacked.reserve(static_cast<std::size_t>(experts));
      format::TensorFormat stacked_format{};
      std::uint64_t per_expert_bytes = 0;
      for (std::uint64_t e = 0; e < experts; ++e) {
        const std::string expanded = expert_source_name(need.name, e);
        const auto source = source_names.find(expanded);
        const Tensor* found = source == source_names.end() ? nullptr : source->second;
        if (!found) return Bad("a component lacks an expert tensor its mapping names");
        const auto& shape = found->format.shape;
        if (shape.rank != 2 || shape.ne[0] != need.shape[2] || shape.ne[1] != need.shape[1])
          return Bad("a component expert tensor's shape is not its family's");
        const auto parts = format::PartsOf(found->format);
        if (!parts || parts->size() != 1 || found->part != format::PartRole::kData ||
            found->format.params != format::EncodingParams{} || found->format.stacked != 1 ||
            found->extent.bytes != (*parts)[0].bytes)
          return Bad("a component expert tensor has an inconsistent source format");
        if (found->scalar_fold || found->scalar_storage || found->affine_pack || found->csf)
          return Bad("a component expert tensor requires an unsupported source transform",
                     Rule::kUnsupported);
        if (e == 0) {
          stacked_format = found->format;
          stacked_format.shape.rank = 3;
          stacked_format.shape.ne[2] = experts;
          per_expert_bytes = found->extent.bytes;
        } else if (found->format.encoding != stacked_format.encoding ||
                   found->format.layout != stacked_format.layout ||
                   found->extent.bytes != per_expert_bytes) {
          return Bad("stacked expert tensors disagree in format or size");
        }
        const auto si = static_cast<std::uint32_t>(found - comp.tensors.data());
        routed[si] = true;
        route.stacked.emplace_back(si, found->extent);
        if (__builtin_add_overflow(payload, found->extent.bytes, &payload))
          return Bad("a component's payload exceeds 64-bit bounds", Rule::kBounds);
      }
      const auto stacked_parts = format::PartsOf(stacked_format);
      std::uint64_t expected_total = 0;
      if (!stacked_parts || stacked_parts->size() != 1 ||
          __builtin_mul_overflow(per_expert_bytes, experts, &expected_total) ||
          (*stacked_parts)[0].bytes != expected_total)
        return Bad("a stacked expert tensor has an inconsistent 3D format");
      canonical.tensors.push_back({.name = need.name,
                                   .format = stacked_format,
                                   .part = format::PartRole::kData,
                                   .experts = true});
      routes.push_back(std::move(route));
      if (!groups.empty()) out_groups.push_back(groups[idx]);
      continue;
    }
    const auto source = source_names.find(need.name);
    const Tensor* found = source == source_names.end() ? nullptr : source->second;
    if (!found) return Bad("a component lacks a tensor its mapping names");
    auto shape = found->format.shape;
    // A role's declared squeeze (components::ImportTransform): a source of
    // one more rank than the role's, one unit axis among the role's, is the
    // same bytes without it (HF's depthwise taps [channels, 1, taps]).
    if (shape.rank == need.shape.size() + 1 && squeezes.contains(need.name)) {
      const auto& t = squeezes.at(need.name);
      std::optional<std::size_t> axis;
      for (std::size_t d = 0; d < shape.rank && !axis; ++d)
        if (shape.rank == t.squeeze_rank && ((t.squeeze_axes >> d) & 1U) != 0 && shape.ne[d] == 1)
          axis = d;
      if (axis && found->format.layout == format::Layout::kDense) {
        for (std::size_t d = *axis; d + 1 < format::kMaxDims; ++d) shape.ne[d] = shape.ne[d + 1];
        shape.ne[format::kMaxDims - 1] = 1;
        --shape.rank;
        squeezed.emplace_back(need.name, *axis);
      }
    }
    if (shape.rank != need.shape.size())
      return Bad("a component tensor's rank is not its family's");
    for (std::size_t d = 0; d < need.shape.size(); ++d) {
      const std::uint64_t want_dim = need.shape[need.shape.size() - 1 - d];
      if (want_dim != 0 && shape.ne[d] != want_dim)
        return Bad("a component tensor's shape is not its family's");
    }
    const auto parts = format::PartsOf(found->format);
    if (parts && parts->size() > 1 &&
        ((found->format.layout == format::Layout::kSplit && need.name.ends_with(".weight")) ||
         (found->format.layout == format::Layout::kExl3Tiles && need.name.ends_with(".trellis"))) &&
        found->part == format::PartRole::kCodes && found->format.stacked == 1) {
      const std::size_t suf_len = need.name.ends_with(".trellis") ? 8 : 7;
      const std::string_view stem(need.name.data(), need.name.size() - suf_len);
      for (std::size_t pi = 0; pi < parts->size(); ++pi) {
        const auto& part_info = (*parts)[pi];
        const Tensor* part_tensor = nullptr;
        if (part_info.role == format::PartRole::kCodes) {
          part_tensor = found;
        } else if (part_info.role == format::PartRole::kBlockScales) {
          for (std::string_view suf : {".weight_scale", ".weight_scale_inv"}) {
            const auto it = source_names.find(std::string(stem) + std::string(suf));
            if (it != source_names.end()) {
              if (part_tensor)
                return Bad("a quantized component tensor has conflicting scale parts");
              part_tensor = it->second;
            }
          }
        } else if (part_info.role == format::PartRole::kTensorScale) {
          const auto it = source_names.find(std::string(stem) + ".weight_scale_2");
          if (it != source_names.end()) part_tensor = it->second;
        } else if (part_info.role == format::PartRole::kBiases) {
          const auto it = source_names.find(std::string(stem) + ".weight_bias");
          if (it != source_names.end()) part_tensor = it->second;
        } else if (part_info.role == format::PartRole::kInputSigns) {
          const auto it = source_names.find(std::string(stem) + ".suh");
          if (it != source_names.end()) part_tensor = it->second;
        } else if (part_info.role == format::PartRole::kOutputSigns) {
          const auto it = source_names.find(std::string(stem) + ".svh");
          if (it != source_names.end()) part_tensor = it->second;
        } else if (part_info.role == format::PartRole::kCodebookMarker) {
          for (std::string_view suf : {".mcg", ".mul1"}) {
            const auto it = source_names.find(std::string(stem) + std::string(suf));
            if (it != source_names.end()) {
              if (part_tensor)
                return Bad("a quantized component tensor has conflicting codebook markers");
              part_tensor = it->second;
            }
          }
        }
        if (!part_tensor || part_tensor->part != part_info.role ||
            part_tensor->format != found->format || part_tensor->extent.bytes != part_info.bytes)
          return Bad("a quantized component tensor's split parts are inconsistent");
        if (part_tensor->scalar_fold || part_tensor->scalar_storage || part_tensor->affine_pack ||
            part_tensor->csf)
          return Bad("a quantized component tensor requires an unsupported source transform",
                     Rule::kUnsupported);
        const std::string canonical_name =
            part_info.role == format::PartRole::kCodes ? need.name : part_tensor->name;
        canonical.tensors.push_back({.name = canonical_name,
                                     .format = found->format,
                                     .part = part_info.role,
                                     .experts = false});
        split_parts[need.name].emplace_back(canonical_name, part_info.role);
        const auto si = static_cast<std::uint32_t>(part_tensor - comp.tensors.data());
        routed[si] = true;
        routes.push_back({
            .source_tensor = si,
            .extent = part_tensor->extent,
            .readable = 0,
        });
        if (!groups.empty()) out_groups.push_back(groups[idx]);
        if (__builtin_add_overflow(payload, part_tensor->extent.bytes, &payload)) {
          return Bad("a component's payload exceeds 64-bit bounds", Rule::kBounds);
        }
      }
      continue;
    }
    if (!parts || parts->size() != 1 || found->part != format::PartRole::kData ||
        found->format.params != format::EncodingParams{} || found->format.stacked != 1 ||
        found->extent.bytes != (*parts)[0].bytes)
      return Bad("a component tensor has an inconsistent source format");
    if (found->scalar_fold || found->scalar_storage || found->affine_pack || found->csf)
      return Bad("a component tensor requires an unsupported source transform", Rule::kUnsupported);
    canonical.tensors.push_back({.name = need.name,
                                 .format = found->format,
                                 .part = format::PartRole::kData,
                                 .experts = false});
    const auto si = static_cast<std::uint32_t>(found - comp.tensors.data());
    routed[si] = true;
    routes.push_back({
        .source_tensor = si,
        .extent = found->extent,
        .readable = 0,
    });
    if (!groups.empty()) out_groups.push_back(groups[idx]);
    if (__builtin_add_overflow(payload, found->extent.bytes, &payload)) {
      return Bad("a component's payload exceeds 64-bit bounds", Rule::kBounds);
    }
  }
  for (std::size_t i = 0; i < comp.tensors.size(); ++i) {
    if (comp.tensors[i].part != format::PartRole::kData && !routed[i] &&
        !IgnoredTensor(ignored, ignored_prefixes, comp.tensors[i].name))
      return std::unexpected(Error{.rule = Rule::kContainer,
                                   .reason = "a quantized component tensor has an unconsumed part",
                                   .file = comp.tensors[i].extent.file,
                                   .kind = ItemKind::kTensor,
                                   .item = i});
  }
  // The effective spec: the given one, or (when the importer folds a derived
  // parameter) a copy whose stage carries the fold and whose components'
  // governing flags are cleared.
  spec::ModelSpec folded_spec;
  bool folded = false;
  std::vector<PlannedPartFold> planned_folds;
  // Per-channel parameters every role of which reads them as F32 only (norm
  // scales: components::WeightRole::f32_read) widen once here, exactly, as the
  // LLM route's WidenUndeclaredParameters does, instead of converting at every
  // step (RE-088). The working set is one TensorAssembly per canonical tensor,
  // paid by ImagePipelineBound (kWidenWorkBytes a tensor). A parameter a
  // component derives from its stored value (a role's DerivedValue: a
  // relative attention's softplus scale) is folded here first, at the route,
  // and recorded (FoldDerivedParameters; the stage carries the fold).
  {
    std::vector<TensorAssembly> outputs;
    outputs.reserve(canonical.tensors.size());
    for (std::size_t i = 0; i < canonical.tensors.size(); ++i)
      outputs.push_back(
          {.name = canonical.tensors[i].name,
           .format = canonical.tensors[i].format,
           .parts = {{.part = canonical.tensors[i].part,
                      .kind = PartAssemblyKind::kCopy,
                      .sources = {routes[i].stacked.empty() ? routes[i].source_tensor
                                                            : routes[i].stacked.front().first}}}});
    std::vector<AppliedParameterFold> applied;
    for (const auto& stage : spec.stages) {
      if (import_folds.empty()) break;
      auto more = FoldDerivedParameters(stage, outputs, import_folds);
      if (!more) return std::unexpected(more.error());
      applied.insert(applied.end(), std::make_move_iterator(more->begin()),
                     std::make_move_iterator(more->end()));
    }
    std::vector<std::uint32_t> widened;
    for (const auto& stage : spec.stages) {
      auto more = WidenUndeclaredParameters(stage, comp.tensors, outputs);
      if (!more) return std::unexpected(more.error());
      widened.insert(widened.end(), more->begin(), more->end());
    }
    for (const auto& a : applied) {
      for (const std::uint32_t o : a.outputs) widened.push_back(o);
      canonical.folds.push_back(a.fold);
      planned_folds.push_back({a.fold, a.outputs});
    }
    for (const std::uint32_t o : widened) {
      if (!routes[o].stacked.empty()) return Bad("cannot widen a stacked expert component tensor");
      const auto parts = format::PartsOf(outputs[o].format);
      const auto data = parts ? parts->Find(format::PartRole::kData) : std::nullopt;
      if (!data) return Bad("a widened component tensor has no data part");
      routes[o].source_encoding = canonical.tensors[o].format.encoding;
      routes[o].fold = outputs[o].fold.value_or(ScalarFold::kIdentity);
      routes[o].readable = data->readable;
      canonical.tensors[o].format = outputs[o].format;
    }
    if (!applied.empty()) {
      std::ranges::sort(canonical.folds);
      folded_spec = spec;
      folded = true;
      for (auto& stage : folded_spec.stages) {
        std::string_view missing;
        spec::EachComponent(stage, [&](spec::ComponentRef& ref, const std::string&) {
          if (!missing.empty()) return;
          const auto* def = components::Find(ref.kind, ref.version);
          if (def == nullptr) {
            missing = "a folded component is absent from the catalog";
            return;
          }
          for (const auto& w : ref.weights) {
            const auto role = components::RoleIndex(*def, w.role);
            if (!role) continue;
            const auto& derived = def->roles[*role].derived;
            if (derived.fold.empty() || std::ranges::none_of(applied, [&](const auto& a) {
                  return a.fold == derived.fold;
                }))
              continue;
            // Erase only a true flag (folded); an explicit false opt-out stays so
            // FoldTensors / ValidateFoldReceipts continue to exclude that role.
            std::erase_if(ref.params, [&](const spec::Param& p) {
              return p.name == derived.flag && std::holds_alternative<bool>(p.value) &&
                     std::get<bool>(p.value);
            });
          }
        });
        if (!missing.empty()) return Bad(missing);
        for (const auto& a : applied) stage.folds.push_back(a.fold);
        std::ranges::sort(stage.folds);
        const auto [first, last] = std::ranges::unique(stage.folds);
        stage.folds.erase(first, last);
      }
      spec::Canonicalize(folded_spec);
    }
  }
  // Expand single-part kData weight bindings in the stage spec to match
  // multi-part split quantized tensors (e.g. weight-only per-row FP8 codes +
  // block_scales) admitted into canonical.tensors.
  if (!split_parts.empty()) {
    if (!folded) {
      folded_spec = spec;
      folded = true;
    }
    for (auto& stage : folded_spec.stages) {
      spec::EachComponent(stage, [&](spec::ComponentRef& ref, const std::string&) {
        std::vector<spec::WeightBinding> expanded;
        expanded.reserve(ref.weights.size() * 2);
        for (const auto& w : ref.weights) {
          const auto it =
              w.part == format::PartRole::kData ? split_parts.find(w.tensor) : split_parts.end();
          if (it == split_parts.end()) {
            expanded.push_back(w);
            continue;
          }
          for (const auto& [part_name, part_role] : it->second) {
            spec::WeightBinding wb = w;
            wb.tensor = part_name;
            wb.part = part_role;
            expanded.push_back(std::move(wb));
          }
        }
        ref.weights = std::move(expanded);
      });
    }
    spec::Canonicalize(folded_spec);
  }
  const spec::ModelSpec& effective = folded ? folded_spec : spec;
  // The squeezed tensors' canonical shapes, after any widening (which
  // compares the source's own).
  for (const auto& [name, axis] : squeezed) {
    const auto at = std::ranges::find(canonical.tensors, name, &spec::SourceTensor::name);
    auto& shape = at->format.shape;
    for (std::size_t e = axis; e + 1 < format::kMaxDims; ++e) shape.ne[e] = shape.ne[e + 1];
    shape.ne[format::kMaxDims - 1] = 1;
    --shape.rank;
  }
  std::set<std::pair<std::string_view, format::PartRole>> checked_source_shapes;
  for (const auto& contract : recipe_inventory) {
    if (contract.source_dims.empty()) continue;
    if (!checked_source_shapes.emplace(contract.name, contract.part).second)
      return Bad("a recipe repeats an exact raw source-dimension contract");
    const auto binding = read.find(contract.name);
    if (binding == read.end() || binding->second != contract.part)
      return Bad("a raw source-dimension contract has no unique physical tensor binding");
    const auto source = source_names.find(contract.name);
    if (source == source_names.end() || source->second->part != contract.part)
      return Bad("a raw source-dimension contract has no source tensor");
    const auto* found = source->second;
    if (found->dims != contract.source_dims)
      return Bad("a source tensor's raw header dimensions differ from its recipe contract");
  }
  // A typed stage's borrowed bindings (a decision head's lexical rows)
  // validate against the lending stage's tensors (components::WithBorrowed).
  if (!lent.empty()) {
    auto view = components::WithBorrowed(effective, canonical.tensors, lent);
    if (!view) return Bad("a component's borrowed binding names no lent row table");
    if (auto valid = components::ValidateSpec(view->spec, view->tensors,
                                              components::ValidationPurpose::kImport);
        !valid)
      return Bad("a component's spec does not bind its own and lent tensors");
  } else if (auto valid = components::ValidateSpec(effective, canonical.tensors,
                                                   components::ValidationPurpose::kImport);
             !valid) {
    return std::unexpected(Error{.rule = Rule::kConfig,
                                 .reason = "a component's spec does not bind its tensors",
                                 .detail = ErrorDetail(valid.error())});
  }
  return ComponentPlan{
      .checkpoint = comp,
      .canonical = std::move(canonical),
      .spec = effective,
      .routes = std::move(routes),
      .payload_bytes = payload,
      .groups = std::move(out_groups),
      .folds = std::move(planned_folds),
  };
}

}  // namespace image_pipeline_detail

std::expected<ComponentPlan, Error> PlanSpatialComponent(const Checkpoint& component,
                                                         const spec::Mapping& mapping,
                                                         std::uint64_t metadata_bytes) {
  if (mapping.stage_recipe == nullptr || mapping.stage.empty() ||
      mapping.role != mapping.stage_recipe->role || mapping.stage != mapping.stage_recipe->name)
    return Bad("configured spatial component mapping has no matching stage recipe",
               Rule::kUnsupported);
  if (auto valid = spec::ValidateMapping(mapping); !valid)
    return Bad("configured spatial component mapping is invalid", Rule::kConfig);
  if (!spec::SupportsSource(mapping, component.architecture, component.container))
    return Bad("configured spatial component mapping does not accept this source",
               Rule::kContainer);
  if (metadata_bytes == 0)
    return Bad("configured spatial component has no metadata budget", Rule::kBounds);
  auto read = RecipeKeys(*mapping.stage_recipe);
  if (!read) return std::unexpected(read.error());
  if (mapping.paired_encoder) {
    auto keys = RecipeKeys(*mapping.paired_encoder);
    if (!keys) return std::unexpected(keys.error());
    read->merge(*keys);
  }
  if (auto classified =
          ClassifyComponentConfig(component, *read, mapping.auxiliary, mapping.null_semantics);
      !classified)
    return std::unexpected(classified.error());

  const spec::ModelSpec family{};
  // A parameter read from a one-element tensor (a GGUF mmproj's clamp
  // bounds, RecipeParam::tensor_value): its F32, F16 or BF16 value.
  const TensorValueReader read_value = [&](const Tensor& t) -> std::expected<double, std::string> {
    const auto encoding = t.format.encoding;
    std::size_t bytes = 0;
    if (encoding == format::Encoding::kF32)
      bytes = 4;
    else if (encoding == format::Encoding::kF16 || encoding == format::Encoding::kBF16)
      bytes = 2;
    if (bytes == 0 || t.extent.bytes != bytes)
      return std::unexpected(std::format("tensor value '{}' is not one F32, F16 or BF16", t.name));
    std::array<std::byte, 4> raw{};
    if (auto read = component.Read(t.extent, 0, std::span(raw).first(bytes)); !read)
      return std::unexpected(read.error().ToString());
    std::uint32_t bits = 0;
    if (encoding == format::Encoding::kF32) {
      std::memcpy(&bits, raw.data(), 4);
      return static_cast<double>(std::bit_cast<float>(bits));
    }
    std::uint16_t half = 0;
    std::memcpy(&half, raw.data(), 2);
    if (encoding == format::Encoding::kBF16)
      return static_cast<double>(std::bit_cast<float>(std::uint32_t{half} << 16U));
    return static_cast<double>(static_cast<float>(std::bit_cast<_Float16>(half)));
  };
  auto expanded =
      ExpandStageRecipe(*mapping.stage_recipe, family, metadata_bytes, component.metadata,
                        component.tensors, component.container, &read_value);
  if (!expanded)
    return std::unexpected(Error{.rule = Rule::kConfig,
                                 .reason = "cannot expand configured spatial component recipe",
                                 .detail = ErrorDetail(expanded.error())});
  spec::ModelSpec component_spec{.pipeline = spec::PipelineKind::kImage,
                                 .stages = {std::move(expanded->stage)}};
  if (mapping.paired_encoder) {
    auto paired =
        ExpandStageRecipe(*mapping.paired_encoder, family, metadata_bytes, component.metadata,
                          component.tensors, component.container, &read_value);
    if (!paired) return Bad("cannot expand paired encoder", Rule::kConfig);
    component_spec.stages.push_back(std::move(paired->stage));
    expanded->tensors.append_range(std::move(paired->tensors));
    expanded->value_tensors.append_range(std::move(paired->value_tensors));
  }
  std::vector<model::ImageTensor> tensors;
  std::vector<ComponentGroup> groups;
  tensors.reserve(expanded->tensors.size());
  groups.reserve(expanded->tensors.size());
  for (const auto& tensor : expanded->tensors) {
    tensors.push_back(
        {.name = tensor.name, .dtype = {}, .shape = tensor.shape, .part = tensor.part});
    auto group_kind = ComponentGroup::Kind::kGlobal;
    if (tensor.group == spec::RecipeGroupKind::kTable)
      group_kind = ComponentGroup::Kind::kTable;
    else if (tensor.group == spec::RecipeGroupKind::kLayer)
      group_kind = ComponentGroup::Kind::kLayer;
    groups.push_back({.kind = group_kind, .layer = tensor.layer});
  }
  spec::Canonicalize(component_spec);
  // The tensors read as parameter values are consumed, not stored.
  std::vector<std::string_view> consumed(mapping.ignored_tensors.begin(),
                                         mapping.ignored_tensors.end());
  for (const auto& name : expanded->value_tensors) consumed.push_back(name);
  // The folds the mapping has the importer apply to this source's container
  // (FoldRule::imported): a role's derived value stored in place of the raw
  // one, recorded in the artifact.
  std::vector<std::string_view> import_folds;
  for (const auto& rule : mapping.folds)
    if (rule.imported && rule.container == component.container) import_folds.push_back(rule.fold);
  auto plan = image_pipeline_detail::PlanComponent(
      component, tensors, consumed, component_spec, std::move(groups),
      mapping.ignored_tensor_prefixes, expanded->tensors, {}, import_folds);
  if (!plan) return std::unexpected(plan.error());
  plan->mapping_architecture = std::string(mapping.architecture);
  plan->mapping_version = mapping.version;
  return plan;
}

namespace {
// Planning consumes the same family and parsed file receipts whose
// allocations were counted; it never reopens a JSON source after funding.
std::expected<NormalizationCost, Error> ImagePipelineBoundImpl(
    const Checkpoint& source, NormalizationLimits limits,
    std::optional<std::expected<spec::ModelSpec, Error>>& prepared_family,
    std::vector<SourceFile>& prepared_files) {
  if (!IsImagePipeline(source)) {
    return Bad("not a diffusers pipeline with an image mapping", Rule::kContainer);
  }
  const auto& mapping = *spec::FindImageMapping(source.architecture);
  std::uint64_t total_payload = 0;
  for (const auto& comp : source.components) {
    const auto rule =
        std::ranges::find(mapping.components, comp.role, &spec::ImageComponentRule::role);
    const auto parts =
        rule != mapping.components.end() ? spec::ImportOf(*rule) : spec::ComponentImport{};
    const bool visual_ignored = std::ranges::any_of(
        parts.ignored_tensor_prefixes, [](std::string_view p) { return p == "model.visual."; });
    const bool keep_vision = rule != mapping.components.end() && TextEncoderRule(*rule) &&
                             !visual_ignored &&
                             std::ranges::any_of(comp.tensors, [](const Tensor& t) {
                               return t.name == "model.visual.patch_embed.proj.weight";
                             });
    const bool keep_vae_enc =
        rule != mapping.components.end() && rule->stage_role == spec::StageRole::kVae &&
        (comp.architecture == "AutoencoderKLQwenImage21" || comp.architecture == "qwen_image_vae" ||
         comp.architecture == "AutoencoderKLMiniMaxH3") &&
        std::ranges::any_of(comp.tensors,
                            [](const Tensor& t) { return t.name == "encoder.conv_in.weight"; }) &&
        std::ranges::any_of(comp.tensors,
                            [](const Tensor& t) { return t.name == "quant_conv.weight"; });
    const std::span<const std::string_view> prefixes = (keep_vision || keep_vae_enc)
                                                           ? std::span<const std::string_view>{}
                                                           : parts.ignored_tensor_prefixes;
    for (const auto& t : comp.tensors) {
      if (IgnoredTensor(parts.ignored_tensors, prefixes, t.name)) continue;
      if (__builtin_add_overflow(total_payload, t.extent.bytes, &total_payload)) {
        return Bad("image pipeline payload exceeds 64-bit bounds", Rule::kBounds);
      }
    }
  }
  // Pay all source-derived storage before Family copies config values or
  // reads a mapped JSON file. Ignored weights still live in each returned
  // checkpoint, and provenance can contain arbitrarily large strings/lists.
  // This walk borrows source storage and performs no source-sized allocations.
  std::uint64_t metadata_bytes = 65536;
  bool funded = metadata_bytes <= limits.metadata_bytes;
  const auto charge = [&](std::uint64_t count, std::uint64_t each = 1) {
    std::uint64_t bytes = 0;
    if (__builtin_mul_overflow(count, each, &bytes) ||
        __builtin_add_overflow(metadata_bytes, bytes, &metadata_bytes) ||
        metadata_bytes > limits.metadata_bytes)
      funded = false;
    return funded;
  };
  const auto inventory = [&](const Checkpoint& checkpoint) {
    if (!charge(sizeof(Checkpoint)) ||
        !charge(checkpoint.role.size() + checkpoint.container.size() +
                    checkpoint.architecture.size() + checkpoint.quantization.size(),
                2))
      return false;
    for (const auto& entry : checkpoint.metadata) {
      // A checkpoint copy, ValuesOf's growing table and value payload, and
      // the family evaluator's temporary values. String-list provenance is
      // copied even though ValuesOf does not interpret it.
      if (!charge(sizeof(MetaEntry) + sizeof(spec::SourceValue), 4) ||
          !charge(entry.key.size() + 1, 4))
        return false;
      std::visit(
          [&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::string>) {
              (void)charge(value.size() + 1, 4);
            } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
              if (!charge(value.size(), 4 * sizeof(std::string))) return;
              for (const auto& text : value)
                if (!charge(text.size() + 1, 4)) return;
            } else if constexpr (std::is_same_v<T, std::vector<std::int64_t>> ||
                                 std::is_same_v<T, std::vector<double>>) {
              (void)charge(value.size(), 4 * sizeof(typename T::value_type));
            }
          },
          entry.value);
      if (!funded) return false;
    }
    for (const auto& tensor : checkpoint.tensors)
      if (!charge(2048) || !charge(tensor.name.size() + 1, 4) ||
          !charge(tensor.dims.size(), 2 * sizeof(std::uint64_t)))
        return false;
    for (const auto& file : checkpoint.files)
      if (!charge(sizeof(SourceFile) + 64, 2) || !charge(file.name.size() + 1, 2) ||
          !charge(file.path.native().size() + 1, (4 * sizeof(std::filesystem::path)) + 64))
        return false;
    for (const auto& skipped : checkpoint.skipped_tensors)
      if (!charge(sizeof(SkippedTensor) + 64) || !charge(skipped.name.size() + 1)) return false;
    for (const auto& skipped : checkpoint.skipped)
      if (!charge(sizeof(SkippedFile) + 64) || !charge(skipped.name.size() + 1)) return false;
    return funded;
  };
  if (!inventory(source))
    return Bad("image pipeline source metadata exceeds normalization limits", Rule::kBounds);
  for (const auto& comp : source.components) {
    if (!comp.components.empty()) return Bad("an image component contains nested checkpoints");
    if (!inventory(comp))
      return Bad("image pipeline source metadata exceeds normalization limits", Rule::kBounds);
  }
  for (const auto& file : source.files) {
    const bool read = std::ranges::any_of(mapping.params,
                                          [&](const auto& rule) {
                                            return !rule.file.empty() && rule.file == file.name;
                                          }) ||
                      std::ranges::any_of(mapping.requirements, [&](const auto& rule) {
                        return !rule.file.empty() && rule.file == file.name;
                      });
    if (!read) continue;
    if (file.bytes > kMaxPipelineFileBytes)
      return Bad("a mapped image pipeline file exceeds the reader bound", Rule::kBounds);
    const auto parsing = base::json::ParseWorkingBytesBound(static_cast<std::size_t>(file.bytes));
    // Pay text and JSON tables before opening it. FileValues then counts
    // the actual flattened keys and payloads before materializing them.
    if (!parsing || !charge(*parsing) || !charge(file.bytes))
      return Bad("image pipeline file parsing exceeds normalization limits", Rule::kBounds);
  }
  std::uint64_t work_units = metadata_bytes;
  const bool all_mapped_present = std::ranges::all_of(mapping.components, [&](const auto& rule) {
    return FindComponent(source, rule.role) != nullptr;
  });
  if (all_mapped_present && !source.files.empty()) {
    std::vector<SourceFile> pipeline_files = source.files;
    std::uint64_t file_metadata = 0;
    auto family = Family(source, mapping, pipeline_files, limits.metadata_bytes - metadata_bytes,
                         file_metadata);
    if (!charge(file_metadata))
      return Bad("image pipeline file metadata exceeds normalization limits", Rule::kBounds);
    if (!family && family.error().rule == Rule::kBounds) return std::unexpected(family.error());
    work_units = metadata_bytes;
    if (family) {
      const auto preflight_recipe = [&](const spec::StageRecipe& stage_recipe,
                                        const Checkpoint& comp) -> std::expected<void, Error> {
        auto preflight = PreflightStageRecipe(stage_recipe, *family, limits.metadata_bytes,
                                              comp.metadata, comp.tensors, comp.container);
        if (!preflight) {
          return Bad("image stage recipe exceeds the metadata budget", Rule::kBounds);
        }
        std::uint64_t recipe_work = 0;
        std::uint64_t key_bytes = 0;
        for (const auto& entry : comp.metadata)
          if (__builtin_add_overflow(key_bytes,
                                     static_cast<std::uint64_t>(entry.key.size()) +
                                         preflight->max_source_key_bytes + 1,
                                     &key_bytes))
            return Bad("image pipeline source-key work bound overflows", Rule::kBounds);
        if (__builtin_mul_overflow(key_bytes, preflight->source_value_lookups, &key_bytes) ||
            __builtin_add_overflow(work_units, key_bytes, &work_units))
          return Bad("image pipeline source-key work bound overflows", Rule::kBounds);
        if (__builtin_add_overflow(preflight->visited_steps, preflight->tensor_bindings,
                                   &recipe_work) ||
            __builtin_add_overflow(recipe_work, preflight->expansion_work, &recipe_work))
          return Bad("image pipeline recipe bound overflows", Rule::kBounds);
        if (__builtin_add_overflow(metadata_bytes, preflight->metadata_bytes, &metadata_bytes) ||
            __builtin_add_overflow(work_units, recipe_work, &work_units)) {
          return Bad("image pipeline recipe bound overflows", Rule::kBounds);
        }
        return {};
      };
      for (const auto& rule : mapping.components) {
        const auto* comp = FindComponent(source, rule.role);
        if (TextEncoderRule(rule)) {
          // Its spec's mapping bound, as ImageTextSpec pays it.
          const auto profile = spec::ImageProfileOf(*family, mapping);
          if (!profile) return Bad("the family spec does not read back");
          const auto text_bound = spec::ImageTextSpecBound(profile->text);
          if (!text_bound) return Bad("cannot bound the text encoder's spec", Rule::kBounds);
          if (!charge(*text_bound))
            return Bad("image pipeline text spec exceeds normalization limits", Rule::kBounds);
          const auto tensors = model::TextEncoderTensors(profile->text, mapping.names.text);
          if (!spec::ImageTextSpecBound(profile->text, tensors))
            return Bad("the text encoder's source descriptors exceed their bound", Rule::kBounds);
          if (__builtin_add_overflow(work_units, std::uint64_t{tensors.size()}, &work_units))
            return Bad("image pipeline recipe bound overflows", Rule::kBounds);
          if (comp != nullptr) {
            const auto parts = spec::ImportOf(rule);
            const bool visual_ignored =
                std::ranges::any_of(parts.ignored_tensor_prefixes,
                                    [](std::string_view p) { return p == "model.visual."; });
            const bool has_vision =
                !visual_ignored && std::ranges::any_of(comp->tensors, [](const Tensor& t) {
                  return t.name == "model.visual.patch_embed.proj.weight";
                });
            if (has_vision) {
              const auto vis = model::VisionTowerTensors(model::ImageVisionTowerProfile{});
              if (__builtin_add_overflow(work_units, std::uint64_t{vis.size()}, &work_units))
                return Bad("image pipeline recipe bound overflows", Rule::kBounds);
            }
          }
          continue;
        }
        const auto* recipe = spec::ImportOf(rule).recipe;
        if (recipe == nullptr) {
          return Bad("an image component has no mapping-owned stage recipe");
        }
        if (comp == nullptr) continue;
        if (auto ok = preflight_recipe(*recipe, *comp); !ok) return std::unexpected(ok.error());
        const bool has_vae_enc =
            rule.stage_role == spec::StageRole::kVae &&
            std::ranges::any_of(
                comp->tensors,
                [](const Tensor& t) { return t.name == "encoder.conv_in.weight"; }) &&
            std::ranges::any_of(comp->tensors,
                                [](const Tensor& t) { return t.name == "quant_conv.weight"; });
        if (has_vae_enc && (comp->architecture == "AutoencoderKLQwenImage21" ||
                            comp->architecture == "qwen_image_vae")) {
          const auto profile = spec::ImageProfileOf(*family, mapping);
          if (!profile) return Bad("the family spec does not read back");
          model::ImageVaeEncoderProfile enc_profile;
          enc_profile.z_dim = profile->vae.z_dim;
          enc_profile.dim_mult = profile->vae.dim_mult;
          enc_profile.res_blocks = profile->vae.res_blocks;
          const auto enc = model::VaeEncoderTensors(enc_profile);
          if (__builtin_add_overflow(work_units, std::uint64_t{enc.size()}, &work_units))
            return Bad("image pipeline recipe bound overflows", Rule::kBounds);
        }
        if (has_vae_enc && comp->architecture == "AutoencoderKLMiniMaxH3") {
          if (auto ok = preflight_recipe(spec::mappings::MiniMaxH3VaeEncoderRecipe(), *comp); !ok)
            return std::unexpected(ok.error());
        }
      }
    }
    prepared_family = std::move(family);
    prepared_files = std::move(pipeline_files);
  }
  for (const auto& comp : source.components) {
    // PlanComponent's ordered name indexes and raw-contract lookups. File
    // aliases still compare paths pairwise, bounded independently of names.
    std::uint64_t max_name = 0;
    std::uint64_t max_path = 0;
    std::uint64_t bytes = 0;
    for (const auto& tensor : comp.tensors)
      max_name = std::max(max_name, static_cast<std::uint64_t>(tensor.name.size()));
    for (const auto& file : comp.files)
      max_path = std::max(max_path, static_cast<std::uint64_t>(file.path.native().size()));
    // PlanComponent's widening pass: an assembly, its name copies and the
    // name and reading maps' nodes for each tensor.
    if (__builtin_mul_overflow(static_cast<std::uint64_t>(comp.tensors.size()),
                               kWidenWorkBytes + (8 * (max_name + 1)), &bytes) ||
        __builtin_add_overflow(metadata_bytes, bytes, &metadata_bytes))
      return Bad("image pipeline widening work bound overflows", Rule::kBounds);
    const auto depth = static_cast<std::uint64_t>(std::bit_width(comp.tensors.size())) + 1;
    if (__builtin_mul_overflow(static_cast<std::uint64_t>(comp.tensors.size()), 16 * depth,
                               &bytes) ||
        __builtin_mul_overflow(bytes, max_name + 1, &bytes) ||
        __builtin_add_overflow(work_units, bytes, &work_units) ||
        __builtin_mul_overflow(static_cast<std::uint64_t>(comp.files.size()),
                               static_cast<std::uint64_t>(comp.files.size()), &bytes) ||
        __builtin_mul_overflow(bytes, max_path + 32, &bytes) ||
        __builtin_add_overflow(work_units, bytes, &work_units))
      return Bad("image pipeline name-index work bound overflows", Rule::kBounds);
  }
  if (metadata_bytes > limits.metadata_bytes || work_units > limits.work_units) {
    return Bad("image pipeline exceeds normalization limits", Rule::kBounds);
  }
  return NormalizationCost{
      .metadata_bytes = metadata_bytes,
      .work_units = work_units,
      .payload_bytes = total_payload,
  };
}

}  // namespace

std::expected<NormalizationCost, Error> ImagePipelineBound(const Checkpoint& source,
                                                           NormalizationLimits limits) {
  std::optional<std::expected<spec::ModelSpec, Error>> family;
  std::vector<SourceFile> files;
  return ImagePipelineBoundImpl(source, limits, family, files);
}

std::expected<ImagePipelinePlan, Error> PlanImagePipeline(const Checkpoint& source,
                                                          NormalizationLimits limits) {
  std::optional<std::expected<spec::ModelSpec, Error>> prepared_family;
  std::vector<SourceFile> pipeline_files;
  auto bound = ImagePipelineBoundImpl(source, limits, prepared_family, pipeline_files);
  if (!bound) return std::unexpected(bound.error());
  const auto& mapping = *spec::FindImageMapping(source.architecture);
  std::set<std::string_view> mapped_roles;
  for (const auto& component : source.components) {
    if (!mapped_roles.insert(component.role).second)
      return Bad("an image source repeats a physical component role");
    if (!std::ranges::contains(mapping.components, component.role,
                               &spec::ImageComponentRule::role) &&
        !std::ranges::contains(mapping.ignored_components, component.role))
      return Bad("the image source contains a component role its mapping does not account for");
  }
  if (!prepared_family) return Bad("the pipeline lacks its mapped components or files");
  auto family = std::move(*prepared_family);
  if (!family) return std::unexpected(family.error());
  const auto profile = spec::ImageProfileOf(*family, mapping);
  if (!profile) return Bad("the family spec does not read back");

  ImagePipelinePlan out;
  out.files = std::move(pipeline_files);
  out.components.reserve(mapping.components.size());
  for (const auto& rule : mapping.components) {
    const auto* comp = FindComponent(source, rule.role);
    if (comp == nullptr) return Bad("the pipeline lacks a component its mapping names");
    if (!std::ranges::contains(rule.containers, comp->container))
      return Bad("an image component uses a container its mapping does not allow",
                 Rule::kContainer);
    const auto parts = spec::ImportOf(rule);
    auto read = ReadKeys(mapping, rule);
    if (!read) return std::unexpected(read.error());
    if (auto classified = ClassifyComponentConfig(*comp, *read, parts.auxiliary, parts.null_keys);
        !classified)
      return std::unexpected(classified.error());
    if (TextEncoderRule(rule)) {
      auto tensors = model::TextEncoderTensors(profile->text, mapping.names.text);
      auto text_spec = spec::ImageTextSpec(profile->text, 1, 0, tensors);
      if (!text_spec) return Bad("cannot build the text encoder's spec");
      auto groups = TextEncoderGroups(tensors);
      const bool visual_ignored = std::ranges::any_of(
          parts.ignored_tensor_prefixes, [](std::string_view p) { return p == "model.visual."; });
      const bool has_vision =
          !visual_ignored && std::ranges::any_of(comp->tensors, [](const Tensor& t) {
            return t.name == "model.visual.patch_embed.proj.weight";
          });
      std::span<const std::string_view> ignored_prefixes = parts.ignored_tensor_prefixes;
      if (has_vision) {
        auto vis = model::VisionTowerTensors(model::ImageVisionTowerProfile{});
        groups.reserve(groups.size() + vis.size());
        for (std::size_t i = 0; i < vis.size(); ++i) {
          groups.push_back({.kind = ComponentGroup::Kind::kGlobal, .layer = 0});
        }
        tensors.insert(tensors.end(), std::make_move_iterator(vis.begin()),
                       std::make_move_iterator(vis.end()));
        ignored_prefixes = {};
      }
      auto plan = image_pipeline_detail::PlanComponent(*comp, tensors, parts.ignored_tensors,
                                                       text_spec->spec, std::move(groups),
                                                       ignored_prefixes, {});
      if (!plan) return std::unexpected(plan.error());
      plan->mapping_architecture = std::string(mapping.architecture);
      plan->mapping_version = mapping.version;
      if (__builtin_add_overflow(out.payload_bytes, plan->payload_bytes, &out.payload_bytes)) {
        return Bad("image pipeline payload exceeds 64-bit bounds", Rule::kBounds);
      }
      out.components.push_back(std::move(*plan));
      continue;
    }
    if (parts.recipe == nullptr) {
      return Bad("an image component has no mapping-owned stage recipe");
    }
    auto expanded = ExpandStageRecipe(*parts.recipe, *family, limits.metadata_bytes, comp->metadata,
                                      comp->tensors, comp->container);
    if (!expanded) return Bad("cannot expand the mapping's component stage recipe");
    std::vector<model::ImageTensor> expected_tensors;
    std::vector<ComponentGroup> groups;
    expected_tensors.reserve(expanded->tensors.size());
    groups.reserve(expanded->tensors.size());
    for (auto& tensor : expanded->tensors) {
      expected_tensors.push_back(
          {.name = tensor.name, .dtype = {}, .shape = tensor.shape, .part = tensor.part});
      auto group_kind = ComponentGroup::Kind::kGlobal;
      if (tensor.group == spec::RecipeGroupKind::kTable)
        group_kind = ComponentGroup::Kind::kTable;
      else if (tensor.group == spec::RecipeGroupKind::kLayer)
        group_kind = ComponentGroup::Kind::kLayer;
      groups.push_back({.kind = group_kind, .layer = tensor.layer});
    }
    std::vector<std::string_view> ignored_tensors(parts.ignored_tensors.begin(),
                                                  parts.ignored_tensors.end());
    std::span<const std::string_view> ignored_prefixes = parts.ignored_tensor_prefixes;
    if (rule.stage_role == spec::StageRole::kVae &&
        (comp->architecture == "AutoencoderKLQwenImage21" ||
         comp->architecture == "qwen_image_vae")) {
      const bool has_enc =
          std::ranges::any_of(comp->tensors,
                              [](const Tensor& t) { return t.name == "encoder.conv_in.weight"; }) &&
          std::ranges::any_of(comp->tensors,
                              [](const Tensor& t) { return t.name == "quant_conv.weight"; });
      if (has_enc) {
        model::ImageVaeEncoderProfile enc_profile;
        enc_profile.z_dim = profile->vae.z_dim;
        enc_profile.dim_mult = profile->vae.dim_mult;
        enc_profile.res_blocks = profile->vae.res_blocks;
        auto enc = model::VaeEncoderTensors(enc_profile);
        groups.reserve(groups.size() + enc.size());
        for (std::size_t i = 0; i < enc.size(); ++i) {
          groups.push_back({.kind = ComponentGroup::Kind::kGlobal, .layer = 0});
        }
        expected_tensors.insert(expected_tensors.end(), std::make_move_iterator(enc.begin()),
                                std::make_move_iterator(enc.end()));
        ignored_tensors.emplace_back("encoder.down_blocks.{layer}.downsampler.time_conv.weight");
        ignored_tensors.emplace_back("encoder.down_blocks.{layer}.downsampler.time_conv.bias");
        ignored_prefixes = {};
      }
    }
    std::vector<spec::RecipeExpansion::Tensor> recipe_inventory = std::move(expanded->tensors);
    spec::ModelSpec component_spec = {.pipeline = spec::PipelineKind::kImage,
                                      .stages = {std::move(expanded->stage)}};
    if (rule.stage_role == spec::StageRole::kVae &&
        comp->architecture == "AutoencoderKLMiniMaxH3") {
      const bool has_enc =
          std::ranges::any_of(comp->tensors,
                              [](const Tensor& t) { return t.name == "encoder.conv_in.weight"; }) &&
          std::ranges::any_of(comp->tensors,
                              [](const Tensor& t) { return t.name == "quant_conv.weight"; });
      if (has_enc) {
        auto enc_expanded = ExpandStageRecipe(spec::mappings::MiniMaxH3VaeEncoderRecipe(), *family,
                                              limits.metadata_bytes, comp->metadata, comp->tensors,
                                              comp->container);
        if (!enc_expanded) return Bad("cannot expand MiniMax-H3 VAE encoder stage recipe");
        expected_tensors.reserve(expected_tensors.size() + enc_expanded->tensors.size());
        groups.reserve(groups.size() + enc_expanded->tensors.size());
        recipe_inventory.reserve(recipe_inventory.size() + enc_expanded->tensors.size());
        for (auto& tensor : enc_expanded->tensors) {
          expected_tensors.push_back(
              {.name = tensor.name, .dtype = {}, .shape = tensor.shape, .part = tensor.part});
          auto group_kind = ComponentGroup::Kind::kGlobal;
          if (tensor.group == spec::RecipeGroupKind::kTable)
            group_kind = ComponentGroup::Kind::kTable;
          else if (tensor.group == spec::RecipeGroupKind::kLayer)
            group_kind = ComponentGroup::Kind::kLayer;
          groups.push_back({.kind = group_kind, .layer = tensor.layer});
          recipe_inventory.push_back(std::move(tensor));
        }
        component_spec.stages.push_back(std::move(enc_expanded->stage));
        ignored_prefixes = {};
      }
    }
    spec::Canonicalize(component_spec);
    auto plan = image_pipeline_detail::PlanComponent(*comp, expected_tensors, ignored_tensors,
                                                     component_spec, std::move(groups),
                                                     ignored_prefixes, recipe_inventory);
    if (!plan) return std::unexpected(plan.error());
    plan->mapping_architecture = std::string(mapping.architecture);
    plan->mapping_version = mapping.version;
    if (__builtin_add_overflow(out.payload_bytes, plan->payload_bytes, &out.payload_bytes)) {
      return Bad("image pipeline payload exceeds 64-bit bounds", Rule::kBounds);
    }
    out.components.push_back(std::move(*plan));
  }
  out.family = std::move(*family);
  return out;
}

}  // namespace llmp::import
