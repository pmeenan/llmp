// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "components/state_encoding.h"

#include <algorithm>
#include <cstddef>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "components/component.h"
#include "components/step.h"

namespace llmp::components {
namespace {

// Two serial dense parameter copies (candidate + checked Params), each bounded
// by the catalog's scalar-only dense schema. No weight or model copy.
constexpr std::uint64_t kValidationBytes =
    (2 * spec::kMaxParams * (sizeof(spec::Param) + (2 * (spec::kMaxText + 1)))) + 4096;

void SetEncoding(spec::ComponentRef& component, std::string_view name) {
  const auto at = std::ranges::lower_bound(component.params, std::string_view("kv_encoding"), {},
                                           &spec::Param::name);
  if (at != component.params.end() && at->name == "kv_encoding") {
    at->value = std::string(name);
  } else {
    component.params.reserve(component.params.size() + 1);
    const auto insert = std::ranges::lower_bound(component.params, std::string_view("kv_encoding"),
                                                 {}, &spec::Param::name);
    component.params.insert(insert, {.name = "kv_encoding", .value = std::string(name)});
  }
}

// Include non-layer references: an unexpected stateful embedding or side
// source must not silently keep another format under an alias-wide setting.
template <typename F>
std::expected<void, std::string> Visit(const spec::Stage& stage, const F& f) {
  for (const auto* optional :
       {&stage.embedding, &stage.stream.mixing, &stage.heads.final_norm, &stage.heads.output})
    if (*optional)
      if (auto result = f(**optional, false); !result) return result;
  for (const auto& side : stage.side)
    if (auto result = f(side.source, false); !result) return result;
  for (const auto& layer : stage.layers)
    for (const auto& component : layer.components)
      if (auto result = f(component, true); !result) return result;
  return {};
}

bool Quantized(format::Encoding encoding) {
  return encoding == format::Encoding::kQ8_0 || encoding == format::Encoding::kQ4_0 ||
         encoding == format::Encoding::kQ4_1 || encoding == format::Encoding::kF8E4M3 ||
         encoding == format::Encoding::kNvfp4;
}

bool GlobalOnlyKvEncoding(format::Encoding encoding) {
  return encoding == format::Encoding::kNvfp4 || encoding == format::Encoding::kQ4_1;
}

bool IsSlidingWindow(const spec::ComponentRef& component) {
  if (const auto* w = component.Find("window"); w != nullptr) {
    if (const auto* n = std::get_if<std::int64_t>(&w->value); n != nullptr && *n > 0) return true;
  }
  return false;
}

std::optional<std::size_t> FindUniqueTargetStage(const spec::ModelSpec& model) {
  std::optional<std::size_t> target;
  for (std::size_t i = 0; i < model.stages.size(); ++i) {
    const auto role = model.stages[i].role;
    if (role == spec::StageRole::kTarget) {
      if (target.has_value()) return std::nullopt;
      target = i;
    } else if (role != spec::StageRole::kEncoder && role != spec::StageRole::kDrafter) {
      return std::nullopt;
    }
  }
  return target;
}

bool AcceptsKvCacheEncoding(const spec::ComponentRef& component, const ComponentDef& definition,
                            format::Encoding encoding) {
  const bool has_kv_encoding = std::ranges::any_of(
      definition.params, [](const ParamSpec& p) { return p.name == "kv_encoding"; });
  if (!has_kv_encoding) return false;
  // Stateless attention keeps no KV cache; injected cross-attention caches
  // (e.g. DFlash2/DSpark drafters) use a dedicated F16 ring/injected cache
  // separate from the target's KV cache.
  if (const auto* stateless = component.Find("stateless"); stateless != nullptr) {
    if (const auto* flag = std::get_if<bool>(&stateless->value); flag != nullptr && *flag)
      return false;
  }
  if (const auto* cache = component.Find("cache"); cache != nullptr) {
    if (const auto* kind = std::get_if<std::string>(&cache->value);
        kind != nullptr && *kind == "injected")
      return false;
  }
  // Hybrid 4-bit global KV encodings (nvfp4, q4_1) apply strictly to global
  // attention layers (window == 0), leaving SWA layers at BF16/F16.
  if (GlobalOnlyKvEncoding(encoding) && IsSlidingWindow(component)) return false;
  return true;
}

}  // namespace

std::optional<format::Encoding> KvCacheEncodingOf(std::string_view name) {
  if (name == "f16") return format::Encoding::kF16;
  if (name == "q8_0") return format::Encoding::kQ8_0;
  if (name == "q4_0") return format::Encoding::kQ4_0;
  if (name == "q4_1") return format::Encoding::kQ4_1;
  if (name == "fp8") return format::Encoding::kF8E4M3;
  if (name == "nvfp4") return format::Encoding::kNvfp4;
  return std::nullopt;
}

std::string_view KvCacheEncodingName(format::Encoding encoding) {
  switch (encoding) {
    case format::Encoding::kF16:
      return "f16";
    case format::Encoding::kQ8_0:
      return "q8_0";
    case format::Encoding::kQ4_0:
      return "q4_0";
    case format::Encoding::kQ4_1:
      return "q4_1";
    case format::Encoding::kF8E4M3:
      return "fp8";
    case format::Encoding::kNvfp4:
      return "nvfp4";
    default:
      return {};
  }
}

std::expected<std::uint64_t, std::string> KvCacheEncodingBytes(const spec::ModelSpec& model,
                                                               format::Encoding encoding) {
  if (encoding == format::Encoding::kF16) return 0;
  const auto target_idx = FindUniqueTargetStage(model);
  if (!Quantized(encoding) || model.pipeline != spec::PipelineKind::kLlm || !target_idx)
    return std::unexpected("KV encoding requires a unique LLM target stage");
  const auto& target = model.stages[*target_idx];
  if (!target.reads.empty())
    return std::unexpected("KV encoding target stage cannot read from another stage");
  for (std::size_t i = 0; i < model.stages.size(); ++i) {
    const auto& stage = model.stages[i];
    if (i > *target_idx && stage.role == spec::StageRole::kEncoder)
      return std::unexpected("encoder stages must precede the target stage");
    if (i < *target_idx && stage.role == spec::StageRole::kDrafter)
      return std::unexpected("drafter stages must follow the target stage");
    if (stage.layers.size() > kMaxStageLayers || stage.stream.streams > 4 ||
        !stage.heads.mtp.empty())
      return std::unexpected("KV source is outside the dense stage bounds");
  }
  const bool has_drafter = std::ranges::any_of(
      model.stages, [](const spec::Stage& s) { return s.role == spec::StageRole::kDrafter; });
  if (!has_drafter && !target.taps.empty())
    return std::unexpected("KV encoding requires a single independent LLM target");
  std::uint64_t bytes = kValidationBytes;
  std::size_t count = 0;
  const bool target_only = GlobalOnlyKvEncoding(encoding);
  for (std::size_t i = 0; i < model.stages.size(); ++i) {
    const auto& stage = model.stages[i];
    if (stage.role == spec::StageRole::kEncoder) continue;
    if (target_only && i != *target_idx) continue;
    auto visited = Visit(
        stage,
        [&](const spec::ComponentRef& component, bool layer) -> std::expected<void, std::string> {
          const auto* definition = Find(component.kind, component.version);
          if (!definition) return std::unexpected("KV encoding encountered an unknown component");
          if (AcceptsKvCacheEncoding(component, *definition, encoding)) {
            if (!layer || component.params.size() >= spec::kMaxParams ||
                ++count > spec::kMaxComponents)
              return std::unexpected("KV parameter inventory exceeds the catalog bound");
            // Current vector and its replacement can coexist during reserve; copied
            // scalar parameter strings are in the fixed serial validation allowance.
            const auto added = ((component.params.size() + 1) * sizeof(spec::Param)) + 512;
            if (__builtin_add_overflow(bytes, added, &bytes))
              return std::unexpected("KV parameter payment overflows");
          }
          return {};
        });
    if (!visited) return std::unexpected(visited.error());
  }
  if (count == 0)
    return std::unexpected(target_only ? "KV source has no global (window == 0) dense attention"
                                       : "KV source has no owned dense attention");
  return bytes;
}

std::expected<void, std::string> ApplyKvCacheEncoding(spec::ModelSpec& model,
                                                      format::Encoding encoding,
                                                      std::uint64_t metadata_bytes) {
  auto bytes = KvCacheEncodingBytes(model, encoding);
  if (!bytes) return std::unexpected(bytes.error());
  if (metadata_bytes < *bytes) return std::unexpected("KV metadata is not admitted");
  if (encoding == format::Encoding::kF16) {
    for (const auto& stage : model.stages) {
      auto checked = Visit(
          stage, [](const spec::ComponentRef& component, bool) -> std::expected<void, std::string> {
            const auto* p = component.Find("kv_encoding");
            if (p && p->value != spec::ParamValue(std::string("f16"))) {
              // Sparse DSA checkpoints declare their own native KV encoding
              // ("fp8_ds" or "bf16") rather than F16; keep it when the runtime's
              // default F16 setting applies.
              if (component.kind == "attention.dsa" &&
                  (p->value == spec::ParamValue(std::string("fp8_ds")) ||
                   p->value == spec::ParamValue(std::string("bf16")))) {
                return {};
              }
              return std::unexpected("the source's KV encoding differs from the F16 setting");
            }
            return {};
          });
      if (!checked) return checked;
    }
    return {};
  }
  const auto target_idx = *FindUniqueTargetStage(model);
  const bool target_only = GlobalOnlyKvEncoding(encoding);
  const std::string_view name = KvCacheEncodingName(encoding);
  for (std::size_t i = 0; i < model.stages.size(); ++i) {
    const auto& stage = model.stages[i];
    if (stage.role == spec::StageRole::kEncoder) continue;
    if (target_only && i != target_idx) continue;
    const StageFacts facts{.width = stage.stream.width,
                           .context = stage.context,
                           .streams = stage.stream.streams,
                           .folds = stage.folds};
    auto checked = Visit(
        stage,
        [&](const spec::ComponentRef& component, bool layer) -> std::expected<void, std::string> {
          const auto* definition = Find(component.kind, component.version);
          if (!definition) return std::unexpected("KV encoding encountered an unknown component");
          if (!AcceptsKvCacheEncoding(component, *definition, encoding)) {
            return {};
          }
          // The catalog has bounded canonical parameters. Reject list inputs
          // (except rope_sections) before copying so malformed values cannot exceed budget.
          std::string_view previous;
          for (const auto& p : component.params) {
            const auto* text = std::get_if<std::string>(&p.value);
            const auto* ints = std::get_if<std::vector<std::int64_t>>(&p.value);
            if (p.name.empty() || p.name.size() > spec::kMaxText ||
                (!previous.empty() && previous >= p.name) ||
                (text && text->size() > spec::kMaxText) ||
                (ints && (ints->size() > spec::kMaxList || p.name != "rope_sections")) ||
                std::holds_alternative<std::vector<double>>(p.value))
              return std::unexpected("dense KV parameters must be bounded canonical scalars");
            previous = p.name;
          }
          spec::ComponentRef candidate{
              .kind = component.kind, .version = component.version, .params = component.params};
          SetEncoding(candidate, name);
          auto instance =
              MakeInstance(candidate, facts, layer ? Site::kLayer : Site::kEmbedding, 0, 0);
          if (!instance) return std::unexpected(instance.error());
          return {};
        });
    if (!checked) return checked;
  }
  for (std::size_t i = 0; i < model.stages.size(); ++i) {
    auto& stage = model.stages[i];
    if (stage.role == spec::StageRole::kEncoder) continue;
    if (target_only && i != target_idx) continue;
    for (auto& layer : stage.layers)
      for (auto& component : layer.components) {
        const auto* definition = Find(component.kind, component.version);
        if (definition && AcceptsKvCacheEncoding(component, *definition, encoding)) {
          SetEncoding(component, name);
        }
      }
  }
  return {};
}

std::optional<format::Encoding> RecurrentStateEncodingOf(std::string_view name) {
  if (name == "f32") return format::Encoding::kF32;
  if (name == "f16") return format::Encoding::kF16;
  if (name == "q16_0") return format::Encoding::kQ16_0;
  return std::nullopt;
}

namespace {
// The state_encoding parameter a component's definition declares, if any.
const ParamSpec* StateEncodingParam(const spec::ComponentRef& component) {
  const auto* definition = Find(component.kind, component.version);
  if (definition == nullptr) return nullptr;
  const auto it =
      std::ranges::find(definition->params, std::string_view("state_encoding"), &ParamSpec::name);
  return it == definition->params.end() ? nullptr : &*it;
}
}  // namespace

std::expected<std::uint64_t, std::string> RecurrentStateEncodingBytes(
    const spec::ModelSpec& model) {
  std::uint64_t bytes = 0;
  std::size_t count = 0;
  for (const auto& stage : model.stages) {
    auto visited = Visit(
        stage, [&](const spec::ComponentRef& component, bool) -> std::expected<void, std::string> {
          if (StateEncodingParam(component) == nullptr) return {};
          if (component.params.size() >= spec::kMaxParams || ++count > spec::kMaxComponents)
            return std::unexpected("state parameter inventory exceeds the catalog bound");
          const auto added = ((component.params.size() + 1) * sizeof(spec::Param)) + 64;
          if (__builtin_add_overflow(bytes, added, &bytes))
            return std::unexpected("state parameter payment overflows");
          return {};
        });
    if (!visited) return std::unexpected(visited.error());
  }
  return bytes;
}

std::expected<void, std::string> ApplyRecurrentStateEncoding(spec::ModelSpec& model,
                                                             format::Encoding encoding) {
  std::string_view name;
  if (encoding == format::Encoding::kF16) {
    name = "f16";
  } else if (encoding == format::Encoding::kF32) {
    name = "f32";
  } else if (encoding == format::Encoding::kQ16_0) {
    name = "q16_0";
  }
  if (name.empty()) return std::unexpected("unknown recurrent state encoding");
  for (auto& stage : model.stages) {
    std::expected<void, std::string> result;
    spec::EachComponent(stage, [&](spec::ComponentRef& component, const std::string&) {
      const ParamSpec* param = StateEncodingParam(component);
      if (param == nullptr || !result) return;
      if (std::ranges::find(param->choices, name) == param->choices.end()) {
        result = std::unexpected(std::format("{} does not keep a {} state", component.kind, name));
        return;
      }
      const auto* state_size = component.Find("state_size");
      const auto* state_size_val =
          state_size != nullptr ? std::get_if<std::int64_t>(&state_size->value) : nullptr;
      const auto* head_dim = component.Find("head_dim");
      const auto* head_dim_val =
          head_dim != nullptr ? std::get_if<std::int64_t>(&head_dim->value) : nullptr;
      const bool q16_0_ok = state_size_val != nullptr
                                ? (*state_size_val == 128)
                                : (head_dim_val == nullptr || (*head_dim_val % 128 == 0));
      if (encoding == format::Encoding::kQ16_0 && !q16_0_ok) {
        result = std::unexpected(state_size_val != nullptr
                                     ? "q16_0 state_encoding requires state_size == 128"
                                     : "q16_0 state_encoding requires head_dim divisible by 128");
        return;
      }
      const std::string_view default_name = (!q16_0_ok && param->choices.front() == "q16_0")
                                                ? std::string_view("f32")
                                                : param->choices.front();
      const auto at = std::ranges::lower_bound(component.params, std::string_view("state_encoding"),
                                               {}, &spec::Param::name);
      const bool present = at != component.params.end() && at->name == "state_encoding";
      if (name == default_name) {
        if (present) component.params.erase(at);
      } else if (present) {
        at->value = std::string(name);
      } else {
        component.params.insert(at, {.name = "state_encoding", .value = std::string(name)});
      }
    });
    if (!result) return result;
  }
  return {};
}

spec::ModelSpec WithoutKvCacheEncoding(const spec::ModelSpec& model) {
  auto source = model;
  for (auto& stage : source.stages)
    spec::EachComponent(stage, [](spec::ComponentRef& component, const std::string&) {
      std::erase_if(component.params, [](const spec::Param& p) {
        if (p.name == "state_encoding") return true;
        return p.name == "kv_encoding" && (p.value == spec::ParamValue(std::string("q8_0")) ||
                                           p.value == spec::ParamValue(std::string("q4_0")) ||
                                           p.value == spec::ParamValue(std::string("q4_1")) ||
                                           p.value == spec::ParamValue(std::string("fp8")) ||
                                           p.value == spec::ParamValue(std::string("nvfp4")));
      });
    });
  return source;
}

}  // namespace llmp::components
