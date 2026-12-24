// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "spec/stored.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "format/tensor_format.h"
#include "spec/mapping.h"
#include "spec/spec.h"

namespace llmp::spec {
namespace {

static_assert(artifact::kMaxSpecBytes == kMaxSpecBytes,
              "the artifact reader reads every spec FromJson takes");

std::unexpected<std::string> Refuse(std::string_view where, std::string_view what) {
  return std::unexpected(std::format("{}: {}", where, what));
}

// Weight-role references retain their structural site. Side inputs are named;
// inserting another side input must not turn its sorted index into an identity.
template <class F>
void EachSite(const Stage& stage, const F& visit) {
  EachComponent(stage, [&](const ComponentRef& component, const std::string& path) {
    if (path.starts_with("side[")) {
      for (const auto& side : stage.side)
        if (&side.source == &component) {
          visit(component, "side[" + side.name + "].source");
          return;
        }
    }
    visit(component, path);
  });
}

std::span<const WeightBinding> Role(const ComponentRef& component, std::string_view role) {
  const auto first = std::ranges::lower_bound(component.weights, role, {}, &WeightBinding::role);
  const auto last =
      std::find_if(first, component.weights.end(), [&](const auto& w) { return w.role != role; });
  return {first, last};
}

bool OwnRole(std::span<const WeightBinding> role, const Stage& stage) {
  return !role.empty() && std::ranges::all_of(role, [&](const auto& w) {
    return w.stage.empty() || w.stage == stage.name;
  });
}

bool SamePhysicalRole(std::span<const WeightBinding> a, std::span<const WeightBinding> b) {
  return std::ranges::equal(a, b, [](const auto& x, const auto& y) {
    return x.tensor == y.tensor && x.part == y.part && x.experts == y.experts;
  });
}

// The stored target identifies complete logical roles, including tied aliases.
// Rebind that semantic site/role in the actual target, never a same-name tensor
// somewhere else. Every original alias must resolve to the same physical role.
template <class F>
std::expected<std::size_t, std::string> ResolveTargetRoles(const ComponentRef& component,
                                                           const Stage& stored, const Stage& target,
                                                           const F& emit) {
  std::expected<void, std::string> result;
  std::size_t count = 0;
  for (std::size_t at = 0; at < component.weights.size();) {
    const auto requested = Role(component, component.weights[at].role);
    at += requested.size();
    const bool borrowed =
        std::ranges::any_of(requested, [&](const auto& w) { return w.stage == stored.name; });
    if (!borrowed) {
      if (requested.size() > kMaxWeights - count)
        return Refuse("drafter composition", "rebound role exceeds the weight bound");
      count += requested.size();
      for (const auto& part : requested) emit(part, part.role, part.stage);
      continue;
    }
    if (!std::ranges::all_of(requested, [&](const auto& w) { return w.stage == stored.name; }))
      return Refuse("drafter composition", "borrowed role mixes holding stages");
    std::span<const WeightBinding> replacement;
    EachSite(stored, [&](const ComponentRef& owner, const std::string& site) {
      for (std::size_t i = 0; result && i < owner.weights.size();) {
        const auto role = Role(owner, owner.weights[i].role);
        i += role.size();
        if (!OwnRole(role, stored) || !SamePhysicalRole(role, requested)) continue;
        const ComponentRef* actual = nullptr;
        EachSite(target, [&](const ComponentRef& candidate, const std::string& path) {
          if (path == site) actual = &candidate;
        });
        if (!actual || actual->kind != owner.kind || actual->version != owner.version) {
          result = Refuse("drafter composition", "borrowed target component site differs");
          return;
        }
        const auto found = Role(*actual, role.front().role);
        if (!OwnRole(found, target)) {
          result = Refuse("drafter composition", "borrowed target role is missing or foreign");
          return;
        }
        if (!replacement.empty() && !SamePhysicalRole(replacement, found)) {
          result = Refuse("drafter composition", "borrowed target role aliases are ambiguous");
          return;
        }
        replacement = found;
      }
    });
    if (!result) return std::unexpected(result.error());
    if (replacement.empty())
      return Refuse("drafter composition", "no complete stored target role matches binding");
    // A validated logical tensor has the format's complete part set. This
    // format bound also limits expansion before constructing either copy.
    if (replacement.size() > format::PartList::kMax || replacement.size() > kMaxWeights - count)
      return Refuse("drafter composition", "rebound role exceeds the format or weight bound");
    count += replacement.size();
    for (const auto& part : replacement) emit(part, requested.front().role, target.name);
  }
  return count;
}

std::expected<void, std::string> RebindTargetRoles(Stage& drafter, const Stage& stored,
                                                   const Stage& target) {
  std::expected<void, std::string> result;
  EachComponent(drafter, [&](ComponentRef& component, const std::string&) {
    if (!result || std::ranges::none_of(component.weights,
                                        [&](const auto& w) { return w.stage == stored.name; }))
      return;
    const auto count =
        ResolveTargetRoles(component, stored, target,
                           [](const WeightBinding&, const std::string&, const std::string&) {});
    if (!count) {
      result = std::unexpected(count.error());
      return;
    }
    std::vector<WeightBinding> rebound;
    rebound.reserve(*count);
    const auto filled = ResolveTargetRoles(
        component, stored, target,
        [&](const WeightBinding& part, const std::string& role, const std::string& stage) {
          rebound.push_back({.role = role,
                             .tensor = part.tensor,
                             .part = part.part,
                             .experts = part.experts,
                             .stage = stage});
        });
    if (!filled || *filled != *count) {
      result = Refuse("drafter composition", "rebound role inventory changed");
      return;
    }
    component.weights = std::move(rebound);
  });
  return result;
}

// Both preprocessing origins use catalog fold names.
std::expected<void, std::string> CheckCatalog(const artifact::Artifact& a) {
  for (auto records : {a.folds(), a.source_folds()})
    for (const artifact::AppliedFold& f : records) {
      if (FindFold(f.name) == nullptr) {
        return Refuse(std::format("artifact {} fold {}", a.id(), f.name),
                      "not in the fold catalog, so what its tensors mean is unknown");
      }
    }
  return {};
}

// Both origins' folds of artifact `index` (`a`) against the spec: catalog
// names, together exactly the folds of every stage that runs from the artifact
// (a stage's folds are its own artifact's, D-113), and each naming a
// tensor (by resource or expert array name) that some binding of the spec
// reads from the artifact, so that a fold record describes tensors the
// stages use.
std::expected<void, std::string> CheckApplied(const artifact::Artifact& a, std::uint32_t index,
                                              const ModelSpec& spec) {
  if (auto ok = CheckCatalog(a); !ok) {
    return ok;
  }
  std::set<std::string_view> recorded;
  for (auto records : {a.folds(), a.source_folds()})
    for (const auto& fold : records) recorded.insert(fold.name);
  for (const auto& stage : spec.stages)
    if (stage.artifact == index && !std::ranges::equal(stage.folds, recorded))
      return Refuse(a.id(), "stored stage folds disagree with preprocessing receipts");
  std::set<std::string_view> bound;
  for (const Stage& s : spec.stages) {
    EachComponent(s, [&](const ComponentRef& c, const std::string&) {
      for (const WeightBinding& w : c.weights) {
        // Validated: every binding's holding stage is the spec's.
        const Stage* holder = HoldingStage(spec, s, w);
        if (holder == nullptr || holder->artifact != index) {
          continue;
        }
        if (w.experts) {
          bound.insert(w.tensor);
        } else if (const auto r = a.FindResource(w.tensor); r) {
          bound.insert(a.resources()[*r].name);
        }
      }
    });
  }
  for (auto records : {a.folds(), a.source_folds()})
    for (const artifact::AppliedFold& f : records) {
      const std::string where = std::format("artifact {} fold {}", a.id(), f.name);
      for (const Stage& s : spec.stages) {
        if (s.artifact == index && !std::ranges::contains(s.folds, f.name)) {
          return Refuse(
              where, std::format("applied by the importer but not among stage {}'s folds", s.name));
        }
      }
      if (std::ranges::any_of(f.tensors,
                              [&](const std::string& t) { return !bound.contains(t); })) {
        return Refuse(where, "names no tensor a stage of the spec binds from the artifact");
      }
    }
  return {};
}

// The stored bytes are the spec's canonical JSON, so that their SHA-256,
// which the manifest records, is the spec's digest.
std::expected<ModelSpec, std::string> ReadStored(std::string_view where, std::string_view text) {
  auto spec = FromJson(text);
  if (!spec) {
    return std::unexpected(std::format("{} spec.json: {}", where, spec.error()));
  }
  if (ToJson(*spec) != text) {
    return Refuse(std::format("{} spec.json", where), "not the spec's own canonical JSON");
  }
  return spec;
}

}  // namespace

std::expected<ModelSpec, std::string> StoredSpec(const artifact::Artifact& artifact) {
  const std::string where = std::format("artifact {}", artifact.id());
  if (artifact.format_version() == 0) {
    return Refuse(where, "a v0 artifact stores no spec (re-import it with llmp import, D-118)");
  }
  const auto text = artifact.spec_json();
  if (!text) {
    return Refuse(where, "carries no spec of its own (a composition's describes it)");
  }
  auto spec = ReadStored(where, *text);
  if (!spec) {
    return spec;
  }
  // A second stage's artifact beside its first's: a drafter beside its
  // target, or a decision head beside its backbone (the decision spec).
  const bool is_drafter =
      spec->stages.size() == 2 && spec->stages[0].role == StageRole::kTarget &&
      spec->stages[0].artifact == 0 && spec->stages[1].artifact == 1 &&
      (spec->stages[1].role == StageRole::kDrafter ||
       (spec->pipeline == PipelineKind::kDecision && spec->stages[1].role == StageRole::kEncoder));
  if (!is_drafter) {
    for (const Stage& s : spec->stages) {
      if (s.artifact != 0) {
        return Refuse(
            where, std::format("stage {} runs from artifact {}, not this one", s.name, s.artifact));
      }
    }
    if (auto ok = CheckApplied(artifact, 0, *spec); !ok) {
      return std::unexpected(ok.error());
    }
  } else {
    if (auto ok = CheckApplied(artifact, 1, *spec); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return spec;
}

std::expected<const ComponentRef*, std::string> DrafterOutput(const Stage& stage) {
  if (stage.role != StageRole::kDrafter || !stage.drafting || !stage.heads.output ||
      stage.heads.output->kind != "head.linear")
    return Refuse("draft output", "requires a declared linear output head");
  const auto& output = *stage.heads.output;
  bool selected = false;
  if (const auto* param = output.Find("selected")) {
    const auto* flag = std::get_if<bool>(&param->value);
    if (!flag) return Refuse("draft output", "selected must be a boolean");
    selected = *flag;
  }
  std::size_t ids = 0;
  for (const auto& w : output.weights) {
    if (w.role != "ids") continue;
    if (!selected || (!w.stage.empty() && w.stage != stage.name) || w.experts ||
        w.part != format::PartRole::kData)
      return Refuse("draft output", "map must name its own dense IDs binding");
    ++ids;
  }
  if (ids != (selected ? 1U : 0U))
    return Refuse("draft output", "missing or ambiguous map binding");
  return &output;
}

std::expected<void, std::string> ConfigureComposedDraftVocabulary(ModelSpec& model,
                                                                  std::uint32_t rows) {
  if (rows == 0 || model.stages.size() != 2 || model.stages.back().role != StageRole::kDrafter)
    return Refuse("draft vocabulary", "requires a positive extent and one composed drafter");
  auto& stage = model.stages.back();
  if (!stage.drafting || !std::holds_alternative<MtpDraft>(*stage.drafting))
    return Refuse("draft vocabulary", "only MTP configures an output prefix");
  auto output = DrafterOutput(stage);
  if (!output) return std::unexpected(output.error());
  if (!stage.heads.output) return Refuse("draft vocabulary", "drafter output head missing");
  auto& c = *stage.heads.output;
  const auto it = std::ranges::find(c.params, "rows", &Param::name);
  if (it != c.params.end()) {
    it->value = static_cast<std::int64_t>(rows);
  } else {
    c.params.push_back({.name = "rows", .value = ParamValue(static_cast<std::int64_t>(rows))});
  }
  Canonicalize(model);
  return Validate(model);
}

std::expected<void, std::string> ConfigureComposedConfidenceHead(ModelSpec& model,
                                                                 std::string_view tensor) {
  constexpr std::string_view kWhere = "confidence head";
  if (model.stages.size() != 2) {
    return Refuse(kWhere, "requires two stages and a composed Block drafter");
  }
  auto& stage = model.stages.back();
  if (stage.role != StageRole::kDrafter || !stage.drafting ||
      !std::holds_alternative<BlockDraft>(*stage.drafting)) {
    return Refuse(kWhere, "requires two stages and a composed Block drafter");
  }
  if (tensor.empty()) {
    return Refuse(kWhere, "tensor name cannot be empty");
  }
  auto output = DrafterOutput(stage);
  if (!output) return std::unexpected(output.error());
  if (!stage.heads.output) return Refuse(kWhere, "drafter output head missing");
  auto& c = *stage.heads.output;
  const auto it = std::ranges::find(c.params, "confidence", &Param::name);
  if (it != c.params.end()) {
    it->value = true;
  } else {
    c.params.push_back({.name = "confidence", .value = ParamValue(true)});
  }
  const auto wit = std::ranges::find(c.weights, "conf_proj", &WeightBinding::role);
  if (wit != c.weights.end()) {
    wit->tensor = std::string(tensor);
  } else {
    c.weights.push_back({.role = "conf_proj", .tensor = std::string(tensor)});
  }
  Canonicalize(model);
  return Validate(model);
}

std::expected<ModelSpec, std::string> ComposeStoredDrafter(
    const ModelSpec& target_spec, const ModelSpec& drafter_spec,
    std::optional<std::uint32_t> draft_vocab) {
  constexpr std::string_view kWhere = "drafter composition";
  if (auto ok = Validate(target_spec); !ok) {
    return std::unexpected(ok.error());
  }
  if (auto ok = Validate(drafter_spec); !ok) {
    return std::unexpected(ok.error());
  }
  if (target_spec.stages.size() != 1 || target_spec.stages[0].role != StageRole::kTarget ||
      target_spec.stages[0].artifact != 0) {
    return Refuse(kWhere, "target spec must have one target stage on artifact 0");
  }
  if (drafter_spec.stages.size() != 2 || drafter_spec.stages[0].role != StageRole::kTarget ||
      drafter_spec.stages[0].artifact != 0 || drafter_spec.stages[1].role != StageRole::kDrafter ||
      drafter_spec.stages[1].artifact != 1 || target_spec.pipeline != drafter_spec.pipeline) {
    return Refuse(kWhere,
                  "drafter spec must have a stub target on artifact 0 and a drafter stage on "
                  "artifact 1 of the target's pipeline");
  }
  if (std::ranges::contains(target_spec.stages, drafter_spec.stages[1].name, &Stage::name)) {
    return Refuse(kWhere,
                  std::format("target spec already has a stage {}", drafter_spec.stages[1].name));
  }
  ModelSpec out = target_spec;
  Stage& target_stage = out.stages[0];
  for (const FeatureTap& tap : drafter_spec.stages[0].taps) {
    if (tap.point == TapPoint::kPostFinalNorm
            ? (tap.layer != 0 || !target_stage.heads.final_norm.has_value())
            : tap.layer >= target_stage.layers.size()) {
      return Refuse(kWhere, std::format("tap {} at layer {} exceeds target's {} layers", tap.name,
                                        tap.layer, target_stage.layers.size()));
    }
    const auto existing = std::ranges::find(target_stage.taps, tap.name, &FeatureTap::name);
    if (existing == target_stage.taps.end()) {
      target_stage.taps.push_back(tap);
    } else if (existing->layer != tap.layer || existing->point != tap.point) {
      return Refuse(kWhere, std::format("target tap {} conflicts with the drafter's", tap.name));
    }
  }
  Stage drafter = drafter_spec.stages[1];
  const std::string_view stub_target_name = drafter_spec.stages[0].name;
  for (Read& r : drafter.reads) {
    if (r.stage == stub_target_name) {
      r.stage = target_stage.name;
    }
  }
  if (auto rebound = RebindTargetRoles(drafter, drafter_spec.stages[0], target_stage); !rebound)
    return std::unexpected(rebound.error());
  out.stages.push_back(std::move(drafter));
  if (draft_vocab) {
    auto configured = ConfigureComposedDraftVocabulary(out, *draft_vocab);
    if (!configured) return std::unexpected(configured.error());
  }
  Canonicalize(out);
  if (auto ok = Validate(out); !ok) {
    return std::unexpected(ok.error());
  }
  return out;
}

std::expected<ModelSpec, std::string> StoredSpec(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components) {
  const std::string where = std::format("composition {}", composition.id());
  if (composition.format_version() == 0) {
    return Refuse(where, "a v0 composition stores no spec");
  }
  const auto text = composition.spec_json();
  if (!text) {
    return Refuse(where, "carries no spec");
  }
  const auto& named = composition.components();
  if (components.size() != named.size()) {
    return Refuse(where,
                  std::format("{} components opened for its {}", components.size(), named.size()));
  }
  for (std::size_t i = 0; i < named.size(); ++i) {
    const artifact::Artifact* a = components[i];
    if (a == nullptr || a->id() != named[i].artifact ||
        a->model().architecture != named[i].architecture) {
      return Refuse(
          where, std::format("component {} ({}) is not the artifact it names", i, named[i].role));
    }
  }
  auto spec = ReadStored(where, *text);
  if (!spec) {
    return spec;
  }
  for (const Stage& s : spec->stages) {
    if (s.artifact >= named.size()) {
      return Refuse(where, std::format("stage {} runs from artifact {} of {}", s.name, s.artifact,
                                       named.size()));
    }
  }
  for (std::size_t i = 0; i < components.size(); ++i) {
    if (auto ok = CheckApplied(*components[i], static_cast<std::uint32_t>(i), *spec); !ok) {
      return std::unexpected(ok.error());
    }
  }
  return spec;
}

std::expected<Source, std::string> BindingSourceOf(const artifact::Artifact& artifact) {
  auto source = SourceOf(artifact);
  if (!source || !artifact.partition()) return source;
  for (auto& tensor : source->tensors) {
    if (tensor.experts) {
      auto index = artifact.FindExpertArray(tensor.name);
      if (!index) return std::unexpected("missing partition expert");
      const auto& a = artifact.expert_arrays()[*index];
      if (a.slice) tensor.format.shape = a.slice->global_shape;
      tensor.format.shape.rank = 3;
      tensor.format.shape.ne[2] = a.global_expert_count;
    } else {
      auto index = artifact.FindResource(tensor.name);
      if (!index) return std::unexpected("missing partition resource");
      const auto& r = artifact.resources()[*index];
      if (r.slice) tensor.format.shape = r.slice->global_shape;
    }
  }
  return source;
}

std::expected<Source, std::string> SourceOf(const artifact::Artifact& artifact) {
  if (artifact.format_version() != 1) {
    return Refuse(std::format("artifact {}", artifact.id()),
                  std::format("format version {}: a source is a v1 artifact's (re-import it with "
                              "llmp import, D-118)",
                              artifact.format_version()));
  }
  if (auto ok = CheckCatalog(artifact); !ok) {
    return std::unexpected(ok.error());
  }
  Source s{.architecture = artifact.model().architecture,
           .container = artifact.model().container,
           .tensors = {},
           .folds = {}};
  for (const artifact::AppliedFold& f : artifact.folds()) {
    s.folds.push_back(f.name);
    s.preprocessing.push_back({.name = f.name, .tensors = f.tensors});
  }
  for (const artifact::AppliedFold& f : artifact.source_folds())
    s.preprocessing.push_back({.name = f.name, .tensors = f.tensors, .source = true});
  for (const artifact::Resource& r : artifact.resources()) {
    if (!r.format) {
      return Refuse(r.name, "no tensor format");  // every v1 resource has one
    }
    const auto& format = *r.format;
    for (const std::string& role : r.roles) {
      if (s.tensors.size() >= kMaxSourceTensors) {
        return Refuse("source", std::format("more than {} tensors", kMaxSourceTensors));
      }
      s.tensors.push_back({.name = role,
                           .format = format,
                           .part = r.part,
                           .experts = false,
                           .storage = role == r.name ? std::string{} : r.name});
    }
  }
  for (const artifact::ExpertArray& a : artifact.expert_arrays()) {
    if (!a.format || a.format->shape.rank > 2) {
      return Refuse(a.name, "no slice format of at most two dimensions");
    }
    if (s.tensors.size() >= kMaxSourceTensors) {
      return Refuse("source", std::format("more than {} tensors", kMaxSourceTensors));
    }
    format::TensorFormat f = *a.format;
    f.shape.ne[2] = a.count;
    f.shape.rank = 3;
    s.tensors.push_back({.name = a.name, .format = f, .part = a.part, .experts = true});
  }
  if (s.tensors.size() > kMaxSourceTensors) {
    return Refuse("source", std::format("more than {} tensors", kMaxSourceTensors));
  }
  return s;
}

}  // namespace llmp::spec

namespace llmp::spec {

std::expected<PipelineStages, std::string> PipelineStagesOf(const ModelSpec& spec) {
  constexpr std::string_view kWhere = "pipeline";
  if (auto ok = Validate(spec); !ok) return std::unexpected(ok.error());
  if (spec.pipeline == PipelineKind::kLlm || spec.pipeline == PipelineKind::kImage)
    return Refuse(kWhere, std::format("the {} kind is not a composite pipeline",
                                      PipelineName(spec.pipeline)));
  PipelineStages out{.kind = spec.pipeline};
  for (std::size_t i = 0; i < spec.stages.size(); ++i) {
    const Stage& s = spec.stages[i];
    const std::string at = std::format("stages[{}]", i);
    switch (s.role) {
      case StageRole::kTarget:
        if (out.token)
          return Refuse(at, std::format("a second token stage (stage {} is one)",
                                        spec.stages[*out.token].name));
        out.token = static_cast<std::uint16_t>(i);
        out.execution.push_back(StageExecution::kToken);
        break;
      case StageRole::kDrafter:
        return Refuse(at, "a drafter: a pipeline's token stage does not speculate");
      case StageRole::kEncoder:
      case StageRole::kTextEncoder:
      case StageRole::kDenoiser:
      case StageRole::kVae:
        out.typed.push_back(static_cast<std::uint16_t>(i));
        out.execution.push_back(StageExecution::kTyped);
        break;
    }
  }
  // A typed-only speech pipeline (Whisper encoder-decoder, slice WH; Kokoro-82M
  // multi-stage TTS, slice P6c): typed encoder stages driven directly by request
  // edges, with no autoregressive LLM token stage.
  const bool speech_typed_only = spec.pipeline == PipelineKind::kSpeech && !out.token &&
                                 !out.typed.empty() &&
                                 std::ranges::all_of(out.typed, [&](std::uint16_t idx) {
                                   return spec.stages[idx].role == StageRole::kEncoder;
                                 });
  const bool needs_token = spec.pipeline != PipelineKind::kVideo && !speech_typed_only;
  if (needs_token && (!out.token || *out.token != 0))
    return Refuse(kWhere, std::format("a {} pipeline's one token stage must come first",
                                      PipelineName(spec.pipeline)));
  if (out.typed.empty()) return Refuse(kWhere, "a composite pipeline needs a typed stage");
  for (std::size_t t = 0; t < out.typed.size(); ++t) {
    const std::uint16_t index = out.typed[t];
    const Stage& s = spec.stages[index];
    const std::string at = std::format("stages[{}]", index);
    if (!s.taps.empty()) return Refuse(at, "taps on a typed stage, which nothing reads");
    if (s.reads.size() > 1) return Refuse(at, "a typed stage reads at most one other stage");
    PipelineEdge edge{.to = index};
    if (s.reads.empty()) {
      if (speech_typed_only ||
          (spec.pipeline == PipelineKind::kSpeech && t > 0 &&
           out.edges.back().kind == PipelineEdgeKind::kTokens) ||
          (t == 0 && spec.pipeline == PipelineKind::kVideo && !out.token)) {
        // Standalone typed-only speech, an optional speaker encoder after the
        // codec (P6a-Base, reading log-mel features), or a video pipeline with
        // no token stage reads directly on a request edge.
        edge.kind = PipelineEdgeKind::kRequest;
        edge.from = index;
      } else if (spec.pipeline == PipelineKind::kSpeech &&
                 (t == 0 || out.edges.back().kind == PipelineEdgeKind::kTap)) {
        // A speech pipeline's frame loop (its talker's tap into the code
        // predictor, P6a-2g): the next stage (the codec) takes the frames'
        // codes, I32 [codebooks, frames], not the predictor's logits.
        if (!out.token) return Refuse(at, "speech pipeline has no token stage");
        edge.kind = PipelineEdgeKind::kTokens;
        edge.from = *out.token;
      } else if (t > 0) {
        edge.kind = PipelineEdgeKind::kCarry;
        edge.from = out.typed[t - 1];
      } else {
        return Refuse(at, std::format("the first typed stage of a {} pipeline reads no tap of its "
                                      "token stage",
                                      PipelineName(spec.pipeline)));
      }
      out.edges.push_back(std::move(edge));
      continue;
    }
    const Read& r = s.reads.front();
    if (t > 0) return Refuse(at, "only the first typed stage reads the token stage");
    if (r.kind != ReadKind::kTap)
      return Refuse(at, "a state read: a typed stage keeps and borrows no state");
    // Validate: the read names an earlier stage and one of its taps.
    const auto producer = std::ranges::find(spec.stages, r.stage, &Stage::name);
    const auto from = static_cast<std::uint16_t>(producer - spec.stages.begin());
    if (!out.token || from != *out.token)
      return Refuse(at, "a tap read of a stage that is not the token stage");
    const auto tap = std::ranges::find(producer->taps, r.name, &FeatureTap::name);
    if (tap->point == TapPoint::kStreams)
      return Refuse(at, std::format("tap {}: the hyper-connection streams, which no typed stage "
                                    "takes",
                                    r.name));
    if (producer->stream.width == 0 || producer->stream.width != s.stream.width)
      return Refuse(at, std::format("tap {} rows of width {}, read by a stage of width {}", r.name,
                                    producer->stream.width, s.stream.width));
    edge.kind = PipelineEdgeKind::kTap;
    edge.from = from;
    edge.tap = r.name;
    edge.point = tap->point;
    edge.layer = tap->layer;
    edge.width = producer->stream.width;
    out.edges.push_back(std::move(edge));
  }
  return out;
}

}  // namespace llmp::spec
