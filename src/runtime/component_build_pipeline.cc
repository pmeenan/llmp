// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/component_build_pipeline.h"

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "base/sha256.h"
#include "components/decision_head.h"
#include "components/spatial.h"
#include "engine/device_backend.h"
#include "engine/paged_weights.h"
#include "ir/op.h"
#include "planner/policy.h"
#include "providers/device_runtime.h"
#include "runtime/audio_input.h"
#include "runtime/component_admission.h"
#include "runtime/component_build_vision.h"
#include "runtime/engine_vision.h"
#include "runtime/model_settings.h"
#include "runtime/serving_support.h"
#include "runtime/vision_input.h"
#include "spec/decision.h"
#include "spec/stored.h"

namespace llmp::runtime {
namespace {
namespace en = engine;
using serving_support::ChargeExecutionMetadata;
using serving_support::Error;

// The typed stages' retained source: their weights (owned by the staged
// executor's parts, borrowed here for addresses), each bound tensor's
// resource, and the device backend their programs lower through.
struct TypedModel {
  std::shared_ptr<en::ExecutionMetadataAllowance> allowance;
  std::shared_ptr<const artifact::Composition> composition;
  std::vector<std::shared_ptr<const artifact::Artifact>> artifacts;
  std::vector<en::PagedWeights*> weights;
  std::vector<std::map<std::string, std::uint32_t, std::less<>>> resources;
  std::unique_ptr<kernels::DeviceBackend> backend;
};

// A kept source document of `artifact` (meta/<name>) into `into`; none
// kept leaves it empty.
Status ReadKept(const artifact::Artifact& artifact, std::string_view name, std::string_view what,
                std::string& into) {
  const bool kept = std::ranges::any_of(artifact.files(), [&](const auto& f) {
    return f.role == artifact::FileRole::kSourceMetadata && f.path.starts_with("meta/") &&
           std::string_view(f.path).substr(5) == name;
  });
  if (!kept) return {};
  auto bytes = artifact.ReadMetadata(name);
  if (!bytes) return Error(std::format("{}'s {}: {}", what, name, bytes.error().ToString()));
  into = std::move(*bytes);
  return {};
}

// A codec's first geometry in frames: upstream's decode chunk (Qwen3-TTS's
// chunked_decode, 300 frames, 24 s); longer requests grow the workspace.
constexpr std::uint64_t kCodecFrames = 300;

// The rows of the initial geometry's one owner: one, but for a first
// typed stage whose input is an image of a fixed size (image.input,
// runtime/vision_input.h): its pixels.
std::expected<std::uint32_t, std::string> InitialRows(const spec::PipelineEdge& edge,
                                                      const spec::ModelSpec& first) {
  if (edge.kind != spec::PipelineEdgeKind::kRequest) return 1U;
  // A fixed-length token lookup consumes the entire learned position table.
  // Its padded sequence is also the first geometry during admission.
  const auto& layers = first.stages.front().layers;
  if (!layers.empty() && !layers.front().components.empty() &&
      layers.front().components.front().kind == "lookup.rows") {
    for (const auto& layer : layers)
      for (const auto& component : layer.components) {
        if (component.kind != "embedding.position") continue;
        if (const auto* slice = component.Find("slice")) {
          if (const auto* enabled = std::get_if<bool>(&slice->value); enabled && *enabled)
            return 1U;
        }
        if (const auto* param = component.Find("positions")) {
          if (const auto* count = std::get_if<std::int64_t>(&param->value);
              count && *count > 0 && std::in_range<std::uint32_t>(*count))
            return static_cast<std::uint32_t>(*count);
        }
        return Error("invalid position table length");
      }
  }
  // A codec's first geometry: kCodecFrames frames of codes (P6a-1).
  if (auto codes = components::SpatialStageCodesInput(first)) {
    const std::uint64_t values = codes->codebooks * kCodecFrames;
    if (values > UINT32_MAX) return Error("a codec's first geometry exceeds a typed owner's rows");
    return static_cast<std::uint32_t>(values);
  }
  // An audio input's first geometry: one whole window's features (P4 / WH).
  if (auto audio = AudioInputOf(first.stages.front())) {
    if (audio->mel.style == chat::MelStyle::kWhisper) return audio->max_frames;
    const std::uint64_t values = std::uint64_t{audio->mel.bins} * audio->max_frames;
    if (values > UINT32_MAX) return Error("an audio input's window exceeds a typed owner's rows");
    return static_cast<std::uint32_t>(values);
  }
  auto image = VisionInputOf(first.stages.front());
  if (!image) return 1U;
  const std::uint64_t pixels = std::uint64_t{image->width} * image->height;
  if (pixels > UINT32_MAX) return Error("an image input's pixels exceed a typed owner's rows");
  return static_cast<std::uint32_t>(pixels);
}

// What an initial geometry of one owner of `rows` rows stages: the zero
// request input of the first typed stage's port (none for a tap edge).
std::vector<std::byte> InitialInput(const spec::PipelineEdge& edge, const spec::ModelSpec& first,
                                    std::uint32_t rows) {
  switch (edge.kind) {
    case spec::PipelineEdgeKind::kTokens:
      return std::vector<std::byte>(sizeof(std::int32_t));
    case spec::PipelineEdgeKind::kRequest:
      return std::vector<std::byte>(std::size_t{rows} * first.stages.front().stream.width *
                                    sizeof(float));
    default:
      return {};
  }
}

}  // namespace

EnginePipelineBuild ComponentPipelineBuild(en::PagedNode& node, const config::RuntimeRoles& roles,
                                           const config::ModelEntry& entry, int index,
                                           PipelineBuildOptions options) {
  return [&node, &roles, entry, index,
          options = std::move(options)]() -> std::expected<EnginePipelineParts, std::string> {
    const auto& store = roles.installed;
    std::shared_ptr<const artifact::Composition> composition;
    std::vector<std::shared_ptr<const artifact::Artifact>> artifacts;
    std::shared_ptr<const PipelineAdmission> admission;
    EnginePipelineParts parts;
    if (!entry.composition) {
      if (!entry.artifact) return Error("a composite pipeline is a composition");
      auto artifact = OpenInstalled(store, *entry.artifact);
      if (!artifact) return Error(artifact.error());
      auto model = spec::StoredSpec(*artifact);
      if (!model || model->pipeline != spec::PipelineKind::kImage)
        return Error("expected a pair encoder or paired spatial encoders");
      if (model->stages.size() == 1) {
        if (model->stages.front().role != spec::StageRole::kEncoder ||
            model->stages.front().name != "rerank")
          return Error("expected one pair encoder");
        parts.architecture = artifact->model().architecture;
        artifacts.push_back(std::make_shared<const artifact::Artifact>(std::move(*artifact)));
        PipelineAdmission single;
        single.stages.kind = spec::PipelineKind::kImage;
        single.stages.typed = {0};
        single.stages.execution = {spec::StageExecution::kTyped};
        single.stages.edges.emplace_back();
        single.typed.push_back(std::move(*model));
        single.typed_components = {0};
        admission = std::make_shared<const PipelineAdmission>(std::move(single));
      } else if (model->stages.size() == 2) {
        PipelineAdmission pair;
        pair.stages.kind = spec::PipelineKind::kEmbedding;
        for (std::uint16_t i = 0; i < 2; ++i) {
          const auto& stage = model->stages[i];
          if (stage.role != spec::StageRole::kEncoder || stage.artifact != 0 ||
              !stage.reads.empty())
            return Error("paired encoders must be independent");
          pair.stages.execution.push_back(spec::StageExecution::kTyped);
          pair.stages.typed.push_back(i);
          pair.stages.edges.push_back({.from = i, .to = i});
          pair.typed.push_back({.pipeline = spec::PipelineKind::kImage, .stages = {stage}});
          pair.typed_components.push_back(0);
        }
        auto codes = components::SpatialStageCodesInput(pair.typed.front());
        auto length = InitialRows(pair.stages.edges.front(), pair.typed.front());
        auto image = VisionInputOf(model->stages.back());
        if (!codes || !length || !image || codes->entries > UINT32_MAX || codes->codebooks != 1 ||
            image->align)
          return Error("invalid paired encoder inputs");
        if (auto ok = ReadKept(*artifact, "tokenizer.json", "embedding", parts.decoder_tokenizer);
            !ok)
          return Error(ok.error());
        auto text_shape = components::InferSpatialStage(pair.typed.front(), {1, *length, 1, 1},
                                                        format::Encoding::kI32);
        auto image_shape = components::InferSpatialStage(
            pair.typed.back(), {1, std::uint64_t{image->width} * image->height, 3, 1});
        if (!text_shape || !image_shape || *text_shape != *image_shape || text_shape->width != 1 ||
            text_shape->height != 1 || text_shape->images != 1 || !text_shape->channels ||
            text_shape->channels > UINT32_MAX)
          return Error("paired encoders must produce matching vectors");
        parts.embedding_dim = static_cast<std::uint32_t>(text_shape->channels);
        parts.embedding_context = *length;
        parts.embedding_vocab = static_cast<std::uint32_t>(codes->entries);
        parts.embedding_image = *image;
        parts.architecture = artifact->model().architecture;
        artifacts.push_back(std::make_shared<const artifact::Artifact>(std::move(*artifact)));
        admission = std::make_shared<const PipelineAdmission>(std::move(pair));
      } else {
        return Error("expected a pair encoder or two spatial encoders");
      }
    } else {
      const auto& id = *entry.composition;
      auto opened = artifact::OpenComposition(store / id, id);
      if (!opened) return Error(opened.error().ToString());
      composition = std::make_shared<const artifact::Composition>(std::move(*opened));
      std::vector<const artifact::Artifact*> views;
      for (const auto& component : composition->components()) {
        auto artifact = OpenInstalled(store, component.artifact);
        if (!artifact) return Error(artifact.error());
        if (artifact->model().architecture != component.architecture)
          return Error(
              std::format("component {}'s artifact architecture differs from the "
                          "composition's record",
                          component.role));
        artifacts.push_back(std::make_shared<const artifact::Artifact>(std::move(*artifact)));
        views.push_back(artifacts.back().get());
      }
      auto admitted = ReadPipelineAdmission(*composition, views);
      if (!admitted) return Error(admitted.error());
      admission = std::make_shared<const PipelineAdmission>(std::move(*admitted));
      parts.architecture = composition->architecture();
    }
    parts.stages = admission->stages;
    // An encoder serves a token stage's prompt only (P1c): refused, never
    // ignored, on a pipeline without one.
    if (!entry.encoders.empty() && !admission->token_component)
      return Error("a composition without a token stage takes no encoder");
    if (!admission->token_component && admission->stages.kind == spec::PipelineKind::kSpeech &&
        !admission->typed.empty()) {
      if (composition->architecture() == "KokoroModel") {
        // Kokoro-82M speech composition (slice P6c): config.json and voices/*.pt
        // are kept verbatim in the composition metadata.
        const auto cfg = composition->Metadata("config.json");
        if (!cfg) return Error("the kokoro composition keeps no config.json");
        parts.token_config = std::string(*cfg);
        for (const auto& src : composition->sources()) {
          const std::string_view n = src.name;
          if (n.starts_with("voices/") && n.ends_with(".pt") && n.size() > 10) {
            parts.kokoro_voices.emplace_back(n.substr(7, n.size() - 10));
          }
        }
        std::ranges::sort(parts.kokoro_voices);
        parts.kokoro_voice_loader =
            [composition](
                std::string_view voice) -> std::expected<std::vector<float>, std::string> {
          const auto bytes = composition->Metadata(std::format("voices/{}.pt", voice));
          if (!bytes)
            return std::unexpected(std::format("voice '{}' not found in composition", voice));
          return chat::KokoroParseVoicePt(*bytes);
        };
      } else {
        // A Whisper encoder-decoder speech composition (slice WH): its encoder's
        // audio.input contract and its decoder artifact's config, generation
        // controls and tokenizer metadata.
        if (auto audio = AudioInputOf(admission->typed.front().stages.front()))
          parts.audio_input = std::move(*audio);
        for (std::size_t k = 0; k < composition->components().size(); ++k) {
          if (composition->components()[k].role != "decoder") continue;
          const auto& dec = *artifacts[k];
          for (const auto& [name, into] : std::array<std::pair<std::string_view, std::string*>, 4>{
                   {{"config.json", &parts.token_config},
                    {"generation_config.json", &parts.token_generation},
                    {"tokenizer.json", &parts.decoder_tokenizer},
                    {"tokenizer_config.json", &parts.decoder_tokenizer_config}}})
            if (auto read = ReadKept(dec, name, "the decoder", *into); !read)
              return Error(read.error());
        }
      }
    }
    if (admission->token_component) {
      // The LLM its component artifact serves, as an alias of that
      // artifact with this entry's overrides would be.
      config::ModelEntry token = entry;
      token.composition.reset();
      token.drafter.reset();
      token.artifact = composition->components()[*admission->token_component].artifact;
      // A speech talker's control IDs and generation defaults (P6a-2g): the
      // checkpoint's config files its artifact keeps (meta/), read by the
      // speech adapter; none kept, none read.
      const auto& token_artifact = *artifacts[*admission->token_component];
      for (const auto& [name, into] : std::array<std::pair<std::string_view, std::string*>, 2>{
               {{"config.json", &parts.token_config},
                {"generation_config.json", &parts.token_generation}}})
        if (auto read = ReadKept(token_artifact, name, "the token stage", *into); !read)
          return Error(read.error());
      // Its codec's config.json (the waveform's rate).
      if (admission->stages.kind == spec::PipelineKind::kSpeech)
        for (std::size_t k = 0; k < composition->components().size(); ++k)
          if (composition->components()[k].role == "codec")
            if (auto read = ReadKept(*artifacts[k], "config.json", "the codec", parts.codec_config);
                !read)
              return Error(read.error());
      auto facts = ReadArtifactFacts(token, store);
      if (!facts) return Error(std::format("the token stage: {}", facts.error()));
      // A decision record is at most its template's max_length tokens: the
      // token stage's default context is twice that (room for the runtime's
      // context margin; 32,768 for Clef, capped at the backbone's trained
      // context for Clef-Omni's 65,536), an entry's `context` overriding it.
      if (const auto* form = spec::DecisionTemplateOf(composition->architecture());
          form != nullptr && form->max_length != 0 && !token.Integer("context")) {
        std::int64_t ctx = std::int64_t{2} * form->max_length;
        if (facts->trained_context && *facts->trained_context > 0)
          ctx = std::min<std::int64_t>(ctx, static_cast<std::int64_t>(*facts->trained_context));
        token.overrides["context"] = ctx;
      }
      const auto dev_facts = providers::QueryDeviceFacts(node.device_ordinal());
      const std::uint64_t dev_l2_bytes = dev_facts ? dev_facts->l2_cache_bytes : 0U;
      auto settings = ResolveSettings(token, *facts, nullptr, options.plain,
                                      options.trained_max_context, dev_l2_bytes);
      if (!settings) return Error(std::format("the token stage: {}", settings.error()));
      if (admission->stages.kind == spec::PipelineKind::kDecision)
        settings->pipeline = spec::PipelineKind::kDecision;
      // A tap edge reads the token stage's hidden rows: its hidden prompt
      // chunks are measured at setup.
      auto token_options = options.token;
      token_options.hidden_prompts =
          admission->stages.edges.front().kind == spec::PipelineEdgeKind::kTap;
      // A speech talker's tap edge (P6a-2f): its generation's side steps
      // (Branch::BeginSideStep) are measured at setup too.
      token_options.side_steps =
          token_options.hidden_prompts && admission->stages.kind == spec::PipelineKind::kSpeech;
      // An optional speaker encoder stage (segment 2, P6a-Base): read its
      // audio.input contract and enable injected rows on side-step prompts so
      // cloned speaker embeddings can be injected onto the prompt's speaker row.
      if (admission->stages.kind == spec::PipelineKind::kSpeech && admission->typed.size() >= 3) {
        if (auto spk_audio = AudioInputOf(admission->typed[2].stages.front())) {
          parts.speaker_audio_input = std::move(*spk_audio);
          parts.speaker_identity = composition->id();
          token_options.injected_prompts = true;
          token_options.media_rows = std::max<std::uint32_t>(token_options.media_rows, 1U);
        } else if (composition->architecture() == "BreezeTTSSpeechPipeline") {
          token_options.injected_prompts = true;
          token_options.media_rows = std::max<std::uint32_t>(token_options.media_rows, 1U);
        }
      }
      if (!entry.encoders.empty()) {
        // A token stage with its vision encoder (slice P1c: a decision
        // record's images), served as D-129's vision LLM is: its prompts
        // take the encoder's rows (injected prompts, its media chunk the
        // encoder's rows an image, known once the encoder's first geometry
        // compiled: VisionLlm::Setup, before the LLM's build).
        if (options.startup_cap == 0)
          return Error("the token stage's encoder needs paid startup host memory");
        if (admission->stages.edges.front().kind != spec::PipelineEdgeKind::kTap)
          return Error("only a tap edge's token stage takes an encoder's rows");
        auto layout = std::make_shared<VisionLayout>();
        token_options.injected_prompts = true;
        LlmBuild inner = [&node, store, token, index, token_options,
                          layout](const ModelSettings& resolved) mutable {
          auto built = token_options;
          built.media_rows = layout->media_rows;
          built.windowed_spans = layout->windowed_spans;
          return ComponentLlmBuild(node, store, token, index, std::move(built))(resolved);
        };
        parts.token = std::make_unique<VisionLlm>(
            node, token, *settings, roles, index, std::move(inner), options.reader,
            ComponentVisionEncoderBuilds(node, store, entry.encoders, index, options.startup_cap),
            layout);
      } else {
        parts.token = std::make_unique<Llm>(
            node, token, *settings, roles, index,
            ComponentLlmBuild(node, store, token, index, std::move(token_options)), options.reader);
      }
    }
    parts.hidden = EngineHiddenExport();
    parts.typed = [&node, index, cap = options.startup_cap, store = store, composition, artifacts,
                   admission, target_policy = options.token.target_policy](
                      const ModelSettings&,
                      Llm* token) -> std::expected<EnginePipelineTyped, std::string> {
      if (cap == 0) return Error("a pipeline's typed stages need paid startup host memory");
      auto allowance = serving_support::AdmitStartup(node, 65536, cap);
      if (!allowance) return Error(allowance.error());
      auto held = std::make_shared<TypedModel>();
      held->allowance = *allowance;
      held->composition = composition;
      held->artifacts = artifacts;
      EnginePipelineTyped out;
      if (target_policy) {
        auto parsed = planner::ParsePolicy(*target_policy);
        if (!parsed) return std::unexpected(parsed.error());
        out.policy = std::move(*parsed);
      } else {
        out.policy = planner::Policy{};
      }
      auto source = std::make_shared<PipelineTypedSource>();
      source->first = admission->stages.edges.front();
      source->stages = admission->typed;
      source->edges = admission->stages.edges;
      source->sink_layouts = !planner::Disabled(out.policy, "layout_sinking");
      // One PagedWeights per distinct component: typed stages of one
      // component (a codec's decoder and vocoder) share its registration.
      std::map<std::uint32_t, std::uint16_t> opened;
      for (std::size_t t = 0; t < admission->typed.size(); ++t) {
        const auto component = admission->typed_components[t];
        const auto& artifact = artifacts[component];
        auto inventory = spec::SourceOf(*artifact);
        if (!inventory) return Error(inventory.error());
        source->tables.push_back(std::move(inventory->tensors));
        if (const auto known = opened.find(component); known != opened.end()) {
          source->weights.push_back(known->second);
          continue;
        }
        const auto slot = static_cast<std::uint16_t>(out.weights.size());
        opened.emplace(component, slot);
        source->weights.push_back(slot);
        auto& resources = held->resources.emplace_back();
        for (std::uint32_t r = 0; r < artifact->resources().size(); ++r) {
          const auto& resource = artifact->resources()[r];
          for (const auto& role : resource.roles) resources.emplace(role, r);
        }
        auto weights = std::make_unique<en::PagedWeights>();
        if (auto read = weights->Open(artifact, store / artifact->id()); !read)
          return Error(read.error());
        held->weights.push_back(weights.get());
        const auto groups = weights->artifact().layout().groups.size();
        out.weights.push_back({.weights = std::move(weights),
                               .places = std::vector(groups, en::GroupPlace::kDevice),
                               .slabs = {}});
      }
      source->address = [held, slots = source->weights](std::size_t stage,
                                                        std::string_view tensor) -> std::uint64_t {
        if (stage >= slots.size()) return 0;
        const auto slot = slots[stage];
        const auto at = held->resources[slot].find(tensor);
        return at == held->resources[slot].end()
                   ? 0
                   : held->weights[slot]->resource_address(at->second);
      };
      const auto& allowance_ptr = *allowance;
      source->charge = [allowance_ptr, &node, cap](std::uint64_t bytes) {
        return ChargeExecutionMetadata(allowance_ptr, bytes, &node, cap);
      };
      source->release = [allowance_ptr](std::uint64_t bytes) { allowance_ptr->Release(bytes); };
      source->trim = [allowance_ptr, &node] {
        return serving_support::TrimExecutionMetadata(allowance_ptr, node);
      };
      source->identity = base::Sha256{}
                             .Update("llmp-pipeline")
                             .Update(composition ? composition->id() : artifacts.front()->id())
                             .Finish();
      // What the token stage lends (admission allowed only its row-read
      // tables, components::WithBorrowed): its artifact's tensors, each at
      // its address in the token runner's resident weights.
      if (admission->token_component && token != nullptr &&
          !token->runner().stage_weights().empty()) {
        const auto& lender = admission->spec.stages[*admission->stages.token];
        const auto* weights = token->runner().stage_weights().front().weights.get();
        const auto& artifact = artifacts[*admission->token_component];
        auto inventory = spec::SourceOf(*artifact);
        if (!inventory) return Error(inventory.error());
        std::map<std::string, std::uint32_t, std::less<>> lent;
        for (std::uint32_t r = 0; r < artifact->resources().size(); ++r) {
          const auto& resource = artifact->resources()[r];
          for (const auto& role : resource.roles) lent.emplace(role, r);
        }
        source->lender = lender.name;
        source->lent = std::move(inventory->tensors);
        source->lent_address = [weights, lent = std::move(lent)](std::string_view tensor) {
          const auto at = lent.find(tensor);
          return at == lent.end() || weights == nullptr ? std::uint64_t{0}
                                                        : weights->resource_address(at->second);
        };
        out.borrowed.push_back(weights);
      }
      auto backend = en::CreateDeviceBackend(node, static_cast<std::uint32_t>(index));
      if (!backend) return Error(backend.error());
      held->backend = std::move(*backend);
      if (auto declared = held->backend->Declare({}, source->charge, source->release); !declared)
        return Error(declared.error());
      if (auto funded = held->backend->FundConstruction(source->charge, source->release); !funded)
        return Error(funded.error());
      // Its arithmetic changes (D-126): each typed stage's sites joined with
      // the device's accepted evidence, per geometry; speech pipelines take
      // kSpeech evidence, while other typed pipelines (e.g. encoder towers)
      // stay strictly on kEncoder.
      const auto num_pipeline = admission->stages.kind == spec::PipelineKind::kSpeech
                                    ? NumericalPipeline::kSpeech
                                    : NumericalPipeline::kEncoder;
      // Encoder TF32 evidence covers vision towers. A pair classifier's
      // scalar probability needs its own evidence before changing arithmetic.
      if (composition)
        source->numerics = [held, identity = source->identity, num_pipeline](
                               std::size_t t, const spec::ModelSpec& alone,
                               const ir::Graph& graph) {
          return AdmittedTypedNumerics(
              identity, graph, alone, static_cast<std::uint16_t>(t), held->backend->device(),
              held->backend->Backend().ConstructionFunding(), num_pipeline);
        };
      BindPipelineTyped(source, out);
      // The first geometry: one owner of one row, or of an image's pixels
      // (the executor grows to a batch's measured geometry as images do,
      // GrowWorkspace).
      const auto rows = InitialRows(source->first, source->stages.front());
      if (!rows) return Error(rows.error());
      const auto initial = InitialInput(source->first, source->stages.front(), *rows);
      // A decision head's ports at the smallest geometry (one row,
      // question, option and token), zero: it is measured, not run.
      std::vector<components::SpatialInput> ports;
      std::vector<std::vector<std::byte>> port_bytes;
      const auto& first_links = source->stages.front().stages.front().links;
      const bool takes_ports = std::ranges::any_of(first_links, [](const spec::GraphLink& l) {
        return l.input_port || l.auxiliary_port || l.carry_port;
      });
      if (admission->stages.kind == spec::PipelineKind::kDecision && takes_ports) {
        ports =
            components::DecisionPortShapes({.rows = 1, .questions = 1, .options = 1, .tokens = 1});
        for (const auto& port : ports)
          port_bytes.emplace_back(port.shape.width * port.shape.height * 4);
      } else if (composition && composition->architecture() == "KokoroModel" && takes_ports) {
        ports = {components::SpatialInput{
            .owner = 0, .slot = 0, .shape = {1, 1, 128, 1}, .encoding = format::Encoding::kF32}};
        port_bytes.emplace_back(128 * 4);
      } else if (takes_ports) {
        // A tap stage whose port 0 is frame codes and port 1 their
        // sampling rows (the Qwen3-TTS code predictor's, P6a-2d, P6a-2h):
        // one row's, zero (greedy rows at temperature 0).
        if (auto codes = components::SpatialStagePortCodes(source->stages.front(), 0)) {
          ports = {components::SpatialInput{.owner = 0,
                                            .slot = 0,
                                            .shape = {codes->codebooks, *rows, 1, 1},
                                            .encoding = format::Encoding::kI32}};
          port_bytes.emplace_back(codes->codebooks * *rows * 4);
          if (auto blocks = components::SpatialStageSampleBlocks(source->stages.front(), 1)) {
            if (*blocks == 0) return Error("a stage's samples disagree on their rows' blocks");
            const auto sampled = static_cast<std::uint32_t>(*blocks * *rows);
            ports.push_back(
                {.owner = 0,
                 .slot = 1,
                 .shape = {static_cast<std::uint32_t>(ir::kSampleRowWords), sampled, 1, 1},
                 .encoding = format::Encoding::kI32});
            port_bytes.emplace_back(ir::kSampleRowWords * sampled * 4);
          }
        }
      }
      // A dynamic image input's first geometry is its planes (P3a-3).
      std::optional<components::SpatialShape> shape;
      if (source->first.kind == spec::PipelineEdgeKind::kRequest) {
        if (auto image = VisionInputOf(source->stages.front().stages.front());
            image && image->align != 0)
          shape = components::SpatialShape{image->width, image->height,
                                           source->stages.front().stages.front().stream.width, 1};
        // An audio input's first geometry is its planes [bins, frames, 1] (P4)
        // or [frames, 1, bins] for Whisper (WH).
        if (auto audio = AudioInputOf(source->stages.front().stages.front()))
          shape = audio->mel.style == chat::MelStyle::kWhisper
                      ? components::SpatialShape{audio->max_frames, 1, audio->mel.bins, 1}
                      : components::SpatialShape{audio->mel.bins, audio->max_frames, 1, 1};
        // A codec's [codebooks, frames] (P6a-1).
        if (auto codes = components::SpatialStageCodesInput(source->stages.front()))
          shape = components::SpatialShape{codes->codebooks, *rows / codes->codebooks, 1, 1};
      }
      const std::array owners{PipelineOwner{.rows = *rows,
                                            .staged = initial,
                                            .shape = shape,
                                            .ports = ports,
                                            .port_bytes = port_bytes}};
      auto geometry =
          out.batch_geometry(owners, std::make_shared<std::vector<PipelineOutput>>(owners.size()));
      if (!geometry) return Error(geometry.error());
      out.keep = held;
      out.architecture =
          composition ? composition->architecture() : artifacts.front()->model().architecture;
      out.construction = held->allowance;
      out.geometry_keep = geometry->keep;
      out.identity = geometry->identity;
      out.stages = std::move(geometry->stages);
      out.request = std::move(geometry->request);
      out.backend = std::make_shared<kernels::StepBackend>(held->backend->Backend());
      out.kernel_memory = en::BackendKernelMemory(*held->backend, "pipeline typed");
      out.prepare = [held](std::span<const std::uint64_t> bases) -> Status {
        if (auto bound = held->backend->BindWorkspaces(bases); !bound) return Error(bound.error());
        return {};
      };
      // One launch over the pool's virtual capacity serves every geometry
      // (as the image's): a step draws within its measured envelope, which
      // the executor checks against its geometry's pool prefix; no lanes.
      out.launch = [held](providers::AddressRange pool)
          -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
        return held->backend->Launch(pool, /*allow_lanes=*/false);
      };
      out.retire = [held] { held->backend->ReleaseWorkspaces(); };
      return out;
    };
    return parts;
  };
}

}  // namespace llmp::runtime
