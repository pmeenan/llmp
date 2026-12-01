// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/component_build_vision.h"

#include <array>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "base/sha256.h"
#include "engine/device_backend.h"
#include "engine/paged_weights.h"
#include "runtime/audio_input.h"
#include "runtime/component_admission.h"
#include "runtime/model_settings.h"
#include "runtime/serving_support.h"
#include "runtime/vision_input.h"
#include "spec/stored.h"

namespace llmp::runtime {
namespace {
namespace en = engine;
using serving_support::ChargeExecutionMetadata;
using serving_support::Error;

// The encoder's retained source: its weights (owned by the staged
// executor's parts, borrowed here for addresses), each bound tensor's
// resource, and the device backend its programs lower through.
struct EncoderModel {
  std::shared_ptr<en::ExecutionMetadataAllowance> allowance;
  std::shared_ptr<const artifact::Artifact> artifact;
  en::PagedWeights* weights = nullptr;
  std::map<std::string, std::uint32_t, std::less<>> resources;
  std::unique_ptr<kernels::DeviceBackend> backend;
};

}  // namespace

VisionEncoderBuild ComponentVisionEncoderBuild(en::PagedNode& node, std::filesystem::path store,
                                               std::string encoder, int index,
                                               std::uint64_t startup_cap,
                                               std::optional<bool> audio_wrap_clip) {
  return [&node, store = std::move(store), encoder = std::move(encoder), index, cap = startup_cap,
          audio_wrap_clip]() -> std::expected<VisionEncoderParts, std::string> {
    if (cap == 0) return Error("a vision encoder needs paid startup host memory");
    auto opened = OpenInstalled(store, encoder);
    if (!opened) return Error(opened.error());
    auto artifact = std::make_shared<const artifact::Artifact>(std::move(*opened));
    if (auto admitted = ReadEncoderAdmission(*artifact); !admitted) return Error(admitted.error());
    auto stored = spec::StoredSpec(*artifact);
    if (!stored) return Error(stored.error());
    const spec::Stage& stage = stored->stages.front();
    // An image encoder's input contract, or an audio encoder's (P4).
    auto audio = AudioInputOf(stage);
    auto image = audio ? std::expected<chat::ImageInputSpec, std::string>(chat::ImageInputSpec{})
                       : VisionInputOf(stage);
    if (!image) return Error(image.error());
    // Compiled alone, the encoder stage is a stateless spatial stage (as a
    // composite pipeline's typed stage is, ReadPipelineAdmission).
    spec::ModelSpec alone{.pipeline = spec::PipelineKind::kImage, .stages = {stage}};
    alone.stages[0].artifact = 0;
    alone.stages[0].reads.clear();
    auto inventory = spec::SourceOf(*artifact);
    if (!inventory) return Error(inventory.error());

    auto allowance = serving_support::AdmitStartup(node, 65536, cap);
    if (!allowance) return Error(allowance.error());
    auto held = std::make_shared<EncoderModel>();
    held->allowance = *allowance;
    held->artifact = artifact;
    for (std::uint32_t r = 0; r < artifact->resources().size(); ++r) {
      const auto& resource = artifact->resources()[r];
      if (resource.part != format::PartRole::kData) continue;
      for (const auto& role : resource.roles) held->resources.emplace(role, r);
    }
    VisionEncoderParts out;
    auto& typed = out.typed;
    auto weights = std::make_unique<en::PagedWeights>();
    if (auto read = weights->Open(artifact, store / artifact->id()); !read)
      return Error(read.error());
    held->weights = weights.get();
    const auto groups = weights->artifact().layout().groups.size();
    typed.weights.push_back({.weights = std::move(weights),
                             .places = std::vector(groups, en::GroupPlace::kDevice),
                             .slabs = {}});

    auto source = std::make_shared<PipelineTypedSource>();
    source->first = {.from = 0, .to = 0, .kind = spec::PipelineEdgeKind::kRequest};
    source->stages = {std::move(alone)};
    source->tables.push_back(std::move(inventory->tensors));
    source->address = [held](std::size_t stage, std::string_view tensor) -> std::uint64_t {
      if (stage != 0) return 0;
      const auto at = held->resources.find(tensor);
      return at == held->resources.end() ? 0 : held->weights->resource_address(at->second);
    };
    const auto& allowance_ptr = *allowance;
    source->charge = [allowance_ptr, &node, cap](std::uint64_t bytes) {
      return ChargeExecutionMetadata(allowance_ptr, bytes, &node, cap);
    };
    source->release = [allowance_ptr](std::uint64_t bytes) { allowance_ptr->Release(bytes); };
    source->trim = [allowance_ptr, &node] {
      return serving_support::TrimExecutionMetadata(allowance_ptr, node);
    };
    source->identity = base::Sha256{}.Update("llmp-vision-encoder").Update(artifact->id()).Finish();

    auto backend = en::CreateDeviceBackend(node, static_cast<std::uint32_t>(index));
    if (!backend) return Error(backend.error());
    held->backend = std::move(*backend);
    if (auto declared = held->backend->Declare({}, source->charge, source->release); !declared)
      return Error(declared.error());
    if (auto funded = held->backend->FundConstruction(source->charge, source->release); !funded)
      return Error(funded.error());
    // Its arithmetic changes (D-126): the tower's sites joined with the
    // device's accepted evidence, per geometry (VEncFA's F16 K/V attention).
    source->numerics = [held, identity = source->identity](
                           std::size_t t, const spec::ModelSpec& alone, const ir::Graph& graph) {
      return AdmittedTypedNumerics(identity, graph, alone, static_cast<std::uint16_t>(t),
                                   held->backend->device(),
                                   held->backend->Backend().ConstructionFunding());
    };
    BindPipelineTyped(source, typed);

    // The first geometry: one image (the executor grows to a batch's
    // geometry as images do; a dynamic geometry's images install their own,
    // VisionLlm::Encode). Its zero pixels are measured, not run.
    // An audio encoder's: one whole window's features [bins, frames, 1].
    const std::uint64_t first_width = audio ? audio->mel.bins : image->width;
    const std::uint64_t first_height = audio ? audio->max_frames : image->height;
    const std::uint64_t pixels = first_width * first_height;
    if (pixels == 0 || pixels > UINT32_MAX)
      return Error("an image input's pixels exceed a typed owner's rows");
    const std::vector<std::byte> initial(pixels * stage.stream.width * sizeof(float));
    const bool dynamic = image->align != 0;
    const std::array owners{PipelineOwner{
        .rows = static_cast<std::uint32_t>(pixels),
        .staged = initial,
        .shape = dynamic || audio ? std::optional(components::SpatialShape{
                                        first_width, first_height, stage.stream.width, 1})
                                  : std::nullopt}};
    auto geometry =
        typed.batch_geometry(owners, std::make_shared<std::vector<PipelineOutput>>(owners.size()));
    if (!geometry) return Error(geometry.error());
    // The rows an image: the last stage's output, its width x height rows
    // of its channels.
    if (geometry->stages.empty() || !geometry->stages.back().graph ||
        geometry->stages.back().graph->outputs().size() != 1)
      return Error("the encoder's graph does not output one image's rows");
    const auto shape = geometry->stages.back().graph->outputs().front().shape;
    std::uint64_t rows = shape.width * shape.height;
    if (shape.images != 1 || rows == 0 || rows > UINT32_MAX || shape.channels == 0 ||
        shape.channels > UINT32_MAX)
      return Error(std::format("the encoder's output [{}, {}, {}, {}] is not one image's rows",
                               shape.width, shape.height, shape.channels, shape.images));
    auto alone_spec = std::make_shared<const spec::ModelSpec>(source->stages.front());
    if (dynamic) {
      // The most rows an image takes: its largest geometry's, one alignment
      // cell wide and as tall as the pixel bound allows (each image's own
      // are its fitted size's, EncoderRowsOf).
      if (image->max_pixels == 0)
        return Error("a dynamic image input states no pixel bound (max_pixels)");
      const std::uint64_t cell = image->align;
      const std::uint64_t tallest = image->max_pixels / cell / cell * cell;
      auto largest = components::InferSpatialStage(
          *alone_spec, components::SpatialShape{cell, tallest, stage.stream.width, 1});
      if (!largest)
        return Error(std::format("the encoder's largest geometry: {}", largest.error()));
      rows = largest->width * largest->height;
      if (largest->images != 1 || largest->channels != shape.channels || rows == 0 ||
          rows > UINT32_MAX)
        return Error("the encoder's largest geometry outputs no image's rows");
    }
    std::uint64_t slices = 1;
    if (!audio && !stage.layers.empty() && !stage.layers.front().components.empty()) {
      if (const spec::Param* ds = stage.layers.front().components.front().Find("deepstack_layers");
          ds != nullptr) {
        if (const auto* layers = std::get_if<std::vector<std::int64_t>>(&ds->value)) {
          slices += layers->size();
        }
      }
    }
    if (shape.channels % slices != 0)
      return Error(std::format("the encoder's {} output channels do not divide across {} slices",
                               shape.channels, slices));
    const auto row_width = static_cast<std::uint32_t>(shape.channels / slices);
    auto contract =
        VisionContractOf(stage, artifact->id(), static_cast<std::uint32_t>(rows), row_width);
    if (!contract) return Error(contract.error());
    // A matched A/B's clip wrap in place of the spec's (S2's diagnostic).
    if (audio_wrap_clip && contract->audio) contract->audio_input.wrap_clip = *audio_wrap_clip;
    contract->stage = std::move(alone_spec);
    out.contract = std::move(*contract);

    typed.keep = held;
    typed.architecture = artifact->model().architecture;
    typed.construction = held->allowance;
    typed.geometry_keep = geometry->keep;
    typed.identity = geometry->identity;
    typed.stages = std::move(geometry->stages);
    typed.request = std::move(geometry->request);
    typed.backend = std::make_shared<kernels::StepBackend>(held->backend->Backend());
    typed.policy = planner::Policy{};
    typed.kernel_memory = en::BackendKernelMemory(*held->backend, "vision encoder");
    typed.prepare = [held](std::span<const std::uint64_t> bases) -> Status {
      if (auto bound = held->backend->BindWorkspaces(bases); !bound) return Error(bound.error());
      return {};
    };
    // One launch over the pool's virtual capacity serves every geometry
    // (as a composite pipeline's typed stages): no lanes.
    typed.launch = [&node,
                    held]() -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
      return held->backend->Launch(
          {.base = node.pool().base, .size = base::Bytes(node.pool().capacity_bytes)},
          /*allow_lanes=*/false);
    };
    typed.retire = [held] { held->backend->ReleaseWorkspaces(); };
    return out;
  };
}

std::vector<VisionEncoderBuild> ComponentVisionEncoderBuilds(
    en::PagedNode& node, const std::filesystem::path& store,
    const std::vector<std::string>& encoders, int index, std::uint64_t startup_cap,
    std::optional<bool> audio_wrap_clip) {
  std::vector<VisionEncoderBuild> out;
  out.reserve(encoders.size());
  for (const auto& encoder : encoders)
    out.push_back(
        ComponentVisionEncoderBuild(node, store, encoder, index, startup_cap, audio_wrap_clip));
  return out;
}

}  // namespace llmp::runtime
