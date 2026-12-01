// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "runtime/component_image_build.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <utility>

#include "base/bytes.h"
#include "base/json.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "engine/device_backend.h"
#include "engine/expert_slab.h"
#include "engine/support.h"
#include "ir/infer.h"
#include "model/video_ltx25.h"
#include "planner/construction.h"
#include "planner/policy.h"
#include "platform/files.h"
#include "platform/host_probe.h"
#include "platform/kept_files.h"
#include "providers/device_runtime.h"
#include "runtime/component_admission.h"
#include "runtime/component_bindings.h"
#include "runtime/image_stage.h"
#include "runtime/memory_guard.h"
#include "runtime/numerical_evidence.h"
#include "runtime/serving_support.h"
#include "spec/image_spatial.h"
#include "spec/stored.h"
#include "tokenizer/hf.h"

namespace llmp::runtime {
namespace {
namespace en = engine;
namespace co = components;
namespace md = model;
using en::support::Error;
// The text graph remains profile-backed in this slice. Flow and VAE topology
// comes from stored artifacts and is prepaid separately with StoredBindingBytes
// before parsing or copying any of their bindings. Request-sized ports, pixels
// and schedules are separately paid below.
std::uint64_t SourceTextMappingBytes(const md::ImageProfile& p) {
  const std::uint64_t roles =
      1 + (std::uint64_t{p.text.layers} * static_cast<std::uint64_t>(md::TextTensor::kCount));
  const std::uint64_t components = (std::uint64_t{p.text.layers} * 17) + 2;
  return (roles * 4096) + (components * 8192);
}
using serving_support::ChargeExecutionMetadata;
using serving_support::Paid;
struct RequestGeometry {
  std::uint32_t width = 0, height = 0, grid_width = 0, grid_height = 0;
  std::uint32_t rows = 0, prompt_rows = 0, text_rows = 0, steps = 0;
  std::uint64_t latent_elements = 0, pixels = 0, variable_bytes = 0;
};
std::expected<RequestGeometry, std::string> RequestOf(const ImageGenerationRequest& source,
                                                      const ModelSettings& settings,
                                                      const md::ImageProfile& profile) {
  RequestGeometry r;
  if ((source.width == 0) != (source.height == 0))
    return Error("image request requires both output dimensions or neither");
  r.width = source.width ? source.width : settings.image_size.value;
  r.height = source.height ? source.height : settings.image_size.value;
  r.steps = settings.image_steps.value;
  if (!r.steps || source.prompt.size() > INT32_MAX)
    return Error("image request dimensions, scheduler count or prompt/drop are invalid");
  r.prompt_rows = static_cast<std::uint32_t>(source.prompt.size());
  auto stage_geometry =
      ImageStageDimensionsOf(profile, {r.width, r.height, r.prompt_rows, source.drop});
  if (!stage_geometry) return Error(stage_geometry.error());
  r.grid_width = stage_geometry->width;
  r.grid_height = stage_geometry->height;
  r.text_rows = stage_geometry->text_rows;
  r.rows = stage_geometry->rows;
  const auto channels = profile.vae.PackedChannels();
  r.latent_elements = std::uint64_t{r.rows} * channels;
  r.pixels = std::uint64_t{r.width} * r.height;
  if (profile.denoiser.in_channels != channels || source.noise.size() != r.latent_elements ||
      r.pixels > std::uint64_t{PTRDIFF_MAX} / (4 * sizeof(float)))
    return Error("image noise or output extent differs from request geometry");
  // Initial F32 port, output RGBA8, sequence (text + steps*flow + decoder),
  // and scheduler's t/sigmas/timesteps. Double capacities cover each vector;
  // scheduler's push_back can retain twice its step count while t is live.
  const std::uint64_t schedule = ((5 * std::uint64_t{r.steps}) + 2) * sizeof(float);
  r.variable_bytes = 2 * r.latent_elements * sizeof(float);
  for (const auto term : {2 * r.pixels * 4, schedule,
                          2 * ((2 * std::uint64_t{r.steps}) + 3) * sizeof(ImageInvocation)})
    if (__builtin_add_overflow(r.variable_bytes, term, &r.variable_bytes))
      return Error("image request construction bound overflows");
  return r;
}
struct ImageRequestOwner {
  Paid paid;
  std::shared_ptr<const ImageFamily> family;
  ImageGenerationRequest source;
  RequestGeometry request;
  std::vector<float> sigmas, timesteps, guidance;
  std::vector<std::byte> pixels;
};
constexpr std::uint64_t kRequestOwnerBytes =
    (2 * sizeof(ImageRequestOwner)) + (2 * sizeof(ImageRequest)) + (4 * sizeof(ImagePort)) + 4096;

base::Sha256Digest RequestLayoutDigest(const spec::ImageMapping& mapping,
                                       const RequestGeometry& geometry, std::uint32_t drop,
                                       std::span<const ConditionImageInput> conds = {}) {
  base::Sha256 layout;
  layout.Update(conds.empty() ? "llmp-image-request-layout-v2" : "llmp-image-edit-layout-v1");
  layout.Update(mapping.architecture);
  for (const auto& input : mapping.host_inputs) {
    const std::array<std::uint32_t, 3> facts{input.stage, input.slot,
                                             static_cast<std::uint32_t>(input.value)};
    layout.Update(std::as_bytes(std::span(facts)));
  }
  const std::array shape{geometry.width, geometry.height, geometry.prompt_rows, drop};
  layout.Update(std::as_bytes(std::span(shape)));
  if (!conds.empty()) {
    const auto count = static_cast<std::uint32_t>(conds.size());
    layout.Update(std::as_bytes(std::span(&count, 1)));
    for (const auto& c : conds) {
      const std::array c_facts{c.width, c.height, c.text_slot_start, c.merged_tokens};
      layout.Update(std::as_bytes(std::span(c_facts)));
    }
  }
  return layout.Finish();
}
// A batch of images denoised as one (slice IMGB): its members' geometries
// (one output size, step count and latent rows), the batch's text rows (its
// longest member's) and its text stages (one for each distinct drop, the
// members with it its owners, in order of first appearance). A shorter
// member's prompt is padded to the batch's text rows with its last token:
// the text encoder is causal, so its own rows are unchanged, and in the
// denoiser its padding rows are hidden from every other row and attend only
// themselves.
struct BatchGeometry {
  struct TextGroup {
    std::uint32_t prompt_rows = 0, drop = 0;
    std::vector<std::uint32_t> members;
  };
  std::vector<RequestGeometry> members;
  std::vector<std::uint32_t> drops;
  std::vector<TextGroup> groups;
  std::uint32_t text_rows = 0, joint = 0;
  std::uint32_t images() const { return static_cast<std::uint32_t>(members.size()); }
};
bool HasJointMask(const spec::ImageMapping& mapping) {
  return std::ranges::any_of(mapping.host_inputs, [](const spec::ImageHostInput& in) {
    return in.stage == 1 && in.value == spec::ImageInputValue::kJointMask;
  });
}
std::expected<BatchGeometry, std::string> BatchOf(std::span<const ImageGenerationRequest> sources,
                                                  const ModelSettings& settings,
                                                  const md::ImageProfile& profile,
                                                  bool has_joint_mask) {
  if (sources.empty() || sources.size() > co::kMaxSpatialOwners)
    return Error("an image batch takes one to sixteen images");
  BatchGeometry b;
  for (const auto& source : sources) {
    auto r = RequestOf(source, settings, profile);
    if (!r) return Error(r.error());
    if (!b.members.empty() &&
        (r->width != b.members.front().width || r->height != b.members.front().height ||
         r->steps != b.members.front().steps || r->rows != b.members.front().rows))
      return Error("an image batch's images differ in size or steps");
    if (!b.members.empty() && !has_joint_mask && r->text_rows != b.members.front().text_rows)
      return Error("an image batch without a joint mask requires equal prompt lengths");
    b.text_rows = std::max(b.text_rows, r->text_rows);
    b.drops.push_back(source.drop);
    b.members.push_back(*r);
  }
  for (std::uint32_t member = 0; member < b.images(); ++member) {
    const auto drop = b.drops[member];
    if (drop > INT32_MAX - b.text_rows) return Error("an image batch's prompt rows overflow");
    const auto prompt_rows = b.text_rows + drop;
    auto group = std::ranges::find_if(b.groups, [&](const BatchGeometry::TextGroup& g) {
      return g.prompt_rows == prompt_rows && g.drop == drop;
    });
    if (group == b.groups.end()) group = b.groups.insert(b.groups.end(), {prompt_rows, drop, {}});
    group->members.push_back(member);
  }
  if (b.members.front().rows > UINT32_MAX - b.text_rows)
    return Error("an image batch's joint rows overflow");
  b.joint = b.text_rows + b.members.front().rows;
  return b;
}
base::Sha256Digest BatchLayoutDigest(const spec::ImageMapping& mapping, const BatchGeometry& b) {
  // One image keeps its own layout (the single image's geometry).
  if (b.images() == 1) return RequestLayoutDigest(mapping, b.members.front(), b.drops.front());
  base::Sha256 layout;
  layout.Update("llmp-image-batch-layout-v1");
  layout.Update(mapping.architecture);
  for (const auto& input : mapping.host_inputs) {
    const std::array<std::uint32_t, 3> facts{input.stage, input.slot,
                                             static_cast<std::uint32_t>(input.value)};
    layout.Update(std::as_bytes(std::span(facts)));
  }
  const std::array shape{b.members.front().width, b.members.front().height, b.images()};
  layout.Update(std::as_bytes(std::span(shape)));
  for (std::uint32_t i = 0; i < b.images(); ++i) {
    const std::array member{b.members[i].prompt_rows, b.drops[i]};
    layout.Update(std::as_bytes(std::span(member)));
  }
  return layout.Finish();
}
}  // namespace
struct ImageGenerationModel {
  Paid paid;
  std::shared_ptr<ImageGenerationSource> source;
  std::shared_ptr<const ImageFamily> family;
  planner::Policy policy;
  std::vector<std::vector<md::ImageTensor>> source_tensors;
  std::map<std::string, std::vector<std::pair<std::string, format::PartRole>>, std::less<>>
      text_split_parts;
  std::vector<spec::ModelSpec> stored_specs;
  std::uint64_t stored_spec_bytes = 0;
  std::vector<std::vector<co::BoundTensor>> tables;
  std::vector<std::vector<std::uint32_t>> resource_ids;
  std::vector<std::vector<std::uint64_t>> role_expert_pitches;
  std::map<ir::WeightRef, std::uint64_t> expert_pitch;
  std::vector<en::PagedWeights*> weights;
  std::vector<std::uint64_t> compiler_limits;
  // Optional Qwen-Image-2.1 edit weights (present when artifact was imported with them).
  bool has_vision_tower = false;
  bool has_vae_encoder = false;
  md::ImageVisionTowerProfile vision_profile{};
  md::ImageVaeEncoderProfile vae_enc_profile{};
  std::vector<md::ImageTensor> vision_source_tensors;
  std::vector<co::BoundTensor> vision_table;
  std::vector<std::uint32_t> vision_resource_ids;
  std::vector<md::ImageTensor> vae_enc_source_tensors;
  std::vector<co::BoundTensor> vae_enc_table;
  std::vector<std::uint32_t> vae_enc_resource_ids;
  std::uint64_t vision_compiler_limit = 0;
  std::uint64_t vae_enc_compiler_limit = 0;
  std::unique_ptr<kernels::DeviceBackend> backend;
};
namespace {
// A geometry's staged stages: an image batch's text stages (one each
// distinct prompt length), then the denoiser and the decoder; `roles` each
// one's pipeline stage (0 text, 1 denoiser, 2 decoder), whose weights it reads.
struct WeightPartKey {
  ir::WeightRef ref;
  format::PartRole part = format::PartRole::kData;
  auto operator<=>(const WeightPartKey&) const = default;
};
struct ImageGeometryOwner {
  Paid paid;
  std::shared_ptr<ImageGenerationModel> model;
  std::vector<std::uint16_t> roles;
  std::vector<std::map<WeightPartKey, std::uint32_t>> resources;
  std::vector<std::shared_ptr<const co::SpatialGraph>> graphs;
  std::vector<std::uint64_t> compiler_memo_bytes;
};

// Two complete owner/return representations, doubled vector capacities for
// three stages/eleven input ports, and fixed shared/control blocks.
// Kernel declaration storage is independently charged by Declare below.
// Current and candidate runtime controls include the hidden State and Model,
// coverage counters and report callback. The bounded registration summary has
// its own temporary category; detailed reports charge their exact counted size.
std::uint64_t SourceOwnerBytes(const md::ImageProfile& p) {
  return SourceTextMappingBytes(p) + (2 * sizeof(ImageGenerationModel)) +
         (2 * sizeof(EngineImageParts)) + (6 * sizeof(ImageStage)) +
         (22 * sizeof(std::optional<std::uint32_t>)) + 4096 +
         (2 * EngineImage::ControlMetadataBytes()) + kernels::kRegistrationPlanReportMetadataBytes;
}

// Graph/rewrite/workset and reader inventories before graph emission. Native
// descriptors and their physical report tables are independently admitted from
// each actual LowerInput by the backend funder, including replacement geometry.
// Reports stream lazily from the retained typed inventory; no serialized report
// copy is constructed. Captures retain EngineImage's separate PlanAccount.
struct CompilerConstruction {
  std::uint64_t bytes = 0, memo = 0;
};
std::expected<CompilerConstruction, std::string> CompilerBound(const spec::ModelSpec& mapping,
                                                               std::size_t roles,
                                                               std::size_t ports) {
  std::uint64_t primitives = 0;
  std::uint64_t components = 0;
  const auto add = [](std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
    return !__builtin_add_overflow(a, b, &out);
  };
  const auto mul = [](std::uint64_t a, std::uint64_t b, std::uint64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
  };
  if (mapping.stages.empty()) return Error("image compiler inventory has no stage");
  for (const auto& layer : mapping.stages[0].layers)
    for (const auto& component : layer.components) {
      const auto* def = co::Find(component.kind, component.version);
      const auto max_nodes = def ? co::MaxSpatialNodes(*def) : 0U;
      if (!def || max_nodes == 0) return Error("image compiler inventory has no spatial component");
      if (!add(primitives, max_nodes, primitives) || !add(components, 1, components))
        return Error("image component inventory overflows");
    }
  std::uint64_t nodes = 0;
  std::uint64_t tensors = 0;
  std::uint64_t graph = 0;
  std::uint64_t tensor_bytes = 0;
  std::uint64_t work = 0;
  std::uint64_t result = 0;
  if (!mul(components, 2, nodes) || !add(nodes, primitives, nodes) || !add(nodes, 1, nodes) ||
      !add(nodes, ports, nodes) || !mul(nodes, 2, tensors) || !add(tensors, roles, tensors) ||
      !mul(nodes, planner::kConstructionGraphNodeBytes, graph) ||
      !mul(tensors, planner::kConstructionGraphTensorBytes, tensor_bytes) ||
      !add(graph, tensor_bytes, graph) || !mul(graph, 12, result) || !add(nodes, tensors, work) ||
      !mul(work, 4096, work) || !add(result, work, result) || !mul(work, 2, work) ||
      !add(result, work, result))
    return Error("image compiler bound overflows");
  const auto numerical = planner::NumericalConstructionBytes(nodes);
  if (!numerical || !add(result, *numerical, result))
    return Error("image numerical compiler bound overflows");
  const auto memo = ir::InferenceScope::WorkingSetBytes(components);
  if (!memo || !add(result, *memo, result)) return Error("image inference working set overflows");
  return CompilerConstruction{result, *memo};
}
std::expected<std::vector<co::BoundTensor>, std::string> Table(
    std::span<const md::ImageTensor> tensors, const artifact::Artifact& artifact) {
  std::vector<co::BoundTensor> out;
  for (const auto& tensor : tensors) {
    const auto resource = std::ranges::find_if(artifact.resources(), [&](const auto& candidate) {
      return candidate.format && candidate.part == tensor.part &&
             std::ranges::find(candidate.roles, tensor.name) != candidate.roles.end();
    });
    if (resource == artifact.resources().end()) {
      const auto arr_idx = artifact.FindExpertArray(tensor.name);
      if (!arr_idx) return Error(std::format("image source tensor {} is missing", tensor.name));
      const auto& arr = artifact.expert_arrays()[*arr_idx];
      if (tensor.shape.size() != 3 || !arr.format || arr.format->shape.rank == 0 ||
          arr.format->shape.rank > 2 || arr.count == 0)
        return Error(std::format("image source expert array {} is missing", tensor.name));
      format::TensorFormat full = *arr.format;
      full.shape.rank = 3;
      full.shape.ne[2] = arr.count;
      if (!format::Validate(full))
        return Error(std::format("image source expert array {} is invalid", tensor.name));
      std::vector<std::uint64_t> shape{full.shape.ne[2], full.shape.ne[1], full.shape.ne[0]};
      if (shape != tensor.shape || !format::IsSinglePartBlockOrDense(full.layout) ||
          !format::PartsOf(*arr.format))
        return Error(std::format(
            "image source expert array {} format differs from its stored binding", tensor.name));
      out.push_back({.name = tensor.name, .format = full, .part = arr.part, .experts = true});
      continue;
    }
    if (tensor.shape.empty() || tensor.shape.size() > 4 || !resource->format)
      return Error(std::format("image source tensor {} is missing", tensor.name));
    const auto& fmt = *resource->format;
    if (fmt.shape.rank == 0 || fmt.shape.rank > fmt.shape.ne.size() || !format::Validate(fmt))
      return Error(std::format("image source tensor {} is missing", tensor.name));
    std::vector<std::uint64_t> shape;
    shape.reserve(fmt.shape.rank);
    for (std::size_t d = 0; d < fmt.shape.rank; ++d)
      shape.push_back(fmt.shape.ne[fmt.shape.rank - 1 - d]);
    const bool layout_ok =
        format::IsSinglePartBlockOrDense(fmt.layout) || fmt.layout == format::Layout::kSplit;
    if (shape != tensor.shape || !layout_ok || fmt.stacked < 1 || !format::PartsOf(fmt))
      return Error(std::format("image source tensor {} format differs from its stored binding",
                               tensor.name));
    out.push_back({tensor.name, fmt, resource->part});
  }
  return out;
}
Status Fill(const ImageRequestOwner& held, const ImageInvocation& invocation, std::size_t slot,
            std::span<std::byte> bytes) {
  const auto rows = static_cast<std::uint32_t>(held.source.prompt.size());
  const auto text = rows - held.source.drop;
  const auto& profile = held.family->profile;
  const auto put = [&]<typename T>(std::size_t at, T value) {
    std::memcpy(bytes.data() + (at * sizeof(T)), &value, sizeof(T));
  };
  const auto exact = [&](std::uint64_t count) {
    return count <= SIZE_MAX / 4 && bytes.size() == count * 4;
  };
  const std::uint32_t joint = text + held.request.rows;
  const auto& inputs = held.family->mapping->host_inputs;
  const auto source = std::ranges::find_if(inputs, [&](const spec::ImageHostInput& input) {
    return input.stage == invocation.stage && input.slot == slot;
  });
  if (source == inputs.end()) return Error("image host input has no mapping declaration");
  using Value = spec::ImageInputValue;
  switch (source->value) {
    case Value::kPromptIds:
    case Value::kTextPositions:
      if (exact(rows)) {
        for (std::uint32_t row = 0; row < rows; ++row)
          put(row, source->value == Value::kPromptIds ? held.source.prompt[row]
                                                      : static_cast<std::int32_t>(row));
        return {};
      }
      break;
    case Value::kTextCausalMask:
      if (exact(std::uint64_t{rows} * rows)) {
        const auto valid = held.source.valid_prompt_rows ? held.source.valid_prompt_rows : rows;
        for (std::uint32_t q = 0; q < rows; ++q)
          for (std::uint32_t k = 0; k < rows; ++k)
            put(k + (std::size_t{rows} * q), (k <= q && k < valid) ? 0.F : -INFINITY);
        return {};
      }
      break;
    case Value::kTimestepSinusoid:
      if (held.family->mapping->architecture == "Ideogram4Pipeline") {
        if (invocation.iteration < held.request.steps && exact(profile.denoiser.timestep_dim)) {
          const auto sinusoid = md::Ideogram4TimestepSinusoid(profile.denoiser.timestep_dim,
                                                              held.timesteps[invocation.iteration]);
          for (std::uint32_t c = 0; c < profile.denoiser.timestep_dim; ++c) put(c, sinusoid[c]);
          return {};
        }
        break;
      }
      if (invocation.iteration < held.request.steps &&
          exact(std::uint64_t{2} * profile.denoiser.timestep_dim)) {
        const auto sinusoid =
            md::ImageTimestepSinusoid(profile.denoiser, held.timesteps[invocation.iteration]);
        for (std::uint32_t c = 0; c < profile.denoiser.timestep_dim; ++c)
          for (std::uint32_t row = 0; row < 2; ++row)
            put((2 * c) + row, md::FromBf16(sinusoid[(row * profile.denoiser.timestep_dim) + c]));
        return {};
      }
      break;
    case Value::kJointPositions: {
      if (held.family->mapping->architecture == "Ideogram4Pipeline") {
        const bool include_text = (invocation.stage == 1);
        const std::uint32_t tok_count = include_text ? joint : held.request.rows;
        if (exact(std::uint64_t{4} * tok_count)) {
          const auto pos = md::Ideogram4Positions(text, held.request.grid_height,
                                                  held.request.grid_width, include_text);
          for (std::uint32_t r = 0; r < tok_count; ++r)
            for (std::uint32_t a = 0; a < 4; ++a) put(r + (std::size_t{tok_count} * a), pos[r][a]);
          return {};
        }
        break;
      }
      const std::uint32_t axes = profile.denoiser.rope_axis_count;
      if ((axes == 3 || axes == 4) && exact(std::uint64_t{axes} * joint)) {
        if (invocation.iteration > 0 && joint >= 2) {
          if (axes == 4) {
            const std::uint32_t text_idx = text > 0 ? text - 1 : 0;
            const std::int32_t want_t = md::ImageDenoiserPosition4D(
                text, held.request.grid_height, held.request.grid_width, text_idx)[3];
            const auto last_pos = md::ImageDenoiserPosition4D(text, held.request.grid_height,
                                                              held.request.grid_width, joint - 1);
            const std::int32_t want_h = last_pos[1];
            const std::int32_t want_w = last_pos[2];
            if (want_t != 0 || want_h != 0 || want_w != 0) {
              std::int32_t cur_t = -1;
              std::int32_t cur_h = -1;
              std::int32_t cur_w = -1;
              std::memcpy(
                  &cur_t,
                  bytes.data() + ((text_idx + (std::uint64_t{3} * joint)) * sizeof(std::int32_t)),
                  sizeof(std::int32_t));
              std::memcpy(&cur_h,
                          bytes.data() +
                              (((joint - 1) + (std::uint64_t{1} * joint)) * sizeof(std::int32_t)),
                          sizeof(std::int32_t));
              std::memcpy(&cur_w,
                          bytes.data() +
                              (((joint - 1) + (std::uint64_t{2} * joint)) * sizeof(std::int32_t)),
                          sizeof(std::int32_t));
              if (cur_t == want_t && cur_h == want_h && cur_w == want_w) return {};
            }
          } else {
            const std::int32_t want0 = md::ImageDenoiserPosition(text, held.request.grid_height,
                                                                 held.request.grid_width, 0)[0];
            const std::int32_t want_last = md::ImageDenoiserPosition(
                text, held.request.grid_height, held.request.grid_width, joint - 1)[2];
            std::int32_t cur0 = -1;
            std::int32_t cur_last = -1;
            std::memcpy(&cur0, bytes.data(), sizeof(std::int32_t));
            std::memcpy(&cur_last,
                        bytes.data() + (((std::uint64_t{axes} * joint) - 1) * sizeof(std::int32_t)),
                        sizeof(std::int32_t));
            if (cur0 == want0 && cur_last == want_last) return {};
          }
        }
        for (std::uint32_t row = 0; row < joint; ++row) {
          if (axes == 4) {
            const auto positions = md::ImageDenoiserPosition4D(text, held.request.grid_height,
                                                               held.request.grid_width, row);
            for (std::uint32_t axis = 0; axis < 4; ++axis) {
              put(row + (std::size_t{joint} * axis), positions[axis]);
            }
          } else {
            const auto positions = md::ImageDenoiserPosition(text, held.request.grid_height,
                                                             held.request.grid_width, row);
            for (std::uint32_t axis = 0; axis < 3; ++axis) {
              put(row + (std::size_t{joint} * axis), positions[axis]);
            }
          }
        }
        return {};
      }
      break;
    }
    case Value::kJointMask:
      if (exact(std::uint64_t{joint} * joint)) {
        if (invocation.iteration > 0 && joint >= 2 && text >= 1) {
          float v0 = 1.0f;
          float v1 = 0.0f;
          float vlast = 1.0f;
          std::memcpy(&v0, bytes.data(), sizeof(float));
          std::memcpy(&v1, bytes.data() + sizeof(float), sizeof(float));
          std::memcpy(&vlast, bytes.data() + (((std::size_t{joint} * joint) - 1) * sizeof(float)),
                      sizeof(float));
          if (v0 == 0.0f && std::isinf(v1) && v1 < 0.0f && vlast == 0.0f) return {};
        }
        std::memset(bytes.data(), 0, bytes.size());
        const std::uint32_t masked_rows = std::min(text, joint);
        for (std::uint32_t q = 0; q < masked_rows; ++q) {
          for (std::uint32_t k = q + 1; k < joint; ++k) {
            put(k + (std::size_t{joint} * q), -INFINITY);
          }
        }
        return {};
      }
      break;
    case Value::kEulerDelta:
      if (invocation.iteration < held.request.steps && exact(1)) {
        const float delta =
            held.sigmas[invocation.iteration + 1] - held.sigmas[invocation.iteration];
        const float scale = (held.family->mapping->architecture == "Ideogram4Pipeline" &&
                             invocation.iteration < held.guidance.size())
                                ? held.guidance[invocation.iteration]
                                : 1.0f;
        put(0, scale * delta);
        return {};
      }
      break;
    case Value::kEulerDeltaUncond:
      if (invocation.iteration < held.request.steps && exact(1) &&
          invocation.iteration < held.guidance.size()) {
        const float delta =
            held.sigmas[invocation.iteration + 1] - held.sigmas[invocation.iteration];
        put(0, (1.0f - held.guidance[invocation.iteration]) * delta);
        return {};
      }
      break;
    case Value::kTokenIndicator: {
      const bool include_text = (invocation.stage == 1);
      const std::uint32_t tok_count = include_text ? joint : held.request.rows;
      if (exact(tok_count)) {
        for (std::uint32_t r = 0; r < tok_count; ++r)
          put(r, static_cast<std::int32_t>((include_text && r < text) ? 0 : 1));
        return {};
      }
      break;
    }
    case Value::kLatentAffine:
      if (held.family->mapping->architecture == "Ideogram4Pipeline") {
        const auto shift = md::Ideogram4LatentShift();
        const auto scale = md::Ideogram4LatentScale();
        if (exact(2 * shift.size())) {
          for (std::size_t c = 0; c < shift.size(); ++c) {
            put(2 * c, scale[c]);
            put((2 * c) + 1, shift[c]);
          }
          return {};
        }
        break;
      }
      if (exact(std::uint64_t{2} * profile.vae.z_dim)) {
        for (std::size_t c = 0; c < profile.vae.z_dim; ++c) {
          put(2 * c, profile.vae.latents_std[c]);
          put((2 * c) + 1, profile.vae.latents_mean[c]);
        }
        return {};
      }
      break;
  }
  return Error("image input does not match its immutable typed stage recipe");
}
}  // namespace

namespace {
// One member of a request: its paid owner, prompt, noise and schedule (the
// single image's request owner, as before batching).
std::expected<std::shared_ptr<ImageRequestOwner>, std::string> MemberOwner(
    const std::shared_ptr<const ImageFamily>& family, ImageGenerationRequest&& source,
    const RequestGeometry& geometry,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  const auto& p = family->profile;
  if (!source.keep) return Error("image request lacks its paid caller owner");
  for (auto id : source.prompt)
    if (id < 0 || std::cmp_greater_equal(id, p.text.vocab))
      return Error("image text input ID lies outside the actual source vocabulary");
  if (!ChargeExecutionMetadata(construction, kRequestOwnerBytes, construction_node,
                               construction_cap))
    return Error("image request owner is unpaid");
  auto held = std::make_shared<ImageRequestOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = kRequestOwnerBytes;
  held->paid.node = construction_node;
  held->paid.cap = construction_cap;
  if (!held->paid.Add(geometry.variable_bytes)) return Error("image request vectors are unpaid");
  held->family = family;
  held->source = std::move(source);
  held->request = geometry;
  std::expected<md::ImageSchedule, std::string> schedule;
  if (family->mapping->architecture == "MingImagePipeline") {
    schedule = md::MingSchedulerSigmas(p.scheduler, geometry.steps, geometry.rows);
  } else if (family->mapping->architecture == "Ideogram4Pipeline") {
    const double mu = (geometry.steps == 12) ? 0.5 : 0.0;
    const double std_dev = (geometry.steps == 48) ? 1.5 : 1.75;
    schedule =
        md::Ideogram4SchedulerSigmas(geometry.height, geometry.width, geometry.steps, mu, std_dev);
    held->guidance = md::Ideogram4GuidanceSchedule(geometry.steps);
  } else {
    schedule = md::ImageSchedulerSigmas(p.scheduler, geometry.steps, geometry.rows);
  }
  if (!schedule) return Error(schedule.error());
  held->sigmas = std::move(schedule->sigmas);
  held->timesteps = std::move(schedule->timesteps);
  held->pixels.resize(geometry.pixels * 4);
  return held;
}
// A batch's members and geometry, for its fills and its finish.
struct ImageBatchOwner {
  Paid paid;
  BatchGeometry geometry;
  std::vector<std::shared_ptr<ImageRequestOwner>> members;
};
constexpr std::uint64_t kBatchOwnerBytes = (2 * sizeof(ImageBatchOwner)) + 4096;
// The batch's joint positions (I32 [images · joint, 3], each axis every
// image's rows) and masks (F32 [joint, joint, 1, images]): a member's text
// rows attend their earlier text rows, its padding rows only themselves,
// its latent rows every text and latent row but the padding. One image is
// the single image's (Fill).
Status FillBatchJoint(const ImageBatchOwner& batch, std::uint32_t role, spec::ImageInputValue value,
                      std::uint32_t iteration, std::span<std::byte> bytes) {
  const auto& g = batch.geometry;
  const std::uint64_t images = g.images();
  const std::uint64_t joint = g.joint;
  const std::uint64_t text = g.text_rows;
  const auto put = [&]<typename T>(std::size_t at, T v) {
    std::memcpy(bytes.data() + (at * sizeof(T)), &v, sizeof(T));
  };
  const auto& request = batch.members.front()->request;
  const bool is_ideogram4 =
      batch.members.front()->family->mapping->architecture == "Ideogram4Pipeline";
  if (is_ideogram4 && value == spec::ImageInputValue::kTokenIndicator) {
    const bool include_text = (role == 1);
    const std::uint64_t tok_count = include_text ? joint : request.rows;
    if (bytes.size() != images * tok_count * sizeof(std::int32_t))
      return Error("image batch indicator extent differs");
    for (std::uint64_t n = 0; n < images; ++n) {
      for (std::uint64_t r = 0; r < tok_count; ++r) {
        put((n * tok_count) + r, static_cast<std::int32_t>((include_text && r < text) ? 0 : 1));
      }
    }
    return {};
  }
  if (is_ideogram4 && value == spec::ImageInputValue::kJointPositions) {
    const bool include_text = (role == 1);
    const std::uint64_t tok_count = include_text ? joint : request.rows;
    const std::uint64_t total = images * tok_count;
    if (bytes.size() != std::uint64_t{4} * total * sizeof(std::int32_t))
      return Error("image batch Ideogram 4 positions extent differs");
    const auto pos = md::Ideogram4Positions(static_cast<std::uint32_t>(text), request.grid_height,
                                            request.grid_width, include_text);
    for (std::uint64_t n = 0; n < images; ++n) {
      for (std::uint64_t r = 0; r < tok_count; ++r) {
        for (std::uint32_t a = 0; a < 4; ++a)
          put((n * tok_count) + r + (total * a), pos[static_cast<std::size_t>(r)][a]);
      }
    }
    return {};
  }
  if (value == spec::ImageInputValue::kJointPositions) {
    const std::uint32_t axes = batch.members.front()->family->profile.denoiser.rope_axis_count;
    const std::uint64_t total = images * joint;
    if ((axes != 3 && axes != 4) || bytes.size() != std::uint64_t{axes} * total * 4)
      return Error("image batch positions extent differs");
    for (std::uint64_t n = 0; n < images; ++n) {
      const auto own = batch.members[n]->request.text_rows;
      for (std::uint64_t r = 0; r < joint; ++r) {
        // A padding row takes its member's last text row's place.
        std::uint64_t row = r;
        if (r >= own) row = r < text ? own - 1 : own + (r - text);
        if (axes == 4) {
          const auto positions = md::ImageDenoiserPosition4D(
              own, request.grid_height, request.grid_width, static_cast<std::uint32_t>(row));
          for (std::uint32_t axis = 0; axis < 4; ++axis)
            put((n * joint) + r + (total * axis), positions[axis]);
        } else {
          const auto positions = md::ImageDenoiserPosition(
              own, request.grid_height, request.grid_width, static_cast<std::uint32_t>(row));
          for (std::uint32_t axis = 0; axis < 3; ++axis)
            put((n * joint) + r + (total * axis), positions[axis]);
        }
      }
    }
    return {};
  }
  if (bytes.size() != joint * joint * images * 4) return Error("image batch mask extent differs");
  // The masks hold for the generation (invariant): a later step's run that
  // finds them in place keeps them.
  if (iteration > 0 && text >= 1 && joint >= 2) {
    float v0 = 1.0F;
    float v1 = 0.0F;
    float vlast = 1.0F;
    std::memcpy(&v0, bytes.data(), sizeof(float));
    std::memcpy(&v1, bytes.data() + sizeof(float), sizeof(float));
    std::memcpy(&vlast, bytes.data() + bytes.size() - sizeof(float), sizeof(float));
    if (v0 == 0.0F && std::isinf(v1) && v1 < 0.0F && vlast == 0.0F) return {};
  }
  std::memset(bytes.data(), 0, bytes.size());
  for (std::uint64_t n = 0; n < images; ++n) {
    const std::uint64_t own = batch.members[n]->request.text_rows;
    const std::size_t plane = joint * joint * n;
    for (std::uint64_t q = 0; q < joint; ++q)
      for (std::uint64_t k = 0; k < joint; ++k) {
        bool hidden = false;
        if (q < own) {
          hidden = k > q;
        } else if (q < text) {
          hidden = k != q;
        } else {
          hidden = (k >= own && k < text);
        }
        if (hidden) put(plane + k + (joint * q), -INFINITY);
      }
  }
  return {};
}
// The batch's typed graph port of a staged stage's slot: its pipeline stage
// (text, denoiser, decoder) and its owner's local slot.
struct BatchSlot {
  std::uint32_t role = 0, owner = 0, slot = 0;
};

// Build condition image layouts (pre-drop for text encoder, post-drop for denoiser).
std::pair<std::vector<md::ConditionImageLayout>, std::vector<md::ConditionImageLayout>>
ConditionLayoutsOf(const ImageGenerationRequest& src, std::uint32_t spatial_factor) {
  std::vector<md::ConditionImageLayout> pre_drop;
  std::vector<md::ConditionImageLayout> post_drop;
  pre_drop.reserve(src.condition_images.size());
  post_drop.reserve(src.condition_images.size());
  for (const auto& c : src.condition_images) {
    const std::uint32_t lh = c.height / spatial_factor;
    const std::uint32_t lw = c.width / spatial_factor;
    pre_drop.push_back({.text_slot_start = c.text_slot_start,
                        .merged_tokens = c.merged_tokens,
                        .latent_height = lh,
                        .latent_width = lw});
    post_drop.push_back({.text_slot_start = c.text_slot_start - src.drop,
                         .merged_tokens = c.merged_tokens,
                         .latent_height = lh,
                         .latent_width = lw});
  }
  return {std::move(pre_drop), std::move(post_drop)};
}

base::Sha256Digest EditBatchLayoutDigest(const spec::ImageMapping& mapping,
                                         const RequestGeometry& geometry, std::uint32_t drop,
                                         std::span<const ConditionImageInput> conds,
                                         std::uint32_t images) {
  const auto single = RequestLayoutDigest(mapping, geometry, drop, conds);
  if (images <= 1) return single;
  base::Sha256 layout;
  layout.Update("llmp-image-edit-batch-layout-v1");
  layout.Update(base::ToHex(single));
  layout.Update(std::as_bytes(std::span(&images, 1)));
  return layout.Finish();
}

std::expected<std::vector<RequestGeometry>, std::string> ValidateEditBatchCompatibility(
    std::span<const ImageGenerationRequest> sources, const ModelSettings& settings,
    const md::ImageProfile& profile) {
  if (sources.empty() || sources.size() > co::kMaxSpatialOwners)
    return Error("an image edit batch takes one to sixteen images");
  std::vector<RequestGeometry> geoms;
  geoms.reserve(sources.size());
  for (std::size_t i = 0; i < sources.size(); ++i) {
    if (sources[i].condition_images.empty())
      return Error("an image edit batch cannot mix edit and text-to-image requests");
    auto g = RequestOf(sources[i], settings, profile);
    if (!g) return Error(g.error());
    if (i > 0) {
      const auto& a = sources[0];
      const auto& b = sources[i];
      if (g->width != geoms[0].width || g->height != geoms[0].height ||
          g->steps != geoms[0].steps || g->rows != geoms[0].rows || b.drop != a.drop ||
          b.prompt != a.prompt || b.condition_images.size() != a.condition_images.size()) {
        return Error("an image edit batch requires matching size, steps, prompt and references");
      }
      for (std::size_t k = 0; k < a.condition_images.size(); ++k) {
        const auto& ca = a.condition_images[k];
        const auto& cb = b.condition_images[k];
        if (ca.width != cb.width || ca.height != cb.height ||
            ca.merged_tokens != cb.merged_tokens || ca.text_slot_start != cb.text_slot_start ||
            ca.vae_rgba != cb.vae_rgba || ca.vision_rgb != cb.vision_rgb) {
          return Error("an image edit batch requires matching reference images");
        }
      }
    }
    geoms.push_back(*g);
  }
  return geoms;
}

std::expected<ImageRequest, std::string> ComponentImageEditRequest(
    const std::shared_ptr<const ImageFamily>& family, std::vector<ImageGenerationRequest>&& sources,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  const auto& p = family->profile;
  auto geoms = ValidateEditBatchCompatibility(sources, settings, p);
  if (!geoms) return Error(geoms.error());
  if (!ChargeExecutionMetadata(construction, kBatchOwnerBytes, construction_node, construction_cap))
    return Error("image edit batch owner is unpaid");
  auto batch = std::make_shared<ImageBatchOwner>();
  batch->paid.allowance = construction;
  batch->paid.bytes = kBatchOwnerBytes;
  batch->paid.node = construction_node;
  batch->paid.cap = construction_cap;
  const auto images = static_cast<std::uint32_t>(sources.size());
  batch->members.reserve(images);
  for (std::uint32_t i = 0; i < images; ++i) {
    auto member = MemberOwner(family, std::move(sources[i]), (*geoms)[i], construction,
                              construction_node, construction_cap);
    if (!member) return Error(member.error());
    batch->members.push_back(std::move(*member));
  }
  const auto& first = *batch->members.front();
  const std::size_t k_count = first.source.condition_images.size();
  const auto [pre_drop_conds, post_drop_conds] =
      ConditionLayoutsOf(first.source, p.vae.spatial_factor);
  const auto image_rows = first.request.rows;
  const auto channels = p.vae.z_dim;

  ImageRequest out;
  out.keep = batch;
  out.layout = EditBatchLayoutDigest(*family->mapping, first.request, first.source.drop,
                                     first.source.condition_images, images);
  base::Sha256 identity;
  identity.Update(base::ToHex(out.layout));
  identity.Update(std::as_bytes(std::span(first.source.prompt)));
  for (const auto& member : batch->members) {
    identity.Update(std::as_bytes(std::span(member->source.noise)));
  }
  for (const auto& c : first.source.condition_images) {
    identity.Update(std::as_bytes(std::span(c.vae_rgba)));
    identity.Update(std::as_bytes(std::span(c.vision_rgb)));
  }
  identity.Update(std::as_bytes(std::span(first.sigmas)));
  identity.Update(std::as_bytes(std::span(first.timesteps)));
  out.identity = identity.Finish();

  // Ports:
  // 0: prompt_embeds [1, text_rows, text.width, 1]
  // 1: target_latents [1, image_rows, z_dim, images]
  // 2 .. 2 + K - 1: cond_latents[k] [1, cond_rows_k, z_dim, 1]
  // 2 + K + 4*k + 0..3: vis_embeds[k], ds0[k], ds1[k], ds2[k] [1, merged_k, text.width, 1]
  // If images > 1:
  // 2 + 5*K + n: latent view for decoder owner n into port 1 [1, image_rows, z_dim, 1]
  out.ports.push_back({ir::Dense(format::Encoding::kF32,
                                 ir::ShapeOf({1, first.request.text_rows, p.text.width, 1})),
                       0,
                       {}});
  auto& latent = out.ports.emplace_back(ImagePort{
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, image_rows, channels, images})), 0, {}});
  const std::uint64_t latent_elements = std::uint64_t{image_rows} * channels;
  latent.initial.resize(latent_elements * images * sizeof(float));
  for (std::uint32_t n = 0; n < images; ++n) {
    const auto& noise = batch->members[n]->source.noise;
    for (std::size_t row = 0; row < image_rows; ++row)
      for (std::size_t c = 0; c < channels; ++c) {
        const auto value = md::FromBf16(noise[(row * channels) + c]);
        if (!std::isfinite(value)) return Error("image source noise is not finite");
        std::memcpy(latent.initial.data() +
                        (((n * latent_elements) + row + (std::size_t{image_rows} * c)) * 4),
                    &value, 4);
      }
  }
  for (std::size_t k = 0; k < k_count; ++k) {
    const std::uint64_t cond_rows =
        std::uint64_t{post_drop_conds[k].latent_height} * post_drop_conds[k].latent_width;
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, cond_rows, channels, 1})), 0, {}});
  }
  for (std::size_t k = 0; k < k_count; ++k) {
    for (std::size_t d = 0; d < 4; ++d) {
      out.ports.push_back(
          {ir::Dense(format::Encoding::kF32,
                     ir::ShapeOf({1, pre_drop_conds[k].merged_tokens, p.text.width, 1})),
           0,
           {}});
    }
  }
  if (images > 1) {
    for (std::uint32_t n = 0; n < images; ++n) {
      out.ports.push_back(
          {.format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, image_rows, channels, 1})),
           .owner = static_cast<std::uint8_t>(n),
           .initial = {},
           .external = false,
           .persistent = false,
           .view_of = 1U,
           .view_offset = n * latent_elements * sizeof(float)});
    }
  }

  const auto steps = first.request.steps;
  const auto text_stage = static_cast<std::uint32_t>(2 * k_count);
  const auto denoiser_stage = text_stage + 1;
  const auto decoder_stage = text_stage + 2;
  out.sequence.reserve(std::size_t{steps} + (2 * k_count) + 2);
  for (std::uint32_t s = 0; s <= text_stage; ++s) out.sequence.push_back({s, 0});
  for (std::uint32_t iter = 0; iter < steps; ++iter) out.sequence.push_back({denoiser_stage, iter});
  out.sequence.push_back({decoder_stage, 0});
  out.first_output = denoiser_stage;

  out.fill = [batch, images, k_count, pre_drop_conds, post_drop_conds, text_stage, denoiser_stage,
              decoder_stage](const ImageInvocation& invocation, std::size_t slot,
                             std::span<std::byte> bytes) -> Status {
    const auto& held = *batch->members.front();
    const auto& profile = held.family->profile;
    const auto put = [&]<typename T>(std::size_t at, T value) {
      std::memcpy(bytes.data() + (at * sizeof(T)), &value, sizeof(T));
    };
    const auto exact = [&](std::uint64_t count) {
      return count <= SIZE_MAX / 4 && bytes.size() == count * 4;
    };
    if (invocation.stage < k_count) {
      const auto& cond = held.source.condition_images[invocation.stage];
      if (slot == 0) {
        if (bytes.size() != cond.vae_rgba.size() * sizeof(float))
          return Error("VAE encoder pixel input extent differs");
        std::memcpy(bytes.data(), cond.vae_rgba.data(), bytes.size());
        return {};
      }
      if (slot == 1 && exact(std::uint64_t{2} * profile.vae.z_dim)) {
        for (std::size_t c = 0; c < profile.vae.z_dim; ++c) {
          const float inv_std = 1.0f / profile.vae.latents_std[c];
          put(2 * c, inv_std);
          put((2 * c) + 1, -profile.vae.latents_mean[c] * inv_std);
        }
        return {};
      }
      return Error("VAE encoder host input slot differs");
    }
    if (invocation.stage < text_stage) {
      const auto& cond = held.source.condition_images[invocation.stage - k_count];
      if (slot == 0 && bytes.size() == cond.vision_rgb.size() * sizeof(float)) {
        std::memcpy(bytes.data(), cond.vision_rgb.data(), bytes.size());
        return {};
      }
      return Error("vision tower host input slot differs");
    }
    if (invocation.stage == text_stage) {
      const auto rows = static_cast<std::uint32_t>(held.source.prompt.size());
      if (slot == 0 && exact(rows)) {
        for (std::uint32_t row = 0; row < rows; ++row) put(row, held.source.prompt[row]);
        return {};
      }
      if (slot == 1 && exact(4ULL * rows)) {
        const auto pos = md::ImageTextEditMRoPEPositions(rows, pre_drop_conds);
        for (std::uint32_t row = 0; row < rows; ++row)
          for (std::uint32_t axis = 0; axis < 4; ++axis)
            put(row + (std::size_t{rows} * axis), pos[row][axis]);
        return {};
      }
      if (slot == 2 && exact(std::uint64_t{rows} * rows)) {
        for (std::uint32_t q = 0; q < rows; ++q)
          for (std::uint32_t k = 0; k < rows; ++k)
            put(k + (std::size_t{rows} * q), k <= q ? 0.F : -INFINITY);
        return {};
      }
      return Error("text edit host input slot differs");
    }
    if (invocation.stage == denoiser_stage) {
      if (slot == 2 && invocation.iteration < held.request.steps &&
          exact(std::uint64_t{2} * profile.denoiser.timestep_dim)) {
        const auto sinusoid =
            md::ImageTimestepSinusoid(profile.denoiser, held.timesteps[invocation.iteration]);
        for (std::uint32_t c = 0; c < profile.denoiser.timestep_dim; ++c)
          for (std::uint32_t row = 0; row < 2; ++row)
            put((2 * c) + row, md::FromBf16(sinusoid[(row * profile.denoiser.timestep_dim) + c]));
        return {};
      }
      if (slot == 3) {
        const auto pos =
            md::ImageDenoiserEditPositions(held.request.text_rows, post_drop_conds,
                                           held.request.grid_height, held.request.grid_width);
        const std::size_t joint = pos.size();
        const std::uint64_t total = std::uint64_t{images} * joint;
        if (!exact(3ULL * total)) return Error("denoiser edit positions extent differs");
        for (std::uint64_t n = 0; n < images; ++n)
          for (std::size_t row = 0; row < joint; ++row)
            for (std::uint32_t axis = 0; axis < 3; ++axis)
              put((n * joint) + row + (total * axis), pos[row][axis]);
        return {};
      }
      if (slot == 4) {
        const auto mask =
            md::ImageDenoiserEditMask(held.request.text_rows, post_drop_conds,
                                      held.request.grid_height, held.request.grid_width);
        const std::size_t plane_bytes = mask.size() * sizeof(float);
        if (bytes.size() != plane_bytes * images) return Error("denoiser edit mask extent differs");
        for (std::uint32_t n = 0; n < images; ++n) {
          std::memcpy(bytes.data() + (n * plane_bytes), mask.data(), plane_bytes);
        }
        return {};
      }
      if (slot == 5 && invocation.iteration < held.request.steps && exact(1)) {
        put(0, held.sigmas[invocation.iteration + 1] - held.sigmas[invocation.iteration]);
        return {};
      }
      return Error("denoiser edit host input slot differs");
    }
    if (invocation.stage == decoder_stage && (slot % 2 == 1) &&
        exact(std::uint64_t{2} * profile.vae.z_dim)) {
      for (std::size_t c = 0; c < profile.vae.z_dim; ++c) {
        put(2 * c, profile.vae.latents_std[c]);
        put((2 * c) + 1, profile.vae.latents_mean[c]);
      }
      return {};
    }
    return Error("image edit host input does not match stage recipe");
  };

  out.finish =
      [batch, images](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto decoded = batch->members.front()->pixels.size() * sizeof(float);
    const auto stride = (decoded + 255) / 256 * 256;
    if (images == 1 ? bytes.size() != decoded : bytes.size() < (stride * (images - 1)) + decoded)
      return Error("image edit final output extent differs");
    const auto deliver =
        [&](ImageRequestOwner& held,
            std::span<const std::byte> image) -> std::expected<std::string, std::string> {
      const auto pixels = static_cast<std::size_t>(held.request.pixels);
      for (std::size_t c = 0; c < 4; ++c)
        for (std::size_t i = 0; i < pixels; ++i) {
          float value = 0;
          std::memcpy(&value, image.data() + (((c * pixels) + i) * 4), 4);
          if (!std::isfinite(value)) return Error("image decoded output is not finite");
          const float scaled = ((std::clamp(value, -1.F, 1.F) * .5F) + .5F) * 255.F;
          const auto lo = static_cast<unsigned>(std::floor(scaled));
          const auto rounded =
              lo + static_cast<unsigned>(scaled - static_cast<float>(lo) > .5F ||
                                         (scaled - static_cast<float>(lo) == .5F && lo % 2));
          held.pixels[(i * 4) + c] = static_cast<std::byte>(rounded);
        }
      if (!held.source.output.empty()) {
        auto directory = platform::OpenPrivateDirectory(-1, held.source.output.c_str());
        if (!directory)
          return Error("image output directory: " + std::to_string(directory.error()));
        const artifact::FileDescriptor output_directory(*directory);
        const std::string_view rgba(reinterpret_cast<const char*>(held.pixels.data()),
                                    held.pixels.size());
        if (auto written =
                platform::ReplacePrivateFile(output_directory.get(), "image.rgba8", rgba);
            !written)
          return Error("image output write: " + std::to_string(written.error()));
      }
      return base::ToHex(base::Sha256().Update(held.pixels).Finish());
    };
    std::string shas;
    std::string failure;
    std::uint32_t delivered = 0;
    for (std::uint32_t n = 0; n < images; ++n) {
      auto sha = deliver(*batch->members[n], bytes.subspan(n * stride, decoded));
      if (n > 0) shas += ',';
      if (sha) {
        shas += *sha;
        ++delivered;
      } else {
        shas += '-';
        failure = sha.error();
      }
    }
    if (delivered == 0) return Error(failure);
    return shas;
  };
  return out;
}

struct MingTextGroup {
  std::uint32_t text_rows = 0;
  std::uint32_t mllm_total = 0;
  std::vector<std::uint32_t> members;
};

struct MingBatchGeometry {
  std::vector<RequestGeometry> members;
  std::vector<MingTextGroup> groups;
  std::uint32_t patch = 0;
  std::uint32_t patch_h = 0;
  std::uint32_t patch_w = 0;
  std::uint32_t patch_rows = 0;
  std::uint32_t patch_channels = 0;
  std::uint32_t query_tokens = 0;
  std::uint32_t max_text_rows = 0;
  std::uint32_t cap_ori = 0;
  std::uint32_t cap_pad = 0;
  std::uint32_t cap_total = 0;
  std::uint32_t cap2_padded = 0;
  std::uint32_t joint_total = 0;
  std::uint32_t images() const { return static_cast<std::uint32_t>(members.size()); }
};

std::expected<MingBatchGeometry, std::string> MingBatchOf(
    std::span<const ImageGenerationRequest> sources, const ModelSettings& settings,
    const md::ImageProfile& p) {
  if (sources.empty() || sources.size() > co::kMaxSpatialOwners)
    return Error("Ming-Image batch takes one to sixteen images");
  MingBatchGeometry b;
  b.patch = p.denoiser.patch_size;
  b.query_tokens = p.mlp.query_tokens;
  b.members.reserve(sources.size());
  for (std::size_t i = 0; i < sources.size(); ++i) {
    if (!sources[i].condition_images.empty() || sources[i].drop != 0)
      return Error("Ming-Image does not support reference images or prompt drop");
    auto geom = RequestOf(sources[i], settings, p);
    if (!geom) return Error(geom.error());
    if (i > 0 && (geom->width != b.members.front().width ||
                  geom->height != b.members.front().height ||
                  geom->steps != b.members.front().steps || geom->rows != b.members.front().rows))
      return Error("Ming-Image batch images differ in size or steps");
    b.max_text_rows = std::max(b.max_text_rows, geom->text_rows);
    b.members.push_back(*geom);
  }
  const auto& first = b.members.front();
  if (b.patch != 2 || first.grid_width % b.patch != 0 || first.grid_height % b.patch != 0)
    return Error("Ming-Image dimensions must be divisible by spatial_factor * patch_size");
  b.patch_h = first.grid_height / b.patch;
  b.patch_w = first.grid_width / b.patch;
  b.patch_rows = b.patch_h * b.patch_w;
  if (b.patch_rows == 0 || b.patch_rows % 32 != 0)
    return Error("Ming-Image patch grid must be a non-zero multiple of 32");
  for (std::uint32_t i = 0; i < b.images(); ++i) {
    const std::uint32_t tr = b.members[i].text_rows;
    std::uint32_t tr_plus_q = 0;
    std::uint32_t mllm_tot = 0;
    if (__builtin_add_overflow(tr, b.query_tokens, &tr_plus_q) ||
        __builtin_add_overflow(tr_plus_q, std::uint32_t{2}, &mllm_tot))
      return Error("Ming-Image MLLM sequence length overflows");
    auto it = std::ranges::find_if(
        b.groups, [tr](const MingTextGroup& g) { return g.text_rows == tr; });
    if (it == b.groups.end())
      it = b.groups.insert(b.groups.end(), MingTextGroup{tr, mllm_tot, {}});
    it->members.push_back(i);
  }
  if (__builtin_add_overflow(b.max_text_rows, b.query_tokens, &b.cap_ori))
    return Error("Ming-Image MLLM sequence length overflows");
  b.cap_pad = (32U - (b.cap_ori % 32U)) % 32U;
  if (__builtin_add_overflow(b.cap_ori, b.cap_pad, &b.cap_total) ||
      __builtin_add_overflow(b.max_text_rows, b.cap_pad, &b.cap2_padded) ||
      __builtin_add_overflow(b.patch_rows, b.cap_total, &b.joint_total))
    return Error("Ming-Image joint sequence length overflows");
  b.patch_channels = p.vae.z_dim * b.patch * b.patch;
  return b;
}

base::Sha256Digest MingLayoutDigest(const spec::ImageMapping& mapping, const MingBatchGeometry& b) {
  if (b.images() == 1) return RequestLayoutDigest(mapping, b.members.front(), 0);
  base::Sha256 layout;
  layout.Update("llmp-ming-image-batch-layout-v1");
  const std::array shape{b.members.front().width, b.members.front().height, b.images(),
                         b.max_text_rows};
  layout.Update(std::as_bytes(std::span(shape)));
  for (const auto& m : b.members) {
    const std::uint32_t tr = m.text_rows;
    layout.Update(std::as_bytes(std::span(&tr, 1)));
  }
  return layout.Finish();
}

struct MingBatchOwner {
  Paid paid;
  MingBatchGeometry geometry;
  std::vector<std::shared_ptr<ImageRequestOwner>> members;
};

struct MingPortLayout {
  std::uint32_t images = 1;
  std::uint32_t max_group_size = 1;
  std::uint32_t query_base = 0;        // max_group_size ports (owners 0..max_group_size-1)
  std::uint32_t directvlm_base = 0;    // N ports
  std::uint32_t hs20_base = 0;         // N ports
  std::uint32_t conn_in_base = 0;      // N ports
  std::uint32_t conn_out_base = 0;     // N ports
  std::uint32_t unpatched_base = 0;    // N ports
  std::uint32_t cap2_view_base = 0;    // N disjoint views into port 0 (if N > 1)
  std::uint32_t cap_feats_view_base = 0;  // N disjoint views into port 1 (if N > 1)
  std::uint32_t latent_view_base = 0;     // N disjoint views into port 2 (if N > 1)

  std::uint32_t query_for(std::uint32_t group_owner) const { return query_base + group_owner; }
  std::uint32_t directvlm(std::uint32_t member) const { return directvlm_base + member; }
  std::uint32_t hs20(std::uint32_t member) const { return hs20_base + member; }
  std::uint32_t conn_in(std::uint32_t member) const { return conn_in_base + member; }
  std::uint32_t conn_out(std::uint32_t member) const { return conn_out_base + member; }
  std::uint32_t unpatched(std::uint32_t member) const { return unpatched_base + member; }
  std::uint32_t cap2_view(std::uint32_t member) const {
    return images == 1 ? 0U : cap2_view_base + member;
  }
  std::uint32_t cap_feats_view(std::uint32_t member) const {
    return images == 1 ? 1U : cap_feats_view_base + member;
  }
  std::uint32_t latent_view(std::uint32_t member) const {
    return images == 1 ? 2U : latent_view_base + member;
  }
};

MingPortLayout ComputeMingPortLayout(const MingBatchGeometry& b) {
  MingPortLayout pl;
  pl.images = b.images();
  pl.max_group_size = 1;
  for (const auto& g : b.groups)
    pl.max_group_size = std::max(pl.max_group_size, static_cast<std::uint32_t>(g.members.size()));
  // Fixed base ports: 0=cap2_padded, 1=cap_feats, 2=latents_patched.
  std::uint32_t next = 3;
  pl.query_base = next;
  next += pl.max_group_size;
  pl.directvlm_base = next;
  next += pl.images;
  pl.hs20_base = next;
  next += pl.images;
  pl.conn_in_base = next;
  next += pl.images;
  pl.conn_out_base = next;
  next += pl.images;
  pl.unpatched_base = next;
  next += pl.images;
  if (pl.images > 1) {
    pl.cap2_view_base = next;
    next += pl.images;
    pl.cap_feats_view_base = next;
    next += pl.images;
    pl.latent_view_base = next;
  }
  return pl;
}

std::expected<ImageRequest, std::string> ComponentMingImageRequest(
    const std::shared_ptr<const ImageFamily>& family, std::vector<ImageGenerationRequest>&& sources,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  const auto& p = family->profile;
  auto checked = MingBatchOf(sources, settings, p);
  if (!checked) return Error(checked.error());
  if (!ChargeExecutionMetadata(construction, kBatchOwnerBytes, construction_node, construction_cap))
    return Error("Ming-Image batch owner is unpaid");
  auto batch = std::make_shared<MingBatchOwner>();
  batch->paid.allowance = construction;
  batch->paid.bytes = kBatchOwnerBytes;
  batch->paid.node = construction_node;
  batch->paid.cap = construction_cap;
  batch->geometry = std::move(*checked);
  const auto& b = batch->geometry;
  const std::uint32_t images = b.images();
  batch->members.reserve(images);
  for (std::uint32_t i = 0; i < images; ++i) {
    auto member = MemberOwner(family, std::move(sources[i]), b.members[i], construction,
                              construction_node, construction_cap);
    if (!member) return Error(member.error());
    batch->members.push_back(std::move(*member));
  }
  const auto& first = *batch->members.front();
  const auto pl = ComputeMingPortLayout(b);
  const std::uint32_t groups = static_cast<std::uint32_t>(b.groups.size());

  ImageRequest out;
  out.keep = batch;
  out.layout = MingLayoutDigest(*family->mapping, b);
  base::Sha256 identity;
  identity.Update(base::ToHex(out.layout));
  for (const auto& member : batch->members) {
    identity.Update(std::as_bytes(std::span(member->source.prompt)));
    identity.Update(std::as_bytes(std::span(member->source.noise)));
  }
  identity.Update(std::as_bytes(std::span(first.sigmas)));
  identity.Update(std::as_bytes(std::span(first.timesteps)));
  out.identity = identity.Finish();

  // Base ports 0..2:
  // 0: cap_feats_2_padded [1, cap2_padded, 3840, N]
  // 1: cap_feats [1, 256, 2560, N]
  // 2: latents_patched [1, patch_rows, 64, N] (initial noise packed 2x2 per member)
  out.ports.push_back({ir::Dense(format::Encoding::kF32,
                                 ir::ShapeOf({1, b.cap2_padded, p.mlp.diffusion_inner_dim, images})),
                       0,
                       {}});
  out.ports.push_back({ir::Dense(format::Encoding::kF32,
                                 ir::ShapeOf({1, b.query_tokens, p.mlp.diffusion_c_input_dim, images})),
                       0,
                       {}});
  auto& latent = out.ports.emplace_back(ImagePort{
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.patch_rows, b.patch_channels, images})),
      0,
      {}});
  const std::uint64_t member_latent_elems = std::uint64_t{b.patch_rows} * b.patch_channels;
  latent.initial.resize(member_latent_elems * images * sizeof(float));
  const std::uint32_t z_dim = p.vae.z_dim;
  const std::uint32_t lat_w = first.request.grid_width;
  for (std::uint32_t n = 0; n < images; ++n) {
    const auto& noise = batch->members[n]->source.noise;
    const std::size_t base_off = static_cast<std::size_t>(n) * member_latent_elems;
    for (std::uint32_t ht = 0; ht < b.patch_h; ++ht)
      for (std::uint32_t wt = 0; wt < b.patch_w; ++wt) {
        const std::size_t dst_row = (std::size_t{ht} * b.patch_w) + wt;
        for (std::uint32_t py = 0; py < b.patch; ++py)
          for (std::uint32_t px = 0; px < b.patch; ++px) {
            const std::size_t src_row =
                (std::size_t{(ht * b.patch) + py} * lat_w) + ((wt * b.patch) + px);
            for (std::uint32_t c = 0; c < z_dim; ++c) {
              const float val = md::FromBf16(noise[(src_row * z_dim) + c]);
              if (!std::isfinite(val)) return Error("image source noise is not finite");
              const std::size_t dst_c = (((std::size_t{py} * b.patch) + px) * z_dim) + c;
              std::memcpy(
                  latent.initial.data() + ((base_off + dst_row + (b.patch_rows * dst_c)) * sizeof(float)),
                  &val, sizeof(float));
            }
          }
      }
  }

  // Per-group-owner query_tokens ports (0..max_group_size-1).
  for (std::uint32_t o = 0; o < pl.max_group_size; ++o) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.query_tokens, p.text.width, 1})),
         static_cast<std::uint8_t>(o),
         {}});
  }
  std::vector<std::uint8_t> group_owner_of(images, 0);
  for (const auto& g : b.groups) {
    for (std::size_t o = 0; o < g.members.size(); ++o)
      group_owner_of[g.members[o]] = static_cast<std::uint8_t>(o);
  }
  // Per-member directvlm_in, hs20_query, conn_in, conn_out, latents_unpatched.
  for (std::uint32_t n = 0; n < images; ++n) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32,
                   ir::ShapeOf({1, b.members[n].text_rows, std::uint64_t{p.text.width} * 3, 1})),
         group_owner_of[n],
         {}});
  }
  for (std::uint32_t n = 0; n < images; ++n) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.query_tokens, p.text.width, 1})),
         group_owner_of[n],
         {}});
  }
  for (std::uint32_t n = 0; n < images; ++n) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.query_tokens, p.connector.width, 1})),
         group_owner_of[n],
         {}});
  }
  for (std::uint32_t n = 0; n < images; ++n) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.query_tokens, p.connector.width, 1})),
         group_owner_of[n],
         {}});
  }
  for (std::uint32_t n = 0; n < images; ++n) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, first.request.rows, z_dim, 1})),
         static_cast<std::uint8_t>(n),
         {}});
  }
  if (images > 1) {
    const std::uint64_t cap2_member_bytes =
        std::uint64_t{b.cap2_padded} * p.mlp.diffusion_inner_dim * sizeof(float);
    const std::uint64_t cap_feats_member_bytes =
        std::uint64_t{b.query_tokens} * p.mlp.diffusion_c_input_dim * sizeof(float);
    const std::uint64_t latent_member_bytes = member_latent_elems * sizeof(float);
    for (std::uint32_t n = 0; n < images; ++n) {
      out.ports.push_back(
          {ir::Dense(format::Encoding::kF32,
                     ir::ShapeOf({1, b.cap2_padded, p.mlp.diffusion_inner_dim, 1})),
           group_owner_of[n],
           {},
           false,
           false,
           0U,
           n * cap2_member_bytes});
    }
    for (std::uint32_t n = 0; n < images; ++n) {
      out.ports.push_back(
          {ir::Dense(format::Encoding::kF32,
                     ir::ShapeOf({1, b.query_tokens, p.mlp.diffusion_c_input_dim, 1})),
           group_owner_of[n],
           {},
           false,
           false,
           1U,
           n * cap_feats_member_bytes});
    }
    for (std::uint32_t n = 0; n < images; ++n) {
      out.ports.push_back(
          {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, b.patch_rows, b.patch_channels, 1})),
           static_cast<std::uint8_t>(n),
           {},
           false,
           false,
           2U,
           n * latent_member_bytes});
    }
  }

  // Stage indices:
  // 0: mlp_query
  // For g in 0..G-1:
  //   1 + 4*g + 0: mllm[g]
  //   1 + 4*g + 1: mlp_pre[g]
  //   1 + 4*g + 2: connector[g]
  //   1 + 4*g + 3: mlp_post[g]
  // 1 + 4*G: transformer
  // 2 + 4*G: unpatchify
  // 3 + 4*G: vae
  const std::uint32_t flow_stage = 1U + (4U * groups);
  const std::uint32_t unpatch_stage = flow_stage + 1U;
  const std::uint32_t vae_stage = flow_stage + 2U;

  const std::uint32_t steps = first.request.steps;
  out.sequence.reserve(std::size_t{steps} + 3U + (4U * groups));
  out.sequence.push_back({0, 0});
  for (std::uint32_t g = 0; g < groups; ++g) {
    out.sequence.push_back({1U + (4U * g), 0});
    out.sequence.push_back({2U + (4U * g), 0});
    out.sequence.push_back({3U + (4U * g), 0});
    out.sequence.push_back({4U + (4U * g), 0});
  }
  for (std::uint32_t iter = 0; iter < steps; ++iter) out.sequence.push_back({flow_stage, iter});
  out.sequence.push_back({unpatch_stage, 0});
  out.sequence.push_back({vae_stage, 0});
  out.first_output = flow_stage;

  out.fill = [batch, groups, flow_stage](const ImageInvocation& inv, std::size_t slot,
                                         std::span<std::byte> bytes) -> Status {
    const auto& b = batch->geometry;
    const auto& profile = batch->members.front()->family->profile;
    const std::uint32_t images = b.images();
    const auto put = [&]<typename T>(std::size_t at, T value) {
      std::memcpy(bytes.data() + (at * sizeof(T)), &value, sizeof(T));
    };
    const auto exact = [&](std::uint64_t count) {
      return count <= SIZE_MAX / 4 && bytes.size() == count * 4;
    };
    if (inv.stage == 0) {
      if (exact(b.query_tokens)) {
        for (std::uint32_t i = 0; i < b.query_tokens; ++i) put(i, static_cast<std::int32_t>(i));
        return {};
      }
      return Error("Ming mlp_query host input slot differs");
    }
    if (inv.stage >= 1U && inv.stage < flow_stage) {
      const std::uint32_t rel = inv.stage - 1U;
      const std::uint32_t g_idx = rel / 4U;
      const std::uint32_t kind = rel % 4U;
      if (g_idx >= groups) return Error("Ming group stage out of range");
      const auto& grp = b.groups[g_idx];
      if (kind == 0) {
        const std::size_t owner = slot / 5U;
        const std::size_t local = slot % 5U;
        if (owner >= grp.members.size()) return Error("Ming mllm host input owner out of range");
        const auto& held = *batch->members[grp.members[owner]];
        const std::uint32_t text_rows = grp.text_rows;
        const std::uint32_t mllm_total = grp.mllm_total;
        if (local == 0 && exact(mllm_total)) {
          for (std::uint32_t i = 0; i < text_rows; ++i) put(i, held.source.prompt[i]);
          put(text_rows, std::int32_t{157158});
          for (std::uint32_t k = 0; k < b.query_tokens; ++k)
            put(text_rows + 1 + k, std::int32_t{157157});
          put(text_rows + 1 + b.query_tokens, std::int32_t{157159});
          return {};
        }
        if (local == 2 && exact(4ULL * mllm_total)) {
          const auto pos = md::MingMllmPositions(text_rows, b.query_tokens);
          for (std::uint32_t r = 0; r < mllm_total; ++r)
            for (std::uint32_t a = 0; a < 4; ++a)
              put(r + (std::size_t{mllm_total} * a), pos[r][a]);
          return {};
        }
        if (local == 3 && exact(std::uint64_t{mllm_total} * mllm_total)) {
          for (std::uint32_t q = 0; q < mllm_total; ++q)
            for (std::uint32_t k = 0; k < mllm_total; ++k)
              put(k + (std::size_t{mllm_total} * q), k <= q ? 0.0f : -INFINITY);
          return {};
        }
        if (local == 4 && exact(mllm_total)) {
          for (std::uint32_t r = 0; r < mllm_total; ++r)
            put(r, (r >= text_rows + 1 && r < text_rows + 1 + b.query_tokens) ? 1.0f : 0.0f);
          return {};
        }
        return Error("Ming mllm host input slot differs");
      }
      if (kind == 1) {
        const std::uint32_t grp_pad = b.cap2_padded - grp.text_rows;
        if (grp_pad > 0 && (slot % 3U) == 2U &&
            exact(std::uint64_t{grp_pad} * profile.mlp.diffusion_inner_dim)) {
          std::memset(bytes.data(), 0, bytes.size());
          return {};
        }
        return Error("Ming mlp_pre host input slot differs");
      }
      if (kind == 2) {
        const std::size_t local = slot % 3U;
        if (local == 1 && exact(b.query_tokens)) {
          for (std::uint32_t i = 0; i < b.query_tokens; ++i) put(i, static_cast<std::int32_t>(i));
          return {};
        }
        if (local == 2 && exact(std::uint64_t{b.query_tokens} * b.query_tokens)) {
          std::memset(bytes.data(), 0, bytes.size());
          return {};
        }
        return Error("Ming connector host input slot differs");
      }
      return Error("Ming mlp_post takes no host inputs");
    }
    if (inv.stage == flow_stage) {
      const auto& first_held = *batch->members.front();
      if (slot == 2 && inv.iteration < first_held.request.steps &&
          exact(profile.denoiser.timestep_dim)) {
        const auto sin_vec =
            md::MingTimestepSinusoid(profile.denoiser, first_held.sigmas[inv.iteration]);
        std::memcpy(bytes.data(), sin_vec.data(), bytes.size());
        return {};
      }
      if (slot == 3 && exact(3ULL * b.patch_rows * images)) {
        const std::uint64_t total = std::uint64_t{b.patch_rows} * images;
        for (std::uint32_t n = 0; n < images; ++n) {
          const std::uint32_t own_cap_ori = b.query_tokens + b.members[n].text_rows;
          const std::uint32_t own_cap_pad = (32U - (own_cap_ori % 32U)) % 32U;
          const auto t_img = static_cast<std::int32_t>(own_cap_ori + own_cap_pad + 1U);
          const std::size_t base = std::size_t{n} * b.patch_rows;
          for (std::uint32_t ht = 0; ht < b.patch_h; ++ht)
            for (std::uint32_t wt = 0; wt < b.patch_w; ++wt) {
              const std::size_t r = base + (std::size_t{ht} * b.patch_w) + wt;
              put(r, t_img);
              put(r + total, static_cast<std::int32_t>(ht));
              put(r + (2 * total), static_cast<std::int32_t>(wt));
            }
        }
        return {};
      }
      if (slot == 4 && exact(std::uint64_t{b.patch_rows} * b.patch_rows * images)) {
        std::memset(bytes.data(), 0, bytes.size());
        return {};
      }
      if (slot == 5 && exact(3ULL * b.cap_total * images)) {
        const std::uint64_t total = std::uint64_t{b.cap_total} * images;
        for (std::uint32_t n = 0; n < images; ++n) {
          const std::size_t base = std::size_t{n} * b.cap_total;
          for (std::uint32_t r = 0; r < b.cap_total; ++r) {
            put(base + r, static_cast<std::int32_t>(r + 1));
            put(base + r + total, std::int32_t{0});
            put(base + r + (2 * total), std::int32_t{0});
          }
        }
        return {};
      }
      if (slot == 6 && exact(std::uint64_t{b.cap_total} * b.cap_total * images)) {
        std::memset(bytes.data(), 0, bytes.size());
        for (std::uint32_t n = 0; n < images; ++n) {
          const std::uint32_t own_cap_ori = b.query_tokens + b.members[n].text_rows;
          if (own_cap_ori < b.cap_total) {
            const std::size_t plane = std::size_t{n} * b.cap_total * b.cap_total;
            for (std::uint32_t q = 0; q < b.cap_total; ++q)
              for (std::uint32_t k = own_cap_ori; k < b.cap_total; ++k)
                put(plane + k + (std::size_t{b.cap_total} * q), -INFINITY);
          }
        }
        return {};
      }
      if (slot == 7 && exact(3ULL * b.joint_total * images)) {
        const std::uint64_t total = std::uint64_t{b.joint_total} * images;
        for (std::uint32_t n = 0; n < images; ++n) {
          const std::uint32_t own_cap_ori = b.query_tokens + b.members[n].text_rows;
          const std::uint32_t own_cap_pad = (32U - (own_cap_ori % 32U)) % 32U;
          const auto t_img = static_cast<std::int32_t>(own_cap_ori + own_cap_pad + 1U);
          const std::size_t base = std::size_t{n} * b.joint_total;
          for (std::uint32_t ht = 0; ht < b.patch_h; ++ht)
            for (std::uint32_t wt = 0; wt < b.patch_w; ++wt) {
              const std::size_t r = base + (std::size_t{ht} * b.patch_w) + wt;
              put(r, t_img);
              put(r + total, static_cast<std::int32_t>(ht));
              put(r + (2 * total), static_cast<std::int32_t>(wt));
            }
          for (std::uint32_t c = 0; c < b.cap_total; ++c) {
            const std::size_t r = base + std::size_t{b.patch_rows} + c;
            put(r, static_cast<std::int32_t>(c + 1));
            put(r + total, std::int32_t{0});
            put(r + (2 * total), std::int32_t{0});
          }
        }
        return {};
      }
      if (slot == 8 && exact(std::uint64_t{b.joint_total} * b.joint_total * images)) {
        std::memset(bytes.data(), 0, bytes.size());
        for (std::uint32_t n = 0; n < images; ++n) {
          const std::uint32_t own_cap_ori = b.query_tokens + b.members[n].text_rows;
          if (own_cap_ori < b.cap_total) {
            const std::size_t plane = std::size_t{n} * b.joint_total * b.joint_total;
            for (std::uint32_t q = 0; q < b.joint_total; ++q)
              for (std::uint32_t k = b.patch_rows + own_cap_ori; k < b.joint_total; ++k)
                put(plane + k + (std::size_t{b.joint_total} * q), -INFINITY);
          }
        }
        return {};
      }
      if (slot == 10 && inv.iteration < first_held.request.steps && exact(1)) {
        const float dt =
            -(first_held.sigmas[inv.iteration + 1] - first_held.sigmas[inv.iteration]);
        put(0, dt);
        return {};
      }
      return Error("Ming transformer host input slot differs");
    }
    return Error("Ming host input does not match stage recipe");
  };

  out.finish =
      [batch](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto images = batch->geometry.images();
    const auto decoded = batch->members.front()->pixels.size() * sizeof(float);
    const auto stride = (decoded + 255) / 256 * 256;
    if (images == 1 ? bytes.size() != decoded : bytes.size() < (stride * (images - 1)) + decoded)
      return Error("Ming final output extent differs");
    const auto deliver =
        [](ImageRequestOwner& held,
           std::span<const std::byte> image) -> std::expected<std::string, std::string> {
      const auto pixels = static_cast<std::size_t>(held.request.pixels);
      for (std::size_t c = 0; c < 4; ++c)
        for (std::size_t i = 0; i < pixels; ++i) {
          float value = 0;
          std::memcpy(&value, image.data() + (((c * pixels) + i) * 4), 4);
          if (!std::isfinite(value)) return Error("image decoded output is not finite");
          const float scaled = ((std::clamp(value, -1.F, 1.F) * .5F) + .5F) * 255.F;
          const auto lo = static_cast<unsigned>(std::floor(scaled));
          const auto rounded =
              lo + static_cast<unsigned>(scaled - static_cast<float>(lo) > .5F ||
                                         (scaled - static_cast<float>(lo) == .5F && lo % 2));
          held.pixels[(i * 4) + c] = static_cast<std::byte>(rounded);
        }
      if (!held.source.output.empty()) {
        auto directory = platform::OpenPrivateDirectory(-1, held.source.output.c_str());
        if (!directory)
          return Error("image output directory: " + std::to_string(directory.error()));
        const artifact::FileDescriptor output_directory(*directory);
        const std::string_view rgba(reinterpret_cast<const char*>(held.pixels.data()),
                                    held.pixels.size());
        if (auto written =
                platform::ReplacePrivateFile(output_directory.get(), "image.rgba8", rgba);
            !written)
          return Error("image output write: " + std::to_string(written.error()));
      }
      return base::ToHex(base::Sha256().Update(held.pixels).Finish());
    };
    std::string shas;
    std::string failure;
    std::uint32_t delivered = 0;
    for (std::uint32_t n = 0; n < images; ++n) {
      auto sha = deliver(*batch->members[n], bytes.subspan(n * stride, decoded));
      if (n > 0) shas += ',';
      if (sha) {
        shas += *sha;
        ++delivered;
      } else {
        shas += '-';
        failure = sha.error();
      }
    }
    if (delivered == 0) return Error(failure);
    return shas;
  };
  return out;
}

struct Ltx25VideoGeometry {
  std::uint32_t width = 0, height = 0, num_frames = 1, fps = 24;
  std::uint32_t lat_w = 0, lat_h = 0, lat_t = 0, lat_rows = 0, frame0_rows = 0;
  std::uint32_t prompt_rows = 0, seq_len = 128, reg_count = 0;
  bool is_i2v = false;
  std::uint64_t latent_elements = 0, rgb_bytes = 0, variable_bytes = 0;
};

std::expected<Ltx25VideoGeometry, std::string> Ltx25GeometryOf(const ImageGenerationRequest& source,
                                                               const ModelSettings& settings) {
  Ltx25VideoGeometry g;
  if ((source.width == 0) != (source.height == 0))
    return Error("video request requires both output dimensions or neither");
  g.width = source.width ? source.width : settings.image_size.value;
  g.height = source.height ? source.height : settings.image_size.value;
  g.num_frames = source.num_frames ? source.num_frames : 1U;
  g.fps = source.fps ? source.fps : 24U;
  if (g.width == 0 || g.height == 0 || g.width % 32U != 0 || g.height % 32U != 0)
    return Error("LTX-2.5 width and height must be positive multiples of 32");
  if (g.num_frames == 0 || (g.num_frames - 1U) % 8U != 0)
    return Error("LTX-2.5 num_frames must satisfy (num_frames - 1) % 8 == 0");
  if (source.prompt.empty() || source.prompt.size() > 1024U)
    return Error("LTX-2.5 prompt token count must be between 1 and 1024");
  g.lat_w = g.width / 32U;
  g.lat_h = g.height / 32U;
  g.lat_t = ((g.num_frames - 1U) / 8U) + 1U;
  const std::uint64_t rows = std::uint64_t{g.lat_t} * g.lat_h * g.lat_w;
  if (rows == 0 || rows > UINT32_MAX) return Error("LTX-2.5 latent grid overflows");
  g.lat_rows = static_cast<std::uint32_t>(rows);
  g.frame0_rows = g.lat_h * g.lat_w;
  if (!source.condition_images.empty()) {
    if (source.condition_images.size() != 1U)
      return Error("LTX-2.5 image-to-video supports exactly one reference image");
    const auto& cond = source.condition_images.front();
    if (cond.width != g.width || cond.height != g.height ||
        cond.vision_rgb.size() != std::uint64_t{g.width} * g.height * 3ULL)
      return Error("LTX-2.5 reference image dimensions differ from target video geometry");
    g.is_i2v = true;
  }
  g.prompt_rows = static_cast<std::uint32_t>(source.prompt.size());
  // Connector pads valid tokens to a multiple of 128 with >= 1 learnable register.
  g.seq_len = ((g.prompt_rows / 128U) + 1U) * 128U;
  g.reg_count = g.seq_len - g.prompt_rows;
  g.latent_elements = rows * 128ULL;
  if (source.noise.size() != g.latent_elements)
    return Error("LTX-2.5 noise extent differs from video latent geometry");
  const std::uint64_t pixels = std::uint64_t{g.width} * g.height * g.num_frames;
  if (pixels > std::uint64_t{PTRDIFF_MAX} / (3 * sizeof(float)))
    return Error("LTX-2.5 decoded frame buffer overflows");
  g.rgb_bytes = pixels * 3ULL;
  const std::uint64_t cond_bytes =
      g.is_i2v ? (std::uint64_t{g.width} * g.height * 3ULL * sizeof(float)) : 0ULL;
  g.variable_bytes =
      (2ULL * g.latent_elements * sizeof(float)) + (2ULL * g.rgb_bytes) + cond_bytes + 65536ULL;
  return g;
}

base::Sha256Digest Ltx25LayoutDigest(const Ltx25VideoGeometry& g) {
  base::Sha256 layout;
  layout.Update("llmp-ltx25-video-layout-v2");
  const std::array shape{g.width,       g.height,  g.num_frames,
                         g.prompt_rows, g.seq_len, std::uint32_t{g.is_i2v ? 1U : 0U}};
  layout.Update(std::as_bytes(std::span(shape)));
  return layout.Finish();
}

struct Ltx25RequestOwner {
  Paid paid;
  std::shared_ptr<const ImageFamily> family;
  ImageGenerationRequest source;
  Ltx25VideoGeometry geom;
};

std::expected<ImageRequest, std::string> ComponentLtx25VideoRequest(
    const std::shared_ptr<const ImageFamily>& family, std::vector<ImageGenerationRequest>&& sources,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  if (sources.size() != 1) return Error("LTX-2.5 generates one video per staged request");
  if (sources.front().condition_images.size() > 1U || sources.front().drop != 0)
    return Error("LTX-2.5 supports at most one reference image and no prompt drop");
  auto geom = Ltx25GeometryOf(sources.front(), settings);
  if (!geom) return Error(geom.error());
  const std::uint64_t owner_bytes =
      sizeof(Ltx25RequestOwner) + kRequestOwnerBytes + geom->variable_bytes;
  if (!ChargeExecutionMetadata(construction, owner_bytes, construction_node, construction_cap))
    return Error("LTX-2.5 request construction exceeds available memory");
  auto held = std::make_shared<Ltx25RequestOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = owner_bytes;
  held->paid.node = construction_node;
  held->paid.cap = construction_cap;
  held->family = family;
  held->source = std::move(sources.front());
  held->geom = *geom;

  ImageRequest out;
  out.keep = held;
  out.layout = Ltx25LayoutDigest(*geom);
  base::Sha256 identity;
  identity.Update(base::ToHex(out.layout));
  identity.Update(std::as_bytes(std::span(held->source.prompt)));
  identity.Update(std::as_bytes(std::span(held->source.noise)));
  identity.Update(std::as_bytes(std::span(&geom->fps, 1)));
  if (geom->is_i2v) {
    identity.Update(std::as_bytes(std::span(held->source.condition_images.front().vision_rgb)));
  }
  out.identity = identity.Finish();

  // Ports:
  // 0: te_out [1, prompt_rows, 4096, 1] F32
  // 1: vid_ctx [1, seq_len, 4096, 1] F32
  // 2: latents [1, lat_rows, 128, 1] F32 (T2V: initialized from BF16 noise;
  //    I2V: populated by Stage 4 vae_encoder with encoded frame-0 + tail noise)
  out.ports.push_back(
      {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, geom->prompt_rows, 4096, 1})), 0, {}});
  out.ports.push_back(
      {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, geom->seq_len, 4096, 1})), 0, {}});
  auto& latent = out.ports.emplace_back(ImagePort{
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, geom->lat_rows, 128, 1})), 0, {}});
  if (!geom->is_i2v) {
    latent.initial.resize(std::size_t{geom->lat_rows} * 128U * sizeof(float));
    for (std::uint32_t r = 0; r < geom->lat_rows; ++r) {
      for (std::uint32_t c = 0; c < 128U; ++c) {
        const float val = md::FromBf16(held->source.noise[(std::size_t{r} * 128U) + c]);
        if (!std::isfinite(val)) return Error("LTX-2.5 source noise is not finite");
        std::memcpy(
            latent.initial.data() + (((std::size_t{c} * geom->lat_rows) + r) * sizeof(float)), &val,
            sizeof(float));
      }
    }
  } else {
    for (const std::uint16_t raw : held->source.noise) {
      if (!std::isfinite(md::FromBf16(raw))) return Error("LTX-2.5 source noise is not finite");
    }
  }

  constexpr auto kSteps = static_cast<std::uint32_t>(md::kLtx25DistilledSigmas.size());
  out.sequence.reserve(kSteps + (geom->is_i2v ? 4U : 3U));
  if (geom->is_i2v) out.sequence.push_back({4, 0});  // vae_encoder
  out.sequence.push_back({0, 0});                    // text_encoder
  out.sequence.push_back({1, 0});                    // connector
  for (std::uint32_t iter = 0; iter < kSteps; ++iter) out.sequence.push_back({2, iter});
  out.sequence.push_back({3, 0});  // vae_decoder
  out.first_output = geom->is_i2v ? 3U : 2U;

  out.fill = [held](const ImageInvocation& inv, std::size_t slot,
                    std::span<std::byte> bytes) -> Status {
    const auto& g = held->geom;
    const auto put = [&]<typename T>(std::size_t at, T value) {
      std::memcpy(bytes.data() + (at * sizeof(T)), &value, sizeof(T));
    };
    const auto exact = [&](std::uint64_t count) {
      return count <= SIZE_MAX / 4 && bytes.size() == count * 4;
    };
    if (inv.stage == 0) {
      if (slot == 0 && exact(g.prompt_rows)) {
        for (std::uint32_t i = 0; i < g.prompt_rows; ++i) put(i, held->source.prompt[i]);
        return {};
      }
      if (slot == 1 && exact(std::uint64_t{g.prompt_rows} * 4096U)) {
        const auto rope = md::Ltx25Gemma4RopeTable(g.prompt_rows, 16, 256, 10000.0, 1.0);
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      if (slot == 2 && exact(std::uint64_t{g.prompt_rows} * 2048U)) {
        const auto rope = md::Ltx25Gemma4RopeTable(g.prompt_rows, 8, 256, 10000.0, 1.0);
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      if (slot == 3 && exact(std::uint64_t{g.prompt_rows} * 8192U)) {
        const auto rope = md::Ltx25Gemma4RopeTable(g.prompt_rows, 16, 512, 1000000.0, 0.25);
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      if (slot == 4 && exact(std::uint64_t{g.prompt_rows} * 512U)) {
        const auto rope = md::Ltx25Gemma4RopeTable(g.prompt_rows, 1, 512, 1000000.0, 0.25);
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      if (slot == 5 && exact(std::uint64_t{g.prompt_rows} * g.prompt_rows)) {
        for (std::uint32_t q = 0; q < g.prompt_rows; ++q)
          for (std::uint32_t k = 0; k < g.prompt_rows; ++k)
            put(k + (std::size_t{g.prompt_rows} * q), k <= q ? 0.0f : -INFINITY);
        return {};
      }
      return Error("LTX-2.5 text_encoder host input slot differs");
    }
    if (inv.stage == 1) {
      if (slot == 1 && exact(g.reg_count)) {
        for (std::uint32_t k = 0; k < g.reg_count; ++k)
          put(k, static_cast<std::int32_t>((g.prompt_rows + k) % 128U));
        return {};
      }
      if (slot == 2 && exact(std::uint64_t{g.seq_len} * 4096U)) {
        const auto rope = md::Ltx25ConnectorSplitRope(g.seq_len);
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      return Error("LTX-2.5 connector host input slot differs");
    }
    if (inv.stage == 2) {
      if (slot == 2 && inv.iteration < kSteps) {
        const float sigma = md::kLtx25DistilledSigmas[inv.iteration];
        const auto sin_vec = md::Ltx25TimestepSinusoid(256, sigma * 1000.0f);
        if (!g.is_i2v && exact(256)) {
          std::memcpy(bytes.data(), sin_vec.data(), bytes.size());
          return {};
        }
        if (g.is_i2v && exact(512)) {
          // WHCN [1, 2, 256, 1]: row 0 = noisy frames (sigma*1000), row 1 = clean frame-0 (t=0).
          const auto sin_zero = md::Ltx25TimestepSinusoid(256, 0.0f);
          for (std::uint32_t c = 0; c < 256U; ++c) {
            put((std::size_t{c} * 2U) + 0U, sin_vec[c]);
            put((std::size_t{c} * 2U) + 1U, sin_zero[c]);
          }
          return {};
        }
      }
      if (slot == 3 && exact(std::uint64_t{g.lat_rows} * 4096U)) {
        const auto rope =
            md::Ltx25VideoSplitRope(g.lat_t, g.lat_h, g.lat_w, static_cast<float>(g.fps));
        std::memcpy(bytes.data(), rope.data(), bytes.size());
        return {};
      }
      if (slot == 4 && inv.iteration < kSteps) {
        const float s = md::kLtx25DistilledSigmas[inv.iteration];
        const float s_next =
            (inv.iteration + 1U < kSteps) ? md::kLtx25DistilledSigmas[inv.iteration + 1U] : 0.0f;
        const float dt = s_next - s;
        if (!g.is_i2v && exact(1)) {
          put(0, dt);
          return {};
        }
        if (g.is_i2v && exact(g.lat_rows)) {
          for (std::uint32_t r = 0; r < g.lat_rows; ++r) {
            put(r, r < g.frame0_rows ? 0.0f : dt);
          }
          return {};
        }
      }
      return Error("LTX-2.5 denoiser host input slot differs");
    }
    if (inv.stage == 4 && g.is_i2v) {
      if (slot == 0 && exact(std::uint64_t{g.width} * g.height * 3U)) {
        const auto& rgb = held->source.condition_images.front().vision_rgb;
        std::memcpy(bytes.data(), rgb.data(), bytes.size());
        return {};
      }
      const std::uint32_t tail_rows = g.lat_rows - g.frame0_rows;
      if (slot == 1 && tail_rows > 0U && exact(std::uint64_t{tail_rows} * 128U)) {
        for (std::uint32_t r = 0; r < tail_rows; ++r) {
          const std::uint32_t src_r = g.frame0_rows + r;
          for (std::uint32_t c = 0; c < 128U; ++c) {
            const float val = md::FromBf16(held->source.noise[(std::size_t{src_r} * 128U) + c]);
            put((std::size_t{c} * tail_rows) + r, val);
          }
        }
        return {};
      }
      return Error("LTX-2.5 vae_encoder host input slot differs");
    }
    return Error("LTX-2.5 host input does not match stage recipe");
  };

  out.finish = [held](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto& g = held->geom;
    const std::size_t expected_floats = std::size_t{g.width} * g.height * 3U * g.num_frames;
    if (bytes.size() != expected_floats * sizeof(float))
      return Error("LTX-2.5 final decoded video extent differs");
    std::uint64_t finish_bytes = 0;
    if (__builtin_add_overflow(static_cast<std::uint64_t>(bytes.size()), g.rgb_bytes,
                               &finish_bytes))
      return Error("LTX-2.5 decoded video finish buffer overflows");
    Paid finish_paid(held->paid.allowance, 0, held->paid.node, held->paid.cap);
    if (!finish_paid.Add(finish_bytes))
      return Error("LTX-2.5 decoded video finish buffer exceeds available memory");
    std::vector<float> whcn(expected_floats);
    std::memcpy(whcn.data(), bytes.data(), bytes.size());
    for (float v : whcn) {
      if (!std::isfinite(v)) return Error("LTX-2.5 decoded video output is not finite");
    }
    const auto rgb8 = md::Ltx25WhcnToRgb8(whcn, g.width, g.height, g.num_frames);
    if (!held->source.output.empty()) {
      auto directory = platform::OpenPrivateDirectory(-1, held->source.output.c_str());
      if (!directory) return Error("video output directory: " + std::to_string(directory.error()));
      const artifact::FileDescriptor output_directory(*directory);
      const std::string_view raw(reinterpret_cast<const char*>(rgb8.data()), rgb8.size());
      if (auto written = platform::ReplacePrivateFile(output_directory.get(), "video.rgb8", raw);
          !written)
        return Error("video output write: " + std::to_string(written.error()));
    }
    return base::ToHex(base::Sha256().Update(std::as_bytes(std::span(rgb8))).Finish());
  };
  return out;
}

std::expected<std::pair<spec::ModelSpec, spec::ModelSpec>, std::string> SplitLtx25TransformerSpec(
    const spec::ModelSpec& stored) {
  if (stored.stages.size() != 1) return Error("LTX-2.5 transformer spec must have one stage");
  const auto& st = stored.stages[0];
  std::vector<const spec::ComponentRef*> flat;
  for (const auto& layer : st.layers)
    for (const auto& c : layer.components) flat.push_back(&c);
  if (flat.size() != st.links.size())
    return Error("LTX-2.5 transformer spec component/link count differs");
  std::size_t split = 0;
  for (; split < flat.size(); ++split) {
    const bool is_patch_in = std::ranges::any_of(flat[split]->weights, [](const auto& w) {
      return w.tensor == "model.diffusion_model.patchify_proj.weight";
    });
    if (is_patch_in) break;
  }
  if (split == 0 || split >= flat.size())
    return Error("LTX-2.5 transformer spec missing patchify_proj boundary");

  spec::ModelSpec conn{.pipeline = spec::PipelineKind::kImage};
  spec::Stage conn_st{.name = "connector", .role = spec::StageRole::kDenoiser, .artifact = 0};
  conn_st.stream = st.stream;
  conn_st.folds = st.folds;
  spec::Layer conn_layer;
  for (std::size_t i = 0; i < split; ++i) {
    conn_layer.components.push_back(*flat[i]);
    spec::GraphLink lk = st.links[i];
    const auto remap_port = [](std::optional<std::uint16_t>& p) -> Status {
      if (!p) return {};
      if (*p == 4) {
        *p = 0;
        return {};
      }
      if (*p == 5) {
        *p = 1;
        return {};
      }
      return Error("LTX-2.5 connector references unexpected host port");
    };
    if (auto r = remap_port(lk.input_port); !r) return Error(r.error());
    if (auto r = remap_port(lk.auxiliary_port); !r) return Error(r.error());
    if (auto r = remap_port(lk.carry_port); !r) return Error(r.error());
    conn_st.links.push_back(lk);
  }
  conn_st.layers.push_back(std::move(conn_layer));
  conn_st.exports = {static_cast<std::uint16_t>(split)};
  conn.stages.push_back(std::move(conn_st));

  spec::ModelSpec dit{.pipeline = spec::PipelineKind::kImage};
  spec::Stage dit_st{.name = "denoiser", .role = spec::StageRole::kDenoiser, .artifact = 0};
  dit_st.stream = st.stream;
  dit_st.folds = st.folds;
  spec::Layer dit_layer;
  const auto split_u16 = static_cast<std::uint16_t>(split);
  const auto remap_val = [split_u16](std::uint16_t& v) -> Status {
    if (v == split_u16) {
      v = 0;
      return {};
    }
    if (v > split_u16) {
      v = static_cast<std::uint16_t>(v - split_u16);
      return {};
    }
    return Error("LTX-2.5 denoiser references connector internal node");
  };
  for (std::size_t i = split; i < flat.size(); ++i) {
    dit_layer.components.push_back(*flat[i]);
    spec::GraphLink lk = st.links[i];
    if (!lk.input_port) {
      if (auto r = remap_val(lk.input); !r) return Error(r.error());
    }
    if (lk.auxiliary && !lk.auxiliary_port) {
      if (auto r = remap_val(*lk.auxiliary); !r) return Error(r.error());
    }
    if (lk.carry && !lk.carry_port) {
      if (auto r = remap_val(*lk.carry); !r) return Error(r.error());
    }
    dit_st.links.push_back(lk);
  }
  dit_st.layers.push_back(std::move(dit_layer));
  for (const auto& b : st.scalar_bindings) {
    if (b.component > split_u16) {
      dit_st.scalar_bindings.push_back(
          {.component = static_cast<std::uint16_t>(b.component - split_u16),
           .parameter = b.parameter,
           .source = b.source});
    }
  }
  dit_st.exports = {static_cast<std::uint16_t>(flat.size() - split)};
  dit.stages.push_back(std::move(dit_st));
  return std::pair{std::move(conn), std::move(dit)};
}

std::expected<std::pair<std::optional<spec::ModelSpec>, spec::ModelSpec>, std::string>
SplitLtx25VaeSpec(const spec::ModelSpec& stored, std::uint32_t lat_w, std::uint32_t lat_h,
                  std::uint32_t lat_t) {
  if (stored.stages.size() != 1) return Error("LTX-2.5 VAE spec must have one stage");
  const auto& st = stored.stages[0];
  std::vector<const spec::ComponentRef*> flat;
  for (const auto& layer : st.layers)
    for (const auto& c : layer.components) flat.push_back(&c);
  if (flat.size() != st.links.size()) return Error("LTX-2.5 VAE spec component/link count differs");
  std::size_t split = 0;
  for (; split < flat.size(); ++split) {
    if (flat[split]->kind == "reshape.spatial") break;
  }
  if (split >= flat.size()) return Error("LTX-2.5 VAE spec missing decoder unpack boundary");
  if (split == 0) {
    // Legacy decoder-only VAE artifact (T2V works; I2V requires re-import).
    return std::pair<std::optional<spec::ModelSpec>, spec::ModelSpec>{std::nullopt, stored};
  }

  spec::ModelSpec enc{.pipeline = spec::PipelineKind::kImage};
  spec::Stage enc_st{.name = "vae_encoder", .role = spec::StageRole::kVae, .artifact = 0};
  enc_st.stream = st.stream;
  enc_st.folds = st.folds;
  spec::Layer enc_layer;
  for (std::size_t i = 0; i < split; ++i) {
    enc_layer.components.push_back(*flat[i]);
    enc_st.links.push_back(st.links[i]);
  }
  // Flatten encoded frame-0 latent [lat_w, lat_h, 128, 1] -> [1, lat_w * lat_h, 128, 1].
  spec::ComponentRef flatten_ref{.kind = "reshape.spatial", .version = 1};
  flatten_ref.params.push_back(
      {.name = "height", .value = static_cast<std::int64_t>(lat_w) * lat_h});
  flatten_ref.params.push_back({.name = "width", .value = std::int64_t{1}});
  enc_layer.components.push_back(std::move(flatten_ref));
  enc_st.links.push_back(spec::GraphLink{.input = static_cast<std::uint16_t>(split)});
  std::uint16_t enc_out = static_cast<std::uint16_t>(split + 1U);
  if (lat_t > 1U) {
    // Concatenate clean frame-0 latent with tail noise on host port H(0) along row axis (axis=1).
    spec::ComponentRef cat_ref{.kind = "concat.spatial", .version = 1};
    cat_ref.params.push_back({.name = "axis", .value = std::int64_t{1}});
    enc_layer.components.push_back(std::move(cat_ref));
    enc_st.links.push_back(spec::GraphLink{.input = enc_out, .auxiliary_port = std::uint16_t{0}});
    enc_out = static_cast<std::uint16_t>(split + 2U);
  }
  enc_st.layers.push_back(std::move(enc_layer));
  enc_st.exports = {enc_out};
  enc.stages.push_back(std::move(enc_st));

  spec::ModelSpec dec{.pipeline = spec::PipelineKind::kImage};
  spec::Stage dec_st{.name = "vae", .role = spec::StageRole::kVae, .artifact = 0};
  dec_st.stream = st.stream;
  dec_st.folds = st.folds;
  spec::Layer dec_layer;
  const auto split_u16 = static_cast<std::uint16_t>(split);
  const auto remap_val = [split_u16](std::uint16_t& v) -> Status {
    if (v == split_u16) {
      v = 0;
      return {};
    }
    if (v > split_u16) {
      v = static_cast<std::uint16_t>(v - split_u16);
      return {};
    }
    return Error("LTX-2.5 VAE decoder references encoder internal node");
  };
  for (std::size_t i = split; i < flat.size(); ++i) {
    dec_layer.components.push_back(*flat[i]);
    spec::GraphLink lk = st.links[i];
    if (!lk.input_port) {
      if (auto r = remap_val(lk.input); !r) return Error(r.error());
    }
    if (lk.auxiliary && !lk.auxiliary_port) {
      if (auto r = remap_val(*lk.auxiliary); !r) return Error(r.error());
    }
    if (lk.carry && !lk.carry_port) {
      if (auto r = remap_val(*lk.carry); !r) return Error(r.error());
    }
    dec_st.links.push_back(lk);
  }
  dec_st.layers.push_back(std::move(dec_layer));
  for (const auto& b : st.scalar_bindings) {
    if (b.component > split_u16) {
      dec_st.scalar_bindings.push_back(
          {.component = static_cast<std::uint16_t>(b.component - split_u16),
           .parameter = b.parameter,
           .source = b.source});
    }
  }
  dec_st.exports = {static_cast<std::uint16_t>(flat.size() - split)};
  dec.stages.push_back(std::move(dec_st));
  return std::pair<std::optional<spec::ModelSpec>, spec::ModelSpec>{std::move(enc), std::move(dec)};
}
}  // namespace

std::expected<ImageRequest, std::string> ComponentImageGenerationRequest(
    const std::shared_ptr<const ImageFamily>& family, std::vector<ImageGenerationRequest>&& sources,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  if (!family || !family->mapping) return Error("image request has no admitted family");
  if (!construction) return Error("image request lacks its paid caller owner");
  if (family->mapping->architecture == "LTX25Pipeline") {
    return ComponentLtx25VideoRequest(family, std::move(sources), settings, construction,
                                      construction_node, construction_cap);
  }
  if (family->mapping->architecture == "MingImagePipeline") {
    return ComponentMingImageRequest(family, std::move(sources), settings, construction,
                                     construction_node, construction_cap);
  }
  const auto& p = family->profile;
  const bool any_edit = std::ranges::any_of(
      sources, [](const ImageGenerationRequest& r) { return !r.condition_images.empty(); });
  if (any_edit) {
    return ComponentImageEditRequest(family, std::move(sources), settings, construction,
                                     construction_node, construction_cap);
  }
  auto checked = BatchOf(sources, settings, p, HasJointMask(*family->mapping));
  if (!checked) return Error(checked.error());
  if (!ChargeExecutionMetadata(construction, kBatchOwnerBytes, construction_node, construction_cap))
    return Error("image batch owner is unpaid");
  auto batch = std::make_shared<ImageBatchOwner>();
  batch->paid.allowance = construction;
  batch->paid.bytes = kBatchOwnerBytes;
  batch->paid.node = construction_node;
  batch->paid.cap = construction_cap;
  batch->geometry = std::move(*checked);
  const auto& g = batch->geometry;
  const std::uint32_t images = g.images();
  const auto groups = static_cast<std::uint32_t>(g.groups.size());
  for (std::uint32_t i = 0; i < images; ++i) {
    auto member = MemberOwner(family, std::move(sources[i]), g.members[i], construction,
                              construction_node, construction_cap);
    if (!member) return Error(member.error());
    // Its prompt padded to the batch's text rows (BatchGeometry).
    auto& prompt = (*member)->source.prompt;
    const std::size_t padded = std::size_t{g.text_rows} + g.drops[i];
    if (prompt.size() < padded) {
      if (prompt.empty() ||
          !(*member)->paid.Add(2 * (padded - prompt.size()) * sizeof(std::int32_t)))
        return Error("image batch prompt padding is unpaid");
      prompt.resize(padded, prompt.back());
    }
    batch->members.push_back(std::move(*member));
  }
  const auto& first = *batch->members.front();
  const auto image_rows = g.members.front().rows;
  const auto channels = p.vae.PackedChannels();
  const auto text_width = p.text.OutputWidth();
  const bool is_ideogram4 = family->mapping->architecture == "Ideogram4Pipeline";
  const std::uint32_t vae_role = is_ideogram4 ? 3U : 2U;
  const bool has_vae_affine =
      std::ranges::any_of(family->mapping->host_inputs, [vae_role](const spec::ImageHostInput& in) {
        return in.stage == vae_role && in.value == spec::ImageInputValue::kLatentAffine;
      });
  ImageRequest out;
  out.keep = batch;
  out.layout = BatchLayoutDigest(*family->mapping, g);
  base::Sha256 identity;
  identity.Update(base::ToHex(out.layout));
  for (const auto& member : batch->members) {
    identity.Update(std::as_bytes(std::span(member->source.prompt)));
    identity.Update(std::as_bytes(std::span(member->source.noise)));
  }
  identity.Update(std::as_bytes(std::span(first.sigmas)));
  identity.Update(std::as_bytes(std::span(first.timesteps)));
  out.identity = identity.Finish();
  // Port 0: the text rows (a batch's every member's, each its text rows);
  // port 1: the latents, member after member;
  // port 2 (Ideogram 4 only): pos_v conditional velocity.
  out.ports.push_back(
      {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, g.text_rows, text_width, images})),
       0,
       {}});
  auto& latent = out.ports.emplace_back(ImagePort{
      ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, image_rows, channels, images})), 0, {}});
  const std::uint64_t latent_elements = std::uint64_t{image_rows} * channels;
  latent.initial.resize(latent_elements * images * sizeof(float));
  for (std::uint32_t n = 0; n < images; ++n) {
    const auto& noise = batch->members[n]->source.noise;
    for (std::size_t row = 0; row < image_rows; ++row)
      for (std::size_t c = 0; c < channels; ++c) {
        const auto value = md::FromBf16(noise[(row * channels) + c]);
        if (!std::isfinite(value)) return Error("image source noise is not finite");
        std::memcpy(latent.initial.data() +
                        (((n * latent_elements) + row + (std::size_t{image_rows} * c)) * 4),
                    &value, 4);
      }
  }
  if (is_ideogram4) {
    out.ports.push_back(
        {ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, image_rows, channels, images})), 0, {}});
  }
  if (images > 1) {
    // A member's text view is the owner of its text stage it is.
    for (std::uint32_t n = 0; n < images; ++n) {
      std::uint8_t owner = 0;
      for (const auto& group : g.groups) {
        const auto at = std::ranges::find(group.members, n);
        if (at != group.members.end())
          owner = static_cast<std::uint8_t>(at - group.members.begin());
      }
      out.ports.push_back(
          {.format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, g.text_rows, text_width, 1})),
           .owner = owner,
           .initial = {},
           .external = false,
           .persistent = false,
           .view_of = 0U,
           .view_offset = std::uint64_t{n} * g.text_rows * text_width * sizeof(float)});
    }
    for (std::uint32_t n = 0; n < images; ++n)
      out.ports.push_back(
          {.format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({1, image_rows, channels, 1})),
           .owner = static_cast<std::uint8_t>(n),
           .initial = {},
           .external = false,
           .persistent = false,
           .view_of = 1U,
           .view_offset = n * latent_elements * sizeof(float)});
  }
  const auto steps = g.members.front().steps;
  out.sequence.reserve((is_ideogram4 ? 2 * std::size_t{steps} : std::size_t{steps}) + groups + 1);
  for (std::uint32_t t = 0; t < groups; ++t) out.sequence.push_back({t, 0});
  for (std::uint32_t iteration = 0; iteration < steps; ++iteration) {
    out.sequence.push_back({groups, iteration});
    if (is_ideogram4) out.sequence.push_back({groups + 1, iteration});
  }
  out.sequence.push_back({groups + (is_ideogram4 ? 2U : 1U), 0});
  out.first_output = groups;
  const std::size_t dec_per_owner = has_vae_affine ? 2 : 1;
  const auto slot_of = [batch, dec_per_owner, is_ideogram4](std::uint32_t stage,
                                                            std::size_t slot) -> BatchSlot {
    const auto groups = static_cast<std::uint32_t>(batch->geometry.groups.size());
    if (stage < groups) {
      const auto owner = static_cast<std::uint32_t>(slot / 3);
      return {0, batch->geometry.groups[stage].members.at(owner),
              static_cast<std::uint32_t>(slot % 3)};
    }
    if (stage == groups) return {1, 0, static_cast<std::uint32_t>(slot)};
    if (is_ideogram4 && stage == groups + 1) return {2, 0, static_cast<std::uint32_t>(slot)};
    return {is_ideogram4 ? 3U : 2U, static_cast<std::uint32_t>(slot / dec_per_owner),
            static_cast<std::uint32_t>(slot % dec_per_owner)};
  };
  out.fill = [batch, slot_of](const ImageInvocation& invocation, std::size_t slot,
                              std::span<std::byte> bytes) -> Status {
    const auto at = slot_of(invocation.stage, slot);
    if (at.owner >= batch->members.size()) return Error("image batch slot names no member");
    const auto& member = *batch->members[at.owner];
    if (batch->geometry.images() > 1 && (at.role == 1 || at.role == 2)) {
      const auto& inputs = member.family->mapping->host_inputs;
      const auto source = std::ranges::find_if(inputs, [&](const spec::ImageHostInput& input) {
        return input.stage == at.role && input.slot == at.slot;
      });
      if (source != inputs.end() && (source->value == spec::ImageInputValue::kJointPositions ||
                                     source->value == spec::ImageInputValue::kJointMask ||
                                     source->value == spec::ImageInputValue::kTokenIndicator))
        return FillBatchJoint(*batch, at.role, source->value, invocation.iteration, bytes);
    }
    return Fill(member, {at.role, invocation.iteration}, at.slot, bytes);
  };
  // Interleaved pixel bytes are in each member's request-sized construction
  // payment; no BF16 intermediate cast is imposed. A batch's decoder
  // observes each member's image at 256-byte offsets, member after member.
  out.finish =
      [batch](std::span<const std::byte> bytes) -> std::expected<std::string, std::string> {
    const auto images = batch->geometry.images();
    const std::size_t out_ch = batch->members.front()->family->profile.vae.out_channels;
    const auto decoded = batch->members.front()->request.pixels * out_ch * sizeof(float);
    const auto stride = (decoded + 255) / 256 * 256;
    if (images == 1 ? bytes.size() != decoded : bytes.size() < (stride * (images - 1)) + decoded)
      return Error("image final output extent differs");
    // One member's pixels and its output file; a member that fails here
    // writes no file (its request answers so), its peers go on.
    const auto deliver =
        [&](ImageRequestOwner& held,
            std::span<const std::byte> image) -> std::expected<std::string, std::string> {
      const auto pixels = static_cast<std::size_t>(held.request.pixels);
      for (std::size_t c = 0; c < out_ch; ++c)
        for (std::size_t i = 0; i < pixels; ++i) {
          float value = 0;
          std::memcpy(&value, image.data() + (((c * pixels) + i) * 4), 4);
          if (!std::isfinite(value)) return Error("image decoded output is not finite");
          const float scaled = ((std::clamp(value, -1.F, 1.F) * .5F) + .5F) * 255.F;
          const auto lo = static_cast<unsigned>(std::floor(scaled));
          const auto rounded =
              lo + static_cast<unsigned>(scaled - static_cast<float>(lo) > .5F ||
                                         (scaled - static_cast<float>(lo) == .5F && lo % 2));
          held.pixels[(i * 4) + c] = static_cast<std::byte>(rounded);
        }
      if (out_ch == 3) {
        for (std::size_t i = 0; i < pixels; ++i) held.pixels[(i * 4) + 3] = std::byte{0xFF};
      }
      if (!held.source.output.empty()) {
        auto directory = platform::OpenPrivateDirectory(-1, held.source.output.c_str());
        if (!directory)
          return Error("image output directory: " + std::to_string(directory.error()));
        const artifact::FileDescriptor output_directory(*directory);
        const std::string_view rgba(reinterpret_cast<const char*>(held.pixels.data()),
                                    held.pixels.size());
        if (auto written =
                platform::ReplacePrivateFile(output_directory.get(), "image.rgba8", rgba);
            !written)
          return Error("image output write: " + std::to_string(written.error()));
      }
      return base::ToHex(base::Sha256().Update(held.pixels).Finish());
    };
    // One image's hash; a batch's, each member's in order ("-" for a member
    // that failed). The batch fails only when every member did.
    std::string shas;
    std::string failure;
    std::uint32_t delivered = 0;
    for (std::uint32_t n = 0; n < images; ++n) {
      auto sha = deliver(*batch->members[n], bytes.subspan(n * stride, decoded));
      if (n > 0) shas += ',';
      if (sha) {
        shas += *sha;
        ++delivered;
      } else {
        shas += '-';
        failure = sha.error();
      }
    }
    if (delivered == 0) return Error(failure);
    return shas;
  };
  return out;
}

std::expected<ImageRequest, std::string> ComponentImageGenerationRequest(
    const std::shared_ptr<const ImageFamily>& family, ImageGenerationRequest&& source,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction,
    en::PagedNode* construction_node, std::uint64_t construction_cap) {
  std::vector<ImageGenerationRequest> one;
  one.push_back(std::move(source));
  return ComponentImageGenerationRequest(family, std::move(one), settings, construction,
                                         construction_node, construction_cap);
}

namespace {
// Whether the family's planning policy asks the graphs' builder to remove
// their layout round trips (planner/pattern.h option layout_sinking).
bool SinksLayouts(const planner::Policy& policy) {
  return !planner::Disabled(policy, "layout_sinking");
}
std::expected<std::vector<md::ImageTensor>, std::string> StoredImageTensors(
    const spec::ModelSpec& model, const spec::Source& source) {
  if (model.pipeline != spec::PipelineKind::kImage || model.stages.size() != 1 ||
      model.stages[0].artifact != 0)
    return Error("stored image component must have one image stage on its own artifact");
  std::set<std::string> names;
  spec::EachComponent(model.stages[0], [&](const spec::ComponentRef& component, std::string_view) {
    for (const auto& binding : component.weights) names.insert(binding.tensor);
  });
  std::vector<md::ImageTensor> tensors;
  tensors.reserve(names.size());
  for (const auto& name : names) {
    bool found_any = false;
    for (const auto& tensor : source.tensors) {
      if (tensor.name != name) continue;
      if (tensor.format.shape.rank == 0 || tensor.format.shape.rank > 4)
        return Error(std::format("stored image role {} has no supported source tensor", name));
      std::vector<std::uint64_t> shape;
      shape.reserve(tensor.format.shape.rank);
      for (std::size_t d = 0; d < tensor.format.shape.rank; ++d)
        shape.push_back(tensor.format.shape.ne[tensor.format.shape.rank - 1 - d]);
      tensors.push_back({.name = name,
                         .dtype = format::Info(tensor.format.encoding).name,
                         .shape = std::move(shape),
                         .part = tensor.part});
      found_any = true;
    }
    if (!found_any)
      return Error(std::format("stored image role {} has no supported source tensor", name));
  }
  return tensors;
}
}  // namespace

std::expected<std::shared_ptr<const ImageFamily>, std::string> ReadImageFamily(
    const artifact::Composition& composition,
    std::span<const artifact::Artifact* const> components) {
  auto admitted = ReadImageAdmission(composition, components);
  if (!admitted) return std::unexpected(admitted.error());
  auto family = std::make_shared<ImageFamily>();
  family->mapping = admitted->mapping;
  family->approval = admitted->approval;
  family->profile = std::move(admitted->profile);
  family->spec = std::move(admitted->family);
  return family;
}

namespace {
std::expected<ImageGeometry, std::string> ComponentImageEditGeometry(
    const std::shared_ptr<ImageGenerationSource>& source,
    std::vector<ImageGenerationRequest>&& request_sources, const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction) {
  auto model = source ? source->prepared.lock() : nullptr;
  if (!model || !construction || !model->family)
    return Error("image edit geometry requires the retained model source");
  if (!model->has_vision_tower || !model->has_vae_encoder)
    return Error("this image composition lacks the vision tower or VAE encoder required for edits");
  const auto& p = model->family->profile;
  auto geoms = ValidateEditBatchCompatibility(request_sources, settings, p);
  if (!geoms) return Error(geoms.error());
  const auto images = static_cast<std::uint32_t>(request_sources.size());
  const auto& first_src = request_sources.front();
  const auto& geom = geoms->front();
  const std::size_t k_count = first_src.condition_images.size();
  const auto [pre_drop_conds, post_drop_conds] =
      ConditionLayoutsOf(first_src, p.vae.spatial_factor);
  const std::size_t stage_count = (2 * k_count) + 3;
  const auto text_stage = static_cast<std::uint32_t>(2 * k_count);
  const auto denoiser_stage = text_stage + 1;
  const auto decoder_stage = text_stage + 2;

  std::uint64_t geometry_bytes = 0;
  if (__builtin_mul_overflow(SourceTextMappingBytes(p), std::uint64_t{k_count + 2},
                             &geometry_bytes) ||
      __builtin_add_overflow(geometry_bytes,
                             (2 * sizeof(ImageGeometryOwner)) + (2 * sizeof(ImageGeometry)) +
                                 (2 * stage_count * (sizeof(ImageStage) + 256)) + 8192,
                             &geometry_bytes) ||
      __builtin_add_overflow(geometry_bytes, model->stored_spec_bytes, &geometry_bytes))
    return Error("image edit geometry allowance overflows");
  if (!ChargeExecutionMetadata(construction, geometry_bytes, source->construction_node,
                               source->construction_cap))
    return Error("image edit geometry mapping is not prepaid");

  auto held = std::make_shared<ImageGeometryOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = geometry_bytes;
  held->paid.node = source->construction_node;
  held->paid.cap = source->construction_cap;
  held->model = model;

  const auto prompt_rows = geom.prompt_rows;
  const auto drop = first_src.drop;
  const auto text_rows = geom.text_rows;
  const auto target_rows = geom.rows;
  const auto width = geom.width;
  const auto height = geom.height;
  const auto channels = p.vae.z_dim;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> cond_pixel_dims;
  cond_pixel_dims.reserve(k_count);
  for (const auto& c : first_src.condition_images) cond_pixel_dims.emplace_back(c.width, c.height);

  auto prepared_request =
      ComponentImageEditRequest(model->family, std::move(request_sources), settings, construction,
                                source->construction_node, source->construction_cap);
  if (!prepared_request) return Error(prepared_request.error());

  std::uint64_t joint_rows = target_rows;
  {
    std::uint32_t cur = 0;
    for (const auto& c : post_drop_conds) {
      joint_rows += (c.text_slot_start - cur);
      joint_rows += std::uint64_t{c.latent_height} * c.latent_width;
      cur = c.text_slot_start + c.merged_tokens;
    }
    joint_rows += (text_rows - cur);
  }

  struct PlannedEditStage {
    std::uint16_t role = 0;
    const std::vector<md::ImageTensor>* tensors = nullptr;
    const std::vector<co::BoundTensor>* table = nullptr;
    const std::vector<std::uint32_t>* resource_ids = nullptr;
    std::uint64_t* compiler_limit = nullptr;
    format::Encoding input_encoding = format::Encoding::kF32;
    std::expected<spec::ModelSpec, std::string> mapping;
    std::vector<co::SpatialOwner> owners;
    std::vector<co::SpatialInput> inputs;
  };
  std::vector<PlannedEditStage> planned;
  planned.reserve(stage_count);

  // 0 .. K-1: VAE Encoders
  for (std::size_t k = 0; k < k_count; ++k) {
    auto enc = spec::ImageVaeEncoderSpec(model->vae_enc_profile, post_drop_conds[k].latent_height,
                                         post_drop_conds[k].latent_width);
    PlannedEditStage s{
        .role = 2,
        .tensors = &model->vae_enc_source_tensors,
        .table = &model->vae_enc_table,
        .resource_ids = &model->vae_enc_resource_ids,
        .compiler_limit = &model->vae_enc_compiler_limit,
        .input_encoding = format::Encoding::kF32,
        .mapping = enc ? std::expected<spec::ModelSpec, std::string>(std::move(enc->spec))
                       : std::unexpected(enc.error()),
        .owners = {{0,
                    {cond_pixel_dims[k].first, cond_pixel_dims[k].second,
                     model->vae_enc_profile.in_channels, 1}}},
        .inputs = {{0, 0, {1, 2, channels, 1}}}};
    planned.push_back(std::move(s));
  }
  // K .. 2K-1: Qwen3-VL Vision Towers
  for (std::size_t k = 0; k < k_count; ++k) {
    const auto gh = cond_pixel_dims[k].second / model->vision_profile.patch_size;
    const auto gw = cond_pixel_dims[k].first / model->vision_profile.patch_size;
    auto vis = spec::ImageVisionTowerSpec(model->vision_profile, gh, gw);
    PlannedEditStage s{
        .role = 0,
        .tensors = &model->vision_source_tensors,
        .table = &model->vision_table,
        .resource_ids = &model->vision_resource_ids,
        .compiler_limit = &model->vision_compiler_limit,
        .input_encoding = format::Encoding::kF32,
        .mapping = vis ? std::expected<spec::ModelSpec, std::string>(std::move(vis->spec))
                       : std::unexpected(vis.error()),
        .owners = {{0,
                    {cond_pixel_dims[k].first, cond_pixel_dims[k].second,
                     model->vision_profile.in_channels, 1}}},
        .inputs = {}};
    planned.push_back(std::move(s));
  }
  // 2K: Text Encoder Edit
  {
    auto text = spec::ImageTextEditSpec(p.text, prompt_rows, drop, model->source_tensors[0],
                                        pre_drop_conds);
    PlannedEditStage s{
        .role = 0,
        .tensors = model->source_tensors.data(),
        .table = model->tables.data(),
        .resource_ids = model->resource_ids.data(),
        .compiler_limit = model->compiler_limits.data(),
        .input_encoding = format::Encoding::kI32,
        .mapping = text ? std::expected<spec::ModelSpec, std::string>(std::move(text->spec))
                        : std::unexpected(text.error()),
        .owners = {{0, {1, prompt_rows, 1, 1}}},
        .inputs = {{0, 0, {prompt_rows, 4, 1, 1}, format::Encoding::kI32},
                   {0, 1, {prompt_rows, prompt_rows, 1, 1}}}};
    for (std::size_t k = 0; k < k_count; ++k) {
      for (std::size_t d = 0; d < 4; ++d) {
        s.inputs.push_back({0,
                            static_cast<std::uint16_t>(2 + (4 * k) + d),
                            {1, pre_drop_conds[k].merged_tokens, p.text.width, 1}});
      }
    }
    planned.push_back(std::move(s));
  }
  // 2K + 1: Denoiser Edit
  {
    auto flow = spec::ImageDenoiserEditSpec(p.denoiser, model->family->mapping->names.denoiser,
                                            text_rows, post_drop_conds, target_rows);
    PlannedEditStage s{
        .role = 1,
        .tensors = &model->source_tensors[1],
        .table = &model->tables[1],
        .resource_ids = &model->resource_ids[1],
        .compiler_limit = &model->compiler_limits[1],
        .input_encoding = format::Encoding::kF32,
        .mapping = flow ? std::expected<spec::ModelSpec, std::string>(std::move(flow->spec))
                        : std::unexpected(flow.error()),
        .owners = {{0, {1, text_rows, p.text.width, 1}}},
        .inputs = {co::SpatialInput{0, 0, {1, target_rows, channels, images}},
                   co::SpatialInput{0, 1, {1, 2, p.denoiser.timestep_dim, 1}},
                   co::SpatialInput{0, 2, {joint_rows * images, 3, 1, 1}, format::Encoding::kI32},
                   co::SpatialInput{0, 3, {joint_rows, joint_rows, 1, images}},
                   co::SpatialInput{0, 4, {1, 1, 1, 1}}}};
    for (std::size_t k = 0; k < k_count; ++k) {
      const std::uint64_t cond_rows =
          std::uint64_t{post_drop_conds[k].latent_height} * post_drop_conds[k].latent_width;
      s.inputs.push_back(
          co::SpatialInput{0, static_cast<std::uint16_t>(5 + k), {1, cond_rows, channels, 1}});
    }
    planned.push_back(std::move(s));
  }
  // 2K + 2: VAE Decoder (one owner per batched image)
  {
    const ImageStageGeometry stage_geometry{width, height, prompt_rows, drop};
    PlannedEditStage s{.role = 2,
                       .tensors = &model->source_tensors[2],
                       .table = &model->tables[2],
                       .resource_ids = &model->resource_ids[2],
                       .compiler_limit = &model->compiler_limits[2],
                       .input_encoding = format::Encoding::kF32,
                       .mapping = BindImageStage(model->stored_specs[2], p, stage_geometry),
                       .owners = {},
                       .inputs = {}};
    for (std::uint32_t n = 0; n < images; ++n) {
      const auto owner = static_cast<std::uint8_t>(n);
      s.owners.push_back({owner, {1, target_rows, channels, 1}});
      s.inputs.push_back({owner, 0, {1, 2, channels, 1}});
    }
    planned.push_back(std::move(s));
  }

  held->roles.resize(stage_count);
  held->resources.resize(stage_count);
  held->graphs.resize(stage_count);
  held->compiler_memo_bytes.resize(stage_count);
  for (std::size_t i = 0; i < stage_count; ++i) {
    auto& s = planned[i];
    held->roles[i] = s.role;
    if (!s.mapping) return Error(s.mapping.error());
    std::size_t ports = 0;
    if (__builtin_add_overflow(s.inputs.size(), s.owners.size(), &ports))
      return Error("image edit compiler port inventory overflows");
    auto compiler = CompilerBound(*s.mapping, s.tensors->size(), ports);
    if (!compiler) return Error(compiler.error());
    if (compiler->bytes > *s.compiler_limit) {
      if (!model->paid.Add(compiler->bytes - *s.compiler_limit))
        return Error("image edit compiler owners are not prepaid");
      *s.compiler_limit = compiler->bytes;
    }
    held->compiler_memo_bytes[i] = compiler->memo;
    ir::InferenceScope inference(compiler->memo);
    const std::array<std::span<const co::BoundTensor>, 1> tables{*s.table};
    auto graph = co::BuildSpatialStep(
        *s.mapping, tables, s.owners,
        {[construction, source](std::uint64_t bytes) {
           return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                          source->construction_cap);
         },
         [construction](std::uint64_t bytes) { construction->Release(bytes); }},
        {.links = s.mapping->stages[0].links,
         .reference_buffers = false,
         .input_encoding = s.input_encoding,
         .exports = s.mapping->stages[0].exports,
         .inputs = s.inputs,
         .sink_layouts = SinksLayouts(model->policy),
         .stage = s.role});
    if (!graph) return Error(std::format("image edit stage {}: {}", i, graph.error()));
    for (const auto& weight : graph->weights()) {
      for (const auto& [pname, ppart] : weight.parts) {
        auto found = std::ranges::find_if(*s.tensors, [&](const md::ImageTensor& t) {
          return t.name == pname && t.part == ppart;
        });
        if (found == s.tensors->end())
          return Error("image edit graph names an unbound source role");
        const auto index = static_cast<std::size_t>(found - s.tensors->begin());
        held->resources[i].emplace(WeightPartKey{weight.ref, ppart}, (*s.resource_ids)[index]);
      }
    }
    held->graphs[i] = std::make_shared<co::SpatialGraph>(std::move(*graph));
  }

  ImageGeometry out;
  out.keep = held;
  base::Sha256 identity;
  identity.Update(source->composition->id());
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  out.request = std::move(*prepared_request);
  for (std::size_t i = 0; i < stage_count; ++i) {
    const auto role = held->roles[i];
    ImageStage stage;
    stage.graph = held->graphs[i];
    stage.compiler_memo_bytes = held->compiler_memo_bytes[i];
    auto numerical = AdmittedImageNumerics(
        model->family->spec, *source->composition, stage.graph->graph(), *planned[i].mapping, role,
        model->backend->device(), model->backend->Backend().ConstructionFunding());
    if (!numerical) return Error(numerical.error());
    stage.numerical = std::move(*numerical);
    stage.weights = role;
    stage.pipeline_stage = role;
    stage.addresses.weight = [held, i, role](const ir::WeightRef& ref, format::PartRole part) {
      const auto at = held->resources[i].find(WeightPartKey{ref, part});
      if (at == held->resources[i].end()) return std::uint64_t{0};
      return ref.expert_array ? held->model->weights[role]->array_address(at->second)
                              : held->model->weights[role]->resource_address(at->second);
    };
    stage.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    if (i < k_count) {
      stage.inputs = {{}, {}};
      stage.outputs = {static_cast<std::uint32_t>(2 + i)};
    } else if (i < text_stage) {
      const auto k = i - k_count;
      stage.inputs = {{}};
      for (std::uint32_t d = 0; d < 4; ++d) {
        stage.outputs.emplace_back(static_cast<std::uint32_t>(2 + k_count + (4 * k) + d));
      }
    } else if (i == text_stage) {
      stage.inputs = {{}, {}, {}};
      for (std::size_t k = 0; k < k_count; ++k) {
        for (std::uint32_t d = 0; d < 4; ++d) {
          stage.inputs.emplace_back(static_cast<std::uint32_t>(2 + k_count + (4 * k) + d));
        }
      }
      stage.outputs = {0};
    } else if (i == denoiser_stage) {
      stage.observation = 1;
      stage.inputs = {0, 1, {}, {}, {}, {}};
      stage.invariant = {0, 3, 4};
      for (std::size_t k = 0; k < k_count; ++k) {
        stage.inputs.emplace_back(static_cast<std::uint32_t>(2 + k));
        stage.invariant.push_back(static_cast<std::uint32_t>(6 + k));
      }
      stage.outputs = {{}, 1};
    } else if (i == decoder_stage) {
      for (std::uint32_t n = 0; n < images; ++n) {
        stage.inputs.emplace_back(images == 1 ? 1U
                                              : static_cast<std::uint32_t>(2 + (5 * k_count) + n));
        stage.inputs.emplace_back(std::nullopt);
        stage.outputs.emplace_back(std::nullopt);
      }
      stage.observe_all = images > 1;
    }
    if (stage.numerical) identity.Update(std::as_bytes(std::span(stage.numerical->digest())));
    out.stages.push_back(std::move(stage));
  }
  out.identity = identity.Finish();
  return out;
}

std::expected<ImageGeometry, std::string> ComponentMingImageGeometry(
    const std::shared_ptr<ImageGenerationSource>& source,
    std::vector<ImageGenerationRequest>&& request_sources, const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction) {
  auto model = source ? source->prepared.lock() : nullptr;
  if (!model || !construction || !model->family)
    return Error("Ming image geometry requires the retained model source");
  const auto& p = model->family->profile;
  auto checked = MingBatchOf(request_sources, settings, p);
  if (!checked) return Error(checked.error());
  const auto b = std::move(*checked);
  const auto pl = ComputeMingPortLayout(b);
  const std::uint32_t images = b.images();
  const std::uint32_t groups = static_cast<std::uint32_t>(b.groups.size());
  const auto& geom = b.members.front();
  const std::size_t stage_count = 4U + (4U * groups);

  std::uint64_t geometry_bytes = 0;
  if (__builtin_add_overflow((2 * sizeof(ImageGeometryOwner)) + (2 * sizeof(ImageGeometry)) +
                                 (2 * stage_count * (sizeof(ImageStage) + 256)) + 16384,
                             model->stored_spec_bytes, &geometry_bytes))
    return Error("Ming image geometry allowance overflows");
  if (!ChargeExecutionMetadata(construction, geometry_bytes, source->construction_node,
                               source->construction_cap))
    return Error("Ming image geometry mapping is not prepaid");

  auto held = std::make_shared<ImageGeometryOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = geometry_bytes;
  held->paid.node = source->construction_node;
  held->paid.cap = source->construction_cap;
  held->model = model;

  const auto drop = request_sources.front().drop;
  auto prepared_request =
      ComponentMingImageRequest(model->family, std::move(request_sources), settings, construction,
                                source->construction_node, source->construction_cap);
  if (!prepared_request) return Error(prepared_request.error());

  // Helper to construct tiny sub-stage ModelSpecs for mlp_query, mlp_pre, mlp_post, unpatchify.
  const auto make_mlp_query_spec = [&]() -> spec::ModelSpec {
    spec::ModelSpec s{.pipeline = spec::PipelineKind::kImage};
    spec::Stage st{.name = "mlp_query", .role = spec::StageRole::kTextEncoder, .artifact = 0};
    st.stream.width = p.text.width;
    spec::Layer layer;
    layer.components.push_back(
        {.kind = "embedding.token",
         .version = 1,
         .weights = {{.role = "table", .tensor = "query_tokens_dict.16x16"}}});
    st.layers.push_back(std::move(layer));
    st.links.push_back({.input = 0});
    st.exports.push_back(1);
    s.stages.push_back(std::move(st));
    spec::Canonicalize(s);
    return s;
  };
  const auto make_mlp_pre_spec = [&](std::uint32_t grp_pad) -> spec::ModelSpec {
    spec::ModelSpec s{.pipeline = spec::PipelineKind::kImage};
    spec::Stage st{.name = "mlp_pre", .role = spec::StageRole::kTextEncoder, .artifact = 0};
    st.stream.width = p.text.width;
    spec::Layer layer;
    // 0: norm.rms on directvlm_in (StageInput)
    layer.components.push_back(
        {.kind = "norm.rms",
         .version = 1,
         .params = {{.name = "channels", .value = std::int64_t{p.text.width} * 3},
                    {.name = "eps", .value = 1.0e-5},
                    {.name = "norm_zero_centered", .value = false}},
         .weights = {{.role = "weight", .tensor = "proj_directvlm.0.weight"}}});
    // 1: projection.spatial 6144 -> 3840
    layer.components.push_back(
        {.kind = "projection.spatial",
         .version = 1,
         .params = {{.name = "bias", .value = true},
                    {.name = "gelu", .value = false},
                    {.name = "in_channels", .value = std::int64_t{p.text.width} * 3},
                    {.name = "out_channels", .value = std::int64_t{p.mlp.diffusion_inner_dim}},
                    {.name = "silu", .value = false}},
         .weights = {{.role = "bias", .tensor = "proj_directvlm.1.bias"},
                     {.role = "weight", .tensor = "proj_directvlm.1.weight"}}});
    // 2: projection.spatial 2048 -> 1536 (on H(0) = hs20_query)
    layer.components.push_back(
        {.kind = "projection.spatial",
         .version = 1,
         .params = {{.name = "bias", .value = true},
                    {.name = "gelu", .value = false},
                    {.name = "in_channels", .value = std::int64_t{p.text.width}},
                    {.name = "out_channels", .value = std::int64_t{p.connector.width}},
                    {.name = "silu", .value = false}},
         .weights = {{.role = "bias", .tensor = "proj_in.bias"},
                     {.role = "weight", .tensor = "proj_in.weight"}}});
    st.links.push_back({.input = 0});
    st.links.push_back({.input = 1});
    st.links.push_back({.input = 0, .input_port = 0});
    if (grp_pad > 0) {
      // 3: concat.spatial(axis=1) of cap_feats_2 (1 -> value 2) + zero pad (H(1))
      layer.components.push_back({.kind = "concat.spatial",
                                  .version = 1,
                                  .params = {{.name = "axis", .value = std::int64_t{1}}}});
      st.links.push_back({.input = 2, .auxiliary_port = 1});
      st.exports = {4, 3};
    } else {
      st.exports = {2, 3};
    }
    st.layers.push_back(std::move(layer));
    s.stages.push_back(std::move(st));
    spec::Canonicalize(s);
    return s;
  };
  const auto make_mlp_post_spec = [&]() -> spec::ModelSpec {
    spec::ModelSpec s{.pipeline = spec::PipelineKind::kImage};
    spec::Stage st{.name = "mlp_post", .role = spec::StageRole::kTextEncoder, .artifact = 0};
    st.stream.width = p.connector.width;
    spec::Layer layer;
    layer.components.push_back(
        {.kind = "projection.spatial",
         .version = 1,
         .params = {{.name = "bias", .value = true},
                    {.name = "gelu", .value = false},
                    {.name = "in_channels", .value = std::int64_t{p.connector.width}},
                    {.name = "out_channels", .value = std::int64_t{p.mlp.diffusion_c_input_dim}},
                    {.name = "silu", .value = false}},
         .weights = {{.role = "bias", .tensor = "proj_out.bias"},
                     {.role = "weight", .tensor = "proj_out.weight"}}});
    st.layers.push_back(std::move(layer));
    st.links.push_back({.input = 0});
    st.exports = {1};
    s.stages.push_back(std::move(st));
    spec::Canonicalize(s);
    return s;
  };
  const auto make_unpatchify_spec = [&]() -> spec::ModelSpec {
    spec::ModelSpec s{.pipeline = spec::PipelineKind::kImage};
    spec::Stage st{.name = "unpatchify", .role = spec::StageRole::kVae, .artifact = 0};
    st.stream.width = p.vae.z_dim;
    spec::Layer layer;
    layer.components.push_back({.kind = "unpatchify.spatial",
                                .version = 1,
                                .params = {{.name = "channels", .value = std::int64_t{p.vae.z_dim}},
                                           {.name = "grid_h", .value = std::int64_t{b.patch_h}},
                                           {.name = "grid_w", .value = std::int64_t{b.patch_w}},
                                           {.name = "patch_h", .value = std::int64_t{b.patch}},
                                           {.name = "patch_w", .value = std::int64_t{b.patch}}}});
    st.layers.push_back(std::move(layer));
    st.links.push_back({.input = 0});
    st.exports = {1};
    s.stages.push_back(std::move(st));
    spec::Canonicalize(s);
    return s;
  };

  struct PlannedMingStage {
    std::uint16_t role = 0;  // index in model->weights: 0 conn, 1 mllm, 2 mlp, 3 flow, 4 vae
    format::Encoding input_encoding = format::Encoding::kF32;
    std::expected<spec::ModelSpec, std::string> mapping;
    std::vector<co::SpatialOwner> owners;
    std::vector<co::SpatialInput> inputs;
  };
  std::vector<PlannedMingStage> planned;
  planned.reserve(stage_count);

  // Stage 0: mlp_query (role 2, one owner per max_group_size)
  {
    PlannedMingStage st{.role = 2,
                        .input_encoding = format::Encoding::kI32,
                        .mapping = make_mlp_query_spec(),
                        .owners = {},
                        .inputs = {}};
    for (std::uint32_t o = 0; o < pl.max_group_size; ++o)
      st.owners.push_back({static_cast<std::uint8_t>(o), {1, b.query_tokens, 1, 1}});
    planned.push_back(std::move(st));
  }
  // Per-group conditioning stages: mllm[g], mlp_pre[g], connector[g], mlp_post[g]
  for (const auto& grp : b.groups) {
    const std::array<spec::StageScalar, 4> mllm_scalars{{
        {"mllm_prefix_rows", std::int64_t{grp.text_rows + 1}},
        {"mllm_suffix_start", std::int64_t{grp.text_rows + 1 + b.query_tokens}},
        {"mllm_text_rows", std::int64_t{grp.text_rows}},
        {"mllm_total_rows", std::int64_t{grp.mllm_total}},
    }};
    PlannedMingStage st_mllm{
        .role = 1,
        .input_encoding = format::Encoding::kI32,
        .mapping = spec::BindStageScalars(model->stored_specs[1], mllm_scalars),
        .owners = {},
        .inputs = {}};
    const std::uint32_t grp_pad = b.cap2_padded - grp.text_rows;
    PlannedMingStage st_pre{.role = 2,
                            .input_encoding = format::Encoding::kF32,
                            .mapping = make_mlp_pre_spec(grp_pad),
                            .owners = {},
                            .inputs = {}};
    PlannedMingStage st_conn{.role = 0,
                             .input_encoding = format::Encoding::kF32,
                             .mapping = model->stored_specs[0],
                             .owners = {},
                             .inputs = {}};
    PlannedMingStage st_post{.role = 2,
                             .input_encoding = format::Encoding::kF32,
                             .mapping = make_mlp_post_spec(),
                             .owners = {},
                             .inputs = {}};
    for (std::size_t o = 0; o < grp.members.size(); ++o) {
      const auto owner = static_cast<std::uint8_t>(o);
      st_mllm.owners.push_back({owner, {1, grp.mllm_total, 1, 1}});
      st_mllm.inputs.push_back({owner, 0, {1, b.query_tokens, p.text.width, 1}});
      st_mllm.inputs.push_back({owner, 1, {grp.mllm_total, 4, 1, 1}, format::Encoding::kI32});
      st_mllm.inputs.push_back({owner, 2, {grp.mllm_total, grp.mllm_total, 1, 1}});
      st_mllm.inputs.push_back({owner, 3, {1, grp.mllm_total, 1, 1}});

      st_pre.owners.push_back({owner, {1, grp.text_rows, std::uint64_t{p.text.width} * 3, 1}});
      st_pre.inputs.push_back({owner, 0, {1, b.query_tokens, p.text.width, 1}});
      if (grp_pad > 0)
        st_pre.inputs.push_back({owner, 1, {1, grp_pad, p.mlp.diffusion_inner_dim, 1}});

      st_conn.owners.push_back({owner, {1, b.query_tokens, p.connector.width, 1}});
      st_conn.inputs.push_back({owner, 0, {b.query_tokens, 1, 1, 1}, format::Encoding::kI32});
      st_conn.inputs.push_back({owner, 1, {b.query_tokens, b.query_tokens, 1, 1}});

      st_post.owners.push_back({owner, {1, b.query_tokens, p.connector.width, 1}});
    }
    planned.push_back(std::move(st_mllm));
    planned.push_back(std::move(st_pre));
    planned.push_back(std::move(st_conn));
    planned.push_back(std::move(st_post));
  }
  // Stage 1+4*G: transformer (role 3, batched over images)
  {
    const std::array<spec::StageScalar, 2> flow_scalars{{
        {"joint_rows", std::int64_t{b.joint_total}},
        {"latent_rows", std::int64_t{b.patch_rows}},
    }};
    planned.push_back({.role = 3,
                       .input_encoding = format::Encoding::kF32,
                       .mapping = spec::BindStageScalars(model->stored_specs[3], flow_scalars),
                       .owners = {{0, {1, b.query_tokens, p.mlp.diffusion_c_input_dim, images}}},
                       .inputs = {{0, 0, {1, b.patch_rows, b.patch_channels, images}},
                                  {0, 1, {1, 1, p.denoiser.timestep_dim, 1}},
                                  {0, 2, {std::uint64_t{b.patch_rows} * images, 3, 1, 1},
                                   format::Encoding::kI32},
                                  {0, 3, {b.patch_rows, b.patch_rows, 1, images}},
                                  {0, 4, {std::uint64_t{b.cap_total} * images, 3, 1, 1},
                                   format::Encoding::kI32},
                                  {0, 5, {b.cap_total, b.cap_total, 1, images}},
                                  {0, 6, {std::uint64_t{b.joint_total} * images, 3, 1, 1},
                                   format::Encoding::kI32},
                                  {0, 7, {b.joint_total, b.joint_total, 1, images}},
                                  {0, 8, {1, b.cap2_padded, p.mlp.diffusion_inner_dim, images}},
                                  {0, 9, {1, 1, 1, 1}}}});
  }
  // Stage 2+4*G: unpatchify (role 4, zero weights)
  {
    PlannedMingStage st{.role = 4,
                        .input_encoding = format::Encoding::kF32,
                        .mapping = make_unpatchify_spec(),
                        .owners = {},
                        .inputs = {}};
    for (std::uint32_t n = 0; n < images; ++n) {
      st.owners.push_back(
          {static_cast<std::uint8_t>(n), {1, b.patch_rows, b.patch_channels, 1}});
    }
    planned.push_back(std::move(st));
  }
  // Stage 3+4*G: vae (role 4)
  {
    const ImageStageGeometry stage_geometry{geom.width, geom.height, geom.prompt_rows, drop};
    PlannedMingStage st{.role = 4,
                        .input_encoding = format::Encoding::kF32,
                        .mapping = BindImageStage(model->stored_specs[4], p, stage_geometry),
                        .owners = {},
                        .inputs = {}};
    for (std::uint32_t n = 0; n < images; ++n) {
      st.owners.push_back({static_cast<std::uint8_t>(n), {1, geom.rows, p.vae.z_dim, 1}});
    }
    planned.push_back(std::move(st));
  }

  held->roles.resize(stage_count);
  held->resources.resize(stage_count);
  held->graphs.resize(stage_count);
  held->compiler_memo_bytes.resize(stage_count);
  for (std::size_t i = 0; i < stage_count; ++i) {
    auto& s = planned[i];
    const auto role = s.role;
    held->roles[i] = role;
    if (!s.mapping) return Error(s.mapping.error());
    std::size_t ports = 0;
    if (__builtin_add_overflow(s.inputs.size(), s.owners.size(), &ports))
      return Error("Ming compiler port inventory overflows");
    auto compiler = CompilerBound(*s.mapping, model->source_tensors[role].size(), ports);
    if (!compiler) return Error(compiler.error());
    if (compiler->bytes > model->compiler_limits[role]) {
      if (!model->paid.Add(compiler->bytes - model->compiler_limits[role]))
        return Error("Ming compiler owners are not prepaid");
      model->compiler_limits[role] = compiler->bytes;
    }
    held->compiler_memo_bytes[i] = compiler->memo;
    ir::InferenceScope inference(compiler->memo);
    const std::array<std::span<const co::BoundTensor>, 1> tables{model->tables[role]};
    auto graph = co::BuildSpatialStep(
        *s.mapping, tables, s.owners,
        {[construction, source](std::uint64_t bytes) {
           return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                          source->construction_cap);
         },
         [construction](std::uint64_t bytes) { construction->Release(bytes); }},
        {.links = s.mapping->stages[0].links,
         .reference_buffers = false,
         .input_encoding = s.input_encoding,
         .exports = s.mapping->stages[0].exports,
         .inputs = s.inputs,
         .sink_layouts = SinksLayouts(model->policy),
         .stage = role});
    if (!graph) return Error(std::format("Ming stage {}: {}", i, graph.error()));
    const auto& role_artifact = model->weights[role]->artifact();
    for (const auto& weight : graph->weights()) {
      if (weight.ref.expert_array) {
        if (weight.parts.size() != 1 || weight.parts[0].second != format::PartRole::kData)
          return Error("Ming source part contract changed");
        const auto arr_idx = role_artifact.FindExpertArray(weight.parts[0].first);
        if (!arr_idx) return Error("Ming graph names an unbound expert array");
        held->resources[i].emplace(WeightPartKey{weight.ref, format::PartRole::kData}, *arr_idx);
        if (role < model->role_expert_pitches.size() &&
            *arr_idx < model->role_expert_pitches[role].size()) {
          model->expert_pitch[weight.ref] = model->role_expert_pitches[role][*arr_idx];
        }
        continue;
      }
      for (const auto& [pname, ppart] : weight.parts) {
        auto found = std::ranges::find_if(
            model->source_tensors[role],
            [&](const md::ImageTensor& t) { return t.name == pname && t.part == ppart; });
        if (found == model->source_tensors[role].end())
          return Error("Ming graph names an unbound source role");
        const auto index = static_cast<std::size_t>(found - model->source_tensors[role].begin());
        held->resources[i].emplace(WeightPartKey{weight.ref, ppart},
                                   model->resource_ids[role][index]);
      }
    }
    held->graphs[i] = std::make_shared<co::SpatialGraph>(std::move(*graph));
  }

  ImageGeometry out;
  out.keep = held;
  base::Sha256 identity;
  identity.Update(source->composition->id());
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  out.request = std::move(*prepared_request);
  const std::size_t flow_stage = 1U + (4U * groups);
  const std::size_t unpatch_stage = flow_stage + 1U;
  const std::size_t vae_stage = flow_stage + 2U;
  for (std::size_t i = 0; i < stage_count; ++i) {
    const auto role = held->roles[i];
    ImageStage stage;
    stage.graph = held->graphs[i];
    stage.compiler_memo_bytes = held->compiler_memo_bytes[i];
    auto numerical = AdmittedImageNumerics(
        model->family->spec, *source->composition, stage.graph->graph(), *planned[i].mapping, role,
        model->backend->device(), model->backend->Backend().ConstructionFunding());
    if (!numerical) return Error(numerical.error());
    stage.numerical = std::move(*numerical);
    stage.weights = role;
    stage.pipeline_stage = role;
    stage.addresses.weight = [held, i, role](const ir::WeightRef& ref, format::PartRole part) {
      const auto at = held->resources[i].find(WeightPartKey{ref, part});
      if (at == held->resources[i].end()) return std::uint64_t{0};
      return ref.expert_array ? held->model->weights[role]->array_address(at->second)
                              : held->model->weights[role]->resource_address(at->second);
    };
    stage.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    if (i == 0) {
      for (std::uint32_t o = 0; o < pl.max_group_size; ++o) {
        stage.inputs.emplace_back(std::nullopt);
        stage.outputs.emplace_back(pl.query_for(o));
      }
    } else if (i < flow_stage) {
      const std::size_t rel = i - 1U;
      const auto& grp = b.groups[rel / 4U];
      const std::size_t kind = rel % 4U;
      if (kind == 0) {
        for (std::size_t o = 0; o < grp.members.size(); ++o) {
          const std::uint32_t m = grp.members[o];
          stage.inputs.insert(
              stage.inputs.end(),
              {{}, pl.query_for(static_cast<std::uint32_t>(o)), {}, {}, {}});
          stage.outputs.emplace_back(pl.directvlm(m));
          stage.outputs.emplace_back(pl.hs20(m));
        }
      } else if (kind == 1) {
        const std::uint32_t grp_pad = b.cap2_padded - grp.text_rows;
        for (const std::uint32_t m : grp.members) {
          stage.inputs.emplace_back(pl.directvlm(m));
          stage.inputs.emplace_back(pl.hs20(m));
          if (grp_pad > 0) stage.inputs.emplace_back(std::nullopt);
          stage.outputs.emplace_back(pl.cap2_view(m));
          stage.outputs.emplace_back(pl.conn_in(m));
        }
      } else if (kind == 2) {
        for (const std::uint32_t m : grp.members) {
          stage.inputs.insert(stage.inputs.end(), {pl.conn_in(m), {}, {}});
          stage.outputs.emplace_back(pl.conn_out(m));
        }
      } else {
        for (const std::uint32_t m : grp.members) {
          stage.inputs.emplace_back(pl.conn_out(m));
          stage.outputs.emplace_back(pl.cap_feats_view(m));
        }
      }
    } else if (i == flow_stage) {
      stage.observation = 1;
      stage.inputs = {1, 2, {}, {}, {}, {}, {}, {}, {}, 0, {}};
      stage.outputs = {{}, 2};
      stage.invariant = {0, 3, 4, 5, 6, 7, 8, 9};
    } else if (i == unpatch_stage) {
      for (std::uint32_t n = 0; n < images; ++n) {
        stage.inputs.emplace_back(pl.latent_view(n));
        stage.outputs.emplace_back(pl.unpatched(n));
      }
    } else if (i == vae_stage) {
      for (std::uint32_t n = 0; n < images; ++n) {
        stage.inputs.emplace_back(pl.unpatched(n));
        stage.outputs.emplace_back(std::nullopt);
      }
      stage.observe_all = images > 1;
    }
    if (stage.numerical) identity.Update(std::as_bytes(std::span(stage.numerical->digest())));
    out.stages.push_back(std::move(stage));
  }
  out.identity = identity.Finish();
  return out;
}

std::expected<ImageGeometry, std::string> ComponentLtx25VideoGeometry(
    const std::shared_ptr<ImageGenerationSource>& source,
    std::vector<ImageGenerationRequest>&& request_sources, const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction) {
  auto model = source ? source->prepared.lock() : nullptr;
  if (!model || !construction || !model->family)
    return Error("LTX-2.5 video geometry requires the retained model source");
  if (request_sources.size() != 1) return Error("LTX-2.5 generates one video per staged request");
  auto geom_res = Ltx25GeometryOf(request_sources.front(), settings);
  if (!geom_res) return Error(geom_res.error());
  const auto& g = *geom_res;
  const std::size_t stage_count = g.is_i2v ? 5U : 4U;

  std::uint64_t geometry_bytes = 0;
  if (__builtin_add_overflow((2 * sizeof(ImageGeometryOwner)) + (2 * sizeof(ImageGeometry)) +
                                 (2 * stage_count * (sizeof(ImageStage) + 256)) + 16384,
                             model->stored_spec_bytes, &geometry_bytes))
    return Error("LTX-2.5 video geometry allowance overflows");
  if (!ChargeExecutionMetadata(construction, geometry_bytes, source->construction_node,
                               source->construction_cap))
    return Error("LTX-2.5 video geometry mapping is not prepaid");

  auto held = std::make_shared<ImageGeometryOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = geometry_bytes;
  held->paid.node = source->construction_node;
  held->paid.cap = source->construction_cap;
  held->model = model;

  auto prepared_request =
      ComponentLtx25VideoRequest(model->family, std::move(request_sources), settings, construction,
                                 source->construction_node, source->construction_cap);
  if (!prepared_request) return Error(prepared_request.error());

  auto split = SplitLtx25TransformerSpec(model->stored_specs[1]);
  if (!split) return Error(split.error());
  auto& [conn_spec, dit_raw] = *split;
  if (g.is_i2v) {
    const bool has_cond_prefix = std::ranges::any_of(
        dit_raw.stages[0].scalar_bindings,
        [](const spec::StageScalarBinding& b) { return b.source == "condition_prefix_rows"; });
    if (!has_cond_prefix) {
      return Error(
          "LTX-2.5 transformer artifact lacks condition_prefix_rows bindings for image-to-video; "
          "re-import model");
    }
  }
  const std::array<spec::StageScalar, 1> dit_scalars{
      {{"condition_prefix_rows", g.is_i2v ? g.frame0_rows : 0U}}};
  auto dit_spec = spec::BindStageScalars(dit_raw, dit_scalars);
  if (!dit_spec) return Error(dit_spec.error());

  auto vae_split = SplitLtx25VaeSpec(model->stored_specs[2], g.lat_w, g.lat_h, g.lat_t);
  if (!vae_split) return Error(vae_split.error());
  auto& [vae_enc_spec, vae_dec_raw] = *vae_split;
  if (g.is_i2v && !vae_enc_spec.has_value())
    return Error("LTX-2.5 VAE artifact lacks encoder weights for image-to-video; re-import model");
  const std::array<spec::StageScalar, 2> vae_scalars{
      {{"latent_height", g.lat_h}, {"latent_width", g.lat_w}}};
  auto vae_spec = spec::BindStageScalars(vae_dec_raw, vae_scalars);
  if (!vae_spec) return Error(vae_spec.error());

  struct Planned {
    std::uint16_t role = 0;
    std::expected<spec::ModelSpec, std::string> mapping;
    std::vector<co::SpatialOwner> owners;
    std::vector<co::SpatialInput> inputs;
    format::Encoding input_encoding = format::Encoding::kF32;
  };
  std::vector<Planned> planned;
  planned.reserve(stage_count);
  // Stage 0: Gemma 4 12B text encoder + 49-layer projection
  planned.push_back({.role = 0,
                     .mapping = model->stored_specs[0],
                     .owners = {{0, {1, g.prompt_rows, 1, 1}}},
                     .inputs =
                         {
                             co::SpatialInput{0, 0, {1, g.prompt_rows, 4096, 1}},
                             co::SpatialInput{0, 1, {1, g.prompt_rows, 2048, 1}},
                             co::SpatialInput{0, 2, {1, g.prompt_rows, 8192, 1}},
                             co::SpatialInput{0, 3, {1, g.prompt_rows, 512, 1}},
                             co::SpatialInput{0, 4, {g.prompt_rows, g.prompt_rows, 1, 1}},
                         },
                     .input_encoding = format::Encoding::kI32});
  // Stage 1: 8-layer 1D video embeddings connector (artifact 1)
  planned.push_back({.role = 1,
                     .mapping = std::move(conn_spec),
                     .owners = {{0, {1, g.prompt_rows, 4096, 1}}},
                     .inputs =
                         {
                             co::SpatialInput{0, 0, {1, g.reg_count, 1, 1}, format::Encoding::kI32},
                             co::SpatialInput{0, 1, {1, g.seq_len, 4096, 1}},
                         },
                     .input_encoding = format::Encoding::kF32});
  // Stage 2: 48-layer 3D video DiT denoiser (artifact 1)
  planned.push_back({.role = 1,
                     .mapping = std::move(*dit_spec),
                     .owners = {{0, {1, g.seq_len, 4096, 1}}},
                     .inputs =
                         {
                             co::SpatialInput{0, 0, {1, g.lat_rows, 128, 1}},
                             co::SpatialInput{0, 1, {1, g.is_i2v ? 2U : 1U, 256, 1}},
                             co::SpatialInput{0, 2, {1, g.lat_rows, 4096, 1}},
                             co::SpatialInput{0, 3, {1, g.is_i2v ? g.lat_rows : 1U, 1, 1}},
                         },
                     .input_encoding = format::Encoding::kF32});
  // Stage 3: 3D Conv video VAE decoder (artifact 2)
  planned.push_back({.role = 2,
                     .mapping = std::move(*vae_spec),
                     .owners = {{0, {1, g.lat_rows, 128, 1}}},
                     .inputs = {},
                     .input_encoding = format::Encoding::kF32});
  if (g.is_i2v) {
    // Stage 4: 3D Conv video VAE encoder (artifact 2) + optional tail-noise concat
    std::vector<co::SpatialInput> enc_inputs;
    if (g.lat_t > 1U) {
      enc_inputs.push_back(co::SpatialInput{0, 0, {1, g.lat_rows - g.frame0_rows, 128, 1}});
    }
    planned.push_back({.role = 2,
                       .mapping = std::move(*vae_enc_spec),
                       .owners = {{0, {g.width, g.height, 3, 1}}},
                       .inputs = std::move(enc_inputs),
                       .input_encoding = format::Encoding::kF32});
  }

  const auto& source_tensors = model->source_tensors;
  held->roles.resize(stage_count);
  held->resources.resize(stage_count);
  held->graphs.resize(stage_count);
  held->compiler_memo_bytes.resize(stage_count);
  for (std::size_t i = 0; i < stage_count; ++i) {
    auto& stage = planned[i];
    const auto role = stage.role;
    held->roles[i] = role;
    if (!stage.mapping) return Error(stage.mapping.error());
    std::size_t ports = 0;
    if (__builtin_add_overflow(stage.inputs.size(), stage.owners.size(), &ports))
      return Error("LTX-2.5 compiler port inventory overflows");
    auto compiler = CompilerBound(*stage.mapping, source_tensors[role].size(), ports);
    if (!compiler) return Error(compiler.error());
    if (compiler->bytes > model->compiler_limits[role]) {
      if (!model->paid.Add(compiler->bytes - model->compiler_limits[role]))
        return Error("LTX-2.5 compiler owners are not prepaid");
      model->compiler_limits[role] = compiler->bytes;
    }
    held->compiler_memo_bytes[i] = compiler->memo;
    ir::InferenceScope inference(compiler->memo);
    const std::array<std::span<const co::BoundTensor>, 1> tables{model->tables[role]};
    auto graph = co::BuildSpatialStep(
        *stage.mapping, tables, stage.owners,
        {[construction, source](std::uint64_t bytes) {
           return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                          source->construction_cap);
         },
         [construction](std::uint64_t bytes) { construction->Release(bytes); }},
        {.links = stage.mapping->stages[0].links,
         .reference_buffers = false,
         .input_encoding = stage.input_encoding,
         .exports = stage.mapping->stages[0].exports,
         .inputs = stage.inputs,
         .sink_layouts = SinksLayouts(model->policy),
         .stage = role});
    if (!graph) return Error(std::format("LTX-2.5 stage {}: {}", i, graph.error()));
    for (const auto& weight : graph->weights()) {
      for (const auto& [pname, ppart] : weight.parts) {
        auto found = std::ranges::find_if(source_tensors[role], [&](const md::ImageTensor& t) {
          return t.name == pname && t.part == ppart;
        });
        if (found == source_tensors[role].end())
          return Error(std::format("LTX-2.5 stage {} names unbound source role {}", i, pname));
        const auto index = static_cast<std::size_t>(found - source_tensors[role].begin());
        held->resources[i].emplace(WeightPartKey{weight.ref, ppart},
                                   model->resource_ids[role][index]);
      }
    }
    held->graphs[i] = std::make_shared<co::SpatialGraph>(std::move(*graph));
  }

  ImageGeometry out;
  out.keep = held;
  base::Sha256 identity;
  identity.Update(source->composition->id());
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  out.request = std::move(*prepared_request);
  for (std::size_t i = 0; i < stage_count; ++i) {
    const auto role = held->roles[i];
    ImageStage stage;
    stage.graph = held->graphs[i];
    stage.compiler_memo_bytes = held->compiler_memo_bytes[i];
    auto numerical = AdmittedImageNumerics(
        model->family->spec, *source->composition, stage.graph->graph(), *planned[i].mapping, role,
        model->backend->device(), model->backend->Backend().ConstructionFunding());
    if (!numerical) return Error(numerical.error());
    stage.numerical = std::move(*numerical);
    stage.weights = role;
    stage.pipeline_stage = role;
    stage.addresses.weight = [held, i, role](const ir::WeightRef& ref, format::PartRole part) {
      const auto at = held->resources[i].find(WeightPartKey{ref, part});
      if (at == held->resources[i].end()) return std::uint64_t{0};
      return ref.expert_array ? held->model->weights[role]->array_address(at->second)
                              : held->model->weights[role]->resource_address(at->second);
    };
    stage.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    switch (i) {
      case 0:  // text_encoder
        stage.inputs = {{}, {}, {}, {}, {}, {}};
        stage.outputs = {0};
        break;
      case 1:  // connector
        stage.inputs = {0, {}, {}};
        stage.outputs = {1};
        break;
      case 2:  // denoiser
        stage.observation = 0;
        stage.inputs = {1, 2, {}, {}, {}};
        stage.outputs = {2};
        stage.invariant = {0, 3};
        break;
      case 3:  // vae_decoder
        stage.inputs = {2};
        stage.outputs = {{}};
        break;
      case 4:  // vae_encoder (I2V)
        stage.inputs = g.lat_t > 1U ? std::vector<std::optional<std::uint32_t>>{{}, {}}
                                    : std::vector<std::optional<std::uint32_t>>{{}};
        stage.outputs = {2};
        break;
      default:
        break;
    }
    if (stage.numerical) identity.Update(std::as_bytes(std::span(stage.numerical->digest())));
    out.stages.push_back(std::move(stage));
  }
  out.identity = identity.Finish();
  return out;
}
}  // namespace

std::expected<ImageGeometry, std::string> ComponentImageGenerationGeometry(
    const std::shared_ptr<ImageGenerationSource>& source,
    std::vector<ImageGenerationRequest>&& request_sources, const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction) {
  auto model = source ? source->prepared.lock() : nullptr;
  if (!model || !construction || !model->family)
    return Error("image geometry requires the retained model source");
  if (model->family->mapping->architecture == "LTX25Pipeline") {
    return ComponentLtx25VideoGeometry(source, std::move(request_sources), settings, construction);
  }
  if (model->family->mapping->architecture == "MingImagePipeline") {
    return ComponentMingImageGeometry(source, std::move(request_sources), settings, construction);
  }
  const bool any_edit = std::ranges::any_of(
      request_sources, [](const ImageGenerationRequest& r) { return !r.condition_images.empty(); });
  if (any_edit) {
    return ComponentImageEditGeometry(source, std::move(request_sources), settings, construction);
  }
  const auto& p = model->family->profile;
  const bool has_joint_mask = HasJointMask(*model->family->mapping);
  auto checked = BatchOf(request_sources, settings, p, has_joint_mask);
  if (!checked) return Error(checked.error());
  const auto batch = std::move(*checked);
  const auto images = batch.images();
  const auto groups = static_cast<std::uint32_t>(batch.groups.size());
  const bool is_ideogram4 = model->family->mapping->architecture == "Ideogram4Pipeline";
  const std::uint32_t vae_role = is_ideogram4 ? 3U : 2U;
  const auto stage_count = groups + (is_ideogram4 ? 3U : 2U);
  const auto image_rows = batch.members.front().rows;
  const auto channels = p.vae.PackedChannels();
  const auto text_width = p.text.OutputWidth();
  const bool has_vae_affine = std::ranges::any_of(
      model->family->mapping->host_inputs, [vae_role](const spec::ImageHostInput& in) {
        return in.stage == vae_role && in.value == spec::ImageInputValue::kLatentAffine;
      });
  const auto width = batch.members.front().width;
  const auto height = batch.members.front().height;
  // Each text stage's mapping and every stage's retained descriptors.
  std::uint64_t geometry_bytes = 0;
  if (__builtin_mul_overflow(SourceTextMappingBytes(p), std::uint64_t{groups}, &geometry_bytes) ||
      __builtin_add_overflow(geometry_bytes,
                             (2 * sizeof(ImageGeometryOwner)) + (2 * sizeof(ImageGeometry)) +
                                 (std::size_t{2} * stage_count * (sizeof(ImageStage) + 256)) + 4096,
                             &geometry_bytes) ||
      __builtin_add_overflow(geometry_bytes, model->stored_spec_bytes, &geometry_bytes))
    return Error("stored image geometry copy allowance overflows");
  if (!ChargeExecutionMetadata(construction, geometry_bytes, source->construction_node,
                               source->construction_cap))
    return Error("image geometry mapping is not prepaid");
  auto held = std::make_shared<ImageGeometryOwner>();
  held->paid.allowance = construction;
  held->paid.bytes = geometry_bytes;
  held->paid.node = source->construction_node;
  held->paid.cap = source->construction_cap;
  held->model = model;
  auto prepared_request = ComponentImageGenerationRequest(
      model->family, std::move(request_sources), settings, construction, source->construction_node,
      source->construction_cap);
  if (!prepared_request) return Error(prepared_request.error());
  const auto& source_tensors = model->source_tensors;
  // The denoiser and decoder bind the batch's text rows (its longest
  // member's prompt less that member's drop).
  const auto drop = batch.drops.front();
  const ImageStageGeometry stage_geometry{width, height, batch.text_rows + drop, drop};
  const auto joint = batch.joint;
  struct Planned {
    std::uint16_t role = 0;
    std::expected<spec::ModelSpec, std::string> mapping;
    std::vector<co::SpatialOwner> owners;
    std::vector<co::SpatialInput> inputs;
  };
  std::vector<Planned> planned;
  planned.reserve(stage_count);
  for (const auto& group : batch.groups) {
    const auto prompt_rows = group.prompt_rows;
    auto text_mapping =
        spec::ImageTextSpec(p.text, prompt_rows, group.drop,
                            md::TextEncoderTensors(p.text, model->family->mapping->names.text));
    if (!text_mapping) return Error(text_mapping.error());
    if (!model->text_split_parts.empty()) {
      for (auto& st : text_mapping->spec.stages) {
        spec::EachComponent(st, [&](spec::ComponentRef& ref, const std::string&) {
          std::vector<spec::WeightBinding> expanded;
          expanded.reserve(ref.weights.size() * 2);
          for (const auto& w : ref.weights) {
            const auto it = w.part == format::PartRole::kData
                                ? model->text_split_parts.find(w.tensor)
                                : model->text_split_parts.end();
            if (it == model->text_split_parts.end()) {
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
      spec::Canonicalize(text_mapping->spec);
    }
    Planned text{.role = 0, .mapping = std::move(text_mapping->spec), .owners = {}, .inputs = {}};
    for (std::size_t o = 0; o < group.members.size(); ++o) {
      const auto owner = static_cast<std::uint8_t>(o);
      text.owners.push_back({owner, {1, prompt_rows, 1, 1}});
      text.inputs.push_back({owner, 0, {prompt_rows, 1, 1, 1}, format::Encoding::kI32});
      text.inputs.push_back({owner, 1, {prompt_rows, prompt_rows, 1, 1}});
    }
    planned.push_back(std::move(text));
  }
  {
    Planned flow{.role = 1,
                 .mapping = BindImageStage(model->stored_specs[1], p, stage_geometry),
                 .owners = {},
                 .inputs = {}};
    flow.owners.push_back({0, {1, batch.text_rows, text_width, images}});
    if (is_ideogram4) {
      flow.inputs = {
          co::SpatialInput{0, 0, {1, image_rows, channels, images}},
          co::SpatialInput{0, 1, {1, 1, p.denoiser.timestep_dim, 1}},
          co::SpatialInput{0, 2, {std::uint64_t{joint} * images, 4, 1, 1}, format::Encoding::kI32},
          co::SpatialInput{0, 3, {1, joint, 1, images}, format::Encoding::kI32},
      };
      planned.push_back(std::move(flow));
      Planned uncond{.role = 2,
                     .mapping = BindImageStage(model->stored_specs[2], p, stage_geometry),
                     .owners = {},
                     .inputs = {}};
      uncond.owners.push_back({0, {1, image_rows, channels, images}});
      uncond.inputs = {
          co::SpatialInput{0, 0, {1, image_rows, channels, images}},
          co::SpatialInput{0, 1, {1, 1, p.denoiser.timestep_dim, 1}},
          co::SpatialInput{
              0, 2, {std::uint64_t{image_rows} * images, 4, 1, 1}, format::Encoding::kI32},
          co::SpatialInput{0, 3, {1, image_rows, 1, images}, format::Encoding::kI32},
          co::SpatialInput{0, 4, {1, 1, 1, 1}},
          co::SpatialInput{0, 5, {1, 1, 1, 1}},
      };
      planned.push_back(std::move(uncond));
    } else {
      flow.inputs = {
          co::SpatialInput{0, 0, {1, image_rows, channels, images}},
          co::SpatialInput{0, 1, {1, 2, p.denoiser.timestep_dim, 1}},
          co::SpatialInput{0,
                           2,
                           {std::uint64_t{joint} * images, p.denoiser.rope_axis_count, 1, 1},
                           format::Encoding::kI32}};
      if (has_joint_mask) {
        flow.inputs.push_back(co::SpatialInput{0, 3, {joint, joint, 1, images}});
        flow.inputs.push_back(co::SpatialInput{0, 4, {1, 1, 1, 1}});
      } else {
        flow.inputs.push_back(co::SpatialInput{0, 3, {1, 1, 1, 1}});
      }
      planned.push_back(std::move(flow));
    }
    Planned vae{.role = static_cast<std::uint16_t>(vae_role),
                .mapping = BindImageStage(model->stored_specs[vae_role], p, stage_geometry),
                .owners = {},
                .inputs = {}};
    for (std::uint32_t n = 0; n < images; ++n) {
      const auto owner = static_cast<std::uint8_t>(n);
      vae.owners.push_back({owner, {1, image_rows, channels, 1}});
      if (has_vae_affine) vae.inputs.push_back({owner, 0, {1, 2, channels, 1}});
    }
    planned.push_back(std::move(vae));
  }
  held->roles.resize(stage_count);
  held->resources.resize(stage_count);
  held->graphs.resize(stage_count);
  held->compiler_memo_bytes.resize(stage_count);
  for (std::size_t i = 0; i < stage_count; ++i) {
    auto& stage = planned[i];
    const auto role = stage.role;
    held->roles[i] = role;
    if (!stage.mapping) return Error(stage.mapping.error());
    std::size_t ports = 0;
    if (__builtin_add_overflow(stage.inputs.size(), stage.owners.size(), &ports))
      return Error("image compiler port inventory overflows");
    auto compiler = CompilerBound(*stage.mapping, source_tensors[role].size(), ports);
    if (!compiler) return Error(compiler.error());
    // Compilation is serial on the model owner. Retained old/candidate graph
    // descriptors each have their own BuildSpatialStep payment; this common
    // two-program compiler scratch ceiling is held once at its high-water.
    if (compiler->bytes > model->compiler_limits[role]) {
      if (!model->paid.Add(compiler->bytes - model->compiler_limits[role]))
        return Error("image complete compiler owners are not prepaid");
      model->compiler_limits[role] = compiler->bytes;
    }
    held->compiler_memo_bytes[i] = compiler->memo;
    ir::InferenceScope inference(compiler->memo);
    const std::array<std::span<const co::BoundTensor>, 1> tables{model->tables[role]};
    auto graph = co::BuildSpatialStep(
        *stage.mapping, tables, stage.owners,
        {[construction, source](std::uint64_t bytes) {
           return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                          source->construction_cap);
         },
         [construction](std::uint64_t bytes) { construction->Release(bytes); }},
        {.links = stage.mapping->stages[0].links,
         .reference_buffers = false,
         .input_encoding = role == 0 ? format::Encoding::kI32 : format::Encoding::kF32,
         .exports = stage.mapping->stages[0].exports,
         .inputs = stage.inputs,
         .sink_layouts = SinksLayouts(model->policy),
         .stage = role});
    if (!graph) return Error(std::format("image stage {}: {}", i, graph.error()));
    if (role != 0) {
      auto valid = ValidateImageStageOutputs(stage.mapping->stages[0].role, graph->outputs(), p,
                                             stage_geometry, images);
      if (!valid) return Error(valid.error());
    }
    for (const auto& weight : graph->weights()) {
      for (const auto& [pname, ppart] : weight.parts) {
        auto found = std::ranges::find_if(source_tensors[role], [&](const md::ImageTensor& t) {
          return t.name == pname && t.part == ppart;
        });
        if (found == source_tensors[role].end())
          return Error("image graph names an unbound source role");
        const auto index = static_cast<std::size_t>(found - source_tensors[role].begin());
        held->resources[i].emplace(WeightPartKey{weight.ref, ppart},
                                   model->resource_ids[role][index]);
      }
    }
    held->graphs[i] = std::make_shared<co::SpatialGraph>(std::move(*graph));
  }
  ImageGeometry out;
  out.keep = held;
  base::Sha256 identity;
  identity.Update(source->composition->id());
  for (const auto& graph : held->graphs) identity.Update(base::ToHex(graph->graph().Digest()));
  out.request = std::move(*prepared_request);
  const std::uint32_t view_base = is_ideogram4 ? 3U : 2U;
  const auto text_view = [&](std::uint32_t member) -> std::uint32_t {
    return images == 1 ? 0U : view_base + member;
  };
  const auto latent_view = [&](std::uint32_t member) -> std::uint32_t {
    return images == 1 ? 1U : view_base + images + member;
  };
  for (std::size_t i = 0; i < stage_count; ++i) {
    const auto role = held->roles[i];
    ImageStage stage;
    stage.graph = held->graphs[i];
    stage.compiler_memo_bytes = held->compiler_memo_bytes[i];
    auto numerical = AdmittedImageNumerics(
        model->family->spec, *source->composition, stage.graph->graph(), *planned[i].mapping, role,
        model->backend->device(), model->backend->Backend().ConstructionFunding());
    if (!numerical) return Error(numerical.error());
    stage.numerical = std::move(*numerical);
    stage.weights = role;
    if (i != role) stage.pipeline_stage = role;
    stage.addresses.weight = [held, i, role](const ir::WeightRef& ref, format::PartRole part) {
      const auto at = held->resources[i].find(WeightPartKey{ref, part});
      if (at == held->resources[i].end()) return std::uint64_t{0};
      return ref.expert_array ? held->model->weights[role]->array_address(at->second)
                              : held->model->weights[role]->resource_address(at->second);
    };
    stage.addresses.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    std::size_t per_owner = 0;
    if (role == 0) {
      const auto& members = batch.groups[i].members;
      per_owner = 3;
      for (unsigned int member : members) {
        stage.inputs.insert(stage.inputs.end(), {{}, {}, {}});
        stage.outputs.emplace_back(text_view(member));
      }
    }
    if (role == 1) {
      if (is_ideogram4) {
        stage.observation = 0;
        stage.outputs = {2};
        per_owner = 5;
        stage.inputs = {0, 1, {}, {}, {}};
        stage.invariant = {0, 3, 4};
      } else {
        stage.observation = 1;
        stage.outputs = {{}, 1};
        if (has_joint_mask) {
          per_owner = 6;
          stage.inputs = {0, 1, {}, {}, {}, {}};
          stage.invariant = {0, 3, 4};
        } else {
          per_owner = 5;
          stage.inputs = {0, 1, {}, {}, {}};
          stage.invariant = {0, 3};
        }
      }
    }
    if (is_ideogram4 && role == 2) {
      stage.observation = 0;
      stage.outputs = {1};
      per_owner = 7;
      stage.inputs = {2, 1, {}, {}, {}, {}, {}};
      stage.invariant = {3, 4};
    }
    if (role == vae_role) {
      per_owner = has_vae_affine ? 2 : 1;
      for (std::uint32_t n = 0; n < images; ++n) {
        stage.inputs.emplace_back(latent_view(n));
        if (has_vae_affine) stage.inputs.emplace_back(std::nullopt);
        stage.outputs.emplace_back(std::nullopt);
      }
      // A batch's decoder: each member's image, observed in order.
      stage.observe_all = images > 1;
    }
    for (std::size_t slot = 0; slot < per_owner; ++slot) {
      const auto count = std::ranges::count_if(model->family->mapping->host_inputs,
                                               [&](const spec::ImageHostInput& input) {
                                                 return input.stage == role && input.slot == slot;
                                               });
      if (count != (stage.inputs[slot] ? 0 : 1))
        return Error("image mapping host inputs differ from actual typed graph ports");
    }
    for (const auto& input : model->family->mapping->host_inputs)
      if (input.stage == role && input.slot >= per_owner)
        return Error("image mapping host input names no typed graph port");
    if (stage.numerical) identity.Update(std::as_bytes(std::span(stage.numerical->digest())));
    out.stages.push_back(std::move(stage));
  }
  out.identity = identity.Finish();
  return out;
}

std::expected<ImageGeometry, std::string> ComponentImageGenerationGeometry(
    const std::shared_ptr<ImageGenerationSource>& source, ImageGenerationRequest&& request_source,
    const ModelSettings& settings,
    const std::shared_ptr<en::ExecutionMetadataAllowance>& construction) {
  std::vector<ImageGenerationRequest> one;
  one.push_back(std::move(request_source));
  return ComponentImageGenerationGeometry(source, std::move(one), settings, construction);
}

EngineImageBuild ComponentImageGenerationBuild(
    en::PagedNode& node, int owner, std::shared_ptr<ImageGenerationSource> source,
    std::shared_ptr<en::ExecutionMetadataAllowance> construction,
    std::shared_ptr<const planner::OwnedDeviceFacts> tuning) {
  return [&node, owner, source = std::move(source), construction = std::move(construction),
          tuning = std::move(tuning)](
             const ModelSettings& settings) -> std::expected<EngineImageParts, std::string> {
    if (!source || !source->composition || !source->keep || !construction || owner < 0)
      return Error("image generation requires the complete paid source envelope");
    for (const auto& weights : source->weights)
      if (!weights || !weights->opened()) return Error("image source artifact is not open");
    if (!source->family) {
      std::vector<const artifact::Artifact*> opened(source->weights.size());
      for (std::size_t i = 0; i < opened.size(); ++i) opened[i] = &source->weights[i]->artifact();
      auto family = ReadImageFamily(*source->composition, opened);
      if (!family) return Error(family.error());
      source->family = std::move(*family);
    }
    const auto& family = *source->family;
    const auto& p = family.profile;
    const std::size_t comp_count = family.mapping->components.size();
    if (source->composition->architecture() != family.mapping->architecture ||
        source->weights.size() != comp_count ||
        (comp_count != 3 && comp_count != 4 && comp_count != 5))
      return Error("image generation requires the complete paid source envelope");
    if (family.mapping->architecture == "LTX25Pipeline") {
      auto request = Ltx25GeometryOf(*source, settings);
      if (!request) return Error(request.error());
    } else {
      auto request = RequestOf(*source, settings, p);
      if (!request) return Error(request.error());
    }
    for (auto id : source->prompt)
      if (id < 0 || std::cmp_greater_equal(id, p.text.vocab))
        return Error("image text input ID lies outside the actual source vocabulary");
    const auto owner_bytes = SourceOwnerBytes(p);
    if (!ChargeExecutionMetadata(construction, owner_bytes, source->construction_node,
                                 source->construction_cap))
      return Error("image source mapping is not prepaid");
    auto held = std::make_shared<ImageGenerationModel>();
    held->paid.allowance = construction;
    held->paid.bytes = owner_bytes;
    held->paid.node = source->construction_node;
    held->paid.cap = source->construction_cap;
    held->source = source;
    held->family = source->family;
    held->source_tensors.resize(comp_count);
    held->stored_specs.resize(comp_count);
    held->tables.resize(comp_count);
    held->resource_ids.resize(comp_count);
    held->weights.resize(comp_count, nullptr);
    held->compiler_limits.resize(comp_count, 0);
    auto policy = planner::ParsePolicy(family.mapping->serving->serving_rule->text);
    if (!policy) return Error(std::format("the image planning policy: {}", policy.error()));
    held->policy = std::move(*policy);
    const bool legacy_text = spec::ImportOf(family.mapping->components[0]).recipe == nullptr;
    if (legacy_text) {
      const auto base_tensors = TextEncoderTensors(p.text, family.mapping->names.text);
      const auto& text_art = source->weights[0]->artifact();
      held->source_tensors[0].reserve(base_tensors.size() * 2);
      for (const auto& t : base_tensors) {
        const artifact::Resource* codes = nullptr;
        for (const auto& r : text_art.resources()) {
          if (std::ranges::find(r.roles, t.name) != r.roles.end()) {
            codes = &r;
            break;
          }
        }
        if (codes != nullptr && codes->part == format::PartRole::kCodes &&
            t.name.ends_with(".weight")) {
          md::ImageTensor code_entry = t;
          code_entry.part = format::PartRole::kCodes;
          held->source_tensors[0].push_back(std::move(code_entry));
          held->text_split_parts[t.name].emplace_back(t.name, format::PartRole::kCodes);
          const std::string_view stem(t.name.data(), t.name.size() - 7);
          for (const auto& [suf, prole] :
               std::array<std::pair<std::string_view, format::PartRole>, 3>{
                   {{".weight_scale", format::PartRole::kBlockScales},
                    {".weight_scale_inv", format::PartRole::kBlockScales},
                    {".weight_scale_2", format::PartRole::kTensorScale}}}) {
            const std::string cand = std::string(stem) + std::string(suf);
            const bool found = std::ranges::any_of(text_art.resources(), [&](const auto& r) {
              return r.part == prole && std::ranges::find(r.roles, cand) != r.roles.end();
            });
            if (found) {
              md::ImageTensor part_entry = t;
              part_entry.name = cand;
              part_entry.part = prole;
              held->source_tensors[0].push_back(std::move(part_entry));
              held->text_split_parts[t.name].emplace_back(cand, prole);
            }
          }
        } else {
          held->source_tensors[0].push_back(t);
        }
      }
    }
    const auto& source_tensors = held->source_tensors;

    for (std::size_t i = 0; i < comp_count; ++i) {
      const auto& rule = family.mapping->components[i];
      const auto* component = source->composition->Find(rule.role);
      const auto& artifact = source->weights[i]->artifact();
      if (!component || component->artifact != artifact.id() ||
          !std::ranges::contains(rule.architectures, component->architecture))
        return Error("image composition/source artifact identity differs");
      if (!legacy_text || i != 0) {
        // The artifact's actual JSON/object inventory pays parsing, retained
        // topology and separately each request copy, including scalar binding
        // strings. Profile block counts cannot bound an arbitrary stored DAG.
        auto bytes = StoredBindingBytes(artifact);
        if (!bytes) return Error(bytes.error());
        if (!held->paid.Add(*bytes)) return Error("stored image topology is not prepaid");
        if (__builtin_add_overflow(held->stored_spec_bytes, *bytes, &held->stored_spec_bytes))
          return Error("stored image topology allowance overflows");
        auto stored = spec::StoredSpec(artifact);
        if (!stored) return Error(stored.error());
        auto source_inventory = spec::SourceOf(artifact);
        if (!source_inventory) return Error(source_inventory.error());
        if (auto checked = co::ValidateSpec(*stored, source_inventory->tensors); !checked)
          return Error(checked.error());
        if (stored->pipeline != spec::PipelineKind::kImage || stored->stages.size() != 1 ||
            stored->stages[0].role != rule.stage_role)
          return Error("stored image topology differs from its composition role");
        held->stored_specs[i] = std::move(*stored);
        auto tensors = StoredImageTensors(held->stored_specs[i], *source_inventory);
        if (!tensors) return Error(tensors.error());
        held->source_tensors[i] = std::move(*tensors);
      }
      auto bindings = md::BindImageComponent(source_tensors[i], component->architecture, artifact);
      if (!bindings) return Error(bindings.error());
      held->resource_ids[i] = std::move(*bindings);
      auto tensors = Table(source_tensors[i], artifact);
      if (!tensors) return Error(tensors.error());
      held->tables[i] = std::move(*tensors);
      held->weights[i] = source->weights[i].get();
    }
    // Optional edit weights: Qwen3-VL vision tower in text_encoder (0) and VAE
    // encoder in vae (2). Present whenever the pipeline was imported with them.
    if (legacy_text && comp_count == 3) {
      const auto& text_art = source->weights[0]->artifact();
      const bool has_vis = std::ranges::any_of(text_art.resources(), [](const auto& r) {
        return std::ranges::contains(r.roles,
                                     std::string_view("model.visual.patch_embed.proj.weight"));
      });
      if (has_vis) {
        held->vision_profile = md::ImageVisionTowerProfile{};
        held->vision_source_tensors = md::VisionTowerTensors(held->vision_profile);
        auto vb = md::BindImageComponent(held->vision_source_tensors, text_art.model().architecture,
                                         text_art);
        auto vt = vb ? Table(held->vision_source_tensors, text_art) : std::unexpected(vb.error());
        if (vb && vt) {
          held->vision_resource_ids = std::move(*vb);
          held->vision_table = std::move(*vt);
          held->has_vision_tower = true;
        }
      }
      const auto& vae_art = source->weights[2]->artifact();
      const bool has_enc = std::ranges::any_of(vae_art.resources(), [](const auto& r) {
        return std::ranges::contains(r.roles, std::string_view("encoder.conv_in.weight"));
      });
      if (has_enc) {
        held->vae_enc_profile = md::ImageVaeEncoderProfile{};
        held->vae_enc_profile.z_dim = p.vae.z_dim;
        held->vae_enc_profile.dim_mult = p.vae.dim_mult;
        held->vae_enc_profile.res_blocks = p.vae.res_blocks;
        held->vae_enc_source_tensors = md::VaeEncoderTensors(held->vae_enc_profile);
        auto eb = md::BindImageComponent(held->vae_enc_source_tensors, vae_art.model().architecture,
                                         vae_art);
        auto et = eb ? Table(held->vae_enc_source_tensors, vae_art) : std::unexpected(eb.error());
        if (eb && et) {
          held->vae_enc_resource_ids = std::move(*eb);
          held->vae_enc_table = std::move(*et);
          held->has_vae_encoder = true;
        }
      }
    }
    std::vector<en::LayerSlabs> component_slabs;
    component_slabs.reserve(comp_count);
    held->role_expert_pitches.resize(comp_count);
    for (std::size_t i = 0; i < comp_count; ++i) {
      auto slabs = en::ExpertSlabsOf(source->weights[i]->artifact(), 16);
      if (!slabs) return Error(slabs.error());
      held->role_expert_pitches[i] = slabs->pitch;
      component_slabs.push_back(std::move(*slabs));
    }
    ImageGenerationModel* raw = held.get();
    kernels::DeviceBackendOptions backend_options{
        .lower = {.expert_stride = [raw](const ir::WeightRef& ref) -> std::uint64_t {
          const auto at = raw->expert_pitch.find(ref);
          return at == raw->expert_pitch.end() ? 0 : at->second;
        }}};
    auto backend = engine::CreateDeviceBackend(node, static_cast<std::uint32_t>(owner),
                                               std::move(backend_options));
    if (!backend) return Error(backend.error());
    held->backend = std::move(*backend);
    // Without measured tuning, the backend pins its own image attention
    // where this device's evidence qualifies it.
    kernels::DeclaredDefaults defaults;
    if (!tuning && HasImageAttentionEvidence(held->backend->device(), p.denoiser.head_dim))
      defaults.image_attention_head_dim = p.denoiser.head_dim;
    const auto tuples = tuning ? std::span<const execution::TunedShape>(tuning->facts().tuned)
                               : std::span<const execution::TunedShape>{};
    auto declared = held->backend->Declare(
        tuples,
        [construction, source](std::uint64_t bytes) {
          return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                         source->construction_cap);
        },
        [construction](std::uint64_t bytes) { construction->Release(bytes); }, defaults);
    if (!declared) return Error(declared.error());
    auto funded = held->backend->FundConstruction(
        [construction, source](std::uint64_t bytes) {
          return ChargeExecutionMetadata(construction, bytes, source->construction_node,
                                         source->construction_cap);
        },
        [construction](std::uint64_t bytes) { construction->Release(bytes); });
    if (!funded) return Error(funded.error());
    source->prepared = held;
    auto geometry_parts =
        ComponentImageGenerationGeometry(source,
                                         {.prompt = std::move(source->prompt),
                                          .drop = source->drop,
                                          .valid_prompt_rows = source->valid_prompt_rows,
                                          .width = source->width,
                                          .height = source->height,
                                          .num_frames = source->num_frames,
                                          .fps = source->fps,
                                          .noise = std::move(source->noise),
                                          .keep = source->keep,
                                          .output = source->output},
                                         settings, construction);
    if (!geometry_parts) return Error(geometry_parts.error());
    EngineImageParts out;
    out.supports_edits = held->has_vision_tower && held->has_vae_encoder;
    out.supports_mixed_prompt_batch =
        HasJointMask(*family.mapping) || family.profile.text.max_sequence_length > 0 ||
        family.mapping->architecture == "MingImagePipeline";
    out.uses_preset_guidance = family.mapping->architecture == "Ideogram4Pipeline" ||
                               family.mapping->architecture == "LTX25Pipeline";
    out.is_video = family.mapping->video;
    out.policy = held->policy;
    out.keep = held;
    out.construction = construction;
    out.architecture = family.mapping->architecture;
    out.backend = std::make_shared<kernels::StepBackend>(held->backend->Backend());
    out.geometry_keep = geometry_parts->keep;
    out.identity = geometry_parts->identity;
    out.request = std::move(geometry_parts->request);
    out.stages = std::move(geometry_parts->stages);
    for (std::size_t i = 0; i < comp_count; ++i) {
      out.weights.push_back({.weights = std::move(source->weights[i]),
                             .places = std::move(component_slabs[i].places),
                             .slabs = std::move(component_slabs[i].slabs)});
    }
    out.kernel_memory = engine::BackendKernelMemory(*held->backend, "image shared");
    out.prepare = [held](std::span<const std::uint64_t> bases) -> Status {
      if (auto b = held->backend->BindWorkspaces(bases); !b) return Error(b.error());
      return {};
    };
    // The launch spans the pool's virtual capacity because one launch
    // serves every geometry the model takes (a growth needs no new launch,
    // and the program lifecycle binds one per model). What a step draws is
    // bounded per operation by its planned scratch, within the stage's
    // measured envelope, which EngineImage checks at bind against its
    // geometry's pool prefix: no draw passes the prefix the image's closures
    // name. It never runs concurrent lanes: their pools would come from the
    // end of that virtual capacity, past anything the image's closures name
    // (component_build.cc configures lanes for LLM recipes only, from each
    // model's own prefix).
    out.launch = [&node,
                  held]() -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
      return held->backend->Launch(
          {.base = node.pool().base, .size = base::Bytes(node.pool().capacity_bytes)},
          /*allow_lanes=*/false);
    };
    out.retire = [held] { held->backend->ReleaseWorkspaces(); };
    return out;
  };
}
namespace {
struct InstalledImageOwner {
  Paid paid;
  std::shared_ptr<const ImageFamily> family;
  chat::ImagePromptRenderer render = nullptr;           // its mapping's prompt renderer
  chat::ImageEditPromptRenderer edit_render = nullptr;  // edit prompt renderer
  std::optional<std::int32_t> image_pad_id;             // <|image_pad|> token ID
  std::filesystem::path noise;
  ModelSettings settings;
  std::optional<tokenizer::Tokenizer> tokenizer;
};
struct ImageInputOwner {
  Paid paid;
};
std::expected<ImageGenerationRequest, std::string> ReadImageInput(
    const std::shared_ptr<InstalledImageOwner>& owner, const ImageInput& input,
    ModelSettings& settings) {
  const auto& profile = owner->family->profile;
  settings = owner->settings;
  const bool is_video = owner->family->mapping->video;
  if (is_video) {
    constexpr auto kLtx25Steps = static_cast<std::uint32_t>(md::kLtx25DistilledSigmas.size());
    if (input.steps != 0 && input.steps != kLtx25Steps) {
      return Error(std::format(
          "LTX-2.5 distilled video pipeline only supports {} inference steps (got {})", kLtx25Steps,
          input.steps));
    }
    settings.image_steps.value = kLtx25Steps;
  } else if (input.steps) {
    settings.image_steps.value = input.steps;
  }
  if ((input.width == 0) != (input.height == 0))
    return Error("image request needs both dimensions or neither");
  const auto width = input.width ? input.width : settings.image_size.value;
  const auto height = input.height ? input.height : settings.image_size.value;
  const std::uint32_t num_frames = (is_video && input.num_frames != 0) ? input.num_frames : 1U;
  const std::uint32_t fps = (is_video && input.fps != 0) ? input.fps : 24U;
  if (!width || !height || width % profile.vae.spatial_factor ||
      height % profile.vae.spatial_factor || !settings.image_steps.value)
    return Error("image dimensions or schedule do not match the source geometry");
  if (is_video && (num_frames == 0 || (num_frames - 1U) % 8U != 0))
    return Error("video num_frames must satisfy (num_frames - 1) % 8 == 0");
  const auto channels = is_video ? profile.vae.z_dim : profile.vae.PackedChannels();
  const auto lat_t = is_video ? (((num_frames - 1U) / 8U) + 1U) : 1U;
  const auto rows = std::uint64_t{lat_t} * (width / profile.vae.spatial_factor) *
                    (height / profile.vae.spatial_factor);
  if (rows > UINT32_MAX || rows > std::uint64_t{PTRDIFF_MAX} / (std::uint64_t{4} * channels))
    return Error("image noise extent overflows its representation");
  const auto elements = rows * channels;
  std::span<const std::byte> noise_buffer;
  if (input.noise_buffer) {
    if (!input.noise.empty()) return Error("image request names both a noise buffer and a file");
    auto checked = CheckedImageNoise(*input.noise_buffer, elements);
    if (!checked) return Error(checked.error());
    noise_buffer = *checked;
  }
  if (input.prompt.size() > (UINT64_MAX - 65536) / 16)
    return Error("image prompt working bound overflows");
  const bool is_video_i2v = is_video && !input.reference_images.empty();
  const bool is_edit = !is_video && !input.reference_images.empty();
  if (is_video_i2v && input.reference_images.size() != 1U)
    return Error("video image-to-video supports exactly one reference image");
  if (is_edit && (input.reference_images.size() > 10 || owner->edit_render == nullptr ||
                  !owner->image_pad_id.has_value()))
    return Error("image editing is not supported by this image pipeline");
  const auto rendered_bound =
      is_edit ? chat::ImageEditPromptBytesBound(input.prompt.size(), input.reference_images.size())
              : chat::ImagePromptBytesBound(input.prompt.size());
  if (rendered_bound > SIZE_MAX) return Error("image rendering bound overflows");
  if (!owner->tokenizer) return Error("image pipeline lacks a tokenizer");
  const auto& tokenizer = *owner->tokenizer;
  const auto token_bound = tokenizer.OutputTokensBound(static_cast<std::size_t>(rendered_bound));
  const auto work = tokenizer.WorkingBytes(static_cast<std::size_t>(rendered_bound));
  // Fund rendering, its complete tokenization and the marked-span token
  // indexes before the renderer or encoder allocates any of them.
  std::uint64_t initial = (16 * input.prompt.size()) + 65536;
  for (const auto& [count, unit] :
       {std::pair{work, std::uint64_t{1}},
        std::pair{token_bound, std::uint64_t{2} * sizeof(tokenizer::TokenId)},
        std::pair{rendered_bound, std::uint64_t{2} * sizeof(std::size_t)}}) {
    std::uint64_t term = 0;
    if (__builtin_mul_overflow(count, unit, &term) ||
        __builtin_add_overflow(initial, term, &initial))
      return Error("image tokenization working bound overflows");
  }
  for (const auto term : {8 * elements, std::uint64_t{input.output.native().size()},
                          std::uint64_t{input.noise.native().size()}}) {
    std::uint64_t doubled = 0;
    if (__builtin_mul_overflow(term, std::uint64_t{2}, &doubled) ||
        __builtin_add_overflow(initial, doubled, &initial))
      return Error("image input working bound overflows");
  }
  if (!ChargeExecutionMetadata(owner->paid.allowance, initial, owner->paid.node, owner->paid.cap))
    return Error("image input construction exceeds available memory");
  auto keep = std::make_shared<ImageInputOwner>();
  keep->paid.allowance = owner->paid.allowance;
  keep->paid.node = owner->paid.node;
  keep->paid.cap = owner->paid.cap;
  keep->paid.bytes = initial;
  auto rendered = is_edit ? owner->edit_render(input.prompt, input.reference_images.size())
                          : owner->render(input.prompt);
  if (!rendered) return Error(rendered.error().ToString());
  if (rendered->rendered.text.size() > rendered_bound)
    return Error("image renderer exceeded its paid framing bound");
  ImageGenerationRequest request;
  request.keep = keep;
  request.width = width;
  request.height = height;
  request.num_frames = num_frames;
  request.fps = fps;
  request.output = input.output;
  std::vector<std::size_t> span_tokens;
  span_tokens.reserve(rendered->rendered.specials.size());
  if (auto encoded = tokenizer.EncodeMarked(rendered->rendered.text, rendered->rendered.specials,
                                            {.special = tokenizer::SpecialTokens::kUserDefinedOnly,
                                             .add_bos_eos = false,
                                             .max_bytes = static_cast<std::size_t>(rendered_bound),
                                             .max_tokens = static_cast<std::size_t>(token_bound)},
                                            request.prompt, &span_tokens);
      !encoded)
    return Error(encoded.error().ToString());
  if (rendered->rendered.specials.empty() && rendered->drop_span == 0) {
    request.drop = 0;
  } else {
    if (rendered->drop_span >= span_tokens.size())
      return Error("image dropped prefix span is absent");
    const auto drop = span_tokens[rendered->drop_span];
    if (drop > UINT32_MAX) return Error("image dropped prefix is unrepresentable");
    request.drop = static_cast<std::uint32_t>(drop);
  }
  if (profile.text.max_sequence_length > 0 && !is_edit) {
    const auto max_len = static_cast<std::size_t>(profile.text.max_sequence_length);
    if (request.prompt.size() > max_len) request.prompt.resize(max_len);
    request.valid_prompt_rows = static_cast<std::uint32_t>(request.prompt.size());
    if (request.prompt.size() < max_len) {
      if (!keep->paid.Add(2 * (max_len - request.prompt.size()) * sizeof(std::int32_t)))
        return Error("image prompt padding exceeds available memory");
      request.prompt.resize(max_len, static_cast<std::int32_t>(profile.text.pad_token_id));
    }
  }

  if (is_video_i2v) {
    const chat::ImageDecodeBounds decode_bounds{.max_bytes = 32ULL * 1024 * 1024,
                                                .max_pixels = 4096ULL * 4096ULL,
                                                .max_decode_bytes = 128ULL * 1024 * 1024};
    const auto& img_bytes = input.reference_images.front();
    auto plan = chat::PlanImageDecode(img_bytes, decode_bounds);
    if (!plan) return Error("reference image header refused: " + plan.error());
    const std::uint64_t v_pixels = std::uint64_t{width} * height;
    std::uint64_t resize_peak = 0;
    std::uint64_t temp_peak = 0;
    std::uint64_t buf_bytes = 0;
    if (__builtin_mul_overflow(std::uint64_t{width}, std::uint64_t{plan->decoded_height},
                               &resize_peak) ||
        __builtin_mul_overflow(resize_peak, std::uint64_t{3}, &resize_peak) ||
        __builtin_add_overflow(resize_peak, v_pixels * 3ULL, &resize_peak) ||
        __builtin_add_overflow(resize_peak, 65536ULL, &resize_peak) ||
        __builtin_add_overflow(plan->peak_bytes, resize_peak, &temp_peak) ||
        __builtin_mul_overflow(v_pixels, 3ULL * sizeof(float), &buf_bytes) ||
        __builtin_add_overflow(buf_bytes, 4096ULL, &buf_bytes))
      return Error("reference image memory bound overflows");
    Paid temp_paid(keep->paid.allowance, 0, keep->paid.node, keep->paid.cap);
    if (!temp_paid.Add(temp_peak))
      return Error("reference image decode/resize exceeds available memory");
    if (!keep->paid.Add(buf_bytes))
      return Error("reference image buffer exceeds available memory");
    auto decoded = chat::DecodeImage(img_bytes, decode_bounds);
    if (!decoded) return Error("reference image decode failed: " + decoded.error());
    const chat::RgbImage* source_img = &*decoded;
    std::optional<chat::RgbImage> resized;
    if (decoded->width != width || decoded->height != height) {
      auto r = chat::ResizeImage(*decoded, width, height, chat::ResizeFilter::kBicubic);
      if (!r) return Error("reference image resize failed: " + r.error());
      resized = std::move(*r);
      source_img = &*resized;
    }
    ConditionImageInput cond;
    cond.width = width;
    cond.height = height;
    cond.vision_rgb.resize(v_pixels * 3ULL);
    for (std::uint64_t i = 0; i < v_pixels; ++i) {
      cond.vision_rgb[i] = (static_cast<float>(source_img->rgb[(i * 3) + 0]) / 127.5f) - 1.0f;
      cond.vision_rgb[v_pixels + i] =
          (static_cast<float>(source_img->rgb[(i * 3) + 1]) / 127.5f) - 1.0f;
      cond.vision_rgb[(2 * v_pixels) + i] =
          (static_cast<float>(source_img->rgb[(i * 3) + 2]) / 127.5f) - 1.0f;
    }
    request.condition_images.push_back(std::move(cond));
  }

  if (is_edit) {
    const std::uint64_t target_area = std::uint64_t{width} * height;
    const chat::ImageDecodeBounds decode_bounds{.max_bytes = 32ULL * 1024 * 1024,
                                                .max_pixels = 4096ULL * 4096ULL,
                                                .max_decode_bytes = 128ULL * 1024 * 1024};
    std::vector<ConditionImageInput> conds;
    conds.reserve(input.reference_images.size());
    std::uint64_t extra_tokens = 0;
    for (const auto& img_bytes : input.reference_images) {
      // Inspect header dimensions and peak decode memory before allocating (D-102).
      auto plan = chat::PlanImageDecode(img_bytes, decode_bounds);
      if (!plan) return Error("reference image header refused: " + plan.error());
      const auto [cw, ch] =
          md::CalculateQwenImageDimensions(target_area, plan->width, plan->height);
      const std::uint64_t c_pixels = std::uint64_t{cw} * ch;
      if (cw == 0 || ch == 0 || cw > 4096U || ch > 4096U || c_pixels > decode_bounds.max_pixels)
        return Error("reference image aspect ratio or resized dimensions exceed bounds");
      const std::uint32_t merged_tokens = (ch / 32U) * (cw / 32U);
      if (merged_tokens == 0) return Error("reference image merged tokens is zero");
      // Charge temporary decode + separable-resize peak before allocating, and
      // release it as soon as `decoded` and `resized` leave scope; charge the
      // retained condition buffers on `keep->paid` up front as well.
      std::uint64_t resize_peak = 0;
      std::uint64_t temp_peak = 0;
      std::uint64_t buf_bytes = 0;
      if (__builtin_mul_overflow(std::uint64_t{cw}, std::uint64_t{plan->decoded_height},
                                 &resize_peak) ||
          __builtin_mul_overflow(resize_peak, std::uint64_t{3}, &resize_peak) ||
          __builtin_add_overflow(resize_peak, c_pixels * 3ULL, &resize_peak) ||
          __builtin_add_overflow(resize_peak, 65536ULL, &resize_peak) ||
          __builtin_add_overflow(plan->peak_bytes, resize_peak, &temp_peak) ||
          __builtin_mul_overflow(c_pixels, 7ULL * sizeof(float), &buf_bytes) ||
          __builtin_add_overflow(buf_bytes, 4096ULL, &buf_bytes))
        return Error("reference image memory bound overflows");
      Paid temp_paid(keep->paid.allowance, 0, keep->paid.node, keep->paid.cap);
      if (!temp_paid.Add(temp_peak))
        return Error("reference image decode/resize exceeds available memory");
      if (!keep->paid.Add(buf_bytes))
        return Error("reference image buffer exceeds available memory");
      auto decoded = chat::DecodeImage(img_bytes, decode_bounds);
      if (!decoded) return Error("reference image decode failed: " + decoded.error());
      auto resized = chat::ResizeImage(*decoded, cw, ch, chat::ResizeFilter::kBicubic);
      if (!resized) return Error("reference image resize failed: " + resized.error());
      ConditionImageInput cond;
      cond.width = cw;
      cond.height = ch;
      cond.merged_tokens = merged_tokens;
      cond.vae_rgba.resize(c_pixels * 4ULL);
      cond.vision_rgb.resize(c_pixels * 3ULL);
      for (std::uint64_t i = 0; i < c_pixels; ++i) {
        const float r = (static_cast<float>(resized->rgb[(i * 3) + 0]) / 127.5f) - 1.0f;
        const float g = (static_cast<float>(resized->rgb[(i * 3) + 1]) / 127.5f) - 1.0f;
        const float b = (static_cast<float>(resized->rgb[(i * 3) + 2]) / 127.5f) - 1.0f;
        cond.vae_rgba[i] = r;
        cond.vae_rgba[c_pixels + i] = g;
        cond.vae_rgba[(2 * c_pixels) + i] = b;
        cond.vae_rgba[(3 * c_pixels) + i] = 1.0f;
        cond.vision_rgb[i] = r;
        cond.vision_rgb[c_pixels + i] = g;
        cond.vision_rgb[(2 * c_pixels) + i] = b;
      }
      extra_tokens += cond.merged_tokens;
      conds.push_back(std::move(cond));
    }
    if (!keep->paid.Add(extra_tokens * 2ULL * sizeof(std::int32_t)))
      return Error("image edit prompt expansion exceeds available memory");
    const std::int32_t pad_id = *owner->image_pad_id;
    std::vector<std::int32_t> expanded;
    expanded.reserve(request.prompt.size() + extra_tokens);
    std::size_t img_idx = 0;
    for (const std::int32_t tok : request.prompt) {
      if (tok == pad_id && img_idx < conds.size()) {
        conds[img_idx].text_slot_start = static_cast<std::uint32_t>(expanded.size());
        expanded.insert(expanded.end(), conds[img_idx].merged_tokens, pad_id);
        ++img_idx;
      } else {
        expanded.push_back(tok);
      }
    }
    if (img_idx != conds.size())
      return Error("image edit prompt placeholders did not match reference image count");
    request.prompt = std::move(expanded);
    request.condition_images = std::move(conds);
  }
  request.noise.resize(elements);
  if (input.noise_buffer) {
    std::memcpy(request.noise.data(), noise_buffer.data(), noise_buffer.size());
  } else if (!input.noise.empty() || (!owner->noise.empty() && !input.seed.has_value() &&
                                      width == owner->settings.image_size.value &&
                                      height == owner->settings.image_size.value)) {
    const auto& noise_path = input.noise.empty() ? owner->noise : input.noise;
    auto noise = platform::ReadSmallFile(noise_path, elements * sizeof(std::uint16_t));
    if (!noise || noise->size() != elements * sizeof(std::uint16_t))
      return Error("image noise file differs from the exact requested BF16 extent");
    std::memcpy(request.noise.data(), noise->data(), noise->size());
  } else {
    std::uint64_t seed_val = 0;
    if (input.seed.has_value()) {
      seed_val = *input.seed;
    } else {
      std::random_device rd;
      seed_val = (static_cast<std::uint64_t>(rd()) << 32U) ^ static_cast<std::uint64_t>(rd());
    }
    std::mt19937_64 rng(seed_val);
    std::size_t i = 0;
    const auto to_bf16 = [](float f) -> std::uint16_t {
      const auto u = std::bit_cast<std::uint32_t>(f);
      return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
    };
    while (i < elements) {
      const double u1 =
          std::max(1e-12, static_cast<double>(rng() >> 11U) * (1.0 / 9007199254740992.0));
      const double u2 = static_cast<double>(rng() >> 11U) * (1.0 / 9007199254740992.0);
      const double r = std::sqrt(-2.0 * std::log(u1));
      const double theta = 6.28318530717958647692 * u2;
      request.noise[i++] = to_bf16(static_cast<float>(r * std::cos(theta)));
      if (i < elements) {
        request.noise[i++] = to_bf16(static_cast<float>(r * std::sin(theta)));
      }
    }
  }
  return request;
}
std::expected<std::uint64_t, std::string> RetainedImageArtifactBytes(const artifact::Artifact& a) {
  // Documents bound retained names/string capacities. Index-derived records,
  // source placements and future registration descriptors each have distinct
  // inventory terms; no decoded weight payload belongs to this payment.
  std::uint64_t bytes = 8 * artifact::kMaxManifestBytes;
  for (const auto& file : a.files())
    if (!file.path.starts_with("data/")) {
      std::uint64_t term = 0;
      if (__builtin_mul_overflow(file.bytes.value(), std::uint64_t{8}, &term) ||
          __builtin_add_overflow(bytes, term, &bytes))
        return Error("image source metadata bound overflows");
    }
  for (const auto term : {4096ULL * a.resources().size(), 4096ULL * a.expert_arrays().size(),
                          1024ULL * a.chunk_sha256().size(), 4096ULL * a.groups().size(),
                          1024ULL * a.shards().size()})
    if (__builtin_add_overflow(bytes, term, &bytes))
      return Error("image source descriptor bound overflows");
  return bytes;
}
}  // namespace

EngineImageBuild ComponentImageServingBuild(en::PagedNode& node, std::filesystem::path store,
                                            std::string composition_id, int owner,
                                            std::string prompt, std::filesystem::path noise,
                                            std::uint64_t parser_loan, std::uint64_t cap) {
  return [&node, store = std::move(store), composition_id = std::move(composition_id), owner,
          prompt = std::move(prompt), noise = std::move(noise), parser_loan, cap,
          retained = std::shared_ptr<InstalledImageOwner>{},
          source = std::shared_ptr<ImageGenerationSource>{}](const ModelSettings& settings) mutable
             -> std::expected<EngineImageParts, std::string> {
    // These installed readers run under the Server's still-live parser loan;
    // retained allocations acquire their own payment before the loan retires.
    const auto required = StartupBootstrapBytes(1);
    if (!required || parser_loan < *required || !node.open_for_setup() || cap == 0 || source)
      return Error("ordinary image source requires its held startup parser loan and stopped node");
    auto allowance = serving_support::AdmitStartup(node, 65536, cap);
    if (!allowance) return Error(allowance.error());
    retained = std::make_shared<InstalledImageOwner>();
    retained->paid.allowance = *allowance;
    retained->paid.bytes = 65536;
    retained->paid.node = &node;
    retained->paid.cap = cap;
    retained->noise = noise;
    retained->settings = settings;
    source = std::make_shared<ImageGenerationSource>();
    source->keep = retained;
    source->construction_node = &node;
    source->construction_cap = cap;
    auto composition = artifact::OpenComposition(store / composition_id, composition_id);
    if (!composition) return Error(composition.error().ToString());
    const auto* mapping = spec::FindImageMapping(composition->architecture());
    if (mapping == nullptr || mapping->components.empty())
      return Error("installed composition has no qualified shared image mapping");
    if (!retained->paid.Add((2 * artifact::kMaxMetadataTotal) + (8 * artifact::kMaxManifestBytes)))
      return Error("retained image composition metadata is unpaid");
    source->composition = std::make_shared<const artifact::Composition>(std::move(*composition));
    source->weights.resize(mapping->components.size());
    for (std::size_t i = 0; i < mapping->components.size(); ++i) {
      const auto* component = source->composition->Find(mapping->components[i].role);
      if (!component) return Error("image composition is missing a required component");
      auto weights = std::make_unique<en::PagedWeights>();
      artifact::OpenOptions options;
      options.expected_id = component->artifact;
      if (auto opened = weights->Open(store / component->artifact, options); !opened)
        return Error(opened.error());
      if (weights->artifact().model().architecture != component->architecture)
        return Error("image artifact architecture differs from its composition");
      auto bytes = RetainedImageArtifactBytes(weights->artifact());
      if (!bytes || !retained->paid.Add(*bytes))
        return Error(bytes ? "retained image source metadata is unpaid" : bytes.error());
      source->weights[i] = std::move(weights);
    }
    std::vector<const artifact::Artifact*> opened(mapping->components.size());
    for (std::size_t i = 0; i < opened.size(); ++i) opened[i] = &source->weights[i]->artifact();
    auto family = ReadImageFamily(*source->composition, opened);
    if (!family) return Error(family.error());
    source->family = *family;
    retained->family = std::move(*family);
    // The pipeline's prompt renderer, its mapping's (by name).
    retained->render = chat::FindImagePromptRenderer(mapping->prompt);
    retained->edit_render = chat::FindImageEditPromptRenderer(mapping->prompt);
    if (retained->render == nullptr)
      return Error("image pipeline has no prompt renderer of its mapping's name");
    const auto tokenizer_file = source->composition->format_version() >= 2
                                    ? std::string(mapping->tokenizer)
                                    : std::filesystem::path(mapping->tokenizer).filename().string();
    const auto json = source->composition->Metadata(tokenizer_file);
    if (!json) return Error("image composition has no native tokenizer metadata");
    const auto parsing = base::json::ParseWorkingBytes(*json);
    const auto expanded = (32 * std::uint64_t{json->size()}) + parsing;
    if (expanded > parser_loan) return Error("image tokenizer exceeds the held parser loan");
    auto spec = tokenizer::ReadHfTokenizer(*json);
    if (!spec) return Error(spec.error().ToString());
    auto tokenizer_bytes = tokenizer::Tokenizer::ConstructionBytes(*spec);
    if (!tokenizer_bytes || !retained->paid.Add(*tokenizer_bytes))
      return Error("image tokenizer construction is unpaid");
    auto tokenizer = tokenizer::Tokenizer::Create(std::move(*spec));
    if (!tokenizer) return Error(tokenizer.error().ToString());
    retained->tokenizer.emplace(std::move(*tokenizer));
    {
      std::vector<tokenizer::TokenId> pad_ids;
      const std::array<tokenizer::SpecialSpan, 1> pad_span{{{0, 13}}};
      if (auto enc = retained->tokenizer->EncodeMarked(
              "<|image_pad|>", pad_span,
              {.special = tokenizer::SpecialTokens::kUserDefinedOnly,
               .add_bos_eos = false,
               .max_bytes = 32,
               .max_tokens = 4},
              pad_ids, nullptr);
          enc && pad_ids.size() == 1) {
        retained->image_pad_id = static_cast<std::int32_t>(pad_ids[0]);
      }
    }
    ModelSettings request_settings;
    auto initial = ReadImageInput(retained, {.prompt = prompt}, request_settings);
    if (!initial) return Error(initial.error());
    static_cast<ImageGenerationRequest&>(*source) = std::move(*initial);
    // Retain the parsed model source independently of the consumable input.
    auto build = ComponentImageGenerationBuild(node, owner, source, *allowance);
    auto parts = build(request_settings);
    if (!parts) return Error(parts.error());
    parts->prepare_request = [retained, source, construction = *allowance](
                                 const ImageInput& input, const base::Sha256Digest& layout)
        -> std::expected<std::variant<ImageRequest, ImageGeometry>, std::string> {
      ModelSettings next_settings;
      auto request = ReadImageInput(retained, input, next_settings);
      if (!request) return Error(request.error());
      base::Sha256Digest next_layout{};
      if (retained->family->mapping->architecture == "LTX25Pipeline") {
        auto checked = Ltx25GeometryOf(*request, next_settings);
        if (!checked) return Error(checked.error());
        next_layout = Ltx25LayoutDigest(*checked);
      } else {
        auto checked = RequestOf(*request, next_settings, retained->family->profile);
        if (!checked) return Error(checked.error());
        next_layout = RequestLayoutDigest(*retained->family->mapping, *checked, request->drop,
                                          request->condition_images);
      }
      if (next_layout == layout) {
        auto content =
            ComponentImageGenerationRequest(retained->family, std::move(*request), next_settings,
                                            construction, retained->paid.node, retained->paid.cap);
        if (!content) return Error(content.error());
        return std::variant<ImageRequest, ImageGeometry>(std::move(*content));
      }
      auto geometry = ComponentImageGenerationGeometry(source, std::move(*request), next_settings,
                                                       construction);
      if (!geometry) return Error(geometry.error());
      return std::variant<ImageRequest, ImageGeometry>(std::move(*geometry));
    };
    if (mapping->architecture != "LTX25Pipeline") {
      parts->prepare_batch = [retained, source, construction = *allowance](
                                 std::span<const ImageInput> inputs,
                                 const base::Sha256Digest& layout)
          -> std::expected<std::variant<ImageRequest, ImageGeometry>, std::string> {
        std::vector<ImageGenerationRequest> requests;
        requests.reserve(inputs.size());
        ModelSettings batch_settings;
        for (const auto& input : inputs) {
          ModelSettings next_settings;
          auto request = ReadImageInput(retained, input, next_settings);
          if (!request) return Error(request.error());
          if (requests.empty()) batch_settings = next_settings;
          if (next_settings.image_steps.value != batch_settings.image_steps.value)
            return Error("an image batch's images differ in their step count");
          requests.push_back(std::move(*request));
        }
        const bool any_edit = std::ranges::any_of(
            requests, [](const ImageGenerationRequest& r) { return !r.condition_images.empty(); });
        base::Sha256Digest next_layout;
        if (retained->family->mapping->architecture == "MingImagePipeline") {
          auto checked = MingBatchOf(requests, batch_settings, retained->family->profile);
          if (!checked) return Error(checked.error());
          next_layout = MingLayoutDigest(*retained->family->mapping, *checked);
        } else if (any_edit) {
          auto geoms =
              ValidateEditBatchCompatibility(requests, batch_settings, retained->family->profile);
          if (!geoms) return Error(geoms.error());
          next_layout = EditBatchLayoutDigest(
              *retained->family->mapping, geoms->front(), requests.front().drop,
              requests.front().condition_images, static_cast<std::uint32_t>(requests.size()));
        } else {
          auto checked = BatchOf(requests, batch_settings, retained->family->profile,
                                 HasJointMask(*retained->family->mapping));
          if (!checked) return Error(checked.error());
          next_layout = BatchLayoutDigest(*retained->family->mapping, *checked);
        }
        if (next_layout == layout) {
          auto content = ComponentImageGenerationRequest(retained->family, std::move(requests),
                                                         batch_settings, construction,
                                                         retained->paid.node, retained->paid.cap);
          if (!content) return Error(content.error());
          return std::variant<ImageRequest, ImageGeometry>(std::move(*content));
        }
        auto geometry = ComponentImageGenerationGeometry(source, std::move(requests),
                                                         batch_settings, construction);
        if (!geometry) return Error(geometry.error());
        return std::variant<ImageRequest, ImageGeometry>(std::move(*geometry));
      };
    }
    return parts;
  };
}

}  // namespace llmp::runtime
