// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/engine_video.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "base/bytes.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/mp4_encode.h"
#include "components/spatial.h"
#include "components/step.h"
#include "engine/device_backend.h"
#include "engine/expert_slab.h"
#include "engine/paged_weights.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/infer.h"
#include "model/image_pipeline.h"
#include "model/minimax_h3.h"
#include "planner/policy.h"
#include "runtime/component_image_build.h"
#include "runtime/serving_support.h"
#include "spec/image_spatial.h"
#include "spec/stored.h"
#include "tokenizer/hf.h"
#include "tokenizer/tokenizer.h"

namespace llmp::runtime {
namespace {

namespace co = components;
namespace en = engine;
namespace md = model;

constexpr std::string_view kMiniMaxH3Arch = "MiniMaxH3ModularPipeline";

std::unexpected<std::string> Err(std::string message) {
  return std::unexpected(std::move(message));
}

std::unexpected<std::string> BadInput(std::string message) {
  return std::unexpected("400:" + std::move(message));
}

format::TensorFormat DenseF32(std::array<std::uint64_t, 4> dims) {
  return ir::Dense(format::Encoding::kF32, ir::ShapeOf({dims[0], dims[1], dims[2], dims[3]}));
}

format::TensorFormat DenseI32(std::array<std::uint64_t, 4> dims) {
  return ir::Dense(format::Encoding::kI32, ir::ShapeOf({dims[0], dims[1], dims[2], dims[3]}));
}

std::vector<std::byte> BytesOfFloats(std::span<const float> values) {
  std::vector<std::byte> out(values.size() * sizeof(float));
  if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

std::vector<std::byte> BytesOfInts(std::span<const std::int32_t> values) {
  std::vector<std::byte> out(values.size() * sizeof(std::int32_t));
  if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

base::Sha256Digest DigestOf(std::string_view tag, std::span<const std::uint64_t> nums) {
  base::Sha256 h;
  h.Update(std::as_bytes(std::span(tag.data(), tag.size())));
  h.Update(std::as_bytes(nums));
  return h.Finish();
}

std::expected<std::vector<md::ImageTensor>, std::string> StoredStageTensors(
    const spec::ModelSpec& model, const spec::Source& source) {
  if (model.pipeline != spec::PipelineKind::kImage || model.stages.empty())
    return Err("stored video component must have at least one stage");
  std::set<std::string> names;
  for (const auto& stage : model.stages) {
    if (stage.artifact != 0)
      return Err("stored video component stage must live on its own artifact");
    spec::EachComponent(stage, [&](const spec::ComponentRef& component, std::string_view) {
      for (const auto& binding : component.weights) names.insert(binding.tensor);
    });
  }
  std::vector<md::ImageTensor> tensors;
  tensors.reserve(names.size());
  for (const auto& name : names) {
    const auto found = std::ranges::find_if(source.tensors, [&](const spec::SourceTensor& t) {
      return t.name == name && t.part == format::PartRole::kData;
    });
    if (found == source.tensors.end() || found->format.shape.rank == 0 ||
        found->format.shape.rank > 4)
      return Err(std::format("stored video role {} has no supported source tensor", name));
    std::vector<std::uint64_t> shape;
    shape.reserve(found->format.shape.rank);
    for (std::size_t d = 0; d < found->format.shape.rank; ++d)
      shape.push_back(found->format.shape.ne[found->format.shape.rank - 1 - d]);
    tensors.push_back({.name = name,
                       .dtype = format::Info(found->format.encoding).name,
                       .shape = std::move(shape),
                       .part = found->part});
  }
  return tensors;
}

std::expected<std::vector<co::BoundTensor>, std::string> BuildTensorTable(
    std::span<const md::ImageTensor> tensors, const artifact::Artifact& artifact) {
  std::vector<co::BoundTensor> table;
  table.reserve(tensors.size());
  for (const auto& t : tensors) {
    const auto found = std::ranges::find_if(artifact.resources(), [&](const auto& r) {
      return r.format && r.part == format::PartRole::kData &&
             std::ranges::contains(r.roles, std::string_view(t.name));
    });
    if (found == artifact.resources().end())
      return Err(std::format("video artifact lacks tensor {}", t.name));
    const auto& fmt = found->format;
    if (!fmt.has_value()) return Err(std::format("video artifact lacks tensor {}", t.name));
    table.push_back({.name = t.name, .format = *fmt});
  }
  return table;
}

std::vector<float> CausalMaskF32(std::uint32_t rows) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> mask(std::size_t{rows} * rows, 0.0f);
  for (std::uint32_t q = 0; q < rows; ++q) {
    for (std::uint32_t k = q + 1; k < rows; ++k) {
      mask[k + (std::size_t{rows} * q)] = neg_inf;
    }
  }
  return mask;
}

std::vector<float> RandomNormal(std::size_t count, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(count);
  for (float& v : out) v = dist(rng);
  return out;
}

// Stitches a 2D grid of spatial tiles `[3, F, tile_h, tile_w]` using diffusers'
// exact AutoencoderKLMiniMaxH3::_stitch_tiles linear cross-fade order.
std::vector<float> StitchSpatialTiles(const std::vector<std::vector<std::vector<float>>>& tiles,
                                      std::uint32_t channels, std::uint32_t frames,
                                      const md::MiniMaxH3TilePlan& y_plan,
                                      const md::MiniMaxH3TilePlan& x_plan, std::uint32_t full_h,
                                      std::uint32_t full_w) {
  const std::size_t n_rows = y_plan.starts.size();
  const std::size_t n_cols = x_plan.starts.size();
  std::vector<float> out(std::size_t{channels} * frames * full_h * full_w, 0.0f);

  std::uint32_t dst_y = 0;
  for (std::size_t i = 0; i < n_rows; ++i) {
    const std::uint32_t th = y_plan.lengths[i];
    const std::uint32_t keep_h = (i + 1 < n_rows) ? (th - y_plan.overlaps[i]) : th;
    std::uint32_t dst_x = 0;
    for (std::size_t j = 0; j < n_cols; ++j) {
      const std::uint32_t tw = x_plan.lengths[j];
      const std::uint32_t keep_w = (j + 1 < n_cols) ? (tw - x_plan.overlaps[j]) : tw;
      std::vector<float> cur = tiles[i][j];
      if (i > 0 && y_plan.overlaps[i - 1] > 0) {
        cur = md::MiniMaxH3BlendCTHW(tiles[i - 1][j], channels, frames, y_plan.lengths[i - 1], tw,
                                     cur, frames, th, tw, y_plan.overlaps[i - 1], /*dim=*/2);
      }
      if (j > 0 && x_plan.overlaps[j - 1] > 0) {
        cur = md::MiniMaxH3BlendCTHW(tiles[i][j - 1], channels, frames, th, x_plan.lengths[j - 1],
                                     cur, frames, th, tw, x_plan.overlaps[j - 1], /*dim=*/3);
      }
      for (std::uint32_t c = 0; c < channels; ++c) {
        for (std::uint32_t f = 0; f < frames; ++f) {
          for (std::uint32_t y = 0; y < keep_h; ++y) {
            const std::size_t src_off = ((((std::size_t{c} * frames) + f) * th) + y) * tw;
            const std::size_t dst_off =
                (((((std::size_t{c} * frames) + f) * full_h) + (dst_y + y)) * full_w) + dst_x;
            std::memcpy(out.data() + dst_off, cur.data() + src_off, keep_w * sizeof(float));
          }
        }
      }
      dst_x += keep_w;
    }
    dst_y += keep_h;
  }
  return out;
}

std::expected<void, std::string> AppendCthwChunkToRgb24(std::span<const float> chunk_cthw,
                                                        std::uint32_t chunk_frames,
                                                        std::uint32_t copy_frames,
                                                        std::uint32_t height, std::uint32_t width,
                                                        std::uint8_t* dst_rgb24) {
  constexpr std::array<float, 3> kImagenetMean{0.485f, 0.456f, 0.406f};
  constexpr std::array<float, 3> kImagenetStd{0.229f, 0.224f, 0.225f};
  const std::size_t hw = std::size_t{height} * width;
  const std::size_t src_plane = std::size_t{chunk_frames} * hw;
  for (std::uint32_t t = 0; t < copy_frames; ++t) {
    const std::size_t frame_pix_base = std::size_t{t} * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      const std::size_t pix = frame_pix_base + p;
      for (std::uint32_t ch = 0; ch < 3; ++ch) {
        const float v = (chunk_cthw[(ch * src_plane) + pix] * kImagenetStd[ch]) + kImagenetMean[ch];
        if (!std::isfinite(v)) {
          return std::unexpected("video VAE produced non-finite pixel values");
        }
        const float clamped = std::clamp(v, 0.0f, 1.0f);
        dst_rgb24[(pix * 3) + ch] = static_cast<std::uint8_t>(std::lround(clamped * 255.0f));
      }
    }
  }
  return {};
}

}  // namespace

struct StagedVideo::Impl {
  std::shared_ptr<const artifact::Composition> composition;
  std::shared_ptr<const ImageFamily> family;
  std::unique_ptr<tokenizer::Tokenizer> tokenizer;
  std::shared_ptr<en::ExecutionMetadataAllowance> construction;
  std::unique_ptr<kernels::DeviceBackend> backend;
  planner::Policy policy;
  std::array<spec::ModelSpec, 3> stored_specs;
  std::optional<spec::ModelSpec> vae_encoder_spec;
  std::array<std::vector<md::ImageTensor>, 3> source_tensors;
  std::array<std::vector<std::uint32_t>, 3> resource_ids;
  std::array<std::vector<co::BoundTensor>, 3> tables;
  std::array<const en::PagedWeights*, 3> weights{nullptr, nullptr, nullptr};
  std::uint64_t construction_cap = 0;
  en::PagedNode* node = nullptr;

  bool Charge(std::uint64_t bytes) const {
    return serving_support::ChargeExecutionMetadata(construction, bytes, node, construction_cap);
  }

  std::expected<en::StagedProgram, std::string> BuildProgram(
      std::uint16_t role, const spec::ModelSpec& spec_model,
      std::span<const co::SpatialOwner> owners, std::span<const co::SpatialInput> inputs,
      format::Encoding input_encoding, std::vector<std::optional<std::uint32_t>> port_inputs,
      std::vector<std::optional<std::uint32_t>> port_outputs,
      std::vector<std::uint32_t> invariant_inputs,
      std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>>& keep_res,
      std::shared_ptr<const co::SpatialGraph>& keep_graph) {
    const std::uint64_t memo_bytes = 64ULL << 20U;
    if (!Charge(memo_bytes)) return Err("video graph compiler allowance exhausted");
    VideoCompilerAllowanceLease memo_lease(construction, memo_bytes);
    ir::InferenceScope inference(memo_bytes);
    const std::array<std::span<const co::BoundTensor>, 1> tbl{tables[role]};
    auto graph =
        co::BuildSpatialStep(spec_model, tbl, owners,
                             {[this](std::uint64_t bytes) { return Charge(bytes); },
                              [this](std::uint64_t bytes) { construction->Release(bytes); }},
                             {.links = spec_model.stages[0].links,
                              .reference_buffers = false,
                              .input_encoding = input_encoding,
                              .exports = spec_model.stages[0].exports,
                              .inputs = inputs,
                              .sink_layouts = !planner::Disabled(policy, "layout_sinking"),
                              .stage = role});
    if (!graph) return Err(std::format("video stage {} graph build: {}", role, graph.error()));
    auto res_map = std::make_shared<std::map<ir::WeightRef, std::uint32_t>>();
    for (const auto& weight : graph->weights()) {
      if (weight.parts.size() != 1 || weight.parts[0].second != format::PartRole::kData)
        return Err("video graph source part contract differs");
      const auto found =
          std::ranges::find(source_tensors[role], weight.parts[0].first, &md::ImageTensor::name);
      if (found == source_tensors[role].end())
        return Err(
            std::format("video graph weight {} not found in artifact", weight.parts[0].first));
      const auto idx = static_cast<std::size_t>(found - source_tensors[role].begin());
      res_map->emplace(weight.ref, resource_ids[role][idx]);
    }
    keep_res = std::move(res_map);
    struct HeldGraph {
      co::SpatialGraph graph;
      VideoCompilerAllowanceLease memo;
    };
    auto held = std::make_shared<HeldGraph>(
        HeldGraph{.graph = std::move(*graph), .memo = std::move(memo_lease)});
    keep_graph = std::shared_ptr<const co::SpatialGraph>(held, &held->graph);
    const en::PagedWeights* pw = weights[role];
    kernels::Addresses addrs;
    addrs.weight = [pw, keep_res](const ir::WeightRef& ref, format::PartRole part) {
      const auto at = keep_res->find(ref);
      if (part != format::PartRole::kData || at == keep_res->end()) return std::uint64_t{0};
      return ref.expert_array ? pw->array_address(at->second) : pw->resource_address(at->second);
    };
    addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };
    return en::StagedProgram{
        .graph = keep_graph,
        .weights = role,
        .observation = 0,
        .compiler_memo_bytes = memo_bytes,
        .addresses = std::move(addrs),
        .inputs = std::move(port_inputs),
        .outputs = std::move(port_outputs),
        .invariant = std::move(invariant_inputs),
        .pipeline_stage = role,
    };
  }
};

StagedVideo::StagedVideo(en::PagedNode& node, const config::ModelEntry& entry,
                         const ModelSettings& settings, int index, std::filesystem::path store,
                         std::string composition_id, std::uint64_t startup_cap)
    : node_(node),
      index_(index),
      store_(std::move(store)),
      composition_id_(std::move(composition_id)),
      startup_cap_(startup_cap) {
  name_ = entry.name;
  settings_ = settings;
}

StagedVideo::~StagedVideo() {
  if (execution_) {
    if (auto r = execution_->Release(); !r && log_) {
      log_(std::format("video release failed: {}", r.error()));
    }
  }
}

en::PagedModel& StagedVideo::paged() { return *execution_; }

Status StagedVideo::Setup() {
  if (execution_ && execution_->has_state()) return {};
  auto impl = std::make_shared<Impl>();
  impl->node = &node_;
  impl->construction_cap = startup_cap_ > 0 ? startup_cap_ : (1024ULL << 20U);
  auto allowance = serving_support::AdmitStartup(node_, 65536, impl->construction_cap);
  if (!allowance) return Err(allowance.error());
  impl->construction = std::move(*allowance);

  auto comp = artifact::OpenComposition(store_ / composition_id_, composition_id_);
  if (!comp) return Err(std::format("open video composition: {}", comp.error().ToString()));
  impl->composition = std::make_shared<artifact::Composition>(std::move(*comp));

  std::vector<std::unique_ptr<en::PagedWeights>> opened_weights;
  std::vector<const artifact::Artifact*> opened_arts;
  opened_weights.reserve(3);
  opened_arts.reserve(3);
  constexpr std::array<std::string_view, 3> kRoles{"text_encoder", "transformer", "vae"};
  for (std::size_t i = 0; i < 3; ++i) {
    const auto* c = impl->composition->Find(kRoles[i]);
    if (c == nullptr) return Err(std::format("video composition lacks component {}", kRoles[i]));
    auto pw = std::make_unique<en::PagedWeights>();
    artifact::OpenOptions opts;
    opts.expected_id = c->artifact;
    if (auto opened = pw->Open(store_ / c->artifact, opts); !opened)
      return Err(std::format("open video component {}: {}", kRoles[i], opened.error()));
    opened_arts.push_back(&pw->artifact());
    opened_weights.push_back(std::move(pw));
  }

  auto family = ReadImageFamily(*impl->composition, opened_arts);
  if (!family) return Err(family.error());
  if ((*family)->mapping->architecture != kMiniMaxH3Arch)
    return Err(std::format("StagedVideo does not support architecture '{}'",
                           (*family)->mapping->architecture));
  impl->family = std::move(*family);

  const auto tok_file =
      impl->composition->format_version() >= 2
          ? std::string(impl->family->mapping->tokenizer)
          : std::filesystem::path(impl->family->mapping->tokenizer).filename().string();
  auto tok_bytes = impl->composition->Metadata(tok_file);
  if (!tok_bytes) return Err("video composition lacks tokenizer metadata");
  auto tok_spec = tokenizer::ReadHfTokenizer(*tok_bytes);
  if (!tok_spec) return Err(std::format("read video tokenizer: {}", tok_spec.error().ToString()));
  auto tok = tokenizer::Tokenizer::Create(*tok_spec);
  if (!tok) return Err(std::format("create video tokenizer: {}", tok.error().ToString()));
  impl->tokenizer = std::make_unique<tokenizer::Tokenizer>(std::move(*tok));

  auto policy = planner::ParsePolicy(impl->family->mapping->serving->serving_rule->text);
  if (!policy) return Err(std::format("video planning policy: {}", policy.error()));
  impl->policy = std::move(*policy);

  const auto& p = impl->family->profile;
  impl->source_tensors[0] = md::TextEncoderTensors(p.text, impl->family->mapping->names.text);
  for (std::size_t i = 0; i < 3; ++i) {
    const auto& art = opened_weights[i]->artifact();
    if (i > 0) {
      auto stored = spec::StoredSpec(art);
      if (!stored) return Err(stored.error());
      auto inv = spec::SourceOf(art);
      if (!inv) return Err(inv.error());
      if (auto ok = co::ValidateSpec(*stored, inv->tensors); !ok) return Err(ok.error());
      impl->stored_specs[i] = std::move(*stored);
      auto ts = StoredStageTensors(impl->stored_specs[i], *inv);
      if (!ts) return Err(ts.error());
      impl->source_tensors[i] = std::move(*ts);
      if (i == 2 && impl->stored_specs[i].stages.size() >= 2) {
        spec::ModelSpec enc_spec{.pipeline = spec::PipelineKind::kImage,
                                 .stages = {impl->stored_specs[i].stages[1]}};
        impl->vae_encoder_spec = std::move(enc_spec);
        impl->stored_specs[i].stages.resize(1);
      }
    }
    const auto* c = impl->composition->Find(kRoles[i]);
    auto bindings = md::BindImageComponent(impl->source_tensors[i], c->architecture, art);
    if (!bindings) return Err(bindings.error());
    impl->resource_ids[i] = std::move(*bindings);
    auto tbl = BuildTensorTable(impl->source_tensors[i], art);
    if (!tbl) return Err(tbl.error());
    impl->tables[i] = std::move(*tbl);
    impl->weights[i] = opened_weights[i].get();
  }

  std::vector<en::LayerSlabs> slabs;
  slabs.reserve(3);
  for (std::size_t i = 0; i < 3; ++i) {
    auto s = en::ExpertSlabsOf(opened_weights[i]->artifact(), 16);
    if (!s) return Err(s.error());
    if (std::ranges::any_of(s->variable_stride, [](bool v) { return v; })) {
      return Err("video component does not support heterogeneous variable-stride expert slabs");
    }
    slabs.push_back(std::move(*s));
  }

  auto backend = en::CreateDeviceBackend(node_, static_cast<std::uint32_t>(index_), {});
  if (!backend) return Err(backend.error());
  impl->backend = std::move(*backend);
  auto declared = impl->backend->Declare(
      {}, [impl](std::uint64_t bytes) { return impl->Charge(bytes); },
      [impl](std::uint64_t bytes) { impl->construction->Release(bytes); });
  if (!declared) return Err(declared.error());
  auto funded = impl->backend->FundConstruction(
      [impl](std::uint64_t bytes) { return impl->Charge(bytes); },
      [impl](std::uint64_t bytes) { impl->construction->Release(bytes); });
  if (!funded) return Err(funded.error());

  // Install a minimal 1-token text-encoder initial geometry so Setup/Register/Bind
  // stay lightweight until Generate() stages each component in turn.
  auto init_text_spec = spec::ImageTextSpec(p.text, 1, 0, impl->source_tensors[0]);
  if (!init_text_spec) return Err(init_text_spec.error());
  const std::array init_owners{co::SpatialOwner{0, {1, 1, 1, 1}}};
  const std::array init_inputs{
      co::SpatialInput{0, 0, {1, 1, 1, 1}, format::Encoding::kI32},
      co::SpatialInput{0, 1, {1, 1, 1, 1}},
  };
  struct InitKeep {
    std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
    std::shared_ptr<const co::SpatialGraph> graph;
  };
  auto init_keep = std::make_shared<InitKeep>();
  auto init_prog =
      impl->BuildProgram(0, init_text_spec->spec, init_owners, init_inputs, format::Encoding::kI32,
                         {std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{2}}, {std::nullopt}, {},
                         init_keep->res, init_keep->graph);
  if (!init_prog) return Err(init_prog.error());

  en::StagedRequest init_req;
  init_req.keep = init_keep;
  init_req.whole = true;
  init_req.identity = DigestOf("minimax_h3_init", std::array<std::uint64_t, 1>{1});
  init_req.layout = init_req.identity;
  const std::array<std::int32_t, 1> zero_i32{0};
  const std::array<float, 1> zero_f32{0.0f};
  init_req.ports = {
      en::StagedPort{.format = DenseI32({1, 1, 1, 1}), .initial = BytesOfInts(zero_i32)},
      en::StagedPort{.format = DenseI32({1, 1, 1, 1}), .initial = BytesOfInts(zero_i32)},
      en::StagedPort{.format = DenseF32({1, 1, 1, 1}), .initial = BytesOfFloats(zero_f32)},
  };
  init_req.sequence = {{.stage = 0, .iteration = 0}};

  en::StagedExecutionParts parts;
  parts.keep = impl;
  parts.architecture = std::string(kMiniMaxH3Arch);
  parts.log = log_;
  parts.construction = impl->construction;
  parts.geometry_keep = init_keep;
  parts.identity = init_req.identity;
  parts.policy = impl->policy;
  parts.backend = std::make_shared<kernels::StepBackend>(impl->backend->Backend());
  parts.stages.push_back(std::move(*init_prog));
  parts.request = std::move(init_req);
  for (std::size_t i = 0; i < 3; ++i) {
    parts.weights.push_back({.weights = std::move(opened_weights[i]),
                             .places = std::move(slabs[i].places),
                             .slabs = std::move(slabs[i].slabs)});
  }
  parts.kernel_memory = en::BackendKernelMemory(*impl->backend, "video shared");
  parts.prepare = [impl](std::span<const std::uint64_t> bases) -> Status {
    if (auto b = impl->backend->BindWorkspaces(bases); !b) return Err(b.error());
    return {};
  };
  parts.retire = [impl]() { impl->backend->ReleaseWorkspaces(); };
  parts.launch = [impl](providers::AddressRange pool)
      -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
    return impl->backend->Launch(pool, /*allow_lanes=*/false);
  };

  auto owner = en::StagedExecution::Create(node_, index_);
  if (!owner) return Err(owner.error());
  if (auto ok = (*owner)->Setup(std::move(parts)); !ok) return Err(ok.error());
  if (log_) (*owner)->SetLog(log_);
  if (plan_report_sink_) (*owner)->SetPlanReportSink(plan_report_sink_);
  execution_ = std::move(*owner);
  impl_ = std::move(impl);
  return {};
}

void StagedVideo::set_log(std::function<void(std::string_view)> log) {
  log_ = std::move(log);
  if (execution_) execution_->SetLog(log_);
}
Status StagedVideo::Register() { return execution_->Register(); }
Status StagedVideo::Bind() { return execution_->Bind(); }
std::uint64_t StagedVideo::activations_needed() const { return execution_->activations_needed(); }
std::uint64_t StagedVideo::pool_needed() const { return execution_->pool_needed(); }
std::uint64_t StagedVideo::host_input_bytes() const { return execution_->host_input_bytes(); }
std::uint64_t StagedVideo::startup_host_bytes() const { return execution_->startup_host_bytes(); }
std::uint64_t StagedVideo::plan_floor_bytes() const { return execution_->plan_floor_bytes(); }
std::uint64_t StagedVideo::host_plan_floor_bytes() const {
  return execution_->host_plan_floor_bytes();
}
std::uint64_t StagedVideo::device_plan_floor_bytes() const {
  return execution_->device_plan_floor_bytes();
}
std::string StagedVideo::plan_report() const { return execution_->plan_report(); }
void StagedVideo::set_plan_report_sink(kernels::PlanRecordSink sink) {
  plan_report_sink_ = std::move(sink);
  if (execution_) execution_->SetPlanReportSink(plan_report_sink_);
}
void StagedVideo::ReportPlans(const kernels::PlanRecordSink& sink) const {
  if (execution_) execution_->ReportPlans(sink);
}
void StagedVideo::ReclaimCandidates(std::uint32_t owner, bool running,
                                    std::vector<memory::ReclaimCandidate>& out) {
  if (execution_) execution_->ReclaimCandidates(owner, running, out);
}
std::uint64_t StagedVideo::Reclaim(memory::ReclaimKind kind, std::uint64_t id) {
  return execution_ ? execution_->Reclaim(kind, id) : 0;
}
std::vector<catalog::ExtentId> StagedVideo::weights() const { return execution_->weights(); }
std::vector<catalog::ExtentId> StagedVideo::state() const { return en::StagedExecution::state(); }
const catalog::Closure& StagedVideo::everything() const { return execution_->everything(); }
std::uint64_t StagedVideo::weight_read_bytes() const { return execution_->weight_read_bytes(); }
Status StagedVideo::AfterLoad() { return execution_->AfterLoad(); }
Status StagedVideo::CheckPlaces() { return execution_->CheckPlaces(); }
void StagedVideo::DropPlans() {
  if (execution_) execution_->DropPlans();
}
std::string StagedVideo::extra() const { return execution_->extra(); }
const catalog::Closure& StagedVideo::request_closure() const { return execution_->fence_closure(); }

std::expected<VideoGenerationOutput, std::string> StagedVideo::Generate(
    const VideoGenerationInput& input, const std::function<bool()>& should_continue) {
  const auto t_start = std::chrono::steady_clock::now();
  auto elapsed_s = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };
  if (!execution_ || !impl_) return Err("video engine is not set up");
  const bool want_raw_i2v = input.condition_video_latents.empty() &&
                            (!input.reference_image.empty() || input.has_reference_image);
  if (want_raw_i2v && input.reference_image.empty()) {
    return BadInput(
        "MiniMax-H3 image-to-video requires reference image bytes or condition_video_latents");
  }
  if (want_raw_i2v && !impl_->vae_encoder_spec.has_value()) {
    return BadInput(
        "MiniMax-H3 image-to-video requires a composition imported with VAE encoder weights");
  }
  if (input.prompt.empty()) return BadInput("prompt must be non-empty");
  const std::uint32_t width = input.width > 0 ? input.width : 832;
  const std::uint32_t height = input.height > 0 ? input.height : 480;
  if (width < 32 || height < 32 || width > 2048 || height > 2048 || (width % 32) != 0 ||
      (height % 32) != 0) {
    return BadInput(
        std::format("MiniMax-H3 width and height must be multiples of 32 in [32, 2048], got {}x{}",
                    width, height));
  }
  const std::uint32_t req_frames = input.num_frames > 0 ? input.num_frames : 22;
  if (req_frames < 5 || req_frames > 241) {
    return BadInput(std::format("num_frames must be in [5, 241], got {}", req_frames));
  }
  const std::uint32_t fps = input.fps > 0 ? input.fps : 24;
  if (fps < 1 || fps > 60) {
    return BadInput(std::format("fps must be in [1, 60], got {}", fps));
  }
  const std::uint32_t steps = input.num_inference_steps > 0 ? input.num_inference_steps : 30;
  if (steps < 2 || steps > 200) {
    return BadInput(std::format("num_inference_steps must be in [2, 200], got {}", steps));
  }

  const auto& p = impl_->family->profile;
  const std::uint32_t aligned_frames = md::MiniMaxH3AlignNumFrames(req_frames);
  const std::uint32_t t_lat = md::MiniMaxH3VideoLatentFrames(aligned_frames);
  const std::uint32_t h_lat = height / p.vae.spatial_factor;
  const std::uint32_t w_lat = width / p.vae.spatial_factor;
  const std::uint32_t gh = h_lat / p.denoiser.patch_size;
  const std::uint32_t gw = w_lat / p.denoiser.patch_size;
  const std::uint32_t n_video = t_lat * gh * gw;
  const std::uint32_t n_audio_latents = md::MiniMaxH3AudioLatentFrames(aligned_frames, fps);
  const std::uint32_t n_audio = 2 * n_audio_latents;
  const std::uint64_t seed = input.seed.value_or(42ULL);

  // 0. Optional raw-image I2V encoding: decode PNG/JPEG -> Lanczos resize to
  // target (width, height) -> ImageNet normalize -> tiled MiniMaxH3VideoEncoder3d
  // -> DiagonalGaussian posterior sample + latent normalize -> FL2VA anchor latent.
  std::vector<float> encoded_cond_latents;
  if (want_raw_i2v) {
    if (should_continue && !should_continue()) return Err("cancelled");
    const std::function<bool()> cancelled = [&]() { return should_continue && !should_continue(); };
    const chat::ImageDecodeBounds bounds{
        .max_bytes = 64ULL << 20U,
        .max_pixels = 64ULL * 1024ULL * 1024ULL,
        .max_decode_bytes = 256ULL << 20U,
    };
    const chat::ImageDecodeOptions dec_opts{.cancelled = &cancelled};
    auto decoded = chat::DecodeImage(input.reference_image, bounds, dec_opts);
    if (!decoded) {
      if (should_continue && !should_continue()) return Err("cancelled");
      return BadInput(std::format("decode reference image: {}", decoded.error()));
    }
    auto resized = chat::ResizeImage(*decoded, width, height, chat::ResizeFilter::kLanczos);
    if (!resized) return BadInput(std::format("resize reference image: {}", resized.error()));
    const auto img_chw = md::MiniMaxH3PreprocessRgb24(resized->rgb, height, width);

    const std::uint32_t spatial_ratio = p.vae.spatial_factor;  // 16
    const auto enc_y_plan = md::MiniMaxH3SplitTiles(height, 256, 64, spatial_ratio);
    const auto enc_x_plan = md::MiniMaxH3SplitTiles(width, 256, 64, spatial_ratio);
    const std::uint32_t tile_h = enc_y_plan.lengths.front();
    const std::uint32_t tile_w = enc_x_plan.lengths.front();
    const std::uint32_t tile_h_lat = tile_h / spatial_ratio;
    const std::uint32_t tile_w_lat = tile_w / spatial_ratio;

    struct EncTileWork {
      std::size_t row = 0;
      std::size_t col = 0;
    };
    std::vector<EncTileWork> enc_work;
    enc_work.reserve(enc_y_plan.starts.size() * enc_x_plan.starts.size());
    for (std::size_t r = 0; r < enc_y_plan.starts.size(); ++r)
      for (std::size_t c = 0; c < enc_x_plan.starts.size(); ++c)
        enc_work.push_back({.row = r, .col = c});

    auto pack_enc_tile = [&](const EncTileWork& tw) {
      const std::uint32_t y0 = enc_y_plan.starts[tw.row];
      const std::uint32_t x0 = enc_x_plan.starts[tw.col];
      std::vector<float> tile(std::size_t{3} * tile_h * tile_w, 0.0f);
      const std::size_t src_plane = std::size_t{height} * width;
      const std::size_t dst_plane = std::size_t{tile_h} * tile_w;
      for (std::uint32_t c = 0; c < 3; ++c) {
        for (std::uint32_t y = 0; y < tile_h; ++y) {
          const float* src =
              img_chw.data() + (std::size_t{c} * src_plane) + (std::size_t{y0 + y} * width) + x0;
          float* dst = tile.data() + (std::size_t{c} * dst_plane) + (std::size_t{y} * tile_w);
          std::memcpy(dst, src, tile_w * sizeof(float));
        }
      }
      return BytesOfFloats(tile);
    };

    const std::uint32_t moments_ch = 2 * p.vae.z_dim;
    std::vector<std::vector<std::vector<float>>> encoded_tiles(
        enc_y_plan.starts.size(), std::vector<std::vector<float>>(enc_x_plan.starts.size()));
    {
      const std::array owners{co::SpatialOwner{0, {tile_w, tile_h, 3, 1}}};
      struct Keep {
        std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
        std::shared_ptr<const co::SpatialGraph> graph;
      };
      auto keep = std::make_shared<Keep>();
      auto prog =
          impl_->BuildProgram(2, *impl_->vae_encoder_spec, owners, {}, format::Encoding::kF32,
                              {std::uint32_t{0}}, {std::nullopt}, {}, keep->res, keep->graph);
      if (!prog) return Err(prog.error());

      en::StagedGeometry geom;
      geom.keep = keep;
      geom.identity = DigestOf("minimax_h3_vae_enc", std::array<std::uint64_t, 2>{tile_w, tile_h});
      geom.stages.push_back(std::move(*prog));
      geom.request.keep = keep;
      geom.request.whole = true;
      geom.request.identity = geom.identity;
      geom.request.layout = geom.identity;
      geom.request.ports = {
          en::StagedPort{.format = DenseF32({tile_w, tile_h, 3, 1}),
                         .initial = pack_enc_tile(enc_work.front())},
      };
      geom.request.sequence = {{.stage = 0, .iteration = 0}};
      if (log_) {
        log_(
            std::format("[{:.1f}s] video stage 0a (vae_encoder): building geometry tile={}x{} "
                        "tiles={}",
                        elapsed_s(), tile_w, tile_h, enc_work.size()));
      }
      if (auto ok = execution_->ReplaceGeometry(std::move(geom)); !ok) return Err(ok.error());
      if (log_) {
        log_(std::format("[{:.1f}s] video stage 0a (vae_encoder): running tiles", elapsed_s()));
      }

      std::size_t wi = 0;
      std::vector<std::byte> next_tile_bytes;
      std::string tile_err;
      const std::size_t want_floats = std::size_t{moments_ch} * tile_h_lat * tile_w_lat;
      auto on_enc_tile = [&](std::span<const std::byte> observed,
                             std::vector<en::StagedExecution::LoopPortUpdate>& next_ports) -> bool {
        const auto* out_f32 = reinterpret_cast<const float*>(observed.data());
        const std::size_t got_floats = observed.size() / sizeof(float);
        if (got_floats < want_floats) {
          tile_err = std::format("vae_encoder tile {} returned {} floats, expected {}", wi,
                                 got_floats, want_floats);
          return false;
        }
        const EncTileWork& done = enc_work[wi];
        encoded_tiles[done.row][done.col].assign(out_f32, out_f32 + want_floats);
        ++wi;
        if (log_) {
          log_(std::format("[{:.1f}s] video stage 0a (vae_encoder) tile {}/{} complete",
                           elapsed_s(), wi, enc_work.size()));
        }
        if (wi >= enc_work.size()) return false;
        next_tile_bytes = pack_enc_tile(enc_work[wi]);
        next_ports = {{.port = 0, .bytes = next_tile_bytes}};
        return true;
      };
      if (auto ok = execution_->RunLoop(0, on_enc_tile, should_continue); !ok)
        return Err(ok.error());
      if (!tile_err.empty()) return Err(std::move(tile_err));
      if (wi != enc_work.size())
        return Err(std::format("vae_encoder completed {}/{} tiles", wi, enc_work.size()));
      if (log_) {
        log_(std::format("[{:.1f}s] video stage 0a (vae_encoder) complete; evicting weights",
                         elapsed_s()));
      }
      if (auto prev = execution_->weights(); !prev.empty()) {
        if (auto ev = node_.Evict(std::move(prev)); !ev && log_) {
          log_(std::format("video stage eviction skipped: {}", ev.error()));
        }
      }
    }

    md::MiniMaxH3TilePlan lat_y_plan;
    for (std::uint32_t v : enc_y_plan.starts) lat_y_plan.starts.push_back(v / spatial_ratio);
    for (std::uint32_t v : enc_y_plan.lengths) lat_y_plan.lengths.push_back(v / spatial_ratio);
    for (std::uint32_t v : enc_y_plan.overlaps) lat_y_plan.overlaps.push_back(v / spatial_ratio);
    md::MiniMaxH3TilePlan lat_x_plan;
    for (std::uint32_t v : enc_x_plan.starts) lat_x_plan.starts.push_back(v / spatial_ratio);
    for (std::uint32_t v : enc_x_plan.lengths) lat_x_plan.lengths.push_back(v / spatial_ratio);
    for (std::uint32_t v : enc_x_plan.overlaps) lat_x_plan.overlaps.push_back(v / spatial_ratio);

    const auto moments = StitchSpatialTiles(encoded_tiles, moments_ch, /*frames=*/1, lat_y_plan,
                                            lat_x_plan, h_lat, w_lat);
    const auto post_noise =
        RandomNormal(std::size_t{p.vae.z_dim} * h_lat * w_lat, input.keyframe_encode_seed);
    encoded_cond_latents =
        md::MiniMaxH3SamplePosterior(moments, p.vae.z_dim, h_lat, w_lat, p.vae.latents_mean,
                                     p.vae.latents_std, post_noise, /*round_fp16=*/true);
    if (input.out_condition_video_latents != nullptr) {
      *input.out_condition_video_latents = encoded_cond_latents;
    }
  }
  const std::span<const float> cond_video_latents =
      !input.condition_video_latents.empty() ? input.condition_video_latents
                                             : std::span<const float>(encoded_cond_latents);

  // 1. Tokenize prompt verbatim (no special tokens).
  auto renderer = chat::FindImagePromptRenderer(impl_->family->mapping->prompt);
  if (renderer == nullptr) return Err("missing minimax_h3 prompt renderer");
  auto rendered = renderer(input.prompt);
  if (!rendered) return BadInput(rendered.error().ToString());
  std::vector<tokenizer::TokenId> tok_ids;
  if (auto enc = impl_->tokenizer->Encode(rendered->rendered.text, {}, tok_ids); !enc) {
    return BadInput(std::format("prompt tokenization failed: {}", enc.error().ToString()));
  }
  if (tok_ids.empty()) return BadInput("prompt tokenized to zero tokens");
  const auto n_text = static_cast<std::uint32_t>(tok_ids.size());
  std::vector<std::int32_t> prompt_i32(n_text);
  std::vector<std::int32_t> text_pos(n_text);
  for (std::uint32_t i = 0; i < n_text; ++i) {
    prompt_i32[i] = static_cast<std::int32_t>(tok_ids[i]);
    text_pos[i] = static_cast<std::int32_t>(i);
  }

  // 2. Stage 0: Qwen3-VL 50-layer text encoder -> prompt_embeds [1, n_text, 5120, 1] F32.
  std::vector<std::byte> prompt_embeds_bytes;
  {
    auto text_spec = spec::ImageTextSpec(p.text, n_text, 0, impl_->source_tensors[0]);
    if (!text_spec) return Err(text_spec.error());
    const std::array owners{co::SpatialOwner{0, {1, n_text, 1, 1}}};
    const std::array inputs{
        co::SpatialInput{0, 0, {n_text, 1, 1, 1}, format::Encoding::kI32},
        co::SpatialInput{0, 1, {n_text, n_text, 1, 1}},
    };
    struct Keep {
      std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
      std::shared_ptr<const co::SpatialGraph> graph;
    };
    auto keep = std::make_shared<Keep>();
    auto prog = impl_->BuildProgram(0, text_spec->spec, owners, inputs, format::Encoding::kI32,
                                    {std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{2}},
                                    {std::nullopt}, {}, keep->res, keep->graph);
    if (!prog) return Err(prog.error());
    const auto mask = CausalMaskF32(n_text);
    en::StagedGeometry geom;
    geom.keep = keep;
    geom.identity = DigestOf("minimax_h3_text", std::array<std::uint64_t, 1>{n_text});
    geom.stages.push_back(std::move(*prog));
    geom.request.keep = keep;
    geom.request.whole = true;
    geom.request.identity = geom.identity;
    geom.request.layout = geom.identity;
    geom.request.ports = {
        en::StagedPort{.format = DenseI32({1, n_text, 1, 1}), .initial = BytesOfInts(prompt_i32)},
        en::StagedPort{.format = DenseI32({n_text, 1, 1, 1}), .initial = BytesOfInts(text_pos)},
        en::StagedPort{.format = DenseF32({n_text, n_text, 1, 1}), .initial = BytesOfFloats(mask)},
    };
    geom.request.sequence = {{.stage = 0, .iteration = 0}};
    geom.request.finish =
        [&prompt_embeds_bytes](
            std::span<const std::byte> observed) -> std::expected<std::string, std::string> {
      prompt_embeds_bytes.assign(observed.begin(), observed.end());
      return std::string("ok");
    };
    if (log_) {
      log_(std::format("[{:.1f}s] video stage 0 (text_encoder): building geometry n_text={}",
                       elapsed_s(), n_text));
    }
    if (auto ok = execution_->ReplaceGeometry(std::move(geom)); !ok) return Err(ok.error());
    if (log_) log_(std::format("[{:.1f}s] video stage 0 (text_encoder): running", elapsed_s()));
    std::string sha;
    if (auto ok = execution_->Run(sha, should_continue); !ok) return Err(ok.error());
    if (log_) {
      log_(std::format("[{:.1f}s] video stage 0 (text_encoder) complete; evicting weights",
                       elapsed_s()));
    }
    if (auto prev = execution_->weights(); !prev.empty()) {
      if (auto ev = node_.Evict(std::move(prev)); !ev && log_) {
        log_(std::format("video stage eviction skipped: {}", ev.error()));
      }
    }
    const std::size_t want_bytes = std::size_t{n_text} * p.text.OutputWidth() * sizeof(float);
    if (prompt_embeds_bytes.size() != want_bytes)
      return Err(std::format("text encoder output {} bytes, expected {}",
                             prompt_embeds_bytes.size(), want_bytes));
    if (input.out_prompt_embeds != nullptr) {
      input.out_prompt_embeds->resize(prompt_embeds_bytes.size() / sizeof(float));
      std::memcpy(input.out_prompt_embeds->data(), prompt_embeds_bytes.data(),
                  prompt_embeds_bytes.size());
    }
  }

  // 3. Stage 1: MiniMaxH3Transformer3DModel dual-modality rectified-flow Euler loop.
  if (should_continue && !should_continue()) return Err("cancelled");
  const std::uint32_t video_ch = p.denoiser.in_channels;        // 96
  const std::uint32_t audio_ch = p.denoiser.audio_in_channels;  // 32
  const bool has_cond_latent = !cond_video_latents.empty();
  const std::uint32_t n_cond = has_cond_latent ? (gh * gw) : 0U;
  const std::uint32_t n_video_total = n_cond + n_video;
  const std::uint32_t n_t = has_cond_latent ? 3U : 2U;
  const std::uint32_t seq_len = n_text + n_audio + n_video_total;
  const std::uint32_t num_steps = steps - 1;

  const auto video_sched =
      md::BuildMiniMaxH3Schedule(steps, static_cast<float>(p.scheduler.base_shift));
  const auto audio_sched =
      md::BuildMiniMaxH3Schedule(steps, static_cast<float>(p.scheduler.audio_shift));

  std::vector<float> cond_rows;
  if (has_cond_latent) {
    const std::size_t cond_need = std::size_t{p.vae.z_dim} * h_lat * w_lat;
    if (cond_video_latents.size() != cond_need) {
      return BadInput(std::format("condition_video_latents has {} floats, expected {}",
                                  cond_video_latents.size(), cond_need));
    }
    std::vector<float> cond_noise_buf;
    std::span<const float> cond_noise = input.condition_video_noise;
    if (cond_noise.empty()) {
      cond_noise_buf = RandomNormal(cond_need, seed ^ 0xD1B54A32D192ED03ULL);
      cond_noise = cond_noise_buf;
    } else if (cond_noise.size() != cond_need) {
      return BadInput(std::format("condition_video_noise has {} floats, expected {}",
                                  cond_noise.size(), cond_need));
    }
    const auto noised_cond =
        md::MiniMaxH3ScaleNoise(cond_video_latents, cond_noise, input.keyframe_noise_aug);
    cond_rows =
        md::MiniMaxH3PatchifyVideoLatents(noised_cond, p.vae.z_dim, /*num_frames=*/1, h_lat, w_lat,
                                          p.denoiser.patch_size, p.denoiser.patch_size);
  }

  std::vector<float> target_video_rows;
  if (!input.init_video_noise.empty()) {
    const std::size_t need = std::size_t{p.vae.z_dim} * t_lat * h_lat * w_lat;
    if (input.init_video_noise.size() != need)
      return BadInput(std::format("init_video_noise has {} floats, expected {}",
                                  input.init_video_noise.size(), need));
    target_video_rows =
        md::MiniMaxH3PatchifyVideoLatents(input.init_video_noise, p.vae.z_dim, t_lat, h_lat, w_lat,
                                          p.denoiser.patch_size, p.denoiser.patch_size);
  } else {
    const auto z_noise = RandomNormal(std::size_t{p.vae.z_dim} * t_lat * h_lat * w_lat, seed);
    target_video_rows = md::MiniMaxH3PatchifyVideoLatents(
        z_noise, p.vae.z_dim, t_lat, h_lat, w_lat, p.denoiser.patch_size, p.denoiser.patch_size);
  }

  // Channel-planar [1, n_cond + n_video, video_ch, 1]: conditioning rows first, then target rows.
  std::vector<float> video_rows(std::size_t{n_video_total} * video_ch, 0.0f);
  for (std::uint32_t c = 0; c < video_ch; ++c) {
    float* dst = video_rows.data() + (std::size_t{n_video_total} * c);
    if (n_cond > 0) {
      std::memcpy(dst, cond_rows.data() + (std::size_t{n_cond} * c), n_cond * sizeof(float));
    }
    std::memcpy(dst + n_cond, target_video_rows.data() + (std::size_t{n_video} * c),
                n_video * sizeof(float));
  }

  std::vector<float> audio_rows(std::size_t{n_audio} * audio_ch, 0.0f);
  if (!input.init_audio_noise.empty()) {
    if (input.init_audio_noise.size() != audio_rows.size())
      return BadInput(std::format("init_audio_noise has {} floats, expected {}",
                                  input.init_audio_noise.size(), audio_rows.size()));
    for (std::uint32_t r = 0; r < n_audio; ++r)
      for (std::uint32_t c = 0; c < audio_ch; ++c)
        audio_rows[r + (std::size_t{n_audio} * c)] = input.init_audio_noise[(r * audio_ch) + c];
  } else {
    audio_rows = RandomNormal(audio_rows.size(), seed ^ 0x9E3779B97F4A7C15ULL);
  }

  // Packed sequence layout:
  // [text (tag=1, t=0) | audio (tag=2, t=1) | cond (tag=0, t=2) | target_video (tag=0, t=0)].
  std::vector<std::int32_t> adaln_indices(seq_len, 0);
  std::vector<std::int32_t> timestep_indices(seq_len, 0);
  const auto n_t_i32 = static_cast<std::int32_t>(n_t);
  for (std::uint32_t i = 0; i < n_text; ++i) {
    adaln_indices[i] = (1 * n_t_i32) + 0;
    timestep_indices[i] = 0;
  }
  for (std::uint32_t i = 0; i < n_audio; ++i) {
    adaln_indices[n_text + i] = (2 * n_t_i32) + 1;
    timestep_indices[n_text + i] = 1;
  }
  for (std::uint32_t i = 0; i < n_cond; ++i) {
    adaln_indices[n_text + n_audio + i] = (0 * n_t_i32) + 2;
    timestep_indices[n_text + n_audio + i] = 2;
  }
  for (std::uint32_t i = 0; i < n_video; ++i) {
    adaln_indices[n_text + n_audio + n_cond + i] = (0 * n_t_i32) + 0;
    timestep_indices[n_text + n_audio + n_cond + i] = 0;
  }

  const std::array<md::MiniMaxH3KeyframeAnchor, 1> first_anchor{
      md::MiniMaxH3KeyframeAnchor::kFirst};
  const std::span<const md::MiniMaxH3KeyframeAnchor> anchors =
      has_cond_latent ? std::span<const md::MiniMaxH3KeyframeAnchor>(first_anchor)
                      : std::span<const md::MiniMaxH3KeyframeAnchor>{};
  const auto dit_rope = md::MiniMaxH3DitRopeCosSin(
      n_text, t_lat, h_lat, w_lat, n_audio_latents, /*audio_channels=*/2, p.denoiser.patch_size,
      p.denoiser.patch_size, /*rope_freq_dim=*/16, p.denoiser.rope_theta, anchors);

  auto make_sinusoid_bytes = [&](std::uint32_t step_idx) {
    if (has_cond_latent) {
      const float t_cond = std::max(video_sched.timesteps[step_idx], input.keyframe_noise_aug);
      const std::array<float, 3> ts{video_sched.timesteps[step_idx],
                                    audio_sched.timesteps[step_idx], t_cond};
      return BytesOfFloats(md::MiniMaxH3TimestepSinusoid(ts, p.denoiser.timestep_dim));
    }
    const std::array<float, 2> ts{video_sched.timesteps[step_idx], audio_sched.timesteps[step_idx]};
    return BytesOfFloats(md::MiniMaxH3TimestepSinusoid(ts, p.denoiser.timestep_dim));
  };

  {
    const std::uint32_t rotary_dim =
        p.denoiser.rope_axes[0] + p.denoiser.rope_axes[1] + p.denoiser.rope_axes[2];
    const std::array owners{co::SpatialOwner{0, {1, n_video_total, video_ch, 1}}};
    const std::array inputs{
        co::SpatialInput{0, 0, {1, n_audio, audio_ch, 1}},
        co::SpatialInput{0, 1, {1, n_text, p.denoiser.context, 1}},
        co::SpatialInput{0, 2, {1, n_t, p.denoiser.timestep_dim, 1}},
        co::SpatialInput{0, 3, {1, seq_len, 1, 1}, format::Encoding::kI32},
        co::SpatialInput{0, 4, {1, seq_len, 1, 1}, format::Encoding::kI32},
        co::SpatialInput{0, 5, {1, seq_len, std::uint64_t{2} * rotary_dim, 1}},
    };
    struct Keep {
      std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
      std::shared_ptr<const co::SpatialGraph> graph;
    };
    auto keep = std::make_shared<Keep>();
    auto prog =
        impl_->BuildProgram(1, impl_->stored_specs[1], owners, inputs, format::Encoding::kF32,
                            {std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{2}, std::uint32_t{3},
                             std::uint32_t{4}, std::uint32_t{5}, std::uint32_t{6}},
                            {std::nullopt}, {2U, 4U, 5U, 6U}, keep->res, keep->graph);
    if (!prog) return Err(prog.error());

    en::StagedGeometry geom;
    geom.keep = keep;
    geom.identity = DigestOf("minimax_h3_dit",
                             std::array<std::uint64_t, 5>{n_text, n_audio, n_cond, n_video, n_t});
    geom.stages.push_back(std::move(*prog));
    geom.request.keep = keep;
    geom.request.whole = true;
    geom.request.identity = geom.identity;
    geom.request.layout = geom.identity;
    geom.request.ports = {
        en::StagedPort{.format = DenseF32({1, n_video_total, video_ch, 1}),
                       .initial = BytesOfFloats(video_rows)},
        en::StagedPort{.format = DenseF32({1, n_audio, audio_ch, 1}),
                       .initial = BytesOfFloats(audio_rows)},
        en::StagedPort{.format = DenseF32({1, n_text, p.denoiser.context, 1}),
                       .initial = std::move(prompt_embeds_bytes),
                       .persistent = true},
        en::StagedPort{.format = DenseF32({1, n_t, p.denoiser.timestep_dim, 1}),
                       .initial = make_sinusoid_bytes(0)},
        en::StagedPort{.format = DenseI32({1, seq_len, 1, 1}),
                       .initial = BytesOfInts(adaln_indices),
                       .persistent = true},
        en::StagedPort{.format = DenseI32({1, seq_len, 1, 1}),
                       .initial = BytesOfInts(timestep_indices),
                       .persistent = true},
        en::StagedPort{.format = DenseF32({1, seq_len, std::uint64_t{2} * rotary_dim, 1}),
                       .initial = BytesOfFloats(dit_rope),
                       .persistent = true},
    };
    geom.request.sequence = {{.stage = 0, .iteration = 0}};
    if (log_) {
      log_(std::format(
          "[{:.1f}s] video stage 1 (transformer): building geometry seq={} (text={} audio={} "
          "cond={} video={})",
          elapsed_s(), seq_len, n_text, n_audio, n_cond, n_video));
    }
    if (auto ok = execution_->ReplaceGeometry(std::move(geom)); !ok) return Err(ok.error());
    if (log_) {
      log_(std::format("[{:.1f}s] video stage 1 (transformer): running {} steps", elapsed_s(),
                       num_steps));
    }

    std::uint32_t cur_step = 0;
    std::vector<float> video_vel(target_video_rows.size(), 0.0f);
    std::vector<float> audio_vel(audio_rows.size(), 0.0f);
    std::vector<std::byte> next_video_bytes;
    std::vector<std::byte> next_audio_bytes;
    std::vector<std::byte> next_sin_bytes;
    auto on_step = [&](std::span<const std::byte> observed,
                       std::vector<en::StagedExecution::LoopPortUpdate>& next_ports) -> bool {
      const auto* vel = reinterpret_cast<const float*>(observed.data());
      // Extract only the generated target video rows (leaving conditioning anchor rows untouched).
      for (std::uint32_t c = 0; c < video_ch; ++c) {
        const float* src = vel + (std::size_t{seq_len} * c) + n_text + n_audio + n_cond;
        float* dst = video_vel.data() + (std::size_t{n_video} * c);
        std::memcpy(dst, src, n_video * sizeof(float));
      }
      for (std::uint32_t c = 0; c < audio_ch; ++c) {
        const float* src = vel + (std::size_t{seq_len} * (video_ch + c)) + n_text;
        float* dst = audio_vel.data() + (std::size_t{n_audio} * c);
        std::memcpy(dst, src, n_audio * sizeof(float));
      }
      md::MiniMaxH3EulerStep(target_video_rows, video_vel, video_sched.timesteps[cur_step],
                             video_sched.sigmas[cur_step], video_sched.sigmas[cur_step + 1]);
      md::MiniMaxH3EulerStep(audio_rows, audio_vel, audio_sched.timesteps[cur_step],
                             audio_sched.sigmas[cur_step], audio_sched.sigmas[cur_step + 1]);
      ++cur_step;
      if (log_) {
        log_(std::format("[{:.1f}s] video stage 1 (transformer) step {}/{} complete", elapsed_s(),
                         cur_step, num_steps));
      }
      if (cur_step >= num_steps) return false;
      for (std::uint32_t c = 0; c < video_ch; ++c) {
        float* dst = video_rows.data() + (std::size_t{n_video_total} * c) + n_cond;
        std::memcpy(dst, target_video_rows.data() + (std::size_t{n_video} * c),
                    n_video * sizeof(float));
      }
      next_video_bytes = BytesOfFloats(video_rows);
      next_audio_bytes = BytesOfFloats(audio_rows);
      next_sin_bytes = make_sinusoid_bytes(cur_step);
      next_ports = {
          {.port = 0, .bytes = next_video_bytes},
          {.port = 1, .bytes = next_audio_bytes},
          {.port = 3, .bytes = next_sin_bytes},
      };
      return true;
    };
    if (auto ok = execution_->RunLoop(0, on_step, should_continue); !ok) return Err(ok.error());
    if (log_) {
      log_(std::format("[{:.1f}s] video stage 1 (transformer) complete; evicting weights",
                       elapsed_s()));
    }
    if (auto prev = execution_->weights(); !prev.empty()) {
      if (auto ev = node_.Evict(std::move(prev)); !ev && log_) {
        log_(std::format("video stage eviction skipped: {}", ev.error()));
      }
    }
  }

  // 4. Unpatchify & denormalize video latents: z = z * latents_std + latents_mean.
  if (should_continue && !should_continue()) return Err("cancelled");
  std::vector<float> z_cthw =
      md::MiniMaxH3UnpatchifyVideoLatents(target_video_rows, p.vae.z_dim, t_lat, h_lat, w_lat,
                                          p.denoiser.patch_size, p.denoiser.patch_size);
  if (input.out_denoised_video_latents != nullptr) {
    *input.out_denoised_video_latents = z_cthw;
  }
  const std::size_t plane_thw = std::size_t{t_lat} * h_lat * w_lat;
  for (std::uint32_t c = 0; c < p.vae.z_dim; ++c) {
    const float mean = c < p.vae.latents_mean.size() ? p.vae.latents_mean[c] : 0.0f;
    const float stdv = c < p.vae.latents_std.size() ? p.vae.latents_std[c] : 1.0f;
    float* ptr = z_cthw.data() + (std::size_t{c} * plane_thw);
    for (std::size_t i = 0; i < plane_thw; ++i) ptr[i] = (ptr[i] * stdv) + mean;
  }

  // 5. Stage 2: AutoencoderKLMiniMaxH3 ViT3D decoder (temporal chunks x spatial tiles).
  const VideoVaeDecodePlan vae_plan = PlanMiniMaxH3VaeDecode(
      t_lat, p.vae.temporal_factor, p.vae.spatial_factor, p.vae.clip_length, p.vae.token_drop);
  const std::uint32_t temporal_ratio = vae_plan.temporal_ratio;
  const std::uint32_t spatial_ratio = vae_plan.spatial_ratio;
  const std::uint32_t token_drop = vae_plan.token_drop;
  const std::uint32_t frame_pre_padding = vae_plan.frame_pre_padding;
  const std::uint32_t tokens_chunk_size = vae_plan.tokens_chunk_size;
  const std::uint32_t frame_overlap = vae_plan.frame_overlap;
  const std::uint32_t chunk_num_frames = vae_plan.chunk_num_frames;
  const std::uint32_t clip_lat_frames = vae_plan.clip_lat_frames;
  const std::uint32_t clip_pix_frames = vae_plan.clip_pix_frames;
  const std::uint32_t t_lat_padded = vae_plan.t_lat_padded;
  const std::uint32_t num_chunks = vae_plan.num_chunks;
  const std::uint32_t total_frames = vae_plan.total_frames;

  std::vector<float> z_pad(std::size_t{p.vae.z_dim} * t_lat_padded * h_lat * w_lat, 0.0f);
  const std::size_t hw_lat = std::size_t{h_lat} * w_lat;
  for (std::uint32_t c = 0; c < p.vae.z_dim; ++c) {
    for (std::uint32_t t = 0; t < t_lat_padded; ++t) {
      const std::uint32_t src_t = std::min(t, t_lat - 1);
      const float* src = z_cthw.data() + (((std::size_t{c} * t_lat) + src_t) * hw_lat);
      float* dst = z_pad.data() + (((std::size_t{c} * t_lat_padded) + t) * hw_lat);
      std::memcpy(dst, src, hw_lat * sizeof(float));
    }
  }

  const auto y_plan = md::MiniMaxH3SplitTiles(height, 256, 64, spatial_ratio);
  const auto x_plan = md::MiniMaxH3SplitTiles(width, 256, 64, spatial_ratio);
  const std::uint32_t tile_h_lat = y_plan.lengths.front() / spatial_ratio;
  const std::uint32_t tile_w_lat = x_plan.lengths.front() / spatial_ratio;
  const std::uint32_t n_patches = clip_lat_frames * tile_h_lat * tile_w_lat;
  const std::uint32_t n_suffix = p.vae.decoder_register_tokens + 1;
  const std::uint32_t vae_seq = n_patches + n_suffix;
  const std::uint32_t vae_dim = p.vae.decoder_num_heads * p.vae.decoder_head_dim;
  const std::uint32_t vae_rotary = (3 * p.vae.decoder_head_dim) / 4;

  struct TileWork {
    std::uint32_t chunk = 0;
    std::size_t row = 0;
    std::size_t col = 0;
  };
  std::vector<TileWork> work;
  work.reserve(num_chunks * y_plan.starts.size() * x_plan.starts.size());
  for (std::uint32_t ci = 0; ci < num_chunks; ++ci)
    for (std::size_t r = 0; r < y_plan.starts.size(); ++r)
      for (std::size_t c = 0; c < x_plan.starts.size(); ++c)
        work.push_back({.chunk = ci, .row = r, .col = c});
  if (work.empty()) return Err("video VAE decode produced no tiles");

  // Charge peak host buffers (bounded RGB24 output + 1 temporal chunk's tiles +
  // stitched clip + temporal overlap) through the node's host-memory admission.
  const std::uint64_t peak_host_bytes = ComputeMiniMaxH3VaeHostBufferBytes(
      vae_plan, y_plan, x_plan, p.vae.out_channels, height, width);
  auto host_payment = node_.PrepayHost(peak_host_bytes);
  if (!host_payment) {
    return Err(std::format("video host buffers ({} bytes) exceed available memory: {}",
                           peak_host_bytes, host_payment.error()));
  }

  auto pack_tile = [&](const TileWork& tw) {
    const std::uint32_t t0 = tw.chunk * tokens_chunk_size;
    const std::uint32_t y0 = y_plan.starts[tw.row] / spatial_ratio;
    const std::uint32_t x0 = x_plan.starts[tw.col] / spatial_ratio;
    std::vector<float> z_tile(std::size_t{n_patches} * p.vae.z_dim, 0.0f);
    for (std::uint32_t c = 0; c < p.vae.z_dim; ++c) {
      std::uint32_t p_idx = 0;
      for (std::uint32_t t = 0; t < clip_lat_frames; ++t) {
        const std::size_t base_ct = ((std::size_t{c} * t_lat_padded) + (t0 + t)) * hw_lat;
        for (std::uint32_t y = 0; y < tile_h_lat; ++y) {
          const std::size_t base_cty = base_ct + (std::size_t{y0 + y} * w_lat) + x0;
          for (std::uint32_t x = 0; x < tile_w_lat; ++x) {
            z_tile[p_idx++ + (std::size_t{n_patches} * c)] = z_pad[base_cty + x];
          }
        }
      }
    }
    return BytesOfFloats(z_tile);
  };

  // 6. Incrementally stitch each temporal chunk directly into bounded uint8 RGB24,
  // freeing each chunk's float tiles immediately after stitching.
  const std::size_t hw_pix = std::size_t{height} * width;
  std::vector<std::uint8_t> rgb24(std::size_t{total_frames} * hw_pix * 3U, 0);
  std::uint32_t f_cursor = 0;
  std::vector<float> overlap;
  std::uint32_t overlap_frames = 0;
  std::vector<std::vector<std::vector<float>>> chunk_tiles(
      y_plan.starts.size(), std::vector<std::vector<float>>(x_plan.starts.size()));

  auto slice_frames = [&](std::span<const float> cthw, std::uint32_t total_f, std::uint32_t f0,
                          std::uint32_t count) {
    std::vector<float> sub(std::size_t{p.vae.out_channels} * count * hw_pix, 0.0f);
    for (std::uint32_t c = 0; c < p.vae.out_channels; ++c) {
      const float* src = cthw.data() + (((std::size_t{c} * total_f) + f0) * hw_pix);
      float* dst = sub.data() + (std::size_t{c} * count * hw_pix);
      std::memcpy(dst, src, std::size_t{count} * hw_pix * sizeof(float));
    }
    return sub;
  };

  std::optional<std::string> pixel_error;
  auto flush_chunk = [&]() {
    const auto clip = StitchSpatialTiles(chunk_tiles, p.vae.out_channels, clip_pix_frames, y_plan,
                                         x_plan, height, width);
    for (auto& row : chunk_tiles) {
      for (auto& tile : row) {
        tile.clear();
        tile.shrink_to_fit();
      }
    }
    const std::uint32_t sub_count = (token_drop > 0 ? 2U : 1U);
    for (std::uint32_t j = 0; j < sub_count; ++j) {
      const std::uint32_t f_start = j * chunk_num_frames;
      const std::uint32_t f_end = std::min(f_start + chunk_num_frames, clip_pix_frames);
      if (f_end <= f_start + frame_pre_padding) continue;
      const std::uint32_t keep_f = f_end - f_start - frame_pre_padding;
      auto chunk = slice_frames(clip, clip_pix_frames, f_start + frame_pre_padding, keep_f);
      if (j == 0) {
        if (!overlap.empty() && frame_overlap > 0) {
          chunk = md::MiniMaxH3BlendCTHW(overlap, p.vae.out_channels, overlap_frames, height, width,
                                         chunk, keep_f, height, width, frame_overlap, /*dim=*/1);
        }
        if (f_cursor < total_frames) {
          const std::uint32_t copy_f = std::min(keep_f, total_frames - f_cursor);
          if (auto ok =
                  AppendCthwChunkToRgb24(chunk, keep_f, copy_f, height, width,
                                         rgb24.data() + (std::size_t{f_cursor} * hw_pix * 3U));
              !ok) {
            pixel_error = std::move(ok.error());
            return;
          }
          f_cursor += copy_f;
        }
      } else {
        overlap = std::move(chunk);
        overlap_frames = keep_f;
      }
    }
  };

  {
    const std::vector<float> cls_zero(vae_dim, 0.0f);
    const auto vae_rope = md::MiniMaxH3VaeRopeCosSin(
        clip_lat_frames, tile_h_lat, tile_w_lat, n_suffix, vae_rotary, p.vae.decoder_rope_theta);
    const std::array owners{co::SpatialOwner{0, {1, n_patches, p.vae.z_dim, 1}}};
    const std::array inputs{
        co::SpatialInput{0, 0, {1, 1, vae_dim, 1}},
        co::SpatialInput{0, 1, {1, vae_seq, std::uint64_t{2} * vae_rotary, 1}},
    };
    struct Keep {
      std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
      std::shared_ptr<const co::SpatialGraph> graph;
    };
    auto keep = std::make_shared<Keep>();
    auto prog =
        impl_->BuildProgram(2, impl_->stored_specs[2], owners, inputs, format::Encoding::kF32,
                            {std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{2}}, {std::nullopt},
                            {1U, 2U}, keep->res, keep->graph);
    if (!prog) return Err(prog.error());

    en::StagedGeometry geom;
    geom.keep = keep;
    geom.identity = DigestOf("minimax_h3_vae",
                             std::array<std::uint64_t, 3>{clip_lat_frames, tile_h_lat, tile_w_lat});
    geom.stages.push_back(std::move(*prog));
    geom.request.keep = keep;
    geom.request.whole = true;
    geom.request.identity = geom.identity;
    geom.request.layout = geom.identity;
    geom.request.ports = {
        en::StagedPort{.format = DenseF32({1, n_patches, p.vae.z_dim, 1}),
                       .initial = pack_tile(work.front())},
        en::StagedPort{.format = DenseF32({1, 1, vae_dim, 1}),
                       .initial = BytesOfFloats(cls_zero),
                       .persistent = true},
        en::StagedPort{.format = DenseF32({1, vae_seq, std::uint64_t{2} * vae_rotary, 1}),
                       .initial = BytesOfFloats(vae_rope),
                       .persistent = true},
    };
    geom.request.sequence = {{.stage = 0, .iteration = 0}};
    if (log_) {
      log_(
          std::format("[{:.1f}s] video stage 2 (vae): building geometry patches={} seq={} tiles={}",
                      elapsed_s(), n_patches, vae_seq, work.size()));
    }
    if (auto ok = execution_->ReplaceGeometry(std::move(geom)); !ok) return Err(ok.error());
    if (log_) log_(std::format("[{:.1f}s] video stage 2 (vae): running tiles", elapsed_s()));

    std::size_t wi = 0;
    std::vector<std::byte> next_tile_bytes;
    auto on_tile = [&](std::span<const std::byte> observed,
                       std::vector<en::StagedExecution::LoopPortUpdate>& next_ports) -> bool {
      const auto* out_f32 = reinterpret_cast<const float*>(observed.data());
      const std::span<const float> out_span(out_f32, observed.size() / sizeof(float));
      const TileWork& done = work[wi];
      chunk_tiles[done.row][done.col] =
          md::MiniMaxH3UnpackVaeClip(out_span, vae_seq, clip_lat_frames, tile_h_lat, tile_w_lat,
                                     p.vae.out_channels, temporal_ratio, spatial_ratio);
      if (done.row + 1 == y_plan.starts.size() && done.col + 1 == x_plan.starts.size()) {
        flush_chunk();
        if (pixel_error) return false;
      }
      ++wi;
      if (log_) {
        log_(std::format("[{:.1f}s] video stage 2 (vae) tile {}/{} complete", elapsed_s(), wi,
                         work.size()));
      }
      if (wi >= work.size()) return false;
      next_tile_bytes = pack_tile(work[wi]);
      next_ports = {{.port = 0, .bytes = next_tile_bytes}};
      return true;
    };
    if (auto ok = execution_->RunLoop(0, on_tile, should_continue); !ok) return Err(ok.error());
    if (pixel_error) return Err(*pixel_error);
    if (log_) {
      log_(std::format("[{:.1f}s] video stage 2 (vae) complete; evicting weights", elapsed_s()));
    }
    if (auto prev = execution_->weights(); !prev.empty()) {
      if (auto ev = node_.Evict(std::move(prev)); !ev && log_) {
        log_(std::format("video stage eviction skipped: {}", ev.error()));
      }
    }
  }

  if (!overlap.empty() && f_cursor < total_frames) {
    const std::uint32_t copy_f = std::min(overlap_frames, total_frames - f_cursor);
    if (auto ok = AppendCthwChunkToRgb24(overlap, overlap_frames, copy_f, height, width,
                                         rgb24.data() + (std::size_t{f_cursor} * hw_pix * 3U));
        !ok) {
      return Err(ok.error());
    }
    f_cursor += copy_f;
  }
  overlap.clear();
  overlap.shrink_to_fit();

  // 7. MP4 encoding.
  if (should_continue && !should_continue()) return Err("cancelled");
  if (input.out_rgb24 != nullptr) *input.out_rgb24 = rgb24;
  auto mp4 = chat::EncodeMp4Rgb8(rgb24, width, height, total_frames, fps);
  if (!mp4) return Err(std::format("encode MP4: {}", mp4.error()));
  return VideoGenerationOutput{
      .mp4_bytes = std::move(*mp4),
      .width = width,
      .height = height,
      .num_frames = total_frames,
      .fps = fps,
  };
}

bool IsVideoComposition(const std::filesystem::path& store, std::string_view composition_id) {
  auto comp = artifact::OpenComposition(store / std::string(composition_id));
  return comp.has_value() && comp->architecture() == kMiniMaxH3Arch;
}

}  // namespace llmp::runtime
