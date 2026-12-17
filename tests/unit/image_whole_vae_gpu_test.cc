// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Complete first-frame VAE plus a small source-reference prefix, using shared programs.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "base/sha256.h"
#include "compiler_inventory.h"
#include "components/spatial.h"
#include "engine/coverage.h"
#include "engine/execution_contract.h"
#include "engine/graph_plan.h"
#include "engine/paged_weights.h"
#include "engine/plan_cache.h"
#include "engine/step_runs.h"
#include "engine/support.h"
#include "expected_error.h"
#include "image_family.h"
#include "image_published.h"
#include "image_recipes.h"
#include "model/video_ltx25.h"
#include "platform/host_probe.h"
#include "providers/device_runtime.h"
#include "runner_kernels.h"
#include "spec/stored.h"

namespace {
namespace en = llmp::engine;
namespace co = llmp::components;
namespace sp = llmp::spec;
namespace mo = llmp::model;
namespace ir = llmp::ir;
namespace kn = llmp::kernels;
namespace ca = llmp::catalog;
namespace fm = llmp::format;
namespace sc = llmp::scheduler;
using llmp::base::Bytes;
using llmp::test_support::Failed;
constexpr std::uint64_t kMiB = 1ULL << 20U;
constexpr std::uint64_t kDomain = 3ULL << 30U, kMetadata = 512 * kMiB;
constexpr std::uint64_t kProgram = 8 * kMiB;
// The pool holds the tiled convolution's columns and products: on the GB10 the
// decoder's 32 x 32 stages take it (NORMW-7; 144 channels, about 6.5 MB).
constexpr std::uint64_t kActivation = 64 * kMiB, kPool = 16 * kMiB;
constexpr std::uint64_t kPinned = 8 * kMiB, kOutputOffset = kMiB;
constexpr std::uint64_t kWeightOffset = 2 * kMiB;
const std::string kArtifact = llmp::test_support::QwenImageVae();
constexpr std::array<std::string_view, 4> kNames{"post_quant_conv.weight", "post_quant_conv.bias",
                                                 "decoder.conv_in.weight", "decoder.conv_in.bias"};
constexpr std::array<std::uint64_t, 4> kWeightBytes{16384, 256, 2654208, 4608};
constexpr std::uint64_t kReferenceWeightBytes = 2675456, kTotalWeightBytes = 1012281936;
// Current full source/clone/rewrite/placement/native descriptor inventory,
// two retained programs, <=1056 captured launches and copies and32MiB owner/source margin.
// This prior native category becomes available to actual backend charges;
// it is no longer also held by the enclosing compiler payment.
constexpr std::uint64_t kNativeConstruction =
    llmp::test_support::compiler_inventory::NativeBytes((1498 + 128 + 31 * 749ULL + 4), 1498);
constexpr std::uint64_t kCompilerInventory =
    llmp::test_support::compiler_inventory::GraphBytes(749, 1498) + 4096 * (749 + 1498ULL) +
    kNativeConstruction + 2 * kProgram + 1056 * en::kGraphNodeHostBytes + 32 * kMiB;
// Pay the fixed graph's actual descriptor inventory, rounded to the fixture's
// MiB units; descriptor metadata growth must not outgrow a stale 128 MiB grant.
constexpr std::uint64_t kCompilerAndOwner = ((kCompilerInventory + kMiB - 1) / kMiB) * kMiB;
static_assert(kCompilerAndOwner + kProgram < kMetadata);

en::Status Error(std::string what) { return std::unexpected(std::move(what)); }
std::string Hash(std::span<const std::byte> bytes) {
  llmp::base::Sha256 hash;
  hash.Update(std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
  return llmp::base::ToHex(hash.Finish());
}
struct SpanCase {
  sp::ModelSpec spec;
  std::optional<co::SpatialGraph> graph;
  std::map<std::pair<ir::WeightRef, fm::PartRole>, std::uint32_t> bindings;
  std::unique_ptr<kn::StepProgram> program;
  en::StepPlanRuns runs;
  co::SpatialShape shape;
  std::vector<float> input;
  std::vector<double> reference;
  double error_enclosure = 0;
  std::string eager_hash;
  std::array<std::uint64_t, 3> elapsed_ns{};
};

struct Lifetime final : en::PagedModel {
  en::PagedNode node{{.compute_streams = 1, .slots = 1}};
  std::shared_ptr<en::ExecutionMetadataAllowance> paid;
  en::PagedWeights weights;
  llmp::test_support::RunnerKernels kernels{node, 0, 0};
  std::unique_ptr<kn::StepLaunch> launch;
  std::array<SpanCase, 2> cases;
  std::vector<std::uint32_t> resource_ids;
  std::vector<std::uint64_t> resource_bytes;
  std::array<std::uint32_t, 4> reference_ids{};
  std::array<std::uint64_t, 4> host_offsets{};
  std::byte* host = nullptr;
  en::StepRuns step_runs{true};
  en::GraphStats stats;
  ca::Closure closure, empty;
  std::uint64_t selected_pages = 0;
  bool opened = false, retirement_attempted = false, retired = false;

  std::uint32_t stream() const override { return 0; }
  const ca::Closure& fence_closure() const override { return empty; }
  std::vector<ca::ExtentId> managed_extents() const override { return weights.extents(); }
  en::Status Release() override {
    for (auto& item : cases) {
      item.runs.DropGraph();
      item.program.reset();
      item.graph.reset();
    }
    step_runs.SetLaunch(nullptr);
    launch.reset();
    std::vector<std::string> errors;
    kernels.Release(errors);
    if (auto r = weights.Release(node.memory()); !r) errors.push_back(r.error());
    return en::support::Joined(errors);
  }
  en::Status Retire() {
    if (!opened) return {};
    if (retirement_attempted)
      return retired ? en::Status{} : Error("the first retirement was not proven");
    retirement_attempted = true;
    const std::array<en::PagedModel*, 1> models{this};
    auto done = node.TearDown(models);
    retired = done.has_value();
    return done;
  }
};
struct Retire {
  void operator()(Lifetime* life) const {
    if (!life) return;
    const auto done = life->Retire();
    EXPECT_TRUE(done) << Failed(done).value_or("");
    if (done) delete life;  // Unknown completion retains the complete owner.
  }
};

kn::Addresses Addresses(Lifetime& life, SpanCase& item, bool measuring) {
  auto address = [&life, &item](const ir::WeightRef& ref, fm::PartRole role) {
    const auto found = item.bindings.find({ref, role});
    return found == item.bindings.end() ? 0ULL : life.weights.resource_address(found->second);
  };
  kn::Addresses result;
  result.weight = address;
  result.activations = measuring ? 0 : life.node.activations().base;
  result.activation_bytes = kActivation;
  result.activation_alignment = 256;
  result.weight_alignment = [address](const ir::WeightRef& ref, fm::PartRole role) {
    const auto actual = address(ref, role);
    return actual == 0 ? 0ULL : std::gcd(256ULL, actual);
  };
  return result;
}

en::Status CheckProgram(const SpanCase& item, const kn::StepProgram& program, std::size_t index) {
  if (program.inputs().size() != 1 || program.outputs().size() != 1 ||
      program.inputs()[0].kind != kn::InputKind::kStepBytes || program.inputs()[0].segment != 0 ||
      program.outputs()[0].segment != 0 || program.inputs()[0].bytes != item.input.size() * 4 ||
      program.outputs()[0].bytes != (index == 0 ? 18432ULL : 16384ULL) ||
      program.scratch_bytes() > kActivation || program.pool_bytes() > kPool ||
      program.host_bytes() > kProgram || program.launches() > (index == 0 ? 8U : 1024U) ||
      !program.capturable() || program.routed())
    return Error("spatial program ownership, complete ports or paid envelope differ");
  if (!program.bound()) return {};
  const auto& bound = *program.bound();
  if (bound.size() > 1024) return Error("bounded selected implementation inventory");
  std::size_t conv = 0, tiled = 0, pointwise = 0, norm = 0, softmax = 0, products = 0;
  for (std::size_t i = 0; i < bound.size(); ++i) {
    conv += bound.at(i).name == "ggml.conv2d.f32";
    // The GB10 takes the tiled convolution at the 32 x 32 stages (NORMW-7).
    tiled += bound.at(i).name == "ggml.conv2d.tiled_f32";
    // Every 1x1 convolution is llmp.image.conv1x1's.
    pointwise += bound.at(i).name == "llmp.image.conv1x1";
    // Every product launch: GGML's and ours (llmp.mul_mat.*, and
    // llmp.mul_mat_transposed_w, the transposed-weight GEMV a product may select).
    products += bound.at(i).name.starts_with("ggml.mul_mat") ||
                bound.at(i).name.starts_with("llmp.mul_mat");
    // Every channel norm is the planner's spatial_channel_norm.
    norm += bound.at(i).name == "llmp.image.spatial_channel_norm";
    if (bound.at(i).name == "ggml.l2_norm") return Error("a primitive channel norm remains");
    softmax += bound.at(i).name == "ggml.soft_max";
  }
  if (products != (index == 0 ? 0U : 2U) || (index == 0 && tiled != 0) ||
      conv + tiled != (index == 0 ? 1U : 40U) || pointwise != (index == 0 ? 1U : 6U) ||
      norm != (index == 0 ? 0U : 36U) || softmax != (index == 0 ? 0U : 1U))
    return Error(std::format(
        "complete actual decoder primitive selection: index={} products={} conv={} tiled={} "
        "pointwise={} norm={} softmax={}",
        index, products, conv, tiled, pointwise, norm, softmax));

  return {};
}

en::Status SetupFixture(Lifetime& life, const std::filesystem::path& path) {
  auto available = llmp::platform::AvailableMemoryBytes();
  if (!available || *available < (9ULL << 30U) + (6ULL << 30U)) return Error("physical headroom");
  if (auto r = life.node.Open(); !r) return r;
  life.opened = true;
  life.node.SetHostFloor(0);
  auto paid = en::ExecutionMetadataAllowance::Admit(life.node.catalog(), life.node.domain(),
                                                    kMetadata, *available, 6ULL << 30U);
  if (!paid) return Error(paid.error());
  life.paid = *paid;
  if (!life.paid->Charge(kCompilerAndOwner - kNativeConstruction))
    return Error("preconstruction payment");
  std::error_code ec;
  // manifest.json and index.json are only bounded (a re-import changes them
  // under the same ID): ample headroom over the measured 1,375 and 104,875
  // bytes (the VAE with its encoder, P7a's edits), below
  // artifact::kMaxManifestBytes and far below kMetadata.
  if (std::filesystem::file_size(path / "manifest.json", ec) > 64 * 1024 || ec ||
      std::filesystem::file_size(path / "index.json", ec) > 256 * 1024 || ec)
    return Error("fixed metadata extent");
  if (auto r = life.weights.Open(path, {.expected_id = std::string(kArtifact)}); !r) return r;
  const auto& artifact = life.weights.artifact();
  // 226 resources: the decoder side's 128 (post_quant_conv with it) and the
  // encoder side's 98 (quant_conv with it), which P7a's edits read.
  if (artifact.resources().size() != 226 || artifact.groups().size() != 6 ||
      artifact.shards().size() != 1 || artifact.format_version() != 1)
    return Error("opened VAE inventory");
  const auto tensors = mo::VaeDecoderTensors(::llmp::test_support::QwenImageProfile().vae,
                                             ::llmp::test_support::QwenImageNames().vae);
  auto bound = mo::BindImageComponent(tensors, "AutoencoderKLQwenImage21", artifact);
  if (!bound) return Error(bound.error());
  auto source = sp::SourceOf(artifact);
  if (!source) return Error(source.error());
  if (source->tensors.size() != 226) return Error("fixed source tensor metadata");
  if (tensors.size() != 128 || bound->size() != 128) return Error("decoder source inventory");
  std::vector<en::GroupPlace> groups(6, en::GroupPlace::kNone);
  std::vector<co::BoundTensor> decoder_tensors;
  decoder_tensors.reserve(128);
  std::uint64_t source_bytes = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto id = bound->at(i);
    const auto placement = artifact.ResourcePlacement(id);
    if (!placement) return Error("decoder source placement");
    source_bytes += placement->bytes.value();
    life.resource_ids.push_back(id);
    life.resource_bytes.push_back(placement->bytes.value());
    groups.at(placement->group) = en::GroupPlace::kDevice;
    const auto found = std::ranges::find(source->tensors, tensors[i].name, &co::BoundTensor::name);
    if (found == source->tensors.end()) return Error("exact decoder source format");
    decoder_tensors.push_back(*found);
  }
  if (source_bytes != kTotalWeightBytes) return Error("complete source extent");
  std::uint64_t offset = kWeightOffset;
  for (std::size_t i = 0; i < kNames.size(); ++i) {
    const auto id = artifact.FindResource(kNames[i]);
    if (!id) return Error("reference source role missing");
    const auto placement = artifact.ResourcePlacement(*id);
    if (!placement || placement->bytes.value() != kWeightBytes[i])
      return Error("reference source extent");
    life.reference_ids[i] = *id;
    life.host_offsets[i] = offset;
    offset += kWeightBytes[i];
  }
  if (offset != kWeightOffset + kReferenceWeightBytes || offset > kPinned)
    return Error("bounded reference source layout");
  if (auto r = life.weights.Reserve(life.node, groups, {}); !r) return r;
  // Whole groups: since the P7a re-import the VAE's groups that hold
  // the decoder also hold encoder tensors (312,475,648 bytes, 149 extents more).
  if (life.weights.bytes() != 1329594368ULL || life.weights.host_bytes() != 0 ||
      life.weights.extents().size() != 634)
    return Error(std::format("reserved source page geometry: {} bytes, {} extents",
                             life.weights.bytes(), life.weights.extents().size()));

  const auto steps = mo::VaeDecoderPlan(::llmp::test_support::QwenImageProfile().vae, 2, 2);
  if (steps.size() != 113) return Error("complete first-frame source plan");
  const std::array<std::span<const co::BoundTensor>, 1> tables{decoder_tensors};
  for (std::size_t i = 0; i < 2; ++i) {
    auto& item = life.cases[i];
    std::vector<sp::GraphLink> links;
    // The actual decoder (the VAE recipe's stage): its first two
    // convolutions, then the whole of it.
    auto decoder =
        ::llmp::test_support::QwenImageDecoderGraph(::llmp::test_support::QwenImageProfile(), 2, 2);
    if (!decoder) return Error(decoder.error());
    if (i == 0) {
      auto mapped = ::llmp::test_support::SelectStage(*decoder, {.values = {1, 2}});
      if (!mapped) return Error(mapped.error());
      item.spec = std::move(mapped->spec);
    } else {
      item.spec = std::move(decoder->spec);
      links = std::move(decoder->links);
      if (links.size() != 109) return Error("complete source composition");
    }
    item.shape = {2, 2, 64, 1};
    const std::array owners{co::SpatialOwner{0, item.shape}};
    const auto paid_before = life.paid->used();
    auto graph =
        co::BuildSpatialStep(item.spec, tables, owners,
                             {[paid = life.paid](std::uint64_t n) { return paid->Charge(n); },
                              [paid = life.paid](std::uint64_t n) { paid->Release(n); }},
                             {.links = links, .reference_buffers = i == 0});
    if (!graph) return Error(graph.error());
    if (graph->metadata_bytes() == 0 ||
        life.paid->used() - paid_before != graph->retained_bytes() + graph->reference_bytes())
      return Error("complete spatial compiler metadata payment");
    if (graph->graph().nodes().size() > 749 || graph->graph().tensor_count() > 1498 ||
        graph->weights().size() != (i == 0 ? 4U : 128U) ||
        (i == 1 && graph->reference_bytes() != 0))
      return Error("fixed spatial compiler inventory");
    item.graph.emplace(std::move(*graph));
    for (const auto& weight : item.graph->weights()) {
      if (weight.parts.size() != 1 ||
          item.graph->graph().tensor(weight.tensor).format.encoding != fm::Encoding::kF32)
        return Error("resident source format");
      const auto& [name, role] = weight.parts[0];
      const auto id = artifact.FindResource(name);
      if (!id || std::ranges::find(life.resource_ids, *id) == life.resource_ids.end() ||
          !item.bindings.emplace(std::pair{weight.ref, role}, *id).second)
        return Error("complete component weight binding");
    }
    item.input.resize(256);
    for (std::size_t n = 0; n < item.input.size(); ++n)
      item.input[n] = static_cast<float>(static_cast<int>((n * 17 + 3) % 257) - 128) / 128.F;
  }
  if (auto r = life.kernels.Create(); !r) return r;
  if (life.kernels->library_workspace_bytes() > 64 * kMiB) return Error("handle workspace");
  if (auto r = life.kernels->FundConstruction(
          [paid = life.paid](std::uint64_t n) { return paid->Charge(n); },
          [paid = life.paid](std::uint64_t n) { paid->Release(n); });
      !r)
    return r;
  if (auto r = life.kernels->Declare(
          {}, [paid = life.paid](std::uint64_t n) { return paid->Charge(n); },
          [paid = life.paid](std::uint64_t n) { paid->Release(n); });
      !r)
    return Error(r.error());
  if (auto r = life.kernels.Bind("spatial qualified"); !r) return r;
  const auto owned = life.kernels->Backend();
  if (!owned.owner || !owned.owner->Ready()) return Error("owned backend readiness");
  const auto& table = owned.owner->backend();
  for (std::size_t i = 0; i < 2; ++i) {
    auto& item = life.cases[i];
    en::GraphBuildIO io{item.graph->graph(), item.graph->graph().inputs(),
                        item.graph->graph().outputs(), item.graph->weights()};
    const auto addresses = Addresses(life, item, true);
    auto measured = en::BuildComponentProgram(
        io, table, {}, addresses,
        {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
         .written = table.written,
         .within = table.within,
         .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end())});
    if (!measured) return Error(measured.error());
    if (auto r = CheckProgram(item, **measured, i); !r) return r;
  }
  if (auto r = life.node.MapWorkspace(kActivation, kPool); !r) return r;
  auto launch = life.kernels->Launch({life.node.pool().base, Bytes(life.node.pool().bytes)},
                                     /*allow_lanes=*/false);
  if (!launch) return Error(launch.error());
  life.launch = std::move(*launch);
  auto host = life.kernels.Pinned(kPinned);
  if (!host) return Error(host.error());
  life.host = static_cast<std::byte*>(*host);
  life.step_runs.SetStaging(life.host, 2 * kMiB);
  life.step_runs.SetLaunch(life.launch.get());
  for (std::size_t i = 0; i < 2; ++i) {
    auto& item = life.cases[i];
    en::GraphBuildIO io{item.graph->graph(), item.graph->graph().inputs(),
                        item.graph->graph().outputs(), item.graph->weights()};
    const auto addresses = Addresses(life, item, false);
    auto program = en::BuildComponentProgram(
        io, table, {}, addresses,
        {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
         .written = table.written,
         .within = table.within,
         .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end())});
    if (!program) return Error(program.error());
    if (auto r = CheckProgram(item, **program, i); !r) return r;
    // The enclosing compiler/owner charge already prepays two retained
    // kProgram slots. Transfer only after that real bound has been checked.
    (*program)->ConstructionPaid();
    item.program = std::move(*program);
    if (auto r = item.program->Bind(*life.launch); !r) return Error(r.error().detail);
    if (!item.program->bound()) return Error("actual program did not bind");
    if (auto r = CheckProgram(item, *item.program, i); !r) return r;
  }
  if (auto r = life.node.Start(Bytes(kDomain)); !r) return r;
  if (auto r = life.weights.Register(life.node, 0); !r) return r;
  // Closure construction remains before Run: no live catalog read off
  // scheduler.
  std::vector<ca::ExtentId> extents = life.kernels.extents();
  const auto append = [&](const auto& more) {
    extents.insert(extents.end(), more.begin(), more.end());
  };
  append(life.node.activations().extents);
  append(life.node.pool().extents);
  std::vector<ca::ExtentId> selected;
  for (std::size_t i = 0; i < life.resource_ids.size(); ++i) {
    std::array<ca::ExtentId, 32> pages{};
    auto count = life.weights.ExtentsTouching(life.weights.resource_address(life.resource_ids[i]),
                                              life.resource_bytes[i], pages);
    if (!count) return Error(count.error());
    selected.insert(selected.end(), pages.begin(),
                    pages.begin() + static_cast<std::ptrdiff_t>(*count));
  }
  std::ranges::sort(selected);
  selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
  // The decoder's pages alone: 486 of the 634 its groups reserve (the
  // encoder's tensors share those groups since the P7a re-import, and one
  // decoder tensor now straddles one more page boundary).
  if (selected.size() != 486)
    return Error(std::format("selected source-page closure: {}", selected.size()));
  life.selected_pages = selected.size();
  append(selected);
  auto closure = life.node.catalog().ClosureOfExtents(extents);
  if (!closure) return Error("complete runtime/source closure");
  life.closure = std::move(*closure);
  life.node.Run();
  return {};
}

std::span<const float> WeightValues(const Lifetime& life, std::string_view name) {
  const auto found = std::ranges::find(kNames, name);
  if (found == kNames.end()) return {};
  const auto i = static_cast<std::size_t>(found - kNames.begin());
  return {reinterpret_cast<const float*>(life.host + life.host_offsets[i]), kWeightBytes[i] / 4};
}

en::Status Reference(Lifetime& life, SpanCase& item) {
  auto instances = co::InstancesOf(item.spec, 0);
  if (!instances) return Error(instances.error());
  item.reference.assign(item.input.begin(), item.input.end());
  auto shape = item.shape;
  double error = 0;
  for (std::size_t i = 0; i < instances->layers[0].size(); ++i) {
    const auto& instance = instances->layers[0][i];
    const auto& source = item.spec.stages[0].layers[0].components[i];
    std::span<const float> kernel, bias;
    if (source.kind == "conv.spatial") {
      for (const auto& binding : source.weights) {
        if (binding.role == "kernel") kernel = WeightValues(life, binding.tensor);
        if (binding.role == "bias") bias = WeightValues(life, binding.tensor);
      }
      if (kernel.empty() || bias.empty()) return Error("reference source roles");
      const auto terms = kernel.size() / bias.size();
      double sum_abs = 0, max_bias = 0, max_input = 0, max_weight = 0;
      for (const auto value : item.reference) max_input = std::max(max_input, std::abs(value));
      for (std::size_t c = 0; c < bias.size(); ++c) {
        double sum = 0;
        for (std::size_t k = 0; k < terms; ++k) {
          const auto magnitude = std::abs(static_cast<double>(kernel[c * terms + k]));
          sum += magnitude;
          max_weight = std::max(max_weight, magnitude);
        }
        sum_abs = std::max(sum_abs, sum);
        max_bias = std::max(max_bias, std::abs(static_cast<double>(bias[c])));
      }
      // FP32 separate multiply/add is conservative for fused FMA too. Include
      // F64 oracle roundoff and subnormal flushing, no historical bit target.
      const double n = static_cast<double>(2 * terms + 2);
      const double gamma = (n * 0x1p-24) / (1 - n * 0x1p-24) * (1 + n * 0x1p-50);
      const bool pointwise =
          instance.params.Int("kernel") == 1 && instance.params.Int("padding") == 0;
      // The shared F32 product can round both MMA multiplicands to TF32;
      // allow a full TF32 ULP without assuming its rounding mode.
      const double product_round =
          pointwise ? (2 * 0x1p-10 + 0x1p-20) * (max_input + error) * sum_abs : 0;
      error = error * sum_abs + product_round +
              gamma * ((max_input + error) * sum_abs + product_round + max_bias) +
              n * 0x1p-126 * (1 + max_input + error + max_weight) +
              n * 0x1p-52 * (max_input * sum_abs + max_bias);
    }
    co::SpatialRefIO ref{instance, shape, item.reference, kernel, bias, {}};
    if (auto r = co::RunSpatialReference(ref); !r) return Error(r.error());
    auto next = co::InferSpatialShape(instance, shape);
    if (!next) return Error(next.error());
    shape = *next;
    item.reference = std::move(ref.output);
  }
  if (!std::isfinite(error) || error < 0) return Error("nonfinite arithmetic enclosure");
  item.error_enclosure = error;
  return {};
}

en::Status Execute(Lifetime& life) {
  return life.node.WithRequest(0, life.closure, "actual spatial parts", [&]() -> en::Status {
    for (std::size_t i = 0; i < kNames.size(); ++i) {
      if (auto r =
              life.node.Copy(0, life.closure, life.weights.resource_address(life.reference_ids[i]),
                             life.host + life.host_offsets[i], kWeightBytes[i], true,
                             "completed source reference copy");
          !r)
        return r;
      const auto values = WeightValues(life, kNames[i]);
      if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value); }))
        return Error("nonfinite source weights");
    }
    for (std::size_t i = 0; i < 2; ++i) {
      auto& item = life.cases[i];
      if (i == 0) {
        if (auto r = Reference(life, item); !r) return r;
      }
      auto coverage = life.node.Call(
          [&]() -> en::Status {
            en::Coverage result;
            en::CheckCoverage(life.node, 0, item.program->tensors(), "actual spatial", result);
            return result.violations ? Error(result.first_violation) : en::Status{};
          },
          "spatial catalog coverage");
      if (!coverage) return coverage;
      for (std::size_t repeat = 0; repeat < 3; ++repeat) {
        auto copies = life.step_runs.Stage(
            item.program->inputs(),
            [&](std::size_t slot, std::span<std::byte> out) -> en::Status {
              if (slot != 0 || out.size() != item.input.size() * 4)
                return Error("input slot extent");
              std::memcpy(out.data(), item.input.data(), out.size());
              return {};
            },
            0);
        if (!copies) return Error(copies.error());
        const auto& output = item.program->outputs()[0];
        const std::array<en::RunCopy, 1> outputs{{{en::support::Address(life.host + kOutputOffset),
                                                   output.device_address, output.bytes}}};
        en::StepQueued queued;
        const auto begin = std::chrono::steady_clock::now();
        auto ran = life.node.Job(
            life.closure,
            [&](llmp::providers::NativeStream native) {
              queued = life.step_runs.Queue(item.runs, *copies, {}, *item.program, outputs,
                                            item.runs.CaptureDue(true), life.stats, native);
              if (queued.result) return sc::JobResult::kQueued;
              return queued.before || queued.result.error().error == kn::StepError::kUnknown
                         ? sc::JobResult::kUnknown
                         : sc::JobResult::kNotStarted;
            },
            "spatial eager capture replay", 0);
        item.elapsed_ns[repeat] =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - begin)
                                           .count());
        if (!ran) return ran;
        if (!queued.result) return Error(queued.result.error().detail);
        const auto expected = repeat == 0   ? en::RunPath::kEager
                              : repeat == 1 ? en::RunPath::kCaptured
                                            : en::RunPath::kReplayed;
        if (queued.path != expected) return Error("required actual capture/replay path");
        en::Count(life.stats, queued.path);
        const auto actual =
            std::span(reinterpret_cast<const float*>(life.host + kOutputOffset), output.bytes / 4);
        if (actual.size() != (i == 0 ? 4608U : 4096U)) return Error("complete output extent");
        double max_error = 0, squared = 0;
        if (i == 0 && actual.size() != item.reference.size())
          return Error("local reference extent");
        for (std::size_t j = 0; j < actual.size(); ++j) {
          if (!std::isfinite(actual[j])) return Error("nonfinite complete output");
          if (i != 0) continue;  // No global quality claim from a missing full-model oracle.
          if (!std::isfinite(item.reference[j])) return Error("nonfinite local reference");
          const double difference = std::abs(static_cast<double>(actual[j]) - item.reference[j]);
          max_error = std::max(max_error, difference);
          squared += difference * difference;
        }
        if (i == 0 && max_error > item.error_enclosure)
          return Error("local FP32 source arithmetic error enclosure");
        const auto sha = Hash(std::as_bytes(actual));
        if (repeat == 0)
          item.eager_hash = sha;
        else if (sha != item.eager_hash)
          return Error("same selected program replay differs");
        if (repeat == 0 && i == 0) {
          ::testing::Test::RecordProperty("span" + std::to_string(i) + "_max_error",
                                          std::format("{:.17g}", max_error));
          ::testing::Test::RecordProperty(
              "span" + std::to_string(i) + "_rms_error",
              std::format("{:.17g}", std::sqrt(squared / static_cast<double>(actual.size()))));
          ::testing::Test::RecordProperty("span" + std::to_string(i) + "_enclosure",
                                          std::format("{:.17g}", item.error_enclosure));
        }
      }
    }
    return {};
  });
}

TEST(ImageWholeVaeGpuTest, CompleteFirstFrameUsesSharedProgramsAndCompletedReplay) {
  const auto path = llmp::test_support::QwenImagePublished(kArtifact);
  std::unique_ptr<Lifetime, Retire> life(new Lifetime);
  auto setup = SetupFixture(*life, path);
  ASSERT_TRUE(setup) << Failed(setup).value_or("");
  auto ran = Execute(*life);
  ASSERT_TRUE(ran) << Failed(ran).value_or("");
  EXPECT_EQ(life->stats.eager, 2U);
  EXPECT_EQ(life->stats.captured, 2U);
  EXPECT_EQ(life->stats.replayed, 2U);
  EXPECT_EQ(life->stats.refused, 0U);
  RecordProperty("actual_source_bytes", std::to_string(kTotalWeightBytes));
  RecordProperty("selected_pages", std::to_string(life->selected_pages));
  RecordProperty("complete_output_values", "8704");
  RecordProperty("whole_output_values", "4096");
  RecordProperty("reference_output_values", "4608");
  RecordProperty("decoder_source_parts", "128");
  RecordProperty("reserved_weight_bytes", "1017118720");
  RecordProperty("selected_weight_page_bytes", "1017118720");
  RecordProperty("whole_compiler_metadata_bytes",
                 std::to_string(life->cases[1].graph->metadata_bytes()));
  RecordProperty("reference_source_bytes", std::to_string(kReferenceWeightBytes));
  RecordProperty("eager", std::to_string(life->stats.eager));
  RecordProperty("captured", std::to_string(life->stats.captured));
  RecordProperty("replayed", std::to_string(life->stats.replayed));
  RecordProperty("capture_refused", std::to_string(life->stats.refused));
  for (std::size_t i = 0; i < kNames.size(); ++i) {
    const auto values = WeightValues(*life, kNames[i]);
    RecordProperty("source_part" + std::to_string(i) + "_sha", Hash(std::as_bytes(values)));
  }
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& item = life->cases[i];
    RecordProperty("span" + std::to_string(i) + "_plan",
                   llmp::base::ToHex(item.program->bound()->identity()));
    std::string implementations;
    for (std::size_t op = 0; op < item.program->bound()->size(); ++op)
      implementations += item.program->bound()->at(op).name + ",";
    ASSERT_LE(implementations.size(), 64U * 1024U);
    RecordProperty("span" + std::to_string(i) + "_implementations", implementations);
    std::string parameters;
    for (const auto n : item.graph->parameters()) parameters += std::to_string(n) + ",";
    ASSERT_LE(parameters.size(), 64U * 1024U);
    RecordProperty("span" + std::to_string(i) + "_parameters", parameters);
    RecordProperty("span" + std::to_string(i) + "_input_sha",
                   Hash(std::as_bytes(std::span(item.input))));
    RecordProperty("span" + std::to_string(i) + "_sha", life->cases[i].eager_hash);
    for (std::size_t j = 0; j < 3; ++j)
      RecordProperty("span" + std::to_string(i) + "_step" + std::to_string(j) + "_ns",
                     std::to_string(life->cases[i].elapsed_ns[j]));
  }
  auto retired = life->Retire();
  ASSERT_TRUE(retired) << Failed(retired).value_or("");
}

TEST(Ltx25VaeGpuTest, MatchesDiffusersOracle) {
  const char* vae_env =
      std::getenv("LLMP_TEST_LTX25_VAE_ARTIFACT");                // NOLINT(concurrency-mt-unsafe)
  const char* lat_env = std::getenv("LLMP_TEST_LTX25_LATENTS");   // NOLINT(concurrency-mt-unsafe)
  const char* ref_env = std::getenv("LLMP_TEST_LTX25_REF_RGB8");  // NOLINT(concurrency-mt-unsafe)
  if (!vae_env || !vae_env[0] || !lat_env || !lat_env[0] || !ref_env || !ref_env[0]) {
    GTEST_SKIP() << "LTX-2.5 VAE oracle env vars not set";
  }
  const std::filesystem::path art_path(vae_env);
  std::ifstream lat_f(lat_env, std::ios::binary);
  std::ifstream ref_f(ref_env, std::ios::binary);
  ASSERT_TRUE(lat_f) << "cannot open " << lat_env;
  ASSERT_TRUE(ref_f) << "cannot open " << ref_env;
  std::string lat_str((std::istreambuf_iterator<char>(lat_f)), std::istreambuf_iterator<char>());
  std::vector<std::uint8_t> ref_rgb((std::istreambuf_iterator<char>(ref_f)),
                                    std::istreambuf_iterator<char>());
  ASSERT_EQ(lat_str.size(), 128U * 128U * 4U);
  ASSERT_EQ(ref_rgb.size(), 9U * 256U * 256U * 3U);

  std::unique_ptr<Lifetime, Retire> life(new Lifetime);
  ASSERT_TRUE(life->node.Open());
  life->opened = true;
  life->node.SetHostFloor(0);
  auto avail = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(avail);
  auto paid = en::ExecutionMetadataAllowance::Admit(life->node.catalog(), life->node.domain(),
                                                    512 * kMiB, *avail, 1ULL << 30U);
  ASSERT_TRUE(paid) << paid.error();
  life->paid = *paid;
  ASSERT_TRUE(life->weights.Open(art_path, {}));
  const auto& artifact = life->weights.artifact();
  auto stored = sp::StoredSpec(artifact);
  ASSERT_TRUE(stored) << stored.error();
  // Support both legacy decoder-only and combined encoder+decoder VAE artifacts.
  sp::ModelSpec dec_spec = *stored;
  {
    const auto& st = stored->stages[0];
    std::vector<const sp::ComponentRef*> flat;
    for (const auto& layer : st.layers)
      for (const auto& c : layer.components) flat.push_back(&c);
    std::size_t split = 0;
    for (; split < flat.size(); ++split) {
      if (flat[split]->kind == "reshape.spatial") break;
    }
    if (split > 0 && split < flat.size()) {
      dec_spec = sp::ModelSpec{.pipeline = sp::PipelineKind::kImage};
      sp::Stage dec_st{.name = "vae", .role = sp::StageRole::kVae, .artifact = 0};
      dec_st.stream = st.stream;
      dec_st.folds = st.folds;
      sp::Layer dec_layer;
      const auto split_u16 = static_cast<std::uint16_t>(split);
      auto remap = [split_u16](std::uint16_t& v) {
        v = (v == split_u16) ? 0 : static_cast<std::uint16_t>(v - split_u16);
      };
      for (std::size_t i = split; i < flat.size(); ++i) {
        dec_layer.components.push_back(*flat[i]);
        sp::GraphLink lk = st.links[i];
        if (!lk.input_port) remap(lk.input);
        if (lk.auxiliary && !lk.auxiliary_port) remap(*lk.auxiliary);
        if (lk.carry && !lk.carry_port) remap(*lk.carry);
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
      dec_spec.stages.push_back(std::move(dec_st));
    }
  }
  const std::array<sp::StageScalar, 2> scalars{{{"latent_height", 8}, {"latent_width", 8}}};
  auto bound_spec = sp::BindStageScalars(dec_spec, scalars);
  ASSERT_TRUE(bound_spec) << bound_spec.error();
  auto source = sp::SourceOf(artifact);
  ASSERT_TRUE(source) << source.error();
  const std::array<std::span<const co::BoundTensor>, 1> tables{source->tensors};
  const std::array<co::SpatialOwner, 1> owners{{{0, {1, 128, 128, 1}}}};
  auto graph = co::BuildSpatialStep(*bound_spec, tables, owners,
                                    {[p = life->paid](std::uint64_t n) { return p->Charge(n); },
                                     [p = life->paid](std::uint64_t n) { p->Release(n); }},
                                    {.links = bound_spec->stages[0].links,
                                     .reference_buffers = false,
                                     .input_encoding = fm::Encoding::kF32,
                                     .exports = bound_spec->stages[0].exports});
  ASSERT_TRUE(graph) << graph.error();
  life->cases[0].graph.emplace(std::move(*graph));

  std::vector<en::GroupPlace> groups(artifact.groups().size(), en::GroupPlace::kDevice);
  ASSERT_TRUE(life->weights.Reserve(life->node, groups, {}));
  for (const auto& w : life->cases[0].graph->weights()) {
    for (const auto& [pname, ppart] : w.parts) {
      auto id = artifact.FindResource(pname);
      ASSERT_TRUE(id) << "missing resource " << pname;
      life->cases[0].bindings[{w.ref, ppart}] = *id;
    }
  }
  ASSERT_TRUE(life->kernels.Create());
  ASSERT_TRUE(
      life->kernels->FundConstruction([p = life->paid](std::uint64_t n) { return p->Charge(n); },
                                      [p = life->paid](std::uint64_t n) { p->Release(n); }));
  ASSERT_TRUE(life->kernels->Declare(
      {}, [p = life->paid](std::uint64_t n) { return p->Charge(n); },
      [p = life->paid](std::uint64_t n) { p->Release(n); }));
  ASSERT_TRUE(life->kernels.Bind("ltx25 vae"));
  const auto owned = life->kernels->Backend();
  ASSERT_TRUE(owned.owner && owned.owner->Ready());
  const auto& table = owned.owner->backend();
  constexpr std::uint64_t kLtxAct = 512 * kMiB;
  constexpr std::uint64_t kLtxPool = 128 * kMiB;
  ASSERT_TRUE(life->node.MapWorkspace(kLtxAct, kLtxPool));
  auto launch = life->kernels->Launch({life->node.pool().base, Bytes(life->node.pool().bytes)},
                                      /*allow_lanes=*/false);
  ASSERT_TRUE(launch) << launch.error();
  life->launch = std::move(*launch);
  auto host = life->kernels.Pinned(16 * kMiB);
  ASSERT_TRUE(host) << host.error();
  life->host = static_cast<std::byte*>(*host);
  life->step_runs.SetStaging(life->host, 4 * kMiB);
  life->step_runs.SetLaunch(life->launch.get());

  auto& item = life->cases[0];
  en::GraphBuildIO io{item.graph->graph(), item.graph->graph().inputs(),
                      item.graph->graph().outputs(), item.graph->weights()};
  kn::Addresses addresses = Addresses(*life, item, false);
  addresses.activation_bytes = kLtxAct;
  auto program = en::BuildComponentProgram(
      io, table, {}, addresses,
      {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
       .written = table.written,
       .within = table.within,
       .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end())});
  ASSERT_TRUE(program) << program.error();
  (*program)->ConstructionPaid();
  item.program = std::move(*program);
  ASSERT_TRUE(item.program->Bind(*life->launch));
  ASSERT_TRUE(life->node.Start(Bytes(4ULL << 30U)));
  ASSERT_TRUE(life->weights.Register(life->node, 0));

  std::vector<ca::ExtentId> extents = life->kernels.extents();
  extents.insert(extents.end(), life->node.activations().extents.begin(),
                 life->node.activations().extents.end());
  extents.insert(extents.end(), life->node.pool().extents.begin(), life->node.pool().extents.end());
  const auto wext = life->weights.extents();
  extents.insert(extents.end(), wext.begin(), wext.end());
  std::ranges::sort(extents);
  extents.erase(std::unique(extents.begin(), extents.end()), extents.end());
  auto closure = life->node.catalog().ClosureOfExtents(extents);
  ASSERT_TRUE(closure);
  life->closure = std::move(*closure);
  life->node.Run();

  const std::uint64_t out_off = 4 * kMiB;
  auto ran = life->node.WithRequest(0, life->closure, "ltx25 vae", [&]() -> en::Status {
    auto copies = life->step_runs.Stage(
        item.program->inputs(),
        [&](std::size_t slot, std::span<std::byte> out) -> en::Status {
          if (slot != 0 || out.size() != lat_str.size()) return Error("slot mismatch");
          std::memcpy(out.data(), lat_str.data(), out.size());
          return {};
        },
        0);
    if (!copies) return Error(copies.error());
    const auto& output = item.program->outputs()[0];
    const std::array<en::RunCopy, 1> outputs{
        {{en::support::Address(life->host + out_off), output.device_address, output.bytes}}};
    en::StepQueued queued;
    auto j = life->node.Job(
        life->closure,
        [&](llmp::providers::NativeStream native) {
          queued = life->step_runs.Queue(item.runs, *copies, {}, *item.program, outputs, false,
                                         life->stats, native);
          return queued.result ? sc::JobResult::kQueued : sc::JobResult::kNotStarted;
        },
        "ltx25 vae run", 0);
    if (!j) return j;
    if (!queued.result) return Error(queued.result.error().detail);
    return {};
  });
  ASSERT_TRUE(ran) << ran.error();

  const auto& output = item.program->outputs()[0];
  ASSERT_EQ(output.bytes, 9U * 256U * 256U * 3U * 4U);
  const auto actual =
      std::span(reinterpret_cast<const float*>(life->host + out_off), output.bytes / 4);
  const auto got_rgb = mo::Ltx25WhcnToRgb8(actual, 256, 256, 9);
  const std::size_t frame_bytes = 256U * 256U * 3U;
  double min_psnr = INFINITY, sum_psnr = 0.0, min_cos = 1.0;
  for (std::uint32_t f = 0; f < 9; ++f) {
    const std::size_t off = f * frame_bytes;
    double sq = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < frame_bytes; ++i) {
      const double g = got_rgb[off + i];
      const double r = ref_rgb[off + i];
      const double d = g - r;
      sq += d * d;
      dot += g * r;
      ng += g * g;
      nr += r * r;
    }
    const double mse = sq / static_cast<double>(frame_bytes);
    const double psnr = mse == 0.0 ? INFINITY : 10.0 * std::log10(255.0 * 255.0 / mse);
    const double cos = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
    min_psnr = std::min(min_psnr, psnr);
    min_cos = std::min(min_cos, cos);
    sum_psnr += psnr;
    std::fprintf(stderr, "  VAE frame %u: PSNR=%.2f dB cos=%.6f\n", f, psnr, cos);
  }
  std::fprintf(stderr, "LTX-2.5 VAE-only vs diffusers: mean PSNR=%.2f dB (min=%.2f) min_cos=%.6f\n",
               sum_psnr / 9.0, min_psnr, min_cos);
  EXPECT_GE(min_psnr, 25.0);
  EXPECT_GE(min_cos, 0.995);
  auto retired = life->Retire();
  ASSERT_TRUE(retired) << Failed(retired).value_or("");
}

TEST(Ltx25VaeGpuTest, EncoderMatchesDiffusersOracle) {
  const char* vae_env =
      std::getenv("LLMP_TEST_LTX25_VAE_ARTIFACT");  // NOLINT(concurrency-mt-unsafe)
  const char* img_env =
      std::getenv("LLMP_TEST_LTX25_ENC_IMG_F32");  // NOLINT(concurrency-mt-unsafe)
  const char* ref_env =
      std::getenv("LLMP_TEST_LTX25_ENC_REF_F32");  // NOLINT(concurrency-mt-unsafe)
  if (!vae_env || !vae_env[0] || !img_env || !img_env[0] || !ref_env || !ref_env[0]) {
    GTEST_SKIP() << "LTX-2.5 VAE encoder oracle env vars not set";
  }
  const std::filesystem::path art_path(vae_env);
  std::ifstream img_f(img_env, std::ios::binary);
  std::ifstream ref_f(ref_env, std::ios::binary);
  ASSERT_TRUE(img_f) << "cannot open " << img_env;
  ASSERT_TRUE(ref_f) << "cannot open " << ref_env;
  std::string img_str((std::istreambuf_iterator<char>(img_f)), std::istreambuf_iterator<char>());
  std::string ref_str((std::istreambuf_iterator<char>(ref_f)), std::istreambuf_iterator<char>());
  ASSERT_EQ(img_str.size(), 256U * 256U * 3U * 4U);
  ASSERT_EQ(ref_str.size(), 8U * 8U * 128U * 4U);

  std::unique_ptr<Lifetime, Retire> life(new Lifetime);
  ASSERT_TRUE(life->node.Open());
  life->opened = true;
  life->node.SetHostFloor(0);
  auto avail = llmp::platform::AvailableMemoryBytes();
  ASSERT_TRUE(avail);
  auto paid = en::ExecutionMetadataAllowance::Admit(life->node.catalog(), life->node.domain(),
                                                    512 * kMiB, *avail, 1ULL << 30U);
  ASSERT_TRUE(paid) << paid.error();
  life->paid = *paid;
  ASSERT_TRUE(life->weights.Open(art_path, {}));
  const auto& artifact = life->weights.artifact();
  auto stored = sp::StoredSpec(artifact);
  ASSERT_TRUE(stored) << stored.error();

  // Extract encoder prefix up to vae.unpack (reshape.spatial).
  const auto& st = stored->stages[0];
  std::vector<const sp::ComponentRef*> flat;
  for (const auto& layer : st.layers)
    for (const auto& c : layer.components) flat.push_back(&c);
  std::size_t split = 0;
  for (; split < flat.size(); ++split) {
    if (flat[split]->kind == "reshape.spatial") break;
  }
  ASSERT_GT(split, 0U) << "VAE artifact lacks encoder stage";
  ASSERT_LT(split, flat.size());

  sp::ModelSpec enc_spec{.pipeline = sp::PipelineKind::kImage};
  sp::Stage enc_st{.name = "vae_encoder", .role = sp::StageRole::kVae, .artifact = 0};
  enc_st.stream = st.stream;
  enc_st.folds = st.folds;
  sp::Layer enc_layer;
  for (std::size_t i = 0; i < split; ++i) {
    enc_layer.components.push_back(*flat[i]);
    enc_st.links.push_back(st.links[i]);
  }
  enc_st.layers.push_back(std::move(enc_layer));
  enc_st.exports = {static_cast<std::uint16_t>(split)};
  enc_spec.stages.push_back(std::move(enc_st));

  auto source = sp::SourceOf(artifact);
  ASSERT_TRUE(source) << source.error();
  const std::array<std::span<const co::BoundTensor>, 1> tables{source->tensors};
  const std::array<co::SpatialOwner, 1> owners{{{0, {256, 256, 3, 1}}}};
  auto graph = co::BuildSpatialStep(enc_spec, tables, owners,
                                    {[p = life->paid](std::uint64_t n) { return p->Charge(n); },
                                     [p = life->paid](std::uint64_t n) { p->Release(n); }},
                                    {.links = enc_spec.stages[0].links,
                                     .reference_buffers = false,
                                     .input_encoding = fm::Encoding::kF32,
                                     .exports = enc_spec.stages[0].exports});
  ASSERT_TRUE(graph) << graph.error();
  life->cases[0].graph.emplace(std::move(*graph));

  std::vector<en::GroupPlace> groups(artifact.groups().size(), en::GroupPlace::kDevice);
  ASSERT_TRUE(life->weights.Reserve(life->node, groups, {}));
  for (const auto& w : life->cases[0].graph->weights()) {
    for (const auto& [pname, ppart] : w.parts) {
      auto id = artifact.FindResource(pname);
      ASSERT_TRUE(id) << "missing resource " << pname;
      life->cases[0].bindings[{w.ref, ppart}] = *id;
    }
  }
  ASSERT_TRUE(life->kernels.Create());
  ASSERT_TRUE(
      life->kernels->FundConstruction([p = life->paid](std::uint64_t n) { return p->Charge(n); },
                                      [p = life->paid](std::uint64_t n) { p->Release(n); }));
  ASSERT_TRUE(life->kernels->Declare(
      {}, [p = life->paid](std::uint64_t n) { return p->Charge(n); },
      [p = life->paid](std::uint64_t n) { p->Release(n); }));
  ASSERT_TRUE(life->kernels.Bind("ltx25 vae enc"));
  const auto owned = life->kernels->Backend();
  ASSERT_TRUE(owned.owner && owned.owner->Ready());
  const auto& table = owned.owner->backend();
  constexpr std::uint64_t kLtxAct = 512 * kMiB;
  constexpr std::uint64_t kLtxPool = 128 * kMiB;
  ASSERT_TRUE(life->node.MapWorkspace(kLtxAct, kLtxPool));
  auto launch = life->kernels->Launch({life->node.pool().base, Bytes(life->node.pool().bytes)},
                                      /*allow_lanes=*/false);
  ASSERT_TRUE(launch) << launch.error();
  life->launch = std::move(*launch);
  auto host = life->kernels.Pinned(16 * kMiB);
  ASSERT_TRUE(host) << host.error();
  life->host = static_cast<std::byte*>(*host);
  life->step_runs.SetStaging(life->host, 4 * kMiB);
  life->step_runs.SetLaunch(life->launch.get());

  auto& item = life->cases[0];
  en::GraphBuildIO io{item.graph->graph(), item.graph->graph().inputs(),
                      item.graph->graph().outputs(), item.graph->weights()};
  kn::Addresses addresses = Addresses(*life, item, false);
  addresses.activation_bytes = kLtxAct;
  auto program = en::BuildComponentProgram(
      io, table, {}, addresses,
      {.staged = std::vector(io.inputs.begin(), io.inputs.end()),
       .written = table.written,
       .within = table.within,
       .alignment_staged = std::vector(io.inputs.begin(), io.inputs.end())});
  ASSERT_TRUE(program) << program.error();
  (*program)->ConstructionPaid();
  item.program = std::move(*program);
  ASSERT_TRUE(item.program->Bind(*life->launch));
  ASSERT_TRUE(life->node.Start(Bytes(4ULL << 30U)));
  ASSERT_TRUE(life->weights.Register(life->node, 0));

  std::vector<ca::ExtentId> extents = life->kernels.extents();
  extents.insert(extents.end(), life->node.activations().extents.begin(),
                 life->node.activations().extents.end());
  extents.insert(extents.end(), life->node.pool().extents.begin(), life->node.pool().extents.end());
  const auto wext = life->weights.extents();
  extents.insert(extents.end(), wext.begin(), wext.end());
  std::ranges::sort(extents);
  extents.erase(std::unique(extents.begin(), extents.end()), extents.end());
  auto closure = life->node.catalog().ClosureOfExtents(extents);
  ASSERT_TRUE(closure);
  life->closure = std::move(*closure);
  life->node.Run();

  const std::uint64_t out_off = 4 * kMiB;
  auto ran = life->node.WithRequest(0, life->closure, "ltx25 vae enc", [&]() -> en::Status {
    auto copies = life->step_runs.Stage(
        item.program->inputs(),
        [&](std::size_t slot, std::span<std::byte> out) -> en::Status {
          if (slot != 0 || out.size() != img_str.size()) return Error("slot mismatch");
          std::memcpy(out.data(), img_str.data(), out.size());
          return {};
        },
        0);
    if (!copies) return Error(copies.error());
    const auto& output = item.program->outputs()[0];
    const std::array<en::RunCopy, 1> outputs{
        {{en::support::Address(life->host + out_off), output.device_address, output.bytes}}};
    en::StepQueued queued;
    auto j = life->node.Job(
        life->closure,
        [&](llmp::providers::NativeStream native) {
          queued = life->step_runs.Queue(item.runs, *copies, {}, *item.program, outputs, false,
                                         life->stats, native);
          return queued.result ? sc::JobResult::kQueued : sc::JobResult::kNotStarted;
        },
        "ltx25 vae enc run", 0);
    if (!j) return j;
    if (!queued.result) return Error(queued.result.error().detail);
    return {};
  });
  ASSERT_TRUE(ran) << ran.error();

  const auto& output = item.program->outputs()[0];
  ASSERT_EQ(output.bytes, 8U * 8U * 128U * 4U);
  const auto actual =
      std::span(reinterpret_cast<const float*>(life->host + out_off), output.bytes / 4);
  const auto ref = std::span(reinterpret_cast<const float*>(ref_str.data()), ref_str.size() / 4);
  double dot = 0.0, na = 0.0, nr = 0.0, sum_sq = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << "non-finite at " << i;
    const double a = actual[i];
    const double r = ref[i];
    const double d = a - r;
    dot += a * r;
    na += a * a;
    nr += r * r;
    sum_sq += d * d;
    max_abs = std::max(max_abs, std::abs(d));
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nr) + 1e-12);
  const double rms = std::sqrt(sum_sq / static_cast<double>(actual.size()));
  const double rel_rms = rms / (std::sqrt(nr / static_cast<double>(actual.size())) + 1e-12);
  std::fprintf(stderr,
               "LTX-2.5 VAE Encoder vs diffusers oracle (256x256x1 -> 8x8x128): "
               "cos=%.6f rms=%.6f rel_rms=%.6f max_abs=%.6f\n",
               cos, rms, rel_rms, max_abs);
  EXPECT_GE(cos, 0.999);
  EXPECT_LE(rel_rms, 0.05);

  auto retired = life->Retire();
  ASSERT_TRUE(retired) << Failed(retired).value_or("");
}
}  // namespace
