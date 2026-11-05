// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// D-129's vision LLM: a served LLM (an `artifact`) with its vision encoder
// (`encoder`, a GGUF mmproj imported by the clip mapping: one encoder stage
// of shared components) served as ONE model (docs/engine-components.md,
// "Vision encoders"; docs/runtime-serving.md). No family code is here: the
// encoder's input contract, its rows an image and the text that wraps an
// image in a prompt are its stored spec's (image.input's parameters).
//
// - The LLM half is the ordinary Llm (this class is its one subclass), set
//   up for injected rows (ComponentBuildOptions::injected_prompts) with its
//   layout's chunk raised to the encoder's rows an image (media_rows), so a
//   media prompt's chunk holds an image whole. Setup builds the encoder
//   first (its first geometry's output gives its rows an image), then the
//   LLM, then installs the encoder's typed executor.
// - The encoder half is the composite runner's typed half (a StagedExecution
//   with a request edge, runtime/engine_pipeline.h BindPipelineTyped) on the
//   same stream: a second model root there, so a fence of the stream
//   acknowledges both (PagedNode::RecoverAfterFence). One image is one
//   typed invocation of the encoder's first geometry; a cohort's images are
//   encoded together before their prompts' first units.
// - Paging, reclaim and swap cover both halves: everything() and weights()
//   are their union (the LLM's closure follows its state as it grows), the
//   reclaim candidates both halves' (a typed candidate's ID names its half
//   in its top bit). A request lease is the LLM's (request_closure); an
//   encoding takes its own lease over the encoder's closure, or runs under
//   the cohort's with the LLM's closure kept (Encode), paging in the
//   encoder's weights when pressure evicted them.
//
// The host side of a chat image (Fit): decoded with its bounds checked from
// the header first (chat/image_decode.h), fitted as the reference processor
// fits it (chat/image_preprocess.h, the stage's image.input contract), and
// keyed by a digest of its bytes, the encoder's identity (its artifact and
// input contract), the preprocessing and the bidirectional flag: the
// prefix cache's media key (Llm::MediaKey).

#ifndef LLMP_RUNTIME_ENGINE_VISION_H_
#define LLMP_RUNTIME_ENGINE_VISION_H_

#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base/sha256.h"
#include "catalog/catalog.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "config/node_config.h"
#include "engine/paged_node.h"
#include "engine/staged_execution.h"
#include "runtime/engine_pipeline.h"
#include "runtime/serving.h"
#include "spec/spec.h"

namespace llmp::runtime {

// How an encoder's images enter a prompt, from its stored stage alone.
struct VisionContract {
  chat::ImageInputSpec input{};  // the host fit (VisionInputOf)
  // The text before and after an image's rows (image.input's media_begin
  // and media_end: the reference processor's, e.g. llama.cpp mtmd's), each
  // the text of one of the LLM's control tokens.
  std::string begin{}, end{};
  std::uint32_t rows = 0;   // the encoder's rows an image (its output's width x height)
  std::uint32_t width = 0;  // a row's values (its output's channels)
  // The encoder's identity: its artifact, its input contract, its output.
  base::Sha256Digest identity{};
};

// The input contract, wrap texts and identity of `stage` (an encoder
// stage whose first component is image.input) imported as `artifact`,
// with the rows an image its typed graph outputs.
std::expected<VisionContract, std::string> VisionContractOf(const spec::Stage& stage,
                                                            std::string_view artifact,
                                                            std::uint32_t rows,
                                                            std::uint32_t width);

// One image of a request, fitted on the host.
struct VisionImage {
  std::vector<float> planes{};  // F32 [width * height, 3] (chat::PreprocessImage)
  std::uint32_t pixels = 0;
  base::Sha256Digest digest{};  // the media key's digest (above)
};

// The media digest of an image's encoded `bytes` under `contract`
// (bidirectional rows: the image's rows see one another).
base::Sha256Digest MediaDigest(const VisionContract& contract, std::span<const std::uint8_t> bytes,
                               bool bidirectional);

// The encoder half's build, made after the LLM's Setup on the node: its
// typed executor's parts and the batch geometry functions over them, the
// first geometry one image's, and the contract.
struct VisionEncoderParts {
  EnginePipelineTyped typed{};
  VisionContract contract{};
};
using VisionEncoderBuild = std::function<std::expected<VisionEncoderParts, std::string>()>;

class VisionLlm final : public Llm {
 public:
  VisionLlm(engine::PagedNode& node, const config::ModelEntry& entry, const ModelSettings& settings,
            const config::RuntimeRoles& roles, int index, LlmBuild build, StartupReaderLoan reader,
            VisionEncoderBuild encoder, std::shared_ptr<std::uint32_t> media_rows);
  VisionLlm(const VisionLlm&) = delete;
  VisionLlm& operator=(const VisionLlm&) = delete;
  VisionLlm(VisionLlm&&) = delete;
  VisionLlm& operator=(VisionLlm&&) = delete;
  ~VisionLlm() override;

  Status Setup() override;
  Status Register() override;
  Status Bind() override;
  std::uint64_t activations_needed() const override;
  std::uint64_t pool_needed() const override;
  std::uint64_t host_input_bytes() const override;
  std::uint64_t plan_floor_bytes() const override;
  std::uint64_t startup_host_bytes() const override;
  std::string plan_report() const override;
  void set_plan_report_sink(kernels::PlanRecordSink sink) override;
  void ReportPlans(const kernels::PlanRecordSink& sink) const override;
  void ReclaimCandidates(std::uint32_t owner, bool running,
                         std::vector<memory::ReclaimCandidate>& out) override;
  std::uint64_t Reclaim(memory::ReclaimKind kind, std::uint64_t id) override;
  std::vector<catalog::ExtentId> weights() const override;
  const catalog::Closure& everything() const override;
  std::uint64_t weight_read_bytes() const override;
  Status AfterLoad() override;
  Status CheckPlaces() override;
  void DropPlans() override;
  Status RecoverInPlace() override;
  std::string extra() const override;
  void set_log(std::function<void(std::string_view)> log) override;

  // Set up: the encoder's contract.
  const VisionContract& vision() const { return contract_; }
  // An image's encoded bytes decoded within `bounds`, fitted and keyed.
  std::expected<VisionImage, std::string> Fit(std::span<const std::uint8_t> bytes,
                                              const chat::ImageDecodeBounds& bounds) const;
  // The images one encoder invocation takes: one (encode_capacity, .cc).
  std::size_t encode_capacity() const;
  // Each image's rows, F32 [rows, width] row-major, in order, one invocation
  // an image: over its own request lease on the stream, or, while the LLM's
  // request is open there (a cohort's), beneath it with the LLM's request
  // closure kept leased. `go_on`, asked before each image and each typed
  // stage, cancels. A refusal for room under a cohort's lease is clean
  // (capacity_refused; the lease unchanged).
  std::expected<std::vector<std::vector<float>>, std::string> Encode(
      std::span<const VisionImage* const> images, const std::function<bool()>& go_on = {});
  // Images encoded, invocations, and images joined with another's.
  std::uint64_t images_encoded() const { return images_; }
  bool capacity_refused() const { return capacity_refused_; }
  // The encoder's weight extents (its half of weights()).
  std::vector<catalog::ExtentId> encoder_weights() const;
  // What the encoder's run needs resident: its weights and workspace.
  std::uint64_t encoder_bytes() const;
  std::uint64_t encoder_batches() const { return batches_; }

 private:
  Status InstallBatch(std::span<const PipelineOwner> owners);
  Status RefreshTypedClosure();
  engine::PagedNode& node_;
  int index_;
  VisionEncoderBuild build_;
  // Where Setup writes the encoder's rows an image before the LLM's build
  // reads it (its ComponentBuildOptions::media_rows).
  std::shared_ptr<std::uint32_t> media_rows_;
  VisionContract contract_{};
  engine::StagedExecutionOwner typed_;
  EnginePipelineTyped::Results results_ = std::make_shared<std::vector<PipelineOutput>>();
  std::function<base::Sha256Digest(std::span<const PipelineOwner>)> layout_;
  std::function<std::expected<engine::StagedRequest, std::string>(std::span<const PipelineOwner>,
                                                                  EnginePipelineTyped::Results)>
      request_;
  std::function<std::expected<engine::StagedGeometry, std::string>(std::span<const PipelineOwner>,
                                                                   EnginePipelineTyped::Results)>
      geometry_;
  kernels::PlanRecordSink plan_report_sink_;
  std::function<void(std::string_view)> log_;
  // The typed half's extents (sorted) with their generation and their own
  // bytes by domain, refreshed when its geometry changes; the union with
  // the LLM's closure is made again whenever the LLM's changed.
  struct TypedExtent {
    catalog::ExtentId extent{};
    std::uint64_t generation = 0;
    std::map<catalog::DomainId, base::Bytes> bytes;
  };
  std::vector<TypedExtent> typed_extents_;
  mutable catalog::Closure everything_;
  mutable std::vector<std::pair<catalog::ExtentId, std::uint64_t>> merged_from_;
  mutable bool merged_stale_ = true;
  std::uint64_t images_ = 0, batches_ = 0, under_lease_ = 0;
  bool capacity_refused_ = false;
};

}  // namespace llmp::runtime

#endif  // LLMP_RUNTIME_ENGINE_VISION_H_
