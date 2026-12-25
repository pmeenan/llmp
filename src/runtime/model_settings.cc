// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "runtime/model_settings.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "artifact/composition.h"
#include "artifact/gguf_metadata.h"
#include "base/json.h"
#include "base/report.h"
#include "chat/chat.h"
#include "components/spatial.h"
#include "components/state_encoding.h"
#include "components/step.h"
#include "engine/request_cohort.h"
#include "format/encoding.h"
#include "format/tensor_format.h"
#include "runtime/approvals.h"
#include "runtime/calibration.h"
#include "runtime/component_admission.h"
#include "runtime/model_index_cache.h"
#include "spec/mapping.h"
#include "spec/stored.h"
#include "tokenizer/gguf.h"
#include "tokenizer/hf.h"
#include "tokenizer/sentencepiece.h"
#include "tokenizer/tekken.h"

namespace llmp::runtime {
namespace {

namespace fs = std::filesystem;
namespace ja = llmp::artifact;
namespace json = llmp::base::json;

std::uint64_t AddSat(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_add_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}

std::uint64_t MulSat(std::uint64_t a, std::uint64_t b) {
  std::uint64_t out = 0;
  return __builtin_mul_overflow(a, b, &out) ? std::numeric_limits<std::uint64_t>::max() : out;
}

std::uint64_t SpecParamInt(const spec::ComponentRef& comp, std::string_view name,
                           std::uint64_t fallback = 0) {
  if (const spec::Param* p = comp.Find(name); p != nullptr) {
    if (const auto* v = std::get_if<std::int64_t>(&p->value); v != nullptr && *v > 0) {
      return static_cast<std::uint64_t>(*v);
    }
  }
  return fallback;
}

ArtifactFacts::PrefillGeometry ExtractPrefillGeometry(const spec::ModelSpec& spec,
                                                      std::uint32_t context = 0,
                                                      bool rounded_selection = true) {
  ArtifactFacts::PrefillGeometry g{};
  if (spec.stages.empty()) return g;
  const spec::Stage& stage = spec.stages.front();
  // Use the same padded compressed width and fusion cutoff as StagePrefillRows.
  if (context) {
    if (auto instances = components::InstancesOf(spec, 0)) {
      for (const auto& layer : instances->layers) {
        for (const auto& in : layer) {
          if (!in.def->masks || !in.def->state) continue;
          for (const auto& mask : in.def->masks(in)) {
            if (!mask.indexer_selected || !mask.selection_bytes) continue;
            const auto state = in.def->state(in);
            if (mask.tensor >= state.tensors.size()) continue;
            const auto& tensor = state.tensors[mask.tensor];
            const auto pad =
                components::CompressedReadCellPad(tensor.cell_pad, 256, tensor.block_ratio);
            const auto read = components::CompressedReadCells(context, tensor.block_ratio, pad);
            if (read > mask.selection_above &&
                (!rounded_selection || read > mask.rounded_fusion_limit))
              g.selection_row_bytes =
                  std::max(g.selection_row_bytes, MulSat(read, mask.selection_bytes));
          }
        }
      }
    }
  }
  g.valid = true;
  g.hidden = stage.stream.width;
  g.streams = std::max<std::uint64_t>(1U, stage.stream.streams);
  for (const spec::Layer& layer : stage.layers) {
    for (const spec::ComponentRef& comp : layer.components) {
      const std::uint64_t experts = SpecParamInt(comp, "experts");
      const std::uint64_t used = SpecParamInt(comp, "used", SpecParamInt(comp, "experts_used"));
      const std::uint64_t expert_inter =
          SpecParamInt(comp, "expert_hidden", SpecParamInt(comp, "expert_intermediate"));
      const std::uint64_t dense_w = SpecParamInt(
          comp, "hidden", SpecParamInt(comp, "intermediate", SpecParamInt(comp, "ffn_width")));
      if (experts > 1 && used > 0) {
        if (g.experts == 0 || (experts * g.experts_used > g.experts * used)) {
          g.experts = experts;
          g.experts_used = used;
        }
        if (expert_inter > 0) {
          g.moe_hidden_x_used = std::max(g.moe_hidden_x_used, MulSat(used, expert_inter));
        }
      }
      if (dense_w > 0) {
        g.dense_hidden = std::max(g.dense_hidden, dense_w);
      }
      const std::uint64_t heads = SpecParamInt(comp, "heads");
      const std::uint64_t key_dim = SpecParamInt(
          comp, "key_dim", SpecParamInt(comp, "head_dim", SpecParamInt(comp, "qk_nope_head_dim")));
      const std::uint64_t val_dim = SpecParamInt(comp, "value_dim", key_dim);
      const std::uint64_t kv_heads = SpecParamInt(comp, "kv_heads", heads);
      if (heads > 0 && key_dim > 0) {
        const std::uint64_t qkv =
            AddSat(MulSat(heads, key_dim), MulSat(kv_heads, AddSat(key_dim, val_dim)));
        g.attn_width = std::max(g.attn_width, qkv);
      }
    }
  }
  return g;
}

std::uint64_t PrefillScratchBoundFromGeometry(const ArtifactFacts::PrefillGeometry& g,
                                              std::uint32_t context, std::uint32_t chunk_rows) {
  constexpr std::uint64_t kKernelWorkspace = std::uint64_t{64} << 20U;  // 64 MiB
  if (chunk_rows == 0) return 0;
  const std::uint64_t rows = chunk_rows;
  const std::uint64_t stream_bytes =
      MulSat(rows, MulSat(g.hidden, AddSat(MulSat(MulSat(2U, g.streams), 4U), 8U)));
  const std::uint64_t dense_bytes = MulSat(MulSat(3U, rows), MulSat(g.dense_hidden, 2U));
  const std::uint64_t moe_bytes = MulSat(MulSat(4U, rows), MulSat(g.moe_hidden_x_used, 2U));
  const std::uint64_t attn_bytes = MulSat(rows, MulSat(g.attn_width, 2U));
  const std::uint64_t mask_bytes = std::min<std::uint64_t>(
      MulSat(rows,
             MulSat(std::uint64_t{context}, std::max<std::uint64_t>(1U, g.max_mask_plane_bytes))),
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()));
  const std::uint64_t op_peak = std::max({dense_bytes, moe_bytes, attn_bytes});
  const std::uint64_t raw = AddSat(AddSat(stream_bytes, op_peak),
                                   AddSat(mask_bytes, MulSat(rows, g.selection_row_bytes)));
  return AddSat(AddSat(raw, raw / 4U), kKernelWorkspace);
}

std::uint32_t ChunkSaturationTarget(const ArtifactFacts::PrefillGeometry& g) {
  if (g.experts > 1 && g.experts_used > 0 && (g.experts / g.experts_used) > 16U) {
    const std::uint64_t scaled = (128ULL * g.experts) / g.experts_used;
    const std::uint32_t clamped =
        static_cast<std::uint32_t>(std::clamp<std::uint64_t>(scaled, 2048U, 8192U));
    return std::bit_ceil(clamped);
  }
  return 4096U;
}

std::uint32_t DerivePrefillChunkFromGeometry(const ArtifactFacts::PrefillGeometry& g,
                                             std::uint32_t context, std::uint32_t chunk_plane,
                                             std::uint64_t free_workspace_budget,
                                             std::uint64_t l2_cache_bytes = 0) {
  if (context == 0) return 0;
  const std::uint32_t chunk_sat = ChunkSaturationTarget(g);
  const std::uint32_t plane_cap = chunk_plane != 0 ? chunk_plane : chunk_sat;
  std::uint32_t l2_cap = chunk_sat;
  if (g.experts > 1U && l2_cache_bytes > 0U && g.hidden > 0U) {
    // Keep the MoE hot [chunk, hidden] BF16 atomic combine buffer within
    // <= 2 * l2_cache_bytes (<= 2 L2 passes in LaunchAffineGroupedCombine),
    // expanding to 3 * l2_cache_bytes when extreme MoE sparsity (chunk_sat >=
    // 8192) needs 8192 rows to saturate routed experts (avoiding a 2x prefill
    // weight-read penalty), floored at 1024 compute rows. Dense models
    // (experts <= 1) have no MoE atomic combine buffer and keep chunk_sat.
    constexpr std::uint32_t kMinL2ComputeRows = 1024U;
    const std::uint64_t l2_passes = chunk_sat >= 8192U ? 3U : 2U;
    const std::uint64_t l2_budget = MulSat(l2_cache_bytes, l2_passes);
    const std::uint64_t row_bytes = MulSat(g.hidden, 2U);
    const std::uint64_t fit_rows = row_bytes > 0U ? (l2_budget / row_bytes) : chunk_sat;
    const std::uint32_t clamped_fit =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(fit_rows, UINT32_MAX));
    l2_cap = std::max(kMinL2ComputeRows, std::bit_floor(clamped_fit));
  }
  const std::uint32_t ceiling = std::min({chunk_sat, plane_cap, l2_cap, context});
  if (ceiling == 0) return 1U;
  std::uint32_t chunk = std::bit_floor(ceiling);
  if (free_workspace_budget > 0) {
    while (chunk > 256U &&
           PrefillScratchBoundFromGeometry(g, context, chunk) > free_workspace_budget) {
      chunk /= 2U;
    }
  }
  return chunk;
}

std::unexpected<std::string> Error(std::string what) { return std::unexpected(std::move(what)); }

// Head sizes as a message lists them: "256", "256 and 512", "none".
std::string HeadSizes(std::span<const std::uint32_t> heads) {
  if (heads.empty()) return "none";
  std::string out;
  for (std::size_t i = 0; i < heads.size(); ++i) {
    const std::string_view sep = [&]() -> std::string_view {
      if (i == 0) return "";
      if (i + 1 == heads.size()) return " and ";
      return ", ";
    }();
    out += std::format("{}{}", sep, heads[i]);
  }
  return out;
}

std::string Errno(int error) { return std::strerror(error); }  // NOLINT(concurrency-mt-unsafe)

// A kept metadata file's name (`meta/<name>`), if the artifact lists it.
bool Keeps(const ja::Artifact& a, std::string_view name) {
  return std::ranges::any_of(a.files(), [&](const ja::ListedFile& f) {
    return f.role == ja::FileRole::kSourceMetadata && f.path.starts_with("meta/") &&
           std::string_view(f.path).substr(5) == name;
  });
}

// The sampling defaults a checkpoint keeps, each within the range a request
// may ask for (api.h); one outside it is not a default the route can apply.
void Sampling(ArtifactFacts& facts, std::optional<double> temperature, std::optional<double> top_p,
              std::optional<std::int64_t> top_k, std::optional<double> min_p,
              std::string_view from) {
  bool any = false;
  if (!facts.temperature && temperature && std::isfinite(*temperature) && *temperature >= 0 &&
      *temperature <= 2) {
    facts.temperature = temperature;
    any = true;
  }
  if (!facts.top_p && top_p && std::isfinite(*top_p) && static_cast<float>(*top_p) > 0.0F &&
      *top_p <= 1) {
    facts.top_p = top_p;
    any = true;
  }
  if (!facts.top_k && top_k && *top_k >= 0 && *top_k < (std::int64_t{1} << 31)) {
    facts.top_k = top_k;
    any = true;
  }
  if (!facts.min_p && min_p && std::isfinite(*min_p) && *min_p >= 0 && *min_p <= 1) {
    facts.min_p = min_p;
    any = true;
  }
  if (any) {
    facts.sampling_from += (facts.sampling_from.empty() ? "" : ", ") + std::string(from);
  }
}

// A value's text as the settings command and the log show it: JSON.
std::string Text(bool v) { return v ? "true" : "false"; }
std::string Text(std::uint32_t v) { return std::format("{}", v); }
std::string Text(double v) { return std::format("{}", v); }
std::string Text(const std::string& v) {
  std::string out;
  json::AppendQuoted(v, out);
  return out;
}
std::string Text(config::WaveForm v) {
  switch (v) {
    case config::WaveForm::kSpeculative:
      return "\"speculative\"";
    case config::WaveForm::kPlain:
      return "\"plain\"";
    case config::WaveForm::kAuto:
      break;
  }
  return "\"auto\"";
}
std::string Text(const std::vector<double>& v) {
  std::string out = "[";
  for (std::size_t i = 0; i < v.size(); ++i) {
    out += std::format("{}{}", i == 0 ? "" : ", ", v[i]);
  }
  return out + "]";
}

std::string OverrideBasis(const config::ModelEntry& entry, std::string_view key) {
  return std::format("models.{}.{}", entry.name, key);
}

// A setting from its layers: the override, else the calibration, else the
// derived default, else the fallback.
template <typename T>
Setting<T> Pick(std::optional<T> override_value, std::string override_basis,
                std::optional<T> calibrated, const std::string& calibration_basis,
                std::optional<T> derived, std::string derived_basis, T fallback,
                std::string fallback_basis) {
  if (override_value) {
    return {std::move(*override_value), SettingSource::kOverride, std::move(override_basis)};
  }
  if (calibrated) {
    return {std::move(*calibrated), SettingSource::kCalibrated, calibration_basis};
  }
  if (derived) {
    return {std::move(*derived), SettingSource::kDerived, std::move(derived_basis)};
  }
  return {std::move(fallback), SettingSource::kFallback, std::move(fallback_basis)};
}

std::optional<std::uint32_t> U32(std::optional<std::int64_t> v) {
  return v ? std::optional(static_cast<std::uint32_t>(*v)) : std::nullopt;
}

}  // namespace

std::string_view SourceName(SettingSource source) {
  switch (source) {
    case SettingSource::kDerived:
      return "derived";
    case SettingSource::kCalibrated:
      return "calibrated";
    case SettingSource::kOverride:
      return "override";
    case SettingSource::kFallback:
      break;
  }
  return "fallback";
}

namespace {

// The runner's ceiling: its spec's stage context (0: no runner).
std::uint32_t ContextCeilingOf(const ArtifactFacts& facts) { return facts.context_ceiling; }

// Optional architecture policy data over the generic stored-target route.
const spec::ServingRecipe& Recipe(std::string_view architecture, std::string_view container = {}) {
  const spec::ServingRecipe* recipe = RecipeOf(architecture, container);
  return recipe != nullptr ? *recipe : spec::kDefaultServingRecipe;
}

// A count as written in the bases ("262,144").
std::string Grouped(std::uint64_t n) {
  std::string digits = std::to_string(n);
  for (auto at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
  return digits;
}

}  // namespace

const spec::ServingRecipe* RecipeOf(std::string_view architecture, std::string_view container) {
  if (!container.empty()) {
    const spec::Mapping* mapping = spec::FindMapping(architecture, container);
    return mapping ? spec::ServingRecipeOf(*mapping) : nullptr;
  }
  // Recipe discovery for architecture-only UI/synthetic facts does not select
  // a mapping variant. All variants must share the same serving recipe.
  const spec::ServingRecipe* recipe = nullptr;
  for (const auto* mapping : spec::Mappings()) {
    const spec::ServingRecipe* m_recipe = spec::ServingRecipeOf(*mapping);
    if (mapping->architecture != architecture || !m_recipe) continue;
    if (recipe && recipe != m_recipe) return nullptr;
    recipe = m_recipe;
  }
  return recipe;
}

bool SupportsSpeculativeDrafting(const ArtifactFacts& facts) {
  return !facts.drafter_architecture.empty() ||
         Recipe(facts.architecture, facts.container).draft_rows;
}

// Any speculative form's waves follow the speed policy: a drafter's and
// history-copy drafts' (a qualified verify without a drafter).
bool SupportsWaveForm(const ArtifactFacts& facts) {
  return SupportsSpeculativeDrafting(facts) ||
         (facts.drafter_architecture.empty() && facts.pipeline == spec::PipelineKind::kLlm &&
          Recipe(facts.architecture, facts.container).multirow_verify_qualified);
}

bool SupportsWaveCosts(const ArtifactFacts& facts) { return SupportsWaveForm(facts); }

bool SupportsMtpDrafting(const ArtifactFacts& facts) { return facts.drafter_mtp; }

bool HoldsFp4Weights(const ja::Artifact& artifact) {
  const auto fp4 = [](const std::optional<format::TensorFormat>& f) {
    return f &&
           (f->encoding == format::Encoding::kMxfp4 || f->encoding == format::Encoding::kNvfp4);
  };
  return std::ranges::any_of(artifact.resources(),
                             [&](const ja::Resource& r) { return fp4(r.format); }) ||
         std::ranges::any_of(artifact.expert_arrays(),
                             [&](const ja::ExpertArray& a) { return fp4(a.format); });
}

bool HoldsMxfp4Weights(const ja::Artifact& artifact) {
  const auto mxfp4 = [](const std::optional<format::TensorFormat>& f) {
    return f && f->encoding == format::Encoding::kMxfp4;
  };
  return std::ranges::any_of(artifact.resources(),
                             [&](const ja::Resource& r) { return mxfp4(r.format); }) ||
         std::ranges::any_of(artifact.expert_arrays(),
                             [&](const ja::ExpertArray& a) { return mxfp4(a.format); });
}

bool HoldsDeclaredFp4Matrices(const ja::Artifact& artifact) {
  const auto declared = [](const std::optional<format::TensorFormat>& f) {
    return f && f->params.fp4_inputs;
  };
  return std::ranges::any_of(artifact.resources(),
                             [&](const ja::Resource& r) { return declared(r.format); }) ||
         std::ranges::any_of(artifact.expert_arrays(),
                             [&](const ja::ExpertArray& a) { return declared(a.format); });
}

bool HoldsDeclaredFp8Matrices(const ja::Artifact& artifact) {
  const auto declared = [](const std::optional<format::TensorFormat>& f) {
    return f && (f->params.fp8_inputs || f->encoding == format::Encoding::kMxfp8);
  };
  return std::ranges::any_of(artifact.resources(),
                             [&](const ja::Resource& r) { return declared(r.format); }) ||
         std::ranges::any_of(artifact.expert_arrays(),
                             [&](const ja::ExpertArray& a) { return declared(a.format); });
}

bool DeclaredFp8Inputs(const Setting<std::string>& choice, bool declared_fp8, bool fp8_device) {
  return declared_fp8 && fp8_device && choice.value != "bf16";
}

bool Fp4Activations(const Setting<std::string>& choice, bool drafter_stage, bool fp4_weights,
                    bool fp4_device) {
  if (!fp4_weights || !fp4_device) return false;
  if (choice.source == SettingSource::kOverride) return choice.value == "fp4";
  return drafter_stage;
}

bool Mxfp8Activations(const Setting<std::string>& choice, bool drafter_stage, bool fp4_weights,
                      bool fp4_device) {
  if (!fp4_weights || !fp4_device) return false;
  if (choice.source == SettingSource::kOverride) return choice.value == "mxfp8";
  return !drafter_stage;
}

bool SupportsSpeculativeDrafting(const ModelSettings& settings) {
  return settings.drafter || Recipe(settings.architecture, settings.container).draft_rows;
}

// Resolved: history drafts only where they are on.
bool SupportsWaveForm(const ModelSettings& settings) {
  return SupportsSpeculativeDrafting(settings) ||
         (!settings.drafter && settings.history_rows.value != 0);
}

bool SupportsWaveCosts(const ModelSettings& settings) { return SupportsWaveForm(settings); }

bool SupportsMtpDrafting(const ModelSettings& settings) { return settings.drafter_mtp; }

bool KeyAppliesTo(std::string_view key, const ArtifactFacts& facts) {
  if (facts.composition) {
    return key == "image_size" || key == "image_steps";
  }
  if (key == "image_size" || key == "image_steps") {
    return false;
  }
  if (key == "draft_rows" || key == "min_draft_confidence") {
    return SupportsSpeculativeDrafting(facts);
  }
  if (key == "wave_form") {
    return SupportsWaveForm(facts);
  }
  if (key == "wave_costs" || key == "probe_charges" || key == "wave_kept" ||
      key == "plain_wave_ms") {
    return SupportsWaveCosts(facts);
  }
  if (key == "draft_vocab" || key == "depth_cost_ratio" || key == "shared_wave_depth" ||
      key == "draft_wave_max") {
    return SupportsMtpDrafting(facts);
  }
  return true;
}

bool KeyAppliesTo(std::string_view key, const ModelSettings& settings) {
  if (settings.composition) {
    return key == "image_size" || key == "image_steps";
  }
  if (key == "image_size" || key == "image_steps") {
    return false;
  }
  if (key == "draft_rows" || key == "min_draft_confidence") {
    return SupportsSpeculativeDrafting(settings);
  }
  if (key == "wave_form") {
    return SupportsWaveForm(settings);
  }
  if (key == "wave_costs" || key == "probe_charges" || key == "wave_kept" ||
      key == "plain_wave_ms") {
    return SupportsWaveCosts(settings);
  }
  if (key == "draft_vocab" || key == "depth_cost_ratio" || key == "shared_wave_depth" ||
      key == "draft_wave_max") {
    return SupportsMtpDrafting(settings);
  }
  return true;
}

bool KeyAppliesTo(const config::ModelKeySpec& spec, const ArtifactFacts& facts) {
  return KeyAppliesTo(spec.key, facts);
}

bool KeyAppliesTo(const config::ModelKeySpec& spec, const ModelSettings& settings) {
  return KeyAppliesTo(spec.key, settings);
}

std::expected<artifact::Artifact, std::string> OpenRankArtifact(const std::filesystem::path& store,
                                                                std::string_view base_id,
                                                                std::string_view assignment,
                                                                std::uint32_t rank) {
  std::error_code ec;
  std::optional<std::string> found;
  for (fs::directory_iterator it(store, ec), end; !ec && it != end; it.increment(ec)) {
    if (it->path().filename().string().size() != 64) continue;
    auto summary = ShallowCheckArtifact(it->path());
    if (!summary || !summary->partition) continue;
    const auto& p = *summary->partition;
    if (p.base_model_id != base_id || p.assignment_sha256 != assignment || p.rank != rank ||
        p.world_size != 2)
      continue;
    if (found) return Error("ambiguous rank artifact");
    found = summary->content_sha256;
  }
  if (ec || !found) return Error("rank artifact unavailable");
  return OpenInstalled(store, *found, true);
}

std::expected<ja::Artifact, std::string> OpenInstalled(const fs::path& store, const std::string& id,
                                                       bool dev_pair) {
  if (id.size() != 64 || id.find_first_not_of("0123456789abcdef") != std::string::npos)
    return Error("invalid artifact id");
  // Open checks the directory against the stable ID for ordinary artifacts
  // and against the canonical content digest for rank artifacts.
  auto opened = ja::Artifact::Open(store / id);
  if (!opened) {
    return Error(std::format("artifact {}: {}", id, opened.error().ToString()));
  }
  if (opened->partition().has_value() && !dev_pair)
    return Error("partitioned artifact requires dev_pair");
  return std::move(*opened);
}

std::expected<std::string, std::string> ReadRegularFile(const fs::path& path, std::size_t limit) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOCTTY);
  if (fd < 0) {
    return Error(std::format("{}: {}", path.string(), Errno(errno)));
  }
  struct stat status{};
  std::string bytes;
  std::string problem;
  if (::fstat(fd, &status) != 0) {
    problem = Errno(errno);
  } else if (!S_ISREG(status.st_mode)) {
    problem = "not a regular file";
  } else if (std::cmp_greater(status.st_size, limit)) {
    problem = std::format("larger than {} bytes", limit);
  } else {
    bytes.resize(static_cast<std::size_t>(status.st_size));
    std::size_t done = 0;
    while (done < bytes.size()) {
      const ssize_t n =
          ::pread(fd, bytes.data() + done, bytes.size() - done, static_cast<off_t>(done));
      if (n < 0 && errno == EINTR) {
        continue;
      }
      if (n <= 0) {
        problem = n < 0 ? Errno(errno) : "shorter than it was";
        break;
      }
      done += static_cast<std::size_t>(n);
    }
  }
  (void)::close(fd);
  if (!problem.empty()) {
    return Error(std::format("{}: {}", path.string(), problem));
  }
  return bytes;
}

std::uint64_t PrefillScratchBound(const spec::ModelSpec& spec, std::uint32_t context,
                                  std::uint32_t chunk_rows, bool rounded_selection) {
  return PrefillScratchBoundFromGeometry(ExtractPrefillGeometry(spec, context, rounded_selection),
                                         context, chunk_rows);
}

std::uint32_t DerivePrefillChunk(const spec::ModelSpec& spec, std::uint32_t context,
                                 std::uint64_t free_workspace_budget,
                                 std::uint64_t l2_cache_bytes) {
  if (spec.stages.empty() || context == 0) return 0;
  const auto g = ExtractPrefillGeometry(spec, context);
  const std::uint32_t chunk_sat = ChunkSaturationTarget(g);
  const std::uint32_t stage_ctx =
      spec.stages.front().context != 0 ? std::min(context, spec.stages.front().context) : context;
  std::uint32_t chunk_plane = chunk_sat;
  if (auto bound = components::StagePrefillRows(spec, 0, stage_ctx, chunk_sat, false);
      bound && *bound > 0) {
    chunk_plane = *bound;
  }
  return DerivePrefillChunkFromGeometry(g, context, chunk_plane, free_workspace_budget,
                                        l2_cache_bytes);
}

std::expected<ArtifactFacts, std::string> ArtifactFactsOf(
    const ja::Artifact& target, const ja::Artifact* drafter, std::string_view kv_cache_encoding,
    std::optional<std::uint32_t> draft_vocab, OpenedModelArtifacts* opened_out,
    std::string_view recurrent_state_encoding) {
  if (opened_out != nullptr &&
      (opened_out->target || opened_out->drafter || opened_out->target_admission ||
       opened_out->drafter_admission || opened_out->composition))
    return Error("artifact facts require an empty retained owner");
  ArtifactFacts facts;
  const auto kv_encoding = components::KvCacheEncodingOf(kv_cache_encoding);
  if (!kv_encoding) return Error("unknown KV cache encoding");
  facts.kv_cache_encoding = kv_cache_encoding;
  const bool quantized_kv = *kv_encoding != format::Encoding::kF16;
  // The alias's recurrent state encoding, or each component's default.
  std::optional<format::Encoding> recurrent;
  if (!recurrent_state_encoding.empty()) {
    recurrent = components::RecurrentStateEncodingOf(recurrent_state_encoding);
    if (!recurrent) return Error("unknown recurrent state encoding");
  }
  facts.recurrent_state_encoding = recurrent_state_encoding;
  const auto configure = [&](spec::ModelSpec& model) -> std::expected<void, std::string> {
    if (recurrent) {
      if (auto applied = components::ApplyRecurrentStateEncoding(model, *recurrent); !applied)
        return applied;
    }
    if (!quantized_kv) return components::ApplyKvCacheEncoding(model, format::Encoding::kF16, 0);
    auto bytes = components::KvCacheEncodingBytes(model, *kv_encoding);
    if (!bytes) return Error(bytes.error());
    // Bounded metadata-only inspection; the actual factory independently pays
    // and retains the same transform before constructing an executable source.
    return components::ApplyKvCacheEncoding(model, *kv_encoding, *bytes);
  };
  facts.architecture = target.model().architecture;
  facts.container = target.model().container;
  facts.approval = FindApproval(facts.architecture, target.sources());
  if (const spec::Mapping* mapping = spec::FindMapping(facts.architecture, facts.container);
      mapping != nullptr)
    facts.pipeline = mapping->pipeline;
  // The target's stored spec (a v1 artifact's alone: D-118) and, with a
  // drafter, its composition: their bound identities.
  if (auto served = RequireServedVersion(target); !served) return Error(served.error());
  if (drafter != nullptr)
    if (auto served = RequireServedVersion(*drafter); !served) return Error(served.error());
  if (facts.pipeline == spec::PipelineKind::kImage ||
      !spec::FindMapping(facts.architecture, facts.container)) {
    auto stored = spec::StoredSpec(target);
    if (stored && stored->pipeline == spec::PipelineKind::kImage && stored->stages.size() == 1 &&
        stored->stages.front().role == spec::StageRole::kEncoder &&
        stored->stages.front().name == "rerank") {
      if (drafter) return Error("a pair encoder takes no drafter");
      auto approval = ReadEncoderAdmission(target);
      if (!approval) return Error(approval.error());
      facts.approval = *approval;
      const auto codes = components::SpatialStageCodesInput(*stored);
      if (!codes || codes->codebooks != 1 || codes->entries > UINT32_MAX)
        return Error("pair encoder requires one token table");
      facts.vocabulary = static_cast<std::uint32_t>(codes->entries);
      facts.pipeline = spec::PipelineKind::kImage;
      facts.pair_encoder = true;
      for (const auto& layer : stored->stages.front().layers) {
        for (const auto& c : layer.components) {
          if (c.kind != "embedding.position" || !c.Find("positions")) continue;
          const auto* slice = c.Find("slice");
          const auto* enabled = slice ? std::get_if<bool>(&slice->value) : nullptr;
          if (!enabled || !*enabled) continue;
          const auto* count = std::get_if<std::int64_t>(&c.Find("positions")->value);
          constexpr std::int64_t zero = 0;
          const auto* param = c.Find("offset");
          const auto* offset = param ? std::get_if<std::int64_t>(&param->value) : &zero;
          if (count && offset && *offset >= 0 && *count > *offset &&
              std::in_range<std::uint32_t>(*count))
            facts.trained_context = static_cast<std::uint32_t>(*count - *offset);
        }
      }
      if (!facts.trained_context) return Error("pair encoder missing positional capacity");
      return facts;
    }
  }
  auto admitted = ReadComponentAdmission(target);
  if (!admitted) return Error(admitted.error());
  facts.source_architecture = admitted->source.architecture;
  const spec::Stage& target_stage = admitted->model.stages.front();
  facts.trained_context = target_stage.context;
  facts.trained_context_from = "the admitted stored spec";
  if (const spec::Mapping* mapping = spec::FindMapping(facts.architecture, facts.container);
      mapping != nullptr)
    if (const auto cause = spec::StageContextCause(*mapping, facts.source_architecture,
                                                   facts.container, admitted->model))
      facts.trained_context_cause = std::string(*cause);
  facts.pipeline = admitted->model.pipeline;
  const spec::SamplingDefaults& smp = target_stage.sampling;
  Sampling(facts, smp.temperature, smp.top_p, smp.top_k, smp.min_p, "the admitted stored spec");
  auto vocabulary = spec::Vocabulary(admitted->model, admitted->source);
  if (!vocabulary) return Error(vocabulary.error());
  facts.vocabulary = *vocabulary;
  for (const spec::Layer& layer : target_stage.layers) {
    for (const spec::ComponentRef& component : layer.components) {
      if (component.kind == "attention.dsa") {
        const auto* sharing = component.Find("sharing");
        facts.has_sparse_indexer |=
            !sharing || sharing->value == spec::ParamValue{std::string("full")};
      } else if (component.kind == "attention.mla" || component.kind == "attention.mqa") {
        const auto* indexer = component.Find("indexer");
        facts.has_sparse_indexer |= indexer && indexer->value == spec::ParamValue{true};
      }
      if (component.kind != "attention.dense") continue;
      if (const spec::Param* key = component.Find("key_dim"))
        if (const auto* value = std::get_if<std::int64_t>(&key->value); value && *value > 0)
          facts.attention_head_dims.push_back(static_cast<std::uint32_t>(*value));
      if (const spec::Param* kv_layer = component.Find("kv_layer"))
        if (const auto* value = std::get_if<std::int64_t>(&kv_layer->value); value && *value >= 0)
          facts.unproved_exact_verify_components = true;
    }
  }
  for (const spec::SideInput& side : target_stage.side)
    if (side.source.kind == "side.per_layer") facts.unproved_exact_verify_components = true;
  std::ranges::sort(facts.attention_head_dims);
  facts.attention_head_dims.erase(std::ranges::unique(facts.attention_head_dims).begin(),
                                  facts.attention_head_dims.end());

  if (const auto* mapping = spec::FindMapping(facts.architecture, facts.container))
    facts.policy_gates = spec::PolicyGates(*mapping, admitted->model, facts.container,
                                           admitted->source.architecture);
  // The drafter's admission, once: its source and required stored spec as
  // checked, for its composition below.
  std::optional<ComponentDrafterAdmission> drafter_admitted;
  if (drafter != nullptr) {
    auto d_admitted = ReadComponentDrafterAdmission(*drafter);
    if (!d_admitted) return Error(d_admitted.error());
    facts.drafter_mtp =
        std::holds_alternative<spec::MtpDraft>(*d_admitted->model->stages.back().drafting);
    drafter_admitted.emplace(std::move(*d_admitted));
  }
  {
    spec::ModelSpec model = admitted->model;
    facts.context_ceiling = model.stages.front().context;
    facts.target_declared_fp8 = HoldsDeclaredFp8Matrices(target);
    facts.target_fp4_weights = HoldsFp4Weights(target);
    facts.drafter_fp4_weights = drafter != nullptr && HoldsFp4Weights(*drafter);
    facts.target_mxfp4_weights = HoldsMxfp4Weights(target);
    facts.drafter_mxfp4_weights = drafter != nullptr && HoldsMxfp4Weights(*drafter);
    facts.has_moe = std::ranges::any_of(model.stages.front().layers, [](const spec::Layer& layer) {
      return std::ranges::any_of(layer.components,
                                 [](const spec::ComponentRef& c) { return c.kind == "ffn.moe"; });
    });
    facts.prefill_geometry = ExtractPrefillGeometry(model);
    if (!facts.has_moe) {
      std::uint64_t t_bytes = 0;
      for (const ja::Resource& r : target.resources()) t_bytes += r.bytes.value();
      facts.target_weight_bytes = t_bytes;
    }
    if (drafter != nullptr) {
      std::uint64_t d_bytes = 0;
      for (const ja::Resource& r : drafter->resources()) d_bytes += r.bytes.value();
      facts.drafter_weight_bytes = d_bytes;
    }
    if (drafter != nullptr) {
      const auto compose = [&]() -> std::expected<base::Sha256Digest, std::string> {
        const auto& serving = Recipe(facts.architecture, facts.container);
        constexpr std::uint32_t kDefaultMtpDraftVocab = 98304;
        std::uint32_t default_vocab = 0;
        if (serving.default_draft_vocab != 0) {
          default_vocab = serving.default_draft_vocab;
        } else if (facts.drafter_mtp && facts.vocabulary > kDefaultMtpDraftVocab) {
          default_vocab = kDefaultMtpDraftVocab;
        }
        auto prepared = PreparedDrafterComposition::Make(target, model, admitted->source, *drafter,
                                                         *drafter_admitted, facts.vocabulary,
                                                         draft_vocab.value_or(default_vocab));
        if (!prepared) return Error(prepared.error());
        if (facts.drafter_mtp) facts.composed_draft_vocab = (*prepared)->vocabulary();
        facts.drafter_head_rows = (*prepared)->available_vocabulary();
        // Per-alias state representation changes a paid working copy, never the
        // reusable admitted structure or its canonical numerical identity.
        auto effective = (*prepared)->model();
        if (auto configured = configure(effective); !configured) return Error(configured.error());
        const std::array<std::string_view, 2> both{target.id(), drafter->id()};
        auto digest = spec::BoundDigest(effective, both);
        if (!digest) return Error(digest.error());
        if (opened_out) opened_out->composition = std::move(*prepared);
        return *digest;
      };
      auto composed = compose();
      if (composed)
        facts.composed_spec = *composed;
      else
        facts.composed_spec_error = composed.error();
    }
    const std::array<std::string_view, 1> ids{target.id()};
    if (auto configured = configure(model); !configured) return Error(configured.error());
    auto digest = spec::BoundDigest(model, ids);
    if (!digest) return Error(digest.error());
    facts.target_spec = *digest;
  }
  if (drafter != nullptr) {
    facts.drafter_architecture = drafter->model().architecture;
    facts.drafter_approval = drafter_admitted->approval;
    const auto& contract = *drafter_admitted->model->stages.back().drafting;
    if (const auto* block = std::get_if<spec::BlockDraft>(&contract)) {
      facts.drafter_block = block->max_proposals;
      facts.drafter_anchor_row = block->anchor_row;
    }
    auto output = spec::DrafterOutput(drafter_admitted->model->stages.back());
    if (!output) return Error(output.error());
    for (const auto& weight : (*output)->weights) {
      if (weight.role != "ids") continue;
      auto map = DraftHeadRows(*drafter, weight.tensor, facts.vocabulary);
      if (!map) return Error(map.error());
      if (!*map) return Error("stored selected head map is absent");
      facts.drafter_selected_rows = static_cast<std::uint32_t>((*map)->rows);
    }
  }
  if (opened_out != nullptr) {
    opened_out->target_admission = std::move(*admitted);
    opened_out->drafter_admission = std::move(drafter_admitted);
  }
  return facts;
}

std::expected<ArtifactFacts, std::string> ReadArtifactFacts(const config::ModelEntry& entry,
                                                            const fs::path& store,
                                                            OpenedModelArtifacts* opened_out,
                                                            const StartupArtifactFunder& funder,
                                                            bool dev_pair) {
  if (opened_out != nullptr &&
      (opened_out->payment || opened_out->target || opened_out->drafter ||
       opened_out->target_admission || opened_out->drafter_admission || opened_out->composition))
    return Error("artifact facts require an empty retained owner");
  if (entry.composition) {
    // The pipeline its stored spec names (an image pipeline when it stores
    // none): which adapter Server::Make registers. One the store does not
    // hold (a prepared image's source, opened by its harness) stays the
    // image route's, which reports its own refusal.
    ArtifactFacts pipeline;
    pipeline.composition = true;
    pipeline.pipeline = spec::PipelineKind::kImage;
    auto composition = artifact::OpenComposition(store / *entry.composition, entry.composition);
    if (!composition) return pipeline;
    if (const auto json = composition->spec_json()) {
      auto stored = spec::FromJson(*json);
      if (!stored) return Error(std::format("the composition's spec: {}", stored.error()));
      pipeline.pipeline = stored->pipeline;
    }
    return pipeline;
  }
  auto target = OpenInstalled(store, entry.artifact.value_or(""), dev_pair);
  if (!target) {
    return std::unexpected(target.error());
  }
  if (const auto* mapping =
          spec::FindMapping(target->model().architecture, target->model().container);
      mapping && mapping->paired_encoder) {
    if (entry.drafter || !entry.encoders.empty())
      return Error("paired encoders take no external stages");
    if (auto admitted = ReadComponentAdmission(*target); !admitted) return Error(admitted.error());
    ArtifactFacts pipeline;
    pipeline.composition = true;
    pipeline.pipeline = spec::PipelineKind::kEmbedding;
    return pipeline;
  }
  std::optional<ja::Artifact> drafter;
  if (entry.drafter) {
    auto opened = OpenInstalled(store, *entry.drafter, dev_pair);
    if (!opened) {
      return std::unexpected(opened.error());
    }
    drafter.emplace(std::move(*opened));
  }
  // Open's current pair is covered by the reusable parser loan. Before
  // admitting/copying its spec and source, give this retained alias a separate
  // payment, so the next alias can reuse that entire parser workspace.
  if (funder) {
    if (opened_out == nullptr) return Error("startup artifact funding needs a retained owner");
    auto paid = funder(*target, drafter ? &*drafter : nullptr);
    if (!paid) return Error(paid.error());
    opened_out->payment = std::move(*paid);
  }
  auto facts = ArtifactFactsOf(*target, drafter ? &*drafter : nullptr,
                               entry.Text("kv_cache_encoding").value_or("f16"),
                               U32(entry.Integer("draft_vocab")), opened_out,
                               entry.Text("recurrent_state_encoding").value_or(""));
  if (facts && opened_out != nullptr) {
    opened_out->target = std::move(*target);
    opened_out->drafter = std::move(drafter);
  }
  return facts;
}

std::expected<ChatAssets, std::string> ReadChatAssets(const ja::Artifact& target,
                                                      const config::ModelEntry& entry) {
  ChatAssets assets;
  // A file the artifact keeps, or none.
  const auto kept =
      [&](std::string_view name) -> std::expected<std::optional<std::string>, std::string> {
    if (!Keeps(target, name)) return std::optional<std::string>();
    auto meta = target.ReadMetadata(name);
    if (!meta) return Error(std::format("{}: {}", name, meta.error().ToString()));
    return std::optional(std::move(*meta));
  };
  // The kept tokenizer_config.json's special tokens, over a tokenizer.json
  // or tokenizer.model spec.
  const auto configure = [&](tokenizer::TokenizerSpec& spec) -> std::expected<void, std::string> {
    auto config = kept("tokenizer_config.json");
    if (!config) return std::unexpected(config.error());
    if (!*config) return {};
    auto applied = tokenizer::ApplyHfTokenizerConfig(**config, spec);
    if (!applied) return Error("tokenizer_config.json: " + applied.error().ToString());
    return {};
  };
  std::optional<std::string> gguf_template;
  if (entry.tokenizer) {
    // The configuration's override, read as its extension says.
    auto read = ReadRegularFile(*entry.tokenizer, kMaxTokenizerBytes);
    if (!read) return std::unexpected(read.error());
    const bool tiktoken = entry.tokenizer->filename() == "tiktoken.model";
    const bool tekken = entry.tokenizer->filename() == "tekken.json";
    const bool model = !tiktoken && !tekken && entry.tokenizer->extension() == ".model";
    std::expected<tokenizer::TokenizerSpec, tokenizer::Error> spec =
        std::unexpected(tokenizer::Error{tokenizer::Rule::kFormat, ""});
    if (tekken) {
      auto parsed = tokenizer::ReadTekkenTokenizer(*read);
      if (parsed) {
        spec = std::move(parsed->spec);
        assets.tekken_settings = std::move(parsed->model_settings);
      } else {
        spec = std::unexpected(parsed.error());
      }
    } else if (tiktoken) {
      auto config = kept("tokenizer_config.json");
      if (!config) return std::unexpected(config.error());
      if (!*config)
        return Error(std::format("{}: tiktoken.model override requires kept tokenizer_config.json",
                                 entry.tokenizer->string()));
      spec = tokenizer::ReadHfTiktokenTokenizer(*read, **config);
    } else {
      spec =
          model ? tokenizer::ReadSentencePieceTokenizer(*read) : tokenizer::ReadHfTokenizer(*read);
    }
    if (!spec)
      return Error(std::format("{}: {}", entry.tokenizer->string(), spec.error().ToString()));
    if (!tiktoken && !tekken) {
      if (auto applied = configure(*spec); !applied) return std::unexpected(applied.error());
    }
    assets.spec = std::move(*spec);
    assets.from = entry.tokenizer->string();
    // A GGUF's own template still applies unless that is overridden too.
    if (const std::string kv = KeptGguf(target); !kv.empty() && !entry.chat_template) {
      auto bytes = target.ReadMetadata(kv);
      if (!bytes) return Error(std::format("{}: {}", kv, bytes.error().ToString()));
      auto gguf = tokenizer::ReadGgufTokenizer(std::as_bytes(std::span(*bytes)));
      if (!gguf) return Error(std::format("{}: {}", kv, gguf.error().ToString()));
      if (gguf->has_chat_template) gguf_template = std::move(gguf->chat_template);
    }
  } else if (const std::string kv = KeptGguf(target); !kv.empty()) {
    auto bytes = target.ReadMetadata(kv);
    if (!bytes) {
      return Error(std::format("{}: {}", kv, bytes.error().ToString()));
    }
    auto read = tokenizer::ReadGgufTokenizer(std::as_bytes(std::span(*bytes)));
    if (!read) {
      return Error(std::format("{}: {}", kv, read.error().ToString()));
    }
    assets.spec = std::move(read->spec);
    assets.from = kv;
    if (read->has_chat_template) gguf_template = std::move(read->chat_template);
  } else {
    const bool model = !Keeps(target, "tokenizer.json") && Keeps(target, "tokenizer.model");
    const std::string_view name = model ? "tokenizer.model" : "tokenizer.json";
    auto data = kept(name);
    if (!data) return std::unexpected(data.error());
    // A slow tokenizer's files alone (Qwen3-TTS's checkpoints): read as the
    // fast layout its class converts to (tokenizer::ReadHfSlowTokenizer).
    if (!*data && Keeps(target, "vocab.json") && Keeps(target, "merges.txt") &&
        Keeps(target, "tokenizer_config.json")) {
      std::array<std::string, 3> text;
      for (std::size_t i = 0;
           const auto* const file : {"vocab.json", "merges.txt", "tokenizer_config.json"}) {
        auto meta = target.ReadMetadata(file);
        if (!meta) return Error(std::format("{}: {}", file, meta.error().ToString()));
        text.at(i++) = std::move(*meta);
      }
      auto spec = tokenizer::ReadHfSlowTokenizer(text[0], text[1], text[2]);
      if (!spec) return Error("vocab.json and merges.txt: " + spec.error().ToString());
      assets.spec = std::move(*spec);
      assets.from = "vocab.json";
    } else if (!*data && Keeps(target, "tiktoken.model") &&
               Keeps(target, "tokenizer_config.json")) {
      auto tiktoken_meta = target.ReadMetadata("tiktoken.model");
      if (!tiktoken_meta)
        return Error(std::format("tiktoken.model: {}", tiktoken_meta.error().ToString()));
      auto config_meta = target.ReadMetadata("tokenizer_config.json");
      if (!config_meta)
        return Error(std::format("tokenizer_config.json: {}", config_meta.error().ToString()));
      auto spec = tokenizer::ReadHfTiktokenTokenizer(*tiktoken_meta, *config_meta);
      if (!spec) return Error("tiktoken.model: " + spec.error().ToString());
      assets.spec = std::move(*spec);
      assets.from = "tiktoken.model";
    } else if (!*data && Keeps(target, "tekken.json")) {
      auto tekken_meta = target.ReadMetadata("tekken.json");
      if (!tekken_meta)
        return Error(std::format("tekken.json: {}", tekken_meta.error().ToString()));
      auto parsed = tokenizer::ReadTekkenTokenizer(*tekken_meta);
      if (!parsed) return Error("tekken.json: " + parsed.error().ToString());
      assets.spec = std::move(parsed->spec);
      assets.tekken_settings = std::move(parsed->model_settings);
      assets.from = "tekken.json";
    } else if (!*data) {
      // Self-contained artifacts (owner, 2026-11-16): never fall back to a
      // source checkpoint; an import that kept no tokenizer is redone.
      return Error(std::format(
          "the artifact keeps no tokenizer (GGUF metadata, tokenizer.json, tokenizer.model, "
          "tiktoken.model, tekken.json or a slow tokenizer's files): re-import it from its "
          "source, or set models.{}.tokenizer to override",
          entry.name));
    } else {
      auto spec = model ? tokenizer::ReadSentencePieceTokenizer(**data)
                        : tokenizer::ReadHfTokenizer(**data);
      if (!spec) return Error(std::format("{}: {}", name, spec.error().ToString()));
      if (auto applied = configure(*spec); !applied) return std::unexpected(applied.error());
      assets.spec = std::move(*spec);
      assets.from = std::string(name);
    }
  }
  if (entry.chat_template) {
    auto read = ReadRegularFile(*entry.chat_template, kMaxTokenizerBytes);
    if (!read) return std::unexpected(read.error());
    assets.chat_template = std::move(*read);
    return assets;
  }
  if (gguf_template) {
    assets.chat_template = std::move(gguf_template);
    return assets;
  }
  auto text = kept("chat_template.jinja");
  if (!text) {
    return std::unexpected(text.error());
  }
  assets.chat_template = std::move(*text);
  if (!assets.chat_template) {
    for (const auto* const name : {"chat_template.json", "tokenizer_config.json"}) {
      auto kept_json = kept(name);
      if (!kept_json) return std::unexpected(kept_json.error());
      if (!*kept_json) continue;
      auto parsed = json::Parse(**kept_json);
      if (!parsed) return Error(std::format("{}: invalid JSON", name));
      const auto root = parsed->root();
      const auto value = root.is_object() ? root.find("chat_template") : std::optional(root);
      if (!value) continue;
      if (value->is_string()) {
        assets.chat_template = std::string(value->string());
      } else if (value->is_array()) {
        // Transformers can store several named templates; select its default.
        for (std::size_t i = 0; i < value->size(); ++i) {
          const auto item = value->at(i);
          const auto key = item.is_object() ? item.find("name") : std::nullopt;
          const auto body = item.is_object() ? item.find("template") : std::nullopt;
          if (key && key->is_string() && key->string() == "default" && body && body->is_string())
            assets.chat_template = std::string(body->string());
        }
      }
      if (assets.chat_template) break;
    }
  }
  return assets;
}

std::expected<ModelSettings, std::string> ResolveSettings(const config::ModelEntry& entry,
                                                          const ArtifactFacts& facts,
                                                          const Calibration* calibration,
                                                          bool plain, bool trained_max,
                                                          std::uint64_t l2_cache_bytes) {
  ModelSettings s;
  s.name = entry.name;
  s.architecture = facts.architecture;
  s.container = facts.container;
  s.composition = facts.composition;
  s.pipeline = facts.pipeline;
  s.pair_encoder = facts.pair_encoder;
  s.drafter = entry.drafter.has_value();
  s.drafter_mtp = facts.drafter_mtp;
  if (facts.composition && entry.Text("kv_cache_encoding"))
    return Error("KV cache encoding is not a composition setting");
  if (auto mode = entry.Text("placement")) {
    if (facts.composition || (*mode != "auto" && *mode != "single" && *mode != "tp2" &&
                              *mode != "ep2" && *mode != "pp2" && *mode != "hybrid"))
      return Error("invalid device placement");
    s.placement = {*mode, SettingSource::kOverride, "explicit device placement"};
  }
  if (auto mode = entry.Text("indexer_precision")) {
    if (facts.composition || (*mode != "f16" && *mode != "fp4"))
      return Error("invalid indexer precision");
    s.indexer_precision = {*mode, SettingSource::kOverride,
                           *mode == "fp4" && !facts.has_sparse_indexer
                               ? "no effect: no supported sparse indexer"
                               : "explicit index scoring precision"};
  }
  const auto kv = entry.Text("kv_cache_encoding").value_or("f16");
  const auto kv_enc = components::KvCacheEncodingOf(kv);
  if (!kv_enc || kv != facts.kv_cache_encoding)
    return Error("KV cache setting differs from the authenticated source facts");
  if (kv != "f16" &&
      (facts.composition || (entry.drafter ? !facts.composed_spec : !facts.target_spec)))
    return Error("quantized KV requires an authenticated model");
  s.kv_cache_encoding = {
      kv, entry.Text("kv_cache_encoding") ? SettingSource::kOverride : SettingSource::kDerived,
      kv == "f16" ? "exact dense-attention contract encoding"
                  : "explicit lossy KV state override; never calibrated"};
  const auto recurrent = entry.Text("recurrent_state_encoding");
  if (facts.composition && recurrent)
    return Error("recurrent state encoding is not a composition setting");
  if (recurrent.value_or("") != facts.recurrent_state_encoding ||
      (recurrent && !components::RecurrentStateEncodingOf(*recurrent)))
    return Error("recurrent state setting differs from the authenticated source facts");
  s.recurrent_state_encoding = {recurrent ? std::string(*recurrent) : std::string("default"),
                                recurrent ? SettingSource::kOverride : SettingSource::kDerived,
                                recurrent ? "explicit recurrent (Gated DeltaNet) state encoding"
                                          : "each recurrent component's default state encoding"};
  const auto fp4_choice = entry.Text("fp4_activation_encoding");
  if (facts.composition && fp4_choice)
    return Error("FP4 activation encoding is not a composition setting");
  if (fp4_choice && *fp4_choice != "q8_1" && *fp4_choice != "fp4" && *fp4_choice != "mxfp8")
    return Error("unknown FP4 activation encoding");
  const auto fp8_choice = entry.Text("fp8_activation_encoding");
  if (facts.composition && fp8_choice)
    return Error("FP8 activation encoding is not a composition setting");
  if (fp8_choice && *fp8_choice != "fp8" && *fp8_choice != "bf16")
    return Error("unknown FP8 activation encoding");
  const Calibration none;
  const Calibration& cal = calibration != nullptr ? *calibration : none;
  const auto basis = [&](std::string_view key) { return OverrideBasis(entry, key); };
  // Model switching: resolved as the configuration was read (an LLM's).
  const auto switching = [&]<typename T>(std::string_view key, T value) {
    const bool set = entry.overrides.contains(key);
    return Setting<T>{std::move(value), set ? SettingSource::kOverride : SettingSource::kDerived,
                      set ? basis(key) : std::format("client.{}", key)};
  };
  s.switching_policy =
      switching("switching_policy", std::string(config::ToString(entry.switching.policy)));
  s.model_turn_seconds = switching("model_turn_seconds", entry.switching.model_turn_seconds);
  s.minimum_run_seconds = switching("minimum_run_seconds", entry.switching.minimum_run_seconds);
  s.max_switch_pauses = switching("max_switch_pauses", entry.switching.max_switch_pauses);
  if (const auto cls = entry.Text("max_request_class")) {
    s.max_request_class =
        Setting<std::string>{*cls, SettingSource::kOverride, basis("max_request_class")};
  } else {
    s.max_request_class = Setting<std::string>{"interactive", SettingSource::kFallback,
                                               "the default: hints may give either class"};
  }

  if (s.pair_encoder) {
    const auto limit = static_cast<std::int64_t>(facts.trained_context.value_or(0));
    const auto context = entry.Integer("context").value_or(limit);
    const auto slots = entry.Integer("max_slots").value_or(components::kMaxSpatialOwners);
    if (context < 4 || context > limit || slots < 1 ||
        std::cmp_greater(slots, components::kMaxSpatialOwners))
      return Error("invalid pair encoder context or batch width");
    s.context =
        Pick<std::uint32_t>(U32(entry.Integer("context")), basis("context"), {}, {},
                            static_cast<std::uint32_t>(limit), "pair encoder positions", 0, {});
    s.max_slots = Pick<std::uint32_t>(U32(entry.Integer("max_slots")), basis("max_slots"), {}, {},
                                      components::kMaxSpatialOwners, "typed batch width", 0, {});
    return s;
  }
  if (s.composition) {
    s.image_size = Pick<std::uint32_t>(U32(entry.Integer("image_size")), basis("image_size"), {},
                                       {}, {}, {}, kImageSize, "the image runner's default");
    s.image_steps = Pick<std::uint32_t>(U32(entry.Integer("image_steps")), basis("image_steps"), {},
                                        {}, {}, {}, kImageSteps, "the image runner's default");
    return s;
  }
  const std::string& arch = facts.architecture;
  // The architecture's serving recipe (its mapping's data).
  const spec::ServingRecipe& recipe = Recipe(arch, facts.container);
  if (trained_max && !facts.trained_context)
    return Error(std::format("{} maximum-context qualification needs trained-context metadata",
                             recipe.name.empty() ? std::string_view(arch) : recipe.name));
  // The hook's runner is the checkpoint's trained maximum itself.
  const std::uint32_t runner =
      trained_max ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                        *facts.trained_context, std::numeric_limits<std::uint32_t>::max()))
                  : ContextCeilingOf(facts);
  if (runner == 0) {
    return Error(std::format("no runner for architecture {}", arch));
  }
  for (const auto& [key, value] : entry.overrides) {
    const config::ModelKeySpec* spec = config::FindModelKey(key);
    if (spec != nullptr && !KeyAppliesTo(key, facts)) {
      s.ignored.push_back(
          std::format("{} (a setting unsupported by this model's capabilities)", key));
    }
  }

  // The context: within the checkpoint's trained context and the runner's
  // position tables.
  std::uint32_t ceiling = runner;
  std::string ceiling_from = std::format("the {} runner's {}", arch, runner);
  if (facts.trained_context && *facts.trained_context >= config::kMinContext &&
      *facts.trained_context < runner) {
    ceiling = static_cast<std::uint32_t>(*facts.trained_context);
    ceiling_from = std::format("{} {}", facts.trained_context_from, ceiling);
    if (!facts.trained_context_cause.empty())
      ceiling_from += std::format(": {}", facts.trained_context_cause);
  } else if (facts.trained_context) {
    ceiling_from = std::format("{} {}, the {} runner's {}", facts.trained_context_from,
                               *facts.trained_context, arch, runner);
  }
  if (const auto context = entry.Integer("context")) {
    if (std::cmp_greater(*context, ceiling)) {
      return Error(std::format("context {} is outside {}'s supported range {} to {} ({})", *context,
                               arch, config::kMinContext, ceiling, ceiling_from));
    }
    s.context = {static_cast<std::uint32_t>(*context), SettingSource::kOverride, basis("context")};
  } else if (recipe.default_context != 0 && ceiling >= recipe.default_context) {
    // The wider scalar envelope is explicit opt-in; retain the checked default.
    s.context = {recipe.default_context, SettingSource::kDerived,
                 std::format("bounded {} default; wider context opt-in", recipe.name)};
  } else if (ceiling < config::kDefaultContext) {
    s.context = {ceiling, SettingSource::kDerived, ceiling_from};
  } else {
    s.context = {config::kDefaultContext, SettingSource::kFallback,
                 std::format("the default, within {}", ceiling_from)};
  }
  // A default within the approved envelope (the target's approval's
  // default context, its joined rule domains', and its configured
  // drafter's): a default the approval refuses would never start, and a
  // wider one than its joined recipes is an explicit opt-in.
  if (s.context.source != SettingSource::kOverride) {
    const auto within = [&](const Approval* approval) -> std::expected<void, std::string> {
      if (approval == nullptr || approval->max_context == 0) return {};
      const auto selected = ApprovedDefaultContext(*approval);
      if (!selected) return std::unexpected(selected.error());
      const std::uint32_t bound = *selected;
      if (s.context.value <= bound) return {};
      s.context = {bound, SettingSource::kDerived,
                   std::format("the approved {} envelope's {}", approval->label, bound)};
      return {};
    };
    if (auto ok = within(facts.approval); !ok) return Error(ok.error());
    if (entry.drafter)
      if (auto ok = within(facts.drafter_approval); !ok) return Error(ok.error());
    if (facts.approval == nullptr && facts.target_spec.has_value()) {
      const spec::Mapping* mapping = spec::FindMapping(arch, facts.container);
      if (mapping != nullptr) {
        const auto selected = MappingDefaultContext(
            *mapping, facts.policy_gates,
            {.architecture = facts.source_architecture, .container = facts.container});
        if (!selected) return Error(selected.error());
        const std::uint32_t bound = *selected;
        if (bound != 0 && s.context.value > bound) {
          s.context = {
              bound, SettingSource::kDerived,
              std::format("the {} mapping's joined envelope {}",
                          recipe.name.empty() ? std::string_view(arch) : recipe.name, bound)};
        }
      }
    }
  }
  const std::uint32_t context = s.context.value;

  // Speculation: with a drafter, unless turned off.
  if (plain) {
    s.speculation = {false, SettingSource::kOverride, "--plain"};
  } else if (entry.Bool("speculation") == false) {
    s.speculation = {false, SettingSource::kOverride, basis("speculation")};
  } else if (!entry.drafter) {
    s.speculation = {false, SettingSource::kDerived, "no drafter"};
    if (entry.Bool("speculation").value_or(false)) {
      s.ignored.emplace_back("speculation (no drafter)");
    }
  } else if (const auto on = entry.Bool("speculation")) {
    s.speculation = {*on, SettingSource::kOverride, basis("speculation")};
  } else {
    s.speculation = {true, SettingSource::kDerived,
                     std::format("the drafter ({})", facts.drafter_architecture)};
  }
  const bool speculative = s.speculation.value;

  // FP4 weights' product activations (D-130 as amended by G6a): the value
  // is the alias's choice; the reason says what each served stage packs.
  {
    const std::string fp4(fp4_choice.value_or("mxfp8"));
    const bool drafter_fp4 = speculative && facts.drafter_fp4_weights;
    std::string reason;
    if (!facts.target_fp4_weights && !drafter_fp4) {
      reason = fp4_choice ? "no effect: no served stage holds FP4 weights"
                          : "no served stage holds FP4 weights";
    } else if (fp4 == "fp4") {
      reason =
          "explicit lossy FP4 activations (W4A4) override for every stage, on FP4 tensor cores "
          "(Q8_1 elsewhere); never calibrated";
    } else if (fp4_choice && fp4 == "mxfp8") {
      const bool any_mxfp4 =
          facts.target_mxfp4_weights || (speculative && facts.drafter_mxfp4_weights);
      reason = any_mxfp4
                   ? "explicit: MXFP4 weights' activations at MXFP8 (block-scaled MMA) for every "
                     "stage, the drafter's included, on FP4 tensor cores (NVFP4 weights and other "
                     "devices at Q8_1)"
                   : "explicit, no effect: no served stage holds MXFP4 weights; NVFP4 weights' "
                     "activations at Q8_1";
    } else if (fp4_choice) {
      reason = drafter_fp4 ? "explicit: Q8_1 activations for every stage, the drafter's included"
                           : "explicit: FP4 weights' activations at Q8_1";
    } else {
      if (!facts.target_fp4_weights) {
        reason = "the target holds no FP4 weights";
      } else if (facts.target_mxfp4_weights) {
        reason =
            "the target's MXFP4 weights' activations at MXFP8 (block-scaled MMA) and any NVFP4 "
            "weights' at Q8_1, on FP4 tensor cores (D-130, G6a)";
      } else {
        reason =
            "the target's NVFP4 weights' activations at Q8_1 (D-130; MXFP8 reaches MXFP4 weights "
            "only)";
      }
      if (drafter_fp4)
        reason +=
            "; the drafter's at FP4 (W4A4) on FP4 tensor cores, its default (D-130; set \"q8_1\" "
            "for Q8_1)";
    }
    s.fp4_activation_encoding = {
        fp4, fp4_choice ? SettingSource::kOverride : SettingSource::kDerived, std::move(reason)};
  }

  // Block-FP8 weights' declared activations (FP8P): the value is the
  // alias's choice; the reason says whether it acts.
  {
    const std::string fp8(fp8_choice.value_or("fp8"));
    std::string reason;
    if (!facts.target_declared_fp8) {
      reason = fp8_choice ? "no effect: the target holds no FP8 weights whose checkpoint declares "
                            "FP8 activations"
                          : "the target holds no FP8 weights whose checkpoint declares FP8 "
                            "activations";
    } else if (fp8 == "bf16") {
      reason =
          "explicit: the declared FP8 activations stay BF16 (W8A16 tile products), on every "
          "device";
    } else {
      reason = std::string(fp8_choice ? "explicit: " : "") +
               "the checkpoint's declared FP8 activations (W8A8, FP8 tensor cores) at prefill "
               "rows on GPUs with hardware FP8 (kHwFp8, e.g. sm_89/sm_120/sm_121); W8A16 "
               "elsewhere (FP8P; set \"bf16\" for W8A16)";
    }
    s.fp8_activation_encoding = {
        fp8, fp8_choice ? SettingSource::kOverride : SettingSource::kDerived, std::move(reason)};
  }

  // Speed trades: calibrated on the machine, else M3's measured constants.
  const bool bounded = recipe.bounded;
  // The prompt chunk (rule 11: the fastest measured option within memory):
  // a recipe's own measured rows where it names them, else the engine's
  // measured default (D2f-2d: no family keeps a retired runner's constant).
  // A qualified envelope's policy rule names its own chunk below, and the
  // state layout's real bounds cap any chunk at Setup.
  const bool deep = recipe.deep_context != 0 && context > recipe.deep_context;
  const bool own_rows = recipe.prefill_rows != 0;
  const bool dynamic_chunk = facts.prefill_geometry.valid && !bounded;
  const std::uint32_t rows = [&] {
    if (dynamic_chunk) {
      return DerivePrefillChunkFromGeometry(facts.prefill_geometry, context, 0, 0, l2_cache_bytes);
    }
    if (deep) return recipe.deep_prefill_rows;
    if (own_rows) return recipe.prefill_rows;
    return spec::kDefaultServingRecipe.prefill_rows;
  }();
  const std::string prefill_reason = [&] {
    if (dynamic_chunk) {
      return l2_cache_bytes > 0U
                 ? std::string(
                       "derived from model geometry and device L2 cache (MoE saturation, "
                       "L2 working set, mask plane, workspace)")
                 : std::string(
                       "derived from model geometry (MoE saturation, mask plane, workspace)");
    }
    if (own_rows && bounded) {
      return std::format("bounded {} runner envelope; uncalibrated", recipe.family);
    }
    if (deep) {
      return std::format("measured on a GB10 (above {} tokens: the mask's memory)",
                         Grouped(recipe.deep_context));
    }
    if (own_rows) {
      return std::string("measured on a GB10");
    }
    return std::format(
        "the engine's default, measured on a GB10{}",
        bounded ? std::format(" (outside a qualified {} envelope)", recipe.family) : std::string());
  }();
  if (const auto keep = U32(entry.Integer("yoco_keep_rows"))) {
    s.yoco_keep_rows = {*keep, SettingSource::kOverride, basis("yoco_keep_rows")};
  }
  s.prefill_chunk = Pick<std::uint32_t>(U32(entry.Integer("prefill_chunk")), basis("prefill_chunk"),
                                        cal.prefill_chunk, cal.basis, {}, {}, rows, prefill_reason);
  s.max_slots = Pick<std::uint32_t>(
      U32(entry.Integer("max_slots")), basis("max_slots"), cal.max_slots, cal.basis, {}, {},
      kDefaultSlots,
      bounded ? "cooperative cohort default; uncalibrated" : "the knee measured on a GB10 (D-104)");
  // The approved envelopes (the target's approval's and its configured
  // drafter's; D-119's qualified envelope defaults): within them by
  // default, as the context is above, the basis saying so; an override past
  // one is served unqualified, with a warning (D-102: no refusal for want
  // of a qualification; real bounds, the stored context among them, hold).
  const auto envelope = [&](const Approval* approval) {
    if (approval == nullptr) return;
    const auto past = [&](std::string_view what) {
      s.warnings.push_back(std::format(
          "{} is past the approved {} envelope ({} tokens, {} owners{}): "
          "served, unqualified",
          what, approval->label, approval->max_context, approval->max_slots,
          approval->wide_context != 0 ? std::format(", one above {} tokens", approval->wide_context)
                                      : std::string()));
    };
    if (approval->max_context != 0 && context > approval->max_context &&
        s.context.source == SettingSource::kOverride)
      past(std::format("context {}", context));
    std::uint32_t owners = approval->max_slots;
    if (approval->wide_context != 0 && context > approval->wide_context) owners = 1;
    if (owners == 0 || s.max_slots.value <= owners) return;
    if (s.max_slots.source == SettingSource::kOverride) {
      past(std::format("max_slots {}", s.max_slots.value));
    } else {
      s.max_slots = {owners, SettingSource::kDerived,
                     owners == approval->max_slots
                         ? std::format("the approved {} envelope's {}", approval->label, owners)
                         : std::format("the approved {} envelope's one owner above {} tokens",
                                       approval->label, approval->wide_context)};
    }
  };
  envelope(facts.approval);
  if (entry.drafter) envelope(facts.drafter_approval);
  if (facts.approval == nullptr && recipe.wide_context != 0 && context > recipe.wide_context &&
      s.max_slots.value > 1) {
    if (s.max_slots.source != SettingSource::kOverride) {
      s.max_slots = {1, SettingSource::kDerived,
                     std::format("the {} recipe's one owner above {} tokens", recipe.name,
                                 recipe.wide_context)};
    }
  }
  // A mapping can name its own prompt chunk even before an artifact has a
  // performance receipt. Apply it consistently on both sides of qualification.
  const auto* mapping = facts.target_spec ? spec::FindMapping(arch, facts.container) : nullptr;
  const bool mapped_chunk =
      mapping && std::ranges::any_of(mapping->policies, [](const spec::PolicyRule& rule) {
        return rule.prefill_chunk != 0U;
      });
  if (bounded || mapped_chunk ||
      (facts.approval != nullptr &&
       spec::FindMapping(facts.approval->architecture, facts.approval->container) != nullptr)) {
    // A recipe qualified at a prompt chunk (Gemma 4's bounded recipes: a
    // context of at most 8,192 and four owners; Muse Glimmer's 2,048 rows)
    // names it in its mapping's policy rule for the envelope (spec/mapping.h
    // PolicyRule::prefill_chunk); larger contexts and cohorts take the default.
    std::uint32_t recipe_chunk = 0;
    const std::string_view label = facts.approval != nullptr ? facts.approval->label : recipe.name;
    if (facts.approval != nullptr) {
      const auto rule =
          ApprovedRule(*facts.approval, {.context = context, .slots = s.max_slots.value});
      if (!rule) return Error(rule.error());
      if (*rule != nullptr) recipe_chunk = (*rule)->prefill_chunk;
    } else if (facts.target_spec.has_value()) {
      if (mapping != nullptr) {
        const auto rule = spec::DefaultRule(
            *mapping, facts.policy_gates, {.context = context, .slots = s.max_slots.value},
            {.architecture = facts.source_architecture, .container = facts.container});
        if (!rule) return Error(rule.error());
        if (*rule != nullptr) recipe_chunk = (*rule)->prefill_chunk;
      }
    }
    if (recipe_chunk != 0 && s.prefill_chunk.source == SettingSource::kFallback) {
      s.prefill_chunk.value = recipe_chunk;
      s.prefill_chunk.basis = facts.approval ? std::format("qualified {} serving envelope", label)
                                             : std::format("mapped {} serving envelope", label);
    }
  }
  // Settings never assert component/backend capacity. The common serving
  // policy intersects those facts after source admission; this bound is the
  // actual request-slot representation, independent of model family.
  if (s.max_slots.value == 0 || s.max_slots.value > engine::kMaxRequestSlots)
    return Error("max_slots exceeds the request-slot representation");
  s.prefill_floor_tok_s = Pick<std::uint32_t>(
      U32(entry.Integer("prefill_floor_tok_s")), basis("prefill_floor_tok_s"),
      cal.prefill_floor_tok_s, cal.basis, {}, {}, config::kDefaultPrefillFloor, "the default");
  s.decode_floor_tok_s = Pick<std::uint32_t>(
      U32(entry.Integer("decode_floor_tok_s")), basis("decode_floor_tok_s"), cal.decode_floor_tok_s,
      cal.basis, {}, {}, config::kDefaultDecodeFloor, "the default");
  s.recompute_ms_per_token = Pick<double>(
      entry.Real("recompute_ms_per_token"), basis("recompute_ms_per_token"),
      cal.recompute_ms_per_token, cal.basis, {}, {}, kRecomputeMsPerToken,
      bounded ? "provisional recompute cost; uncalibrated"
              : "the slowest prefill measured on a GB10 (M3's; uncalibrated for this model)");

  // Sampling defaults: the checkpoint's own, else OpenAI's.
  const std::string& sampled = facts.sampling_from;
  s.temperature = Pick<double>(entry.Real("temperature"), basis("temperature"), {}, {},
                               facts.temperature, sampled, 1.0, "OpenAI's default");
  s.top_p = Pick<double>(entry.Real("top_p"), basis("top_p"), {}, {}, facts.top_p, sampled, 1.0,
                         "OpenAI's default");
  // The sampler takes a float, as a request's top_p (api.cc).
  if (static_cast<float>(s.top_p.value) <= 0.0F) {
    return Error(std::format("top_p {} is 0 as the sampler's float", s.top_p.value));
  }
  s.top_k = Pick<std::uint32_t>(U32(entry.Integer("top_k")), basis("top_k"), {}, {},
                                U32(facts.top_k), sampled, 0, "off");
  s.min_p =
      Pick<double>(entry.Real("min_p"), basis("min_p"), {}, {}, facts.min_p, sampled, 0.0, "off");
  s.reasoning_start = {std::string(), SettingSource::kFallback,
                       "none until the vocabulary is read"};
  s.reasoning_end = s.reasoning_start;
  s.chat_template_kwargs = {std::string(), SettingSource::kFallback,
                            "none: the template's own defaults"};
  if (const auto kwargs = entry.Text("chat_template_kwargs")) {
    if (!kwargs->empty()) {
      const auto parsed = chat::ParseTemplateKwargs(*kwargs, 64);
      if (!parsed) return Error(std::format("chat_template_kwargs: {}", parsed.error()));
    }
    s.chat_template_kwargs = {*kwargs, SettingSource::kOverride, basis("chat_template_kwargs")};
  }

  // Drafting.
  const std::optional<std::int64_t> draft_rows = entry.Integer("draft_rows");
  const auto default_depth = recipe.default_draft_rows;
  const auto asked = draft_rows.value_or(default_depth);
  if (asked <= 0 || std::cmp_greater_equal(asked, UINT32_MAX))
    return Error("draft_rows must leave room for its anchor in uint32 rows");
  if (facts.drafter_block && draft_rows && std::cmp_greater(asked, *facts.drafter_block))
    return Error("draft_rows exceeds the stored block proposal bound");
  std::optional<std::uint32_t> derived;
  std::string derived_basis;
  if (facts.drafter_block && *facts.drafter_block < default_depth) {
    derived = static_cast<std::uint32_t>(*facts.drafter_block);
    derived_basis = "stored block proposal bound";
  } else if (facts.drafter_block && facts.drafter_anchor_row) {
    // An anchor-row block drafter (DFlash2) drafts its whole trained block
    // a pass: its rows are one pass however many it proposes, and its
    // conv's taps were trained at that block (D-gate, slice P2b).
    derived = static_cast<std::uint32_t>(*facts.drafter_block);
    derived_basis = "the drafter's trained block";
  }
  s.draft_rows = Pick<std::uint32_t>(U32(draft_rows), basis("draft_rows"), {}, {}, derived,
                                     derived_basis, default_depth, "serving performance default");

  // DeepSeek V4's waves and prefill arithmetic.
  std::optional<config::WaveForm> form;
  if (const std::string text = entry.Text("wave_form").value_or(""); text == "plain") {
    form = config::WaveForm::kPlain;
  } else if (text == "speculative") {
    form = config::WaveForm::kSpeculative;
  } else if (text == "auto") {
    form = config::WaveForm::kAuto;
  }
  s.wave_form = Pick<config::WaveForm>(form, basis("wave_form"), {}, {}, {}, {},
                                       config::WaveForm::kAuto, "chosen by counted acceptance");
  // By width: the fallback, then the widths calibrated, then the widths an
  // override names; the source is the last layer that gave any.
  // No fallback cost: a width unmeasured is measured in service (both forms
  // alternate there until its first calibration, which then takes effect;
  // execution/adaptive_wave_mode.h, docs/engine-components.md "The speed
  // policy").
  std::vector<double> costs(config::kMaxWaveCostWidths, 0.0);
  std::string measured_widths;
  for (std::size_t w = 0; w < cal.wave_costs.size() && w < costs.size(); ++w) {
    if (const std::optional<double> cost = cal.wave_costs[w]; cost.has_value()) {
      costs[w] = *cost;
      measured_widths += std::format("{}{}", measured_widths.empty() ? "" : ", ", w + 1);
    }
  }
  const std::vector<double> asked_costs = entry.Reals("wave_costs").value_or(std::vector<double>{});
  s.wave_costs_override_count = asked_costs.size();
  for (std::size_t w = 0; w < asked_costs.size() && w < costs.size(); ++w) {
    costs[w] = asked_costs[w];
  }
  const std::string measured = measured_widths.empty()
                                   ? std::string()
                                   : std::format("widths {} {}", measured_widths, cal.basis);
  if (!asked_costs.empty()) {
    s.wave_costs = {std::move(costs), SettingSource::kOverride,
                    std::format("{}, widths 1 to {}{}{}", basis("wave_costs"), asked_costs.size(),
                                measured.empty() ? "" : "; ", measured)};
  } else if (!measured.empty()) {
    s.wave_costs = {std::move(costs), SettingSource::kCalibrated,
                    measured + "; the rest measured in service"};
  } else {
    s.wave_costs = {std::move(costs), SettingSource::kFallback,
                    "measured in service, widths 1 to 8"};
  }
  // Probe charges, starting averages and plain wave times by width: the
  // widths recorded, then the widths an override names (0 in either:
  // measured in service). Each is where the service starts; its own
  // measurement replaces it (execution/adaptive_wave_mode.h).
  const auto by_width = [&](std::string_view key, const auto& recorded_values) {
    std::vector<double> values(config::kMaxWaveCostWidths, 0.0);
    std::string recorded;
    for (std::size_t w = 0; w < recorded_values.size() && w < values.size(); ++w) {
      if (const std::optional<double> value = recorded_values[w]; value.has_value()) {
        values[w] = *value;
        recorded += std::format("{}{}", recorded.empty() ? "" : ", ", w + 1);
      }
    }
    const std::vector<double> asked = entry.Reals(key).value_or(std::vector<double>{});
    for (std::size_t w = 0; w < asked.size() && w < values.size(); ++w) {
      values[w] = asked[w];
    }
    if (!asked.empty()) {
      return Setting<std::vector<double>>{
          std::move(values), SettingSource::kOverride,
          std::format("{}, widths 1 to {}", basis(key), asked.size())};
    }
    if (!recorded.empty()) {
      return Setting<std::vector<double>>{
          std::move(values), SettingSource::kCalibrated,
          std::format("widths {} {}; the rest measured in service", recorded, cal.basis)};
    }
    return Setting<std::vector<double>>{std::move(values), SettingSource::kFallback,
                                        "measured in service"};
  };
  s.probe_charges = by_width("probe_charges", cal.probe_charges);
  s.wave_kept = by_width("wave_kept", cal.wave_kept);
  s.plain_wave_ms = by_width("plain_wave_ms", cal.plain_wave_ms);
  // MTP head extent and wave preferences.
  constexpr std::uint32_t kDefaultMtpDraftVocab = 98304;
  const std::optional<std::uint32_t> derived_draft_vocab =
      recipe.default_draft_vocab == 0 && facts.drafter_mtp && speculative &&
              facts.vocabulary > kDefaultMtpDraftVocab
          ? std::optional<std::uint32_t>{kDefaultMtpDraftVocab}
          : std::nullopt;
  s.draft_vocab = Pick<std::uint32_t>(U32(entry.Integer("draft_vocab")), basis("draft_vocab"), {},
                                      {}, derived_draft_vocab,
                                      "derived MTP draft head prefix for >96K vocabularies",
                                      recipe.default_draft_vocab, "measured on a GB10");
  // Settings report the same actual prefix bound as prepared execution.
  const auto head_rows =
      facts.drafter_head_rows ? facts.drafter_head_rows : facts.drafter_selected_rows;
  if (facts.drafter_mtp && speculative && head_rows &&
      (s.draft_vocab.value == 0 || s.draft_vocab.value > *head_rows)) {
    s.draft_vocab.basis += std::format(" ({} requested; actual draft head has {} rows)",
                                       s.draft_vocab.value, *head_rows);
    s.draft_vocab.value = *head_rows;
    if (s.draft_vocab.source == SettingSource::kFallback)
      s.draft_vocab.source = SettingSource::kDerived;
  }
  if (facts.target_spec) {
    s.bound_spec = speculative ? facts.composed_spec : facts.target_spec;
    if (!s.bound_spec)
      return Error(facts.composed_spec_error.empty()
                       ? "component calibration has no active composed spec identity"
                       : facts.composed_spec_error);
  }
  if (speculative && facts.composed_draft_vocab &&
      *facts.composed_draft_vocab !=
          (s.draft_vocab.value == 0 ? head_rows.value_or(facts.vocabulary) : s.draft_vocab.value))
    return Error("artifact facts were derived for a different draft vocabulary");

  std::optional<double> derived_depth_cost;
  if (recipe.default_depth_cost_ratio == 0 && facts.drafter_mtp && !facts.has_moe &&
      facts.target_weight_bytes > 0 && facts.drafter_weight_bytes > 0 && s.draft_rows.value >= 3) {
    const auto t = static_cast<double>(facts.target_weight_bytes);
    const auto d = static_cast<double>(facts.drafter_weight_bytes);
    const auto k = static_cast<double>(s.draft_rows.value);
    derived_depth_cost = (t + (k * d)) / (t + ((k - 1.0) * d));
  }
  s.depth_cost_ratio =
      Pick<double>(entry.Real("depth_cost_ratio"), basis("depth_cost_ratio"), cal.depth_cost_ratio,
                   cal.basis, derived_depth_cost, "derived from target/drafter weight bytes",
                   recipe.default_depth_cost_ratio, "measured on a GB10");
  s.shared_wave_depth =
      Pick<std::uint32_t>(U32(entry.Integer("shared_wave_depth")), basis("shared_wave_depth"), {},
                          {}, {}, {}, recipe.default_shared_wave_depth, "measured on a GB10");
  // A wave's drafts never exceed a step's.
  if (s.shared_wave_depth.value > s.draft_rows.value) {
    s.shared_wave_depth.value = s.draft_rows.value;
    s.shared_wave_depth.basis += std::format(" (at most draft_rows, {})", s.draft_rows.value);
  }
  s.draft_wave_max =
      Pick<std::uint32_t>(U32(entry.Integer("draft_wave_max")), basis("draft_wave_max"), {}, {}, {},
                          {}, recipe.default_draft_wave_max, "measured on a GB10");
  s.wave_lanes = Pick<bool>(entry.Bool("wave_lanes"), basis("wave_lanes"), {}, {}, {}, {},
                            recipe.default_wave_lanes,
                            "enabled when admitted backend lanes and workspace permit");
  s.exact_verify = Pick<bool>(entry.Bool("exact_verify"), basis("exact_verify"), {}, {}, {}, {},
                              false, "off: row-invariant verify plans are slower (D-092)");
  s.image_reduced_decode =
      Pick<bool>(entry.Bool("image_reduced_decode"), basis("image_reduced_decode"), {}, {}, {}, {},
                 false, "off: lossy against the reference processor's full decode (P3a-3c's gate)");
  constexpr std::uint32_t kSpeculativeWaveReadAlign = 2048;
  const std::optional<std::uint32_t> derived_wave_align =
      (speculative && recipe.default_wave_read_align < kSpeculativeWaveReadAlign)
          ? std::optional<std::uint32_t>{kSpeculativeWaveReadAlign}
          : std::nullopt;
  s.wave_read_align =
      Pick<std::uint32_t>(U32(entry.Integer("wave_read_align")), basis("wave_read_align"), {}, {},
                          derived_wave_align, "speculative plan reuse across depths",
                          recipe.default_wave_read_align, "the plans' reuse across depths");
  s.wave_read_buckets = Pick<std::uint32_t>(
      U32(entry.Integer("wave_read_buckets")), basis("wave_read_buckets"), {}, {}, {}, {},
      recipe.default_wave_read_buckets, "decode attention reads a wider class's masked cells");
  s.min_draft_confidence =
      Pick<double>(entry.Real("min_draft_confidence"), basis("min_draft_confidence"), {}, {}, {},
                   {}, 0.0, "disabled by default");
  const bool has_drafter = entry.drafter || !facts.drafter_architecture.empty();
  const bool qualified_class =
      facts.pipeline == spec::PipelineKind::kLlm && recipe.multirow_verify_qualified &&
      (recipe.multirow_verify_head_dims.empty() ||
       (!facts.attention_head_dims.empty() &&
        std::ranges::all_of(facts.attention_head_dims,
                            [&](std::uint32_t head) {
                              return std::ranges::contains(recipe.multirow_verify_head_dims, head);
                            }))) &&
      !facts.unqualified_verify_components;
  const bool qualified_container = facts.container == "gguf" || facts.container == "safetensors" ||
                                   facts.container == "exl3" || facts.container == "mlx";
  // History drafts are on wherever multi-row verify is qualified (a capability,
  // not a family's speed switch): with a drafter, multi-row verify is already
  // proven on the model (hybrid mode); without one, on all qualified containers
  // (GGUF, safetensors, EXL3, MLX) verified by llmp_verify_equiv_check.
  const bool hybrid_default = has_drafter && s.speculation.value;
  const bool by_default =
      hybrid_default || (!has_drafter && qualified_class && qualified_container);
  const auto history_default =
      s.exact_verify.value ? kDefaultHistoryRows : kDefaultDenseHistoryRows;
  const std::uint32_t default_history_rows = by_default ? history_default : 0U;
  const auto* reason = by_default ? "a qualified verify without a drafter; waves by measured cost"
                                  : "off by default";
  s.history_rows = Pick<std::uint32_t>(
      U32(entry.Integer("history_rows")), basis("history_rows"), {}, {}, {}, {},
      default_history_rows,
      hybrid_default ? "hybrid history-copy speculation alongside drafter" : reason);
  // A derived false only means there is no neural drafter. An explicit
  // opt-out (including --plain) also rules out history-copy verification.
  if (!s.speculation.value && s.speculation.source == SettingSource::kOverride) {
    if (s.history_rows.source == SettingSource::kOverride && s.history_rows.value != 0)
      s.ignored.emplace_back("history_rows (speculation disabled)");
    s.history_rows = {0U, SettingSource::kDerived, "speculation disabled"};
  }
  if (!has_drafter && s.history_rows.value != 0 && !qualified_class &&
      facts.diagnostic_unqualified_verify) {
    s.history_rows.basis += " (diagnostic: an unqualified verify, for measurement)";
  } else if (!has_drafter && s.history_rows.value != 0 && !qualified_class) {
    return Error(std::format(
        "history_rows needs a qualified multi-row verify, and {}'s is not{} (qualified: its "
        "output's quality against an independent reference measured within that reference's "
        "own batch sensitivity; docs/experiments/m35-history-copy-drafts)",
        arch,
        (recipe.multirow_verify_qualified && !recipe.multirow_verify_head_dims.empty())
            ? std::format(" for head sizes {} (measured: {})", HeadSizes(facts.attention_head_dims),
                          HeadSizes(recipe.multirow_verify_head_dims))
            : std::string()));
  }
  // D-092's exact verify holds where it was proved bit for bit (the
  // recipe's exact_verify_qualified on Gemma 3 4B and Gemma 4 26B-A4B/31B
  // GGUF stores: docs/experiments/
  // m35-vq-verify-equivalence), needs a speculative verify, and its row
  // products take at most kExactVerifyRows columns (kernels/ggml's
  // kRowInvariantColumns).
  const bool exact_verify_heads_ok =
      recipe.exact_verify_head_dims.empty() ||
      (!facts.attention_head_dims.empty() &&
       std::ranges::all_of(facts.attention_head_dims, [&](std::uint32_t head) {
         return std::ranges::contains(recipe.exact_verify_head_dims, head);
       }));
  s.exact_verify_qualified = recipe.exact_verify_qualified && qualified_class &&
                             exact_verify_heads_ok && !facts.unproved_exact_verify_components &&
                             facts.container == "gguf";
  if (s.exact_verify.value) {
    constexpr std::uint32_t kExactVerifyRows = 8;
    // qualified_class: the measured head sizes, and no per-layer side inputs
    // or KV-shared attention (Gemma 4 E2B/E4B, unproved).
    if (!s.exact_verify_qualified)
      return Error(std::format(
          "exact_verify is qualified only where its verify rows were proved equal to one-row "
          "decodes bit for bit (Gemma 3 4B, Gemma 4 26B-A4B and 31B GGUF stores), and this {} {} "
          "store is not",
          arch, facts.container));
    const std::uint32_t verify_rows = [&]() -> std::uint32_t {
      const std::uint32_t max_draft =
          std::max(has_drafter ? s.draft_rows.value : 0U, s.history_rows.value);
      return max_draft != 0 ? max_draft + 1 : 0U;
    }();
    if (verify_rows == 0)
      return Error("exact_verify needs speculation (a drafter or history_rows)");
    if (verify_rows > kExactVerifyRows)
      return Error(
          std::format("exact_verify takes at most {} verify rows (D-092's row "
                      "products), and this model's verify has {}",
                      kExactVerifyRows, verify_rows));
  }
  return s;
}

std::expected<ReasoningSettings, std::string> ResolveReasoning(const config::ModelEntry& entry,
                                                               const FindToken& find) {
  ReasoningSettings settings;
  const bool has_angle_pair = find(kThinkStart) && find(kThinkEnd);
  const bool has_bracket_pair = find(kMistralThinkStart) && find(kMistralThinkEnd);
  const auto one = [&](std::string_view key, std::string_view angle_marker,
                       std::string_view bracket_marker,
                       Setting<std::string>& into) -> std::expected<void, std::string> {
    if (const auto text = entry.Text(key)) {
      if (!text->empty() && !find(*text)) {
        return Error(std::format("{} {} is not a token of the model's vocabulary", key,
                                 base::Printable(*text)));
      }
      into = {*text, SettingSource::kOverride, OverrideBasis(entry, key)};
      return {};
    }
    if (has_angle_pair) {
      into = {std::string(angle_marker), SettingSource::kDerived, "a token of the vocabulary"};
    } else if (has_bracket_pair) {
      into = {std::string(bracket_marker), SettingSource::kDerived, "a token of the vocabulary"};
    } else {
      into = {std::string(), SettingSource::kFallback,
              "the vocabulary has no <think> or [THINK] pair"};
    }
    return {};
  };
  if (auto r = one("reasoning_start", kThinkStart, kMistralThinkStart, settings.start); !r)
    return std::unexpected(r.error());
  if (auto r = one("reasoning_end", kThinkEnd, kMistralThinkEnd, settings.end); !r)
    return std::unexpected(r.error());
  return settings;
}

std::expected<void, std::string> ResolveReasoning(ModelSettings& settings,
                                                  const config::ModelEntry& entry,
                                                  const FindToken& find) {
  auto resolved = ResolveReasoning(entry, find);
  if (!resolved) return std::unexpected(resolved.error());
  settings.reasoning_start = std::move(resolved->start);
  settings.reasoning_end = std::move(resolved->end);
  return {};
}

std::vector<ModelSettings::Line> ModelSettings::Lines() const {
  std::vector<Line> lines;
  const auto add = [&](std::string_view key, const auto& setting) {
    lines.push_back({.key = key,
                     .value = Text(setting.value),
                     .source = setting.source,
                     .basis = setting.basis});
  };
  for (const config::ModelKeySpec& spec : config::ModelKeys()) {
    if (!spec.setting) {
      continue;
    }
    const std::uint8_t kind = composition ? config::kCompositionModels : config::kArtifactModels;
    if ((spec.kinds & kind) == 0 || !KeyAppliesTo(spec, *this)) {
      continue;
    }
    const std::string_view k = spec.key;
    if (k == "placement") {
      add(k, placement);
    } else if (k == "indexer_precision") {
      add(k, indexer_precision);
    } else if (k == "kv_cache_encoding") {
      add(k, kv_cache_encoding);
    } else if (k == "recurrent_state_encoding") {
      add(k, recurrent_state_encoding);
    } else if (k == "fp4_activation_encoding") {
      add(k, fp4_activation_encoding);
    } else if (k == "fp8_activation_encoding") {
      add(k, fp8_activation_encoding);
    } else if (k == "context") {
      add(k, context);
    } else if (k == "speculation") {
      add(k, speculation);
    } else if (k == "yoco_keep_rows") {
      add(k, yoco_keep_rows);
    } else if (k == "prefill_chunk") {
      add(k, prefill_chunk);
    } else if (k == "max_slots") {
      add(k, max_slots);
    } else if (k == "prefill_floor_tok_s") {
      add(k, prefill_floor_tok_s);
    } else if (k == "decode_floor_tok_s") {
      add(k, decode_floor_tok_s);
    } else if (k == "recompute_ms_per_token") {
      add(k, recompute_ms_per_token);
    } else if (k == "temperature") {
      add(k, temperature);
    } else if (k == "top_p") {
      add(k, top_p);
    } else if (k == "top_k") {
      add(k, top_k);
    } else if (k == "min_p") {
      add(k, min_p);
    } else if (k == "reasoning_start") {
      add(k, reasoning_start);
    } else if (k == "reasoning_end") {
      add(k, reasoning_end);
    } else if (k == "chat_template_kwargs") {
      add(k, chat_template_kwargs);
    } else if (k == "draft_rows") {
      add(k, draft_rows);
    } else if (k == "wave_form") {
      add(k, wave_form);
    } else if (k == "wave_costs") {
      add(k, wave_costs);
    } else if (k == "probe_charges") {
      add(k, probe_charges);
    } else if (k == "wave_kept") {
      add(k, wave_kept);
    } else if (k == "plain_wave_ms") {
      add(k, plain_wave_ms);
    } else if (k == "draft_vocab") {
      add(k, draft_vocab);
    } else if (k == "depth_cost_ratio") {
      add(k, depth_cost_ratio);
    } else if (k == "shared_wave_depth") {
      add(k, shared_wave_depth);
    } else if (k == "draft_wave_max") {
      add(k, draft_wave_max);
    } else if (k == "min_draft_confidence") {
      add(k, min_draft_confidence);
    } else if (k == "history_rows") {
      add(k, history_rows);
    } else if (k == "wave_lanes") {
      add(k, wave_lanes);
    } else if (k == "exact_verify") {
      add(k, exact_verify);
    } else if (k == "image_reduced_decode") {
      add(k, image_reduced_decode);
    } else if (k == "wave_read_align") {
      add(k, wave_read_align);
    } else if (k == "wave_read_buckets") {
      add(k, wave_read_buckets);
    } else if (k == "switching_policy") {
      add(k, switching_policy);
    } else if (k == "model_turn_seconds") {
      add(k, model_turn_seconds);
    } else if (k == "minimum_run_seconds") {
      add(k, minimum_run_seconds);
    } else if (k == "max_switch_pauses") {
      add(k, max_switch_pauses);
    } else if (k == "max_request_class") {
      add(k, max_request_class);
    } else if (k == "image_size") {
      add(k, image_size);
    } else if (k == "image_steps") {
      add(k, image_steps);
    }
  }
  return lines;
}

std::string ModelSettings::Summary() const {
  std::string out;
  for (const Line& line : Lines()) {
    out += std::format("{}{}={} ({})", out.empty() ? "" : " ", line.key, line.value,
                       SourceName(line.source));
  }
  return out;
}

int PrintSettings(const config::NodeConfig& config, bool json_output, std::FILE* out,
                  std::FILE* log, std::uint64_t l2_cache_bytes) {
  const auto say = [log](std::string_view text) {
    const std::string line = std::format("llmp-runtime: {}\n", base::Printable(text));
    (void)std::fwrite(line.data(), 1, line.size(), log);
  };
  const fs::path& store = config.storage.installed;
  bool failed = false;
  std::string text = json_output ? R"({"models":[)" : "";
  bool first = true;
  for (const config::ModelEntry& entry : config.models) {
    OpenedModelArtifacts opened;
    auto facts = ReadArtifactFacts(entry, store, &opened, {}, config.dev_pair.enabled);
    if (!facts) {
      say(std::format("model {}: {}", entry.name, facts.error()));
      failed = true;
      continue;
    }
    // Its calibration as registration would read it (calibration.h).
    CalibrationRead calibration{.calibration = std::nullopt, .note = "none", .refused = false};
    if (!facts->composition) {
      if (auto uncalibrated = ResolveSettings(entry, *facts, nullptr, /*plain=*/false,
                                              /*trained_max=*/false, l2_cache_bytes)) {
        calibration = ReadCalibration(config.storage.state, CalibrationKeyOf(entry, *uncalibrated));
      }
    }
    auto settings = ResolveSettings(entry, *facts,
                                    calibration.calibration ? &*calibration.calibration : nullptr,
                                    /*plain=*/false, /*trained_max=*/false, l2_cache_bytes);
    if (!settings) {
      say(std::format("model {}: {}", entry.name, settings.error()));
      failed = true;
      continue;
    }
    if (!settings->composition) {
      auto assets = opened.target ? ReadChatAssets(*opened.target, entry)
                                  : std::expected<ChatAssets, std::string>(
                                        std::unexpected("opened target artifact is missing"));
      if (!assets) {
        say(std::format("model {}: {}", entry.name, assets.error()));
        failed = true;
        continue;
      }
      const auto& tokens = assets->spec.tokens;
      const FindToken find = [&](std::string_view t) -> std::optional<std::int32_t> {
        const auto it = std::ranges::find(tokens, t);
        return it == tokens.end() ? std::nullopt
                                  : std::optional(static_cast<std::int32_t>(it - tokens.begin()));
      };
      if (auto r = ResolveReasoning(*settings, entry, find); !r) {
        say(std::format("model {}: {}", entry.name, r.error()));
        failed = true;
        continue;
      }
    }
    if (json_output) {
      text += first ? "{\"name\":" : ",{\"name\":";
      json::AppendQuoted(entry.name, text);
      text += ",\"architecture\":";
      json::AppendQuoted(settings->composition ? "composition" : settings->architecture, text);
      text += ",\"settings\":{";
      bool first_line = true;
      for (const ModelSettings::Line& line : settings->Lines()) {
        text += std::format(R"({}"{}":{{"value":{},"source":"{}","basis":)", first_line ? "" : ",",
                            line.key, line.value, SourceName(line.source));
        json::AppendQuoted(line.basis, text);
        text += "}";
        first_line = false;
      }
      text += "},\"ignored\":[";
      for (std::size_t i = 0; i < settings->ignored.size(); ++i) {
        text += i == 0 ? "" : ",";
        json::AppendQuoted(settings->ignored[i], text);
      }
      text += "],\"warnings\":[";
      for (std::size_t i = 0; i < settings->warnings.size(); ++i) {
        text += i == 0 ? "" : ",";
        json::AppendQuoted(settings->warnings[i], text);
      }
      text += "],\"calibration\":";
      json::AppendQuoted(calibration.note, text);
      text += "}";
    } else {
      text += std::format("model {} ({}{}; calibration {})\n", entry.name,
                          settings->composition ? "composition" : settings->architecture,
                          settings->drafter ? ", with a drafter" : "",
                          base::Printable(calibration.note));
      for (const ModelSettings::Line& line : settings->Lines()) {
        text += std::format("  {:<26} {:<24} {:<10} {}\n", line.key, base::Printable(line.value),
                            SourceName(line.source), base::Printable(line.basis));
      }
      for (const std::string& ignored : settings->ignored) {
        text += std::format("  ignored: {}\n", ignored);
      }
      for (const std::string& warning : settings->warnings) {
        text += std::format("  warning: {}\n", warning);
      }
    }
    first = false;
  }
  if (json_output) {
    text += "]}\n";
  }
  (void)std::fwrite(text.data(), 1, text.size(), out);
  (void)std::fflush(out);
  (void)std::fflush(log);
  return failed ? 1 : 0;
}

}  // namespace llmp::runtime
