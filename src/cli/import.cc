// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "cli/import.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/schema.h"
#include "base/build_info.h"
#include "base/json.h"
#include "base/sha256.h"
#include "cli/cli.h"
#include "import/archive_input.h"
#include "import/decision_pipeline.h"
#include "import/files.h"
#include "import/image_pipeline.h"
#include "import/image_reuse.h"
#include "import/markov_head_fold.h"
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"
#include "import/writer.h"
#include "planner/partition.h"
#include "spec/mapping.h"
#include "spec/mappings/clef.h"
#include "spec/names.h"
#include "spec/stored.h"

namespace llmp::cli {
namespace {
int ImportImpl(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
               bool allow_auto_compose, std::string* captured_id = nullptr);
bool Print(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}
int Failure(std::FILE* err, const import::Error& error) {
  Print(err, "llmp import: " + error.ToString() + '\n');
  return kExitFailure;
}

std::expected<planner::Topology, std::string> ImportTopology(std::string_view path) {
  std::ifstream file(std::string(path), std::ios::binary);
  std::string text(1U << 20U, '\0');
  if (!file) return std::unexpected("cannot open topology file");
  file.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (file.bad()) return std::unexpected("cannot read topology file");
  if (!file.eof()) return std::unexpected("topology file must be smaller than 1 MiB");
  text.resize(static_cast<std::size_t>(file.gcount()));
  auto doc = artifact::json::Parse(text, true);
  if (!doc) return std::unexpected(doc.error().ToString());
  auto root = doc->root();
  namespace schema = artifact::schema;
  if (auto ok = schema::Object(root, {"devices", "links"}, {}, "topology"); !ok)
    return std::unexpected(ok.error().ToString());
  auto devices = schema::Get(root, "devices");
  auto links = schema::Get(root, "links");
  if (!schema::List(devices, 2, "devices") || devices.size() > planner::kMaxDevices ||
      !schema::List(links, 1, "links"))
    return std::unexpected(
        std::format("expected 2 to {} devices and at least one link", planner::kMaxDevices));
  planner::Topology topology;
  for (std::size_t i = 0; i < devices.size(); ++i) {
    auto d = devices.at(i);
    if (auto ok = schema::Object(d, {"id", "memory"}, {}, "device"); !ok)
      return std::unexpected(ok.error().ToString());
    auto id = schema::Int(schema::Get(d, "id"), 0, UINT32_MAX, "id");
    auto memory = schema::Int(schema::Get(d, "memory"), 1, schema::kMaxInt, "memory");
    if (!id) return std::unexpected(std::format("device[{}] {}", i, id.error().ToString()));
    if (!memory) return std::unexpected(std::format("device[{}] {}", i, memory.error().ToString()));
    topology.devices.push_back({static_cast<std::uint32_t>(*id), *memory});
  }
  for (std::size_t i = 0; i < links.size(); ++i) {
    auto l = links.at(i);
    if (auto ok = schema::Object(l, {"a", "b", "bytes_per_s", "latency_ns"}, {}, "link"); !ok)
      return std::unexpected(ok.error().ToString());
    auto a = schema::Int(schema::Get(l, "a"), 0, UINT32_MAX, "a");
    auto b = schema::Int(schema::Get(l, "b"), 0, UINT32_MAX, "b");
    auto bw = schema::Int(schema::Get(l, "bytes_per_s"), 1, schema::kMaxInt, "bytes_per_s");
    auto lat = schema::Int(schema::Get(l, "latency_ns"), 0, schema::kMaxInt, "latency_ns");
    if (!a) return std::unexpected(std::format("link[{}] {}", i, a.error().ToString()));
    if (!b) return std::unexpected(std::format("link[{}] {}", i, b.error().ToString()));
    if (!bw) return std::unexpected(std::format("link[{}] {}", i, bw.error().ToString()));
    if (!lat) return std::unexpected(std::format("link[{}] {}", i, lat.error().ToString()));
    topology.links.push_back({static_cast<std::uint32_t>(*a), static_cast<std::uint32_t>(*b),
                              static_cast<double>(*bw), static_cast<double>(*lat) * 1e-9});
  }
  if (auto valid = planner::Validate(topology); !valid) return std::unexpected(valid.error());
  return topology;
}

// What a publication did, first word of its result line; a replacement of
// an earlier import of the same identity (D-138) is reported on stderr.
std::string Outcome(const import::WriteResult& result, std::FILE* err) {
  if (result.replaced)
    Print(err, std::format("llmp import: replaced the earlier import of {} (content now {}){}\n",
                           result.id, result.content,
                           result.previous_in_use
                               ? "; a process still holds the earlier one, which the next "
                                 "import into this store removes"
                               : ""));
  if (result.path.filename() != result.id)
    return std::format("{} {} {}\n", result.reused ? "verified" : "published", result.id,
                       result.content);
  return std::format("{} {}\n", result.reused ? "verified" : "published", result.id);
}

// Records a published composition in the archive catalog when importing from
// an archive revision (matches `finish` in ImportImpl).
int RecordPublishedComposition(const std::optional<import::ArchiveInput>& archive,
                               const import::WriteResult& composition,
                               const import::Checkpoint& catalog_source, std::FILE* err) {
  if (!archive) return kExitOk;
  auto opened = artifact::OpenComposition(composition.path);
  if (!opened)
    return Failure(err, {.rule = import::Rule::kIo,
                         .reason = "published composition could not reopen for catalog recording"});
  if (auto recorded = import::RecordArchiveImport(*archive, catalog_source, *opened); !recorded) {
    Print(err,
          "llmp import: published; catalog event failed: " + recorded.error().ToString() + '\n');
    return kExitFailure;
  }
  return kExitOk;
}

// When an import reads only a sidecar subset (e.g. mtp.safetensors or
// joint_head.safetensors) from a multi-file archive variant, appends the
// sibling variant weight files so catalog recording identifies the variant.
void AppendArchiveVariantWeights(const import::ArchiveInput& archive,
                                 const std::vector<import::SourceFile>& read_files,
                                 std::vector<import::SourceFile>& out_files) {
  std::set<std::string> rels;
  std::error_code ec;
  for (const auto& f : read_files) {
    const auto resolved = std::filesystem::canonical(f.path, ec);
    if (ec) continue;
    const auto rel = resolved.lexically_relative(archive.revision).generic_string();
    if (!rel.empty() && !rel.starts_with("..")) rels.insert(rel);
  }
  for (const auto& variant : archive.variants) {
    const bool matches = std::ranges::any_of(variant.files, [&](const std::string& name) {
      return (name.ends_with(".safetensors") || name.ends_with(".pth")) && rels.contains(name);
    });
    if (!matches) continue;
    for (const auto& name : variant.files) {
      if (!name.ends_with(".safetensors") && !name.ends_with(".pth")) continue;
      if (rels.contains(name)) continue;
      const auto entry = archive.files.find(name);
      if (entry == archive.files.end() || !entry->second.present) continue;
      const auto full = archive.revision / name;
      if (!std::filesystem::is_regular_file(full, ec) || ec) continue;
      out_files.push_back({.name = name, .path = full, .bytes = entry->second.bytes});
      rels.insert(name);
    }
  }
}

// A speech pipeline (slice P6a-2g): a multi-codebook talker checkpoint's
// talker (its own mapping), its code predictor (`--component predictor`)
// and the codec checkpoint's decoder (`--component codec`), each imported
// as a component artifact, composed as a speech composition: the talker
// the token stage with its post-final-norm tap, the predictor reading it,
// then the codec (which the frames' codes feed, spec::PipelineStagesOf).
int ImportSpeech(const std::filesystem::path& source, const std::filesystem::path& store,
                 const std::filesystem::path& codec, std::uint64_t metadata,
                 std::string_view variant, bool strict_links, bool no_archive_event, std::FILE* out,
                 std::FILE* err, std::string* captured_id = nullptr) {
  const std::string source_text = source.string();
  const std::string store_text = store.string();
  const std::string codec_text = codec.string();
  const std::string mib = std::to_string(metadata >> 20U);
  struct Part {
    std::string_view role, component;
    const std::string* from;
    std::string id;
  };
  // Detect checkpoint variant from config.json (Qwen3-TTS optional speaker
  // encoder or Breeze-TTS-2 text encoder), bounded by --metadata-mib and
  // confined to `source`.
  bool has_speaker_encoder = false;
  bool is_breeze = false;
  if (const auto cfg_path = source / "config.json"; import::ResolvesInside(source, cfg_path)) {
    std::error_code ec;
    const bool is_file = std::filesystem::is_regular_file(cfg_path, ec);
    if (!ec && is_file) {
      const auto cfg_size = std::filesystem::file_size(cfg_path, ec);
      if (!ec && cfg_size > metadata)
        return Failure(err,
                       {.rule = import::Rule::kUnsupported,
                        .reason = std::format("config.json ({} bytes) exceeds --metadata-mib ({})",
                                              cfg_size, metadata)});
      if (!ec) {
        std::ifstream cfg_in(cfg_path, std::ios::binary);
        std::string cfg_text((std::istreambuf_iterator<char>(cfg_in)),
                             std::istreambuf_iterator<char>());
        if (auto doc = base::json::Parse(cfg_text); doc && doc->root().is_object()) {
          if (const auto mt = doc->root().find("model_type");
              mt && mt->is_string() && mt->string() == "breeze") {
            is_breeze = true;
          } else if (const auto spk = doc->root().find("speaker_encoder_config");
                     spk && spk->is_object()) {
            has_speaker_encoder = true;
          }
        }
      }
    }
  }
  std::vector<Part> parts{Part{"talker", "", &source_text, {}},
                          Part{"predictor", "predictor", &source_text, {}},
                          Part{"codec", "codec", &codec_text, {}}};
  if (is_breeze) {
    parts.push_back(Part{"text_encoder", "text_encoder", &source_text, {}});
  } else if (has_speaker_encoder) {
    parts.push_back(Part{"speaker_encoder", "speaker_encoder", &source_text, {}});
  }
  for (auto& part : parts) {
    std::vector<std::string_view> args{*part.from, "--store", store_text, "--metadata-mib", mib};
    if (strict_links) args.emplace_back("--strict-links");
    if (no_archive_event) args.emplace_back("--no-archive-event");
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    if (!part.component.empty()) {
      args.emplace_back("--component");
      args.push_back(part.component);
    }
    if (const int code = ImportImpl(args, out, err, false, &part.id); code != 0) return code;
    if (part.id.size() != 64)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
  }
  std::vector<spec::Stage> stages;
  std::vector<std::string> architectures;
  for (const auto& part : parts) {
    auto opened = artifact::Artifact::Open(store / part.id);
    if (!opened || opened->id() != part.id)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} artifact does not reopen", part.role)});
    auto model = spec::StoredSpec(*opened);
    if (!model || model->stages.size() != 1)
      return Failure(err,
                     {.rule = import::Rule::kUnsupported,
                      .reason = std::format("the {} artifact holds no one-stage spec", part.role)});
    stages.push_back(std::move(model->stages.front()));
    architectures.push_back(opened->model().architecture);
  }
  // Components in sorted role order:
  //   3-part Qwen3-TTS: codec (0), predictor (1), talker (2)
  //   4-part Qwen3-TTS Base: codec (0), predictor (1), speaker_encoder (2), talker (3)
  //   4-part Breeze-TTS-2: codec (0), predictor (1), talker (2), text_encoder (3)
  spec::ModelSpec composed{.pipeline = spec::PipelineKind::kSpeech, .stages = {}};
  auto& talker = stages[0];
  talker.name = "talker";
  talker.artifact = has_speaker_encoder ? 3 : 2;
  talker.taps.push_back(
      spec::FeatureTap{.name = "hidden", .layer = 0, .point = spec::TapPoint::kPostFinalNorm});
  auto& predictor = stages[1];
  predictor.name = "predictor";
  predictor.artifact = 1;
  predictor.reads = {{.stage = "talker", .kind = spec::ReadKind::kTap, .name = "hidden"}};
  auto& codec_stage = stages[2];
  codec_stage.name = "codec";
  codec_stage.artifact = 0;
  if (is_breeze) {
    auto& text_enc_stage = stages[3];
    text_enc_stage.name = "text_encoder";
    text_enc_stage.artifact = 3;
  } else if (has_speaker_encoder) {
    auto& speaker_stage = stages[3];
    speaker_stage.name = "speaker_encoder";
    speaker_stage.artifact = 2;
  }
  composed.stages = std::move(stages);
  spec::Canonicalize(composed);
  if (auto valid = spec::Validate(composed); !valid)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the speech composition's spec: " + valid.error()});
  if (auto graph = spec::PipelineStagesOf(composed); !graph)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the speech composition's stages: " + graph.error()});
  const auto& info = base::GetBuildInfo();
  const std::string build =
      info.commit.empty() ? "unknown" : std::string(info.commit) + (info.modified ? ".dirty" : "");
  std::vector<artifact::CompositionComponent> components{
      {.role = "codec", .artifact = parts[2].id, .architecture = architectures[2]},
      {.role = "predictor", .artifact = parts[1].id, .architecture = architectures[1]}};
  if (has_speaker_encoder) {
    components.push_back(
        {.role = "speaker_encoder", .artifact = parts[3].id, .architecture = architectures[3]});
  }
  components.push_back(
      {.role = "talker", .artifact = parts[0].id, .architecture = architectures[0]});
  if (is_breeze) {
    components.push_back(
        {.role = "text_encoder", .artifact = parts[3].id, .architecture = architectures[3]});
  }
  auto composition = import::WriteComposition({
      .store = store,
      .lock = nullptr,
      .build = build,
      .architecture = is_breeze ? "BreezeTTSSpeechPipeline" : "Qwen3TTSSpeechPipeline",
      .components = std::move(components),
      .files = {},
      .expected = {},
      .spec = std::move(composed),
      .variant = std::string(variant),
  });
  if (!composition) return Failure(err, composition.error());
  if (captured_id != nullptr) *captured_id = composition->id;
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  auto archive = import::FindArchiveInput(source);
  if (!archive) return Failure(err, archive.error());
  if (*archive && !no_archive_event) {
    auto talker_source = import::SelectArchiveSource(**archive, source);
    if (!talker_source) return Failure(err, talker_source.error());
    auto talker_ckpt = import::ReadCheckpoint(*talker_source);
    if (!talker_ckpt) return Failure(err, talker_ckpt.error());
    import::Checkpoint catalog_source{};
    catalog_source.components.push_back(std::move(*talker_ckpt));
    if (import::ResolvesInside((*archive)->revision, codec)) {
      auto codec_source = import::SelectArchiveSource(**archive, codec);
      if (codec_source) {
        if (auto codec_ckpt = import::ReadCheckpoint(*codec_source); codec_ckpt) {
          std::error_code ec;
          const bool in_variant = std::ranges::any_of(codec_ckpt->files, [&](const auto& f) {
            const auto resolved = std::filesystem::canonical(f.path, ec);
            if (ec) return false;
            const auto rel = resolved.lexically_relative((*archive)->revision).generic_string();
            return rel.ends_with(".safetensors") &&
                   std::ranges::any_of((*archive)->variants, [&](const auto& v) {
                     return std::ranges::contains(v.files, rel);
                   });
          });
          if (in_variant) catalog_source.components.push_back(std::move(*codec_ckpt));
        }
      }
    }
    return RecordPublishedComposition(*archive, *composition, catalog_source, err);
  }
  return kExitOk;
}

// A Whisper checkpoint: its encoder (`--component encoder`) and decoder
// (`--component decoder`), each imported as a component artifact, composed as a
// two-stage speech pipeline (slice WH).
int ImportWhisper(const std::filesystem::path& source, const std::filesystem::path& store,
                  std::uint64_t metadata, std::string_view variant,
                  const std::optional<import::ArchiveInput>& archive,
                  const import::Checkpoint& input, bool strict_links, bool no_archive_event,
                  std::FILE* out, std::FILE* err, std::string* captured_id = nullptr) {
  const std::string source_text = source.string();
  const std::string store_text = store.string();
  const std::string mib = std::to_string(metadata >> 20U);
  struct Part {
    std::string_view role, component;
    std::string id;
  };
  std::array<Part, 3> parts{Part{"encoder", "encoder", {}}, Part{"cross_kv", "cross_kv", {}},
                            Part{"decoder", "decoder", {}}};
  for (auto& part : parts) {
    std::vector<std::string_view> args{source_text, "--store",     store_text,    "--metadata-mib",
                                       mib,         "--component", part.component};
    if (strict_links) args.emplace_back("--strict-links");
    if (no_archive_event) args.emplace_back("--no-archive-event");
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    if (const int code = ImportImpl(args, out, err, false, &part.id); code != 0) return code;
    if (part.id.size() != 64)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
  }
  std::vector<spec::Stage> stages;
  std::vector<std::string> architectures;
  for (const auto& part : parts) {
    auto opened = artifact::Artifact::Open(store / part.id);
    if (!opened || opened->id() != part.id)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} artifact does not reopen", part.role)});
    auto model = spec::StoredSpec(*opened);
    if (!model || model->stages.size() != 1)
      return Failure(err,
                     {.rule = import::Rule::kUnsupported,
                      .reason = std::format("the {} artifact holds no one-stage spec", part.role)});
    stages.push_back(std::move(model->stages.front()));
    architectures.push_back(opened->model().architecture);
  }
  // Components in sorted role order (cross_kv 0, decoder 1, encoder 2); stages
  // in pipeline order (encoder 0 -> artifact 2, cross_kv 1 -> artifact 0,
  // decoder 2 -> artifact 1).
  spec::ModelSpec composed{.pipeline = spec::PipelineKind::kSpeech, .stages = {}};
  stages[0].name = "encoder";
  stages[0].artifact = 2;
  stages[1].name = "cross_kv";
  stages[1].artifact = 0;
  stages[2].name = "decoder";
  stages[2].artifact = 1;
  composed.stages = std::move(stages);
  spec::Canonicalize(composed);
  if (auto valid = spec::Validate(composed); !valid)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the whisper composition's spec: " + valid.error()});
  if (auto graph = spec::PipelineStagesOf(composed); !graph)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the whisper composition's stages: " + graph.error()});
  const auto& info = base::GetBuildInfo();
  const std::string build =
      info.commit.empty() ? "unknown" : std::string(info.commit) + (info.modified ? ".dirty" : "");
  auto composition = import::WriteComposition({
      .store = store,
      .lock = nullptr,
      .build = build,
      .architecture = "WhisperForConditionalGeneration",
      .components =
          {{.role = "cross_kv", .artifact = parts[1].id, .architecture = architectures[1]},
           {.role = "decoder", .artifact = parts[2].id, .architecture = architectures[2]},
           {.role = "encoder", .artifact = parts[0].id, .architecture = architectures[0]}},
      .files = {},
      .expected = {},
      .spec = std::move(composed),
      .variant = std::string(variant),
  });
  if (!composition) return Failure(err, composition.error());
  if (captured_id != nullptr) *captured_id = composition->id;
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  if (archive && !no_archive_event) {
    import::Checkpoint catalog_source{};
    import::Checkpoint weights_part{};
    weights_part.files = input.files;
    catalog_source.components.push_back(std::move(weights_part));
    return RecordPublishedComposition(archive, *composition, catalog_source, err);
  }
  return kExitOk;
}

// A Kokoro-82M checkpoint: predictor, acoustic, source and generator stages,
// composed as a four-stage speech pipeline keeping config.json and voices/*.pt
// verbatim in the composition (slice P6c).
int ImportKokoro(const std::filesystem::path& source, const std::filesystem::path& store,
                 std::uint64_t metadata, std::string_view variant,
                 const std::optional<import::ArchiveInput>& archive,
                 const import::Checkpoint& input, bool strict_links, bool no_archive_event,
                 std::FILE* out, std::FILE* err, std::string* captured_id = nullptr) {
  const std::string source_text = source.string();
  const std::string store_text = store.string();
  const std::string mib = std::to_string(metadata >> 20U);
  struct Part {
    std::string_view role, component;
    std::string id;
  };
  // Pipeline order: predictor (0), acoustic (1), source (2), generator (3).
  std::array<Part, 4> parts{Part{"predictor", "predictor", {}}, Part{"acoustic", "acoustic", {}},
                            Part{"source", "source", {}}, Part{"generator", "generator", {}}};
  for (auto& part : parts) {
    std::vector<std::string_view> args{source_text, "--store",     store_text,    "--metadata-mib",
                                       mib,         "--component", part.component};
    if (strict_links) args.emplace_back("--strict-links");
    if (no_archive_event) args.emplace_back("--no-archive-event");
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    if (const int code = ImportImpl(args, out, err, false, &part.id); code != 0) return code;
    if (part.id.size() != 64)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
  }
  std::vector<spec::Stage> stages;
  std::vector<std::string> architectures;
  for (const auto& part : parts) {
    auto opened = artifact::Artifact::Open(store / part.id);
    if (!opened || opened->id() != part.id)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} artifact does not reopen", part.role)});
    auto model = spec::StoredSpec(*opened);
    if (!model || model->stages.size() != 1)
      return Failure(err,
                     {.rule = import::Rule::kUnsupported,
                      .reason = std::format("the {} artifact holds no one-stage spec", part.role)});
    stages.push_back(std::move(model->stages.front()));
    architectures.push_back(opened->model().architecture);
  }
  // Components in sorted role order: acoustic (0), generator (1), predictor (2), source (3).
  spec::ModelSpec composed{.pipeline = spec::PipelineKind::kSpeech, .stages = {}};
  stages[0].name = "predictor";
  stages[0].artifact = 2;
  stages[1].name = "acoustic";
  stages[1].artifact = 0;
  stages[2].name = "source";
  stages[2].artifact = 3;
  stages[3].name = "generator";
  stages[3].artifact = 1;
  composed.stages = std::move(stages);
  spec::Canonicalize(composed);
  if (auto valid = spec::Validate(composed); !valid)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the kokoro composition's spec: " + valid.error()});
  if (auto graph = spec::PipelineStagesOf(composed); !graph)
    return Failure(err, {.rule = import::Rule::kUnsupported,
                         .reason = "the kokoro composition's stages: " + graph.error()});

  // Collect config.json and voices/*.pt as kept composition files, bounded by
  // --metadata-mib and confined to `source`.
  std::vector<import::SourceFile> kept_files;
  std::uint64_t kept_bytes = 0;
  const auto add_kept = [&](const std::filesystem::path& path,
                            std::string name) -> std::expected<void, import::Error> {
    if (!import::ResolvesInside(source, path)) {
      return std::unexpected(
          import::Error{.rule = import::Rule::kEscape,
                        .reason = "kokoro metadata file resolves outside source directory"});
    }
    auto opened = import::OpenCheckpointFile(path, import::kNoItem);
    if (!opened) return std::unexpected(opened.error());
    std::uint64_t next_total = 0;
    if (__builtin_add_overflow(kept_bytes, opened->bytes, &next_total) || next_total > metadata) {
      return std::unexpected(
          import::Error{.rule = import::Rule::kBounds,
                        .reason = "kokoro kept metadata exceeds --metadata-mib budget"});
    }
    kept_bytes = next_total;
    kept_files.push_back({
        .name = std::move(name),
        .path = path,
        .bytes = opened->bytes,
        .device = opened->device,
        .inode = opened->inode,
    });
    return {};
  };
  if (auto ok = add_kept(source / "config.json", "config.json"); !ok)
    return Failure(err, ok.error());
  std::error_code ec;
  const auto voices_dir = source / "voices";
  if (std::filesystem::is_directory(voices_dir, ec) && !ec) {
    std::vector<std::filesystem::path> voice_paths;
    std::filesystem::directory_iterator v_it(voices_dir, ec);
    if (ec) {
      return Failure(err,
                     {.rule = import::Rule::kIo, .reason = "cannot list kokoro voices directory"});
    }
    for (const auto& entry : v_it) {
      std::error_code item_ec;
      const bool regular = entry.is_regular_file(item_ec);
      if (item_ec) continue;
      if (regular && entry.path().extension() == ".pt") {
        voice_paths.push_back(entry.path());
      }
    }
    std::ranges::sort(voice_paths);
    for (const auto& vp : voice_paths) {
      if (auto ok = add_kept(vp, "voices/" + vp.filename().string()); !ok)
        return Failure(err, ok.error());
    }
  }
  std::vector<std::optional<base::Sha256Digest>> kept_expected;
  if (archive) {
    auto identities = import::ArchiveFileIdentities(*archive, kept_files);
    if (!identities) return Failure(err, identities.error());
    kept_expected = std::move(*identities);
  }
  const auto& info = base::GetBuildInfo();
  const std::string build =
      info.commit.empty() ? "unknown" : std::string(info.commit) + (info.modified ? ".dirty" : "");
  auto composition = import::WriteComposition({
      .store = store,
      .lock = nullptr,
      .build = build,
      .architecture = "KokoroModel",
      .components =
          {{.role = "acoustic", .artifact = parts[1].id, .architecture = architectures[1]},
           {.role = "generator", .artifact = parts[3].id, .architecture = architectures[3]},
           {.role = "predictor", .artifact = parts[0].id, .architecture = architectures[0]},
           {.role = "source", .artifact = parts[2].id, .architecture = architectures[2]}},
      .files = kept_files,
      .expected = std::move(kept_expected),
      .spec = std::move(composed),
      .variant = std::string(variant),
  });
  if (!composition) return Failure(err, composition.error());
  if (captured_id != nullptr) *captured_id = composition->id;
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  if (archive && !no_archive_event) {
    import::Checkpoint catalog_source{};
    catalog_source.files = std::move(kept_files);
    import::Checkpoint weights_part{};
    weights_part.files = input.files;
    catalog_source.components.push_back(std::move(weights_part));
    return RecordPublishedComposition(archive, *composition, catalog_source, err);
  }
  return kExitOk;
}
}  // namespace
int Import(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
           std::string* result_artifact_id) {
  return ImportImpl(args, out, err, true, result_artifact_id);
}

namespace {
int ImportImpl(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
               bool allow_auto_compose, std::string* captured_id) {
  const auto usage = [&]() {
    Print(err,
          "Usage: llmp import SOURCE --store DIRECTORY [--metadata-mib N] [--variant TAG]\n"
          "                   [--transcode q4_k|q4_0|q4_1] [--target TARGET_ID]\n"
          "                   [--component NAME [--draft-head IDS]]\n"
          "                   [--reuse-component ROLE=ARTIFACT_ID]...\n"
          "                   [--tp N | --shard tp2|ep2|pp2|hybrid | --topology FILE] [--rank "
          "all|R]\n"
          "                   [--engram DIR]\n"
          "  --engram DIR      resolve external Engram shards (DeepSeek-V4.1 shards 47/48)\n"
          "                    from DIR instead of searching archived/staged checkpoints\n"
          "  --variant TAG     tag this import (an import A/B): the tag is part of the\n"
          "                    artifact's identity and ID, so it coexists with the untagged\n"
          "                    import; without it, a re-import of the same model and quant\n"
          "                    replaces the earlier one under the same ID\n"
          "  --transcode FMT   opt-in lossy quantization (D-108 Clause 4) of eligible 2D\n"
          "                    F16/BF16/F32 linear weights to q4_k, q4_0, or q4_1 (refuses\n"
          "                    already-quantized checkpoints; default: preserve source)\n"
          "  --reuse-component explicitly reuse prepared image weights with matching\n"
          "                    spec, inventory and complete archive source identities;\n"
          "                    authenticates metadata, without rehashing payloads\n"
          "  --target ID       validate a drafter against this artifact in --store\n"
          "  --component NAME select a registered component mapping (a drafter's stage:\n"
          "                    mtp, dflash2, dspark, eagle3; transformer or vae for a configured\n"
          "                    spatial component)\n"
          "  --draft-head IDS  give the MTP drafter a selected draft head: IDS lists one\n"
          "                    decimal token ID a line, strictly ascending; their rows\n"
          "                    of the checkpoint's lm_head.weight become its head\n"
          "  --decision-backbone ID  import a decision release's joint head (beside the\n"
          "                    checkpoint) and compose it with this published backbone\n"
          "  --speech-codec DIR  import a speech talker checkpoint's talker and code\n"
          "                    predictor and DIR's codec decoder (Qwen3-TTS: the\n"
          "                    checkpoint's speech_tokenizer), composed as one speech\n"
          "                    pipeline for /v1/audio/speech\n");
    return kExitUsage;
  };
  if (args.empty() || args[0].empty() || args[0].starts_with('-')) return usage();
  std::filesystem::path source(args[0]);
  std::filesystem::path store;
  std::filesystem::path draft_head;
  std::optional<planner::Topology> topology;
  std::optional<std::uint32_t> rank;
  bool rank_seen = false;
  std::string placement = "auto";
  std::filesystem::path engram_dir;
  std::string_view component;
  std::string_view target_id;
  std::string_view decision_backbone;
  std::filesystem::path speech_codec;
  std::string_view variant;
  std::optional<format::Encoding> transcode;
  std::map<std::string_view, std::string_view, std::less<>> reuse;
  const auto artifact_id = [](std::string_view id) {
    return id.size() == 64 && std::ranges::all_of(id, [](char c) {
             return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
  };
  // Caller-owned checkpoint storage is bounded by the container readers.
  // This separate budget covers normalization and publication metadata.
  std::uint64_t metadata = std::uint64_t{4} << 30U;
  bool limit_seen = false;
  bool strict_links = false;
  bool no_archive_event = false;
  for (std::size_t i = 1; i < args.size();) {
    if (args[i] == "--strict-links") {
      strict_links = true;
      ++i;
      continue;
    }
    if (args[i] == "--no-archive-event") {
      no_archive_event = true;
      ++i;
      continue;
    }
    if (i + 1 == args.size() || args[i + 1].empty()) return usage();
    if (args[i] == "--store" && store.empty()) {
      store = args[i + 1];
    } else if (args[i] == "--metadata-mib" && !limit_seen) {
      std::uint64_t mib = 0;
      const auto parsed =
          std::from_chars(args[i + 1].data(), args[i + 1].data() + args[i + 1].size(), mib);
      if (parsed.ec != std::errc{} || parsed.ptr != args[i + 1].data() + args[i + 1].size() ||
          mib == 0 || mib > 65536)
        return usage();
      metadata = mib << 20U;
      limit_seen = true;
    } else if (args[i] == "--component" && component.empty() && spec::names::IsName(args[i + 1])) {
      component = args[i + 1];
    } else if (args[i] == "--target" && target_id.empty()) {
      target_id = args[i + 1];
    } else if (args[i] == "--reuse-component") {
      const auto split = args[i + 1].find('=');
      if (split == std::string_view::npos) return usage();
      const auto role = args[i + 1].substr(0, split);
      const auto id = args[i + 1].substr(split + 1);
      if (!spec::names::IsName(role) || !artifact_id(id) || !reuse.emplace(role, id).second)
        return usage();
    } else if (args[i] == "--decision-backbone" && decision_backbone.empty()) {
      decision_backbone = args[i + 1];
    } else if (args[i] == "--speech-codec" && speech_codec.empty()) {
      speech_codec = args[i + 1];
    } else if (args[i] == "--variant" && variant.empty() && artifact::schema::IsName(args[i + 1]) &&
               args[i + 1].size() <= 64) {
      variant = args[i + 1];
    } else if (args[i] == "--draft-head" && draft_head.empty()) {
      draft_head = args[i + 1];
    } else if (args[i] == "--shard" && !topology) {
      placement = args[i + 1];
      if (placement != "tp2" && placement != "ep2" && placement != "pp2" && placement != "hybrid")
        return usage();
      topology = planner::Topology{.devices = {{0, UINT64_MAX}, {1, UINT64_MAX}},
                                   .links = {{1, 0, 25e9, 2e-6}},
                                   .prefer_columns = placement != "ep2"};
    } else if (args[i] == "--topology" && !topology) {
      auto parsed = ImportTopology(args[i + 1]);
      if (!parsed)
        return Failure(err,
                       {.rule = import::Rule::kConfig,
                        .reason = std::format("--topology {}: {}", args[i + 1], parsed.error())});
      topology = std::move(*parsed);
    } else if ((args[i] == "--tp" && !topology) || (args[i] == "--rank" && !rank_seen)) {
      auto value = args[i + 1];
      std::uint32_t n = 0;
      auto parsed = std::from_chars(value.data(), value.data() + value.size(), n);
      if (args[i] == "--rank" && value == "all") {
        rank_seen = true;
      } else if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        return usage();
      } else if (args[i] == "--rank") {
        rank_seen = true;
        rank = n;
      } else {
        if (n < 2 || n > planner::kMaxDevices) return usage();
        topology.emplace();
        topology->prefer_columns = true;
        for (std::uint32_t a = 0; a < n; ++a) {
          topology->devices.push_back({a, UINT64_MAX});
          for (std::uint32_t b = 0; b < a; ++b) topology->links.push_back({a, b, 25e9, 2e-6});
        }
      }
    } else if (args[i] == "--engram" && engram_dir.empty()) {
      engram_dir = args[i + 1];
    } else if (args[i] == "--transcode" && !transcode.has_value()) {
      if (args[i + 1] == "q4_k") {
        transcode = format::Encoding::kQ4_K;
      } else if (args[i + 1] == "q4_0") {
        transcode = format::Encoding::kQ4_0;
      } else if (args[i + 1] == "q4_1") {
        transcode = format::Encoding::kQ4_1;
      } else {
        return usage();
      }
    } else {
      return usage();
    }
    i += 2;
  }
  if ((rank_seen && !topology) ||
      (topology && ((rank && *rank >= topology->devices.size()) || !target_id.empty() ||
                    !component.empty() || !decision_backbone.empty() || !speech_codec.empty() ||
                    !draft_head.empty() || !reuse.empty())))
    return usage();
  const import::ScopedLinkPolicy link_scope(strict_links ? import::LinkPolicy::kStrictNoLinks
                                                         : import::LinkPolicy::kFollowRegular);
  if (!speech_codec.empty()) {
    if (!engram_dir.empty()) {
      return Failure(err, {.rule = import::Rule::kConfig,
                           .reason = "--engram is not supported with --speech-codec"});
    }
    if (store.empty() || !component.empty() || !target_id.empty() || !draft_head.empty() ||
        !reuse.empty() || !decision_backbone.empty() || transcode.has_value())
      return usage();
    return ImportSpeech(source, store, speech_codec, metadata, variant, strict_links,
                        no_archive_event, out, err, captured_id);
  }
  if (store.empty() || (!draft_head.empty() && component != "mtp") ||
      (!reuse.empty() && (!component.empty() || !target_id.empty() || !draft_head.empty())))
    return usage();
  // A drafter's component (its mapping's stage: mtp, dflash2) or a
  // configured spatial one.
  const bool drafter_component =
      !component.empty() && std::ranges::any_of(spec::Mappings(), [&](const auto* mapping) {
        return mapping->stage_recipe == nullptr && mapping->role == spec::StageRole::kDrafter &&
               mapping->stage == component;
      });
  if (!component.empty() && !drafter_component &&
      std::ranges::none_of(spec::Mappings(), [&](const auto* mapping) {
        return mapping->stage_recipe != nullptr && mapping->stage == component;
      }))
    return usage();
  if (!target_id.empty() && !artifact_id(target_id)) return usage();
  if (!decision_backbone.empty() && !engram_dir.empty()) {
    return Failure(err, {.rule = import::Rule::kConfig,
                         .reason = "--engram is not supported with --decision-backbone"});
  }
  if (!decision_backbone.empty() && (!artifact_id(decision_backbone) || !component.empty() ||
                                     !target_id.empty() || !reuse.empty() || transcode.has_value()))
    return usage();
  std::optional<import::NormalizationTarget> target;
  std::optional<artifact::Artifact> opened_target;
  if (!target_id.empty()) {
    auto opened = artifact::Artifact::Open(store / target_id);
    if (!opened || (opened->partition() ? opened->content_digest() : opened->id()) != target_id)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "--target does not name a readable artifact in --store"});
    auto model = spec::StoredSpec(*opened);
    auto tensors = spec::BindingSourceOf(*opened);
    if (!model || !tensors)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "--target requires a valid stored version-1 target spec"});
    const auto* mapping = spec::FindMapping(tensors->architecture, tensors->container);
    target.emplace(import::NormalizationTarget{mapping, std::move(*model), std::move(*tensors)});
    opened_target.emplace(std::move(*opened));
  }
  auto archive = import::FindArchiveInput(source);
  if (!archive) return Failure(err, archive.error());
  if (*archive) {
    auto selected = import::SelectArchiveSource(**archive, source);
    if (!selected) return Failure(err, selected.error());
    source = std::move(*selected);
  }
  if (source.extension() == ".safetensors") source = source.parent_path();
  if (!decision_backbone.empty()) {
    // A decision release: its joint head as a component artifact, composed
    // with the backbone its own import published (import/decision_pipeline.h).
    auto backbone = artifact::Artifact::Open(store / decision_backbone);
    if (!backbone || backbone->id() != decision_backbone)
      return Failure(
          err, {.rule = import::Rule::kUnsupported,
                .reason = "--decision-backbone does not name a readable artifact in --store"});
    // A release directory's joint head sidecar, or a Clef GGUF (its
    // decision tensors beside the backbone's).
    const auto ext = source.extension();
    const bool gguf = ext == ".gguf" || ext == ".gguf_file";
    if (!gguf && !import::HasDecisionHead(source))
      return Failure(err, {.rule = import::Rule::kFileType,
                           .reason = "the source holds no joint_head.safetensors and config"});
    auto head = gguf ? import::ReadCheckpoint(source) : import::ReadDecisionHead(source);
    if (!head) return Failure(err, head.error());
    std::vector<std::optional<base::Sha256Digest>> head_expected;
    if (*archive) {
      auto identities = import::ArchiveFileIdentities(**archive, head->files);
      if (!identities) return Failure(err, identities.error());
      head_expected = std::move(*identities);
    }
    auto taken = import::StoreLock::Acquire(store);
    if (!taken) return Failure(err, taken.error());
    auto plan = import::PlanDecisionPipeline(*head, *backbone);
    if (!plan) return Failure(err, plan.error());
    const auto& info = base::GetBuildInfo();
    const std::string build = info.commit.empty()
                                  ? "unknown"
                                  : std::string(info.commit) + (info.modified ? ".dirty" : "");
    auto written = import::WriteArtifact(plan->head, {.store = store,
                                                      .lock = &*taken,
                                                      .build = build,
                                                      .expected = head_expected,
                                                      .metadata_bytes = metadata,
                                                      .variant = std::string(variant)});
    if (!written) return Failure(err, written.error());
    auto composed = import::WriteComposition({
        .store = store,
        .lock = &*taken,
        .build = build,
        .architecture = plan->head.mapping_architecture,
        .components = {{.role = "backbone",
                        .artifact = std::string(decision_backbone),
                        .architecture = backbone->model().architecture},
                       {.role = "head",
                        .artifact = written->id,
                        .architecture = head->architecture}},
        .files = {},
        .expected = {},
        .spec = plan->composition,
        .variant = std::string(variant),
    });
    if (!composed) return Failure(err, composed.error());
    if (captured_id != nullptr) *captured_id = composed->id;
    if (!Print(out, Outcome(*written, err) + Outcome(*composed, err))) return kExitFailure;
    if (*archive && !no_archive_event) {
      import::Checkpoint catalog_source{};
      import::Checkpoint head_part{};
      head_part.files = head->files;
      AppendArchiveVariantWeights(**archive, head->files, head_part.files);
      catalog_source.components.push_back(std::move(head_part));
      return RecordPublishedComposition(*archive, *composed, catalog_source, err);
    }
    return kExitOk;
  }
  std::error_code mtp_ec;
  const bool inkling_dspark_sidecar =
      component == "dspark" && std::filesystem::is_directory(source, mtp_ec) && !mtp_ec &&
      std::filesystem::exists(source / "mtp.safetensors", mtp_ec) && !mtp_ec;
  if (inkling_dspark_sidecar && !engram_dir.empty()) {
    return Failure(err, {.rule = import::Rule::kConfig,
                         .reason = "--engram is not supported with dspark sidecar imports"});
  }
  const import::ReadOptions read_options{
      .link_policy =
          strict_links ? import::LinkPolicy::kStrictNoLinks : import::LinkPolicy::kFollowRegular,
      .engram_path = engram_dir.empty() ? std::nullopt : std::optional(engram_dir),
  };
  auto input = inkling_dspark_sidecar
                   ? import::ReadSafetensorsSidecar(source, "mtp.safetensors", "config.json",
                                                    "inkling2_loop")
                   : import::ReadCheckpoint(source, read_options);
  if (!input) return Failure(err, input.error());
  if (component.empty() && !import::FindImportMapping(input->container, input->architecture) &&
      import::FindImportMapping(input->container, input->architecture, "rerank"))
    component = "rerank";
  std::vector<std::optional<base::Sha256Digest>> expected;
  if (*archive) {
    auto identities = inkling_dspark_sidecar
                          ? import::ArchiveFileIdentities(**archive, input->files)
                          : import::ArchiveIdentities(**archive, *input);
    if (!identities) return Failure(err, identities.error());
    expected = std::move(*identities);
  }
  import::FoldedMarkovHeadFile dspark_fold_temp;
  bool dspark_folded = false;
  if (inkling_dspark_sidecar && opened_target.has_value() && target.has_value()) {
    auto folded = import::FoldDsparkMarkovHead(*opened_target, store / target_id, target->model,
                                               store, *input, dspark_fold_temp);
    if (!folded) return Failure(err, folded.error());
    dspark_folded = *folded;
    if (dspark_folded && !expected.empty()) expected.emplace_back(std::nullopt);
  }
  const auto& info = base::GetBuildInfo();
  const std::string build =
      info.commit.empty() ? "unknown" : std::string(info.commit) + (info.modified ? ".dirty" : "");
  const auto warn = [&](std::string_view name, std::string_view reason) {
    std::string quoted;
    base::json::AppendQuoted(name, quoted);
    Print(err, "llmp import: warning: " + quoted + ": " + std::string(reason) + '\n');
  };
  const auto resolve_mapping = [&](const import::Checkpoint& checkpoint)
      -> std::expected<std::optional<spec::ResolvedMapping>, import::Error> {
    const auto* canonical =
        import::FindImportMapping(checkpoint.container, checkpoint.architecture);
    if (!canonical) return std::optional<spec::ResolvedMapping>{};
    auto selected =
        spec::ResolveSourceMapping(*canonical, checkpoint.architecture, checkpoint.container);
    if (!selected)
      return std::unexpected(import::Error{.rule = import::Rule::kUnsupported,
                                           .reason = "checkpoint source dialect is unsupported"});
    return std::move(*selected);
  };
  const auto warn_skipped =
      [&](const import::Checkpoint& checkpoint) -> std::expected<void, import::Error> {
    for (const auto& skipped : checkpoint.skipped) warn(skipped.name, skipped.reason);
    for (const auto& skipped : checkpoint.skipped_tensors) warn(skipped.name, skipped.reason);
    // `--component` imports a stage of its own (its mapping names what it
    // leaves out); the architecture's text mapping has nothing to say.
    if (!component.empty()) return {};
    auto selected = resolve_mapping(checkpoint);
    if (!selected) return std::unexpected(selected.error());
    if (!*selected) return {};
    const bool retains_image_vae_encoder =
        import::IsImagePipeline(*input) &&
        (checkpoint.architecture == "AutoencoderKLQwenImage21" ||
         checkpoint.architecture == "qwen_image_vae" ||
         checkpoint.architecture == "AutoencoderKLMiniMaxH3") &&
        std::ranges::any_of(checkpoint.tensors,
                            [](const auto& t) { return t.name == "encoder.conv_in.weight"; }) &&
        std::ranges::any_of(checkpoint.tensors,
                            [](const auto& t) { return t.name == "quant_conv.weight"; });
    const bool minimax_vae_in_pipeline =
        import::IsImagePipeline(*input) && checkpoint.architecture == "AutoencoderKLMiniMaxH3";
    for (const auto prefix : (**selected).mapping.ignored_tensor_prefixes) {
      if (retains_image_vae_encoder && (prefix == "encoder." || prefix == "quant_conv.")) continue;
      if (minimax_vae_in_pipeline && (prefix == "decoder." || prefix == "post_quant_conv."))
        continue;
      if (std::ranges::any_of(checkpoint.tensors,
                              [&](const auto& tensor) { return tensor.name.starts_with(prefix); }))
        warn(prefix, "component excluded by this text-only architecture mapping");
    }
    return {};
  };
  if (topology && (!input->components.empty() || inkling_dspark_sidecar)) return usage();
  if (auto warned = warn_skipped(*input); !warned) return Failure(err, warned.error());
  for (const auto& child : input->components)
    if (auto warned = warn_skipped(child); !warned) return Failure(err, warned.error());
  // The store's import lock, taken before planning (each path's first
  // bound) and held through every publication: a second import into this
  // store fails then, at once, rather than after its own planning. Argument
  // and source checks before it leave the store untouched.
  std::optional<import::StoreLock> lock;
  const auto take_lock = [&]() -> std::expected<void, import::Error> {
    auto taken = import::StoreLock::Acquire(store);
    if (!taken) return std::unexpected(taken.error());
    lock.emplace(std::move(*taken));
    return {};
  };
  // The pointer the writers take; every use follows a successful take_lock().
  const auto held_lock = [&]() { return lock ? &*lock : nullptr; };
  const auto finish = [&](const import::WriteResult& result, const import::Checkpoint& checkpoint,
                          bool composition, bool drafter,
                          const std::optional<std::string>& list_name = std::nullopt) {
    if (captured_id != nullptr) *captured_id = result.id;
    if (!Print(out, Outcome(result, err))) {
      Print(err, "llmp import: published; cannot write result to standard output\n");
      return kExitFailure;
    }
    if (*archive && !no_archive_event) {
      std::expected<void, import::Error> recorded;
      if (composition) {
        auto opened = artifact::OpenComposition(result.path);
        if (!opened)
          return Failure(
              err, {.rule = import::Rule::kIo,
                    .reason = "published composition could not reopen for catalog recording"});
        recorded = import::RecordArchiveImport(**archive, checkpoint, *opened);
      } else {
        auto opened = artifact::Artifact::Open(result.path);
        if (!opened)
          return Failure(err,
                         {.rule = import::Rule::kIo,
                          .reason = "published artifact could not reopen for catalog recording"});
        recorded = drafter ? import::RecordArchiveComponentImport(**archive, checkpoint, *opened,
                                                                  list_name)
                           : import::RecordArchiveImport(**archive, checkpoint, *opened);
      }
      if (!recorded) {
        Print(err, "llmp import: published; catalog event failed: " + recorded.error().ToString() +
                       '\n');
        return kExitFailure;
      }
    }
    return kExitOk;
  };
  const auto publish = [&](const import::NormalizedPlan& plan, const import::Checkpoint& checkpoint,
                           std::uint64_t used) {
    auto selected = resolve_mapping(checkpoint);
    if (!selected) return Failure(err, selected.error());
    if (!*selected)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "checkpoint has no text import mapping"});
    const auto& mapping = (**selected).mapping;
    for (const auto& use : plan.metadata()) {
      if (use.classification == import::MetadataClass::kAuxiliary &&
          plan.auxiliary_namespaces()[use.destination].prefix.empty())
        warn(checkpoint.metadata[use.source].key, "unread metadata retained as source provenance");
    }
    for (const auto& rule : mapping.lists) {
      const auto canonical = spec::CanonicalKey(mapping, rule.key);
      const auto* value = checkpoint.FindValue(canonical);
      const auto* labels = value ? std::get_if<std::vector<std::int64_t>>(value) : nullptr;
      if (rule.allow_unstated_extra && labels && labels->size() > plan.cost().layers)
        warn(canonical, "trailing unimported layer labels retained as source provenance");
    }
    std::vector<import::WriteResult> results;
    auto result = import::WriteArtifact(plan, {.store = store,
                                               .lock = held_lock(),
                                               .build = build,
                                               .expected = expected,
                                               .metadata_bytes = metadata - used,
                                               .options = plan.options(),
                                               .variant = std::string(variant),
                                               .topology = topology ? &*topology : nullptr,
                                               .placement = placement,
                                               .rank = rank,
                                               .results = &results});
    if (!result) return Failure(err, result.error());
    for (auto& published : results) {
      if (auto code = finish(published, checkpoint, false, false); code != kExitOk) return code;
    }
    return kExitOk;
  };
  const auto funded = [&](const import::NormalizationCost& bound) {
    return bound.metadata_bytes <= metadata;
  };
  if (drafter_component) {
    if (auto locked = take_lock(); !locked) return Failure(err, locked.error());
    if (auto prebound = import::NormalizationBound(*input, {.component = component}); !prebound)
      return Failure(err, prebound.error());
    if (!target)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "drafter import requires --target TARGET_ID in --store"});
    auto vocabulary = spec::Vocabulary(target->model, target->source);
    if (!vocabulary)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "drafter target vocabulary lacks a valid output head"});
    std::optional<import::DraftHeadList> head;
    std::optional<std::string> list_name;  // the caller's own source
    if (!draft_head.empty()) {
      auto list = import::ReadDraftHeadList(draft_head, *vocabulary);
      if (!list) return Failure(err, list.error());
      list_name = list->file.name;
      head = std::move(*list);
    }
    auto bound = import::NormalizationBound(*input, {.component = component,
                                                     .draft_head_rows = head ? head->ids.size() : 0,
                                                     .transcode = transcode});
    if (!bound) return Failure(err, bound.error());
    if (!funded(*bound))
      return Failure(err, {.rule = import::Rule::kBounds,
                           .reason = "normalization exceeds the requested metadata budget"});
    auto plan = import::Normalize(*input, {bound->metadata_bytes, bound->work_units}, &*target,
                                  {.component = std::string(component),
                                   .draft_head = std::move(head),
                                   .transcode = transcode});
    if (!plan) return Failure(err, plan.error());
    // The archive's identities of the files it reads (the head list is
    // the caller's, not the archive's): an indexed drafter's kept files, or
    // a container drafter's (a GGUF's) own.
    std::vector<std::optional<base::Sha256Digest>> drafter_expected;
    if (*archive) {
      for (const auto& file : plan->source().files) {
        const auto at = std::ranges::find(input->files, file.name, &import::SourceFile::name);
        drafter_expected.push_back(
            at == input->files.end()
                ? std::nullopt
                : expected[static_cast<std::size_t>(at - input->files.begin())]);
      }
    }
    auto result = import::WriteArtifact(*plan, {.store = store,
                                                .lock = held_lock(),
                                                .build = build,
                                                .expected = drafter_expected,
                                                .metadata_bytes = metadata - bound->metadata_bytes,
                                                .options = plan->options(),
                                                .variant = std::string(variant)});
    if (!result) return Failure(err, result.error());
    if (inkling_dspark_sidecar && *archive) {
      import::Checkpoint catalog_source{};
      for (const auto& f : input->files) {
        if (dspark_folded && f.name == "markov_fold.bin") continue;
        catalog_source.files.push_back(f);
      }
      AppendArchiveVariantWeights(**archive, catalog_source.files, catalog_source.files);
      const auto caller = dspark_folded ? std::optional<std::string>("markov_fold.bin") : list_name;
      return finish(*result, catalog_source, false, true, caller);
    }
    return finish(*result, *input, false, true, list_name);
  }
  if (!component.empty()) {
    const import::Checkpoint* spatial_source = &*input;
    if (input->container == "diffusers") {
      const auto child = std::ranges::find(input->components, component, &import::Checkpoint::role);
      if (child == input->components.end())
        return Failure(err, {.rule = import::Rule::kConfig,
                             .reason = "--component names no source component role"});
      spatial_source = &*child;
    }
    const auto* mapping = import::FindImportMapping(spatial_source->container,
                                                    spatial_source->architecture, component);
    if (!mapping || mapping->stage_recipe == nullptr)
      return Failure(err,
                     {.rule = import::Rule::kUnsupported,
                      .reason = "no configured spatial component mapping matches --component"});
    if (target || !reuse.empty() || transcode.has_value()) return usage();
    if (auto locked = take_lock(); !locked) return Failure(err, locked.error());
    auto bound = import::NormalizationBound(*spatial_source, {.component = component});
    if (!bound) return Failure(err, bound.error());
    if (!funded(*bound))
      return Failure(err, {.rule = import::Rule::kBounds,
                           .reason = "normalization exceeds the requested metadata budget"});
    auto plan = import::Normalize(*spatial_source, {bound->metadata_bytes, bound->work_units},
                                  nullptr, {.component = std::string(component)});
    if (!plan) return Failure(err, plan.error());
    std::vector<std::optional<base::Sha256Digest>> component_expected;
    if (*archive) {
      auto identities = import::ArchiveFileIdentities(**archive, plan->source().files);
      if (!identities) return Failure(err, identities.error());
      component_expected = std::move(*identities);
    }
    auto result = import::WriteArtifact(*plan, {.store = store,
                                                .lock = held_lock(),
                                                .build = build,
                                                .expected = component_expected,
                                                .metadata_bytes = metadata - bound->metadata_bytes,
                                                .variant = std::string(variant)});
    if (!result) return Failure(err, result.error());
    return finish(*result, *spatial_source, false, true);
  }
  if (target && (input->container == "safetensors" || input->container == "mlx")) return usage();
  if (input->container == "safetensors" && input->architecture == "whisper") {
    if (topology || target || !reuse.empty() || transcode.has_value()) return usage();
    return ImportWhisper(source, store, metadata, variant, *archive, *input, strict_links,
                         no_archive_event, out, err, captured_id);
  }
  if (input->container == "pytorch_zip" && input->architecture == "kokoro") {
    if (topology || target || !reuse.empty() || transcode.has_value()) return usage();
    return ImportKokoro(source, store, metadata, variant, *archive, *input, strict_links,
                        no_archive_event, out, err, captured_id);
  }
  if (allow_auto_compose && input->container == "safetensors" && input->architecture == "breeze") {
    if (topology || target || !reuse.empty() || transcode.has_value()) return usage();
    const std::filesystem::path codec_dir =
        speech_codec.empty() ? (source / "audio_tokenizer") : speech_codec;
    if (speech_codec.empty() && !import::ResolvesInside(source, codec_dir)) {
      return Failure(err, {.rule = import::Rule::kEscape,
                           .reason = "breeze audio_tokenizer resolves outside source directory"});
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(codec_dir, ec) || ec) {
      return Failure(
          err, {.rule = import::Rule::kConfig,
                .reason = "breeze checkpoint requires bundled audio_tokenizer/ or --speech-codec"});
    }
    return ImportSpeech(source, store, codec_dir, metadata, variant, strict_links, no_archive_event,
                        out, err, captured_id);
  }
  if (import::IsImagePipeline(*input)) {
    if (topology || target || transcode.has_value()) return usage();
    for (const auto& [role, id] : reuse) {
      (void)id;
      if (std::ranges::none_of(input->components,
                               [&](const auto& child) { return child.role == role; }))
        return Failure(err, {.rule = import::Rule::kConfig,
                             .reason = "--reuse-component names an unknown image component role"});
    }
    if (auto locked = take_lock(); !locked) return Failure(err, locked.error());
    auto bound = import::ImagePipelineBound(*input, {metadata, UINT64_MAX});
    if (!bound) return Failure(err, bound.error());
    if (!funded(*bound))
      return Failure(err, {.rule = import::Rule::kBounds,
                           .reason = "normalization exceeds the requested metadata budget"});
    auto plan = import::PlanImagePipeline(*input, {bound->metadata_bytes, bound->work_units});
    if (!plan) return Failure(err, plan.error());

    const auto& comp_files = plan->files.empty() ? input->files : plan->files;
    if (auto valid = import::ValidateCompositionFiles(comp_files); !valid)
      return Failure(err, valid.error());
    // Validate every explicitly selected artifact before publishing any component.
    // Archive receipts identify the source; this path deliberately does not
    // re-read unchanged source or prepared payload bytes.
    std::vector<std::vector<std::optional<base::Sha256Digest>>> component_expected(
        plan->components.size());
    for (std::size_t i = 0; i < plan->components.size(); ++i) {
      if (*archive) {
        auto identities =
            import::ArchiveFileIdentities(**archive, plan->components[i].checkpoint.files);
        if (!identities) return Failure(err, identities.error());
        component_expected[i] = std::move(*identities);
      }
    }
    for (const auto& [role, id] : reuse) {
      const auto at = std::ranges::find_if(
          plan->components, [&](const auto& planned) { return planned.checkpoint.role == role; });
      if (at == plan->components.end())
        return Failure(err, {.rule = import::Rule::kConfig,
                             .reason = "--reuse-component names an unknown image component role"});
      auto opened = artifact::Artifact::Open(store / id);
      if (!opened || opened->id() != id)
        return Failure(
            err, {.rule = import::Rule::kConfig,
                  .reason = "--reuse-component does not name a readable artifact in --store"});
      const auto i = static_cast<std::size_t>(at - plan->components.begin());
      auto valid = import::ValidateImageComponentReuse(*at, *opened, component_expected[i],
                                                       metadata - bound->metadata_bytes);
      if (!valid) return Failure(err, valid.error());
    }
    std::vector<artifact::CompositionComponent> published_components;
    published_components.reserve(plan->components.size());
    for (std::size_t i = 0; i < plan->components.size(); ++i) {
      const auto& comp_plan = plan->components[i];
      if (const auto selected = reuse.find(comp_plan.checkpoint.role); selected != reuse.end()) {
        published_components.push_back({.role = comp_plan.checkpoint.role,
                                        .artifact = std::string(selected->second),
                                        .architecture = comp_plan.checkpoint.architecture});
        continue;
      }
      auto result =
          import::WriteArtifact(comp_plan, {.store = store,
                                            .lock = held_lock(),
                                            .build = build,
                                            .expected = component_expected[i],
                                            .metadata_bytes = metadata - bound->metadata_bytes,
                                            .variant = std::string(variant)});
      if (!result) return Failure(err, result.error());
      published_components.push_back({
          .role = comp_plan.checkpoint.role,
          .artifact = result->id,
          .architecture = comp_plan.checkpoint.architecture,
      });
    }

    std::ranges::sort(published_components, {}, &artifact::CompositionComponent::role);

    auto comp_result = import::WriteComposition({
        .store = store,
        .lock = held_lock(),
        .build = build,
        .architecture = input->architecture,
        .components = std::move(published_components),
        .files = comp_files,
        .expected = expected,
        .spec = plan->family,
        .variant = std::string(variant),
    });
    if (!comp_result) return Failure(err, comp_result.error());

    return finish(*comp_result, *input, true, false);
  }
  if (!reuse.empty()) return usage();
  if (const auto* mapping = import::FindImportMapping(input->container, input->architecture);
      mapping && mapping->stage_recipe != nullptr) {
    if (topology || target || transcode.has_value()) return usage();
    if (auto locked = take_lock(); !locked) return Failure(err, locked.error());
    auto bound = import::NormalizationBound(*input);
    if (!bound) return Failure(err, bound.error());
    if (!funded(*bound))
      return Failure(err, {.rule = import::Rule::kBounds,
                           .reason = "normalization exceeds the requested metadata budget"});
    auto plan = import::Normalize(*input, {bound->metadata_bytes, bound->work_units});
    if (!plan) return Failure(err, plan.error());
    std::vector<std::optional<base::Sha256Digest>> component_expected;
    if (*archive) {
      auto identities = import::ArchiveFileIdentities(**archive, plan->source().files);
      if (!identities) return Failure(err, identities.error());
      component_expected = std::move(*identities);
    }
    auto result = import::WriteArtifact(*plan, {.store = store,
                                                .lock = held_lock(),
                                                .build = build,
                                                .expected = component_expected,
                                                .metadata_bytes = metadata - bound->metadata_bytes,
                                                .variant = std::string(variant)});
    if (!result) return Failure(err, result.error());
    return finish(*result, *input, false, true);
  }
  if (auto locked = take_lock(); !locked) return Failure(err, locked.error());
  auto bound = import::NormalizationBound(*input, {.transcode = transcode});
  if (!bound) {
    if (bound.error().kind == import::ItemKind::kTensor &&
        bound.error().item < input->tensors.size())
      warn(input->tensors[bound.error().item].name, bound.error().reason);
    if (bound.error().kind == import::ItemKind::kKey && bound.error().item < input->metadata.size())
      warn(input->metadata[bound.error().item].key, bound.error().reason);
    return Failure(err, bound.error());
  }
  if (!funded(*bound))
    return Failure(err, {.rule = import::Rule::kBounds,
                         .reason = "normalization exceeds the requested metadata budget"});
  auto plan = import::Normalize(std::move(*input), {bound->metadata_bytes, bound->work_units},
                                target ? &*target : nullptr, {.transcode = transcode});
  if (!plan) return Failure(err, plan.error());
  return publish(*plan, plan->source(), bound->metadata_bytes);
}
}  // namespace
}  // namespace llmp::cli
