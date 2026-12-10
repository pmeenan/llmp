// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "cli/import.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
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
#include "import/normalize.h"
#include "import/reader.h"
#include "import/readers/safetensors.h"
#include "import/writer.h"
#include "spec/mapping.h"
#include "spec/mappings/clef.h"
#include "spec/names.h"
#include "spec/stored.h"

namespace llmp::cli {
namespace {
int ImportImpl(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
               bool allow_auto_compose);
bool Print(std::FILE* stream, std::string_view text) {
  return std::fwrite(text.data(), 1, text.size(), stream) == text.size() &&
         std::fflush(stream) == 0;
}

float Bf16ToF32(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t F32ToBf16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7F800000U) == 0x7F800000U && (bits & 0x007FFFFFU) != 0U) {
    return static_cast<std::uint16_t>((bits >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  bits += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(bits >> 16U);
}

struct ScopedTempFile {
  std::filesystem::path path{};
  ~ScopedTempFile() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

// Fold `lm_head @ hidden_out.{weight,bias}` in FP64 into BF16 `fold_weight`
// ([rank, vocab_rows]) and F32 `fold_bias` ([vocab_rows]), matching upstream
// vLLM's `Inkling2MarkovHead.fold`. Replaces `hidden_out.{weight,bias}` in
// `input` with the folded tensors backed by a temporary file cleaned up by
// `temp_out`.
std::expected<bool, import::Error> FoldDsparkMarkovHead(
    const artifact::Artifact& target_artifact, const std::filesystem::path& target_root,
    const spec::ModelSpec& target_model, const std::filesystem::path& scratch_dir,
    import::Checkpoint& input, ScopedTempFile& temp_out) {
  const auto find_tensor = [&](std::string_view name) -> std::optional<std::size_t> {
    for (std::size_t i = 0; i < input.tensors.size(); ++i) {
      if (input.tensors[i].name == name) return i;
    }
    return std::nullopt;
  };
  const auto w_idx = find_tensor("markov_head.hidden_out.weight");
  const auto b_idx = find_tensor("markov_head.hidden_out.bias");
  if (!w_idx || !b_idx) return false;
  const import::Tensor& tw = input.tensors[*w_idx];
  const import::Tensor& tb = input.tensors[*b_idx];
  if (tw.format.encoding != format::Encoding::kBF16 || tw.format.shape.rank != 2 ||
      tb.format.encoding != format::Encoding::kBF16 || tb.format.shape.rank != 1) {
    return false;
  }
  const auto checked_mul = [](std::uint64_t a, std::uint64_t b) -> std::optional<std::uint64_t> {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) return std::nullopt;
    return a * b;
  };
  constexpr std::uint64_t kMaxFoldBytes = std::uint64_t{1} << 30;  // 1 GiB
  constexpr std::uint64_t kMaxLmHeadBytes = std::uint64_t{4} << 30;  // 4 GiB

  const std::uint64_t rank = tw.format.shape.ne[0];
  const std::uint64_t width = tw.format.shape.ne[1];
  if (rank == 0 || width == 0 || tb.format.shape.ne[0] != width) return false;
  if (tw.extent.file >= input.files.size() || tb.extent.file >= input.files.size()) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kConfig, .reason = "markov head extent file out of range"});
  }

  const auto res_idx = target_artifact.FindResource("unembed.weight");
  if (!res_idx) return false;
  const artifact::Resource& res = target_artifact.resources()[*res_idx];
  if (!res.format || res.format->encoding != format::Encoding::kBF16 ||
      res.format->shape.rank != 2 || res.format->shape.ne[0] != width) {
    return false;
  }
  std::uint64_t vocab_rows = res.format->shape.ne[1];
  if (vocab_rows == 0) return false;
  if (!target_model.stages.empty() && target_model.stages.front().heads.output) {
    if (const auto* rows_p = target_model.stages.front().heads.output->Find("rows")) {
      if (const auto* r = std::get_if<std::int64_t>(&rows_p->value);
          r != nullptr && *r > 0 && static_cast<std::uint64_t>(*r) <= vocab_rows) {
        vocab_rows = static_cast<std::uint64_t>(*r);
      }
    }
  }
  const auto w_elems = checked_mul(width, rank);
  const auto w_src_bytes = w_elems ? checked_mul(*w_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto b_src_bytes = checked_mul(width, sizeof(std::uint16_t));
  const auto lm_elems = checked_mul(vocab_rows, width);
  const auto lm_src_bytes = lm_elems ? checked_mul(*lm_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto fold_w_elems = checked_mul(vocab_rows, rank);
  const auto w_bytes_opt =
      fold_w_elems ? checked_mul(*fold_w_elems, sizeof(std::uint16_t)) : std::nullopt;
  const auto b_bytes_opt = checked_mul(vocab_rows, sizeof(float));
  if (!w_src_bytes || !b_src_bytes || !lm_src_bytes || !w_bytes_opt || !b_bytes_opt) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kConfig, .reason = "markov head fold size overflow"});
  }
  if (tw.extent.bytes < *w_src_bytes || tb.extent.bytes < *b_src_bytes) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kConfig, .reason = "markov head extent shorter than shape"});
  }
  if (*w_bytes_opt > kMaxFoldBytes || *b_bytes_opt > kMaxFoldBytes ||
      *lm_src_bytes > kMaxLmHeadBytes) {
    return std::unexpected(import::Error{
        .rule = import::Rule::kConfig, .reason = "markov head fold exceeds host allocation cap"});
  }
  const auto placement = target_artifact.ResourcePlacement(*res_idx);
  if (!placement) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kIo, .reason = "cannot locate target unembed.weight"});
  }
  if (placement->bytes.value() < *lm_src_bytes) {
    return std::unexpected(import::Error{
        .rule = import::Rule::kConfig, .reason = "target unembed.weight shorter than expected shape"});
  }
  const artifact::Group& group = target_artifact.groups()[placement->group];
  const artifact::Shard& shard = target_artifact.shards()[group.shard];
  const std::filesystem::path shard_path = target_root / shard.path;
  const std::uint64_t unembed_offset =
      shard.data_offset.value() + group.offset.value() + placement->offset.value();

  const auto read_bf16 = [](const std::filesystem::path& path, std::uint64_t offset,
                            std::size_t count) -> std::expected<std::vector<std::uint16_t>, import::Error> {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      return std::unexpected(
          import::Error{.rule = import::Rule::kIo, .reason = "cannot open tensor file for folding"});
    }
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint16_t> buf(count);
    if (!in.read(reinterpret_cast<char*>(buf.data()),
                 static_cast<std::streamsize>(count * sizeof(std::uint16_t)))) {
      return std::unexpected(
          import::Error{.rule = import::Rule::kIo, .reason = "short read while folding markov head"});
    }
    return buf;
  };

  auto h_weight =
      read_bf16(input.files[tw.extent.file].path, tw.extent.offset, static_cast<std::size_t>(*w_elems));
  if (!h_weight) return std::unexpected(h_weight.error());
  auto h_bias =
      read_bf16(input.files[tb.extent.file].path, tb.extent.offset, static_cast<std::size_t>(width));
  if (!h_bias) return std::unexpected(h_bias.error());
  auto lm_head = read_bf16(shard_path, unembed_offset, static_cast<std::size_t>(*lm_elems));
  if (!lm_head) return std::unexpected(lm_head.error());

  // Pre-convert hidden_out weight and bias to FP64 once.
  std::vector<double> proj_f64(static_cast<std::size_t>(*w_elems));
  for (std::size_t i = 0; i < proj_f64.size(); ++i) proj_f64[i] = Bf16ToF32((*h_weight)[i]);
  std::vector<double> bias_f64(static_cast<std::size_t>(width));
  for (std::size_t i = 0; i < bias_f64.size(); ++i) bias_f64[i] = Bf16ToF32((*h_bias)[i]);

  std::vector<std::uint16_t> fold_w(static_cast<std::size_t>(*fold_w_elems));
  std::vector<float> fold_b(static_cast<std::size_t>(vocab_rows));
  const unsigned hw = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t n_threads =
      std::min<std::size_t>(hw, static_cast<std::size_t>(std::max<std::uint64_t>(1, vocab_rows / 256)));
  std::vector<std::thread> workers;
  workers.reserve(n_threads);
  for (std::size_t t = 0; t < n_threads; ++t) {
    const std::uint64_t v0 = (vocab_rows * t) / n_threads;
    const std::uint64_t v1 = (vocab_rows * (t + 1)) / n_threads;
    workers.emplace_back([&, v0, v1]() {
      std::vector<double> acc(static_cast<std::size_t>(rank));
      for (std::uint64_t v = v0; v < v1; ++v) {
        const std::uint16_t* row = lm_head->data() + (v * width);
        std::ranges::fill(acc, 0.0);
        double b_acc = 0.0;
        for (std::uint64_t k = 0; k < width; ++k) {
          const double h = static_cast<double>(Bf16ToF32(row[k]));
          b_acc += h * bias_f64[k];
          const double* pk = proj_f64.data() + (k * rank);
          for (std::uint64_t r = 0; r < rank; ++r) acc[r] += h * pk[r];
        }
        fold_b[v] = static_cast<float>(b_acc);
        std::uint16_t* dst = fold_w.data() + (v * rank);
        for (std::uint64_t r = 0; r < rank; ++r) dst[r] = F32ToBf16(static_cast<float>(acc[r]));
      }
    });
  }
  for (auto& w : workers) w.join();

  std::string tmpl = (scratch_dir / ".llmp-dspark-fold-XXXXXX").string();
  const int fd = ::mkstemp(tmpl.data());
  if (fd < 0) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kIo, .reason = "failed creating temp file for fold"});
  }
  const std::filesystem::path tmp(tmpl);
  temp_out.path = tmp;
  const std::uint64_t w_bytes = *w_bytes_opt;
  const std::uint64_t b_bytes = *b_bytes_opt;
  const auto write_all = [fd](const void* data, std::uint64_t bytes) -> bool {
    const auto* ptr = static_cast<const char*>(data);
    std::uint64_t done = 0;
    while (done < bytes) {
      const ssize_t n = ::write(fd, ptr + done, static_cast<std::size_t>(bytes - done));
      if (n <= 0) return false;
      done += static_cast<std::uint64_t>(n);
    }
    return true;
  };
  const bool wrote = write_all(fold_w.data(), w_bytes) && write_all(fold_b.data(), b_bytes);
  struct stat st {};
  const int stat_rc = wrote ? ::fstat(fd, &st) : -1;
  const int close_rc = ::close(fd);
  if (!wrote || stat_rc != 0 || close_rc != 0) {
    return std::unexpected(
        import::Error{.rule = import::Rule::kIo, .reason = "failed writing folded markov head"});
  }
  base::Sha256 fold_hash;
  fold_hash.Update(std::as_bytes(std::span(fold_w)));
  fold_hash.Update(std::as_bytes(std::span(fold_b)));
  const auto file_idx = static_cast<std::uint32_t>(input.files.size());
  input.files.push_back({.name = "markov_fold.bin",
                         .path = tmp,
                         .bytes = static_cast<std::uint64_t>(st.st_size),
                         .device = static_cast<std::uint64_t>(st.st_dev),
                         .inode = static_cast<std::uint64_t>(st.st_ino),
                         .parsed = {.bytes = w_bytes + b_bytes, .sha256 = fold_hash.Finish()}});

  // Remove hidden_out.{weight,bias} and append fold_weight + fold_bias.
  std::erase_if(input.tensors, [](const import::Tensor& t) {
    return t.name == "markov_head.hidden_out.weight" || t.name == "markov_head.hidden_out.bias";
  });
  input.tensors.push_back(
      {.name = "markov_head.fold_weight",
       .format = {.encoding = format::Encoding::kBF16,
                  .shape = {.ne = {rank, vocab_rows, 1, 1}, .rank = 2}},
       .part = format::PartRole::kData,
       .experts = false,
       .extent = {.file = file_idx, .offset = 0, .bytes = w_bytes},
       .dtype = "BF16",
       .dims = {vocab_rows, rank}});
  input.tensors.push_back(
      {.name = "markov_head.fold_bias",
       .format = {.encoding = format::Encoding::kF32,
                  .shape = {.ne = {vocab_rows, 1, 1, 1}, .rank = 1}},
       .part = format::PartRole::kData,
       .experts = false,
       .extent = {.file = file_idx, .offset = w_bytes, .bytes = b_bytes},
       .dtype = "F32",
       .dims = {vocab_rows}});
  return true;
}
int Failure(std::FILE* err, const import::Error& error) {
  Print(err, "llmp import: " + error.ToString() + '\n');
  return kExitFailure;
}
struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};
std::string ReadBack(std::FILE* f) {
  std::string text;
  (void)std::fseek(f, 0, SEEK_SET);
  std::array<char, 4096> buffer{};
  // errno is not consulted: a short read ends the text, as before.
  for (std::size_t n = std::fread(buffer.data(), 1, buffer.size(), f); n != 0;
       n = std::fread(buffer.data(), 1, buffer.size(), f)) {
    text.append(buffer.data(), n);
  }
  return text;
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
                 std::string_view variant, std::FILE* out, std::FILE* err) {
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
  if (const auto cfg_path = source / "config.json";
      import::ResolvesInside(source, cfg_path)) {
    std::error_code ec;
    const bool is_file = std::filesystem::is_regular_file(cfg_path, ec);
    if (!ec && is_file) {
      const auto cfg_size = std::filesystem::file_size(cfg_path, ec);
      if (!ec && cfg_size > metadata)
        return Failure(err, {.rule = import::Rule::kUnsupported,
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
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    if (!part.component.empty()) {
      args.emplace_back("--component");
      args.push_back(part.component);
    }
    std::unique_ptr<std::FILE, CloseFile> printed(std::tmpfile());
    if (!printed) return Failure(err, {.rule = import::Rule::kIo, .reason = "no temporary file"});
    if (const int code = ImportImpl(args, printed.get(), err, false); code != 0) return code;
    const std::string text = ReadBack(printed.get());
    const auto space = text.rfind(' ');
    if (space == std::string::npos || text.size() < space + 65)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
    part.id = text.substr(space + 1, 64);
    if (!Print(out, text)) return kExitFailure;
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
  components.push_back({.role = "talker", .artifact = parts[0].id, .architecture = architectures[0]});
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
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  auto archive = import::FindArchiveInput(source);
  if (!archive) return Failure(err, archive.error());
  if (*archive) {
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
                  const import::Checkpoint& input, std::FILE* out, std::FILE* err) {
  const std::string source_text = source.string();
  const std::string store_text = store.string();
  const std::string mib = std::to_string(metadata >> 20U);
  struct Part {
    std::string_view role, component;
    std::string id;
  };
  std::array<Part, 3> parts{
      Part{"encoder", "encoder", {}}, Part{"cross_kv", "cross_kv", {}}, Part{"decoder", "decoder", {}}};
  for (auto& part : parts) {
    std::vector<std::string_view> args{source_text, "--store",     store_text,    "--metadata-mib",
                                       mib,         "--component", part.component};
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    std::unique_ptr<std::FILE, CloseFile> printed(std::tmpfile());
    if (!printed) return Failure(err, {.rule = import::Rule::kIo, .reason = "no temporary file"});
    if (const int code = ImportImpl(args, printed.get(), err, false); code != 0) return code;
    const std::string text = ReadBack(printed.get());
    const auto space = text.rfind(' ');
    if (space == std::string::npos || text.size() < space + 65)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
    part.id = text.substr(space + 1, 64);
    if (!Print(out, text)) return kExitFailure;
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
      .components = {{.role = "cross_kv", .artifact = parts[1].id, .architecture = architectures[1]},
                     {.role = "decoder", .artifact = parts[2].id, .architecture = architectures[2]},
                     {.role = "encoder",
                      .artifact = parts[0].id,
                      .architecture = architectures[0]}},
      .files = {},
      .expected = {},
      .spec = std::move(composed),
      .variant = std::string(variant),
  });
  if (!composition) return Failure(err, composition.error());
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  if (archive) {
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
                 const import::Checkpoint& input, std::FILE* out, std::FILE* err) {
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
    if (!variant.empty()) {
      args.emplace_back("--variant");
      args.push_back(variant);
    }
    std::unique_ptr<std::FILE, CloseFile> printed(std::tmpfile());
    if (!printed) return Failure(err, {.rule = import::Rule::kIo, .reason = "no temporary file"});
    if (const int code = ImportImpl(args, printed.get(), err, false); code != 0) return code;
    const std::string text = ReadBack(printed.get());
    const auto space = text.rfind(' ');
    if (space == std::string::npos || text.size() < space + 65)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = std::format("the {} import printed no artifact", part.role)});
    part.id = text.substr(space + 1, 64);
    if (!Print(out, text)) return kExitFailure;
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
      return Failure(err, {.rule = import::Rule::kIo,
                           .reason = "cannot list kokoro voices directory"});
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
      .components = {{.role = "acoustic", .artifact = parts[1].id, .architecture = architectures[1]},
                     {.role = "generator", .artifact = parts[3].id, .architecture = architectures[3]},
                     {.role = "predictor", .artifact = parts[0].id, .architecture = architectures[0]},
                     {.role = "source", .artifact = parts[2].id, .architecture = architectures[2]}},
      .files = kept_files,
      .expected = std::move(kept_expected),
      .spec = std::move(composed),
      .variant = std::string(variant),
  });
  if (!composition) return Failure(err, composition.error());
  if (!Print(out, Outcome(*composition, err))) return kExitFailure;
  if (archive) {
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
int Import(std::span<const std::string_view> args, std::FILE* out, std::FILE* err) {
  return ImportImpl(args, out, err, true);
}

namespace {
int ImportImpl(std::span<const std::string_view> args, std::FILE* out, std::FILE* err,
               bool allow_auto_compose) {
  const auto usage = [&]() {
    Print(err,
          "Usage: llmp import SOURCE --store DIRECTORY [--metadata-mib N] [--variant TAG]\n"
          "                   [--target TARGET_ID] [--component NAME [--draft-head IDS]]\n"
          "                   [--reuse-component ROLE=ARTIFACT_ID]...\n"
          "  --variant TAG     tag this import (an import A/B): the tag is part of the\n"
          "                    artifact's identity and ID, so it coexists with the untagged\n"
          "                    import; without it, a re-import of the same model and quant\n"
          "                    replaces the earlier one under the same ID\n"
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
  std::string_view component;
  std::string_view target_id;
  std::string_view decision_backbone;
  std::filesystem::path speech_codec;
  std::string_view variant;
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
  for (std::size_t i = 1; i < args.size(); i += 2) {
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
    } else {
      return usage();
    }
  }
  if (!speech_codec.empty()) {
    if (store.empty() || !component.empty() || !target_id.empty() || !draft_head.empty() ||
        !reuse.empty() || !decision_backbone.empty())
      return usage();
    return ImportSpeech(source, store, speech_codec, metadata, variant, out, err);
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
  if (!decision_backbone.empty() && (!artifact_id(decision_backbone) || !component.empty() ||
                                     !target_id.empty() || !reuse.empty()))
    return usage();
  std::optional<import::NormalizationTarget> target;
  std::optional<artifact::Artifact> opened_target;
  if (!target_id.empty()) {
    auto opened = artifact::Artifact::Open(store / target_id);
    if (!opened || opened->id() != target_id)
      return Failure(err, {.rule = import::Rule::kUnsupported,
                           .reason = "--target does not name a readable artifact in --store"});
    auto model = spec::StoredSpec(*opened);
    auto tensors = spec::SourceOf(*opened);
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
    if (!Print(out, Outcome(*written, err) + Outcome(*composed, err))) return kExitFailure;
    if (*archive) {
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
  auto input = inkling_dspark_sidecar
                   ? import::ReadSafetensorsSidecar(source, "mtp.safetensors", "config.json",
                                                    "inkling2_loop")
                   : import::ReadCheckpoint(source);
  if (!input) return Failure(err, input.error());
  std::vector<std::optional<base::Sha256Digest>> expected;
  if (*archive) {
    auto identities = inkling_dspark_sidecar ? import::ArchiveFileIdentities(**archive, input->files)
                                             : import::ArchiveIdentities(**archive, *input);
    if (!identities) return Failure(err, identities.error());
    expected = std::move(*identities);
  }
  ScopedTempFile dspark_fold_temp;
  bool dspark_folded = false;
  if (inkling_dspark_sidecar && opened_target.has_value() && target.has_value()) {
    auto folded = FoldDsparkMarkovHead(*opened_target, store / target_id, target->model, store,
                                       *input, dspark_fold_temp);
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
    if (!Print(out, Outcome(result, err))) {
      Print(err, "llmp import: published; cannot write result to standard output\n");
      return kExitFailure;
    }
    if (*archive) {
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
    auto result = import::WriteArtifact(plan, {.store = store,
                                               .lock = held_lock(),
                                               .build = build,
                                               .expected = expected,
                                               .metadata_bytes = metadata - used,
                                               .variant = std::string(variant)});
    if (!result) return Failure(err, result.error());
    return finish(*result, checkpoint, false, false);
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
    auto bound = import::NormalizationBound(
        *input, {.component = component, .draft_head_rows = head ? head->ids.size() : 0});
    if (!bound) return Failure(err, bound.error());
    if (!funded(*bound))
      return Failure(err, {.rule = import::Rule::kBounds,
                           .reason = "normalization exceeds the requested metadata budget"});
    auto plan =
        import::Normalize(*input, {bound->metadata_bytes, bound->work_units}, &*target,
                          {.component = std::string(component), .draft_head = std::move(head)});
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
    if (target || !reuse.empty()) return usage();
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
    if (target || !reuse.empty()) return usage();
    return ImportWhisper(source, store, metadata, variant, *archive, *input, out, err);
  }
  if (input->container == "pytorch_zip" && input->architecture == "kokoro") {
    if (target || !reuse.empty()) return usage();
    return ImportKokoro(source, store, metadata, variant, *archive, *input, out, err);
  }
  if (allow_auto_compose && input->container == "safetensors" && input->architecture == "breeze") {
    if (target || !reuse.empty()) return usage();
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
    return ImportSpeech(source, store, codec_dir, metadata, variant, out, err);
  }
  if (import::IsImagePipeline(*input)) {
    if (target) return usage();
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
    if (target) return usage();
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
  auto bound = import::NormalizationBound(*input);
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
                                target ? &*target : nullptr);
  if (!plan) return Failure(err, plan.error());
  return publish(*plan, plan->source(), bound->metadata_bytes);
}
}  // namespace
}  // namespace llmp::cli
