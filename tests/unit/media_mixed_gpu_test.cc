// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Slice AUDIO-3: Gemma 4 E4B served with both of its mmproj's towers, its
// vision tower (the clip mapping's gemma4v with clipped linears and no
// standardization) and its audio tower (clip_audio's gemma4a), as one model
// with two typed encoders (docs/experiments/m35-audio3; bounds written from
// transformers alone before any native run, their SHA-256 printed first):
//
// - the vision tower alone against transformers' Gemma4VisionModel in F32
//   on the release's weights, fed the golden's fitted pixels, within that
//   truth's own BF16-vs-F32 spread on each image
//   (m35-p3a-vision/bounds-gemma4-e4b-v2.json);
// - one user turn with one image and one clip (either order) and the
//   instruction, transformers' F32 greedy answer teacher-forced through the
//   chat route's own path (PrepareChat, FitChatImages, VisionLlm::Encode,
//   an injected-rows prompt of each answer position's prefix), with the
//   BF16 GGUF decoder, against transformers in F32, within its leave-one-out
//   pooled BF16 spread (m35-audio3/bounds-audio3.json): mean |dnll| and top-1
//   agreement with the target;
// - exact invariants: each part's encoded rows are byte-identical beside
//   another peer (the image beside another clip, the clip beside another
//   image), a repeated prompt's logits are byte-identical, the media keys
//   of the two kinds are distinct and in prompt order, and a model given
//   two encoders of one kind is refused at setup.
//
// The goldens stay on the Sparks under
// ~/.local/share/llmp/references/m35-p3a3/m35-audio3-e4b-hf/golden/ and
// ~/.local/share/llmp/references/m35-audio3/mixed/golden/, each checked to
// be the committed provenance's.

#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "base/json.h"
#include "base/media.h"
#include "base/sha256.h"
#include "chat/chat.h"
#include "chat/image_preprocess.h"
#include "cli/import.h"
#include "runtime/api.h"
#include "runtime/engine_vision.h"
#include "runtime/service_request.h"
#include "runtime/serving.h"
#include "support/audio_golden.h"
#include "support/golden.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace au = llmp::test_support::audio;
namespace gd = llmp::test_support::golden;
namespace chat = llmp::chat;
namespace json = llmp::base::json;

constexpr std::uint64_t kResultBytes = 64ULL << 20U;
constexpr std::uint64_t kSpillCacheBytes = 4ULL << 30U;
// The model: ~10 GiB of weights resident and short prompts (a 4,096 context).
constexpr std::uint64_t kExecutionCap = 32ULL << 30U;
constexpr std::string_view kRepo = "unsloth/gemma-4-E4B-it-GGUF";
constexpr std::string_view kInstruction =
    "Transcribe the audio, then describe the image in one sentence.";
// Transformers' soft tokens (config.json image_token_id, audio_token_id),
// at each image row and each audio row of its rendering.
constexpr std::int32_t kImageSoftToken = 258880;
constexpr std::int32_t kAudioSoftToken = 258881;
// `<|turn>model\n`: the generation prompt the chat route renders after the
// conversation's last turn.
constexpr std::array<std::int32_t, 3> kGenerationPrompt{105, 4368, 107};
constexpr std::array<std::string_view, 7> kTowerImages{"photo", "tall",    "wide", "shapes",
                                                       "small", "screen1", "large"};

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};
class TestExchange final : public rt::api::Exchange {
 public:
  bool Admit(const Admission&) override { return true; }
  bool Next(rt::Phase, std::uint64_t) override { return true; }
  bool Reasoning(std::string_view) override { return true; }
  bool Content(std::string_view) override { return true; }
  bool Continue() override { return true; }
};

std::string DataUri(std::string_view type, std::string_view bytes) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(bytes.data());
  return std::format("data:{};base64,{}", type,
                     llmp::base::Base64Encode(std::span(data, bytes.size())));
}
chat::MessagePart Audio(std::string_view bytes) {
  return chat::AudioPart{.media_type = "audio/wav", .source = DataUri("audio/wav", bytes)};
}
chat::MessagePart Image(std::string_view name, std::string_view bytes) {
  const std::string_view type = name.ends_with(".png") ? "image/png" : "image/jpeg";
  return chat::ImagePart{.media_type = std::string(type), .source = DataUri(type, bytes)};
}
fs::path VisionInputs() { return gd::DefaultPaths().experiments / "m35-p3a-vision" / "inputs"; }
fs::path Experiment() { return gd::DefaultPaths().experiments / "m35-audio3"; }
// A committed clip, by its path under the audio experiment's inputs (as the
// golden's settings name it: `lights.wav`, `spread/sp01.wav`).
fs::path ClipPath(std::string_view name) { return au::Experiment() / "inputs" / name; }

std::expected<json::Document, std::string> Bounds(const fs::path& path) {
  const std::string text = au::ReadBytes(path);
  if (text.empty()) return std::unexpected("no " + path.string());
  std::printf("bounds %s sha256 %s\n", path.c_str(),
              llmp::base::ToHex(llmp::base::Sha256().Update(text).Finish()).c_str());
  auto doc = json::Parse(text);
  if (!doc) return std::unexpected("bounds do not parse");
  return std::move(*doc);
}

// A golden kept on the Spark under references/<area>/<standing>/golden/,
// checked to be the committed provenance (docs/experiments/<committed>).
std::expected<gd::TensorGolden, std::string> Standing(std::string_view area,
                                                      std::string_view standing,
                                                      const fs::path& committed,
                                                      std::string_view file) {
  auto paths = gd::DefaultPaths();
  paths.experiments = fs::path(llmp::test_support::StandingModelsDir()) / "references" / area;
  const auto have_path = paths.experiments / standing / "golden" / "provenance.json";
  const std::string want = au::ReadBytes(committed), have = au::ReadBytes(have_path);
  if (want.empty() || want != have)
    return std::unexpected(
        std::format("{} is not the committed {}", have_path.string(), committed.string()));
  return gd::LoadSafetensors(paths, standing, file);
}

fs::path g_scratch, g_store;
std::string g_vision, g_audio, g_bf16;

fs::path g_mmproj;
const fs::path& dir_of_vision() { return g_mmproj; }

std::expected<std::string, std::string> Import(const fs::path& source, std::string_view component,
                                               std::string_view variant = {}) {
  const std::string from = source.string(), store = g_store.string();
  std::vector<std::string_view> args{from, "--store", store};
  if (!component.empty()) {
    args.push_back("--component");
    args.push_back(component);
  }
  if (!variant.empty()) {
    args.push_back("--variant");
    args.push_back(variant);
  }
  std::unique_ptr<std::FILE, CloseFile> out(std::tmpfile()), err(std::tmpfile());
  const int rc = llmp::cli::Import(args, out.get(), err.get());
  const auto read = [](std::FILE* f) {
    std::string text;
    std::rewind(f);
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), f))
      text.append(buffer.data(), n);
    return text;
  };
  if (rc != 0) return std::unexpected(read(err.get()));
  const std::string printed = read(out.get());
  const auto space = printed.rfind(' ');
  if (space == std::string::npos) return std::unexpected(printed);
  return printed.substr(space + 1, 64);
}

class MediaMixedGpu : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
    const fs::path root = base != nullptr ? base : ::testing::TempDir();
    std::error_code error;
    fs::create_directories(root, error);
    std::string name = (root / "media-mixed-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) return;
    g_scratch = name;
    g_store = g_scratch / "store";
    fs::create_directory(g_store);
    chmod(g_store.c_str(), 0700);
    auto mtmd = au::Standing("m35-p4-audio-mtmd", "audio_mtmd.safetensors");
    if (!mtmd) {
      std::printf("no checkpoint receipt: %s\n", mtmd.error().c_str());
      return;
    }
    auto checkpoint = mtmd->checkpoint(kRepo);
    if (!checkpoint) return;
    const fs::path dir = (*checkpoint)->dir;
    g_mmproj = dir / "mmproj-BF16.gguf";
    auto vision = Import(dir / "mmproj-BF16.gguf", "vision");
    auto audio = Import(dir / "mmproj-BF16.gguf", "audio");
    auto bf16 = Import(dir / "gemma-4-E4B-it-BF16.gguf", "");
    if (!vision || !audio || !bf16) {
      std::printf("imports failed: %s %s %s\n", vision ? "" : vision.error().c_str(),
                  audio ? "" : audio.error().c_str(), bf16 ? "" : bf16.error().c_str());
      return;
    }
    g_vision = *vision;
    g_audio = *audio;
    g_bf16 = *bf16;
    std::printf("imported vision %s, audio %s, bf16 %s\n", g_vision.c_str(), g_audio.c_str(),
                g_bf16.c_str());
  }
  static void TearDownTestSuite() {
    if (!g_scratch.empty()) fs::remove_all(g_scratch);
  }
  // The model: the BF16 decoder with `encoders`.
  std::optional<std::string> Start(std::vector<std::string> encoders) {
    std::string name = (g_scratch / "run-XXXXXX").string();
    if (mkdtemp(name.data()) == nullptr) return "no run directory";
    run_ = name;
    roles_.installed = g_store;
    roles_.spill = run_ / "spill";
    roles_.state = run_ / "state";
    for (const auto& path : {roles_.spill, roles_.state}) {
      if (!fs::create_directory(path) || chmod(path.c_str(), 0700) != 0) return "no role dir";
    }
    cfg::ModelEntry entry;
    entry.name = "e4b";
    entry.artifact = g_bf16;
    entry.encoders = std::move(encoders);
    entry.overrides["context"] = std::int64_t{4096};
    config_.models = {entry};
    options_.diagnostic_budget_cap_bytes = kExecutionCap;
    options_.diagnostic_startup_host_bytes = kResultBytes + kSpillCacheBytes;
    log_.reset(std::tmpfile());
    if (log_ == nullptr) return "no log";
    server_ = std::make_unique<rt::Server>(config_, roles_, options_, log_.get());
    const auto started = server_->Start(true);
    if (!started) return started.error();
    model_ = dynamic_cast<rt::VisionLlm*>(server_->Find("e4b"));
    if (model_ == nullptr) return "not a vision LLM";
    // Resident and active, as the request path's swap leaves it: an
    // inactive model's weight files are closed (engine/paged_node.h
    // SetActive), so its encoders' page-ins would read nothing.
    rt::SwapParts parts;
    if (auto active = server_->Activate(*model_, parts); !active) return active.error();
    memory_ = std::make_shared<rt::RequestMemory>(4ULL << 30U, 4ULL << 30U);
    return std::nullopt;
  }
  void TearDown() override {
    if (server_) {
      const auto retired = server_->TearDown();
      EXPECT_TRUE(retired) << (retired ? "" : retired.error());
      if (!retired) {
        std::ignore = server_.release();
        return;
      }
      server_.reset();
    }
    if (!run_.empty()) fs::remove_all(run_);
  }
  // The server log's last lines (a failure's context).
  std::string LogTail() const {
    std::string text;
    std::rewind(log_.get());
    std::array<char, 4096> buffer{};
    while (const auto n = std::fread(buffer.data(), 1, buffer.size(), log_.get()))
      text.append(buffer.data(), n);
    std::fseek(log_.get(), 0, SEEK_END);
    return text.size() > 6000 ? text.substr(text.size() - 6000) : text;
  }
  std::uint32_t ImageEncoder() const {
    for (std::uint32_t i = 0; i < model_->encoders(); ++i)
      if (!model_->contract(i).audio) return i;
    return 0;
  }

  // A prepared request: its prompt, its media fitted and encoded.
  struct Prepared {
    rt::service_detail::ChatPrompt prompt;
    std::vector<rt::VisionImage> images;
    std::vector<std::vector<float>> rows;
    std::vector<rt::Llm::PromptMedia> media;
  };
  std::expected<Prepared, std::string> Prepare(const std::vector<rt::api::Message>& messages) {
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.enable_thinking = false;
    request.messages = messages;
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*model_, request, exchange, *memory_);
    if (!prompt) return std::unexpected(prompt.error().message);
    Prepared out;
    out.prompt = std::move(*prompt);
    rt::MemoryCharge charge;
    if (auto refused = rt::service_detail::FitChatImages(*model_, out.prompt, *memory_, out.images,
                                                         out.rows, out.media, charge))
      return std::unexpected(refused->message);
    std::vector<const rt::VisionImage*> views;
    for (const auto& image : out.images) views.push_back(&image);
    auto encoded = model_->Encode(views);
    if (!encoded) return std::unexpected(encoded.error());
    for (std::size_t i = 0; i < out.rows.size(); ++i)
      std::ranges::copy((*encoded)[i], out.rows[i].begin());
    // The rows' storage moved with `out`: the spans point at it again.
    for (std::size_t i = 0; i < out.media.size(); ++i) out.media[i].values = out.rows[i];
    return out;
  }
  // The last logits of `tokens`' first `p` tokens, from a cleared branch.
  std::expected<std::vector<float>, std::string> Last(const Prepared& prepared, std::size_t p) {
    auto branch = model_->branch(0);
    if (!branch) return std::unexpected(branch.error());
    const std::array branches{*branch};
    if (!server_->SelectRequestBranches(*model_, branches)) return std::unexpected("no branch");
    if (!(*branch)->Clear()) return std::unexpected("no clear");
    const auto tokens = prepared.prompt.tokens();
    auto begun = (*branch)->BeginMediaPrompt(std::span(tokens).first(p), prepared.media, 0, true);
    if (!begun) return std::unexpected(begun.error());
    auto& session = **begun;
    while (!session.done())
      if (auto step = session.Advance(); !step) return std::unexpected(step.error());
    std::vector<float> last(session.last().begin(), session.last().end());
    if (auto done = session.Finish(); !done) return std::unexpected(done.error());
    return last;
  }
  // The lease ends with the input: the next one's encoder geometry installs
  // outside it.
  std::optional<std::string> End() {
    if (auto ended = server_->EndRequestBranches(*model_); !ended) return ended.error();
    return std::nullopt;
  }

  fs::path run_;
  cfg::NodeConfig config_;
  cfg::RuntimeRoles roles_;
  rt::ServingOptions options_;
  std::unique_ptr<std::FILE, CloseFile> log_;
  std::unique_ptr<rt::Server> server_;
  rt::VisionLlm* model_ = nullptr;
  std::shared_ptr<rt::RequestMemory> memory_;
};

// One combined sample of the golden (settings.json's f32 samples).
struct Sample {
  std::string id, image, clip, answer;
  bool audio_first = false;
  std::size_t index = 0;
};
std::expected<std::vector<Sample>, std::string> Samples() {
  const fs::path path = fs::path(llmp::test_support::StandingModelsDir()) / "references" /
                        "m35-audio3" / "mixed" / "golden" / "settings.json";
  auto doc = json::Parse(au::ReadBytes(path));
  if (!doc) return std::unexpected("no " + path.string());
  const auto samples = *doc->root().find("f32")->find("samples");
  std::vector<Sample> out;
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const auto s = samples.at(i);
    out.push_back({.id = std::string(s.find("id")->string()),
                   .image = std::string(s.find("image")->string()),
                   .clip = std::string(s.find("clip")->string()),
                   .answer = std::string(s.find("answer")->string()),
                   .audio_first = s.find("order")->string() == "audio-first",
                   .index = static_cast<std::size_t>(*s.find("index")->int64())});
  }
  return out;
}
std::vector<rt::api::Message> Turn(const std::string& image, const std::string& clip,
                                   bool audio_first, const std::optional<std::string>& answer) {
  std::vector<chat::MessagePart> parts;
  const std::string image_bytes = au::ReadBytes(VisionInputs() / image);
  const std::string clip_bytes = au::ReadBytes(ClipPath(clip));
  if (audio_first) {
    parts.push_back(Audio(clip_bytes));
    parts.push_back(Image(image, image_bytes));
  } else {
    parts.push_back(Image(image, image_bytes));
    parts.push_back(Audio(clip_bytes));
  }
  parts.push_back(chat::TextPart{.text = std::string(kInstruction)});
  std::vector<rt::api::Message> m;
  m.push_back({.role = rt::api::Role::kUser,
               .content = chat::Content(std::move(parts)),
               .reasoning = std::nullopt});
  if (answer)
    m.push_back({.role = rt::api::Role::kAssistant,
                 .content = chat::Content(*answer),
                 .reasoning = std::nullopt});
  return m;
}

// The vision tower alone: the golden's fitted pixels as the image encoder's
// input (VisionLlm::Encode), its rows against transformers' F32 within its
// own BF16 spread on that image.
TEST_F(MediaMixedGpu, E4bVisionTowerMatchesTransformersRows) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  // The model with both towers (the served composition); the image
  // encoder's rows alone are compared.
  auto started = Start({g_vision, g_audio});
  ASSERT_FALSE(started) << *started;
  auto bounds =
      Bounds(gd::DefaultPaths().experiments / "m35-p3a-vision" / "bounds-gemma4-e4b-v2.json");
  ASSERT_TRUE(bounds) << bounds.error();
  ASSERT_EQ(bounds->root().find("format")->string(), "llmp-p3a3-bounds/2");
  const auto per_image = *bounds->root().find("hf")->find("images");
  auto golden =
      Standing("m35-p3a3", "m35-audio3-e4b-hf",
               gd::DefaultPaths().experiments / "m35-audio3-e4b-hf" / "golden" / "provenance.json",
               "gemma4-e4b_hf_encoder.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  const std::uint32_t encoder = ImageEncoder();
  const auto& contract = model_->contract(encoder);
  ASSERT_FALSE(contract.audio);
  EXPECT_EQ(contract.spans, rt::VisionSpans::kNone);  // E4B: use_bidirectional_attention null
  for (const std::string_view name : kTowerImages) {
    auto pixels = golden->find(std::format("pixels.{}", name));
    ASSERT_TRUE(pixels) << pixels.error();
    const auto& shape = (*pixels)->shape;
    ASSERT_EQ(shape.size(), 3U);
    chat::RgbImage image{.width = static_cast<std::uint32_t>(shape[1]),
                         .height = static_cast<std::uint32_t>(shape[0])};
    image.rgb.resize((*pixels)->bytes.size());
    std::memcpy(image.rgb.data(), (*pixels)->bytes.data(), image.rgb.size());
    auto rows = rt::EncoderRowsOf(contract, image.width, image.height);
    auto grid = rt::EncoderGridOf(contract, image.width, image.height);
    ASSERT_TRUE(rows && grid);
    rt::VisionImage fitted{.planes = chat::PlanarUnit(image),
                           .pixels = image.width * image.height,
                           .width = image.width,
                           .height = image.height,
                           .rows = *rows,
                           .grid_w = grid->width,
                           .grid_h = grid->height,
                           .encoder = encoder};
    const std::array views{static_cast<const rt::VisionImage*>(&fitted)};
    auto encoded = model_->Encode(views);
    ASSERT_TRUE(encoded) << encoded.error() << "\n" << LogTail();
    auto truth = au::Floats(*golden, std::format("embd.{}", name));
    ASSERT_TRUE(truth) << truth.error();
    ASSERT_EQ(encoded->front().size(), truth->size()) << name;
    const auto spread = au::Compare(encoded->front(), *truth, contract.width);
    const auto bound = *per_image.find(name);
    const double rms_bound = *bound.find("max_rel_rms")->float64();
    const double cos_bound = *bound.find("min_row_cosine")->float64();
    std::printf("%s: %u rows, rel_rms %.6f (bound %.6f), min_row_cosine %.6f (bound %.6f)\n",
                std::string(name).c_str(), *rows, spread.rel_rms, rms_bound, spread.min_cosine,
                cos_bound);
    EXPECT_LE(spread.rel_rms, rms_bound) << name;
    EXPECT_GE(spread.min_cosine, cos_bound) << name;
  }
}

// The image encoder alone (a model with one encoder) encodes an image: the
// same tower beside the audio one (above) is not a different computation.
TEST_F(MediaMixedGpu, TheVisionTowerAloneEncodesAnImage) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto started = Start({g_vision});
  ASSERT_FALSE(started) << *started;
  rt::api::ChatRequest request;
  request.model = "e4b";
  std::vector<chat::MessagePart> parts{
      Image("shapes.png", au::ReadBytes(VisionInputs() / "shapes.png")),
      chat::TextPart{.text = "Describe the image."}};
  auto prepared = Prepare({{.role = rt::api::Role::kUser,
                            .content = chat::Content(std::move(parts)),
                            .reasoning = std::nullopt}});
  ASSERT_TRUE(prepared) << prepared.error() << "\n" << LogTail();
  ASSERT_EQ(prepared->images.size(), 1U);
  EXPECT_EQ(prepared->images[0].rows, 80U);
}

// The combined gate: each sample's F32 answer teacher-forced, every scored
// position's prefix prefilled whole from a cleared branch.
TEST_F(MediaMixedGpu, ImageAndClipScoresWithinTransformersOwnSpread) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto started = Start({g_vision, g_audio});
  ASSERT_FALSE(started) << *started;
  auto bounds = Bounds(Experiment() / "bounds-audio3.json");
  ASSERT_TRUE(bounds) << bounds.error();
  auto golden =
      Standing("m35-audio3", "mixed", Experiment() / "golden" / "mixed" / "provenance.json",
               "audio3_mixed.safetensors");
  ASSERT_TRUE(golden) << golden.error();
  auto samples = Samples();
  ASSERT_TRUE(samples) << samples.error();
  ASSERT_GE(samples->size(), 10U);
  for (const auto& sample : *samples) {
    const auto bound = *bounds->root().find("bounds")->find(sample.id);
    auto prepared = Prepare(Turn(sample.image, sample.clip, sample.audio_first, sample.answer));
    ASSERT_TRUE(prepared) << sample.id << ": " << prepared.error() << "\n" << LogTail();
    const auto tokens = prepared->prompt.tokens();
    auto ids = au::Floats(*golden, std::format("f32.ids.{}", sample.index));
    auto scores = au::Floats(*golden, std::format("f32.score.{}", sample.index));
    ASSERT_TRUE(ids && scores) << sample.id;
    // The fitted image's pixels against the golden's (diagnostic: the gate
    // runs serving's own decode and fit).
    if (auto pixels = golden->find(std::format("pixels.{}", sample.index)); pixels) {
      for (const auto& image : prepared->images) {
        if (model_->contract(image.encoder).audio) continue;
        std::printf("  %s: fitted %ux%u, golden %zux%zu\n", sample.id.c_str(), image.width,
                    image.height, static_cast<std::size_t>((*pixels)->shape[1]),
                    static_cast<std::size_t>((*pixels)->shape[0]));
      }
    }
    // The rendering against transformers' over its length: at our image rows
    // its image soft token, at our audio rows its audio one, every other
    // token equal; past its end, the generation prompt only.
    std::vector<std::int32_t> soft(tokens.size(), -1);
    for (std::size_t m = 0; m < prepared->media.size(); ++m) {
      const bool audio = model_->contract(prepared->images[m].encoder).audio;
      for (std::uint32_t r = 0; r < prepared->media[m].rows; ++r)
        if (prepared->media[m].first + r < soft.size())
          soft[prepared->media[m].first + r] = audio ? kAudioSoftToken : kImageSoftToken;
    }
    std::size_t differ = 0;
    const auto differs = [&](std::size_t i, std::int32_t want) {
      if (differ++ < 4)
        std::printf("  token %zu: ours %d, expected %d\n", i, i < tokens.size() ? tokens[i] : -1,
                    want);
    };
    if (tokens.size() < ids->size()) differ += ids->size() - tokens.size();
    for (std::size_t i = 0; i < ids->size() && i < tokens.size(); ++i) {
      const auto theirs = static_cast<std::int32_t>((*ids)[i]);
      if (soft[i] >= 0 ? theirs != soft[i] : theirs != tokens[i]) differs(i, theirs);
    }
    if (tokens.size() > ids->size()) {
      const std::span<const std::int32_t> tail(
          tokens.begin() + static_cast<std::ptrdiff_t>(ids->size()), tokens.end());
      if (!std::ranges::equal(tail, kGenerationPrompt))
        for (std::size_t k = 0; k < tail.size(); ++k)
          differs(ids->size() + k, k < kGenerationPrompt.size() ? kGenerationPrompt[k] : -1);
    }
    std::uint32_t n = 0, agree = 0;
    double sum = 0;
    for (std::size_t r = 0; r + 2 < scores->size(); r += 3) {
      const auto p = static_cast<std::size_t>((*scores)[r]);
      if (p == 0 || p > tokens.size()) continue;
      const auto target = static_cast<std::int32_t>((*scores)[r + 1]);
      const double want = (*scores)[r + 2];
      auto last = Last(*prepared, p);
      ASSERT_TRUE(last) << sample.id << ": " << last.error();
      double most = -INFINITY;
      for (const float v : *last) most = std::max(most, double{v});
      double total = 0;
      for (const float v : *last) total += std::exp(double{v} - most);
      const double got = double{(*last)[static_cast<std::size_t>(target)]} - most - std::log(total);
      agree += std::ranges::max_element(*last) - last->begin() == target ? 1 : 0;
      sum += std::abs(got - want);
      ++n;
    }
    ASSERT_FALSE(End());
    ASSERT_GT(n, 0U) << sample.id;
    const double mean = sum / n;
    const double mean_bound = *bound.find("mean_abs_nll")->float64();
    const auto agree_bound = *bound.find("min_agree_target")->int64();
    std::printf(
        "%s (%s): %u scored, mean |dnll| %.5f (bound %.5f), top-1 agree %u (bound %lld), %zu "
        "tokens differ\n",
        sample.id.c_str(), sample.audio_first ? "audio first" : "image first", n, mean, mean_bound,
        agree, static_cast<long long>(agree_bound), differ);
    EXPECT_EQ(differ, 0U) << sample.id << ": the rendering differs from transformers'";
    EXPECT_LE(mean, mean_bound) << sample.id;
    EXPECT_GE(agree, agree_bound) << sample.id;
  }
}

// Exact invariants of a mixed prompt: each part's rows byte-identical beside
// another peer, its media keys distinct and in prompt order (each kind's
// rows keyed by its own digest), a repeat byte-identical, and the report
// carrying both kinds.
TEST_F(MediaMixedGpu, MixedPartsAreKeyedAndEncodedIndependentlyOfTheirPeer) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  auto started = Start({g_vision, g_audio});
  ASSERT_FALSE(started) << *started;
  auto a = Prepare(Turn("photo.jpg", "lights.wav", false, std::nullopt));
  auto b = Prepare(Turn("photo.jpg", "library.wav", false, std::nullopt));
  auto c = Prepare(Turn("shapes.png", "lights.wav", true, std::nullopt));
  ASSERT_TRUE(a && b && c) << (a ? "" : a.error()) << (b ? "" : b.error()) << (c ? "" : c.error());
  const auto kinds = [&](const Prepared& p) {
    std::string out;
    for (const auto& image : p.images) out += model_->contract(image.encoder).audio ? 'a' : 'i';
    return out;
  };
  EXPECT_EQ(kinds(*a), "ia");
  EXPECT_EQ(kinds(*c), "ai");
  // The image's rows beside lights and beside library; the clip's beside
  // photo and beside shapes (the other order).
  EXPECT_EQ(a->rows[0], b->rows[0]) << "the image's rows moved with its peer clip";
  EXPECT_EQ(a->images[0].digest, b->images[0].digest);
  EXPECT_EQ(a->rows[1], c->rows[0]) << "the clip's rows moved with its peer image";
  EXPECT_EQ(a->images[1].digest, c->images[0].digest);
  EXPECT_NE(a->images[0].digest, a->images[1].digest);
  // The keyed prompt: each span's rows carry media keys (negative IDs),
  // distinct between the two kinds, every other token the rendering's.
  const auto keyed = rt::service_detail::KeyedPromptTokens(*model_, a->prompt, a->prompt.tokens());
  ASSERT_EQ(keyed.size(), a->prompt.tokens().size());
  ASSERT_EQ(a->media.size(), 2U);
  EXPECT_LT(a->media[0].first + a->media[0].rows, a->media[1].first);
  std::vector<std::int32_t> image_keys, audio_keys;
  for (std::size_t i = 0; i < keyed.size(); ++i) {
    const bool in_image = i >= a->media[0].first && i < a->media[0].first + a->media[0].rows;
    const bool in_audio = i >= a->media[1].first && i < a->media[1].first + a->media[1].rows;
    if (in_image) image_keys.push_back(keyed[i]);
    if (in_audio) audio_keys.push_back(keyed[i]);
    if (!in_image && !in_audio) EXPECT_EQ(keyed[i], a->prompt.tokens()[i]) << i;
  }
  for (const auto key : image_keys)
    EXPECT_TRUE(std::ranges::find(audio_keys, key) == audio_keys.end());
  // The report: both kinds.
  EXPECT_NE(a->prompt.media_fit.find("\"images\":["), std::string::npos) << a->prompt.media_fit;
  EXPECT_NE(a->prompt.media_fit.find("\"audio\":["), std::string::npos) << a->prompt.media_fit;
  // A repeat of the whole prompt: byte-identical logits.
  auto first = Last(*a, a->prompt.tokens().size());
  auto again = Last(*a, a->prompt.tokens().size());
  ASSERT_TRUE(first && again) << (first ? "" : first.error()) << (again ? "" : again.error());
  EXPECT_EQ(*first, *again);
  ASSERT_FALSE(End());
}

// What it cannot compute refuses: a model with only one of the towers
// refuses the other kind with 400; two encoders of one kind are refused at
// setup (a part names its kind, not an encoder).
TEST_F(MediaMixedGpu, AModelRefusesTheKindItHasNoEncoderFor) {
  ASSERT_FALSE(g_bf16.empty()) << "the suite's imports failed";
  {
    auto started = Start({g_audio});
    ASSERT_FALSE(started) << *started;
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.messages = Turn("photo.jpg", "lights.wav", false, std::nullopt);
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*model_, request, exchange, *memory_);
    ASSERT_FALSE(prompt);
    EXPECT_EQ(prompt.error().status, 400);
    TearDown();
    run_.clear();
  }
  {
    auto started = Start({g_vision});
    ASSERT_FALSE(started) << *started;
    rt::api::ChatRequest request;
    request.model = "e4b";
    request.messages = Turn("photo.jpg", "lights.wav", false, std::nullopt);
    TestExchange exchange;
    auto prompt = rt::service_detail::PrepareChat(*model_, request, exchange, *memory_);
    ASSERT_FALSE(prompt);
    EXPECT_EQ(prompt.error().status, 400);
    TearDown();
    run_.clear();
  }
  // Two encoders of one kind: the vision tower and a tagged re-import of it.
  auto again = Import(dir_of_vision(), "vision", "twice");
  ASSERT_TRUE(again) << again.error();
  auto refused = Start({g_vision, *again});
  ASSERT_TRUE(refused.has_value());
  EXPECT_NE(refused->find("two encoders take images"), std::string::npos) << *refused;
}

}  // namespace
