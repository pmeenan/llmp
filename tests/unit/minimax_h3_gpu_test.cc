// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <sys/stat.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "artifact/artifact.h"
#include "artifact/composition.h"
#include "base/bytes.h"
#include "base/media.h"
#include "base/sha256.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "chat/media_decode.h"
#include "components/spatial.h"
#include "components/step.h"
#include "config/node_config.h"
#include "engine/device_backend.h"
#include "engine/expert_slab.h"
#include "engine/paged_node.h"
#include "engine/paged_weights.h"
#include "engine/staged_execution.h"
#include "format/encoding.h"
#include "ir/infer.h"
#include "model/image_pipeline.h"
#include "model/minimax_h3.h"
#include "planner/policy.h"
#include "runtime/engine_video.h"
#include "runtime/serving.h"
#include "runtime/serving_support.h"
#include "spec/stored.h"

namespace llmp {
namespace {

namespace fs = std::filesystem;

std::vector<float> ReadFloatBin(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<float> out(sz / sizeof(float));
  f.read(reinterpret_cast<char*>(out.data()),
         static_cast<std::streamsize>(out.size() * sizeof(float)));
  return out;
}

std::vector<std::uint8_t> ReadBytesBin(const fs::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<std::size_t>(f.tellg());
  f.seekg(0);
  std::vector<std::uint8_t> out(sz);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
  return out;
}

double CosineSim(std::span<const float> a, std::span<const float> b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

struct FrameMetrics {
  double psnr = 0.0;
  double ssim = 0.0;
  double cosine = 0.0;
};

FrameMetrics ComputeFrameMetrics(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) {
  const std::size_t n = a.size();
  double mse = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  double mean_a = 0.0, mean_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    const double d = va - vb;
    mse += d * d;
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
    mean_a += va;
    mean_b += vb;
  }
  mean_a /= static_cast<double>(n);
  mean_b /= static_cast<double>(n);
  double var_a = 0.0, var_b = 0.0, cov = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double da = static_cast<double>(a[i]) - mean_a;
    const double db = static_cast<double>(b[i]) - mean_b;
    var_a += da * da;
    var_b += db * db;
    cov += da * db;
  }
  var_a /= static_cast<double>(n);
  var_b /= static_cast<double>(n);
  cov /= static_cast<double>(n);
  mse /= static_cast<double>(n);
  constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
  constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);
  const double ssim = ((2.0 * mean_a * mean_b + kC1) * (2.0 * cov + kC2)) /
                      ((mean_a * mean_a + mean_b * mean_b + kC1) * (var_a + var_b + kC2));
  const double psnr = mse > 0.0 ? 10.0 * std::log10((255.0 * 255.0) / mse) : 99.0;
  const double cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
  return {.psnr = psnr, .ssim = ssim, .cosine = cosine};
}

std::string FindMiniMaxComposition(const fs::path& store) {
  std::error_code ec;
  if (!fs::is_directory(store, ec)) return {};
  for (const auto& entry : fs::directory_iterator(store, ec)) {
    if (!entry.is_directory()) continue;
    auto comp = artifact::OpenComposition(entry.path());
    if (comp && comp->architecture() == "MiniMaxH3ModularPipeline") {
      return entry.path().filename().string();
    }
  }
  return {};
}

TEST(MiniMaxH3GpuTest, RealWeightsT2VMatchesDiffusersReferenceAndEncodesValidMp4) {
  const char* env_store = std::getenv("LLMP_MINIMAX_H3_STORE");
  const fs::path store =
      env_store ? fs::path(env_store) : fs::path("/mnt/llm/.llmp-m35-p8-minimax-h3-store");
  const std::string comp_id = FindMiniMaxComposition(store);
  if (comp_id.empty()) {
    GTEST_SKIP() << "model absent: no imported MiniMaxH3ModularPipeline composition in " << store;
  }

  const char* base = std::getenv("LLMP_TEST_SCRATCH");  // NOLINT(concurrency-mt-unsafe)
  const fs::path root = (base != nullptr && base[0] != '\0') ? fs::path(base) : fs::path("/tmp");
  std::error_code ec;
  fs::create_directories(root, ec);
  std::string tmpl = (root / "minimax-h3-XXXXXX").string();
  ASSERT_NE(mkdtemp(tmpl.data()), nullptr);
  const fs::path scratch = tmpl;
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{scratch};

  config::RuntimeRoles roles;
  roles.installed = store;
  roles.spill = scratch / "spill";
  roles.state = scratch / "state";
  for (const auto& path : {roles.spill, roles.state}) {
    ASSERT_TRUE(fs::create_directory(path));
    ASSERT_EQ(chmod(path.c_str(), 0700), 0);
  }
  config::NodeConfig config;
  config.storage.spill = roles.spill;
  config::ModelEntry entry;
  entry.name = "minimax-h3";
  entry.composition = comp_id;
  config.models.push_back(entry);

  runtime::ServingOptions options;
  auto server = std::make_unique<runtime::Server>(config, roles, options, stderr);
  const auto started = server->Start(true);
  ASSERT_TRUE(started) << (started ? "" : started.error());
  auto* video_ptr = dynamic_cast<runtime::StagedVideo*>(server->Find("minimax-h3"));
  ASSERT_NE(video_ptr, nullptr);
  runtime::SwapParts swap_parts;
  const auto activated = server->Activate(*video_ptr, swap_parts);
  ASSERT_TRUE(activated) << (activated ? "" : activated.error());
  runtime::StagedVideo& video = *video_ptr;

  // Verify honest 400 refusals (D-128).
  {
    auto bad_i2v = video.Generate({.prompt = "test",
                                   .width = 384,
                                   .height = 256,
                                   .num_frames = 22,
                                   .has_reference_image = true});
    ASSERT_FALSE(bad_i2v.has_value());
    EXPECT_TRUE(bad_i2v.error().starts_with("400:")) << bad_i2v.error();

    auto bad_dim =
        video.Generate({.prompt = "test", .width = 333, .height = 256, .num_frames = 22});
    ASSERT_FALSE(bad_dim.has_value());
    EXPECT_TRUE(bad_dim.error().starts_with("400:")) << bad_dim.error();
  }

  const fs::path ref_dir = store / "ref";
  const auto init_vid = ReadFloatBin(ref_dir / "t2va_init_video_noise_f32.bin");
  const auto init_aud = ReadFloatBin(ref_dir / "t2va_init_audio_noise_f32.bin");
  const auto ref_prompt = ReadFloatBin(ref_dir / "t2va_prompt_embeds_f32.bin");
  const auto ref_latents = ReadFloatBin(ref_dir / "t2va_denoised_video_latents_f32.bin");
  const auto ref_rgb = ReadBytesBin(ref_dir / "t2va_ref_frames_rgb8.bin");

  std::vector<std::uint8_t> got_rgb;
  std::vector<float> got_prompt;
  std::vector<float> got_latents;
  runtime::VideoGenerationInput req{
      .prompt = "A small red cube spinning slowly on a white table",
      .width = 384,
      .height = 256,
      .num_frames = 22,
      .fps = 24,
      .num_inference_steps = 5,
      .seed = 42,
      .init_video_noise = init_vid,
      .init_audio_noise = init_aud,
      .out_rgb24 = &got_rgb,
      .out_prompt_embeds = &got_prompt,
      .out_denoised_video_latents = &got_latents,
  };
  auto out = video.Generate(req);
  ASSERT_TRUE(out.has_value()) << out.error();
  EXPECT_EQ(out->width, 384U);
  EXPECT_EQ(out->height, 256U);
  EXPECT_EQ(out->num_frames, 22U);
  EXPECT_EQ(out->fps, 24U);

  // Save generated MP4 for external ffprobe/ffmpeg inspection.
  if (fs::is_directory(ref_dir)) {
    std::ofstream mp4_out(ref_dir / "llmp_generated.mp4", std::ios::binary | std::ios::trunc);
    mp4_out.write(reinterpret_cast<const char*>(out->mp4_bytes.data()),
                  static_cast<std::streamsize>(out->mp4_bytes.size()));
  }

  // Verify MP4 header and FFmpeg decode through llmp's own MP4/FFmpeg stack.
  const std::span<const std::uint8_t> mp4_u8(
      reinterpret_cast<const std::uint8_t*>(out->mp4_bytes.data()), out->mp4_bytes.size());
  auto hdr = base::InspectMp4Header(mp4_u8);
  ASSERT_TRUE(hdr.has_value()) << hdr.error();
  EXPECT_EQ(hdr->width, 384U);
  EXPECT_EQ(hdr->height, 256U);
  auto info = chat::media::InspectVideo(mp4_u8, {.max_pixels = 1024 * 1024, .max_frames = 64});
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->frames, 22U);

  if (!ref_prompt.empty() && got_prompt.size() == ref_prompt.size()) {
    // Transpose got_prompt [1, N_text, 5120, 1] channel-planar to row-major for cosine comparison.
    const std::size_t width_t = 5120;
    const std::size_t n_text = got_prompt.size() / width_t;
    std::vector<float> got_row(got_prompt.size());
    for (std::size_t r = 0; r < n_text; ++r)
      for (std::size_t c = 0; c < width_t; ++c)
        got_row[(r * width_t) + c] = got_prompt[r + (n_text * c)];
    const double cos_p = CosineSim(got_row, ref_prompt);
    std::cout << "[MiniMax-H3] Stage 0 prompt_embeds cosine = " << cos_p << "\n";
    EXPECT_GT(cos_p, 0.999);
  }
  if (!ref_latents.empty() && got_latents.size() == ref_latents.size()) {
    const double cos_l = CosineSim(got_latents, ref_latents);
    std::cout << "[MiniMax-H3] Stage 1 denoised_video_latents cosine = " << cos_l << "\n";
    EXPECT_GT(cos_l, 0.98);
  }
  if (!ref_rgb.empty() && got_rgb.size() == ref_rgb.size()) {
    const std::size_t frame_bytes = 384ULL * 256ULL * 3ULL;
    double min_psnr = 999.0, min_ssim = 1.0, min_cos = 1.0;
    double sum_psnr = 0.0, sum_ssim = 0.0, sum_cos = 0.0;
    for (std::size_t f = 0; f < 22; ++f) {
      const auto m = ComputeFrameMetrics(std::span(got_rgb).subspan(f * frame_bytes, frame_bytes),
                                         std::span(ref_rgb).subspan(f * frame_bytes, frame_bytes));
      std::cout << "[MiniMax-H3] Frame " << f << ": PSNR=" << m.psnr << " dB, SSIM=" << m.ssim
                << ", cosine=" << m.cosine << "\n";
      min_psnr = std::min(min_psnr, m.psnr);
      min_ssim = std::min(min_ssim, m.ssim);
      min_cos = std::min(min_cos, m.cosine);
      sum_psnr += m.psnr;
      sum_ssim += m.ssim;
      sum_cos += m.cosine;
    }
    std::cout << "[MiniMax-H3] Summary (22 frames): mean PSNR=" << (sum_psnr / 22.0) << " dB (min "
              << min_psnr << "), mean SSIM=" << (sum_ssim / 22.0) << " (min " << min_ssim
              << "), mean cosine=" << (sum_cos / 22.0) << " (min " << min_cos << ")\n";
    EXPECT_GT(min_psnr, 20.0);
    EXPECT_GT(min_ssim, 0.90);
    EXPECT_GT(min_cos, 0.99);
  }
}

TEST(MiniMaxH3GpuTest, VaeEncoder3dMatchesDiffusersReference) {
  const char* env_store = std::getenv("LLMP_MINIMAX_H3_VAE_ENC_STORE");
  const char* env_ref = std::getenv("LLMP_MINIMAX_H3_VAE_ENC_REF");
  const fs::path store = env_store ? fs::path(env_store) : fs::path("/tmp/c8h-minimax-vae-store");
  const fs::path ref_dir = env_ref ? fs::path(env_ref) : fs::path("/tmp/c8h-minimax-vae-ref");

  fs::path art_path;
  std::error_code ec;
  if (fs::is_directory(store, ec)) {
    for (const auto& entry : fs::directory_iterator(store, ec)) {
      if (!entry.is_directory()) continue;
      auto opened = artifact::Artifact::Open(entry.path());
      if (opened && (opened->model().architecture == "AutoencoderKLMiniMaxH3" ||
                     opened->model().architecture == "minimax_h3_vae_encoder")) {
        art_path = entry.path();
        break;
      }
    }
  }
  if (art_path.empty()) {
    GTEST_SKIP() << "model absent: no imported minimax_h3_vae_encoder artifact in " << store;
  }
  const auto png_bytes = ReadBytesBin(ref_dir / "ref_image.png");
  const auto ref_moments_tiled = ReadFloatBin(ref_dir / "ref_moments_tiled_f32.bin");
  const auto ref_moments_256 = ReadFloatBin(ref_dir / "ref_moments_256_f32.bin");
  if (png_bytes.empty() || ref_moments_tiled.empty() || ref_moments_256.empty()) {
    GTEST_SKIP() << "missing diffusers VAE encoder reference files in " << ref_dir;
  }

  // Decode PNG -> Lanczos resize -> ImageNet normalize.
  const chat::ImageDecodeBounds bounds{.max_bytes = 64ULL << 20U,
                                       .max_pixels = 64ULL * 1024ULL * 1024ULL,
                                       .max_decode_bytes = 256ULL << 20U};
  auto decoded = chat::DecodeImage(png_bytes, bounds);
  ASSERT_TRUE(decoded.has_value()) << decoded.error();
  ASSERT_EQ(decoded->width, 384U);
  ASSERT_EQ(decoded->height, 256U);
  auto resized = chat::ResizeImage(*decoded, 384U, 256U, chat::ResizeFilter::kLanczos);
  ASSERT_TRUE(resized.has_value()) << resized.error();
  const auto img_chw = model::MiniMaxH3PreprocessRgb24(resized->rgb, 256U, 384U);

  auto pw = std::make_unique<engine::PagedWeights>();
  ASSERT_TRUE(pw->Open(art_path).has_value());
  const auto& art = pw->artifact();
  auto stored = spec::StoredSpec(art);
  ASSERT_TRUE(stored.has_value()) << stored.error();
  auto inv = spec::SourceOf(art);
  ASSERT_TRUE(inv.has_value()) << inv.error();
  ASSERT_TRUE(components::ValidateSpec(*stored, inv->tensors).has_value());

  std::set<std::string> names;
  spec::EachComponent(stored->stages[0], [&](const spec::ComponentRef& c, std::string_view) {
    for (const auto& b : c.weights) names.insert(b.tensor);
  });
  std::vector<model::ImageTensor> src_tensors;
  std::vector<components::BoundTensor> table;
  for (const auto& name : names) {
    const auto f = std::ranges::find_if(inv->tensors, [&](const spec::SourceTensor& t) {
      return t.name == name && t.part == format::PartRole::kData;
    });
    ASSERT_NE(f, inv->tensors.end()) << name;
    std::vector<std::uint64_t> sh;
    for (std::size_t d = 0; d < f->format.shape.rank; ++d)
      sh.push_back(f->format.shape.ne[f->format.shape.rank - 1 - d]);
    src_tensors.push_back({.name = name,
                           .dtype = format::Info(f->format.encoding).name,
                           .shape = sh,
                           .part = f->part});
    const auto rf = std::ranges::find_if(art.resources(), [&](const auto& r) {
      return r.format && r.part == format::PartRole::kData &&
             std::ranges::contains(r.roles, std::string_view(name));
    });
    ASSERT_NE(rf, art.resources().end()) << name;
    table.push_back({.name = name, .format = *rf->format});
  }
  auto res_ids = model::BindImageComponent(src_tensors, art.model().architecture, art);
  ASSERT_TRUE(res_ids.has_value()) << res_ids.error();
  auto slabs = engine::ExpertSlabsOf(art, 16);
  ASSERT_TRUE(slabs.has_value()) << slabs.error();

  engine::PagedNode node{{.slot_bytes = engine::kSlabSlotBytes}};
  ASSERT_TRUE(node.Open().has_value());
  constexpr std::uint64_t kCap = 1024ULL << 20U;
  auto allowance = runtime::serving_support::AdmitStartup(node, 65536, kCap);
  ASSERT_TRUE(allowance.has_value()) << allowance.error();
  auto construction = std::move(*allowance);
  auto charge = [&](std::uint64_t bytes) -> bool {
    return runtime::serving_support::ChargeExecutionMetadata(construction, bytes, &node, kCap);
  };
  auto release = [&](std::uint64_t bytes) { construction->Release(bytes); };

  auto backend = engine::CreateDeviceBackend(node, 0, {});
  ASSERT_TRUE(backend.has_value()) << backend.error();
  ASSERT_TRUE((*backend)->Declare({}, charge, release).has_value());
  ASSERT_TRUE((*backend)->FundConstruction(charge, release).has_value());

  const std::uint64_t memo_bytes = 64ULL << 20U;
  ASSERT_TRUE(charge(memo_bytes));
  ir::InferenceScope inf(memo_bytes);
  const std::array<std::span<const components::BoundTensor>, 1> tbl{table};
  const std::array owners{components::SpatialOwner{0, {256, 256, 3, 1}}};
  auto graph = components::BuildSpatialStep(*stored, tbl, owners, {charge, release},
                                            {.links = stored->stages[0].links,
                                             .reference_buffers = false,
                                             .input_encoding = format::Encoding::kF32,
                                             .exports = stored->stages[0].exports,
                                             .inputs = {},
                                             .sink_layouts = true,
                                             .stage = 0});
  ASSERT_TRUE(graph.has_value()) << graph.error();

  auto res_map = std::make_shared<std::map<ir::WeightRef, std::uint32_t>>();
  for (const auto& w : graph->weights()) {
    const auto f = std::ranges::find(src_tensors, w.parts[0].first, &model::ImageTensor::name);
    ASSERT_NE(f, src_tensors.end());
    res_map->emplace(w.ref, (*res_ids)[static_cast<std::size_t>(f - src_tensors.begin())]);
  }
  struct Keep {
    std::shared_ptr<std::map<ir::WeightRef, std::uint32_t>> res;
    std::shared_ptr<const components::SpatialGraph> graph;
    std::unique_ptr<kernels::DeviceBackend> backend;
  };
  auto keep = std::make_shared<Keep>();
  keep->res = res_map;
  keep->graph = std::make_shared<const components::SpatialGraph>(std::move(*graph));
  keep->backend = std::move(*backend);
  const engine::PagedWeights* pw_raw = pw.get();
  kernels::Addresses addrs;
  addrs.weight = [pw_raw, res_map](const ir::WeightRef& ref, format::PartRole part) {
    const auto at = res_map->find(ref);
    if (part != format::PartRole::kData || at == res_map->end()) return std::uint64_t{0};
    return pw_raw->resource_address(at->second);
  };
  addrs.weight_alignment = [](const ir::WeightRef&, format::PartRole) { return 256; };

  auto pack_tile = [&](std::uint32_t x0) {
    std::vector<float> tile(3ULL * 256ULL * 256ULL, 0.0f);
    for (std::uint32_t c = 0; c < 3; ++c)
      for (std::uint32_t y = 0; y < 256; ++y)
        std::memcpy(tile.data() + (c * 256ULL * 256ULL) + (y * 256ULL),
                    img_chw.data() + (c * 256ULL * 384ULL) + (y * 384ULL) + x0,
                    256ULL * sizeof(float));
    std::vector<std::byte> bytes(tile.size() * sizeof(float));
    std::memcpy(bytes.data(), tile.data(), bytes.size());
    return bytes;
  };

  base::Sha256 h;
  const std::string_view tag = "minimax_h3_vae_enc_256x256";
  h.Update(std::as_bytes(std::span(tag.data(), tag.size())));
  const auto id = h.Finish();

  engine::StagedProgram prog{
      .graph = keep->graph,
      .weights = 0,
      .observation = 0,
      .compiler_memo_bytes = memo_bytes,
      .addresses = std::move(addrs),
      .inputs = {std::uint32_t{0}},
      .outputs = {std::nullopt},
      .invariant = {},
      .pipeline_stage = 0,
  };
  engine::StagedRequest req;
  req.keep = keep;
  req.whole = true;
  req.identity = id;
  req.layout = id;
  req.ports = {
      engine::StagedPort{.format = ir::Dense(format::Encoding::kF32, ir::ShapeOf({256, 256, 3, 1})),
                         .initial = pack_tile(0)}};
  req.sequence = {{.stage = 0, .iteration = 0}};

  engine::StagedExecutionParts parts;
  parts.keep = keep;
  parts.architecture = "minimax_h3_vae_encoder";
  parts.construction = construction;
  parts.geometry_keep = keep;
  parts.identity = id;
  parts.backend = std::make_shared<kernels::StepBackend>(keep->backend->Backend());
  parts.stages.push_back(std::move(prog));
  parts.request = std::move(req);
  parts.weights.push_back({.weights = std::move(pw),
                           .places = std::move(slabs->places),
                           .slabs = std::move(slabs->slabs)});
  parts.kernel_memory = engine::BackendKernelMemory(*keep->backend, "vae_enc");
  auto* b_ptr = keep->backend.get();
  parts.prepare =
      [b_ptr](std::span<const std::uint64_t> bases) -> std::expected<void, std::string> {
    if (auto ok = b_ptr->BindWorkspaces(bases); !ok) return std::unexpected(ok.error());
    return {};
  };
  parts.retire = [b_ptr]() { b_ptr->ReleaseWorkspaces(); };
  parts.launch = [&node, b_ptr](llmp::providers::AddressRange)
      -> std::expected<std::unique_ptr<kernels::StepLaunch>, std::string> {
    return b_ptr->Launch(
        {.base = node.pool().base, .size = base::Bytes(node.pool().capacity_bytes)},
        /*allow_lanes=*/false);
  };

  auto exec = engine::StagedExecution::Create(node, 0);
  ASSERT_TRUE(exec.has_value()) << exec.error();
  struct ExecGuard {
    engine::PagedNode& n;
    engine::StagedExecutionOwner& owner;
    ~ExecGuard() {
      (void)n.TearDown({});
      if (owner) (void)owner->Release();
    }
  } exec_guard{node, *exec};
  {
    auto ok = (*exec)->Setup(std::move(parts));
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  {
    auto ok = node.MapWorkspace((*exec)->activations_needed(), (*exec)->pool_needed(), 0,
                                /*pageable=*/false);
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  {
    auto ok = node.Start(base::Bytes(16ULL << 30U));
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  {
    auto ok = (*exec)->Register();
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  {
    auto ok = (*exec)->Bind();
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  node.Run();
  {
    scheduler::AcquireReport rep{};
    auto ok = node.Acquire((*exec)->everything(), rep, "vae_enc");
    ASSERT_TRUE(ok.has_value()) << ok.error();
    auto post = (*exec)->AfterLoad();
    ASSERT_TRUE(post.has_value()) << post.error();
  }

  const auto x_plan = model::MiniMaxH3SplitTiles(384, 256, 64, 16);
  ASSERT_EQ(x_plan.starts.size(), 2U);
  ASSERT_EQ(x_plan.starts[0], 0U);
  ASSERT_EQ(x_plan.starts[1], 128U);
  ASSERT_EQ(x_plan.overlaps[0], 128U);

  std::vector<std::vector<float>> tile_out(2);
  std::size_t wi = 0;
  std::vector<std::byte> next_bytes;
  auto on_tile = [&](std::span<const std::byte> observed,
                     std::vector<engine::StagedExecution::LoopPortUpdate>& next_ports) -> bool {
    const auto* f = reinterpret_cast<const float*>(observed.data());
    tile_out[wi].assign(f, f + (observed.size() / sizeof(float)));
    ++wi;
    if (wi >= 2) return false;
    next_bytes = pack_tile(x_plan.starts[wi]);
    next_ports = {{.port = 0, .bytes = next_bytes}};
    return true;
  };
  {
    auto ok = (*exec)->RunLoop(0, on_tile, {});
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }
  {
    auto td = node.TearDown({});
    ASSERT_TRUE(td.has_value()) << td.error();
    auto ok = (*exec)->Release();
    ASSERT_TRUE(ok.has_value()) << ok.error();
  }

  // 1. Compare single 256x256 tile against diffusers AutoencoderKLMiniMaxH3._encode(256x256).
  ASSERT_EQ(tile_out[0].size(), ref_moments_256.size());
  const double cos_256 = CosineSim(tile_out[0], ref_moments_256);
  double mse_256 = 0.0, max_abs_256 = 0.0;
  for (std::size_t i = 0; i < tile_out[0].size(); ++i) {
    ASSERT_TRUE(std::isfinite(tile_out[0][i])) << "non-finite tile_out[0] at i=" << i;
    const double d = std::abs(static_cast<double>(tile_out[0][i]) - ref_moments_256[i]);
    mse_256 += d * d;
    max_abs_256 = std::max(max_abs_256, d);
  }
  const double rms_256 = std::sqrt(mse_256 / static_cast<double>(tile_out[0].size()));
  std::cout << "[MiniMax-H3 VAE Encoder] 256x256 single tile: cos=" << cos_256 << " rms=" << rms_256
            << " max_abs=" << max_abs_256 << "\n";
  EXPECT_GT(cos_256, 0.9999);
  EXPECT_LT(rms_256, 1e-3);

  // 2. Stitch 2x1 tiles in latent space (overlap = 128/16 = 8 cols) and compare against diffusers
  // tiled _encode.
  const auto blended_right = model::MiniMaxH3BlendCTHW(tile_out[0], 48, 1, 16, 16, tile_out[1], 1,
                                                       16, 16, /*blend_extent=*/8, /*dim=*/3);
  std::vector<float> stitched(48ULL * 16ULL * 24ULL, 0.0f);
  for (std::uint32_t c = 0; c < 48; ++c) {
    for (std::uint32_t y = 0; y < 16; ++y) {
      std::memcpy(stitched.data() + (((c * 16ULL) + y) * 24ULL),
                  tile_out[0].data() + (((c * 16ULL) + y) * 16ULL), 8ULL * sizeof(float));
      std::memcpy(stitched.data() + (((c * 16ULL) + y) * 24ULL) + 8ULL,
                  blended_right.data() + (((c * 16ULL) + y) * 16ULL), 16ULL * sizeof(float));
    }
  }
  ASSERT_EQ(stitched.size(), ref_moments_tiled.size());
  const double cos_tiled = CosineSim(stitched, ref_moments_tiled);
  double mse_tiled = 0.0, max_abs_tiled = 0.0;
  for (std::size_t i = 0; i < stitched.size(); ++i) {
    ASSERT_TRUE(std::isfinite(stitched[i])) << "non-finite stitched at i=" << i;
    const double d = std::abs(static_cast<double>(stitched[i]) - ref_moments_tiled[i]);
    mse_tiled += d * d;
    max_abs_tiled = std::max(max_abs_tiled, d);
  }
  const double rms_tiled = std::sqrt(mse_tiled / static_cast<double>(stitched.size()));
  std::cout << "[MiniMax-H3 VAE Encoder] 384x256 tiled: cos=" << cos_tiled << " rms=" << rms_tiled
            << " max_abs=" << max_abs_tiled << "\n";
  EXPECT_GT(cos_tiled, 0.9999);
  EXPECT_LT(rms_tiled, 1e-3);
}

}  // namespace
}  // namespace llmp
