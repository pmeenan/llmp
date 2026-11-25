// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "artifact_writer.h"
#include "chat/audio.h"
#include "chat/image_decode.h"
#include "chat/image_preprocess.h"
#include "planner/policy.h"
#include "runtime/audio_input.h"
#include "runtime/engine_pipeline.h"
#include "runtime/serving.h"
#include "runtime/vision_input.h"
#include "spec/spec.h"
#include "spec/stored.h"

namespace {
namespace fs = std::filesystem;
namespace cfg = llmp::config;
namespace rt = llmp::runtime;
namespace sp = llmp::spec;
namespace chat = llmp::chat;

struct CloseFile {
  void operator()(std::FILE* file) const {
    if (file != nullptr) (void)std::fclose(file);
  }
};

std::string ReadBytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void Die(std::string_view msg) {
  std::fprintf(stderr, "llmp_encoder_bench: %.*s\n", static_cast<int>(msg.size()), msg.data());
  std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path store_dir, input_path, dump_out;
  std::string artifact_id;
  int warmup = 3;
  int iters = 5;
  bool tf32_attn = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    const auto val = [&]() -> std::string {
      if (i + 1 >= argc) Die(std::format("missing value for {}", a));
      return argv[++i];
    };
    if (a == "--store")
      store_dir = val();
    else if (a == "--artifact")
      artifact_id = val();
    else if (a == "--input")
      input_path = val();
    else if (a == "--warmup")
      warmup = std::atoi(val().c_str());
    else if (a == "--iters")
      iters = std::atoi(val().c_str());
    else if (a == "--dump-out")
      dump_out = val();
    else if (a == "--tf32-attn")
      tf32_attn = true;
    else
      Die(std::format("unknown arg: {}", a));
  }
  if (store_dir.empty() || artifact_id.empty() || input_path.empty())
    Die("usage: llmp_encoder_bench --store DIR --artifact ID --input FILE [--warmup N] [--iters "
        "N] [--dump-out FILE]");

  std::error_code ec;
  if (!fs::is_directory(store_dir / artifact_id, ec))
    Die(std::format("artifact {} missing in {}", artifact_id, store_dir.string()));

  std::string tmpl = "/tmp/llmp-enc-bench-XXXXXX";
  if (mkdtemp(tmpl.data()) == nullptr) Die("mkdtemp failed");
  const fs::path scratch = tmpl;
  const fs::path local_store = scratch / "store";
  const fs::path spill = scratch / "spill";
  const fs::path state = scratch / "state";
  for (const auto& p : {local_store, spill, state}) {
    fs::create_directory(p);
    chmod(p.c_str(), 0700);
  }
  fs::create_directory_symlink(store_dir / artifact_id, local_store / artifact_id, ec);
  if (ec) Die(ec.message());

  auto cleanup = [&] {
    std::error_code cec;
    fs::remove_all(scratch, cec);
  };

  auto art = rt::OpenInstalled(local_store, artifact_id);
  if (!art) {
    cleanup();
    Die(art.error());
  }
  auto stored = sp::StoredSpec(*art);
  if (!stored || stored->stages.empty()) {
    cleanup();
    Die(stored ? "empty stages" : stored.error());
  }
  const sp::Stage stage = stored->stages.front();
  sp::ModelSpec spec{.pipeline = sp::PipelineKind::kVideo, .stages = {stage}};
  spec.stages.front().artifact = 0;
  sp::Canonicalize(spec);
  if (auto v = sp::Validate(spec); !v) {
    cleanup();
    Die(v.error());
  }

  llmp::test::CompositionPlan comp;
  comp.architecture = "EncoderBench";
  comp.components = {{"enc", artifact_id, art->model().architecture}};
  comp.spec = sp::ToJson(spec);
  const std::string comp_id =
      llmp::test::Publish(local_store, llmp::test::Render(comp)).filename().string();

  cfg::NodeConfig config;
  cfg::ModelEntry entry;
  entry.name = "enc";
  entry.composition = comp_id;
  config.models = {entry};

  cfg::RuntimeRoles roles;
  roles.installed = local_store;
  roles.spill = spill;
  roles.state = state;
  rt::ServingOptions options;
  options.diagnostic_budget_cap_bytes = 32ULL << 30U;
  options.diagnostic_startup_host_bytes = (64ULL << 20U) + (4ULL << 30U);
  if (tf32_attn) {
    llmp::planner::Policy p;
    p.numerical_candidates.push_back(llmp::ir::NumericalChange::kTf32Attention);
    llmp::planner::Canonicalize(p);
    options.diagnostic_target_policy = llmp::planner::ToText(p);
  }

  std::unique_ptr<std::FILE, CloseFile> log(std::tmpfile());
  auto server = std::make_unique<rt::Server>(config, roles, options, log.get());
  if (auto s = server->Start(true); !s) {
    cleanup();
    Die(s.error());
  }
  auto* pipeline = dynamic_cast<rt::EnginePipeline*>(server->Find("enc"));
  if (pipeline == nullptr) {
    cleanup();
    Die("no EnginePipeline");
  }
  rt::SwapParts parts;
  if (auto a = server->Activate(*pipeline, parts); !a) {
    cleanup();
    Die(a.error());
  }

  const std::string raw = ReadBytes(input_path);
  if (raw.empty()) {
    cleanup();
    Die(std::format("empty input {}", input_path.string()));
  }

  std::vector<rt::PipelineInput> inputs;
  if (auto audio_spec = rt::AudioInputOf(stage); audio_spec) {
    auto decoded =
        chat::DecodeAudio(std::span(reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()));
    if (!decoded) {
      cleanup();
      Die(decoded.error());
    }
    std::vector<float> samples = decoded->mono;
    if (decoded->header.rate != audio_spec->mel.rate) {
      auto res = chat::Resample(samples, decoded->header.rate, audio_spec->mel.rate);
      if (!res) {
        cleanup();
        Die(res.error());
      }
      samples = std::move(*res);
    }
    const auto windows = chat::AudioWindows(samples.size(), audio_spec->mel);
    for (const auto& w : windows) {
      auto mel = chat::LogMelFeatures(std::span(samples).subspan(w.start, w.end - w.start),
                                      audio_spec->mel);
      if (!mel) {
        cleanup();
        Die(mel.error());
      }
      rt::PipelineInput in;
      const auto bytes = std::as_bytes(std::span(*mel));
      in.input.assign(bytes.begin(), bytes.end());
      in.input_rows = static_cast<std::uint32_t>(mel->size());
      in.input_shape = llmp::components::SpatialShape{audio_spec->mel.bins,
                                                      mel->size() / audio_spec->mel.bins, 1, 1};
      inputs.push_back(std::move(in));
    }
  } else {
    auto img_spec = rt::VisionInputOf(stage);
    if (!img_spec) {
      cleanup();
      Die(img_spec.error());
    }
    auto decoded = chat::DecodeImage(
        std::span(reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()),
        {.max_bytes = raw.size(), .max_pixels = 64ULL << 20U, .max_decode_bytes = 256ULL << 20U});
    if (!decoded) {
      cleanup();
      Die(decoded.error());
    }
    const bool dynamic = img_spec->align != 0;
    if (img_spec->max_tiles_per_side > 0) {
      auto tiles = chat::TileImage(*decoded, *img_spec);
      if (!tiles) {
        cleanup();
        Die(tiles.error());
      }
      for (const auto& tile : *tiles) {
        const auto planes = chat::PlanarUnit(tile);
        rt::PipelineInput in;
        const auto bytes = std::as_bytes(std::span(planes));
        in.input.assign(bytes.begin(), bytes.end());
        in.input_rows = tile.width * tile.height;
        if (dynamic) in.input_shape = llmp::components::SpatialShape{tile.width, tile.height, 3, 1};
        inputs.push_back(std::move(in));
      }
    } else {
      auto fitted = chat::FitImage(*decoded, *img_spec);
      if (!fitted) {
        cleanup();
        Die(fitted.error());
      }
      const auto planes = chat::PlanarUnit(*fitted);
      rt::PipelineInput in;
      const auto bytes = std::as_bytes(std::span(planes));
      in.input.assign(bytes.begin(), bytes.end());
      in.input_rows = fitted->width * fitted->height;
      if (dynamic)
        in.input_shape = llmp::components::SpatialShape{fitted->width, fitted->height, 3, 1};
      inputs.push_back(std::move(in));
    }
  }

  std::vector<rt::PipelineOutput> last_out;
  for (int w = 0; w < warmup; ++w) {
    auto r = pipeline->Run(inputs);
    if (!r) {
      cleanup();
      Die(r.error());
    }
    if (w == 0) last_out = std::move(*r);
  }
  std::vector<double> times_ms;
  times_ms.reserve(static_cast<std::size_t>(iters));
  for (int it = 0; it < iters; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    auto r = pipeline->Run(inputs);
    const auto t1 = std::chrono::steady_clock::now();
    if (!r) {
      cleanup();
      Die(r.error());
    }
    if (last_out.empty()) last_out = std::move(*r);
    times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  std::uint64_t total_rows = 0;
  std::uint64_t width = 0;
  for (const auto& o : last_out) {
    total_rows += o.shape.width * o.shape.height;
    width = o.shape.channels;
  }

  if (!dump_out.empty()) {
    std::vector<float> row_major;
    row_major.reserve(static_cast<std::size_t>(total_rows * width));
    for (const auto& o : last_out) {
      const std::uint64_t rows = o.shape.width * o.shape.height;
      const std::uint64_t ch = o.shape.channels;
      for (std::uint64_t r = 0; r < rows; ++r)
        for (std::uint64_t c = 0; c < ch; ++c) row_major.push_back(o.values[r + (rows * c)]);
    }
    std::ofstream out(dump_out, std::ios::binary);
    out.write(reinterpret_cast<const char*>(row_major.data()),
              static_cast<std::streamsize>(row_major.size() * sizeof(float)));
  }

  const double mean_ms = times_ms.empty() ? 0.0
                                          : std::accumulate(times_ms.begin(), times_ms.end(), 0.0) /
                                                static_cast<double>(times_ms.size());
  std::printf(
      "{\"rows\": %llu, \"width\": %llu, \"tiles\": %zu, \"mean_ms\": %.3f, \"times_ms\": [",
      static_cast<unsigned long long>(total_rows), static_cast<unsigned long long>(width),
      last_out.size(), mean_ms);
  for (std::size_t i = 0; i < times_ms.size(); ++i)
    std::printf("%s%.3f", i == 0 ? "" : ", ", times_ms[i]);
  std::printf("]}\n");

  if (!server->TearDown()) std::ignore = server.release();
  server.reset();
  cleanup();
  return 0;
}
