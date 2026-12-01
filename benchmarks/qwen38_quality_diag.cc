// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Dedicated Qwen3.8 Quality Diagnostic Benchmark (Spike 61).
// Evaluates 1536-prompt + 32-history Teacher32 heads and 1565-ID frontier head
// on shared component engine across controlled diagnostic arms.
// Usage: llmp_qwen38_quality_diag --store <dir> --artifact <id> --assets <dir>
//                                --scratch <dir> --inputs <dir> --out <dir>
//                                [--chunk <int>] [--mode <default|a_expf|no_mxfp8_cutlass|q8_kv>]
//                                [--policy <str>] [--frontier-prompt <path>]

#include <cuda_runtime.h>
#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "base/json.h"
#include "base/sha256.h"
#include "runtime/serving.h"

namespace rt = llmp::runtime;

namespace {

constexpr std::uint32_t kContext = 2048;
constexpr std::uint32_t kTeacherSteps = 32;
constexpr std::size_t kVocab = 248320;

template <class T>
std::string Digest(const std::vector<T>& values) {
  return llmp::base::ToHex(llmp::base::Sha256{}.Update(std::as_bytes(std::span(values))).Finish());
}

std::expected<std::vector<std::int32_t>, std::string> LoadPrompt(
    const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) return std::unexpected("failed to open prompt file: " + path.string());
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto doc = llmp::base::json::Parse(text);
  if (!doc) return std::unexpected("failed to parse prompt json: " + doc.error().ToString());
  auto decode = doc->root().find("decode");
  if (!decode || !decode->is_array() || decode->size() == 0)
    return std::unexpected("no decode array in prompt.json");
  auto first = decode->at(0);
  auto ids_val = first.find("prompt_token_ids");
  if (!ids_val || !ids_val->is_array())
    return std::unexpected("no prompt_token_ids in prompt.json");
  std::vector<std::int32_t> ids;
  ids.reserve(ids_val->size());
  for (std::size_t i = 0; i < ids_val->size(); ++i) {
    auto v = ids_val->at(i).int64();
    if (!v) return std::unexpected("non-integer token id in prompt.json");
    ids.push_back(static_cast<std::int32_t>(*v));
  }
  return ids;
}

std::expected<std::vector<std::int32_t>, std::string> LoadHistory(
    const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) return std::unexpected("failed to open history file: " + path.string());
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  auto doc = llmp::base::json::Parse(text);
  if (!doc) return std::unexpected("failed to parse history json: " + doc.error().ToString());
  llmp::base::json::Value arr = doc->root();
  if (doc->root().is_object()) {
    auto plain = doc->root().find("plain");
    if (plain && plain->is_array()) arr = *plain;
  }
  if (!arr.is_array()) return std::unexpected("history is not an array");
  std::vector<std::int32_t> ids;
  ids.reserve(arr.size());
  for (std::size_t i = 0; i < arr.size(); ++i) {
    auto v = arr.at(i).int64();
    if (!v) return std::unexpected("non-integer history id in native-histories.json");
    ids.push_back(static_cast<std::int32_t>(*v));
  }
  return ids;
}

std::expected<std::vector<std::int32_t>, std::string> LoadFrontier(
    const std::filesystem::path& path, std::span<const std::int32_t> prompt,
    std::span<const std::int32_t> history) {
  std::error_code ec;
  if (std::filesystem::exists(path, ec) && !ec) {
    std::ifstream file(path);
    if (file) {
      std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      auto doc = llmp::base::json::Parse(text);
      if (doc && doc->root().is_array() && doc->root().size() == 1565) {
        std::vector<std::int32_t> ids;
        ids.reserve(1565);
        for (std::size_t i = 0; i < doc->root().size(); ++i) {
          ids.push_back(static_cast<std::int32_t>(*doc->root().at(i).int64()));
        }
        return ids;
      }
    }
  }
  if (prompt.size() < 1536 || history.size() < 29) {
    return std::unexpected("cannot synthesize frontier prompt: insufficient prompt/history");
  }
  std::vector<std::int32_t> ids;
  ids.reserve(1565);
  ids.insert(ids.end(), prompt.begin(), prompt.begin() + 1536);
  ids.insert(ids.end(), history.begin(), history.begin() + 29);
  return ids;
}

struct Lifetime {
  llmp::config::NodeConfig config;
  llmp::config::RuntimeRoles roles;
  rt::ServingOptions options;
  std::unique_ptr<rt::Server> server;
};

}  // namespace

int main(int argc, char** argv) {
  std::string store_dir;
  std::string artifact_id;
  std::string assets_dir;
  std::string scratch_dir;
  std::string inputs_dir;
  std::string frontier_prompt_path;
  std::string out_dir;
  std::string mode = "default";
  std::string policy_override;
  int prefill_chunk = 512;
  bool debug_plans = false;
  bool frontier_only = false;
  bool teacher_only = false;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "--store" && i + 1 < argc)
      store_dir = argv[++i];
    else if (arg == "--artifact" && i + 1 < argc)
      artifact_id = argv[++i];
    else if (arg == "--assets" && i + 1 < argc)
      assets_dir = argv[++i];
    else if (arg == "--scratch" && i + 1 < argc)
      scratch_dir = argv[++i];
    else if (arg == "--inputs" && i + 1 < argc)
      inputs_dir = argv[++i];
    else if (arg == "--frontier-prompt" && i + 1 < argc)
      frontier_prompt_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc)
      out_dir = argv[++i];
    else if (arg == "--mode" && i + 1 < argc)
      mode = argv[++i];
    else if (arg == "--policy" && i + 1 < argc)
      policy_override = argv[++i];
    else if (arg == "--debug-plans")
      debug_plans = true;
    else if (arg == "--frontier-only")
      frontier_only = true;
    else if (arg == "--teacher-only")
      teacher_only = true;
    else if (arg == "--chunk" && i + 1 < argc) {
      prefill_chunk = std::stoi(argv[++i]);
    }
  }

  if (store_dir.empty() || artifact_id.empty() || scratch_dir.empty() || out_dir.empty()) {
    std::println(stderr,
                 "usage: {} --store <dir> --artifact <id> [--assets <dir>] --scratch <dir> "
                 "--out <dir> [--inputs <dir>] [--frontier-prompt <path>] [--chunk <int>] "
                 "[--mode <default|a_expf|no_mxfp8_cutlass|q8_kv>] [--policy <str>]",
                 argv[0]);
    return 2;
  }

  if (inputs_dir.empty()) {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      std::println(stderr, "error: --inputs not specified and HOME is unset");
      return 2;
    }
    inputs_dir = std::string(home) + "/.local/share/llmp/references/qwen-device-masks/inputs";
  }
  if (frontier_prompt_path.empty()) {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      std::println(stderr, "error: --frontier-prompt not specified and HOME is unset");
      return 2;
    }
    frontier_prompt_path =
        std::string(home) + "/scratch/m35-qwen-frontier-quality/frontier1/frontier-prompts.json";
  }

  std::println("=== Qwen3.8 Quality Diagnostic Benchmark ===");
  std::println("store: {}", store_dir);
  std::println("artifact: {}", artifact_id);
  std::println("assets: {}", assets_dir);
  std::println("scratch: {}", scratch_dir);
  std::println("inputs: {}", inputs_dir);
  std::println("frontier_prompt: {}", frontier_prompt_path);
  std::println("out: {}", out_dir);
  std::println("mode: {}", mode);
  std::println("chunk: {}", prefill_chunk);
  if (!policy_override.empty()) {
    std::println("policy_override: {}", policy_override);
  }

  // Load input tokens.
  auto prompt_tokens = LoadPrompt(std::filesystem::path(inputs_dir) / "prompt.json");
  if (!prompt_tokens) {
    std::println(stderr, "Error loading prompt: {}", prompt_tokens.error());
    return 1;
  }
  auto history_tokens = LoadHistory(std::filesystem::path(inputs_dir) / "native-histories.json");
  if (!history_tokens) {
    std::println(stderr, "Error loading history: {}", history_tokens.error());
    return 1;
  }
  auto frontier_tokens = LoadFrontier(frontier_prompt_path, *prompt_tokens, *history_tokens);
  if (!frontier_tokens) {
    std::println(stderr, "Error loading frontier: {}", frontier_tokens.error());
    return 1;
  }

  std::println("Loaded prompt tokens: {} (digest: {})", prompt_tokens->size(),
               Digest(*prompt_tokens));
  std::println("Loaded history tokens: {} (digest: {})", history_tokens->size(),
               Digest(*history_tokens));
  std::println("Loaded frontier tokens: {} (digest: {})", frontier_tokens->size(),
               Digest(*frontier_tokens));

  std::error_code error;
  std::filesystem::create_directories(out_dir, error);
  if (error) {
    std::println(stderr, "Failed to create out dir: {}", error.message());
    return 1;
  }

  auto life = std::make_unique<Lifetime>();
  life->roles.installed = store_dir;
  life->roles.spill = std::filesystem::path(scratch_dir) / "spill";
  life->roles.state = std::filesystem::path(scratch_dir) / "state";

  if (std::filesystem::exists(scratch_dir, error) || error) {
    std::println(stderr, "scratch must be new so every arm starts fresh");
    return 2;
  }
  for (const auto& path : {life->roles.spill, life->roles.state}) {
    std::filesystem::create_directories(path, error);
    if (error || chmod(path.c_str(), 0700) != 0) return 2;
  }

  llmp::config::ModelEntry entry;
  entry.name = "target";
  entry.artifact = artifact_id;
  // Without --assets, the artifact's own tokenizer and template (D-137).
  if (!assets_dir.empty()) {
    entry.tokenizer = std::filesystem::path(assets_dir) / "tokenizer.json";
    entry.chat_template = std::filesystem::path(assets_dir) / "chat_template.jinja";
  }
  entry.overrides["context"] = std::int64_t{kContext};
  entry.overrides["prefill_chunk"] = std::int64_t{prefill_chunk};
  entry.overrides["max_slots"] = std::int64_t{1};

  if (mode == "q8_kv") {
    entry.overrides["kv_cache_encoding"] = std::string("q8_0");
  }

  life->config.models.push_back(std::move(entry));
  life->options.keep_conversations = false;
  if (debug_plans) life->options.debug_plans = true;

  if (mode == "no_mxfp8_cutlass") {
    life->options.diagnostic_target_policy =
        "max_decode_rows 1\ndisable hc_fold_inputs\ndisable mxfp8_inputs\n";
  }
  if (!policy_override.empty()) {
    life->options.diagnostic_target_policy = policy_override;
  }

  life->server = std::make_unique<rt::Server>(life->config, life->roles, life->options, stderr);

  auto run = [&]() -> rt::Status {
    if (auto started = life->server->Start(true); !started) return started;
    auto* model = dynamic_cast<rt::Llm*>(life->server->Find("target"));
    if (!model) return std::unexpected("target model not found");

    std::println("Model settings: {}", model->settings().Summary());
    rt::SwapParts swap;
    if (auto activated = life->server->Activate(*model, swap); !activated) return activated;

    auto branch_exp = model->branch(0);
    if (!branch_exp) return std::unexpected(branch_exp.error());
    rt::Llm::Branch* branch = *branch_exp;

    std::array<rt::Llm::Branch*, 1> branches{branch};
    if (auto active = life->server->SelectRequestBranches(*model, std::span(branches)); !active)
      return active;

    auto payment = life->server->node().PrepayHost(2ULL * model->logit_width() * sizeof(float) +
                                                   (16ULL << 20U));
    if (!payment) return std::unexpected(payment.error());

    std::println("Logit width: {}, prefill capacity: {}", model->logit_width(),
                 model->prefill_wave_capacity());
    if (model->logit_width() != kVocab) {
      return std::unexpected(
          std::format("unexpected logit width: {} != {}", model->logit_width(), kVocab));
    }

    // Optional Arm A1 perturbation: perturb ssm_a in memory on device after load.
    if (mode == "a_expf") {
      std::println("Applying Arm A1 in-memory perturbation to ssm_a (single-precision -expf)...");
      std::size_t perturbed_count = 0;
      for (std::size_t s = 0; s < model->runner().stage_weights().size(); ++s) {
        const auto& paged = *model->runner().stage_weights()[s].weights;
        for (std::uint32_t i = 0; i < paged.artifact().resources().size(); ++i) {
          const auto& res = paged.artifact().resources()[i];
          if (res.name.ends_with(".ssm_a")) {
            std::uint64_t dev_ptr = paged.resource_address(i);
            std::vector<float> buf(res.bytes.value() / sizeof(float));
            auto err = cudaMemcpy(buf.data(), reinterpret_cast<const void*>(dev_ptr),
                                  res.bytes.value(), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              return std::unexpected(
                  std::format("cudaMemcpy D2H failed: {}", cudaGetErrorString(err)));
            }
            for (float& v : buf) {
              float a_log = std::logf(-v);
              v = -expf(a_log);
              perturbed_count++;
            }
            err = cudaMemcpy(reinterpret_cast<void*>(dev_ptr), buf.data(), res.bytes.value(),
                             cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
              return std::unexpected(
                  std::format("cudaMemcpy H2D failed: {}", cudaGetErrorString(err)));
            }
          }
        }
      }
      cudaDeviceSynchronize();
      std::println("Perturbed {} ssm_a values on device to single-precision -expf.",
                   perturbed_count);
    }

    if (mode == "mlx_norm_fix") {
      std::println(
          "Applying MLX double-folded norm correction (-1.0f on F32 norm.weight resources)...");
      std::size_t norm_count = 0;
      for (std::size_t s = 0; s < model->runner().stage_weights().size(); ++s) {
        const auto& paged = *model->runner().stage_weights()[s].weights;
        for (std::uint32_t i = 0; i < paged.artifact().resources().size(); ++i) {
          const auto& res = paged.artifact().resources()[i];
          if (res.name.contains("norm") && !res.name.ends_with(".ssm_norm.weight") && res.format &&
              res.format->encoding == llmp::format::Encoding::kF32) {
            std::uint64_t dev_ptr = paged.resource_address(i);
            std::vector<float> buf(res.bytes.value() / sizeof(float));
            auto err = cudaMemcpy(buf.data(), reinterpret_cast<const void*>(dev_ptr),
                                  res.bytes.value(), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
              return std::unexpected(
                  std::format("cudaMemcpy D2H failed: {}", cudaGetErrorString(err)));
            }
            for (float& v : buf) {
              // Recover the source BF16 value (which was already 1 + w in MLX) before +1.0 was
              // added.
              v = static_cast<float>(static_cast<double>(v) - 1.0);
            }
            err = cudaMemcpy(reinterpret_cast<void*>(dev_ptr), buf.data(), res.bytes.value(),
                             cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
              return std::unexpected(
                  std::format("cudaMemcpy H2D failed: {}", cudaGetErrorString(err)));
            }
            norm_count++;
          }
        }
      }
      cudaDeviceSynchronize();
      std::println("Corrected {} F32 norm.weight resources on device.", norm_count);
    }

    // 1. Run 1565-ID Frontier Head (whole prefill pass).
    std::vector<float> frontier_head;
    std::string frontier_sha;
    std::int32_t f_top1 = 0, f_top2 = 0;
    float f_m1 = -1e30f;
    float f_margin = 0.0f, target_logit = 0.0f;
    std::int32_t target_token = (*history_tokens)[29];

    if (!teacher_only) {
      std::println("--- Running 1565-ID Prompt Frontier ---");
      if (auto clr = branch->Clear(); !clr) return std::unexpected(clr.error());
      std::uint32_t reused = 0;
      auto t0 = std::chrono::steady_clock::now();
      auto prep_frontier = branch->PreparePrompt(*frontier_tokens, 0, frontier_head, reused);
      auto t1 = std::chrono::steady_clock::now();
      if (!prep_frontier) {
        return std::unexpected("Frontier PreparePrompt failed: " + prep_frontier.error());
      }
      double frontier_sec = std::chrono::duration<double>(t1 - t0).count();
      std::println("Frontier prefill completed in {:.4f} s, reused: {}, head size: {}",
                   frontier_sec, reused, frontier_head.size());

      // Write frontier head.
      std::filesystem::path frontier_path = std::filesystem::path(out_dir) / "frontier-head.f32";
      {
        std::ofstream f(frontier_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(frontier_head.data()),
                static_cast<std::streamsize>(frontier_head.size() * sizeof(float)));
      }
      frontier_sha = Digest(frontier_head);
      std::println("Frontier head SHA-256: {}", frontier_sha);

      // Frontier top-2 inspection:
      float f_m2 = -1e30f;
      for (std::size_t i = 0; i < frontier_head.size(); ++i) {
        float v = frontier_head[i];
        if (v > f_m1) {
          f_m2 = f_m1;
          f_top2 = f_top1;
          f_m1 = v;
          f_top1 = static_cast<std::int32_t>(i);
        } else if (v > f_m2) {
          f_m2 = v;
          f_top2 = static_cast<std::int32_t>(i);
        }
      }
      f_margin = f_m1 - f_m2;
      target_logit = frontier_head[static_cast<std::size_t>(target_token)];
      std::println(
          "Frontier argmax: {} (second: {}, margin: {:.6f}), target[29]={}: logit={:.6f}, "
          "loss_for_target={:.6f}",
          f_top1, f_top2, f_margin, target_token, target_logit, f_m1 - target_logit);
    }

    // 2. Run 1536-ID Prompt + 32-step Teacher32.
    std::vector<float> teacher_heads;
    std::string teacher_sha;
    std::int32_t r29_top1 = 0, r29_top2 = 0;
    float r29_m1 = -1e30f;
    float r29_margin = 0.0f, r29_target_logit = 0.0f;

    if (!frontier_only) {
      std::println("--- Running 1536-ID + 32-Step Teacher32 ---");
      if (auto clr = branch->Clear(); !clr) return std::unexpected(clr.error());
      teacher_heads.reserve(kTeacherSteps * kVocab);

      std::vector<std::int32_t> current_prompt;
      current_prompt.reserve(prompt_tokens->size() + history_tokens->size());
      current_prompt.insert(current_prompt.end(), prompt_tokens->begin(), prompt_tokens->end());

      std::vector<float> step_head;
      std::uint32_t reused = 0;
      auto t0 = std::chrono::steady_clock::now();
      auto prep_step0 = branch->PreparePrompt(current_prompt, 0, step_head, reused);
      if (!prep_step0) {
        return std::unexpected("Teacher Step 0 PreparePrompt failed: " + prep_step0.error());
      }
      if (step_head.size() != kVocab) {
        return std::unexpected("Step 0 logit width mismatch");
      }
      teacher_heads.insert(teacher_heads.end(), step_head.begin(), step_head.end());

      for (std::size_t step = 0; step < kTeacherSteps - 1; ++step) {
        current_prompt.push_back((*history_tokens)[step]);
        step_head.clear();
        reused = 0;
        auto prep_step = branch->PreparePrompt(current_prompt, 0, step_head, reused);
        if (!prep_step) {
          return std::unexpected(
              std::format("Teacher Step {} failed: {}", step + 1, prep_step.error()));
        }
        if (step_head.size() != kVocab) {
          return std::unexpected(std::format("Step {} logit width mismatch", step + 1));
        }
        teacher_heads.insert(teacher_heads.end(), step_head.begin(), step_head.end());
      }
      auto t1 = std::chrono::steady_clock::now();
      double teacher_sec = std::chrono::duration<double>(t1 - t0).count();
      std::println("Teacher32 completed in {:.4f} s, total heads: {} rows", teacher_sec,
                   teacher_heads.size() / kVocab);

      // Write Teacher32 heads.
      std::filesystem::path teacher_path = std::filesystem::path(out_dir) / "teacher32-heads.f32";
      {
        std::ofstream f(teacher_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(teacher_heads.data()),
                static_cast<std::streamsize>(teacher_heads.size() * sizeof(float)));
      }
      teacher_sha = Digest(teacher_heads);
      std::println("Teacher32 heads SHA-256: {}", teacher_sha);

      // Inspect Row 29 of Teacher32:
      std::span<const float> row29(teacher_heads.data() + 29 * kVocab, kVocab);
      float r29_m2 = -1e30f;
      for (std::size_t i = 0; i < kVocab; ++i) {
        float v = row29[i];
        if (v > r29_m1) {
          r29_m2 = r29_m1;
          r29_top2 = r29_top1;
          r29_m1 = v;
          r29_top1 = static_cast<std::int32_t>(i);
        } else if (v > r29_m2) {
          r29_m2 = v;
          r29_top2 = static_cast<std::int32_t>(i);
        }
      }
      r29_margin = r29_m1 - r29_m2;
      r29_target_logit = row29[static_cast<std::size_t>(target_token)];
      std::println(
          "Teacher32 Row 29: argmax={} (second={}, margin={:.6f}), target[29]={}: logit={:.6f}, "
          "loss_for_target={:.6f}",
          r29_top1, r29_top2, r29_margin, target_token, r29_target_logit,
          r29_m1 - r29_target_logit);
    }

    // Write summary json.
    std::filesystem::path summary_path = std::filesystem::path(out_dir) / "summary.json";
    {
      std::ofstream sf(summary_path);
      sf << "{\n";
      sf << "  \"artifact\": \"" << artifact_id << "\",\n";
      sf << "  \"mode\": \"" << mode << "\",\n";
      sf << "  \"chunk\": " << prefill_chunk << ",\n";
      sf << "  \"frontier_sha256\": \"" << frontier_sha << "\",\n";
      sf << "  \"frontier_argmax\": " << f_top1 << ",\n";
      sf << "  \"frontier_second\": " << f_top2 << ",\n";
      sf << "  \"frontier_top2_margin\": " << f_margin << ",\n";
      sf << "  \"frontier_target_loss\": " << (f_m1 - target_logit) << ",\n";
      sf << "  \"teacher32_sha256\": \"" << teacher_sha << "\",\n";
      sf << "  \"teacher32_row29_argmax\": " << r29_top1 << ",\n";
      sf << "  \"teacher32_row29_second\": " << r29_top2 << ",\n";
      sf << "  \"teacher32_row29_top2_margin\": " << r29_margin << ",\n";
      sf << "  \"teacher32_row29_target_loss\": " << (r29_m1 - r29_target_logit) << "\n";
      sf << "}\n";
    }

    return life->server->EndRequestBranches(*model);
  }();

  if (!run) {
    std::println(stderr, "Quality diagnostic failed: {}", run.error());
  }

  const auto retired = life->server->TearDown();
  if (!retired) {
    std::println(stderr, "Retirement failed: {}", retired.error());
    (void)life.release();
    return 1;
  }

  return run ? 0 : 1;
}
