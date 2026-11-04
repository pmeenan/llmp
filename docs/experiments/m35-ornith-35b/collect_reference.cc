// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// External llama.cpp reference for the Ornith-1.5-35B Q-gate (README.md). Built
// against the pinned v0.6.0 image's headers and libraries (run.sh compile) and
// run inside that image. Never linked into llmpalooza.
//
//   collect_reference prepare MODEL CORPUS OUT_IDS COUNT
//       Tokenizes the corpus with the GGUF's own tokenizer (no special
//       tokens, no BOS: the GGUF sets add_bos_token=false) and writes the
//       first COUNT IDs as little-endian int32.
//   collect_reference score MODEL IDS OUT_DIR FIRST CHUNK TOPK
//       Teacher-forces every ID in chunks of CHUNK rows (one sequence,
//       F16 K/V, flash attention, the normal ring policies) and, for every
//       scored position p in [FIRST, count), reads the full-vocabulary row
//       p - 1 and writes one JSON line: the target's natural-log NLL from a
//       double log-sum-exp over all logits, and the TOPK highest log
//       probabilities (lowest ID first on ties).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "llama.h"

namespace {
void Require(bool good, const char* text) {
  if (!good) throw std::runtime_error(text);
}

std::unique_ptr<llama_model, decltype(&llama_model_free)> Load(const char* path, bool vocab) {
  auto mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  mp.vocab_only = vocab;
  mp.load_mtp = false;
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
      llama_model_load_from_file(path, mp), llama_model_free);
  Require(bool(model), "model load failed");
  return model;
}

int Prepare(char** argv) {
  auto model = Load(argv[2], true);
  const auto* vocab = llama_model_get_vocab(model.get());
  const auto length = std::filesystem::file_size(argv[3]);
  Require(length <= (8u << 20), "corpus exceeds bounded input");
  std::string text(length, '\0');
  std::ifstream file(argv[3], std::ios::binary);
  file.read(text.data(), static_cast<std::streamsize>(length));
  Require(bool(file), "reading corpus failed");
  const int count = std::stoi(argv[5]);
  const int needed = -llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                     false, false);
  Require(needed >= count && count >= 2, "corpus shorter than the requested IDs");
  std::vector<llama_token> ids(static_cast<std::size_t>(needed));
  Require(llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), ids.data(), needed,
                         false, false) == needed,
          "tokenization failed");
  const int vocabulary = llama_vocab_n_tokens(vocab);
  for (int i = 0; i < count; ++i) Require(ids[i] >= 0 && ids[i] < vocabulary, "ID out of range");
  std::ofstream out(argv[4], std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(count) * 4);
  Require(bool(out), "writing IDs failed");
  std::cout << "PREPARE corpus_bytes=" << length << " corpus_tokens=" << needed
            << " written=" << count << " vocabulary=" << vocabulary << " first=" << ids[0]
            << '\n';
  return 0;
}

int Score(char** argv) {
  const std::filesystem::path out(argv[4]);
  const int first = std::stoi(argv[5]);
  const int chunk = std::stoi(argv[6]);
  const int topk = std::stoi(argv[7]);
  Require(chunk >= 1 && chunk <= 4096 && topk >= 1 && topk <= 64, "chunk/topk out of bounds");
  const auto bytes = std::filesystem::file_size(argv[3]);
  Require(bytes % 4 == 0 && bytes >= 8 && bytes <= (1u << 22), "bad ID file");
  const int count = static_cast<int>(bytes / 4);
  Require(first >= 1 && first < count, "first scored position out of range");
  std::vector<llama_token> ids(static_cast<std::size_t>(count));
  std::ifstream file(argv[3], std::ios::binary);
  file.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(bytes));
  Require(bool(file), "reading IDs failed");
  Require(std::filesystem::create_directory(out), "output directory must be new");

  llama_backend_init();
  auto model = Load(argv[2], false);
  const auto* vocab = llama_model_get_vocab(model.get());
  const int vocabulary = llama_vocab_n_tokens(vocab);
  for (auto id : ids) Require(id >= 0 && id < vocabulary, "ID out of range");
  auto cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(count + 256);
  cp.n_batch = static_cast<uint32_t>(chunk);
  cp.n_ubatch = static_cast<uint32_t>(chunk);
  cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.type_k = GGML_TYPE_F16;
  cp.type_v = GGML_TYPE_F16;
  cp.swa_full = false;
  cp.kv_unified = false;
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp),
                                                            llama_free);
  Require(bool(ctx), "context creation failed");
  std::cout << "PROFILE ids=" << count << " first=" << first << " context=" << cp.n_ctx
            << " batch=" << chunk << " vocabulary=" << vocabulary << " fa=1 kv=f16\n";

  std::ofstream lines(out / "scores.jsonl");
  llama_batch batch = llama_batch_init(chunk, 0, 1);
  std::vector<double> lp(static_cast<std::size_t>(vocabulary));
  std::vector<int> order(static_cast<std::size_t>(vocabulary));
  const auto started = std::chrono::steady_clock::now();
  for (int begin = 0; begin < count - 1; begin += chunk) {
    // Rows begin .. end-1; the last ID needs no row of its own.
    const int end = std::min(begin + chunk, count - 1);
    batch.n_tokens = end - begin;
    for (int i = 0; i < batch.n_tokens; ++i) {
      const int row = begin + i;
      batch.token[i] = ids[row];
      batch.pos[i] = row;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = row + 1 >= first;
    }
    Require(llama_decode(ctx.get(), batch) == 0, "decode failed");
    for (int i = 0; i < batch.n_tokens; ++i) {
      const int row = begin + i;
      if (row + 1 < first) continue;
      const float* logits = llama_get_logits_ith(ctx.get(), i);
      Require(logits != nullptr, "missing logits row");
      double most = -INFINITY;
      for (int v = 0; v < vocabulary; ++v) {
        Require(std::isfinite(logits[v]), "non-finite logit");
        most = std::max(most, static_cast<double>(logits[v]));
      }
      double sum = 0;
      for (int v = 0; v < vocabulary; ++v) sum += std::exp(static_cast<double>(logits[v]) - most);
      const double lse = most + std::log(sum);
      for (int v = 0; v < vocabulary; ++v) lp[v] = static_cast<double>(logits[v]) - lse;
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                        [&](int a, int b) { return lp[a] > lp[b] || (lp[a] == lp[b] && a < b); });
      const int target = ids[row + 1];
      char buffer[64];
      lines << "{\"document\":0,\"position\":" << row + 1 << ",\"target\":" << target;
      std::snprintf(buffer, sizeof buffer, "%.17g", -lp[target]);
      lines << ",\"nll\":" << buffer << ",\"top\":[";
      for (int k = 0; k < topk; ++k) {
        std::snprintf(buffer, sizeof buffer, "%.17g", lp[order[k]]);
        lines << (k ? "," : "") << '[' << order[k] << ',' << buffer << ']';
      }
      lines << "]}\n";
    }
  }
  lines.flush();
  Require(bool(lines), "writing scores failed");
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::cout << "SCORED positions=" << count - first << " seconds=" << seconds << '\n';
  llama_batch_free(batch);
  ctx.reset();
  model.reset();
  llama_backend_free();
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 6 && std::string(argv[1]) == "prepare") return Prepare(argv);
    if (argc == 8 && std::string(argv[1]) == "score") return Score(argv);
    std::cerr << "usage: collect_reference prepare MODEL CORPUS OUT_IDS COUNT\n"
                 "       collect_reference score MODEL IDS OUT_DIR FIRST CHUNK TOPK\n";
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
