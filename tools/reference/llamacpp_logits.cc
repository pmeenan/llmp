// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Teacher-forced full-vocabulary scores from llama.cpp, for logits.py's
// `llamacpp` driver. Built into llmp-llamacpp-reference against the pinned
// release's own llama.h (tools/reference/images/llamacpp/Dockerfile) and run
// only through logits.py, which writes the llmp-logits/1 dump.
//
//   llamacpp_logits --model GGUF --top-k K --out ROWS.jsonl
//                   [--n-ubatch N] [--n-batch N] [--flash-attn auto|on|off]
//                   [--swa-full 0|1] [--kv-unified 0|1]
//                   [--cache-type default|f16|q8_0|q4_0]
//                   [--cache-type-k f16|q8_0|q4_0] [--cache-type-v f16|q8_0|q4_0] -- DOC.i32...
//
// --cache-type sets the K and V cache type of the context (type_k = type_v);
// "default" leaves llama.cpp's own (F16); --cache-type-k and --cache-type-v
// set one of them (after --cache-type). A quantized V cache needs flash
// attention on (KVQ4's same-format reference, docs/experiments/m35-kvq4/).
//
// Each DOC.i32 holds one document's token IDs (little-endian int32). Each
// document is decoded from an empty memory with logits at every position;
// position p's row scores ids[p] under a float64 log-softmax over the whole
// vocabulary of the logits after ids[:p]. The last line of stdout is the
// effective settings as JSON.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "llama.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "llamacpp_logits: %s\n", what.c_str());
  std::exit(2);
}

std::vector<llama_token> ReadIds(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (bytes.size() % 4 != 0 || bytes.size() < 8) Die(path + ": not two or more int32 IDs");
  std::vector<llama_token> ids(bytes.size() / 4);
  std::memcpy(ids.data(), bytes.data(), bytes.size());
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, out_path, flash = "auto", cache = "default", cache_k, cache_v;
  int top_k = 20, n_ubatch = 512, n_batch = 2048, swa_full = 0, kv_unified = 0;
  std::vector<std::string> docs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--out")
      out_path = value();
    else if (a == "--top-k")
      top_k = std::stoi(value());
    else if (a == "--n-ubatch")
      n_ubatch = std::stoi(value());
    else if (a == "--n-batch")
      n_batch = std::stoi(value());
    else if (a == "--flash-attn")
      flash = value();
    else if (a == "--cache-type")
      cache = value();
    else if (a == "--cache-type-k")
      cache_k = value();
    else if (a == "--cache-type-v")
      cache_v = value();
    else if (a == "--swa-full")
      swa_full = std::stoi(value());
    else if (a == "--kv-unified")
      kv_unified = std::stoi(value());
    else if (a == "--") {
      for (++i; i < argc; ++i) docs.emplace_back(argv[i]);
    } else {
      Die("unknown argument " + a);
    }
  }
  if (model_path.empty() || out_path.empty() || docs.empty() || top_k < 1) Die("usage");
  if (cache != "default" && cache != "f16" && cache != "q8_0" && cache != "q4_0")
    Die("--cache-type is default, f16, q8_0 or q4_0");
  for (const auto* one : {&cache_k, &cache_v})
    if (!one->empty() && *one != "f16" && *one != "q8_0" && *one != "q4_0")
      Die("--cache-type-k and --cache-type-v are f16, q8_0 or q4_0");

  std::vector<std::vector<llama_token>> documents;
  std::size_t longest = 0;
  for (const auto& d : docs) {
    documents.push_back(ReadIds(d));
    longest = std::max(longest, documents.back().size());
  }

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(longest);
  cp.n_batch = static_cast<uint32_t>(n_batch);
  cp.n_ubatch = static_cast<uint32_t>(n_ubatch);
  cp.n_seq_max = 1;
  cp.flash_attn_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  const auto cache_type = [](const std::string& name) {
    return name == "q4_0" ? GGML_TYPE_Q4_0 : name == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
  };
  if (cache != "default") {
    cp.type_k = cache_type(cache);
    cp.type_v = cp.type_k;
  }
  if (!cache_k.empty()) cp.type_k = cache_type(cache_k);
  if (!cache_v.empty()) cp.type_v = cache_type(cache_v);
  const std::string type_k = cache_k.empty() ? cache : cache_k;
  const std::string type_v = cache_v.empty() ? cache : cache_v;
  cp.swa_full = swa_full != 0;
  cp.kv_unified = kv_unified != 0;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");

  std::FILE* out = std::fopen(out_path.c_str(), "w");
  if (out == nullptr) Die("cannot write " + out_path);
  llama_batch batch = llama_batch_init(n_batch, 0, 1);
  std::vector<double> row(static_cast<std::size_t>(n_vocab));
  std::vector<int> order(static_cast<std::size_t>(n_vocab));
  const int k = std::min(top_k, n_vocab);

  for (std::size_t d = 0; d < documents.size(); ++d) {
    const auto& ids = documents[d];
    llama_memory_clear(llama_get_memory(ctx), true);
    for (std::size_t start = 0; start < ids.size(); start += static_cast<std::size_t>(n_batch)) {
      const std::size_t count = std::min(ids.size() - start, static_cast<std::size_t>(n_batch));
      batch.n_tokens = static_cast<int32_t>(count);
      for (std::size_t j = 0; j < count; ++j) {
        batch.token[j] = ids[start + j];
        batch.pos[j] = static_cast<llama_pos>(start + j);
        batch.n_seq_id[j] = 1;
        batch.seq_id[j][0] = 0;
        batch.logits[j] = 1;
      }
      if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
      for (std::size_t j = 0; j < count; ++j) {
        const std::size_t p = start + j + 1;  // the position these logits score
        if (p >= ids.size()) break;
        const float* logits = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
        if (logits == nullptr) Die("no logits");
        double top = -INFINITY;
        for (int v = 0; v < n_vocab; ++v) {
          row[static_cast<std::size_t>(v)] = logits[v];
          top = std::max(top, row[static_cast<std::size_t>(v)]);
        }
        double total = 0.0;
        for (int v = 0; v < n_vocab; ++v) total += std::exp(row[static_cast<std::size_t>(v)] - top);
        const double shift = top + std::log(total);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
          return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)] ||
                 (row[static_cast<std::size_t>(a)] == row[static_cast<std::size_t>(b)] && a < b);
        });
        const int target = ids[p];
        if (target < 0 || target >= n_vocab) Die("a token ID outside the vocabulary");
        std::fprintf(
            out,
            "{\"document\":%zu,\"position\":%zu,\"target\":%d,\"target_logprob\":%.17g,\"top\":[",
            d, p, target, row[static_cast<std::size_t>(target)] - shift);
        for (int t = 0; t < k; ++t) {
          std::fprintf(out, "%s[%d,%.17g]", t ? "," : "", order[static_cast<std::size_t>(t)],
                       row[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] - shift);
        }
        std::fprintf(out, "]}\n");
      }
    }
  }
  std::fclose(out);
  llama_batch_free(batch);
  std::printf(
      "{\"n_ctx\":%u,\"n_batch\":%u,\"n_ubatch\":%u,\"flash_attn\":\"%s\",\"swa_full\":%s,"
      "\"kv_unified\":%s,\"n_gpu_layers\":-1,\"type_k\":\"%s\",\"type_v\":\"%s\","
      "\"n_vocab\":%d,\"log_softmax\":\"float64\"}\n",
      llama_n_ctx(ctx), cp.n_batch, cp.n_ubatch, flash.c_str(), swa_full ? "true" : "false",
      kv_unified ? "true" : "false", type_k.c_str(), type_v.c_str(), n_vocab);
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}
