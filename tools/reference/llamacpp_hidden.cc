// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Per-token final-norm hidden states from llama.cpp, over exact token IDs (no
// tokenizer): its graph's `result_norm` tensor (the output norm's rows, the
// tensor `llama-embedding --pooling none` returns for an ordinary decoder),
// captured through the context's eval callback with an output at every
// position. The Clef GGUFs are arch `clef`, whose embeddings API returns
// the decision head's pooled output (n_embd_out 1), not the backbone's rows,
// so the API alone cannot give them. Built with the pinned SDK against the
// release's own llama.h and libraries (tools/reference/qwen35_hidden_golden.sh
// compile) and run inside the pinned llama.cpp image.
//
//   llamacpp_hidden --model GGUF --out-dir DIR [--n-ubatch N] [--n-batch N]
//                   [--flash-attn auto|on|off] -- DOC.i32...
//
// Each DOC.i32 holds one document's token IDs (little-endian int32). Each
// document is decoded from an empty memory with an output at every
// position; DIR/docN.f32 receives its rows, n_embd little-endian float32
// values a position, in position order. The last line of stdout is the
// effective settings as JSON.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "llamacpp_hidden: %s\n", what.c_str());
  std::exit(2);
}

std::vector<llama_token> ReadIds(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (bytes.size() % 4 != 0 || bytes.empty()) Die(path + ": not int32 IDs");
  std::vector<llama_token> ids(bytes.size() / 4);
  std::memcpy(ids.data(), bytes.data(), bytes.size());
  return ids;
}

// The captured `result_norm` rows of the current decode.
struct Capture {
  std::vector<float> rows;
  std::int64_t ne0 = 0, ne1 = 0;
  int seen = 0;
};

bool Eval(ggml_tensor* t, bool ask, void* user) {
  if (std::strcmp(ggml_get_name(t), "result_norm") != 0) return !ask ? true : false;
  if (ask) return true;
  auto& c = *static_cast<Capture*>(user);
  if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) Die("result_norm is not contiguous F32");
  c.ne0 = t->ne[0];
  c.ne1 = t->ne[1];
  c.rows.resize(static_cast<std::size_t>(ggml_nelements(t)));
  ggml_backend_tensor_get(t, c.rows.data(), 0, ggml_nbytes(t));
  ++c.seen;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, out_dir, flash = "auto";
  int n_ubatch = 512, n_batch = 2048;
  std::vector<std::string> docs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--out-dir")
      out_dir = value();
    else if (a == "--n-ubatch")
      n_ubatch = std::stoi(value());
    else if (a == "--n-batch")
      n_batch = std::stoi(value());
    else if (a == "--flash-attn")
      flash = value();
    else if (a == "--") {
      for (++i; i < argc; ++i) docs.emplace_back(argv[i]);
    } else {
      Die("unknown argument " + a);
    }
  }
  if (model_path.empty() || out_dir.empty() || docs.empty()) Die("usage");
  std::vector<std::vector<llama_token>> documents;
  std::size_t longest = 0;
  for (const auto& d : docs) {
    documents.push_back(ReadIds(d));
    longest = std::max(longest, documents.back().size());
  }
  // One ubatch a document: one result_norm holds every position.
  n_batch = std::max<int>(n_batch, static_cast<int>(longest));
  n_ubatch = std::max<int>(n_ubatch, static_cast<int>(longest));

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const int n_embd = llama_model_n_embd(model);

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(longest);
  cp.n_batch = static_cast<uint32_t>(n_batch);
  cp.n_ubatch = static_cast<uint32_t>(n_ubatch);
  cp.n_seq_max = 1;
  Capture capture;
  cp.cb_eval = Eval;
  cp.cb_eval_user_data = &capture;
  cp.flash_attn_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");

  llama_batch batch = llama_batch_init(n_batch, 0, 1);
  for (std::size_t d = 0; d < documents.size(); ++d) {
    const auto& ids = documents[d];
    llama_memory_clear(llama_get_memory(ctx), true);
    batch.n_tokens = static_cast<int32_t>(ids.size());
    for (std::size_t j = 0; j < ids.size(); ++j) {
      batch.token[j] = ids[j];
      batch.pos[j] = static_cast<llama_pos>(j);
      batch.n_seq_id[j] = 1;
      batch.seq_id[j][0] = 0;
      batch.logits[j] = 1;
    }
    capture = {};
    if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
    if (capture.seen != 1 || capture.ne0 != n_embd ||
        capture.ne1 != static_cast<std::int64_t>(ids.size()))
      Die("result_norm was not captured once with every position");
    const std::string path = out_dir + "/doc" + std::to_string(d) + ".f32";
    std::FILE* out = std::fopen(path.c_str(), "wb");
    if (out == nullptr) Die("cannot write " + path);
    if (std::fwrite(capture.rows.data(), sizeof(float), capture.rows.size(), out) !=
        capture.rows.size())
      Die("short write");
    std::fclose(out);
  }
  llama_batch_free(batch);
  std::printf(
      "{\"n_ctx\":%u,\"n_batch\":%d,\"n_ubatch\":%d,\"flash_attn\":\"%s\","
      "\"tensor\":\"result_norm\",\"outputs\":\"every position\",\"n_gpu_layers\":-1,"
      "\"n_embd\":%d}\n",
      llama_n_ctx(ctx), n_batch, n_ubatch, flash.c_str(), n_embd);
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}
