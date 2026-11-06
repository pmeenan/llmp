// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Teacher-forced draft scores of llama.cpp's DFlash2 drafter (`--spec-type
// draft-dflash` with a DFlash2 GGUF: dflash.cpp's conv blocks and
// build_dflash2_selector), for docs/experiments/m35-qwen38-27b-dflash2's
// D-gate and the golden generator (tools/reference/qwen38_dflash2_golden.sh).
// Built against the pinned release's own headers (dflash.sh compile) and run
// inside the pinned image.
//
//   dflash_logits --model TARGET.gguf --dflash DRAFT.gguf --top-k K
//                 --out ROWS.jsonl --walk WALK.jsonl
//                 [--n-batch N] [--flash-attn auto|on|off] [--block B]
//                 [--cache-type default|f16|f32]
//                 [--first A] [--last Z] -- DOC.i32
//
// N is the target's batch (and ubatch); the drafter's context keeps the
// server's defaults (2,048-row batches, 512-row ubatches), so a block is
// always one ubatch.
//
// It drives the two contexts as common/speculative.cpp's
// common_speculative_impl_draft_dflash does: the target decodes the IDs in
// N-row batches with the drafter's target layers' inputs extracted
// (llama_set_embeddings_layer_inp, the layers dflash.target_layers names);
// the drafter's context (ctx_other the target's, non-causal, unmasked nextn
// embeddings: the DFlash2 lattice) is fed those features as process() feeds
// them (an embd batch, the row's position in every M-RoPE slot), and for each
// anchor position p in [A, Z] decodes one noise block as draft() does:
// [ids[p], mask * (B - 1)] at positions p .. p + B - 1. Before anchor p's
// block the drafter's cache holds the injected features of positions
// 0 .. p - 1 exactly (the features of p and later are injected after its
// block, whose cells are then removed with llama_memory_seq_rm): the
// context a verify leaves for the bonus token at p. B defaults to the GGUF's
// dflash.block_size (draft()'s block with n_max = block_size - 1).
//
// ROWS.jsonl holds, for every block row i in 1 .. B - 1 with p + i < n, the
// float64 log-softmax over the whole vocabulary of the drafter's logits of
// that row (the trunk's draft logits: the target's head over the drafter's
// final norm, the values build_dflash2_selector reads), scoring ids[p + i]:
// one llmp-logits/1 row with document i - 1 (the depth less one) and
// position p + i. WALK.jsonl holds each anchor's selector walk exactly as
// draft() reads the lattice (predecessor 0 first, then each row's argmax,
// std::max_element's first maximum): the walk's tokens, and per row the
// candidates and the realized scores of the chosen predecessor. The last
// line of stdout is the effective settings as JSON.

#include <algorithm>
#include <array>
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

// The release's staging API (src/llama-ext.h at the pin, C++ linkage),
// which common/speculative.cpp's DFlash driver calls; exported by its
// libllama.so.
LLAMA_API void llama_set_embeddings_nextn(struct llama_context* ctx, bool value, bool masked);
LLAMA_API float* llama_get_embeddings_nextn(struct llama_context* ctx);
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context* ctx, uint32_t lid, bool value);
LLAMA_API float* llama_get_embeddings_layer_inp(struct llama_context* ctx, uint32_t lid);
LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model* model);
LLAMA_API const int32_t* llama_model_target_layer_ids(const struct llama_model* model);
LLAMA_API uint32_t llama_model_target_layer_ids_n(const struct llama_model* model);

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "dflash_logits: %s\n", what.c_str());
  std::exit(2);
}

std::vector<llama_token> ReadIds(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (bytes.size() % 4 != 0 || bytes.size() < 12) Die(path + ": not three or more int32 IDs");
  std::vector<llama_token> ids(bytes.size() / 4);
  std::memcpy(ids.data(), bytes.data(), bytes.size());
  return ids;
}

int MetaInt(const llama_model* model, const char* key) {
  char buf[64] = {};
  if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) < 0) Die(std::string("no ") + key);
  return std::atoi(buf);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, dflash_path, out_path, walk_path, flash = "auto", cache = "default";
  int top_k = 20, n_batch = 512, block = 0;
  long first = 1, last = -1;
  std::vector<std::string> docs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--dflash")
      dflash_path = value();
    else if (a == "--out")
      out_path = value();
    else if (a == "--walk")
      walk_path = value();
    else if (a == "--top-k")
      top_k = std::stoi(value());
    else if (a == "--n-batch")
      n_batch = std::stoi(value());
    else if (a == "--flash-attn")
      flash = value();
    else if (a == "--cache-type")
      cache = value();
    else if (a == "--block")
      block = std::stoi(value());
    else if (a == "--first")
      first = std::stol(value());
    else if (a == "--last")
      last = std::stol(value());
    else if (a == "--") {
      for (++i; i < argc; ++i) docs.emplace_back(argv[i]);
    } else {
      Die("unknown argument " + a);
    }
  }
  if (model_path.empty() || dflash_path.empty() || out_path.empty() || walk_path.empty() ||
      docs.size() != 1 || top_k < 1 || n_batch < 1 || first < 1 ||
      (cache != "default" && cache != "f16" && cache != "f32"))
    Die("usage");
  const std::vector<llama_token> ids = ReadIds(docs.front());
  const long n = static_cast<long>(ids.size());
  if (last < 0) last = n - 2;
  if (last > n - 2 || first > last) Die("anchors outside the IDs");

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* target = llama_model_load_from_file(model_path.c_str(), mp);
  if (target == nullptr) Die("cannot load " + model_path);
  llama_model* drafter = llama_model_load_from_file(dflash_path.c_str(), mp);
  if (drafter == nullptr) Die("cannot load " + dflash_path);
  const int top = llama_model_dflash_selector_top_k(drafter);
  if (top <= 0) Die("the drafter has no DFlash2 selector");
  const int trained_block = MetaInt(drafter, "dflash.block_size");
  if (block == 0) block = trained_block;
  if (block < 2 || block > trained_block) Die("a block outside 2 .. dflash.block_size");
  const llama_vocab* vocab = llama_model_get_vocab(drafter);
  const llama_token mask = llama_vocab_mask(vocab);
  if (mask < 0) Die("the drafter's vocabulary has no mask token");
  const int n_vocab = llama_vocab_n_tokens(vocab);
  const int n_embd_tgt = llama_model_n_embd(target);
  const int n_embd_dft = llama_model_n_embd(drafter);
  const int32_t* layers = llama_model_target_layer_ids(drafter);
  const uint32_t n_layers = llama_model_target_layer_ids_n(drafter);
  if (layers == nullptr || n_layers == 0) Die("the drafter names no target layers");
  const std::size_t n_enc =
      static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(n_embd_tgt);

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(n + block);
  cp.n_batch = static_cast<uint32_t>(n_batch);
  cp.n_ubatch = static_cast<uint32_t>(n_batch);
  cp.n_seq_max = 1;
  cp.flash_attn_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  cp.no_perf = true;
  // The K/V cache type of both contexts (the drafter's dc copies cp):
  // default is llama.cpp's own (F16); f32 a higher-precision truth.
  if (cache != "default") {
    cp.type_k = cache == "f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.type_v = cp.type_k;
  }
  llama_context* ctx_tgt = llama_init_from_model(target, cp);
  if (ctx_tgt == nullptr) Die("cannot create the target's context");
  // common_speculative_init_result's draft context: the server's batch
  // defaults (a block is one ubatch whatever the target's batches are).
  llama_context_params dc = cp;
  dc.n_ctx = llama_n_ctx(ctx_tgt);
  dc.n_batch = 2048;
  dc.n_ubatch = 512;
  dc.n_rs_seq = 0;
  dc.ctx_other = ctx_tgt;
  llama_context* ctx_dft = llama_init_from_model(drafter, dc);
  if (ctx_dft == nullptr) Die("cannot create the drafter's context");
  for (uint32_t k = 0; k < n_layers; ++k)
    llama_set_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(layers[k]), true);
  llama_set_embeddings_nextn(ctx_dft, true, /*masked=*/false);
  llama_set_causal_attn(ctx_dft, false);

  // The target's features of every position (the inputs of its target layers).
  std::vector<float> features(static_cast<std::size_t>(n) * n_enc);
  {
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (long start = 0; start < n; start += n_batch) {
      const long count = std::min<long>(n - start, n_batch);
      batch.n_tokens = static_cast<int32_t>(count);
      for (long j = 0; j < count; ++j) {
        batch.token[j] = ids[static_cast<std::size_t>(start + j)];
        batch.pos[j] = static_cast<llama_pos>(start + j);
        batch.n_seq_id[j] = 1;
        batch.seq_id[j][0] = 0;
        batch.logits[j] = j + 1 == count ? 1 : 0;
      }
      if (llama_decode(ctx_tgt, batch) != 0) Die("the target's llama_decode failed");
      for (uint32_t k = 0; k < n_layers; ++k) {
        const float* layer =
            llama_get_embeddings_layer_inp(ctx_tgt, static_cast<uint32_t>(layers[k]));
        if (layer == nullptr) Die("a target layer's input was not extracted");
        for (long j = 0; j < count; ++j) {
          std::memcpy(features.data() + (static_cast<std::size_t>(start + j) * n_enc) +
                          (k * static_cast<std::size_t>(n_embd_tgt)),
                      layer + (static_cast<std::size_t>(j) * static_cast<std::size_t>(n_embd_tgt)),
                      static_cast<std::size_t>(n_embd_tgt) * sizeof(float));
        }
      }
    }
    llama_batch_free(batch);
  }

  std::FILE* out = std::fopen(out_path.c_str(), "w");
  std::FILE* walk = std::fopen(walk_path.c_str(), "w");
  if (out == nullptr || walk == nullptr) Die("cannot write the outputs");
  llama_batch_ext* inject = llama_batch_ext_init(ctx_dft);
  llama_batch_ext* noise = llama_batch_ext_init(ctx_dft);
  if (inject == nullptr || noise == nullptr) Die("cannot make the drafter's batches");
  const int n_ubatch = static_cast<int>(llama_n_ubatch(ctx_dft));
  llama_memory_t mem = llama_get_memory(ctx_dft);
  std::vector<double> row(static_cast<std::size_t>(n_vocab));
  std::vector<int> order(static_cast<std::size_t>(n_vocab));
  const int k = std::min(top_k, n_vocab);
  long injected = 0;  // positions 0 .. injected - 1 are in the drafter's cache
  const auto inject_through = [&](long end) {
    while (injected < end) {
      const long count = std::min<long>(end - injected, n_ubatch);
      llama_batch_ext_clear(inject);
      for (long j = 0; j < count; ++j) {
        const long q = injected + j;
        const int32_t idx = llama_batch_ext_add_embd(
            inject, 0,
            llama_embd{features.data() + (static_cast<std::size_t>(q) * n_enc), 1, n_enc});
        if (idx < 0) Die("the drafter's batch refused a feature row");
        const std::array<llama_pos, 4> pos{static_cast<llama_pos>(q), static_cast<llama_pos>(q),
                                           static_cast<llama_pos>(q), 0};
        if (!llama_batch_ext_set_pos(inject, idx, pos.data())) Die("cannot set a position");
      }
      if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, inject) != 0)
        Die("the drafter's injection failed");
      injected += count;
    }
  };

  for (long p = first; p <= last; ++p) {
    inject_through(p);
    llama_batch_ext_clear(noise);
    for (int i = 0; i < block; ++i) {
      const int32_t idx =
          llama_batch_ext_add_token(noise, 0, i == 0 ? ids[static_cast<std::size_t>(p)] : mask);
      if (idx < 0) Die("the drafter's batch refused a token");
      const llama_pos q = static_cast<llama_pos>(p + i);
      const std::array<llama_pos, 4> pos{q, q, q, 0};
      if (!llama_batch_ext_set_pos(noise, idx, pos.data())) Die("cannot set a position");
      if (!llama_batch_ext_set_output_logits(noise, idx, true)) Die("cannot request logits");
    }
    if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, noise) != 0)
      Die("the drafter's block failed");
    for (int i = 1; i < block; ++i) {
      const long pos = p + i;
      if (pos >= n) break;
      const float* logits = llama_get_logits_ith(ctx_dft, i);
      if (logits == nullptr) Die("no logits of a block row");
      double best = -INFINITY;
      for (int v = 0; v < n_vocab; ++v) {
        row[static_cast<std::size_t>(v)] = logits[v];
        best = std::max(best, row[static_cast<std::size_t>(v)]);
      }
      double total = 0.0;
      for (int v = 0; v < n_vocab; ++v) total += std::exp(row[static_cast<std::size_t>(v)] - best);
      const double shift = best + std::log(total);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
        return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)] ||
               (row[static_cast<std::size_t>(a)] == row[static_cast<std::size_t>(b)] && a < b);
      });
      const int tok = ids[static_cast<std::size_t>(pos)];
      if (tok < 0 || tok >= n_vocab) Die("a token ID outside the vocabulary");
      std::fprintf(
          out, "{\"document\":%d,\"position\":%ld,\"target\":%d,\"target_logprob\":%.17g,\"top\":[",
          i - 1, pos, tok, row[static_cast<std::size_t>(tok)] - shift);
      for (int t = 0; t < k; ++t) {
        std::fprintf(out, "%s[%d,%.17g]", t ? "," : "", order[static_cast<std::size_t>(t)],
                     row[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] - shift);
      }
      std::fprintf(out, "]}\n");
    }
    // draft()'s walk of the lattice (llama_get_embeddings_nextn: one n_embd
    // row a block row; row i: top candidates as floats, then top x top
    // scores, predecessor-major).
    const float* lattice = llama_get_embeddings_nextn(ctx_dft);
    if (lattice == nullptr) Die("the DFlash2 selector produced no lattice");
    std::fprintf(walk, "{\"anchor\":%ld,\"rows\":[", p);
    int predecessor = 0;
    for (int i = 1; i < block; ++i) {
      const float* r =
          lattice + (static_cast<std::size_t>(i) * static_cast<std::size_t>(n_embd_dft));
      const float* scores = r + top + (static_cast<std::size_t>(predecessor) * top);
      predecessor = static_cast<int>(std::distance(scores, std::max_element(scores, scores + top)));
      std::fprintf(walk, "%s{\"token\":%d,\"choice\":%d,\"candidates\":[", i > 1 ? "," : "",
                   static_cast<int>(r[predecessor]), predecessor);
      for (int c = 0; c < top; ++c)
        std::fprintf(walk, "%s%d", c ? "," : "", static_cast<int>(r[c]));
      std::fprintf(walk, "],\"scores\":[");
      for (int c = 0; c < top; ++c) std::fprintf(walk, "%s%.9g", c ? "," : "", scores[c]);
      std::fprintf(walk, "]}");
    }
    std::fprintf(walk, "]}\n");
    if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(p), -1))
      Die("cannot remove the block's cells");
  }
  std::fclose(out);
  std::fclose(walk);
  llama_batch_ext_free(inject);
  llama_batch_ext_free(noise);
  std::printf(
      "{\"n_ctx\":%u,\"n_batch\":%d,\"n_ubatch\":%d,\"draft_n_ubatch\":%u,\"flash_attn\":\"%s\","
      "\"block\":%d,"
      "\"first\":%ld,\"last\":%ld,\"n_gpu_layers\":-1,\"type_k\":\"%s\","
      "\"type_v\":\"%s\",\"n_vocab\":%d,\"selector_top_k\":%d,\"mask_token\":%d,"
      "\"drafter\":\"draft-dflash\",\"log_softmax\":\"float64\"}\n",
      llama_n_ctx(ctx_tgt), n_batch, n_batch, llama_n_ubatch(ctx_dft), flash.c_str(), block, first,
      last, cache.c_str(), cache.c_str(), n_vocab, top, mask);
  llama_free(ctx_dft);
  llama_free(ctx_tgt);
  llama_model_free(drafter);
  llama_model_free(target);
  return 0;
}
