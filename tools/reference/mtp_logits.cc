// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Teacher-forced full-vocabulary scores of llama.cpp's Qwen3.5/3.6 MTP
// drafter (`--spec-type draft-mtp`), for tools/reference/logits.py's
// `llamacpp` driver (it runs this binary as its dumper; this source sits
// beside the binary for the dump's driver_sha256). Built against the pinned
// release's own headers (run.sh compile) and run inside the pinned image.
//
//   mtp_logits --model TARGET.gguf --top-k K --out ROWS.jsonl --mtp MTP.gguf
//              [--n-batch N] [--flash-attn auto|on|off] [--skip-first 0|1]
//              -- DOC.i32...
//
// It drives the two contexts as common/speculative.cpp's
// common_speculative_impl_draft_mtp::process() does on a prompt, every row
// an output: the target decodes N-row batches with its unmasked nextn
// embeddings (the final norm's output of every row); the drafter's context
// (LLAMA_CONTEXT_TYPE_MTP, ctx_other the target's) then decodes the same
// rows, row q holding token ids[q] at position q and the target's embedding
// of row q - 1 (row 0 of a batch: the last row of the batch before, or
// zeros for the document's first row, the driver's initial pending_h). The
// drafter's logits of row q score ids[q + 1]: the dump's position q + 1,
// for q >= 1 (position 1, from the zero embedding, is not written; with
// --skip-first 1 row 0 is not decoded at all, which llmpalooza's catch-up
// does: its first drafter row is position 1). Each document starts from
// empty memories in both contexts. Position p's row scores ids[p] under a
// float64 log-softmax of the drafter's logits over the whole vocabulary.
// The last line of stdout is the effective settings as JSON.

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

// The release's staging API (src/llama-ext.h at the pin, C++ linkage), which
// common/speculative.cpp's MTP driver calls; exported by its libllama.so.
LLAMA_API void llama_set_embeddings_nextn(struct llama_context* ctx, bool value, bool masked);
LLAMA_API float* llama_get_embeddings_nextn_ith(struct llama_context* ctx, int32_t i);

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "mtp_logits: %s\n", what.c_str());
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

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, mtp_path, out_path, flash = "auto";
  int top_k = 20, n_batch = 512, skip_first = 0;
  std::vector<std::string> docs;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--mtp")
      mtp_path = value();
    else if (a == "--out")
      out_path = value();
    else if (a == "--top-k")
      top_k = std::stoi(value());
    else if (a == "--n-batch")
      n_batch = std::stoi(value());
    else if (a == "--flash-attn")
      flash = value();
    else if (a == "--skip-first")
      skip_first = std::stoi(value());
    else if (a == "--") {
      for (++i; i < argc; ++i) docs.emplace_back(argv[i]);
    } else {
      Die("unknown argument " + a);
    }
  }
  if (model_path.empty() || mtp_path.empty() || out_path.empty() || docs.empty() || top_k < 1 ||
      n_batch < 1)
    Die("usage");

  std::vector<std::vector<llama_token>> documents;
  std::size_t longest = 0;
  for (const auto& d : docs) {
    documents.push_back(ReadIds(d));
    longest = std::max(longest, documents.back().size());
  }

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* target = llama_model_load_from_file(model_path.c_str(), mp);
  if (target == nullptr) Die("cannot load " + model_path);
  llama_model_params dp = mp;
  dp.load_mtp = true;  // common.cpp's for a draft-mtp speculation
  llama_model* drafter = llama_model_load_from_file(mtp_path.c_str(), dp);
  if (drafter == nullptr) Die("cannot load " + mtp_path);
  if (llama_model_n_layer_nextn(drafter) != 1) Die("the drafter is not one NextN block");
  const llama_vocab* vocab = llama_model_get_vocab(drafter);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  const int n_embd = llama_model_n_embd_out(target);
  if (llama_model_n_embd_out(drafter) != n_embd) Die("the drafter's width is not the target's");

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(longest);
  cp.n_batch = static_cast<uint32_t>(n_batch);
  cp.n_ubatch = static_cast<uint32_t>(n_batch);
  cp.n_seq_max = 1;
  cp.flash_attn_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                       : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  cp.no_perf = true;
  llama_context* ctx_tgt = llama_init_from_model(target, cp);
  if (ctx_tgt == nullptr) Die("cannot create the target's context");
  // common_speculative_init_result's MTP draft context.
  llama_context_params dc = cp;
  dc.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
  dc.n_ctx = llama_n_ctx(ctx_tgt);
  dc.n_rs_seq = 0;
  dc.ctx_other = ctx_tgt;
  llama_context* ctx_dft = llama_init_from_model(drafter, dc);
  if (ctx_dft == nullptr) Die("cannot create the drafter's context");
  llama_set_embeddings_nextn(ctx_tgt, true, /*masked=*/false);
  llama_set_embeddings_nextn(ctx_dft, true, /*masked=*/true);

  std::FILE* out = std::fopen(out_path.c_str(), "w");
  if (out == nullptr) Die("cannot write " + out_path);
  llama_batch batch = llama_batch_init(n_batch, 0, 1);
  llama_batch_ext* mtp = llama_batch_ext_init(ctx_dft);
  if (mtp == nullptr) Die("cannot make the drafter's batch");
  std::vector<double> row(static_cast<std::size_t>(n_vocab));
  std::vector<int> order(static_cast<std::size_t>(n_vocab));
  const int k = std::min(top_k, n_vocab);
  std::vector<float> pending(static_cast<std::size_t>(n_embd));
  std::vector<float> h(static_cast<std::size_t>(n_batch) * static_cast<std::size_t>(n_embd));
  std::vector<int32_t> rows_of;  // the drafter batch's row positions

  for (std::size_t d = 0; d < documents.size(); ++d) {
    const auto& ids = documents[d];
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    llama_memory_clear(llama_get_memory(ctx_dft), true);
    std::fill(pending.begin(), pending.end(), 0.0F);
    for (std::size_t start = 0; start < ids.size(); start += static_cast<std::size_t>(n_batch)) {
      const std::size_t count = std::min(ids.size() - start, static_cast<std::size_t>(n_batch));
      batch.n_tokens = static_cast<int32_t>(count);
      for (std::size_t j = 0; j < count; ++j) {
        batch.token[j] = ids[start + j];
        batch.pos[j] = static_cast<llama_pos>(start + j);
        batch.n_seq_id[j] = 1;
        batch.seq_id[j][0] = 0;
        batch.logits[j] = j + 1 == count ? 1 : 0;
      }
      if (llama_decode(ctx_tgt, batch) != 0) Die("the target's llama_decode failed");
      for (std::size_t j = 0; j < count; ++j) {
        const float* row_h = llama_get_embeddings_nextn_ith(ctx_tgt, static_cast<int32_t>(j));
        if (row_h == nullptr) Die("no nextn embedding of the target's row");
        std::memcpy(h.data() + (j * static_cast<std::size_t>(n_embd)), row_h,
                    static_cast<std::size_t>(n_embd) * sizeof(float));
      }
      llama_batch_ext_clear(mtp);
      rows_of.clear();
      for (std::size_t j = 0; j < count; ++j) {
        const std::size_t q = start + j;
        if (q == 0 && skip_first != 0) continue;
        const int32_t idx = llama_batch_ext_add_token(mtp, 0, ids[q]);
        if (idx < 0) Die("the drafter's batch refused a token");
        std::array<llama_pos, 4> pos{};
        pos.fill(static_cast<llama_pos>(q));
        if (!llama_batch_ext_set_pos(mtp, idx, pos.data())) Die("cannot set a position");
        const float* feature =
            j == 0 ? pending.data() : h.data() + ((j - 1) * static_cast<std::size_t>(n_embd));
        if (!llama_batch_ext_set_embd_token(
                mtp, idx, llama_embd{feature, 1, static_cast<std::size_t>(n_embd)}))
          Die("cannot set the drafter's embedding");
        if (!llama_batch_ext_set_output_logits(mtp, idx, true)) Die("cannot request logits");
        rows_of.push_back(static_cast<int32_t>(q));
      }
      if (!rows_of.empty() && llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, mtp) != 0)
        Die("the drafter's llama_process failed");
      for (std::size_t i = 0; i < rows_of.size(); ++i) {
        const std::size_t q = static_cast<std::size_t>(rows_of[i]);
        const std::size_t p = q + 1;  // the position these logits score
        if (q == 0 || p >= ids.size()) continue;
        const float* logits = llama_get_logits_ith(ctx_dft, static_cast<int32_t>(i));
        if (logits == nullptr) Die("no logits of the drafter's row");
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
        const int tok = ids[p];
        if (tok < 0 || tok >= n_vocab) Die("a token ID outside the vocabulary");
        std::fprintf(
            out,
            "{\"document\":%zu,\"position\":%zu,\"target\":%d,\"target_logprob\":%.17g,\"top\":[",
            d, p, tok, row[static_cast<std::size_t>(tok)] - shift);
        for (int t = 0; t < k; ++t) {
          std::fprintf(out, "%s[%d,%.17g]", t ? "," : "", order[static_cast<std::size_t>(t)],
                       row[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] - shift);
        }
        std::fprintf(out, "]}\n");
      }
      std::memcpy(pending.data(), h.data() + ((count - 1) * static_cast<std::size_t>(n_embd)),
                  static_cast<std::size_t>(n_embd) * sizeof(float));
    }
  }
  std::fclose(out);
  llama_batch_free(batch);
  llama_batch_ext_free(mtp);
  std::printf(
      "{\"n_ctx\":%u,\"n_batch\":%d,\"n_ubatch\":%d,\"flash_attn\":\"%s\",\"skip_first\":%d,"
      "\"n_gpu_layers\":-1,\"type_k\":\"default\",\"type_v\":\"default\",\"n_vocab\":%d,"
      "\"drafter\":\"draft-mtp\",\"log_softmax\":\"float64\"}\n",
      llama_n_ctx(ctx_tgt), n_batch, n_batch, flash.c_str(), skip_first, n_vocab);
  llama_free(ctx_dft);
  llama_free(ctx_tgt);
  llama_model_free(drafter);
  llama_model_free(target);
  return 0;
}
