// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Teacher-forced scores of one ID sequence at several llama.cpp batch
// geometries (M6 F56, mistral4_verify_golden.sh): the truth (one row a
// decode) and the reference's own batch sensitivity (decodes of K rows).
// Built inside llmp-llamacpp-reference against the release's llama.h and
// run only through that wrapper.
//
//   ubatch_scores MODEL IDS FROM UBATCHES OUT
//
// IDS: whitespace-separated token IDs. The IDs before FROM - 1 go in decodes
// of 512 rows with no outputs; every row from FROM - 1 on (each predicting
// the next ID) is scored in decodes of K rows, per K in UBATCHES (a list such
// as 1,8,16,512). OUT: one JSON line a row, {"pos","next","k<K>":{"lp" (the
// next ID's log-probability), "argmax", "argmax_lp", "second_lp"}}. Flash
// attention on, n_ctx 8192, n_batch = n_ubatch = 512, one sequence.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

static void Die(const char* w) {
  std::fprintf(stderr, "ubatch_scores: %s\n", w);
  std::exit(2);
}

int main(int argc, char** argv) {
  if (argc != 6) Die("usage");
  std::vector<llama_token> ids;
  {
    std::ifstream in(argv[2]);
    long long t;
    while (in >> t) ids.push_back((llama_token)t);
  }
  const int from = std::atoi(argv[3]);
  std::vector<int> ks;
  for (std::string s = argv[4]; !s.empty();) {
    auto c = s.find(',');
    ks.push_back(std::stoi(s.substr(0, c)));
    s = c == std::string::npos ? "" : s.substr(c + 1);
  }
  const int n = (int)ids.size();
  if (from < 1 || from >= n) Die("FROM out of range");
  ggml_backend_load_all_from_path("/app");
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) Die("load");
  const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 8192;
  cp.n_batch = 512;
  cp.n_ubatch = 512;
  cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (!ctx) Die("ctx");
  llama_batch b = llama_batch_init(512, 0, 1);
  auto decode = [&](int pos, int count, bool out) {
    b.n_tokens = count;
    for (int j = 0; j < count; ++j) {
      b.token[j] = ids[pos + j];
      b.pos[j] = pos + j;
      b.n_seq_id[j] = 1;
      b.seq_id[j][0] = 0;
      b.logits[j] = out ? 1 : 0;
    }
    if (llama_decode(ctx, b) != 0) Die("decode");
  };
  // results[k][pos] = "{...}"
  std::map<int, std::vector<std::string>> res;
  for (int k : ks) {
    std::vector<std::string>& r = res[k];
    r.assign(n, "");
    llama_memory_clear(llama_get_memory(ctx), true);
    for (int s = 0; s < from - 1; s += 512) decode(s, std::min(512, from - 1 - s), false);
    for (int p = from - 1; p < n - 1;) {
      const int c = std::min(k, n - 1 - p);
      decode(p, c, true);
      for (int j = 0; j < c; ++j) {
        const float* l = llama_get_logits_ith(ctx, j);
        int best = 0;
        for (int i = 1; i < nv; ++i)
          if (l[i] > l[best]) best = i;
        double m = l[best], s = 0, second = -INFINITY;
        for (int i = 0; i < nv; ++i) {
          s += std::exp((double)l[i] - m);
          if (i != best) second = std::max(second, (double)l[i]);
        }
        const double lse = m + std::log(s);
        const int pos = p + j;
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "{\"lp\":%.6f,\"argmax\":%d,\"argmax_lp\":%.6f,\"second_lp\":%.6f}",
                      (double)l[ids[pos + 1]] - lse, best, (double)l[best] - lse, second - lse);
        r[pos] = buf;
      }
      p += c;
    }
    std::fprintf(stderr, "k=%d done\n", k);
  }
  std::FILE* out = std::fopen(argv[5], "w");
  for (int pos = from - 1; pos < n - 1; ++pos) {
    std::fprintf(out, "{\"pos\":%d,\"next\":%d", pos, ids[pos + 1]);
    for (int k : ks) std::fprintf(out, ",\"k%d\":%s", k, res[k][pos].c_str());
    std::fprintf(out, "}\n");
  }
  std::fclose(out);
  return 0;
}
