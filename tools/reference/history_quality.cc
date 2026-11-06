// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// The independent reference for slice S3g's quality gate on drafterless
// history-copy speculation (docs/experiments/m35-history-copy-drafts,
// prereg-gemma-quality.json): llama.cpp generates greedily from the gate's
// prompts, plainly or verifying history-copy drafts, and scores any arm's
// generated tokens teacher-forced, one row a decode (the truth) and in
// decodes of K rows (its own batch sensitivity). Built inside
// llmp-llamacpp-reference against the release's llama.h
// (history_quality_golden.sh) and run only through that wrapper.
//
//   history_quality tokenize --model GGUF --list LIST --out IDS
//       LIST lines `ID PATH`: each file's text tokenized as is (no special
//       tokens added, special-token text parsed). IDS lines `ID N t1 .. tN`.
//   history_quality generate --model GGUF --prompts IDS --out TRANSCRIPTS
//       --max-tokens N --prompt-ubatch U [--lookup K] [--first I --count C]
//       Greedy. The prompt but its last token goes in decodes of U rows, no
//       outputs; the last prompt token and every generated token after it in
//       decodes of one row, or, with --lookup K, of the anchor and up to K
//       drafts copied from the request's own history (the same proposer as
//       llmpalooza's ProposeHistoryCopyDrafts: n-grams 8 down to 4 within
//       the last 4,096 tokens, the most recent match), verified greedily
//       and the rejected rows removed from the memory. Ends after an
//       end-of-generation token (kept) or N tokens. TRANSCRIPTS lines
//       `ID N_PROMPT t1 .. tM` (prompt and generated); one JSON summary on
//       stdout.
//   history_quality score --model GGUF --transcripts T --out JSONL
//       [--ubatches K1,K2,..] [--first I --count C]
//       Per transcript, the prompt but its last token in decodes of 512 rows
//       (no outputs), then every row that predicts a generated token: once a
//       row a decode (ub1) and, per K, in decodes of K rows. One JSON line a
//       transcript: per generated position the ub1 log-probability of the
//       chosen token, the ub1 argmax and its log-probability, and per K the
//       K-row argmax and its ub1 log-probability.
//
// Every context: flash attention on, n_ctx --n-ctx (default 5120), n_batch =
// n_ubatch = 512, one sequence, the release's default cache geometry (a cell
// a position for sliding layers, swa_full), which supports the removal of
// rejected rows.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "history_quality: %s\n", what.c_str());
  std::exit(2);
}

constexpr int kBatch = 512;

struct Record {
  std::string id;
  int n_prompt = 0;
  std::vector<llama_token> ids;  // the prompt, then the generated tokens
};

// Lines `ID N t1 ..`: N is the prompt's length (tokenize writes the count).
std::vector<Record> ReadRecords(const std::string& path) {
  std::ifstream in(path);
  if (!in) Die("cannot open " + path);
  std::vector<Record> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream s(line);
    Record r;
    if (!(s >> r.id >> r.n_prompt)) Die("a malformed line in " + path);
    long long t = 0;
    while (s >> t) r.ids.push_back(static_cast<llama_token>(t));
    if (r.n_prompt < 1 || r.n_prompt > static_cast<int>(r.ids.size()))
      Die("a record's prompt length is out of range in " + path);
    out.push_back(std::move(r));
  }
  return out;
}

llama_context* Context(llama_model* model, int n_ctx) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = static_cast<uint32_t>(n_ctx);
  cp.n_batch = kBatch;
  cp.n_ubatch = kBatch;
  cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");
  return ctx;
}

// One llama_decode of `count` tokens at positions pos.., every row an output
// or none.
void Decode(llama_context* ctx, llama_batch& batch, const llama_token* tokens, int pos, int count,
            bool outputs) {
  batch.n_tokens = count;
  for (int j = 0; j < count; ++j) {
    batch.token[j] = tokens[j];
    batch.pos[j] = pos + j;
    batch.n_seq_id[j] = 1;
    batch.seq_id[j][0] = 0;
    batch.logits[j] = outputs ? 1 : 0;
  }
  if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
}

// The prompt but its last token, in decodes of `ub` rows without outputs.
void Prefill(llama_context* ctx, llama_batch& batch, const std::vector<llama_token>& ids,
             int n_prompt, int ub) {
  llama_memory_clear(llama_get_memory(ctx), true);
  for (int start = 0; start < n_prompt - 1; start += ub)
    Decode(ctx, batch, ids.data() + start, start, std::min(ub, n_prompt - 1 - start), false);
}

const float* Row(llama_context* ctx, int j) {
  const float* l = llama_get_logits_ith(ctx, j);
  if (l == nullptr) Die("no logits");
  return l;
}

int Argmax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

double LogSumExp(const float* v, int n) {
  double m = v[0];
  for (int i = 1; i < n; ++i) m = std::max(m, static_cast<double>(v[i]));
  double s = 0;
  for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(v[i]) - m);
  return m + std::log(s);
}

// llmpalooza's ProposeHistoryCopyDrafts (src/execution/history_drafts.cc),
// written again from its contract: the longest suffix of n tokens (8 down
// to 4) that recurs within the last `window` tokens, its most recent earlier
// occurrence, and up to `max` tokens that followed it.
std::vector<llama_token> Propose(const std::vector<llama_token>& h, std::size_t max,
                                 std::size_t window = 4096) {
  const std::size_t total = h.size();
  if (max == 0 || total < 2) return {};
  const std::size_t start = total > window ? total - window : 0;
  const std::size_t top = std::min<std::size_t>(8, total - 1);
  for (std::size_t n = top; n >= 4; --n) {
    if (start + n > total - 1) continue;
    for (std::ptrdiff_t j = static_cast<std::ptrdiff_t>(total) - 2;
         j >= static_cast<std::ptrdiff_t>(start + n - 1); --j) {
      const std::size_t end = static_cast<std::size_t>(j);
      if (!std::equal(h.end() - static_cast<std::ptrdiff_t>(n), h.end(),
                      h.begin() + static_cast<std::ptrdiff_t>(end + 1 - n)))
        continue;
      const std::size_t count = std::min(max, total - (end + 1));
      if (count == 0) continue;
      return {h.begin() + static_cast<std::ptrdiff_t>(end + 1),
              h.begin() + static_cast<std::ptrdiff_t>(end + 1 + count)};
    }
  }
  return {};
}

std::vector<int> ParseList(const std::string& list) {
  std::vector<int> out;
  for (std::size_t start = 0; start < list.size();) {
    const auto comma = std::min(list.find(',', start), list.size());
    out.push_back(std::stoi(list.substr(start, comma - start)));
    start = comma + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) Die("usage");
  const std::string mode = argv[1];
  std::string model_path, list_path, out_path, prompts_path, transcripts_path, ubatches;
  int max_tokens = 0, prompt_ub = kBatch, lookup = 0, first = 0, count = -1, n_ctx = 5120;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--list")
      list_path = value();
    else if (a == "--out")
      out_path = value();
    else if (a == "--prompts")
      prompts_path = value();
    else if (a == "--transcripts")
      transcripts_path = value();
    else if (a == "--ubatches")
      ubatches = value();
    else if (a == "--max-tokens")
      max_tokens = std::stoi(value());
    else if (a == "--prompt-ubatch")
      prompt_ub = std::stoi(value());
    else if (a == "--lookup")
      lookup = std::stoi(value());
    else if (a == "--first")
      first = std::stoi(value());
    else if (a == "--count")
      count = std::stoi(value());
    else if (a == "--n-ctx")
      n_ctx = std::stoi(value());
    else
      Die("unknown argument " + a);
  }
  if (model_path.empty() || out_path.empty()) Die("no --model or --out");
  // The image's backends (CUDA, CPU) live beside libllama in /app, not
  // beside this tool; the release loads them dynamically.
  ggml_backend_load_all_from_path("/app");
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int nv = llama_vocab_n_tokens(vocab);
  std::FILE* out = std::fopen(out_path.c_str(), "w");
  if (out == nullptr) Die("cannot write " + out_path);

  if (mode == "tokenize") {
    std::ifstream list(list_path);
    if (!list) Die("cannot open " + list_path);
    std::string id, path;
    int written = 0;
    while (list >> id >> path) {
      std::ifstream f(path, std::ios::binary);
      if (!f) Die("cannot open " + path);
      const std::string bytes((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
      std::vector<llama_token> ids(bytes.size() + 16);
      const int got = llama_tokenize(vocab, bytes.c_str(), static_cast<int32_t>(bytes.size()),
                                     ids.data(), static_cast<int32_t>(ids.size()), false, true);
      if (got < 1) Die("cannot tokenize " + path);
      std::fprintf(out, "%s %d", id.c_str(), got);
      for (int j = 0; j < got; ++j) std::fprintf(out, " %d", ids[static_cast<std::size_t>(j)]);
      std::fprintf(out, "\n");
      ++written;
    }
    std::printf("{\"prompts\":%d,\"n_vocab\":%d}\n", written, nv);
  } else if (mode == "generate" || mode == "score") {
    auto records = ReadRecords(mode == "generate" ? prompts_path : transcripts_path);
    const int end = count < 0 ? static_cast<int>(records.size())
                              : std::min<int>(first + count, static_cast<int>(records.size()));
    if (first < 0 || first > end) Die("--first out of range");
    if (prompt_ub < 1 || prompt_ub > kBatch || lookup < 0 || lookup + 1 > kBatch)
      Die("--prompt-ubatch or --lookup out of range");
    llama_context* ctx = Context(model, n_ctx);
    llama_batch batch = llama_batch_init(kBatch, 0, 1);
    if (mode == "generate") {
      if (max_tokens < 1) Die("--max-tokens");
      long long drafted = 0, accepted = 0, steps = 0, generated = 0;
      for (int r = first; r < end; ++r) {
        Record& rec = records[static_cast<std::size_t>(r)];
        rec.ids.resize(static_cast<std::size_t>(rec.n_prompt));
        if (rec.n_prompt + max_tokens > n_ctx) Die("a prompt does not fit --n-ctx");
        Prefill(ctx, batch, rec.ids, rec.n_prompt, prompt_ub);
        int pos = rec.n_prompt - 1;  // the anchor's position
        int made = 0;
        bool stopped = false;
        std::vector<llama_token> step;
        while (!stopped && made < max_tokens) {
          const auto drafts = Propose(
              rec.ids, std::min<std::size_t>(static_cast<std::size_t>(lookup),
                                             static_cast<std::size_t>(max_tokens - made - 1)));
          step.assign(1, rec.ids.back());
          step.insert(step.end(), drafts.begin(), drafts.end());
          Decode(ctx, batch, step.data(), pos, static_cast<int>(step.size()), true);
          std::size_t j = 0;
          llama_token a = Argmax(Row(ctx, 0), nv);
          while (j < drafts.size() && a == drafts[j]) {
            ++j;
            a = Argmax(Row(ctx, static_cast<int>(j)), nv);
          }
          // Rows past the anchor and the accepted drafts leave the memory.
          if (j < drafts.size() &&
              !llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + static_cast<int>(j) + 1, -1))
            Die("cannot remove rejected rows");
          drafted += static_cast<long long>(drafts.size());
          accepted += static_cast<long long>(j);
          ++steps;
          std::vector<llama_token> added(drafts.begin(),
                                         drafts.begin() + static_cast<std::ptrdiff_t>(j));
          added.push_back(a);
          for (const llama_token t : added) {
            if (made == max_tokens) break;
            rec.ids.push_back(t);
            ++made;
            if (llama_vocab_is_eog(vocab, t)) {
              stopped = true;
              break;
            }
          }
          pos += static_cast<int>(j) + 1;
        }
        generated += made;
        std::fprintf(out, "%s %d", rec.id.c_str(), rec.n_prompt);
        for (const llama_token t : rec.ids) std::fprintf(out, " %d", t);
        std::fprintf(out, "\n");
        std::fflush(out);
      }
      std::printf(
          "{\"prompts\":%d,\"generated\":%lld,\"steps\":%lld,\"drafted\":%lld,\"accepted\":%lld,"
          "\"max_tokens\":%d,\"prompt_ubatch\":%d,\"lookup\":%d,\"n_ctx\":%d}\n",
          end - first, generated, steps, drafted, accepted, max_tokens, prompt_ub, lookup, n_ctx);
    } else {
      const std::vector<int> ks = ubatches.empty() ? std::vector<int>{} : ParseList(ubatches);
      for (const int k : ks)
        if (k < 2 || k > kBatch) Die("--ubatches out of range");
      for (int r = first; r < end; ++r) {
        const Record& rec = records[static_cast<std::size_t>(r)];
        const int g = static_cast<int>(rec.ids.size()) - rec.n_prompt;
        if (static_cast<int>(rec.ids.size()) > n_ctx) Die("a transcript does not fit --n-ctx");
        const int p0 = rec.n_prompt - 1;
        std::vector<std::vector<int>> k_argmax(ks.size(),
                                               std::vector<int>(static_cast<std::size_t>(g)));
        for (std::size_t ki = 0; ki < ks.size(); ++ki) {
          Prefill(ctx, batch, rec.ids, rec.n_prompt, kBatch);
          for (int s = 0; s < g; s += ks[ki]) {
            const int c = std::min(ks[ki], g - s);
            Decode(ctx, batch, rec.ids.data() + p0 + s, p0 + s, c, true);
            for (int j = 0; j < c; ++j)
              k_argmax[ki][static_cast<std::size_t>(s + j)] = Argmax(Row(ctx, j), nv);
          }
        }
        Prefill(ctx, batch, rec.ids, rec.n_prompt, kBatch);
        std::string lp = "[", top = "[", lp_top = "[";
        std::vector<std::string> k_lp(ks.size(), "[");
        char buf[64];
        for (int s = 0; s < g; ++s) {
          Decode(ctx, batch, rec.ids.data() + p0 + s, p0 + s, 1, true);
          const float* row = Row(ctx, 0);
          const double lse = LogSumExp(row, nv);
          const int best = Argmax(row, nv);
          const char* sep = s ? "," : "";
          std::snprintf(
              buf, sizeof buf, "%s%.9g", sep,
              static_cast<double>(row[rec.ids[static_cast<std::size_t>(rec.n_prompt + s)]]) - lse);
          lp += buf;
          std::snprintf(buf, sizeof buf, "%s%d", sep, best);
          top += buf;
          std::snprintf(buf, sizeof buf, "%s%.9g", sep, static_cast<double>(row[best]) - lse);
          lp_top += buf;
          for (std::size_t ki = 0; ki < ks.size(); ++ki) {
            std::snprintf(
                buf, sizeof buf, "%s%.9g", sep,
                static_cast<double>(row[k_argmax[ki][static_cast<std::size_t>(s)]]) - lse);
            k_lp[ki] += buf;
          }
        }
        std::fprintf(out,
                     "{\"id\":\"%s\",\"n_prompt\":%d,\"generated\":%d,\"lp\":%s],\"top\":%s],"
                     "\"lp_top\":%s],\"k\":{",
                     rec.id.c_str(), rec.n_prompt, g, lp.c_str(), top.c_str(), lp_top.c_str());
        for (std::size_t ki = 0; ki < ks.size(); ++ki) {
          std::string am = "[";
          for (int s = 0; s < g; ++s)
            am += (s ? "," : "") + std::to_string(k_argmax[ki][static_cast<std::size_t>(s)]);
          std::fprintf(out, "%s\"%d\":{\"argmax\":%s],\"lp\":%s]}", ki ? "," : "", ks[ki],
                       am.c_str(), k_lp[ki].c_str());
        }
        std::fprintf(out, "}}\n");
        std::fflush(out);
      }
      std::printf("{\"transcripts\":%d,\"ubatches\":\"%s\",\"n_ctx\":%d}\n", end - first,
                  ubatches.c_str(), n_ctx);
    }
    llama_batch_free(batch);
    llama_free(ctx);
  } else {
    Die("unknown mode " + mode);
  }
  std::fclose(out);
  llama_model_free(model);
  return 0;
}
