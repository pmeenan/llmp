// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// llama.cpp's own batch sensitivity, for batch_sensitivity_golden.py: the
// same token IDs scored teacher-forced twice from an empty memory, once one
// token a llama_decode and once in ubatches of K, compared row by row
// (KL(single || batched) over the whole vocabulary in float64, both argmaxes
// and the single row's top-1 margin), summarized over regions of positions.
// Built inside llmp-llamacpp-reference against the release's llama.h
// (batch_sensitivity_golden.sh) and run only through that wrapper.
//
//   batch_sensitivity tokenize --model GGUF --text FILE --count N --out IDS.i32
//   batch_sensitivity measure --model GGUF --ids IDS.i32 --rows N --ubatch K
//                             --near-tie X [--swa-full 0|1] --region NAME:FIRST:END...
//   batch_sensitivity rowcount --model GGUF --ids IDS.i32 --at P1,P2,... [--swa-full 0|1]
//   batch_sensitivity joined --model GGUF --prompt ID,ID,... --prompt ID,ID,... --steps S
//
// `measure` prints one JSON object: the settings and, per region, rows,
// mean_kl, max_kl, argmax_differs, hard (an argmax change where the single
// row's top-1 margin exceeds the near tie) and largest_margin (the largest
// such margin, 0 for none). --swa-full 1 gives the sliding layers a cell a
// position instead of llama.cpp's window-sized cache: another cache geometry
// of the same model, whose statistics measure the reference's own spread.
//
// `rowcount` builds a history of prefill chunks (at most 128 rows a decode,
// no outputs) to each position P and probes it with one decode of 2 rows and,
// in a second context over the same history, of 4 rows, every row's logits
// kept; each probe is removed from the memory again (llama_memory_seq_rm)
// before the chunks go on from P. It prints, per position, the first two
// rows' largest |logit difference| between the two probes, their summed
// KL(two-row || four-row) and whether they are bit-identical.
//
// `joined` is llama.cpp's own solo-against-joined spread for concurrent
// requests: each prompt run alone (its own context: the prompt in one
// llama_decode, then S greedy steps of one row) and all prompts joined (one
// context with a unified KV cache, so llama.cpp keeps every prompt's rows in
// one ubatch: the prompts in one llama_decode, then S greedy steps of one row
// a sequence in one llama_decode). Sequences enter the joined batches in
// reverse order, as DenseDecoderServingGpu's waves do. Per sequence it
// prints both arms' tokens and, for every row whose history agrees in both
// arms (through the first differing token), KL(solo || joined) and the
// largest |logit difference|.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "batch_sensitivity: %s\n", what.c_str());
  std::exit(2);
}

struct Region {
  std::string name;
  int first = 0, end = 0;
  int rows = 0, differs = 0, hard = 0;
  double kl_sum = 0, kl_max = 0, largest = 0;
};

llama_model* Load(const std::string& path) {
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + path);
  return model;
}

// Every row's logits, decoding `rows` IDs in ubatches of `ub`.
std::vector<float> Logits(llama_model* model, const std::vector<llama_token>& ids, int rows, int ub,
                          int nv, bool swa_full) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 4096;
  cp.n_batch = static_cast<uint32_t>(ub);
  cp.n_ubatch = static_cast<uint32_t>(ub);
  cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.swa_full = swa_full;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");
  std::vector<float> out(static_cast<std::size_t>(rows) * static_cast<std::size_t>(nv));
  llama_batch batch = llama_batch_init(ub, 0, 1);
  for (int start = 0; start < rows; start += ub) {
    const int count = std::min(ub, rows - start);
    batch.n_tokens = count;
    for (int j = 0; j < count; ++j) {
      batch.token[j] = ids[static_cast<std::size_t>(start + j)];
      batch.pos[j] = start + j;
      batch.n_seq_id[j] = 1;
      batch.seq_id[j][0] = 0;
      batch.logits[j] = 1;
    }
    if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
    for (int j = 0; j < count; ++j) {
      const float* l = llama_get_logits_ith(ctx, j);
      if (l == nullptr) Die("no logits");
      std::memcpy(out.data() + static_cast<std::size_t>(start + j) * static_cast<std::size_t>(nv),
                  l, static_cast<std::size_t>(nv) * sizeof(float));
    }
  }
  llama_batch_free(batch);
  llama_free(ctx);
  return out;
}

double LogSumExp(const float* v, int n) {
  double m = v[0];
  for (int i = 1; i < n; ++i) m = std::max(m, static_cast<double>(v[i]));
  double s = 0;
  for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(v[i]) - m);
  return m + std::log(s);
}

// The first two rows' logits of a `probe`-row decode at each position, over
// a history of prefill chunks that never keeps a probe.
std::vector<std::vector<float>> Probes(llama_model* model, const std::vector<llama_token>& ids,
                                       const std::vector<int>& at, int probe, int nv,
                                       bool swa_full) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 4096;
  cp.n_batch = 128;
  cp.n_ubatch = 128;
  cp.n_seq_max = 1;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.swa_full = swa_full;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");
  llama_batch batch = llama_batch_init(128, 0, 1);
  const auto fill = [&](int first, int count, bool outputs) {
    batch.n_tokens = count;
    for (int j = 0; j < count; ++j) {
      batch.token[j] = ids[static_cast<std::size_t>(first + j)];
      batch.pos[j] = first + j;
      batch.n_seq_id[j] = 1;
      batch.seq_id[j][0] = 0;
      batch.logits[j] = outputs ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
  };
  std::vector<std::vector<float>> out;
  int done = 0;
  for (const int p : at) {
    while (done < p) {
      const int n = std::min(128, p - done);
      fill(done, n, false);
      done += n;
    }
    fill(p, probe, true);
    std::vector<float> rows(2 * static_cast<std::size_t>(nv));
    for (int j = 0; j < 2; ++j) {
      const float* l = llama_get_logits_ith(ctx, j);
      if (l == nullptr) Die("no logits");
      std::memcpy(rows.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nv), l,
                  static_cast<std::size_t>(nv) * sizeof(float));
    }
    out.push_back(std::move(rows));
    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, p, -1)) Die("cannot remove a probe");
  }
  llama_batch_free(batch);
  llama_free(ctx);
  return out;
}

// Greedy argmax over a row (the lowest ID among equal maxima).
int Argmax(const float* v, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

llama_context* SequencesContext(llama_model* model, int sequences) {
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 4096;
  cp.n_batch = 512;
  cp.n_ubatch = 512;
  cp.n_seq_max = static_cast<uint32_t>(sequences);
  cp.kv_unified = true;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");
  return ctx;
}

// Every sequence's S + 1 logits rows (the prompt's last, then one a greedy
// step) and S + 1 tokens, the sequences decoded together in each
// llama_decode (in reverse order), or each alone when `alone`.
void Generate(llama_model* model, const std::vector<std::vector<llama_token>>& prompts, int steps,
              int nv, bool alone, std::vector<std::vector<float>>& logits,
              std::vector<std::vector<llama_token>>& tokens) {
  const int n = static_cast<int>(prompts.size());
  logits.assign(prompts.size(), {});
  tokens.assign(prompts.size(), {});
  const auto run = [&](const std::vector<int>& group) {
    llama_context* ctx = SequencesContext(model, alone ? 1 : n);
    std::size_t width = 0;
    for (const int s : group) width += prompts[static_cast<std::size_t>(s)].size();
    llama_batch batch = llama_batch_init(static_cast<int32_t>(width), 0, 1);
    std::vector<int> pos(prompts.size(), 0);
    for (int step = 0; step <= steps; ++step) {
      batch.n_tokens = 0;
      std::vector<int> out_row(prompts.size(), -1);
      for (auto it = group.rbegin(); it != group.rend(); ++it) {
        const auto s = static_cast<std::size_t>(*it);
        const std::vector<llama_token> feed =
            step == 0 ? prompts[s] : std::vector<llama_token>{tokens[s].back()};
        for (std::size_t j = 0; j < feed.size(); ++j) {
          const int b = batch.n_tokens++;
          batch.token[b] = feed[j];
          batch.pos[b] = pos[s]++;
          batch.n_seq_id[b] = 1;
          batch.seq_id[b][0] = alone ? 0 : *it;
          batch.logits[b] = j + 1 == feed.size() ? 1 : 0;
          if (batch.logits[b] != 0) out_row[s] = b;
        }
      }
      if (llama_decode(ctx, batch) != 0) Die("llama_decode failed");
      for (const int s : group) {
        const float* l = llama_get_logits_ith(ctx, out_row[static_cast<std::size_t>(s)]);
        if (l == nullptr) Die("no logits");
        auto& rows = logits[static_cast<std::size_t>(s)];
        rows.insert(rows.end(), l, l + nv);
        tokens[static_cast<std::size_t>(s)].push_back(Argmax(l, nv));
      }
    }
    llama_batch_free(batch);
    llama_free(ctx);
  };
  if (alone) {
    for (int s = 0; s < n; ++s) run({s});
  } else {
    std::vector<int> all(prompts.size());
    for (int s = 0; s < n; ++s) all[static_cast<std::size_t>(s)] = s;
    run(all);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) Die("usage");
  const std::string mode = argv[1];
  std::string model_path, text, ids_path, out_path;
  int count = 0, rows = 0, ub = 0, swa_full = 0;
  double near_tie = -1;
  std::vector<Region> regions;
  std::vector<int> at;
  std::vector<std::vector<llama_token>> prompts;
  int steps = 0;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--text")
      text = value();
    else if (a == "--count")
      count = std::stoi(value());
    else if (a == "--out")
      out_path = value();
    else if (a == "--ids")
      ids_path = value();
    else if (a == "--rows")
      rows = std::stoi(value());
    else if (a == "--ubatch")
      ub = std::stoi(value());
    else if (a == "--near-tie")
      near_tie = std::stod(value());
    else if (a == "--at") {
      const std::string list = value();
      for (std::size_t start = 0; start <= list.size();) {
        const auto comma = std::min(list.find(',', start), list.size());
        at.push_back(std::stoi(list.substr(start, comma - start)));
        start = comma + 1;
      }
    } else if (a == "--prompt") {
      const std::string list = value();
      std::vector<llama_token> ids;
      for (std::size_t start = 0; start <= list.size();) {
        const auto comma = std::min(list.find(',', start), list.size());
        ids.push_back(std::stoi(list.substr(start, comma - start)));
        start = comma + 1;
      }
      prompts.push_back(std::move(ids));
    } else if (a == "--steps")
      steps = std::stoi(value());
    else if (a == "--swa-full")
      swa_full = std::stoi(value());
    else if (a == "--region") {
      const std::string r = value();
      const auto c1 = r.find(':'), c2 = r.rfind(':');
      if (c1 == std::string::npos || c1 == c2) Die("a region is NAME:FIRST:END");
      regions.push_back({.name = r.substr(0, c1),
                         .first = std::stoi(r.substr(c1 + 1, c2 - c1 - 1)),
                         .end = std::stoi(r.substr(c2 + 1))});
    } else {
      Die("unknown argument " + a);
    }
  }
  if (model_path.empty()) Die("no --model");
  llama_model* model = Load(model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int nv = llama_vocab_n_tokens(vocab);

  if (mode == "tokenize") {
    std::FILE* f = std::fopen(text.c_str(), "rb");
    if (f == nullptr) Die("cannot open " + text);
    std::string bytes;
    char buf[4096];
    for (std::size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) bytes.append(buf, r);
    std::fclose(f);
    std::vector<llama_token> ids(bytes.size() + 16);
    const int got = llama_tokenize(vocab, bytes.c_str(), static_cast<int32_t>(bytes.size()),
                                   ids.data(), static_cast<int32_t>(ids.size()), true, false);
    if (got < count) Die("the text holds fewer tokens than --count");
    std::FILE* o = std::fopen(out_path.c_str(), "wb");
    if (o == nullptr ||
        std::fwrite(ids.data(), sizeof(llama_token), static_cast<std::size_t>(count), o) !=
            static_cast<std::size_t>(count))
      Die("cannot write " + out_path);
    std::fclose(o);
    std::printf("{\"tokens\":%d,\"written\":%d,\"n_vocab\":%d}\n", got, count, nv);
    llama_model_free(model);
    return 0;
  }
  if (mode == "rowcount") {
    std::vector<llama_token> ids;
    std::FILE* f = std::fopen(ids_path.c_str(), "rb");
    if (f == nullptr) Die("cannot open " + ids_path);
    llama_token v;
    while (std::fread(&v, sizeof v, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
    if (at.empty() || !std::ranges::is_sorted(at) || at.front() < 0 ||
        at.back() + 4 > static_cast<int>(ids.size()))
      Die("--at needs ascending positions with four IDs after each");
    const auto two = Probes(model, ids, at, 2, nv, swa_full != 0);
    const auto four = Probes(model, ids, at, 4, nv, swa_full != 0);
    std::printf(
        "{\"n_vocab\":%d,\"n_ctx\":4096,\"flash_attn\":\"on\",\"swa_full\":%s,"
        "\"chunk\":128,\"positions\":[",
        nv, swa_full != 0 ? "true" : "false");
    for (std::size_t i = 0; i < at.size(); ++i) {
      double max_abs = 0, kl = 0;
      for (int j = 0; j < 2; ++j) {
        const float* a = two[i].data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nv);
        const float* b =
            four[i].data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(nv);
        const double la = LogSumExp(a, nv), lb = LogSumExp(b, nv);
        for (int t = 0; t < nv; ++t) {
          max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[t]) - b[t]));
          const double pa = static_cast<double>(a[t]) - la;
          kl += std::exp(pa) * (pa - (static_cast<double>(b[t]) - lb));
        }
      }
      const bool same =
          std::memcmp(two[i].data(), four[i].data(), two[i].size() * sizeof(float)) == 0;
      std::printf("%s{\"at\":%d,\"max_abs\":%.17g,\"kl\":%.17g,\"bit_identical\":%s}", i ? "," : "",
                  at[i], max_abs, kl, same ? "true" : "false");
    }
    std::printf("]}\n");
    llama_model_free(model);
    return 0;
  }
  if (mode == "joined") {
    if (prompts.size() < 2 || steps < 1) Die("joined needs two or more --prompt and --steps");
    for (const auto& p : prompts)
      for (const llama_token t : p)
        if (t < 0 || t >= nv) Die("a prompt ID outside the vocabulary");
    std::vector<std::vector<float>> solo, joined;
    std::vector<std::vector<llama_token>> solo_tokens, joined_tokens;
    Generate(model, prompts, steps, nv, true, solo, solo_tokens);
    Generate(model, prompts, steps, nv, false, joined, joined_tokens);
    std::printf(
        "{\"n_vocab\":%d,\"n_ctx\":4096,\"n_ubatch\":512,\"kv_unified\":true,"
        "\"flash_attn\":\"on\",\"steps\":%d,\"sequences\":[",
        nv, steps);
    for (std::size_t s = 0; s < prompts.size(); ++s) {
      const auto list = [](const std::vector<llama_token>& v) {
        std::string out;
        for (std::size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + std::to_string(v[i]);
        return out;
      };
      std::printf("%s{\"prompt\":[%s],\"solo_tokens\":[%s],\"joined_tokens\":[%s],\"rows\":[",
                  s ? "," : "", list(prompts[s]).c_str(), list(solo_tokens[s]).c_str(),
                  list(joined_tokens[s]).c_str());
      for (int r = 0; r <= steps; ++r) {
        const float* a =
            solo[s].data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(nv);
        const float* b =
            joined[s].data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(nv);
        const double la = LogSumExp(a, nv), lb = LogSumExp(b, nv);
        double kl = 0, max_abs = 0;
        for (int t = 0; t < nv; ++t) {
          max_abs = std::max(max_abs, std::fabs(static_cast<double>(a[t]) - b[t]));
          const double pa = static_cast<double>(a[t]) - la;
          kl += std::exp(pa) * (pa - (static_cast<double>(b[t]) - lb));
        }
        const auto rs = static_cast<std::size_t>(r);
        std::printf("%s{\"kl\":%.17g,\"max_abs\":%.17g}", r ? "," : "", kl, max_abs);
        if (solo_tokens[s][rs] != joined_tokens[s][rs]) break;  // later rows' histories differ
      }
      std::printf("]}");
    }
    std::printf("]}\n");
    llama_model_free(model);
    return 0;
  }
  if (mode != "measure") Die("unknown mode " + mode);
  if (rows < 1 || ub < 2 || near_tie < 0 || regions.empty()) Die("usage");
  std::vector<llama_token> ids;
  {
    std::FILE* f = std::fopen(ids_path.c_str(), "rb");
    if (f == nullptr) Die("cannot open " + ids_path);
    llama_token v;
    while (std::fread(&v, sizeof v, 1, f) == 1) ids.push_back(v);
    std::fclose(f);
  }
  if (static_cast<int>(ids.size()) < rows) Die("fewer IDs than --rows");
  for (const auto& r : regions)
    if (r.first < 0 || r.end > rows || r.first >= r.end) Die("a region outside the rows");
  const auto single = Logits(model, ids, rows, 1, nv, swa_full != 0);
  const auto batched = Logits(model, ids, rows, ub, nv, swa_full != 0);
  for (int p = 0; p < rows; ++p) {
    const float* b = single.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(nv);
    const float* a = batched.data() + static_cast<std::size_t>(p) * static_cast<std::size_t>(nv);
    const double lb = LogSumExp(b, nv), la = LogSumExp(a, nv);
    double kl = 0;
    int ia = 0, ib = 0;
    for (int j = 0; j < nv; ++j) {
      const double pb = static_cast<double>(b[j]) - lb;
      kl += std::exp(pb) * (pb - (static_cast<double>(a[j]) - la));
      if (a[j] > a[ia]) ia = j;
      if (b[j] > b[ib]) ib = j;
    }
    double second = -INFINITY;
    for (int j = 0; j < nv; ++j)
      if (j != ib) second = std::max(second, static_cast<double>(b[j]));
    const double margin = static_cast<double>(b[ib]) - second;
    for (auto& r : regions) {
      if (p < r.first || p >= r.end) continue;
      ++r.rows;
      r.kl_sum += kl;
      r.kl_max = std::max(r.kl_max, kl);
      if (ia != ib) {
        ++r.differs;
        if (margin > near_tie) {
          ++r.hard;
          r.largest = std::max(r.largest, margin);
        }
      }
    }
  }
  std::printf(
      "{\"rows\":%d,\"ubatch\":%d,\"n_vocab\":%d,\"n_ctx\":4096,\"flash_attn\":\"on\","
      "\"n_gpu_layers\":-1,\"swa_full\":%s,\"near_tie\":%.17g,\"regions\":{",
      rows, ub, nv, swa_full != 0 ? "true" : "false", near_tie);
  for (std::size_t i = 0; i < regions.size(); ++i) {
    const auto& r = regions[i];
    std::printf(
        "%s\"%s\":{\"first\":%d,\"end\":%d,\"rows\":%d,\"mean_kl\":%.17g,\"max_kl\":%.17g,"
        "\"argmax_differs\":%d,\"hard\":%d,\"largest_margin\":%.17g}",
        i ? "," : "", r.name.c_str(), r.first, r.end, r.rows, r.kl_sum / r.rows, r.kl_max,
        r.differs, r.hard, r.largest);
  }
  std::printf("}}\n");
  llama_model_free(model);
  return 0;
}
