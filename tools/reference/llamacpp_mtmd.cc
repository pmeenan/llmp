// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Teacher-forced scores of a prompt with an image, from llama.cpp's mtmd, for
// slice I3's golden (tools/reference/gemma3_mtmd_golden.py). Built with the
// pinned SDK against the pinned release's llama.h, mtmd.h and mtmd-helper.h
// and run inside llmp-llamacpp-reference against its own libraries
// (tools/reference/gemma3_mtmd_golden.sh).
//
//   llamacpp_mtmd --model GGUF --mmproj GGUF --image FILE --prompt FILE
//                 --placeholder TEXT --out-dir DIR [--top-k K]
//                 [--text-batch N] [--flash-attn on|off|auto]
//
// The prompt (a UTF-8 file holding mtmd's media marker once) is tokenized by
// mtmd_tokenize (special tokens parsed, the vocabulary's BOS added), which
// splits it into text chunks and the image chunk. The image chunk is encoded
// by mtmd_encode_chunk; its rows (mtmd_get_output_embd, F32 [tokens, n_embd])
// are written to DIR/embd.f32 and decoded at their positions by
// mtmd_helper_decode_image_chunk, the helper mtmd_helper_eval_chunks uses
// (it sets the projector's attention: non-causal for Gemma 3). The text
// chunks are decoded `text-batch` tokens a call with logits at every token.
// DIR/ids.i32 holds the prompt's token IDs, every image row the placeholder's
// ID (the single token `placeholder` tokenizes to). DIR/rows.jsonl holds one
// row per scored position p (ids[p] a text token, row p - 1 a text row):
// {"position": p, "target": ids[p], "target_logprob": X, "logsumexp": L,
// "top": [[ID, LOGPROB], ...]} under a float64 log-softmax over the whole
// vocabulary. The last line of stdout is the settings and the chunk layout
// as JSON.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numeric>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "llamacpp_mtmd: %s\n", what.c_str());
  std::exit(2);
}

std::string ReadText(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void WriteBytes(const std::string& path, const void* data, std::size_t bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) Die("cannot write " + path);
  if (bytes != 0 && std::fwrite(data, 1, bytes, f) != bytes) Die("short write " + path);
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, mmproj_path, image_path, prompt_path, out_dir, placeholder,
      flash = "auto";
  int top_k = 32, text_batch = 512;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--mmproj")
      mmproj_path = value();
    else if (a == "--image")
      image_path = value();
    else if (a == "--prompt")
      prompt_path = value();
    else if (a == "--placeholder")
      placeholder = value();
    else if (a == "--out-dir")
      out_dir = value();
    else if (a == "--top-k")
      top_k = std::stoi(value());
    else if (a == "--text-batch")
      text_batch = std::stoi(value());
    else if (a == "--flash-attn")
      flash = value();
    else
      Die("unknown argument " + a);
  }
  if (model_path.empty() || mmproj_path.empty() || image_path.empty() || prompt_path.empty() ||
      out_dir.empty() || placeholder.empty() || top_k < 1 || text_batch < 1)
    Die("usage");
  const auto flash_type = flash == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
                          : flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                           : LLAMA_FLASH_ATTN_TYPE_AUTO;

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  const int n_embd = llama_model_n_embd_inp(model);

  // The placeholder's one token ID.
  std::vector<llama_token> ph(8);
  const int n_ph =
      llama_tokenize(vocab, placeholder.c_str(), static_cast<int32_t>(placeholder.size()),
                     ph.data(), static_cast<int32_t>(ph.size()), false, true);
  if (n_ph != 1) Die("the placeholder is not one token");
  const llama_token placeholder_id = ph[0];

  mtmd_context_params mparams = mtmd_context_params_default();
  mparams.use_gpu = true;
  mparams.print_timings = false;
  mparams.warmup = false;
  // The encoder runs the same in every reference run; only the text model's
  // attention varies with --flash-attn.
  mparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
  mtmd_context* mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
  if (mctx == nullptr) Die("cannot load " + mmproj_path);
  if (mtmd_decode_use_mrope(mctx)) Die("an M-RoPE projector: positions are not one a row");

  mtmd_helper_bitmap_wrapper bitmap = mtmd_helper_bitmap_init_from_file(
      mctx, image_path.c_str(), false, mtmd_helper_init_opt_default());
  if (bitmap.bitmap == nullptr) Die("cannot read " + image_path);

  const std::string prompt = ReadText(prompt_path);
  if (prompt.find(mtmd_default_marker()) == std::string::npos)
    Die("the prompt has no media marker");
  mtmd_input_text text{.text = prompt.c_str(),
                       .text_len = prompt.size(),
                       .add_special = true,
                       .parse_special = true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  const mtmd_bitmap* bitmaps[] = {bitmap.bitmap};
  if (const int32_t r = mtmd_tokenize(mctx, chunks, &text, bitmaps, 1); r != 0)
    Die("mtmd_tokenize: " + std::to_string(r));

  // The prompt's IDs and its chunk layout.
  std::vector<llama_token> ids;
  std::vector<bool> text_row;
  std::string layout;
  std::size_t image_first = 0, image_rows = 0, images = 0;
  bool non_causal = false;
  const std::size_t n_chunks = mtmd_input_chunks_size(chunks);
  for (std::size_t c = 0; c < n_chunks; ++c) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
    const auto type = mtmd_input_chunk_get_type(chunk);
    const std::size_t first = ids.size();
    if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      std::size_t n = 0;
      const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n);
      for (std::size_t i = 0; i < n; ++i) {
        ids.push_back(t[i]);
        text_row.push_back(true);
      }
    } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      const std::size_t n = mtmd_input_chunk_get_n_tokens(chunk);
      if (static_cast<std::size_t>(mtmd_input_chunk_get_n_pos(chunk)) != n)
        Die("an image chunk whose positions are not one a row");
      image_first = ids.size();
      image_rows = n;
      non_causal = mtmd_decode_use_non_causal(mctx, chunk);
      ++images;
      for (std::size_t i = 0; i < n; ++i) {
        ids.push_back(placeholder_id);
        text_row.push_back(false);
      }
    } else {
      Die("a chunk that is neither text nor an image");
    }
    layout += std::string(layout.empty() ? "" : ",") + "{\"type\":\"" +
              (type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" : "image") +
              "\",\"first\":" + std::to_string(first) +
              ",\"rows\":" + std::to_string(ids.size() - first) + "}";
  }
  if (images != 1) Die("the prompt does not hold exactly one image");

  llama_context_params cp = llama_context_default_params();
  const auto need = static_cast<std::uint32_t>(std::max<std::size_t>(image_rows, text_batch));
  cp.n_ctx = static_cast<std::uint32_t>(ids.size());
  cp.n_batch = need;
  cp.n_ubatch = need;  // the image's rows in one non-causal ubatch
  cp.n_seq_max = 1;
  cp.flash_attn_type = flash_type;
  cp.no_perf = true;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr) Die("cannot create a context");

  std::FILE* rows = std::fopen((out_dir + "/rows.jsonl").c_str(), "w");
  if (rows == nullptr) Die("cannot write rows.jsonl");
  std::vector<double> row(static_cast<std::size_t>(n_vocab));
  std::vector<int> order(static_cast<std::size_t>(n_vocab));
  const int k = std::min(top_k, n_vocab);
  std::vector<float> embd;
  std::size_t scored = 0;

  // Scores position p from the logits of row p - 1.
  const auto score = [&](const float* logits, std::size_t p) {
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
    std::fprintf(rows,
                 "{\"position\":%zu,\"target\":%d,\"target_logprob\":%.17g,\"logsumexp\":%.17g,"
                 "\"top\":[",
                 p, target, row[static_cast<std::size_t>(target)] - shift, shift);
    for (int t = 0; t < k; ++t) {
      std::fprintf(rows, "%s[%d,%.17g]", t ? "," : "", order[static_cast<std::size_t>(t)],
                   row[static_cast<std::size_t>(order[static_cast<std::size_t>(t)])] - shift);
    }
    std::fprintf(rows, "]}\n");
    ++scored;
  };

  llama_pos n_past = 0;
  llama_batch_ext* batch = llama_batch_ext_init(ctx);
  for (std::size_t c = 0; c < n_chunks; ++c) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      if (mtmd_encode_chunk(mctx, chunk) != 0) Die("mtmd_encode_chunk failed");
      const float* out = mtmd_get_output_embd(mctx);
      embd.assign(out, out + image_rows * static_cast<std::size_t>(n_embd));
      llama_pos next = 0;
      if (mtmd_helper_decode_image_chunk(mctx, ctx, chunk, embd.data(), n_past, 0,
                                         static_cast<int32_t>(image_rows), &next, nullptr,
                                         nullptr) != 0)
        Die("mtmd_helper_decode_image_chunk failed");
      if (next != n_past + static_cast<llama_pos>(image_rows)) Die("the image moved n_past oddly");
      n_past = next;
      continue;
    }
    std::size_t n = 0;
    const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n);
    for (std::size_t start = 0; start < n; start += static_cast<std::size_t>(text_batch)) {
      const std::size_t count = std::min(n - start, static_cast<std::size_t>(text_batch));
      llama_batch_ext_clear(batch);
      std::vector<int32_t> idx(count);
      for (std::size_t j = 0; j < count; ++j) {
        idx[j] = llama_batch_ext_add_token(batch, 0, t[start + j]);
        if (idx[j] < 0) Die("llama_batch_ext_add_token failed");
        const llama_pos pos = n_past + static_cast<llama_pos>(j);
        if (!llama_batch_ext_set_pos(batch, idx[j], &pos)) Die("llama_batch_ext_set_pos failed");
        if (!llama_batch_ext_set_output_logits(batch, idx[j], true))
          Die("llama_batch_ext_set_output_logits failed");
      }
      if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) Die("llama_process failed");
      for (std::size_t j = 0; j < count; ++j) {
        const auto p = static_cast<std::size_t>(n_past) + j + 1;  // the position it scores
        if (p >= ids.size() || !text_row[p]) continue;
        score(llama_get_logits_ith(ctx, idx[j]), p);
      }
      n_past += static_cast<llama_pos>(count);
    }
  }
  std::fclose(rows);
  WriteBytes(out_dir + "/embd.f32", embd.data(), embd.size() * sizeof(float));
  WriteBytes(out_dir + "/ids.i32", ids.data(), ids.size() * sizeof(llama_token));
  std::printf(
      "{\"n_ctx\":%u,\"n_batch\":%u,\"n_ubatch\":%u,\"text_batch\":%d,\"flash_attn\":\"%s\","
      "\"n_gpu_layers\":-1,\"n_vocab\":%d,\"n_embd\":%d,\"placeholder\":\"%s\","
      "\"placeholder_id\":%d,\"image_first\":%zu,\"image_rows\":%zu,\"non_causal\":%s,"
      "\"scored\":%zu,\"log_softmax\":\"float64\",\"chunks\":[%s]}\n",
      llama_n_ctx(ctx), cp.n_batch, cp.n_ubatch, text_batch, flash.c_str(), n_vocab, n_embd,
      placeholder.c_str(), placeholder_id, image_first, image_rows, non_causal ? "true" : "false",
      scored, layout.c_str());
  llama_batch_ext_free(batch);
  mtmd_input_chunks_free(chunks);
  mtmd_bitmap_free(bitmap.bitmap);
  mtmd_free(mctx);
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}
