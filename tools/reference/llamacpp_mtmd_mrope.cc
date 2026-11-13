// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Slice P3b-1's M-RoPE reference (tools/reference/qwen_mrope_golden.sh):
// llamacpp_mtmd_vision.cc (slice P3a's, which stays as it produced P3a's
// goldens) for a projector whose decoder rotates by multi-section positions
// (mtmd_decode_use_mrope: Qwen3-VL's qwen3vl_merger), where an image's
// chunk takes max(nx, ny) positions, not one a row. Each image chunk's grid
// (nx, ny), its rows' first M-RoPE position and its n_pos go to the chunk
// layout, and every row's decoder position (mtmd_image_tokens_get_decoder_pos,
// t, x, y) is checked against the raster rule the native side places them
// by (row i at x = i % nx, y = i / nx, from the chunk's first position).
// Text rows are scored by their row in the prompt (the M-RoPE position of
// a text row after an image is not its row).
//
//   llamacpp_mtmd_mrope --model GGUF --mmproj GGUF --image FILE [--image FILE ...]
//                        --out-dir DIR [--prompt FILE --placeholder TEXT]
//                        [--top-k K] [--text-batch N] [--flash-attn on|off|auto]
//                        [--encoder-flash-attn on|off|auto] [--encoder-gpu on|off]
//
// Each image is read by mtmd_helper_bitmap_init_from_file (stb_image) and
// its chunk encoded by mtmd_encode_chunk; image i's rows
// (mtmd_get_output_embd, F32 [tokens, n_embd]) go to DIR/embd.<i>.f32.
// Without --prompt, a prompt of the images' markers alone is tokenized and
// only the encoder runs (its settings vary with --encoder-*). With --prompt
// (a UTF-8 file holding mtmd's media marker once an image, in order), its
// text chunks are decoded `text-batch` tokens a call with logits at every
// token, and the image chunks by mtmd_helper_decode_image_chunk (Gemma 3's
// non-causal image rows); DIR/ids.i32 holds the prompt's token IDs (image
// rows the placeholder's ID) and DIR/rows.jsonl one row per scored position
// p (ids[p] a text token, row p - 1 a text row): {"position": p, "target":
// ids[p], "target_logprob": X, "logsumexp": L, "top": [[ID, LOGPROB], ...]}
// under a float64 log-softmax over the whole vocabulary. The last line of
// stdout is the settings and the chunk layout as JSON.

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
  std::fprintf(stderr, "llamacpp_mtmd_mrope: %s\n", what.c_str());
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
  std::string model_path, mmproj_path, prompt_path, placeholder, out_dir,
      flash = "auto", encoder_flash = "auto", encoder_gpu = "on";
  std::vector<std::string> image_paths;
  int top_k = 32, text_batch = 512;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--model")
      model_path = value();
    else if (a == "--mmproj")
      mmproj_path = value();
    else if (a == "--image")
      image_paths.push_back(value());
    else if (a == "--prompt")
      prompt_path = value();
    else if (a == "--placeholder")
      placeholder = value();
    else if (a == "--out-dir")
      out_dir = value();
    else if (a == "--top-k")
      top_k = std::atoi(value().c_str());
    else if (a == "--text-batch")
      text_batch = std::atoi(value().c_str());
    else if (a == "--flash-attn")
      flash = value();
    else if (a == "--encoder-flash-attn")
      encoder_flash = value();
    else if (a == "--encoder-gpu")
      encoder_gpu = value();
    else
      Die("unknown argument " + a);
  }
  const bool score_text = !prompt_path.empty();
  if (model_path.empty() || mmproj_path.empty() || image_paths.empty() || out_dir.empty() ||
      (score_text && placeholder.empty()) || top_k < 1 || text_batch < 1 ||
      (encoder_gpu != "on" && encoder_gpu != "off"))
    Die("usage");
  const auto flash_of = [](const std::string& f) {
    return f == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
           : f == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  };

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = -1;
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  const int n_embd = llama_model_n_embd_inp(model);

  llama_token placeholder_id = -1;
  if (score_text) {
    std::vector<llama_token> ph(8);
    const int n_ph =
        llama_tokenize(vocab, placeholder.c_str(), static_cast<int32_t>(placeholder.size()),
                       ph.data(), static_cast<int32_t>(ph.size()), false, true);
    if (n_ph != 1) Die("the placeholder is not one token");
    placeholder_id = ph[0];
  }

  mtmd_context_params mparams = mtmd_context_params_default();
  mparams.use_gpu = encoder_gpu == "on";
  mparams.print_timings = false;
  mparams.warmup = false;
  mparams.flash_attn_type = flash_of(encoder_flash);
  mtmd_context* mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
  if (mctx == nullptr) Die("cannot load " + mmproj_path);
  if (!mtmd_decode_use_mrope(mctx)) Die("not an M-RoPE projector (llamacpp_mtmd_vision's)");

  std::vector<mtmd_helper_bitmap_wrapper> wrappers;
  std::vector<const mtmd_bitmap*> bitmaps;
  for (const auto& path : image_paths) {
    wrappers.push_back(mtmd_helper_bitmap_init_from_file(mctx, path.c_str(), false,
                                                         mtmd_helper_init_opt_default()));
    if (wrappers.back().bitmap == nullptr) Die("cannot read " + path);
    bitmaps.push_back(wrappers.back().bitmap);
  }

  std::string prompt;
  if (score_text) {
    prompt = ReadText(prompt_path);
  } else {
    for (std::size_t i = 0; i < image_paths.size(); ++i) prompt += mtmd_default_marker();
  }
  mtmd_input_text text{.text = prompt.c_str(),
                       .text_len = prompt.size(),
                       .add_special = score_text,
                       .parse_special = true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (const int32_t r = mtmd_tokenize(mctx, chunks, &text, bitmaps.data(), bitmaps.size()); r != 0)
    Die("mtmd_tokenize: " + std::to_string(r));

  // The prompt's IDs and its chunk layout.
  std::vector<llama_token> ids;
  std::vector<bool> text_row;
  std::string layout;
  std::size_t images = 0, widest = 0, pos_at = 0;
  std::vector<std::string> grid_of;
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
      // Its grid from its rows' decoder positions (relative to 0), which
      // must be the raster rule.
      const mtmd_image_tokens* tokens = mtmd_input_chunk_get_tokens_image(chunk);
      if (tokens == nullptr || n == 0) Die("an image chunk without image tokens");
      const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(tokens, 0, n - 1);
      const std::size_t nx = std::size_t{last.x} + 1, ny = std::size_t{last.y} + 1;
      if (nx * ny != n) Die("an image chunk that is not a whole grid");
      for (std::size_t i = 0; i < n; ++i) {
        const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        if (p.t != 0 || p.x != i % nx || p.y != i / nx)
          Die("an image chunk's decoder positions are not the raster rule");
      }
      const auto n_pos = static_cast<std::size_t>(mtmd_input_chunk_get_n_pos(chunk));
      if (n_pos != std::max(nx, ny)) Die("an image chunk's n_pos is not max(nx, ny)");
      grid_of.push_back("\"nx\":" + std::to_string(nx) + ",\"ny\":" + std::to_string(ny) +
                        ",\"n_pos\":" + std::to_string(n_pos));
      widest = std::max(widest, n);
      non_causal = mtmd_decode_use_non_causal(mctx, chunk);
      ++images;
      for (std::size_t i = 0; i < n; ++i) {
        ids.push_back(placeholder_id);
        text_row.push_back(false);
      }
    } else {
      Die("a chunk that is neither text nor an image");
    }
    // Its first M-RoPE position: the text rows' and images' n_pos before it.
    layout += std::string(layout.empty() ? "" : ",") + "{\"type\":\"" +
              (type == MTMD_INPUT_CHUNK_TYPE_TEXT ? "text" : "image") +
              "\",\"first\":" + std::to_string(first) +
              ",\"rows\":" + std::to_string(ids.size() - first) +
              ",\"first_pos\":" + std::to_string(pos_at) +
              (type == MTMD_INPUT_CHUNK_TYPE_TEXT ? std::string() : "," + grid_of.back()) + "}";
    pos_at += static_cast<std::size_t>(mtmd_input_chunk_get_n_pos(chunk));
  }
  if (images != image_paths.size()) Die("the prompt does not hold one marker an image");

  llama_context* ctx = nullptr;
  llama_context_params cp = llama_context_default_params();
  if (score_text) {
    const auto need = static_cast<std::uint32_t>(std::max<std::size_t>(widest, text_batch));
    cp.n_ctx = static_cast<std::uint32_t>(ids.size());
    cp.n_batch = need;
    cp.n_ubatch = need;  // each image's rows in one non-causal ubatch
    cp.n_seq_max = 1;
    cp.flash_attn_type = flash_of(flash);
    cp.no_perf = true;
    ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) Die("cannot create a context");
  }

  std::FILE* rows = score_text ? std::fopen((out_dir + "/rows.jsonl").c_str(), "w") : nullptr;
  if (score_text && rows == nullptr) Die("cannot write rows.jsonl");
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
  std::size_t row_at = 0;  // the prompt's rows decoded (n_past is their positions)
  std::size_t image = 0;
  llama_batch_ext* batch = score_text ? llama_batch_ext_init(ctx) : nullptr;
  for (std::size_t c = 0; c < n_chunks; ++c) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
    if (const auto kind = mtmd_input_chunk_get_type(chunk); kind == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      const std::size_t n = mtmd_input_chunk_get_n_tokens(chunk);
      if (mtmd_encode_chunk(mctx, chunk) != 0) Die("mtmd_encode_chunk failed");
      const float* out = mtmd_get_output_embd(mctx);
      embd.assign(out, out + n * static_cast<std::size_t>(n_embd));
      WriteBytes(out_dir + "/embd." + std::to_string(image++) + ".f32", embd.data(),
                 embd.size() * sizeof(float));
      if (score_text) {
        llama_pos next = 0;
        if (mtmd_helper_decode_image_chunk(mctx, ctx, chunk, embd.data(), n_past, 0,
                                           static_cast<int32_t>(n), &next, nullptr, nullptr) != 0)
          Die("mtmd_helper_decode_image_chunk failed");
        if (next != n_past + mtmd_input_chunk_get_n_pos(chunk))
          Die("the image moved n_past by other than its n_pos");
        n_past = next;
      }
      row_at += n;
      continue;
    }
    if (!score_text) continue;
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
        const auto p = row_at + j + 1;  // the row it scores
        if (p >= ids.size() || !text_row[p]) continue;
        score(llama_get_logits_ith(ctx, idx[j]), p);
      }
      n_past += static_cast<llama_pos>(count);
      row_at += count;
    }
  }
  if (rows != nullptr) std::fclose(rows);
  if (score_text) WriteBytes(out_dir + "/ids.i32", ids.data(), ids.size() * sizeof(llama_token));
  std::printf(
      "{\"scored_text\":%s,\"n_ctx\":%u,\"n_batch\":%u,\"n_ubatch\":%u,\"text_batch\":%d,"
      "\"flash_attn\":\"%s\",\"encoder_flash_attn\":\"%s\",\"encoder_gpu\":\"%s\","
      "\"n_gpu_layers\":-1,\"n_vocab\":%d,\"n_embd\":%d,\"placeholder\":\"%s\","
      "\"placeholder_id\":%d,\"images\":%zu,\"non_causal\":%s,"
      "\"scored\":%zu,\"log_softmax\":\"float64\",\"chunks\":[%s]}\n",
      score_text ? "true" : "false", score_text ? llama_n_ctx(ctx) : 0U,
      score_text ? cp.n_batch : 0U, score_text ? cp.n_ubatch : 0U, text_batch, flash.c_str(),
      encoder_flash.c_str(), encoder_gpu.c_str(), n_vocab, n_embd, placeholder.c_str(),
      placeholder_id, images, non_causal ? "true" : "false", scored, layout.c_str());
  if (batch != nullptr) llama_batch_ext_free(batch);
  mtmd_input_chunks_free(chunks);
  for (auto& w : wrappers) mtmd_bitmap_free(w.bitmap);
  mtmd_free(mctx);
  if (ctx != nullptr) llama_free(ctx);
  llama_model_free(model);
  return 0;
}
