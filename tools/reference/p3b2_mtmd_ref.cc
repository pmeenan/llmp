// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Slice P3b-2-VISION reference helper (Pixtral and Llama 4 Scout): encodes one
// or more images with llama.cpp mtmd (supporting multi-tile projectors like
// Llama 4 where one image yields multiple image chunks), writes each chunk's
// F32 [rows, n_embd] embeddings to OUT/embd.<chunk_idx>.f32, and prints the
// chunk layout as JSON on the final line of stdout.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

[[noreturn]] void Die(const std::string& what) {
  std::fprintf(stderr, "p3b2_mtmd_ref: %s\n", what.c_str());
  std::exit(2);
}

void WriteBytes(const std::string& path, const void* data, std::size_t bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) Die("cannot write " + path);
  if (bytes != 0 && std::fwrite(data, 1, bytes, f) != bytes) Die("short write " + path);
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, mmproj_path, out_dir, encoder_flash = "auto", encoder_gpu = "on";
  std::vector<std::string> image_paths;
  int n_embd_arg = 0;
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
    else if (a == "--out-dir")
      out_dir = value();
    else if (a == "--encoder-flash-attn")
      encoder_flash = value();
    else if (a == "--encoder-gpu")
      encoder_gpu = value();
    else if (a == "--n-embd")
      n_embd_arg = std::atoi(value().c_str());
    else
      Die("unknown argument " + a);
  }
  if (model_path.empty() || mmproj_path.empty() || image_paths.empty() || out_dir.empty())
    Die("usage: --model GGUF --mmproj GGUF --image FILE... --out-dir DIR [--n-embd N]");

  const auto flash_of = [](const std::string& f) {
    return f == "on"    ? LLAMA_FLASH_ATTN_TYPE_ENABLED
           : f == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
  };

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;  // encoder-only: skip loading 70 GB of LLM weights
  llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
  if (model == nullptr) Die("cannot load " + model_path);
  const int n_embd = n_embd_arg > 0 ? n_embd_arg : llama_model_n_embd_inp(model);
  if (n_embd <= 0) Die("n_embd is 0; pass --n-embd");

  mtmd_context_params mparams = mtmd_context_params_default();
  mparams.use_gpu = encoder_gpu == "on";
  mparams.print_timings = false;
  mparams.warmup = false;
  mparams.flash_attn_type = flash_of(encoder_flash);
  mtmd_context* mctx = mtmd_init_from_file(mmproj_path.c_str(), model, mparams);
  if (mctx == nullptr) Die("cannot load " + mmproj_path);

  std::string layout;
  std::size_t out_idx = 0;
  for (std::size_t img_i = 0; img_i < image_paths.size(); ++img_i) {
    auto wrapper = mtmd_helper_bitmap_init_from_file(mctx, image_paths[img_i].c_str(), false,
                                                     mtmd_helper_init_opt_default());
    if (wrapper.bitmap == nullptr) Die("cannot read " + image_paths[img_i]);
    const mtmd_bitmap* bm = wrapper.bitmap;
    const std::string prompt = mtmd_default_marker();
    mtmd_input_text text{.text = prompt.c_str(),
                         .text_len = prompt.size(),
                         .add_special = false,
                         .parse_special = true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    if (const int32_t r = mtmd_tokenize(mctx, chunks, &text, &bm, 1); r != 0)
      Die("mtmd_tokenize: " + std::to_string(r));

    std::size_t img_chunks = 0;
    std::size_t img_rows = 0;
    std::string chunk_list;
    const std::size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (std::size_t c = 0; c < n_chunks; ++c) {
      const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
      if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
      const std::size_t n = mtmd_input_chunk_get_n_tokens(chunk);
      const bool non_causal = mtmd_decode_use_non_causal(mctx, chunk);
      if (mtmd_encode_chunk(mctx, chunk) != 0) Die("mtmd_encode_chunk failed");
      const float* embd = mtmd_get_output_embd(mctx);
      WriteBytes(out_dir + "/embd." + std::to_string(out_idx) + ".f32", embd,
                 n * static_cast<std::size_t>(n_embd) * sizeof(float));
      chunk_list += std::string(chunk_list.empty() ? "" : ",") + "{\"file\":\"embd." +
                    std::to_string(out_idx) + ".f32\",\"rows\":" + std::to_string(n) +
                    ",\"non_causal\":" + (non_causal ? "true" : "false") + "}";
      ++out_idx;
      ++img_chunks;
      img_rows += n;
    }
    layout += std::string(layout.empty() ? "" : ",") + "{\"image\":" + std::to_string(img_i) +
              ",\"chunks\":[" + chunk_list + "],\"total_rows\":" + std::to_string(img_rows) +
              ",\"num_chunks\":" + std::to_string(img_chunks) + "}";
    mtmd_input_chunks_free(chunks);
  }

  std::printf("{\"n_embd\":%d,\"encoder_flash\":\"%s\",\"encoder_gpu\":\"%s\",\"images\":[%s]}\n",
              n_embd, encoder_flash.c_str(), encoder_gpu.c_str(), layout.c_str());
  mtmd_free(mctx);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
