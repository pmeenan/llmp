// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
//
// Rows of one GGUF tensor dequantized by PrismML's llama.cpp fork's own GGML
// (its gguf reader and its type traits' to_float), for the C9 comparison of
// PQ2_0 and Q2_0 decoders. Usage:
//   prism_dequant FILE.gguf TENSOR FIRST_ROW ROWS OUT.f32
// Writes ROWS * ne[0] little-endian float32 values to OUT and one JSON line
// (type id, name, block size, type size, ne) to stdout.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ggml.h"
#include "gguf.h"

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: %s FILE TENSOR FIRST_ROW ROWS OUT\n", argv[0]);
    return 2;
  }
  ggml_context* ctx = nullptr;
  gguf_init_params params{.no_alloc = true, .ctx = &ctx};
  gguf_context* g = gguf_init_from_file(argv[1], params);
  if (g == nullptr) {
    std::fprintf(stderr, "cannot read %s\n", argv[1]);
    return 1;
  }
  const int64_t id = gguf_find_tensor(g, argv[2]);
  if (id < 0) {
    std::fprintf(stderr, "no tensor %s\n", argv[2]);
    return 1;
  }
  const ggml_type type = gguf_get_tensor_type(g, id);
  const ggml_tensor* t = ggml_get_tensor(ctx, argv[2]);
  const uint64_t first = std::strtoull(argv[3], nullptr, 10);
  const uint64_t rows = std::strtoull(argv[4], nullptr, 10);
  const int64_t ne0 = t->ne[0];
  const uint64_t row_bytes = ggml_row_size(type, ne0);
  const uint64_t offset =
      gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id) + first * row_bytes;
  const ggml_type_traits* traits = ggml_get_type_traits(type);
  if (traits == nullptr || traits->to_float == nullptr) {
    std::fprintf(stderr, "no to_float\n");
    return 1;
  }
  std::vector<uint8_t> raw(rows * row_bytes);
  FILE* f = std::fopen(argv[1], "rb");
  if (f == nullptr || std::fseek(f, static_cast<long>(offset), SEEK_SET) != 0 ||
      std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
    std::fprintf(stderr, "short read\n");
    return 1;
  }
  std::fclose(f);
  std::vector<float> out(rows * ne0);
  traits->to_float(raw.data(), out.data(), static_cast<int64_t>(out.size()));
  FILE* o = std::fopen(argv[5], "wb");
  std::fwrite(out.data(), sizeof(float), out.size(), o);
  std::fclose(o);
  std::printf(
      "{\"type\": %d, \"type_name\": \"%s\", \"blck_size\": %lld, \"type_size\": %zu, \"ne\": "
      "[%lld, %lld]}\n",
      static_cast<int>(type), ggml_type_name(type), static_cast<long long>(ggml_blck_size(type)),
      ggml_type_size(type), static_cast<long long>(ne0), static_cast<long long>(t->ne[1]));
  gguf_free(g);
  return 0;
}
