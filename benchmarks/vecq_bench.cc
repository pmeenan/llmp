// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// llmp.vecq's launch configurations on DeepSeek V4 Flash's product
// shapes (kernels/ggml/vecq.h), for choosing its defaults: each
// configuration's time per launch and the weight bytes it streams per
// second. Weights and activations are random bytes (the time does not
// depend on the values); each launch reads other experts (routed) or
// another copy of the matrix (dense), so the L2 cache holds none of it.
// Needs a CUDA device and about 6 GB.
//
//   llmp_vecq_bench [--launches N] [--overlap F] [--vmm on|off] [--only TEXT]
//   llmp_vecq_bench --sweep 1 [--launches N] [--shapes KxN,...] [--types NAME,...]
//
// --overlap: in a multi-token routed case, the fraction of each later
// token's experts taken from the token before it (a verify's neighbouring
// tokens share some experts). --vmm on: the weights in device VMM as the
// paged node maps them (a 2 MiB backing each 2 MiB) instead of cudaMalloc.
// --only: the cases whose name contains TEXT. --sweep: every encoding's
// dense products at 1 to 8 columns, the default schedule against GGML's
// ordinary MMVQ (vecq_upstream.cu) on the same Q8_1 activations, one line
// each: `sweep TYPE KxN cols default_us upstream_us`, and for the gated
// product `sweepglu TYPE KxN cols default_us 2x_upstream_us` (GGML's two
// products; its GLU kernel not counted, but timed apart once a shape and
// column count: `sweepswiglu KxN cols upstream_us`, GGML's SwiGLU of two
// F32 [N, cols] products). --shapes: the sweep's K x N shapes (default
// 4096x4096,2560x10240); --types: only these GGML type names (default all).
//
//   llmp_vecq_bench --i16 1 [--launches N] [--shapes KxN,...] [--cols A-B]
//
// --i16: Q8_0 dense products at the given column range (default 1-16), one
// line each: `i16 KxN cols vecq_default_us vecq_best_us vecq_best_variant
// upstream_us i16_dot_us i16_prepare_dot_us f32_vector_us`: llmp.vecq's
// default and fastest schedule (Q8_1 activations), GGML's MMVQ, the
// explicit block32 signed-16 recipe (kernels/decode/i16_products.h) without
// and with its activation preparation, and the exact F32 decode vector
// (rows up to 16 only), then the I16 dot at each schedule; each time the median of five
// batches (`pRoN=us`: R rows a pass, N outputs a block; `pRk=us`: the packed
// form for K at most 1,024, R rows a pass). Weights are random, a fresh copy
// each launch. `mismatches` counts the default and every schedule
// whose output bytes differ from Dot<1> run one row at a time, on the normal
// activations and again on ones with planted raw-F32 fallback blocks.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "format/tensor_format.h"
#include "ggml.h"
#include "kernels/decode/i16_products.h"
#include "kernels/decode/products.h"
#include "kernels/ggml/vecq.h"
#include "vecq_upstream.h"

namespace {

namespace kg = llmp::kernels::ggml;

bool Ok(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::println(stderr, "{}: {}", what, cudaGetErrorString(e));
    return false;
  }
  return true;
}

bool Ok(CUresult e, const char* what) {
  if (e != CUDA_SUCCESS) {
    const char* text = nullptr;
    (void)cuGetErrorString(e, &text);
    std::println(stderr, "{}: {}", what, text != nullptr ? text : "?");
    return false;
  }
  return true;
}

// Device memory as the paged node maps it (D-081): a reserved range with a
// separate 2 MiB backing mapped at each 2 MiB.
constexpr std::size_t kExtent = std::size_t{2} << 20U;
bool VmmAlloc(void** out, std::size_t bytes) {
  const std::size_t size = (bytes + kExtent - 1) / kExtent * kExtent;
  CUdeviceptr base = 0;
  if (!Ok(cuMemAddressReserve(&base, size, kExtent, 0, 0), "reserve")) {
    return false;
  }
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  for (std::size_t at = 0; at < size; at += kExtent) {
    CUmemGenericAllocationHandle h = 0;
    if (!Ok(cuMemCreate(&h, kExtent, &prop, 0), "create") ||
        !Ok(cuMemMap(base + at, kExtent, 0, h, 0), "map")) {
      return false;
    }
    (void)cuMemRelease(h);
  }
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (!Ok(cuMemSetAccess(base, size, &access, 1), "access")) {
    return false;
  }
  *out = reinterpret_cast<void*>(base);  // NOLINT(performance-no-int-to-ptr)
  return true;
}

struct Case {
  std::string name;
  ggml_type type;
  int k;
  int n;
  bool routed;
  int tokens;
  bool glu;
  bool per_slot;
  double upstream_us;  // GGML's MMVQ on the same product (the model's profile), or 0
};

constexpr int kExperts = 256;
constexpr int kUsed = 6;
constexpr int kDenseCopies = 16;
constexpr int kQ8Block = 36;

std::size_t U(std::int64_t v) { return static_cast<std::size_t>(v); }

std::int64_t RowBytes(ggml_type type, int k) {
  return static_cast<std::int64_t>(ggml_row_size(type, k));
}

bool Sweep(int launches, std::span<const std::pair<int, int>> shapes, std::string_view only_types,
           cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
  const ggml_type all_types[] = {
      GGML_TYPE_Q4_0,    GGML_TYPE_Q4_1,   GGML_TYPE_Q5_0,  GGML_TYPE_Q5_1,    GGML_TYPE_Q8_0,
      GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K,   GGML_TYPE_Q4_K,  GGML_TYPE_Q5_K,    GGML_TYPE_Q6_K,
      GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
      GGML_TYPE_IQ4_NL,  GGML_TYPE_IQ4_XS, GGML_TYPE_MXFP4};
  std::vector<ggml_type> types;
  for (const ggml_type type : all_types) {
    const std::string_view name = ggml_type_name(type);
    bool listed = only_types.empty();
    for (std::string_view rest = only_types; !listed && !rest.empty();) {
      const auto comma = rest.find(',');
      listed = rest.substr(0, comma) == name;
      rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    }
    if (listed) types.push_back(type);
  }
  std::mt19937 rng(7);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<int> byte(0, 255);
  for (const auto [k, n] : shapes) {
    const int k_padded = (k + 511) / 512 * 512;
    const int y_row = k_padded / 32;
    void* y = nullptr;
    float* dst = nullptr;
    const std::size_t y_bytes = U(y_row) * U(kQ8Block) * 8U;
    if (!Ok(cudaMalloc(&y, y_bytes), "y") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&dst), sizeof(float) * U(n) * 8U), "dst")) {
      return false;
    }
    {
      std::vector<unsigned char> host(y_bytes);
      for (std::size_t i = 0; i < host.size(); ++i) {
        int value = byte(rng) % 16;
        if (i % kQ8Block < 4) value = i % 2 == 0 ? 0 : 0x20;
        host[i] = static_cast<unsigned char>(value);
      }
      if (!Ok(cudaMemcpy(y, host.data(), host.size(), cudaMemcpyHostToDevice), "y")) return false;
    }
    {
      // The decomposition's SwiGLU, whatever the weights' encoding.
      float* glu = nullptr;
      const std::size_t plane = U(n) * 8U;
      if (!Ok(cudaMalloc(reinterpret_cast<void**>(&glu), sizeof(float) * plane * 3U), "glu") ||
          !Ok(cudaMemset(glu, 0, sizeof(float) * plane * 3U), "glu")) {
        return false;
      }
      for (int columns = 1; columns <= 8; ++columns) {
        const auto launch = [&] {
          return llmp::benchmarks::vecq::UpstreamSwiGlu(glu, glu + plane, glu + (2 * plane), n,
                                                        columns, stream);
        };
        float ms = 0;
        if (!launch() || !Ok(cudaStreamSynchronize(stream), "warm-up") ||
            !Ok(cudaEventRecord(start, stream), "record")) {
          return false;
        }
        for (int l = 0; l < launches; ++l) (void)launch();
        if (!Ok(cudaEventRecord(stop, stream), "record") ||
            !Ok(cudaEventSynchronize(stop), "sync") ||
            !Ok(cudaEventElapsedTime(&ms, start, stop), "elapsed")) {
          return false;
        }
        std::println("sweepswiglu {}x{} {} {:.2f}", k, n, columns, 1000.0 * ms / launches);
      }
      cudaFree(glu);
    }
    for (const ggml_type type : types) {
      const std::int64_t row = RowBytes(type, k);
      const std::int64_t matrix = row * n;
      const std::size_t weight_bytes = U(matrix) * U(kDenseCopies);
      void* w = nullptr;
      if (!Ok(cudaMalloc(&w, weight_bytes), "weights")) return false;
      {
        std::vector<unsigned char> host(1U << 24U);
        for (unsigned char& b : host) b = static_cast<unsigned char>(byte(rng));
        for (std::size_t at = 0; at < weight_bytes; at += host.size()) {
          const std::size_t m = std::min(host.size(), weight_bytes - at);
          if (!Ok(cudaMemcpy(static_cast<char*>(w) + at, host.data(), m, cudaMemcpyHostToDevice),
                  "fill")) {
            return false;
          }
        }
      }
      for (int columns = 1; columns <= 8; ++columns) {
        const auto describe = [&](int l) {
          kg::VecQDesc d;
          d.w = static_cast<const char*>(w) + ((l % kDenseCopies) * matrix);
          d.y = y;
          d.dst = dst;
          d.ncols_x = k;
          d.nrows = n;
          d.stride_row = static_cast<int>(row / static_cast<std::int64_t>(ggml_type_size(type)));
          d.stride_expert = d.stride_row * n;
          d.y_token = y_row;
          d.tokens = columns;
          d.dst_token = n;
          return d;
        };
        // -1: not taken.
        const auto timed = [&](auto&& launch) -> double {
          if (!launch(0) || !Ok(cudaStreamSynchronize(stream), "warm-up")) return -1.0;
          if (!Ok(cudaEventRecord(start, stream), "record")) return -1.0;
          for (int l = 0; l < launches; ++l) (void)launch(l);
          float ms = 0;
          if (!Ok(cudaEventRecord(stop, stream), "record") ||
              !Ok(cudaEventSynchronize(stop), "sync") ||
              !Ok(cudaEventElapsedTime(&ms, start, stop), "elapsed")) {
            return -1.0;
          }
          return 1000.0 * ms / launches;
        };
        const auto vecq = [&](int variant) {
          return timed([&](int l) { return kg::LaunchVecQ(type, describe(l), variant, stream); });
        };
        const double fallback = vecq(-1);
        const double upstream = timed([&](int l) {
          return llmp::benchmarks::vecq::UpstreamMmvq(
              type, static_cast<const char*>(w) + ((l % kDenseCopies) * matrix), y, dst, k, n,
              columns, stream);
        });
        std::println("sweep {} {}x{} {} {:.2f} {:.2f}", ggml_type_name(type), k, n, columns,
                     fallback, upstream);
        // The gated product: llmp.vecq's fused GLU (gate weights another
        // copy) against GGML's MMVQ twice (the GLU itself not counted).
        const auto glu = [&](int variant) {
          return timed([&](int l) {
            kg::VecQDesc d = describe(l);
            d.g = static_cast<const char*>(w) + (((l + 1) % kDenseCopies) * matrix);
            d.glu = 2;
            d.limit = 10.0f;
            return kg::LaunchVecQ(type, d, variant, stream);
          });
        };
        std::println("sweepglu {} {}x{} {} {:.2f} {:.2f}", ggml_type_name(type), k, n, columns,
                     glu(-1), 2 * upstream);
      }
      cudaFree(w);
    }
    cudaFree(y);
    cudaFree(dst);
  }
  return true;
}

// Q8_0 dense products: llmp.vecq, GGML's MMVQ, the I16 recipe and the exact
// F32 vector (see the header comment's --i16).
bool SweepI16(int launches, std::span<const std::pair<int, int>> shapes, int first_cols,
              int last_cols, cudaStream_t stream, cudaEvent_t start, cudaEvent_t stop) {
  namespace d = llmp::kernels::decode;
  std::mt19937 rng(11);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<int> byte(0, 255);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  constexpr int kMaxCols = 16;
  // The median of five timed batches of `launches` launches each.
  const auto timed = [&](auto&& launch) -> double {
    if (!launch(0) || !Ok(cudaStreamSynchronize(stream), "warm-up")) return -1.0;
    std::array<double, 5> batches{};
    for (double& batch : batches) {
      if (!Ok(cudaEventRecord(start, stream), "record")) return -1.0;
      for (int l = 0; l < launches; ++l) (void)launch(l);
      float ms = 0;
      if (!Ok(cudaEventRecord(stop, stream), "record") || !Ok(cudaEventSynchronize(stop), "sync") ||
          !Ok(cudaEventElapsedTime(&ms, start, stop), "elapsed")) {
        return -1.0;
      }
      batch = 1000.0 * ms / launches;
    }
    std::ranges::sort(batches);
    return batches[2];
  };
  for (const auto [k, n] : shapes) {
    if (k % 32 != 0) {
      std::println(stderr, "--i16: K {} is not whole Q8_0 blocks", k);
      return false;
    }
    const int k_padded = (k + 511) / 512 * 512;
    const int y_row = k_padded / 32;
    void* y = nullptr;
    float* x = nullptr;
    float* dst = nullptr;
    void* prepared = nullptr;
    const std::size_t y_bytes = U(y_row) * U(kQ8Block) * U(kMaxCols);
    const std::size_t prepared_bytes = U(k / 32) * U(kMaxCols) * sizeof(d::i16::I16Block);
    if (!Ok(cudaMalloc(&y, y_bytes), "y") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&x), sizeof(float) * U(k) * U(kMaxCols)), "x") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&dst), sizeof(float) * U(n) * U(kMaxCols)),
            "dst") ||
        !Ok(cudaMalloc(&prepared, prepared_bytes), "prepared")) {
      return false;
    }
    {
      std::vector<unsigned char> host(y_bytes);
      for (std::size_t i = 0; i < host.size(); ++i) {
        int value = byte(rng) % 16;
        if (i % kQ8Block < 4) value = i % 2 == 0 ? 0 : 0x20;
        host[i] = static_cast<unsigned char>(value);
      }
      std::vector<float> xs(U(k) * U(kMaxCols));
      for (float& v : xs) v = normal(rng);
      if (!Ok(cudaMemcpy(y, host.data(), host.size(), cudaMemcpyHostToDevice), "y") ||
          !Ok(cudaMemcpy(x, xs.data(), sizeof(float) * xs.size(), cudaMemcpyHostToDevice), "x")) {
        return false;
      }
    }
    const ggml_type type = GGML_TYPE_Q8_0;
    const std::int64_t row = RowBytes(type, k);
    const std::int64_t matrix = row * n;
    const std::size_t weight_bytes = U(matrix) * U(kDenseCopies);
    void* w = nullptr;
    if (!Ok(cudaMalloc(&w, weight_bytes), "weights")) return false;
    {
      // Q8_0 blocks with finite, moderate scales (the time does not depend on them).
      std::vector<unsigned char> host(U(matrix));
      for (std::size_t b = 0; b + 34 <= host.size(); b += 34) {
        const std::uint16_t scale =
            static_cast<std::uint16_t>(0x2000U + (static_cast<unsigned>(byte(rng)) % 0x0800U));
        host[b] = static_cast<unsigned char>(scale & 255U);
        host[b + 1] = static_cast<unsigned char>(scale >> 8U);
        for (std::size_t j = 2; j < 34; ++j) host[b + j] = static_cast<unsigned char>(byte(rng));
      }
      for (std::size_t at = 0; at < weight_bytes; at += host.size()) {
        if (!Ok(cudaMemcpy(static_cast<char*>(w) + at, host.data(), host.size(),
                           cudaMemcpyHostToDevice),
                "fill")) {
          return false;
        }
      }
    }
    llmp::format::TensorFormat format{};
    format.encoding = llmp::format::Encoding::kQ8_0;
    format.layout = llmp::format::Layout::kGgmlBlocks;
    format.shape = llmp::format::ShapeOf(std::array<std::uint64_t, 2>{U(k), U(n)}).value();
    std::vector<d::DevicePart> parts(kDenseCopies);
    for (int c = 0; c < kDenseCopies; ++c) {
      parts[U(c)] = {.role = llmp::format::PartRole::kData,
                     .address = static_cast<const char*>(w) + (c * matrix),
                     .bytes = U(matrix)};
    }
    for (int columns = first_cols; columns <= last_cols; ++columns) {
      const auto describe = [&](int l) {
        kg::VecQDesc v;
        v.w = static_cast<const char*>(w) + ((l % kDenseCopies) * matrix);
        v.y = y;
        v.dst = dst;
        v.ncols_x = k;
        v.nrows = n;
        v.stride_row = static_cast<int>(row / static_cast<std::int64_t>(ggml_type_size(type)));
        v.stride_expert = v.stride_row * n;
        v.y_token = y_row;
        v.tokens = columns;
        v.dst_token = n;
        return v;
      };
      const auto product = [&](int l) {
        return d::Product{
            .weight = {.format = format, .parts = std::span(parts).subspan(U(l % kDenseCopies), 1)},
            .first = 0,
            .outputs = U(n),
            .x = x,
            .rows = U(columns),
            .x_stride = U(k),
            .y = dst,
            .y_stride = U(n)};
      };
      const double vecq_default =
          timed([&](int l) { return kg::LaunchVecQ(type, describe(l), -1, stream); });
      double vecq_best = -1.0;
      int best_variant = -1;
      for (int variant = 0; variant < 16; ++variant) {
        const double t =
            timed([&](int l) { return kg::LaunchVecQ(type, describe(l), variant, stream); });
        if (t > 0 && (vecq_best < 0 || t < vecq_best)) {
          vecq_best = t;
          best_variant = variant;
        }
      }
      const double upstream = timed([&](int l) {
        return llmp::benchmarks::vecq::UpstreamMmvq(
            type, static_cast<const char*>(w) + ((l % kDenseCopies) * matrix), y, dst, k, n,
            columns, stream);
      });
      const auto bytes = d::i16::WorkspaceBytes(product(0));
      if (!bytes || *bytes > prepared_bytes) {
        std::println(stderr, "i16 workspace: {}", bytes ? "too large" : bytes.error());
        return false;
      }
      if (const auto p = d::i16::RunPrepare({.x = x, .k = U(k), .rows = U(columns), .stride = U(k)},
                                            prepared, *bytes, stream);
          !p || !Ok(cudaStreamSynchronize(stream), "prepare")) {
        std::println(stderr, "i16 prepare: {}", p ? "" : p.error());
        return false;
      }
      const double i16_dot = timed([&](int l) {
        const auto s = d::i16::RunPrepared(product(l), prepared, *bytes, stream);
        if (!s) std::println(stderr, "i16 dot: {}", s.error());
        return s.has_value();
      });
      const double i16_full = timed([&](int l) {
        const auto s = d::i16::Run(product(l), prepared, *bytes, stream);
        if (!s) std::println(stderr, "i16: {}", s.error());
        return s.has_value();
      });
      const double vector =
          timed([&](int l) { return d::RunVector(product(l), stream).has_value(); });
      // One schedule's output bytes (cleared first, so an unwritten output never matches).
      const auto result = [&](d::i16::Schedule schedule) {
        std::vector<float> host(U(n) * U(columns));
        if (!Ok(cudaMemsetAsync(dst, 0xff, sizeof(float) * host.size(), stream), "clear") ||
            !d::i16::RunPrepared(product(0), prepared, *bytes, stream, schedule) ||
            !Ok(cudaMemcpyAsync(host.data(), dst, sizeof(float) * host.size(),
                                cudaMemcpyDeviceToHost, stream),
                "result") ||
            !Ok(cudaStreamSynchronize(stream), "result")) {
          host.clear();
        }
        return host;
      };
      // Dot<1>, one row at a time: the arithmetic every schedule must equal bit for bit.
      const auto dot1 = [&]() {
        std::vector<float> host(U(n) * U(columns));
        if (!Ok(cudaMemsetAsync(dst, 0xff, sizeof(float) * host.size(), stream), "clear")) {
          host.clear();
          return host;
        }
        for (int r = 0; r < columns; ++r) {
          auto one = product(0);
          one.x = x + (U(r) * U(k));
          one.rows = 1;
          one.y = dst + (U(r) * U(n));
          const auto* payload =
              static_cast<const char*>(prepared) + (U(r) * U(k / 32) * sizeof(d::i16::I16Block));
          if (!d::i16::RunPrepared(one, payload, U(k / 32) * sizeof(d::i16::I16Block), stream,
                                   {1, 1, false})) {
            host.clear();
            return host;
          }
        }
        if (!Ok(cudaMemcpyAsync(host.data(), dst, sizeof(float) * host.size(),
                                cudaMemcpyDeviceToHost, stream),
                "dot1") ||
            !Ok(cudaStreamSynchronize(stream), "dot1")) {
          host.clear();
        }
        return host;
      };
      std::vector<d::i16::Schedule> schedules;
      for (const unsigned pass : {1U, 2U, 4U, 8U, 16U}) {
        if (pass > 1 && pass / 2 >= static_cast<unsigned>(columns)) continue;
        for (const unsigned outs : {1U, 2U, 4U}) {
          if (outs == 4 && pass == 16) continue;
          schedules.push_back({pass, outs, false});
        }
        if (k <= 1024 && pass <= 4) schedules.push_back({pass, 0, true});
      }
      const auto name = [](d::i16::Schedule s) {
        return s.packed ? std::format("p{}k", s.rows_per_pass)
                        : std::format("p{}o{}", s.rows_per_pass, s.outputs_per_block);
      };
      // Bits: the default and every schedule against Dot<1>, on the normal
      // activations and on ones with planted raw-F32 fallback blocks.
      int mismatches = 0;
      std::string mismatched;
      std::vector<float> original(U(k) * U(columns));
      if (!Ok(cudaMemcpy(original.data(), x, sizeof(float) * original.size(),
                         cudaMemcpyDeviceToHost),
              "x"))
        return false;
      for (const bool planted : {false, true}) {
        if (planted) {
          std::vector<float> xs = original;
          for (int r = 0; r < columns; ++r)
            for (int b = r % 3; b < k / 32; b += 5)
              xs[(U(r) * U(k)) + (U(b) * 32U) + U((b + r) % 32)] = b % 2 ? 1.0e30f : 1.0e-31f;
          for (int r = 0; r < columns; ++r)
            for (int b = (r + 1) % 7; b < k / 32; b += 7)
              for (int j = 0; j < 32; ++j) xs[(U(r) * U(k)) + (U(b) * 32U) + U(j)] *= 1.0e-30f;
          if (!Ok(cudaMemcpy(x, xs.data(), sizeof(float) * xs.size(), cudaMemcpyHostToDevice),
                  "x") ||
              !d::i16::RunPrepare({.x = x, .k = U(k), .rows = U(columns), .stride = U(k)}, prepared,
                                  *bytes, stream)) {
            return false;
          }
        }
        const std::vector<float> reference = dot1();
        const auto compare = [&](d::i16::Schedule s) {
          if (const auto r = result(s);
              reference.empty() || r.empty() ||
              std::memcmp(r.data(), reference.data(), sizeof(float) * r.size()) != 0) {
            ++mismatches;
            mismatched += std::format(" {}{}", planted ? "planted:" : "", name(s));
          }
        };
        compare({});
        for (const auto s : schedules) compare(s);
      }
      // Restore the normal activations and their payload for the timings.
      if (!Ok(cudaMemcpy(x, original.data(), sizeof(float) * original.size(),
                         cudaMemcpyHostToDevice),
              "x") ||
          !d::i16::RunPrepare({.x = x, .k = U(k), .rows = U(columns), .stride = U(k)}, prepared,
                              *bytes, stream)) {
        return false;
      }
      std::string per_block;
      for (const auto s : schedules) {
        const double t = timed([&](int l) {
          return d::i16::RunPrepared(product(l), prepared, *bytes, stream, s).has_value();
        });
        per_block += std::format(" {}={:.2f}", name(s), t);
      }
      if (!mismatched.empty()) per_block += " mismatched:" + mismatched;
      std::println("i16 {}x{} {} {:.2f} {:.2f} {} {:.2f} {:.2f} {:.2f} {:.2f}{} mismatches={}", k,
                   n, columns, vecq_default, vecq_best, best_variant, upstream, i16_dot, i16_full,
                   vector, per_block, mismatches);
    }
    cudaFree(w);
    cudaFree(y);
    cudaFree(x);
    cudaFree(dst);
    cudaFree(prepared);
  }
  return true;
}

// Targeted routed MoE benchmark: compares llmp.vecq (default and best variant),
// upstream GGML mul_mat_vec_q / mul_mat_vec_q_moe (unfused & fused), and
// upstream GGML MMQ (Q8_1) on exact approved-model shapes at T=1,2,4,8,12.
bool SweepMoe(int launches, double overlap, cudaStream_t stream, cudaEvent_t start,
              cudaEvent_t stop) {
  struct MoeShape {
    const char* name;
    ggml_type type;
    int k, n, experts, used;
    bool glu, per_slot, biased;
  };
  const MoeShape moe_shapes[] = {
      {"gpt-oss-120b gate+up MXFP4", GGML_TYPE_MXFP4, 2880, 2880, 128, 4, true, false, true},
      {"gpt-oss-120b down MXFP4", GGML_TYPE_MXFP4, 2880, 2880, 128, 4, false, true, true},
      {"llama4-scout gate+up Q4_K", GGML_TYPE_Q4_K, 5120, 8192, 16, 1, true, false, false},
      {"llama4-scout down Q4_K", GGML_TYPE_Q4_K, 8192, 5120, 16, 1, false, true, false},
      {"muse-30b gate+up Q4_K", GGML_TYPE_Q4_K, 3072, 768, 128, 8, true, false, false},
      {"muse-30b down Q4_K", GGML_TYPE_Q4_K, 768, 3072, 128, 8, false, true, false},
      {"glm47 gate+up MXFP4", GGML_TYPE_MXFP4, 2048, 1536, 64, 4, true, false, false},
      {"glm47 down MXFP4", GGML_TYPE_MXFP4, 1536, 2048, 64, 4, false, true, false},
      {"glm47 gate+up Q8_0", GGML_TYPE_Q8_0, 2048, 1536, 64, 4, true, false, false},
      {"glm47 down Q8_0", GGML_TYPE_Q8_0, 1536, 2048, 64, 4, false, true, false},
  };
  std::mt19937 rng(19);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<int> byte(0, 255);
  std::uniform_real_distribution<double> coin(0.0, 1.0);
  const auto timed = [&](auto&& launch) -> double {
    if (!launch(0) || !Ok(cudaStreamSynchronize(stream), "warm-up")) return -1.0;
    if (!Ok(cudaEventRecord(start, stream), "record")) return -1.0;
    for (int l = 0; l < launches; ++l) (void)launch(l);
    float ms = 0;
    if (!Ok(cudaEventRecord(stop, stream), "record") || !Ok(cudaEventSynchronize(stop), "sync") ||
        !Ok(cudaEventElapsedTime(&ms, start, stop), "elapsed")) {
      return -1.0;
    }
    return 1000.0 * ms / launches;
  };
  for (const MoeShape& s : moe_shapes) {
    const std::int64_t row = RowBytes(s.type, s.k);
    const std::int64_t matrix = row * s.n;
    const std::size_t w_bytes = U(matrix) * U(s.experts);
    const int max_t = 12;
    const int k_padded = (s.k + 511) / 512 * 512;
    const int y_row = k_padded / 32;
    const int max_rows = (s.per_slot ? s.used : 1) * max_t;
    void *w = nullptr, *g = nullptr, *y = nullptr;
    float *x_f32 = nullptr, *dst = nullptr, *wb = nullptr, *gb = nullptr;
    std::int32_t* ids = nullptr;
    if (!Ok(cudaMalloc(&w, w_bytes), "w") || (s.glu && !Ok(cudaMalloc(&g, w_bytes), "g")) ||
        !Ok(cudaMalloc(&y, U(y_row) * U(kQ8Block) * U(max_rows)), "y") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&x_f32), sizeof(float) * U(s.k) * U(max_rows)),
            "x") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&dst),
                       sizeof(float) * U(s.n) * U(s.used) * U(max_t)),
            "dst") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&ids),
                       sizeof(std::int32_t) * U(s.used) * U(max_t) * U(launches)),
            "ids") ||
        (s.biased &&
         (!Ok(cudaMalloc(reinterpret_cast<void**>(&wb), sizeof(float) * U(s.n) * U(s.experts)),
              "wb") ||
          !Ok(cudaMalloc(reinterpret_cast<void**>(&gb), sizeof(float) * U(s.n) * U(s.experts)),
              "gb")))) {
      return false;
    }
    {
      std::vector<unsigned char> host(1U << 24U);
      for (unsigned char& b : host) b = static_cast<unsigned char>(byte(rng));
      for (std::size_t at = 0; at < w_bytes; at += host.size()) {
        const std::size_t m = std::min(host.size(), w_bytes - at);
        if (!Ok(cudaMemcpy(static_cast<char*>(w) + at, host.data(), m, cudaMemcpyHostToDevice),
                "w") ||
            (g != nullptr &&
             !Ok(cudaMemcpy(static_cast<char*>(g) + at, host.data(), m, cudaMemcpyHostToDevice),
                 "g"))) {
          return false;
        }
      }
      if (!Ok(cudaMemset(x_f32, 0, sizeof(float) * U(s.k) * U(max_rows)), "x") ||
          !Ok(cudaMemset(y, 0, U(y_row) * U(kQ8Block) * U(max_rows)), "y") ||
          (s.biased && (!Ok(cudaMemset(wb, 0, sizeof(float) * U(s.n) * U(s.experts)), "wb") ||
                        !Ok(cudaMemset(gb, 0, sizeof(float) * U(s.n) * U(s.experts)), "gb")))) {
        return false;
      }
    }
    std::println("=== {} ({}x{}, E={}, U={}, overlap={:.2f}) ===", s.name, s.k, s.n, s.experts,
                 s.used, overlap);
    for (const int t : {1, 2, 4, 8, 12}) {
      std::vector<std::int32_t> all;
      std::uniform_int_distribution<int> expert(0, s.experts - 1);
      std::int64_t distinct = 0;
      for (int l = 0; l < launches; ++l) {
        std::vector<std::int32_t> prev, seen;
        for (int ti = 0; ti < t; ++ti) {
          std::vector<std::int32_t> mine;
          while (static_cast<int>(mine.size()) < s.used) {
            std::int32_t e = expert(rng);
            if (!prev.empty() && coin(rng) < overlap) e = prev[mine.size()];
            if (std::ranges::find(mine, e) == mine.end()) mine.push_back(e);
          }
          for (const std::int32_t e : mine)
            if (std::ranges::find(seen, e) == seen.end()) seen.push_back(e);
          all.insert(all.end(), mine.begin(), mine.end());
          prev = mine;
        }
        distinct += static_cast<std::int64_t>(seen.size());
      }
      if (!Ok(cudaMemcpy(ids, all.data(), all.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              "ids")) {
        return false;
      }
      const auto vecq_desc = [&](int l, bool with_glu) {
        kg::VecQDesc d;
        const std::int64_t blocks_row = row / static_cast<std::int64_t>(ggml_type_size(s.type));
        d.w = w;
        d.g = with_glu ? g : nullptr;
        d.y = y;
        d.ids = ids + (static_cast<std::ptrdiff_t>(l) * s.used * t);
        d.dst = dst;
        d.ncols_x = s.k;
        d.nrows = s.n;
        d.stride_row = static_cast<int>(blocks_row);
        d.stride_expert = static_cast<int>(blocks_row * s.n);
        d.y_token = s.per_slot ? y_row * s.used : y_row;
        d.y_slot = s.per_slot ? y_row : 0;
        d.ids_stride = s.used;
        d.used = s.used;
        d.tokens = t;
        d.dst_token = s.n * s.used;
        d.dst_slot = s.n;
        d.glu = with_glu ? 2 : 0;
        d.limit = 7.0f;
        return d;
      };
      const int q_rows = (s.per_slot ? s.used : 1) * t;
      double vecq_def = -1.0, vecq_best = -1.0;
      int best_v = -1;
      if (t * s.used <= 128 && t <= 12) {
        const auto run_vecq = [&](int v) {
          return timed([&](int l) {
            if (!llmp::benchmarks::vecq::UpstreamQuantizeQ8(x_f32, y, s.k, q_rows, stream))
              return false;
            if (s.glu && !s.biased && s.type != GGML_TYPE_MXFP4) {
              return kg::LaunchVecQ(s.type, vecq_desc(l, true), v, stream);
            }
            if (s.glu) {
              return kg::LaunchVecQ(s.type, vecq_desc(l, false), v, stream) &&
                     kg::LaunchVecQ(s.type, vecq_desc(l, false), v, stream);
            }
            return kg::LaunchVecQ(s.type, vecq_desc(l, false), v, stream);
          });
        };
        vecq_def = run_vecq(-1);
        for (int v : {0, 2, 4, 6, 7, 8, 9, 14, 15}) {
          const double tm = run_vecq(v);
          if (tm > 0 && (vecq_best < 0 || tm < vecq_best)) {
            vecq_best = tm;
            best_v = v;
          }
        }
      }
      double mmvq_fused = -1.0, mmvq_unfused = -1.0;
      if (t <= 8) {
        mmvq_fused = timed([&](int l) {
          return llmp::benchmarks::vecq::UpstreamMmvqMoe(
              s.type, w, s.glu ? g : nullptr, s.biased ? wb : nullptr,
              (s.biased && s.glu) ? gb : nullptr, s.glu ? (s.biased ? 5 : 2) : -1, 7.0f, x_f32,
              ids + (static_cast<std::ptrdiff_t>(l) * s.used * t), dst, s.k, s.n, s.experts, s.used,
              t, s.per_slot, stream);
        });
        mmvq_unfused = timed([&](int l) {
          const auto* idp = ids + (static_cast<std::ptrdiff_t>(l) * s.used * t);
          if (!llmp::benchmarks::vecq::UpstreamMmvqMoe(s.type, w, nullptr, nullptr, nullptr, -1,
                                                       0.0f, x_f32, idp, dst, s.k, s.n, s.experts,
                                                       s.used, t, s.per_slot, stream)) {
            return false;
          }
          if (s.glu) {
            return llmp::benchmarks::vecq::UpstreamMmvqMoe(
                s.type, g, nullptr, nullptr, nullptr, -1, 0.0f, x_f32, idp, dst, s.k, s.n,
                s.experts, s.used, t, s.per_slot, stream);
          }
          return true;
        });
      }
      const double mmq = timed([&](int l) {
        const auto* idp = ids + (static_cast<std::ptrdiff_t>(l) * s.used * t);
        if (!llmp::benchmarks::vecq::UpstreamMmqMoe(s.type, w, x_f32, idp, dst, s.k, s.n, s.experts,
                                                    s.used, t, s.per_slot, stream)) {
          return false;
        }
        if (s.glu) {
          return llmp::benchmarks::vecq::UpstreamMmqMoe(s.type, g, x_f32, idp, dst, s.k, s.n,
                                                        s.experts, s.used, t, s.per_slot, stream);
        }
        return true;
      });
      std::println(
          "  T={:2d} (dist={:4.1f}): vecq_def={:7.1f}  vecq_best={:7.1f}({})  mmvq_fused={:7.1f}  "
          "mmvq_unf={:7.1f}  mmq_q8={:7.1f} us",
          t, static_cast<double>(distinct) / launches, vecq_def, vecq_best,
          best_v >= 0 ? kg::VecQVariantName(best_v) : "-", mmvq_fused, mmvq_unfused, mmq);
    }
    cudaFree(w);
    if (g != nullptr) cudaFree(g);
    cudaFree(y);
    cudaFree(x_f32);
    cudaFree(dst);
    cudaFree(ids);
    if (wb != nullptr) cudaFree(wb);
    if (gb != nullptr) cudaFree(gb);
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  int launches = 64;
  double overlap = 0.25;
  bool vmm = false;
  std::string only;
  int spin = 0;
  bool sweep = false;
  bool i16 = false;
  bool moe = false;
  int first_cols = 1;
  int last_cols = 16;
  std::vector<std::pair<int, int>> shapes = {{4096, 4096}, {2560, 10240}};
  std::string types;
  const std::span args(argv, static_cast<std::size_t>(argc));
  for (std::size_t i = 1; i + 1 < args.size(); i += 2) {
    const std::string_view a = args[i];
    const std::string_view v = args[i + 1];
    if (a == "--launches") {
      std::from_chars(v.data(), v.data() + v.size(), launches);
    } else if (a == "--overlap") {
      overlap = std::stod(std::string(v));
    } else if (a == "--vmm") {
      vmm = v == "on";
    } else if (a == "--only") {
      only = v;
    } else if (a == "--spin") {
      std::from_chars(v.data(), v.data() + v.size(), spin);
    } else if (a == "--sweep") {
      sweep = v != "0";
    } else if (a == "--i16") {
      i16 = v != "0";
    } else if (a == "--moe") {
      moe = v != "0";
    } else if (a == "--cols") {
      const auto dash = v.find('-');
      std::from_chars(v.data(), v.data() + v.size(), first_cols);
      last_cols = first_cols;
      if (dash != std::string_view::npos) {
        std::from_chars(v.data() + dash + 1, v.data() + v.size(), last_cols);
      }
      first_cols = std::clamp(first_cols, 1, 16);
      last_cols = std::clamp(last_cols, first_cols, 16);
    } else if (a == "--types") {
      types = v;
    } else if (a == "--shapes") {
      shapes.clear();
      for (std::string_view rest = v; !rest.empty();) {
        const auto comma = rest.find(',');
        const std::string_view shape = rest.substr(0, comma);
        const auto x = shape.find('x');
        int k = 0, n = 0;
        if (x == std::string_view::npos ||
            std::from_chars(shape.data(), shape.data() + x, k).ec != std::errc{} ||
            std::from_chars(shape.data() + x + 1, shape.data() + shape.size(), n).ec !=
                std::errc{} ||
            k <= 0 || n <= 0) {
          std::println(stderr, "--shapes: KxN[,KxN...]");
          return 2;
        }
        shapes.emplace_back(k, n);
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
      }
    }
  }
  // CPU threads spinning meanwhile, as the paged node's lanes poll through
  // a request's steps.
  class Spinners {
   public:
    explicit Spinners(int n) {
      for (int s = 0; s < n; ++s) {
        threads_.emplace_back([this] {
          std::uint64_t count = 0;
          while (!stop_.load(std::memory_order_relaxed)) {
            ++count;
          }
          (void)count;
        });
      }
    }
    Spinners(const Spinners&) = delete;
    Spinners& operator=(const Spinners&) = delete;
    Spinners(Spinners&&) = delete;
    Spinners& operator=(Spinners&&) = delete;
    ~Spinners() {
      stop_ = true;
      for (std::thread& t : threads_) {
        t.join();
      }
    }

   private:
    std::atomic<bool> stop_{false};
    std::vector<std::thread> threads_;
  };
  const Spinners spinners(spin);
  const std::vector<Case> cases = {
      {"routed gate+up IQ2_XS 4096x2048, 1 token", GGML_TYPE_IQ2_XS, 4096, 2048, true, 1, true,
       false, 151.8},
      {"routed down IQ3_XXS 2048x4096, 1 token", GGML_TYPE_IQ3_XXS, 2048, 4096, true, 1, false,
       true, 101.7},
      {"routed gate+up IQ2_XS 4096x2048, 4 tokens", GGML_TYPE_IQ2_XS, 4096, 2048, true, 4, true,
       false, 496.5},
      {"routed down IQ3_XXS 2048x4096, 4 tokens", GGML_TYPE_IQ3_XXS, 2048, 4096, true, 4, false,
       true, 356.0},
      {"routed gate+up MXFP4 4096x2048, 3 tokens", GGML_TYPE_MXFP4, 4096, 2048, true, 3, true,
       false, 0},
      // The community IQ2_XXS GGUF's routed experts, alone and a wave's four.
      {"routed gate+up IQ2_XXS 4096x2048, 1 token", GGML_TYPE_IQ2_XXS, 4096, 2048, true, 1, true,
       false, 0},
      {"routed gate+up IQ2_XXS 4096x2048, 4 tokens", GGML_TYPE_IQ2_XXS, 4096, 2048, true, 4, true,
       false, 0},
      {"routed down Q2_K 2048x4096, 1 token", GGML_TYPE_Q2_K, 2048, 4096, true, 1, false, true, 0},
      {"routed down Q2_K 2048x4096, 4 tokens", GGML_TYPE_Q2_K, 2048, 4096, true, 4, false, true, 0},
      {"shared gate+up Q5_K 4096x2048, 1 token", GGML_TYPE_Q5_K, 4096, 2048, false, 1, true, false,
       59.7},
      {"shared down Q6_K 2048x4096, 1 token", GGML_TYPE_Q6_K, 2048, 4096, false, 1, false, false,
       35.9},
      {"shared gate+up Q5_K 4096x2048, 4 tokens", GGML_TYPE_Q5_K, 4096, 2048, false, 4, true, false,
       67.4},
      {"dense Q8_0 1024x32768, 1 token", GGML_TYPE_Q8_0, 1024, 32768, false, 1, false, false,
       172.9},
      {"dense Q8_0 8192x4096, 1 token", GGML_TYPE_Q8_0, 8192, 4096, false, 1, false, false, 159.8},
      {"dense Q8_0 4096x1024, 1 token", GGML_TYPE_Q8_0, 4096, 1024, false, 1, false, false, 26.9},
      {"dense Q8_0 4096x512, 1 token", GGML_TYPE_Q8_0, 4096, 512, false, 1, false, false, 13.6},
      {"dense Q8_0 4096x256, 1 token", GGML_TYPE_Q8_0, 4096, 256, false, 1, false, false, 8.7},
      {"dense Q8_0 1024x8192, 1 token", GGML_TYPE_Q8_0, 1024, 8192, false, 1, false, false, 43.9},
      {"dense Q5_K 4096x1024, 1 token", GGML_TYPE_Q5_K, 4096, 1024, false, 1, false, false, 19.1},
      {"head Q4_K 4096x129280, 1 token", GGML_TYPE_Q4_K, 4096, 129280, false, 1, false, false,
       1540.4},
      {"head Q4_K 4096x129280, 4 tokens", GGML_TYPE_Q4_K, 4096, 129280, false, 4, false, false,
       1580.8},
      {"dense Q8_0 1024x32768, 4 tokens", GGML_TYPE_Q8_0, 1024, 32768, false, 4, false, false,
       177.2},
      {"dense Q8_0 8192x4096, 4 tokens", GGML_TYPE_Q8_0, 8192, 4096, false, 4, false, false, 167.0},
      // Qwen3.8 Flash Next's UD-IQ3_XXS GGUF at decode (docs/experiments/qwen38-gguf/).
      {"qwen dense Q6_K 2560x10240, 1 token", GGML_TYPE_Q6_K, 2560, 10240, false, 1, false, false,
       0},
      {"qwen dense Q6_K 2560x6144, 1 token", GGML_TYPE_Q6_K, 2560, 6144, false, 1, false, false, 0},
      {"qwen dense Q6_K 6144x2560, 1 token", GGML_TYPE_Q6_K, 6144, 2560, false, 1, false, false, 0},
      {"qwen dense Q6_K 2560x12288, 1 token", GGML_TYPE_Q6_K, 2560, 12288, false, 1, false, false,
       0},
      {"qwen shared gate+up Q6_K 2560x640, 1 token", GGML_TYPE_Q6_K, 2560, 640, false, 1, true,
       false, 0},
      {"qwen head Q6_K 2560x248320, 1 token", GGML_TYPE_Q6_K, 2560, 248320, false, 1, false, false,
       0},
      {"qwen dense Q8_0 10240x320, 1 token", GGML_TYPE_Q8_0, 10240, 320, false, 1, false, false, 0},
      {"qwen dense Q8_0 320x10240, 1 token", GGML_TYPE_Q8_0, 320, 10240, false, 1, false, false, 0},
      {"qwen dense Q8_0 640x2560, 1 token", GGML_TYPE_Q8_0, 640, 2560, false, 1, false, false, 0},
      {"qwen routed gate+up IQ2_S 2560x640, 1 token", GGML_TYPE_IQ2_S, 2560, 640, true, 1, true,
       false, 0},
      {"qwen routed down IQ4_NL 640x2560, 1 token", GGML_TYPE_IQ4_NL, 640, 2560, true, 1, false,
       true, 0},
  };
  std::mt19937 rng(42);  // NOLINT(bugprone-random-generator-seed): reproducible
  std::uniform_int_distribution<int> byte(0, 255);
  cudaStream_t stream = nullptr;
  if (!Ok(cudaStreamCreate(&stream), "stream")) {
    return 1;
  }
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  if (!Ok(cudaEventCreate(&start), "event") || !Ok(cudaEventCreate(&stop), "event")) {
    return 1;
  }
  if (i16) {
    return SweepI16(launches, shapes, first_cols, last_cols, stream, start, stop) ? 0 : 1;
  }
  if (moe) {
    return SweepMoe(launches, overlap, stream, start, stop) ? 0 : 1;
  }
  if (sweep) {
    return Sweep(launches, shapes, types, stream, start, stop) ? 0 : 1;
  }
  std::println("launches {}, routed overlap {:.2f}", launches, overlap);
  if (vmm && (!Ok(cudaFree(nullptr), "context") || !Ok(cuInit(0), "driver"))) {
    return 1;
  }
  std::println("weights in {}", vmm ? "device VMM, a 2 MiB backing each 2 MiB" : "cudaMalloc");
  for (const Case& c : cases) {
    if (!only.empty() && !c.name.contains(only)) {
      continue;
    }
    const std::int64_t row = RowBytes(c.type, c.k);
    const std::int64_t matrix = row * c.n;
    const int copies = c.routed ? kExperts : kDenseCopies;
    const std::size_t weight_bytes = U(matrix) * U(copies);
    void* w = nullptr;
    void* g = nullptr;
    const auto alloc = [&](void** p) {
      return vmm ? VmmAlloc(p, weight_bytes) : Ok(cudaMalloc(p, weight_bytes), "weights");
    };
    if (!alloc(&w) || (c.glu && !alloc(&g))) {
      return 1;
    }
    // Random weights: every block's scale is some value; the kernels read
    // whatever bytes are there.
    {
      std::vector<unsigned char> host(1U << 24U);
      for (unsigned char& b : host) {
        b = static_cast<unsigned char>(byte(rng));
      }
      for (std::size_t at = 0; at < weight_bytes; at += host.size()) {
        const std::size_t n = std::min(host.size(), weight_bytes - at);
        if (!Ok(cudaMemcpy(static_cast<char*>(w) + at, host.data(), n, cudaMemcpyHostToDevice),
                "fill") ||
            (g != nullptr &&
             !Ok(cudaMemcpy(static_cast<char*>(g) + at, host.data(), n, cudaMemcpyHostToDevice),
                 "fill"))) {
          return 1;
        }
      }
    }
    const int k_padded = (c.k + 511) / 512 * 512;
    const int y_row = k_padded / 32;  // Q8_1 blocks a row
    const int rows = c.per_slot ? kUsed * c.tokens : c.tokens;
    void* y = nullptr;
    float* dst = nullptr;
    std::int32_t* ids = nullptr;
    const std::size_t y_bytes = U(y_row) * U(kQ8Block) * U(rows);
    const int slots = c.routed ? kUsed : 1;
    if (!Ok(cudaMalloc(&y, y_bytes), "y") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&dst),
                       sizeof(float) * U(c.n) * U(slots) * U(c.tokens)),
            "dst") ||
        !Ok(cudaMalloc(reinterpret_cast<void**>(&ids),
                       sizeof(std::int32_t) * U(kUsed) * U(c.tokens) * U(launches)),
            "ids")) {
      return 1;
    }
    {
      std::vector<unsigned char> host(y_bytes);
      for (std::size_t i = 0; i < host.size(); ++i) {
        // Small scales (half 0x2000-ish), small quants: no infinities.
        int value = byte(rng) % 16;
        if (i % kQ8Block < 4) {
          value = i % 2 == 0 ? 0 : 0x20;
        }
        host[i] = static_cast<unsigned char>(value);
      }
      if (!Ok(cudaMemcpy(y, host.data(), host.size(), cudaMemcpyHostToDevice), "y")) {
        return 1;
      }
      // Each launch's routing: distinct experts per token, a later token
      // taking `overlap` of its experts from the token before.
      std::vector<std::int32_t> all;
      std::uniform_int_distribution<int> expert(0, kExperts - 1);
      std::uniform_real_distribution<double> coin(0.0, 1.0);
      std::int64_t distinct = 0;
      for (int l = 0; l < launches; ++l) {
        std::vector<std::int32_t> prev;
        std::vector<std::int32_t> seen;
        for (int t = 0; t < c.tokens; ++t) {
          std::vector<std::int32_t> mine;
          while (static_cast<int>(mine.size()) < kUsed) {
            std::int32_t e = expert(rng);
            if (!prev.empty() && coin(rng) < overlap) {
              e = prev[static_cast<std::size_t>(mine.size())];
            }
            if (std::ranges::find(mine, e) == mine.end()) {
              mine.push_back(e);
            }
          }
          for (const std::int32_t e : mine) {
            if (std::ranges::find(seen, e) == seen.end()) {
              seen.push_back(e);
            }
          }
          all.insert(all.end(), mine.begin(), mine.end());
          prev = mine;
        }
        distinct += static_cast<std::int64_t>(seen.size());
      }
      if (!Ok(cudaMemcpy(ids, all.data(), all.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice),
              "ids")) {
        return 1;
      }
      const double per_launch_matrices = c.routed ? static_cast<double>(distinct) / launches : 1.0;
      const double bytes = per_launch_matrices * static_cast<double>(matrix) * (c.glu ? 2.0 : 1.0);
      std::println("{} (upstream {:.1f} us; {:.1f} distinct matrices a launch, {:.1f} MB)", c.name,
                   c.upstream_us, per_launch_matrices, bytes / 1e6);
      for (int v = -1; v < kg::VecQVariants(); ++v) {
        const auto describe = [&](int l) {
          kg::VecQDesc d;
          const std::int64_t blocks_row = row / static_cast<std::int64_t>(ggml_type_size(c.type));
          d.w = static_cast<const char*>(w) + (c.routed ? 0 : (l % copies) * matrix);
          d.g = g == nullptr ? nullptr
                             : static_cast<const char*>(g) + (c.routed ? 0 : (l % copies) * matrix);
          d.y = y;
          d.ids = c.routed ? ids + (static_cast<std::ptrdiff_t>(l) * kUsed * c.tokens) : nullptr;
          d.dst = dst;
          d.ncols_x = c.k;
          d.nrows = c.n;
          d.stride_row = static_cast<int>(blocks_row);
          d.stride_expert = static_cast<int>(blocks_row * c.n);
          d.y_token = c.per_slot ? y_row * kUsed : y_row;
          d.y_slot = c.per_slot ? y_row : 0;
          d.ids_stride = kUsed;
          d.used = c.routed ? kUsed : 1;
          d.tokens = c.tokens;
          d.dst_token = c.routed ? c.n * kUsed : c.n;
          d.dst_slot = c.routed ? c.n : 0;
          d.glu = c.glu ? 2 : 0;
          d.limit = 10.0f;
          return d;
        };
        if (!kg::LaunchVecQ(c.type, describe(0), v, stream)) {
          continue;
        }
        if (!Ok(cudaStreamSynchronize(stream), "warm-up")) {
          return 1;
        }
        if (!Ok(cudaEventRecord(start, stream), "record")) {
          return 1;
        }
        for (int l = 0; l < launches; ++l) {
          kg::LaunchVecQ(c.type, describe(l), v, stream);
        }
        if (!Ok(cudaEventRecord(stop, stream), "record") ||
            !Ok(cudaEventSynchronize(stop), "sync")) {
          return 1;
        }
        float ms = 0;
        if (!Ok(cudaEventElapsedTime(&ms, start, stop), "elapsed")) {
          return 1;
        }
        const double us = 1000.0 * ms / launches;
        std::println(
            "  {:<16} {:8.1f} us  {:6.1f} GB/s{}", kg::VecQVariantName(v), us, bytes / (us * 1e3),
            c.upstream_us > 0 ? std::format("  {:.2f}x upstream", c.upstream_us / us) : "");
      }
    }
    if (!vmm) {  // the VMM ranges live until the process exits
      cudaFree(w);
      cudaFree(g);
    }
    cudaFree(y);
    cudaFree(dst);
    cudaFree(ids);
  }
  return 0;
}
