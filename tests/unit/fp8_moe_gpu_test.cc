// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Numerical parity tests for block-FP8 (Fp8ScaledSplit [128, 128]) MoE
// grouped decode GEMV (plain & fused Gate+Up+SwiGLU, M=1..8) and native kHwFp8
// W8A8 Tensor-Core grouped prefill GEMM (plain & fused GLU, M=17..256).

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "execution/registry.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/op.h"
#include "kernels/decode/decode_fp8_moe.h"
#include "kernels/decode/grouped_binding.h"
#include "kernels/decode/grouped_route.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/products.h"
#include "kernels/decode/sm86_kernels.h"

namespace {

namespace kd = llmp::kernels::decode;
namespace fm = llmp::format;
namespace ex = llmp::execution;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  explicit DevBuf(std::size_t n) : count(n) {
    if (n > 0) {
      const cudaError_t err = cudaMalloc(&ptr, n * sizeof(T));
      EXPECT_EQ(err, cudaSuccess) << cudaGetErrorString(err);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  void Upload(const std::vector<T>& host) {
    ASSERT_EQ(host.size(), count);
    if (count > 0) {
      ASSERT_EQ(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess);
    }
  }
  std::vector<T> Download() const {
    std::vector<T> out(count);
    if (count > 0) {
      EXPECT_EQ(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess);
    }
    return out;
  }
};

float DecodeE4m3(std::uint8_t code) {
  __nv_fp8_e4m3 v;
  std::memcpy(&v, &code, 1);
  return static_cast<float>(v);
}

std::uint8_t EncodeE4m3(float x) {
  const __nv_fp8_e4m3 v(x);
  std::uint8_t code = 0;
  std::memcpy(&code, &v, 1);
  return code;
}

float SwiGluRef(float g, float u) {
  return (g / (1.0f + std::exp(-g))) * u;
}

fm::TensorFormat Block128ExpertFormat(std::uint64_t k, std::uint64_t n, std::uint64_t experts) {
  fm::TensorFormat f{};
  f.encoding = fm::Encoding::kFp8Scaled;
  f.layout = fm::Layout::kSplit;
  f.stacked = 1;
  f.params = fm::EncodingParams{.block_rows = 128, .block_cols = 128};
  f.shape = {.ne = {k, n, experts, 1}, .rank = 3};
  return f;
}

fm::TensorFormat Block128OneFormat(std::uint64_t k, std::uint64_t n) {
  fm::TensorFormat f{};
  f.encoding = fm::Encoding::kFp8Scaled;
  f.layout = fm::Layout::kSplit;
  f.stacked = 1;
  f.params = fm::EncodingParams{.block_rows = 128, .block_cols = 128};
  f.shape = {.ne = {k, n, 1, 1}, .rank = 2};
  return f;
}

struct Fp8ExpertWeights {
  std::uint64_t k = 0;
  std::uint64_t n = 0;
  std::uint64_t experts = 0;
  std::uint64_t grid_rows = 0;
  std::uint64_t grid_cols = 0;
  std::vector<std::uint8_t> codes;
  std::vector<float> scales;

  static Fp8ExpertWeights Random(std::uint64_t k, std::uint64_t n, std::uint64_t experts,
                                 std::uint32_t seed) {
    Fp8ExpertWeights w;
    w.k = k;
    w.n = n;
    w.experts = experts;
    w.grid_rows = (n + 127) / 128;
    w.grid_cols = (k + 127) / 128;
    w.codes.resize(experts * n * k);
    w.scales.resize(experts * w.grid_rows * w.grid_cols);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_w(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_s(0.02f, 0.15f);
    for (auto& c : w.codes) c = EncodeE4m3(dist_w(rng));
    for (auto& s : w.scales) s = dist_s(rng);
    return w;
  }

  float Value(std::uint64_t e, std::uint64_t row, std::uint64_t col) const {
    const std::uint8_t c = codes[((e * n) + row) * k + col];
    const float s = scales[((e * grid_rows) + (row / 128)) * grid_cols + (col / 128)];
    return DecodeE4m3(c) * s;
  }
};

struct ErrorStats {
  double max_abs = 0.0;
  double rel_rms = 0.0;
};

ErrorStats Compare(const std::vector<float>& got, const std::vector<float>& ref) {
  EXPECT_EQ(got.size(), ref.size());
  double sum_sq_err = 0.0;
  double sum_sq_ref = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_TRUE(std::isfinite(got[i])) << "non-finite output at " << i;
    const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
    max_abs = std::max(max_abs, std::abs(d));
    sum_sq_err += d * d;
    sum_sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double rel_rms = sum_sq_ref > 0.0 ? std::sqrt(sum_sq_err / sum_sq_ref) : 0.0;
  return {.max_abs = max_abs, .rel_rms = rel_rms};
}

bool DeviceHasHwFp8() {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
    return false;
  const std::uint32_t features = ex::FeaturesForArch(static_cast<std::uint32_t>(major * 10 + minor));
  return (features & ex::kHwFp8) != 0U && kd::Fp8MmaImageSupported();
}

void RunPlainParityCase(std::uint64_t k, std::uint64_t n, std::uint64_t experts,
                        std::uint64_t used, std::uint64_t tokens, std::uint64_t lanes,
                        bool test_w8a8, bool use_tile_descs, std::uint32_t seed) {
  const auto w = Fp8ExpertWeights::Random(k, n, experts, seed);
  std::mt19937 rng(seed + 100);
  std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
  std::uniform_int_distribution<std::int32_t> dist_e(0, static_cast<std::int32_t>(experts - 1));

  const std::uint64_t x_rows = tokens * lanes;
  const std::uint64_t pairs = tokens * used;
  std::vector<float> x(x_rows * k);
  for (auto& v : x) v = dist_x(rng);

  // Unique top-k expert IDs per token.
  std::vector<std::int32_t> ids(pairs);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    std::vector<std::int32_t> chosen;
    chosen.reserve(used);
    while (chosen.size() < used) {
      const std::int32_t e = dist_e(rng);
      if (std::ranges::find(chosen, e) == chosen.end()) chosen.push_back(e);
    }
    for (std::uint64_t j = 0; j < used; ++j) ids[t * used + j] = chosen[j];
  }

  // CPU reference: exact FP64 for decode (or W8A8 quantized-A FP64 for W8A8 prefill).
  std::vector<float> ref(pairs * n, 0.0f);
  std::vector<float> x_for_ref = x;
  if (test_w8a8) {
    const std::uint64_t groups = k / 128;
    for (std::uint64_t r = 0; r < x_rows; ++r) {
      for (std::uint64_t g = 0; g < groups; ++g) {
        float m = 0.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          m = std::max(m, std::abs(x[r * k + g * 128 + c]));
        }
        const float s = std::max(m, 1e-10f) / 448.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          const std::uint8_t q = EncodeE4m3(x[r * k + g * 128 + c] / s);
          x_for_ref[r * k + g * 128 + c] = DecodeE4m3(q) * s;
        }
      }
    }
  }
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t j = 0; j < used; ++j) {
      const auto e = static_cast<std::uint64_t>(ids[t * used + j]);
      const std::uint64_t x_r = (lanes == 1) ? t : (t * used + j);
      const std::uint64_t y_r = t * used + j;
      for (std::uint64_t row = 0; row < n; ++row) {
        double acc = 0.0;
        for (std::uint64_t col = 0; col < k; ++col) {
          acc += static_cast<double>(w.Value(e, row, col)) *
                 static_cast<double>(x_for_ref[x_r * k + col]);
        }
        ref[y_r * n + row] = static_cast<float>(acc);
      }
    }
  }

  // Upload to GPU and prepare resident route.
  DevBuf<std::uint8_t> d_codes(w.codes.size());
  DevBuf<float> d_scales(w.scales.size());
  DevBuf<float> d_x(x.size());
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_y(pairs * n);
  d_codes.Upload(w.codes);
  d_scales.Upload(w.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);

  const auto fmt3 = Block128ExpertFormat(k, n, experts);
  const auto fmt1 = Block128OneFormat(k, n);
  const std::uint64_t code_pitch = k * n;
  const std::uint64_t scale_pitch = w.grid_rows * w.grid_cols * sizeof(float);
  const std::array<kd::PitchedExpertPart, 2> parts = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_codes.ptr),
       .bytes = w.codes.size(),
       .matrix_pitch = code_pitch},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_scales.ptr),
       .bytes = w.scales.size() * sizeof(float),
       .matrix_pitch = scale_pitch},
  }};
  std::vector<kd::Operand> table(experts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, table));

  const std::uint64_t groups = std::min(pairs, experts);
  DevBuf<kd::Operand> d_desc(groups);
  DevBuf<std::int32_t> d_offsets(groups + 1);
  DevBuf<std::int32_t> d_pair_rows(pairs);
  DevBuf<std::int32_t> d_pair_out(pairs);
  DevBuf<std::uint32_t> d_active(groups);
  const std::uint32_t tile_m = use_tile_descs ? kd::AffineGroupedPipeTileM(pairs, groups) : 0U;
  const std::uint64_t max_tiles = use_tile_descs ? kd::MaxGroupedTiles(pairs, groups, tile_m) : 0U;
  DevBuf<kd::GroupedTileDesc> d_tiles(max_tiles);
  DevBuf<std::uint32_t> d_tile_count(use_tile_descs ? 1U : 0U);
  const std::uint64_t scratch_bytes = test_w8a8 ? kd::Fp8GroupedW8A8ScratchBytes(x_rows, k) : 0U;
  DevBuf<std::uint8_t> d_scratch(scratch_bytes);

  const kd::ResidentRoute route{
      .first = table[0],
      .data_pitch = code_pitch,
      .scales_pitch = scale_pitch,
      .experts = static_cast<std::uint32_t>(experts),
      .ids = d_ids.ptr,
      .ids_stride = used,
      .used = static_cast<std::uint32_t>(used),
      .tokens = static_cast<std::uint32_t>(tokens),
      .per_slot_input = (lanes != 1),
      .groups = static_cast<std::uint32_t>(groups),
      .descriptors = d_desc.ptr,
      .offsets = d_offsets.ptr,
      .pair_rows = d_pair_rows.ptr,
      .pair_out = d_pair_out.ptr,
      .tile_descs = use_tile_descs ? d_tiles.ptr : nullptr,
      .tile_count = use_tile_descs ? d_tile_count.ptr : nullptr,
      .tile_m = tile_m,
      .active_experts = d_active.ptr};
  ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

  const auto st = kd::RunGrouped({.format = fmt1,
                                  .experts = d_desc.ptr,
                                  .experts_count = groups,
                                  .first = 0,
                                  .outputs = n,
                                  .offsets = d_offsets.ptr,
                                  .pair_rows = d_pair_rows.ptr,
                                  .pair_out = d_pair_out.ptr,
                                  .tile_descs = use_tile_descs ? d_tiles.ptr : nullptr,
                                  .tile_count = use_tile_descs ? d_tile_count.ptr : nullptr,
                                  .tile_m = tile_m,
                                  .pairs = pairs,
                                  .x = d_x.ptr,
                                  .x_rows = x_rows,
                                  .x_stride = k,
                                  .y = d_y.ptr,
                                  .y_rows = pairs,
                                  .y_stride = n,
                                  .rows_hint = tokens,
                                  .by_rows = !test_w8a8,
                                  .fp8_w8a8 = test_w8a8,
                                  .scratch = d_scratch.ptr,
                                  .scratch_bytes = scratch_bytes},
                                 nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got = d_y.Download();
  const auto err = Compare(got, ref);
  if (test_w8a8) {
    EXPECT_LT(err.rel_rms, 5e-4) << "k=" << k << " n=" << n << " tokens=" << tokens
                                 << " max_abs=" << err.max_abs;
  } else {
    EXPECT_LT(err.rel_rms, 1e-5) << "k=" << k << " n=" << n << " tokens=" << tokens
                                 << " max_abs=" << err.max_abs;
  }
}

void RunGluParityCase(std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint64_t used,
                      std::uint64_t tokens, bool test_w8a8, bool use_tile_descs,
                      std::uint32_t seed) {
  const auto wg = Fp8ExpertWeights::Random(k, n, experts, seed);
  const auto wu = Fp8ExpertWeights::Random(k, n, experts, seed + 50);
  std::mt19937 rng(seed + 100);
  std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
  std::uniform_int_distribution<std::int32_t> dist_e(0, static_cast<std::int32_t>(experts - 1));

  const std::uint64_t pairs = tokens * used;
  std::vector<float> x(tokens * k);
  for (auto& v : x) v = dist_x(rng);

  std::vector<std::int32_t> ids(pairs);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    std::vector<std::int32_t> chosen;
    chosen.reserve(used);
    while (chosen.size() < used) {
      const std::int32_t e = dist_e(rng);
      if (std::ranges::find(chosen, e) == chosen.end()) chosen.push_back(e);
    }
    for (std::uint64_t j = 0; j < used; ++j) ids[t * used + j] = chosen[j];
  }

  std::vector<float> x_for_ref = x;
  if (test_w8a8) {
    const std::uint64_t groups = k / 128;
    for (std::uint64_t r = 0; r < tokens; ++r) {
      for (std::uint64_t g = 0; g < groups; ++g) {
        float m = 0.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          m = std::max(m, std::abs(x[r * k + g * 128 + c]));
        }
        const float s = std::max(m, 1e-10f) / 448.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          const std::uint8_t q = EncodeE4m3(x[r * k + g * 128 + c] / s);
          x_for_ref[r * k + g * 128 + c] = DecodeE4m3(q) * s;
        }
      }
    }
  }

  std::vector<float> ref(pairs * n, 0.0f);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    for (std::uint64_t j = 0; j < used; ++j) {
      const auto e = static_cast<std::uint64_t>(ids[t * used + j]);
      const std::uint64_t y_r = t * used + j;
      for (std::uint64_t row = 0; row < n; ++row) {
        double acc_g = 0.0;
        double acc_u = 0.0;
        for (std::uint64_t col = 0; col < k; ++col) {
          const double xv = static_cast<double>(x_for_ref[t * k + col]);
          acc_g += static_cast<double>(wg.Value(e, row, col)) * xv;
          acc_u += static_cast<double>(wu.Value(e, row, col)) * xv;
        }
        ref[y_r * n + row] = SwiGluRef(static_cast<float>(acc_g), static_cast<float>(acc_u));
      }
    }
  }

  DevBuf<std::uint8_t> d_g_codes(wg.codes.size()), d_u_codes(wu.codes.size());
  DevBuf<float> d_g_scales(wg.scales.size()), d_u_scales(wu.scales.size());
  DevBuf<float> d_x(x.size());
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_y(pairs * n);
  d_g_codes.Upload(wg.codes);
  d_u_codes.Upload(wu.codes);
  d_g_scales.Upload(wg.scales);
  d_u_scales.Upload(wu.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);

  const auto fmt3 = Block128ExpertFormat(k, n, experts);
  const auto fmt1 = Block128OneFormat(k, n);
  const std::uint64_t code_pitch = k * n;
  const std::uint64_t scale_pitch = wg.grid_rows * wg.grid_cols * sizeof(float);
  const std::array<kd::PitchedExpertPart, 2> g_parts = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_g_codes.ptr),
       .bytes = wg.codes.size(),
       .matrix_pitch = code_pitch},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_g_scales.ptr),
       .bytes = wg.scales.size() * sizeof(float),
       .matrix_pitch = scale_pitch},
  }};
  const std::array<kd::PitchedExpertPart, 2> u_parts = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_u_codes.ptr),
       .bytes = wu.codes.size(),
       .matrix_pitch = code_pitch},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_u_scales.ptr),
       .bytes = wu.scales.size() * sizeof(float),
       .matrix_pitch = scale_pitch},
  }};
  std::vector<kd::Operand> g_table(experts), u_table(experts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, g_parts, g_table));
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, u_parts, u_table));

  const std::uint64_t groups = std::min(pairs, experts);
  DevBuf<kd::Operand> d_g_desc(groups), d_u_desc(groups);
  DevBuf<std::int32_t> d_offsets(groups + 1);
  DevBuf<std::int32_t> d_pair_rows(pairs);
  DevBuf<std::int32_t> d_pair_out(pairs);
  DevBuf<std::uint32_t> d_active(groups);
  const std::uint32_t tile_m = use_tile_descs ? kd::AffineGroupedPipeTileM(pairs, groups) : 0U;
  const std::uint64_t max_tiles = use_tile_descs ? kd::MaxGroupedTiles(pairs, groups, tile_m) : 0U;
  DevBuf<kd::GroupedTileDesc> d_tiles(max_tiles);
  DevBuf<std::uint32_t> d_tile_count(use_tile_descs ? 1U : 0U);
  const std::uint64_t scratch_bytes = test_w8a8 ? kd::Fp8GroupedW8A8ScratchBytes(tokens, k) : 0U;
  DevBuf<std::uint8_t> d_scratch(scratch_bytes);

  const kd::ResidentRoute route{
      .first = g_table[0],
      .data_pitch = code_pitch,
      .scales_pitch = scale_pitch,
      .experts = static_cast<std::uint32_t>(experts),
      .ids = d_ids.ptr,
      .ids_stride = used,
      .used = static_cast<std::uint32_t>(used),
      .tokens = static_cast<std::uint32_t>(tokens),
      .per_slot_input = false,
      .groups = static_cast<std::uint32_t>(groups),
      .descriptors = d_g_desc.ptr,
      .offsets = d_offsets.ptr,
      .pair_rows = d_pair_rows.ptr,
      .pair_out = d_pair_out.ptr,
      .second_descriptors = d_u_desc.ptr,
      .second_first = u_table[0],
      .second_data_pitch = code_pitch,
      .second_scales_pitch = scale_pitch,
      .tile_descs = use_tile_descs ? d_tiles.ptr : nullptr,
      .tile_count = use_tile_descs ? d_tile_count.ptr : nullptr,
      .tile_m = tile_m,
      .active_experts = d_active.ptr};
  ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

  const auto st = kd::RunGroupedGlu({.format = fmt1,
                                     .experts = d_g_desc.ptr,
                                     .experts_count = groups,
                                     .first = 0,
                                     .outputs = n,
                                     .offsets = d_offsets.ptr,
                                     .pair_rows = d_pair_rows.ptr,
                                     .pair_out = d_pair_out.ptr,
                                     .tile_descs = use_tile_descs ? d_tiles.ptr : nullptr,
                                     .tile_count = use_tile_descs ? d_tile_count.ptr : nullptr,
                                     .tile_m = tile_m,
                                     .pairs = pairs,
                                     .x = d_x.ptr,
                                     .x_rows = tokens,
                                     .x_stride = k,
                                     .y = d_y.ptr,
                                     .y_rows = pairs,
                                     .y_stride = n,
                                     .rows_hint = tokens,
                                     .by_rows = !test_w8a8,
                                     .fp8_w8a8 = test_w8a8,
                                     .scratch = d_scratch.ptr,
                                     .scratch_bytes = scratch_bytes,
                                     .up_experts = d_u_desc.ptr,
                                     .up_format = fmt1,
                                     .glu = static_cast<std::uint8_t>(llmp::ir::GluKind::kSwiGlu)},
                                    nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got = d_y.Download();
  const auto err = Compare(got, ref);
  if (test_w8a8) {
    EXPECT_LT(err.rel_rms, 1e-3) << "k=" << k << " n=" << n << " tokens=" << tokens
                                 << " max_abs=" << err.max_abs;
  } else {
    EXPECT_LT(err.rel_rms, 1e-4) << "k=" << k << " n=" << n << " tokens=" << tokens
                                 << " max_abs=" << err.max_abs;
  }
}

TEST(Fp8MoeGpuTest, RegistryDeclarationsPresent) {
  const auto impls = kd::Implementations();
  auto find_impl = [&](std::string_view name) -> const ex::Implementation* {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };
  const auto* grouped_rows = find_impl("llmp.decode.grouped.fp8_scaled.split.rows");
  const auto* glu_rows = find_impl("llmp.decode.grouped_glu.fp8_scaled.split.rows");
  const auto* grouped_w8a8 = find_impl("llmp.decode.grouped.fp8_scaled.split.w8a8");
  const auto* glu_w8a8 = find_impl("llmp.decode.grouped_glu.fp8_scaled.split.w8a8");
  ASSERT_NE(grouped_rows, nullptr);
  ASSERT_NE(glu_rows, nullptr);
  ASSERT_NE(grouped_w8a8, nullptr);
  ASSERT_NE(glu_w8a8, nullptr);
  ASSERT_TRUE(grouped_rows->capability.has_value());
  ASSERT_TRUE(glu_rows->capability.has_value());
  ASSERT_TRUE(grouped_w8a8->capability.has_value());
  ASSERT_TRUE(glu_w8a8->capability.has_value());
  EXPECT_EQ(glu_rows->capability->shape.max_rows, 8U);
  EXPECT_NE(grouped_w8a8->capability->device.needs & ex::kHwFp8, 0U);
  EXPECT_NE(glu_w8a8->capability->device.needs & ex::kHwFp8, 0U);
  EXPECT_GT(grouped_w8a8->capability->priority, grouped_rows->capability->priority);
  EXPECT_GT(glu_w8a8->capability->priority, glu_rows->capability->priority);
}

TEST(Fp8MoeGpuTest, DecodeGemvPlainParity) {
  for (const std::uint64_t tokens : {1ULL, 2ULL, 4ULL, 8ULL}) {
    RunPlainParityCase(/*k=*/2048, /*n=*/512, /*experts=*/16, /*used=*/8, tokens, /*lanes=*/1,
                       /*test_w8a8=*/false, /*use_tile_descs=*/false,
                       static_cast<std::uint32_t>(100 + tokens));
    RunPlainParityCase(/*k=*/512, /*n=*/2048, /*experts=*/16, /*used=*/8, tokens, /*lanes=*/8,
                       /*test_w8a8=*/false, /*use_tile_descs=*/false,
                       static_cast<std::uint32_t>(200 + tokens));
    // Non-aligned N (not a multiple of 128 or 4).
    RunPlainParityCase(/*k=*/128, /*n=*/130, /*experts=*/5, /*used=*/2, tokens, /*lanes=*/1,
                       /*test_w8a8=*/false, /*use_tile_descs=*/false,
                       static_cast<std::uint32_t>(300 + tokens));
  }
}

TEST(Fp8MoeGpuTest, DecodeGemvGluParity) {
  for (const std::uint64_t tokens : {1ULL, 2ULL, 4ULL, 8ULL}) {
    RunGluParityCase(/*k=*/2048, /*n=*/512, /*experts=*/16, /*used=*/8, tokens,
                     /*test_w8a8=*/false, /*use_tile_descs=*/false,
                     static_cast<std::uint32_t>(400 + tokens));
    RunGluParityCase(/*k=*/128, /*n=*/130, /*experts=*/5, /*used=*/2, tokens,
                     /*test_w8a8=*/false, /*use_tile_descs=*/false,
                     static_cast<std::uint32_t>(500 + tokens));
  }
}

TEST(Fp8MoeGpuTest, PrefillW8A8PlainParity) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  for (const bool use_descs : {false, true}) {
    for (const std::uint64_t tokens : {17ULL, 64ULL, 128ULL}) {
      RunPlainParityCase(/*k=*/2048, /*n=*/512, /*experts=*/8, /*used=*/4, tokens, /*lanes=*/1,
                         /*test_w8a8=*/true, use_descs,
                         static_cast<std::uint32_t>(600 + tokens + (use_descs ? 10 : 0)));
      RunPlainParityCase(/*k=*/512, /*n=*/2048, /*experts=*/8, /*used=*/4, tokens, /*lanes=*/4,
                         /*test_w8a8=*/true, use_descs,
                         static_cast<std::uint32_t>(700 + tokens + (use_descs ? 10 : 0)));
    }
    // Non-aligned N with BM=64 and BM=128 (high mean pairs/expert).
    RunPlainParityCase(/*k=*/128, /*n=*/130, /*experts=*/4, /*used=*/2, /*tokens=*/160,
                       /*lanes=*/1, /*test_w8a8=*/true, use_descs, 800 + (use_descs ? 1 : 0));
  }
}

TEST(Fp8MoeGpuTest, PrefillW8A8GluParity) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  for (const bool use_descs : {false, true}) {
    for (const std::uint64_t tokens : {17ULL, 64ULL, 160ULL}) {
      RunGluParityCase(/*k=*/2048, /*n=*/512, /*experts=*/8, /*used=*/4, tokens,
                       /*test_w8a8=*/true, use_descs,
                       static_cast<std::uint32_t>(900 + tokens + (use_descs ? 10 : 0)));
    }
    RunGluParityCase(/*k=*/128, /*n=*/130, /*experts=*/4, /*used=*/2, /*tokens=*/160,
                     /*test_w8a8=*/true, use_descs, 950 + (use_descs ? 1 : 0));
  }
}

TEST(Fp8MoeGpuTest, EdgeCasesStridedZeroRowAndBlock64Fallback) {
  // 1. Padded x_stride (k + 4) + all-zero row 0 + empty experts.
  constexpr std::uint64_t k = 128;
  constexpr std::uint64_t n = 128;
  constexpr std::uint64_t experts = 6;
  constexpr std::uint64_t used = 1;
  constexpr std::uint64_t tokens = 4;
  constexpr std::uint64_t x_stride = k + 4;
  const auto w = Fp8ExpertWeights::Random(k, n, experts, 1111);

  std::mt19937 rng(1211);
  std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
  std::vector<float> x(tokens * x_stride, 0.0f);
  // Leave row 0 all zeros to exercise zero-row handling; populate rows 1..3.
  for (std::uint64_t t = 1; t < tokens; ++t) {
    for (std::uint64_t c = 0; c < k; ++c) x[t * x_stride + c] = dist_x(rng);
  }
  // Route only to experts 0 and 3 (leaving 1, 2, 4, 5 empty).
  const std::vector<std::int32_t> ids = {0, 3, 0, 3};

  std::vector<float> ref(tokens * n, 0.0f);
  for (std::uint64_t t = 0; t < tokens; ++t) {
    const auto e = static_cast<std::uint64_t>(ids[t]);
    for (std::uint64_t row = 0; row < n; ++row) {
      double acc = 0.0;
      for (std::uint64_t col = 0; col < k; ++col) {
        acc += static_cast<double>(w.Value(e, row, col)) *
               static_cast<double>(x[t * x_stride + col]);
      }
      ref[t * n + row] = static_cast<float>(acc);
    }
  }

  DevBuf<std::uint8_t> d_codes(w.codes.size());
  DevBuf<float> d_scales(w.scales.size());
  DevBuf<float> d_x(x.size());
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_y(tokens * n);
  d_codes.Upload(w.codes);
  d_scales.Upload(w.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);

  const auto fmt3 = Block128ExpertFormat(k, n, experts);
  const auto fmt1 = Block128OneFormat(k, n);
  const std::uint64_t code_pitch = k * n;
  const std::uint64_t scale_pitch = w.grid_rows * w.grid_cols * sizeof(float);
  const std::array<kd::PitchedExpertPart, 2> parts = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_codes.ptr),
       .bytes = w.codes.size(),
       .matrix_pitch = code_pitch},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_scales.ptr),
       .bytes = w.scales.size() * sizeof(float),
       .matrix_pitch = scale_pitch},
  }};
  std::vector<kd::Operand> table(experts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, table));

  const std::uint64_t groups = std::min(tokens, experts);
  DevBuf<kd::Operand> d_desc(groups);
  DevBuf<std::int32_t> d_offsets(groups + 1);
  DevBuf<std::int32_t> d_pair_rows(tokens);
  DevBuf<std::int32_t> d_pair_out(tokens);
  DevBuf<std::uint32_t> d_active(groups);
  const kd::ResidentRoute route{.first = table[0],
                                .data_pitch = code_pitch,
                                .scales_pitch = scale_pitch,
                                .experts = static_cast<std::uint32_t>(experts),
                                .ids = d_ids.ptr,
                                .ids_stride = used,
                                .used = static_cast<std::uint32_t>(used),
                                .tokens = static_cast<std::uint32_t>(tokens),
                                .per_slot_input = false,
                                .groups = static_cast<std::uint32_t>(groups),
                                .descriptors = d_desc.ptr,
                                .offsets = d_offsets.ptr,
                                .pair_rows = d_pair_rows.ptr,
                                .pair_out = d_pair_out.ptr,
                                .active_experts = d_active.ptr};
  ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

  const auto st = kd::RunGrouped({.format = fmt1,
                                  .experts = d_desc.ptr,
                                  .experts_count = groups,
                                  .first = 0,
                                  .outputs = n,
                                  .offsets = d_offsets.ptr,
                                  .pair_rows = d_pair_rows.ptr,
                                  .pair_out = d_pair_out.ptr,
                                  .pairs = tokens,
                                  .x = d_x.ptr,
                                  .x_rows = tokens,
                                  .x_stride = x_stride,
                                  .y = d_y.ptr,
                                  .y_rows = tokens,
                                  .y_stride = n,
                                  .rows_hint = tokens,
                                  .by_rows = true},
                                 nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got = d_y.Download();
  const auto err = Compare(got, ref);
  EXPECT_LT(err.rel_rms, 1e-5) << "odd x_stride + zero row max_abs=" << err.max_abs;
  for (std::uint64_t row = 0; row < n; ++row) {
    EXPECT_EQ(got[row], 0.0f) << "zero input row must produce exact 0 at " << row;
  }

  // 2. Non-128 block size ([64, 64]) with fp8_w8a8=true must fall back cleanly to W8A16.
  constexpr std::uint64_t t_pre = 20;
  constexpr std::uint64_t b64_gr = n / 64;
  constexpr std::uint64_t b64_gc = k / 64;
  std::vector<float> b64_scales(experts * b64_gr * b64_gc);
  std::uniform_real_distribution<float> dist_s(0.02f, 0.15f);
  for (auto& s : b64_scales) s = dist_s(rng);
  std::vector<float> x_pre(t_pre * k, 0.0f);
  for (std::uint64_t t = 1; t < t_pre; ++t) {
    for (std::uint64_t c = 0; c < k; ++c) x_pre[t * k + c] = dist_x(rng);
  }
  std::vector<std::int32_t> ids_pre(t_pre);
  for (std::uint64_t t = 0; t < t_pre; ++t) ids_pre[t] = static_cast<std::int32_t>(t % 3);

  std::vector<float> ref_pre(t_pre * n, 0.0f);
  for (std::uint64_t t = 0; t < t_pre; ++t) {
    const auto e = static_cast<std::uint64_t>(ids_pre[t]);
    for (std::uint64_t row = 0; row < n; ++row) {
      double acc = 0.0;
      for (std::uint64_t col = 0; col < k; ++col) {
        const std::uint8_t c = w.codes[((e * n) + row) * k + col];
        const float sc = b64_scales[((e * b64_gr) + (row / 64)) * b64_gc + (col / 64)];
        acc += static_cast<double>(DecodeE4m3(c) * sc) * static_cast<double>(x_pre[t * k + col]);
      }
      ref_pre[t * n + row] = static_cast<float>(acc);
    }
  }

  fm::TensorFormat b64_fmt3{};
  b64_fmt3.encoding = fm::Encoding::kFp8Scaled;
  b64_fmt3.layout = fm::Layout::kSplit;
  b64_fmt3.stacked = 1;
  b64_fmt3.params = fm::EncodingParams{.block_rows = 64, .block_cols = 64};
  b64_fmt3.shape = {.ne = {k, n, experts, 1}, .rank = 3};
  auto b64_fmt1 = b64_fmt3;
  b64_fmt1.shape = {.ne = {k, n, 1, 1}, .rank = 2};

  DevBuf<float> d_b64_scales(b64_scales.size());
  DevBuf<float> d_x_pre(x_pre.size());
  DevBuf<std::int32_t> d_ids_pre(ids_pre.size());
  DevBuf<float> d_y_pre(t_pre * n);
  d_b64_scales.Upload(b64_scales);
  d_x_pre.Upload(x_pre);
  d_ids_pre.Upload(ids_pre);

  const std::uint64_t b64_scale_pitch = b64_gr * b64_gc * sizeof(float);
  const std::array<kd::PitchedExpertPart, 2> b64_parts = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_codes.ptr),
       .bytes = w.codes.size(),
       .matrix_pitch = code_pitch},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_b64_scales.ptr),
       .bytes = b64_scales.size() * sizeof(float),
       .matrix_pitch = b64_scale_pitch},
  }};
  std::vector<kd::Operand> b64_table(experts);
  ASSERT_TRUE(kd::BindGroupedInto(b64_fmt3, b64_parts, b64_table));

  const std::uint64_t g_pre = std::min(t_pre, experts);
  DevBuf<kd::Operand> d_desc_pre(g_pre);
  DevBuf<std::int32_t> d_off_pre(g_pre + 1);
  DevBuf<std::int32_t> d_pr_pre(t_pre);
  DevBuf<std::int32_t> d_po_pre(t_pre);
  DevBuf<std::uint32_t> d_act_pre(g_pre);
  const std::uint64_t sc_bytes = kd::Fp8GroupedW8A8ScratchBytes(t_pre, k);
  DevBuf<std::uint8_t> d_sc_pre(sc_bytes);
  const kd::ResidentRoute route_pre{.first = b64_table[0],
                                    .data_pitch = code_pitch,
                                    .scales_pitch = b64_scale_pitch,
                                    .experts = static_cast<std::uint32_t>(experts),
                                    .ids = d_ids_pre.ptr,
                                    .ids_stride = 1,
                                    .used = 1,
                                    .tokens = static_cast<std::uint32_t>(t_pre),
                                    .per_slot_input = false,
                                    .groups = static_cast<std::uint32_t>(g_pre),
                                    .descriptors = d_desc_pre.ptr,
                                    .offsets = d_off_pre.ptr,
                                    .pair_rows = d_pr_pre.ptr,
                                    .pair_out = d_po_pre.ptr,
                                    .active_experts = d_act_pre.ptr};
  ASSERT_TRUE(kd::PrepareResidentRoute(route_pre, nullptr).has_value());

  const auto st_pre = kd::RunGrouped({.format = b64_fmt1,
                                      .experts = d_desc_pre.ptr,
                                      .experts_count = g_pre,
                                      .first = 0,
                                      .outputs = n,
                                      .offsets = d_off_pre.ptr,
                                      .pair_rows = d_pr_pre.ptr,
                                      .pair_out = d_po_pre.ptr,
                                      .pairs = t_pre,
                                      .x = d_x_pre.ptr,
                                      .x_rows = t_pre,
                                      .x_stride = k,
                                      .y = d_y_pre.ptr,
                                      .y_rows = t_pre,
                                      .y_stride = n,
                                      .rows_hint = t_pre,
                                      .by_rows = false,
                                      .fp8_w8a8 = true,
                                      .scratch = d_sc_pre.ptr,
                                      .scratch_bytes = sc_bytes},
                                     nullptr);
  ASSERT_TRUE(st_pre.has_value()) << st_pre.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto got_pre = d_y_pre.Download();
  const auto err_pre = Compare(got_pre, ref_pre);
  EXPECT_LT(err_pre.rel_rms, 1e-2) << "block64 fallback max_abs=" << err_pre.max_abs;
}

}  // namespace
