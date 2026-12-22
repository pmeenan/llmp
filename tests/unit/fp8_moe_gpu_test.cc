// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Numerical parity tests for block-FP8 (Fp8ScaledSplit [128, 128]) MoE
// grouped decode GEMV (plain & fused Gate+Up+SwiGLU, M=1..8) and native kHwFp8
// W8A8 Tensor-Core grouped prefill GEMM (plain & fused GLU, M=17..256).

#include <cuda_bf16.h>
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
#include "ir/graph.h"
#include "ir/op.h"
#include "kernels/common/step_program.h"
#include "kernels/decode/decode_fp8_moe.h"
#include "kernels/decode/grouped_binding.h"
#include "kernels/decode/grouped_route.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_grouped.h"
#include "kernels/decode/sm86_kernels.h"
#include "providers/device_runtime.h"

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

float SwiGluRef(float g, float u) { return (g / (1.0f + std::exp(-g))) * u; }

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

std::uint32_t DeviceFeatures() {
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
    return 0U;
  return ex::FeaturesForArch(static_cast<std::uint32_t>(major * 10 + minor));
}

bool DeviceHasHwFp8() {
  return (DeviceFeatures() & ex::kHwFp8) != 0U && kd::Fp8MmaImageSupported();
}

void RunPlainParityCase(std::uint64_t k, std::uint64_t n, std::uint64_t experts, std::uint64_t used,
                        std::uint64_t tokens, std::uint64_t lanes, bool test_w8a8,
                        bool use_tile_descs, std::uint32_t seed) {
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

  const kd::ResidentRoute route{.first = table[0],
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

  const kd::ResidentRoute route{.first = g_table[0],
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
  const auto* combine_w8a8 = find_impl("llmp.decode.grouped_combine.fp8_scaled.split.w8a8");
  ASSERT_NE(grouped_rows, nullptr);
  ASSERT_NE(glu_rows, nullptr);
  ASSERT_NE(grouped_w8a8, nullptr);
  ASSERT_NE(glu_w8a8, nullptr);
  ASSERT_NE(combine_w8a8, nullptr);
  ASSERT_TRUE(grouped_rows->capability.has_value());
  ASSERT_TRUE(glu_rows->capability.has_value());
  ASSERT_TRUE(grouped_w8a8->capability.has_value());
  ASSERT_TRUE(glu_w8a8->capability.has_value());
  ASSERT_TRUE(combine_w8a8->capability.has_value());
  EXPECT_EQ(glu_rows->capability->shape.max_rows, 8U);
  EXPECT_NE(grouped_w8a8->capability->device.needs & ex::kHwFp8, 0U);
  EXPECT_NE(glu_w8a8->capability->device.needs & ex::kHwFp8, 0U);
  EXPECT_NE(combine_w8a8->capability->device.needs & ex::kHwFp8, 0U);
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
        acc +=
            static_cast<double>(w.Value(e, row, col)) * static_cast<double>(x[t * x_stride + col]);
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

TEST(Fp8MoeGpuTest, PrefillW8A8SortedCorridorAndBf16DownParity) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  constexpr std::uint64_t kW = 512;
  constexpr std::uint64_t kF = 256;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kUsed = 4;

  for (const bool use_descs : {false, true}) {
    for (const bool bf16_down : {false, true}) {
      for (const std::uint64_t tokens : {17ULL, 65ULL}) {
        const std::uint32_t seed =
            static_cast<std::uint32_t>(1500 + tokens + (use_descs ? 10 : 0) + (bf16_down ? 20 : 0));
        const auto wg = Fp8ExpertWeights::Random(kW, kF, kExperts, seed);
        const auto wu = Fp8ExpertWeights::Random(kW, kF, kExperts, seed + 1);
        const auto wd = Fp8ExpertWeights::Random(kF, kW, kExperts, seed + 2);
        std::mt19937 rng(seed + 10);
        std::uniform_real_distribution<float> dist_x(-1.2f, 1.2f);
        std::uniform_int_distribution<std::int32_t> dist_e(0,
                                                           static_cast<std::int32_t>(kExperts - 1));

        const std::uint64_t pairs = tokens * kUsed;
        std::vector<float> x(tokens * kW);
        for (auto& v : x) v = dist_x(rng);

        std::vector<std::int32_t> ids(pairs);
        for (std::uint64_t t = 0; t < tokens; ++t) {
          std::vector<std::int32_t> chosen;
          chosen.reserve(kUsed);
          while (chosen.size() < kUsed) {
            const std::int32_t e = dist_e(rng);
            if (std::ranges::find(chosen, e) == chosen.end()) chosen.push_back(e);
          }
          for (std::uint64_t j = 0; j < kUsed; ++j) ids[t * kUsed + j] = chosen[j];
        }

        // Reference: W8A8 gate_up + SwiGLU -> W8A8 down_proj.
        auto quantize_rows = [](const std::vector<float>& in, std::uint64_t rows,
                                std::uint64_t cols) {
          std::vector<float> out(rows * cols);
          const std::uint64_t grps = cols / 128;
          for (std::uint64_t r = 0; r < rows; ++r) {
            for (std::uint64_t g = 0; g < grps; ++g) {
              float m = 0.0f;
              for (std::uint64_t c = 0; c < 128; ++c) {
                m = std::max(m, std::abs(in[r * cols + g * 128 + c]));
              }
              const float s = std::max(m, 1e-10f) / 448.0f;
              for (std::uint64_t c = 0; c < 128; ++c) {
                const std::uint8_t q = EncodeE4m3(in[r * cols + g * 128 + c] / s);
                out[r * cols + g * 128 + c] = DecodeE4m3(q) * s;
              }
            }
          }
          return out;
        };

        const auto x_q = quantize_rows(x, tokens, kW);
        std::vector<float> h(pairs * kF, 0.0f);
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t j = 0; j < kUsed; ++j) {
            const auto e = static_cast<std::uint64_t>(ids[t * kUsed + j]);
            const std::uint64_t y_r = t * kUsed + j;
            for (std::uint64_t row = 0; row < kF; ++row) {
              double acc_g = 0.0;
              double acc_u = 0.0;
              for (std::uint64_t col = 0; col < kW; ++col) {
                const double xv = static_cast<double>(x_q[t * kW + col]);
                acc_g += static_cast<double>(wg.Value(e, row, col)) * xv;
                acc_u += static_cast<double>(wu.Value(e, row, col)) * xv;
              }
              h[y_r * kF + row] = SwiGluRef(static_cast<float>(acc_g), static_cast<float>(acc_u));
            }
          }
        }
        const auto h_q = quantize_rows(h, pairs, kF);
        std::vector<float> ref(pairs * kW, 0.0f);
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t j = 0; j < kUsed; ++j) {
            const auto e = static_cast<std::uint64_t>(ids[t * kUsed + j]);
            const std::uint64_t slot = t * kUsed + j;
            for (std::uint64_t row = 0; row < kW; ++row) {
              double acc = 0.0;
              for (std::uint64_t col = 0; col < kF; ++col) {
                acc += static_cast<double>(wd.Value(e, row, col)) *
                       static_cast<double>(h_q[slot * kF + col]);
              }
              ref[slot * kW + row] = static_cast<float>(acc);
            }
          }
        }

        // Upload weights & inputs.
        DevBuf<std::uint8_t> d_gc(wg.codes.size()), d_uc(wu.codes.size()), d_dc(wd.codes.size());
        DevBuf<float> d_gs(wg.scales.size()), d_us(wu.scales.size()), d_ds(wd.scales.size());
        DevBuf<float> d_x(x.size());
        DevBuf<std::int32_t> d_ids(ids.size());
        DevBuf<float> d_mid(pairs * kF);  // holds sorted (a_q, a_sc)
        DevBuf<float> d_y_f32(bf16_down ? 0 : pairs * kW);
        DevBuf<__nv_bfloat16> d_y_bf16(bf16_down ? pairs * kW : 0);
        d_gc.Upload(wg.codes);
        d_uc.Upload(wu.codes);
        d_dc.Upload(wd.codes);
        d_gs.Upload(wg.scales);
        d_us.Upload(wu.scales);
        d_ds.Upload(wd.scales);
        d_x.Upload(x);
        d_ids.Upload(ids);

        auto bind_table = [&](const Fp8ExpertWeights& w, std::uint8_t* codes, float* scales) {
          const auto fmt3 = Block128ExpertFormat(w.k, w.n, w.experts);
          const std::uint64_t cp = w.k * w.n;
          const std::uint64_t sp = w.grid_rows * w.grid_cols * sizeof(float);
          const std::array<kd::PitchedExpertPart, 2> parts = {{
              {.role = fm::PartRole::kCodes,
               .address = reinterpret_cast<std::uintptr_t>(codes),
               .bytes = w.codes.size(),
               .matrix_pitch = cp},
              {.role = fm::PartRole::kBlockScales,
               .address = reinterpret_cast<std::uintptr_t>(scales),
               .bytes = w.scales.size() * sizeof(float),
               .matrix_pitch = sp},
          }};
          std::vector<kd::Operand> tab(w.experts);
          EXPECT_TRUE(kd::BindGroupedInto(fmt3, parts, tab));
          return tab;
        };
        const auto g_tab = bind_table(wg, d_gc.ptr, d_gs.ptr);
        const auto u_tab = bind_table(wu, d_uc.ptr, d_us.ptr);
        const auto d_tab = bind_table(wd, d_dc.ptr, d_ds.ptr);

        const std::uint64_t groups = std::min(pairs, kExperts);
        DevBuf<kd::Operand> d_g_desc(groups), d_u_desc(groups), d_d_desc(groups);
        DevBuf<std::int32_t> d_offsets(groups + 1);
        DevBuf<std::int32_t> d_pair_rows(pairs);
        DevBuf<std::int32_t> d_pair_out(pairs);
        DevBuf<std::uint32_t> d_active(groups);
        const std::uint32_t tile_m = use_descs ? kd::kAffineGroupedPipeBM : 0U;
        const std::uint64_t max_tiles = use_descs ? kd::MaxGroupedTiles(pairs, groups, tile_m) : 0U;
        DevBuf<kd::GroupedTileDesc> d_tiles(max_tiles);
        DevBuf<std::uint32_t> d_tile_count(use_descs ? 1U : 0U);
        const std::uint64_t sc_bytes = kd::Fp8GroupedW8A8ScratchBytes(tokens, kW);
        DevBuf<std::uint8_t> d_scratch(sc_bytes);

        const kd::ResidentRoute route_gu{
            .first = g_tab[0],
            .data_pitch = kW * kF,
            .scales_pitch = wg.grid_rows * wg.grid_cols * sizeof(float),
            .experts = static_cast<std::uint32_t>(kExperts),
            .ids = d_ids.ptr,
            .ids_stride = kUsed,
            .used = static_cast<std::uint32_t>(kUsed),
            .tokens = static_cast<std::uint32_t>(tokens),
            .per_slot_input = false,
            .groups = static_cast<std::uint32_t>(groups),
            .descriptors = d_g_desc.ptr,
            .offsets = d_offsets.ptr,
            .pair_rows = d_pair_rows.ptr,
            .pair_out = d_pair_out.ptr,
            .second_descriptors = d_u_desc.ptr,
            .second_first = u_tab[0],
            .second_data_pitch = kW * kF,
            .second_scales_pitch = wu.grid_rows * wu.grid_cols * sizeof(float),
            .tile_descs = use_descs ? d_tiles.ptr : nullptr,
            .tile_count = use_descs ? d_tile_count.ptr : nullptr,
            .tile_m = tile_m,
            .active_experts = d_active.ptr};
        ASSERT_TRUE(kd::PrepareResidentRoute(route_gu, nullptr).has_value());

        const auto fmt_gu = Block128OneFormat(kW, kF);
        const auto st_gu =
            kd::RunGroupedGlu({.format = fmt_gu,
                               .experts = d_g_desc.ptr,
                               .experts_count = groups,
                               .first = 0,
                               .outputs = kF,
                               .offsets = d_offsets.ptr,
                               .pair_rows = d_pair_rows.ptr,
                               .pair_out = d_pair_out.ptr,
                               .tile_descs = use_descs ? d_tiles.ptr : nullptr,
                               .tile_count = use_descs ? d_tile_count.ptr : nullptr,
                               .tile_m = tile_m,
                               .pairs = pairs,
                               .x = d_x.ptr,
                               .x_rows = tokens,
                               .x_stride = kW,
                               .y = d_mid.ptr,
                               .y_rows = pairs,
                               .y_stride = kF,
                               .rows_hint = tokens,
                               .by_rows = false,
                               .fp8_w8a8 = true,
                               .fp8_sorted_out = true,
                               .scratch = d_scratch.ptr,
                               .scratch_bytes = sc_bytes,
                               .up_experts = d_u_desc.ptr,
                               .up_format = fmt_gu,
                               .glu = static_cast<std::uint8_t>(llmp::ir::GluKind::kSwiGlu)},
                              nullptr);
        ASSERT_TRUE(st_gu.has_value()) << st_gu.error();

        // Reuse route for down_proj (descriptors only), reading sorted FP8 from d_mid with ZERO
        // scratch.
        const kd::ResidentRoute route_dn{
            .first = d_tab[0],
            .data_pitch = kF * kW,
            .scales_pitch = wd.grid_rows * wd.grid_cols * sizeof(float),
            .experts = static_cast<std::uint32_t>(kExperts),
            .ids = d_ids.ptr,
            .ids_stride = kUsed,
            .used = static_cast<std::uint32_t>(kUsed),
            .tokens = static_cast<std::uint32_t>(tokens),
            .per_slot_input = true,
            .groups = static_cast<std::uint32_t>(groups),
            .descriptors = d_d_desc.ptr,
            .offsets = d_offsets.ptr,
            .pair_rows = d_pair_out.ptr,
            .pair_out = d_pair_out.ptr,
            .tile_descs = use_descs ? d_tiles.ptr : nullptr,
            .tile_count = use_descs ? d_tile_count.ptr : nullptr,
            .tile_m = tile_m,
            .active_experts = d_active.ptr};
        ASSERT_TRUE(kd::PrepareResidentDescriptorsOnly(route_dn, nullptr).has_value());

        const auto fmt_dn = Block128OneFormat(kF, kW);
        const auto st_dn =
            kd::RunGrouped({.format = fmt_dn,
                            .experts = d_d_desc.ptr,
                            .experts_count = groups,
                            .first = 0,
                            .outputs = kW,
                            .offsets = d_offsets.ptr,
                            .pair_rows = d_pair_out.ptr,
                            .pair_out = d_pair_out.ptr,
                            .tile_descs = use_descs ? d_tiles.ptr : nullptr,
                            .tile_count = use_descs ? d_tile_count.ptr : nullptr,
                            .tile_m = tile_m,
                            .pairs = pairs,
                            .x = d_mid.ptr,
                            .x_rows = pairs,
                            .x_stride = kF,
                            .y = bf16_down ? nullptr : d_y_f32.ptr,
                            .y_bf16 = bf16_down ? static_cast<void*>(d_y_bf16.ptr) : nullptr,
                            .y_rows = pairs,
                            .y_stride = kW,
                            .rows_hint = tokens,
                            .by_rows = false,
                            .fp8_w8a8 = true,
                            .fp8_sorted_in = true},
                           nullptr);
        ASSERT_TRUE(st_dn.has_value()) << st_dn.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> got(pairs * kW);
        if (bf16_down) {
          const auto raw = d_y_bf16.Download();
          for (std::size_t i = 0; i < raw.size(); ++i) got[i] = __bfloat162float(raw[i]);
        } else {
          got = d_y_f32.Download();
        }
        const auto err = Compare(got, ref);
        // Chained 2-stage FP8 corridor (Gate+Up+SwiGLU -> FP8 -> Down):
        // GPUs with native FP4 Tensor Cores (kHwFp4) use full IEEE FP32 internal
        // accumulation in mma.sync.f32.e4m3.e4m3.f32; earlier kHwFp8 GPUs
        // (without kHwFp4) use 13-14 bit internal FP8 MMA accumulation.
        const bool full_fp32_fp8_acc = (DeviceFeatures() & ex::kHwFp4) != 0U;
        const double tol = bf16_down ? 5e-3 : (full_fp32_fp8_acc ? 1.5e-3 : 4e-3);
        EXPECT_LT(err.rel_rms, tol) << "use_descs=" << use_descs << " bf16_down=" << bf16_down
                                    << " tokens=" << tokens << " max_abs=" << err.max_abs;
      }
    }
  }
}

TEST(Fp8MoeGpuTest, PrefillW8A8GroupedCombineParity) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  struct CombineCase {
    std::uint64_t f;
    std::uint64_t w;
    std::uint64_t experts;
    std::uint64_t tokens;
    std::uint64_t used;
    bool with_shared;
  };
  const std::array<CombineCase, 5> cases = {{
      {256, 512, 8, 65, 1, false},
      {256, 512, 8, 65, 1, true},
      {256, 512, 8, 65, 4, false},
      {256, 512, 8, 65, 4, true},
      // Non-multiple-of-4 outputs (130) with shared + shared_gate exercises per-row init indexing.
      {128, 130, 5, 17, 1, true},
  }};

  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& tc = cases[ci];
    const std::uint64_t kF = tc.f;
    const std::uint64_t kW = tc.w;
    const std::uint64_t kExperts = tc.experts;
    const std::uint64_t kTokens = tc.tokens;
    const std::uint64_t used = tc.used;
    const bool with_shared = tc.with_shared;
    {
      const std::uint32_t seed = static_cast<std::uint32_t>(2100 + ci * 17);
      const auto wd = Fp8ExpertWeights::Random(kF, kW, kExperts, seed);
      std::mt19937 rng(seed + 100);
      std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
      std::uniform_real_distribution<float> dist_wt(0.1f, 0.9f);
      std::uniform_int_distribution<std::int32_t> dist_e(0,
                                                         static_cast<std::int32_t>(kExperts - 1));

      const std::uint64_t pairs = kTokens * used;
      std::vector<float> x(pairs * kF);
      for (auto& v : x) v = dist_x(rng);
      std::vector<float> weights(pairs);
      for (auto& v : weights) v = dist_wt(rng);
      std::vector<float> shared(with_shared ? kTokens * kW : 0);
      std::vector<float> shared_gate(with_shared ? kTokens : 0);
      for (auto& v : shared) v = dist_x(rng);
      for (auto& v : shared_gate) v = dist_x(rng);

      std::vector<std::int32_t> ids(pairs);
      for (std::uint64_t t = 0; t < kTokens; ++t) {
        std::vector<std::int32_t> chosen;
        chosen.reserve(used);
        while (chosen.size() < used) {
          const std::int32_t e = dist_e(rng);
          if (std::ranges::find(chosen, e) == chosen.end()) chosen.push_back(e);
        }
        for (std::uint64_t j = 0; j < used; ++j) ids[t * used + j] = chosen[j];
      }

      // W8A8 quantized-A CPU reference.
      std::vector<float> x_q = x;
      for (std::uint64_t r = 0; r < pairs; ++r) {
        for (std::uint64_t g = 0; g < kF / 128; ++g) {
          float m = 0.0f;
          for (std::uint64_t c = 0; c < 128; ++c)
            m = std::max(m, std::abs(x[r * kF + g * 128 + c]));
          const float s = std::max(m, 1e-10f) / 448.0f;
          for (std::uint64_t c = 0; c < 128; ++c) {
            x_q[r * kF + g * 128 + c] = DecodeE4m3(EncodeE4m3(x[r * kF + g * 128 + c] / s)) * s;
          }
        }
      }
      std::vector<float> ref(kTokens * kW, 0.0f);
      for (std::uint64_t t = 0; t < kTokens; ++t) {
        const float sg = with_shared ? (1.0f / (1.0f + std::exp(-shared_gate[t]))) : 0.0f;
        for (std::uint64_t row = 0; row < kW; ++row) {
          double acc = with_shared ? static_cast<double>(shared[t * kW + row] * sg) : 0.0;
          for (std::uint64_t j = 0; j < used; ++j) {
            const auto e = static_cast<std::uint64_t>(ids[t * used + j]);
            const std::uint64_t slot = t * used + j;
            double dot = 0.0;
            for (std::uint64_t col = 0; col < kF; ++col) {
              dot += static_cast<double>(wd.Value(e, row, col)) *
                     static_cast<double>(x_q[slot * kF + col]);
            }
            acc += dot * static_cast<double>(weights[slot]);
          }
          ref[t * kW + row] = static_cast<float>(acc);
        }
      }

      DevBuf<std::uint8_t> d_codes(wd.codes.size());
      DevBuf<float> d_scales(wd.scales.size());
      DevBuf<float> d_x(x.size()), d_wt(weights.size()), d_y(kTokens * kW);
      DevBuf<float> d_sh(shared.size()), d_sg(shared_gate.size());
      DevBuf<std::int32_t> d_ids(ids.size());
      d_codes.Upload(wd.codes);
      d_scales.Upload(wd.scales);
      d_x.Upload(x);
      d_wt.Upload(weights);
      d_ids.Upload(ids);
      if (with_shared) {
        d_sh.Upload(shared);
        d_sg.Upload(shared_gate);
      }

      const auto fmt3 = Block128ExpertFormat(kF, kW, kExperts);
      const auto fmt1 = Block128OneFormat(kF, kW);
      const std::uint64_t cp = kF * kW;
      const std::uint64_t sp = wd.grid_rows * wd.grid_cols * sizeof(float);
      const std::array<kd::PitchedExpertPart, 2> parts = {{
          {.role = fm::PartRole::kCodes,
           .address = reinterpret_cast<std::uintptr_t>(d_codes.ptr),
           .bytes = wd.codes.size(),
           .matrix_pitch = cp},
          {.role = fm::PartRole::kBlockScales,
           .address = reinterpret_cast<std::uintptr_t>(d_scales.ptr),
           .bytes = wd.scales.size() * sizeof(float),
           .matrix_pitch = sp},
      }};
      std::vector<kd::Operand> tab(kExperts);
      ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, tab));

      const std::uint64_t groups = std::min(pairs, kExperts);
      DevBuf<kd::Operand> d_desc(groups);
      DevBuf<std::int32_t> d_offsets(groups + 1);
      DevBuf<std::int32_t> d_pair_rows(pairs);
      DevBuf<std::int32_t> d_pair_out(pairs);
      DevBuf<std::uint32_t> d_active(groups);
      const std::uint32_t tile_m = kd::kAffineGroupedPipeBM;
      const std::uint64_t max_tiles = kd::MaxGroupedTiles(pairs, groups, tile_m);
      DevBuf<kd::GroupedTileDesc> d_tiles(max_tiles);
      DevBuf<std::uint32_t> d_tile_count(1U);
      const std::uint64_t sc_bytes = kd::Fp8GroupedW8A8ScratchBytes(pairs, kF);
      DevBuf<std::uint8_t> d_scratch(sc_bytes);

      const kd::ResidentRoute route{.first = tab[0],
                                    .data_pitch = cp,
                                    .scales_pitch = sp,
                                    .experts = static_cast<std::uint32_t>(kExperts),
                                    .ids = d_ids.ptr,
                                    .ids_stride = used,
                                    .used = static_cast<std::uint32_t>(used),
                                    .tokens = static_cast<std::uint32_t>(kTokens),
                                    .per_slot_input = true,
                                    .groups = static_cast<std::uint32_t>(groups),
                                    .descriptors = d_desc.ptr,
                                    .offsets = d_offsets.ptr,
                                    .pair_rows = d_pair_rows.ptr,
                                    .pair_out = d_pair_out.ptr,
                                    .tile_descs = d_tiles.ptr,
                                    .tile_count = d_tile_count.ptr,
                                    .tile_m = tile_m,
                                    .active_experts = d_active.ptr};
      ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

      const auto st =
          kd::RunGroupedCombine({.format = fmt1,
                                 .experts = d_desc.ptr,
                                 .experts_count = groups,
                                 .first = 0,
                                 .outputs = kW,
                                 .offsets = d_offsets.ptr,
                                 .pair_rows = d_pair_rows.ptr,
                                 .pair_out = d_pair_out.ptr,
                                 .tile_descs = d_tiles.ptr,
                                 .tile_count = d_tile_count.ptr,
                                 .tile_m = tile_m,
                                 .pairs = pairs,
                                 .x = d_x.ptr,
                                 .x_rows = pairs,
                                 .x_stride = kF,
                                 .y = d_y.ptr,
                                 .y_rows = kTokens,
                                 .y_stride = kW,
                                 .rows_hint = kTokens,
                                 .fp8_w8a8 = true,
                                 .scratch = d_scratch.ptr,
                                 .scratch_bytes = sc_bytes,
                                 .combine_weights = d_wt.ptr,
                                 .combine_shared = with_shared ? d_sh.ptr : nullptr,
                                 .combine_shared_gate = with_shared ? d_sg.ptr : nullptr,
                                 .combine_used = used},
                                nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = d_y.Download();
      const auto err = Compare(got, ref);
      EXPECT_LT(err.rel_rms, 1e-3)
          << "used=" << used << " shared=" << with_shared << " max_abs=" << err.max_abs;
    }
  }
}

TEST(Fp8MoeGpuTest, PrefillW8A8InlineQuantZeroAndInfEdgeCases) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  constexpr std::uint64_t kW = 128;
  constexpr std::uint64_t kF = 128;
  constexpr std::uint64_t kExperts = 2;
  constexpr std::uint64_t kTokens = 20;

  const auto wg = Fp8ExpertWeights::Random(kW, kF, kExperts, 3101);
  const auto wu = Fp8ExpertWeights::Random(kW, kF, kExperts, 3102);
  std::mt19937 rng(3103);
  std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);

  std::vector<float> x(kTokens * kW, 0.0f);
  // Row 0: all zeros; Row 1: contains +Inf; Rows 2..19: normal finite values.
  x[1 * kW + 7] = std::numeric_limits<float>::infinity();
  for (std::uint64_t t = 2; t < kTokens; ++t) {
    for (std::uint64_t c = 0; c < kW; ++c) x[t * kW + c] = dist_x(rng);
  }
  std::vector<std::int32_t> ids(kTokens, 0);
  for (std::uint64_t t = 10; t < kTokens; ++t) ids[t] = 1;

  DevBuf<std::uint8_t> d_gc(wg.codes.size()), d_uc(wu.codes.size());
  DevBuf<float> d_gs(wg.scales.size()), d_us(wu.scales.size());
  DevBuf<float> d_x(x.size());
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_mid(kTokens * kF);
  d_gc.Upload(wg.codes);
  d_uc.Upload(wu.codes);
  d_gs.Upload(wg.scales);
  d_us.Upload(wu.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);

  const auto fmt3 = Block128ExpertFormat(kW, kF, kExperts);
  const auto fmt1 = Block128OneFormat(kW, kF);
  const std::uint64_t cp = kW * kF;
  const std::uint64_t sp = wg.grid_rows * wg.grid_cols * sizeof(float);
  const std::array<kd::PitchedExpertPart, 2> gp = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_gc.ptr),
       .bytes = wg.codes.size(),
       .matrix_pitch = cp},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_gs.ptr),
       .bytes = wg.scales.size() * sizeof(float),
       .matrix_pitch = sp},
  }};
  const std::array<kd::PitchedExpertPart, 2> up = {{
      {.role = fm::PartRole::kCodes,
       .address = reinterpret_cast<std::uintptr_t>(d_uc.ptr),
       .bytes = wu.codes.size(),
       .matrix_pitch = cp},
      {.role = fm::PartRole::kBlockScales,
       .address = reinterpret_cast<std::uintptr_t>(d_us.ptr),
       .bytes = wu.scales.size() * sizeof(float),
       .matrix_pitch = sp},
  }};
  std::vector<kd::Operand> g_tab(kExperts), u_tab(kExperts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, gp, g_tab));
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, up, u_tab));

  DevBuf<kd::Operand> d_g_desc(kExperts), d_u_desc(kExperts);
  DevBuf<std::int32_t> d_offsets(kExperts + 1);
  DevBuf<std::int32_t> d_pair_rows(kTokens);
  DevBuf<std::int32_t> d_pair_out(kTokens);
  DevBuf<std::uint32_t> d_active(kExperts);
  const std::uint64_t sc_bytes = kd::Fp8GroupedW8A8ScratchBytes(kTokens, kW);
  DevBuf<std::uint8_t> d_scratch(sc_bytes);

  const kd::ResidentRoute route{.first = g_tab[0],
                                .data_pitch = cp,
                                .scales_pitch = sp,
                                .experts = static_cast<std::uint32_t>(kExperts),
                                .ids = d_ids.ptr,
                                .ids_stride = 1,
                                .used = 1,
                                .tokens = static_cast<std::uint32_t>(kTokens),
                                .per_slot_input = false,
                                .groups = static_cast<std::uint32_t>(kExperts),
                                .descriptors = d_g_desc.ptr,
                                .offsets = d_offsets.ptr,
                                .pair_rows = d_pair_rows.ptr,
                                .pair_out = d_pair_out.ptr,
                                .second_descriptors = d_u_desc.ptr,
                                .second_first = u_tab[0],
                                .second_data_pitch = cp,
                                .second_scales_pitch = sp,
                                .active_experts = d_active.ptr};
  ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

  const auto st = kd::RunGroupedGlu({.format = fmt1,
                                     .experts = d_g_desc.ptr,
                                     .experts_count = kExperts,
                                     .first = 0,
                                     .outputs = kF,
                                     .offsets = d_offsets.ptr,
                                     .pair_rows = d_pair_rows.ptr,
                                     .pair_out = d_pair_out.ptr,
                                     .pairs = kTokens,
                                     .x = d_x.ptr,
                                     .x_rows = kTokens,
                                     .x_stride = kW,
                                     .y = d_mid.ptr,
                                     .y_rows = kTokens,
                                     .y_stride = kF,
                                     .rows_hint = kTokens,
                                     .by_rows = false,
                                     .fp8_w8a8 = true,
                                     .fp8_sorted_out = true,
                                     .scratch = d_scratch.ptr,
                                     .scratch_bytes = sc_bytes,
                                     .up_experts = d_u_desc.ptr,
                                     .up_format = fmt1,
                                     .glu = static_cast<std::uint8_t>(llmp::ir::GluKind::kSwiGlu)},
                                    nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto pair_rows = d_pair_rows.Download();
  const auto mid_f32 = d_mid.Download();
  const auto* const mid_bytes = reinterpret_cast<const std::uint8_t*>(mid_f32.data());
  const std::uint64_t q_bytes = ((kTokens * kF) + 255ULL) & ~255ULL;
  const auto* const out_sc = reinterpret_cast<const float*>(mid_bytes + q_bytes);

  for (std::uint64_t m = 0; m < kTokens; ++m) {
    const std::int32_t tok = pair_rows[m];
    if (tok == 0) {
      // Zero input row -> all zero codes + clamped min scale 1e-10 / 448.
      EXPECT_TRUE(std::isfinite(out_sc[m]));
      EXPECT_NEAR(out_sc[m], 1e-10f / 448.0f, 1e-16f);
      for (std::uint64_t c = 0; c < kF; ++c) {
        EXPECT_EQ(DecodeE4m3(mid_bytes[m * kF + c]), 0.0f);
      }
    } else if (tok == 1) {
      // +Inf input row -> propagates NaN in scale cleanly.
      EXPECT_TRUE(std::isnan(out_sc[m]));
    } else {
      // Finite input rows -> finite positive scale, never polluted by row 1.
      EXPECT_TRUE(std::isfinite(out_sc[m])) << "m=" << m << " tok=" << tok;
      EXPECT_GT(out_sc[m], 0.0f);
    }
  }
}

// Regression for P1 #2: top-1 (lanes == used == 1) FP8 W8A8 resident grouped
// GLU -> down (and GLU -> combine) prefill (tokens = 32 > 16) must not write
// packed FP8 into the intermediate buffer when the downstream call cannot
// reuse the sorted route (per_slot_input == false).
TEST(Fp8MoeGpuTest, ResidentTop1Fp8W8A8GluIntoDownAndCombineMatchesReference) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  namespace ir = llmp::ir;
  namespace kn = llmp::kernels;
  constexpr std::uint64_t kW = 128;
  constexpr std::uint64_t kF = 128;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 1;
  constexpr std::uint64_t kTokens = 32;

  const auto wg = Fp8ExpertWeights::Random(kW, kF, kExperts, 4101);
  const auto wu = Fp8ExpertWeights::Random(kW, kF, kExperts, 4102);
  const auto wd = Fp8ExpertWeights::Random(kF, kW, kExperts, 4103);

  std::mt19937 rng(4104);
  std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
  std::uniform_real_distribution<float> dist_wt(0.25f, 1.5f);
  std::uniform_int_distribution<std::int32_t> dist_e(0, static_cast<std::int32_t>(kExperts - 1));

  std::vector<float> x(kTokens * kW);
  for (float& v : x) v = dist_x(rng);
  std::vector<std::int32_t> ids(kTokens * kUsed);
  std::vector<float> weights(kTokens * kUsed);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    ids[t] = dist_e(rng);
    weights[t] = dist_wt(rng);
  }

  // CPU W8A8 reference: quantize x and intermediate per 128-element E4M3 block.
  const auto quantize_rows = [](const std::vector<float>& in, std::uint64_t rows,
                                std::uint64_t cols) {
    std::vector<float> out(in.size(), 0.0f);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t g = 0; g < cols / 128; ++g) {
        float m = 0.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          m = std::max(m, std::abs(in[r * cols + g * 128 + c]));
        }
        const float s = std::max(m, 1e-10f) / 448.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          const std::uint8_t q = EncodeE4m3(in[r * cols + g * 128 + c] / s);
          out[r * cols + g * 128 + c] = DecodeE4m3(q) * s;
        }
      }
    }
    return out;
  };

  const auto x_q = quantize_rows(x, kTokens, kW);
  std::vector<float> ref_mid(kTokens * kF, 0.0f);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    const auto e = static_cast<std::uint64_t>(ids[t]);
    for (std::uint64_t r = 0; r < kF; ++r) {
      double g_acc = 0.0;
      double u_acc = 0.0;
      for (std::uint64_t c = 0; c < kW; ++c) {
        const double xv = static_cast<double>(x_q[t * kW + c]);
        g_acc += static_cast<double>(wg.Value(e, r, c)) * xv;
        u_acc += static_cast<double>(wu.Value(e, r, c)) * xv;
      }
      ref_mid[t * kF + r] = SwiGluRef(static_cast<float>(g_acc), static_cast<float>(u_acc));
    }
  }
  const auto mid_q = quantize_rows(ref_mid, kTokens, kF);
  std::vector<float> ref_down(kTokens * kW, 0.0f);
  std::vector<float> ref_combine(kTokens * kW, 0.0f);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    const auto e = static_cast<std::uint64_t>(ids[t]);
    for (std::uint64_t r = 0; r < kW; ++r) {
      double acc = 0.0;
      for (std::uint64_t c = 0; c < kF; ++c) {
        acc += static_cast<double>(wd.Value(e, r, c)) * static_cast<double>(mid_q[t * kF + c]);
      }
      ref_down[t * kW + r] = static_cast<float>(acc);
      ref_combine[t * kW + r] = static_cast<float>(acc) * weights[t];
    }
  }

  DevBuf<std::uint8_t> d_gc(wg.codes.size()), d_uc(wu.codes.size()), d_dc(wd.codes.size());
  DevBuf<float> d_gs(wg.scales.size()), d_us(wu.scales.size()), d_ds(wd.scales.size());
  DevBuf<float> d_x(x.size()), d_mid(kTokens * kF), d_down(kTokens * kW), d_comb(kTokens * kW);
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_wt(weights.size());
  d_gc.Upload(wg.codes);
  d_uc.Upload(wu.codes);
  d_dc.Upload(wd.codes);
  d_gs.Upload(wg.scales);
  d_us.Upload(wu.scales);
  d_ds.Upload(wd.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);
  d_wt.Upload(weights);

  auto source = kd::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impls = (*source)->Implementations();
  const auto find_impl = [&](std::string_view name) -> const ex::Implementation* {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };
  const auto* glu_impl = find_impl("llmp.decode.grouped_glu.fp8_scaled.split.w8a8");
  const auto* down_impl = find_impl("llmp.decode.grouped.fp8_scaled.split.w8a8");
  const auto* comb_impl = find_impl("llmp.decode.grouped_combine.fp8_scaled.split.w8a8");
  ASSERT_NE(glu_impl, nullptr);
  ASSERT_NE(down_impl, nullptr);
  ASSERT_NE(comb_impl, nullptr);

  const auto read_facts = +[](const void* h) { return *static_cast<const kn::TensorFacts*>(h); };
  const auto make_weight_facts = [&](std::uint64_t code_pitch, std::uint64_t scale_pitch,
                                     void* codes_ptr, void* scales_ptr) {
    kn::TensorFacts cf{};
    cf.type = kn::StorageType::kI8;
    cf.ne = {static_cast<std::int64_t>(code_pitch), static_cast<std::int64_t>(kExperts), 1, 1};
    cf.nb = {1, code_pitch, code_pitch * kExperts, code_pitch * kExperts};
    cf.data = codes_ptr;
    cf.bytes = code_pitch * kExperts;
    cf.contiguous = true;
    cf.current = true;
    cf.extent = cf.bytes;
    kn::TensorFacts sf{};
    sf.type = kn::StorageType::kI8;
    sf.ne = {static_cast<std::int64_t>(scale_pitch), static_cast<std::int64_t>(kExperts), 1, 1};
    sf.nb = {1, scale_pitch, scale_pitch * kExperts, scale_pitch * kExperts};
    sf.data = scales_ptr;
    sf.bytes = scale_pitch * kExperts;
    sf.contiguous = true;
    sf.current = true;
    sf.extent = sf.bytes;
    return std::pair{cf, sf};
  };
  const auto make_dense_facts = [](kn::StorageType st, std::uint64_t elem_bytes,
                                   std::array<std::int64_t, 4> ne, void* ptr) {
    kn::TensorFacts f{};
    f.type = st;
    f.ne = ne;
    f.nb[0] = elem_bytes;
    f.nb[1] = f.nb[0] * static_cast<std::uint64_t>(ne[0]);
    f.nb[2] = f.nb[1] * static_cast<std::uint64_t>(ne[1]);
    f.nb[3] = f.nb[2] * static_cast<std::uint64_t>(ne[2]);
    f.data = ptr;
    f.bytes = f.nb[3] * static_cast<std::uint64_t>(ne[3]);
    f.contiguous = true;
    f.current = true;
    f.extent = f.bytes;
    return f;
  };

  auto wf_gate =
      make_weight_facts(kW * kF, wg.grid_rows * wg.grid_cols * sizeof(float), d_gc.ptr, d_gs.ptr);
  auto wf_up =
      make_weight_facts(kW * kF, wu.grid_rows * wu.grid_cols * sizeof(float), d_uc.ptr, d_us.ptr);
  auto wf_down =
      make_weight_facts(kF * kW, wd.grid_rows * wd.grid_cols * sizeof(float), d_dc.ptr, d_ds.ptr);

  auto f_x = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kTokens), 1, 1}, d_x.ptr);
  auto f_ids = make_dense_facts(
      kn::StorageType::kI32, 4,
      {static_cast<std::int64_t>(kUsed), static_cast<std::int64_t>(kTokens), 1, 1}, d_ids.ptr);
  auto f_mid = make_dense_facts(kn::StorageType::kF32, 4,
                                {static_cast<std::int64_t>(kF), static_cast<std::int64_t>(kUsed),
                                 static_cast<std::int64_t>(kTokens), 1},
                                d_mid.ptr);
  auto f_down = make_dense_facts(kn::StorageType::kF32, 4,
                                 {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kUsed),
                                  static_cast<std::int64_t>(kTokens), 1},
                                 d_down.ptr);
  auto f_wt = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kUsed), static_cast<std::int64_t>(kTokens), 1, 1}, d_wt.ptr);
  auto f_comb = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kTokens), 1, 1}, d_comb.ptr);

  const auto make_weight_op = [&](std::uint64_t k, std::uint64_t n, std::uint16_t role,
                                  std::pair<kn::TensorFacts, kn::TensorFacts>& wf) {
    kn::SelectedOperand op{};
    op.desc.format = Block128ExpertFormat(k, n, kExperts);
    op.desc.format.params.fp8_inputs = true;
    op.expert_weight =
        ir::WeightRef{.stage = 0, .component = 2, .role = role, .expert_array = true};
    op.parts = {{fm::PartRole::kCodes, kn::TensorRef(&wf.first, read_facts)},
                {fm::PartRole::kBlockScales, kn::TensorRef(&wf.second, read_facts)}};
    op.tensor = op.parts[0].tensor;
    return op;
  };
  const auto make_dense_op = [&](fm::Encoding enc, std::initializer_list<std::uint64_t> shape,
                                 kn::TensorFacts& facts) {
    kn::SelectedOperand op{};
    op.desc.format = ir::Dense(enc, ir::ShapeOf(shape));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kn::TensorRef(&facts, read_facts);
    return op;
  };

  auto op_gate = make_weight_op(kW, kF, 8, wf_gate);
  auto op_up = make_weight_op(kW, kF, 9, wf_up);
  auto op_down_w = make_weight_op(kF, kW, 10, wf_down);
  auto op_x = make_dense_op(fm::Encoding::kF32, {kW, kTokens}, f_x);
  auto op_ids = make_dense_op(fm::Encoding::kI32, {kUsed, kTokens}, f_ids);
  auto op_mid = make_dense_op(fm::Encoding::kF32, {kF, kUsed, kTokens}, f_mid);
  op_mid.id = ir::TensorId{100};
  op_mid.sole_consumer = true;
  auto op_down_out = make_dense_op(fm::Encoding::kF32, {kW, kUsed, kTokens}, f_down);
  auto op_wt = make_dense_op(fm::Encoding::kF32, {kUsed, kTokens}, f_wt);
  auto op_comb_out = make_dense_op(fm::Encoding::kF32, {kW, kTokens}, f_comb);

  ir::Node glu_node{};
  glu_node.key = ir::Fused(ir::FusedKind::kMatMulIdGlu);
  glu_node.nsrc = 4;
  glu_node.nout = 1;
  ir::MoeExpertsParams glu_params{};
  glu_params.glu.kind = ir::GluKind::kSwiGlu;
  glu_params.hidden = static_cast<std::uint32_t>(kF);
  std::memcpy(glu_node.params.data(), &glu_params, sizeof(glu_params));

  ir::Node down_node{};
  down_node.key = ir::Primitive(ir::Op::kMatMulId);
  down_node.nsrc = 3;
  down_node.nout = 1;

  ir::Node comb_node{};
  comb_node.key = ir::Fused(ir::FusedKind::kMatMulIdCombine);
  comb_node.nsrc = 4;
  comb_node.nout = 1;

  const std::array<kn::SelectedOperand, 4> glu_ins{op_gate, op_up, op_x, op_ids};
  const std::array<kn::SelectedOperand, 1> glu_outs{op_mid};
  auto glu_call = (*source)->Lower(*glu_impl, glu_node, glu_ins, glu_outs);
  ASSERT_TRUE(glu_call) << glu_call.error().detail;

  const std::array<kn::SelectedOperand, 3> down_ins{op_down_w, op_mid, op_ids};
  const std::array<kn::SelectedOperand, 1> down_outs{op_down_out};
  auto down_call = (*source)->Lower(*down_impl, down_node, down_ins, down_outs);
  ASSERT_TRUE(down_call) << down_call.error().detail;

  const std::array<kn::SelectedOperand, 4> comb_ins{op_down_w, op_mid, op_ids, op_wt};
  const std::array<kn::SelectedOperand, 1> comb_outs{op_comb_out};
  auto comb_call = (*source)->Lower(*comb_impl, comb_node, comb_ins, comb_outs);
  ASSERT_TRUE(comb_call) << comb_call.error().detail;

  auto dev = llmp::providers::OpenDevice(0);
  ASSERT_TRUE(dev);
  auto& exec = *dev->execution;
  auto stream = exec.CreateStream();
  ASSERT_TRUE(stream);
  auto native = exec.Submission(*stream);
  ASSERT_TRUE(native);

  const std::uint64_t ws_bytes = std::max(
      {(*glu_call)->scratch_bytes(), (*down_call)->scratch_bytes(), (*comb_call)->scratch_bytes()});
  void* d_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&d_ws, ws_bytes + 256), cudaSuccess);
  const auto aligned_ws = (reinterpret_cast<std::uintptr_t>(d_ws) + 255U) & ~std::uintptr_t{255U};
  const kn::SelectedWorkspace ws{.base = aligned_ws, .bytes = ws_bytes};

  // Case A: GLU -> ResidentBoundCall (down projection) with lanes == used == 1.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down) << b_down.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_TRUE((*b_down)->Run(*native)) << "down run failed";
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native->handle)), cudaSuccess);
    const auto got = d_down.Download();
    const auto err = Compare(got, ref_down);
    EXPECT_LT(err.rel_rms, 1e-3) << "top-1 GLU->down max_abs=" << err.max_abs;
  }

  // Case B: GLU -> ResidentCombineBoundCall (down+combine) with lanes == used == 1.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_comb = (*comb_call)->Bind(*comb_impl, **launch, ws);
    ASSERT_TRUE(b_comb) << b_comb.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_TRUE((*b_comb)->Run(*native)) << "combine run failed";
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native->handle)), cudaSuccess);
    const auto got = d_comb.Download();
    const auto err = Compare(got, ref_combine);
    EXPECT_LT(err.rel_rms, 1e-3) << "top-1 GLU->combine max_abs=" << err.max_abs;
  }

  cudaFree(d_ws);
}

// Regression for P1: top-2 (lanes == used == 2) FP8 W8A8 resident grouped
// GLU -> InvalidateScratchCache() (+ workspace clobber) -> down / combine must
// preserve the packed FP8 handoff (and sorted pair_out mapping) instead of
// misinterpreting packed FP8 bytes as F32 or scrambling per-expert slots.
TEST(Fp8MoeGpuTest, ResidentTop2Fp8W8A8GluInvalidateScratchCacheMatchesReference) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  namespace ir = llmp::ir;
  namespace kn = llmp::kernels;
  constexpr std::uint64_t kW = 128;
  constexpr std::uint64_t kF = 128;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;
  constexpr std::uint64_t kTokens = 32;
  constexpr std::uint64_t kPairs = kTokens * kUsed;

  const auto wg = Fp8ExpertWeights::Random(kW, kF, kExperts, 5101);
  const auto wu = Fp8ExpertWeights::Random(kW, kF, kExperts, 5102);
  const auto wd = Fp8ExpertWeights::Random(kF, kW, kExperts, 5103);

  std::mt19937 rng(5104);
  std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
  std::uniform_real_distribution<float> dist_wt(0.25f, 1.5f);
  std::uniform_int_distribution<std::int32_t> dist_e(0, static_cast<std::int32_t>(kExperts - 1));

  std::vector<float> x(kTokens * kW);
  for (float& v : x) v = dist_x(rng);
  std::vector<std::int32_t> ids(kPairs);
  std::vector<float> weights(kPairs);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    const std::int32_t e0 = dist_e(rng);
    std::int32_t e1 = dist_e(rng);
    while (e1 == e0) e1 = dist_e(rng);
    ids[(t * kUsed) + 0] = e0;
    ids[(t * kUsed) + 1] = e1;
    weights[(t * kUsed) + 0] = dist_wt(rng);
    weights[(t * kUsed) + 1] = dist_wt(rng);
  }

  const auto quantize_rows = [](const std::vector<float>& in, std::uint64_t rows,
                                std::uint64_t cols) {
    std::vector<float> out(in.size(), 0.0f);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t g = 0; g < cols / 128; ++g) {
        float m = 0.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          m = std::max(m, std::abs(in[r * cols + g * 128 + c]));
        }
        const float s = std::max(m, 1e-10f) / 448.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          const std::uint8_t q = EncodeE4m3(in[r * cols + g * 128 + c] / s);
          out[r * cols + g * 128 + c] = DecodeE4m3(q) * s;
        }
      }
    }
    return out;
  };

  const auto x_q = quantize_rows(x, kTokens, kW);
  std::vector<float> ref_mid(kPairs * kF, 0.0f);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    for (std::uint64_t j = 0; j < kUsed; ++j) {
      const std::uint64_t slot = (t * kUsed) + j;
      const auto e = static_cast<std::uint64_t>(ids[slot]);
      for (std::uint64_t r = 0; r < kF; ++r) {
        double g_acc = 0.0;
        double u_acc = 0.0;
        for (std::uint64_t c = 0; c < kW; ++c) {
          const double xv = static_cast<double>(x_q[(t * kW) + c]);
          g_acc += static_cast<double>(wg.Value(e, r, c)) * xv;
          u_acc += static_cast<double>(wu.Value(e, r, c)) * xv;
        }
        ref_mid[(slot * kF) + r] = SwiGluRef(static_cast<float>(g_acc), static_cast<float>(u_acc));
      }
    }
  }
  const auto mid_q = quantize_rows(ref_mid, kPairs, kF);
  std::vector<float> ref_down(kPairs * kW, 0.0f);
  std::vector<float> ref_combine(kTokens * kW, 0.0f);
  for (std::uint64_t t = 0; t < kTokens; ++t) {
    for (std::uint64_t r = 0; r < kW; ++r) {
      double comb_acc = 0.0;
      for (std::uint64_t j = 0; j < kUsed; ++j) {
        const std::uint64_t slot = (t * kUsed) + j;
        const auto e = static_cast<std::uint64_t>(ids[slot]);
        double acc = 0.0;
        for (std::uint64_t c = 0; c < kF; ++c) {
          acc +=
              static_cast<double>(wd.Value(e, r, c)) * static_cast<double>(mid_q[(slot * kF) + c]);
        }
        ref_down[(slot * kW) + r] = static_cast<float>(acc);
        comb_acc += acc * static_cast<double>(weights[slot]);
      }
      ref_combine[(t * kW) + r] = static_cast<float>(comb_acc);
    }
  }

  DevBuf<std::uint8_t> d_gc(wg.codes.size()), d_uc(wu.codes.size()), d_dc(wd.codes.size());
  DevBuf<float> d_gs(wg.scales.size()), d_us(wu.scales.size()), d_ds(wd.scales.size());
  DevBuf<float> d_x(x.size()), d_mid(kPairs * kF), d_down(kPairs * kW), d_comb(kTokens * kW);
  DevBuf<std::int32_t> d_ids(ids.size());
  DevBuf<float> d_wt(weights.size());
  d_gc.Upload(wg.codes);
  d_uc.Upload(wu.codes);
  d_dc.Upload(wd.codes);
  d_gs.Upload(wg.scales);
  d_us.Upload(wu.scales);
  d_ds.Upload(wd.scales);
  d_x.Upload(x);
  d_ids.Upload(ids);
  d_wt.Upload(weights);

  auto source = kd::ResidentGroupedSelectedSource();
  ASSERT_TRUE(source) << source.error();
  const auto impls = (*source)->Implementations();
  const auto find_impl = [&](std::string_view name) -> const ex::Implementation* {
    const auto it = std::ranges::find(impls, name, &ex::Implementation::name);
    return it == impls.end() ? nullptr : &*it;
  };
  const auto* glu_impl = find_impl("llmp.decode.grouped_glu.fp8_scaled.split.w8a8");
  const auto* down_impl = find_impl("llmp.decode.grouped.fp8_scaled.split.w8a8");
  const auto* comb_impl = find_impl("llmp.decode.grouped_combine.fp8_scaled.split.w8a8");
  ASSERT_NE(glu_impl, nullptr);
  ASSERT_NE(down_impl, nullptr);
  ASSERT_NE(comb_impl, nullptr);

  const auto read_facts = +[](const void* h) { return *static_cast<const kn::TensorFacts*>(h); };
  const auto make_weight_facts = [&](std::uint64_t code_pitch, std::uint64_t scale_pitch,
                                     void* codes_ptr, void* scales_ptr) {
    kn::TensorFacts cf{};
    cf.type = kn::StorageType::kI8;
    cf.ne = {static_cast<std::int64_t>(code_pitch), static_cast<std::int64_t>(kExperts), 1, 1};
    cf.nb = {1, code_pitch, code_pitch * kExperts, code_pitch * kExperts};
    cf.data = codes_ptr;
    cf.bytes = code_pitch * kExperts;
    cf.contiguous = true;
    cf.current = true;
    cf.extent = cf.bytes;
    kn::TensorFacts sf{};
    sf.type = kn::StorageType::kI8;
    sf.ne = {static_cast<std::int64_t>(scale_pitch), static_cast<std::int64_t>(kExperts), 1, 1};
    sf.nb = {1, scale_pitch, scale_pitch * kExperts, scale_pitch * kExperts};
    sf.data = scales_ptr;
    sf.bytes = scale_pitch * kExperts;
    sf.contiguous = true;
    sf.current = true;
    sf.extent = sf.bytes;
    return std::pair{cf, sf};
  };
  const auto make_dense_facts = [](kn::StorageType st, std::uint64_t elem_bytes,
                                   std::array<std::int64_t, 4> ne, void* ptr) {
    kn::TensorFacts f{};
    f.type = st;
    f.ne = ne;
    f.nb[0] = elem_bytes;
    f.nb[1] = f.nb[0] * static_cast<std::uint64_t>(ne[0]);
    f.nb[2] = f.nb[1] * static_cast<std::uint64_t>(ne[1]);
    f.nb[3] = f.nb[2] * static_cast<std::uint64_t>(ne[2]);
    f.data = ptr;
    f.bytes = f.nb[3] * static_cast<std::uint64_t>(ne[3]);
    f.contiguous = true;
    f.current = true;
    f.extent = f.bytes;
    return f;
  };

  auto wf_gate =
      make_weight_facts(kW * kF, wg.grid_rows * wg.grid_cols * sizeof(float), d_gc.ptr, d_gs.ptr);
  auto wf_up =
      make_weight_facts(kW * kF, wu.grid_rows * wu.grid_cols * sizeof(float), d_uc.ptr, d_us.ptr);
  auto wf_down =
      make_weight_facts(kF * kW, wd.grid_rows * wd.grid_cols * sizeof(float), d_dc.ptr, d_ds.ptr);

  auto f_x = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kTokens), 1, 1}, d_x.ptr);
  auto f_ids = make_dense_facts(
      kn::StorageType::kI32, 4,
      {static_cast<std::int64_t>(kUsed), static_cast<std::int64_t>(kTokens), 1, 1}, d_ids.ptr);
  auto f_mid = make_dense_facts(kn::StorageType::kF32, 4,
                                {static_cast<std::int64_t>(kF), static_cast<std::int64_t>(kUsed),
                                 static_cast<std::int64_t>(kTokens), 1},
                                d_mid.ptr);
  auto f_down = make_dense_facts(kn::StorageType::kF32, 4,
                                 {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kUsed),
                                  static_cast<std::int64_t>(kTokens), 1},
                                 d_down.ptr);
  auto f_wt = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kUsed), static_cast<std::int64_t>(kTokens), 1, 1}, d_wt.ptr);
  auto f_comb = make_dense_facts(
      kn::StorageType::kF32, 4,
      {static_cast<std::int64_t>(kW), static_cast<std::int64_t>(kTokens), 1, 1}, d_comb.ptr);

  const auto make_weight_op = [&](std::uint64_t k, std::uint64_t n, std::uint16_t role,
                                  std::pair<kn::TensorFacts, kn::TensorFacts>& wf) {
    kn::SelectedOperand op{};
    op.desc.format = Block128ExpertFormat(k, n, kExperts);
    op.desc.format.params.fp8_inputs = true;
    op.expert_weight =
        ir::WeightRef{.stage = 0, .component = 2, .role = role, .expert_array = true};
    op.parts = {{fm::PartRole::kCodes, kn::TensorRef(&wf.first, read_facts)},
                {fm::PartRole::kBlockScales, kn::TensorRef(&wf.second, read_facts)}};
    op.tensor = op.parts[0].tensor;
    return op;
  };
  const auto make_dense_op = [&](fm::Encoding enc, std::initializer_list<std::uint64_t> shape,
                                 kn::TensorFacts& facts) {
    kn::SelectedOperand op{};
    op.desc.format = ir::Dense(enc, ir::ShapeOf(shape));
    op.desc.nb = ir::NaturalStrides(op.desc.format);
    op.tensor = kn::TensorRef(&facts, read_facts);
    return op;
  };

  auto op_gate = make_weight_op(kW, kF, 8, wf_gate);
  auto op_up = make_weight_op(kW, kF, 9, wf_up);
  auto op_down_w = make_weight_op(kF, kW, 10, wf_down);
  auto op_x = make_dense_op(fm::Encoding::kF32, {kW, kTokens}, f_x);
  auto op_ids = make_dense_op(fm::Encoding::kI32, {kUsed, kTokens}, f_ids);
  auto op_mid = make_dense_op(fm::Encoding::kF32, {kF, kUsed, kTokens}, f_mid);
  op_mid.id = ir::TensorId{100};
  op_mid.sole_consumer = true;
  auto op_mid_shared = op_mid;
  op_mid_shared.sole_consumer = false;
  auto op_mid_other = op_mid;
  op_mid_other.id = ir::TensorId{200};
  auto op_down_out = make_dense_op(fm::Encoding::kF32, {kW, kUsed, kTokens}, f_down);
  auto op_wt = make_dense_op(fm::Encoding::kF32, {kUsed, kTokens}, f_wt);
  auto op_comb_out = make_dense_op(fm::Encoding::kF32, {kW, kTokens}, f_comb);

  ir::Node glu_node{};
  glu_node.key = ir::Fused(ir::FusedKind::kMatMulIdGlu);
  glu_node.nsrc = 4;
  glu_node.nout = 1;
  ir::MoeExpertsParams glu_params{};
  glu_params.glu.kind = ir::GluKind::kSwiGlu;
  glu_params.hidden = static_cast<std::uint32_t>(kF);
  std::memcpy(glu_node.params.data(), &glu_params, sizeof(glu_params));

  ir::Node down_node{};
  down_node.key = ir::Primitive(ir::Op::kMatMulId);
  down_node.nsrc = 3;
  down_node.nout = 1;

  ir::Node comb_node{};
  comb_node.key = ir::Fused(ir::FusedKind::kMatMulIdCombine);
  comb_node.nsrc = 4;
  comb_node.nout = 1;

  const std::array<kn::SelectedOperand, 4> glu_ins{op_gate, op_up, op_x, op_ids};
  const std::array<kn::SelectedOperand, 1> glu_outs{op_mid};
  auto glu_call = (*source)->Lower(*glu_impl, glu_node, glu_ins, glu_outs);
  ASSERT_TRUE(glu_call) << glu_call.error().detail;

  const std::array<kn::SelectedOperand, 1> glu_shared_outs{op_mid_shared};
  auto glu_shared_call = (*source)->Lower(*glu_impl, glu_node, glu_ins, glu_shared_outs);
  ASSERT_TRUE(glu_shared_call) << glu_shared_call.error().detail;

  const std::array<kn::SelectedOperand, 3> down_ins{op_down_w, op_mid, op_ids};
  const std::array<kn::SelectedOperand, 1> down_outs{op_down_out};
  auto down_call = (*source)->Lower(*down_impl, down_node, down_ins, down_outs);
  ASSERT_TRUE(down_call) << down_call.error().detail;

  const std::array<kn::SelectedOperand, 3> down_other_ins{op_down_w, op_mid_other, op_ids};
  auto down_other_call = (*source)->Lower(*down_impl, down_node, down_other_ins, down_outs);
  ASSERT_TRUE(down_other_call) << down_other_call.error().detail;

  const std::array<kn::SelectedOperand, 4> comb_ins{op_down_w, op_mid, op_ids, op_wt};
  const std::array<kn::SelectedOperand, 1> comb_outs{op_comb_out};
  auto comb_call = (*source)->Lower(*comb_impl, comb_node, comb_ins, comb_outs);
  ASSERT_TRUE(comb_call) << comb_call.error().detail;

  auto dev = llmp::providers::OpenDevice(0);
  ASSERT_TRUE(dev);
  auto& exec = *dev->execution;
  auto stream = exec.CreateStream();
  ASSERT_TRUE(stream);
  auto native = exec.Submission(*stream);
  ASSERT_TRUE(native);
  auto* const cuda_stream = static_cast<cudaStream_t>(native->handle);

  const std::uint64_t ws_bytes = std::max(
      {(*glu_call)->scratch_bytes(), (*down_call)->scratch_bytes(), (*comb_call)->scratch_bytes()});
  void* d_ws = nullptr;
  ASSERT_EQ(cudaMalloc(&d_ws, ws_bytes + 256), cudaSuccess);
  const auto aligned_ws = (reinterpret_cast<std::uintptr_t>(d_ws) + 255U) & ~std::uintptr_t{255U};
  const kn::SelectedWorkspace ws{.base = aligned_ws, .bytes = ws_bytes};

  // Case A: GLU -> workspace clobber + InvalidateScratchCache() -> ResidentBoundCall.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down) << b_down.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_EQ(cudaMemsetAsync(d_ws, 0xA5, ws_bytes + 256, cuda_stream), cudaSuccess);
    (*launch)->InvalidateScratchCache();
    ASSERT_TRUE((*b_down)->Run(*native)) << "down run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got = d_down.Download();
    const auto err = Compare(got, ref_down);
    EXPECT_LT(err.rel_rms, 1e-3) << "top-2 GLU->InvalidateScratchCache->down max_abs="
                                 << err.max_abs;
  }

  // Case B: GLU -> workspace clobber + InvalidateScratchCache() -> ResidentCombineBoundCall.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_comb = (*comb_call)->Bind(*comb_impl, **launch, ws);
    ASSERT_TRUE(b_comb) << b_comb.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_EQ(cudaMemsetAsync(d_ws, 0x5A, ws_bytes + 256, cuda_stream), cudaSuccess);
    (*launch)->InvalidateScratchCache();
    ASSERT_TRUE((*b_comb)->Run(*native)) << "combine run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got = d_comb.Download();
    const auto err = Compare(got, ref_combine);
    EXPECT_LT(err.rel_rms, 1e-3) << "top-2 GLU->InvalidateScratchCache->combine max_abs="
                                 << err.max_abs;
  }

  // Case C: Adjacent fast path (no InvalidateScratchCache) still matches reference.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down) << b_down.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_TRUE((*b_down)->Run(*native)) << "down run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got = d_down.Download();
    const auto err = Compare(got, ref_down);
    EXPECT_LT(err.rel_rms, 1e-3) << "top-2 adjacent GLU->down max_abs=" << err.max_abs;
  }

  // Case D: Two readers of the same GLU output both get exact F32 values (no
  // second-reader corruption from a cleared FP8 format marker).
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down1 = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down1) << b_down1.error().detail;
    auto b_down2 = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down2) << b_down2.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu run failed";
    ASSERT_TRUE((*b_down1)->Run(*native)) << "down1 run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got1 = d_down.Download();
    EXPECT_LT(Compare(got1, ref_down).rel_rms, 1e-3) << "two-reader down1 mismatch";
    ASSERT_TRUE((*b_down2)->Run(*native)) << "down2 run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got2 = d_down.Download();
    EXPECT_LT(Compare(got2, ref_down).rel_rms, 1e-3) << "two-reader down2 mismatch";
  }

  // Case E: Storage-reuse probe — GLU_1 runs (paired with down1), then an
  // ordinary F32 write replaces y_buf before an unrelated down2 reads y_buf.
  // down2 must NOT inherit GLU_1's stale FP8 marker.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down1 = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down1) << b_down1.error().detail;
    // Bind an unrelated second GLU+down pair so b_down2 has a distinct owner.
    auto b_glu2 = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu2) << b_glu2.error().detail;
    auto b_down2 = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down2) << b_down2.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu1 run failed";
    // Overwrite d_mid with plain F32 values (simulating storage reuse by a
    // distinct F32 tensor) and invoke b_down2 directly.
    std::vector<float> f32_input(kPairs * kF, 0.5F);
    ASSERT_EQ(cudaMemcpyAsync(d_mid.ptr, f32_input.data(), f32_input.size() * sizeof(float),
                              cudaMemcpyHostToDevice, cuda_stream),
              cudaSuccess);
    ASSERT_TRUE((*b_down2)->Run(*native)) << "down2 run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got = d_down.Download();
    const auto f32_q = quantize_rows(f32_input, kPairs, kF);
    std::vector<float> ref_f32(kPairs * kW, 0.0f);
    for (std::uint64_t t = 0; t < kTokens; ++t) {
      for (std::uint64_t r = 0; r < kW; ++r) {
        for (std::uint64_t j = 0; j < kUsed; ++j) {
          const std::uint64_t slot = (t * kUsed) + j;
          const auto e = static_cast<std::uint64_t>(ids[slot]);
          double acc = 0.0;
          for (std::uint64_t c = 0; c < kF; ++c) {
            acc += static_cast<double>(wd.Value(e, r, c)) *
                   static_cast<double>(f32_q[(slot * kF) + c]);
          }
          ref_f32[(slot * kW) + r] = static_cast<float>(acc);
        }
      }
    }
    const auto err = Compare(got, ref_f32);
    EXPECT_LT(err.rel_rms, 1e-3) << "storage-reuse down2 mismatch max_abs=" << err.max_abs;
  }

  // Case F: Ordinary F32 reader alongside a paired down projection
  // (sole_consumer == false) forces GLU to emit plain F32 into d_mid.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_shared_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down = (*down_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down) << b_down.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu_shared run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto mid_got = d_mid.Download();
    const auto mid_err = Compare(mid_got, ref_mid);
    EXPECT_LT(mid_err.rel_rms, 1e-2)
        << "ordinary F32 reader saw corrupted d_mid max_abs=" << mid_err.max_abs;
    ASSERT_TRUE((*b_down)->Run(*native)) << "down after glu_shared failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto down_got = d_down.Download();
    EXPECT_LT(Compare(down_got, ref_down).rel_rms, 1e-3);
  }

  // Case G: Distinct logical TensorId (200 vs 100) reusing the same physical
  // d_mid address must never pair with GLU_1 or inherit its packed FP8 marker.
  {
    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu) << b_glu.error().detail;
    auto b_down_other = (*down_other_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down_other) << b_down_other.error().detail;
    ASSERT_TRUE((*b_glu)->Run(*native)) << "glu1 run failed";
    std::vector<float> f32_input(kPairs * kF, 0.5F);
    ASSERT_EQ(cudaMemcpyAsync(d_mid.ptr, f32_input.data(), f32_input.size() * sizeof(float),
                              cudaMemcpyHostToDevice, cuda_stream),
              cudaSuccess);
    ASSERT_TRUE((*b_down_other)->Run(*native)) << "down_other run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto got = d_down.Download();
    const auto f32_q = quantize_rows(f32_input, kPairs, kF);
    std::vector<float> ref_f32(kPairs * kW, 0.0f);
    for (std::uint64_t t = 0; t < kTokens; ++t) {
      for (std::uint64_t r = 0; r < kW; ++r) {
        for (std::uint64_t j = 0; j < kUsed; ++j) {
          const std::uint64_t slot = (t * kUsed) + j;
          const auto e = static_cast<std::uint64_t>(ids[slot]);
          double acc = 0.0;
          for (std::uint64_t c = 0; c < kF; ++c) {
            acc += static_cast<double>(wd.Value(e, r, c)) *
                   static_cast<double>(f32_q[(slot * kF) + c]);
          }
          ref_f32[(slot * kW) + r] = static_cast<float>(acc);
        }
      }
    }
    const auto err = Compare(got, ref_f32);
    EXPECT_LT(err.rel_rms, 1e-3) << "distinct TensorId buffer-reuse mismatch max_abs="
                                 << err.max_abs;
  }

  // Case H: Cross-graph binding on a shared launch — Graph A binds GLU_A
  // (sole_consumer == true, consumed by an ordinary F32 op in Graph A), then
  // Graph B binds DOWN_B on the same launch with a distinct TensorRef handle
  // carrying the same numeric TensorId, device address, and routing geometry.
  // Graph B must never pair with GLU_A or corrupt Graph A's F32 output.
  {
    kn::TensorFacts f_mid_graph_b = f_mid;
    auto op_mid_graph_b = make_dense_op(fm::Encoding::kF32, {kF, kUsed, kTokens}, f_mid_graph_b);
    op_mid_graph_b.id = op_mid.id;  // same numeric ID, distinct TensorRef handle
    const std::array<kn::SelectedOperand, 3> down_b_ins{op_down_w, op_mid_graph_b, op_ids};
    auto down_b_call = (*source)->Lower(*down_impl, down_node, down_b_ins, down_outs);
    ASSERT_TRUE(down_b_call) << down_b_call.error().detail;

    auto launch = (*source)->Launch(0, exec, *stream, {});
    ASSERT_TRUE(launch) << launch.error().detail;
    auto b_glu_a = (*glu_call)->Bind(*glu_impl, **launch, ws);
    ASSERT_TRUE(b_glu_a) << b_glu_a.error().detail;
    ASSERT_TRUE((*b_glu_a)->Run(*native)) << "graph A first run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    EXPECT_LT(Compare(d_mid.Download(), ref_mid).rel_rms, 1e-2) << "graph A initial F32 mismatch";

    auto b_down_b = (*down_b_call)->Bind(*down_impl, **launch, ws);
    ASSERT_TRUE(b_down_b) << b_down_b.error().detail;
    // Graph B never runs; run Graph A again and verify d_mid stays plain F32.
    ASSERT_TRUE((*b_glu_a)->Run(*native)) << "graph A second run failed";
    ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
    const auto mid_after = d_mid.Download();
    const auto mid_err = Compare(mid_after, ref_mid);
    EXPECT_LT(mid_err.rel_rms, 1e-2)
        << "cross-graph bind corrupted graph A F32 output max_abs=" << mid_err.max_abs;
  }

  cudaFree(d_ws);
}

TEST(Fp8MoeGpuTest, PerTensorOdd64KTailDecodeAndPrefillW8A8) {
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image";
  for (const std::uint64_t k : {64ULL, 192ULL, 1856ULL}) {
    constexpr std::uint64_t n = 128;
    constexpr std::uint64_t experts = 4;
    constexpr std::uint64_t used = 2;
    for (const bool prefill : {false, true}) {
      const std::uint64_t tokens = prefill ? 64ULL : 2ULL;
      const std::uint64_t pairs = tokens * used;
      SCOPED_TRACE(testing::Message() << "k=" << k << " prefill=" << prefill);

      std::mt19937 rng(static_cast<std::uint32_t>(k + (prefill ? 1000 : 0)));
      std::uniform_real_distribution<float> dist_w(-2.0f, 2.0f);
      std::uniform_real_distribution<float> dist_s(0.05f, 0.2f);
      std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);

      std::vector<std::uint8_t> codes(experts * n * k);
      std::vector<float> scales(experts);
      for (auto& c : codes) c = EncodeE4m3(dist_w(rng));
      for (auto& s : scales) s = dist_s(rng);

      std::vector<float> x(tokens * k);
      for (auto& v : x) v = dist_x(rng);
      std::vector<std::int32_t> ids(pairs);
      for (std::uint64_t t = 0; t < tokens; ++t) {
        ids[t * used] = static_cast<std::int32_t>(t % experts);
        ids[t * used + 1] = static_cast<std::int32_t>((t + 1) % experts);
      }

      // Quantize input per 128-col group with odd 64-elem tail for W8A8 reference.
      std::vector<float> x_ref = x;
      if (prefill) {
        const std::uint64_t groups = (k + 127ULL) >> 7U;
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t g = 0; g < groups; ++g) {
            const std::uint64_t c0 = g * 128ULL;
            const std::uint64_t c1 = std::min(c0 + std::uint64_t{128}, k);
            float m = 0.0f;
            for (std::uint64_t c = c0; c < c1; ++c) m = std::max(m, std::fabs(x[t * k + c]));
            const float s = std::max(m, 1e-10f) / 448.0f;
            for (std::uint64_t c = c0; c < c1; ++c) {
              x_ref[t * k + c] = DecodeE4m3(EncodeE4m3(x[t * k + c] / s)) * s;
            }
          }
        }
      }

      std::vector<float> ref(pairs * n, 0.0f);
      for (std::uint64_t t = 0; t < tokens; ++t) {
        for (std::uint64_t j = 0; j < used; ++j) {
          const std::uint64_t slot = t * used + j;
          const auto e = static_cast<std::uint64_t>(ids[slot]);
          for (std::uint64_t r = 0; r < n; ++r) {
            double acc = 0.0;
            for (std::uint64_t c = 0; c < k; ++c) {
              acc += static_cast<double>(DecodeE4m3(codes[(e * n + r) * k + c]) * scales[e]) *
                     static_cast<double>(x_ref[t * k + c]);
            }
            ref[slot * n + r] = static_cast<float>(acc);
          }
        }
      }

      DevBuf<std::uint8_t> d_codes(codes.size());
      DevBuf<float> d_scales(scales.size());
      DevBuf<float> d_x(x.size());
      DevBuf<std::int32_t> d_ids(ids.size());
      DevBuf<float> d_y(pairs * n);
      d_codes.Upload(codes);
      d_scales.Upload(scales);
      d_x.Upload(x);
      d_ids.Upload(ids);

      fm::TensorFormat fmt3{};
      fmt3.encoding = fm::Encoding::kFp8Scaled;
      fmt3.layout = fm::Layout::kSplit;
      fmt3.stacked = 1;
      fmt3.params = fm::EncodingParams{.block_rows = static_cast<std::uint32_t>(n),
                                       .block_cols = static_cast<std::uint32_t>(k)};
      fmt3.shape = {.ne = {k, n, experts, 1}, .rank = 3};
      auto fmt1 = fmt3;
      fmt1.shape = {.ne = {k, n, 1, 1}, .rank = 2};

      const std::uint64_t code_pitch = n * k;
      const std::uint64_t scale_pitch = sizeof(float);
      const std::array<kd::PitchedExpertPart, 2> parts = {{
          {.role = fm::PartRole::kCodes,
           .address = reinterpret_cast<std::uintptr_t>(d_codes.ptr),
           .bytes = codes.size(),
           .matrix_pitch = code_pitch},
          {.role = fm::PartRole::kBlockScales,
           .address = reinterpret_cast<std::uintptr_t>(d_scales.ptr),
           .bytes = scales.size() * sizeof(float),
           .matrix_pitch = scale_pitch},
      }};
      std::vector<kd::Operand> table(experts);
      ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, table));

      const std::uint64_t scratch_bytes =
          prefill ? kd::Fp8GroupedW8A8ScratchBytes(tokens, k) : 0ULL;
      if (prefill) ASSERT_GT(scratch_bytes, 0ULL);
      DevBuf<std::uint8_t> d_scratch(scratch_bytes);
      DevBuf<kd::Operand> d_desc(experts);
      DevBuf<std::int32_t> d_offsets(experts + 1);
      DevBuf<std::int32_t> d_pair_rows(pairs);
      DevBuf<std::int32_t> d_pair_out(pairs);
      DevBuf<std::uint32_t> d_active(experts);
      const kd::ResidentRoute route{.first = table[0],
                                    .data_pitch = code_pitch,
                                    .scales_pitch = scale_pitch,
                                    .experts = static_cast<std::uint32_t>(experts),
                                    .ids = d_ids.ptr,
                                    .ids_stride = used,
                                    .used = static_cast<std::uint32_t>(used),
                                    .tokens = static_cast<std::uint32_t>(tokens),
                                    .per_slot_input = false,
                                    .groups = static_cast<std::uint32_t>(experts),
                                    .descriptors = d_desc.ptr,
                                    .offsets = d_offsets.ptr,
                                    .pair_rows = d_pair_rows.ptr,
                                    .pair_out = d_pair_out.ptr,
                                    .active_experts = d_active.ptr};
      ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

      const auto st = kd::RunGrouped({.format = fmt1,
                                      .experts = d_desc.ptr,
                                      .experts_count = experts,
                                      .first = 0,
                                      .outputs = n,
                                      .offsets = d_offsets.ptr,
                                      .pair_rows = d_pair_rows.ptr,
                                      .pair_out = d_pair_out.ptr,
                                      .pairs = pairs,
                                      .x = d_x.ptr,
                                      .x_rows = tokens,
                                      .x_stride = k,
                                      .y = d_y.ptr,
                                      .y_rows = pairs,
                                      .y_stride = n,
                                      .rows_hint = tokens,
                                      .by_rows = !prefill,
                                      .fp8_w8a8 = prefill,
                                      .scratch = prefill ? d_scratch.ptr : nullptr,
                                      .scratch_bytes = scratch_bytes},
                                     nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto err = Compare(d_y.Download(), ref);
      EXPECT_LT(err.rel_rms, prefill ? 2e-3 : 1e-5) << "max_abs=" << err.max_abs;
    }
  }
}

// Direct GPU reference tests for fused FP8 kRelu2 on both vector decode
// (by_rows=true, rows=1,2,4) and W8A8 prefill (fp8_w8a8=true, F32 and BF16 out),
// plus tensor-scale/block-scale FP8 outputs.
TEST(Fp8MoeGpuTest, Fp8Relu2VectorAndW8A8PrefillMatchReference) {
  namespace ir = llmp::ir;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;

  const auto w = Fp8ExpertWeights::Random(kK, kN, kExperts, 6101);
  DevBuf<std::uint8_t> d_codes(w.codes.size());
  DevBuf<float> d_scales(w.scales.size());
  d_codes.Upload(w.codes);
  d_scales.Upload(w.scales);

  const fm::TensorFormat fmt3 = Block128ExpertFormat(kK, kN, kExperts);
  const fm::TensorFormat fmt1 = Block128OneFormat(kK, kN);
  const std::uint64_t code_pitch = kK * kN;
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
  std::vector<kd::Operand> table(kExperts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, table));
  DevBuf<kd::Operand> d_desc(kExperts);

  const auto relu2 = [](float v) { return v > 0.0f ? (v * v) : 0.0f; };
  const auto to_bf16_rne = [](float x) -> std::uint16_t {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
  };
  const auto quantize_rows = [](const std::vector<float>& in, std::uint64_t rows,
                                std::uint64_t cols) {
    std::vector<float> out(in.size(), 0.0f);
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t g = 0; g < cols / 128; ++g) {
        float m = 0.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          m = std::max(m, std::abs(in[r * cols + g * 128 + c]));
        }
        const float s = std::max(m, 1e-10f) / 448.0f;
        for (std::uint64_t c = 0; c < 128; ++c) {
          out[r * cols + g * 128 + c] = DecodeE4m3(EncodeE4m3(in[r * cols + g * 128 + c] / s)) * s;
        }
      }
    }
    return out;
  };

  // 1. Vector decode (rows=1,2,4) with fused kRelu2.
  for (const std::uint64_t tokens : {1ULL, 2ULL, 4ULL}) {
    SCOPED_TRACE(testing::Message() << "fp8_relu2_vec tokens=" << tokens);
    const std::uint64_t pairs = tokens * kUsed;
    std::mt19937 rng(static_cast<std::uint32_t>(6200 + tokens));
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::vector<float> x(tokens * kK);
    for (float& v : x) v = dist_x(rng);
    std::vector<std::int32_t> ids(pairs);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      ids[t * kUsed] = static_cast<std::int32_t>(t % kExperts);
      ids[t * kUsed + 1] = static_cast<std::int32_t>((t + 1) % kExperts);
    }
    std::vector<float> ref(pairs * kN, 0.0f);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      for (std::uint64_t j = 0; j < kUsed; ++j) {
        const std::uint64_t slot = t * kUsed + j;
        const auto e = static_cast<std::uint64_t>(ids[slot]);
        for (std::uint64_t r = 0; r < kN; ++r) {
          double acc = 0.0;
          for (std::uint64_t c = 0; c < kK; ++c) {
            acc += static_cast<double>(w.Value(e, r, c)) * static_cast<double>(x[t * kK + c]);
          }
          ref[slot * kN + r] = relu2(static_cast<float>(acc));
        }
      }
    }
    DevBuf<float> d_x(x.size()), d_y(pairs * kN);
    DevBuf<std::int32_t> d_ids(ids.size()), d_offsets(kExperts + 1), d_pair_rows(pairs),
        d_pair_out(pairs);
    DevBuf<std::uint32_t> d_active(kExperts);
    d_x.Upload(x);
    d_ids.Upload(ids);
    const auto groups = static_cast<std::uint32_t>(std::min(pairs, kExperts));
    const kd::ResidentRoute route{.first = table[0],
                                  .data_pitch = code_pitch,
                                  .scales_pitch = scale_pitch,
                                  .experts = static_cast<std::uint32_t>(kExperts),
                                  .ids = d_ids.ptr,
                                  .ids_stride = kUsed,
                                  .used = static_cast<std::uint32_t>(kUsed),
                                  .tokens = static_cast<std::uint32_t>(tokens),
                                  .per_slot_input = false,
                                  .groups = groups,
                                  .descriptors = d_desc.ptr,
                                  .offsets = d_offsets.ptr,
                                  .pair_rows = d_pair_rows.ptr,
                                  .pair_out = d_pair_out.ptr,
                                  .active_experts = d_active.ptr};
    ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());
    const auto st = kd::RunGroupedGlu({.format = fmt1,
                                       .experts = d_desc.ptr,
                                       .experts_count = groups,
                                       .first = 0,
                                       .outputs = kN,
                                       .offsets = d_offsets.ptr,
                                       .pair_rows = d_pair_rows.ptr,
                                       .pair_out = d_pair_out.ptr,
                                       .pairs = pairs,
                                       .x = d_x.ptr,
                                       .x_rows = tokens,
                                       .x_stride = kK,
                                       .y = d_y.ptr,
                                       .y_rows = pairs,
                                       .y_stride = kN,
                                       .rows_hint = tokens,
                                       .by_rows = true,
                                       .up_experts = d_desc.ptr,
                                       .up_format = fmt1,
                                       .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2)},
                                      nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto err = Compare(d_y.Download(), ref);
    EXPECT_LT(err.rel_rms, 1e-5) << "max_abs=" << err.max_abs;
  }

  // 2. W8A8 prefill (tokens=64) with fused kRelu2, both F32 and BF16 output.
  if (!DeviceHasHwFp8()) GTEST_SKIP() << "device lacks kHwFp8 or sm_89+ image for W8A8 kRelu2";
  {
    constexpr std::uint64_t kTokens = 64;
    constexpr std::uint64_t kPairs = kTokens * kUsed;
    std::mt19937 rng(6300);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::vector<float> x(kTokens * kK);
    for (float& v : x) v = dist_x(rng);
    std::vector<std::int32_t> ids(kPairs);
    for (std::uint64_t t = 0; t < kTokens; ++t) {
      ids[t * kUsed] = static_cast<std::int32_t>(t % kExperts);
      ids[t * kUsed + 1] = static_cast<std::int32_t>((t + 1) % kExperts);
    }
    const auto x_q = quantize_rows(x, kTokens, kK);
    std::vector<float> ref(kPairs * kN, 0.0f);
    for (std::uint64_t t = 0; t < kTokens; ++t) {
      for (std::uint64_t j = 0; j < kUsed; ++j) {
        const std::uint64_t slot = t * kUsed + j;
        const auto e = static_cast<std::uint64_t>(ids[slot]);
        for (std::uint64_t r = 0; r < kN; ++r) {
          double acc = 0.0;
          for (std::uint64_t c = 0; c < kK; ++c) {
            acc += static_cast<double>(w.Value(e, r, c)) * static_cast<double>(x_q[t * kK + c]);
          }
          ref[slot * kN + r] = relu2(static_cast<float>(acc));
        }
      }
    }
    const std::uint64_t scratch_bytes = kd::Fp8GroupedW8A8ScratchBytes(kTokens, kK);
    ASSERT_GT(scratch_bytes, 0ULL);
    DevBuf<std::uint8_t> d_scratch(scratch_bytes);
    DevBuf<float> d_x(x.size()), d_y(kPairs * kN);
    DevBuf<std::uint16_t> d_y_bf16(kPairs * kN);
    DevBuf<std::int32_t> d_ids(ids.size()), d_offsets(kExperts + 1), d_pair_rows(kPairs),
        d_pair_out(kPairs);
    DevBuf<std::uint32_t> d_active(kExperts);
    d_x.Upload(x);
    d_ids.Upload(ids);
    const kd::ResidentRoute route{.first = table[0],
                                  .data_pitch = code_pitch,
                                  .scales_pitch = scale_pitch,
                                  .experts = static_cast<std::uint32_t>(kExperts),
                                  .ids = d_ids.ptr,
                                  .ids_stride = kUsed,
                                  .used = static_cast<std::uint32_t>(kUsed),
                                  .tokens = static_cast<std::uint32_t>(kTokens),
                                  .per_slot_input = false,
                                  .groups = static_cast<std::uint32_t>(kExperts),
                                  .descriptors = d_desc.ptr,
                                  .offsets = d_offsets.ptr,
                                  .pair_rows = d_pair_rows.ptr,
                                  .pair_out = d_pair_out.ptr,
                                  .active_experts = d_active.ptr};
    ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

    // F32 out
    const auto st_f32 = kd::RunGroupedGlu({.format = fmt1,
                                           .experts = d_desc.ptr,
                                           .experts_count = kExperts,
                                           .first = 0,
                                           .outputs = kN,
                                           .offsets = d_offsets.ptr,
                                           .pair_rows = d_pair_rows.ptr,
                                           .pair_out = d_pair_out.ptr,
                                           .pairs = kPairs,
                                           .x = d_x.ptr,
                                           .x_rows = kTokens,
                                           .x_stride = kK,
                                           .y = d_y.ptr,
                                           .y_rows = kPairs,
                                           .y_stride = kN,
                                           .rows_hint = kTokens,
                                           .by_rows = false,
                                           .fp8_w8a8 = true,
                                           .scratch = d_scratch.ptr,
                                           .scratch_bytes = scratch_bytes,
                                           .up_experts = d_desc.ptr,
                                           .up_format = fmt1,
                                           .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2)},
                                          nullptr);
    ASSERT_TRUE(st_f32.has_value()) << st_f32.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_f32 = d_y.Download();
    const auto err_f32 = Compare(got_f32, ref);
    EXPECT_LT(err_f32.rel_rms, 2e-3) << "w8a8 relu2 f32 max_abs=" << err_f32.max_abs;

    // BF16 out: matches F32 W8A8 kRelu2 rounded to BF16 RNE bit-for-bit.
    const auto st_bf16 = kd::RunGroupedGlu({.format = fmt1,
                                            .experts = d_desc.ptr,
                                            .experts_count = kExperts,
                                            .first = 0,
                                            .outputs = kN,
                                            .offsets = d_offsets.ptr,
                                            .pair_rows = d_pair_rows.ptr,
                                            .pair_out = d_pair_out.ptr,
                                            .pairs = kPairs,
                                            .x = d_x.ptr,
                                            .x_rows = kTokens,
                                            .x_stride = kK,
                                            .y = nullptr,
                                            .y_bf16 = d_y_bf16.ptr,
                                            .y_rows = kPairs,
                                            .y_stride = kN,
                                            .rows_hint = kTokens,
                                            .by_rows = false,
                                            .fp8_w8a8 = true,
                                            .scratch = d_scratch.ptr,
                                            .scratch_bytes = scratch_bytes,
                                            .up_experts = d_desc.ptr,
                                            .up_format = fmt1,
                                            .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2)},
                                           nullptr);
    ASSERT_TRUE(st_bf16.has_value()) << st_bf16.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_bf16 = d_y_bf16.Download();
    for (std::size_t i = 0; i < got_f32.size(); ++i) {
      ASSERT_EQ(got_bf16[i], to_bf16_rne(got_f32[i])) << "bf16 out mismatch at " << i;
    }
  }
}

// Direct GPU reference test for FP8 9..16-row verify routing:
// by_rows=false with rows_hint=16 sets a.rows==0 && a.tile_rows==16, so
// tile_form=0 takes LaunchFp8GroupedVecPlain<4,2> instead of TileKernel<16>.
TEST(Fp8MoeGpuTest, Fp8Verify9To16RowsMatchesTileKernelReference) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;

  const auto w = Fp8ExpertWeights::Random(kK, kN, kExperts, 6401);
  DevBuf<std::uint8_t> d_codes(w.codes.size());
  DevBuf<float> d_scales(w.scales.size());
  d_codes.Upload(w.codes);
  d_scales.Upload(w.scales);

  const fm::TensorFormat fmt3 = Block128ExpertFormat(kK, kN, kExperts);
  const fm::TensorFormat fmt1 = Block128OneFormat(kK, kN);
  const std::uint64_t code_pitch = kK * kN;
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
  std::vector<kd::Operand> table(kExperts);
  ASSERT_TRUE(kd::BindGroupedInto(fmt3, parts, table));
  DevBuf<kd::Operand> d_desc(kExperts);

  for (const std::uint64_t tokens : {12ULL, 16ULL}) {
    SCOPED_TRACE(testing::Message() << "verify tokens=" << tokens);
    const std::uint64_t pairs = tokens * kUsed;
    std::mt19937 rng(static_cast<std::uint32_t>(6500 + tokens));
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::vector<float> x(tokens * kK);
    for (float& v : x) v = dist_x(rng);
    std::vector<std::int32_t> ids(pairs);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      ids[t * kUsed] = static_cast<std::int32_t>(t % kExperts);
      ids[t * kUsed + 1] = static_cast<std::int32_t>((t + 2) % kExperts);
    }
    std::vector<float> ref(pairs * kN, 0.0f);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      for (std::uint64_t j = 0; j < kUsed; ++j) {
        const std::uint64_t slot = t * kUsed + j;
        const auto e = static_cast<std::uint64_t>(ids[slot]);
        for (std::uint64_t r = 0; r < kN; ++r) {
          double acc = 0.0;
          for (std::uint64_t c = 0; c < kK; ++c) {
            acc += static_cast<double>(w.Value(e, r, c)) * static_cast<double>(x[t * kK + c]);
          }
          ref[slot * kN + r] = static_cast<float>(acc);
        }
      }
    }

    DevBuf<float> d_x(x.size()), d_y_vec(pairs * kN), d_y_tile(pairs * kN);
    DevBuf<std::int32_t> d_ids(ids.size()), d_offsets(kExperts + 1), d_pair_rows(pairs),
        d_pair_out(pairs);
    DevBuf<std::uint32_t> d_active(kExperts);
    d_x.Upload(x);
    d_ids.Upload(ids);
    const kd::ResidentRoute route{.first = table[0],
                                  .data_pitch = code_pitch,
                                  .scales_pitch = scale_pitch,
                                  .experts = static_cast<std::uint32_t>(kExperts),
                                  .ids = d_ids.ptr,
                                  .ids_stride = kUsed,
                                  .used = static_cast<std::uint32_t>(kUsed),
                                  .tokens = static_cast<std::uint32_t>(tokens),
                                  .per_slot_input = false,
                                  .groups = static_cast<std::uint32_t>(kExperts),
                                  .descriptors = d_desc.ptr,
                                  .offsets = d_offsets.ptr,
                                  .pair_rows = d_pair_rows.ptr,
                                  .pair_out = d_pair_out.ptr,
                                  .active_experts = d_active.ptr};
    ASSERT_TRUE(kd::PrepareResidentRoute(route, nullptr).has_value());

    const auto run_form = [&](std::uint8_t tile_form, float* out_ptr) {
      return kd::RunGrouped({.format = fmt1,
                             .experts = d_desc.ptr,
                             .experts_count = kExperts,
                             .first = 0,
                             .outputs = kN,
                             .offsets = d_offsets.ptr,
                             .pair_rows = d_pair_rows.ptr,
                             .pair_out = d_pair_out.ptr,
                             .pairs = pairs,
                             .x = d_x.ptr,
                             .x_rows = tokens,
                             .x_stride = kK,
                             .y = out_ptr,
                             .y_rows = pairs,
                             .y_stride = kN,
                             .rows_hint = 16,
                             .by_rows = false,
                             .tile_form = tile_form},
                            nullptr);
    };
    ASSERT_TRUE(run_form(0, d_y_vec.ptr).has_value());
    ASSERT_TRUE(run_form(1, d_y_tile.ptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_vec = d_y_vec.Download();
    const auto got_tile = d_y_tile.Download();
    EXPECT_LT(Compare(got_vec, ref).rel_rms, 1e-5);
    // TileKernel<16> accumulates via BF16 MMA while Fp8GroupedVectorKernel
    // accumulates in F32, so compare against TileKernel within BF16 tolerance.
    EXPECT_LT(Compare(got_vec, got_tile).rel_rms, 5e-3);
  }
}

}  // namespace
