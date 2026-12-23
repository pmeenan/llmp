// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GPU parity tests for FITQ 1.0 & 2.0 branchless LUT-free CUDA kernels:
//   - All 16 trellis codes (t2..t6, fq2..fq6) + plain8
//   - Output-major (v1) and input-major (v2) tile orders, F16 and F32 s_row
//   - Rotations (1,1), (64,64), (128,128), (512,128), (4096,128)
//   - A8 whole-vector (v1) and block-128 (v2) GEMV (M=1,2,4,8,16) & INT8 MMA (M=17,64)
//   - A16 GEMV (M=1,4,16) & BF16 MMA (M=17,64)
//   - packedrow gather (full 256-ring, short 128-ring PLE, mixed 288-ring)
//   - Heterogeneous mixed-code MoE grouped product (empty & repeated experts)
//   - CUDA graph capture & replay
//   - Variable-size LayOutSlab with contiguous piece coalescing

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <span>
#include <vector>

#include "engine/paged_weights.h"
#include "execution/registry.h"
#include "format/encoding.h"
#include "format/fitq.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/reference/decode_fitq.h"

namespace llmp::kernels::decode {
namespace {

std::uint16_t F32ToF16Bits(float v) {
  // Simple round-to-nearest-even FP32 -> FP16 for test fixtures.
  const std::uint32_t f = std::bit_cast<std::uint32_t>(v);
  const std::uint32_t sign = (f >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((f >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = f & 0x007FFFFFU;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00U);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    ((mant + 0x1000U) >> 13U));
}

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  DeviceBuf() = default;
  explicit DeviceBuf(std::size_t n) : count(n) {
    if (n > 0) {
      EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), cudaSuccess);
    }
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
  ~DeviceBuf() {
    if (ptr) cudaFree(ptr);
  }
  void Upload(std::span<const T> src) {
    ASSERT_EQ(src.size(), count);
    if (count > 0) {
      ASSERT_EQ(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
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

std::uint32_t QueryDeviceFeatures() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0U;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0U;
  const auto arch = static_cast<std::uint32_t>(prop.major * 10 + prop.minor);
  return execution::FeaturesForArch(arch);
}

struct SynthMatrix {
  std::vector<std::byte> streams;
  std::vector<std::byte> s_row;
  std::vector<std::uint32_t> in_signs;
  std::vector<std::uint32_t> out_signs;
  float unit = 1.0F;
};

SynthMatrix MakeSynthMatrix(format::FitqCode code, std::size_t n, std::size_t k,
                            format::AffineScale scale_dtype, std::uint32_t seed) {
  std::mt19937 rng(seed);
  SynthMatrix out;
  if (code == format::FitqCode::kPlain8) {
    out.unit = 1.0F;
    out.streams.resize(n * k);
    for (auto& b : out.streams) b = static_cast<std::byte>(rng() & 0xFFU);
  } else {
    const auto* ci = format::FitqCodeInfoOf(code);
    out.unit = ci->default_unit_bits != 0 ? format::FitqUnitFromBits(ci->default_unit_bits) : 0.05F;
    const auto bytes = *format::FitqTileStreamBytes(code, k, n);
    out.streams.resize(bytes);
    for (std::size_t i = 0; i < bytes; i += 4) {
      const auto w = static_cast<std::uint32_t>(rng());
      std::memcpy(out.streams.data() + i, &w, 4);
    }
  }
  std::uniform_real_distribution<float> sdist(0.02F, 0.15F);
  if (scale_dtype == format::AffineScale::kF32) {
    out.s_row.resize(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
      const float s = sdist(rng);
      std::memcpy(out.s_row.data() + i * 4, &s, 4);
    }
  } else {
    out.s_row.resize(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint16_t s = F32ToF16Bits(sdist(rng));
      std::memcpy(out.s_row.data() + i * 2, &s, 2);
    }
  }
  const std::size_t in_words = (k + 31U) / 32U;
  const std::size_t out_words = (n + 31U) / 32U;
  out.in_signs.resize(in_words);
  out.out_signs.resize(out_words);
  for (auto& w : out.in_signs) w = static_cast<std::uint32_t>(rng());
  for (auto& w : out.out_signs) w = static_cast<std::uint32_t>(rng());
  // Zero trailing unused sign bits.
  if (k % 32U != 0U) out.in_signs.back() &= (1U << (k % 32U)) - 1U;
  if (n % 32U != 0U) out.out_signs.back() &= (1U << (n % 32U)) - 1U;
  return out;
}

float MaxAbsErr(std::span<const float> a, std::span<const float> b) {
  float m = 0.0F;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

float MaxAbs(std::span<const float> a) {
  float m = 0.0F;
  for (float v : a) m = std::max(m, std::fabs(v));
  return m;
}

void CheckLinearA8(format::FitqCode code, std::size_t n, std::size_t k, std::size_t rows,
                   bool input_major, format::AffineScale scale_dtype, std::uint16_t rot_in,
                   std::uint16_t rot_out, std::uint16_t a8_block_size, std::uint32_t seed) {
  const auto features = QueryDeviceFeatures();
  const auto mat = MakeSynthMatrix(code, n, k, scale_dtype, seed);
  std::mt19937 rng(seed ^ 0x9E3779B9U);
  std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
  std::vector<float> x(rows * k);
  for (auto& v : x) v = xdist(rng);

  // Reference CPU A8 output.
  std::vector<float> y_ref(rows * n, 0.0F);
  for (std::size_t r = 0; r < rows; ++r) {
    ASSERT_TRUE(reference::fitq::A8MatVec(
        code, n, k, input_major, mat.unit, scale_dtype, rot_in, rot_out, a8_block_size, mat.streams,
        mat.s_row, rot_in > 1 ? mat.in_signs : std::span<const std::uint32_t>{},
        rot_out > 1 ? mat.out_signs : std::span<const std::uint32_t>{},
        std::span<const float>(x).subspan(r * k, k), std::span<float>(y_ref).subspan(r * n, n)));
  }

  DeviceBuf<std::byte> d_streams(mat.streams.size());
  DeviceBuf<std::byte> d_srow(mat.s_row.size());
  DeviceBuf<std::uint32_t> d_in_signs(mat.in_signs.size());
  DeviceBuf<std::uint32_t> d_out_signs(mat.out_signs.size());
  DeviceBuf<float> d_x(x.size());
  DeviceBuf<float> d_y(rows * n);
  const auto scratch_bytes = FitqLinearScratchBytes(rows, k, a8_block_size, false, n);
  DeviceBuf<std::byte> d_scratch(scratch_bytes);

  d_streams.Upload(mat.streams);
  d_srow.Upload(mat.s_row);
  d_in_signs.Upload(mat.in_signs);
  d_out_signs.Upload(mat.out_signs);
  d_x.Upload(x);

  FitqLinearOperands op{.code = code,
                        .scale_dtype = scale_dtype,
                        .input_major = input_major,
                        .a16_only = false,
                        .a8_block_size = a8_block_size,
                        .rot_in = rot_in,
                        .rot_out = rot_out,
                        .unit = mat.unit,
                        .n = n,
                        .k = k,
                        .streams = d_streams.ptr,
                        .s_row = d_srow.ptr,
                        .in_signs = rot_in > 1 ? d_in_signs.ptr : nullptr,
                        .out_signs = rot_out > 1 ? d_out_signs.ptr : nullptr};
  auto st = RunFitqLinear(op, d_x.ptr, rows, k, d_y.ptr, n, d_scratch.ptr, scratch_bytes, features,
                          nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto y_gpu = d_y.Download();

  const float scale = std::max(1.0F, MaxAbs(y_ref));
  const float err = MaxAbsErr(y_gpu, y_ref);
  EXPECT_LT(err, 1e-3F * scale) << "code=" << static_cast<int>(code) << " rows=" << rows << " rot=("
                                << rot_in << "," << rot_out << ")"
                                << " blk=" << a8_block_size << " imaj=" << input_major
                                << " err=" << err << " scale=" << scale;
}

TEST(FitqGpuTest, AllCodesA8GemvAndMma) {
  const std::vector<std::size_t> row_counts = {1, 2, 4, 8, 16, 17, 64};
  std::uint32_t seed = 100;
  for (const auto& info : format::FitqCodes()) {
    const bool imaj = info.v2_allowed;
    const auto sd = info.v2_allowed ? format::AffineScale::kF32 : format::AffineScale::kF16;
    const std::uint16_t blk = info.v2_allowed ? 128U : 0U;
    for (const auto rows : row_counts) {
      if (rows == 1 || rows == 16 || rows == 17 || rows == 64 || info.id == format::FitqCode::kT5 ||
          info.id == format::FitqCode::kT6 || info.id == format::FitqCode::kFq6) {
        CheckLinearA8(info.id, 128, 256, rows, imaj, sd, 128, 128, blk, ++seed);
      }
    }
  }
  // Explicit FITQ 1.0 large rotation (4096, 128) and (512, 64) + plain8.
  CheckLinearA8(format::FitqCode::kT4, 128, 4096, 4, false, format::AffineScale::kF16, 4096, 128, 0,
                901);
  CheckLinearA8(format::FitqCode::kT3p5, 128, 512, 32, false, format::AffineScale::kF16, 512, 64, 0,
                902);
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 8, false, format::AffineScale::kF16, 128, 128,
                0, 903);
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 32, true, format::AffineScale::kF32, 128, 128,
                128, 904);
  // P1-8 coverage: plain8 rot_out=1 (WarpRowKernel rows=1,8), plain8 rot_out=128 rows=1 (Split-K),
  // and partial BM=64 MMA (rows=45).
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 1, false, format::AffineScale::kF32, 128, 1,
                128, 905);
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 8, false, format::AffineScale::kF32, 128, 1,
                128, 906);
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 1, false, format::AffineScale::kF32, 128, 128,
                0, 907);
  CheckLinearA8(format::FitqCode::kFq4, 128, 256, 45, true, format::AffineScale::kF32, 128, 128,
                128, 908);
  CheckLinearA8(format::FitqCode::kT5, 128, 256, 45, false, format::AffineScale::kF16, 128, 128, 0,
                909);
}

TEST(FitqGpuTest, A16GemvAndBf16MmaParity) {
  const auto features = QueryDeviceFeatures();
  const std::array<format::FitqCode, 4> codes = {format::FitqCode::kT5, format::FitqCode::kT6,
                                                 format::FitqCode::kFq4p5, format::FitqCode::kFq6};
  for (std::size_t ci = 0; ci < codes.size(); ++ci) {
    const auto code = codes[ci];
    const std::size_t n = 128;
    const std::size_t k = 256;
    const auto mat = MakeSynthMatrix(code, n, k, format::AffineScale::kF32,
                                     500U + static_cast<std::uint32_t>(ci));
    std::vector<float> w_rot(n * k, 0.0F);
    ASSERT_TRUE(reference::fitq::DecodeMatrixRotated(
        code, n, k, true, mat.unit, format::AffineScale::kF32, mat.streams, mat.s_row, w_rot));
    for (const std::size_t rows :
         {std::size_t{1}, std::size_t{4}, std::size_t{16}, std::size_t{17}, std::size_t{64}}) {
      std::mt19937 rng(700 + ci * 100 + rows);
      std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
      std::vector<float> x(rows * k);
      for (auto& v : x) v = xdist(rng);

      std::vector<float> y_ref(rows * n, 0.0F);
      for (std::size_t r = 0; r < rows; ++r) {
        std::vector<float> xr(x.begin() + static_cast<std::ptrdiff_t>(r * k),
                              x.begin() + static_cast<std::ptrdiff_t>((r + 1) * k));
        ASSERT_TRUE(reference::fitq::ApplyInputRotation(xr, 128, mat.in_signs));
        std::span<float> yr(y_ref.data() + r * n, n);
        for (std::size_t i = 0; i < n; ++i) {
          float s = 0.0F;
          for (std::size_t j = 0; j < k; ++j) s += w_rot[i * k + j] * xr[j];
          yr[i] = s;
        }
        ASSERT_TRUE(reference::fitq::ApplyOutputRotationInverse(yr, 128, mat.out_signs));
      }

      DeviceBuf<std::byte> d_streams(mat.streams.size());
      DeviceBuf<std::byte> d_srow(mat.s_row.size());
      DeviceBuf<std::uint32_t> d_in_signs(mat.in_signs.size());
      DeviceBuf<std::uint32_t> d_out_signs(mat.out_signs.size());
      DeviceBuf<float> d_x(x.size());
      DeviceBuf<float> d_y(rows * n);
      const auto scratch = FitqLinearScratchBytes(rows, k, 0, true);
      DeviceBuf<std::byte> d_scratch(scratch);
      d_streams.Upload(mat.streams);
      d_srow.Upload(mat.s_row);
      d_in_signs.Upload(mat.in_signs);
      d_out_signs.Upload(mat.out_signs);
      d_x.Upload(x);

      FitqLinearOperands op{.code = code,
                            .scale_dtype = format::AffineScale::kF32,
                            .input_major = true,
                            .a16_only = true,
                            .a8_block_size = 0,
                            .rot_in = 128,
                            .rot_out = 128,
                            .unit = mat.unit,
                            .n = n,
                            .k = k,
                            .streams = d_streams.ptr,
                            .s_row = d_srow.ptr,
                            .in_signs = d_in_signs.ptr,
                            .out_signs = d_out_signs.ptr};
      auto st = RunFitqLinearA16(op, d_x.ptr, rows, k, d_y.ptr, n, d_scratch.ptr, scratch, features,
                                 nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto y_gpu = d_y.Download();
      const float scale = std::max(1.0F, MaxAbs(y_ref));
      // BF16 MMA has ~1e-2 relative rounding; GEMV FP32 is < 1e-4.
      const float tol = rows <= 16 ? 1e-4F : 2e-2F;
      EXPECT_LT(MaxAbsErr(y_gpu, y_ref), tol * scale);
    }
  }
}

TEST(FitqGpuTest, PackedRowsFullAndShortRings) {
  for (const std::size_t d : {std::size_t{128}, std::size_t{256}, std::size_t{288}}) {
    const std::size_t table_rows = 8;
    const auto code = format::FitqCode::kT4;
    const auto wpr = *format::FitqPackedRowWords(code, d);
    const auto pad_bits = *format::FitqRingPadBits(code, d % 256 == 0 ? 256 : (d % 256));
    const auto* ci = format::FitqCodeInfoOf(code);
    const float unit = format::FitqUnitFromBits(ci->default_unit_bits);

    std::mt19937 rng(static_cast<std::uint32_t>(d + 42));
    std::vector<std::uint32_t> streams(table_rows * wpr);
    for (auto& w : streams) w = static_cast<std::uint32_t>(rng());
    // Clear tail pad bits per ring spec.
    if (pad_bits > 0) {
      const std::uint32_t tail_steps = static_cast<std::uint32_t>((d % 256) / 4);
      const std::uint32_t tail_wc = (tail_steps * ci->coarse_step_bits + 31U) / 32U;
      const std::size_t tail_off = (d / 256) * ci->words_per_tile;
      for (std::size_t r = 0; r < table_rows; ++r) {
        streams[r * wpr + tail_off + tail_wc - 1] &= ~((1U << pad_bits) - 1U);
      }
    }
    std::vector<std::uint16_t> scales(table_rows);
    for (auto& s : scales) s = F32ToF16Bits(0.05F);
    const std::vector<std::int32_t> indices = {3, 0, 7, -1, 99, 2};

    DeviceBuf<std::uint32_t> d_streams(streams.size());
    DeviceBuf<std::uint16_t> d_scales(scales.size());
    DeviceBuf<std::int32_t> d_idx(indices.size());
    DeviceBuf<float> d_out(indices.size() * d);
    d_streams.Upload(streams);
    d_scales.Upload(scales);
    d_idx.Upload(indices);

    auto st = RunFitqRows({.code = code,
                           .d = d,
                           .table_rows = table_rows,
                           .unit = unit,
                           .streams = d_streams.ptr,
                           .scale_f16 = d_scales.ptr,
                           .indices = d_idx.ptr,
                           .count = indices.size(),
                           .out = d_out.ptr,
                           .out_stride = d},
                          nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out_gpu = d_out.Download();

    for (std::size_t i = 0; i < indices.size(); ++i) {
      std::vector<float> ref(d, 0.0F);
      if (indices[i] >= 0 && static_cast<std::size_t>(indices[i]) < table_rows) {
        const auto row = static_cast<std::size_t>(indices[i]);
        ASSERT_TRUE(reference::fitq::DecodePackedRow(
            code, std::span<const std::uint32_t>(streams).subspan(row * wpr, wpr), d, unit,
            scales[row], ref));
      }
      EXPECT_LT(MaxAbsErr(std::span<const float>(out_gpu).subspan(i * d, d), ref), 1e-6F)
          << "d=" << d << " i=" << i;
    }
  }
}

TEST(FitqGpuTest, HeterogeneousMixedCodeMoeAndGraphCapture) {
  const auto features = QueryDeviceFeatures();
  const std::array<format::FitqCode, 8> codes = {
      format::FitqCode::kT3,  format::FitqCode::kT4,    format::FitqCode::kT5,
      format::FitqCode::kT6,  format::FitqCode::kFq2p5, format::FitqCode::kFq3p5,
      format::FitqCode::kFq6, format::FitqCode::kPlain8};
  const std::uint32_t experts = static_cast<std::uint32_t>(codes.size());
  const std::size_t n = 128;
  const std::size_t k = 256;
  const std::size_t x_rows = 4;

  std::vector<SynthMatrix> mats;
  std::vector<std::unique_ptr<DeviceBuf<std::byte>>> d_streams_vec;
  std::vector<std::unique_ptr<DeviceBuf<std::byte>>> d_srow_vec;
  std::vector<FitqExpertDesc> descs(experts);

  for (std::uint32_t e = 0; e < experts; ++e) {
    const auto sd = (e % 2 == 0) ? format::AffineScale::kF16 : format::AffineScale::kF32;
    const bool imaj = (e >= 4);
    mats.push_back(MakeSynthMatrix(codes[e], n, k, sd, 1000 + e));
    auto ds = std::make_unique<DeviceBuf<std::byte>>(mats.back().streams.size());
    auto dr = std::make_unique<DeviceBuf<std::byte>>(mats.back().s_row.size());
    ds->Upload(mats.back().streams);
    dr->Upload(mats.back().s_row);
    descs[e] = FitqExpertDesc{
        .streams = ds->ptr,
        .s_row = dr->ptr,
        .unit = mats.back().unit,
        .code = static_cast<std::uint8_t>(codes[e]),
        .scale_is_f32 = static_cast<std::uint8_t>(sd == format::AffineScale::kF32 ? 1U : 0U),
        .input_major = static_cast<std::uint8_t>(imaj ? 1U : 0U),
        .a16_only = 0U,
        .rot_in = 128,
        .rot_out = 128,
        .a8_block_size = 128};
    d_streams_vec.push_back(std::move(ds));
    d_srow_vec.push_back(std::move(dr));
  }

  // Include empty experts (e=1, e=5) and repeated tokens.
  const std::vector<std::uint32_t> offsets = {0, 2, 2, 3, 5, 5, 6, 7, 8};
  const std::vector<std::int32_t> row_indices = {0, 2, 1, 0, 3, 2, 1, 0};
  const std::size_t pairs = row_indices.size();

  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
  std::vector<float> x(x_rows * k);
  for (auto& v : x) v = xdist(rng);

  DeviceBuf<FitqExpertDesc> d_descs(experts);
  DeviceBuf<std::uint32_t> d_in_signs(mats[0].in_signs.size());
  DeviceBuf<std::uint32_t> d_out_signs(mats[0].out_signs.size());
  DeviceBuf<std::uint32_t> d_offsets(offsets.size());
  DeviceBuf<std::int32_t> d_indices(row_indices.size());
  DeviceBuf<float> d_x(x.size());
  DeviceBuf<float> d_y(pairs * n);
  const auto scratch = FitqMoeScratchBytes(x_rows, k, 128, false);
  DeviceBuf<std::byte> d_scratch(scratch);
  d_descs.Upload(descs);
  d_in_signs.Upload(mats[0].in_signs);
  d_out_signs.Upload(mats[0].out_signs);
  d_offsets.Upload(offsets);
  d_indices.Upload(row_indices);
  d_x.Upload(x);

  FitqMoeOperands op{.experts = experts,
                     .n = n,
                     .k = k,
                     .rot_in = 128,
                     .rot_out = 128,
                     .a8_block_size = 128,
                     .a16_only = false,
                     .desc = d_descs.ptr,
                     .in_signs = d_in_signs.ptr,
                     .out_signs = d_out_signs.ptr,
                     .group_offsets = d_offsets.ptr,
                     .row_indices = d_indices.ptr,
                     .pairs = pairs,
                     .x = d_x.ptr,
                     .x_rows = x_rows,
                     .x_stride = k,
                     .y = d_y.ptr,
                     .y_stride = n,
                     .scratch = d_scratch.ptr,
                     .scratch_bytes = scratch};

  // Capture into CUDA graph and replay!
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
  auto st = RunFitqMoeGrouped(op, features, stream);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);

  const auto y_gpu = d_y.Download();
  for (std::uint32_t e = 0; e < experts; ++e) {
    for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
      const auto tok = static_cast<std::size_t>(row_indices[p]);
      std::vector<float> y_ref(n, 0.0F);
      const auto sd = descs[e].scale_is_f32 ? format::AffineScale::kF32 : format::AffineScale::kF16;
      ASSERT_TRUE(reference::fitq::A8MatVec(codes[e], n, k, descs[e].input_major != 0, mats[e].unit,
                                            sd, 128, 128, 128, mats[e].streams, mats[e].s_row,
                                            mats[0].in_signs, mats[0].out_signs,
                                            std::span<const float>(x).subspan(tok * k, k), y_ref));
      const float scale = std::max(1.0F, MaxAbs(y_ref));
      EXPECT_LT(MaxAbsErr(std::span<const float>(y_gpu).subspan(p * n, n), y_ref), 1e-3F * scale)
          << "expert=" << e << " pair=" << p;
    }
  }
}

TEST(FitqGpuTest, VariableSlabLayoutCoalescesAndAligns) {
  const std::vector<std::uint32_t> shard = {0, 0, 0, 0, 1, 1};
  const std::vector<std::uint64_t> stored = {512 * 1024, 768 * 1024, 1024 * 1024,
                                             640 * 1024, 512 * 1024, 896 * 1024};
  const std::vector<std::uint64_t> strides = {512 * 1024,        768 * 1024, 1024 * 1024,
                                              640 * 1024 + 4096, 512 * 1024, 896 * 1024};
  std::vector<std::uint64_t> file(shard.size(), 0);
  for (std::size_t e = 1; e < shard.size(); ++e) {
    file[e] = (shard[e] == shard[e - 1]) ? (file[e - 1] + stored[e - 1]) : 0;
  }
  auto layout = engine::LayOutSlab(shard, file, stored, strides, 256);
  ASSERT_TRUE(layout.has_value()) << layout.error();
  EXPECT_EQ(layout->stride, 0ULL);
  ASSERT_EQ(layout->offsets.size(), shard.size());
  // Shard boundary must land on a 2 MiB page boundary.
  EXPECT_EQ(layout->offsets[4] % engine::kPagedExtent, 0ULL);
  for (std::size_t e = 1; e < shard.size(); ++e) {
    EXPECT_EQ(layout->offsets[e] - layout->offsets[e - 1], strides[e - 1]);
  }
}

TEST(FitqGpuTest, NonMultipleOf32BlockDimAndRotIn1BlockA8) {
  // P0 #3: K = 320 and K = 448 have k/4 = 80 and 112 (non-multiples of 32).
  CheckLinearA8(format::FitqCode::kT4, 128, 320, 1, false, format::AffineScale::kF16, 64, 128, 0,
                1101);
  CheckLinearA8(format::FitqCode::kT4, 128, 320, 4, false, format::AffineScale::kF16, 64, 128, 0,
                1102);
  CheckLinearA8(format::FitqCode::kT4, 128, 320, 32, false, format::AffineScale::kF16, 64, 128, 0,
                1103);
  CheckLinearA8(format::FitqCode::kT5, 128, 448, 1, false, format::AffineScale::kF16, 64, 128, 0,
                1104);
  CheckLinearA8(format::FitqCode::kT5, 128, 448, 4, false, format::AffineScale::kF16, 64, 128, 0,
                1105);
  CheckLinearA8(format::FitqCode::kT5, 128, 448, 32, false, format::AffineScale::kF16, 64, 128, 0,
                1106);

  // P0 #4: rot_in = 1 with a8_block_size = 128 across multiple K blocks (K = 512).
  const auto features = QueryDeviceFeatures();
  const std::size_t n = 128;
  const std::size_t k = 512;
  const std::uint16_t blk = 128;
  const auto code = format::FitqCode::kFq4;
  const auto mat = MakeSynthMatrix(code, n, k, format::AffineScale::kF32, 1110);
  for (const std::size_t rows : {std::size_t{4}, std::size_t{32}}) {
    std::mt19937 rng(1120U + static_cast<std::uint32_t>(rows));
    std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
    std::vector<float> x(rows * k);
    for (auto& v : x) v = xdist(rng);

    std::vector<float> y_ref(rows * n, 0.0F);
    for (std::size_t r = 0; r < rows; ++r) {
      ASSERT_TRUE(reference::fitq::A8MatVec(code, n, k, true, mat.unit, format::AffineScale::kF32,
                                            1, 128, blk, mat.streams, mat.s_row, {}, mat.out_signs,
                                            std::span<const float>(x).subspan(r * k, k),
                                            std::span<float>(y_ref).subspan(r * n, n)));
    }

    DeviceBuf<std::byte> d_streams(mat.streams.size());
    DeviceBuf<std::byte> d_srow(mat.s_row.size());
    DeviceBuf<std::uint32_t> d_out_signs(mat.out_signs.size());
    DeviceBuf<float> d_x(x.size());
    DeviceBuf<float> d_y(rows * n);
    const std::size_t n_blocks = k / blk;
    DeviceBuf<std::int8_t> d_s8(rows * k);
    DeviceBuf<float> d_scale(rows * n_blocks);
    DeviceBuf<std::int32_t> d_sum(rows * n_blocks);
    d_streams.Upload(mat.streams);
    d_srow.Upload(mat.s_row);
    d_out_signs.Upload(mat.out_signs);
    d_x.Upload(x);

    auto st = RunFitqRotateAndQuantizeA8(d_x.ptr, rows, k, k, 1, nullptr, blk, d_s8.ptr,
                                         d_scale.ptr, d_sum.ptr, nullptr, features, nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    FitqLinearOperands op{.code = code,
                          .scale_dtype = format::AffineScale::kF32,
                          .input_major = true,
                          .a16_only = false,
                          .a8_block_size = blk,
                          .rot_in = 1,
                          .rot_out = 128,
                          .unit = mat.unit,
                          .n = n,
                          .k = k,
                          .streams = d_streams.ptr,
                          .s_row = d_srow.ptr,
                          .in_signs = nullptr,
                          .out_signs = d_out_signs.ptr};
    st = rows <= 16 ? RunFitqGemvA8(op, d_s8.ptr, d_scale.ptr, d_sum.ptr, rows, d_y.ptr, n,
                                    features, nullptr)
                    : RunFitqMmaA8(op, d_s8.ptr, d_scale.ptr, d_sum.ptr, rows, d_y.ptr, n, features,
                                   nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto y_gpu = d_y.Download();
    const float scale = std::max(1.0F, MaxAbs(y_ref));
    EXPECT_LT(MaxAbsErr(y_gpu, y_ref), 1e-3F * scale) << "rot_in=1 blk=128 rows=" << rows;
  }
}

TEST(FitqGpuTest, MoeDistinctPerExpertSignsAndMixedA16) {
  // P0 #2 + P1 #6: distinct per-expert in_signs/out_signs + mixed A8 & a16_only experts.
  const auto features = QueryDeviceFeatures();
  const std::array<format::FitqCode, 5> codes = {format::FitqCode::kT4, format::FitqCode::kFq3p5,
                                                 format::FitqCode::kT6, format::FitqCode::kPlain8,
                                                 format::FitqCode::kT5};
  const std::array<bool, 5> a16_flags = {false, false, true, false, true};
  const std::uint32_t experts = static_cast<std::uint32_t>(codes.size());
  const std::size_t n = 128;
  const std::size_t k = 256;
  const std::size_t x_rows = 4;

  std::vector<SynthMatrix> mats;
  std::vector<std::unique_ptr<DeviceBuf<std::byte>>> d_streams_vec;
  std::vector<std::unique_ptr<DeviceBuf<std::byte>>> d_srow_vec;
  std::vector<std::unique_ptr<DeviceBuf<std::uint32_t>>> d_in_vec;
  std::vector<std::unique_ptr<DeviceBuf<std::uint32_t>>> d_out_vec;
  std::vector<FitqExpertDesc> descs(experts);

  for (std::uint32_t e = 0; e < experts; ++e) {
    const bool imaj = (codes[e] == format::FitqCode::kFq3p5);
    const auto sd = imaj ? format::AffineScale::kF32 : format::AffineScale::kF16;
    mats.push_back(MakeSynthMatrix(codes[e], n, k, sd, 1200 + e * 17));
    auto ds = std::make_unique<DeviceBuf<std::byte>>(mats.back().streams.size());
    auto dr = std::make_unique<DeviceBuf<std::byte>>(mats.back().s_row.size());
    auto di = std::make_unique<DeviceBuf<std::uint32_t>>(mats.back().in_signs.size());
    auto dout = std::make_unique<DeviceBuf<std::uint32_t>>(mats.back().out_signs.size());
    ds->Upload(mats.back().streams);
    dr->Upload(mats.back().s_row);
    di->Upload(mats.back().in_signs);
    dout->Upload(mats.back().out_signs);
    descs[e] = FitqExpertDesc{
        .streams = ds->ptr,
        .s_row = dr->ptr,
        .in_signs = di->ptr,
        .out_signs = dout->ptr,
        .unit = mats.back().unit,
        .code = static_cast<std::uint8_t>(codes[e]),
        .scale_is_f32 = static_cast<std::uint8_t>(sd == format::AffineScale::kF32 ? 1U : 0U),
        .input_major = static_cast<std::uint8_t>(imaj ? 1U : 0U),
        .a16_only = static_cast<std::uint8_t>(a16_flags[e] ? 1U : 0U),
        .rot_in = 128,
        .rot_out = 128,
        .a8_block_size = 128};
    d_streams_vec.push_back(std::move(ds));
    d_srow_vec.push_back(std::move(dr));
    d_in_vec.push_back(std::move(di));
    d_out_vec.push_back(std::move(dout));
  }

  // Repeated tokens across experts with distinct signs; e=4 is a16_only with 2 tokens.
  const std::vector<std::uint32_t> offsets = {0, 2, 3, 5, 6, 8};
  const std::vector<std::int32_t> row_indices = {0, 2, 0, 1, 3, 2, 0, 3};
  const std::size_t pairs = row_indices.size();

  std::mt19937 rng(1299);
  std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
  std::vector<float> x(x_rows * k);
  for (auto& v : x) v = xdist(rng);

  DeviceBuf<FitqExpertDesc> d_descs(experts);
  DeviceBuf<std::uint32_t> d_offsets(offsets.size());
  DeviceBuf<std::int32_t> d_indices(row_indices.size());
  DeviceBuf<float> d_x(x.size());
  DeviceBuf<float> d_y(pairs * n);
  const auto scratch = FitqMoeScratchBytes(x_rows, k, 128, false, pairs, true, true);
  DeviceBuf<std::byte> d_scratch(scratch);
  d_descs.Upload(descs);
  d_offsets.Upload(offsets);
  d_indices.Upload(row_indices);
  d_x.Upload(x);

  FitqMoeOperands op{.experts = experts,
                     .n = n,
                     .k = k,
                     .rot_in = 128,
                     .rot_out = 128,
                     .a8_block_size = 128,
                     .a16_only = false,
                     .per_expert_in_signs = true,
                     .mixed_a16 = true,
                     .desc = d_descs.ptr,
                     .in_signs = nullptr,
                     .out_signs = nullptr,
                     .group_offsets = d_offsets.ptr,
                     .row_indices = d_indices.ptr,
                     .pairs = pairs,
                     .x = d_x.ptr,
                     .x_rows = x_rows,
                     .x_stride = k,
                     .y = d_y.ptr,
                     .y_stride = n,
                     .scratch = d_scratch.ptr,
                     .scratch_bytes = scratch};
  auto st = RunFitqMoeGrouped(op, features, nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  const auto y_gpu = d_y.Download();

  for (std::uint32_t e = 0; e < experts; ++e) {
    const auto sd = descs[e].scale_is_f32 ? format::AffineScale::kF32 : format::AffineScale::kF16;
    const bool imaj = descs[e].input_major != 0;
    std::vector<float> w_rot;
    if (a16_flags[e]) {
      w_rot.assign(n * k, 0.0F);
      ASSERT_TRUE(reference::fitq::DecodeMatrixRotated(codes[e], n, k, imaj, mats[e].unit, sd,
                                                       mats[e].streams, mats[e].s_row, w_rot));
    }
    for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
      const auto tok = static_cast<std::size_t>(row_indices[p]);
      std::vector<float> y_ref(n, 0.0F);
      if (a16_flags[e]) {
        std::vector<float> xr(x.begin() + static_cast<std::ptrdiff_t>(tok * k),
                              x.begin() + static_cast<std::ptrdiff_t>((tok + 1) * k));
        ASSERT_TRUE(reference::fitq::ApplyInputRotation(xr, 128, mats[e].in_signs));
        for (std::size_t i = 0; i < n; ++i) {
          float s = 0.0F;
          for (std::size_t j = 0; j < k; ++j) s += w_rot[i * k + j] * xr[j];
          y_ref[i] = s;
        }
        ASSERT_TRUE(reference::fitq::ApplyOutputRotationInverse(y_ref, 128, mats[e].out_signs));
      } else {
        ASSERT_TRUE(reference::fitq::A8MatVec(
            codes[e], n, k, imaj, mats[e].unit, sd, 128, 128, 128, mats[e].streams, mats[e].s_row,
            mats[e].in_signs, mats[e].out_signs, std::span<const float>(x).subspan(tok * k, k),
            y_ref));
      }
      const float scale = std::max(1.0F, MaxAbs(y_ref));
      const float tol = a16_flags[e] ? 1e-4F : 1e-3F;
      EXPECT_LT(MaxAbsErr(std::span<const float>(y_gpu).subspan(p * n, n), y_ref), tol * scale)
          << "expert=" << e << " a16=" << a16_flags[e] << " pair=" << p;
    }
  }
}

TEST(FitqGpuTest, RotOutSubBlocksAndLauncherValidation) {
  // P1 #7: rot_out=64 and rot_out=32 across A8 GEMV, A8 MMA, A16 GEMV, and A16 MMA.
  CheckLinearA8(format::FitqCode::kFq4, 128, 256, 4, true, format::AffineScale::kF32, 128, 64, 128,
                1301);
  CheckLinearA8(format::FitqCode::kFq4, 128, 256, 32, true, format::AffineScale::kF32, 128, 64, 128,
                1302);
  CheckLinearA8(format::FitqCode::kFq4, 128, 256, 4, true, format::AffineScale::kF32, 128, 32, 128,
                1303);
  CheckLinearA8(format::FitqCode::kFq4, 128, 256, 32, true, format::AffineScale::kF32, 128, 32, 128,
                1304);
  CheckLinearA8(format::FitqCode::kPlain8, 128, 256, 4, false, format::AffineScale::kF16, 128, 32,
                0, 1305);

  // Scratch hardening: a16_only=false must still cover A16 scratch when rot_in<=1 forces A16.
  EXPECT_GE(FitqLinearScratchBytes(4, 256, 128, false), FitqLinearScratchBytes(4, 256, 128, true));
  EXPECT_GE(FitqMoeScratchBytes(4, 256, 128, false, 8, false, false),
            FitqMoeScratchBytes(4, 256, 128, true, 8, false, false));

  // Launcher validation rejects malformed rot_out, plain8 K, and a8_block_size.
  const auto features = QueryDeviceFeatures();
  DeviceBuf<std::byte> dummy(4096);
  DeviceBuf<float> dx(1024), dy(1024);
  DeviceBuf<std::int8_t> ds8(1024);
  DeviceBuf<float> dsc(64);
  DeviceBuf<std::int32_t> dsum(64);
  FitqLinearOperands bad{.code = format::FitqCode::kFq4,
                         .scale_dtype = format::AffineScale::kF32,
                         .input_major = true,
                         .a16_only = false,
                         .a8_block_size = 128,
                         .rot_in = 128,
                         .rot_out = 3,  // not power of two
                         .unit = 0.05F,
                         .n = 128,
                         .k = 256,
                         .streams = dummy.ptr,
                         .s_row = dummy.ptr};
  EXPECT_FALSE(RunFitqGemvA8(bad, ds8.ptr, dsc.ptr, dsum.ptr, 1, dy.ptr, 128, features, nullptr)
                   .has_value());
  EXPECT_FALSE(RunFitqMmaA8(bad, ds8.ptr, dsc.ptr, dsum.ptr, 32, dy.ptr, 128, features, nullptr)
                   .has_value());
  bad.rot_out = 256;  // > 128
  EXPECT_FALSE(RunFitqGemvA8(bad, ds8.ptr, dsc.ptr, dsum.ptr, 1, dy.ptr, 128, features, nullptr)
                   .has_value());
  bad.rot_out = 128;
  bad.a8_block_size = 12;  // not multiple of 16
  EXPECT_FALSE(RunFitqGemvA8(bad, ds8.ptr, dsc.ptr, dsum.ptr, 1, dy.ptr, 128, features, nullptr)
                   .has_value());
  bad.code = format::FitqCode::kPlain8;
  bad.a8_block_size = 0;
  bad.k = 130;  // not multiple of 4
  EXPECT_FALSE(RunFitqGemvA8(bad, ds8.ptr, dsc.ptr, dsum.ptr, 1, dy.ptr, 128, features, nullptr)
                   .has_value());
  FitqExpertDesc desc{};
  DeviceBuf<FitqExpertDesc> d_desc(1);
  DeviceBuf<std::uint32_t> d_off(2);
  DeviceBuf<std::int32_t> d_idx(1);
  FitqMoeOperands bad_moe{.experts = 1,
                          .n = 128,
                          .k = 256,
                          .rot_in = 64,
                          .rot_out = 128,
                          .a8_block_size = 128,  // does not divide rot_in=64
                          .desc = d_desc.ptr,
                          .group_offsets = d_off.ptr,
                          .row_indices = d_idx.ptr,
                          .pairs = 1,
                          .x = dx.ptr,
                          .x_rows = 1,
                          .x_stride = 256,
                          .y = dy.ptr,
                          .y_stride = 128,
                          .scratch = dummy.ptr,
                          .scratch_bytes = 4096};
  EXPECT_FALSE(RunFitqMoeGrouped(bad_moe, features, nullptr).has_value());
  bad_moe.rot_in = 128;
  bad_moe.rot_out = 256;
  EXPECT_FALSE(RunFitqMoeGrouped(bad_moe, features, nullptr).has_value());
  (void)desc;
}

TEST(FitqGpuTest, FusedMoeGluSharedAndDistinctSignsMmaAndDecode) {
  const auto features = QueryDeviceFeatures();
  constexpr std::uint32_t kExperts = 3;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kXRows = 24;
  constexpr std::uint16_t kRotIn = 128;
  constexpr std::uint16_t kRotOut = 128;
  constexpr std::uint16_t kBlk = 128;

  const format::FitqCode g_codes[kExperts] = {format::FitqCode::kFq3p5, format::FitqCode::kFq4p5,
                                              format::FitqCode::kFq3p5};
  const format::FitqCode u_codes[kExperts] = {format::FitqCode::kFq4p5, format::FitqCode::kFq3p5,
                                              format::FitqCode::kFq4};

  std::mt19937 rng(0xF170E101U);
  std::uniform_real_distribution<float> dist(-0.8F, 0.8F);
  std::vector<float> x(kXRows * kK);
  for (float& v : x) v = dist(rng);
  DeviceBuf<float> dx(x.size());
  dx.Upload(x);

  for (const bool shared_gu_signs : {true, false}) {
    std::vector<SynthMatrix> g_mats(kExperts), u_mats(kExperts);
    std::vector<std::unique_ptr<DeviceBuf<std::byte>>> g_ws, u_ws, g_ss, u_ss;
    std::vector<std::unique_ptr<DeviceBuf<std::uint32_t>>> g_is, u_is, g_os, u_os;
    std::vector<FitqExpertDesc> g_descs(kExperts), u_descs(kExperts);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      g_mats[e] = MakeSynthMatrix(g_codes[e], kN, kK, format::AffineScale::kF32, 4100 + e);
      u_mats[e] = MakeSynthMatrix(u_codes[e], kN, kK, format::AffineScale::kF32, 4200 + e);
      if (shared_gu_signs) {
        u_mats[e].in_signs = g_mats[e].in_signs;
      }
      g_ws.push_back(std::make_unique<DeviceBuf<std::byte>>(g_mats[e].streams.size()));
      g_ws.back()->Upload(g_mats[e].streams);
      g_ss.push_back(std::make_unique<DeviceBuf<std::byte>>(g_mats[e].s_row.size()));
      g_ss.back()->Upload(g_mats[e].s_row);
      g_is.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(g_mats[e].in_signs.size()));
      g_is.back()->Upload(g_mats[e].in_signs);
      g_os.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(g_mats[e].out_signs.size()));
      g_os.back()->Upload(g_mats[e].out_signs);

      u_ws.push_back(std::make_unique<DeviceBuf<std::byte>>(u_mats[e].streams.size()));
      u_ws.back()->Upload(u_mats[e].streams);
      u_ss.push_back(std::make_unique<DeviceBuf<std::byte>>(u_mats[e].s_row.size()));
      u_ss.back()->Upload(u_mats[e].s_row);
      u_is.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(u_mats[e].in_signs.size()));
      u_is.back()->Upload(u_mats[e].in_signs);
      u_os.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(u_mats[e].out_signs.size()));
      u_os.back()->Upload(u_mats[e].out_signs);

      g_descs[e] = {.streams = g_ws.back()->ptr,
                    .s_row = g_ss.back()->ptr,
                    .in_signs = g_is.back()->ptr,
                    .out_signs = g_os.back()->ptr,
                    .unit = g_mats[e].unit,
                    .code = static_cast<std::uint8_t>(g_codes[e]),
                    .scale_is_f32 = 1,
                    .input_major = 1,
                    .a16_only = 0,
                    .rot_in = kRotIn,
                    .rot_out = kRotOut,
                    .a8_block_size = kBlk};
      u_descs[e] = {.streams = u_ws.back()->ptr,
                    .s_row = u_ss.back()->ptr,
                    .in_signs = shared_gu_signs ? g_is.back()->ptr : u_is.back()->ptr,
                    .out_signs = u_os.back()->ptr,
                    .unit = u_mats[e].unit,
                    .code = static_cast<std::uint8_t>(u_codes[e]),
                    .scale_is_f32 = 1,
                    .input_major = 1,
                    .a16_only = 0,
                    .rot_in = kRotIn,
                    .rot_out = kRotOut,
                    .a8_block_size = kBlk};
    }

    // Expert 0 has one pair, Expert 1 is empty. Expert 2 spans both grid.z
    // slices, a second iteration on one slice and a partial final tile.
    const std::vector<std::uint32_t> offsets{0, 1, 1, 103};
    std::vector<std::int32_t> row_idx;
    row_idx.push_back(3);
    for (std::uint32_t i = 0; i < 102; ++i)
      row_idx.push_back(static_cast<std::int32_t>(i % kXRows));
    const std::uint64_t pairs = row_idx.size();

    DeviceBuf<FitqExpertDesc> dg(kExperts), du(kExperts);
    dg.Upload(g_descs);
    du.Upload(u_descs);
    DeviceBuf<std::uint32_t> d_off(offsets.size());
    d_off.Upload(offsets);
    DeviceBuf<std::int32_t> d_idx(row_idx.size());
    d_idx.Upload(row_idx);
    DeviceBuf<float> dy(pairs * kN);
    const std::uint64_t scratch_bytes =
        FitqMoeGluScratchBytes(kXRows, kK, kBlk, false, pairs, true, shared_gu_signs, false);
    DeviceBuf<std::byte> d_scratch(scratch_bytes);

    FitqMoeGluOperands op{.experts = kExperts,
                          .n = kN,
                          .k = kK,
                          .rot_in = kRotIn,
                          .rot_out = kRotOut,
                          .a8_block_size = kBlk,
                          .a16_only = false,
                          .per_expert_in_signs = true,
                          .shared_gate_up_in_signs = shared_gu_signs,
                          .mixed_a16 = false,
                          .glu = 0,  // ir::GluKind::kSwiGlu
                          .gate_desc = dg.ptr,
                          .up_desc = du.ptr,
                          .group_offsets = d_off.ptr,
                          .row_indices = d_idx.ptr,
                          .pairs = pairs,
                          .x = dx.ptr,
                          .x_rows = kXRows,
                          .x_stride = kK,
                          .y = dy.ptr,
                          .y_stride = kN,
                          .scratch = d_scratch.ptr,
                          .scratch_bytes = scratch_bytes};
    auto st = RunFitqMoeGluGrouped(op, features, nullptr);
    ASSERT_TRUE(st) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto y_gpu = dy.Download();

    for (std::uint32_t e = 0; e < kExperts; ++e) {
      for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
        const auto tok = static_cast<std::uint64_t>(row_idx[p]);
        std::vector<float> g_ref(kN), u_ref(kN), ref_out(kN);
        ASSERT_TRUE(reference::fitq::A8MatVec(
            g_codes[e], kN, kK, true, g_mats[e].unit, format::AffineScale::kF32, kRotIn, kRotOut,
            kBlk, g_mats[e].streams, g_mats[e].s_row, g_mats[e].in_signs, g_mats[e].out_signs,
            std::span<const float>(x).subspan(tok * kK, kK), g_ref));
        ASSERT_TRUE(reference::fitq::A8MatVec(
            u_codes[e], kN, kK, true, u_mats[e].unit, format::AffineScale::kF32, kRotIn, kRotOut,
            kBlk, u_mats[e].streams, u_mats[e].s_row, u_mats[e].in_signs, u_mats[e].out_signs,
            std::span<const float>(x).subspan(tok * kK, kK), u_ref));
        for (std::uint64_t i = 0; i < kN; ++i) {
          ref_out[i] = (g_ref[i] / (1.0F + std::exp(-g_ref[i]))) * u_ref[i];
        }
        const float scale = std::max(1.0F, MaxAbs(ref_out));
        EXPECT_LT(MaxAbsErr(std::span<const float>(y_gpu).subspan(p * kN, kN), ref_out),
                  1.5e-3F * scale)
            << "shared_gu=" << shared_gu_signs << " expert=" << e << " pair=" << p;
      }
    }
  }
}

TEST(FitqGpuTest, DecodeFastPathMoeAndAllGluKinds) {
  const auto features = QueryDeviceFeatures();
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint16_t kRotIn = 128;
  constexpr std::uint16_t kRotOut = 128;
  constexpr std::uint64_t kXRows = 1;

  auto ref_glu = [](std::uint8_t kind, float g, float u, float limit, float up_limit) -> float {
    const double gd = g, ud = u, ld = limit, uld = up_limit;
    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    switch (kind) {
      case 0:
        return static_cast<float>(silu(gd) * ud);
      case 1:
        return static_cast<float>(0.5 * gd * (1.0 + std::erf(gd * 0.70710678118654752440)) * ud);
      case 2:
        return static_cast<float>(
            0.5 * gd * (1.0 + std::tanh(0.79788456080286535588 * (gd + 0.044715 * gd * gd * gd))) *
            ud);
      case 3:
        return static_cast<float>(silu(std::min(gd, ld)) * std::clamp(ud, -ld, ld));
      case 5:
        return static_cast<float>(ld * std::tanh(gd / ld) / (1.0 + std::exp(-gd)) * uld *
                                  std::tanh(ud / uld));
      default:
        return 0.0F;
    }
  };

  // Large input amplitude drives gates well past +/-limit for Clamp & Softcap coverage.
  std::mt19937 rng(0xC4D001U);
  std::uniform_real_distribution<float> xdist(-6.0F, 6.0F);
  std::vector<float> x(kXRows * kK);
  for (auto& v : x) v = xdist(rng);
  std::vector<float> two_rows = x;
  two_rows.insert(two_rows.end(), x.begin(), x.end());
  DeviceBuf<float> dx(two_rows.size());
  dx.Upload(two_rows);

  for (const std::uint16_t blk : {std::uint16_t{0}, std::uint16_t{64}, std::uint16_t{128}}) {
    const bool imaj = blk > 0;
    const std::array<format::FitqCode, kExperts> g_codes = {
        blk == 0 ? format::FitqCode::kT4 : format::FitqCode::kFq4,
        format::FitqCode::kPlain8,
        blk == 0 ? format::FitqCode::kT5 : format::FitqCode::kFq4p5,
        format::FitqCode::kPlain8,
    };
    const std::array<format::FitqCode, kExperts> u_codes = {
        format::FitqCode::kPlain8,
        blk == 0 ? format::FitqCode::kT4 : format::FitqCode::kFq3p5,
        blk == 0 ? format::FitqCode::kT4 : format::FitqCode::kFq4,
        format::FitqCode::kPlain8,
    };

    std::vector<SynthMatrix> g_mats, u_mats;
    std::vector<std::unique_ptr<DeviceBuf<std::byte>>> g_ws, g_ss, u_ws, u_ss;
    std::vector<std::unique_ptr<DeviceBuf<std::uint32_t>>> g_is, g_os, u_is, u_os;
    std::vector<FitqExpertDesc> g_descs(kExperts), u_descs(kExperts);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      g_mats.push_back(MakeSynthMatrix(g_codes[e], kN, kK, format::AffineScale::kF32, 3000 + e));
      u_mats.push_back(MakeSynthMatrix(u_codes[e], kN, kK, format::AffineScale::kF32, 3100 + e));
      g_ws.push_back(std::make_unique<DeviceBuf<std::byte>>(g_mats[e].streams.size()));
      g_ws.back()->Upload(g_mats[e].streams);
      g_ss.push_back(std::make_unique<DeviceBuf<std::byte>>(g_mats[e].s_row.size()));
      g_ss.back()->Upload(g_mats[e].s_row);
      g_is.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(g_mats[e].in_signs.size()));
      g_is.back()->Upload(g_mats[e].in_signs);
      g_os.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(g_mats[e].out_signs.size()));
      g_os.back()->Upload(g_mats[e].out_signs);
      u_ws.push_back(std::make_unique<DeviceBuf<std::byte>>(u_mats[e].streams.size()));
      u_ws.back()->Upload(u_mats[e].streams);
      u_ss.push_back(std::make_unique<DeviceBuf<std::byte>>(u_mats[e].s_row.size()));
      u_ss.back()->Upload(u_mats[e].s_row);
      u_is.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(u_mats[e].in_signs.size()));
      u_is.back()->Upload(u_mats[e].in_signs);
      u_os.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(u_mats[e].out_signs.size()));
      u_os.back()->Upload(u_mats[e].out_signs);

      g_descs[e] = {.streams = g_ws.back()->ptr,
                    .s_row = g_ss.back()->ptr,
                    .in_signs = g_is.back()->ptr,
                    .out_signs = g_os.back()->ptr,
                    .unit = g_mats[e].unit,
                    .code = static_cast<std::uint8_t>(g_codes[e]),
                    .scale_is_f32 = 1,
                    .input_major = static_cast<std::uint8_t>(imaj ? 1 : 0),
                    .a16_only = 0,
                    .rot_in = kRotIn,
                    .rot_out = kRotOut,
                    .a8_block_size = blk};
      u_descs[e] = {.streams = u_ws.back()->ptr,
                    .s_row = u_ss.back()->ptr,
                    .in_signs = u_is.back()->ptr,
                    .out_signs = u_os.back()->ptr,
                    .unit = u_mats[e].unit,
                    .code = static_cast<std::uint8_t>(u_codes[e]),
                    .scale_is_f32 = 1,
                    .input_major = static_cast<std::uint8_t>(imaj ? 1 : 0),
                    .a16_only = 0,
                    .rot_in = kRotIn,
                    .rot_out = kRotOut,
                    .a8_block_size = blk};
    }

    // Two groups cross the 16-row MMA boundary (trellis and plain8).
    // Include an empty interior group, both invalid sentinels and reverse scatter.
    const std::vector<std::uint32_t> offsets{0, 20, 20, 22, 42};
    const std::uint64_t pairs = offsets.back();
    std::vector<std::int32_t> row_idx(pairs, 0);
    row_idx[1] = -1;
    row_idx.back() = 1;
    std::vector<std::int32_t> pair_out(pairs);
    for (std::size_t p = 0; p < pairs; ++p) pair_out[p] = static_cast<std::int32_t>(pairs - 1 - p);

    DeviceBuf<FitqExpertDesc> dg(kExperts), du(kExperts);
    dg.Upload(g_descs);
    du.Upload(u_descs);
    DeviceBuf<std::uint32_t> d_off(offsets.size());
    d_off.Upload(offsets);
    DeviceBuf<std::int32_t> d_idx(row_idx.size());
    d_idx.Upload(row_idx);
    DeviceBuf<std::int32_t> d_pout(pair_out.size());
    d_pout.Upload(pair_out);

    const auto check_rows = [&](const auto& decoded, const auto& grouped) {
      for (std::size_t p = 0; p < pairs; ++p) {
        if (row_idx[p] != 0) continue;
        const auto base = static_cast<std::size_t>(pair_out[p]) * kN;
        EXPECT_EQ(std::memcmp(decoded.data() + base, grouped.data() + base, kN * sizeof(float)), 0)
            << "blk=" << blk << " p=" << p;
      }
    };

    // 1) RunFitqMoeGrouped decode fast path (x_rows=1, hits FitqMoeDecodeA8Kernel).
    {
      DeviceBuf<float> dy(pairs * kN);
      const std::uint64_t scratch_bytes =
          FitqMoeScratchBytes(kXRows, kK, blk, false, pairs, true, false);
      DeviceBuf<std::byte> d_scratch(scratch_bytes);
      FitqMoeOperands mop{.experts = kExperts,
                          .n = kN,
                          .k = kK,
                          .rot_in = kRotIn,
                          .rot_out = kRotOut,
                          .a8_block_size = blk,
                          .a16_only = false,
                          .per_expert_in_signs = true,
                          .mixed_a16 = false,
                          .desc = dg.ptr,
                          .group_offsets = d_off.ptr,
                          .row_indices = d_idx.ptr,
                          .pair_out = d_pout.ptr,
                          .pairs = pairs,
                          .x = dx.ptr,
                          .x_rows = kXRows,
                          .x_stride = kK,
                          .y = dy.ptr,
                          .y_stride = kN,
                          .scratch = d_scratch.ptr,
                          .scratch_bytes = scratch_bytes};
      auto st = RunFitqMoeGrouped(mop, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto y_gpu = dy.Download();
      // The same pairs take the grouped MMA path with two input rows.
      // The former out-of-range sentinel (1) now points at the duplicate row.
      ASSERT_EQ(cudaMemset(dy.ptr, 0xff, dy.count * sizeof(float)), cudaSuccess);
      mop.x_rows = 2;
      st = RunFitqMoeGrouped(mop, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      check_rows(y_gpu, dy.Download());
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
          const auto slot = static_cast<std::size_t>(pair_out[p]);
          const auto got = std::span<const float>(y_gpu).subspan(slot * kN, kN);
          if (row_idx[p] < 0 || static_cast<std::uint64_t>(row_idx[p]) >= kXRows) {
            for (float v : got) EXPECT_EQ(v, 0.0F) << "blk=" << blk << " p=" << p;
            continue;
          }
          std::vector<float> ref_out(kN);
          ASSERT_TRUE(reference::fitq::A8MatVec(
              g_codes[e], kN, kK, imaj, g_mats[e].unit, format::AffineScale::kF32, kRotIn, kRotOut,
              blk, g_mats[e].streams, g_mats[e].s_row, g_mats[e].in_signs, g_mats[e].out_signs, x,
              ref_out));
          const float scale = std::max(1.0F, MaxAbs(ref_out));
          EXPECT_LT(MaxAbsErr(got, ref_out), 1.5e-3F * scale) << "blk=" << blk << " e=" << e;
        }
      }
    }

    // 2) RunFitqMoeGluGrouped decode fast path across ALL accepted GLU kinds.
    const std::array<std::uint8_t, 5> glu_kinds = {0, 1, 2, 3, 5};
    constexpr float kLimit = 0.5F;
    constexpr float kUpLimit = 0.75F;
    for (const std::uint8_t gk : glu_kinds) {
      DeviceBuf<float> dy(pairs * kN);
      const std::uint64_t scratch_bytes =
          FitqMoeGluScratchBytes(kXRows, kK, blk, false, pairs, true, false, false);
      DeviceBuf<std::byte> d_scratch(scratch_bytes);
      FitqMoeGluOperands op{.experts = kExperts,
                            .n = kN,
                            .k = kK,
                            .rot_in = kRotIn,
                            .rot_out = kRotOut,
                            .a8_block_size = blk,
                            .a16_only = false,
                            .per_expert_in_signs = true,
                            .shared_gate_up_in_signs = false,
                            .mixed_a16 = false,
                            .glu = gk,
                            .limit = kLimit,
                            .up_limit = kUpLimit,
                            .gate_desc = dg.ptr,
                            .up_desc = du.ptr,
                            .group_offsets = d_off.ptr,
                            .row_indices = d_idx.ptr,
                            .pair_out = d_pout.ptr,
                            .pairs = pairs,
                            .x = dx.ptr,
                            .x_rows = kXRows,
                            .x_stride = kK,
                            .y = dy.ptr,
                            .y_stride = kN,
                            .scratch = d_scratch.ptr,
                            .scratch_bytes = scratch_bytes};
      auto st = RunFitqMoeGluGrouped(op, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto y_gpu = dy.Download();
      // The same pairs take the grouped MMA path with two input rows.
      // The former out-of-range sentinel (1) now points at the duplicate row.
      ASSERT_EQ(cudaMemset(dy.ptr, 0xff, dy.count * sizeof(float)), cudaSuccess);
      op.x_rows = 2;
      st = RunFitqMoeGluGrouped(op, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      check_rows(y_gpu, dy.Download());
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
          const auto slot = static_cast<std::size_t>(pair_out[p]);
          const auto got = std::span<const float>(y_gpu).subspan(slot * kN, kN);
          if (row_idx[p] < 0 || static_cast<std::uint64_t>(row_idx[p]) >= kXRows) {
            for (float v : got)
              EXPECT_EQ(v, 0.0F) << "blk=" << blk << " glu=" << int(gk) << " p=" << p;
            continue;
          }
          std::vector<float> g_ref(kN), u_ref(kN), ref_out(kN);
          ASSERT_TRUE(reference::fitq::A8MatVec(g_codes[e], kN, kK, imaj, g_mats[e].unit,
                                                format::AffineScale::kF32, kRotIn, kRotOut, blk,
                                                g_mats[e].streams, g_mats[e].s_row,
                                                g_mats[e].in_signs, g_mats[e].out_signs, x, g_ref));
          ASSERT_TRUE(reference::fitq::A8MatVec(u_codes[e], kN, kK, imaj, u_mats[e].unit,
                                                format::AffineScale::kF32, kRotIn, kRotOut, blk,
                                                u_mats[e].streams, u_mats[e].s_row,
                                                u_mats[e].in_signs, u_mats[e].out_signs, x, u_ref));
          for (std::uint64_t i = 0; i < kN; ++i) {
            ref_out[i] = ref_glu(gk, g_ref[i], u_ref[i], kLimit, kUpLimit);
          }
          const float scale = std::max(1.0F, MaxAbs(ref_out));
          EXPECT_LT(MaxAbsErr(got, ref_out), 2e-3F * scale)
              << "blk=" << blk << " glu=" << int(gk) << " e=" << e;
        }
      }
    }
  }
}

TEST(FitqGpuTest, MoeSingleTokenPerLaneMatchesGroupedBitExact) {
  const auto features = QueryDeviceFeatures();
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint64_t kN = 128;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint16_t kRotIn = 128;
  constexpr std::uint32_t kPairs = 3;
  // Permuted row_indices and pair_out with x_rows == pairs > 1 (single-token down projection).
  const std::vector<std::uint32_t> offsets = {0, 1, 2, 2, 3};
  const std::vector<std::int32_t> row_idx = {2, 0, 1};
  const std::vector<std::int32_t> pair_out = {1, 2, 0};

  std::mt19937 rng(0x51A61E01U);
  std::vector<float> x(static_cast<std::size_t>(kPairs) * kK);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = std::uniform_real_distribution<float>(-1.5F, 1.5F)(rng);
  }
  DeviceBuf<float> dx(x.size());
  dx.Upload(x);
  DeviceBuf<std::uint32_t> d_off(offsets.size());
  d_off.Upload(offsets);
  DeviceBuf<std::int32_t> d_idx(row_idx.size());
  d_idx.Upload(row_idx);
  DeviceBuf<std::int32_t> d_pout(pair_out.size());
  d_pout.Upload(pair_out);

  for (const std::uint16_t rot_out : {std::uint16_t{64}, std::uint16_t{128}}) {
    for (const std::uint16_t blk : {std::uint16_t{0}, std::uint16_t{128}}) {
      const bool imaj = blk != 0U;
      const std::array<format::FitqCode, kExperts> codes = {
          blk == 0 ? format::FitqCode::kT4 : format::FitqCode::kFq4,
          format::FitqCode::kPlain8,
          blk == 0 ? format::FitqCode::kT5 : format::FitqCode::kFq4p5,
          blk == 0 ? format::FitqCode::kT4 : format::FitqCode::kFq3p5,
      };
      std::vector<SynthMatrix> mats;
      std::vector<FitqExpertDesc> descs;
      std::vector<std::unique_ptr<DeviceBuf<std::byte>>> d_st, d_sr;
      std::vector<std::unique_ptr<DeviceBuf<std::uint32_t>>> d_in, d_out;
      mats.reserve(kExperts);
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        mats.push_back(MakeSynthMatrix(codes[e], kN, kK, format::AffineScale::kF32,
                                       0x7700U + std::uint32_t{rot_out} * 13U + blk + e * 19U));
        const auto& m = mats.back();
        d_st.push_back(std::make_unique<DeviceBuf<std::byte>>(m.streams.size()));
        d_st.back()->Upload(m.streams);
        d_sr.push_back(std::make_unique<DeviceBuf<std::byte>>(m.s_row.size()));
        d_sr.back()->Upload(m.s_row);
        d_in.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(m.in_signs.size()));
        d_in.back()->Upload(m.in_signs);
        d_out.push_back(std::make_unique<DeviceBuf<std::uint32_t>>(m.out_signs.size()));
        d_out.back()->Upload(m.out_signs);
        FitqExpertDesc d{};
        d.streams = d_st.back()->ptr;
        d.s_row = d_sr.back()->ptr;
        d.in_signs = d_in.back()->ptr;
        d.out_signs = d_out.back()->ptr;
        d.unit = m.unit;
        d.code = static_cast<std::uint8_t>(codes[e]);
        d.scale_is_f32 = 1U;
        d.input_major = imaj ? 1U : 0U;
        d.a16_only = 0U;
        d.rot_in = kRotIn;
        d.rot_out = rot_out;
        d.a8_block_size = blk;
        descs.push_back(d);
      }
      DeviceBuf<FitqExpertDesc> dg(descs.size());
      dg.Upload(descs);

      const std::uint64_t scratch_bytes =
          FitqMoeScratchBytes(kPairs, kK, blk, false, kPairs, true, false);
      DeviceBuf<std::byte> d_scratch(scratch_bytes);
      DeviceBuf<float> dy(static_cast<std::size_t>(kPairs) * kN);
      FitqMoeOperands op{.experts = kExperts,
                         .n = kN,
                         .k = kK,
                         .rot_in = kRotIn,
                         .rot_out = rot_out,
                         .a8_block_size = blk,
                         .a16_only = false,
                         .per_expert_in_signs = true,
                         .mixed_a16 = false,
                         .desc = dg.ptr,
                         .group_offsets = d_off.ptr,
                         .row_indices = d_idx.ptr,
                         .pair_out = d_pout.ptr,
                         .pairs = kPairs,
                         .x = dx.ptr,
                         .x_rows = kPairs,
                         .x_stride = kK,
                         .y = dy.ptr,
                         .y_stride = kN,
                         .scratch = d_scratch.ptr,
                         .scratch_bytes = scratch_bytes,
                         .single_token = true};
      ASSERT_EQ(cudaMemset(dy.ptr, 0xff, dy.count * sizeof(float)), cudaSuccess);
      auto st = RunFitqMoeGrouped(op, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto y_decode = dy.Download();

      ASSERT_EQ(cudaMemset(dy.ptr, 0xff, dy.count * sizeof(float)), cudaSuccess);
      op.single_token = false;
      st = RunFitqMoeGrouped(op, features, nullptr);
      ASSERT_TRUE(st) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto y_grouped = dy.Download();

      EXPECT_EQ(std::memcmp(y_decode.data(), y_grouped.data(), y_decode.size() * sizeof(float)), 0)
          << "rot_out=" << rot_out << " blk=" << blk;

      for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
          const auto slot = static_cast<std::size_t>(pair_out[p]);
          const auto got = std::span<const float>(y_decode).subspan(slot * kN, kN);
          const auto x_row =
              std::span<const float>(x).subspan(static_cast<std::size_t>(row_idx[p]) * kK, kK);
          std::vector<float> ref_out(kN);
          ASSERT_TRUE(reference::fitq::A8MatVec(
              codes[e], kN, kK, imaj, mats[e].unit, format::AffineScale::kF32, kRotIn, rot_out, blk,
              mats[e].streams, mats[e].s_row, mats[e].in_signs, mats[e].out_signs, x_row, ref_out));
          const float scale = std::max(1.0F, MaxAbs(ref_out));
          EXPECT_LT(MaxAbsErr(got, ref_out), 1.5e-3F * scale)
              << "rot_out=" << rot_out << " blk=" << blk << " e=" << e;
        }
      }
    }
  }
}

}  // namespace
}  // namespace llmp::kernels::decode