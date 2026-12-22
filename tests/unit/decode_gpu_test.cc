// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The block decoders under the product templates (kernels/decode/products.h,
// D-108) on a GPU (label `gpu`, and `gpu-discrete`: the GB10 and the
// discrete sm_86 target). Every decoder under every template, at input
// rows {1, 2, 3, 8, 16} (the vector templates) and {1, 2, 3, 8, 16, 64,
// 100, 512, 2048} (matrix, matrix_fma, grouped, rows), against the CPU
// reference decode (kernels/reference/decode.h) and an F64 product of its
// values; weights of several matrices, a grouped product's empty and
// mismatched experts, edge codes (NaN, E8M0 0 and 0xFF, subnormal and
// zero scales), and every template captured into a graph.
//
// Weights are generated in each format: random codes and valid scales
// (E4M3 block scales 2^-3 to 7.5, E8M0 2^-5 to 2^3, NaN codes avoided),
// NVFP4 with a tensor scale per stacked half, dense and Q8_0 through the
// reference encoders. K is 256 plus the decoder's K multiple (a K tile
// half full where the multiple is 16), N 136 (no whole tile or scale
// atom), and every product reads an output range [4, 131).
//
// Tolerances, as bounds on |device - F64| for each output:
//   vector, vector_glu, matrix_fma: (K + 4) · 2^-24 · Σ|w x| (inputs and
//     decoded weights exact in F32; F32 sums in any order, and the tensor
//     scale's rounding);
//   matrix, grouped (mma.sync): that plus 2^-8 · Σ|w x| (inputs rounded to
//     BF16) or 2^-11 · Σ|w x| (to F16), plus 2^-11 · Σ|w x| for Q8_0 (its
//     d · q rounded to F16), plus 2^-24 · Σ|w| (F16 subnormal inputs);
//   vector_glu: the gate's and up's bounds through the GLU (slopes below
//     1.2) plus 2^-20 of the result (F32 exp, erf and tanh);
//   rows: bit-exact (the reference's arithmetic).
// Each product is also row-invariant: an input row's outputs at 16 or 64
// rows equal, bit for bit, its own one-row product.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "checked.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/op.h"
#include "kernels/decode/fp4_gemm.h"
#include "kernels/decode/fp8_gemm.h"
#include "kernels/decode/grouped_route.h"
#include "kernels/decode/i16_products.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/nvfp4_w4a8.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_grouped.h"
#include "kernels/decode/selected_products.h"
#include "kernels/decode/selected_rows.h"
#include "kernels/decode/selected_source.h"
#include "kernels/decode/sm86_kernels.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/lower.h"
#include "kernels/ggml/tensors.h"
#include "kernels/reference/decode.h"
#include "kernels/reference/exec.h"
#include "planner/plan.h"
#include "providers/cuda/cuda_device_execution.h"

using llmp::test_support::Checked;

namespace {

namespace format = llmp::format;
namespace decode = llmp::kernels::decode;
namespace ref = llmp::kernels::reference;
namespace execution = llmp::execution;
namespace ir = llmp::ir;
using decode::DecoderId;
using format::Encoding;
using format::Layout;
using format::PartRole;
using format::TensorFormat;
using llmp::test_support::Failed;

constexpr auto kDecoders = [] {
  std::array<DecoderId, static_cast<std::size_t>(DecoderId::kCount)> ids{};
  for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<DecoderId>(i);
  return ids;
}();
static_assert(kDecoders.size() == static_cast<std::size_t>(DecoderId::kCount));
constexpr std::array<std::uint64_t, 5> kVectorRows = {1, 2, 3, 8, 16};
constexpr std::array<std::uint64_t, 9> kRows = {1, 2, 3, 8, 16, 64, 100, 512, 2048};
constexpr std::uint64_t kN = 136;
constexpr std::uint64_t kFirst = 4;
constexpr std::uint64_t kOutputs = kN - 9;

std::uint64_t KFor(DecoderId id) {
  if (id == DecoderId::kAffineSplit || id == DecoderId::kAffinePermuted) return 256 + 32;
  if (id == DecoderId::kExl3Ring) return 256;
  return 256 + decode::DecoderKMultiple(id);
}

// Device memory, freed on scope exit.
class Buffer {
 public:
  explicit Buffer(std::size_t bytes) : bytes_(bytes) {
    EXPECT_EQ(cudaMalloc(&p_, std::max<std::size_t>(bytes, 16)), cudaSuccess);
  }
  template <typename T>
  explicit Buffer(const std::vector<T>& host) : Buffer(host.size() * sizeof(T)) {
    EXPECT_EQ(cudaMemcpy(p_, host.data(), bytes_, cudaMemcpyHostToDevice), cudaSuccess);
    // Kernels run on non-blocking streams, which the legacy stream's fills
    // and pageable copies are not ordered with (CatFlake).
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) = delete;
  Buffer& operator=(Buffer&&) = delete;
  ~Buffer() { (void)cudaFree(p_); }
  template <typename T>
  T* as() const {
    return static_cast<T*>(p_);
  }
  template <typename T>
  std::vector<T> Get() const {
    std::vector<T> out(bytes_ / sizeof(T));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(out.data(), p_, out.size() * sizeof(T), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  }
  void Fill(int byte) const {
    EXPECT_EQ(cudaMemset(p_, byte, bytes_), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // see Buffer(host)
  }

 private:
  void* p_ = nullptr;
  std::size_t bytes_;
};

std::uint8_t Scale4m3(std::mt19937& rng) {  // 2^-3 · 1 to 2^2 · 1.875
  const auto e = static_cast<std::uint8_t>(4 + (rng() % 6));
  const auto m = static_cast<std::uint8_t>(rng() % 8);
  return static_cast<std::uint8_t>((e << 3U) | m);
}
std::uint8_t ScaleE8m0(std::mt19937& rng) { return static_cast<std::uint8_t>(122 + (rng() % 9)); }
std::uint8_t CodeE4m3(std::mt19937& rng) {
  auto b = static_cast<std::uint8_t>(rng() & 0xFFU);
  return (b & 0x7FU) == 0x7FU ? static_cast<std::uint8_t>(b ^ 1U) : b;  // never NaN
}
std::byte B(std::uint8_t v) { return std::byte{v}; }

std::vector<float> Normal(std::size_t n, std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(n);
  for (float& v : out) {
    v = dist(rng);
  }
  return out;
}

struct HostWeight {
  TensorFormat format;
  std::vector<PartRole> roles;
  std::vector<std::vector<std::byte>> bytes;
};

// A weight of `matrices` matrices of [k, n] in the decoder's format, NVFP4
// with a tensor scale per stacked half.
HostWeight MakeWeight(DecoderId id, std::uint64_t k, std::uint64_t n, std::uint64_t matrices,
                      std::mt19937& rng, bool tensor_scale = true, std::uint8_t stacked = 2,
                      std::uint32_t block_rows = 128, std::uint32_t block_cols = 128,
                      bool zero_point = false, std::uint16_t group = 32,
                      std::uint8_t affine_bits = 4) {
  HostWeight w;
  TensorFormat& f = w.format;
  f.encoding = decode::DecoderEncoding(id);
  f.layout = decode::DecoderLayout(id);
  f.shape = format::ShapeOf(std::array{k, n, matrices}).value();
  if (f.encoding == Encoding::kNvfp4) {
    f.params.tensor_scale = tensor_scale;
    f.stacked = stacked;
  } else if (f.encoding == Encoding::kAffine) {
    f.params.bits = affine_bits;
    f.params.group = group;
    f.params.scale = format::AffineScale::kBF16;
    f.params.zero_point = zero_point;
  } else if (f.encoding == Encoding::kFp8Scaled) {
    f.params.block_rows = block_rows;
    f.params.block_cols = block_cols;
    f.stacked = stacked;
  } else if (f.encoding == Encoding::kExl3Trellis && f.layout == Layout::kSplit) {
    f.params.k_bits = 6;
    f.params.codebook = format::Codebook::kMul1;
    f.params.group = 64;
    f.params.ring_signs = true;
  }
  const format::PartList extents = Checked(format::PartsOf(f));
  for (const format::PartExtent& e : extents.parts()) {
    w.roles.push_back(e.role);
    std::vector<std::byte> bytes(e.bytes);
    switch (e.role) {
      case PartRole::kData:
        if (f.encoding == Encoding::kIQ1_M) {
          for (auto& b : bytes) b = B(static_cast<std::uint8_t>(rng()));
          for (std::size_t b = 0; b < bytes.size(); b += decode::kIq1MBlockBytes) {
            const std::uint16_t scale = static_cast<std::uint16_t>(0x2400U + rng() % 0x1000U);
            for (std::size_t nibble = 0; nibble < 4; ++nibble) {
              auto& high = bytes[b + 49 + 2 * nibble];
              high = (high & B(15)) |
                     B(static_cast<std::uint8_t>(((scale >> (4 * nibble)) & 15U) << 4U));
            }
          }
        } else if (f.encoding == Encoding::kQ8_1) {
          for (std::size_t b = 0; b < bytes.size(); b += decode::kQ8_1BlockBytes) {
            const std::uint16_t d = static_cast<std::uint16_t>(0x3400U + (rng() % 0x0800U));
            std::memcpy(bytes.data() + b, &d, 2);
            const std::uint16_t s = 0;
            std::memcpy(bytes.data() + b + 2, &s, 2);
            for (std::size_t j = 4; j < decode::kQ8_1BlockBytes; ++j) {
              bytes[b + j] = B(static_cast<std::uint8_t>(rng()));
            }
          }
        } else if (f.encoding == Encoding::kQ8_K) {
          for (std::size_t b = 0; b < bytes.size(); b += decode::kQ8_KBlockBytes) {
            const float d = 0.05f + static_cast<float>(rng() % 100) * 0.001f;
            std::memcpy(bytes.data() + b, &d, 4);
            for (std::size_t j = 4; j < 4 + 256; ++j) {
              bytes[b + j] = B(static_cast<std::uint8_t>(rng()));
            }
            std::memset(bytes.data() + b + 260, 0, 32);
          }
        } else if (f.layout == Layout::kDense || f.layout == Layout::kGgmlBlocks) {
          for (std::uint64_t m = 0; m < matrices; ++m) {
            const std::vector<float> values = Normal(n * k, rng);
            EXPECT_TRUE(ref::EncodeRows(f, m, 0, values, bytes).has_value());
          }
        } else if (f.layout == Layout::kGgmlNvfp4Blocks) {
          for (std::size_t b = 0; b < bytes.size(); b += 36) {
            for (std::size_t i = 0; i < 4; ++i) {
              bytes[b + i] = B(Scale4m3(rng));
            }
            for (std::size_t i = 4; i < 36; ++i) {
              bytes[b + i] = B(static_cast<std::uint8_t>(rng()));
            }
          }
        } else {  // row-interleaved NVFP4: codes, then scales
          const std::uint64_t row = (k / 2) + (k / 16);
          for (std::size_t r = 0; r < bytes.size(); r += row) {
            for (std::size_t i = 0; i < row; ++i) {
              bytes[r + i] = i < k / 2 ? B(static_cast<std::uint8_t>(rng())) : B(Scale4m3(rng));
            }
          }
        }
        break;
      case PartRole::kCodes:
        if (f.encoding == Encoding::kExl3Trellis && f.layout == Layout::kSplit) {
          for (std::byte& b : bytes) b = B(static_cast<std::uint8_t>(rng()));
          const std::uint64_t words_per_group =
              1ULL + ((static_cast<std::uint64_t>(f.params.group) * f.params.k_bits) / 16ULL);
          const std::uint64_t group_bytes = words_per_group * 2ULL;
          for (std::size_t off = 0; off < bytes.size(); off += group_bytes) {
            const std::uint16_t scale = static_cast<std::uint16_t>(0x3400U + (rng() % 0x0800U));
            std::memcpy(bytes.data() + off, &scale, 2);
          }
        } else {
          for (std::byte& b : bytes) {
            b = (f.encoding == Encoding::kMxfp8 || f.encoding == Encoding::kFp8Scaled)
                    ? B(CodeE4m3(rng))
                    : B(static_cast<std::uint8_t>(rng()));
          }
        }
        break;
      case PartRole::kBlockScales:
        if (f.encoding == Encoding::kAffine) {
          for (std::size_t i = 0; i < bytes.size(); i += 2) {
            const std::uint16_t s = static_cast<std::uint16_t>(0x3c00U + (rng() % 0x0380U));
            std::memcpy(bytes.data() + i, &s, 2);
          }
        } else if (f.encoding == Encoding::kFp8Scaled) {
          std::uniform_real_distribution<float> dist(0.25f, 2.0f);
          for (std::size_t i = 0; i < bytes.size(); i += 4) {
            const float s = dist(rng);
            std::memcpy(bytes.data() + i, &s, 4);
          }
        } else {
          for (std::byte& b : bytes) {
            b = (f.encoding == Encoding::kMxfp8 || f.encoding == Encoding::kMxfp4)
                    ? B(ScaleE8m0(rng))
                    : B(Scale4m3(rng));
          }
        }
        break;
      case PartRole::kBiases:
        for (std::size_t i = 0; i < bytes.size(); i += 2) {
          const std::uint16_t b = static_cast<std::uint16_t>(0x3a00U + (rng() % 0x0400U));
          std::memcpy(bytes.data() + i, &b, 2);
        }
        break;
      case PartRole::kZeros:  // every 4-bit zero point, each group its own
        for (std::byte& b : bytes) b = B(static_cast<std::uint8_t>(rng()));
        break;
      case PartRole::kInputOrder: {  // a random permutation of 0..K-1 each matrix
        std::vector<std::uint32_t> order(k);
        for (std::uint64_t m = 0; m < matrices; ++m) {
          std::iota(order.begin(), order.end(), 0U);
          std::ranges::shuffle(order, rng);
          std::memcpy(bytes.data() + (m * k * 4), order.data(), k * 4);
        }
        break;
      }
      case PartRole::kInputSigns:
        for (std::size_t i = 0; i < bytes.size(); i += 2) {
          const std::uint16_t sgn = (rng() & 1U) != 0 ? 0xBC00U : 0x3C00U;
          std::memcpy(bytes.data() + i, &sgn, 2);
        }
        break;
      case PartRole::kTensorScale: {
        std::uniform_real_distribution<float> dist(0.5f, 2.0f);
        for (std::size_t i = 0; i < bytes.size(); i += 4) {
          const float s = dist(rng);
          std::memcpy(bytes.data() + i, &s, 4);
        }
        break;
      }
      default:
        ADD_FAILURE() << "unexpected part";
    }
    w.bytes.push_back(std::move(bytes));
  }
  return w;
}

// A weight on the device, with its reference values [matrices][n][k].
struct DeviceWeight {
  TensorFormat format;
  std::vector<std::unique_ptr<Buffer>> buffers;
  std::vector<decode::DevicePart> parts;
  std::vector<float> values;
  // An act-order weight's products gather their input here (D-133).
  std::unique_ptr<Buffer> scratch;
  std::uint64_t scratch_bytes = 0;
  void* scratch_ptr() const { return scratch ? scratch->as<void>() : nullptr; }
  decode::Weight weight(std::uint64_t matrix = 0) const {
    return {.format = format, .parts = parts, .matrix = matrix};
  }
  const float* row(std::uint64_t matrix, std::uint64_t r) const {
    return values.data() + (((matrix * format.shape.ne[1]) + r) * format.shape.ne[0]);
  }
};

std::unique_ptr<DeviceWeight> Upload(const HostWeight& host) {
  auto d = std::make_unique<DeviceWeight>();
  d->format = host.format;
  if (host.format.layout == Layout::kPermutedSplit) {
    d->scratch_bytes = std::uint64_t{64} << 20U;
    d->scratch = std::make_unique<Buffer>(d->scratch_bytes);
  }
  std::vector<ref::PartView> views;
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    d->buffers.push_back(std::make_unique<Buffer>(host.bytes[i]));
    d->parts.push_back({.role = host.roles[i],
                        .address = d->buffers.back()->as<void>(),
                        .bytes = host.bytes[i].size()});
    views.push_back({.role = host.roles[i], .bytes = host.bytes[i]});
  }
  const std::uint64_t k = host.format.shape.ne[0];
  const std::uint64_t n = host.format.shape.ne[1];
  const std::uint64_t matrices = format::Matrices(host.format);
  d->values.resize(matrices * n * k);
  for (std::uint64_t m = 0; m < matrices; ++m) {
    const auto ok = ref::DecodeRows(host.format, views, m, 0, n,
                                    std::span(d->values).subspan(m * n * k, n * k));
    EXPECT_TRUE(ok.has_value());
  }
  return d;
}

// Σ w x, Σ|w x| and Σ|w|, in F64.
struct Dot {
  double sum = 0;
  double abs = 0;
  double wabs = 0;
};
Dot DotOf(const float* w, const float* x, std::uint64_t k) {
  Dot d;
  for (std::uint64_t i = 0; i < k; ++i) {
    const double p = static_cast<double>(w[i]) * static_cast<double>(x[i]);
    d.sum += p;
    d.abs += std::abs(p);
    d.wabs += std::abs(static_cast<double>(w[i]));
  }
  return d;
}

double Tolerance(DecoderId id, bool mma, std::uint64_t k) {
  double t = static_cast<double>(k + 4) * 0x1p-24;
  if (mma && decode::DecoderHasMma(id)) {
    t += decode::DecoderMmaElement(id) == "f16" ? 0x1p-11 : 0x1p-8;
    if (id == DecoderId::kQ8_0Blocks || id == DecoderId::kQ8_1Blocks) {
      t += 0x1p-11;
    }
  }
  return t;
}

double Bound(const Dot& d, double tolerance) { return (tolerance * d.abs) + (0x1p-24 * d.wabs); }

struct Inputs {
  std::uint64_t rows = 0;
  std::uint64_t stride = 0;
  std::vector<float> host;
  std::unique_ptr<Buffer> device;
  const float* row(std::uint64_t t) const { return host.data() + (t * stride); }
};
Inputs MakeInputs(std::uint64_t rows, std::uint64_t k, std::mt19937& rng) {
  Inputs x;
  x.rows = rows;
  x.stride = k + 4;
  x.host = Normal(rows * x.stride, rng);
  x.device = std::make_unique<Buffer>(x.host);
  return x;
}

// A product's outputs against the F64 product of the reference values.
// Returns the largest error as a fraction of its bound.
double ExpectProduct(const std::vector<float>& y, std::uint64_t y_stride, const Inputs& x,
                     const DeviceWeight& w, std::uint64_t matrix, double tolerance,
                     const std::string& what) {
  const std::uint64_t k = w.format.shape.ne[0];
  double worst = 0;
  for (std::uint64_t t = 0; t < x.rows; ++t) {
    for (std::uint64_t j = 0; j < kOutputs; ++j) {
      const Dot d = DotOf(w.row(matrix, kFirst + j), x.row(t), k);
      const double got = y[(t * y_stride) + j];
      const double error = std::abs(got - d.sum);
      const double bound = Bound(d, tolerance);
      worst = std::max(worst, error / bound);
      EXPECT_LE(error, bound) << what << ": row " << t << " output " << j << " got " << got
                              << " want " << d.sum;
      if (error > bound) {
        return worst;
      }
    }
  }
  return worst;
}

decode::Status RunProduct(decode::Template t, const DeviceWeight& w, const Inputs& x,
                          const Buffer& y, std::uint64_t y_stride,
                          decode::VectorPath path = decode::VectorPath::kAuto) {
  const decode::Product p{.weight = w.weight(),
                          .first = kFirst,
                          .outputs = kOutputs,
                          .x = x.device->as<float>(),
                          .rows = x.rows,
                          .x_stride = x.stride,
                          .y = y.as<float>(),
                          .y_stride = y_stride,
                          .scratch = w.scratch_ptr(),
                          .scratch_bytes = w.scratch_bytes,
                          .vector_path = path};
  switch (t) {
    case decode::Template::kVector:
      return decode::RunVector(p, nullptr);
    case decode::Template::kMatrix:
      return decode::RunMatrix(p, decode::MatrixPath::kMma, nullptr);
    default:
      return decode::RunMatrix(p, decode::MatrixPath::kFma, nullptr);
  }
}

class DecodeGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    cudaDeviceProp prop{};
    ASSERT_EQ(cudaGetDeviceProperties(&prop, 0), cudaSuccess);
    arch_ = static_cast<std::uint32_t>((prop.major * 10) + prop.minor);
    ASSERT_TRUE(decode::CompiledFor(arch_)) << "no SASS for sm_" << arch_;
  }
  std::uint32_t arch_ = 0;
  std::mt19937 rng_{20261008};
};

TEST_F(DecodeGpuTest, VectorAndMatrixProductsOfEveryDecoder) {
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, 1, rng_));
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      if (t == decode::Template::kMatrix && !decode::DecoderHasMma(id)) continue;
      double worst = 0;
      for (const std::uint64_t rows : kRows) {
        if (t == decode::Template::kVector && rows > decode::kMaxVectorRows) {
          continue;
        }
        const std::string what =
            std::format("{}.{} rows {}", decode::TemplateName(t), decode::DecoderName(id), rows);
        SCOPED_TRACE(what);
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = kOutputs + 1;
        const Buffer y(rows * y_stride * sizeof(float));
        const auto ran = RunProduct(t, *w, x, y, y_stride);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        worst =
            std::max(worst, ExpectProduct(y.Get<float>(), y_stride, x, *w, 0,
                                          Tolerance(id, t == decode::Template::kMatrix, k), what));
      }
      std::printf("%s.%s: largest error %.3f of its bound\n",
                  std::string(decode::TemplateName(t)).c_str(),
                  std::string(decode::DecoderName(id)).c_str(), worst);
    }
  }
}

// Affine zero points (AWQ's, GPTQ's): every 4-bit zero its own, each group
// reading its own, through the vector, tile and F32 tile products.
TEST_F(DecodeGpuTest, AffineZeroPointsOfEveryGroup) {
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, 1, rng_, true, 2, 128, 128, true));
    ASSERT_TRUE(w->format.params.zero_point);
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      for (const std::uint64_t rows : kRows) {
        if (t == decode::Template::kVector && rows > decode::kMaxVectorRows) continue;
        const std::string what =
            std::format("{}.{} rows {}", decode::TemplateName(t), decode::DecoderName(id), rows);
        SCOPED_TRACE(what);
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = kOutputs + 1;
        const Buffer y(rows * y_stride * sizeof(float));
        const auto ran = RunProduct(t, *w, x, y, y_stride);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ExpectProduct(y.Get<float>(), y_stride, x, *w, 0,
                      Tolerance(id, t == decode::Template::kMatrix, k), what);
      }
    }
  }
}

// A model that computes in F16 (f16_activations, F11-2a) gets F16 tiles:
// the operand carries the flag beside the scales' element, the F32 tile
// product is unchanged, the vector product stays within its F32 bound in
// both elements, and the MMA tile product's error against
// the exact product is several times smaller than the same weight's with
// BF16 tiles (F16 keeps 3 more mantissa bits of both operands).
TEST_F(DecodeGpuTest, AffineF16ActivationsRoundTilesToF16) {
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    const std::uint64_t k = KFor(id);
    HostWeight host = MakeWeight(id, k, kN, 1, rng_, true, 2, 128, 128, true);
    const auto bf16 = Upload(host);
    host.format.params.f16_activations = true;
    const auto f16 = Upload(host);
    const auto op = decode::OperandOf(f16->weight());
    ASSERT_TRUE(op.has_value()) << op.error();
    EXPECT_EQ(op->scale_type & decode::kAffineF16Tiles, decode::kAffineF16Tiles);
    EXPECT_EQ(op->scale_type & decode::kAffineScaleElement,
              static_cast<std::uint8_t>(host.format.params.scale));
    EXPECT_NE(op->scale_type & decode::kAffineZeroPoint, 0);
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      double worst[2] = {0, 0};
      for (const std::uint64_t rows : kRows) {
        if (t == decode::Template::kVector && rows > decode::kMaxVectorRows) continue;
        const Inputs x = MakeInputs(rows, k, rng_);
        for (int half = 0; half < 2; ++half) {
          const DeviceWeight& w = half == 0 ? *bf16 : *f16;
          const std::string what =
              std::format("{}.{} {} rows {}", decode::TemplateName(t), decode::DecoderName(id),
                          half ? "f16" : "bf16", rows);
          SCOPED_TRACE(what);
          const std::uint64_t y_stride = kOutputs + 1;
          const Buffer y(rows * y_stride * sizeof(float));
          const auto ran = RunProduct(t, w, x, y, y_stride);
          ASSERT_TRUE(ran.has_value()) << ran.error();
          worst[half] = std::max(
              worst[half], ExpectProduct(y.Get<float>(), y_stride, x, w, 0,
                                         Tolerance(id, t == decode::Template::kMatrix, k), what));
        }
      }
      SCOPED_TRACE(decode::TemplateName(t));
      if (t == decode::Template::kMatrix) {
        EXPECT_LT(worst[1] * 3, worst[0]) << "bf16 " << worst[0] << ", f16 " << worst[1];
      } else if (t == decode::Template::kMatrixFma) {
        EXPECT_EQ(worst[1], worst[0]);  // the same arithmetic
      }  // kVector splits the input into F16 or BF16 parts (F11-2b): both within its bound
    }
  }
}

// The affine vector products on tensor cores (F11-2b; VectorPath::kTiles,
// as this weight is below the form's default size): every group size's
// chunk (32, 64, 128 values), biases (MLX) and zero points (AWQ, GPTQ) in
// BF16 and F16 (f16_activations) elements, K long enough to split over a
// tile's warps, rows 1 to 16, within the F32 vector bound and each row's
// outputs equal to its one-row product's, bit for bit. The default path
// at this size is the F32 kernel's, bit for bit.
TEST_F(DecodeGpuTest, AffineVectorOfEveryGroupAndSplit) {
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}, std::uint16_t{128}}) {
      for (const std::uint64_t k : {std::uint64_t{384}, std::uint64_t{4096}}) {
        for (const int form : {0, 1, 2}) {  // biases, zero points, zero points in F16
          HostWeight host = MakeWeight(id, k, kN, 1, rng_, true, 2, 128, 128, form != 0, group);
          if (form == 2) {
            host.format.params.scale = format::AffineScale::kF16;
            host.format.params.f16_activations = true;
          }
          const auto w = Upload(host);
          double worst = 0;
          for (const std::uint64_t rows : {1U, 2U, 3U, 8U, 9U, 16U}) {
            const std::string what = std::format("{} group {} K {} form {} rows {}",
                                                 decode::DecoderName(id), group, k, form, rows);
            SCOPED_TRACE(what);
            const Inputs x = MakeInputs(rows, k, rng_);
            const std::uint64_t y_stride = kOutputs + 1;
            const Buffer y(rows * y_stride * sizeof(float));
            ASSERT_TRUE(RunProduct(decode::Template::kVector, *w, x, y, y_stride,
                                   decode::VectorPath::kTiles)
                            .has_value());
            const std::vector<float> together = y.Get<float>();
            {
              const Buffer f32(rows * y_stride * sizeof(float));
              const Buffer chosen(rows * y_stride * sizeof(float));
              ASSERT_TRUE(RunProduct(decode::Template::kVector, *w, x, f32, y_stride,
                                     decode::VectorPath::kF32)
                              .has_value());
              ASSERT_TRUE(
                  RunProduct(decode::Template::kVector, *w, x, chosen, y_stride).has_value());
              const std::vector<float> a = f32.Get<float>();
              const std::vector<float> b = chosen.Get<float>();
              for (std::uint64_t t = 0; t < rows; ++t)
                for (std::uint64_t j = 0; j < kOutputs; ++j)
                  ASSERT_EQ(std::bit_cast<std::uint32_t>(a[(t * y_stride) + j]),
                            std::bit_cast<std::uint32_t>(b[(t * y_stride) + j]))
                      << "default path, row " << t << " output " << j;
            }
            worst = std::max(
                worst, ExpectProduct(together, y_stride, x, *w, 0, Tolerance(id, false, k), what));
            const std::uint64_t r = rows - 1;
            Inputs one;
            one.rows = 1;
            one.stride = x.stride;
            one.host.assign(x.row(r), x.row(r) + x.stride);
            one.device = std::make_unique<Buffer>(one.host);
            const Buffer alone(y_stride * sizeof(float));
            ASSERT_TRUE(RunProduct(decode::Template::kVector, *w, one, alone, y_stride,
                                   decode::VectorPath::kTiles)
                            .has_value());
            const std::vector<float> got = alone.Get<float>();
            for (std::uint64_t j = 0; j < kOutputs; ++j) {
              ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                        std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]))
                  << "output " << j;
            }
          }
          std::printf("vector.%s group %u K %llu form %d: largest error %.3f of its bound\n",
                      std::string(decode::DecoderName(id)).c_str(), group,
                      static_cast<unsigned long long>(k), form, worst);
        }
      }
    }
  }
}

// XM8b: 32 output rows a warp (two m-tiles sharing each input fragment, at
// five to eight rows) give exactly what 16 give at the same split-K and
// cluster (both forced to 1: each column's sum is then one warp's, over every
// chunk in order), for every group and form, and the product within its bound.
TEST_F(DecodeGpuTest, AffineWideTilesMatchTheNarrowOnes) {
  if (arch_ < 80) GTEST_SKIP() << "no tensor-core form below sm_80";
  constexpr std::uint64_t kK = 4096;
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}, std::uint16_t{128}}) {
      for (const int form : {0, 1, 2}) {  // biases, zero points, zero points in F16
        HostWeight host = MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, form != 0, group);
        if (form == 2) {
          host.format.params.scale = format::AffineScale::kF16;
          host.format.params.f16_activations = true;
        }
        const auto w = Upload(host);
        for (const std::uint64_t rows : {5U, 6U, 7U, 8U}) {
          const std::string what = std::format("{} group {} form {} rows {}",
                                               decode::DecoderName(id), group, form, rows);
          SCOPED_TRACE(what);
          const Inputs x = MakeInputs(rows, kK, rng_);
          const std::uint64_t y_stride = kOutputs + 1;
          const auto run = [&](std::uint32_t mtile, const Buffer& y) {
            decode::Product p{.weight = w->weight(),
                              .first = kFirst,
                              .outputs = kOutputs,
                              .x = x.device->as<float>(),
                              .rows = x.rows,
                              .x_stride = x.stride,
                              .y = y.as<float>(),
                              .y_stride = y_stride,
                              .scratch = w->scratch_ptr(),
                              .scratch_bytes = w->scratch_bytes,
                              .vector_path = decode::VectorPath::kTiles};
            p.vector_split = 1;
            p.vector_cluster = 1;
            p.vector_mtile = mtile;
            return decode::RunVector(p, nullptr);
          };
          const Buffer narrow(rows * y_stride * sizeof(float));
          const Buffer wide(rows * y_stride * sizeof(float));
          ASSERT_TRUE(run(16, narrow).has_value());
          ASSERT_TRUE(run(32, wide).has_value());
          const std::vector<float> a = narrow.Get<float>();
          const std::vector<float> b = wide.Get<float>();
          for (std::uint64_t t = 0; t < rows; ++t)
            for (std::uint64_t j = 0; j < kOutputs; ++j)
              ASSERT_EQ(std::bit_cast<std::uint32_t>(a[(t * y_stride) + j]),
                        std::bit_cast<std::uint32_t>(b[(t * y_stride) + j]))
                  << "row " << t << " output " << j;
          ExpectProduct(b, y_stride, x, *w, 0, Tolerance(id, false, kK), what);
        }
      }
    }
  }
}

// XM8b, D-092 row invariance: at K 28672 (where the wide tiles are the device's
// choice) under the device's own split-K and cluster, a product's rows 5-8
// give, bit for bit, what the one-row product gives each row, whether the rule
// or the knob picks 16 or 32 output rows a warp (the split and cluster follow
// the 16-row form: a small N wants a split and a cluster, a large one none).
TEST_F(DecodeGpuTest, AffineWideTilesKeepRowInvarianceAtLongK) {
  if (arch_ < 80) GTEST_SKIP() << "no tensor-core form below sm_80";
  constexpr std::uint64_t kK = 28672;
  struct Form {
    std::uint16_t group;
    bool zero_point;
  };
  for (const std::uint64_t n : {std::uint64_t{1024}, std::uint64_t{8192}}) {
    for (const Form form : {Form{128, false}, Form{64, true}}) {
      HostWeight host = MakeWeight(DecoderId::kAffineSplit, kK, n, 1, rng_, true, 2, 128, 128,
                                   form.zero_point, form.group);
      const auto w = Upload(host);
      const Inputs x = MakeInputs(8, kK, rng_);
      const std::uint64_t y_stride = n;
      const auto run = [&](std::uint64_t first_row, std::uint64_t rows, std::uint32_t mtile,
                           const Buffer& y) {
        decode::Product p{.weight = w->weight(),
                          .first = 0,
                          .outputs = n,
                          .x = x.device->as<float>() + (first_row * x.stride),
                          .rows = rows,
                          .x_stride = x.stride,
                          .y = y.as<float>(),
                          .y_stride = y_stride,
                          .scratch = w->scratch_ptr(),
                          .scratch_bytes = w->scratch_bytes,
                          .vector_path = decode::VectorPath::kTiles};
        p.vector_mtile = mtile;
        return decode::RunVector(p, nullptr);
      };
      std::vector<std::vector<float>> single;
      for (std::uint64_t t = 0; t < 8; ++t) {
        const Buffer y(y_stride * sizeof(float));
        ASSERT_TRUE(run(t, 1, 0, y).has_value());
        single.push_back(y.Get<float>());
      }
      for (const std::uint64_t rows : {5U, 6U, 7U, 8U}) {
        for (const std::uint32_t mtile : {0U, 16U, 32U}) {
          SCOPED_TRACE(std::format("N {} group {} zero point {} rows {} mtile {}", n, form.group,
                                   form.zero_point, rows, mtile));
          const Buffer y(rows * y_stride * sizeof(float));
          ASSERT_TRUE(run(0, rows, mtile, y).has_value());
          const std::vector<float> got = y.Get<float>();
          for (std::uint64_t t = 0; t < rows; ++t)
            for (std::uint64_t j = 0; j < n; ++j)
              ASSERT_EQ(std::bit_cast<std::uint32_t>(got[(t * y_stride) + j]),
                        std::bit_cast<std::uint32_t>(single[t][j]))
                  << "row " << t << " output " << j;
        }
      }
    }
  }
  const Inputs x = MakeInputs(5, 4096, rng_);  // a bad knob is refused
  HostWeight host =
      MakeWeight(DecoderId::kAffineSplit, 4096, kN, 1, rng_, true, 2, 128, 128, false, 128);
  const auto w = Upload(host);
  const Buffer y(5 * kN * sizeof(float));
  decode::Product p{.weight = w->weight(),
                    .first = 0,
                    .outputs = kN,
                    .x = x.device->as<float>(),
                    .rows = 5,
                    .x_stride = x.stride,
                    .y = y.as<float>(),
                    .y_stride = kN,
                    .scratch = w->scratch_ptr(),
                    .scratch_bytes = w->scratch_bytes,
                    .vector_path = decode::VectorPath::kTiles};
  p.vector_mtile = 24;
  EXPECT_FALSE(decode::RunVector(p, nullptr).has_value());
}

// F11-2d: the tensor-core form's input prepared once for every block (in the
// caller's AffineVectorScratch), read through the ring beside the codes or
// from global memory, gives exactly what each block preparing its own gives,
// for the plain product and the GLU (one shared input, or an act-order GLU's
// two gathered ones), every group, form and row count (split K forced to 1
// and 2; the forms forced, then the device's choice). The scratch's first bytes,
// written only by the prepared path, show that it ran at one row.
TEST_F(DecodeGpuTest, AffinePreparedInputMatchesEachBlocksOwn) {
  if (arch_ < 80) GTEST_SKIP() << "no tensor-core form below sm_80";
  constexpr std::uint64_t kK = 2048;
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}, std::uint16_t{128}}) {
      for (const int form : {0, 1, 2}) {  // biases, zero points, zero points in F16
        const auto make = [&] {
          HostWeight host = MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, form != 0, group);
          if (form == 2) {
            host.format.params.scale = format::AffineScale::kF16;
            host.format.params.f16_activations = true;
          }
          return Upload(host);
        };
        const auto gate = make();
        const auto up = make();
        const bool permuted = id == DecoderId::kAffinePermuted;
        for (const std::uint64_t rows : {1U, 2U, 3U, 4U, 8U, 16U}) {
          for (const bool glu : {false, true}) {
            const std::string what =
                std::format("{}.{} group {} form {} rows {}", glu ? "vector_glu" : "vector",
                            decode::DecoderName(id), group, form, rows);
            SCOPED_TRACE(what);
            const Inputs x = MakeInputs(rows, kK, rng_);
            const std::uint64_t y_stride = kOutputs + 3;
            // Each block's own: no scratch, or only an act-order gather's.
            const std::uint64_t gather = !permuted ? 0
                                         : glu     ? decode::PermutedGluScratch(kK, rows)
                                                   : decode::PermutedProductScratch(kK, rows);
            const std::uint64_t full = decode::AffineVectorScratch(gate->format, kK, rows, glu);
            ASSERT_GT(full, gather);
            const Buffer own_scratch(std::max<std::uint64_t>(gather, 16));
            const Buffer prepared_scratch(full);
            prepared_scratch.Fill(0xFF);
            const std::uint64_t outputs = glu ? kOutputs - 2 : kOutputs;
            const auto run = [&](const Buffer& y, const Buffer& scratch, std::uint64_t bytes,
                                 std::uint32_t input, std::uint32_t split) {
              void* const at = bytes != 0 ? scratch.as<void>() : nullptr;
              if (glu) {
                return decode::RunVectorGlu({.gate = gate->weight(),
                                             .gate_first = kFirst,
                                             .up = up->weight(),
                                             .up_first = kFirst + 2,
                                             .outputs = outputs,
                                             .glu = {.kind = ir::GluKind::kSwiGlu},
                                             .x = x.device->as<float>(),
                                             .rows = rows,
                                             .x_stride = x.stride,
                                             .y = y.as<float>(),
                                             .y_stride = y_stride,
                                             .scratch = at,
                                             .scratch_bytes = bytes,
                                             .vector_path = decode::VectorPath::kTiles,
                                             .vector_split = split,
                                             .vector_input = input},
                                            nullptr);
              }
              return decode::RunVector({.weight = gate->weight(),
                                        .first = kFirst,
                                        .outputs = outputs,
                                        .x = x.device->as<float>(),
                                        .rows = rows,
                                        .x_stride = x.stride,
                                        .y = y.as<float>(),
                                        .y_stride = y_stride,
                                        .scratch = at,
                                        .scratch_bytes = bytes,
                                        .vector_path = decode::VectorPath::kTiles,
                                        .vector_split = split,
                                        .vector_input = input},
                                       nullptr);
            };
            // Split K 1 and 2 (the split parts' boundaries in the ring and
            // in global memory; a GLU takes at most 2).
            for (const std::uint32_t split : {1U, 2U}) {
              const Buffer y_own(rows * y_stride * sizeof(float));
              const auto own = run(y_own, own_scratch, gather, 1, split);
              ASSERT_TRUE(own.has_value()) << own.error();
              const std::vector<float> a = y_own.Get<float>();
              // Prepared: the ring where it fits beside the codes (else global
              // memory), then global memory forced, then the device's choice.
              for (const std::uint32_t input : {4U, 3U, 0U}) {
                const Buffer y_prepared(rows * y_stride * sizeof(float));
                const auto prep = run(y_prepared, prepared_scratch, full, input, split);
                ASSERT_TRUE(prep.has_value()) << prep.error();
                const std::vector<float> b = y_prepared.Get<float>();
                for (std::uint64_t t = 0; t < rows; ++t)
                  for (std::uint64_t j = 0; j < outputs; ++j)
                    ASSERT_EQ(std::bit_cast<std::uint32_t>(a[(t * y_stride) + j]),
                              std::bit_cast<std::uint32_t>(b[(t * y_stride) + j]))
                        << "split " << split << ", input form " << input << ", row " << t
                        << " output " << j;
              }
            }
            if (rows == 1) {  // the prepared parts follow the gathered input
              const std::vector<std::uint32_t> head = prepared_scratch.Get<std::uint32_t>();
              const std::uint64_t at = (gather + 255U) / 256U * 256U / 4U;
              EXPECT_NE(head[at], 0xFFFFFFFFU) << "the prepared path did not run";
            }
          }
        }
      }
    }
  }
}

// F11-3: the tensor-core form with a tile group's K split over a cluster of
// 2 to 4 blocks (sm_90 on; block 0 adds the blocks' sums in order) is within
// a tight bound of the unsplit product (only the summation order differs),
// reproducible, and row-invariant under the device's own choice (a row alone
// gives the bits it gives among others); plain and GLU, with the warp split
// forced to 1 and 2, the prepared input and each block's own.
TEST_F(DecodeGpuTest, AffineClusterSplitMatchesTheUnsplitProduct) {
  if (arch_ < 90) GTEST_SKIP() << "no thread-block clusters below sm_90";
  constexpr std::uint64_t kK = 4096;
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    const auto gate = Upload(MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, true, 128));
    const auto up = Upload(MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, true, 128));
    for (const std::uint64_t rows : {1U, 4U, 16U}) {
      for (const bool glu : {false, true}) {
        SCOPED_TRACE(std::format("{} {} rows {}", glu ? "vector_glu" : "vector",
                                 decode::DecoderName(id), rows));
        const Inputs x = MakeInputs(rows, kK, rng_);
        const std::uint64_t y_stride = kOutputs + 3;
        const std::uint64_t outputs = glu ? kOutputs - 2 : kOutputs;
        const std::uint64_t bytes = decode::AffineVectorScratch(gate->format, kK, rows, glu);
        const Buffer scratch(bytes);
        const auto run = [&](const Buffer& y, std::uint32_t split, std::uint32_t cluster,
                             std::uint32_t input, std::uint64_t n_rows, std::uint64_t row0) {
          const float* xr = x.device->as<float>() + (row0 * x.stride);
          float* yr = y.as<float>() + (row0 * y_stride);
          if (glu) {
            return decode::RunVectorGlu({.gate = gate->weight(),
                                         .gate_first = kFirst,
                                         .up = up->weight(),
                                         .up_first = kFirst + 2,
                                         .outputs = outputs,
                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                         .x = xr,
                                         .rows = n_rows,
                                         .x_stride = x.stride,
                                         .y = yr,
                                         .y_stride = y_stride,
                                         .scratch = scratch.as<void>(),
                                         .scratch_bytes = bytes,
                                         .vector_path = decode::VectorPath::kTiles,
                                         .vector_split = split,
                                         .vector_cluster = cluster,
                                         .vector_input = input},
                                        nullptr);
          }
          return decode::RunVector({.weight = gate->weight(),
                                    .first = kFirst,
                                    .outputs = outputs,
                                    .x = xr,
                                    .rows = n_rows,
                                    .x_stride = x.stride,
                                    .y = yr,
                                    .y_stride = y_stride,
                                    .scratch = scratch.as<void>(),
                                    .scratch_bytes = bytes,
                                    .vector_path = decode::VectorPath::kTiles,
                                    .vector_split = split,
                                    .vector_cluster = cluster,
                                    .vector_input = input},
                                   nullptr);
        };
        const auto get = [&](std::uint32_t split, std::uint32_t cluster, std::uint32_t input) {
          const Buffer y(rows * y_stride * sizeof(float));
          const auto ok = run(y, split, cluster, input, rows, 0);
          EXPECT_TRUE(ok.has_value()) << ok.error();
          return y.Get<float>();
        };
        for (const std::uint32_t split : {1U, 2U}) {
          for (const std::uint32_t input : {1U, 4U}) {  // each block's own, prepared
            const std::vector<float> base = get(split, 1, input);
            for (const std::uint32_t cluster : {2U, 3U, 4U}) {
              const std::vector<float> got = get(split, cluster, input);
              const std::vector<float> again = get(split, cluster, input);
              // The split ran (review, F11-3): a cluster that fell back to 1
              // or to the F32 kernel would give the unsplit bits everywhere.
              std::uint64_t moved = 0;
              for (std::uint64_t t = 0; t < rows; ++t)
                for (std::uint64_t j = 0; j < outputs; ++j)
                  moved += std::bit_cast<std::uint32_t>(got[(t * y_stride) + j]) !=
                           std::bit_cast<std::uint32_t>(base[(t * y_stride) + j]);
              EXPECT_GT(moved, 0U) << "split " << split << " cluster " << cluster << " input "
                                   << input << ": the unsplit product's bits";
              for (std::uint64_t t = 0; t < rows; ++t) {
                double scale = 0.0;
                for (std::uint64_t j = 0; j < outputs; ++j)
                  scale = std::max(scale, std::abs(static_cast<double>(base[(t * y_stride) + j])));
                for (std::uint64_t j = 0; j < outputs; ++j) {
                  const std::uint64_t at = (t * y_stride) + j;
                  ASSERT_NEAR(got[at], base[at], 1e-5 * scale + 1e-30)
                      << "split " << split << " cluster " << cluster << " input " << input
                      << " row " << t << " output " << j;
                  ASSERT_EQ(std::bit_cast<std::uint32_t>(got[at]),
                            std::bit_cast<std::uint32_t>(again[at]))
                      << "not reproducible: cluster " << cluster << " row " << t;
                }
              }
            }
          }
        }
        // The device's choice: each row alone gives the bits it gives in the batch.
        const std::vector<float> together = get(0, 0, 0);
        for (std::uint64_t t = 0; t < rows; ++t) {
          const Buffer alone(rows * y_stride * sizeof(float));
          ASSERT_TRUE(run(alone, 0, 0, 0, 1, t).has_value());
          const std::vector<float> got = alone.Get<float>();
          for (std::uint64_t j = 0; j < outputs; ++j)
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got[(t * y_stride) + j]),
                      std::bit_cast<std::uint32_t>(together[(t * y_stride) + j]))
                << "row " << t << " output " << j;
        }
      }
    }
  }
}

// The affine prefill path (F11-2a): the input and each slice of weight rows
// rounded to BF16 (F16 with f16_activations), then cuBLAS in F32. Within the
// tile product's bound of the exact product, across a slice boundary (K 4096:
// 8,192 rows a slice), for split and act-order weights; refused, with y
// untouched, without a handle, with short scratch or a handle on another stream.
TEST_F(DecodeGpuTest, DequantGemmMatchesTheExactProduct) {
  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);
  struct Case {
    std::uint64_t k, n, first, outputs, rows;
  };
  for (const DecoderId id :
       {DecoderId::kAffineSplit, DecoderId::kAffinePermuted, DecoderId::kNvfp4GgmlBlocks,
        DecoderId::kNvfp4Split, DecoderId::kQ1_0Blocks, DecoderId::kPq2_0Blocks}) {
    const bool ggml = id == DecoderId::kNvfp4GgmlBlocks;    // Q35PF: BF16 only, no tensor scale
    const bool split_nvfp4 = id == DecoderId::kNvfp4Split;  // BF16 only, supports tensor scale
    // F9b-SPEED: Q1_0 / PQ2_0 have no tensor scale and f16_activations is affine-only (BF16 only).
    const bool iq1 = id == DecoderId::kQ1_0Blocks || id == DecoderId::kPq2_0Blocks;
    for (const bool f16 : {false, true}) {
      if ((ggml || split_nvfp4 || iq1) && f16) continue;
      for (const Case c :
           {Case{KFor(id), kN, kFirst, kOutputs, 17}, Case{KFor(id), kN, 0, kN, 64},
            Case{KFor(id), kN, 3, kN - 3, 200}, Case{4096, 8192 + 192, 64, 8192 + 100, 3}}) {
        const std::string what =
            std::format("{} {} k {} n {} [{}, +{}) rows {}", decode::DecoderName(id),
                        f16 ? "f16" : "bf16", c.k, c.n, c.first, c.outputs, c.rows);
        SCOPED_TRACE(what);
        HostWeight host = MakeWeight(id, c.k, c.n, 1, rng_, !ggml && !iq1, 2, 128, 128, true);
        host.format.params.f16_activations = f16;
        const auto w = Upload(host);
        if (ggml && c.rows == 17) {
          // A tensor-scaled GGML NVFP4 weight is refused (the GEMM applies none).
          const auto scaled = Upload(MakeWeight(id, c.k, c.n, 1, rng_, true));
          const Inputs xs = MakeInputs(c.rows, c.k, rng_);
          const Buffer ys(c.rows * c.n * sizeof(float));
          const std::uint64_t ns = decode::DequantGemmScratch(c.k, c.outputs, c.rows);
          const Buffer ss(ns);
          EXPECT_FALSE(decode::RunDequantGemm({.weight = scaled->weight(),
                                               .first = c.first,
                                               .outputs = c.outputs,
                                               .x = xs.device->as<float>(),
                                               .rows = c.rows,
                                               .x_stride = xs.stride,
                                               .y = ys.as<float>(),
                                               .y_stride = c.n,
                                               .scratch = ss.as<void>(),
                                               .scratch_bytes = ns},
                                              blas, nullptr)
                           .has_value());
        }
        const Inputs x = MakeInputs(c.rows, c.k, rng_);
        const std::uint64_t y_stride = c.outputs + 3;
        const std::vector<float> poison(c.rows * y_stride, std::numeric_limits<float>::quiet_NaN());
        const Buffer y(poison);
        const std::uint64_t need = decode::DequantGemmScratch(c.k, c.outputs, c.rows);
        const Buffer scratch(need);
        decode::Product p{.weight = w->weight(),
                          .first = c.first,
                          .outputs = c.outputs,
                          .x = x.device->as<float>(),
                          .rows = c.rows,
                          .x_stride = x.stride,
                          .y = y.as<float>(),
                          .y_stride = y_stride,
                          .scratch = scratch.as<void>(),
                          .scratch_bytes = need};
        EXPECT_FALSE(decode::RunDequantGemm(p, nullptr, nullptr).has_value());
        auto short_scratch = p;
        short_scratch.scratch_bytes = need - 1;
        EXPECT_FALSE(decode::RunDequantGemm(short_scratch, blas, nullptr).has_value());
        cudaStream_t other = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), cudaSuccess);
        EXPECT_FALSE(decode::RunDequantGemm(p, blas, other).has_value());
        ASSERT_EQ(cudaStreamDestroy(other), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (const float v : y.Get<float>()) ASSERT_TRUE(std::isnan(v)) << "a refusal wrote y";
        const auto ran = decode::RunDequantGemm(p, blas, nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const std::vector<float> got = y.Get<float>();
        const double tolerance =
            Tolerance((ggml || split_nvfp4) ? id : DecoderId::kAffineSplit, true, c.k);
        const std::uint64_t slice = decode::DequantGemmSlice(c.k, c.outputs);
        for (std::uint64_t t = 0; t < c.rows; ++t) {
          for (std::uint64_t j = 0; j < c.outputs; ++j) {
            // Sparse over the wide case: its edges and the slice boundary.
            if (c.outputs > 1024 && j > 8 && j + 8 < c.outputs && (j + 8 < slice || j > slice + 8))
              continue;
            const Dot d = DotOf(w->row(0, c.first + j), x.row(t), c.k);
            const double error = std::abs(got[(t * y_stride) + j] - d.sum);
            ASSERT_LE(error, Bound(d, tolerance))
                << what << ": row " << t << " output " << j << " want " << d.sum;
          }
          for (std::uint64_t j = c.outputs; j < y_stride; ++j)
            ASSERT_TRUE(std::isnan(got[(t * y_stride) + j])) << "wrote past the outputs";
        }
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

TEST_F(DecodeGpuTest, DequantGemmGgmlNvfp4SupportsBf16OutputAndHeuristicLt) {
  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kOut = 256;
  const auto w = Upload(MakeWeight(DecoderId::kNvfp4GgmlBlocks, kK, kOut, 1, rng_, false));
  for (const std::uint64_t rows : {std::uint64_t{64}, std::uint64_t{128}}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    const Inputs x = MakeInputs(rows, kK, rng_);
    const std::uint64_t need = decode::DequantGemmScratch(kK, kOut, rows, false);
    const Buffer scratch(need);
    const Buffer y_f32(rows * kOut * sizeof(float));
    const Buffer y_bf16(rows * kOut * sizeof(std::uint16_t));
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .x = x.device->as<float>(),
                                        .rows = rows,
                                        .x_stride = x.stride,
                                        .y = y_f32.as<float>(),
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need},
                                       blas, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .x = x.device->as<float>(),
                                        .rows = rows,
                                        .x_stride = x.stride,
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need,
                                        .y_bf16 = y_bf16.as<void>()},
                                       blas, nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got_f32 = y_f32.Get<float>();
    const std::vector<std::uint16_t> got_bf16 = y_bf16.Get<std::uint16_t>();
    const double tol = Tolerance(DecoderId::kNvfp4GgmlBlocks, true, kK);
    for (std::uint64_t t = 0; t < rows; ++t) {
      for (std::uint64_t j = 0; j < kOut; ++j) {
        const Dot d = DotOf(w->row(0, j), x.row(t), kK);
        const float f32_v = got_f32[(t * kOut) + j];
        EXPECT_LE(std::abs(f32_v - d.sum), Bound(d, tol));
        const std::uint32_t bits = static_cast<std::uint32_t>(got_bf16[(t * kOut) + j]) << 16U;
        float bf16_v = 0.0F;
        std::memcpy(&bf16_v, &bits, sizeof(float));
        EXPECT_LE(std::abs(bf16_v - f32_v), std::max(1e-2F, std::abs(f32_v) * 1e-2F));
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

TEST_F(DecodeGpuTest, DequantGemmPermutedSplitBf16IoAndBalancedSlice) {
  EXPECT_EQ(decode::DequantGemmSlice(28672, 8192), 1024U);
  EXPECT_EQ(decode::DequantGemmSlice(8192, 28672), 4096U);
  EXPECT_EQ(decode::DequantGemmSlice(8192, 1024), 1024U);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);
  constexpr std::uint64_t kTestRows = 1024;
  constexpr std::uint64_t kOut = 256;
  for (const std::uint64_t kK : {std::uint64_t{8192}, std::uint64_t{28672}}) {
    SCOPED_TRACE(std::format("k={} rows={} out={}", kK, kTestRows, kOut));
    HostWeight host = MakeWeight(DecoderId::kAffinePermuted, kK, kOut, 1, rng_,
                                 /*tensor_scale=*/false, /*stacked=*/1, 128, 128,
                                 /*zero_point=*/true, /*group=*/128);
    host.format.params.f16_activations = false;
    const auto w = Upload(host);

    // Build BF16-representable inputs so F32 -> BF16 conversion in the F32 path
    // is exact, making BF16-input RunDequantGemm bit-identical to F32-input.
    std::vector<float> x_f32_host(kTestRows * kK);
    std::vector<std::uint16_t> x_bf16_host(kTestRows * kK);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (std::size_t i = 0; i < x_f32_host.size(); ++i) {
      const float v = dist(rng_);
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
      const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16U);
      x_bf16_host[i] = bf;
      x_f32_host[i] = std::bit_cast<float>(static_cast<std::uint32_t>(bf) << 16U);
    }
    const Buffer x_f32(x_f32_host);
    const Buffer x_bf16(x_bf16_host);
    const Buffer y_ref_f32(kTestRows * kOut * sizeof(float));
    const Buffer y_bf16_in_f32_out(kTestRows * kOut * sizeof(float));
    const Buffer y_bf16_in_bf16_out(kTestRows * kOut * sizeof(std::uint16_t));
    const Buffer y_f32_in_bf16_out(kTestRows * kOut * sizeof(std::uint16_t));

    const std::uint64_t need =
        decode::DequantGemmScratch(kK, kOut, kTestRows, /*bf16_input=*/true, /*permuted=*/true);
    ASSERT_EQ(need, decode::DequantGemmScratch(kK, kOut, kTestRows, /*bf16_input=*/false,
                                               /*permuted=*/true));
    const Buffer scratch(need);

    // 1. Reference: F32 input -> F32 output.
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .x = x_f32.as<float>(),
                                        .rows = kTestRows,
                                        .x_stride = kK,
                                        .y = y_ref_f32.as<float>(),
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need},
                                       blas, nullptr)
                    .has_value());
    // 2. BF16 input -> F32 output (must be bit-exact with #1).
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .rows = kTestRows,
                                        .x_stride = kK,
                                        .y = y_bf16_in_f32_out.as<float>(),
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need,
                                        .x_bf16 = x_bf16.as<void>()},
                                       blas, nullptr)
                    .has_value());
    // 3. F32 input -> BF16 output.
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .x = x_f32.as<float>(),
                                        .rows = kTestRows,
                                        .x_stride = kK,
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need,
                                        .y_bf16 = y_f32_in_bf16_out.as<void>()},
                                       blas, nullptr)
                    .has_value());
    // 4. BF16 input -> BF16 output (must be bit-exact with #3).
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w->weight(),
                                        .first = 0,
                                        .outputs = kOut,
                                        .rows = kTestRows,
                                        .x_stride = kK,
                                        .y_stride = kOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = need,
                                        .x_bf16 = x_bf16.as<void>(),
                                        .y_bf16 = y_bf16_in_bf16_out.as<void>()},
                                       blas, nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_ref = y_ref_f32.Get<float>();
    const auto got_bf16_in = y_bf16_in_f32_out.Get<float>();
    const auto got_f32_bf16 = y_f32_in_bf16_out.Get<std::uint16_t>();
    const auto got_bf16_bf16 = y_bf16_in_bf16_out.Get<std::uint16_t>();
    for (std::size_t i = 0; i < got_ref.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got_bf16_in[i]),
                std::bit_cast<std::uint32_t>(got_ref[i]))
          << "BF16 input F32 output mismatch at " << i;
      ASSERT_EQ(got_bf16_bf16[i], got_f32_bf16[i]) << "BF16 input BF16 output mismatch at " << i;
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

TEST_F(DecodeGpuTest, AffineDensePipeMatchesTileAndSupportsBf16InOut) {
  if (arch_ < 80) GTEST_SKIP() << "AffineDensePipeKernel requires sm_80+";
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    for (const std::uint64_t kK : {std::uint64_t{192}, std::uint64_t{256}, std::uint64_t{640}}) {
      for (const std::uint64_t rows : {std::uint64_t{19}, std::uint64_t{137}}) {
        constexpr std::uint64_t kNTotal = 149;
        constexpr std::uint64_t kFirstRow = 7;
        constexpr std::uint64_t kOut = 135;
        SCOPED_TRACE(std::format("group={} k={} rows={}", group, kK, rows));
        // 4-bit bias-mode BF16-scale affine weight.
        const auto w = Upload(
            MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, group, 4, false));
        const Inputs x = MakeInputs(rows, kK, rng_);
        const Buffer y_tile(rows * kOut * sizeof(float));
        const Buffer y_f32(rows * kOut * sizeof(float));
        const Buffer y_bf16_in(rows * kOut * sizeof(float));
        const Buffer x_bf16(rows * kK * sizeof(std::uint16_t));
        const Buffer y_bf16_out(rows * kOut * sizeof(std::uint16_t));
        ASSERT_TRUE(decode::RunMatrix({.weight = w->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_tile.as<float>(),
                                       .y_stride = kOut},
                                      decode::MatrixPath::kMma, nullptr)
                        .has_value());
        ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                                .rows = static_cast<std::uint32_t>(rows),
                                                .x_stride = x.stride,
                                                .k = static_cast<std::uint32_t>(kK),
                                                .out = x_bf16.as<void>(),
                                                .f16 = false},
                                               nullptr)
                        .has_value());
        const auto op = decode::OperandOf(w->weight());
        ASSERT_TRUE(op.has_value()) << op.error();
        decode::Args a;
        a.w = *op;
        a.first = static_cast<std::uint32_t>(kFirstRow);
        a.outputs = static_cast<std::uint32_t>(kOut);
        a.rows = static_cast<std::uint32_t>(rows);
        a.x = x.device->as<float>();
        a.x_stride = x.stride;
        a.y = y_f32.as<float>();
        a.y_stride = kOut;
        ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
        a.x = nullptr;
        a.x_bf16 = x_bf16.as<void>();
        a.x_stride = kK;
        a.y = y_bf16_in.as<float>();
        ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
        a.y = nullptr;
        a.y_bf16 = y_bf16_out.as<void>();
        ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ref = y_tile.Get<float>();
        const auto got_f32 = y_f32.Get<float>();
        const auto got_bf16_in = y_bf16_in.Get<float>();
        const auto got_bf16_out = y_bf16_out.Get<std::uint16_t>();
        ASSERT_EQ(got_f32.size(), ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got_f32[i]), std::bit_cast<std::uint32_t>(ref[i]))
              << "F32 input mismatch at " << i;
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got_bf16_in[i]),
                    std::bit_cast<std::uint32_t>(ref[i]))
              << "BF16 input mismatch at " << i;
          const std::uint32_t bits = std::bit_cast<std::uint32_t>(ref[i]);
          const std::uint16_t want_bf16 =
              static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
          ASSERT_EQ(got_bf16_out[i], want_bf16) << "BF16 output mismatch at " << i;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, ConvertInputPermutedMatchesScalarAcrossSmallAndLargeK) {
  for (const bool f16 : {false, true}) {
    // Exercises small K (default SMEM), unaligned K (scalar SMEM path),
    // Llama-70B K=8192 (16 KiB SMEM) and K=28672 (56 KiB opt-in SMEM),
    // and K=65536 (> 99 KiB SMEM, falling back to ConvertInputKernel).
    for (const std::uint32_t k : {128U, 131U, 8192U, 28672U, 65536U}) {
      const std::uint32_t rows = (k >= 28672U) ? 4U : 7U;
      SCOPED_TRACE(std::format("f16={} k={} rows={}", f16, k, rows));
      const Inputs x = MakeInputs(rows, k, rng_);
      std::vector<std::uint32_t> order(k);
      std::iota(order.begin(), order.end(), 0U);
      std::shuffle(order.begin(), order.end(), rng_);
      // Exercise out-of-bounds order entries (must write +0.0).
      order[0] = k;
      order[k - 1U] = k + 7U;
      if (k > 19U) order[17] = k + 1U;

      // Build reference by permuting on the host and running unpermuted ConvertInput.
      std::vector<float> x_perm_host(static_cast<std::size_t>(rows) * k);
      for (std::uint32_t t = 0U; t < rows; ++t) {
        const float* xr = x.row(t);
        float* dst = x_perm_host.data() + (static_cast<std::size_t>(t) * k);
        for (std::uint32_t i = 0U; i < k; ++i) {
          dst[i] = order[i] < k ? xr[order[i]] : 0.0F;
        }
      }
      const Buffer d_x_perm(x_perm_host);
      const Buffer d_order(order);
      const std::size_t out_bytes = static_cast<std::size_t>(rows) * k * sizeof(std::uint16_t);
      const Buffer d_ref(out_bytes);
      const Buffer d_got(out_bytes);

      ASSERT_TRUE(decode::LaunchConvertInput({.x = d_x_perm.as<float>(),
                                              .rows = rows,
                                              .x_stride = k,
                                              .k = k,
                                              .order = nullptr,
                                              .out = d_ref.as<void>(),
                                              .f16 = f16},
                                             nullptr)
                      .has_value());
      ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                              .rows = rows,
                                              .x_stride = x.stride,
                                              .k = k,
                                              .order = d_order.as<std::uint32_t>(),
                                              .out = d_got.as<void>(),
                                              .f16 = f16},
                                             nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto ref = d_ref.Get<std::uint16_t>();
      const auto got = d_got.Get<std::uint16_t>();
      ASSERT_EQ(got.size(), ref.size());
      ASSERT_EQ(std::memcmp(got.data(), ref.data(), out_bytes), 0)
          << "permuted ConvertInput not bit-identical to scalar reference";
    }
  }
}

TEST_F(DecodeGpuTest, AffineDensePipeWideMTileMatchesTileAndLargeShape) {
  if (arch_ < 80) GTEST_SKIP() << "AffineDensePipeKernel requires sm_80+";
  // Exercises BM=256 (rows >= 512 and grid_m * grid_n >= 96: 3 * 36 = 108 blocks)
  // with unaligned rows/outputs tails and non-zero first row.
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 4620;
  constexpr std::uint64_t kFirstRow = 11;
  constexpr std::uint64_t kOut = 4601;
  constexpr std::uint64_t kTestRows = 519;
  const auto w =
      Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 64, 4, false));
  const Inputs x = MakeInputs(kTestRows, kK, rng_);
  const Buffer y_tile(kTestRows * kOut * sizeof(float));
  const Buffer y_f32(kTestRows * kOut * sizeof(float));
  const Buffer y_bf16_in(kTestRows * kOut * sizeof(float));
  const Buffer x_bf16(kTestRows * kK * sizeof(std::uint16_t));
  ASSERT_TRUE(decode::RunMatrix({.weight = w->weight(),
                                 .first = kFirstRow,
                                 .outputs = kOut,
                                 .x = x.device->as<float>(),
                                 .rows = kTestRows,
                                 .x_stride = x.stride,
                                 .y = y_tile.as<float>(),
                                 .y_stride = kOut},
                                decode::MatrixPath::kMma, nullptr)
                  .has_value());
  ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                          .rows = static_cast<std::uint32_t>(kTestRows),
                                          .x_stride = x.stride,
                                          .k = static_cast<std::uint32_t>(kK),
                                          .out = x_bf16.as<void>(),
                                          .f16 = false},
                                         nullptr)
                  .has_value());
  const auto op = decode::OperandOf(w->weight());
  ASSERT_TRUE(op.has_value()) << op.error();
  decode::Args a;
  a.w = *op;
  a.first = static_cast<std::uint32_t>(kFirstRow);
  a.outputs = static_cast<std::uint32_t>(kOut);
  a.rows = static_cast<std::uint32_t>(kTestRows);
  a.x = x.device->as<float>();
  a.x_stride = x.stride;
  a.y = y_f32.as<float>();
  a.y_stride = kOut;
  ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
  a.x = nullptr;
  a.x_bf16 = x_bf16.as<void>();
  a.x_stride = kK;
  a.y = y_bf16_in.as<float>();
  ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto ref = y_tile.Get<float>();
  const auto got_f32 = y_f32.Get<float>();
  const auto got_bf16_in = y_bf16_in.Get<float>();
  for (std::size_t i = 0; i < ref.size(); ++i) {
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got_f32[i]), std::bit_cast<std::uint32_t>(ref[i]))
        << "BM256 F32 input mismatch at " << i;
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got_bf16_in[i]), std::bit_cast<std::uint32_t>(ref[i]))
        << "BM256 BF16 input mismatch at " << i;
  }
}

TEST_F(DecodeGpuTest, AffineDensePipeZeroPointAndLargeMatrixMatchReference) {
  if (arch_ < 80) GTEST_SKIP() << "AffineDensePipeKernel requires sm_80+";
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{128}}) {
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kOut = 197;
    constexpr std::uint64_t kTestRows = 135;
    const auto w = Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut, 1, rng_, false, 2, 128, 128,
                                     /*zero_point=*/true, group));
    const Inputs x = MakeInputs(kTestRows, kK, rng_);
    const Buffer y_fma(kTestRows * kOut * sizeof(float));
    const Buffer y_mma(kTestRows * kOut * sizeof(float));
    const Buffer y_bf16_in(kTestRows * kOut * sizeof(float));
    const Buffer x_bf16(kTestRows * kK * sizeof(std::uint16_t));
    ASSERT_TRUE(decode::RunMatrix({.weight = w->weight(),
                                   .first = 0,
                                   .outputs = kOut,
                                   .x = x.device->as<float>(),
                                   .rows = kTestRows,
                                   .x_stride = x.stride,
                                   .y = y_fma.as<float>(),
                                   .y_stride = kOut},
                                  decode::MatrixPath::kFma, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunMatrix({.weight = w->weight(),
                                   .first = 0,
                                   .outputs = kOut,
                                   .x = x.device->as<float>(),
                                   .rows = kTestRows,
                                   .x_stride = x.stride,
                                   .y = y_mma.as<float>(),
                                   .y_stride = kOut},
                                  decode::MatrixPath::kMma, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                            .rows = static_cast<std::uint32_t>(kTestRows),
                                            .x_stride = x.stride,
                                            .k = static_cast<std::uint32_t>(kK),
                                            .out = x_bf16.as<void>(),
                                            .f16 = false},
                                           nullptr)
                    .has_value());
    const auto op = decode::OperandOf(w->weight());
    ASSERT_TRUE(op.has_value()) << op.error();
    decode::Args a;
    a.w = *op;
    a.first = 0;
    a.outputs = static_cast<std::uint32_t>(kOut);
    a.rows = static_cast<std::uint32_t>(kTestRows);
    a.x = nullptr;
    a.x_bf16 = x_bf16.as<void>();
    a.x_stride = kK;
    a.y = y_bf16_in.as<float>();
    a.y_stride = kOut;
    ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ref = y_fma.Get<float>();
    const auto got_mma = y_mma.Get<float>();
    const auto got_bf16 = y_bf16_in.Get<float>();
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got_bf16[i]), std::bit_cast<std::uint32_t>(got_mma[i]))
          << "zero-point BF16 vs F32 input mismatch (group=" << group << ") at " << i;
      max_abs = std::max(max_abs, static_cast<double>(std::fabs(got_mma[i] - ref[i])));
      max_ref = std::max(max_ref, static_cast<double>(std::fabs(ref[i])));
    }
    EXPECT_LT(max_abs, 0.02 * std::max(max_ref, 1.0)) << "group=" << group;
  }
}

TEST_F(DecodeGpuTest, AffineDensePipeGluMatchesTileSwiGlu) {
  if (arch_ < 80) GTEST_SKIP() << "AffineDensePipeKernel<kGlu> requires sm_80+";
  // Exercises BM=256 kGlu=true (rows >= 512, grid_m * grid_n >= 48) with unaligned
  // rows/outputs tails, non-zero first rows, and K=640 (steps=10, non-multiple of 8)
  // for both F32 and BF16 inputs/outputs.
  constexpr std::uint64_t kK = 640;
  constexpr std::uint64_t kNTotal = 1600;
  constexpr std::uint64_t kGateFirst = 7;
  constexpr std::uint64_t kUpFirst = 13;
  constexpr std::uint64_t kOut = 1541;
  constexpr std::uint64_t kTestRows = 519;
  const auto wg =
      Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 64, 4, false));
  const auto wu =
      Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 64, 4, false));
  const Inputs x = MakeInputs(kTestRows, kK, rng_);
  const Buffer y_gate(kTestRows * kOut * sizeof(float));
  const Buffer y_up(kTestRows * kOut * sizeof(float));
  ASSERT_TRUE(decode::RunMatrix({.weight = wg->weight(),
                                 .first = kGateFirst,
                                 .outputs = kOut,
                                 .x = x.device->as<float>(),
                                 .rows = kTestRows,
                                 .x_stride = x.stride,
                                 .y = y_gate.as<float>(),
                                 .y_stride = kOut},
                                decode::MatrixPath::kMma, nullptr)
                  .has_value());
  ASSERT_TRUE(decode::RunMatrix({.weight = wu->weight(),
                                 .first = kUpFirst,
                                 .outputs = kOut,
                                 .x = x.device->as<float>(),
                                 .rows = kTestRows,
                                 .x_stride = x.stride,
                                 .y = y_up.as<float>(),
                                 .y_stride = kOut},
                                decode::MatrixPath::kMma, nullptr)
                  .has_value());
  const Buffer x_bf16(kTestRows * kK * sizeof(std::uint16_t));
  ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                          .rows = static_cast<std::uint32_t>(kTestRows),
                                          .x_stride = x.stride,
                                          .k = static_cast<std::uint32_t>(kK),
                                          .out = x_bf16.as<void>(),
                                          .f16 = false},
                                         nullptr)
                  .has_value());
  const auto op_g = decode::OperandOf(wg->weight());
  const auto op_u = decode::OperandOf(wu->weight());
  ASSERT_TRUE(op_g.has_value()) << op_g.error();
  ASSERT_TRUE(op_u.has_value()) << op_u.error();

  const Buffer y_f32(kTestRows * kOut * sizeof(float));
  const Buffer y_bf16(kTestRows * kOut * sizeof(std::uint16_t));
  decode::Args a;
  a.w = *op_g;
  a.w2 = *op_u;
  a.first = static_cast<std::uint32_t>(kGateFirst);
  a.first2 = static_cast<std::uint32_t>(kUpFirst);
  a.outputs = static_cast<std::uint32_t>(kOut);
  a.rows = static_cast<std::uint32_t>(kTestRows);
  a.x = x.device->as<float>();
  a.x_stride = x.stride;
  a.y = y_f32.as<float>();
  a.y_stride = kOut;
  ASSERT_TRUE(decode::LaunchAffineDensePipeGlu(a, nullptr).has_value());

  a.x = nullptr;
  a.x_bf16 = x_bf16.as<void>();
  a.x_stride = kK;
  a.y = nullptr;
  a.y_bf16 = y_bf16.as<void>();
  ASSERT_TRUE(decode::LaunchAffineDensePipeGlu(a, nullptr).has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto gate = y_gate.Get<float>();
  const auto up = y_up.Get<float>();
  const auto got_f32 = y_f32.Get<float>();
  const auto got_bf16 = y_bf16.Get<std::uint16_t>();
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const float g = gate[i];
    const float want = (g / (1.0f + std::exp(-g))) * up[i];
    const float tol = 1e-5f * (1.0f + std::abs(want));
    ASSERT_NEAR(got_f32[i], want, tol) << "F32 Glu mismatch at " << i;
    const float bf16_val = std::bit_cast<float>(static_cast<std::uint32_t>(got_bf16[i]) << 16U);
    const float bf16_tol = 1e-2f * (1.0f + std::abs(want));
    ASSERT_NEAR(bf16_val, want, bf16_tol) << "BF16 Glu mismatch at " << i;
  }
}

TEST_F(DecodeGpuTest, AffineFastVectorMatchesF32ReferenceAndIsRowInvariant) {
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}, std::uint16_t{128}}) {
    constexpr std::uint64_t kK = 1024;
    constexpr std::uint64_t kNTotal = 149;
    constexpr std::uint64_t kFirstRow = 7;
    constexpr std::uint64_t kOut = 135;
    const auto wg = Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 128,
                                      128, false, group));
    const auto wu = Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 128,
                                      128, false, group));
    const Inputs x_raw = MakeInputs(4, kK, rng_);
    // Round x to BF16 (round-to-nearest-even) so comparing BF16-MMA kAutoRows
    // against kF32 tests kernel arithmetic to tight F32-accumulation tolerance
    // rather than F32-vs-BF16 dot-product cancellation noise.
    std::vector<float> x_bf16_host = x_raw.host;
    for (float& v : x_bf16_host) {
      std::uint32_t u = std::bit_cast<std::uint32_t>(v);
      const std::uint32_t lsb = (u >> 16U) & 1U;
      u = (u + 0x7FFFU + lsb) & 0xFFFF0000U;
      v = std::bit_cast<float>(u);
    }
    const Buffer x_dev(x_bf16_host);
    const std::uint64_t prep_bytes = decode::AffinePreparedBytes(kK, 4, 2);
    const Buffer prepared(prep_bytes);
    std::vector<float> row0_plain_c1;
    std::vector<float> row0_glu_c1;
    for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL}) {
      SCOPED_TRACE(std::format("group={} rows={}", group, rows));
      const Buffer y_ref(rows * kOut * sizeof(float));
      const Buffer y_fast(rows * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kFirstRow,
                                     .outputs = kOut,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = x_raw.stride,
                                     .y = y_ref.as<float>(),
                                     .y_stride = kOut,
                                     .vector_path = decode::VectorPath::kF32},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kFirstRow,
                                     .outputs = kOut,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = x_raw.stride,
                                     .y = y_fast.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = prepared.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows,
                                     .bf16_input_truncation = true},
                                    nullptr)
                      .has_value());
      const Buffer y_default(rows * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kFirstRow,
                                     .outputs = kOut,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = x_raw.stride,
                                     .y = y_default.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = prepared.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows,
                                     .bf16_input_truncation = false},
                                    nullptr)
                      .has_value());
      const Buffer yg_ref(rows * kOut * sizeof(float));
      const Buffer yg_fast(rows * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                        .gate_first = kFirstRow,
                                        .up = wu->weight(),
                                        .up_first = kFirstRow,
                                        .outputs = kOut,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = x_raw.stride,
                                        .y = yg_ref.as<float>(),
                                        .y_stride = kOut,
                                        .vector_path = decode::VectorPath::kF32},
                                       nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                        .gate_first = kFirstRow,
                                        .up = wu->weight(),
                                        .up_first = kFirstRow,
                                        .outputs = kOut,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = x_raw.stride,
                                        .y = yg_fast.as<float>(),
                                        .y_stride = kOut,
                                        .scratch = prepared.as<void>(),
                                        .scratch_bytes = prep_bytes,
                                        .vector_path = decode::VectorPath::kAutoRows,
                                        .bf16_input_truncation = true},
                                       nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto ref = y_ref.Get<float>();
      const auto fast = y_fast.Get<float>();
      const auto gref = yg_ref.Get<float>();
      const auto gfast = yg_fast.Get<float>();
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const float tol = 1.5e-3F * std::max(1.0F, std::fabs(ref[i]));
        ASSERT_NEAR(fast[i], ref[i], tol) << "plain mismatch at " << i;
        const float gtol = 2.0e-3F * std::max(1.0F, std::fabs(gref[i]));
        ASSERT_NEAR(gfast[i], gref[i], gtol) << "glu mismatch at " << i;
      }
      // Track 2AU / 2BT / W7B: group == 32 and group == 64 at rows == 1 (all sizes)
      // and rows == 2 (< 2 MiB) dispatch to direct-register AffineBf16OffsetMrVec256Kernel
      // under kAutoRows (non-row-invariant); rows == 3..4 stay on AffineVectorKernel and
      // remain bit-invariant with each other.
      const bool mr_group = (group == 64 || group == 32);
      if (mr_group && rows == 1) {
        for (std::size_t i = 0; i < ref.size(); ++i) {
          ASSERT_NEAR(fast[i], ref[i], 1e-4F * std::max(1.0F, std::fabs(ref[i])))
              << "m1 plain mismatch at " << i;
          ASSERT_NEAR(gfast[i], gref[i], 1e-4F * std::max(1.0F, std::fabs(gref[i])))
              << "m1 glu mismatch at " << i;
        }
      } else if (mr_group && rows == 2) {
        // M=2 (< 2 MiB) uses BF16-staged AffineBf16OffsetMrVec256Kernel (checked above).
      } else if ((mr_group && rows == 3) || (!mr_group && rows == 1)) {
        row0_plain_c1.assign(fast.begin(), fast.begin() + kOut);
        row0_glu_c1.assign(gfast.begin(), gfast.begin() + kOut);
      } else {
        for (std::size_t j = 0; j < kOut; ++j) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(fast[j]),
                    std::bit_cast<std::uint32_t>(row0_plain_c1[j]))
              << "plain row0 not bit-invariant at " << j;
          ASSERT_EQ(std::bit_cast<std::uint32_t>(gfast[j]),
                    std::bit_cast<std::uint32_t>(row0_glu_c1[j]))
              << "glu row0 not bit-invariant at " << j;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineVectorAddMatchesSeparateAcrossRows) {
  // Verify kAffineSplit RunVector with fused residual (+ c) across the full
  // vector row range (1..16) for both BF16 bias-mode and zero-point F16 weights,
  // out-of-place and in-place (y == c).
  constexpr std::uint64_t kCols = 1024;
  constexpr std::uint64_t kTotalOut = 149;
  constexpr std::uint64_t kStartOut = 7;
  constexpr std::uint64_t kOut = 135;
  for (const bool zero_point : {false, true}) {
    const std::uint16_t group = zero_point ? 128U : 64U;
    const auto wg = Upload(MakeWeight(DecoderId::kAffineSplit, kCols, kTotalOut, 1, rng_, false, 2,
                                      128, 128, zero_point, group));
    for (const std::uint64_t rows :
         {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{6}, std::uint64_t{8},
          std::uint64_t{12}, std::uint64_t{16}}) {
      SCOPED_TRACE(std::format("zero_point={} rows={}", zero_point, rows));
      const Inputs x = MakeInputs(rows, kCols, rng_);
      const Inputs c_in = MakeInputs(rows, kOut, rng_);
      const std::uint64_t prep_bytes = decode::AffinePreparedBytes(kCols, rows, 1);
      const Buffer prep(prep_bytes);
      const Buffer y_plain(rows * kOut * sizeof(float));
      const Buffer y_res(rows * kOut * sizeof(float));
      const Buffer y_inplace(c_in.host);

      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kStartOut,
                                     .outputs = kOut,
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_plain.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = prep.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows,
                                     .bf16_input_truncation = !zero_point},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kStartOut,
                                     .outputs = kOut,
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_res.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = prep.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows,
                                     .c = c_in.device->as<float>(),
                                     .c_stride = kOut,
                                     .bf16_input_truncation = !zero_point},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = kStartOut,
                                     .outputs = kOut,
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_inplace.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = prep.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows,
                                     .c = y_inplace.as<float>(),
                                     .c_stride = kOut,
                                     .bf16_input_truncation = !zero_point},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto plain = y_plain.Get<float>();
      const auto res = y_res.Get<float>();
      const auto inpl = y_inplace.Get<float>();
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t j = 0; j < kOut; ++j) {
          const std::size_t idx = static_cast<std::size_t>((r * kOut) + j);
          const float want = plain[idx] + c_in.host[idx];
          const float tol = 1e-4F * std::max(1.0F, std::fabs(want));
          ASSERT_NEAR(res[idx], want, tol) << "row=" << r << " col=" << j;
          ASSERT_EQ(std::bit_cast<std::uint32_t>(inpl[idx]), std::bit_cast<std::uint32_t>(res[idx]))
              << "in-place residual not bit-exact at row=" << r << " col=" << j;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, VectorRelu2MatchesSeparateBitExact) {
  // Verify fused Relu2 epilogue across StagedAtomsKernel, VectorKernel, and
  // VectorOutsKernel for NVFP4 (atoms + split) and MXFP8 (atoms) at rows 1, 2, 4.
  constexpr std::uint64_t kCols = 512;
  constexpr std::uint64_t kOut = 256;
  for (const DecoderId id :
       {DecoderId::kNvfp4Atoms, DecoderId::kNvfp4Split, DecoderId::kMxfp8Atoms}) {
    const auto wg = Upload(MakeWeight(id, kCols, kOut, 1, rng_));
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
      SCOPED_TRACE(std::format("decoder={} rows={}", decode::DecoderName(id), rows));
      const Inputs x = MakeInputs(rows, kCols, rng_);
      const Buffer y_plain(rows * kOut * sizeof(float));
      const Buffer y_relu2(rows * kOut * sizeof(float));

      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = 0,
                                     .outputs = kOut,
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_plain.as<float>(),
                                     .y_stride = kOut},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = 0,
                                     .outputs = kOut,
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_relu2.as<float>(),
                                     .y_stride = kOut,
                                     .relu2 = true},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto plain = y_plain.Get<float>();
      const auto got = y_relu2.Get<float>();
      for (std::size_t i = 0; i < plain.size(); ++i) {
        const float r = plain[i] > 0.0F ? plain[i] : 0.0F;
        const float want = r * r;
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(want))
            << "mismatch at i=" << i;
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetM1MatchesF32AndAffineVector) {
  // Track 2AU (Rank 7): direct-register M=1 AffineBf16OffsetM1Kernel &
  // AffineBf16OffsetM1MultiKernel covering kPlain, kGlu, kResidual (out-of-place
  // and in-place y == c), N tails, K multiples of 64/128, and qwen3.8-27b-mlx
  // shapes (5120x17408, 17408x5120, 6144x5120, 5120x6144).
  struct Shape {
    std::uint64_t k;
    std::uint64_t n_total;
    std::uint64_t first;
    std::uint64_t out;
    bool test_glu;
    bool test_tiles;
  };
  const Shape shapes[] = {
      {.k = 64, .n_total = 17, .first = 1, .out = 15, .test_glu = true, .test_tiles = false},
      {.k = 128, .n_total = 49, .first = 1, .out = 48, .test_glu = true, .test_tiles = true},
      {.k = 192, .n_total = 19, .first = 2, .out = 17, .test_glu = true, .test_tiles = false},
      {.k = 512, .n_total = 5, .first = 1, .out = 3, .test_glu = true, .test_tiles = true},
      {.k = 512, .n_total = 3, .first = 1, .out = 1, .test_glu = true, .test_tiles = true},
      {.k = 2560, .n_total = 149, .first = 7, .out = 135, .test_glu = true, .test_tiles = true},
      // Real qwen3.8-27b-mlx shapes:
      {.k = 5120, .n_total = 17408, .first = 0, .out = 17408, .test_glu = true, .test_tiles = true},
      {.k = 17408, .n_total = 5120, .first = 0, .out = 5120, .test_glu = false, .test_tiles = true},
      {.k = 6144, .n_total = 5120, .first = 0, .out = 5120, .test_glu = false, .test_tiles = true},
      {.k = 5120, .n_total = 6144, .first = 0, .out = 6144, .test_glu = false, .test_tiles = true},
  };
  for (const Shape& s : shapes) {
    SCOPED_TRACE(std::format("K={} N={} first={}", s.k, s.out, s.first));
    const auto wg = Upload(MakeWeight(DecoderId::kAffineSplit, s.k, s.n_total, 1, rng_, false, 2,
                                      128, 128, false, 64));
    const Inputs x = MakeInputs(1, s.k, rng_);
    const Inputs c_in = MakeInputs(1, s.out, rng_);
    const Buffer y_f32(s.out * sizeof(float));
    const Buffer y_m1(s.out * sizeof(float));
    const Buffer y_res(s.out * sizeof(float));
    const Buffer y_inplace(c_in.host);

    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = s.first,
                                   .outputs = s.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_f32.as<float>(),
                                   .y_stride = s.out,
                                   .vector_path = decode::VectorPath::kF32},
                                  nullptr)
                    .has_value());
    // Zero prepared scratch: confirms AffineBf16OffsetM1Kernel runs without AffinePrepareKernel.
    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = s.first,
                                   .outputs = s.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_m1.as<float>(),
                                   .y_stride = s.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = s.first,
                                   .outputs = s.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_res.as<float>(),
                                   .y_stride = s.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .c = c_in.device->as<float>(),
                                   .c_stride = s.out,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = s.first,
                                   .outputs = s.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_inplace.as<float>(),
                                   .y_stride = s.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .c = y_inplace.as<float>(),
                                   .c_stride = s.out,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ref = y_f32.Get<float>();
    const auto m1 = y_m1.Get<float>();
    const auto res = y_res.Get<float>();
    const auto inpl = y_inplace.Get<float>();
    const float k_scale = std::sqrt(std::max(1.0F, static_cast<float>(s.k) / 1024.0F));
    for (std::uint64_t j = 0; j < s.out; ++j) {
      const float tol = 1e-4F * k_scale * std::max(1.0F, std::fabs(ref[j]));
      ASSERT_NEAR(m1[j], ref[j], tol) << "plain mismatch at " << j;
      const float want_res = ref[j] + c_in.host[j];
      const float rtol = 1e-4F * k_scale * std::max(1.0F, std::fabs(want_res));
      ASSERT_NEAR(res[j], want_res, rtol) << "residual mismatch at " << j;
      ASSERT_EQ(std::bit_cast<std::uint32_t>(inpl[j]), std::bit_cast<std::uint32_t>(res[j]))
          << "in-place residual not bit-exact at " << j;
    }

    if (s.test_tiles) {
      const std::uint64_t prep_bytes = decode::AffinePreparedBytes(s.k, 1, 1);
      const Buffer prep(prep_bytes);
      const Buffer y_tiles(s.out * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .first = s.first,
                                     .outputs = s.out,
                                     .x = x.device->as<float>(),
                                     .rows = 1,
                                     .x_stride = x.stride,
                                     .y = y_tiles.as<float>(),
                                     .y_stride = s.out,
                                     .scratch = prep.as<void>(),
                                     .scratch_bytes = prep_bytes,
                                     .vector_path = decode::VectorPath::kTiles},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto tiles = y_tiles.Get<float>();
      for (std::uint64_t j = 0; j < s.out; ++j) {
        const float tol = 2e-4F * k_scale * std::max(1.0F, std::fabs(tiles[j]));
        ASSERT_NEAR(m1[j], tiles[j], tol) << "vs kTiles mismatch at " << j;
      }
    }

    if (s.test_glu) {
      const auto wu = Upload(MakeWeight(DecoderId::kAffineSplit, s.k, s.n_total, 1, rng_, false, 2,
                                        128, 128, false, 64));
      for (const ir::GluKind kind : {ir::GluKind::kSwiGlu, ir::GluKind::kGeGluTanh}) {
        const Buffer yg_ref(s.out * sizeof(float));
        const Buffer yg_m1(s.out * sizeof(float));
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .gate_first = s.first,
                                          .up = wu->weight(),
                                          .up_first = s.first,
                                          .outputs = s.out,
                                          .glu = {.kind = kind},
                                          .x = x.device->as<float>(),
                                          .rows = 1,
                                          .x_stride = x.stride,
                                          .y = yg_ref.as<float>(),
                                          .y_stride = s.out,
                                          .vector_path = decode::VectorPath::kF32},
                                         nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .gate_first = s.first,
                                          .up = wu->weight(),
                                          .up_first = s.first,
                                          .outputs = s.out,
                                          .glu = {.kind = kind},
                                          .x = x.device->as<float>(),
                                          .rows = 1,
                                          .x_stride = x.stride,
                                          .y = yg_m1.as<float>(),
                                          .y_stride = s.out,
                                          .vector_path = decode::VectorPath::kAutoRows,
                                          .bf16_input_truncation = true},
                                         nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gref = yg_ref.Get<float>();
        const auto gm1 = yg_m1.Get<float>();
        for (std::uint64_t j = 0; j < s.out; ++j) {
          const float tol = 3e-3F * k_scale * std::max(1.0F, std::fabs(gref[j]));
          ASSERT_NEAR(gm1[j], gref[j], tol) << "glu mismatch at " << j;
        }
      }
    }
  }
}

// This is a distinct approximate arithmetic contract. It does not reuse or
// relax the exact F32 decoder bounds above.
TEST_F(DecodeGpuTest, I16WorkspaceCaptureGuardsAndIndependentPrecision) {
  for (const std::uint64_t k : {32ULL, 160ULL, 2816ULL}) {
    const auto w = Upload(MakeWeight(DecoderId::kQ8_0Blocks, k, 17, 1, rng_));
    for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL, 8ULL, 9ULL, 10ULL,
                                     11ULL, 12ULL, 13ULL, 14ULL, 15ULL, 16ULL}) {
      SCOPED_TRACE(std::format("K{} rows{}", k, rows));
      const auto x = MakeInputs(rows, k, rng_);
      const std::uint64_t pitch = 12, outputs = 11;
      const std::vector<float> poison(static_cast<std::size_t>(rows * pitch + 2),
                                      std::numeric_limits<float>::quiet_NaN());
      const Buffer y(poison);
      decode::Product p{.weight = w->weight(),
                        .first = 3,
                        .outputs = outputs,
                        .x = x.device->as<float>(),
                        .rows = rows,
                        .x_stride = x.stride,
                        .y = y.as<float>() + 1,
                        .y_stride = pitch};
      const auto bytes = decode::i16::WorkspaceBytes(p);
      ASSERT_TRUE(bytes) << bytes.error();
      EXPECT_EQ(*bytes, 72U * (k / 32) * rows);
      const Buffer scratch(static_cast<std::size_t>(*bytes + 16));
      scratch.Fill(0xa5);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // completed setup before capture
      auto* workspace = scratch.as<std::byte>() + 8;
      cudaGraph_t graph = nullptr;
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
      for (const auto bad : {0U, 1U, 2U, 3U, 4U}) {
        ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
        auto q = p;
        if (bad == 3) q.y = const_cast<float*>(q.x);
        if (bad == 4) q.y = static_cast<float*>(const_cast<void*>(q.weight.parts[0].address));
        const auto result = decode::i16::Run(q,
                                             workspace + (bad == 1   ? 1
                                                          : bad == 2 ? 4
                                                                     : 0),
                                             bad == 0 ? *bytes - 1 : *bytes, stream);
        EXPECT_FALSE(result);
        ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
        std::size_t nodes = 0;
        ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
        EXPECT_EQ(nodes, 0U);
        ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      }
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
      const auto status = decode::i16::Run(p, workspace, *bytes, stream);
      ASSERT_TRUE(status) << status.error();
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      std::size_t nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
      EXPECT_EQ(nodes, 2U);
      cudaGraphExec_t executable = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(executable, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const auto actual = y.Get<float>();
      const auto storage = scratch.Get<std::byte>();
      for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(storage[i], std::byte{0xa5});
        EXPECT_EQ(storage[storage.size() - 1 - i], std::byte{0xa5});
      }
      EXPECT_TRUE(std::isnan(actual.front()));
      EXPECT_TRUE(std::isnan(actual.back()));
      for (std::uint64_t t = 0; t < rows; ++t) {
        std::vector<double> reconstructed(static_cast<std::size_t>(k));
        for (std::uint64_t b = 0; b < k / 32; ++b) {
          decode::i16::I16Block block{};
          std::memcpy(&block, storage.data() + 8 + (t * (k / 32) + b) * sizeof(block),
                      sizeof(block));
          ASSERT_NE(block.d, -1.F);  // normal random fixture must not escape through fallback
          EXPECT_EQ(block.padding, 0U);
          float amax = 0;
          for (std::uint64_t j = 0; j < 32; ++j)
            amax = std::max(amax, std::abs(x.row(t)[b * 32 + j]));
          for (std::uint64_t j = 0; j < 32; ++j) {
            const auto high = static_cast<std::int8_t>(
                (static_cast<std::uint32_t>(block.hi[j / 4]) >> ((j % 4) * 8)) & 255U);
            const auto low = static_cast<std::int8_t>(
                (static_cast<std::uint32_t>(block.lo[j / 4]) >> ((j % 4) * 8)) & 255U);
            EXPECT_NE(high, -128);
            const int q = 256 * static_cast<int>(high) + static_cast<int>(low);
            EXPECT_LE(std::abs(q), 32512);
            const double xr = static_cast<double>(block.d) * q;
            reconstructed[b * 32 + j] = xr;
            EXPECT_LE(std::abs(xr - x.row(t)[b * 32 + j]),
                      static_cast<double>(amax) / (2 * 32512) + 16 * 0x1p-23 * amax);
          }
        }
        for (std::uint64_t n = 0; n < outputs; ++n) {
          double exact = 0, error = 0, magnitude = 0, weights = 0;
          for (std::uint64_t j = 0; j < k; ++j) {
            const double weight = w->row(0, 3 + n)[j];
            exact += weight * x.row(t)[j];
            error += std::abs(weight * (reconstructed[j] - x.row(t)[j]));
            magnitude += std::abs(weight * reconstructed[j]);
            weights += std::abs(weight);
          }
          const double bound =
              error + static_cast<double>(k + 16) * 0x1p-24 * magnitude + 0x1p-24 * weights;
          ASSERT_TRUE(std::isfinite(actual[1 + t * pitch + n]));
          EXPECT_LE(std::abs(actual[1 + t * pitch + n] - exact), bound);
        }
        EXPECT_TRUE(std::isnan(actual[1 + t * pitch + outputs]));
      }
      // Explicit graph activation has the same payload and dot body as the
      // original paid two-launch call, but each selected operation owns one.
      const Buffer separate(static_cast<std::size_t>(*bytes + 16));
      separate.Fill(0xa5);
      const Buffer split_y(poison);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto split = p;
      split.y = split_y.as<float>() + 1;
      auto* payload = separate.as<std::byte>() + 8;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), cudaSuccess);
      const auto prepared = decode::i16::RunPrepare(
          {.x = p.x, .k = k, .rows = rows, .stride = p.x_stride}, payload, *bytes, stream);
      ASSERT_TRUE(prepared) << prepared.error();
      const auto product = decode::i16::RunPrepared(split, payload, *bytes, stream);
      ASSERT_TRUE(product) << product.error();
      cudaGraph_t split_graph = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(stream, &split_graph), cudaSuccess);
      std::size_t split_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(split_graph, nullptr, &split_nodes), cudaSuccess);
      EXPECT_EQ(split_nodes, 2U);
      cudaGraphExec_t split_exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&split_exec, split_graph, nullptr, nullptr, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(split_exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const auto split_actual = split_y.Get<float>();
      ASSERT_EQ(split_actual.size(), actual.size());
      EXPECT_EQ(std::memcmp(split_actual.data(), actual.data(), actual.size() * sizeof(float)), 0);
      EXPECT_EQ(separate.Get<std::byte>(), storage);
      // Fused prepared I16 GLU over the same prepared payload matches
      // silu(gate) * up from two separate RunPrepared calls, including
      // distinct gate_first != up_first row offsets.
      if (rows <= 4 && p.outputs >= 2) {
        const Buffer glu_y(poison);
        decode::GluProduct gp{};
        gp.gate = p.weight;
        gp.up = p.weight;
        gp.gate_first = p.first;
        gp.up_first = p.first + 1;
        gp.outputs = p.outputs - 1;
        gp.glu = {.kind = ir::GluKind::kSwiGlu};
        gp.x = p.x;
        gp.rows = p.rows;
        gp.x_stride = p.x_stride;
        gp.y = glu_y.as<float>() + 1;
        gp.y_stride = p.y_stride;
        const auto glu_st = decode::i16::RunPreparedGlu(gp, payload, *bytes, stream);
        ASSERT_TRUE(glu_st) << glu_st.error();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto glu_actual = glu_y.Get<float>();
        ASSERT_EQ(glu_actual.size(), split_actual.size());
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t o = 0; o < gp.outputs; ++o) {
            const std::size_t idx = static_cast<std::size_t>(1 + r * p.y_stride + o);
            const float g_val = split_actual[idx];
            const float u_val = split_actual[idx + 1];
            const float want = (g_val / (1.0f + std::exp(-g_val))) * u_val;
            EXPECT_NEAR(glu_actual[idx], want, 1e-5f * std::max(1.0f, std::fabs(want)));
          }
        }
      }
      // Each row independently pays a valid one-row workspace and keeps the
      // original input/output pitches. Both APIs must reproduce the batch's
      // exact activation planes and output bits, including untouched guards.
      const auto row_bytes = *bytes / rows;
      for (std::uint64_t t = 0; t < rows; ++t) {
        SCOPED_TRACE(std::format("independent row{}", t));
        const Buffer one_y(poison), one_split_y(poison);
        const Buffer one_scratch(static_cast<std::size_t>(row_bytes + 16));
        const Buffer one_split_scratch(static_cast<std::size_t>(row_bytes + 16));
        one_scratch.Fill(0xa5);
        one_split_scratch.Fill(0xa5);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto one = p;
        one.x = p.x + t * p.x_stride;
        one.rows = 1;
        one.y = one_y.as<float>() + 1 + t * pitch;
        const auto one_bytes = decode::i16::WorkspaceBytes(one);
        ASSERT_TRUE(one_bytes) << one_bytes.error();
        ASSERT_EQ(*one_bytes, row_bytes);
        auto* one_payload = one_scratch.as<std::byte>() + 8;
        const auto one_status = decode::i16::Run(one, one_payload, row_bytes, stream);
        ASSERT_TRUE(one_status) << one_status.error();
        auto single_split = one;
        single_split.y = one_split_y.as<float>() + 1 + t * pitch;
        auto* single_payload = one_split_scratch.as<std::byte>() + 8;
        const auto single_prepare =
            decode::i16::RunPrepare({.x = one.x, .k = k, .rows = 1, .stride = one.x_stride},
                                    single_payload, row_bytes, stream);
        ASSERT_TRUE(single_prepare) << single_prepare.error();
        const auto single_product =
            decode::i16::RunPrepared(single_split, single_payload, row_bytes, stream);
        ASSERT_TRUE(single_product) << single_product.error();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        auto expected = poison;
        std::memcpy(expected.data() + 1 + t * pitch, actual.data() + 1 + t * pitch,
                    static_cast<std::size_t>(outputs * sizeof(float)));
        const auto one_actual = one_y.Get<float>();
        const auto single_actual = one_split_y.Get<float>();
        EXPECT_EQ(std::memcmp(one_actual.data(), expected.data(), expected.size() * sizeof(float)),
                  0);
        EXPECT_EQ(
            std::memcmp(single_actual.data(), expected.data(), expected.size() * sizeof(float)), 0);
        const auto one_storage = one_scratch.Get<std::byte>();
        EXPECT_EQ(one_split_scratch.Get<std::byte>(), one_storage);
        EXPECT_EQ(std::memcmp(one_storage.data() + 8, storage.data() + 8 + t * row_bytes,
                              static_cast<std::size_t>(row_bytes)),
                  0);
        for (std::size_t i = 0; i < 8; ++i) {
          EXPECT_EQ(one_storage[i], std::byte{0xa5});
          EXPECT_EQ(one_storage[one_storage.size() - 1 - i], std::byte{0xa5});
        }
      }
      ASSERT_EQ(cudaGraphExecDestroy(split_exec), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(split_graph), cudaSuccess);
      ASSERT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
      ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
      ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

TEST_F(DecodeGpuTest, I16SeparatePreparationRetainsRawFallbackBlocks) {
  constexpr std::uint64_t k = 160, rows = 2, outputs = 11;
  const auto w = Upload(MakeWeight(DecoderId::kQ8_0Blocks, k, 17, 1, rng_));
  std::vector<float> host(static_cast<std::size_t>(k * rows), 0.F);
  for (std::uint64_t row = 0; row < rows; ++row) {
    host[row * k] = 127.F;          // normal, exact scale
    host[row * k + 32] = 0x1p110F;  // outside admitted scale range
    host[row * k + 64] = std::numeric_limits<float>::denorm_min();
    if (row == 0) host[row * k + 96] = std::numeric_limits<float>::quiet_NaN();
  }
  const Buffer x(host);
  const std::vector<float> sentinel(static_cast<std::size_t>(rows * outputs + 2), 123.F);
  const Buffer y(sentinel), split_y(sentinel);
  decode::Product product{.weight = w->weight(),
                          .first = 3,
                          .outputs = outputs,
                          .x = x.as<float>(),
                          .rows = rows,
                          .x_stride = k,
                          .y = y.as<float>() + 1,
                          .y_stride = outputs};
  const auto bytes = Checked(decode::i16::WorkspaceBytes(product));
  const Buffer original(static_cast<std::size_t>(bytes + 16));
  const Buffer separate(static_cast<std::size_t>(bytes + 16));
  original.Fill(0xa5);
  separate.Fill(0xa5);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_TRUE(decode::i16::Run(product, original.as<std::byte>() + 8, bytes, stream));
  ASSERT_TRUE(decode::i16::RunPrepare({.x = product.x, .k = k, .rows = rows, .stride = k},
                                      separate.as<std::byte>() + 8, bytes, stream));
  product.y = split_y.as<float>() + 1;
  ASSERT_TRUE(decode::i16::RunPrepared(product, separate.as<std::byte>() + 8, bytes, stream));
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  const auto a = y.Get<float>(), b = split_y.Get<float>();
  EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
  EXPECT_EQ(a.front(), 123.F);
  EXPECT_EQ(a.back(), 123.F);
  for (std::uint64_t i = 0; i < outputs; ++i) {
    EXPECT_TRUE(std::isnan(a[1 + i]));
    EXPECT_TRUE(std::isfinite(a[1 + outputs + i]));
  }
  const auto storage = separate.Get<std::byte>();
  EXPECT_EQ(storage, original.Get<std::byte>());
  for (std::uint64_t row = 0; row < rows; ++row)
    for (std::uint64_t block = 0; block < k / 32; ++block) {
      decode::i16::I16Block actual{};
      std::memcpy(&actual, storage.data() + 8 + (row * (k / 32) + block) * sizeof(actual),
                  sizeof(actual));
      EXPECT_EQ(actual.d == -1.F, block == 1 || block == 2 || (block == 3 && row == 0));
      EXPECT_EQ(actual.padding, 0U);
    }
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// Every I16 schedule (MultiDot's passes and outputs a block, PackedDot's
// short rows) and the default return Dot<1>'s bits, one row at a time, with
// raw-F32 fallback blocks and outputs that fill no schedule's last block.
TEST_F(DecodeGpuTest, I16SchedulesReturnDotOneBits) {
  constexpr std::uint64_t outputs = 37, first = 2;
  std::normal_distribution<float> normal(0.F, 1.F);
  for (const std::uint64_t k : {32ULL, 160ULL, 320ULL, 1024ULL, 2880ULL}) {
    const auto w = Upload(MakeWeight(DecoderId::kQ8_0Blocks, k, first + outputs + 1, 1, rng_));
    for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 7ULL, 8ULL, 9ULL, 16ULL}) {
      SCOPED_TRACE(std::format("K{} rows{}", k, rows));
      std::vector<float> host(static_cast<std::size_t>(rows * k));
      for (float& v : host) v = normal(rng_);
      for (std::uint64_t row = 0; row < rows; ++row)
        for (std::uint64_t block = row % 3; block < k / 32; block += 4)
          host[row * k + block * 32 + (block + row) % 32] = 0x1p100F;  // raw-F32 fallback
      const Buffer x(host);
      const std::vector<float> poison(static_cast<std::size_t>(rows * outputs),
                                      std::numeric_limits<float>::quiet_NaN());
      const Buffer y(poison);
      const decode::Product product{.weight = w->weight(),
                                    .first = first,
                                    .outputs = outputs,
                                    .x = x.as<float>(),
                                    .rows = rows,
                                    .x_stride = k,
                                    .y = y.as<float>(),
                                    .y_stride = outputs};
      const auto bytes = Checked(decode::i16::WorkspaceBytes(product));
      const Buffer payload(static_cast<std::size_t>(bytes));
      // A cudaMemcpy from pageable memory may return before its DMA lands, and
      // the non-blocking stream below does not wait for the legacy stream.
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
      ASSERT_TRUE(decode::i16::RunPrepare({.x = product.x, .k = k, .rows = rows, .stride = k},
                                          payload.as<std::byte>(), bytes, stream));
      const std::uint64_t row_bytes = bytes / rows;
      for (std::uint64_t row = 0; row < rows; ++row) {
        auto one = product;
        one.x += row * k;
        one.rows = 1;
        one.y += row * outputs;
        ASSERT_TRUE(decode::i16::RunPrepared(one, payload.as<std::byte>() + row * row_bytes,
                                             row_bytes, stream, {1, 1, false}));
      }
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      const std::vector<float> reference = y.Get<float>();
      for (const float v : reference) ASSERT_TRUE(std::isfinite(v));
      std::vector<decode::i16::Schedule> schedules = {{}};
      for (const unsigned pass : {1U, 2U, 4U, 8U, 16U}) {
        for (const unsigned outs : {1U, 2U, 4U})
          if (outs < 4 || pass < 16) schedules.push_back({pass, outs, false});
        if (k <= 1024 && pass <= 4) schedules.push_back({pass, 0, true});
      }
      for (const auto schedule : schedules) {
        SCOPED_TRACE(std::format("p{} o{} packed {}", schedule.rows_per_pass,
                                 schedule.outputs_per_block, schedule.packed));
        const Buffer out(poison);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);  // the poison has landed (above)
        auto run = product;
        run.y = out.as<float>();
        ASSERT_TRUE(
            decode::i16::RunPrepared(run, payload.as<std::byte>(), bytes, stream, schedule));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const auto got = out.Get<float>();
        EXPECT_EQ(std::memcmp(got.data(), reference.data(), got.size() * sizeof(float)), 0);
      }
      ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }
}

// An input row's outputs do not depend on the other rows (D-092).
TEST_F(DecodeGpuTest, ProductsAreRowInvariant) {
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, 1, rng_));
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      if (t == decode::Template::kMatrix && !decode::DecoderHasMma(id)) continue;
      const std::uint64_t rows = t == decode::Template::kVector ? 16 : 64;
      SCOPED_TRACE(std::format("{}.{}", decode::TemplateName(t), decode::DecoderName(id)));
      const Inputs x = MakeInputs(rows, k, rng_);
      const std::uint64_t y_stride = kOutputs;
      const Buffer all(rows * y_stride * sizeof(float));
      ASSERT_TRUE(RunProduct(t, *w, x, all, y_stride).has_value());
      const std::vector<float> together = all.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{5}, rows - 1}) {
        Inputs one;
        one.rows = 1;
        one.stride = x.stride;
        one.host.assign(x.row(r), x.row(r) + x.stride);
        one.device = std::make_unique<Buffer>(one.host);
        const Buffer alone(y_stride * sizeof(float));
        ASSERT_TRUE(RunProduct(t, *w, one, alone, y_stride).has_value());
        const std::vector<float> got = alone.Get<float>();
        for (std::uint64_t j = 0; j < kOutputs; ++j) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                    std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]))
              << "row " << r << " output " << j;
        }
      }
    }
  }
}

// Q35-C4: wide vector products (enough outputs, 163 blocks at four output
// rows a warp, that two or four input rows take templates.cuh's
// VectorOutsKernel where the decoder's measured form does, on the GB10; other
// devices and three rows keep VectorKernel), at K below and past the
// pipelined form's, give each input row the bits of its own one-row product,
// for outputs that end inside a warp's rows at the weight's last row, and
// write nothing past their outputs. F7f: one row too (the scale atoms'
// grouped lane mapping may take several output rows a warp at one), and a
// second run gives the same bits (reproducible at a fixed composition).
TEST_F(DecodeGpuTest, WideVectorProductsKeepTheOneRowBits) {
  constexpr std::uint64_t kWideN = 5200;
  constexpr std::uint64_t kWideOutputs = kWideN - 9;  // 5191: no whole warp group of 2 or 4
  // The product ends at the weight's last row, so the ragged warp's clamped
  // rows are the only thing between it and a read past the weight.
  constexpr std::uint64_t kWideFirst = kWideN - kWideOutputs;
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    for (const std::uint64_t k : {KFor(id), 8192 + KFor(id)}) {  // both sides of kPipelinedVectorK
      const auto w = Upload(MakeWeight(id, k, kWideN, 1, rng_));
      SCOPED_TRACE(std::format("{} K {}", decode::DecoderName(id), k));
      const auto run = [&](const Inputs& x, const Buffer& y, std::uint64_t y_stride) {
        const decode::Product p{.weight = w->weight(),
                                .first = kWideFirst,
                                .outputs = kWideOutputs,
                                .x = x.device->as<float>(),
                                .rows = x.rows,
                                .x_stride = x.stride,
                                .y = y.as<float>(),
                                .y_stride = y_stride,
                                .scratch = w->scratch_ptr(),
                                .scratch_bytes = w->scratch_bytes,
                                .vector_path = decode::VectorPath::kAuto};
        return decode::RunVector(p, nullptr);
      };
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                       std::uint64_t{4}, std::uint64_t{8}}) {
        SCOPED_TRACE(std::format("rows {}", rows));
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = kWideOutputs + 5;
        constexpr float kSentinel = -12345.0F;
        const Buffer all(std::vector<float>(rows * y_stride, kSentinel));
        ASSERT_TRUE(run(x, all, y_stride).has_value());
        const std::vector<float> together = all.Get<float>();
        const Buffer repeat(std::vector<float>(rows * y_stride, kSentinel));
        ASSERT_TRUE(run(x, repeat, y_stride).has_value());
        const std::vector<float> again = repeat.Get<float>();
        for (std::uint64_t i = 0; i < together.size(); ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(again[i]),
                    std::bit_cast<std::uint32_t>(together[i]))
              << "rerun at " << i;
        }
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t j = kWideOutputs; j < y_stride; ++j) {
            ASSERT_EQ(together[(r * y_stride) + j], kSentinel) << "row " << r << " past " << j;
          }
          Inputs one;
          one.rows = 1;
          one.stride = x.stride;
          one.host.assign(x.row(r), x.row(r) + x.stride);
          one.device = std::make_unique<Buffer>(one.host);
          const Buffer alone(y_stride * sizeof(float));
          ASSERT_TRUE(run(one, alone, y_stride).has_value());
          const std::vector<float> got = alone.Get<float>();
          for (std::uint64_t j = 0; j < kWideOutputs; ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                      std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]))
                << "row " << r << " output " << j;
          }
          // And the one-row product against the F64 reference, on a sample.
          for (std::uint64_t j = 0; j < kWideOutputs; j += 97) {
            const Dot d = DotOf(w->row(0, kWideFirst + j), x.row(r), k);
            ASSERT_LE(std::abs(got[j] - d.sum), Bound(d, Tolerance(id, false, k)))
                << "row " << r << " output " << j;
          }
        }
      }
    }
  }
  // Per-tensor FP8 (block_rows == N, block_cols == K) and 128 x 128 blocks
  // must also stay bit-exact across M=1,2,3,4,8: VectorKernel vs
  // VectorOutsKernel on sm_120+, and on sm_80..89 Fp8Sm86VectorKernel at one
  // to four rows vs the templates past them (F28). The block case starts at a
  // multiple of four rows and has whole 128-row blocks, as the sm_80..89
  // kernel's block form needs.
  for (const bool per_tensor : {true, false}) {
    for (const std::uint64_t k : {std::uint64_t{2688}, std::uint64_t{8448}}) {
      const std::uint64_t n = per_tensor ? kWideN : 5248;
      const std::uint64_t first = per_tensor ? kWideFirst : 8;
      const std::uint64_t outputs = n - first;
      const auto w = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, k, n, 1, rng_, false, 1,
                                       per_tensor ? static_cast<std::uint32_t>(n) : 128U,
                                       per_tensor ? static_cast<std::uint32_t>(k) : 128U));
      SCOPED_TRACE(
          std::format("fp8_scaled.split {} K {}", per_tensor ? "per_tensor" : "block128", k));
      const auto run = [&](const Inputs& x, const Buffer& y, std::uint64_t y_stride) {
        const decode::Product p{.weight = w->weight(),
                                .first = first,
                                .outputs = outputs,
                                .x = x.device->as<float>(),
                                .rows = x.rows,
                                .x_stride = x.stride,
                                .y = y.as<float>(),
                                .y_stride = y_stride,
                                .scratch = w->scratch_ptr(),
                                .scratch_bytes = w->scratch_bytes,
                                .vector_path = decode::VectorPath::kAuto};
        return decode::RunVector(p, nullptr);
      };
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                       std::uint64_t{4}, std::uint64_t{8}}) {
        SCOPED_TRACE(std::format("rows {}", rows));
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = outputs + 5;
        constexpr float kSentinel = -12345.0F;
        const Buffer all(std::vector<float>(rows * y_stride, kSentinel));
        ASSERT_TRUE(run(x, all, y_stride).has_value());
        const std::vector<float> together = all.Get<float>();
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t j = outputs; j < y_stride; ++j) {
            ASSERT_EQ(together[(r * y_stride) + j], kSentinel) << "row " << r << " past " << j;
          }
          Inputs one;
          one.rows = 1;
          one.stride = x.stride;
          one.host.assign(x.row(r), x.row(r) + x.stride);
          one.device = std::make_unique<Buffer>(one.host);
          const Buffer alone(y_stride * sizeof(float));
          ASSERT_TRUE(run(one, alone, y_stride).has_value());
          const std::vector<float> got = alone.Get<float>();
          for (std::uint64_t j = 0; j < outputs; ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                      std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]))
                << "row " << r << " output " << j;
          }
          for (std::uint64_t j = 0; j < outputs; j += 97) {
            const Dot d = DotOf(w->row(0, first + j), x.row(r), k);
            ASSERT_LE(std::abs(got[j] - d.sum),
                      Bound(d, Tolerance(DecoderId::kFp8ScaledSplit, false, k)))
                << "row " << r << " output " << j;
          }
        }
      }
    }
  }
}

// The FP8 vector and vector-GLU products across output counts that put a
// thin last wave on any device (F29): on sm_80..89 Fp8Sm86VectorKernel's
// wave-balanced form, whose blocks each take every grid-th tile, runs on
// some of these and the plain form on the rest. Either way every output is
// written exactly once with the one-row product's bits, and nothing past the
// outputs is touched.
TEST_F(DecodeGpuTest, Fp8VectorWaveSweepCoversEveryOutputWithTheOneRowBits) {
  int device = 0;
  int sms = 0;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), cudaSuccess);
  ASSERT_GT(sms, 0);
  constexpr std::uint64_t kK = 512;
  constexpr std::uint64_t kMaxM = 16;
  // 16 outputs per SM per step: the four-row kernel's tile, a multiple of
  // the others'.
  const std::uint64_t step = 16 * static_cast<std::uint64_t>(sms);
  const std::uint64_t n = step * kMaxM;
  constexpr float kSentinel = -12345.0F;
  for (const bool per_tensor : {false, true}) {
    const auto br = per_tensor ? static_cast<std::uint32_t>(n) : 128U;
    const auto bc = per_tensor ? static_cast<std::uint32_t>(kK) : 128U;
    const auto wg =
        Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, n, 1, rng_, false, 1, br, bc));
    const auto wu =
        Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, n, 1, rng_, false, 1, br, bc));
    const Inputs x = MakeInputs(4, kK, rng_);
    // Whole tiles, and five outputs short of them: in every instance's last
    // tile one warp is partial, and in a four-warp tile the next starts
    // past the outputs.
    for (std::uint64_t i = 0; i < 2 * kMaxM; ++i) {
      const std::uint64_t outputs = (step * ((i / 2) + 1)) - ((i % 2) * 5);
      const std::uint64_t y_stride = outputs + 3;
      for (const bool glu : {false, true}) {
        SCOPED_TRACE(std::format("{} N {} {}", per_tensor ? "per_tensor" : "block128", outputs,
                                 glu ? "glu" : "vector"));
        const auto run = [&](const Inputs& in, const Buffer& y) {
          if (glu) {
            return decode::RunVectorGlu({.gate = wg->weight(),
                                         .up = wu->weight(),
                                         .outputs = outputs,
                                         .glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                                         .x = in.device->as<float>(),
                                         .rows = in.rows,
                                         .x_stride = in.stride,
                                         .y = y.as<float>(),
                                         .y_stride = y_stride},
                                        nullptr);
          }
          return decode::RunVector({.weight = wg->weight(),
                                    .outputs = outputs,
                                    .x = in.device->as<float>(),
                                    .rows = in.rows,
                                    .x_stride = in.stride,
                                    .y = y.as<float>(),
                                    .y_stride = y_stride},
                                   nullptr);
        };
        std::vector<std::vector<float>> alone(4);
        for (std::uint64_t r = 0; r < 4; ++r) {
          Inputs one;
          one.rows = 1;
          one.stride = x.stride;
          one.host.assign(x.row(r), x.row(r) + x.stride);
          one.device = std::make_unique<Buffer>(one.host);
          const Buffer y(std::vector<float>(y_stride, kSentinel));
          ASSERT_TRUE(run(one, y).has_value());
          alone[r] = y.Get<float>();
          for (std::uint64_t j = 0; j < outputs; ++j) {
            ASSERT_TRUE(std::isfinite(alone[r][j]) && alone[r][j] != kSentinel)
                << "row " << r << " output " << j;
          }
          for (std::uint64_t j = outputs; j < y_stride; ++j) {
            ASSERT_EQ(alone[r][j], kSentinel) << "row " << r << " past " << j;
          }
          for (std::uint64_t j = 0; j < outputs; j += 211) {
            const Dot dg = DotOf(wg->row(0, j), x.row(r), kK);
            const double bound = Bound(dg, Tolerance(DecoderId::kFp8ScaledSplit, false, kK));
            if (!glu) {
              ASSERT_LE(std::abs(alone[r][j] - dg.sum), bound) << "row " << r << " output " << j;
              continue;
            }
            const Dot du = DotOf(wu->row(0, j), x.row(r), kK);
            const double want = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
            const double glu_bound = (bound * (std::abs(du.sum) + 1.0)) +
                                     (Bound(du, Tolerance(DecoderId::kFp8ScaledSplit, false, kK)) *
                                      (std::abs(dg.sum) + 1.0)) +
                                     (1e-4 * std::abs(want)) + 1e-5;
            ASSERT_LE(std::abs(alone[r][j] - want), glu_bound) << "row " << r << " output " << j;
          }
        }
        for (const std::uint64_t rows : {std::uint64_t{2}, std::uint64_t{3}, std::uint64_t{4}}) {
          SCOPED_TRACE(std::format("rows {}", rows));
          Inputs some;
          some.rows = rows;
          some.stride = x.stride;
          some.host.assign(x.row(0), x.row(0) + (rows * x.stride));
          some.device = std::make_unique<Buffer>(some.host);
          const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
          ASSERT_TRUE(run(some, y).has_value());
          const std::vector<float> together = y.Get<float>();
          for (std::uint64_t r = 0; r < rows; ++r) {
            for (std::uint64_t j = 0; j < y_stride; ++j) {
              ASSERT_EQ(std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]),
                        std::bit_cast<std::uint32_t>(alone[r][j]))
                  << "row " << r << " output " << j;
            }
          }
        }
      }
    }
  }
}

double GluOf(ir::GluKind kind, double g, double u, double limit) {
  const auto silu = [](double v) { return v / (1.0 + std::exp(-v)); };
  switch (kind) {
    case ir::GluKind::kGeGluErf:
      return 0.5 * g * (1.0 + std::erf(g / std::sqrt(2.0))) * u;
    case ir::GluKind::kGeGluTanh:
      return 0.5 * g *
             (1.0 + std::tanh(std::sqrt(2.0 / std::numbers::pi) * (g + (0.044715 * g * g * g)))) *
             u;
    case ir::GluKind::kSwiGluClamp:
      return silu(std::min(g, limit)) * std::clamp(u, -limit, limit);
    case ir::GluKind::kSwiGluOai: {
      const double x = std::min(g, limit);
      return x / (1.0 + std::exp(-ir::kSwiGluOaiAlpha * x)) * (std::clamp(u, -limit, limit) + 1.0);
    }
    case ir::GluKind::kSwiGluSoftcap:
      return silu(limit * std::tanh(g / limit)) * (limit * std::tanh(u / limit));
    case ir::GluKind::kSigmoidMul:
      return (1.0 / (1.0 + std::exp(-g))) * u;
    case ir::GluKind::kRelu2: {
      const double r = std::max(u, 0.0);
      return r * r;
    }
    case ir::GluKind::kSwiGlu:
      break;
  }
  return silu(g) * u;
}

void ExpectGlu(const std::vector<float>& y, std::uint64_t y_stride, const Inputs& x,
               const DeviceWeight& gate, std::uint64_t gate_first, DecoderId gate_id,
               const DeviceWeight& up, std::uint64_t up_first, DecoderId up_id,
               std::uint64_t outputs, ir::GluParams glu, const std::string& what) {
  const std::uint64_t k = gate.format.shape.ne[0];
  for (std::uint64_t t = 0; t < x.rows; ++t) {
    for (std::uint64_t j = 0; j < outputs; ++j) {
      const Dot g = DotOf(gate.row(0, gate_first + j), x.row(t), k);
      const Dot u = DotOf(up.row(0, up_first + j), x.row(t), k);
      const double bg = Bound(g, Tolerance(gate_id, false, k));
      const double bu = Bound(u, Tolerance(up_id, false, k));
      const double want = GluOf(glu.kind, g.sum, u.sum, glu.limit);
      const double act = GluOf(glu.kind, g.sum, 1.0, glu.limit);
      const double bound = (1.2 * bg * (std::abs(u.sum) + bu)) + (std::abs(act) * bu) +
                           (0x1p-20 * std::abs(want)) + 1e-30;
      const double got = y[(t * y_stride) + j];
      ASSERT_LE(std::abs(got - want), bound)
          << what << ": row " << t << " output " << j << " got " << got << " want " << want;
    }
  }
}

// F7f: products over scale atoms whose rows are whole 128-row atoms take
// the CTA-staged form (templates.cuh, StagedAtomsFit); one row short of an
// atom keeps the unstaged VectorKernel. Both give every row the same bits,
// within the F64 bound, at K below and past the pipelined form's, from an
// atom past the weight's first, for plain products and a GLU (gate and up
// rows of one weight), and write nothing past their outputs.
TEST_F(DecodeGpuTest, StagedScaleAtomsKeepTheUnstagedBits) {
  // 21 whole atoms: 168 blocks at two output rows a warp, past
  // kVectorOutsMinBlocks, so two and four rows take that form.
  constexpr std::uint64_t kAtomsN = 3072;
  constexpr std::uint64_t kAtomFirst = 128;
  constexpr std::uint64_t kStaged = 2688;
  constexpr float kSentinel = -12345.0F;
  const DecoderId id = DecoderId::kNvfp4Atoms;
  for (const std::uint64_t k : {std::uint64_t{1024}, std::uint64_t{8192 + 64}}) {
    const auto w = Upload(MakeWeight(id, k, kAtomsN, 1, rng_));
    for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 8ULL, 16ULL}) {
      SCOPED_TRACE(std::format("K {} rows {}", k, rows));
      const Inputs x = MakeInputs(rows, k, rng_);
      const std::uint64_t y_stride = kAtomsN + 3;
      const auto run = [&](std::uint64_t outputs) {
        const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
        const decode::Product p{.weight = w->weight(),
                                .first = kAtomFirst,
                                .outputs = outputs,
                                .x = x.device->as<float>(),
                                .rows = rows,
                                .x_stride = x.stride,
                                .y = y.as<float>(),
                                .y_stride = y_stride,
                                .scratch = w->scratch_ptr(),
                                .scratch_bytes = w->scratch_bytes};
        const auto ran = decode::RunVector(p, nullptr);
        EXPECT_TRUE(ran.has_value()) << ran.error();
        return y.Get<float>();
      };
      const std::vector<float> staged = run(kStaged);
      const std::vector<float> plain = run(kStaged - 1);
      const std::vector<float> again = run(kStaged);
      const double tolerance = Tolerance(id, false, k);
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t j = 0; j < y_stride; ++j) {
          const float got = staged[(t * y_stride) + j];
          ASSERT_EQ(std::bit_cast<std::uint32_t>(again[(t * y_stride) + j]),
                    std::bit_cast<std::uint32_t>(got))
              << "rerun row " << t << " output " << j;
          if (j >= kStaged) {
            ASSERT_EQ(got, kSentinel) << "row " << t << " past " << j;
            continue;
          }
          if (j + 1 < kStaged) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(plain[(t * y_stride) + j]),
                      std::bit_cast<std::uint32_t>(got))
                << "row " << t << " output " << j;
          }
          const Dot d = DotOf(w->row(0, kAtomFirst + j), x.row(t), k);
          ASSERT_LE(std::abs(got - d.sum), Bound(d, tolerance))
              << "row " << t << " output " << j << " got " << got << " want " << d.sum;
        }
      }
      // A GLU: gate rows [0, 256), up rows [256, 512) of the one weight.
      const auto glu = [&](std::uint64_t outputs) {
        const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
        const decode::GluProduct p{.gate = w->weight(),
                                   .gate_first = 0,
                                   .up = w->weight(),
                                   .up_first = kAtomsN / 2,
                                   .outputs = outputs,
                                   .glu = {.kind = ir::GluKind::kSwiGlu},
                                   .x = x.device->as<float>(),
                                   .rows = rows,
                                   .x_stride = x.stride,
                                   .y = y.as<float>(),
                                   .y_stride = y_stride,
                                   .scratch = w->scratch_ptr(),
                                   .scratch_bytes = w->scratch_bytes};
        const auto ran = decode::RunVectorGlu(p, nullptr);
        EXPECT_TRUE(ran.has_value()) << ran.error();
        return y.Get<float>();
      };
      const std::vector<float> glu_staged = glu(kAtomsN / 2);
      const std::vector<float> glu_plain = glu((kAtomsN / 2) - 1);
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t j = 0; j + 1 < kAtomsN / 2; ++j) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(glu_plain[(t * y_stride) + j]),
                    std::bit_cast<std::uint32_t>(glu_staged[(t * y_stride) + j]))
              << "glu row " << t << " output " << j;
        }
        ASSERT_EQ(glu_staged[(t * y_stride) + (kAtomsN / 2)], kSentinel);
      }
      ExpectGlu(glu_staged, y_stride, x, *w, 0, id, *w, kAtomsN / 2, id, kAtomsN / 2,
                {.kind = ir::GluKind::kSwiGlu}, "staged glu");
    }
  }
}

// Exhaustively verifies that Mxfp8Codes' hardware UnpackE4m3x4 matches software
// E4m3 bit-for-bit across all 256 e4m3fn byte values (0x00..0xFF: +0.0, -0.0,
// subnormals 0x01..0x07, max normal 0x7E = 448.0, NaN 0x7F and 0xFF) at unit,
// non-unit, and edge E8M0 scales (0x00 = 2^-127, 0xFF = NaN).
TEST_F(DecodeGpuTest, Mxfp8UnpackE4m3x4BitIdenticalAcrossAll256Bytes) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kScaleRows = 5;  // E8M0: 2^-127, 0.5, 1.0, 4.0, NaN
  const std::array<std::uint8_t, kScaleRows> kScaleCodes = {0x00U, 126U, 127U, 129U, 0xFFU};
  std::vector<std::uint8_t> codes(kK * kScaleRows);
  std::vector<std::uint8_t> scales((kK / decode::kMxfp8Block) * kScaleRows);
  for (std::uint64_t r = 0; r < kScaleRows; ++r) {
    for (std::uint64_t c = 0; c < kK; ++c) {
      codes[(r * kK) + c] = static_cast<std::uint8_t>(c);
    }
    for (std::uint64_t b = 0; b < kK / decode::kMxfp8Block; ++b) {
      scales[(r * (kK / decode::kMxfp8Block)) + b] = kScaleCodes[r];
    }
  }
  const Buffer d_codes(codes);
  const Buffer d_scales(scales);
  const std::vector<std::int32_t> ids = {0, 1, 2, 3, 4};
  const Buffer d_ids(ids);
  const Buffer d_out(std::vector<float>(kScaleRows * kK, -999.0F));
  const std::array<decode::DevicePart, 2> parts = {{
      {.role = format::PartRole::kCodes, .address = d_codes.as<void>(), .bytes = codes.size()},
      {.role = format::PartRole::kBlockScales,
       .address = d_scales.as<void>(),
       .bytes = scales.size()},
  }};
  const decode::Weight w{
      .format = {.encoding = format::Encoding::kMxfp8,
                 .layout = format::Layout::kSplit,
                 .shape = {.ne = {kK, kScaleRows, 1, 1}, .rank = 2}},
      .parts = parts,
  };
  const decode::RowsGather gather{.weight = w,
                                  .ids = d_ids.as<std::int32_t>(),
                                  .count = kScaleRows,
                                  .out = d_out.as<float>(),
                                  .out_stride = kK};
  const auto ran = decode::RunRows(gather, nullptr);
  ASSERT_TRUE(ran.has_value()) << ran.error();
  const std::vector<float> got = d_out.Get<float>();
  for (std::uint64_t r = 0; r < kScaleRows; ++r) {
    const float s = llmp::kernels::reference::E8m0ToF32(kScaleCodes[r]);
    for (std::uint32_t b = 0; b < 256U; ++b) {
      const float g = got[(r * kK) + b];
      const float want = llmp::kernels::reference::E4m3ToF32(static_cast<std::uint8_t>(b)) * s;
      if (kScaleCodes[r] == 0xFFU || (b & 0x7FU) == 0x7FU) {
        EXPECT_TRUE(std::isnan(g)) << "row " << r << " byte " << b;
      } else {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(g), std::bit_cast<std::uint32_t>(want))
            << "row " << r << " byte 0x" << std::hex << b;
      }
    }
  }
}

// Verifies Mxfp8Split and Mxfp8Atoms across cols = 1, 2, 3, 4, 8 including
// whole-atom StagedAtomsKernel outputs, odd N % 4 != 0 tail guards, and GLU.
TEST_F(DecodeGpuTest, Mxfp8StagedAtomsAndMultiRowOddN) {
  constexpr std::uint64_t kAtomsN = 3072;
  constexpr std::uint64_t kAtomFirst = 128;
  constexpr std::uint64_t kStaged = 2688;
  constexpr float kSentinel = -12345.0F;
  for (const DecoderId id : {DecoderId::kMxfp8Atoms, DecoderId::kMxfp8Split}) {
    for (const std::uint64_t k : {std::uint64_t{512}, std::uint64_t{1024}}) {
      const auto w = Upload(MakeWeight(id, k, kAtomsN, 1, rng_));
      const double tolerance = Tolerance(id, false, k);
      for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 8ULL}) {
        SCOPED_TRACE(std::format("decoder {} K {} rows {}", static_cast<int>(id), k, rows));
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = kAtomsN + 3;
        const auto run = [&](std::uint64_t outputs) {
          const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
          const decode::Product p{.weight = w->weight(),
                                  .first = kAtomFirst,
                                  .outputs = outputs,
                                  .x = x.device->as<float>(),
                                  .rows = rows,
                                  .x_stride = x.stride,
                                  .y = y.as<float>(),
                                  .y_stride = y_stride,
                                  .scratch = w->scratch_ptr(),
                                  .scratch_bytes = w->scratch_bytes};
          const auto ran = decode::RunVector(p, nullptr);
          EXPECT_TRUE(ran.has_value()) << ran.error();
          return y.Get<float>();
        };
        // Whole-atom count (staged for Mxfp8Atoms) and odd N % 4 != 0 counts.
        const std::vector<float> whole = run(kStaged);
        for (const std::uint64_t odd_n : {std::uint64_t{131}, std::uint64_t{515}, kStaged - 1}) {
          const std::vector<float> odd = run(odd_n);
          for (std::uint64_t t = 0; t < rows; ++t) {
            for (std::uint64_t j = 0; j < y_stride; ++j) {
              const float got = odd[(t * y_stride) + j];
              if (j >= odd_n) {
                ASSERT_EQ(got, kSentinel) << "odd_n " << odd_n << " row " << t << " j " << j;
                continue;
              }
              ASSERT_EQ(std::bit_cast<std::uint32_t>(got),
                        std::bit_cast<std::uint32_t>(whole[(t * y_stride) + j]))
                  << "odd_n " << odd_n << " row " << t << " j " << j;
              const Dot d = DotOf(w->row(0, kAtomFirst + j), x.row(t), k);
              ASSERT_LE(std::abs(got - d.sum), Bound(d, tolerance))
                  << "odd_n " << odd_n << " row " << t << " j " << j;
            }
          }
        }
        if (id == DecoderId::kMxfp8Atoms && rows <= 4) {
          const auto glu = [&](std::uint64_t outputs) {
            const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
            const decode::GluProduct p{.gate = w->weight(),
                                       .gate_first = 0,
                                       .up = w->weight(),
                                       .up_first = kAtomsN / 2,
                                       .outputs = outputs,
                                       .glu = {.kind = ir::GluKind::kSwiGlu},
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y.as<float>(),
                                       .y_stride = y_stride,
                                       .scratch = w->scratch_ptr(),
                                       .scratch_bytes = w->scratch_bytes};
            const auto ran = decode::RunVectorGlu(p, nullptr);
            EXPECT_TRUE(ran.has_value()) << ran.error();
            return y.Get<float>();
          };
          const std::vector<float> glu_staged = glu(kAtomsN / 2);
          const std::vector<float> glu_plain = glu((kAtomsN / 2) - 1);
          for (std::uint64_t t = 0; t < rows; ++t) {
            for (std::uint64_t j = 0; j + 1 < kAtomsN / 2; ++j) {
              ASSERT_EQ(std::bit_cast<std::uint32_t>(glu_plain[(t * y_stride) + j]),
                        std::bit_cast<std::uint32_t>(glu_staged[(t * y_stride) + j]))
                  << "mxfp8 glu row " << t << " output " << j;
            }
            ASSERT_EQ(glu_staged[(t * y_stride) + (kAtomsN / 2)], kSentinel);
          }
          ExpectGlu(glu_staged, y_stride, x, *w, 0, id, *w, kAtomsN / 2, id, kAtomsN / 2,
                    {.kind = ir::GluKind::kSwiGlu}, "mxfp8 staged glu");
        }
      }
    }
  }
}

// The staged form's widest line (four output rows a warp, Span 8) stages
// 4 x 8 x K / 16 bytes a block, past the default shared memory (48 KiB)
// above K 24,576; LaunchStagedAtomsForm halves the form until it fits (K
// 65,536: Span 8 and 4 exceed it, Span 2 fits; at four rows the halved
// two-output form yields to the unstaged decoder). The halved forms keep
// the unstaged decoder's bits and the F64 reference's bound (F7f round 7).
TEST_F(DecodeGpuTest, StagedScaleAtomsHalveTheLineWhileTheScalesExceedSharedMemory) {
  constexpr std::uint64_t kAtomsN = 256;  // two whole atoms
  constexpr float kSentinel = -12345.0F;
  const DecoderId id = DecoderId::kNvfp4Atoms;
  for (const std::uint64_t k : {std::uint64_t{32768}, std::uint64_t{65536}}) {
    const auto w = Upload(MakeWeight(id, k, kAtomsN, 1, rng_));
    for (const std::uint64_t rows : {1ULL, 2ULL, 4ULL}) {
      SCOPED_TRACE(std::format("K {} rows {}", k, rows));
      const Inputs x = MakeInputs(rows, k, rng_);
      const std::uint64_t y_stride = kAtomsN + 1;
      const auto run = [&](std::uint64_t outputs) {
        const Buffer y(std::vector<float>(rows * y_stride, kSentinel));
        const decode::Product p{.weight = w->weight(),
                                .first = 0,
                                .outputs = outputs,
                                .x = x.device->as<float>(),
                                .rows = rows,
                                .x_stride = x.stride,
                                .y = y.as<float>(),
                                .y_stride = y_stride,
                                .scratch = w->scratch_ptr(),
                                .scratch_bytes = w->scratch_bytes};
        const auto ran = decode::RunVector(p, nullptr);
        EXPECT_TRUE(ran.has_value()) << ran.error();
        return y.Get<float>();
      };
      const std::vector<float> staged = run(kAtomsN);
      const std::vector<float> plain = run(kAtomsN - 1);
      const double tolerance = Tolerance(id, false, k);
      for (std::uint64_t t = 0; t < rows; ++t) {
        for (std::uint64_t j = 0; j + 1 < kAtomsN; ++j) {
          const float got = staged[(t * y_stride) + j];
          ASSERT_EQ(std::bit_cast<std::uint32_t>(plain[(t * y_stride) + j]),
                    std::bit_cast<std::uint32_t>(got))
              << "row " << t << " output " << j;
          const Dot d = DotOf(w->row(0, j), x.row(t), k);
          ASSERT_LE(std::abs(got - d.sum), Bound(d, tolerance))
              << "row " << t << " output " << j << " got " << got << " want " << d.sum;
        }
        ASSERT_EQ(staged[(t * y_stride) + kAtomsN], kSentinel);
      }
    }
  }
}

// XM8c: the NVFP4 integer products (nvfp4_w4a8.h) over int8 and over the
// declared-W4A4 FP4 input, split and scale atoms, product and GLU forms:
// every row's bits are the same at 1, 2, 3, 8 and 16 rows (row-invariant, so
// a D-092 verify plan may take them), and the int8 input stays within the
// prereg's 0.02 relative RMS of the FP64 product over unquantized inputs
// (FP4 inputs within 0.3: only a broken kernel exceeds it; their exactness
// to the declared arithmetic is qwen38_fast_test's, against the GEMM).
TEST_F(DecodeGpuTest, Nvfp4IntegerProductsAreBoundedAndRowInvariant) {
  constexpr std::uint64_t k = 1088;  // 17 columns of 64: a partial lane sweep
  constexpr std::uint64_t n = 256;
  constexpr std::uint64_t rows = 16;
  std::normal_distribution<float> normal(0.0f, 2.0f);
  std::vector<float> x_h(k * rows);
  for (auto& v : x_h) v = normal(rng_);
  const Buffer x(x_h);
  const std::uint64_t scratch_bytes = decode::Nvfp4W4A8Scratch(k, rows);
  const Buffer scratch(scratch_bytes);
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const auto gate = Upload(MakeWeight(id, k, n, 1, rng_, true, 1));
    const auto up = Upload(MakeWeight(id, k, n, 1, rng_, true, 1));
    for (const auto input : {decode::W4A8Input::kInt8, decode::W4A8Input::kFp4}) {
      const std::string what = std::format("{} {}", decode::DecoderName(id),
                                           input == decode::W4A8Input::kInt8 ? "int8" : "fp4");
      std::vector<float> full, glu_full;
      for (const std::uint64_t r :
           {rows, std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3}, std::uint64_t{8}}) {
        const Buffer y(n * r * 4);
        const Buffer y_glu(n * r * 4);
        const decode::Product p{.weight = gate->weight(),
                                .outputs = n,
                                .x = x.as<float>(),
                                .rows = r,
                                .x_stride = k,
                                .y = y.as<float>(),
                                .y_stride = n,
                                .scratch = scratch.as<void>(),
                                .scratch_bytes = scratch_bytes};
        const auto ran = decode::RunNvfp4W4A8(p, input, nullptr);
        ASSERT_TRUE(ran.has_value()) << what << ": " << ran.error();
        const decode::GluProduct g{.gate = gate->weight(),
                                   .up = up->weight(),
                                   .outputs = n,
                                   .glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu},
                                   .x = x.as<float>(),
                                   .rows = r,
                                   .x_stride = k,
                                   .y = y_glu.as<float>(),
                                   .y_stride = n};
        const auto ran_glu =
            decode::RunNvfp4W4A8Glu(g, input, scratch.as<void>(), scratch_bytes, nullptr);
        ASSERT_TRUE(ran_glu.has_value()) << what << ": " << ran_glu.error();
        const auto got = y.Get<float>();
        const auto got_glu = y_glu.Get<float>();
        if (r == rows) {
          full = got;
          glu_full = got_glu;
          double squared = 0.0, reference = 0.0;
          for (std::uint64_t t = 0; t < rows; ++t)
            for (std::uint64_t j = 0; j < n; ++j) {
              double sum = 0.0;
              for (std::uint64_t i = 0; i < k; ++i)
                sum += static_cast<double>(gate->row(0, j)[i]) * x_h[(t * k) + i];
              const double d = sum - got[(t * n) + j];
              squared += d * d;
              reference += sum * sum;
            }
          const double rms = std::sqrt(squared / reference);
          EXPECT_LE(rms, input == decode::W4A8Input::kInt8 ? 0.02 : 0.3) << what;
          continue;
        }
        for (std::size_t i = 0; i < got.size(); ++i) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(full[i]))
              << what << " product at " << r << " rows, element " << i;
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got_glu[i]),
                    std::bit_cast<std::uint32_t>(glu_full[i]))
              << what << " GLU at " << r << " rows, element " << i;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, VectorAndW4A8ResidualEpilogueMatchesSeparateAdd) {
  constexpr std::uint64_t k = 1024;
  std::normal_distribution<float> normal(0.0f, 1.5f);
  for (const DecoderId id :
       {DecoderId::kFp8ScaledSplit, DecoderId::kMxfp8Split, DecoderId::kMxfp8Atoms,
        DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const std::uint64_t n = id == DecoderId::kFp8ScaledSplit ? 1024 : 256;
    const auto w = Upload(MakeWeight(
        id, k, n, 1, rng_, id == DecoderId::kNvfp4Split || id == DecoderId::kNvfp4Atoms, 1));
    for (const std::uint64_t r : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
      std::vector<float> x_h(k * r), c_h(n * r);
      for (auto& v : x_h) v = normal(rng_);
      for (auto& v : c_h) v = normal(rng_);
      const Buffer x(x_h), c(c_h);
      const Buffer y_plain(n * r * 4), y_fused(n * r * 4);
      decode::Product plain{.weight = w->weight(),
                            .outputs = n,
                            .x = x.as<float>(),
                            .rows = r,
                            .x_stride = k,
                            .y = y_plain.as<float>(),
                            .y_stride = n};
      ASSERT_TRUE(decode::RunVector(plain, nullptr).has_value());
      decode::Product fused = plain;
      fused.y = y_fused.as<float>();
      fused.c = c.as<float>();
      fused.c_stride = n;
      ASSERT_TRUE(decode::RunVector(fused, nullptr).has_value());
      const auto got_plain = y_plain.Get<float>();
      const auto got_fused = y_fused.Get<float>();
      for (std::size_t i = 0; i < got_fused.size(); ++i) {
        const float expected = got_plain[i] + c_h[i];
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got_fused[i]),
                  std::bit_cast<std::uint32_t>(expected))
            << decode::DecoderName(id) << " rows=" << r << " idx=" << i;
      }
      if (id == DecoderId::kNvfp4Atoms && r <= 2) {
        const std::uint64_t sb = decode::Nvfp4W4A8Scratch(k, r);
        const Buffer scratch(sb);
        const Buffer y_w4_plain(n * r * 4), y_w4_fused(n * r * 4);
        decode::Product wp = plain;
        wp.y = y_w4_plain.as<float>();
        wp.scratch = scratch.as<void>();
        wp.scratch_bytes = sb;
        ASSERT_TRUE(decode::RunNvfp4W4A8(wp, decode::W4A8Input::kFp4, nullptr).has_value());
        decode::Product wf = wp;
        wf.y = y_w4_fused.as<float>();
        wf.c = c.as<float>();
        wf.c_stride = n;
        ASSERT_TRUE(decode::RunNvfp4W4A8(wf, decode::W4A8Input::kFp4, nullptr).has_value());
        const auto w4p = y_w4_plain.Get<float>();
        const auto w4f = y_w4_fused.Get<float>();
        for (std::size_t i = 0; i < w4f.size(); ++i) {
          const float expected = w4p[i] + c_h[i];
          ASSERT_EQ(std::bit_cast<std::uint32_t>(w4f[i]), std::bit_cast<std::uint32_t>(expected))
              << "w4a8 fp4 rows=" << r << " idx=" << i;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, GluOfEveryDecoderAndMixedPairs) {
  struct Case {
    DecoderId gate;
    DecoderId up;
    bool two_weights = false;  // the same decoder over two weights
  };
  std::vector<Case> cases;
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    cases.push_back({id, id});
  }
  // Act-order gate and up weights with different input orders: each reads x
  // through its own order (D-133).
  cases.push_back({DecoderId::kAffinePermuted, DecoderId::kAffinePermuted, true});
  cases.push_back({DecoderId::kMxfp8Split, DecoderId::kBf16Dense});
  cases.push_back({DecoderId::kMxfp8Atoms, DecoderId::kBf16Dense});
  cases.push_back({DecoderId::kNvfp4Split, DecoderId::kQ8_0Blocks});
  for (const Case& c : cases) {
    std::uint64_t k =
        256 + std::max(decode::DecoderKMultiple(c.gate), decode::DecoderKMultiple(c.up));
    if (c.gate == DecoderId::kAffineSplit || c.up == DecoderId::kAffineSplit ||
        c.gate == DecoderId::kAffinePermuted || c.up == DecoderId::kAffinePermuted) {
      k = 256 + 32;
    }
    // One weight is both (gate rows [0, 68), up rows [68, 136), as a
    // stacked gate and up); two weights for a mixed pair.
    const bool one = c.gate == c.up && !c.two_weights;
    const auto gate = Upload(MakeWeight(c.gate, k, kN, 1, rng_));
    const auto up_own = one ? nullptr : Upload(MakeWeight(c.up, k, kN, 1, rng_));
    const DeviceWeight& up = up_own ? *up_own : *gate;
    const std::uint64_t gate_first = one ? 0 : 4;
    const std::uint64_t up_first = one ? kN / 2 : 10;
    const std::uint64_t outputs = one ? kN / 2 : 100;
    std::vector<ir::GluParams> glus = {{.kind = ir::GluKind::kSwiGlu}};
    if (c.gate == DecoderId::kNvfp4Atoms) {
      glus.push_back({.kind = ir::GluKind::kGeGluErf});
      glus.push_back({.kind = ir::GluKind::kGeGluTanh});
      glus.push_back({.kind = ir::GluKind::kSwiGluClamp, .limit = 7.0f});
    }
    for (const ir::GluParams& glu : glus) {
      for (const std::uint64_t rows : kVectorRows) {
        const std::string what =
            std::format("vector_glu.{}+{} glu {} rows {}", decode::DecoderName(c.gate),
                        decode::DecoderName(c.up), static_cast<int>(glu.kind), rows);
        SCOPED_TRACE(what);
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = outputs + 2;
        const Buffer y(rows * y_stride * sizeof(float));
        const decode::GluProduct p{.gate = gate->weight(),
                                   .gate_first = gate_first,
                                   .up = up.weight(),
                                   .up_first = up_first,
                                   .outputs = outputs,
                                   .glu = glu,
                                   .x = x.device->as<float>(),
                                   .rows = rows,
                                   .x_stride = x.stride,
                                   .y = y.as<float>(),
                                   .y_stride = y_stride,
                                   .scratch = gate->scratch_ptr(),
                                   .scratch_bytes = gate->scratch_bytes};
        const auto ran = decode::RunVectorGlu(p, nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ExpectGlu(y.Get<float>(), y_stride, x, *gate, gate_first, c.gate, up, up_first, c.up,
                  outputs, glu, what);
      }
    }
  }
}

// Act-order gate and up weights bound to one stored input order (the
// importer's shared input orders, docs/artifact-format.md): the GLU gathers
// x once and reads it as one input. Every vector path, row count and K
// form is within the GLU's bound and bit for bit the two-gather GLU's over
// two copies of the same order (two addresses: each weight gathers its own).
TEST_F(DecodeGpuTest, ActOrderGluSharingOneOrderGathersOnce) {
  for (const std::uint64_t k : {std::uint64_t{256 + 32}, std::uint64_t{2048}}) {
    for (const bool zero_point : {false, true}) {
      const DecoderId id = DecoderId::kAffinePermuted;
      const HostWeight gate_host = MakeWeight(id, k, kN, 1, rng_, true, 2, 128, 128, zero_point);
      HostWeight up_host = MakeWeight(id, k, kN, 1, rng_, true, 2, 128, 128, zero_point);
      // The up's order is the gate's (its own codes and scales).
      for (std::size_t i = 0; i < up_host.roles.size(); ++i)
        if (up_host.roles[i] == PartRole::kInputOrder)
          for (std::size_t j = 0; j < gate_host.roles.size(); ++j)
            if (gate_host.roles[j] == PartRole::kInputOrder) up_host.bytes[i] = gate_host.bytes[j];
      const auto gate = Upload(gate_host);
      const auto up = Upload(up_host);  // its own copy of the order: two gathers
      decode::Weight shared = up->weight();
      std::vector<decode::DevicePart> shared_parts = up->parts;
      for (auto& part : shared_parts)
        if (part.role == PartRole::kInputOrder)
          for (const auto& g : gate->parts)
            if (g.role == PartRole::kInputOrder) part = g;
      shared.parts = shared_parts;
      constexpr std::uint64_t kGateFirst = 4;
      constexpr std::uint64_t kUpFirst = 10;
      constexpr std::uint64_t kGluOutputs = 100;
      const ir::GluParams glu{.kind = ir::GluKind::kSwiGlu};
      for (const auto path :
           {decode::VectorPath::kAuto, decode::VectorPath::kTiles, decode::VectorPath::kF32}) {
        for (const std::uint64_t rows : kVectorRows) {
          const std::string what = std::format("k {} zero point {} path {} rows {}", k, zero_point,
                                               static_cast<int>(path), rows);
          SCOPED_TRACE(what);
          const Inputs x = MakeInputs(rows, k, rng_);
          const std::uint64_t y_stride = kGluOutputs + 2;
          const auto run = [&](const decode::Weight& up_weight) {
            const Buffer y(rows * y_stride * sizeof(float));
            const decode::GluProduct p{.gate = gate->weight(),
                                       .gate_first = kGateFirst,
                                       .up = up_weight,
                                       .up_first = kUpFirst,
                                       .outputs = kGluOutputs,
                                       .glu = glu,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y.as<float>(),
                                       .y_stride = y_stride,
                                       .scratch = gate->scratch_ptr(),
                                       .scratch_bytes = gate->scratch_bytes,
                                       .vector_path = path};
            const auto ran = decode::RunVectorGlu(p, nullptr);
            EXPECT_TRUE(ran.has_value()) << ran.error();
            return y.Get<float>();
          };
          const std::vector<float> once = run(shared);
          const std::vector<float> twice = run(up->weight());
          ExpectGlu(once, y_stride, x, *gate, kGateFirst, id, *up, kUpFirst, id, kGluOutputs, glu,
                    what);
          for (std::uint64_t r = 0; r < rows; ++r)
            for (std::uint64_t j = 0; j < kGluOutputs; ++j)
              ASSERT_EQ(std::bit_cast<std::uint32_t>(once[(r * y_stride) + j]),
                        std::bit_cast<std::uint32_t>(twice[(r * y_stride) + j]))
                  << "row " << r << " output " << j;
        }
      }
    }
  }
}

// The affine vector_glu products on tensor cores (F11-2b; VectorPath::kTiles
// at this size): separate gate and up weights (act-order ones each with its
// own order), every group size and element, the GLU within its bound and
// each row's outputs equal to its one-row product's, bit for bit.
TEST_F(DecodeGpuTest, AffineVectorGluOnTensorCores) {
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}, std::uint16_t{128}}) {
      for (const int form : {0, 1, 2}) {  // biases, zero points, zero points in F16
        constexpr std::uint64_t kK = 2048;
        const auto make = [&] {
          HostWeight host = MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, form != 0, group);
          if (form == 2) {
            host.format.params.scale = format::AffineScale::kF16;
            host.format.params.f16_activations = true;
          }
          return Upload(host);
        };
        const auto gate = make();
        const auto up = make();
        constexpr std::uint64_t kGateFirst = 4;
        constexpr std::uint64_t kUpFirst = 10;
        constexpr std::uint64_t kGluOutputs = 100;
        const ir::GluParams glu{.kind = ir::GluKind::kSwiGlu};
        const auto run = [&](const Inputs& x, const Buffer& y, std::uint64_t y_stride) {
          const decode::GluProduct p{.gate = gate->weight(),
                                     .gate_first = kGateFirst,
                                     .up = up->weight(),
                                     .up_first = kUpFirst,
                                     .outputs = kGluOutputs,
                                     .glu = glu,
                                     .x = x.device->as<float>(),
                                     .rows = x.rows,
                                     .x_stride = x.stride,
                                     .y = y.as<float>(),
                                     .y_stride = y_stride,
                                     .scratch = gate->scratch_ptr(),
                                     .scratch_bytes = gate->scratch_bytes,
                                     .vector_path = decode::VectorPath::kTiles};
          return decode::RunVectorGlu(p, nullptr);
        };
        for (const std::uint64_t rows : {1U, 3U, 9U, 16U}) {
          const std::string what = std::format("vector_glu.{} group {} form {} rows {}",
                                               decode::DecoderName(id), group, form, rows);
          SCOPED_TRACE(what);
          const Inputs x = MakeInputs(rows, kK, rng_);
          const std::uint64_t y_stride = kGluOutputs + 2;
          const Buffer y(rows * y_stride * sizeof(float));
          const auto ran = run(x, y, y_stride);
          ASSERT_TRUE(ran.has_value()) << ran.error();
          const std::vector<float> together = y.Get<float>();
          ExpectGlu(together, y_stride, x, *gate, kGateFirst, id, *up, kUpFirst, id, kGluOutputs,
                    glu, what);
          const std::uint64_t r = rows - 1;
          Inputs one;
          one.rows = 1;
          one.stride = x.stride;
          one.host.assign(x.row(r), x.row(r) + x.stride);
          one.device = std::make_unique<Buffer>(one.host);
          const Buffer alone(y_stride * sizeof(float));
          ASSERT_TRUE(run(one, alone, y_stride).has_value());
          const std::vector<float> got = alone.Get<float>();
          for (std::uint64_t j = 0; j < kGluOutputs; ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                      std::bit_cast<std::uint32_t>(together[(r * y_stride) + j]))
                << "output " << j;
          }
        }
      }
    }
  }
}

// F16e-E4B-CT-SPEED: groups = 4 (group = 32), offset = false (zero_point = true,
// BF16 scales) across C1/C2/C4 (rows = 1, 2, 4) for plain vector and GeGluTanh/SwiGlu
// vector_glu products under kAutoRows, kAuto and kTiles, verifying numerical parity
// against the F32 reference and bit-exact row-invariance at fixed path.
TEST_F(DecodeGpuTest, AffineGroup32ZeroPointBatchedParityAndRowInvariance) {
  if (arch_ < 80) GTEST_SKIP() << "no tensor-core form below sm_80";
  constexpr std::uint64_t kK = 2560;
  constexpr std::uint64_t kVecOutputs = 2048;
  constexpr std::uint64_t kVecN = kVecOutputs + kFirst;
  constexpr std::uint64_t kGluN = 2048;
  const HostWeight plain_host =
      MakeWeight(DecoderId::kAffineSplit, kK, kVecN, 1, rng_, true, 2, 128, 128, true, 32);
  const HostWeight gate_host =
      MakeWeight(DecoderId::kAffineSplit, kK, kGluN, 1, rng_, true, 2, 128, 128, true, 32);
  const HostWeight up_host =
      MakeWeight(DecoderId::kAffineSplit, kK, kGluN, 1, rng_, true, 2, 128, 128, true, 32);
  const auto plain = Upload(plain_host);
  const auto gate = Upload(gate_host);
  const auto up = Upload(up_host);

  for (const std::uint64_t rows : {1U, 2U, 4U}) {
    const Inputs x = MakeInputs(rows, kK, rng_);
    const std::uint64_t plain_scratch_bytes =
        decode::AffineVectorScratch(plain->format, kK, rows, false);
    const Buffer plain_scratch(std::max<std::uint64_t>(plain_scratch_bytes, 16));
    for (const auto path :
         {decode::VectorPath::kAutoRows, decode::VectorPath::kAuto, decode::VectorPath::kTiles}) {
      const std::string what =
          std::format("ct32 plain rows {} path {}", rows, static_cast<int>(path));
      SCOPED_TRACE(what);
      const std::uint64_t y_stride = kVecOutputs;
      const Buffer y(rows * y_stride * sizeof(float));
      const auto ran = decode::RunVector({.weight = plain->weight(),
                                          .first = kFirst,
                                          .outputs = kVecOutputs,
                                          .x = x.device->as<float>(),
                                          .rows = rows,
                                          .x_stride = x.stride,
                                          .y = y.as<float>(),
                                          .y_stride = y_stride,
                                          .scratch = plain_scratch.as<void>(),
                                          .scratch_bytes = plain_scratch_bytes,
                                          .vector_path = path},
                                         nullptr);
      ASSERT_TRUE(ran.has_value()) << ran.error();
      const std::vector<float> got = y.Get<float>();
      ExpectProduct(got, y_stride, x, *plain, 0, Tolerance(DecoderId::kAffineSplit, false, kK),
                    what);
      if (path != decode::VectorPath::kAutoRows) {
        const std::uint64_t r = rows - 1;
        Inputs one;
        one.rows = 1;
        one.stride = x.stride;
        one.host.assign(x.row(r), x.row(r) + x.stride);
        one.device = std::make_unique<Buffer>(one.host);
        const Buffer alone(y_stride * sizeof(float));
        const std::uint64_t one_scratch_bytes =
            decode::AffineVectorScratch(plain->format, kK, 1, false);
        const Buffer one_scratch(std::max<std::uint64_t>(one_scratch_bytes, 16));
        ASSERT_TRUE(decode::RunVector({.weight = plain->weight(),
                                       .first = kFirst,
                                       .outputs = kVecOutputs,
                                       .x = one.device->as<float>(),
                                       .rows = 1,
                                       .x_stride = one.stride,
                                       .y = alone.as<float>(),
                                       .y_stride = y_stride,
                                       .scratch = one_scratch.as<void>(),
                                       .scratch_bytes = one_scratch_bytes,
                                       .vector_path = path},
                                      nullptr)
                        .has_value());
        const std::vector<float> single = alone.Get<float>();
        for (std::uint64_t j = 0; j < kVecOutputs; ++j) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(single[j]),
                    std::bit_cast<std::uint32_t>(got[(r * y_stride) + j]))
              << "output " << j;
        }
      }
    }

    const std::uint64_t glu_scratch_bytes =
        decode::AffineVectorScratch(gate->format, kK, rows, true);
    const Buffer glu_scratch(std::max<std::uint64_t>(glu_scratch_bytes, 16));
    for (const ir::GluKind kind : {ir::GluKind::kGeGluTanh, ir::GluKind::kSwiGlu}) {
      for (const auto path :
           {decode::VectorPath::kAutoRows, decode::VectorPath::kAuto, decode::VectorPath::kTiles}) {
        const std::string what = std::format("ct32 glu kind {} rows {} path {}",
                                             static_cast<int>(kind), rows, static_cast<int>(path));
        SCOPED_TRACE(what);
        const std::uint64_t y_stride = kGluN;
        const Buffer y(rows * y_stride * sizeof(float));
        const ir::GluParams glu{.kind = kind};
        const auto ran = decode::RunVectorGlu({.gate = gate->weight(),
                                               .gate_first = 0,
                                               .up = up->weight(),
                                               .up_first = 0,
                                               .outputs = kGluN,
                                               .glu = glu,
                                               .x = x.device->as<float>(),
                                               .rows = rows,
                                               .x_stride = x.stride,
                                               .y = y.as<float>(),
                                               .y_stride = y_stride,
                                               .scratch = glu_scratch.as<void>(),
                                               .scratch_bytes = glu_scratch_bytes,
                                               .vector_path = path},
                                              nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        const std::vector<float> got = y.Get<float>();
        ExpectGlu(got, y_stride, x, *gate, 0, DecoderId::kAffineSplit, *up, 0,
                  DecoderId::kAffineSplit, kGluN, glu, what);
        if (path != decode::VectorPath::kAutoRows) {
          const std::uint64_t r = rows - 1;
          Inputs one;
          one.rows = 1;
          one.stride = x.stride;
          one.host.assign(x.row(r), x.row(r) + x.stride);
          one.device = std::make_unique<Buffer>(one.host);
          const Buffer alone(y_stride * sizeof(float));
          const std::uint64_t one_scratch_bytes =
              decode::AffineVectorScratch(gate->format, kK, 1, true);
          const Buffer one_scratch(std::max<std::uint64_t>(one_scratch_bytes, 16));
          ASSERT_TRUE(decode::RunVectorGlu({.gate = gate->weight(),
                                            .gate_first = 0,
                                            .up = up->weight(),
                                            .up_first = 0,
                                            .outputs = kGluN,
                                            .glu = glu,
                                            .x = one.device->as<float>(),
                                            .rows = 1,
                                            .x_stride = one.stride,
                                            .y = alone.as<float>(),
                                            .y_stride = y_stride,
                                            .scratch = one_scratch.as<void>(),
                                            .scratch_bytes = one_scratch_bytes,
                                            .vector_path = path},
                                           nullptr)
                          .has_value());
          const std::vector<float> single = alone.Get<float>();
          for (std::uint64_t j = 0; j < kGluN; ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(single[j]),
                      std::bit_cast<std::uint32_t>(got[(r * y_stride) + j]))
                << "output " << j;
          }
        }
      }
    }
  }
}

// The tensor-core form over inputs of any F32 range (F11-2b): F16 tiles
// scale each input row by a power of two, so values at and past F16's
// largest (65504; 65520 rounds to inf) and far below its smallest normal
// keep the F32 vector bound. Rows: N(0, 1); the same with outliers at and
// past 65504; N(0, 1) times 2^20; times 2^-40; then N(0, 1) to 16 rows.
// The scaled rows' outputs are row 0's times the same power of two, bit for
// bit (their scaled inputs are row 0's), and every row's equal its one-row
// product's. The GLU's up reads its own scaled input when act-order
// gathers one.
TEST_F(DecodeGpuTest, AffineVectorTilesKeepTheF32InputRange) {
  constexpr std::uint64_t kK = 4096;
  constexpr std::uint64_t kRangeRows = 16;
  const auto make_inputs = [&] {
    Inputs x = MakeInputs(kRangeRows, kK, rng_);
    float* r1 = x.host.data() + x.stride;
    const float outliers[] = {65504.0f, -65504.0f, 65519.0f, 65520.0f, -70000.0f, 1.0e6f, 3.0e7f};
    for (std::size_t i = 0; i < std::size(outliers); ++i) r1[(i * 577) + 3] = outliers[i];
    for (std::uint64_t i = 0; i < kK; ++i) {
      x.host[(2 * x.stride) + i] = std::ldexp(x.host[i], 20);
      x.host[(3 * x.stride) + i] = std::ldexp(x.host[i], -40);
    }
    x.device = std::make_unique<Buffer>(x.host);
    return x;
  };
  const auto expect_scaled = [&](const std::vector<float>& y, std::uint64_t y_stride,
                                 std::uint64_t outputs) {
    for (std::uint64_t j = 0; j < outputs; ++j) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(y[(2 * y_stride) + j]),
                std::bit_cast<std::uint32_t>(std::ldexp(y[j], 20)))
          << "x 2^20, output " << j;
      ASSERT_EQ(std::bit_cast<std::uint32_t>(y[(3 * y_stride) + j]),
                std::bit_cast<std::uint32_t>(std::ldexp(y[j], -40)))
          << "x 2^-40, output " << j;
    }
  };
  const auto one_row = [](const Inputs& x, std::uint64_t r) {
    Inputs one;
    one.rows = 1;
    one.stride = x.stride;
    one.host.assign(x.row(r), x.row(r) + x.stride);
    one.device = std::make_unique<Buffer>(one.host);
    return one;
  };
  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{128}}) {
      for (const int form : {0, 1, 2}) {  // biases in F16, zero points in F16, biases in BF16
        const auto make = [&] {
          HostWeight host = MakeWeight(id, kK, kN, 1, rng_, true, 2, 128, 128, form == 1, group);
          if (form != 2) {
            host.format.params.scale = format::AffineScale::kF16;
            host.format.params.f16_activations = true;
          }
          return Upload(host);
        };
        const std::string what =
            std::format("{} group {} form {}", decode::DecoderName(id), group, form);
        SCOPED_TRACE(what);
        const Inputs x = make_inputs();
        const auto w = make();
        {
          const std::uint64_t y_stride = kOutputs + 1;
          const Buffer y(kRangeRows * y_stride * sizeof(float));
          ASSERT_TRUE(
              RunProduct(decode::Template::kVector, *w, x, y, y_stride, decode::VectorPath::kTiles)
                  .has_value());
          const std::vector<float> got = y.Get<float>();
          const double worst =
              ExpectProduct(got, y_stride, x, *w, 0, Tolerance(id, false, kK), what);
          expect_scaled(got, y_stride, kOutputs);
          for (std::uint64_t r = 0; r < kRangeRows; ++r) {
            const Inputs one = one_row(x, r);
            const Buffer alone(y_stride * sizeof(float));
            ASSERT_TRUE(RunProduct(decode::Template::kVector, *w, one, alone, y_stride,
                                   decode::VectorPath::kTiles)
                            .has_value());
            const std::vector<float> a = alone.Get<float>();
            for (std::uint64_t j = 0; j < kOutputs; ++j)
              ASSERT_EQ(std::bit_cast<std::uint32_t>(a[j]),
                        std::bit_cast<std::uint32_t>(got[(r * y_stride) + j]))
                  << "row " << r << " output " << j;
          }
          std::printf("vector range.%s group %u form %d: largest error %.3f of its bound\n",
                      std::string(decode::DecoderName(id)).c_str(), group, form, worst);
        }
        // The GLU over the same rows, its outputs within the GLU bound.
        const auto gate = make();
        const auto up = make();
        constexpr std::uint64_t kGluOutputs = 100;
        const ir::GluParams glu{.kind = ir::GluKind::kSwiGlu};
        const std::uint64_t y_stride = kGluOutputs + 2;
        const Buffer y(kRangeRows * y_stride * sizeof(float));
        const decode::GluProduct p{.gate = gate->weight(),
                                   .gate_first = 4,
                                   .up = up->weight(),
                                   .up_first = 10,
                                   .outputs = kGluOutputs,
                                   .glu = glu,
                                   .x = x.device->as<float>(),
                                   .rows = x.rows,
                                   .x_stride = x.stride,
                                   .y = y.as<float>(),
                                   .y_stride = y_stride,
                                   .scratch = gate->scratch_ptr(),
                                   .scratch_bytes = gate->scratch_bytes,
                                   .vector_path = decode::VectorPath::kTiles};
        const auto ran = decode::RunVectorGlu(p, nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ExpectGlu(y.Get<float>(), y_stride, x, *gate, 4, id, *up, 10, id, kGluOutputs, glu,
                  what + " glu");
      }
    }
  }
}

// Six experts, each its own allocation; every token routed to two.
TEST_F(DecodeGpuTest, GroupedProductsOfEveryDecoder) {
  constexpr std::uint64_t kExperts = 6;
  constexpr std::uint64_t kUsed = 2;
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    const std::uint64_t k = KFor(id);
    std::vector<std::unique_ptr<DeviceWeight>> experts;
    std::vector<decode::Operand> operands;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      experts.push_back(Upload(MakeWeight(id, k, kN, 1, rng_)));
      const auto op = decode::OperandOf(experts.back()->weight());
      ASSERT_TRUE(op.has_value()) << op.error();
      operands.push_back(*op);
    }
    const Buffer table(operands);
    for (const std::uint64_t tokens : kRows) {
      const std::string what = std::format("grouped.{} tokens {}", decode::DecoderName(id), tokens);
      SCOPED_TRACE(what);
      // Each token's experts, then the pairs sorted by expert.
      std::vector<std::array<std::uint64_t, kUsed>> routes(tokens);
      for (auto& r : routes) {
        r[0] = rng_() % kExperts;
        r[1] = (r[0] + 1 + (rng_() % (kExperts - 1))) % kExperts;
      }
      std::vector<std::int32_t> offsets(kExperts + 1, 0);
      std::vector<std::int32_t> pair_rows;
      std::vector<std::int32_t> pair_out;
      for (std::uint64_t e = 0; e < kExperts; ++e) {
        offsets[e] = static_cast<std::int32_t>(pair_rows.size());
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t s = 0; s < kUsed; ++s) {
            if (routes[t][s] == e) {
              pair_rows.push_back(static_cast<std::int32_t>(t));
              pair_out.push_back(static_cast<std::int32_t>((t * kUsed) + s));
            }
          }
        }
      }
      offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
      const Inputs x = MakeInputs(tokens, k, rng_);
      const std::uint64_t y_stride = kOutputs + 3;
      const std::uint64_t y_rows = tokens * kUsed;
      const Buffer y(y_rows * y_stride * sizeof(float));
      const Buffer d_offsets(offsets);
      const Buffer d_rows(pair_rows);
      const Buffer d_out(pair_out);
      // The tiles, then (Q35-C9) the vector form at up to 4 tokens: the
      // vector products' F32 tolerance, and each pair's outputs equal to its
      // expert's own vector product over its row alone (a pair's sums never
      // depend on its expert's other pairs).
      for (const bool vector : {false, true}) {
        if (vector && tokens > 4) continue;
        SCOPED_TRACE(vector ? "vector form" : "tiles");
        y.Fill(0);
        const decode::GroupedProduct p{.format = experts[0]->format,
                                       .experts = table.as<decode::Operand>(),
                                       .experts_count = kExperts,
                                       .first = kFirst,
                                       .outputs = kOutputs,
                                       .offsets = d_offsets.as<std::int32_t>(),
                                       .pair_rows = d_rows.as<std::int32_t>(),
                                       .pair_out = d_out.as<std::int32_t>(),
                                       .pairs = pair_rows.size(),
                                       .x = x.device->as<float>(),
                                       .x_rows = tokens,
                                       .x_stride = x.stride,
                                       .y = y.as<float>(),
                                       .y_rows = y_rows,
                                       .y_stride = y_stride,
                                       .rows_hint = vector ? tokens : pair_rows.size() / kExperts,
                                       .force_vector = vector,
                                       .scratch = experts[0]->scratch_ptr(),
                                       .scratch_bytes = experts[0]->scratch_bytes};
        const auto ran = decode::RunGrouped(p, nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        const std::vector<float> got = y.Get<float>();
        const double tolerance = Tolerance(id, !vector, k);
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t s = 0; s < kUsed; ++s) {
            const DeviceWeight& w = *experts[routes[t][s]];
            for (std::uint64_t j = 0; j < kOutputs; ++j) {
              const Dot d = DotOf(w.row(0, kFirst + j), x.row(t), k);
              const double value = got[(((t * kUsed) + s) * y_stride) + j];
              ASSERT_LE(std::abs(value - d.sum), Bound(d, tolerance))
                  << "token " << t << " slot " << s << " output " << j;
            }
          }
        }
        if (!vector) {
          // Q35PF: at 64-row tiles GroupedPipeKernel (form 2) and TileKernel
          // (form 1) give the same bits for every output (the default picks
          // by device and decoder, launch.h PipeTaken), whatever an expert's pairs.
          if (p.rows_hint <= 16) continue;
          std::vector<std::vector<float>> forms;
          for (const std::uint8_t form : {std::uint8_t{1}, std::uint8_t{2}}) {
            y.Fill(0);
            auto f = p;
            f.tile_form = form;
            const auto r = decode::RunGrouped(f, nullptr);
            ASSERT_TRUE(r.has_value()) << r.error();
            forms.push_back(y.Get<float>());
          }
          ASSERT_EQ(forms[0].size(), forms[1].size());
          for (std::size_t i = 0; i < forms[0].size(); ++i)
            ASSERT_EQ(std::bit_cast<std::uint32_t>(forms[0][i]),
                      std::bit_cast<std::uint32_t>(forms[1][i]))
                << "element " << i;
          for (std::size_t i = 0; i < got.size(); ++i)
            ASSERT_EQ(std::bit_cast<std::uint32_t>(forms[1][i]),
                      std::bit_cast<std::uint32_t>(got[i]))
                << "default form, element " << i;
          // Q35FUSE: the fused grouped GLU over this gate and an up table (the
          // same experts, each slot the next expert's), against the two
          // products' outputs and SwiGLU (GGML's fast-math exp and division:
          // a few ulps of the exact value); rows past the outputs untouched.
          if (!decode::DecoderHasMma(id) || id == DecoderId::kAffinePermuted ||
              p.rows_hint < decode::kGroupedGluMinRows)
            continue;
          std::vector<decode::Operand> up_ops(kExperts);
          for (std::uint64_t e = 0; e < kExperts; ++e) up_ops[e] = operands[(e + 1) % kExperts];
          const Buffer up_table(up_ops);
          y.Fill(0);
          auto u = p;
          u.experts = up_table.as<decode::Operand>();
          u.tile_form = 2;
          const auto ur = decode::RunGrouped(u, nullptr);
          ASSERT_TRUE(ur.has_value()) << ur.error();
          const std::vector<float> ups = y.Get<float>();
          y.Fill(0x7f);
          auto f = p;
          f.up_experts = up_table.as<decode::Operand>();
          f.up_format = p.format;
          const auto fr = decode::RunGroupedGlu(f, nullptr);
          ASSERT_TRUE(fr.has_value()) << fr.error();
          const std::vector<float> fused = y.Get<float>();
          const std::vector<float> fill = [&] {
            y.Fill(0x7f);
            return y.Get<float>();
          }();
          for (std::uint64_t r = 0; r < y_rows; ++r) {
            for (std::uint64_t j = 0; j < y_stride; ++j) {
              const std::size_t i = (r * y_stride) + j;
              if (j >= kOutputs) {
                ASSERT_EQ(std::bit_cast<std::uint32_t>(fused[i]),
                          std::bit_cast<std::uint32_t>(fill[i]))
                    << "row " << r << " column " << j << " past the outputs";
                continue;
              }
              const double g = got[i];
              const double want = g / (1.0 + std::exp(-g)) * ups[i];
              ASSERT_LE(std::abs(fused[i] - want), (1e-5 * std::abs(want)) + 1e-30)
                  << "row " << r << " output " << j << " gate " << g << " up " << ups[i];
            }
          }
          continue;
        }
        // Each pair alone in its expert's worklist (one pair, one launch).
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t s = 0; s < kUsed; ++s) {
            const std::uint64_t e = routes[t][s];
            std::vector<std::int32_t> one_offsets(kExperts + 1, 0);
            for (std::uint64_t f = e + 1; f <= kExperts; ++f) one_offsets[f] = 1;
            const Buffer o_offsets(one_offsets);
            const Buffer o_rows(std::vector<std::int32_t>{static_cast<std::int32_t>(t)});
            const Buffer o_out(std::vector<std::int32_t>{0});
            const Buffer alone(y_stride * sizeof(float));
            auto q = p;
            q.offsets = o_offsets.as<std::int32_t>();
            q.pair_rows = o_rows.as<std::int32_t>();
            q.pair_out = o_out.as<std::int32_t>();
            q.pairs = 1;
            q.y = alone.as<float>();
            q.y_rows = 1;
            q.rows_hint = 1;
            const auto one = decode::RunGrouped(q, nullptr);
            ASSERT_TRUE(one.has_value()) << one.error();
            const std::vector<float> want = alone.Get<float>();
            for (std::uint64_t j = 0; j < kOutputs; ++j)
              ASSERT_EQ(got[(((t * kUsed) + s) * y_stride) + j], want[j])
                  << "token " << t << " slot " << s << " output " << j;
          }
        }
      }
    }
  }
}

// Resident experts at one pitch (one stacked weight): the device builds the
// worklist from the router's IDs (grouped_route.h) and the grouped product
// reads it; IDs outside the experts drop their pairs. Every routed slot's
// output against the reference, inputs a row a token and a row a slot.
// The route's compaction past one expert a thread (each thread a run of
// experts, scanned over the block): groups in ascending expert order, each
// its expert's pointer, runs in order, every routed pair in its run.
TEST_F(DecodeGpuTest, ResidentRoutesCompactManyExpertsInOrder) {
  for (const std::uint32_t experts : {1500U, 4096U}) {
    SCOPED_TRACE(experts);
    constexpr std::uint32_t kUsed = 8, kTokens = 300;
    const std::uint32_t pairs = kUsed * kTokens;
    std::vector<std::int32_t> ids(pairs);
    for (auto& i : ids) i = static_cast<std::int32_t>(rng_() % (experts + 2)) - 1;
    const std::uint32_t groups = std::min(pairs, experts);
    const Buffer d_ids(ids);
    const Buffer table(groups * sizeof(decode::Operand));
    const Buffer offsets((groups + 1) * sizeof(std::int32_t));
    const Buffer rows(pairs * sizeof(std::int32_t));
    const Buffer out_rows(pairs * sizeof(std::int32_t));
    decode::Operand first{};
    first.data = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{1} << 20U);
    first.input_order = reinterpret_cast<const std::uint32_t*>(std::uintptr_t{1} << 30U);
    first.k = 64;
    const decode::ResidentRoute route{.first = first,
                                      .data_pitch = 256,
                                      .input_order_pitch = 64 * 4,  // each expert its own order
                                      .experts = experts,
                                      .ids = d_ids.as<std::int32_t>(),
                                      .ids_stride = kUsed,
                                      .used = kUsed,
                                      .tokens = kTokens,
                                      .groups = groups,
                                      .descriptors = table.as<decode::Operand>(),
                                      .offsets = offsets.as<std::int32_t>(),
                                      .pair_rows = rows.as<std::int32_t>(),
                                      .pair_out = out_rows.as<std::int32_t>()};
    ASSERT_TRUE(decode::PrepareResidentRoute(route, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<std::uint32_t> count(experts, 0);
    for (const auto e : ids)
      if (e >= 0 && static_cast<std::uint32_t>(e) < experts) ++count[static_cast<std::size_t>(e)];
    const auto got_table = table.Get<decode::Operand>();
    const auto got_offsets = offsets.Get<std::int32_t>();
    const auto got_out = out_rows.Get<std::int32_t>();
    std::uint32_t c = 0;
    std::int32_t at = 0;
    for (std::uint32_t e = 0; e < experts; ++e) {
      if (count[e] == 0) continue;
      ASSERT_EQ(got_offsets[c], at) << e;
      ASSERT_EQ(reinterpret_cast<std::uintptr_t>(got_table[c].data),
                (std::uintptr_t{1} << 20U) + (std::uintptr_t{e} * 256))
          << e;
      ASSERT_EQ(reinterpret_cast<std::uintptr_t>(got_table[c].input_order),
                (std::uintptr_t{1} << 30U) + (std::uintptr_t{e} * 64 * 4))
          << e;
      for (std::uint32_t i = 0; i < count[e]; ++i)
        ASSERT_EQ(ids[static_cast<std::size_t>(got_out[static_cast<std::size_t>(at) + i])],
                  static_cast<std::int32_t>(e));
      at += static_cast<std::int32_t>(count[e]);
      ++c;
    }
    for (; c <= groups; ++c) ASSERT_EQ(got_offsets[c], at) << c;
  }
}

TEST_F(DecodeGpuTest, ResidentRoutesBuildTheirWorklistOnTheDevice) {
  constexpr std::uint64_t kExperts = 7;
  constexpr std::uint64_t kUsed = 3;
  // The scale-atom tables are the importer's relaid-out experts.
  for (const DecoderId id :
       {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms, DecoderId::kAffineSplit,
        DecoderId::kAffinePermuted, DecoderId::kBf16Dense, DecoderId::kMxfp8Split,
        DecoderId::kQ1_0Blocks, DecoderId::kIq1MBlocks, DecoderId::kFp8ScaledSplit,
        DecoderId::kTq1_0Blocks, DecoderId::kTq2_0Blocks, DecoderId::kQ8_1Blocks,
        DecoderId::kQ8_KBlocks}) {
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, kExperts, rng_));
    std::vector<decode::Operand> operands;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      const auto op = decode::OperandOf(w->weight(e));
      ASSERT_TRUE(op.has_value()) << op.error();
      operands.push_back(*op);
    }
    const auto pitch = [&](auto member) -> std::uint64_t {
      const auto a = reinterpret_cast<std::uintptr_t>(operands[0].*member);
      const auto b = reinterpret_cast<std::uintptr_t>(operands[1].*member);
      return a == 0 ? 0 : b - a;
    };
    auto one = w->format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;
    for (const bool per_slot : {false, true}) {
      for (const std::uint64_t tokens : {1ULL, 3ULL, 64ULL, 517ULL}) {
        const std::string what = std::format("resident.{} tokens {} {}", decode::DecoderName(id),
                                             tokens, per_slot ? "a row a slot" : "a row a token");
        SCOPED_TRACE(what);
        std::vector<std::int32_t> ids(tokens * kUsed);
        for (auto& i : ids) {
          // Mostly in range; some one past the experts, some negative.
          i = static_cast<std::int32_t>(rng_() % (kExperts + 1));
          if (rng_() % 9 == 0) i = -1;
        }
        const std::uint64_t pairs = tokens * kUsed;
        const std::uint64_t groups = std::min(pairs, kExperts);
        const Inputs x = MakeInputs(per_slot ? pairs : tokens, k, rng_);
        const Buffer d_ids(ids);
        const Buffer table(groups * sizeof(decode::Operand));
        const Buffer offsets((groups + 1) * sizeof(std::int32_t));
        const Buffer rows(pairs * sizeof(std::int32_t));
        const Buffer out_rows(pairs * sizeof(std::int32_t));
        const std::uint64_t y_stride = kOutputs + 3;
        const Buffer y(pairs * y_stride * sizeof(float));
        y.Fill(0xFF);
        const decode::ResidentRoute route{
            .first = operands[0],
            .data_pitch = pitch(&decode::Operand::data),
            .scales_pitch = pitch(&decode::Operand::scales),
            .tensor_scale_pitch = pitch(&decode::Operand::tensor_scale),
            .biases_pitch = pitch(&decode::Operand::biases),
            .input_order_pitch = pitch(&decode::Operand::input_order),
            .experts = kExperts,
            .ids = d_ids.as<std::int32_t>(),
            .ids_stride = kUsed,
            .used = kUsed,
            .tokens = static_cast<std::uint32_t>(tokens),
            .per_slot_input = per_slot,
            .groups = static_cast<std::uint32_t>(groups),
            .descriptors = table.as<decode::Operand>(),
            .offsets = offsets.as<std::int32_t>(),
            .pair_rows = rows.as<std::int32_t>(),
            .pair_out = out_rows.as<std::int32_t>(),
            .y = y.as<float>(),
            .y_stride = y_stride,
            .y_outputs = kOutputs};
        ASSERT_TRUE(decode::PrepareResidentRoute(route, nullptr).has_value());
        const auto ran = decode::RunGrouped({.format = one,
                                             .experts = table.as<decode::Operand>(),
                                             .experts_count = groups,
                                             .first = kFirst,
                                             .outputs = kOutputs,
                                             .offsets = offsets.as<std::int32_t>(),
                                             .pair_rows = rows.as<std::int32_t>(),
                                             .pair_out = out_rows.as<std::int32_t>(),
                                             .pairs = pairs,
                                             .x = x.device->as<float>(),
                                             .x_rows = per_slot ? pairs : tokens,
                                             .x_stride = x.stride,
                                             .y = y.as<float>(),
                                             .y_rows = pairs,
                                             .y_stride = y_stride,
                                             .rows_hint = tokens,
                                             .scratch = w->scratch_ptr(),
                                             .scratch_bytes = w->scratch_bytes},
                                            nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        const std::vector<float> got = y.Get<float>();
        const double tolerance = Tolerance(id, true, k);
        for (std::uint64_t p = 0; p < pairs; ++p) {
          const std::int32_t e = ids[p];
          if (e < 0 || static_cast<std::uint64_t>(e) >= kExperts) {
            // A dropped pair's row reads as zeros.
            for (std::uint64_t j = 0; j < kOutputs; ++j)
              ASSERT_EQ(got[(p * y_stride) + j], 0.0F) << "dropped pair " << p << " output " << j;
            continue;
          }
          const float* input = x.row(per_slot ? p : p / kUsed);
          for (std::uint64_t j = 0; j < kOutputs; ++j) {
            const Dot d = DotOf(w->row(static_cast<std::uint64_t>(e), kFirst + j), input, k);
            const double value = got[(p * y_stride) + j];
            ASSERT_LE(std::abs(value - d.sum), Bound(d, tolerance))
                << "pair " << p << " output " << j;
          }
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, RowsGatherExactly) {
  for (const DecoderId id : kDecoders) {
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, 1, rng_));
    for (const std::uint64_t count : kRows) {
      SCOPED_TRACE(std::format("rows.{} count {}", decode::DecoderName(id), count));
      std::vector<std::int32_t> ids(count);
      for (std::int32_t& i : ids) {
        i = static_cast<std::int32_t>(rng_() % kN);
      }
      const Buffer d_ids(ids);
      const std::uint64_t stride = k + 3;
      const Buffer out(count * stride * sizeof(float));
      const Buffer bad(sizeof(std::int32_t));
      bad.Fill(0);
      const decode::RowsGather g{.weight = w->weight(),
                                 .ids = d_ids.as<std::int32_t>(),
                                 .count = count,
                                 .out = out.as<float>(),
                                 .out_stride = stride,
                                 .bad = bad.as<std::int32_t>()};
      const auto ran = decode::RunRows(g, nullptr);
      ASSERT_TRUE(ran.has_value()) << ran.error();
      const std::vector<float> got = out.Get<float>();
      for (std::uint64_t i = 0; i < count; ++i) {
        const float* want = w->row(0, static_cast<std::uint64_t>(ids[i]));
        for (std::uint64_t j = 0; j < k; ++j) {
          ASSERT_EQ(std::bit_cast<std::uint32_t>(got[(i * stride) + j]),
                    std::bit_cast<std::uint32_t>(want[j]))
              << "id " << ids[i] << " value " << j;
        }
      }
      EXPECT_EQ(bad.Get<std::int32_t>()[0], 0);
    }
  }
  // An id outside the matrix: zeros, and the flag.
  const auto w = Upload(MakeWeight(DecoderId::kNvfp4Split, 272, kN, 1, rng_));
  const std::vector<std::int32_t> ids = {3, -1, static_cast<std::int32_t>(kN)};
  const Buffer d_ids(ids);
  const Buffer out(3 * 272 * sizeof(float));
  out.Fill(0xFF);
  const Buffer bad(sizeof(std::int32_t));
  bad.Fill(0);
  ASSERT_TRUE(decode::RunRows({.weight = w->weight(),
                               .ids = d_ids.as<std::int32_t>(),
                               .count = 3,
                               .out = out.as<float>(),
                               .out_stride = 272,
                               .bad = bad.as<std::int32_t>()},
                              nullptr)
                  .has_value());
  const std::vector<float> got = out.Get<float>();
  for (std::uint64_t j = 272; j < got.size(); ++j) {
    ASSERT_EQ(got[j], 0.0f) << j;
  }
  EXPECT_EQ(bad.Get<std::int32_t>()[0], 1);
}

TEST_F(DecodeGpuTest, Exl3RingRowsUnrotatedAndRotated) {
  struct Case {
    std::uint64_t k;
    std::uint32_t group;
    std::uint8_t k_bits;
    bool ring_signs;
  };
  const std::array<Case, 2> cases = {{
      {.k = 128, .group = 128, .k_bits = 8, .ring_signs = false},
      {.k = 2048, .group = 256, .k_bits = 6, .ring_signs = true},
  }};
  for (const Case& c : cases) {
    SCOPED_TRACE(
        std::format("k={} group={} bits={} signs={}", c.k, c.group, c.k_bits, c.ring_signs));
    HostWeight host;
    host.format = format::TensorFormat{
        .encoding = Encoding::kExl3Trellis,
        .params = {.k_bits = c.k_bits,
                   .codebook = format::Codebook::kMul1,
                   .group = c.group,
                   .ring_signs = c.ring_signs},
        .layout = Layout::kSplit,
        .shape = format::ShapeOf(std::array<std::uint64_t, 2>{c.k, 16}).value()};
    const auto extents = Checked(format::PartsOf(host.format));
    const std::uint64_t words_per_group =
        1ULL + ((static_cast<std::uint64_t>(c.group) * c.k_bits) / 16ULL);
    for (const format::PartExtent& e : extents.parts()) {
      host.roles.push_back(e.role);
      std::vector<std::byte> bytes(e.bytes);
      if (e.role == PartRole::kCodes) {
        for (std::byte& b : bytes) b = B(static_cast<std::uint8_t>(rng_()));
        for (std::size_t off = 0; off < bytes.size(); off += words_per_group * 2ULL) {
          const std::uint16_t scale = static_cast<std::uint16_t>(0x3400U + (rng_() % 0x0800U));
          std::memcpy(bytes.data() + off, &scale, 2);
        }
      } else {
        for (std::size_t i = 0; i < bytes.size(); i += 2) {
          const std::uint16_t sgn = (rng_() & 1U) != 0 ? 0xBC00U : 0x3C00U;
          std::memcpy(bytes.data() + i, &sgn, 2);
        }
      }
      host.bytes.push_back(std::move(bytes));
    }
    const auto w = Upload(host);
    const std::vector<std::int32_t> ids = {0, 15, 7, -1, 16};
    const Buffer d_ids(ids);
    const std::uint64_t stride = c.k + 3;
    const Buffer out(ids.size() * stride * sizeof(float));
    out.Fill(0xFF);
    const Buffer bad(sizeof(std::int32_t));
    bad.Fill(0);
    const auto ran = decode::RunRows({.weight = w->weight(),
                                      .ids = d_ids.as<std::int32_t>(),
                                      .count = ids.size(),
                                      .out = out.as<float>(),
                                      .out_stride = stride,
                                      .bad = bad.as<std::int32_t>()},
                                     nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    const std::vector<float> got = out.Get<float>();
    for (std::size_t i = 0; i < 3; ++i) {
      const float* want = w->row(0, static_cast<std::uint64_t>(ids[i]));
      for (std::uint64_t j = 0; j < c.k; ++j) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got[(i * stride) + j]),
                  std::bit_cast<std::uint32_t>(want[j]))
            << "row " << i << " col " << j;
      }
    }
    for (std::size_t i = 3; i < 5; ++i) {
      for (std::uint64_t j = 0; j < c.k; ++j) {
        ASSERT_EQ(got[(i * stride) + j], 0.0f) << "oob row " << i << " col " << j;
      }
    }
    EXPECT_EQ(bad.Get<std::int32_t>()[0], 1);

    // Non-rows products refuse cleanly rather than dereferencing a null launcher.
    const Inputs x = MakeInputs(1, c.k, rng_);
    const Buffer y(16 * sizeof(float));
    EXPECT_FALSE(decode::RunVector({.weight = w->weight(),
                                    .first = 0,
                                    .outputs = 16,
                                    .x = x.device->as<float>(),
                                    .rows = 1,
                                    .x_stride = x.stride,
                                    .y = y.as<float>(),
                                    .y_stride = 16},
                                   nullptr)
                     .has_value());
  }
}

// A corrupt act-order input order (entries past K, which the importer never writes) gives
// wrong values, never an access outside the input row or the gathered row: a product's input
// gather reads 0 for an out-of-range entry and the row gather drops it (D-133).
TEST_F(DecodeGpuTest, PermutedOrdersPastKStayInsideTheirRows) {
  constexpr std::uint64_t k = 256 + 32;
  HostWeight host = MakeWeight(DecoderId::kAffinePermuted, k, kN, 1, rng_);
  const auto at = static_cast<std::size_t>(std::ranges::find(host.roles, PartRole::kInputOrder) -
                                           host.roles.begin());
  ASSERT_LT(at, host.roles.size());
  // Every entry past K, the largest first.
  for (std::uint64_t i = 0; i < k; ++i) {
    const std::uint32_t bad = i == 0 ? 0xFFFFFFFFU : static_cast<std::uint32_t>(k + i);
    std::memcpy(host.bytes[at].data() + (4 * i), &bad, 4);
  }
  std::vector<decode::DevicePart> parts;
  std::vector<std::unique_ptr<Buffer>> held;
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    held.push_back(std::make_unique<Buffer>(host.bytes[i]));
    parts.push_back(
        {.role = host.roles[i], .address = held.back()->as<void>(), .bytes = host.bytes[i].size()});
  }
  const decode::Weight w{.format = host.format, .parts = parts};
  for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{64}}) {
    const Inputs x = MakeInputs(rows, k, rng_);
    const Buffer y(rows * kN * sizeof(float));
    const Buffer scratch(decode::PermutedProductScratch(k, rows));
    const decode::Product p{.weight = w,
                            .outputs = kN,
                            .x = x.device->as<float>(),
                            .rows = rows,
                            .x_stride = x.stride,
                            .y = y.as<float>(),
                            .y_stride = kN,
                            .scratch = scratch.as<void>(),
                            .scratch_bytes = decode::PermutedProductScratch(k, rows)};
    // Without its scratch the product is refused, with nothing queued.
    decode::Product bare = p;
    bare.scratch = nullptr;
    EXPECT_TRUE(Failed(decode::RunVector(bare, nullptr)).has_value());
    const auto ran = rows <= 16 ? decode::RunVector(p, nullptr)
                                : decode::RunMatrix(p, decode::MatrixPath::kMma, nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (const float v : y.Get<float>()) EXPECT_EQ(v, 0.0f);  // every input read as 0
  }
  // The row gather writes nothing: the guard bytes past each row stay.
  const std::vector<std::int32_t> ids = {0, 7};
  const Buffer d_ids(ids);
  const Buffer out(2 * (k + 16) * sizeof(float));
  out.Fill(0x7F);
  ASSERT_TRUE(decode::RunRows({.weight = w,
                               .ids = d_ids.as<std::int32_t>(),
                               .count = 2,
                               .out = out.as<float>(),
                               .out_stride = k + 16},
                              nullptr)
                  .has_value());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (const float v : out.Get<float>()) EXPECT_EQ(std::bit_cast<std::uint32_t>(v), 0x7F7F7F7FU);
}

TEST_F(DecodeGpuTest, RefusesWhatTheDecodersCannotRead) {
  const auto w = Upload(MakeWeight(DecoderId::kMxfp8Split, 288, kN, 1, rng_));
  const Inputs x = MakeInputs(1, 288, rng_);
  const Buffer y(kN * sizeof(float));
  decode::Product p{.weight = w->weight(),
                    .first = 0,
                    .outputs = kN,
                    .x = x.device->as<float>(),
                    .rows = 1,
                    .x_stride = x.stride,
                    .y = y.as<float>(),
                    .y_stride = kN};
  ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());

  // Q4_0 is served by GGML, rather than a decoder in this module.
  TensorFormat unsupported = w->format;
  unsupported.encoding = Encoding::kQ4_0;
  unsupported.layout = Layout::kGgmlBlocks;
  EXPECT_FALSE(decode::DecoderOf(unsupported).has_value());
  EXPECT_TRUE(Failed(decode::OperandOf({.format = unsupported, .parts = w->parts})).has_value());
  // Act-order affine weights (kPermutedSplit) take their own decoder, which
  // needs the input order part (here missing: w's parts are kSplit's).
  TensorFormat permuted{
      .encoding = Encoding::kAffine,
      .params = {.bits = 4, .group = 32, .scale = format::AffineScale::kF16, .zero_point = true},
      .layout = Layout::kPermutedSplit,
      .shape = {.ne = {256, 64, 1, 1}, .rank = 2}};
  EXPECT_EQ(decode::DecoderOf(permuted), DecoderId::kAffinePermuted);
  EXPECT_TRUE(Failed(decode::OperandOf({.format = permuted, .parts = w->parts})).has_value());
  // A part missing, short, or given twice; a matrix past the format's.
  std::vector<decode::DevicePart> parts = w->parts;
  EXPECT_TRUE(Failed(decode::OperandOf({.format = w->format, .parts = std::span(parts).first(1)}))
                  .has_value());
  parts[1].bytes -= 1;
  EXPECT_TRUE(Failed(decode::OperandOf({.format = w->format, .parts = parts})).has_value());
  parts[1] = parts[0];
  EXPECT_TRUE(Failed(decode::OperandOf({.format = w->format, .parts = parts})).has_value());
  EXPECT_TRUE(
      Failed(decode::OperandOf({.format = w->format, .parts = w->parts, .matrix = 1})).has_value());
  // Misaligned codes.
  parts = w->parts;
  parts[0].address = static_cast<const std::byte*>(parts[0].address) + 8;
  EXPECT_TRUE(Failed(decode::OperandOf({.format = w->format, .parts = parts})).has_value());
  // Rows past the vector template's, outputs past the matrix, a
  // misaligned input or a short stride.
  decode::Product bad = p;
  bad.rows = 17;
  bad.x_stride = 300;
  EXPECT_TRUE(Failed(decode::RunVector(bad, nullptr)).has_value());
  bad = p;
  bad.first = 1;
  EXPECT_TRUE(Failed(decode::RunVector(bad, nullptr)).has_value());
  EXPECT_TRUE(Failed(decode::RunMatrix(bad, decode::MatrixPath::kMma, nullptr)).has_value());
  bad = p;
  bad.x = x.device->as<float>() + 1;
  EXPECT_TRUE(Failed(decode::RunMatrix(bad, decode::MatrixPath::kFma, nullptr)).has_value());
  bad = p;
  bad.rows = 2;
  bad.x_stride = 284;
  EXPECT_TRUE(Failed(decode::RunMatrix(bad, decode::MatrixPath::kMma, nullptr)).has_value());
  // A GLU of different K, or of a pair with no instantiation.
  const auto other = Upload(MakeWeight(DecoderId::kBf16Dense, 272, kN, 1, rng_));
  decode::GluProduct glu{.gate = w->weight(),
                         .up = other->weight(),
                         .outputs = 8,
                         .x = x.device->as<float>(),
                         .rows = 1,
                         .x_stride = x.stride,
                         .y = y.as<float>(),
                         .y_stride = 8};
  EXPECT_TRUE(Failed(decode::RunVectorGlu(glu, nullptr)).has_value());
  const auto f16 = Upload(MakeWeight(DecoderId::kF16Dense, 288, kN, 1, rng_));
  glu.up = f16->weight();
  EXPECT_TRUE(Failed(decode::RunVectorGlu(glu, nullptr)).has_value());
  // A swapped GLU (the caller's to resolve).
  glu.up = w->weight();
  ASSERT_TRUE(decode::RunVectorGlu(glu, nullptr).has_value());
  glu.glu.swapped = true;
  EXPECT_TRUE(Failed(decode::RunVectorGlu(glu, nullptr)).has_value());
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

TEST_F(DecodeGpuTest, DeclarationsBindAndSelect) {
  const std::vector<execution::Implementation> declared = decode::Implementations();
  const auto no_mma = static_cast<std::size_t>(
      std::ranges::count_if(kDecoders, [](DecoderId id) { return !decode::DecoderHasMma(id); }));
  // One sealed Q8 I16 recipe; three prefill dequant GEMMs (F11-2a's affine
  // split and act-order, Q35PF's GGML NVFP4); the affine
  // vector and vector_glu tiles by rows, split and act-order (DevThresh);
  // the block-FP8 prefill GEMM and its fused GLU and residual forms where
  // the build has it (FP8P, XM4), and its preparation and GEMM over
  // prepared rows (XM1); the NVFP4 integer products, vector and
  // vector_glu by split and scale atoms by int8 and FP4 input (XM8c); the
  // NVFP4 W4A4 GEMM, its GLU and residual forms, its preparation and its
  // GEMM over prepared rows where the build has it (NV4P; its GLU form
  // declared since nv4bias); the grouped vector form by rows of each decoder
  // launch.h GroupedVectorRows screened (Q35-C9: affine.split).
  const auto grouped_rows = static_cast<std::size_t>(std::ranges::count_if(
      kDecoders, [](DecoderId id) { return decode::GroupedVectorRows(id, 2048U) != 0; }));
  constexpr std::array<DecoderId, 6> kGroupedGluDecoders = {
      DecoderId::kAffineSplit, DecoderId::kMxfp8Split, DecoderId::kMxfp8Atoms,
      DecoderId::kNvfp4Split,  DecoderId::kNvfp4Atoms, DecoderId::kFp8ScaledSplit};
  const auto grouped_glu_rows = static_cast<std::size_t>(std::ranges::count_if(
      kGroupedGluDecoders, [](DecoderId id) { return decode::GroupedVectorRows(id, 2048U) != 0; }));
  // Base 6 per decoder (minus no_mma), plus:
  // - 7 mixed GLUs + 3 Q8_0 I16 templates (= 10)
  // - 8 dequant GEMMs + 3 dequant GEMM GLUs (affine split/permuted + pre-Ada FP8) + 1 affine
  // dequant GEMM HC-mix
  // - 8 Q1_0/PQ2_0 Q8 dp4a templates (vector_q8, vector_glu_q8, prepare_q8_rows, prepared_q8)
  // - 16 NVFP4 W4A8/W4A4 forms (split/atoms x vector/vector_add/vector_relu2/vector_glu x int8/fp4)
  // - 7 vector_add forms (affine.split.rows + affine.permuted_split.rows + fp8/mxfp8/nvfp4)
  // - 5 vector_relu2 forms (fp8/mxfp8/nvfp4)
  // - 2 vector_multi forms (affine.split.rows, affine.permuted.rows)
  // - 4 affine .rows forms (split/permuted x vector/vector_glu) + 8 NVFP4 .rows forms
  // - 6 grouped_glu + 1 grouped_combine (affine.split) + grouped_rows + grouped_glu_rows
  // - 5 declared W8A8 FP8 forms (dequant_gemm, dequant_gemm_glu, grouped, grouped_glu,
  //   grouped_combine .w8a8)
  // - 2 exact kBf16F32 NVFP4 dequant_gemm_glu forms (split + scale_atoms)
  // - 1 prepared_i16_product_glu form (q8_0.ggml_blocks)
  // - 6 FP8 GEMM forms (when available) + 6 FP4 GEMM forms (when available)
  EXPECT_EQ(declared.size(),
            (kDecoders.size() * 6) - no_mma - 4 + 10 + 8 + 3 + 1 + 8 + 16 + 7 + 5 + 2 + 4 + 8 + 5 +
                2 + 1 + kGroupedGluDecoders.size() + 1 + grouped_rows + grouped_glu_rows +
                (decode::fp8::Available() ? 6 : 0) + (decode::fp4::Available() ? 6 : 0));
  const auto registry = execution::Registry::Create(declared);
  ASSERT_TRUE(registry.has_value()) << registry.error().detail;
  for (const execution::Implementation& impl : declared) {
    const auto bound = decode::Bind(impl);
    ASSERT_TRUE(bound.has_value()) << bound.error();
    EXPECT_EQ(decode::ImplementationName(*bound), impl.name);
    ASSERT_TRUE(impl.capability.has_value());
    // Only the affine prefill GEMM expands (its decoded slices): never at decode rows.
    const bool fp8_gemm = bound->tmpl == decode::Template::kFp8Gemm ||
                          bound->tmpl == decode::Template::kFp8GluGemm ||
                          bound->tmpl == decode::Template::kFp8GemmAdd ||
                          bound->tmpl == decode::Template::kPreparedFp8Gemm;
    // XM1: the GEMM's input quantization alone (no workspace), the GEMM's band.
    if (bound->tmpl == decode::Template::kPrepareFp8Rows) {
      EXPECT_EQ(bound->gate, DecoderId::kFp8ScaledSplit);
      EXPECT_EQ(impl.capability->shape.min_rows, decode::kFp8GemmMinRows);
      EXPECT_EQ(impl.capability->device.min_arch, 0U);
      EXPECT_EQ(impl.capability->device.needs, execution::kHwFp8 | execution::kTma);
      EXPECT_FALSE(impl.capability->row_invariant);
    }
    // NV4P: the W4A4 GEMM's forms, the native rung of llmp.nvfp4.gemm.cutlass
    // (workspace for the quantized input, none for the preparation alone).
    const bool fp4_gemm = bound->tmpl == decode::Template::kFp4Gemm ||
                          bound->tmpl == decode::Template::kFp4GluGemm ||
                          bound->tmpl == decode::Template::kFp4GemmAdd ||
                          bound->tmpl == decode::Template::kPreparedFp4Gemm;
    const bool fp4_form = fp4_gemm || bound->tmpl == decode::Template::kPrepareFp4Rows ||
                          bound->tmpl == decode::Template::kRmsNormPrepareFp4;
    if (fp4_form) {
      EXPECT_EQ(bound->gate, DecoderId::kNvfp4Atoms);
      EXPECT_EQ(impl.capability->device.min_arch, 0U);
      EXPECT_EQ(impl.capability->device.needs,
                execution::kHwFp4 | execution::kBlockScaledMma | execution::kTma);
      EXPECT_FALSE(impl.capability->row_invariant);
      if (bound->tmpl == decode::Template::kFp4GemmAdd) {
        EXPECT_EQ(impl.capability->shape.min_rows, decode::kFp4AddMinRows);
      }
      if (bound->tmpl == decode::Template::kFp4GluGemm) {
        EXPECT_EQ(impl.capability->shape.min_rows, decode::kFp4GluMinRows);
      }
    }
    EXPECT_EQ(impl.capability->expansion,
              bound->tmpl == decode::Template::kDequantGemm ||
                      bound->tmpl == decode::Template::kDequantGemmGlu || fp8_gemm
                  ? execution::Expansion::kTransientWorkspace
                  : execution::Expansion::kNone);
    if (fp8_gemm) {
      EXPECT_EQ(bound->gate, DecoderId::kFp8ScaledSplit);
      EXPECT_EQ(impl.capability->shape.min_rows,
                bound->tmpl == decode::Template::kFp8Gemm ||
                        bound->tmpl == decode::Template::kPreparedFp8Gemm
                    ? decode::kFp8GemmMinRows
                    : (bound->tmpl == decode::Template::kFp8GemmAdd ? decode::kFp8AddMinRows
                                                                    : decode::kFp8FusedMinRows));
      EXPECT_EQ(impl.capability->device.min_arch, 0U);
      EXPECT_EQ(impl.capability->device.needs, execution::kHwFp8 | execution::kTma);
      EXPECT_FALSE(impl.capability->row_invariant);
    }
    // The tiles by rows (DevThresh): affine vector templates only, and the
    // grouped vector form (Q35-C9) of a screened decoder; never in a D-092
    // verify plan.
    if (bound->by_rows) {
      if (bound->tmpl == decode::Template::kGrouped ||
          bound->tmpl == decode::Template::kGroupedGlu) {
        EXPECT_NE(decode::GroupedVectorRows(bound->gate, 2048U), 0U);
      } else {
        const bool nvfp4_rows = bound->gate == decode::DecoderId::kNvfp4Split ||
                                bound->gate == decode::DecoderId::kNvfp4Atoms;
        EXPECT_TRUE(decode::DecoderEncoding(bound->gate) == format::Encoding::kAffine ||
                    nvfp4_rows);
        EXPECT_TRUE(bound->tmpl == decode::Template::kVector ||
                    bound->tmpl == decode::Template::kVectorGlu ||
                    bound->tmpl == decode::Template::kVectorAdd ||
                    bound->tmpl == decode::Template::kVectorRelu2 ||
                    bound->tmpl == decode::Template::kVectorMulti);
        if (nvfp4_rows) {
          EXPECT_EQ(impl.capability->device.min_arch, 0U);
          EXPECT_EQ(impl.capability->device.max_arch, 0xFFFFFFFFU);
          EXPECT_NE(impl.capability->device.needs & execution::kF16Mma, 0U);
          EXPECT_NE(impl.capability->device.forbids & execution::kHwFp4, 0U);
          EXPECT_EQ(impl.capability->shape.min_rows, 2U);
        }
      }
      EXPECT_FALSE(impl.capability->row_invariant);
    }
    if (bound->tmpl == decode::Template::kDequantGemm) {
      EXPECT_TRUE(decode::DecoderEncoding(bound->gate) == format::Encoding::kAffine ||
                  bound->gate == decode::DecoderId::kNvfp4GgmlBlocks ||
                  bound->gate == decode::DecoderId::kNvfp4Split ||
                  bound->gate == decode::DecoderId::kNvfp4Atoms ||
                  bound->gate == decode::DecoderId::kQ1_0Blocks ||
                  bound->gate == decode::DecoderId::kPq2_0Blocks ||
                  bound->gate == decode::DecoderId::kFp8ScaledSplit);
      EXPECT_EQ(impl.capability->shape.min_rows, bound->fp8_w8a8 ? decode::kFp8W8A8MinRows : 1U);
      EXPECT_FALSE(impl.capability->row_invariant);
    }
    EXPECT_EQ(
        impl.capability->rung,
        fp4_form ||
                ((bound->gate == DecoderId::kBf16Dense || bound->gate == DecoderId::kF16Dense) &&
                 (bound->up == DecoderId::kBf16Dense || bound->up == DecoderId::kF16Dense))
            ? execution::Rung::kNative
            : execution::Rung::kOnChipDecode);
  }
  execution::Implementation stale = declared.front();
  stale.variant += " (another)";
  EXPECT_TRUE(Failed(decode::Bind(stale)).value_or("").contains("is not this build's"));
  stale.name = "llmp.decode.vector.unknown.split";
  EXPECT_FALSE(decode::Bind(stale).has_value());

  // A decode-shaped NVFP4 product on this device: the vector template
  // first, then the matrix paths; past 16 rows, no vector template.
  const std::array operands = {
      execution::OperandFormat{
          .operand = 0, .encoding = Encoding::kNvfp4, .layout = Layout::kSplit},
      execution::OperandFormat{.operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense}};
  execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                               .operands = operands,
                               .rows = 1,
                               .k = 2560,
                               .n = 10240,
                               .arch = arch_,
                               .features = execution::kBf16Mma};
  auto names = [&](const std::vector<std::size_t>& indices) {
    std::vector<std::string> out;
    for (const std::size_t i : indices) {
      out.push_back(registry->at(i).name);
    }
    return out;
  };
  EXPECT_EQ(
      names(execution::Candidates(*registry, q)),
      (std::vector<std::string>{"llmp.decode.vector.nvfp4.split", "llmp.decode.matrix.nvfp4.split",
                                "llmp.decode.matrix_fma.nvfp4.split"}));
  q.rows = 512;
  EXPECT_EQ(names(execution::Candidates(*registry, q)),
            (std::vector<std::string>{"llmp.decode.dequant_gemm.nvfp4.split",
                                      "llmp.decode.matrix.nvfp4.split",
                                      "llmp.decode.matrix_fma.nvfp4.split"}));
  q.rows = std::uint64_t{decode::kMaxMatrixRows} + 1;  // past the matrix templates' grid
  EXPECT_TRUE(execution::Candidates(*registry, q).empty());
  {
    // Affine weights (F11-2a): the prefill GEMM first from kDequantGemmMinRows rows,
    // the tiles below it, the vector template at decode rows.
    const std::array affine = {
        execution::OperandFormat{
            .operand = 0, .encoding = Encoding::kAffine, .layout = Layout::kSplit},
        execution::OperandFormat{
            .operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense}};
    execution::CapabilityQuery a = q;
    a.operands = affine;
    a.k = 8192;
    a.n = 1024;
    a.rows = 512;
    EXPECT_EQ(names(execution::Candidates(*registry, a)),
              (std::vector<std::string>{"llmp.decode.dequant_gemm.affine.split",
                                        "llmp.decode.matrix.affine.split",
                                        "llmp.decode.matrix_fma.affine.split"}));
    a.rows = decode::kDequantGemmMinRows - 1;
    EXPECT_EQ(names(execution::Candidates(*registry, a)),
              (std::vector<std::string>{"llmp.decode.matrix.affine.split",
                                        "llmp.decode.matrix_fma.affine.split"}));
    // Decode rows (DevThresh): the `.rows` declaration (the tiles by rows)
    // leads wherever a plan need not be row-invariant; a D-092 verify plan
    // takes the row-blind declaration at every row count, so its kernel
    // never changes with the rows.
    for (std::uint32_t rows = 1; rows <= decode::kMaxVectorRows; ++rows) {
      SCOPED_TRACE(rows);
      a.rows = rows;
      a.row_invariant = false;
      const auto any = names(execution::Candidates(*registry, a));
      ASSERT_GE(any.size(), 2U);
      EXPECT_EQ(any[0], "llmp.decode.vector.affine.split.rows");
      EXPECT_EQ(any[1], "llmp.decode.vector.affine.split");
      a.row_invariant = true;
      const auto exact = names(execution::Candidates(*registry, a));
      ASSERT_FALSE(exact.empty());
      EXPECT_EQ(exact[0], "llmp.decode.vector.affine.split");
      EXPECT_FALSE(
          std::ranges::any_of(exact, [](const std::string& n) { return n.ends_with(".rows"); }));
    }
  }
  q.rows = 512;
  q.k = 2568;  // not whole blocks
  EXPECT_TRUE(execution::Candidates(*registry, q).empty());
  q.k = 2560;
  q.arch = 75;  // no SASS for it in any profile
  EXPECT_TRUE(execution::Candidates(*registry, q).empty());
}

// ---------------------------------------------------------------- edges

decode::Product ProductOf(const DeviceWeight& w, std::uint64_t matrix, const Inputs& x,
                          const Buffer& y, std::uint64_t y_stride) {
  return {.weight = w.weight(matrix),
          .first = kFirst,
          .outputs = kOutputs,
          .x = x.device->as<float>(),
          .rows = x.rows,
          .x_stride = x.stride,
          .y = y.as<float>(),
          .y_stride = y_stride,
          .scratch = w.scratch_ptr(),
          .scratch_bytes = w.scratch_bytes};
}

// A worklist sorted by expert: experts[e] lists expert e's input rows,
// written to output rows first_out[e], first_out[e] + 1, ...
struct Worklist {
  std::unique_ptr<Buffer> offsets, rows, out;
  std::uint64_t pairs = 0;
};
Worklist WorklistOf(const std::vector<std::vector<std::int32_t>>& experts,
                    const std::vector<std::int32_t>& first_out) {
  std::vector<std::int32_t> offsets;
  std::vector<std::int32_t> rows;
  std::vector<std::int32_t> out;
  for (std::size_t e = 0; e < experts.size(); ++e) {
    offsets.push_back(static_cast<std::int32_t>(rows.size()));
    for (std::size_t i = 0; i < experts[e].size(); ++i) {
      rows.push_back(experts[e][i]);
      out.push_back(first_out[e] + static_cast<std::int32_t>(i));
    }
  }
  offsets.push_back(static_cast<std::int32_t>(rows.size()));
  Worklist w;
  w.pairs = rows.size();
  w.offsets = std::make_unique<Buffer>(offsets);
  w.rows = std::make_unique<Buffer>(rows);
  w.out = std::make_unique<Buffer>(out);
  return w;
}

std::vector<std::int32_t> Iota(std::int32_t count) {
  std::vector<std::int32_t> out(static_cast<std::size_t>(count));
  for (std::int32_t i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] = i;
  }
  return out;
}

// Matrices past the first of one weight (each part's share: codes, scale
// atoms and tensor scales), and grouped products over a weight's matrices:
// experts without pairs, one expert with every pair (a part-full tile of
// 64), a table of one expert, and an operand of another K, whose pairs are
// skipped; and the grouped products equal the matrix template's bit for
// bit (row invariance across tiles and worklists).
TEST_F(DecodeGpuTest, MatricesOfOneWeightAndGroupedEdges) {
  constexpr std::uint64_t kMatrices = 3;
  constexpr std::int32_t kTokens = 37;
  for (const DecoderId id :
       {DecoderId::kNvfp4Atoms, DecoderId::kNvfp4Split, DecoderId::kNvfp4GgmlBlocks,
        DecoderId::kNvfp4Interleaved, DecoderId::kMxfp8Atoms, DecoderId::kQ8_0Blocks,
        DecoderId::kBf16Dense, DecoderId::kQ1_0Blocks, DecoderId::kIq1MBlocks,
        DecoderId::kTq1_0Blocks, DecoderId::kTq2_0Blocks, DecoderId::kQ8_1Blocks,
        DecoderId::kQ8_KBlocks}) {
    SCOPED_TRACE(decode::DecoderName(id));
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, kMatrices, rng_));
    const Inputs x3 = MakeInputs(3, k, rng_);
    const Inputs x = MakeInputs(kTokens, k, rng_);
    std::vector<std::vector<float>> matrix_out(kMatrices);
    for (std::uint64_t m = 1; m < kMatrices; ++m) {
      const Buffer y3(3 * kOutputs * sizeof(float));
      ASSERT_TRUE(decode::RunVector(ProductOf(*w, m, x3, y3, kOutputs), nullptr).has_value());
      ExpectProduct(y3.Get<float>(), kOutputs, x3, *w, m, Tolerance(id, false, k),
                    std::format("vector matrix {}", m));
      const Buffer y(kTokens * kOutputs * sizeof(float));
      ASSERT_TRUE(decode::RunMatrix(ProductOf(*w, m, x, y, kOutputs),
                                    decode::DecoderHasMma(id) ? decode::MatrixPath::kMma
                                                              : decode::MatrixPath::kFma,
                                    nullptr)
                      .has_value());
      matrix_out[m] = y.Get<float>();
      ExpectProduct(matrix_out[m], kOutputs, x, *w, m, Tolerance(id, true, k),
                    std::format("matrix matrix {}", m));
    }
    // The grouped template's arithmetic is the matrix template's: an
    // expert's outputs equal the matrix product's bit for bit, whatever
    // the tile (64 rows here, 16 for the table of one below).
    const auto expect_matrix = [&](const std::vector<float>& got, std::uint64_t m,
                                   std::uint64_t rows) {
      for (std::uint64_t i = 0; i < rows * kOutputs; ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                  std::bit_cast<std::uint32_t>(matrix_out[m][i]))
            << "matrix " << m << " value " << i;
      }
    };

    std::vector<decode::Operand> operands;
    const auto other = Upload(MakeWeight(id, k + decode::DecoderKMultiple(id), kN, 1, rng_));
    operands.push_back(Checked(decode::OperandOf(other->weight())));
    for (std::uint64_t m = 0; m < kMatrices; ++m) {
      const auto op = decode::OperandOf(w->weight(m));
      ASSERT_TRUE(op.has_value()) << op.error();
      operands.push_back(*op);
    }
    const Buffer table(operands);
    // Expert 0 (another K) takes tokens 0 to 4 into rows 37 to 41, which
    // stay as filled; matrix 1 takes every token; matrices 0 and 2 none.
    const Worklist work = WorklistOf({{0, 1, 2, 3, 4}, {}, Iota(kTokens), {}}, {kTokens, 0, 0, 0});
    const std::uint64_t y_rows = kTokens + 5;
    const Buffer y(y_rows * kOutputs * sizeof(float));
    y.Fill(0xFF);
    decode::GroupedProduct p{.format = w->format,
                             .experts = table.as<decode::Operand>(),
                             .experts_count = operands.size(),
                             .first = kFirst,
                             .outputs = kOutputs,
                             .offsets = work.offsets->as<std::int32_t>(),
                             .pair_rows = work.rows->as<std::int32_t>(),
                             .pair_out = work.out->as<std::int32_t>(),
                             .pairs = work.pairs,
                             .x = x.device->as<float>(),
                             .x_rows = kTokens,
                             .x_stride = x.stride,
                             .y = y.as<float>(),
                             .y_rows = y_rows,
                             .y_stride = kOutputs,
                             .rows_hint = kTokens,
                             .scratch = w->scratch_ptr(),
                             .scratch_bytes = w->scratch_bytes};
    p.format.shape = format::ShapeOf(std::array{k, kN}).value();
    ASSERT_TRUE(decode::RunGrouped(p, nullptr).has_value());
    const std::vector<float> got = y.Get<float>();
    ExpectProduct(got, kOutputs, x, *w, 1, Tolerance(id, true, k), "grouped, one expert's rows");
    expect_matrix(got, 1, kTokens);
    for (std::size_t i = kTokens * kOutputs; i < got.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), 0xFFFFFFFFU) << "skipped expert, value " << i;
    }

    // A table of one expert (matrix 2), five tokens: a part-full tile of 16.
    const Buffer one(std::vector<decode::Operand>{operands[3]});
    const Worklist five = WorklistOf({Iota(5)}, {0});
    const Buffer y5(5 * kOutputs * sizeof(float));
    p.experts = one.as<decode::Operand>();
    p.experts_count = 1;
    p.offsets = five.offsets->as<std::int32_t>();
    p.pair_rows = five.rows->as<std::int32_t>();
    p.pair_out = five.out->as<std::int32_t>();
    p.pairs = five.pairs;
    p.y = y5.as<float>();
    p.y_rows = 5;
    p.rows_hint = 5;
    ASSERT_TRUE(decode::RunGrouped(p, nullptr).has_value());
    Inputs first5;
    first5.rows = 5;
    first5.stride = x.stride;
    first5.host = x.host;
    const std::vector<float> got5 = y5.Get<float>();
    ExpectProduct(got5, kOutputs, first5, *w, 2, Tolerance(id, true, k),
                  "grouped, a table of one expert");
    expect_matrix(got5, 2, 5);
  }
}

// Codes and scales at the edges of their element formats: E4M3 NaN codes
// and scales (0x7F, 0xFF), zero, negative-zero and subnormal E4M3 scales,
// E8M0 0xFF (NaN), 0 (2^-127, an F32 subnormal) and 1. Every few scales
// (and a few MXFP8 codes) of a weight take one.
void SetEdges(HostWeight& h) {
  constexpr std::array<std::uint8_t, 5> kE4m3 = {0x7F, 0xFF, 0x00, 0x01, 0x80};
  constexpr std::array<std::uint8_t, 3> kE8m0 = {0xFF, 0x00, 0x01};
  const bool mxfp8 = h.format.encoding == Encoding::kMxfp8;
  const std::uint64_t k = h.format.shape.ne[0];
  std::size_t next = 0;
  const auto edge = [&] {
    ++next;
    return B(mxfp8 ? kE8m0.at(next % kE8m0.size()) : kE4m3.at(next % kE4m3.size()));
  };
  for (std::size_t p = 0; p < h.roles.size(); ++p) {
    std::vector<std::byte>& b = h.bytes[p];
    if (h.roles[p] == PartRole::kBlockScales) {
      for (std::size_t i = 3; i < b.size(); i += 23) {
        b[i] = edge();
      }
    } else if (h.roles[p] == PartRole::kCodes && mxfp8) {
      for (std::size_t i = 5; i < b.size(); i += 997) {
        b[i] = B((i % 2) != 0 ? 0x7F : 0xFF);
      }
    } else if (h.roles[p] != PartRole::kData) {
      continue;  // tensor scales stay valid
    } else if (h.format.layout == Layout::kRowInterleaved) {
      const std::uint64_t row = (k / 2) + (k / 16);
      for (std::size_t r = 0; r < b.size(); r += 2 * row) {
        b[r + (k / 2) + (r / row % (k / 16))] = edge();
      }
    } else if (h.format.layout == Layout::kGgmlNvfp4Blocks) {
      for (std::size_t block = 0; block * 36 < b.size(); block += 7) {
        b[(block * 36) + (block % 4)] = edge();
      }
    }
  }
}

TEST_F(DecodeGpuTest, EdgeCodesDecodeAsTheReference) {
  for (const DecoderId id :
       {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms, DecoderId::kNvfp4Interleaved,
        DecoderId::kNvfp4GgmlBlocks, DecoderId::kMxfp8Split, DecoderId::kMxfp8Atoms}) {
    SCOPED_TRACE(decode::DecoderName(id));
    const std::uint64_t k = KFor(id);
    HostWeight host = MakeWeight(id, k, kN, 1, rng_);
    SetEdges(host);
    const auto w = Upload(host);
    std::uint64_t nan_rows = 0;
    for (std::uint64_t r = kFirst; r < kFirst + kOutputs; ++r) {
      nan_rows +=
          std::ranges::any_of(std::span(w->row(0, r), k), [](float v) { return std::isnan(v); })
              ? 1
              : 0;
    }
    EXPECT_GT(nan_rows, 4U);
    EXPECT_LT(nan_rows, kOutputs - 32);

    // Every row gathered: the reference's values bit for bit, NaN where
    // it has NaN.
    const std::vector<std::int32_t> ids = Iota(static_cast<std::int32_t>(kN));
    const Buffer d_ids(ids);
    const Buffer out(kN * k * sizeof(float));
    ASSERT_TRUE(decode::RunRows({.weight = w->weight(),
                                 .ids = d_ids.as<std::int32_t>(),
                                 .count = kN,
                                 .out = out.as<float>(),
                                 .out_stride = k},
                                nullptr)
                    .has_value());
    const std::vector<float> rows = out.Get<float>();
    for (std::uint64_t i = 0; i < kN * k; ++i) {
      const float want = w->values[i];
      if (std::isnan(want)) {
        ASSERT_TRUE(std::isnan(rows[i])) << "value " << i;
      } else {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(rows[i]), std::bit_cast<std::uint32_t>(want))
            << "value " << i;
      }
    }

    // The products: NaN where the row holds a NaN, within the bounds
    // elsewhere.
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      SCOPED_TRACE(decode::TemplateName(t));
      const Inputs x = MakeInputs(3, k, rng_);
      const Buffer y(3 * kOutputs * sizeof(float));
      ASSERT_TRUE(RunProduct(t, *w, x, y, kOutputs).has_value());
      const std::vector<float> got = y.Get<float>();
      const double tolerance = Tolerance(id, t == decode::Template::kMatrix, k);
      for (std::uint64_t r = 0; r < x.rows; ++r) {
        for (std::uint64_t j = 0; j < kOutputs; ++j) {
          const Dot d = DotOf(w->row(0, kFirst + j), x.row(r), k);
          const double value = got[(r * kOutputs) + j];
          if (std::isnan(d.sum)) {
            ASSERT_TRUE(std::isnan(value)) << "row " << r << " output " << j;
          } else {
            ASSERT_LE(std::abs(value - d.sum), Bound(d, tolerance))
                << "row " << r << " output " << j << " got " << value << " want " << d.sum;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- capture

// Releases a capture's stream, graph and executable.
// Packed fixtures write format fields only; their expected values come from
// the independently compiled pinned ggml-quants.c CPU decoder in Upload.
void Put16(std::span<std::byte> b, std::size_t offset, std::uint16_t value) {
  b[offset] = B(static_cast<std::uint8_t>(value & 255U));
  b[offset + 1] = B(static_cast<std::uint8_t>(value >> 8U));
}
void Iq1Scale(std::span<std::byte> block, std::uint16_t value) {
  for (std::size_t nibble = 0; nibble < 4; ++nibble) {
    auto& high = block[49 + 2 * nibble];
    high = (high & B(15)) | B(static_cast<std::uint8_t>(((value >> (4 * nibble)) & 15U) << 4U));
  }
}
HostWeight PackedOneBit(DecoderId id, std::uint64_t k, std::uint64_t n) {
  HostWeight h;
  h.format = {.encoding = decode::DecoderEncoding(id),
              .layout = Layout::kGgmlBlocks,
              .shape = ir::ShapeOf({k, n})};
  h.roles = {PartRole::kData};
  h.bytes.emplace_back(Checked(format::PartsOf(h.format))[0].bytes);
  return h;
}
void ExactPackedGather(const HostWeight& h) {
  const auto w = Upload(h);
  const auto k = h.format.shape.ne[0];
  const auto n = h.format.shape.ne[1];
  const Buffer ids(Iota(static_cast<std::int32_t>(n)));
  const Buffer y(n * k * sizeof(float));
  ASSERT_TRUE(decode::RunRows({.weight = w->weight(),
                               .ids = ids.as<std::int32_t>(),
                               .count = n,
                               .out = y.as<float>(),
                               .out_stride = k},
                              nullptr));
  const auto got = y.Get<float>();
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (std::isnan(w->values[i])) {
      ASSERT_TRUE(std::isnan(got[i])) << i;
    } else {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(w->values[i]))
          << i;
    }
  }
}

TEST_F(DecodeGpuTest, Iq1MExhaustiveGridLocalScalesAndBothShiftNibbles) {
  // Each grid index crosses all eight local scales and both shift signs,
  // in each nibble position of qh. The second eight segments reverse signs.
  auto h = PackedOneBit(DecoderId::kIq1MBlocks, 256, 2048);
  for (std::uint32_t grid = 0; grid < 2048; ++grid) {
    auto b = std::span(h.bytes[0]).subspan(grid * 56, 56);
    for (std::uint32_t sub = 0; sub < 16; ++sub) {
      b[sub * 2] = b[sub * 2 + 1] = B(static_cast<std::uint8_t>(grid));
      const std::uint32_t high = grid >> 8U;
      b[32 + sub] = B(static_cast<std::uint8_t>(high | (high << 4U) | (sub < 8 ? 0x08U : 0x80U)));
    }
    for (std::uint32_t word = 0; word < 4; ++word) {
      std::uint16_t scales = 0;
      for (std::uint32_t field = 0; field < 4; ++field)
        scales |= static_cast<std::uint16_t>(((word * 4 + field) % 8) << (field * 3));
      Put16(b, 48 + word * 2, scales);
    }
    Iq1Scale(b, 0x3555);  // non-power-of-two F16 scale
  }
  ExactPackedGather(h);
}

TEST_F(DecodeGpuTest, OneBitGlobalScaleFieldsAndExceptionalCodes) {
  std::vector<std::uint16_t> scales{0,      0x8000, 1,      0x03ff, 0x0400, 0x7bff,
                                    0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00};
  for (std::uint32_t nibble = 0; nibble < 4; ++nibble)
    for (std::uint32_t value = 0; value < 16; ++value)
      scales.push_back(
          static_cast<std::uint16_t>((0x3555U & ~(15U << (4 * nibble))) | (value << (4 * nibble))));
  for (const auto id : {DecoderId::kQ1_0Blocks, DecoderId::kIq1MBlocks}) {
    SCOPED_TRACE(decode::DecoderName(id));
    auto h = PackedOneBit(id, decode::DecoderKMultiple(id), scales.size());
    const std::size_t block = id == DecoderId::kQ1_0Blocks ? 18 : 56;
    for (std::size_t i = 0; i < scales.size(); ++i) {
      auto b = std::span(h.bytes[0]).subspan(i * block, block);
      std::ranges::fill(b, B(0xff));
      if (id == DecoderId::kQ1_0Blocks) {
        Put16(b, 0, scales[i]);
        for (std::size_t j = 2; j < block; ++j) b[j] = B(j % 2 ? 0x55 : 0xaa);
      } else {
        Iq1Scale(b, scales[i]);
      }
    }
    ExactPackedGather(h);
  }
  // Every byte pattern at every Q1 bit position, including all zero/one.
  auto q = PackedOneBit(DecoderId::kQ1_0Blocks, 128, 256);
  for (std::size_t pattern = 0; pattern < 256; ++pattern) {
    auto b = std::span(q.bytes[0]).subspan(pattern * 18, 18);
    std::ranges::fill(b, B(static_cast<std::uint8_t>(pattern)));
    Put16(b, 0, 0xb555);
  }
  ExactPackedGather(q);
}

TEST_F(DecodeGpuTest, OneBitRangeSafeF32ProductsAndAdmission) {
  for (const auto id : {DecoderId::kQ1_0Blocks, DecoderId::kIq1MBlocks}) {
    for (const auto k : {std::uint64_t{decode::DecoderKMultiple(id)},
                         std::uint64_t{decode::DecoderKMultiple(id)} * 3}) {
      SCOPED_TRACE(std::format("{} K{}", decode::DecoderName(id), k));
      auto h = MakeWeight(id, k, kN, 1, rng_);
      const std::size_t block = id == DecoderId::kQ1_0Blocks ? 18 : 56;
      for (std::size_t i = 0; i < h.bytes[0].size(); i += block) {
        auto b = std::span(h.bytes[0]).subspan(i, block);
        if (id == DecoderId::kQ1_0Blocks)
          Put16(b, 0, 0x7bff);
        else
          Iq1Scale(b, 0x7bff);
      }
      const auto w = Upload(h);
      if (id == DecoderId::kIq1MBlocks)
        ASSERT_TRUE(std::ranges::any_of(w->values, [](float v) { return std::abs(v) > 65504.0f; }));
      for (const auto rows : {1U, 3U, 17U, 63U}) {
        auto x = MakeInputs(rows, k, rng_);
        for (auto& v : x.host) v *= 100000.0f;  // F32 inputs also exceed F16
        x.device = std::make_unique<Buffer>(x.host);
        const Buffer y(rows * kOutputs * sizeof(float));
        for (const auto t : {decode::Template::kVector, decode::Template::kMatrixFma}) {
          if (t == decode::Template::kVector && rows > 16) continue;
          ASSERT_TRUE(RunProduct(t, *w, x, y, kOutputs));
          const double ku = static_cast<double>(k + 4) * 0x1p-24;
          ExpectProduct(y.Get<float>(), kOutputs, x, *w, 0, ku / (1.0 - ku), "large finite F32");
        }
        if (!decode::DecoderHasMma(id)) {
          EXPECT_FALSE(RunProduct(decode::Template::kMatrix, *w, x, y, kOutputs));
          const Buffer experts(
              std::vector<decode::Operand>{Checked(decode::OperandOf(w->weight()))});
          const Worklist work = WorklistOf({Iota(static_cast<std::int32_t>(rows))}, {0});
          ASSERT_TRUE(decode::RunGrouped({.format = w->format,
                                          .experts = experts.as<decode::Operand>(),
                                          .experts_count = 1,
                                          .first = kFirst,
                                          .outputs = kOutputs,
                                          .offsets = work.offsets->as<std::int32_t>(),
                                          .pair_rows = work.rows->as<std::int32_t>(),
                                          .pair_out = work.out->as<std::int32_t>(),
                                          .pairs = rows,
                                          .x = x.device->as<float>(),
                                          .x_rows = rows,
                                          .x_stride = x.stride,
                                          .y = y.as<float>(),
                                          .y_rows = rows,
                                          .y_stride = kOutputs,
                                          .rows_hint = rows},
                                         nullptr));
          const double ku = static_cast<double>(k + 4) * 0x1p-24;
          ExpectProduct(y.Get<float>(), kOutputs, x, *w, 0, ku / (1.0 - ku),
                        "large finite grouped F32");
        }
      }
      // The new packed formats go through the existing checked part contract.
      auto parts = w->parts;
      --parts[0].bytes;
      EXPECT_FALSE(decode::OperandOf({.format = h.format, .parts = parts}));
      parts = w->parts;
      parts[0].address = static_cast<const std::byte*>(parts[0].address) + 1;
      EXPECT_FALSE(decode::OperandOf({.format = h.format, .parts = parts}));
      auto bad = h.format;
      --bad.shape.ne[0];
      EXPECT_FALSE(decode::OperandOf({.format = bad, .parts = w->parts}));
      bad = h.format;
      bad.layout = Layout::kSplit;
      EXPECT_FALSE(decode::DecoderOf(bad));
    }
  }
}

TEST_F(DecodeGpuTest, OneBitCapabilitiesExcludeUnimplementedMmaAndExpansion) {
  const auto registry = Checked(execution::Registry::Create(decode::Implementations()));
  for (const auto id : {DecoderId::kQ1_0Blocks, DecoderId::kIq1MBlocks}) {
    const std::array operands = {
        execution::OperandFormat{
            .operand = 0, .encoding = decode::DecoderEncoding(id), .layout = Layout::kGgmlBlocks},
        execution::OperandFormat{
            .operand = 1, .encoding = Encoding::kF32, .layout = Layout::kDense},
        execution::OperandFormat{
            .operand = 2, .encoding = Encoding::kI32, .layout = Layout::kDense}};
    execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                                 .operands = std::span(operands).first(2),
                                 .rows = 17,
                                 .k = 768,
                                 .n = 37,
                                 .arch = arch_,
                                 .features = execution::kBf16Mma};
    auto candidates = execution::Candidates(registry, q);
    ASSERT_EQ(candidates.size(), decode::DecoderHasMma(id) ? 2U : 1U);
    for (const auto i : candidates) {
      EXPECT_EQ(registry.at(i).capability->expansion, execution::Expansion::kNone);
      if (!decode::DecoderHasMma(id))
        EXPECT_EQ(decode::Bind(registry.at(i))->tmpl, decode::Template::kMatrixFma);
    }
    q.op = ir::Primitive(ir::Op::kMatMulId);
    q.operands = operands;
    q.features = 0;
    candidates = execution::Candidates(registry, q);
    const std::size_t want_grouped =
        decode::DecoderHasMma(id) ? 0U : (decode::GroupedVectorRows(id, 2048) != 0U ? 2U : 1U);
    EXPECT_EQ(candidates.size(), want_grouped);
    for (const auto i : candidates) {
      EXPECT_EQ(registry.at(i).capability->expansion, execution::Expansion::kNone);
      EXPECT_EQ(decode::Bind(registry.at(i))->tmpl, decode::Template::kGrouped);
    }
  }
}

struct Captured {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  Captured() = default;
  Captured(const Captured&) = delete;
  Captured& operator=(const Captured&) = delete;
  Captured(Captured&&) = delete;
  Captured& operator=(Captured&&) = delete;
  ~Captured() {
    if (exec != nullptr) {
      (void)cudaGraphExecDestroy(exec);
    }
    if (graph != nullptr) {
      (void)cudaGraphDestroy(graph);
    }
    if (stream != nullptr) {
      (void)cudaStreamDestroy(stream);
    }
  }
};

// `run(stream, y)` eagerly, then captured in global mode (where CUDA
// refuses cudaMalloc and other unsafe calls) into a graph that must be one
// kernel node (no allocation or copy), replayed: the same outputs, bit for
// bit.
template <typename Run>
void ExpectCaptured(const Run& run, std::size_t floats, std::size_t kernels = 1) {
  const Buffer eager(floats * sizeof(float));
  const Buffer replayed(floats * sizeof(float));
  eager.Fill(0);
  replayed.Fill(0);
  const decode::Status direct = run(nullptr, eager.as<float>());
  ASSERT_TRUE(direct.has_value()) << direct.error();
  Captured c;
  ASSERT_EQ(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal), cudaSuccess);
  const decode::Status queued = run(c.stream, replayed.as<float>());
  const cudaError_t ended = cudaStreamEndCapture(c.stream, &c.graph);
  ASSERT_TRUE(queued.has_value()) << queued.error();
  ASSERT_EQ(ended, cudaSuccess) << cudaGetErrorString(ended);
  std::size_t count = 0;
  ASSERT_EQ(cudaGraphGetNodes(c.graph, nullptr, &count), cudaSuccess);
  ASSERT_EQ(count, kernels);
  std::vector<cudaGraphNode_t> nodes(count);
  ASSERT_EQ(cudaGraphGetNodes(c.graph, nodes.data(), &count), cudaSuccess);
  for (const cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type{};
    ASSERT_EQ(cudaGraphNodeGetType(node, &type), cudaSuccess);
    EXPECT_EQ(type, cudaGraphNodeTypeKernel);
  }
  ASSERT_EQ(cudaGraphInstantiate(&c.exec, c.graph, 0), cudaSuccess);
  ASSERT_EQ(cudaGraphLaunch(c.exec, c.stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(c.stream), cudaSuccess);
  const std::vector<float> want = eager.Get<float>();
  const std::vector<float> got = replayed.Get<float>();
  for (std::size_t i = 0; i < floats; ++i) {
    ASSERT_EQ(std::bit_cast<std::uint32_t>(got[i]), std::bit_cast<std::uint32_t>(want[i])) << i;
  }
}

TEST_F(DecodeGpuTest, EveryTemplateCapturesAsOneKernel) {
  for (const DecoderId id : kDecoders) {
    if (id == DecoderId::kExl3Ring) continue;
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, 1, rng_));
    const Inputs x2 = MakeInputs(2, k, rng_);
    const Inputs x = MakeInputs(37, k, rng_);
    const auto product = [&](const Inputs& in, float* y) {
      return decode::Product{.weight = w->weight(),
                             .first = kFirst,
                             .outputs = kOutputs,
                             .x = in.device->as<float>(),
                             .rows = in.rows,
                             .x_stride = in.stride,
                             .y = y,
                             .y_stride = kOutputs,
                             .scratch = w->scratch_ptr(),
                             .scratch_bytes = w->scratch_bytes};
    };
    // An act-order weight's product is its input gather and the split kernel
    // (a GLU's gate and up of one stored order gather once; of two orders,
    // twice), every one a kernel node.
    const bool permuted = id == DecoderId::kAffinePermuted;
    const auto check = [&](std::string_view what, const auto& run, std::size_t floats,
                           std::size_t permuted_kernels = 2) {
      SCOPED_TRACE(std::format("{}.{}", what, decode::DecoderName(id)));
      ExpectCaptured(run, floats, permuted ? permuted_kernels : 1);
    };
    check(
        "vector", [&](decode::Stream s, float* y) { return decode::RunVector(product(x2, y), s); },
        2 * kOutputs);
    if (decode::DecoderHasMma(id))
      check(
          "matrix",
          [&](decode::Stream s, float* y) {
            return decode::RunMatrix(product(x, y), decode::MatrixPath::kMma, s);
          },
          x.rows * kOutputs);
    check(
        "matrix_fma",
        [&](decode::Stream s, float* y) {
          return decode::RunMatrix(product(x, y), decode::MatrixPath::kFma, s);
        },
        x.rows * kOutputs);
    check(
        "vector_glu",
        [&](decode::Stream s, float* y) {
          return decode::RunVectorGlu({.gate = w->weight(),
                                       .gate_first = 0,
                                       .up = w->weight(),
                                       .up_first = kN / 2,
                                       .outputs = kN / 2,
                                       .x = x2.device->as<float>(),
                                       .rows = 2,
                                       .x_stride = x2.stride,
                                       .y = y,
                                       .y_stride = kN / 2,
                                       .scratch = w->scratch_ptr(),
                                       .scratch_bytes = w->scratch_bytes},
                                      s);
        },
        2 * (kN / 2), 2);
    if (permuted) {
      const auto up = Upload(MakeWeight(id, k, kN, 1, rng_));  // its own order
      check(
          "vector_glu_two_orders",
          [&](decode::Stream s, float* y) {
            return decode::RunVectorGlu({.gate = w->weight(),
                                         .gate_first = 0,
                                         .up = up->weight(),
                                         .up_first = kN / 2,
                                         .outputs = kN / 2,
                                         .x = x2.device->as<float>(),
                                         .rows = 2,
                                         .x_stride = x2.stride,
                                         .y = y,
                                         .y_stride = kN / 2,
                                         .scratch = w->scratch_ptr(),
                                         .scratch_bytes = w->scratch_bytes},
                                        s);
          },
          2 * (kN / 2), 3);
    }
    const decode::Operand op = Checked(decode::OperandOf(w->weight()));
    const Buffer table(std::vector<decode::Operand>{op, op});
    const Worklist work = WorklistOf({Iota(37), {0, 1, 2}}, {0, 37});
    check(
        "grouped",
        [&](decode::Stream s, float* y) {
          return decode::RunGrouped({.format = w->format,
                                     .experts = table.as<decode::Operand>(),
                                     .experts_count = 2,
                                     .first = kFirst,
                                     .outputs = kOutputs,
                                     .offsets = work.offsets->as<std::int32_t>(),
                                     .pair_rows = work.rows->as<std::int32_t>(),
                                     .pair_out = work.out->as<std::int32_t>(),
                                     .pairs = work.pairs,
                                     .x = x.device->as<float>(),
                                     .x_rows = x.rows,
                                     .x_stride = x.stride,
                                     .y = y,
                                     .y_rows = 40,
                                     .y_stride = kOutputs,
                                     .rows_hint = 20,
                                     .scratch = w->scratch_ptr(),
                                     .scratch_bytes = w->scratch_bytes},
                                    s);
        },
        40 * kOutputs);
    const Buffer ids(Iota(7));
    check(
        "rows",
        [&](decode::Stream s, float* y) {
          return decode::RunRows({.weight = w->weight(),
                                  .ids = ids.as<std::int32_t>(),
                                  .count = 7,
                                  .out = y,
                                  .out_stride = k},
                                 s);
        },
        7 * k, 1);  // the row gather writes each value at its column itself
  }
}

// End-to-end selected adapters, rather than direct template launches: every
// decoder over physical parts, batched broadcasting and pitched activations.
llmp::kernels::ggml::SelectedOperand SelectedWeight(llmp::kernels::ggml::TensorArena& arena,
                                                    const DeviceWeight& weight) {
  namespace kg = llmp::kernels::ggml;
  kg::SelectedOperand operand;
  operand.desc.format = weight.format;
  operand.desc.nb = ir::NaturalStrides(weight.format);
  for (const auto& part : weight.parts) {
    auto* tensor =
        ggml_new_tensor_1d(arena.context(), GGML_TYPE_I8, static_cast<std::int64_t>(part.bytes));
    kg::TensorArena::Bind(tensor, reinterpret_cast<std::uintptr_t>(part.address));
    operand.parts.push_back({part.role, kg::Ref(tensor)});
  }
  operand.tensor = operand.parts.front().tensor;
  return operand;
}
llmp::kernels::ggml::SelectedOperand SelectedActivation(llmp::kernels::ggml::TensorArena& arena,
                                                        format::Shape shape, Encoding encoding,
                                                        ggml_type type, void* address) {
  llmp::kernels::ggml::SelectedOperand operand;
  operand.desc.format = ir::Dense(encoding, shape);
  operand.desc.nb = ir::NaturalStrides(operand.desc.format);
  std::array<std::int64_t, 4> ne{};
  for (std::size_t i = 0; i < 4; ++i) ne[i] = static_cast<std::int64_t>(shape.ne[i]);
  operand.tensor =
      llmp::kernels::ggml::Ref(ggml_new_tensor(arena.context(), type, shape.rank, ne.data()));
  llmp::kernels::ggml::TensorArena::Bind(llmp::kernels::ggml::TensorOf(operand.tensor),
                                         reinterpret_cast<std::uintptr_t>(address));
  return operand;
}

// The grouped selected adapters over act-order experts (D-133), each expert its own order:
// the routed adapter (worklist placed by its route buffers) and the resident one (worklist
// built on the device, the gather area appended to its pool scratch) bind and run against the
// CPU reference; an invalid pair is dropped (its output row reads as zeros, over a filled
// buffer); a missing or undersized workspace is refused at Bind.
TEST_F(DecodeGpuTest, SelectedGroupedAdaptersRunActOrderExperts) {
  namespace kg = llmp::kernels::ggml;
  constexpr std::uint64_t k = 256 + 32, kE = 5, kUsedSlots = 2, kTokens = 6;
  const auto w = Upload(MakeWeight(DecoderId::kAffinePermuted, k, kN, kE, rng_));
  const Inputs x = MakeInputs(kTokens, k, rng_);
  // Contiguous token rows (the adapters read x at its natural strides).
  std::vector<float> xs(kTokens * k);
  for (std::uint64_t t = 0; t < kTokens; ++t)
    std::copy_n(x.row(t), k, xs.begin() + static_cast<std::ptrdiff_t>(t * k));
  const Buffer d_x(xs);
  // Token t's slots route to experts; token 4's second slot is invalid (no expert kE).
  std::vector<std::int32_t> ids(kTokens * kUsedSlots);
  for (std::uint64_t t = 0; t < kTokens; ++t)
    for (std::uint64_t s = 0; s < kUsedSlots; ++s)
      ids[t * kUsedSlots + s] = static_cast<std::int32_t>((t + 2 * s) % kE);
  ids[4 * kUsedSlots + 1] = static_cast<std::int32_t>(kE);
  const Buffer d_ids(ids);
  const std::uint64_t outputs = kTokens * kUsedSlots * kN;
  constexpr float kFill = -77.0f;
  const ir::WeightRef ref{.stage = 0, .component = 2, .role = 8, .expert_array = true};
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  const auto check = [&](const Buffer& y, std::string_view what) {
    SCOPED_TRACE(what);
    const auto got = y.Get<float>();
    for (std::uint64_t t = 0; t < kTokens; ++t)
      for (std::uint64_t s = 0; s < kUsedSlots; ++s) {
        const auto e = static_cast<std::uint64_t>(ids[t * kUsedSlots + s]);
        for (std::uint64_t j = 0; j < kN; ++j) {
          const float v = got[((t * kUsedSlots) + s) * kN + j];
          if (e >= kE) {
            // The invalid pair is dropped: its row reads as zeros (grouped_route.cu).
            EXPECT_EQ(v, 0.0f) << t << " " << s << " " << j;
            continue;
          }
          const auto dot = DotOf(w->row(e, j), x.row(t), k);
          EXPECT_LE(std::abs(v - dot.sum),
                    Bound(dot, Tolerance(DecoderId::kAffinePermuted, true, k)))
              << t << " " << s << " " << j;
        }
      }
  };
  for (const bool resident : {false, true}) {
    SCOPED_TRACE(resident ? "resident" : "routed");
    auto source = resident ? Checked(decode::DecodeResidentSelectedSource())
                           : Checked(decode::GroupedSelectedSource());
    const auto impls = source->Implementations();
    const auto at = std::ranges::find(impls, "llmp.decode.grouped.affine.permuted_split",
                                      &execution::Implementation::name);
    ASSERT_NE(at, impls.end());
    auto launch = Checked(source->Launch(0, *execution, stream, {}));
    auto arena = Checked(kg::TensorArena::Create(16));
    std::array<kg::SelectedOperand, 3> inputs{};
    auto& weight = inputs[0];
    weight.desc.format = w->format;
    weight.desc.nb = ir::NaturalStrides(w->format);
    weight.expert_weight = ref;
    for (const auto& part : w->parts) {
      const auto pitch = static_cast<std::int64_t>(part.bytes / kE);
      auto* t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_I8, pitch, kE);
      kg::TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(part.address));
      weight.parts.push_back({part.role, kg::Ref(t)});
    }
    weight.tensor = weight.parts.front().tensor;
    inputs[1] = SelectedActivation(arena, ir::ShapeOf({k, 1, kTokens}), Encoding::kF32,
                                   GGML_TYPE_F32, d_x.as<void>());
    inputs[2] = SelectedActivation(arena, ir::ShapeOf({kUsedSlots, kTokens}), Encoding::kI32,
                                   GGML_TYPE_I32, d_ids.as<void>());
    Buffer y(outputs * sizeof(float));
    std::vector<float> fill(outputs, kFill);
    ASSERT_EQ(cudaMemcpy(y.as<void>(), fill.data(), outputs * 4, cudaMemcpyHostToDevice),
              cudaSuccess);
    const std::array out{SelectedActivation(arena, ir::ShapeOf({kN, kUsedSlots, kTokens}),
                                            Encoding::kF32, GGML_TYPE_F32, y.as<void>())};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMulId);
    node.nsrc = 3;
    node.nout = 1;
    auto call = source->Lower(*at, node, inputs, out);
    ASSERT_TRUE(call) << Failed(call)->detail;
    const std::uint64_t scratch = (*call)->scratch_bytes();
    ASSERT_GE(scratch, decode::PermutedGroupedScratch(k, kTokens * kUsedSlots));
    EXPECT_EQ((*call)->launches(), 3U);
    Buffer workspace(scratch + 256);
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(workspace.as<void>());
    std::vector<std::unique_ptr<Buffer>> route;
    if (!resident) {
      // The routed adapter's worklist, placed as the step program places it: pairs
      // sorted by expert, token rows and output slots, and the staged expert operands.
      std::vector<std::int32_t> offsets{0}, rows, slots;
      for (std::uint64_t e = 0; e < kE; ++e) {
        for (std::uint64_t t = 0; t < kTokens; ++t)
          for (std::uint64_t s = 0; s < kUsedSlots; ++s)
            if (static_cast<std::uint64_t>(ids[t * kUsedSlots + s]) == e) {
              rows.push_back(static_cast<std::int32_t>(t));
              slots.push_back(static_cast<std::int32_t>((t * kUsedSlots) + s));
            }
        offsets.push_back(static_cast<std::int32_t>(rows.size()));
      }
      rows.resize(kTokens * kUsedSlots, 0);
      slots.resize(kTokens * kUsedSlots, 0);
      // The invalid slot's pair: past the input rows, so the gather and product skip it.
      rows.back() = static_cast<std::int32_t>(kTokens + 3);
      slots.back() = static_cast<std::int32_t>(4 * kUsedSlots + 1);
      offsets.back() = static_cast<std::int32_t>(kTokens * kUsedSlots);
      route.push_back(std::make_unique<Buffer>(std::vector<std::int32_t>(offsets)));
      route.push_back(std::make_unique<Buffer>(rows));
      route.push_back(std::make_unique<Buffer>(slots));
      route.push_back(std::make_unique<Buffer>((*call)->route_descriptor_bytes()));
      ASSERT_TRUE((*call)->RouteBuffers(
          {.offsets = reinterpret_cast<std::uintptr_t>(route[0]->as<void>()),
           .tokens = reinterpret_cast<std::uintptr_t>(route[1]->as<void>()),
           .slots = reinterpret_cast<std::uintptr_t>(route[2]->as<void>()),
           .descriptors = reinterpret_cast<std::uintptr_t>(route[3]->as<void>())}));
      std::vector<decode::Operand> staged(kE);
      ASSERT_TRUE((*call)->StageDescriptors(std::as_writable_bytes(std::span(staged))));
      ASSERT_EQ(cudaMemcpy(route[3]->as<void>(), staged.data(), staged.size() * sizeof(staged[0]),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }
    EXPECT_FALSE((*call)->Bind(*at, *launch, {}));                                     // missing
    EXPECT_FALSE((*call)->Bind(*at, *launch, {.base = base, .bytes = scratch - 16}));  // short
    auto bound = (*call)->Bind(*at, *launch, {.base = base, .bytes = scratch});
    ASSERT_TRUE(bound) << Failed(bound)->detail;
    // Pageable uploads may still be in flight; the non-blocking stream does
    // not wait for them (Flake2).
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_TRUE((*bound)->Run(native));
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
    check(y, resident ? "resident" : "routed");
  }
}

TEST_F(DecodeGpuTest, SelectedProductsExecuteBatchedBroadcastAndPitchesForEveryDecoder) {
  namespace kg = llmp::kernels::ggml;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  const auto implementations = source->Implementations();
  constexpr std::uint64_t rows = 3, batch2 = 4, batch3 = 2;
  for (const auto decoder : kDecoders) {
    if (decoder == DecoderId::kExl3Ring) continue;
    SCOPED_TRACE(decode::DecoderName(decoder));
    const auto k = KFor(decoder);
    const auto weight = Upload(MakeWeight(decoder, k, kN, 2, rng_));
    const auto x = MakeInputs(rows * batch2 * batch3, k, rng_);
    Buffer y(kN * rows * batch2 * batch3 * sizeof(float));
    auto arena = Checked(kg::TensorArena::Create(16));
    std::array inputs{SelectedWeight(arena, *weight),
                      SelectedActivation(arena, ir::ShapeOf({k, rows, batch2, batch3}),
                                         Encoding::kF32, GGML_TYPE_F32, x.device->as<void>())};
    inputs[1].desc.nb = {4, x.stride * 4, x.stride * rows * 4, x.stride * rows * batch2 * 4};
    std::ranges::copy(inputs[1].desc.nb, kg::TensorOf(inputs[1].tensor)->nb);
    std::array outputs{SelectedActivation(arena, ir::ShapeOf({kN, rows, batch2, batch3}),
                                          Encoding::kF32, GGML_TYPE_F32, y.as<void>())};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kMatMul);
    node.nsrc = 2;
    node.nout = 1;
    for (const auto tmpl :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      if (tmpl == decode::Template::kMatrix && !decode::DecoderHasMma(decoder)) continue;
      const auto name = decode::ImplementationName({.tmpl = tmpl, .gate = decoder, .up = decoder});
      const auto at = std::ranges::find(implementations, name, &execution::Implementation::name);
      ASSERT_NE(at, implementations.end());
      auto call = source->Lower(*at, node, inputs, outputs);
      ASSERT_TRUE(call) << Failed(call)->detail;
      // Pitched outputs are not supported; mutation must be caught at Bind.
      kg::TensorOf(outputs[0].tensor)->nb[1] += 4;
      EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
      kg::TensorOf(outputs[0].tensor)->nb[1] -= 4;
      // An act-order weight's call gathers its input into the call's scratch.
      const llmp::kernels::SelectedWorkspace scratch{
          .base = reinterpret_cast<std::uintptr_t>(weight->scratch_ptr()),
          .bytes = weight->scratch_bytes};
      ASSERT_LE((*call)->scratch_bytes(), scratch.bytes);
      if ((*call)->scratch_bytes() != 0) EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
      auto bound = (*call)->Bind(*at, *launch, scratch);
      ASSERT_TRUE(bound) << Failed(bound)->detail;
      ASSERT_TRUE((*bound)->Run(native));
      const auto got = y.Get<float>();
      for (std::uint64_t b3 = 0; b3 < batch3; ++b3) {
        for (std::uint64_t b2 = 0; b2 < batch2; ++b2) {
          const auto matrix = b2 / 2;
          for (std::uint64_t r = 0; r < rows; ++r) {
            const auto index = ((b3 * batch2 + b2) * rows) + r;
            for (std::uint64_t j = 0; j < kN; ++j) {
              const auto dot = DotOf(weight->row(matrix, j), x.row(index), k);
              EXPECT_LE(std::abs(got[index * kN + j] - dot.sum),
                        Bound(dot, Tolerance(decoder, tmpl == decode::Template::kMatrix, k)));
            }
          }
        }
      }
    }
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

// The grouped output projection's activation view, through real planner
// selection and the shared lowering. Each group's independent values catch
// confusing the physical row order with the logical matrix batch order.
TEST_F(DecodeGpuTest, SelectedPrimitiveInterleavedRowsLowerExecuteAndReplay) {
  namespace kg = llmp::kernels::ggml;
  namespace co = llmp::components;
  namespace pl = llmp::planner;
  namespace kn = llmp::kernels;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  const auto cuda_stream = static_cast<cudaStream_t>(native.handle);
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  constexpr std::uint64_t k = 256, groups = 3, activation_bytes = 1U << 20;
  const ir::WeightRef ref_weight{.stage = 0, .component = 7, .role = 0};
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = arch_, .features = execution::kBf16Mma};
  for (const auto decoder : {DecoderId::kBf16Dense, DecoderId::kQ8_0Blocks, DecoderId::kNvfp4Split,
                             DecoderId::kMxfp8Atoms}) {
    const auto weight = Upload(MakeWeight(decoder, k, kN, groups, rng_));
    for (const std::uint64_t rows : {3U, 17U}) {
      const auto tmpl = rows == 3 ? decode::Template::kVector : decode::Template::kMatrix;
      const auto name = decode::ImplementationName({.tmpl = tmpl, .gate = decoder, .up = decoder});
      SCOPED_TRACE(name);
      auto implementations = kg::Implementations();
      // Only this concrete product is available; keep the ordinary view recipes.
      std::erase_if(implementations, [](const auto& impl) {
        return impl.operation == ir::Primitive(ir::Op::kMatMul);
      });
      for (const auto& impl : source->Implementations())
        if (impl.name == name) implementations.push_back(impl);
      auto registry = Checked(execution::Registry::Create(std::move(implementations)));
      ir::Builder builder;
      builder.SetOwner(0);
      const auto w = builder.Weight(weight->format, ref_weight);
      const auto input = builder.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, groups, rows})));
      builder.Output(builder.MatMul(w, builder.Permute(input, {0, 2, 1, 3})));
      auto graph = std::move(builder).Finish();
      ASSERT_TRUE(graph) << graph.error().detail;
      std::vector<std::pair<std::string, PartRole>> parts;
      for (const auto& part : weight->parts)
        parts.emplace_back(std::format("part{}", parts.size()), part.role);
      const std::array weights{co::StepWeight{.tensor = w, .ref = ref_weight, .parts = parts}};
      auto plan = pl::Plan(graph->Clone(), registry, device, {},
                           {.staged = std::vector<ir::TensorId>{input}});
      ASSERT_TRUE(plan) << plan.error().detail;
      Buffer activations(activation_bytes);
      kn::Addresses addresses{
          .weight = [&](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
            if (ref != ref_weight) return 0;
            const auto at = std::ranges::find(weight->parts, role, &decode::DevicePart::role);
            return at == weight->parts.end() ? 0 : reinterpret_cast<std::uintptr_t>(at->address);
          },
          .weight_rows = {},
          .state = {},
          .save = {},
          .activations = reinterpret_cast<std::uintptr_t>(activations.as<void>()),
          .activation_bytes = activation_bytes};
      auto lowered = kg::LowerStep(
          {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses},
          registry, {}, {.selected_source = source.get()});
      ASSERT_TRUE(lowered) << lowered.error().detail;
      ASSERT_EQ(lowered->selected.size(), 1U);
      ASSERT_EQ(lowered->inputs.size(), 1U);
      const auto& selected = lowered->selected[0];
      EXPECT_EQ(selected.implementation->name, name);
      EXPECT_EQ(selected.call->launches(), groups);
      EXPECT_EQ(selected.call->scratch_bytes(), 0U);
      // Exact placement funding, including the staged input root and output.
      addresses.activation_bytes = lowered->extent;
      ASSERT_TRUE(kg::LowerStep(
          {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses},
          registry, {}, {.selected_source = source.get()}));
      --addresses.activation_bytes;
      EXPECT_FALSE(kg::LowerStep(
          {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses},
          registry, {}, {.selected_source = source.get()}));
      auto bound = selected.call->Bind(*selected.implementation, *launch, {});
      ASSERT_TRUE(bound) << Failed(bound)->detail;
      auto foreign_source = Checked(decode::ProductsSelectedSource());
      auto foreign_launch = Checked(foreign_source->Launch(0, *execution, stream, {}));
      EXPECT_FALSE(selected.call->Bind(*selected.implementation, *foreign_launch, {}));
      auto stale = *selected.implementation;
      stale.variant += " altered";
      EXPECT_FALSE(selected.call->Bind(stale, *launch, {}));
      const auto x = Normal(k * groups * rows, rng_);
      ASSERT_EQ(
          cudaMemcpyAsync(reinterpret_cast<void*>(lowered->inputs[0].device_address), x.data(),
                          x.size() * sizeof(float), cudaMemcpyHostToDevice, cuda_stream),
          cudaSuccess);
      ASSERT_TRUE((*bound)->Run(native));  // warm module loading outside capture
      ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
      ASSERT_TRUE(selected.call->capturable(*launch));
      ASSERT_EQ(cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
      ASSERT_TRUE((*bound)->Run(native));
      cudaGraph_t captured_graph = nullptr;
      cudaGraphExec_t captured = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(cuda_stream, &captured_graph), cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&captured, captured_graph, 0), cudaSuccess);
      for (const float sign : {1.0F, -1.0F}) {
        auto values = x;
        for (auto& v : values) v *= sign;
        ASSERT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(lowered->inputs[0].device_address),
                                  values.data(), values.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, cuda_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(selected.tensor->data, 0xFF, kN * groups * rows * sizeof(float),
                                  cuda_stream),
                  cudaSuccess);
        ASSERT_EQ(cudaGraphLaunch(captured, cuda_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
        std::vector<float> got(kN * groups * rows);
        ASSERT_EQ(cudaMemcpy(got.data(), selected.tensor->data, got.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (std::uint64_t g = 0; g < groups; ++g)
          for (std::uint64_t r = 0; r < rows; ++r)
            for (std::uint64_t j = 0; j < kN; ++j) {
              const auto dot = DotOf(weight->row(g, j), values.data() + (r * groups + g) * k, k);
              EXPECT_LE(std::abs(got[(g * rows + r) * kN + j] - dot.sum),
                        Bound(dot, Tolerance(decoder, tmpl == decode::Template::kMatrix, k)));
            }
      }
      EXPECT_EQ(cudaGraphExecDestroy(captured), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(captured_graph), cudaSuccess);
    }
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(cuda_stream), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, SelectedInterleavedRowsRefuseShortStaleAndAliasedBindings) {
  namespace kg = llmp::kernels::ggml;
  namespace kn = llmp::kernels;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  const auto implementations = source->Implementations();
  const auto at = std::ranges::find(implementations, "llmp.decode.vector.bf16.dense",
                                    &execution::Implementation::name);
  ASSERT_NE(at, implementations.end());
  constexpr std::uint64_t k = 256, rows = 3, groups = 2;
  const auto weight = Upload(MakeWeight(DecoderId::kBf16Dense, k, kN, groups, rng_));
  Buffer x(k * rows * groups * sizeof(float)), y(kN * rows * groups * sizeof(float));
  auto arena = Checked(kg::TensorArena::Create(16));
  auto input = SelectedActivation(arena, ir::ShapeOf({k, rows, groups}), Encoding::kF32,
                                  GGML_TYPE_F32, x.as<void>());
  input.desc.nb = {4, k * groups * 4, k * 4, k * groups * rows * 4};
  std::ranges::copy(input.desc.nb, kg::TensorOf(input.tensor)->nb);
  auto xf = input.tensor.facts();
  input.tensor =
      kn::TensorRef{&xf, [](const void* p) { return *static_cast<const kn::TensorFacts*>(p); }};
  auto output = SelectedActivation(arena, ir::ShapeOf({kN, rows, groups}), Encoding::kF32,
                                   GGML_TYPE_F32, y.as<void>());
  auto yf = output.tensor.facts();
  output.tensor =
      kn::TensorRef{&yf, [](const void* p) { return *static_cast<const kn::TensorFacts*>(p); }};
  const std::array inputs{SelectedWeight(arena, *weight), input};
  const std::array outputs{output};
  ir::Node node;
  node.key = ir::Primitive(ir::Op::kMatMul);
  node.nsrc = 2;
  node.nout = 1;
  auto call = source->Lower(*at, node, inputs, outputs);
  ASSERT_TRUE(call) << Failed(call)->detail;
  ASSERT_TRUE((*call)->Bind(*at, *launch, {}));
  for (auto* facts : {&xf, &yf}) {
    const auto saved = *facts;
    --facts->bytes;
    EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
    *facts = saved;
    --*facts->extent;
    EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
    *facts = saved;
    facts->current = false;
    EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
    *facts = saved;
  }
  const auto saved = yf.data;
  yf.data = xf.data;
  EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
  yf.data = saved;
  auto malformed = inputs;
  malformed[1].desc.nb[2] = malformed[1].desc.nb[1];
  EXPECT_FALSE(source->Lower(*at, node, malformed, outputs));
  const auto square = Upload(MakeWeight(DecoderId::kBf16Dense, k, k, groups, rng_));
  auto packed = SelectedActivation(arena, ir::ShapeOf({k, rows, groups}), Encoding::kF32,
                                   GGML_TYPE_F32, x.as<void>());
  const std::array alias_inputs{SelectedWeight(arena, *square), packed};
  const std::array alias_outputs{packed};
  auto alias = source->Lower(*at, node, alias_inputs, alias_outputs);
  ASSERT_TRUE(alias) << Failed(alias)->detail;
  EXPECT_FALSE((*alias)->Bind(*at, *launch, {}));  // exact descriptor identity is still an alias
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(launch->stream().handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, SelectedResidentRowsExecuteBatchedTablesForEveryDecoder) {
  namespace kg = llmp::kernels::ggml;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::RowsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  const auto implementations = source->Implementations();
  const std::vector<std::int32_t> ids{-1, 0, 135, 5, 5, 0, 136, -1, 7, 2};
  Buffer id_buffer(ids);
  for (const auto decoder : kDecoders) {
    SCOPED_TRACE(decode::DecoderName(decoder));
    const auto k = KFor(decoder);
    const auto weight = Upload(MakeWeight(decoder, k, kN, 2, rng_));
    Buffer y(k * ids.size() * sizeof(float));
    auto arena = Checked(kg::TensorArena::Create(16));
    std::array inputs{SelectedWeight(arena, *weight),
                      SelectedActivation(arena, ir::ShapeOf({5, 2}), Encoding::kI32, GGML_TYPE_I32,
                                         id_buffer.as<void>())};
    std::array outputs{SelectedActivation(arena, ir::ShapeOf({k, 5, 2}), Encoding::kF32,
                                          GGML_TYPE_F32, y.as<void>())};
    ir::Node node;
    node.key = ir::Primitive(ir::Op::kGetRows);
    node.nsrc = 2;
    node.nout = 1;
    const auto name = decode::ImplementationName(
        {.tmpl = decode::Template::kRows, .gate = decoder, .up = decoder});
    const auto at = std::ranges::find(implementations, name, &execution::Implementation::name);
    ASSERT_NE(at, implementations.end());
    auto call = source->Lower(*at, node, inputs, outputs);
    ASSERT_TRUE(call) << Failed(call)->detail;
    kg::TensorOf(inputs[1].tensor)->ne[0] = 10;
    EXPECT_FALSE((*call)->Bind(*at, *launch, {}));
    kg::TensorOf(inputs[1].tensor)->ne[0] = 5;
    auto bound = (*call)->Bind(*at, *launch, {});
    ASSERT_TRUE(bound) << Failed(bound)->detail;
    ASSERT_TRUE((*bound)->Run(native));
    const auto got = y.Get<float>();
    for (std::size_t i = 0; i < ids.size(); ++i)
      for (std::uint64_t j = 0; j < k; ++j)
        EXPECT_EQ(got[i * k + j], ids[i] < 0 || ids[i] >= static_cast<std::int32_t>(kN)
                                      ? 0.0f
                                      : weight->row(i / 5, static_cast<std::uint64_t>(ids[i]))[j]);
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, SelectedGluCapturesSameAndMixedFormatsInBothOperandOrders) {
  namespace kg = llmp::kernels::ggml;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  constexpr std::uint64_t k = 256, rows = 3, batches = 4;
  const auto x = MakeInputs(rows * batches, k, rng_);
  Buffer y(kN * rows * batches * sizeof(float));
  for (const auto& impl : source->Implementations()) {
    const auto declaration = decode::Bind(impl);
    if (!declaration || declaration->tmpl != decode::Template::kVectorGlu) continue;
    // The NVFP4 integer forms read whole atoms only (N a multiple of 128:
    // Nvfp4W4A8Fits); kN is not, and the import keeps such a matrix split.
    if (declaration->w4a8 && impl.name.find(".scale_atoms.") != std::string::npos) continue;
    SCOPED_TRACE(impl.name);
    const auto gate = Upload(MakeWeight(declaration->gate, k, kN, 2, rng_));
    const auto up = Upload(MakeWeight(declaration->up, k, kN, 2, rng_));
    auto arena = Checked(kg::TensorArena::Create(16));
    const auto gate_operand = SelectedWeight(arena, *gate);
    const auto up_operand = SelectedWeight(arena, *up);
    auto input = SelectedActivation(arena, ir::ShapeOf({k, rows, batches}), Encoding::kF32,
                                    GGML_TYPE_F32, x.device->as<void>());
    input.desc.nb = {4, x.stride * 4, x.stride * rows * 4, x.stride * rows * batches * 4};
    std::ranges::copy(input.desc.nb, kg::TensorOf(input.tensor)->nb);
    std::array outputs{SelectedActivation(arena, ir::ShapeOf({kN, rows, batches}), Encoding::kF32,
                                          GGML_TYPE_F32, y.as<void>())};
    for (const bool swapped : {false, true}) {
      const std::array inputs{swapped ? up_operand : gate_operand,
                              swapped ? gate_operand : up_operand, input};
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.nout = 1;
      node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu, .swapped = swapped});
      auto call = source->Lower(impl, node, inputs, outputs);
      ASSERT_TRUE(call) << Failed(call)->detail;
      // Act-order gate and up (two weights, two orders) gather into the
      // scratch; an affine GLU prepares its input there too (F11-2d).
      const std::uint64_t bytes = (*call)->scratch_bytes();
      if (gate->scratch_bytes != 0) ASSERT_LE(bytes, gate->scratch_bytes);
      Buffer scratch(std::max<std::uint64_t>(bytes, 16));
      auto bound = (*call)->Bind(
          impl, *launch,
          {.base = bytes == 0 ? 0 : reinterpret_cast<std::uintptr_t>(scratch.as<void>()),
           .bytes = bytes});
      ASSERT_TRUE(bound) << Failed(bound)->detail;
      ASSERT_TRUE((*bound)->Run(native));  // load modules outside capture
      ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
      ASSERT_TRUE(launch->capturable());
      ASSERT_EQ(cudaStreamBeginCapture(static_cast<cudaStream_t>(native.handle),
                                       cudaStreamCaptureModeThreadLocal),
                cudaSuccess);
      ASSERT_TRUE((*bound)->Run(native));
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t captured = nullptr;
      ASSERT_EQ(cudaStreamEndCapture(static_cast<cudaStream_t>(native.handle), &graph),
                cudaSuccess);
      ASSERT_EQ(cudaGraphInstantiate(&captured, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(captured, static_cast<cudaStream_t>(native.handle)), cudaSuccess);
      const auto got = y.Get<float>();
      // The NVFP4 integer forms quantize their input (XM8c): int8 within the
      // prereg's 0.02 relative RMS, the FP4 input within the 0.3 that only a
      // broken kernel exceeds (qwen38_fast_test holds its exactness).
      double diff_sq = 0, want_sq = 0;
      for (std::uint64_t b = 0; b < batches; ++b)
        for (std::uint64_t r = 0; r < rows; ++r)
          for (std::uint64_t j = 0; j < kN; ++j) {
            const auto index = b * rows + r;
            const auto g = DotOf(gate->row(b / 2, j), x.row(index), k);
            const auto u = DotOf(up->row(b / 2, j), x.row(index), k);
            // Pre-Blackwell .rows NVFP4 vector_glu dispatches M>=2 to the
            // register-direct BF16->FP32 m16n8k16 MMA kernel (0x1p-8 input
            // rounding); row-invariant non-.rows keeps full FP32 tolerance.
            const bool bf16_mma_rows =
                declaration->by_rows && (declaration->gate == DecoderId::kNvfp4Split ||
                                         declaration->gate == DecoderId::kNvfp4Atoms);
            const auto bg =
                Bound(g, Tolerance(declaration->gate, false, k) + (bf16_mma_rows ? 0x1p-8 : 0.0));
            const auto bu =
                Bound(u, Tolerance(declaration->up, false, k) + (bf16_mma_rows ? 0x1p-8 : 0.0));
            const auto want = GluOf(ir::GluKind::kSwiGlu, g.sum, u.sum, 0);
            const auto act = GluOf(ir::GluKind::kSwiGlu, g.sum, 1, 0);
            const auto tolerance = (1.2 * bg * (std::abs(u.sum) + bu)) + std::abs(act) * bu +
                                   0x1p-20 * std::abs(want) + 1e-30;
            if (declaration->w4a8) {
              diff_sq += (got[index * kN + j] - want) * (got[index * kN + j] - want);
              want_sq += want * want;
            } else {
              EXPECT_LE(std::abs(got[index * kN + j] - want), tolerance);
            }
          }
      if (declaration->w4a8)
        EXPECT_LE(std::sqrt(diff_sq / std::max(want_sq, 1e-30)),
                  *declaration->w4a8 == decode::W4A8Input::kInt8 ? 0.02 : 0.3);
      EXPECT_EQ(cudaGraphExecDestroy(captured), cudaSuccess);
      EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
    }
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

// XM8c: the scale-atoms NVFP4 integer forms through a selected call at N 256
// (whole atoms, Nvfp4W4A8Fits), product and GLU: the call needs its checked
// workspace (absent, short, misaligned to 256 and operand-overlapping ones
// are refused at Bind), the result stays within the bounded error, and a GLU
// whose gate and up hold different layouts is refused.
TEST_F(DecodeGpuTest, SelectedNvfp4IntegerScaleAtomsCheckWorkspaceAndGluLayout) {
  namespace kg = llmp::kernels::ggml;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::ProductsSelectedSource(Encoding::kNvfp4));
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  constexpr std::uint64_t k = 256, n = 256, rows = 3;
  const auto x = MakeInputs(rows, k, rng_);
  std::size_t seen = 0;
  for (const auto& impl : source->Implementations()) {
    const auto declaration = decode::Bind(impl);
    if (!declaration || !declaration->w4a8 ||
        impl.name.find(".scale_atoms.") == std::string::npos ||
        (declaration->tmpl != decode::Template::kVector &&
         declaration->tmpl != decode::Template::kVectorGlu))
      continue;
    ++seen;
    SCOPED_TRACE(impl.name);
    const bool glu = declaration->tmpl == decode::Template::kVectorGlu;
    const auto gate = Upload(MakeWeight(declaration->gate, k, n, 1, rng_));
    const auto up = Upload(MakeWeight(declaration->up, k, n, 1, rng_));
    auto arena = Checked(kg::TensorArena::Create(16));
    const auto gate_operand = SelectedWeight(arena, *gate);
    const auto up_operand = SelectedWeight(arena, *up);
    Buffer y(n * rows * sizeof(float));
    auto input = SelectedActivation(arena, ir::ShapeOf({k, rows}), Encoding::kF32, GGML_TYPE_F32,
                                    x.device->as<void>());
    input.desc.nb = {4, x.stride * 4, x.stride * rows * 4, x.stride * rows * 4};
    std::ranges::copy(input.desc.nb, kg::TensorOf(input.tensor)->nb);
    std::array outputs{SelectedActivation(arena, ir::ShapeOf({n, rows}), Encoding::kF32,
                                          GGML_TYPE_F32, y.as<void>())};
    ir::Node node;
    node.nout = 1;
    std::vector<kg::SelectedOperand> inputs;
    if (glu) {
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu});
      inputs = {gate_operand, up_operand, input};
    } else {
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      inputs = {gate_operand, input};
    }
    auto call = source->Lower(impl, node, inputs, outputs);
    ASSERT_TRUE(call) << Failed(call)->detail;
    const std::uint64_t bytes = (*call)->scratch_bytes();
    ASSERT_GT(bytes, 0U);
    Buffer scratch(bytes + 512);
    const auto base = reinterpret_cast<std::uintptr_t>(scratch.as<void>());
    ASSERT_EQ(base % 256, 0U);
    // No workspace, a short one, a misaligned one, one overlapping the output.
    EXPECT_FALSE((*call)->Bind(impl, *launch, {}));
    EXPECT_FALSE((*call)->Bind(impl, *launch, {.base = base, .bytes = bytes - 1}));
    EXPECT_FALSE((*call)->Bind(impl, *launch, {.base = base + 16, .bytes = bytes}));
    EXPECT_FALSE((*call)->Bind(
        impl, *launch, {.base = reinterpret_cast<std::uintptr_t>(y.as<void>()), .bytes = bytes}));
    auto bound = (*call)->Bind(impl, *launch, {.base = base, .bytes = bytes});
    ASSERT_TRUE(bound) << Failed(bound)->detail;
    ASSERT_TRUE((*bound)->Run(native));
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
    const auto got = y.Get<float>();
    double diff_sq = 0, want_sq = 0;
    for (std::uint64_t r = 0; r < rows; ++r)
      for (std::uint64_t j = 0; j < n; ++j) {
        const double g = DotOf(gate->row(0, j), x.row(r), k).sum;
        const double want =
            glu ? GluOf(ir::GluKind::kSwiGlu, g, DotOf(up->row(0, j), x.row(r), k).sum, 0) : g;
        diff_sq += (got[(r * n) + j] - want) * (got[(r * n) + j] - want);
        want_sq += want * want;
      }
    EXPECT_LE(std::sqrt(diff_sq / std::max(want_sq, 1e-30)),
              *declaration->w4a8 == decode::W4A8Input::kInt8 ? 0.02 : 0.3);
    if (!glu) continue;
    // A split up beside an atoms gate: the integer GLU needs one layout.
    const auto split_up = Upload(MakeWeight(DecoderId::kNvfp4Split, k, n, 1, rng_));
    const std::vector<kg::SelectedOperand> mixed{gate_operand, SelectedWeight(arena, *split_up),
                                                 input};
    auto mixed_call = source->Lower(impl, node, mixed, outputs);
    if (mixed_call)
      EXPECT_FALSE((*mixed_call)->Bind(impl, *launch, {.base = base, .bytes = bytes}));
  }
  EXPECT_EQ(seen, 4U);  // product and GLU, int8 and FP4 input
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

// The selected GLU binds a gate and up whose input-order parts are one
// stored range (the importer's shared input orders, docs/artifact-format.md):
// two operands reading one range exactly are not an overlap, and the run is
// bit for bit the run over two copies of the same order (F11-4: the graph's
// binding refused it, "selected product operand ranges overlap").
TEST_F(DecodeGpuTest, SelectedGluBindsOneSharedInputOrder) {
  namespace kg = llmp::kernels::ggml;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  constexpr std::uint64_t k = 256 + 32, rows = 3;
  const auto x = MakeInputs(rows, k, rng_);
  std::size_t ran = 0;
  for (const auto& impl : source->Implementations()) {
    const auto declaration = decode::Bind(impl);
    if (!declaration || declaration->tmpl != decode::Template::kVectorGlu ||
        declaration->gate != DecoderId::kAffinePermuted ||
        declaration->up != DecoderId::kAffinePermuted)
      continue;
    SCOPED_TRACE(impl.name);
    const HostWeight gate_host =
        MakeWeight(DecoderId::kAffinePermuted, k, kN, 1, rng_, true, 2, 128, 128, true);
    HostWeight up_host =
        MakeWeight(DecoderId::kAffinePermuted, k, kN, 1, rng_, true, 2, 128, 128, true);
    for (std::size_t i = 0; i < up_host.roles.size(); ++i)
      if (up_host.roles[i] == PartRole::kInputOrder)
        for (std::size_t j = 0; j < gate_host.roles.size(); ++j)
          if (gate_host.roles[j] == PartRole::kInputOrder) up_host.bytes[i] = gate_host.bytes[j];
    const auto gate = Upload(gate_host);
    const auto up = Upload(up_host);  // its own copy of the order
    DeviceWeight shared;
    shared.format = up->format;
    shared.parts = up->parts;
    for (auto& part : shared.parts)
      if (part.role == PartRole::kInputOrder)
        for (const auto& g : gate->parts)
          if (g.role == PartRole::kInputOrder) part = g;
    const auto run = [&](const DeviceWeight& up_weight) {
      auto arena = Checked(kg::TensorArena::Create(16));
      auto input = SelectedActivation(arena, ir::ShapeOf({k, rows}), Encoding::kF32, GGML_TYPE_F32,
                                      x.device->as<void>());
      input.desc.nb = {4, x.stride * 4, x.stride * rows * 4, x.stride * rows * 4};
      std::ranges::copy(input.desc.nb, kg::TensorOf(input.tensor)->nb);
      Buffer y(kN * rows * sizeof(float));
      std::array outputs{SelectedActivation(arena, ir::ShapeOf({kN, rows}), Encoding::kF32,
                                            GGML_TYPE_F32, y.as<void>())};
      const std::array inputs{SelectedWeight(arena, *gate), SelectedWeight(arena, up_weight),
                              input};
      ir::Node node;
      node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
      node.nsrc = 3;
      node.nout = 1;
      node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu});
      auto call = source->Lower(impl, node, inputs, outputs);
      EXPECT_TRUE(call) << Failed(call)->detail;
      if (!call) return std::vector<float>{};
      const std::uint64_t bytes = (*call)->scratch_bytes();
      Buffer scratch(std::max<std::uint64_t>(bytes, 16));
      auto bound = (*call)->Bind(
          impl, *launch,
          {.base = bytes == 0 ? 0 : reinterpret_cast<std::uintptr_t>(scratch.as<void>()),
           .bytes = bytes});
      EXPECT_TRUE(bound) << Failed(bound)->detail;
      if (!bound) return std::vector<float>{};
      EXPECT_TRUE((*bound)->Run(native));
      EXPECT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
      return y.Get<float>();
    };
    const auto once = run(shared);
    const auto twice = run(*up);
    ASSERT_EQ(once.size(), kN * rows);
    ASSERT_EQ(twice.size(), kN * rows);
    const bool row_specialized = impl.name.ends_with(".rows");
    for (std::size_t i = 0; i < once.size(); ++i) {
      if (row_specialized) {
        ASSERT_NEAR(once[i], twice[i], std::max(1e-4F, 1e-4F * std::abs(twice[i])))
            << "output " << i;
      } else {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(once[i]), std::bit_cast<std::uint32_t>(twice[i]))
            << "output " << i;
      }
    }
    ++ran;
  }
  EXPECT_GE(ran, 1U);
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, SharedLoweringExecutesOptionalAndStackedRowInterleavedScales) {
  namespace kg = llmp::kernels::ggml;
  namespace co = llmp::components;
  namespace pl = llmp::planner;
  namespace kn = llmp::kernels;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::DecodeResidentSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  auto registry = Checked(execution::Registry::Create(source->Implementations()));
  constexpr std::uint64_t k = 256, rows = 3, activation_bytes = 1U << 20;
  const ir::WeightRef ref_weight{.stage = 0, .component = 7, .role = 0};
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = arch_, .features = execution::kBf16Mma};
  for (const bool scale : {false, true}) {
    for (const std::uint8_t stacked : {std::uint8_t{1}, std::uint8_t{2}}) {
      for (const std::uint64_t batches : {1U, 2U}) {
        const auto weight =
            Upload(MakeWeight(DecoderId::kNvfp4Interleaved, k, kN, batches, rng_, scale, stacked));
        const auto x = Normal(k * rows * batches, rng_);
        std::vector<std::int32_t> ids(rows * batches);
        for (std::size_t i = 0; i < ids.size(); ++i)
          ids[i] = static_cast<std::int32_t>(i % 3 == 0 ? 0 : i % 3 == 1 ? kN / 2 : kN - 1);
        for (const bool gather : {false, true}) {
          SCOPED_TRACE(
              std::format("scale{} stacks{} batches{} gather{}", scale, stacked, batches, gather));
          ir::Builder builder;
          builder.SetOwner(0);
          const auto w = builder.Weight(weight->format, ref_weight);
          const auto input =
              builder.Input(gather ? ir::Dense(Encoding::kI32, ir::ShapeOf({rows, batches}))
                                   : ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows, batches})));
          builder.Output(gather ? builder.GetRows(w, input) : builder.MatMul(w, input));
          auto graph = std::move(builder).Finish();
          ASSERT_TRUE(graph) << graph.error().detail;
          std::vector<std::pair<std::string, PartRole>> parts;
          for (const auto& part : weight->parts)
            parts.emplace_back(std::format("part{}", parts.size()), part.role);
          const std::array weights{co::StepWeight{.tensor = w, .ref = ref_weight, .parts = parts}};
          auto plan = pl::Plan(graph->Clone(), registry, device, {},
                               {.staged = std::vector<ir::TensorId>{input}});
          ASSERT_TRUE(plan) << plan.error().detail;
          Buffer activations(activation_bytes);
          const kn::Addresses addresses{
              .weight = [&](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
                if (ref != ref_weight) return 0;
                const auto at = std::ranges::find(weight->parts, role, &decode::DevicePart::role);
                return at == weight->parts.end() ? 0
                                                 : reinterpret_cast<std::uintptr_t>(at->address);
              },
              .weight_rows = {},
              .state = {},
              .save = {},
              .activations = reinterpret_cast<std::uintptr_t>(activations.as<void>()),
              .activation_bytes = activation_bytes};
          auto lowered = kg::LowerStep(
              {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights},
               addresses},
              registry, {}, {.selected_source = source.get()});
          ASSERT_TRUE(lowered) << lowered.error().detail;
          ASSERT_EQ(lowered->selected.size(), 1U);
          ASSERT_EQ(lowered->inputs.size(), 1U);
          const auto input_bytes =
              gather ? ids.size() * sizeof(std::int32_t) : x.size() * sizeof(float);
          ASSERT_EQ(lowered->inputs[0].bytes, input_bytes);
          ASSERT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(lowered->inputs[0].device_address),
                                    gather ? static_cast<const void*>(ids.data())
                                           : static_cast<const void*>(x.data()),
                                    input_bytes, cudaMemcpyHostToDevice,
                                    static_cast<cudaStream_t>(native.handle)),
                    cudaSuccess);
          const auto& selected = lowered->selected[0];
          auto bound = selected.call->Bind(*selected.implementation, *launch, {});
          ASSERT_TRUE(bound) << Failed(bound)->detail;
          ASSERT_TRUE((*bound)->Run(native));
          ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
          const auto width = gather ? k : kN;
          std::vector<float> got(width * rows * batches);
          ASSERT_EQ(cudaMemcpy(got.data(), selected.tensor->data, got.size() * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    cudaSuccess);
          for (std::uint64_t b = 0; b < batches; ++b)
            for (std::uint64_t r = 0; r < rows; ++r)
              for (std::uint64_t j = 0; j < width; ++j) {
                const auto at = b * rows + r;
                if (gather) {
                  EXPECT_EQ(got[at * width + j],
                            weight->row(b, static_cast<std::uint64_t>(ids[at]))[j]);
                } else {
                  const auto dot = DotOf(weight->row(b, j), x.data() + at * k, k);
                  EXPECT_LE(std::abs(got[at * width + j] - dot.sum),
                            Bound(dot, Tolerance(DecoderId::kNvfp4Interleaved, false, k)));
                }
              }
        }
      }
    }
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, SharedLoweringExecutesWholeWeightRegroupedProducts) {
  namespace kg = llmp::kernels::ggml;
  namespace co = llmp::components;
  namespace pl = llmp::planner;
  namespace kn = llmp::kernels;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::DecodeResidentSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  auto registry = Checked(execution::Registry::Create(source->Implementations()));
  constexpr std::uint64_t n = 128, groups = 2, rows = 3, activation_bytes = 1U << 20;
  const ir::WeightRef ref_weight{.stage = 0, .component = 7, .role = 0};
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = arch_, .features = execution::kBf16Mma};

  struct Case {
    DecoderId decoder;
    std::uint8_t stacked = 1;
    bool tensor_scale = false;
    std::uint32_t block_rows = 1;
  };

  const std::array cases{
      Case{.decoder = DecoderId::kNvfp4Split, .stacked = 1, .tensor_scale = true},
      Case{.decoder = DecoderId::kNvfp4Split, .stacked = 2, .tensor_scale = true},
      Case{.decoder = DecoderId::kNvfp4Interleaved, .stacked = 1, .tensor_scale = false},
      Case{.decoder = DecoderId::kMxfp8Split, .stacked = 1},
      Case{.decoder = DecoderId::kMxfp4Split, .stacked = 1},
      Case{.decoder = DecoderId::kAffineSplit, .stacked = 1},
      Case{.decoder = DecoderId::kFp8ScaledSplit, .stacked = 1, .block_rows = 1},
      Case{.decoder = DecoderId::kQ8_0Blocks, .stacked = 1},
      Case{.decoder = DecoderId::kBf16Dense, .stacked = 1},
      Case{.decoder = DecoderId::kF16Dense, .stacked = 1},
      Case{.decoder = DecoderId::kQ1_0Blocks, .stacked = 1},
      Case{.decoder = DecoderId::kIq1MBlocks, .stacked = 1},
      Case{.decoder = DecoderId::kTq1_0Blocks, .stacked = 1},
      Case{.decoder = DecoderId::kTq2_0Blocks, .stacked = 1},
      Case{.decoder = DecoderId::kQ8_1Blocks, .stacked = 1},
      Case{.decoder = DecoderId::kQ8_KBlocks, .stacked = 1},
  };

  for (const auto& c_info : cases) {
    SCOPED_TRACE(std::format("decoder {} stacked {} scale {}", decode::DecoderName(c_info.decoder),
                             c_info.stacked, c_info.tensor_scale));
    const std::uint64_t k = KFor(c_info.decoder);
    const auto host_weight = MakeWeight(c_info.decoder, k, n * groups, 1, rng_, c_info.tensor_scale,
                                        c_info.stacked, c_info.block_rows, 128);
    const auto weight = Upload(host_weight);
    const auto x = Normal(k * rows * groups, rng_);

    ir::Builder builder;
    builder.SetOwner(0);
    const auto w = builder.Weight(weight->format, ref_weight);
    const auto regrouped = builder.Reshape(w, ir::ShapeOf({k, n, groups}));
    const auto input = builder.Input(ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows, groups})));
    const auto output = builder.MatMul(regrouped, input);
    builder.Output(output);
    auto graph = std::move(builder).Finish();
    ASSERT_TRUE(graph) << graph.error().detail;

    // Check CPU reference executor
    auto reference = ref::Executor::Create(*graph);
    ASSERT_TRUE(reference) << reference.error().detail;
    std::vector<ref::PartView> ref_parts;
    for (std::size_t i = 0; i < host_weight.roles.size(); ++i) {
      ref_parts.push_back(ref::PartView{
          .role = host_weight.roles[i],
          .bytes = std::as_bytes(std::span(host_weight.bytes[i])),
      });
    }
    ASSERT_TRUE(reference->Bind(w, ref_parts));
    ASSERT_TRUE(reference->BindValues(input, x));
    ASSERT_TRUE(reference->Run());
    const auto ref_y = reference->Values(output);
    ASSERT_TRUE(ref_y);

    // Plan & Lower on GPU
    std::vector<std::pair<std::string, PartRole>> parts;
    for (const auto& part : weight->parts)
      parts.emplace_back(std::format("part{}", parts.size()), part.role);
    const std::array weights{co::StepWeight{.tensor = w, .ref = ref_weight, .parts = parts}};
    auto plan = pl::Plan(graph->Clone(), registry, device, {},
                         {.staged = std::vector<ir::TensorId>{input}});
    ASSERT_TRUE(plan) << plan.error().detail;

    Buffer activations(activation_bytes);
    const kn::Addresses addresses{
        .weight = [&](const ir::WeightRef& ref, PartRole role) -> std::uint64_t {
          if (ref != ref_weight) return 0;
          const auto at = std::ranges::find(weight->parts, role, &decode::DevicePart::role);
          return at == weight->parts.end() ? 0 : reinterpret_cast<std::uintptr_t>(at->address);
        },
        .weight_rows = {},
        .state = {},
        .save = {},
        .activations = reinterpret_cast<std::uintptr_t>(activations.as<void>()),
        .activation_bytes = activation_bytes};

    auto lowered = kg::LowerStep(
        {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights}, addresses},
        registry, {}, {.selected_source = source.get()});
    ASSERT_TRUE(lowered) << lowered.error().detail;
    ASSERT_EQ(lowered->selected.size(), 1U);
    ASSERT_EQ(lowered->inputs.size(), 1U);

    const auto input_bytes = x.size() * sizeof(float);
    ASSERT_EQ(lowered->inputs[0].bytes, input_bytes);
    ASSERT_EQ(cudaMemcpyAsync(reinterpret_cast<void*>(lowered->inputs[0].device_address), x.data(),
                              input_bytes, cudaMemcpyHostToDevice,
                              static_cast<cudaStream_t>(native.handle)),
              cudaSuccess);

    const auto& selected = lowered->selected[0];
    auto bound = selected.call->Bind(*selected.implementation, *launch, {});
    ASSERT_TRUE(bound) << Failed(bound)->detail;
    ASSERT_TRUE((*bound)->Run(native));
    ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

    std::vector<float> got(n * rows * groups);
    ASSERT_EQ(cudaMemcpy(got.data(), selected.tensor->data, got.size() * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);

    const double tol = Tolerance(c_info.decoder, false, k);
    for (std::uint64_t g = 0; g < groups; ++g) {
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t j = 0; j < n; ++j) {
          const auto at = (g * rows + r) * n + j;
          const auto x_at = (g * rows + r) * k;
          const auto dot = DotOf(weight->row(0, g * n + j), x.data() + x_at, k);
          const double tol_bound = Bound(dot, tol);
          EXPECT_LE(std::abs(got[at] - dot.sum), tol_bound);
          EXPECT_LE(std::abs((*ref_y)[at] - dot.sum), tol_bound);
          EXPECT_LE(std::abs(got[at] - (*ref_y)[at]), 2.0 * tol_bound);
        }
      }
    }
  }

  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, CombinedRegistryExecutesBatchedNativeFallbacks) {
  namespace kg = llmp::kernels::ggml;
  namespace co = llmp::components;
  namespace pl = llmp::planner;
  namespace kn = llmp::kernels;
  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::DecodeResidentSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  auto implementations = kg::Implementations();
  auto decoders = source->Implementations();
  implementations.insert(implementations.end(), decoders.begin(), decoders.end());
  auto registry = Checked(execution::Registry::Create(std::move(implementations)));
  const pl::DeviceFacts device{
      .device_class = "sm_121", .arch = arch_, .features = execution::kBf16Mma};
  constexpr std::uint64_t rows = 3, batches = 2, activation_bytes = 1U << 20;
  const ir::WeightRef ref{.stage = 0, .component = 7, .role = 0};
  for (const bool gather : {false, true}) {
    for (const std::uint64_t weight_batches : {1U, 2U}) {
      if (gather && weight_batches == 1) continue;
      for (const auto decoder :
           {gather ? DecoderId::kNvfp4GgmlBlocks : DecoderId::kMxfp8Split, DecoderId::kQ1_0Blocks,
            DecoderId::kIq1MBlocks, DecoderId::kTq1_0Blocks, DecoderId::kTq2_0Blocks,
            DecoderId::kQ8_1Blocks, DecoderId::kQ8_KBlocks}) {
        const std::uint64_t k = 256;
        const auto weight = Upload(MakeWeight(decoder, k, kN, weight_batches, rng_));
        const auto x = Normal(k * rows * batches, rng_);
        const std::vector<std::int32_t> ids{0, 68, 135, 135, 0, 68};
        ir::Builder builder;
        builder.SetOwner(0);
        const auto w = builder.Weight(weight->format, ref);
        const auto input =
            builder.Input(gather ? ir::Dense(Encoding::kI32, ir::ShapeOf({rows, batches}))
                                 : ir::Dense(Encoding::kF32, ir::ShapeOf({k, rows, batches})));
        builder.Output(gather ? builder.GetRows(w, input) : builder.MatMul(w, input));
        auto graph = std::move(builder).Finish();
        ASSERT_TRUE(graph) << graph.error().detail;
        std::vector<std::pair<std::string, PartRole>> parts;
        for (const auto& part : weight->parts)
          parts.emplace_back(std::format("part{}", parts.size()), part.role);
        const std::array weights{co::StepWeight{.tensor = w, .ref = ref, .parts = parts}};
        auto plan = pl::Plan(graph->Clone(), registry, device, {},
                             {.staged = std::vector<ir::TensorId>{input}});
        ASSERT_TRUE(plan) << plan.error().detail;
        ASSERT_EQ(plan->steps.size(), 1U);
        EXPECT_EQ(registry.at(plan->steps[0].implementation).name,
                  decode::ImplementationName(
                      {.tmpl = gather ? decode::Template::kRows : decode::Template::kVector,
                       .gate = decoder,
                       .up = decoder}));
        Buffer activations(activation_bytes);
        const kn::Addresses addresses{
            .weight = [&](const ir::WeightRef& key, PartRole role) -> std::uint64_t {
              if (key != ref) return 0;
              const auto at = std::ranges::find(weight->parts, role, &decode::DevicePart::role);
              return at == weight->parts.end() ? 0 : reinterpret_cast<std::uintptr_t>(at->address);
            },
            .weight_rows = {},
            .state = {},
            .save = {},
            .activations = reinterpret_cast<std::uintptr_t>(activations.as<void>()),
            .activation_bytes = activation_bytes};
        auto lowered = kg::LowerStep(
            {*plan, co::GraphBuildIO{*graph, graph->inputs(), graph->outputs(), weights},
             addresses},
            registry, {}, {.selected_source = source.get()});
        ASSERT_TRUE(lowered) << lowered.error().detail;
        ASSERT_EQ(lowered->selected.size(), 1U);
        ASSERT_EQ(lowered->inputs.size(), 1U);
        const auto bytes = gather ? ids.size() * sizeof(std::int32_t) : x.size() * sizeof(float);
        ASSERT_EQ(
            cudaMemcpyAsync(
                reinterpret_cast<void*>(lowered->inputs[0].device_address),
                gather ? static_cast<const void*>(ids.data()) : static_cast<const void*>(x.data()),
                bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(native.handle)),
            cudaSuccess);
        const auto& selected = lowered->selected[0];
        auto bound = selected.call->Bind(*selected.implementation, *launch, {});
        ASSERT_TRUE(bound) << Failed(bound)->detail;
        ASSERT_TRUE((*bound)->Run(native));
        ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
        const auto width = gather ? k : kN;
        std::vector<float> got(width * rows * batches);
        ASSERT_EQ(cudaMemcpy(got.data(), selected.tensor->data, got.size() * sizeof(float),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (std::uint64_t b = 0; b < batches; ++b)
          for (std::uint64_t r = 0; r < rows; ++r)
            for (std::uint64_t j = 0; j < width; ++j) {
              const auto at = b * rows + r;
              const auto matrix = weight_batches == 1 ? 0 : b;
              if (gather) {
                EXPECT_EQ(got[at * width + j],
                          weight->row(matrix, static_cast<std::uint64_t>(ids[at]))[j]);
              } else {
                const auto dot = DotOf(weight->row(matrix, j), x.data() + at * k, k);
                EXPECT_LE(std::abs(got[at * width + j] - dot.sum),
                          Bound(dot, Tolerance(decoder, false, k)));
              }
            }
      }
    }
  }
  const auto fence = Checked(execution->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(execution->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(execution->Release(fence));
  launch.reset();
  EXPECT_TRUE(execution->DestroyStream(stream));
}

TEST_F(DecodeGpuTest, Fp8ScaledStackedAndRaggedGrids) {
  constexpr std::uint64_t k = 272;
  constexpr std::uint32_t block_rows = 32, block_cols = 128;
  for (const std::uint8_t stacked : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{3}}) {
    const std::uint64_t n = stacked == 3 ? 138 : 136;
    SCOPED_TRACE(std::format("stacked {} n {} k {}", stacked, n, k));
    const auto w = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, k, n, 1, rng_, false, stacked,
                                     block_rows, block_cols));
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      for (const std::uint64_t rows : {1ULL, 3ULL, 16ULL, 64ULL}) {
        if (t == decode::Template::kVector && rows > decode::kMaxVectorRows) continue;
        SCOPED_TRACE(std::format("{}.fp8_scaled.split rows {}", decode::TemplateName(t), rows));
        const Inputs x = MakeInputs(rows, k, rng_);
        const std::uint64_t y_stride = kOutputs + 2;
        const Buffer y(rows * y_stride * sizeof(float));
        const auto ran = RunProduct(t, *w, x, y, y_stride);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ExpectProduct(y.Get<float>(), y_stride, x, *w, 0,
                      Tolerance(DecoderId::kFp8ScaledSplit, t == decode::Template::kMatrix, k),
                      std::format("{}.fp8_scaled stacked {}", decode::TemplateName(t), stacked));
      }
    }
  }
}

TEST_F(DecodeGpuTest, Fp8ScaledBlockShapes) {
  struct ShapeParam {
    std::uint32_t block_rows;
    std::uint32_t block_cols;
    std::uint64_t k;
  };
  const std::array<ShapeParam, 5> shapes = {{
      {.block_rows = 128, .block_cols = 128, .k = 256},
      {.block_rows = 64, .block_cols = 64, .k = 256},
      {.block_rows = 32, .block_cols = 16, .k = 256},
      {.block_rows = 1, .block_cols = 32, .k = 256},
      {.block_rows = 32, .block_cols = 24, .k = 288},
  }};
  for (const auto& sp : shapes) {
    SCOPED_TRACE(
        std::format("block_rows {} block_cols {} k {}", sp.block_rows, sp.block_cols, sp.k));
    const auto w = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, sp.k, kN, 1, rng_, false, 1,
                                     sp.block_rows, sp.block_cols));
    for (const decode::Template t :
         {decode::Template::kVector, decode::Template::kMatrix, decode::Template::kMatrixFma}) {
      for (const std::uint64_t rows : {1ULL, 16ULL, 64ULL}) {
        if (t == decode::Template::kVector && rows > decode::kMaxVectorRows) continue;
        SCOPED_TRACE(std::format("{}.fp8_scaled rows {}", decode::TemplateName(t), rows));
        const Inputs x = MakeInputs(rows, sp.k, rng_);
        const std::uint64_t y_stride = kOutputs + 1;
        const Buffer y(rows * y_stride * sizeof(float));
        const auto ran = RunProduct(t, *w, x, y, y_stride);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ExpectProduct(y.Get<float>(), y_stride, x, *w, 0,
                      Tolerance(DecoderId::kFp8ScaledSplit, t == decode::Template::kMatrix, sp.k),
                      std::format("{}.fp8_scaled shape ({}, {})", decode::TemplateName(t),
                                  sp.block_rows, sp.block_cols));
      }
    }
    const std::vector<std::int32_t> ids = Iota(static_cast<std::int32_t>(kN));
    const Buffer d_ids(ids);
    const Buffer out(kN * sp.k * sizeof(float));
    ASSERT_TRUE(decode::RunRows({.weight = w->weight(),
                                 .ids = d_ids.as<std::int32_t>(),
                                 .count = kN,
                                 .out = out.as<float>(),
                                 .out_stride = sp.k},
                                nullptr)
                    .has_value());
    const std::vector<float> rows = out.Get<float>();
    for (std::uint64_t i = 0; i < kN * sp.k; ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(rows[i]), std::bit_cast<std::uint32_t>(w->values[i]))
          << "value " << i;
    }
  }
}

TEST_F(DecodeGpuTest, Fp8ScaledMixedGroupedRouting) {
  constexpr std::uint64_t kExperts = 6;
  constexpr std::uint64_t kUsed = 3;
  constexpr std::uint64_t tokens = 16;
  constexpr std::uint64_t pairs = tokens * kUsed;
  constexpr std::uint64_t groups = std::min(pairs, kExperts);
  std::vector<std::int32_t> ids(pairs);
  for (auto& i : ids) i = static_cast<std::int32_t>(rng_() % kExperts);

  for (const DecoderId id :
       {DecoderId::kFp8ScaledSplit, DecoderId::kMxfp8Split, DecoderId::kNvfp4Split}) {
    SCOPED_TRACE(decode::DecoderName(id));
    const std::uint64_t k = KFor(id);
    const auto w = Upload(MakeWeight(id, k, kN, kExperts, rng_));
    std::vector<decode::Operand> operands;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      const auto op = decode::OperandOf(w->weight(e));
      ASSERT_TRUE(op.has_value()) << op.error();
      operands.push_back(*op);
    }
    const auto pitch = [&](auto member) -> std::uint64_t {
      const auto a = reinterpret_cast<std::uintptr_t>(operands[0].*member);
      const auto b = reinterpret_cast<std::uintptr_t>(operands[1].*member);
      return a == 0 ? 0 : b - a;
    };
    auto one = w->format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;

    const Inputs x = MakeInputs(tokens, k, rng_);
    const Buffer d_ids(ids);
    const Buffer table(groups * sizeof(decode::Operand));
    const Buffer offsets((groups + 1) * sizeof(std::int32_t));
    const Buffer rows(pairs * sizeof(std::int32_t));
    const Buffer out_rows(pairs * sizeof(std::int32_t));
    const std::uint64_t y_stride = kOutputs + 2;
    const Buffer y(pairs * y_stride * sizeof(float));
    y.Fill(0);

    const decode::ResidentRoute route{.first = operands[0],
                                      .data_pitch = pitch(&decode::Operand::data),
                                      .scales_pitch = pitch(&decode::Operand::scales),
                                      .tensor_scale_pitch = pitch(&decode::Operand::tensor_scale),
                                      .biases_pitch = pitch(&decode::Operand::biases),
                                      .input_order_pitch = pitch(&decode::Operand::input_order),
                                      .experts = kExperts,
                                      .ids = d_ids.as<std::int32_t>(),
                                      .ids_stride = kUsed,
                                      .used = kUsed,
                                      .tokens = static_cast<std::uint32_t>(tokens),
                                      .per_slot_input = false,
                                      .groups = static_cast<std::uint32_t>(groups),
                                      .descriptors = table.as<decode::Operand>(),
                                      .offsets = offsets.as<std::int32_t>(),
                                      .pair_rows = rows.as<std::int32_t>(),
                                      .pair_out = out_rows.as<std::int32_t>(),
                                      .y = y.as<float>(),
                                      .y_stride = y_stride,
                                      .y_outputs = kOutputs};
    ASSERT_TRUE(decode::PrepareResidentRoute(route, nullptr).has_value());
    const auto ran = decode::RunGrouped({.format = one,
                                         .experts = table.as<decode::Operand>(),
                                         .experts_count = groups,
                                         .first = kFirst,
                                         .outputs = kOutputs,
                                         .offsets = offsets.as<std::int32_t>(),
                                         .pair_rows = rows.as<std::int32_t>(),
                                         .pair_out = out_rows.as<std::int32_t>(),
                                         .pairs = pairs,
                                         .x = x.device->as<float>(),
                                         .x_rows = tokens,
                                         .x_stride = x.stride,
                                         .y = y.as<float>(),
                                         .y_rows = pairs,
                                         .y_stride = y_stride,
                                         .rows_hint = tokens},
                                        nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_y = y.Get<float>();
    for (std::size_t p = 0; p < pairs; ++p) {
      const auto e = ids[p];
      if (e < 0 || static_cast<std::uint64_t>(e) >= kExperts) continue;
      const auto t = p / kUsed;
      for (std::uint64_t j = 0; j < kOutputs; ++j) {
        const auto dot = DotOf(w->row(static_cast<std::uint64_t>(e), kFirst + j), x.row(t), k);
        EXPECT_LE(std::abs(got_y[p * y_stride + j] - dot.sum), Bound(dot, Tolerance(id, true, k)));
      }
    }
  }
}

// Basis inputs expose each decoded byte through the real vector module. Exact
// finite half scales times signed bytes are exactly representable in F32.
TEST_F(DecodeGpuTest, Q8VectorPackedAlignmentAndSignedScaleBytes) {
  constexpr std::array<std::uint16_t, 8> scales{0x3c00, 0xbc00, 0x0001, 0x7bff,
                                                0x0000, 0x8000, 0x8001, 0xfbff};
  constexpr std::uint64_t n = 8, rows = 16, guard = 16, stride = 12;
  for (const std::uint64_t blocks : {1U, 2U, 3U}) {
    const auto k = blocks * 32;
    for (const std::size_t offset : {0U, 2U}) {
      SCOPED_TRACE(std::format("blocks={} offset={}", blocks, offset));
      std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n * blocks * 34) + offset, 0x6d);
      for (std::uint64_t output = 0; output < n; ++output) {
        for (std::uint64_t block = 0; block < blocks; ++block) {
          const auto base = offset + static_cast<std::size_t>((output * blocks + block) * 34);
          const auto scale = scales[static_cast<std::size_t>((output + block) % scales.size())];
          std::memcpy(bytes.data() + base, &scale, sizeof scale);
          for (std::size_t q = 0; q < 32; ++q)
            bytes[base + 2 + q] =
                static_cast<std::uint8_t>((q * 127 + output * 61 + block * 17) & 255U);
        }
      }
      Buffer weights(bytes);
      const std::array parts{decode::DevicePart{
          PartRole::kData, weights.as<std::uint8_t>() + offset, bytes.size() - offset}};
      const format::TensorFormat format{.encoding = Encoding::kQ8_0,
                                        .layout = Layout::kGgmlBlocks,
                                        .shape = format::ShapeOf(std::array{k, n}).value()};
      for (std::uint64_t first_k = 0; first_k < k; first_k += rows) {
        std::vector<float> inputs(static_cast<std::size_t>(rows * (k + 4)), 0.0f);
        for (std::uint64_t row = 0; row < rows; ++row)
          inputs[static_cast<std::size_t>(row * (k + 4) + first_k + row)] = 1.0f;
        Buffer x(inputs), y(static_cast<std::size_t>((2 * guard + rows * stride) * sizeof(float)));
        y.Fill(0xa5);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const decode::Product product{.weight = {.format = format, .parts = parts},
                                      .outputs = n,
                                      .x = x.as<float>(),
                                      .rows = rows,
                                      .x_stride = k + 4,
                                      .y = y.as<float>() + guard,
                                      .y_stride = stride};
        ASSERT_TRUE(decode::RunVector(product, nullptr).has_value());
        const auto result = y.Get<float>();
        for (std::size_t i = 0; i < result.size(); ++i) {
          const bool active = i >= guard && i < guard + rows * stride && (i - guard) % stride < n;
          if (!active) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(result[i]), 0xa5a5a5a5U);
            continue;
          }
          const auto output = (i - guard) % stride;
          const auto element = first_k + (i - guard) / stride;
          const auto base = offset + (output * blocks + element / 32) * 34;
          std::uint16_t scale;
          std::memcpy(&scale, bytes.data() + base, sizeof scale);
          const auto quant = std::bit_cast<std::int8_t>(bytes[base + 2 + element % 32]);
          float expected = ggml_fp16_to_fp32(scale) * static_cast<float>(quant);
          // The vector reduction adds positive zero to signed zero products.
          if (expected == 0.0f) expected = 0.0f;
          ASSERT_EQ(std::bit_cast<std::uint32_t>(result[i]),
                    std::bit_cast<std::uint32_t>(expected));
        }
      }
      EXPECT_EQ(weights.Get<std::uint8_t>(), bytes);
    }
  }
}

// E4M3FN's value of a code, and the nearest code of a value (ties to an even
// mantissa, saturating at ±448), as the device's satfinite conversion rounds.
double E4m3Value(std::uint32_t c) {
  const std::uint32_t e = (c >> 3U) & 0xFU, m = c & 7U;
  const double v =
      e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + (m / 8.0), static_cast<int>(e) - 7);
  return (c & 0x80U) != 0 ? -v : v;
}
double E4m3Round(double x) {
  const double a = std::min(std::abs(x), 448.0);
  std::uint32_t best = 0;
  for (std::uint32_t c = 1; c <= 0x7EU; ++c) {
    const double d = std::abs(E4m3Value(c) - a), b = std::abs(E4m3Value(best) - a);
    if (d < b || (d == b && (c & 1U) == 0)) best = c;
  }
  return x < 0 ? -E4m3Value(best) : E4m3Value(best);
}

// The block-FP8 prefill GEMM (FP8P) on sm_121a: the checkpoint-declared W8A8
// product, each input row and 128-value group quantized to E4M3 with scale
// max |x| / 448, both operands' scales per K block. Matches that arithmetic
// (emulated in F64) within F32 accumulation, across the narrow (<= 256 rows)
// and wide tiles, stacked projections and a slice from a block row; refused
// with y untouched for an undeclared weight, short scratch or a misaligned
// output; and off sm_121 the declaration is absent.
TEST_F(DecodeGpuTest, Fp8GemmMatchesTheDeclaredW8A8Product) {
  const auto all = decode::Implementations();
  const auto declared = std::ranges::find_if(all, [](const execution::Implementation& i) {
    return i.name.find("fp8_gemm") != std::string::npos;
  });
  ASSERT_EQ(declared != all.end(), decode::fp8::Available());
  if (arch_ != 121) {
    // Declared where the build has sm_121a SASS, gated by capability flags.
    if (declared != all.end()) {
      const std::uint32_t needs = declared->capability->device.needs;
      EXPECT_NE(execution::FeaturesForArch(static_cast<std::uint32_t>(arch_)) & needs, needs)
          << "fp8_gemm admits sm_" << arch_;
    }
    GTEST_SKIP() << "the FP8 GEMM is sm_121a's";
  }
  ASSERT_TRUE(declared != all.end());
  struct Case {
    std::uint64_t k, n;
    std::uint8_t stacked;
    std::uint64_t first, outputs, rows;
  };
  for (const Case c : {Case{512, 768, 1, 0, 768, 64}, Case{1024, 512, 2, 0, 512, 300},
                       Case{256, 384, 3, 128, 256, 257}, Case{384, 256, 1, 0, 256, 1}}) {
    const std::string what = std::format("k {} n {} stacked {} [{}, +{}) rows {}", c.k, c.n,
                                         c.stacked, c.first, c.outputs, c.rows);
    SCOPED_TRACE(what);
    HostWeight host =
        MakeWeight(DecoderId::kFp8ScaledSplit, c.k, c.n, 1, rng_, false, c.stacked, 128, 128);
    host.format.params.fp8_inputs = true;
    const auto w = Upload(host);
    const Inputs x = MakeInputs(c.rows, c.k, rng_);
    const std::uint64_t y_stride = c.outputs + 4;
    const std::vector<float> poison(c.rows * y_stride, std::numeric_limits<float>::quiet_NaN());
    const Buffer y(poison);
    const std::uint64_t need = decode::Fp8GemmScratch(c.k, c.outputs, c.rows);
    const Buffer scratch(need);
    decode::Product p{.weight = w->weight(),
                      .first = c.first,
                      .outputs = c.outputs,
                      .x = x.device->as<float>(),
                      .rows = c.rows,
                      .x_stride = x.stride,
                      .y = y.as<float>(),
                      .y_stride = y_stride,
                      .scratch = scratch.as<void>(),
                      .scratch_bytes = need};
    auto short_scratch = p;
    short_scratch.scratch_bytes = need - 1;
    EXPECT_FALSE(decode::RunFp8Gemm(short_scratch, nullptr).has_value());
    auto misaligned = p;
    misaligned.y = y.as<float>() + 1;
    misaligned.y_stride = y_stride - 1;
    EXPECT_FALSE(decode::RunFp8Gemm(misaligned, nullptr).has_value());
    HostWeight undeclared = host;
    undeclared.format.params.fp8_inputs = false;
    const auto u = Upload(undeclared);
    auto weight_only = p;
    weight_only.weight = u->weight();
    EXPECT_FALSE(decode::RunFp8Gemm(weight_only, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (const float v : y.Get<float>()) ASSERT_TRUE(std::isnan(v)) << "a refusal wrote y";
    const auto ran = decode::RunFp8Gemm(p, nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const std::vector<float> got = y.Get<float>();
    for (std::uint64_t t = 0; t < c.rows; ++t) {
      // The row's quantized input, as the checkpoint defines it.
      std::vector<double> q(c.k), s(c.k / 128);
      for (std::uint64_t g = 0; g < c.k / 128; ++g) {
        double m = 0;
        for (std::uint64_t i = 0; i < 128; ++i)
          m = std::max(m, static_cast<double>(std::abs(x.row(t)[(g * 128) + i])));
        s[g] = static_cast<double>(std::max(static_cast<float>(m), 1e-10F) / 448.0F);
        for (std::uint64_t i = 0; i < 128; ++i)
          q[(g * 128) + i] =
              E4m3Round(static_cast<double>(x.row(t)[(g * 128) + i] / static_cast<float>(s[g])));
      }
      for (std::uint64_t j = 0; j < c.outputs; ++j) {
        const float* wr = w->row(0, c.first + j);
        double want = 0, magnitude = 0;
        for (std::uint64_t i = 0; i < c.k; ++i) {
          const double term = q[i] * s[i / 128] * static_cast<double>(wr[i]);
          want += term;
          magnitude += std::abs(term);
        }
        const double error = std::abs(static_cast<double>(got[(t * y_stride) + j]) - want);
        ASSERT_LE(error, (1e-5 * magnitude) + 1e-12)
            << what << ": row " << t << " output " << j << " want " << want;
      }
      for (std::uint64_t j = c.outputs; j < y_stride; ++j)
        ASSERT_TRUE(std::isnan(got[(t * y_stride) + j])) << "wrote past the outputs";
    }
  }
}

TEST_F(DecodeGpuTest, Q1AndPq2VectorQ8MatchesQuantizedProductAndIsRowInvariant) {
  struct ShapeCase {
    std::uint64_t k;
    std::uint64_t n;
    std::uint64_t first;
    std::uint64_t outputs;
    std::vector<std::uint64_t> rows_list;
  };
  const std::vector<ShapeCase> cases = {
      {.k = 256,
       .n = kN,
       .first = kFirst,
       .outputs = kOutputs,
       .rows_list = {1, 2, 3, 4, 5, 8, 9, 16}},
      {.k = 1280, .n = kN, .first = kFirst, .outputs = kOutputs, .rows_list = {1, 2, 3, 4, 8, 16}},
      // Exercise outputs in (128, 2048] and > 2048, plus k >= 4096 for the coalesced uint4 smem
      // path + tail chunks in Cols == 1.
      {.k = 256, .n = 300, .first = 8, .outputs = 260, .rows_list = {1, 2, 4}},
      {.k = 5120, .n = 160, .first = 8, .outputs = 140, .rows_list = {1, 2, 4, 8}},
      {.k = 256, .n = 2100, .first = 16, .outputs = 2060, .rows_list = {1, 2, 3, 4, 5, 8, 9}},
      // Exercise wide outputs with non-multiple-of-32 outputs and K=5120.
      {.k = 5120, .n = 4112, .first = 8, .outputs = 4097, .rows_list = {1, 2, 3, 4, 8}},
      // Exercise 128/64-chunk burst + 32-chunk remainder + scalar tail at rows=3,4.
      {.k = 5376, .n = 260, .first = 4, .outputs = 250, .rows_list = {1, 2, 3, 4, 5, 8}},
      // Exercise k > 8192 (Bonsai-27B down_proj regime) WarpMulti Outs=2 and C1 warp-per-row.
      {.k = 10240, .n = 1040, .first = 8, .outputs = 1024, .rows_list = {1, 2, 3, 4, 5}},
  };
  for (const DecoderId id : {DecoderId::kQ1_0Blocks, DecoderId::kPq2_0Blocks}) {
    for (const auto& sc : cases) {
      SCOPED_TRACE(
          std::format("{} K{} N{} out{}", decode::DecoderName(id), sc.k, sc.n, sc.outputs));
      const auto w = Upload(MakeWeight(id, sc.k, sc.n, 1, rng_));
      const auto up = Upload(MakeWeight(id, sc.k, sc.n, 1, rng_));
      const Inputs x16 = MakeInputs(16, sc.k, rng_);
      std::vector<float> row0_vec;
      std::vector<float> row0_vec_warp;
      std::vector<float> row0_vec_mma;
      std::vector<float> row0_glu;
      std::vector<float> row0_glu_warp;
      std::vector<float> row0_glu_mma;
      for (const std::uint64_t rows : sc.rows_list) {
        const bool mma_regime = sc.outputs > 128 && rows >= 5;
        const Buffer y(rows * sc.outputs * sizeof(float));
        const std::uint64_t scratch_bytes = decode::VectorQ8Scratch(sc.k, rows);
        const Buffer scratch(scratch_bytes);
        const auto ok = decode::RunVectorQ8({.weight = w->weight(),
                                             .first = sc.first,
                                             .outputs = sc.outputs,
                                             .x = x16.device->as<float>(),
                                             .rows = rows,
                                             .x_stride = x16.stride,
                                             .y = y.as<float>(),
                                             .y_stride = sc.outputs,
                                             .scratch = scratch.as<void>(),
                                             .scratch_bytes = scratch_bytes},
                                            nullptr);
        ASSERT_TRUE(ok.has_value()) << ok.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y.Get<float>();
        if (rows == 1) {
          row0_vec.assign(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(sc.outputs));
        } else {
          auto& ref_batch = mma_regime ? row0_vec_mma : row0_vec_warp;
          if (ref_batch.empty()) {
            ref_batch.assign(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(sc.outputs));
            for (std::uint64_t j = 0; j < sc.outputs; ++j) {
              const float tol = 1e-4f * std::max(1.0f, std::abs(row0_vec[j]));
              EXPECT_NEAR(got[j], row0_vec[j], tol)
                  << "rows=1 vs batch vector rows=" << rows << " j=" << j;
            }
          } else {
            for (std::uint64_t j = 0; j < sc.outputs; ++j) {
              EXPECT_EQ(got[j], ref_batch[j])
                  << "batch row-invariance vector rows=" << rows << " j=" << j;
            }
          }
        }
        {
          const Buffer prep_buf(scratch_bytes);
          const Buffer y_prep(rows * sc.outputs * sizeof(float));
          const auto layout = id == DecoderId::kQ1_0Blocks ? ir::Q8PrepareLayout::kQ1BitTransposed
                                                           : ir::Q8PrepareLayout::kPq2Stride4;
          const auto okp =
              decode::RunQ8Prepare(x16.device->as<float>(), rows, x16.stride, sc.k,
                                   prep_buf.as<void>(), scratch_bytes, layout, nullptr);
          ASSERT_TRUE(okp.has_value()) << okp.error();
          const auto okr = decode::RunPreparedVectorQ8({.weight = w->weight(),
                                                        .first = sc.first,
                                                        .outputs = sc.outputs,
                                                        .x = x16.device->as<float>(),
                                                        .rows = rows,
                                                        .x_stride = x16.stride,
                                                        .y = y_prep.as<float>(),
                                                        .y_stride = sc.outputs},
                                                       prep_buf.as<void>(), scratch_bytes, nullptr);
          ASSERT_TRUE(okr.has_value()) << okr.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          EXPECT_EQ(y_prep.Get<float>(), got) << "prepared_q8 bit-exactness rows=" << rows;
        }
        const Buffer yg(rows * sc.outputs * sizeof(float));
        const auto okg = decode::RunVectorGluQ8({.gate = w->weight(),
                                                 .gate_first = sc.first,
                                                 .up = up->weight(),
                                                 .up_first = sc.first,
                                                 .outputs = sc.outputs,
                                                 .glu = {.kind = ir::GluKind::kSwiGlu},
                                                 .x = x16.device->as<float>(),
                                                 .rows = rows,
                                                 .x_stride = x16.stride,
                                                 .y = yg.as<float>(),
                                                 .y_stride = sc.outputs,
                                                 .scratch = scratch.as<void>(),
                                                 .scratch_bytes = scratch_bytes},
                                                nullptr);
        ASSERT_TRUE(okg.has_value()) << okg.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gotg = yg.Get<float>();
        if (rows == 1) {
          row0_glu.assign(gotg.begin(), gotg.begin() + static_cast<std::ptrdiff_t>(sc.outputs));
        } else {
          auto& ref_glu = mma_regime ? row0_glu_mma : row0_glu_warp;
          if (ref_glu.empty()) {
            ref_glu.assign(gotg.begin(), gotg.begin() + static_cast<std::ptrdiff_t>(sc.outputs));
            for (std::uint64_t j = 0; j < sc.outputs; ++j) {
              const float tol = 1e-3f * std::max(1.0f, std::abs(row0_glu[j]));
              EXPECT_NEAR(gotg[j], row0_glu[j], tol)
                  << "rows=1 vs batch glu rows=" << rows << " j=" << j;
            }
          } else {
            for (std::uint64_t j = 0; j < sc.outputs; ++j) {
              EXPECT_EQ(gotg[j], ref_glu[j])
                  << "batch row-invariance glu rows=" << rows << " j=" << j;
            }
          }
        }
        // Check both vector and fused SwiGLU outputs across all rows against FP64 block-32 INT8.
        for (std::uint64_t t = 0; t < rows; ++t) {
          std::vector<double> qx(sc.k);
          for (std::uint64_t b = 0; b < sc.k / 32; ++b) {
            float amax = 0.0f;
            for (std::uint64_t i = 0; i < 32; ++i)
              amax = std::max(amax, std::abs(x16.row(t)[(b * 32) + i]));
            const float d8 = amax * (1.0f / 127.0f);
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (std::uint64_t i = 0; i < 32; ++i)
              qx[(b * 32) + i] = std::nearbyint(x16.row(t)[(b * 32) + i] * inv) * d8;
          }
          for (std::uint64_t j = 0; j < sc.outputs; ++j) {
            double want_g = 0, mag_g = 0, want_u = 0, mag_u = 0;
            const float* gr = w->row(0, sc.first + j);
            const float* ur = up->row(0, sc.first + j);
            for (std::uint64_t i = 0; i < sc.k; ++i) {
              want_g += static_cast<double>(gr[i]) * qx[i];
              mag_g += std::abs(static_cast<double>(gr[i]) * qx[i]);
              want_u += static_cast<double>(ur[i]) * qx[i];
              mag_u += std::abs(static_cast<double>(ur[i]) * qx[i]);
            }
            ASSERT_LE(std::abs(static_cast<double>(got[(t * sc.outputs) + j]) - want_g),
                      (1e-4 * mag_g) + 1e-5);
            const double silu_g = want_g / (1.0 + std::exp(-want_g));
            const double want_glu = silu_g * want_u;
            const double glu_bound = (2e-4 * (mag_g * std::abs(want_u) + std::abs(silu_g) * mag_u +
                                              std::abs(want_glu))) +
                                     1e-4;
            ASSERT_LE(std::abs(static_cast<double>(gotg[(t * sc.outputs) + j]) - want_glu),
                      glu_bound)
                << "glu accuracy rows=" << rows << " t=" << t << " j=" << j;
          }
        }
      }
    }
  }
}

// Q35-SPEED: half-warp K=512 AffineGroupedVectorKernel with odd output counts
// (3 and 5) so one half-warp exits early while its sibling executes
// __shfl_down_sync, exercising both plain (kGlu == false) and fused GLU
// (kGlu == true) paths at 1 and 4 decode rows.
TEST_F(DecodeGpuTest, AffineGroupedVectorHalfWarpOddOutputs) {
  constexpr std::uint64_t kK = 512;
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;
  for (const std::uint64_t outputs : {std::uint64_t{3}, std::uint64_t{5}}) {
    std::vector<std::unique_ptr<DeviceWeight>> gate_w;
    std::vector<std::unique_ptr<DeviceWeight>> up_w;
    std::vector<decode::Operand> gate_ops;
    std::vector<decode::Operand> up_ops;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      gate_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, outputs + 4, 1, rng_)));
      up_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, outputs + 4, 1, rng_)));
      auto gop = decode::OperandOf(gate_w.back()->weight());
      auto uop = decode::OperandOf(up_w.back()->weight());
      ASSERT_TRUE(gop.has_value()) << gop.error();
      ASSERT_TRUE(uop.has_value()) << uop.error();
      gate_ops.push_back(*gop);
      up_ops.push_back(*uop);
    }
    const Buffer d_gate(gate_ops);
    const Buffer d_up(up_ops);
    for (const std::uint64_t tokens : {std::uint64_t{1}, std::uint64_t{4}}) {
      std::vector<std::array<std::uint64_t, kUsed>> routes(tokens);
      for (std::uint64_t t = 0; t < tokens; ++t) {
        routes[t][0] = t % kExperts;
        routes[t][1] = (t + 1) % kExperts;
      }
      std::vector<std::int32_t> offsets(kExperts + 1, 0);
      std::vector<std::int32_t> pair_rows;
      std::vector<std::int32_t> pair_out;
      for (std::uint64_t e = 0; e < kExperts; ++e) {
        offsets[e] = static_cast<std::int32_t>(pair_rows.size());
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t s = 0; s < kUsed; ++s) {
            if (routes[t][s] == e) {
              pair_rows.push_back(static_cast<std::int32_t>(t));
              pair_out.push_back(static_cast<std::int32_t>((t * kUsed) + s));
            }
          }
        }
      }
      offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
      const Inputs x = MakeInputs(tokens, kK, rng_);
      const std::uint64_t y_stride = outputs + 2;
      const std::uint64_t y_rows = tokens * kUsed;
      const Buffer y(y_rows * y_stride * sizeof(float));
      const Buffer d_offsets(offsets);
      const Buffer d_rows(pair_rows);
      const Buffer d_out(pair_out);

      decode::GroupedProduct p{};
      p.format = gate_w[0]->weight().format;
      p.experts = d_gate.as<decode::Operand>();
      p.experts_count = kExperts;
      p.first = 0;
      p.outputs = outputs;
      p.offsets = d_offsets.as<std::int32_t>();
      p.pair_rows = d_rows.as<std::int32_t>();
      p.pair_out = d_out.as<std::int32_t>();
      p.pairs = pair_rows.size();
      p.x = x.device->as<float>();
      p.x_rows = tokens;
      p.x_stride = x.stride;
      p.y = y.as<float>();
      p.y_rows = y_rows;
      p.y_stride = y_stride;
      p.rows_hint = tokens;
      p.by_rows = true;

      y.Fill(0x7f);
      const std::vector<float> fill = y.Get<float>();
      const auto r_plain = decode::RunGrouped(p, nullptr);
      ASSERT_TRUE(r_plain.has_value()) << r_plain.error();
      const std::vector<float> got_plain = y.Get<float>();

      y.Fill(0x7f);
      auto g = p;
      g.up_experts = d_up.as<decode::Operand>();
      g.up_format = up_w[0]->weight().format;
      const auto r_glu = decode::RunGroupedGlu(g, nullptr);
      ASSERT_TRUE(r_glu.has_value()) << r_glu.error();
      const std::vector<float> got_glu = y.Get<float>();

      for (std::uint64_t t = 0; t < tokens; ++t) {
        for (std::uint64_t s = 0; s < kUsed; ++s) {
          const std::uint64_t e = routes[t][s];
          const std::uint64_t row_out = (t * kUsed) + s;
          for (std::uint64_t j = 0; j < y_stride; ++j) {
            const std::size_t idx = (row_out * y_stride) + j;
            if (j >= outputs) {
              ASSERT_EQ(std::bit_cast<std::uint32_t>(got_plain[idx]),
                        std::bit_cast<std::uint32_t>(fill[idx]));
              ASSERT_EQ(std::bit_cast<std::uint32_t>(got_glu[idx]),
                        std::bit_cast<std::uint32_t>(fill[idx]));
              continue;
            }
            double want_g = 0.0, mag_g = 0.0, want_u = 0.0, mag_u = 0.0;
            const float* gr = gate_w[e]->row(0, j);
            const float* ur = up_w[e]->row(0, j);
            const float* xr = x.row(t);
            for (std::uint64_t i = 0; i < kK; ++i) {
              want_g += static_cast<double>(gr[i]) * xr[i];
              mag_g += std::abs(static_cast<double>(gr[i]) * xr[i]);
              want_u += static_cast<double>(ur[i]) * xr[i];
              mag_u += std::abs(static_cast<double>(ur[i]) * xr[i]);
            }
            ASSERT_LE(std::abs(static_cast<double>(got_plain[idx]) - want_g), (1e-5 * mag_g) + 1e-5)
                << "plain outputs=" << outputs << " tokens=" << tokens << " j=" << j;
            const double silu_g = want_g / (1.0 + std::exp(-want_g));
            const double want_glu = silu_g * want_u;
            const double glu_bound = (1e-4 * (mag_g * std::abs(want_u) + std::abs(silu_g) * mag_u +
                                              std::abs(want_glu))) +
                                     1e-5;
            ASSERT_LE(std::abs(static_cast<double>(got_glu[idx]) - want_glu), glu_bound)
                << "glu outputs=" << outputs << " tokens=" << tokens << " j=" << j;
          }
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineVectorMultiMatchesSeparate) {
  constexpr std::uint64_t kK = 1024;
  const std::uint64_t scratch_bytes =
      std::max<std::uint64_t>(decode::AffinePreparedBytes(kK, 4, 1), 4096);
  const Buffer scratch(scratch_bytes);
  const auto run_case = [&](std::uint32_t num_projs, std::array<std::uint64_t, 3> full_ns,
                            std::array<std::uint64_t, 3> firsts, std::array<std::uint64_t, 3> outs,
                            bool bias_mode, std::initializer_list<std::uint64_t> row_counts) {
    std::array<std::unique_ptr<DeviceWeight>, 3> ws;
    for (std::uint32_t i = 0; i < num_projs; ++i)
      ws[i] = Upload(MakeWeight(DecoderId::kAffineSplit, kK, full_ns[i], 1, rng_, true, 2, 128, 128,
                                !bias_mode, 128));
    for (const std::uint64_t rows : row_counts) {
      const Inputs x = MakeInputs(rows, kK, rng_);
      std::array<std::unique_ptr<Buffer>, 3> y_sep;
      std::array<std::unique_ptr<Buffer>, 3> y_multi;
      decode::MultiProduct mp;
      mp.num_projs = num_projs;
      mp.x = x.device->as<float>();
      mp.rows = rows;
      mp.x_stride = x.stride;
      mp.scratch = scratch.as<void>();
      mp.scratch_bytes = scratch_bytes;
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        y_sep[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        y_multi[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        decode::Product sp{};
        sp.weight = ws[i]->weight();
        sp.first = firsts[i];
        sp.outputs = outs[i];
        sp.x = x.device->as<float>();
        sp.rows = rows;
        sp.x_stride = x.stride;
        sp.y = y_sep[i]->as<float>();
        sp.y_stride = outs[i];
        sp.scratch = scratch.as<void>();
        sp.scratch_bytes = scratch_bytes;
        sp.vector_path = decode::VectorPath::kAutoRows;
        auto s = decode::RunVector(sp, nullptr);
        ASSERT_TRUE(s.has_value()) << s.error();
        mp.weights[i] = ws[i]->weight();
        mp.first[i] = firsts[i];
        mp.outputs[i] = outs[i];
        mp.y[i] = y_multi[i]->as<float>();
        mp.y_stride[i] = outs[i];
      }
      auto ms = decode::RunVectorMulti(mp, nullptr);
      ASSERT_TRUE(ms.has_value()) << ms.error();
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        const auto a = y_sep[i]->Get<float>();
        const auto b = y_multi[i]->Get<float>();
        double max_diff = 0.0;
        double max_mag = 1.0;
        for (std::size_t j = 0; j < a.size(); ++j) {
          ASSERT_TRUE(std::isfinite(a[j]) && std::isfinite(b[j]))
              << "non-finite output at j=" << j << " projs=" << num_projs << " bias=" << bias_mode
              << " proj=" << i << " rows=" << rows;
          max_diff = std::max(max_diff, std::abs(static_cast<double>(a[j]) - b[j]));
          max_mag = std::max(max_mag, std::abs(static_cast<double>(a[j])));
        }
        ASSERT_LE(max_diff, 1e-3 * max_mag + 1e-4)
            << "projs=" << num_projs << " bias=" << bias_mode << " proj=" << i << " rows=" << rows;
      }
    }
  };
  // 3 projections (Q/K/V), aligned & unaligned N tail (135), non-zero first, rows 1..4, zero-point.
  run_case(3, {1024, 256, 256}, {0, 64, 0}, {1024, 135, 256}, false, {1, 2, 3, 4});
  // 2 projections (GDN QKV/Z), unaligned N tail (135), non-zero first, rows 3, bias-mode (kOffset).
  run_case(2, {512, 256, 0}, {32, 64, 0}, {384, 135, 0}, true, {1, 3, 4});
}

TEST_F(DecodeGpuTest, AffineClusterMultiGroup64Bf16MatchesSeparate) {
  // Track 2W: exercises non-persistent AffineClusterMultiKernel<__nv_bfloat16, 2, true>
  // with 2, 3, and 4 projections of mixed N (including narrow beta/alpha N=32, 48
  // alongside qkv N=10240 and gate N=5120), rows=1..8, and 4 distinct act-order
  // permutation maps.
  const auto run_g64 = [&](std::uint64_t k, std::uint32_t num_projs,
                           std::array<std::uint64_t, 4> full_ns,
                           std::array<std::uint64_t, 4> firsts, std::array<std::uint64_t, 4> outs,
                           std::initializer_list<std::uint64_t> row_counts, bool require_bit_exact,
                           DecoderId decoder = DecoderId::kAffineSplit) {
    std::array<std::unique_ptr<DeviceWeight>, 4> ws;
    for (std::uint32_t i = 0; i < num_projs; ++i) {
      ws[i] = Upload(MakeWeight(decoder, k, full_ns[i], 1, rng_, false, 2, 64, 4, false));
    }
    const std::uint64_t scratch_bytes = std::max<std::uint64_t>(
        decode::AffineMultiVectorScratch(ws[0]->weight().format, k, 8, num_projs), 4096);
    const Buffer scratch(scratch_bytes);
    for (const std::uint64_t rows : row_counts) {
      SCOPED_TRACE(std::format("k={} projs={} rows={} permuted={}", k, num_projs, rows,
                               decoder == DecoderId::kAffinePermuted));
      const Inputs x = MakeInputs(rows, k, rng_);
      std::array<std::unique_ptr<Buffer>, 4> y_sep;
      std::array<std::unique_ptr<Buffer>, 4> y_multi;
      decode::MultiProduct mp;
      mp.num_projs = num_projs;
      mp.x = x.device->as<float>();
      mp.rows = rows;
      mp.x_stride = x.stride;
      mp.scratch = scratch.as<void>();
      mp.scratch_bytes = scratch_bytes;
      mp.bf16_input_truncation = true;
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        y_sep[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        y_multi[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        decode::Product sp{};
        sp.weight = ws[i]->weight();
        sp.first = firsts[i];
        sp.outputs = outs[i];
        sp.x = x.device->as<float>();
        sp.rows = rows;
        sp.x_stride = x.stride;
        sp.y = y_sep[i]->as<float>();
        sp.y_stride = outs[i];
        sp.scratch = scratch.as<void>();
        sp.scratch_bytes = scratch_bytes;
        std::uint64_t total_codes = 0;
        for (std::uint32_t p = 0; p < num_projs; ++p) total_codes += (outs[p] * k) / 2U;
        const bool direct = (decoder == DecoderId::kAffineSplit) &&
                            (rows == 1 || (rows <= 4 && total_codes < (16ULL << 20U)));
        sp.vector_path =
            (arch_ == 121 && !direct) ? decode::VectorPath::kTiles : decode::VectorPath::kAutoRows;
        if (require_bit_exact && arch_ == 121 && !direct) {
          sp.vector_split = 1;
          sp.vector_cluster = 1;
        }
        sp.bf16_input_truncation = true;
        auto s = decode::RunVector(sp, nullptr);
        ASSERT_TRUE(s.has_value()) << s.error();
        mp.weights[i] = ws[i]->weight();
        mp.first[i] = firsts[i];
        mp.outputs[i] = outs[i];
        mp.y[i] = y_multi[i]->as<float>();
        mp.y_stride[i] = outs[i];
      }
      auto ms = decode::RunVectorMulti(mp, nullptr);
      ASSERT_TRUE(ms.has_value()) << ms.error();
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        const auto a = y_sep[i]->Get<float>();
        const auto b = y_multi[i]->Get<float>();
        if (require_bit_exact &&
            !(arch_ >= 90 && rows >= 3 && k >= 1024 && decoder == DecoderId::kAffineSplit)) {
          for (std::size_t j = 0; j < a.size(); ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(a[j]), std::bit_cast<std::uint32_t>(b[j]))
                << "proj=" << i << " idx=" << j << " a=" << a[j] << " b=" << b[j];
          }
        } else {
          double max_diff = 0.0;
          double max_mag = 1.0;
          for (std::size_t j = 0; j < a.size(); ++j) {
            ASSERT_TRUE(std::isfinite(a[j]) && std::isfinite(b[j]))
                << "non-finite output at j=" << j << " proj=" << i;
            max_diff = std::max(max_diff, std::abs(static_cast<double>(a[j]) - b[j]));
            max_mag = std::max(max_mag, std::abs(static_cast<double>(a[j])));
          }
          ASSERT_LE(max_diff, 1e-4 * max_mag + 1e-5) << "proj=" << i;
        }
      }
    }
  };
  // K=1024 (chunks=8 < 32 => cluster=1 in both kernels): 100% bit-exact match
  // for 2, 3, and 4 projections across rows=1..8 with mixed/narrow N.
  run_g64(1024, 2, {512, 48, 0, 0}, {0, 0, 0, 0}, {512, 48, 0, 0}, {1, 2, 3, 4, 5, 6, 7, 8}, true);
  run_g64(1024, 3, {512, 135, 32, 0}, {0, 16, 0, 0}, {512, 119, 32, 0}, {1, 2, 4, 8}, true);
  run_g64(1024, 4, {1024, 512, 48, 32}, {0, 0, 0, 0}, {1024, 512, 48, 32}, {1, 2, 3, 4, 5, 6, 7, 8},
          true);
  // 4 distinct act-order permutation maps with heterogeneous N, bit-exact at K=1024.
  run_g64(1024, 4, {512, 256, 48, 32}, {0, 0, 0, 0}, {512, 256, 48, 32}, {1, 2, 4}, true,
          DecoderId::kAffinePermuted);
  // Real GDN shape (qkv=10240, gate=5120, beta=48, alpha=32) at K=2048:
  // triggers >4 MiB L2::evict_first cold-weight streaming on qkv/gate alongside
  // narrow beta/alpha.
  run_g64(2048, 4, {10240, 5120, 48, 32}, {0, 0, 0, 0}, {10240, 5120, 48, 32}, {1, 2, 4}, false);
}

TEST_F(DecodeGpuTest, AffineSmallGridOwnInputMatchesPrepared) {
  // Track 2BE: small-grid (< 16 CTAs) BF16 affine projections skip
  // AffinePrepareKernel and run AffineVectorKernel<..., kAffineInputOwn>,
  // matching the prepared ring path bit-for-bit (memcmp == 0) for group=32
  // and group=64.
  constexpr std::uint64_t kK = 1024;
  for (const std::uint32_t group : {32U, 64U}) {
    for (const std::uint64_t n : {std::uint64_t{48}, std::uint64_t{64}, std::uint64_t{512}}) {
      auto w =
          Upload(MakeWeight(DecoderId::kAffineSplit, kK, n, 1, rng_, false, 2, group, 4, false));
      const std::uint64_t scratch_bytes = std::max<std::uint64_t>(
          decode::AffineVectorScratch(w->weight().format, kK, 4, false), 4096);
      const Buffer scratch(scratch_bytes);
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
        SCOPED_TRACE(std::format("group={} n={} rows={}", group, n, rows));
        const Inputs x = MakeInputs(rows, kK, rng_);
        Buffer y_own(rows * n * sizeof(float));
        Buffer y_prep(rows * n * sizeof(float));

        decode::Product sp{};
        sp.weight = w->weight();
        sp.first = 0;
        sp.outputs = n;
        sp.x = x.device->as<float>();
        sp.rows = rows;
        sp.x_stride = x.stride;
        sp.y_stride = n;
        sp.scratch = scratch.as<void>();
        sp.scratch_bytes = scratch_bytes;
        sp.vector_path = decode::VectorPath::kTiles;
        sp.vector_split = 1;
        sp.vector_cluster = 1;
        sp.bf16_input_truncation = true;

        sp.y = y_own.as<float>();
        sp.vector_input =
            0;  // grid.x <= 8 < 16 => single_part_prepared == false => kAffineInputOwn
        auto s_own = decode::RunVector(sp, nullptr);
        ASSERT_TRUE(s_own.has_value()) << s_own.error();

        sp.y = y_prep.as<float>();
        sp.vector_input = 2;  // force AffinePrepareKernel + kAffineInputRing
        auto s_prep = decode::RunVector(sp, nullptr);
        ASSERT_TRUE(s_prep.has_value()) << s_prep.error();

        const auto a = y_own.Get<float>();
        const auto b = y_prep.Get<float>();
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineClusterMultiGroup32Bf16MatchesSeparate) {
  // Track 2BE: exercises non-persistent AffineClusterMultiKernel<__nv_bfloat16, 4, true>
  // for group=32 BF16 bias-mode sibling projections (2 and 3 projections,
  // rows=1, 2, 4) matching separate LaunchAffineVector calls bit-for-bit.
  const auto run_g32 = [&](std::uint64_t k, std::uint32_t num_projs,
                           std::array<std::uint64_t, 4> full_ns,
                           std::array<std::uint64_t, 4> firsts, std::array<std::uint64_t, 4> outs,
                           std::initializer_list<std::uint64_t> row_counts) {
    std::array<std::unique_ptr<DeviceWeight>, 4> ws;
    for (std::uint32_t i = 0; i < num_projs; ++i) {
      ws[i] = Upload(
          MakeWeight(DecoderId::kAffineSplit, k, full_ns[i], 1, rng_, false, 2, 32, 4, false));
    }
    const std::uint64_t scratch_bytes = std::max<std::uint64_t>(
        decode::AffineMultiVectorScratch(ws[0]->weight().format, k, 4, num_projs), 4096);
    const Buffer scratch(scratch_bytes);
    for (const std::uint64_t rows : row_counts) {
      SCOPED_TRACE(std::format("k={} projs={} rows={}", k, num_projs, rows));
      const Inputs x = MakeInputs(rows, k, rng_);
      std::array<std::unique_ptr<Buffer>, 4> y_sep;
      std::array<std::unique_ptr<Buffer>, 4> y_multi;
      decode::MultiProduct mp;
      mp.num_projs = num_projs;
      mp.x = x.device->as<float>();
      mp.rows = rows;
      mp.x_stride = x.stride;
      mp.scratch = scratch.as<void>();
      mp.scratch_bytes = scratch_bytes;
      mp.bf16_input_truncation = true;
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        y_sep[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        y_multi[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
        decode::Product sp{};
        sp.weight = ws[i]->weight();
        sp.first = firsts[i];
        sp.outputs = outs[i];
        sp.x = x.device->as<float>();
        sp.rows = rows;
        sp.x_stride = x.stride;
        sp.y = y_sep[i]->as<float>();
        sp.y_stride = outs[i];
        sp.scratch = scratch.as<void>();
        sp.scratch_bytes = scratch_bytes;
        const bool direct = (rows <= 4);
        sp.vector_path =
            (arch_ == 121 && !direct) ? decode::VectorPath::kTiles : decode::VectorPath::kAutoRows;
        if (arch_ == 121 && !direct) {
          sp.vector_split = 1;
          sp.vector_cluster = 1;
        }
        sp.bf16_input_truncation = true;
        auto s = decode::RunVector(sp, nullptr);
        ASSERT_TRUE(s.has_value()) << s.error();
        mp.weights[i] = ws[i]->weight();
        mp.first[i] = firsts[i];
        mp.outputs[i] = outs[i];
        mp.y[i] = y_multi[i]->as<float>();
        mp.y_stride[i] = outs[i];
      }
      auto ms = decode::RunVectorMulti(mp, nullptr);
      ASSERT_TRUE(ms.has_value()) << ms.error();
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        const auto a = y_sep[i]->Get<float>();
        const auto b = y_multi[i]->Get<float>();
        ASSERT_EQ(a.size(), b.size());
        if (arch_ >= 90 && rows >= 3 && k >= 1024) {
          double max_diff = 0.0;
          double max_mag = 1.0;
          for (std::size_t j = 0; j < a.size(); ++j) {
            ASSERT_TRUE(std::isfinite(a[j]) && std::isfinite(b[j]))
                << "non-finite output at j=" << j << " proj=" << i;
            max_diff = std::max(max_diff, std::abs(static_cast<double>(a[j]) - b[j]));
            max_mag = std::max(max_mag, std::abs(static_cast<double>(a[j])));
          }
          ASSERT_LE(max_diff, 1e-4 * max_mag + 1e-5) << "proj=" << i;
        } else {
          EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << "proj=" << i;
        }
      }
    }
  };
  run_g32(1024, 2, {512, 48, 0, 0}, {0, 0, 0, 0}, {512, 48, 0, 0}, {1, 2, 4});
  run_g32(1024, 3, {512, 135, 32, 0}, {0, 16, 0, 0}, {512, 119, 32, 0}, {1, 2, 4});
}

TEST_F(DecodeGpuTest, AffinePermutedDecodeMatchesF32Reference) {
  // Exercises fused act-order gather+prepare (AffinePrepareKernel with order),
  // single-part BF16/F16 zero-point decode, shared & distinct GLU orders, and
  // permuted RunVectorMulti across C1/C2/C4 and F16/BF16 scales.
  // Size K=2048, N=2048 -> 2 MiB codes, triggering sm_121 single-part paths.
  constexpr std::uint64_t kK = 2048;
  constexpr std::uint64_t kOutN = 2048;
  for (const std::uint8_t scale_elem : {std::uint8_t{1}, std::uint8_t{2}}) {
    const auto wg = Upload(MakeWeight(DecoderId::kAffinePermuted, kK, kOutN, 1, rng_, false,
                                      scale_elem, 128, 4, true));
    const auto wu = Upload(MakeWeight(DecoderId::kAffinePermuted, kK, kOutN, 1, rng_, false,
                                      scale_elem, 128, 4, true));
    const auto wk = Upload(
        MakeWeight(DecoderId::kAffinePermuted, kK, 512, 1, rng_, false, scale_elem, 128, 4, true));
    const auto wv = Upload(
        MakeWeight(DecoderId::kAffinePermuted, kK, 512, 1, rng_, false, scale_elem, 128, 4, true));
    // Build a shared-order copy of wu, wk, wv pointing to wg's input_order.
    const auto share_order = [&](const DeviceWeight& src) {
      std::vector<decode::DevicePart> parts(src.weight().parts.begin(), src.weight().parts.end());
      const decode::DevicePart* ord = nullptr;
      for (const auto& p : wg->weight().parts)
        if (p.role == PartRole::kInputOrder) ord = &p;
      for (auto& p : parts)
        if (p.role == PartRole::kInputOrder && ord != nullptr) p = *ord;
      return parts;
    };
    const auto wu_shared_parts = share_order(*wu);
    const auto wk_shared_parts = share_order(*wk);
    const auto wv_shared_parts = share_order(*wv);
    const decode::Weight wu_shared{.format = wu->weight().format, .parts = wu_shared_parts};
    const decode::Weight wk_shared{.format = wk->weight().format, .parts = wk_shared_parts};
    const decode::Weight wv_shared{.format = wv->weight().format, .parts = wv_shared_parts};

    const auto wv_kshared_parts = [&] {
      std::vector<decode::DevicePart> parts(wv->weight().parts.begin(), wv->weight().parts.end());
      const decode::DevicePart* ord = nullptr;
      for (const auto& p : wk->weight().parts)
        if (p.role == PartRole::kInputOrder) ord = &p;
      for (auto& p : parts)
        if (p.role == PartRole::kInputOrder && ord != nullptr) p = *ord;
      return parts;
    }();
    const decode::Weight wv_kshared{.format = wv->weight().format, .parts = wv_kshared_parts};

    const std::uint64_t scratch_bytes =
        std::max(decode::AffineVectorScratch(wg->weight().format, kK, 4, true),
                 decode::AffineMultiVectorScratch(wg->weight().format, kK, 4, 3));
    const Buffer scratch(scratch_bytes);
    const Inputs x_raw = MakeInputs(4, kK, rng_);
    // Round x to BF16 RNE so single-part BF16 MMA matches F32 reference tightly.
    std::vector<float> x_bf16 = x_raw.host;
    for (float& v : x_bf16) {
      std::uint32_t u = std::bit_cast<std::uint32_t>(v);
      u = (u + 0x7FFFU + ((u >> 16U) & 1U)) & 0xFFFF0000U;
      v = std::bit_cast<float>(u);
    }
    const Buffer x_dev(x_bf16);

    for (const std::uint64_t rows : {1ULL, 2ULL, 4ULL}) {
      SCOPED_TRACE(std::format("scale_elem={} rows={}", scale_elem, rows));
      // 1. Plain RunVector (kAutoRows vs kF32).
      const Buffer y_ref(rows * kOutN * sizeof(float));
      const Buffer y_fast(rows * kOutN * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .outputs = kOutN,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = x_raw.stride,
                                     .y = y_ref.as<float>(),
                                     .y_stride = kOutN,
                                     .scratch = scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .vector_path = decode::VectorPath::kF32},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                     .outputs = kOutN,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = x_raw.stride,
                                     .y = y_fast.as<float>(),
                                     .y_stride = kOutN,
                                     .scratch = scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      {
        const auto a = y_ref.Get<float>();
        const auto b = y_fast.Get<float>();
        double max_diff = 0.0;
        double max_mag = 1.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
          ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i])) << "non-finite output at i=" << i;
          max_diff = std::max(max_diff, std::abs(static_cast<double>(a[i]) - b[i]));
          max_mag = std::max(max_mag, std::abs(static_cast<double>(a[i])));
        }
        EXPECT_LE(max_diff, 1e-3 * max_mag + 1e-4);
      }

      // 2. RunVectorGlu (shared order and distinct orders, kAutoRows vs kF32).
      for (const bool shared : {true, false}) {
        const decode::Weight& up_w = shared ? wu_shared : wu->weight();
        const Buffer g_ref(rows * kOutN * sizeof(float));
        const Buffer g_fast(rows * kOutN * sizeof(float));
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .up = up_w,
                                          .outputs = kOutN,
                                          .glu = {.kind = llmp::ir::GluKind::kSwiGlu},
                                          .x = x_dev.as<float>(),
                                          .rows = rows,
                                          .x_stride = x_raw.stride,
                                          .y = g_ref.as<float>(),
                                          .y_stride = kOutN,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = scratch_bytes,
                                          .vector_path = decode::VectorPath::kF32},
                                         nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .up = up_w,
                                          .outputs = kOutN,
                                          .glu = {.kind = llmp::ir::GluKind::kSwiGlu},
                                          .x = x_dev.as<float>(),
                                          .rows = rows,
                                          .x_stride = x_raw.stride,
                                          .y = g_fast.as<float>(),
                                          .y_stride = kOutN,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = scratch_bytes,
                                          .vector_path = decode::VectorPath::kAutoRows},
                                         nullptr)
                        .has_value());
        const auto a = g_ref.Get<float>();
        const auto b = g_fast.Get<float>();
        double max_diff = 0.0;
        double max_mag = 1.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
          ASSERT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]))
              << "non-finite output at i=" << i << " glu shared=" << shared;
          max_diff = std::max(max_diff, std::abs(static_cast<double>(a[i]) - b[i]));
          max_mag = std::max(max_mag, std::abs(static_cast<double>(a[i])));
        }
        EXPECT_LE(max_diff, 1e-3 * max_mag + 1e-4) << "glu shared=" << shared;
      }

      // 3. RunVectorMulti (3-projection Q/K/V: 1 shared order, 2 orders Q + shared KV, 3 distinct).
      for (const int mode : {0, 1, 2}) {
        const std::array<decode::Weight, 3> ws = {
            wg->weight(), mode == 0 ? wk_shared : wk->weight(),
            mode == 0 ? wv_shared : (mode == 1 ? wv_kshared : wv->weight())};
        const std::array<std::uint64_t, 3> outs = {kOutN, 512, 512};
        std::array<std::unique_ptr<Buffer>, 3> y_sep;
        std::array<std::unique_ptr<Buffer>, 3> y_mul;
        decode::MultiProduct mp{};
        mp.num_projs = 3;
        mp.x = x_dev.as<float>();
        mp.rows = rows;
        mp.x_stride = x_raw.stride;
        mp.scratch = scratch.as<void>();
        mp.scratch_bytes = scratch_bytes;
        for (std::uint32_t i = 0; i < 3; ++i) {
          y_sep[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
          y_mul[i] = std::make_unique<Buffer>(rows * outs[i] * sizeof(float));
          ASSERT_TRUE(decode::RunVector({.weight = ws[i],
                                         .outputs = outs[i],
                                         .x = x_dev.as<float>(),
                                         .rows = rows,
                                         .x_stride = x_raw.stride,
                                         .y = y_sep[i]->as<float>(),
                                         .y_stride = outs[i],
                                         .scratch = scratch.as<void>(),
                                         .scratch_bytes = scratch_bytes,
                                         .vector_path = decode::VectorPath::kF32},
                                        nullptr)
                          .has_value());
          mp.weights[i] = ws[i];
          mp.outputs[i] = outs[i];
          mp.y[i] = y_mul[i]->as<float>();
          mp.y_stride[i] = outs[i];
        }
        auto ms = decode::RunVectorMulti(mp, nullptr);
        ASSERT_TRUE(ms.has_value()) << ms.error();
        for (std::uint32_t i = 0; i < 3; ++i) {
          const auto a = y_sep[i]->Get<float>();
          const auto b = y_mul[i]->Get<float>();
          double max_diff = 0.0;
          double max_mag = 1.0;
          for (std::size_t j = 0; j < a.size(); ++j) {
            ASSERT_TRUE(std::isfinite(a[j]) && std::isfinite(b[j]))
                << "non-finite output at j=" << j << " multi mode=" << mode << " proj=" << i;
            max_diff = std::max(max_diff, std::abs(static_cast<double>(a[j]) - b[j]));
            max_mag = std::max(max_mag, std::abs(static_cast<double>(a[j])));
          }
          EXPECT_LE(max_diff, 1e-3 * max_mag + 1e-4) << "multi mode=" << mode << " proj=" << i;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineBiasVectorMatchesF32ReferenceAndIsRowInvariant) {
  for (const std::uint64_t kK : {512ULL, 1024ULL}) {
    for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
      constexpr std::uint64_t kNTotal = 149;
      constexpr std::uint64_t kFirstRow = 7;
      constexpr std::uint64_t kOut = 135;
      const auto wg = Upload(
          MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, group, 4, false));
      const auto wu = Upload(
          MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, group, 4, false));
      const Inputs x = MakeInputs(4, kK, rng_);
      std::vector<float> row0_plain_c1;
      std::vector<float> row0_glu_c1;
      for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL}) {
        SCOPED_TRACE(std::format("k={} group={} rows={}", kK, group, rows));
        const Buffer y_ref(rows * kOut * sizeof(float));
        const Buffer y_bias(rows * kOut * sizeof(float));
        ASSERT_TRUE(decode::RunMatrix({.weight = wg->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_ref.as<float>(),
                                       .y_stride = kOut},
                                      decode::MatrixPath::kFma, nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_bias.as<float>(),
                                       .y_stride = kOut,
                                       .vector_path = decode::VectorPath::kF32},
                                      nullptr)
                        .has_value());
        const Buffer yg_ref_g(rows * kOut * sizeof(float));
        const Buffer yg_ref_u(rows * kOut * sizeof(float));
        const Buffer yg_bias(rows * kOut * sizeof(float));
        ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = yg_ref_g.as<float>(),
                                       .y_stride = kOut,
                                       .vector_path = decode::VectorPath::kF32},
                                      nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVector({.weight = wu->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = yg_ref_u.as<float>(),
                                       .y_stride = kOut,
                                       .vector_path = decode::VectorPath::kF32},
                                      nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .gate_first = kFirstRow,
                                          .up = wu->weight(),
                                          .up_first = kFirstRow,
                                          .outputs = kOut,
                                          .glu = {.kind = ir::GluKind::kSwiGlu},
                                          .x = x.device->as<float>(),
                                          .rows = rows,
                                          .x_stride = x.stride,
                                          .y = yg_bias.as<float>(),
                                          .y_stride = kOut,
                                          .vector_path = decode::VectorPath::kF32},
                                         nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ref = y_ref.Get<float>();
        const auto got = y_bias.Get<float>();
        const auto rg = yg_ref_g.Get<float>();
        const auto ru = yg_ref_u.Get<float>();
        const auto got_g = yg_bias.Get<float>();
        for (std::size_t i = 0; i < ref.size(); ++i) {
          ASSERT_NEAR(got[i], ref[i], 1e-4F * std::max(1.0F, std::abs(ref[i])))
              << "plain mismatch at " << i;
          const float swiglu = (rg[i] / (1.0F + std::exp(-rg[i]))) * ru[i];
          ASSERT_NEAR(got_g[i], swiglu, 1e-4F * std::max(1.0F, std::abs(swiglu)))
              << "glu mismatch at " << i;
        }
        if (rows == 1) {
          row0_plain_c1.assign(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(kOut));
          row0_glu_c1.assign(got_g.begin(), got_g.begin() + static_cast<std::ptrdiff_t>(kOut));
        } else {
          for (std::size_t j = 0; j < kOut; ++j) {
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got[j]),
                      std::bit_cast<std::uint32_t>(row0_plain_c1[j]))
                << "plain D-092 row invariance broken at " << j;
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got_g[j]),
                      std::bit_cast<std::uint32_t>(row0_glu_c1[j]))
                << "glu D-092 row invariance broken at " << j;
          }
        }
      }
    }
  }
}

// Track 2V: Weight-only NVFP4 (kNvfp4Split / kNvfp4Atoms) fused dense prefill
// pipe (Nvfp4DensePipeKernel) matches DequantRows + cublasGemmEx across
// M = {65, 128, 192, 512, 4096}, N % 128 != 0, F32/BF16 input & output,
// and per-row tensor scales.
TEST_F(DecodeGpuTest, Nvfp4DensePipeMatchesDequantCublas) {
  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  struct BlasGuard {
    cublasHandle_t h;
    ~BlasGuard() { (void)cublasDestroy(h); }
  } blas_guard{blas};
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 200;  // N % 128 != 0
  constexpr std::uint64_t kFirstRow = 7;
  constexpr std::uint64_t kOut = 135;  // odd N, N % 128 != 0
  const std::array<std::uint64_t, 5> kMs = {65, 128, 192, 512, 4096};

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    for (const bool with_ts : {true, false}) {
      const auto w = Upload(MakeWeight(id, kK, kNTotal, 1, rng_, with_ts, 2));
      const auto op = decode::OperandOf(w->weight());
      ASSERT_TRUE(op.has_value());
      // Dequantize [kFirstRow, kFirstRow + kOut) to BF16 once as cuBLAS reference.
      const Buffer w_bf16(kOut * kK * sizeof(std::uint16_t));
      ASSERT_TRUE(decode::LaunchDequantRows({.decoder = id,
                                             .w = *op,
                                             .first = static_cast<std::uint32_t>(kFirstRow),
                                             .rows = static_cast<std::uint32_t>(kOut),
                                             .out = w_bf16.as<void>(),
                                             .f16 = false},
                                            nullptr)
                      .has_value());

      for (const std::uint64_t m : kMs) {
        SCOPED_TRACE(std::format("id={} ts={} M={}", static_cast<int>(id), with_ts, m));
        const Inputs x = MakeInputs(m, kK, rng_);
        const Buffer x_bf16(m * kK * sizeof(std::uint16_t));
        ASSERT_TRUE(decode::LaunchConvertInput({.x = x.device->as<float>(),
                                                .rows = static_cast<std::uint32_t>(m),
                                                .x_stride = x.stride,
                                                .k = static_cast<std::uint32_t>(kK),
                                                .order = nullptr,
                                                .out = x_bf16.as<void>(),
                                                .f16 = false},
                                               nullptr)
                        .has_value());

        // Reference: DequantKernel BF16 weights + cublasGemmEx (F32 out).
        const Buffer y_ref(m * kOut * sizeof(float));
        ASSERT_TRUE(decode::LaunchGemm({.blas = blas,
                                        .f16 = false,
                                        .n = static_cast<std::uint32_t>(kOut),
                                        .m = static_cast<std::uint32_t>(m),
                                        .k = static_cast<std::uint32_t>(kK),
                                        .w = w_bf16.as<void>(),
                                        .x = x_bf16.as<void>(),
                                        .y = y_ref.as<float>(),
                                        .y_bf16 = nullptr,
                                        .ldy = kOut},
                                       nullptr)
                        .has_value());

        // Candidate 1: LaunchNvfp4DensePipe directly (F32 input -> F32 output),
        // exercising Nvfp4DensePipeKernel on every sm_80+ GPU.
        const Buffer y_f32(m * kOut * sizeof(float));
        {
          decode::Args pipe_a;
          pipe_a.w = *op;
          pipe_a.first = static_cast<std::uint32_t>(kFirstRow);
          pipe_a.outputs = static_cast<std::uint32_t>(kOut);
          pipe_a.rows = static_cast<std::uint32_t>(m);
          pipe_a.x = x.device->as<float>();
          pipe_a.x_stride = x.stride;
          pipe_a.y = y_f32.as<float>();
          pipe_a.y_stride = kOut;
          pipe_a.tile_form = (id == DecoderId::kNvfp4Atoms) ? 1U : 0U;
          ASSERT_TRUE(decode::LaunchNvfp4DensePipe(pipe_a, nullptr).has_value());
        }

        // Candidate 2: LaunchNvfp4DensePipe directly (BF16 input -> BF16 output).
        const Buffer y_bf16(m * kOut * sizeof(std::uint16_t));
        {
          decode::Args pipe_a;
          pipe_a.w = *op;
          pipe_a.first = static_cast<std::uint32_t>(kFirstRow);
          pipe_a.outputs = static_cast<std::uint32_t>(kOut);
          pipe_a.rows = static_cast<std::uint32_t>(m);
          pipe_a.x_bf16 = x_bf16.as<void>();
          pipe_a.x_stride = kK;
          pipe_a.y_bf16 = y_bf16.as<void>();
          pipe_a.y_stride = kOut;
          pipe_a.tile_form = (id == DecoderId::kNvfp4Atoms) ? 1U : 0U;
          ASSERT_TRUE(decode::LaunchNvfp4DensePipe(pipe_a, nullptr).has_value());
        }

        // Verify RunDequantGemm arch gating: BF16 output accepted on sm_80+ via
        // DequantKernel + cublasGemmEx, refused on older archs.
        const std::uint64_t scratch_bytes =
            decode::DequantGemmScratch(kK, kOut, m, /*bf16_input=*/false);
        const Buffer scratch(scratch_bytes);
        const Buffer y_dq_bf16(m * kOut * sizeof(std::uint16_t));
        const auto dq_bf16_st = decode::RunDequantGemm({.weight = w->weight(),
                                                        .first = kFirstRow,
                                                        .outputs = kOut,
                                                        .rows = m,
                                                        .x_stride = kK,
                                                        .y_stride = kOut,
                                                        .scratch = scratch.as<void>(),
                                                        .scratch_bytes = scratch_bytes,
                                                        .x_bf16 = x_bf16.as<void>(),
                                                        .y_bf16 = y_dq_bf16.as<void>()},
                                                       blas, nullptr);
        if (decode::AffineDeviceArch() >= 80U) {
          ASSERT_TRUE(dq_bf16_st.has_value()) << dq_bf16_st.error();
        } else {
          EXPECT_FALSE(dq_bf16_st.has_value());
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ref = y_ref.Get<float>();
        const auto got_f32 = y_f32.Get<float>();
        const auto got_bf16 = y_bf16.Get<std::uint16_t>();
        const auto got_dq_bf16 =
            dq_bf16_st.has_value() ? y_dq_bf16.Get<std::uint16_t>() : std::vector<std::uint16_t>{};
        // Both accumulate BF16xBF16 -> F32 on the exact same BF16 A and B operands;
        // only K-reduction order can differ (1e-5 relative F32 tolerance).
        for (std::size_t i = 0; i < ref.size(); ++i) {
          const float tol = 1e-4F * std::max(1.0F, std::abs(ref[i]));
          ASSERT_NEAR(got_f32[i], ref[i], tol) << "F32 mismatch at " << i;
          // Convert got_bf16 to float and verify it matches BF16 rounding of got_f32.
          const std::uint32_t bf_bits = static_cast<std::uint32_t>(got_bf16[i]) << 16U;
          const float bf_val = std::bit_cast<float>(bf_bits);
          const float bf_tol = 1e-2F * std::max(1.0F, std::abs(ref[i]));
          ASSERT_NEAR(bf_val, ref[i], bf_tol) << "BF16 mismatch at " << i;
          if (!got_dq_bf16.empty()) {
            const std::uint32_t dq_bits = static_cast<std::uint32_t>(got_dq_bf16[i]) << 16U;
            const float dq_val = std::bit_cast<float>(dq_bits);
            // cuBLAS BF16-output split-K (REDUCTION_SCHEME_OUTPUT_TYPE) rounds each
            // partial K-slice to BF16 before summing, so cancellation can scale the
            // rounding error with the dot product's L1 magnitude rather than |ref[i]|.
            float dq_tol = bf_tol;
            if (std::abs(dq_val - ref[i]) > dq_tol) {
              const std::uint64_t row = i / kOut;
              const std::uint64_t col = i % kOut;
              const Dot d = DotOf(w->row(0, kFirstRow + col), x.row(row), kK);
              dq_tol = std::max(bf_tol, static_cast<float>((1e-2 * d.abs) + 1e-2));
            }
            ASSERT_NEAR(dq_val, ref[i], dq_tol) << "RunDequantGemm BF16 mismatch at " << i;
          }
        }
      }
    }
  }
}

// Wave 25A: per-BK=64 INT8 NVFP4 prefill pipe on sm_80..sm_99 isolates 100x
// channel outliers to a single 64-element block, guards tiny/subnormal amax
// against 127/amax -> +Inf wrap-around, and propagates NaN.
TEST_F(DecodeGpuTest, Nvfp4Sm86Int8PipeHandlesOutliersAndNan) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 144;
  constexpr std::uint64_t kFirstRow = 3;
  constexpr std::uint64_t kOut = 135;

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const auto w = Upload(MakeWeight(id, kK, kNTotal, 1, rng_, /*tensor_scale=*/true, 2));
    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{129}}) {
      SCOPED_TRACE(std::format("id={} M={}", static_cast<int>(id), m));
      Inputs x = MakeInputs(m, kK, rng_);
      // Row 0: 100x channel outlier in block 0 (k=5); blocks 1..3 remain normal.
      x.host[5] = 100.0F;
      // Row 1: tiny/subnormal inputs (< 3.73e-37) that would overflow 127/amax if unguarded.
      for (std::uint64_t j = 0; j < kK; ++j) {
        x.host[x.stride + j] = 1e-38F;
      }
      // Row 2: single NaN in block 1 must propagate rather than be dropped by fmaxf.
      x.host[(2 * x.stride) + 70] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x.host);

      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kOut, m, /*bf16_input=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_f32(m * kOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w->weight(),
                                              .first = kFirstRow,
                                              .outputs = kOut,
                                              .x = x_dev.as<float>(),
                                              .rows = m,
                                              .x_stride = x.stride,
                                              .y = y_f32.as<float>(),
                                              .y_stride = kOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_f32.Get<float>();
      const double tol = Tolerance(id, true, kK);
      // Precompute per-BK=64 amax of row 0 so the outlier bound proves block 0's
      // 100x spike stays isolated to block 0 (blocks 1..3 keep small amax).
      double row0_amax[kK / 64] = {};
      for (std::uint64_t b = 0; b < kK / 64; ++b) {
        double am = 0.0;
        for (std::uint64_t j = 0; j < 64; ++j) {
          am = std::max(am, static_cast<double>(std::abs(x.row(0)[(b * 64) + j])));
        }
        row0_amax[b] = am;
      }
      for (std::uint64_t col = 0; col < kOut; ++col) {
        // Row 0 (100x outlier in block 0): bounded by per-BK=64 quantization error.
        const Dot d0 = DotOf(w->row(0, kFirstRow + col), x.row(0), kK);
        double blk64_bound = Bound(d0, tol);
        for (std::uint64_t b = 0; b < kK / 64; ++b) {
          const Dot db = DotOf(w->row(0, kFirstRow + col) + (b * 64), x.row(0) + (b * 64), 64);
          blk64_bound += (0.5 * row0_amax[b] / 127.0) * db.wabs;
        }
        ASSERT_LE(std::abs(got[col] - d0.sum), blk64_bound)
            << "outlier row mismatch at col " << col;
        // Row 1 (tiny subnormals): finite and ~0 (no -1 int8 wrap-around).
        const float v1 = got[kOut + col];
        ASSERT_TRUE(std::isfinite(v1)) << "subnormal row non-finite at col " << col;
        ASSERT_LE(std::abs(v1), 1e-6F) << "subnormal row wrapped at col " << col;
        // Row 2 (NaN): propagates when the weight block is non-zero.
        const Dot d2_blk = DotOf(w->row(0, kFirstRow + col) + 64, x.row(0) + 64, 64);
        if (d2_blk.wabs > 0.0) {
          ASSERT_TRUE(std::isnan(got[(2 * kOut) + col])) << "NaN dropped at col " << col;
        }
        // Row 3 (normal row): tight agreement.
        const Dot d3 = DotOf(w->row(0, kFirstRow + col), x.row(3), kK);
        ASSERT_LE(std::abs(got[(3 * kOut) + col] - d3.sum), Bound(d3, tol))
            << "normal row mismatch at col " << col;
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Wave 25B: pre-Ada (sm_80..88) FP8 DensePipe uses FP16-accum MMA with
// overflow-free per-row-per-BK=64 scaling when |x| > 32, and preserves NaN
// across both block128 and per-tensor scales at BM=64 and BM=128.
TEST_F(DecodeGpuTest, Fp8Sm86DensePipeHandlesOutliersAndNan) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 256;
  constexpr std::uint64_t kFirstRow = 4;
  constexpr std::uint64_t kOut = 140;

  for (const bool per_tensor : {false, true}) {
    const std::uint32_t br = per_tensor ? static_cast<std::uint32_t>(kNTotal) : 128U;
    const std::uint32_t bc = per_tensor ? static_cast<std::uint32_t>(kK) : 128U;
    const auto w = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNTotal, 1, rng_,
                                     /*tensor_scale=*/false, 1, br, bc));
    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{260}}) {
      SCOPED_TRACE(std::format("per_tensor={} M={}", per_tensor, m));
      Inputs x = MakeInputs(m, kK, rng_);
      // Row 0: 1e4 outlier in block 0 (k=5) triggers per-row FP16 scaling.
      x.host[5] = 10000.0F;
      // Row 1: 1e4 outlier in odd BK=64 step (k=70) tests mid-K128 flush.
      x.host[x.stride + 70] = -8000.0F;
      // Row 2: single NaN in block 1 must propagate.
      x.host[(2 * x.stride) + 70] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x.host);
      const Buffer y_f32(m * kOut * sizeof(float));

      const auto st = decode::RunMatrix({.weight = w->weight(),
                                         .first = kFirstRow,
                                         .outputs = kOut,
                                         .x = x_dev.as<float>(),
                                         .rows = m,
                                         .x_stride = x.stride,
                                         .y = y_f32.as<float>(),
                                         .y_stride = kOut},
                                        decode::MatrixPath::kMma, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_f32.Get<float>();
      const double tol = Tolerance(DecoderId::kFp8ScaledSplit, true, kK);
      for (std::uint64_t col = 0; col < kOut; ++col) {
        const Dot d0 = DotOf(w->row(0, kFirstRow + col), x.row(0), kK);
        ASSERT_TRUE(std::isfinite(got[col])) << "row 0 non-finite at col " << col;
        ASSERT_LE(std::abs(got[col] - d0.sum), Bound(d0, tol))
            << "outlier row 0 mismatch at col " << col;

        const Dot d1 = DotOf(w->row(0, kFirstRow + col), x.row(1), kK);
        ASSERT_TRUE(std::isfinite(got[kOut + col])) << "row 1 non-finite at col " << col;
        ASSERT_LE(std::abs(got[kOut + col] - d1.sum), Bound(d1, tol))
            << "outlier row 1 mismatch at col " << col;

        const Dot d2_blk = DotOf(w->row(0, kFirstRow + col) + 64, x.row(0) + 64, 64);
        if (d2_blk.wabs > 0.0) {
          ASSERT_TRUE(std::isnan(got[(2 * kOut) + col])) << "NaN dropped at col " << col;
        }

        const Dot d3 = DotOf(w->row(0, kFirstRow + col), x.row(3), kK);
        ASSERT_LE(std::abs(got[(3 * kOut) + col] - d3.sum), Bound(d3, tol))
            << "normal row mismatch at col " << col;
      }
    }
  }
}

// Wave 25B: pre-Hopper (sm_80..89) 4-bit affine INT8 (m16n8k32) prefill pipe
// handles AWQ (zero-point), GPTQ (permuted act-order), and MLX-4bit (bias)
// with 100x channel outliers, tiny subnormals, and NaN propagation.
TEST_F(DecodeGpuTest, AffineSm86Int8PipeHandlesOutliersAndNan) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 144;
  constexpr std::uint64_t kFirstRow = 3;
  constexpr std::uint64_t kOut = 135;

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const DecoderId id : {DecoderId::kAffineSplit, DecoderId::kAffinePermuted}) {
    const auto w = Upload(MakeWeight(id, kK, kNTotal, 1, rng_, /*tensor_scale=*/false, 1));
    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{260}}) {
      SCOPED_TRACE(std::format("id={} M={}", static_cast<int>(id), m));
      Inputs x = MakeInputs(m, kK, rng_);
      x.host[5] = 100.0F;
      for (std::uint64_t j = 0; j < kK; ++j) {
        x.host[x.stride + j] = 1e-38F;
      }
      x.host[(2 * x.stride) + 70] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x.host);

      const bool permuted = (id == DecoderId::kAffinePermuted);
      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kOut, m, /*bf16_input=*/false, permuted);
      const Buffer scratch(scratch_bytes);
      const Buffer y_f32(m * kOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w->weight(),
                                              .first = kFirstRow,
                                              .outputs = kOut,
                                              .x = x_dev.as<float>(),
                                              .rows = m,
                                              .x_stride = x.stride,
                                              .y = y_f32.as<float>(),
                                              .y_stride = kOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_f32.Get<float>();
      const double tol = Tolerance(id, true, kK);
      for (std::uint64_t col = 0; col < kOut; ++col) {
        const Dot d0 = DotOf(w->row(0, kFirstRow + col), x.row(0), kK);
        ASSERT_TRUE(std::isfinite(got[col])) << "outlier row non-finite at col " << col;
        ASSERT_LE(std::abs(got[col] - d0.sum), Bound(d0, tol) + (0.5 * 100.0 / 127.0) * d0.wabs)
            << "outlier row mismatch at col " << col;

        const float v1 = got[kOut + col];
        ASSERT_TRUE(std::isfinite(v1)) << "subnormal row non-finite at col " << col;
        ASSERT_LE(std::abs(v1), 1e-6F) << "subnormal row wrapped at col " << col;

        ASSERT_TRUE(std::isnan(got[(2 * kOut) + col])) << "NaN dropped at col " << col;

        const Dot d3 = DotOf(w->row(0, kFirstRow + col), x.row(3), kK);
        ASSERT_LE(std::abs(got[(3 * kOut) + col] - d3.sum), Bound(d3, tol))
            << "normal row mismatch at col " << col;
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Track 2V: Nvfp4GroupedPipeKernel BM=128 (pairs >= experts * 64) vs BM=64 and
// fused kRelu2 epilogue (both F32 and BF16 output) across kNvfp4Split / kNvfp4Atoms
// and N % 128 != 0.
TEST_F(DecodeGpuTest, Nvfp4GroupedPipeWideAndRelu2) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 144;
  constexpr std::uint64_t kFirstRow = 3;
  constexpr std::uint64_t kOut = 135;  // odd N, N % 128 != 0
  constexpr std::uint64_t kExperts = 4;

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const auto w = Upload(MakeWeight(id, kK, kNTotal, kExperts, rng_, /*tensor_scale=*/true, 2));
    format::TensorFormat one = w->weight().format;
    one.shape = format::ShapeOf(std::array{kK, kNTotal}).value();
    std::vector<decode::Operand> host_ops(kExperts);
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      auto we = w->weight(e);
      auto op = decode::OperandOf(we);
      ASSERT_TRUE(op.has_value());
      host_ops[e] = *op;
    }
    const Buffer dev_ops(host_ops);

    // Test both narrow (pairs < experts * 64 -> BM=64) and wide (pairs >= experts * 64 -> BM=128).
    for (const std::uint64_t pairs_per_expert : {32ULL, 96ULL, 192ULL}) {
      const std::uint64_t pairs = kExperts * pairs_per_expert;
      SCOPED_TRACE(std::format("id={} pairs={}", static_cast<int>(id), pairs));
      const Inputs x = MakeInputs(pairs, kK, rng_);
      std::vector<std::int32_t> offsets(kExperts + 1);
      std::vector<std::int32_t> pair_rows(pairs);
      std::vector<std::int32_t> pair_out(pairs);
      for (std::uint64_t e = 0; e <= kExperts; ++e) {
        offsets[e] = static_cast<std::int32_t>(e * pairs_per_expert);
      }
      for (std::uint64_t p = 0; p < pairs; ++p) {
        pair_rows[p] = static_cast<std::int32_t>(p);
        pair_out[p] = static_cast<std::int32_t>(pairs - 1 - p);  // reverse scatter
      }
      const Buffer dev_offsets(offsets);
      const Buffer dev_pair_rows(pair_rows);
      const Buffer dev_pair_out(pair_out);

      // Reference: TileKernel (tile_form = 1) plain grouped product.
      const Buffer y_tile(pairs * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunGrouped({.format = one,
                                      .experts = dev_ops.as<decode::Operand>(),
                                      .experts_count = kExperts,
                                      .first = kFirstRow,
                                      .outputs = kOut,
                                      .offsets = dev_offsets.as<std::int32_t>(),
                                      .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                      .pair_out = dev_pair_out.as<std::int32_t>(),
                                      .pairs = pairs,
                                      .x = x.device->as<float>(),
                                      .x_rows = pairs,
                                      .x_stride = x.stride,
                                      .y = y_tile.as<float>(),
                                      .y_rows = pairs,
                                      .y_stride = kOut,
                                      .rows_hint = 64,
                                      .tile_form = 1},
                                     nullptr)
                      .has_value());

      // Plain grouped pipe (tile_form = 2): BM=64 or BM=128.
      const Buffer y_pipe(pairs * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunGrouped({.format = one,
                                      .experts = dev_ops.as<decode::Operand>(),
                                      .experts_count = kExperts,
                                      .first = kFirstRow,
                                      .outputs = kOut,
                                      .offsets = dev_offsets.as<std::int32_t>(),
                                      .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                      .pair_out = dev_pair_out.as<std::int32_t>(),
                                      .pairs = pairs,
                                      .x = x.device->as<float>(),
                                      .x_rows = pairs,
                                      .x_stride = x.stride,
                                      .y = y_pipe.as<float>(),
                                      .y_rows = pairs,
                                      .y_stride = kOut,
                                      .rows_hint = 64,
                                      .tile_form = 2},
                                     nullptr)
                      .has_value());

      // Fused kRelu2 epilogue (F32 out).
      const Buffer y_relu2_f32(pairs * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                         .experts = dev_ops.as<decode::Operand>(),
                                         .experts_count = kExperts,
                                         .first = kFirstRow,
                                         .outputs = kOut,
                                         .offsets = dev_offsets.as<std::int32_t>(),
                                         .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                         .pair_out = dev_pair_out.as<std::int32_t>(),
                                         .pairs = pairs,
                                         .x = x.device->as<float>(),
                                         .x_rows = pairs,
                                         .x_stride = x.stride,
                                         .y = y_relu2_f32.as<float>(),
                                         .y_rows = pairs,
                                         .y_stride = kOut,
                                         .rows_hint = 64,
                                         .up_experts = dev_ops.as<decode::Operand>(),
                                         .up_format = one,
                                         .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2)},
                                        nullptr)
                      .has_value());

      // Fused kRelu2 epilogue (BF16 out).
      const Buffer y_relu2_bf16(pairs * kOut * sizeof(std::uint16_t));
      ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                         .experts = dev_ops.as<decode::Operand>(),
                                         .experts_count = kExperts,
                                         .first = kFirstRow,
                                         .outputs = kOut,
                                         .offsets = dev_offsets.as<std::int32_t>(),
                                         .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                         .pair_out = dev_pair_out.as<std::int32_t>(),
                                         .pairs = pairs,
                                         .x = x.device->as<float>(),
                                         .x_rows = pairs,
                                         .x_stride = x.stride,
                                         .y_bf16 = y_relu2_bf16.as<void>(),
                                         .y_rows = pairs,
                                         .y_stride = kOut,
                                         .rows_hint = 64,
                                         .up_experts = dev_ops.as<decode::Operand>(),
                                         .up_format = one,
                                         .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2)},
                                        nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto ref = y_tile.Get<float>();
      const auto got_pipe = y_pipe.Get<float>();
      const auto got_r2_f32 = y_relu2_f32.Get<float>();
      const auto got_r2_bf16 = y_relu2_bf16.Get<std::uint16_t>();
      for (std::size_t i = 0; i < ref.size(); ++i) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got_pipe[i]), std::bit_cast<std::uint32_t>(ref[i]))
            << "grouped pipe bit-mismatch vs TileKernel at " << i;
        const float r = ref[i] > 0.0F ? ref[i] : 0.0F;
        const float expected_r2 = r * r;
        ASSERT_EQ(std::bit_cast<std::uint32_t>(got_r2_f32[i]),
                  std::bit_cast<std::uint32_t>(expected_r2))
            << "grouped kRelu2 F32 bit-mismatch at " << i;
        // Verify BF16 output equals RNE rounding of expected_r2.
        const std::uint32_t f_bits = std::bit_cast<std::uint32_t>(expected_r2);
        const std::uint32_t lsb = (f_bits >> 16U) & 1U;
        const std::uint16_t expected_bf16 =
            static_cast<std::uint16_t>((f_bits + 0x7FFFU + lsb) >> 16U);
        ASSERT_EQ(got_r2_bf16[i], expected_bf16) << "grouped kRelu2 BF16 bit-mismatch at " << i;
      }

      // Track 2AD: Fused kRelu2 with per-expert up_scale (both F32 and BF16 out)
      // must be bit-exact against (TileKernel * up_scale[e]) -> relu2 -> f32/bf16.
      const std::vector<float> host_up_scale = {0.75F, -1.25F, 2.5F, 0.375F};
      const Buffer dev_up_scale(host_up_scale);
      const Buffer y_scaled_f32(pairs * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                         .experts = dev_ops.as<decode::Operand>(),
                                         .experts_count = kExperts,
                                         .first = kFirstRow,
                                         .outputs = kOut,
                                         .offsets = dev_offsets.as<std::int32_t>(),
                                         .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                         .pair_out = dev_pair_out.as<std::int32_t>(),
                                         .pairs = pairs,
                                         .x = x.device->as<float>(),
                                         .x_rows = pairs,
                                         .x_stride = x.stride,
                                         .y = y_scaled_f32.as<float>(),
                                         .y_rows = pairs,
                                         .y_stride = kOut,
                                         .rows_hint = 64,
                                         .up_experts = dev_ops.as<decode::Operand>(),
                                         .up_format = one,
                                         .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2),
                                         .up_scale = dev_up_scale.as<float>()},
                                        nullptr)
                      .has_value());
      const Buffer y_scaled_bf16(pairs * kOut * sizeof(std::uint16_t));
      ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                         .experts = dev_ops.as<decode::Operand>(),
                                         .experts_count = kExperts,
                                         .first = kFirstRow,
                                         .outputs = kOut,
                                         .offsets = dev_offsets.as<std::int32_t>(),
                                         .pair_rows = dev_pair_rows.as<std::int32_t>(),
                                         .pair_out = dev_pair_out.as<std::int32_t>(),
                                         .pairs = pairs,
                                         .x = x.device->as<float>(),
                                         .x_rows = pairs,
                                         .x_stride = x.stride,
                                         .y_bf16 = y_scaled_bf16.as<void>(),
                                         .y_rows = pairs,
                                         .y_stride = kOut,
                                         .rows_hint = 64,
                                         .up_experts = dev_ops.as<decode::Operand>(),
                                         .up_format = one,
                                         .glu = static_cast<std::uint8_t>(ir::GluKind::kRelu2),
                                         .up_scale = dev_up_scale.as<float>()},
                                        nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got_sc_f32 = y_scaled_f32.Get<float>();
      const auto got_sc_bf16 = y_scaled_bf16.Get<std::uint16_t>();
      for (std::uint64_t e = 0; e < kExperts; ++e) {
        const float sc = host_up_scale[e];
        for (std::uint64_t p = e * pairs_per_expert; p < (e + 1) * pairs_per_expert; ++p) {
          const std::uint64_t out_row = static_cast<std::uint64_t>(pair_out[p]);
          for (std::uint64_t col = 0; col < kOut; ++col) {
            const std::size_t idx = static_cast<std::size_t>((out_row * kOut) + col);
            const float v = ref[idx] * sc;
            const float r = v > 0.0F ? v : 0.0F;
            const float expected_r2 = r * r;
            ASSERT_EQ(std::bit_cast<std::uint32_t>(got_sc_f32[idx]),
                      std::bit_cast<std::uint32_t>(expected_r2))
                << "grouped scaled kRelu2 F32 bit-mismatch at expert=" << e << " idx=" << idx;
            const std::uint32_t f_bits = std::bit_cast<std::uint32_t>(expected_r2);
            const std::uint32_t lsb = (f_bits >> 16U) & 1U;
            const std::uint16_t expected_bf16 =
                static_cast<std::uint16_t>((f_bits + 0x7FFFU + lsb) >> 16U);
            ASSERT_EQ(got_sc_bf16[idx], expected_bf16)
                << "grouped scaled kRelu2 BF16 bit-mismatch at expert=" << e << " idx=" << idx;
          }
        }
      }
    }
  }
}

// Track 2AA: Multi-CTA PrepareResidentRoute (>4096 pairs) must match single-CTA
// compaction, offsets, descriptor tables, dropped-row zeroing, and emitted
// compacted tile-descriptor tables across uniform, skewed (with empty experts
// and dropped IDs), and all-dropped 512-expert x 40,960-pair routes.
TEST_F(DecodeGpuTest, MultiCtaResidentRouteMatchesSingleCtaAndBuildsExactTileList) {
  constexpr std::uint32_t kExperts = 512;
  constexpr std::uint32_t kUsed = 10;
  constexpr std::uint32_t kTokens = 4096;
  constexpr std::uint32_t kPairs = kUsed * kTokens;  // 40,960
  constexpr std::uint32_t kGroups = kExperts;
  constexpr std::uint32_t kTileM = 128;
  constexpr std::uint32_t kYOut = 16;
  const std::uint64_t max_tiles = decode::MaxGroupedTiles(kPairs, kGroups, kTileM);
  ASSERT_EQ(decode::AffineGroupedPipeTileM(kPairs, kGroups), kTileM);
  ASSERT_EQ(decode::AffineGroupedPipeTileM(kGroups * decode::kAffineGroupedPipeWideMean, kGroups),
            decode::kAffineGroupedPipeBMWide);
  ASSERT_EQ(
      decode::AffineGroupedPipeTileM((kGroups * decode::kAffineGroupedPipeWideMean) - 1U, kGroups),
      decode::kAffineGroupedPipeBM);
  ASSERT_EQ(max_tiles, 828U);

  for (const int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    std::vector<std::int32_t> ids(kPairs);
    if (mode == 0) {
      // Uniform across all 512 experts (80 pairs each).
      for (std::uint32_t p = 0; p < kPairs; ++p) ids[p] = static_cast<std::int32_t>(p % kExperts);
    } else if (mode == 1) {
      // Skewed: half empty, 1 hot expert (>10k pairs), boundary sizes (1, 64, 65, 128, 129),
      // and negative / out-of-range dropped IDs.
      for (std::uint32_t p = 0; p < kPairs; ++p) {
        const std::uint32_t r = rng_() % 100U;
        if (r < 3U) {
          ids[p] = -1;
        } else if (r < 5U) {
          ids[p] = static_cast<std::int32_t>(kExperts);
        } else if (r < 30U) {
          ids[p] = 7;  // hot expert
        } else {
          // Only even experts active (256 empty odd experts except expert 7).
          ids[p] = static_cast<std::int32_t>((rng_() % (kExperts / 2U)) * 2U);
        }
      }
    } else {
      // All dropped: 0 active groups, 0 tiles.
      std::ranges::fill(ids, -1);
    }

    const Buffer d_ids(ids);
    decode::Operand first{};
    first.data = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{1} << 20U);
    first.k = 128;
    decode::Operand second{};
    second.data = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{1} << 24U);
    second.k = 128;

    auto run_route = [&](bool multi_cta) {
      const Buffer table(kGroups * sizeof(decode::Operand));
      const Buffer table2(kGroups * sizeof(decode::Operand));
      const Buffer offsets((kGroups + 1U) * sizeof(std::int32_t));
      const Buffer pair_rows(kPairs * sizeof(std::int32_t));
      const Buffer pair_out(kPairs * sizeof(std::int32_t));
      const Buffer tile_descs(max_tiles * sizeof(decode::GroupedTileDesc));
      const Buffer tile_count(sizeof(std::uint32_t));
      const Buffer work_counts(2U * kExperts * sizeof(std::int32_t));
      const Buffer y(kPairs * kYOut * sizeof(float));
      y.Fill(0x7F);
      const decode::ResidentRoute route{
          .first = first,
          .data_pitch = 256,
          .experts = kExperts,
          .ids = d_ids.as<std::int32_t>(),
          .ids_stride = kUsed,
          .used = kUsed,
          .tokens = kTokens,
          .per_slot_input = false,
          .groups = kGroups,
          .descriptors = table.as<decode::Operand>(),
          .offsets = offsets.as<std::int32_t>(),
          .pair_rows = pair_rows.as<std::int32_t>(),
          .pair_out = pair_out.as<std::int32_t>(),
          .y = y.as<float>(),
          .y_stride = kYOut,
          .y_outputs = kYOut,
          .second_descriptors = table2.as<decode::Operand>(),
          .second_first = second,
          .second_data_pitch = 512,
          .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
          .tile_count = tile_count.as<std::uint32_t>(),
          .tile_m = kTileM,
          .work_counts = multi_cta ? work_counts.as<std::int32_t>() : nullptr};
      EXPECT_TRUE(decode::PrepareResidentRoute(route, nullptr).has_value());
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      return std::tuple{
          table.Get<decode::Operand>(),       table2.Get<decode::Operand>(),
          offsets.Get<std::int32_t>(),        pair_rows.Get<std::int32_t>(),
          pair_out.Get<std::int32_t>(),       tile_descs.Get<decode::GroupedTileDesc>(),
          tile_count.Get<std::uint32_t>()[0], y.Get<float>()};
    };

    const auto [t1, t2_1, off1, pr1, po1, td1, tc1, y1] = run_route(false);
    const auto [t2, t2_2, off2, pr2, po2, td2, tc2, y2] = run_route(true);

    ASSERT_EQ(tc1, tc2);
    ASSERT_LE(tc2, max_tiles);
    ASSERT_EQ(off1, off2);
    for (std::uint32_t g = 0; g < kGroups; ++g) {
      ASSERT_EQ(t1[g].data, t2[g].data) << g;
      ASSERT_EQ(t2_1[g].data, t2_2[g].data) << g;
    }
    for (std::uint32_t ti = 0; ti < tc2; ++ti) {
      ASSERT_EQ(td1[ti].group, td2[ti].group) << ti;
      ASSERT_EQ(td1[ti].m_start, td2[ti].m_start) << ti;
      ASSERT_EQ(td1[ti].m_count, td2[ti].m_count) << ti;
      ASSERT_GE(td2[ti].m_count, 1U) << ti;
      ASSERT_LE(td2[ti].m_count, kTileM) << ti;
    }
    // Verify tiles exactly partition [0, total) with zero gaps or overlaps.
    const auto total = static_cast<std::uint32_t>(off2[kGroups]);
    std::uint32_t cursor = 0;
    for (std::uint32_t ti = 0; ti < tc2; ++ti) {
      ASSERT_EQ(td2[ti].m_start, cursor) << ti;
      ASSERT_GE(td2[ti].m_start, static_cast<std::uint32_t>(off2[td2[ti].group]));
      ASSERT_LE(td2[ti].m_start + td2[ti].m_count,
                static_cast<std::uint32_t>(off2[td2[ti].group + 1U]));
      cursor += td2[ti].m_count;
    }
    ASSERT_EQ(cursor, total);
    // Verify multi-CTA scatter matches dropped-row zeroing and expert membership.
    std::vector<std::uint8_t> seen(kPairs, 0);
    for (std::uint32_t g = 0; g < kGroups; ++g) {
      const auto lo = static_cast<std::uint32_t>(off2[g]);
      const auto hi = static_cast<std::uint32_t>(off2[g + 1U]);
      if (lo == hi) continue;
      const auto exp_e = static_cast<std::int32_t>(
          (reinterpret_cast<std::uintptr_t>(t2[g].data) - (std::uintptr_t{1} << 20U)) / 256U);
      for (std::uint32_t i = lo; i < hi; ++i) {
        const auto p = static_cast<std::uint32_t>(po2[i]);
        ASSERT_LT(p, kPairs);
        ASSERT_EQ(seen[p], 0U);
        seen[p] = 1U;
        ASSERT_EQ(ids[p], exp_e);
        ASSERT_EQ(pr2[i], static_cast<std::int32_t>(p / kUsed));
      }
    }
    for (std::uint32_t p = 0; p < kPairs; ++p) {
      const bool dropped = (ids[p] < 0 || static_cast<std::uint32_t>(ids[p]) >= kExperts);
      ASSERT_EQ(seen[p], dropped ? 0U : 1U) << p;
      if (dropped) {
        for (std::uint32_t j = 0; j < kYOut; ++j) ASSERT_EQ(y2[(p * kYOut) + j], 0.0F);
      }
    }
  }
}

// Track 2AA: Bit-exactness of multi-CTA PrepareResidentRoute + compacted BM=128
// tile-list AffineGroupedPipeKernel across 512 experts x 40,960 pairs (group=64,
// kOffset=true, BF16 & F32, plain & GLU, odd N, empty experts, skewed & uniform)
// against the incumbent TileKernel path.
TEST_F(DecodeGpuTest, AffineGroupedPipeBm128TileListBitExactOn512Experts) {
  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kOddN = 131;  // odd N to test tail stores & unaligned pairs
  constexpr std::uint32_t kExperts = 512;
  constexpr std::uint32_t kUsed = 10;
  constexpr std::uint32_t kTokens = 4096;
  constexpr std::uint32_t kPairs = kUsed * kTokens;  // 40,960
  constexpr std::uint32_t kGroups = kExperts;
  constexpr std::uint32_t kTileM = 128;

  // Build 4-bit group=64 BF16-scale + bias (kOffset=true) gate and up expert weights.
  format::TensorFormat fmt{
      .encoding = format::Encoding::kAffine,
      .params = {.bits = 4, .group = 64, .scale = format::AffineScale::kBF16, .zero_point = false},
      .layout = format::Layout::kSplit,
      .shape = ir::ShapeOf({kK, kOddN, kExperts})};
  auto one = fmt;
  one.shape.rank = 2;
  one.shape.ne[2] = 1;

  auto make_affine_experts = [&](std::uint32_t seed_salt) {
    std::mt19937 gen(0x2AA000U + seed_salt);
    const std::uint64_t groups_k = kK / 64U;
    const std::uint64_t data_mat = kOddN * (kK / 2U);
    const std::uint64_t scale_mat = kOddN * groups_k * 2U;
    std::vector<std::uint8_t> codes(kExperts * data_mat);
    std::vector<std::uint16_t> scales(kExperts * kOddN * groups_k);
    std::vector<std::uint16_t> biases(kExperts * kOddN * groups_k);
    for (auto& b : codes) b = static_cast<std::uint8_t>(gen() & 0xFFU);
    auto to_bf16 = [](float v) -> std::uint16_t {
      const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
      return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
    };
    std::uniform_real_distribution<float> sdist(0.02F, 0.15F);
    std::uniform_real_distribution<float> bdist(-0.5F, 0.5F);
    for (auto& s : scales) s = to_bf16(sdist(gen));
    for (auto& b : biases) b = to_bf16(bdist(gen));
    auto d_codes = std::make_unique<Buffer>(codes);
    auto d_scales = std::make_unique<Buffer>(scales);
    auto d_biases = std::make_unique<Buffer>(biases);
    std::array<decode::DevicePart, 3> parts{
        decode::DevicePart{format::PartRole::kCodes, d_codes->as<void>(), data_mat * kExperts},
        decode::DevicePart{format::PartRole::kBlockScales, d_scales->as<void>(),
                           scale_mat * kExperts},
        decode::DevicePart{format::PartRole::kBiases, d_biases->as<void>(), scale_mat * kExperts}};
    auto op0 = decode::OperandOf({.format = fmt, .parts = parts, .matrix = 0});
    EXPECT_TRUE(op0.has_value()) << op0.error();
    return std::tuple{std::move(d_codes), std::move(d_scales), std::move(d_biases), *op0, data_mat,
                      scale_mat};
  };

  auto [gc, gs, gb, g_op0, data_pitch, scale_pitch] = make_affine_experts(1);
  auto [uc, us, ub, u_op0, u_data_pitch, u_scale_pitch] = make_affine_experts(2);

  // Inputs: F32 x [kTokens, kK] rounded to BF16 so BF16-input path has identical
  // BF16 values to F32-input TileKernel.
  std::vector<float> x_f32(kTokens * kK);
  std::vector<std::uint16_t> x_bf16(kTokens * kK);
  std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
  for (std::size_t i = 0; i < x_f32.size(); ++i) {
    const float v = xdist(rng_);
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    const std::uint16_t b =
        static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
    x_bf16[i] = b;
    x_f32[i] = std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
  }
  const Buffer d_x_f32(x_f32);
  const Buffer d_x_bf16(x_bf16);

  const std::uint64_t max_tiles = decode::MaxGroupedTiles(kPairs, kGroups, kTileM);
  const Buffer table_g(kGroups * sizeof(decode::Operand));
  const Buffer table_u(kGroups * sizeof(decode::Operand));
  const Buffer offsets((kGroups + 1U) * sizeof(std::int32_t));
  const Buffer pair_rows(kPairs * sizeof(std::int32_t));
  const Buffer pair_out(kPairs * sizeof(std::int32_t));
  const Buffer tile_descs(max_tiles * sizeof(decode::GroupedTileDesc));
  const Buffer tile_count(sizeof(std::uint32_t));
  const Buffer work_counts(2U * kExperts * sizeof(std::int32_t));

  for (const bool skewed : {false, true}) {
    SCOPED_TRACE(skewed ? "skewed+empty" : "uniform");
    std::vector<std::int32_t> ids(kPairs);
    if (!skewed) {
      for (std::uint32_t p = 0; p < kPairs; ++p) ids[p] = static_cast<std::int32_t>(p % kExperts);
    } else {
      for (std::uint32_t p = 0; p < kPairs; ++p) {
        const std::uint32_t r = rng_() % 100U;
        if (r < 2U) {
          ids[p] = -1;  // dropped
        } else if (r < 25U) {
          ids[p] = 13;  // hot expert (>9,000 pairs -> >70 BM=128 tiles)
        } else {
          // Every 3rd expert empty; remaining experts span 1..200 pairs.
          std::uint32_t e = rng_() % kExperts;
          if (e % 3U == 0U) e = (e + 1U) % kExperts;
          ids[p] = static_cast<std::int32_t>(e);
        }
      }
    }
    const Buffer d_ids(ids);
    const Buffer y_ref(kPairs * kOddN * sizeof(float));
    const Buffer y_pipe_f32(kPairs * kOddN * sizeof(float));
    const Buffer y_pipe_bf16(kPairs * kOddN * sizeof(std::uint16_t));
    const Buffer y_glu_sparse(kPairs * kOddN * sizeof(float));
    const Buffer y_glu_tile_f32(kPairs * kOddN * sizeof(float));
    const Buffer y_glu_tile_bf16(kPairs * kOddN * sizeof(std::uint16_t));
    y_ref.Fill(0);
    y_pipe_f32.Fill(0);
    y_pipe_bf16.Fill(0);
    y_glu_sparse.Fill(0);
    y_glu_tile_f32.Fill(0);
    y_glu_tile_bf16.Fill(0);

    const decode::ResidentRoute route{.first = g_op0,
                                      .data_pitch = data_pitch,
                                      .scales_pitch = scale_pitch,
                                      .biases_pitch = scale_pitch,
                                      .experts = kExperts,
                                      .ids = d_ids.as<std::int32_t>(),
                                      .ids_stride = kUsed,
                                      .used = kUsed,
                                      .tokens = kTokens,
                                      .per_slot_input = false,
                                      .groups = kGroups,
                                      .descriptors = table_g.as<decode::Operand>(),
                                      .offsets = offsets.as<std::int32_t>(),
                                      .pair_rows = pair_rows.as<std::int32_t>(),
                                      .pair_out = pair_out.as<std::int32_t>(),
                                      .y = y_pipe_f32.as<float>(),
                                      .y_stride = kOddN,
                                      .y_outputs = kOddN,
                                      .second_descriptors = table_u.as<decode::Operand>(),
                                      .second_first = u_op0,
                                      .second_data_pitch = u_data_pitch,
                                      .second_scales_pitch = u_scale_pitch,
                                      .second_biases_pitch = u_scale_pitch,
                                      .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
                                      .tile_count = tile_count.as<std::uint32_t>(),
                                      .tile_m = kTileM,
                                      .work_counts = work_counts.as<std::int32_t>()};
    ASSERT_TRUE(decode::PrepareResidentRoute(route, nullptr).has_value());

    // 1. Incumbent TileKernel reference (tile_form = 1, no tile_descs).
    ASSERT_TRUE(decode::RunGrouped({.format = one,
                                    .experts = table_g.as<decode::Operand>(),
                                    .experts_count = kGroups,
                                    .first = 0,
                                    .outputs = kOddN,
                                    .offsets = offsets.as<std::int32_t>(),
                                    .pair_rows = pair_rows.as<std::int32_t>(),
                                    .pair_out = pair_out.as<std::int32_t>(),
                                    .pairs = kPairs,
                                    .x = d_x_f32.as<float>(),
                                    .x_rows = kTokens,
                                    .x_stride = kK,
                                    .y = y_ref.as<float>(),
                                    .y_rows = kPairs,
                                    .y_stride = kOddN,
                                    .rows_hint = kTokens,
                                    .tile_form = 1},
                                   nullptr)
                    .has_value());

    // 2. Plain BM=128 tile-list AffineGroupedPipeKernel (F32 in / F32 out).
    ASSERT_TRUE(decode::RunGrouped({.format = one,
                                    .experts = table_g.as<decode::Operand>(),
                                    .experts_count = kGroups,
                                    .first = 0,
                                    .outputs = kOddN,
                                    .offsets = offsets.as<std::int32_t>(),
                                    .pair_rows = pair_rows.as<std::int32_t>(),
                                    .pair_out = pair_out.as<std::int32_t>(),
                                    .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
                                    .tile_count = tile_count.as<std::uint32_t>(),
                                    .tile_m = kTileM,
                                    .pairs = kPairs,
                                    .x = d_x_f32.as<float>(),
                                    .x_rows = kTokens,
                                    .x_stride = kK,
                                    .y = y_pipe_f32.as<float>(),
                                    .y_rows = kPairs,
                                    .y_stride = kOddN,
                                    .rows_hint = kTokens,
                                    .tile_form = 2},
                                   nullptr)
                    .has_value());

    // 3. Plain BM=128 tile-list AffineGroupedPipeKernel (BF16 in / BF16 out).
    ASSERT_TRUE(decode::RunGrouped({.format = one,
                                    .experts = table_g.as<decode::Operand>(),
                                    .experts_count = kGroups,
                                    .first = 0,
                                    .outputs = kOddN,
                                    .offsets = offsets.as<std::int32_t>(),
                                    .pair_rows = pair_rows.as<std::int32_t>(),
                                    .pair_out = pair_out.as<std::int32_t>(),
                                    .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
                                    .tile_count = tile_count.as<std::uint32_t>(),
                                    .tile_m = kTileM,
                                    .pairs = kPairs,
                                    .x_bf16 = d_x_bf16.as<void>(),
                                    .x_rows = kTokens,
                                    .x_stride = kK,
                                    .y_bf16 = y_pipe_bf16.as<void>(),
                                    .y_rows = kPairs,
                                    .y_stride = kOddN,
                                    .rows_hint = kTokens,
                                    .tile_form = 2},
                                   nullptr)
                    .has_value());

    // 4. Fused SwiGLU sparse 3D-grid vs BM=128 tile-list (F32 & BF16).
    ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                       .experts = table_g.as<decode::Operand>(),
                                       .experts_count = kGroups,
                                       .first = 0,
                                       .outputs = kOddN,
                                       .offsets = offsets.as<std::int32_t>(),
                                       .pair_rows = pair_rows.as<std::int32_t>(),
                                       .pair_out = pair_out.as<std::int32_t>(),
                                       .pairs = kPairs,
                                       .x = d_x_f32.as<float>(),
                                       .x_rows = kTokens,
                                       .x_stride = kK,
                                       .y = y_glu_sparse.as<float>(),
                                       .y_rows = kPairs,
                                       .y_stride = kOddN,
                                       .rows_hint = kTokens,
                                       .up_experts = table_u.as<decode::Operand>(),
                                       .up_format = one,
                                       .glu = 0},
                                      nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                       .experts = table_g.as<decode::Operand>(),
                                       .experts_count = kGroups,
                                       .first = 0,
                                       .outputs = kOddN,
                                       .offsets = offsets.as<std::int32_t>(),
                                       .pair_rows = pair_rows.as<std::int32_t>(),
                                       .pair_out = pair_out.as<std::int32_t>(),
                                       .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
                                       .tile_count = tile_count.as<std::uint32_t>(),
                                       .tile_m = kTileM,
                                       .pairs = kPairs,
                                       .x = d_x_f32.as<float>(),
                                       .x_rows = kTokens,
                                       .x_stride = kK,
                                       .y = y_glu_tile_f32.as<float>(),
                                       .y_rows = kPairs,
                                       .y_stride = kOddN,
                                       .rows_hint = kTokens,
                                       .up_experts = table_u.as<decode::Operand>(),
                                       .up_format = one,
                                       .glu = 0},
                                      nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunGroupedGlu({.format = one,
                                       .experts = table_g.as<decode::Operand>(),
                                       .experts_count = kGroups,
                                       .first = 0,
                                       .outputs = kOddN,
                                       .offsets = offsets.as<std::int32_t>(),
                                       .pair_rows = pair_rows.as<std::int32_t>(),
                                       .pair_out = pair_out.as<std::int32_t>(),
                                       .tile_descs = tile_descs.as<decode::GroupedTileDesc>(),
                                       .tile_count = tile_count.as<std::uint32_t>(),
                                       .tile_m = kTileM,
                                       .pairs = kPairs,
                                       .x_bf16 = d_x_bf16.as<void>(),
                                       .x_rows = kTokens,
                                       .x_stride = kK,
                                       .y_bf16 = y_glu_tile_bf16.as<void>(),
                                       .y_rows = kPairs,
                                       .y_stride = kOddN,
                                       .rows_hint = kTokens,
                                       .up_experts = table_u.as<decode::Operand>(),
                                       .up_format = one,
                                       .glu = 0},
                                      nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ref = y_ref.Get<float>();
    const auto got_f32 = y_pipe_f32.Get<float>();
    const auto got_bf16 = y_pipe_bf16.Get<std::uint16_t>();
    const auto glu_ref = y_glu_sparse.Get<float>();
    const auto glu_f32 = y_glu_tile_f32.Get<float>();
    const auto glu_bf16 = y_glu_tile_bf16.Get<std::uint16_t>();

    auto rne_bf16 = [](float v) -> std::uint16_t {
      const std::uint32_t f_bits = std::bit_cast<std::uint32_t>(v);
      return static_cast<std::uint16_t>((f_bits + 0x7FFFU + ((f_bits >> 16U) & 1U)) >> 16U);
    };
    for (std::size_t i = 0; i < ref.size(); ++i) {
      ASSERT_EQ(std::bit_cast<std::uint32_t>(got_f32[i]), std::bit_cast<std::uint32_t>(ref[i]))
          << "plain BM=128 tile-list F32 bit-mismatch vs TileKernel at " << i;
      ASSERT_EQ(got_bf16[i], rne_bf16(ref[i]))
          << "plain BM=128 tile-list BF16 bit-mismatch vs TileKernel at " << i;
      ASSERT_EQ(std::bit_cast<std::uint32_t>(glu_f32[i]), std::bit_cast<std::uint32_t>(glu_ref[i]))
          << "GLU BM=128 tile-list F32 bit-mismatch vs sparse at " << i;
      ASSERT_EQ(glu_bf16[i], rne_bf16(glu_ref[i]))
          << "GLU BM=128 tile-list BF16 bit-mismatch vs sparse at " << i;
    }
  }
}

TEST_F(DecodeGpuTest, Mxfp8GroupedGluSwiGluSoftcapMatchesSeparate) {
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kOut = 128;
  constexpr float kGateCap = 20.0f;
  constexpr float kUpCap = 20.0f;

  std::vector<std::unique_ptr<DeviceWeight>> gate_w;
  std::vector<std::unique_ptr<DeviceWeight>> up_w;
  std::vector<decode::Operand> h_gate;
  std::vector<decode::Operand> h_up;
  gate_w.reserve(kExperts);
  up_w.reserve(kExperts);
  for (std::uint64_t e = 0; e < kExperts; ++e) {
    gate_w.push_back(Upload(MakeWeight(DecoderId::kMxfp8Split, kK, kOut, 1, rng_)));
    up_w.push_back(Upload(MakeWeight(DecoderId::kMxfp8Split, kK, kOut, 1, rng_)));
    h_gate.push_back(*decode::OperandOf(gate_w.back()->weight()));
    h_up.push_back(*decode::OperandOf(up_w.back()->weight()));
  }
  const Buffer d_gate(h_gate);
  const Buffer d_up(h_up);

  // Verify both vector decode rows (1, 2, 4) and 64-row pipe tiles (20).
  for (const std::uint64_t tokens : {1ULL, 2ULL, 4ULL, 20ULL}) {
    const bool vec_mode = tokens <= 4ULL;
    const Inputs x = MakeInputs(tokens, kK, rng_);
    std::vector<std::vector<std::int32_t>> by_e_rows(kExperts);
    std::vector<std::vector<std::int32_t>> by_e_out(kExperts);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      for (std::uint64_t s = 0; s < kUsed; ++s) {
        const std::uint64_t e = (t * 3 + s) % kExperts;
        by_e_rows[e].push_back(static_cast<std::int32_t>(t));
        by_e_out[e].push_back(static_cast<std::int32_t>((t * kUsed) + s));
      }
    }
    std::vector<std::int32_t> offsets(kExperts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    std::vector<std::int32_t> pair_out;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      offsets[e + 1] = offsets[e] + static_cast<std::int32_t>(by_e_rows[e].size());
      pair_rows.insert(pair_rows.end(), by_e_rows[e].begin(), by_e_rows[e].end());
      pair_out.insert(pair_out.end(), by_e_out[e].begin(), by_e_out[e].end());
    }
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer d_out(pair_out);

    const std::uint64_t pairs = pair_rows.size();
    const Buffer y_gate(pairs * kOut * sizeof(float));
    const Buffer y_up(pairs * kOut * sizeof(float));
    const Buffer y_glu(pairs * kOut * sizeof(float));

    decode::GroupedProduct base{};
    base.format = gate_w[0]->weight().format;
    base.experts = d_gate.as<decode::Operand>();
    base.experts_count = kExperts;
    base.first = 0;
    base.outputs = kOut;
    base.offsets = d_offsets.as<std::int32_t>();
    base.pair_rows = d_rows.as<std::int32_t>();
    base.pair_out = d_out.as<std::int32_t>();
    base.pairs = pairs;
    base.x = x.device->as<float>();
    base.x_rows = tokens;
    base.x_stride = x.stride;
    base.y = y_gate.as<float>();
    base.y_rows = pairs;
    base.y_stride = kOut;
    base.rows_hint = tokens;
    base.force_vector = vec_mode;
    base.tile_form = vec_mode ? 0U : 2U;

    ASSERT_TRUE(decode::RunGrouped(base, nullptr).has_value());
    auto up_p = base;
    up_p.experts = d_up.as<decode::Operand>();
    up_p.y = y_up.as<float>();
    ASSERT_TRUE(decode::RunGrouped(up_p, nullptr).has_value());

    auto glu_p = base;
    glu_p.y = y_glu.as<float>();
    glu_p.up_experts = d_up.as<decode::Operand>();
    glu_p.up_format = up_w[0]->weight().format;
    glu_p.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGluSoftcap);
    glu_p.limit = kGateCap;
    glu_p.up_limit = kUpCap;
    const auto r_glu = decode::RunGroupedGlu(glu_p, nullptr);
    ASSERT_TRUE(r_glu.has_value()) << r_glu.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gv = y_gate.Get<float>();
    const auto uv = y_up.Get<float>();
    const auto got = y_glu.Get<float>();
    ASSERT_EQ(got.size(), gv.size());
    const float inv_g = 1.0f / kGateCap;
    const float inv_u = 1.0f / kUpCap;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const float sig = 1.0f / (1.0f + std::exp(-gv[i]));
      const float gc = kGateCap * std::tanh(gv[i] * inv_g);
      const float uc = kUpCap * std::tanh(uv[i] * inv_u);
      const float want = (gc * sig) * uc;
      EXPECT_NEAR(got[i], want, (1e-5f * std::abs(want)) + 1e-6f)
          << "tokens=" << tokens << " i=" << i;
    }

    // Invalid softcap limits are refused.
    auto bad = glu_p;
    bad.up_limit = 0.0f;
    EXPECT_FALSE(decode::RunGroupedGlu(bad, nullptr).has_value());
  }
}

TEST_F(DecodeGpuTest, AffinePipeGroup32SbVec8BitExact) {
  if (arch_ < 80) GTEST_SKIP() << "AffineDensePipe / AffineGroupedPipe require sm_80+";
  // Exercises sb_vec8 for group == 32U (steps = 4, 8, 10 -> full 4-step vec8
  // plus 2-step scalar tail) in both AffineDensePipeKernel and AffineGroupedPipeKernel.
  for (const std::uint64_t kK : {std::uint64_t{256}, std::uint64_t{512}, std::uint64_t{640}}) {
    constexpr std::uint64_t kNTotal = 149;
    constexpr std::uint64_t kFirstRow = 7;
    constexpr std::uint64_t kOut = 135;
    constexpr std::uint64_t kDenseRows = 73;
    SCOPED_TRACE(std::format("dense_g32 k={}", kK));
    const auto w = Upload(
        MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 128, 128, false, 32));
    const Inputs x = MakeInputs(kDenseRows, kK, rng_);
    const Buffer y_ref(kDenseRows * kOut * sizeof(float));
    const Buffer y_pipe(kDenseRows * kOut * sizeof(float));
    ASSERT_TRUE(decode::RunMatrix({.weight = w->weight(),
                                   .first = kFirstRow,
                                   .outputs = kOut,
                                   .x = x.device->as<float>(),
                                   .rows = kDenseRows,
                                   .x_stride = x.stride,
                                   .y = y_ref.as<float>(),
                                   .y_stride = kOut},
                                  decode::MatrixPath::kMma, nullptr)
                    .has_value());
    const auto op = decode::OperandOf(w->weight());
    ASSERT_TRUE(op.has_value()) << op.error();
    decode::Args a;
    a.w = *op;
    a.first = static_cast<std::uint32_t>(kFirstRow);
    a.outputs = static_cast<std::uint32_t>(kOut);
    a.rows = static_cast<std::uint32_t>(kDenseRows);
    a.x = x.device->as<float>();
    a.x_stride = x.stride;
    a.y = y_pipe.as<float>();
    a.y_stride = kOut;
    ASSERT_TRUE(decode::LaunchAffineDensePipe(a, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto ref = y_ref.Get<float>();
    const auto got = y_pipe.Get<float>();
    ASSERT_EQ(got.size(), ref.size());
    EXPECT_EQ(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)), 0);

    // AffineGroupedPipeKernel with group == 32U (plain + GLU) vs RunMatrix reference.
    constexpr std::uint32_t kExperts = 3;
    constexpr std::uint64_t kTokens = 80;
    std::vector<std::unique_ptr<DeviceWeight>> ew;
    std::vector<std::unique_ptr<DeviceWeight>> ew2;
    std::vector<decode::Operand> ops;
    std::vector<decode::Operand> ops2;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      ew.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 128,
                                     128, false, 32)));
      ew2.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kNTotal, 1, rng_, false, 2, 128,
                                      128, false, 32)));
      auto op1 = decode::OperandOf(ew.back()->weight());
      auto op2 = decode::OperandOf(ew2.back()->weight());
      ASSERT_TRUE(op1.has_value() && op2.has_value());
      ops.push_back(*op1);
      ops2.push_back(*op2);
    }
    const Buffer d_ops(ops);
    const Buffer d_ops2(ops2);
    const Inputs gx = MakeInputs(kTokens, kK, rng_);
    std::vector<std::int32_t> offsets(kExperts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_rows.size());
      for (std::uint64_t t = e; t < kTokens; t += kExperts) {
        pair_rows.push_back(static_cast<std::int32_t>(t));
      }
    }
    offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
    const std::uint64_t pairs = pair_rows.size();
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer gy_pipe(pairs * kOut * sizeof(float));
    const Buffer gy_glu(pairs * kOut * sizeof(float));

    decode::GroupedProduct gp{};
    gp.format = ew[0]->weight().format;
    gp.experts = d_ops.as<decode::Operand>();
    gp.experts_count = kExperts;
    gp.first = kFirstRow;
    gp.outputs = kOut;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = gx.device->as<float>();
    gp.x_rows = kTokens;
    gp.x_stride = gx.stride;
    gp.y = gy_pipe.as<float>();
    gp.y_rows = pairs;
    gp.y_stride = kOut;
    gp.rows_hint = kTokens;
    gp.tile_form = 2U;  // force AffineGroupedPipeKernel
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    auto ggp = gp;
    ggp.y = gy_glu.as<float>();
    ggp.up_experts = d_ops2.as<decode::Operand>();
    ggp.up_format = ew2[0]->weight().format;
    ggp.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
    ASSERT_TRUE(decode::RunGroupedGlu(ggp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_g = gy_pipe.Get<float>();
    const auto got_glu = gy_glu.Get<float>();
    // Compare each expert's slice bit-for-bit against RunMatrix (same BF16 MMA math).
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      const Buffer y_e_ref(kTokens * kOut * sizeof(float));
      const Buffer y_e2_ref(kTokens * kOut * sizeof(float));
      ASSERT_TRUE(decode::RunMatrix({.weight = ew[e]->weight(),
                                     .first = kFirstRow,
                                     .outputs = kOut,
                                     .x = gx.device->as<float>(),
                                     .rows = kTokens,
                                     .x_stride = gx.stride,
                                     .y = y_e_ref.as<float>(),
                                     .y_stride = kOut},
                                    decode::MatrixPath::kMma, nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunMatrix({.weight = ew2[e]->weight(),
                                     .first = kFirstRow,
                                     .outputs = kOut,
                                     .x = gx.device->as<float>(),
                                     .rows = kTokens,
                                     .x_stride = gx.stride,
                                     .y = y_e2_ref.as<float>(),
                                     .y_stride = kOut},
                                    decode::MatrixPath::kMma, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto er = y_e_ref.Get<float>();
      const auto er2 = y_e2_ref.Get<float>();
      for (std::int32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
        const std::size_t row = static_cast<std::size_t>(pair_rows[static_cast<std::size_t>(p)]);
        const float* want_row = er.data() + (row * kOut);
        const float* got_row = got_g.data() + (static_cast<std::size_t>(p) * kOut);
        EXPECT_EQ(std::memcmp(got_row, want_row, kOut * sizeof(float)), 0)
            << "k=" << kK << " e=" << e << " p=" << p;
        const float* want_u = er2.data() + (row * kOut);
        const float* got_glu_row = got_glu.data() + (static_cast<std::size_t>(p) * kOut);
        for (std::uint64_t j = 0; j < kOut; ++j) {
          const double g = want_row[j];
          const double u = want_u[j];
          const double want = (g / (1.0 + std::exp(-g))) * u;
          EXPECT_NEAR(got_glu_row[j], want, (1e-5 * std::abs(want)) + 1e-6)
              << "glu k=" << kK << " e=" << e << " p=" << p << " j=" << j;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetM1Group32And64MatchesFp64) {
  // Track 2BT: verifies AffineBf16OffsetM1Kernel (kOuts=2 and kOuts=4 for GLU,
  // SMEM-staged x, LOP3 nibble unpack, 2-stage register prefetch) and
  // AffineBf16OffsetM1MultiKernel for both group=32 and group=64 vs FP64 reference.
  struct Case {
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n_total;
    std::uint64_t first;
    std::uint64_t out;
  };
  const Case cases[] = {
      {.group = 32, .k = 64, .n_total = 19, .first = 2, .out = 17},
      {.group = 32, .k = 192, .n_total = 49, .first = 1, .out = 48},
      {.group = 32, .k = 1024, .n_total = 2064, .first = 7, .out = 2048},
      {.group = 32, .k = 2048, .n_total = 2055, .first = 3, .out = 2051},
      {.group = 32, .k = 1024, .n_total = 4105, .first = 3, .out = 4100},
      {.group = 64, .k = 64, .n_total = 19, .first = 2, .out = 17},
      {.group = 64, .k = 192, .n_total = 49, .first = 1, .out = 48},
      {.group = 64, .k = 1024, .n_total = 4105, .first = 5, .out = 4100},
      {.group = 64, .k = 2048, .n_total = 2064, .first = 8, .out = 2048},
      {.group = 64, .k = 5120, .n_total = 137, .first = 3, .out = 131},
      {.group = 64, .k = 17408, .n_total = 73, .first = 3, .out = 67},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(std::format("group={} k={} out={}", c.group, c.k, c.out));
    const auto wg = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n_total, 1, rng_, false, 2,
                                      128, 128, false, c.group));
    const auto wu = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n_total, 1, rng_, false, 2,
                                      128, 128, false, c.group));
    const Inputs x = MakeInputs(1, c.k, rng_);
    const Inputs res = MakeInputs(1, c.out, rng_);
    const Buffer y_plain(c.out * sizeof(float));
    const Buffer y_res(c.out * sizeof(float));
    const Buffer y_res_inplace(c.out * sizeof(float));
    ASSERT_EQ(cudaMemcpy(y_res_inplace.as<float>(), res.device->as<float>(), c.out * sizeof(float),
                         cudaMemcpyDeviceToDevice),
              cudaSuccess);
    const Buffer y_glu(c.out * sizeof(float));
    const Buffer y_m0(c.out * sizeof(float));
    const Buffer y_m1(c.out * sizeof(float));

    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = c.first,
                                   .outputs = c.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_plain.as<float>(),
                                   .y_stride = c.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = c.first,
                                   .outputs = c.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_res.as<float>(),
                                   .y_stride = c.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .c = res.device->as<float>(),
                                   .c_stride = c.out,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                   .first = c.first,
                                   .outputs = c.out,
                                   .x = x.device->as<float>(),
                                   .rows = 1,
                                   .x_stride = x.stride,
                                   .y = y_res_inplace.as<float>(),
                                   .y_stride = c.out,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .c = y_res_inplace.as<float>(),
                                   .c_stride = c.out,
                                   .bf16_input_truncation = true},
                                  nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                      .gate_first = c.first,
                                      .up = wu->weight(),
                                      .up_first = c.first,
                                      .outputs = c.out,
                                      .glu = {.kind = ir::GluKind::kSwiGlu},
                                      .x = x.device->as<float>(),
                                      .rows = 1,
                                      .x_stride = x.stride,
                                      .y = y_glu.as<float>(),
                                      .y_stride = c.out,
                                      .vector_path = decode::VectorPath::kAutoRows,
                                      .bf16_input_truncation = true},
                                     nullptr)
                    .has_value());
    decode::MultiProduct mp{};
    mp.num_projs = 2;
    mp.weights[0] = wg->weight();
    mp.weights[1] = wu->weight();
    mp.first[0] = c.first;
    mp.first[1] = c.first;
    mp.outputs[0] = c.out;
    mp.outputs[1] = c.out;
    mp.x = x.device->as<float>();
    mp.rows = 1;
    mp.x_stride = x.stride;
    mp.y[0] = y_m0.as<float>();
    mp.y[1] = y_m1.as<float>();
    mp.y_stride[0] = c.out;
    mp.y_stride[1] = c.out;
    mp.bf16_input_truncation = true;
    ASSERT_TRUE(decode::RunVectorMulti(mp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gp = y_plain.Get<float>();
    const auto gr = y_res.Get<float>();
    const auto gri = y_res_inplace.Get<float>();
    const auto gg = y_glu.Get<float>();
    const auto gm0 = y_m0.Get<float>();
    const auto gm1 = y_m1.Get<float>();
    // Multi must match plain bit-for-bit; in-place y==c must match out-of-place residual.
    EXPECT_EQ(std::memcmp(gp.data(), gm0.data(), c.out * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(gr.data(), gri.data(), c.out * sizeof(float)), 0);

    const double tol = Tolerance(DecoderId::kAffineSplit, false, c.k);
    for (std::uint64_t j = 0; j < c.out; ++j) {
      const Dot dg = DotOf(wg->row(0, c.first + j), x.row(0), c.k);
      const Dot du = DotOf(wu->row(0, c.first + j), x.row(0), c.k);
      EXPECT_LE(std::abs(static_cast<double>(gp[j]) - dg.sum), Bound(dg, tol)) << "j=" << j;
      EXPECT_LE(std::abs(static_cast<double>(gm1[j]) - du.sum), Bound(du, tol)) << "j=" << j;
      const double want_res = dg.sum + static_cast<double>(res.row(0)[j]);
      EXPECT_LE(std::abs(static_cast<double>(gr[j]) - want_res),
                Bound(dg, tol) + (1e-6 * std::abs(want_res)) + 1e-6)
          << "res j=" << j;
      const double want_glu = GluOf(ir::GluKind::kSwiGlu, dg.sum, du.sum, 0.0);
      const double glu_bound = ((std::abs(du.sum) + 1.0) * Bound(dg, tol)) +
                               ((std::abs(dg.sum) + 1.0) * Bound(du, tol)) +
                               (1e-5 * std::abs(want_glu)) + 1e-6;
      EXPECT_LE(std::abs(static_cast<double>(gg[j]) - want_glu), glu_bound) << "glu j=" << j;
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedVectorMultiTokenMatchesFp64) {
  // Track 2BT: verifies AffineGroupedVectorKernel<kGlu, kSub16, kMaxCols>
  // (kMaxCols = 1, 2, 4; kSub16 = true at K=512, false at K=1024; group=32 and 64;
  // PDL + LOP3 unpack + 1-iter prefetch) vs FP64 reference.
  constexpr std::uint32_t kExperts = 4;
  constexpr std::uint64_t kOut = 67;  // odd output count to cover tail lane
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    for (const std::uint64_t kK :
         {std::uint64_t{320}, std::uint64_t{512}, std::uint64_t{768}, std::uint64_t{1024}}) {
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
        SCOPED_TRACE(std::format("group={} k={} rows={}", group, kK, rows));
        std::vector<std::unique_ptr<DeviceWeight>> gate_w;
        std::vector<std::unique_ptr<DeviceWeight>> up_w;
        std::vector<decode::Operand> gate_ops;
        std::vector<decode::Operand> up_ops;
        for (std::uint32_t e = 0; e < kExperts; ++e) {
          gate_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 4, 1, rng_, false,
                                             2, 128, 128, false, group)));
          up_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 4, 1, rng_, false, 2,
                                           128, 128, false, group)));
          auto gop = decode::OperandOf(gate_w.back()->weight());
          auto uop = decode::OperandOf(up_w.back()->weight());
          ASSERT_TRUE(gop.has_value() && uop.has_value());
          gate_ops.push_back(*gop);
          up_ops.push_back(*uop);
        }
        const Buffer d_gate(gate_ops);
        const Buffer d_up(up_ops);
        const Inputs x = MakeInputs(rows, kK, rng_);

        // Construct varied pair counts per expert:
        // e=0: all `rows` tokens (plus repeat to test >kMaxCols loop when rows==4 -> 5 pairs)
        // e=1: 0 pairs (empty expert)
        // e=2: min(rows, 2) pairs
        // e=3: 1 pair
        std::vector<std::int32_t> offsets(kExperts + 1, 0);
        std::vector<std::int32_t> pair_rows;
        std::vector<std::int32_t> pair_out;
        std::vector<std::uint32_t> pair_expert;
        auto push_pair = [&](std::uint32_t e, std::uint64_t r) {
          pair_rows.push_back(static_cast<std::int32_t>(r));
          pair_out.push_back(static_cast<std::int32_t>(pair_rows.size() - 1));
          pair_expert.push_back(e);
        };
        offsets[0] = 0;
        for (std::uint64_t r = 0; r < rows; ++r) push_pair(0, r);
        if (rows == 4) push_pair(0, 1);  // 5 pairs -> tests 4 + 1 multi-batch loop
        offsets[1] = static_cast<std::int32_t>(pair_rows.size());
        // e=1 empty
        offsets[2] = static_cast<std::int32_t>(pair_rows.size());
        for (std::uint64_t r = 0; r < std::min<std::uint64_t>(rows, 2); ++r) push_pair(2, r);
        offsets[3] = static_cast<std::int32_t>(pair_rows.size());
        push_pair(3, rows - 1);
        offsets[4] = static_cast<std::int32_t>(pair_rows.size());

        const std::uint64_t pairs = pair_rows.size();
        const Buffer d_offsets(offsets);
        const Buffer d_rows(pair_rows);
        const Buffer d_out(pair_out);
        const Buffer y_plain(pairs * kOut * sizeof(float));
        const Buffer y_glu(pairs * kOut * sizeof(float));

        decode::Args a{};
        a.w = gate_ops[0];
        a.w2 = up_ops[0];
        a.experts = d_gate.as<decode::Operand>();
        a.experts2 = d_up.as<decode::Operand>();
        a.experts_count = kExperts;
        a.first = 2;
        a.first2 = 2;
        a.outputs = kOut;
        a.rows = static_cast<std::uint32_t>(rows);
        a.offsets = d_offsets.as<std::int32_t>();
        a.pair_rows = d_rows.as<std::int32_t>();
        a.pair_out = d_out.as<std::int32_t>();
        a.pairs = static_cast<std::uint32_t>(pairs);
        a.x = x.device->as<float>();
        a.x_rows = static_cast<std::uint32_t>(rows);
        a.x_stride = x.stride;
        a.y = y_plain.as<float>();
        a.y_rows = static_cast<std::uint32_t>(pairs);
        a.y_stride = kOut;
        ASSERT_TRUE(decode::LaunchAffineGroupedVector(a, false, nullptr).has_value());

        a.y = y_glu.as<float>();
        a.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
        ASSERT_TRUE(decode::LaunchAffineGroupedVector(a, true, nullptr).has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_p = y_plain.Get<float>();
        const auto got_g = y_glu.Get<float>();
        const double tol = Tolerance(DecoderId::kAffineSplit, false, kK);
        for (std::size_t p = 0; p < pairs; ++p) {
          const std::uint32_t e = pair_expert[p];
          const std::uint64_t r = static_cast<std::uint64_t>(pair_rows[p]);
          for (std::uint64_t j = 0; j < kOut; ++j) {
            const Dot dg = DotOf(gate_w[e]->row(0, 2 + j), x.row(r), kK);
            const Dot du = DotOf(up_w[e]->row(0, 2 + j), x.row(r), kK);
            EXPECT_LE(std::abs(static_cast<double>(got_p[(p * kOut) + j]) - dg.sum), Bound(dg, tol))
                << "p=" << p << " j=" << j;
            const double want_glu = GluOf(ir::GluKind::kSwiGlu, dg.sum, du.sum, 0.0);
            const double glu_bound = ((std::abs(du.sum) + 1.0) * Bound(dg, tol)) +
                                     ((std::abs(dg.sum) + 1.0) * Bound(du, tol)) +
                                     (1e-5 * std::abs(want_glu)) + 1e-6;
            EXPECT_LE(std::abs(static_cast<double>(got_g[(p * kOut) + j]) - want_glu), glu_bound)
                << "glu p=" << p << " j=" << j;
          }
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedPipePreConvertMatchesF32BitExact) {
  // Track 2CE: verifies RunGrouped and RunGroupedGlu pre-convert F32 inputs to
  // BF16 in transient scratch before AffineGroupedPipeKernel<..., kBf16In=true>,
  // matching the inline F32->BF16 path bit-for-bit (memcmp == 0).
  constexpr std::uint32_t kExperts = 3;
  constexpr std::uint64_t kK = 512;
  constexpr std::uint64_t kOut = 128;
  constexpr std::uint64_t kTokens = 32;
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    SCOPED_TRACE(std::format("group={}", group));
    std::vector<std::unique_ptr<DeviceWeight>> gate_w;
    std::vector<std::unique_ptr<DeviceWeight>> up_w;
    std::vector<decode::Operand> gate_ops;
    std::vector<decode::Operand> up_ops;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      gate_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut, 1, rng_, false, 2, 128,
                                         128, false, group)));
      up_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut, 1, rng_, false, 2, 128,
                                       128, false, group)));
      auto gop = decode::OperandOf(gate_w.back()->weight());
      auto uop = decode::OperandOf(up_w.back()->weight());
      ASSERT_TRUE(gop.has_value() && uop.has_value());
      gate_ops.push_back(*gop);
      up_ops.push_back(*uop);
    }
    const Buffer d_gate(gate_ops);
    const Buffer d_up(up_ops);
    const Inputs x = MakeInputs(kTokens, kK, rng_);

    std::vector<std::int32_t> offsets(kExperts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    std::vector<std::int32_t> pair_out;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_rows.size());
      for (std::uint64_t t = 0; t < kTokens; ++t) {
        if ((t + e) % kExperts == 0 || e == 0) {
          pair_rows.push_back(static_cast<std::int32_t>(t));
          pair_out.push_back(static_cast<std::int32_t>(pair_rows.size() - 1));
        }
      }
    }
    offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
    const std::uint64_t pairs = pair_rows.size();
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer d_out(pair_out);
    const Buffer y_f32(pairs * kOut * sizeof(float));
    const Buffer y_pre(pairs * kOut * sizeof(float));
    const Buffer y_glu_f32(pairs * kOut * sizeof(float));
    const Buffer y_glu_pre(pairs * kOut * sizeof(float));
    const std::uint64_t scratch_bytes = kTokens * kK * sizeof(std::uint16_t);
    const Buffer scratch(scratch_bytes);

    decode::GroupedProduct gp{};
    gp.format = gate_w[0]->weight().format;
    gp.experts = d_gate.as<decode::Operand>();
    gp.experts_count = kExperts;
    gp.outputs = kOut;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pair_out = d_out.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = x.device->as<float>();
    gp.x_rows = kTokens;
    gp.x_stride = x.stride;
    gp.y = y_f32.as<float>();
    gp.y_rows = pairs;
    gp.y_stride = kOut;
    gp.rows_hint = kTokens;
    gp.tile_form = 2;  // force AffineGroupedPipeKernel on non-sm_121 too
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    gp.y = y_pre.as<float>();
    gp.scratch = scratch.as<void>();
    gp.scratch_bytes = scratch_bytes;
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    gp.up_experts = d_up.as<decode::Operand>();
    gp.up_format = up_w[0]->weight().format;
    gp.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
    gp.y = y_glu_f32.as<float>();
    gp.scratch = nullptr;
    gp.scratch_bytes = 0;
    ASSERT_TRUE(decode::RunGroupedGlu(gp, nullptr).has_value());

    gp.y = y_glu_pre.as<float>();
    gp.scratch = scratch.as<void>();
    gp.scratch_bytes = scratch_bytes;
    ASSERT_TRUE(decode::RunGroupedGlu(gp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto g_f32 = y_f32.Get<float>();
    const auto g_pre = y_pre.Get<float>();
    const auto glu_f32 = y_glu_f32.Get<float>();
    const auto glu_pre = y_glu_pre.Get<float>();
    EXPECT_EQ(std::memcmp(g_f32.data(), g_pre.data(), pairs * kOut * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(glu_f32.data(), glu_pre.data(), pairs * kOut * sizeof(float)), 0);
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetM2Vec256MatchesFp64) {
  // W7B Fix 2A: verifies single-launch AffineBf16OffsetM2Vec256Kernel (M=2 < 2 MiB,
  // plain, residual, and GLU, group=32 & 64) alongside M=1,3,4 dispatch.
  auto to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };
  auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    for (const std::uint64_t kK : {std::uint64_t{256}, std::uint64_t{2560}}) {
      constexpr std::uint64_t kOut = 131;  // small N (< 2 MiB) so M=2 dispatches to M2Vec256
      const auto wg = Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 5, 1, rng_, false, 2,
                                        128, 128, false, group));
      const auto wu = Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 5, 1, rng_, false, 2,
                                        128, 128, false, group));
      for (const std::uint64_t rows :
           {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3}, std::uint64_t{4}}) {
        SCOPED_TRACE(std::format("group={} k={} rows={}", group, kK, rows));
        const Inputs x = MakeInputs(rows, kK, rng_);
        const Inputs res = MakeInputs(rows, kOut, rng_);
        std::vector<float> x_bf16_f32(rows * kK);
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t j = 0; j < kK; ++j) {
            x_bf16_f32[(r * kK) + j] = from_bf16(to_bf16(x.row(r)[j]));
          }
        }
        const std::uint64_t scratch_bytes = decode::AffinePreparedBytes(kK, rows, 1);
        const Buffer scratch(scratch_bytes);
        const Buffer y_f32(rows * kOut * sizeof(float));
        const Buffer y_res(rows * kOut * sizeof(float));
        const Buffer y_glu(rows * kOut * sizeof(float));

        ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                       .first = 3,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_f32.as<float>(),
                                       .y_stride = kOut,
                                       .scratch = scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes,
                                       .vector_path = decode::VectorPath::kAutoRows,
                                       .bf16_input_truncation = true},
                                      nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVector({.weight = wg->weight(),
                                       .first = 3,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_res.as<float>(),
                                       .y_stride = kOut,
                                       .scratch = scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes,
                                       .vector_path = decode::VectorPath::kAutoRows,
                                       .c = res.device->as<float>(),
                                       .c_stride = res.stride,
                                       .bf16_input_truncation = true},
                                      nullptr)
                        .has_value());
        ASSERT_TRUE(decode::RunVectorGlu({.gate = wg->weight(),
                                          .gate_first = 3,
                                          .up = wu->weight(),
                                          .up_first = 3,
                                          .outputs = kOut,
                                          .glu = {.kind = ir::GluKind::kSwiGlu},
                                          .x = x.device->as<float>(),
                                          .rows = rows,
                                          .x_stride = x.stride,
                                          .y = y_glu.as<float>(),
                                          .y_stride = kOut,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = scratch_bytes,
                                          .vector_path = decode::VectorPath::kAutoRows,
                                          .bf16_input_truncation = true},
                                         nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto gf = y_f32.Get<float>();
        const auto gr = y_res.Get<float>();
        const auto gg = y_glu.Get<float>();
        const double tol = 1e-2;
        for (std::uint64_t r = 0; r < rows; ++r) {
          const float* xr = x_bf16_f32.data() + (r * kK);
          for (std::uint64_t j = 0; j < kOut; ++j) {
            const std::size_t idx = (r * kOut) + j;
            const Dot dg = DotOf(wg->row(0, 3 + j), xr, kK);
            const Dot du = DotOf(wu->row(0, 3 + j), xr, kK);
            EXPECT_LE(std::abs(static_cast<double>(gf[idx]) - dg.sum), Bound(dg, tol))
                << "f32 r=" << r << " j=" << j;
            const double want_res = dg.sum + static_cast<double>(res.row(r)[j]);
            EXPECT_LE(std::abs(static_cast<double>(gr[idx]) - want_res),
                      Bound(dg, tol) + (1e-5 * std::abs(want_res)) + 1e-5)
                << "res r=" << r << " j=" << j;
            const double want_glu = GluOf(ir::GluKind::kSwiGlu, dg.sum, du.sum, 0.0);
            const double glu_bound = ((std::abs(du.sum) + 1.0) * Bound(dg, tol)) +
                                     ((std::abs(dg.sum) + 1.0) * Bound(du, tol)) +
                                     (1e-4 * std::abs(want_glu)) + 1e-5;
            EXPECT_LE(std::abs(static_cast<double>(gg[idx]) - want_glu), glu_bound)
                << "glu r=" << r << " j=" << j;
          }
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineClusterMultiGroup32K2560MatchesSeparate) {
  // W7B Fix 2B: exercises AffineClusterMultiKernel<__nv_bfloat16, 4, true> at K=2560
  // (chunks=20 >= 16U cluster split-K) with pair16 vectorized scale/bias loads (kP=4).
  if (arch_ < 90) GTEST_SKIP() << "AffineClusterMultiKernel requires sm_90+";
  constexpr std::uint64_t kK = 2560;
  constexpr std::uint32_t kNumProjs = 4;
  constexpr std::uint64_t kOuts[kNumProjs] = {2048, 256, 128, 128};
  std::vector<std::unique_ptr<DeviceWeight>> weights;
  for (std::uint32_t i = 0; i < kNumProjs; ++i) {
    weights.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOuts[i] + 4, 1, rng_, false,
                                        2, 128, 128, false, 32)));
  }
  for (const std::uint64_t rows : {std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{6}}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    const Inputs x = MakeInputs(rows, kK, rng_);
    const std::uint64_t scratch_bytes = decode::AffinePreparedBytes(kK, rows, 1);
    const Buffer scratch(scratch_bytes);
    std::vector<std::unique_ptr<Buffer>> y_multi;
    std::vector<std::unique_ptr<Buffer>> y_ref;
    decode::MultiProduct mp{};
    mp.num_projs = kNumProjs;
    mp.x = x.device->as<float>();
    mp.rows = rows;
    mp.x_stride = x.stride;
    mp.scratch = scratch.as<void>();
    mp.scratch_bytes = scratch_bytes;
    mp.bf16_input_truncation = true;
    for (std::uint32_t i = 0; i < kNumProjs; ++i) {
      y_multi.push_back(std::make_unique<Buffer>(rows * kOuts[i] * sizeof(float)));
      y_ref.push_back(std::make_unique<Buffer>(rows * kOuts[i] * sizeof(float)));
      mp.weights[i] = weights[i]->weight();
      mp.first[i] = 2;
      mp.outputs[i] = kOuts[i];
      mp.y[i] = y_multi[i]->as<float>();
      mp.y_stride[i] = kOuts[i];
      ASSERT_TRUE(decode::RunVector({.weight = weights[i]->weight(),
                                     .first = 2,
                                     .outputs = kOuts[i],
                                     .x = x.device->as<float>(),
                                     .rows = rows,
                                     .x_stride = x.stride,
                                     .y = y_ref[i]->as<float>(),
                                     .y_stride = kOuts[i],
                                     .scratch = scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .vector_path = (rows <= 4 ? decode::VectorPath::kAutoRows
                                                               : decode::VectorPath::kTiles),
                                     .bf16_input_truncation = true},
                                    nullptr)
                      .has_value());
    }
    ASSERT_TRUE(decode::RunVectorMulti(mp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (std::uint32_t i = 0; i < kNumProjs; ++i) {
      const auto gm = y_multi[i]->Get<float>();
      const auto gr = y_ref[i]->Get<float>();
      for (std::size_t idx = 0; idx < gm.size(); ++idx) {
        EXPECT_NEAR(gm[idx], gr[idx], 1e-3f + (1e-3f * std::abs(gr[idx])))
            << "proj=" << i << " idx=" << idx;
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineVectorMultiSubsetGroupingMatchesSeparate) {
  // W8: verifies LaunchAffineVectorMulti partitions mixed (group=64 + group=32)
  // sibling projections into matching subsets instead of falling back to all
  // separate launches, and matches separate RunVector products across M=1,2,4.
  constexpr std::uint64_t kK = 1024;
  constexpr std::uint32_t kNumProjs = 4;
  constexpr std::uint64_t kOuts[kNumProjs] = {512, 256, 384, 128};
  constexpr std::uint16_t kGroups[kNumProjs] = {64, 32, 64, 32};
  std::vector<std::unique_ptr<DeviceWeight>> weights;
  for (std::uint32_t i = 0; i < kNumProjs; ++i) {
    weights.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOuts[i] + 4, 1, rng_, false,
                                        2, 128, 128, false, kGroups[i])));
  }
  for (const std::uint32_t num_projs : {std::uint32_t{3}, std::uint32_t{4}}) {
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
      SCOPED_TRACE(std::format("num_projs={} rows={}", num_projs, rows));
      const Inputs x = MakeInputs(rows, kK, rng_);
      const std::uint64_t scratch_bytes = decode::AffinePreparedBytes(kK, rows, 1);
      const Buffer scratch(scratch_bytes);
      std::vector<std::unique_ptr<Buffer>> y_multi;
      std::vector<std::unique_ptr<Buffer>> y_ref;
      decode::MultiProduct mp{};
      mp.num_projs = num_projs;
      mp.x = x.device->as<float>();
      mp.rows = rows;
      mp.x_stride = x.stride;
      mp.scratch = scratch.as<void>();
      mp.scratch_bytes = scratch_bytes;
      mp.bf16_input_truncation = true;
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        y_multi.push_back(std::make_unique<Buffer>(rows * kOuts[i] * sizeof(float)));
        y_ref.push_back(std::make_unique<Buffer>(rows * kOuts[i] * sizeof(float)));
        mp.weights[i] = weights[i]->weight();
        mp.first[i] = 2;
        mp.outputs[i] = kOuts[i];
        mp.y[i] = y_multi[i]->as<float>();
        mp.y_stride[i] = kOuts[i];
        ASSERT_TRUE(decode::RunVector({.weight = weights[i]->weight(),
                                       .first = 2,
                                       .outputs = kOuts[i],
                                       .x = x.device->as<float>(),
                                       .rows = rows,
                                       .x_stride = x.stride,
                                       .y = y_ref[i]->as<float>(),
                                       .y_stride = kOuts[i],
                                       .scratch = scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes,
                                       .vector_path = decode::VectorPath::kAutoRows,
                                       .bf16_input_truncation = true},
                                      nullptr)
                        .has_value());
      }
      ASSERT_TRUE(decode::RunVectorMulti(mp, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      for (std::uint32_t i = 0; i < num_projs; ++i) {
        const auto gm = y_multi[i]->Get<float>();
        const auto gr = y_ref[i]->Get<float>();
        for (std::size_t idx = 0; idx < gm.size(); ++idx) {
          EXPECT_NEAR(gm[idx], gr[idx], 1e-3f + (1e-3f * std::abs(gr[idx])))
              << "proj=" << i << " idx=" << idx;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedVectorActiveCols1VsMultiMatchesFp64) {
  // W7B Fix 2D: exercises AffineGroupedVector256Kernel with kMaxCols=4 where some
  // experts have active_cols==1 (fast path) and others have 2, 3, 4 active cols.
  constexpr std::uint32_t kExperts = 5;
  constexpr std::uint64_t kOut = 67;
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    for (const std::uint64_t kK :
         {std::uint64_t{512}, std::uint64_t{640}, std::uint64_t{1024}, std::uint64_t{2560}}) {
      SCOPED_TRACE(std::format("group={} k={}", group, kK));
      std::vector<std::unique_ptr<DeviceWeight>> gate_w;
      std::vector<std::unique_ptr<DeviceWeight>> up_w;
      std::vector<decode::Operand> gate_ops;
      std::vector<decode::Operand> up_ops;
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        gate_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 4, 1, rng_, false, 2,
                                           128, 128, false, group)));
        up_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut + 4, 1, rng_, false, 2,
                                         128, 128, false, group)));
        auto gop = decode::OperandOf(gate_w.back()->weight());
        auto uop = decode::OperandOf(up_w.back()->weight());
        ASSERT_TRUE(gop.has_value() && uop.has_value());
        gate_ops.push_back(*gop);
        up_ops.push_back(*uop);
      }
      const Buffer d_gate(gate_ops);
      const Buffer d_up(up_ops);
      const Inputs x = MakeInputs(4, kK, rng_);
      // Expert counts: 1 (fast path), 2, 1 (fast path), 3, 4 -> forces kMaxCols=4.
      const std::uint32_t counts[kExperts] = {1, 2, 1, 3, 4};
      std::vector<std::int32_t> offsets(kExperts + 1, 0);
      std::vector<std::int32_t> pair_rows;
      std::vector<std::int32_t> pair_out;
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        offsets[e] = static_cast<std::int32_t>(pair_rows.size());
        for (std::uint32_t c = 0; c < counts[e]; ++c) {
          pair_rows.push_back(static_cast<std::int32_t>(c % 4U));
          pair_out.push_back(static_cast<std::int32_t>(pair_rows.size() - 1));
        }
      }
      offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
      const std::uint32_t pairs = static_cast<std::uint32_t>(pair_rows.size());
      const Buffer d_offsets(offsets);
      const Buffer d_rows(pair_rows);
      const Buffer d_out(pair_out);
      const Buffer y_plain(pairs * kOut * sizeof(float));
      const Buffer y_glu(pairs * kOut * sizeof(float));

      decode::Args a{};
      a.w = gate_ops[0];
      a.w2 = up_ops[0];
      a.experts = d_gate.as<decode::Operand>();
      a.experts2 = d_up.as<decode::Operand>();
      a.experts_count = kExperts;
      a.outputs = kOut;
      a.offsets = d_offsets.as<std::int32_t>();
      a.pair_rows = d_rows.as<std::int32_t>();
      a.pair_out = d_out.as<std::int32_t>();
      a.pairs = pairs;
      a.x = x.device->as<float>();
      a.x_rows = 4;
      a.x_stride = x.stride;
      a.y = y_plain.as<float>();
      a.y_rows = pairs;
      a.y_stride = kOut;
      a.rows = 4;
      ASSERT_TRUE(decode::LaunchAffineGroupedVector(a, false, nullptr).has_value());
      a.y = y_glu.as<float>();
      a.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
      ASSERT_TRUE(decode::LaunchAffineGroupedVector(a, true, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto gp = y_plain.Get<float>();
      const auto gg = y_glu.Get<float>();
      const double tol = Tolerance(DecoderId::kAffineSplit, false, kK);
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::int32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
          const float* xr =
              x.row(static_cast<std::uint64_t>(pair_rows[static_cast<std::size_t>(p)]));
          for (std::uint64_t j = 0; j < kOut; ++j) {
            const Dot dg = DotOf(gate_w[e]->row(0, j), xr, kK);
            const Dot du = DotOf(up_w[e]->row(0, j), xr, kK);
            const std::size_t idx = (static_cast<std::size_t>(p) * kOut) + j;
            EXPECT_LE(std::abs(static_cast<double>(gp[idx]) - dg.sum), Bound(dg, tol))
                << "plain e=" << e << " p=" << p << " j=" << j;
            const double want_glu = GluOf(ir::GluKind::kSwiGlu, dg.sum, du.sum, 0.0);
            const double glu_bound = ((std::abs(du.sum) + 1.0) * Bound(dg, tol)) +
                                     ((std::abs(dg.sum) + 1.0) * Bound(du, tol)) +
                                     (1e-5 * std::abs(want_glu)) + 1e-6;
            EXPECT_LE(std::abs(static_cast<double>(gg[idx]) - want_glu), glu_bound)
                << "glu e=" << e << " p=" << p << " j=" << j;
          }
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedPipePartialMtTilesMatchReference) {
  // W7B Fix 1D: verifies AffineGroupedPipeKernel active_mt gating for every
  // partial M-tile count (< 128) across BM=64 and BM=128, group=32 and 64.
  if (arch_ < 80) GTEST_SKIP() << "AffineGroupedPipeKernel requires sm_80+";
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kOut = 128;
  // Pair counts exercising active_mt = 0, 1, 2, 3, 4 on both wm=0 and wm=1.
  constexpr std::uint32_t kCounts[] = {1, 10, 16, 17, 32, 33, 40, 64, 65, 80, 100};
  constexpr std::uint32_t kExperts = static_cast<std::uint32_t>(std::size(kCounts));
  constexpr std::uint64_t kTokens = 100;
  for (const std::uint16_t group : {std::uint16_t{32}, std::uint16_t{64}}) {
    SCOPED_TRACE(std::format("group={}", group));
    std::vector<std::unique_ptr<DeviceWeight>> gate_w;
    std::vector<std::unique_ptr<DeviceWeight>> up_w;
    std::vector<decode::Operand> gate_ops;
    std::vector<decode::Operand> up_ops;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      gate_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut, 1, rng_, false, 2, 128,
                                         128, false, group)));
      up_w.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kK, kOut, 1, rng_, false, 2, 128,
                                       128, false, group)));
      auto gop = decode::OperandOf(gate_w.back()->weight());
      auto uop = decode::OperandOf(up_w.back()->weight());
      ASSERT_TRUE(gop.has_value() && uop.has_value());
      gate_ops.push_back(*gop);
      up_ops.push_back(*uop);
    }
    const Buffer d_gate(gate_ops);
    const Buffer d_up(up_ops);
    const Inputs x = MakeInputs(kTokens, kK, rng_);
    std::vector<std::int32_t> offsets(kExperts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    std::vector<std::int32_t> pair_out;
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_rows.size());
      for (std::uint32_t c = 0; c < kCounts[e]; ++c) {
        pair_rows.push_back(static_cast<std::int32_t>(c));
        pair_out.push_back(static_cast<std::int32_t>(pair_rows.size() - 1));
      }
    }
    offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
    const std::uint64_t pairs = pair_rows.size();
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer d_out(pair_out);
    const Buffer y_ref(pairs * kOut * sizeof(float));
    const Buffer y_pipe(pairs * kOut * sizeof(float));
    const Buffer y_glu_ref(pairs * kOut * sizeof(float));
    const Buffer y_glu_pipe(pairs * kOut * sizeof(float));

    decode::GroupedProduct gp{};
    gp.format = gate_w[0]->weight().format;
    gp.experts = d_gate.as<decode::Operand>();
    gp.experts_count = kExperts;
    gp.outputs = kOut;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pair_out = d_out.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = x.device->as<float>();
    gp.x_rows = kTokens;
    gp.x_stride = x.stride;
    gp.y = y_ref.as<float>();
    gp.y_rows = pairs;
    gp.y_stride = kOut;
    gp.rows_hint = kTokens;
    gp.tile_form = 1;  // reference GroupedPipeKernel
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    gp.y = y_pipe.as<float>();
    gp.tile_form = 2;  // AffineGroupedPipeKernel (hits BM=64 and BM=128 via mean pairs)
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    gp.up_experts = d_up.as<decode::Operand>();
    gp.up_format = up_w[0]->weight().format;
    gp.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
    gp.y = y_glu_ref.as<float>();
    gp.tile_form = 1;
    ASSERT_TRUE(decode::RunGroupedGlu(gp, nullptr).has_value());

    gp.y = y_glu_pipe.as<float>();
    gp.tile_form = 2;
    ASSERT_TRUE(decode::RunGroupedGlu(gp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gr = y_ref.Get<float>();
    const auto gp_out = y_pipe.Get<float>();
    const auto ggr = y_glu_ref.Get<float>();
    const auto ggp = y_glu_pipe.Get<float>();
    EXPECT_EQ(std::memcmp(gr.data(), gp_out.data(), pairs * kOut * sizeof(float)), 0);
    EXPECT_EQ(std::memcmp(ggr.data(), ggp.data(), pairs * kOut * sizeof(float)), 0);
  }
}

// Regression test for AffineBf16IoVecKernel: odd output count under kSub16
// (sync_mask = 0xFFFF / 0xFFFF0000), both group=32/64, F32 and BF16 outputs,
// row-invariance across rows 1..4, and refusal of F32-in / BF16-out.
TEST_F(DecodeGpuTest, AffineBf16IoVecOddOutputsSub16AndRefusals) {
  constexpr std::uint64_t kOddOut = 17;
  auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t u = std::bit_cast<std::uint32_t>(v);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
  };
  auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };
  for (const std::uint16_t grp : {std::uint16_t{32}, std::uint16_t{64}}) {
    for (const std::uint64_t k : {std::uint64_t{256}, std::uint64_t{1024}}) {
      SCOPED_TRACE(std::format("group={} k={}", grp, k));
      auto w = Upload(
          MakeWeight(DecoderId::kAffineSplit, k, kOddOut, 1, rng_, false, 1, 128, 128, false, grp));
      const Inputs x = MakeInputs(4, k, rng_);
      std::vector<std::uint16_t> x_bf16(4 * k);
      std::vector<float> x_rounded(4 * k);
      for (std::uint64_t r = 0; r < 4; ++r) {
        for (std::uint64_t c = 0; c < k; ++c) {
          x_bf16[r * k + c] = to_bf16(x.row(r)[c]);
          x_rounded[r * k + c] = from_bf16(x_bf16[r * k + c]);
        }
      }
      Buffer d_x_bf16(x_bf16);
      Buffer d_y_f32(4 * kOddOut * sizeof(float));
      Buffer d_y_bf16(4 * kOddOut * sizeof(std::uint16_t));

      // Refusal: F32 input + BF16 output must be refused by RunVector.
      decode::Product bad{.weight = w->weight(),
                          .outputs = kOddOut,
                          .x = x.device->as<float>(),
                          .rows = 1,
                          .x_stride = x.stride,
                          .y = nullptr,
                          .y_stride = kOddOut,
                          .y_bf16 = d_y_bf16.as<void>()};
      EXPECT_FALSE(decode::RunVector(bad, nullptr).has_value());

      std::vector<float> row0_ref_m1;
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
        decode::Product pf{.weight = w->weight(),
                           .outputs = kOddOut,
                           .x = nullptr,
                           .rows = rows,
                           .x_stride = k,
                           .y = d_y_f32.as<float>(),
                           .y_stride = kOddOut,
                           .x_bf16 = d_x_bf16.as<void>()};
        ASSERT_TRUE(decode::RunVector(pf, nullptr).has_value());
        decode::Product pb = pf;
        pb.y = nullptr;
        pb.y_bf16 = d_y_bf16.as<void>();
        ASSERT_TRUE(decode::RunVector(pb, nullptr).has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got_f32 = d_y_f32.Get<float>();
        const auto got_bf16 = d_y_bf16.Get<std::uint16_t>();
        if (rows == 1) {
          row0_ref_m1.assign(got_f32.begin(), got_f32.begin() + kOddOut);
        } else {
          // Bit-exact row-invariance for row 0 across rows 1, 2, 4.
          EXPECT_EQ(std::memcmp(got_f32.data(), row0_ref_m1.data(), kOddOut * sizeof(float)), 0);
        }
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t j = 0; j < kOddOut; ++j) {
            const auto dot = DotOf(w->row(0, j), x_rounded.data() + (r * k), k);
            const float fval = got_f32[r * kOddOut + j];
            EXPECT_LE(std::abs(fval - dot.sum), 1e-4 * std::max(1.0, std::abs(dot.sum)))
                << r << " " << j;
            EXPECT_EQ(got_bf16[r * kOddOut + j], to_bf16(fval)) << r << " " << j;
          }
        }
      }
    }
  }
}

// Regression test for ResidentRuntime::InvalidateScratchCache(): if an
// intervening step clobbers the shared workspace after gate_up, calling
// InvalidateScratchCache() forces down to recompute its route instead of
// reading corrupted workspace buffers.
TEST_F(DecodeGpuTest, ResidentRouteScratchCacheInvalidatesOnInterveningStep) {
  namespace kg = llmp::kernels::ggml;
  constexpr std::uint64_t kW = 128, kF = 64, kE = 4, kUsed = 2, kTokens = 20;
  const auto gate =
      Upload(MakeWeight(DecoderId::kAffineSplit, kW, kF, kE, rng_, false, 1, 128, 128, false, 32));
  const auto up =
      Upload(MakeWeight(DecoderId::kAffineSplit, kW, kF, kE, rng_, false, 1, 128, 128, false, 32));
  const auto down =
      Upload(MakeWeight(DecoderId::kAffineSplit, kF, kW, kE, rng_, false, 1, 128, 128, false, 32));
  const Inputs x = MakeInputs(kTokens, kW, rng_);
  std::vector<float> xs(kTokens * kW);
  for (std::uint64_t t = 0; t < kTokens; ++t)
    std::copy_n(x.row(t), kW, xs.begin() + static_cast<std::ptrdiff_t>(t * kW));
  const Buffer d_x(xs);
  std::vector<std::int32_t> ids(kTokens * kUsed);
  for (std::uint64_t t = 0; t < kTokens; ++t)
    for (std::uint64_t s = 0; s < kUsed; ++s)
      ids[t * kUsed + s] = static_cast<std::int32_t>((t + s) % kE);
  const Buffer d_ids(ids);
  Buffer d_glu(kTokens * kUsed * kF * sizeof(float));
  Buffer d_out_clean(kTokens * kUsed * kW * sizeof(float));
  Buffer d_out_after_clobber(kTokens * kUsed * kW * sizeof(float));

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::DecodeResidentSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  const auto impls = source->Implementations();
  const auto glu_it = std::ranges::find(impls, "llmp.decode.grouped_glu.affine.split",
                                        &execution::Implementation::name);
  const auto down_it = std::ranges::find(impls, "llmp.decode.grouped.affine.split",
                                         &execution::Implementation::name);
  ASSERT_NE(glu_it, impls.end());
  ASSERT_NE(down_it, impls.end());

  auto arena = Checked(kg::TensorArena::Create(32));
  auto make_w = [&](const auto& uw, std::uint16_t role) {
    kg::SelectedOperand op{};
    op.desc.format = uw.format;
    op.desc.nb = ir::NaturalStrides(uw.format);
    op.expert_weight =
        ir::WeightRef{.stage = 0, .component = 2, .role = role, .expert_array = true};
    for (const auto& part : uw.parts) {
      const auto pitch = static_cast<std::int64_t>(part.bytes / kE);
      auto* t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_I8, pitch, kE);
      kg::TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(part.address));
      op.parts.push_back({part.role, kg::Ref(t)});
    }
    op.tensor = op.parts.front().tensor;
    return op;
  };
  const auto op_x = SelectedActivation(arena, ir::ShapeOf({kW, kTokens}), Encoding::kF32,
                                       GGML_TYPE_F32, d_x.as<void>());
  const auto op_ids = SelectedActivation(arena, ir::ShapeOf({kUsed, kTokens}), Encoding::kI32,
                                         GGML_TYPE_I32, d_ids.as<void>());
  const auto op_glu = SelectedActivation(arena, ir::ShapeOf({kF, kUsed, kTokens}), Encoding::kF32,
                                         GGML_TYPE_F32, d_glu.as<void>());
  const auto op_out1 = SelectedActivation(arena, ir::ShapeOf({kW, kUsed, kTokens}), Encoding::kF32,
                                          GGML_TYPE_F32, d_out_clean.as<void>());
  const auto op_out2 = SelectedActivation(arena, ir::ShapeOf({kW, kUsed, kTokens}), Encoding::kF32,
                                          GGML_TYPE_F32, d_out_after_clobber.as<void>());

  ir::Node glu_node;
  glu_node.key = ir::Fused(ir::FusedKind::kMatMulIdGlu);
  glu_node.nsrc = 4;
  glu_node.nout = 1;
  const ir::MoeExpertsParams glu_p{.glu = {.kind = ir::GluKind::kSwiGlu},
                                   .hidden = static_cast<std::uint32_t>(kF)};
  glu_node.params = ir::ToBytes(glu_p);
  const std::array glu_in{make_w(*gate, 8), make_w(*up, 9), op_x, op_ids};
  const std::array glu_out{op_glu};
  auto glu_call = Checked(source->Lower(*glu_it, glu_node, glu_in, glu_out));

  ir::Node down_node;
  down_node.key = ir::Primitive(ir::Op::kMatMulId);
  down_node.nsrc = 3;
  down_node.nout = 1;
  const std::array down_in{make_w(*down, 10), op_glu, op_ids};
  auto down_call1 = Checked(source->Lower(*down_it, down_node, down_in, std::array{op_out1}));
  auto down_call2 = Checked(source->Lower(*down_it, down_node, down_in, std::array{op_out2}));

  const std::uint64_t scratch = std::max(glu_call->scratch_bytes(), down_call1->scratch_bytes());
  Buffer workspace(scratch + 256);
  const std::uintptr_t base =
      (reinterpret_cast<std::uintptr_t>(workspace.as<void>()) + 255U) & ~std::uintptr_t{255U};
  const llmp::kernels::SelectedWorkspace ws{.base = base, .bytes = scratch};

  auto bound_glu = Checked(glu_call->Bind(*glu_it, *launch, ws));
  auto bound_down1 = Checked(down_call1->Bind(*down_it, *launch, ws));
  auto bound_down2 = Checked(down_call2->Bind(*down_it, *launch, ws));

  // 1) Adjacent gate_up -> down (uses cached route).
  ASSERT_TRUE(bound_glu->Run(native).has_value());
  ASSERT_TRUE(bound_down1->Run(native).has_value());
  // 2) gate_up -> intervening workspace clobber + InvalidateScratchCache -> down.
  ASSERT_TRUE(bound_glu->Run(native).has_value());
  launch->InvalidateScratchCache();
  ASSERT_EQ(cudaMemsetAsync(reinterpret_cast<void*>(base), 0xFF, scratch,
                            static_cast<cudaStream_t>(native.handle)),
            cudaSuccess);
  ASSERT_TRUE(bound_down2->Run(native).has_value());
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

  const auto y1 = d_out_clean.Get<float>();
  const auto y2 = d_out_after_clobber.Get<float>();
  EXPECT_EQ(std::memcmp(y1.data(), y2.data(), y1.size() * sizeof(float)), 0);
}

TEST_F(DecodeGpuTest, GroupedRouteFusedThirdDescriptorsMatchDescriptorsOnly) {
  constexpr std::uint32_t kExperts = 256;
  constexpr std::uint32_t kRowOutputs = 32;
  const auto make_op = [](std::uintptr_t base, std::uint32_t k, std::uint32_t rows) {
    decode::Operand op{};
    op.data = reinterpret_cast<const std::uint8_t*>(base);
    op.scales = reinterpret_cast<const std::uint8_t*>(base + 0x100000U);
    op.tensor_scale = reinterpret_cast<const float*>(base + 0x200000U);
    op.biases = reinterpret_cast<const std::uint8_t*>(base + 0x300000U);
    op.input_order = reinterpret_cast<const std::uint32_t*>(base + 0x400000U);
    op.k = k;
    op.rows = rows;
    op.row_bytes = k;
    op.scale_row_bytes = k / 32U;
    op.group = 64U;
    op.bits = 4U;
    op.scale_type = 2U;
    return op;
  };
  const decode::Operand gate_first = make_op(0x10000000U, 128, 64);
  const decode::Operand up_first = make_op(0x20000000U, 128, 64);
  const decode::Operand down_first = make_op(0x30000000U, 64, 128);

  for (const std::uint32_t tokens : {1U, 4U}) {
    for (std::uint32_t used = 1U; used <= 8U; ++used) {
      const std::uint32_t pairs = used * tokens;
      const std::uint32_t groups = std::min(kExperts, pairs);
      std::vector<std::int32_t> ids(pairs);
      for (std::uint32_t p = 0; p < pairs; ++p) {
        if (used >= 4U && p == pairs - 1U) {
          ids[p] = -1;  // dropped pair
        } else if (used >= 6U && p == pairs - 2U) {
          ids[p] = static_cast<std::int32_t>(kExperts);  // out-of-range dropped pair
        } else if (used >= 3U && p == 1U) {
          ids[p] = ids[0];  // duplicate expert (exercises unused trailing descriptor slots)
        } else {
          ids[p] = static_cast<std::int32_t>((p * 37U + 11U) % kExperts);
        }
      }
      const Buffer d_ids(ids);
      Buffer d_gate_desc(groups * sizeof(decode::Operand));
      Buffer d_up_desc(groups * sizeof(decode::Operand));
      Buffer d_third_desc(groups * sizeof(decode::Operand));
      Buffer d_ref_desc(groups * sizeof(decode::Operand));
      Buffer d_offsets((groups + 1U) * sizeof(std::int32_t));
      Buffer d_pair_rows(pairs * sizeof(std::int32_t));
      Buffer d_pair_out(pairs * sizeof(std::int32_t));
      Buffer d_active(groups * sizeof(std::uint32_t));
      const std::vector<float> sentinel(pairs * kRowOutputs, 7.25F);
      Buffer d_third_y(sentinel);
      Buffer d_ref_y(sentinel);

      const decode::ResidentRoute fused_route{
          .first = gate_first,
          .data_pitch = 4096U,
          .scales_pitch = 256U,
          .tensor_scale_pitch = 4U,
          .biases_pitch = 256U,
          .input_order_pitch = 512U,
          .experts = kExperts,
          .ids = d_ids.as<const std::int32_t>(),
          .ids_stride = used,
          .used = used,
          .tokens = tokens,
          .per_slot_input = false,
          .groups = groups,
          .descriptors = d_gate_desc.as<decode::Operand>(),
          .offsets = d_offsets.as<std::int32_t>(),
          .pair_rows = d_pair_rows.as<std::int32_t>(),
          .pair_out = d_pair_out.as<std::int32_t>(),
          .second_descriptors = d_up_desc.as<decode::Operand>(),
          .second_first = up_first,
          .second_data_pitch = 4096U,
          .second_scales_pitch = 256U,
          .second_tensor_scale_pitch = 4U,
          .second_biases_pitch = 256U,
          .second_input_order_pitch = 512U,
          .active_experts = d_active.as<std::uint32_t>(),
          .third_descriptors = d_third_desc.as<decode::Operand>(),
          .third_first = down_first,
          .third_data_pitch = 8192U,
          .third_scales_pitch = 512U,
          .third_tensor_scale_pitch = 8U,
          .third_biases_pitch = 512U,
          .third_input_order_pitch = 256U,
          .third_y = d_third_y.as<float>(),
          .third_y_stride = kRowOutputs,
          .third_y_outputs = kRowOutputs};
      ASSERT_TRUE(decode::PrepareResidentRoute(fused_route, nullptr).has_value())
          << "tokens=" << tokens << " used=" << used;

      const decode::ResidentRoute ref_route{.first = down_first,
                                            .data_pitch = 8192U,
                                            .scales_pitch = 512U,
                                            .tensor_scale_pitch = 8U,
                                            .biases_pitch = 512U,
                                            .input_order_pitch = 256U,
                                            .experts = kExperts,
                                            .ids = d_ids.as<const std::int32_t>(),
                                            .ids_stride = used,
                                            .used = used,
                                            .tokens = tokens,
                                            .per_slot_input = true,
                                            .groups = groups,
                                            .descriptors = d_ref_desc.as<decode::Operand>(),
                                            .offsets = d_offsets.as<std::int32_t>(),
                                            .y = d_ref_y.as<float>(),
                                            .y_stride = kRowOutputs,
                                            .y_outputs = kRowOutputs,
                                            .active_experts = d_active.as<std::uint32_t>()};
      ASSERT_TRUE(decode::PrepareResidentDescriptorsOnly(ref_route, nullptr).has_value())
          << "tokens=" << tokens << " used=" << used;
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto fused_desc = d_third_desc.Get<decode::Operand>();
      const auto ref_desc = d_ref_desc.Get<decode::Operand>();
      EXPECT_EQ(std::memcmp(fused_desc.data(), ref_desc.data(),
                            fused_desc.size() * sizeof(decode::Operand)),
                0)
          << "descriptor mismatch at tokens=" << tokens << " used=" << used;

      const auto fused_y = d_third_y.Get<float>();
      const auto ref_y = d_ref_y.Get<float>();
      EXPECT_EQ(std::memcmp(fused_y.data(), ref_y.data(), fused_y.size() * sizeof(float)), 0)
          << "dropped-row zeroing mismatch at tokens=" << tokens << " used=" << used;
    }
  }
}

TEST_F(DecodeGpuTest, GroupedResidentFusedDownMatchesStandaloneFallback) {
  namespace kg = llmp::kernels::ggml;
  constexpr std::uint64_t kW = 128, kF = 64, kE = 16, kUsed = 8, kTokens = 1;
  const auto gate =
      Upload(MakeWeight(DecoderId::kAffineSplit, kW, kF, kE, rng_, false, 1, 128, 128, false, 32));
  const auto up =
      Upload(MakeWeight(DecoderId::kAffineSplit, kW, kF, kE, rng_, false, 1, 128, 128, false, 32));
  const auto down =
      Upload(MakeWeight(DecoderId::kAffineSplit, kF, kW, kE, rng_, false, 1, 128, 128, false, 32));
  const Inputs x = MakeInputs(kTokens, kW, rng_);
  std::vector<float> xs(kTokens * kW);
  std::copy_n(x.row(0), kW, xs.begin());
  const Buffer d_x(xs);
  const std::vector<std::int32_t> ids = {0, 3, 5, 7, 9, 11, 13, 15};
  const Buffer d_ids(ids);
  Buffer d_glu(kTokens * kUsed * kF * sizeof(float));
  Buffer d_out_fused(kTokens * kUsed * kW * sizeof(float));
  Buffer d_out_desc_only(kTokens * kUsed * kW * sizeof(float));
  Buffer d_out_standalone(kTokens * kUsed * kW * sizeof(float));

  auto execution = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(execution->CreateStream());
  const auto native = Checked(execution->Submission(stream));
  auto source = Checked(decode::DecodeResidentSelectedSource());
  auto launch = Checked(source->Launch(0, *execution, stream, {}));
  const auto impls = source->Implementations();
  const auto glu_it = std::ranges::find(impls, "llmp.decode.grouped_glu.affine.split.rows",
                                        &execution::Implementation::name);
  const auto down_it = std::ranges::find(impls, "llmp.decode.grouped.affine.split.rows",
                                         &execution::Implementation::name);
  ASSERT_NE(glu_it, impls.end());
  ASSERT_NE(down_it, impls.end());

  auto arena = Checked(kg::TensorArena::Create(32));
  auto make_w = [&](const auto& uw, std::uint16_t role) {
    kg::SelectedOperand op{};
    op.desc.format = uw.format;
    op.desc.nb = ir::NaturalStrides(uw.format);
    op.expert_weight =
        ir::WeightRef{.stage = 0, .component = 2, .role = role, .expert_array = true};
    for (const auto& part : uw.parts) {
      const auto pitch = static_cast<std::int64_t>(part.bytes / kE);
      auto* t = ggml_new_tensor_2d(arena.context(), GGML_TYPE_I8, pitch, kE);
      kg::TensorArena::Bind(t, reinterpret_cast<std::uintptr_t>(part.address));
      op.parts.push_back({part.role, kg::Ref(t)});
    }
    op.tensor = op.parts.front().tensor;
    return op;
  };
  const auto op_x = SelectedActivation(arena, ir::ShapeOf({kW, kTokens}), Encoding::kF32,
                                       GGML_TYPE_F32, d_x.as<void>());
  const auto op_ids = SelectedActivation(arena, ir::ShapeOf({kUsed, kTokens}), Encoding::kI32,
                                         GGML_TYPE_I32, d_ids.as<void>());
  const auto op_glu = SelectedActivation(arena, ir::ShapeOf({kF, kUsed, kTokens}), Encoding::kF32,
                                         GGML_TYPE_F32, d_glu.as<void>());
  const auto op_out_fused =
      SelectedActivation(arena, ir::ShapeOf({kW, kUsed, kTokens}), Encoding::kF32, GGML_TYPE_F32,
                         d_out_fused.as<void>());
  const auto op_out_desc =
      SelectedActivation(arena, ir::ShapeOf({kW, kUsed, kTokens}), Encoding::kF32, GGML_TYPE_F32,
                         d_out_desc_only.as<void>());
  const auto op_out_solo =
      SelectedActivation(arena, ir::ShapeOf({kW, kUsed, kTokens}), Encoding::kF32, GGML_TYPE_F32,
                         d_out_standalone.as<void>());

  ir::Node glu_node;
  glu_node.key = ir::Fused(ir::FusedKind::kMatMulIdGlu);
  glu_node.nsrc = 4;
  glu_node.nout = 1;
  const ir::MoeExpertsParams glu_p{.glu = {.kind = ir::GluKind::kSwiGlu},
                                   .hidden = static_cast<std::uint32_t>(kF)};
  glu_node.params = ir::ToBytes(glu_p);
  const std::array glu_in{make_w(*gate, 8), make_w(*up, 9), op_x, op_ids};
  auto glu_call = Checked(source->Lower(*glu_it, glu_node, glu_in, std::array{op_glu}));

  ir::Node down_node;
  down_node.key = ir::Primitive(ir::Op::kMatMulId);
  down_node.nsrc = 3;
  down_node.nout = 1;
  const std::array down_in{make_w(*down, 10), op_glu, op_ids};
  auto down_fused = Checked(source->Lower(*down_it, down_node, down_in, std::array{op_out_fused}));
  auto down_desc = Checked(source->Lower(*down_it, down_node, down_in, std::array{op_out_desc}));
  auto down_solo = Checked(source->Lower(*down_it, down_node, down_in, std::array{op_out_solo}));

  const std::uint64_t scratch = std::max(glu_call->scratch_bytes(), down_fused->scratch_bytes());
  Buffer workspace(scratch + 256);
  const std::uintptr_t base =
      (reinterpret_cast<std::uintptr_t>(workspace.as<void>()) + 255U) & ~std::uintptr_t{255U};
  const llmp::kernels::SelectedWorkspace ws{.base = base, .bytes = scratch};

  // First down pairs with glu (uses fused RouteKernel descriptors);
  // second down is unpaired (uses RouteDescriptorsOnly fallback);
  // third down runs after InvalidateScratchCache (uses full RouteKernel fallback).
  auto bound_glu = Checked(glu_call->Bind(*glu_it, *launch, ws));
  auto bound_down_fused = Checked(down_fused->Bind(*down_it, *launch, ws));
  auto bound_down_desc = Checked(down_desc->Bind(*down_it, *launch, ws));
  auto bound_down_solo = Checked(down_solo->Bind(*down_it, *launch, ws));

  const auto expect_ok = [](const auto& res, const char* label) {
    ASSERT_TRUE(res.has_value()) << label << ": " << res.error().detail;
  };
  expect_ok(bound_glu->Run(native), "glu1");
  expect_ok(bound_down_fused->Run(native), "down_fused");

  expect_ok(bound_glu->Run(native), "glu2");
  expect_ok(bound_down_desc->Run(native), "down_desc");

  launch->InvalidateScratchCache();
  expect_ok(bound_down_solo->Run(native), "down_solo");
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

  const auto y_fused = d_out_fused.Get<float>();
  const auto y_desc = d_out_desc_only.Get<float>();
  const auto y_solo = d_out_standalone.Get<float>();
  EXPECT_EQ(std::memcmp(y_fused.data(), y_desc.data(), y_fused.size() * sizeof(float)), 0);
  EXPECT_EQ(std::memcmp(y_fused.data(), y_solo.data(), y_fused.size() * sizeof(float)), 0);
}

TEST_F(DecodeGpuTest, AffineDensePipeHcMixMatchesUnfusedReference) {
  if (decode::AffineDeviceArch() < 80U) GTEST_SKIP() << "requires sm_80+";
  constexpr std::uint64_t kK = 320;
  constexpr std::uint64_t kWidth = 128;
  constexpr std::uint64_t kHc = 4;
  constexpr std::uint64_t kOutN = kWidth * kHc;
  constexpr std::uint64_t kTestRows = 130;  // non-multiple of 128 to exercise tail rows

  auto raw = MakeWeight(DecoderId::kAffineSplit, kK, kOutN, 1, rng_, false, 2, 32, 4, false);
  const auto w = Upload(raw);

  // Build BF16 inputs: lob [kK, kTestRows] and xn [kOutN, kTestRows].
  std::vector<std::uint16_t> lob_bf16(kTestRows * kK);
  std::vector<std::uint16_t> xn_bf16(kTestRows * kOutN);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  auto to_bf16 = [](float v) -> std::uint16_t {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, 4);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    bits += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(bits >> 16U);
  };
  auto from_bf16 = [](std::uint16_t b) -> float {
    const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16U;
    float f = 0.0F;
    std::memcpy(&f, &bits, 4);
    return f;
  };
  for (auto& v : lob_bf16) v = to_bf16(dist(rng_));
  for (auto& v : xn_bf16) v = to_bf16(dist(rng_));

  const Buffer d_lob(lob_bf16);
  const Buffer d_xn(xn_bf16);
  const Buffer d_gate(kTestRows * kOutN * sizeof(std::uint16_t));
  const Buffer d_out_bf16(kTestRows * kWidth * sizeof(std::uint16_t));
  const Buffer d_out_f32(kTestRows * kWidth * sizeof(float));

  // Unfused reference: AffineDensePipeKernel (BF16 gate) + exact HcMixBf16 formula.
  const auto op = decode::OperandOf(w->weight(0));
  ASSERT_TRUE(op.has_value()) << op.error();
  decode::Args gate_args;
  gate_args.w = *op;
  gate_args.first = 0;
  gate_args.outputs = static_cast<std::uint32_t>(kOutN);
  gate_args.rows = static_cast<std::uint32_t>(kTestRows);
  gate_args.x_bf16 = d_lob.as<void>();
  gate_args.x_stride = kK;
  gate_args.y_bf16 = d_gate.as<void>();
  gate_args.y_stride = kOutN;
  const auto gate_ok = decode::LaunchAffineDensePipe(gate_args, nullptr);
  ASSERT_TRUE(gate_ok.has_value()) << gate_ok.error();

  // Fused BF16 output.
  decode::Product prod_bf16;
  prod_bf16.weight = w->weight(0);
  prod_bf16.outputs = kWidth;
  prod_bf16.rows = kTestRows;
  prod_bf16.x_bf16 = d_lob.as<void>();
  prod_bf16.x_stride = kK;
  prod_bf16.hc_normed = d_xn.as<void>();
  prod_bf16.y_bf16 = d_out_bf16.as<void>();
  prod_bf16.y_stride = kWidth;
  const auto fused_bf16_ok = decode::RunDequantGemmHcMix(prod_bf16, nullptr);
  ASSERT_TRUE(fused_bf16_ok.has_value()) << fused_bf16_ok.error();

  // Fused F32 output.
  decode::Product prod_f32 = prod_bf16;
  prod_f32.y_bf16 = nullptr;
  prod_f32.y = d_out_f32.as<float>();
  const auto fused_f32_ok = decode::RunDequantGemmHcMix(prod_f32, nullptr);
  ASSERT_TRUE(fused_f32_ok.has_value()) << fused_f32_ok.error();

  const auto gate_host = d_gate.Get<std::uint16_t>();
  const auto got_bf16 = d_out_bf16.Get<std::uint16_t>();
  const auto got_f32 = d_out_f32.Get<float>();

  double err_sq = 0.0;
  double ref_sq = 0.0;
  std::uint64_t bf16_exact_mismatches = 0;
  for (std::uint64_t t = 0; t < kTestRows; ++t) {
    for (std::uint64_t c = 0; c < kWidth; ++c) {
      float acc = 0.0F;
      for (std::uint64_t k = 0; k < kHc; ++k) {
        const std::uint64_t idx = (((t * kHc) + k) * kWidth) + c;
        const float xn_v = from_bf16(xn_bf16[idx]);
        const float g_v = from_bf16(gate_host[idx]);
        acc = std::fmaf(xn_v, 1.0F / (1.0F + std::expf(-g_v)), acc);
      }
      const float ref_f32 = acc * 0.25F;
      const std::uint16_t ref_bf16 = to_bf16(ref_f32);
      const std::uint64_t out_idx = (t * kWidth) + c;
      const double diff = static_cast<double>(got_f32[out_idx]) - static_cast<double>(ref_f32);
      err_sq += diff * diff;
      ref_sq += static_cast<double>(ref_f32) * static_cast<double>(ref_f32);
      if (got_bf16[out_idx] != ref_bf16) ++bf16_exact_mismatches;
    }
  }
  const double nmse = ref_sq > 0.0 ? (err_sq / ref_sq) : err_sq;
  EXPECT_LT(nmse, 1e-6);
  EXPECT_LE(bf16_exact_mismatches, (kTestRows * kWidth) / 1000U);
}

TEST_F(DecodeGpuTest, AffineGroupedCombineMatchesUnfused) {
  // M3.7 W16B / W22B: verifies RunGroupedCombine (AffineMoeCombineInitKernel /
  // zero-init + AffineGroupedPipeKernel<kCombine=true> F32 red.add.f32 directly
  // into F32 y) matches unfused RunGrouped + FP32 weighted reduce + optional
  // gated/ungated shared expert across group=32 and 64, BM=64 and BM=128,
  // BF16/F32 inputs, and 10-expert high-cancellation repeatability.
  struct Case {
    std::uint32_t experts;
    std::uint32_t used;
    std::uint64_t tokens;
    std::uint64_t k;
    std::uint64_t out;
    std::uint16_t group;
    bool has_shared;
    bool has_gate;
    bool bf16_in;
  };
  const std::array<Case, 5> cases{{
      // BM=64 (mean pairs/expert = 16 < 48), group=32, gated shared, BF16 in
      {8, 4, 32, 256, 256, 32, true, true, true},
      // BM=128 (mean pairs/expert = 96 >= 48), group=32, gated shared, BF16 in
      {4, 4, 96, 256, 130, 32, true, true, true},
      // BM=64, group=64, ungated shared, F32 in (pre-converted via scratch)
      {6, 3, 24, 256, 192, 64, true, false, false},
      // BM=128, group=64, no shared (zero-init), BF16 in
      {4, 4, 80, 256, 256, 64, false, false, true},
      // W22B regression: 10-expert MoE (qwen3.8-flash-next-mlx shape) where
      // BF16 atomicAdd rounding order drifted by ~1e-2; F32 red.add.f32 stays <1e-5.
      {16, 10, 64, 256, 256, 64, true, true, true},
  }};
  auto to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("E={} U={} T={} N={} g={} shared={} gate={} bf16={}", c.experts,
                             c.used, c.tokens, c.out, c.group, c.has_shared, c.has_gate,
                             c.bf16_in));
    std::vector<std::unique_ptr<DeviceWeight>> weights;
    std::vector<decode::Operand> ops;
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      weights.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.out, 1, rng_, false, 2,
                                          128, 128, false, c.group)));
      auto op = decode::OperandOf(weights.back()->weight());
      ASSERT_TRUE(op.has_value());
      ops.push_back(*op);
    }
    const Buffer d_experts(ops);
    const std::uint64_t pairs = c.tokens * c.used;
    const Inputs x = MakeInputs(pairs, c.k, rng_);
    std::vector<std::uint16_t> x_bf16_host(pairs * c.k);
    for (std::uint64_t i = 0; i < pairs * c.k; ++i) x_bf16_host[i] = to_bf16(x.host[i]);
    const Buffer d_x_bf16(x_bf16_host);

    // Deterministic per-token routing without duplicate experts per token.
    std::vector<std::vector<std::int32_t>> by_expert(c.experts);
    std::vector<float> router_w(pairs);
    std::uniform_real_distribution<float> w_dist(0.05F, 0.45F);
    for (std::uint64_t t = 0; t < c.tokens; ++t) {
      for (std::uint32_t j = 0; j < c.used; ++j) {
        const std::uint32_t e = static_cast<std::uint32_t>((t * 3U + j) % c.experts);
        const std::int32_t slot = static_cast<std::int32_t>((t * c.used) + j);
        by_expert[e].push_back(slot);
        router_w[static_cast<std::size_t>(slot)] = w_dist(rng_);
      }
    }
    std::vector<std::int32_t> offsets(c.experts + 1, 0);
    std::vector<std::int32_t> pair_slots;
    pair_slots.reserve(pairs);
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_slots.size());
      for (std::int32_t s : by_expert[e]) pair_slots.push_back(s);
    }
    offsets[c.experts] = static_cast<std::int32_t>(pair_slots.size());

    const Buffer d_offsets(offsets);
    const Buffer d_slots(pair_slots);
    const Buffer d_rw(router_w);

    std::vector<float> shared_host(c.tokens * c.out, 0.0F);
    std::vector<float> gate_host(c.tokens, 0.0F);
    std::uniform_real_distribution<float> s_dist(-1.0F, 1.0F);
    for (float& v : shared_host) v = s_dist(rng_);
    for (float& v : gate_host) v = s_dist(rng_);
    const Buffer d_shared(shared_host);
    const Buffer d_gate(gate_host);

    // Unfused reference: RunGrouped -> [out, U, T] F32.
    const Buffer d_down(pairs * c.out * sizeof(float));
    const std::uint64_t scratch_bytes = pairs * c.k * sizeof(std::uint16_t);
    const Buffer d_scratch(scratch_bytes);
    decode::GroupedProduct gp{};
    gp.format = weights[0]->weight().format;
    gp.experts = d_experts.as<decode::Operand>();
    gp.experts_count = c.experts;
    gp.outputs = c.out;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_slots.as<std::int32_t>();
    gp.pair_out = d_slots.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = c.bf16_in ? nullptr : x.device->as<float>();
    gp.x_bf16 = c.bf16_in ? d_x_bf16.as<void>() : nullptr;
    gp.x_rows = pairs;
    gp.x_stride = c.k;
    gp.y = d_down.as<float>();
    gp.y_rows = pairs;
    gp.y_stride = c.out;
    gp.rows_hint = c.tokens;
    gp.tile_form = 2;
    gp.scratch = c.bf16_in ? nullptr : d_scratch.as<void>();
    gp.scratch_bytes = c.bf16_in ? 0 : scratch_bytes;
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());

    // Fused: RunGroupedCombine -> [out, T] F32 via direct F32 red.add.f32.
    const Buffer d_combined(c.tokens * c.out * sizeof(float));
    gp.y = d_combined.as<float>();
    gp.y_rows = c.tokens;
    gp.y_stride = c.out;
    gp.combine_weights = d_rw.as<float>();
    gp.combine_shared = c.has_shared ? d_shared.as<float>() : nullptr;
    gp.combine_shared_gate = c.has_gate ? d_gate.as<float>() : nullptr;
    gp.combine_used = c.used;
    const auto combined_ok = decode::RunGroupedCombine(gp, nullptr);
    ASSERT_TRUE(combined_ok.has_value()) << combined_ok.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Repeat a second time into a separate buffer to verify run-to-run repeatability.
    const Buffer d_combined2(c.tokens * c.out * sizeof(float));
    gp.y = d_combined2.as<float>();
    const auto combined_ok2 = decode::RunGroupedCombine(gp, nullptr);
    ASSERT_TRUE(combined_ok2.has_value()) << combined_ok2.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto down_host = d_down.Get<float>();
    const auto got = d_combined.Get<float>();
    const auto got2 = d_combined2.Get<float>();
    double max_abs = 0.0;
    double max_run_diff = 0.0;
    double ref_norm = 0.0;
    double err_norm = 0.0;
    for (std::uint64_t t = 0; t < c.tokens; ++t) {
      const float g_val = c.has_gate ? (1.0F / (1.0F + std::expf(-gate_host[t]))) : 1.0F;
      for (std::uint64_t col = 0; col < c.out; ++col) {
        double ref =
            c.has_shared ? static_cast<double>(shared_host[(t * c.out) + col]) * g_val : 0.0;
        for (std::uint32_t j = 0; j < c.used; ++j) {
          const std::uint64_t slot = (t * c.used) + j;
          ref += static_cast<double>(down_host[(slot * c.out) + col]) *
                 static_cast<double>(router_w[slot]);
        }
        const double v1 = static_cast<double>(got[(t * c.out) + col]);
        const double v2 = static_cast<double>(got2[(t * c.out) + col]);
        const double diff = v1 - ref;
        max_abs = std::max(max_abs, std::abs(diff));
        max_run_diff = std::max(max_run_diff, std::abs(v1 - v2));
        err_norm += diff * diff;
        ref_norm += ref * ref;
      }
    }
    const double rel_l2 = ref_norm > 0.0 ? std::sqrt(err_norm / ref_norm) : std::sqrt(err_norm);
    EXPECT_LT(rel_l2, 1e-5) << "max_abs=" << max_abs;
    EXPECT_LT(max_run_diff, 1e-4);
  }
}

// Wave 30C: pre-Blackwell (sm_80..89) register-direct m16n8k16 small-M NVFP4
// decode kernel covers kNvfp4Split & kNvfp4Atoms, M=2..9, plain / residual /
// relu2 / fused GLU, and odd N under VectorPath::kAutoRows while keeping
// VectorPath::kAuto bit-for-bit D-092 row-invariant.
TEST_F(DecodeGpuTest, Nvfp4Sm86SmallMMmaCoversSplitAtomsGluAndOddN) {
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    for (const std::uint64_t k : {std::uint64_t{128}, std::uint64_t{256}, std::uint64_t{512}}) {
      constexpr std::uint64_t kNTotal = 144;
      constexpr std::uint64_t kFirstRow = 3;
      const auto gate = Upload(MakeWeight(id, k, kNTotal, 1, rng_, /*tensor_scale=*/true, 2));
      const auto up = Upload(MakeWeight(id, k, kNTotal, 1, rng_, /*tensor_scale=*/true, 2));
      const double tol = Tolerance(id, true, k);

      for (const std::uint64_t out : {std::uint64_t{13}, std::uint64_t{37}, std::uint64_t{135}}) {
        for (const std::uint64_t m : {std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{7},
                                      std::uint64_t{8}, std::uint64_t{9}}) {
          SCOPED_TRACE(std::format("id={} K={} N={} M={}", static_cast<int>(id), k, out, m));
          const Inputs x = MakeInputs(m, k, rng_);
          const Buffer y_plain(m * out * sizeof(float));
          const auto st_plain = decode::RunVector({.weight = gate->weight(),
                                                   .first = kFirstRow,
                                                   .outputs = out,
                                                   .x = x.device->as<float>(),
                                                   .rows = m,
                                                   .x_stride = x.stride,
                                                   .y = y_plain.as<float>(),
                                                   .y_stride = out,
                                                   .vector_path = decode::VectorPath::kAutoRows},
                                                  nullptr);
          ASSERT_TRUE(st_plain.has_value()) << st_plain.error();

          const Inputs res = MakeInputs(m, out, rng_);
          const Buffer y_add(m * out * sizeof(float));
          const auto st_add = decode::RunVector({.weight = gate->weight(),
                                                 .first = kFirstRow,
                                                 .outputs = out,
                                                 .x = x.device->as<float>(),
                                                 .rows = m,
                                                 .x_stride = x.stride,
                                                 .y = y_add.as<float>(),
                                                 .y_stride = out,
                                                 .vector_path = decode::VectorPath::kAutoRows,
                                                 .c = res.device->as<float>(),
                                                 .c_stride = res.stride},
                                                nullptr);
          ASSERT_TRUE(st_add.has_value()) << st_add.error();

          const Buffer y_glu(m * out * sizeof(float));
          const auto st_glu = decode::RunVectorGlu({.gate = gate->weight(),
                                                    .gate_first = kFirstRow,
                                                    .up = up->weight(),
                                                    .up_first = kFirstRow,
                                                    .outputs = out,
                                                    .glu = {.kind = ir::GluKind::kSwiGlu},
                                                    .x = x.device->as<float>(),
                                                    .rows = m,
                                                    .x_stride = x.stride,
                                                    .y = y_glu.as<float>(),
                                                    .y_stride = out,
                                                    .vector_path = decode::VectorPath::kAutoRows},
                                                   nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

          const auto got_plain = y_plain.Get<float>();
          const auto got_add = y_add.Get<float>();
          const auto got_glu = y_glu.Get<float>();
          for (std::uint64_t r = 0; r < m; ++r) {
            for (std::uint64_t col = 0; col < out; ++col) {
              const Dot dg = DotOf(gate->row(0, kFirstRow + col), x.row(r), k);
              const Dot du = DotOf(up->row(0, kFirstRow + col), x.row(r), k);
              const double bound_g = Bound(dg, tol);
              ASSERT_LE(std::abs(got_plain[(r * out) + col] - dg.sum), bound_g)
                  << "plain mismatch at r=" << r << " col=" << col;
              const double expected_add = dg.sum + static_cast<double>(res.row(r)[col]);
              ASSERT_LE(std::abs(got_add[(r * out) + col] - expected_add),
                        bound_g + (1e-5 * std::abs(res.row(r)[col])))
                  << "add mismatch at r=" << r << " col=" << col;
              const double silu_g = dg.sum / (1.0 + std::exp(-dg.sum));
              const double expected_glu = silu_g * du.sum;
              const double glu_bound =
                  (std::abs(du.sum) * bound_g * 1.5) + (std::abs(silu_g) * Bound(du, tol)) + 1e-4;
              ASSERT_LE(std::abs(got_glu[(r * out) + col] - expected_glu), glu_bound)
                  << "glu mismatch at r=" << r << " col=" << col;
            }
          }
        }
      }

      // Verify D-092: VectorPath::kAuto remains bit-for-bit row-invariant between M=1 and M=4.
      const Inputs x4 = MakeInputs(4, k, rng_);
      const Buffer y1(135 * sizeof(float));
      const Buffer y4(4 * 135 * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = gate->weight(),
                                     .first = kFirstRow,
                                     .outputs = 135,
                                     .x = x4.device->as<float>(),
                                     .rows = 1,
                                     .x_stride = x4.stride,
                                     .y = y1.as<float>(),
                                     .y_stride = 135,
                                     .vector_path = decode::VectorPath::kAuto},
                                    nullptr)
                      .has_value());
      ASSERT_TRUE(decode::RunVector({.weight = gate->weight(),
                                     .first = kFirstRow,
                                     .outputs = 135,
                                     .x = x4.device->as<float>(),
                                     .rows = 4,
                                     .x_stride = x4.stride,
                                     .y = y4.as<float>(),
                                     .y_stride = 135,
                                     .vector_path = decode::VectorPath::kAuto},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto h1 = y1.Get<float>();
      const auto h4 = y4.Get<float>();
      for (std::uint64_t col = 0; col < 135; ++col) {
        ASSERT_EQ(std::bit_cast<std::uint32_t>(h1[col]), std::bit_cast<std::uint32_t>(h4[col]))
            << "D-092 row invariance broken at col=" << col;
      }
    }
  }
}

// Wave 30C: pre-Ada (sm_80..88) FP8 prefill via RunDequantGemm (pre-converted
// FP16-A + cp.async, outlier-safe) and RunDequantGemmGlu (fused Gate+Up SwiGLU).
TEST_F(DecodeGpuTest, Fp8Sm86DequantGemmAndGluMatchExactProduct) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int arch = (major * 10) + minor;
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(arch));
  if ((features & execution::kF16Mma) == 0U) {
    GTEST_SKIP() << "FP8 F16-MMA DequantGemm path requires kF16Mma";
  }

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 256;
  constexpr std::uint64_t kFirstRow = 4;
  constexpr std::uint64_t kOut = 135;  // odd N

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const bool per_tensor : {false, true}) {
    const std::uint32_t br = per_tensor ? static_cast<std::uint32_t>(kNTotal) : 128U;
    const std::uint32_t bc = per_tensor ? static_cast<std::uint32_t>(kK) : 128U;
    const auto gate = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNTotal, 1, rng_,
                                        /*tensor_scale=*/false, 1, br, bc));
    const auto up = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNTotal, 1, rng_,
                                      /*tensor_scale=*/false, 1, br, bc));
    const double tol = Tolerance(DecoderId::kFp8ScaledSplit, true, kK);

    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{260}}) {
      SCOPED_TRACE(std::format("per_tensor={} M={}", per_tensor, m));
      Inputs x = MakeInputs(m, kK, rng_);
      x.host[5] = 10000.0F;
      x.host[x.stride + 70] = -8000.0F;
      x.host[(2 * x.stride) + 70] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x.host);

      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kOut, m, /*bf16_input=*/false, /*permuted=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_f32(m * kOut * sizeof(float));

      const auto st = decode::RunDequantGemm({.weight = gate->weight(),
                                              .first = kFirstRow,
                                              .outputs = kOut,
                                              .x = x_dev.as<float>(),
                                              .rows = m,
                                              .x_stride = x.stride,
                                              .y = y_f32.as<float>(),
                                              .y_stride = kOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_f32.Get<float>();
      for (std::uint64_t col = 0; col < kOut; ++col) {
        const Dot d0 = DotOf(gate->row(0, kFirstRow + col), x.row(0), kK);
        ASSERT_TRUE(std::isfinite(got[col]));
        ASSERT_LE(std::abs(got[col] - d0.sum), Bound(d0, tol));
        const Dot d1 = DotOf(gate->row(0, kFirstRow + col), x.row(1), kK);
        ASSERT_TRUE(std::isfinite(got[kOut + col]));
        ASSERT_LE(std::abs(got[kOut + col] - d1.sum), Bound(d1, tol));
        const Dot d2_blk = DotOf(gate->row(0, kFirstRow + col) + 64, x.row(0) + 64, 64);
        if (d2_blk.wabs > 0.0) {
          ASSERT_TRUE(std::isnan(got[(2 * kOut) + col]));
        }
        const Dot d3 = DotOf(gate->row(0, kFirstRow + col), x.row(3), kK);
        ASSERT_LE(std::abs(got[(3 * kOut) + col] - d3.sum), Bound(d3, tol));
      }

      // Fused Gate+Up SwiGLU on the same outlier + NaN fixture (verifies per-BK=64
      // activation scaling in Fp8Sm86DensePipeGluKernel).
      const std::uint64_t f16_bytes = (((m * kK * 2U) + 255U) / 256U) * 256U;
      const std::uint64_t sc_bytes = m * (kK >> 6U) * sizeof(float);
      const std::uint64_t glu_scratch_bytes = f16_bytes + sc_bytes;
      const Buffer glu_scratch(glu_scratch_bytes);
      const Buffer y_glu(m * kOut * sizeof(float));
      const auto st_glu = decode::RunDequantGemmGlu({.gate = gate->weight(),
                                                     .gate_first = kFirstRow,
                                                     .up = up->weight(),
                                                     .up_first = kFirstRow,
                                                     .outputs = kOut,
                                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                                     .x = x_dev.as<float>(),
                                                     .rows = m,
                                                     .x_stride = x.stride,
                                                     .y = y_glu.as<float>(),
                                                     .y_stride = kOut,
                                                     .scratch = glu_scratch.as<void>(),
                                                     .scratch_bytes = glu_scratch_bytes},
                                                    nullptr);
      ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got_glu = y_glu.Get<float>();
      for (std::uint64_t r : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}, m - 1}) {
        for (std::uint64_t col = 0; col < kOut; ++col) {
          const Dot dg = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK);
          const Dot du = DotOf(up->row(0, kFirstRow + col), x.row(r), kK);
          const double silu_g = dg.sum / (1.0 + std::exp(-dg.sum));
          const double expected = silu_g * du.sum;
          const double bound = (std::abs(du.sum) * Bound(dg, tol) * 1.5) +
                               (std::abs(silu_g) * Bound(du, tol)) + 1e-3;
          ASSERT_TRUE(std::isfinite(got_glu[(r * kOut) + col]))
              << "glu non-finite at r=" << r << " col=" << col;
          ASSERT_LE(std::abs(got_glu[(r * kOut) + col] - expected), bound)
              << "glu mismatch at r=" << r << " col=" << col;
        }
      }
      for (std::uint64_t col = 0; col < kOut; ++col) {
        const Dot dg_blk = DotOf(gate->row(0, kFirstRow + col) + 64, x.row(0) + 64, 64);
        const Dot du_blk = DotOf(up->row(0, kFirstRow + col) + 64, x.row(0) + 64, 64);
        if (dg_blk.wabs > 0.0 || du_blk.wabs > 0.0) {
          ASSERT_TRUE(std::isnan(got_glu[(2 * kOut) + col])) << "glu NaN dropped at col=" << col;
        }
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Wave 34A: native kHwFp8 (sm_89+) non-TMA FP8 m16n8k32 DensePipe GEMM and fused
// Gate+Up SwiGLU for checkpoint-declared W8A8 weights (fp8_inputs=true).
TEST_F(DecodeGpuTest, Fp8MmaDequantGemmAndGluMatchDeclaredW8A8) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const int arch = (major * 10) + minor;
  const std::uint32_t features = execution::FeaturesForArch(static_cast<std::uint32_t>(arch));
  if ((features & execution::kHwFp8) == 0U) {
    GTEST_SKIP() << "Native FP8 m16n8k32 DequantGemm path requires kHwFp8";
  }

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 256;
  constexpr std::uint64_t kFirstRow = 4;
  constexpr std::uint64_t kOut = 135;

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  // Quantize a host row x[0..kK) to per-128-group E4M3FN on the CPU so the
  // reference matches the exact declared W8A8 inputs (D-126) on any kHwFp8 GPU.
  auto quant_e4m3 = [](float v) -> float {
    const bool neg = std::signbit(v);
    float a = std::abs(v);
    if (a >= 448.0F) return neg ? -448.0F : 448.0F;
    if (a < std::ldexp(1.0F, -10)) return neg ? -0.0F : 0.0F;
    if (a < std::ldexp(1.0F, -6)) {
      const float q = std::nearbyintf(std::ldexp(a, 9));
      const float r = std::ldexp(q, -9);
      return neg ? -r : r;
    }
    int exp = 0;
    const float frac = std::frexp(a, &exp);  // a = frac * 2^exp, frac in [0.5, 1)
    const float mant = std::nearbyintf((frac * 2.0F - 1.0F) * 8.0F);
    float r = std::ldexp(1.0F + (mant / 8.0F), exp - 1);
    if (r > 448.0F) r = 448.0F;
    return neg ? -r : r;
  };
  auto make_w8a8_ref_x = [&](const Inputs& x, std::uint64_t m) -> std::vector<float> {
    std::vector<float> deq(m * kK, 0.0F);
    for (std::uint64_t r = 0; r < m; ++r) {
      const float* row = x.row(r);
      for (std::uint64_t g = 0; g < kK / 128U; ++g) {
        float amax = 0.0F;
        bool has_nan = false;
        for (std::uint64_t i = 0; i < 128U; ++i) {
          const float v = row[(g * 128U) + i];
          if (std::isnan(v)) {
            has_nan = true;
          } else {
            amax = std::max(amax, std::abs(v));
          }
        }
        const float sc =
            has_nan ? std::numeric_limits<float>::quiet_NaN() : (std::max(amax, 1e-10F) / 448.0F);
        for (std::uint64_t i = 0; i < 128U; ++i) {
          const float v = row[(g * 128U) + i];
          deq[(r * kK) + (g * 128U) + i] = has_nan ? sc : (quant_e4m3(v / sc) * sc);
        }
      }
    }
    return deq;
  };

  for (const bool per_tensor : {false, true}) {
    const std::uint32_t br = per_tensor ? static_cast<std::uint32_t>(kNTotal) : 128U;
    const std::uint32_t bc = per_tensor ? static_cast<std::uint32_t>(kK) : 128U;
    const auto gate = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNTotal, 1, rng_,
                                        /*tensor_scale=*/false, 1, br, bc));
    const auto up = Upload(MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNTotal, 1, rng_,
                                      /*tensor_scale=*/false, 1, br, bc));
    auto gate_w = gate->weight();
    auto up_w = up->weight();
    gate_w.format.params.fp8_inputs = true;
    up_w.format.params.fp8_inputs = true;
    constexpr double kTol = 1e-3;

    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{260}}) {
      SCOPED_TRACE(std::format("Fp8Mma per_tensor={} M={}", per_tensor, m));
      Inputs x = MakeInputs(m, kK, rng_);
      x.host[5] = 10000.0F;
      x.host[x.stride + 70] = -8000.0F;
      x.host[(2 * x.stride) + 70] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x.host);
      const auto x_deq = make_w8a8_ref_x(x, m);

      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kOut, m, /*bf16_input=*/false, /*permuted=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_f32(m * kOut * sizeof(float));

      const auto st = decode::RunDequantGemm({.weight = gate_w,
                                              .first = kFirstRow,
                                              .outputs = kOut,
                                              .x = x_dev.as<float>(),
                                              .rows = m,
                                              .x_stride = x.stride,
                                              .y = y_f32.as<float>(),
                                              .y_stride = kOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const bool w8a8_image = decode::Fp8MmaImageSupported();
      const double row_tol = w8a8_image ? kTol : Tolerance(DecoderId::kFp8ScaledSplit, true, kK);
      const auto ref_row = [&](std::uint64_t r) -> const float* {
        return w8a8_image ? (x_deq.data() + (r * kK)) : x.row(r);
      };
      const auto got = y_f32.Get<float>();
      for (std::uint64_t r : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}, m - 1}) {
        for (std::uint64_t col = 0; col < kOut; ++col) {
          const Dot d = DotOf(gate->row(0, kFirstRow + col), ref_row(r), kK);
          ASSERT_TRUE(std::isfinite(got[(r * kOut) + col]))
              << "non-finite at r=" << r << " col=" << col;
          ASSERT_LE(std::abs(got[(r * kOut) + col] - d.sum), Bound(d, row_tol) + 1e-3)
              << "mismatch at r=" << r << " col=" << col;
        }
      }
      for (std::uint64_t col = 0; col < kOut; ++col) {
        ASSERT_TRUE(std::isnan(got[(2 * kOut) + col])) << "NaN dropped at col=" << col;
      }

      const std::uint64_t f16_bytes = (((m * kK * 2U) + 255U) / 256U) * 256U;
      const std::uint64_t sc_bytes = m * (kK >> 6U) * sizeof(float);
      const std::uint64_t glu_scratch_bytes = f16_bytes + sc_bytes;
      const Buffer glu_scratch(glu_scratch_bytes);
      const Buffer y_glu(m * kOut * sizeof(float));
      const auto st_glu = decode::RunDequantGemmGlu({.gate = gate_w,
                                                     .gate_first = kFirstRow,
                                                     .up = up_w,
                                                     .up_first = kFirstRow,
                                                     .outputs = kOut,
                                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                                     .x = x_dev.as<float>(),
                                                     .rows = m,
                                                     .x_stride = x.stride,
                                                     .y = y_glu.as<float>(),
                                                     .y_stride = kOut,
                                                     .scratch = glu_scratch.as<void>(),
                                                     .scratch_bytes = glu_scratch_bytes},
                                                    nullptr);
      ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got_glu = y_glu.Get<float>();
      for (std::uint64_t r : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}, m - 1}) {
        for (std::uint64_t col = 0; col < kOut; ++col) {
          const Dot dg = DotOf(gate->row(0, kFirstRow + col), ref_row(r), kK);
          const Dot du = DotOf(up->row(0, kFirstRow + col), ref_row(r), kK);
          const double silu_g = dg.sum / (1.0 + std::exp(-dg.sum));
          const double expected = silu_g * du.sum;
          const double bound = (std::abs(du.sum) * (Bound(dg, row_tol) + 1e-3) * 1.5) +
                               (std::abs(silu_g) * (Bound(du, row_tol) + 1e-3)) + 1e-2;
          ASSERT_TRUE(std::isfinite(got_glu[(r * kOut) + col]))
              << "glu non-finite at r=" << r << " col=" << col;
          ASSERT_LE(std::abs(got_glu[(r * kOut) + col] - expected), bound)
              << "glu mismatch at r=" << r << " col=" << col;
        }
      }
      for (std::uint64_t col = 0; col < kOut; ++col) {
        ASSERT_TRUE(std::isnan(got_glu[(2 * kOut) + col])) << "glu NaN dropped at col=" << col;
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Wave 35B: GPTQ (affine.permuted_split) fused prefill SwiGLU (both shared and
// distinct input_order) and inline-gather decode VectorAdd at M=1, 2, 4.
TEST_F(DecodeGpuTest, PermutedSplitF16ZpDequantGemmGluAndVectorAdd) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((features & execution::kF16Mma) == 0U) {
    GTEST_SKIP() << "Requires kF16Mma";
  }

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 192;
  constexpr std::uint64_t kFirstRow = 8;
  constexpr std::uint64_t kOut = 135;

  HostWeight gate_host = MakeWeight(DecoderId::kAffinePermuted, kK, kNTotal, 1, rng_,
                                    /*tensor_scale=*/false, 1, 128, 128, /*zero_point=*/true,
                                    /*group=*/128);
  gate_host.format.params.scale = format::AffineScale::kF16;
  gate_host.format.params.f16_activations = true;
  HostWeight up_distinct_host = MakeWeight(DecoderId::kAffinePermuted, kK, kNTotal, 1, rng_,
                                           /*tensor_scale=*/false, 1, 128, 128, /*zero_point=*/true,
                                           /*group=*/128);
  up_distinct_host.format.params.scale = format::AffineScale::kF16;
  up_distinct_host.format.params.f16_activations = true;
  const auto gate = Upload(gate_host);
  const auto up_distinct = Upload(up_distinct_host);

  // Build a shared-order up weight reusing gate's input_order device buffer.
  HostWeight up_shared_host = up_distinct_host;
  for (std::size_t i = 0; i < up_shared_host.roles.size(); ++i) {
    if (up_shared_host.roles[i] == PartRole::kInputOrder) {
      for (std::size_t j = 0; j < gate_host.roles.size(); ++j) {
        if (gate_host.roles[j] == PartRole::kInputOrder) {
          up_shared_host.bytes[i] = gate_host.bytes[j];
        }
      }
    }
  }
  // Re-decode expected float rows for up_shared_host via CPU reference: use
  // distinct up's host bytes with gate's input_order by constructing a fresh
  // Upload of up_shared_host and pointing its kInputOrder to gate's buffer.
  const auto up_shared_upload = Upload(up_shared_host);
  DeviceWeight up_shared;
  up_shared.format = up_shared_upload->format;
  up_shared.parts = up_shared_upload->parts;
  for (auto& part : up_shared.parts) {
    if (part.role == PartRole::kInputOrder) {
      for (const auto& g : gate->parts) {
        if (g.role == PartRole::kInputOrder) part = g;
      }
    }
  }
  std::vector<std::uint32_t> gate_order(kK);
  for (std::size_t j = 0; j < gate_host.roles.size(); ++j) {
    if (gate_host.roles[j] == PartRole::kInputOrder) {
      std::memcpy(gate_order.data(), gate_host.bytes[j].data(), kK * sizeof(std::uint32_t));
    }
  }
  std::vector<std::uint32_t> up_dist_order(kK);
  for (std::size_t j = 0; j < up_distinct_host.roles.size(); ++j) {
    if (up_distinct_host.roles[j] == PartRole::kInputOrder) {
      std::memcpy(up_dist_order.data(), up_distinct_host.bytes[j].data(),
                  kK * sizeof(std::uint32_t));
    }
  }
  // Compute unpermuted row for up_shared: up_distinct_host.row(0, r)[up_dist_order[i]] is stored
  // at column i, which up_shared maps to logical column gate_order[i].
  auto up_shared_row = [&](std::uint64_t r) {
    std::vector<float> out(kK, 0.0F);
    const float* src = up_distinct->row(0, r);
    for (std::uint64_t i = 0; i < kK; ++i) {
      out[gate_order[i]] = src[up_dist_order[i]];
    }
    return out;
  };

  // 1. Fused DequantGemmGlu with both shared and distinct input_order.
  for (const bool shared : {true, false}) {
    for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{192}}) {
      SCOPED_TRACE(std::format("PermutedSplitGlu shared={} M={}", shared, m));
      const Inputs x = MakeInputs(m, kK, rng_);
      const std::uint64_t one_bytes = (((m * kK * 2U) + 255U) / 256U) * 256U;
      const std::uint64_t scratch_bytes = 2U * one_bytes;
      const Buffer scratch(scratch_bytes);
      const Buffer y_glu(m * kOut * sizeof(float));
      const auto st =
          decode::RunDequantGemmGlu({.gate = gate->weight(),
                                     .gate_first = kFirstRow,
                                     .up = shared ? up_shared.weight() : up_distinct->weight(),
                                     .up_first = kFirstRow,
                                     .outputs = kOut,
                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                     .x = x.device->as<float>(),
                                     .rows = m,
                                     .x_stride = x.stride,
                                     .y = y_glu.as<float>(),
                                     .y_stride = kOut,
                                     .scratch = scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes},
                                    nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_glu.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{17}, m - 1}) {
        for (std::uint64_t col = 0; col < kOut; ++col) {
          const Dot dg = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK);
          const auto ur = shared ? up_shared_row(kFirstRow + col) : std::vector<float>{};
          const Dot du =
              DotOf(shared ? ur.data() : up_distinct->row(0, kFirstRow + col), x.row(r), kK);
          const double want = GluOf(ir::GluKind::kSwiGlu, dg.sum, du.sum, 0.0);
          const double bg = Bound(dg, 0x1p-9);
          const double bu = Bound(du, 0x1p-9);
          const double act = GluOf(ir::GluKind::kSwiGlu, dg.sum, 1.0, 0.0);
          const double tol = (1.5 * bg * (std::abs(du.sum) + bu)) + (std::abs(act) * bu) + 1e-2;
          ASSERT_LE(std::abs(got[(r * kOut) + col] - want), tol) << "r=" << r << " col=" << col;
        }
      }
    }
  }

  // 2. Decode VectorAdd (residual fusion + inline gather) at M=1, 2, 4.
  for (const std::uint64_t m : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
    SCOPED_TRACE(std::format("PermutedSplitVectorAdd M={}", m));
    const Inputs x = MakeInputs(m, kK, rng_);
    const auto residual_host = Normal(m * kOut, rng_);
    const Buffer residual_dev(residual_host);
    const std::uint64_t scratch_bytes =
        decode::AffineVectorScratch(gate->format, kK, m, /*glu=*/false);
    const Buffer scratch(std::max<std::uint64_t>(scratch_bytes, 256U));
    const Buffer y(m * kOut * sizeof(float));
    const auto st = decode::RunVector({.weight = gate->weight(),
                                       .first = kFirstRow,
                                       .outputs = kOut,
                                       .x = x.device->as<float>(),
                                       .rows = m,
                                       .x_stride = x.stride,
                                       .y = y.as<float>(),
                                       .y_stride = kOut,
                                       .scratch = scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes,
                                       .vector_path = decode::VectorPath::kAutoRows,
                                       .c = residual_dev.as<float>(),
                                       .c_stride = kOut},
                                      nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y.Get<float>();
    for (std::uint64_t r = 0; r < m; ++r) {
      for (std::uint64_t col = 0; col < kOut; ++col) {
        const Dot d = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK);
        const double want = d.sum + residual_host[(r * kOut) + col];
        ASSERT_LE(std::abs(got[(r * kOut) + col] - want), Bound(d, 0x1p-9) + 1e-4)
            << "r=" << r << " col=" << col;
      }
    }
  }
}

// Wave 35B: NVFP4 (split and scale_atoms) prefill DequantGemm and fused
// DequantGemmGlu on non-kHwFp4 kInt8Mma/kHwFp8 GPUs (F32 and BF16 I/O).
TEST_F(DecodeGpuTest, Nvfp4DequantGemmAndGluMatchReference) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((features & execution::kHwFp4) != 0U || (features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "Requires kBf16Mma without kHwFp4";
  }

  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNTotal = 256;
  constexpr std::uint64_t kFirstRow = 0;
  constexpr std::uint64_t kOut = 135;

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t lsb = (bits >> 16U) & 1U;
    return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
  };
  auto bf16_to_float = [](std::uint16_t b) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16U);
  };

  for (const DecoderId dec : {DecoderId::kNvfp4Atoms, DecoderId::kNvfp4Split}) {
    const auto gate = Upload(MakeWeight(dec, kK, kNTotal, 1, rng_, /*tensor_scale=*/true));
    const auto up = Upload(MakeWeight(dec, kK, kNTotal, 1, rng_, /*tensor_scale=*/true));
    for (const bool bf16_io : {false, true}) {
      for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{192}}) {
        SCOPED_TRACE(std::format("Nvfp4 {} bf16_io={} M={}", decode::DecoderName(dec), bf16_io, m));
        const Inputs x = MakeInputs(m, kK, rng_);
        std::vector<std::uint16_t> x_bf16_host;
        std::unique_ptr<Buffer> x_bf16_dev;
        if (bf16_io) {
          x_bf16_host.resize(m * kK);
          for (std::uint64_t r = 0; r < m; ++r) {
            for (std::uint64_t c = 0; c < kK; ++c) {
              x_bf16_host[(r * kK) + c] = float_to_bf16(x.row(r)[c]);
            }
          }
          x_bf16_dev = std::make_unique<Buffer>(x_bf16_host);
        }

        const std::uint64_t gemm_scratch_bytes =
            decode::DequantGemmScratch(kK, kOut, m, bf16_io, /*permuted=*/false);
        const Buffer gemm_scratch(gemm_scratch_bytes);
        const Buffer y_gemm(m * kOut * (bf16_io ? sizeof(std::uint16_t) : sizeof(float)));
        const auto st_gemm =
            decode::RunDequantGemm({.weight = gate->weight(),
                                    .first = kFirstRow,
                                    .outputs = kOut,
                                    .x = bf16_io ? nullptr : x.device->as<float>(),
                                    .rows = m,
                                    .x_stride = bf16_io ? kK : x.stride,
                                    .y = bf16_io ? nullptr : y_gemm.as<float>(),
                                    .y_stride = kOut,
                                    .scratch = gemm_scratch.as<void>(),
                                    .scratch_bytes = gemm_scratch_bytes,
                                    .x_bf16 = bf16_io ? x_bf16_dev->as<void>() : nullptr,
                                    .y_bf16 = bf16_io ? y_gemm.as<void>() : nullptr},
                                   blas, nullptr);
        ASSERT_TRUE(st_gemm.has_value()) << st_gemm.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        double diff_sq = 0.0;
        double want_sq = 0.0;
        if (bf16_io) {
          const auto got = y_gemm.Get<std::uint16_t>();
          for (std::uint64_t r = 0; r < m; ++r) {
            for (std::uint64_t col = 0; col < kOut; ++col) {
              const double want = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK).sum;
              const double g = bf16_to_float(got[(r * kOut) + col]);
              ASSERT_TRUE(std::isfinite(g));
              diff_sq += (g - want) * (g - want);
              want_sq += want * want;
            }
          }
        } else {
          const auto got = y_gemm.Get<float>();
          for (std::uint64_t r = 0; r < m; ++r) {
            for (std::uint64_t col = 0; col < kOut; ++col) {
              const double want = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK).sum;
              const double g = got[(r * kOut) + col];
              ASSERT_TRUE(std::isfinite(g));
              diff_sq += (g - want) * (g - want);
              want_sq += want * want;
            }
          }
        }
        EXPECT_LE(std::sqrt(diff_sq / std::max(want_sq, 1e-30)), 0.01);

        // Exact kBf16F32 fused NVFP4 DequantGemmGlu (SwiGLU + GeGLU, both with
        // scratch pre-conversion and F32-direct fallback).
        const std::uint64_t glu_scratch_bytes =
            bf16_io ? 0U : (((m * kK * 2U) + 255U) / 256U) * 256U;
        const Buffer glu_scratch(std::max<std::uint64_t>(glu_scratch_bytes, 16U));
        const Buffer y_glu(m * kOut * (bf16_io ? sizeof(std::uint16_t) : sizeof(float)));
        for (const ir::GluKind kind : {ir::GluKind::kSwiGlu, ir::GluKind::kGeGluErf}) {
          const auto st_glu =
              decode::RunDequantGemmGlu({.gate = gate->weight(),
                                         .gate_first = kFirstRow,
                                         .up = up->weight(),
                                         .up_first = kFirstRow,
                                         .outputs = kOut,
                                         .glu = {.kind = kind},
                                         .x = bf16_io ? nullptr : x.device->as<float>(),
                                         .x_bf16 = bf16_io ? x_bf16_dev->as<void>() : nullptr,
                                         .rows = m,
                                         .x_stride = bf16_io ? kK : x.stride,
                                         .y = bf16_io ? nullptr : y_glu.as<float>(),
                                         .y_bf16 = bf16_io ? y_glu.as<void>() : nullptr,
                                         .y_stride = kOut,
                                         .scratch = bf16_io ? nullptr : glu_scratch.as<void>(),
                                         .scratch_bytes = glu_scratch_bytes},
                                        nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

          double glu_diff_sq = 0.0;
          double glu_want_sq = 0.0;
          if (bf16_io) {
            const auto got = y_glu.Get<std::uint16_t>();
            for (std::uint64_t r = 0; r < m; ++r) {
              for (std::uint64_t col = 0; col < kOut; ++col) {
                const double g_val = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK).sum;
                const double u_val = DotOf(up->row(0, kFirstRow + col), x.row(r), kK).sum;
                const double want = GluOf(kind, g_val, u_val, 0.0);
                const double g = bf16_to_float(got[(r * kOut) + col]);
                ASSERT_TRUE(std::isfinite(g));
                glu_diff_sq += (g - want) * (g - want);
                glu_want_sq += want * want;
              }
            }
          } else {
            const auto got = y_glu.Get<float>();
            for (std::uint64_t r = 0; r < m; ++r) {
              for (std::uint64_t col = 0; col < kOut; ++col) {
                const double g_val = DotOf(gate->row(0, kFirstRow + col), x.row(r), kK).sum;
                const double u_val = DotOf(up->row(0, kFirstRow + col), x.row(r), kK).sum;
                const double want = GluOf(kind, g_val, u_val, 0.0);
                const double g = got[(r * kOut) + col];
                ASSERT_TRUE(std::isfinite(g));
                glu_diff_sq += (g - want) * (g - want);
                glu_want_sq += want * want;
              }
            }
          }
          EXPECT_LE(std::sqrt(glu_diff_sq / std::max(glu_want_sq, 1e-30)), 0.01);
        }
      }
    }

    // NaN propagation check: a NaN activation in row 3 must produce NaN in row 3
    // without contaminating row 0.
    {
      constexpr std::uint64_t kNanM = 65;
      std::vector<float> x_nan(kNanM * kK, 1.0F);
      x_nan[(3U * kK) + 7U] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_nan_dev(x_nan);
      const Buffer y_nan(kNanM * kOut * sizeof(float));
      const auto st_nan = decode::RunDequantGemmGlu({.gate = gate->weight(),
                                                     .gate_first = kFirstRow,
                                                     .up = up->weight(),
                                                     .up_first = kFirstRow,
                                                     .outputs = kOut,
                                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                                     .x = x_nan_dev.as<float>(),
                                                     .rows = kNanM,
                                                     .x_stride = kK,
                                                     .y = y_nan.as<float>(),
                                                     .y_stride = kOut},
                                                    nullptr);
      ASSERT_TRUE(st_nan.has_value()) << st_nan.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_nan = y_nan.Get<float>();
      EXPECT_TRUE(std::isfinite(got_nan[0]));
      EXPECT_TRUE(std::isnan(got_nan[3U * kOut]));
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P1 #2: kBf16F32 4-bit MLX group=64 affine prefill must not silently quantize
// activations to INT8. With a large activation outlier on a zero-weight column,
// both F32 and BF16 inputs must return exact 1.0 (within BF16 tolerance).
TEST_F(DecodeGpuTest, AffineBf16F32OutlierPreservesExactRepresentableSum) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 128;

  HostWeight host = MakeWeight(DecoderId::kAffineSplit, kK, kNOut, 1, rng_, /*tensor_scale=*/false,
                               1, 128, 128, /*zero_point=*/false, /*group=*/64);
  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    if (host.roles[i] == PartRole::kCodes) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
      // Code 0 at col 0 (weight 0), code 1 at col 1 (weight 1), 0 elsewhere.
      for (std::uint64_t row = 0; row < kNOut; ++row) {
        host.bytes[i][row * (kK / 2U)] = B(0x10U);
      }
    } else if (host.roles[i] == PartRole::kBlockScales) {
      const std::uint16_t one = float_to_bf16(1.0F);
      for (std::size_t off = 0; off < host.bytes[i].size(); off += 2U) {
        std::memcpy(host.bytes[i].data() + off, &one, sizeof(one));
      }
    } else if (host.roles[i] == PartRole::kBiases) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
    }
  }
  const auto w = Upload(host);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const std::uint64_t m : {std::uint64_t{65}, std::uint64_t{260}}) {
    std::vector<float> x_f32(m * kK, 0.0F);
    std::vector<std::uint16_t> x_bf16(m * kK, 0U);
    for (std::uint64_t r = 0; r < m; ++r) {
      x_f32[(r * kK) + 0U] = 10000.0F;
      x_f32[(r * kK) + 1U] = 1.0F;
      x_bf16[(r * kK) + 0U] = float_to_bf16(10000.0F);
      x_bf16[(r * kK) + 1U] = float_to_bf16(1.0F);
    }
    const Buffer x_f32_dev(x_f32);
    const Buffer x_bf16_dev(x_bf16);

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("M={} bf16_in={}", m, bf16_in));
      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kNOut, m, bf16_in, /*permuted=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_dev(m * kNOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                              .rows = m,
                                              .x_stride = kK,
                                              .y = y_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes,
                                              .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_dev.Get<float>();
      for (std::uint64_t r : {std::uint64_t{0}, m - 1}) {
        for (std::uint64_t col = 0; col < kNOut; ++col) {
          ASSERT_NEAR(got[(r * kNOut) + col], 1.0F, 1e-3F) << "r=" << r << " col=" << col;
        }
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P1 #3: allow_fp8_inputs=false (fp8_activation_encoding="bf16") must keep
// W8A16 precision even when the checkpoint weight has fp8_inputs=true.
TEST_F(DecodeGpuTest, Fp8DequantGemmAndGluRespectAllowFp8InputsFalse) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kM = 65;

  HostWeight host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_,
                               /*tensor_scale=*/false, 1, static_cast<std::uint32_t>(kNOut),
                               static_cast<std::uint32_t>(kK));
  // E4M3FN byte 0x00 = 0.0, 0x38 = 1.0 (exp=7, mant=0). With scale = 100.0,
  // col 0 has weight 0.0 and col 1 has weight 100.0.
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    if (host.roles[i] == PartRole::kCodes) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
      for (std::uint64_t row = 0; row < kNOut; ++row) {
        host.bytes[i][(row * kK) + 1U] = B(0x38U);
      }
    } else if (host.roles[i] == PartRole::kBlockScales) {
      const float scale = 100.0F;
      for (std::size_t off = 0; off < host.bytes[i].size(); off += sizeof(float)) {
        std::memcpy(host.bytes[i].data() + off, &scale, sizeof(scale));
      }
    }
  }
  const auto w = Upload(host);
  auto fp8_w = w->weight();
  fp8_w.format.params.fp8_inputs = true;

  // Outlier 10000.0 at col 0 (weight 0) + 0.01 at col 1 (weight 100 -> exact 1.0).
  // Under W8A8 E4M3 quantization, 0.01 / (10000/448) = 4.48e-4 flushes to 0.0;
  // under W8A16 FP16, 0.01 / (10000/32768) = 0.0328 is preserved (~1.0).
  std::vector<float> x_host(kM * kK, 0.0F);
  for (std::uint64_t r = 0; r < kM; ++r) {
    x_host[(r * kK) + 0U] = 10000.0F;
    x_host[(r * kK) + 1U] = 0.01F;
  }
  const Buffer x_dev(x_host);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  const std::uint64_t scratch_bytes =
      decode::DequantGemmScratch(kK, kNOut, kM, /*bf16_input=*/false, /*permuted=*/false);
  const Buffer scratch(scratch_bytes);
  const Buffer y_gemm(kM * kNOut * sizeof(float));
  const auto st = decode::RunDequantGemm({.weight = fp8_w,
                                          .first = 0,
                                          .outputs = kNOut,
                                          .x = x_dev.as<float>(),
                                          .rows = kM,
                                          .x_stride = kK,
                                          .y = y_gemm.as<float>(),
                                          .y_stride = kNOut,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = scratch_bytes,
                                          .allow_fp8_inputs = false},
                                         blas, nullptr);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const auto got_gemm = y_gemm.Get<float>();
  for (std::uint64_t col = 0; col < kNOut; ++col) {
    ASSERT_NEAR(got_gemm[col], 1.0F, 0.1F) << "W8A16 violated at col " << col;
  }

  const Buffer y_glu(kM * kNOut * sizeof(float));
  const auto st_glu = decode::RunDequantGemmGlu({.gate = fp8_w,
                                                 .gate_first = 0,
                                                 .up = fp8_w,
                                                 .up_first = 0,
                                                 .outputs = kNOut,
                                                 .glu = {.kind = ir::GluKind::kSwiGlu},
                                                 .x = x_dev.as<float>(),
                                                 .rows = kM,
                                                 .x_stride = kK,
                                                 .y = y_glu.as<float>(),
                                                 .y_stride = kNOut,
                                                 .scratch = scratch.as<void>(),
                                                 .scratch_bytes = scratch_bytes,
                                                 .allow_fp8_inputs = false},
                                                nullptr);
  ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const float want_glu = static_cast<float>(GluOf(ir::GluKind::kSwiGlu, 1.0, 1.0, 0.0));
  const auto got_glu = y_glu.Get<float>();
  for (std::uint64_t col = 0; col < kNOut; ++col) {
    ASSERT_NEAR(got_glu[col], want_glu, 0.1F) << "GLU W8A16 violated at col " << col;
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P1 #4: out-of-range input_order entries (>= K) must contribute exact 0
// without OOB GPU reads in both RunDequantGemm and TryLaunchAffineSm86Int8Pipe
// for both F32 and BF16 inputs.
TEST_F(DecodeGpuTest, AffinePermutedOutOfRangeInputOrderContributesZero) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kM = 65;

  HostWeight host = MakeWeight(DecoderId::kAffinePermuted, kK, kNOut, 1, rng_,
                               /*tensor_scale=*/false, 1, 128, 128, /*zero_point=*/false,
                               /*group=*/64);
  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    if (host.roles[i] == PartRole::kCodes) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
      // Cols 0..3 have code 1 (weight 1.0); cols 4..kK-1 have code 0.
      for (std::uint64_t row = 0; row < kNOut; ++row) {
        host.bytes[i][(row * (kK / 2U)) + 0U] = B(0x11U);
        host.bytes[i][(row * (kK / 2U)) + 1U] = B(0x11U);
      }
    } else if (host.roles[i] == PartRole::kBlockScales) {
      const std::uint16_t one = float_to_bf16(1.0F);
      for (std::size_t off = 0; off < host.bytes[i].size(); off += 2U) {
        std::memcpy(host.bytes[i].data() + off, &one, sizeof(one));
      }
    } else if (host.roles[i] == PartRole::kBiases) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
    }
  }
  const auto w = Upload(host);

  std::vector<std::uint32_t> bad_order(kK);
  std::iota(bad_order.begin(), bad_order.end(), 0U);
  // Col 0 valid (x[5] = 2.0), cols 1..3 out of range (>= K -> must read 0).
  bad_order[0] = 5U;
  bad_order[1] = static_cast<std::uint32_t>(kK);
  bad_order[2] = static_cast<std::uint32_t>(kK + 12345U);
  bad_order[3] = 0xFFFFFFFFU;
  const Buffer bad_order_dev(bad_order);
  decode::Weight bad_w = w->weight();
  std::vector<decode::DevicePart> bad_parts(bad_w.parts.begin(), bad_w.parts.end());
  for (decode::DevicePart& part : bad_parts) {
    if (part.role == PartRole::kInputOrder) {
      part.address = bad_order_dev.as<void>();
    }
  }
  bad_w.parts = bad_parts;

  std::vector<float> x_f32(kM * kK, 0.0F);
  std::vector<std::uint16_t> x_bf16(kM * kK, 0U);
  for (std::uint64_t r = 0; r < kM; ++r) {
    x_f32[(r * kK) + 5U] = 2.0F;
    x_bf16[(r * kK) + 5U] = float_to_bf16(2.0F);
  }
  const Buffer x_f32_dev(x_f32);
  const Buffer x_bf16_dev(x_bf16);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const bool bf16_in : {false, true}) {
    const std::uint64_t scratch_bytes =
        decode::DequantGemmScratch(kK, kNOut, kM, bf16_in, /*permuted=*/true);
    const Buffer scratch(scratch_bytes);
    const Buffer y_dev(kM * kNOut * sizeof(float));
    const auto st = decode::RunDequantGemm({.weight = bad_w,
                                            .first = 0,
                                            .outputs = kNOut,
                                            .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                            .rows = kM,
                                            .x_stride = kK,
                                            .y = y_dev.as<float>(),
                                            .y_stride = kNOut,
                                            .scratch = scratch.as<void>(),
                                            .scratch_bytes = scratch_bytes,
                                            .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                           blas, nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_dev.Get<float>();
    for (std::uint64_t col = 0; col < kNOut; ++col) {
      ASSERT_NEAR(got[col], 2.0F, 1e-3F) << "RunDequantGemm bf16_in=" << bf16_in << " col=" << col;
    }
  }

  // Also directly exercise TryLaunchAffineSm86Int8Pipe (QuantizeAffineSm86Int8Kernel)
  // on sm_80..89 for both F32 and BF16 inputs.
  const auto op = decode::OperandOf(bad_w);
  ASSERT_TRUE(op.has_value()) << op.error();
  const std::uint64_t q_bytes = (((kM * kK) + 255U) / 256U) * 256U;
  const std::uint64_t d_bytes = (((kM * (kK / 64U) * sizeof(float)) + 255U) / 256U) * 256U;
  const std::uint64_t sum_bytes = kM * (kK / 64U) * sizeof(float);
  const Buffer int8_scratch(q_bytes + d_bytes + sum_bytes);
  for (const bool bf16_in : {false, true}) {
    const Buffer y_dev(kM * kNOut * sizeof(float));
    decode::Args a;
    a.w = *op;
    a.first = 0U;
    a.outputs = static_cast<std::uint32_t>(kNOut);
    a.rows = static_cast<std::uint32_t>(kM);
    a.x = bf16_in ? nullptr : x_f32_dev.as<float>();
    a.x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr;
    a.x_stride = kK;
    a.y = y_dev.as<float>();
    a.y_stride = kNOut;
    a.prepared = int8_scratch.as<void>();
    if (auto r = decode::TryLaunchAffineSm86Int8Pipe(a, nullptr)) {
      ASSERT_TRUE(r->has_value()) << r->error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t col = 0; col < kNOut; ++col) {
        ASSERT_NEAR(got[col], 2.0F, 5e-2F)
            << "TryLaunchAffineSm86Int8Pipe bf16_in=" << bf16_in << " col=" << col;
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P1: kBf16F32 NVFP4 (split + scale_atoms) and PQ2_0 prefill must not silently
// quantize activations to INT8. Exact dot product [0, 1, ...] . [1024, 1, ...]
// at M=N=512, K=128 must return exact 1.0 on both F32 and BF16 inputs.
TEST_F(DecodeGpuTest, Nvfp4AndPq2Bf16F32OutlierPreservesExactRepresentableSum) {
  constexpr std::uint64_t kM = 512;
  constexpr std::uint64_t kNOut = 512;
  constexpr std::uint64_t kK = 128;

  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };

  std::vector<float> x_f32(kM * kK, 0.0F);
  std::vector<std::uint16_t> x_bf16(kM * kK, 0U);
  for (std::uint64_t r = 0; r < kM; ++r) {
    x_f32[(r * kK) + 0U] = 1024.0F;
    x_f32[(r * kK) + 1U] = 1.0F;
    x_bf16[(r * kK) + 0U] = float_to_bf16(1024.0F);
    x_bf16[(r * kK) + 1U] = float_to_bf16(1.0F);
  }
  const Buffer x_f32_dev(x_f32);
  const Buffer x_bf16_dev(x_bf16);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const DecoderId id :
       {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms, DecoderId::kPq2_0Blocks}) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/false, 1);
    if (id == DecoderId::kPq2_0Blocks) {
      // PQ2_0: 34 bytes/block (2B F16 scale d=1.0 + 32B 2-bit codes: 1->0, 2->+d).
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kData) {
          const std::uint16_t one_f16 = 0x3C00U;
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            std::byte* blk = host.bytes[i].data() + (row * decode::kPq2_0BlockBytes);
            std::memcpy(blk, &one_f16, sizeof(one_f16));
            std::memset(blk + 2U, 0x55, 32U);
            blk[2U] = B(0x59U);  // col 0 = 1 (0), col 1 = 2 (+1.0), cols 2..3 = 1 (0)
          }
        }
      }
    } else {
      // NVFP4: E2M1 code 0 = 0.0, code 2 = 1.0; E4M3FN scale 0x38 = 1.0.
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            host.bytes[i][row * (kK / 2U)] = B(0x20U);  // col 0 = 0, col 1 = 1.0
          }
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0x38U));
        }
      }
    }
    const auto w = Upload(host);

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("decoder={} bf16_in={}", decode::DecoderName(id), bf16_in));
      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kNOut, kM, bf16_in, /*permuted=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_dev(kM * kNOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                              .rows = kM,
                                              .x_stride = kK,
                                              .y = y_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes,
                                              .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_dev.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{255}, kM - 1}) {
        for (std::uint64_t col = 0; col < kNOut; ++col) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + col], 1.0F) << "r=" << r << " col=" << col;
        }
      }

      if (id != DecoderId::kPq2_0Blocks) {
        int major = 0;
        int minor = 0;
        ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0),
                  cudaSuccess);
        const std::uint32_t dev_features =
            execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
        if ((dev_features & execution::kBf16Mma) != 0U &&
            (dev_features & execution::kHwFp4) == 0U) {
          const Buffer y_glu(kM * kNOut * sizeof(float));
          const auto st_glu =
              decode::RunDequantGemmGlu({.gate = w->weight(),
                                         .gate_first = 0,
                                         .up = w->weight(),
                                         .up_first = 0,
                                         .outputs = kNOut,
                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                         .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                         .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                         .rows = kM,
                                         .x_stride = kK,
                                         .y = y_glu.as<float>(),
                                         .y_stride = kNOut,
                                         .scratch = scratch.as<void>(),
                                         .scratch_bytes = scratch_bytes},
                                        nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const float want_glu = static_cast<float>(GluOf(ir::GluKind::kSwiGlu, 1.0, 1.0, 0.0));
          const auto got_glu = y_glu.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{255}, kM - 1}) {
            for (std::uint64_t col = 0; col < kNOut; ++col) {
              ASSERT_NEAR(got_glu[(r * kNOut) + col], want_glu, 1e-6F)
                  << "GLU r=" << r << " col=" << col;
            }
          }
        }
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P2: When a .w8a8 product is selected (require_fp8_inputs=true), RunDequantGemm
// and RunDequantGemmGlu must never silently fall back to W8A16 (e.g. for K=192);
// K=192 with allow_fp8_inputs=false runs W8A16 cleanly, and K=256 with
// require_fp8_inputs=true on kHwFp8 runs true W8A8.
TEST_F(DecodeGpuTest, Fp8DequantGemmAndGluW8A8NeverSilentlyFallbackToW8A16) {
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kM = 65;

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  auto make_outlier_weight = [&](std::uint64_t k) {
    HostWeight host = MakeWeight(DecoderId::kFp8ScaledSplit, k, kNOut, 1, rng_,
                                 /*tensor_scale=*/false, 1, static_cast<std::uint32_t>(kNOut),
                                 static_cast<std::uint32_t>(k));
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          host.bytes[i][(row * k) + 1U] = B(0x38U);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        const float scale = 100.0F;
        for (std::size_t off = 0; off < host.bytes[i].size(); off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &scale, sizeof(scale));
        }
      }
    }
    return Upload(host);
  };

  auto make_outlier_x = [&](std::uint64_t k) {
    std::vector<float> x_host(kM * k, 0.0F);
    for (std::uint64_t r = 0; r < kM; ++r) {
      x_host[(r * k) + 0U] = 10000.0F;
      x_host[(r * k) + 1U] = 0.01F;
    }
    return Buffer(x_host);
  };

  // K=192: require_fp8_inputs=true must refuse (never fall back to W8A16);
  // allow_fp8_inputs=false must succeed with W8A16 (~1.0).
  {
    constexpr std::uint64_t kK = 192;
    const auto w = make_outlier_weight(kK);
    auto fp8_w = w->weight();
    fp8_w.format.params.fp8_inputs = true;
    const Buffer x_dev = make_outlier_x(kK);
    const std::uint64_t scratch_bytes =
        decode::DequantGemmScratch(kK, kNOut, kM, /*bf16_input=*/false, /*permuted=*/false);
    const Buffer scratch(scratch_bytes);
    const Buffer y_dev(kM * kNOut * sizeof(float));

    const auto st_req = decode::RunDequantGemm({.weight = fp8_w,
                                                .first = 0,
                                                .outputs = kNOut,
                                                .x = x_dev.as<float>(),
                                                .rows = kM,
                                                .x_stride = kK,
                                                .y = y_dev.as<float>(),
                                                .y_stride = kNOut,
                                                .scratch = scratch.as<void>(),
                                                .scratch_bytes = scratch_bytes,
                                                .allow_fp8_inputs = true,
                                                .require_fp8_inputs = true},
                                               blas, nullptr);
    EXPECT_FALSE(st_req.has_value());

    const auto st_glu_req = decode::RunDequantGemmGlu({.gate = fp8_w,
                                                       .gate_first = 0,
                                                       .up = fp8_w,
                                                       .up_first = 0,
                                                       .outputs = kNOut,
                                                       .glu = {.kind = ir::GluKind::kSwiGlu},
                                                       .x = x_dev.as<float>(),
                                                       .rows = kM,
                                                       .x_stride = kK,
                                                       .y = y_dev.as<float>(),
                                                       .y_stride = kNOut,
                                                       .scratch = scratch.as<void>(),
                                                       .scratch_bytes = scratch_bytes,
                                                       .allow_fp8_inputs = true,
                                                       .require_fp8_inputs = true},
                                                      nullptr);
    EXPECT_FALSE(st_glu_req.has_value());

    const auto st_w8a16 = decode::RunDequantGemm({.weight = fp8_w,
                                                  .first = 0,
                                                  .outputs = kNOut,
                                                  .x = x_dev.as<float>(),
                                                  .rows = kM,
                                                  .x_stride = kK,
                                                  .y = y_dev.as<float>(),
                                                  .y_stride = kNOut,
                                                  .scratch = scratch.as<void>(),
                                                  .scratch_bytes = scratch_bytes,
                                                  .allow_fp8_inputs = false,
                                                  .require_fp8_inputs = false},
                                                 blas, nullptr);
    ASSERT_TRUE(st_w8a16.has_value()) << st_w8a16.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_dev.Get<float>();
    for (std::uint64_t col = 0; col < kNOut; ++col) {
      ASSERT_NEAR(got[col], 1.0F, 0.1F) << "K=192 W8A16 GEMM col " << col;
    }

    const auto st_glu_w8a16 = decode::RunDequantGemmGlu({.gate = fp8_w,
                                                         .gate_first = 0,
                                                         .up = fp8_w,
                                                         .up_first = 0,
                                                         .outputs = kNOut,
                                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                                         .x = x_dev.as<float>(),
                                                         .rows = kM,
                                                         .x_stride = kK,
                                                         .y = y_dev.as<float>(),
                                                         .y_stride = kNOut,
                                                         .scratch = scratch.as<void>(),
                                                         .scratch_bytes = scratch_bytes,
                                                         .allow_fp8_inputs = false,
                                                         .require_fp8_inputs = false},
                                                        nullptr);
    ASSERT_TRUE(st_glu_w8a16.has_value()) << st_glu_w8a16.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const float want_glu = static_cast<float>(GluOf(ir::GluKind::kSwiGlu, 1.0, 1.0, 0.0));
    const auto got_glu = y_dev.Get<float>();
    for (std::uint64_t col = 0; col < kNOut; ++col) {
      ASSERT_NEAR(got_glu[col], want_glu, 0.1F) << "K=192 W8A16 GLU col " << col;
    }
  }

  // K=256 on kHwFp8 with W8A8 image: require_fp8_inputs=true runs true W8A8 (0.0).
  if (decode::Fp8MmaImageSupported()) {
    constexpr std::uint64_t kK = 256;
    const auto w = make_outlier_weight(kK);
    auto fp8_w = w->weight();
    fp8_w.format.params.fp8_inputs = true;
    const Buffer x_dev = make_outlier_x(kK);
    const std::uint64_t scratch_bytes =
        decode::DequantGemmScratch(kK, kNOut, kM, /*bf16_input=*/false, /*permuted=*/false);
    const Buffer scratch(scratch_bytes);
    const Buffer y_dev(kM * kNOut * sizeof(float));

    const auto st_w8a8 = decode::RunDequantGemm({.weight = fp8_w,
                                                 .first = 0,
                                                 .outputs = kNOut,
                                                 .x = x_dev.as<float>(),
                                                 .rows = kM,
                                                 .x_stride = kK,
                                                 .y = y_dev.as<float>(),
                                                 .y_stride = kNOut,
                                                 .scratch = scratch.as<void>(),
                                                 .scratch_bytes = scratch_bytes,
                                                 .allow_fp8_inputs = true,
                                                 .require_fp8_inputs = true},
                                                blas, nullptr);
    ASSERT_TRUE(st_w8a8.has_value()) << st_w8a8.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_dev.Get<float>();
    for (std::uint64_t col = 0; col < kNOut; ++col) {
      ASSERT_FLOAT_EQ(got[col], 0.0F) << "K=256 W8A8 GEMM col " << col;
    }

    const auto st_glu_w8a8 = decode::RunDequantGemmGlu({.gate = fp8_w,
                                                        .gate_first = 0,
                                                        .up = fp8_w,
                                                        .up_first = 0,
                                                        .outputs = kNOut,
                                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                                        .x = x_dev.as<float>(),
                                                        .rows = kM,
                                                        .x_stride = kK,
                                                        .y = y_dev.as<float>(),
                                                        .y_stride = kNOut,
                                                        .scratch = scratch.as<void>(),
                                                        .scratch_bytes = scratch_bytes,
                                                        .allow_fp8_inputs = true,
                                                        .require_fp8_inputs = true},
                                                       nullptr);
    ASSERT_TRUE(st_glu_w8a8.has_value()) << st_glu_w8a8.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_glu = y_dev.Get<float>();
    for (std::uint64_t col = 0; col < kNOut; ++col) {
      ASSERT_FLOAT_EQ(got_glu[col], 0.0F) << "K=256 W8A8 GLU col " << col;
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// P1: NVFP4 BF16 dense & GLU kernels must apply tensor_scale before BF16 weight
// rounding (matching DequantNvfp4PackedKernel bit-for-bit):
// 1. Finite 2^126 overflow case at rows 31, 32, and 512 (unscaled accumulation
//    overflows FP32 to +inf, while pre-rounded scaling stays finite 2^126).
// 2. Exact 0.0078125 cancellation case (1.5 - 1.0 - 0.5 with ts = 1 + 2^-8):
//    post-accumulation or BF16-pre-rounded scale yields 0.0 instead of 0.0078125.
TEST_F(DecodeGpuTest, Nvfp4Bf16TensorScaleAppliedBeforeRoundingAndAccumulation) {
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kK = 128;

  auto float_to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };

  auto set_nvfp4_uniform_row = [&](HostWeight& host, std::uint8_t byte0, std::uint8_t byte1,
                                   std::uint8_t scale_byte, float ts) {
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(0));
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          host.bytes[i][(row * (kK / 2U)) + 0U] = B(byte0);
          host.bytes[i][(row * (kK / 2U)) + 1U] = B(byte1);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), B(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        ASSERT_GE(host.bytes[i].size(), sizeof(float));
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
  };

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  const bool run_glu =
      (dev_features & execution::kBf16Mma) != 0U && (dev_features & execution::kHwFp4) == 0U;

  // Case 1: Finite 2^126 overflow case at rows 31, 32, and 512.
  // X[r, 0..3] = 2^126, gate E2M1 = 4.0 (nibble 6) at k=0..3, sb=1.0 (0x38), ts=2^-4:
  //   unscaled = 4 * (2^126 * 4.0) = +inf; pre-scaled = 4 * (2^126 * 0.25) = 2^126.
  // up E2M1 = 1.0 (nibble 2) at k=0, sb=1.0 (0x38), ts=2^-126:
  //   pre-scaled = 2^126 * 2^-126 = 1.0 => SwiGLU(2^126, 1.0) = 2^126.
  const float kTwo126 = std::ldexp(1.0F, 126);
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    HostWeight gate_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_uniform_row(gate_host, 0x66U, 0x66U, 0x38U, std::ldexp(1.0F, -4));
    const auto w_gate = Upload(gate_host);

    HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_uniform_row(up_host, 0x02U, 0x00U, 0x38U, std::ldexp(1.0F, -126));
    const auto w_up = Upload(up_host);

    for (const std::uint64_t rows : {std::uint64_t{31}, std::uint64_t{32}, std::uint64_t{512}}) {
      std::vector<float> x_f32(rows * kK, 0.0F);
      std::vector<std::uint16_t> x_bf16(rows * kK, 0U);
      const std::uint16_t two126_bf16 = float_to_bf16(kTwo126);
      for (std::uint64_t r = 0; r < rows; ++r) {
        for (std::uint64_t k = 0; k < 4U; ++k) {
          x_f32[(r * kK) + k] = kTwo126;
          x_bf16[(r * kK) + k] = two126_bf16;
        }
      }
      const Buffer x_f32_dev(x_f32);
      const Buffer x_bf16_dev(x_bf16);

      for (const bool bf16_in : {false, true}) {
        SCOPED_TRACE(std::format("overflow decoder={} rows={} bf16_in={}", decode::DecoderName(id),
                                 rows, bf16_in));
        const std::uint64_t scratch_bytes =
            decode::DequantGemmScratch(kK, kNOut, rows, bf16_in, /*permuted=*/false);
        const Buffer scratch(scratch_bytes);
        const Buffer y_dev(rows * kNOut * sizeof(float));
        const auto st =
            decode::RunDequantGemm({.weight = w_gate->weight(),
                                    .first = 0,
                                    .outputs = kNOut,
                                    .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                    .rows = rows,
                                    .x_stride = kK,
                                    .y = y_dev.as<float>(),
                                    .y_stride = kNOut,
                                    .scratch = scratch.as<void>(),
                                    .scratch_bytes = scratch_bytes,
                                    .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                   blas, nullptr);
        ASSERT_TRUE(st.has_value()) << st.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got = y_dev.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
          for (std::uint64_t col = 0; col < kNOut; ++col) {
            ASSERT_TRUE(std::isfinite(got[(r * kNOut) + col])) << "r=" << r << " col=" << col;
            ASSERT_FLOAT_EQ(got[(r * kNOut) + col], kTwo126) << "r=" << r << " col=" << col;
          }
        }

        if (run_glu) {
          const Buffer y_glu(rows * kNOut * sizeof(float));
          const auto st_glu =
              decode::RunDequantGemmGlu({.gate = w_gate->weight(),
                                         .gate_first = 0,
                                         .up = w_up->weight(),
                                         .up_first = 0,
                                         .outputs = kNOut,
                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                         .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                         .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                         .rows = rows,
                                         .x_stride = kK,
                                         .y = y_glu.as<float>(),
                                         .y_stride = kNOut,
                                         .scratch = scratch.as<void>(),
                                         .scratch_bytes = scratch_bytes},
                                        nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got_glu = y_glu.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
            for (std::uint64_t col = 0; col < kNOut; ++col) {
              ASSERT_TRUE(std::isfinite(got_glu[(r * kNOut) + col]))
                  << "glu r=" << r << " col=" << col;
              ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], kTwo126)
                  << "glu r=" << r << " col=" << col;
            }
          }
        }
      }
    }
  }

  // Case 2: Exact 0.0078125 cancellation case.
  // k=0: +1.5 (nibble 3), k=1: -1.0 (nibble 0xA), k=2: -0.5 (nibble 0x9), sb=1.0 (0x38),
  // ts = 1.0 + 2^-8 = 1.00390625:
  //   bf16(1.5 * ts) + bf16(-1.0 * ts) + bf16(-0.5 * ts) = 1.5078125 - 1.0 - 0.5 = 0.0078125.
  // For GLU: gate has k=3: +1.0 (nibble 2) with X[r,3]=64.0 (silu(64)=64), up has the
  // cancellation weight => SwiGLU(64.0, 0.0078125) = 0.5.
  constexpr float kWantCancel = 0.0078125F;
  constexpr std::uint64_t kCancelRows = 64;
  std::vector<float> xc_f32(kCancelRows * kK, 0.0F);
  std::vector<std::uint16_t> xc_bf16(kCancelRows * kK, 0U);
  for (std::uint64_t r = 0; r < kCancelRows; ++r) {
    xc_f32[(r * kK) + 0U] = 1.0F;
    xc_f32[(r * kK) + 1U] = 1.0F;
    xc_f32[(r * kK) + 2U] = 1.0F;
    xc_f32[(r * kK) + 3U] = 64.0F;
    xc_bf16[(r * kK) + 0U] = float_to_bf16(1.0F);
    xc_bf16[(r * kK) + 1U] = float_to_bf16(1.0F);
    xc_bf16[(r * kK) + 2U] = float_to_bf16(1.0F);
    xc_bf16[(r * kK) + 3U] = float_to_bf16(64.0F);
  }
  const Buffer xc_f32_dev(xc_f32);
  const Buffer xc_bf16_dev(xc_bf16);

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    HostWeight cancel_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_uniform_row(cancel_host, 0xA3U, 0x09U, 0x38U, 1.0F + std::ldexp(1.0F, -8));
    const auto w_cancel = Upload(cancel_host);

    HostWeight gate_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_uniform_row(gate_host, 0x00U, 0x20U, 0x38U, 1.0F);
    const auto w_gate = Upload(gate_host);

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("cancel decoder={} bf16_in={}", decode::DecoderName(id), bf16_in));
      const std::uint64_t scratch_bytes =
          decode::DequantGemmScratch(kK, kNOut, kCancelRows, bf16_in, /*permuted=*/false);
      const Buffer scratch(scratch_bytes);
      const Buffer y_dev(kCancelRows * kNOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w_cancel->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : xc_f32_dev.as<float>(),
                                              .rows = kCancelRows,
                                              .x_stride = kK,
                                              .y = y_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes,
                                              .x_bf16 = bf16_in ? xc_bf16_dev.as<void>() : nullptr},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = y_dev.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kCancelRows - 1}) {
        for (std::uint64_t col = 0; col < kNOut; ++col) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + col], kWantCancel) << "r=" << r << " col=" << col;
        }
      }

      if (run_glu) {
        const Buffer y_glu(kCancelRows * kNOut * sizeof(float));
        const auto st_glu =
            decode::RunDequantGemmGlu({.gate = w_gate->weight(),
                                       .gate_first = 0,
                                       .up = w_cancel->weight(),
                                       .up_first = 0,
                                       .outputs = kNOut,
                                       .glu = {.kind = ir::GluKind::kSwiGlu},
                                       .x = bf16_in ? nullptr : xc_f32_dev.as<float>(),
                                       .x_bf16 = bf16_in ? xc_bf16_dev.as<void>() : nullptr,
                                       .rows = kCancelRows,
                                       .x_stride = kK,
                                       .y = y_glu.as<float>(),
                                       .y_stride = kNOut,
                                       .scratch = scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes},
                                      nullptr);
        ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_glu = y_glu.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, kCancelRows - 1}) {
          for (std::uint64_t col = 0; col < kNOut; ++col) {
            ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], 64.0F * kWantCancel)
                << "glu r=" << r << " col=" << col;
          }
        }
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for FP8-weight BF16-activation path (allow_fp8_inputs=false):
// activations [2^20, 2^-20] and decoded weights [0, 2^20] must preserve full BF16
// dynamic range (no FP16 rescaling underflow) and return exact 1.0F (plain) and
// exact SiLU(1.0F) * 1.0F (fused GLU) for both F32 and BF16 inputs.
TEST_F(DecodeGpuTest, Fp8Bf16ActivationsPreserveFullBf16Range) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "BF16 MMA requires sm_80+";
  }

  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kTestRows = 64;
  const float kTwo20 = std::ldexp(1.0F, 20);
  const float kTwoNeg20 = std::ldexp(1.0F, -20);
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };

  std::vector<float> x_f32(kTestRows * kK, 0.0F);
  std::vector<std::uint16_t> x_bf16(kTestRows * kK, 0U);
  for (std::uint64_t r = 0; r < kTestRows; ++r) {
    x_f32[(r * kK) + 0U] = kTwo20;
    x_f32[(r * kK) + 1U] = kTwoNeg20;
    x_bf16[(r * kK) + 0U] = float_to_bf16(kTwo20);
    x_bf16[(r * kK) + 1U] = float_to_bf16(kTwoNeg20);
  }
  const Buffer x_f32_dev(x_f32);
  const Buffer x_bf16_dev(x_bf16);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  for (const bool per_tensor : {false, true}) {
    HostWeight w_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
    if (per_tensor) {
      w_host.format.params.block_rows = kNOut;
      w_host.format.params.block_cols = kK;
    }
    for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
      if (w_host.roles[i] == PartRole::kCodes) {
        std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          // E4M3FN: k=0 -> 0.0 (0x00), k=1 -> 1.0 (0x38).
          w_host.bytes[i][(row * kK) + 1U] = std::byte{0x38};
        }
      } else if (w_host.roles[i] == PartRole::kBlockScales) {
        if (per_tensor) {
          w_host.bytes[i].resize(sizeof(float));
        }
        for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(w_host.bytes[i].data() + off, &kTwo20, sizeof(float));
        }
      }
    }
    const auto w_dev = Upload(w_host);

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("per_tensor={} bf16_in={}", per_tensor, bf16_in));
      const std::uint64_t scratch_bytes =
          bf16_in ? 0U : ((((kTestRows * kK * 2U) + 255U) / 256U) * 256U);
      const Buffer scratch(std::max<std::uint64_t>(scratch_bytes, 256U));
      const Buffer y_dev(kTestRows * kNOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w_dev->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                              .rows = kTestRows,
                                              .x_stride = kK,
                                              .y = y_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes,
                                              .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                              .allow_fp8_inputs = false},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kTestRows - 1}) {
        for (std::uint64_t col = 0; col < kNOut; ++col) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + col], 1.0F) << "r=" << r << " col=" << col;
        }
      }

      const Buffer y_glu(kTestRows * kNOut * sizeof(float));
      const auto st_glu =
          decode::RunDequantGemmGlu({.gate = w_dev->weight(),
                                     .gate_first = 0,
                                     .up = w_dev->weight(),
                                     .up_first = 0,
                                     .outputs = kNOut,
                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                     .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                     .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                     .rows = kTestRows,
                                     .x_stride = kK,
                                     .y = y_glu.as<float>(),
                                     .y_stride = kNOut,
                                     .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .allow_fp8_inputs = false},
                                    nullptr);
      ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const float want_glu = 1.0F / (1.0F + std::exp(-1.0F));
      const auto got_glu = y_glu.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kTestRows - 1}) {
        for (std::uint64_t col = 0; col < kNOut; ++col) {
          ASSERT_NEAR(got_glu[(r * kNOut) + col], want_glu, 1e-5F)
              << "glu r=" << r << " col=" << col;
        }
      }
    }
  }
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for NVFP4 scale ordering: (e2m1 * block_scale) * tensor_scale.
// 1) E2M1=0.5, block_scale=128, tensor_scale=2^121 with unit input must return
//    exact finite 2^127 (not NaN from 128 * 2^121 = +inf) at 32, 64, 256, 512 rows.
// 2) Ordinary-scale case (E2M1=1.5, block_scale=1.125, tensor_scale=0x3f817b43)
//    must return exact 1.7109375F (not 1.703125F), matching DequantNvfp4PackedKernel.
TEST_F(DecodeGpuTest, Nvfp4BlockScaleAppliedBeforeTensorScale) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "NVFP4 BF16 dequant GEMM requires sm_80+";
  }
  const bool run_glu = (dev_features & execution::kHwFp4) == 0U;

  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kNOut = 128;
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };
  const auto set_nvfp4_col0 = [&](HostWeight& host, std::uint8_t byte0, std::uint8_t scale_byte,
                                  float ts) {
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          host.bytes[i][row * (kK / 2U)] = static_cast<std::byte>(byte0);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        ASSERT_GE(host.bytes[i].size(), sizeof(float));
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
  };

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  // Case 1: E2M1=0.5 (nibble 1), block_scale=128 (0x70), tensor_scale=2^121 -> exact 2^127.
  const float kTwo121 = std::ldexp(1.0F, 121);
  const float kTwo127 = std::ldexp(1.0F, 127);
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_col0(w_host, 0x01U, 0x70U, kTwo121);
    const auto w_dev = Upload(w_host);

    // Up weight for GLU: E2M1=1.0 (nibble 2), block_scale=1.0 (0x38), ts=2^-127 =>
    // SiLU(2^127) * 2^-127 = 1.0F (finite, exercises gate's 0.5*128*2^121 path).
    HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_col0(up_host, 0x02U, 0x38U, std::ldexp(1.0F, -127));
    const auto up_dev = Upload(up_host);

    for (const std::uint64_t rows :
         {std::uint64_t{32}, std::uint64_t{64}, std::uint64_t{256}, std::uint64_t{512}}) {
      std::vector<float> x_f32(rows * kK, 0.0F);
      std::vector<std::uint16_t> x_bf16(rows * kK, 0U);
      const std::uint16_t one_bf16 = float_to_bf16(1.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_f32[r * kK] = 1.0F;
        x_bf16[r * kK] = one_bf16;
      }
      const Buffer x_f32_dev(x_f32);
      const Buffer x_bf16_dev(x_bf16);

      for (const bool bf16_in : {false, true}) {
        SCOPED_TRACE(std::format("scale_order_2_127 decoder={} rows={} bf16_in={}",
                                 decode::DecoderName(id), rows, bf16_in));
        const std::uint64_t scratch_bytes =
            decode::DequantGemmScratch(kK, kNOut, rows, bf16_in, /*permuted=*/false);
        const Buffer scratch(scratch_bytes);
        const Buffer y_dev(rows * kNOut * sizeof(float));
        const auto st =
            decode::RunDequantGemm({.weight = w_dev->weight(),
                                    .first = 0,
                                    .outputs = kNOut,
                                    .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                    .rows = rows,
                                    .x_stride = kK,
                                    .y = y_dev.as<float>(),
                                    .y_stride = kNOut,
                                    .scratch = scratch.as<void>(),
                                    .scratch_bytes = scratch_bytes,
                                    .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                   blas, nullptr);
        ASSERT_TRUE(st.has_value()) << st.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
          for (std::uint64_t col = 0; col < kNOut; ++col) {
            ASSERT_TRUE(std::isfinite(got[(r * kNOut) + col])) << "r=" << r << " col=" << col;
            ASSERT_FLOAT_EQ(got[(r * kNOut) + col], kTwo127) << "r=" << r << " col=" << col;
          }
        }

        if (run_glu) {
          const Buffer y_glu(rows * kNOut * sizeof(float));
          const auto st_glu =
              decode::RunDequantGemmGlu({.gate = w_dev->weight(),
                                         .gate_first = 0,
                                         .up = up_dev->weight(),
                                         .up_first = 0,
                                         .outputs = kNOut,
                                         .glu = {.kind = ir::GluKind::kSwiGlu},
                                         .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                         .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                         .rows = rows,
                                         .x_stride = kK,
                                         .y = y_glu.as<float>(),
                                         .y_stride = kNOut,
                                         .scratch = scratch.as<void>(),
                                         .scratch_bytes = scratch_bytes},
                                        nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got_glu = y_glu.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
            for (std::uint64_t col = 0; col < kNOut; ++col) {
              ASSERT_TRUE(std::isfinite(got_glu[(r * kNOut) + col]))
                  << "glu r=" << r << " col=" << col;
              ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], 1.0F) << "glu r=" << r << " col=" << col;
            }
          }
        }
      }
    }
  }

  // Case 2: Ordinary-scale rounding parity with DequantNvfp4PackedKernel.
  // E2M1=1.5 (nibble 3), block_scale=1.125 (0x39), tensor_scale=0x3f817b43:
  //   bf16((1.5 * 1.125) * ts) == 1.7109375F (whereas bf16(1.5 * (1.125 * ts)) == 1.703125F).
  constexpr float kWantOrdinary = 1.7109375F;
  const float kOrdinaryTs = std::bit_cast<float>(0x3f817b43U);
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    set_nvfp4_col0(w_host, 0x03U, 0x39U, kOrdinaryTs);
    const auto w_dev = Upload(w_host);

    // Test rows=17 (DequantNvfp4PackedKernel + cuBLAS) and rows=32, 64 (fused pipe).
    for (const std::uint64_t rows : {std::uint64_t{17}, std::uint64_t{32}, std::uint64_t{64}}) {
      std::vector<float> x_f32(rows * kK, 0.0F);
      std::vector<std::uint16_t> x_bf16(rows * kK, 0U);
      const std::uint16_t one_bf16 = float_to_bf16(1.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_f32[r * kK] = 1.0F;
        x_bf16[r * kK] = one_bf16;
      }
      const Buffer x_f32_dev(x_f32);
      const Buffer x_bf16_dev(x_bf16);

      for (const bool bf16_in : {false, true}) {
        SCOPED_TRACE(std::format("ordinary_rounding decoder={} rows={} bf16_in={}",
                                 decode::DecoderName(id), rows, bf16_in));
        const std::uint64_t scratch_bytes =
            decode::DequantGemmScratch(kK, kNOut, rows, bf16_in, /*permuted=*/false);
        const Buffer scratch(scratch_bytes);
        const Buffer y_dev(rows * kNOut * sizeof(float));
        const auto st =
            decode::RunDequantGemm({.weight = w_dev->weight(),
                                    .first = 0,
                                    .outputs = kNOut,
                                    .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                    .rows = rows,
                                    .x_stride = kK,
                                    .y = y_dev.as<float>(),
                                    .y_stride = kNOut,
                                    .scratch = scratch.as<void>(),
                                    .scratch_bytes = scratch_bytes,
                                    .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr},
                                   blas, nullptr);
        ASSERT_TRUE(st.has_value()) << st.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
          for (std::uint64_t col = 0; col < kNOut; ++col) {
            ASSERT_FLOAT_EQ(got[(r * kNOut) + col], kWantOrdinary) << "r=" << r << " col=" << col;
          }
        }
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for FP8 weight-scale application before BF16 MMA accumulation:
// E4M3 = 256 (0x78) with weight scale 2^-8 (= exact weight 1.0) and activation
// 2^120 must accumulate 1.0 * 2^120 = exact 2^120 (not 256 * 2^120 = +Inf before
// epilogue rescaling) across per-tensor and 128x128 block scales, dense GEMM
// (RunDequantGemm + RunMatrix), fused SwiGLU, and F32 + BF16 inputs.
TEST_F(DecodeGpuTest, Fp8WeightScaleAppliedBeforeAccumulationPreventsOverflow) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "BF16 MMA requires sm_80+";
  }

  constexpr std::uint64_t kM = 512;
  constexpr std::uint64_t kNOut = 512;
  constexpr std::uint64_t kK = 256;
  const float kScale = std::ldexp(1.0F, -8);
  const float kAct = std::ldexp(1.0F, 120);
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };

  // x[r, 0] = 2^120, x[r, 1] = 1.0F, rest 0.0F.
  std::vector<float> x_f32(kM * kK, 0.0F);
  std::vector<std::uint16_t> x_bf16(kM * kK, 0U);
  const std::uint16_t kActBf16 = float_to_bf16(kAct);
  const std::uint16_t kOneBf16 = float_to_bf16(1.0F);
  for (std::uint64_t r = 0; r < kM; ++r) {
    x_f32[(r * kK) + 0U] = kAct;
    x_f32[(r * kK) + 1U] = 1.0F;
    x_bf16[(r * kK) + 0U] = kActBf16;
    x_bf16[(r * kK) + 1U] = kOneBf16;
  }
  const Buffer x_f32_dev(x_f32);
  const Buffer x_bf16_dev(x_bf16);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  auto make_fp8_weight = [&](bool per_tensor, std::uint64_t active_k) {
    HostWeight w_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
    if (per_tensor) {
      w_host.format.params.block_rows = kNOut;
      w_host.format.params.block_cols = kK;
    }
    for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
      if (w_host.roles[i] == PartRole::kCodes) {
        std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          // E4M3FN 0x78 = 256.0; 256.0 * 2^-8 = 1.0 exactly.
          w_host.bytes[i][(row * kK) + active_k] = std::byte{0x78};
        }
      } else if (w_host.roles[i] == PartRole::kBlockScales) {
        if (per_tensor) {
          w_host.bytes[i].resize(sizeof(float));
        }
        for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(w_host.bytes[i].data() + off, &kScale, sizeof(float));
        }
      }
    }
    return Upload(w_host);
  };

  for (const bool per_tensor : {false, true}) {
    const auto w_k0 = make_fp8_weight(per_tensor, 0U);
    const auto w_k1 = make_fp8_weight(per_tensor, 1U);

    // Also exercise Fp8Sm86DensePipeKernel (RunMatrix) on sm_86.
    {
      SCOPED_TRACE(std::format("RunMatrix per_tensor={}", per_tensor));
      const Buffer y_mat(kM * kNOut * sizeof(float));
      const auto st_mat = decode::RunMatrix({.weight = w_k0->weight(),
                                             .first = 0,
                                             .outputs = kNOut,
                                             .x = x_f32_dev.as<float>(),
                                             .rows = kM,
                                             .x_stride = kK,
                                             .y = y_mat.as<float>(),
                                             .y_stride = kNOut},
                                            decode::MatrixPath::kMma, nullptr);
      ASSERT_TRUE(st_mat.has_value()) << st_mat.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_mat = y_mat.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
        for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
          ASSERT_FLOAT_EQ(got_mat[(r * kNOut) + col], kAct) << "r=" << r << " col=" << col;
        }
      }
    }

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("per_tensor={} bf16_in={}", per_tensor, bf16_in));
      const std::uint64_t scratch_bytes = bf16_in ? 0U : ((((kM * kK * 2U) + 255U) / 256U) * 256U);
      const Buffer scratch(std::max<std::uint64_t>(scratch_bytes, 256U));
      const Buffer y_dev(kM * kNOut * sizeof(float));
      const auto st = decode::RunDequantGemm({.weight = w_k0->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                              .rows = kM,
                                              .x_stride = kK,
                                              .y = y_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                              .scratch_bytes = scratch_bytes,
                                              .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                              .allow_fp8_inputs = false},
                                             blas, nullptr);
      ASSERT_TRUE(st.has_value()) << st.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
        for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + col], kAct) << "r=" << r << " col=" << col;
        }
      }

      // Fused SwiGLU: gate = 2^120 (via k=0), up = 1.0 (via k=1) -> SiLU(2^120) * 1.0 = 2^120.
      const Buffer y_glu(kM * kNOut * sizeof(float));
      const auto st_glu =
          decode::RunDequantGemmGlu({.gate = w_k0->weight(),
                                     .gate_first = 0,
                                     .up = w_k1->weight(),
                                     .up_first = 0,
                                     .outputs = kNOut,
                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                     .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                     .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                     .rows = kM,
                                     .x_stride = kK,
                                     .y = y_glu.as<float>(),
                                     .y_stride = kNOut,
                                     .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .allow_fp8_inputs = false},
                                    nullptr);
      ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_glu = y_glu.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
        for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
          ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], kAct) << "glu r=" << r << " col=" << col;
        }
      }

      // Symmetric SwiGLU: gate = 1.0 (via k=1), up = 2^120 (via k=0) -> SiLU(1.0) * 2^120.
      const Buffer y_glu_sym(kM * kNOut * sizeof(float));
      const auto st_glu_sym =
          decode::RunDequantGemmGlu({.gate = w_k1->weight(),
                                     .gate_first = 0,
                                     .up = w_k0->weight(),
                                     .up_first = 0,
                                     .outputs = kNOut,
                                     .glu = {.kind = ir::GluKind::kSwiGlu},
                                     .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                     .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                     .rows = kM,
                                     .x_stride = kK,
                                     .y = y_glu_sym.as<float>(),
                                     .y_stride = kNOut,
                                     .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                     .scratch_bytes = scratch_bytes,
                                     .allow_fp8_inputs = false},
                                    nullptr);
      ASSERT_TRUE(st_glu_sym.has_value()) << st_glu_sym.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const float want_sym = (1.0F / (1.0F + std::exp(-1.0F))) * kAct;
      const auto got_glu_sym = y_glu_sym.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
        for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
          ASSERT_NEAR(got_glu_sym[(r * kNOut) + col], want_sym, want_sym * 1e-5F)
              << "glu_sym r=" << r << " col=" << col;
        }
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for P2 #3: BF16-stored inputs on kHwFp8 (sm_89) with declared
// W8A8 FP8 enabled must preserve exact W8A8 arithmetic and match F32-stored W8A8
// results for both dense GEMM and fused SwiGLU.
TEST_F(DecodeGpuTest, Fp8W8A8Bf16InputMatchesF32Input) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kHwFp8) == 0U || !decode::Fp8MmaImageSupported()) {
    GTEST_SKIP() << "FP8 W8A8 MMA requires kHwFp8 (sm_89+) image";
  }

  constexpr std::uint64_t kM = 64;
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kK = 256;
  const float kTwo20 = std::ldexp(1.0F, 20);
  const float kTwoNeg20 = std::ldexp(1.0F, -20);
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };
  const auto bf16_to_float = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };

  // Discriminating input [2^20, 2^-20]: W8A8 quantizes 2^-20 to 0.0 -> dot = 0.0
  // (whereas W8A16 would return 1.0F dense / ~0.731059F SwiGLU).
  std::vector<float> x_disc_f32(kM * kK, 0.0F);
  std::vector<std::uint16_t> x_disc_bf16(kM * kK, 0U);
  for (std::uint64_t r = 0; r < kM; ++r) {
    x_disc_f32[(r * kK) + 0U] = kTwo20;
    x_disc_f32[(r * kK) + 1U] = kTwoNeg20;
    x_disc_bf16[(r * kK) + 0U] = float_to_bf16(kTwo20);
    x_disc_bf16[(r * kK) + 1U] = float_to_bf16(kTwoNeg20);
  }
  const Buffer x_disc_f32_dev(x_disc_f32);
  const Buffer x_disc_bf16_dev(x_disc_bf16);

  // Random BF16-representable input: F32 and BF16 storage must produce bit-exact
  // identical W8A8 outputs.
  std::vector<float> x_rand_f32(kM * kK, 0.0F);
  std::vector<std::uint16_t> x_rand_bf16(kM * kK, 0U);
  std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
  for (std::uint64_t i = 0; i < kM * kK; ++i) {
    const std::uint16_t h = float_to_bf16(dist(rng_));
    x_rand_bf16[i] = h;
    x_rand_f32[i] = bf16_to_float(h);
  }
  const Buffer x_rand_f32_dev(x_rand_f32);
  const Buffer x_rand_bf16_dev(x_rand_bf16);

  HostWeight w_disc_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
  w_disc_host.format.params.fp8_inputs = true;
  for (std::size_t i = 0; i < w_disc_host.roles.size(); ++i) {
    if (w_disc_host.roles[i] == PartRole::kCodes) {
      std::fill(w_disc_host.bytes[i].begin(), w_disc_host.bytes[i].end(), std::byte{0});
      for (std::uint64_t row = 0; row < kNOut; ++row) {
        w_disc_host.bytes[i][(row * kK) + 1U] = std::byte{0x38};  // 1.0
      }
    } else if (w_disc_host.roles[i] == PartRole::kBlockScales) {
      for (std::size_t off = 0; off + sizeof(float) <= w_disc_host.bytes[i].size();
           off += sizeof(float)) {
        std::memcpy(w_disc_host.bytes[i].data() + off, &kTwo20, sizeof(float));
      }
    }
  }
  const auto w_disc = Upload(w_disc_host);

  HostWeight w_rand_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
  w_rand_host.format.params.fp8_inputs = true;
  const auto w_rand = Upload(w_rand_host);

  const std::uint64_t w8a8_scratch =
      ((((kM * kK) + 255U) / 256U) * 256U) + (kM * (kK >> 7U) * sizeof(float));
  const Buffer scratch(w8a8_scratch);

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  // 1. Discriminating case: BF16-stored W8A8 must return 0.0F (not W8A16's 1.0F / 0.731059F).
  {
    const Buffer y_dense(kM * kNOut * sizeof(float));
    const auto st = decode::RunDequantGemm({.weight = w_disc->weight(),
                                            .first = 0,
                                            .outputs = kNOut,
                                            .x = nullptr,
                                            .rows = kM,
                                            .x_stride = kK,
                                            .y = y_dense.as<float>(),
                                            .y_stride = kNOut,
                                            .scratch = scratch.as<void>(),
                                            .scratch_bytes = w8a8_scratch,
                                            .x_bf16 = x_disc_bf16_dev.as<void>(),
                                            .allow_fp8_inputs = true,
                                            .require_fp8_inputs = true},
                                           blas, nullptr);
    ASSERT_TRUE(st.has_value()) << st.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_dense.Get<float>();
    for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
      for (std::uint64_t col = 0; col < kNOut; ++col) {
        ASSERT_FLOAT_EQ(got[(r * kNOut) + col], 0.0F) << "dense r=" << r << " col=" << col;
      }
    }

    const Buffer y_glu(kM * kNOut * sizeof(float));
    const auto st_glu = decode::RunDequantGemmGlu({.gate = w_disc->weight(),
                                                   .gate_first = 0,
                                                   .up = w_disc->weight(),
                                                   .up_first = 0,
                                                   .outputs = kNOut,
                                                   .glu = {.kind = ir::GluKind::kSwiGlu},
                                                   .x = nullptr,
                                                   .x_bf16 = x_disc_bf16_dev.as<void>(),
                                                   .rows = kM,
                                                   .x_stride = kK,
                                                   .y = y_glu.as<float>(),
                                                   .y_stride = kNOut,
                                                   .scratch = scratch.as<void>(),
                                                   .scratch_bytes = w8a8_scratch,
                                                   .allow_fp8_inputs = true,
                                                   .require_fp8_inputs = true},
                                                  nullptr);
    ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_glu = y_glu.Get<float>();
    for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
      for (std::uint64_t col = 0; col < kNOut; ++col) {
        ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], 0.0F) << "glu r=" << r << " col=" << col;
      }
    }
  }

  // 2. Random BF16-representable inputs: BF16-stored W8A8 matches F32-stored W8A8 bit-for-bit.
  {
    const Buffer y_f32(kM * kNOut * sizeof(float));
    const Buffer y_bf16(kM * kNOut * sizeof(float));
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w_rand->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_rand_f32_dev.as<float>(),
                                        .rows = kM,
                                        .x_stride = kK,
                                        .y = y_f32.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = w8a8_scratch,
                                        .allow_fp8_inputs = true,
                                        .require_fp8_inputs = true},
                                       blas, nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunDequantGemm({.weight = w_rand->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = nullptr,
                                        .rows = kM,
                                        .x_stride = kK,
                                        .y = y_bf16.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = w8a8_scratch,
                                        .x_bf16 = x_rand_bf16_dev.as<void>(),
                                        .allow_fp8_inputs = true,
                                        .require_fp8_inputs = true},
                                       blas, nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_f32 = y_f32.Get<float>();
    const auto got_bf16 = y_bf16.Get<float>();
    ASSERT_EQ(got_f32.size(), got_bf16.size());
    for (std::size_t i = 0; i < got_f32.size(); ++i) {
      ASSERT_FLOAT_EQ(got_bf16[i], got_f32[i]) << "dense idx=" << i;
    }

    const Buffer y_glu_f32(kM * kNOut * sizeof(float));
    const Buffer y_glu_bf16(kM * kNOut * sizeof(float));
    ASSERT_TRUE(decode::RunDequantGemmGlu({.gate = w_rand->weight(),
                                           .gate_first = 0,
                                           .up = w_rand->weight(),
                                           .up_first = 0,
                                           .outputs = kNOut,
                                           .glu = {.kind = ir::GluKind::kSwiGlu},
                                           .x = x_rand_f32_dev.as<float>(),
                                           .rows = kM,
                                           .x_stride = kK,
                                           .y = y_glu_f32.as<float>(),
                                           .y_stride = kNOut,
                                           .scratch = scratch.as<void>(),
                                           .scratch_bytes = w8a8_scratch,
                                           .allow_fp8_inputs = true,
                                           .require_fp8_inputs = true},
                                          nullptr)
                    .has_value());
    ASSERT_TRUE(decode::RunDequantGemmGlu({.gate = w_rand->weight(),
                                           .gate_first = 0,
                                           .up = w_rand->weight(),
                                           .up_first = 0,
                                           .outputs = kNOut,
                                           .glu = {.kind = ir::GluKind::kSwiGlu},
                                           .x = nullptr,
                                           .x_bf16 = x_rand_bf16_dev.as<void>(),
                                           .rows = kM,
                                           .x_stride = kK,
                                           .y = y_glu_bf16.as<float>(),
                                           .y_stride = kNOut,
                                           .scratch = scratch.as<void>(),
                                           .scratch_bytes = w8a8_scratch,
                                           .allow_fp8_inputs = true,
                                           .require_fp8_inputs = true},
                                          nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_glu_f32 = y_glu_f32.Get<float>();
    const auto got_glu_bf16 = y_glu_bf16.Get<float>();
    ASSERT_EQ(got_glu_f32.size(), got_glu_bf16.size());
    for (std::size_t i = 0; i < got_glu_f32.size(); ++i) {
      ASSERT_FLOAT_EQ(got_glu_bf16[i], got_glu_f32[i]) << "glu idx=" << i;
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for P1 #1 (re-review): SplitFp8Scale must use raw_exp = exp - 1
// (2^raw_exp <= |sc| < 2^(raw_exp + 1)) so weights are never inflated before
// accumulation. Verifies both:
//   (a) w = 128, sc = 1.0, x = 2^120 -> exact 2^127 (would overflow if doubled)
//   (b) 8-term sum w = 128, sc = 1.25, x = 2^117 -> exact 1.25 * 2^127
// across dense (RunMatrix + RunDequantGemm F32/BF16) and fused SwiGLU
// (RunDequantGemmGlu F32/BF16), for both per-tensor and 128x128 block scales.
TEST_F(DecodeGpuTest, Fp8ScaleSplitPreservesFiniteRange) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "BF16 MMA requires sm_80+";
  }

  constexpr std::uint64_t kM = 512;
  constexpr std::uint64_t kNOut = 512;
  constexpr std::uint64_t kK = 256;
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  struct Case {
    const char* name;
    float scale;
    float act;
    std::uint64_t terms;
    float expected;
  };
  const std::array cases = {
      Case{"w128_sc1_x2p120", 1.0F, std::ldexp(1.0F, 120), 1U, std::ldexp(1.0F, 127)},
      Case{"8term_w128_sc1p25_x2p117", 1.25F, std::ldexp(1.0F, 117), 8U, std::ldexp(1.25F, 127)},
  };

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    constexpr std::uint64_t kUnitK = 16U;
    std::vector<float> x_f32(kM * kK, 0.0F);
    std::vector<std::uint16_t> x_bf16(kM * kK, 0U);
    const std::uint16_t act_bf16 = float_to_bf16(tc.act);
    const std::uint16_t one_bf16 = float_to_bf16(1.0F);
    for (std::uint64_t r = 0; r < kM; ++r) {
      for (std::uint64_t t = 0; t < tc.terms; ++t) {
        x_f32[(r * kK) + t] = tc.act;
        x_bf16[(r * kK) + t] = act_bf16;
      }
      x_f32[(r * kK) + kUnitK] = 1.0F;
      x_bf16[(r * kK) + kUnitK] = one_bf16;
    }
    const Buffer x_f32_dev(x_f32);
    const Buffer x_bf16_dev(x_bf16);

    auto make_weight = [&](bool per_tensor, std::uint64_t first_k, std::uint64_t count,
                           std::byte code, float sc) {
      HostWeight w_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
      if (per_tensor) {
        w_host.format.params.block_rows = kNOut;
        w_host.format.params.block_cols = kK;
      }
      for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
        if (w_host.roles[i] == PartRole::kCodes) {
          std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            for (std::uint64_t t = 0; t < count; ++t) {
              w_host.bytes[i][(row * kK) + first_k + t] = code;
            }
          }
        } else if (w_host.roles[i] == PartRole::kBlockScales) {
          if (per_tensor) {
            w_host.bytes[i].resize(sizeof(float));
          }
          for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(w_host.bytes[i].data() + off, &sc, sizeof(float));
          }
        }
      }
      return Upload(w_host);
    };

    for (const bool per_tensor : {false, true}) {
      // E4M3FN 0x70 = 128.0, 0x38 = 1.0.
      const auto w_big = make_weight(per_tensor, 0U, tc.terms, std::byte{0x70}, tc.scale);
      const auto w_one = make_weight(per_tensor, kUnitK, 1U, std::byte{0x38}, 1.0F);

      {
        SCOPED_TRACE(std::format("RunMatrix per_tensor={}", per_tensor));
        const Buffer y_mat(kM * kNOut * sizeof(float));
        const auto st_mat = decode::RunMatrix({.weight = w_big->weight(),
                                               .first = 0,
                                               .outputs = kNOut,
                                               .x = x_f32_dev.as<float>(),
                                               .rows = kM,
                                               .x_stride = kK,
                                               .y = y_mat.as<float>(),
                                               .y_stride = kNOut},
                                              decode::MatrixPath::kMma, nullptr);
        ASSERT_TRUE(st_mat.has_value()) << st_mat.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_mat = y_mat.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
          for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
            ASSERT_TRUE(std::isfinite(got_mat[(r * kNOut) + col])) << "r=" << r << " col=" << col;
            ASSERT_FLOAT_EQ(got_mat[(r * kNOut) + col], tc.expected) << "r=" << r << " col=" << col;
          }
        }
      }

      for (const bool bf16_in : {false, true}) {
        SCOPED_TRACE(std::format("per_tensor={} bf16_in={}", per_tensor, bf16_in));
        const std::uint64_t scratch_bytes =
            bf16_in ? 0U : ((((kM * kK * 2U) + 255U) / 256U) * 256U);
        const Buffer scratch(std::max<std::uint64_t>(scratch_bytes, 256U));

        const Buffer y_dev(kM * kNOut * sizeof(float));
        const auto st = decode::RunDequantGemm({.weight = w_big->weight(),
                                                .first = 0,
                                                .outputs = kNOut,
                                                .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                                .rows = kM,
                                                .x_stride = kK,
                                                .y = y_dev.as<float>(),
                                                .y_stride = kNOut,
                                                .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                                .scratch_bytes = scratch_bytes,
                                                .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                                .allow_fp8_inputs = false},
                                               blas, nullptr);
        ASSERT_TRUE(st.has_value()) << st.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
          for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
            ASSERT_TRUE(std::isfinite(got[(r * kNOut) + col])) << "r=" << r << " col=" << col;
            ASSERT_FLOAT_EQ(got[(r * kNOut) + col], tc.expected) << "r=" << r << " col=" << col;
          }
        }

        // Fused SwiGLU: gate = tc.expected, up = 1.0 -> SiLU(tc.expected) * 1.0 = tc.expected.
        const Buffer y_glu(kM * kNOut * sizeof(float));
        const auto st_glu =
            decode::RunDequantGemmGlu({.gate = w_big->weight(),
                                       .gate_first = 0,
                                       .up = w_one->weight(),
                                       .up_first = 0,
                                       .outputs = kNOut,
                                       .glu = {.kind = ir::GluKind::kSwiGlu},
                                       .x = bf16_in ? nullptr : x_f32_dev.as<float>(),
                                       .x_bf16 = bf16_in ? x_bf16_dev.as<void>() : nullptr,
                                       .rows = kM,
                                       .x_stride = kK,
                                       .y = y_glu.as<float>(),
                                       .y_stride = kNOut,
                                       .scratch = bf16_in ? nullptr : scratch.as<void>(),
                                       .scratch_bytes = scratch_bytes,
                                       .allow_fp8_inputs = false},
                                      nullptr);
        ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_glu = y_glu.Get<float>();
        for (const std::uint64_t r : {std::uint64_t{0}, kM - 1}) {
          for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
            ASSERT_TRUE(std::isfinite(got_glu[(r * kNOut) + col]))
                << "glu r=" << r << " col=" << col;
            ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], tc.expected)
                << "glu r=" << r << " col=" << col;
          }
        }
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression test for P2 #3 (re-review): through real selection, lowering,
// binding, and execution on Ada (sm_89), dense FP8 W8A8 crossover at 512 rows
// must behave identically for F32 and BF16 input storage: rows 17, 64, 511
// execute W8A16 (returning 1.0F) and row 512 executes W8A8 (returning 0.0F).
TEST_F(DecodeGpuTest, Fp8W8A8AdaCrossoverMatchesAcrossInputStorage) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t arch = static_cast<std::uint32_t>((major * 10) + minor);
  const std::uint32_t dev_features = execution::FeaturesForArch(arch);
  if ((dev_features & execution::kHwFp8) == 0U || (dev_features & execution::kTma) != 0U ||
      !decode::Fp8MmaImageSupported()) {
    GTEST_SKIP() << "Ada FP8 W8A8 crossover test requires sm_89 (kHwFp8 without kTma)";
  }

  namespace kg = llmp::kernels::ggml;
  constexpr std::uint64_t kNOut = 128;
  constexpr std::uint64_t kK = 256;
  const float kTwo20 = std::ldexp(1.0F, 20);
  const float kTwoNeg20 = std::ldexp(1.0F, -20);
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };

  HostWeight w_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
  w_host.format.params.fp8_inputs = true;
  for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
    if (w_host.roles[i] == PartRole::kCodes) {
      std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
      for (std::uint64_t row = 0; row < kNOut; ++row) {
        w_host.bytes[i][(row * kK) + 1U] = std::byte{0x38};  // 1.0
      }
    } else if (w_host.roles[i] == PartRole::kBlockScales) {
      for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
           off += sizeof(float)) {
        std::memcpy(w_host.bytes[i].data() + off, &kTwo20, sizeof(float));
      }
    }
  }
  const auto weight = Upload(w_host);

  auto exec = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(exec->CreateStream());
  const auto native = Checked(exec->Submission(stream));
  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, static_cast<cudaStream_t>(native.handle)), CUBLAS_STATUS_SUCCESS);
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->LaunchWithBlas(0, *exec, stream, {}, blas));
  auto reg = execution::Registry::Create(source->Implementations());
  ASSERT_TRUE(reg.has_value());
  const std::array<std::string_view, 1> fp8_opts{execution::kDeclaredFp8Inputs};

  for (const std::uint64_t rows :
       {std::uint64_t{17}, std::uint64_t{64}, std::uint64_t{127}, std::uint64_t{128}}) {
    const bool expect_w8a8 = rows >= decode::kFp8W8A8MinRows;
    const float expected_val = expect_w8a8 ? 0.0F : 1.0F;

    std::vector<float> x_f32(rows * kK, 0.0F);
    std::vector<std::uint16_t> x_bf16(rows * kK, 0U);
    for (std::uint64_t r = 0; r < rows; ++r) {
      x_f32[(r * kK) + 0U] = kTwo20;
      x_f32[(r * kK) + 1U] = kTwoNeg20;
      x_bf16[(r * kK) + 0U] = float_to_bf16(kTwo20);
      x_bf16[(r * kK) + 1U] = float_to_bf16(kTwoNeg20);
    }
    const Buffer x_f32_dev(x_f32);
    const Buffer x_bf16_dev(x_bf16);

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("rows={} bf16_in={}", rows, bf16_in));
      const Encoding x_enc = bf16_in ? Encoding::kBF16 : Encoding::kF32;
      const ggml_type x_gt = bf16_in ? GGML_TYPE_BF16 : GGML_TYPE_F32;
      const std::array query_ops = {
          execution::OperandFormat{
              .operand = 0,
              .encoding = Encoding::kFp8Scaled,
              .layout = Layout::kSplit,
              .params = {.fp8_inputs = true, .block_rows = 128, .block_cols = 128},
              .ne = {kK, kNOut, 1, 1}},
          execution::OperandFormat{
              .operand = 1, .encoding = x_enc, .layout = Layout::kDense, .ne = {kK, rows, 1, 1}},
          execution::OperandFormat{.operand = execution::kOutputOperand,
                                   .encoding = Encoding::kF32,
                                   .layout = Layout::kDense,
                                   .ne = {kNOut, rows, 1, 1}},
      };
      execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                                   .operands = query_ops,
                                   .rows = rows,
                                   .k = kK,
                                   .n = kNOut,
                                   .arch = arch,
                                   .features = dev_features};
      q.policy.options = fp8_opts;
      const auto cands = execution::Candidates(*reg, q);
      ASSERT_FALSE(cands.empty());
      const auto& chosen = reg->at(cands.front());
      if (expect_w8a8) {
        EXPECT_EQ(chosen.name, "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8");
      } else {
        EXPECT_NE(chosen.name, "llmp.decode.dequant_gemm.fp8_scaled.split.w8a8");
      }

      Buffer y(rows * kNOut * sizeof(float));
      auto arena = Checked(kg::TensorArena::Create(16));
      std::array inputs{SelectedWeight(arena, *weight),
                        SelectedActivation(arena, ir::ShapeOf({kK, rows}), x_enc, x_gt,
                                           bf16_in ? x_bf16_dev.as<void>() : x_f32_dev.as<void>())};
      std::array outputs{SelectedActivation(arena, ir::ShapeOf({kNOut, rows}), Encoding::kF32,
                                            GGML_TYPE_F32, y.as<void>())};
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;

      auto call = source->Lower(chosen, node, inputs, outputs);
      ASSERT_TRUE(call) << Failed(call)->detail;
      const std::uint64_t scratch_bytes = (*call)->scratch_bytes();
      const Buffer scratch_buf(std::max<std::uint64_t>(scratch_bytes, 256U));
      const llmp::kernels::SelectedWorkspace scratch{
          .base =
              scratch_bytes != 0U ? reinterpret_cast<std::uintptr_t>(scratch_buf.as<void>()) : 0U,
          .bytes = scratch_bytes};
      auto bound = (*call)->Bind(chosen, *launch, scratch);
      ASSERT_TRUE(bound) << Failed(bound)->detail;
      ASSERT_TRUE((*bound)->Run(native));
      ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

      const auto got = y.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
        for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + col], expected_val)
              << "chosen=" << chosen.name << " r=" << r << " col=" << col;
        }
      }
    }
  }

  const auto fence = Checked(exec->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(exec->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(exec->Release(fence));
  launch.reset();
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
  EXPECT_TRUE(exec->DestroyStream(stream));
}

// Regression test for Finding #1 [P1] (re-review): 1-row (and small-batch)
// vector FP8 decode kernels (Fp8Sm86VectorKernel, dense and fused SwiGLU,
// per-tensor and 128x128 block scales) must apply the split weight scale before
// multiplying by activations so large weight * activation products whose scaled
// sum is finite never overflow to infinity.
TEST_F(DecodeGpuTest, Fp8VectorDecodePreservesFiniteRange) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t arch = static_cast<std::uint32_t>((major * 10) + minor);
  const std::uint32_t dev_features = execution::FeaturesForArch(arch);

  constexpr std::uint64_t kNOut = 512;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kUnitK = 16U;

  struct Case {
    const char* name;
    std::byte code;
    float scale;
    float act;
    std::uint64_t terms;
    float expected_dense;
    float expected_glu;
  };
  // E4M3FN: 0x78 = 256.0, 0x70 = 128.0, 0x38 = 1.0.
  const std::array cases = {
      Case{"2term_w256_sc2m9_x2p127", std::byte{0x78}, std::ldexp(1.0F, -9), std::ldexp(1.0F, 127),
           2U, std::ldexp(1.0F, 127), std::ldexp(1.0F, 127)},
      Case{"w128_sc1_x2p120", std::byte{0x70}, 1.0F, std::ldexp(1.0F, 120), 1U,
           std::ldexp(1.0F, 127), std::ldexp(1.0F, 127)},
      Case{"8term_w128_sc1p25_x2p117", std::byte{0x70}, 1.25F, std::ldexp(1.0F, 117), 8U,
           std::ldexp(1.25F, 127), std::ldexp(1.25F, 127)},
      Case{"w256_sc2m8_x2p120", std::byte{0x78}, std::ldexp(1.0F, -8), std::ldexp(1.0F, 120), 1U,
           std::ldexp(1.0F, 120), std::ldexp(1.0F, 120)},
      Case{"2term_w256_sc0_x2p127", std::byte{0x78}, 0.0F, std::ldexp(1.0F, 127), 2U, 0.0F, 0.0F},
      Case{"2term_w256_neg_sc2m9_x2p127", std::byte{0x78}, -std::ldexp(1.0F, -9),
           std::ldexp(1.0F, 127), 2U, -std::ldexp(1.0F, 127), 0.0F},
  };

  namespace kg = llmp::kernels::ggml;
  auto exec = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(exec->CreateStream());
  const auto native = Checked(exec->Submission(stream));
  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, static_cast<cudaStream_t>(native.handle)), CUBLAS_STATUS_SUCCESS);
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->LaunchWithBlas(0, *exec, stream, {}, blas));
  auto reg = execution::Registry::Create(source->Implementations());
  ASSERT_TRUE(reg.has_value());

  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);

    auto make_weight = [&](bool per_tensor, std::uint64_t first_k, std::uint64_t count,
                           std::byte code, float sc) {
      HostWeight w_host = MakeWeight(DecoderId::kFp8ScaledSplit, kK, kNOut, 1, rng_, false, 1);
      if (per_tensor) {
        w_host.format.params.block_rows = kNOut;
        w_host.format.params.block_cols = kK;
      }
      for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
        if (w_host.roles[i] == PartRole::kCodes) {
          std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            for (std::uint64_t t = 0; t < count; ++t) {
              w_host.bytes[i][(row * kK) + first_k + t] = code;
            }
          }
        } else if (w_host.roles[i] == PartRole::kBlockScales) {
          if (per_tensor) {
            w_host.bytes[i].resize(sizeof(float));
          }
          for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(w_host.bytes[i].data() + off, &sc, sizeof(float));
          }
        }
      }
      return Upload(w_host);
    };

    for (const bool per_tensor : {false, true}) {
      const auto w_big = make_weight(per_tensor, 0U, tc.terms, tc.code, tc.scale);
      const auto w_one = make_weight(per_tensor, kUnitK, 1U, std::byte{0x38}, 1.0F);

      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
        SCOPED_TRACE(std::format("per_tensor={} rows={}", per_tensor, rows));
        std::vector<float> x_f32(rows * kK, 0.0F);
        for (std::uint64_t r = 0; r < rows; ++r) {
          for (std::uint64_t t = 0; t < tc.terms; ++t) {
            x_f32[(r * kK) + t] = tc.act;
          }
          x_f32[(r * kK) + kUnitK] = 1.0F;
        }
        const Buffer x_dev(x_f32);

        // Direct dense vector decode.
        {
          const Buffer y_dev(rows * kNOut * sizeof(float));
          const auto st = decode::RunVector({.weight = w_big->weight(),
                                             .first = 0,
                                             .outputs = kNOut,
                                             .x = x_dev.as<float>(),
                                             .rows = rows,
                                             .x_stride = kK,
                                             .y = y_dev.as<float>(),
                                             .y_stride = kNOut},
                                            nullptr);
          ASSERT_TRUE(st.has_value()) << st.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got = y_dev.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
            for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
              ASSERT_TRUE(std::isfinite(got[(r * kNOut) + col]))
                  << "RunVector r=" << r << " col=" << col;
              ASSERT_FLOAT_EQ(got[(r * kNOut) + col], tc.expected_dense)
                  << "RunVector r=" << r << " col=" << col;
            }
          }
        }

        // Direct fused SwiGLU vector decode.
        {
          const Buffer y_glu(rows * kNOut * sizeof(float));
          const auto st_glu = decode::RunVectorGlu({.gate = w_big->weight(),
                                                    .gate_first = 0,
                                                    .up = w_one->weight(),
                                                    .up_first = 0,
                                                    .outputs = kNOut,
                                                    .glu = {.kind = ir::GluKind::kSwiGlu},
                                                    .x = x_dev.as<float>(),
                                                    .rows = rows,
                                                    .x_stride = kK,
                                                    .y = y_glu.as<float>(),
                                                    .y_stride = kNOut},
                                                   nullptr);
          ASSERT_TRUE(st_glu.has_value()) << st_glu.error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got_glu = y_glu.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, rows - 1}) {
            for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
              ASSERT_TRUE(std::isfinite(got_glu[(r * kNOut) + col]))
                  << "RunVectorGlu r=" << r << " col=" << col;
              ASSERT_FLOAT_EQ(got_glu[(r * kNOut) + col], tc.expected_glu)
                  << "RunVectorGlu r=" << r << " col=" << col;
            }
          }
        }

        // Planner-selected 1-row dense & fused SwiGLU via LaunchWithBlas.
        if (rows == 1U) {
          const std::uint32_t block_rows = per_tensor ? static_cast<std::uint32_t>(kNOut) : 128U;
          const std::uint32_t block_cols = per_tensor ? static_cast<std::uint32_t>(kK) : 128U;

          // Planner-selected dense MatMul.
          {
            const std::array query_ops = {
                execution::OperandFormat{
                    .operand = 0,
                    .encoding = Encoding::kFp8Scaled,
                    .layout = Layout::kSplit,
                    .params = {.block_rows = block_rows, .block_cols = block_cols},
                    .ne = {kK, kNOut, 1, 1}},
                execution::OperandFormat{.operand = 1,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {kK, rows, 1, 1}},
                execution::OperandFormat{.operand = execution::kOutputOperand,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {kNOut, rows, 1, 1}},
            };
            const execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                                               .operands = query_ops,
                                               .rows = rows,
                                               .k = kK,
                                               .n = kNOut,
                                               .arch = arch,
                                               .features = dev_features};
            const auto cands = execution::Candidates(*reg, q);
            ASSERT_FALSE(cands.empty());
            const auto& chosen = reg->at(cands.front());

            Buffer y(rows * kNOut * sizeof(float));
            auto arena = Checked(kg::TensorArena::Create(16));
            std::array inputs{SelectedWeight(arena, *w_big),
                              SelectedActivation(arena, ir::ShapeOf({kK, rows}), Encoding::kF32,
                                                 GGML_TYPE_F32, x_dev.as<void>())};
            std::array outputs{SelectedActivation(arena, ir::ShapeOf({kNOut, rows}), Encoding::kF32,
                                                  GGML_TYPE_F32, y.as<void>())};
            ir::Node node;
            node.key = ir::Primitive(ir::Op::kMatMul);
            node.nsrc = 2;
            node.nout = 1;

            auto call = source->Lower(chosen, node, inputs, outputs);
            ASSERT_TRUE(call) << Failed(call)->detail;
            const std::uint64_t scratch_bytes = (*call)->scratch_bytes();
            const Buffer scratch_buf(std::max<std::uint64_t>(scratch_bytes, 256U));
            const llmp::kernels::SelectedWorkspace scratch{
                .base = scratch_bytes != 0U
                            ? reinterpret_cast<std::uintptr_t>(scratch_buf.as<void>())
                            : 0U,
                .bytes = scratch_bytes};
            auto bound = (*call)->Bind(chosen, *launch, scratch);
            ASSERT_TRUE(bound) << Failed(bound)->detail;
            ASSERT_TRUE((*bound)->Run(native));
            ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

            const auto got = y.Get<float>();
            for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
              ASSERT_TRUE(std::isfinite(got[col])) << "chosen=" << chosen.name << " col=" << col;
              ASSERT_FLOAT_EQ(got[col], tc.expected_dense)
                  << "chosen=" << chosen.name << " col=" << col;
            }
          }

          // Planner-selected fused SwiGLU.
          {
            const std::array query_ops = {
                execution::OperandFormat{
                    .operand = 0,
                    .encoding = Encoding::kFp8Scaled,
                    .layout = Layout::kSplit,
                    .params = {.block_rows = block_rows, .block_cols = block_cols},
                    .ne = {kK, kNOut, 1, 1}},
                execution::OperandFormat{
                    .operand = 1,
                    .encoding = Encoding::kFp8Scaled,
                    .layout = Layout::kSplit,
                    .params = {.block_rows = block_rows, .block_cols = block_cols},
                    .ne = {kK, kNOut, 1, 1}},
                execution::OperandFormat{.operand = 2,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {kK, rows, 1, 1}},
                execution::OperandFormat{.operand = execution::kOutputOperand,
                                         .encoding = Encoding::kF32,
                                         .layout = Layout::kDense,
                                         .ne = {kNOut, rows, 1, 1}},
            };
            const execution::CapabilityQuery q{.op = ir::Fused(ir::FusedKind::kMatMulGlu),
                                               .operands = query_ops,
                                               .rows = rows,
                                               .k = kK,
                                               .n = kNOut,
                                               .arch = arch,
                                               .features = dev_features};
            const auto cands = execution::Candidates(*reg, q);
            ASSERT_FALSE(cands.empty());
            const auto& chosen = reg->at(cands.front());

            Buffer y(rows * kNOut * sizeof(float));
            auto arena = Checked(kg::TensorArena::Create(16));
            std::array inputs{SelectedWeight(arena, *w_big), SelectedWeight(arena, *w_one),
                              SelectedActivation(arena, ir::ShapeOf({kK, rows}), Encoding::kF32,
                                                 GGML_TYPE_F32, x_dev.as<void>())};
            std::array outputs{SelectedActivation(arena, ir::ShapeOf({kNOut, rows}), Encoding::kF32,
                                                  GGML_TYPE_F32, y.as<void>())};
            ir::Node node;
            node.key = ir::Fused(ir::FusedKind::kMatMulGlu);
            node.SetParams(ir::GluParams{.kind = ir::GluKind::kSwiGlu});
            node.nsrc = 3;
            node.nout = 1;

            auto call = source->Lower(chosen, node, inputs, outputs);
            ASSERT_TRUE(call) << Failed(call)->detail;
            const std::uint64_t scratch_bytes = (*call)->scratch_bytes();
            const Buffer scratch_buf(std::max<std::uint64_t>(scratch_bytes, 256U));
            const llmp::kernels::SelectedWorkspace scratch{
                .base = scratch_bytes != 0U
                            ? reinterpret_cast<std::uintptr_t>(scratch_buf.as<void>())
                            : 0U,
                .bytes = scratch_bytes};
            auto bound = (*call)->Bind(chosen, *launch, scratch);
            ASSERT_TRUE(bound) << Failed(bound)->detail;
            ASSERT_TRUE((*bound)->Run(native));
            ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);

            const auto got = y.Get<float>();
            for (const std::uint64_t col : {std::uint64_t{0}, kNOut / 2, kNOut - 1}) {
              ASSERT_TRUE(std::isfinite(got[col])) << "chosen=" << chosen.name << " col=" << col;
              ASSERT_FLOAT_EQ(got[col], tc.expected_glu)
                  << "chosen=" << chosen.name << " col=" << col;
            }
          }
        }
      }
    }
  }

  const auto fence = Checked(exec->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(exec->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(exec->Release(fence));
  launch.reset();
  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
  EXPECT_TRUE(exec->DestroyStream(stream));
}

// Regression test for NVFP4 pre-accumulation tensor_scale (RowScale) across all
// sm86/sm89 and generic template kernels:
// 1) w=1.0, sb=256, ts=2^-9, x=2^127 (2 terms -> exact 2^127): prevents
//    seg_dot * sb overflow before deferred RowScale.
// 2) w=0.5, sb=128, ts=2^121, x=1.0 (-> exact 2^127): verifies (w * sb) * ts
//    order never overflows sb * ts = 2^128.
// 3) w=2.0, sb=256, ts=2^-12, x=2^127 (-> exact 2^124): exercises
//    Nvfp4Sm86Int8DensePipeKernel (and BF16 pipe) without d0 * bw overflow.
// 4) w=1.0, sb=2^-6, ts=2^10, x=1.0 (-> exact 16.0): exercises small sb + large
//    ts across Nvfp4Sm86SmallMMmaKernel and vector paths.
TEST_F(DecodeGpuTest, Nvfp4AllKernelsPreserveFiniteRangeAndScaleOrder) {
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const std::uint32_t dev_features =
      execution::FeaturesForArch(static_cast<std::uint32_t>((major * 10) + minor));
  if ((dev_features & execution::kBf16Mma) == 0U) {
    GTEST_SKIP() << "NVFP4 MMA kernels require sm_80+";
  }
  const bool run_glu_gemm = (dev_features & execution::kHwFp4) == 0U;

  constexpr std::uint64_t kK = 128;
  constexpr std::uint64_t kNOut = 128;
  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };
  const auto set_nvfp4_col0 = [&](HostWeight& host, std::uint8_t byte0, std::uint8_t scale_byte,
                                  float ts, std::uint64_t experts = 1) {
    const std::uint64_t total_rows = experts * kNOut;
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < total_rows; ++row) {
          host.bytes[i][row * (kK / 2U)] = static_cast<std::byte>(byte0);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        ASSERT_GE(host.bytes[i].size(), sizeof(float));
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
  };
  const auto make_x = [&](std::uint64_t rows, float x0, float x1, std::vector<float>& xf,
                          std::vector<std::uint16_t>& xb) {
    xf.assign(rows * kK, 0.0F);
    xb.assign(rows * kK, 0U);
    const std::uint16_t x0_b = float_to_bf16(x0);
    const std::uint16_t x1_b = float_to_bf16(x1);
    for (std::uint64_t r = 0; r < rows; ++r) {
      xf[(r * kK) + 0U] = x0;
      xf[(r * kK) + 1U] = x1;
      xb[(r * kK) + 0U] = x0_b;
      xb[(r * kK) + 1U] = x1_b;
    }
  };
  const auto expect_all = [](const std::vector<float>& got, std::uint64_t rows, std::uint64_t cols,
                             float want, const char* tag) {
    for (const std::uint64_t r : {std::uint64_t{0}, rows - 1U}) {
      for (const std::uint64_t c : {std::uint64_t{0}, cols / 2U, cols - 1U}) {
        const float v = got[(r * cols) + c];
        ASSERT_TRUE(std::isfinite(v)) << tag << " r=" << r << " c=" << c << " v=" << v;
        ASSERT_FLOAT_EQ(v, want) << tag << " r=" << r << " c=" << c;
      }
    }
  };

  cublasHandle_t blas = nullptr;
  ASSERT_EQ(cublasCreate(&blas), CUBLAS_STATUS_SUCCESS);
  ASSERT_EQ(cublasSetStream(blas, nullptr), CUBLAS_STATUS_SUCCESS);

  const float kTwo127 = std::ldexp(1.0F, 127);
  const float kTwo124 = std::ldexp(1.0F, 124);
  const float kTwo121 = std::ldexp(1.0F, 121);
  const float kTwoNeg9 = std::ldexp(1.0F, -9);
  const float kTwoNeg12 = std::ldexp(1.0F, -12);
  const float kTwoNeg127 = std::ldexp(1.0F, -127);

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const bool is_atoms = (id == DecoderId::kNvfp4Atoms);

    // Case 1: w=1.0 (0x22 -> 2 terms), sb=256 (0x78), ts=2^-9, x=2^127 -> exact 2^127.
    {
      HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(w_host, 0x22U, 0x78U, kTwoNeg9);
      const auto w_dev = Upload(w_host);

      // Up weight: w=1.0 (1 term at k=0), sb=1.0 (0x38), ts=2^-127 -> up = 1.0,
      // SiLU(2^127) * 1.0 = 2^127.
      HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(up_host, 0x02U, 0x38U, kTwoNeg127);
      const auto up_dev = Upload(up_host);

      // RunVector & RunVectorGlu (rows 1, 2, 4, kAuto -> Nvfp4Sm86VectorKernel).
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
        SCOPED_TRACE(std::format("case1_vec id={} rows={}", decode::DecoderName(id), rows));
        std::vector<float> xf;
        std::vector<std::uint16_t> xb;
        make_x(rows, kTwo127, kTwo127, xf, xb);
        const Buffer x_dev(xf);
        const Buffer y_vec(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunVector({.weight = w_dev->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = rows,
                                       .x_stride = kK,
                                       .y = y_vec.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAuto},
                                      nullptr)
                        .has_value());
        const Buffer y_glu(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunVectorGlu({.gate = w_dev->weight(),
                                          .gate_first = 0,
                                          .up = up_dev->weight(),
                                          .up_first = 0,
                                          .outputs = kNOut,
                                          .glu = {.kind = ir::GluKind::kSwiGlu},
                                          .x = x_dev.as<float>(),
                                          .rows = rows,
                                          .x_stride = kK,
                                          .y = y_glu.as<float>(),
                                          .y_stride = kNOut,
                                          .vector_path = decode::VectorPath::kAuto},
                                         nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_all(y_vec.Get<float>(), rows, kNOut, kTwo127, "case1_vector");
        expect_all(y_glu.Get<float>(), rows, kNOut, kTwo127, "case1_vector_glu");
      }

      // RunMatrix (rows 16, 64 -> TileKernel in templates.cuh).
      for (const std::uint64_t rows : {std::uint64_t{16}, std::uint64_t{64}}) {
        SCOPED_TRACE(std::format("case1_mat id={} rows={}", decode::DecoderName(id), rows));
        std::vector<float> xf;
        std::vector<std::uint16_t> xb;
        make_x(rows, kTwo127, kTwo127, xf, xb);
        const Buffer x_dev(xf);
        const Buffer y_mat(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunMatrix({.weight = w_dev->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = rows,
                                       .x_stride = kK,
                                       .y = y_mat.as<float>(),
                                       .y_stride = kNOut},
                                      decode::MatrixPath::kMma, nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_all(y_mat.Get<float>(), rows, kNOut, kTwo127, "case1_matrix");
      }

      // RunDequantGemm & RunDequantGemmGlu (rows 32, 64, F32 & BF16).
      for (const std::uint64_t rows : {std::uint64_t{32}, std::uint64_t{64}}) {
        std::vector<float> xf;
        std::vector<std::uint16_t> xb;
        make_x(rows, kTwo127, kTwo127, xf, xb);
        const Buffer xf_dev(xf);
        const Buffer xb_dev(xb);
        for (const bool bf16_in : {false, true}) {
          SCOPED_TRACE(std::format("case1_gemm id={} rows={} bf16={}", decode::DecoderName(id),
                                   rows, bf16_in));
          const std::uint64_t sb = decode::DequantGemmScratch(kK, kNOut, rows, bf16_in, false);
          const Buffer scratch(sb);
          const Buffer y_gemm(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunDequantGemm({.weight = w_dev->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = bf16_in ? nullptr : xf_dev.as<float>(),
                                              .rows = rows,
                                              .x_stride = kK,
                                              .y = y_gemm.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch.as<void>(),
                                              .scratch_bytes = sb,
                                              .x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr},
                                             blas, nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_gemm.Get<float>(), rows, kNOut, kTwo127, "case1_dequant_gemm");

          if (run_glu_gemm) {
            const Buffer y_glu(rows * kNOut * sizeof(float));
            ASSERT_TRUE(decode::RunDequantGemmGlu({.gate = w_dev->weight(),
                                                   .gate_first = 0,
                                                   .up = up_dev->weight(),
                                                   .up_first = 0,
                                                   .outputs = kNOut,
                                                   .glu = {.kind = ir::GluKind::kSwiGlu},
                                                   .x = bf16_in ? nullptr : xf_dev.as<float>(),
                                                   .x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr,
                                                   .rows = rows,
                                                   .x_stride = kK,
                                                   .y = y_glu.as<float>(),
                                                   .y_stride = kNOut,
                                                   .scratch = scratch.as<void>(),
                                                   .scratch_bytes = sb},
                                                  nullptr)
                            .has_value());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            expect_all(y_glu.Get<float>(), rows, kNOut, kTwo127, "case1_dequant_gemm_glu");
          }
        }
      }

      // RunGrouped (TileKernel via tile_form=1) and RunGroupedGlu (GroupedVectorGluKernel &
      // GroupedPipeKernel in templates.cuh).
      {
        constexpr std::uint64_t kExperts = 2;
        HostWeight wg_host = MakeWeight(id, kK, kNOut, kExperts, rng_, /*tensor_scale=*/true, 1);
        set_nvfp4_col0(wg_host, 0x22U, 0x78U, kTwoNeg9, kExperts);
        const auto wg_dev = Upload(wg_host);
        HostWeight wu_host = MakeWeight(id, kK, kNOut, kExperts, rng_, /*tensor_scale=*/true, 1);
        set_nvfp4_col0(wu_host, 0x02U, 0x38U, kTwoNeg127, kExperts);
        const auto wu_dev = Upload(wu_host);
        format::TensorFormat one = wg_dev->weight().format;
        one.shape = format::ShapeOf(std::array{kK, kNOut}).value();
        std::vector<decode::Operand> g_ops(kExperts);
        std::vector<decode::Operand> u_ops(kExperts);
        for (std::uint64_t e = 0; e < kExperts; ++e) {
          g_ops[e] = Checked(decode::OperandOf(wg_dev->weight(e)));
          u_ops[e] = Checked(decode::OperandOf(wu_dev->weight(e)));
        }
        const Buffer g_ops_dev(g_ops);
        const Buffer u_ops_dev(u_ops);

        for (const std::uint64_t pairs_per : {std::uint64_t{2}, std::uint64_t{32}}) {
          SCOPED_TRACE(
              std::format("case1_grouped id={} ppe={}", decode::DecoderName(id), pairs_per));
          const std::uint64_t pairs = kExperts * pairs_per;
          std::vector<float> xf;
          std::vector<std::uint16_t> xb;
          make_x(pairs, kTwo127, kTwo127, xf, xb);
          const Buffer xf_dev(xf);
          std::vector<std::int32_t> offsets = {0, static_cast<std::int32_t>(pairs_per),
                                               static_cast<std::int32_t>(pairs)};
          std::vector<std::int32_t> pair_rows(pairs);
          for (std::uint64_t p = 0; p < pairs; ++p) pair_rows[p] = static_cast<std::int32_t>(p);
          const Buffer off_dev(offsets);
          const Buffer pr_dev(pair_rows);

          const Buffer y_grp(pairs * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunGrouped({.format = one,
                                          .experts = g_ops_dev.as<decode::Operand>(),
                                          .experts_count = kExperts,
                                          .first = 0,
                                          .outputs = kNOut,
                                          .offsets = off_dev.as<std::int32_t>(),
                                          .pair_rows = pr_dev.as<std::int32_t>(),
                                          .pairs = pairs,
                                          .x = xf_dev.as<float>(),
                                          .x_rows = pairs,
                                          .x_stride = kK,
                                          .y = y_grp.as<float>(),
                                          .y_rows = pairs,
                                          .y_stride = kNOut,
                                          .rows_hint = pairs_per <= 4 ? 16U : 64U,
                                          .tile_form = 1U},
                                         nullptr)
                          .has_value());
          const Buffer y_grp_glu(pairs * kNOut * sizeof(float));
          ASSERT_TRUE(
              decode::RunGroupedGlu({.format = one,
                                     .experts = g_ops_dev.as<decode::Operand>(),
                                     .experts_count = kExperts,
                                     .first = 0,
                                     .outputs = kNOut,
                                     .offsets = off_dev.as<std::int32_t>(),
                                     .pair_rows = pr_dev.as<std::int32_t>(),
                                     .pairs = pairs,
                                     .x = xf_dev.as<float>(),
                                     .x_rows = pairs,
                                     .x_stride = kK,
                                     .y = y_grp_glu.as<float>(),
                                     .y_rows = pairs,
                                     .y_stride = kNOut,
                                     .rows_hint = pairs_per <= 4 ? pairs_per : 64U,
                                     .force_vector = pairs_per <= 4,
                                     .up_experts = u_ops_dev.as<decode::Operand>(),
                                     .up_format = one,
                                     .glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu)},
                                    nullptr)
                  .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_grp.Get<float>(), pairs, kNOut, kTwo127, "case1_grouped");
          expect_all(y_grp_glu.Get<float>(), pairs, kNOut, kTwo127, "case1_grouped_glu");
        }
      }
    }

    // Case 2: w=0.5 (0x01), sb=128 (0x70), ts=2^121, x=1.0 -> exact 2^127.
    // Verifies (w * sb) * ts ordering never overflows sb * ts = 2^128.
    {
      HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(w_host, 0x01U, 0x70U, kTwo121);
      const auto w_dev = Upload(w_host);

      const float kTwoNeg110 = std::ldexp(1.0F, -110);
      const float kTwo17 = std::ldexp(1.0F, 17);
      HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(up_host, 0x02U, 0x38U, kTwoNeg110);
      const auto up_dev = Upload(up_host);

      // RunVector & RunVectorGlu: kAuto (VectorKernel) + kAutoRows (SmallMMmaKernel).
      for (const decode::VectorPath vp :
           {decode::VectorPath::kAuto, decode::VectorPath::kAutoRows}) {
        for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{4}}) {
          SCOPED_TRACE(std::format("case2_vec id={} vp={} rows={}", decode::DecoderName(id),
                                   static_cast<int>(vp), rows));
          std::vector<float> xf;
          std::vector<std::uint16_t> xb;
          make_x(rows, 1.0F, 0.0F, xf, xb);
          const Buffer x_dev(xf);
          const Buffer y_vec(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunVector({.weight = w_dev->weight(),
                                         .first = 0,
                                         .outputs = kNOut,
                                         .x = x_dev.as<float>(),
                                         .rows = rows,
                                         .x_stride = kK,
                                         .y = y_vec.as<float>(),
                                         .y_stride = kNOut,
                                         .vector_path = vp},
                                        nullptr)
                          .has_value());
          const Buffer y_glu(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunVectorGlu({.gate = w_dev->weight(),
                                            .gate_first = 0,
                                            .up = up_dev->weight(),
                                            .up_first = 0,
                                            .outputs = kNOut,
                                            .glu = {.kind = ir::GluKind::kSwiGlu},
                                            .x = x_dev.as<float>(),
                                            .rows = rows,
                                            .x_stride = kK,
                                            .y = y_glu.as<float>(),
                                            .y_stride = kNOut,
                                            .vector_path = vp},
                                           nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_vec.Get<float>(), rows, kNOut, kTwo127, "case2_vector");
          expect_all(y_glu.Get<float>(), rows, kNOut, kTwo17, "case2_vector_glu");
        }
      }

      // RunMatrix + RunDequantGemm + RunDequantGemmGlu + Int8DensePipeKernel.
      {
        constexpr std::uint64_t kPipeRows = 64;
        std::vector<float> xf;
        std::vector<std::uint16_t> xb;
        make_x(kPipeRows, 1.0F, 0.0F, xf, xb);
        const Buffer xf_dev(xf);
        const Buffer xb_dev(xb);

        const Buffer y_mat(kPipeRows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunMatrix({.weight = w_dev->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = xf_dev.as<float>(),
                                       .rows = kPipeRows,
                                       .x_stride = kK,
                                       .y = y_mat.as<float>(),
                                       .y_stride = kNOut},
                                      decode::MatrixPath::kMma, nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_all(y_mat.Get<float>(), kPipeRows, kNOut, kTwo127, "case2_matrix");

        const auto w_op = Checked(decode::OperandOf(w_dev->weight()));
        const auto u_op = Checked(decode::OperandOf(up_dev->weight()));
        const Buffer int8_scratch((kPipeRows * kK) + 256U +
                                  (kPipeRows * (kK / 64U) * sizeof(float)));
        for (const bool bf16_in : {false, true}) {
          const Buffer y_i8(kPipeRows * kNOut * sizeof(float));
          decode::Args a_i8{};
          a_i8.w = w_op;
          a_i8.first = 0;
          a_i8.outputs = kNOut;
          a_i8.rows = kPipeRows;
          a_i8.x = bf16_in ? nullptr : xf_dev.as<float>();
          a_i8.x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr;
          a_i8.x_stride = kK;
          a_i8.y = y_i8.as<float>();
          a_i8.y_stride = kNOut;
          a_i8.prepared = int8_scratch.as<void>();
          if (auto r = decode::TryLaunchNvfp4Sm86Int8Pipe(a_i8, is_atoms, nullptr)) {
            ASSERT_TRUE(r->has_value()) << r->error();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            expect_all(y_i8.Get<float>(), kPipeRows, kNOut, kTwo127, "case2_int8_pipe");
          }
          const Buffer y_i8_glu(kPipeRows * kNOut * sizeof(float));
          a_i8.w2 = u_op;
          a_i8.first2 = 0;
          a_i8.glu = 0U;
          a_i8.y = y_i8_glu.as<float>();
          if (auto r = decode::TryLaunchNvfp4Sm86Int8PipeGlu(a_i8, is_atoms, nullptr)) {
            ASSERT_TRUE(r->has_value()) << r->error();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            expect_all(y_i8_glu.Get<float>(), kPipeRows, kNOut, kTwo17, "case2_int8_pipe_glu");
          }
        }
      }
    }

    // Case 3: w=2.0 (0x04), sb=256 (0x78), ts=2^-12, x=2^127 -> exact 2^124.
    // Covers Nvfp4Sm86Int8DensePipeKernel (d0 * bw would overflow without pre-scaled ts)
    // and BF16 dense pipe.
    {
      constexpr std::uint64_t kPipeRows = 64;
      HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(w_host, 0x04U, 0x78U, kTwoNeg12);
      const auto w_dev = Upload(w_host);

      HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(up_host, 0x02U, 0x38U, kTwoNeg127);
      const auto up_dev = Upload(up_host);

      std::vector<float> xf;
      std::vector<std::uint16_t> xb;
      make_x(kPipeRows, kTwo127, 0.0F, xf, xb);
      const Buffer xf_dev(xf);
      const Buffer xb_dev(xb);
      const auto w_op = Checked(decode::OperandOf(w_dev->weight()));
      const auto u_op = Checked(decode::OperandOf(up_dev->weight()));
      const Buffer int8_scratch((kPipeRows * kK) + 256U + (kPipeRows * (kK / 64U) * sizeof(float)));

      for (const bool bf16_in : {false, true}) {
        SCOPED_TRACE(std::format("case3 id={} bf16={}", decode::DecoderName(id), bf16_in));
        const std::uint64_t sb = decode::DequantGemmScratch(kK, kNOut, kPipeRows, bf16_in, false);
        const Buffer scratch(sb);
        const Buffer y_bf16(kPipeRows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunDequantGemm({.weight = w_dev->weight(),
                                            .first = 0,
                                            .outputs = kNOut,
                                            .x = bf16_in ? nullptr : xf_dev.as<float>(),
                                            .rows = kPipeRows,
                                            .x_stride = kK,
                                            .y = y_bf16.as<float>(),
                                            .y_stride = kNOut,
                                            .scratch = scratch.as<void>(),
                                            .scratch_bytes = sb,
                                            .x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr},
                                           blas, nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_all(y_bf16.Get<float>(), kPipeRows, kNOut, kTwo124, "case3_bf16_pipe");

        const Buffer y_i8(kPipeRows * kNOut * sizeof(float));
        decode::Args a_i8{};
        a_i8.w = w_op;
        a_i8.first = 0;
        a_i8.outputs = kNOut;
        a_i8.rows = kPipeRows;
        a_i8.x = bf16_in ? nullptr : xf_dev.as<float>();
        a_i8.x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr;
        a_i8.x_stride = kK;
        a_i8.y = y_i8.as<float>();
        a_i8.y_stride = kNOut;
        a_i8.prepared = int8_scratch.as<void>();
        if (auto r = decode::TryLaunchNvfp4Sm86Int8Pipe(a_i8, is_atoms, nullptr)) {
          ASSERT_TRUE(r->has_value()) << r->error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_i8.Get<float>(), kPipeRows, kNOut, kTwo124, "case3_int8_pipe");
        }
        const Buffer y_i8_glu(kPipeRows * kNOut * sizeof(float));
        a_i8.w2 = u_op;
        a_i8.first2 = 0;
        a_i8.glu = 0U;
        a_i8.y = y_i8_glu.as<float>();
        if (auto r = decode::TryLaunchNvfp4Sm86Int8PipeGlu(a_i8, is_atoms, nullptr)) {
          ASSERT_TRUE(r->has_value()) << r->error();
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_i8_glu.Get<float>(), kPipeRows, kNOut, kTwo124, "case3_int8_pipe_glu");
        }
      }
    }

    // Case 4: w=1.0 (0x02), sb=2^-6 (0x08), ts=2^10 (1024), x=1.0 -> exact 16.0.
    // Covers small block_scale + large tensor_scale across SmallMMmaKernel and vector paths.
    {
      HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(w_host, 0x02U, 0x08U, 1024.0F);
      const auto w_dev = Upload(w_host);

      HostWeight up_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      set_nvfp4_col0(up_host, 0x02U, 0x38U, 1.0F);
      const auto up_dev = Upload(up_host);

      const float want_glu = (16.0F / (1.0F + std::exp(-16.0F))) * 1.0F;
      for (const decode::VectorPath vp :
           {decode::VectorPath::kAuto, decode::VectorPath::kAutoRows}) {
        for (const std::uint64_t rows : {std::uint64_t{2}, std::uint64_t{4}, std::uint64_t{8}}) {
          SCOPED_TRACE(std::format("case4 id={} vp={} rows={}", decode::DecoderName(id),
                                   static_cast<int>(vp), rows));
          std::vector<float> xf;
          std::vector<std::uint16_t> xb;
          make_x(rows, 1.0F, 0.0F, xf, xb);
          const Buffer x_dev(xf);
          const Buffer y_vec(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunVector({.weight = w_dev->weight(),
                                         .first = 0,
                                         .outputs = kNOut,
                                         .x = x_dev.as<float>(),
                                         .rows = rows,
                                         .x_stride = kK,
                                         .y = y_vec.as<float>(),
                                         .y_stride = kNOut,
                                         .vector_path = vp},
                                        nullptr)
                          .has_value());
          const Buffer y_glu(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunVectorGlu({.gate = w_dev->weight(),
                                            .gate_first = 0,
                                            .up = up_dev->weight(),
                                            .up_first = 0,
                                            .outputs = kNOut,
                                            .glu = {.kind = ir::GluKind::kSwiGlu},
                                            .x = x_dev.as<float>(),
                                            .rows = rows,
                                            .x_stride = kK,
                                            .y = y_glu.as<float>(),
                                            .y_stride = kNOut,
                                            .vector_path = vp},
                                           nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          expect_all(y_vec.Get<float>(), rows, kNOut, 16.0F, "case4_vector");
          const auto got_glu = y_glu.Get<float>();
          for (const std::uint64_t r : {std::uint64_t{0}, rows - 1U}) {
            for (const std::uint64_t c : {std::uint64_t{0}, kNOut / 2U, kNOut - 1U}) {
              ASSERT_NEAR(got_glu[(r * kNOut) + c], want_glu, 1e-4F)
                  << "case4_glu r=" << r << " c=" << c;
            }
          }
        }
      }
    }
  }

  ASSERT_EQ(cublasDestroy(blas), CUBLAS_STATUS_SUCCESS);
}

// Regression (M3.7 Finding #1): default small-row NVFP4 decode (.rows ->
// Nvfp4Sm86SmallMMmaKernel) must preserve F32 activation exponent range (BF16
// MMA, not FP16 MMA): x[0]=65536 in an all-zero weight block + x[16]=1,
// w[16]=1 with unit scales must return exact 1.0, never NaN.
TEST_F(DecodeGpuTest, Nvfp4SmallRowPreservesF32InputRangeOver65536) {
  namespace kg = llmp::kernels::ggml;
  int major = 0;
  int minor = 0;
  ASSERT_EQ(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), cudaSuccess);
  ASSERT_EQ(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0), cudaSuccess);
  const auto arch = static_cast<std::uint32_t>((major * 10) + minor);
  const std::uint32_t dev_features = execution::FeaturesForArch(arch);

  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;

  auto exec = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
  const auto stream = Checked(exec->CreateStream());
  const auto native = Checked(exec->Submission(stream));
  auto source = Checked(decode::ProductsSelectedSource());
  auto launch = Checked(source->Launch(0, *exec, stream, {}));
  auto reg = execution::Registry::Create(source->Implementations());
  ASSERT_TRUE(reg.has_value());

  std::vector<float> x_host(kSmallRows * kK, 0.0F);
  for (std::uint64_t r = 0; r < kSmallRows; ++r) {
    x_host[(r * kK) + 0U] = 65536.0F;
    x_host[(r * kK) + 16U] = 1.0F;
  }
  const Buffer x_dev(x_host);

  const float want_glu = (1.0F / (1.0F + std::exp(-1.0F))) * 1.0F;

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const Layout layout = (id == DecoderId::kNvfp4Atoms) ? Layout::kScaleAtoms : Layout::kSplit;
    SCOPED_TRACE(std::format("small_row_range id={}", decode::DecoderName(id)));

    HostWeight w_host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < w_host.roles.size(); ++i) {
      if (w_host.roles[i] == PartRole::kCodes) {
        std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          // k=16 is the low nibble of byte 8 (E2M1 code 0x02 == 1.0).
          w_host.bytes[i][(row * (kK / 2U)) + 8U] = static_cast<std::byte>(0x02U);
        }
      } else if (w_host.roles[i] == PartRole::kBlockScales) {
        std::fill(w_host.bytes[i].begin(), w_host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (w_host.roles[i] == PartRole::kTensorScale) {
        const float one = 1.0F;
        for (std::size_t off = 0; off + sizeof(float) <= w_host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(w_host.bytes[i].data() + off, &one, sizeof(float));
        }
      }
    }
    const auto w_dev = Upload(w_host);

    // 1) Planner selection + selected GPU execution (default non-row-invariant path).
    {
      const std::array query_ops = {
          execution::OperandFormat{.operand = 0,
                                   .encoding = Encoding::kNvfp4,
                                   .layout = layout,
                                   .ne = {kK, kNOut, 1, 1}},
          execution::OperandFormat{.operand = 1,
                                   .encoding = Encoding::kF32,
                                   .layout = Layout::kDense,
                                   .ne = {kK, kSmallRows, 1, 1}},
          execution::OperandFormat{.operand = execution::kOutputOperand,
                                   .encoding = Encoding::kF32,
                                   .layout = Layout::kDense,
                                   .ne = {kNOut, kSmallRows, 1, 1}},
      };
      const execution::CapabilityQuery q{.op = ir::Primitive(ir::Op::kMatMul),
                                         .operands = query_ops,
                                         .rows = kSmallRows,
                                         .k = kK,
                                         .n = kNOut,
                                         .arch = arch,
                                         .features = dev_features};
      const auto cands = execution::Candidates(*reg, q);
      ASSERT_FALSE(cands.empty());
      const auto& chosen = reg->at(cands.front());
      if ((dev_features & execution::kBf16Mma) != 0U && (dev_features & execution::kHwFp4) == 0U) {
        EXPECT_TRUE(chosen.name.ends_with(".rows")) << "chosen=" << chosen.name;
      }

      Buffer y_sel(kSmallRows * kNOut * sizeof(float));
      auto arena = Checked(kg::TensorArena::Create(16));
      const std::array inputs{SelectedWeight(arena, *w_dev),
                              SelectedActivation(arena, ir::ShapeOf({kK, kSmallRows}),
                                                 Encoding::kF32, GGML_TYPE_F32, x_dev.as<void>())};
      const std::array outputs{SelectedActivation(arena, ir::ShapeOf({kNOut, kSmallRows}),
                                                  Encoding::kF32, GGML_TYPE_F32, y_sel.as<void>())};
      ir::Node node;
      node.key = ir::Primitive(ir::Op::kMatMul);
      node.nsrc = 2;
      node.nout = 1;
      auto call = source->Lower(chosen, node, inputs, outputs);
      ASSERT_TRUE(call) << Failed(call)->detail;
      const std::uint64_t sb = (*call)->scratch_bytes();
      Buffer scratch(std::max<std::uint64_t>(sb, 16U));
      auto bound =
          (*call)->Bind(chosen, *launch,
                        {.base = sb == 0 ? 0 : reinterpret_cast<std::uintptr_t>(scratch.as<void>()),
                         .bytes = sb});
      ASSERT_TRUE(bound) << Failed(bound)->detail;
      ASSERT_TRUE((*bound)->Run(native));
      ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
      const auto got = y_sel.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "selected i=" << i << " v=" << got[i];
        ASSERT_FLOAT_EQ(got[i], 1.0F) << "selected i=" << i;
      }
    }

    // 2) Direct RunVector (kAutoRows and kAuto), RunVectorGlu, and RunMatrix.
    for (const decode::VectorPath vp : {decode::VectorPath::kAutoRows, decode::VectorPath::kAuto}) {
      const Buffer y_vec(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w_dev->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_vec.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = vp},
                                    nullptr)
                      .has_value());
      const Buffer y_glu(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVectorGlu({.gate = w_dev->weight(),
                                        .gate_first = 0,
                                        .up = w_dev->weight(),
                                        .up_first = 0,
                                        .outputs = kNOut,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_dev.as<float>(),
                                        .rows = kSmallRows,
                                        .x_stride = kK,
                                        .y = y_glu.as<float>(),
                                        .y_stride = kNOut,
                                        .vector_path = vp},
                                       nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_vec = y_vec.Get<float>();
      const auto got_glu = y_glu.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got_vec[i])) << "vec i=" << i;
        ASSERT_FLOAT_EQ(got_vec[i], 1.0F) << "vec i=" << i;
        ASSERT_TRUE(std::isfinite(got_glu[i])) << "glu i=" << i;
        ASSERT_NEAR(got_glu[i], want_glu, 1e-5F) << "glu i=" << i;
      }
    }

    const Buffer y_mat(kSmallRows * kNOut * sizeof(float));
    ASSERT_TRUE(decode::RunMatrix({.weight = w_dev->weight(),
                                   .first = 0,
                                   .outputs = kNOut,
                                   .x = x_dev.as<float>(),
                                   .rows = kSmallRows,
                                   .x_stride = kK,
                                   .y = y_mat.as<float>(),
                                   .y_stride = kNOut},
                                  decode::MatrixPath::kMma, nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got_mat = y_mat.Get<float>();
    for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
      ASSERT_TRUE(std::isfinite(got_mat[i])) << "mat i=" << i;
      ASSERT_FLOAT_EQ(got_mat[i], 1.0F) << "mat i=" << i;
    }

    // 3) Repro A & B: extreme BF16-range activations + large block scale + small
    //    tensor scale must scale weights before MMA so intermediate products never
    //    overflow to +Inf / NaN.
    const float kTwo127 = std::ldexp(1.0F, 127);
    const float kTwo124 = std::ldexp(1.0F, 124);
    const float kTwo120 = std::ldexp(1.0F, 120);
    const float kTwo116 = std::ldexp(1.0F, 116);
    const float kTwoNeg12 = std::ldexp(1.0F, -12);

    const auto run_extreme_case = [&](std::uint8_t byte_b0, std::uint8_t byte_b1, float x_b0,
                                      float x_b1, float want, const char* tag) {
      HostWeight eh = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < eh.roles.size(); ++i) {
        if (eh.roles[i] == PartRole::kCodes) {
          std::fill(eh.bytes[i].begin(), eh.bytes[i].end(), std::byte{0});
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            eh.bytes[i][(row * (kK / 2U)) + 0U] = static_cast<std::byte>(byte_b0);
            eh.bytes[i][(row * (kK / 2U)) + 8U] = static_cast<std::byte>(byte_b1);
          }
        } else if (eh.roles[i] == PartRole::kBlockScales) {
          // UE4M3 0x78 == 256.0.
          std::fill(eh.bytes[i].begin(), eh.bytes[i].end(), static_cast<std::byte>(0x78U));
        } else if (eh.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= eh.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(eh.bytes[i].data() + off, &kTwoNeg12, sizeof(float));
          }
        }
      }
      const auto ew = Upload(eh);
      std::vector<float> ex(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        ex[(r * kK) + 0U] = x_b0;
        ex[(r * kK) + 16U] = x_b1;
      }
      const Buffer ex_dev(ex);
      const Buffer ey_dev(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = ew->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = ex_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = ey_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto eg = ey_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(eg[i])) << tag << " i=" << i << " v=" << eg[i];
        ASSERT_FLOAT_EQ(eg[i], want) << tag << " i=" << i;
      }
    };

    // Repro A: w[0]=2.0 (0x04), sb=256, ts=2^-12, x[0]=2^127 -> exact 2^124.
    run_extreme_case(0x04U, 0x00U, kTwo127, 0.0F, kTwo124, "repro_a");
    // Repro A cancelling: w[0]=+2.0 (0x04), w[16]=-2.0 (0x0C), x[0]=x[16]=2^127 -> exact 0.0.
    run_extreme_case(0x04U, 0x0CU, kTwo127, kTwo127, 0.0F, "repro_a_cancel");
    // Repro B: w[0]=1.0 (0x02), sb=256, ts=2^-12, x[0]=2^120 -> exact 2^116.
    run_extreme_case(0x02U, 0x00U, kTwo120, 0.0F, kTwo116, "repro_b");

    // 4) Full F32 range preservation (M3.7 re-review Finding #1):
    //    (a) w=1.0, sb=1.0, ts=FLT_MAX, x=0.25 -> exact FLT_MAX / 4 (not +Inf)
    //    (b) small-scale exact 2^-122 (both tiny ts and tiny x)
    //    (c) x[0]=FLT_MAX in zero-weight lane + x[16]=1.0, w[16]=1.0 -> exact 1.0 (not NaN)
    const auto run_full_f32_case = [&](std::uint8_t byte_b0, std::uint8_t byte_b1,
                                       std::uint8_t sb_byte, float ts, float x_b0, float x_b1,
                                       float want, const char* tag) {
      HostWeight eh = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < eh.roles.size(); ++i) {
        if (eh.roles[i] == PartRole::kCodes) {
          std::fill(eh.bytes[i].begin(), eh.bytes[i].end(), std::byte{0});
          for (std::uint64_t row = 0; row < kNOut; ++row) {
            eh.bytes[i][(row * (kK / 2U)) + 0U] = static_cast<std::byte>(byte_b0);
            eh.bytes[i][(row * (kK / 2U)) + 8U] = static_cast<std::byte>(byte_b1);
          }
        } else if (eh.roles[i] == PartRole::kBlockScales) {
          std::fill(eh.bytes[i].begin(), eh.bytes[i].end(), static_cast<std::byte>(sb_byte));
        } else if (eh.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= eh.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(eh.bytes[i].data() + off, &ts, sizeof(float));
          }
        }
      }
      const auto ew = Upload(eh);
      std::vector<float> ex(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        ex[(r * kK) + 0U] = x_b0;
        ex[(r * kK) + 16U] = x_b1;
      }
      const Buffer ex_dev(ex);
      const Buffer ey_dev(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = ew->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = ex_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = ey_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto eg = ey_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(eg[i])) << tag << " i=" << i << " v=" << eg[i];
        ASSERT_FLOAT_EQ(eg[i], want) << tag << " i=" << i;
      }
    };
    const float kFltMax = std::numeric_limits<float>::max();
    const float kTwoNeg122 = std::ldexp(1.0F, -122);
    run_full_f32_case(0x02U, 0x00U, 0x38U, kFltMax, 0.25F, 0.0F, kFltMax * 0.25F,
                      "flt_max_ts_quarter_x");
    run_full_f32_case(0x02U, 0x00U, 0x38U, kTwoNeg122, 1.0F, 0.0F, kTwoNeg122, "small_ts_2neg122");
    run_full_f32_case(0x02U, 0x00U, 0x38U, 1.0F, kTwoNeg122, 0.0F, kTwoNeg122, "small_x_2neg122");
    run_full_f32_case(0x00U, 0x02U, 0x38U, 1.0F, kFltMax, 1.0F, 1.0F, "flt_max_x_zero_w_lane");
  }

  const auto fence = Checked(exec->Record(stream));
  ASSERT_EQ(cudaStreamSynchronize(static_cast<cudaStream_t>(native.handle)), cudaSuccess);
  ASSERT_EQ(Checked(exec->Query(fence)), llmp::providers::FenceState::kComplete);
  EXPECT_TRUE(exec->Release(fence));
  launch.reset();
  EXPECT_TRUE(exec->DestroyStream(stream));
}

// Regression (M3.7 Finding #2): W4A8 INT8 (both Cols<=2 and Cols>2, Regions=1,2)
// and Nvfp4Sm86Int8DensePipeKernel must guard zero block dots so 0 * Inf never
// turns an all-zero weight block with extreme activation (2^120) and ts=65536
// into NaN.
TEST_F(DecodeGpuTest, Nvfp4W4A8AndInt8PipeHandleZeroBlockWithExtremeActivation) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  const float kTwo120 = std::ldexp(1.0F, 120);
  const float kTs = 65536.0F;

  const auto float_to_bf16 = [](float v) -> std::uint16_t {
    const auto u = std::bit_cast<std::uint32_t>(v);
    const std::uint32_t rounded = u + 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(rounded >> 16U);
  };

  const auto make_single_weight = [&](DecoderId id, std::uint64_t k_pos, float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
        for (std::uint64_t row = 0; row < kNOut; ++row) {
          // Even k_pos: low nibble = 0x02 (E2M1 1.0).
          host.bytes[i][(row * (kK / 2U)) + (k_pos / 2U)] = static_cast<std::byte>(0x02U);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const bool is_atoms = (id == DecoderId::kNvfp4Atoms);
    SCOPED_TRACE(std::format("w4a8_zero_block id={}", decode::DecoderName(id)));

    // 1) W4A8 INT8: k=0..15 is all-zero weight block with x[0]=2^120;
    //    k=16 (next 16-element block) has w[16]=1.0, x[16]=1.0, sb=1, ts=65536 -> exact 65536.0.
    const auto w16 = make_single_weight(id, 16U, kTs);
    const auto u16 = make_single_weight(id, 16U, 1.0F);
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                                     std::uint64_t{4}, std::uint64_t{8}}) {
      SCOPED_TRACE(std::format("w4a8 rows={}", rows));
      std::vector<float> x_host(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_host[(r * kK) + 0U] = kTwo120;
        x_host[(r * kK) + 16U] = 1.0F;
      }
      const Buffer x_dev(x_host);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
      const Buffer scratch(sb);
      const Buffer y_plain(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w16->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = kK,
                                        .y = y_plain.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr)
                      .has_value());
      const Buffer y_glu(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w16->weight(),
                                           .gate_first = 0,
                                           .up = u16->weight(),
                                           .up_first = 0,
                                           .outputs = kNOut,
                                           .glu = {.kind = ir::GluKind::kSwiGlu},
                                           .x = x_dev.as<float>(),
                                           .rows = rows,
                                           .x_stride = kK,
                                           .y = y_glu.as<float>(),
                                           .y_stride = kNOut},
                                          decode::W4A8Input::kInt8, scratch.as<void>(), sb, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_plain = y_plain.Get<float>();
      const auto got_glu = y_glu.Get<float>();
      for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got_plain[i])) << "w4a8 plain i=" << i;
        ASSERT_FLOAT_EQ(got_plain[i], kTs) << "w4a8 plain i=" << i;
        ASSERT_TRUE(std::isfinite(got_glu[i])) << "w4a8 glu i=" << i;
        ASSERT_FLOAT_EQ(got_glu[i], kTs) << "w4a8 glu i=" << i;
      }
    }

    // 1b) W4A8 INT8 nonzero integer dot with extreme combined exponent
    //     (M3.7 re-review Finding #3): x=[127 * 2^121, 2^121], w=[0, 0.5],
    //     sb=2^-9 (UE4M3 0x01), ts=2^16 -> exact 2^127 at M=1 and M=3 (dense & GLU).
    {
      const float kTwo121 = std::ldexp(1.0F, 121);
      const float kTwo127 = std::ldexp(1.0F, 127);
      const float kTwoNeg111 = std::ldexp(1.0F, -111);
      const auto make_k1_half_weight = [&](float ts) {
        HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
        for (std::size_t i = 0; i < host.roles.size(); ++i) {
          if (host.roles[i] == PartRole::kCodes) {
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
            for (std::uint64_t row = 0; row < kNOut; ++row) {
              // k=0 is low nibble (0.0), k=1 is high nibble (0x1 == E2M1 0.5).
              host.bytes[i][(row * (kK / 2U)) + 0U] = static_cast<std::byte>(0x10U);
            }
          } else if (host.roles[i] == PartRole::kBlockScales) {
            // UE4M3 0x01 == 2^-9.
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x01U));
          } else if (host.roles[i] == PartRole::kTensorScale) {
            for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
                 off += sizeof(float)) {
              std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
            }
          }
        }
        return Upload(host);
      };
      const auto w_ext = make_k1_half_weight(kTs);
      const auto u_ext = make_k1_half_weight(kTwoNeg111);
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}}) {
        SCOPED_TRACE(std::format("w4a8_extreme_nonzero rows={}", rows));
        std::vector<float> x_host(rows * kK, 0.0F);
        for (std::uint64_t r = 0; r < rows; ++r) {
          x_host[(r * kK) + 0U] = 127.0F * kTwo121;
          x_host[(r * kK) + 1U] = kTwo121;
        }
        const Buffer x_dev(x_host);
        const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
        const Buffer scratch(sb);
        const Buffer y_plain(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_ext->weight(),
                                          .first = 0,
                                          .outputs = kNOut,
                                          .x = x_dev.as<float>(),
                                          .rows = rows,
                                          .x_stride = kK,
                                          .y = y_plain.as<float>(),
                                          .y_stride = kNOut,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = sb},
                                         decode::W4A8Input::kInt8, nullptr)
                        .has_value());
        const Buffer y_glu(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w_ext->weight(),
                                             .gate_first = 0,
                                             .up = u_ext->weight(),
                                             .up_first = 0,
                                             .outputs = kNOut,
                                             .glu = {.kind = ir::GluKind::kSwiGlu},
                                             .x = x_dev.as<float>(),
                                             .rows = rows,
                                             .x_stride = kK,
                                             .y = y_glu.as<float>(),
                                             .y_stride = kNOut},
                                            decode::W4A8Input::kInt8, scratch.as<void>(), sb,
                                            nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got_plain = y_plain.Get<float>();
        const auto got_glu = y_glu.Get<float>();
        for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got_plain[i])) << "w4a8_ext plain i=" << i;
          ASSERT_FLOAT_EQ(got_plain[i], kTwo127) << "w4a8_ext plain i=" << i;
          ASSERT_TRUE(std::isfinite(got_glu[i])) << "w4a8_ext glu i=" << i;
          ASSERT_FLOAT_EQ(got_glu[i], kTwo127) << "w4a8_ext glu i=" << i;
        }
      }
    }

    // 2) Nvfp4Sm86Int8DensePipeKernel: k=0..63 is all-zero BK=64 block with x[0]=2^120;
    //    k=64 (next BK=64 block) has w[64]=1.0, x[64]=1.0, sb=1, ts=65536 -> exact 65536.0.
    constexpr std::uint64_t kPipeRows = 64;
    const auto w64 = make_single_weight(id, 64U, kTs);
    const auto u64 = make_single_weight(id, 64U, 1.0F);
    std::vector<float> xf(kPipeRows * kK, 0.0F);
    std::vector<std::uint16_t> xb(kPipeRows * kK, 0U);
    for (std::uint64_t r = 0; r < kPipeRows; ++r) {
      xf[(r * kK) + 0U] = kTwo120;
      xf[(r * kK) + 64U] = 1.0F;
      xb[(r * kK) + 0U] = float_to_bf16(kTwo120);
      xb[(r * kK) + 64U] = float_to_bf16(1.0F);
    }
    const Buffer xf_dev(xf);
    const Buffer xb_dev(xb);
    const auto w_op = Checked(decode::OperandOf(w64->weight()));
    const auto u_op = Checked(decode::OperandOf(u64->weight()));
    const Buffer int8_scratch((kPipeRows * kK) + 256U + (kPipeRows * (kK / 64U) * sizeof(float)));

    for (const bool bf16_in : {false, true}) {
      SCOPED_TRACE(std::format("int8_pipe bf16_in={}", bf16_in));
      const Buffer y_i8(kPipeRows * kNOut * sizeof(float));
      decode::Args a_i8{};
      a_i8.w = w_op;
      a_i8.first = 0;
      a_i8.outputs = kNOut;
      a_i8.rows = kPipeRows;
      a_i8.x = bf16_in ? nullptr : xf_dev.as<float>();
      a_i8.x_bf16 = bf16_in ? xb_dev.as<void>() : nullptr;
      a_i8.x_stride = kK;
      a_i8.y = y_i8.as<float>();
      a_i8.y_stride = kNOut;
      a_i8.prepared = int8_scratch.as<void>();
      if (auto r = decode::TryLaunchNvfp4Sm86Int8Pipe(a_i8, is_atoms, nullptr)) {
        ASSERT_TRUE(r->has_value()) << r->error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_i8.Get<float>();
        for (std::uint64_t i = 0; i < kPipeRows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got[i])) << "int8_pipe i=" << i;
          ASSERT_FLOAT_EQ(got[i], kTs) << "int8_pipe i=" << i;
        }
      }
      const Buffer y_i8_glu(kPipeRows * kNOut * sizeof(float));
      a_i8.w2 = u_op;
      a_i8.first2 = 0;
      a_i8.glu = 0U;
      a_i8.y = y_i8_glu.as<float>();
      if (auto r = decode::TryLaunchNvfp4Sm86Int8PipeGlu(a_i8, is_atoms, nullptr)) {
        ASSERT_TRUE(r->has_value()) << r->error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_i8_glu.Get<float>();
        for (std::uint64_t i = 0; i < kPipeRows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got[i])) << "int8_pipe_glu i=" << i;
          ASSERT_FLOAT_EQ(got[i], kTs) << "int8_pipe_glu i=" << i;
        }
      }
    }
  }
}

// Regression (M3.7 re-review Findings #1, #2, #3, #4):
// - Mixed activation magnitudes within the same 8 and 16 lanes on small-row
//   NVFP4 decode (x=[1, 2^-26] with ts=2^26, x=[FLT_MAX, 2^-127] with ts=2^127,
//   and x=[1, 2^-9] staying on the FP16 fast path).
// - Overflow-before-cancellation (v = 127 * 2^120, x[0] = -v, x[16]=x[17]=v,
//   w=2 at those 3 positions, unit scales -> exact 2v) on both default 3-row
//   decode and opt-in W4A8 at M=1 and M=3 (split & atoms).
TEST_F(DecodeGpuTest, Nvfp4SmallMAndW4A8MixedMagnitudeAndCancellationExact) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  constexpr std::uint64_t kSmallRows = 3;
  const float kFltMax = std::numeric_limits<float>::max();
  const float kTwoNeg9 = std::ldexp(1.0F, -9);
  const float kTwoNeg26 = std::ldexp(1.0F, -26);
  const float kTwo26 = std::ldexp(1.0F, 26);
  const float kTwoNeg127 = std::ldexp(1.0F, -127);
  const float kTwo127 = std::ldexp(1.0F, 127);
  const float kV = 127.0F * std::ldexp(1.0F, 120);

  const auto make_weight_pairs =
      [&](DecoderId id, const std::vector<std::pair<std::uint64_t, std::uint8_t>>& nibbles,
          float ts) {
        HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
        for (std::size_t i = 0; i < host.roles.size(); ++i) {
          if (host.roles[i] == PartRole::kCodes) {
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
            for (std::uint64_t row = 0; row < kNOut; ++row) {
              for (const auto& [k_pos, nib] : nibbles) {
                const std::uint64_t off = (row * (kK / 2U)) + (k_pos / 2U);
                auto cur = static_cast<std::uint8_t>(host.bytes[i][off]);
                if ((k_pos & 1U) == 0U) {
                  cur = static_cast<std::uint8_t>((cur & 0xF0U) | (nib & 0x0FU));
                } else {
                  cur = static_cast<std::uint8_t>((cur & 0x0FU) | ((nib & 0x0FU) << 4U));
                }
                host.bytes[i][off] = static_cast<std::byte>(cur);
              }
            }
          } else if (host.roles[i] == PartRole::kBlockScales) {
            // UE4M3 0x38 == 1.0
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
          } else if (host.roles[i] == PartRole::kTensorScale) {
            for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
                 off += sizeof(float)) {
              std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
            }
          }
        }
        return Upload(host);
      };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));

    // 1) Mixed magnitudes within 8 lanes (k=0,1) and within 16 lanes (k=0,9)
    for (const std::uint64_t small_k : {std::uint64_t{1}, std::uint64_t{9}}) {
      // 1a) x=[1, 2^-26], w=[0, 1], sb=1, ts=2^26 -> exact 1.0
      {
        const auto w = make_weight_pairs(id, {{small_k, 0x02U}}, kTwo26);
        std::vector<float> x_h(kSmallRows * kK, 0.0F);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          x_h[(r * kK) + 0U] = 1.0F;
          x_h[(r * kK) + small_k] = kTwoNeg26;
        }
        const Buffer x_dev(x_h);
        const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 1.0F) << "mixed_2neg26 small_k=" << small_k << " i=" << i;
        }
      }

      // 1b) x=[FLT_MAX, 2^-127], w=[0, 1], sb=1, ts=2^127 -> exact 1.0
      {
        const auto w = make_weight_pairs(id, {{small_k, 0x02U}}, kTwo127);
        std::vector<float> x_h(kSmallRows * kK, 0.0F);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          x_h[(r * kK) + 0U] = kFltMax;
          x_h[(r * kK) + small_k] = kTwoNeg127;
        }
        const Buffer x_dev(x_h);
        const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 1.0F) << "mixed_fltmax_2neg127 small_k=" << small_k << " i=" << i;
        }
      }

      // 1c) x=[1, 2^-9], w=[1, 1], sb=1, ts=1 -> exact 1.0 + 2^-9 (FP16 fast path)
      {
        const auto w = make_weight_pairs(id, {{0U, 0x02U}, {small_k, 0x02U}}, 1.0F);
        std::vector<float> x_h(kSmallRows * kK, 0.0F);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          x_h[(r * kK) + 0U] = 1.0F;
          x_h[(r * kK) + small_k] = kTwoNeg9;
        }
        const Buffer x_dev(x_h);
        const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 1.0F + kTwoNeg9)
              << "mixed_2neg9 small_k=" << small_k << " i=" << i;
        }
      }
    }

    // 2) Overflow-before-cancellation: v = 127 * 2^120, x[0] = -v, x[16] = x[17] = v,
    //    w = 2.0 (nibble 0x04) at positions 0, 16, 17, unit scales -> exact 2v.
    const auto w_cancel = make_weight_pairs(id, {{0U, 0x04U}, {16U, 0x04U}, {17U, 0x04U}}, 1.0F);
    {
      std::vector<float> x_h(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        x_h[(r * kK) + 0U] = -kV;
        x_h[(r * kK) + 16U] = kV;
        x_h[(r * kK) + 17U] = kV;
      }
      const Buffer x_dev(x_h);
      const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w_cancel->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "smallm_cancel i=" << i << " v=" << got[i];
        ASSERT_FLOAT_EQ(got[i], 2.0F * kV) << "smallm_cancel i=" << i;
      }
    }

    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}}) {
      std::vector<float> x_h(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_h[(r * kK) + 0U] = -kV;
        x_h[(r * kK) + 16U] = kV;
        x_h[(r * kK) + 17U] = kV;
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
      const Buffer scratch(sb);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_cancel->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = kK,
                                        .y = y_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "w4a8_cancel rows=" << rows << " i=" << i;
        ASSERT_FLOAT_EQ(got[i], 2.0F * kV) << "w4a8_cancel rows=" << rows << " i=" << i;
      }
    }
  }
}

// Regression (M3.7 re-review Findings #1, #2, #3, #4):
// - Small-M NVFP4 FP16 subnormal activations ([2^-24, 2^-14)) stay on FP16 MMA
//   (x=[1, 1+2^-9, 2^-15], w=[-1, 1, 0], ts=512 -> exact 1.0) and out-of-FP16
//   activations (2^-26) fall back to FP64 without BF16 rounding of 1+2^-9.
// - Small-M NVFP4 within-block extreme-value cancellation in both orders
//   (v = 127 * 2^120, x=[v, v, -v] and x=[-v, v, v], w=[2, 2, 2] -> exact 2v).
// - Opt-in W4A8 cross-lane cancellation (x[0]=-127, x[64]=x[65]=127, w=2,
//   ts=2^120 -> exact 254 * 2^120) and subnormal activation scale
//   (x[0]=127 * 2^-149, w=2, ts=2^126 -> exact 254 * 2^-23) at M=1 and M=3.
TEST_F(DecodeGpuTest, Nvfp4SmallMFp16SubnormalAndW4A8CrossLaneSubnormalExact) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  constexpr std::uint64_t kSmallRows = 3;
  const float kTwoNeg9 = std::ldexp(1.0F, -9);
  const float kTwoNeg15 = std::ldexp(1.0F, -15);
  const float kTwoNeg26 = std::ldexp(1.0F, -26);
  const float kTwoNeg149 = std::ldexp(1.0F, -149);
  const float kTwo120 = std::ldexp(1.0F, 120);
  const float kTwo126 = std::ldexp(1.0F, 126);
  const float kV = 127.0F * kTwo120;

  const auto make_weight_pairs =
      [&](DecoderId id, const std::vector<std::pair<std::uint64_t, std::uint8_t>>& nibbles,
          float ts) {
        HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
        for (std::size_t i = 0; i < host.roles.size(); ++i) {
          if (host.roles[i] == PartRole::kCodes) {
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
            for (std::uint64_t row = 0; row < kNOut; ++row) {
              for (const auto& [k_pos, nib] : nibbles) {
                const std::uint64_t off = (row * (kK / 2U)) + (k_pos / 2U);
                auto cur = static_cast<std::uint8_t>(host.bytes[i][off]);
                if ((k_pos & 1U) == 0U) {
                  cur = static_cast<std::uint8_t>((cur & 0xF0U) | (nib & 0x0FU));
                } else {
                  cur = static_cast<std::uint8_t>((cur & 0x0FU) | ((nib & 0x0FU) << 4U));
                }
                host.bytes[i][off] = static_cast<std::byte>(cur);
              }
            }
          } else if (host.roles[i] == PartRole::kBlockScales) {
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
          } else if (host.roles[i] == PartRole::kTensorScale) {
            for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
                 off += sizeof(float)) {
              std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
            }
          }
        }
        return Upload(host);
      };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));

    // Finding #1: w=[-1, 1, 0] (nibbles 0x0A, 0x02, 0x00), ts=512,
    // x=[1, 1+2^-9, 2^-15] (FP16 subnormal fast path) and x=[1, 1+2^-9, 2^-26] (FP64 fallback).
    const auto w_f1 = make_weight_pairs(id, {{0U, 0x0AU}, {1U, 0x02U}}, 512.0F);
    for (const float third : {kTwoNeg15, kTwoNeg26}) {
      std::vector<float> x_h(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        x_h[(r * kK) + 0U] = 1.0F;
        x_h[(r * kK) + 1U] = 1.0F + kTwoNeg9;
        x_h[(r * kK) + 2U] = third;
      }
      const Buffer x_dev(x_h);
      const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w_f1->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_FLOAT_EQ(got[i], 1.0F) << "finding1 third=" << third << " i=" << i;
      }
    }

    // Finding #2: within-block cancellation in both orders:
    // x=[v, v, -v] and x=[-v, v, v], w=[2, 2, 2] (nibble 0x04), unit scales -> exact 2v.
    const auto w_f2 = make_weight_pairs(id, {{0U, 0x04U}, {1U, 0x04U}, {2U, 0x04U}}, 1.0F);
    for (const bool neg_first : {false, true}) {
      std::vector<float> x_h(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        x_h[(r * kK) + 0U] = neg_first ? -kV : kV;
        x_h[(r * kK) + 1U] = kV;
        x_h[(r * kK) + 2U] = neg_first ? kV : -kV;
      }
      const Buffer x_dev(x_h);
      const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w_f2->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "finding2 neg_first=" << neg_first << " i=" << i;
        ASSERT_FLOAT_EQ(got[i], 2.0F * kV) << "finding2 neg_first=" << neg_first << " i=" << i;
      }
    }

    // Finding #3: W4A8 cross-lane cancellation (and same-lane cancellation):
    // x[0]=-127, x[pos]=x[pos+1]=127, w=2 at those 3 positions, unit block scales,
    // ts=2^120 -> exact 254 * 2^120 at M=1 and M=3.
    for (const std::uint64_t pos : {std::uint64_t{16}, std::uint64_t{64}}) {
      const auto w_f3 =
          make_weight_pairs(id, {{0U, 0x04U}, {pos, 0x04U}, {pos + 1U, 0x04U}}, kTwo120);
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}}) {
        std::vector<float> x_h(rows * kK, 0.0F);
        for (std::uint64_t r = 0; r < rows; ++r) {
          x_h[(r * kK) + 0U] = -127.0F;
          x_h[(r * kK) + pos] = 127.0F;
          x_h[(r * kK) + pos + 1U] = 127.0F;
        }
        const Buffer x_dev(x_h);
        const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
        const Buffer scratch(sb);
        const Buffer y_dev(rows * kNOut * sizeof(float));
        ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_f3->weight(),
                                          .first = 0,
                                          .outputs = kNOut,
                                          .x = x_dev.as<float>(),
                                          .rows = rows,
                                          .x_stride = kK,
                                          .y = y_dev.as<float>(),
                                          .y_stride = kNOut,
                                          .scratch = scratch.as<void>(),
                                          .scratch_bytes = sb},
                                         decode::W4A8Input::kInt8, nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got[i]))
              << "finding3 pos=" << pos << " rows=" << rows << " i=" << i;
          ASSERT_FLOAT_EQ(got[i], 254.0F * kTwo120)
              << "finding3 pos=" << pos << " rows=" << rows << " i=" << i;
        }
      }
    }

    // Finding #4: W4A8 subnormal activation scale:
    // x[0] = 127 * 2^-149, w[0] = 2, unit block scale, ts = 2^126 -> exact 254 * 2^-23.
    const auto w_f4 = make_weight_pairs(id, {{0U, 0x04U}}, kTwo126);
    const float kWantF4 = 254.0F * std::ldexp(1.0F, -23);
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}}) {
      std::vector<float> x_h(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_h[(r * kK) + 0U] = 127.0F * kTwoNeg149;
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
      const Buffer scratch(sb);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_f4->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = kK,
                                        .y = y_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "finding4 rows=" << rows << " i=" << i;
        ASSERT_FLOAT_EQ(got[i], kWantF4) << "finding4 rows=" << rows << " i=" << i;
      }
    }
  }
}

// GPU milliseconds per RunVector of `weight` on `x`: 4 warmup launches, then
// the mean of 16. For the `timing` cases.
void TimeRunVector(const decode::Weight& weight, std::uint64_t outputs, std::uint64_t rows,
                   std::uint64_t k, const float* x, float* y, float& ms_per_run) {
  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
  for (int i = 0; i < 20; ++i) {
    if (i == 4) {
      EXPECT_EQ(cudaEventRecord(ev0), cudaSuccess);
    }
    EXPECT_TRUE(decode::RunVector({.weight = weight,
                                   .first = 0,
                                   .outputs = outputs,
                                   .x = x,
                                   .rows = rows,
                                   .x_stride = k,
                                   .y = y,
                                   .y_stride = outputs,
                                   .vector_path = decode::VectorPath::kAutoRows},
                                  nullptr)
                    .has_value());
  }
  EXPECT_EQ(cudaEventRecord(ev1), cudaSuccess);
  EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
  float ms = 0.0F;
  EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
  ms_per_run = ms / 16.0F;
  EXPECT_EQ(cudaEventDestroy(ev0), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(ev1), cudaSuccess);
}

// Per-tile overflow of BOTH prescaled ([2^-24, 32]) and unscaled ([2^-14, 8192])
// without triggering Sm86ElemWholeF64 ([2^-45, 2^18]): 30 cancelling +/-16384 values
// plus one 2^-25 remainder per row in tile 0 (93 > kMaxExcept=64 in both modes).
std::vector<float> MakeExceptionOverflowInput(std::uint64_t rows, std::uint64_t k_dim) {
  std::vector<float> x(rows * k_dim, 0.0F);
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t k = 0; k < 15U; ++k) {
      x[(r * k_dim) + (k * 16U) + 3U] = 16384.0F;
      x[(r * k_dim) + (k * 16U) + 4U] = -16384.0F;
    }
    x[(r * k_dim) + 250U] = static_cast<float>(r + 1U) * std::ldexp(1.0F, -25);
  }
  return x;
}

// Normal values with, in each 512-K tile, 75 subnormal-range values in
// [2^-24, 2^-14) and 7 values > 32.
template <class Rng>
std::vector<float> MakeMixedTinyInput(std::uint64_t rows, std::uint64_t k_dim, Rng& rng) {
  std::uniform_real_distribution<float> norm_dist(std::ldexp(1.0F, -14), 2.0F);
  std::uniform_real_distribution<float> sub_dist(std::ldexp(1.0F, -24), std::ldexp(1.0F, -14));
  std::vector<float> x(rows * k_dim);
  for (std::uint64_t i = 0; i < rows * k_dim; ++i) {
    x[i] = (((i & 1U) == 0U) ? 1.0F : -1.0F) * norm_dist(rng);
  }
  for (std::uint64_t tile = 0; tile < k_dim / 512U; ++tile) {
    const std::uint64_t k0 = tile * 512U;
    for (std::uint64_t j = 0; j < 75U; ++j) {
      const std::uint64_t r = j % rows;
      const std::uint64_t k = k0 + ((j * 6U) % 512U);
      x[(r * k_dim) + k] = (((j & 1U) == 0U) ? 1.0F : -1.0F) * sub_dist(rng);
    }
    for (std::uint64_t j = 0; j < 7U; ++j) {
      const std::uint64_t r = j % rows;
      const std::uint64_t k = k0 + 5U + (j * 64U);
      x[(r * k_dim) + k] =
          (((j & 1U) == 0U) ? 1.0F : -1.0F) * (40.0F + (static_cast<float>(j) * 11.0F));
    }
  }
  return x;
}

// An all-normal input, and the same with 40 x (+/-2^-25) and 40 x (+/-16384) in
// tile 0 (k in [0, 128)), so BOTH prescaled and unscaled exception counts exceed
// 64 for any kWarpsK in {1, 2, 4}, without triggering Sm86ElemWholeF64.
struct TileOverflowInputs {
  std::vector<float> ordinary;
  std::vector<float> overflowing;
};

template <class Rng>
TileOverflowInputs MakeTileOverflowInputs(std::uint64_t rows, std::uint64_t k_dim, Rng& rng) {
  std::uniform_real_distribution<float> norm_dist(std::ldexp(1.0F, -10), 2.0F);
  TileOverflowInputs x;
  x.ordinary.resize(rows * k_dim);
  for (std::uint64_t i = 0; i < rows * k_dim; ++i) {
    x.ordinary[i] = (((i & 1U) == 0U) ? 1.0F : -1.0F) * norm_dist(rng);
  }
  x.overflowing = x.ordinary;
  for (std::uint64_t j = 0; j < 40U; ++j) {
    const std::uint64_t r0 = j % rows;
    const std::uint64_t k0 = (j / rows) * 2U;
    x.overflowing[(r0 * k_dim) + k0] = (((j & 1U) == 0U) ? 1.0F : -1.0F) * std::ldexp(1.0F, -25);
    x.overflowing[(r0 * k_dim) + k0 + 1U] = (((j & 1U) == 0U) ? 1.0F : -1.0F) * 16384.0F;
  }
  return x;
}

// Regression (M3.7 re-review Findings #1 and #2 on Nvfp4Sm86SmallMMmaKernel):
// - Finding #2: M=3, K=N=256, every activation = 1.25 * 2^-24, all weights = 1.0,
//   unit block & tensor scales -> exact 1.25 * 2^-16 in all 768 outputs (split & atoms),
//   with zero FP16 subnormal significand loss.
// - Finding #1: M=3, K=N=4096 with 4 values at 2^-26 and 800 values in [2^-24, 2^-14)
//   mixed with normal activations -> isolated per-tile without falling back to whole-row
//   FP64, matching FP64 reference within rel_rms < 5e-5 in both split & atoms.
TEST_F(DecodeGpuTest, Nvfp4SmallMIsolatesSubnormalAndMixedTinyActivations) {
  constexpr std::uint64_t kSmallRows = 3;

  // Finding #2: all-subnormal-range activation (1.25 * 2^-24), M=3, K=N=256.
  {
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kNOut = 256;
    const float kXVal = 1.25F * std::ldexp(1.0F, -24);
    const float kWant = 1.25F * std::ldexp(1.0F, -16);
    const float kOne = 1.0F;
    const std::vector<float> x_h(kSmallRows * kK, kXVal);
    const Buffer x_dev(x_h);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("finding2 id={}", decode::DecoderName(id)));
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          // E2M1 nibble 0x2 = +1.0; two nibbles per byte -> 0x22.
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
          }
        }
      }
      const auto w = Upload(host);
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_FLOAT_EQ(got[i], kWant) << "i=" << i;
      }
    }
  }

  // Finding #1: M=3, K=N=4096 mixed with 4 values at 2^-26 and 800 values in [2^-24, 2^-14).
  {
    constexpr std::uint64_t kK = 4096;
    constexpr std::uint64_t kNOut = 4096;
    constexpr std::uint64_t kTotalX = kSmallRows * kK;
    std::uniform_real_distribution<float> normal_mag(std::ldexp(1.0F, -14), 1.0F);
    std::uniform_real_distribution<float> sub_mag(std::ldexp(1.0F, -24), std::ldexp(1.0F, -14));
    std::vector<float> x_h(kTotalX);
    for (std::uint64_t i = 0; i < kTotalX; ++i) {
      const float sign = ((i & 1U) == 0U) ? 1.0F : -1.0F;
      x_h[i] = sign * normal_mag(rng_);
    }
    // Place 800 subnormal-range values spread across all rows & tiles.
    for (std::uint64_t j = 0; j < 800U; ++j) {
      const std::uint64_t idx = (j * 15U + 3U) % kTotalX;
      const float sign = ((j & 1U) == 0U) ? 1.0F : -1.0F;
      x_h[idx] = sign * sub_mag(rng_);
    }
    // Place 4 tiny values at 2^-26 across different rows & tiles.
    const float kTwoNeg26 = std::ldexp(1.0F, -26);
    x_h[7U] = kTwoNeg26;
    x_h[kK + 1029U] = -kTwoNeg26;
    x_h[(2U * kK) + 2571U] = kTwoNeg26;
    x_h[(2U * kK) + 4091U] = -kTwoNeg26;

    const Buffer x_dev(x_h);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("finding1 id={}", decode::DecoderName(id)));
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();

      // Compute both exact FP64 reference and FP16-normal/F32-isolated reference:
      // uniform [2^-14, 1.0] inputs have theoretical FP16 rounding rel_rms ~ 1.84e-4,
      // while the isolated F32 exception path must match the exact mixed reference to < 1e-5.
      const auto f16_if_normal = [](float v) -> double {
        const float av = std::fabs(v);
        if (av == 0.0F || (av >= std::ldexp(1.0F, -14) && av <= 32768.0F)) {
          return static_cast<double>(static_cast<float>(__float2half(v)));
        }
        return static_cast<double>(v);
      };
      double err_sq = 0.0;
      double ref_sq = 0.0;
      double mix_err_sq = 0.0;
      for (std::uint64_t o = 0; o < kNOut; ++o) {
        const auto wrow = w->row(0, o);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          double sum = 0.0;
          double mix_sum = 0.0;
          const float* xp = x_h.data() + (r * kK);
          for (std::uint64_t k = 0; k < kK; ++k) {
            const double wf = static_cast<double>(wrow[k]);
            sum += wf * static_cast<double>(xp[k]);
            mix_sum += wf * f16_if_normal(xp[k]);
          }
          const double got_v = static_cast<double>(got[(r * kNOut) + o]);
          const double d = got_v - sum;
          const double dm = got_v - mix_sum;
          err_sq += d * d;
          mix_err_sq += dm * dm;
          ref_sq += sum * sum;
        }
      }
      const double rel_rms = std::sqrt(err_sq / ref_sq);
      const double mix_rel_rms = std::sqrt(mix_err_sq / ref_sq);
      EXPECT_LT(rel_rms, 2.5e-4) << "rel_rms=" << rel_rms;
      // Full-F32 paths (e.g. GB10 vector) match exact FP64 (rel_rms < 1e-5);
      // FP16-MMA paths (sm_86/sm_89) match FP16-rounded mix_sum (< 1e-5).
      EXPECT_LT(std::min(rel_rms, mix_rel_rms), 1e-5)
          << "rel_rms=" << rel_rms << " mix_rel_rms=" << mix_rel_rms;
    }
  }

  // (a) Dominant isolated exceptions in Sm86AccumTileExcept (|x| in (32, 1000] across
  //     multiple rows m=0..2 and warp slices wk=0..3) + (b) exception-buffer overflow
  //     promotion to whole-K FP64 (> 64 exceptions in tile 0, normal in tile 1), split & atoms.
  {
    constexpr std::uint64_t kK = 1024;
    constexpr std::uint64_t kNOut = 256;
    const float kOne = 1.0F;
    const auto make_const_weight = [&](DecoderId id, std::uint8_t code_byte,
                                       std::uint8_t scale_byte, float ts) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    // (a) Dominant isolated exceptions across rows & wk slices (all weights = 1.0, unit scales).
    std::vector<float> x_dom(kSmallRows * kK, 0.25F);
    // Tile 0 (k in 0..511): place isolated outliers in wk=0,1,2,3 across rows 0,1,2.
    x_dom[(0U * kK) + 5U] = 128.0F;
    x_dom[(0U * kK) + 135U] = -96.0F;
    x_dom[(1U * kK) + 263U] = 512.0F;
    x_dom[(2U * kK) + 391U] = -256.0F;
    // Tile 1 (k in 512..1023): more isolated outliers across rows & wk slices.
    x_dom[(1U * kK) + 517U] = 200.0F;
    x_dom[(2U * kK) + 647U] = -150.0F;
    x_dom[(0U * kK) + 903U] = 64.0F;

    // (b) Per-tile overflow of BOTH prescaled ([2^-24, 32]) and unscaled ([2^-14, 8192])
    //     without triggering Sm86ElemWholeF64 ([2^-45, 2^18]): 30 cancelling +/-16384 values
    //     plus one 2^-25 remainder per row in tile 0 (93 > kMaxExcept=64 in both modes).
    //     In F32/FP16, 16384 + 2^-25 rounds to 16384 and erases the remainder; only the
    //     promoted whole-K FP64 fallback preserves exact (r + 1) * 2^-25.
    const std::vector<float> x_ovf = MakeExceptionOverflowInput(kSmallRows, kK);

    // (c) Cross-tile cancellation at max w=6 (0x77), max sc=448 (0x7E), ts = 1.9 * 2^80:
    //     52 * (+2^30) in tile 0 + 52 * (-2^30) in tile 1 -> exact 0.0f.
    const float kTsMax = 1.9F * std::ldexp(1.0F, 80);
    const float kTwo30 = std::ldexp(1.0F, 30);
    std::vector<float> x_cancel(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      for (std::uint64_t k = 0; k < 52U; ++k) {
        x_cancel[(r * kK) + k] = kTwo30;
        x_cancel[(r * kK) + 512U + k] = -kTwo30;
      }
    }

    const Buffer x_dom_dev(x_dom);
    const Buffer x_ovf_dev(x_ovf);
    const Buffer x_cancel_dev(x_cancel);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("isolation_edge id={}", decode::DecoderName(id)));
      const auto w_unit = make_const_weight(id, 0x22U, 0x38U, kOne);

      // Verify (a) dominant isolated exceptions.
      ASSERT_TRUE(decode::RunVector({.weight = w_unit->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dom_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto got = y_dev.Get<float>();
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        double want = 0.0;
        for (std::uint64_t k = 0; k < kK; ++k) want += static_cast<double>(x_dom[(r * kK) + k]);
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + o], static_cast<float>(want))
              << "dom r=" << r << " o=" << o;
        }
      }

      // Verify (b) exception-buffer overflow routes to tile-local F32
      // (Sm86AccumTileF32FromRegs1, NOT whole-row FP64): Higham forward-error
      // bound <= 1e-5 * sum(|w_i * x_i|); its latency is
      // Nvfp4SmallMExceptionOverflowTileLocalFast.
      ASSERT_TRUE(decode::RunVector({.weight = w_unit->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_ovf_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      got = y_dev.Get<float>();
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        double want = 0.0;
        double abs_sum = 0.0;
        for (std::uint64_t k = 0; k < kK; ++k) {
          const double v = static_cast<double>(x_ovf[(r * kK) + k]);
          want += v;
          abs_sum += std::fabs(v);
        }
        const double tol = 1e-5 * abs_sum;
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          const float g = got[(r * kNOut) + o];
          ASSERT_TRUE(std::isfinite(g)) << "ovf r=" << r << " o=" << o;
          ASSERT_LE(std::fabs(static_cast<double>(g) - want), tol)
              << "ovf r=" << r << " o=" << o << " got=" << g << " want=" << want;
        }
      }
      // Verify (c) cross-tile cancellation at max w=6, sc=448, ts=1.9*2^80, |x|=2^30.
      const auto w_max = make_const_weight(id, 0x77U, 0x7EU, kTsMax);
      ASSERT_TRUE(decode::RunVector({.weight = w_max->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_cancel_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "cancel i=" << i;
        ASSERT_FLOAT_EQ(got[i], 0.0F) << "cancel i=" << i;
      }
    }
  }

  // Finding #1 regression: sparse NVFP4 exception cancellation must preserve exact
  // small terms in FP64 regardless of atomic insertion order across threads.
  {
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kNOut = 256;
    const float kTs25 = std::ldexp(1.0F, 25);
    const float kTiny25 = std::ldexp(1.0F, -25);
    const auto make_const = [&](DecoderId id, std::uint8_t code_byte, std::uint8_t scale_byte,
                                float ts) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    std::vector<float> x_case1(kSmallRows * kK, 0.0F);
    std::vector<float> x_case2(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_case1[(r * kK) + 0U] = 64.0F;
      x_case1[(r * kK) + 1U] = -64.0F;
      x_case1[(r * kK) + 8U] = kTiny25;

      x_case2[(r * kK) + 0U] = 65536.0F;
      x_case2[(r * kK) + 1U] = -65536.0F;
      x_case2[(r * kK) + 8U] = kTiny25;
    }
    const Buffer x1_dev(x_case1);
    const Buffer x2_dev(x_case2);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("finding1 id={}", decode::DecoderName(id)));
      const auto w = make_const(id, 0x22U, 0x38U, kTs25);
      for (const Buffer* x_buf : {&x1_dev, &x2_dev}) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_buf->as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 1.0F) << "i=" << i;
        }
      }
    }
  }

  // Finding #2 regression: (a) K=256 (kWarpsK=2) warp partials of 2^-150 must stay
  // in double through the CTA reduction to produce exact 2^-149 (plain & GLU);
  // (b) K=1,048,576 cancelling inputs must produce exact 0.0f (not NaN) in plain & GLU.
  {
    constexpr std::uint64_t kKSmall = 256;
    constexpr std::uint64_t kNSmall = 256;
    const auto make_const_sz = [&](DecoderId id, std::uint64_t k, std::uint64_t n,
                                   std::uint8_t code_byte, std::uint8_t scale_byte, float ts) {
      HostWeight host = MakeWeight(id, k, n, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    // (a) K=256: two warp partials (k=0 in wk=0, k=128 in wk=1) of 2^-150 -> 2^-149.
    const float kTwoM70 = std::ldexp(1.0F, -70);
    const float kTwoM80 = std::ldexp(1.0F, -80);
    const float kTwoP71 = std::ldexp(1.0F, 71);
    const float kTwoM149 = std::ldexp(1.0F, -149);
    std::vector<float> x_sub(kSmallRows * kKSmall, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_sub[(r * kKSmall) + 0U] = kTwoM70;
      x_sub[(r * kKSmall) + 128U] = kTwoM70;
    }
    const Buffer x_sub_dev(x_sub);
    const Buffer y_sub_dev(kSmallRows * kNSmall * sizeof(float));
    const float want_glu =
        static_cast<float>((4.0 / (1.0 + std::exp(-4.0))) * static_cast<double>(kTwoM149));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("finding2_subnormal id={}", decode::DecoderName(id)));
      const auto w_up = make_const_sz(id, kKSmall, kNSmall, 0x22U, 0x38U, kTwoM80);
      const auto w_gate = make_const_sz(id, kKSmall, kNSmall, 0x22U, 0x38U, kTwoP71);
      ASSERT_TRUE(decode::RunVector({.weight = w_up->weight(),
                                     .first = 0,
                                     .outputs = kNSmall,
                                     .x = x_sub_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kKSmall,
                                     .y = y_sub_dev.as<float>(),
                                     .y_stride = kNSmall,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto got = y_sub_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNSmall; ++i) {
        ASSERT_EQ(got[i], kTwoM149) << "plain subnormal i=" << i;
      }

      ASSERT_TRUE(decode::RunVectorGlu({.gate = w_gate->weight(),
                                        .gate_first = 0,
                                        .up = w_up->weight(),
                                        .up_first = 0,
                                        .outputs = kNSmall,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_sub_dev.as<float>(),
                                        .rows = kSmallRows,
                                        .x_stride = kKSmall,
                                        .y = y_sub_dev.as<float>(),
                                        .y_stride = kNSmall,
                                        .vector_path = decode::VectorPath::kAutoRows},
                                       nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      got = y_sub_dev.Get<float>();
      for (std::uint64_t i = 0; i < kSmallRows * kNSmall; ++i) {
        ASSERT_EQ(got[i], want_glu) << "glu subnormal i=" << i;
      }
    }

    // (b) K=1,048,576 exact cancellation (plain & fused GLU): must return 0.0f, not NaN.
    constexpr std::uint64_t kKBig = 1048576ULL;
    constexpr std::uint64_t kNBig = 64ULL;
    constexpr std::uint64_t kRowsBig = 2ULL;
    const float kTs80 = std::ldexp(1.0F, 80);
    const float kTwo18 = std::ldexp(1.0F, 18);
    std::vector<float> x_big(kRowsBig * kKBig, 0.0F);
    for (std::uint64_t r = 0; r < kRowsBig; ++r) {
      for (std::uint64_t k = 0; k < kKBig / 2U; ++k) {
        x_big[(r * kKBig) + k] = kTwo18;
        x_big[(r * kKBig) + (kKBig / 2U) + k] = -kTwo18;
      }
    }
    const Buffer x_big_dev(x_big);
    const Buffer y_big_dev(kRowsBig * kNBig * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("finding2_bigk id={}", decode::DecoderName(id)));
      const auto w_big = make_const_sz(id, kKBig, kNBig, 0x77U, 0x7EU, kTs80);
      ASSERT_TRUE(decode::RunVector({.weight = w_big->weight(),
                                     .first = 0,
                                     .outputs = kNBig,
                                     .x = x_big_dev.as<float>(),
                                     .rows = kRowsBig,
                                     .x_stride = kKBig,
                                     .y = y_big_dev.as<float>(),
                                     .y_stride = kNBig,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      auto got = y_big_dev.Get<float>();
      for (std::uint64_t i = 0; i < kRowsBig * kNBig; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "bigk plain i=" << i;
        ASSERT_FLOAT_EQ(got[i], 0.0F) << "bigk plain i=" << i;
      }

      ASSERT_TRUE(decode::RunVectorGlu({.gate = w_big->weight(),
                                        .gate_first = 0,
                                        .up = w_big->weight(),
                                        .up_first = 0,
                                        .outputs = kNBig,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_big_dev.as<float>(),
                                        .rows = kRowsBig,
                                        .x_stride = kKBig,
                                        .y = y_big_dev.as<float>(),
                                        .y_stride = kNBig,
                                        .vector_path = decode::VectorPath::kAutoRows},
                                       nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      got = y_big_dev.Get<float>();
      for (std::uint64_t i = 0; i < kRowsBig * kNBig; ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << "bigk glu i=" << i;
        ASSERT_FLOAT_EQ(got[i], 0.0F) << "bigk glu i=" << i;
      }
    }
  }

  // Finding #3 regression: 64 vs 65 values of 33.0f mixed with 1.0f at M=3, K=N=4096
  // must stay exact on the unscaled 1.0x FP16 MMA fast path with zero exceptions.
  {
    constexpr std::uint64_t kK = 4096;
    constexpr std::uint64_t kNOut = 4096;
    const float kOne = 1.0F;
    const auto make_unit = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
    for (const std::uint64_t n33 : {64ULL, 65ULL}) {
      std::vector<float> x33(kSmallRows * kK, 1.0F);
      for (std::uint64_t i = 0; i < n33; ++i) {
        x33[((i % kSmallRows) * kK) + (i / kSmallRows)] = 33.0F;
      }
      const Buffer x33_dev(x33);
      for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
        SCOPED_TRACE(std::format("finding3 n33={} id={}", n33, decode::DecoderName(id)));
        const auto w = make_unit(id);
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x33_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          double want = 0.0;
          for (std::uint64_t k = 0; k < kK; ++k) want += static_cast<double>(x33[(r * kK) + k]);
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            ASSERT_FLOAT_EQ(got[(r * kNOut) + o], static_cast<float>(want))
                << "n33=" << n33 << " r=" << r << " o=" << o;
          }
        }
      }
    }
  }

  // Re-review Finding #1 regression: M=6 and M=8 with 7 values > 32 AND 75 values in
  // [2^-24, 2^-14) per tile (Llama-3.1-8B layer1.mlp.down_proj pattern) must stay in
  // prescaled mode (7 exceptions <= 64) rather than switching to unscaled (> 64 -> FP64).
  {
    constexpr std::uint64_t kK = 4096;
    constexpr std::uint64_t kNOut = 512;
    for (const std::uint64_t rows : {6ULL, 8ULL}) {
      const std::vector<float> x_mix = MakeMixedTinyInput(rows, kK, rng_);
      const Buffer x_dev(x_mix);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
        SCOPED_TRACE(std::format("rereview_f1 rows={} id={}", rows, decode::DecoderName(id)));
        const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = rows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        double err_sq = 0.0;
        double ref_sq = 0.0;
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          const auto wrow = w->row(0, o);
          for (std::uint64_t r = 0; r < rows; ++r) {
            double sum = 0.0;
            const float* xp = x_mix.data() + (r * kK);
            for (std::uint64_t k = 0; k < kK; ++k) {
              sum += static_cast<double>(wrow[k]) * static_cast<double>(xp[k]);
            }
            const double d = static_cast<double>(got[(r * kNOut) + o]) - sum;
            err_sq += d * d;
            ref_sq += sum * sum;
          }
        }
        const double rel_rms = std::sqrt(err_sq / ref_sq);
        EXPECT_LT(rel_rms, 2.5e-4) << "rel_rms=" << rel_rms;
      }
    }
  }

  // Re-review Finding #2 regression: M=3, K=N=256, unit weights & block scales, ts=4096,
  // x[0] = 32 + 2^-12, x[1] = -32 -> exact 1.0 (both standalone in prescaled mode AND
  // combined with 66 cancelling +/-33 values that force unscaled FP16 + residual isolation).
  {
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kNOut = 256;
    const float kTs = 4096.0F;
    const float kX0 = 32.0F + std::ldexp(1.0F, -12);
    const auto make_const_f2 = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kTs, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    std::vector<float> x_standalone(kSmallRows * kK, 0.0F);
    std::vector<float> x_with_66(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_standalone[(r * kK) + 0U] = kX0;
      x_standalone[(r * kK) + 1U] = -32.0F;
      x_with_66[(r * kK) + 0U] = kX0;
      x_with_66[(r * kK) + 1U] = -32.0F;
      // 3 rows * 22 values = 66 values of +/-33 (> kMaxExcept=64) forcing unscaled mode.
      for (std::uint64_t p = 0; p < 11U; ++p) {
        x_with_66[(r * kK) + 16U + (2U * p)] = 33.0F;
        x_with_66[(r * kK) + 16U + (2U * p) + 1U] = -33.0F;
      }
    }
    const Buffer x_sa_dev(x_standalone);
    const Buffer x_66_dev(x_with_66);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      const auto w = make_const_f2(id);
      for (const bool with66 : {false, true}) {
        SCOPED_TRACE(std::format("rereview_f2 id={} with66={}", decode::DecoderName(id), with66));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = (with66 ? x_66_dev : x_sa_dev).as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 1.0F) << "i=" << i;
        }
      }
    }
  }

  // Re-review Finding #3 regression: M=3, K=1024, N=197, unit weights & ts=1,
  // block scales [128 (0x70), 2^-9 (0x01), 128 (0x70)] -> exact 33/512:
  // (a) standalone x[0]=16384, x[17]=33, x[32]=-16384 (prescaled + double-float isolation);
  // (b) combined with 66 cancelling +/-33 values (forces unscaled FP16 while +/-16384 > 8192
  //     stays isolated in double-float inside Sm86AccumTileExcept).
  {
    constexpr std::uint64_t kK = 1024;
    constexpr std::uint64_t kNOut = 197;
    constexpr std::uint64_t kBlocks = kK / 16U;
    const float kOne = 1.0F;
    const float kWant = 33.0F / 512.0F;
    const auto make_f3_weight = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::vector<std::uint8_t> plain(kNOut * kBlocks, 0x38U);  // 1.0
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            plain[(o * kBlocks) + 0U] = 0x70U;  // 128.0
            plain[(o * kBlocks) + 1U] = 0x01U;  // 2^-9
            plain[(o * kBlocks) + 2U] = 0x70U;  // 128.0
          }
          if (id == DecoderId::kNvfp4Split) {
            for (std::size_t idx = 0; idx < plain.size(); ++idx) {
              host.bytes[i][idx] = static_cast<std::byte>(plain[idx]);
            }
          } else {
            // Re-pack into 128x4 NVFP4 scale atoms matching MakeWeight layout.
            const std::uint64_t atoms_k = kBlocks / 4U;
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
            for (std::uint64_t o = 0; o < kNOut; ++o) {
              for (std::uint64_t b = 0; b < kBlocks; ++b) {
                const std::uint64_t rb = o / 128U;
                const std::uint64_t r_in = o % 128U;
                const std::uint64_t off = (((rb * atoms_k) + (b / 4U)) * 512U) +
                                          ((r_in % 32U) * 16U) + ((r_in / 32U) * 4U) + (b % 4U);
                host.bytes[i][off] = static_cast<std::byte>(plain[(o * kBlocks) + b]);
              }
            }
          }
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
          }
        }
      }
      return Upload(host);
    };

    std::vector<float> x_sa(kSmallRows * kK, 0.0F);
    std::vector<float> x_unscaled(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_sa[(r * kK) + 0U] = 16384.0F;
      x_sa[(r * kK) + 17U] = 33.0F;
      x_sa[(r * kK) + 32U] = -16384.0F;

      x_unscaled[(r * kK) + 0U] = 16384.0F;
      x_unscaled[(r * kK) + 17U] = 33.0F;
      x_unscaled[(r * kK) + 32U] = -16384.0F;
      for (std::uint64_t p = 0; p < 11U; ++p) {
        x_unscaled[(r * kK) + 48U + (2U * p)] = 33.0F;
        x_unscaled[(r * kK) + 48U + (2U * p) + 1U] = -33.0F;
      }
    }
    const Buffer x_sa_dev(x_sa);
    const Buffer x_un_dev(x_unscaled);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      const auto w = make_f3_weight(id);
      struct F3Case {
        const char* name;
        const Buffer* x;
      };
      for (const F3Case& c :
           {F3Case{"standalone_16384", &x_sa_dev}, F3Case{"unscaled_16384_plus66", &x_un_dev}}) {
        SCOPED_TRACE(std::format("rereview_f3 id={} case={}", decode::DecoderName(id), c.name));
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = c.x->as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], kWant) << "i=" << i;
        }
      }
    }
  }

  // Re-review2 Correctness #1 regression: M=3, K=N=4096, 1 row all-33 + 2 rows all-1
  // (exercises unscaled switch on every tile with zero WAR race on except_count).
  {
    constexpr std::uint64_t kK = 4096;
    constexpr std::uint64_t kNOut = 4096;
    const float kOne = 1.0F;
    const auto make_unit = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
          }
        }
      }
      return Upload(host);
    };
    std::vector<float> x_r1(kSmallRows * kK, 1.0F);
    std::fill(x_r1.begin(), x_r1.begin() + kK, 33.0F);
    const Buffer x_dev(x_r1);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rereview2_c1 id={}", decode::DecoderName(id)));
      const auto w = make_unit(id);
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t o = 0; o < kNOut; ++o) {
        ASSERT_FLOAT_EQ(got[(0U * kNOut) + o], static_cast<float>(kK * 33U)) << "o=" << o;
        ASSERT_FLOAT_EQ(got[(1U * kNOut) + o], static_cast<float>(kK)) << "o=" << o;
        ASSERT_FLOAT_EQ(got[(2U * kNOut) + o], static_cast<float>(kK)) << "o=" << o;
      }
    }
  }

  // Re-review2 Correctness #2 regression: 8 rows x 64 pairs of [33 + 2^-10, -33], ts=1024 ->
  // exact 64.0f deterministically across 16 launches (512 non-exact unscaled residuals > 64
  // must promote deterministically to FP64 rather than dropping corrections past slot 64).
  {
    constexpr std::uint64_t kC2Rows = 8;
    constexpr std::uint64_t kK = 256;
    constexpr std::uint64_t kNOut = 256;
    const float kTs = 1024.0F;
    const float kVal = 33.0F + std::ldexp(1.0F, -10);
    const auto make_c2_weight = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kTs, sizeof(float));
          }
        }
      }
      return Upload(host);
    };
    std::vector<float> x_c2(kC2Rows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kC2Rows; ++r) {
      for (std::uint64_t p = 0; p < 64U; ++p) {
        x_c2[(r * kK) + (2U * p)] = kVal;
        x_c2[(r * kK) + (2U * p) + 1U] = -33.0F;
      }
    }
    const Buffer x_dev(x_c2);
    const Buffer y_dev(kC2Rows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rereview2_c2 id={}", decode::DecoderName(id)));
      const auto w = make_c2_weight(id);
      for (int launch = 0; launch < 16; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kC2Rows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kC2Rows * kNOut; ++i) {
          ASSERT_FLOAT_EQ(got[i], 64.0F) << "launch=" << launch << " i=" << i;
        }
      }
    }
  }

  // Re-review2 Correctness #3: M=3, K=1024, N=197, unit weights & ts=1,
  // block scales [256 (0x78), 2^-9 (0x01), 256 (0x78)], x[0]=8192, x[17]=33, x[32]=-8192
  // plus 66 cancelling +/-33 values -> Higham magnitude-bounded forward error
  // (|got - ref| <= 1e-5 * sum(|w_i * x_i|)) and deterministic across launches.
  {
    constexpr std::uint64_t kK = 1024;
    constexpr std::uint64_t kNOut = 197;
    constexpr std::uint64_t kBlocks = kK / 16U;
    const float kOne = 1.0F;
    const double kWant = 33.0 / 512.0;
    const double kAbsSum = (2.0 * 8192.0 * 256.0) + kWant + (22.0 * 33.0);
    const auto make_c3_weight = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::vector<std::uint8_t> plain(kNOut * kBlocks, 0x38U);  // 1.0
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            plain[(o * kBlocks) + 0U] = 0x78U;  // 256.0
            plain[(o * kBlocks) + 1U] = 0x01U;  // 2^-9
            plain[(o * kBlocks) + 2U] = 0x78U;  // 256.0
          }
          if (id == DecoderId::kNvfp4Split) {
            for (std::size_t idx = 0; idx < plain.size(); ++idx) {
              host.bytes[i][idx] = static_cast<std::byte>(plain[idx]);
            }
          } else {
            const std::uint64_t atoms_k = kBlocks / 4U;
            std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
            for (std::uint64_t o = 0; o < kNOut; ++o) {
              for (std::uint64_t b = 0; b < kBlocks; ++b) {
                const std::uint64_t rb = o / 128U;
                const std::uint64_t r_in = o % 128U;
                const std::uint64_t off = (((rb * atoms_k) + (b / 4U)) * 512U) +
                                          ((r_in % 32U) * 16U) + ((r_in / 32U) * 4U) + (b % 4U);
                host.bytes[i][off] = static_cast<std::byte>(plain[(o * kBlocks) + b]);
              }
            }
          }
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
          }
        }
      }
      return Upload(host);
    };
    std::vector<float> x_c3(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_c3[(r * kK) + 0U] = 8192.0F;
      x_c3[(r * kK) + 17U] = 33.0F;
      x_c3[(r * kK) + 32U] = -8192.0F;
      for (std::uint64_t p = 0; p < 11U; ++p) {
        x_c3[(r * kK) + 48U + (2U * p)] = 33.0F;
        x_c3[(r * kK) + 48U + (2U * p) + 1U] = -33.0F;
      }
    }
    const Buffer x_dev(x_c3);
    const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rereview2_c3 id={}", decode::DecoderName(id)));
      const auto w = make_c3_weight(id);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - kWant), 1e-5 * kAbsSum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
}

// The single-output cancellation case: M=3, K=N=4096, unit weights, and with
// `with_cancel_col` one column whose second half of K is -1.
constexpr std::uint64_t kP1Rows = 3;
constexpr std::uint64_t kP1K = 4096;
constexpr std::uint64_t kP1NOut = 4096;
constexpr std::uint64_t kP1CancelCol = 3478;

template <class Rng>
HostWeight MakeP1Weight(DecoderId id, bool with_cancel_col, Rng& rng) {
  const float kOne = 1.0F;
  HostWeight host = MakeWeight(id, kP1K, kP1NOut, 1, rng, /*tensor_scale=*/true, 1);
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    if (host.roles[i] == PartRole::kCodes) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      if (with_cancel_col) {
        // Set second half of K (bytes [K/4, K/2)) of the column to -1.0 (0xAA).
        const std::size_t row_bytes = static_cast<std::size_t>(kP1K / 2U);
        const std::size_t row_off = static_cast<std::size_t>(kP1CancelCol) * row_bytes;
        std::fill(host.bytes[i].begin() + row_off + (row_bytes / 2U),
                  host.bytes[i].begin() + row_off + row_bytes, static_cast<std::byte>(0xAAU));
      }
    } else if (host.roles[i] == PartRole::kBlockScales) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
    } else if (host.roles[i] == PartRole::kTensorScale) {
      for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size(); off += sizeof(float)) {
        std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
      }
    }
  }
  return host;
}

std::vector<float> MakeP1Input(float eps) {
  std::vector<float> x(kP1Rows * kP1K, 64.0F);
  for (std::uint64_t r = 0; r < 2U; ++r) {
    const auto base = static_cast<std::ptrdiff_t>(r * kP1K);
    std::fill(x.begin() + base, x.begin() + base + static_cast<std::ptrdiff_t>(kP1K / 2U), 128.0F);
  }
  x[(2U * kP1K) + (kP1K / 2U)] = 64.0F + eps;
  return x;
}

// Higham forward-error contract for single-output cancellation stress:
// M=3, K=N=4096 with 1 cancelling column (col=3478, m=2: 2^17 - (2^17 + 2^-10)).
// Verifies finite output within Higham bound and determinism; the repair's
// latency is Nvfp4SmallMCancelGuardSingleOutputRepairFast.
TEST_F(DecodeGpuTest, Nvfp4SmallMCancelGuardSingleOutputRepair) {
  constexpr std::uint64_t kSmallRows = kP1Rows;
  constexpr std::uint64_t kK = kP1K;
  constexpr std::uint64_t kNOut = kP1NOut;
  constexpr std::uint64_t kCancelCol = kP1CancelCol;
  const float kEps = std::ldexp(1.0F, -10);
  const auto make_p1_weight = [&](DecoderId id, bool with_cancel_col) {
    return Upload(MakeP1Weight(id, with_cancel_col, rng_));
  };
  std::vector<float> x_p1 = MakeP1Input(kEps);
  const double kCancelAbsSum = (static_cast<double>(kK) * 64.0) + static_cast<double>(kEps);
  const Buffer x_dev(x_p1);
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("rereview3_p1 id={}", decode::DecoderName(id)));
    const auto w_cancel = make_p1_weight(id, /*with_cancel_col=*/true);
    std::vector<float> first_got;
    for (int launch = 0; launch < 4; ++launch) {
      ASSERT_TRUE(decode::RunVector({.weight = w_cancel->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      if (launch == 0) {
        first_got = got;
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          if (o == kCancelCol) {
            ASSERT_FLOAT_EQ(got[(0U * kNOut) + o], 131072.0F) << "o=" << o;
            ASSERT_FLOAT_EQ(got[(1U * kNOut) + o], 131072.0F) << "o=" << o;
            const float g2 = got[(2U * kNOut) + o];
            ASSERT_TRUE(std::isfinite(g2)) << "o=" << o;
            ASSERT_LE(std::fabs(static_cast<double>(g2) - static_cast<double>(-kEps)),
                      1e-5 * kCancelAbsSum)
                << "o=" << o << " got=" << g2;
          } else {
            ASSERT_FLOAT_EQ(got[(0U * kNOut) + o], 393216.0F) << "o=" << o;
            ASSERT_FLOAT_EQ(got[(1U * kNOut) + o], 393216.0F) << "o=" << o;
            ASSERT_FLOAT_EQ(got[(2U * kNOut) + o], 262144.0F) << "o=" << o;
          }
        }
      } else {
        ASSERT_EQ(got, first_got) << "launch=" << launch;
      }
    }
  }
}

// Label `timing`: one cancelling output must cost a per-output repair, not a
// whole-row fallback, which only the launch's GPU time shows.
TEST_F(DecodeGpuTest, Nvfp4SmallMCancelGuardSingleOutputRepairFast) {
  const Buffer x_dev(MakeP1Input(std::ldexp(1.0F, -10)));
  const Buffer y_dev(kP1Rows * kP1NOut * sizeof(float));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("rereview3_p1 id={}", decode::DecoderName(id)));
    const auto w_ctrl = Upload(MakeP1Weight(id, /*with_cancel_col=*/false, rng_));
    const auto w_cancel = Upload(MakeP1Weight(id, /*with_cancel_col=*/true, rng_));
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    ASSERT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    ASSERT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    const auto time_w = [&](const DeviceWeight& dw) -> float {
      for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(decode::RunVector({.weight = dw.weight(),
                                       .first = 0,
                                       .outputs = kP1NOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kP1Rows,
                                       .x_stride = kP1K,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kP1NOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
      }
      EXPECT_EQ(cudaEventRecord(ev0), cudaSuccess);
      for (int i = 0; i < 16; ++i) {
        EXPECT_TRUE(decode::RunVector({.weight = dw.weight(),
                                       .first = 0,
                                       .outputs = kP1NOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kP1Rows,
                                       .x_stride = kP1K,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kP1NOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
      }
      EXPECT_EQ(cudaEventRecord(ev1), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0F;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      return ms / 16.0F;
    };
    const float ctrl_ms = time_w(*w_ctrl);
    const float cancel_ms = time_w(*w_cancel);
    EXPECT_EQ(cudaEventDestroy(ev0), cudaSuccess);
    EXPECT_EQ(cudaEventDestroy(ev1), cudaSuccess);
    EXPECT_LT(cancel_ms, std::max(0.08F, ctrl_ms * 3.0F))
        << "cancel_ms=" << cancel_ms << " ctrl_ms=" << ctrl_ms;
  }
}

// Higham forward-error stress: 2^21 + 61 * 33/512 - 2^21 + 3 at M=3, K=1024,
// N=197, across (x/d, ts*d) for d in {1, 8, 32, 128}.
TEST_F(DecodeGpuTest, Nvfp4SmallMUnscaledAccumulatedCancellationExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 1024;
  constexpr std::uint64_t kNOut = 197;
  constexpr std::uint64_t kBlocks = kK / 16U;
  const double kWant = 6.931640625;  // 3 + 61 * 33 / 512
  const double kAbsSum = (2.0 * 8192.0 * 256.0) + kWant;
  const auto make_p2_1_weight = [&](DecoderId id, float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::vector<std::uint8_t> plain(kNOut * kBlocks, 0x38U);  // 1.0
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          plain[(o * kBlocks) + 0U] = 0x78U;  // 256.0
          for (std::uint64_t b = 1U; b <= 61U; ++b) {
            plain[(o * kBlocks) + b] = 0x01U;  // 2^-9
          }
          plain[(o * kBlocks) + 62U] = 0x78U;  // 256.0
          plain[(o * kBlocks) + 63U] = 0x38U;  // 1.0
        }
        if (id == DecoderId::kNvfp4Split) {
          for (std::size_t idx = 0; idx < plain.size(); ++idx) {
            host.bytes[i][idx] = static_cast<std::byte>(plain[idx]);
          }
        } else {
          const std::uint64_t atoms_k = kBlocks / 4U;
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            for (std::uint64_t b = 0; b < kBlocks; ++b) {
              const std::uint64_t rb = o / 128U;
              const std::uint64_t r_in = o % 128U;
              const std::uint64_t off = (((rb * atoms_k) + (b / 4U)) * 512U) +
                                        ((r_in % 32U) * 16U) + ((r_in / 32U) * 4U) + (b % 4U);
              host.bytes[i][off] = static_cast<std::byte>(plain[(o * kBlocks) + b]);
            }
          }
        }
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const float scale_div : {1.0F, 8.0F, 32.0F, 128.0F}) {
    std::vector<float> x_p2_1(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_p2_1[(r * kK) + 0U] = 8192.0F / scale_div;
      for (std::uint64_t b = 1U; b <= 61U; ++b) {
        x_p2_1[(r * kK) + (b * 16U) + 1U] = 33.0F / scale_div;
      }
      x_p2_1[(r * kK) + (62U * 16U)] = -8192.0F / scale_div;
      x_p2_1[(r * kK) + (63U * 16U)] = 3.0F / scale_div;
    }
    const Buffer x_dev(x_p2_1);
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(
          std::format("rereview3_p2_1 id={} scale_div={}", decode::DecoderName(id), scale_div));
      const auto w = make_p2_1_weight(id, scale_div);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - kWant), 1e-5 * kAbsSum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
}

// Higham forward-error stress for intra-MMA spread cancellation cases:
// (a) [32, -32, 2^-24] same8 and cross16, ts=2^24.
// (b) [8192, -8192, 2^-14] (with 66 cancelling +/-33), ts=2^14.
// (c) Max E2M1 weight-spread [32 x4, -32 x4, 2^-14] with w=[6, 0.5], ts=2^15.
// (d) [32, -32, 2^-7 + 2^-17, -2^-7] with w=[6, 6, 0.5, 0.5], ts=2^18.
TEST_F(DecodeGpuTest, Nvfp4SmallMExtremeScaleIntraMmaSpreadExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  const auto make_ts_weight = [&](DecoderId id, float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  std::vector<float> x_pre_same8(kSmallRows * kK, 0.0F);
  std::vector<float> x_pre_cross16(kSmallRows * kK, 0.0F);
  std::vector<float> x_unscaled(kSmallRows * kK, 0.0F);
  for (std::uint64_t r = 0; r < kSmallRows; ++r) {
    x_pre_same8[(r * kK) + 0U] = 32.0F;
    x_pre_same8[(r * kK) + 1U] = -32.0F;
    x_pre_same8[(r * kK) + 2U] = std::ldexp(1.0F, -24);

    x_pre_cross16[(r * kK) + 0U] = 32.0F;
    x_pre_cross16[(r * kK) + 1U] = -32.0F;
    x_pre_cross16[(r * kK) + 8U] = std::ldexp(1.0F, -24);

    x_unscaled[(r * kK) + 0U] = 8192.0F;
    x_unscaled[(r * kK) + 1U] = -8192.0F;
    x_unscaled[(r * kK) + 2U] = std::ldexp(1.0F, -14);
    for (std::uint64_t p = 0; p < 11U; ++p) {
      x_unscaled[(r * kK) + 16U + (2U * p)] = 33.0F;
      x_unscaled[(r * kK) + 16U + (2U * p) + 1U] = -33.0F;
    }
  }
  const Buffer x_pre8_dev(x_pre_same8);
  const Buffer x_pre16_dev(x_pre_cross16);
  const Buffer x_uns_dev(x_unscaled);
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    const auto w24 = make_ts_weight(id, std::ldexp(1.0F, 24));
    const auto w14 = make_ts_weight(id, std::ldexp(1.0F, 14));
    struct P2Case {
      const char* name;
      const DeviceWeight* w;
      const Buffer* x;
      double abs_sum;
    };
    const double abs_pre = (64.0 * std::ldexp(1.0, 24)) + 1.0;
    const double abs_uns = ((16384.0 + (22.0 * 33.0)) * std::ldexp(1.0, 14)) + 1.0;
    for (const P2Case& c : {P2Case{"prescaled_same8", w24.get(), &x_pre8_dev, abs_pre},
                            P2Case{"prescaled_cross16", w24.get(), &x_pre16_dev, abs_pre},
                            P2Case{"unscaled_8192", w14.get(), &x_uns_dev, abs_uns}}) {
      SCOPED_TRACE(std::format("rereview3_p2_2 id={} case={}", decode::DecoderName(id), c.name));
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = c.w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = c.x->as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - 1.0), 5e-4 * c.abs_sum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
  // (c) Max E2M1 weight-spread: x[0..3]=+32, x[4..7]=-32, x[8]=2^-14
  //     with w[0..7]=6.0 (0x7), w[8]=0.5 (0x1), unit block scales, ts=2^15.
  {
    const float kTs15 = std::ldexp(1.0F, 15);
    const double kAbsSum = (8.0 * 32.0 * 6.0 * static_cast<double>(kTs15)) + 1.0;
    const auto make_wspread_weight = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
          const std::size_t row_bytes = static_cast<std::size_t>(kK / 2U);
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            const std::size_t base = static_cast<std::size_t>(o) * row_bytes;
            host.bytes[i][base + 0U] = static_cast<std::byte>(0x77U);  // k=0,1: 6.0
            host.bytes[i][base + 1U] = static_cast<std::byte>(0x77U);  // k=2,3: 6.0
            host.bytes[i][base + 2U] = static_cast<std::byte>(0x77U);  // k=4,5: 6.0
            host.bytes[i][base + 3U] = static_cast<std::byte>(0x77U);  // k=6,7: 6.0
            host.bytes[i][base + 4U] = static_cast<std::byte>(0x01U);  // k=8: 0.5, k=9: 0.0
          }
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kTs15, sizeof(float));
          }
        }
      }
      return Upload(host);
    };
    std::vector<float> x_wspread(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      for (std::uint64_t j = 0; j < 4U; ++j) {
        x_wspread[(r * kK) + j] = 32.0F;
        x_wspread[(r * kK) + 4U + j] = -32.0F;
      }
      x_wspread[(r * kK) + 8U] = std::ldexp(1.0F, -14);
    }
    const Buffer x_ws_dev(x_wspread);
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rereview3_p2_2_wspread id={}", decode::DecoderName(id)));
      const auto w = make_wspread_weight(id);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_ws_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - 1.0), 5e-4 * kAbsSum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
  // (d) [32, -32, 2^-7 + 2^-17, -2^-7], weights [6, 6, 0.5, 0.5], ts = 2^18.
  {
    const float kTs18 = std::ldexp(1.0F, 18);
    const double kAbsSum = ((64.0 * 6.0) + (0.5 * (std::ldexp(1.0, -7) + std::ldexp(1.0, -17))) +
                            (0.5 * std::ldexp(1.0, -7))) *
                           static_cast<double>(kTs18);
    const auto make_rtx_p2_3_weight = [&](DecoderId id) {
      HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
      for (std::size_t i = 0; i < host.roles.size(); ++i) {
        if (host.roles[i] == PartRole::kCodes) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
          const std::size_t row_bytes = static_cast<std::size_t>(kK / 2U);
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            const std::size_t base = static_cast<std::size_t>(o) * row_bytes;
            host.bytes[i][base + 0U] = static_cast<std::byte>(0x77U);  // k=0,1: 6.0, 6.0
            host.bytes[i][base + 1U] = static_cast<std::byte>(0x11U);  // k=2,3: 0.5, 0.5
          }
        } else if (host.roles[i] == PartRole::kBlockScales) {
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
        } else if (host.roles[i] == PartRole::kTensorScale) {
          for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
               off += sizeof(float)) {
            std::memcpy(host.bytes[i].data() + off, &kTs18, sizeof(float));
          }
        }
      }
      return Upload(host);
    };
    std::vector<float> x_p2_3(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_p2_3[(r * kK) + 0U] = 32.0F;
      x_p2_3[(r * kK) + 1U] = -32.0F;
      x_p2_3[(r * kK) + 2U] = std::ldexp(1.0F, -7) + std::ldexp(1.0F, -17);
      x_p2_3[(r * kK) + 3U] = -std::ldexp(1.0F, -7);
    }
    const Buffer x_p2_3_dev(x_p2_3);
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rtx_p2_3 id={}", decode::DecoderName(id)));
      const auto w = make_rtx_p2_3_weight(id);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_p2_3_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - 1.0), 5e-4 * kAbsSum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
}

// Higham forward-error stress across all 120 permutations of the
// [2^27, 1, 2^-25, -2^27, -1] exponent pattern:
// (a) ts=2^25 with x={2^27, 1, 2^-25, -2^27, -1} (whole-row F64).
// (b) ts=1.0 with x={2^14, 2^-13, 2^-38, -2^14, -2^-13} (tile-except F64).
TEST_F(DecodeGpuTest, Nvfp4SmallMExceptionPermutationsExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  const auto make_p2_3_weight = [&](DecoderId id, float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  struct PermCase {
    const char* name;
    float ts;
    double want;
    std::array<float, 5> terms;
  };
  const std::array<PermCase, 2> cases = {{
      {"f64_whole_row",
       std::ldexp(1.0F, 25),
       1.0,
       {-std::ldexp(1.0F, 27), -1.0F, std::ldexp(1.0F, -25), 1.0F, std::ldexp(1.0F, 27)}},
      {"f64_tile_except",
       1.0F,
       std::ldexp(1.0, -38),
       {-std::ldexp(1.0F, 14), -std::ldexp(1.0F, -13), std::ldexp(1.0F, -38), std::ldexp(1.0F, -13),
        std::ldexp(1.0F, 14)}},
  }};
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const PermCase& tc : cases) {
    double abs_sum = 0.0;
    for (const float t : tc.terms) {
      abs_sum += std::fabs(static_cast<double>(t) * static_cast<double>(tc.ts));
    }
    const double tol = 1e-5 * abs_sum;
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      const auto w = make_p2_3_weight(id, tc.ts);
      std::array<int, 5> perm = {0, 1, 2, 3, 4};
      int perm_idx = 0;
      do {
        std::vector<float> x_perm(kSmallRows * kK, 0.0F);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          for (std::size_t j = 0; j < 5U; ++j) {
            x_perm[(r * kK) + j] = tc.terms[static_cast<std::size_t>(perm[j])];
          }
        }
        const Buffer x_dev(x_perm);
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got[i]))
              << "case=" << tc.name << " id=" << decode::DecoderName(id) << " perm=" << perm_idx
              << " i=" << i;
          ASSERT_LE(std::fabs(static_cast<double>(got[i]) - tc.want), tol)
              << "case=" << tc.name << " id=" << decode::DecoderName(id) << " perm=" << perm_idx
              << " i=" << i;
        }
        ++perm_idx;
      } while (std::next_permutation(perm.begin(), perm.end()));
      ASSERT_EQ(perm_idx, 120);
    }
  }
}

// Higham forward-error stress for extreme cancellation patterns:
// (a) [+2^55, -2^55, 1] in blocks 0, 1, 16 (M=3, K=384, N=256).
// (b) [2^61, 1, -2^61] across all 6 permutations (M=3, K=256, N=256).
// (c) [+32768, 2^-12, -32768] at k=0, 1, 128 (M=3, K=512, N=256).
TEST_F(DecodeGpuTest, Nvfp4SmallM106BitCancellationExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kNOut = 256;
  const float kOne = 1.0F;
  const auto make_unit_weight = [&](DecoderId id, std::uint64_t k) {
    HostWeight host = MakeWeight(id, k, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));

  // (a) [+2^55, -2^55, 1] in blocks 0, 1, 16 (M=3, K=384, N=256).
  {
    constexpr std::uint64_t kK = 384;
    const double kAbsSum = std::ldexp(1.0, 56) + 1.0;
    std::vector<float> x_p2_1(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_p2_1[(r * kK) + (0U * 16U)] = std::ldexp(1.0F, 55);
      x_p2_1[(r * kK) + (1U * 16U)] = -std::ldexp(1.0F, 55);
      x_p2_1[(r * kK) + (16U * 16U)] = 1.0F;
    }
    const Buffer x_dev(x_p2_1);
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rtx_p2_1 id={}", decode::DecoderName(id)));
      const auto w = make_unit_weight(id, kK);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - 1.0), 1e-5 * kAbsSum) << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }

  // (b) [2^61, 1, -2^61] across all 6 permutations (M=3, K=256, N=256).
  {
    constexpr std::uint64_t kK = 256;
    const double kAbsSum = std::ldexp(1.0, 62) + 1.0;
    const std::array<float, 3> terms = {-std::ldexp(1.0F, 61), 1.0F, std::ldexp(1.0F, 61)};
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      const auto w = make_unit_weight(id, kK);
      std::array<int, 3> perm = {0, 1, 2};
      int perm_idx = 0;
      do {
        std::vector<float> x_p2_2(kSmallRows * kK, 0.0F);
        for (std::uint64_t r = 0; r < kSmallRows; ++r) {
          for (std::size_t j = 0; j < 3U; ++j) {
            x_p2_2[(r * kK) + (j * 16U)] = terms[static_cast<std::size_t>(perm[j])];
          }
        }
        const Buffer x_dev(x_p2_2);
        std::vector<float> first_got;
        for (int launch = 0; launch < 4; ++launch) {
          ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                         .first = 0,
                                         .outputs = kNOut,
                                         .x = x_dev.as<float>(),
                                         .rows = kSmallRows,
                                         .x_stride = kK,
                                         .y = y_dev.as<float>(),
                                         .y_stride = kNOut,
                                         .vector_path = decode::VectorPath::kAutoRows},
                                        nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got = y_dev.Get<float>();
          if (launch == 0) {
            first_got = got;
            for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
              ASSERT_TRUE(std::isfinite(got[i])) << "rtx_p2_2 id=" << decode::DecoderName(id)
                                                 << " perm=" << perm_idx << " i=" << i;
              ASSERT_LE(std::fabs(static_cast<double>(got[i]) - 1.0), 1e-5 * kAbsSum)
                  << "rtx_p2_2 id=" << decode::DecoderName(id) << " perm=" << perm_idx
                  << " i=" << i;
            }
          } else {
            ASSERT_EQ(got, first_got) << "perm=" << perm_idx << " launch=" << launch;
          }
        }
        ++perm_idx;
      } while (std::next_permutation(perm.begin(), perm.end()));
      ASSERT_EQ(perm_idx, 6);
    }
  }

  // (c) Cross-warp cancellation: [+32768, 2^-12, -32768] at k=0, 1, 128 (M=3, K=512, N=256).
  {
    constexpr std::uint64_t kK = 512;
    const float kWant = std::ldexp(1.0F, -12);
    const double kAbsSum = 65536.0 + static_cast<double>(kWant);
    std::vector<float> x_cw(kSmallRows * kK, 0.0F);
    for (std::uint64_t r = 0; r < kSmallRows; ++r) {
      x_cw[(r * kK) + 0U] = 32768.0F;
      x_cw[(r * kK) + 1U] = kWant;
      x_cw[(r * kK) + 128U] = -32768.0F;
    }
    const Buffer x_dev(x_cw);
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rtx_cross_warp_32768 id={}", decode::DecoderName(id)));
      const auto w = make_unit_weight(id, kK);
      std::vector<float> first_got;
      for (int launch = 0; launch < 4; ++launch) {
        ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                       .first = 0,
                                       .outputs = kNOut,
                                       .x = x_dev.as<float>(),
                                       .rows = kSmallRows,
                                       .x_stride = kK,
                                       .y = y_dev.as<float>(),
                                       .y_stride = kNOut,
                                       .vector_path = decode::VectorPath::kAutoRows},
                                      nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got = y_dev.Get<float>();
        if (launch == 0) {
          first_got = got;
          for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
            ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
            ASSERT_LE(std::fabs(static_cast<double>(got[i]) - static_cast<double>(kWant)),
                      1e-5 * kAbsSum)
                << "i=" << i;
          }
        } else {
          ASSERT_EQ(got, first_got) << "launch=" << launch;
        }
      }
    }
  }
}

// Higham forward-error stress (intra-MMA prescaled cancellation):
// (a) x = [32, -32, 2^-17] (same-8 k=2 and cross-16-MMA k=8), w = [6, 6, 0.5], sc=448, ts=2^10.
// (b) x = [2, -2, 2^-24] (same-8 k=2 and cross-16-MMA k=8), w = [6, 6, 0.5], sc=1, ts=1.
TEST_F(DecodeGpuTest, Nvfp4SmallMIntraMmaPrescaledCancellationExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  struct IntraCase {
    const char* name;
    float big;
    float tiny;
    std::uint8_t sc_byte;
    double sc_val;
    float ts;
    double want;
  };
  const std::array<IntraCase, 2> cases = {{
      {"big32_tiny2m17", 32.0F, std::ldexp(1.0F, -17), 0x7EU, 448.0, std::ldexp(1.0F, 10), 1.75},
      {"big2_tiny2m24", 2.0F, std::ldexp(1.0F, -24), 0x38U, 1.0, 1.0F, std::ldexp(1.0, -25)},
  }};
  const auto make_weight = [&](DecoderId id, std::uint64_t tiny_k, std::uint8_t sc_byte, float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
        const std::size_t row_bytes = static_cast<std::size_t>(kK / 2U);
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          const std::size_t base = static_cast<std::size_t>(o) * row_bytes;
          host.bytes[i][base + 0U] = static_cast<std::byte>(0x77U);             // k=0,1: 6.0, 6.0
          host.bytes[i][base + (tiny_k / 2U)] = static_cast<std::byte>(0x01U);  // tiny_k: 0.5
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(sc_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const IntraCase& tc : cases) {
    const double abs_sum =
        (2.0 * static_cast<double>(tc.big) * 6.0 * tc.sc_val * static_cast<double>(tc.ts)) +
        tc.want;
    for (const std::uint64_t tiny_k : {std::uint64_t{2}, std::uint64_t{8}}) {
      std::vector<float> x_case(kSmallRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kSmallRows; ++r) {
        x_case[(r * kK) + 0U] = tc.big;
        x_case[(r * kK) + 1U] = -tc.big;
        x_case[(r * kK) + tiny_k] = tc.tiny;
      }
      const Buffer x_dev(x_case);
      for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
        SCOPED_TRACE(std::format("rtx_p2_intra_mma case={} id={} tiny_k={}", tc.name,
                                 decode::DecoderName(id), tiny_k));
        const auto w = make_weight(id, tiny_k, tc.sc_byte, tc.ts);
        std::vector<float> first_got;
        for (int launch = 0; launch < 4; ++launch) {
          ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                         .first = 0,
                                         .outputs = kNOut,
                                         .x = x_dev.as<float>(),
                                         .rows = kSmallRows,
                                         .x_stride = kK,
                                         .y = y_dev.as<float>(),
                                         .y_stride = kNOut,
                                         .vector_path = decode::VectorPath::kAutoRows},
                                        nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got = y_dev.Get<float>();
          if (launch == 0) {
            first_got = got;
            for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
              ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
              ASSERT_LE(std::fabs(static_cast<double>(got[i]) - tc.want), 5e-4 * abs_sum)
                  << "i=" << i;
            }
          } else {
            ASSERT_EQ(got, first_got) << "launch=" << launch;
          }
        }
      }
    }
  }
}

// Higham forward-error stress (cross-block cancellation on prescaled n_exc == 0
// tiles at ts = 2^-7): 120 blocks of (+32 * 6 * 448 * 2^-7), +1 * 1 * 2 * 2^-7,
// and 120 blocks of -32.
TEST_F(DecodeGpuTest, Nvfp4SmallMCrossBlockLowScaleCancellationExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 4096;
  constexpr std::uint64_t kNOut = 256;
  constexpr std::uint64_t kBlocks = kK / 16U;
  const float kTs = std::ldexp(1.0F, -7);
  const double kWant = 0.015625;  // 2^-6
  const double kAbsSum =
      (2.0 * 120.0 * 16.0 * 32.0 * 6.0 * 448.0 * static_cast<double>(kTs)) + kWant;
  const auto make_weight = [&](DecoderId id) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x77U));
        const std::size_t row_bytes = static_cast<std::size_t>(kK / 2U);
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          const std::size_t base = static_cast<std::size_t>(o) * row_bytes;
          // Block 120 (k = 1920..1935): w[1920] = 1.0 (0x2), rest 0.0.
          std::fill(host.bytes[i].begin() + static_cast<std::ptrdiff_t>(base + (120U * 8U)),
                    host.bytes[i].begin() + static_cast<std::ptrdiff_t>(base + (121U * 8U)),
                    std::byte{0});
          host.bytes[i][base + (120U * 8U)] = static_cast<std::byte>(0x02U);
        }
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::vector<std::uint8_t> plain(kNOut * kBlocks, 0x7EU);  // 448.0
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          plain[(o * kBlocks) + 120U] = 0x40U;  // 2.0
        }
        if (id == DecoderId::kNvfp4Split) {
          for (std::size_t idx = 0; idx < plain.size(); ++idx) {
            host.bytes[i][idx] = static_cast<std::byte>(plain[idx]);
          }
        } else {
          const std::uint64_t atoms_k = kBlocks / 4U;
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            for (std::uint64_t b = 0; b < kBlocks; ++b) {
              const std::uint64_t rb = o / 128U;
              const std::uint64_t r_in = o % 128U;
              const std::uint64_t off = (((rb * atoms_k) + (b / 4U)) * 512U) +
                                        ((r_in % 32U) * 16U) + ((r_in / 32U) * 4U) + (b % 4U);
              host.bytes[i][off] = static_cast<std::byte>(plain[(o * kBlocks) + b]);
            }
          }
        }
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &kTs, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  std::vector<float> x_cb(kSmallRows * kK, 0.0F);
  for (std::uint64_t r = 0; r < kSmallRows; ++r) {
    for (std::uint64_t k = 0; k < 120U * 16U; ++k) {
      x_cb[(r * kK) + k] = 32.0F;
    }
    x_cb[(r * kK) + (120U * 16U)] = 1.0F;
    for (std::uint64_t k = 121U * 16U; k < 241U * 16U; ++k) {
      x_cb[(r * kK) + k] = -32.0F;
    }
  }
  const Buffer x_dev(x_cb);
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("rtx_p2_cross_block_ts_2m7 id={}", decode::DecoderName(id)));
    const auto w = make_weight(id);
    std::vector<float> first_got;
    for (int launch = 0; launch < 4; ++launch) {
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = kSmallRows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      if (launch == 0) {
        first_got = got;
        for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
          ASSERT_TRUE(std::isfinite(got[i])) << "i=" << i;
          ASSERT_LE(std::fabs(static_cast<double>(got[i]) - kWant), 5e-4 * kAbsSum) << "i=" << i;
        }
      } else {
        ASSERT_EQ(got, first_got) << "launch=" << launch;
      }
    }
  }
}

// RTX P2 #4 regression: in-place residual (c == y) when cancellation repair
// fires must read the initial residual once (dot=1 + residual=4 -> exact 5.0f),
// never double-adding via a tentative store before Sm86RepairOutputsDD.
TEST_F(DecodeGpuTest, Nvfp4SmallMInPlaceResidualRepairExact) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  constexpr std::uint64_t kBlocks = kK / 16U;
  const float kOne = 1.0F;
  const auto make_inplace_weight = [&](DecoderId id) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::vector<std::uint8_t> plain(kNOut * kBlocks, 0x38U);  // 1.0
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          plain[(o * kBlocks) + 0U] = 0x78U;  // 256.0
          plain[(o * kBlocks) + 1U] = 0x78U;  // 256.0
        }
        if (id == DecoderId::kNvfp4Split) {
          for (std::size_t idx = 0; idx < plain.size(); ++idx) {
            host.bytes[i][idx] = static_cast<std::byte>(plain[idx]);
          }
        } else {
          const std::uint64_t atoms_k = kBlocks / 4U;
          std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
          for (std::uint64_t o = 0; o < kNOut; ++o) {
            for (std::uint64_t b = 0; b < kBlocks; ++b) {
              const std::uint64_t rb = o / 128U;
              const std::uint64_t r_in = o % 128U;
              const std::uint64_t off = (((rb * atoms_k) + (b / 4U)) * 512U) +
                                        ((r_in % 32U) * 16U) + ((r_in / 32U) * 4U) + (b % 4U);
              host.bytes[i][off] = static_cast<std::byte>(plain[(o * kBlocks) + b]);
            }
          }
        }
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
        }
      }
    }
    return Upload(host);
  };
  // Triggers unscaled mode (24 * 3 = 72 prescaled exceptions, 0 unscaled) and
  // cancellation repair (peak 2^21, final 1.0 < 2^21 * 2^-14).
  std::vector<float> x_inp(kSmallRows * kK, 0.0F);
  for (std::uint64_t r = 0; r < kSmallRows; ++r) {
    x_inp[(r * kK) + 0U] = 8192.0F;
    x_inp[(r * kK) + 16U] = -8192.0F;
    x_inp[(r * kK) + 32U] = 1.0F;
    for (std::uint64_t p = 0; p < 11U; ++p) {
      x_inp[(r * kK) + 48U + (2U * p)] = 33.0F;
      x_inp[(r * kK) + 48U + (2U * p) + 1U] = -33.0F;
    }
  }
  const Buffer x_dev(x_inp);
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("rtx_p2_4 id={}", decode::DecoderName(id)));
    const auto w = make_inplace_weight(id);
    const std::vector<float> init_res(kSmallRows * kNOut, 4.0F);
    Buffer y_inplace(init_res);
    ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                   .first = 0,
                                   .outputs = kNOut,
                                   .x = x_dev.as<float>(),
                                   .rows = kSmallRows,
                                   .x_stride = kK,
                                   .y = y_inplace.as<float>(),
                                   .y_stride = kNOut,
                                   .vector_path = decode::VectorPath::kAutoRows,
                                   .c = y_inplace.as<float>(),
                                   .c_stride = kNOut},
                                  nullptr)
                    .has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_inplace.Get<float>();
    for (std::uint64_t i = 0; i < kSmallRows * kNOut; ++i) {
      ASSERT_FLOAT_EQ(got[i], 5.0F) << "i=" << i;
    }
  }
}

// Tile-local F32 register fallback: 1 overflowing tile (tile 0 has 40 x 2^-25 +
// 40 x 16384 = 80 > 64 exceptions in BOTH prescaled and unscaled modes, while
// staying in the F32-safe window) runs tile 0 via Sm86AccumTileF32FromRegs1 and
// tiles 1..7 on FP16 MMA. Accuracy here; the latency is
// Nvfp4SmallMTileLocalF32OverflowFast.
TEST_F(DecodeGpuTest, Nvfp4SmallMTileLocalF32Overflow) {
  constexpr std::uint64_t kK = 4096;
  constexpr std::uint64_t kNOut = 4096;
  for (const std::uint64_t rows : {3ULL, 8ULL}) {
    const TileOverflowInputs x = MakeTileOverflowInputs(rows, kK, rng_);
    const Buffer x_ovf_dev(x.overflowing);
    const Buffer y_dev(rows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("tile_f32_ovf rows={} id={}", rows, decode::DecoderName(id)));
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_ovf_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kAutoRows},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      double err_sq = 0.0;
      double ref_sq = 0.0;
      for (std::uint64_t o = 0; o < 256U; ++o) {
        const auto wrow = w->row(0, o);
        for (std::uint64_t r = 0; r < rows; ++r) {
          double sum = 0.0;
          const float* xp = x.overflowing.data() + (r * kK);
          for (std::uint64_t k = 0; k < kK; ++k) {
            sum += static_cast<double>(wrow[k]) * static_cast<double>(xp[k]);
          }
          const double d = static_cast<double>(got[(r * kNOut) + o]) - sum;
          err_sq += d * d;
          ref_sq += sum * sum;
        }
      }
      const double rel_rms = std::sqrt(err_sq / ref_sq);
      EXPECT_LT(rel_rms, 2.5e-4) << "rel_rms=" << rel_rms;
    }
  }
}

// Label `timing`: an exception-buffer overflow must stay tile-local (case (b) of
// Nvfp4SmallMIsolatesSubnormalAndMixedTinyActivations), not promote to whole-row FP64.
TEST_F(DecodeGpuTest, Nvfp4SmallMExceptionOverflowTileLocalFast) {
  constexpr std::uint64_t kSmallRows = 3;
  constexpr std::uint64_t kK = 1024;
  constexpr std::uint64_t kNOut = 256;
  const Buffer x_ord_dev(std::vector<float>(kSmallRows * kK, 1.0F));
  const Buffer x_ovf_dev(MakeExceptionOverflowInput(kSmallRows, kK));
  const Buffer y_dev(kSmallRows * kNOut * sizeof(float));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("isolation_edge id={}", decode::DecoderName(id)));
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    const float kOne = 1.0F;
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x22U));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &kOne, sizeof(float));
        }
      }
    }
    const auto w = Upload(host);
    float ord_ms = 0.0F;
    float ovf_ms = 0.0F;
    TimeRunVector(w->weight(), kNOut, kSmallRows, kK, x_ord_dev.as<float>(), y_dev.as<float>(),
                  ord_ms);
    TimeRunVector(w->weight(), kNOut, kSmallRows, kK, x_ovf_dev.as<float>(), y_dev.as<float>(),
                  ovf_ms);
    EXPECT_LT(ovf_ms, std::max(0.05F, ord_ms * 4.0F))
        << "ovf_ms=" << ovf_ms << " ord_ms=" << ord_ms;
  }
}

// Label `timing`: guard against a silent FP64 fallback on the mixed-tiny input
// (the fallback is ~50-100x slower; prescaled mode matches ordinary latency within ~2x).
TEST_F(DecodeGpuTest, Nvfp4SmallMMixedTinyPrescaledFast) {
  constexpr std::uint64_t kK = 4096;
  constexpr std::uint64_t kNOut = 512;
  for (const std::uint64_t rows : {6ULL, 8ULL}) {
    const Buffer x_dev(MakeMixedTinyInput(rows, kK, rng_));
    const Buffer x_ord_dev(std::vector<float>(rows * kK, 1.0F));
    const Buffer y_dev(rows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("rereview_f1 rows={} id={}", rows, decode::DecoderName(id)));
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      float ord_ms = 0.0F;
      float mix_ms = 0.0F;
      TimeRunVector(w->weight(), kNOut, rows, kK, x_ord_dev.as<float>(), y_dev.as<float>(), ord_ms);
      TimeRunVector(w->weight(), kNOut, rows, kK, x_dev.as<float>(), y_dev.as<float>(), mix_ms);
      EXPECT_LT(mix_ms, std::max(0.05F, ord_ms * 10.0F))
          << "mix_ms=" << mix_ms << " ord_ms=" << ord_ms;
    }
  }
}

// Label `timing`.
TEST_F(DecodeGpuTest, Nvfp4SmallMTileLocalF32OverflowFast) {
  constexpr std::uint64_t kK = 4096;
  constexpr std::uint64_t kNOut = 4096;
  for (const std::uint64_t rows : {3ULL, 8ULL}) {
    const TileOverflowInputs x = MakeTileOverflowInputs(rows, kK, rng_);
    const Buffer x_ord_dev(x.ordinary);
    const Buffer x_ovf_dev(x.overflowing);
    const Buffer y_dev(rows * kNOut * sizeof(float));
    for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
      SCOPED_TRACE(std::format("tile_f32_ovf rows={} id={}", rows, decode::DecoderName(id)));
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      float ord_ms = 0.0F;
      float ovf_ms = 0.0F;
      TimeRunVector(w->weight(), kNOut, rows, kK, x_ord_dev.as<float>(), y_dev.as<float>(), ord_ms);
      TimeRunVector(w->weight(), kNOut, rows, kK, x_ovf_dev.as<float>(), y_dev.as<float>(), ovf_ms);
      EXPECT_LT(ovf_ms, std::max(0.08F, ord_ms * 3.0F))
          << "ovf_ms=" << ovf_ms << " ord_ms=" << ord_ms;
    }
  }
}

// Regression (M3.7 re-review Findings #4 and #5 on W4A8):
// - Precomputed per-row row_unsafe[t] in Scratch preserves quantized==true reuse
//   (including rows > 8 multi-launch), D-092 row-invariance on mixed safe/unsafe
//   batches, and kFp4 input mode with extreme/subnormal scales on reused scratch.
// - Pre-loop ts_safe / row_unsafe / xf check skips the FP32 K-loop when all
//   rows are unsafe (e.g. ts = 2^-27) in both split and scale-atom layouts.
TEST_F(DecodeGpuTest, Nvfp4W4A8PrecomputedRowUnsafeEarlyExitAndReuse) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  const float kTwoNeg27 = std::ldexp(1.0F, -27);
  const float kTwoNeg149 = std::ldexp(1.0F, -149);
  const float kTwo26 = std::ldexp(1.0F, 26);
  const float kTwo126 = std::ldexp(1.0F, 126);
  const float kOne = 1.0F;

  auto make_unit_weight = [&](DecoderId id, float ts_val, std::uint8_t code_byte = 0x22U,
                              std::uint8_t scale_byte = 0x38U) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts_val, sizeof(float));
        }
      }
    }
    return Upload(host);
  };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));

    // 1. ts = 2^-27 (all-unsafe early exit) for M=1, M=3, and M=9 (two launches).
    const auto w_ts27 = make_unit_weight(id, kTwoNeg27);
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{9}}) {
      std::vector<float> x_h(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        const float v = static_cast<float>(r + 1U);
        std::fill(x_h.begin() + static_cast<std::ptrdiff_t>(r * kK),
                  x_h.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kK), v);
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
      const Buffer scratch(sb);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_ts27->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = kK,
                                        .y = y_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t r = 0; r < rows; ++r) {
        const float want = static_cast<float>(r + 1U) * static_cast<float>(kK) * kTwoNeg27;
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_FLOAT_EQ(got[(r * kNOut) + o], want) << "ts27 rows=" << rows << " r=" << r;
        }
      }
    }

    // 2. quantized == true reuse with mixed safe/unsafe rows (M=9, rows 1 and 8 unsafe)
    //    plus D-092 row-invariance check at M=3 vs M=1.
    const auto w_big = make_unit_weight(id, kTwo126);
    const auto w_unit = make_unit_weight(id, kOne);
    {
      constexpr std::uint64_t kBatchRows = 9;
      std::vector<float> x_h(kBatchRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kBatchRows; ++r) {
        if (r == 1 || r == 8) {
          // Subnormal activation scale -> row_unsafe[r] == 1.
          x_h[(r * kK) + 0U] = 127.0F * kTwoNeg149;
        } else {
          // Safe activation scale -> row_unsafe[r] == 0.
          x_h[(r * kK) + 0U] = static_cast<float>(r + 1U);
        }
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, kBatchRows);
      const Buffer scratch(sb);
      const Buffer y1_dev(kBatchRows * kNOut * sizeof(float));
      const Buffer y2_dev(kBatchRows * kNOut * sizeof(float));
      // First call quantizes into scratch (including row_unsafe[0..8]).
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_unit->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kBatchRows,
                                        .x_stride = kK,
                                        .y = y1_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/false)
                      .has_value());
      // Second call reuses quantized scratch (quantized == true) on w_big (ts = 2^126).
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_big->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kBatchRows,
                                        .x_stride = kK,
                                        .y = y2_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/true)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got2 = y2_dev.Get<float>();
      const float want_sub = 127.0F * std::ldexp(1.0F, -23);
      for (std::uint64_t r : {std::uint64_t{1}, std::uint64_t{8}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_FLOAT_EQ(got2[(r * kNOut) + o], want_sub) << "reuse r=" << r << " o=" << o;
        }
      }

      // Third call reuses the same quantized scratch (quantized == true) on a
      // weight with SAFE ts = 2^26, block scale 2^-9 (UE4M3 0x01), code nibble
      // 4 (+2.0): ts_safe == true, so only row_unsafe[1] and row_unsafe[8]
      // (past the 8-row launch boundary) route those rows to FP64 fallback.
      // Without FP64 fallback, sw * xs = 2^-9 * 2^-149 flushes to 0.0f; with
      // FP64 fallback, (2*2*127) * 2^-149 * 0.5 * 2^-9 * 2^26 == 0x1.fcp-125f.
      const auto w_safe_ts_sub =
          make_unit_weight(id, kTwo26, /*code_byte=*/0x44U, /*scale_byte=*/0x01U);
      const Buffer y2b_dev(kBatchRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_safe_ts_sub->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kBatchRows,
                                        .x_stride = kK,
                                        .y = y2b_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/true)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got2b = y2b_dev.Get<float>();
      for (std::uint64_t r : {std::uint64_t{1}, std::uint64_t{8}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_EQ(got2b[(r * kNOut) + o], 0x1.fcp-125F)
              << "reuse safe-ts subnormal r=" << r << " o=" << o;
        }
      }

      // 3. kFp4 input mode on the SAME scratch buffer (whose row_unsafe was dirtied above)
      //    with extreme/subnormal activation scales.
      std::vector<float> x_fp4(kBatchRows * kK, 0.0F);
      for (std::uint64_t r = 0; r < kBatchRows; ++r) {
        const float val = (r % 3 == 0) ? 1.0F : ((r % 3 == 1) ? std::ldexp(1.0F, -100) : kTwoNeg27);
        std::fill(x_fp4.begin() + static_cast<std::ptrdiff_t>(r * kK),
                  x_fp4.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kK), val);
      }
      const Buffer x_fp4_dev(x_fp4);
      const Buffer y_fp4_dev(kBatchRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_unit->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_fp4_dev.as<float>(),
                                        .rows = kBatchRows,
                                        .x_stride = kK,
                                        .y = y_fp4_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kFp4, nullptr, /*quantized=*/false)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_fp4 = y_fp4_dev.Get<float>();
      for (std::uint64_t r = 0; r < kBatchRows; ++r) {
        const float val = (r % 3 == 0) ? 1.0F : ((r % 3 == 1) ? std::ldexp(1.0F, -100) : kTwoNeg27);
        const float want = val * static_cast<float>(kK);
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_TRUE(std::isfinite(got_fp4[(r * kNOut) + o])) << "fp4 r=" << r << " o=" << o;
          ASSERT_NEAR(got_fp4[(r * kNOut) + o], want, want * 0.05F) << "fp4 r=" << r << " o=" << o;
        }
      }
    }

    // 4. D-092 row-invariance: mixed safe/unsafe batch (M=3) vs M=1 bit-for-bit.
    {
      constexpr std::uint64_t kMixRows = 3;
      std::vector<float> x_mix(kMixRows * kK, 0.0F);
      for (std::uint64_t k = 0; k < kK; ++k) {
        x_mix[(0U * kK) + k] = 0.25F * static_cast<float>((k % 7U) + 1U);
        x_mix[(2U * kK) + k] = -0.5F * static_cast<float>((k % 5U) + 1U);
      }
      x_mix[(1U * kK) + 0U] = 127.0F * kTwoNeg149;  // row 1 unsafe xs
      const Buffer x_mix_dev(x_mix);
      const std::uint64_t sb3 = decode::Nvfp4W4A8Scratch(kK, kMixRows);
      const Buffer scratch3(sb3);
      const Buffer y3_dev(kMixRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_unit->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_mix_dev.as<float>(),
                                        .rows = kMixRows,
                                        .x_stride = kK,
                                        .y = y3_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch3.as<void>(),
                                        .scratch_bytes = sb3},
                                       decode::W4A8Input::kInt8, nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got3 = y3_dev.Get<float>();

      const std::uint64_t sb1 = decode::Nvfp4W4A8Scratch(kK, 1);
      const Buffer scratch1(sb1);
      const Buffer y1_dev(kNOut * sizeof(float));
      for (std::uint64_t r = 0; r < kMixRows; ++r) {
        std::vector<float> x_one(x_mix.begin() + static_cast<std::ptrdiff_t>(r * kK),
                                 x_mix.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kK));
        const Buffer x1_dev(x_one);
        ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_unit->weight(),
                                          .first = 0,
                                          .outputs = kNOut,
                                          .x = x1_dev.as<float>(),
                                          .rows = 1,
                                          .x_stride = kK,
                                          .y = y1_dev.as<float>(),
                                          .y_stride = kNOut,
                                          .scratch = scratch1.as<void>(),
                                          .scratch_bytes = sb1},
                                         decode::W4A8Input::kInt8, nullptr)
                        .has_value());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto got1 = y1_dev.Get<float>();
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          std::uint32_t b3 = 0, b1 = 0;
          std::memcpy(&b3, &got3[(r * kNOut) + o], sizeof(b3));
          std::memcpy(&b1, &got1[o], sizeof(b1));
          ASSERT_EQ(b3, b1) << "D-092 row-invariance mismatch r=" << r << " o=" << o;
        }
      }
    }
  }
}

// Regression (M3.7 P2 fixes on W4A8):
// - Cols=6 specialization (M=5, M=6) matches M=1 bit-for-bit (D-092) for both
//   split and scale-atom layouts, safe and mixed safe/unsafe rows, and GLU.
// - 8-chunk quantizer (K=28,672 = 7 chunks) captures an unsafe block in chunk 6
//   and preserves row_unsafe across rows=9 (t0=8) and quantized==true reuse.
TEST_F(DecodeGpuTest, Nvfp4W4A8Cols6AndEightChunkQuantize) {
  const float kTwoNeg149 = std::ldexp(1.0F, -149);
  const float kTwo26 = std::ldexp(1.0F, 26);

  auto make_const_weight = [&](DecoderId id, std::uint64_t k, std::uint64_t n, float ts_val,
                               std::uint8_t code_byte, std::uint8_t scale_byte) {
    HostWeight host = MakeWeight(id, k, n, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts_val, sizeof(float));
        }
      }
    }
    return Upload(host);
  };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));

    // 1. M=5 and M=6 D-092 bit-for-bit row invariance vs M=1 (random weights,
    //    both kInt8 with mixed safe/unsafe rows and kFp4, plus GLU).
    {
      constexpr std::uint64_t kK = 256;
      constexpr std::uint64_t kNOut = 256;
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      const auto w_up = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      for (const std::uint64_t rows : {std::uint64_t{5}, std::uint64_t{6}}) {
        for (const decode::W4A8Input input : {decode::W4A8Input::kInt8, decode::W4A8Input::kFp4}) {
          std::vector<float> x_h(rows * kK, 0.0F);
          for (std::uint64_t r = 0; r < rows; ++r) {
            if (input == decode::W4A8Input::kInt8 && r == rows - 1U) {
              x_h[(r * kK) + 0U] = 127.0F * kTwoNeg149;  // last live row unsafe
            } else {
              for (std::uint64_t k = 0; k < kK; ++k) {
                const float sign = ((r + k) % 2U == 0U) ? 1.0F : -1.0F;
                x_h[(r * kK) + k] = sign * 0.125F * static_cast<float>(((r * 3U + k) % 9U) + 1U);
              }
            }
          }
          const Buffer x_dev(x_h);
          const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
          const Buffer scratch(sb);
          const Buffer y_dev(rows * kNOut * sizeof(float));
          const Buffer y_glu_dev(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w->weight(),
                                            .first = 0,
                                            .outputs = kNOut,
                                            .x = x_dev.as<float>(),
                                            .rows = rows,
                                            .x_stride = kK,
                                            .y = y_dev.as<float>(),
                                            .y_stride = kNOut,
                                            .scratch = scratch.as<void>(),
                                            .scratch_bytes = sb},
                                           input, nullptr)
                          .has_value());
          ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w->weight(),
                                               .gate_first = 0,
                                               .up = w_up->weight(),
                                               .up_first = 0,
                                               .outputs = kNOut,
                                               .glu = {.kind = ir::GluKind::kSwiGlu},
                                               .x = x_dev.as<float>(),
                                               .rows = rows,
                                               .x_stride = kK,
                                               .y = y_glu_dev.as<float>(),
                                               .y_stride = kNOut},
                                              input, scratch.as<void>(), sb, nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got = y_dev.Get<float>();
          const auto got_glu = y_glu_dev.Get<float>();

          const std::uint64_t sb1 = decode::Nvfp4W4A8Scratch(kK, 1);
          const Buffer scratch1(sb1);
          const Buffer y1_dev(kNOut * sizeof(float));
          const Buffer y1_glu_dev(kNOut * sizeof(float));
          for (std::uint64_t r = 0; r < rows; ++r) {
            std::vector<float> x1(x_h.begin() + static_cast<std::ptrdiff_t>(r * kK),
                                  x_h.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kK));
            const Buffer x1_dev(x1);
            ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = x1_dev.as<float>(),
                                              .rows = 1,
                                              .x_stride = kK,
                                              .y = y1_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch1.as<void>(),
                                              .scratch_bytes = sb1},
                                             input, nullptr)
                            .has_value());
            ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w->weight(),
                                                 .gate_first = 0,
                                                 .up = w_up->weight(),
                                                 .up_first = 0,
                                                 .outputs = kNOut,
                                                 .glu = {.kind = ir::GluKind::kSwiGlu},
                                                 .x = x1_dev.as<float>(),
                                                 .rows = 1,
                                                 .x_stride = kK,
                                                 .y = y1_glu_dev.as<float>(),
                                                 .y_stride = kNOut},
                                                input, scratch1.as<void>(), sb1, nullptr)
                            .has_value());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto got1 = y1_dev.Get<float>();
            const auto got1_glu = y1_glu_dev.Get<float>();
            for (std::uint64_t o = 0; o < kNOut; ++o) {
              std::uint32_t bm = 0, b1 = 0, gm = 0, g1 = 0;
              std::memcpy(&bm, &got[(r * kNOut) + o], sizeof(bm));
              std::memcpy(&b1, &got1[o], sizeof(b1));
              ASSERT_EQ(bm, b1) << "Cols=6 D-092 mismatch rows=" << rows << " r=" << r
                                << " o=" << o;
              std::memcpy(&gm, &got_glu[(r * kNOut) + o], sizeof(gm));
              std::memcpy(&g1, &got1_glu[o], sizeof(g1));
              ASSERT_EQ(gm, g1) << "Cols=6 GLU D-092 mismatch rows=" << rows << " r=" << r
                                << " o=" << o;
            }
          }
        }
      }
    }

    // 2. K = 28,672 (Llama 70B down_proj, 7 quantizer chunks) with an unsafe
    //    subnormal block ONLY in chunk 6 (block 6 * 256 + 17 = 1553), rows = 9
    //    (exercising t0 = 8 row_unsafe pointer offset + quantized==true reuse).
    {
      constexpr std::uint64_t kLongK = 28672;
      constexpr std::uint64_t kNOut = 128;
      constexpr std::uint64_t kLongRows = 9;
      constexpr std::uint64_t kChunk6Idx = ((6U * 256U) + 17U) * 16U;
      const auto w_safe_ts_sub = make_const_weight(id, kLongK, kNOut, kTwo26,
                                                   /*code_byte=*/0x44U, /*scale_byte=*/0x01U);
      std::vector<float> x_h(kLongRows * kLongK, 0.0F);
      for (std::uint64_t r = 0; r < kLongRows; ++r) {
        if (r == 1 || r == 5 || r == 8) {
          x_h[(r * kLongK) + kChunk6Idx] = 127.0F * kTwoNeg149;
        } else {
          x_h[(r * kLongK) + 0U] = 1.0F;
        }
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kLongK, kLongRows);
      const Buffer scratch(sb);
      const Buffer y1_dev(kLongRows * kNOut * sizeof(float));
      const Buffer y2_dev(kLongRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_safe_ts_sub->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kLongRows,
                                        .x_stride = kLongK,
                                        .y = y1_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/false)
                      .has_value());
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_safe_ts_sub->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kLongRows,
                                        .x_stride = kLongK,
                                        .y = y2_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/true)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got1 = y1_dev.Get<float>();
      const auto got2 = y2_dev.Get<float>();
      for (std::uint64_t r : {std::uint64_t{1}, std::uint64_t{5}, std::uint64_t{8}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_EQ(got1[(r * kNOut) + o], 0x1.fcp-125F)
              << "7-chunk chunk6 unsafe r=" << r << " o=" << o;
          ASSERT_EQ(got2[(r * kNOut) + o], 0x1.fcp-125F)
              << "7-chunk chunk6 reuse r=" << r << " o=" << o;
        }
      }
      // Safe rows: code 4 (+2.0) * scale 2^-9 * ts 2^26 * x=1.0 = 2^18.
      const float want_safe = std::ldexp(1.0F, 18);
      for (std::uint64_t r : {std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{7}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_FLOAT_EQ(got1[(r * kNOut) + o], want_safe) << "7-chunk safe r=" << r << " o=" << o;
          ASSERT_FLOAT_EQ(got2[(r * kNOut) + o], want_safe)
              << "7-chunk safe reuse r=" << r << " o=" << o;
        }
      }
    }
  }
}

// Verifies:
// - Cols=7 and Cols=8 specializations preserve D-092 bit-for-bit row invariance
//   for M=7,8 across split and scale-atom layouts, safe and mixed safe/unsafe
//   rows, and SwiGLU.
// - 16-chunk quantizer (K=40,960 = 10 chunks, Ripple 65B) captures an unsafe
//   block in chunk 9 and preserves row_unsafe across rows=9 (t0=8) and
//   quantized==true reuse.
TEST_F(DecodeGpuTest, Nvfp4W4A8Cols78AndTenChunkQuantize) {
  const float kTwoNeg149 = std::ldexp(1.0F, -149);
  const float kTwo26 = std::ldexp(1.0F, 26);

  auto make_const_weight = [&](DecoderId id, std::uint64_t k, std::uint64_t n, float ts_val,
                               std::uint8_t code_byte, std::uint8_t scale_byte) {
    HostWeight host = MakeWeight(id, k, n, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts_val, sizeof(float));
        }
      }
    }
    return Upload(host);
  };

  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));

    // 1. M=7 and M=8 D-092 bit-for-bit row invariance vs M=1 (random weights,
    //    both kInt8 with mixed safe/unsafe rows and kFp4, plus SwiGLU).
    {
      constexpr std::uint64_t kK = 256;
      constexpr std::uint64_t kNOut = 256;
      const auto w = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      const auto w_up = Upload(MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1));
      for (const std::uint64_t rows : {std::uint64_t{7}, std::uint64_t{8}}) {
        for (const decode::W4A8Input input : {decode::W4A8Input::kInt8, decode::W4A8Input::kFp4}) {
          std::vector<float> x_h(rows * kK, 0.0F);
          for (std::uint64_t r = 0; r < rows; ++r) {
            if (input == decode::W4A8Input::kInt8 && r == rows - 1U) {
              x_h[(r * kK) + 0U] = 127.0F * kTwoNeg149;  // last live row unsafe
            } else {
              for (std::uint64_t k = 0; k < kK; ++k) {
                const float sign = ((r + k) % 2U == 0U) ? 1.0F : -1.0F;
                x_h[(r * kK) + k] = sign * 0.125F * static_cast<float>(((r * 3U + k) % 9U) + 1U);
              }
            }
          }
          const Buffer x_dev(x_h);
          const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kK, rows);
          const Buffer scratch(sb);
          const Buffer y_dev(rows * kNOut * sizeof(float));
          const Buffer y_glu_dev(rows * kNOut * sizeof(float));
          ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w->weight(),
                                            .first = 0,
                                            .outputs = kNOut,
                                            .x = x_dev.as<float>(),
                                            .rows = rows,
                                            .x_stride = kK,
                                            .y = y_dev.as<float>(),
                                            .y_stride = kNOut,
                                            .scratch = scratch.as<void>(),
                                            .scratch_bytes = sb},
                                           input, nullptr)
                          .has_value());
          ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w->weight(),
                                               .gate_first = 0,
                                               .up = w_up->weight(),
                                               .up_first = 0,
                                               .outputs = kNOut,
                                               .glu = {.kind = ir::GluKind::kSwiGlu},
                                               .x = x_dev.as<float>(),
                                               .rows = rows,
                                               .x_stride = kK,
                                               .y = y_glu_dev.as<float>(),
                                               .y_stride = kNOut},
                                              input, scratch.as<void>(), sb, nullptr)
                          .has_value());
          ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          const auto got = y_dev.Get<float>();
          const auto got_glu = y_glu_dev.Get<float>();

          const std::uint64_t sb1 = decode::Nvfp4W4A8Scratch(kK, 1);
          const Buffer scratch1(sb1);
          const Buffer y1_dev(kNOut * sizeof(float));
          const Buffer y1_glu_dev(kNOut * sizeof(float));
          for (std::uint64_t r = 0; r < rows; ++r) {
            std::vector<float> x1(x_h.begin() + static_cast<std::ptrdiff_t>(r * kK),
                                  x_h.begin() + static_cast<std::ptrdiff_t>((r + 1U) * kK));
            const Buffer x1_dev(x1);
            ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w->weight(),
                                              .first = 0,
                                              .outputs = kNOut,
                                              .x = x1_dev.as<float>(),
                                              .rows = 1,
                                              .x_stride = kK,
                                              .y = y1_dev.as<float>(),
                                              .y_stride = kNOut,
                                              .scratch = scratch1.as<void>(),
                                              .scratch_bytes = sb1},
                                             input, nullptr)
                            .has_value());
            ASSERT_TRUE(decode::RunNvfp4W4A8Glu({.gate = w->weight(),
                                                 .gate_first = 0,
                                                 .up = w_up->weight(),
                                                 .up_first = 0,
                                                 .outputs = kNOut,
                                                 .glu = {.kind = ir::GluKind::kSwiGlu},
                                                 .x = x1_dev.as<float>(),
                                                 .rows = 1,
                                                 .x_stride = kK,
                                                 .y = y1_glu_dev.as<float>(),
                                                 .y_stride = kNOut},
                                                input, scratch1.as<void>(), sb1, nullptr)
                            .has_value());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto got1 = y1_dev.Get<float>();
            const auto got1_glu = y1_glu_dev.Get<float>();
            for (std::uint64_t o = 0; o < kNOut; ++o) {
              std::uint32_t bm = 0, b1 = 0, gm = 0, g1 = 0;
              std::memcpy(&bm, &got[(r * kNOut) + o], sizeof(bm));
              std::memcpy(&b1, &got1[o], sizeof(b1));
              ASSERT_EQ(bm, b1) << "Cols=" << rows << " D-092 mismatch r=" << r << " o=" << o;
              std::memcpy(&gm, &got_glu[(r * kNOut) + o], sizeof(gm));
              std::memcpy(&g1, &got1_glu[o], sizeof(g1));
              ASSERT_EQ(gm, g1) << "Cols=" << rows << " GLU D-092 mismatch r=" << r << " o=" << o;
            }
          }
        }
      }
    }

    // 2. K = 40,960 (Ripple 65B, 10 quantizer chunks) with an unsafe subnormal
    //    block ONLY in chunk 9 (block 9 * 256 + 17 = 2321), rows = 9
    //    (exercising t0 = 8 row_unsafe pointer offset + quantized==true reuse).
    {
      constexpr std::uint64_t kLongK = 40960;
      constexpr std::uint64_t kNOut = 128;
      constexpr std::uint64_t kLongRows = 9;
      constexpr std::uint64_t kChunk9Idx = ((9U * 256U) + 17U) * 16U;
      const auto w_safe_ts_sub = make_const_weight(id, kLongK, kNOut, kTwo26,
                                                   /*code_byte=*/0x44U, /*scale_byte=*/0x01U);
      std::vector<float> x_h(kLongRows * kLongK, 0.0F);
      for (std::uint64_t r = 0; r < kLongRows; ++r) {
        if (r == 1 || r == 5 || r == 8) {
          x_h[(r * kLongK) + kChunk9Idx] = 127.0F * kTwoNeg149;
        } else {
          x_h[(r * kLongK) + 0U] = 1.0F;
        }
      }
      const Buffer x_dev(x_h);
      const std::uint64_t sb = decode::Nvfp4W4A8Scratch(kLongK, kLongRows);
      const Buffer scratch(sb);
      const Buffer y1_dev(kLongRows * kNOut * sizeof(float));
      const Buffer y2_dev(kLongRows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_safe_ts_sub->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kLongRows,
                                        .x_stride = kLongK,
                                        .y = y1_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/false)
                      .has_value());
      ASSERT_TRUE(decode::RunNvfp4W4A8({.weight = w_safe_ts_sub->weight(),
                                        .first = 0,
                                        .outputs = kNOut,
                                        .x = x_dev.as<float>(),
                                        .rows = kLongRows,
                                        .x_stride = kLongK,
                                        .y = y2_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .scratch = scratch.as<void>(),
                                        .scratch_bytes = sb},
                                       decode::W4A8Input::kInt8, nullptr, /*quantized=*/true)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got1 = y1_dev.Get<float>();
      const auto got2 = y2_dev.Get<float>();
      for (std::uint64_t r : {std::uint64_t{1}, std::uint64_t{5}, std::uint64_t{8}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_EQ(got1[(r * kNOut) + o], 0x1.fcp-125F)
              << "10-chunk chunk9 unsafe r=" << r << " o=" << o;
          ASSERT_EQ(got2[(r * kNOut) + o], 0x1.fcp-125F)
              << "10-chunk chunk9 reuse r=" << r << " o=" << o;
        }
      }
      // Safe rows: code 4 (+2.0) * scale 2^-9 * ts 2^26 * x=1.0 = 2^18.
      const float want_safe = std::ldexp(1.0F, 18);
      for (std::uint64_t r : {std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{7}}) {
        for (std::uint64_t o = 0; o < kNOut; ++o) {
          ASSERT_FLOAT_EQ(got1[(r * kNOut) + o], want_safe)
              << "10-chunk safe r=" << r << " o=" << o;
          ASSERT_FLOAT_EQ(got2[(r * kNOut) + o], want_safe)
              << "10-chunk safe reuse r=" << r << " o=" << o;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, Nvfp4GluSiluNegativeTailPreservesFiniteProduct) {
  constexpr std::uint64_t kK = 256;
  constexpr std::uint64_t kNOut = 256;
  const auto make_const = [&](DecoderId id, std::uint8_t code_byte, std::uint8_t scale_byte,
                              float ts) {
    HostWeight host = MakeWeight(id, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
    for (std::size_t i = 0; i < host.roles.size(); ++i) {
      if (host.roles[i] == PartRole::kCodes) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(code_byte));
      } else if (host.roles[i] == PartRole::kBlockScales) {
        std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(scale_byte));
      } else if (host.roles[i] == PartRole::kTensorScale) {
        for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size();
             off += sizeof(float)) {
          std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
        }
      }
    }
    return Upload(host);
  };

  // gate = -90.0f (E2M1 -1.0 = 0xA, sc = 1.0 = 0x38, ts = 90.0f),
  // up = 2^126 (E2M1 +1.0 = 0x2, sc = 1.0 = 0x38, ts = 2^126).
  // silu(-90) * 2^126 = -6.2736254f; expf(90) overflows FLT_MAX if computed naively.
  const float want = static_cast<float>((-90.0 * std::exp(-90.0)) * std::ldexp(1.0, 126));
  for (const DecoderId id : {DecoderId::kNvfp4Split, DecoderId::kNvfp4Atoms}) {
    SCOPED_TRACE(std::format("id={}", decode::DecoderName(id)));
    const auto w_gate = make_const(id, 0xAAU, 0x38U, 90.0F);
    const auto w_up = make_const(id, 0x22U, 0x38U, std::ldexp(1.0F, 126));
    for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{3}}) {
      std::vector<float> x_h(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) x_h[(r * kK) + 0U] = 1.0F;
      const Buffer x_dev(x_h);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVectorGlu({.gate = w_gate->weight(),
                                        .gate_first = 0,
                                        .up = w_up->weight(),
                                        .up_first = 0,
                                        .outputs = kNOut,
                                        .glu = {.kind = ir::GluKind::kSwiGlu},
                                        .x = x_dev.as<float>(),
                                        .rows = rows,
                                        .x_stride = kK,
                                        .y = y_dev.as<float>(),
                                        .y_stride = kNOut,
                                        .vector_path = decode::VectorPath::kAutoRows},
                                       nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t i = 0; i < rows * kNOut; ++i) {
        ASSERT_NEAR(got[i], want, std::fabs(want) * 1e-5F) << "rows=" << rows << " i=" << i;
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineFiveBitAndGeneralBitWidthsMatchReference) {
  // Exact MLX-4bit Qwen4-35B-A3B switch_mlp.down_proj shape: 5-bit affine,
  // group=64, K=512, N=2048, plus general 2/3/6-bit affine in bias & ZP modes.
  for (const std::uint8_t bits :
       {std::uint8_t{2}, std::uint8_t{3}, std::uint8_t{5}, std::uint8_t{6}}) {
    for (const bool zero_point : {false, true}) {
      SCOPED_TRACE(std::format("bits={} zero_point={}", bits, zero_point));
      const std::uint64_t k = bits == 5 ? 512U : 256U;
      const std::uint64_t n = bits == 5 ? 2048U : 128U;
      const std::uint16_t group = 64U;
      const auto w = Upload(MakeWeight(DecoderId::kAffineSplit, k, n, 1, rng_, false, 1, 128, 128,
                                       zero_point, group, bits));
      // 1. Vector (M=1, M=4)
      for (const std::uint64_t rows : {std::uint64_t{1}, std::uint64_t{4}}) {
        const auto x = MakeInputs(rows, k, rng_);
        Buffer y(rows * n * sizeof(float));
        const auto r = decode::RunVector({.weight = w->weight(),
                                          .first = 0,
                                          .outputs = n,
                                          .x = x.device->as<float>(),
                                          .rows = rows,
                                          .x_stride = x.stride,
                                          .y = y.as<float>(),
                                          .y_stride = n},
                                         nullptr);
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto got = y.Get<float>();
        const double tol = Tolerance(DecoderId::kAffineSplit, false, k);
        for (std::uint64_t row = 0; row < rows; ++row) {
          for (std::uint64_t j = 0; j < n; ++j) {
            const Dot d = DotOf(w->row(0, j), x.row(row), k);
            ASSERT_LE(std::abs(got[(row * n) + j] - d.sum), Bound(d, tol))
                << "vector rows=" << rows << " row=" << row << " j=" << j;
          }
        }
      }
      // 2. Matrix (M=32)
      {
        constexpr std::uint64_t kMatRows = 32;
        const auto x = MakeInputs(kMatRows, k, rng_);
        Buffer y(kMatRows * n * sizeof(float));
        const auto r = decode::RunMatrix({.weight = w->weight(),
                                          .first = 0,
                                          .outputs = n,
                                          .x = x.device->as<float>(),
                                          .rows = kMatRows,
                                          .x_stride = x.stride,
                                          .y = y.as<float>(),
                                          .y_stride = n},
                                         decode::MatrixPath::kMma, nullptr);
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto got = y.Get<float>();
        const double tol = Tolerance(DecoderId::kAffineSplit, true, k);
        for (std::uint64_t row = 0; row < kMatRows; ++row) {
          for (std::uint64_t j = 0; j < n; ++j) {
            const Dot d = DotOf(w->row(0, j), x.row(row), k);
            ASSERT_LE(std::abs(got[(row * n) + j] - d.sum), Bound(d, tol))
                << "matrix row=" << row << " j=" << j;
          }
        }
      }
      // 3. Rows gather
      {
        const std::vector<std::int32_t> ids = {0, 1, static_cast<std::int32_t>(n / 2),
                                               static_cast<std::int32_t>(n - 1)};
        const Buffer d_ids(ids);
        Buffer y(ids.size() * k * sizeof(float));
        const auto r = decode::RunRows({.weight = w->weight(),
                                        .ids = d_ids.as<std::int32_t>(),
                                        .count = ids.size(),
                                        .out = y.as<float>(),
                                        .out_stride = k},
                                       nullptr);
        ASSERT_TRUE(r.has_value()) << r.error();
        const auto got = y.Get<float>();
        for (std::size_t idx = 0; idx < ids.size(); ++idx) {
          const float* ref_row = w->row(0, static_cast<std::uint64_t>(ids[idx]));
          for (std::uint64_t j = 0; j < k; ++j) {
            ASSERT_FLOAT_EQ(got[(idx * k) + j], ref_row[j]) << "rows idx=" << idx << " j=" << j;
          }
        }
      }
    }
  }
  // 4. Grouped mul_mat_id on 5-bit affine, group=64, [512, 2048, E] (both
  //    vector decode and 64-row tiled prefill).
  constexpr std::uint64_t kDownK = 512;
  constexpr std::uint64_t kDownN = 2048;
  constexpr std::uint64_t kExperts = 8;
  constexpr std::uint64_t kUsed = 4;
  std::vector<std::unique_ptr<DeviceWeight>> experts;
  std::vector<decode::Operand> ops;
  experts.reserve(kExperts);
  ops.reserve(kExperts);
  for (std::uint64_t e = 0; e < kExperts; ++e) {
    experts.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, kDownK, kDownN, 1, rng_, false, 1,
                                        128, 128, false, 64, 5)));
    const auto op = decode::OperandOf(experts.back()->weight());
    ASSERT_TRUE(op.has_value()) << op.error();
    ops.push_back(*op);
  }
  const Buffer table(ops);
  for (const bool vector : {true, false}) {
    const std::uint64_t tokens = vector ? 2U : 24U;
    const auto x = MakeInputs(tokens, kDownK, rng_);
    std::vector<std::vector<std::int32_t>> by_expert(kExperts);
    std::vector<std::vector<std::int32_t>> out_by_expert(kExperts);
    std::vector<std::vector<std::uint64_t>> routes(tokens, std::vector<std::uint64_t>(kUsed));
    for (std::uint64_t t = 0; t < tokens; ++t) {
      for (std::uint64_t s = 0; s < kUsed; ++s) {
        const std::uint64_t e = (t * 3U + s) % kExperts;
        routes[t][s] = e;
        by_expert[e].push_back(static_cast<std::int32_t>(t));
        out_by_expert[e].push_back(static_cast<std::int32_t>((t * kUsed) + s));
      }
    }
    std::vector<std::int32_t> offsets = {0};
    std::vector<std::int32_t> pair_rows;
    std::vector<std::int32_t> pair_out;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      pair_rows.insert(pair_rows.end(), by_expert[e].begin(), by_expert[e].end());
      pair_out.insert(pair_out.end(), out_by_expert[e].begin(), out_by_expert[e].end());
      offsets.push_back(static_cast<std::int32_t>(pair_rows.size()));
    }
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer d_out(pair_out);
    const std::uint64_t y_rows = tokens * kUsed;
    Buffer y(y_rows * kDownN * sizeof(float));
    y.Fill(0);
    const decode::GroupedProduct p{.format = experts[0]->format,
                                   .experts = table.as<decode::Operand>(),
                                   .experts_count = kExperts,
                                   .first = 0,
                                   .outputs = kDownN,
                                   .offsets = d_offsets.as<std::int32_t>(),
                                   .pair_rows = d_rows.as<std::int32_t>(),
                                   .pair_out = d_out.as<std::int32_t>(),
                                   .pairs = pair_rows.size(),
                                   .x = x.device->as<float>(),
                                   .x_rows = tokens,
                                   .x_stride = x.stride,
                                   .y = y.as<float>(),
                                   .y_rows = y_rows,
                                   .y_stride = kDownN,
                                   .rows_hint = vector ? tokens : 20U,
                                   .force_vector = vector};
    const auto ran = decode::RunGrouped(p, nullptr);
    ASSERT_TRUE(ran.has_value()) << ran.error();
    const auto got = y.Get<float>();
    const double tol = Tolerance(DecoderId::kAffineSplit, !vector, kDownK);
    for (std::uint64_t t = 0; t < tokens; ++t) {
      for (std::uint64_t s = 0; s < kUsed; ++s) {
        const DeviceWeight& w = *experts[routes[t][s]];
        for (std::uint64_t j = 0; j < kDownN; ++j) {
          const Dot d = DotOf(w.row(0, j), x.row(t), kDownK);
          const double value = got[(((t * kUsed) + s) * kDownN) + j];
          ASSERT_LE(std::abs(value - d.sum), Bound(d, tol))
              << "grouped vector=" << vector << " t=" << t << " s=" << s << " j=" << j;
        }
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedPipe4568BitMatchesReference) {
  if (arch_ < 80) GTEST_SKIP() << "AffineGroupedPipeKernel requires sm_80+";
  auto to_bf16 = [](float v) -> std::uint16_t {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
    return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >> 16U);
  };
  auto from_bf16 = [](std::uint16_t h) -> float {
    return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
  };

  struct Case {
    std::uint8_t bits;
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
    std::uint32_t experts;
    std::uint64_t tokens;
    bool bf16_io;
  };
  const std::array<Case, 9> cases{{
      // 4-bit baseline (BM=64, group=64, F32 I/O)
      {4, 64, 256, 130, 3, 64, false},
      // 5-bit odd K (steps=3, row_bytes=120 -> 8 mod 16) + odd N (131, last-row bounds check!),
      // group=64, BM=64, BF16 I/O
      {5, 64, 192, 131, 3, 64, true},
      // 5-bit Qwen4-35B-A3B down_proj shape (K=512, group=64, BM=128 via mean pairs >= 48), F32 I/O
      {5, 64, 512, 192, 2, 128, false},
      // 5-bit group=32, odd K=192, BF16 I/O
      {5, 32, 192, 129, 2, 48, true},
      // 6-bit group=64, BM=64, BF16 I/O
      {6, 64, 256, 130, 3, 64, true},
      // 6-bit group=32, BM=128, F32 I/O
      {6, 32, 192, 128, 2, 120, false},
      // 8-bit group=64, BM=64 (kStages=2 -> 2 CTAs/SM), BF16 I/O
      {8, 64, 256, 130, 3, 64, true},
      // 8-bit group=32, BM=128 (kStages=2), F32 I/O
      {8, 32, 192, 129, 2, 120, false},
      // 8-bit group=64, BM=64, F32 I/O
      {8, 64, 128, 128, 2, 48, false},
  }};

  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("bits={} g={} K={} N={} E={} T={} bf16={}", c.bits, c.group, c.k, c.n,
                             c.experts, c.tokens, c.bf16_io));
    std::vector<std::unique_ptr<DeviceWeight>> ew;
    std::vector<std::unique_ptr<DeviceWeight>> ew2;
    std::vector<decode::Operand> ops;
    std::vector<decode::Operand> ops2;
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      ew.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128, 128,
                                     false, c.group, c.bits)));
      ew2.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128,
                                      128, false, c.group, c.bits)));
      auto op1 = decode::OperandOf(ew.back()->weight());
      auto op2 = decode::OperandOf(ew2.back()->weight());
      ASSERT_TRUE(op1.has_value() && op2.has_value());
      // Verify AffineDensePipeFits stays strictly 4-bit.
      EXPECT_EQ(decode::AffineDensePipeFits(*op1), c.bits == 4);
      ops.push_back(*op1);
      ops2.push_back(*op2);
    }
    const Buffer d_ops(ops);
    const Buffer d_ops2(ops2);
    const Inputs gx = MakeInputs(c.tokens, c.k, rng_);
    std::vector<std::uint16_t> x_bf16_host(c.tokens * c.k, 0U);
    for (std::uint64_t t = 0; t < c.tokens; ++t) {
      for (std::uint64_t j = 0; j < c.k; ++j) {
        x_bf16_host[(t * c.k) + j] = to_bf16(gx.row(t)[j]);
      }
    }
    const Buffer d_x_bf16(x_bf16_host);

    std::vector<std::int32_t> offsets(c.experts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_rows.size());
      for (std::uint64_t t = e; t < c.tokens; t += c.experts) {
        pair_rows.push_back(static_cast<std::int32_t>(t));
      }
    }
    offsets[c.experts] = static_cast<std::int32_t>(pair_rows.size());
    const std::uint64_t pairs = pair_rows.size();
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer gy_f32(pairs * c.n * sizeof(float));
    const Buffer gy_glu_f32(pairs * c.n * sizeof(float));
    const Buffer gy_bf16(pairs * c.n * sizeof(std::uint16_t));
    const Buffer gy_glu_bf16(pairs * c.n * sizeof(std::uint16_t));

    decode::GroupedProduct gp{};
    gp.format = ew[0]->weight().format;
    gp.experts = d_ops.as<decode::Operand>();
    gp.experts_count = c.experts;
    gp.first = 0;
    gp.outputs = c.n;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = c.bf16_io ? nullptr : gx.device->as<float>();
    gp.x_bf16 = c.bf16_io ? d_x_bf16.as<void>() : nullptr;
    gp.x_rows = c.tokens;
    gp.x_stride = c.bf16_io ? c.k : gx.stride;
    gp.y = c.bf16_io ? nullptr : gy_f32.as<float>();
    gp.y_bf16 = c.bf16_io ? gy_bf16.as<void>() : nullptr;
    gp.y_rows = pairs;
    gp.y_stride = c.n;
    gp.rows_hint = c.tokens;
    gp.tile_form = 2U;  // force AffineGroupedPipeKernel
    const auto ran_plain = decode::RunGrouped(gp, nullptr);
    ASSERT_TRUE(ran_plain.has_value()) << ran_plain.error();

    auto ggp = gp;
    ggp.y = c.bf16_io ? nullptr : gy_glu_f32.as<float>();
    ggp.y_bf16 = c.bf16_io ? gy_glu_bf16.as<void>() : nullptr;
    ggp.up_experts = d_ops2.as<decode::Operand>();
    ggp.up_format = ew2[0]->weight().format;
    ggp.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
    const auto ran_glu = decode::RunGroupedGlu(ggp, nullptr);
    ASSERT_TRUE(ran_glu.has_value()) << ran_glu.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_plain(pairs * c.n);
    std::vector<float> got_glu(pairs * c.n);
    if (c.bf16_io) {
      const auto pb = gy_bf16.Get<std::uint16_t>();
      const auto gb = gy_glu_bf16.Get<std::uint16_t>();
      for (std::size_t i = 0; i < pb.size(); ++i) {
        got_plain[i] = from_bf16(pb[i]);
        got_glu[i] = from_bf16(gb[i]);
      }
    } else {
      got_plain = gy_f32.Get<float>();
      got_glu = gy_glu_f32.Get<float>();
    }

    const double tol = c.bf16_io ? 2.5e-2 : Tolerance(DecoderId::kAffineSplit, true, c.k);
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      const DeviceWeight& w = *ew[e];
      const DeviceWeight& w2 = *ew2[e];
      for (std::int32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
        const std::uint64_t t = static_cast<std::uint64_t>(pair_rows[static_cast<std::size_t>(p)]);
        const float* x_row = gx.row(t);
        for (std::uint64_t j = 0; j < c.n; ++j) {
          const Dot dg = DotOf(w.row(0, j), x_row, c.k);
          const double got = got_plain[(static_cast<std::size_t>(p) * c.n) + j];
          ASSERT_LE(std::abs(got - dg.sum), Bound(dg, tol))
              << "plain e=" << e << " p=" << p << " j=" << j;
          const Dot du = DotOf(w2.row(0, j), x_row, c.k);
          const double want_glu = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
          const double got_g = got_glu[(static_cast<std::size_t>(p) * c.n) + j];
          const double glu_bound = (Bound(dg, tol) * (std::abs(du.sum) + 1.0)) +
                                   (Bound(du, tol) * (std::abs(dg.sum) + 1.0)) +
                                   (c.bf16_io ? (1.5e-2 * std::abs(want_glu) + 1e-3)
                                              : (1e-4 * std::abs(want_glu) + 1e-5));
          ASSERT_LE(std::abs(got_g - want_glu), glu_bound)
              << "glu e=" << e << " p=" << p << " j=" << j;
        }
      }
    }
  }

  // Dedicated 8-bit exactness regression guard: codes in 128..255 with odd LSBs
  // (129, 131, ..., 255) must NEVER lose their LSB via BF16 0x43004300 magic bias!
  {
    constexpr std::uint64_t kK8 = 64;
    constexpr std::uint64_t kN8 = 128;
    constexpr std::uint64_t kTokens8 = 32;
    HostWeight hw =
        MakeWeight(DecoderId::kAffineSplit, kK8, kN8, 1, rng_, false, 2, 128, 128, false, 64, 8);
    // Overwrite data with odd codes 129, 131, ..., 255 (all 64 odd values in [128..255]),
    // scale = 1.0f (BF16 0x3F80), bias = 0.0f.
    std::uint64_t expected_row_sum = 0;
    for (std::uint64_t k = 0; k < kK8; ++k) {
      expected_row_sum += 129ULL + (2ULL * k);
    }
    for (std::size_t pi = 0; pi < hw.roles.size(); ++pi) {
      if (hw.roles[pi] == PartRole::kCodes) {
        for (std::uint64_t r = 0; r < kN8; ++r) {
          for (std::uint64_t k = 0; k < kK8; ++k) {
            hw.bytes[pi][(r * kK8) + k] = B(static_cast<std::uint8_t>(129U + (2U * k)));
          }
        }
      } else if (hw.roles[pi] == PartRole::kBlockScales) {
        const std::uint16_t one_bf16 = 0x3F80U;
        for (std::size_t off = 0; off < hw.bytes[pi].size(); off += 2) {
          std::memcpy(hw.bytes[pi].data() + off, &one_bf16, 2);
        }
      } else if (hw.roles[pi] == PartRole::kBiases) {
        std::memset(hw.bytes[pi].data(), 0, hw.bytes[pi].size());
      }
    }
    const auto dw = Upload(std::move(hw));
    const auto op = decode::OperandOf(dw->weight());
    ASSERT_TRUE(op.has_value());
    const std::vector<decode::Operand> ops{*op};
    const Buffer d_ops(ops);

    const std::vector<float> x_ones(kTokens8 * kK8, 1.0F);
    const Buffer d_x(x_ones);
    const std::vector<std::int32_t> offsets{0, static_cast<std::int32_t>(kTokens8)};
    std::vector<std::int32_t> pair_rows(kTokens8);
    std::iota(pair_rows.begin(), pair_rows.end(), 0);
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer d_y(kTokens8 * kN8 * sizeof(float));

    decode::GroupedProduct gp{};
    gp.format = dw->weight().format;
    gp.experts = d_ops.as<decode::Operand>();
    gp.experts_count = 1;
    gp.first = 0;
    gp.outputs = kN8;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pairs = kTokens8;
    gp.x = d_x.as<float>();
    gp.x_rows = kTokens8;
    gp.x_stride = kK8;
    gp.y = d_y.as<float>();
    gp.y_rows = kTokens8;
    gp.y_stride = kN8;
    gp.rows_hint = kTokens8;
    gp.tile_form = 2U;
    ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got = d_y.Get<float>();
    const float want = static_cast<float>(expected_row_sum);  // 12288.0f (exact in FP32)
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_EQ(got[i], want) << "8-bit odd-LSB exactness failed at i=" << i;
    }
  }
}

TEST_F(DecodeGpuTest, AffineGroupedVector4568BitMatchesReference) {
  struct Case {
    std::uint8_t bits;
    std::uint16_t group;
    std::uint8_t scale_elem;  // 2=BF16 (256-kernel), 1=FP16 (AffineGroupedVectorKernel fallback)
    std::uint64_t k;
    std::uint64_t n;
    std::uint32_t experts;
    std::uint64_t tokens;
  };
  const std::array<Case, 12> cases{{
      // 4-bit baseline C1 + C4
      {4, 64, 2, 512, 131, 2, 1},
      {4, 32, 2, 2048, 67, 2, 4},
      // 5-bit Qwen4-35B-A3B down_proj shape (K=512, group=64, sub16=true), C1 & C4
      {5, 64, 2, 512, 131, 3, 1},
      {5, 64, 2, 512, 131, 2, 4},
      // 5-bit odd-64 K (row_bytes = 120 -> 8 mod 16) + group=32 + long K (sub16=false)
      {5, 32, 2, 192, 67, 2, 4},
      {5, 64, 2, 2112, 69, 2, 4},
      // 6-bit group=64 & group=32, C1 & C4
      {6, 64, 2, 512, 131, 2, 1},
      {6, 32, 2, 2048, 67, 2, 4},
      // 8-bit group=64 & group=32, C1 & C4
      {8, 64, 2, 512, 131, 2, 1},
      {8, 32, 2, 2048, 67, 2, 4},
      // Non-BF16 (FP16 scale) and group=128 -> exercises AffineGroupedVectorKernel fallback
      {5, 64, 1, 192, 67, 2, 4},
      {8, 128, 2, 256, 67, 2, 4},
  }};

  constexpr double kTol = 2e-5;
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("bits={} g={} se={} K={} N={} E={} T={}", c.bits, c.group,
                             c.scale_elem, c.k, c.n, c.experts, c.tokens));
    std::vector<std::unique_ptr<DeviceWeight>> ew;
    std::vector<std::unique_ptr<DeviceWeight>> ew2;
    std::vector<decode::Operand> ops;
    std::vector<decode::Operand> ops2;
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      ew.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false,
                                     c.scale_elem, 128, 128, false, c.group, c.bits)));
      ew2.push_back(Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false,
                                      c.scale_elem, 128, 128, false, c.group, c.bits)));
      auto op1 = decode::OperandOf(ew.back()->weight());
      auto op2 = decode::OperandOf(ew2.back()->weight());
      ASSERT_TRUE(op1.has_value() && op2.has_value());
      ops.push_back(*op1);
      ops2.push_back(*op2);
    }
    const Buffer d_ops(ops);
    const Buffer d_ops2(ops2);
    const Inputs gx = MakeInputs(c.tokens, c.k, rng_);

    // Assign tokens across experts: for C4 with 2 experts -> 2 pairs/expert (multi-slot path);
    // for C1 -> 1 pair on expert 0, 0 pairs on other experts (single-slot path).
    std::vector<std::int32_t> offsets(c.experts + 1, 0);
    std::vector<std::int32_t> pair_rows;
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      offsets[e] = static_cast<std::int32_t>(pair_rows.size());
      for (std::uint64_t t = e; t < c.tokens; t += c.experts) {
        pair_rows.push_back(static_cast<std::int32_t>(t));
      }
    }
    offsets[c.experts] = static_cast<std::int32_t>(pair_rows.size());
    const std::uint64_t pairs = pair_rows.size();
    const Buffer d_offsets(offsets);
    const Buffer d_rows(pair_rows);
    const Buffer gy_plain(pairs * c.n * sizeof(float));
    const Buffer gy_glu(pairs * c.n * sizeof(float));

    decode::GroupedProduct gp{};
    gp.format = ew[0]->weight().format;
    gp.experts = d_ops.as<decode::Operand>();
    gp.experts_count = c.experts;
    gp.first = 0;
    gp.outputs = c.n;
    gp.offsets = d_offsets.as<std::int32_t>();
    gp.pair_rows = d_rows.as<std::int32_t>();
    gp.pairs = pairs;
    gp.x = gx.device->as<float>();
    gp.x_rows = c.tokens;
    gp.x_stride = gx.stride;
    gp.y = gy_plain.as<float>();
    gp.y_rows = pairs;
    gp.y_stride = c.n;
    gp.rows_hint = c.tokens;
    gp.by_rows = true;
    const auto ran_plain = decode::RunGrouped(gp, nullptr);
    ASSERT_TRUE(ran_plain.has_value()) << ran_plain.error();

    auto ggp = gp;
    ggp.y = gy_glu.as<float>();
    ggp.up_experts = d_ops2.as<decode::Operand>();
    ggp.up_format = ew2[0]->weight().format;
    ggp.glu = static_cast<std::uint8_t>(ir::GluKind::kSwiGlu);
    const auto ran_glu = decode::RunGroupedGlu(ggp, nullptr);
    ASSERT_TRUE(ran_glu.has_value()) << ran_glu.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_plain = gy_plain.Get<float>();
    const auto got_glu = gy_glu.Get<float>();
    for (std::uint32_t e = 0; e < c.experts; ++e) {
      const DeviceWeight& w = *ew[e];
      const DeviceWeight& w2 = *ew2[e];
      for (std::int32_t p = offsets[e]; p < offsets[e + 1]; ++p) {
        const std::uint64_t t = static_cast<std::uint64_t>(pair_rows[static_cast<std::size_t>(p)]);
        const float* x_row = gx.row(t);
        for (std::uint64_t j = 0; j < c.n; ++j) {
          const Dot dg = DotOf(w.row(0, j), x_row, c.k);
          const double got = got_plain[(static_cast<std::size_t>(p) * c.n) + j];
          ASSERT_LE(std::abs(got - dg.sum), Bound(dg, kTol))
              << "plain e=" << e << " p=" << p << " j=" << j;
          const Dot du = DotOf(w2.row(0, j), x_row, c.k);
          const double want_glu = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
          const double got_g = got_glu[(static_cast<std::size_t>(p) * c.n) + j];
          const double glu_bound = (Bound(dg, kTol) * (std::abs(du.sum) + 1.0)) +
                                   (Bound(du, kTol) * (std::abs(dg.sum) + 1.0)) +
                                   (1e-4 * std::abs(want_glu) + 1e-5);
          ASSERT_LE(std::abs(got_g - want_glu), glu_bound)
              << "glu e=" << e << " p=" << p << " j=" << j;
        }
      }
    }
  }

  // Dedicated 8-bit odd-LSB exactness guard for AffineGroupedVector256Kernel (C1 and C4).
  for (const std::uint64_t tokens : {std::uint64_t{1}, std::uint64_t{4}}) {
    for (const std::uint16_t grp : {std::uint16_t{64}, std::uint16_t{32}}) {
      SCOPED_TRACE(std::format("8bit-exact T={} g={}", tokens, grp));
      constexpr std::uint64_t kK8 = 64;
      constexpr std::uint64_t kN8 = 67;
      HostWeight hw =
          MakeWeight(DecoderId::kAffineSplit, kK8, kN8, 1, rng_, false, 2, 128, 128, false, grp, 8);
      std::uint64_t expected_row_sum = 0;
      for (std::uint64_t k = 0; k < kK8; ++k) expected_row_sum += 129ULL + (2ULL * k);
      for (std::size_t pi = 0; pi < hw.roles.size(); ++pi) {
        if (hw.roles[pi] == PartRole::kCodes) {
          for (std::uint64_t r = 0; r < kN8; ++r) {
            for (std::uint64_t k = 0; k < kK8; ++k) {
              hw.bytes[pi][(r * kK8) + k] = B(static_cast<std::uint8_t>(129U + (2U * k)));
            }
          }
        } else if (hw.roles[pi] == PartRole::kBlockScales) {
          const std::uint16_t one_bf16 = 0x3F80U;
          for (std::size_t off = 0; off < hw.bytes[pi].size(); off += 2) {
            std::memcpy(hw.bytes[pi].data() + off, &one_bf16, 2);
          }
        } else if (hw.roles[pi] == PartRole::kBiases) {
          std::memset(hw.bytes[pi].data(), 0, hw.bytes[pi].size());
        }
      }
      const auto dw = Upload(std::move(hw));
      const auto op = decode::OperandOf(dw->weight());
      ASSERT_TRUE(op.has_value());
      const std::vector<decode::Operand> ops{*op};
      const Buffer d_ops(ops);
      const std::vector<float> x_ones(tokens * kK8, 1.0F);
      const Buffer d_x(x_ones);
      const std::vector<std::int32_t> offsets{0, static_cast<std::int32_t>(tokens)};
      std::vector<std::int32_t> pair_rows(tokens);
      std::iota(pair_rows.begin(), pair_rows.end(), 0);
      const Buffer d_offsets(offsets);
      const Buffer d_rows(pair_rows);
      const Buffer d_y(tokens * kN8 * sizeof(float));

      decode::GroupedProduct gp{};
      gp.format = dw->weight().format;
      gp.experts = d_ops.as<decode::Operand>();
      gp.experts_count = 1;
      gp.first = 0;
      gp.outputs = kN8;
      gp.offsets = d_offsets.as<std::int32_t>();
      gp.pair_rows = d_rows.as<std::int32_t>();
      gp.pairs = tokens;
      gp.x = d_x.as<float>();
      gp.x_rows = tokens;
      gp.x_stride = kK8;
      gp.y = d_y.as<float>();
      gp.y_rows = tokens;
      gp.y_stride = kN8;
      gp.rows_hint = tokens;
      gp.by_rows = true;
      ASSERT_TRUE(decode::RunGrouped(gp, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto got = d_y.Get<float>();
      const float want = static_cast<float>(expected_row_sum);  // 12288.0f
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_EQ(got[i], want) << "8-bit odd-LSB exactness failed at i=" << i;
      }
    }
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetM14568BitMatchesReference) {
  struct Case {
    std::uint8_t bits;
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
    bool residual;
  };
  const std::array<Case, 10> cases{{
      // 4-bit baseline
      {4, 64, 2112, 131, false},
      {4, 32, 512, 67, true},
      // 5-bit: odd-64 K (row_bytes = 8 mod 16), full_iters + tail K=2112, group=32 & 64
      {5, 64, 192, 131, false},
      {5, 32, 2112, 67, true},
      // 6-bit: short K + long K (full_iters + tail), group=32 & 64
      {6, 64, 512, 131, false},
      {6, 32, 2112, 67, true},
      // 8-bit: short K + long K (full_iters + tail), group=32 & 64
      {8, 64, 512, 131, false},
      {8, 32, 2112, 67, true},
      {8, 64, 2048, 129, true},
      {5, 64, 2048, 129, false},
  }};

  constexpr double kTol = 2e-5;
  for (const auto& c : cases) {
    SCOPED_TRACE(
        std::format("bits={} g={} K={} N={} res={}", c.bits, c.group, c.k, c.n, c.residual));
    const auto w = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128, 128,
                                     false, c.group, c.bits));
    const auto w2 = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128,
                                      128, false, c.group, c.bits));
    const Inputs x = MakeInputs(1, c.k, rng_);
    const Inputs res = MakeInputs(1, c.n, rng_);
    const Buffer y_plain(c.n * sizeof(float));
    const Buffer y_glu(c.n * sizeof(float));
    const Buffer y_multi0(c.n * sizeof(float));
    const Buffer y_multi1(c.n * sizeof(float));

    decode::Product p{};
    p.weight = w->weight();
    p.outputs = c.n;
    p.rows = 1;
    p.x = x.device->as<float>();
    p.x_stride = x.stride;
    p.c = c.residual ? res.device->as<float>() : nullptr;
    p.c_stride = c.residual ? res.stride : 0;
    p.y = y_plain.as<float>();
    p.y_stride = c.n;
    p.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_plain = decode::RunVector(p, nullptr);
    ASSERT_TRUE(ran_plain.has_value()) << ran_plain.error();

    decode::GluProduct gp{};
    gp.gate = w->weight();
    gp.up = w2->weight();
    gp.outputs = c.n;
    gp.rows = 1;
    gp.x = x.device->as<float>();
    gp.x_stride = x.stride;
    gp.y = y_glu.as<float>();
    gp.y_stride = c.n;
    gp.glu.kind = ir::GluKind::kSwiGlu;
    gp.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_glu = decode::RunVectorGlu(gp, nullptr);
    ASSERT_TRUE(ran_glu.has_value()) << ran_glu.error();

    decode::MultiProduct mp{};
    mp.rows = 1;
    mp.x = x.device->as<float>();
    mp.x_stride = x.stride;
    mp.weights[0] = w->weight();
    mp.outputs[0] = c.n;
    mp.y[0] = y_multi0.as<float>();
    mp.y_stride[0] = c.n;
    mp.weights[1] = w2->weight();
    mp.outputs[1] = c.n;
    mp.y[1] = y_multi1.as<float>();
    mp.y_stride[1] = c.n;
    mp.num_projs = 2;
    const auto ran_multi = decode::RunVectorMulti(mp, nullptr);
    ASSERT_TRUE(ran_multi.has_value()) << ran_multi.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_plain = y_plain.Get<float>();
    const auto got_glu = y_glu.Get<float>();
    const auto got_m0 = y_multi0.Get<float>();
    const auto got_m1 = y_multi1.Get<float>();
    const float* x_row = x.row(0);
    const float* res_row = res.row(0);
    for (std::uint64_t j = 0; j < c.n; ++j) {
      const Dot dg = DotOf(w->row(0, j), x_row, c.k);
      const double want_plain = dg.sum + (c.residual ? static_cast<double>(res_row[j]) : 0.0);
      ASSERT_LE(std::abs(static_cast<double>(got_plain[j]) - want_plain),
                Bound(dg, kTol) + (c.residual ? 1e-5 : 0.0))
          << "plain j=" << j;
      ASSERT_LE(std::abs(static_cast<double>(got_m0[j]) - dg.sum), Bound(dg, kTol))
          << "multi0 j=" << j;

      const Dot du = DotOf(w2->row(0, j), x_row, c.k);
      ASSERT_LE(std::abs(static_cast<double>(got_m1[j]) - du.sum), Bound(du, kTol))
          << "multi1 j=" << j;
      const double want_glu = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
      const double glu_bound = (Bound(dg, kTol) * (std::abs(du.sum) + 1.0)) +
                               (Bound(du, kTol) * (std::abs(dg.sum) + 1.0)) +
                               (1e-4 * std::abs(want_glu) + 1e-5);
      ASSERT_LE(std::abs(static_cast<double>(got_glu[j]) - want_glu), glu_bound) << "glu j=" << j;
    }
  }

  // Dedicated 8-bit odd-LSB exactness guard for M=1 (group=64 and group=32).
  for (const std::uint16_t grp : {std::uint16_t{64}, std::uint16_t{32}}) {
    SCOPED_TRACE(std::format("M1-8bit-exact g={}", grp));
    constexpr std::uint64_t kK8 = 64;
    constexpr std::uint64_t kN8 = 67;
    HostWeight hw =
        MakeWeight(DecoderId::kAffineSplit, kK8, kN8, 1, rng_, false, 2, 128, 128, false, grp, 8);
    std::uint64_t expected_row_sum = 0;
    for (std::uint64_t k = 0; k < kK8; ++k) expected_row_sum += 129ULL + (2ULL * k);
    for (std::size_t pi = 0; pi < hw.roles.size(); ++pi) {
      if (hw.roles[pi] == PartRole::kCodes) {
        for (std::uint64_t r = 0; r < kN8; ++r) {
          for (std::uint64_t k = 0; k < kK8; ++k) {
            hw.bytes[pi][(r * kK8) + k] = B(static_cast<std::uint8_t>(129U + (2U * k)));
          }
        }
      } else if (hw.roles[pi] == PartRole::kBlockScales) {
        const std::uint16_t one_bf16 = 0x3F80U;
        for (std::size_t off = 0; off < hw.bytes[pi].size(); off += 2) {
          std::memcpy(hw.bytes[pi].data() + off, &one_bf16, 2);
        }
      } else if (hw.roles[pi] == PartRole::kBiases) {
        std::memset(hw.bytes[pi].data(), 0, hw.bytes[pi].size());
      }
    }
    const auto dw = Upload(std::move(hw));
    const std::vector<float> x_ones(kK8, 1.0F);
    const Buffer d_x(x_ones);
    const Buffer d_y(kN8 * sizeof(float));

    decode::Product p{};
    p.weight = dw->weight();
    p.outputs = kN8;
    p.rows = 1;
    p.x = d_x.as<float>();
    p.x_stride = kK8;
    p.y = d_y.as<float>();
    p.y_stride = kN8;
    p.vector_path = decode::VectorPath::kAutoRows;
    ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got = d_y.Get<float>();
    const float want = static_cast<float>(expected_row_sum);  // 12288.0f
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_EQ(got[i], want) << "M1 8-bit odd-LSB exactness failed at i=" << i;
    }
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetM1Bit8StreamAndSplitKMatchesReference) {
  struct Case {
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
    bool residual;
    bool inplace_residual;
  };
  const std::array<Case, 12> cases{{
      // Short-K sub-warp 16 (hc_*_up shape + group=32)
      {64, 256, 512, false, false},
      {32, 256, 131, true, false},
      // K=512 full-warp 32 (shexp_down shape + group=32)
      {64, 512, 2048, false, false},
      {32, 512, 257, true, true},
      // Tiny-N Split-K (shexp_gate_inp N=1, hc_*_inject N=4, ssm_alpha/beta N=32)
      {64, 2048, 1, false, false},
      {64, 8192, 4, true, false},
      {32, 2048, 32, true, true},
      // Medium-N Split-K (hc_*_down N=256, K=8192 + tail K=2112)
      {64, 8192, 256, false, false},
      {32, 2112, 256, true, false},
      // Standard K=2048/4096 streaming warp (shexp gate+up N=512, attn N=4096)
      {64, 2048, 512, false, false},
      {64, 2048, 4096, true, true},
      {32, 4096, 512, false, false},
  }};

  constexpr double kTol = 2e-5;
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("bit8 g={} K={} N={} res={} inplace={}", c.group, c.k, c.n, c.residual,
                             c.inplace_residual));
    const auto w = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128, 128,
                                     false, c.group, 8));
    const auto w2 = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128,
                                      128, false, c.group, 8));
    const Inputs x = MakeInputs(1, c.k, rng_);
    const Inputs res = MakeInputs(1, c.n, rng_);
    const Buffer y_plain(c.n * sizeof(float));
    const Buffer y_glu(c.n * sizeof(float));
    const Buffer y_multi0(c.n * sizeof(float));
    const Buffer y_multi1(c.n * sizeof(float));

    if (c.residual && c.inplace_residual) {
      ASSERT_EQ(cudaMemcpy(y_plain.as<float>(), res.device->as<float>(), c.n * sizeof(float),
                           cudaMemcpyDeviceToDevice),
                cudaSuccess);
    }

    decode::Product p{};
    p.weight = w->weight();
    p.outputs = c.n;
    p.rows = 1;
    p.x = x.device->as<float>();
    p.x_stride = x.stride;
    p.c =
        c.residual ? (c.inplace_residual ? y_plain.as<float>() : res.device->as<float>()) : nullptr;
    p.c_stride = c.residual ? (c.inplace_residual ? c.n : res.stride) : 0;
    p.y = y_plain.as<float>();
    p.y_stride = c.n;
    p.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_plain = decode::RunVector(p, nullptr);
    ASSERT_TRUE(ran_plain.has_value()) << ran_plain.error();

    decode::GluProduct gp{};
    gp.gate = w->weight();
    gp.up = w2->weight();
    gp.outputs = c.n;
    gp.rows = 1;
    gp.x = x.device->as<float>();
    gp.x_stride = x.stride;
    gp.y = y_glu.as<float>();
    gp.y_stride = c.n;
    gp.glu.kind = ir::GluKind::kSwiGlu;
    gp.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_glu = decode::RunVectorGlu(gp, nullptr);
    ASSERT_TRUE(ran_glu.has_value()) << ran_glu.error();

    decode::MultiProduct mp{};
    mp.rows = 1;
    mp.x = x.device->as<float>();
    mp.x_stride = x.stride;
    mp.weights[0] = w->weight();
    mp.outputs[0] = c.n;
    mp.y[0] = y_multi0.as<float>();
    mp.y_stride[0] = c.n;
    mp.weights[1] = w2->weight();
    mp.outputs[1] = c.n;
    mp.y[1] = y_multi1.as<float>();
    mp.y_stride[1] = c.n;
    mp.num_projs = 2;
    const auto ran_multi = decode::RunVectorMulti(mp, nullptr);
    ASSERT_TRUE(ran_multi.has_value()) << ran_multi.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_plain = y_plain.Get<float>();
    const auto got_glu = y_glu.Get<float>();
    const auto got_m0 = y_multi0.Get<float>();
    const auto got_m1 = y_multi1.Get<float>();
    const float* x_row = x.row(0);
    const float* res_row = res.row(0);
    for (std::uint64_t j = 0; j < c.n; ++j) {
      const Dot dg = DotOf(w->row(0, j), x_row, c.k);
      const double want_plain = dg.sum + (c.residual ? static_cast<double>(res_row[j]) : 0.0);
      ASSERT_LE(std::abs(static_cast<double>(got_plain[j]) - want_plain),
                Bound(dg, kTol) + (c.residual ? 1e-5 : 0.0))
          << "plain j=" << j;
      ASSERT_LE(std::abs(static_cast<double>(got_m0[j]) - dg.sum), Bound(dg, kTol))
          << "multi0 j=" << j;

      const Dot du = DotOf(w2->row(0, j), x_row, c.k);
      ASSERT_LE(std::abs(static_cast<double>(got_m1[j]) - du.sum), Bound(du, kTol))
          << "multi1 j=" << j;
      const double want_glu = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
      const double glu_bound = (Bound(dg, kTol) * (std::abs(du.sum) + 1.0)) +
                               (Bound(du, kTol) * (std::abs(dg.sum) + 1.0)) +
                               (1e-4 * std::abs(want_glu) + 1e-5);
      ASSERT_LE(std::abs(static_cast<double>(got_glu[j]) - want_glu), glu_bound) << "glu j=" << j;
    }
  }

  // Dedicated 8-bit odd-LSB exactness guard across sub-warp (K=256), warp (K=512), and Split-K.
  struct ExactCase {
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
  };
  for (const ExactCase ec : {ExactCase{64, 256, 67}, ExactCase{32, 256, 67}, ExactCase{64, 512, 67},
                             ExactCase{64, 2048, 4}, ExactCase{32, 2048, 256}}) {
    SCOPED_TRACE(std::format("bit8-exact g={} K={} N={}", ec.group, ec.k, ec.n));
    HostWeight hw = MakeWeight(DecoderId::kAffineSplit, ec.k, ec.n, 1, rng_, false, 2, 128, 128,
                               false, ec.group, 8);
    std::uint64_t expected_row_sum = 0;
    for (std::uint64_t k = 0; k < ec.k; ++k) expected_row_sum += 129ULL + (2ULL * (k & 63ULL));
    for (std::size_t pi = 0; pi < hw.roles.size(); ++pi) {
      if (hw.roles[pi] == PartRole::kCodes) {
        for (std::uint64_t r = 0; r < ec.n; ++r) {
          for (std::uint64_t k = 0; k < ec.k; ++k) {
            hw.bytes[pi][(r * ec.k) + k] = B(static_cast<std::uint8_t>(129U + (2U * (k & 63U))));
          }
        }
      } else if (hw.roles[pi] == PartRole::kBlockScales) {
        const std::uint16_t one_bf16 = 0x3F80U;
        for (std::size_t off = 0; off < hw.bytes[pi].size(); off += 2) {
          std::memcpy(hw.bytes[pi].data() + off, &one_bf16, 2);
        }
      } else if (hw.roles[pi] == PartRole::kBiases) {
        std::memset(hw.bytes[pi].data(), 0, hw.bytes[pi].size());
      }
    }
    const auto dw = Upload(std::move(hw));
    const std::vector<float> x_ones(ec.k, 1.0F);
    const Buffer d_x(x_ones);
    const Buffer d_y(ec.n * sizeof(float));

    decode::Product p{};
    p.weight = dw->weight();
    p.outputs = ec.n;
    p.rows = 1;
    p.x = d_x.as<float>();
    p.x_stride = ec.k;
    p.y = d_y.as<float>();
    p.y_stride = ec.n;
    p.vector_path = decode::VectorPath::kAutoRows;
    ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got = d_y.Get<float>();
    const float want = static_cast<float>(expected_row_sum);
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_EQ(got[i], want) << "M1 8-bit stream/splitk odd-LSB exactness failed at i=" << i;
    }
  }
}

TEST_F(DecodeGpuTest, AffineBf16OffsetMnBit8StreamAndSplitKMatchesReference) {
  struct Case {
    std::uint32_t rows;
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
    bool residual;
    bool inplace_residual;
  };
  const std::array<Case, 16> cases{{
      // Short-K sub-warp 16 (K=256)
      {2, 64, 256, 512, false, false},
      {3, 32, 256, 131, true, false},
      {4, 64, 256, 1024, true, true},
      {6, 32, 256, 67, false, false},
      {8, 64, 256, 257, true, true},
      // K=512 full-warp 32
      {2, 64, 512, 2048, false, false},
      {4, 32, 512, 257, true, true},
      {8, 64, 512, 512, true, false},
      // Tiny-N Warp-K-Reduce (8 warps and 4 warps)
      {2, 64, 2048, 1, false, false},
      {3, 64, 8192, 4, true, false},
      {4, 32, 2048, 32, true, true},
      {6, 64, 2048, 131, false, false},
      // Medium-N Warp-K-Reduce + odd-64 K tail (K=2112)
      {4, 32, 2112, 256, true, false},
      {8, 64, 2112, 257, true, true},
      // Large-N streaming warp (kOuts=2 for M<=4, kOuts=1 for M=6,8)
      {4, 64, 2048, 4096, true, true},
      {6, 32, 2048, 2048, false, false},
  }};

  constexpr double kTol = 2e-5;
  for (const auto& c : cases) {
    SCOPED_TRACE(std::format("bit8-Mn M={} g={} K={} N={} res={} inplace={}", c.rows, c.group, c.k,
                             c.n, c.residual, c.inplace_residual));
    const auto w = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128, 128,
                                     false, c.group, 8));
    const auto w2 = Upload(MakeWeight(DecoderId::kAffineSplit, c.k, c.n, 1, rng_, false, 2, 128,
                                      128, false, c.group, 8));
    const Inputs x = MakeInputs(c.rows, c.k, rng_);
    const Inputs res = MakeInputs(c.rows, c.n, rng_);
    const std::uint64_t y_stride = c.n + 3U;  // non-trivial stride to test row indexing
    const Buffer y_plain(c.rows * y_stride * sizeof(float));
    const Buffer y_glu(c.rows * y_stride * sizeof(float));
    const Buffer y_multi0(c.rows * y_stride * sizeof(float));
    const Buffer y_multi1(c.rows * y_stride * sizeof(float));

    if (c.residual && c.inplace_residual) {
      std::vector<float> init(c.rows * y_stride, 0.0F);
      for (std::uint32_t m = 0; m < c.rows; ++m) {
        std::memcpy(init.data() + (m * y_stride), res.row(m), c.n * sizeof(float));
      }
      ASSERT_EQ(cudaMemcpy(y_plain.as<float>(), init.data(), init.size() * sizeof(float),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
    }

    decode::Product p{};
    p.weight = w->weight();
    p.outputs = c.n;
    p.rows = c.rows;
    p.x = x.device->as<float>();
    p.x_stride = x.stride;
    p.c =
        c.residual ? (c.inplace_residual ? y_plain.as<float>() : res.device->as<float>()) : nullptr;
    p.c_stride = c.residual ? (c.inplace_residual ? y_stride : res.stride) : 0;
    p.y = y_plain.as<float>();
    p.y_stride = y_stride;
    p.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_plain = decode::RunVector(p, nullptr);
    ASSERT_TRUE(ran_plain.has_value()) << ran_plain.error();

    decode::GluProduct gp{};
    gp.gate = w->weight();
    gp.up = w2->weight();
    gp.outputs = c.n;
    gp.rows = c.rows;
    gp.x = x.device->as<float>();
    gp.x_stride = x.stride;
    gp.y = y_glu.as<float>();
    gp.y_stride = y_stride;
    gp.glu.kind = ir::GluKind::kSwiGlu;
    gp.vector_path = decode::VectorPath::kAutoRows;
    const auto ran_glu = decode::RunVectorGlu(gp, nullptr);
    ASSERT_TRUE(ran_glu.has_value()) << ran_glu.error();

    decode::MultiProduct mp{};
    mp.rows = c.rows;
    mp.x = x.device->as<float>();
    mp.x_stride = x.stride;
    mp.weights[0] = w->weight();
    mp.outputs[0] = c.n;
    mp.y[0] = y_multi0.as<float>();
    mp.y_stride[0] = y_stride;
    mp.weights[1] = w2->weight();
    mp.outputs[1] = c.n;
    mp.y[1] = y_multi1.as<float>();
    mp.y_stride[1] = y_stride;
    mp.num_projs = 2;
    const auto ran_multi = decode::RunVectorMulti(mp, nullptr);
    ASSERT_TRUE(ran_multi.has_value()) << ran_multi.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_plain = y_plain.Get<float>();
    const auto got_glu = y_glu.Get<float>();
    const auto got_m0 = y_multi0.Get<float>();
    const auto got_m1 = y_multi1.Get<float>();
    for (std::uint32_t m = 0; m < c.rows; ++m) {
      const float* x_row = x.row(m);
      const float* res_row = res.row(m);
      const std::uint64_t row_off = m * y_stride;
      for (std::uint64_t j = 0; j < c.n; ++j) {
        const Dot dg = DotOf(w->row(0, j), x_row, c.k);
        const double want_plain = dg.sum + (c.residual ? static_cast<double>(res_row[j]) : 0.0);
        ASSERT_LE(std::abs(static_cast<double>(got_plain[row_off + j]) - want_plain),
                  Bound(dg, kTol) + (c.residual ? 1e-5 : 0.0))
            << "plain m=" << m << " j=" << j;
        ASSERT_LE(std::abs(static_cast<double>(got_m0[row_off + j]) - dg.sum), Bound(dg, kTol))
            << "multi0 m=" << m << " j=" << j;

        const Dot du = DotOf(w2->row(0, j), x_row, c.k);
        ASSERT_LE(std::abs(static_cast<double>(got_m1[row_off + j]) - du.sum), Bound(du, kTol))
            << "multi1 m=" << m << " j=" << j;
        const double want_glu = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
        const double glu_bound = (Bound(dg, kTol) * (std::abs(du.sum) + 1.0)) +
                                 (Bound(du, kTol) * (std::abs(dg.sum) + 1.0)) +
                                 (1e-4 * std::abs(want_glu) + 1e-5);
        ASSERT_LE(std::abs(static_cast<double>(got_glu[row_off + j]) - want_glu), glu_bound)
            << "glu m=" << m << " j=" << j;
      }
    }
  }

  // Dedicated 8-bit odd-LSB (129..255) exactness guard across M=2,3,4,6,8.
  struct ExactCase {
    std::uint32_t rows;
    std::uint16_t group;
    std::uint64_t k;
    std::uint64_t n;
  };
  for (const ExactCase ec :
       {ExactCase{2, 64, 256, 67}, ExactCase{3, 32, 512, 67}, ExactCase{4, 64, 2048, 4},
        ExactCase{6, 32, 2112, 256}, ExactCase{8, 64, 2048, 513}}) {
    SCOPED_TRACE(std::format("bit8-Mn-exact M={} g={} K={} N={}", ec.rows, ec.group, ec.k, ec.n));
    HostWeight hw = MakeWeight(DecoderId::kAffineSplit, ec.k, ec.n, 1, rng_, false, 2, 128, 128,
                               false, ec.group, 8);
    std::uint64_t expected_row_sum = 0;
    for (std::uint64_t k = 0; k < ec.k; ++k) expected_row_sum += 129ULL + (2ULL * (k & 63ULL));
    for (std::size_t pi = 0; pi < hw.roles.size(); ++pi) {
      if (hw.roles[pi] == PartRole::kCodes) {
        for (std::uint64_t r = 0; r < ec.n; ++r) {
          for (std::uint64_t k = 0; k < ec.k; ++k) {
            hw.bytes[pi][(r * ec.k) + k] = B(static_cast<std::uint8_t>(129U + (2U * (k & 63U))));
          }
        }
      } else if (hw.roles[pi] == PartRole::kBlockScales) {
        const std::uint16_t one_bf16 = 0x3F80U;
        for (std::size_t off = 0; off < hw.bytes[pi].size(); off += 2) {
          std::memcpy(hw.bytes[pi].data() + off, &one_bf16, 2);
        }
      } else if (hw.roles[pi] == PartRole::kBiases) {
        std::memset(hw.bytes[pi].data(), 0, hw.bytes[pi].size());
      }
    }
    const auto dw = Upload(std::move(hw));
    std::vector<float> x_host(ec.rows * ec.k, 0.0F);
    for (std::uint32_t m = 0; m < ec.rows; ++m) {
      const float mult = static_cast<float>(m + 1U);
      std::fill(x_host.begin() + static_cast<std::ptrdiff_t>(m * ec.k),
                x_host.begin() + static_cast<std::ptrdiff_t>((m + 1U) * ec.k), mult);
    }
    const Buffer d_x(x_host);
    const Buffer d_y(ec.rows * ec.n * sizeof(float));

    decode::Product p{};
    p.weight = dw->weight();
    p.outputs = ec.n;
    p.rows = ec.rows;
    p.x = d_x.as<float>();
    p.x_stride = ec.k;
    p.y = d_y.as<float>();
    p.y_stride = ec.n;
    p.vector_path = decode::VectorPath::kAutoRows;
    ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got = d_y.Get<float>();
    for (std::uint32_t m = 0; m < ec.rows; ++m) {
      const float want = static_cast<float>(expected_row_sum * (m + 1ULL));
      for (std::uint64_t j = 0; j < ec.n; ++j) {
        ASSERT_EQ(got[(m * ec.n) + j], want)
            << "Mn 8-bit stream/splitk odd-LSB exactness failed at m=" << m << " j=" << j;
      }
    }
  }
}

// M3.9.1 Slice 13: FP8 multi-row verify (rows = 1, 2, 3, 4, 5, 8, 9, 16) across
// both Warps=2 (N <= 2048) and Warps=4 (N > 2048), block128 and per-tensor,
// for RunVector (plain + residual add) and RunVectorGlu (SwiGLU).
TEST_F(DecodeGpuTest, Fp8VectorAndGluMultiRowVerifyParity) {
  struct Shape {
    std::uint64_t k;
    std::uint64_t n;
    bool per_tensor;
  };
  constexpr double kTol = 1e-4;
  for (const Shape s : {Shape{1024, 512, false}, Shape{1024, 512, true}, Shape{2048, 2560, false},
                        Shape{2048, 2560, true}}) {
    SCOPED_TRACE(std::format("K={} N={} per_tensor={}", s.k, s.n, s.per_tensor));
    const std::uint32_t br = s.per_tensor ? static_cast<std::uint32_t>(s.n) : 128U;
    const std::uint32_t bc = s.per_tensor ? static_cast<std::uint32_t>(s.k) : 128U;
    const auto wg =
        Upload(MakeWeight(DecoderId::kFp8ScaledSplit, s.k, s.n, 1, rng_, false, 1, br, bc));
    const auto wu =
        Upload(MakeWeight(DecoderId::kFp8ScaledSplit, s.k, s.n, 1, rng_, false, 1, br, bc));

    constexpr std::uint64_t kMaxRows = 16;
    const auto x_all = MakeInputs(kMaxRows, s.k, rng_);
    std::vector<float> c_host(kMaxRows * s.n);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    for (float& v : c_host) v = dist(rng_);
    const Buffer d_c(c_host);

    std::vector<float> ref_vec_r8;
    std::vector<float> ref_glu_r8;
    for (const std::uint64_t rows : {1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 8ULL, 9ULL, 16ULL}) {
      SCOPED_TRACE(std::format("rows={}", rows));
      const Buffer d_y(rows * s.n * sizeof(float));

      decode::Product p{};
      p.weight = wg->weight();
      p.outputs = s.n;
      p.rows = rows;
      p.x = x_all.device->as<float>();
      p.x_stride = x_all.stride;
      p.y = d_y.as<float>();
      p.y_stride = s.n;
      ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_vec = d_y.Get<float>();

      for (std::uint64_t m = 0; m < rows; ++m) {
        const float* x_row = x_all.row(m);
        for (std::uint64_t j = 0; j < s.n; j += 17) {
          const Dot d = DotOf(wg->row(0, j), x_row, s.k);
          ASSERT_LE(std::abs(static_cast<double>(got_vec[(m * s.n) + j]) - d.sum), Bound(d, kTol))
              << "vec m=" << m << " j=" << j;
        }
      }
      if (rows == 8ULL) {
        ref_vec_r8 = got_vec;
      } else if (rows == 16ULL) {
        // rows=8 and rows=16 both take single-pass VectorOutsKernel on all GPUs;
        // first 8 rows must match bit-for-bit.
        for (std::size_t i = 0; i < ref_vec_r8.size(); ++i) {
          ASSERT_EQ(got_vec[i], ref_vec_r8[i]) << "vec r8 vs r16 mismatch at i=" << i;
        }
      }

      // Residual add path (vector_add).
      p.c = d_c.as<float>();
      p.c_stride = s.n;
      ASSERT_TRUE(decode::RunVector(p, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_add = d_y.Get<float>();
      for (std::uint64_t m = 0; m < rows; ++m) {
        for (std::uint64_t j = 0; j < s.n; j += 31) {
          const std::size_t idx = (m * s.n) + j;
          ASSERT_NEAR(got_add[idx], got_vec[idx] + c_host[idx], 1e-5F)
              << "vec_add m=" << m << " j=" << j;
        }
      }

      // Fused SwiGLU path (RunVectorGlu).
      decode::GluProduct gp{};
      gp.gate = wg->weight();
      gp.up = wu->weight();
      gp.outputs = s.n;
      gp.rows = rows;
      gp.x = x_all.device->as<float>();
      gp.x_stride = x_all.stride;
      gp.y = d_y.as<float>();
      gp.y_stride = s.n;
      gp.glu = ir::GluParams{.kind = ir::GluKind::kSwiGlu};
      ASSERT_TRUE(decode::RunVectorGlu(gp, nullptr).has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_glu = d_y.Get<float>();

      for (std::uint64_t m = 0; m < rows; ++m) {
        const float* x_row = x_all.row(m);
        for (std::uint64_t j = 0; j < s.n; j += 19) {
          const Dot dg = DotOf(wg->row(0, j), x_row, s.k);
          const Dot du = DotOf(wu->row(0, j), x_row, s.k);
          const double want = (dg.sum / (1.0 + std::exp(-dg.sum))) * du.sum;
          const double bound = (Bound(dg, kTol) * (std::abs(du.sum) + 1.0)) +
                               (Bound(du, kTol) * (std::abs(dg.sum) + 1.0)) +
                               (1e-4 * std::abs(want) + 1e-5);
          ASSERT_LE(std::abs(static_cast<double>(got_glu[(m * s.n) + j]) - want), bound)
              << "glu m=" << m << " j=" << j;
        }
      }
      if (rows == 8ULL) {
        ref_glu_r8 = got_glu;
      } else if (rows == 16ULL) {
        for (std::size_t i = 0; i < ref_glu_r8.size(); ++i) {
          ASSERT_EQ(got_glu[i], ref_glu_r8[i]) << "glu r8 vs r16 mismatch at i=" << i;
        }
      }
    }
  }
}

TEST(DecodeCapabilitiesTest, Q8VectorPriorityHandsOffRows2To4OnSmallL2Gpus) {
  const auto impls = decode::Implementations();
  const llmp::execution::Capability* q8_vec = nullptr;
  for (const auto& impl : impls) {
    if (impl.name == "llmp.decode.vector.q8_0.ggml_blocks" && impl.capability.has_value()) {
      q8_vec = &*impl.capability;
      break;
    }
  }
  ASSERT_NE(q8_vec, nullptr);
  ASSERT_NE(q8_vec->priority_for, nullptr);

  const std::array<llmp::execution::OperandFormat, 2> ops{{
      {.operand = 0,
       .encoding = format::Encoding::kQ8_0,
       .layout = format::Layout::kGgmlBlocks,
       .ne = {4096, 4096, 1, 1}},
      {.operand = 1,
       .encoding = format::Encoding::kF32,
       .layout = format::Layout::kDense,
       .ne = {4096, 4, 1, 1}},
  }};

  llmp::execution::CapabilityQuery q{};
  q.op = llmp::ir::Primitive(llmp::ir::Op::kMatMul);
  q.operands = ops;
  q.k = 4096;
  q.n = 4096;
  q.arch = 86;
  q.features = llmp::execution::kInt8Mma;

  // Small L2 (< 16 MiB, e.g. 6 MiB on sm_86): C1 stays at priority 16,
  // non-row-invariant rows >= 2 hand off (priority 3) to Q8_1 INT8 dp4a,
  // row-invariant plans keep priority 16.
  q.l2_cache_bytes = 6ULL << 20;
  q.rows = 1;
  EXPECT_EQ(q8_vec->priority_for(q), 16U);
  q.rows = 2;
  EXPECT_EQ(q8_vec->priority_for(q), 3U);
  q.rows = 4;
  EXPECT_EQ(q8_vec->priority_for(q), 3U);
  q.row_invariant = true;
  EXPECT_EQ(q8_vec->priority_for(q), 16U);
  q.row_invariant = false;

  // Large L2 (>= 16 MiB, e.g. 24 MiB on GB10 / 48 MiB on sm_89): rows 1..4 stay at 16.
  q.l2_cache_bytes = 24ULL << 20;
  for (const std::uint64_t r : {1ULL, 2ULL, 4ULL}) {
    q.rows = r;
    EXPECT_EQ(q8_vec->priority_for(q), 16U);
  }
  q.rows = 5;
  EXPECT_EQ(q8_vec->priority_for(q), 3U);

  // Without kInt8Mma feature, priority drops to 3.
  q.features = 0;
  q.rows = 1;
  EXPECT_EQ(q8_vec->priority_for(q), 3U);
}

TEST_F(DecodeGpuTest, Nvfp4SplitOutsAllZeroRowAndCancellationExact) {
  constexpr std::uint64_t kK = 256;
  // Wide enough (320 blocks at Warps=4, Outs=2) to hit Nvfp4SplitOutsSafeKernel.
  constexpr std::uint64_t kNOut = 2560;
  const float kV = 127.0F * std::ldexp(1.0F, 120);

  HostWeight host =
      MakeWeight(DecoderId::kNvfp4Split, kK, kNOut, 1, rng_, /*tensor_scale=*/true, 1);
  const std::uint64_t code_row_bytes = kK / 2U;
  const std::uint64_t scale_row_bytes = kK / 16U;
  for (std::size_t i = 0; i < host.roles.size(); ++i) {
    if (host.roles[i] == PartRole::kCodes) {
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), std::byte{0});
      // Row 1: all -0.0 nibbles (0x88).
      std::fill_n(host.bytes[i].data() + (1U * code_row_bytes), code_row_bytes,
                  static_cast<std::byte>(0x88U));
      // Row 2: nonzero nibbles (0x22) with zero block scales below.
      std::fill_n(host.bytes[i].data() + (2U * code_row_bytes), code_row_bytes,
                  static_cast<std::byte>(0x22U));
      // Row 4: nonzero overflow-before-cancellation row (w=2.0 at k=0, 16, 17).
      auto set_nib = [&](std::uint64_t row, std::uint64_t k_pos, std::uint8_t nib) {
        const std::uint64_t off = (row * code_row_bytes) + (k_pos / 2U);
        auto cur = static_cast<std::uint8_t>(host.bytes[i][off]);
        if ((k_pos & 1U) == 0U) {
          cur = static_cast<std::uint8_t>((cur & 0xF0U) | (nib & 0x0FU));
        } else {
          cur = static_cast<std::uint8_t>((cur & 0x0FU) | ((nib & 0x0FU) << 4U));
        }
        host.bytes[i][off] = static_cast<std::byte>(cur);
      };
      set_nib(4U, 0U, 0x04U);
      set_nib(4U, 16U, 0x04U);
      set_nib(4U, 17U, 0x04U);
    } else if (host.roles[i] == PartRole::kBlockScales) {
      // Default UE4M3 0x38 == 1.0.
      std::fill(host.bytes[i].begin(), host.bytes[i].end(), static_cast<std::byte>(0x38U));
      // Row 2: all-zero block scales (0x00).
      std::fill_n(host.bytes[i].data() + (2U * scale_row_bytes), scale_row_bytes, std::byte{0});
      // Row 3: UE4M3 NaN scale (0x80) at seg 0 with all-zero codes -> must stay NaN.
      host.bytes[i][3U * scale_row_bytes] = static_cast<std::byte>(0x80U);
    } else if (host.roles[i] == PartRole::kTensorScale) {
      const float ts = 1.0F;
      for (std::size_t off = 0; off + sizeof(float) <= host.bytes[i].size(); off += sizeof(float)) {
        std::memcpy(host.bytes[i].data() + off, &ts, sizeof(float));
      }
    }
  }
  const auto w = Upload(host);

  for (const std::uint64_t rows : {std::uint64_t{2}, std::uint64_t{4}}) {
    SCOPED_TRACE(std::format("rows={}", rows));
    // Case A: Finite x with extreme magnitudes (tests all-zero skip + cancellation F64).
    {
      std::vector<float> x_h(rows * kK, 0.0F);
      for (std::uint64_t r = 0; r < rows; ++r) {
        x_h[(r * kK) + 0U] = -kV;
        x_h[(r * kK) + 16U] = kV;
        x_h[(r * kK) + 17U] = kV;
        x_h[(r * kK) + 32U] = 1.0F;
      }
      const Buffer x_dev(x_h);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kF32},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (std::uint64_t r = 0; r < rows; ++r) {
        EXPECT_EQ(got[(r * kNOut) + 0U], 0.0F) << "r=" << r << " row0";
        EXPECT_EQ(got[(r * kNOut) + 1U], 0.0F) << "r=" << r << " row1(-0)";
        EXPECT_EQ(got[(r * kNOut) + 2U], 0.0F) << "r=" << r << " row2(zero_scale)";
        EXPECT_TRUE(std::isnan(got[(r * kNOut) + 3U])) << "r=" << r << " row3(nan_scale)";
        EXPECT_FLOAT_EQ(got[(r * kNOut) + 4U], 2.0F * kV) << "r=" << r << " row4(cancel)";
      }
    }

    // Case B: Inf and NaN in x -> all-zero rows must still produce NaN.
    {
      std::vector<float> x_h(rows * kK, 1.0F);
      x_h[(0U * kK) + 5U] = std::numeric_limits<float>::infinity();
      x_h[(1U * kK) + 5U] = std::numeric_limits<float>::quiet_NaN();
      const Buffer x_dev(x_h);
      const Buffer y_dev(rows * kNOut * sizeof(float));
      ASSERT_TRUE(decode::RunVector({.weight = w->weight(),
                                     .first = 0,
                                     .outputs = kNOut,
                                     .x = x_dev.as<float>(),
                                     .rows = rows,
                                     .x_stride = kK,
                                     .y = y_dev.as<float>(),
                                     .y_stride = kNOut,
                                     .vector_path = decode::VectorPath::kF32},
                                    nullptr)
                      .has_value());
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got = y_dev.Get<float>();
      for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{1}}) {
        EXPECT_TRUE(std::isnan(got[(r * kNOut) + 0U])) << "r=" << r << " row0";
        EXPECT_TRUE(std::isnan(got[(r * kNOut) + 1U])) << "r=" << r << " row1";
        EXPECT_TRUE(std::isnan(got[(r * kNOut) + 2U])) << "r=" << r << " row2";
      }
    }
  }
}

TEST(DecodeGpu, FractionalQ4G256W4A8AndDequantRowsMatchReference) {
  constexpr std::uint64_t kK = 512;
  constexpr std::uint64_t kRowsOut = 16;
  constexpr std::uint32_t kGroup = 256;
  constexpr std::uint64_t kGroups = kK / kGroup;

  // Deterministic packed 4-bit codes, F16 scales, and non-zero F16 fractional offsets.
  std::vector<std::uint8_t> codes(kRowsOut * (kK / 2U));
  std::vector<std::uint16_t> scales_h(kRowsOut * kGroups);
  std::vector<std::uint16_t> offsets_h(kRowsOut * kGroups);
  std::mt19937 rng(0xB151U);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_real_distribution<float> scale_dist(0.02F, 0.15F);
  std::uniform_real_distribution<float> offset_dist(-9.0F, -4.0F);
  for (auto& b : codes) b = static_cast<std::uint8_t>(byte_dist(rng));
  for (std::size_t i = 0; i < scales_h.size(); ++i) {
    scales_h[i] = ref::F32ToF16(scale_dist(rng));
    offsets_h[i] = ref::F32ToF16(offset_dist(rng));
  }

  auto make_part_bytes = [](const auto& vec) {
    std::vector<std::byte> out(vec.size() * sizeof(vec[0]));
    std::memcpy(out.data(), vec.data(), out.size());
    return out;
  };
  const auto codes_bytes = make_part_bytes(codes);
  const auto scales_bytes = make_part_bytes(scales_h);
  const auto offsets_bytes = make_part_bytes(offsets_h);

  const Buffer codes_dev(codes_bytes);
  const Buffer scales_dev(scales_bytes);
  const Buffer offsets_dev(offsets_bytes);

  std::vector<float> x_h(kK);
  std::uniform_real_distribution<float> x_dist(-1.5F, 1.5F);
  for (float& v : x_h) v = x_dist(rng);
  const Buffer x_dev(x_h);

  auto check_case = [&](bool i8_inputs, std::uint64_t rows, bool check_w4a8_ref) {
    format::TensorFormat f{
        .encoding = Encoding::kAffine,
        .params = {.bits = 4,
                   .group = kGroup,
                   .scale = format::AffineScale::kF16,
                   .zero_point = false,
                   .symmetric = false,
                   .fractional_offset = true,
                   .i8_inputs = i8_inputs},
        .layout = Layout::kSplit,
        .shape = format::ShapeOf(std::array<std::uint64_t, 2>{kK, kRowsOut}).value(),
    };
    const std::array parts{
        decode::DevicePart{PartRole::kCodes, codes_dev.as<void>(), codes_bytes.size()},
        decode::DevicePart{PartRole::kBlockScales, scales_dev.as<void>(), scales_bytes.size()},
        decode::DevicePart{PartRole::kBiases, offsets_dev.as<void>(), offsets_bytes.size()},
    };
    std::vector<float> x_mat(rows * kK);
    for (std::uint64_t r = 0; r < rows; ++r) {
      std::copy(x_h.begin(), x_h.end(), x_mat.begin() + static_cast<std::ptrdiff_t>(r * kK));
    }
    const Buffer x_mat_dev(x_mat);
    const Buffer y_dev(rows * kRowsOut * sizeof(float));
    const decode::Weight weight{.format = f, .parts = parts, .matrix = 0};
    if (rows == 1U) {
      auto ran = decode::RunVector({.weight = weight,
                                    .first = 0,
                                    .outputs = kRowsOut,
                                    .x = x_mat_dev.as<float>(),
                                    .rows = 1U,
                                    .x_stride = kK,
                                    .y = y_dev.as<float>(),
                                    .y_stride = kRowsOut,
                                    .vector_path = decode::VectorPath::kAutoRows},
                                   nullptr);
      ASSERT_TRUE(ran.has_value()) << ran.error();
    } else {
      const auto op = decode::OperandOf(weight);
      ASSERT_TRUE(op.has_value()) << op.error();
      const Buffer out_bf16(kRowsOut * kK * sizeof(std::uint16_t));
      auto dq = decode::LaunchDequantRows({.decoder = DecoderId::kAffineSplit,
                                           .w = *op,
                                           .first = 0,
                                           .rows = static_cast<std::uint32_t>(kRowsOut),
                                           .out = out_bf16.as<void>(),
                                           .f16 = false},
                                          nullptr);
      ASSERT_TRUE(dq.has_value()) << dq.error();
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto got_bf16 = out_bf16.Get<std::uint16_t>();
      for (std::uint64_t r = 0; r < kRowsOut; ++r) {
        for (std::uint64_t col = 0; col < kK; ++col) {
          const std::uint64_t g = col / kGroup;
          const std::uint8_t byte = codes[(r * (kK / 2U)) + (col / 2U)];
          const std::uint32_t q = (col & 1U) != 0U ? (byte >> 4U) : (byte & 15U);
          const float s = ref::F16ToF32(scales_h[(r * kGroups) + g]);
          const float off = ref::F16ToF32(offsets_h[(r * kGroups) + g]);
          const float expected = (static_cast<float>(q) + off) * s;
          const float got = ref::Bf16ToF32(got_bf16[(r * kK) + col]);
          EXPECT_NEAR(got, expected, 2e-2F) << "r=" << r << " col=" << col;
        }
      }
      return;
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = y_dev.Get<float>();

    float amax = 0.0F;
    for (float v : x_h) amax = std::max(amax, std::fabs(v));
    const float sx = ref::F16ToF32(ref::F32ToF16(std::max(amax / 127.0F, std::ldexp(1.0F, -24))));
    for (std::uint64_t r = 0; r < kRowsOut; ++r) {
      float expected = 0.0F;
      for (std::uint64_t g = 0; g < kGroups; ++g) {
        const float sg = ref::F16ToF32(scales_h[(r * kGroups) + g]);
        const float off = ref::F16ToF32(offsets_h[(r * kGroups) + g]);
        std::int32_t dot = 0;
        std::int32_t sum_xq = 0;
        float g_acc = 0.0F;
        for (std::uint64_t j = 0; j < kGroup; ++j) {
          const std::uint64_t col = (g * kGroup) + j;
          const std::uint8_t byte = codes[(r * (kK / 2U)) + (col / 2U)];
          const std::int32_t q =
              static_cast<std::int32_t>((col & 1U) != 0U ? (byte >> 4U) : (byte & 15U));
          if (check_w4a8_ref) {
            const std::int32_t qx =
                std::clamp(static_cast<std::int32_t>(std::rintf(x_h[col] / sx)), -127, 127);
            dot += q * qx;
            sum_xq += qx;
          } else {
            g_acc += (static_cast<float>(q) + off) * sg * x_h[col];
          }
        }
        if (check_w4a8_ref) {
          expected += (sg * sx) * (static_cast<float>(dot) + (off * static_cast<float>(sum_xq)));
        } else {
          expected += g_acc;
        }
      }
      EXPECT_NEAR(got[r], expected, check_w4a8_ref ? 1e-4F : 1e-3F)
          << "i8=" << i8_inputs << " row=" << r;
    }
  };

  check_case(/*i8_inputs=*/true, /*rows=*/1U, /*check_w4a8_ref=*/true);
  check_case(/*i8_inputs=*/false, /*rows=*/1U, /*check_w4a8_ref=*/false);
  check_case(/*i8_inputs=*/false, /*rows=*/64U, /*check_w4a8_ref=*/false);

  // VectorPath::kAuto must stay row-invariant (never dispatch W4A8 at M=1 when M=2 uses F32).
  {
    format::TensorFormat f;
    f.encoding = Encoding::kAffine;
    f.layout = Layout::kSplit;
    f.shape = format::ShapeOf(std::array<std::uint64_t, 2>{kK, kRowsOut}).value();
    f.params.bits = 4;
    f.params.group = kGroup;
    f.params.scale = format::AffineScale::kF16;
    f.params.fractional_offset = true;
    f.params.i8_inputs = true;
    const std::array<decode::DevicePart, 3> parts = {
        decode::DevicePart{PartRole::kCodes, codes_dev.as<void>(), codes.size()},
        decode::DevicePart{PartRole::kBlockScales, scales_dev.as<void>(), scales_bytes.size()},
        decode::DevicePart{PartRole::kBiases, offsets_dev.as<void>(), offsets_bytes.size()},
    };
    const decode::Weight weight{.format = f, .parts = parts, .matrix = 0};
    std::vector<float> x2(2U * kK);
    std::copy(x_h.begin(), x_h.end(), x2.begin());
    std::copy(x_h.begin(), x_h.end(), x2.begin() + static_cast<std::ptrdiff_t>(kK));
    const Buffer x2_dev(x2);
    const Buffer y1_dev(kRowsOut * sizeof(float));
    const Buffer y2_dev(2U * kRowsOut * sizeof(float));
    auto r1 = decode::RunVector({.weight = weight,
                                 .first = 0,
                                 .outputs = kRowsOut,
                                 .x = x2_dev.as<float>(),
                                 .rows = 1U,
                                 .x_stride = kK,
                                 .y = y1_dev.as<float>(),
                                 .y_stride = kRowsOut,
                                 .vector_path = decode::VectorPath::kAuto},
                                nullptr);
    ASSERT_TRUE(r1.has_value()) << r1.error();
    auto r2 = decode::RunVector({.weight = weight,
                                 .first = 0,
                                 .outputs = kRowsOut,
                                 .x = x2_dev.as<float>(),
                                 .rows = 2U,
                                 .x_stride = kK,
                                 .y = y2_dev.as<float>(),
                                 .y_stride = kRowsOut,
                                 .vector_path = decode::VectorPath::kAuto},
                                nullptr);
    ASSERT_TRUE(r2.has_value()) << r2.error();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto y1 = y1_dev.Get<float>();
    const auto y2 = y2_dev.Get<float>();
    for (std::uint64_t r = 0; r < kRowsOut; ++r) {
      EXPECT_NEAR(y1[r], y2[r], 1e-5F) << "kAuto row-invariance mismatch at row=" << r;
    }
  }
}

// Direct coverage for Bf16GroupedPipeKernel<64|128> (GroupedProductsOfEveryDecoder
// uses K=272 for BF16, which is not divisible by 32 and misses the pipe kernel).
TEST_F(DecodeGpuTest, Bf16GroupedPipeMatchesReferenceAndEdgeCases) {
  if (arch_ < 80) GTEST_SKIP() << "Bf16GroupedPipeKernel requires sm_80+";
  constexpr std::uint64_t kExperts = 4;
  constexpr std::uint64_t kUsed = 2;
  constexpr std::uint64_t kBf16First = 7;
  constexpr std::uint64_t kOut = 131;
  constexpr std::uint64_t kWeightN = 144;
  for (const std::uint64_t k : {std::uint64_t{32}, std::uint64_t{288}, std::uint64_t{1856}}) {
    std::vector<std::unique_ptr<DeviceWeight>> experts;
    std::vector<decode::Operand> operands;
    for (std::uint64_t e = 0; e < kExperts; ++e) {
      experts.push_back(Upload(MakeWeight(DecoderId::kBf16Dense, k, kWeightN, 1, rng_)));
      const auto op = decode::OperandOf(experts.back()->weight());
      ASSERT_TRUE(op.has_value()) << op.error();
      operands.push_back(*op);
    }
    const Buffer table(operands);
    // Cover mean pairs/expert < 48 (BM=64) and >= 48 (BM=128), plus skewed
    // expert routing with an empty expert (expert 2) and >128 pairs on expert 0.
    for (const bool wide : {false, true}) {
      const std::uint64_t tokens = wide ? 140ULL : 40ULL;
      const std::string what = std::format("bf16_pipe k={} wide={}", k, wide);
      SCOPED_TRACE(what);
      std::vector<std::array<std::uint64_t, kUsed>> routes(tokens);
      for (std::uint64_t t = 0; t < tokens; ++t) {
        if (wide) {
          // Expert 0 gets all `tokens` pairs (>128 -> multi-iteration kBM=128 loop),
          // expert 2 stays empty, experts 1 & 3 share the second slot.
          routes[t][0] = 0;
          routes[t][1] = (t & 1U) == 0U ? 1 : 3;
        } else {
          routes[t][0] = t % 3;  // leaves expert 3 empty
          routes[t][1] = (t + 1) % 3;
        }
      }
      std::vector<std::int32_t> offsets(kExperts + 1, 0);
      std::vector<std::int32_t> pair_rows;
      std::vector<std::int32_t> pair_out;
      for (std::uint64_t e = 0; e < kExperts; ++e) {
        offsets[e] = static_cast<std::int32_t>(pair_rows.size());
        for (std::uint64_t t = 0; t < tokens; ++t) {
          for (std::uint64_t s = 0; s < kUsed; ++s) {
            if (routes[t][s] == e) {
              pair_rows.push_back(static_cast<std::int32_t>(t));
              pair_out.push_back(static_cast<std::int32_t>((t * kUsed) + s));
            }
          }
        }
      }
      offsets[kExperts] = static_cast<std::int32_t>(pair_rows.size());
      const std::uint64_t pairs = pair_rows.size();
      if (wide) {
        ASSERT_GE(pairs, kExperts * 48ULL);
      } else {
        ASSERT_LT(pairs, kExperts * 48ULL);
      }

      // Padded x_stride (k + 4, whole float4s per RunGrouped contract) and odd
      // y_stride (kOut + 2) exercise padded inputs, odd output strides, and
      // scalar/tail output stores.
      Inputs x;
      x.rows = tokens;
      x.stride = k + 4;
      x.host = Normal(tokens * x.stride, rng_);
      x.device = std::make_unique<Buffer>(x.host);
      const std::uint64_t y_stride = kOut + 2;
      const std::uint64_t y_rows = tokens * kUsed;
      const Buffer y(y_rows * y_stride * sizeof(float));
      const Buffer d_offsets(offsets);
      const Buffer d_rows(pair_rows);
      const Buffer d_out(pair_out);

      const double tol = Tolerance(DecoderId::kBf16Dense, /*matrix=*/true, k);
      std::vector<float> ref(y_rows * kOut, 0.0F);
      std::vector<double> bounds(y_rows * kOut, 0.0);
      for (std::uint64_t t = 0; t < tokens; ++t) {
        for (std::uint64_t s = 0; s < kUsed; ++s) {
          const DeviceWeight& w = *experts[routes[t][s]];
          for (std::uint64_t j = 0; j < kOut; ++j) {
            const Dot d = DotOf(w.row(0, kBf16First + j), x.row(t), k);
            const std::uint64_t idx = (((t * kUsed) + s) * kOut) + j;
            ref[idx] = static_cast<float>(d.sum);
            bounds[idx] = Bound(d, tol);
          }
        }
      }

      std::vector<std::vector<float>> form_out;
      for (const std::uint8_t form : {std::uint8_t{1}, std::uint8_t{2}, std::uint8_t{0}}) {
        SCOPED_TRACE(std::format("tile_form={}", form));
        y.Fill(0);
        const decode::GroupedProduct p{.format = experts[0]->format,
                                       .experts = table.as<decode::Operand>(),
                                       .experts_count = kExperts,
                                       .first = kBf16First,
                                       .outputs = kOut,
                                       .offsets = d_offsets.as<std::int32_t>(),
                                       .pair_rows = d_rows.as<std::int32_t>(),
                                       .pair_out = d_out.as<std::int32_t>(),
                                       .pairs = pairs,
                                       .x = x.device->as<float>(),
                                       .x_rows = tokens,
                                       .x_stride = x.stride,
                                       .y = y.as<float>(),
                                       .y_rows = y_rows,
                                       .y_stride = y_stride,
                                       .rows_hint = 64,
                                       .tile_form = form,
                                       .scratch = experts[0]->scratch_ptr(),
                                       .scratch_bytes = experts[0]->scratch_bytes};
        const auto ran = decode::RunGrouped(p, nullptr);
        ASSERT_TRUE(ran.has_value()) << ran.error();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto got = y.Get<float>();
        for (std::uint64_t r = 0; r < y_rows; ++r) {
          for (std::uint64_t j = 0; j < kOut; ++j) {
            const std::uint64_t idx = (r * kOut) + j;
            const double val = got[(r * y_stride) + j];
            ASSERT_LE(std::abs(val - ref[idx]), bounds[idx]) << "row " << r << " out " << j;
          }
        }
        form_out.push_back(std::move(got));
      }
      // Form 2 (Bf16GroupedPipeKernel) and form 0 (default) must match bit-for-bit,
      // and both must match form 1 (TileKernel) within BF16 rounding tolerance.
      EXPECT_EQ(form_out[1], form_out[2]);
    }
  }
}
}  // namespace
