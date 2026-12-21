// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Llmpalooza's EXL3 launchers on a GB10 (label `gpu`; all but the pinned
// reconstruction GEMM's tests also on a discrete GPU the build targets,
// `gpu-discrete`, D-082; docs/backend-proof.md, P3), on a synthetic linear
// shaped like Qwen2.5-0.5B's q_proj (896 × 896, K = 4, mcg; random trellis
// words and ±1 side vectors, as P0's synthetic kernel cases):
// - every path of the linear (packed through the GEMM and the GEMV, the
//   fused gate/up multi-GEMM, the reconstruction path and its fused form)
//   gives identical bits with its operands in cudaMalloc memory and in
//   device VMM (BP-N3), and the paths agree with each other to within F16
//   rounding;
// - the over-read probe: with every operand ending flush against an
//   unmapped VMM granule, and then starting flush after one, every path
//   runs without a fault and gives the same bits, so no kernel reads or
//   writes outside its operands;
// - what does not fit is refused before launch: a cooperative grid larger
//   than the device holds at once, a lock area another live context uses,
//   and anything after a fault, which returns as a fault;
// - the registry binds each implementation to its own path only, and a
//   stale or foreign declaration binds nothing (BP-S2, BP-S4);
// - the over-read probe at every linear shape and rate of both fixtures,
//   with random weights: the GEMV in both configurations at one to eight
//   rows, the GEMM at every tile shape the shape takes (and at tile shape 4
//   on a synthetic 896 × 1,024, which no fixture shape takes) and the
//   multi-GEMM at the gate/up shape;
// - two contexts on two streams, each launching cooperative grids at the
//   device's co-resident limit, both complete: cooperative grids from
//   different streams do not deadlock each other;
// - a reconstruction GEMM runs only its own pin, and the multi-GEMM refuses
//   tables written for tensors that have moved (BP-P5).
// The per-linear exactness against upstream is the sweep's
// (docs/experiments/backend-proof-p3/), not this test's.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "base/bytes.h"
#include "checked.h"
#include "execution/registry.h"
#include "expected_error.h"
#include "kernels/exl3/implementations.h"
#include "kernels/exl3/launch.h"
#include "kernels/exl3/linear.h"
#include "kernels/exl3/packed_tuning.h"
#include "kernels/exl3/recon_gemm.h"
#include "kernels/exl3/validate.h"
#include "providers/cuda/cuda_device_execution.h"
#include "providers/cuda/cuda_device_memory.h"
#include "providers/device_execution.h"
#include "providers/device_memory.h"
#include "providers/device_runtime.h"

using llmp::test_support::Checked;

namespace {

namespace exl3 = llmp::kernels::exl3;
using exl3::Output;
using llmp::base::Bytes;
using llmp::providers::Access;
using llmp::providers::BackingKind;
using llmp::providers::DeviceExecution;
using llmp::providers::FenceState;
using llmp::providers::StreamId;
using llmp::test_support::FailedCode;

constexpr int kK = 896;
constexpr int kN = 896;
constexpr int kBits = 4;

// exl3-recon-pin.json's algorithms for 896 × 896 at 145 rows with an F32
// output (HSS) and at 1,024 rows with an F16 output (HSH), each with the
// GEMM it was pinned for.
constexpr exl3::LtAlgorithm kGb10Pin145{.config = {67, 316, 1, 0, 0, 66, 35, 0, 0},
                                        .m = 145,
                                        .k = kK,
                                        .n = kN,
                                        .ldc = kN,
                                        .output = Output::kF32};
constexpr exl3::LtAlgorithm kGb10Pin1024{.config = {67, 409, 1, 0, 0, 30, 35, 0, 0},
                                         .m = 1024,
                                         .k = kK,
                                         .n = kN,
                                         .ldc = kN,
                                         .output = Output::kF16};

// The pins above are cuBLASLt algorithm IDs and tile configs measured on the GB10 (48 SMs);
// cuBLASLt on another device refuses them (RE-077), and the product never imposes them there:
// a source for another device plans each GEMM with a zero-config algorithm that Prepare
// resolves through cuBLASLt's heuristic. Off the GB10 the same GEMM runs with that algorithm,
// so exactness is still checked; only the GB10 pins' acceptance is GB10-specific.
bool OnPinnedDevice() {
  static const bool pinned = [] {
    const auto facts = llmp::providers::QueryDeviceFacts(0);
    return facts && exl3::MeasuredTuningDevice(facts->architecture / 10, facts->multiprocessors);
  }();
  return pinned;
}
exl3::LtAlgorithm DevicePin(exl3::LtAlgorithm pin) {
  if (!OnPinnedDevice()) pin.config = {};
  return pin;
}
exl3::LtAlgorithm Pin145() { return DevicePin(kGb10Pin145); }
exl3::LtAlgorithm Pin1024() { return DevicePin(kGb10Pin1024); }

std::uint64_t Mix(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

std::vector<__half> Halves(std::size_t count, std::uint64_t seed, float scale) {
  std::vector<__half> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto bits = static_cast<std::int64_t>(Mix(seed + i) >> 53U);
    values[i] = __float2half_rn(static_cast<float>(bits - 1024) / 1024.0F * scale);
  }
  return values;
}

std::vector<__half> Signs(std::size_t count, std::uint64_t seed, float scale) {
  std::vector<__half> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = __float2half_rn((Mix(seed + i) & 1U) != 0 ? scale : -scale);
  }
  return values;
}

std::vector<std::uint16_t> Words(std::size_t count, std::uint64_t seed) {
  std::vector<std::uint16_t> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    values[i] = static_cast<std::uint16_t>(Mix(seed + i) >> 48U);
  }
  return values;
}

// Where operands go: cudaMalloc, device VMM, or device VMM with each operand
// flush against an unmapped granule, after it or before it.
enum class Placement : std::uint8_t { kCudaMalloc, kDeviceVmm, kFlushEnd, kFlushStart };

// The outputs of every path, as bytes.
struct Results {
  std::vector<std::byte> gemm;            // 16 rows, F16, with bias
  std::vector<std::byte> gemv;            // 1 row, F16, with bias
  std::vector<std::byte> gemm1;           // the same row through the GEMM
  std::vector<std::byte> multi;           // 8 rows, F32, two outputs
  std::vector<std::byte> recon;           // 145 rows, F32
  std::vector<std::byte> fused;           // 1,024 rows, F16, with bias
  std::vector<std::byte> fused_as_recon;  // the same 1,024 rows unfused (reported, not pinned)
};

class Exl3LinearTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    memory_ = Checked(llmp::providers::cuda::OpenDeviceMemory(0));
    execution_ = Checked(llmp::providers::cuda::OpenDeviceExecution(0));
    stream_ = Checked(execution_->CreateStream());
    for (std::size_t i = 0; i < memory_->Classes().size(); ++i) {
      if (memory_->Classes()[i].kind == BackingKind::kDevice) {
        device_class_ = i;
      }
    }
    granule_ = memory_->Granularity().value();
  }

  void TearDown() override {
    Finish();
    ASSERT_TRUE(execution_->DestroyStream(stream_).has_value());
    FreeAll();
  }

  void FreeAll() {
    for (void* pointer : malloced_) {
      EXPECT_EQ(cudaFree(pointer), cudaSuccess);
    }
    malloced_.clear();
    for (const Mapped& m : mapped_) {
      ASSERT_TRUE(memory_->Unmap(m.reservation, Bytes(m.offset), Bytes(m.size)).has_value());
      ASSERT_TRUE(memory_->Release(m.backing).has_value());
      ASSERT_TRUE(memory_->Free(m.reservation).has_value());
    }
    mapped_.clear();
  }

  // `bytes` at an address aligned to 256 bytes (cudaMalloc, device VMM),
  // or, flush, ending exactly at the end of its mapping (the next granule
  // unmapped) or starting exactly at its start (the one before unmapped).
  std::uint64_t Allocate(Placement placement, std::uint64_t bytes) {
    if (placement == Placement::kCudaMalloc) {
      void* pointer = nullptr;
      EXPECT_EQ(cudaMalloc(&pointer, bytes), cudaSuccess);
      malloced_.push_back(pointer);
      return reinterpret_cast<std::uint64_t>(pointer);
    }
    const std::uint64_t mapped = (bytes + granule_ - 1) / granule_ * granule_;
    const bool guarded = placement == Placement::kFlushEnd || placement == Placement::kFlushStart;
    const auto reservation = Checked(memory_->Reserve(Bytes(mapped + (guarded ? granule_ : 0))));
    const auto backing = Checked(memory_->Create(device_class_, Bytes(mapped)));
    const std::uint64_t offset = placement == Placement::kFlushStart ? granule_ : 0;
    EXPECT_TRUE(memory_->Map(reservation, Bytes(offset), backing).has_value());
    EXPECT_TRUE(memory_->SetAccess(reservation, Bytes(offset), Bytes(mapped), Access::kReadWrite)
                    .has_value());
    mapped_.push_back({reservation, backing, offset, mapped});
    const std::uint64_t base = Checked(memory_->RangeOf(reservation)).base + offset;
    return placement == Placement::kFlushEnd ? base + mapped - bytes : base;
  }

  void Finish() { Finish(stream_); }

  void Finish(StreamId stream) {
    const auto fence = Checked(execution_->Record(stream));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    FenceState state = FenceState::kPending;
    while ((state = Checked(execution_->Query(fence))) == FenceState::kPending &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(state, FenceState::kComplete);
    ASSERT_TRUE(execution_->Release(fence).has_value());
  }

  // Waits for the device, since a pageable copy may return before its DMA
  // lands and runs on the legacy stream, not the provider's.
  template <typename T>
  std::uint64_t Upload(Placement placement, const std::vector<T>& values) {
    const std::uint64_t bytes = values.size() * sizeof(T);
    const std::uint64_t address = Allocate(placement, bytes);
    EXPECT_EQ(cudaMemcpy(reinterpret_cast<void*>(address), values.data(), bytes,  // NOLINT
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return address;
  }

  std::vector<std::byte> Download(std::uint64_t address, std::uint64_t bytes) {
    Finish();
    std::vector<std::byte> host(bytes);
    EXPECT_EQ(cudaMemcpy(host.data(), reinterpret_cast<const void*>(address), bytes,  // NOLINT
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }

  std::unique_ptr<exl3::LaunchContext> Context(Placement placement) {
    const std::uint64_t locks = Allocate(
        placement == Placement::kCudaMalloc ? Placement::kCudaMalloc : Placement::kDeviceVmm,
        exl3::kLockBytes);
    auto launch = exl3::LaunchContext::Create(0, *execution_, stream_, locks);
    EXPECT_TRUE(launch.has_value()) << (launch ? "" : launch.error().detail);
    return launch ? std::move(*launch) : nullptr;
  }

  exl3::Weights Linear(Placement placement, std::uint64_t seed, int k = kK, int n = kN,
                       int bits = kBits,
                       llmp::format::Codebook codebook = llmp::format::Codebook::kMcg,
                       bool half_bit = false) {
    exl3::Weights w{.trellis = 0,
                    .suh = 0,
                    .svh = 0,
                    .k = k,
                    .n = n,
                    .bits = bits,
                    .codebook = codebook,
                    .half_bit = half_bit};
    w.trellis = Upload(placement, Words(exl3::TrellisBytes(w) / 2, seed));
    w.suh = Upload(placement, Signs(static_cast<std::size_t>(k), seed + 1,
                                    1.0F / std::sqrt(static_cast<float>(k))));
    w.svh = Upload(placement, Signs(static_cast<std::size_t>(n), seed + 2, 1.0F));
    return w;
  }

  static std::uint64_t Bytes16(int rows, int columns) {
    return static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(columns) * 2;
  }

  // Runs every path with every operand placed as asked.
  Results Run(Placement placement) {
    Results r;
    auto launch = Context(placement);
    auto gemm = exl3::ReconGemm::Create();
    EXPECT_TRUE(gemm.has_value()) << (gemm ? "" : gemm.error().detail);
    if (!launch || !gemm) {
      return r;
    }
    const exl3::Weights w = Linear(placement, 100);
    const std::uint64_t bias = Upload(placement, Halves(kN, 7, 0.5F));
    auto check = [](const std::expected<void, exl3::KernelFailure>& result) {
      EXPECT_TRUE(result.has_value()) << (result ? "" : result.error().detail);
    };

    // Packed through the GEMM: 16 rows at q_proj's tuned plan.
    {
      const std::uint64_t x = Upload(placement, Halves(Bytes16(16, kK) / 2, 1, 1.0F));
      const exl3::LinearOperands o{.weights = w,
                                   .x = x,
                                   .a_had = Allocate(placement, Bytes16(16, kK)),
                                   .y = Allocate(placement, Bytes16(16, kN)),
                                   .output = Output::kF16,
                                   .m = 16};
      check(exl3::PackedGemmLinear(*launch, o, {.shape = 2, .blocks = 14}, bias));
      r.gemm = Download(o.y, Bytes16(16, kN));
    }
    // One row through the GEMV, at upstream's choice, and through the GEMM.
    {
      const std::uint64_t x = Upload(placement, Halves(kK, 2, 1.0F));
      exl3::LinearOperands o{.weights = w,
                             .x = x,
                             .a_had = Allocate(placement, Bytes16(1, kK)),
                             .y = Allocate(placement, Bytes16(1, kN)),
                             .output = Output::kF16,
                             .m = 1};
      const auto plan = launch->UpstreamGemv(w, Output::kF16, 1);
      EXPECT_TRUE(plan.has_value() && plan->has_value());
      if (plan && *plan) {
        EXPECT_EQ((*plan)->config, 0);
        check(exl3::PackedGemvLinear(*launch, o, **plan, bias));
      }
      r.gemv = Download(o.y, Bytes16(1, kN));
      o.y = Allocate(placement, Bytes16(1, kN));
      check(exl3::PackedGemmLinear(*launch, o, {.shape = 2, .blocks = 20}, bias));
      r.gemm1 = Download(o.y, Bytes16(1, kN));
    }
    // The fused gate/up multi-GEMM: two linears of one input, F32 outputs.
    {
      const exl3::Weights second = Linear(placement, 200);
      const auto written = exl3::MultiGemmTables(w, second);
      const std::uint64_t tables =
          Upload(placement, std::vector<std::uint64_t>(written.begin(), written.end()));
      const std::uint64_t x = Upload(placement, Halves(Bytes16(8, kK) / 2, 3, 1.0F));
      const exl3::MultiLinearOperands o{.first = w,
                                        .second = second,
                                        .trellis_table = tables,
                                        .suh_table = tables + 16,
                                        .svh_table = tables + 32,
                                        .written = written,
                                        .x = x,
                                        .a_had = Allocate(placement, 2 * Bytes16(8, kK)),
                                        .y = Allocate(placement, 4 * Bytes16(8, kN)),
                                        .output = Output::kF32,
                                        .m = 8};
      check(exl3::MultiLinear(*launch, o, {.shape = 2, .blocks = 14, .concurrency = 2}));
      r.multi = Download(o.y, 4 * Bytes16(8, kN));
    }
    // The reconstruction path at 145 rows (F32 output) and the fused one at
    // 1,024 rows (F16 output, with bias), each with its pinned algorithm.
    {
      const std::uint64_t x = Upload(placement, Halves(Bytes16(145, kK) / 2, 4, 1.0F));
      const exl3::ReconstructedOperands o{
          .weights = w,
          .x = x,
          .xh = Allocate(placement, Bytes16(145, kK)),
          .w = Allocate(placement, exl3::ReconstructScratchBytes(w)),
          .y = Allocate(placement, 2 * Bytes16(145, kN)),
          .output = Output::kF32,
          .m = 145,
          .bias = 0};
      const std::vector<exl3::LtAlgorithm> pins{Pin145()};
      check(exl3::ReconstructedLinear(*launch, **gemm, o, false, pins));
      r.recon = Download(o.y, 2 * Bytes16(145, kN));
    }
    {
      const std::uint64_t x = Upload(placement, Halves(Bytes16(1024, kK) / 2, 5, 1.0F));
      exl3::ReconstructedOperands o{.weights = w,
                                    .x = x,
                                    .xh = Allocate(placement, Bytes16(1024, kK)),
                                    .w = Allocate(placement, exl3::ReconstructScratchBytes(w)),
                                    .y = Allocate(placement, Bytes16(1024, kN)),
                                    .output = Output::kF16,
                                    .m = 1024,
                                    .bias = bias};
      const std::vector<exl3::LtAlgorithm> pins{Pin1024()};
      check(exl3::ReconstructedLinear(*launch, **gemm, o, true, pins));
      r.fused = Download(o.y, Bytes16(1024, kN));
      o.y = Allocate(placement, Bytes16(1024, kN));
      check(exl3::ReconstructedLinear(*launch, **gemm, o, false, pins));
      r.fused_as_recon = Download(o.y, Bytes16(1024, kN));
    }
    Finish();
    EXPECT_FALSE(launch->faulted());
    return r;
  }

  // The over-read probe at the fixtures' shapes: every packed launch the
  // shape and rate take, each result hashed by its case. Operands are
  // placed afresh for each shape and row count, so under kFlushEnd or
  // kFlushStart each launch's x, a_had and y sit flush against an unmapped
  // granule, as its weights do.
  std::map<std::string, std::uint64_t> Probe(Placement placement) {
    std::map<std::string, std::uint64_t> hashes;
    auto check = [](const std::expected<void, exl3::KernelFailure>& result, const std::string& id) {
      EXPECT_TRUE(result.has_value()) << id << ": " << (result ? "" : result.error().detail);
      return result.has_value();
    };
    for (const ProbeShape& shape : kProbeShapes) {
      auto launch = Context(placement);
      if (!launch) {
        return hashes;
      }
      const std::uint64_t seed = (static_cast<std::uint64_t>(shape.k) * 1000003U) +
                                 (static_cast<std::uint64_t>(shape.n) * 101U) +
                                 static_cast<std::uint64_t>(shape.bits);
      const exl3::Weights w = Linear(placement, seed, shape.k, shape.n, shape.bits, shape.codebook);
      const bool gate_up = (shape.k == 896 && shape.n == 4864) || shape.bits < 4 ||
                           shape.codebook != llmp::format::Codebook::kMcg;
      const exl3::Weights second =
          gate_up ? Linear(placement, seed + 7, shape.k, shape.n, shape.bits, shape.codebook)
                  : exl3::Weights{};
      std::uint64_t tables = 0;
      if (gate_up) {
        const auto written = exl3::MultiGemmTables(w, second);
        tables = Upload(placement, std::vector<std::uint64_t>(written.begin(), written.end()));
      }
      for (const Output output : {Output::kF16, Output::kF32}) {
        const int out_bytes = exl3::OutputBytes(output);
        for (int m = 1; m <= 16; ++m) {
          const bool gemv_rows =
              m <= exl3::kGemvMaxRows && exl3::GemvRateCompiled(shape.codebook, shape.bits);
          const bool gemm_rows = m == 1 || m == 3 || m == 8 || m == 16;
          if (!gemv_rows && !gemm_rows) {
            continue;
          }
          const std::uint64_t x = Upload(
              placement, Halves(static_cast<std::size_t>(m) * static_cast<std::size_t>(shape.k),
                                seed + static_cast<std::uint64_t>(m), 1.0F));
          const std::uint64_t y_bytes = static_cast<std::uint64_t>(m) *
                                        static_cast<std::uint64_t>(shape.n) *
                                        static_cast<std::uint64_t>(out_bytes);
          const exl3::LinearOperands o{.weights = w,
                                       .x = x,
                                       .a_had = Allocate(placement, Bytes16(m, shape.k)),
                                       .y = Allocate(placement, y_bytes),
                                       .output = output,
                                       .m = m};
          const std::string at =
              std::format("cb{} {}x{} K{} {} m{}", exl3::UpstreamCodebook(shape.codebook), shape.k,
                          shape.n, shape.bits, output == Output::kF32 ? "F32" : "F16", m);
          if (gemv_rows) {
            for (const int config : {0, 1}) {
              const auto coresident =
                  launch->GemvCoresident(shape.codebook, shape.bits, output, m, config);
              if (!coresident) {
                ADD_FAILURE() << at << ": " << coresident.error().detail;
                return hashes;
              }
              const int blocks = std::min(shape.n / exl3::GemvColumns(config), *coresident);
              const std::string id = std::format("{} gemv {} {}", at, config, blocks);
              if (check(launch->Gemv(o, {.config = config, .blocks = blocks}), id)) {
                hashes[id] = Hash(Download(o.y, y_bytes));
              }
            }
          }
          if (!gemm_rows) {
            continue;
          }
          for (int tile = 1; tile <= exl3::kShapes; ++tile) {
            const auto index = static_cast<std::size_t>(tile);
            if (shape.k % exl3::kTileK.at(index) != 0 || shape.n % exl3::kTileN.at(index) != 0) {
              continue;
            }
            const int slices =
                (shape.k / exl3::kTileK.at(index)) * (shape.n / exl3::kTileN.at(index));
            const auto coresident =
                launch->GemmCoresident(shape.codebook, shape.bits, tile, output);
            if (!coresident) {
              ADD_FAILURE() << at << ": " << coresident.error().detail;
              return hashes;
            }
            for (const int blocks : {std::min(slices, *coresident), std::min(slices, 7)}) {
              const std::string id = std::format("{} gemm {} {}", at, tile, blocks);
              if (check(launch->Gemm(o, {.shape = tile, .blocks = blocks}), id)) {
                hashes[id] = Hash(Download(o.y, y_bytes));
              }
            }
            if (!gate_up || m == 3) {
              continue;
            }
            const exl3::MultiLinearOperands mo{
                .first = w,
                .second = second,
                .trellis_table = tables,
                .suh_table = tables + 16,
                .svh_table = tables + 32,
                .written = exl3::MultiGemmTables(w, second),
                .x = x,
                .a_had = Allocate(placement, 2 * Bytes16(m, shape.k)),
                .y = Allocate(placement, 2 * y_bytes),
                .output = output,
                .m = m};
            const auto multi =
                launch->MultiGemmCoresident(shape.codebook, shape.bits, tile, output);
            if (!multi) {
              ADD_FAILURE() << at << ": " << multi.error().detail;
              return hashes;
            }
            for (const int concurrency : {1, 2}) {
              const int blocks = std::min(slices, *multi / concurrency);
              const std::string id =
                  std::format("{} multi {} {} {}", at, tile, blocks, concurrency);
              if (check(launch->MultiGemm(
                            mo, {.shape = tile, .blocks = blocks, .concurrency = concurrency}),
                        id)) {
                hashes[id] = Hash(Download(mo.y, 2 * y_bytes));
              }
            }
          }
        }
      }
      Finish();
      EXPECT_FALSE(launch->faulted()) << shape.k << "x" << shape.n;
      launch.reset();
      FreeAll();
    }
    return hashes;
  }

  static std::uint64_t Hash(const std::vector<std::byte>& bytes) {
    std::uint64_t hash = 0xCBF29CE484222325ULL;  // FNV-1a
    for (const std::byte b : bytes) {
      hash = (hash ^ static_cast<std::uint64_t>(b)) * 0x100000001B3ULL;
    }
    return hash;
  }

  // Each linear shape and rate of the two fixtures (results.json's
  // weights: q_proj and o_proj, k_proj and v_proj, gate and up, down, and
  // the head), and a synthetic 896 × 1,024, the smallest q_proj-wide shape
  // that tile shape 4 (n a multiple of 512) takes.
  struct ProbeShape {
    int k;
    int n;
    int bits;
    llmp::format::Codebook codebook;
  };
  static constexpr std::array<ProbeShape, 32> kProbeShapes{
      {{896, 128, 4, llmp::format::Codebook::kMcg},
       {896, 896, 4, llmp::format::Codebook::kMcg},
       {896, 4864, 4, llmp::format::Codebook::kMcg},
       {4864, 896, 4, llmp::format::Codebook::kMcg},
       {896, 151936, 8, llmp::format::Codebook::kMcg},
       {896, 128, 5, llmp::format::Codebook::kMcg},
       {896, 128, 6, llmp::format::Codebook::kMcg},
       {896, 896, 5, llmp::format::Codebook::kMcg},
       {896, 896, 6, llmp::format::Codebook::kMcg},
       {896, 4864, 5, llmp::format::Codebook::kMcg},
       {4864, 896, 5, llmp::format::Codebook::kMcg},
       {896, 1024, 4, llmp::format::Codebook::kMcg},
       {384, 512, 1, llmp::format::Codebook::kMcg},
       {384, 512, 2, llmp::format::Codebook::kMcg},
       {384, 512, 3, llmp::format::Codebook::kMcg},
       {384, 512, 7, llmp::format::Codebook::kMcg},
       {384, 512, 1, llmp::format::Codebook::k3Inst},
       {384, 512, 2, llmp::format::Codebook::k3Inst},
       {384, 512, 3, llmp::format::Codebook::k3Inst},
       {384, 512, 4, llmp::format::Codebook::k3Inst},
       {384, 512, 5, llmp::format::Codebook::k3Inst},
       {384, 512, 6, llmp::format::Codebook::k3Inst},
       {384, 512, 7, llmp::format::Codebook::k3Inst},
       {384, 512, 8, llmp::format::Codebook::k3Inst},
       {384, 512, 1, llmp::format::Codebook::kMul1},
       {384, 512, 2, llmp::format::Codebook::kMul1},
       {384, 512, 3, llmp::format::Codebook::kMul1},
       {384, 512, 4, llmp::format::Codebook::kMul1},
       {384, 512, 5, llmp::format::Codebook::kMul1},
       {384, 512, 6, llmp::format::Codebook::kMul1},
       {384, 512, 7, llmp::format::Codebook::kMul1},
       {384, 512, 8, llmp::format::Codebook::kMul1}}};

  std::unique_ptr<llmp::providers::VmmProvider> memory_;
  std::unique_ptr<DeviceExecution> execution_;
  StreamId stream_;
  std::size_t device_class_ = 0;
  std::uint64_t granule_ = 0;
  std::vector<void*> malloced_;
  struct Mapped {
    llmp::providers::ReservationId reservation;
    llmp::providers::BackingId backing;
    std::uint64_t offset;
    std::uint64_t size;
  };
  std::vector<Mapped> mapped_;
};

// Values of F16 or F32 bytes, for closeness checks.
std::vector<float> Floats(const std::vector<std::byte>& bytes, bool fp32) {
  std::vector<float> values;
  if (fp32) {
    values.resize(bytes.size() / 4);
    std::memcpy(values.data(), bytes.data(), bytes.size());
  } else {
    std::vector<__half> halves(bytes.size() / 2);
    std::memcpy(halves.data(), bytes.data(), bytes.size());
    for (const __half h : halves) {
      values.push_back(__half2float(h));
    }
  }
  return values;
}

// Root-mean-square difference relative to the reference's RMS.
double RelativeRms(const std::vector<float>& a, const std::vector<float>& reference) {
  double error = 0;
  double norm = 0;
  for (std::size_t i = 0; i < a.size() && i < reference.size(); ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(reference[i]);
    error += d * d;
    norm += static_cast<double>(reference[i]) * static_cast<double>(reference[i]);
  }
  return norm == 0 ? 1.0 : std::sqrt(error / norm);
}

TEST_F(Exl3LinearTest, UnpinnedPackedDefaultsMatchSingleBlockAtNonfixturePrefillShapes) {
  const auto capacity = exl3::QueryPackedCapacity(0);
  ASSERT_TRUE(capacity) << (capacity ? "" : capacity.error());
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_TRUE(launch);
  constexpr int rows = 257, k = 512, n = 1536;
  for (const int bits : exl3::kCompiledRates) {
    SCOPED_TRACE(bits);
    const auto weight = Linear(Placement::kCudaMalloc, 971, k, n, bits);
    exl3::LinearOperands operands{
        .weights = weight,
        .x = Upload(Placement::kCudaMalloc, Halves(static_cast<std::size_t>(rows * k), 97, .25F)),
        .a_had = Allocate(Placement::kCudaMalloc, Bytes16(rows, k)),
        .y = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(rows * n) * 4),
        .output = Output::kF32,
        .m = rows};
    const auto plan = exl3::DefaultGemmPlan(llmp::format::Codebook::kMcg, *capacity, rows, k, n,
                                            bits, Output::kF32);
    ASSERT_TRUE(plan) << (plan ? "" : plan.error());
    auto ran = exl3::PackedGemmLinear(*launch, operands, *plan, 0);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error().detail);
    const auto actual = Download(operands.y, static_cast<std::uint64_t>(rows * n) * 4);
    operands.y = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(rows * n) * 4);
    ran = exl3::PackedGemmLinear(*launch, operands, {.shape = plan->shape, .blocks = 1}, 0);
    ASSERT_TRUE(ran) << (ran ? "" : ran.error().detail);
    const auto reference = Download(operands.y, static_cast<std::uint64_t>(rows * n) * 4);
    EXPECT_LT(RelativeRms(Floats(actual, true), Floats(reference, true)), .01);
    EXPECT_FALSE(launch->faulted());
  }
}

TEST_F(Exl3LinearTest, EveryPathIsExactAcrossMemoryKindsAndThePathsAgree) {
  const Results malloced = Run(Placement::kCudaMalloc);
  const Results vmm = Run(Placement::kDeviceVmm);
  ASSERT_FALSE(malloced.gemm.empty());
  EXPECT_EQ(malloced.gemm, vmm.gemm);
  EXPECT_EQ(malloced.gemv, vmm.gemv);
  EXPECT_EQ(malloced.gemm1, vmm.gemm1);
  EXPECT_EQ(malloced.multi, vmm.multi);
  EXPECT_EQ(malloced.recon, vmm.recon);
  EXPECT_EQ(malloced.fused, vmm.fused);
  EXPECT_EQ(malloced.fused_as_recon, vmm.fused_as_recon);
  // Different kernels for the same product: close, not equal.
  const double gemv = RelativeRms(Floats(malloced.gemv, false), Floats(malloced.gemm1, false));
  const double fused =
      RelativeRms(Floats(malloced.fused, false), Floats(malloced.fused_as_recon, false));
  EXPECT_LT(gemv, 1e-2);
  EXPECT_LT(fused, 1e-2);
  std::println(
      "GEMV against GEMM at one row: relative RMS {:.3g}; fused against unfused "
      "reconstruction at 1,024 rows: {:.3g}",
      gemv, fused);
}

TEST_F(Exl3LinearTest, TheRegistryBindsEachPathToItsOwnCalls) {
  const auto declared = exl3::Implementations();
  ASSERT_EQ(declared.size(), 6U);
  auto registry = llmp::execution::Registry::Create(declared);
  ASSERT_TRUE(registry.has_value());
  for (const auto& implementation : declared) {
    auto kernel = exl3::Kernel::Bind(implementation);
    ASSERT_TRUE(kernel.has_value()) << implementation.name;
    EXPECT_EQ(kernel->name(), implementation.name);
    EXPECT_EQ(kernel->operation(), implementation.operation);
    EXPECT_EQ(implementation.source, "exllamav3");
    EXPECT_EQ(implementation.revision.size(), 64U);
  }
  auto stale = declared[0];
  stale.variant += " (changed)";
  EXPECT_FALSE(exl3::Kernel::Bind(stale).has_value());
  auto foreign = declared[0];
  foreign.name = "exl3.linear.unknown";
  EXPECT_FALSE(exl3::Kernel::Bind(foreign).has_value());

  // A GEMV implementation refuses a GEMM plan, before anything is queued.
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const exl3::Kernel gemv = Checked(exl3::Kernel::Bind(declared[1]));
  ASSERT_EQ(gemv.name(), "exl3.linear.gemv");
  const exl3::LinearOperands o{.weights = Linear(Placement::kCudaMalloc, 1),
                               .x = Allocate(Placement::kCudaMalloc, Bytes16(1, kK)),
                               .a_had = Allocate(Placement::kCudaMalloc, Bytes16(1, kK)),
                               .y = Allocate(Placement::kCudaMalloc, Bytes16(1, kN)),
                               .output = Output::kF16,
                               .m = 1};
  const auto refused = gemv.Run(*launch, o, exl3::GemmPlan{.shape = 2, .blocks = 14}, 0);
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error, exl3::KernelError::kRejected);
  EXPECT_FALSE(launch->faulted());
}

TEST_F(Exl3LinearTest, RefusesGridsThatAreNotCoresident) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const auto coresident =
      launch->GemmCoresident(llmp::format::Codebook::kMcg, kBits, 2, Output::kF16);
  ASSERT_TRUE(coresident.has_value());
  EXPECT_GE(*coresident, launch->sm_count());
  const exl3::LinearOperands o{.weights = Linear(Placement::kCudaMalloc, 1),
                               .x = Allocate(Placement::kCudaMalloc, Bytes16(16, kK)),
                               .a_had = Allocate(Placement::kCudaMalloc, Bytes16(16, kK)),
                               .y = Allocate(Placement::kCudaMalloc, Bytes16(16, kN)),
                               .output = Output::kF16,
                               .m = 16};
  // q_proj at shape 2 has 196 split-K slices, more than fit at once.
  const auto refused = launch->Gemm(o, {.shape = 2, .blocks = *coresident + 1});
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error, exl3::KernelError::kRejected);
  EXPECT_TRUE(launch->Gemm(o, {.shape = 2, .blocks = *coresident}).has_value());
  const auto multi =
      launch->MultiGemmCoresident(llmp::format::Codebook::kMcg, kBits, 2, Output::kF32);
  ASSERT_TRUE(multi.has_value());
  EXPECT_EQ(*multi, *coresident);
  Finish();
  EXPECT_FALSE(launch->faulted());
}

TEST_F(Exl3LinearTest, NoTwoLiveContextsShareLockSlots) {
  const std::uint64_t locks = Allocate(Placement::kCudaMalloc, exl3::kLockBytes + 4096);
  auto first = exl3::LaunchContext::Create(0, *execution_, stream_, locks);
  ASSERT_TRUE(first.has_value());
  EXPECT_FALSE(exl3::LaunchContext::Create(0, *execution_, stream_, locks).has_value());
  EXPECT_FALSE(exl3::LaunchContext::Create(0, *execution_, stream_, locks + 4096).has_value());
  EXPECT_FALSE(exl3::LaunchContext::Create(0, *execution_, stream_, locks + 8).has_value());
  first->reset();
  Finish();
  auto again = exl3::LaunchContext::Create(0, *execution_, stream_, locks);
  EXPECT_TRUE(again.has_value());
}

// Forwards to the CUDA provider, and reports its next Submission as an
// unknown outcome: a device fault.
class FaultingExecution final : public DeviceExecution {
 public:
  explicit FaultingExecution(DeviceExecution& inner) : inner_(inner) {}
  bool fault_next = false;

  std::expected<StreamId, llmp::providers::Failure> CreateStream(
      llmp::providers::StreamPriority priority =
          llmp::providers::StreamPriority::kDefault) override {
    return inner_.CreateStream(priority);
  }
  std::expected<void, llmp::providers::Failure> DestroyStream(StreamId stream) override {
    return inner_.DestroyStream(stream);
  }
  std::expected<void, llmp::providers::Failure> Copy(StreamId stream, std::uint64_t destination,
                                                     std::uint64_t source, Bytes size) override {
    return inner_.Copy(stream, destination, source, size);
  }
  std::expected<void, llmp::providers::Failure> Zero(StreamId stream, std::uint64_t destination,
                                                     Bytes size) override {
    return inner_.Zero(stream, destination, size);
  }
  std::expected<llmp::providers::NativeStream, llmp::providers::Failure> Submission(
      StreamId stream) override {
    if (std::exchange(fault_next, false)) {
      return std::unexpected(llmp::providers::Failure{
          .error = llmp::providers::ProviderError::kUnknown, .detail = "a scripted fault"});
    }
    return inner_.Submission(stream);
  }
  std::expected<void, llmp::providers::Failure> Wait(StreamId stream,
                                                     llmp::providers::FenceId fence) override {
    return inner_.Wait(stream, fence);
  }
  std::expected<llmp::providers::FenceId, llmp::providers::Failure> Record(
      StreamId stream) override {
    return inner_.Record(stream);
  }
  std::expected<FenceState, llmp::providers::Failure> Query(
      llmp::providers::FenceId fence) override {
    return inner_.Query(fence);
  }
  std::expected<void, llmp::providers::Failure> Release(llmp::providers::FenceId fence) override {
    return inner_.Release(fence);
  }

 private:
  DeviceExecution& inner_;
};

TEST_F(Exl3LinearTest, AFaultReturnsAsAFaultAndStopsTheContext) {
  FaultingExecution faulting(*execution_);
  const std::uint64_t locks = Allocate(Placement::kCudaMalloc, exl3::kLockBytes);
  auto launch = exl3::LaunchContext::Create(0, faulting, stream_, locks);
  ASSERT_TRUE(launch.has_value());
  const exl3::LinearOperands o{.weights = Linear(Placement::kCudaMalloc, 1),
                               .x = Allocate(Placement::kCudaMalloc, Bytes16(1, kK)),
                               .a_had = Allocate(Placement::kCudaMalloc, Bytes16(1, kK)),
                               .y = Allocate(Placement::kCudaMalloc, Bytes16(1, kN)),
                               .output = Output::kF16,
                               .m = 1};
  faulting.fault_next = true;
  const auto faulted = (*launch)->Gemm(o, {.shape = 2, .blocks = 14});
  ASSERT_FALSE(faulted.has_value());
  EXPECT_EQ(faulted.error().error, exl3::KernelError::kUnknown);
  EXPECT_TRUE((*launch)->faulted());
  // Nothing more runs on the context: its lock slots are undetermined.
  const auto refused = (*launch)->Gemm(o, {.shape = 2, .blocks = 14});
  ASSERT_FALSE(refused.has_value());
  EXPECT_EQ(refused.error().error, exl3::KernelError::kRejected);
}

// The over-read probe (docs/artifact-format.md leaves EXL3's open): every
// operand ends flush against an unmapped granule, then starts flush after
// one. A read or write past either edge would fault; none does, and the
// results are the cudaMalloc run's bit for bit.
TEST_F(Exl3LinearTest, NoKernelReadsOrWritesOutsideItsOperands) {
  const Results malloced = Run(Placement::kCudaMalloc);
  const Results end = Run(Placement::kFlushEnd);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(malloced.gemm, end.gemm);
  EXPECT_EQ(malloced.gemv, end.gemv);
  EXPECT_EQ(malloced.gemm1, end.gemm1);
  EXPECT_EQ(malloced.multi, end.multi);
  EXPECT_EQ(malloced.recon, end.recon);
  EXPECT_EQ(malloced.fused, end.fused);
  EXPECT_EQ(malloced.fused_as_recon, end.fused_as_recon);
  FreeAll();
  const Results start = Run(Placement::kFlushStart);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(malloced.gemm, start.gemm);
  EXPECT_EQ(malloced.gemv, start.gemv);
  EXPECT_EQ(malloced.gemm1, start.gemm1);
  EXPECT_EQ(malloced.multi, start.multi);
  EXPECT_EQ(malloced.recon, start.recon);
  EXPECT_EQ(malloced.fused, start.fused);
  EXPECT_EQ(malloced.fused_as_recon, start.fused_as_recon);
}

}  // namespace

namespace {

// The over-read probe at fixture and non-reference low-bit shapes (see Probe): the kernels and
// variants the sweep never launched there (the GEMV's wide configuration,
// its row-guarded mode at two to seven rows, the GEMM at tile shapes 3 and
// 4, the multi-GEMM at tile shapes 1 and 4, grids below the co-resident
// limit) stay inside their operands, and give the cudaMalloc run's bits.
TEST_F(Exl3LinearTest, NoPackedKernelReadsOutsideItsOperandsAtTheFixturesShapes) {
  const auto malloced = Probe(Placement::kCudaMalloc);
  ASSERT_FALSE(malloced.empty());
  std::size_t gemv_mode1 = 0;
  std::size_t tile4 = 0;
  for (const auto& [id, hash] : malloced) {
    gemv_mode1 += id.contains(" gemv ") && !id.contains(" m1 ") ? 1 : 0;
    tile4 += id.contains(" gemm 4 ") ? 1 : 0;
  }
  EXPECT_GT(gemv_mode1, 0U);
  EXPECT_GT(tile4, 0U);
  for (const Placement placement : {Placement::kFlushEnd, Placement::kFlushStart}) {
    const auto flush = Probe(placement);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(flush.size(), malloced.size());
    for (const auto& [id, hash] : malloced) {
      const auto found = flush.find(id);
      ASSERT_NE(found, flush.end()) << id;
      EXPECT_EQ(found->second, hash) << id;
    }
  }
  std::println("{} packed launches, {} of the GEMV at 2 to 8 rows and {} at tile shape 4",
               malloced.size(), gemv_mode1, tile4);
}

// Cooperative grids need every block co-resident; the limit each launch is
// held to is the whole device's. Two contexts on two streams, each
// launching grids at that limit back to back, must both complete: the
// device admits a cooperative grid whole, so neither can hold half the
// device while waiting on the other.
TEST_F(Exl3LinearTest, TwoContextsAtTheCoresidentLimitBothComplete) {
  // Gate/up-shaped linears at 16 rows, so that each launch runs long enough
  // for the two streams' launches to meet on the device.
  constexpr int kGateN = 4864;
  constexpr int kRows = 16;
  const StreamId other = Checked(execution_->CreateStream());
  const exl3::Weights w = Linear(Placement::kCudaMalloc, 1, kK, kGateN);
  const exl3::Weights second = Linear(Placement::kCudaMalloc, 2, kK, kGateN);
  const auto written = exl3::MultiGemmTables(w, second);
  const std::uint64_t tables =
      Upload(Placement::kCudaMalloc, std::vector<std::uint64_t>(written.begin(), written.end()));
  const std::uint64_t x = Upload(Placement::kCudaMalloc, Halves(Bytes16(kRows, kK) / 2, 3, 1.0F));
  struct Lane {
    std::unique_ptr<exl3::LaunchContext> launch;
    exl3::LinearOperands gemm;
    exl3::MultiLinearOperands multi;
  };
  std::array<Lane, 2> lanes;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    auto created = exl3::LaunchContext::Create(0, *execution_, i == 0 ? stream_ : other,
                                               Allocate(Placement::kCudaMalloc, exl3::kLockBytes));
    ASSERT_TRUE(created.has_value());
    lanes[i].launch = std::move(*created);
    lanes[i].gemm = {.weights = w,
                     .x = x,
                     .a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRows, kK)),
                     .y = Allocate(Placement::kCudaMalloc, Bytes16(kRows, kGateN)),
                     .output = Output::kF16,
                     .m = kRows};
    lanes[i].multi = {.first = w,
                      .second = second,
                      .trellis_table = tables,
                      .suh_table = tables + 16,
                      .svh_table = tables + 32,
                      .written = written,
                      .x = x,
                      .a_had = Allocate(Placement::kCudaMalloc, 2 * Bytes16(kRows, kK)),
                      .y = Allocate(Placement::kCudaMalloc, 2 * Bytes16(kRows, kGateN)),
                      .output = Output::kF16,
                      .m = kRows};
  }
  exl3::LaunchContext& first = *lanes[0].launch;
  const int gemm_limit =
      Checked(first.GemmCoresident(llmp::format::Codebook::kMcg, kBits, 2, Output::kF16));
  const int multi_limit =
      Checked(first.MultiGemmCoresident(llmp::format::Codebook::kMcg, kBits, 2, Output::kF16));
  const int gemv_limit =
      Checked(first.GemvCoresident(llmp::format::Codebook::kMcg, kBits, Output::kF16, 8, 1));
  // 896 × 4,864 at tile shape 2 has 1,064 split-K slices and the GEMV's
  // wide configuration 76 column groups: each grid is the most the device
  // holds at once, or the most the problem takes.
  const exl3::GemmPlan gemm{.shape = 2, .blocks = gemm_limit};
  const exl3::MultiGemmPlan multi{.shape = 2, .blocks = multi_limit / 2, .concurrency = 2};
  const exl3::GemvPlan gemv{.config = 1, .blocks = std::min(gemv_limit, kGateN / 64)};
  ASSERT_LE(gemm.blocks, 1064);
  exl3::LinearOperands gemv_operands = lanes[0].gemm;
  constexpr int kRounds = 100;
  auto run = [&](std::span<Lane> running) {
    const auto started = std::chrono::steady_clock::now();
    for (int round = 0; round < kRounds; ++round) {
      for (Lane& lane : running) {
        gemv_operands.a_had = lane.gemm.a_had;
        gemv_operands.y = lane.gemm.y;
        gemv_operands.m = 8;
        EXPECT_TRUE(lane.launch->Gemm(lane.gemm, gemm).has_value());
        EXPECT_TRUE(lane.launch->MultiGemm(lane.multi, multi).has_value());
        EXPECT_TRUE(lane.launch->Gemv(gemv_operands, gemv).has_value());
      }
    }
    Finish(stream_);
    Finish(other);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
        .count();
  };
  const double alone = run(std::span<Lane>(lanes).first(1));
  const double both = run(lanes);
  EXPECT_EQ(Download(lanes[0].gemm.y, Bytes16(8, kGateN)),
            Download(lanes[1].gemm.y, Bytes16(8, kGateN)));
  EXPECT_EQ(Download(lanes[0].multi.y, 2 * Bytes16(kRows, kGateN)),
            Download(lanes[1].multi.y, 2 * Bytes16(kRows, kGateN)));
  for (Lane& lane : lanes) {
    EXPECT_FALSE(lane.launch->faulted());
    lane.launch.reset();
  }
  EXPECT_TRUE(execution_->DestroyStream(other).has_value());
  std::println(
      "{} rounds of GEMM ({} blocks), multi-GEMM ({} x 2) and GEMV ({}): {:.1f} ms on one "
      "stream, {:.1f} ms on two",
      kRounds, gemm.blocks, multi.blocks, gemv.blocks, alone, both);
}

// A pin runs only the GEMM exl3-recon-pin.json recorded it for: the same
// attributes named for another row count, output or width are refused
// before anything is queued, and the context stays usable.
TEST_F(Exl3LinearTest, AReconstructionGemmRunsOnlyItsOwnPin) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  auto gemm = exl3::ReconGemm::Create();
  ASSERT_TRUE(gemm.has_value());
  const exl3::ReconGemmOperands o{.w = Allocate(Placement::kCudaMalloc, Bytes16(kK, kN)),
                                  .x = Allocate(Placement::kCudaMalloc, Bytes16(145, kK)),
                                  .y = Allocate(Placement::kCudaMalloc, 2 * Bytes16(145, kN)),
                                  .m = 145,
                                  .k = kK,
                                  .n = kN,
                                  .ldc = kN,
                                  .output = Output::kF32};
  const int sms = launch->sm_count();
  EXPECT_TRUE((*gemm)->Check(o, Pin145(), sms).has_value());
  // 1,024 rows' pin, a valid algorithm for this GEMM too, at 145 rows.
  exl3::LtAlgorithm other = Pin1024();
  other.output = Output::kF32;
  EXPECT_EQ(FailedCode((*gemm)->Check(o, other, sms)), exl3::KernelError::kRejected);
  EXPECT_EQ(FailedCode((*gemm)->Run(*launch, o, other, sms)), exl3::KernelError::kRejected);
  // 145 rows' pin at an unpinned 146 rows, and for the F16 output.
  exl3::ReconGemmOperands unpinned = o;
  unpinned.m = 146;
  EXPECT_EQ(FailedCode((*gemm)->Check(unpinned, Pin145(), sms)), exl3::KernelError::kRejected);
  other = Pin145();
  other.output = Output::kF16;
  EXPECT_EQ(FailedCode((*gemm)->Check(o, other, sms)), exl3::KernelError::kRejected);
  // A slice of a wider output: its pin names the slice's width and the
  // output's row stride.
  other = Pin145();
  other.ldc = 2 * kN;
  EXPECT_EQ(FailedCode((*gemm)->Check(o, other, sms)), exl3::KernelError::kRejected);
  EXPECT_FALSE(launch->faulted());
  EXPECT_TRUE((*gemm)->Run(*launch, o, Pin145(), sms).has_value());
  Finish();
  EXPECT_FALSE(launch->faulted());
}

// The packed GEMM against the reconstruction paths by rows (DevThresh): the
// generic source's row crossover (upstream's 144 and 1,024, validate.h
// UpstreamPath) timed on this device. The packed arm takes DefaultGemmPlan
// with the row tiles (the non-verify plans' companion); the reconstruction
// arms take cuBLASLt's heuristic within the bounded workspace, as the
// generic source does. Prints one line a shape and row count; run
// explicitly on an idle GPU (--gtest_also_run_disabled_tests), never by
// CTest.
TEST_F(Exl3LinearTest, DISABLED_TimingPackedAgainstReconstruction) {
  struct Shape {
    const char* name;
    int k, n;
  };
  constexpr std::array kShapes{
      Shape{"qwen2.5-0.5b.q", 896, 896},     Shape{"qwen2.5-0.5b.up", 896, 4864},
      Shape{"qwen2.5-0.5b.down", 4864, 896}, Shape{"d2048.gate", 2048, 6144},
      Shape{"d4096.q", 4096, 4096},          Shape{"d4096.up", 4096, 14336}};
  constexpr std::array kRows{64, 96, 128, 144, 192, 256, 384, 512, 768, 1023, 1024, 1536, 2048};
  constexpr int kBatches = 3, kRuns = 10;
  const auto capacity = exl3::QueryPackedCapacity(0);
  ASSERT_TRUE(capacity) << (capacity ? "" : capacity.error());
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_TRUE(launch);
  auto gemm = exl3::ReconGemm::Create();
  ASSERT_TRUE(gemm);
  const auto median = [&](const auto& once) -> double {
    std::vector<double> seconds;
    for (int b = 0; b < kBatches; ++b) {
      Finish();
      const auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < kRuns; ++r) {
        if (!once()) return -1.0;
      }
      Finish();
      seconds.push_back(
          std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / kRuns);
    }
    std::ranges::sort(seconds);
    return seconds[seconds.size() / 2];
  };
  for (const Shape& sh : kShapes) {
    SCOPED_TRACE(sh.name);
    const auto weight = Linear(Placement::kCudaMalloc, 4242, sh.k, sh.n, kBits);
    const int most = kRows.back();
    const std::uint64_t x =
        Upload(Placement::kCudaMalloc,
               Halves(static_cast<std::size_t>(most) * static_cast<std::size_t>(sh.k), 9, .25F));
    const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(most, sh.k));
    const std::uint64_t xh = Allocate(Placement::kCudaMalloc, Bytes16(most, sh.k));
    const std::uint64_t scratch = exl3::ReconstructScratchBytes(weight);
    const std::uint64_t aligned = (scratch + 255) & ~std::uint64_t{255};
    const std::uint64_t w = Allocate(Placement::kCudaMalloc, aligned + exl3::kReconWorkspaceBytes);
    const std::uint64_t y = Allocate(Placement::kCudaMalloc, 2 * Bytes16(most, sh.n));
    for (const int rows : kRows) {
      const auto plan = exl3::DefaultGemmPlan(llmp::format::Codebook::kMcg, *capacity, rows, sh.k,
                                              sh.n, kBits, Output::kF32, false, false, true);
      ASSERT_TRUE(plan) << (plan ? "" : plan.error());
      const exl3::LinearOperands packed{
          .weights = weight, .x = x, .a_had = a_had, .y = y, .output = Output::kF32, .m = rows};
      const double t_packed =
          median([&] { return exl3::PackedGemmLinear(*launch, packed, *plan, 0).has_value(); });
      double t_recon[2] = {};
      for (int fused = 0; fused < 2; ++fused) {
        const exl3::ReconstructedOperands o{.weights = weight,
                                            .x = x,
                                            .xh = fused != 0 ? 0 : xh,
                                            .w = w,
                                            .y = y,
                                            .output = Output::kF32,
                                            .m = rows,
                                            .bias = 0,
                                            .workspace = w + aligned};
        std::vector<exl3::LtAlgorithm> algorithms;
        for (const int columns : exl3::ReconstructSlices(sh.n))
          algorithms.push_back({.config = {},
                                .m = rows,
                                .k = sh.k,
                                .n = columns,
                                .ldc = sh.n,
                                .output = Output::kF32});
        t_recon[fused] = median([&] {
          return exl3::ReconstructedLinear(*launch, **gemm, o, fused != 0, algorithms).has_value();
        });
      }
      ASSERT_FALSE(launch->faulted());
      std::println(
          "exl3 timing | {:<20} | K {:5} N {:5} | rows {:5} | packed {:9.1f} us | recon "
          "{:9.1f} us | fused {:9.1f} us | recon/packed {:.3f} | fused/packed {:.3f}",
          sh.name, sh.k, sh.n, rows, t_packed * 1e6, t_recon[0] * 1e6, t_recon[1] * 1e6,
          t_recon[0] / t_packed, t_recon[1] / t_packed);
    }
  }
}

// Each identity records whether the build checks libstdc++'s preconditions
// (D-083), as the GGML module's do.
TEST(Exl3ImplementationsTest, IdentitiesRecordTheLibraryAssertions) {
#ifdef _GLIBCXX_ASSERTIONS
  constexpr std::string_view kExpected = ", libstdc++ assertions)";
#else
  constexpr std::string_view kExpected = ", no libstdc++ assertions)";
#endif
  for (const auto& implementation : exl3::Implementations()) {
    EXPECT_NE(implementation.build.find(kExpected), std::string::npos)
        << implementation.name << ": " << implementation.build;
  }
}

TEST_F(Exl3LinearTest, SiblingGemmMatchesSeparateGemmsForTwoAndThreeSiblings) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const auto check_case = [&](std::span<const int> ns, int rows, Output output) {
    const std::size_t count = ns.size();
    const std::uint64_t x = Upload(Placement::kCudaMalloc, Halves(Bytes16(rows, kK) / 2, 7, 1.0F));
    exl3::SiblingLinearOperands sib{};
    sib.count = static_cast<int>(count);
    sib.x = x;
    sib.a_had = Allocate(Placement::kCudaMalloc, count * Bytes16(rows, kK));
    sib.tables = Allocate(Placement::kCudaMalloc, exl3::kSiblingTablesBytes);
    sib.output = output;
    sib.m = rows;
    std::vector<std::uint64_t> ref_ys(count);
    const int elem_bytes = output == Output::kF32 ? 4 : 2;
    const auto capacity = exl3::QueryPackedCapacity(0);
    ASSERT_TRUE(capacity.has_value()) << capacity.error();
    const auto plan = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMcg, *capacity, rows, kK,
                                               ns, kBits, output);
    ASSERT_TRUE(plan.has_value()) << plan.error();
    for (std::size_t i = 0; i < count; ++i) {
      sib.weights[i] = Linear(Placement::kCudaMalloc, 400 + i, kK, ns[i]);
      const std::uint64_t y_bytes = static_cast<std::uint64_t>(rows) *
                                    static_cast<std::uint64_t>(ns[i]) *
                                    static_cast<std::uint64_t>(elem_bytes);
      sib.y[i] = Allocate(Placement::kCudaMalloc, y_bytes);
      ref_ys[i] = Allocate(Placement::kCudaMalloc, y_bytes);
      exl3::LinearOperands one{.weights = sib.weights[i],
                               .x = x,
                               .a_had = Allocate(Placement::kCudaMalloc, Bytes16(rows, kK)),
                               .y = ref_ys[i],
                               .output = output,
                               .m = rows};
      const int gemm_limit =
          Checked(launch->GemmCoresident(llmp::format::Codebook::kMcg, kBits, 1, output));
      ASSERT_TRUE(launch->Gemm(one, {.shape = 1, .blocks = std::min(gemm_limit, 16)}).has_value());
    }
    ASSERT_TRUE(launch->SiblingGemm(sib, *plan).has_value());
    Finish(stream_);
    ASSERT_FALSE(launch->faulted());
    for (std::size_t i = 0; i < count; ++i) {
      const std::uint64_t y_bytes = static_cast<std::uint64_t>(rows) *
                                    static_cast<std::uint64_t>(ns[i]) *
                                    static_cast<std::uint64_t>(elem_bytes);
      const auto got = Download(sib.y[i], y_bytes);
      const auto ref = Download(ref_ys[i], y_bytes);
      ASSERT_EQ(got.size(), ref.size());
      if (output == Output::kF32) {
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (std::size_t off = 0; off < got.size(); off += 4) {
          float g = 0.0F;
          float r = 0.0F;
          std::memcpy(&g, got.data() + off, 4);
          std::memcpy(&r, ref.data() + off, 4);
          const double d = static_cast<double>(g) - static_cast<double>(r);
          sum_sq_err += d * d;
          sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
        }
        EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-5)
            << "sibling " << i << " rows=" << rows;
      } else {
        // Different split-K block counts accumulate FP16 MMA tiles in different
        // orders; compare decoded F16 values by NMSE (< 1e-5).
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (std::size_t off = 0; off < got.size(); off += 2) {
          std::uint16_t gb = 0;
          std::uint16_t rb = 0;
          std::memcpy(&gb, got.data() + off, 2);
          std::memcpy(&rb, ref.data() + off, 2);
          const auto to_f32 = [](std::uint16_t h) -> double {
            const int sign = (h >> 15) & 1;
            const int exp = (h >> 10) & 0x1f;
            const int frac = h & 0x3ff;
            double v = 0.0;
            if (exp == 0) {
              v = std::ldexp(static_cast<double>(frac), -24);
            } else if (exp == 31) {
              v = frac == 0 ? 1e30 : 0.0;
            } else {
              v = std::ldexp(static_cast<double>(1024 + frac), exp - 25);
            }
            return sign != 0 ? -v : v;
          };
          const double g = to_f32(gb);
          const double r = to_f32(rb);
          const double d = g - r;
          sum_sq_err += d * d;
          sum_sq_ref += r * r;
        }
        EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-5)
            << "sibling " << i << " rows=" << rows;
      }
    }
  };
  const std::array<int, 3> qkv{1024, 256, 256};
  check_case(qkv, 1, Output::kF32);
  check_case(qkv, 4, Output::kF32);
  check_case(qkv, 4, Output::kF16);
  const std::array<int, 2> gate_up{512, 512};
  check_case(gate_up, 4, Output::kF32);
}

// K = 6 and K = 8 non-cooperative PDL 128-column decode GEMV (single, multi,
// and sibling, M = 1..8, ksplit == 1 and ksplit > 1) matches the cooperative
// M = 9 GEMM/MultiGEMM/SiblingGEMM reference and leaves the shared lock area
// zeroed on exit.
TEST_F(Exl3LinearTest, Gemv128PdlK8SingleAndSiblingMatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const auto capacity = exl3::QueryPackedCapacity(0);
  ASSERT_TRUE(capacity.has_value()) << capacity.error();

  const auto to_f32 = [](std::uint16_t h) -> double {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1f;
    const int frac = h & 0x3ff;
    double v = 0.0;
    if (exp == 0) {
      v = std::ldexp(static_cast<double>(frac), -24);
    } else if (exp == 31) {
      v = frac == 0 ? 1e30 : 0.0;
    } else {
      v = std::ldexp(static_cast<double>(1024 + frac), exp - 25);
    }
    return sign != 0 ? -v : v;
  };

  const auto check_nmse = [&](std::span<const std::byte> got, std::span<const std::byte> ref,
                              Output output, std::string_view label) {
    ASSERT_EQ(got.size(), ref.size()) << label;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    if (output == Output::kF32) {
      for (std::size_t off = 0; off < got.size(); off += 4) {
        float g = 0.0F;
        float r = 0.0F;
        std::memcpy(&g, got.data() + off, 4);
        std::memcpy(&r, ref.data() + off, 4);
        const double d = static_cast<double>(g) - static_cast<double>(r);
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
      }
    } else {
      for (std::size_t off = 0; off < got.size(); off += 2) {
        std::uint16_t gb = 0;
        std::uint16_t rb = 0;
        std::memcpy(&gb, got.data() + off, 2);
        std::memcpy(&rb, ref.data() + off, 2);
        const double g = to_f32(gb);
        const double r = to_f32(rb);
        const double d = g - r;
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
      }
    }
    EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-4) << label;
  };

  constexpr int kRefM = 9;  // > 8: always runs cooperative exl3_gemm/mgemm reference.

  for (const int bits : {8, 6}) {
    for (const Output output : {Output::kF16, Output::kF32}) {
      const std::uint64_t elem_bytes = output == Output::kF32 ? 4ULL : 2ULL;
      // Narrow N (triggers ksplit > 1 on multi-SM GPUs), wide N (ksplit == 1),
      // and K = 4096 at M = 4 (32 KiB sh_A compacted per K-slice).
      for (const std::pair<int, int> shape : std::array<std::pair<int, int>, 4>{
               {{2048, 512}, {512, 2048}, {1024, 12288}, {4096, 2048}}}) {
        const int k = shape.first;
        const int n = shape.second;
        const auto w = Linear(Placement::kCudaMalloc,
                              static_cast<std::uint64_t>(8100 + bits * 100 + k + n), k, n, bits);
        const auto x9_vals = Halves(static_cast<std::size_t>(kRefM * k),
                                    static_cast<std::uint64_t>(13 + bits), 0.5F);
        const std::uint64_t x9 = Upload(Placement::kCudaMalloc, x9_vals);
        const std::uint64_t y9 =
            Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);
        const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRefM, k));
        const int limit =
            Checked(launch->GemmCoresident(llmp::format::Codebook::kMcg, bits, 1, output));
        const exl3::GemmPlan plan{.shape = 1, .blocks = std::min(limit, 16)};
        ASSERT_TRUE(launch->Gemm({w, x9, a_had, y9, output, kRefM}, plan).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto ref9 = Download(y9, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);

        for (const int m : {1, 2, 4, 8}) {
          const std::uint64_t ym =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * elem_bytes);
          ASSERT_TRUE(launch->Gemm({w, x9, a_had, ym, output, m}, plan).has_value());
          Finish(stream_);
          ASSERT_FALSE(launch->faulted());
          const auto got = Download(ym, static_cast<std::uint64_t>(m * n) * elem_bytes);
          check_nmse(got, std::span<const std::byte>(ref9).first(got.size()), output,
                     std::format("K={} single M={} K={} N={} f32={}", bits, m, k, n,
                                 output == Output::kF32));
        }
      }

      // MultiGemm (M = 1 and M = 4, K = 1024, N = 512) vs M = 9 cooperative MultiGemm.
      {
        const int k = 1024;
        const int n = 512;
        const auto w0 =
            Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(8300 + bits), k, n, bits);
        const auto w1 =
            Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(8350 + bits), k, n, bits);
        const auto x9_vals = Halves(static_cast<std::size_t>(kRefM * k),
                                    static_cast<std::uint64_t>(19 + bits), 0.5F);
        const std::uint64_t x9 = Upload(Placement::kCudaMalloc, x9_vals);
        const std::uint64_t y9 = Allocate(
            Placement::kCudaMalloc, 2ULL * static_cast<std::uint64_t>(kRefM * n) * elem_bytes);
        const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, 2ULL * Bytes16(kRefM, k));
        const auto written = exl3::MultiGemmTables(w0, w1);
        const std::uint64_t tables = Upload(
            Placement::kCudaMalloc, std::vector<std::uint64_t>(written.begin(), written.end()));
        const int limit =
            Checked(launch->MultiGemmCoresident(llmp::format::Codebook::kMcg, bits, 1, output));
        const exl3::MultiGemmPlan mplan{
            .shape = 1, .blocks = std::min(limit / 2, 16), .concurrency = 2};
        exl3::MultiLinearOperands mo9{};
        mo9.first = w0;
        mo9.second = w1;
        mo9.trellis_table = tables;
        mo9.suh_table = tables + 16ULL;
        mo9.svh_table = tables + 32ULL;
        mo9.written = written;
        mo9.x = x9;
        mo9.a_had = a_had;
        mo9.y = y9;
        mo9.output = output;
        mo9.m = kRefM;
        const auto m9_res = launch->MultiGemm(mo9, mplan);
        ASSERT_TRUE(m9_res.has_value()) << m9_res.error().detail;
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto ref9 = Download(y9, 2ULL * static_cast<std::uint64_t>(kRefM * n) * elem_bytes);
        const std::size_t ref_mat_bytes = static_cast<std::size_t>(kRefM * n) * elem_bytes;

        for (const int m : {1, 4}) {
          const std::size_t mat_bytes = static_cast<std::size_t>(m * n) * elem_bytes;
          const std::uint64_t ym = Allocate(Placement::kCudaMalloc, 2ULL * mat_bytes);
          exl3::MultiLinearOperands mom = mo9;
          mom.y = ym;
          mom.m = m;
          ASSERT_TRUE(launch->MultiGemm(mom, mplan).has_value());
          Finish(stream_);
          ASSERT_FALSE(launch->faulted());
          const auto got = Download(ym, 2ULL * mat_bytes);
          check_nmse(std::span<const std::byte>(got).first(mat_bytes),
                     std::span<const std::byte>(ref9).first(mat_bytes), output,
                     std::format("K={} multi0 M={} f32={}", bits, m, output == Output::kF32));
          check_nmse(std::span<const std::byte>(got).subspan(mat_bytes, mat_bytes),
                     std::span<const std::byte>(ref9).subspan(ref_mat_bytes, mat_bytes), output,
                     std::format("K={} multi1 M={} f32={}", bits, m, output == Output::kF32));
        }
      }

      // Sibling (M = 1, 2, 4, 8, count = 3, variable widths, K = 2048) vs M = 9 reference.
      const std::array<int, 3> ns{1024, 512, 512};
      const int k = 2048;
      const auto x9_vals =
          Halves(static_cast<std::size_t>(kRefM * k), static_cast<std::uint64_t>(29 + bits), 0.5F);
      const std::uint64_t x9 = Upload(Placement::kCudaMalloc, x9_vals);
      exl3::SiblingLinearOperands sib9{};
      sib9.count = 3;
      sib9.x = x9;
      sib9.a_had = Allocate(Placement::kCudaMalloc, 3ULL * Bytes16(kRefM, k));
      sib9.tables = Allocate(Placement::kCudaMalloc, exl3::kSiblingTablesBytes);
      sib9.output = output;
      sib9.m = kRefM;
      for (std::size_t i = 0; i < 3; ++i) {
        sib9.weights[i] = Linear(Placement::kCudaMalloc,
                                 static_cast<std::uint64_t>(8500 + bits * 10) + i, k, ns[i], bits);
        sib9.y[i] = Allocate(Placement::kCudaMalloc,
                             static_cast<std::uint64_t>(kRefM * ns[i]) * elem_bytes);
      }
      const auto plan9 = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMcg, *capacity, kRefM, k,
                                                  ns, bits, output);
      ASSERT_TRUE(plan9.has_value()) << plan9.error();
      ASSERT_TRUE(launch->SiblingGemm(sib9, *plan9, /*prepare_tables=*/true).has_value());
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      std::array<std::vector<std::byte>, 3> ref_sibs;
      for (std::size_t i = 0; i < 3; ++i) {
        ref_sibs[i] = Download(sib9.y[i], static_cast<std::uint64_t>(kRefM * ns[i]) * elem_bytes);
      }

      for (const int m : {1, 2, 4, 8}) {
        exl3::SiblingLinearOperands sibm = sib9;
        sibm.m = m;
        for (std::size_t i = 0; i < 3; ++i) {
          sibm.y[i] =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * ns[i]) * elem_bytes);
        }
        const auto planm = exl3::DefaultSiblingPlan(llmp::format::Codebook::kMcg, *capacity, m, k,
                                                    ns, bits, output);
        ASSERT_TRUE(planm.has_value()) << planm.error();
        ASSERT_TRUE(launch->SiblingGemm(sibm, *planm, /*prepare_tables=*/true).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        for (std::size_t i = 0; i < 3; ++i) {
          const auto got = Download(sibm.y[i], static_cast<std::uint64_t>(m * ns[i]) * elem_bytes);
          check_nmse(
              got, std::span<const std::byte>(ref_sibs[i]).first(got.size()), output,
              std::format("K={} sibling {} M={} f32={}", bits, i, m, output == Output::kF32));
        }
      }
    }
  }

  // Verify the lock area was returned to all zeros after ksplit > 1 multi-row launches.
  const auto locks_after = Download(launch->locks(), 65536);
  bool all_zero = true;
  for (std::byte b : locks_after) {
    if (b != std::byte{0}) {
      all_zero = false;
      break;
    }
  }
  EXPECT_TRUE(all_zero) << "locks_ must be restored to zero after ksplit > 1 PDL GEMV";
}

// Fused MoE coop Kernel A with fused_gu and ksplit_a > 1 (bsz = 1, topk = 8,
// Hi = 2048, I = 1024 -> base_a_fused = 64 > 48 sms, triggering fused_gu + ksplit_a > 1)
// and multi-token overlapping expert runs (bsz = 2 -> base_a_fused = 128) matches a per-expert
// Gemm + host SiLU reference for both register (K = 4) and staged (K = 6) bitrates.
TEST_F(Exl3LinearTest, MoeCoopFusedGuKsplitMatchesReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr int kExperts = 10;
  constexpr int kTopk = 8;
  constexpr int kHi = 2048;
  constexpr int kI = 1024;
  constexpr int kSlotsMax = 64;

  for (const int bits : {4, 6}) {
    std::vector<exl3::Weights> g_w(static_cast<std::size_t>(kExperts));
    std::vector<exl3::Weights> u_w(static_cast<std::size_t>(kExperts));
    std::vector<exl3::Weights> d_w(static_cast<std::size_t>(kExperts));
    for (int e = 0; e < kExperts; ++e) {
      const auto ei = static_cast<std::size_t>(e);
      g_w[ei] = Linear(Placement::kCudaMalloc,
                       static_cast<std::uint64_t>(9100 + bits * 100 + e * 3 + 0), kHi, kI, bits);
      u_w[ei] = Linear(Placement::kCudaMalloc,
                       static_cast<std::uint64_t>(9100 + bits * 100 + e * 3 + 1), kHi, kI, bits);
      d_w[ei] = Linear(Placement::kCudaMalloc,
                       static_cast<std::uint64_t>(9100 + bits * 100 + e * 3 + 2), kI, kHi, bits);
    }

    // Pack per-expert weights into contiguous strided arrays for MoeCoopOperands.
    const auto pack_strided = [&](const std::vector<exl3::Weights>& ws, int k_dim, int n_dim, int b,
                                  std::uint64_t& t_base, std::uint64_t& t_pitch,
                                  std::uint64_t& suh_base, std::uint64_t& suh_pitch,
                                  std::uint64_t& svh_base, std::uint64_t& svh_pitch) {
      t_pitch = ((static_cast<std::uint64_t>(k_dim / 16) * static_cast<std::uint64_t>(n_dim / 16) *
                  static_cast<std::uint64_t>(16 * b) * 2ULL) +
                 255ULL) &
                ~255ULL;
      suh_pitch = ((static_cast<std::uint64_t>(k_dim) * 2ULL) + 255ULL) & ~255ULL;
      svh_pitch = ((static_cast<std::uint64_t>(n_dim) * 2ULL) + 255ULL) & ~255ULL;
      const std::uint64_t t_bytes = static_cast<std::uint64_t>(k_dim / 16) *
                                    static_cast<std::uint64_t>(n_dim / 16) *
                                    static_cast<std::uint64_t>(16 * b) * 2ULL;
      t_base = Allocate(Placement::kCudaMalloc, t_pitch * static_cast<std::uint64_t>(kExperts));
      suh_base = Allocate(Placement::kCudaMalloc, suh_pitch * static_cast<std::uint64_t>(kExperts));
      svh_base = Allocate(Placement::kCudaMalloc, svh_pitch * static_cast<std::uint64_t>(kExperts));
      for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(t_base + e * t_pitch),  // NOLINT
                             reinterpret_cast<const void*>(ws[e].trellis),   // NOLINT
                             t_bytes, cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(suh_base + e * suh_pitch),  // NOLINT
                             reinterpret_cast<const void*>(ws[e].suh),           // NOLINT
                             static_cast<std::uint64_t>(k_dim) * 2ULL, cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(svh_base + e * svh_pitch),  // NOLINT
                             reinterpret_cast<const void*>(ws[e].svh),           // NOLINT
                             static_cast<std::uint64_t>(n_dim) * 2ULL, cudaMemcpyDeviceToDevice),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    std::array<std::uint64_t, 3> t_base{}, t_pitch{}, suh_base{}, suh_pitch{}, svh_base{},
        svh_pitch{};
    pack_strided(g_w, kHi, kI, bits, t_base[0], t_pitch[0], suh_base[0], suh_pitch[0], svh_base[0],
                 svh_pitch[0]);
    pack_strided(u_w, kHi, kI, bits, t_base[1], t_pitch[1], suh_base[1], suh_pitch[1], svh_base[1],
                 svh_pitch[1]);
    pack_strided(d_w, kI, kHi, bits, t_base[2], t_pitch[2], suh_base[2], suh_pitch[2], svh_base[2],
                 svh_pitch[2]);

    for (const int tokens : {1, 2}) {
      const auto x_vals = Halves(static_cast<std::size_t>(tokens * kHi),
                                 static_cast<std::uint64_t>(53 + bits + tokens), 0.25F);
      const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
      // Token 0 selects experts 0..7; token 1 overlaps experts 0..5 + 8..9.
      std::vector<std::int32_t> sel(static_cast<std::size_t>(tokens * kTopk));
      std::vector<float> rw(static_cast<std::size_t>(tokens * kTopk));
      for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < kTopk; ++k) {
          sel[static_cast<std::size_t>(t * kTopk + k)] = (t == 0) ? k : (k < 6 ? k : k + 2);
          rw[static_cast<std::size_t>(t * kTopk + k)] = 0.05F + 0.02F * static_cast<float>(k + t);
        }
      }
      const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, sel);
      const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);
      const std::uint64_t sel_scratch =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
      const std::uint64_t rw_scratch =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
      const std::uint64_t y_dev =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
      const std::uint64_t tables =
          Allocate(Placement::kCudaMalloc, 12ULL * static_cast<std::uint64_t>(kExperts) * 8ULL);
      const std::uint64_t had_g =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
      const std::uint64_t had_u =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
      const std::uint64_t gu_g =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
      const std::uint64_t gu_u =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
      const std::uint64_t act_out =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 2ULL);
      const std::uint64_t d_out =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 4ULL);
      const std::uint64_t ctr_bytes =
          static_cast<std::uint64_t>(kSlotsMax * (kI / 128) + tokens * (kHi / 128) + 2 +
                                     (kSlotsMax + 1) + kSlotsMax) *
          4ULL;
      const std::uint64_t ctr = Allocate(Placement::kCudaMalloc, ctr_bytes);

      exl3::MoeCoopOperands o{};
      o.codebook = llmp::format::Codebook::kMcg;
      o.bits_gu = bits;
      o.bits_d = bits;
      o.experts = kExperts;
      o.used = kTopk;
      o.tokens = tokens;
      o.width = kHi;
      o.hidden = kI;
      o.slots_max = kSlotsMax;
      o.act = 0;  // SiLU
      o.x = x_dev;
      o.ids = ids_dev;
      o.ids_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
      o.weights = weights_dev;
      o.weights_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
      o.sel = sel_scratch;
      o.rw = rw_scratch;
      o.y = y_dev;
      for (std::size_t p = 0; p < 3; ++p) {
        o.trellis[p] = t_base[p];
        o.trellis_pitch[p] = t_pitch[p];
        o.suh[p] = suh_base[p];
        o.suh_pitch[p] = suh_pitch[p];
        o.svh[p] = svh_base[p];
        o.svh_pitch[p] = svh_pitch[p];
      }
      o.tables = tables;
      o.had_g = had_g;
      o.had_u = had_u;
      o.gu_g = gu_g;
      o.gu_u = gu_u;
      o.act_out = act_out;
      o.d_out = d_out;
      o.ctr = ctr;
      o.ctr_bytes = ctr_bytes;
      const auto prep_res = exl3::LaunchContext::PrepareMoeCoop(o);
      ASSERT_TRUE(prep_res.has_value()) << prep_res.error().detail;
      const auto run_res = launch->MoeCoop(o);
      ASSERT_TRUE(run_res.has_value()) << run_res.error().detail;
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto got_bytes = Download(y_dev, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
      std::vector<float> got(static_cast<std::size_t>(tokens * kHi));
      std::memcpy(got.data(), got_bytes.data(), got_bytes.size());

      // Independent reference via per-expert LaunchContext::Gemm + host SiLU.
      const int limit =
          Checked(launch->GemmCoresident(llmp::format::Codebook::kMcg, bits, 1, Output::kF32));
      const exl3::GemmPlan gplan{.shape = 1, .blocks = std::min(limit, 16)};
      const std::uint64_t ref_ahad = Allocate(Placement::kCudaMalloc, Bytes16(1, kHi));
      const std::uint64_t ref_g =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
      const std::uint64_t ref_u =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
      const std::uint64_t ref_d =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kHi) * 4ULL);
      std::vector<float> ref(static_cast<std::size_t>(tokens * kHi), 0.0F);
      for (int t = 0; t < tokens; ++t) {
        const std::uint64_t xt = x_dev + static_cast<std::uint64_t>(t * kHi) * 2ULL;
        for (int k = 0; k < kTopk; ++k) {
          const auto ei = static_cast<std::size_t>(sel[static_cast<std::size_t>(t * kTopk + k)]);
          const float w = rw[static_cast<std::size_t>(t * kTopk + k)];
          ASSERT_TRUE(
              launch->Gemm({g_w[ei], xt, ref_ahad, ref_g, Output::kF32, 1}, gplan).has_value());
          ASSERT_TRUE(
              launch->Gemm({u_w[ei], xt, ref_ahad, ref_u, Output::kF32, 1}, gplan).has_value());
          Finish(stream_);
          const auto gb = Download(ref_g, static_cast<std::uint64_t>(kI) * 4ULL);
          const auto ub = Download(ref_u, static_cast<std::uint64_t>(kI) * 4ULL);
          std::vector<__half> act_h(static_cast<std::size_t>(kI));
          for (int i = 0; i < kI; ++i) {
            float gv = 0.0F;
            float uv = 0.0F;
            std::memcpy(&gv, gb.data() + static_cast<std::size_t>(i) * 4U, 4);
            std::memcpy(&uv, ub.data() + static_cast<std::size_t>(i) * 4U, 4);
            const float silu = gv / (1.0F + std::exp(-gv));
            act_h[static_cast<std::size_t>(i)] = __float2half_rn(silu * uv);
          }
          const std::uint64_t act_dev = Upload(Placement::kCudaMalloc, act_h);
          ASSERT_TRUE(launch->Gemm({d_w[ei], act_dev, ref_ahad, ref_d, Output::kF32, 1}, gplan)
                          .has_value());
          Finish(stream_);
          const auto db = Download(ref_d, static_cast<std::uint64_t>(kHi) * 4ULL);
          for (int i = 0; i < kHi; ++i) {
            float dv = 0.0F;
            std::memcpy(&dv, db.data() + static_cast<std::size_t>(i) * 4U, 4);
            ref[static_cast<std::size_t>(t * kHi + i)] += w * dv;
          }
        }
      }

      double sum_sq_err = 0.0;
      double sum_sq_ref = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
      }
      EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3)
          << std::format("MoeCoop fused_gu ksplit bits={} tokens={}", bits, tokens);
    }
  }
}

// 5-bpw and 6-bpw mul1 non-coop PDL 128-column GEMV (M = 1, 2, 4, 8; single,
// multi and sibling; F16 and F32 output) match cooperative M = 9 GEMM/MultiGEMM/
// SiblingGEMM reference and leave locks_ zeroed.
TEST_F(Exl3LinearTest, Gemv128PdlK5AndK6Mul1MatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const auto capacity = exl3::QueryPackedCapacity(0);
  ASSERT_TRUE(capacity.has_value()) << capacity.error();

  const auto to_f32 = [](std::uint16_t h) -> double {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 0x1f;
    const int frac = h & 0x3ff;
    double v = 0.0;
    if (exp == 0) {
      v = std::ldexp(static_cast<double>(frac), -24);
    } else if (exp == 31) {
      v = frac == 0 ? 1e30 : 0.0;
    } else {
      v = std::ldexp(static_cast<double>(1024 + frac), exp - 25);
    }
    return sign != 0 ? -v : v;
  };

  const auto check_nmse = [&](std::span<const std::byte> got, std::span<const std::byte> ref,
                              Output output, std::string_view label) {
    ASSERT_EQ(got.size(), ref.size()) << label;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    if (output == Output::kF32) {
      for (std::size_t off = 0; off < got.size(); off += 4) {
        float g = 0.0F;
        float r = 0.0F;
        std::memcpy(&g, got.data() + off, 4);
        std::memcpy(&r, ref.data() + off, 4);
        const double d = static_cast<double>(g) - static_cast<double>(r);
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
      }
    } else {
      for (std::size_t off = 0; off < got.size(); off += 2) {
        std::uint16_t gb = 0;
        std::uint16_t rb = 0;
        std::memcpy(&gb, got.data() + off, 2);
        std::memcpy(&rb, ref.data() + off, 2);
        const double d = to_f32(gb) - to_f32(rb);
        const double r = to_f32(rb);
        sum_sq_err += d * d;
        sum_sq_ref += r * r;
      }
    }
    EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-4) << label;
  };

  constexpr int kRefM = 33;
  constexpr auto kCb = llmp::format::Codebook::kMul1;

  for (const int bits : {5, 6}) {
    for (const Output output : {Output::kF16, Output::kF32}) {
      const std::uint64_t elem_bytes = output == Output::kF32 ? 4ULL : 2ULL;
      for (const std::pair<int, int> shape :
           std::array<std::pair<int, int>, 3>{{{2048, 512}, {1536, 4096}, {4096, 2048}}}) {
        const int k = shape.first;
        const int n = shape.second;
        const auto w =
            Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(7100 + bits * 100 + k + n), k,
                   n, bits, kCb);
        const auto x9_vals = Halves(static_cast<std::size_t>(kRefM * k),
                                    static_cast<std::uint64_t>(31 + bits), 0.5F);
        const std::uint64_t x9 = Upload(Placement::kCudaMalloc, x9_vals);
        const std::uint64_t y9 =
            Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);
        const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRefM, k));
        const int limit = Checked(launch->GemmCoresident(kCb, bits, 1, output));
        const exl3::GemmPlan plan{.shape = 1, .blocks = std::min(limit, 16)};
        ASSERT_TRUE(launch->Gemm({w, x9, a_had, y9, output, kRefM}, plan).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto ref9 = Download(y9, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);

        for (const int m : {1, 2, 4, 8, 16, 32}) {
          const std::uint64_t ym =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * elem_bytes);
          ASSERT_TRUE(launch->Gemm({w, x9, a_had, ym, output, m}, plan).has_value());
          Finish(stream_);
          ASSERT_FALSE(launch->faulted());
          const auto got = Download(ym, static_cast<std::uint64_t>(m * n) * elem_bytes);
          check_nmse(got, std::span<const std::byte>(ref9).first(got.size()), output,
                     std::format("mul1 K={} single M={} K={} N={} f32={}", bits, m, k, n,
                                 output == Output::kF32));
        }
      }

      // Sibling (M = 1, 2, 4, 8, 16, count = 3, K = 2048) vs cooperative M = 33 reference.
      const std::array<int, 3> ns{1024, 512, 512};
      const int k = 2048;
      const auto x9_vals =
          Halves(static_cast<std::size_t>(kRefM * k), static_cast<std::uint64_t>(41 + bits), 0.5F);
      const std::uint64_t x9 = Upload(Placement::kCudaMalloc, x9_vals);
      exl3::SiblingLinearOperands sib9{};
      sib9.count = 3;
      sib9.x = x9;
      sib9.a_had = Allocate(Placement::kCudaMalloc, 3ULL * Bytes16(kRefM, k));
      sib9.tables = Allocate(Placement::kCudaMalloc, exl3::kSiblingTablesBytes);
      sib9.output = output;
      sib9.m = 16;
      const int limit = Checked(launch->GemmCoresident(kCb, bits, 1, output));
      const exl3::GemmPlan gplan{.shape = 1, .blocks = std::min(limit, 16)};
      std::array<std::vector<std::byte>, 3> ref_sibs;
      for (std::size_t i = 0; i < 3; ++i) {
        sib9.weights[i] =
            Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(7500 + bits * 10) + i, k,
                   ns[i], bits, kCb);
        const std::uint64_t y_ref = Allocate(
            Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * ns[i]) * elem_bytes);
        ASSERT_TRUE(launch->Gemm({sib9.weights[i], x9, sib9.a_had, y_ref, output, kRefM}, gplan)
                        .has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        ref_sibs[i] = Download(y_ref, static_cast<std::uint64_t>(kRefM * ns[i]) * elem_bytes);
      }

      for (const int m : {1, 2, 4, 8, 16, 32}) {
        exl3::SiblingLinearOperands sibm = sib9;
        sibm.m = m;
        for (std::size_t i = 0; i < 3; ++i) {
          sibm.y[i] =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * ns[i]) * elem_bytes);
        }
        const auto planm = exl3::DefaultSiblingPlan(kCb, *capacity, m, k, ns, bits, output);
        ASSERT_TRUE(planm.has_value()) << planm.error();
        ASSERT_TRUE(launch->SiblingGemm(sibm, *planm, /*prepare_tables=*/true).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        for (std::size_t i = 0; i < 3; ++i) {
          const auto got = Download(sibm.y[i], static_cast<std::uint64_t>(m * ns[i]) * elem_bytes);
          check_nmse(
              got, std::span<const std::byte>(ref_sibs[i]).first(got.size()), output,
              std::format("mul1 K={} sibling {} M={} f32={}", bits, i, m, output == Output::kF32));
        }
      }
    }
  }

  const auto locks_after = Download(launch->locks(), 65536);
  for (std::byte b : locks_after) {
    ASSERT_EQ(b, std::byte{0}) << "locks_ must be restored to zero after K=5/6 PDL GEMV";
  }
}

// 2.5-bpw mul1 MoE (MoeCoop decode and pure-fused MoeFused prefill; heavy-expert
// tier is covered in exl3_selected_test.cc) with kSwiGluClamp (act = 6,
// act_limit = 10.0) matches an exact per-expert FP32 reference
// silu(min(gate, limit)) * clamp(up, -limit, limit), including large positive
// (> 10) and negative (< -10) gate/up values to verify asymmetric clamping.
TEST_F(Exl3LinearTest, MoeCoopAndFusedHalfBitSwiGluClampMatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr auto kCb = llmp::format::Codebook::kMul1;
  constexpr int kHalfBits = 2;
  constexpr bool kHalfBit = true;
  constexpr int kAct = 6;  // kSwiGluClamp
  constexpr float kLimit = 10.0F;

  // Verify PrepareMoeCoop instantiates 2.5-bpw mul1 cleanly at GLM-5.3-Flash
  // dimensions (n_experts=288, top_k=8, hidden=2048, width=4096).
  {
    exl3::MoeCoopOperands prep_coop{};
    prep_coop.codebook = kCb;
    prep_coop.bits_gu = kHalfBits;
    prep_coop.bits_d = kHalfBits;
    prep_coop.half_gu = kHalfBit;
    prep_coop.half_d = kHalfBit;
    prep_coop.experts = 288;
    prep_coop.used = 8;
    prep_coop.tokens = 1;
    prep_coop.width = 4096;
    prep_coop.hidden = 2048;
    prep_coop.slots_max = 64;
    prep_coop.act = kAct;
    prep_coop.act_limit = kLimit;
    std::uint64_t addr = 1ULL << 32;
    const auto take = [&](std::uint64_t bytes) {
      addr = (addr + 255ULL) & ~255ULL;
      const std::uint64_t out = addr;
      addr += bytes;
      return out;
    };
    const std::uint64_t t_bytes = exl3::TrellisBytes(
        {.k = 4096, .n = 2048, .bits = kHalfBits, .codebook = kCb, .half_bit = true});
    const std::uint64_t t_pitch = (t_bytes + 255ULL) & ~255ULL;
    for (int p = 0; p < 3; ++p) {
      const std::uint64_t k_dim = p == 2 ? 2048ULL : 4096ULL;
      const std::uint64_t n_dim = p == 2 ? 4096ULL : 2048ULL;
      prep_coop.trellis_pitch[p] = t_pitch;
      prep_coop.trellis[p] = take(t_pitch * 288ULL);
      prep_coop.suh_pitch[p] = k_dim * 2ULL;
      prep_coop.suh[p] = take(prep_coop.suh_pitch[p] * 288ULL);
      prep_coop.svh_pitch[p] = n_dim * 2ULL;
      prep_coop.svh[p] = take(prep_coop.svh_pitch[p] * 288ULL);
    }
    prep_coop.x = take(4096ULL * 2ULL);
    prep_coop.ids = take(8ULL * 4ULL);
    prep_coop.ids_stride = 8ULL * 4ULL;
    prep_coop.weights = take(8ULL * 4ULL);
    prep_coop.weights_stride = 8ULL * 4ULL;
    prep_coop.y = take(4096ULL * 4ULL);
    prep_coop.tables = take(12ULL * 288ULL * 8ULL);
    prep_coop.sel = take(8ULL * 4ULL);
    prep_coop.rw = take(8ULL * 4ULL);
    prep_coop.had_g = take(64ULL * 4096ULL * 2ULL);
    prep_coop.had_u = take(64ULL * 4096ULL * 2ULL);
    prep_coop.gu_g = take(64ULL * 2048ULL * 4ULL);
    prep_coop.gu_u = take(64ULL * 2048ULL * 4ULL);
    prep_coop.act_out = take(64ULL * 2048ULL * 2ULL);
    prep_coop.d_out = take(64ULL * 4096ULL * 4ULL);
    prep_coop.ctr_bytes =
        static_cast<std::uint64_t>(64 * (2048 / 128) + 1 * (4096 / 128) + 2 + 65 + 64) * 4ULL;
    prep_coop.ctr = take(prep_coop.ctr_bytes);
    const auto coop_prep = exl3::LaunchContext::PrepareMoeCoop(prep_coop);
    ASSERT_TRUE(coop_prep.has_value()) << coop_prep.error().detail;
  }

  constexpr int kExperts = 10;
  constexpr int kTopk = 8;
  constexpr int kHi = 512;
  constexpr int kI = 256;
  constexpr int kSlotsMax = 64;

  std::vector<exl3::Weights> g_w(static_cast<std::size_t>(kExperts));
  std::vector<exl3::Weights> u_w(static_cast<std::size_t>(kExperts));
  std::vector<exl3::Weights> d_w(static_cast<std::size_t>(kExperts));
  for (int e = 0; e < kExperts; ++e) {
    const auto ei = static_cast<std::size_t>(e);
    g_w[ei] = Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9800 + e * 3 + 0), kHi, kI,
                     kHalfBits, kCb, kHalfBit);
    u_w[ei] = Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9800 + e * 3 + 1), kHi, kI,
                     kHalfBits, kCb, kHalfBit);
    d_w[ei] = Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9800 + e * 3 + 2), kI, kHi,
                     kHalfBits, kCb, kHalfBit);
  }

  const auto pack_strided = [&](const std::vector<exl3::Weights>& ws, int k_dim, int n_dim,
                                std::uint64_t& t_base, std::uint64_t& t_pitch,
                                std::uint64_t& suh_base, std::uint64_t& suh_pitch,
                                std::uint64_t& svh_base, std::uint64_t& svh_pitch) {
    const std::uint64_t t_bytes = exl3::TrellisBytes(ws[0]);
    t_pitch = (t_bytes + 255ULL) & ~255ULL;
    suh_pitch = ((static_cast<std::uint64_t>(k_dim) * 2ULL) + 255ULL) & ~255ULL;
    svh_pitch = ((static_cast<std::uint64_t>(n_dim) * 2ULL) + 255ULL) & ~255ULL;
    t_base = Allocate(Placement::kCudaMalloc, t_pitch * static_cast<std::uint64_t>(kExperts));
    suh_base = Allocate(Placement::kCudaMalloc, suh_pitch * static_cast<std::uint64_t>(kExperts));
    svh_base = Allocate(Placement::kCudaMalloc, svh_pitch * static_cast<std::uint64_t>(kExperts));
    for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(t_base + e * t_pitch),  // NOLINT
                           reinterpret_cast<const void*>(ws[e].trellis),   // NOLINT
                           t_bytes, cudaMemcpyDeviceToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(suh_base + e * suh_pitch),  // NOLINT
                           reinterpret_cast<const void*>(ws[e].suh),           // NOLINT
                           static_cast<std::uint64_t>(k_dim) * 2ULL, cudaMemcpyDeviceToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(svh_base + e * svh_pitch),  // NOLINT
                           reinterpret_cast<const void*>(ws[e].svh),           // NOLINT
                           static_cast<std::uint64_t>(n_dim) * 2ULL, cudaMemcpyDeviceToDevice),
                cudaSuccess);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  };

  std::array<std::uint64_t, 3> t_base{}, t_pitch{}, suh_base{}, suh_pitch{}, svh_base{},
      svh_pitch{};
  pack_strided(g_w, kHi, kI, t_base[0], t_pitch[0], suh_base[0], suh_pitch[0], svh_base[0],
               svh_pitch[0]);
  pack_strided(u_w, kHi, kI, t_base[1], t_pitch[1], suh_base[1], suh_pitch[1], svh_base[1],
               svh_pitch[1]);
  pack_strided(d_w, kI, kHi, t_base[2], t_pitch[2], suh_base[2], suh_pitch[2], svh_base[2],
               svh_pitch[2]);

  const int g_limit = Checked(launch->GemmCoresident(kCb, kHalfBits, 1, Output::kF32, kHalfBit));
  const exl3::GemmPlan gplan{.shape = 1, .blocks = std::min(g_limit, 16)};
  const std::uint64_t ref_ahad = Allocate(Placement::kCudaMalloc, Bytes16(1, kHi));
  const std::uint64_t ref_g =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
  const std::uint64_t ref_u =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
  const std::uint64_t ref_d =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kHi) * 4ULL);

  const auto compute_ref = [&](std::uint64_t x_dev, int tokens,
                               const std::vector<std::int32_t>& sel, const std::vector<float>& rw,
                               bool& saw_g_hi, bool& saw_g_lo, bool& saw_u_hi, bool& saw_u_lo) {
    std::vector<float> ref(static_cast<std::size_t>(tokens * kHi), 0.0F);
    for (int t = 0; t < tokens; ++t) {
      const std::uint64_t xt = x_dev + static_cast<std::uint64_t>(t * kHi) * 2ULL;
      for (int k = 0; k < kTopk; ++k) {
        const auto ei = static_cast<std::size_t>(sel[static_cast<std::size_t>(t * kTopk + k)]);
        const float w = rw[static_cast<std::size_t>(t * kTopk + k)];
        EXPECT_TRUE(
            launch->Gemm({g_w[ei], xt, ref_ahad, ref_g, Output::kF32, 1}, gplan).has_value());
        EXPECT_TRUE(
            launch->Gemm({u_w[ei], xt, ref_ahad, ref_u, Output::kF32, 1}, gplan).has_value());
        Finish(stream_);
        const auto gb = Download(ref_g, static_cast<std::uint64_t>(kI) * 4ULL);
        const auto ub = Download(ref_u, static_cast<std::uint64_t>(kI) * 4ULL);
        std::vector<__half> act_h(static_cast<std::size_t>(kI));
        for (int i = 0; i < kI; ++i) {
          float gv = 0.0F;
          float uv = 0.0F;
          std::memcpy(&gv, gb.data() + static_cast<std::size_t>(i) * 4U, 4);
          std::memcpy(&uv, ub.data() + static_cast<std::size_t>(i) * 4U, 4);
          if (gv > kLimit) saw_g_hi = true;
          if (gv < -kLimit) saw_g_lo = true;
          if (uv > kLimit) saw_u_hi = true;
          if (uv < -kLimit) saw_u_lo = true;
          const float gc = std::min(gv, kLimit);
          const float uc = std::clamp(uv, -kLimit, kLimit);
          const float silu = gc / (1.0F + std::exp(-gc));
          act_h[static_cast<std::size_t>(i)] = __float2half_rn(silu * uc);
        }
        const std::uint64_t act_dev = Upload(Placement::kCudaMalloc, act_h);
        EXPECT_TRUE(
            launch->Gemm({d_w[ei], act_dev, ref_ahad, ref_d, Output::kF32, 1}, gplan).has_value());
        Finish(stream_);
        const auto db = Download(ref_d, static_cast<std::uint64_t>(kHi) * 4ULL);
        for (int i = 0; i < kHi; ++i) {
          float dv = 0.0F;
          std::memcpy(&dv, db.data() + static_cast<std::size_t>(i) * 4U, 4);
          ref[static_cast<std::size_t>(t * kHi + i)] += w * dv;
        }
      }
    }
    return ref;
  };

  // 1. MoeCoop (decode, tokens = 1, 2, and 6) with large x so gate/up span < -10 and > +10.
  //    tokens = 6 routes all 6 tokens onto shared experts 0..5, exercising rows 5-6 in the
  //    4-warp (CTA_WK = 4) epilogue loop.
  for (const int tokens : {1, 2, 6}) {
    const auto x_vals = Halves(static_cast<std::size_t>(tokens * kHi),
                               static_cast<std::uint64_t>(71 + tokens), 40.0F);
    const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
    std::vector<std::int32_t> sel(static_cast<std::size_t>(tokens * kTopk));
    std::vector<float> rw(static_cast<std::size_t>(tokens * kTopk));
    for (int t = 0; t < tokens; ++t) {
      for (int k = 0; k < kTopk; ++k) {
        sel[static_cast<std::size_t>(t * kTopk + k)] = (t == 0) ? k : (k < 6 ? k : k + 2);
        rw[static_cast<std::size_t>(t * kTopk + k)] = 0.05F + 0.02F * static_cast<float>(k + t);
      }
    }
    const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, sel);
    const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);
    const std::uint64_t y_dev =
        Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
    const std::uint64_t ctr_bytes =
        static_cast<std::uint64_t>(kSlotsMax * (kI / 128) + tokens * (kHi / 128) + 2 +
                                   (kSlotsMax + 1) + kSlotsMax) *
        4ULL;

    exl3::MoeCoopOperands o{};
    o.codebook = kCb;
    o.bits_gu = kHalfBits;
    o.bits_d = kHalfBits;
    o.half_gu = kHalfBit;
    o.half_d = kHalfBit;
    o.experts = kExperts;
    o.used = kTopk;
    o.tokens = tokens;
    o.width = kHi;
    o.hidden = kI;
    o.slots_max = kSlotsMax;
    o.act = kAct;
    o.act_limit = kLimit;
    o.x = x_dev;
    o.ids = ids_dev;
    o.ids_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
    o.weights = weights_dev;
    o.weights_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
    o.sel = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
    o.rw = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
    o.y = y_dev;
    for (std::size_t p = 0; p < 3; ++p) {
      o.trellis[p] = t_base[p];
      o.trellis_pitch[p] = t_pitch[p];
      o.suh[p] = suh_base[p];
      o.suh_pitch[p] = suh_pitch[p];
      o.svh[p] = svh_base[p];
      o.svh_pitch[p] = svh_pitch[p];
    }
    o.tables =
        Allocate(Placement::kCudaMalloc, 12ULL * static_cast<std::uint64_t>(kExperts) * 8ULL);
    o.had_g = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
    o.had_u = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
    o.gu_g = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
    o.gu_u = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
    o.act_out = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 2ULL);
    o.d_out = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 4ULL);
    o.ctr = Allocate(Placement::kCudaMalloc, ctr_bytes);
    o.ctr_bytes = ctr_bytes;

    ASSERT_TRUE(exl3::LaunchContext::PrepareMoeCoop(o).has_value());
    const auto run_res = launch->MoeCoop(o);
    ASSERT_TRUE(run_res.has_value()) << run_res.error().detail;
    Finish(stream_);
    ASSERT_FALSE(launch->faulted());
    const auto got_bytes = Download(y_dev, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
    std::vector<float> got(static_cast<std::size_t>(tokens * kHi));
    std::memcpy(got.data(), got_bytes.data(), got_bytes.size());

    bool saw_g_hi = false, saw_g_lo = false, saw_u_hi = false, saw_u_lo = false;
    const auto ref = compute_ref(x_dev, tokens, sel, rw, saw_g_hi, saw_g_lo, saw_u_hi, saw_u_lo);
    ASSERT_TRUE(saw_g_hi && saw_g_lo && saw_u_hi && saw_u_lo)
        << "test inputs must exercise both > +limit and < -limit for gate and up";

    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      sum_sq_err += d * d;
      sum_sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3)
        << std::format("MoeCoop 2.5bpw mul1 kSwiGluClamp tokens={}", tokens);
  }

  // 2. MoeFused (prefill, tokens = 16, pure-fused heavy_rows = 0).
  {
    constexpr int kTokens = 16;
    constexpr int kAssignments = kTokens * kTopk;
    const auto x_vals =
        Halves(static_cast<std::size_t>(kTokens * kHi), static_cast<std::uint64_t>(99), 40.0F);
    const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
    std::vector<std::int32_t> sel(static_cast<std::size_t>(kAssignments));
    std::vector<float> rw(static_cast<std::size_t>(kAssignments));
    for (int t = 0; t < kTokens; ++t) {
      for (int k = 0; k < kTopk; ++k) {
        sel[static_cast<std::size_t>(t * kTopk + k)] = (t + k) % kExperts;
        rw[static_cast<std::size_t>(t * kTopk + k)] = 0.05F + 0.01F * static_cast<float>(k);
      }
    }
    const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, sel);
    const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);

    bool saw_g_hi = false, saw_g_lo = false, saw_u_hi = false, saw_u_lo = false;
    const auto ref = compute_ref(x_dev, kTokens, sel, rw, saw_g_hi, saw_g_lo, saw_u_hi, saw_u_lo);
    ASSERT_TRUE(saw_g_hi && saw_g_lo && saw_u_hi && saw_u_lo);

    constexpr int groups = 2;
    {
      const std::uint64_t y_dev =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kTokens * kHi) * 4ULL);
      exl3::MoeFusedOperands o{};
      o.codebook = kCb;
      o.bits_gu = kHalfBits;
      o.bits_d = kHalfBits;
      o.half_gu = kHalfBit;
      o.half_d = kHalfBit;
      o.experts = kExperts;
      o.used = kTopk;
      o.tokens = kTokens;
      o.width = kHi;
      o.hidden = kI;
      o.act = kAct;
      o.act_limit = kLimit;
      o.x = x_dev;
      o.ids = ids_dev;
      o.ids_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
      o.weights = weights_dev;
      o.weights_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
      o.y = y_dev;
      for (std::size_t p = 0; p < 3; ++p) {
        o.trellis[p] = t_base[p];
        o.trellis_pitch[p] = t_pitch[p];
        o.suh[p] = suh_base[p];
        o.suh_pitch[p] = suh_pitch[p];
        o.svh[p] = svh_base[p];
        o.svh_pitch[p] = svh_pitch[p];
      }
      o.groups = groups;
      o.rows_max = exl3::kMoeFusedRows;
      o.heavy_rows = 0;
      o.tables =
          Allocate(Placement::kCudaMalloc, 9ULL * static_cast<std::uint64_t>(kExperts) * 8ULL);
      o.count = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kExperts + 1) * 8ULL);
      o.slot_base = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kExperts) * 8ULL);
      o.token_sorted =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) * 8ULL);
      o.weight_sorted =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) * 2ULL);
      o.slot_of = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) * 4ULL);
      o.order = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kExperts) * 4ULL);
      o.state_g = Allocate(Placement::kCudaMalloc,
                           static_cast<std::uint64_t>(groups) * exl3::kMoeFusedRows * kHi * 2ULL);
      o.state_u = Allocate(Placement::kCudaMalloc,
                           static_cast<std::uint64_t>(groups) * exl3::kMoeFusedRows * kHi * 2ULL);
      o.interm_g = Allocate(Placement::kCudaMalloc,
                            static_cast<std::uint64_t>(groups) * exl3::kMoeFusedRows * kI * 2ULL);
      o.interm_u = Allocate(Placement::kCudaMalloc,
                            static_cast<std::uint64_t>(groups) * exl3::kMoeFusedRows * kI * 2ULL);
      o.slots =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) * kHi * 2ULL);

      const auto prep_res = launch->PrepareMoeFused(o);
      ASSERT_TRUE(prep_res.has_value()) << prep_res.error().detail;
      const auto run_res = launch->MoeFused(o);
      ASSERT_TRUE(run_res.has_value()) << run_res.error().detail;
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto got_bytes = Download(y_dev, static_cast<std::uint64_t>(kTokens * kHi) * 4ULL);
      std::vector<float> got(static_cast<std::size_t>(kTokens * kHi));
      std::memcpy(got.data(), got_bytes.data(), got_bytes.size());

      double sum_sq_err = 0.0;
      double sum_sq_ref = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
      }
      EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3)
          << "MoeFused 2.5bpw mul1 kSwiGluClamp (fallback path)";

      // Verify the single-wave 64-row PromptMoE path against the same reference.
      o.prompt_item_cap = exl3::MoeFusedPromptItemCap(kTokens, kTopk, kExperts);
      o.prompt_xgu =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) * 2ULL *
                                               static_cast<std::uint64_t>(kHi) * 2ULL);
      o.prompt_xd = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kAssignments) *
                                                         static_cast<std::uint64_t>(kI) * 2ULL);
      o.prompt_items =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(o.prompt_item_cap) * 16ULL);
      o.prompt_waves = Allocate(Placement::kCudaMalloc, 256ULL);
      o.prompt_counts = Allocate(Placement::kCudaMalloc, 256ULL);
      ASSERT_TRUE(launch->PrepareMoeFused(o).has_value());
      ASSERT_TRUE(launch->MoeFused(o).has_value());
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto prompt_bytes = Download(y_dev, static_cast<std::uint64_t>(kTokens * kHi) * 4ULL);
      std::memcpy(got.data(), prompt_bytes.data(), prompt_bytes.size());
      sum_sq_err = 0.0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        sum_sq_err += d * d;
      }
      EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3)
          << "MoeFused 2.5bpw mul1 kSwiGluClamp (PromptMoE single-wave)";
    }
  }
}

// L2-streamed Gemv128Pdl (a_global = true) across large K (4096, 8192, 16384)
// and M = 1, 4, 8, 16, 32 for 5 bpw and 6 bpw mul1 vs cooperative M = 33 FP32 reference.
TEST_F(Exl3LinearTest, Gemv128PdlL2StreamedLargeKAndM32MatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr int kRefM = 33;
  constexpr int kCols = 512;
  constexpr auto kCb = llmp::format::Codebook::kMul1;

  for (const int bits : {5, 6}) {
    const int limit = Checked(launch->GemmCoresident(kCb, bits, 1, Output::kF32));
    const exl3::GemmPlan plan{.shape = 1, .blocks = std::min(limit, 16)};
    for (const int k : {4096, 8192, 16384}) {
      const auto w = Linear(Placement::kCudaMalloc,
                            static_cast<std::uint64_t>(8100 + bits * 100 + k), k, kCols, bits, kCb);
      const auto x_vals =
          Halves(static_cast<std::size_t>(kRefM * k), static_cast<std::uint64_t>(55 + bits), 0.25F);
      const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
      const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRefM, k));
      const std::uint64_t y_ref =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * kCols) * 4ULL);
      ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, y_ref, Output::kF32, kRefM}, plan).has_value());
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto ref_bytes = Download(y_ref, static_cast<std::uint64_t>(kRefM * kCols) * 4ULL);

      for (const int m : {1, 4, 8, 16, 32}) {
        const std::uint64_t ym =
            Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * kCols) * 4ULL);
        ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, ym, Output::kF32, m}, plan).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto got_bytes = Download(ym, static_cast<std::uint64_t>(m * kCols) * 4ULL);
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (std::size_t off = 0; off < got_bytes.size(); off += 4) {
          float g = 0.0F;
          float r = 0.0F;
          std::memcpy(&g, got_bytes.data() + off, 4);
          std::memcpy(&r, ref_bytes.data() + off, 4);
          const double d = static_cast<double>(g) - static_cast<double>(r);
          sum_sq_err += d * d;
          sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
        }
        EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-4)
            << std::format("Gemv128Pdl L2 K={} M={} k={}", bits, m, k);
      }
    }
  }
  const auto locks_after = Download(launch->locks(), 65536);
  for (std::byte b : locks_after) {
    ASSERT_EQ(b, std::byte{0}) << "locks_ must be zeroed after large-K M<=32 PDL GEMV";
  }
}

// 5-bpw Gemv128Pdl uses kLocalPf = 3 (M_MODE = 0, M = 1), 4 (M_MODE = 1, M = 2..8), and
// 2 (M_MODE = 3, M = 17..32) with kFold = 4; folding must fire at (i + 1) % kFold == 0 across
// all three codebooks and stay bit-identical on row 0 when ksplit == 1, plus accurate on split-K.
TEST_F(Exl3LinearTest, Gemv128PdlK5FoldAndRowInvarianceMatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);
  const auto capacity = exl3::QueryPackedCapacity(0);
  ASSERT_TRUE(capacity.has_value()) << capacity.error();

  constexpr int kFiveBits = 5;
  constexpr int kRefM = 21;
  const int kSplit1Cols = 128 * 6 * std::max(1, capacity->sms);

  for (const auto cb : {llmp::format::Codebook::kMcg, llmp::format::Codebook::kMul1,
                        llmp::format::Codebook::k3Inst}) {
    const int limit = Checked(launch->GemmCoresident(cb, kFiveBits, 1, Output::kF32));
    const exl3::GemmPlan plan{.shape = 1, .blocks = std::min(limit, 16)};

    // 1) ksplit == 1 (total_groups == 6 * sms, multiple of 2*sms and 3*sms): bit-identical row 0
    // across M = 1, 2, 20.
    for (const Output output : {Output::kF16, Output::kF32}) {
      const std::uint64_t elem_bytes = output == Output::kF32 ? 4ULL : 2ULL;
      const int k = 4096;
      const int n = kSplit1Cols;
      const auto w = Linear(Placement::kCudaMalloc,
                            static_cast<std::uint64_t>(9300 + static_cast<int>(cb) * 100 +
                                                       (output == Output::kF32 ? 10 : 0)),
                            k, n, kFiveBits, cb);
      const auto x_vals = Halves(static_cast<std::size_t>(kRefM * k),
                                 static_cast<std::uint64_t>(77 + kFiveBits), 0.5F);
      const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
      const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRefM, k));
      const std::uint64_t y_ref =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);
      ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, y_ref, output, kRefM}, plan).has_value());
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto ref_bytes = Download(y_ref, static_cast<std::uint64_t>(kRefM * n) * elem_bytes);

      std::vector<std::byte> row0_m1;
      for (const int m : {1, 2, 20}) {
        const std::uint64_t ym =
            Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * elem_bytes);
        ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, ym, output, m}, plan).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto got_bytes = Download(ym, static_cast<std::uint64_t>(m * n) * elem_bytes);
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (std::size_t off = 0; off < got_bytes.size(); off += elem_bytes) {
          float g = 0.0F;
          float r = 0.0F;
          if (output == Output::kF32) {
            std::memcpy(&g, got_bytes.data() + off, 4);
            std::memcpy(&r, ref_bytes.data() + off, 4);
          } else {
            __half gh{}, rh{};
            std::memcpy(&gh, got_bytes.data() + off, 2);
            std::memcpy(&rh, ref_bytes.data() + off, 2);
            g = __half2float(gh);
            r = __half2float(rh);
          }
          const double d = static_cast<double>(g) - static_cast<double>(r);
          sum_sq_err += d * d;
          sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
        }
        EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-4)
            << std::format("Gemv128Pdl K=5 fold cb={} M={} f32={}", static_cast<int>(cb), m,
                           output == Output::kF32);
        const std::size_t row_bytes = static_cast<std::size_t>(n) * elem_bytes;
        if (m == 1) {
          row0_m1.assign(got_bytes.begin(),
                         got_bytes.begin() + static_cast<std::ptrdiff_t>(row_bytes));
        } else {
          EXPECT_EQ(std::memcmp(row0_m1.data(), got_bytes.data(), row_bytes), 0)
              << std::format("Gemv128Pdl K=5 row0 bit-identity failed cb={} M={} f32={}",
                             static_cast<int>(cb), m, output == Output::kF32);
        }
      }
    }

    // 2) ksplit > 1 exercise at K=8192, N=512 across M = 1, 2, 20.
    {
      constexpr int k = 8192;
      constexpr int n = 512;
      const auto w =
          Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9700 + static_cast<int>(cb)), k,
                 n, kFiveBits, cb);
      const auto x_vals = Halves(static_cast<std::size_t>(kRefM * k),
                                 static_cast<std::uint64_t>(89 + kFiveBits), 0.25F);
      const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
      const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(kRefM, k));
      const std::uint64_t y_ref =
          Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kRefM * n) * 4ULL);
      ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, y_ref, Output::kF32, kRefM}, plan).has_value());
      Finish(stream_);
      ASSERT_FALSE(launch->faulted());
      const auto ref_bytes = Download(y_ref, static_cast<std::uint64_t>(kRefM * n) * 4ULL);
      for (const int m : {1, 2, 20}) {
        const std::uint64_t ym =
            Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * 4ULL);
        ASSERT_TRUE(launch->Gemm({w, x_dev, a_had, ym, Output::kF32, m}, plan).has_value());
        Finish(stream_);
        ASSERT_FALSE(launch->faulted());
        const auto got_bytes = Download(ym, static_cast<std::uint64_t>(m * n) * 4ULL);
        double sum_sq_err = 0.0;
        double sum_sq_ref = 0.0;
        for (std::size_t off = 0; off < got_bytes.size(); off += 4) {
          float g = 0.0F;
          float r = 0.0F;
          std::memcpy(&g, got_bytes.data() + off, 4);
          std::memcpy(&r, ref_bytes.data() + off, 4);
          const double d = static_cast<double>(g) - static_cast<double>(r);
          sum_sq_err += d * d;
          sum_sq_ref += static_cast<double>(r) * static_cast<double>(r);
        }
        EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-4)
            << std::format("Gemv128Pdl K=5 split-K cb={} M={}", static_cast<int>(cb), m);
      }
    }
  }
  const auto locks_after = Download(launch->locks(), 65536);
  for (std::byte b : locks_after) {
    ASSERT_EQ(b, std::byte{0}) << "locks_ must be zeroed after K=5 split-K M=1/2/20 GEMV";
  }
}

// Inline F32 -> FP16 input rounding (x_is_f32 = true) in Gemv128Pdl must be
// bit-exact with LaunchInputConversion(F32->F16) + Gemv128Pdl(F16) across both
// CTA-local (!a_global) and L2-streamed (a_global) rotation paths.
TEST_F(Exl3LinearTest, Gemv128PdlF32InputBitExact) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr auto kCb = llmp::format::Codebook::kMul1;
  for (const int bits : {5, 6, 8}) {
    for (const Output output : {Output::kF16, Output::kF32}) {
      const std::uint64_t elem_bytes = output == Output::kF32 ? 4ULL : 2ULL;
      const int limit = Checked(launch->GemmCoresident(kCb, bits, 1, output));
      const exl3::GemmPlan plan{.shape = 1, .blocks = std::min(limit, 16)};
      for (const std::pair<int, int> shape :
           std::array<std::pair<int, int>, 2>{{{2048, 512}, {4096, 2048}}}) {
        const int k = shape.first;
        const int n = shape.second;
        const auto w =
            Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(11000 + (bits * 100) + k + n),
                   k, n, bits, kCb);
        for (const int m : {1, 2, 4, 8}) {
          std::vector<float> x_host(static_cast<std::size_t>(m * k));
          std::uint32_t seed = static_cast<std::uint32_t>(1337 + bits * 17 + m * 31 + k);
          for (float& v : x_host) {
            seed = (seed * 1664525U) + 1013904223U;
            // Non-exact FP16 values in [-1.5, 1.5] so RN rounding is exercised.
            v = (static_cast<float>(seed & 0xffffffU) / static_cast<float>(0x1000000U) - 0.5F) *
                3.0F;
          }
          const std::uint64_t x_f32 = Upload(Placement::kCudaMalloc, x_host);
          const std::uint64_t x_f16 = Allocate(Placement::kCudaMalloc, Bytes16(m, k));
          const std::uint64_t a_had = Allocate(Placement::kCudaMalloc, Bytes16(m, k));
          const std::uint64_t y_ref =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * elem_bytes);
          const std::uint64_t y_got =
              Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(m * n) * elem_bytes);

          ASSERT_TRUE(
              launch->ConvertInputF32(x_f32, x_f16, static_cast<std::uint64_t>(m * k)).has_value());
          ASSERT_TRUE(launch->Gemm({w, x_f16, a_had, y_ref, output, m, /*x_is_f32=*/false}, plan)
                          .has_value());
          ASSERT_TRUE(launch->Gemm({w, x_f32, a_had, y_got, output, m, /*x_is_f32=*/true}, plan)
                          .has_value());
          Finish(stream_);
          ASSERT_FALSE(launch->faulted());

          const auto ref = Download(y_ref, static_cast<std::uint64_t>(m * n) * elem_bytes);
          const auto got = Download(y_got, static_cast<std::uint64_t>(m * n) * elem_bytes);
          ASSERT_EQ(got, ref) << std::format(
              "Gemv128Pdl x_is_f32 not bit-exact: bits={} out={} k={} n={} m={}", bits,
              output == Output::kF32 ? "f32" : "f16", k, n, m);
        }
      }
    }
  }
}

// 2.5 bpw mul1 MoeCoop (dq8_regs_half register-shuffle path) at 288 experts,
// 4096x2048, top_k=8, kSwiGluClamp for tokens = 1, 8, 16, 32 vs exact FP32 reference.
TEST_F(Exl3LinearTest, MoeCoop25BpwMul1SwiGluClamp288ExpertsUpTo32TokensMatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr int kExperts = 288;
  constexpr int kUnique = 8;
  constexpr int kHi = 4096;
  constexpr int kI = 2048;
  constexpr int kTopk = 8;
  constexpr int kHalfBits = 2;
  constexpr bool kHalfBit = true;
  constexpr auto kCb = llmp::format::Codebook::kMul1;
  constexpr int kAct = 6;  // kSwiGluClamp
  constexpr float kLimit = 10.0F;
  constexpr int kSlotsMax = exl3::kMoeCoopMaxSlots;  // 256

  // Build 8 distinct experts, then replicate into a contiguous 288-expert pitched layout.
  const std::uint64_t t_bytes_gu =
      static_cast<std::uint64_t>(kHi / 16) * static_cast<std::uint64_t>(kI / 16) * 20ULL * 4ULL;
  const std::uint64_t t_bytes_d = t_bytes_gu;
  const std::uint64_t suh_bytes_gu = static_cast<std::uint64_t>(kHi) * 2ULL;
  const std::uint64_t svh_bytes_gu = static_cast<std::uint64_t>(kI) * 2ULL;
  const std::uint64_t suh_bytes_d = static_cast<std::uint64_t>(kI) * 2ULL;
  const std::uint64_t svh_bytes_d = static_cast<std::uint64_t>(kHi) * 2ULL;

  const auto align256 = [](std::uint64_t n) { return (n + 255ULL) & ~255ULL; };
  const std::array<std::uint64_t, 3> t_pitch{align256(t_bytes_gu), align256(t_bytes_gu),
                                             align256(t_bytes_d)};
  const std::array<std::uint64_t, 3> suh_pitch{align256(suh_bytes_gu), align256(suh_bytes_gu),
                                               align256(suh_bytes_d)};
  const std::array<std::uint64_t, 3> svh_pitch{align256(svh_bytes_gu), align256(svh_bytes_gu),
                                               align256(svh_bytes_d)};

  std::array<std::uint64_t, 3> t_base{}, suh_base{}, svh_base{};
  for (std::size_t p = 0; p < 3; ++p) {
    t_base[p] = Allocate(Placement::kCudaMalloc, t_pitch[p] * kExperts);
    suh_base[p] = Allocate(Placement::kCudaMalloc, suh_pitch[p] * kExperts);
    svh_base[p] = Allocate(Placement::kCudaMalloc, svh_pitch[p] * kExperts);
  }

  std::array<exl3::Weights, kUnique> g_w{}, u_w{}, d_w{};
  for (int e = 0; e < kUnique; ++e) {
    g_w[static_cast<std::size_t>(e)] =
        Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9100 + e), kHi, kI, kHalfBits,
               kCb, kHalfBit);
    u_w[static_cast<std::size_t>(e)] =
        Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9200 + e), kHi, kI, kHalfBits,
               kCb, kHalfBit);
    d_w[static_cast<std::size_t>(e)] =
        Linear(Placement::kCudaMalloc, static_cast<std::uint64_t>(9300 + e), kI, kHi, kHalfBits,
               kCb, kHalfBit);
  }
  for (int e = 0; e < kExperts; ++e) {
    const auto ue = static_cast<std::size_t>(e % kUnique);
    const std::array<const exl3::Weights*, 3> ws{&g_w[ue], &u_w[ue], &d_w[ue]};
    const std::array<std::uint64_t, 3> tb{t_bytes_gu, t_bytes_gu, t_bytes_d};
    const std::array<std::uint64_t, 3> suhb{suh_bytes_gu, suh_bytes_gu, suh_bytes_d};
    const std::array<std::uint64_t, 3> svhb{svh_bytes_gu, svh_bytes_gu, svh_bytes_d};
    const auto e_u64 = static_cast<std::uint64_t>(e);
    for (std::size_t p = 0; p < 3; ++p) {
      ASSERT_EQ(cudaMemcpy(reinterpret_cast<void*>(t_base[p] + t_pitch[p] * e_u64),
                           reinterpret_cast<const void*>(ws[p]->trellis), tb[p],
                           cudaMemcpyDeviceToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(reinterpret_cast<void*>(suh_base[p] + suh_pitch[p] * e_u64),
                     reinterpret_cast<const void*>(ws[p]->suh), suhb[p], cudaMemcpyDeviceToDevice),
          cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(reinterpret_cast<void*>(svh_base[p] + svh_pitch[p] * e_u64),
                     reinterpret_cast<const void*>(ws[p]->svh), svhb[p], cudaMemcpyDeviceToDevice),
          cudaSuccess);
    }
  }

  const int g_limit = Checked(launch->GemmCoresident(kCb, kHalfBits, 1, Output::kF32, kHalfBit));
  const exl3::GemmPlan gplan{.shape = 1, .blocks = std::min(g_limit, 16)};
  const std::uint64_t ref_ahad = Allocate(Placement::kCudaMalloc, Bytes16(1, kHi));
  const std::uint64_t ref_g =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
  const std::uint64_t ref_u =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kI) * 4ULL);
  const std::uint64_t ref_d =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kHi) * 4ULL);

  const std::uint64_t tables =
      Allocate(Placement::kCudaMalloc, 12ULL * static_cast<std::uint64_t>(kExperts) * 8ULL);
  const std::uint64_t had_g =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
  const std::uint64_t had_u =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 2ULL);
  const std::uint64_t gu_g =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
  const std::uint64_t gu_u =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 4ULL);
  const std::uint64_t act_out =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kI) * 2ULL);
  const std::uint64_t d_out =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(kSlotsMax * kHi) * 4ULL);

  for (const int tokens : {1, 8, 16, 32}) {
    const auto x_vals = Halves(static_cast<std::size_t>(tokens * kHi),
                               static_cast<std::uint64_t>(101 + tokens), 10.0F);
    const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, x_vals);
    std::vector<std::int32_t> sel(static_cast<std::size_t>(tokens * kTopk));
    std::vector<float> rw(static_cast<std::size_t>(tokens * kTopk));
    for (int t = 0; t < tokens; ++t) {
      for (int k = 0; k < kTopk; ++k) {
        // Mix repeated and distinct experts across [0, 288).
        sel[static_cast<std::size_t>(t * kTopk + k)] = ((t / 2) * 11 + k * 37) % kExperts;
        rw[static_cast<std::size_t>(t * kTopk + k)] = 0.04F + 0.01F * static_cast<float>(k);
      }
    }
    const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, sel);
    const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);
    const std::uint64_t y_dev =
        Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
    const std::uint64_t ctr_bytes =
        static_cast<std::uint64_t>(kSlotsMax * (kI / 128) + tokens * (kHi / 128) + 2 +
                                   (kSlotsMax + 1) + kSlotsMax) *
        4ULL;

    exl3::MoeCoopOperands o{};
    o.codebook = kCb;
    o.bits_gu = kHalfBits;
    o.bits_d = kHalfBits;
    o.half_gu = kHalfBit;
    o.half_d = kHalfBit;
    o.experts = kExperts;
    o.used = kTopk;
    o.tokens = tokens;
    o.width = kHi;
    o.hidden = kI;
    o.slots_max = kSlotsMax;
    o.act = kAct;
    o.act_limit = kLimit;
    o.x = x_dev;
    o.ids = ids_dev;
    o.ids_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
    o.weights = weights_dev;
    o.weights_stride = static_cast<std::uint64_t>(kTopk) * 4ULL;
    o.sel = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
    o.rw = Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(tokens * kTopk) * 4ULL);
    o.y = y_dev;
    for (std::size_t p = 0; p < 3; ++p) {
      o.trellis[p] = t_base[p];
      o.trellis_pitch[p] = t_pitch[p];
      o.suh[p] = suh_base[p];
      o.suh_pitch[p] = suh_pitch[p];
      o.svh[p] = svh_base[p];
      o.svh_pitch[p] = svh_pitch[p];
    }
    o.tables = tables;
    o.had_g = had_g;
    o.had_u = had_u;
    o.gu_g = gu_g;
    o.gu_u = gu_u;
    o.act_out = act_out;
    o.d_out = d_out;
    o.ctr = Allocate(Placement::kCudaMalloc, ctr_bytes);
    o.ctr_bytes = ctr_bytes;

    ASSERT_TRUE(exl3::LaunchContext::PrepareMoeCoop(o).has_value());
    const auto run_res = launch->MoeCoop(o);
    ASSERT_TRUE(run_res.has_value()) << run_res.error().detail;
    Finish(stream_);
    ASSERT_FALSE(launch->faulted());
    const auto got_bytes = Download(y_dev, static_cast<std::uint64_t>(tokens * kHi) * 4ULL);
    std::vector<float> got(static_cast<std::size_t>(tokens * kHi));
    std::memcpy(got.data(), got_bytes.data(), got_bytes.size());

    // Spot-check first, middle, and last token against exact FP32 reference.
    std::vector<int> check_tokens{0};
    if (tokens > 2) check_tokens.push_back(tokens / 2);
    if (tokens > 1) check_tokens.push_back(tokens - 1);
    for (const int t : check_tokens) {
      std::vector<float> ref(static_cast<std::size_t>(kHi), 0.0F);
      const std::uint64_t xt = x_dev + static_cast<std::uint64_t>(t * kHi) * 2ULL;
      for (int k = 0; k < kTopk; ++k) {
        const auto ei =
            static_cast<std::size_t>(sel[static_cast<std::size_t>(t * kTopk + k)] % kUnique);
        const float w = rw[static_cast<std::size_t>(t * kTopk + k)];
        ASSERT_TRUE(
            launch->Gemm({g_w[ei], xt, ref_ahad, ref_g, Output::kF32, 1}, gplan).has_value());
        ASSERT_TRUE(
            launch->Gemm({u_w[ei], xt, ref_ahad, ref_u, Output::kF32, 1}, gplan).has_value());
        Finish(stream_);
        const auto gb = Download(ref_g, static_cast<std::uint64_t>(kI) * 4ULL);
        const auto ub = Download(ref_u, static_cast<std::uint64_t>(kI) * 4ULL);
        std::vector<__half> act_h(static_cast<std::size_t>(kI));
        for (int i = 0; i < kI; ++i) {
          float gv = 0.0F;
          float uv = 0.0F;
          std::memcpy(&gv, gb.data() + static_cast<std::size_t>(i) * 4U, 4);
          std::memcpy(&uv, ub.data() + static_cast<std::size_t>(i) * 4U, 4);
          const float gc = std::min(gv, kLimit);
          const float uc = std::clamp(uv, -kLimit, kLimit);
          const float silu = gc / (1.0F + std::exp(-gc));
          act_h[static_cast<std::size_t>(i)] = __float2half_rn(silu * uc);
        }
        const std::uint64_t act_dev = Upload(Placement::kCudaMalloc, act_h);
        ASSERT_TRUE(
            launch->Gemm({d_w[ei], act_dev, ref_ahad, ref_d, Output::kF32, 1}, gplan).has_value());
        Finish(stream_);
        const auto db = Download(ref_d, static_cast<std::uint64_t>(kHi) * 4ULL);
        for (int i = 0; i < kHi; ++i) {
          float dv = 0.0F;
          std::memcpy(&dv, db.data() + static_cast<std::size_t>(i) * 4U, 4);
          ref[static_cast<std::size_t>(i)] += w * dv;
        }
      }
      double sum_sq_err = 0.0;
      double sum_sq_ref = 0.0;
      for (int i = 0; i < kHi; ++i) {
        const double d = static_cast<double>(got[static_cast<std::size_t>(t * kHi + i)]) -
                         static_cast<double>(ref[static_cast<std::size_t>(i)]);
        sum_sq_err += d * d;
        sum_sq_ref += static_cast<double>(ref[static_cast<std::size_t>(i)]) *
                      static_cast<double>(ref[static_cast<std::size_t>(i)]);
      }
      EXPECT_LT(sum_sq_err / std::max(sum_sq_ref, 1e-12), 1e-3)
          << std::format("MoeCoop 288e 2.5bpw tokens={} tok={}", tokens, t);
    }
  }
}

TEST_F(Exl3LinearTest, MoeFusedPromptMultiItemBiasesAndLogicalDimsMatchReference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  struct Case {
    const char* name;
    llmp::format::Codebook cb;
    int bits_gu;
    bool half_gu;
    int bits_d;
    bool half_d;
    int experts;
    int topk;
    int tokens;
    int width;
    int hidden;
    int logical_width;
    int logical_hidden;
    int act;
    float act_limit;
    bool bias_f32;
  };
  const std::array<Case, 4> cases{{
      {.name = "2.5bpw_mul1_h896_logical_f16bias_act6",
       .cb = llmp::format::Codebook::kMul1,
       .bits_gu = 2,
       .half_gu = true,
       .bits_d = 2,
       .half_d = true,
       .experts = 6,
       .topk = 4,
       .tokens = 120,  // >= 64 rows/expert on skewed route -> multi-item + 2nd epilogue pass
       .width = 896,
       .hidden = 256,
       .logical_width = 700,
       .logical_hidden = 200,
       .act = 6,
       .act_limit = 10.0F,
       .bias_f32 = false},
      {.name = "4bpw_mcg_h512_f32bias_act3",
       .cb = llmp::format::Codebook::kMcg,
       .bits_gu = 4,
       .half_gu = false,
       .bits_d = 4,
       .half_d = false,
       .experts = 6,
       .topk = 4,
       .tokens = 96,
       .width = 512,
       .hidden = 256,
       .logical_width = 512,
       .logical_hidden = 256,
       .act = 3,
       .act_limit = 7.0F,
       .bias_f32 = true},
      {.name = "mixed_2.5gu_4d_mul1_act0",
       .cb = llmp::format::Codebook::kMul1,
       .bits_gu = 2,
       .half_gu = true,
       .bits_d = 4,
       .half_d = false,
       .experts = 6,
       .topk = 4,
       .tokens = 80,
       .width = 512,
       .hidden = 256,
       .logical_width = 512,
       .logical_hidden = 256,
       .act = 0,
       .act_limit = 0.0F,
       .bias_f32 = true},
      {.name = "two_wave_2.5bpw_mul1_a4800_act6",
       .cb = llmp::format::Codebook::kMul1,
       .bits_gu = 2,
       .half_gu = true,
       .bits_d = 2,
       .half_d = true,
       .experts = 12,
       .topk = 8,
       .tokens = 600,  // a = 4800 > 4096 -> 2 item-packed waves, halved prompt_xgu/prompt_xd
       .width = 512,
       .hidden = 256,
       .logical_width = 512,
       .logical_hidden = 256,
       .act = 6,
       .act_limit = 10.0F,
       .bias_f32 = false},
  }};

  std::uint64_t seed = 0x51a9c37ULL;
  auto next_bytes = [&](std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      out[i] = static_cast<std::uint8_t>(seed >> 56U);
    }
    return out;
  };
  auto make_halves = [&](std::size_t count, float scale) {
    std::vector<__half> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      const int v = static_cast<int>((seed >> 48U) & 0x1fU) - 16;
      out[i] = __float2half_rn(static_cast<float>(v) * scale);
    }
    return out;
  };
  auto make_signs = [&](std::size_t count) {
    std::vector<__half> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      out[i] = __float2half_rn((seed & 1ULL) != 0ULL ? 1.0F : -1.0F);
    }
    return out;
  };
  auto make_floats = [&](std::size_t count, float scale) {
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      const int v = static_cast<int>((seed >> 48U) & 0x1fU) - 16;
      out[i] = static_cast<float>(v) * scale;
    }
    return out;
  };

  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    const auto e = static_cast<std::uint64_t>(c.experts);
    const auto w = static_cast<std::uint64_t>(c.width);
    const auto f = static_cast<std::uint64_t>(c.hidden);
    const auto lw = static_cast<std::uint64_t>(c.logical_width);
    const auto lf = static_cast<std::uint64_t>(c.logical_hidden);
    const auto tok = static_cast<std::uint64_t>(c.tokens);
    const auto u = static_cast<std::uint64_t>(c.topk);
    const std::size_t gu_t_bytes = exl3::TrellisBytes(
        {.k = c.width, .n = c.hidden, .bits = c.bits_gu, .codebook = c.cb, .half_bit = c.half_gu});
    const std::size_t d_t_bytes = exl3::TrellisBytes(
        {.k = c.hidden, .n = c.width, .bits = c.bits_d, .codebook = c.cb, .half_bit = c.half_d});
    const std::uint64_t t_dev[3] = {
        Upload(Placement::kCudaMalloc, next_bytes(e * gu_t_bytes)),
        Upload(Placement::kCudaMalloc, next_bytes(e * gu_t_bytes)),
        Upload(Placement::kCudaMalloc, next_bytes(e * d_t_bytes)),
    };
    const std::uint64_t suh_dev[3] = {
        Upload(Placement::kCudaMalloc, make_signs(e * w)),
        Upload(Placement::kCudaMalloc, make_signs(e * w)),
        Upload(Placement::kCudaMalloc, make_signs(e * f)),
    };
    const std::uint64_t svh_dev[3] = {
        Upload(Placement::kCudaMalloc, make_signs(e * f)),
        Upload(Placement::kCudaMalloc, make_signs(e * f)),
        Upload(Placement::kCudaMalloc, make_signs(e * w)),
    };
    const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, make_halves(tok * lw, 0.03125F));
    const std::uint64_t x_half_dev = Allocate(Placement::kCudaMalloc, tok * w * 2ULL);

    const std::uint64_t assign = tok * u;
    std::vector<std::int32_t> sel(assign);
    std::vector<float> rw(assign);
    for (int t = 0; t < c.tokens; ++t) {
      for (int k = 0; k < c.topk; ++k) {
        // Skew expert 0 onto ~90%+ rows when topk == 4 to force multi-64-row items + tails.
        sel[static_cast<std::size_t>(t * c.topk + k)] =
            (k == 0) ? 0 : ((t + k) % (c.experts - 1)) + 1;
        rw[static_cast<std::size_t>(t * c.topk + k)] = 0.1F + 0.05F * static_cast<float>(k);
      }
    }
    const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, sel);
    const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);
    const std::uint64_t gb_dev =
        c.bias_f32 ? Upload(Placement::kCudaMalloc, make_floats(e * lf, 0.015625F))
                   : Upload(Placement::kCudaMalloc, make_halves(e * lf, 0.015625F));
    const std::uint64_t ub_dev =
        c.bias_f32 ? Upload(Placement::kCudaMalloc, make_floats(e * lf, 0.015625F))
                   : Upload(Placement::kCudaMalloc, make_halves(e * lf, 0.015625F));
    const std::uint64_t db_dev =
        c.bias_f32 ? Upload(Placement::kCudaMalloc, make_floats(e * lw, 0.015625F))
                   : Upload(Placement::kCudaMalloc, make_halves(e * lw, 0.015625F));

    const int groups = 1;
    const std::uint64_t temp_rows =
        static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(exl3::kMoeFusedRows);
    const std::uint64_t y_ref_dev = Allocate(Placement::kCudaMalloc, tok * lw * 4ULL);
    const std::uint64_t y_new_dev = Allocate(Placement::kCudaMalloc, tok * lw * 4ULL);

    exl3::MoeFusedOperands o{};
    o.codebook = c.cb;
    o.bits_gu = c.bits_gu;
    o.bits_d = c.bits_d;
    o.half_gu = c.half_gu;
    o.half_d = c.half_d;
    o.experts = c.experts;
    o.used = c.topk;
    o.tokens = c.tokens;
    o.width = c.width;
    o.hidden = c.hidden;
    o.logical_width = c.logical_width;
    o.logical_hidden = c.logical_hidden;
    o.act = c.act;
    o.act_limit = c.act_limit;
    o.x = x_dev;
    o.x_half = c.logical_width < c.width ? x_half_dev : 0;
    o.ids = ids_dev;
    o.ids_stride = u * 4ULL;
    o.weights = weights_dev;
    o.weights_stride = u * 4ULL;
    o.g_bias = gb_dev;
    o.u_bias = ub_dev;
    o.d_bias = db_dev;
    o.bias_f32 = c.bias_f32;
    o.trellis[0] = t_dev[0];
    o.trellis[1] = t_dev[1];
    o.trellis[2] = t_dev[2];
    o.trellis_pitch[0] = gu_t_bytes;
    o.trellis_pitch[1] = gu_t_bytes;
    o.trellis_pitch[2] = d_t_bytes;
    o.suh[0] = suh_dev[0];
    o.suh[1] = suh_dev[1];
    o.suh[2] = suh_dev[2];
    o.suh_pitch[0] = w * 2ULL;
    o.suh_pitch[1] = w * 2ULL;
    o.suh_pitch[2] = f * 2ULL;
    o.svh[0] = svh_dev[0];
    o.svh[1] = svh_dev[1];
    o.svh[2] = svh_dev[2];
    o.svh_pitch[0] = f * 2ULL;
    o.svh_pitch[1] = f * 2ULL;
    o.svh_pitch[2] = w * 2ULL;
    o.groups = groups;
    o.rows_max = exl3::kMoeFusedRows;
    o.tables = Allocate(Placement::kCudaMalloc, 9ULL * e * 8ULL);
    o.count = Allocate(Placement::kCudaMalloc, (e + 1ULL) * 8ULL);
    o.slot_base = Allocate(Placement::kCudaMalloc, e * 8ULL);
    o.token_sorted = Allocate(Placement::kCudaMalloc, assign * 8ULL);
    o.weight_sorted = Allocate(Placement::kCudaMalloc, assign * 2ULL);
    o.slot_of = Allocate(Placement::kCudaMalloc, assign * 4ULL);
    o.order = Allocate(Placement::kCudaMalloc, e * 4ULL);
    o.state_g = Allocate(Placement::kCudaMalloc, temp_rows * w * 2ULL);
    o.state_u = Allocate(Placement::kCudaMalloc, temp_rows * w * 2ULL);
    o.interm_g = Allocate(Placement::kCudaMalloc, temp_rows * f * 2ULL);
    o.interm_u = Allocate(Placement::kCudaMalloc, temp_rows * f * 2ULL);
    o.slots = Allocate(Placement::kCudaMalloc, assign * w * 2ULL);

    o.y = y_ref_dev;
    ASSERT_TRUE(launch->PrepareMoeFused(o).has_value());
    ASSERT_TRUE(launch->MoeFused(o).has_value());
    Finish(stream_);

    o.y = y_new_dev;
    o.prompt_item_cap = exl3::MoeFusedPromptItemCap(c.tokens, c.topk, c.experts);
    const std::uint64_t prompt_rows = exl3::MoeFusedPromptRowCap(c.tokens, c.topk);
    o.prompt_xgu = Allocate(Placement::kCudaMalloc, prompt_rows * 2ULL * w * 2ULL);
    o.prompt_xd = Allocate(Placement::kCudaMalloc, prompt_rows * f * 2ULL);
    o.prompt_items =
        Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(o.prompt_item_cap) * 16ULL);
    o.prompt_waves = Allocate(Placement::kCudaMalloc, 256ULL);
    o.prompt_counts = Allocate(Placement::kCudaMalloc, 256ULL);
    ASSERT_TRUE(launch->PrepareMoeFused(o).has_value());
    ASSERT_TRUE(launch->MoeFused(o).has_value());
    Finish(stream_);
    ASSERT_FALSE(launch->faulted());

    const std::size_t n_out = tok * lw;
    const auto rb = Download(y_ref_dev, n_out * 4ULL);
    const auto gb = Download(y_new_dev, n_out * 4ULL);
    std::vector<float> ref(n_out), got(n_out);
    std::memcpy(ref.data(), rb.data(), rb.size());
    std::memcpy(got.data(), gb.data(), gb.size());
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < n_out; ++i) {
      ASSERT_TRUE(std::isfinite(got[i]));
      const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
      num += d * d;
      den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    EXPECT_LT(std::sqrt(num / std::max(den, 1e-12)), 5e-3);
  }
}

TEST_F(Exl3LinearTest, MoeFusedPromptFp8MatchesF16Reference) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr int kWidth = 4096;
  constexpr int kHidden = 2048;
  constexpr int kExperts = 32;
  constexpr int kTopk = 8;
  constexpr int kFp8Bits = 2;
  constexpr bool kHalf = true;
  constexpr llmp::format::Codebook kCb = llmp::format::Codebook::kMul1;
  constexpr float kActLimit = 10.0F;

  const auto w = static_cast<std::uint64_t>(kWidth);
  const auto f = static_cast<std::uint64_t>(kHidden);
  const auto e = static_cast<std::uint64_t>(kExperts);
  const auto u = static_cast<std::uint64_t>(kTopk);

  const exl3::Weights gu_proto{
      .k = kWidth, .n = kHidden, .bits = kFp8Bits, .codebook = kCb, .half_bit = kHalf};
  const exl3::Weights d_proto{
      .k = kHidden, .n = kWidth, .bits = kFp8Bits, .codebook = kCb, .half_bit = kHalf};
  const std::uint64_t gu_t_bytes = exl3::TrellisBytes(gu_proto);
  const std::uint64_t d_t_bytes = exl3::TrellisBytes(d_proto);

  std::uint32_t rng = 0x51a7f319U;
  auto next_u32 = [&]() {
    rng = (rng * 1664525U) + 1013904223U;
    return rng;
  };
  auto make_trellis = [&](std::uint64_t bytes) {
    std::vector<std::uint8_t> buf(bytes);
    for (std::size_t i = 0; i < bytes; i += 4) {
      const std::uint32_t v = next_u32();
      std::memcpy(buf.data() + i, &v, std::min<std::size_t>(4, bytes - i));
    }
    return buf;
  };
  auto make_halves = [&](std::size_t count, float amp) {
    std::vector<__half> out(count);
    for (auto& h : out) {
      const float v =
          (static_cast<float>(static_cast<int>(next_u32() & 1023U) - 512) / 512.0F) * amp;
      h = __float2half_rn(v);
    }
    return out;
  };

  std::array<std::uint64_t, 3> t_dev{};
  std::array<std::uint64_t, 3> suh_dev{};
  std::array<std::uint64_t, 3> svh_dev{};
  for (std::size_t j = 0; j < 3; ++j) {
    const bool down = (j == 2);
    t_dev[j] = Upload(Placement::kCudaMalloc, make_trellis(e * (down ? d_t_bytes : gu_t_bytes)));
    suh_dev[j] = Upload(Placement::kCudaMalloc, make_halves(e * (down ? f : w), 1.0F));
    svh_dev[j] = Upload(Placement::kCudaMalloc, make_halves(e * (down ? w : f), 0.25F));
  }

  for (const int tokens : {512, 1024}) {
    const auto tok = static_cast<std::uint64_t>(tokens);
    const std::uint64_t assign = tok * u;
    const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, make_halves(tok * w, 0.5F));

    std::vector<std::int32_t> ids(assign);
    std::vector<float> rw(assign);
    for (int t = 0; t < tokens; ++t) {
      for (int k = 0; k < kTopk; ++k) {
        const std::size_t idx = (static_cast<std::size_t>(t) * u) + static_cast<std::size_t>(k);
        ids[idx] = ((t * 7) + (k * 3)) % kExperts;
        rw[idx] = 0.05F + (0.02F * static_cast<float>(k));
      }
    }
    const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, ids);
    const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);

    const std::uint64_t y_f16_dev = Allocate(Placement::kCudaMalloc, tok * w * 4ULL);
    const std::uint64_t y_fp8_dev = Allocate(Placement::kCudaMalloc, tok * w * 4ULL);

    exl3::MoeFusedOperands o{};
    o.codebook = kCb;
    o.bits_gu = kFp8Bits;
    o.bits_d = kFp8Bits;
    o.half_gu = kHalf;
    o.half_d = kHalf;
    o.experts = kExperts;
    o.used = kTopk;
    o.tokens = tokens;
    o.width = kWidth;
    o.hidden = kHidden;
    o.act = 6;  // kSwiGluClamp
    o.act_limit = kActLimit;
    o.x = x_dev;
    o.ids = ids_dev;
    o.ids_stride = u * 4ULL;
    o.weights = weights_dev;
    o.weights_stride = u * 4ULL;
    for (std::size_t j = 0; j < 3; ++j) {
      o.trellis[j] = t_dev[j];
      o.trellis_pitch[j] = (j == 2) ? d_t_bytes : gu_t_bytes;
      o.suh[j] = suh_dev[j];
      o.suh_pitch[j] = ((j == 2) ? f : w) * 2ULL;
      o.svh[j] = svh_dev[j];
      o.svh_pitch[j] = ((j == 2) ? w : f) * 2ULL;
    }
    o.groups = 1;
    o.rows_max = exl3::kMoeFusedRows;
    o.tables = Allocate(Placement::kCudaMalloc, 9ULL * e * 8ULL);
    o.count = Allocate(Placement::kCudaMalloc, (e + 1ULL) * 8ULL);
    o.slot_base = Allocate(Placement::kCudaMalloc, e * 8ULL);
    o.token_sorted = Allocate(Placement::kCudaMalloc, assign * 8ULL);
    o.weight_sorted = Allocate(Placement::kCudaMalloc, assign * 2ULL);
    o.slot_of = Allocate(Placement::kCudaMalloc, assign * 4ULL);
    o.order = Allocate(Placement::kCudaMalloc, e * 4ULL);
    o.prompt_item_cap = exl3::MoeFusedPromptItemCap(tokens, kTopk, kExperts);
    const std::uint64_t xgu_bytes =
        std::max(exl3::MoeFusedPromptXguBytes(tokens, kTopk, kWidth, false),
                 exl3::MoeFusedPromptXguBytes(tokens, kTopk, kWidth, true));
    const std::uint64_t xd_bytes =
        std::max(exl3::MoeFusedPromptXdBytes(tokens, kTopk, kHidden, false),
                 exl3::MoeFusedPromptXdBytes(tokens, kTopk, kHidden, true));
    o.prompt_xgu = Allocate(Placement::kCudaMalloc, xgu_bytes);
    o.prompt_xd = Allocate(Placement::kCudaMalloc, xd_bytes);
    o.prompt_items =
        Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(o.prompt_item_cap) * 16ULL);
    o.prompt_waves = Allocate(Placement::kCudaMalloc, 256ULL);
    o.prompt_counts = Allocate(Placement::kCudaMalloc, 256ULL);

    o.y = y_f16_dev;
    o.fp8_prefill = false;
    ASSERT_TRUE(launch->PrepareMoeFused(o).has_value());
    ASSERT_TRUE(launch->MoeFused(o).has_value());
    Finish(stream_);

    o.y = y_fp8_dev;
    o.fp8_prefill = true;
    const auto fp8_res = launch->MoeFused(o);
    if (!fp8_res.has_value() && fp8_res.error().error == exl3::KernelError::kRejected) {
      GTEST_SKIP() << "device lacks hardware FP8 (kHwFp8): " << fp8_res.error().detail;
    }
    ASSERT_TRUE(fp8_res.has_value()) << fp8_res.error().detail;
    Finish(stream_);
    ASSERT_FALSE(launch->faulted());

    const std::size_t n_out = tok * w;
    const auto rb = Download(y_f16_dev, n_out * 4ULL);
    const auto gb = Download(y_fp8_dev, n_out * 4ULL);
    std::vector<float> ref(n_out);
    std::vector<float> got(n_out);
    std::memcpy(ref.data(), rb.data(), rb.size());
    std::memcpy(got.data(), gb.data(), gb.size());
    double dot = 0.0;
    double n0 = 0.0;
    double n1 = 0.0;
    for (std::size_t i = 0; i < n_out; ++i) {
      ASSERT_TRUE(std::isfinite(got[i]));
      const auto a0 = static_cast<double>(ref[i]);
      const auto a1 = static_cast<double>(got[i]);
      dot += a0 * a1;
      n0 += a0 * a0;
      n1 += a1 * a1;
    }
    const double cosine = (n0 > 0.0 && n1 > 0.0) ? (dot / std::sqrt(n0 * n1)) : 0.0;
    EXPECT_GE(cosine, 0.999) << std::format("PromptMoE FP8 tokens={} cosine={:.6f}", tokens,
                                            cosine);
  }
}

TEST_F(Exl3LinearTest, MoeFusedAccumulateOutMatchesReferenceAndSkipsMemset) {
  auto launch = Context(Placement::kCudaMalloc);
  ASSERT_NE(launch, nullptr);

  constexpr int kWidth = 512;
  constexpr int kHidden = 256;
  constexpr int kExperts = 8;
  constexpr int kTopk = 4;
  constexpr int kTokens = 160;
  constexpr int kTestBits = 4;
  constexpr llmp::format::Codebook kCb = llmp::format::Codebook::kMul1;

  const auto w = static_cast<std::uint64_t>(kWidth);
  const auto f = static_cast<std::uint64_t>(kHidden);
  const auto e = static_cast<std::uint64_t>(kExperts);
  const auto u = static_cast<std::uint64_t>(kTopk);
  const auto tok = static_cast<std::uint64_t>(kTokens);
  const std::uint64_t assign = tok * u;

  const exl3::Weights gu_proto{.k = kWidth, .n = kHidden, .bits = kTestBits, .codebook = kCb};
  const exl3::Weights d_proto{.k = kHidden, .n = kWidth, .bits = kTestBits, .codebook = kCb};
  const std::uint64_t gu_t_bytes = exl3::TrellisBytes(gu_proto);
  const std::uint64_t d_t_bytes = exl3::TrellisBytes(d_proto);

  std::uint32_t rng = 0x71c3a509U;
  auto next_u32 = [&]() {
    rng = (rng * 1664525U) + 1013904223U;
    return rng;
  };
  auto make_trellis = [&](std::uint64_t bytes) {
    std::vector<std::uint8_t> buf(bytes);
    for (std::size_t i = 0; i < bytes; i += 4) {
      const std::uint32_t v = next_u32();
      std::memcpy(buf.data() + i, &v, std::min<std::size_t>(4, bytes - i));
    }
    return buf;
  };
  auto make_halves = [&](std::size_t count, float amp) {
    std::vector<__half> out(count);
    for (auto& h : out) {
      const float v =
          (static_cast<float>(static_cast<int>(next_u32() & 1023U) - 512) / 512.0F) * amp;
      h = __float2half_rn(v);
    }
    return out;
  };

  std::array<std::uint64_t, 3> t_dev{};
  std::array<std::uint64_t, 3> suh_dev{};
  std::array<std::uint64_t, 3> svh_dev{};
  for (std::size_t j = 0; j < 3; ++j) {
    const bool down = (j == 2);
    t_dev[j] = Upload(Placement::kCudaMalloc, make_trellis(e * (down ? d_t_bytes : gu_t_bytes)));
    suh_dev[j] = Upload(Placement::kCudaMalloc, make_halves(e * (down ? f : w), 1.0F));
    svh_dev[j] = Upload(Placement::kCudaMalloc, make_halves(e * (down ? w : f), 0.25F));
  }
  const std::uint64_t x_dev = Upload(Placement::kCudaMalloc, make_halves(tok * w, 0.5F));

  // Token 0 has all-zero routing weights so PromptDown/Gather adds 0.0 to it;
  // preserving y_init bit-for-bit on token 0 proves cudaMemsetAsync was skipped.
  std::vector<std::int32_t> ids(assign);
  std::vector<float> rw(assign);
  for (int t = 0; t < kTokens; ++t) {
    for (int k = 0; k < kTopk; ++k) {
      const std::size_t idx = (static_cast<std::size_t>(t) * u) + static_cast<std::size_t>(k);
      ids[idx] = ((t * 5) + (k * 2)) % kExperts;
      rw[idx] = (t == 0) ? 0.0F : (0.1F + (0.05F * static_cast<float>(k)));
    }
  }
  const std::uint64_t ids_dev = Upload(Placement::kCudaMalloc, ids);
  const std::uint64_t weights_dev = Upload(Placement::kCudaMalloc, rw);

  const std::size_t n_out = tok * w;
  std::vector<float> y_init(n_out);
  for (std::size_t i = 0; i < n_out; ++i) {
    y_init[i] = (static_cast<float>(static_cast<int>(next_u32() & 2047U) - 1024) / 256.0F) + 0.125F;
  }

  exl3::MoeFusedOperands o{};
  o.codebook = kCb;
  o.bits_gu = kTestBits;
  o.bits_d = kTestBits;
  o.experts = kExperts;
  o.used = kTopk;
  o.tokens = kTokens;
  o.width = kWidth;
  o.hidden = kHidden;
  o.act = 0;  // SiLU
  o.x = x_dev;
  o.ids = ids_dev;
  o.ids_stride = u * 4ULL;
  o.weights = weights_dev;
  o.weights_stride = u * 4ULL;
  for (std::size_t j = 0; j < 3; ++j) {
    o.trellis[j] = t_dev[j];
    o.trellis_pitch[j] = (j == 2) ? d_t_bytes : gu_t_bytes;
    o.suh[j] = suh_dev[j];
    o.suh_pitch[j] = ((j == 2) ? f : w) * 2ULL;
    o.svh[j] = svh_dev[j];
    o.svh_pitch[j] = ((j == 2) ? w : f) * 2ULL;
  }
  o.groups = 1;
  o.rows_max = exl3::kMoeFusedRows;
  o.tables = Allocate(Placement::kCudaMalloc, 9ULL * e * 8ULL);
  o.count = Allocate(Placement::kCudaMalloc, (e + 1ULL) * 8ULL);
  o.slot_base = Allocate(Placement::kCudaMalloc, e * 8ULL);
  o.token_sorted = Allocate(Placement::kCudaMalloc, assign * 8ULL);
  o.weight_sorted = Allocate(Placement::kCudaMalloc, assign * 2ULL);
  o.slot_of = Allocate(Placement::kCudaMalloc, assign * 4ULL);
  o.order = Allocate(Placement::kCudaMalloc, e * 4ULL);
  const std::uint64_t temp_rows =
      static_cast<std::uint64_t>(o.groups) * static_cast<std::uint64_t>(exl3::kMoeFusedRows);
  const std::uint64_t state_g = Allocate(Placement::kCudaMalloc, temp_rows * w * 2ULL);
  const std::uint64_t state_u = Allocate(Placement::kCudaMalloc, temp_rows * w * 2ULL);
  const std::uint64_t interm_g = Allocate(Placement::kCudaMalloc, temp_rows * f * 2ULL);
  const std::uint64_t interm_u = Allocate(Placement::kCudaMalloc, temp_rows * f * 2ULL);
  const std::uint64_t slots = Allocate(Placement::kCudaMalloc, assign * w * 2ULL);
  const int item_cap = exl3::MoeFusedPromptItemCap(kTokens, kTopk, kExperts);
  const std::uint64_t xgu_bytes =
      std::max(exl3::MoeFusedPromptXguBytes(kTokens, kTopk, kWidth, false),
               exl3::MoeFusedPromptXguBytes(kTokens, kTopk, kWidth, true));
  const std::uint64_t xd_bytes =
      std::max(exl3::MoeFusedPromptXdBytes(kTokens, kTopk, kHidden, false),
               exl3::MoeFusedPromptXdBytes(kTokens, kTopk, kHidden, true));
  const std::uint64_t prompt_xgu = Allocate(Placement::kCudaMalloc, xgu_bytes);
  const std::uint64_t prompt_xd = Allocate(Placement::kCudaMalloc, xd_bytes);
  const std::uint64_t prompt_items =
      Allocate(Placement::kCudaMalloc, static_cast<std::uint64_t>(item_cap) * 16ULL);
  const std::uint64_t prompt_waves = Allocate(Placement::kCudaMalloc, 256ULL);
  const std::uint64_t prompt_counts = Allocate(Placement::kCudaMalloc, 256ULL);

  const auto check_mode = [&](const char* label, bool use_prompt, bool use_fp8) {
    exl3::MoeFusedOperands cfg = o;
    cfg.fp8_prefill = use_fp8;
    if (use_prompt) {
      cfg.prompt_xgu = prompt_xgu;
      cfg.prompt_xd = prompt_xd;
      cfg.prompt_items = prompt_items;
      cfg.prompt_waves = prompt_waves;
      cfg.prompt_counts = prompt_counts;
      cfg.prompt_item_cap = item_cap;
    } else {
      cfg.state_g = state_g;
      cfg.state_u = state_u;
      cfg.interm_g = interm_g;
      cfg.interm_u = interm_u;
      cfg.slots = slots;
    }
    const std::uint64_t y_ref_dev = Allocate(Placement::kCudaMalloc, n_out * 4ULL);
    cfg.y = y_ref_dev;
    cfg.accumulate_out = false;
    ASSERT_TRUE(launch->PrepareMoeFused(cfg).has_value()) << label;
    const auto ref_res = launch->MoeFused(cfg);
    if (use_fp8 && !ref_res.has_value() && ref_res.error().error == exl3::KernelError::kRejected) {
      return;
    }
    ASSERT_TRUE(ref_res.has_value()) << label << ": " << ref_res.error().detail;
    Finish(stream_);

    const std::uint64_t y_acc_dev = Upload(Placement::kCudaMalloc, y_init);
    cfg.y = y_acc_dev;
    cfg.accumulate_out = true;
    const auto acc_res = launch->MoeFused(cfg);
    ASSERT_TRUE(acc_res.has_value()) << label << ": " << acc_res.error().detail;
    Finish(stream_);
    ASSERT_FALSE(launch->faulted()) << label;

    const auto rb = Download(y_ref_dev, n_out * 4ULL);
    const auto ab = Download(y_acc_dev, n_out * 4ULL);
    std::vector<float> routed(n_out);
    std::vector<float> got(n_out);
    std::memcpy(routed.data(), rb.data(), rb.size());
    std::memcpy(got.data(), ab.data(), ab.size());

    float max_err = 0.0F;
    for (std::size_t i = 0; i < n_out; ++i) {
      ASSERT_TRUE(std::isfinite(got[i])) << label;
      const float expected = y_init[i] + routed[i];
      max_err = std::max(max_err, std::fabs(got[i] - expected));
    }
    EXPECT_LE(max_err, 1e-4F) << label << " max_err=" << max_err;
    // Token 0 has all-zero routing weights: y_init must survive intact (no memset).
    for (std::size_t c = 0; c < w; ++c) {
      EXPECT_FLOAT_EQ(got[c], y_init[c]) << label << " token0 col=" << c;
    }
  };

  check_mode("GatherFallback", /*use_prompt=*/false, /*use_fp8=*/false);
  check_mode("PromptF16", /*use_prompt=*/true, /*use_fp8=*/false);
  check_mode("PromptFp8", /*use_prompt=*/true, /*use_fp8=*/true);
}

}  // namespace
