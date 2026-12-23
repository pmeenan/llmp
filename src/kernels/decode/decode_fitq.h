// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Branchless LUT-free FITQ 1.0 & 2.0 CUDA decode, rotation, A8/A16 linear,
// heterogeneous MoE grouped product, and packedrow lookup launchers.
// Vendor-free host header; CUDA implementations live in decode_fitq_*.cu.
//
// Capability-gated on execution::Feature::{kInt8Mma, kBf16Mma, kF16Mma, kPdl};
// never checks GPU architecture numbers or SKU names. All launchers are
// stream-ordered, allocation-free, and CUDA-graph capturable.

#ifndef LLMP_KERNELS_DECODE_DECODE_FITQ_H_
#define LLMP_KERNELS_DECODE_DECODE_FITQ_H_

#include <cstdint>
#include <expected>
#include <span>
#include <string>

#include "format/encoding.h"
#include "format/fitq.h"
#include "kernels/decode/launch.h"

namespace llmp::kernels::decode {

// Dense/projection FITQ matrix [n, k] (weights stored in 16x16 tiles for
// kT2..kFq6, or row-major U8[n, k] for kPlain8).
struct FitqLinearOperands {
  format::FitqCode code = format::FitqCode::kNone;
  format::AffineScale scale_dtype = format::AffineScale::kF16;
  bool input_major = false;
  bool a16_only = false;
  std::uint16_t a8_block_size = 0;  // 0 = whole-vector (FITQ 1.0); 64/128 = per-block (FITQ 2.0)
  std::uint16_t rot_in = 1;         // 1 or power of two in [64, 4096]
  std::uint16_t rot_out = 1;        // 1 or power of two in [64, 128]
  float unit = 1.0F;
  std::uint64_t n = 0;
  std::uint64_t k = 0;
  const void* streams = nullptr;    // U32 tile stream or U8 plain8 buffer
  const void* s_row = nullptr;      // F16[n] or F32[n]
  const void* in_signs = nullptr;   // optional U32[ceil(k/32)]
  const void* out_signs = nullptr;  // optional U32[ceil(n/32)]
};

// Per-expert descriptor for heterogeneous mixed-code MoE grouped products.
// Serves FITQ 1.0/2.0 layers where experts differ in trellis code and byte size.
struct alignas(16) FitqExpertDesc {
  const void* streams = nullptr;
  const void* s_row = nullptr;
  const void* in_signs = nullptr;   // optional per-expert U32[ceil(k/32)]
  const void* out_signs = nullptr;  // optional per-expert U32[ceil(n/32)]
  float unit = 1.0F;
  std::uint8_t code = 0;          // static_cast<uint8_t>(format::FitqCode)
  std::uint8_t scale_is_f32 = 0;  // 0 = F16, 1 = F32
  std::uint8_t input_major = 0;   // 0 = output-major (v1), 1 = input-major (v2)
  std::uint8_t a16_only = 0;      // 0 = A8 eligible, 1 = force A16
  std::uint16_t rot_in = 1;
  std::uint16_t rot_out = 1;
  std::uint16_t a8_block_size = 0;  // 0 = whole-vector, 64/128 = per-block
  std::uint16_t pad = 0;
};
static_assert(sizeof(FitqExpertDesc) == 48, "FitqExpertDesc must be 48 bytes");

// Heterogeneous MoE grouped product over compacted active-expert groups.
// `group_offsets[0..experts]` defines each expert's slice in `row_indices`
// (token/pair indices into `x`) and output rows of `y`.
struct FitqMoeOperands {
  std::uint32_t experts = 0;
  std::uint64_t n = 0;
  std::uint64_t k = 0;
  std::uint16_t rot_in = 1;         // shared across experts for single input rotation
  std::uint16_t rot_out = 1;        // 1 or power of two in [2, 128]
  std::uint16_t a8_block_size = 0;  // 0 = whole-vector, 64/128 = per-block
  bool a16_only = false;
  bool per_expert_in_signs = false;              // true when experts hold distinct desc[e].in_signs
  bool mixed_a16 = false;                        // true when some experts set desc[e].a16_only != 0
  const FitqExpertDesc* desc = nullptr;          // device array [experts]
  const void* in_signs = nullptr;                // optional shared fallback U32[ceil(k/32)]
  const void* out_signs = nullptr;               // optional shared fallback U32[ceil(n/32)]
  const std::uint32_t* group_offsets = nullptr;  // device [num_groups + 1]
  const std::int32_t* row_indices = nullptr;     // device [pairs]
  const std::int32_t* pair_out = nullptr;        // optional device [pairs]: scatter output row
  const std::uint32_t* active_experts = nullptr;  // optional device [num_groups]: slot -> expert ID
  std::uint32_t num_groups = 0;                   // 0 defaults to `experts`
  std::uint64_t pairs = 0;
  const float* x = nullptr;  // [x_rows, k]
  std::uint64_t x_rows = 0;
  std::uint64_t x_stride = 0;
  float* y = nullptr;  // [pairs, n]
  std::uint64_t y_stride = 0;
  void* scratch = nullptr;
  std::uint64_t scratch_bytes = 0;
  bool single_token = false;  // Down projection has one activation row per routed expert.
};

// Fused heterogeneous MoE gate+up+GLU grouped product over compacted active-expert groups.
// Supports both shared `gate.in_signs[e] == up.in_signs[e]` (1x rotation/quantization) and
// distinct `gate`/`up` `in_signs` (fused single-read preparation). Output `y` is [pairs, n].
struct FitqMoeGluOperands {
  std::uint32_t experts = 0;
  std::uint64_t n = 0;  // hidden/intermediate output width per projection (gate & up)
  std::uint64_t k = 0;
  std::uint16_t rot_in = 1;
  std::uint16_t rot_out = 1;
  std::uint16_t a8_block_size = 0;
  bool a16_only = false;
  bool per_expert_in_signs = false;
  bool shared_gate_up_in_signs = false;  // true iff gate_desc[e].in_signs == up_desc[e].in_signs
  bool mixed_a16 = false;
  std::uint8_t glu = 0;  // static_cast<std::uint8_t>(ir::GluKind)
  float limit = 0.0F;
  float up_limit = 0.0F;
  const FitqExpertDesc* gate_desc = nullptr;      // device array [experts]
  const FitqExpertDesc* up_desc = nullptr;        // device array [experts]
  const void* gate_in_signs = nullptr;            // optional shared fallback U32[ceil(k/32)]
  const void* up_in_signs = nullptr;              // optional shared fallback U32[ceil(k/32)]
  const void* gate_out_signs = nullptr;           // optional shared fallback U32[ceil(n/32)]
  const void* up_out_signs = nullptr;             // optional shared fallback U32[ceil(n/32)]
  const std::uint32_t* group_offsets = nullptr;   // device [num_groups + 1]
  const std::int32_t* row_indices = nullptr;      // device [pairs]
  const std::int32_t* pair_out = nullptr;         // optional device [pairs]
  const std::uint32_t* active_experts = nullptr;  // optional device [num_groups]
  std::uint32_t num_groups = 0;
  std::uint64_t pairs = 0;
  const float* x = nullptr;  // [x_rows, k]
  std::uint64_t x_rows = 0;
  std::uint64_t x_stride = 0;
  float* y = nullptr;  // [pairs, n]
  std::uint64_t y_stride = 0;
  void* scratch = nullptr;
  std::uint64_t scratch_bytes = 0;
};

// packedrow gather: out[i, 0..d-1] = (q - centre) * unit * F16ToF32(scale_f16[idx[i]]).
struct FitqRowsOperands {
  format::FitqCode code = format::FitqCode::kNone;
  std::uint64_t d = 0;  // positive multiple of 32
  std::uint64_t table_rows = 0;
  float unit = 1.0F;
  const void* streams = nullptr;          // U32[table_rows * words_per_row]
  const void* scale_f16 = nullptr;        // F16[table_rows]
  const std::int32_t* indices = nullptr;  // [count]
  std::uint64_t count = 0;
  float* out = nullptr;  // [count, out_stride]
  std::uint64_t out_stride = 0;
};

// Scratch bytes required for RunFitqLinear / RunFitqLinearA16 / RunFitqMoeGrouped.
// Alignment is 16 bytes for every sub-buffer.
std::uint32_t FitqGemvSplitKFactor(std::uint64_t n, std::uint64_t k, std::uint16_t a8_block_size,
                                   std::uint32_t bn);
std::uint64_t FitqLinearScratchBytes(std::uint64_t rows, std::uint64_t k,
                                     std::uint16_t a8_block_size, bool a16_only,
                                     std::uint64_t n = 0);
std::uint64_t FitqMoeScratchBytes(std::uint64_t x_rows, std::uint64_t k,
                                  std::uint16_t a8_block_size, bool a16_only,
                                  std::uint64_t pairs = 0, bool per_expert_in_signs = false,
                                  bool mixed_a16 = false);
std::uint64_t FitqMoeGluScratchBytes(std::uint64_t x_rows, std::uint64_t k,
                                     std::uint16_t a8_block_size, bool a16_only,
                                     std::uint64_t pairs, bool per_expert_in_signs,
                                     bool shared_gate_up_in_signs, bool mixed_a16);

// Standalone rotation + A8 quantization (exposed for unit testing & shared sibling reuse).
Status RunFitqRotateAndQuantizeA8(const float* x, std::uint64_t rows, std::uint64_t k,
                                  std::uint64_t x_stride, std::uint16_t rot_in,
                                  const void* in_signs, std::uint16_t a8_block_size,
                                  std::int8_t* a_s8, float* a_scale, std::int32_t* a_sum,
                                  float* x_rot_scratch, std::uint32_t device_features,
                                  Stream stream);

// Standalone rotation to FP32 (for A16 / forced-A16 paths and unit tests).
Status RunFitqRotateF32(const float* x, std::uint64_t rows, std::uint64_t k, std::uint64_t x_stride,
                        std::uint16_t rot_in, const void* in_signs, float* x_rot,
                        std::uint32_t device_features, Stream stream);

// Linear A8 (default when !a16_only and rot_in > 1) or A16 GEMV (M <= 16 or force_gemv) /
// MMA (M > 16 and !force_gemv).
Status RunFitqLinear(const FitqLinearOperands& op, const float* x, std::uint64_t rows,
                     std::uint64_t x_stride, float* y, std::uint64_t y_stride, void* scratch,
                     std::uint64_t scratch_bytes, std::uint32_t device_features, Stream stream,
                     bool force_gemv = false);

// Forced A16 linear path (for a16_only tensors, rot_in == 1, and BF16 MMA parity tests).
Status RunFitqLinearA16(const FitqLinearOperands& op, const float* x, std::uint64_t rows,
                        std::uint64_t x_stride, float* y, std::uint64_t y_stride, void* scratch,
                        std::uint64_t scratch_bytes, std::uint32_t device_features, Stream stream,
                        bool force_gemv = false);

// Internal GEMV and MMA launchers (used by RunFitqLinear and unit tests).
Status RunFitqGemvA8(const FitqLinearOperands& op, const std::int8_t* a_s8, const float* a_scale,
                     const std::int32_t* a_sum, std::uint64_t rows, float* y,
                     std::uint64_t y_stride, std::uint32_t device_features, Stream stream,
                     float* splitk_scratch = nullptr, std::uint64_t splitk_scratch_bytes = 0);
Status RunFitqGemvA16(const FitqLinearOperands& op, const float* x_rot, std::uint64_t rows,
                      float* y, std::uint64_t y_stride, std::uint32_t device_features,
                      Stream stream);
Status RunFitqMmaA8(const FitqLinearOperands& op, const std::int8_t* a_s8, const float* a_scale,
                    const std::int32_t* a_sum, std::uint64_t rows, float* y, std::uint64_t y_stride,
                    std::uint32_t device_features, Stream stream);
Status RunFitqMmaA16(const FitqLinearOperands& op, const float* x_rot, std::uint64_t rows, float* y,
                     std::uint64_t y_stride, std::uint32_t device_features, Stream stream);

// Heterogeneous MoE grouped product (mixed FITQ codes across experts in one layer).
Status RunFitqMoeGrouped(const FitqMoeOperands& op, std::uint32_t device_features, Stream stream);

// Fused heterogeneous MoE gate + up + GLU activation grouped product.
Status RunFitqMoeGluGrouped(const FitqMoeGluOperands& op, std::uint32_t device_features,
                            Stream stream);

// packedrow gather (full + short-ring tail support).
Status RunFitqRows(const FitqRowsOperands& op, Stream stream);

// Persistent device descriptor table management owned by ResidentRuntime
// (allocated at Bind() with zero queueing; uploaded once stream-ordered from
// pinned host memory outside capture; freed only when ResidentRuntime retires).
Status CheckFitqStreamNotCapturing(int device, Stream stream);
std::expected<void*, std::string> AllocateFitqExpertDescsDevice(int device, std::size_t bytes);
void FreeFitqExpertDescsOnDevice(int device, void* device_ptr);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_DECODE_FITQ_H_
