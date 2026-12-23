// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Block-quantized KV caches (D-108; docs/engine-components.md, "State
// encodings"): attention that reads K and V in Q8_0, Q4_0, Q4_1, or NVFP4,
// and the cache stores that write them, selected by an alias's opt-in lossy
// kv_cache_encoding: "q8_0" serves D 64/128/256/512; "q4_0" serves D 64/128
// (rotated K/V); "q4_1" and "nvfp4" serve unrotated global-only hybrid KV at
// D 64/128 via native GQA-packed split-K MMA decode (with F16 decode for
// multi-row prefill and D 256).
//
//   ggml.flash_attn_ext.vec_q8_0   {flash_attn_ext}  FlashAttnVecQuant
//   ggml.flash_attn_ext.vec_q4_0   {flash_attn_ext}  FlashAttnVecQuant
//   ggml.flash_attn_ext.vec_q4_1   {flash_attn_ext}  FlashAttnVecQuant
//   ggml.flash_attn_ext.vec_nvfp4  {flash_attn_ext}  FlashAttnVecQuant
//       GGML's vector kernel at the pin over Q8_0 (Q4_0) K and V of one
//       encoding, head sizes 64, 256 (with optional positive logit softcap
//       at D=256), and 512 (template-instances/
//       fattn-vec-instance-q8_0-q8_0.cu's and q4_0-q4_0.cu's cases,
//       compiled in fattn_vec_quant.cu). The kernel reads the blocks
//       directly at any number of query rows, two to a CUDA block beyond
//       the first (upstream converts nothing for it: need_f16_K and _V are
//       false for a quantized type), quantizing Q to Q8_1 in shared memory
//       for the K product; nothing expands into device memory. Upstream's
//       own selector takes it for one or two query rows on Ada and later
//       and otherwise its tensor-core kernel, after converting K and V to
//       F16 beside the output (launch_fattn's need_f16_K, in the node's
//       extra allocation, ggml_cuda_flash_attn_ext_get_alloc_size). Here
//       attention of several query rows over Q4_0 does the same through
//       llmp.kv_decode.f16 below (components/attention.cc), a transient
//       expansion D-108 allows for prefill; Q8_0 keeps the vector kernel.
//   llmp.set_rows.quant           {set_rows}        SetRowsQuant
//   llmp.set_rows.grouped_quant   {set_rows ...}    SetRowsQuantGroup
//   llmp.rope_set_rows.quant      {rope, set_rows}  RopeSetRowsQuant
//       F32 rows stored into a Q8_0, Q4_0, Q4_1, or NVFP4 cache (Q8_0/Q4_0
//       only for RopeSetRowsQuant) at I32 or I64 row
//       indices, ggml_set_rows's shapes (one store, or 2 to 16 independent
//       ones in one launch), and NEOX RoPE's rotated rows stored so
//       (ggml.rope_set_rows.fused's contract with a quantized
//       destination). Each block of 32 values is quantized by one thread
//       with exactly the arithmetic of GGML's reference quantizers
//       (quantize_row_q8_0_ref, quantize_row_q4_0_ref, ggml-quants.c at the
//       pin; kernels/reference EncodeRows): each step an IEEE operation
//       written as an intrinsic (__fdiv_rn, __fmul_rn, __fadd_rn), so that
//       no flag contracts or approximates it. Upstream's own quantizing
//       store (set-rows.cu, k_set_rows_quant over cpy-utils.cuh) builds
//       with -use_fast_math, which allows approximate division,
//       contraction and flushing subnormals, so its agreement with the
//       reference is not guaranteed (kv_quant_gpu_test prints how many of
//       its blocks differ: none, on that corpus). The plain and grouped stores
//       compile without fast math and equal EncodeRows byte for byte on
//       finite rows, except in blocks whose scale is below F32's normal
//       range, where the reference's reciprocal scale can overflow and its
//       integer conversion of the infinite or NaN product is undefined in
//       C. The RoPE store computes the rotation as GGML's rope_neox does,
//       in a unit with GGML's device flags so that its F32 rotated values
//       are the RoPE node's bit for bit; it equals GGML's RoPE followed by
//       the plain store byte for byte except, further, in blocks holding a
//       subnormal value (which passes through an unrotated part of a head)
//       or a subnormal scale, which -ftz flushes to zero. Every block that
//       differs so has an F16 zero scale (of either sign) on both sides, so
//       it decodes to zeros either way (kv_quant_gpu_test checks it).
//   llmp.kv_decode.f16            {cpy}             KvDecodeF16
//       A contiguous Q8_0, Q4_0, Q4_1, or NVFP4 tensor (a cache's read cells),
//       or a Q8_0, Q4_0 or MXFP4 weight (attention.mla's split k_b and v_b, its
//       expanded prompt form), decoded
//       into a packed F16 tensor of its shape, for attention of several
//       query rows over F16 K and V (the transient conversion upstream's
//       launch_fattn makes for its tensor-core kernel, need_f16_K/V, here a
//       graph tensor the plan sizes and charges). Each value is d * q
//       (Q4_0: d * (q - 8); MXFP4: E2M1(q) * 2^(e - 127), NaN for e = 0xFF,
//       as the reference's E8m0ToF32), exact in F32, rounded once to F16, the
//       arithmetic of GGML's to_fp16 converters (convert.cu
//       dequantize_block); kv_quant_gpu_test checks it value for value
//       against the reference executor's decode (EncodeRows' inverse).
//
// Each check refuses, before any launch, what its kernel would not take;
// row indices read from device memory are the plan's to bound (ops.h). The
// stores never draw scratch; the attention draws the vector kernel's pool
// scratch (ops.h FlashAttnPlan), planned first.

#ifndef LLMP_KERNELS_GGML_KV_QUANT_H_
#define LLMP_KERNELS_GGML_KV_QUANT_H_

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {

class LaunchContext;

inline constexpr std::string_view kFlashAttnVecQ8Name = "ggml.flash_attn_ext.vec_q8_0";
inline constexpr std::string_view kFlashAttnVecQ4Name = "ggml.flash_attn_ext.vec_q4_0";
inline constexpr std::string_view kFlashAttnVecQ4_1Name = "ggml.flash_attn_ext.vec_q4_1";
inline constexpr std::string_view kFlashAttnVecNvfp4Name = "ggml.flash_attn_ext.vec_nvfp4";
inline constexpr std::string_view kSetRowsQuantName = "llmp.set_rows.quant";
inline constexpr std::string_view kSetRowsQuantGroupName = "llmp.set_rows.grouped_quant";
inline constexpr std::string_view kRopeSetRowsQuantName = "llmp.rope_set_rows.quant";
inline constexpr std::string_view kKvDecodeF16Name = "llmp.kv_decode.f16";
inline constexpr std::size_t kSetRowsQuantGroupMax = 16;
inline constexpr std::uint32_t kQuantStoreThreads = 256;

// Address-free launch facts the CUDA launchers derive from the checked
// descriptors. The kernels add live tensor addresses separately; these hold
// every geometry/format/launch choice that affects the kernel's reads,
// writes, and dispatch.
struct QuantStoreMemberRecipe {
  std::uint64_t values_stride[3]{};  // NOLINT(modernize-avoid-c-arrays): CUDA device-read recipe
  std::uint64_t ids_stride[3]{};     // NOLINT(modernize-avoid-c-arrays): CUDA device-read recipe
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): CUDA device-read recipe
  std::uint64_t destination_stride[3]{};
  std::uint32_t blocks_per_row = 0;
  std::uint32_t rows = 0;
  std::uint32_t planes = 0;
  std::uint32_t ids_planes = 0;
  std::uint32_t ids_batches = 0;
  std::uint32_t total_blocks = 0;
  ggml_type type = GGML_TYPE_COUNT;
  std::uint8_t index_bytes = 0;
};

struct QuantStoreLaunchRecipe {
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): CUDA device-read recipe
  QuantStoreMemberRecipe members[kSetRowsQuantGroupMax]{};
  std::uint32_t member_count = 0;
  std::uint32_t grid_x = 0;
  std::uint32_t grid_y = 0;
  std::uint32_t block_x = kQuantStoreThreads;
  std::uint32_t block_y = 1;
  std::uint32_t block_z = 1;
  std::uint32_t dynamic_shared_bytes = 0;
  std::uint64_t pool_bytes = 0;
};

struct RopeQuantStoreLaunchRecipe {
  std::uint64_t x_head_stride = 0;           // floats
  std::uint64_t x_token_stride = 0;          // floats
  std::uint64_t destination_row_stride = 0;  // bytes
  std::uint32_t blocks_per_head = 0;
  std::uint32_t blocks_per_row = 0;
  std::uint32_t total_blocks = 0;
  std::uint32_t grid_x = 0;
  std::uint32_t block_x = kQuantStoreThreads;
  std::uint32_t dynamic_shared_bytes = 0;
  std::uint64_t pool_bytes = 0;
  std::int32_t n_dims = 0;
  float freq_scale = 0;
  float ext_factor = 0;
  float attn_factor = 0;
  float theta_scale = 0;
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): passed to ggml_rope_yarn_corr_dims
  float correction_dims[2]{};
  ggml_type type = GGML_TYPE_COUNT;
  bool has_frequency_factors = false;
};

// The cache encodings RopeSetRowsQuant reads and writes (Q8_0, Q4_0).
bool KvQuantType(ggml_type type);
// The cache encodings FlashAttnVecQuant reads (Q8_0, Q4_0, Q4_1, NVFP4).
bool KvAttnQuantType(ggml_type type);
// The cache encodings SetRowsQuant and KvDecodeF16 handle (Q8_0, Q4_0, Q4_1, NVFP4).
bool KvStoreQuantType(ggml_type type);

// The quantized attention's name for K's type (kFlashAttnVecQ8Name,
// kFlashAttnVecQ4Name, kFlashAttnVecQ4_1Name, or kFlashAttnVecNvfp4Name), or
// empty for any other.
std::string_view FlashAttnVecQuantName(ggml_type k_type);

// A ggml_flash_attn_ext node: F32 Q [D, rows, heads], K and V [D, cells,
// KV heads] of one encoding (Q8_0, Q4_0, Q4_1, or NVFP4) over cells padded to
// 256, a whole number of query heads per KV head, an F16 mask [cells, >= rows]
// (rows rounded up to even from 1,024, which the mask pre-pass reads),
// optional F32 sinks, one sequence; D 64 or 128 (also 256 for Q8_0/Q4_0 and 512
// for Q8_0), a positive finite scale, a finite positive softcap at D 128 or 256
// (Q8_0/Q4_0 only; Q4_1/NVFP4 require softcap = 0), no ALiBi, F32 precision;
// F32 output [D, heads, rows]. K's and V's bases and strides whole blocks at
// each block's alignment (1 B NVFP4, 2 B Q8_0/Q4_0, 4 B Q4_1), Q and the mask
// 16-byte aligned, everything within the kernel's 32-bit arguments.
std::expected<void, KernelFailure> CheckFlashAttnVecQuant(const ggml_tensor* node);
std::expected<FlashAttnPlan, KernelFailure> PlanFlashAttnVecQuant(const LaunchContext& launch,
                                                                  const ggml_tensor* node);
// ggml_cuda_flash_attn_ext_vec_case<D, T, T> for the node's D and type T,
// drawing PlanFlashAttnVecQuant's scratch from the context's pool.
std::expected<void, KernelFailure> FlashAttnVecQuant(LaunchContext& launch, ggml_tensor* node);

// A ggml_set_rows node storing F32 rows into a Q8_0, Q4_0, Q4_1, or NVFP4
// destination at I32 or I64 indices, ggml_set_rows's shapes (the ids' channels
// and samples broadcast over the rows'): rows of whole blocks, every
// destination stride and every destination offset a whole number of blocks, at
// most 2^32 - 1 values; the destination overlapping no operand.
std::expected<void, KernelFailure> CheckSetRowsQuant(const ggml_tensor* node);
std::expected<QuantStoreLaunchRecipe, KernelFailure> DescribeSetRowsQuantLaunch(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> SetRowsQuant(LaunchContext& launch, ggml_tensor* node);

// Two to sixteen such stores, each passing CheckSetRowsQuant, no
// destination overlapping another store's destination or operands; one
// launch, its descriptors in the kernel's arguments (also under capture).
std::expected<void, KernelFailure> CheckSetRowsQuantGroup(
    std::span<const ggml_tensor* const> nodes);
std::expected<void, KernelFailure> SetRowsQuantGroup(LaunchContext& launch,
                                                     std::span<ggml_tensor* const> nodes);

// A forward NEOX RoPE (validate.h CheckRopeInput's) whose rows a set_rows
// stores, through a view flattening the packed RoPE's heads, into a
// two-dimensional Q8_0 or Q4_0 destination [D · heads, cells] at one I64
// index per token: CheckRopeSetRows's contract with a quantized
// destination, a head of whole blocks, rows and the destination's row
// stride whole blocks.
std::expected<void, KernelFailure> CheckRopeSetRowsQuant(const ggml_tensor* rope,
                                                         const ggml_tensor* set_rows);
std::expected<RopeQuantStoreLaunchRecipe, KernelFailure> DescribeRopeSetRowsQuantLaunch(
    const ggml_tensor* rope, const ggml_tensor* set_rows);
std::expected<void, KernelFailure> RopeSetRowsQuant(LaunchContext& launch, ggml_tensor* rope,
                                                    ggml_tensor* set_rows);

// A ggml_cpy node from a contiguous Q8_0, Q4_0, Q4_1, or NVFP4 source (rows of
// whole blocks, its base at the blocks' alignment) into a packed F16
// destination of its shape (src[1], which the node views, as ggml_cpy
// builds it), the destination overlapping no operand, at most 2^31 - 1
// values. Draws no scratch.
std::expected<void, KernelFailure> CheckKvDecodeF16(const ggml_tensor* node);
std::expected<void, KernelFailure> KvDecodeF16(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_KV_QUANT_H_
