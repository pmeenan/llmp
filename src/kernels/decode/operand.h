// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What the device decoders (decoders.cuh) read, shared by the host launch
// code and the device code, vendor-free: the decoders this module has, one
// per encoding and layout, the geometry each assumes, and one matrix's
// operand as every decoder takes it. The geometry is a local copy of the
// format layer's (format/encoding.h, layout.h), since device code cannot
// call its host functions; decode_test checks the copy against
// format::Info() and format::ScaleAtomOffset.

#ifndef LLMP_KERNELS_DECODE_OPERAND_H_
#define LLMP_KERNELS_DECODE_OPERAND_H_

#include <cstdint>

#ifdef __CUDACC__
#define LLMP_DECODE_HD __host__ __device__
#else
#define LLMP_DECODE_HD
#endif

namespace llmp::kernels::decode {

// The decoders, one per encoding and layout (decoders.cuh).
enum class DecoderId : std::uint8_t {
  kBf16Dense,
  kF16Dense,
  kQ8_0Blocks,        // GGML's block_q8_0: an F16 d, then 32 I8 (34 bytes)
  kNvfp4Split,        // codes K / 2 bytes a row, E4M3 scales K / 16 a row
  kNvfp4Atoms,        // codes as split, scales in CUTLASS's SM1xx atoms
  kNvfp4Interleaved,  // each row's K / 2 code bytes, then its K / 16 scales
  kNvfp4GgmlBlocks,   // GGML's block_nvfp4: four E4M3 scales, then 32 bytes
  kMxfp8Split,        // E4M3 codes K bytes a row, E8M0 scales K / 32 a row
  kMxfp8Atoms,        // codes as split, scales in CUTLASS's SM1xx atoms
  kMxfp4Split,        // E2M1 codes K / 2 bytes, E8M0 scales K / 32
  kMxfp4Atoms,        // codes as split, E8M0 scales in SM1xx atoms
  kAffineSplit,       // MLX affine: 4/8-bit codes, BF16/F16 scales and biases per group
  kQ1_0Blocks,        // GGML: F16 scale, 128 sign bits (18 bytes)
  kIq1MBlocks,        // GGML: 256 grid values in 56 bytes; F32 arithmetic
  kFp8ScaledSplit,    // E4M3 codes, F32 block scales [grid_cols, grid_rows, stacked]
  kTq1_0Blocks,       // GGML: F16 scale, 256 ternary values in 54 bytes
  kTq2_0Blocks,       // GGML: F16 scale, 256 2-bit values in 66 bytes
  kQ8_1Blocks,        // GGML: F16 delta and sum, 32 I8 quants (36 bytes)
  kQ8_KBlocks,        // GGML: F32 delta, 256 I8 quants, 16 bsums (292 bytes); F32 arithmetic
  kPq2_0Blocks,       // PrismML: F16 scale, 128 2-bit values in 34 bytes
  kAffinePermuted,    // affine split with its K axis permuted: input order[i] at stored column i
  kExl3Ring,          // EXL3 ring-trellis rows (ngram_embedding and rotated embed_tokens)
  kFitqTiles,         // FITQ 1.0/2.0 16x16 trellis tiles or plain8 (linear & heterogeneous MoE)
  kFitqRows,          // FITQ packedrow lookup rows (full + short rings)
  kCount
};

// Values one Load decodes: a segment of a row, at a multiple of it.
inline constexpr std::uint32_t kSegment = 16;

// The block geometry the decoders assume (format/encoding.h's).
inline constexpr std::uint32_t kNvfp4Block = 16;      // E2M1 codes a scale
inline constexpr std::uint32_t kMxfp8Block = 32;      // E4M3 codes a scale
inline constexpr std::uint32_t kQ8_0Block = 32;       // GGML's QK8_0
inline constexpr std::uint32_t kQ8_0BlockBytes = 34;  // sizeof(block_q8_0)
inline constexpr std::uint32_t kGgmlNvfp4Block = 64;  // GGML's QK_NVFP4
inline constexpr std::uint32_t kGgmlNvfp4BlockBytes = 36;
inline constexpr std::uint32_t kAffineBlock = 8;  // format::Info(kAffine).block_elements

inline constexpr std::uint32_t kQ1_0Block = 128;
inline constexpr std::uint32_t kQ1_0BlockBytes = 18;
inline constexpr std::uint32_t kIq1MBlock = 256;
inline constexpr std::uint32_t kIq1MBlockBytes = 56;

inline constexpr std::uint32_t kQ8_1Block = 32;
inline constexpr std::uint32_t kQ8_1BlockBytes = 36;
inline constexpr std::uint32_t kQ8_KBlock = 256;
inline constexpr std::uint32_t kQ8_KBlockBytes = 256 + 36;
inline constexpr std::uint32_t kTq1_0Block = 256;
inline constexpr std::uint32_t kTq1_0BlockBytes = 54;
inline constexpr std::uint32_t kTq2_0Block = 256;
inline constexpr std::uint32_t kTq2_0BlockBytes = 64 + 2;
inline constexpr std::uint32_t kPq2_0Block = 128;
inline constexpr std::uint32_t kPq2_0BlockBytes = 34;

// CUTLASS's SM1xx scale atoms (format/layout.h's).
inline constexpr std::uint64_t kAtomRows = 128;
inline constexpr std::uint64_t kAtomBlocks = 4;
inline constexpr std::uint64_t kAtomBytes = 512;

// format::ScaleAtomOffset, for device code: row `row`'s scale of block
// `block` in a matrix with `blocks` scales a row (a multiple of 4).
LLMP_DECODE_HD constexpr std::uint64_t AtomOffset(std::uint64_t row, std::uint64_t block,
                                                  std::uint64_t blocks) {
  return ((((row / kAtomRows) * (blocks / kAtomBlocks)) + (block / kAtomBlocks)) * kAtomBytes) +
         ((row % 32) * 16) + (((row % kAtomRows) / 32) * 4) + (block % kAtomBlocks);
}

// One matrix of a weight, as every decoder reads it: its parts' addresses
// at the matrix's share, its row length, and its tensor scale. Trivially
// copyable, the same on the host and the device: a grouped product reads
// an array of them, one per expert, from device memory.
// Operand::scale_type's bits beside the scales' element (bits 0..1 hold 1..3).
inline constexpr std::uint8_t kAffineZeroPoint = 0x80U;
inline constexpr std::uint8_t kAffineF16Tiles = 0x40U;
inline constexpr std::uint8_t kAffineFractionalOffset = 0x20U;
inline constexpr std::uint8_t kAffineI8Inputs = 0x10U;
inline constexpr std::uint8_t kAffineSignedCodes = 0x08U;
inline constexpr std::uint8_t kAffineScaleElement = 0x03U;

struct Operand {
  // kData, or kCodes for the split arrangements (split, atoms).
  // kFp8ScaledSplit: PartRole::kCodes (k * n E4M3FN bytes per matrix, 16-byte aligned).
  const std::uint8_t* data = nullptr;
  // kBlockScales for the split arrangements; unused otherwise.
  // kFp8ScaledSplit: PartRole::kBlockScales (grid_cols * grid_rows * stacked * 4
  // bytes of F32 multiplicative block scales per matrix, 4-byte aligned).
  const std::uint8_t* scales = nullptr;
  // F32 tensor scales (NVFP4's per matrix), or null: row r takes
  // tensor_scale[r / rows_per_scale].
  const float* tensor_scale = nullptr;
  // kBiases (or kZeros) for the affine encoding; unused otherwise.
  const std::uint8_t* biases = nullptr;
  std::uint32_t k = 0;               // values a row
  std::uint32_t rows = 0;            // rows of the matrix (ne[1])
  std::uint32_t rows_per_scale = 0;  // ne[1] / stacked (kFp8ScaledSplit: per_projection)
  std::uint32_t pad = 0;        // kFp8ScaledSplit: f.params.block_cols (columns per scale block)
  std::uint64_t row_bytes = 0;  // bytes of a row of `data`
  std::uint32_t scale_row_bytes = 0;  // bytes of a row of `scales` (and `biases`); kFp8ScaledSplit:
                                      // f.params.block_rows (rows per scale block)
  std::uint16_t group = 0;            // values a group (affine: 32, 64, 128, 256)
  std::uint8_t bits = 0;              // 4 or 8 bits a code (affine)
  // Affine: bits 0..1: 1 F16, 2 BF16, 3 F32 scales; | kAffineZeroPoint |
  // kAffineF16Tiles | kAffineFractionalOffset | kAffineI8Inputs |
  // kAffineSignedCodes.
  std::uint8_t scale_type = 0;
  // kAffinePermuted: the matrix's input order (K U32, format::Layout::kPermutedSplit's
  // kInputOrder): stored column i multiplies input order[i]. Null for every other decoder.
  const std::uint32_t* input_order = nullptr;
};
// Descriptor tables (the grouped product's per-expert operands) size by sizeof(Operand).
static_assert(sizeof(Operand) == 72, "Operand descriptor must be 72 bytes");

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_OPERAND_H_
