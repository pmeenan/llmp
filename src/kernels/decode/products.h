// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Products over weights in their stored encodings (D-108;
// docs/engine-components.md#weight-and-state-formats), vendor-free: a block
// decoder per encoding and layout (decoders.cuh) under shared templates
// (templates.cuh), so every product shape runs from the decoder alone and
// a weight is never expanded into device memory. CUDA builds only.
//
// Decoders: BF16 and F16 dense; Q8_0 in GGML's blocks; NVFP4 split, in
// CUTLASS's scale atoms, row-interleaved and in GGML's blocks (with or
// without a tensor scale); MXFP8 and MXFP4 split and in scale atoms;
// affine split with its explicit per-group scales/biases; FP8 scaled split
// with F32 multiplicative block scales; Q1_0 and IQ1_M.
// Templates:
//   RunVector     decode-shaped products, 1 to 16 input rows;
//   RunVectorGlu  the same over a gate and an up weight (each its own
//                 format) into a GLU of the two;
//   RunMatrix     1 to kMaxMatrixRows input rows: tiles decoded to shared memory
//                 and multiplied with mma.sync (sm_80 on), or with F32 FMA;
//   RunGrouped    an expert worklist's rows, each expert its own weight;
//   RunRows       rows gathered by index, decoded to F32.
//
// Arithmetic. Every decoder decodes a value exactly as the CPU reference
// (kernels/reference/decode.h) does before the tensor scale (code times
// block scale is exact in F32 for these encodings), and the tensor scale
// multiplies each output once. The vector templates and the FMA matrix
// path keep the inputs in F32 and sum in F32. The mma path rounds inputs
// to the decoder's matrix element: BF16 for BF16, NVFP4 and MXFP8 weights
// (whose decoded values are exactly BF16, MXFP8's for block scales from
// 2^-124 to 2^119), F16 for F16, Q1_0 and Q8_0 weights (Q8_0's d · q rounded to F16, as
// GGML's dequantization to F16 rounds it); it sums in F32. On the F16 path
// an input of magnitude 65520 or more rounds to infinity, as on GGML's F16
// path. IQ1_M uses only F32 tiles (including grouped), with no MMA path.
// Each product is
// row-invariant: an input row's outputs do not depend on the other rows or
// how many there are (D-092).
//
// Inputs are F32 rows (16-byte aligned, a row stride that is a multiple
// of 4 floats); outputs are F32. A weight's part addresses must be aligned
// for its decoder's loads (16 bytes for dense, MXFP8 and 8-bit affine
// codes, 8 for NVFP4 and 4-bit affine codes, 4 for GGML's NVFP4 blocks,
// tensor scales and F32 affine scales, 2 for Q8_0's blocks and other
// scales). Every Run checks its operands completely and refuses, with
// nothing queued, a format without a decoder, parts that do not hold the
// format's bytes, misaligned addresses, a K that is not a multiple of the
// decoder's segment, or sizes the kernels cannot index; then it only
// queues the kernel on `stream` (a cudaStream_t): completion is the
// caller's. Device data a product reads (a worklist, ids, the grouped
// product's operands' K and N) is checked on the device: out-of-range
// entries are skipped or reported, never read past. No Run allocates
// device memory, and each queues one kernel, so it can be captured into a
// graph; except that an act-order weight (format::Layout::kPermutedSplit,
// D-133) takes the caller's scratch: its product first gathers the input by
// the weight's input order into it (an entry past K reads 0), then runs the
// affine.split decoder over the same stored bytes (two launches; a GLU's
// gate and up gather each by its own order, three, or once when both bind
// one stored order, two). Permuted*Scratch give the bytes (the most a call
// uses), 16-byte aligned and apart from the input and output.

#ifndef LLMP_KERNELS_DECODE_PRODUCTS_H_
#define LLMP_KERNELS_DECODE_PRODUCTS_H_

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "format/encoding.h"
#include "format/tensor_format.h"
#include "ir/op.h"
#include "kernels/decode/launch.h"
#include "kernels/decode/operand.h"

namespace llmp::kernels::decode {

// One part of a weight on the device: all of its matrices' bytes.
struct DevicePart {
  format::PartRole role = format::PartRole::kData;
  const void* address = nullptr;
  std::uint64_t bytes = 0;
};

// Matrix `matrix` of a weight of format `format` whose parts are `parts`.
struct Weight {
  format::TensorFormat format{};
  std::span<const DevicePart> parts;
  std::uint64_t matrix = 0;
};

// The decoder a format takes, if the module has one.
std::optional<DecoderId> DecoderOf(const format::TensorFormat& format);
std::string_view DecoderName(DecoderId id);  // "nvfp4.scale_atoms"
format::Encoding DecoderEncoding(DecoderId id);
format::Layout DecoderLayout(DecoderId id);
// The multiple of K a decoder's rows must be: its blocks, scale atoms and
// 16-value segments.
std::uint32_t DecoderKMultiple(DecoderId id);
// Matrix arithmetic: "bf16", "f16", or "f32" (no MMA instantiation).
std::string_view DecoderMmaElement(DecoderId id);
bool DecoderHasMma(DecoderId id);

// One matrix of a weight as the device decoders read it, checked: a
// decoder exists, the parts hold the format's bytes (format::PartsOf) with
// each role once, the matrix exists, and the addresses are aligned. The
// grouped product takes one per expert in device memory.
std::expected<Operand, std::string> OperandOf(const Weight& weight);

// y[t, j] = Σ_k W[first + j, k] · x[t, k] (times the weight's tensor
// scale of row first + j), for t < rows and j < outputs; row t of x at
// x + t · x_stride, of y at y + t · y_stride.
struct Product {
  Weight weight{};
  std::uint64_t first = 0;
  std::uint64_t outputs = 0;
  const float* x = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t x_stride = 0;
  float* y = nullptr;
  std::uint64_t y_stride = 0;
  // An act-order weight's gathered input (PermutedProductScratch bytes).
  void* scratch = nullptr;
  std::uint64_t scratch_bytes = 0;
  VectorPath vector_path = VectorPath::kAuto;  // launch.h
  std::uint32_t vector_split = 0;              // launch.h
  std::uint32_t vector_cluster = 0;            // launch.h
  std::uint32_t vector_input = 0;              // launch.h (benchmarks)
  std::uint32_t vector_mtile = 0;              // launch.h (benchmarks, tests)
  std::uint32_t gemm_tile = 0;                 // RunFp8Gemm: fp8_gemm.h tile_m (benchmarks, tests)
  std::uint32_t gemm_swizzle = 0;              // RunFp8Gemm: fp8_gemm.h swizzle (benchmarks)
  // RunFp8Gemm only (XM4). With `up`, the input is glu(x, up) (x the GLU's
  // gate, rows of up at up_stride floats; `glu` not swapped), computed as
  // GGML's GLU computes it while it is quantized. With `c`, y = the product
  // + c (rows at c_stride floats, apart from y), added in the epilogue.
  const float* up = nullptr;
  std::uint64_t up_stride = 0;
  // Optional 3D interleaved head layout for F32 GLU gate (`x`): [x_head_dim, heads, rows]
  // with head pitch x_head_stride (floats) and row pitch x_stride (floats).
  std::uint32_t x_head_dim = 0;
  std::uint64_t x_head_stride = 0;
  ir::GluParams glu{};
  const float* c = nullptr;
  const void* c_bf16 =
      nullptr;  // RunFp4Gemm: BF16 residual rows (16-byte aligned, outputs/stride % 8 == 0)
  std::uint64_t c_stride = 0;
  // RunFp8Gemm only (XM1): x's rows already quantized (RunFp8Prepare's
  // payload, ir::Fp8PreparedBytes), its codes and scales; the GEMM reads
  // them instead of quantizing x (no `up`), x only checked.
  const void* prepared_codes = nullptr;
  const float* prepared_scales = nullptr;
  // RunDequantGemm (Q35-MLX-PF2) / RunFp4Gemm GLU (Q27-NV4-BF16): x's rows in
  // BF16 (16-byte aligned). For RunFp4Gemm GLU, up_bf16 holds up in BF16.
  // For RunFp4Gemm / RunFp8Gemm plain/prepared, y_bf16 holds BF16 output.
  const void* x_bf16 = nullptr;
  const void* up_bf16 = nullptr;
  // RunDequantGemm (Q35-MLX-PF4, 4-byte aligned) / RunFp4Gemm / RunFp8Gemm
  // (Q27-NV4-BF16, 16-byte aligned): BF16 output rows.
  void* y_bf16 = nullptr;
  // RunDequantGemmHcMix: BF16 normed streams xn [4 * outputs, rows] (contiguous, 4-byte aligned).
  const void* hc_normed = nullptr;
  // F12-MLX-SPEED: D-126 gated single-part BF16 input rounding in RunVector.
  bool bf16_input_truncation = false;
  // kVectorRelu2: bit-exact max(out, 0)^2 epilogue in registers before storing y.
  bool relu2 = false;
  // RunDequantGemm: allow declared W8A8 FP8 activation quantization when the
  // resolved policy enables declared FP8 inputs (false for fp8_activation_encoding="bf16").
  bool allow_fp8_inputs = true;
  // RunDequantGemm: when true (set by selected .w8a8 forms), refuse instead of
  // silently falling back to W8A16 if the W8A8 FP8 MMA path cannot launch.
  bool require_fp8_inputs = false;
};

// The scratch an act-order product takes: rows · K F32 (a GLU's twice; a
// grouped product's pairs · K F32 and pairs I32 row indices, padded to 16).
std::uint64_t PermutedProductScratch(std::uint64_t k, std::uint64_t rows);
std::uint64_t PermutedGluScratch(std::uint64_t k, std::uint64_t rows);
std::uint64_t PermutedGroupedScratch(std::uint64_t k, std::uint64_t pairs);

// The scratch an affine weight's decode product (vector or, with `glu`,
// vector_glu) of `rows` rows takes at most: an act-order weight's gathered
// input (PermutedProductScratch or PermutedGluScratch, rounded up to 256
// bytes), then the tensor-core form's input prepared once for all its
// blocks (F11-2d, launch.h AffinePreparedBytes). 0 for other formats. With
// less (or none), RunVector and RunVectorGlu still run: each block of the
// tensor-core form prepares its input itself, to the same values.
std::uint64_t AffineVectorScratch(const format::TensorFormat& format, std::uint64_t k,
                                  std::uint64_t rows, bool glu);
std::uint64_t AffineMultiVectorScratch(const format::TensorFormat& format, std::uint64_t k,
                                       std::uint64_t rows, std::uint32_t num_projs);

// Decode-shaped: 1 to 16 rows, each weight byte read once.
//
// NVFP4 numerical contract (RunVector / RunVectorGlu):
// - Preserves full F32 input and scale range: no spurious Inf/NaN from FP16
//   narrowing, no 0*Inf on zero-weight lanes, and no premature subnormal flush.
//   Inputs outside the product-safe F32 window (|tensor_scale| outside
//   [2^-64, 2^65) or |x| outside {0} U [2^-45, 2^18], or non-finite) use a
//   wide binary64 fallback carrying double partials through the final reduction.
// - Guarantees in-place residual safety (c == y), fixed-plan launch
//   determinism, and D-092 bitwise row invariance where advertised.
// - Does not guarantee arbitrary exact-zero catastrophic cancellation recovery
//   inside FP16-input/FP32-accumulating MMA or F32 vector paths; cancellation
//   error is bounded by the Higham forward-error budget O(eps) * sum(|w_i x_i|).
Status RunVector(const Product& product, Stream stream);
// Decode-shaped: 2 to 4 sibling 4-bit affine projections sharing one input x (e.g. Q/K/V/gate).
inline constexpr std::uint32_t kMaxMultiVectorProjs = 4;
struct MultiProduct {
  std::array<Weight, kMaxMultiVectorProjs> weights;
  std::array<std::uint64_t, kMaxMultiVectorProjs> first{};
  std::array<std::uint64_t, kMaxMultiVectorProjs> outputs{};
  std::array<float*, kMaxMultiVectorProjs> y{};
  std::array<std::uint64_t, kMaxMultiVectorProjs> y_stride{};
  std::uint32_t num_projs = 0;
  const float* x = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t x_stride = 0;
  void* scratch = nullptr;
  std::uint64_t scratch_bytes = 0;
  bool bf16_input_truncation = false;
};
Status RunVectorMulti(const MultiProduct& product, Stream stream);
// Decode-shaped (1 to 16 rows) with block-32 INT8 activation quantization into
// caller scratch + dp4a (Q1_0 and PQ2_0; F9b-SPEED).
struct GluProduct;
std::uint64_t VectorQ8Scratch(std::uint64_t k, std::uint64_t rows);
Status RunVectorQ8(const Product& product, Stream stream);
Status RunVectorGluQ8(const GluProduct& product, Stream stream);
Status RunQ8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                    void* out, std::uint64_t out_bytes, ir::Q8PrepareLayout layout, Stream stream);
Status RunPreparedVectorQ8(const Product& product, const void* prepared,
                           std::uint64_t prepared_bytes, Stream stream);

enum class MatrixPath : std::uint8_t { kMma, kFma };
Status RunMatrix(const Product& product, MatrixPath path, Stream stream);

// Prefill-sized products of affine weights (F11-2a) and of GGML's block_nvfp4
// (Q35PF, the GB10, no tensor scale; gated off in the planner)
// (Template::kDequantGemm): the input rounded to F16 for a format with
// f16_activations, else BF16 (gathered by
// the input order first for act-order weights), then for each slice of at
// most DequantGemmSlice output rows, that slice decoded to the same element
// and one cuBLAS GEMM (F32 compute and output) into y. Scratch: the input's
// rows · K elements (rounded up to 256 bytes), then one slice's. `blas` is the
// step program's cuBLAS handle (kernels/ggml/cublas.h), bound to `stream`.
// Other weights are refused, with nothing queued, as RunMatrix refuses.
inline constexpr std::uint64_t kDequantSliceBytes = std::uint64_t{64} << 20U;
// The rows from which the planner prefers it to the tile template
// (implementations.cc), measured on the GB10 (docs/experiments/m35-f11-2a): the
// smallest measured count (32 to 4096, doubling) from which it is faster in every
// Llama 3.3 70B shape of AWQ's and MLX's formats (at 256 rows q_proj and
// down_proj are still 8-17% slower).
inline constexpr std::uint32_t kDequantGemmMinRows = 512;
std::uint64_t DequantGemmSlice(std::uint64_t k, std::uint64_t outputs);
std::uint64_t DequantGemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                                 bool bf16_input = false, bool permuted = false);
Status RunDequantGemm(const Product& product, void* blas, Stream stream);
// Prefill: fused 4-bit MLX BF16 hc_up + 4-stream HcMixBf16 epilogue (W13B).
// `product.outputs` is width W (weight has 4 * W rows; hc_normed is BF16 [4 * W, rows]).
Status RunDequantGemmHcMix(const Product& product, Stream stream);

// Prefill-sized block-FP8 products of a weight whose checkpoint declares FP8
// activations (format::EncodingParams::fp8_inputs; slice FP8P,
// Template::kFp8Gemm; fp8_gemm.h): the input quantized per row and 128-value
// group to E4M3 with F32 scales, as the checkpoint defines it, then CUTLASS's
// SM120 blockwise-scaled FP8 GEMM (F32 output) into y. sm_121a only. The
// weight's blocks are 128 x 128; K, the outputs, their first row and each
// stacked projection's rows multiples of 128; y 16-byte aligned
// with a row stride a multiple of 4. Scratch: the input's rows · K codes and
// K / 128 · rows scales (each rounded up to 256 bytes), then CUTLASS's
// workspace (Fp8GemmScratch). Refused, with nothing queued, as RunMatrix
// refuses, and for any other weight.
// A Product's `up` (XM4, Template::kFp8GluGemm) quantizes the GLU of x and
// up instead of x, never storing it (fp8_gemm.h GluQuantize: the same codes
// as GGML's GLU into an F32 tensor, then the quantization); its `c`
// (Template::kFp8GemmAdd, or the GLU's with a residual) is added in
// CUTLASS's epilogue (the same F32 sums as the product then an add).
// Fp8GemmScratch's `residual` sizes the workspace of that form.
// The rows from which the planner prefers it to the vector/tile templates
// (implementations.cc), measured on the GB10 (docs/experiments/m35-fp8p,
// screen1): from 16 rows (the smallest measured) it is 1.6-11x the tiles with
// disjoint ranges on all 14 shapes (Qwen3.8-27B's, MiMo-V2.6's, DeepSeek
// V3's); non-row-invariant plans enter at 16 rows, while D-092 row-invariant
// verify plans stay on the vector kernels.
inline constexpr std::uint32_t kFp8GemmMinRows = 16;
// The XM4 GLU fused form (GLU into the input quantization) runs from here
// (measured, docs/experiments/m35-xm4 screen, GB10): at 1024 rows and above
// each form is 1.08-1.76x the separate operations with disjoint ranges on all
// six shapes; below it MiMo shared down GLU is 0.905x at 512.
// Lowered from 1024 to kFp8GemmMinRows (16) so FP8 MLP layers consistently
// use kFp8GluGemm + bf16_glu_inputs across all prefill/warm-hit row counts
// without crossing an F32<->BF16 rounding cliff at 1024 rows.
inline constexpr std::uint32_t kFp8FusedMinRows = kFp8GemmMinRows;
// Row threshold for dequant_gemm.fp8_scaled.split.w8a8 on kHwFp8 GPUs without
// TMA (e.g. sm_89), independent of affine kDequantGemmMinRows.
inline constexpr std::uint32_t kFp8W8A8MinRows = 128;
// The residual-only epilogue fusion (Template::kFp8GemmAdd) wins with disjoint
// ranges on all three measured o_proj+add shapes from 512 rows on GB10
// (dsv3 1.131x, mimo 1.048x, qwen27 1.103x at 512; 0.926-1.016x at 32-256).
inline constexpr std::uint32_t kFp8AddMinRows = 512;
// `prepared` (XM1): of a Product with prepared rows, only the workspace.
// `tensor_scaled` (NV4P, Fp8TensorScaled): the weight's scale grid too.
std::uint64_t Fp8GemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                             bool residual = false, bool prepared = false,
                             bool tensor_scaled = false, bool bf16_out = false);
// NV4P: an fp8_scaled weight of one block a projection (ModelOpt's FP8: one
// scale a matrix), which the GEMM reads as a 128 x 128 grid of that scale.
bool Fp8TensorScaled(const format::TensorFormat& format);
// Whether a product of this weight, slice and output fits the GEMM (the
// checks RunFp8Gemm makes of the weight and output geometry).
bool Fp8GemmFits(const format::TensorFormat& format, std::uint64_t first, std::uint64_t outputs);
Status RunFp8Gemm(const Product& product, Stream stream);
// XM1 (Template::kPrepareFp8Rows): RunFp8Gemm's input quantization alone,
// rows of x (row t at x + t · x_stride) into `payload` laid out as
// ir::Fp8PreparedBytes describes (codes, then from the next 256 bytes the
// scales, exactly the scratch RunFp8Gemm quantizes into), so that every
// product of x reads one quantization (Product::prepared_codes and
// prepared_scales), bit for bit its own. The payload 16-byte aligned, apart
// from x. Refused, with nothing queued, otherwise.
Status RunFp8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                     void* payload, std::uint64_t payload_bytes, Stream stream);
// Fused rms_norm(x, eps) * weight + RunFp8Prepare into `payload` (and, when
// `normed` is non-null, contiguous [k, rows] normed output in BF16 when
// `norm_bf16` is true, else F32). Bit-identical to GGML rms_norm_f32 +
// RunFp8Prepare (+ ToBf16).
Status RunRmsNormFp8Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                            const float* weight, float eps, std::uint64_t k, void* payload,
                            std::uint64_t payload_bytes, void* normed, bool norm_bf16,
                            Stream stream);
// Fused rms_norm(x, eps) * weight + RunFp8Prepare + two small BF16 linear
// projections (e.g. GDN alpha/beta) without materializing normed BF16 rows.
Status RunRmsNormFp8PrepareBf16Projs(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                                     const float* weight, float eps, std::uint64_t k, void* payload,
                                     std::uint64_t payload_bytes, const void* w0, std::uint64_t n0,
                                     const void* w1, std::uint64_t n1, float* y0, float* y1,
                                     Stream stream);

// Prefill-sized NVFP4 products of a weight whose checkpoint declares FP4
// activations (format::EncodingParams::fp4_inputs with its tensor scale, in
// scale atoms; slice NV4P, Template::kFp4Gemm; fp4_gemm.h), the W4A4
// counterpart of RunFp8Gemm: the input quantized per row to NVFP4 as
// llmp.nvfp4.gemm.cutlass quantizes it, then CUTLASS's SM120 block-scaled
// NVFP4 GEMM (F32 output, the row scale times the tensor scale in the
// epilogue) into y, the same sums. sm_121a only. K a multiple of 64, the
// outputs a multiple of 4 within one stacked projection, their first row a
// multiple of 128 (or 0); y 16-byte aligned with a row stride a multiple of
// 4. Scratch: Fp4GemmScratch (the rows' codes, atoms and alphas, then
// CUTLASS's workspace). A Product's `up` (Template::kFp4GluGemm) quantizes
// glu(x, up) as computed, its `c` (Template::kFp4GemmAdd, or the GLU's with
// a residual) is added in the epilogue, and its `prepared_codes`
// (Template::kPreparedFp4Gemm: RunFp4Prepare's payload, ir::
// Fp4PreparedBytes) replace the quantization, the GEMM's alphas then formed
// from the payload's row scales in the scratch. Refused, with nothing
// queued, as RunFp8Gemm refuses.
// The plain form runs from the rows of the GEMM it replaces (kernels/common/
// nvfp4_gemm_band.h Nvfp4GemmMinRows); the residual form (fp4_gemm_add) wins
// with disjoint ranges on GB10 from 4 to 64 rows (1.045x to 1.131x) and from
// 512 to 8,192 rows (1.311x to 1.414x) on Qwen3.8-27B and Llama 3.3 70B o_proj
// (benchmarks/decode_templates --case fp4_fused); AcceptsFp4GemmAdd excludes
// (64, 512) for F32 residuals where 128/256 rows dip (0.910x-0.978x).
inline constexpr std::uint32_t kFp4AddMinRows = 4;
// The GLU form (fp4_glu_gemm, with its residual) from here, at an input row
// of fp4::kOnePassMinK to kOnePassMaxK values (implementations.cc
// AcceptsFp4GluGemm): where its quantization reads each GLU value once
// (fp4_quant.cu QuantizeRowsOnePass, slice nv4bias) it ran 1.10x to 1.55x
// the separate ggml.swiglu, llmp.nvfp4.gemm.cutlass and ggml.add from 128
// to 8,192 rows on both measured down projections (Qwen3.8-27B K 17,408,
// Llama 3.3 70B K 28,672; ranges disjoint; 1.049x at 64 rows on the 27B's),
// GB10, benchmarks/decode_templates --case fp4_fused, docs/experiments/
// m35-nv4bias. Before the one-pass quantization it ran 0.87x to 0.99x from
// 256 rows (NV4P; 0.92x to 1.03x in this slice's screen of main) and was
// not declared.
inline constexpr std::uint32_t kFp4GluMinRows = 4;
std::uint64_t Fp4GemmScratch(std::uint64_t k, std::uint64_t outputs, std::uint64_t rows,
                             bool residual = false, bool prepared = false, bool bf16_out = false,
                             bool bf16_c = false, bool relu2 = false);
// Whether a product of this weight, slice and output fits the GEMM.
bool Fp4GemmFits(const format::TensorFormat& format, std::uint64_t first, std::uint64_t outputs);
Status RunFp4Gemm(const Product& product, Stream stream);
// Template::kPrepareFp4Rows: RunFp4Gemm's input quantization alone, rows of
// x into `payload` laid out as ir::Fp4PreparedBytes describes (fp4_gemm.h
// RowsLayout: codes, atoms, then each padded row's scale), so that every
// product of x reads one quantization, bit for bit its own. The payload
// 16-byte aligned, apart from x.
Status RunFp4Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride, std::uint64_t k,
                     void* payload, std::uint64_t payload_bytes, Stream stream);
// Fused rms_norm(x, eps) * weight + RunFp4Prepare into `payload` (and, when
// `normed` is non-null, contiguous [k, rows] normed output in BF16 when
// `norm_bf16` is true, else F32). Bit-identical to GGML rms_norm_f32 +
// RunFp4Prepare (+ ToBf16).
Status RunRmsNormFp4Prepare(const float* x, std::uint64_t rows, std::uint64_t x_stride,
                            const float* weight, float eps, std::uint64_t k, void* payload,
                            std::uint64_t payload_bytes, void* normed, bool norm_bf16,
                            Stream stream);

// out[t, j] = glu(gate[t, j], up[t, j]) of the two products' rows
// gate_first + j and up_first + j (one weight may be both, as a stacked
// gate and up), 1 to 16 rows; the weights may differ in format, not in K.
// The caller resolves ir::GluParams::swapped into the two (refused here).
struct GluProduct {
  Weight gate{};
  std::uint64_t gate_first = 0;
  Weight up{};
  std::uint64_t up_first = 0;
  std::uint64_t outputs = 0;
  ir::GluParams glu{};
  const float* x = nullptr;
  const void* x_bf16 = nullptr;
  std::uint64_t rows = 0;
  std::uint64_t x_stride = 0;
  float* y = nullptr;
  void* y_bf16 = nullptr;
  std::uint64_t y_stride = 0;
  void* scratch = nullptr;  // act-order gate and up: PermutedGluScratch bytes
  std::uint64_t scratch_bytes = 0;
  VectorPath vector_path = VectorPath::kAuto;
  std::uint32_t vector_split = 0;
  std::uint32_t vector_cluster = 0;
  std::uint32_t vector_input = 0;  // launch.h (benchmarks)
  // F12-MLX-SPEED: D-126 gated single-part BF16 input rounding in RunVectorGlu.
  bool bf16_input_truncation = false;
  // RunDequantGemmGlu: allow declared W8A8 FP8 activation quantization when the
  // resolved policy enables declared FP8 inputs (false for fp8_activation_encoding="bf16").
  bool allow_fp8_inputs = true;
  // RunDequantGemmGlu: when true (set by selected .w8a8 forms), refuse instead
  // of silently falling back to W8A16 if the W8A8 FP8 MMA path cannot launch.
  bool require_fp8_inputs = false;
};
Status RunVectorGlu(const GluProduct& product, Stream stream);
Status RunDequantGemmGlu(const GluProduct& product, Stream stream);

// An expert worklist's products: for each expert e, its pairs p in
// [offsets[e], offsets[e + 1]) compute y[pair_out[p] (or p), j] = Σ_k
// W_e[first + j, k] · x[pair_rows[p], k]. `format` is the experts' format
// (its decoder, K and N) and `experts` a device array of `experts_count`
// operands of it (OperandOf: one matrix each, any base address each),
// whose addresses the device trusts as OperandOf made them. offsets,
// pair_rows and pair_out are device I32 arrays; the device skips an expert
// whose operand's K or N is not the format's, a pair past `pairs`, and one
// naming a row past x_rows or y_rows. `rows_hint`, the pairs
// an expert is expected to have, picks the tile (16 or 64 rows); with
// `by_rows` (the `.rows` declaration, not row-invariant), a hint the
// decoder's screen measured faster runs the vector form instead
// (launch.h GroupedVectorRows) (Q35-C9: a warp
// an output row over the expert's pairs, F32 inputs; each pair's sums then
// differ from the tiles' BF16 or F16 ones in their last bits).
struct GroupedProduct {
  format::TensorFormat format{};
  const Operand* experts = nullptr;
  std::uint64_t experts_count = 0;
  std::uint64_t first = 0;
  std::uint64_t outputs = 0;
  const std::int32_t* offsets = nullptr;
  const std::int32_t* pair_rows = nullptr;
  const std::int32_t* pair_out = nullptr;
  // Optional compacted device tile-descriptor table from PrepareResidentRoute
  // (tile_descs[0..*tile_count - 1], each of height tile_m). When set and
  // tile_m matches the pipe tile height, AffineGroupedPipeKernel launches
  // directly over the compacted tile list with zero empty expert CTAs.
  const GroupedTileDesc* tile_descs = nullptr;
  const std::uint32_t* tile_count = nullptr;
  std::uint32_t tile_m = 0;
  std::uint64_t pairs = 0;
  const float* x = nullptr;
  const void* x_bf16 =
      nullptr;  // Q35-MLX-PF3: BF16 input rows (16-byte aligned, x_stride % 8 == 0)
  std::uint64_t x_rows = 0;
  std::uint64_t x_stride = 0;
  float* y = nullptr;
  void* y_bf16 =
      nullptr;  // Q35-MLX-PF3: BF16 output rows (RunGrouped/RunGroupedGlu; 4-byte aligned)
  std::uint64_t y_rows = 0;
  std::uint64_t y_stride = 0;
  std::uint64_t rows_hint = 0;
  bool by_rows = false;
  // Declared-W8A8 block-FP8 Tensor-Core grouped prefill (kHwFp8 + kDeclaredFp8Inputs).
  bool fp8_w8a8 = false;
  // RunGroupedGlu (Fp8ScaledSplit + fp8_w8a8): emit inline-quantized
  // contiguous expert-sorted (a_q, a_sc) directly into `y` instead of F32.
  bool fp8_sorted_out = false;
  // RunGrouped/RunGroupedCombine (Fp8ScaledSplit + fp8_w8a8): `x` already holds
  // contiguous expert-sorted (a_q, a_sc) from `fp8_sorted_out`.
  bool fp8_sorted_in = false;
  // Tests and benchmarks: the vector form at a hint of 1 to 8 whatever the
  // decoder's screen and device.
  bool force_vector = false;
  // Tests and benchmarks: the 64-row tile form (launch.h PipeTaken):
  // 0 the device's choice, 1 TileKernel, 2 GroupedPipeKernel.
  std::uint8_t tile_form = 0;
  void* scratch = nullptr;  // act-order experts: PermutedGroupedScratch bytes
  std::uint64_t scratch_bytes = 0;
  // RunGroupedGlu: the up weight's experts (slot for slot with `experts`, of
  // up_format, the gate's decoder and shape), the GLU (ir::GluKind), its limits
  // (kSwiGluClamp / kSwiGluSoftcap), and an optional per-group F32 scalar scale
  // applied before kRelu2, or paired gate/up scales before SwiGLU or its
  // clamp (length `experts_count`, in compact descriptor order). Stacked
  // weights retain their full descriptor and start up at the second half.
  const Operand* up_experts = nullptr;
  format::TensorFormat up_format{};
  std::uint8_t glu = 0;
  float limit = 0.0f;
  float up_limit = 0.0f;
  const float* up_scale = nullptr;
  const float* gate_scale = nullptr;
  bool stacked_gate_up = false;
  // RunGroupedCombine: initializes F32 y [outputs, tokens] with optional
  // shared * sigmoid(shared_gate) (or 0), then weighted F32 scatter-add
  // (red.add.f32) directly into F32 y.
  const float* combine_weights = nullptr;
  const float* combine_shared = nullptr;
  const float* combine_shared_gate = nullptr;
  std::uint64_t combine_used = 0;
};
Status RunGrouped(const GroupedProduct& product, Stream stream);

// fused.mul_mat_id_glu at prefill rows (Template::kGroupedGlu, Q35FUSE):
// y[pair] = glu(gate[e] · x[row], up[e] · x[row]) for each pair of the
// worklist, in one GroupedPipeKernel<D, true> over both weights; each sum
// is RunGrouped's pipe's bit for bit and the GLU GGML's CUDA SwiGLU under
// -use_fast_math (templates.cuh GgmlFastSwiGlu), so the output equals the
// separate products and GGML GLU. SwiGLU, MMA decoders other than act-order
// ones, and at least kGroupedGluMinRows tokens (rows_hint) only; otherwise
// refused with nothing queued.
inline constexpr std::uint64_t kGroupedGluMinRows = 17;  // the pipe's 64-row tiles
Status RunGroupedGlu(const GroupedProduct& product, Stream stream);

// fused.mul_mat_id_combine at prefill rows (Template::kGroupedCombine, M3.7 W16B):
// initializes F32 y [outputs, tokens] with optional shared * sigmoid(shared_gate)
// (or zero), then runs AffineGroupedPipeKernel with weighted red.add.f32
// scatter-add directly into y [outputs, tokens] F32, eliminating the
// [outputs, used, tokens] intermediate buffer and standalone MoeCombineKernel pass.
Status RunGroupedCombine(const GroupedProduct& product, Stream stream);

// out[i, :] = W[ids[i], :] as F32 (times its tensor scale), for i <
// count; ids are a device I32 array. An id outside the matrix writes zeros
// and sets *bad (a device I32, if given) to 1.
struct RowsGather {
  Weight weight{};
  const std::int32_t* ids = nullptr;
  std::uint64_t count = 0;
  float* out = nullptr;
  std::uint64_t out_stride = 0;
  std::int32_t* bad = nullptr;
};
Status RunRows(const RowsGather& gather, Stream stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_PRODUCTS_H_
