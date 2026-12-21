// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GGML-derived implementations of the operations DeepSeek V4 Flash
// (GGUF) and Qwen3.8 Flash add beyond the backend proof's (ops.h), over the
// K-C launch context (D-053). As there, each checks every precondition its
// GGML launcher asserts (validate_ext.h), so an unsupported operand is a
// rejection and never an abort, and queues upstream's kernels on the
// context's stream. An operation that draws scratch from the context's pool
// computes its bound first, as upstream's launcher will draw it, so that
// the pool's bound is never exceeded (launch.h).
//
// The quantized matrix products come as GGML's two kernel families, vector
// (MMVQ) and tile (MMQ), which the plan selects between as upstream's
// routing would (SelectMulMatQ); flash attention comes as the tensor-core
// (MMA) kernels for head dimensions 256 and 512, grouped 8 query heads to a
// KV head, as upstream's MMA dispatch groups them on the GB10
// (fattn.cu:218-268). Upstream would take its vector kernel instead for a
// D = 256 decode row over fewer than 8,192 cells (fattn.cu:610-618), which
// is not built; the MMA kernel runs those rows here.
//
// Row indices and expert ids read from device memory are the plan's to
// bound (validate_ext.h).

#ifndef LLMP_KERNELS_GGML_OPS_EXT_H_
#define LLMP_KERNELS_GGML_OPS_EXT_H_

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>

#include "ggml.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate_ext.h"

namespace llmp::kernels::ggml {

// Quantized matrix products: a ggml_mul_mat or ggml_mul_mat_id node with
// weights of a compiled quantized type (validate_ext.h CheckMulMatQ,
// CheckMulMatIdQ, QuantMulMatPath).
// What upstream's routing chooses on the context's device
// (ggml-cuda.cu:1864-1871 for mul_mat, 1924-1942 for mul_mat_id), refused
// where it would take neither family.
std::expected<QuantMulMatPath, KernelFailure> SelectMulMatQ(const LaunchContext& launch,
                                                            const ggml_tensor* node);
// Original dense device/type/column selector without requiring bound operands.
// Final planning still authenticates operands and the original MMVQ footprint.
bool DenseMmvqShapeSelected(const LaunchContext& launch, ggml_type type, std::int64_t columns);
// The pool scratch each family's launcher draws for a node it takes, each
// block from a 256-byte boundary in the launcher's allocation order: MMVQ's
// Q8_1 activations (mmvq.cu:1484-1486); MMQ's expert maps for mul_mat_id,
// its quantized activations and the stream-k fixup buffer
// (mmq.cu:199-278, mmq.cuh:1446-1455).
// The most tokens one mul_mat_id step's expert maps hold on the current
// device: the maps' helper keeps 4 bytes per token in shared memory
// (mmid.cu:136-147) and packs a token in 22 bits; 0 when no device is known.
std::uint32_t MmqMapRows();
std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQ(const LaunchContext& launch,
                                                           const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMulMatQ(const LaunchContext& launch,
                                                        const ggml_tensor* node);
// The stream-k fixup buffer MulMatQ draws for `node` on this device: 0 when
// no tile is split across CUDA blocks (a whole-tile or tiling launch). For
// tests that need a launch whose tiles split.
std::expected<std::uint64_t, KernelFailure> MulMatQStreamKFixupBytes(const LaunchContext& launch,
                                                                     const ggml_tensor* node);
// Launches the family on a node upstream routes to it: ggml_cuda_mul_mat_vec_q
// or ggml_cuda_mul_mat_q, with the node's ids for mul_mat_id.
std::expected<void, KernelFailure> MulMatVecQ(LaunchContext& launch, ggml_tensor* node);
// Same ordinary MMVQ consumer, with its original padded Q8_1 draw supplied
// as a graph activation. Validates the original device route; no pool draw.
std::expected<std::uint64_t, KernelFailure> PlanMmvqPrepared(const LaunchContext& launch,
                                                             const ggml_tensor* node);
// Upstream MMVQ / mul_mat_vec_q_moe with fused gate/GLU and/or per-expert bias.
std::expected<std::uint64_t, KernelFailure> PlanMmvqMoe(const LaunchContext& launch,
                                                        const ggml_tensor* node);
std::expected<void, KernelFailure> MulMatQ(LaunchContext& launch, ggml_tensor* node);
// The MMQ stream-k launch's column group (third_party/patches/ggml/0014).
// Dense products whose activation sweep outgrows half the device's L2 take
// column groups of a third of its SM count in tiles (prereg-k1c.json in
// docs/experiments/m35-k1-mmq-width); ConfigureMmqDevice records that L2
// (providers::DeviceFacts) once per device, before the first launch there
// (LaunchContext's constructor). A device it never ran for keeps upstream's
// order.
void ConfigureMmqDevice(int device);
// The group the launcher takes for a dense product of `column_tiles` dst
// column tiles of `tile_columns` columns each over `inner` (K) values on
// `device`, with Q8_1 activations (every type but Blackwell's native FP4
// path), the override below included: column_tiles or more is upstream's
// order.
int MmqDenseColumnGroup(int device, int column_tiles, int tile_columns, std::int64_t inner);
// The patch's rule itself (mmq_llmp_column_group_rule), a pure function of
// the device's L2 bytes and SM count, the product and its activation
// format's bytes per 128 values (144 for Q8_1, 72 for FP4), dense or not,
// and an override (0 none, -1 upstream's order, N > 0 groups of N).
int MmqColumnGroupRule(std::int64_t l2_bytes, int multiprocessors, int column_tiles,
                       int tile_columns, std::int64_t inner, std::int64_t src1_bytes_per_128,
                       bool dense, int override_group);
// Patch 0016's rule for expert (ids) products
// (mmq_llmp_expert_column_group_rule): about one expert's `expert_tiles`
// entries of upstream's tile list per group, of `column_tiles` in all
// (column_tiles or more is upstream's order); the override as above.
int MmqExpertColumnGroupRule(int expert_tiles, int column_tiles, int override_group);
// The expert_tiles a launch over `ntj` tile-list entries for `experts`
// experts passes (mmq_llmp_expert_tiles): the seam entries' mean per
// expert, rounded up, at least 1.
int MmqExpertTiles(std::int64_t ntj, std::int64_t experts);
// Q8_1 activations' bytes per 128 values (block_q8_1_mmq), the format of
// every MMQ launch but Blackwell's native FP4 path.
inline constexpr std::int64_t kMmqQ81BytesPer128 = 144;
// LLMP_DIAGNOSTIC_MMQ_COLUMN_GROUP, a matched A/B switch for one binary, not
// configuration: 0 forces upstream's order on every stream-k launch, N in
// 1..kMaxMmqColumnGroup forces groups of N tiles (expert and batched
// launches too). ParseMmqColumnGroup gives the override it sets (-1 for 0,
// else N), nullopt for anything else. ApplyMmqDiagnosticEnvironment reads
// it once per process (LaunchContext's constructor) and aborts on a value
// that does not parse, so a mistyped arm never runs the default order.
// The override is a process-global plain value read on the launching
// thread, set before the first launch; it reaches only launches made
// through a LaunchContext's process (a direct GGML launch in a process
// without one never reads the environment). Set/MmqColumnGroupOverride are
// for tests and benchmarks: 0 the launcher's choice, -1 upstream's order,
// N > 0 groups of N.
// runtime/commands.cc's ApplyServiceDiagnosticEnvironment checks the same
// bound as a literal (the runtime's CPU build cannot include this header).
inline constexpr int kMaxMmqColumnGroup = 65535;
std::optional<int> ParseMmqColumnGroup(std::string_view text);
void ApplyMmqDiagnosticEnvironment();
void SetMmqColumnGroupOverride(int group);
int MmqColumnGroupOverride();

// LLMP_DIAGNOSTIC_MOE_GEMV_MAJOR_TOKENS, a matched A/B switch like the MMQ
// one above, not configuration: N in 1..17 makes llmp.moe.gemv take its
// expert-major form from N tokens (17: never), 0 the measured policy
// (llmp_moe.cu MoeGemvExpertMajor).
// ApplyMoeGemvDiagnosticEnvironment reads it once per process
// (LaunchContext's constructor) and aborts on a value that does not parse.
// Set/MoeGemvMajorTokensOverride are for tests and benchmarks.
void ApplyMoeGemvDiagnosticEnvironment();
void SetMoeGemvMajorTokensOverride(int tokens);
int MoeGemvMajorTokensOverride();

// Upstream's fused quantized gate/up product (ggml-cuda.cu:3950-3975,
// ggml_cuda_should_fuse_mul_mat_vec_q at 1794-1820): one
// ggml_cuda_mul_mat_vec_q over the up product's weights and activations,
// with the gate's weights and the GLU fused, writing the GLU. Only where
// upstream fuses: fusion.h MulMatGluFusionAt's structure, MMVQ selected for
// the up product, one output column, F32 activations and output, and a
// device newer than Pascal. The pool scratch is the up product's Q8_1
// activations, prepared once for both products.
bool MulMatVecQGluFusible(const LaunchContext& launch, const ggml_tensor* gate,
                          const ggml_tensor* up, const ggml_tensor* glu);
std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQGlu(const LaunchContext& launch,
                                                              const ggml_tensor* gate,
                                                              const ggml_tensor* up,
                                                              const ggml_tensor* glu);
std::expected<void, KernelFailure> MulMatVecQGlu(LaunchContext& launch, ggml_tensor* gate,
                                                 ggml_tensor* up, ggml_tensor* glu);
// Upstream's fused quantized gate/up MMQ tile product (mmq.cu, mmq.cuh):
// one ggml_cuda_mul_mat_q over the up product's weights and activations,
// with the gate's weights and the GLU fused, writing the GLU without
// materializing the gate/up intermediates or a stream-k fixup buffer.
bool MulMatQGluFusible(const LaunchContext& launch, const ggml_tensor* gate, const ggml_tensor* up,
                       const ggml_tensor* glu);
std::expected<std::uint64_t, KernelFailure> PlanMulMatQGlu(const LaunchContext& launch,
                                                           const ggml_tensor* gate,
                                                           const ggml_tensor* up,
                                                           const ggml_tensor* glu);
std::expected<void, KernelFailure> MulMatQGlu(LaunchContext& launch, ggml_tensor* gate,
                                              ggml_tensor* up, ggml_tensor* glu);
// Dense MMQ residual add epilogue: writes product + residual directly into `add`.
std::expected<std::uint64_t, KernelFailure> PlanMulMatQAdd(const LaunchContext& launch,
                                                           const ggml_tensor* product,
                                                           const ggml_tensor* add);
std::expected<void, KernelFailure> MulMatQAdd(LaunchContext& launch, ggml_tensor* product,
                                              ggml_tensor* add);
// Dense MMQ with fused GLU(gate, up) + quantize_mmq_q8_1 input (and optional residual add).
std::expected<std::uint64_t, KernelFailure> PlanGluMulMatQ(const LaunchContext& launch,
                                                           const ggml_tensor* glu,
                                                           const ggml_tensor* product,
                                                           const ggml_tensor* add = nullptr);
std::expected<void, KernelFailure> GluMulMatQ(LaunchContext& launch, ggml_tensor* glu,
                                              ggml_tensor* product, ggml_tensor* add = nullptr);
// Dense fused gate/up/GLU writing block_q8_1_mmq directly into `glu`'s buffer
// for an immediately following prequantized dense MMQ down product.
std::expected<void, KernelFailure> MulMatQGluQ8(LaunchContext& launch, ggml_tensor* gate,
                                                ggml_tensor* up, ggml_tensor* glu, int ds_layout);
std::expected<std::uint64_t, KernelFailure> PlanMulMatQPrequant(const LaunchContext& launch,
                                                                const ggml_tensor* product,
                                                                const ggml_tensor* add = nullptr);
std::expected<void, KernelFailure> MulMatQPrequant(LaunchContext& launch, ggml_tensor* product,
                                                   ggml_tensor* add = nullptr);

// The same raw MMQ inner product and preparation, with device-built
// expert-major tiles for sufficiently large non-FP4 expert products.
// Other supported shapes retain the ordinary MMQ launch.
std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQCompact(const LaunchContext& launch,
                                                                 const ggml_tensor* node);
std::expected<void, KernelFailure> MulMatIdQCompact(LaunchContext& launch, ggml_tensor* node);

// Experimental raw Q2_K product under the same maps and D2S6 Q8 activation
// preparation. ds4's direct-to-register arithmetic differs from GGML's
// half-rounded coefficient arithmetic. No permanent weight replica.
// Automatic selection is restricted to the measured GB10 prefill weights
// (DeepSeek V4's Q2_K down experts) over prefill chunks of
// kDsv4StageMinRows to kDsv4StageMaxRows tokens (validate_ext.h), a
// prompt's last, partial chunk included; direct controls may call the
// bounded generic operation.
bool MulMatIdQ2D2rFits(const LaunchContext& launch, const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQ2D2r(const LaunchContext& launch,
                                                              const ggml_tensor* node);
std::expected<void, KernelFailure> MulMatIdQ2D2r(LaunchContext& launch, ggml_tensor* node);

// The same ordinary MMQ products, in order, with one shared preparation of
// the routing maps and type-specific Q8 activations (ds4's paired MoE
// technique). Both products retain their own weight/output strides and
// sequential fixup workspace. No arithmetic or downstream GLU is fused.
std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQPair(const LaunchContext& launch,
                                                              const ggml_tensor* first,
                                                              const ggml_tensor* second,
                                                              bool compact_experts = false);
std::expected<void, KernelFailure> MulMatIdQPair(LaunchContext& launch, ggml_tensor* first,
                                                 ggml_tensor* second, bool compact_experts = false);
// Experimental (docs/experiments/ds4-prefill-stages): the GB10 IQ2 compact
// pair (validate_ext.h IsMulMatIdQPairGluPair: IQ2_XXS's occupancy-two J64
// launch, IQ2_XS's ordinary J128 one) with swiglu_clamp(gate, up) written
// by the up product (gate first), the up output itself unwritten. Scratch
// as PlanMulMatIdQPair's compact pair.
std::expected<void, KernelFailure> MulMatIdQPairGlu(LaunchContext& launch, ggml_tensor* up,
                                                    ggml_tensor* gate, ggml_tensor* glu);
// Whether this device runs that pair over these operands (GB10 alone has
// these kernels): the planner's device guard (graph_plan.h
// DeviceChoices::pair_glu_fits), so that other devices keep the plain pair.
bool MulMatIdQPairGluSupported(const LaunchContext& launch, const ggml_tensor* up,
                               const ggml_tensor* gate);
// Q8_1 block DS layout emitted by MulMatIdQPairGluQ8 for MulMatIdQCompactPrequant.
enum class PairGluQ8Layout : std::uint8_t {
  kD2S6 = 0,  // Q2_K
  kD4 = 1,    // Q3_K, Q6_K, Q8_0, Q5_0, IQ2_*, IQ3_*, IQ4_*
  kDS4 = 2,   // Q4_K, Q5_K, Q4_0, Q4_1, Q5_1
};
// And its quantizing form: the activation's bytes then hold the down
// product's Q8_1 (or MXFP8) input, which MulMatIdQCompactPrequant reads unquantized.
std::expected<void, KernelFailure> MulMatIdQPairGluQ8(
    LaunchContext& launch, ggml_tensor* up, ggml_tensor* gate, ggml_tensor* glu,
    PairGluQ8Layout layout = PairGluQ8Layout::kD2S6);
// Ungated compact IQ2_XXS routed up-projection fused with llmp.relu2 and D4
// Q8_1 quantization directly into `act`'s bytes for MulMatIdQCompactPrequant.
std::expected<std::uint64_t, KernelFailure> PlanMulMatIdQCompactRelu2Q8(const LaunchContext& launch,
                                                                        const ggml_tensor* up);
bool MulMatIdQCompactRelu2Q8Supported(const LaunchContext& launch, const ggml_tensor* up);
std::expected<void, KernelFailure> MulMatIdQCompactRelu2Q8(LaunchContext& launch, ggml_tensor* up,
                                                           ggml_tensor* act);
std::expected<void, KernelFailure> MulMatIdQCompactPrequant(LaunchContext& launch,
                                                            ggml_tensor* down);
// Whether a Q2_K prequantized consumer (`MulMatQPrequant` or
// `MulMatIdQCompactPrequant`) will read the D2S6 layout emitted by
// `MulMatQGluQ8` / `MulMatIdQPairGluQ8` on this device and shape. Returns true
// for non-Q2_K weights, pre-Turing GPUs, or when Q2KInt8MmaKernel is selected.
bool MulMatQ2kPrequantD2s6Fits(const LaunchContext& launch, const ggml_tensor* down);
// Experimental: two dense products of one quantized type and one
// activation, sharing its Q8_1 quantization (validate_ext.h
// MulMatQPairDenseFits).
std::expected<std::uint64_t, KernelFailure> PlanMulMatQPairDense(const LaunchContext& launch,
                                                                 const ggml_tensor* a,
                                                                 const ggml_tensor* b);
std::expected<void, KernelFailure> MulMatQPairDense(LaunchContext& launch, ggml_tensor* a,
                                                    ggml_tensor* b);

// Row-invariant products for a speculative verify (D-092; mmvq_rows.cu):
// every output column of a quantized product (up to kRowsMaxColumns
// activation columns, or tokens of a mul_mat_id) is computed with the
// arithmetic of GGML's one-column MMVQ launch, so a verify's row equals the
// decode step it stands for bit for bit; a dense block still reads its
// weight rows once for every column. Weights of the types llmpalooza's models
// bring (Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, MXFP4,
// Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL); partial row blocks guard every weight
// read and output. The scratch is
// MMVQ's Q8_1 activations.
inline constexpr std::int64_t kRowsMaxColumns = 32;
// The original pinned MMVQ launch's output row block, for checked nodes.
// Used only to prove its unguarded rounded-row reads before submission.
int MmvqRowsPerBlock(const LaunchContext& launch, const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanMulMatVecQRows(const LaunchContext& launch,
                                                               const ggml_tensor* node);
std::expected<void, KernelFailure> MulMatVecQRows(LaunchContext& launch, ggml_tensor* node);
// GGML's float vector kernel (MMVF) for up to 32 columns whatever upstream
// would route there (MMF or cuBLAS on the GB10 past one BF16 column or
// three F32 ones): its columns' sums are independent of their count.
std::expected<void, KernelFailure> MulMatVecFRows(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> MulMatBf16Vec(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> MulMatAddBf16Vec(LaunchContext& launch, ggml_tensor* mul_mat,
                                                    ggml_tensor* add);
std::expected<void, KernelFailure> MulMatBf16Siblings(LaunchContext& launch, ggml_tensor* node);

// A ggml_mul_mat node with GGML_HINT_SRC0_IS_HADAMARD, as upstream runs it:
// the fast Walsh-Hadamard transform of the activations (ggml_cuda_op_fwht).
std::expected<void, KernelFailure> MulMatHadamard(LaunchContext& launch, ggml_tensor* node);

// Elementwise and row operations, F32 (validate_ext.h). None draws scratch.
std::expected<void, KernelFailure> Unary(LaunchContext& launch, ggml_tensor* node);
// Pinned direct F32 convolution (patch 0033) and nearest spatial upsampling.
std::expected<void, KernelFailure> Conv2dF32(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Conv2dStrided(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> UpsampleNearest(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Pad(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> PadReflect1d(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Scale(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Clamp(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Fill(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Repeat(LaunchContext& launch, ggml_tensor* node);
// ggml_sub and ggml_div nodes with broadcasting, as validate.h's CheckBinary
// takes add and mul.
std::expected<void, KernelFailure> Sub(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Div(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> Concat(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> SumRows(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> SwiGluClamp(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> SwiGluOai(LaunchContext& launch, ggml_tensor* node);
// ggml_add_id (CheckAddId): GGML's add_id_kernel, its launch configuration.
std::expected<void, KernelFailure> AddId(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> RopeExt(LaunchContext& launch, ggml_tensor* node);
inline constexpr std::string_view kRopeScaledF16Name = "llmp.rope_scaled.f16";
inline constexpr std::string_view kRmsNormMulRopeScaledName = "llmp.rms_norm_mul_rope_scaled";
inline constexpr std::string_view kRmsNormMulRopeScaledF16Name =
    "llmp.rms_norm_mul_rope_scaled.f16";
bool RmsNormMulRopeScaledPairs(const ggml_tensor* norm, const ggml_tensor* mul,
                               const ggml_tensor* rope);
std::expected<void, KernelFailure> CheckRopeScaledF16(const ggml_tensor* rope);
std::expected<void, KernelFailure> RopeScaledF16(LaunchContext& launch, ggml_tensor* rope);
std::expected<void, KernelFailure> CheckRmsNormMulRopeScaled(const ggml_tensor* norm,
                                                             const ggml_tensor* mul,
                                                             const ggml_tensor* rope);
std::expected<void, KernelFailure> CheckRmsNormMulRopeScaledF16(const ggml_tensor* norm,
                                                                const ggml_tensor* mul,
                                                                const ggml_tensor* rope);
std::expected<void, KernelFailure> RmsNormMulRopeScaled(LaunchContext& launch, ggml_tensor* norm,
                                                        ggml_tensor* mul, ggml_tensor* rope);
std::expected<void, KernelFailure> RmsNormMulRopeScaledF16(LaunchContext& launch, ggml_tensor* norm,
                                                           ggml_tensor* mul, ggml_tensor* rope);
std::expected<void, KernelFailure> GetRowsExt(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> SetRowsExt(LaunchContext& launch, ggml_tensor* node);

// The image's spatial operations (llmp_ops.h's image implementations launch
// them).
std::expected<void, KernelFailure> RmsNormMulRope3d(
    LaunchContext& launch, const ggml_tensor* x_in, const ggml_tensor* weight, float eps,
    std::span<const ggml_tensor* const> pos_views, std::span<const int> axis_dims, float freq_base,
    bool neox, ggml_tensor* dst, bool transpose_out = false, bool x_is_bf16 = false,
    bool dst_is_f16 = false, int padded_rows = 0, bool dst_is_bf16 = false);
std::expected<void, KernelFailure> SpatialChannelNormF32(LaunchContext& launch,
                                                         const ggml_tensor* x_whc,
                                                         const ggml_tensor* gamma,
                                                         ggml_tensor* dst_whc, float eps,
                                                         float scale, bool silu);
std::expected<void, KernelFailure> DupUpAddF32(LaunchContext& launch, const ggml_tensor* x,
                                               const ggml_tensor* sc, ggml_tensor* dst, int ft,
                                               int repeats);
// silu(gate) · up into BF16 at `dst`, the operands F32 or (bf16_inputs)
// BF16.
std::expected<void, KernelFailure> SwiGluToBf16(LaunchContext& launch, const ggml_tensor* gate,
                                                const ggml_tensor* up, bool bf16_inputs, void* dst);
// gelu_tanh(gate) · up into BF16 at `dst`, the operands F32 or (bf16_inputs)
// BF16.
std::expected<void, KernelFailure> GeGluToBf16(LaunchContext& launch, const ggml_tensor* gate,
                                               const ggml_tensor* up, bool bf16_inputs, void* dst);
// silu(gate) · up into F16 at `dst`, the operands F32 or (f16_inputs) F16.
std::expected<void, KernelFailure> SwiGluToF16(LaunchContext& launch, const ggml_tensor* gate,
                                               const ggml_tensor* up, bool f16_inputs, void* dst);
// gelu_tanh(gate) · up into F16 at `dst`, the operands F32 or (f16_inputs) F16.
std::expected<void, KernelFailure> GeGluToF16(LaunchContext& launch, const ggml_tensor* gate,
                                              const ggml_tensor* up, bool f16_inputs, void* dst);

// MoE routing and the indexer's selection, in llmpalooza's build without CUB
// (third_party/patches/ggml/0001). Argsort takes the bitonic kernel only,
// refused if a padded row does not fit the device's shared memory. Top-k
// takes upstream's radix select for rows over 1,024 (its HIP path: the k
// indices in no particular order, ties broken by atomics), else the
// bitonic argsort (the k largest in descending order), drawing the scratch
// PlanTopK computes.
std::expected<void, KernelFailure> Argsort(LaunchContext& launch, ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanTopK(const LaunchContext& launch,
                                                     const ggml_tensor* node);
std::expected<void, KernelFailure> TopK(LaunchContext& launch, ggml_tensor* node);

// Qwen3.8's linear attention: the causal convolution (unfused) and the
// fused gated delta rule.
std::expected<void, KernelFailure> SsmConv(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> GatedDeltaNet(LaunchContext& launch, ggml_tensor* node);

// DeepSeek V4's sparse-attention indexer and hyper-connections.
std::expected<void, KernelFailure> LightningIndexer(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> HcComb(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> HcPre(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> HcPost(LaunchContext& launch, ggml_tensor* node);

// Flash attention through the tensor-core kernels (validate_ext.h
// CheckFlashAttnMma): what the launch does on the context's device. The
// kernel instance is ggml_cuda_flash_attn_ext_mma_f16_case<D, D, columns,
// 8>, columns 1, 2, 4 or 8 as upstream picks them for the query rows
// (fattn.cu:131-164); sparse is the gather of at most n_kv_max unmasked
// cells per row (D 512 and one column only); stream-k splits the cells over
// `blocks` blocks, and the fixup buffer and the mask pre-pass's or the
// sparse indices' buffer come from the pool.
// A node llmp_ops.h's SetFlashAttnSparseAny marks takes the sparse gather
// whenever its n_kv_max cells are at most half of K's, not only past
// upstream's 4,096.
// An explicit wide_sparse choice permits D256 sparse and shares the
// union of up to eight queries at D256/512. It keeps every original
// per-query mask. Disjoint lists can regress; unknown shapes default to
// the original path. The graph planner records the choice as a distinct
// implementation, so its scratch plan and launch agree.
struct FlashAttnMmaPlan {
  int head = 0;     // D
  int columns = 0;  // ncols1
  int group = 8;    // ncols2
  bool sparse = false;
  bool mask_prepass = false;
  int blocks = 0;
  std::uint64_t scratch = 0;
};
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMma(const LaunchContext& launch,
                                                                const ggml_tensor* node,
                                                                bool wide_sparse = false);
std::expected<void, KernelFailure> FlashAttnMma(LaunchContext& launch, ggml_tensor* node,
                                                bool wide_sparse = false);

// Literal ds4 four-token/G8 HCA core, with native F16 ring bit-copy and
// original dense causal records in one planned scratch scope. Selection
// is default-off and restricted to GB10 HCA graphs of prefill chunks of
// kDsv4HcaMinRows to kDsv4HcaMaxRows rows (tails included) whose ring holds
// at least the rows + 256 raw cells: 256 compressed cells, or 1,024 for
// chunks of up to 2,048 rows.
inline constexpr std::int64_t kDsv4HcaMinRows = kDsv4StageMinRows;
inline constexpr std::int64_t kDsv4HcaMaxRows = kDsv4StageMaxRows;
// Plan sets the core's 88,576-byte shared-memory opt-in before capture;
// Run never changes CUDA function attributes or allocates hidden storage.
bool Dsv4HcaTokentileFits(const LaunchContext& launch, const ggml_tensor* node);
std::expected<std::uint64_t, KernelFailure> PlanDsv4HcaTokentile(const LaunchContext& launch,
                                                                 const ggml_tensor* node);
std::expected<void, KernelFailure> Dsv4HcaTokentile(LaunchContext& launch, ggml_tensor* node);

// Exact GQA2 D256, dense mask, original query tiles4/8/16/32. The mask
// pre-pass needs rounded tile rows when rows>=1024 or multiple sequences.
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaGqa2(const LaunchContext& launch,
                                                                    const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnMmaGqa2(LaunchContext& launch, ggml_tensor* node);

// The same kernels at head dimension 128 without grouping and without a
// mask (validate_ext.h CheckFlashAttnMma128): the instance
// ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, columns, 1>, columns 8,
// 16, 32 or 64 as upstream's switch_ncols1 picks them for one query head
// per tile, stream-k over the cells and its fixup buffer from the pool.
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaCommon(const LaunchContext& launch,
                                                                      const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnMmaCommon(LaunchContext& launch, ggml_tensor* node);
// XM2's FA2-class prefill attention (fa2_prefill.h, validate_ext.h
// CheckFlashAttnFa2): the mask classification's bytes from the pool, then the
// FA2 forward kernel; lowering chooses it by measured band (lower.cc).
std::expected<std::uint64_t, KernelFailure> PlanFlashAttnFa2(const LaunchContext& launch,
                                                             const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnFa2(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnFa2Out(LaunchContext& launch, ggml_tensor* node,
                                                   ggml_tensor* conv);
std::expected<void, KernelFailure> FlashAttnFa2F16Q(LaunchContext& launch, ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnFa2F16QOut(LaunchContext& launch, ggml_tensor* node,
                                                       ggml_tensor* conv);
// A step-scoped buffer's key (XM2c; executor.h PlanStepScoped): steps whose
// keys are equal derive the same bytes from the same input, so a run's first
// derives them once into the plan's step-scoped region and the later ones
// read them (LaunchContext::Scoped), while nothing writes the input between.
struct ScopedKey {
  const ggml_tensor* source = nullptr;  // the input's storage root
  // What the derived bytes depend on besides the input's contents, in the
  // operation's own terms.
  std::array<std::int64_t, 8> shape{};
  std::uint64_t bytes = 0;
  bool operator==(const ScopedKey&) const = default;
};
// An FA2 node's mask classification: its mask's storage root, the mask view's
// offset and row stride, the query rows, the cells, the tile geometry and
// an image batch's mask planes and their stride
// (fa2_prefill.h TileFor). None for a node without a mask.
std::optional<ScopedKey> FlashAttnFa2Scoped(const LaunchContext& launch, const ggml_tensor* node);
std::optional<ScopedKey> BiasedAttnScoped(const LaunchContext& launch, const ggml_tensor* node);
std::optional<ScopedKey> FlashAttnOwnersScoped(const LaunchContext& launch,
                                               const ggml_tensor* node);
std::optional<ScopedKey> FlashAttnOwnersCommonScoped(const LaunchContext& launch,
                                                     const ggml_tensor* node);
// Prompt rows below this keep GGML's kernels: the shortest chunk the measured
// bands cover (XM2b's screen; FA2's query tiles are 64 or 128 rows).
inline constexpr std::int64_t kFlashAttnFa2MinRows = 128;
// Lowering's choice: the check takes the node and its measured band (or the
// LLMP_DIAGNOSTIC_FA2_PREFILL arm) selects it.
bool FlashAttnFa2Selected(const LaunchContext& launch, const ggml_tensor* node);
// Shape/policy check matching FlashAttnFa2Selected for MaskKind::kDecision
// before lowering produces ggml_tensor nodes, so PlacePhysical only elides
// the 2D mask when FA2 will actually be selected (e.g. not under
// LLMP_DIAGNOSTIC_FA2_PREFILL=off).
bool FlashAttnFa2DecisionSelected(const LaunchContext& launch, std::int64_t head_dim,
                                  std::int64_t q_rows, std::int64_t cells, std::int64_t heads);
// The absorbed MLA shapes (head 576, value 512, V a view of K; head 320, value
// 256, a GQA ratio that is a multiple of 32; fattn_mma_mla.cu, validate_ext.h
// CheckFlashAttnMmaMla): upstream's `case 576` and `case 320` tiles, stream-k
// over the cells and its fixup buffer from the pool.
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaMla(const LaunchContext& launch,
                                                                   const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnMmaMla(LaunchContext& launch, ggml_tensor* node);
std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMma128(const LaunchContext& launch,
                                                                   const ggml_tensor* node);
std::expected<void, KernelFailure> FlashAttnMma128(LaunchContext& launch, ggml_tensor* node);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_OPS_EXT_H_
