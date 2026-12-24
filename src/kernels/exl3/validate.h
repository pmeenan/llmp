// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// What llmpalooza's EXL3 launchers check on the host before anything is queued
// (D-053; docs/backend-proof.md, "ExLlamaV3"), in every profile: the
// operands of each kernel the native linear launches, the forced launch
// plan, and the rules of launch_contract.h that a host can check. A CUDA
// build's launchers (launch.h) run exactly these checks, then launch; the
// checks read no device memory.
//
// Upstream's host wrappers (exl3_gemm.cu, exl3_gemv.cu, reconstruct.cu,
// hadamard.cu, add.cu) check some of this with TORCH_CHECK and assume the
// rest. These checks refuse, with nothing queued, everything a kernel
// would read or write out of bounds, every plan whose grid is not all
// co-resident (a cooperative kernel would trap or hang), operands aligned
// below what the kernels' vector accesses need, and overlaps the kernels do
// not tolerate. Sizes are in checked arithmetic, and bounded so that the
// kernels' own int arithmetic cannot overflow.
//
// Compiled variants: MCG, 3inst and mul1 at all integer rates K1..8, with full-length
// FP16 side vectors (suh, svh). GEMV supports MCG/mul1 K2/3/4 and 3inst K4;
// 3inst K2/K3 use GEMM (docs/exl3-bringup.md). Every dimension of an EXL3
// linear is a multiple of 128: both sides carry a 128-point Hadamard.

#ifndef LLMP_KERNELS_EXL3_VALIDATE_H_
#define LLMP_KERNELS_EXL3_VALIDATE_H_

#include <algorithm>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "format/encoding.h"

namespace llmp::kernels::exl3 {

// Why a call failed. kRejected: a precondition did not hold and nothing was
// queued. kUnknown: a launch reported a device error, so what was queued is
// undetermined (a fault, D-048): the operands stay protected until
// recovery proves the stream quiescent.
enum class KernelError : std::uint8_t { kRejected, kUnknown };

struct KernelFailure {
  KernelError error = KernelError::kRejected;
  std::string detail;
};

// Upstream's constants at the pin (quant/exl3_kernel_map.cuh,
// exl3_gemm_inner.cuh, exl3_gemv_kernel.cuh, exl3_devctx.cuh), for the
// checks in every profile; a CUDA-profile test holds them to the headers
// (unit.Exl3KernelTablesTest).
inline constexpr int kShapes = 9;  // EXL3_GEMM_NUM_SHAPES
// Indexed by tile shape; index 0 is upstream's unused slot. Shapes 1 to 4
// take 16 rows per pass of the weights; 5 to 7 take 32, 48 and 64 rows at
// K=32 (upstream 3bbc777); 8 and 9 take 32 and 64 rows at K=16 (256 threads,
// 2 CTAs/SM, 1-barrier mainloop; Wave 9).
inline constexpr std::array<int, 10> kTileM{0,  16, 16, 16, 16,
                                            32, 48, 64, 32, 64};  // EXL3_GEMM_TILESIZE_M
inline constexpr std::array<int, 10> kTileK{0,  16, 32, 32, 16,
                                            32, 32, 32, 16, 16};  // EXL3_GEMM_TILESIZE_K
inline constexpr std::array<int, 10> kTileN{0,   128, 128, 256, 512,
                                            128, 128, 128, 128, 128};  // EXL3_GEMM_TILESIZE_N
inline constexpr std::array<int, 10> kBlockDim{0,   256, 512, 512, 256,
                                               512, 512, 512, 256, 256};  // EXL3_GEMM_BLOCKDIM
inline constexpr int kGemmSharedMemory = 90 * 1024;                       // SMEM_MAX
inline constexpr int kGemvMaxRows = 8;                                    // EXL3_GEMV_MAX_M
// The device context's lock slots: MAX_TILES_C split-K locks, then
// 2 * MAX_BARRIERS barrier counters and sense words, then MOE_SCHED_INTS,
// 2 grid-barrier ints, and EXL3_SLOT_FLOATS partial-sum slots (v1.7.5).
inline constexpr std::uint64_t kLockBytes = 12'591'376;
// The rows each 128-point Hadamard block covers, and upstream's r_scale
// (hadamard.cu, had_r_128 with scale 1.0: 1/sqrt(128) as a float literal).
inline constexpr int kHadamardBlock = 128;
inline constexpr float kHadamardScale = 0.088388347648F;
// The bias add's threads per block (add.cu, NUM_THREADS).
inline constexpr int kAddThreads = 1024;
// Upstream's reconstruction slices (exllamav3/modules/quant/exl3.py,
// MAX_RECONSTRUCT_SLICE_N): at most this many output columns at a time.
inline constexpr int kReconstructSliceColumns = 32768;

// Bounds that keep the kernels' int arithmetic in range: m * k and m * n
// (twice, for the two matrices of a multi-GEMM) and the trellis's element
// count stay below 2^31, and a reconstruction grid's k / 16 blocks below
// CUDA's 65,535.
inline constexpr int kMaxDimension = 1 << 19;
inline constexpr int kMaxRows = 1 << 16;

// Integer rates across all codebooks. The complete named variant
// inventories below size every device lookup and occupancy table.
inline constexpr std::array kCompiledRates{1, 2, 3, 4, 5, 6, 7, 8};
inline constexpr std::array kGemvRates{2, 3, 4};
struct Variant {
  int bits = 0;
  format::Codebook codebook = format::Codebook::kNone;
  bool half_bit = false;
  bool operator==(const Variant& other) const {
    return bits == other.bits && codebook == other.codebook && half_bit == other.half_bit;
  }
};
inline constexpr std::array kCompiledVariants{
    Variant{1, format::Codebook::kMcg},        Variant{2, format::Codebook::kMcg},
    Variant{3, format::Codebook::kMcg},        Variant{4, format::Codebook::kMcg},
    Variant{5, format::Codebook::kMcg},        Variant{6, format::Codebook::kMcg},
    Variant{7, format::Codebook::kMcg},        Variant{8, format::Codebook::kMcg},
    Variant{1, format::Codebook::k3Inst},      Variant{2, format::Codebook::k3Inst},
    Variant{3, format::Codebook::k3Inst},      Variant{4, format::Codebook::k3Inst},
    Variant{5, format::Codebook::k3Inst},      Variant{6, format::Codebook::k3Inst},
    Variant{7, format::Codebook::k3Inst},      Variant{8, format::Codebook::k3Inst},
    Variant{1, format::Codebook::kMul1},       Variant{2, format::Codebook::kMul1},
    Variant{3, format::Codebook::kMul1},       Variant{4, format::Codebook::kMul1},
    Variant{5, format::Codebook::kMul1},       Variant{6, format::Codebook::kMul1},
    Variant{7, format::Codebook::kMul1},       Variant{8, format::Codebook::kMul1},
    Variant{1, format::Codebook::kMul1, true}, Variant{2, format::Codebook::kMul1, true},
    Variant{3, format::Codebook::kMul1, true}};
inline constexpr std::array kGemvVariants{
    Variant{2, format::Codebook::kMcg},        Variant{3, format::Codebook::kMcg},
    Variant{4, format::Codebook::kMcg},        Variant{4, format::Codebook::k3Inst},
    Variant{1, format::Codebook::kMul1},       Variant{2, format::Codebook::kMul1},
    Variant{3, format::Codebook::kMul1},       Variant{4, format::Codebook::kMul1},
    Variant{1, format::Codebook::kMul1, true}, Variant{2, format::Codebook::kMul1, true},
    Variant{3, format::Codebook::kMul1, true}};
bool RateCompiled(format::Codebook codebook, int bits, bool half_bit = false);
bool GemvRateCompiled(format::Codebook codebook, int bits, bool half_bit = false);
// The format enum deliberately has no numeric relationship to upstream's cb.
int UpstreamCodebook(format::Codebook codebook);

enum class Output : std::uint8_t { kF16, kF32 };
int OutputBytes(Output output);

// One quantized linear's resident tensors, as device addresses: the
// trellis ([k/16][n/16][16 K] uint16), suh (k F16) and svh (n F16).
struct Weights {
  std::uint64_t trellis = 0;
  std::uint64_t suh = 0;
  std::uint64_t svh = 0;
  int k = 0;
  int n = 0;
  int bits = 0;
  format::Codebook codebook = format::Codebook::kNone;
  bool half_bit = false;
};
std::uint64_t TrellisBytes(const Weights& weights);
// The shape, rate and alignment of the tensors (trellis 16 bytes, side
// vectors 8), and the bounds above.
std::expected<void, KernelFailure> CheckWeights(const Weights& weights);

// A launch plan the caller fixes, as a decoded tuning record does: the
// tile shape and the grid (docs/backend-proof.md, "Autotuning").
//   exl3_gemm_kernel:  grid (blocks, 1, 1), kBlockDim[shape] threads.
struct GemmPlan {
  int shape = 0;
  int blocks = 0;
};
//   exl3_mgemm_kernel: grid (blocks, 1, concurrency).
struct MultiGemmPlan {
  int shape = 0;
  int blocks = 0;
  int concurrency = 0;
};
//   exl3_gemv_kernel:  grid (blocks, 1, 1), 512 threads for config 0
//   (narrow), 256 for config 1 (wide).
struct GemvPlan {
  int config = 0;
  int blocks = 0;
};
int GemvThreads(int config);
int GemvColumns(int config);  // output columns per block group: 32 or 64

// x (m × k F16) times one linear into y (m × n, F16 or F32), through the
// packed kernels. a_had is scratch for the transformed input, m × k F16,
// which the kernel writes first.
struct LinearOperands {
  Weights weights;
  std::uint64_t x = 0;
  std::uint64_t a_had = 0;
  std::uint64_t y = 0;
  Output output = Output::kF16;
  int m = 0;
  bool x_is_f32 = false;
};
std::uint64_t ScratchBytes(const LinearOperands& operands);  // a_had's

// `coresident` is how many blocks of the plan's kernel fit on the device at
// once (occupancy per SM times SMs); `locks` the lock area the launch uses.
std::expected<void, KernelFailure> CheckGemm(const LinearOperands& operands, const GemmPlan& plan,
                                             int coresident, std::uint64_t locks);
std::expected<void, KernelFailure> CheckGemv(const LinearOperands& operands, const GemvPlan& plan,
                                             int coresident, std::uint64_t locks);
// A bias (n F16) the packed path adds after the product lies apart from
// what the product writes besides y, which CheckBias covers: a_had and the
// lock area.
std::expected<void, KernelFailure> CheckBiasApart(const LinearOperands& operands,
                                                  std::uint64_t bias, std::uint64_t locks);

// x (m × k F16) times two linears of one input, the fused gate and up, into
// y (2 × m × n). The kernel takes the weights through device tables of two
// addresses each (trellis, suh, svh), which the caller builds from `first`
// and `second`, as upstream's MultiLinear does; a_had is 2 × m × k F16
// scratch. The tables are device memory, so no host check reads them: the
// kernel follows whatever addresses they hold, and `first` and `second`
// are checked in their place. A caller rebuilds them whenever either
// linear's tensors move, and never launches with stale ones
// (docs/backend-proof.md, BP-P5). `written` is the caller's record of what
// it last wrote into the three tables (MultiGemmTables of the linears it
// wrote them for); a launch whose record is not MultiGemmTables(first,
// second) is refused, so a caller that moves a linear and updates its
// operands but not its tables' record is caught before launch. Only the
// record is checked: a caller keeps it with the upload it describes.
struct MultiLinearOperands {
  Weights first;
  Weights second;
  std::uint64_t trellis_table = 0;
  std::uint64_t suh_table = 0;
  std::uint64_t svh_table = 0;
  std::array<std::uint64_t, 6> written{};
  std::uint64_t x = 0;
  std::uint64_t a_had = 0;
  std::uint64_t y = 0;
  Output output = Output::kF16;
  int m = 0;
};
std::uint64_t ScratchBytes(const MultiLinearOperands& operands);
// What the three tables hold for `first` and `second`, in the order the
// kernel reads them: the trellis table's two addresses (16 bytes), then
// the suh table's, then the svh table's.
std::array<std::uint64_t, 6> MultiGemmTables(const Weights& first, const Weights& second);
std::expected<void, KernelFailure> CheckMultiGemm(const MultiLinearOperands& operands,
                                                  const MultiGemmPlan& plan, int coresident,
                                                  std::uint64_t locks);

// Variable-width / column-sliced sibling EXL3 decode products (2 or 3 weights
// sharing one F16 input, e.g. Q/K/V or small/mid gate/up) launched in one
// cooperative exl3_mgemm_kernel using size_n_list, c_list, n_stride_list and
// had_src_list. Each source matrix i is split into slice_count[i] equal column
// slices of width slice_n[i]; the total slice count `slices` drives gridDim.z.
inline constexpr int kMaxSiblings = 3;
inline constexpr int kMaxSiblingSlices = 32;
// Seven 256-byte aligned slots for b_list, suh_list, svh_list, c_list,
// size_n_list, n_stride_list, had_src_list (each <= 32 * 8 = 256 bytes).
inline constexpr std::uint64_t kSiblingTablesBytes = 7ULL * 256ULL;
struct SiblingPlan {
  int shape = 0;
  int blocks = 0;
  int slices = 0;
  int max_slice_n = 0;
  std::array<int, kMaxSiblings> slice_n{};
  std::array<int, kMaxSiblings> slice_count{};
};
struct SiblingLinearOperands {
  std::array<Weights, kMaxSiblings> weights{};
  int count = 0;
  std::uint64_t x = 0;
  std::uint64_t a_had = 0;
  std::uint64_t tables = 0;
  std::array<std::uint64_t, kMaxSiblings> y{};
  Output output = Output::kF16;
  int m = 0;
};
std::uint64_t ScratchBytes(const SiblingLinearOperands& operands);
std::expected<void, KernelFailure> CheckSiblingGemm(const SiblingLinearOperands& operands,
                                                    const SiblingPlan& plan, int coresident,
                                                    std::uint64_t locks);

inline constexpr int kMaxRoutedExperts = 4096;
// A routed launch's pairs (used × tokens) are bounded by the int-indexed
// rows × k of its products (each call also checks pairs × k and pairs × n
// against INT32_MAX): INT32_MAX / kHadamardBlock at the smallest k, not a
// count cap (a 4-slot Gemma 4 step of 1,024 rows routes 8,192 pairs).
inline constexpr int kMaxRoutedPairs = 16777215;

// Routed MoE expert linear (Op::kMatMulId): `experts` stacked linears of
// shape k × n, with expert 0's addresses in `weights` and expert-to-expert
// byte pitches `trellis_pitch`, `suh_pitch`, `svh_pitch`. `ids` holds
// `used × tokens` I32 expert indices with row stride `ids_stride` bytes.
// `x` holds `k × x_lanes × tokens` input activations (in F16 if !x_is_f32,
// or F32 if x_is_f32), where `x_lanes` is 1 or `used`. `x_prepared` is
// `used * tokens * k` F16 scratch when input gathering or F32->F16
// conversion is required (0 otherwise). `trellis_table`, `suh_table` and
// `svh_table` are device pointer tables of `used * tokens` 64-bit addresses
// populated on device from `ids`. `a_had` is `used * tokens * k` F16
// scratch, and `y` is `n × used × tokens` (F16 or F32).
struct RoutedLinearOperands {
  Weights weights;
  std::uint64_t trellis_pitch = 0;
  std::uint64_t suh_pitch = 0;
  std::uint64_t svh_pitch = 0;
  int experts = 0;
  std::uint64_t ids = 0;
  std::uint64_t ids_stride = 0;
  int used = 0;
  int tokens = 0;
  std::uint64_t x = 0;
  int x_lanes = 0;
  bool x_is_f32 = false;
  std::uint64_t x_prepared = 0;
  std::uint64_t trellis_table = 0;
  std::uint64_t suh_table = 0;
  std::uint64_t svh_table = 0;
  std::uint64_t a_had = 0;
  std::uint64_t y = 0;
  Output output = Output::kF16;
};
std::expected<void, KernelFailure> CheckRoutedGemm(const RoutedLinearOperands& operands,
                                                   const MultiGemmPlan& plan, int coresident,
                                                   std::uint64_t locks);

// ExLlamaV3's fused decode MoE (llmp_exl3_kernels.h MoeCoopLaunch) over
// three routed weights (gate and up [W, F, E], down [F, W, E]) read in place:
// expert e's parts at `base + e * pitch`. A prepare kernel on the same stream
// builds the nine per-expert pointer tables (`tables`: gate, up, down, each
// trellis, suh, svh, `experts` 64-bit entries apiece), the compact int32 ids
// and fp32 weights (`sel`, `rw`: each weight times scale[id] where there is a
// scale, zero for an id outside [0, experts)), the F16 input where `x` is
// F32 (`x_half`) and zeroes the counters (`ctr`) and y, then the coop launches
// write y [W, tokens] F32. Every scratch address is the call's own.
// CheckMoeCoop also checks each expert array's span for overflow and
// wrapping, that one projection's parts and the three projections' parts are
// disjoint expert by expert (StridedOverlap), and that every scratch piece
// and y overlap nothing else the call reads or writes.
struct MoeCoopOperands {
  // Gate, up, down (C arrays: the prepare kernel reads them on device).
  // NOLINTBEGIN(modernize-avoid-c-arrays): read in CUDA device code.
  std::uint64_t trellis[3]{}, suh[3]{}, svh[3]{};
  std::uint64_t trellis_pitch[3]{}, suh_pitch[3]{}, svh_pitch[3]{};
  // NOLINTEND(modernize-avoid-c-arrays)
  int experts = 0;
  format::Codebook codebook = format::Codebook::kNone;
  int bits_gu = 0, bits_d = 0;
  bool half_gu = false, half_d = false;
  int width = 0;           // W_pad: the trellis input/output width (multiple of 128)
  int hidden = 0;          // F_pad: the trellis intermediate width (multiple of 128)
  int logical_width = 0;   // W (<= width; 0 means width)
  int logical_hidden = 0;  // F (<= hidden; 0 means hidden)
  int used = 0, tokens = 0;
  int act = 0;  // 0 SiLU, 1 tanh GELU, 3 swiglu_oai, 6 swiglu_clamp
  float act_limit = 0.0F;
  std::uint64_t x = 0;
  bool x_is_f32 = false;
  std::uint64_t ids = 0, ids_stride = 0;
  std::uint64_t weights = 0, weights_stride = 0;
  std::uint64_t scale = 0;                           // F32 [experts], or 0
  std::uint64_t g_bias = 0, u_bias = 0, d_bias = 0;  // F16/F32 [logical_dim, experts], or 0
  bool bias_f32 = false;
  std::uint64_t y = 0;
  // Scratch.
  std::uint64_t tables = 0, sel = 0, rw = 0, x_half = 0, had_g = 0, had_u = 0, gu_g = 0, gu_u = 0,
                act_out = 0, d_out = 0, ctr = 0;
  std::uint64_t ctr_bytes = 0;  // the counters' bytes (MoeCoopCounterInts * 4)
  int slots_max = 0;
};
// Slots the coop scratch holds for `used` experts a token: up to 32 tokens
// (guarded by used * tokens <= kMoeCoopMaxSlots = 256).
inline constexpr int kMoeCoopMaxTokens = 32;
inline constexpr int kMoeCoopMaxSlots = 256;
std::expected<void, KernelFailure> CheckMoeCoop(const MoeCoopOperands& operands);

// Mixed-K2 mul1 (cb=2) host-rate validation: only K2 = 2*bits+half in
// {2,3,4,5,6,7,8,10,12,14,16} are instantiated in the mixed kernels.
bool IsValidMul1K2(int k2);
std::expected<void, KernelFailure> CheckMixedMul1Rates(std::span<const std::uint8_t> g,
                                                       std::span<const std::uint8_t> u,
                                                       std::span<const std::uint8_t> d,
                                                       bool require_gu_equal);

// Mixed-K2 mul1 (cb=2) decode MoE: heterogeneous per-expert pointer tables
// (g/u/d x trellis/suh/svh in `tables`) and per-expert K2 = 2*bits+half arrays.
struct MoeCoopMixedOperands {
  int max_k2_gu = 0;
  int max_k2_d = 0;
  // NOLINTBEGIN(modernize-avoid-c-arrays): mirrors MoeCoopOperands.
  std::uint64_t trellis_ptrs[3]{}, suh_ptrs[3]{}, svh_ptrs[3]{};
  std::uint64_t expert_k2[3]{};
  // NOLINTEND(modernize-avoid-c-arrays)
  // Optional host mirror of expert_k2 arrays; when non-empty, CheckMoeCoopMixed
  // verifies size == experts and every K2 is a compiled mul1 rate.
  std::array<std::span<const std::uint8_t>, 3> expert_k2_host{};
  int experts = 0;
  int width = 0;
  int hidden = 0;
  int logical_width = 0;
  int logical_hidden = 0;
  int used = 0, tokens = 0;
  int act = 0;
  float act_limit = 0.0F;
  std::uint64_t x = 0;
  bool x_is_f32 = false;
  std::uint64_t ids = 0;      // int32 [tokens, used]
  std::uint64_t weights = 0;  // fp32 [tokens, used]
  std::uint64_t y = 0;
  // Scratch.
  std::uint64_t had_g = 0, had_u = 0, gu_g = 0, gu_u = 0, act_out = 0, d_out = 0, ctr = 0;
  std::uint64_t ctr_bytes = 0;
  int slots_max = 0;
};
std::expected<void, KernelFailure> CheckMoeCoopMixed(const MoeCoopMixedOperands& operands);

// Mixed-K2 mul1 (cb=2) prefill PromptMoE: heterogeneous per-expert pointer
// tables (`tables`: 9 * experts int64 entries) and per-expert K2 arrays.
struct MoeFusedMixedOperands {
  // NOLINTBEGIN(modernize-avoid-c-arrays): mirrors MoeFusedOperands.
  std::uint64_t expert_k2[3]{};
  // NOLINTEND(modernize-avoid-c-arrays)
  // Optional host mirror of expert_k2 arrays; when non-empty, CheckMoeFusedMixed
  // verifies size == experts, every K2 is valid, and g[e] == u[e].
  std::array<std::span<const std::uint8_t>, 3> expert_k2_host{};
  int experts = 0;
  int width = 0;
  int hidden = 0;
  int logical_width = 0;
  int logical_hidden = 0;
  int used = 0, tokens = 0;
  int act = 0;
  float act_limit = 0.0F;
  std::uint64_t x = 0;  // F16 [tokens, width]
  std::uint64_t count = 0, slot_base = 0, token_sorted = 0, weight_sorted = 0, tables = 0;
  std::uint64_t order = 0;
  std::uint64_t prompt_xgu = 0, prompt_xd = 0, prompt_items = 0, prompt_waves = 0,
                prompt_counts = 0;
  int prompt_item_cap = 0;
  std::uint64_t y = 0;
  bool accumulate_out = false;
};
std::expected<void, KernelFailure> CheckMoeFusedMixed(const MoeFusedMixedOperands& operands);

// ExLlamaV3's fused prefill MoE (llmp_exl3_kernels.h MoeFusedLaunch, patch
// 0011) over the same weights and routing as MoeCoopOperands, for any token
// count. A prepare launch on the same stream builds the pointer tables, the
// experts' row counts (`count`, int64, experts + 1, the last zero) and first
// slots (`slot_base`, int64), the rows sorted by expert, stably in assignment
// order (`token_sorted` int64 tokens, `weight_sorted` F16 weights times
// scale[id]), each assignment's slot (`slot_of`, int32, -1 for an id outside
// [0, experts)) and the F16 input where `x` is F32 (`x_half`). The fused
// launches write each assignment's weighted output to its row of `slots`
// (F32 [assignments, W]) through `groups` expert groups' temp buffers of
// `rows_max` rows (`state_g`, `state_u` F16 [groups, rows_max, W],
// `interm_g`, `interm_u` F16 [groups, rows_max, F]); a gather writes y
// [W, tokens] F32, each token's slots summed in k order. CheckMoeFused makes
// CheckMoeCoop's checks of the weights and routing and of every scratch
// piece.
struct MoeFusedOperands {
  // NOLINTBEGIN(modernize-avoid-c-arrays): read in CUDA device code.
  std::uint64_t trellis[3]{}, suh[3]{}, svh[3]{};
  std::uint64_t trellis_pitch[3]{}, suh_pitch[3]{}, svh_pitch[3]{};
  // NOLINTEND(modernize-avoid-c-arrays)
  int experts = 0;
  format::Codebook codebook = format::Codebook::kNone;
  int bits_gu = 0, bits_d = 0;
  bool half_gu = false, half_d = false;
  int width = 0;           // W_pad
  int hidden = 0;          // F_pad
  int logical_width = 0;   // W (<= width; 0 means width)
  int logical_hidden = 0;  // F (<= hidden; 0 means hidden)
  int used = 0, tokens = 0;
  int act = 0;  // 0 SiLU, 1 tanh GELU, 3 swiglu_oai, 6 swiglu_clamp
  float act_limit = 0.0F;
  std::uint64_t x = 0;
  bool x_is_f32 = false;
  std::uint64_t ids = 0, ids_stride = 0;
  std::uint64_t weights = 0, weights_stride = 0;
  std::uint64_t scale = 0;                           // F32 [experts], or 0
  std::uint64_t g_bias = 0, u_bias = 0, d_bias = 0;  // F16/F32 [logical_dim, experts], or 0
  bool bias_f32 = false;
  std::uint64_t y = 0;
  // Scratch.
  std::uint64_t tables = 0, count = 0, slot_base = 0, token_sorted = 0, weight_sorted = 0,
                slot_of = 0, order = 0, x_half = 0, state_g = 0, state_u = 0, interm_g = 0,
                interm_u = 0, slots = 0;
  // Single-wave 64-row-item prompt scratch (Slice 5i): optional; when 0,
  // LaunchContext::MoeFused falls back to upstream's tiled exl3_moe_kernel.
  std::uint64_t prompt_xgu = 0, prompt_xd = 0, prompt_items = 0, prompt_waves = 0,
                prompt_counts = 0;
  int groups = 0, rows_max = 0, prompt_item_cap = 0;
  // Experts above this many rows are left to the heavy-expert tier
  // (heavy_moe.h, LaunchContext::MoeFused); 0, every expert fused.
  int heavy_rows = 0;
  // Opt-in FP8 E4M3 m16n8k32 PromptMoE path (requires execution::kHwFp8).
  bool fp8_prefill = false;
  // When true, skip zeroing `y` and accumulate directly onto its existing F32
  // contents (in-place add, e.g. `shexp_out` aliased as `y_init`).
  bool accumulate_out = false;
};
// Maximum experts supported by the single-wave 64-row-item prompt MoE kernels.
inline constexpr int kPromptMaxExperts = 1024;
// Assignment threshold above which PromptMoE runs in 2 item-packed waves of at
// most (a / 2) + 128 rows each, halving prompt_xgu + prompt_xd peak memory
// while keeping 1.0x expert weight reads and guaranteeing <= 2 waves under any
// routing skew (every PromptItem has <= 128 rows).
inline constexpr int kPromptTwoWaveMinAssignments = 4096;
inline constexpr int kPromptItemMaxRows = 128;

constexpr int MoeFusedPromptWaveCount(int tokens, int used, bool fp8_prefill = false) {
  if (fp8_prefill) return 1;
  const auto a = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(used);
  return a > static_cast<std::uint64_t>(kPromptTwoWaveMinAssignments) ? 2 : 1;
}

constexpr std::uint64_t MoeFusedPromptRowCap(int tokens, int used, bool fp8_prefill = false) {
  const auto a = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(used);
  if (fp8_prefill || a <= static_cast<std::uint64_t>(kPromptTwoWaveMinAssignments)) return a;
  return (a / 2ULL) + static_cast<std::uint64_t>(kPromptItemMaxRows);
}

constexpr std::uint64_t MoeFusedPromptXguBytes(int tokens, int used, int width,
                                               bool fp8_prefill = false) {
  const auto a = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(used);
  const auto w = static_cast<std::uint64_t>(width);
  if (fp8_prefill) {
    const std::uint64_t data = ((a * 2ULL * w) + 255ULL) & ~255ULL;
    const std::uint64_t scales = a * 2ULL * 4ULL;
    return data + scales;
  }
  return MoeFusedPromptRowCap(tokens, used, false) * 2ULL * w * 2ULL;
}

constexpr std::uint64_t MoeFusedPromptXdBytes(int tokens, int used, int hidden,
                                              bool fp8_prefill = false) {
  const auto a = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(used);
  const auto f = static_cast<std::uint64_t>(hidden);
  if (fp8_prefill) {
    const std::uint64_t data = ((a * f) + 255ULL) & ~255ULL;
    const std::uint64_t scales = a * (f / 128ULL) * 4ULL;
    return data + scales;
  }
  return MoeFusedPromptRowCap(tokens, used, false) * f * 2ULL;
}

// Maximum 64-row prompt items produced across all active experts for a call.
constexpr int MoeFusedPromptItemCap(int tokens, int used, int experts) {
  const auto a = static_cast<std::uint64_t>(tokens) * static_cast<std::uint64_t>(used);
  const auto e = static_cast<std::uint64_t>(experts);
  return static_cast<int>((a + (63ULL * std::min(a, e))) / 64ULL + 4ULL);
}
// The temp buffers' rows an expert group holds: upstream's FUSED_ROWS_WIDE
// (256; block_sparse_mlp.py). Experts above it run in windows (patch 0011).
inline constexpr int kMoeFusedRows = 256;
// At most this many assignments (tokens x top-k) a call: the gather's and
// the slots' int32 indexing.
inline constexpr int kMoeFusedMaxAssignments = 1 << 20;
// Per-chunk token ceiling so long-context (32K-128K) prefill keeps fused MoE
// slots and prompt scratch bounded even on small hidden-dimension models.
inline constexpr int kMoeFusedMaxSubTokens = 8192;
// L2-budgeted token sub-chunk size for LaunchContext::MoeFused: keeps the
// co-resident expert groups' active per-expert temp buffers (state_g, state_u,
// interm_g, interm_u) within the device's L2 cache without unnecessarily
// splitting chunks (and re-streaming all active expert weights from DRAM) just
// for the once-read input hidden_state. Returns `tokens` when L2 is unknown or
// the full chunk fits (capped at `kMoeFusedMaxSubTokens`); otherwise the largest
// power-of-two sub-chunk (>= 512) that fits.
// Sub-chunk tokens for MoeFused. PromptMoE (experts <= kPromptMaxExperts) stages
// weights/activations without per-group state_g/u or interm_g/u buffers, so it
// runs up to `kMoeFusedMaxSubTokens` (bounded by assignment and int32 x_half
// limits). Above `kPromptMaxExperts`, the legacy fallback bounds the co-resident
// expert groups' active temp buffers within L2.
constexpr int MoeFusedSubChunkTokens(int tokens, int used, int experts, int width, int hidden,
                                     int groups, int rows_max, std::uint64_t l2_bytes) {
  if (tokens <= 512) return tokens;
  const int assign_cap = used > 0 ? (kMoeFusedMaxAssignments / used) : tokens;
  const int width_cap = width > 0
                            ? static_cast<int>(std::min<std::uint64_t>(
                                  kMoeFusedMaxSubTokens, static_cast<std::uint64_t>(INT32_MAX) /
                                                             static_cast<std::uint64_t>(width)))
                            : kMoeFusedMaxSubTokens;
  const int max_sub = std::max(512, std::min({kMoeFusedMaxSubTokens, assign_cap, width_cap}));
  if (experts > 0 && experts <= kPromptMaxExperts) return std::min(tokens, max_sub);
  if (l2_bytes == 0 || width < 1 || hidden < 1 || groups < 1 || experts < 1 || used < 1 ||
      rows_max < 1) {
    return std::min(tokens, max_sub);
  }
  const auto temp_bytes = [&](int bt) -> std::uint64_t {
    const auto max_rows = static_cast<std::uint64_t>(rows_max);
    const std::uint64_t avg_rows = std::clamp<std::uint64_t>(
        ((static_cast<std::uint64_t>(bt) * static_cast<std::uint64_t>(used)) +
         static_cast<std::uint64_t>(experts) - 1ULL) /
            static_cast<std::uint64_t>(experts),
        std::min<std::uint64_t>(16ULL, max_rows), max_rows);
    return static_cast<std::uint64_t>(groups) * avg_rows *
           ((2ULL * static_cast<std::uint64_t>(width)) +
            (2ULL * static_cast<std::uint64_t>(hidden))) *
           2ULL;
  };
  if (tokens <= max_sub && temp_bytes(tokens) <= l2_bytes) return tokens;
  int candidate = 512;
  const int limit = std::min(tokens, max_sub);
  while (static_cast<std::uint64_t>(candidate) * 2ULL <= static_cast<std::uint64_t>(limit) &&
         static_cast<std::uint64_t>(candidate) * 2ULL < static_cast<std::uint64_t>(tokens) &&
         temp_bytes(candidate * 2) <= l2_bytes) {
    candidate *= 2;
  }
  return candidate;
}
std::expected<void, KernelFailure> CheckMoeFused(const MoeFusedOperands& operands,
                                                 std::uint64_t locks, int scratch_tokens = 0);

// Columns [column, column + columns) of the linear's weights, reconstructed
// into w (k × columns F16, row-major): in the rotated basis
// (reconstruct_kernel) or, fused, with both Hadamard transforms and the
// side vectors applied (reconstruct_had_kernel).
struct ReconstructOperands {
  Weights weights;
  std::uint64_t w = 0;
  int column = 0;
  int columns = 0;
  bool fused = false;
};
std::expected<void, KernelFailure> CheckReconstruct(const ReconstructOperands& operands);

// 128-point Hadamard transforms of the rows of x (rows × columns) into y,
// which is x itself or disjoint from it: F16 with the input scale
// (had_hf_r_128_kernel<true, false>), or F16 or F32 with the output scale
// (had_{hf,ff}_r_128_kernel<false, true>).
struct HadamardOperands {
  std::uint64_t x = 0;
  std::uint64_t y = 0;
  std::uint64_t scale = 0;  // columns F16
  int rows = 0;
  int columns = 0;
  Output type = Output::kF16;
  bool input_scale = true;  // else the output scale
};
std::expected<void, KernelFailure> CheckHadamard(const HadamardOperands& operands);

// y = x + bias in F16, bias broadcast over x's rows (add_kernel_hhh);
// y is x itself or disjoint from it.
struct BiasOperands {
  std::uint64_t x = 0;
  std::uint64_t bias = 0;
  std::uint64_t y = 0;
  int rows = 0;
  int columns = 0;
};
std::expected<void, KernelFailure> CheckBias(const BiasOperands& operands);

// A pinned algorithm (exl3-recon-pin.json): the nine CUBLASLT_ALGO_CONFIG
// attributes, in the table's order (algo_id, tile, splitk, reduction,
// swizzle, custom, stages, inner_shape, cluster_shape), and the GEMM they
// were pinned for, as the table records it: m, k, n (the slice's columns,
// the table's n and lda), ldc and the output (HSH F16, HSS F32). The
// approved rule pins each GEMM on its own; ReconGemm runs a pin for exactly
// its GEMM and refuses any other, an unpinned size included
// (docs/backend-proof.md, "EXL3 reconstruction-path linears").
struct LtAlgorithm {
  std::array<std::uint64_t, 9> config{};
  int m = 0;
  int k = 0;
  int n = 0;
  int ldc = 0;
  Output output = Output::kF16;
};

// The reconstruction GEMM's operands (recon_gemm.h).
struct ReconGemmOperands {
  std::uint64_t w = 0;  // k × n F16, row-major
  std::uint64_t x = 0;  // m × k F16, row-major
  std::uint64_t y = 0;  // m rows of n, ldc apart, F16 or F32
  int m = 0;
  int k = 0;
  int n = 0;
  int ldc = 0;
  Output output = Output::kF16;
  // Unpinned GEMMs only: a cuBLASLt workspace (256-byte aligned, 0 for none),
  // which lets the heuristic take algorithms that need one (slice D2f-1).
  std::uint64_t workspace = 0;
  std::uint64_t workspace_bytes = 0;
  int batch = 1;  // consecutive full matrices, no inter-batch padding
};
// The workspace one reconstruction linear's unpinned GEMMs share (upstream's
// heuristic gives cuBLASLt 16 MiB).
inline constexpr std::uint64_t kReconWorkspaceBytes = 16ULL << 20;
std::expected<void, KernelFailure> CheckReconGemm(const ReconGemmOperands& operands);

// The paths of one linear (linear.h).
enum class LinearPath : std::uint8_t { kPacked, kReconstruct, kReconstructFused };

// Upstream's choice for `rows` rows (exl3.py): packed through 144 rows
// (AUTO_RECONSTRUCT_THRESHOLD), reconstructed above, fused from 1,024 rows.
LinearPath UpstreamPath(int rows);
// The generic (device-selected) source's crossover on a device architecture
// for a k x n weight: reconstructed from `reconstruct` rows, fused from
// `fused` (reconstruct == fused: no unfused range). Upstream's 145 and 1,024
// unless the device's measurements moved them for that size (DevThresh,
// docs/experiments/m35-devthresh/README.md).
struct ReconstructCrossover {
  int reconstruct = 145;
  int fused = 1024;
};
ReconstructCrossover DeviceCrossover(std::uint32_t arch, std::uint64_t k, std::uint64_t n);
// The crossover's smallest reconstruct and fused rows, and its largest
// reconstruct rows, over every weight size.
ReconstructCrossover DeviceCrossoverLeast(std::uint32_t arch);
int DeviceCrossoverMost(std::uint32_t arch);
// One past the last row of any weight size's unfused range (0: none).
int DeviceUnfusedEnd(std::uint32_t arch);
// DeviceCrossover's path for `rows` rows on `arch`.
LinearPath DevicePath(std::uint32_t arch, int rows, std::uint64_t k, std::uint64_t n);
// Upstream's slices of an n-column reconstruction (exl3.py,
// reconstruct_hgemm): one slice up to 32,768 columns, else slices of
// 32,768 and a remainder, in order.
std::vector<int> ReconstructSlices(int n);
// Its weight scratch: k × min(n, 32,768) F16.
std::uint64_t ReconstructScratchBytes(const Weights& weights);

// One linear through the reconstruction path (linear.h): x (m × k F16)
// into y (m × n), with xh (m × k F16, the transformed input; unused when
// fused) and w (ReconstructScratchBytes) as scratch, and an optional F16
// bias (0 for none).
struct ReconstructedOperands {
  Weights weights;
  std::uint64_t x = 0;
  std::uint64_t xh = 0;
  std::uint64_t w = 0;
  std::uint64_t y = 0;
  Output output = Output::kF16;
  int m = 0;
  std::uint64_t bias = 0;
  // kReconWorkspaceBytes after w, or 0 for none.
  std::uint64_t workspace = 0;
};
// What the per-launch checks cannot see across launches: the scratch the
// path writes (xh, then w for each slice) overlaps nothing it later reads
// or writes (x, xh, y), and nothing it writes (xh, w, y) holds the weights
// or the bias.
std::expected<void, KernelFailure> CheckReconstructedScratch(const ReconstructedOperands& operands,
                                                             bool fused);

}  // namespace llmp::kernels::exl3

#endif  // LLMP_KERNELS_EXL3_VALIDATE_H_
