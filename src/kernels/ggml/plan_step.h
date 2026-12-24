// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#ifndef LLMP_KERNELS_GGML_PLAN_STEP_H_
#define LLMP_KERNELS_GGML_PLAN_STEP_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "execution/registry.h"
#include "ggml.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"

namespace llmp::kernels::ggml {

// The device's part of upstream's choices.
struct DeviceChoices {
  // Exact declarations of opaque selected-source markers. Empty by default.
  std::function<const execution::Implementation*(const ggml_tensor*)> selected = nullptr;
  // Exact per-node choice from the selected IR implementation. Empty preserves
  // the ordinary direct convolution; never inferred from geometry alone.
  std::function<bool(const ggml_tensor*)> conv2d_tiled = nullptr;
  // The family ggml_cuda_mul_mat selects for a product, or a refusal where
  // it would take a path no implementation here has.
  std::function<std::expected<MulMatPath, KernelFailure>(const ggml_tensor*)> mul_mat;
  // Pinned local D256/GQA2 solo choice. Without a device selector use
  // the checked group2 MMA primitive; existing attention paths stay intact.
  std::function<bool(const ggml_tensor*)> flash_attn_vec256 = nullptr;
  // XM2: the FA2-class prefill attention where its measured band selects it
  // (ops_ext.h FlashAttnFa2Selected). Empty keeps GGML's kernels.
  std::function<bool(const ggml_tensor*)> flash_attn_fa2 = nullptr;
  // Exact IR-level decision-mask FA2 selection predicate (ops_ext.h
  // FlashAttnFa2DecisionSelected), guarding mask elision in PlacePhysical.
  std::function<bool(std::int64_t head_dim, std::int64_t q_rows, std::int64_t cells,
                     std::int64_t heads)>
      flash_attn_fa2_decision = nullptr;
  // ops.h MulMatVecFusible: the MMVF fusion gates' device condition.
  std::function<bool(const ggml_tensor*)> vector_fusible;
  // ops_ext.h SelectMulMatQ: the family upstream routes a quantized
  // mul_mat or mul_mat_id to. Without it, quantized products are refused.
  std::function<std::expected<QuantMulMatPath, KernelFailure>(const ggml_tensor*)> quant;
  // validate_ext.h CheckMmvqRowFootprint(node, MmvqRowsPerBlock(launch, node)):
  // whether ordinary MMVQ's unguarded row block divides the weight's output
  // rows (ne[1] % rows_per_block == 0). When false, lowering uses the guarded
  // row primitive (llmp.mul_mat*.mmvq_rows) instead of ordinary MMVQ.
  std::function<bool(const ggml_tensor*)> mmvq_row_footprint_ok = nullptr;
  // Shape/type-only original dense MMVQ selection, used transiently while
  // constructing graph descriptors. Empty means preserve ordinary products.
  std::function<bool(ggml_type, std::int64_t)> dense_mmvq_shape = nullptr;
  // Measured device/shape eligibility for the default-off raw Q2_K D2R
  // product. A CPU planner may supply a model of this predicate.
  std::function<bool(const ggml_tensor*)> q2_d2r_fits = nullptr;
  std::function<bool(const ggml_tensor*)> ds4_hca_fits = nullptr;
  // The device condition of pair_glu (below) for an (up, gate) pair: ops_ext.h
  // MulMatIdQPairGluSupported. Without it, the write-back pair is never planned.
  std::function<bool(const ggml_tensor*, const ggml_tensor*)> pair_glu_fits = nullptr;
  // The device condition for ungated IQ2_XXS relu2 Q8_1 write-back: ops_ext.h
  // MulMatIdQCompactRelu2Q8Supported.
  std::function<bool(const ggml_tensor*)> compact_relu2_q8_fits = nullptr;
  // Whether a Q2_K prequantized consumer will read D2S6 on this device/shape:
  // ops_ext.h MulMatQ2kPrequantD2s6Fits. Without it, Q2_K down weights skip
  // prequantized D2S6 fusion.
  std::function<bool(const ggml_tensor*)> q2k_prequant_d2s6_fits = nullptr;
  // A speculative verify's plan (D-092): every matrix product of up to
  // kRowsMaxColumns columns (tokens) runs a row-invariant implementation
  // (the quantized ones llmp.mul_mat*.mmvq_rows, or llmp.vecq one token at
  // a time where the one-row step's measured winner is VecQ; the float ones
  // MMVF), whatever upstream would route it to, so that each row equals the
  // one-row plan's; a wider product is refused. A fused norm/RoPE takes
  // its one-token launch. Everything else as upstream.
  bool row_invariant = false;
  // Planned without upstream's fusion, an RMSNorm and the mul that scales
  // it (RmsNormMulFusionAt's structural conditions) still run as the fused
  // RMSNorm-mul: llmpalooza's fast plans (DeepSeek V4's, the owner's policy of
  // 2026-09-28), which do not reproduce upstream's unfused arithmetic.
  bool fuse_norms = false;
  // Exact first nodes of IR-selected float product fusions. Empty by
  // default; it never enables fusion for other products in the graph.
  std::function<bool(const ggml_tensor*)> float_product_fusion = nullptr;
  // Where set, the groups a plan's caller already chose (the IR's grouped
  // stores): a store's group, zero for none; consecutive stores group only
  // within one nonzero group, never greedily past it (another owner's
  // attention between them in the IR may sit elsewhere in the graph).
  std::function<std::size_t(const ggml_tensor*)> set_rows_group = nullptr;
  std::function<bool(const ggml_tensor*, const ggml_tensor*, const ggml_tensor*)>
      quant_glu_fusible = nullptr;
  // And float products of at most kRowInvariantColumns columns run GGML's
  // vector kernel (MMVF) whatever upstream would route them to (MMF past
  // one BF16 column): a verify's router and head mixes.
  bool vector_floats = false;
  // The same vector kernel selected for individual float products, rather
  // than all of them. Other products keep the ordinary device selector.
  std::function<bool(const ggml_tensor*)> vector_float_node = nullptr;
  // Separate measured policy for GeGLU MMVF fusion, default off. Ordinary
  // MMVF eligibility alone does not qualify GeGLU: the shared N2112 screen
  // loses. The predicate receives the up product; full structural, precision
  // and memory checks still apply. No current model enables this callback.
  std::function<bool(const ggml_tensor*)> geglu_fusible = nullptr;
  // Benchmark-only literal ds4 HCA comparison. Tagged causal metadata and
  // measured device/layout eligibility are both required; fallback is stable.
  bool ds4_hca = false;
  // Share a sparse query tile's KV union only for measured fast shapes.
  // Count-based DeepSeek HCA masks retain the ordinary implementation;
  // selected-list CSA and window masks may use sharing when opted in.
  // Unknown/reference graphs retain the original column selection.
  bool wide_sparse_attention = false;
  // The shared IR can select the same recipe for individual operations.
  // This does not opt neighboring attention nodes into a different recipe.
  std::function<bool(const ggml_tensor*)> wide_sparse_attention_node = nullptr;
  // Where an HC post with F16 rows reads the routed experts' ordered
  // reduction plus the shared expert, form that sum in the post's kernel
  // (dsv4_hc_norm.h Dsv4HcPostExpertsAt) instead of writing it.
  bool hc_post_experts = false;
};

// One implementation's run over its nodes, in the order implementations.h
// lists for it.
struct PlanStep {
  llmp::ir::OpKey operation = llmp::ir::Primitive(llmp::ir::Op::kAdd);
  std::string_view implementation;
  std::vector<ggml_tensor*> nodes;
  // The lane it runs on (AssignLanes): 0, the context's stream, or 1 to
  // kMaxLanes, a concurrent lane inside a region.
  std::uint8_t lane = 0;
};

inline constexpr std::uint32_t kMaxLanes = 4;
struct LaneTag {
  std::uint8_t lane = 0;     // 1 to kMaxLanes; 0 keeps the step on the stream
  std::uint32_t region = 0;  // 1 on; 0 is no region
};
using LaneTags = std::vector<std::pair<const ggml_tensor*, LaneTag>>;

struct GraphPlan {
  std::vector<PlanStep> steps;
  // Each region's first and last steps, in order and disjoint.
  struct Region {
    std::uint32_t first = 0;
    std::uint32_t last = 0;
  };
  std::vector<Region> regions;
  std::uint64_t rows = 1;

  // The plan as the registry takes it (execution/registry.h).
  std::vector<execution::Choice> Choices() const;
};

// Gives `plan`'s steps their nodes' lanes and records the regions' spans;
// regions whose spans overlap are joined. A step whose implementation
// `on_stream` names keeps lane 0: one that borrows cuBLAS, whose handle and
// workspace are the context stream's (implementations.h UsesCublas; without
// `on_stream`, GGML's cuBLAS product and llmp.gemm.bf16).
void AssignLanes(GraphPlan& plan, const LaneTags& tags,
                 const std::function<bool(std::string_view)>& on_stream = {});

// The order concurrent lanes need inside a region (BoundGraph::Run): before
// a step, the other lanes it must wait for. A step waits for the last
// writer of every tensor it reads or writes (read after write, write after
// write) and for every lane that read a tensor it writes since that write
// (write after read). Tensors are storage (a view counts as its source);
// two separate leaf tensors bound to overlapping memory are not linked, so
// lanes must not share memory through distinct leaves.
// Lane 0 is the context's stream; a wait covers everything the awaited lane
// has queued so far.
class LaneOrder {
 public:
  static constexpr std::size_t kLanes = kMaxLanes + 1;

  // The lanes `lane` must wait for before a step reading `reads` and
  // writing `writes`, each once, in lane order.
  std::vector<std::uint8_t> Before(std::uint8_t lane, std::span<const ggml_tensor* const> reads,
                                   std::span<const ggml_tensor* const> writes) const;
  // `waiter` waited for everything `on` has queued.
  void Waited(std::uint8_t waiter, std::uint8_t on);
  // A step queued on `lane`.
  void Queued(std::uint8_t lane, std::span<const ggml_tensor* const> reads,
              std::span<const ggml_tensor* const> writes);
  // A region ended: every lane joined to the stream, nothing outstanding.
  void Reset();

 private:
  struct Access {
    std::uint8_t writer = 0;
    std::uint64_t written = 0;                 // the writer's count at the write; 0: none
    std::array<std::uint64_t, kLanes> read{};  // each lane's count at its last read since
  };
  std::array<std::uint64_t, kLanes> queued_{};
  std::array<std::array<std::uint64_t, kLanes>, kLanes> seen_{};
  std::unordered_map<const ggml_tensor*, Access> access_;
};

// The module's implementation names (implementations.h).
inline constexpr std::string_view kRmsNormMulFused = "ggml.rms_norm_mul.fused";
inline constexpr std::string_view kRmsNormMulUnfused = "ggml.rms_norm_mul.unfused";
inline constexpr std::string_view kRmsNormName = "ggml.rms_norm";
inline constexpr std::string_view kAddName = "ggml.add";
inline constexpr std::string_view kMulName = "ggml.mul";
inline constexpr std::string_view kMulMatVector = "ggml.mul_mat.mmvf";
inline constexpr std::string_view kMulMatTensorCore = "ggml.mul_mat.mmf";
inline constexpr std::string_view kMulMatCublas = "ggml.mul_mat.cublas";
inline constexpr std::string_view kMulMatCublasQ = "ggml.mul_mat.cublas_q";
inline constexpr std::string_view kGetRowsName = "ggml.get_rows";
inline constexpr std::string_view kSetRowsName = "ggml.set_rows";
inline constexpr std::string_view kRopeName = "ggml.rope.neox";
inline constexpr std::string_view kRopeSetRowsFused = "ggml.rope_set_rows.fused";
inline constexpr std::string_view kSoftMaxName = "ggml.soft_max";
inline constexpr std::string_view kContName = "ggml.cont";
inline constexpr std::string_view kSwiGluName = "ggml.swiglu";
inline constexpr std::string_view kGeGluName = "ggml.geglu";
inline constexpr std::string_view kMulMatGeGluFused = "ggml.mul_mat_geglu.mmvf_fused";
inline constexpr std::string_view kMulMatAddFused = "ggml.mul_mat_add.mmvf_fused";
inline constexpr std::string_view kMulMatGluFused = "ggml.mul_mat_glu.mmvf_fused";
// M3's (ops_ext.h), planned with fusion off only.
inline constexpr std::string_view kMulMatVecQ = "ggml.mul_mat.mmvq";
inline constexpr std::string_view kMulMatGluQFused = "ggml.mul_mat_glu.mmvq_fused";
inline constexpr std::string_view kMulMatGeGluQFused = "ggml.mul_mat_geglu.mmvq_fused";
inline constexpr std::string_view kMulMatGluMmqFused = "ggml.mul_mat_glu.mmq_fused";
inline constexpr std::string_view kMulMatGeGluMmqFused = "ggml.mul_mat_geglu.mmq_fused";
inline constexpr std::string_view kMulMatAddMmq = "ggml.mul_mat_add.mmq";
inline constexpr std::string_view kGluMulMatMmq = "ggml.glu_mul_mat.mmq";
inline constexpr std::string_view kGluMulMatAddMmq = "ggml.glu_mul_mat_add.mmq";
inline constexpr std::string_view kMulMatGluMmqFusedQ8D4 = "llmp.mul_mat_glu.mmq_fused_q8_d4";
inline constexpr std::string_view kMulMatGluMmqFusedQ8Ds4 = "llmp.mul_mat_glu.mmq_fused_q8_ds4";
inline constexpr std::string_view kMulMatGluMmqFusedQ8D2s6 = "llmp.mul_mat_glu.mmq_fused_q8_d2s6";
inline constexpr std::string_view kMulMatQPrequant = "llmp.mul_mat.mmq_prequant";
inline constexpr std::string_view kMulMatAddMmqPrequant = "llmp.mul_mat_add.mmq_prequant";
inline constexpr std::string_view kMulMatQ = "ggml.mul_mat.mmq";
inline constexpr std::string_view kMulMatQPairDense = "llmp.mul_mat.mmq_pair_dense";
inline constexpr std::string_view kMulMatHadamard = "ggml.mul_mat.fwht";
inline constexpr std::string_view kMulMatIdVecQ = "ggml.mul_mat_id.mmvq";
inline constexpr std::string_view kMulMatIdGluQFused = "ggml.mul_mat_id_glu.mmvq_fused";
inline constexpr std::string_view kMulMatIdAddQFused = "ggml.mul_mat_id_add.mmvq_fused";
inline constexpr std::string_view kMulMatIdQ = "ggml.mul_mat_id.mmq";
inline constexpr std::string_view kMulMatIdQPair = "llmp.mul_mat_id.mmq_pair";
inline constexpr std::string_view kMulMatIdQCompact = "llmp.mul_mat_id.mmq_compact";
inline constexpr std::string_view kMulMatIdQPairCompact = "llmp.mul_mat_id.mmq_pair_compact";
inline constexpr std::string_view kMulMatIdQPairGlu = "llmp.mul_mat_id.mmq_pair_glu";
inline constexpr std::string_view kMulMatIdQPairGluQ8 = "llmp.mul_mat_id.mmq_pair_glu_q8";
inline constexpr std::string_view kMulMatIdQPairGluQ8D4 = "llmp.mul_mat_id.mmq_pair_glu_q8_d4";
inline constexpr std::string_view kMulMatIdQPairGluQ8Ds4 = "llmp.mul_mat_id.mmq_pair_glu_q8_ds4";
inline constexpr std::string_view kMulMatIdQCompactRelu2Q8 = "llmp.mul_mat_id.mmq_compact_relu2_q8";
inline constexpr std::string_view kMulMatIdQCompactPrequant =
    "llmp.mul_mat_id.mmq_compact_prequant";
inline constexpr std::string_view kMulMatIdQ2D2r = "llmp.mul_mat_id.q2_d2r";
inline constexpr std::string_view kSubName = "ggml.sub";
inline constexpr std::string_view kDivName = "ggml.div";
inline constexpr std::string_view kScaleName = "ggml.scale";
inline constexpr std::string_view kUnaryName = "ggml.unary";
inline constexpr std::string_view kClampName = "ggml.clamp";
inline constexpr std::string_view kFillName = "ggml.fill";
inline constexpr std::string_view kRepeatName = "ggml.repeat";
inline constexpr std::string_view kConcatName = "ggml.concat";
inline constexpr std::string_view kSumRowsName = "ggml.sum_rows";
inline constexpr std::string_view kArgsortName = "ggml.argsort.bitonic";
inline constexpr std::string_view kTopKName = "ggml.top_k.radix";
inline constexpr std::string_view kSwiGluClampName = "ggml.swiglu_clamp";
inline constexpr std::string_view kRopeExtName = "ggml.rope.ext";
inline constexpr std::string_view kGetRowsExtName = "ggml.get_rows.ext";
inline constexpr std::string_view kSetRowsExtName = "ggml.set_rows.ext";
inline constexpr std::string_view kLightningIndexerName = "ggml.lightning_indexer.wmma";
inline constexpr std::string_view kHcCombName = "ggml.hc_comb";
inline constexpr std::string_view kHcPreName = "ggml.hc_pre";
inline constexpr std::string_view kHcPostName = "ggml.hc_post";
inline constexpr std::string_view kFlashAttnVec256Name = "ggml.flash_attn_ext.vec_d256";
inline constexpr std::string_view kFlashAttnMmaGqa2Name = "ggml.flash_attn_ext.mma_gqa2";
inline constexpr std::string_view kFlashAttnFa2Name = "llmp.flash_attn_ext.fa2";
inline constexpr std::string_view kFlashAttnFa2OutName = "llmp.flash_attn_ext.fa2_out";
inline constexpr std::string_view kFlashAttnFa2F16QName = "llmp.flash_attn_ext.fa2_f16q";
inline constexpr std::string_view kFlashAttnFa2F16QOutName = "llmp.flash_attn_ext.fa2_f16q_out";
inline constexpr std::string_view kFlashAttnMmaName = "ggml.flash_attn_ext.mma";
inline constexpr std::string_view kFlashAttnMmaWideName = "llmp.flash_attn_ext.mma_wide";
inline constexpr std::string_view kDsv4HcaTokentileName = "llmp.mqa.hca_tokentile";
inline constexpr std::string_view kSsmConvName = "ggml.ssm_conv";
inline constexpr std::string_view kGatedDeltaNetName = "ggml.gated_delta_net";
// llmpalooza's own operations on GGML tensors (llmp_ops.h).
inline constexpr std::string_view kMxfp8MulMatVecName = "llmp.mxfp8.mul_mat_vec";
inline constexpr std::string_view kMxfp8SiblingsName = "llmp.mxfp8.mul_mat_vec_siblings";
inline constexpr std::string_view kMxfp8VecR1W4Name = "llmp.mxfp8.mul_mat_vec.r1_w4";
inline constexpr std::string_view kMxfp8VecR2W4Name = "llmp.mxfp8.mul_mat_vec.r2_w4";
inline constexpr std::string_view kMxfp8VecR4W4Name = "llmp.mxfp8.mul_mat_vec.r4_w4";
inline constexpr std::string_view kNvfp4RowsName = "llmp.nvfp4.get_rows";
inline constexpr std::string_view kQRowsName = "llmp.qrows.get_rows";
inline constexpr std::string_view kHcCombineName = "llmp.hc.combine";
inline constexpr std::string_view kPleMixName = "llmp.ple.mix";
inline constexpr std::string_view kHcNormName = "llmp.hc.norm";
inline constexpr std::string_view kHcMixName = "llmp.hc.mix";
inline constexpr std::string_view kMoeGluName = "llmp.moe.glu";
inline constexpr std::string_view kMoeCombineName = "llmp.moe.combine";
inline constexpr std::string_view kBf16Name = "llmp.bf16";
inline constexpr std::string_view kGemmBf16Name = "llmp.gemm.bf16";
inline constexpr std::string_view kGemmBf16QuantName = "llmp.gemm.bf16_q";
inline constexpr std::string_view kGatedDeltaNetColumnsName = "llmp.gated_delta_net.columns";
inline constexpr std::string_view kGatedDeltaNetLanesName = "llmp.gated_delta_net.lanes";
inline constexpr std::string_view kGatedDeltaNetChunkedName = "llmp.gated_delta_net.chunked";
inline constexpr std::string_view kKdaStepName = "llmp.kda.step";
inline constexpr std::string_view kKdaChunkName = "llmp.kda.chunk";
inline constexpr std::string_view kKdaFusedStepName = "llmp.kda.fused_step";
inline constexpr std::string_view kKdaFusedChunkName = "llmp.kda.fused_chunk";
inline constexpr std::string_view kMoeRouteName = "llmp.moe.route";
inline constexpr std::string_view kMoeQuantizeName = "llmp.moe.quantize";
inline constexpr std::string_view kMoeGemmName = "llmp.moe.gemm.cutlass";
inline constexpr std::string_view kMoeGluQuantizeName = "llmp.moe.glu_quantize";
inline constexpr std::string_view kMoeCombineSortedName = "llmp.moe.combine_sorted";
inline constexpr std::string_view kMoeGemvName = "llmp.moe.gemv";
inline constexpr std::string_view kGdnConvName = "llmp.gdn.conv";
inline constexpr std::string_view kGdnChunkName = "llmp.gdn.chunk";
inline constexpr std::string_view kGdnGateProductsName = "llmp.gdn.gate_products";
inline constexpr std::string_view kGdnNormGateName = "llmp.gdn.norm_gate";
inline constexpr std::string_view kKdaDecayGateName = "llmp.kda.decay_gate";
inline constexpr std::string_view kArgmaxName = "llmp.argmax";
inline constexpr std::string_view kMxfp8QuantizeName = "llmp.mxfp8.quantize";
inline constexpr std::string_view kRelu2Mxfp8QuantizeName = "llmp.relu2.mxfp8_quantize";
inline constexpr std::string_view kMxfp8SwizzleName = "llmp.mxfp8.swizzle";
inline constexpr std::string_view kMxfp8GemmName = "llmp.mxfp8.gemm.cutlass";
inline constexpr std::string_view kMxfp8GemmAddName = "llmp.mxfp8.gemm_add.cutlass";
inline constexpr std::string_view kMxfp8MoeQuantizeName = "llmp.mxfp8.moe.quantize";
inline constexpr std::string_view kMxfp8MoeSwizzleName = "llmp.mxfp8.moe.swizzle";
inline constexpr std::string_view kMxfp8MoeGemmName = "llmp.mxfp8.moe.gemm.cutlass";
inline constexpr std::string_view kMxfp8MoeUnsortName = "llmp.mxfp8.moe.unsort";
inline constexpr std::string_view kMxfp8MoeGluQuantizeName = "llmp.mxfp8.moe.glu_quantize";
inline constexpr std::string_view kMxfp8MoeCombineSortedName = "llmp.mxfp8.moe.combine_sorted";
inline constexpr std::string_view kMxfp8MoeGemvName = "llmp.mxfp8.moe.gemv";
inline constexpr std::string_view kNvfp4GemmName = "llmp.nvfp4.gemm.cutlass";
inline constexpr std::string_view kHcPrepName = "llmp.hc.prep";
inline constexpr std::string_view kGemvBf16InvariantName = "llmp.gemv.bf16.row_invariant";
inline constexpr std::string_view kGemvBf16HcLoName = "llmp.gemv.bf16.hc_lo";
inline constexpr std::string_view kGemmBf16HcFoldName = "llmp.gemm.bf16.hc_fold";
inline constexpr std::string_view kGemmBf16QuantHcFoldName = "llmp.gemm.bf16_q.hc_fold";
inline constexpr std::string_view kHcPrepScalarName = "llmp.hc.prep.scalar";
inline constexpr std::string_view kHcLoName = "llmp.hc.lo";
inline constexpr std::string_view kSpatialChannelNormName = "llmp.image.spatial_channel_norm";
inline constexpr std::string_view kGroupNormName = "llmp.image.group_norm";
inline constexpr std::string_view kNormRopeSectionsName = "llmp.image.rms_norm_mul_rope_sections";
inline constexpr std::string_view kSwiGluBf16Name = "llmp.image.swiglu_bf16";
inline constexpr std::string_view kGeGluBf16Name = "llmp.geglu_bf16";
inline constexpr std::string_view kSwiGluF16Name = "llmp.swiglu_f16";
inline constexpr std::string_view kGeGluF16Name = "llmp.geglu_f16";
inline constexpr std::string_view kGemmBf16LtName = "llmp.gemm.bf16_lt";
inline constexpr std::string_view kAttentionMaskPackName = "llmp.image.attention_mask_pack";
inline constexpr std::string_view kRopeTableName = "llmp.image.rope_table";
inline constexpr std::string_view kQkAttentionName = "llmp.image.qk_attention";
inline constexpr std::string_view kLayerNormModulateSplitName =
    "llmp.image.layer_norm_modulate_split";
inline constexpr std::string_view kGatedResidualSplitName = "llmp.image.gated_residual_split";
inline constexpr std::string_view kGatedResidualModulateSplitName =
    "llmp.image.gated_residual_modulate_split";
inline constexpr std::string_view kDupUpAddName = "llmp.image.dup_up_add";
inline constexpr std::string_view kRelativeWindowAttnName = "llmp.relative_window_attn";
inline constexpr std::string_view kConv1x1Name = "llmp.image.conv1x1";
inline constexpr std::string_view kConv2dStridedName = "llmp.image.conv2d.strided";
inline constexpr std::string_view kHcMixBf16Name = "llmp.hc.mix_bf16";
inline constexpr std::string_view kMoeRouterName = "llmp.moe.router";
inline constexpr std::string_view kGdnHistoryName = "llmp.gdn.history";
inline constexpr std::string_view kGdnStepName = "llmp.gdn.step";
inline constexpr std::string_view kGdnGatesName = "llmp.gdn.gates";
inline constexpr std::string_view kGdnOwnersConvName = "llmp.gdn.owners_conv";
inline constexpr std::string_view kGdnOwnersStepName = "llmp.gdn.owners_step";
inline constexpr std::string_view kKdaOwnersStepName = "llmp.kda.owners_step";
inline constexpr std::string_view kGdnOwnersCommitHistName = "llmp.gdn.owners_commit_hist";
inline constexpr std::string_view kGdnOwnersCommitStepName = "llmp.gdn.owners_commit_step";
inline constexpr std::string_view kKdaOwnersCommitStepName = "llmp.kda.owners_commit_step";
inline constexpr std::string_view kQ16_0DecodeName = "llmp.q16_0.decode";
inline constexpr std::string_view kQ16_0StoreName = "llmp.q16_0.store";
inline constexpr std::string_view kMlaKvPrepName = "llmp.mla.kv_prep";
inline constexpr std::string_view kSsmScanName = "llmp.ssm.scan";
inline constexpr std::string_view kSsmDtName = "llmp.ssm.dt";
inline constexpr std::string_view kSsmGateNormName = "llmp.ssm.gate_norm";
inline constexpr std::string_view kSsmChunkName = "llmp.ssm.chunk";
inline constexpr std::string_view kSsmOwnersConvName = "llmp.ssm.owners_conv";
inline constexpr std::string_view kSsmOwnersScanName = "llmp.ssm.owners_scan";
inline constexpr std::string_view kGdnRectName = "llmp.gdn.rect";
inline constexpr std::string_view kQsaPrepStreamingName = "llmp.qsa.prep.streaming";
inline constexpr std::string_view kQsaPoolStreamingName = "llmp.qsa.pool.streaming";
inline constexpr std::string_view kQsaPrepName = "llmp.qsa.prep";
inline constexpr std::string_view kQsaGateQuantizeName = "llmp.qsa.gate_quantize";
inline constexpr std::string_view kQsaPoolName = "llmp.qsa.pool";
inline constexpr std::string_view kQsaTopKName = "llmp.qsa.topk";
inline constexpr std::string_view kQsaAttnName = "llmp.qsa.attn";
// DeepSeek V4's fast plan (llmp_ops.h).
inline constexpr std::string_view kQuantizeQ8Name = "llmp.q8_1";
inline constexpr std::string_view kMmvqPreparedName = "llmp.mmvq.prepared";
inline constexpr std::string_view kMmvqMoeName = "llmp.mmvq.moe";
inline constexpr std::string_view kVecQName = "llmp.vecq";
inline constexpr std::string_view kDsv4RouteName = "llmp.moe.sigmoid_route";
inline constexpr std::string_view kVideoRopeName = "llmp.rope.video_multi";
inline constexpr std::string_view kDsv4CombineName = "llmp.moe.ordered_combine";
inline constexpr std::string_view kDsv4HcMixName = "llmp.hc.sinkhorn_mix";
inline constexpr std::string_view kDsv4HcPreName = "llmp.hc.weighted_pre";
inline constexpr std::string_view kDsv4HcPrePackedName = "llmp.hc.weighted_pre_packed";
inline constexpr std::string_view kDsv4CompressName = "llmp.mqa.compress";
inline constexpr std::string_view kVisibleTopKName = "llmp.visible_top_k";
inline constexpr std::string_view kStableTopKName = "llmp.top_k.stable";
inline constexpr std::string_view kSelectedMaskName = "llmp.selected_mask";
inline constexpr std::string_view kPrefixOverwriteName = "llmp.prefix_overwrite";
inline constexpr std::string_view kRelativeBiasName = "llmp.relative_bias";
inline constexpr std::string_view kFwhtName = "llmp.fwht";
inline constexpr std::string_view kSwiGluSoftcapName = "llmp.glu.softcap";
inline constexpr std::string_view kGluRelu2Name = "llmp.glu.relu2";
inline constexpr std::string_view kBlockMixName = "llmp.block.mix";
inline constexpr std::string_view kWriteSlotsName = "llmp.write.slots";
inline constexpr std::string_view kDualRmsNormConcatName = "llmp.dual_rms_norm_concat";
inline constexpr std::string_view kTanhGateMixName = "llmp.tanh_gate_mix";
inline constexpr std::string_view kDualGateProjTanhMixName = "llmp.dual_gate_proj_tanh_mix";
inline constexpr std::string_view kL2ClipName = "llmp.l2_clip";
inline constexpr std::string_view kLlama4QueryScaleName = "llmp.log_bucket_query_scale";
inline constexpr std::string_view kRelu2Name = "llmp.relu2";
inline constexpr std::string_view kClampedRelu2Name = "llmp.clamped_relu2";
inline constexpr std::string_view kWideReadNormName = "llmp.wide.read_norm";
inline constexpr std::string_view kWideWriteName = "llmp.wide.write";
inline constexpr std::string_view kShortConvName = "llmp.short_conv";
inline constexpr std::string_view kGatedShortConvName = "llmp.gated_short_conv";
inline constexpr std::string_view kDynamicConvName = "llmp.dynamic_conv";
inline constexpr std::string_view kBiasedAttnName = "llmp.attn.biased";
inline constexpr std::string_view kOwnerBiasedAttnName = "llmp.attn.biased.grouped";
inline constexpr std::string_view kStatelessAttnName = "llmp.attn.stateless";
inline constexpr const char* kRoundedIndexScoreName = "llmp.rounded_index_score";
inline constexpr std::string_view kDsv4LidTopKName = "llmp.mqa.lid_topk";
inline constexpr std::string_view kDsv4SparseMaskName = "llmp.mqa.sparse_mask";
inline constexpr std::string_view kDsaKvStoreFp8DsName = "llmp.dsa.kv_store_fp8_ds";
inline constexpr std::string_view kDsaIndexerStoreFp8Name = "llmp.dsa.indexer_store_fp8";
inline constexpr std::string_view kDsaIndexerSelectFp8Name = "llmp.dsa.indexer_select_fp8";
inline constexpr std::string_view kDsaSparseMqaFp8DsName = "llmp.dsa.sparse_mqa_fp8_ds";
inline constexpr std::string_view kGdpRecurrenceF32Name = "llmp.gdp.recurrence_f32";
// A speculative verify's row-invariant products (D-092; ops_ext.h).
inline constexpr std::string_view kMulMatVecQRows = "llmp.mul_mat.mmvq_rows";
inline constexpr std::string_view kMulMatIdVecQRows = "llmp.mul_mat_id.mmvq_rows";
inline constexpr std::string_view kMulMatVecFRows = "llmp.mul_mat.mmvf_rows";
inline constexpr std::string_view kMulMatBf16Vec = "llmp.mul_mat.bf16_vec";
inline constexpr std::string_view kMulMatAddBf16Vec = "llmp.mul_mat_add.bf16_vec";
inline constexpr std::string_view kMulMatBf16Siblings = "llmp.mul_mat.bf16_siblings";
// The most columns (tokens) a row-invariant product takes (ops_ext.h
// kRowsMaxColumns).
inline constexpr std::int64_t kRowInvariantColumns = 32;

// Upstream's no-op nodes (ggml_cuda_is_view_or_noop).
bool LaunchesNothing(const ggml_tensor* node);

// Points every view among `nodes` into its source's memory (the source's
// address plus the view's offset), once the sources are bound.
void BindViews(std::span<ggml_tensor* const> nodes);

}  // namespace llmp::kernels::ggml

#endif  // LLMP_KERNELS_GGML_PLAN_STEP_H_
