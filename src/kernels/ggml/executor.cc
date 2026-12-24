// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "kernels/ggml/executor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "execution/registry.h"
#include "ggml.h"
#include "kernels/ggml/attention_f32.h"
#include "kernels/ggml/conv2d_tiled.h"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/fattn_owner.h"
#include "kernels/ggml/fattn_owner_common.h"
#include "kernels/ggml/implementations.h"
#include "kernels/ggml/kv_fp8.h"
#include "kernels/ggml/kv_quant.h"
#include "kernels/ggml/l2_prefetch.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/ops.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/outa.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/sinkhorn_corridor.h"
#include "kernels/ggml/tensors.h"

namespace llmp::kernels::ggml {
namespace {
std::atomic<FirstAttentionObserver*> first_attention_observer{nullptr};
}  // namespace
bool SetFirstAttentionObserver(FirstAttentionObserver* expected,
                               FirstAttentionObserver* replacement) {
  return first_attention_observer.compare_exchange_strong(expected, replacement);
}
namespace {

// A refused step's last node and its first operand, by name and shape, so
// a refusal at a shape no test planned names what it refused.
std::string Describe(std::span<ggml_tensor* const> nodes) {
  if (nodes.empty() || nodes.back() == nullptr) {
    return {};
  }
  const auto shape = [](const ggml_tensor* t) {
    return std::format("'{}' {} [{}, {}, {}, {}] nb [{}, {}, {}, {}]", ggml_get_name(t),
                       ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3], t->nb[0],
                       t->nb[1], t->nb[2], t->nb[3]);
  };
  const ggml_tensor* node = nodes.back();
  std::string out = " (node " + shape(node);
  if (node->src[0] != nullptr) {
    out += ", from " + shape(node->src[0]);
  }
  return out + ")";
}

std::unexpected<KernelFailure> Rejected(std::string detail) {
  return std::unexpected(
      KernelFailure{.error = KernelError::kRejected, .detail = std::move(detail)});
}

}  // namespace

DeviceChoices DeviceChoicesOf(const LaunchContext& launch) {
  return {
      .mul_mat = [&launch](const ggml_tensor* node) { return SelectMulMat(launch, node); },
      .flash_attn_vec256 =
          [&launch](const ggml_tensor* node) { return FlashAttnVec256Selected(launch, node); },
      .flash_attn_fa2 =
          [&launch](const ggml_tensor* node) { return FlashAttnFa2Selected(launch, node); },
      .flash_attn_fa2_decision =
          [&launch](std::int64_t head_dim, std::int64_t q_rows, std::int64_t cells,
                    std::int64_t heads) {
            return FlashAttnFa2DecisionSelected(launch, head_dim, q_rows, cells, heads);
          },
      .vector_fusible =
          [&launch](const ggml_tensor* node) { return MulMatVecFusible(launch, node); },
      .quant = [&launch](const ggml_tensor* node) { return SelectMulMatQ(launch, node); },
      .mmvq_row_footprint_ok =
          [&launch](const ggml_tensor* node) {
            return CheckMmvqRowFootprint(node, MmvqRowsPerBlock(launch, node)).has_value();
          },
      .dense_mmvq_shape =
          [&launch](ggml_type type, std::int64_t columns) {
            return DenseMmvqShapeSelected(launch, type, columns);
          },
      .q2_d2r_fits = [&launch](const ggml_tensor* node) { return MulMatIdQ2D2rFits(launch, node); },
      .ds4_hca_fits =
          [&launch](const ggml_tensor* node) { return Dsv4HcaTokentileFits(launch, node); },
      .pair_glu_fits =
          [&launch](const ggml_tensor* up, const ggml_tensor* gate) {
            return MulMatIdQPairGluSupported(launch, up, gate);
          },
      .compact_relu2_q8_fits =
          [&launch](const ggml_tensor* up) { return MulMatIdQCompactRelu2Q8Supported(launch, up); },
      .q2k_prequant_d2s6_fits =
          [&launch](const ggml_tensor* down) { return MulMatQ2kPrequantD2s6Fits(launch, down); },
      .quant_glu_fusible =
          [&launch](const ggml_tensor* gate, const ggml_tensor* up, const ggml_tensor* glu) {
            return MulMatVecQGluFusible(launch, gate, up, glu);
          }};
}

std::expected<std::uint64_t, KernelFailure> PlanScratch(const LaunchContext& launch,
                                                        const GraphPlan& plan) {
  return PlanScratchOn(launch, plan, false);
}

std::expected<std::uint64_t, KernelFailure> PlanLaneScratch(
    const LaunchContext& launch, const GraphPlan& plan, std::span<const SelectedNode> selected) {
  auto base = PlanScratchOn(launch, plan, true);
  if (!base) return base;
  std::uint64_t most = *base;
  if (!selected.empty()) {
    for (const PlanStep& step : plan.steps) {
      if (step.lane == 0 || step.nodes.size() != 1) continue;
      const auto external = std::ranges::find(selected, step.nodes[0], &SelectedNode::tensor);
      if (external != selected.end()) {
        most = std::max(most, external->call->scratch_bytes());
      }
    }
  }
  return most;
}

namespace {

using Planned = std::expected<std::uint64_t, KernelFailure>;
using ScratchPlanner = Planned (*)(const LaunchContext&, const PlanStep&);
struct ScratchEntry {
  std::string_view implementation;
  ScratchPlanner plan;
};

// The pool a step draws from its first node, as a planner of that node.
template <auto kPlan>
Planned First(const LaunchContext& launch, const PlanStep& step) {
  return kPlan(launch, step.nodes.front());
}
template <auto kPlan>
Planned FirstNoLaunch(const LaunchContext& /*launch*/, const PlanStep& step) {
  return kPlan(step.nodes.front());
}
// An attention planner's scratch.
template <auto kPlan>
Planned Attention(const LaunchContext& launch, const PlanStep& step) {
  auto attention = kPlan(launch, step.nodes.front());
  if (!attention) return std::unexpected(attention.error());
  return attention->scratch;
}

// Every implementation that draws scratch from the launch pool, with its
// planner; the others draw none. One row an implementation (a new kernel
// that draws scratch adds its row here; ScratchPlannedImplementations, and
// the test that each row names a declared implementation).
const std::array kScratchPlanners = std::to_array<ScratchEntry>({
    {kConv2dTiledF32, &First<&PlanConv2dTiledF32>},
    {kConv1x1Name, &First<&PlanConv1x1>},
    {kSinkhornPreCorridorName, &First<&PlanSinkhornCorridor>},
    {kSinkhornPostPreCorridorName, &First<&PlanSinkhornCorridor>},
    {kGroupNormName, &First<&PlanGroupNorm>},
    {kMulMatCublas,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto cublas = PlanMulMatCublas(launch, step.nodes.front());
       if (!cublas) return std::unexpected(cublas.error());
       return cublas->scratch;
     }},
    {kMulMatCublasBiasName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       if (LlmpOpOf(step.nodes.front()) == LlmpOp::kGemmBf16) return std::uint64_t{0};
       auto cublas = PlanMulMatCublas(launch, step.nodes.front());
       if (!cublas) return std::unexpected(cublas.error());
       return cublas->scratch;
     }},
    {kMulMatTransposedWName,
     [](const LaunchContext&, const PlanStep& step) -> Planned {
       if (step.nodes.size() != 2 || step.nodes[0] == nullptr || step.nodes[1] == nullptr ||
           step.nodes[0]->src[0] == nullptr || step.nodes[1]->src[1] == nullptr) {
         return std::unexpected(
             KernelFailure{.error = KernelError::kRejected,
                           .detail = "llmp.mul_mat_transposed_w requires cont and mul_mat nodes"});
       }
       const ggml_tensor* w = step.nodes[0]->src[0];
       const ggml_tensor* x = step.nodes[1]->src[1];
       if ((w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) && x->type == GGML_TYPE_F32) {
         const std::uint64_t bytes = static_cast<std::uint64_t>(ggml_nelements(x)) * 2ULL;
         return ((bytes + 255ULL) / 256ULL) * 256ULL;
       }
       return std::uint64_t{0};
     }},
    {kQkvCublasF16Name,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto cublas = PlanMulMatCublas(launch, step.nodes.front());
       if (!cublas) return std::unexpected(cublas.error());
       if (step.nodes.size() == 7 || step.nodes.size() == 11) {
         const ggml_tensor* q_mm = step.nodes[0];
         const ggml_tensor* v_mm = step.nodes[3];
         const std::uint64_t x_bytes =
             (((static_cast<std::uint64_t>(ggml_nelements(q_mm->src[1])) * 2ULL) + 255ULL) /
              256ULL) *
             256ULL;
         const std::uint64_t vb_bytes =
             (((static_cast<std::uint64_t>(v_mm->src[0]->ne[1]) * 2ULL) + 255ULL) / 256ULL) *
             256ULL;
         return std::max(cublas->scratch, x_bytes + vb_bytes);
       }
       return cublas->scratch;
     }},
    {kBiasGeluMulMatBiasName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       std::uint64_t c_scratch = 0;
       if (LlmpOpOf(step.nodes[2]) != LlmpOp::kGemmBf16) {
         auto cublas = PlanMulMatCublas(launch, step.nodes[2]);
         if (!cublas) return std::unexpected(cublas.error());
         c_scratch = cublas->scratch;
       }
       const std::uint64_t x_bytes =
           static_cast<std::uint64_t>(ggml_nelements(step.nodes[0]->src[0])) * 2ULL;
       return std::max<std::uint64_t>(c_scratch, ((x_bytes + 255ULL) / 256ULL) * 256ULL);
     }},
    {kMlpGeluF16Name,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       std::uint64_t c_scratch = 0;
       if (LlmpOpOf(step.nodes[0]) != LlmpOp::kGemmBf16) {
         auto c1 = PlanMulMatCublas(launch, step.nodes[0]);
         if (!c1) return std::unexpected(c1.error());
         c_scratch = std::max(c_scratch, c1->scratch);
       }
       if (LlmpOpOf(step.nodes[3]) != LlmpOp::kGemmBf16) {
         auto c2 = PlanMulMatCublas(launch, step.nodes[3]);
         if (!c2) return std::unexpected(c2.error());
         c_scratch = std::max(c_scratch, c2->scratch);
       }
       const std::uint64_t x_b =
           step.nodes[0]->src[1]->type == GGML_TYPE_BF16
               ? 0ULL
               : (((static_cast<std::uint64_t>(ggml_nelements(step.nodes[0]->src[1])) * 2ULL) +
                   255ULL) /
                  256ULL) *
                     256ULL;
       const std::uint64_t b1_b =
           (((static_cast<std::uint64_t>(ggml_nelements(step.nodes[1]->src[1])) * 2ULL) +
             255ULL) /
            256ULL) *
           256ULL;
       const std::uint64_t h_b =
           (((static_cast<std::uint64_t>(ggml_nelements(step.nodes[0])) * 2ULL) + 255ULL) /
            256ULL) *
           256ULL;
       return std::max<std::uint64_t>(x_b + b1_b + h_b, c_scratch);
     }},
    {kMulMatCublasQ,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto cublas = PlanMulMatCublasQ(launch, step.nodes.front());
       if (!cublas) return std::unexpected(cublas.error());
       return cublas->scratch;
     }},
    {kMmvqPreparedName, &First<&PlanMmvqPrepared>},
    {kMmvqMoeName, &First<&PlanMmvqMoe>},
    {kMulMatVecQ, &First<&PlanMulMatVecQ>},
    {kMulMatIdVecQ, &First<&PlanMulMatVecQ>},
    {kMulMatIdGluQFused, &First<&PlanMmvqMoe>},
    {kMulMatIdAddQFused, &First<&PlanMmvqMoe>},
    {kMulMatGluQFused,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatVecQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGeGluQFused,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatVecQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGluMmqFused,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGeGluMmqFused,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatAddMmq,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQAdd(launch, step.nodes[0], step.nodes[1]);
     }},
    {kGluMulMatMmq,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanGluMulMatQ(launch, step.nodes[0], step.nodes[1]);
     }},
    {kGluMulMatAddMmq,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanGluMulMatQ(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGluMmqFusedQ8D4,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGluMmqFusedQ8Ds4,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatGluMmqFusedQ8D2s6,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQGlu(launch, step.nodes[0], step.nodes[1], step.nodes[2]);
     }},
    {kMulMatQPrequant,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQPrequant(launch, step.nodes[0]);
     }},
    {kMulMatAddMmqPrequant,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQPrequant(launch, step.nodes[0], step.nodes[1]);
     }},
    {kMulMatVecQRows, &First<&PlanMulMatVecQRows>},
    {kMulMatIdVecQRows, &First<&PlanMulMatVecQRows>},
    {kMulMatQ, &First<&PlanMulMatQ>},
    {kMulMatIdQ, &First<&PlanMulMatQ>},
    {kMulMatIdQPair,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], false);
     }},
    {kMulMatIdQPairCompact,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], true);
     }},
    {kMulMatIdQPairGlu,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], true);
     }},
    {kMulMatIdQPairGluQ8,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], true);
     }},
    {kMulMatIdQPairGluQ8D4,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], true);
     }},
    {kMulMatIdQPairGluQ8Ds4,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatIdQPair(launch, step.nodes[0], step.nodes[1], true);
     }},
    {kMulMatIdQCompactRelu2Q8, &First<&PlanMulMatIdQCompactRelu2Q8>},
    {kMulMatIdQCompact, &First<&PlanMulMatIdQCompact>},
    {kMulMatIdQCompactPrequant, &First<&PlanMulMatIdQCompact>},
    {kMulMatIdQ2D2r, &First<&PlanMulMatIdQ2D2r>},
    {kTopKName, &First<&PlanTopK>},
    {kVisibleTopKName, &First<&PlanVisibleTopK>},
    {kDsaIndexerSelectFp8Name, &First<&PlanDsaIndexerSelectFp8>},
    {kStableTopKName, &First<&PlanStableTopK>},
    {kDsv4LidTopKName, &First<&PlanDsv4LidTopK>},
    {kMoeGemmName, &First<&PlanMoeGemm>},
    {kMoeGemvName, &First<&PlanMoeGemv>},
    {kMxfp8MoeGemvName, &First<&PlanMxfp8MoeGemv>},
    {kMxfp8MoeGemmName, &First<&PlanMxfp8MoeGemm>},
    {kMxfp8GemmName, &First<&PlanMxfp8Gemm>},
    {kMxfp8GemmAddName, &First<&PlanMxfp8GemmAdd>},
    {kNvfp4GemmName, &First<&PlanNvfp4Gemm>},
    {kQsaTopKName, &FirstNoLaunch<&PlanQsaTopK>},
    {kQsaAttnName, &FirstNoLaunch<&PlanQsaAttn>},
    {kGemmBf16Name, &First<&PlanGemmBf16>},
    {kGemvBf16InvariantName, &First<&PlanGemmBf16>},
    {kGemmBf16LtName, &First<&PlanGemmBf16>},
    {kGemvBf16HcLoName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       if (step.nodes.size() != 2) {
         return Rejected("a GemvBf16/hc_lo pair without its two nodes");
       }
       return PlanGemvBf16HcLo(launch, step.nodes[0], step.nodes[1]);
     }},
    {kGemmBf16QuantName, &FirstNoLaunch<&PlanGemmBf16Quant>},
    {kGemmBf16QuantHcFoldName, &FirstNoLaunch<&PlanGemmBf16QuantHcFold>},
    {kHcCorridorTiledName,
     [](const LaunchContext&, const PlanStep& step) -> Planned {
       std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
       return PlanHcCorridorTiled(cnodes, false, false);
     }},
    {kHcCorridorTiledBf16OutName,
     [](const LaunchContext&, const PlanStep& step) -> Planned {
       std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
       return PlanHcCorridorTiled(cnodes, false, true);
     }},
    {kHcCorridorTiledBf16Name,
     [](const LaunchContext&, const PlanStep& step) -> Planned {
       std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
       return PlanHcCorridorTiled(cnodes, true, true);
     }},
    {kHcCorridorTiledBf16InName,
     [](const LaunchContext&, const PlanStep& step) -> Planned {
       std::vector<const ggml_tensor*> cnodes(step.nodes.begin(), step.nodes.end());
       return PlanHcCorridorTiled(cnodes, true, false);
     }},
    {kDsv4HcaTokentileName, &First<&PlanDsv4HcaTokentile>},
    {kMulMatQPairDense,
     [](const LaunchContext& launch, const PlanStep& step) {
       return PlanMulMatQPairDense(launch, step.nodes[0], step.nodes[1]);
     }},
    {kDsv4OutAName, &First<&PlanDsv4OutA>},
    {kDsv4OutAFastPackName, &First<&PlanDsv4OutA>},
    {kFlashAttnOwnersMlaName, &Attention<&PlanFlashAttnOwnersMla>},
    {kFlashAttnOwnersCommonName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto in = FlashAttnOwnersCommonFromNode(step.nodes.front());
       if (!in) return std::unexpected(in.error());
       auto attention = PlanFlashAttnOwnersCommon(launch, *in);
       if (!attention) return std::unexpected(attention.error());
       return attention->scratch;
     }},
    {kFlashAttnOwnersName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto in = FlashAttnOwnersFromNode(step.nodes.front());
       if (!in) return std::unexpected(in.error());
       auto attention = PlanFlashAttnOwners(launch, *in);
       if (!attention) return std::unexpected(attention.error());
       return attention->original.scratch;
     }},
    {"ggml.flash_attn_ext.vec", &Attention<&PlanFlashAttnVec>},
    {"ggml.flash_attn_ext.vec_common", &Attention<&PlanFlashAttnVecCommon>},
    {"ggml.flash_attn_ext.mma_common", &Attention<&PlanFlashAttnMmaCommon>},
    {"ggml.flash_attn_ext.mma_mla", &Attention<&PlanFlashAttnMmaMla>},
    {kFlashAttnVec256Name, &Attention<&PlanFlashAttnVec256>},
    {kFlashAttnVecQ8Name, &Attention<&PlanFlashAttnVecQuant>},
    {kFlashAttnVecQ4Name, &Attention<&PlanFlashAttnVecQuant>},
    {kFlashAttnVecQ4_1Name, &Attention<&PlanFlashAttnVecQuant>},
    {kFlashAttnVecNvfp4Name, &Attention<&PlanFlashAttnVecQuant>},
    {kFlashAttnVecFp8Name, &Attention<&PlanFlashAttnVecFp8>},
    {kFlashAttnMlaFp8Name, &Attention<&PlanFlashAttnMlaFp8>},
    {kAttentionF32, &First<&PlanAttentionF32>},
    {kAttentionF32D64, &First<&PlanAttentionF32D64>},
    {kAttentionF16KvD64, &First<&PlanAttentionF16KvD64>},
    {kFlashAttnMmaGqa2Name, &Attention<&PlanFlashAttnMmaGqa2>},
    {kFlashAttnFa2Name, &First<&PlanFlashAttnFa2>},
    {kFlashAttnFa2OutName, &First<&PlanFlashAttnFa2>},
    {kFlashAttnFa2F16QName, &First<&PlanFlashAttnFa2>},
    {kFlashAttnFa2F16QOutName, &First<&PlanFlashAttnFa2>},
    {kBiasedAttnName, &First<&PlanBiasedAttn>},
    {kOwnerBiasedAttnName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       return PlanOwnerBiasedAttn(launch, step.nodes);
     }},
    {kFlashAttnMmaName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto attention = PlanFlashAttnMma(launch, step.nodes.front(), false);
       if (!attention) return std::unexpected(attention.error());
       return attention->scratch;
     }},
    {kFlashAttnMmaWideName,
     [](const LaunchContext& launch, const PlanStep& step) -> Planned {
       auto attention = PlanFlashAttnMma(launch, step.nodes.front(), true);
       if (!attention) return std::unexpected(attention.error());
       return attention->scratch;
     }},
});

ScratchPlanner ScratchPlannerOf(std::string_view implementation) {
  static const auto sorted = [] {
    std::array<ScratchEntry, kScratchPlanners.size()> out = kScratchPlanners;
    std::ranges::sort(out, {}, &ScratchEntry::implementation);
    return out;
  }();
  const auto* const at =
      std::ranges::lower_bound(sorted, implementation, {}, &ScratchEntry::implementation);
  return at != sorted.end() && at->implementation == implementation ? at->plan : nullptr;
}

}  // namespace

std::vector<std::string_view> ScratchPlannedImplementations() {
  std::vector<std::string_view> out;
  out.reserve(kScratchPlanners.size());
  for (const ScratchEntry& e : kScratchPlanners) out.push_back(e.implementation);
  return out;
}

std::expected<std::uint64_t, KernelFailure> PlanScratchOn(const LaunchContext& launch,
                                                          const GraphPlan& plan, bool lanes) {
  std::uint64_t most = 0;
  for (const PlanStep& step : plan.steps) {
    if ((step.lane != 0) != lanes) {
      continue;
    }
    const ScratchPlanner planner = ScratchPlannerOf(step.implementation);
    if (planner == nullptr) continue;
    const Planned planned = planner(launch, step);
    if (!planned) {
      return std::unexpected(planned.error());
    }
    most = std::max(most, *planned);
  }
  return most;
}

namespace {

// LLMP_DIAGNOSTIC_STEP_SCOPED (runtime/commands.cc checks it at start): `off`
// plans no step-scoped buffer, `on` (the default) plans them.
bool StepScopedEnabled() {
  static bool enabled = true;
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): once, before this process's first plan
    const char* text = std::getenv("LLMP_DIAGNOSTIC_STEP_SCOPED");
    if (text == nullptr) return;
    const std::string_view value(text);
    if (value == "off") {
      enabled = false;
    } else if (value != "on") {
      // A mistyped A/B arm must not silently run the default.
      std::println(stderr, "LLMP_DIAGNOSTIC_STEP_SCOPED='{}' is off or on", text);
      std::abort();
    }
  });
  return enabled;
}

using ScopedKeyOf = std::optional<ScopedKey> (*)(const LaunchContext&, const ggml_tensor*);
// The implementations that derive a step-scoped buffer, and their keys.
ScopedKeyOf ScopedKeyFor(std::string_view implementation) {
  if (implementation == kFlashAttnFa2Name || implementation == kFlashAttnFa2OutName ||
      implementation == kFlashAttnFa2F16QName || implementation == kFlashAttnFa2F16QOutName)
    return &FlashAttnFa2Scoped;
  if (implementation == kBiasedAttnName) return &BiasedAttnScoped;
  if (implementation == kFlashAttnOwnersName) return &FlashAttnOwnersScoped;
  if (implementation == kFlashAttnOwnersCommonName) return &FlashAttnOwnersCommonScoped;
  if (implementation == kFlashAttnVec256Name) return &FlashAttnSingleD256Gqa2SplitKScoped;
  if (implementation == kFlashAttnMmaGqa2Name) return &FlashAttnSingleOwnerCommonVerifyScoped;
  if (implementation == kFlashAttnMmaName) {
    return [](const LaunchContext& launch, const ggml_tensor* node) -> std::optional<ScopedKey> {
      if (auto key = FlashAttnSingleD512Gqa8SplitKScoped(launch, node)) return key;
      if (auto key = FlashAttnSingleMqaSplitKScoped(launch, node)) return key;
      return FlashAttnSingleOwnerCommonVerifyScoped(launch, node);
    };
  }
  if (implementation == kFlashAttnMmaWideName) return &FlashAttnSingleMqaSplitKScoped;
  return nullptr;
}

const ggml_tensor* StorageOf(const ggml_tensor* t) {
  return t->view_src != nullptr ? t->view_src : t;
}

// A node that names storage without writing it.
bool Names(const ggml_tensor* t) {
  switch (t->op) {
    case GGML_OP_NONE:
    case GGML_OP_VIEW:
    case GGML_OP_RESHAPE:
    case GGML_OP_PERMUTE:
    case GGML_OP_TRANSPOSE:
      return true;
    default:
      return false;
  }
}

constexpr std::uint64_t kScopedAlign = 256;  // the pool's block boundary (launch.h)

std::uint64_t AlignScoped(std::uint64_t bytes) {
  return (bytes + kScopedAlign - 1) / kScopedAlign * kScopedAlign;
}

}  // namespace

std::uint64_t StepScopedBase(std::uint64_t scratch) { return AlignScoped(scratch); }

std::expected<StepScoped, KernelFailure> PlanStepScoped(const LaunchContext& launch,
                                                        const GraphPlan& plan,
                                                        std::span<const std::size_t> skipped,
                                                        std::span<const std::size_t> cuts) {
  StepScoped out;
  if (!StepScopedEnabled()) return out;
  struct Open {
    ScopedKey key;
    std::size_t part = 0;
    std::vector<std::uint32_t> steps;
    bool closed = false;
  };
  std::vector<Open> open;
  std::size_t part = 0;
  std::size_t skip = 0;
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    while (part < cuts.size() && cuts[part] <= i) ++part;
    const PlanStep& step = plan.steps[i];
    // A write of a buffer's input ends that buffer: a later step keyed on
    // the same input derives a new one.
    for (const ggml_tensor* node : step.nodes) {
      if (node == nullptr || Names(node)) continue;
      const ggml_tensor* storage = StorageOf(node);
      for (Open& o : open)
        if (!o.closed && o.key.source == storage) o.closed = true;
    }
    while (skip < skipped.size() && skipped[skip] < i) ++skip;
    if (skip < skipped.size() && skipped[skip] == i) continue;
    const bool in_region = std::ranges::any_of(
        plan.regions, [i](const GraphPlan::Region& r) { return i >= r.first && i <= r.last; });
    if (in_region || step.lane != 0 || step.nodes.size() != 1) continue;
    const ScopedKeyOf key_of = ScopedKeyFor(step.implementation);
    if (key_of == nullptr) continue;
    const std::optional<ScopedKey> key = key_of(launch, step.nodes[0]);
    if (!key || key->source == nullptr || key->bytes == 0) continue;
    const auto same = std::ranges::find_if(
        open, [&](const Open& o) { return !o.closed && o.part == part && o.key == *key; });
    if (same != open.end()) {
      same->steps.push_back(static_cast<std::uint32_t>(i));
    } else {
      open.push_back(
          {.key = *key, .part = part, .steps = {static_cast<std::uint32_t>(i)}, .closed = false});
    }
  }
  for (const Open& o : open) {
    if (o.steps.size() < 2) continue;
    const std::uint64_t offset = out.bytes;
    out.bytes += AlignScoped(o.key.bytes);
    ++out.buffers;
    for (std::size_t k = 0; k < o.steps.size(); ++k)
      out.entries.push_back(
          {.step = o.steps[k], .offset = offset, .bytes = o.key.bytes, .ready = k != 0});
  }
  std::ranges::sort(out.entries, {}, &StepScoped::Entry::step);
  return out;
}

std::expected<void, KernelFailure> BoundGraph::Scope(const StepScoped& scoped, std::uint64_t base,
                                                     std::uint64_t floor) {
  for (const StepScoped::Entry& e : scoped.entries) {
    if (e.step >= steps_.size() || steps_[e.step].lane != 0 || e.bytes == 0 ||
        e.offset + e.bytes > scoped.bytes ||
        std::holds_alternative<std::unique_ptr<BoundSelectedCall>>(steps_[e.step].kernel))
      return Rejected(
          std::format("a step-scoped buffer names step {}, which cannot take it", e.step));
  }
  for (Step& step : steps_) step.scoped = {};
  scoped_floor_ = scoped.entries.empty() ? LaunchContext::kNoScopedFloor : floor;
  for (const StepScoped::Entry& e : scoped.entries)
    steps_[e.step].scoped = {.address = base + e.offset, .bytes = e.bytes, .ready = e.ready};
  return {};
}

std::size_t BoundGraph::scoped_steps() const {
  return static_cast<std::size_t>(
      std::ranges::count_if(steps_, [](const Step& s) { return s.scoped.bytes != 0; }));
}

std::expected<BoundGraph, KernelFailure> BoundGraph::Bind(
    const execution::Registry& registry, const GraphPlan& plan,
    std::span<const SelectedNode> selected, SelectedLaunch* native, SelectedWorkspace scratch,
    std::span<const SelectedWorkspace> lane_workspaces) {
  return BindImpl(registry, plan, selected, native, scratch, lane_workspaces, false);
}

std::expected<BoundGraph, KernelFailure> BoundGraph::BindImpl(
    const execution::Registry& registry, const GraphPlan& plan,
    std::span<const SelectedNode> selected, SelectedLaunch* native, SelectedWorkspace scratch,
    std::span<const SelectedWorkspace> lane_workspaces, bool routed) {
  const std::vector<execution::Choice> choices = plan.Choices();
  const auto built = execution::Plan::Build(registry, choices);
  if (!built) {
    return Rejected(std::format("the plan does not build: {} at step {}", built.error().detail,
                                built.error().operation));
  }
  auto bound = execution::Resolve(registry, *built);
  if (!bound) {
    return Rejected(std::format("the plan does not bind: {} at step {}", bound.error().detail,
                                bound.error().operation));
  }
  std::vector<Step> steps;
  steps.reserve(plan.steps.size());
  // A resolved registry is immutable for this call. Validate each distinct
  // declaration once; every occurrence still checks its fresh descriptors.
  // The two-word entries borrow wrappers already owned by steps, and fit the
  // runner's per-node binding allowance. Small plans reserve only their bound.
  using CachedWrapper = std::pair<const execution::Implementation*, std::size_t>;
  static_assert(sizeof(CachedWrapper) <= 16);
  std::vector<CachedWrapper> wrappers;
  // At most one entry a distinct implementation: the registry's.
  wrappers.reserve(std::min(plan.steps.size(), registry.size()));
  for (std::size_t i = 0; i < plan.steps.size(); ++i) {
    const PlanStep& planned = plan.steps[i];
    const execution::Implementation& implementation = bound->at(i);
    const auto external = planned.nodes.size() == 1
                              ? std::ranges::find(selected, planned.nodes[0], &SelectedNode::tensor)
                              : selected.end();
    if (external != selected.end()) {
      if (external->call->route() && !routed)
        return Rejected("routed selected calls require a segmented owned program");
      if (native == nullptr || native->owner() != external->call->owner() ||
          external->implementation != &implementation)
        return Rejected("a selected-source call has foreign binding");
      if (planned.lane != 0 && !external->call->lane_safe())
        return Rejected("a selected-source call is not lane-safe");
      SelectedWorkspace call_scratch = scratch;
      if (planned.lane != 0) {
        if (planned.lane <= lane_workspaces.size()) {
          call_scratch = lane_workspaces[planned.lane - 1];
        } else if (external->call->scratch_bytes() > 0) {
          return Rejected("a selected-source call is on a lane without workspace");
        } else {
          call_scratch = {};
        }
      }
      auto call = external->call->Bind(implementation, *native, call_scratch);
      if (!call) return std::unexpected(call.error());
      steps.push_back({.kernel = std::move(*call),
                       .nodes = planned.nodes,
                       .extra_writes = external->extra_outputs,
                       .lane = planned.lane,
                       .scoped = {}});
      continue;
    }
    const auto cached = std::ranges::find(wrappers, &implementation, &CachedWrapper::first);
    std::vector<const ggml_tensor*> view(planned.nodes.begin(), planned.nodes.end());
    if (planned.operation == llmp::ir::Fused(llmp::ir::FusedKind::kRmsNormMul)) {
      auto kernel = cached == wrappers.end()
                        ? RmsNormMulKernel::Bind(implementation)
                        : std::expected<RmsNormMulKernel, KernelFailure>(
                              std::get<RmsNormMulKernel>(steps[cached->second].kernel));
      if (!kernel) {
        return std::unexpected(kernel.error());
      }
      if (planned.nodes.size() != 2) {
        return Rejected(std::format("step {}: RMSNorm-mul takes two nodes", i));
      }
      if (auto checked = kernel->Check(planned.nodes[0], planned.nodes[1]); !checked) {
        return Rejected(std::format("step {} ({}): {}{}", i, kernel->name(), checked.error().detail,
                                    Describe(planned.nodes)));
      }
      steps.push_back({.kernel = *kernel,
                       .nodes = planned.nodes,
                       .extra_writes = {},
                       .lane = planned.lane,
                       .scoped = {}});
      if (cached == wrappers.end()) wrappers.emplace_back(&implementation, steps.size() - 1);
      continue;
    }
    auto kernel =
        cached == wrappers.end()
            ? Kernel::Bind(implementation)
            : std::expected<Kernel, KernelFailure>(std::get<Kernel>(steps[cached->second].kernel));
    if (!kernel) {
      return std::unexpected(kernel.error());
    }
    if (auto checked = kernel->Check(view); !checked) {
      return Rejected(std::format("step {} ({}): {}{}", i, kernel->name(), checked.error().detail,
                                  Describe(planned.nodes)));
    }
    if (planned.lane != 0 && UsesCublas(kernel->name())) {
      // Its handle and workspace are the context stream's (graph_plan.h
      // AssignLanes): on a lane it would queue on the stream, out of order.
      return Rejected(std::format("step {} ({}) borrows cuBLAS but is on lane {}", i,
                                  kernel->name(), planned.lane));
    }
    steps.push_back({.kernel = *kernel,
                     .nodes = planned.nodes,
                     .extra_writes = {},
                     .lane = planned.lane,
                     .scoped = {}});
    if (cached == wrappers.end()) wrappers.emplace_back(&implementation, steps.size() - 1);
  }
  BoundGraph result(std::move(*bound), std::move(steps), plan.regions);
  result.routed_ = routed;
  result.single_row_ = plan.rows == 1;
  result.native_launch_ = native;

  return result;
}

std::expected<void, KernelFailure> BoundGraph::RebindSteps(
    const GraphPlan& plan, std::span<const SelectedNode> selected, SelectedLaunch* native,
    SelectedWorkspace scratch, std::span<const SelectedWorkspace> lane_workspaces,
    std::span<const ggml_tensor* const> changed) {
  if (steps_.size() != plan.steps.size()) {
    return Rejected("rebind step count differs from bound graph");
  }
  if (changed.empty()) return {};
  const auto touched = [&](const ggml_tensor* t) {
    return t != nullptr && std::ranges::binary_search(changed, t);
  };
  for (std::size_t i = 0; i < steps_.size(); ++i) {
    Step& step = steps_[i];
    bool dirty = false;
    for (const ggml_tensor* n : step.nodes) {
      if (touched(n)) {
        dirty = true;
        break;
      }
      for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (touched(n->src[s])) {
          dirty = true;
          break;
        }
      }
      if (dirty) break;
    }
    if (!dirty) {
      for (const ggml_tensor* ew : step.extra_writes) {
        if (touched(ew)) {
          dirty = true;
          break;
        }
      }
    }
    if (!dirty) continue;
    if (std::holds_alternative<std::unique_ptr<BoundSelectedCall>>(step.kernel)) {
      const PlanStep& planned = plan.steps[i];
      const auto external =
          planned.nodes.size() == 1
              ? std::ranges::find(selected, planned.nodes[0], &SelectedNode::tensor)
              : selected.end();
      if (external == selected.end() || native == nullptr ||
          native->owner() != external->call->owner()) {
        return Rejected("rebound selected-source call lost its binding");
      }
      SelectedWorkspace call_scratch = scratch;
      if (planned.lane != 0) {
        if (planned.lane <= lane_workspaces.size()) {
          call_scratch = lane_workspaces[planned.lane - 1];
        } else if (external->call->scratch_bytes() > 0) {
          return Rejected("a selected-source call is on a lane without workspace");
        } else {
          call_scratch = {};
        }
      }
      auto call = external->call->Bind(bound_.at(i), *native, call_scratch);
      if (!call) return std::unexpected(call.error());
      step.kernel = std::move(*call);
      continue;
    }
    if (const auto* rms = std::get_if<RmsNormMulKernel>(&step.kernel)) {
      if (auto checked = rms->Check(step.nodes[0], step.nodes[1]); !checked) {
        return Rejected(std::format("step {} ({}): {}{}", i, rms->name(), checked.error().detail,
                                    Describe(step.nodes)));
      }
      continue;
    }
    const auto& kernel = std::get<Kernel>(step.kernel);
    std::vector<const ggml_tensor*> view(step.nodes.begin(), step.nodes.end());
    if (auto checked = kernel.Check(view); !checked) {
      return Rejected(std::format("step {} ({}): {}{}", i, kernel.name(), checked.error().detail,
                                  Describe(step.nodes)));
    }
  }
  return {};
}

std::expected<void, KernelFailure> BoundGraph::RunStep(LaunchContext& launch, std::size_t i) const {
  const Step& step = steps_[i];
  auto* observer = first_attention_observer.load();
  if (observer != nullptr && !observer->active()) observer = nullptr;
  const auto name = std::visit(
      [](const auto& k) -> std::string_view {
        using T = std::decay_t<decltype(k)>;
        if constexpr (std::is_same_v<T, std::unique_ptr<BoundSelectedCall>>) {
          return "selected";
        } else {
          return k.name();
        }
      },
      step.kernel);
  if (observer != nullptr)
    if (auto observed = observer->Observe(launch, step.nodes, name, false); !observed)
      return observed;
  std::expected<void, KernelFailure> ran;
  launch.SetScopedFloor(scoped_floor_);
  if (const auto* rms = std::get_if<RmsNormMulKernel>(&step.kernel)) {
    if (native_launch_ != nullptr) native_launch_->InvalidateScratchCache();
    ran = rms->Run(launch, step.nodes[0], step.nodes[1]);
  } else if (const auto* native = std::get_if<std::unique_ptr<BoundSelectedCall>>(&step.kernel)) {
    if (native_launch_ != nullptr && !(*native)->PreservesScratchCache()) {
      native_launch_->InvalidateScratchCache();
    }
    ran = (*native)->Run(launch.active_stream());
  } else if (step.scoped.bytes != 0) {
    if (native_launch_ != nullptr) native_launch_->InvalidateScratchCache();
    launch.SetScoped(step.scoped);
    ran = std::get<Kernel>(step.kernel).Run(launch, step.nodes);
    launch.SetScoped({});
  } else {
    if (native_launch_ != nullptr) native_launch_->InvalidateScratchCache();
    ran = std::get<Kernel>(step.kernel).Run(launch, step.nodes);
  }
  launch.SetScopedFloor(LaunchContext::kNoScopedFloor);
  if (!ran) {
    return std::unexpected(KernelFailure{
        .error = ran.error().error, .detail = std::format("step {}: {}", i, ran.error().detail)});
  }
  if (observer != nullptr)
    if (auto observed = observer->Observe(launch, step.nodes, name, true); !observed)
      return observed;
  return {};
}

namespace {
struct ScratchCacheBoundaryGuard {
  SelectedLaunch* launch;
  explicit ScratchCacheBoundaryGuard(SelectedLaunch* l) : launch(l) {
    if (launch != nullptr) launch->InvalidateScratchCache();
  }
  ~ScratchCacheBoundaryGuard() {
    if (launch != nullptr) launch->InvalidateScratchCache();
  }
};

// Capability-gated CUDA-graph L2 side-stream prefetch helpers for C1 decode.
// Only near-zero-DRAM-BW compute / 1-SM windows fork the 2-CTA prefetcher;
// heavy GEMV / MoE / selected-source steps never overlap with it.
bool IsRowInvariantStepName(std::string_view name) {
  return name == kMulMatVecFRows || name == kMulMatVecQRows || name == kMulMatIdVecQRows ||
         name == kGemvBf16InvariantName;
}

constexpr std::size_t kL2PrefetchMaxLookahead = 8;

bool IsLowBwPrefetchWindow(std::string_view name) {
  return name == kSinkhornPreCorridorName || name == kSinkhornPostPreCorridorName ||
         name == kDsv4HcMixName || name == kHcCorridorTiledName ||
         name == kHcCorridorTiledBf16OutName || name == kHcCorridorTiledBf16Name ||
         name == kHcCorridorTiledBf16InName || name == kMoeCombineHcName ||
         name == kMoeCombineHcBf16OutName || name == kMoeCombineHcBf16Name ||
         name == kMoeCombineHcBf16InName || name == kMoeCombineHcPrepName ||
         name == kMoeCombineHcPrepBf16OutName || name == kMoeCombineHcPrepBf16Name ||
         name == kMoeCombineHcPrepBf16InName || name == kFlashAttnOwnersMlaName ||
         name == kFlashAttnOwnersCommonName || name == kFlashAttnOwnersName ||
         name == kFlashAttnMlaFp8Name || name == kFlashAttnVecFp8Name ||
         name == kFlashAttnVecQ8Name || name == kFlashAttnVecQ4Name ||
         name == kFlashAttnVecQ4_1Name || name == kFlashAttnVecNvfp4Name ||
         name == kFlashAttnVec256Name || name == kFlashAttnMmaGqa2Name ||
         name == kFlashAttnMmaName || name == kFlashAttnMmaWideName || name == kFlashAttnFa2Name ||
         name == kFlashAttnFa2OutName || name == kFlashAttnFa2F16QName ||
         name == kFlashAttnFa2F16QOutName || name == "ggml.flash_attn_ext.vec" ||
         name == "ggml.flash_attn_ext.vec_common" || name == "ggml.flash_attn_ext.mma_common" ||
         name == "ggml.flash_attn_ext.mma_mla" || name == kDsv4RouteName || name == kMoeRouteName ||
         name == kMoeRouterName || name == kQsaTopKName || name == kQsaAttnName ||
         name == kQsaOwnersPoolStoreName || name == kIndexerSparseMaskName || name == kTopKName ||
         name == kVisibleTopKName || name == kStableTopKName || name == kGdnOwnersConvName ||
         name == kGdnOwnersStepNormGateName || name == kGdnStepNormGateName ||
         name == kSsmOwnersConvName || name == kSsmOwnersConvScanName || name == kKdaStepName ||
         name == kKdaOwnersStepName || name == kKdaOwnersStepFusedName ||
         name == kKdaChunkNormGateName || name == kKdaDecayChunkName ||
         name == kKdaDecayChunkNormGateName || name == kKdaConvDecayChunkName ||
         name == kKdaConvDecayChunkNormGateName;
}

bool IsSmallFloatWeightTensor(const ggml_tensor* w) {
  if (w == nullptr || w->data == nullptr) return false;
  if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) {
    return false;
  }
  return ggml_is_contiguous(w);
}

bool IsSmallQuantWeightTensor(const ggml_tensor* w) {
  if (w == nullptr || w->data == nullptr) return false;
  if (!ggml_is_quantized(w->type)) return false;
  return ggml_is_contiguous(w);
}

bool IsSmallDecodeOrVerifyBatch(const ggml_tensor* x) {
  return x != nullptr && x->ne[1] >= 1 && x->ne[1] <= kL2PrefetchMaxBatchRows && x->ne[2] == 1 &&
         x->ne[3] == 1;
}

bool ExtractUpcomingSmallDecodeWeights(std::string_view name, std::span<ggml_tensor* const> nodes,
                                       std::uint64_t max_weight_bytes,
                                       std::vector<L2PrefetchSpan>& out,
                                       std::vector<const ggml_tensor*>& storages) {
  out.clear();
  storages.clear();
  if (nodes.empty() || nodes[0] == nullptr || max_weight_bytes < kL2PrefetchMinWeightBytes) {
    return false;
  }

  std::uint64_t total_bytes = 0;
  const auto add_weight = [&](const ggml_tensor* w) -> bool {
    if (!IsSmallFloatWeightTensor(w)) return false;
    const std::size_t bytes = ggml_nbytes(w);
    if (bytes == 0 || total_bytes + bytes > max_weight_bytes) return false;
    total_bytes += bytes;
    out.push_back(L2PrefetchSpan{.data = w->data, .bytes = bytes});
    storages.push_back(StorageOf(w));
    return true;
  };
  const auto add_quant_weight = [&](const ggml_tensor* w) -> bool {
    if (!IsSmallQuantWeightTensor(w)) return false;
    const std::size_t bytes = ggml_nbytes(w);
    if (bytes == 0 || total_bytes + bytes > max_weight_bytes) return false;
    total_bytes += bytes;
    out.push_back(L2PrefetchSpan{.data = w->data, .bytes = bytes});
    storages.push_back(StorageOf(w));
    return true;
  };

  if (name == kMulMatBf16Vec || name == kMulMatAddBf16Vec || name == kMulMatVector ||
      name == kMulMatAddFused || name == kMulMatTensorCore || name == kGemmBf16Name ||
      name == kGemmBf16LtName || name == kGemvBf16HcLoName || name == kMulMatF16VecBiasName ||
      name == kMulMatVecFRows || name == kGemvBf16InvariantName) {
    const ggml_tensor* node = nodes[0];
    if (!IsSmallDecodeOrVerifyBatch(node->src[1]) || !add_weight(node->src[0])) return false;
  } else if (name == kMulMatGluFused || name == kMulMatGeGluFused) {
    if (nodes.size() < 2 || nodes[1] == nullptr) return false;
    if (!IsSmallDecodeOrVerifyBatch(nodes[0]->src[1])) return false;
    if (!add_weight(nodes[0]->src[0]) || !add_weight(nodes[1]->src[0])) return false;
  } else if (name == kMulMatBf16Siblings) {
    const ggml_tensor* node = nodes[0];
    const int count = static_cast<int>(LlmpOpInt(node, 0));
    if (count < 2 || count >= GGML_MAX_SRC) return false;
    if (!IsSmallDecodeOrVerifyBatch(node->src[count])) return false;
    for (int k = 0; k < count; ++k) {
      if (!add_weight(node->src[k])) return false;
    }
  } else if (name == kGdnGateProductsName) {
    const ggml_tensor* node = nodes[0];
    if (!IsSmallDecodeOrVerifyBatch(node->src[0])) return false;
    if (!add_weight(node->src[1]) || !add_weight(node->src[2])) return false;
  } else if (name == kSinkhornPreCorridorName) {
    const ggml_tensor* node = nodes[0];
    const ggml_tensor* x = node->src[0];
    if (x == nullptr || x->ne[2] != 1 || x->ne[3] != 1) return false;
    if (!add_weight(node->src[1])) return false;
  } else if (name == kSinkhornPostPreCorridorName) {
    const ggml_tensor* node = nodes[0];
    const ggml_tensor* y = node->src[0];
    if (!IsSmallDecodeOrVerifyBatch(y)) return false;
    if (!add_weight(node->src[4])) return false;
  } else if (name == kMulMatVecQ) {
    const ggml_tensor* node = nodes[0];
    if (!IsSmallDecodeOrVerifyBatch(node->src[1]) || !add_quant_weight(node->src[0])) return false;
  } else if (name == kMmvqPreparedName) {
    const ggml_tensor* node = nodes[0];
    if (!IsSmallDecodeOrVerifyBatch(node->src[2]) || !add_quant_weight(node->src[0])) return false;
  } else if (name == kVecQSiblingsName) {
    const std::int64_t tokens = LlmpOpInt(nodes[0], 0);
    if (tokens < 1 || tokens > kL2PrefetchMaxBatchRows) return false;
    for (const ggml_tensor* sib : nodes) {
      if (sib == nullptr || !add_quant_weight(sib->src[0])) return false;
    }
  } else if (name == kMulMatGluQFused || name == kMulMatGeGluQFused) {
    if (nodes.size() < 2 || nodes[1] == nullptr) return false;
    if (!IsSmallDecodeOrVerifyBatch(nodes[0]->src[1])) return false;
    if (!add_quant_weight(nodes[0]->src[0]) || !add_quant_weight(nodes[1]->src[0])) return false;
  } else {
    return false;
  }

  return total_bytes >= kL2PrefetchMinWeightBytes && total_bytes <= max_weight_bytes;
}

bool ExtractUpcomingSelectedWeights(const BoundSelectedCall& call, std::uint64_t max_weight_bytes,
                                    std::vector<L2PrefetchSpan>& out) {
  out.clear();
  if (max_weight_bytes < kL2PrefetchMinWeightBytes) {
    return false;
  }
  std::array<SelectedPrefetchSpan, 12> raw{};
  const std::size_t count = call.PrefetchSpans(kL2PrefetchMaxBatchRows, max_weight_bytes, raw);
  if (count == 0) {
    return false;
  }
  const std::size_t capped = std::min(count, raw.size());
  std::uint64_t total_bytes = 0;
  for (std::size_t k = 0; k < capped; ++k) {
    if (raw[k].data == nullptr || raw[k].bytes == 0) continue;
    if (total_bytes + raw[k].bytes > max_weight_bytes) break;
    total_bytes += raw[k].bytes;
    out.push_back(L2PrefetchSpan{.data = raw[k].data, .bytes = raw[k].bytes});
  }
  return total_bytes >= kL2PrefetchMinWeightBytes && !out.empty();
}

bool IsPrefetchLookaheadBarrier(std::string_view name) {
  return name == "selected" || IsLowBwPrefetchWindow(name) || IsRowInvariantStepName(name) ||
         name == kMulMatVecQ || name == kMmvqPreparedName || name == kVecQSiblingsName ||
         name == kMulMatGluQFused || name == kMulMatGeGluQFused || name == kMulMatIdVecQ ||
         name == kMulMatQ || name == kMulMatIdQ || name == kMulMatCublas ||
         name == kMulMatCublasQ || name == kMoeGemvName || name == kMoeGemmName ||
         name == kMxfp8MoeGemvName || name == kMxfp8MoeGemmName || name == kMxfp8MulMatVecName ||
         name == kMxfp8SiblingsName;
}

}  // namespace

std::expected<void, KernelFailure> BoundGraph::Run(LaunchContext& launch) const {
  if (routed_) return Rejected("routed graph cannot run through the whole-step entry");
  if (auto* observer = first_attention_observer.load(); observer && observer->active()) {
    if (launch.capturing() || !regions_.empty())
      return std::unexpected(KernelFailure{
          .error = KernelError::kUnknown,
          .detail = "first attention diagnostic requires an eager single-stream graph"});
  }
  if (!regions_.empty() && max_lane_ > 0 && launch.lanes() >= max_lane_) {
    return RunLanes(launch);
  }
  const ScratchCacheBoundaryGuard guard(native_launch_);
  const auto step_name = [this](std::size_t idx) -> std::string_view {
    return std::visit(
        [](const auto& k) -> std::string_view {
          using T = std::decay_t<decltype(k)>;
          if constexpr (std::is_same_v<T, std::unique_ptr<BoundSelectedCall>>) {
            return "selected";
          } else {
            return k.name();
          }
        },
        steps_[idx].kernel);
  };
  const bool allow_prefetch =
      launch.capturing() && single_row_ && L2PrefetchDeviceEligible(launch.device());
  const std::uint64_t max_prefetch_bytes =
      allow_prefetch ? L2PrefetchMaxWeightBytes(launch.device()) : 0U;
  std::vector<L2PrefetchSpan> prefetch_spans;
  std::vector<const ggml_tensor*> prefetch_storages;
  std::optional<std::size_t> prefetch_join_at;
  for (std::size_t i = 0; i < steps_.size(); ++i) {
    if (prefetch_join_at.has_value() && i >= *prefetch_join_at) {
      auto joined = JoinL2Prefetch(launch);
      prefetch_join_at.reset();
      if (!joined) return joined;
    }
    if (allow_prefetch && !prefetch_join_at.has_value() && IsLowBwPrefetchWindow(step_name(i))) {
      const std::size_t limit = std::min(steps_.size(), i + 1 + kL2PrefetchMaxLookahead);
      for (std::size_t j = i + 1; j < limit; ++j) {
        const std::string_view next_name = step_name(j);
        if (const auto* native = std::get_if<std::unique_ptr<BoundSelectedCall>>(&steps_[j].kernel);
            native != nullptr && *native != nullptr) {
          if (ExtractUpcomingSelectedWeights(**native, max_prefetch_bytes, prefetch_spans)) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (ExtractUpcomingSmallDecodeWeights(next_name, steps_[j].nodes, max_prefetch_bytes,
                                              prefetch_spans, prefetch_storages)) {
          bool clobbered = false;
          for (std::size_t k = i; k < j && !clobbered; ++k) {
            for (const ggml_tensor* n : steps_[k].nodes) {
              if (n != nullptr && !Names(n) &&
                  std::ranges::find(prefetch_storages, StorageOf(n)) != prefetch_storages.end()) {
                clobbered = true;
                break;
              }
            }
          }
          if (!clobbered) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (IsPrefetchLookaheadBarrier(next_name)) break;
      }
    }
    auto r = RunStep(launch, i);
    if (!r) {
      if (prefetch_join_at.has_value()) {
        auto joined = JoinL2Prefetch(launch);
        prefetch_join_at.reset();
        if (!joined && r.error().error != KernelError::kUnknown &&
            joined.error().error == KernelError::kUnknown) {
          return joined;
        }
      }
      return r;
    }
  }
  if (prefetch_join_at.has_value()) {
    auto joined = JoinL2Prefetch(launch);
    prefetch_join_at.reset();
    if (!joined) return joined;
  }
  return {};
}

std::expected<void, KernelFailure> BoundGraph::RunSkipping(
    LaunchContext& launch, std::span<const std::size_t> skip) const {
  if (routed_) return Rejected("routed graph cannot run through the whole-step entry");
  if (!regions_.empty() && max_lane_ > 0 && launch.lanes() >= max_lane_)
    return Rejected("a graph with lanes runs whole");
  const ScratchCacheBoundaryGuard guard(native_launch_);
  const auto step_name = [this](std::size_t idx) -> std::string_view {
    return std::visit(
        [](const auto& k) -> std::string_view {
          using T = std::decay_t<decltype(k)>;
          if constexpr (std::is_same_v<T, std::unique_ptr<BoundSelectedCall>>) {
            return "selected";
          } else {
            return k.name();
          }
        },
        steps_[idx].kernel);
  };
  const bool allow_prefetch =
      launch.capturing() && single_row_ && L2PrefetchDeviceEligible(launch.device());
  const std::uint64_t max_prefetch_bytes =
      allow_prefetch ? L2PrefetchMaxWeightBytes(launch.device()) : 0U;
  std::vector<L2PrefetchSpan> prefetch_spans;
  std::vector<const ggml_tensor*> prefetch_storages;
  std::optional<std::size_t> prefetch_join_at;
  std::size_t at = 0;
  for (std::size_t i = 0; i < steps_.size(); ++i) {
    if (at < skip.size() && skip[at] == i) {
      ++at;
      continue;
    }
    if (prefetch_join_at.has_value() && i >= *prefetch_join_at) {
      auto joined = JoinL2Prefetch(launch);
      prefetch_join_at.reset();
      if (!joined) return joined;
    }
    if (allow_prefetch && !prefetch_join_at.has_value() && IsLowBwPrefetchWindow(step_name(i))) {
      const std::size_t limit = std::min(steps_.size(), i + 1 + kL2PrefetchMaxLookahead);
      for (std::size_t j = i + 1; j < limit; ++j) {
        if (std::ranges::binary_search(skip, j)) continue;
        const std::string_view next_name = step_name(j);
        if (const auto* native = std::get_if<std::unique_ptr<BoundSelectedCall>>(&steps_[j].kernel);
            native != nullptr && *native != nullptr) {
          if (ExtractUpcomingSelectedWeights(**native, max_prefetch_bytes, prefetch_spans)) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (ExtractUpcomingSmallDecodeWeights(next_name, steps_[j].nodes, max_prefetch_bytes,
                                              prefetch_spans, prefetch_storages)) {
          bool clobbered = false;
          for (std::size_t k = i; k < j && !clobbered; ++k) {
            if (k != i && std::ranges::binary_search(skip, k)) continue;
            for (const ggml_tensor* n : steps_[k].nodes) {
              if (n != nullptr && !Names(n) &&
                  std::ranges::find(prefetch_storages, StorageOf(n)) != prefetch_storages.end()) {
                clobbered = true;
                break;
              }
            }
          }
          if (!clobbered) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (IsPrefetchLookaheadBarrier(next_name)) break;
      }
    }
    auto r = RunStep(launch, i);
    if (!r) {
      if (prefetch_join_at.has_value()) {
        auto joined = JoinL2Prefetch(launch);
        prefetch_join_at.reset();
        if (!joined && r.error().error != KernelError::kUnknown &&
            joined.error().error == KernelError::kUnknown) {
          return joined;
        }
      }
      return r;
    }
  }
  if (prefetch_join_at.has_value()) {
    auto joined = JoinL2Prefetch(launch);
    prefetch_join_at.reset();
    if (!joined) return joined;
  }
  return {};
}

std::expected<void, KernelFailure> BoundGraph::RunRange(LaunchContext& launch, std::size_t first,
                                                        std::size_t end) const {
  if (!routed_ || first > end || end > steps_.size())
    return Rejected("invalid owned routed segment");
  return RunRangeImpl(launch, first, end);
}

std::expected<void, KernelFailure> BoundGraph::RunSlice(LaunchContext& launch, std::size_t first,
                                                        std::size_t end) const {
  if (first > end || end > steps_.size()) return Rejected("invalid step slice range");
  for (const auto& region : regions_) {
    if ((first > region.first && first <= region.last) ||
        (end > region.first && end <= region.last)) {
      return Rejected("step slice splits a concurrent-lane region");
    }
  }
  return RunRangeImpl(launch, first, end);
}

std::expected<void, KernelFailure> BoundGraph::RunRangeImpl(LaunchContext& launch,
                                                            std::size_t first,
                                                            std::size_t end) const {
  if (!regions_.empty() && max_lane_ > 0 && launch.lanes() >= max_lane_) {
    return RunLanesRange(launch, first, end);
  }
  const ScratchCacheBoundaryGuard guard(native_launch_);
  const auto step_name = [this](std::size_t idx) -> std::string_view {
    return std::visit(
        [](const auto& k) -> std::string_view {
          using T = std::decay_t<decltype(k)>;
          if constexpr (std::is_same_v<T, std::unique_ptr<BoundSelectedCall>>) {
            return "selected";
          } else {
            return k.name();
          }
        },
        steps_[idx].kernel);
  };
  const bool allow_prefetch =
      launch.capturing() && single_row_ && L2PrefetchDeviceEligible(launch.device());
  const std::uint64_t max_prefetch_bytes =
      allow_prefetch ? L2PrefetchMaxWeightBytes(launch.device()) : 0U;
  std::vector<L2PrefetchSpan> prefetch_spans;
  std::vector<const ggml_tensor*> prefetch_storages;
  std::optional<std::size_t> prefetch_join_at;
  for (auto i = first; i != end; ++i) {
    if (prefetch_join_at.has_value() && i >= *prefetch_join_at) {
      auto joined = JoinL2Prefetch(launch);
      prefetch_join_at.reset();
      if (!joined) return joined;
    }
    if (allow_prefetch && !prefetch_join_at.has_value() && IsLowBwPrefetchWindow(step_name(i))) {
      const std::size_t limit = std::min(end, i + 1 + kL2PrefetchMaxLookahead);
      for (std::size_t j = i + 1; j < limit; ++j) {
        const std::string_view next_name = step_name(j);
        if (const auto* native = std::get_if<std::unique_ptr<BoundSelectedCall>>(&steps_[j].kernel);
            native != nullptr && *native != nullptr) {
          if (ExtractUpcomingSelectedWeights(**native, max_prefetch_bytes, prefetch_spans)) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (ExtractUpcomingSmallDecodeWeights(next_name, steps_[j].nodes, max_prefetch_bytes,
                                              prefetch_spans, prefetch_storages)) {
          bool clobbered = false;
          for (std::size_t k = i; k < j && !clobbered; ++k) {
            for (const ggml_tensor* n : steps_[k].nodes) {
              if (n != nullptr && !Names(n) &&
                  std::ranges::find(prefetch_storages, StorageOf(n)) != prefetch_storages.end()) {
                clobbered = true;
                break;
              }
            }
          }
          if (!clobbered) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) return std::unexpected(f.error());
            if (*f) prefetch_join_at = j;
          }
          break;
        }
        if (IsPrefetchLookaheadBarrier(next_name)) break;
      }
    }
    auto r = RunStep(launch, i);
    if (!r) {
      if (prefetch_join_at.has_value()) {
        auto joined = JoinL2Prefetch(launch);
        prefetch_join_at.reset();
        if (!joined && r.error().error != KernelError::kUnknown &&
            joined.error().error == KernelError::kUnknown) {
          return joined;
        }
      }
      return r;
    }
  }
  if (prefetch_join_at.has_value()) {
    auto joined = JoinL2Prefetch(launch);
    prefetch_join_at.reset();
    if (!joined) return joined;
  }
  return {};
}

// The lanes' protocol (graph_plan.h AssignLanes, LaneOrder). Lane 0 is the
// context's stream. At a region's first step every lane waits for the
// stream (so for everything queued before), a step waits for each other
// lane that last wrote what it reads or writes, or read what it writes
// since, and at the region's last step the stream waits for every lane.
std::expected<void, KernelFailure> BoundGraph::RunLanes(LaunchContext& launch) const {
  return RunLanesRange(launch, 0, steps_.size());
}

std::expected<void, KernelFailure> BoundGraph::RunLanesRange(LaunchContext& launch,
                                                             std::size_t first,
                                                             std::size_t end) const {
  const ScratchCacheBoundaryGuard guard(native_launch_);
  const std::uint8_t lane_limit =
      std::min<std::uint8_t>(max_lane_, static_cast<std::uint8_t>(LaneOrder::kLanes - 1));
  LaneOrder order;
  std::size_t region = 0;
  while (region < regions_.size() && regions_[region].last < first) {
    ++region;
  }
  bool open = false;
  const auto storage = [](const ggml_tensor* t) {
    while (t->view_src != nullptr) {
      t = t->view_src;
    }
    return t;
  };
  const auto wait = [&](std::uint8_t waiter,
                        std::uint8_t on) -> std::expected<void, KernelFailure> {
    if (auto r = launch.LaneWait(waiter, on); !r) {
      return r;
    }
    order.Waited(waiter, on);
    return {};
  };
  // The stream waits for every lane (each forked lane is joined back, as a
  // capture requires, whether or not it ran anything).
  const auto close = [&]() -> std::expected<void, KernelFailure> {
    std::expected<void, KernelFailure> joined;
    for (std::uint8_t lane = 1; lane <= lane_limit; ++lane) {
      auto r = wait(0, lane);
      if (!r && (joined || r.error().error == KernelError::kUnknown)) {
        joined = r;
      }
    }
    launch.SelectLane(0);
    open = false;
    order.Reset();
    return joined;
  };
  // Every lane waits for the stream: what a region reads, and the bytes its
  // tensors take, are the stream's until it opens.
  const auto fork = [&]() -> std::expected<void, KernelFailure> {
    open = true;
    for (std::uint8_t lane = 1; lane <= lane_limit; ++lane) {
      if (auto r = wait(lane, 0); !r) {
        return r;
      }
    }
    return {};
  };
  // What a step reads and writes, as storage.
  std::vector<const ggml_tensor*> reads;
  std::vector<const ggml_tensor*> writes;
  const auto accesses = [&](const Step& step) {
    reads.clear();
    writes.clear();
    for (const ggml_tensor* node : step.nodes) {
      writes.push_back(storage(node));
      for (const ggml_tensor* src : node->src) {
        if (src != nullptr) {
          reads.push_back(storage(src));
        }
      }
    }
    for (const ggml_tensor* extra : step.extra_writes) {
      if (extra != nullptr) {
        writes.push_back(storage(extra));
      }
    }
  };
  // Waits for the other lanes `step` must follow (LaneOrder).
  const auto inputs = [&](std::uint8_t lane) -> std::expected<void, KernelFailure> {
    for (const std::uint8_t other : order.Before(lane, reads, writes)) {
      if (auto r = wait(lane, other); !r) {
        return r;
      }
    }
    return {};
  };
  std::vector<L2PrefetchSpan> prefetch_spans;
  std::vector<const ggml_tensor*> prefetch_storages;
  const auto step_name = [this](std::size_t idx) -> std::string_view {
    return std::visit(
        [](const auto& k) -> std::string_view {
          using T = std::decay_t<decltype(k)>;
          if constexpr (std::is_same_v<T, std::unique_ptr<BoundSelectedCall>>) {
            return "selected";
          } else {
            return k.name();
          }
        },
        steps_[idx].kernel);
  };
  const bool allow_prefetch =
      launch.capturing() && single_row_ && L2PrefetchDeviceEligible(launch.device());
  const std::uint64_t max_prefetch_bytes =
      allow_prefetch ? L2PrefetchMaxWeightBytes(launch.device()) : 0U;
  std::optional<std::size_t> prefetch_join_at;
  std::expected<void, KernelFailure> result;
  for (std::size_t i = first; i < end && result; ++i) {
    while (region < regions_.size() && regions_[region].last < i) {
      ++region;
    }
    const bool inside =
        region < regions_.size() && i >= regions_[region].first && i <= regions_[region].last;
    if (inside && !open) {
      if (prefetch_join_at.has_value()) {
        launch.SelectLane(0);
        result = JoinL2Prefetch(launch);
        prefetch_join_at.reset();
        if (!result) {
          break;
        }
      }
      result = fork();
      if (!result) {
        break;
      }
    }
    const Step& step = steps_[i];
    const std::uint8_t lane = inside ? step.lane : 0;
    if (open) {
      accesses(step);
      result = inputs(lane);
      if (!result) {
        break;
      }
    }
    launch.SelectLane(lane);
    if (lane > 0 && launch.lane_delay_cycles() > 0) {
      result = launch.InjectLaneDelay(lane, static_cast<std::uint32_t>(i));
      if (!result) {
        break;
      }
    }
    if (prefetch_join_at.has_value() && i >= *prefetch_join_at) {
      result = JoinL2Prefetch(launch);
      prefetch_join_at.reset();
      if (!result) {
        break;
      }
    }
    if (allow_prefetch && !open && lane == 0 && !prefetch_join_at.has_value() &&
        IsLowBwPrefetchWindow(step_name(i))) {
      const std::size_t limit = std::min(end, i + 1 + kL2PrefetchMaxLookahead);
      for (std::size_t j = i + 1; j < limit; ++j) {
        const std::size_t join_at =
            region < regions_.size()
                ? std::min<std::size_t>(j, static_cast<std::size_t>(regions_[region].first))
                : j;
        const std::string_view next_name = step_name(j);
        if (const auto* native = std::get_if<std::unique_ptr<BoundSelectedCall>>(&steps_[j].kernel);
            native != nullptr && *native != nullptr) {
          if (ExtractUpcomingSelectedWeights(**native, max_prefetch_bytes, prefetch_spans)) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) {
              result = std::unexpected(f.error());
              break;
            }
            if (*f) prefetch_join_at = join_at;
          }
          break;
        }
        if (ExtractUpcomingSmallDecodeWeights(next_name, steps_[j].nodes, max_prefetch_bytes,
                                              prefetch_spans, prefetch_storages)) {
          bool clobbered = false;
          for (std::size_t k = i; k < j && !clobbered; ++k) {
            for (const ggml_tensor* n : steps_[k].nodes) {
              if (n != nullptr && !Names(n) &&
                  std::ranges::find(prefetch_storages, StorageOf(n)) != prefetch_storages.end()) {
                clobbered = true;
                break;
              }
            }
          }
          if (!clobbered) {
            auto f = ForkL2Prefetch(launch, prefetch_spans);
            if (!f) {
              result = std::unexpected(f.error());
              break;
            }
            if (*f) prefetch_join_at = join_at;
          }
          break;
        }
        if (IsPrefetchLookaheadBarrier(next_name)) break;
      }
    }
    if (!result) break;
    result = RunStep(launch, i);
    if (open) {
      order.Queued(lane, reads, writes);
    }
    if (result && open && i == regions_[region].last) {
      result = close();
    }
  }
  if (open) {
    // Joined even after a failure, so the stream's fence covers every lane.
    auto closed = close();
    if (!closed) {
      // A rejected kernel is not evidence that already queued lane work
      // retired. Preserve an unproven join as kUnknown for the owner even
      // when the earlier step failed cleanly.
      if (!result)
        closed.error().detail = result.error().detail + "; lane closure: " + closed.error().detail;
      if (result || closed.error().error == KernelError::kUnknown) result = std::move(closed);
    }
  }
  launch.SelectLane(0);
  if (prefetch_join_at.has_value()) {
    auto joined = JoinL2Prefetch(launch);
    prefetch_join_at.reset();
    if (result && !joined) result = std::move(joined);
  }
  return result;
}

}  // namespace llmp::kernels::ggml
