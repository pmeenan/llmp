// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's tensor-core flash attention for the absorbed MLA shape (DeepSeek-V2
// and GLM-4.7-Flash's `deepseek2`): head 576 (the latent plus the rotary
// part), value 512 (the latent), one KV head, V a view of K. The cases are
// the ones llama.cpp b29c606e2/d81235049's fattn.cu picks for K of 576: its
// `case 576` (query heads grouped 4, 16 or 32 to a tile for GLM-4.7-Flash's
// 20, whichever cc and rows the pinned dispatcher selects; 16 where the ratio
// is a multiple of 16, else 4), instantiated as GGML's
// template-instances/fattn-mma-f16-instance-ncols1_*-ncols2_{4,16,32}.cu do
// for 576/512. The kernel reads V from K's tile (`V_is_K_view`, fixed for
// DKQ 576), so the recipe requires V to be K's first 512 columns.
//
// The same kernel at head 320, value 256 (Mistral Small 4's absorbed MLA: a
// 256-wide latent plus a 64-wide rotary part): fattn.cu's `case 320`, which
// groups 32 query heads to a tile and asserts a GQA ratio that is a multiple
// of 32, through switch_ncols1<320, 256, 32> (ncols1 1 or 2), instantiated as
// template-instances/fattn-mma-f16-instance-ncols1_{1,2}-ncols2_32.cu do.
// The kernel reads V through its own pointer and strides at head 320
// (`V_is_K_view` is DKQ == 576 only), so V need not be a view of K.
//
// PlanFlashAttnMmaMla is a recorded copy of launch_fattn's host arithmetic with
// stream-k on (fattn-common.cuh:1085-1180) for a GQA ratio that need not be a
// multiple of the tile's group (ntiles_z_gqa = ceil(ratio / group)), so the pool
// scratch the launch draws is known before it is queued.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <utility>

#include "base/bytes.h"
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_mla_decode.h"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_mma_shape.cuh"
#include "kernels/ggml/ggml_support.h"
#include "kernels/ggml/launch.h"
#include "kernels/ggml/ops_ext.h"
#include "kernels/ggml/validate_ext.h"
#include "kernels/ggml/validate_util.h"

DECL_FATTN_MMA_F16_CASE(576, 512, 2, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 4, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 1, 16, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 2, 16, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 4, 16, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 1, 32, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(576, 512, 2, 32, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(320, 256, 1, 32, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(320, 256, 2, 32, GGML_TYPE_F16, GGML_TYPE_F16);

namespace llmp::kernels::ggml::detail {

std::expected<MmaKernelShape, std::string> FlashAttnMmaShapeMla(int head, int columns, int group,
                                                                int device) {
  if (head == 320) {
    if (group == 32 && columns == 1) return MmaShape<320, 1, false, 32, false, 256>(device);
    if (group == 32 && columns == 2) return MmaShape<320, 2, false, 32, false, 256>(device);
    return std::unexpected(std::string("no D=320/256 MMA case for this group and column count"));
  }
  if (head == 512) {
    if (group == 8) return FlashAttnMmaShape512(columns, false, device);
    return std::unexpected(std::string("no D=512/512 MMA case for this group and column count"));
  }
  if (head != 576) return std::unexpected(std::string("no absorbed-MLA MMA case for this head"));
  if (group == 4) {
    switch (columns) {
      case 2:
        return MmaShape<576, 2, false, 4, false, 512>(device);
      case 4:
        return MmaShape<576, 4, false, 4, false, 512>(device);
      case 8:
        return MmaShape<576, 8, false, 4, false, 512>(device);
      case 16:
        return MmaShape<576, 16, false, 4, false, 512>(device);
      default:
        break;
    }
  } else if (group == 16) {
    switch (columns) {
      case 1:
        return MmaShape<576, 1, false, 16, false, 512>(device);
      case 2:
        return MmaShape<576, 2, false, 16, false, 512>(device);
      case 4:
        return MmaShape<576, 4, false, 16, false, 512>(device);
      default:
        break;
    }
  } else if (group == 32) {
    switch (columns) {
      case 1:
        return MmaShape<576, 1, false, 32, false, 512>(device);
      case 2:
        return MmaShape<576, 2, false, 32, false, 512>(device);
      default:
        break;
    }
  }
  return std::unexpected(std::string("no D=576/512 MMA case for this group and column count"));
}

MmaCase FlashAttnMmaCaseMla(int head, int columns, int group) {
  if (head == 320) {
    if (group == 32 && columns == 1) return &ggml_cuda_flash_attn_ext_mma_f16_case<320, 256, 1, 32>;
    if (group == 32 && columns == 2) return &ggml_cuda_flash_attn_ext_mma_f16_case<320, 256, 2, 32>;
    return nullptr;
  }
  if (head == 512) {
    if (group == 8) return FlashAttnMmaCase512(columns);
    return nullptr;
  }
  if (head != 576) return nullptr;
  if (group == 4) {
    switch (columns) {
      case 2:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 2, 4>;
      case 4:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 4, 4>;
      case 8:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 8, 4>;
      case 16:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 16, 4>;
      default:
        return nullptr;
    }
  }
  if (group == 16) {
    switch (columns) {
      case 1:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 1, 16>;
      case 2:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 2, 16>;
      case 4:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 4, 16>;
      default:
        return nullptr;
    }
  }
  if (group == 32) {
    switch (columns) {
      case 1:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 1, 32>;
      case 2:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<576, 512, 2, 32>;
      default:
        return nullptr;
    }
  }
  return nullptr;
}

}  // namespace llmp::kernels::ggml::detail

// ---- llmpalooza ----

namespace llmp::kernels::ggml {
namespace {

constexpr int kKqStride = 256;         // FATTN_KQ_STRIDE
constexpr std::uint64_t kBlock = 256;  // the pool's block boundary (launch.h)

std::uint64_t Round(std::uint64_t bytes) { return (bytes + kBlock - 1) / kBlock * kBlock; }

// fattn.cu's `case 576` (which tile group, by device class, rows and cells)
// or `case 320` (always 32), then ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1's
// column choice.
struct MlaTile {
  int group = 4;
  int columns = 2;
};

// The ratio-20 branch is upstream's own rule for GLM-4.7-Flash, copied as it is;
// AcceptMlaAttention admits ratio 20 and ratio % 16 == 0 (group-16).
MlaTile ChooseMlaTile(int cc, bool profile, std::int64_t head, std::int64_t rows,
                      std::int64_t cells, std::int64_t ratio) {
  int group = 4;
  if (head == 320) {
    group = 32;
  } else if (head == 512) {
    group = 8;
  } else if (ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) {  // GLM 4.7 Flash
    // Upstream (fattn.cu) tests `cc >= GGML_CUDA_CC_GB10`; its GB10 measurement
    // keys here on the GB10's profile (IntegratedBlockScaledDevice), as every
    // GB10-measured choice in this module does. Same on every device we know of;
    // a later discrete part takes the Blackwell row below instead.
    if (profile) {
      group = rows <= 8 ? 16 : 4;
    } else if (cc >= GGML_CUDA_CC_BLACKWELL) {
      group = rows <= 4 && cells >= 65536 ? 16 : 4;
    } else if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
      group = rows <= 4 ? 16 : 4;
    } else if (cc >= GGML_CUDA_CC_TURING) {
      group = rows <= 4 ? (cells <= 16384 ? 16 : 32) : 4;
    }
  } else if (ratio % 16 == 0) {
    group = 16;
  }
  MlaTile tile{.group = group};
  const bool turing =
      GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING;
  if (group <= 8 && rows <= 8 / group) {
    tile.columns = 8 / group;
  } else if (group <= 16 && rows <= 16 / group) {
    tile.columns = 16 / group;
  } else if (rows <= 32 / group || turing) {
    tile.columns = 32 / group;
  } else {
    tile.columns = 64 / group;
  }
  return tile;
}

}  // namespace

std::expected<FlashAttnMmaPlan, KernelFailure> PlanFlashAttnMmaMla(const LaunchContext& launch,
                                                                   const ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMmaMla(node); !checked) {
    return std::unexpected(checked.error());
  }
  const auto& device = ggml_cuda_info().devices[launch.device()];
  const int cc = device.cc;
  if (SupportsMlaSplitKvDecode(node) && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
    return PlanFlashAttnMlaDecode(launch, node);
  }
  if (node->type != GGML_TYPE_F32) {
    return detail::Rejected("upstream MMA MLA fallback requires F32 output");
  }
  const ggml_tensor* q = node->src[0];
  const ggml_tensor* k = node->src[1];
  if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !turing_mma_available(cc)) {
    return detail::Rejected("the MMA flash-attention kernels need Turing or later");
  }
  if (k->ne[1] % 256 != 0) {
    return detail::Rejected("the upstream MMA MLA fallback requires KV cells padded to 256");
  }
  const ggml_tensor* mask_check = node->src[3];
  if (!detail::Packed(mask_check) || !detail::Aligned(mask_check, 4) ||
      mask_check->nb[1] % 4 != 0) {
    return detail::Rejected(
        "the upstream MMA MLA fallback requires a 4-byte aligned packed F16 mask");
  }
  FlashAttnMmaPlan plan;
  plan.head = static_cast<int>(q->ne[0]);
  const std::int64_t ratio = q->ne[2] / k->ne[2];
  const MlaTile tile = ChooseMlaTile(cc, internal::IntegratedBlockScaledDevice(launch.device()),
                                     q->ne[0], q->ne[1], k->ne[1], ratio);
  plan.group = tile.group;
  plan.columns = tile.columns;
  auto shape = detail::FlashAttnMmaShapeMla(plan.head, plan.columns, plan.group, launch.device());
  if (!shape) {
    return std::unexpected(KernelFailure{.error = KernelError::kUnknown, .detail = shape.error()});
  }
  const std::int64_t ncols = static_cast<std::int64_t>(plan.columns) * plan.group;
  const std::int64_t ntiles_x = (q->ne[1] + plan.columns - 1) / plan.columns;
  const std::int64_t ntiles_z_gqa = (ratio + plan.group - 1) / plan.group;
  const std::int64_t ntiles_dst = ntiles_x * ntiles_z_gqa * k->ne[2] * q->ne[3];
  // launch_fattn's mask scan: whole query tiles of the padded mask.
  if (const auto* mask = node->src[3]; mask && k->ne[1] % kKqStride == 0 && q->ne[1] >= 1024) {
    if (mask->ne[1] < ntiles_x * plan.columns)
      return detail::Rejected("the mask pre-pass reads whole column tiles past the mask's rows");
    plan.mask_prepass = true;
    plan.scratch = static_cast<std::uint64_t>(ntiles_x) * sizeof(int);
  }
  if (ntiles_dst > INT32_MAX) {
    return detail::Rejected("flash attention beyond the launcher's tile count");
  }
  if (k->ne[1] > INT32_MAX - (shape->kv_batch - 1)) {
    return detail::Rejected("flash attention beyond the pinned KV ceil-division arithmetic");
  }
  const std::int64_t ntiles_kv = (k->ne[1] + shape->kv_batch - 1) / shape->kv_batch;
  if (ntiles_dst > INT32_MAX / 100 ||
      ntiles_kv > (static_cast<std::int64_t>(INT32_MAX) + 1) / (ntiles_dst + 1)) {
    return detail::Rejected(
        "flash attention beyond the pinned 32-bit iteration/advance/efficiency arithmetic");
  }
  const std::int64_t max_blocks = static_cast<std::int64_t>(shape->blocks_per_sm) * device.nsm;
  const std::int64_t waves = (ntiles_dst + max_blocks - 1) / max_blocks;
  const auto efficiency = 100 * ntiles_dst / (max_blocks * waves);
  // Patch 0026's whole tiles (MLA's one-stage D576/512 at ncols2 4 on a
  // causal chunk) are not mirrored: this plan may reserve stream-K blocks and
  // fixup scratch the launch leaves unused (never fewer than it uses).
  const bool prefer_whole_tiles = internal::IntegratedBlockScaledDevice(launch.device()) &&
                                  shape->async_kv_preload && plan.mask_prepass;
  const bool stream_k =
      !(prefer_whole_tiles && efficiency >= 75) &&
      ((GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_ADA_LOVELACE) || efficiency < 75);
  std::int64_t blocks = ntiles_dst;
  if (stream_k) {
    const std::int64_t raw = std::min(max_blocks, ntiles_kv * ntiles_dst);
    const std::int64_t rounded = raw / ntiles_dst * ntiles_dst;
    const std::int64_t loss = rounded > 0 ? 100 * (raw - rounded) / raw : 100;
    blocks = loss <= 5 ? rounded : raw;
  }
  if (blocks <= 0 || blocks > INT32_MAX) {
    return detail::Rejected("flash attention beyond the launcher's grid");
  }
  plan.blocks = static_cast<int>(blocks);
  if (ntiles_dst % blocks != 0) {
    plan.scratch = (plan.scratch > 0 ? Round(plan.scratch) : 0) +
                   static_cast<std::uint64_t>(blocks) * static_cast<std::uint64_t>(ncols) *
                       static_cast<std::uint64_t>(2 + (node->src[2]->ne[0] / 2)) * sizeof(float2);
  }
  return plan;
}

std::expected<void, KernelFailure> FlashAttnMmaMla(LaunchContext& launch, ggml_tensor* node) {
  if (auto checked = CheckFlashAttnMmaMla(node); !checked) {
    return std::unexpected(checked.error());
  }
  const int cc = ggml_cuda_info().devices[launch.device()].cc;
  if (SupportsMlaSplitKvDecode(node) && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE) {
    return FlashAttnMlaDecode(launch, node);
  }
  auto plan = PlanFlashAttnMmaMla(launch, node);
  if (!plan) return std::unexpected(plan.error());
  const auto run = detail::FlashAttnMmaCaseMla(plan->head, plan->columns, plan->group);
  if (run == nullptr) return detail::Rejected("no absorbed-MLA MMA query tile");
  return launch.Run(base::Bytes(plan->scratch),
                    [node, run](ggml_backend_cuda_context& context) { run(context, node); });
}

}  // namespace llmp::kernels::ggml
