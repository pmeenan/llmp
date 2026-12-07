// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's tensor-core flash attention with 4 query heads a tile (ncols2 4),
// upstream's choice for a query-head group of 3 or 4 (fattn.cu
// switch_ncols2: "gqa_ratio > 2"): Gemma 4 E4B's D256 and D512 layers (8
// query heads over 2 KV heads), Qwen3.5-9B's and Clef-Flash's D256 layers
// (16 over 4), Llama 3.2 1B's D64 (32 over 8) and the D128 decoders of that
// ratio (slices K2 and I2D256). The cases are those of switch_ncols1 for
// ncols2 4, ncols1 2, 4, 8 and 16 (8, 16, 32 and 64 query columns, the same
// column widths and configurations as the 8-group cases), instantiated as
// GGML's template-instances/fattn-mma-f16-instance-ncols1_*-ncols2_4.cu do,
// and built with GGML's device flags (CMakeLists.txt). D64 takes 8 and 16
// only: below 5 query rows its vector kernel decodes (fattn_mma.cu).

#include <expected>
#include <string>

#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_mma_shape.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(64, 64, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 4, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(256, 256, 2, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(256, 256, 4, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(256, 256, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(256, 256, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(512, 512, 2, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(512, 512, 4, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(512, 512, 8, 4, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(512, 512, 16, 4, GGML_TYPE_F16, GGML_TYPE_F16);

namespace llmp::kernels::ggml::detail {
namespace {
template <int D, bool kSoftcap = false>
std::expected<MmaKernelShape, std::string> Shape(int columns, int device) {
  switch (columns) {
    case 2:
      if constexpr (D != 64) return MmaShape<D, 2, false, 4, kSoftcap>(device);
      break;
    case 4:
      if constexpr (D != 64) return MmaShape<D, 4, false, 4, kSoftcap>(device);
      break;
    case 8:
      return MmaShape<D, 8, false, 4, kSoftcap>(device);
    case 16:
      return MmaShape<D, 16, false, 4, kSoftcap>(device);
    default:
      break;
  }
  return std::unexpected(std::string("no 4-group MMA case for this head size and column count"));
}
template <int D>
MmaCase Case(int columns) {
  switch (columns) {
    case 2:
      if constexpr (D != 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 2, 4>;
      break;
    case 4:
      if constexpr (D != 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 4, 4>;
      break;
    case 8:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 8, 4>;
    case 16:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 16, 4>;
    default:
      break;
  }
  return nullptr;
}
}  // namespace

std::expected<MmaKernelShape, std::string> FlashAttnMmaShapeGroup4(int head, int columns,
                                                                   int device, bool softcap) {
  switch (head) {
    case 64:
      return softcap ? std::unexpected(std::string("no 4-group D=64 softcap MMA case"))
                     : Shape<64>(columns, device);
    case 128:
      return softcap ? Shape<128, true>(columns, device) : Shape<128, false>(columns, device);
    case 256:
      return softcap ? std::unexpected(std::string("no 4-group D=256 softcap MMA case"))
                     : Shape<256>(columns, device);
    case 512:
      return softcap ? std::unexpected(std::string("no 4-group D=512 softcap MMA case"))
                     : Shape<512>(columns, device);
    default:
      return std::unexpected(std::string("no 4-group MMA case for this head size"));
  }
}
MmaCase FlashAttnMmaCaseGroup4(int head, int columns) {
  switch (head) {
    case 64:
      return Case<64>(columns);
    case 128:
      return Case<128>(columns);
    case 256:
      return Case<256>(columns);
    case 512:
      return Case<512>(columns);
    default:
      return nullptr;
  }
}
// Upstream's switch_ncols1 for ncols2 4 (fattn.cu): 8/4, 16/4, 32/4 query
// rows, then 64/4 (32/4 on a Turing-only build); D64 starts at 8 columns.
int FlashAttnMmaColumnsGroup4(int head, long long rows, bool turing_only) {
  if (head != 64 && rows <= 2) return 2;
  if (head != 64 && rows <= 4) return 4;
  if (rows <= 8 || turing_only) return 8;
  return 16;
}
}  // namespace llmp::kernels::ggml::detail
