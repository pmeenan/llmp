// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's tensor-core flash attention for asymmetric head dimension DKQ=192,
// DV=128 with query-head grouping (ncols2 8 and 16, upstream's fattn.cu
// `case 192` for GQA ratios divisible by 8 or 16 on 256-padded KV cells):
// columns 1, 2, 4 and 8 for group 8, and 1, 2 and 4 for group 16, matching
// GGML's template-instances/fattn-mma-f16-instance-ncols1_*-ncols2_{8,16}.cu
// and built with GGML's device flags (CMakeLists.txt).

#include <expected>
#include <string>

#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_mma_shape.cuh"

DECL_FATTN_MMA_F16_CASE(192, 128, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 2, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 4, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 8, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 1, 16, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 2, 16, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 4, 16, GGML_TYPE_F16, GGML_TYPE_F16);

namespace llmp::kernels::ggml::detail {

std::expected<MmaKernelShape, std::string> FlashAttnMmaShape192Grouped(int columns, int group,
                                                                       int device) {
  if (group == 8) {
    switch (columns) {
      case 1:
        return MmaShape<192, 1, false, 8, false, 128>(device);
      case 2:
        return MmaShape<192, 2, false, 8, false, 128>(device);
      case 4:
        return MmaShape<192, 4, false, 8, false, 128>(device);
      case 8:
        return MmaShape<192, 8, false, 8, false, 128>(device);
      default:
        break;
    }
  } else if (group == 16) {
    switch (columns) {
      case 1:
        return MmaShape<192, 1, false, 16, false, 128>(device);
      case 2:
        return MmaShape<192, 2, false, 16, false, 128>(device);
      case 4:
        return MmaShape<192, 4, false, 16, false, 128>(device);
      default:
        break;
    }
  }
  return std::unexpected(
      std::string("no grouped D=192/128 MMA case for this group and column count"));
}

MmaCase FlashAttnMmaCase192Grouped(int columns, int group) {
  if (group == 8) {
    switch (columns) {
      case 1:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 1, 8>;
      case 2:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 2, 8>;
      case 4:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 4, 8>;
      case 8:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 8, 8>;
      default:
        return nullptr;
    }
  }
  if (group == 16) {
    switch (columns) {
      case 1:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 1, 16>;
      case 2:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 2, 16>;
      case 4:
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 4, 16>;
      default:
        return nullptr;
    }
  }
  return nullptr;
}

}  // namespace llmp::kernels::ggml::detail
