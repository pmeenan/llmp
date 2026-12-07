// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// GGML's tensor-core flash attention at head dimension 128 without query
// head grouping (ncols2 1), for multi-head attention over long sequences
// (Qwen-Image-2.1's denoiser: 32 heads, one per KV head): the four cases
// upstream's switch_ncols1 picks from for one query head per tile
// (fattn.cu:133-167), instantiated as GGML's
// template-instances/fattn-mma-f16-instance-ncols1_*-ncols2_1.cu do at
// llama.cpp b29c606e2, and built with GGML's device flags (CMakeLists.txt).

#include <expected>
#include <string>

#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_mma.h"
#include "kernels/ggml/fattn_mma_shape.cuh"

DECL_FATTN_MMA_F16_CASE(128, 128, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
// Query head grouping (ncols2 8, upstream's choice for a GQA ratio that is a
// multiple of 8 on 256-padded cells: Muse Glimmer's 32 heads over 2), for one,
// two, four and eight query rows a head group (switch_ncols1<128, 128, 8>,
// fattn.cu:194-286).
DECL_FATTN_MMA_F16_CASE(128, 128, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 2, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 4, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128, 128, 8, 8, GGML_TYPE_F16, GGML_TYPE_F16);

namespace llmp::kernels::ggml::detail {

std::expected<MmaKernelShape, std::string> FlashAttnMmaShape128(int columns, int device,
                                                                bool softcap) {
  switch (columns) {
    case 8:
      return softcap ? MmaShape<128, 8, false, 1, true>(device)
                     : MmaShape<128, 8, false, 1, false>(device);
    case 16:
      return softcap ? MmaShape<128, 16, false, 1, true>(device)
                     : MmaShape<128, 16, false, 1, false>(device);
    case 32:
      return softcap ? MmaShape<128, 32, false, 1, true>(device)
                     : MmaShape<128, 32, false, 1, false>(device);
    case 64:
      return softcap ? MmaShape<128, 64, false, 1, true>(device)
                     : MmaShape<128, 64, false, 1, false>(device);
    default:
      return std::unexpected(std::string("no D=128 MMA case for this column count"));
  }
}

std::expected<MmaKernelShape, std::string> FlashAttnMmaShape128Group8(int columns, int device,
                                                                      bool softcap) {
  switch (columns) {
    case 1:
      return softcap ? MmaShape<128, 1, false, 8, true>(device)
                     : MmaShape<128, 1, false, 8, false>(device);
    case 2:
      return softcap ? MmaShape<128, 2, false, 8, true>(device)
                     : MmaShape<128, 2, false, 8, false>(device);
    case 4:
      return softcap ? MmaShape<128, 4, false, 8, true>(device)
                     : MmaShape<128, 4, false, 8, false>(device);
    case 8:
      return softcap ? MmaShape<128, 8, false, 8, true>(device)
                     : MmaShape<128, 8, false, 8, false>(device);
    default:
      return std::unexpected(std::string("no grouped D=128 MMA case for this column count"));
  }
}

MmaCase FlashAttnMmaCase128Group8(int columns) {
  switch (columns) {
    case 1:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 1, 8>;
    case 2:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 2, 8>;
    case 4:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 4, 8>;
    case 8:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 8>;
    default:
      return nullptr;
  }
}

MmaCase FlashAttnMmaCase128(int columns) {
  switch (columns) {
    case 8:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 1>;
    case 16:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 16, 1>;
    case 32:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 32, 1>;
    case 64:
      return &ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 64, 1>;
    default:
      return nullptr;
  }
}

}  // namespace llmp::kernels::ggml::detail
