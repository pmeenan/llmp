// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT AND Apache-2.0

// Upstream group-one MMA supports arbitrary GQA ratios and tail KV cells (D256: one query
// head a KV head only).
// Two query tiles per added head size bound template build cost; D128 uses its existing
// instance unit and retains the image path's launch geometry. D64, D80, D96 and D112 carry
// upstream's four (8, 16, 32 and 64 query rows, fattn-mma-f16.cuh's switch_ncols1): a
// 64-row tile halves the K/V tile loads of a long prefill (F9a: Phi-3.5 at 8K ran the
// 32-row tile 1.8 times slower than llama.cpp's 64-row one).
#include "fattn-mma-f16.cuh"
#include "kernels/ggml/fattn_mma_shape.cuh"

DECL_FATTN_MMA_F16_CASE(64, 64, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
// D64 with 8 query heads a tile (ncols2 8, upstream's choice for a GQA ratio
// above 4: gpt-oss's 64 over 8), eight query rows a head group.
DECL_FATTN_MMA_F16_CASE(64, 64, 8, 8, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(64, 64, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(64, 64, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(64, 64, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
// D72: the vision towers' heads (SigLIP and Qwen3-VL, 1152 over 16; VEncFA),
// upstream's switch_ncols1 tiles of 8, 16, 32 and 64 query rows.
DECL_FATTN_MMA_F16_CASE(72, 72, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(72, 72, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(72, 72, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(72, 72, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(80, 80, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(80, 80, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(80, 80, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(80, 80, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(96, 96, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(96, 96, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(96, 96, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(96, 96, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(112, 112, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(112, 112, 16, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(112, 112, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(112, 112, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 128, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 192, 8, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(192, 192, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
// D256 at one query head a KV head (MLA-MHA: GLM-4.7-Flash's expanded MLA
// prompt form, K 256 / V 256 over 20 heads), upstream's 32- and 64-row tiles
// (switch_ncols1's prompt widths; fattn-mma-f16-instance-ncols1_{32,64}-ncols2_1.cu).
DECL_FATTN_MMA_F16_CASE(256, 256, 32, 1, GGML_TYPE_F16, GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(256, 256, 64, 1, GGML_TYPE_F16, GGML_TYPE_F16);

namespace llmp::kernels::ggml::detail {
std::expected<MmaKernelShape, std::string> FlashAttnMmaShapeCommon(int head, int value, int columns,
                                                                   int device, int group,
                                                                   bool softcap) {
  if (softcap && head != 128) {
    return std::unexpected(std::string("softcap common-head MMA is compiled at D=128 only"));
  }
  if (group == 4) {
    if (head != value) return std::unexpected(std::string("no 4-group common-head MMA case"));
    return FlashAttnMmaShapeGroup4(head, columns, device, softcap);
  }
  if (group == 8) {
    if (head == 64 && value == 64 && columns == 8 && !softcap)
      return MmaShape<64, 8, false, 8>(device);
    if (head == 128 && value == 128) return FlashAttnMmaShape128Group8(columns, device, softcap);
    if (head == 192 && value == 128) return FlashAttnMmaShape192Grouped(columns, 8, device);
    return std::unexpected(std::string("no grouped common-head MMA specialization"));
  }
  if (group == 16) {
    if (head == 192 && value == 128) return FlashAttnMmaShape192Grouped(columns, 16, device);
    return std::unexpected(std::string("no 16-group common-head MMA specialization"));
  }
  switch (head) {
    case 64:
      if (columns == 8) return MmaShape<64, 8, false, 1>(device);
      if (columns == 16) return MmaShape<64, 16, false, 1>(device);
      if (columns == 32) return MmaShape<64, 32, false, 1>(device);
      if (columns == 64) return MmaShape<64, 64, false, 1>(device);
      break;
    case 72:
      if (columns == 8) return MmaShape<72, 8, false, 1>(device);
      if (columns == 16) return MmaShape<72, 16, false, 1>(device);
      if (columns == 32) return MmaShape<72, 32, false, 1>(device);
      if (columns == 64) return MmaShape<72, 64, false, 1>(device);
      break;
    case 80:
      if (columns == 8) return MmaShape<80, 8, false, 1>(device);
      if (columns == 16) return MmaShape<80, 16, false, 1>(device);
      if (columns == 32) return MmaShape<80, 32, false, 1>(device);
      if (columns == 64) return MmaShape<80, 64, false, 1>(device);
      break;
    case 96:
      if (columns == 8) return MmaShape<96, 8, false, 1>(device);
      if (columns == 16) return MmaShape<96, 16, false, 1>(device);
      if (columns == 32) return MmaShape<96, 32, false, 1>(device);
      if (columns == 64) return MmaShape<96, 64, false, 1>(device);
      break;
    case 112:
      if (columns == 8) return MmaShape<112, 8, false, 1>(device);
      if (columns == 16) return MmaShape<112, 16, false, 1>(device);
      if (columns == 32) return MmaShape<112, 32, false, 1>(device);
      if (columns == 64) return MmaShape<112, 64, false, 1>(device);
      break;
    case 192:
      if (value == 192 && columns == 8) return MmaShape<192, 8, false, 1>(device);
      if (value == 192 && columns == 32) return MmaShape<192, 32, false, 1>(device);
      if (columns == 8) return MmaShape<192, 8, false, 1, false, 128>(device);
      if (columns == 32) return MmaShape<192, 32, false, 1, false, 128>(device);
      break;
    case 128:
      return FlashAttnMmaShape128(columns, device, softcap);
    case 256:
      if (value == 256 && columns == 32) return MmaShape<256, 32, false, 1>(device);
      if (value == 256 && columns == 64) return MmaShape<256, 64, false, 1>(device);
      break;
  }
  return std::unexpected(std::string("no common-head MMA specialization"));
}
MmaCase FlashAttnMmaCaseCommon(int head, int value, int columns, int group) {
  if (group == 4) return head == value ? FlashAttnMmaCaseGroup4(head, columns) : nullptr;
  if (group == 8) {
    if (head == 64 && value == 64 && columns == 8)
      return &ggml_cuda_flash_attn_ext_mma_f16_case<64, 64, 8, 8>;
    if (head == 128 && value == 128) return FlashAttnMmaCase128Group8(columns);
    if (head == 192 && value == 128) return FlashAttnMmaCase192Grouped(columns, 8);
    return nullptr;
  }
  if (group == 16) {
    if (head == 192 && value == 128) return FlashAttnMmaCase192Grouped(columns, 16);
    return nullptr;
  }
  switch (head) {
    case 64:
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<64, 64, 8, 1>;
      if (columns == 16) return &ggml_cuda_flash_attn_ext_mma_f16_case<64, 64, 16, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<64, 64, 32, 1>;
      if (columns == 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<64, 64, 64, 1>;
      break;
    case 72:
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<72, 72, 8, 1>;
      if (columns == 16) return &ggml_cuda_flash_attn_ext_mma_f16_case<72, 72, 16, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<72, 72, 32, 1>;
      if (columns == 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<72, 72, 64, 1>;
      break;
    case 80:
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<80, 80, 8, 1>;
      if (columns == 16) return &ggml_cuda_flash_attn_ext_mma_f16_case<80, 80, 16, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<80, 80, 32, 1>;
      if (columns == 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<80, 80, 64, 1>;
      break;
    case 96:
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<96, 96, 8, 1>;
      if (columns == 16) return &ggml_cuda_flash_attn_ext_mma_f16_case<96, 96, 16, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<96, 96, 32, 1>;
      if (columns == 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<96, 96, 64, 1>;
      break;
    case 112:
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<112, 112, 8, 1>;
      if (columns == 16) return &ggml_cuda_flash_attn_ext_mma_f16_case<112, 112, 16, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<112, 112, 32, 1>;
      if (columns == 64) return &ggml_cuda_flash_attn_ext_mma_f16_case<112, 112, 64, 1>;
      break;
    case 192:
      if (value == 192 && columns == 8)
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 192, 8, 1>;
      if (value == 192 && columns == 32)
        return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 192, 32, 1>;
      if (columns == 8) return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 8, 1>;
      if (columns == 32) return &ggml_cuda_flash_attn_ext_mma_f16_case<192, 128, 32, 1>;
      break;
    case 128:
      return FlashAttnMmaCase128(columns);
    case 256:
      if (value == 256 && columns == 32)
        return &ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 32, 1>;
      if (value == 256 && columns == 64)
        return &ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 64, 1>;
      break;
  }
  return nullptr;
}
}  // namespace llmp::kernels::ggml::detail
