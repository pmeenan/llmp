// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "humming_screen.h"
#include "kernels/decode/products.h"
#include "kernels/ggml/moe_cutlass.h"
#include "kernels/reference/decode.h"

#define HUMMING_USE_UMMA_PIPELINE 0
#define HUMMING_USE_NATIVE_LDMATRIX_DEQUANT 0
#define HUMMING_BLOCK_SHAPE_M 128
#define HUMMING_BLOCK_SHAPE_N 128
#define HUMMING_BLOCK_SHAPE_K 128
#define HUMMING_IS_GROUPED_GEMM 1
#define HUMMING_IS_GROUPED_CONTIGUOUS_GEMM 1
#define HUMMING_HAS_INPUT_SCALE 1
#define HUMMING_INPUT_SCALE_GROUP_SIZE 16
#define HUMMING_IS_GROUP_INPUT_SCALE 1
#define HUMMING_WEIGHT_SCALE_GROUP_SIZE 16
#define HUMMING_IS_GROUP_WEIGHT_SCALE 1
#define HUMMING_USE_BLOCK_SCALED_MMA 1
#define HUMMING_MMA_TYPE_ID 3
#define HUMMING_SMEM_REUSE_MODE_ID 2
#define HUMMING_NUM_EXPERTS 512

#include <humming/kernel/humming.cuh>
#include <humming/utils/storage.cuh>

namespace case1 {
class MmaOpClass {
 public:
  using ElementB = FloatingPointType<4, 2, 1>;
  static constexpr MmaType kMmaType = MmaType::MXMMA;
  using MmaShape = Shape<16, 8, 64>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kScaleVec = 4;
  static constexpr uint32_t kATypeBits = 4;
  static constexpr uint32_t kBTypeBits = 4;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr uint32_t kSFTypeBits = 8;
  static constexpr bool kSFIsE4M3 = true;
  static constexpr bool kNativeMixed = false;

  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[2];
  using CRegisters = float[4];
  using DRegisters = float[4];

  CUDA_INLINE
  static void fma(uint32_t* a, uint32_t* b, uint32_t sfa, uint32_t sfb, float* c, float* d,
                  uint32_t byte_id_a, uint32_t thread_id_a, uint32_t byte_id_b,
                  uint32_t thread_id_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]), "r"(sfa), "h"((uint16_t)byte_id_a), "h"((uint16_t)thread_id_a),
          "r"(sfb), "h"((uint16_t)byte_id_b), "h"((uint16_t)thread_id_b));
  };
};

class LayerConfig {
 public:
  static constexpr auto kSmVersion = 121u;
  static constexpr auto kShapeN = 1280u;
  static constexpr auto kShapeK = 2560u;
  static constexpr auto kWeightShapeN = kShapeN;
  static constexpr auto kWeightShapeK = kShapeK;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 512u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kInputScaleGroupSize = 16u;
  static constexpr auto kWeightScaleGroupSize = 16u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = false;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = false;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = false;
  static constexpr auto kHasInputScale = true;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = true;
  static constexpr auto kIsTokenInputScale = false;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = true;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = false;
  static constexpr auto kUseBlockScaledMma = true;
  static constexpr auto kMmaScaleGroupSize = 16u;
};

class ComputeConfig {
 public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kGemmType = GemmType::GROUPED_CONTIGUOUS;
  static constexpr auto kGemmTypeId = 2u;
  static constexpr auto kIsIndexedGemm = false;
  static constexpr auto kIsGroupedGemm = true;
  static constexpr auto kIsGroupedContiguousGemm = true;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
 public:
  static constexpr auto kMmaType = MmaType::MXMMA;
  static constexpr auto kUseStreamK = false;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = false;
  static constexpr auto kNumStages = 2u;
  static constexpr auto kProducerStageUnroll = 2u;
  static constexpr auto kConsumerStageUnroll = 2u;
  static constexpr auto kNumCtasPerSm = 1u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = false;
  static constexpr auto kMmaTypeId = 3u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr auto kNumThreads = 256u;
  static constexpr auto kNumMathThreads = 256u;
  static constexpr auto kNumLoadThreads = 256u;
  static constexpr auto kSmemReuseModeId = 2u;
};

using SharedStorageType =
    SharedStorage<MmaOpClass, Shape<128, 128, 128>, Shape<64, 32, 128>, FloatingPointType<4, 2, 1>,
                  FloatingPointType<4, 2, 1>, FloatingPointType<8, 4, 3>, LayerConfig,
                  ComputeConfig, TuningConfig>;

}  // namespace case1

namespace case2a {
class MmaOpClass {
 public:
  using ElementB = FloatingPointType<4, 2, 1>;
  static constexpr MmaType kMmaType = MmaType::MXMMA;
  using MmaShape = Shape<16, 8, 32>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kScaleVec = 1;
  static constexpr uint32_t kATypeBits = 8;
  static constexpr uint32_t kBTypeBits = 4;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr uint32_t kSFTypeBits = 8;
  static constexpr bool kSFIsE4M3 = false;
  static constexpr bool kNativeMixed = true;

  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[2];
  using CRegisters = float[4];
  using DRegisters = float[4];

  CUDA_INLINE
  static void fma(uint32_t* a, uint32_t* b, uint32_t sfa, uint32_t sfb, float* c, float* d,
                  uint32_t byte_id_a, uint32_t thread_id_a, uint32_t byte_id_b,
                  uint32_t thread_id_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]), "r"(sfa), "h"((uint16_t)byte_id_a), "h"((uint16_t)thread_id_a),
          "r"(sfb), "h"((uint16_t)byte_id_b), "h"((uint16_t)thread_id_b));
  };
};

class LayerConfig {
 public:
  static constexpr auto kSmVersion = 121u;
  static constexpr auto kShapeN = 1024u;
  static constexpr auto kShapeK = 2048u;
  static constexpr auto kWeightShapeN = kShapeN;
  static constexpr auto kWeightShapeK = kShapeK;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 64u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kInputScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = false;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = false;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = false;
  static constexpr auto kHasInputScale = true;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = true;
  static constexpr auto kIsTokenInputScale = false;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = false;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = false;
  static constexpr auto kUseBlockScaledMma = true;
  static constexpr auto kMmaScaleGroupSize = 32u;
};

class ComputeConfig {
 public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kGemmType = GemmType::GROUPED_CONTIGUOUS;
  static constexpr auto kGemmTypeId = 2u;
  static constexpr auto kIsIndexedGemm = false;
  static constexpr auto kIsGroupedGemm = true;
  static constexpr auto kIsGroupedContiguousGemm = true;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
 public:
  static constexpr auto kMmaType = MmaType::MXMMA;
  static constexpr auto kUseStreamK = false;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = false;
  static constexpr auto kNumStages = 2u;
  static constexpr auto kProducerStageUnroll = 2u;
  static constexpr auto kConsumerStageUnroll = 2u;
  static constexpr auto kNumCtasPerSm = 1u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = false;
  static constexpr auto kMmaTypeId = 3u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr auto kNumThreads = 256u;
  static constexpr auto kNumMathThreads = 256u;
  static constexpr auto kNumLoadThreads = 256u;
  static constexpr auto kSmemReuseModeId = 2u;
};

using SharedStorageType =
    SharedStorage<MmaOpClass, Shape<128, 128, 64>, Shape<64, 32, 64>, FloatingPointType<8, 4, 3>,
                  FloatingPointType<4, 2, 1>, FloatingPointType<8, 8, 0>, LayerConfig,
                  ComputeConfig, TuningConfig>;

}  // namespace case2a

namespace case2b {
class MmaOpClass {
 public:
  using ElementB = FloatingPointType<4, 2, 1>;
  static constexpr MmaType kMmaType = MmaType::MXMMA;
  using MmaShape = Shape<16, 8, 64>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kScaleVec = 2;
  static constexpr uint32_t kATypeBits = 4;
  static constexpr uint32_t kBTypeBits = 4;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr uint32_t kSFTypeBits = 8;
  static constexpr bool kSFIsE4M3 = false;
  static constexpr bool kNativeMixed = false;

  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[2];
  using CRegisters = float[4];
  using DRegisters = float[4];

  CUDA_INLINE
  static void fma(uint32_t* a, uint32_t* b, uint32_t sfa, uint32_t sfb, float* c, float* d,
                  uint32_t byte_id_a, uint32_t thread_id_a, uint32_t byte_id_b,
                  uint32_t thread_id_b) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1."
        "f32.ue8m0 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, "
        "{%17}, {%18, %19};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]),
          "f"(c[2]), "f"(c[3]), "r"(sfa), "h"((uint16_t)byte_id_a), "h"((uint16_t)thread_id_a),
          "r"(sfb), "h"((uint16_t)byte_id_b), "h"((uint16_t)thread_id_b));
  };
};

class LayerConfig {
 public:
  static constexpr auto kSmVersion = 121u;
  static constexpr auto kShapeN = 1024u;
  static constexpr auto kShapeK = 2048u;
  static constexpr auto kWeightShapeN = kShapeN;
  static constexpr auto kWeightShapeK = kShapeK;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 64u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::DynamicGroup;
  static constexpr auto kInputScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSize = 32u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = false;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = false;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = false;
  static constexpr auto kHasInputScale = true;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = true;
  static constexpr auto kIsTokenInputScale = false;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = true;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = false;
  static constexpr auto kUseBlockScaledMma = true;
  static constexpr auto kMmaScaleGroupSize = 32u;
};

class ComputeConfig {
 public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kGemmType = GemmType::GROUPED_CONTIGUOUS;
  static constexpr auto kGemmTypeId = 2u;
  static constexpr auto kIsIndexedGemm = false;
  static constexpr auto kIsGroupedGemm = true;
  static constexpr auto kIsGroupedContiguousGemm = true;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
 public:
  static constexpr auto kMmaType = MmaType::MXMMA;
  static constexpr auto kUseStreamK = false;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = false;
  static constexpr auto kNumStages = 2u;
  static constexpr auto kProducerStageUnroll = 2u;
  static constexpr auto kConsumerStageUnroll = 2u;
  static constexpr auto kNumCtasPerSm = 1u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = false;
  static constexpr auto kMmaTypeId = 3u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr auto kNumThreads = 256u;
  static constexpr auto kNumMathThreads = 256u;
  static constexpr auto kNumLoadThreads = 256u;
  static constexpr auto kSmemReuseModeId = 2u;
};

using SharedStorageType =
    SharedStorage<MmaOpClass, Shape<128, 128, 128>, Shape<64, 32, 128>, FloatingPointType<4, 2, 1>,
                  FloatingPointType<4, 2, 1>, FloatingPointType<8, 8, 0>, LayerConfig,
                  ComputeConfig, TuningConfig>;

}  // namespace case2b

namespace case3 {
class MmaOpClass {
 public:
  using ElementB = FloatingPointType<16, 8, 7>;
  static constexpr MmaType kMmaType = MmaType::MMA;
  using MmaShape = Shape<16, 8, 16>;

  using ValTypeC = float;
  using ValTypeD = float;

  static constexpr uint32_t kATypeBits = 16;
  static constexpr uint32_t kBTypeBits = 16;
  static constexpr uint32_t kCTypeBits = 32;
  static constexpr uint32_t kDTypeBits = 32;
  static constexpr bool kNativeMixed = false;

  using ARegisters = uint32_t[4];
  using BRegisters = uint32_t[2];
  using CRegisters = float[4];
  using DRegisters = float[4];

  CUDA_INLINE
  static void fma(uint32_t* a, uint32_t* b, float* c, float* d) {
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  };
};

class LayerConfig {
 public:
  static constexpr auto kSmVersion = 121u;
  static constexpr auto kShapeN = 1280u;
  static constexpr auto kShapeK = 2560u;
  static constexpr auto kWeightShapeN = kShapeN;
  static constexpr auto kWeightShapeK = kShapeK;
  static constexpr auto kPadShapeN = 0u;
  static constexpr auto kPadShapeK = 0u;
  static constexpr auto kNumExperts = 512u;
  static constexpr auto kInputQuantMode = InputQuantizationMode::Disabled;
  static constexpr auto kInputScaleGroupSize = 0u;
  static constexpr auto kWeightScaleGroupSize = 16u;
  static constexpr auto kWeightScaleGroupSizeN = 0u;
  static constexpr auto kWeightScaleType = WeightScaleType::GROUP;
  static constexpr auto kWeightScale2Type = WeightScale2Type::NONE;
  static constexpr auto kUseIntWeightScale = false;
  static constexpr auto kUseFusedE8m0Scale = false;
  static constexpr auto kHasZeroPoint = false;
  static constexpr auto kIsFpZeroPoint = false;
  static constexpr auto kHasBias = false;
  static constexpr auto kUsePackedKLayout = false;
  static constexpr auto kIsChannelWeightScale = false;
  static constexpr auto kIsBlockWeightScale = false;
  static constexpr auto kIsGroupWeightScale = true;
  static constexpr auto kIsTensorWeightScale = false;
  static constexpr auto kIsChannelWeightScale2 = false;
  static constexpr auto kIsTensorWeightScale2 = false;
  static constexpr auto kHasChannelWeightScale = false;
  static constexpr auto kHasTensorWeightScale = false;
  static constexpr auto kHasInputScale = false;
  static constexpr auto kHasInputScale2 = false;
  static constexpr auto kIsGroupInputScale = false;
  static constexpr auto kIsTokenInputScale = false;
  static constexpr auto kIsTensorInputScale = false;
  static constexpr auto kIsTokenInputScale2 = false;
  static constexpr auto kIsTensorInputScale2 = false;
  static constexpr auto kUseRawWeight = false;
  static constexpr auto kUseFlatWeight = false;
  static constexpr auto kUseLdmatrixDequant = false;
  static constexpr auto kUseNativeDequant = true;
  static constexpr auto kUseBlockScaledMma = false;
  static constexpr auto kMmaScaleGroupSize = 16u;
};

class ComputeConfig {
 public:
  static constexpr auto kUseF16Accum = false;
  static constexpr auto kUseBatchInvariant = false;
  static constexpr auto kUseMMajorInputScale = false;
  static constexpr auto kGemmType = GemmType::GROUPED_CONTIGUOUS;
  static constexpr auto kGemmTypeId = 2u;
  static constexpr auto kIsIndexedGemm = false;
  static constexpr auto kIsGroupedGemm = true;
  static constexpr auto kIsGroupedContiguousGemm = true;
  static constexpr auto kIsGroupedMaskedGemm = false;
};

class TuningConfig {
 public:
  static constexpr auto kMmaType = MmaType::MMA;
  static constexpr auto kUseStreamK = false;
  static constexpr auto kWgmmaUseLateAS = false;
  static constexpr auto kWgmmaSplitIssueWait = false;
  static constexpr auto kNumStages = 2u;
  static constexpr auto kProducerStageUnroll = 2u;
  static constexpr auto kConsumerStageUnroll = 2u;
  static constexpr auto kNumCtasPerSm = 1u;
  static constexpr auto kUmmaNumDequantWarpgroups = 1u;
  static constexpr auto kUmmaCtaGroupSize = 1u;
  static constexpr auto kOutputChunkRows = 0u;
  static constexpr auto kUseWarpSpec = false;
  static constexpr auto kUseTma = false;
  static constexpr auto kUseTmaA = false;
  static constexpr auto kUseTmaAS = false;
  static constexpr auto kUseTmaAS2 = false;
  static constexpr auto kUseTmaB = false;
  static constexpr auto kUseTmaC = false;
  static constexpr auto kUseTmaBS = false;
  static constexpr auto kUseTmaBS2 = false;
  static constexpr auto kUseTmaBZP = false;
  static constexpr auto kUseTmaBias = false;
  static constexpr auto kSmemReuseMode = SmemReuseMode::ALL_STAGES;
  static constexpr auto kMultiCastSizeA = 1u;
  static constexpr auto kMultiCastSizeB = 1u;
  static constexpr auto kUsePdl = false;
  static constexpr auto kRasterGroupM = 1u;
  static constexpr auto kEvictWeightsFirst = false;
  static constexpr auto kMmaTypeId = 0u;
  static constexpr auto kUseUmmaSs = false;
  static constexpr auto kNumThreads = 256u;
  static constexpr auto kNumMathThreads = 256u;
  static constexpr auto kNumLoadThreads = 256u;
  static constexpr auto kSmemReuseModeId = 2u;
};

using SharedStorageType =
    SharedStorage<MmaOpClass, Shape<128, 128, 64>, Shape<64, 32, 64>, FloatingPointType<16, 8, 7>,
                  FloatingPointType<4, 2, 1>, FloatingPointType<8, 4, 3>, LayerConfig,
                  ComputeConfig, TuningConfig>;

}  // namespace case3

namespace llmp::bench::humming {
namespace {

// Helpers for CPU numerical verification
inline float FloatToBf16ToFloat(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const std::uint32_t rounding = 0x7FFFU + ((u >> 16U) & 1U);
  u += rounding;
  u &= 0xFFFF0000U;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

inline std::uint8_t GetNibble(std::uint8_t byte, int index) {
  return static_cast<std::uint8_t>((index == 0) ? (byte & 0x0FU) : ((byte >> 4U) & 0x0FU));
}

inline std::uint8_t PackNibbles(std::uint8_t low, std::uint8_t high) {
  return static_cast<std::uint8_t>((static_cast<unsigned int>(low) & 0x0FU) |
                                   ((static_cast<unsigned int>(high) & 0x0FU) << 4U));
}

float E2m1ToF32Local(std::uint8_t code) {
  constexpr std::array<float, 8> kValues = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kValues[code & 7U];
  return (code & 8U) != 0 ? -v : v;
}

float E4m3ToF32Local(std::uint8_t bits) {
  const float sign = (bits & 0x80U) != 0 ? -1.0f : 1.0f;
  const auto exponent = (bits >> 3U) & 0x0FU;
  const auto mantissa = bits & 0x07U;
  if (exponent == 0) {
    return sign * std::ldexp(static_cast<float>(mantissa), -9);
  }
  return sign * std::ldexp(static_cast<float>(8U + mantissa), static_cast<int>(exponent) - 10);
}

float E8m0ToF32Local(std::uint8_t bits) {
  if (bits == 0xFFU) {
    return 1.0f;
  }
  return std::ldexp(1.0f, static_cast<int>(bits) - 127);
}

NumericalResult EvaluateNumerical(const std::vector<float>& got, const std::vector<float>& ref) {
  NumericalResult result;
  if (got.empty() || got.size() != ref.size()) {
    result.passed = false;
    return result;
  }

  double max_err = 0.0;
  double dot = 0.0;
  double norm_got = 0.0;
  double norm_ref = 0.0;

  for (std::size_t i = 0; i < got.size(); ++i) {
    const float g = got[i];
    const float r = ref[i];

    if (std::isnan(g)) {
      result.nan_count++;
      continue;
    }
    if (std::isinf(g)) {
      result.inf_count++;
      continue;
    }

    const double diff = std::abs(static_cast<double>(g) - static_cast<double>(r));
    if (diff > max_err) {
      max_err = diff;
    }

    dot += static_cast<double>(g) * static_cast<double>(r);
    norm_got += static_cast<double>(g) * static_cast<double>(g);
    norm_ref += static_cast<double>(r) * static_cast<double>(r);
  }

  result.max_abs_err = max_err;
  const double denom = std::sqrt(norm_got) * std::sqrt(norm_ref);
  result.cosine_similarity = (denom > 1e-12) ? (dot / denom) : 1.0;
  result.passed = (result.max_abs_err <= 5e-2 && result.cosine_similarity >= 0.999 &&
                   result.nan_count == 0 && result.inf_count == 0);
  return result;
}

int GetSmCount() {
  int count = 144;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.multiProcessorCount > 0) {
    count = prop.multiProcessorCount;
  }
  return count;
}

void LaunchHummingCase1(const void* a, const void* b, void* c, const void* as, const void* bs,
                        const std::uint32_t* expert_layout, std::uint32_t shape_m, int num_sms,
                        cudaStream_t stream) {
  auto kernel = &::humming<case1::MmaOpClass, Shape<0, 1280, 2560>, Shape<128, 128, 128>,
                           Shape<64, 32, 128>, Shape<0, 0, 0>, FloatingPointType<4, 2, 1>,
                           FloatingPointType<4, 2, 1>, BFloat16, FloatingPointType<8, 4, 3>,
                           case1::LayerConfig, case1::ComputeConfig, case1::TuningConfig>;
  const std::uint32_t smem = static_cast<std::uint32_t>(sizeof(case1::SharedStorageType));
  cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  const auto cta_count = static_cast<unsigned int>(num_sms);
  kernel<<<cta_count, case1::TuningConfig::kNumThreads, smem, stream>>>(
      const_cast<void*>(a), const_cast<void*>(b), c, const_cast<void*>(as), nullptr,
      const_cast<void*>(bs), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, expert_layout,
      nullptr, nullptr, shape_m, 10, false);
}

void LaunchHummingCase2a(const void* a, const void* b, void* c, const void* as, const void* bs,
                         const std::uint32_t* expert_layout, std::uint32_t shape_m, int num_sms,
                         cudaStream_t stream) {
  auto kernel = &::humming<case2a::MmaOpClass, Shape<0, 1024, 2048>, Shape<128, 128, 64>,
                           Shape<64, 32, 64>, Shape<0, 0, 0>, FloatingPointType<8, 4, 3>,
                           FloatingPointType<4, 2, 1>, BFloat16, FloatingPointType<8, 8, 0>,
                           case2a::LayerConfig, case2a::ComputeConfig, case2a::TuningConfig>;
  const std::uint32_t smem = static_cast<std::uint32_t>(sizeof(case2a::SharedStorageType));
  cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  const auto cta_count = static_cast<unsigned int>(num_sms);
  kernel<<<cta_count, case2a::TuningConfig::kNumThreads, smem, stream>>>(
      const_cast<void*>(a), const_cast<void*>(b), c, const_cast<void*>(as), nullptr,
      const_cast<void*>(bs), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, expert_layout,
      nullptr, nullptr, shape_m, 8, false);
}

void LaunchHummingCase2b(const void* a, const void* b, void* c, const void* as, const void* bs,
                         const std::uint32_t* expert_layout, std::uint32_t shape_m, int num_sms,
                         cudaStream_t stream) {
  auto kernel = &::humming<case2b::MmaOpClass, Shape<0, 1024, 2048>, Shape<128, 128, 128>,
                           Shape<64, 32, 128>, Shape<0, 0, 0>, FloatingPointType<4, 2, 1>,
                           FloatingPointType<4, 2, 1>, BFloat16, FloatingPointType<8, 8, 0>,
                           case2b::LayerConfig, case2b::ComputeConfig, case2b::TuningConfig>;
  const std::uint32_t smem = static_cast<std::uint32_t>(sizeof(case2b::SharedStorageType));
  cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  const auto cta_count = static_cast<unsigned int>(num_sms);
  kernel<<<cta_count, case2b::TuningConfig::kNumThreads, smem, stream>>>(
      const_cast<void*>(a), const_cast<void*>(b), c, const_cast<void*>(as), nullptr,
      const_cast<void*>(bs), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, expert_layout,
      nullptr, nullptr, shape_m, 8, false);
}

void LaunchHummingCase3(const void* a, const void* b, void* c, const void* bs,
                        const std::uint32_t* expert_layout, std::uint32_t shape_m, int num_sms,
                        cudaStream_t stream) {
  auto kernel = &::humming<case3::MmaOpClass, Shape<0, 1280, 2560>, Shape<128, 128, 64>,
                           Shape<64, 32, 64>, Shape<0, 0, 0>, BFloat16, FloatingPointType<4, 2, 1>,
                           BFloat16, FloatingPointType<8, 4, 3>, case3::LayerConfig,
                           case3::ComputeConfig, case3::TuningConfig>;
  const std::uint32_t smem = static_cast<std::uint32_t>(sizeof(case3::SharedStorageType));
  cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  const auto cta_count = static_cast<unsigned int>(num_sms);
  kernel<<<cta_count, case3::TuningConfig::kNumThreads, smem, stream>>>(
      const_cast<void*>(a), const_cast<void*>(b), c, nullptr, nullptr, const_cast<void*>(bs),
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, expert_layout, nullptr, nullptr,
      shape_m, 10, false);
}

}  // namespace

NumericalResult VerifyCase1(int batch_tokens, cudaStream_t stream) {
  constexpr int kK = 2560;
  constexpr int kN = 1280;
  constexpr int kExperts = 512;
  const std::size_t total_m = static_cast<std::size_t>(batch_tokens) * 10U;
  std::vector<std::uint32_t> h_expert_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    const std::size_t count = (total_m / kExperts) + (e < (total_m % kExperts) ? 1 : 0);
    h_expert_layout[e + 1U] = static_cast<std::uint32_t>(h_expert_layout[e] + count);
  }

  // Unit-scale normalized operands
  std::vector<std::uint8_t> h_a_codes(total_m * (kK / 2U), 0x22);    // 1.0f in e2m1
  std::vector<std::uint8_t> h_a_scales(total_m * (kK / 16U), 0x38);  // 1.0f in e4m3
  std::vector<std::uint8_t> h_b_codes(
      static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U),
      0x22);  // 1.0f in e2m1
  std::vector<std::uint8_t> h_b_scales_transposed(
      static_cast<std::size_t>(kExperts) * (kK / 16U) * static_cast<std::size_t>(kN),
      0x38);  // 1.0f in e4m3

  // Allocate device memory
  void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_as = nullptr, *d_bs = nullptr,
       *d_layout = nullptr;
  cudaMalloc(&d_a, h_a_codes.size());
  cudaMalloc(&d_b, h_b_codes.size());
  cudaMalloc(&d_c, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t));
  cudaMalloc(&d_as, h_a_scales.size());
  cudaMalloc(&d_bs, h_b_scales_transposed.size());
  cudaMalloc(&d_layout, h_expert_layout.size() * sizeof(std::uint32_t));

  cudaMemcpyAsync(d_a, h_a_codes.data(), h_a_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_b, h_b_codes.data(), h_b_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_as, h_a_scales.data(), h_a_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_bs, h_b_scales_transposed.data(), h_b_scales_transposed.size(),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_layout, h_expert_layout.data(), h_expert_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_c, 0, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t), stream);

  const int sms = GetSmCount();
  LaunchHummingCase1(d_a, d_b, d_c, d_as, d_bs, static_cast<const std::uint32_t*>(d_layout),
                     static_cast<std::uint32_t>(total_m), sms, stream);
  cudaStreamSynchronize(stream);

  std::vector<std::uint16_t> h_c_bf16(total_m * static_cast<std::size_t>(kN));
  cudaMemcpy(h_c_bf16.data(), d_c, h_c_bf16.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_as);
  cudaFree(d_bs);
  cudaFree(d_layout);

  // Check numerical accuracy against CPU reference
  const std::size_t check_m = std::min(total_m, static_cast<std::size_t>(64));
  const std::size_t check_n = std::min(static_cast<std::size_t>(kN), static_cast<std::size_t>(64));
  std::vector<float> got(check_m * check_n);
  std::vector<float> ref(check_m * check_n);

  for (std::size_t m = 0; m < check_m; ++m) {
    for (std::size_t n = 0; n < check_n; ++n) {
      got[m * check_n + n] =
          FloatToBf16ToFloat(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              &h_c_bf16[m * static_cast<std::size_t>(kN) + n])));
      ref[m * check_n + n] = FloatToBf16ToFloat(1.0f * 1.0f * static_cast<float>(kK));
    }
  }

  return EvaluateNumerical(got, ref);
}

NumericalResult VerifyCase2a(int rows, cudaStream_t stream) {
  constexpr int kK = 2048;
  constexpr int kN = 1024;
  constexpr int kExperts = 64;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 8U;
  const std::size_t tokens_per_expert =
      std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts));

  std::vector<std::uint32_t> h_expert_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_expert_layout[e + 1U] =
        std::min(static_cast<std::uint32_t>(total_m),
                 static_cast<std::uint32_t>(h_expert_layout[e] + tokens_per_expert));
  }
  h_expert_layout[kExperts] = static_cast<std::uint32_t>(total_m);

  std::vector<std::uint8_t> h_a_codes(total_m * static_cast<std::size_t>(kK), 0x38);
  std::vector<std::uint8_t> h_a_scales(total_m * (kK / 32U), 127);
  std::vector<std::uint8_t> h_b_codes(
      static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U), 0x22);
  std::vector<std::uint8_t> h_b_scales(
      static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN), 127);

  void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_as = nullptr, *d_bs = nullptr,
       *d_layout = nullptr;
  cudaMalloc(&d_a, h_a_codes.size());
  cudaMalloc(&d_b, h_b_codes.size());
  cudaMalloc(&d_c, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t));
  cudaMalloc(&d_as, h_a_scales.size());
  cudaMalloc(&d_bs, h_b_scales.size());
  cudaMalloc(&d_layout, h_expert_layout.size() * sizeof(std::uint32_t));

  cudaMemcpyAsync(d_a, h_a_codes.data(), h_a_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_b, h_b_codes.data(), h_b_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_as, h_a_scales.data(), h_a_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_bs, h_b_scales.data(), h_b_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_layout, h_expert_layout.data(), h_expert_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_c, 0, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t), stream);

  const int sms = GetSmCount();
  LaunchHummingCase2a(d_a, d_b, d_c, d_as, d_bs, static_cast<const std::uint32_t*>(d_layout),
                      static_cast<std::uint32_t>(total_m), sms, stream);
  cudaStreamSynchronize(stream);

  std::vector<std::uint16_t> h_c_bf16(total_m * static_cast<std::size_t>(kN));
  cudaMemcpy(h_c_bf16.data(), d_c, h_c_bf16.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_as);
  cudaFree(d_bs);
  cudaFree(d_layout);

  const std::size_t check_m = std::min(total_m, static_cast<std::size_t>(16));
  const std::size_t check_n = std::min(static_cast<std::size_t>(kN), static_cast<std::size_t>(32));
  std::vector<float> got(check_m * check_n);
  std::vector<float> ref(check_m * check_n);
  for (std::size_t m = 0; m < check_m; ++m) {
    for (std::size_t n = 0; n < check_n; ++n) {
      got[m * check_n + n] =
          FloatToBf16ToFloat(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              &h_c_bf16[m * static_cast<std::size_t>(kN) + n])));
      ref[m * check_n + n] = FloatToBf16ToFloat(1.0f * 1.0f * static_cast<float>(kK));
    }
  }

  return EvaluateNumerical(got, ref);
}

NumericalResult VerifyCase2b(int rows, cudaStream_t stream) {
  constexpr int kK = 2048;
  constexpr int kN = 1024;
  constexpr int kExperts = 64;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 8U;
  const std::size_t tokens_per_expert =
      std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts));

  std::vector<std::uint32_t> h_expert_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_expert_layout[e + 1U] =
        std::min(static_cast<std::uint32_t>(total_m),
                 static_cast<std::uint32_t>(h_expert_layout[e] + tokens_per_expert));
  }
  h_expert_layout[kExperts] = static_cast<std::uint32_t>(total_m);

  std::vector<std::uint8_t> h_a_codes(total_m * (kK / 2U), 0x22);
  std::vector<std::uint8_t> h_a_scales(total_m * (kK / 32U), 127);
  std::vector<std::uint8_t> h_b_codes(
      static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U), 0x22);
  std::vector<std::uint8_t> h_b_scales(
      static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN), 127);

  void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_as = nullptr, *d_bs = nullptr,
       *d_layout = nullptr;
  cudaMalloc(&d_a, h_a_codes.size());
  cudaMalloc(&d_b, h_b_codes.size());
  cudaMalloc(&d_c, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t));
  cudaMalloc(&d_as, h_a_scales.size());
  cudaMalloc(&d_bs, h_b_scales.size());
  cudaMalloc(&d_layout, h_expert_layout.size() * sizeof(std::uint32_t));

  cudaMemcpyAsync(d_a, h_a_codes.data(), h_a_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_b, h_b_codes.data(), h_b_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_as, h_a_scales.data(), h_a_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_bs, h_b_scales.data(), h_b_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_layout, h_expert_layout.data(), h_expert_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_c, 0, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t), stream);

  const int sms = GetSmCount();
  LaunchHummingCase2b(d_a, d_b, d_c, d_as, d_bs, static_cast<const std::uint32_t*>(d_layout),
                      static_cast<std::uint32_t>(total_m), sms, stream);
  cudaStreamSynchronize(stream);

  std::vector<std::uint16_t> h_c_bf16(total_m * static_cast<std::size_t>(kN));
  cudaMemcpy(h_c_bf16.data(), d_c, h_c_bf16.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_as);
  cudaFree(d_bs);
  cudaFree(d_layout);

  const std::size_t check_m = std::min(total_m, static_cast<std::size_t>(16));
  const std::size_t check_n = std::min(static_cast<std::size_t>(kN), static_cast<std::size_t>(32));
  std::vector<float> got(check_m * check_n);
  std::vector<float> ref(check_m * check_n);
  for (std::size_t m = 0; m < check_m; ++m) {
    for (std::size_t n = 0; n < check_n; ++n) {
      got[m * check_n + n] =
          FloatToBf16ToFloat(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              &h_c_bf16[m * static_cast<std::size_t>(kN) + n])));
      ref[m * check_n + n] = FloatToBf16ToFloat(1.0f * 1.0f * static_cast<float>(kK));
    }
  }

  return EvaluateNumerical(got, ref);
}

NumericalResult VerifyCase3(int rows, cudaStream_t stream) {
  constexpr int kK = 2560;
  constexpr int kN = 1280;
  constexpr int kExperts = 512;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 10U;
  const std::size_t tokens_per_expert =
      std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts));

  std::vector<std::uint32_t> h_expert_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_expert_layout[e + 1U] =
        std::min(static_cast<std::uint32_t>(total_m),
                 static_cast<std::uint32_t>(h_expert_layout[e] + tokens_per_expert));
  }
  h_expert_layout[kExperts] = static_cast<std::uint32_t>(total_m);

  std::vector<std::uint16_t> h_a_bf16(total_m * static_cast<std::size_t>(kK),
                                      0x3F80);  // 1.0f in bf16
  std::vector<std::uint8_t> h_b_codes(
      static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U),
      0x22);  // 1.0f in e2m1
  std::vector<std::uint8_t> h_b_scales(
      static_cast<std::size_t>(kExperts) * (kK / 16U) * static_cast<std::size_t>(kN),
      0x38);  // 1.0f in e4m3

  void *d_a = nullptr, *d_b = nullptr, *d_c = nullptr, *d_bs = nullptr, *d_layout = nullptr;
  cudaMalloc(&d_a, h_a_bf16.size() * sizeof(std::uint16_t));
  cudaMalloc(&d_b, h_b_codes.size());
  cudaMalloc(&d_c, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t));
  cudaMalloc(&d_bs, h_b_scales.size());
  cudaMalloc(&d_layout, h_expert_layout.size() * sizeof(std::uint32_t));

  cudaMemcpyAsync(d_a, h_a_bf16.data(), h_a_bf16.size() * sizeof(std::uint16_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_b, h_b_codes.data(), h_b_codes.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_bs, h_b_scales.data(), h_b_scales.size(), cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_layout, h_expert_layout.data(), h_expert_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_c, 0, total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t), stream);

  const int sms = GetSmCount();
  LaunchHummingCase3(d_a, d_b, d_c, d_bs, static_cast<const std::uint32_t*>(d_layout),
                     static_cast<std::uint32_t>(total_m), sms, stream);
  cudaStreamSynchronize(stream);

  std::vector<std::uint16_t> h_c_bf16(total_m * static_cast<std::size_t>(kN));
  cudaMemcpy(h_c_bf16.data(), d_c, h_c_bf16.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);
  cudaFree(d_bs);
  cudaFree(d_layout);

  const std::size_t check_m = std::min(total_m, static_cast<std::size_t>(16));
  const std::size_t check_n = std::min(static_cast<std::size_t>(kN), static_cast<std::size_t>(32));
  std::vector<float> got(check_m * check_n);
  std::vector<float> ref(check_m * check_n);
  for (std::size_t m = 0; m < check_m; ++m) {
    for (std::size_t n = 0; n < check_n; ++n) {
      got[m * check_n + n] =
          FloatToBf16ToFloat(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              &h_c_bf16[m * static_cast<std::size_t>(kN) + n])));
      ref[m * check_n + n] = FloatToBf16ToFloat(1.0f * 1.0f * static_cast<float>(kK));
    }
  }

  return EvaluateNumerical(got, ref);
}

// -----------------------------------------------------------------------------
// Benchmark Timing Implementations with Cold-L2 Working Set Rotation
// -----------------------------------------------------------------------------
BenchmarkResult BenchmarkCase1(int batch_tokens, int warmup_iters, int bench_iters,
                               cudaStream_t stream) {
  constexpr int kK = 2560;
  constexpr int kN = 1280;
  constexpr int kExperts = 512;
  const std::size_t total_m = static_cast<std::size_t>(batch_tokens) * 10U;
  const std::size_t tokens_per_expert = total_m / static_cast<std::size_t>(kExperts);

  BenchmarkResult res;
  res.name = "NVFP4 W4A4 Grouped GEMM (Qwen3.8 Prefill)";
  res.m = static_cast<int>(total_m);
  res.n = kN;
  res.k = kK;
  res.experts = kExperts;
  res.top_k = 10;
  res.accuracy = VerifyCase1(batch_tokens, stream);

  std::vector<std::int32_t> h_offsets(kExperts + 1, 0);
  std::vector<std::int32_t> h_sf_rows(kExperts + 1, 0);
  std::vector<std::uint32_t> h_humming_layout(kExperts + 1, 0);

  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    const std::size_t count = (total_m / kExperts) + (e < (total_m % kExperts) ? 1 : 0);
    h_offsets[e + 1U] = static_cast<std::int32_t>(static_cast<std::size_t>(h_offsets[e]) + count);
    const std::size_t sf_count = ((count + 127U) / 128U) * 128U;
    h_sf_rows[e + 1U] =
        static_cast<std::int32_t>(static_cast<std::size_t>(h_sf_rows[e]) + sf_count);
    h_humming_layout[e + 1U] = static_cast<std::uint32_t>(h_offsets[e + 1U]);
  }

  // Setup cold-L2 working set rotation across 128 MiB pool
  // Total working set per iteration: inputs + scales + outputs
  // Note: CUTLASS SM120 grouped GEMM requires scales rounded up to 128 rows per expert
  const std::size_t a_size = total_m * (kK / 2U);
  const std::size_t as_size = static_cast<std::size_t>(h_sf_rows[kExperts]) * (kK / 16U);
  const std::size_t c_size = total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t);
  const std::size_t set_size = a_size + as_size + c_size;
  const std::size_t kPoolTargetBytes = 128ULL * 1024ULL * 1024ULL;
  const int num_slots =
      std::max(2, static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(set_size, 1024U)));

  void *d_a_pool = nullptr, *d_as_pool = nullptr, *d_c_pool = nullptr;
  cudaMalloc(&d_a_pool, static_cast<std::size_t>(num_slots) * a_size);
  cudaMalloc(&d_as_pool, static_cast<std::size_t>(num_slots) * as_size);
  cudaMalloc(&d_c_pool, static_cast<std::size_t>(num_slots) * c_size);

  void *d_weights = nullptr, *d_bs = nullptr;
  const std::size_t weights_size =
      static_cast<std::size_t>(kExperts) *
      (static_cast<std::size_t>(kN) * (kK / 2U) + static_cast<std::size_t>(kN) * (kK / 16U));
  cudaMalloc(&d_weights, weights_size);
  cudaMalloc(&d_bs, static_cast<std::size_t>(kExperts) * (kK / 16U) * static_cast<std::size_t>(kN));

  std::int32_t *d_offsets = nullptr, *d_sf_rows = nullptr;
  std::uint32_t* d_humming_layout = nullptr;
  cudaMalloc(&d_offsets, h_offsets.size() * sizeof(std::int32_t));
  cudaMalloc(&d_sf_rows, h_sf_rows.size() * sizeof(std::int32_t));
  cudaMalloc(&d_humming_layout, h_humming_layout.size() * sizeof(std::uint32_t));

  cudaMemcpyAsync(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(std::int32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_sf_rows, h_sf_rows.data(), h_sf_rows.size() * sizeof(std::int32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_humming_layout, h_humming_layout.data(),
                  h_humming_layout.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_a_pool, 0x22, static_cast<std::size_t>(num_slots) * a_size, stream);
  cudaMemsetAsync(d_as_pool, 0x38, static_cast<std::size_t>(num_slots) * as_size, stream);
  cudaMemsetAsync(d_weights, 0x22, weights_size, stream);
  cudaMemsetAsync(d_bs, 0x38,
                  static_cast<std::size_t>(kExperts) * (kK / 16U) * static_cast<std::size_t>(kN),
                  stream);

  const int sms = GetSmCount();
  const std::size_t scratch_bytes =
      kernels::ggml::moe::GroupedGemmScratch(static_cast<std::uint32_t>(kExperts), sms);
  void* d_cutlass_scratch = nullptr;
  cudaMalloc(&d_cutlass_scratch, scratch_bytes);

  // Setup CUTLASS gemm struct
  kernels::ggml::moe::GroupedGemm gemm;
  gemm.groups = kExperts;
  gemm.n = kN;
  gemm.k = kK;
  gemm.offsets = d_offsets;
  gemm.sf_rows = d_sf_rows;
  gemm.weights = d_weights;
  gemm.expert_stride = kN * (kK / 2) + kN * (kK / 16);
  gemm.codes_offset = 0;
  gemm.scales_offset = kN * (kK / 2);
  gemm.scratch = d_cutlass_scratch;

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Warmup
  for (int i = 0; i < warmup_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;
    LaunchHummingCase1(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_humming_layout,
                       static_cast<std::uint32_t>(total_m), sms, stream);
    gemm.a = a_ptr;
    gemm.a_scales = as_ptr;
    gemm.d = c_ptr;
    kernels::ggml::moe::RunGroupedGemm(gemm, sms, stream);
  }
  cudaStreamSynchronize(stream);

  // Measure Humming
  float humming_total_ms = 0.0f;
  for (int i = 0; i < bench_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;

    cudaEventRecord(start, stream);
    LaunchHummingCase1(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_humming_layout,
                       static_cast<std::uint32_t>(total_m), sms, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    humming_total_ms += ms;
  }

  // Measure Baseline (CUTLASS 79d)
  float baseline_total_ms = 0.0f;
  for (int i = 0; i < bench_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    gemm.a = static_cast<char*>(d_a_pool) + slot * a_size;
    gemm.a_scales = static_cast<char*>(d_as_pool) + slot * as_size;
    gemm.d = static_cast<char*>(d_c_pool) + slot * c_size;

    cudaEventRecord(start, stream);
    kernels::ggml::moe::RunGroupedGemm(gemm, sms, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    baseline_total_ms += ms;
  }

  res.humming_us =
      (static_cast<double>(humming_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
  res.baseline_us =
      (static_cast<double>(baseline_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
  res.baseline_measured = true;
  res.ratio = res.humming_us / res.baseline_us;
  res.speedup_pct = ((res.baseline_us - res.humming_us) / res.baseline_us) * 100.0;
  res.win_10_pct = (res.humming_us <= 0.90 * res.baseline_us);

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_a_pool);
  cudaFree(d_as_pool);
  cudaFree(d_c_pool);
  cudaFree(d_weights);
  cudaFree(d_bs);
  cudaFree(d_offsets);
  cudaFree(d_sf_rows);
  cudaFree(d_humming_layout);
  cudaFree(d_cutlass_scratch);

  return res;
}

BenchmarkResult BenchmarkCase2a(int rows, int warmup_iters, int bench_iters, cudaStream_t stream) {
  constexpr int kK = 2048;
  constexpr int kN = 1024;
  constexpr int kExperts = 64;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 8U;

  BenchmarkResult res;
  res.name = "MXFP4 W4A8 Products (DSpark Decode/Verify)";
  res.m = static_cast<int>(total_m);
  res.n = kN;
  res.k = kK;
  res.experts = kExperts;
  res.top_k = 8;
  res.accuracy = VerifyCase2a(rows, stream);

  const std::size_t a_size = total_m * static_cast<std::size_t>(kK);
  const std::size_t as_size = total_m * (kK / 32U);
  const std::size_t c_size = total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t);
  const std::size_t set_size = a_size + as_size + c_size;
  const std::size_t kPoolTargetBytes = 64ULL * 1024ULL * 1024ULL;
  const int num_slots =
      std::max(2, static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(set_size, 1024U)));

  void *d_a_pool = nullptr, *d_as_pool = nullptr, *d_c_pool = nullptr;
  cudaMalloc(&d_a_pool, static_cast<std::size_t>(num_slots) * a_size);
  cudaMalloc(&d_as_pool, static_cast<std::size_t>(num_slots) * as_size);
  cudaMalloc(&d_c_pool, static_cast<std::size_t>(num_slots) * c_size);

  void *d_weights = nullptr, *d_bs = nullptr;
  cudaMalloc(&d_weights,
             static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U));
  cudaMalloc(&d_bs, static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN));

  std::vector<std::uint32_t> h_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_layout[e + 1U] = std::min(
        static_cast<std::uint32_t>(total_m),
        static_cast<std::uint32_t>(
            h_layout[e] + std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts))));
  }
  h_layout[kExperts] = static_cast<std::uint32_t>(total_m);

  std::uint32_t* d_layout = nullptr;
  cudaMalloc(&d_layout, h_layout.size() * sizeof(std::uint32_t));
  cudaMemcpyAsync(d_layout, h_layout.data(), h_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_a_pool, 0x38, static_cast<std::size_t>(num_slots) * a_size, stream);
  cudaMemsetAsync(d_as_pool, 127, static_cast<std::size_t>(num_slots) * as_size, stream);
  cudaMemsetAsync(d_c_pool, 0, static_cast<std::size_t>(num_slots) * c_size, stream);
  cudaMemsetAsync(d_weights, 0x22,
                  static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U),
                  stream);
  cudaMemsetAsync(d_bs, 127,
                  static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN),
                  stream);

  const int sms = GetSmCount();
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Warmup
  for (int i = 0; i < warmup_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;
    LaunchHummingCase2a(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_layout,
                        static_cast<std::uint32_t>(total_m), sms, stream);
  }
  cudaStreamSynchronize(stream);

  float humming_total_ms = 0.0f;
  for (int i = 0; i < bench_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;

    cudaEventRecord(start, stream);
    LaunchHummingCase2a(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_layout,
                        static_cast<std::uint32_t>(total_m), sms, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    humming_total_ms += ms;
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_a_pool);
  cudaFree(d_as_pool);
  cudaFree(d_c_pool);
  cudaFree(d_weights);
  cudaFree(d_bs);
  cudaFree(d_layout);

  // Measure native GGML MXFP4 W4A8 baseline (GGML_PREC_F8 / MMVQ on GB10).
  const double baseline_us = MeasureGgmlMxfp4BaselineUs(rows, kK, kN, kExperts, 8, /*w4a4=*/false,
                                                        warmup_iters, bench_iters);
  res.humming_us =
      (static_cast<double>(humming_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
  if (baseline_us > 0.0) {
    res.baseline_us = baseline_us;
    res.baseline_measured = true;
    res.ratio = res.humming_us / res.baseline_us;
    res.speedup_pct = ((res.baseline_us - res.humming_us) / res.baseline_us) * 100.0;
    res.win_10_pct = (res.humming_us <= 0.90 * res.baseline_us);
  } else {
    res.baseline_us = 0.0;
    res.baseline_measured = false;
    res.ratio = 0.0;
    res.speedup_pct = 0.0;
    res.win_10_pct = false;
  }

  return res;
}

BenchmarkResult BenchmarkCase2b(int rows, int warmup_iters, int bench_iters, cudaStream_t stream) {
  constexpr int kK = 2048;
  constexpr int kN = 1024;
  constexpr int kExperts = 64;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 8U;

  BenchmarkResult res;
  res.name = "MXFP4 W4A4 Products (DSpark Decode/Verify)";
  res.m = static_cast<int>(total_m);
  res.n = kN;
  res.k = kK;
  res.experts = kExperts;
  res.top_k = 8;
  res.accuracy = VerifyCase2b(rows, stream);

  const std::size_t a_size = total_m * (kK / 2U);
  const std::size_t as_size = total_m * (kK / 32U);
  const std::size_t c_size = total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t);
  const std::size_t set_size = a_size + as_size + c_size;
  const std::size_t kPoolTargetBytes = 64ULL * 1024ULL * 1024ULL;
  const int num_slots =
      std::max(2, static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(set_size, 1024U)));

  void *d_a_pool = nullptr, *d_as_pool = nullptr, *d_c_pool = nullptr;
  cudaMalloc(&d_a_pool, static_cast<std::size_t>(num_slots) * a_size);
  cudaMalloc(&d_as_pool, static_cast<std::size_t>(num_slots) * as_size);
  cudaMalloc(&d_c_pool, static_cast<std::size_t>(num_slots) * c_size);

  void *d_weights = nullptr, *d_bs = nullptr;
  cudaMalloc(&d_weights,
             static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U));
  cudaMalloc(&d_bs, static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN));

  std::vector<std::uint32_t> h_layout(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_layout[e + 1U] = std::min(
        static_cast<std::uint32_t>(total_m),
        static_cast<std::uint32_t>(
            h_layout[e] + std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts))));
  }
  h_layout[kExperts] = static_cast<std::uint32_t>(total_m);

  std::uint32_t* d_layout = nullptr;
  cudaMalloc(&d_layout, h_layout.size() * sizeof(std::uint32_t));
  cudaMemcpyAsync(d_layout, h_layout.data(), h_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemsetAsync(d_a_pool, 0x22, static_cast<std::size_t>(num_slots) * a_size, stream);
  cudaMemsetAsync(d_as_pool, 127, static_cast<std::size_t>(num_slots) * as_size, stream);
  cudaMemsetAsync(d_c_pool, 0, static_cast<std::size_t>(num_slots) * c_size, stream);
  cudaMemsetAsync(d_weights, 0x22,
                  static_cast<std::size_t>(kExperts) * static_cast<std::size_t>(kN) * (kK / 2U),
                  stream);
  cudaMemsetAsync(d_bs, 127,
                  static_cast<std::size_t>(kExperts) * (kK / 32U) * static_cast<std::size_t>(kN),
                  stream);

  const int sms = GetSmCount();
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Warmup
  for (int i = 0; i < warmup_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;
    LaunchHummingCase2b(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_layout,
                        static_cast<std::uint32_t>(total_m), sms, stream);
  }
  cudaStreamSynchronize(stream);

  float humming_total_ms = 0.0f;
  for (int i = 0; i < bench_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* as_ptr = static_cast<char*>(d_as_pool) + slot * as_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;

    cudaEventRecord(start, stream);
    LaunchHummingCase2b(a_ptr, d_weights, c_ptr, as_ptr, d_bs, d_layout,
                        static_cast<std::uint32_t>(total_m), sms, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    humming_total_ms += ms;
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_a_pool);
  cudaFree(d_as_pool);
  cudaFree(d_c_pool);
  cudaFree(d_weights);
  cudaFree(d_bs);
  cudaFree(d_layout);

  // Measure native GGML MXFP4 W4A4 baseline (GGML_PREC_Q4 / MMVQ on GB10).
  const double baseline_us = MeasureGgmlMxfp4BaselineUs(rows, kK, kN, kExperts, 8, /*w4a4=*/true,
                                                        warmup_iters, bench_iters);
  res.humming_us =
      (static_cast<double>(humming_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
  if (baseline_us > 0.0) {
    res.baseline_us = baseline_us;
    res.baseline_measured = true;
    res.ratio = res.humming_us / res.baseline_us;
    res.speedup_pct = ((res.baseline_us - res.humming_us) / res.baseline_us) * 100.0;
    res.win_10_pct = (res.humming_us <= 0.90 * res.baseline_us);
  } else {
    res.baseline_us = 0.0;
    res.baseline_measured = false;
    res.ratio = 0.0;
    res.speedup_pct = 0.0;
    res.win_10_pct = false;
  }

  return res;
}

BenchmarkResult BenchmarkCase3(int rows, int warmup_iters, int bench_iters, cudaStream_t stream) {
  constexpr int kK = 2560;
  constexpr int kN = 1280;
  constexpr int kExperts = 512;
  const std::size_t total_m = static_cast<std::size_t>(rows) * 10U;

  BenchmarkResult res;
  res.name = "W4A16 Grouped Decode (Against scale_atoms)";
  res.m = static_cast<int>(total_m);
  res.n = kN;
  res.k = kK;
  res.experts = kExperts;
  res.top_k = 10;
  res.accuracy = VerifyCase3(rows, stream);

  const std::size_t a_size = total_m * static_cast<std::size_t>(kK) * sizeof(std::uint16_t);
  const std::size_t c_size = total_m * static_cast<std::size_t>(kN) * sizeof(std::uint16_t);
  const std::size_t set_size = a_size + c_size;
  const std::size_t kPoolTargetBytes = 64ULL * 1024ULL * 1024ULL;
  const int num_slots =
      std::max(2, static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(set_size, 1024U)));

  void *d_a_pool = nullptr, *d_c_pool = nullptr;
  cudaMalloc(&d_a_pool, static_cast<std::size_t>(num_slots) * a_size);
  cudaMalloc(&d_c_pool, static_cast<std::size_t>(num_slots) * c_size);

  const std::size_t expert_codes_bytes = static_cast<std::size_t>(kN) * (kK / 2U);
  const std::size_t expert_scales_bytes = (kK / 16U) * static_cast<std::size_t>(kN);
  void *d_weights = nullptr, *d_bs = nullptr;
  cudaMalloc(&d_weights, static_cast<std::size_t>(kExperts) * expert_codes_bytes);
  cudaMalloc(&d_bs, static_cast<std::size_t>(kExperts) * expert_scales_bytes);

  std::vector<std::uint32_t> h_layout(kExperts + 1, 0);
  std::vector<std::int32_t> h_offsets(kExperts + 1, 0);
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    h_layout[e + 1U] = std::min(
        static_cast<std::uint32_t>(total_m),
        static_cast<std::uint32_t>(
            h_layout[e] + std::max<std::size_t>(1U, total_m / static_cast<std::size_t>(kExperts))));
    h_offsets[e + 1U] = static_cast<std::int32_t>(h_layout[e + 1U]);
  }
  h_layout[kExperts] = static_cast<std::uint32_t>(total_m);
  h_offsets[kExperts] = static_cast<std::int32_t>(total_m);

  std::vector<std::int32_t> h_pair_idx(total_m);
  std::iota(h_pair_idx.begin(), h_pair_idx.end(), 0);

  std::vector<std::uint16_t> h_a_ones(total_m * static_cast<std::size_t>(kK), 0x3F80);
  for (int s = 0; s < num_slots; ++s) {
    cudaMemcpyAsync(static_cast<char*>(d_a_pool) + static_cast<std::size_t>(s) * a_size,
                    h_a_ones.data(), a_size, cudaMemcpyHostToDevice, stream);
  }
  cudaMemsetAsync(d_c_pool, 0, static_cast<std::size_t>(num_slots) * c_size, stream);
  cudaMemsetAsync(d_weights, 0x22, static_cast<std::size_t>(kExperts) * expert_codes_bytes, stream);
  cudaMemsetAsync(d_bs, 0x38, static_cast<std::size_t>(kExperts) * expert_scales_bytes, stream);

  std::uint32_t* d_layout = nullptr;
  std::int32_t* d_offsets = nullptr;
  std::int32_t* d_pair_idx = nullptr;
  cudaMalloc(&d_layout, h_layout.size() * sizeof(std::uint32_t));
  cudaMalloc(&d_offsets, h_offsets.size() * sizeof(std::int32_t));
  cudaMalloc(&d_pair_idx, h_pair_idx.size() * sizeof(std::int32_t));
  cudaMemcpyAsync(d_layout, h_layout.data(), h_layout.size() * sizeof(std::uint32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_offsets, h_offsets.data(), h_offsets.size() * sizeof(std::int32_t),
                  cudaMemcpyHostToDevice, stream);
  cudaMemcpyAsync(d_pair_idx, h_pair_idx.data(), h_pair_idx.size() * sizeof(std::int32_t),
                  cudaMemcpyHostToDevice, stream);

  // Build native llmp.decode.grouped.nvfp4.scale_atoms operands.
  format::TensorFormat nvfp4_format{};
  nvfp4_format.encoding = format::Encoding::kNvfp4;
  nvfp4_format.layout = format::Layout::kScaleAtoms;
  nvfp4_format.shape =
      format::ShapeOf(std::array{static_cast<std::uint64_t>(kK), static_cast<std::uint64_t>(kN)})
          .value();
  nvfp4_format.stacked = 1;

  std::vector<kernels::decode::Operand> h_operands;
  h_operands.reserve(static_cast<std::size_t>(kExperts));
  bool operands_ok = true;
  for (std::size_t e = 0; e < static_cast<std::size_t>(kExperts); ++e) {
    const std::array<kernels::decode::DevicePart, 2> parts = {
        {{format::PartRole::kCodes, static_cast<const char*>(d_weights) + e * expert_codes_bytes,
          expert_codes_bytes},
         {format::PartRole::kBlockScales, static_cast<const char*>(d_bs) + e * expert_scales_bytes,
          expert_scales_bytes}}};
    auto op = kernels::decode::OperandOf({.format = nvfp4_format, .parts = parts});
    if (!op) {
      std::cerr << "Case 3 baseline: OperandOf failed: " << op.error() << "\n";
      operands_ok = false;
      break;
    }
    h_operands.push_back(*op);
  }

  kernels::decode::Operand* d_operands = nullptr;
  if (operands_ok) {
    cudaMalloc(&d_operands, h_operands.size() * sizeof(kernels::decode::Operand));
    cudaMemcpyAsync(d_operands, h_operands.data(),
                    h_operands.size() * sizeof(kernels::decode::Operand), cudaMemcpyHostToDevice,
                    stream);
  }

  // Native llmp.decode.grouped.nvfp4.scale_atoms decode path takes F32 inputs/outputs.
  const std::size_t x_f32_size = total_m * static_cast<std::size_t>(kK) * sizeof(float);
  const std::size_t y_f32_size = total_m * static_cast<std::size_t>(kN) * sizeof(float);
  const int f32_slots = std::max(
      2,
      static_cast<int>(kPoolTargetBytes / std::max<std::size_t>(x_f32_size + y_f32_size, 1024U)));
  float* d_x_f32_pool = nullptr;
  float* d_y_f32_pool = nullptr;
  cudaMalloc(&d_x_f32_pool, static_cast<std::size_t>(f32_slots) * x_f32_size);
  cudaMalloc(&d_y_f32_pool, static_cast<std::size_t>(f32_slots) * y_f32_size);
  std::vector<float> h_x_f32_ones(total_m * static_cast<std::size_t>(kK), 1.0f);
  for (int s = 0; s < f32_slots; ++s) {
    cudaMemcpyAsync(
        reinterpret_cast<char*>(d_x_f32_pool) + static_cast<std::size_t>(s) * x_f32_size,
        h_x_f32_ones.data(), x_f32_size, cudaMemcpyHostToDevice, stream);
  }
  cudaMemsetAsync(d_y_f32_pool, 0, static_cast<std::size_t>(f32_slots) * y_f32_size, stream);

  kernels::decode::GroupedProduct gp{};
  gp.format = nvfp4_format;
  gp.experts = d_operands;
  gp.experts_count = static_cast<std::uint64_t>(kExperts);
  gp.first = 0;
  gp.outputs = static_cast<std::uint64_t>(kN);
  gp.offsets = d_offsets;
  gp.pair_rows = d_pair_idx;
  gp.pair_out = d_pair_idx;
  gp.pairs = total_m;
  gp.x_rows = total_m;
  gp.x_stride = static_cast<std::uint64_t>(kK);
  gp.y_rows = total_m;
  gp.y_stride = static_cast<std::uint64_t>(kN);
  gp.rows_hint = std::max<std::uint64_t>(1U, total_m / static_cast<std::uint64_t>(kExperts));
  gp.by_rows = true;

  const int sms = GetSmCount();
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Warmup
  bool baseline_ok = operands_ok;
  for (int i = 0; i < warmup_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;
    LaunchHummingCase3(a_ptr, d_weights, c_ptr, d_bs, d_layout, static_cast<std::uint32_t>(total_m),
                       sms, stream);
    if (baseline_ok) {
      const std::size_t fslot = static_cast<std::size_t>(i % f32_slots);
      gp.x = reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_x_f32_pool) +
                                            fslot * x_f32_size);
      gp.y = reinterpret_cast<float*>(reinterpret_cast<char*>(d_y_f32_pool) + fslot * y_f32_size);
      if (auto st = kernels::decode::RunGrouped(gp, stream); !st) {
        std::cerr << "Case 3 baseline: RunGrouped failed: " << st.error() << "\n";
        baseline_ok = false;
      }
    }
  }
  cudaStreamSynchronize(stream);

  float humming_total_ms = 0.0f;
  for (int i = 0; i < bench_iters; ++i) {
    const std::size_t slot = static_cast<std::size_t>(i % num_slots);
    void* a_ptr = static_cast<char*>(d_a_pool) + slot * a_size;
    void* c_ptr = static_cast<char*>(d_c_pool) + slot * c_size;

    cudaEventRecord(start, stream);
    LaunchHummingCase3(a_ptr, d_weights, c_ptr, d_bs, d_layout, static_cast<std::uint32_t>(total_m),
                       sms, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    humming_total_ms += ms;
  }

  float baseline_total_ms = 0.0f;
  if (baseline_ok) {
    for (int i = 0; i < bench_iters; ++i) {
      const std::size_t fslot = static_cast<std::size_t>(i % f32_slots);
      gp.x = reinterpret_cast<const float*>(reinterpret_cast<const char*>(d_x_f32_pool) +
                                            fslot * x_f32_size);
      gp.y = reinterpret_cast<float*>(reinterpret_cast<char*>(d_y_f32_pool) + fslot * y_f32_size);

      cudaEventRecord(start, stream);
      auto st = kernels::decode::RunGrouped(gp, stream);
      cudaEventRecord(stop, stream);
      cudaEventSynchronize(stop);
      if (!st) {
        std::cerr << "Case 3 baseline: RunGrouped failed: " << st.error() << "\n";
        baseline_ok = false;
        break;
      }

      float ms = 0.0f;
      cudaEventElapsedTime(&ms, start, stop);
      baseline_total_ms += ms;
    }
  }

  res.humming_us =
      (static_cast<double>(humming_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
  if (baseline_ok) {
    res.baseline_us =
        (static_cast<double>(baseline_total_ms) / static_cast<double>(bench_iters)) * 1000.0;
    res.baseline_measured = true;
    res.ratio = res.humming_us / res.baseline_us;
    res.speedup_pct = ((res.baseline_us - res.humming_us) / res.baseline_us) * 100.0;
    res.win_10_pct = (res.humming_us <= 0.90 * res.baseline_us);
  } else {
    res.baseline_us = 0.0;
    res.baseline_measured = false;
    res.ratio = 0.0;
    res.speedup_pct = 0.0;
    res.win_10_pct = false;
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_x_f32_pool);
  cudaFree(d_y_f32_pool);
  if (d_operands != nullptr) cudaFree(d_operands);
  cudaFree(d_pair_idx);
  cudaFree(d_offsets);
  cudaFree(d_a_pool);
  cudaFree(d_c_pool);
  cudaFree(d_weights);
  cudaFree(d_bs);
  cudaFree(d_layout);

  return res;
}

}  // namespace llmp::bench::humming
