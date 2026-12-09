// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Native Blackwell (sm_120a/sm_121a) m16n8k64 NVFP4 Grouped MMA kernels for
// routed MoE experts. Weights sit on Operand A (m16 -> BN = 64/128 weight
// rows) and matched token slots sit on Operand B (n8 -> BM = 8/16/32/64 token
// slots), reading linear [slots, K/16] UE4M3 activation scales directly (zero
// 128-row scale-atom padding / zero cudaMemsetAsync) and scheduling over a
// compacted M-tile worklist that skips empty (m_e == 0) experts.

#ifndef LLMP_KERNELS_GGML_NVFP4_GROUPED_MMA_CUH_
#define LLMP_KERNELS_GGML_NVFP4_GROUPED_MMA_CUH_

#include <cstddef>
#include <cstdint>

namespace llmp::kernels::ggml::moe {

enum class Nvfp4OutputDtype : std::int32_t {
  kBf16 = 0,
  kF32 = 1,
};

enum class Nvfp4GluKind : std::int32_t {
  kSwiGlu = 0,
  kGeGluTanh = 1,
  kRelu2 = 2,
};

struct Nvfp4GroupedGemm {
  int groups = 0;
  int slots = 0;
  int n = 0;
  int k = 0;
  const std::int32_t* offsets = nullptr;
  const void* a = nullptr;
  const void* a_scales = nullptr;  // linear [slots, k / 16] UE4M3 bytes
  const void* weights = nullptr;
  std::uint64_t expert_stride = 0;
  std::uint64_t codes_offset = 0;
  std::uint64_t scales_offset = 0;
  const void* b_scales = nullptr;
  std::uint64_t b_scales_stride = 0;
  void* d = nullptr;  // [slots, n] BF16 or F32
  Nvfp4OutputDtype out_dtype = Nvfp4OutputDtype::kBf16;
  void* scratch = nullptr;  // Nvfp4GroupedGemmScratch(groups, slots) bytes
  int force_bm = 0;         // 0 = auto, or explicit 8 / 16 / 32
  int force_bn = 0;         // 0 = auto, or explicit 64 / 128
};

struct Nvfp4GroupedGemmGluQuant {
  int groups = 0;
  int slots = 0;
  int ffn = 0;
  int k = 0;
  const std::int32_t* offsets = nullptr;
  const std::int32_t* token = nullptr;
  const std::int32_t* position = nullptr;
  int used = 0;
  const void* a = nullptr;
  const void* a_scales = nullptr;  // linear [slots, k / 16] UE4M3 bytes
  const float* in_row_scales = nullptr;
  const void* weights = nullptr;
  std::uint64_t expert_stride = 0;
  std::uint64_t codes_offset = 0;
  std::uint64_t scales_offset = 0;
  const void* b_scales = nullptr;
  std::uint64_t b_scales_stride = 0;
  const float* gate_scale = nullptr;
  const float* up_scale = nullptr;
  const float* slot_weights = nullptr;
  float gate_cap = 0.0f;
  float up_cap = 0.0f;
  Nvfp4GluKind glu_kind = Nvfp4GluKind::kSwiGlu;
  void* out_codes = nullptr;       // [slots, ffn / 2] E2M1 codes
  void* out_scales = nullptr;      // linear [slots, ffn / 16] or swizzled (when out_sf_rows != nullptr)
  const std::int32_t* out_sf_rows = nullptr;  // optional [groups + 1] CUTLASS scale_rows for swizzled out_scales
  float* out_row_scales = nullptr; // [slots] F32 row scales
  void* scratch = nullptr;         // Nvfp4GroupedGemmGluQuantScratch(groups, slots, ffn, sms, force_bm) bytes
  int force_bm = 0;                // 0 = auto, or explicit 16 / 32 / 64
};

// Whether Blackwell sm_120+/sm_121a NVFP4 grouped MMA is compiled in this build.
bool Nvfp4GroupedMmaAvailable();

// Scratch bytes required for RunNvfp4GroupedGemm.
std::size_t Nvfp4GroupedGemmScratch(int groups, int slots);

// Scratch bytes required for RunNvfp4GroupedGemmGluQuant.
std::size_t Nvfp4GroupedGemmGluQuantScratch(int groups, int slots, int ffn, int sms,
                                            int force_bm = 0);

// Runs the grouped NVFP4 MMA (weights on A, token slots on B).
// Returns 0 on success, >0 if refused before queuing, <0 on CUDA launch error.
int RunNvfp4GroupedGemm(const Nvfp4GroupedGemm& gemm, int sms, void* stream);

// Runs fused gate+up -> SwiGLU / GeGLU-tanh / softcap-SwiGLU / ReLU2 -> NVFP4
// quantization into [slots, ffn/2] codes and linear [slots, ffn/16] scales (or
// CUTLASS-swizzled scale atoms with padded tail rows zeroed when out_sf_rows !=
// nullptr).
// Returns 0 on success, >0 if refused before queuing, <0 on CUDA launch error.
int RunNvfp4GroupedGemmGluQuant(const Nvfp4GroupedGemmGluQuant& gemm, int sms, void* stream);

}  // namespace llmp::kernels::ggml::moe

#endif  // LLMP_KERNELS_GGML_NVFP4_GROUPED_MMA_CUH_
