// SPDX-FileCopyrightText: 2026 TensorFold contributors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// Pure-C++ host interface for TFQ6 (IH-4 SWAR + A8 Hadamard) CUDA kernels.
// No CUDA headers or vendor types leak into callers.
//
// All launchers are CUDA-graph capturable (zero host allocs, zero syncs).
// Mode selection is gated strictly on `execution::Feature` (`kDp4a`,
// `kInt8Mma | kBf16Mma`, `kPdl`) — never specific architectures or SKUs.

#ifndef LLMP_KERNELS_DECODE_TFQ6_MOE_H_
#define LLMP_KERNELS_DECODE_TFQ6_MOE_H_

#include <cstddef>
#include <cstdint>

namespace llmp::kernels::decode {

enum class Tfq6KernelMode : std::uint8_t {
  kAuto = 0,    // A8 MMA (M>=16 & capable), A8 dp4a (capable), else A16 FP32
  kA8Dp4a = 1,  // Requires kDp4a
  kA8Mma = 2,   // Requires kInt8Mma | kBf16Mma (m16n8k32.s8.s8.s32)
  kA16 = 3,     // Portable FP32-accumulate fallback (all CUDA devices)
};

enum class Tfq6MoeActMode : std::uint32_t {
  kSwigluClamp = 0,
  kSwigluPlain = 1,
  kSwigluSoftcap = 2,
  kRelu2 = 3,
};

struct Tfq6MatrixDesc {
  const std::uint32_t* words = nullptr;   // device ptr: packed IH-4 SWAR words
  const std::uint16_t* scales = nullptr;  // device ptr: FP16 [r/128, c/128]
  const std::uint16_t* su = nullptr;      // optional device ptr: FP16 [c] (4-half aligned)
  const std::uint16_t* sv = nullptr;      // optional device ptr: FP16 [r] (4-half aligned)
  std::uint32_t rows = 0;                 // positive multiple of 128
  std::uint32_t cols = 0;                 // positive multiple of 128
  std::uint32_t rate_x2 = 0;              // 1..12 (0.5..6.0 bpw)
  bool a8_eligible = true;                // mirrors format::EncodingParams::tfq6_a8
};

// Per-expert device descriptor supporting independent gate/up/down rates.
struct Tfq6ExpertDesc {
  Tfq6MatrixDesc gate{};
  Tfq6MatrixDesc up{};
  Tfq6MatrixDesc down{};
};

// Returns the selected concrete mode for `dev`, or `false` if an explicit mode
// is unsupported on `dev`.
bool ResolveTfq6Mode(int dev, Tfq6KernelMode requested, std::uint32_t rows_m,
                     Tfq6KernelMode& out_mode);

// Computes `y[M, R] = x[M, C] @ W[R, C]^T` in FP32.
// Returns 0 (cudaSuccess) on success, non-zero CUDA error code on invalid
// arguments or unsupported device capability (never a silent no-op).
int LaunchTfq6MatMul(int dev, const Tfq6MatrixDesc& mat, const float* x, float* y, std::uint32_t m,
                     Tfq6KernelMode mode, void* stream);

// Packs strided routing tensors `[num_tokens, top_k]` into contiguous
// `[num_tokens * top_k]` buffers (CUDA-graph capturable, zero syncs).
// `dst_ids` and/or `dst_weights` may be null to skip packing that tensor.
int LaunchTfq6PackRouting(const std::int32_t* src_ids, std::uint32_t ids_stride_elems,
                          const float* src_weights, std::uint32_t weights_stride_elems,
                          std::int32_t* dst_ids, float* dst_weights, std::uint32_t num_tokens,
                          std::uint32_t top_k, void* stream);

// Row-major split grids put slots on CUDA grid.y, limited to 65535.
constexpr bool UseTfq6SplitDecode(Tfq6KernelMode mode, std::uint64_t slots) {
  return mode == Tfq6KernelMode::kA8Dp4a && slots <= 65535U;
}

// Grouped MoE forward across `num_tokens` tokens with `top_k` routed slots per
// token:
//   - `experts`: device array of `num_experts` `Tfq6ExpertDesc` entries
//   - `x`: device FP32 `[num_tokens, hidden_dim]`
//   - `topk_ids`: device I32 `[num_tokens, top_k]`
//   - `topk_weights`: device F32 `[num_tokens, top_k]`
//   - `inter_buf`: caller-allocated device F32 scratch `[num_tokens * top_k, inter_dim]`
//   - `down_buf`: caller-allocated device F32 scratch `[num_tokens * top_k, hidden_dim]`
//     (used by A8 MMA prefill for deterministic fixed-slot-order reduction)
//   - `out`: device FP32 `[num_tokens, hidden_dim]` (written deterministically)
// Supports independent `gate`/`up`/`down` rates per expert (including half-bit
// `rate_x2 = 1`), `swiglu_clamp(10.0)`, and CUDA-graph capture.
// Optional 16-byte-aligned scratch for the split dp4a implementation.
// Input and intermediate QBlocks, then gate/up and down counters.
// Down storage doubles as the up projection when it is large enough.
constexpr std::uint64_t Tfq6DecodeBytes(std::uint64_t slots, std::uint64_t tokens, std::uint64_t h,
                                        std::uint64_t f) {
  return (slots * (2 * h + f) / 128) * 144 + (slots * f / 128 + tokens * h / 128) * 4 +
         (f > h ? slots * f * 4 : 0);
}
int LaunchTfq6MoeForward(int dev, const Tfq6ExpertDesc* experts, std::uint32_t num_experts,
                         const float* x, const std::int32_t* topk_ids, const float* topk_weights,
                         float* inter_buf, float* down_buf, float* out, std::uint32_t num_tokens,
                         std::uint32_t top_k, std::uint32_t hidden_dim, std::uint32_t inter_dim,
                         Tfq6MoeActMode act_mode, float act_p0, float act_p1, Tfq6KernelMode mode,
                         void* stream, void* decode_scratch = nullptr);

// Queries whether `stream` is currently in CUDA graph capture mode.
int Tfq6IsStreamCapturing(void* stream, bool& out_capturing);

// Allocates/frees host-pinned staging memory held to GPU completion.
void* Tfq6AllocPinned(std::size_t bytes);
void Tfq6FreePinned(void* ptr);

// Copies `count` host `Tfq6ExpertDesc` entries into device memory `dst` on `stream`.
// `src` must stay valid until stream work completes (use Tfq6AllocPinned).
// Returns 0 (cudaSuccess) on success, non-zero CUDA error code otherwise.
int UploadTfq6Experts(Tfq6ExpertDesc* dst, const Tfq6ExpertDesc* src, std::uint32_t count,
                      void* stream);

}  // namespace llmp::kernels::decode

#endif  // LLMP_KERNELS_DECODE_TFQ6_MOE_H_
