// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// GGML's ordinary MMVQ on a dense product, for vecq_bench's comparison:
// the pinned mmvq.cu dispatcher, over the same Q8_1 activations, with the
// immutable-weights prefetch llmp.mmvq.prepared uses; and the pinned
// SwiGLU (unary.cu) a gated product's decomposition adds.
#include "common.cuh"
#include "mmq.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecq_upstream.h"

namespace llmp::benchmarks::vecq {

bool UpstreamMmvq(ggml_type type, const void* w, const void* q8, float* dst, int k, int n,
                  int columns, cudaStream_t stream) {
  if (columns < 1 || columns > MMVQ_MAX_BATCH_SIZE || k % QK8_1 != 0) return false;
  ggml_tensor src0{};
  ggml_tensor src1{};
  ggml_tensor out{};
  src0.type = type;
  src0.ne[0] = k;
  src0.ne[1] = n;
  src0.ne[2] = src0.ne[3] = 1;
  src0.nb[0] = ggml_type_size(type);
  src0.nb[1] = ggml_row_size(type, k);
  src0.nb[2] = src0.nb[3] = src0.nb[1] * static_cast<std::size_t>(n);
  src1.type = GGML_TYPE_F32;
  src1.ne[0] = k;
  src1.ne[1] = columns;
  src1.ne[2] = src1.ne[3] = 1;
  src1.nb[0] = sizeof(float);
  src1.nb[1] = sizeof(float) * static_cast<std::size_t>(k);
  src1.nb[2] = src1.nb[3] = src1.nb[1] * static_cast<std::size_t>(columns);
  out.type = GGML_TYPE_F32;
  out.ne[0] = n;
  out.ne[1] = columns;
  out.ne[2] = out.ne[3] = 1;
  out.nb[0] = sizeof(float);
  out.nb[1] = sizeof(float) * static_cast<std::size_t>(n);
  out.nb[2] = out.nb[3] = out.nb[1] * static_cast<std::size_t>(columns);
  const std::int64_t padded = GGML_PAD(k, MATRIX_ROW_PADDING);
  ggml_cuda_op_mul_mat_vec_q_dispatch(
      ggml_cuda_get_device(), &src0, &src1, &out, static_cast<const char*>(w), nullptr,
      static_cast<const char*>(q8), dst, 0, n, columns, n, padded, stream, true, true, nullptr);
  return cudaGetLastError() == cudaSuccess;
}

bool UpstreamSwiGlu(const float* gate, const float* up, float* dst, int n, int columns,
                    cudaStream_t stream) {
  if (n < 1 || columns < 1) return false;
  const auto matrix = [&](ggml_tensor& t, const float* data) {
    t.type = GGML_TYPE_F32;
    t.ne[0] = n;
    t.ne[1] = columns;
    t.ne[2] = t.ne[3] = 1;
    t.nb[0] = sizeof(float);
    t.nb[1] = sizeof(float) * static_cast<std::size_t>(n);
    t.nb[2] = t.nb[3] = t.nb[1] * static_cast<std::size_t>(columns);
    t.data = const_cast<float*>(data);
  };
  ggml_tensor g{};
  ggml_tensor u{};
  ggml_tensor out{};
  matrix(g, gate);
  matrix(u, up);
  matrix(out, dst);
  out.op = GGML_OP_GLU;
  out.src[0] = &g;
  out.src[1] = &u;
  out.op_params[0] = GGML_GLU_OP_SWIGLU;
  out.op_params[1] = 0;  // not swapped
  // The stream lent for the launch and taken back, as the launch context
  // does (kernels/ggml/launch.cu): GGML creates nothing of its own.
  static ggml_backend_cuda_context context(ggml_cuda_get_device());
  context.streams[context.device][0] = stream;
  ggml_cuda_op_swiglu(context, &out);
  context.streams[context.device][0] = nullptr;
  return cudaGetLastError() == cudaSuccess;
}

namespace {
struct BenchBumpPool final : ggml_cuda_pool {
  static constexpr std::size_t kCapacity = std::size_t{64} << 20U;
  void* base = nullptr;
  std::size_t offset = 0;

  void Ensure() {
    if (base == nullptr) {
      (void)cudaMalloc(&base, kCapacity);
    }
    offset = 0;
  }
  void* alloc(size_t size, size_t* actual_size) override {
    const std::size_t aligned = (size + 255U) & ~std::size_t{255U};
    GGML_ASSERT(base != nullptr && offset + aligned <= kCapacity);
    void* ptr = static_cast<char*>(base) + offset;
    offset += aligned;
    if (actual_size != nullptr) *actual_size = aligned;
    return ptr;
  }
  void free(void*, size_t) override {}
};

BenchBumpPool& SharedPool() {
  static BenchBumpPool pool;
  pool.Ensure();
  return pool;
}

struct ScopedBenchContext {
  ggml_backend_cuda_context& ctx;
  ScopedBenchContext(ggml_backend_cuda_context& c, cudaStream_t stream) : ctx(c) {
    ctx.streams[ctx.device][0] = stream;
    ctx.pools[ctx.device][0].reset(&SharedPool());
  }
  ~ScopedBenchContext() {
    (void)ctx.pools[ctx.device][0].release();
    ctx.streams[ctx.device][0] = nullptr;
  }
};

void SetupMoeTensors(ggml_type type, const void* w, const float* x_f32, const int* ids, float* dst,
                     int k, int n, int experts, int used, int tokens, bool per_slot,
                     ggml_tensor& src0, ggml_tensor& src1, ggml_tensor& tids, ggml_tensor& out) {
  src0 = {};
  src0.type = type;
  src0.ne[0] = k;
  src0.ne[1] = n;
  src0.ne[2] = experts;
  src0.ne[3] = 1;
  src0.nb[0] = ggml_type_size(type);
  src0.nb[1] = ggml_row_size(type, k);
  src0.nb[2] = src0.nb[1] * static_cast<std::size_t>(n);
  src0.nb[3] = src0.nb[2] * static_cast<std::size_t>(experts);
  src0.data = const_cast<void*>(w);

  const int x_slots = per_slot ? used : 1;
  src1 = {};
  src1.type = GGML_TYPE_F32;
  src1.ne[0] = k;
  src1.ne[1] = x_slots;
  src1.ne[2] = tokens;
  src1.ne[3] = 1;
  src1.nb[0] = sizeof(float);
  src1.nb[1] = sizeof(float) * static_cast<std::size_t>(k);
  src1.nb[2] = src1.nb[1] * static_cast<std::size_t>(x_slots);
  src1.nb[3] = src1.nb[2] * static_cast<std::size_t>(tokens);
  src1.data = const_cast<float*>(x_f32);

  tids = {};
  tids.type = GGML_TYPE_I32;
  tids.ne[0] = used;
  tids.ne[1] = tokens;
  tids.ne[2] = tids.ne[3] = 1;
  tids.nb[0] = sizeof(int32_t);
  tids.nb[1] = sizeof(int32_t) * static_cast<std::size_t>(used);
  tids.nb[2] = tids.nb[3] = tids.nb[1] * static_cast<std::size_t>(tokens);
  tids.data = const_cast<int*>(ids);

  out = {};
  out.op = GGML_OP_MUL_MAT_ID;
  out.type = GGML_TYPE_F32;
  out.ne[0] = n;
  out.ne[1] = used;
  out.ne[2] = tokens;
  out.ne[3] = 1;
  out.nb[0] = sizeof(float);
  out.nb[1] = sizeof(float) * static_cast<std::size_t>(n);
  out.nb[2] = out.nb[1] * static_cast<std::size_t>(used);
  out.nb[3] = out.nb[2] * static_cast<std::size_t>(tokens);
  out.data = dst;
  out.src[0] = &src0;
  out.src[1] = &src1;
  out.src[2] = &tids;
}
}  // namespace

bool UpstreamMmvqMoe(ggml_type type, const void* w, const void* gate, const float* w_bias,
                     const float* g_bias, int glu_op, float glu_limit, const float* x_f32,
                     const int* ids, float* dst, int k, int n, int experts, int used, int tokens,
                     bool per_slot, cudaStream_t stream) {
  if (tokens < 1 || tokens > MMVQ_MAX_BATCH_SIZE || k % QK8_1 != 0) return false;
  ggml_tensor src0{}, src1{}, tids{}, out{}, tgate{}, twb{}, tgb{};
  SetupMoeTensors(type, w, x_f32, ids, dst, k, n, experts, used, tokens, per_slot, src0, src1, tids,
                  out);
  ggml_cuda_mm_fusion_args_host fusion{};
  bool has_fusion = false;
  if (gate != nullptr) {
    tgate = src0;
    tgate.data = const_cast<void*>(gate);
    fusion.gate = &tgate;
    fusion.glu_op = static_cast<ggml_glu_op>(glu_op >= 0 ? glu_op : GGML_GLU_OP_SWIGLU);
    fusion.glu_limit = glu_limit;
    has_fusion = true;
  }
  const auto setup_bias = [&](ggml_tensor& tb, const float* ptr) {
    tb = {};
    tb.type = GGML_TYPE_F32;
    tb.ne[0] = n;
    tb.ne[1] = experts;
    tb.ne[2] = tb.ne[3] = 1;
    tb.nb[0] = sizeof(float);
    tb.nb[1] = sizeof(float) * static_cast<std::size_t>(n);
    tb.nb[2] = tb.nb[3] = tb.nb[1] * static_cast<std::size_t>(experts);
    tb.data = const_cast<float*>(ptr);
  };
  if (w_bias != nullptr) {
    setup_bias(twb, w_bias);
    fusion.x_bias = &twb;
    has_fusion = true;
  }
  if (g_bias != nullptr) {
    setup_bias(tgb, g_bias);
    fusion.gate_bias = &tgb;
    has_fusion = true;
  }
  static ggml_backend_cuda_context context(ggml_cuda_get_device());
  {
    ScopedBenchContext scope(context, stream);
    ggml_cuda_mul_mat_vec_q(context, &src0, &src1, &tids, &out, has_fusion ? &fusion : nullptr);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool UpstreamMmqMoe(ggml_type type, const void* w, const float* x_f32, const int* ids, float* dst,
                    int k, int n, int experts, int used, int tokens, bool per_slot,
                    cudaStream_t stream) {
  if (tokens < 1 || k % QK8_1 != 0) return false;
  ggml_tensor src0{}, src1{}, tids{}, out{};
  SetupMoeTensors(type, w, x_f32, ids, dst, k, n, experts, used, tokens, per_slot, src0, src1, tids,
                  out);
  out.op_params[3] = GGML_PREC_Q8;
  static ggml_backend_cuda_context context(ggml_cuda_get_device());
  {
    ScopedBenchContext scope(context, stream);
    ggml_cuda_mul_mat_q(context, &src0, &src1, &tids, &out, nullptr);
  }
  return cudaGetLastError() == cudaSuccess;
}

bool UpstreamQuantizeQ8(const float* x_f32, void* q8_dst, int k, int rows, cudaStream_t stream) {
  const std::int64_t padded = GGML_PAD(k, MATRIX_ROW_PADDING);
  quantize_row_q8_1_cuda(x_f32, GGML_TYPE_F32, q8_dst, k, k, k, k * rows, padded, rows, 1, 1,
                         stream);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace llmp::benchmarks::vecq
