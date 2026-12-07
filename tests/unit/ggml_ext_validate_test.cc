// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The operand checks of the operations DeepSeek V4 Flash and Qwen3.8 Flash
// add (kernels/ggml/validate_ext.h), in every profile and without a GPU:
// nodes at the models' shapes pass, and what each GGML launcher would assert
// on, abort on or index past is refused: wrong types, shapes that do not
// follow from the operands, rows the kernels cannot step, uncompiled
// quantized types and kernel sizes, misalignment, stale views and aliasing.
// Nothing here touches the addresses bound.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>

#include "ggml.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"

namespace {

namespace kg = llmp::kernels::ggml;
using kg::KernelError;
using kg::TensorArena;

constexpr std::uint64_t kBase = 1ULL << 40;  // never dereferenced
constexpr std::uint64_t kSlot = 1ULL << 36;  // far enough apart for any operand here

class GgmlExtValidateTest : public ::testing::Test {
 protected:
  ggml_context* c() { return arena_.context(); }
  // A tensor bound to its own slot, clear of every other.
  ggml_tensor* Bound(ggml_tensor* tensor) {
    TensorArena::Bind(tensor, kBase + (next_++ * kSlot));
    return tensor;
  }
  ggml_tensor* New(ggml_type type, std::int64_t ne0, std::int64_t ne1 = 1, std::int64_t ne2 = 1,
                   std::int64_t ne3 = 1) {
    return Bound(ggml_new_tensor_4d(c(), type, ne0, ne1, ne2, ne3));
  }
  static void Accepted(const std::expected<void, kg::KernelFailure>& checked) {
    EXPECT_TRUE(checked.has_value()) << (checked ? "" : checked.error().detail);
  }
  static void Refused(const std::expected<void, kg::KernelFailure>& checked) {
    ASSERT_FALSE(checked.has_value());
    EXPECT_EQ(checked.error().error, KernelError::kRejected);
  }

  TensorArena arena_ = TensorArena::Create(1024).value();
  std::uint64_t next_ = 0;
};

TEST_F(GgmlExtValidateTest, GemmaDeviceMaskGuardsItsEntirePaddedOutputBeforeSubmission) {
  auto* positions = New(GGML_TYPE_I32, 32);
  const auto make = [&](std::int32_t first = 4, std::int32_t rows = 16,
                        std::int32_t capacity = 1280, std::int32_t window = 1024) {
    return Bound(kg::CausalMask(c(), positions, 1280, first, rows, capacity, window, 262144));
  };
  auto* node = make();
  Accepted(kg::CheckCausalMask(node));
  EXPECT_TRUE(kg::CausalMaskFits(node));
  Refused(kg::CheckCausalMask(make(-1)));
  Refused(kg::CheckCausalMask(make(17)));
  Refused(kg::CheckCausalMask(make(4, 16, 1280, -1)));
  Refused(kg::CheckCausalMask(make(4, 16, 1024)));
  auto* short_context = Bound(kg::CausalMask(c(), positions, 256, 0, 16, 256, 1024, 128));
  Accepted(kg::CheckCausalMask(short_context));  // entire short context retained
  const auto address = reinterpret_cast<std::uintptr_t>(node->data);
  TensorArena::Bind(node, reinterpret_cast<std::uintptr_t>(positions->data));
  Refused(kg::CheckCausalMask(node));
  TensorArena::Bind(node, address + 1);
  Refused(kg::CheckCausalMask(node));
  TensorArena::Bind(node, address);
  const auto row_stride = node->nb[1];
  node->nb[1] += 2;
  Refused(kg::CheckCausalMask(node));
  node->nb[1] = row_stride;
  positions->type = GGML_TYPE_F32;
  Refused(kg::CheckCausalMask(node));
  positions->type = GGML_TYPE_I32;
  Accepted(kg::CheckCausalMask(node));
  auto* owner = New(GGML_TYPE_I32, 64);
  auto* view = ggml_view_1d(c(), owner, 32, 4);
  TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(owner->data) + 4);
  auto* stale = Bound(kg::CausalMask(c(), view, 1280, 0, 16, 1280, 1024, 262144));
  Accepted(kg::CheckCausalMask(stale));
  TensorArena::Bind(owner, reinterpret_cast<std::uintptr_t>(owner->data) + 4);
  Refused(kg::CheckCausalMask(stale));
  for (const std::int64_t cells : {33554176, 33554432}) {
    auto* limit = Bound(
        kg::CausalMask(c(), positions, cells, 0, 1, static_cast<std::int32_t>(cells), 0, 262144));
    if (cells == 33554176)
      Accepted(kg::CheckCausalMask(limit));
    else
      Refused(kg::CheckCausalMask(limit));
  }
  for (const auto extreme :
       {std::numeric_limits<std::int64_t>::max(), std::numeric_limits<std::int64_t>::min()}) {
    for (const int axis : {0, 1}) {
      const auto original = node->ne[axis];
      node->ne[axis] = extreme;
      Refused(kg::CheckCausalMask(node));
      node->ne[axis] = original;
    }
    const auto original = positions->ne[0];
    positions->ne[0] = extreme;
    Refused(kg::CheckCausalMask(node));
    positions->ne[0] = original;
  }
  // Parameters are I32; the full positive endpoint is also refused before
  // computing query padding or combining window/row bounds.
  auto* extreme_rows = make(0, std::numeric_limits<std::int32_t>::max());
  Refused(kg::CheckCausalMask(extreme_rows));
  Accepted(kg::CheckCausalMask(node));
}

TEST_F(GgmlExtValidateTest, GemmaQuantGeGluUsesExactGateViewsAndNoClamp) {
  constexpr std::int64_t k = 2816, ffn = 704, experts = 128;
  auto* owner = New(GGML_TYPE_Q4_K, k, 2 * ffn, experts);
  // A legal whole-block slab pitch that deliberately is not 256 aligned.
  const std::size_t pitch = owner->nb[2] + 2 * ggml_type_size(GGML_TYPE_Q4_K);
  owner->nb[2] = pitch;
  owner->nb[3] = pitch * static_cast<std::size_t>(experts);
  const auto gate_view = [&](std::size_t offset) {
    auto* view = ggml_view_3d(c(), owner, k, ffn, experts, owner->nb[1], pitch, offset);
    TensorArena::Bind(view, reinterpret_cast<std::uintptr_t>(owner->data) + offset);
    return view;
  };
  auto* gate = gate_view(0);
  auto* up = gate_view(static_cast<std::size_t>(ffn) * owner->nb[1]);
  EXPECT_NE(pitch % 256, 0);
  for (const std::int64_t rows : {1, 2, 4}) {
    auto* input = New(GGML_TYPE_F32, k, 1, rows);
    auto* q8 = Bound(kg::QuantizeQ8(c(), input));
    auto* ids = New(GGML_TYPE_I32, 8, rows);
    auto* node = Bound(kg::VecQ(c(), up, q8, ids, rows, false, gate, kg::VecQGlu::kGeGlu));
    kg::SetVecQOneToken(node);
    Accepted(kg::CheckVecQ(node));
    for (const float limit : {1.0f, -1.0f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()}) {
      Refused(kg::CheckVecQ(
          Bound(kg::VecQ(c(), up, q8, ids, rows, false, gate, kg::VecQGlu::kGeGlu, limit))));
    }
    Refused(kg::CheckVecQ(
        Bound(kg::VecQ(c(), up, q8, ids, rows, false, nullptr, kg::VecQGlu::kGeGlu))));
    Refused(kg::CheckVecQ(
        Bound(kg::VecQ(c(), up, q8, ids, rows, false, gate, static_cast<kg::VecQGlu>(5)))));
    auto* bad_gate = New(GGML_TYPE_Q8_0, k, ffn, experts);
    Refused(kg::CheckVecQ(
        Bound(kg::VecQ(c(), up, q8, ids, rows, false, bad_gate, kg::VecQGlu::kGeGlu))));
    auto* aliased = kg::VecQ(c(), up, q8, ids, rows, false, gate, kg::VecQGlu::kGeGlu);
    TensorArena::Bind(aliased, reinterpret_cast<std::uintptr_t>(q8->data));
    Refused(kg::CheckVecQ(aliased));
    const auto old = gate->nb[2];
    gate->nb[2] += ggml_type_size(gate->type);
    Refused(kg::CheckVecQ(node));
    gate->nb[2] = old;
    Accepted(kg::CheckVecQ(node));
    const auto address = reinterpret_cast<std::uintptr_t>(owner->data);
    TensorArena::Bind(owner, address + 256);
    Refused(kg::CheckVecQ(node));
    TensorArena::Bind(owner, address);
    Accepted(kg::CheckVecQ(node));
  }
  auto* x = New(GGML_TYPE_F32, k, 1, 16);
  auto* q8 = Bound(kg::QuantizeQ8(c(), x));
  auto* ids = New(GGML_TYPE_I32, 17, 16);
  Refused(kg::CheckVecQ(Bound(kg::VecQ(c(), up, q8, ids, 16, false, gate, kg::VecQGlu::kGeGlu))));
}

TEST_F(GgmlExtValidateTest, GemmaLocalAttentionChecksBothPrimitivesAndFallbackSelection) {
  for (const std::int64_t heads : {16, 32}) {
    for (const std::int64_t rows : {1, 2, 4, 16, 33}) {
      auto* q = New(GGML_TYPE_F32, 256, rows, heads);
      auto* k = New(GGML_TYPE_F16, 256, 1280, heads / 2);
      auto* v = New(GGML_TYPE_F16, 256, 1280, heads / 2);
      auto* mask = New(GGML_TYPE_F16, 1280, rows);
      auto* node = Bound(ggml_flash_attn_ext(c(), q, k, v, mask, 1.0f, 0, 0));
      ggml_prec_set_acc(node, GGML_PREC_F32);
      Accepted(kg::CheckFlashAttnVec256(node));
      Accepted(kg::CheckFlashAttnMmaGqa2(node));
      Refused(kg::CheckFlashAttnMma(node));  // existing group8 contract stays closed
      Refused(kg::CheckFlashAttnVec(node));  // existing D64 contract stays closed
      auto* sinks = New(GGML_TYPE_F32, heads);
      node->src[4] = sinks;
      Refused(kg::CheckFlashAttnMmaGqa2(node));
      Refused(kg::CheckFlashAttnVec256(node));
      node->src[4] = nullptr;
      node->op_params[4] = 128;
      Refused(kg::CheckFlashAttnMmaGqa2(node));
      node->op_params[4] = 0;
      mask->nb[1] += 2;
      Refused(kg::CheckFlashAttnMmaGqa2(node));
      Refused(kg::CheckFlashAttnVec256(node));
    }
  }
}

TEST_F(GgmlExtValidateTest, AttentionBoundsCombinedQueryBytesAndKvHeadOffsets) {
  constexpr std::size_t limit = 1ULL << 31;
  for (const int family : {0, 1, 2}) {  // local group2, existing group8, D128 MHA
    const std::int64_t d = family == 2 ? 128 : 256;
    const std::int64_t heads = family == 0 ? 6 : family == 1 ? 24 : 3;
    const int sequences = family == 2 ? 1 : 2;
    auto* q = New(GGML_TYPE_F32, d, 1, heads, sequences);
    auto* k = New(GGML_TYPE_F16, d, 256, 3, sequences);
    auto* v = New(GGML_TYPE_F16, d, 256, 3, sequences);
    auto* mask = family == 2 ? nullptr : New(GGML_TYPE_F16, 256, 1, 1, sequences);
    auto* node = Bound(ggml_flash_attn_ext(c(), q, k, v, mask, 1, 0, 0));
    const auto check = [&] {
      return family == 0   ? kg::CheckFlashAttnMmaGqa2(node)
             : family == 1 ? kg::CheckFlashAttnMma(node)
                           : kg::CheckFlashAttnMma128(node);
    };
    const int stride = family == 2 ? 2 : 3;
    const auto saved_query_stride = q->nb[stride];
    q->nb[stride] = family == 2 ? ((limit - static_cast<std::size_t>(d * 4) - 1) / 2 / 16) * 16
                                : limit - static_cast<std::size_t>(d * heads * 4) - 16;
    Accepted(check());  // final addressed byte stays below signed maximum
    q->nb[stride] += 16;
    Refused(check());  // individual strides still fit; combined Q bytes do not
    q->nb[stride] = saved_query_stride;
    for (auto* kv : {k, v}) {
      const auto saved = kv->nb[2];
      kv->nb[2] = (limit / 2) - 16;
      Accepted(check());
      kv->nb[2] += 16;
      Refused(check());  // two times the head stride exceeds signed maximum
      kv->nb[2] = saved;
    }
  }
  for (const std::int64_t d : {64, 256}) {
    auto* q = New(GGML_TYPE_F32, d, 1, 4);
    auto* k = New(GGML_TYPE_F16, d, 256, 2);
    auto* v = New(GGML_TYPE_F16, d, 256, 2);
    auto* node = Bound(ggml_flash_attn_ext(c(), q, k, v, New(GGML_TYPE_F16, 256, 1), 1, 0, 0));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    const auto check = [&] {
      return d == 64 ? kg::CheckFlashAttnVec(node) : kg::CheckFlashAttnVec256(node);
    };
    q->nb[2] = ((limit - static_cast<std::size_t>(d * 4) - 1) / 3 / 16) * 16;
    Accepted(check());
    q->nb[2] += 16;
    Refused(check());
    q->nb[2] = static_cast<std::size_t>(d * 4);
    q->ne[2] = node->ne[1] = 6;
    node->nb[2] = node->nb[3] = static_cast<std::size_t>(6 * d * 4);
    k->ne[2] = v->ne[2] = 3;
    for (auto* kv : {k, v}) {
      const auto saved = kv->nb[2];
      kv->nb[2] = (limit / 2) - 16;
      Accepted(check());
      kv->nb[2] += 16;
      Refused(check());
      kv->nb[2] = saved;
    }
  }
}

TEST_F(GgmlExtValidateTest, VectorMaskRowStartsFitSignedBytesAtThePaddedCellBoundary) {
  // Pinned vector attention forms mask + nb31*ic0 before converting to
  // half elements. Its last two-column tile starts at query row 1024.
  // The mask's half-element count still fits int on either side of this
  // byte-offset boundary. Fictional bindings are never dereferenced.
  constexpr std::int64_t rows = 1025, mask_rows = 1026, cells = 1048320;
  constexpr std::uint64_t signed_byte_limit = (1ULL << 31) - 1;
  for (const std::int64_t d : {64, 256}) {
    SCOPED_TRACE(d);
    auto* q = New(GGML_TYPE_F32, d, rows, 2);
    auto* k = New(GGML_TYPE_F16, d, cells, 1);
    auto* v = New(GGML_TYPE_F16, d, cells, 1);
    auto* mask = New(GGML_TYPE_F16, cells, mask_rows);
    auto* node = Bound(ggml_flash_attn_ext(c(), q, k, v, mask, 1, 0, 0));
    ggml_prec_set_acc(node, GGML_PREC_F32);
    const auto check = [&] {
      return d == 64 ? kg::CheckFlashAttnVec(node) : kg::CheckFlashAttnVec256(node);
    };
    EXPECT_LE(mask->nb[1] * (rows - 1), signed_byte_limit);
    Accepted(check());
    for (auto* kv : {k, v}) {
      kv->ne[1] += 256;
      kv->nb[2] = kv->nb[3] = kv->nb[1] * static_cast<std::size_t>(kv->ne[1]);
    }
    mask->ne[0] += 256;
    mask->nb[1] += 512;
    mask->nb[2] = mask->nb[3] = mask->nb[1] * mask_rows;
    EXPECT_EQ(mask->nb[1] * (rows - 1), 1ULL << 31);
    EXPECT_LT(static_cast<std::uint64_t>(ggml_nelements(mask)), signed_byte_limit);
    Refused(check());
    // The same physically padded mask remains valid for fewer real
    // query rows: its allocated row count must not inflate the offset.
    q->ne[1] = node->ne[2] = 1023;
    node->nb[3] = node->nb[2] * 1023;
    Accepted(check());
  }
}

TEST_F(GgmlExtValidateTest, SourcePrecisionRequestsAreRefusedBeforeQuantizedPlanning) {
  for (const ggml_type type : {GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
    auto* dense = Bound(ggml_mul_mat(c(), New(type, 512, 128), New(GGML_TYPE_F32, 512, 8)));
    auto* routed = Bound(ggml_mul_mat_id(c(), New(type, 512, 128, 8), New(GGML_TYPE_F32, 512, 1, 8),
                                         New(GGML_TYPE_I32, 2, 8)));
    for (auto* node : {dense, routed}) {
      const auto check = [&] {
        return node == dense ? kg::CheckMulMatQ(node) : kg::CheckMulMatIdQ(node);
      };
      for (const auto precision : {GGML_PREC_UNDEFINED, GGML_PREC_Q4, GGML_PREC_Q8}) {
        // Q8_1 activations for FP4 weights are the default (D-130); Q4 is
        // the lossy opt-in. Both are funded paths.
        ASSERT_TRUE(ggml_prec_set_src(node, precision, 1));
        Accepted(check());
      }
      // MXFP8 activations (patch 0015) are packed for MXFP4 weights only.
      ASSERT_TRUE(ggml_prec_set_src(node, GGML_PREC_F8, 1));
      if (type == GGML_TYPE_MXFP4) {
        Accepted(check());
      } else {
        Refused(check());
      }
      for (const auto precision : {GGML_PREC_F32, GGML_PREC_BF16, GGML_PREC_F16}) {
        ASSERT_TRUE(ggml_prec_set_src(node, precision, 1));
        Refused(check());
      }
      node->op_params[3] = 31;  // unrecognized metadata, without calling upstream assertions
      Refused(check());
      ASSERT_TRUE(ggml_prec_set_src(node, GGML_PREC_UNDEFINED, 1));
      Accepted(check());
    }
  }
}

TEST_F(GgmlExtValidateTest, QuantizedProductsTakeTheCompiledTypesAtWholeRowSteps) {
  EXPECT_EQ(kg::QuantizedWeightTypes().size(), 21U);
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    EXPECT_TRUE(kg::IsQuantizedWeightType(type)) << ggml_type_name(type);
    ggml_tensor* w = New(type, 4096, 256);
    ggml_tensor* x = New(GGML_TYPE_F32, 4096, 5);
    Accepted(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), w, x))));
  }
  EXPECT_TRUE(kg::IsQuantizedWeightType(GGML_TYPE_NVFP4));   // Qwen3.8's experts
  EXPECT_TRUE(kg::IsQuantizedWeightType(GGML_TYPE_IQ2_S));   // Qwen3.8 GGUF's experts
  EXPECT_TRUE(kg::IsQuantizedWeightType(GGML_TYPE_IQ4_NL));  // and its n-gram table
  EXPECT_TRUE(kg::IsQuantizedWeightType(GGML_TYPE_Q4_1));
  EXPECT_FALSE(kg::IsQuantizedWeightType(GGML_TYPE_IQ1_M));  // no MMQ upstream
  // Rows short of a 512-element step (Qwen3.8's 640-element down
  // projection): refused unless the binder vouches for their padding, and
  // then only in whole blocks.
  ggml_tensor* x640 = New(GGML_TYPE_F32, 640, 5);
  ggml_tensor* nv = New(GGML_TYPE_NVFP4, 640, 256);
  Refused(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), nv, x640))));
  kg::MarkRowPaddingReadable(nv);
  EXPECT_TRUE(kg::RowPaddingReadable(nv));
  Accepted(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), nv, x640))));
  ggml_tensor* x4064 = New(GGML_TYPE_F32, 4064, 5);
  ggml_tensor* torn = New(GGML_TYPE_Q8_0, 4064, 256);  // 127 whole Q8_0 blocks: accepted marked
  kg::MarkRowPaddingReadable(torn);
  Accepted(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), torn, x4064))));
  // A view does not inherit the mark.
  ggml_tensor* view = ggml_view_2d(c(), nv, 640, 128, nv->nb[1], 0);
  EXPECT_FALSE(kg::RowPaddingReadable(view));
  // Not a compiled type; float weights; rows not whole 512-element steps;
  // F16 activations; an output over the weights.
  ggml_tensor* x = New(GGML_TYPE_F32, 4096, 5);
  Refused(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), New(GGML_TYPE_IQ1_M, 4096, 256), x))));
  Refused(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), New(GGML_TYPE_F16, 4096, 256), x))));
  ggml_tensor* short_w = New(GGML_TYPE_Q8_0, 4064, 256);
  Refused(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), short_w, New(GGML_TYPE_F32, 4064, 5)))));
  Refused(kg::CheckMulMatQ(
      Bound(ggml_mul_mat(c(), New(GGML_TYPE_Q8_0, 4096, 256), New(GGML_TYPE_F16, 4096, 5)))));
  ggml_tensor* w = New(GGML_TYPE_Q5_K, 4096, 256);
  ggml_tensor* over = ggml_mul_mat(c(), w, x);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(w->data));
  Refused(kg::CheckMulMatQ(over));
  // A misaligned weight base.
  ggml_tensor* odd = ggml_new_tensor_2d(c(), GGML_TYPE_Q8_0, 4096, 256);
  TensorArena::Bind(odd, kBase + (next_++ * kSlot) + 2);
  Refused(kg::CheckMulMatQ(Bound(ggml_mul_mat(c(), odd, x))));
  // A routing hint belongs to another implementation.
  ggml_tensor* hinted = Bound(ggml_mul_mat(c(), New(GGML_TYPE_Q8_0, 4096, 256), x));
  ggml_mul_mat_set_hint(hinted, GGML_HINT_SRC0_IS_HADAMARD);
  Refused(kg::CheckMulMatQ(hinted));
}

TEST_F(GgmlExtValidateTest, ExpertProductsFollowMulMatIdsShapes) {
  // DeepSeek V4: 256 experts of IQ2_XS gate/up [4096, 2048], 6 used.
  ggml_tensor* w = New(GGML_TYPE_IQ2_XS, 4096, 2048, 256);
  ggml_tensor* x = New(GGML_TYPE_F32, 4096, 1, 7);
  ggml_tensor* ids = New(GGML_TYPE_I32, 6, 7);
  Accepted(kg::CheckMulMatIdQ(Bound(ggml_mul_mat_id(c(), w, x, ids))));
  // Down: one row per selected expert.
  ggml_tensor* down = New(GGML_TYPE_IQ3_XXS, 2048, 4096, 256);
  Accepted(
      kg::CheckMulMatIdQ(Bound(ggml_mul_mat_id(c(), down, New(GGML_TYPE_F32, 2048, 6, 7), ids))));
  // More experts selected than there are; a plain product is not this
  // check's.
  Refused(kg::CheckMulMatIdQ(
      Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_IQ2_XS, 4096, 2048, 4), x, ids))));
  Refused(kg::CheckMulMatIdQ(Bound(ggml_mul_mat(c(), New(GGML_TYPE_Q8_0, 4096, 8), x))));
}

TEST_F(GgmlExtValidateTest, RawQ2D2rRefusesWrongLayoutsAndWorklistBounds) {
  const auto make = [&](ggml_type type, std::int64_t k, std::int64_t m, std::int64_t experts,
                        std::int64_t used, std::int64_t tokens, bool broadcast = false) {
    return Bound(ggml_mul_mat_id(c(), New(type, k, m, experts),
                                 New(GGML_TYPE_F32, k, broadcast ? 1 : used, tokens),
                                 New(GGML_TYPE_I32, used, tokens)));
  };
  auto* real = make(GGML_TYPE_Q2_K, 2048, 4096, 256, 6, 4096);
  Accepted(kg::CheckMulMatIdQ2D2r(real));
  Accepted(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 18, 16, 6, 65)));
  Accepted(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 2, 32768, 1, 1)));
  Refused(kg::CheckMulMatIdQ2D2r(nullptr));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q8_0, 2048, 4096, 256, 6, 4096)));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 17, 16, 6, 65)));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 18, 16, 6, 65, true)));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 2, 32769, 1, 1)));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 2, 65536, 1, 1)));
  Refused(kg::CheckMulMatIdQ2D2r(make(GGML_TYPE_Q2_K, 512, 2, 65535, 1, 1)));
  auto* weights = real->src[0];
  const auto stride = weights->nb[2];
  weights->nb[2] -= 84;  // overlapping expert rows, despite valid raw byte multiples
  Refused(kg::CheckMulMatIdQ2D2r(real));
  weights->nb[2] = stride;
  real->nb[2] += sizeof(float);  // the raw scatter returns packed output only
  Refused(kg::CheckMulMatIdQ2D2r(real));
}

TEST_F(GgmlExtValidateTest, Ds4HcaRequiresExplicitCanonicalMetadataAndPreservesDefaultPlanning) {
  const auto build = [this](std::uint32_t first, std::int64_t rows) {
    auto* packed = New(GGML_TYPE_F32, 512, 64, rows);
    auto* q = ggml_permute(c(), packed, 0, 2, 1, 3);
    auto* kv = New(GGML_TYPE_F16, 512, 4608);
    auto* mask = Bound(kg::Dsv4SparseMask(c(), New(GGML_TYPE_F16, 4352, rows), nullptr,
                                          New(GGML_TYPE_I32, rows), 4352, 256));
    auto* node = Bound(ggml_flash_attn_ext(c(), q, kv, kv, mask, 0.04419417306780815F, 0, 0));
    ggml_flash_attn_ext_set_sinks(node, New(GGML_TYPE_F32, 64));
    EXPECT_TRUE(ggml_prec_set_acc(node, GGML_PREC_F32));
    ggml_flash_attn_ext_set_n_kv_max(node, 384);
    kg::SetFlashAttnSparseAny(node);
    kg::MarkDsv4HcaTokentile(node, first);
    return node;
  };
  auto* node = build(0, 4096);
  EXPECT_EQ(node->src[0]->nb[1], std::size_t{64} * 512 * sizeof(float));
  EXPECT_EQ(node->src[0]->nb[2], 512U * sizeof(float));
  EXPECT_EQ(node->src[0]->nb[3], ggml_nbytes(node));
  EXPECT_EQ(node->op_params[3], GGML_PREC_F32);
  EXPECT_EQ(kg::LlmpOpInt(node->src[3], 0), 4352);
  EXPECT_EQ(kg::LlmpOpInt(node->src[3], 1), 1);
  EXPECT_EQ(node->op_params[4], 384);
  Accepted(kg::CheckDsv4HcaTokentile(node));
  for (const auto first : {127U, 128U, 511U, 28672U})
    Accepted(kg::CheckDsv4HcaTokentile(build(first, 5)));
  Refused(kg::CheckDsv4HcaTokentile(nullptr));
  Refused(kg::CheckDsv4HcaTokentile(build(0, 4097)));
  Refused(kg::CheckDsv4HcaTokentile(build(32768, 4096)));  // unread compressed extent
  Refused(kg::CheckDsv4HcaTokentile(build(UINT32_MAX, 5)));
  auto saved = node->op_params[kg::kDsv4HcaTagParam];
  node->op_params[kg::kDsv4HcaTagParam] = 0;
  Refused(kg::CheckDsv4HcaTokentile(node));
  node->op_params[kg::kDsv4HcaTagParam] = saved;
  const auto refuse_param = [&](int index, std::int32_t value) {
    saved = node->op_params[index];
    node->op_params[index] = value;
    Refused(kg::CheckDsv4HcaTokentile(node));
    node->op_params[index] = saved;
  };
  refuse_param(0, 0);
  refuse_param(1, 0x3f800000);
  refuse_param(2, 0x3f800000);
  refuse_param(3, GGML_PREC_UNDEFINED);
  refuse_param(4, 383);
  refuse_param(kg::kFlashAttnSparseParam, 0);
  refuse_param(kg::kFlashAttnWideSparseParam, 1);
  auto* original_v = node->src[2];
  node->src[2] = New(GGML_TYPE_F16, 512, 4608);
  Refused(kg::CheckDsv4HcaTokentile(node));
  node->src[2] = original_v;
  void* const original_q = node->src[0]->data;
  node->src[0]->data = node->src[1]->data;
  Refused(kg::CheckDsv4HcaTokentile(node));
  node->src[0]->data = original_q;
}

TEST_F(GgmlExtValidateTest, PairedExpertsRequireMatchingInputsAndDisjointOutputs) {
  auto* input = New(GGML_TYPE_F32, 512, 1, 40);
  auto* ids = New(GGML_TYPE_I32, 2, 40);
  auto* a = New(GGML_TYPE_IQ2_XXS, 512, 128, 16);
  auto* b = New(GGML_TYPE_IQ2_XXS, 512, 128, 16);
  auto* first = Bound(ggml_mul_mat_id(c(), a, input, ids));
  auto* second = Bound(ggml_mul_mat_id(c(), b, input, ids));
  Accepted(kg::CheckMulMatIdQPair(first, second));
  Accepted(kg::CheckMulMatIdQCompact(first));
  Refused(kg::CheckMulMatIdQCompact(nullptr));
  Refused(kg::CheckMulMatIdQCompact(
      Bound(ggml_mul_mat(c(), New(GGML_TYPE_Q8_0, 512, 128), New(GGML_TYPE_F32, 512, 40)))));
  Refused(kg::CheckMulMatIdQPair(nullptr, second));
  Refused(kg::CheckMulMatIdQPair(first, first));
  Refused(kg::CheckMulMatIdQPair(
      first, Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_IQ2_XS, 512, 128, 16), input, ids))));
  Refused(kg::CheckMulMatIdQPair(
      first, Bound(ggml_mul_mat_id(c(), b, New(GGML_TYPE_F32, 512, 1, 40), ids))));
  Refused(kg::CheckMulMatIdQPair(first,
                                 Bound(ggml_mul_mat_id(c(), b, input, New(GGML_TYPE_I32, 2, 40)))));
  Refused(kg::CheckMulMatIdQPair(
      first, Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_IQ2_XXS, 512, 256, 16), input, ids))));
  TensorArena::Bind(first, reinterpret_cast<std::uintptr_t>(b->data));
  Refused(kg::CheckMulMatIdQPair(first, second));
  for (const auto type : {GGML_TYPE_MXFP4, GGML_TYPE_NVFP4}) {
    auto* x = Bound(ggml_mul_mat_id(c(), New(type, 512, 128, 16), input, ids));
    auto* y = Bound(ggml_mul_mat_id(c(), New(type, 512, 128, 16), input, ids));
    Accepted(kg::CheckMulMatIdQPair(x, y));
    Accepted(kg::CheckMulMatIdQCompact(x));
    ASSERT_TRUE(ggml_prec_set_src(x, GGML_PREC_Q4, 1));
    Refused(kg::CheckMulMatIdQPair(x, y));
    ASSERT_TRUE(ggml_prec_set_src(y, GGML_PREC_Q4, 1));
    Accepted(kg::CheckMulMatIdQPair(x, y));
    Accepted(kg::CheckMulMatIdQCompact(x));
  }
  {
    auto* x = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_MXFP4, 512, 128, 64), input, ids));
    auto* y = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_MXFP4, 512, 128, 64), input, ids));
    ASSERT_TRUE(ggml_prec_set_src(x, GGML_PREC_F8, 1));
    Refused(kg::CheckMulMatIdQPair(x, y));
    ASSERT_TRUE(ggml_prec_set_src(y, GGML_PREC_F8, 1));
    Accepted(kg::CheckMulMatIdQPair(x, y));
    Accepted(kg::CheckMulMatIdQCompact(x));
  }
}

TEST_F(GgmlExtValidateTest, Iq2OccupancyTwoPairsKeepTheMeasuredGeometryAndOriginalValidation) {
  const auto pair = [&](ggml_type type, std::int64_t k, std::int64_t width, std::int64_t experts,
                        std::int64_t used, std::int64_t rows, bool broadcast = true) {
    auto* input = New(GGML_TYPE_F32, k, broadcast ? 1 : used, rows);
    auto* ids = New(GGML_TYPE_I32, used, rows);
    auto* first = Bound(ggml_mul_mat_id(c(), New(type, k, width, experts), input, ids));
    auto* second = Bound(ggml_mul_mat_id(c(), New(type, k, width, experts), input, ids));
    if (k % 256 == 0) {
      Accepted(kg::CheckMulMatIdQPair(first, second));
    }
    return std::pair{first, second};
  };
  auto [first, second] = pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 6, 4096);
  EXPECT_TRUE(kg::IsMulMatIdQPairIq2Occ2(first, second));
  EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(nullptr, second));
  EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(first, first));
  // Real router IDs are the six-row view of a 256-row argsort result.
  // Original map preparation already pays and respects this token stride.
  auto* routed_ids = first->src[2];
  routed_ids->nb[1] = 256 * sizeof(std::int32_t);
  routed_ids->nb[2] = routed_ids->nb[1] * 4096;
  routed_ids->nb[3] = routed_ids->nb[2];
  EXPECT_TRUE(kg::IsMulMatIdQPairIq2Occ2(first, second));
  // Any chunk from the compact list's 256 tokens to 4,096: a prompt's last,
  // partial chunk too.
  for (const std::int64_t tokens :
       {kg::kDsv4StagePairMinRows, std::int64_t{2047}, std::int64_t{2947}, kg::kDsv4StageMaxRows}) {
    const auto [a, b] = pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 6, tokens);
    EXPECT_TRUE(kg::IsMulMatIdQPairIq2Occ2(a, b)) << tokens;
  }
  EXPECT_TRUE(kg::IsMulMatIdQPairGluPair(first, second));
  // All Q8_1-activation MMQ types (IQ2_*, IQ3_*, IQ4_*, Q2_K..Q6_K, Q4_0..Q5_1,
  // Q8_0) gate/up experts write the activation too, for 16..1024 experts (the
  // occupancy-two IQ2_XXS-only IsMulMatIdQPairIq2Occ2 remains IQ2_XXS-specific).
  for (const auto& [a, b] : {pair(GGML_TYPE_IQ2_XS, 4096, 2048, 256, 6, 2947),
                             pair(GGML_TYPE_IQ2_S, 2560, 640, 512, 8, 512),
                             pair(GGML_TYPE_IQ3_XXS, 4096, 2048, 512, 8, 512),
                             pair(GGML_TYPE_IQ3_S, 2560, 640, 512, 8, 512),
                             pair(GGML_TYPE_IQ4_XS, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_IQ4_NL, 2048, 1536, 32, 4, 512),
                             pair(GGML_TYPE_Q2_K, 4096, 2048, 256, 6, 512),
                             pair(GGML_TYPE_Q3_K, 2048, 1536, 128, 6, 512),
                             pair(GGML_TYPE_Q4_0, 2048, 1536, 16, 1, 512),
                             pair(GGML_TYPE_Q4_1, 2048, 1536, 32, 2, 512),
                             pair(GGML_TYPE_Q4_K, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_Q5_0, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_Q5_1, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_Q5_K, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_Q6_K, 2048, 1536, 64, 4, 512),
                             pair(GGML_TYPE_Q8_0, 4096, 2048, 256, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 32, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 16, 1, 4096)}) {
    EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(a, b));
    EXPECT_TRUE(kg::IsMulMatIdQPairGluPair(a, b));
  }
  for (const auto& [a, b] : {pair(GGML_TYPE_IQ1_S, 4096, 2048, 256, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 1025, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 3000, 2048, 256, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 3000, 256, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 6, 255),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 6, 4097),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 6, 4096, false),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 15, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 384, 2048, 256, 6, 4096)}) {
    EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(a, b));
    EXPECT_FALSE(kg::IsMulMatIdQPairGluPair(a, b));
  }
  for (const auto& [a, b] : {pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 128, 6, 4096),
                             pair(GGML_TYPE_IQ2_XXS, 4096, 2048, 256, 5, 4096)}) {
    EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(a, b));
    EXPECT_TRUE(kg::IsMulMatIdQPairGluPair(a, b));
  }
  {
    const auto [a, b] = pair(GGML_TYPE_IQ2_XXS, 1024, 512, 64, 4, 4096);
    EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(a, b));
    EXPECT_TRUE(kg::IsMulMatIdQPairGluPair(a, b));
  }
  // Matched padded outputs satisfy the ordinary pair contract, while mismatched
  // token strides are refused and padded outputs do not enter the fixed
  // packed-output specialization.
  second->nb[2] += second->nb[1];
  Refused(kg::CheckMulMatIdQPair(first, second));
  first->nb[2] += first->nb[1];
  Accepted(kg::CheckMulMatIdQPair(first, second));
  EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(first, second));
  first->nb[2] -= first->nb[1];
  second->nb[2] -= second->nb[1];
  TensorArena::Bind(second, reinterpret_cast<std::uintptr_t>(first->data));
  EXPECT_FALSE(kg::IsMulMatIdQPairIq2Occ2(first, second));
}

TEST_F(GgmlExtValidateTest, PairWriteBacksArePlannedOnlyWhereNothingElseReadsWhatTheyLeave) {
  // DeepSeek V4's IQ2_XXS gate/up experts, their swiglu_clamp and the Q2_K
  // down product, at the measured shapes; a model of the GB10 device
  // conditions, without D2R (so the quantizing write-back applies).
  const std::int64_t tokens = kg::kDsv4StagePairMinRows;
  auto* x = New(GGML_TYPE_F32, 4096, 1, tokens);
  auto* routes = New(GGML_TYPE_I32, 6, tokens);
  auto* gate = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_IQ2_XXS, 4096, 2048, 256), x, routes));
  auto* up = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_IQ2_XXS, 4096, 2048, 256), x, routes));
  auto* glu = Bound(ggml_swiglu_clamp(c(), gate, up, 10.0F));
  auto* down = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_Q2_K, 2048, 4096, 256), glu, routes));
  ASSERT_TRUE(kg::MulMatIdQPairGluFits(up, gate, glu));
  ASSERT_TRUE(kg::MulMatIdQCompactPrequantFits(down, glu));
  Accepted(kg::CheckMulMatIdQPairGlu(up, gate, glu));
  Accepted(kg::CheckMulMatIdQCompactPrequant(down));
  // MXFP4 gate/up/down with GGML_PREC_F8 and SwiGLU (GLM-4.7-Flash / Mistral Small 4).
  {
    auto* mx = New(GGML_TYPE_F32, 2048, 1, tokens);
    auto* mroutes = New(GGML_TYPE_I32, 4, tokens);
    auto* mgate = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_MXFP4, 2048, 1536, 64), mx, mroutes));
    auto* mup = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_MXFP4, 2048, 1536, 64), mx, mroutes));
    auto* mglu = Bound(ggml_swiglu_split(c(), mgate, mup));
    auto* mdown = Bound(ggml_mul_mat_id(c(), New(GGML_TYPE_MXFP4, 1536, 2048, 64), mglu, mroutes));
    // Without GGML_PREC_F8, MXFP4 does not enter the MXFP8 GluPair path.
    EXPECT_FALSE(kg::IsMulMatIdQPairGluPair(mup, mgate));
    EXPECT_FALSE(kg::MulMatIdQPairGluFits(mup, mgate, mglu));
    ASSERT_TRUE(ggml_prec_set_src(mgate, GGML_PREC_F8, 1));
    ASSERT_TRUE(ggml_prec_set_src(mup, GGML_PREC_F8, 1));
    ASSERT_TRUE(ggml_prec_set_src(mdown, GGML_PREC_F8, 1));
    EXPECT_TRUE(kg::IsMulMatIdQPairGluPair(mup, mgate));
    EXPECT_TRUE(kg::MulMatIdQPairGluFits(mup, mgate, mglu));
    EXPECT_TRUE(kg::MulMatIdQCompactPrequantFits(mdown, mglu));
    Accepted(kg::CheckMulMatIdQPairGlu(mup, mgate, mglu));
    Accepted(kg::CheckMulMatIdQCompactPrequant(mdown));
  }
}

TEST_F(GgmlExtValidateTest, TheHadamardProductNeedsItsHintAndARowTheTransformTakes) {
  ggml_tensor* rotation = New(GGML_TYPE_F32, 128, 128);
  ggml_tensor* node =
      Bound(ggml_mul_mat(c(), rotation, New(GGML_TYPE_F32, 128, std::int64_t{64} * 5)));
  Refused(kg::CheckMulMatHadamard(node));  // no hint
  ggml_mul_mat_set_hint(node, GGML_HINT_SRC0_IS_HADAMARD);
  Accepted(kg::CheckMulMatHadamard(node));
  ggml_tensor* odd =
      Bound(ggml_mul_mat(c(), New(GGML_TYPE_F32, 96, 96), New(GGML_TYPE_F32, 96, 4)));
  ggml_mul_mat_set_hint(odd, GGML_HINT_SRC0_IS_HADAMARD);
  Refused(kg::CheckMulMatHadamard(odd));
}

TEST_F(GgmlExtValidateTest, ElementwiseOperationsTakePackedF32OfOneShape) {
  ggml_tensor* x = New(GGML_TYPE_F32, 4096, 3);
  for (ggml_tensor* (*build)(ggml_context*, ggml_tensor*) :
       {ggml_abs, ggml_sgn, ggml_neg, ggml_silu, ggml_tanh, ggml_relu, ggml_sigmoid, ggml_exp,
        ggml_softplus, ggml_sqrt, ggml_gelu, ggml_gelu_erf}) {
    Accepted(kg::CheckUnary(Bound(build(c(), x))));
  }
  Accepted(kg::CheckUnary(ggml_sigmoid_inplace(c(), x)));  // in place
  Accepted(kg::CheckUnary(ggml_gelu_inplace(c(), x)));
  Refused(kg::CheckUnary(Bound(ggml_gelu_quick(c(), x))));
  Refused(kg::CheckUnary(Bound(ggml_sqr(c(), x))));
  Refused(kg::CheckUnary(Bound(ggml_silu(c(), New(GGML_TYPE_F16, 4096, 3)))));
  // A strided view is not packed; nor is the unbound output.
  ggml_tensor* view = ggml_view_2d(c(), x, 2048, 3, x->nb[1], 0);
  Refused(kg::CheckUnary(Bound(ggml_silu(c(), view))));
  Refused(kg::CheckUnary(ggml_silu(c(), x)));

  Accepted(kg::CheckScale(Bound(ggml_scale_bias(c(), x, 0.5f, 1.0f))));
  Accepted(kg::CheckClamp(Bound(ggml_clamp(c(), x, -10.0f, 10.0f))));
  Refused(kg::CheckClamp(Bound(ggml_clamp(c(), x, 1.0f, -1.0f))));
  Accepted(kg::CheckFill(Bound(ggml_fill(c(), ggml_new_tensor_2d(c(), GGML_TYPE_F16, 100, 3),
                                         -std::numeric_limits<float>::infinity()))));
  Refused(kg::CheckFill(Bound(ggml_fill(c(), ggml_new_tensor_1d(c(), GGML_TYPE_F16, 1), 0.0f))
                            ->src[0]));  // not a fill node
  ggml_tensor* row = New(GGML_TYPE_F32, 64, 1);
  Accepted(kg::CheckRepeat(Bound(ggml_repeat_4d(c(), row, 64, 64, 3, 1))));
  ggml_tensor* a = New(GGML_TYPE_F32, 4, 4, 5);
  ggml_tensor* b = New(GGML_TYPE_F32, 1, 4, 5);
  Accepted(kg::CheckBinary(Bound(ggml_div(c(), a, b)), GGML_OP_DIV));
  Accepted(kg::CheckBinary(Bound(ggml_sub(c(), a, b)), GGML_OP_SUB));
  Accepted(kg::CheckSumRows(Bound(ggml_sum_rows(c(), x))));
  Refused(kg::CheckSumRows(Bound(ggml_sum_rows(c(), view))));
}

TEST_F(GgmlExtValidateTest, ConcatTakesOneUnblockedTypeIntoAPackedOutput) {
  ggml_tensor* a = New(GGML_TYPE_F16, 512, 100);
  ggml_tensor* b = New(GGML_TYPE_F16, 512, 28);
  Accepted(kg::CheckConcat(Bound(ggml_concat(c(), a, b, 1))));
  Accepted(kg::CheckConcat(
      Bound(ggml_concat(c(), New(GGML_TYPE_F32, 3, 4), New(GGML_TYPE_F32, 5, 4), 0))));
  // Past 65,535 channels (DeepSeek V4's window cells and compressed rows
  // from about 52K positions, RE-038): operands contiguous in their first
  // three dimensions take the contiguous kernel's one-dimensional grid; a
  // strided operand takes the per-row kernel, whose grid cannot.
  ggml_tensor* window = New(GGML_TYPE_F16, 512, 1, 53248);
  ggml_tensor* compressed = New(GGML_TYPE_F16, 512, 1, 13312);
  Accepted(kg::CheckConcat(Bound(ggml_concat(c(), window, compressed, 2))));
  ggml_tensor* wide = New(GGML_TYPE_F16, 1024, 1, 53248);
  ggml_tensor* strided = ggml_view_3d(c(), wide, 512, 1, 53248, wide->nb[1], wide->nb[2], 0);
  Refused(kg::CheckConcat(Bound(ggml_concat(c(), strided, compressed, 2))));
  Accepted(kg::CheckConcat(
      Bound(ggml_concat(c(), ggml_view_3d(c(), wide, 512, 1, 1024, wide->nb[1], wide->nb[2], 0),
                        New(GGML_TYPE_F16, 512, 1, 256), 2))));
  ggml_tensor* q = New(GGML_TYPE_Q8_0, 512, 4);
  Accepted(kg::CheckConcat(Bound(ggml_concat(c(), q, New(GGML_TYPE_Q8_0, 512, 4), 1))));
  Refused(kg::CheckConcat(Bound(ggml_concat(c(), q, New(GGML_TYPE_Q8_0, 512, 4), 0))));
  // Overlapping the output with an operand.
  ggml_tensor* over = ggml_concat(c(), a, b, 1);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(a->data));
  Refused(kg::CheckConcat(over));
}

TEST_F(GgmlExtValidateTest, RoutingTakesTheKernelsUpstreamWouldRun) {
  ggml_tensor* scores = New(GGML_TYPE_F32, 256, 7);
  Accepted(kg::CheckArgsort(Bound(ggml_argsort(c(), scores, GGML_SORT_ORDER_DESC))));
  EXPECT_EQ(kg::ArgsortSharedBytes(Bound(ggml_argsort(c(), scores, GGML_SORT_ORDER_DESC))),
            256U * 4U);
  EXPECT_EQ(kg::ArgsortSharedBytes(
                Bound(ggml_argsort(c(), New(GGML_TYPE_F32, 300, 1), GGML_SORT_ORDER_ASC))),
            512U * 4U);
  // CUB's sort, which upstream takes for longer rows, is not built.
  Refused(kg::CheckArgsort(
      Bound(ggml_argsort(c(), New(GGML_TYPE_F32, 2048, 2), GGML_SORT_ORDER_DESC))));
  Accepted(kg::CheckTopK(Bound(ggml_top_k(c(), New(GGML_TYPE_F32, 20000, 3), 512))));
  Refused(kg::CheckTopK(Bound(ggml_top_k(c(), New(GGML_TYPE_F16, 2000, 3), 512))));
  ggml_tensor* gate = New(GGML_TYPE_F32, 2048, 3);
  ggml_tensor* up = New(GGML_TYPE_F32, 2048, 3);
  Accepted(kg::CheckSwiGluClamp(Bound(ggml_swiglu_clamp(c(), gate, up, 10.0f))));
  Refused(kg::CheckSwiGluClamp(Bound(ggml_swiglu_split(c(), gate, up))));
}

TEST_F(GgmlExtValidateTest, RopeTakesTheModelsModesOffsetsAndPositions) {
  // DeepSeek V4: normal rotation of the last 64 of 512 channels.
  ggml_tensor* q = New(GGML_TYPE_F32, 512, 64, 5);
  ggml_tensor* positions = New(GGML_TYPE_I32, 5);
  ggml_tensor* rope = ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f,
                                    1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f);
  Bound(ggml_rope_set_offset(rope, 448));
  Accepted(kg::CheckRopeExt(rope));
  ggml_tensor* back = ggml_rope_ext_back(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f,
                                         1.0f / 16.0f, 1.0f, 1.0f, 32.0f, 1.0f);
  Bound(ggml_rope_set_offset(back, 448));
  Accepted(kg::CheckRopeExt(back));
  // Rotating past the head, or with an odd offset.
  ggml_tensor* past = ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f, 1.0f, 0.0f,
                                    1.0f, 32.0f, 1.0f);
  Bound(ggml_rope_set_offset(past, 480));
  Refused(kg::CheckRopeExt(past));
  ggml_tensor* odd = ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f, 1.0f, 0.0f,
                                   1.0f, 32.0f, 1.0f);
  Bound(ggml_rope_set_offset(odd, 3));
  Refused(kg::CheckRopeExt(odd));
  // Qwen3.8: interleaved multi-section rotation, four positions per token.
  std::array<int, GGML_MROPE_SECTIONS> sections = {11, 11, 10, 0};
  ggml_tensor* x = New(GGML_TYPE_F32, 256, 24, 5);
  Accepted(kg::CheckRopeExt(
      Bound(ggml_rope_multi(c(), x, New(GGML_TYPE_I32, 20), nullptr, 64, sections.data(),
                            GGML_ROPE_TYPE_IMROPE, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  // No position section: the launcher asserts one.
  std::array<int, GGML_MROPE_SECTIONS> empty = {0, 0, 0, 32};
  Refused(kg::CheckRopeExt(
      Bound(ggml_rope_multi(c(), x, New(GGML_TYPE_I32, 20), nullptr, 64, empty.data(),
                            GGML_ROPE_TYPE_MROPE, 262144, 1e7f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  // Forward normal rotation without an offset accepts packed [n_dims / 2]
  // frequency factors (Llama 3.1/3.2); offsets, backward rotation and MROPE
  // refuse them.
  Accepted(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, New(GGML_TYPE_F32, 32), 64, 0,
                                                65536, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  ggml_tensor* offset_factors = ggml_rope_ext(c(), q, positions, New(GGML_TYPE_F32, 32), 64, 0,
                                              65536, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
  Bound(ggml_rope_set_offset(offset_factors, 448));
  Refused(kg::CheckRopeExt(offset_factors));
  Refused(
      kg::CheckRopeExt(Bound(ggml_rope_ext_back(c(), q, positions, New(GGML_TYPE_F32, 32), 64, 0,
                                                65536, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  // MROPE/IMROPE rejects non-zero ext_factor (YaRN or Llama 3).
  Refused(kg::CheckRopeExt(
      Bound(ggml_rope_multi(c(), x, New(GGML_TYPE_I32, 20), nullptr, 64, sections.data(),
                            GGML_ROPE_TYPE_IMROPE, 262144, 1e7f, 1.0f, 1.0f, 1.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(
      Bound(ggml_rope_multi(c(), x, New(GGML_TYPE_I32, 20), nullptr, 64, sections.data(),
                            GGML_ROPE_TYPE_IMROPE, 262144, 1e7f, 1.0f, -1.0f, 1.0f, 32.0f, 1.0f))));
  // Non-finite or non-positive scales/denominators are rejected.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, nan, 1.0f,
                                               0.0f, 1.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 0.0f, 1.0f,
                                               0.0f, 1.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f,
                                               0.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f,
                                               1.0f, 0.0f, 0.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 0, 10000.0f,
                                               0.25f, 1.0f, 1.0f, 32.0f, 1.0f))));
  Refused(kg::CheckRopeExt(Bound(ggml_rope_ext(c(), q, positions, nullptr, 64, 0, 65536, 10000.0f,
                                               0.25f, 1.0f, 1.0f, 1.0f, 1.0f))));
}

TEST_F(GgmlExtValidateTest, LegacyProductsRequireReadablePaddingAndValidOperands) {
  for (const ggml_type type :
       {GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ4_NL}) {
    auto* w = New(type, 704, 2816, 128);
    auto* x = New(GGML_TYPE_F32, 704, 8, 4);
    auto* ids = New(GGML_TYPE_I32, 8, 4);
    auto* node = Bound(ggml_mul_mat_id(c(), w, x, ids));
    Refused(kg::CheckMulMatIdQ(node));
    kg::MarkRowPaddingReadable(w);
    Accepted(kg::CheckMulMatIdQ(node));
    auto* half = New(GGML_TYPE_F16, 704, 8, 4);
    Refused(kg::CheckMulMatIdQ(Bound(ggml_mul_mat_id(c(), w, half, ids))));
    ids->ne[0] = 7;
    Refused(kg::CheckMulMatIdQ(node));
    ids->ne[0] = 8;
    w->nb[2] += 1;
    Refused(kg::CheckMulMatIdQ(node));
  }
}

TEST_F(GgmlExtValidateTest, ProductBlockOffsetsIncludeAllUsedDimensionsAndTheFinalStep) {
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    SCOPED_TRACE(ggml_type_name(type));
    for (const std::int64_t k : {512, 768}) {
      for (const int axis : {2, 3}) {
        SCOPED_TRACE(k);
        SCOPED_TRACE(axis);
        auto* w = New(type, k, 128, axis == 2 ? 3 : 1, axis == 3 ? 3 : 1);
        auto* x = New(GGML_TYPE_F32, k, 1, axis == 2 ? 3 : 1, axis == 3 ? 3 : 1);
        auto* node = Bound(ggml_mul_mat(c(), w, x));
        // Far-separated fictional bindings accommodate even the largest
        // quant-block size without overlapping another operand.
        TensorArena::Bind(w, 1ULL << 40);
        TensorArena::Bind(x, 1ULL << 44);
        TensorArena::Bind(node, 1ULL << 46);
        kg::MarkRowPaddingReadable(w);
        const auto block = static_cast<std::uint64_t>(ggml_blck_size(type));
        const auto size = ggml_type_size(type);
        const std::uint64_t row_blocks = static_cast<std::uint64_t>(k) / block;
        const std::uint64_t tail_blocks = static_cast<std::uint64_t>(512 - k % 512) % 512 / block;
        // Last used index = 2*pitch + 128*row_blocks + tail - 1.
        // At K512 this is exactly INT32_MAX; short rows include their
        // final padded step. No bound uses a product of unused strides.
        const std::uint64_t pitch = ((1ULL << 31) - 128 * row_blocks - tail_blocks) / 2;
        w->nb[axis] = pitch * size;
        if (axis == 2) {
          w->nb[3] = w->nb[2];  // unused sample stride
        }
        Accepted(kg::CheckMulMatQ(node));
        w->nb[axis] += size;
        Refused(kg::CheckMulMatQ(node));
        if (axis == 2) {
          auto* input = New(GGML_TYPE_F32, k, 2, 1);
          auto* ids = New(GGML_TYPE_I32, 2, 1);
          auto* routed = Bound(ggml_mul_mat_id(c(), w, input, ids));
          TensorArena::Bind(input, 1ULL << 44);
          TensorArena::Bind(ids, 1ULL << 45);
          TensorArena::Bind(routed, 1ULL << 46);
          Refused(kg::CheckMulMatIdQ(routed));
          w->nb[axis] -= size;
          Accepted(kg::CheckMulMatIdQ(routed));
          input->ne[1] = 1;  // broadcast instead of independent slots
          Accepted(kg::CheckMulMatIdQ(routed));
          w->nb[axis] += size;
          Refused(kg::CheckMulMatIdQ(routed));
        }
      }
    }
  }
}

TEST_F(GgmlExtValidateTest, PairedProductsCheckBothCombinedWeightBlockSpans) {
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    if (type == GGML_TYPE_MXFP4 || type == GGML_TYPE_NVFP4) {
      continue;  // these formats have no paired implementation
    }
    SCOPED_TRACE(ggml_type_name(type));
    for (const bool routed : {false, true}) {
      auto* a = New(type, 512, 128, routed ? 3 : 1);
      auto* b = New(type, 512, 128, routed ? 3 : 1);
      auto* x = New(GGML_TYPE_F32, 512, routed ? 2 : 64);
      auto* ids = New(GGML_TYPE_I32, 2);
      auto* first = Bound(routed ? ggml_mul_mat_id(c(), a, x, ids) : ggml_mul_mat(c(), a, x));
      auto* second = Bound(routed ? ggml_mul_mat_id(c(), b, x, ids) : ggml_mul_mat(c(), b, x));
      TensorArena::Bind(a, 1ULL << 40);
      TensorArena::Bind(b, 1ULL << 43);
      TensorArena::Bind(x, 1ULL << 44);
      TensorArena::Bind(ids, 1ULL << 45);
      TensorArena::Bind(first, 1ULL << 46);
      TensorArena::Bind(second, 1ULL << 47);
      const auto check = [&](const ggml_tensor* left, const ggml_tensor* right) {
        return routed ? kg::CheckMulMatIdQPair(left, right)
                      : kg::CheckMulMatQPairDense(left, right);
      };
      Accepted(check(first, second));
      const int axis = routed ? 2 : 1;
      b->nb[axis] = (1ULL << 30) * ggml_type_size(type);
      if (routed) {
        b->nb[3] = b->nb[2];
      }
      Refused(check(first, second));
      Refused(check(second, first));
    }
  }
}

TEST_F(GgmlExtValidateTest, OrdinaryMmvqRequiresWholeSelectedOutputRowBlocks) {
  for (const ggml_type type : kg::QuantizedWeightTypes()) {
    auto* w = New(type, 512, 129);
    auto* x = New(GGML_TYPE_F32, 512, 1);
    auto* node = Bound(ggml_mul_mat(c(), w, x));
    Accepted(kg::CheckMmvqRowFootprint(node, 1));
    Refused(kg::CheckMmvqRowFootprint(node, 2));
    Refused(kg::CheckMmvqRowFootprint(node, 4));
    Refused(kg::CheckMmvqRowFootprint(node, 0));
    w->ne[1] = 130;
    Accepted(kg::CheckMmvqRowFootprint(node, 2));
    Refused(kg::CheckMmvqRowFootprint(node, 4));
    w->ne[1] = 132;
    Accepted(kg::CheckMmvqRowFootprint(node, 4));
  }
}

TEST_F(GgmlExtValidateTest, GathersAndScattersTakeTheModelsTypes) {
  Accepted(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_Q5_K, 4096, 129280), New(GGML_TYPE_I32, 5)))));
  Accepted(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_I32, 6, 129280), New(GGML_TYPE_I32, 5)))));
  // Whole 32-element blocks are accepted for Q8_0; IQ4_NL still requires 256-element super-blocks.
  Accepted(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_Q8_0, 96, 10), New(GGML_TYPE_I32, 5)))));
  Refused(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_IQ4_NL, 96, 10), New(GGML_TYPE_I32, 5)))));
  Accepted(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_Q4_1, 4096, 10), New(GGML_TYPE_I32, 5)))));
  // A product type GGML's get_rows has no case for (getrows.cu aborts).
  Refused(kg::CheckGetRowsExt(
      Bound(ggml_get_rows(c(), New(GGML_TYPE_NVFP4, 4096, 10), New(GGML_TYPE_I32, 5)))));
  ggml_tensor* mask = New(GGML_TYPE_F16, 1, 3072);
  Accepted(kg::CheckSetRowsExt(
      ggml_set_rows(c(), mask, New(GGML_TYPE_F16, 1, 5), New(GGML_TYPE_I32, 5))));
  Accepted(kg::CheckSetRowsExt(ggml_set_rows(c(), New(GGML_TYPE_F32, 64, 10),
                                             New(GGML_TYPE_F32, 64, 3), New(GGML_TYPE_I64, 3))));
  // F16 rows into F32 have no kernel.
  Refused(kg::CheckSetRowsExt(ggml_set_rows(c(), New(GGML_TYPE_F32, 64, 10),
                                            New(GGML_TYPE_F16, 64, 3), New(GGML_TYPE_I32, 3))));
}

TEST_F(GgmlExtValidateTest, LinearAttentionTakesQwen38sShapes) {
  // The causal convolution: 10,240 channels, kernel 4; up to 32 tokens, or
  // whole 32-token blocks past that (RE-032: the long-token kernel's last
  // block of 40 tokens would load past the window).
  for (const std::int64_t tokens : {1, 7, 32, 64, 96}) {
    Accepted(kg::CheckSsmConv(Bound(ggml_ssm_conv(c(), New(GGML_TYPE_F32, 3 + tokens, 10240, 1),
                                                  New(GGML_TYPE_F32, 4, 10240)))));
  }
  for (const std::int64_t tokens : {33, 40, 63, 65}) {
    Refused(kg::CheckSsmConv(Bound(ggml_ssm_conv(c(), New(GGML_TYPE_F32, 3 + tokens, 10240, 1),
                                                 New(GGML_TYPE_F32, 4, 10240)))));
  }
  // A kernel size without an instance, and channels not in blocks of 128.
  Refused(kg::CheckSsmConv(Bound(
      ggml_ssm_conv(c(), New(GGML_TYPE_F32, 5 + 40, 10240, 1), New(GGML_TYPE_F32, 6, 10240)))));
  Refused(kg::CheckSsmConv(
      Bound(ggml_ssm_conv(c(), New(GGML_TYPE_F32, 3 + 40, 1000, 1), New(GGML_TYPE_F32, 4, 1000)))));
  // The gated delta rule: 16 query/key heads and 48 value heads of 128.
  const auto gdn = [this](std::int64_t s, std::int64_t hk) {
    return Bound(
        ggml_gated_delta_net_ext(c(), New(GGML_TYPE_F32, s, hk, 6, 1), New(GGML_TYPE_F32, s, hk, 6, 1),
                             New(GGML_TYPE_F32, s, 48, 6, 1), New(GGML_TYPE_F32, 1, 48, 6, 1),
                             New(GGML_TYPE_F32, 1, 48, 6, 1), New(GGML_TYPE_F32, s, s, 48, 1), nullptr, nullptr, nullptr, nullptr, false));
  };
  Accepted(kg::CheckGatedDeltaNet(gdn(128, 16)));
  Refused(kg::CheckGatedDeltaNet(gdn(96, 16)));  // no kernel for 96
  Refused(kg::CheckGatedDeltaNet(gdn(128, 5)));  // 48 heads are not a multiple of 5
}

TEST_F(GgmlExtValidateTest, DeepSeekV4sIndexerAndHyperConnectionsFollowTheirShapes) {
  const auto indexer = [this](std::int64_t heads, ggml_type key) {
    return Bound(ggml_lightning_indexer(
        c(), New(GGML_TYPE_F32, 128, heads, 5, 1), New(key, 128, 1, 1000, 1),
        New(GGML_TYPE_F32, heads, 5, 1, 1), New(GGML_TYPE_F16, 1000, 5, 1, 1)));
  };
  Accepted(kg::CheckLightningIndexer(indexer(64, GGML_TYPE_F16)));
  Accepted(kg::CheckLightningIndexer(indexer(32, GGML_TYPE_F16)));
  Refused(kg::CheckLightningIndexer(indexer(16, GGML_TYPE_F16)));   // no kernel
  Refused(kg::CheckLightningIndexer(indexer(64, GGML_TYPE_Q8_0)));  // tensor-core F16 keys only

  Accepted(kg::CheckHcComb(Bound(ggml_dsv4_hc_comb(
      c(), New(GGML_TYPE_F32, 24, 5), New(GGML_TYPE_F32, 3), New(GGML_TYPE_F32, 24), 1e-6f, 20))));
  ggml_tensor* x = New(GGML_TYPE_F32, 4096, 4, 5);
  Accepted(kg::CheckHcPre(Bound(ggml_dsv4_hc_pre(c(), x, New(GGML_TYPE_F32, 4, 5)))));
  ggml_tensor* pre3 = Bound(ggml_dsv4_hc_pre(c(), New(GGML_TYPE_F32, 4096, 3, 5),
                                             New(GGML_TYPE_F32, 3, 5)));  // 3 streams
  Accepted(kg::CheckHcPre(pre3));
  pre3->src[1]->ne[0] = 4;  // mismatched streams
  Refused(kg::CheckHcPre(pre3));
  pre3->src[1]->ne[0] = 3;
  pre3->op_params[1] = 1;  // gated unsupported
  Refused(kg::CheckHcPre(pre3));
  pre3->op_params[1] = 0;
  pre3->op_params[0] = std::bit_cast<std::int32_t>(0.5f);  // scale != 1.0 unsupported
  Refused(kg::CheckHcPre(pre3));
  pre3->op_params[0] = std::bit_cast<std::int32_t>(1.0f);
  Accepted(kg::CheckHcPre(pre3));

  Accepted(kg::CheckHcPost(
      Bound(ggml_dsv4_hc_post(c(), New(GGML_TYPE_F32, 4096, 5), x, New(GGML_TYPE_F32, 4, 5),
                              New(GGML_TYPE_F32, 4, 4, 5)))));
  ggml_tensor* post3 =
      Bound(ggml_dsv4_hc_post(c(), New(GGML_TYPE_F32, 256, 5), New(GGML_TYPE_F32, 256, 3, 5),
                              New(GGML_TYPE_F32, 3, 5), New(GGML_TYPE_F32, 3, 3, 5)));
  Accepted(kg::CheckHcPost(post3));
  post3->src[2]->ne[0] = 4;  // mismatched streams
  Refused(kg::CheckHcPost(post3));
  post3->src[2]->ne[0] = 3;
}

// RE-030: the tensor-core kernels read a whole group of 8 sinks from each
// group's first query head, so sinks need a multiple of 8 query heads per KV
// head, whatever the head size, row count or sparse gather.
TEST_F(GgmlExtValidateTest, SinksNeedWholeGroupsOfEightQueryHeads) {
  const auto attention = [this](std::int64_t head, std::int64_t heads, std::int64_t kv_heads,
                                std::int64_t rows, std::int64_t cells, bool sinks) {
    ggml_tensor* k = New(GGML_TYPE_F16, head, cells, kv_heads);
    ggml_tensor* node = ggml_flash_attn_ext(c(), New(GGML_TYPE_F32, head, rows, heads), k, k,
                                            New(GGML_TYPE_F16, cells, rows), 0.1f, 0.0f, 0.0f);
    if (sinks) {
      ggml_flash_attn_ext_set_sinks(node, New(GGML_TYPE_F32, heads));
    }
    return Bound(node);
  };
  Accepted(kg::CheckFlashAttnMma(attention(512, 64, 1, 1, 256, true)));
  Accepted(kg::CheckFlashAttnMma(attention(256, 32, 2, 3, 512, true)));
  Accepted(kg::CheckFlashAttnMma(attention(256, 24, 2, 1, 256, false)));
  Refused(kg::CheckFlashAttnMma(attention(256, 24, 2, 1, 256, true)));  // 12 per KV head
  Refused(kg::CheckFlashAttnMma(attention(512, 20, 1, 9, 256, true)));  // 20
  Refused(kg::CheckFlashAttnMma(attention(512, 60, 5, 1, 256, true)));  // 12, last group short
  ggml_tensor* sparse = attention(512, 36, 3, 1, 4096, true);           // 12, sparse-eligible
  ggml_flash_attn_ext_set_n_kv_max(sparse, 256);
  Refused(kg::CheckFlashAttnMma(sparse));
}

TEST_F(GgmlExtValidateTest, HcPrepBf16AndMoeCombineHcPrepValidation) {
  constexpr std::int64_t width = 64;
  constexpr std::int64_t hc = 4;
  constexpr std::int64_t rows = 8;
  constexpr std::int64_t used = 4;

  ggml_tensor* x = New(GGML_TYPE_F32, width, hc, rows);
  ggml_tensor* norm = New(GGML_TYPE_F32, width * hc);
  ggml_tensor* inject = New(GGML_TYPE_BF16, width * hc, hc);
  ggml_tensor* logits_in = New(GGML_TYPE_F32, hc, rows);

  // Valid MoeCombine -> HcPrep pair.
  ggml_tensor* down = New(GGML_TYPE_BF16, width, used, rows);
  ggml_tensor* ids = New(GGML_TYPE_I32, used, rows);
  ggml_tensor* down_scale = New(GGML_TYPE_F32, 8);
  ggml_tensor* weights = New(GGML_TYPE_F32, 1, used, rows);
  ggml_tensor* shared = New(GGML_TYPE_F32, width, rows);
  ggml_tensor* gate = New(GGML_TYPE_F32, 1, rows);
  ggml_tensor* combine =
      Bound(kg::MoeCombine(c(), down, ids, down_scale, weights, shared, gate));
  ggml_tensor* prep = Bound(kg::HcPrep(c(), x, norm, inject, combine, logits_in, 1e-6f));

  Accepted(kg::CheckHcPrepBf16(prep, false, true));
  Accepted(kg::CheckHcPrepBf16(prep, true, true));
  Accepted(kg::CheckHcPrepBf16(prep, true, false));
  Accepted(kg::CheckMoeCombineHcPrep(combine, prep));
  EXPECT_TRUE(kg::MoeCombineHcPrepPairs(combine, prep));

  // combine=false refuses bf16_out=true, accepts bf16_in=true/bf16_out=false.
  ggml_tensor* no_combine = Bound(kg::HcPrep(c(), x, norm, inject, nullptr, nullptr, 1e-6f));
  Refused(kg::CheckHcPrepBf16(no_combine, false, true));
  Refused(kg::CheckHcPrepBf16(no_combine, true, true));
  Accepted(kg::CheckHcPrepBf16(no_combine, true, false));
  Refused(kg::CheckMoeCombineHcPrep(combine, no_combine));

  // hc != 4 refuses compact BF16 HC streams.
  ggml_tensor* x2 = New(GGML_TYPE_F32, width, 2, rows);
  ggml_tensor* norm2 = New(GGML_TYPE_F32, width * 2);
  ggml_tensor* inject2 = New(GGML_TYPE_BF16, width * 2, 2);
  ggml_tensor* logits2 = New(GGML_TYPE_F32, 2, rows);
  ggml_tensor* prep2 = Bound(kg::HcPrep(c(), x2, norm2, inject2, combine, logits2, 1e-6f));
  Refused(kg::CheckHcPrepBf16(prep2, false, true));
  Refused(kg::CheckMoeCombineHcPrep(combine, prep2));

  // Non-zero cumulative view offset on prep_out must be refused.
  ggml_tensor* big_combine = Bound(kg::MoeCombine(c(), New(GGML_TYPE_BF16, width, used, rows + 1),
                                                  New(GGML_TYPE_I32, used, rows + 1), down_scale,
                                                  New(GGML_TYPE_F32, 1, used, rows + 1),
                                                  New(GGML_TYPE_F32, width, rows + 1),
                                                  New(GGML_TYPE_F32, 1, rows + 1)));
  ggml_tensor* shifted_view = ggml_view_2d(c(), big_combine, width, rows, big_combine->nb[1],
                                           static_cast<std::size_t>(big_combine->nb[1]));
  ggml_tensor* nested_view =
      ggml_view_2d(c(), shifted_view, width, rows, shifted_view->nb[1], 0);
  shifted_view->data = static_cast<char*>(big_combine->data) + big_combine->nb[1];
  nested_view->data = shifted_view->data;
  ggml_tensor* prep_shifted =
      Bound(kg::HcPrep(c(), x, norm, inject, nested_view, logits_in, 1e-6f));
  Refused(kg::CheckMoeCombineHcPrep(big_combine, prep_shifted));

  // Overlapping prep output with a combine input must be refused.
  ggml_tensor* prep_overlap = kg::HcPrep(c(), x, norm, inject, combine, logits_in, 1e-6f);
  prep_overlap->data = down->data;
  Refused(kg::CheckMoeCombineHcPrep(combine, prep_overlap));
}

}  // namespace
