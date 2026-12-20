// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

// The GGML-derived implementations' operand checks (kernels/ggml/
// validate.h), in every profile and without a GPU: the dense Qwen2 shapes
// pass, and malformed shapes, boundary sizes, misalignment, stale views
// and aliasing are refused; the cuBLAS path's plans follow upstream's
// launcher and draw the scratch GGML's pool recorded in P0; the launchers'
// variant choices that follow from the operands (get_rows' vector kernel,
// cont's copy) are predicted. GgmlFusionTest checks upstream's fusion
// gates (kernels/ggml/fusion.h) on GGML graphs of Qwen2's layer. Nothing
// here touches the addresses bound.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "ggml.h"
#include "kernels/ggml/fusion.h"
#include "kernels/ggml/graph_read_index.h"
#include "kernels/ggml/llmp_ops.h"
#include "kernels/ggml/plan_step.h"
#include "kernels/ggml/set_rows_group.h"
#include "kernels/ggml/tensors.h"
#include "kernels/ggml/validate.h"
#include "kernels/ggml/validate_ext.h"

namespace {

using llmp::kernels::ggml::CheckBinary;
using llmp::kernels::ggml::CheckClearOf;
using llmp::kernels::ggml::CheckCont;
using llmp::kernels::ggml::CheckGetRows;
using llmp::kernels::ggml::CheckMulMat;
using llmp::kernels::ggml::CheckMulMatCublas;
using llmp::kernels::ggml::CheckMulMatCublasQ;
using llmp::kernels::ggml::CheckMulMatCublasQOperands;
using llmp::kernels::ggml::CheckMulMatF;
using llmp::kernels::ggml::CheckMulMatVecBias;
using llmp::kernels::ggml::CheckMulMatVecGlu;
using llmp::kernels::ggml::CheckRmsNorm;
using llmp::kernels::ggml::CheckRmsNormMul;
using llmp::kernels::ggml::CheckRmsNormThenMul;
using llmp::kernels::ggml::CheckRope;
using llmp::kernels::ggml::CheckRopeSetRows;
using llmp::kernels::ggml::CheckSetRows;
using llmp::kernels::ggml::CheckSoftMax;
using llmp::kernels::ggml::CheckSwiGlu;
using llmp::kernels::ggml::ContCopy;
using llmp::kernels::ggml::CublasGemm;
using llmp::kernels::ggml::CublasOperand;
using llmp::kernels::ggml::FusionMemoryClear;
using llmp::kernels::ggml::GetRowsVectorized;
using llmp::kernels::ggml::GraphOrder;
using llmp::kernels::ggml::KernelError;
using llmp::kernels::ggml::MulMatAddFusionAt;
using llmp::kernels::ggml::MulMatGluFusionAt;
using llmp::kernels::ggml::RopeSetRowsFusionAt;
using llmp::kernels::ggml::SoftMaxSharedBytes;
using llmp::kernels::ggml::TensorArena;

constexpr std::int64_t kWidth = 896;
constexpr std::uint64_t kBase = 1ULL << 40;  // never dereferenced
constexpr std::uint64_t kSlot = 1ULL << 36;  // far enough apart for any operand here

class GgmlValidateTest : public ::testing::Test {
 protected:
  ggml_context* context() { return arena_.context(); }
  // A tensor bound to its own slot, clear of every other.
  ggml_tensor* Bound(ggml_tensor* tensor) {
    TensorArena::Bind(tensor, kBase + (next_++ * kSlot));
    return tensor;
  }
  ggml_tensor* F32(std::int64_t ne0, std::int64_t ne1 = 1) {
    return Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F32, ne0, ne1));
  }
  template <typename T>
  static void Rejected(const std::expected<T, llmp::kernels::ggml::KernelFailure>& checked) {
    ASSERT_FALSE(checked.has_value());
    EXPECT_EQ(checked.error().error, KernelError::kRejected);
  }

  TensorArena arena_ = TensorArena::Create(64).value();
  std::uint64_t next_ = 0;
};

TEST_F(GgmlValidateTest, QsaSelectionAcceptsOnlyItsActualBf16IndexedUpdate) {
  namespace kg = llmp::kernels::ggml;
  auto* blocks = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_BF16, 128, 5));
  auto* values = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_BF16, 128, 3));
  auto* ids = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_I64, 3));
  auto* store = ggml_set_rows(context(), blocks, values, ids);
  ASSERT_TRUE(kg::CheckSetRowsExt(store));
  auto* q = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, 128, 4, 1));
  auto* positions = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_I32, 1));
  auto* top = Bound(kg::QsaTopK(context(), q, blocks, positions, store, 3, 4, 2));
  ASSERT_TRUE(kg::CheckQsaTopK(top));
  const ggml_tensor held = *store;
  auto* foreign = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_BF16, 128, 5));
  for (int mutation = 0; mutation < 7; ++mutation) {
    SCOPED_TRACE(mutation);
    *store = held;
    switch (mutation) {
      case 0:
        store->src[2] = foreign;
        break;
      case 1:
        store->view_src = foreign;
        break;
      case 2:
        store->view_offs = 2;
        break;
      case 3:
        store->data = foreign->data;
        break;
      case 4:
        store->nb[1] += 2;
        break;
      case 5:
        store->ne[1] -= 1;
        break;
      case 6:
        store->src[0] = blocks;
        break;
    }
    Rejected(kg::CheckQsaTopK(top));
  }
  *store = held;
  // A different index type is legal for the generic copy, but is not the
  // canonical typed block-store dependency emitted by the token builder.
  ids->type = GGML_TYPE_I32;
  Rejected(kg::CheckQsaTopK(top));
  ids->type = GGML_TYPE_I64;
  values->type = GGML_TYPE_F16;
  Rejected(kg::CheckSetRowsExt(store));
  values->type = GGML_TYPE_BF16;
  auto* old = values->data;
  values->data = blocks->data;
  Rejected(kg::CheckSetRowsExt(store));
  values->data = old;
  EXPECT_TRUE(kg::CheckQsaTopK(top));
}

TEST_F(GgmlValidateTest, ConvertAcceptsScalarSourceStridesAndRejectsUnsafeDomains) {
  namespace kg = llmp::kernels::ggml;
  for (const auto source_type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
    SCOPED_TRACE(source_type);
    const auto destination_type = source_type == GGML_TYPE_F32 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    auto* source = Bound(ggml_new_tensor_4d(context(), source_type, 32, 64, 1, 1));
    auto* destination = Bound(ggml_new_tensor_4d(context(), destination_type, 32, 64, 1, 1));
    auto* copy = ggml_cpy(context(), source, destination);
    ASSERT_TRUE(kg::CheckConvert(copy));
    // Ordinary component startup produces this legal dense layout: dimension
    // two has extent one, so its stride is never used by the flat copy kernel.
    source->nb[2] = source->nb[1];
    destination->nb[2] = destination->nb[1];
    copy->nb[2] = destination->nb[2];
    ASSERT_TRUE(ggml_is_contiguous(source));
    ASSERT_TRUE(ggml_is_contiguous(destination));
    EXPECT_TRUE(kg::CheckConvert(copy));

    source->nb[1] += source->nb[0];
    EXPECT_FALSE(ggml_is_contiguous(source));
    EXPECT_TRUE(kg::CheckConvert(copy));
    source->nb[1] += 1;
    Rejected(kg::CheckConvert(copy));
    source->nb[1] -= 1;
    source->nb[1] -= source->nb[0];
    destination->nb[1] += destination->nb[0];
    copy->nb[1] = destination->nb[1];
    EXPECT_FALSE(ggml_is_contiguous(destination));
    Rejected(kg::CheckConvert(copy));
    destination->nb[1] -= destination->nb[0];
    copy->nb[1] = destination->nb[1];
    ASSERT_TRUE(kg::CheckConvert(copy));

    const auto old_stride = source->nb[1];
    source->nb[1] = static_cast<std::size_t>(INT64_MAX) / 2;
    source->nb[1] -= source->nb[1] % ggml_type_size(source_type);
    Rejected(kg::CheckConvert(copy));
    source->nb[1] = old_stride;
    const auto old_count = source->ne[2];
    source->ne[2] = INT64_MAX;
    source->nb[2] = 0;
    Rejected(kg::CheckConvert(copy));
    source->ne[2] = old_count;
    source->nb[2] = source->nb[1];
    copy->view_offs = ggml_type_size(destination_type);
    Rejected(kg::CheckConvert(copy));
    copy->view_offs = 0;
    ASSERT_TRUE(kg::CheckConvert(copy));

    TensorArena::Bind(destination, reinterpret_cast<std::uintptr_t>(source->data));
    TensorArena::Bind(copy, reinterpret_cast<std::uintptr_t>(destination->data));
    Rejected(kg::CheckConvert(copy));
  }
  auto* parent = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 32, 65));
  auto* view = ggml_view_2d(context(), parent, 32, 64, parent->nb[1], 0);
  auto* destination = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F32, 32, 64));
  auto* copy = ggml_cpy(context(), view, destination);
  ASSERT_TRUE(llmp::kernels::ggml::CheckConvert(copy));
  view->nb[1] += 2;
  Rejected(
      llmp::kernels::ggml::CheckConvert(copy));  // Current pointer, but last row exceeds the owner.
}

TEST_F(GgmlValidateTest, FloatAddHalfUsesEachOperandWidthAndRejectsWrongAliases) {
  ggml_tensor* x = F32(32, 3);
  ggml_tensor* parent = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 33, 3));
  ggml_tensor* half = ggml_view_2d(context(), parent, 32, 3, parent->nb[1], 2);
  ggml_tensor* sum = Bound(ggml_add(context(), x, half));
  ASSERT_TRUE(CheckBinary(sum, GGML_OP_ADD));  // RHS is 2-byte, not 4-byte aligned.
  const auto width = half->nb[0];
  half->nb[0] = 4;
  Rejected(CheckBinary(sum, GGML_OP_ADD));
  half->nb[0] = width;
  half->type = GGML_TYPE_BF16;
  Rejected(CheckBinary(sum, GGML_OP_ADD));
  half->type = GGML_TYPE_F16;
  const auto pointer = sum->data;
  TensorArena::Bind(sum, reinterpret_cast<std::uintptr_t>(half->data));
  Rejected(CheckBinary(sum, GGML_OP_ADD));  // Equal address is not F32/F16 in-place identity.
  sum->data = pointer;
  auto* product = Bound(ggml_mul(context(), x, half));
  Rejected(CheckBinary(product, GGML_OP_MUL));  // No new mixed multiply admission.
}

TEST_F(GgmlValidateTest, QsaPrepUsesLogicalRowsWithinPaddedPhysicalBacking) {
  auto* parent = F32(256, 24);
  auto* logical = ggml_view_2d(context(), parent, 256, 17, parent->nb[1], 0);
  auto* weight = F32(64);
  auto* positions = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_I32, 4 * 17));
  auto* prep = Bound(
      llmp::kernels::ggml::QsaPrep(context(), logical, weight, positions, 64, 2, 128, 1e-6f, 0.9f));
  ASSERT_TRUE(llmp::kernels::ggml::CheckQsaPrep(prep));
  EXPECT_EQ(prep->ne[2], 17);
  EXPECT_EQ(parent->ne[1], 24);
  positions->ne[0] = 16;
  Rejected(llmp::kernels::ggml::CheckQsaPrep(prep));
}

TEST_F(GgmlValidateTest, TheDenseQwen2ShapesPass) {
  ggml_tensor* x = F32(kWidth, 5);
  ggml_tensor* w = F32(kWidth);
  ggml_tensor* norm = Bound(ggml_rms_norm(context(), x, 1e-6f));
  EXPECT_TRUE(CheckRmsNorm(norm).has_value());
  ggml_tensor* scaled = Bound(ggml_mul(context(), norm, w));
  EXPECT_TRUE(CheckBinary(scaled, GGML_OP_MUL).has_value());
  ggml_tensor* fused_norm = ggml_rms_norm(context(), x, 1e-6f);  // never written
  EXPECT_TRUE(CheckRmsNormMul(fused_norm, Bound(ggml_mul(context(), fused_norm, w))).has_value());
  EXPECT_TRUE(CheckBinary(Bound(ggml_add(context(), x, scaled)), GGML_OP_ADD).has_value());
  EXPECT_TRUE(CheckBinary(Bound(ggml_add(context(), x, w)), GGML_OP_ADD).has_value());
  ggml_tensor* in_place = ggml_add_inplace(context(), x, scaled);  // exactly x
  EXPECT_TRUE(CheckBinary(in_place, GGML_OP_ADD).has_value());

  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, kWidth, 4864));
  ggml_tensor* product = Bound(ggml_mul_mat(context(), m, scaled));
  EXPECT_TRUE(CheckMulMat(product).has_value());
  EXPECT_TRUE(CheckMulMatF(product).has_value());
  ggml_tensor* column = ggml_view_2d(context(), scaled, kWidth, 1, scaled->nb[1], 0);
  EXPECT_TRUE(CheckMulMat(Bound(ggml_mul_mat(context(), m, column))).has_value());
  ggml_tensor* scalar_proj = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_BF16, kWidth, 1));
  ggml_tensor* scalar_out = Bound(ggml_mul_mat(context(), scalar_proj, column));
  EXPECT_EQ(scalar_out->nb[1], sizeof(float));
  EXPECT_TRUE(CheckMulMat(scalar_out).has_value());
  Rejected(CheckMulMatF(scalar_out));
  ggml_tensor* wide = F32(kWidth, 17);
  Rejected(CheckMulMatF(Bound(ggml_mul_mat(context(), m, wide))));  // MMF takes 16
  EXPECT_TRUE(CheckMulMat(Bound(ggml_mul_mat(context(), m, wide))).has_value());
}

// GGML's row kernel steps its column index by up to 1,024 past the row's
// last element in 32-bit arithmetic.
TEST_F(GgmlValidateTest, RmsNormBoundsIncludeTheKernelsLoopStep) {
  constexpr std::int64_t kLargest = std::numeric_limits<std::int32_t>::max() - 1024;
  ggml_tensor* fits = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_F32, kLargest));
  EXPECT_TRUE(CheckRmsNorm(Bound(ggml_rms_norm(context(), fits, 0.0f))).has_value());
  ggml_tensor* over = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_F32, kLargest + 1));
  Rejected(CheckRmsNorm(Bound(ggml_rms_norm(context(), over, 0.0f))));
  ggml_tensor* weight = Bound(ggml_new_tensor_1d(context(), GGML_TYPE_F32, kLargest + 1));
  ggml_tensor* fused_norm = ggml_rms_norm(context(), over, 0.0f);
  Rejected(CheckRmsNormMul(fused_norm, Bound(ggml_mul(context(), fused_norm, weight))));
}

TEST_F(GgmlValidateTest, EmptyMisalignedUnpackedAndWrappedOperandsAreRefused) {
  ggml_tensor* empty = F32(0);
  Rejected(CheckBinary(Bound(ggml_add(context(), empty, empty)), GGML_OP_ADD));

  ggml_tensor* odd = ggml_new_tensor_1d(context(), GGML_TYPE_F32, kWidth);
  TensorArena::Bind(odd, kBase + (next_++ * kSlot) + 2);
  Rejected(CheckRmsNorm(Bound(ggml_rms_norm(context(), odd, 0.0f))));

  // A dimension of one with an unpacked stride.
  ggml_tensor* big = F32(4096);
  ggml_tensor* loose = ggml_view_4d(context(), big, 4, 1, 2, 1, 8, 16, 32, 0);
  Rejected(CheckBinary(Bound(ggml_add(context(), loose, F32(4))), GGML_OP_ADD));

  // Strides that wrap, which ggml_nbytes sums to a few hundred bytes.
  ggml_tensor* small = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 64, 16));
  ggml_tensor* wrapped =
      ggml_view_4d(context(), big, 64, 1, 2, 2, 256, (~std::size_t{0} - (std::size_t{1} << 33)) + 1,
                   (std::size_t{1} << 33) + 256, 0);
  Rejected(CheckMulMat(Bound(ggml_mul_mat(context(), small, wrapped))));

  // An odd channel stride under paired loads.
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, kWidth, 1024));
  ggml_tensor* channels = ggml_view_3d(context(), big, kWidth, 1, 2, kWidth * sizeof(float),
                                       (kWidth + 1) * sizeof(float), 0);
  Rejected(CheckMulMat(Bound(ggml_mul_mat(context(), m, channels))));
}

// DeepSeek V4's hyper-connection weights are views into a wider product:
// [4, tokens] at a 24-element row stride. The broadcast launcher indexes
// each operand by its own strides, and merges dimensions only for operands
// GGML deems contiguous, which a one-token view is: it is packed through
// its last dimension of more than one element, so merging addresses it
// correctly. The output stays packed.
TEST_F(GgmlValidateTest, StridedRowsBroadcastWhereMergingCannotMisaddressThem) {
  ggml_tensor* mixes = F32(24, 5);
  ggml_tensor* scale = F32(1);
  ggml_tensor* rows = ggml_view_2d(context(), mixes, 4, 5, mixes->nb[1], 0);
  EXPECT_TRUE(CheckBinary(Bound(ggml_mul(context(), rows, scale)), GGML_OP_MUL).has_value());
  ggml_tensor* one = F32(24, 1);
  ggml_tensor* row = ggml_view_2d(context(), one, 4, 1, one->nb[1], sizeof(float) * 4);
  EXPECT_TRUE(CheckBinary(Bound(ggml_mul(context(), row, scale)), GGML_OP_MUL).has_value());
  // F16 masks sum as F16.
  ggml_tensor* a = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 256, 3));
  ggml_tensor* b = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 256, 3));
  EXPECT_TRUE(CheckBinary(Bound(ggml_add(context(), a, b)), GGML_OP_ADD).has_value());
  // Mixed F16 and F32 is not taken.
  Rejected(CheckBinary(Bound(ggml_add(context(), a, F32(256, 3))), GGML_OP_ADD));
  // GGML deems [4, 1, 3] contiguous whatever its middle stride, and the
  // launcher, merging the first two dimensions of same-shaped operands,
  // would step the third by nb[1]·1 instead of nb[2]: refused.
  ggml_tensor* planes = F32(64, 12);
  ggml_tensor* skewed =
      ggml_view_3d(context(), planes, 4, 1, 3, 16 * sizeof(float), 4 * sizeof(float), 0);
  ASSERT_TRUE(ggml_is_contiguous(skewed));
  ggml_tensor* same = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, 4, 1, 3));
  for (ggml_tensor* sum :
       {Bound(ggml_add(context(), skewed, same)), Bound(ggml_add(context(), same, skewed))}) {
    const auto refused = CheckBinary(sum, GGML_OP_ADD);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().detail.find("strided rows"), std::string::npos)
        << refused.error().detail;
  }
  // A strided output is never taken.
  ggml_tensor* wide = F32(24, 5);
  ggml_tensor* into = ggml_view_2d(context(), wide, 4, 5, wide->nb[1], 0);
  Rejected(CheckBinary(ggml_add_inplace(context(), into, F32(4, 5)), GGML_OP_ADD));
}

TEST_F(GgmlValidateTest, ShapesMustFollowFromTheOperands) {
  ggml_tensor* x = F32(kWidth, 2);
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, kWidth, 1024));
  ggml_tensor* product = Bound(ggml_mul_mat(context(), m, x));
  product->ne[0] = 512;  // edited after GGML built it
  Rejected(CheckMulMat(product));
  ggml_tensor* sum = Bound(ggml_add(context(), x, x));
  sum->src[1] = F32(3);  // no longer broadcasts
  Rejected(CheckBinary(sum, GGML_OP_ADD));
  Rejected(CheckBinary(sum, GGML_OP_MUL));  // not the node's operation
}

// I1: the output needs F32 alignment, no more (odd rows pass), and no less.
TEST_F(GgmlValidateTest, MulMatRefusesAnOutputThatIsNotFourByteAligned) {
  ggml_tensor* x = F32(kWidth, 2);
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, kWidth, 33));
  ggml_tensor* product = Bound(ggml_mul_mat(context(), m, x));
  ASSERT_EQ(product->nb[1] % 8, 4U);
  EXPECT_TRUE(CheckMulMat(product).has_value());
  // (A row stride off the F32 grid never reaches the alignment check: the
  // element-stride rule refuses it first.)
  ggml_tensor* skewed_base = ggml_mul_mat(context(), m, x);
  TensorArena::Bind(skewed_base, reinterpret_cast<std::uintptr_t>(F32(1000)->data) + 2);
  Rejected(CheckMulMat(skewed_base));
}

TEST_F(GgmlValidateTest, OutputsMayAliasAnInputOnlyExactlyInPlace) {
  ggml_tensor* x = F32(kWidth, 2);
  // One row into its input.
  ggml_tensor* shifted = ggml_rms_norm(context(), x, 0.0f);
  TensorArena::Bind(shifted, reinterpret_cast<std::uintptr_t>(x->data) + x->nb[1]);
  Rejected(CheckRmsNorm(shifted));
  ggml_tensor* in_place = ggml_rms_norm_inplace(context(), x, 0.0f);
  EXPECT_TRUE(CheckRmsNorm(in_place).has_value());
  // Into a transposed view of an input.
  ggml_tensor* square = F32(4, 4);
  Rejected(CheckBinary(ggml_add_inplace(context(), ggml_transpose(context(), square), F32(4, 4)),
                       GGML_OP_ADD));
  // A matrix product never in place.
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F32, kWidth, kWidth));
  ggml_tensor* product = ggml_mul_mat(context(), m, x);
  TensorArena::Bind(product, reinterpret_cast<std::uintptr_t>(x->data));
  Rejected(CheckMulMat(product));
}

TEST_F(GgmlValidateTest, TheFusedNormNeverReadsWhatItDoesNotWrite) {
  ggml_tensor* x = F32(kWidth, 2);
  ggml_tensor* norm = Bound(ggml_rms_norm(context(), x, 0.0f));
  Rejected(CheckRmsNormMul(norm, Bound(ggml_mul(context(), norm, norm))));
  // An in-place norm is a view of x: scaling it by x reads the norm's bytes.
  ggml_tensor* in_place = ggml_rms_norm_inplace(context(), x, 0.0f);
  Rejected(CheckRmsNormMul(in_place, Bound(ggml_mul(context(), in_place, x))));
}

// The unfused implementation writes the norm, so the norm must be memory of
// its own: it may not alter the input or the weight, which the fused
// implementation leaves alone.
TEST_F(GgmlValidateTest, TheUnfusedNormWritesOnlyItsOwnIntermediate) {
  ggml_tensor* x = F32(kWidth, 5);
  ggml_tensor* w = F32(kWidth);
  ggml_tensor* norm = Bound(ggml_rms_norm(context(), x, 1e-6f));
  ggml_tensor* scaled = Bound(ggml_mul(context(), norm, w));
  EXPECT_TRUE(CheckRmsNormThenMul(norm, scaled).has_value());
  // The same nodes pass the fused implementation's check: one plan's
  // operands serve either implementation.
  EXPECT_TRUE(CheckRmsNormMul(norm, scaled).has_value());
  // The mul in place over the norm is still the norm's own memory.
  EXPECT_TRUE(CheckRmsNormThenMul(norm, ggml_mul_inplace(context(), norm, w)).has_value());

  // Not this norm's mul, or no norm at all.
  ggml_tensor* other = Bound(ggml_rms_norm(context(), x, 1e-6f));
  Rejected(CheckRmsNormThenMul(other, scaled));
  Rejected(CheckRmsNormThenMul(norm, Bound(ggml_add(context(), norm, w))));
  Rejected(CheckRmsNormThenMul(nullptr, scaled));
  Rejected(CheckRmsNormThenMul(norm, nullptr));
  // Unbound: the unfused norm needs memory.
  ggml_tensor* unbound = ggml_rms_norm(context(), x, 1e-6f);
  Rejected(CheckRmsNormThenMul(unbound, Bound(ggml_mul(context(), unbound, w))));
  // In place over its input: the fused implementation leaves x alone.
  ggml_tensor* in_place = ggml_rms_norm_inplace(context(), x, 1e-6f);
  Rejected(CheckRmsNormThenMul(in_place, Bound(ggml_mul(context(), in_place, w))));
  // Over the weight, which the mul would then read.
  ggml_tensor* wide = F32(kWidth, 5);
  ggml_tensor* weight_view = ggml_view_1d(context(), wide, kWidth, 0);
  ggml_tensor* over_weight = ggml_rms_norm(context(), x, 1e-6f);
  TensorArena::Bind(over_weight, reinterpret_cast<std::uintptr_t>(wide->data));
  Rejected(CheckRmsNormThenMul(over_weight, Bound(ggml_mul(context(), over_weight, weight_view))));
}

TEST_F(GgmlValidateTest, AViewThatNoLongerFollowsItsSourceIsRefused) {
  ggml_tensor* source = F32(kWidth);
  ggml_tensor* view = ggml_view_1d(context(), source, kWidth, 0);
  EXPECT_TRUE(CheckRmsNorm(Bound(ggml_rms_norm(context(), view, 0.0f))).has_value());
  TensorArena::Bind(source, kBase + (next_++ * kSlot));
  Rejected(CheckRmsNorm(Bound(ggml_rms_norm(context(), view, 0.0f))));
}

// GGML's pool peaks for the output head in the FP16 bridge, recorded in
// P0 (docs/experiments/backend-proof-p0/README.md): the F16 copy of the
// input and the F16 output temporary, at 17, 32 and 512 rows.
TEST_F(GgmlValidateTest, TheOutputHeadPlanDrawsTheRecordedPoolPeaks) {
  ggml_tensor* head = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, kWidth, 151936));
  for (const auto& [rows, peak] : {std::pair<std::int64_t, std::uint64_t>{17, 5'196'288},
                                   std::pair<std::int64_t, std::uint64_t>{32, 9'781'248},
                                   std::pair<std::int64_t, std::uint64_t>{512, 156'499'968}}) {
    ggml_tensor* logits = Bound(ggml_mul_mat(context(), head, F32(kWidth, rows)));
    const auto plan = CheckMulMatCublas(logits, GGML_TYPE_F16, /*f32_output=*/false);
    ASSERT_TRUE(plan.has_value()) << plan.error().detail;
    EXPECT_EQ(plan->gemm, CublasGemm::kGemmEx);
    EXPECT_EQ(plan->weights, CublasOperand::kDirect);
    EXPECT_EQ(plan->input, CublasOperand::kConverted);
    EXPECT_EQ(plan->s01, kWidth);
    EXPECT_EQ(plan->s11, kWidth);
    EXPECT_EQ(plan->scratch, peak) << rows;
    EXPECT_EQ(plan->alignment, 256U);
    // An F32 output (upstream's choice on Volta) needs no temporary.
    EXPECT_EQ(CheckMulMatCublas(logits, GGML_TYPE_F16, true)->scratch,
              static_cast<std::uint64_t>(kWidth * rows * 2));
  }
}

// Attention without flash attention, as llama.cpp builds it: K and V views
// of an F16 cache, grouped over 14 query heads by 2 KV heads.
TEST_F(GgmlValidateTest, CublasAcceptsOddAttentionStridesWithoutWeakeningPairedKernels) {
  constexpr std::int64_t kHead = 128, kTokens = 39, kQueryHeads = 32, kKvHeads = 8;
  auto* keys = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, kHead, kTokens, kKvHeads));
  auto* queries = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, kHead, kTokens, kQueryHeads));
  auto* scores = Bound(ggml_mul_mat(context(), keys, queries));
  ASSERT_EQ(scores->nb[1], 156U);
  ASSERT_EQ(scores->nb[2], 6084U);
  auto score_plan = CheckMulMatCublas(scores, GGML_TYPE_F32, false);
  ASSERT_TRUE(score_plan) << score_plan.error().detail;
  EXPECT_EQ(score_plan->gemm, CublasGemm::kGemmBatchedEx);
  EXPECT_EQ(score_plan->alignment, 4U);
  // The paired kernels pair their weight and input loads, not their output:
  // MMVF and MMF write one float at a time (mmvf.cu:380, mmf.cuh:282), so an
  // odd score row (39 floats) is no reason to refuse MMVF (I1). CheckMulMatF
  // still refuses it by its own conservative 8-byte rule, not upstream's.
  EXPECT_TRUE(CheckMulMat(scores));
  Rejected(CheckMulMatF(scores));

  auto* values = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, kTokens, kHead, kKvHeads));
  auto* output = Bound(ggml_mul_mat(context(), values, scores));
  auto value_plan = CheckMulMatCublas(output, GGML_TYPE_F32, false);
  ASSERT_TRUE(value_plan) << value_plan.error().detail;
  EXPECT_EQ(value_plan->s01, kTokens);
  EXPECT_EQ(value_plan->s11, kTokens);
  EXPECT_EQ(value_plan->alignment, 4U);
  Rejected(CheckMulMat(output));
  // Scalar alignment remains mandatory even when paired alignment is not.
  const auto address = reinterpret_cast<std::uintptr_t>(values->data);
  TensorArena::Bind(values, address + 2);
  Rejected(CheckMulMatCublas(output, GGML_TYPE_F32, false));
  TensorArena::Bind(values, address);
  const auto stride = values->nb[1];
  values->nb[1] += 2;
  Rejected(CheckMulMatCublas(output, GGML_TYPE_F32, false));
  values->nb[1] = stride;
  // The conversion path also accepts odd BF16 leading dimensions.
  auto* bf16 = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_BF16, 39, 17));
  auto* converted = Bound(ggml_mul_mat(context(), bf16, F32(39, 19)));
  auto converted_plan = CheckMulMatCublas(converted, GGML_TYPE_BF16, true);
  ASSERT_TRUE(converted_plan) << converted_plan.error().detail;
  EXPECT_EQ(converted_plan->input, CublasOperand::kConverted);
  EXPECT_EQ(converted_plan->s01, 39);
  EXPECT_EQ(converted_plan->alignment, 2U);
}

TEST_F(GgmlValidateTest, CublasBatchOffsetsAreBytesBeyondThePairedKernelDomain) {
  constexpr std::int64_t kTokens = 4121;
  auto* keys = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, 128, kTokens, 32));
  auto* queries = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, 128, kTokens, 32));
  auto* scores = Bound(ggml_mul_mat(context(), keys, queries));
  EXPECT_GT(ggml_nbytes(scores),
            static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()));
  auto plan = CheckMulMatCublas(scores, GGML_TYPE_F32, false);
  ASSERT_TRUE(plan) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kGemmStridedBatchedEx);
  EXPECT_EQ(plan->scratch, 0U);
  // Within the paired kernels' 32-bit element spans, and their output is
  // written a float at a time (mmvf.cu:380): admitted there too (I1).
  EXPECT_TRUE(CheckMulMat(scores));
  // A genuine dimension overflow is still refused before int conversion.
  keys->ne[0] = static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) + 1;
  queries->ne[0] = keys->ne[0];
  Rejected(CheckMulMatCublas(scores, GGML_TYPE_F32, false));
}

TEST_F(GgmlValidateTest, CublasContiguousConversionChecksItsActualLaunchGrid) {
  constexpr std::int64_t kWidthLarge = 32768;
  auto* weights = ggml_new_tensor_4d(context(), GGML_TYPE_BF16, kWidthLarge, kWidthLarge, 1, 1024);
  auto* input = ggml_new_tensor_4d(context(), GGML_TYPE_F32, kWidthLarge, kWidthLarge, 1, 1024);
  TensorArena::Bind(weights, 1ULL << 44);
  TensorArena::Bind(input, 1ULL << 46);
  auto* output = ggml_mul_mat(context(), weights, input);
  TensorArena::Bind(output, 1ULL << 48);
  // Descriptor-only:2^40 elements use2^30 vec4 blocks; no payload allocation.
  auto vectorized = CheckMulMatCublas(output, GGML_TYPE_BF16, true);
  ASSERT_TRUE(vectorized) << vectorized.error().detail;
  EXPECT_EQ(vectorized->input, CublasOperand::kConverted);
  // The same element-aligned source must fall back to scalar conversion,
  // which would require2^32 blocks and cannot launch.
  TensorArena::Bind(input, (1ULL << 46) + 4);
  auto scalar = CheckMulMatCublas(output, GGML_TYPE_BF16, true);
  ASSERT_FALSE(scalar);
  EXPECT_NE(scalar.error().detail.find("input conversion"), std::string::npos);
  TensorArena::Bind(input, 1ULL << 46);
  TensorArena::Bind(output, (1ULL << 48) + 4);
  auto scalar_output = CheckMulMatCublas(output, GGML_TYPE_BF16, false);
  ASSERT_FALSE(scalar_output);
  EXPECT_NE(scalar_output.error().detail.find("output conversion"), std::string::npos);
  TensorArena::Bind(output, 1ULL << 48);
  // A gapped source uses the per-axis gather, not the contiguous launch.
  input->nb[1] += 4;
  input->nb[2] = input->nb[1] * static_cast<std::uint64_t>(input->ne[1]);
  input->nb[3] = input->nb[2];
  auto gathered = CheckMulMatCublas(output, GGML_TYPE_BF16, true);
  ASSERT_TRUE(gathered) << gathered.error().detail;
  EXPECT_EQ(gathered->input, CublasOperand::kPacked);
}

TEST_F(GgmlValidateTest, AttentionPlansFollowTheLauncher) {
  constexpr std::int64_t kHead = 64;
  constexpr std::int64_t kCells = 256;
  constexpr std::int64_t kTokens = 32;
  ggml_tensor* k_cache = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 2 * kHead, 512));
  ggml_tensor* k =
      ggml_permute(context(),
                   ggml_view_3d(context(), k_cache, kHead, 2, kCells,
                                ggml_row_size(GGML_TYPE_F16, kHead), k_cache->nb[1], 0),
                   0, 2, 1, 3);
  ggml_tensor* q = ggml_permute(
      context(), Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, kHead, 14, kTokens)), 0, 2, 1,
      3);
  ggml_tensor* kq = ggml_mul_mat(context(), k, q);
  ASSERT_TRUE(ggml_prec_set_acc(kq, GGML_PREC_F32));
  Bound(kq);
  // F32 compute: the K view, its bytes exactly its elements, converted in
  // place order; grouping needs pointer arrays.
  auto plan = CheckMulMatCublas(kq, GGML_TYPE_F32, false);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kGemmBatchedEx);
  EXPECT_EQ(plan->weights, CublasOperand::kConverted);
  EXPECT_EQ(plan->input, CublasOperand::kDirect);
  EXPECT_EQ(plan->s01, 2 * kHead);  // a cell's row of both heads
  constexpr std::uint64_t kKeys = kHead * kCells * 2 * sizeof(float);
  EXPECT_EQ(plan->scratch, kKeys + 256 + (std::uint64_t{14} * 8));  // then 2 × 14 and 14 pointers

  // A view of one head of three has gaps: gathered into packed rows.
  ggml_tensor* wide_cache = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 3 * kHead, 512));
  ggml_tensor* gapped =
      ggml_permute(context(),
                   ggml_view_3d(context(), wide_cache, kHead, 2, kCells,
                                ggml_row_size(GGML_TYPE_F16, kHead), wide_cache->nb[1], 0),
                   0, 2, 1, 3);
  ggml_tensor* kq_gapped = ggml_mul_mat(context(), gapped, q);
  ASSERT_TRUE(ggml_prec_set_acc(kq_gapped, GGML_PREC_F32));
  plan = CheckMulMatCublas(Bound(kq_gapped), GGML_TYPE_F32, false);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->weights, CublasOperand::kPacked);
  EXPECT_EQ(plan->s01, kHead);
  EXPECT_EQ(plan->s02, kHead * kCells);

  // KQV: the transposed V view read in place, the scores converted to F16,
  // and an F16 output temporary.
  ggml_tensor* v_cache = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 512, 2 * kHead));
  ggml_tensor* v =
      ggml_view_3d(context(), v_cache, kCells, kHead, 2, v_cache->nb[1], v_cache->nb[1] * kHead, 0);
  plan = CheckMulMatCublas(Bound(ggml_mul_mat(context(), v, kq)), GGML_TYPE_F16, false);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kGemmBatchedEx);
  EXPECT_EQ(plan->weights, CublasOperand::kDirect);
  EXPECT_EQ(plan->input, CublasOperand::kConverted);
  EXPECT_EQ(plan->s01, 512);
  // Its F16 output rows are 64 elements, 128 bytes apart.
  EXPECT_EQ(plan->alignment, 128U);

  // Without grouping, packed operands take the strided entry point.
  ggml_tensor* keys = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F16, kHead, kCells, 2));
  ggml_tensor* rows = Bound(ggml_new_tensor_3d(context(), GGML_TYPE_F32, kHead, kTokens, 2));
  plan = CheckMulMatCublas(Bound(ggml_mul_mat(context(), keys, rows)), GGML_TYPE_F16, false);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kGemmStridedBatchedEx);
  // And one F32 matrix, Sgemm.
  ggml_tensor* square = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F32, kHead, kHead));
  plan = CheckMulMatCublas(Bound(ggml_mul_mat(context(), square, F32(kHead, kTokens))),
                           GGML_TYPE_F32, false);
  ASSERT_TRUE(plan.has_value()) << plan.error().detail;
  EXPECT_EQ(plan->gemm, CublasGemm::kSgemm);
  EXPECT_EQ(plan->scratch, 0U);
}

TEST_F(GgmlValidateTest, OperandsMustClearAWorkspace) {
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 128, 64));
  ggml_tensor* x = F32(128, 32);
  ggml_tensor* y = Bound(ggml_mul_mat(context(), m, x));
  const auto at = [](const ggml_tensor* tensor) {
    return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(tensor->data));
  };
  EXPECT_TRUE(CheckClearOf(y, at(y) + ggml_nbytes(y), 4096).has_value());  // just past
  EXPECT_TRUE(CheckClearOf(y, at(m) - 4096, 4096).has_value());            // just before
  EXPECT_TRUE(CheckClearOf(y, at(m), 0).has_value());                      // no workspace
  for (const ggml_tensor* tensor : {m, x, y}) {
    Rejected(CheckClearOf(y, at(tensor) + ggml_nbytes(tensor) - 1, 4096));  // the last byte
    Rejected(CheckClearOf(y, at(tensor) - 4095, 4096));                     // the first byte
  }
}

TEST_F(GgmlValidateTest, WhatCublasWouldRefuseIsRefused) {
  ggml_tensor* m = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F16, 128, 64));
  ggml_tensor* x = F32(128, 32);
  // Weight rows closer than k elements: cuBLAS needs lda >= k.
  ggml_tensor* overlapping = ggml_view_2d(context(), m, 128, 32, 64 * sizeof(ggml_fp16_t), 0);
  Rejected(CheckMulMatCublas(Bound(ggml_mul_mat(context(), overlapping, x)), GGML_TYPE_F16, false));
  // An output that is a strided view.
  ggml_tensor* big = F32(128, 64);
  ggml_tensor* product = ggml_mul_mat(context(), m, x);
  ggml_tensor* out = ggml_view_2d(context(), big, 64, 32, big->nb[1], 0);
  TensorArena::Bind(product, reinterpret_cast<std::uintptr_t>(out->data));
  product->nb[1] = out->nb[1];
  product->nb[2] = out->nb[1] * 32;
  product->nb[3] = product->nb[2];
  Rejected(CheckMulMatCublas(product, GGML_TYPE_F16, false));
  // A compute type cuBLAS does not take here, and a routing hint.
  ggml_tensor* plain = Bound(ggml_mul_mat(context(), m, x));
  EXPECT_TRUE(CheckMulMatCublas(plain, GGML_TYPE_F16, false).has_value());
  Rejected(CheckMulMatCublas(plain, GGML_TYPE_Q8_0, false));
  plain->op_params[1] = GGML_HINT_SRC0_IS_HADAMARD;
  Rejected(CheckMulMat(plain));
}

TEST_F(GgmlValidateTest, CublasQAcceptsContiguousQ1AndIq1WithExactScratchAndScaledStrides) {
  // Test Q1_0 (block size 128, type size 18)
  {
    constexpr std::int64_t k = 256;  // 2 blocks of 128
    constexpr std::int64_t n = 64;
    constexpr std::int64_t rows = 32;
    ggml_tensor* w_q1 = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_Q1_0, k, n));
    ggml_tensor* x = F32(k, rows);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w_q1, x));

    auto operands_ok = CheckMulMatCublasQOperands(node);
    ASSERT_TRUE(operands_ok.has_value()) << operands_ok.error().detail;

    // F16 compute, f32_output = false
    auto plan_f16 = CheckMulMatCublasQ(node, GGML_TYPE_F16, /*f32_output=*/false);
    ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
    EXPECT_EQ(plan_f16->compute, GGML_TYPE_F16);
    EXPECT_EQ(plan_f16->weights, CublasOperand::kConverted);
    EXPECT_EQ(plan_f16->input, CublasOperand::kConverted);
    EXPECT_FALSE(plan_f16->f32_output);
    EXPECT_EQ(plan_f16->gemm, CublasGemm::kGemmEx);
    EXPECT_EQ(plan_f16->s01, k);  // (nb[1] / ts0) * bs0 = ((k/128*18)/18)*128 = k
    EXPECT_EQ(plan_f16->s11, k);

    // Scratch calculation verification:
    // 1. weights: round_up(k * n * sizeof(half), 256)
    // 2. input: round_up(k * rows * sizeof(half), 256)
    // 3. output: round_up(n * rows * sizeof(half), 256)
    const std::uint64_t w_bytes = (k * n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
    const std::uint64_t x_bytes = (k * rows * sizeof(ggml_fp16_t) + 255) / 256 * 256;
    const std::uint64_t out_bytes = n * rows * sizeof(ggml_fp16_t);
    EXPECT_EQ(plan_f16->scratch, w_bytes + x_bytes + out_bytes);

    // F32 compute
    auto plan_f32 = CheckMulMatCublasQ(node, GGML_TYPE_F32, /*f32_output=*/true);
    ASSERT_TRUE(plan_f32.has_value()) << plan_f32.error().detail;
    EXPECT_EQ(plan_f32->compute, GGML_TYPE_F32);
    EXPECT_EQ(plan_f32->weights, CublasOperand::kConverted);
    EXPECT_EQ(plan_f32->input, CublasOperand::kDirect);
    EXPECT_TRUE(plan_f32->f32_output);
    EXPECT_EQ(plan_f32->gemm, CublasGemm::kSgemm);
    EXPECT_EQ(plan_f32->scratch, static_cast<std::uint64_t>(k * n * sizeof(float)));
  }

  // Test IQ1_M (block size 256, type size 56)
  {
    constexpr std::int64_t k = 512;  // 2 blocks of 256
    constexpr std::int64_t n = 128;
    constexpr std::int64_t rows = 16;
    ggml_tensor* w_iq1 = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_IQ1_M, k, n));
    ggml_tensor* x = F32(k, rows);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w_iq1, x));

    auto operands_ok = CheckMulMatCublasQOperands(node);
    ASSERT_TRUE(operands_ok.has_value()) << operands_ok.error().detail;

    auto plan_f16 = CheckMulMatCublasQ(node, GGML_TYPE_F16, /*f32_output=*/true);
    ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
    EXPECT_EQ(plan_f16->compute, GGML_TYPE_F16);
    EXPECT_TRUE(plan_f16->f32_output);
    EXPECT_EQ(plan_f16->gemm, CublasGemm::kGemmEx);
    EXPECT_EQ(plan_f16->s01, k);
    EXPECT_EQ(plan_f16->s11, k);

    const std::uint64_t w_bytes = (k * n * sizeof(ggml_fp16_t) + 255) / 256 * 256;
    const std::uint64_t x_bytes = k * rows * sizeof(ggml_fp16_t);
    EXPECT_EQ(plan_f16->scratch, w_bytes + x_bytes);
  }

  // TQ1_0, TQ2_0, Q8_1, Q8_K acceptance
  for (const auto type : {GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K}) {
    constexpr std::int64_t k = 256;
    constexpr std::int64_t n = 64;
    constexpr std::int64_t rows = 8;
    ggml_tensor* w = Bound(ggml_new_tensor_2d(context(), type, k, n));
    ggml_tensor* x = F32(k, rows);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w, x));

    auto operands_ok = CheckMulMatCublasQOperands(node);
    ASSERT_TRUE(operands_ok.has_value()) << operands_ok.error().detail;

    auto plan_f16 = CheckMulMatCublasQ(node, GGML_TYPE_F16, /*f32_output=*/false);
    ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
    EXPECT_EQ(plan_f16->compute, GGML_TYPE_F16);
    EXPECT_EQ(plan_f16->weights, CublasOperand::kConverted);

    auto plan_f32 = CheckMulMatCublasQ(node, GGML_TYPE_F32, /*f32_output=*/true);
    ASSERT_TRUE(plan_f32.has_value()) << plan_f32.error().detail;
    EXPECT_EQ(plan_f32->compute, GGML_TYPE_F32);
    EXPECT_TRUE(plan_f32->f32_output);
  }
  // Codebook IQ quants (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) with FP32 output.
  for (const ggml_type iq_type : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
                                  GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
    ggml_tensor* w = Bound(ggml_new_tensor_2d(context(), iq_type, 256, 64));
    ggml_tensor* x = F32(256, 512);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w, x));
    auto operands_ok = CheckMulMatCublasQOperands(node);
    ASSERT_TRUE(operands_ok.has_value()) << operands_ok.error().detail;
    auto plan_f16 = CheckMulMatCublasQ(node, GGML_TYPE_F16, /*f32_output=*/true);
    ASSERT_TRUE(plan_f16.has_value()) << plan_f16.error().detail;
    EXPECT_TRUE(plan_f16->f32_output);
    EXPECT_EQ(plan_f16->compute, GGML_TYPE_F16);
  }
}

TEST_F(GgmlValidateTest, CublasQRejectsNonContiguousUnsupportedTypesAndBf16Compute) {
  // Rejection of unsupported quantized type (e.g. Q4_0)
  {
    ggml_tensor* w_q4 = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_Q4_0, 128, 64));
    ggml_tensor* x = F32(128, 16);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w_q4, x));
    Rejected(CheckMulMatCublasQOperands(node));
    Rejected(CheckMulMatCublasQ(node, GGML_TYPE_F16, false));
  }

  // Rejection of BF16 compute
  {
    ggml_tensor* w_q1 = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_Q1_0, 128, 64));
    ggml_tensor* x = F32(128, 16);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w_q1, x));
    ASSERT_TRUE(CheckMulMatCublasQOperands(node).has_value());
    Rejected(CheckMulMatCublasQ(node, GGML_TYPE_BF16, false));
  }

  // Rejection of non-contiguous weights (view of sub-rows)
  {
    ggml_tensor* w_q1_big = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_Q1_0, 256, 64));
    ggml_tensor* w_view = ggml_view_2d(context(), w_q1_big, 128, 64, w_q1_big->nb[1], 0);
    ggml_tensor* x = F32(128, 16);
    ggml_tensor* node = Bound(ggml_mul_mat(context(), w_view, x));
    Rejected(CheckMulMatCublasQOperands(node));
  }
}

// Qwen2.5-0.5B's attention and FFN shapes, as llama.cpp builds them at the
// pin: 14 query heads and 2 KV heads of 64, an F16 cache of 1,024 cells,
// an intermediate width of 4,864.
constexpr std::int64_t kHead = 64;
constexpr std::int64_t kHeads = 14;
constexpr std::int64_t kKvHeads = 2;
constexpr std::int64_t kKvWidth = kHead * kKvHeads;
constexpr std::int64_t kCells = 1024;
constexpr std::int64_t kFfn = 4864;

// The model's RoPE (NEOX, all 64 dimensions, base 1e6), as llama.cpp calls
// ggml_rope_ext for it.
ggml_tensor* QwenRope(ggml_context* context, ggml_tensor* x, ggml_tensor* positions) {
  return ggml_rope_ext(context, x, positions, nullptr, static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX,
                       32768, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
}

class GgmlOpsValidateTest : public GgmlValidateTest {
 protected:
  // Room for a layer's worth of nodes at five row counts.
  GgmlOpsValidateTest() { arena_ = TensorArena::Create(512).value(); }

  ggml_tensor* Typed(ggml_type type, std::int64_t ne0, std::int64_t ne1 = 1, std::int64_t ne2 = 1) {
    return Bound(ggml_new_tensor_3d(context(), type, ne0, ne1, ne2));
  }
};

TEST_F(GgmlOpsValidateTest, TheFp16PlansOperationsPass) {
  for (const std::int64_t rows : {1, 16, 17, 32, 512}) {
    // The last layer's output rows.
    ggml_tensor* hidden = F32(kWidth, rows);
    ggml_tensor* ids = Typed(GGML_TYPE_I32, rows);
    ggml_tensor* picked = Bound(ggml_get_rows(context(), hidden, ids));
    EXPECT_TRUE(CheckGetRows(picked).has_value()) << rows;
    // The recorded plan's vector kernel only at 512 rows: 224 vectors of a
    // row need one block, and fewer than 128 rows are too few blocks.
    EXPECT_EQ(GetRowsVectorized(picked), rows == 512) << rows;

    // Q's RoPE; K's RoPE, then its KV write, unfused or fused; V's write of
    // one element per row into the transposed cache.
    ggml_tensor* positions = Typed(GGML_TYPE_I32, rows);
    ggml_tensor* q = ggml_reshape_3d(context(), F32(kHead * kHeads, rows), kHead, kHeads, rows);
    ggml_tensor* q_rope = Bound(QwenRope(context(), q, positions));
    EXPECT_TRUE(CheckRope(q_rope).has_value()) << rows;
    ggml_tensor* k = ggml_reshape_3d(context(), F32(kKvWidth, rows), kHead, kKvHeads, rows);
    ggml_tensor* k_rope = Bound(QwenRope(context(), k, positions));
    ggml_tensor* k_cache = Typed(GGML_TYPE_F16, kKvWidth, kCells);
    ggml_tensor* k_ids = Typed(GGML_TYPE_I64, rows);
    ggml_tensor* k_view = ggml_view_2d(context(), k_rope, kKvWidth, rows, k_rope->nb[2], 0);
    ggml_tensor* k_write = ggml_set_rows(context(), k_cache, k_view, k_ids);
    EXPECT_TRUE(CheckSetRows(k_write).has_value()) << rows;
    ggml_tensor* fused_rope = QwenRope(context(), k, positions);  // never written
    ggml_tensor* fused_view =
        ggml_view_2d(context(), fused_rope, kKvWidth, rows, fused_rope->nb[2], 0);
    EXPECT_TRUE(CheckRopeSetRows(fused_rope, ggml_set_rows(context(), k_cache, fused_view, k_ids))
                    .has_value())
        << rows;
    ggml_tensor* v_cache = Typed(GGML_TYPE_F16, kKvWidth * kCells);
    ggml_tensor* v = ggml_reshape_2d(context(), F32(kKvWidth, rows), 1, kKvWidth * rows);
    ggml_tensor* v_ids = Typed(GGML_TYPE_I64, kKvWidth * rows);
    ggml_tensor* v_write = ggml_set_rows(
        context(), ggml_reshape_2d(context(), v_cache, 1, kKvWidth * kCells), v, v_ids);
    EXPECT_TRUE(CheckSetRows(v_write).has_value()) << rows;

    // Masked, scaled scores over 256 and 768 padded cells.
    for (const std::int64_t cells : {256, 768}) {
      ggml_tensor* scores = Typed(GGML_TYPE_F32, cells, rows, kHeads);
      ggml_tensor* mask = F32(cells, rows);
      ggml_tensor* probabilities = Bound(ggml_soft_max_ext(context(), scores, mask, 0.125f, 0.0f));
      EXPECT_TRUE(CheckSoftMax(probabilities).has_value()) << rows;
      // The recorded plan's shared memory: 1,152 bytes at 256 cells, 3,200 at 768.
      EXPECT_EQ(SoftMaxSharedBytes(probabilities), cells == 256 ? 1152U : 3200U);
    }

    // The heads merged back into rows: one copy at one row, else GGML's
    // scalar kernel.
    ggml_tensor* kqv = Typed(GGML_TYPE_F32, kHead, rows, kHeads);
    ggml_tensor* merged =
        Bound(ggml_cont_2d(context(), ggml_permute(context(), kqv, 0, 2, 1, 3), kWidth, rows));
    const auto copy = CheckCont(merged);
    ASSERT_TRUE(copy.has_value()) << copy.error().detail;
    EXPECT_EQ(*copy, rows == 1 ? ContCopy::kMemcpy : ContCopy::kScalar) << rows;

    ggml_tensor* glu = Bound(ggml_swiglu_split(context(), F32(kFfn, rows), F32(kFfn, rows)));
    EXPECT_TRUE(CheckSwiGlu(glu).has_value()) << rows;
  }

  // The decode step's fused products: Q with its bias, and the FFN's gate
  // and up products with their SwiGLU. The products are never written.
  ggml_tensor* x = F32(kWidth);
  ggml_tensor* wq = Typed(GGML_TYPE_F16, kWidth, kWidth);
  ggml_tensor* q = ggml_mul_mat(context(), wq, x);
  EXPECT_TRUE(CheckMulMatVecBias(q, Bound(ggml_add(context(), q, F32(kWidth)))).has_value());
  ggml_tensor* w_gate = Typed(GGML_TYPE_F16, kWidth, kFfn);
  ggml_tensor* w_up = Typed(GGML_TYPE_F16, kWidth, kFfn);
  ggml_tensor* gate = ggml_mul_mat(context(), w_gate, x);
  ggml_tensor* up = ggml_mul_mat(context(), w_up, x);
  EXPECT_TRUE(
      CheckMulMatVecGlu(gate, up, Bound(ggml_swiglu_split(context(), gate, up))).has_value());
}

TEST_F(GgmlOpsValidateTest, GetRowsIsRefusedWhatItsLauncherAssertsOn) {
  ggml_tensor* rows = F32(kWidth, 8);
  ggml_tensor* ids = Typed(GGML_TYPE_I32, 4);
  ggml_tensor* picked = Bound(ggml_get_rows(context(), rows, ids));
  EXPECT_TRUE(CheckGetRows(picked).has_value());
  // F16 APE tables widen into F32 without a vector-copy kernel.
  auto* const from_half = Bound(ggml_get_rows(context(), Typed(GGML_TYPE_F16, kWidth, 8), ids));
  EXPECT_TRUE(CheckGetRows(from_half));
  EXPECT_FALSE(GetRowsVectorized(from_half));
  // An output over the rows it reads.
  ggml_tensor* over = ggml_get_rows(context(), rows, ids);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(rows->data));
  Rejected(CheckGetRows(over));
  // Misaligned rows.
  ggml_tensor* odd = ggml_new_tensor_2d(context(), GGML_TYPE_F32, kWidth, 8);
  TensorArena::Bind(odd, kBase + (next_++ * kSlot) + 2);
  Rejected(CheckGetRows(Bound(ggml_get_rows(context(), odd, ids))));
  // A shape edited after GGML built it.
  ggml_tensor* edited = Bound(ggml_get_rows(context(), rows, ids));
  edited->ne[1] = 5;
  Rejected(CheckGetRows(edited));
  // Rows at an odd pitch take the scalar kernel even at 512 ids.
  ggml_tensor* wide = F32(kWidth + 4, 512);
  ggml_tensor* pitched =
      ggml_view_2d(context(), wide, kWidth, 512, (kWidth + 1) * sizeof(float), 0);
  ggml_tensor* many = Typed(GGML_TYPE_I32, 512);
  ggml_tensor* from_pitched = Bound(ggml_get_rows(context(), pitched, many));
  EXPECT_TRUE(CheckGetRows(from_pitched).has_value());
  EXPECT_FALSE(GetRowsVectorized(from_pitched));
  EXPECT_TRUE(GetRowsVectorized(Bound(ggml_get_rows(context(), F32(kWidth, 512), many))));
}

TEST_F(GgmlOpsValidateTest, GroupedStoresRequireWholeCrossStoreIndependence) {
  namespace kg = llmp::kernels::ggml;
  const auto store = [&](std::int64_t width, std::int64_t rows) {
    return ggml_set_rows(context(), Typed(GGML_TYPE_F16, width, 32), F32(width, rows),
                         Typed(GGML_TYPE_I64, rows));
  };
  auto* a = store(257, 3);
  auto* b = store(33, 5);
  std::array<const ggml_tensor*, 2> pair{a, b};
  ASSERT_TRUE(kg::CheckSetRowsGroup(pair));
  Rejected(kg::CheckSetRowsGroup({}));
  Rejected(kg::CheckSetRowsGroup({pair.data(), 1}));
  std::array<const ggml_tensor*, kg::kSetRowsGroupMax + 1> too_many{};
  too_many.fill(a);
  Rejected(kg::CheckSetRowsGroup(too_many));
  pair[1] = a;
  Rejected(kg::CheckSetRowsGroup(pair));  // unknown index intersection in the same bank
  pair[1] = b;
  const auto old = reinterpret_cast<std::uintptr_t>(b->src[0]->data);
  TensorArena::Bind(b->src[0], reinterpret_cast<std::uintptr_t>(a->data));
  ASSERT_TRUE(CheckSetRows(b));  // each primitive is individually valid
  Rejected(kg::CheckSetRowsGroup(pair));
  TensorArena::Bind(b->src[0], old);
  const auto ids_old = reinterpret_cast<std::uintptr_t>(b->src[1]->data);
  TensorArena::Bind(b->src[1], reinterpret_cast<std::uintptr_t>(a->data));
  ASSERT_TRUE(CheckSetRows(b));
  Rejected(kg::CheckSetRowsGroup(pair));
  TensorArena::Bind(b->src[1], ids_old);
  // Read-only source/index sharing is fine; no new index-payload access.
  auto* c = ggml_set_rows(context(), Typed(GGML_TYPE_F16, 257, 32), a->src[0], a->src[1]);
  pair[1] = c;
  EXPECT_TRUE(kg::CheckSetRowsGroup(pair));
  c->nb[1] += 1;
  Rejected(kg::CheckSetRowsGroup(pair));
  c->nb[1] -= 1;
  auto* source = c->src[0];
  const auto old_shape = source->ne[1];
  source->ne[1] = std::numeric_limits<std::int64_t>::max();
  source->ne[2] = 4;
  source->nb[1] = source->nb[2] = source->nb[3] = 0;
  Rejected(kg::CheckSetRowsForGrouping(c));  // signed product would overflow
  source->ne[1] = (std::int64_t{1} << 32U) / source->ne[0] + 1;
  source->ne[2] = 1;
  Rejected(kg::CheckSetRowsForGrouping(c));  // finite but exceeds U32 maximum
  source->ne[1] = old_shape;
}

TEST_F(GgmlOpsValidateTest, GroupedStoresAcceptF32AndI32IdsAndRejectF16IntoF32) {
  namespace kg = llmp::kernels::ggml;
  auto* f32_i64 = ggml_set_rows(context(), F32(64, 16), F32(64, 7), Typed(GGML_TYPE_I64, 7));
  auto* f32_i32 = ggml_set_rows(context(), F32(48, 16), F32(48, 7), Typed(GGML_TYPE_I32, 7));
  auto* f16_f32_i32 =
      ggml_set_rows(context(), Typed(GGML_TYPE_F16, 32, 16), F32(32, 7), Typed(GGML_TYPE_I32, 7));
  auto* f16_f16_i32 = ggml_set_rows(context(), Typed(GGML_TYPE_F16, 32, 16),
                                    Typed(GGML_TYPE_F16, 32, 7), Typed(GGML_TYPE_I32, 7));
  std::array<const ggml_tensor*, 4> mixed{f32_i64, f32_i32, f16_f32_i32, f16_f16_i32};
  EXPECT_TRUE(kg::CheckSetRowsGroup(mixed));
  // F16 -> F32 and BF16 -> BF16 are rejected by grouping.
  auto* f16_into_f32 =
      ggml_set_rows(context(), F32(32, 16), Typed(GGML_TYPE_F16, 32, 7), Typed(GGML_TYPE_I64, 7));
  auto* bf16_store = ggml_set_rows(context(), Typed(GGML_TYPE_BF16, 32, 16),
                                   Typed(GGML_TYPE_BF16, 32, 7), Typed(GGML_TYPE_I64, 7));
  Rejected(kg::CheckSetRowsForGrouping(f16_into_f32));
  Rejected(kg::CheckSetRowsForGrouping(bf16_store));
}

TEST_F(GgmlOpsValidateTest, SetRowsWritesF32RowsIntoF16AtI64Indices) {
  ggml_tensor* cache = Typed(GGML_TYPE_F16, kKvWidth, kCells);
  ggml_tensor* values = F32(kKvWidth, 4);
  ggml_tensor* ids = Typed(GGML_TYPE_I64, 4);
  EXPECT_TRUE(CheckSetRows(ggml_set_rows(context(), cache, values, ids)).has_value());
  // I32 indices and an F32 destination take other kernel instances.
  Rejected(CheckSetRows(ggml_set_rows(context(), cache, values, Typed(GGML_TYPE_I32, 4))));
  Rejected(
      CheckSetRows(ggml_set_rows(context(), Typed(GGML_TYPE_F32, kKvWidth, kCells), values, ids)));
  // Values or indices inside the destination.
  ggml_tensor* inside = ggml_view_2d(context(), cache, kKvWidth / 2, 4, cache->nb[1], 0);
  ggml_tensor* inside_f32 = ggml_new_tensor_2d(context(), GGML_TYPE_F32, kKvWidth, 4);
  TensorArena::Bind(inside_f32, reinterpret_cast<std::uintptr_t>(inside->data));
  Rejected(CheckSetRows(ggml_set_rows(context(), cache, inside_f32, ids)));
  ggml_tensor* ids_inside = ggml_new_tensor_1d(context(), GGML_TYPE_I64, 4);
  TensorArena::Bind(ids_inside, reinterpret_cast<std::uintptr_t>(cache->data) + 64);
  Rejected(CheckSetRows(ggml_set_rows(context(), cache, values, ids_inside)));
  // A destination bound again after the node was built: a stale view.
  ggml_tensor* write = ggml_set_rows(context(), cache, values, ids);
  TensorArena::Bind(cache, kBase + (next_++ * kSlot));
  Rejected(CheckSetRows(write));
}

TEST_F(GgmlOpsValidateTest, RopeTakesNeoxOverF32AndMayRunInPlace) {
  ggml_tensor* positions = Typed(GGML_TYPE_I32, 3);
  ggml_tensor* x = Typed(GGML_TYPE_F32, kHead, kHeads, 3);
  EXPECT_TRUE(CheckRope(Bound(QwenRope(context(), x, positions))).has_value());
  EXPECT_TRUE(CheckRope(ggml_rope_ext_inplace(context(), x, positions, nullptr,
                                              static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX, 32768,
                                              1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))
                  .has_value());
  // Normal mode uses the extended launcher. Checked factors are also valid
  // for the NEOX primitive and its fused KV store.
  Rejected(CheckRope(Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                                         GGML_ROPE_TYPE_NORMAL, 32768, 1000000.0f, 1.0f, 0.0f, 1.0f,
                                         32.0f, 1.0f))));
  EXPECT_TRUE(CheckRope(Bound(ggml_rope_ext(context(), x, positions, F32(kHead / 2),
                                            static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX, 32768,
                                            1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f)))
                  .has_value());
  // A rotation offset, an odd rotated part and an output over the positions.
  ggml_tensor* offset = Bound(QwenRope(context(), x, positions));
  offset->op_params[15] = 2;
  Rejected(CheckRope(offset));
  ggml_tensor* odd = Bound(QwenRope(context(), x, positions));
  odd->op_params[1] = 63;
  Rejected(CheckRope(odd));
  ggml_tensor* over = QwenRope(context(), x, positions);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(positions->data));
  Rejected(CheckRope(over));
  // A single-row output one head into its input.
  ggml_tensor* shifted = QwenRope(context(), x, positions);
  TensorArena::Bind(shifted, reinterpret_cast<std::uintptr_t>(x->data) + x->nb[1]);
  Rejected(CheckRope(shifted));
  // Proportional RoPE delegates to CheckRopeExt when op_params[11] != 0.
  ggml_tensor* proportional = Bound(QwenRope(context(), x, positions));
  proportional->op_params[11] = 33;
  EXPECT_TRUE(CheckRope(proportional).has_value());
  proportional->op_params[11] = 32;
  Rejected(CheckRope(proportional));
  proportional->op_params[11] = static_cast<int>(kHead) + 3;
  Rejected(CheckRope(proportional));
  // Invalid float parameters and YaRN/Llama 3 bounds.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, nan, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, 0.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, 10000.0f, 0.0f, 0.0f, 1.0f, 32.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, 10000.0f, 1.0f, 0.0f, 0.0f, 32.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 0.25f, 1.0f, 1.0f, 32.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, 10000.0f, 0.25f, 1.0f, 1.0f, 1.0f, 1.0f))));
  Rejected(CheckRope(
      Bound(ggml_rope_ext(context(), x, positions, nullptr, static_cast<int>(kHead),
                          GGML_ROPE_TYPE_NEOX, 32768, 10000.0f, 0.25f, -1.0f, 1.0f, 32.0f, 0.0f))));
}

TEST_F(GgmlOpsValidateTest, TheFusedRopeWritesOnlyAFlatteningViewIntoF16) {
  ggml_tensor* positions = Typed(GGML_TYPE_I32, 3);
  ggml_tensor* x = Typed(GGML_TYPE_F32, kHead, kKvHeads, 3);
  ggml_tensor* cache = Typed(GGML_TYPE_F16, kKvWidth, kCells);
  ggml_tensor* ids = Typed(GGML_TYPE_I64, 3);
  const auto write = [&](ggml_tensor* rope, ggml_tensor* destination, std::size_t offset = 0) {
    ggml_tensor* view = ggml_view_2d(context(), rope, kKvWidth, 3, rope->nb[2], offset);
    return ggml_set_rows(context(), destination, view, ids);
  };
  ggml_tensor* rope = QwenRope(context(), x, positions);
  EXPECT_TRUE(CheckRopeSetRows(rope, write(rope, cache)).has_value());
  // Upstream fuses into F32 too; the implementation writes the F16 cache.
  Rejected(CheckRopeSetRows(rope, write(rope, Typed(GGML_TYPE_F32, kKvWidth, kCells))));
  // A view that does not start at the RoPE, or of another tensor.
  ggml_tensor* other = QwenRope(context(), x, positions);
  Rejected(CheckRopeSetRows(rope, write(other, cache)));
  // A write over the RoPE's input.
  ggml_tensor* over = ggml_new_tensor_2d(context(), GGML_TYPE_F16, kKvWidth, kCells);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(x->data));
  Rejected(CheckRopeSetRows(rope, write(rope, over)));
  // An in-place RoPE is a view of its input, which upstream's gate never
  // fuses.
  ggml_tensor* in_place =
      ggml_rope_ext_inplace(context(), x, positions, nullptr, static_cast<int>(kHead),
                            GGML_ROPE_TYPE_NEOX, 32768, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
  Rejected(CheckRopeSetRows(in_place, write(in_place, cache)));
}

TEST_F(GgmlOpsValidateTest, SoftMaxTakesAnF32MaskAndNoAlibi) {
  ggml_tensor* scores = Typed(GGML_TYPE_F32, 256, 4, kHeads);
  ggml_tensor* mask = F32(256, 4);
  EXPECT_TRUE(
      CheckSoftMax(Bound(ggml_soft_max_ext(context(), scores, mask, 0.125f, 0.0f))).has_value());
  EXPECT_TRUE(
      CheckSoftMax(Bound(ggml_soft_max_ext(context(), scores, nullptr, 1.0f, 0.0f))).has_value());
  EXPECT_TRUE(
      CheckSoftMax(ggml_soft_max_ext_inplace(context(), scores, mask, 0.125f, 0.0f)).has_value());
  Rejected(CheckSoftMax(Bound(ggml_soft_max_ext(context(), scores, mask, 0.125f, 8.0f))));
  Rejected(CheckSoftMax(
      Bound(ggml_soft_max_ext(context(), scores, Typed(GGML_TYPE_F16, 256, 4), 0.125f, 0.0f))));
  // A mask with fewer rows than the scores, edited after GGML built it.
  ggml_tensor* short_mask = Bound(ggml_soft_max_ext(context(), scores, F32(256, 4), 0.125f, 0.0f));
  short_mask->src[1]->ne[1] = 3;
  Rejected(CheckSoftMax(short_mask));
  // Output over the mask.
  ggml_tensor* over = ggml_soft_max_ext(context(), scores, mask, 0.125f, 0.0f);
  TensorArena::Bind(over, reinterpret_cast<std::uintptr_t>(mask->data));
  Rejected(CheckSoftMax(over));
}

TEST_F(GgmlOpsValidateTest, ContCopiesAsUpstreamChooses) {
  // A pitched block of the same shape: one two-dimensional copy.
  ggml_tensor* wide = F32(kWidth + 16, 4);
  ggml_tensor* block = ggml_view_2d(context(), wide, kWidth, 4, wide->nb[1], 0);
  const auto pitched = CheckCont(Bound(ggml_cont(context(), block)));
  ASSERT_TRUE(pitched.has_value()) << pitched.error().detail;
  EXPECT_EQ(*pitched, ContCopy::kMemcpy2d);
  // Transposed rows: upstream's tiled transpose (DeepSeek V4's compressor
  // transposes its windows so).
  ggml_tensor* square = F32(64, 32);
  const auto tiled = CheckCont(Bound(ggml_cont(context(), ggml_transpose(context(), square))));
  ASSERT_TRUE(tiled.has_value()) << tiled.error().detail;
  EXPECT_EQ(*tiled, ContCopy::kTranspose);
  ggml_tensor* windows = Typed(GGML_TYPE_F32, 512, 8, 3);
  const auto permuted =
      CheckCont(Bound(ggml_cont(context(), ggml_permute(context(), windows, 1, 0, 2, 3))));
  ASSERT_TRUE(permuted.has_value()) << permuted.error().detail;
  EXPECT_EQ(*permuted, ContCopy::kTranspose);
  // Upstream would tile this transpose of a narrowed matrix too (its rows
  // are columns, and its one matrix's stride, free since ne2 is 1, is
  // ne0·ne1 elements), but the tile kernel reads column i0 at i0·ne1
  // elements, not at nb[0]: refused.
  ggml_tensor* narrow = ggml_transpose(
      context(),
      ggml_view_3d(context(), F32(8, 4), 2, 4, 1, 8 * sizeof(float), 8 * sizeof(float), 0));
  ASSERT_EQ(narrow->nb[0], 8 * sizeof(float));
  ASSERT_EQ(narrow->nb[1], sizeof(float));
  ASSERT_EQ(narrow->nb[2], static_cast<std::size_t>(narrow->ne[0] * narrow->ne[1]) * sizeof(float));
  Rejected(CheckCont(Bound(ggml_cont(context(), narrow))));
  // Contiguous I32 copies whole; strided I32 uses the owned integer kernel.
  const auto ids = CheckCont(Bound(ggml_cont(context(), Typed(GGML_TYPE_I32, 64, 2))));
  ASSERT_TRUE(ids.has_value()) << ids.error().detail;
  EXPECT_EQ(*ids, ContCopy::kMemcpy);
  ggml_tensor* id_rows = Typed(GGML_TYPE_I32, 64, 2);
  const auto integer_pitched = CheckCont(
      Bound(ggml_cont(context(), ggml_view_2d(context(), id_rows, 32, 2, id_rows->nb[1], 0))));
  ASSERT_TRUE(integer_pitched);
  EXPECT_EQ(*integer_pitched, ContCopy::kScalar);
  // BF16 copies whole when contiguous and uses the scalar kernel when strided.
  const auto bf16 = CheckCont(Bound(ggml_cont(context(), Typed(GGML_TYPE_BF16, 64, 2))));
  ASSERT_TRUE(bf16.has_value()) << bf16.error().detail;
  EXPECT_EQ(*bf16, ContCopy::kMemcpy);
  ggml_tensor* bf16_rows = Typed(GGML_TYPE_BF16, 64, 2);
  const auto bf16_pitched = CheckCont(
      Bound(ggml_cont(context(), ggml_view_2d(context(), bf16_rows, 32, 2, bf16_rows->nb[1], 0))));
  ASSERT_TRUE(bf16_pitched.has_value()) << bf16_pitched.error().detail;
  EXPECT_EQ(*bf16_pitched, ContCopy::kScalar);
  // Unsupported I64, and an output over its input.
  Rejected(CheckCont(Bound(ggml_cont(context(), Typed(GGML_TYPE_I64, 64, 2)))));
  ggml_tensor* heads = Typed(GGML_TYPE_F32, kHead, 4, kHeads);
  ggml_tensor* merged =
      ggml_cont_2d(context(), ggml_permute(context(), heads, 0, 2, 1, 3), kWidth, 4);
  TensorArena::Bind(merged, reinterpret_cast<std::uintptr_t>(heads->data) + 256);
  Rejected(CheckCont(merged));
}

TEST_F(GgmlOpsValidateTest, ContF16CopiesMatchDispatchAndRejectInvalidAliases) {
  auto* root = Typed(GGML_TYPE_F16, 20, 3);
  for (const auto pitch : {std::size_t{16}, std::size_t{40}}) {
    auto* view = ggml_view_2d(context(), root, 8, 3, pitch, 2);
    const auto copy = CheckCont(Bound(ggml_cont(context(), view)));
    ASSERT_TRUE(copy) << copy.error().detail;
    EXPECT_EQ(*copy, pitch == 16 ? ContCopy::kMemcpy : ContCopy::kMemcpy2d);
  }
  for (const auto first : {std::size_t{0}, std::size_t{4}})
    for (const auto pitch : {std::size_t{0}, std::size_t{6}, std::size_t{40}}) {
      auto* view = ggml_view_2d(context(), root, 8, 3, pitch, 2);
      view->nb[0] = first;
      const auto copy = CheckCont(Bound(ggml_cont(context(), view)));
      ASSERT_TRUE(copy) << copy.error().detail;
      EXPECT_EQ(*copy, ContCopy::kScalar);
    }
  auto* packed = ggml_view_2d(context(), root, 8, 3, 16, 2);
  auto* transposed = ggml_transpose(context(), packed);
  const auto copy = CheckCont(Bound(ggml_cont(context(), transposed)));
  ASSERT_TRUE(copy) << copy.error().detail;
  EXPECT_EQ(*copy, ContCopy::kTranspose);
  // Upstream's tiled path ignores nb0: a narrowed pitched transpose is not valid.
  auto* narrow = ggml_transpose(context(), ggml_view_3d(context(), root, 2, 3, 1, 16, 12, 2));
  Rejected(CheckCont(Bound(ggml_cont(context(), narrow))));
  auto* odd = ggml_view_2d(context(), root, 8, 3, 40, 2);
  odd->nb[0] = 3;
  Rejected(CheckCont(Bound(ggml_cont(context(), odd))));
  auto* shifted = ggml_view_2d(context(), root, 8, 3, 40, 1);
  Rejected(CheckCont(Bound(ggml_cont(context(), shifted))));
  auto* overlap = Bound(ggml_cont(context(), packed));
  TensorArena::Bind(overlap, reinterpret_cast<std::uintptr_t>(root->data) + 4);
  Rejected(CheckCont(overlap));
  // Same-root disjoint slices remain legal; root identity alone is not aliasing.
  TensorArena::Bind(overlap, reinterpret_cast<std::uintptr_t>(root->data) + 64);
  EXPECT_TRUE(CheckCont(overlap));
}

TEST_F(GgmlOpsValidateTest, SwiGluIsSplitAndMayRunInPlace) {
  ggml_tensor* gate = F32(kFfn, 3);
  ggml_tensor* up = F32(kFfn, 3);
  EXPECT_TRUE(CheckSwiGlu(Bound(ggml_swiglu_split(context(), gate, up))).has_value());
  // In place over the gate: each element is read, then written.
  ggml_tensor* in_place = ggml_swiglu_split(context(), gate, up);
  TensorArena::Bind(in_place, reinterpret_cast<std::uintptr_t>(gate->data));
  EXPECT_TRUE(CheckSwiGlu(in_place).has_value());
  // One tensor holding both halves, and another GLU operation.
  Rejected(CheckSwiGlu(Bound(ggml_swiglu(context(), F32(2 * kFfn, 3)))));
  Rejected(CheckSwiGlu(Bound(ggml_geglu_split(context(), gate, up))));
  // An output one row into the gate.
  ggml_tensor* shifted = ggml_swiglu_split(context(), gate, up);
  TensorArena::Bind(shifted, reinterpret_cast<std::uintptr_t>(gate->data) + gate->nb[1]);
  Rejected(CheckSwiGlu(shifted));
}

TEST_F(GgmlOpsValidateTest, GemmaGeGluTakesIndependentUniformRowsAndRefusesVariants) {
  namespace kg = llmp::kernels::ggml;
  for (const std::int64_t width : {2112, 704}) {
    for (const std::int64_t rows : {1, 4}) {
      auto* both = F32(2 * width, rows);
      auto* gate = ggml_view_2d(context(), both, width, rows, both->nb[1], 0);
      auto* up = ggml_view_2d(context(), both, width, rows, both->nb[1],
                              static_cast<std::size_t>(width) * sizeof(float));
      auto* glu = Bound(ggml_geglu_split(context(), gate, up));
      EXPECT_TRUE(kg::CheckGeGlu(glu));
      Rejected(CheckSwiGlu(glu));
      Rejected(kg::CheckGeGlu(Bound(ggml_swiglu_split(context(), gate, up))));
      glu->op_params[1] = 1;
      Rejected(kg::CheckGeGlu(glu));
      glu->op_params[1] = 0;
      TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(both->data));
      Rejected(kg::CheckGeGlu(glu));  // strided gate cannot be overwritten densely
    }
  }
  auto* gate = F32(704, 4);
  auto* up = F32(704, 4);
  auto* glu = ggml_geglu_split(context(), gate, up);
  TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(gate->data));
  EXPECT_TRUE(kg::CheckGeGlu(glu));  // exact in place over packed gate
  TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(up->data));
  EXPECT_TRUE(kg::CheckGeGlu(glu));
  TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(up->data) + sizeof(float));
  Rejected(kg::CheckGeGlu(glu));
  Rejected(kg::CheckGeGlu(Bound(ggml_geglu(context(), F32(1408, 4)))));
  Rejected(kg::CheckGeGlu(Bound(ggml_geglu_erf_split(context(), gate, up))));
  Rejected(kg::CheckGeGlu(Bound(ggml_geglu_quick_split(context(), gate, up))));
  Rejected(kg::CheckGeGlu(Bound(
      ggml_geglu_split(context(), Typed(GGML_TYPE_F16, 704, 4), Typed(GGML_TYPE_F16, 704, 4)))));
  TensorArena::Bind(glu, kBase + 60 * kSlot + 1);
  Rejected(kg::CheckGeGlu(glu));
}

TEST_F(GgmlOpsValidateTest, GemmaExpertGeGluViewsRequireUniformRowsAndCurrentBindings) {
  namespace kg = llmp::kernels::ggml;
  auto* both = Typed(GGML_TYPE_F32, 1408, 8, 4);
  auto* gate = ggml_view_3d(context(), both, 704, 8, 4, both->nb[1], both->nb[2], 0);
  auto* up =
      ggml_view_3d(context(), both, 704, 8, 4, both->nb[1], both->nb[2], 704 * sizeof(float));
  auto* glu = Bound(ggml_geglu_split(context(), gate, up));
  EXPECT_TRUE(kg::CheckGeGlu(glu));
  up->nb[2] += sizeof(float);
  Rejected(kg::CheckGeGlu(glu));
  up->nb[2] -= sizeof(float);
  up->nb[0] *= 2;
  Rejected(kg::CheckGeGlu(glu));
  up->nb[0] /= 2;
  TensorArena::Bind(both, kBase + 99 * kSlot);  // stale children
  Rejected(kg::CheckGeGlu(glu));
}

TEST_F(GgmlOpsValidateTest, GemmaMmvfGeGluFusionPreservesItsOwnOneColumnContract) {
  namespace kg = llmp::kernels::ggml;
  for (const std::int64_t rows : {1, 4}) {
    auto* x = F32(2816, rows);
    auto* wg = Typed(GGML_TYPE_F16, 2816, 2112);
    auto* wu = Typed(GGML_TYPE_F16, 2816, 2112);
    auto* gate = ggml_mul_mat(context(), wg, x);
    auto* up = ggml_mul_mat(context(), wu, x);
    ggml_prec_set_acc(gate, GGML_PREC_F32);
    ggml_prec_set_acc(up, GGML_PREC_F32);
    auto* glu = Bound(ggml_geglu_split(context(), gate, up));
    EXPECT_EQ(kg::CheckMulMatVecGeGlu(gate, up, glu).has_value(), rows == 1);
    ggml_prec_set_acc(gate, GGML_PREC_UNDEFINED);
    Rejected(kg::CheckMulMatVecGeGlu(gate, up, glu));
    ggml_prec_set_acc(gate, GGML_PREC_F32);
    Rejected(CheckMulMatVecGlu(gate, up, glu));
    Rejected(kg::CheckMulMatVecGeGlu(up, gate, glu));
    glu->op_params[1] = 1;
    Rejected(kg::CheckMulMatVecGeGlu(gate, up, glu));
    glu->op_params[1] = 0;
    TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(wg->data));
    Rejected(kg::CheckMulMatVecGeGlu(gate, up, glu));
  }
}

TEST_F(GgmlOpsValidateTest, FusedMmvfTakesOneColumnAndItsOwnOperands) {
  ggml_tensor* x = F32(kWidth);
  ggml_tensor* w = Typed(GGML_TYPE_F16, kWidth, kWidth);
  ggml_tensor* bias = F32(kWidth);
  ggml_tensor* product = ggml_mul_mat(context(), w, x);
  EXPECT_TRUE(CheckMulMatVecBias(product, Bound(ggml_add(context(), bias, product))).has_value());
  // In place over the bias (a residual that is not needed again).
  ggml_tensor* into_bias = ggml_add(context(), product, bias);
  TensorArena::Bind(into_bias, reinterpret_cast<std::uintptr_t>(bias->data));
  EXPECT_TRUE(CheckMulMatVecBias(product, into_bias).has_value());
  // Two columns; a broadcast bias; an add of something else; an output over
  // the input.
  ggml_tensor* two = F32(kWidth, 2);
  ggml_tensor* products = ggml_mul_mat(context(), w, two);
  Rejected(CheckMulMatVecBias(products, Bound(ggml_add(context(), products, F32(kWidth, 2)))));
  Rejected(CheckMulMatVecBias(products, Bound(ggml_add(context(), products, bias))));
  Rejected(CheckMulMatVecBias(product, Bound(ggml_add(context(), bias, bias))));
  ggml_tensor* over_input = ggml_add(context(), product, bias);
  TensorArena::Bind(over_input, reinterpret_cast<std::uintptr_t>(x->data));
  Rejected(CheckMulMatVecBias(product, over_input));

  ggml_tensor* w_gate = Typed(GGML_TYPE_F16, kWidth, kFfn);
  ggml_tensor* w_up = Typed(GGML_TYPE_F16, kWidth, kFfn);
  ggml_tensor* gate = ggml_mul_mat(context(), w_gate, x);
  ggml_tensor* up = ggml_mul_mat(context(), w_up, x);
  EXPECT_TRUE(
      CheckMulMatVecGlu(gate, up, Bound(ggml_swiglu_split(context(), gate, up))).has_value());
  // Gate and up in the other order, or of different inputs.
  Rejected(CheckMulMatVecGlu(up, gate, Bound(ggml_swiglu_split(context(), gate, up))));
  ggml_tensor* other_up = ggml_mul_mat(context(), w_up, F32(kWidth));
  Rejected(CheckMulMatVecGlu(gate, other_up, Bound(ggml_swiglu_split(context(), gate, other_up))));
  // Gate weights of another type, or F32 weights paired with F16.
  ggml_tensor* f32_gate = ggml_mul_mat(context(), Typed(GGML_TYPE_F32, kWidth, kFfn), x);
  Rejected(CheckMulMatVecGlu(f32_gate, up, Bound(ggml_swiglu_split(context(), f32_gate, up))));
  // GEGLU: upstream fuses it, the implementation takes SwiGLU.
  Rejected(CheckMulMatVecGlu(gate, up, Bound(ggml_geglu_split(context(), gate, up))));
  // The GLU over the gate weights.
  ggml_tensor* over_weights = ggml_swiglu_split(context(), gate, up);
  TensorArena::Bind(over_weights, reinterpret_cast<std::uintptr_t>(w_gate->data));
  Rejected(CheckMulMatVecGlu(gate, up, over_weights));
}

// Upstream's fusion gates on GGML graphs of Qwen2's layer, as llama.cpp
// builds them.
class GgmlFusionTest : public GgmlOpsValidateTest {
 protected:
  // The nodes GGML's graph would record for `outputs`, in its order.
  static std::vector<ggml_tensor*> Graph(std::initializer_list<ggml_tensor*> outputs) {
    auto nodes = GraphOrder(std::span<ggml_tensor* const>(outputs.begin(), outputs.size()));
    const llmp::kernels::ggml::detail::GraphReadIndex reads(nodes, {});
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      EXPECT_EQ(bool(MulMatGluFusionAt(nodes, i)), bool(MulMatGluFusionAt(nodes, i, &reads)));
      EXPECT_EQ(bool(MulMatAddFusionAt(nodes, i)), bool(MulMatAddFusionAt(nodes, i, &reads)));
      EXPECT_EQ(bool(RopeSetRowsFusionAt(nodes, i)), bool(RopeSetRowsFusionAt(nodes, i, &reads)));
      EXPECT_EQ(bool(llmp::kernels::ggml::RmsNormMulFusionAt(nodes, i)),
                bool(llmp::kernels::ggml::RmsNormMulFusionAt(nodes, i, &reads)));
    }
    return nodes;
  }

  static std::size_t IndexOf(const std::vector<ggml_tensor*>& graph, const ggml_tensor* node) {
    return static_cast<std::size_t>(std::ranges::find(graph, node) - graph.begin());
  }

  // An RMSNorm-mul, the input that follows it in the layer.
  ggml_tensor* Normed(std::int64_t rows = 1) {
    ggml_tensor* norm = Bound(ggml_rms_norm(context(), F32(kWidth, rows), 1e-6f));
    return Bound(ggml_mul(context(), norm, F32(kWidth)));
  }
};

TEST_F(GgmlFusionTest, TheDecodeFfnFusesGateUpAndDownWithTheResidual) {
  ggml_tensor* residual = F32(kWidth);
  ggml_tensor* x = Normed();
  ggml_tensor* up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* glu = Bound(ggml_swiglu_split(context(), gate, up));
  ggml_tensor* down = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kFfn, kWidth), glu));
  ggml_tensor* out = Bound(ggml_add(context(), down, residual));
  const std::vector<ggml_tensor*> graph = Graph({out});
  // GGML's order, inputs first and left to right, leaves omitted: the gate
  // product comes first, as the gate requires.
  EXPECT_EQ(graph, (std::vector<ggml_tensor*>{x->src[0], x, gate, up, glu, down, out}));
  const std::size_t at = IndexOf(graph, gate);
  ASSERT_LT(at, graph.size());
  ASSERT_EQ(IndexOf(graph, up), at + 1);
  const auto fused = MulMatGluFusionAt(graph, at);
  if (!fused) {
    FAIL() << "not fused";
  }
  const llmp::kernels::ggml::MulMatGluNodes nodes = *fused;
  EXPECT_EQ(nodes.gate, gate);
  EXPECT_EQ(nodes.up, up);
  EXPECT_EQ(nodes.glu, glu);
  EXPECT_TRUE(CheckMulMatVecGlu(nodes.gate, nodes.up, nodes.glu).has_value());
  EXPECT_FALSE(MulMatGluFusionAt(graph, at + 1).has_value());
  EXPECT_FALSE(MulMatAddFusionAt(graph, at).has_value());
  const auto residual_add = MulMatAddFusionAt(graph, IndexOf(graph, down));
  if (!residual_add) {
    FAIL() << "not fused";
  }
  EXPECT_EQ(residual_add->mul_mat, down);
  EXPECT_EQ(residual_add->add, out);
}

TEST_F(GgmlFusionTest, TheGluGateComparesDataRangesAndUses) {
  // The GLU written over its input, a computed node: upstream does not fuse.
  ggml_tensor* x = Normed();
  ggml_tensor* up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* glu = ggml_swiglu_split(context(), gate, up);
  TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(x->data));
  const std::vector<ggml_tensor*> graph = Graph({glu});
  const std::size_t at = IndexOf(graph, gate);
  EXPECT_FALSE(FusionMemoryClear(graph, at, 3, at + 2));
  EXPECT_FALSE(MulMatGluFusionAt(graph, at).has_value());
  // Over an elided intermediate it may be.
  TensorArena::Bind(glu, reinterpret_cast<std::uintptr_t>(up->data));
  EXPECT_TRUE(MulMatGluFusionAt(graph, at).has_value());
  // Over a leaf input upstream does not look.
  ggml_tensor* leaf = F32(kWidth);
  ggml_tensor* leaf_up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), leaf));
  ggml_tensor* leaf_gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), leaf));
  ggml_tensor* over_leaf = ggml_swiglu_split(context(), leaf_gate, leaf_up);
  TensorArena::Bind(over_leaf, reinterpret_cast<std::uintptr_t>(leaf->data));
  const std::vector<ggml_tensor*> leaf_graph = Graph({over_leaf});
  EXPECT_TRUE(MulMatGluFusionAt(leaf_graph, IndexOf(leaf_graph, leaf_gate)).has_value());

  // A product with another use, or marked as a graph output.
  ggml_tensor* y = Normed();
  ggml_tensor* y_up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), y));
  ggml_tensor* y_gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), y));
  ggml_tensor* y_glu = Bound(ggml_swiglu_split(context(), y_gate, y_up));
  ggml_tensor* also = Bound(ggml_add(context(), y_up, y_up));
  const std::vector<ggml_tensor*> used = Graph({y_glu, also});
  EXPECT_FALSE(MulMatGluFusionAt(used, IndexOf(used, y_gate)).has_value());
  ggml_tensor* z = Normed();
  ggml_tensor* z_up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), z));
  ggml_tensor* z_gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), z));
  ggml_set_output(z_gate);
  const std::vector<ggml_tensor*> output = Graph({ggml_swiglu_split(context(), z_gate, z_up)});
  EXPECT_FALSE(MulMatGluFusionAt(output, IndexOf(output, z_gate)).has_value());
}

TEST_F(GgmlFusionTest, TheGluGateNeedsTheGateProductFirstAndTheSameWeightsLayout) {
  // The up product computed first: upstream's gate reads the pair by
  // position and does not fuse.
  ggml_tensor* x = Normed();
  ggml_tensor* up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), x));
  ggml_tensor* glu = Bound(ggml_swiglu_split(context(), gate, up));
  const std::vector<ggml_tensor*> graph = Graph({up, glu});
  ASSERT_EQ(IndexOf(graph, gate), IndexOf(graph, up) + 1);
  EXPECT_FALSE(MulMatGluFusionAt(graph, IndexOf(graph, up)).has_value());
  // Weights of different types.
  ggml_tensor* y = Normed();
  ggml_tensor* f32_up = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F32, kWidth, kFfn), y));
  ggml_tensor* f16_gate = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kFfn), y));
  const std::vector<ggml_tensor*> mixed = Graph({ggml_swiglu_split(context(), f16_gate, f32_up)});
  EXPECT_FALSE(MulMatGluFusionAt(mixed, IndexOf(mixed, f16_gate)).has_value());
}

TEST_F(GgmlFusionTest, TheBiasGateTakesAnAddOfTheProductsShape) {
  // Q with its bias, then its reshape for RoPE.
  ggml_tensor* x = Normed();
  ggml_tensor* q = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kWidth), x));
  ggml_tensor* biased = Bound(ggml_add(context(), q, F32(kWidth)));
  const std::vector<ggml_tensor*> graph =
      Graph({ggml_reshape_3d(context(), biased, kHead, kHeads, 1)});
  const auto fused = MulMatAddFusionAt(graph, IndexOf(graph, q));
  if (!fused) {
    FAIL() << "not fused";
  }
  EXPECT_TRUE(CheckMulMatVecBias(fused->mul_mat, fused->add).has_value());
  // A broadcast bias over two columns is not fused; neither is a product
  // with a second use.
  ggml_tensor* rows = Normed(2);
  ggml_tensor* q2 = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kWidth), rows));
  const std::vector<ggml_tensor*> broadcast = Graph({Bound(ggml_add(context(), q2, F32(kWidth)))});
  EXPECT_FALSE(MulMatAddFusionAt(broadcast, IndexOf(broadcast, q2)).has_value());
  ggml_tensor* q3 = Bound(ggml_mul_mat(context(), Typed(GGML_TYPE_F16, kWidth, kWidth), x));
  ggml_tensor* sum = Bound(ggml_add(context(), q3, F32(kWidth)));
  const std::vector<ggml_tensor*> reused = Graph({sum, Bound(ggml_mul(context(), q3, q3))});
  EXPECT_FALSE(MulMatAddFusionAt(reused, IndexOf(reused, q3)).has_value());
}

TEST_F(GgmlFusionTest, TheRopeGateFusesTheKWriteUnlessItOverlapsTheInput) {
  constexpr std::int64_t kRows = 4;
  const auto k_write = [&](ggml_tensor* cache, int mode) {
    ggml_tensor* k = Bound(ggml_add(context(), F32(kKvWidth, kRows), F32(kKvWidth)));
    ggml_tensor* positions = Typed(GGML_TYPE_I32, kRows);
    ggml_tensor* rope = Bound(ggml_rope_ext(
        context(), ggml_reshape_3d(context(), k, kHead, kKvHeads, kRows), positions, nullptr,
        static_cast<int>(kHead), mode, 32768, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f));
    ggml_tensor* view = ggml_view_2d(context(), rope, kKvWidth, kRows, rope->nb[2], 0);
    return std::pair{rope, ggml_set_rows(context(), cache, view, Typed(GGML_TYPE_I64, kRows))};
  };
  ggml_tensor* cache = Typed(GGML_TYPE_F16, kKvWidth, kCells);
  const auto [rope, write] = k_write(cache, GGML_ROPE_TYPE_NEOX);
  const std::vector<ggml_tensor*> graph = Graph({write});
  const auto fused = RopeSetRowsFusionAt(graph, IndexOf(graph, rope));
  if (!fused) {
    FAIL() << "not fused";
  }
  EXPECT_EQ(fused->set_rows, write);
  EXPECT_TRUE(CheckRopeSetRows(fused->rope, fused->set_rows).has_value());
  // The normal mode fuses upstream too; the implementation refuses it.
  const auto [normal, normal_write] =
      k_write(Typed(GGML_TYPE_F16, kKvWidth, kCells), GGML_ROPE_TYPE_NORMAL);
  const std::vector<ggml_tensor*> normal_graph = Graph({normal_write});
  ASSERT_TRUE(RopeSetRowsFusionAt(normal_graph, IndexOf(normal_graph, normal)).has_value());
  Rejected(CheckRopeSetRows(normal, normal_write));
  // A cache over the RoPE's (computed) input: upstream does not fuse.
  ggml_tensor* overlapping = ggml_new_tensor_2d(context(), GGML_TYPE_F16, kKvWidth, kCells);
  const auto [over_rope, over_write] = k_write(overlapping, GGML_ROPE_TYPE_NEOX);
  TensorArena::Bind(overlapping, reinterpret_cast<std::uintptr_t>(over_rope->src[0]->data));
  TensorArena::Bind(over_write, reinterpret_cast<std::uintptr_t>(over_rope->src[0]->data));
  const std::vector<ggml_tensor*> over_graph = Graph({over_write});
  EXPECT_FALSE(RopeSetRowsFusionAt(over_graph, IndexOf(over_graph, over_rope)).has_value());
  // Q's RoPE is not followed by a write.
  ggml_tensor* q = ggml_reshape_3d(context(), F32(kHead * kHeads, kRows), kHead, kHeads, kRows);
  ggml_tensor* q_rope = Bound(QwenRope(context(), q, Typed(GGML_TYPE_I32, kRows)));
  const std::vector<ggml_tensor*> q_graph = Graph({q_rope});
  EXPECT_FALSE(RopeSetRowsFusionAt(q_graph, IndexOf(q_graph, q_rope)).has_value());
}

TEST_F(GgmlFusionTest, RopeStoreAcceptsOnlyItsExactCurrentDestinationView) {
  constexpr std::int64_t kRows = 4;
  auto* cache_root = Typed(GGML_TYPE_F16, kKvWidth, kCells);
  auto* cache = ggml_view_2d(context(), cache_root, kKvWidth, kCells / 2, cache_root->nb[1],
                             cache_root->nb[1]);
  auto* k = Bound(ggml_add(context(), F32(kKvWidth, kRows), F32(kKvWidth)));
  auto* positions = Typed(GGML_TYPE_I32, kRows);
  auto* rope = Bound(ggml_rope_ext(context(), ggml_reshape_3d(context(), k, kHead, kKvHeads, kRows),
                                   positions, nullptr, static_cast<int>(kHead), GGML_ROPE_TYPE_NEOX,
                                   32768, 1000000.0F, 1.0F, 0.0F, 1.0F, 32.0F, 1.0F));
  auto* view = ggml_view_2d(context(), rope, kKvWidth, kRows, rope->nb[2], 0);
  auto* ids = Typed(GGML_TYPE_I64, kRows);
  auto* store = ggml_set_rows(context(), cache, view, ids);
  // All external operands are already available; this is the consecutive
  // physical fusion window, including the source-backed offset cache view.
  const std::array graph{rope, view, store};
  EXPECT_TRUE(RopeSetRowsFusionAt(graph, 0));
  EXPECT_TRUE(CheckRopeSetRows(rope, store));
  EXPECT_FALSE(FusionMemoryClear(graph, 0, 3, 2));  // Generic rule is unchanged.
  const auto original = *store;
  store->data = static_cast<std::byte*>(store->data) + 2;
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  *store = original;
  store->view_offs += 2;
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  *store = original;
  store->view_src = cache;
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  *store = original;
  store->nb[1] += 2;
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  *store = original;
  store->src[2] = cache_root;
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  *store = original;
  const auto old_root = cache_root->data;
  TensorArena::Bind(cache_root, reinterpret_cast<std::uintptr_t>(old_root) + 256);
  EXPECT_FALSE(RopeSetRowsFusionAt(graph, 0));
  TensorArena::Bind(cache_root, reinterpret_cast<std::uintptr_t>(old_root));
  // A legitimate cache alias is not permission to overlap a real operand.
  const auto old_positions = positions->data;
  TensorArena::Bind(positions, reinterpret_cast<std::uintptr_t>(store->data));
  Rejected(CheckRopeSetRows(rope, store));
  TensorArena::Bind(positions, reinterpret_cast<std::uintptr_t>(old_positions));
  EXPECT_TRUE(RopeSetRowsFusionAt(graph, 0));
  EXPECT_TRUE(CheckRopeSetRows(rope, store));
}

TEST_F(GgmlOpsValidateTest, TransformerPostPlanFusionsValidateAndRejectInvalidOperands) {
  namespace kg = llmp::kernels::ggml;
  // 1. llmp.layer_norm_affine: accepts valid F32 norm*w+b, rejects self-mul, NaN/neg eps.
  {
    auto* x = F32(64, 16);
    auto* w = F32(64);
    auto* b = F32(64);
    auto* norm = Bound(ggml_norm(context(), x, 1e-5f));
    auto* mul = Bound(ggml_mul(context(), norm, w));
    auto* add = Bound(ggml_add(context(), mul, b));
    EXPECT_TRUE(kg::CheckLayerNormAffine(norm, mul, add).has_value());
    // Self-operand (norm * norm) rejected.
    auto* self_mul = Bound(ggml_mul(context(), norm, norm));
    auto* self_add = Bound(ggml_add(context(), self_mul, b));
    Rejected(kg::CheckLayerNormAffine(norm, self_mul, self_add));
    // Negative eps rejected.
    auto* neg_norm = Bound(ggml_norm(context(), x, -1e-5f));
    auto* neg_mul = Bound(ggml_mul(context(), neg_norm, w));
    auto* neg_add = Bound(ggml_add(context(), neg_mul, b));
    Rejected(kg::CheckLayerNormAffine(neg_norm, neg_mul, neg_add));
  }

  // 2. llmp.add_bias_gelu_erf & llmp.add_vec4.
  {
    auto* x = F32(64, 32);
    auto* b = F32(64);
    auto* add = Bound(ggml_add(context(), x, b));
    auto* gelu = Bound(ggml_gelu_erf(context(), add));
    EXPECT_TRUE(kg::CheckAddBiasGeluErf(add, gelu).has_value());
    auto* gelu_tanh = Bound(ggml_gelu(context(), add));
    Rejected(kg::CheckAddBiasGeluErf(add, gelu_tanh));

    auto* a = F32(64, 32);
    auto* sum = Bound(ggml_add(context(), a, x));
    EXPECT_TRUE(kg::CheckAddVec4(sum).has_value());
    auto* small_a = F32(16, 4);
    auto* small_b = F32(16, 4);
    Rejected(kg::CheckAddVec4(Bound(ggml_add(context(), small_a, small_b))));
  }

  // 3. llmp.mul_mat_cublas_bias, llmp.bias_gelu_mul_mat_bias, llmp.mlp_gelu_f16.
  {
    auto* w1 = Typed(GGML_TYPE_F16, 64, 128);
    auto* x = F32(64, 32);
    auto* b1 = F32(128);
    auto* fc1 = Bound(ggml_mul_mat(context(), w1, x));
    auto* add1 = Bound(ggml_add(context(), fc1, b1));
    EXPECT_TRUE(kg::CheckMulMatCublasBias(fc1, add1).has_value());
    // GGML_PREC_F32 must be rejected.
    ggml_prec_set_acc(fc1, GGML_PREC_F32);
    Rejected(kg::CheckMulMatCublasBias(fc1, add1));
    ggml_prec_set_acc(fc1, GGML_PREC_UNDEFINED);

    auto* w2 = Typed(GGML_TYPE_F16, 128, 64);
    auto* b2 = F32(64);
    auto* gelu_erf = Bound(ggml_gelu_erf(context(), add1));
    auto* fc2_erf = Bound(ggml_mul_mat(context(), w2, gelu_erf));
    auto* add2_erf = Bound(ggml_add(context(), fc2_erf, b2));
    EXPECT_TRUE(kg::CheckBiasGeluMulMatBias(add1, gelu_erf, fc2_erf, add2_erf).has_value());
    // MlpGeluF16 must reject GELU_ERF (D-126 requires explicit kGeluTanhApprox ->
    // GGML_UNARY_OP_GELU).
    Rejected(kg::CheckMlpGeluF16(fc1, add1, gelu_erf, fc2_erf, add2_erf));

    auto* gelu_tanh = Bound(ggml_gelu(context(), add1));
    auto* fc2_tanh = Bound(ggml_mul_mat(context(), w2, gelu_tanh));
    auto* add2_tanh = Bound(ggml_add(context(), fc2_tanh, b2));
    EXPECT_TRUE(kg::CheckMlpGeluF16(fc1, add1, gelu_tanh, fc2_tanh, add2_tanh).has_value());
    // Overlap between fc1 and add2 rejected.
    const auto old_add2 = add2_tanh->data;
    TensorArena::Bind(add2_tanh, reinterpret_cast<std::uintptr_t>(fc1->data));
    Rejected(kg::CheckMlpGeluF16(fc1, add1, gelu_tanh, fc2_tanh, add2_tanh));
    TensorArena::Bind(add2_tanh, reinterpret_cast<std::uintptr_t>(old_add2));
  }

  // 4. llmp.copy3d_f16 & llmp.transpose_add_transpose.
  {
    auto* src = Typed(GGML_TYPE_F32, 64, 4, 32);
    auto* perm = ggml_permute(context(), src, 0, 2, 1, 3);
    auto* cont = Bound(ggml_cont(context(), perm));
    auto* dst = Typed(GGML_TYPE_F16, 64, 32, 4);
    auto* cpy = ggml_cpy(context(), cont, dst);
    EXPECT_TRUE(kg::CheckCopy3dF16(cont, cpy).has_value());
    // Overlap with source rejected.
    auto* bad_dst = ggml_new_tensor_3d(context(), GGML_TYPE_F16, 64, 32, 4);
    TensorArena::Bind(bad_dst, reinterpret_cast<std::uintptr_t>(src->data));
    Rejected(kg::CheckCopy3dF16(cont, ggml_cpy(context(), cont, bad_dst)));
  }
  {
    auto* base = Bound(ggml_new_tensor_4d(context(), GGML_TYPE_F32, 64, 32, 1, 1));
    auto* perm1 = ggml_permute(context(), base, 2, 0, 1, 3);  // [32, 1, 64, 1]
    auto* t1 = Bound(ggml_cont(context(), perm1));
    auto* res = Bound(ggml_new_tensor_4d(context(), GGML_TYPE_F32, 32, 1, 64, 1));
    auto* add = Bound(ggml_add(context(), res, t1));
    auto* perm2 = ggml_permute(context(), add, 1, 2, 0, 3);  // [64, 32, 1, 1]
    auto* t2 = Bound(ggml_cont(context(), perm2));
    EXPECT_TRUE(kg::CheckTransposeAddTranspose(t1, add, t2).has_value());
    // Self-add (t1 + t1) rejected.
    auto* self_add = Bound(ggml_add(context(), t1, t1));
    auto* self_t2 = Bound(ggml_cont(context(), ggml_permute(context(), self_add, 1, 2, 0, 3)));
    Rejected(kg::CheckTransposeAddTranspose(t1, self_add, self_t2));
  }
}

TEST_F(GgmlValidateTest, MulMatTransposedWValidatesAndRejectsInvalidLayouts) {
  namespace kg = llmp::kernels::ggml;
  auto local_arena = TensorArena::Create(256).value();
  ggml_context* ctx = local_arena.context();

  auto make_valid = [&](ggml_type w_type, ggml_type x_type, std::int64_t kv_rank,
                        std::int64_t qk_nope, std::int64_t w_heads, std::int64_t x_heads,
                        std::int64_t rows, bool strided_kvb) {
    const std::size_t w_elem = ggml_type_size(w_type);
    const std::int64_t raw_cols = strided_kvb ? kv_rank + 128 : kv_rank;
    auto* kvb_raw = Bound(
        ggml_new_tensor_2d(ctx, w_type, raw_cols, qk_nope * std::max<std::int64_t>(w_heads, 1)));
    const std::size_t row_bytes = static_cast<std::size_t>(raw_cols) * w_elem;
    const std::size_t head_bytes = static_cast<std::size_t>(qk_nope) * row_bytes;
    auto* merged_kb_t = ggml_view_4d(ctx, kvb_raw, kv_rank, qk_nope, w_heads, 1, row_bytes,
                                     head_bytes, head_bytes * static_cast<std::size_t>(w_heads), 0);
    auto* perm_w = ggml_permute(ctx, merged_kb_t, 1, 0, 2, 3);  // [qk_nope, kv_rank, w_heads, 1]
    auto* cont = Bound(ggml_cont(ctx, perm_w));
    auto* q_nope = Bound(ggml_new_tensor_3d(ctx, x_type, qk_nope, x_heads, rows));
    auto* x = ggml_permute(ctx, q_nope, 0, 2, 1, 3);  // [qk_nope, rows, x_heads, 1]
    auto* mul = Bound(ggml_mul_mat(ctx, cont, x));
    return std::tuple{kvb_raw, merged_kb_t, cont, q_nope, x, mul};
  };

  for (const auto [w_type, x_type] : std::array<std::pair<ggml_type, ggml_type>, 4>{
           std::pair{GGML_TYPE_F16, GGML_TYPE_F32},
           std::pair{GGML_TYPE_F16, GGML_TYPE_F16},
           std::pair{GGML_TYPE_BF16, GGML_TYPE_F32},
           std::pair{GGML_TYPE_F32, GGML_TYPE_F32},
       }) {
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}}) {
      auto [kvb_raw, w, cont, q_nope, x, mul] =
          make_valid(w_type, x_type, 512, 64, 64, 64, rows, true);
      EXPECT_TRUE(kg::MulMatTransposedWPairs(cont, mul));
      EXPECT_TRUE(kg::CheckMulMatTransposedW(cont, mul).has_value());
    }
  }

  // Broadcasted weight batch (w->ne[2] == 1) is accepted.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 1, 8, 4, true);
    EXPECT_TRUE(kg::MulMatTransposedWPairs(cont, mul));
    EXPECT_TRUE(kg::CheckMulMatTransposedW(cont, mul).has_value());
  }

  // Wrong permutation ({0, 2, 1, 3}) must be rejected.
  {
    auto* w = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 8, 64, 1));
    auto* perm_wrong = ggml_permute(ctx, w, 0, 2, 1, 3);
    auto* cont = Bound(ggml_cont(ctx, perm_wrong));
    auto* x = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4, 8, 1));
    auto* mul = Bound(ggml_mul_mat(ctx, cont, x));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Non-contiguous inner dim on x (x->nb[0] != x_elem) must be rejected.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 8, 8, 4, false);
    x->nb[0] = ggml_type_size(x->type) * 2;
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // GQA batch mismatch (w->ne[2] == 2, x->ne[2] == 8) must be rejected.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 2, 8, 4, false);
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Outer batch ne[3] > 1 must be rejected.
  {
    auto* w = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 64, 32, 4, 2));
    auto* cont = Bound(ggml_cont(ctx, ggml_permute(ctx, w, 1, 0, 2, 3)));
    auto* x = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 4, 4, 2));
    auto* mul = Bound(ggml_mul_mat(ctx, cont, x));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Swapped MatMul operand order (cont as src[1]) must be rejected.
  {
    auto* w = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 64, 8, 1));
    auto* cont = Bound(ggml_cont(ctx, ggml_permute(ctx, w, 1, 0, 2, 3)));
    auto* x = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 8, 1));
    auto* mul = Bound(ggml_mul_mat(ctx, x, cont));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Self-alias: x rooted in the elided cont buffer must be rejected.
  {
    auto* w = Bound(ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 32, 32, 4, 1));
    auto* cont = Bound(ggml_cont(ctx, ggml_permute(ctx, w, 1, 0, 2, 3)));
    auto* mul_direct = Bound(ggml_mul_mat(ctx, cont, cont));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul_direct));
    Rejected(kg::CheckMulMatTransposedW(cont, mul_direct));

    auto* x_view = ggml_permute(ctx, cont, 0, 1, 2, 3);
    auto* mul_view = Bound(ggml_mul_mat(ctx, cont, x_view));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul_view));
    Rejected(kg::CheckMulMatTransposedW(cont, mul_view));
  }

  // GGML_PREC_F32 on non-F32 weights must be rejected rather than silently downcasting x.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 8, 8, 4, true);
    ASSERT_TRUE(ggml_prec_set_acc(mul, GGML_PREC_F32));
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Tf32Product on F32 weights must be rejected.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F32, GGML_TYPE_F32, 64, 32, 8, 8, 4, true);
    mul->op_params[kg::kTf32OpParam] = 1;
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Non-packed mul (even when ne[1] == 1 or ne[0] == 1) must be rejected.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 8, 8, 1, true);
    mul->nb[1] += sizeof(float);
    EXPECT_FALSE(kg::MulMatTransposedWPairs(cont, mul));
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }

  // Output aliasing w must be rejected.
  {
    auto [kvb_raw, w, cont, q_nope, x, mul] =
        make_valid(GGML_TYPE_F16, GGML_TYPE_F32, 64, 32, 8, 8, 4, false);
    mul->data = kvb_raw->data;
    Rejected(kg::CheckMulMatTransposedW(cont, mul));
  }
}

TEST_F(GgmlValidateTest, StridedRmsNormAndStridedSigmoidMulValidation) {
  namespace kg = llmp::kernels::ggml;
  // Interleaved [q(256), gate(256)] per head across 24 heads, 4 rows.
  constexpr std::int64_t kDim = 256;
  constexpr std::int64_t kNumHeads = 24;
  constexpr std::int64_t kRows = 4;
  ggml_tensor* q_full = F32(kDim * 2 * kNumHeads, kRows);
  ggml_tensor* q_view = ggml_view_3d(context(), q_full, kDim, kNumHeads, kRows, kDim * 2 * 4,
                                     kDim * 2 * kNumHeads * 4, 0);
  ggml_tensor* q_norm = Bound(ggml_rms_norm(context(), q_view, 1e-6f));
  ggml_tensor* w = F32(kDim);
  EXPECT_TRUE(CheckRmsNorm(q_norm).has_value());
  EXPECT_TRUE(CheckRmsNormMul(q_norm, Bound(ggml_mul(context(), q_norm, w))).has_value());
  // In-place RmsNorm on a strided view must be rejected.
  ggml_tensor* in_place_strided = ggml_rms_norm(context(), q_view, 1e-6f);
  TensorArena::Bind(in_place_strided, reinterpret_cast<std::uintptr_t>(q_view->data));
  Rejected(CheckRmsNorm(in_place_strided));

  // Strided 2D-collapsible gate into SigmoidMul.
  ggml_tensor* gate_view = ggml_view_3d(context(), q_full, kDim, kNumHeads, kRows, kDim * 2 * 4,
                                        kDim * 2 * kNumHeads * 4, kDim * 4);
  const auto collapsed = kg::CollapseStrided2dF32(gate_view);
  ASSERT_TRUE(collapsed.has_value());
  EXPECT_EQ(collapsed->row_elems, kDim);
  EXPECT_EQ(collapsed->rows, kNumHeads * kRows);
  EXPECT_EQ(collapsed->pitch, static_cast<std::size_t>(kDim * 2 * 4));
  ggml_tensor* sig = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_F32, kDim * kNumHeads, kRows));
  sig->op = GGML_OP_UNARY;
  sig->op_params[0] = static_cast<std::int32_t>(GGML_UNARY_OP_SIGMOID);
  sig->src[0] = gate_view;
  ggml_tensor* att = F32(kDim * kNumHeads, kRows);
  ggml_tensor* mul = Bound(ggml_mul(context(), att, sig));
  EXPECT_TRUE(kg::SigmoidMulPairs(sig, mul));
  EXPECT_TRUE(kg::CheckSigmoidMul(sig, mul).has_value());
  // Overlapping output with q_full must be rejected.
  const auto old_mul = mul->data;
  TensorArena::Bind(mul, reinterpret_cast<std::uintptr_t>(q_full->data));
  Rejected(kg::CheckSigmoidMul(sig, mul));
  TensorArena::Bind(mul, reinterpret_cast<std::uintptr_t>(old_mul));
}

TEST_F(GgmlValidateTest, CheckGluMulMatQAllowsElidedGluAndProductIntermediates) {
  namespace kg = llmp::kernels::ggml;
  // Gemma 3 270M FFN down-projection shape: ff = 2048, hidden = 640, Q4_0, prefill cols = 64.
  constexpr std::int64_t kFf = 2048;
  constexpr std::int64_t kHidden = 640;
  constexpr std::int64_t kCols = 64;
  ggml_tensor* w = Bound(ggml_new_tensor_2d(context(), GGML_TYPE_Q4_0, kFf, kHidden));
  kg::MarkRowPaddingReadable(w);
  ggml_tensor* gate = F32(kFf, kCols);
  ggml_tensor* up = F32(kFf, kCols);
  ggml_tensor* residual = F32(kHidden, kCols);

  // Without residual add: lowering aliases elided `glu` onto `prod->data`.
  {
    ggml_tensor* glu = ggml_geglu_split(context(), gate, up);
    ggml_tensor* prod = Bound(ggml_mul_mat(context(), w, glu));
    glu->data = prod->data;
    EXPECT_TRUE(kg::CheckGluMulMatQ(glu, prod).has_value());

    // Output overlapping actual inputs (`gate`, `up`, `w`) must still be rejected.
    const auto old_prod = prod->data;
    TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(gate->data));
    glu->data = prod->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod));
    TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(up->data));
    glu->data = prod->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod));
    TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(w->data));
    glu->data = prod->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod));
    TensorArena::Bind(prod, reinterpret_cast<std::uintptr_t>(old_prod));
  }

  // With residual add: lowering aliases elided `glu` and `prod` onto `add->data`.
  {
    ggml_tensor* glu = ggml_geglu_split(context(), gate, up);
    ggml_tensor* prod = ggml_mul_mat(context(), w, glu);
    ggml_tensor* add = Bound(ggml_add(context(), prod, residual));
    glu->data = add->data;
    prod->data = add->data;
    EXPECT_TRUE(kg::CheckGluMulMatQ(glu, prod, add).has_value());

    // Exact in-place residual add (`add->data == residual->data`) is allowed.
    const auto old_add = add->data;
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(residual->data));
    glu->data = add->data;
    prod->data = add->data;
    EXPECT_TRUE(kg::CheckGluMulMatQ(glu, prod, add).has_value());

    // Shifted overlap with residual must be rejected.
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(residual->data) + sizeof(float));
    glu->data = add->data;
    prod->data = add->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod, add));

    // Destination overlapping `gate`, `up`, or `w` must still be rejected.
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(gate->data));
    glu->data = add->data;
    prod->data = add->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod, add));
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(up->data));
    glu->data = add->data;
    prod->data = add->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod, add));
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(w->data));
    glu->data = add->data;
    prod->data = add->data;
    Rejected(kg::CheckGluMulMatQ(glu, prod, add));
    TensorArena::Bind(add, reinterpret_cast<std::uintptr_t>(old_add));
  }
}

}  // namespace
