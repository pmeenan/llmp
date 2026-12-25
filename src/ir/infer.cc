// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0

#include "ir/infer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <utility>

#include "base/check.h"
#include "format/encoding.h"
#include "format/layout.h"
#include "format/tensor_format.h"
#include "ir/builder.h"
#include "ir/decompose.h"
#include "ir/graph.h"
#include "ir/op.h"
#include "ir/op_traits.h"
#include "ir/verify.h"

namespace llmp::ir {

bool ResultEncoding(format::Encoding encoding) {
  return encoding == format::Encoding::kF32 || encoding == format::Encoding::kF16 ||
         encoding == format::Encoding::kBF16;
}

namespace {

using format::Encoding;
using format::Shape;
using Out = std::expected<Inferred, VerifyError>;

std::unexpected<VerifyError> Err(GraphError error, std::string detail) {
  return std::unexpected(VerifyError{.error = error, .node = 0, .detail = std::move(detail)});
}

std::string Text(const Shape& s) {
  return std::format("[{}, {}, {}, {}]", s.ne[0], s.ne[1], s.ne[2], s.ne[3]);
}

Shape S(std::uint64_t a, std::uint64_t b = 1, std::uint64_t c = 1, std::uint64_t d = 1) {
  return ShapeOf({a, b, c, d});
}

bool Integer(Encoding e) {
  switch (e) {
    case Encoding::kI8:
    case Encoding::kI16:
    case Encoding::kI32:
    case Encoding::kI64:
    case Encoding::kU8:
    case Encoding::kU16:
    case Encoding::kU32:
    case Encoding::kU64:
    case Encoding::kBool:
      return true;
    default:
      return false;
  }
}

// Whether a dense format of this encoding is one a result may be cast to.
bool DenseEncoding(Encoding e) {
  const format::EncodingInfo& info = format::Info(e);
  return !info.quantized && info.block_elements == 1 && e != Encoding::kE8M0;
}

TensorDesc Fresh(const Shape& shape, Encoding encoding) {
  TensorDesc t;
  t.role = Role::kActivation;
  t.format = Dense(encoding, shape);
  t.nb = NaturalStrides(t.format);
  return t;
}

// The float encoding a computed result of `a` takes: a's when it is a
// result encoding, else F32.
Encoding FloatOf(const TensorDesc& a) {
  return ResultEncoding(a.format.encoding) ? a.format.encoding : Encoding::kF32;
}

class Ctx {
 public:
  Ctx(OpKey key, std::span<const std::byte, kMaxParamBytes> params,
      std::span<const TensorId> sources, std::span<const TensorDesc> tensors,
      std::span<const TensorDesc> requested)
      : key_(key), params_(params), sources_(sources), tensors_(tensors), requested_(requested) {}

  std::size_t count() const { return sources_.size(); }
  // Source i, or null when absent.
  const TensorDesc* src(std::size_t i) const {
    if (i >= sources_.size() || !sources_[i].valid()) {
      return nullptr;
    }
    return &tensors_[sources_[i].v];
  }
  TensorId id(std::size_t i) const { return sources_[i]; }
  TensorId root(std::size_t i) const {
    const TensorDesc& t = tensors_[sources_[i].v];
    return t.view_of.valid() ? t.view_of : sources_[i];
  }
  const TensorDesc& root_desc(std::size_t i) const { return tensors_[root(i).v]; }
  const TensorDesc* req(std::size_t i) const {
    return i < requested_.size() ? &requested_[i] : nullptr;
  }
  template <typename P>
  P params() const {
    P p{};
    std::memcpy(&p, params_.data(), sizeof(P));
    return p;
  }
  std::uint8_t byte(std::size_t i) const { return static_cast<std::uint8_t>(params_[i]); }
  std::span<const std::byte, kMaxParamBytes> raw() const { return params_; }
  OpKey key() const { return key_; }
  std::span<const TensorId> sources() const { return sources_; }
  std::span<const TensorDesc> tensors() const { return tensors_; }

 private:
  OpKey key_;
  std::span<const std::byte, kMaxParamBytes> params_;
  std::span<const TensorId> sources_;
  std::span<const TensorDesc> tensors_;
  std::span<const TensorDesc> requested_;
};

// Sources: `required` positions must be present, the rest up to `total`
// may be absent, none past `total`.
std::expected<void, VerifyError> Arity(const Ctx& c, std::size_t required, std::size_t total) {
  if (c.count() < required || c.count() > total) {
    return Err(GraphError::kArity, std::format("{} takes {} to {} sources, not {}",
                                               OpKeyName(c.key()), required, total, c.count()));
  }
  for (std::size_t i = 0; i < required; ++i) {
    if (c.src(i) == nullptr) {
      return Err(GraphError::kArity,
                 std::format("{}'s source {} is required", OpKeyName(c.key()), i));
    }
  }
  return {};
}

// The bytes a parameter struct of `size` leaves zero, and reserved bytes.
std::expected<void, VerifyError> Tail(const Ctx& c, std::size_t size) {
  for (std::size_t i = size; i < kMaxParamBytes; ++i) {
    if (c.byte(i) != 0) {
      return Err(GraphError::kParams, std::format("{}'s parameter byte {} is set past its {} bytes",
                                                  OpKeyName(c.key()), i, size));
    }
  }
  return {};
}

std::expected<void, VerifyError> Zero(const Ctx& c, std::size_t offset, std::size_t count) {
  for (std::size_t i = offset; i < offset + count; ++i) {
    if (c.byte(i) != 0) {
      return Err(GraphError::kParams,
                 std::format("{}'s reserved parameter byte {} is set", OpKeyName(c.key()), i));
    }
  }
  return {};
}

std::expected<void, VerifyError> Bool(const Ctx& c, std::size_t offset) {
  if (c.byte(offset) > 1) {
    return Err(GraphError::kParams,
               std::format("{}'s flag at byte {} is not 0 or 1", OpKeyName(c.key()), offset));
  }
  return {};
}

std::unexpected<VerifyError> Fail(GraphError e, const Ctx& c, const std::string& what) {
  return Err(e, std::format("{}: {}", OpKeyName(c.key()), what));
}

#define LLMP_TRY(expr)                         \
  if (auto llmp_try_ = (expr); !llmp_try_) {   \
    return std::unexpected(llmp_try_.error()); \
  }

std::expected<void, VerifyError> Readable(const Ctx& c, std::size_t i) {
  const TensorDesc* t = c.src(i);
  if (t == nullptr) return {};
  if (const auto valid = format::Validate(t->format); !valid) {
    return Fail(GraphError::kFormat, c,
                std::format("source {} has an invalid format ({} {} [{}, {}, {}, {}]: {})", i,
                            format::Info(t->format.encoding).name,
                            format::Info(t->format.layout).name, t->ne(0), t->ne(1), t->ne(2),
                            t->ne(3), format::FormatErrorName(valid.error())));
  }
  return {};
}

std::expected<void, VerifyError> FloatSrc(const Ctx& c, std::size_t i) {
  LLMP_TRY(Readable(c, i));
  const TensorDesc* t = c.src(i);
  if (t != nullptr && Integer(t->format.encoding)) {
    return Fail(GraphError::kFormat, c, std::format("source {} is an integer, not values", i));
  }
  return {};
}

std::expected<void, VerifyError> IndexSrc(const Ctx& c, std::size_t i, bool i64 = false) {
  const TensorDesc* t = c.src(i);
  if (t == nullptr) {
    return {};
  }
  const Encoding e = t->format.encoding;
  if (t->format.layout != format::Layout::kDense ||
      (e != Encoding::kI32 && (!i64 || e != Encoding::kI64))) {
    return Fail(GraphError::kFormat, c,
                std::format("source {} must be I32{}", i, i64 ? " or I64" : ""));
  }
  return {};
}

std::expected<void, VerifyError> Want(bool ok, const Ctx& c, const std::string& what) {
  if (!ok) {
    return Fail(GraphError::kShape, c, what);
  }
  return {};
}

bool Broadcasts(const Shape& a, const Shape& b) {
  for (std::size_t d = 0; d < format::kMaxDims; ++d) {
    if (b.ne.at(d) == 0 || a.ne.at(d) % b.ne.at(d) != 0) {
      return false;
    }
  }
  return true;
}

Inferred One(const TensorDesc& t, bool float_result) {
  Inferred r;
  r.out[0] = t;
  r.nout = 1;
  r.float_result[0] = float_result;
  return r;
}

Inferred FloatResult(const Shape& shape, Encoding encoding) {
  return One(Fresh(shape, encoding), true);
}

// A view of source i's root with `format`, strides and a root-relative
// offset, inheriting its role and segment.
TensorDesc ViewOf(const Ctx& c, std::size_t i, const format::TensorFormat& f,
                  const std::array<std::uint64_t, format::kMaxDims>& nb, std::uint64_t offset) {
  const TensorDesc& s = *c.src(i);
  TensorDesc t;
  t.role = s.role == Role::kOutput ? Role::kActivation : s.role;
  t.format = f;
  t.nb = nb;
  t.view_of = c.root(i);
  t.view_offset = offset;
  t.segment = s.segment;
  return t;
}

// Whether a view of `root`'s bytes stays inside them.
std::expected<void, VerifyError> InRoot(const Ctx& c, const TensorDesc& view,
                                        const TensorDesc& root) {
  const std::uint64_t unit = UnitBytes(root.format);
  const std::uint64_t per = UnitElements(root.format);
  if (unit == 0 || per == 0) {
    return Fail(GraphError::kFormat, c, "a format stored in parts has no views");
  }
  if (view.format.encoding != root.format.encoding || view.format.layout != root.format.layout ||
      view.format.params != root.format.params) {
    return Fail(GraphError::kFormat, c, "a view's encoding and layout are its root's");
  }
  if ((view.ne(0) != per && view.nb[0] != unit) || view.ne(0) % per != 0) {
    return Fail(GraphError::kShape, c,
                std::format("a view steps by one unit ({} bytes) over whole units", unit));
  }
  // It starts at a unit and steps by whole units along every axis it has
  // more than one of (a singleton axis's stride is never taken): a kernel
  // reads whole aligned elements or blocks, never a unit's middle.
  bool aligned = view.view_offset % unit == 0;
  for (std::size_t d = 1; d < format::kMaxDims; ++d) {
    aligned = aligned && (view.ne(d) <= 1 || view.nb.at(d) % unit == 0);
  }
  if (!aligned) {
    return Fail(
        GraphError::kShape, c,
        std::format("a view at offset {} with strides [{}, {}, {}, {}] is not at whole "
                    "units ({} bytes)",
                    view.view_offset, view.nb[0], view.nb[1], view.nb[2], view.nb[3], unit));
  }
  const auto parts = format::PartsOf(root.format);
  if (!parts) {
    return Fail(GraphError::kFormat, c, "the root's format has no size");
  }
  const std::uint64_t bytes = (*parts)[0].bytes;
  // The last byte it covers: its last unit's.
  std::uint64_t last = view.view_offset;
  bool overflow = false;
  for (std::size_t d = 0; d < format::kMaxDims; ++d) {
    std::uint64_t n = view.format.shape.ne.at(d);
    if (d == 0) {
      n /= per;
    }
    std::uint64_t step = 0;
    overflow |= __builtin_mul_overflow(n - 1, view.nb.at(d), &step);
    overflow |= __builtin_add_overflow(last, step, &last);
  }
  overflow |= __builtin_add_overflow(last, unit, &last);
  if (overflow || last > bytes) {
    return Err(GraphError::kBounds,
               std::format("{}: a view {} at offset {} with strides [{}, {}, {}, {}] ends past its "
                           "root's {} bytes",
                           OpKeyName(c.key()), Text(view.format.shape), view.view_offset,
                           view.nb[0], view.nb[1], view.nb[2], view.nb[3], bytes));
  }
  return {};
}

// A store's target: state, a result of this step or an input (bound each
// step from the caller's buffer; production stores target state or a
// result, and tests store into inputs to probe write hazards), never a
// weight or a plan constant (bound once, shared, read-only).
std::expected<void, VerifyError> Writable(const Ctx& c, std::size_t i) {
  const Role role = c.root_desc(i).role;
  if (role == Role::kWeight || role == Role::kConstant) {
    return Fail(GraphError::kBinding, c,
                std::format("source {} is a {}'s bytes, which nothing writes", i, RoleName(role)));
  }
  return {};
}

// ---------------------------------------------------------------- per op

bool Finite(float v) { return std::isfinite(v); }

// A product's accumulation and hint (op.h): known values, reserved bytes
// zero, and a Hadamard matrix square.
std::expected<void, VerifyError> CheckProduct(const Ctx& c, const TensorDesc& a) {
  const auto p = c.params<ProductParams>();
  LLMP_TRY(Zero(c, 2, 2));
  LLMP_TRY(Zero(c, 5, 3));
  if (static_cast<std::uint8_t>(p.arithmetic) >
      static_cast<std::uint8_t>(ProductArithmetic::kMxfp8F32))
    return Fail(GraphError::kParams, c, "an unknown product arithmetic recipe");
  if (static_cast<std::uint8_t>(p.accumulate) > static_cast<std::uint8_t>(Accumulate::kF32) ||
      static_cast<std::uint8_t>(p.hint) > static_cast<std::uint8_t>(ProductHint::kHadamard)) {
    return Fail(GraphError::kParams, c, "an unknown accumulation or hint");
  }
  if (p.hint == ProductHint::kHadamard &&
      (c.key().op != Op::kMatMul || a.ne(0) != a.ne(1) || a.ne(2) != 1 || a.ne(3) != 1)) {
    return Fail(GraphError::kParams, c, "a Hadamard hint is a plain product's square a");
  }
  return {};
}

std::expected<void, VerifyError> NormEps(const Ctx& c, float eps) {
  if (!Finite(eps) || eps < 0.0f) {
    return Fail(GraphError::kParams, c, "eps must be finite and not negative");
  }
  return {};
}

std::expected<void, VerifyError> CheckRope(const Ctx& c, const RopeParams& p, std::size_t at) {
  LLMP_TRY(Bool(c, at + 1));
  LLMP_TRY(Bool(c, at + 2));
  LLMP_TRY(Bool(c, at + 3));
  if (static_cast<std::uint8_t>(p.mode) > static_cast<std::uint8_t>(RopeMode::kVideoMulti)) {
    return Fail(GraphError::kParams, c, "an unknown rotation mode");
  }
  if (p.dims == 0 || p.dims % 2 != 0) {
    return Fail(GraphError::kParams, c, "rotated dimensions must be even and not zero");
  }
  if (p.table && p.mode != RopeMode::kNormal && p.mode != RopeMode::kNeox) {
    return Fail(GraphError::kParams, c, "a table rotation pairs as kNormal or kNeox");
  }
  if (p.mode == RopeMode::kVision && p.offset != 0) {
    return Fail(GraphError::kParams, c, "the vision rotation has no offset");
  }
  if (p.offset % 2 != 0) {
    return Fail(GraphError::kParams, c, "the first rotated value is even");
  }
  if (p.mode == RopeMode::kVision && std::uint64_t{p.sections[0]} + p.sections[1] == 0) {
    return Fail(GraphError::kParams, c, "the vision rotation's two sections are its first two");
  }
  const bool multi = p.mode == RopeMode::kMulti || p.mode == RopeMode::kInterleavedMulti ||
                     p.mode == RopeMode::kVideoMulti || p.mode == RopeMode::kVision;
  std::uint64_t sections = 0;
  for (const std::uint32_t s : p.sections) {
    sections += s;
  }
  if (multi != (sections != 0)) {
    return Fail(GraphError::kParams, c,
                "sections are the multi-section modes', and they need some");
  }
  if (!Finite(p.base) || p.base <= 0.0f || !Finite(p.scale) || p.scale <= 0.0f ||
      !Finite(p.ext_factor) || !Finite(p.attn_factor) || !Finite(p.beta_fast) ||
      !Finite(p.beta_slow)) {
    return Fail(GraphError::kParams, c, "a rotation parameter is out of range");
  }
  if (p.ext_factor != 0.0f && p.original_context == 0) {
    return Fail(GraphError::kParams, c, "YaRN needs the original context");
  }
  if (p.llama3 && (p.table || multi || p.original_context == 0 || p.scale >= 1.0F ||
                   p.ext_factor > 0.0F || p.beta_slow <= 0.0F || p.beta_fast < p.beta_slow)) {
    // Equal factors (Llama 4: both 1) are HF's step with no smoothing band:
    // every implementation smooths only when high > low.
    return Fail(GraphError::kParams, c,
                "Llama 3 RoPE needs one-dimensional positions, an original context, scale < 1, "
                "and high frequency factor >= low frequency factor > 0");
  }
  if (!p.llama3 && p.ext_factor < 0.0F) {
    return Fail(GraphError::kParams, c, "a negative YaRN extension needs Llama 3 RoPE");
  }
  if (p.reserved != std::array<std::uint8_t, 3>{}) {
    return Fail(GraphError::kParams, c, "a rotation's reserved bytes are not zero");
  }
  if (p.yarn_unrounded && (!(p.ext_factor > 0.0F) || p.llama3 || p.table ||
                           (p.mode != RopeMode::kNormal && p.mode != RopeMode::kNeox))) {
    return Fail(GraphError::kParams, c,
                "an unrounded YaRN correction range needs YaRN (ext_factor > 0) on a "
                "one-dimensional NORMAL or NEOX rotation over positions");
  }
  if (p.rotated_dims != UINT32_MAX && (p.rotated_dims > p.dims || p.rotated_dims % 2 != 0 ||
                                       p.table || multi || p.llama3 || p.ext_factor != 0.0F)) {
    return Fail(GraphError::kParams, c,
                "proportional RoPE needs even active dimensions within its one-dimensional "
                "pairing span and no table, Llama 3 scaling or YaRN");
  }
  return {};
}

// kRope's shape rules over (x, pos, freq).
Out RopeOf(const Ctx& c, const RopeParams& p, std::size_t x_at, std::size_t pos_at,
           std::size_t freq_at) {
  LLMP_TRY(FloatSrc(c, x_at));
  const TensorDesc& x = *c.src(x_at);
  const TensorDesc& pos = *c.src(pos_at);
  const std::uint64_t d = x.ne(0);
  const std::uint64_t t = x.ne(2);
  const std::uint64_t span = p.mode == RopeMode::kVision ? 2ULL * p.dims : p.dims;
  LLMP_TRY(Want(std::uint64_t{p.offset} + span <= d, c,
                std::format("rotates {} values from {} of a {}-value head", span, p.offset, d)));
  if (p.table) {
    LLMP_TRY(FloatSrc(c, pos_at));
    LLMP_TRY(Want(
        pos.shape().ne == S(2, p.dims / 2, t).ne, c,
        std::format("a rotation table is [2, {}, {}], not {}", p.dims / 2, t, Text(pos.shape()))));
  } else {
    LLMP_TRY(IndexSrc(c, pos_at));
    const bool four = p.mode == RopeMode::kMulti || p.mode == RopeMode::kInterleavedMulti ||
                      p.mode == RopeMode::kVideoMulti || p.mode == RopeMode::kVision;
    LLMP_TRY(Want(pos.shape().ne == S(four ? 4 * t : t).ne, c,
                  std::format("positions are [{}], not {}", four ? 4 * t : t, Text(pos.shape()))));
  }
  if (const TensorDesc* f = c.src(freq_at); f != nullptr) {
    LLMP_TRY(FloatSrc(c, freq_at));
    // One per pair: the vision rotation has dims pairs, the others dims / 2.
    const std::uint64_t pairs = p.mode == RopeMode::kVision ? p.dims : p.dims / 2;
    LLMP_TRY(Want(f->ne(0) >= pairs && Elements(f->shape()) == f->ne(0), c,
                  std::format("frequency factors are a vector of at least {}", pairs)));
  }
  return FloatResult(x.shape(), FloatOf(x));
}

Out Leaf(const Ctx& c) {
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a leaf needs its description");
  }
  // Only a plan constant's parameters hold anything (its content's digest)
  // and a step input's (its InputParams).
  const bool constant = c.key().op == Op::kInput && r->role == Role::kConstant;
  const bool input = c.key().op == Op::kInput && r->role == Role::kInput;
  LLMP_TRY(Tail(c, constant ? kConstantDigestBytes : input ? sizeof(InputParams) : 0));
  if (input) {
    const auto p = c.params<InputParams>();
    if (static_cast<std::uint8_t>(p.fact) > static_cast<std::uint8_t>(kLastInputFact) ||
        (p.fact == InputFact::kNone) != (p.sections == 0) || p.reserved != decltype(p.reserved){}) {
      return Fail(GraphError::kParams, c, "an input's fact is not one the op set has");
    }
  }
  if (!format::Validate(r->format)) {
    return Fail(GraphError::kFormat, c, "a leaf's format is not valid");
  }
  TensorDesc t = *r;
  t.view_of = {};
  t.view_offset = 0;
  t.nb = NaturalStrides(t.format);
  return One(t, false);
}

Out InferBitCast(const Ctx& c) {
  const auto& a = *c.src(0);
  auto f = a.format;
  using format::Encoding;
  LLMP_TRY(Want(f.encoding == Encoding::kF32 || f.encoding == Encoding::kI32, c,
                "bit cast requires F32 or I32"));
  f.encoding = f.encoding == Encoding::kF32 ? Encoding::kI32 : Encoding::kF32;
  return One(ViewOf(c, 0, f, a.nb, a.view_offset), false);
}

Out InferView(const Ctx& c) {
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a view needs its description");
  }
  format::TensorFormat f = c.src(0)->format;
  f.shape = r->format.shape;
  f.stacked = 1;
  if (!format::Validate(f)) {
    return Fail(GraphError::kShape, c, "the view's shape is not valid for its format");
  }
  TensorDesc t = ViewOf(c, 0, f, r->nb, r->view_offset);
  LLMP_TRY(InRoot(c, t, c.root_desc(0)));
  return One(t, false);
}

Out InferReshape(const Ctx& c) {
  const TensorDesc& a = *c.src(0);
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a reshape needs its shape");
  }
  const bool row_regroup = UnitBytes(a.format) == 0 && !a.is_view() && a.view_offset == 0 &&
                           r->ne(0) == a.ne(0) &&
                           (RowAddressable(a.format) || Fp8BlockRegroupable(a.format, r->shape()));
  LLMP_TRY(Want(IsContiguous(a) || row_regroup, c, "reshapes a contiguous tensor"));
  LLMP_TRY(Want(Elements(r->shape()) == Elements(a.shape()), c,
                std::format("{} has another count than {}", Text(r->shape()), Text(a.shape()))));
  format::TensorFormat f = a.format;
  f.shape = r->format.shape;
  f.stacked = 1;
  if (!format::Validate(f)) {
    return Fail(GraphError::kShape, c, "the shape is not valid for its format");
  }
  return One(ViewOf(c, 0, f, NaturalStrides(f), a.view_offset), false);
}

Out InferPermute(const Ctx& c) {
  const auto p = c.params<PermuteParams>();
  std::array<bool, 4> seen{};
  for (const std::uint8_t ax : p.axes) {
    if (ax >= 4 || seen.at(ax)) {
      return Fail(GraphError::kParams, c, "axes are not a permutation of 0 to 3");
    }
    seen.at(ax) = true;
  }
  const TensorDesc& a = *c.src(0);
  if (a.format.layout != format::Layout::kDense && p.axes[0] != 0) {
    return Fail(GraphError::kFormat, c, "a block layout's rows stay rows");
  }
  if (UnitBytes(a.format) == 0) {
    return Fail(GraphError::kFormat, c, "a format stored in parts has no views");
  }
  format::TensorFormat f = a.format;
  std::array<std::uint64_t, 4> ne{};
  std::array<std::uint64_t, 4> nb{};
  for (std::size_t i = 0; i < 4; ++i) {
    ne.at(p.axes.at(i)) = a.ne(i);
    nb.at(p.axes.at(i)) = a.nb.at(i);
  }
  f.shape = ShapeOf({ne[0], ne[1], ne[2], ne[3]});
  f.stacked = 1;
  return One(ViewOf(c, 0, f, nb, a.view_offset), false);
}

Out InferCont(const Ctx& c) {
  const TensorDesc& a = *c.src(0);
  LLMP_TRY(Want(a.format.layout == format::Layout::kDense, c, "copies dense tensors"));
  Shape shape = a.shape();
  if (const TensorDesc* r = c.req(0); r != nullptr) {
    shape = r->shape();
    LLMP_TRY(Want(Elements(shape) == Elements(a.shape()), c,
                  std::format("{} has another count than {}", Text(shape), Text(a.shape()))));
  }
  return One(Fresh(shape, a.format.encoding), false);
}

Out InferConcat(const Ctx& c) {
  const auto p = c.params<ConcatParams>();
  const TensorDesc& a = *c.src(0);
  const TensorDesc& b = *c.src(1);
  if (p.dim >= 4) {
    return Fail(GraphError::kParams, c, "dim past 3");
  }
  if (a.format.layout != b.format.layout || a.format.encoding != b.format.encoding ||
      a.format.params != b.format.params) {
    return Fail(GraphError::kFormat, c, "joins tensors of matching layout and encoding");
  }
  if (a.format.layout == format::Layout::kDense) {
    // Any dimension is valid for dense tensors.
  } else if (format::IsBlockStructs(a.format.layout)) {
    if (p.dim == 0) {
      return Fail(GraphError::kFormat, c, "quantized concat requires a higher dimension");
    }
  } else {
    return Fail(GraphError::kFormat, c, "concat requires a dense or uniform block layout");
  }
  std::array<std::uint64_t, 4> ne = a.shape().ne;
  for (std::size_t d = 0; d < 4; ++d) {
    if (d == p.dim) {
      LLMP_TRY(Want(ne.at(d) <= std::numeric_limits<std::uint64_t>::max() - b.ne(d), c,
                    "a join past 64 bits"));
      ne.at(d) += b.ne(d);
    } else {
      LLMP_TRY(Want(
          a.ne(d) == b.ne(d), c,
          std::format("{} and {} differ beyond dim {}", Text(a.shape()), Text(b.shape()), p.dim)));
    }
  }
  format::TensorFormat f = a.format;
  f.shape = ShapeOf({ne[0], ne[1], ne[2], ne[3]});
  f.stacked = 1;
  TensorDesc r;
  r.role = Role::kActivation;
  r.format = f;
  r.nb = NaturalStrides(f);
  return One(r, false);
}

Out InferRepeat(const Ctx& c) {
  const TensorDesc& a = *c.src(0);
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a repeat needs its shape");
  }
  LLMP_TRY(Want(a.format.layout == format::Layout::kDense, c, "tiles dense tensors"));
  LLMP_TRY(Want(Broadcasts(r->shape(), a.shape()), c,
                std::format("{} is not a multiple of {}", Text(r->shape()), Text(a.shape()))));
  return One(Fresh(ShapeOf({r->ne(0), r->ne(1), r->ne(2), r->ne(3)}), a.format.encoding), false);
}

Out InferConvert(const Ctx& c) {
  const TensorDesc& a = *c.src(0);
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a cast needs its encoding");
  }
  // A GGML block tensor (a quantized KV cache's cells or a block-scaled
  // recurrent state) decodes to F16 or F32: its values as the encoding defines
  // them, rounded to the target float.
  const bool decode =
      format::IsBlockStructs(a.format.layout) &&
      (r->format.encoding == Encoding::kF16 || r->format.encoding == Encoding::kF32);
  LLMP_TRY(Want((a.format.layout == format::Layout::kDense || decode) &&
                    DenseEncoding(r->format.encoding) && r->format.layout == format::Layout::kDense,
                c,
                "casts a dense tensor to a dense encoding, or decodes block structs to F16/F32"));
  return One(Fresh(a.shape(), r->format.encoding), false);
}

Out InferGetRows(const Ctx& c) {
  LLMP_TRY(Readable(c, 0));
  LLMP_TRY(IndexSrc(c, 1));
  const TensorDesc& a = *c.src(0);
  const TensorDesc& ids = *c.src(1);
  LLMP_TRY(Want(a.ne(2) == ids.ne(1) && a.ne(3) == ids.ne(2) && ids.ne(3) == 1, c,
                std::format("rows of {} by ids {}", Text(a.shape()), Text(ids.shape()))));
  const Shape out = S(a.ne(0), ids.ne(0), ids.ne(1), ids.ne(2));
  if (a.format.encoding == Encoding::kI32) {
    return One(Fresh(out, Encoding::kI32), false);
  }
  return FloatResult(out, Encoding::kF32);
}

Out InferMatMul(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const TensorDesc& a = *c.src(0);
  const TensorDesc& b = *c.src(1);
  LLMP_TRY(CheckProduct(c, a));
  LLMP_TRY(Want(a.ne(0) == b.ne(0) && b.ne(2) % a.ne(2) == 0 && b.ne(3) % a.ne(3) == 0, c,
                std::format("{} times {}", Text(a.shape()), Text(b.shape()))));
  return FloatResult(S(a.ne(1), b.ne(1), b.ne(2), b.ne(3)), Encoding::kF32);
}

Out InferMatMulId(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(IndexSrc(c, 2));
  const TensorDesc& as = *c.src(0);
  const TensorDesc& b = *c.src(1);
  const TensorDesc& ids = *c.src(2);
  LLMP_TRY(CheckProduct(c, as));
  LLMP_TRY(Want(as.ne(3) == 1 && b.ne(3) == 1 && ids.ne(2) == 1 && ids.ne(3) == 1 &&
                    ids.ne(1) == b.ne(2) && as.ne(0) == b.ne(0) && ids.ne(0) % b.ne(1) == 0,
                c,
                std::format("experts {} times {} by ids {}", Text(as.shape()), Text(b.shape()),
                            Text(ids.shape()))));
  return FloatResult(S(as.ne(1), ids.ne(0), b.ne(2)), Encoding::kF32);
}

Out InferPrepare(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a preparation needs its format");
  }
  TensorDesc t;
  t.role = Role::kActivation;
  t.format = r->format;
  t.format.shape = c.src(0)->shape();
  t.format.stacked = 1;
  const bool rows = t.format.encoding == Encoding::kMxfp8 &&
                    t.format.layout == format::Layout::kScaleAtoms && t.format.shape.ne[2] == 1 &&
                    t.format.shape.ne[3] == 1;
  if (!format::Validate(t.format) || (UnitBytes(t.format) == 0 && !rows) ||
      Integer(t.format.encoding)) {
    return Fail(GraphError::kFormat, c,
                "prepares into a single-part value format of its shape, or MXFP8 rows");
  }
  t.nb = NaturalStrides(t.format);
  return One(t, false);
}

Out InferPrepareI16(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto& x = *c.src(0);
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    x.ne(0) > 0 && x.ne(0) < (1ULL << 30) && x.ne(0) % 32 == 0 && x.ne(1) > 0 &&
                    x.ne(1) <= 16 && x.ne(2) == 1 && x.ne(3) == 1,
                c, "I16 preparation requires true2D F32 rows1..16 and block32 K below2^30"));
  return One(Fresh(S((x.ne(0) / 32) * kI16PreparedBlockBytes, x.ne(1)), Encoding::kU8), false);
}
Out InferPreparedI16Product(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(Readable(c, 2));
  const auto& w = *c.src(0);
  const auto& x = *c.src(1);
  const auto& p = *c.src(2);
  const auto params = c.params<ProductParams>();
  LLMP_TRY(Want(
      params.arithmetic == ProductArithmetic::kBlock32I16F32 &&
          params.accumulate == Accumulate::kDefault && params.hint == ProductHint::kNone &&
          w.format.encoding == Encoding::kQ8_0 &&
          format::IsSinglePartBlockOrDense(w.format.layout) &&
          x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
          w.ne(0) > 0 && w.ne(0) < (1ULL << 30) && w.ne(0) % 32 == 0 && w.ne(1) > 0 &&
          w.ne(1) < (1ULL << 31) && w.ne(2) == 1 && w.ne(3) == 1 && x.ne(0) == w.ne(0) &&
          x.ne(1) > 0 && x.ne(1) <= 16 && x.ne(2) == 1 && x.ne(3) == 1 &&
          p.format.encoding == Encoding::kU8 && p.format.layout == format::Layout::kDense &&
          p.shape().ne == S((x.ne(0) / 32) * kI16PreparedBlockBytes, x.ne(1)).ne && IsContiguous(p),
      c, "prepared I16 product requires its sealed arithmetic and exact block72 payload"));
  return FloatResult(S(w.ne(1), x.ne(1)), Encoding::kF32);
}
Out InferPreparedI16ProductGlu(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(FloatSrc(c, 2));
  LLMP_TRY(Readable(c, 3));
  const auto& g = *c.src(0);
  const auto& u = *c.src(1);
  const auto& x = *c.src(2);
  const auto& p = *c.src(3);
  const auto params = c.params<GluParams>();
  const bool kind_ok =
      params.kind == GluKind::kSwiGlu || params.kind == GluKind::kGeGluErf ||
      params.kind == GluKind::kGeGluTanh ||
      (params.kind == GluKind::kSwiGluClamp && std::isfinite(params.limit) &&
       params.limit > 0.0F) ||
      (params.kind == GluKind::kSwiGluSoftcap && std::isfinite(params.limit) &&
       params.limit > 0.0F && std::isfinite(params.up_limit) && params.up_limit > 0.0F);
  LLMP_TRY(Want(
      params.arithmetic == ProductArithmetic::kBlock32I16F32 && !params.swapped && kind_ok &&
          g.format.encoding == Encoding::kQ8_0 && u.format.encoding == Encoding::kQ8_0 &&
          format::IsSinglePartBlockOrDense(g.format.layout) &&
          format::IsSinglePartBlockOrDense(u.format.layout) && g.shape().ne == u.shape().ne &&
          x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
          g.ne(0) > 0 && g.ne(0) < (1ULL << 30) && g.ne(0) % 32 == 0 && g.ne(1) > 0 &&
          g.ne(1) < (1ULL << 31) && g.ne(2) == 1 && g.ne(3) == 1 && x.ne(0) == g.ne(0) &&
          x.ne(1) > 0 && x.ne(1) <= 16 && x.ne(2) == 1 && x.ne(3) == 1 &&
          p.format.encoding == Encoding::kU8 && p.format.layout == format::Layout::kDense &&
          p.shape().ne == S((x.ne(0) / 32) * kI16PreparedBlockBytes, x.ne(1)).ne && IsContiguous(p),
      c,
      "prepared I16 GLU product requires sealed arithmetic, matching Q8_0 weights, and block72 "
      "payload"));
  return FloatResult(S(g.ne(1), x.ne(1)), Encoding::kF32);
}

Out InferPrepareFp8Rows(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto& x = *c.src(0);
  const std::uint64_t bytes = Fp8PreparedBytes(x.ne(0), x.ne(1));
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    bytes != 0 && x.ne(2) == 1 && x.ne(3) == 1,
                c, "FP8 row preparation requires one batch of F32 rows, K a multiple of 128"));
  return One(Fresh(S(bytes), Encoding::kU8), false);
}
Out InferRmsNormPrepareFp8(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const auto& x = *c.src(0);
  const auto& w = *c.src(1);
  const auto p = c.params<NormPrepareParams>();
  const std::uint64_t bytes = Fp8PreparedBytes(x.ne(0), x.ne(1));
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    bytes != 0 && x.ne(2) == 1 && x.ne(3) == 1 &&
                    w.format.encoding == Encoding::kF32 &&
                    w.format.layout == format::Layout::kDense && IsContiguous(w) &&
                    w.shape().ne == S(x.ne(0)).ne,
                c,
                "rms_norm_prepare_fp8 requires one batch of F32 rows (K multiple of 128) and a "
                "contiguous 1D F32 weight"));
  Inferred r;
  r.out[0] = Fresh(S(bytes), Encoding::kU8);
  r.float_result[0] = false;
  r.nout = 1;
  if (c.src(2) != nullptr || c.src(3) != nullptr) {
    LLMP_TRY(Want(c.src(2) != nullptr && c.src(3) != nullptr && !p.emit_norm && !p.norm_bf16, c,
                  "rms_norm_prepare_fp8 with BF16 projections requires 2 weights and "
                  "emit_norm=false"));
    const auto& w0 = *c.src(2);
    const auto& w1 = *c.src(3);
    LLMP_TRY(Want(w0.format.encoding == Encoding::kBF16 &&
                      w0.format.layout == format::Layout::kDense && IsContiguous(w0) &&
                      w0.ne(0) == x.ne(0) && w0.ne(1) > 0 && w0.ne(2) == 1 && w0.ne(3) == 1 &&
                      w1.format.encoding == Encoding::kBF16 &&
                      w1.format.layout == format::Layout::kDense && IsContiguous(w1) &&
                      w1.ne(0) == x.ne(0) && w1.ne(1) > 0 && w1.ne(2) == 1 && w1.ne(3) == 1,
                  c,
                  "rms_norm_prepare_fp8 extra projections require contiguous 2D BF16 weights "
                  "matching K"));
    r.out[1] = Fresh(S(w0.ne(1), x.ne(1)), Encoding::kF32);
    r.float_result[1] = true;
    r.out[2] = Fresh(S(w1.ne(1), x.ne(1)), Encoding::kF32);
    r.float_result[2] = true;
    r.nout = 3;
    return r;
  }
  if (p.emit_norm) {
    r.out[1] = Fresh(x.shape(), p.norm_bf16 ? Encoding::kBF16 : Encoding::kF32);
    r.float_result[1] = true;
    r.nout = 2;
  }
  return r;
}
Out InferRmsNormPrepareFp4(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const auto& x = *c.src(0);
  const auto& w = *c.src(1);
  const auto p = c.params<NormPrepareParams>();
  const std::uint64_t bytes = Fp4PreparedBytes(x.ne(0), x.ne(1));
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    bytes != 0 && x.ne(2) == 1 && x.ne(3) == 1 &&
                    w.format.encoding == Encoding::kF32 &&
                    w.format.layout == format::Layout::kDense && IsContiguous(w) &&
                    w.shape().ne == S(x.ne(0)).ne,
                c,
                "rms_norm_prepare_fp4 requires one batch of F32 rows (K multiple of 64) and a "
                "contiguous 1D F32 weight"));
  Inferred r;
  r.out[0] = Fresh(S(bytes), Encoding::kU8);
  r.float_result[0] = false;
  r.nout = 1;
  if (p.emit_norm) {
    r.out[1] = Fresh(x.shape(), p.norm_bf16 ? Encoding::kBF16 : Encoding::kF32);
    r.float_result[1] = true;
    r.nout = 2;
  }
  return r;
}
Out InferPreparedFp8Product(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(Readable(c, 2));
  const auto& w = *c.src(0);
  const auto& x = *c.src(1);
  const auto& p = *c.src(2);
  const auto params = c.params<ProductParams>();
  LLMP_TRY(Want(
      params.arithmetic == ProductArithmetic::kImplementation &&
          params.accumulate == Accumulate::kDefault && params.hint == ProductHint::kNone &&
          w.format.encoding == Encoding::kFp8Scaled && w.format.params.fp8_inputs && w.ne(0) > 0 &&
          w.ne(1) > 0 && w.ne(2) == 1 && w.ne(3) == 1 && x.format.encoding == Encoding::kF32 &&
          x.format.layout == format::Layout::kDense && x.ne(0) == w.ne(0) && x.ne(2) == 1 &&
          x.ne(3) == 1 && p.format.encoding == Encoding::kU8 &&
          p.format.layout == format::Layout::kDense && Fp8PreparedBytes(x.ne(0), x.ne(1)) != 0 &&
          p.shape().ne == S(Fp8PreparedBytes(x.ne(0), x.ne(1))).ne && IsContiguous(p),
      c, "prepared FP8 product requires a declared-FP8 weight and x's prepared rows"));
  return FloatResult(S(w.ne(1), x.ne(1)), Encoding::kF32);
}

Out InferPrepareFp4Rows(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto& x = *c.src(0);
  const std::uint64_t bytes = Fp4PreparedBytes(x.ne(0), x.ne(1));
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    bytes != 0 && x.ne(2) == 1 && x.ne(3) == 1,
                c, "FP4 row preparation requires one batch of F32 rows, K a multiple of 64"));
  return One(Fresh(S(bytes), Encoding::kU8), false);
}
Out InferPreparedFp4Product(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(Readable(c, 2));
  const auto& w = *c.src(0);
  const auto& x = *c.src(1);
  const auto& p = *c.src(2);
  const auto params = c.params<ProductParams>();
  LLMP_TRY(Want(
      params.arithmetic == ProductArithmetic::kImplementation &&
          params.accumulate == Accumulate::kDefault && params.hint == ProductHint::kNone &&
          w.format.encoding == Encoding::kNvfp4 && w.format.params.fp4_inputs && w.ne(0) > 0 &&
          w.ne(1) > 0 && w.ne(2) == 1 && w.ne(3) == 1 && x.format.encoding == Encoding::kF32 &&
          x.format.layout == format::Layout::kDense && x.ne(0) == w.ne(0) && x.ne(2) == 1 &&
          x.ne(3) == 1 && p.format.encoding == Encoding::kU8 &&
          p.format.layout == format::Layout::kDense && Fp4PreparedBytes(x.ne(0), x.ne(1)) != 0 &&
          p.shape().ne == S(Fp4PreparedBytes(x.ne(0), x.ne(1))).ne && IsContiguous(p),
      c, "prepared FP4 product requires a declared-FP4 weight and x's prepared rows"));
  return FloatResult(S(w.ne(1), x.ne(1)), Encoding::kF32);
}

Out InferPrepareQ8Rows(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto& x = *c.src(0);
  const std::uint64_t bytes = Q8PreparedBytes(x.ne(0), x.ne(1));
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.format.layout == format::Layout::kDense &&
                    bytes != 0 && x.ne(2) == 1 && x.ne(3) == 1,
                c, "Q8 row preparation requires one batch of 1..16 F32 rows, K a multiple of 32"));
  return One(Fresh(S(bytes), Encoding::kU8), false);
}
Out InferPreparedQ8Product(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(Readable(c, 2));
  const auto& w = *c.src(0);
  const auto& x = *c.src(1);
  const auto& p = *c.src(2);
  const auto params = c.params<ProductParams>();
  LLMP_TRY(Want(
      params.arithmetic == ProductArithmetic::kImplementation &&
          params.accumulate == Accumulate::kDefault && params.hint == ProductHint::kNone &&
          (w.format.encoding == Encoding::kQ1_0 || w.format.encoding == Encoding::kPq2_0) &&
          format::IsSinglePartBlockOrDense(w.format.layout) && w.ne(0) > 0 && w.ne(1) > 0 &&
          w.ne(2) == 1 && w.ne(3) == 1 && x.format.encoding == Encoding::kF32 &&
          x.format.layout == format::Layout::kDense && x.ne(0) == w.ne(0) && x.ne(2) == 1 &&
          x.ne(3) == 1 && p.format.encoding == Encoding::kU8 &&
          p.format.layout == format::Layout::kDense && Q8PreparedBytes(x.ne(0), x.ne(1)) != 0 &&
          p.shape().ne == S(Q8PreparedBytes(x.ne(0), x.ne(1))).ne && IsContiguous(p),
      c, "prepared Q8 product requires a Q1_0 or PQ2_0 weight and x's prepared rows"));
  return FloatResult(S(w.ne(1), x.ne(1)), Encoding::kF32);
}

Out InferExpertSort(const Ctx& c) {
  LLMP_TRY(IndexSrc(c, 0));
  const auto p = c.params<ExpertSortParams>();
  const TensorDesc& ids = *c.src(0);
  if (p.experts == 0) {
    return Fail(GraphError::kParams, c, "no experts");
  }
  LLMP_TRY(Want(ids.ne(2) == 1 && ids.ne(3) == 1, c, "ids are [used, tokens]"));
  Inferred r;
  r.out[0] = Fresh(S(ids.ne(0) * ids.ne(1)), Encoding::kI32);
  r.out[1] = Fresh(S(std::uint64_t{p.experts} + 1), Encoding::kI32);
  r.nout = 2;
  return r;
}

Out InferAttention(const Ctx& c) {
  const auto p = c.params<AttnParams>();
  LLMP_TRY(Bool(c, 16));
  LLMP_TRY(Bool(c, 18));
  LLMP_TRY(Bool(c, 19));
  if (static_cast<std::uint8_t>(p.accumulate) > static_cast<std::uint8_t>(Accumulate::kF32)) {
    return Fail(GraphError::kParams, c, "an unknown accumulation");
  }
  for (std::size_t i = 0; i < 5; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const TensorDesc& q = *c.src(0);
  const TensorDesc& k = *c.src(1);
  const TensorDesc& v = *c.src(2);
  const TensorDesc* mask = c.src(3);
  const TensorDesc* sinks = c.src(4);
  if (!Finite(p.scale) || !Finite(p.softcap) || p.softcap < 0.0f || !Finite(p.max_bias) ||
      p.max_bias < 0.0f) {
    return Fail(GraphError::kParams, c, "scale, softcap or max_bias out of range");
  }
  if ((p.max_bias > 0.0f || p.window > 0 || p.n_kv_max > 0) && mask == nullptr) {
    return Fail(GraphError::kArity, c, "ALiBi, a window and a sparse bound need the mask");
  }
  if (p.sparse_any && p.n_kv_max == 0) {
    return Fail(GraphError::kParams, c, "sparse_any needs n_kv_max");
  }
  if (p.sinks != (sinks != nullptr)) {
    return Fail(GraphError::kArity, c, "sinks are source 4 exactly when the parameters say");
  }
  LLMP_TRY(Want(
      q.ne(0) == k.ne(0) && k.ne(1) == v.ne(1) && k.ne(2) == v.ne(2) && q.ne(3) == k.ne(3) &&
          q.ne(3) == v.ne(3) && q.ne(2) % k.ne(2) == 0,
      c,
      std::format("q {} over k {} and v {}", Text(q.shape()), Text(k.shape()), Text(v.shape()))));
  if (mask != nullptr) {
    LLMP_TRY(Want(mask->ne(0) == k.ne(1) && mask->ne(1) >= q.ne(1) && q.ne(2) % mask->ne(2) == 0 &&
                      q.ne(3) % mask->ne(3) == 0,
                  c,
                  std::format("a mask {} for q {} over {} cells", Text(mask->shape()),
                              Text(q.shape()), k.ne(1))));
  }
  if (sinks != nullptr) {
    LLMP_TRY(Want(sinks->shape().ne == S(q.ne(2)).ne, c, "a sink per head"));
  }
  return FloatResult(S(v.ne(0), q.ne(2), q.ne(1), q.ne(3)), Encoding::kF32);
}

Out InferMaskBuild(const Ctx& c) {
  LLMP_TRY(IndexSrc(c, 0));
  LLMP_TRY(IndexSrc(c, 1));
  const auto p = c.params<MaskParams>();
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Bool(c, 2));
  LLMP_TRY(Zero(c, 3, 1));
  if (static_cast<std::uint8_t>(p.kind) > static_cast<std::uint8_t>(MaskKind::kDecision) ||
      (p.kind == MaskKind::kWindow && p.window == 0) ||
      (p.chunked && p.kind != MaskKind::kWindow) ||
      ((p.kind == MaskKind::kCausal || p.kind == MaskKind::kBlock ||
        p.kind == MaskKind::kDecision) &&
       p.window != 0) ||
      (p.kind == MaskKind::kBlock) != (p.block != 0)) {
    return Fail(GraphError::kParams, c,
                "a window for kWindow (kAhead/kBidirectional optional), a block for kBlock, only");
  }
  const TensorDesc& qp = *c.src(0);
  const TensorDesc& cp = *c.src(1);
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a mask needs its rows and encoding");
  }
  if (p.kind == MaskKind::kDecision) {
    LLMP_TRY(Want(qp.ne(0) == 2 && qp.ne(2) == 1 && qp.ne(3) == 1 && cp.ne(0) == 2 &&
                      cp.ne(2) == 1 && cp.ne(3) == 1,
                  c, "decision tags are I32 [2, rows] and I32 [2, cells]"));
    LLMP_TRY(Want(c.src(2) == nullptr, c, "decision mask takes no third source"));
    const Encoding e = r->format.encoding;
    LLMP_TRY(Want(e == Encoding::kF16 || e == Encoding::kF32, c, "a mask is F16 or F32"));
    LLMP_TRY(Want(r->ne(0) == cp.ne(1) && r->ne(1) >= qp.ne(1) &&
                      (!p.exact_rows || r->ne(1) == qp.ne(1)) && r->ne(2) == 1 && r->ne(3) == 1,
                  c,
                  std::format("a decision mask {} for {} cells and {} rows", Text(r->shape()),
                              cp.ne(1), qp.ne(1))));
    return One(Fresh(S(cp.ne(1), r->ne(1)), e), false);
  }
  LLMP_TRY(Want(Elements(qp.shape()) == qp.ne(0) && Elements(cp.shape()) == cp.ne(0), c,
                "positions are vectors"));
  if (c.src(2) != nullptr) {
    // Each query's last seen position: a vector of the queries' length, for
    // a kind whose causal bound it raises (not kBlock's or kAhead's).
    LLMP_TRY(IndexSrc(c, 2));
    const TensorDesc& qe = *c.src(2);
    LLMP_TRY(Want(Elements(qe.shape()) == qe.ne(0) && qe.ne(0) == qp.ne(0), c,
                  "a query's last seen positions are a vector of its rows"));
    LLMP_TRY(Want(p.kind == MaskKind::kCausal || p.kind == MaskKind::kWindow, c,
                  "last seen positions for a causal or window mask only"));
  }
  const Encoding e = r->format.encoding;
  LLMP_TRY(Want(e == Encoding::kF16 || e == Encoding::kF32, c, "a mask is F16 or F32"));
  LLMP_TRY(Want(
      r->ne(0) == cp.ne(0) && r->ne(1) >= qp.ne(0) && (!p.exact_rows || r->ne(1) == qp.ne(0)) &&
          r->ne(2) == 1 && r->ne(3) == 1,
      c, std::format("a mask {} for {} cells and {} rows", Text(r->shape()), cp.ne(0), qp.ne(0))));
  return One(Fresh(S(cp.ne(0), r->ne(1)), e), false);
}

Out InferRelativeBias(const Ctx& c) {
  const TensorDesc& table = *c.src(0);
  const TensorDesc& qp = *c.src(1);
  const TensorDesc& cp = *c.src(2);
  LLMP_TRY(Want(table.format.encoding == Encoding::kF32 &&
                    table.format.layout == format::Layout::kDense && table.ne(0) <= INT32_MAX &&
                    table.ne(3) == 1 && qp.format.encoding == Encoding::kI32 &&
                    qp.shape().ne == S(table.ne(2)).ne && cp.format.encoding == Encoding::kI32 &&
                    Elements(cp.shape()) == cp.ne(0),
                c,
                std::format("a table F32 [E, H, R] {}, query positions I32 [R] {} and cell "
                            "positions I32 [C] {}",
                            Text(table.shape()), Text(qp.shape()), Text(cp.shape()))));
  return One(Fresh(S(cp.ne(0), table.ne(2), table.ne(1)), Encoding::kF32), false);
}

Out InferCacheStore(const Ctx& c) {
  LLMP_TRY(Readable(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(IndexSrc(c, 2, true));
  LLMP_TRY(Writable(c, 0));
  const TensorDesc& cache = *c.src(0);
  const TensorDesc& src = *c.src(1);
  const TensorDesc& idx = *c.src(2);
  if (UnitBytes(cache.format) == 0 || Integer(cache.format.encoding)) {
    return Fail(GraphError::kFormat, c, "stores into a single-part value format");
  }
  LLMP_TRY(Want(cache.ne(0) == src.ne(0) && cache.ne(2) == src.ne(2) && cache.ne(3) == src.ne(3) &&
                    src.ne(1) == idx.ne(0) && src.ne(2) % idx.ne(1) == 0 &&
                    src.ne(3) % idx.ne(2) == 0 && idx.ne(3) == 1,
                c,
                std::format("rows {} into {} at {}", Text(src.shape()), Text(cache.shape()),
                            Text(idx.shape()))));
  return One(ViewOf(c, 0, cache.format, cache.nb, cache.view_offset), false);
}

Out InferRoundedIndexScore(const Ctx& c) {
  const auto p = c.params<RoundedIndexScoreParams>();
  LLMP_TRY(Zero(c, 1, 3));
  if (p.query != QueryRounding::kF16 && (p.query != QueryRounding::kFp4 || c.src(0)->ne(0) % 32))
    return Fail(GraphError::kParams, c, "index score precision or FP4 group width");
  const TensorDesc& q = *c.src(0);
  const TensorDesc& k = *c.src(1);
  const TensorDesc& w = *c.src(2);
  const TensorDesc& counts = *c.src(3);
  LLMP_TRY(Want(q.format.encoding == Encoding::kF32 && q.ne(0) > 0 && q.ne(1) > 0 && q.ne(3) == 1 &&
                    k.format.encoding == Encoding::kF16 && k.ne(0) == q.ne(0) && k.ne(1) == 1 &&
                    k.ne(2) <= INT32_MAX && k.ne(3) == 1 && w.format.encoding == Encoding::kF32 &&
                    w.shape().ne == S(q.ne(1), q.ne(2)).ne &&
                    counts.format.encoding == Encoding::kI32 && counts.shape().ne == S(q.ne(2)).ne,
                c, "Q F32 [D,H,T], K F16 [D,1,C], W F32 [H,T], counts I32 [T]"));
  return One(Fresh(S(k.ne(2), q.ne(2)), Encoding::kF32), false);
}

Out InferPrefixOverwrite(const Ctx& c) {
  const TensorDesc& x = *c.src(0);
  const TensorDesc& counts = *c.src(1);
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.ne(0) <= INT32_MAX && x.ne(2) == 1 &&
                    x.ne(3) == 1 && counts.format.encoding == Encoding::kI32 &&
                    counts.shape().ne == S(x.ne(1)).ne,
                c, "F32 [C,T] values and I32 [T] counts, C representable as I32"));
  return One(Fresh(x.shape(), Encoding::kF32), false);
}

Out InferIndexScore(const Ctx& c) {
  const auto p = c.params<RoundedIndexScoreParams>();
  LLMP_TRY(Zero(c, 1, 3));
  if (p.query != QueryRounding::kF16 && (p.query != QueryRounding::kFp4 || c.src(0)->ne(0) % 32))
    return Fail(GraphError::kParams, c, "index score precision or FP4 group width");
  for (std::size_t i = 0; i < 4; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const TensorDesc& q = *c.src(0);
  const TensorDesc& k = *c.src(1);
  const TensorDesc& w = *c.src(2);
  const TensorDesc* mask = c.src(3);
  LLMP_TRY(
      Want(q.ne(0) == k.ne(0) && k.ne(1) == 1 && k.ne(3) == q.ne(3) && w.ne(0) == q.ne(1) &&
               w.ne(1) == q.ne(2) && w.ne(2) == 1 && w.ne(3) == q.ne(3),
           c, std::format("q {}, k {}, w {}", Text(q.shape()), Text(k.shape()), Text(w.shape()))));
  if (mask != nullptr) {
    LLMP_TRY(Want(mask->ne(0) == k.ne(2) && mask->ne(1) == q.ne(2) && mask->ne(2) == 1 &&
                      q.ne(3) % mask->ne(3) == 0,
                  c, std::format("a mask {}", Text(mask->shape()))));
  }
  return FloatResult(S(k.ne(2), q.ne(2), 1, q.ne(3)), Encoding::kF32);
}

Out InferPool(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const auto p = c.params<PoolParams>();
  LLMP_TRY(Zero(c, 5, 3));
  if (p.ratio == 0 || static_cast<std::uint8_t>(p.kind) > 1) {
    return Fail(GraphError::kParams, c, "a ratio of at least one, a known kind");
  }
  const TensorDesc& x = *c.src(0);
  const TensorDesc* scores = c.src(1);
  if ((p.kind == PoolKind::kSoftmax) != (scores != nullptr)) {
    return Fail(GraphError::kArity, c, "scores are kSoftmax's, only");
  }
  LLMP_TRY(Want(x.ne(1) % p.ratio == 0, c, "whole runs of rows"));
  if (scores != nullptr) {
    LLMP_TRY(Want(scores->shape().ne == x.shape().ne, c, "scores have x's shape"));
  }
  return FloatResult(S(x.ne(0), x.ne(1) / p.ratio, x.ne(2), x.ne(3)), Encoding::kF32);
}

Out InferNorm(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(NormEps(c, c.params<NormParams>().eps));
  return FloatResult(c.src(0)->shape(), FloatOf(*c.src(0)));
}

Out InferRope(const Ctx& c) {
  const auto p = c.params<RopeParams>();
  LLMP_TRY(CheckRope(c, p, 0));
  return RopeOf(c, p, 0, 1, 2);
}

Out InferFwht(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto p = c.params<FwhtParams>();
  LLMP_TRY(Bool(c, 4));
  LLMP_TRY(Zero(c, 5, 3));
  if (p.block_size == 0 || !std::has_single_bit(p.block_size)) {
    return Fail(GraphError::kParams, c, "fwht block_size must be a power of two");
  }
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.format.layout == format::Layout::kDense &&
                    (x.format.encoding == Encoding::kF32 || x.format.encoding == Encoding::kF16),
                c, "fwht input must be dense F32 or F16"));
  LLMP_TRY(Want(x.ne(0) % p.block_size == 0, c,
                std::format("fwht input width {} is not a multiple of block_size {}", x.ne(0),
                            p.block_size)));
  if (const TensorDesc* signs = c.src(1); signs != nullptr) {
    LLMP_TRY(Want(
        signs->format.layout == format::Layout::kDense &&
            signs->format.encoding == Encoding::kF32 && signs->ne(0) == x.ne(0) &&
            signs->ne(1) == 1 && signs->ne(2) == 1 && signs->ne(3) == 1,
        c, std::format("fwht signs must be 1D F32 [{}], got {}", x.ne(0), Text(signs->shape()))));
  }
  return One(Fresh(x.shape(), Encoding::kF32), false);
}

Out InferSelect(const Ctx& c) {
  LLMP_TRY(IndexSrc(c, 0));
  LLMP_TRY(Readable(c, 1));
  LLMP_TRY(Readable(c, 2));
  const auto& condition = *c.src(0);
  const auto& yes = *c.src(1);
  const auto& no = *c.src(2);
  LLMP_TRY(Want(
      yes.format.layout == format::Layout::kDense && no.format.layout == format::Layout::kDense &&
          yes.format.encoding == no.format.encoding &&
          static_cast<unsigned>(yes.format.encoding) <= static_cast<unsigned>(Encoding::kE8M0),
      c, "select branches need the same dense scalar encoding"));
  LLMP_TRY(Want(Broadcasts(yes.shape(), condition.shape()) && Broadcasts(yes.shape(), no.shape()),
                c, "select predicate and false branch must broadcast over true branch"));
  return One(Fresh(yes.shape(), yes.format.encoding), false);
}

Out InferBinary(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const TensorDesc& a = *c.src(0);
  const TensorDesc& b = *c.src(1);
  LLMP_TRY(Want(Broadcasts(a.shape(), b.shape()), c,
                std::format("{} does not broadcast over {}", Text(b.shape()), Text(a.shape()))));
  return FloatResult(a.shape(), FloatOf(a));
}

Out InferScale(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto p = c.params<ScaleParams>();
  if (!Finite(p.scale) || !Finite(p.bias)) {
    return Fail(GraphError::kParams, c, "scale and bias must be finite");
  }
  return FloatResult(c.src(0)->shape(), FloatOf(*c.src(0)));
}
Out InferUnary(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  if (static_cast<std::uint8_t>(c.params<UnaryParams>().fn) >
      static_cast<std::uint8_t>(kLastUnaryFn)) {
    return Fail(GraphError::kParams, c, "an unknown function");
  }
  return FloatResult(c.src(0)->shape(), FloatOf(*c.src(0)));
}
Out InferClamp(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));

  const auto p = c.params<ClampParams>();
  if (!(p.min <= p.max)) {
    return Fail(GraphError::kParams, c, "min above max");
  }

  return FloatResult(c.src(0)->shape(), FloatOf(*c.src(0)));
}
Out InferSoftcap(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));

  const float cap = c.params<SoftcapParams>().cap;
  if (!Finite(cap) || cap <= 0.0f) {
    return Fail(GraphError::kParams, c, "a cap above zero");
  }

  return FloatResult(c.src(0)->shape(), FloatOf(*c.src(0)));
}

Out InferFill(const Ctx& c) {
  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a fill needs its shape");
  }
  LLMP_TRY(Want(ResultEncoding(r->format.encoding), c, "fills F32, F16 or BF16"));
  return One(Fresh(ShapeOf({r->ne(0), r->ne(1), r->ne(2), r->ne(3)}), r->format.encoding), false);
}

Out InferGlu(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const auto p = c.params<GluParams>();
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Zero(c, 2, 2));
  const bool clamped = p.kind == GluKind::kSwiGluClamp || p.kind == GluKind::kSwiGluOai;
  const bool softcap = p.kind == GluKind::kSwiGluSoftcap;
  const bool known_kind =
      static_cast<std::uint8_t>(p.kind) <= static_cast<std::uint8_t>(GluKind::kSwiGluSoftcap) ||
      p.kind == GluKind::kRelu2;
  if (!known_kind || !Finite(p.limit) || !Finite(p.up_limit) ||
      (clamped || softcap) != (p.limit > 0.0f) || softcap != (p.up_limit > 0.0f) ||
      (!softcap && p.up_limit != 0.0f)) {
    return Fail(GraphError::kParams, c,
                "a known kind; positive limit(s) for clamped/softcapped kinds only");
  }
  const TensorDesc& g = *c.src(0);
  if (const TensorDesc* u = c.src(1); u != nullptr) {
    LLMP_TRY(Want(u->shape().ne == g.shape().ne && !p.swapped, c,
                  "gate and up of one shape (swapped is the halves')"));
    return FloatResult(g.shape(), FloatOf(g));
  }
  LLMP_TRY(Want(g.ne(0) % 2 == 0, c, "halves of even rows"));
  return FloatResult(S(g.ne(0) / 2, g.ne(1), g.ne(2), g.ne(3)), FloatOf(g));
}

Out InferSumRows(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const TensorDesc& x = *c.src(0);
  return FloatResult(S(1, x.ne(1), x.ne(2), x.ne(3)), FloatOf(x));
}

Out InferSoftMax(const Ctx& c) {
  for (std::size_t i = 0; i < 3; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const auto p = c.params<SoftMaxParams>();
  if (!Finite(p.scale) || !Finite(p.max_bias) || p.max_bias < 0.0f) {
    return Fail(GraphError::kParams, c, "scale or max_bias out of range");
  }
  const TensorDesc& x = *c.src(0);
  const TensorDesc* mask = c.src(1);
  if (p.max_bias > 0.0f && mask == nullptr) {
    return Fail(GraphError::kArity, c, "ALiBi needs the mask");
  }
  if (mask != nullptr) {
    LLMP_TRY(Want(mask->ne(0) == x.ne(0) && mask->ne(1) >= x.ne(1) && x.ne(2) % mask->ne(2) == 0 &&
                      x.ne(3) % mask->ne(3) == 0,
                  c, std::format("a mask {} over {}", Text(mask->shape()), Text(x.shape()))));
  }
  if (const TensorDesc* sinks = c.src(2); sinks != nullptr) {
    LLMP_TRY(Want(sinks->shape().ne == S(x.ne(2)).ne, c, "a sink per matrix"));
  }
  return FloatResult(x.shape(), FloatOf(x));
}

Out InferArgmax(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  if (c.byte(0) > static_cast<std::uint8_t>(ArgmaxNan::kFirstColumn)) {
    return Fail(GraphError::kParams, c, "an unknown NaN rule");
  }
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.ne(2) == 1 && x.ne(3) == 1, c, "a matrix"));
  return One(Fresh(S(x.ne(1)), Encoding::kI32), false);
}

Out InferArgsort(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(Bool(c, 0));
  return One(Fresh(c.src(0)->shape(), Encoding::kI32), false);
}

Out InferTopK(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto p = c.params<TopKParams>();
  const TensorDesc& x = *c.src(0);
  if (p.k == 0 || p.k > x.ne(0)) {
    return Fail(GraphError::kParams, c, std::format("k {} of {}", p.k, x.ne(0)));
  }
  return One(Fresh(S(p.k, x.ne(1), x.ne(2), x.ne(3)), Encoding::kI32), false);
}

Out InferVisibleTopK(const Ctx& c) {
  const auto p = c.params<TopKParams>();
  const TensorDesc& x = *c.src(0);
  const TensorDesc& counts = *c.src(1);
  if (p.k == 0 || p.k > INT32_MAX) {
    return Fail(GraphError::kParams, c, "a positive I32 selection width");
  }
  LLMP_TRY(Want(x.format.encoding == Encoding::kF32 && x.ne(0) <= INT32_MAX && x.ne(2) == 1 &&
                    x.ne(3) == 1 && counts.format.encoding == Encoding::kI32 &&
                    counts.shape().ne == S(x.ne(1)).ne,
                c, "F32 [C,T] scores and I32 [T] counts, C representable as I32"));
  return One(Fresh(S(p.k, x.ne(1)), Encoding::kI32), false);
}

Out InferSelectedMask(const Ctx& c) {
  const auto p = c.params<SelectedMaskParams>();
  const TensorDesc& raw = *c.src(0);
  const TensorDesc& ids = *c.src(1);
  if (p.raw_cells == 0 || p.cells == 0 || p.cells > INT32_MAX) {
    return Fail(GraphError::kParams, c, "positive raw and compressed widths, I32 cells");
  }
  LLMP_TRY(Want(raw.format.encoding == Encoding::kF16 && raw.ne(0) <= p.raw_cells &&
                    raw.ne(2) == 1 && raw.ne(3) == 1 && ids.format.encoding == Encoding::kI32 &&
                    ids.ne(1) == raw.ne(1) && ids.ne(0) <= INT32_MAX && ids.ne(2) == 1 &&
                    ids.ne(3) == 1,
                c, "F16 [window,T] raw mask and I32 [k,T] IDs"));
  return One(Fresh(S(std::uint64_t{p.raw_cells} + p.cells, raw.ne(1)), Encoding::kF16), false);
}

Out InferRoute(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(IndexSrc(c, 2));
  LLMP_TRY(IndexSrc(c, 3));
  const auto p = c.params<RouteParams>();
  LLMP_TRY(Bool(c, 1));
  const TensorDesc& logits = *c.src(0);
  if (static_cast<std::uint8_t>(p.kind) > static_cast<std::uint8_t>(RouteKind::kHash) ||
      p.used == 0 || p.used > p.experts || !Finite(p.scale) || p.scale <= 0.0f) {
    return Fail(GraphError::kParams, c,
                "a known kind, 1 <= used <= experts, a finite scale above zero (an unset "
                "scale is 1)");
  }
  if (p.n_group > 1) {
    if (p.kind != RouteKind::kSigmoidTopK || p.experts % p.n_group != 0 ||
        (p.experts / p.n_group) < 2 || p.topk_group == 0 || p.topk_group > p.n_group ||
        p.used > static_cast<std::uint32_t>(p.topk_group) * (p.experts / p.n_group)) {
      return Fail(GraphError::kParams, c,
                  "group-limited top-k requires kSigmoidTopK, experts divisible by n_group with "
                  "group_size >= 2, 1 <= topk_group <= n_group, and used within selected groups");
    }
  } else if (p.topk_group != 0) {
    return Fail(GraphError::kParams, c, "topk_group requires n_group > 1");
  }
  LLMP_TRY(Want(logits.ne(0) == p.experts && logits.ne(2) == 1 && logits.ne(3) == 1, c,
                std::format("logits {} for {} experts", Text(logits.shape()), p.experts)));
  const TensorDesc* bias = c.src(1);
  const TensorDesc* table = c.src(2);
  const TensorDesc* tokens = c.src(3);
  const bool wants_bias = p.kind == RouteKind::kSqrtSoftplusBias;
  const bool may_bias = wants_bias || p.kind == RouteKind::kSigmoidTopK;
  const bool hash = p.kind == RouteKind::kHash;
  if ((bias != nullptr && !may_bias) || (wants_bias && bias == nullptr) ||
      hash != (table != nullptr) || (!hash && tokens != nullptr)) {
    return Fail(GraphError::kArity, c,
                "the kind's sources: a bias, or a table (and the tokens it is read by)");
  }
  if (bias != nullptr) {
    const bool bias_1d = bias->shape().ne == S(p.experts).ne;
    const bool bias_2d =
        (p.kind == RouteKind::kSigmoidTopK || p.kind == RouteKind::kSqrtSoftplusBias) &&
        bias->shape().ne == S(p.experts, logits.ne(1)).ne;
    LLMP_TRY(Want(bias_1d || bias_2d, c, "a bias per expert (or per expert and row)"));
  }
  if (hash && tokens != nullptr) {
    LLMP_TRY(Want(table->ne(0) == p.used && table->ne(2) == 1 && table->ne(3) == 1 &&
                      tokens->shape().ne == S(logits.ne(1)).ne,
                  c, "a table [used, vocabulary] and a token per row"));
  } else if (hash) {
    LLMP_TRY(Want(
        table->shape().ne == S(p.used, logits.ne(1)).ne && table->format.encoding == Encoding::kI32,
        c, "ids [used, rows] I32 without tokens"));
  }
  Inferred r;
  r.out[0] = Fresh(S(p.used, logits.ne(1)), Encoding::kI32);
  r.out[1] = Fresh(S(p.used, logits.ne(1)), Encoding::kF32);
  r.nout = 2;
  r.float_result[1] = true;
  return r;
}

Out InferExpertReduce(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(IndexSrc(c, 2));
  LLMP_TRY(FloatSrc(c, 3));
  const TensorDesc& x = *c.src(0);
  const TensorDesc& w = *c.src(1);
  const TensorDesc* ids = c.src(2);
  const TensorDesc* scale = c.src(3);
  LLMP_TRY(Want(x.ne(3) == 1 && w.shape().ne == S(x.ne(1), x.ne(2)).ne, c,
                std::format("experts {} with weights {}", Text(x.shape()), Text(w.shape()))));
  const bool gathered = scale != nullptr && scale->ne(0) == 1 && scale->ne(1) == x.ne(1) &&
                        scale->ne(2) == x.ne(2) && scale->ne(3) == 1;
  if ((scale != nullptr) && !gathered && (ids == nullptr)) {
    return Fail(GraphError::kArity, c, "a scale per expert needs the ids");
  }
  if (ids != nullptr) {
    LLMP_TRY(Want(ids->shape().ne == w.shape().ne, c, "ids have the weights' shape"));
  }
  if (scale != nullptr && !gathered) {
    LLMP_TRY(Want(Elements(scale->shape()) == scale->ne(0), c,
                  "a scale vector, or a scale gathered per slot [1, used, rows]"));
  }
  return FloatResult(S(x.ne(0), x.ne(2)), Encoding::kF32);
}

Out InferSsmConv(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const TensorDesc& sx = *c.src(0);
  const TensorDesc& w = *c.src(1);
  LLMP_TRY(Want(
      sx.ne(3) == 1 && w.ne(2) == 1 && w.ne(3) == 1 && sx.ne(1) == w.ne(1) && sx.ne(0) >= w.ne(0),
      c, std::format("{} over taps {}", Text(sx.shape()), Text(w.shape()))));
  return FloatResult(S(w.ne(1), sx.ne(0) - w.ne(0) + 1, sx.ne(2)), Encoding::kF32);
}

Out InferGatedDeltaNet(const Ctx& c) {
  for (std::size_t i = 0; i < 6; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const TensorDesc& q = *c.src(0);
  const TensorDesc& k = *c.src(1);
  const TensorDesc& v = *c.src(2);
  const TensorDesc& g = *c.src(3);
  const TensorDesc& beta = *c.src(4);
  const TensorDesc& state = *c.src(5);
  const std::uint64_t sk = q.ne(0);
  const std::uint64_t sv = v.ne(0);
  const std::uint64_t h = v.ne(1);
  const std::uint64_t t = v.ne(2);
  const std::uint64_t b = v.ne(3);
  LLMP_TRY(Want(k.shape().ne == q.shape().ne && q.ne(2) == t && h % q.ne(1) == 0 &&
                    b % q.ne(3) == 0 && (g.ne(0) == 1 || g.ne(0) == sk) && g.ne(1) == h &&
                    g.ne(2) == t && g.ne(3) == b && beta.shape().ne == S(1, h, t, b).ne &&
                    state.shape().ne == S(sk, sv, h, b).ne,
                c,
                std::format("q {}, v {}, g {}, beta {}, state {}", Text(q.shape()), Text(v.shape()),
                            Text(g.shape()), Text(beta.shape()), Text(state.shape()))));
  Inferred r;
  r.out[0] = Fresh(S(sv, h, t, b), Encoding::kF32);
  r.out[1] = Fresh(S(sk, sv, h, b), Encoding::kF32);
  r.nout = 2;
  r.float_result = {true, true, false, false};
  return r;
}

Out InferSsmScan(const Ctx& c) {
  for (std::size_t i = 0; i < 6; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const auto p = c.params<SsmScanParams>();
  const TensorDesc& q = *c.src(0);
  const TensorDesc& k = *c.src(1);
  const TensorDesc& v = *c.src(2);
  const TensorDesc& g = *c.src(3);
  const TensorDesc& beta = *c.src(4);
  const TensorDesc& state = *c.src(5);
  const std::uint64_t sk = q.ne(0);
  const std::uint64_t sv = v.ne(0);
  const std::uint64_t h = v.ne(1);
  const std::uint64_t t = v.ne(2);
  const std::uint64_t b = v.ne(3);
  const bool g_ok =
      p.mul_a ? (g.shape().ne == S(1, h, 1, 1).ne)
              : ((g.ne(0) == 1 || g.ne(0) == sk) && g.ne(1) == h && g.ne(2) == t && g.ne(3) == b);
  LLMP_TRY(Want(k.shape().ne == q.shape().ne && q.ne(2) == t && h % q.ne(1) == 0 &&
                    b % q.ne(3) == 0 && g_ok && beta.shape().ne == S(1, h, t, b).ne &&
                    state.shape().ne == S(sk, sv, h, b).ne,
                c,
                std::format("q {}, v {}, g {}, beta {}, state {}", Text(q.shape()), Text(v.shape()),
                            Text(g.shape()), Text(beta.shape()), Text(state.shape()))));
  Inferred r;
  r.out[0] = Fresh(S(sv, h, t, b), Encoding::kF32);
  r.out[1] = Fresh(S(sk, sv, h, b), Encoding::kF32);
  r.nout = 2;
  r.float_result = {true, true, false, false};
  return r;
}

Out InferConv2d(const Ctx& c) {
  for (std::size_t i = 0; i < 3; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const auto p = c.params<Conv2dParams>();
  const TensorDesc& w = *c.src(0);
  const TensorDesc& x = *c.src(1);
  if (p.stride == 0 || p.dilation == 0) {
    return Fail(GraphError::kParams, c, "stride and dilation at least one");
  }
  LLMP_TRY(Want(w.ne(2) == x.ne(2), c,
                std::format("kernel {} over {}", Text(w.shape()), Text(x.shape()))));
  const auto size = [&](std::uint64_t in, std::uint64_t k) -> std::uint64_t {
    const std::uint64_t span = (std::uint64_t{p.dilation} * (k - 1)) + 1;
    const std::uint64_t padded = in + (2ULL * p.padding);
    return padded < span ? 0 : ((padded - span) / p.stride) + 1;
  };
  const std::uint64_t ow = size(x.ne(0), w.ne(0));
  const std::uint64_t oh = size(x.ne(1), w.ne(1));
  LLMP_TRY(Want(ow > 0 && oh > 0, c, "the kernel is wider than the padded input"));
  if (const TensorDesc* bias = c.src(2); bias != nullptr) {
    LLMP_TRY(Want(bias->shape().ne == S(w.ne(3)).ne, c, "a bias per output channel"));
  }
  return FloatResult(S(ow, oh, w.ne(3), x.ne(3)), Encoding::kF32);
}

Out InferUpsample(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto f = c.params<UpsampleParams>().factor;
  if (f == 0) {
    return Fail(GraphError::kParams, c, "a factor of at least one");
  }
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.ne(0) <= std::numeric_limits<std::uint64_t>::max() / f &&
                    x.ne(1) <= std::numeric_limits<std::uint64_t>::max() / f,
                c, "an upsampled shape past 64 bits"));
  return FloatResult(S(x.ne(0) * f, x.ne(1) * f, x.ne(2), x.ne(3)), FloatOf(x));
}

// Media's 1-D convolutions (op.h): x [T, IC, N], a kernel whose second
// axis is the group's input (kConv1d) or output (kConvTranspose1d) channels.
Out InferConv1d(const Ctx& c) {
  for (std::size_t i = 0; i < 3; ++i) LLMP_TRY(FloatSrc(c, i));
  const auto p = c.params<Conv1dParams>();
  const TensorDesc& w = *c.src(0);
  const TensorDesc& x = *c.src(1);
  if (p.stride == 0 || p.dilation == 0 || p.groups == 0) {
    return Fail(GraphError::kParams, c, "stride, dilation and groups at least one");
  }
  const std::uint64_t k = w.ne(0);
  const std::uint64_t ic = x.ne(1);
  const std::uint64_t oc = w.ne(2);
  LLMP_TRY(Want(
      w.ne(3) == 1 && x.ne(3) == 1 && k > 0 && ic % p.groups == 0 && oc % p.groups == 0 &&
          w.ne(1) * p.groups == ic,
      c,
      std::format("kernel {} over {} in {} groups", Text(w.shape()), Text(x.shape()), p.groups)));
  const std::uint64_t span = (std::uint64_t{p.dilation} * (k - 1)) + 1;
  const std::uint64_t padded = x.ne(0) + (2ULL * p.padding);
  LLMP_TRY(Want(padded >= span, c, "the kernel is wider than the padded input"));
  if (const TensorDesc* bias = c.src(2); bias != nullptr) {
    LLMP_TRY(Want(bias->shape().ne == S(oc).ne, c, "a bias per output channel"));
  }
  return FloatResult(S(((padded - span) / p.stride) + 1, oc, x.ne(2)), Encoding::kF32);
}

Out InferConvTranspose1d(const Ctx& c) {
  for (std::size_t i = 0; i < 3; ++i) LLMP_TRY(FloatSrc(c, i));
  const auto p = c.params<ConvTranspose1dParams>();
  const TensorDesc& w = *c.src(0);
  const TensorDesc& x = *c.src(1);
  if (p.stride == 0 || p.dilation == 0 || p.groups == 0) {
    return Fail(GraphError::kParams, c, "stride, dilation and groups at least one");
  }
  if (p.output_padding >= std::max(p.stride, p.dilation)) {
    return Fail(GraphError::kParams, c, "output padding below the stride or the dilation");
  }
  const std::uint64_t k = w.ne(0);
  const std::uint64_t ic = x.ne(1);
  const std::uint64_t oc = w.ne(1) * p.groups;
  LLMP_TRY(Want(
      w.ne(3) == 1 && x.ne(3) == 1 && k > 0 && x.ne(0) > 0 && w.ne(2) == ic && ic % p.groups == 0,
      c,
      std::format("kernel {} over {} in {} groups", Text(w.shape()), Text(x.shape()), p.groups)));
  // (T - 1) s + d (K - 1) + op + 1 - 2p, in 64 bits from 32-bit parameters.
  const std::uint64_t full =
      ((x.ne(0) - 1) * p.stride) + (std::uint64_t{p.dilation} * (k - 1)) + p.output_padding + 1;
  LLMP_TRY(Want(full > 2ULL * p.padding, c, "the padding crops the whole output"));
  if (const TensorDesc* bias = c.src(2); bias != nullptr) {
    LLMP_TRY(Want(bias->shape().ne == S(oc).ne, c, "a bias per output channel"));
  }
  return FloatResult(S(full - (2ULL * p.padding), oc, x.ne(2)), Encoding::kF32);
}

Out InferPad(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto p = c.params<PadParams>();
  const TensorDesc& x = *c.src(0);
  std::array<std::uint64_t, 4> ne{};
  for (std::size_t d = 0; d < 4; ++d) {
    if (p.mode == PadMode::kReflect && (p.lo.at(d) >= x.ne(d) || p.hi.at(d) >= x.ne(d)) &&
        (p.lo.at(d) != 0 || p.hi.at(d) != 0)) {
      return Fail(
          GraphError::kShape, c,
          std::format("a reflection of {} past axis {}'s {} values", p.lo.at(d), d, x.ne(d)));
    }
    ne.at(d) = x.ne(d) + p.lo.at(d) + p.hi.at(d);
  }
  return FloatResult(S(ne[0], ne[1], ne[2], ne[3]), FloatOf(x));
}

std::expected<void, VerifyError> ValidateHc(const Ctx& c) {
  const auto p = c.params<HcParams>();
  LLMP_TRY(Zero(c, 2, 2));
  if (static_cast<std::uint8_t>(p.mix) > 1 || static_cast<std::uint8_t>(p.fold) > 1 ||
      p.streams == 0 || !Finite(p.eps) || !Finite(p.scale)) {
    return Fail(GraphError::kParams, c, "known kinds, streams, finite eps and scale");
  }
  return {};
}
Out InferHcPre(const Ctx& c) {
  LLMP_TRY(ValidateHc(c));
  const auto p = c.params<HcParams>();
  const std::uint64_t hc = p.streams;

  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  const TensorDesc& x = *c.src(0);
  const TensorDesc& w = *c.src(1);
  const std::uint64_t t = x.ne(2);
  LLMP_TRY(Want(x.ne(1) == hc && x.ne(3) == 1, c, "x is [width, streams, tokens]"));
  if (p.fold == HcFold::kWeights) {
    LLMP_TRY(Want(w.shape().ne == S(hc, t).ne, c, "a weight per stream and token"));
  } else {
    LLMP_TRY(Want(w.shape().ne == x.shape().ne, c, "a gate per value"));
  }
  return FloatResult(S(x.ne(0), t), Encoding::kF32);
}
Out InferHcPost(const Ctx& c) {
  LLMP_TRY(ValidateHc(c));
  const auto p = c.params<HcParams>();
  const std::uint64_t hc = p.streams;

  for (std::size_t i = 0; i < 4; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const TensorDesc& y = *c.src(0);
  const TensorDesc& x = *c.src(1);
  const TensorDesc& post = *c.src(2);
  const std::uint64_t w = y.ne(0);
  const std::uint64_t t = y.ne(1);
  LLMP_TRY(Want(
      y.ne(2) == 1 && y.ne(3) == 1 && x.shape().ne == S(w, hc, t).ne &&
          post.shape().ne == S(hc, t).ne,
      c, std::format("y {}, x {}, post {}", Text(y.shape()), Text(x.shape()), Text(post.shape()))));
  if (const TensorDesc* comb = c.src(3); comb != nullptr) {
    LLMP_TRY(Want(comb->shape().ne == S(hc, hc, t).ne, c, "comb is [hc, hc, tokens]"));
  }
  return FloatResult(S(w, hc, t), Encoding::kF32);
}
Out InferHcMix(const Ctx& c) {
  LLMP_TRY(ValidateHc(c));
  const auto p = c.params<HcParams>();
  const std::uint64_t hc = p.streams;

  for (std::size_t i = 0; i < 3; ++i) {
    LLMP_TRY(FloatSrc(c, i));
  }
  const TensorDesc& mixes = *c.src(0);
  const TensorDesc& scale = *c.src(1);
  const TensorDesc& base = *c.src(2);
  const std::uint64_t m = mixes.ne(0);
  const std::uint64_t t = mixes.ne(1);
  std::uint64_t off = p.mix_offset;
  std::uint64_t sc_idx = p.scale_index;
  if (p.mix == HcMixKind::kSinkhorn) {
    if (off == 0) off = (m == hc * hc) ? 0 : 2 * hc;
    if (sc_idx == 0) sc_idx = (scale.ne(0) == 1) ? 0 : 2;
  }
  const std::uint64_t need_m = off + (p.mix == HcMixKind::kSinkhorn ? hc * hc : 2 * hc);
  const std::uint64_t need_sc = sc_idx + (p.mix == HcMixKind::kSinkhorn ? 1 : 2);
  LLMP_TRY(Want(mixes.shape().ne == S(m, t).ne && m >= need_m &&
                    Elements(scale.shape()) == scale.ne(0) && scale.ne(0) >= need_sc &&
                    base.shape().ne == S(m).ne,
                c,
                std::format("mixes {}, scale {}, base {} for {} streams", Text(mixes.shape()),
                            Text(scale.shape()), Text(base.shape()), hc)));
  if (p.mix == HcMixKind::kSinkhorn) {
    if (p.iterations == 0) {
      return Fail(GraphError::kParams, c, "Sinkhorn needs iterations");
    }
    return FloatResult(S(hc, hc, t), Encoding::kF32);
  }
  return FloatResult(S(hc, 2, t), Encoding::kF32);
}

Out InferSample(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  const auto p = c.params<SampleParams>();
  LLMP_TRY(Zero(c, 1, 3));
  const TensorDesc& logits = *c.src(0);
  const TensorDesc* keys = c.src(1);
  if (p.kind == SampleKind::kRows) {
    // Each row's parameters and key in, each row's record out (sampling.h).
    const TensorDesc* rows = keys;
    if (rows == nullptr) {
      return Fail(GraphError::kArity, c, "the rows kind takes its rows' parameters");
    }
    LLMP_TRY(Want(logits.ne(2) == 1 && logits.ne(3) == 1, c, "logits are [vocabulary, rows]"));
    if (rows->format.encoding != Encoding::kI32 || rows->format.layout != format::Layout::kDense) {
      return Fail(GraphError::kFormat, c, "row parameters are I32");
    }
    LLMP_TRY(Want(rows->shape().ne == S(kSampleRowWords, logits.ne(1)).ne, c,
                  "row parameters are [12, rows]"));
    return One(Fresh(S(kSampleRecordWords, logits.ne(1)), Encoding::kI32), false);
  }
  if (static_cast<std::uint8_t>(p.kind) > 1 || !Finite(p.temperature) || p.temperature < 0.0f ||
      !Finite(p.top_p) || p.top_p <= 0.0f || p.top_p > 1.0f || !Finite(p.min_p) || p.min_p < 0.0f ||
      p.min_p > 1.0f) {
    return Fail(GraphError::kParams, c, "sampling parameters out of range");
  }
  if ((p.kind == SampleKind::kSeeded) != (keys != nullptr)) {
    return Fail(GraphError::kArity, c, "keys are the seeded kind's, only");
  }
  LLMP_TRY(Want(logits.ne(2) == 1 && logits.ne(3) == 1, c, "logits are [vocabulary, rows]"));
  if (keys != nullptr) {
    if (keys->format.encoding != Encoding::kI64 || keys->format.layout != format::Layout::kDense) {
      return Fail(GraphError::kFormat, c, "keys are I64");
    }
    LLMP_TRY(Want(keys->shape().ne == S(3, logits.ne(1)).ne, c, "keys are [3, rows]"));
  }
  return One(Fresh(S(logits.ne(1)), Encoding::kI32), false);
}
std::expected<void, VerifyError> ValidateCollective(const Ctx& c) {
  const auto p = c.params<CollectiveParams>();
  LLMP_TRY(Zero(c, 9, 3));
  if (p.dim >= 4) {
    return Fail(GraphError::kParams, c, "dim past 3");
  }
  return {};
}
Out InferRecv(const Ctx& c) {
  LLMP_TRY(ValidateCollective(c));

  const TensorDesc* r = c.req(0);
  if (r == nullptr || r->format.layout != format::Layout::kDense || !format::Validate(r->format)) {
    return Fail(GraphError::kArity, c, "a receive needs its dense format");
  }
  return One(Fresh(r->shape(), r->format.encoding), false);
}
Out InferSend(const Ctx& c) {
  LLMP_TRY(ValidateCollective(c));

  LLMP_TRY(Readable(c, 0));
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.format.layout == format::Layout::kDense, c, "moves dense tensors"));
  return Inferred{};
}
Out InferAllGather(const Ctx& c) {
  LLMP_TRY(ValidateCollective(c));
  const auto p = c.params<CollectiveParams>();

  LLMP_TRY(Readable(c, 0));
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.format.layout == format::Layout::kDense, c, "moves dense tensors"));

  const TensorDesc* r = c.req(0);
  if (r == nullptr) {
    return Fail(GraphError::kArity, c, "a gather needs its shape");
  }
  bool ok = r->ne(p.dim) % x.ne(p.dim) == 0;
  for (std::size_t d = 0; d < 4; ++d) {
    ok = ok && (d == p.dim || r->ne(d) == x.ne(d));
  }
  LLMP_TRY(Want(ok, c, "gathers along dim a multiple of x"));
  return One(Fresh(ShapeOf({r->ne(0), r->ne(1), r->ne(2), r->ne(3)}), x.format.encoding), false);
}
Out InferCollectiveCopy(const Ctx& c) {
  LLMP_TRY(ValidateCollective(c));

  LLMP_TRY(Readable(c, 0));
  const TensorDesc& x = *c.src(0);
  LLMP_TRY(Want(x.format.layout == format::Layout::kDense, c, "moves dense tensors"));

  return One(Fresh(x.shape(), x.format.encoding), false);
}

// The byte offsets InferFused's flag and reserved-byte checks name.
static_assert(offsetof(ProductParams, reserved) == 2 && offsetof(HcParams, reserved) == 2);
static_assert(offsetof(GluParams, swapped) == 1 && offsetof(GluParams, arithmetic) == 2 &&
              offsetof(GluParams, reserved) == 3 && offsetof(MoeExpertsParams, glu) == 0 &&
              offsetof(MoeExpertsParams, scale_input) == 16 &&
              offsetof(MoeExpertsParams, ungated_relu2) == 17 &&
              offsetof(MoeExpertsParams, stacked_gate_up) == 18 &&
              offsetof(MoeExpertsParams, expert_scales) == 19);
static_assert(offsetof(RouteParams, normalize) == 1 && offsetof(RouteParams, n_group) == 2 &&
              offsetof(RouteParams, topk_group) == 3);
static_assert(offsetof(AttnParams, sinks) == 16 && offsetof(AttnParams, sparse_any) == 18 &&
              offsetof(AttnParams, tf32) == 19 && offsetof(OwnerAttnParams, attn) == 0 &&
              offsetof(BlockSparseAttnParams, attn) == 0);
static_assert(offsetof(SpatialNormParams, silu) == 8 && offsetof(SpatialNormParams, reserved) == 9);
static_assert(offsetof(GroupNormParams, silu) == 8 && offsetof(GroupNormParams, reserved) == 9);
static_assert(offsetof(RopeSectionsParams, sections) == 9 &&
              offsetof(RopeSectionsParams, reserved) == 10);

// Parameter layout checks run before any decomposition reads boolean fields.
using Checked = std::expected<void, VerifyError>;
Checked ValidateNone(const Ctx& /*c*/) { return {}; }
Checked ValidateRope(const Ctx& c) { return CheckRope(c, c.params<RopeParams>(), 0); }
Checked ValidateNormRope(const Ctx& c) { return CheckRope(c, c.params<NormRopeParams>().rope, 4); }
Checked ValidatePoolRope(const Ctx& c) { return CheckRope(c, c.params<BlockPoolParams>().rope, 8); }
Checked ValidateAttention(const Ctx& c) {
  LLMP_TRY(Bool(c, 16));
  LLMP_TRY(Bool(c, 18));
  return Bool(c, 19);
}
Checked ValidateCompressor(const Ctx& c) {
  LLMP_TRY(Bool(c, 4));
  return Zero(c, 5, 3);
}
Checked ValidateHcFold(const Ctx& c) {
  LLMP_TRY(Bool(c, 4));
  LLMP_TRY(Bool(c, 5));
  LLMP_TRY(Zero(c, 6, 2));
  return NormEps(c, c.params<HcFoldParams>().eps);
}
Checked ValidateQ8Prepare(const Ctx& c) {
  const auto p = c.params<Q8PrepareParams>();
  if (p.layout != Q8PrepareLayout::kQ1BitTransposed && p.layout != Q8PrepareLayout::kPq2Stride4) {
    return Fail(GraphError::kParams, c, "unknown Q8 prepare layout");
  }
  return {};
}
Checked ValidateNormPrepare(const Ctx& c) {
  LLMP_TRY(Bool(c, 4));
  LLMP_TRY(Bool(c, 5));
  LLMP_TRY(Zero(c, 6, 2));
  const auto p = c.params<NormPrepareParams>();
  if (p.norm_bf16 && !p.emit_norm) {
    return Fail(GraphError::kParams, c, "norm_bf16 requires emit_norm");
  }
  return NormEps(c, p.eps);
}
Checked ValidateGdnStep(const Ctx& c) {
  LLMP_TRY(Bool(c, 0));
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Bool(c, 2));
  LLMP_TRY(Zero(c, 3, 1));
  const auto p = c.params<GdnStepParams>();
  if (p.state_only && !p.write) {
    return Fail(GraphError::kParams, c, "state_only requires write");
  }
  return {};
}
Checked ValidatePleMix(const Ctx& c) {
  const auto p = c.params<PleMixParams>();
  if (!(p.eps > 0.0f) || !Finite(p.eps)) {
    return Fail(GraphError::kParams, c, "positive finite eps");
  }
  if (p.conv < 2 || p.dil < 1) {
    return Fail(GraphError::kParams, c, "conv taps >= 2 and positive dilation");
  }
  if (p.owners == 0 || p.owners > kPleOwnersMax || c.count() != 8 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "a history for each PLE owner");
  }
  return {};
}
// The owner cohorts: an owner's history or state a source, within
// kGdnOwnersMax, the convolution's parameters kGdnConv's.
Checked ValidateGdnOwnersConv(const Ctx& c) {
  LLMP_TRY(Bool(c, 20));
  LLMP_TRY(Zero(c, 21, 3));
  const auto p = c.params<GdnOwnersConvParams>();
  if (!(p.conv.eps > 0.0f) || !Finite(p.conv.eps) || !Finite(p.conv.scale)) {
    return Fail(GraphError::kParams, c, "positive finite eps and finite scale");
  }
  if (p.owners == 0 || p.owners > kGdnOwnersMax || c.count() != 3 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "a history for each of its owners");
  }
  if (p.read_only ? (c.src(2) != nullptr) : (c.src(2) == nullptr)) {
    return Fail(GraphError::kArity, c, "source 2 (idx) present iff !read_only");
  }
  for (std::size_t o = 0; o < p.owners; ++o) {
    if (c.src(3 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "a history for each of its owners");
    }
  }
  return {};
}
Checked ValidateMlaKvPrep(const Ctx& c) {
  LLMP_TRY(Bool(c, 41));
  LLMP_TRY(Zero(c, 42, 2));
  const auto p = c.params<MlaKvPrepParams>();
  if (p.kv_lora_rank == 0 || (p.qk_rope_dim % 2 != 0)) {
    return Fail(GraphError::kParams, c, "positive kv_lora_rank and even qk_rope_dim");
  }
  if (!(p.eps > 0.0f) || !Finite(p.eps) || !(p.rope_base > 0.0f) || !Finite(p.rope_base) ||
      !(p.rope_scale > 0.0f) || !Finite(p.rope_scale) || !Finite(p.ext_factor) ||
      p.ext_factor < 0.0f || !(p.attn_factor > 0.0f) || !Finite(p.attn_factor) ||
      !Finite(p.beta_fast) || !Finite(p.beta_slow)) {
    return Fail(GraphError::kParams, c, "valid MLA KV prep norm and RoPE parameters");
  }
  if (p.rope_mode != RopeMode::kNormal && p.rope_mode != RopeMode::kNeox) {
    return Fail(GraphError::kParams, c, "normal or NeoX RoPE mode");
  }
  if (c.count() < 5 || (c.count() - 3) % 2 != 0 || (c.count() - 3) / 2 > kMlaKvPrepOwnersMax) {
    return Fail(GraphError::kArity, c, "cache and store indices for 1 to 4 owners");
  }
  for (std::size_t i = 0; i < c.count(); ++i) {
    if (c.src(i) == nullptr) {
      return Fail(GraphError::kArity, c, "every MLA KV prep operand must be present");
    }
  }
  return {};
}
Checked ValidateIndexerSparseMask(const Ctx& c) {
  const auto p = c.params<IndexerSparseMaskParams>();
  if (p.ratio == 0 || p.read == 0 || p.read_groups == 0 || p.select_tail > 1) {
    return Fail(GraphError::kParams, c,
                "positive ratio, read, read_groups and select_tail in {0, 1}");
  }
  if (p.select_tail != 0 && p.ratio < 2) {
    return Fail(GraphError::kParams, c, "select_tail requires ratio >= 2");
  }
  const std::size_t expected = p.select_tail != 0 ? 4 : 3;
  if (c.count() != expected) {
    return Fail(GraphError::kArity, c, "expected 3 operands (4 with select_tail)");
  }
  for (std::size_t i = 0; i < expected; ++i) {
    if (c.src(i) == nullptr) {
      return Fail(GraphError::kArity, c, "every indexer sparse mask operand must be present");
    }
  }
  return {};
}
Checked ValidateGdnOwnersStep(const Ctx& c) {
  LLMP_TRY(Bool(c, 12));
  LLMP_TRY(Bool(c, 13));
  LLMP_TRY(Zero(c, 14, 2));
  const auto p = c.params<GdnOwnersStepParams>();
  if (p.k_heads == 0 || p.head == 0) {
    return Fail(GraphError::kParams, c, "positive key heads and head size");
  }
  if (p.owners == 0 || p.owners > kGdnOwnersMax || c.count() != 4 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "a state for each of its owners");
  }
  if (p.read_only ? (c.src(3) != nullptr) : (c.src(3) == nullptr)) {
    return Fail(GraphError::kArity, c, "source 3 (idx) present iff !read_only");
  }
  for (std::size_t o = 0; o < p.owners; ++o) {
    if (c.src(4 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "a state for each of its owners");
    }
  }
  return {};
}
Checked ValidateGdnOwnersCommitHist(const Ctx& c) {
  const auto p = c.params<GdnOwnersCommitHistParams>();
  if (p.owners == 0 || p.owners > kGdnOwnersCommitHistMax || p.max_rows == 0 || p.taps == 0) {
    return Fail(GraphError::kParams, c, "positive owners, max_rows and taps");
  }
  if (c.count() != 1 + (2 * std::size_t{p.owners})) {
    return Fail(GraphError::kArity, c, "positions and (history, qkv) for each owner");
  }
  for (std::size_t i = 0; i < c.count(); ++i) {
    if (c.src(i) == nullptr) {
      return Fail(GraphError::kArity, c, "every GDN commit history operand must be present");
    }
  }
  return {};
}
Out InferGdnOwnersCommitHist(const Ctx& c) {
  const auto p = c.params<GdnOwnersCommitHistParams>();
  const TensorDesc& pos = *c.src(0);
  if (pos.format.encoding != format::Encoding::kI32 || pos.ne(1) != 1 || pos.ne(2) != 1 ||
      pos.ne(3) != 1) {
    return Fail(GraphError::kShape, c, "I32 1-D positions tensor");
  }
  const std::uint64_t need_pos = (std::uint64_t{p.first_owner} + p.owners) * p.max_rows;
  if (pos.ne(0) < need_pos) {
    return Fail(GraphError::kShape, c, "positions shorter than owners * max_rows");
  }
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    LLMP_TRY(Writable(c, 1 + (2 * o)));
    const TensorDesc& h = *c.src(1 + (2 * o));
    const TensorDesc& qkv = *c.src(2 + (2 * o));
    if (h.format.encoding != format::Encoding::kF32 ||
        qkv.format.encoding != format::Encoding::kF32 || qkv.ne(1) != p.max_rows ||
        qkv.ne(2) != 1 || qkv.ne(3) != 1 || h.ne(0) != qkv.ne(0) * p.taps) {
      return Fail(GraphError::kShape, c, "matching F32 history and qkv rows");
    }
  }
  return One(Fresh(S(1), Encoding::kF32), true);
}
Checked ValidateGdnOwnersCommitStep(const Ctx& c) {
  LLMP_TRY(Bool(c, 20));
  LLMP_TRY(Zero(c, 21, 3));
  const auto p = c.params<GdnOwnersCommitStepParams>();
  if (p.owners == 0 || p.owners > kGdnOwnersCommitStepMax || p.k_heads == 0 || p.head == 0 ||
      p.max_rows == 0) {
    return Fail(GraphError::kParams, c, "positive owners, k_heads, head and max_rows");
  }
  if (c.count() != 1 + (4 * std::size_t{p.owners})) {
    return Fail(GraphError::kArity, c, "positions and (state, conv, gate, beta) for each owner");
  }
  for (std::size_t i = 0; i < c.count(); ++i) {
    if (c.src(i) == nullptr) {
      return Fail(GraphError::kArity, c, "every GDN commit step operand must be present");
    }
  }
  return {};
}
Out InferGdnOwnersCommitStep(const Ctx& c) {
  const auto p = c.params<GdnOwnersCommitStepParams>();
  const TensorDesc& pos = *c.src(0);
  if (pos.format.encoding != format::Encoding::kI32 || pos.ne(1) != 1 || pos.ne(2) != 1 ||
      pos.ne(3) != 1) {
    return Fail(GraphError::kShape, c, "I32 1-D positions tensor");
  }
  const std::uint64_t need_pos = (std::uint64_t{p.first_owner} + p.owners) * p.max_rows;
  if (pos.ne(0) < need_pos) {
    return Fail(GraphError::kShape, c, "positions shorter than owners * max_rows");
  }
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    LLMP_TRY(Writable(c, 1 + (4 * o)));
    const TensorDesc& conv = *c.src(2 + (4 * o));
    const TensorDesc& gate = *c.src(3 + (4 * o));
    const TensorDesc& beta = *c.src(4 + (4 * o));
    const std::uint64_t hv = beta.ne(0);
    if (conv.format.encoding != format::Encoding::kF32 ||
        gate.format.encoding != format::Encoding::kF32 ||
        beta.format.encoding != format::Encoding::kF32 || hv == 0 || hv % p.k_heads != 0 ||
        conv.ne(0) != ((2 * std::uint64_t{p.k_heads}) + hv) * p.head || conv.ne(1) != p.max_rows ||
        conv.ne(2) != 1 || conv.ne(3) != 1 ||
        (gate.ne(0) != hv && gate.ne(0) != std::uint64_t{p.head} * hv) ||
        gate.ne(1) != p.max_rows || gate.ne(2) != 1 || gate.ne(3) != 1 ||
        beta.ne(1) != p.max_rows || beta.ne(2) != 1 || beta.ne(3) != 1) {
      return Fail(GraphError::kShape, c, "matching F32 conv, gate and beta commit rows");
    }
  }
  return One(Fresh(S(1), Encoding::kF32), true);
}
Checked ValidateScaledUnary(const Ctx& c) { return Zero(c, 5, 3); }
Checked ValidateProduct(const Ctx& c) { return CheckProduct(c, *c.src(0)); }
Checked ValidateHcCombine(const Ctx& c) {
  LLMP_TRY(Zero(c, 2, 2));
  const auto p = c.params<HcParams>();
  if (static_cast<std::uint8_t>(p.mix) > 1 || static_cast<std::uint8_t>(p.fold) > 1 ||
      !Finite(p.eps) || !Finite(p.scale)) {
    return Fail(GraphError::kParams, c, "known kinds, finite eps and scale");
  }
  return {};
}
Checked ValidateGdnChunk(const Ctx& c) {
  LLMP_TRY(Bool(c, 16));
  LLMP_TRY(Zero(c, 18, 2));
  const auto p = c.params<GdnChunkParams>();
  if (p.gate > 2 || (p.gate != 0 && (!(p.norm_eps >= 0.0f) || !Finite(p.norm_eps))) ||
      (p.gate == 0 && p.norm_eps != 0.0f)) {
    return Fail(GraphError::kParams, c, "a gate of none, sigmoid or SiLU and its finite norm eps");
  }
  if (!(p.conv.eps > 0.0f) || !Finite(p.conv.eps) || !Finite(p.conv.scale) || p.conv.head == 0 ||
      p.conv.qk_channels == 0 || p.conv.qk_channels % (std::uint64_t{2} * p.conv.head) != 0) {
    return Fail(GraphError::kParams, c,
                "positive finite eps, finite scale and whole q and k heads of a positive size");
  }
  return {};
}
Checked ValidateGdnConv(const Ctx& c) {
  const auto p = c.params<GdnConvParams>();
  if (!(p.eps > 0.0f) || !Finite(p.eps) || !Finite(p.scale)) {
    return Fail(GraphError::kParams, c, "positive finite eps and finite scale");
  }
  return {};
}
Checked ValidateSsmScan(const Ctx& c) {
  LLMP_TRY(Bool(c, 0));
  return Zero(c, 1, 3);
}
Checked ValidateSsmDt(const Ctx& c) {
  LLMP_TRY(Bool(c, 8));
  LLMP_TRY(Zero(c, 9, 3));
  const auto p = c.params<SsmDtParams>();
  if (p.has_clamp && (!Finite(p.dt_min) || !Finite(p.dt_max) || !(p.dt_min <= p.dt_max))) {
    return Fail(GraphError::kParams, c, "finite dt_min <= dt_max when has_clamp");
  }
  return {};
}
Checked ValidateSsmGateNorm(const Ctx& c) {
  const auto p = c.params<SsmGateNormParams>();
  if (!(p.eps >= 0.0f) || !Finite(p.eps) || p.groups == 0) {
    return Fail(GraphError::kParams, c, "non-negative finite eps and positive groups");
  }
  return {};
}
Checked ValidateSsmChunk(const Ctx& c) {
  LLMP_TRY(Bool(c, 20));
  LLMP_TRY(Bool(c, 21));
  LLMP_TRY(Bool(c, 22));
  LLMP_TRY(Zero(c, 23, 1));
  const auto p = c.params<SsmChunkParams>();
  if (p.heads == 0 || p.head_dim == 0 || p.state_size == 0 || p.groups == 0 ||
      p.heads % p.groups != 0 || p.conv < 2) {
    return Fail(GraphError::kParams, c, "valid Mamba2 dimensions and conv >= 2");
  }
  if (p.has_dt_clamp && !p.fused_dt) {
    return Fail(GraphError::kParams, c, "has_dt_clamp requires fused_dt");
  }
  if (p.has_dt_clamp && !(p.dt_min <= p.dt_max)) {
    return Fail(GraphError::kParams, c, "dt_min above dt_max");
  }
  if (p.fused_dt) {
    if (c.count() != 9 || c.src(8) == nullptr) {
      return Fail(GraphError::kArity, c, "9 sources (slot 8 a_head) when fused_dt");
    }
    if ((c.src(7) != nullptr) != p.has_bias) {
      return Fail(GraphError::kArity, c, "conv_bias must match has_bias");
    }
  } else {
    const std::size_t expected = p.has_bias ? 8 : 7;
    if (c.count() != expected || (p.has_bias && c.src(7) == nullptr)) {
      return Fail(GraphError::kArity, c, "7 sources without conv_bias or 8 with conv_bias");
    }
  }
  return {};
}
Checked ValidateSsmOwnersConv(const Ctx& c) {
  LLMP_TRY(Bool(c, 4));
  LLMP_TRY(Zero(c, 5, 3));
  const auto p = c.params<SsmOwnersConvParams>();
  if (p.owners == 0 || p.owners > kSsmOwnersMax || c.count() != 4 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "a history for each of its owners");
  }
  if ((c.src(3) != nullptr) != p.has_bias) {
    return Fail(GraphError::kArity, c, "conv_bias must match has_bias");
  }
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    if (c.src(4 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "every owner history must be present");
    }
  }
  return {};
}
Checked ValidateSsmOwnersScan(const Ctx& c) {
  LLMP_TRY(Bool(c, 20));
  LLMP_TRY(Bool(c, 21));
  LLMP_TRY(Zero(c, 22, 2));
  const auto p = c.params<SsmOwnersScanParams>();
  if (p.heads == 0 || p.head_dim == 0 || p.state_size == 0 || p.groups == 0 ||
      p.heads % p.groups != 0) {
    return Fail(GraphError::kParams, c, "valid Mamba2 dimensions");
  }
  if (p.has_dt_clamp && !p.fused_dt) {
    return Fail(GraphError::kParams, c, "has_dt_clamp requires fused_dt");
  }
  if (p.has_dt_clamp && !(p.dt_min <= p.dt_max)) {
    return Fail(GraphError::kParams, c, "dt_min above dt_max");
  }
  if (p.owners == 0 || p.owners > kSsmOwnersMax || c.count() != 6 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "a state for each of its owners");
  }
  if ((c.src(5) != nullptr) != p.fused_dt) {
    return Fail(GraphError::kArity, c, "a_head must match fused_dt");
  }
  for (std::uint32_t o = 0; o < p.owners; ++o) {
    if (c.src(6 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "every owner state must be present");
    }
  }
  return {};
}
Checked ValidateSplitModulate(const Ctx& c) {
  return NormEps(c, c.params<SplitModulateParams>().eps);
}
Checked ValidateFlag1Reserved2(const Ctx& c) {
  LLMP_TRY(Bool(c, 1));
  return Zero(c, 2, 2);
}
Checked ValidateMatMulGlu(const Ctx& c) {
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Zero(c, 3, 1));
  const auto p = c.params<GluParams>();
  if (p.arithmetic != ProductArithmetic::kImplementation &&
      p.arithmetic != ProductArithmetic::kBf16F32) {
    return Fail(GraphError::kParams, c,
                "mul_mat_glu arithmetic must be implementation or bf16_f32");
  }
  return {};
}
// kMoeExperts: its GLU's flag, scale_input and ungated_relu2, their reserved bytes zero.
Checked ValidateMoeExperts(const Ctx& c) {
  LLMP_TRY(ValidateFlag1Reserved2(c));
  LLMP_TRY(Bool(c, 16));
  LLMP_TRY(Bool(c, 17));
  return Zero(c, 18, 2);
}
Checked ValidateMatMulIdGlu(const Ctx& c) {
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Zero(c, 3, 1));
  LLMP_TRY(Bool(c, 18));
  LLMP_TRY(Bool(c, 19));
  const auto p = c.params<MoeExpertsParams>();
  // Cached decomposition uses independent stand-ins for the two operands.
  // Check their identity here, on the original graph.
  if (p.stacked_gate_up && c.id(0) != c.id(1))
    return Fail(GraphError::kParams, c, "a stacked GLU must use the same expert weight twice");
  if ((p.stacked_gate_up || p.expert_scales) && p.glu.kind != GluKind::kSwiGlu &&
      p.glu.kind != GluKind::kSwiGluClamp)
    return Fail(GraphError::kParams, c, "stacked and scaled expert products require SwiGLU");
  if (p.glu.arithmetic != ProductArithmetic::kImplementation &&
      p.glu.arithmetic != ProductArithmetic::kBlock32Q8SumF32 &&
      p.glu.arithmetic != ProductArithmetic::kBf16F32) {
    return Fail(GraphError::kParams, c,
                "mul_mat_id_glu arithmetic must be implementation, block32_q8_sum_f32 or bf16_f32");
  }
  return Zero(c, 16, 2);
}
Checked ValidateRoutedExperts(const Ctx& c) {
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Zero(c, 3, 1));
  const auto p = c.params<MoeExpertsParams>();
  if (p.glu.arithmetic != ProductArithmetic::kImplementation &&
      p.glu.arithmetic != ProductArithmetic::kMxfp8F32) {
    return Fail(GraphError::kParams, c,
                "routed_experts arithmetic must be implementation or mxfp8_f32");
  }
  return Zero(c, 16, 4);
}
Checked ValidateBlockMix(const Ctx& c) { return NormEps(c, c.params<BlockMixParams>().eps); }
Checked ValidateWriteSlots(const Ctx& c) {
  const auto p = c.params<WriteSlotsParams>();
  if (p.count < 1 || p.count > p.slots.size()) {
    return Fail(GraphError::kParams, c, "write_slots count must be 1..7");
  }
  for (std::size_t i = p.count; i < p.slots.size(); ++i) {
    if (p.slots.at(i) != 0) {
      return Fail(GraphError::kParams, c, "write_slots unused slot bytes must be zero");
    }
  }
  return {};
}
Checked ValidateDualRmsNormConcat(const Ctx& c) { return NormEps(c, c.params<NormParams>().eps); }
Checked ValidateL2Clip(const Ctx& c) {
  const auto p = c.params<L2ClipParams>();
  if (!Finite(p.threshold) || !(p.threshold > 0.0f) || !Finite(p.eps) || p.eps < 0.0f) {
    return Fail(GraphError::kParams, c, "l2_clip requires positive threshold and non-negative eps");
  }
  return {};
}
Out InferLlama4QueryScale(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(Readable(c, 1));
  const auto& q = *c.src(0);
  const auto& pos = *c.src(1);
  LLMP_TRY(Want(q.format.encoding == Encoding::kF32 && q.format.layout == format::Layout::kDense &&
                    pos.format.encoding == Encoding::kI32 &&
                    pos.format.layout == format::Layout::kDense && q.ne(0) > 0 && q.ne(1) > 0 &&
                    q.ne(2) > 0 && q.ne(3) == 1 && pos.ne(0) == q.ne(2) && pos.ne(1) == 1 &&
                    pos.ne(2) == 1 && pos.ne(3) == 1,
                c, "llama4_query_scale requires dense F32 q [D, H, R] and I32 pos [R]"));
  return One(Fresh(q.format.shape, Encoding::kF32), false);
}
Checked ValidateLlama4QueryScale(const Ctx& c) {
  const auto p = c.params<Llama4QueryScaleParams>();
  if (!Finite(p.beta) || p.beta < 0.0f || p.orig_ctx == 0) {
    return Fail(GraphError::kParams, c,
                "llama4_query_scale requires non-negative finite beta and positive orig_ctx");
  }
  return {};
}
Out InferDsaKvStoreFp8Ds(const Ctx& c) {
  LLMP_TRY(Writable(c, 0));
  const auto& cache = *c.src(0);
  const auto& k = *c.src(1);
  const auto& v = *c.src(2);
  const auto& cells = *c.src(3);
  const auto p = c.params<DsaKvStoreParams>();
  LLMP_TRY(Want(cache.format.encoding == Encoding::kF8E4M3 && k.format.encoding == Encoding::kF32 &&
                    v.format.encoding == Encoding::kF32 &&
                    cells.format.encoding == Encoding::kI64 && p.head_dim > 0 &&
                    (p.head_dim % 128U) == 0 && k.ne(0) == p.head_dim && v.ne(0) == p.head_dim &&
                    k.ne(1) == v.ne(1) && cells.ne(0) == k.ne(1) &&
                    cache.ne(0) == (2ULL * p.head_dim) + (4ULL * 2ULL * (p.head_dim / 128U)),
                c, "dsa_kv_store_fp8_ds operand shape or encoding mismatch"));
  return One(Fresh(S(1), Encoding::kF32), true);
}
Checked ValidateDsaKvStoreFp8Ds(const Ctx& c) {
  const auto p = c.params<DsaKvStoreParams>();
  if (p.head_dim == 0 || (p.head_dim % 128U) != 0 || p.head_dim > 512U) {
    return Fail(GraphError::kParams, c,
                "dsa_kv_store_fp8_ds requires head_dim a multiple of 128 in [128, 512]");
  }
  return {};
}
Out InferDsaIndexerStoreFp8(const Ctx& c) {
  LLMP_TRY(Writable(c, 0));
  const auto& cache = *c.src(0);
  const auto& idx_k = *c.src(1);
  const auto& cells = *c.src(2);
  const auto p = c.params<DsaIndexerStoreParams>();
  LLMP_TRY(Want(cache.format.encoding == Encoding::kF8E4M3 &&
                    idx_k.format.encoding == Encoding::kF32 &&
                    cells.format.encoding == Encoding::kI64 && p.index_dim > 0 &&
                    (p.index_dim % 128U) == 0 && idx_k.ne(0) == p.index_dim &&
                    cells.ne(0) == idx_k.ne(1) && cache.ne(0) == std::uint64_t{p.index_dim} + 4ULL,
                c, "dsa_indexer_store_fp8 operand shape or encoding mismatch"));
  return One(Fresh(S(1), Encoding::kF32), true);
}
Checked ValidateDsaIndexerStoreFp8(const Ctx& c) {
  const auto p = c.params<DsaIndexerStoreParams>();
  if (p.index_dim == 0 || (p.index_dim % 128U) != 0) {
    return Fail(GraphError::kParams, c,
                "dsa_indexer_store_fp8 requires index_dim a positive multiple of 128");
  }
  return {};
}
Out InferDsaIndexerSelectFp8(const Ctx& c) {
  const auto& iq = *c.src(0);
  const auto& iw = *c.src(1);
  const auto& cache = *c.src(2);
  const auto& pos = *c.src(3);
  const auto p = c.params<DsaIndexerSelectParams>();
  LLMP_TRY(Want(iq.format.encoding == Encoding::kF32 && iw.format.encoding == Encoding::kF32 &&
                    cache.format.encoding == Encoding::kF8E4M3 &&
                    pos.format.encoding == Encoding::kI32 && p.index_dim > 0 &&
                    (p.index_dim % 128U) == 0 && p.indexer_heads > 0 && p.top_k > 0 &&
                    p.read_cells > 0 && std::uint64_t{p.read_cells} <= cache.ne(1) &&
                    iq.ne(0) == p.index_dim && iq.ne(1) == p.indexer_heads &&
                    iw.ne(0) == p.indexer_heads && iw.ne(1) == iq.ne(2) && pos.ne(0) == iq.ne(2) &&
                    cache.ne(0) == std::uint64_t{p.index_dim} + 4ULL,
                c, "dsa_indexer_select_fp8 operand shape or encoding mismatch"));
  return One(Fresh(ShapeOf({p.top_k, iq.ne(2)}), Encoding::kI32), false);
}
Checked ValidateDsaIndexerSelectFp8(const Ctx& c) {
  const auto p = c.params<DsaIndexerSelectParams>();
  if (p.index_dim == 0 || (p.index_dim % 128U) != 0 || p.indexer_heads == 0 || p.top_k == 0 ||
      p.read_cells == 0) {
    return Fail(
        GraphError::kParams, c,
        "dsa_indexer_select_fp8 requires positive index_dim%128==0, heads, top_k, and read_cells");
  }
  return {};
}
Out InferDsaSparseMqaFp8Ds(const Ctx& c) {
  const auto& q = *c.src(0);
  const auto& cache = *c.src(1);
  const auto& pos = *c.src(2);
  const auto p = c.params<DsaSparseMqaParams>();
  LLMP_TRY(Want(q.format.encoding == Encoding::kF32 && cache.format.encoding == Encoding::kF8E4M3 &&
                    pos.format.encoding == Encoding::kI32 && p.heads > 0 && p.head_dim > 0 &&
                    (p.head_dim % 128U) == 0 && p.head_dim <= 512U && p.read_cells > 0 &&
                    std::uint64_t{p.read_cells} <= cache.ne(1) && q.ne(0) == p.head_dim &&
                    q.ne(1) == p.heads && pos.ne(0) == q.ne(2) &&
                    cache.ne(0) == (2ULL * p.head_dim) + (4ULL * 2ULL * (p.head_dim / 128U)),
                c, "dsa_sparse_mqa_fp8_ds operand shape or encoding mismatch"));
  if (c.count() == 4) {
    const auto& sel = *c.src(3);
    LLMP_TRY(
        Want(sel.format.encoding == Encoding::kI32 && sel.ne(0) == p.top_k && sel.ne(1) == q.ne(2),
             c, "dsa_sparse_mqa_fp8_ds selected_indices shape or encoding mismatch"));
  }
  return One(Fresh(q.format.shape, Encoding::kF32), false);
}
Checked ValidateDsaSparseMqaFp8Ds(const Ctx& c) {
  const auto p = c.params<DsaSparseMqaParams>();
  if (p.heads == 0 || p.head_dim == 0 || (p.head_dim % 128U) != 0 || p.head_dim > 512U ||
      p.read_cells == 0) {
    return Fail(GraphError::kParams, c,
                "dsa_sparse_mqa_fp8_ds requires heads > 0, read_cells > 0, and head_dim%128==0 "
                "in [128, 512]");
  }
  if (c.count() == 4 && p.top_k == 0) {
    return Fail(GraphError::kParams, c,
                "dsa_sparse_mqa_fp8_ds with selected_indices requires top_k > 0");
  }
  return {};
}
Out InferGdpRecurrenceF32(const Ctx& c) {
  const auto& conv = *c.src(0);
  const auto& gate = *c.src(1);
  const auto& beta = *c.src(2);
  const auto& state = *c.src(3);
  const auto p = c.params<GdpRecurrenceParams>();
  const std::uint64_t ch = (std::uint64_t{p.k_heads} * (1ULL + p.householder) * p.k_head_dim) +
                           (std::uint64_t{p.v_heads} * p.householder * p.v_head_dim);
  const std::uint64_t rows = conv.ne(1);
  const std::uint64_t out_elems = (std::uint64_t{p.v_head_dim} * p.v_heads * rows) +
                                  (std::uint64_t{p.k_head_dim} * p.v_head_dim * p.v_heads);
  LLMP_TRY(Want(
      conv.format.encoding == Encoding::kF32 && gate.format.encoding == Encoding::kF32 &&
          beta.format.encoding == Encoding::kF32 && state.format.encoding == Encoding::kF32 &&
          p.k_heads > 0 && p.v_heads > 0 && (p.v_heads % p.k_heads) == 0 && p.k_head_dim > 0 &&
          p.v_head_dim > 0 && p.householder > 0 && conv.ne(0) == ch && rows > 0 &&
          conv.ne(2) == 1 && conv.ne(3) == 1 &&
          gate.ne(0) * gate.ne(1) * gate.ne(2) == std::uint64_t{p.v_heads} * rows &&
          gate.ne(3) == 1 &&
          beta.ne(0) * beta.ne(1) * beta.ne(2) == std::uint64_t{p.v_heads} * p.householder * rows &&
          beta.ne(3) == 1 && state.ne(0) == p.k_head_dim && state.ne(1) == p.v_head_dim &&
          state.ne(2) == p.v_heads && state.ne(3) == 1,
      c, "gdp_recurrence_f32 operand shape or encoding mismatch"));
  return One(Fresh(S(out_elems), Encoding::kF32), false);
}
Checked ValidateGdpRecurrenceF32(const Ctx& c) {
  const auto p = c.params<GdpRecurrenceParams>();
  if (p.k_heads == 0 || p.v_heads == 0 || (p.v_heads % p.k_heads) != 0 || p.k_head_dim == 0 ||
      p.v_head_dim == 0 || p.householder == 0 || p.grouped > 1U) {
    return Fail(GraphError::kParams, c,
                "gdp_recurrence_f32 requires valid head geometry and grouped in {0, 1}");
  }
  const std::uint64_t smem =
      std::uint64_t{p.k_head_dim} * std::uint64_t{p.v_head_dim} * sizeof(float);
  if (smem > kGdpRecurrenceMaxSmemBytes) {
    return Fail(GraphError::kParams, c,
                "gdp_recurrence_f32 requires dk * dv * 4 <= 48 KiB shared memory");
  }
  return {};
}
Checked ValidateShortConv(const Ctx& c) {
  LLMP_TRY(Bool(c, 9));
  LLMP_TRY(Zero(c, 10, 2));
  const auto p = c.params<ShortConvParams>();
  if (!Finite(p.scale)) {
    return Fail(GraphError::kParams, c, "short_conv requires finite scale");
  }
  if (p.owners == 0 || p.owners > kShortConvOwnersMax || c.count() != 5 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "short_conv requires 1..6 owner histories");
  }
  for (std::size_t o = 0; o < p.owners; ++o) {
    if (c.src(5 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "short_conv owner history must be present");
    }
  }
  return {};
}
Checked ValidateGatedShortConv(const Ctx& c) {
  LLMP_TRY(Bool(c, 1));
  LLMP_TRY(Zero(c, 2, 2));
  const auto p = c.params<GatedShortConvParams>();
  if (p.owners == 0 || p.owners > kGatedShortConvOwnersMax ||
      c.count() != 3 + std::size_t{p.owners}) {
    return Fail(GraphError::kArity, c, "gated_short_conv requires 1..6 owner histories");
  }
  for (std::size_t o = 0; o < p.owners; ++o) {
    if (c.src(3 + o) == nullptr) {
      return Fail(GraphError::kArity, c, "gated_short_conv owner history must be present");
    }
  }
  return {};
}
Checked ValidateClampedRelu2(const Ctx& c) {
  const auto p = c.params<ClampedRelu2Params>();
  if (!Finite(p.clamp_scale) || p.clamp_scale < 0.0f) {
    return Fail(GraphError::kParams, c, "clamped_relu2 requires finite clamp_scale >= 0");
  }
  return {};
}
Checked ValidateWideReadNorm(const Ctx& c) {
  LLMP_TRY(Bool(c, 4));
  LLMP_TRY(Zero(c, 5, 3));
  const auto p = c.params<WideReadNormParams>();
  if (!Finite(p.eps) || p.eps <= 0.0f) {
    return Fail(GraphError::kParams, c, "wide_read_norm requires finite eps > 0");
  }
  const std::size_t want = p.dual != 0 ? 5U : 3U;
  if (c.count() != want) {
    return Fail(GraphError::kArity, c, "wide_read_norm source count must match dual flag");
  }
  for (std::size_t i = 0; i < want; ++i) {
    if (c.src(i) == nullptr) {
      return Fail(GraphError::kArity, c, "wide_read_norm source must be present");
    }
  }
  return {};
}
Checked ValidateWideWrite(const Ctx& c) {
  const auto p = c.params<WideWriteParams>();
  if (!Finite(p.max_forget) || p.max_forget < 0.0f || p.max_forget > 1.0f) {
    return Fail(GraphError::kParams, c, "wide_write requires finite max_forget in [0, 1]");
  }
  return {};
}
Checked ValidateDynamicConv(const Ctx& c) {
  const auto p = c.params<DynamicConvParams>();
  if (p.side > 1 || p.taps == 0 || p.group == 0 || p.seg_rows == 0) {
    return Fail(GraphError::kParams, c,
                "dynamic_conv requires side <= 1 and positive taps, group, seg_rows");
  }
  return {};
}
Checked ValidateBiasedAttention(const Ctx& c) {
  const float scale = c.params<BiasedAttnParams>().scale;
  if (!Finite(scale) || !(scale > 0.0f)) {
    return Fail(GraphError::kParams, c, "biased_attention scale must be finite and positive");
  }
  return {};
}
Checked ValidateOwnerBiasedAttention(const Ctx& c) {
  const auto p = c.params<OwnerBiasedAttnParams>();
  if (!Finite(p.scale) || !(p.scale > 0.0f) || p.owners < 2 || p.owners > kOwnerBiasedAttnMax) {
    return Fail(GraphError::kParams, c,
                "owner_biased_attention requires finite positive scale and 2..4 owners");
  }
  return {};
}
Checked ValidateStatelessAttention(const Ctx& c) {
  LLMP_TRY(Bool(c, 12));
  LLMP_TRY(Zero(c, 13, 3));
  const auto p = c.params<StatelessAttnParams>();
  if (!Finite(p.scale) || !(p.scale > 0.0f) || !Finite(p.softcap) || p.softcap < 0.0f) {
    return Fail(GraphError::kParams, c,
                "stateless_attention requires finite positive scale and non-negative softcap");
  }
  return {};
}
Out InferStatelessAttention(const Ctx& c) {
  LLMP_TRY(FloatSrc(c, 0));
  LLMP_TRY(FloatSrc(c, 1));
  LLMP_TRY(FloatSrc(c, 2));
  LLMP_TRY(Readable(c, 3));
  const auto& q = *c.src(0);
  const auto& k = *c.src(1);
  const auto& v = *c.src(2);
  const auto& bounds = *c.src(3);
  const auto dense_f32 = [](const TensorDesc& t) {
    return t.format.encoding == Encoding::kF32 && t.format.layout == format::Layout::kDense &&
           t.ne(3) == 1;
  };
  LLMP_TRY(Want(dense_f32(q) && dense_f32(k) && dense_f32(v) &&
                    bounds.format.encoding == Encoding::kI32 &&
                    bounds.format.layout == format::Layout::kDense && bounds.ne(0) == 2 &&
                    bounds.ne(1) == q.ne(2) && bounds.ne(2) == 1 && bounds.ne(3) == 1 &&
                    q.ne(0) > 0 && q.ne(1) > 0 && q.ne(2) > 0 && k.ne(0) == q.ne(0) &&
                    k.ne(1) > 0 && q.ne(1) % k.ne(1) == 0 && k.ne(2) == q.ne(2) && v.ne(0) > 0 &&
                    v.ne(1) == k.ne(1) && v.ne(2) == q.ne(2),
                c,
                "stateless_attention requires F32 Q[Kd,H,R], K[Kd,Hkv,R], V[Vd,Hkv,R] and I32 "
                "bounds[2,R]"));
  return FloatResult(S(v.ne(0), q.ne(1), q.ne(2)), Encoding::kF32);
}
Checked ValidateSpatialNorm(const Ctx& c) {
  LLMP_TRY(Bool(c, 8));
  return Zero(c, 9, 3);
}
Checked ValidateGroupNorm(const Ctx& c) {
  LLMP_TRY(Bool(c, 8));
  LLMP_TRY(Zero(c, 9, 3));
  const auto p = c.params<GroupNormParams>();
  if (p.groups == 0 || !Finite(p.eps) || p.eps < 0.0f) {
    return Fail(GraphError::kParams, c, "positive groups and finite non-negative eps");
  }
  return {};
}
Checked ValidateRopeSections(const Ctx& c) { return Zero(c, 10, 2); }
Checked ValidatePad(const Ctx& c) {
  LLMP_TRY(Zero(c, 1, 3));
  const auto p = c.params<PadParams>();
  if (static_cast<std::uint8_t>(p.mode) > static_cast<std::uint8_t>(kLastPadMode) ||
      !Finite(p.value) || (p.mode == PadMode::kReflect && p.value != 0.0f)) {
    return Fail(GraphError::kParams, c, "a known mode, a finite value (none to reflect)");
  }
  return {};
}
Checked ValidateLstm(const Ctx& c) {
  LLMP_TRY(Bool(c, 0));
  LLMP_TRY(Zero(c, 1, 3));
  if (c.params<LstmParams>().hidden == 0) {
    return Fail(GraphError::kParams, c, "a hidden size of at least one");
  }
  return {};
}
Checked ValidateInstanceNormAffine(const Ctx& c) {
  const auto& p = c.params<InstanceNormAffineParams>();
  if (!Finite(p.eps) || p.eps < 0.0f || !Finite(p.gamma_bias)) {
    return Fail(GraphError::kParams, c, "finite non-negative eps and finite gamma_bias");
  }
  return {};
}
Out InferInvalid(const Ctx& c) { return Fail(GraphError::kParams, c, "an op outside op set v1"); }
Out InferBatchKey(const Ctx& c) {
  return Fail(GraphError::kParams, c, "grouped_stores is a batch key, not a node");
}

// A fused node's computed outputs are its decomposition's over stand-ins
// of its sources, so they depend only on its key, its parameters and what
// the stand-ins carry of each source: its format and, for a strided view
// (a permuted or sliced source; L3), its strides, its offset and its
// root's format. A packed source's stand-in is a root of its format.
struct StandIn {
  bool present = false;
  format::TensorFormat format{};
  bool strided = false;
  std::array<std::uint64_t, format::kMaxDims> nb{};
  std::uint64_t view_offset = 0;
  format::TensorFormat root{};
  bool operator==(const StandIn&) const = default;
};

StandIn StandInOf(const Ctx& c, std::size_t i) {
  StandIn s;
  const TensorDesc* t = c.src(i);
  if (t == nullptr) return s;
  s.present = true;
  s.format = t->format;
  if (!t->is_view() || IsContiguous(*t)) return s;
  // A view the stand-in can be: one that steps by one unit along ne[0]
  // (a transposed one stays a packed stand-in, as before).
  const TensorDesc& root = c.root_desc(i);
  const std::uint64_t unit = UnitBytes(root.format);
  const std::uint64_t per = UnitElements(root.format);
  if (unit == 0 || per == 0 || (t->ne(0) != per && t->nb[0] != unit)) return s;
  s.strided = true;
  s.nb = t->nb;
  s.view_offset = t->view_offset;
  s.root = root.format;
  return s;
}

}  // namespace

namespace detail {

struct FusedQuery {
  OpKey key{};
  ParamBytes params{};
  std::uint8_t count = 0;
  std::array<StandIn, kMaxSources> sources{};
  bool operator==(const FusedQuery&) const = default;
};

using FusedResult = std::expected<Inferred, VerifyError>;

}  // namespace detail

namespace {

struct FusedQueryHash {
  static void Mix(std::uint64_t& h, std::uint64_t v) {
    for (std::size_t i = 0; i < 8; ++i) {
      h ^= (v >> (8 * i)) & 0xFFU;
      h *= 0x100000001b3ULL;
    }
  }
  static void Mix(std::uint64_t& h, const format::TensorFormat& f) {
    Mix(h, static_cast<std::uint64_t>(f.encoding));
    Mix(h, static_cast<std::uint64_t>(f.layout));
    Mix(h, f.stacked);
    for (const std::uint64_t n : f.shape.ne) Mix(h, n);
  }
  std::size_t operator()(const detail::FusedQuery& q) const noexcept {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    Mix(h, static_cast<std::uint64_t>(q.key.op));
    Mix(h, static_cast<std::uint64_t>(q.key.fused));
    for (const std::byte b : q.params) Mix(h, static_cast<std::uint64_t>(b));
    Mix(h, q.count);
    for (std::size_t i = 0; i < q.count; ++i) {
      const StandIn& s = q.sources.at(i);
      Mix(h, s.present ? 1 : 0);
      Mix(h, s.format);
      if (s.strided) {
        for (const std::uint64_t b : s.nb) Mix(h, b);
        Mix(h, s.view_offset);
        Mix(h, s.root);
      }
    }
    return static_cast<std::size_t>(h);
  }
};

// The decomposition's outputs over the query's stand-ins; an output that
// aliases a source is left for the node's own source (InferFused).
detail::FusedResult DecomposedOutputs(const detail::FusedQuery& q) {
  Builder b;
  std::array<TensorId, kMaxSources> ins{};
  for (std::size_t i = 0; i < q.count; ++i) {
    const StandIn& s = q.sources.at(i);
    if (!s.present) continue;
    if (s.strided) {
      ins.at(i) = b.View(b.Input(s.root), s.format.shape, s.nb, s.view_offset);
    } else {
      ins.at(i) = b.Input(s.format);
    }
  }
  const Outputs outs = Decompose(b, q.key, q.params, std::span(ins).first(q.count), {});
  if (const auto& err = b.error()) {
    VerifyError e = *err;
    e.detail = std::format("{} (in its decomposition)", e.detail);
    return std::unexpected(e);
  }
  Inferred r;
  r.nout = outs.n;
  for (std::size_t i = 0; i < outs.n; ++i) {
    if (const auto alias = AliasedSource(q.key, i);
        alias && *alias < q.count && q.sources.at(*alias).present) {
      continue;
    }
    const TensorDesc t = b.tensor(outs[i]);
    r.out.at(i) = Fresh(t.shape(), t.format.encoding);
    if (PreparedRows(t.format)) {
      // Rows prepared for a tensor-core product (a fold's): their layout.
      r.out.at(i).format.layout = t.format.layout;
      r.out.at(i).nb = NaturalStrides(r.out.at(i).format);
    }
    r.float_result.at(i) = ResultEncoding(t.format.encoding);
  }
  return r;
}

}  // namespace

struct InferenceCache::Entry {
  detail::FusedQuery query;
  Inferred result;
  std::size_t hash = 0;
  std::uint32_t generation = 0;
  Entry* bucket_next = nullptr;
  Entry* older = nullptr;
  Entry* newer = nullptr;
};

InferenceCache::InferenceCache(std::uint64_t limit) : limit_(limit) {
  stats_.byte_limit = limit;
  AddBytes(ControlBytes());
}

InferenceCache::~InferenceCache() {
  while (oldest_) EraseOldest(false);
  stats_.bytes = 0;
}

std::uint64_t InferenceCache::ControlBytes() { return sizeof(InferenceCache) + kAllocation; }
std::uint64_t InferenceCache::EntryBytes() { return sizeof(Entry) + kAllocation; }
std::uint64_t InferenceCache::BucketBytes() { return sizeof(Entry*) + kAllocation; }

void InferenceCache::Reset() {
  ++generation_;
  if (generation_ == 0) {
    generation_ = 1;
  }
  while (oldest_) EraseOldest(false);
  const auto bucket_bytes = buckets_ ? ((bucket_count_ * sizeof(Entry*)) + kAllocation) : 0;
  stats_.bytes = ControlBytes() + bucket_bytes;
  stats_.entries = 0;
  stats_.hits = 0;
  stats_.misses = 0;
  stats_.evictions = 0;
}

void InferenceCache::SetBudget(std::uint64_t limit) {
  limit_ = limit;
  stats_.byte_limit = limit;
  while (stats_.bytes > limit_ && oldest_) {
    EraseOldest(true);
  }
  if (stats_.bytes > limit_) {
    buckets_.reset();
    bucket_count_ = 0;
    oldest_ = nullptr;
    newest_ = nullptr;
    stats_.bytes = limit_ < ControlBytes() ? 0 : ControlBytes();
  }
}

std::expected<Inferred, VerifyError> InferenceCache::Infer(const detail::FusedQuery& query) {
  const auto hash = FusedQueryHash{}(query);
  if (Entry* entry = Find(query, hash)) {
    Touch(*entry);
    ++stats_.hits;
    return entry->result;
  }
  ++stats_.misses;
  auto result = DecomposedOutputs(query);
  if (!result) return result;
  if (!buckets_) Rehash(1);
  if (!buckets_) return result;
  if (stats_.entries >= bucket_count_ && bucket_count_ <= SIZE_MAX / 2) {
    Rehash(2 * bucket_count_);
  }
  const auto entry_bytes = EntryBytes();
  while ((stats_.bytes >= limit_ || limit_ - stats_.bytes < entry_bytes) && oldest_) {
    EraseOldest(true);
  }
  if (stats_.bytes >= limit_ || limit_ - stats_.bytes < entry_bytes) {
    return result;
  }
  auto* entry = new (std::nothrow) Entry{query, *result, hash, generation_};
  if (!entry) return result;
  const auto bucket = hash % bucket_count_;
  entry->bucket_next = buckets_[bucket];
  buckets_[bucket] = entry;
  AddBytes(entry_bytes);
  ++stats_.entries;
  Touch(*entry);
  return result;
}

InferenceCache::Entry* InferenceCache::Find(const detail::FusedQuery& query,
                                            std::size_t hash) const {
  if (!buckets_) return nullptr;
  for (Entry* entry = buckets_[hash % bucket_count_]; entry; entry = entry->bucket_next) {
    if (entry->hash == hash && entry->generation == generation_ && entry->query == query) {
      return entry;
    }
  }
  return nullptr;
}

void InferenceCache::AddBytes(std::uint64_t bytes) {
  stats_.bytes += bytes;
  stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.bytes);
}

void InferenceCache::Touch(Entry& entry) {
  if (newest_ == &entry) return;
  if (entry.older) entry.older->newer = entry.newer;
  if (entry.newer) entry.newer->older = entry.older;
  if (oldest_ == &entry) oldest_ = entry.newer;
  entry.older = newest_;
  entry.newer = nullptr;
  if (newest_) newest_->newer = &entry;
  newest_ = &entry;
  if (!oldest_) oldest_ = &entry;
}

void InferenceCache::EraseOldest(bool eviction) {
  Entry* entry = oldest_;
  Entry** link = &buckets_[entry->hash % bucket_count_];
  while (*link != entry) link = &(*link)->bucket_next;
  *link = entry->bucket_next;
  oldest_ = entry->newer;
  if (oldest_)
    oldest_->older = nullptr;
  else
    newest_ = nullptr;
  delete entry;
  stats_.bytes -= EntryBytes();
  --stats_.entries;
  if (eviction) ++stats_.evictions;
}

void InferenceCache::Rehash(std::size_t count) {
  if (count > (UINT64_MAX - kAllocation) / sizeof(Entry*)) return;
  const auto bytes = (count * sizeof(Entry*)) + kAllocation;
  if (stats_.bytes >= limit_ || bytes > limit_ - stats_.bytes ||
      EntryBytes() > limit_ - stats_.bytes - bytes)
    return;
  // NOLINTNEXTLINE(modernize-avoid-c-arrays): std::nothrow allocation for OOM-safe cache growth
  std::unique_ptr<Entry*[]> next(new (std::nothrow) Entry* [count] {});
  if (!next) return;
  AddBytes(bytes);
  for (Entry* entry = oldest_; entry; entry = entry->newer) {
    auto& bucket = next[entry->hash % count];
    entry->bucket_next = bucket;
    bucket = entry;
  }
  buckets_.swap(next);
  if (next) stats_.bytes -= (bucket_count_ * sizeof(Entry*)) + kAllocation;
  bucket_count_ = count;
}

namespace detail {
// Routing only: ownership and all storage belong to the synchronous compiler.
thread_local InferenceCache* active_inference = nullptr;
}  // namespace detail

InferenceScope::InferenceScope(std::uint64_t byte_limit) : InferenceScope(nullptr, byte_limit) {}

InferenceScope::InferenceScope(InferenceCache* borrowed, std::uint64_t byte_limit)
    : previous_(detail::active_inference) {
  stats_.byte_limit = byte_limit;
  if (borrowed != nullptr && byte_limit >= MinimumBytes()) {
    borrowed_ = borrowed;
    borrowed_->SetBudget(byte_limit);
    detail::active_inference = borrowed_;
  } else if (byte_limit >= MinimumBytes()) {
    owned_ = std::make_unique<InferenceCache>(byte_limit);
    detail::active_inference = owned_.get();
  } else {
    detail::active_inference = nullptr;
  }
}

InferenceScope::~InferenceScope() {
  base::Check(detail::active_inference == (borrowed_ ? borrowed_ : owned_.get()),
              "inference scope leaves its compiler");
  detail::active_inference = previous_;
}

void InferenceScope::Release() {
  base::Check(detail::active_inference == (borrowed_ ? borrowed_ : owned_.get()),
              "inference scope releases its compiler");
  detail::active_inference = nullptr;
  if (borrowed_) {
    stats_ = borrowed_->stats();
    stats_.bytes = 0;
    stats_.entries = 0;
    borrowed_ = nullptr;
  }
  if (owned_) {
    stats_ = owned_->stats();
    stats_.bytes = 0;
    stats_.entries = 0;
    owned_.reset();
  }
}

const InferenceMemoStats& InferenceScope::stats() const {
  if (borrowed_) return borrowed_->stats();
  if (owned_) return owned_->stats();
  return stats_;
}

std::uint64_t InferenceScope::MinimumBytes() {
  return InferenceCache::ControlBytes() + InferenceCache::BucketBytes() +
         InferenceCache::EntryBytes();
}

std::optional<std::uint64_t> InferenceScope::WorkingSetBytes(std::uint64_t components) {
  if (components == 0) return std::uint64_t{0};
  // One fixed-size result per component plus old/new bucket growth overlap.
  // Several components often share one query; misses never affect correctness.
  const auto unit = InferenceCache::EntryBytes() + (3 * sizeof(void*));
  std::uint64_t bytes = 0;
  if (__builtin_mul_overflow(components, std::uint64_t{unit}, &bytes) ||
      __builtin_add_overflow(bytes, MinimumBytes(), &bytes))
    return {};
  return bytes;
}

std::expected<Inferred, VerifyError> CachedDecomposition(const detail::FusedQuery& query) {
  return detail::active_inference ? detail::active_inference->Infer(query)
                                  : DecomposedOutputs(query);
}

namespace {

Out InferFused(const Ctx& c) {
  detail::FusedQuery q;
  q.key = c.key();
  std::ranges::copy(c.raw(), q.params.begin());
  q.count = static_cast<std::uint8_t>(c.count());
  for (std::size_t i = 0; i < c.count(); ++i) q.sources.at(i) = StandInOf(c, i);
  auto r = CachedDecomposition(q);
  if (!r) return std::unexpected(std::move(r.error()));
  for (std::size_t i = 0; i < r->nout; ++i) {
    if (const auto alias = AliasedSource(c.key(), i);
        alias && *alias < c.count() && c.src(*alias) != nullptr) {
      LLMP_TRY(Writable(c, *alias));
      const TensorDesc& s = *c.src(*alias);
      r->out.at(i) = ViewOf(c, *alias, s.format, s.nb, s.view_offset);
    }
  }
  return r;
}

// Valid-node metadata cannot silently select an invalid/batch handler.
#define LLMP_PRIMITIVE(op, name, params, required, max, infer, ...) \
  static_assert((infer != &InferInvalid) == (Op::op != Op::kFused));
#define LLMP_FUSED(kind, name, params, required, max, infer, validate, layout, partition, \
                   decomposes, handler, ref, ...)                                         \
  static_assert((infer != &InferInvalid && infer != &InferBatchKey) ==                    \
                (ReferencePath::ref != ReferencePath::kNone ||                            \
                 FusedKind::kind == FusedKind::kPrepareI16 ||                             \
                 FusedKind::kind == FusedKind::kPreparedI16Product ||                     \
                 FusedKind::kind == FusedKind::kPreparedI16ProductGlu ||                  \
                 FusedKind::kind == FusedKind::kPrepareFp8Rows ||                         \
                 FusedKind::kind == FusedKind::kPreparedFp8Product ||                     \
                 FusedKind::kind == FusedKind::kPrepareFp4Rows ||                         \
                 FusedKind::kind == FusedKind::kPreparedFp4Product ||                     \
                 FusedKind::kind == FusedKind::kPrepareQ8Rows ||                          \
                 FusedKind::kind == FusedKind::kPreparedQ8Product ||                      \
                 FusedKind::kind == FusedKind::kRmsNormPrepareFp8 ||                      \
                 FusedKind::kind == FusedKind::kRmsNormPrepareFp4 ||                      \
                 FusedKind::kind == FusedKind::kGdnOwnersCommitHist ||                    \
                 FusedKind::kind == FusedKind::kGdnOwnersCommitStep ||                    \
                 FusedKind::kind == FusedKind::kDsaKvStoreFp8Ds ||                        \
                 FusedKind::kind == FusedKind::kDsaIndexerStoreFp8 ||                     \
                 FusedKind::kind == FusedKind::kDsaIndexerSelectFp8 ||                    \
                 FusedKind::kind == FusedKind::kDsaSparseMqaFp8Ds ||                      \
                 FusedKind::kind == FusedKind::kGdpRecurrenceF32));
#include "ir/op_traits.inc"
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED

struct InferenceDispatch {
  Out (*infer)(const Ctx&);
  Checked (*validate)(const Ctx&);
};
#define LLMP_DISPATCH(op, name, params, required, max, infer, validate, ...) \
  InferenceDispatch{infer, validate},
#define LLMP_PRIMITIVE(...) LLMP_DISPATCH(__VA_ARGS__)
#define LLMP_FUSED(...)
constexpr auto kPrimitiveInference = std::to_array<InferenceDispatch>({
#include "ir/op_traits.inc"
});
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
#define LLMP_PRIMITIVE(...)
#define LLMP_FUSED(...) LLMP_DISPATCH(__VA_ARGS__)
constexpr auto kFusedInference = std::to_array<InferenceDispatch>({
#include "ir/op_traits.inc"
});
#undef LLMP_PRIMITIVE
#undef LLMP_FUSED
#undef LLMP_DISPATCH
static_assert(kPrimitiveInference.size() == kOpCount);
static_assert(kFusedInference.size() == kFusedKindCount);
static_assert(std::ranges::all_of(kPrimitiveInference,
                                  [](const auto& entry) { return entry.infer && entry.validate; }));
static_assert(std::ranges::all_of(kFusedInference,
                                  [](const auto& entry) { return entry.infer && entry.validate; }));

}  // namespace

std::expected<Inferred, VerifyError> Infer(OpKey key,
                                           std::span<const std::byte, kMaxParamBytes> params,
                                           std::span<const TensorId> sources,
                                           std::span<const TensorDesc> tensors,
                                           std::span<const TensorDesc> requested) {
  const Ctx c(key, params, sources, tensors, requested);
  if (sources.size() > kMaxSources) {
    return Err(GraphError::kArity, std::format("{} sources, past {}", sources.size(), kMaxSources));
  }
  if (key.op != Op::kFused && key.fused != FusedKind::kNone) {
    return Err(GraphError::kParams, "a fused kind on a primitive op");
  }
  const OpTraits* traits = Traits(key);
  if (!traits) return Fail(GraphError::kParams, c, "an op outside op set v1");
  // Invalid-as-node fused keys keep their parameter error below. Valid keys
  // share static bounds; decompositions refine parameter-dependent arities.
  if (traits->reference != ReferencePath::kNone || key == Fused(FusedKind::kPrepareI16) ||
      key == Fused(FusedKind::kPreparedI16Product) ||
      key == Fused(FusedKind::kPreparedI16ProductGlu) || key == Fused(FusedKind::kPrepareFp8Rows) ||
      key == Fused(FusedKind::kPreparedFp8Product) || key == Fused(FusedKind::kPrepareFp4Rows) ||
      key == Fused(FusedKind::kPreparedFp4Product) || key == Fused(FusedKind::kPrepareQ8Rows) ||
      key == Fused(FusedKind::kPreparedQ8Product) || key == Fused(FusedKind::kRmsNormPrepareFp8) ||
      key == Fused(FusedKind::kRmsNormPrepareFp4)) {
    LLMP_TRY(Arity(c, traits->required_sources, traits->max_sources));
  }
  const auto& dispatch = key.op == Op::kFused
                             ? kFusedInference[static_cast<std::size_t>(key.fused)]
                             : kPrimitiveInference[static_cast<std::size_t>(key.op)];
  // Leaves validate their input/constant metadata, rather than op parameters.
  if (dispatch.infer != &Leaf) LLMP_TRY(Tail(c, traits->param_bytes));
  LLMP_TRY(dispatch.validate(c));
  Out r = dispatch.infer(c);
  if (!r || dispatch.infer == &Leaf) {
    return r;
  }
  // Every computed output (not a view) is a valid format: no zero extent,
  // no size past 64 bits, whatever shape a parameter or a requested
  // description gave it (a fill's, a repeat's, a copy's, a join's).
  for (std::size_t i = 0; i < r->nout; ++i) {
    const TensorDesc& t = r->out.at(i);
    if (!t.view_of.valid() && !format::Validate(t.format)) {
      return Fail(GraphError::kShape, c,
                  std::format("output {} of {} is not a valid {} tensor", i, Text(t.shape()),
                              format::Info(t.format.encoding).name));
    }
  }
  return r;
}

}  // namespace llmp::ir
