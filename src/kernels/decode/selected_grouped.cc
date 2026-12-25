// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: Apache-2.0
#include "kernels/decode/selected_grouped.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "kernels/common/grouped_worklist.h"
#include "kernels/decode/decode_fitq.h"
#include "kernels/decode/decode_fp8_moe.h"
#include "kernels/decode/grouped_binding.h"
#include "kernels/decode/grouped_route.h"
#include "kernels/decode/implementations.h"
#include "kernels/decode/product_rows.h"
#include "kernels/decode/products.h"
#include "kernels/decode/selected_weight.h"
#include "providers/device_runtime.h"

namespace llmp::kernels::decode {
namespace {
using Failure = kernels::KernelFailure;
bool CheckGroupedFormat(const execution::Implementation& implementation,
                        const format::TensorFormat& f) {
  const auto bound = decode::Bind(implementation);
  return bound && bound->tmpl == Template::kGrouped && DecoderOf(f) == bound->gate;
}

std::unexpected<Failure> Reject(std::string detail) {
  return std::unexpected(Failure{.detail = std::move(detail)});
}
// The current address of a reference proven current (Parts).
void* DataOf(const TensorRef& t) { return t.facts().data; }
struct Geometry {
  format::TensorFormat format;
  ir::WeightRef weight;
  std::array<SelectedPart, format::PartList::kMax> parts{};
  std::array<std::vector<SelectedExpertSlice>, format::PartList::kMax> part_slices{};
  std::array<std::array<std::int64_t, 4>, format::PartList::kMax> ne{};
  std::array<std::array<std::uint64_t, 4>, format::PartList::kMax> nb{};
  std::size_t count = 0;
  bool native = false;
  TensorRef ids;
  // The bound IDs tensor's strides (re-checked at staging) and the elements
  // between tokens' IDs (`used` at one token: a singleton axis's stride is free).
  std::array<std::uint64_t, 4> ids_nb{};
  std::uint64_t ids_stride = 0;
  TensorRef x;
  TensorRef y;
  std::uint64_t used = 0, tokens = 0, lanes = 0, ids_bytes = 0, x_bytes = 0, y_bytes = 0;
  // The bound declaration's `.rows` form (Q35-C9): the vector form at few tokens.
  bool by_rows = false;
  // Declared-W8A8 block-FP8 Tensor-Core grouped prefill (M3.8 S5a).
  bool fp8_w8a8 = false;
  // fused.mul_mat_id_glu's input (Q35FUSE): x [W, T], one row a token (a
  // MatMulId's is [W, lanes, T]).
  std::uint64_t output_width = 0;
  bool flat_x = false;
  // Q35-MLX-PF3: BF16 input/output rows for AffineGroupedPipeKernel.
  bool x_bf16 = false;
  bool y_bf16 = false;
  // M3.7 W16B: fused down + MoeCombine outputs [W, T] F32 instead of [W, U, T].
  bool combine_y = false;
  // Logical IR tensor IDs and sole-consumer proof from lowering (zero runtime cost).
  ir::TensorId x_id{};
  ir::TensorId y_id{};
  bool y_sole_consumer = false;
};
// One product's geometry: w [W, N, E], x [W, lanes, T] (flat_x: [W, T]),
// ids [U, T], y [N, U, T] (combine_y: [N, T] F32).
std::expected<Geometry, Failure> ShapeOf(const SelectedOperand& w, const SelectedOperand& x_in,
                                         const SelectedOperand& ids, const SelectedOperand& y,
                                         bool flat_x, bool combine_y = false,
                                         bool stacked = false) {
  SelectedOperand x = x_in;
  if (flat_x) {
    // Seen as [W, 1, T] (the reshape a MatMulId reads), the same bytes.
    if (x.desc.ne(2) != 1 || x.desc.ne(3) != 1) return Reject("grouped GLU input is not [W, T]");
    auto& ne = x.desc.format.shape.ne;
    ne[2] = ne[1];
    ne[1] = 1;
    x.desc.format.shape.rank = std::max<std::uint8_t>(x.desc.format.shape.rank, 3);
    x.desc.nb[3] = x.desc.nb[1] * ne[2];
    x.desc.nb[2] = x.desc.nb[1];
  }
  const auto& f = w.desc.format;
  const auto dec = DecoderOf(f);
  const bool bf16_pipe_dec = dec == DecoderId::kAffineSplit || dec == DecoderId::kNvfp4Split ||
                             dec == DecoderId::kNvfp4Atoms || dec == DecoderId::kBf16Dense;
  const bool x_bf16 = x.desc.format.encoding == format::Encoding::kBF16 && bf16_pipe_dec;
  const bool y_bf16 = !combine_y && y.desc.format.encoding == format::Encoding::kBF16 &&
                      (bf16_pipe_dec || dec == DecoderId::kFp8ScaledSplit);
  const auto width = stacked ? f.shape.ne[1] / 2 : f.shape.ne[1];
  const bool y_shape_ok = combine_y ? (y.desc.ne(0) == width && y.desc.ne(1) == ids.desc.ne(1) &&
                                       y.desc.ne(2) == 1 && y.desc.ne(3) == 1)
                                    : (y.desc.ne(0) == width && y.desc.ne(1) == ids.desc.ne(0) &&
                                       y.desc.ne(2) == ids.desc.ne(1) && y.desc.ne(3) == 1);
  if (!w.expert_weight || !w.expert_weight->expert_array || !dec || !format::Validate(f) ||
      w.desc.ne(3) != 1 || x.desc.ne(0) != f.shape.ne[0] ||
      (!y_bf16 && y.desc.format.encoding != format::Encoding::kF32) ||
      y.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(y.desc) ||
      (!x_bf16 && x.desc.format.encoding != format::Encoding::kF32) ||
      x.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(x.desc) ||
      ids.desc.format.encoding != format::Encoding::kI32 ||
      ids.desc.format.layout != format::Layout::kDense || ids.desc.nb[0] != sizeof(std::int32_t) ||
      (ids.desc.ne(1) > 1 &&
       (ids.desc.nb[1] % sizeof(std::int32_t) != 0 ||
        ids.desc.nb[1] / sizeof(std::int32_t) > static_cast<std::uint64_t>(INT32_MAX) ||
        ids.desc.ne(0) > ids.desc.nb[1] / sizeof(std::int32_t))) ||
      ids.desc.view_offset % sizeof(std::int32_t) != 0 || ids.desc.ne(2) != 1 ||
      ids.desc.ne(3) != 1 || x.desc.ne(3) != 1 || !y_shape_ok || x.desc.ne(2) != ids.desc.ne(1) ||
      !x.parts.empty() || !ids.parts.empty() || !y.parts.empty() ||
      w.parts.size() > format::PartList::kMax ||
      !GroupedRouteBound({f.shape.ne[2], ids.desc.ne(0), ids.desc.ne(1), x.desc.ne(1)}))
    return Reject("grouped input lacks exact expert, original slot or F32/BF16 geometry");
  auto one = f;
  one.shape.rank = 2;
  one.shape.ne[2] = 1;
  const auto parts = format::PartsOf(one);
  const bool native = w.parts.empty();
  if (!parts || (!native && parts->size() != w.parts.size()) ||
      (native && (parts->size() != 1 || (*parts)[0].role != format::PartRole::kData || !w.tensor)))
    return Reject("incomplete grouped parts");
  Geometry g{.format = f,
             .weight = *w.expert_weight,
             .parts = {},
             .ne = {},
             .nb = {},
             .count = parts->size(),
             .native = native,
             .ids = ids.tensor,
             .x = x.tensor,
             .y = y.tensor,
             .used = ids.desc.ne(0),
             .tokens = ids.desc.ne(1),
             .lanes = x.desc.ne(1),
             .output_width = width,
             .flat_x = flat_x,
             .x_bf16 = x_bf16,
             .y_bf16 = y_bf16,
             .combine_y = combine_y,
             .x_id = x_in.id,
             .y_id = y.id,
             .y_sole_consumer = y.sole_consumer};
  if (!g.ids) return Reject("missing grouped IDs descriptor");
  const auto ids_facts = g.ids.facts();
  if (ids_facts.nb[0] != sizeof(std::int32_t) ||
      !SameLiveGeometry(ids.desc.shape().ne, ids.desc.nb, ids_facts.ne, ids_facts.nb))
    return Reject("grouped IDs lowering changed its pitch");
  g.ids_nb = ids_facts.nb;
  g.ids_stride = g.tokens > 1 ? g.ids_nb[1] / sizeof(std::int32_t) : g.used;
  if (__builtin_mul_overflow(g.tokens - 1, g.ids_nb[1], &g.ids_bytes) ||
      __builtin_add_overflow(g.ids_bytes, g.used * sizeof(std::int32_t), &g.ids_bytes))
    return Reject("grouped IDs source extent overflow");
  g.x_bytes = x_bf16 ? 2 : 4;
  g.y_bytes = y_bf16 ? 2 : 4;
  for (auto dimension : {f.shape.ne[0], g.tokens, g.lanes})
    if (__builtin_mul_overflow(g.x_bytes, dimension, &g.x_bytes))
      return Reject("grouped input extent overflow");
  for (auto dimension : {width, g.tokens, combine_y ? std::uint64_t{1} : g.used})
    if (__builtin_mul_overflow(g.y_bytes, dimension, &g.y_bytes))
      return Reject("grouped output extent overflow");
  if (native)
    g.parts[0] = {format::PartRole::kData, w.tensor};
  else {
    std::ranges::copy(w.parts, g.parts.begin());
    for (std::size_t p = 0; p != g.count; ++p) {
      g.part_slices[p] = w.parts[p].expert_slices;
    }
  }
  for (std::size_t p = 0; p != g.count; ++p) {
    if (!g.parts[p].tensor) return Reject("missing grouped part descriptor");
    const auto facts = g.parts[p].tensor.facts();
    g.ne[p] = facts.ne;
    g.nb[p] = facts.nb;
  }
  return g;
}
std::expected<Geometry, Failure> Shape(const ir::Node& n, std::span<const SelectedOperand> inputs,
                                       std::span<const SelectedOperand> outputs) {
  if (n.key != ir::Primitive(ir::Op::kMatMulId) || n.nsrc != 3 || n.nout != 1 ||
      inputs.size() != 3 || outputs.size() != 1)
    return Reject("grouped selection needs one primitive MatMulId");
  return ShapeOf(inputs[0], inputs[1], inputs[2], outputs[0], false);
}
std::expected<std::array<PitchedExpertPart, format::PartList::kMax>, Failure> Parts(
    const Geometry& g) {
  std::array<PitchedExpertPart, format::PartList::kMax> out{};
  for (std::size_t i = 0; i != g.count; ++i) {
    const auto& p = g.parts[i];
    if (!p.tensor) {
      return Reject(g.native ? "grouped native weight geometry differs"
                             : "grouped part binding changed");
    }
    const auto t = p.tensor.facts();
    if (g.native) {
      if (!detail::NativeType(t.type, g.format) || !t.current || !t.extent ||
          !std::cmp_equal(t.ne[0], g.format.shape.ne[0]) ||
          !std::cmp_equal(t.ne[1], g.format.shape.ne[1]) ||
          !std::cmp_equal(t.ne[2], g.format.shape.ne[2]) || t.ne[3] != 1 ||
          t.nb[0] != t.element_bytes || t.nb[1] != t.row_bytes)
        return Reject("grouped native weight geometry differs");
      if (t.ne != g.ne[i] || t.nb != g.nb[i])
        return Reject("grouped native descriptor changed after lowering");
      out[i] = {p.role, AddressOf(t), t.bytes, t.nb[2]};
      continue;
    }
    if (!t.current || !t.extent || t.type != StorageType::kI8 || t.ne[0] <= 0 ||
        (!g.part_slices[i].empty()
             ? (t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1 || t.nb[0] != 1 ||
                g.part_slices[i].size() != static_cast<std::size_t>(g.format.shape.ne[2]))
             : (!std::cmp_equal(t.ne[1], g.format.shape.ne[2]) || t.ne[2] != 1 || t.ne[3] != 1 ||
                t.nb[0] != 1 || std::cmp_less(t.nb[1], t.ne[0]))))
      return Reject("grouped part binding changed");
    if (t.ne != g.ne[i] || t.nb != g.nb[i])
      return Reject("grouped source descriptor changed after lowering");
    out[i] = {p.role, AddressOf(t), t.bytes, g.part_slices[i].empty() ? t.nb[1] : 0ULL};
  }
  if (!g.ids || !g.x || !g.y) return Reject("grouped activation binding is not current and packed");
  const auto ids = g.ids.facts();
  const auto x = g.x.facts();
  const auto y = g.y.facts();
  for (const auto* t : {&ids, &x, &y})
    if (!t->current || !t->extent || (t != &ids && !t->contiguous) || !AddressOf(*t) ||
        AddressOf(*t) % 4 || t->bytes > UINT64_MAX - AddressOf(*t))
      return Reject("grouped activation binding is not current and packed");
  for (std::size_t d = 0; d != g.ids_nb.size(); ++d)
    if (ids.nb[d] != g.ids_nb[d]) return Reject("grouped IDs pitch changed after lowering");
  if (g.ids_bytes > ids.bytes || g.ids_bytes > UINT64_MAX - AddressOf(ids))
    return Reject("grouped IDs source extent changed");
  if (ids.type != StorageType::kI32 || !std::cmp_equal(ids.ne[0], g.used) ||
      !std::cmp_equal(ids.ne[1], g.tokens) || ids.ne[2] != 1 || ids.ne[3] != 1 ||
      x.type != (g.x_bf16 ? StorageType::kBF16 : StorageType::kF32) ||
      y.type != (g.y_bf16 ? StorageType::kBF16 : StorageType::kF32) ||
      (g.x_bf16 && (AddressOf(x) % 16) != 0) || !std::cmp_equal(x.ne[0], g.format.shape.ne[0]) ||
      !std::cmp_equal(x.ne[1], g.flat_x ? g.tokens : g.lanes) ||
      !std::cmp_equal(x.ne[2], g.flat_x ? 1 : g.tokens) || x.ne[3] != 1 ||
      !std::cmp_equal(y.ne[0], g.output_width) ||
      !std::cmp_equal(y.ne[1], g.combine_y ? g.tokens : g.used) ||
      !std::cmp_equal(y.ne[2], g.combine_y ? std::uint64_t{1} : g.tokens) || y.ne[3] != 1 ||
      x.bytes != g.x_bytes || y.bytes != g.y_bytes)
    return Reject("grouped activation extent changed");
  // No output alias with inputs or any consumed expert interval. Parts may be
  // interleaved views; their mutual validation is BindGroupedInto's exact sweep.
  const auto overlaps = [](std::uint64_t a, std::uint64_t n, std::uint64_t b, std::uint64_t m) {
    return a < b + m && b < a + n;
  };
  for (const auto* t : {&ids, &x})
    if (overlaps(AddressOf(y), y.bytes, AddressOf(*t), t->bytes))
      return Reject("grouped output overlaps an input");
  auto one = g.format;
  one.shape.rank = 2;
  one.shape.ne[2] = 1;
  const auto extents = format::PartsOf(one);
  if (!extents) return Reject("invalid grouped source format");
  for (std::size_t i = 0; i != g.count; ++i) {
    const auto part = std::ranges::find(extents->parts(), out[i].role, &format::PartExtent::role);
    if (part == extents->parts().end() || out[i].bytes > UINT64_MAX - out[i].address)
      return Reject("invalid grouped source part");
    if (!g.part_slices[i].empty()) {
      for (std::uint64_t e = 0; e != g.format.shape.ne[2]; ++e) {
        const auto& sl = g.part_slices[i][static_cast<std::size_t>(e)];
        if (sl.offset > out[i].bytes || sl.readable > out[i].bytes - sl.offset ||
            sl.bytes > sl.readable)
          return Reject("heterogeneous grouped slice out of span bounds");
        const auto e_extents = format::PartsOf(sl.format);
        const auto e_part =
            e_extents ? e_extents->Find(out[i].role) : std::optional<format::PartExtent>{};
        if (!e_part || e_part->bytes != sl.bytes)
          return Reject("heterogeneous grouped slice extent differs from its format");
        const auto address = out[i].address + sl.offset;
        if (overlaps(AddressOf(y), y.bytes, address, sl.readable))
          return Reject("grouped output overlaps source bytes");
      }
      continue;
    }
    if (out[i].matrix_pitch == 0) return Reject("grouped part pitch is zero");
    for (std::uint64_t e = 0; e != g.format.shape.ne[2]; ++e) {
      if (e > (UINT64_MAX - out[i].address) / out[i].matrix_pitch)
        return Reject("grouped part pitch overflow");
      const auto address = out[i].address + (e * out[i].matrix_pitch);
      if (part->bytes > UINT64_MAX - address ||
          overlaps(AddressOf(y), y.bytes, address, part->bytes))
        return Reject("grouped output overlaps source bytes");
    }
  }
  return out;
}
struct RoutePlace {
  SelectedRouteBuffers buffers;
  bool assigned = false;
};
class Runtime final : public SelectedLaunch {
 public:
  Runtime(const SelectedSource* owner, providers::NativeStream stream)
      : SelectedLaunch(owner, stream) {}
  bool faulted() const override { return failed; }
  // Whole graphs are deliberately unavailable. The routed program owns and
  // records separate admitted segments instead. Their bound calls queue
  // only the fixed grouped launch over the admitted route buffers.
  bool capturable(const SelectedCall& call) const override {
    return !failed && call.owner() == owner() && call.route().has_value();
  }
  std::atomic<bool> failed{false};
};
class BoundCall final : public BoundSelectedCall {
 public:
  BoundCall(Runtime& r, Geometry g, std::shared_ptr<const RoutePlace> place,
            SelectedWorkspace workspace)
      : runtime_(r), geometry_(g), place_(std::move(place)), workspace_(workspace) {}
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    const auto& g = geometry_;
    if (runtime_.failed || stream.handle != runtime_.stream().handle || !place_->assigned)
      return Reject("grouped runtime, stream or placed worklist differs");
    if (auto parts = Parts(g); !parts) return std::unexpected(parts.error());
    auto one = g.format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;
    const auto& b = place_->buffers;
    const auto result = RunGrouped(
        {.format = one,
         // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
         .experts = reinterpret_cast<const Operand*>(b.descriptors),
         .experts_count = g.format.shape.ne[2],
         .first = 0,
         .outputs = g.format.shape.ne[1],
         // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
         .offsets = reinterpret_cast<const std::int32_t*>(b.offsets),
         // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
         .pair_rows = reinterpret_cast<const std::int32_t*>(g.lanes == 1 ? b.tokens : b.slots),
         // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
         .pair_out = reinterpret_cast<const std::int32_t*>(b.slots),
         .pairs = g.tokens * g.used,
         .x = g.x_bf16 ? nullptr : static_cast<const float*>(DataOf(g.x)),
         .x_bf16 = g.x_bf16 ? DataOf(g.x) : nullptr,
         .x_rows = g.tokens * g.lanes,
         .x_stride = g.format.shape.ne[0],
         .y = g.y_bf16 ? nullptr : static_cast<float*>(DataOf(g.y)),
         .y_bf16 = g.y_bf16 ? DataOf(g.y) : nullptr,
         .y_rows = g.tokens * g.used,
         .y_stride = g.format.shape.ne[1],
         .rows_hint = g.tokens,
         .by_rows = g.by_rows,
         .fp8_w8a8 = g.fp8_w8a8,
         // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
         .scratch = reinterpret_cast<void*>(workspace_.base),
         .scratch_bytes = workspace_.bytes},
        stream.handle);
    if (!result) {
      runtime_.failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = result.error()});
    }
    return {};
  }

 private:
  Runtime& runtime_;
  Geometry geometry_;
  std::shared_ptr<const RoutePlace> place_;
  SelectedWorkspace workspace_;
};
class Call final : public SelectedCall {
 public:
  Call(const SelectedSource* owner, Geometry geometry, base::Sha256Digest identity)
      : SelectedCall(owner),
        geometry_(geometry),
        identity_(identity),
        place_(std::make_shared<RoutePlace>()) {}
  // An act-order weight's gathered pair rows (D-133) or FP8 W8A8 activation quantization scratch.
  std::uint64_t scratch_bytes() const override {
    if (DecoderOf(geometry_.format) == DecoderId::kAffinePermuted) {
      return PermutedGroupedScratch(geometry_.format.shape.ne[0],
                                    geometry_.tokens * geometry_.used);
    }
    if (geometry_.fp8_w8a8 && geometry_.tokens > 16) {
      return Fp8GroupedW8A8ScratchBytes(geometry_.tokens * geometry_.lanes,
                                        geometry_.format.shape.ne[0]);
    }
    return 0;
  }
  std::uint64_t host_bytes() const override { return 4096; }
  std::uint64_t launches() const override {
    return scratch_bytes() != 0 ? 3 : 2;
  }  // product (after an act-order gather) plus shared route preparation bound
  std::optional<SelectedRoute> route() const override {
    return SelectedRoute{geometry_.ids, geometry_.weight, geometry_.format};
  }
  std::uint64_t route_descriptor_bytes() const override {
    return geometry_.format.shape.ne[2] * sizeof(Operand);
  }
  std::expected<void, Failure> RouteBuffers(SelectedRouteBuffers buffers) override {
    if (place_->assigned || buffers.offsets % 256 || buffers.tokens % 256 || buffers.slots % 256 ||
        buffers.descriptors % 256 || !buffers.offsets || !buffers.tokens || !buffers.slots ||
        !buffers.descriptors)
      return Reject("grouped route placement is not a fresh aligned range");
    place_->buffers = buffers;
    place_->assigned = true;
    return {};
  }
  std::expected<void, Failure> StageDescriptors(std::span<std::byte> into) const override {
    if (into.size() != route_descriptor_bytes() ||
        reinterpret_cast<std::uintptr_t>(into.data()) % alignof(Operand))
      return Reject("grouped descriptor staging differs");
    const auto parts = Parts(geometry_);
    if (!parts) return std::unexpected(parts.error());
    const auto result =
        BindGroupedInto(geometry_.format, std::span(*parts).first(geometry_.count),
                        {reinterpret_cast<Operand*>(into.data()), geometry_.format.shape.ne[2]});
    if (!result) return Reject("grouped source part geometry is inconsistent");
    return {};
  }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGrouped ||
        DecoderOf(geometry_.format) != native->gate || !place_->assigned)
      return Reject("grouped selection lacks its exact routed native declaration");
    if (scratch_bytes() != 0 &&
        (workspace.base == 0 || workspace.base % 16 || workspace.bytes < scratch_bytes()))
      return Reject("act-order grouped product scratch is absent, misaligned or short");
    if (auto parts = Parts(geometry_); !parts) return std::unexpected(parts.error());
    Geometry g = geometry_;
    g.by_rows = native->by_rows;
    return std::make_unique<BoundCall>(static_cast<Runtime&>(launch), g, place_, workspace);
  }

 private:
  Geometry geometry_;
  base::Sha256Digest identity_;
  std::shared_ptr<RoutePlace> place_;
};
class Source final : public SelectedSource {
 public:
  explicit Source(std::vector<execution::Implementation> implementations)
      : implementations_(std::move(implementations)) {
    base::Sha256 hash;
    hash.Update("llmp-native-split-routed-group-v2");
    hash.Update(
        "direct-weight-parts;original-route-ids;complete-read-inventory;"
        "pitched-stacked-experts;token-or-original-slot;inverse-output-slot;affine-and-nvfp4;"
        "fp8-moe-w8a8");
    for (const auto& impl : implementations_) {
      const auto implementation = execution::IdentityOf(impl);
      hash.Update(std::as_bytes(std::span(implementation)));
    }
    identity_ = hash.Finish();
  }
  std::vector<execution::Implementation> Implementations() const override {
    return implementations_;
  }
  std::vector<execution::TunedShape> Tuning(std::uint32_t /*device*/) const override { return {}; }
  bool Owns(std::string_view name) const override {
    return std::ranges::any_of(implementations_,
                               [&](const auto& impl) { return impl.name == name; });
  }
  std::uint64_t persistent_bytes() const override { return 0; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& implementation, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto at =
        std::ranges::find(implementations_, implementation.name, &execution::Implementation::name);
    if (at == implementations_.end() ||
        execution::IdentityOf(implementation) != execution::IdentityOf(*at))
      return Reject("foreign grouped declaration");
    auto geometry = Shape(node, inputs, outputs);
    if (!geometry) return std::unexpected(geometry.error());
    if (!CheckGroupedFormat(implementation, geometry->format))
      return Reject("grouped implementation and weight encoding differ");
    if (const auto bound = decode::Bind(implementation)) {
      if (bound->fp8_w8a8 && !geometry->format.params.fp8_inputs)
        return Reject("grouped w8a8 requires fp8_inputs");
      geometry->fp8_w8a8 = bound->fp8_w8a8;
    }
    return std::make_unique<Call>(this, *geometry, execution::IdentityOf(implementation));
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    const auto native = execution.Submission(stream);
    if (!facts || !CompiledFor(facts->architecture / 10) || !native || persistent.bytes)
      return Reject("grouped source device or workspace differs");
    return std::make_unique<Runtime>(this, *native);
  }

 private:
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};
// ------------------------------------------------------- resident experts

std::uint64_t Align256(std::uint64_t n) { return (n + 255) / 256 * 256; }
// The pool scratch a resident call takes: compact descriptors, offsets, the two
// pair arrays, optional compacted tile-descriptor table + count for
// AffineGroupedPipeKernel, and optional multi-CTA histogram/cursor scratch,
// each 256-byte aligned.
struct ResidentScratch {
  std::uint64_t groups = 0, descriptors = 0, offsets = 0, rows = 0, out = 0, active_experts = 0,
                bytes = 0;
  std::uint64_t tile_descs = 0, tile_count = 0;
  std::uint32_t tile_m = 0;
  std::uint64_t work_counts = 0;
  std::uint64_t gather = 0, gather_bytes = 0;  // an act-order weight's gathered rows (D-133)
  std::uint64_t x_bf16 = 0, x_bf16_bytes = 0;  // pre-converted BF16 input for AffineGroupedPipe
  std::uint64_t fp8_q = 0, fp8_q_bytes = 0;  // quantized E4M3 input + scales for Fp8MmaGroupedPipe
};
ResidentScratch ScratchOf(const Geometry& g, bool allow_x_bf16 = true, bool bf16_mma = false) {
  ResidentScratch s;
  const std::uint64_t pairs = g.used * g.tokens;
  const std::uint64_t experts = g.format.shape.ne[2];
  s.groups = std::min<std::uint64_t>(pairs, experts);
  s.descriptors = 0;
  s.offsets = Align256(s.groups * sizeof(Operand));
  s.rows = s.offsets + Align256((s.groups + 1) * sizeof(std::int32_t));
  s.out = s.rows + Align256(pairs * sizeof(std::int32_t));
  s.active_experts = s.out + Align256(pairs * sizeof(std::int32_t));
  s.bytes = s.active_experts + Align256(s.groups * sizeof(std::uint32_t));
  const auto dec = DecoderOf(g.format);
  if ((dec == DecoderId::kAffineSplit || dec == DecoderId::kFp8ScaledSplit ||
       dec == DecoderId::kBf16Dense || dec == DecoderId::kNvfp4Split ||
       dec == DecoderId::kNvfp4Atoms) &&
      g.tokens > 16) {
    // Planning reserves the larger descriptor table for BM=64. At bind
    // the wide NVFP4 pipe can use fewer descriptors in that same space.
    const bool wide_nv = bf16_mma &&
                         (dec == DecoderId::kNvfp4Split || dec == DecoderId::kNvfp4Atoms) &&
                         pairs >= s.groups * kAffineGroupedPipeBM;
    s.tile_m = (dec == DecoderId::kAffineSplit || wide_nv) ? AffineGroupedPipeTileM(pairs, s.groups)
                                                           : kAffineGroupedPipeBM;
    const std::uint64_t max_tiles = MaxGroupedTiles(pairs, s.groups, s.tile_m);
    if (max_tiles > 0) {
      s.tile_descs = s.bytes;
      s.bytes = s.tile_descs + Align256(max_tiles * sizeof(GroupedTileDesc));
      s.tile_count = s.bytes;
      s.bytes = s.tile_count + Align256(sizeof(std::uint32_t));
    }
    if (dec == DecoderId::kAffineSplit && allow_x_bf16 && !g.x_bf16 &&
        (g.format.params.bits == 4 || g.format.params.bits == 5 || g.format.params.bits == 6 ||
         g.format.params.bits == 8) &&
        !g.format.params.zero_point && !g.format.params.f16_activations &&
        (g.format.params.group == 32U ||
         (g.format.params.group >= 64U && (g.format.params.group % 64U) == 0U)) &&
        (g.format.shape.ne[0] % 64U) == 0U) {
      s.x_bf16 = s.bytes;
      s.x_bf16_bytes = g.tokens * g.lanes * g.format.shape.ne[0] * sizeof(std::uint16_t);
      s.bytes = s.x_bf16 + Align256(s.x_bf16_bytes);
    }
  }
  if (pairs > kMultiCtaRouteMinPairs) {
    s.work_counts = s.bytes;
    s.bytes = s.work_counts + Align256(2 * experts * sizeof(std::int32_t));
  }
  if (dec == DecoderId::kAffinePermuted) {
    s.gather = s.bytes;
    s.gather_bytes = PermutedGroupedScratch(g.format.shape.ne[0], pairs);
    s.bytes = s.gather + Align256(s.gather_bytes);
  }
  if (dec == DecoderId::kFp8ScaledSplit && g.fp8_w8a8 && g.tokens > 16) {
    s.fp8_q_bytes = Fp8GroupedW8A8ScratchBytes(g.tokens * g.lanes, g.format.shape.ne[0]);
    if (s.fp8_q_bytes != 0) {
      s.fp8_q = s.bytes;
      s.bytes = s.fp8_q + Align256(s.fp8_q_bytes);
    }
  }
  return s;
}
// The resident experts' table: expert 0's operand and each part's pitch
// (every expert at one pitch a part from expert 0's, all of one geometry).
struct ExpertTable {
  Operand first{};
  std::uint64_t data = 0, scales = 0, tensor_scale = 0, biases = 0, input_order = 0;
};
std::expected<ExpertTable, Failure> TableOf(const Geometry& g) {
  const auto parts = Parts(g);
  if (!parts) return std::unexpected(parts.error());
  // Every expert's operand, checked, then expert 0's and each pointer's
  // pitch, which the device preparation moves by.
  const std::uint64_t experts = g.format.shape.ne[2];
  if (experts == 0 || experts > kMaxResidentExperts)
    return Reject("resident grouped experts outside the preparation's bound");
  std::vector<Operand> table(experts);
  if (!BindGroupedInto(g.format, std::span(*parts).first(g.count), table))
    return Reject("resident grouped part geometry is inconsistent");
  const auto at = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p); };
  const auto pitch = [&](auto member) -> std::optional<std::uint64_t> {
    const auto first = at(table[0].*member);
    const std::uint64_t step = experts > 1 ? at(table[1].*member) - first : 0;
    for (std::uint64_t e = 0; e != experts; ++e)
      if (at(table[e].*member) != (first == 0 ? 0 : first + (e * step))) return std::nullopt;
    return step;
  };
  const auto data = pitch(&Operand::data);
  const auto scales = pitch(&Operand::scales);
  const auto tensor_scale = pitch(&Operand::tensor_scale);
  const auto biases = pitch(&Operand::biases);
  const auto input_order = pitch(&Operand::input_order);  // kAffinePermuted's, else null
  if (!data || !scales || !tensor_scale || !biases || !input_order)
    return Reject("resident grouped experts are not at one pitch a part");
  // Every expert's geometry the first's (its pointers checked above).
  const auto same = [](const Operand& a, const Operand& b) {
    return a.k == b.k && a.rows == b.rows && a.rows_per_scale == b.rows_per_scale &&
           a.row_bytes == b.row_bytes && a.scale_row_bytes == b.scale_row_bytes &&
           a.group == b.group && a.bits == b.bits && a.scale_type == b.scale_type;
  };
  for (std::uint64_t e = 0; e != experts; ++e)
    if (!same(table[e], table[0])) return Reject("resident grouped experts differ in geometry");
  return ExpertTable{.first = table[0],
                     .data = *data,
                     .scales = *scales,
                     .tensor_scale = *tensor_scale,
                     .biases = *biases,
                     .input_order = *input_order};
}
class ResidentRuntime final : public SelectedLaunch {
 public:
  // Key matching a bound FP8 W8A8 down_proj (or down+combine) that consumes
  // gate_up's output buffer directly in contiguous expert-sorted FP8 layout.
  // Includes all reuse_route fields so a route mismatch can never trigger
  // fp8_sorted_out without a matching reuse_route handoff.
  struct Fp8SortedKey {
    const void* buf = nullptr;
    const std::int32_t* ids = nullptr;
    std::uint64_t ids_stride = 0;
    std::uint32_t used = 0;
    std::uint32_t tokens = 0;
    std::uint32_t experts = 0;
    std::uint32_t groups = 0;
    std::uint32_t tile_m = 0;
    std::int32_t* offsets = nullptr;
    std::uint32_t* active_experts = nullptr;
    std::int32_t* pair_out = nullptr;
    GroupedTileDesc* tile_descs = nullptr;
    std::uint32_t* tile_count = nullptr;
    std::uint64_t k = 0;
    bool operator==(const Fp8SortedKey&) const = default;
  };
  // Paired downstream down_proj (or down+combine) bound immediately after a
  // gate_up over the same route: lets gate_up's RouteKernel emit down_proj's
  // descriptors in the same single launch, eliminating RouteDescriptorsOnly.
  struct PairedDownTarget {
    const void* owner = nullptr;
    Operand first{};
    std::uint64_t data_pitch = 0;
    std::uint64_t scales_pitch = 0;
    std::uint64_t tensor_scale_pitch = 0;
    std::uint64_t biases_pitch = 0;
    std::uint64_t input_order_pitch = 0;
    float* y = nullptr;
    void* y_bf16 = nullptr;
    std::uint64_t y_bytes = 0;
    std::uint64_t y_stride = 0;
    std::uint32_t y_outputs = 0;
    const void* call_scratch = nullptr;
    std::uint64_t call_scratch_bytes = 0;
  };
  using PairedDownSlot = std::shared_ptr<std::optional<PairedDownTarget>>;
  struct PendingGlu {
    const void* y_buf = nullptr;
    const void* y_handle = nullptr;
    ir::TensorId y_id{};
    ResidentRoute route{};
    Operand* down_descriptors = nullptr;
    PairedDownSlot target_slot;
  };
  // Single-use route handoff across back-to-back (gate_up, down) calls sharing
  // the same router `ids` and workspace base (zero extra persistent memory).
  struct CachedRoute {
    bool valid = false;
    void* stream = nullptr;
    const std::int32_t* ids = nullptr;
    std::uint64_t ids_stride = 0;
    std::uint32_t used = 0;
    std::uint32_t tokens = 0;
    std::uint32_t experts = 0;
    std::uint32_t groups = 0;
    std::uint32_t tile_m = 0;
    std::int32_t* offsets = nullptr;
    std::uint32_t* active_experts = nullptr;
    std::int32_t* pair_out = nullptr;
    GroupedTileDesc* tile_descs = nullptr;
    std::uint32_t* tile_count = nullptr;
    Operand* down_descriptors = nullptr;
    const void* down_owner = nullptr;
  };
  // Single-use packed FP8 activation handoff across (gate_up -> down/combine).
  // Kept separate from `cached_route` because `buf` (`y_buf`) is a live
  // activation tensor outside the shared scratch pool: an intervening graph op
  // calling InvalidateScratchCache() clobbers route scratch, NOT `y_buf`.
  struct PendingFp8Sorted {
    bool valid = false;
    void* stream = nullptr;
    const void* owner = nullptr;
    const void* tensor_handle = nullptr;
    ir::TensorId tensor_id{};
    const void* buf = nullptr;
    std::uint64_t k = 0;
    const std::int32_t* ids = nullptr;
    std::uint64_t ids_stride = 0;
    std::uint32_t used = 0;
    std::uint32_t tokens = 0;
    std::uint32_t experts = 0;
    std::uint32_t groups = 0;
    std::uint32_t tile_m = 0;
  };
  ResidentRuntime(const SelectedSource* owner, providers::NativeStream stream, int device = 0,
                  bool mma = false)
      : SelectedLaunch(owner, stream), bf16_mma(mma), device_(device) {}
  const bool bf16_mma;
  ~ResidentRuntime() override {
    const std::scoped_lock lock(fitq_desc_mutex_);
    for (auto& slot : fitq_desc_slots_) {
      if (slot.device != nullptr) {
        (void)providers::GuardBlockingDriverCall();
        FreeFitqExpertDescsOnDevice(device_, slot.device);
        slot.device = nullptr;
      }
      if (slot.pinned != nullptr) {
        providers::FreePinned(slot.pinned);
        slot.pinned = nullptr;
      }
    }
  }
  bool faulted() const override { return failed; }
  bool capturable() const override { return !failed; }
  std::expected<void, Failure> BeforeReplay() override {
    if (failed) return Reject("resident grouped runtime faulted earlier");
    std::size_t count = 0;
    {
      const std::scoped_lock lock(fitq_desc_mutex_);
      count = fitq_desc_slots_.size();
    }
    for (std::size_t i = 0; i < count; ++i) {
      if (auto ok = EnsureFitqDescs(i, stream(), /*require_not_capturing=*/true); !ok)
        return std::unexpected(ok.error());
    }
    return {};
  }
  // Content-deduplicated persistent allocation at Bind() (zero stream queueing;
  // outside ScopedSubmitRegion). Device + pinned buffers live until ~ResidentRuntime()
  // after runner retirement; the one-time H2D CopyAsync happens in EnsureFitqDescs().
  std::expected<std::size_t, Failure> AddFitqDescTable(std::vector<FitqExpertDesc> descs) {
    const std::scoped_lock lock(fitq_desc_mutex_);
    const std::size_t bytes = descs.size() * sizeof(FitqExpertDesc);
    for (std::size_t i = 0; i < fitq_desc_slots_.size(); ++i) {
      const auto& existing = fitq_desc_slots_[i].host;
      if (existing.size() == descs.size() &&
          (bytes == 0 || std::memcmp(existing.data(), descs.data(), bytes) == 0)) {
        return i;
      }
    }
    FitqDescSlot slot{.host = std::move(descs), .bytes = bytes};
    if (bytes > 0) {
      if (!providers::GuardBlockingDriverCall().ok()) {
        return Reject("FITQ MoE descriptor allocation blocked by runtime guard");
      }
      auto d_ptr = AllocateFitqExpertDescsDevice(device_, bytes);
      if (!d_ptr) return Reject(d_ptr.error());
      auto pinned = providers::AllocatePinned(bytes);
      if (!pinned) {
        FreeFitqExpertDescsOnDevice(device_, *d_ptr);
        return Reject("FITQ MoE pinned descriptor allocation failed");
      }
      std::memcpy(*pinned, slot.host.data(), bytes);
      slot.device = *d_ptr;
      slot.pinned = *pinned;
      fitq_desc_bytes_ += bytes;
    } else {
      slot.uploaded = true;
    }
    const std::size_t idx = fitq_desc_slots_.size();
    fitq_desc_slots_.push_back(std::move(slot));
    return idx;
  }
  std::expected<const FitqExpertDesc*, Failure> EnsureFitqDescs(std::size_t slot_id,
                                                                providers::NativeStream s,
                                                                bool require_not_capturing) {
    const std::scoped_lock lock(fitq_desc_mutex_);
    if (slot_id >= fitq_desc_slots_.size()) return Reject("FITQ MoE descriptor slot invalid");
    auto& slot = fitq_desc_slots_[slot_id];
    if (slot.uploaded) return static_cast<const FitqExpertDesc*>(slot.device);
    if (auto ok = CheckFitqStreamNotCapturing(device_, s.handle); !ok) {
      if (require_not_capturing) return Reject(ok.error());
      // During CUDA graph capture, record the kernel with the stable device
      // pointer without queueing H2D copy; BeforeReplay() uploads before replay.
      return static_cast<const FitqExpertDesc*>(slot.device);
    }
    const auto copied = providers::CopyAsync(s, slot.device, slot.pinned, slot.bytes,
                                             providers::CopyKind::kHostToDevice);
    if (!copied.ok()) {
      failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown,
                                     .detail = "FITQ MoE async descriptor upload failed"});
    }
    slot.uploaded = true;
    return static_cast<const FitqExpertDesc*>(slot.device);
  }
  void InvalidateScratchCache() override {
    cached_route.valid = false;
    cached_route.down_descriptors = nullptr;
    cached_route.down_owner = nullptr;
  }
  void ClearDownOwner(const void* owner) {
    if (cached_route.down_owner == owner) {
      cached_route.down_descriptors = nullptr;
      cached_route.down_owner = nullptr;
    }
    if (pending_fp8_sorted.valid && pending_fp8_sorted.owner == owner) {
      pending_fp8_sorted = {};
    }
  }
  void SetPendingGlu(PendingGlu pending) {
    last_paired_glu_.reset();
    pending_glu_ = std::move(pending);
  }
  void ClearPendingGlu(const std::optional<PairedDownTarget>* slot) {
    if (pending_glu_ && pending_glu_->target_slot.get() == slot) pending_glu_.reset();
    if (last_paired_glu_ && last_paired_glu_->target_slot.get() == slot) last_paired_glu_.reset();
  }
  PairedDownSlot TryPairDown(const void* x_buf, const void* x_handle, ir::TensorId x_id,
                             const ResidentRoute& down_route, const PairedDownTarget& target) {
    if (!pending_glu_) {
      // A second reader bound to the previous GLU's output before any new GLU
      // writes that buffer: un-pair the previous GLU so it emits standard F32
      // readable by all consumers.
      if (last_paired_glu_ && x_buf != nullptr && last_paired_glu_->y_buf == x_buf &&
          x_handle != nullptr && last_paired_glu_->y_handle == x_handle) {
        last_paired_glu_->target_slot->reset();
        last_paired_glu_.reset();
      }
      return {};
    }
    if (!down_route.per_slot_input || x_buf == nullptr || pending_glu_->y_buf != x_buf ||
        x_handle == nullptr || pending_glu_->y_handle != x_handle || !pending_glu_->y_id.valid() ||
        pending_glu_->y_id != x_id || pending_glu_->down_descriptors == nullptr)
      return {};
    const auto& r = pending_glu_->route;
    if (r.ids != down_route.ids || r.ids_stride != down_route.ids_stride ||
        r.used != down_route.used || r.tokens != down_route.tokens ||
        r.experts != down_route.experts || r.groups != down_route.groups ||
        r.tile_m != down_route.tile_m || r.offsets != down_route.offsets ||
        r.active_experts != down_route.active_experts || r.pair_out != down_route.pair_out ||
        r.tile_descs != down_route.tile_descs || r.tile_count != down_route.tile_count)
      return {};
    auto slot = std::move(pending_glu_->target_slot);
    pending_glu_.reset();
    *slot = target;
    last_paired_glu_ = LastPairedGlu{.y_buf = x_buf, .y_handle = x_handle, .target_slot = slot};
    return slot;
  }
  void RegisterFp8DownConsumer(const Fp8SortedKey& key) { fp8_down_consumers_.push_back(key); }
  void UnregisterFp8DownConsumer(const Fp8SortedKey& key) {
    const auto it = std::ranges::find(fp8_down_consumers_, key);
    if (it != fp8_down_consumers_.end()) fp8_down_consumers_.erase(it);
  }
  bool HasFp8DownConsumer(const Fp8SortedKey& key) const {
    return std::ranges::find(fp8_down_consumers_, key) != fp8_down_consumers_.end();
  }
  void RegisterNonFp8SlotConsumer(const void* buf) { non_fp8_slot_consumers_.push_back(buf); }
  void UnregisterNonFp8SlotConsumer(const void* buf) {
    const auto it = std::ranges::find(non_fp8_slot_consumers_, buf);
    if (it != non_fp8_slot_consumers_.end()) non_fp8_slot_consumers_.erase(it);
  }
  bool HasNonFp8SlotConsumer(const void* buf) const {
    return std::ranges::find(non_fp8_slot_consumers_, buf) != non_fp8_slot_consumers_.end();
  }
  std::atomic<bool> failed{false};
  mutable CachedRoute cached_route{};
  mutable PendingFp8Sorted pending_fp8_sorted{};

 private:
  struct LastPairedGlu {
    const void* y_buf = nullptr;
    const void* y_handle = nullptr;
    PairedDownSlot target_slot;
  };
  struct FitqDescSlot {
    std::vector<FitqExpertDesc> host;
    void* pinned = nullptr;
    void* device = nullptr;
    std::size_t bytes = 0;
    bool uploaded = false;
  };
  int device_ = 0;
  std::mutex fitq_desc_mutex_;
  std::vector<FitqDescSlot> fitq_desc_slots_;
  std::uint64_t fitq_desc_bytes_ = 0;
  std::optional<PendingGlu> pending_glu_;
  std::optional<LastPairedGlu> last_paired_glu_;
  std::vector<Fp8SortedKey> fp8_down_consumers_;
  std::vector<const void*> non_fp8_slot_consumers_;
};
bool RangesOverlap(const void* a, std::uint64_t a_bytes, const void* b, std::uint64_t b_bytes) {
  if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}
bool EligibleForFp8SortedInput(const Geometry& g, const ResidentRoute& route, const void* x_buf) {
  const bool aligned16 = (reinterpret_cast<std::uintptr_t>(x_buf) & 15U) == 0U;
  const std::uint64_t need = Fp8SortedPayloadBytes(
      static_cast<std::uint64_t>(route.tokens) * route.used, g.format.shape.ne[0]);
  return route.per_slot_input && g.fp8_w8a8 && g.tokens > 16 && g.lanes == g.used && !g.x_bf16 &&
         x_buf != nullptr && aligned16 && need > 0U && g.x_bytes >= need &&
         !g.format.params.tensor_scale && (g.format.shape.ne[0] & 127U) == 0U &&
         DecoderOf(g.format) == DecoderId::kFp8ScaledSplit;
}
ResidentRuntime::Fp8SortedKey MakeFp8SortedKey(const void* buf, const ResidentRoute& route,
                                               std::uint64_t k) {
  return {.buf = buf,
          .ids = route.ids,
          .ids_stride = route.ids_stride,
          .used = route.used,
          .tokens = route.tokens,
          .experts = route.experts,
          .groups = route.groups,
          .tile_m = route.tile_m,
          .offsets = route.offsets,
          .active_experts = route.active_experts,
          .pair_out = route.pair_out,
          .tile_descs = route.tile_descs,
          .tile_count = route.tile_count,
          .k = k};
}
bool CanReuseCachedRoute(const ResidentRoute& run_route, const ResidentRuntime::CachedRoute& cached,
                         void* stream_handle) {
  return run_route.per_slot_input && cached.valid && cached.stream == stream_handle &&
         cached.ids == run_route.ids && cached.ids_stride == run_route.ids_stride &&
         cached.used == run_route.used && cached.tokens == run_route.tokens &&
         cached.experts == run_route.experts && cached.groups == run_route.groups &&
         cached.tile_m == run_route.tile_m && cached.offsets == run_route.offsets &&
         cached.active_experts == run_route.active_experts &&
         cached.pair_out == run_route.pair_out && cached.tile_descs == run_route.tile_descs &&
         cached.tile_count == run_route.tile_count;
}
bool CanConsumePendingFp8Sorted(const Geometry& g, const ResidentRoute& run_route,
                                const void* x_buf, const void* consumer_owner,
                                const ResidentRuntime::PendingFp8Sorted& pending,
                                void* stream_handle) {
  return pending.valid && pending.owner == consumer_owner && pending.tensor_handle != nullptr &&
         pending.tensor_handle == g.x.handle() && pending.tensor_id.valid() &&
         pending.tensor_id == g.x_id && EligibleForFp8SortedInput(g, run_route, x_buf) &&
         pending.stream == stream_handle && pending.buf == x_buf &&
         pending.k == g.format.shape.ne[0] && pending.ids == run_route.ids &&
         pending.ids_stride == run_route.ids_stride && pending.used == run_route.used &&
         pending.tokens == run_route.tokens && pending.experts == run_route.experts &&
         pending.groups == run_route.groups && pending.tile_m == run_route.tile_m;
}
class ResidentBoundCall final : public BoundSelectedCall {
 public:
  ResidentBoundCall(ResidentRuntime& r, Geometry g, ResidentRoute route, void* gather,
                    std::uint64_t gather_bytes)
      : runtime_(r), geometry_(g), route_(route), gather_(gather), gather_bytes_(gather_bytes) {
    const void* const x_buf = DataOf(geometry_.x);
    if (EligibleForFp8SortedInput(geometry_, route_, x_buf)) {
      fp8_sorted_key_ = MakeFp8SortedKey(x_buf, route_, geometry_.format.shape.ne[0]);
      runtime_.RegisterFp8DownConsumer(*fp8_sorted_key_);
    } else if (route_.per_slot_input && x_buf != nullptr) {
      non_fp8_slot_buf_ = x_buf;
      runtime_.RegisterNonFp8SlotConsumer(non_fp8_slot_buf_);
    }
    paired_down_slot_ = runtime_.TryPairDown(
        x_buf, geometry_.x.handle(), geometry_.x_id, route_,
        ResidentRuntime::PairedDownTarget{.owner = this,
                                          .first = route_.first,
                                          .data_pitch = route_.data_pitch,
                                          .scales_pitch = route_.scales_pitch,
                                          .tensor_scale_pitch = route_.tensor_scale_pitch,
                                          .biases_pitch = route_.biases_pitch,
                                          .input_order_pitch = route_.input_order_pitch,
                                          .y = route_.y,
                                          .y_bf16 = route_.y_bf16,
                                          .y_bytes = geometry_.y_bytes,
                                          .y_stride = route_.y_stride,
                                          .y_outputs = route_.y_outputs,
                                          .call_scratch = gather_,
                                          .call_scratch_bytes = gather_bytes_});
  }
  ~ResidentBoundCall() override {
    runtime_.ClearDownOwner(this);
    if (paired_down_slot_) paired_down_slot_->reset();
    if (fp8_sorted_key_) runtime_.UnregisterFp8DownConsumer(*fp8_sorted_key_);
    if (non_fp8_slot_buf_ != nullptr) runtime_.UnregisterNonFp8SlotConsumer(non_fp8_slot_buf_);
  }
  bool PreservesScratchCache() const override { return true; }
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    const auto& g = geometry_;
    if (runtime_.failed || !runtime_.OwnsStream(stream))
      return Reject("resident grouped runtime or stream differs");
    if (auto parts = Parts(g); !parts) return std::unexpected(parts.error());
    const auto fail = [&](std::string detail) -> std::expected<void, Failure> {
      runtime_.failed = true;
      runtime_.pending_fp8_sorted = {};
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = std::move(detail)});
    };
    ResidentRoute run_route = route_;
    const auto& cached = runtime_.cached_route;
    const bool reuse_route = CanReuseCachedRoute(run_route, cached, stream.handle);
    const void* const x_buf = DataOf(g.x);
    const bool use_fp8_sorted = CanConsumePendingFp8Sorted(
        g, run_route, x_buf, this, runtime_.pending_fp8_sorted, stream.handle);
    const bool use_fused_down =
        reuse_route && cached.down_descriptors != nullptr && cached.down_owner == this;
    Operand* const fused_down_descriptors = use_fused_down ? cached.down_descriptors : nullptr;
    // Single-use handoff from gate_up -> down within one MoE layer.
    runtime_.cached_route.valid = false;
    runtime_.cached_route.down_descriptors = nullptr;
    runtime_.cached_route.down_owner = nullptr;
    if (use_fp8_sorted ||
        (runtime_.pending_fp8_sorted.valid &&
         RangesOverlap(
             runtime_.pending_fp8_sorted.buf,
             Fp8SortedPayloadBytes(static_cast<std::uint64_t>(runtime_.pending_fp8_sorted.tokens) *
                                       runtime_.pending_fp8_sorted.used,
                                   runtime_.pending_fp8_sorted.k),
             DataOf(g.y), g.y_bytes))) {
      runtime_.pending_fp8_sorted = {};
    }
    const std::int32_t* pair_out_for_run = run_route.pair_out;
    if (use_fused_down) {
      run_route.descriptors = fused_down_descriptors;
      run_route.pair_rows = run_route.pair_out;
    } else if (reuse_route) {
      run_route.pair_rows = run_route.pair_out;
      if (auto prepared = PrepareResidentDescriptorsOnly(run_route, stream.handle); !prepared)
        return fail(prepared.error());
    } else {
      if (auto prepared = PrepareResidentRoute(run_route, stream.handle); !prepared)
        return fail(prepared.error());
      if (use_fp8_sorted) {
        // RouteKernel's atomicAdd scatter order is non-deterministic; recover
        // gate_up's exact sorted-row -> output-slot mapping stored in x_buf.
        const auto* const x_bytes = static_cast<const std::uint8_t*>(x_buf);
        pair_out_for_run = reinterpret_cast<const std::int32_t*>(
            x_bytes + Fp8GroupedW8A8ScratchBytes(g.tokens * g.used, g.format.shape.ne[0]));
      }
    }
    auto one = g.format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;
    const auto result =
        RunGrouped({.format = one,
                    .experts = run_route.descriptors,
                    .experts_count = run_route.groups,
                    .first = 0,
                    .outputs = g.format.shape.ne[1],
                    .offsets = run_route.offsets,
                    .pair_rows = run_route.pair_rows,
                    .pair_out = pair_out_for_run,
                    .tile_descs = run_route.tile_descs,
                    .tile_count = run_route.tile_count,
                    .tile_m = run_route.tile_m,
                    .pairs = g.tokens * g.used,
                    .x = g.x_bf16 ? nullptr : static_cast<const float*>(DataOf(g.x)),
                    .x_bf16 = g.x_bf16 ? DataOf(g.x) : nullptr,
                    .x_rows = g.tokens * g.lanes,
                    .x_stride = g.format.shape.ne[0],
                    .y = g.y_bf16 ? nullptr : static_cast<float*>(DataOf(g.y)),
                    .y_bf16 = g.y_bf16 ? DataOf(g.y) : nullptr,
                    .y_rows = g.tokens * g.used,
                    .y_stride = g.format.shape.ne[1],
                    .rows_hint = g.tokens,
                    .by_rows = g.by_rows,
                    .fp8_w8a8 = g.fp8_w8a8,
                    .fp8_sorted_in = use_fp8_sorted,
                    .scratch = gather_,
                    .scratch_bytes = gather_bytes_},
                   stream.handle);
    if (!result) return fail(result.error());
    return {};
  }

 private:
  ResidentRuntime& runtime_;
  Geometry geometry_;
  ResidentRoute route_;
  void* gather_ = nullptr;
  std::uint64_t gather_bytes_ = 0;
  std::optional<ResidentRuntime::Fp8SortedKey> fp8_sorted_key_;
  const void* non_fp8_slot_buf_ = nullptr;
  ResidentRuntime::PairedDownSlot paired_down_slot_;
};
struct BuiltFitqDescs {
  std::vector<FitqExpertDesc> descs;
  std::array<std::uint64_t, format::PartList::kMax> bound_bases{};
  const void* shared_in_signs = nullptr;
  bool per_expert_in_signs = false;
  bool any_a8 = false;
  bool any_a16 = false;
};

std::expected<BuiltFitqDescs, Failure> BuildFitqExpertDescs(const Geometry& g) {
  const std::uint32_t experts = static_cast<std::uint32_t>(g.format.shape.ne[2]);
  if (experts == 0 || experts > kMaxResidentExperts)
    return Reject("FITQ resident grouped experts outside bound");
  const auto parts = Parts(g);
  if (!parts) return std::unexpected(parts.error());
  BuiltFitqDescs out;
  for (std::size_t i = 0; i < g.count; ++i) {
    out.bound_bases[i] = (*parts)[i].address;
    if (!g.part_slices[i].empty() && g.part_slices[i].size() != experts) {
      return Reject("FITQ resident grouped slice vector length differs from expert count");
    }
  }
  auto one_fmt = g.format;
  one_fmt.shape.rank = 2;
  one_fmt.shape.ne[2] = 1;
  const auto base_extents = format::PartsOf(one_fmt);
  if (!base_extents) return Reject("FITQ resident grouped base format parts invalid");

  struct SliceInterval {
    std::uint64_t addr = 0;
    std::uint64_t end = 0;
    format::PartRole role = format::PartRole::kData;
  };
  std::vector<SliceInterval> intervals;
  intervals.reserve(static_cast<std::size_t>(experts) * g.count);
  out.descs.resize(experts);
  bool have_in = false;
  for (std::uint32_t e = 0; e < experts; ++e) {
    FitqExpertDesc d{};
    const format::TensorFormat* ef = nullptr;
    std::uint64_t code_bytes = 0;
    std::uint64_t scale_bytes = 0;
    std::uint64_t in_bytes = 0;
    std::uint64_t out_bytes = 0;
    std::array<const format::TensorFormat*, format::PartList::kMax> slice_fmts{};
    for (std::size_t p = 0; p < g.count; ++p) {
      const auto& sl = g.part_slices[p];
      const auto role = (*parts)[p].role;
      std::uint64_t addr = 0;
      std::uint64_t bytes = 0;
      if (!sl.empty()) {
        addr = (*parts)[p].address + sl[e].offset;
        bytes = sl[e].bytes;
        slice_fmts[p] = &sl[e].format;
      } else {
        const auto ext = base_extents->Find(role);
        if (!ext) return Reject("FITQ resident grouped missing base part extent");
        addr = (*parts)[p].address + (static_cast<std::uint64_t>(e) * (*parts)[p].matrix_pitch);
        bytes = ext->bytes;
      }
      if (bytes > UINT64_MAX - addr) {
        return Reject("FITQ resident grouped slice address overflows");
      }
      intervals.push_back(SliceInterval{.addr = addr, .end = addr + bytes, .role = role});
      const void* ptr = reinterpret_cast<const void*>(addr);  // NOLINT(performance-no-int-to-ptr)
      switch (role) {
        case format::PartRole::kCodes:
          d.streams = ptr;
          code_bytes = bytes;
          ef = slice_fmts[p] != nullptr ? slice_fmts[p] : &g.format;
          break;
        case format::PartRole::kBlockScales:
          d.s_row = ptr;
          scale_bytes = bytes;
          break;
        case format::PartRole::kInputSigns:
          d.in_signs = ptr;
          in_bytes = bytes;
          if (!have_in) {
            out.shared_in_signs = ptr;
            have_in = true;
          } else if (ptr != out.shared_in_signs) {
            out.per_expert_in_signs = true;
          }
          break;
        case format::PartRole::kOutputSigns:
          d.out_signs = ptr;
          out_bytes = bytes;
          break;
        default:
          return Reject("FITQ resident grouped unexpected part role");
      }
    }
    if (!d.streams || !d.s_row || !ef) {
      return Reject("FITQ resident grouped missing codes or scales");
    }
    if (ef->shape.ne[0] != g.format.shape.ne[0] || ef->shape.ne[1] != g.format.shape.ne[1]) {
      return Reject("FITQ resident grouped expert K or N differs from layer");
    }
    const auto& fp = ef->params;
    if (fp.fitq_code != format::FitqCode::kPlain8 && !format::IsFitqTrellisCode(fp.fitq_code)) {
      return Reject("FITQ resident grouped unsupported expert code");
    }
    if (fp.rot_in != g.format.params.rot_in || fp.rot_out != g.format.params.rot_out ||
        fp.fitq_a8_block_size != g.format.params.fitq_a8_block_size) {
      return Reject(
          "FITQ resident grouped expert rot_in, rot_out or a8_block_size differs from layer");
    }
    for (std::size_t p = 0; p < g.count; ++p) {
      const auto* sf = slice_fmts[p];
      if (!sf || (*parts)[p].role == format::PartRole::kCodes) continue;
      const auto& sp = sf->params;
      if (sf->encoding != ef->encoding || sf->layout != ef->layout ||
          sf->shape.ne[0] != ef->shape.ne[0] || sf->shape.ne[1] != ef->shape.ne[1] ||
          sp.fitq_code != fp.fitq_code || sp.fitq_scale != fp.fitq_scale ||
          sp.rot_in != fp.rot_in || sp.rot_out != fp.rot_out ||
          sp.fitq_a8_block_size != fp.fitq_a8_block_size ||
          sp.fitq_input_major != fp.fitq_input_major || sp.fitq_a16_only != fp.fitq_a16_only ||
          sp.unit_bits != fp.unit_bits) {
        return Reject("FITQ resident grouped cross-part slice format mismatch");
      }
    }
    const std::uintptr_t streams_addr = reinterpret_cast<std::uintptr_t>(d.streams);
    const std::uintptr_t s_row_addr = reinterpret_cast<std::uintptr_t>(d.s_row);
    const std::uintptr_t in_addr = reinterpret_cast<std::uintptr_t>(d.in_signs);
    const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(d.out_signs);
    const std::uintptr_t code_align = 4U;
    const std::uintptr_t scale_align = fp.fitq_scale == format::AffineScale::kF32 ? 4U : 2U;
    if ((streams_addr % code_align) != 0U || (s_row_addr % scale_align) != 0U ||
        (d.in_signs != nullptr && (in_addr % 4U) != 0U) ||
        (d.out_signs != nullptr && (out_addr % 4U) != 0U)) {
      return Reject("FITQ resident grouped expert slice pointer is misaligned");
    }
    const std::uint64_t expected_scale_bytes =
        g.format.shape.ne[1] * (fp.fitq_scale == format::AffineScale::kF32 ? 4ULL : 2ULL);
    if (code_bytes == 0 || scale_bytes != expected_scale_bytes ||
        (d.in_signs != nullptr && in_bytes < ((g.format.shape.ne[0] + 31ULL) / 32ULL) * 4ULL) ||
        (d.out_signs != nullptr && out_bytes < ((g.format.shape.ne[1] + 31ULL) / 32ULL) * 4ULL)) {
      return Reject("FITQ resident grouped expert slice byte size mismatch");
    }
    d.unit = fp.fitq_code == format::FitqCode::kPlain8 ? 1.0F : std::bit_cast<float>(fp.unit_bits);
    d.code = static_cast<std::uint8_t>(fp.fitq_code);
    d.scale_is_f32 = fp.fitq_scale == format::AffineScale::kF32 ? 1U : 0U;
    d.input_major = fp.fitq_input_major ? 1U : 0U;
    d.a16_only = fp.fitq_a16_only ? 1U : 0U;
    d.rot_in = fp.rot_in;
    d.rot_out = fp.rot_out;
    d.a8_block_size = fp.fitq_a8_block_size;
    if (d.a16_only)
      out.any_a16 = true;
    else
      out.any_a8 = true;
    out.descs[e] = d;
  }

  std::ranges::sort(intervals, [](const SliceInterval& a, const SliceInterval& b) {
    if (a.addr != b.addr) return a.addr < b.addr;
    if (a.end != b.end) return a.end < b.end;
    return static_cast<int>(a.role) < static_cast<int>(b.role);
  });
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    const auto& prev = intervals[i - 1];
    const auto& cur = intervals[i];
    if (cur.addr < prev.end) {
      const bool shared_sign = cur.role == prev.role &&
                               (cur.role == format::PartRole::kInputSigns ||
                                cur.role == format::PartRole::kOutputSigns) &&
                               cur.addr == prev.addr && cur.end == prev.end;
      if (!shared_sign) {
        return Reject("FITQ resident grouped expert slices overlap");
      }
    }
  }
  return out;
}

class FitqResidentBoundCall final : public BoundSelectedCall {
 public:
  FitqResidentBoundCall(ResidentRuntime& r, Geometry g, ResidentRoute route, std::size_t desc_slot,
                        const void* shared_in_signs, bool per_expert_in_signs, bool mixed_a16,
                        bool all_a16, void* moe_scratch, std::uint64_t moe_scratch_bytes,
                        std::array<std::uint64_t, format::PartList::kMax> bound_bases)
      : runtime_(r),
        geometry_(std::move(g)),
        route_(route),
        desc_slot_(desc_slot),
        shared_in_signs_(shared_in_signs),
        per_expert_in_signs_(per_expert_in_signs),
        mixed_a16_(mixed_a16),
        all_a16_(all_a16),
        moe_scratch_(moe_scratch),
        moe_scratch_bytes_(moe_scratch_bytes),
        bound_bases_(bound_bases) {}

  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.failed || !runtime_.OwnsStream(stream))
      return Reject("FITQ resident grouped runtime or stream differs");
    const auto parts = Parts(geometry_);
    if (!parts) return std::unexpected(parts.error());
    // FitqExpertDesc bakes each expert's absolute device pointer at Bind(); reject if any
    // backing part base moved or remapped so stale descriptors can never be dereferenced.
    for (std::size_t i = 0; i < geometry_.count; ++i) {
      if ((*parts)[i].address != bound_bases_[i]) {
        return Reject("FITQ resident grouped weight base address changed after bind");
      }
    }
    const auto d_descs =
        runtime_.EnsureFitqDescs(desc_slot_, stream, /*require_not_capturing=*/false);
    if (!d_descs) return std::unexpected(d_descs.error());
    const auto fail = [&](std::string detail) -> std::expected<void, Failure> {
      runtime_.failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = std::move(detail)});
    };
    ResidentRoute run_route = route_;
    run_route.ids = static_cast<const std::int32_t*>(DataOf(geometry_.ids));
    run_route.y = static_cast<float*>(DataOf(geometry_.y));
    if (auto st = PrepareResidentRoute(run_route, stream.handle); !st) return fail(st.error());
    const auto& fp = geometry_.format.params;
    const std::uint64_t pairs = geometry_.used * geometry_.tokens;
    const std::uint64_t x_rows = geometry_.lanes != 1 ? pairs : geometry_.tokens;
    const FitqMoeOperands fop{
        .experts = static_cast<std::uint32_t>(geometry_.format.shape.ne[2]),
        .n = geometry_.format.shape.ne[1],
        .k = geometry_.format.shape.ne[0],
        .rot_in = fp.rot_in,
        .rot_out = fp.rot_out,
        .a8_block_size = fp.fitq_a8_block_size,
        .a16_only = all_a16_ || fp.rot_in <= 1U,
        .per_expert_in_signs = per_expert_in_signs_,
        .mixed_a16 = mixed_a16_,
        .desc = *d_descs,
        .in_signs = per_expert_in_signs_ ? nullptr : shared_in_signs_,
        .out_signs = nullptr,
        .group_offsets = reinterpret_cast<const std::uint32_t*>(run_route.offsets),
        .row_indices = run_route.pair_rows,
        .pair_out = run_route.pair_out,
        .active_experts = run_route.active_experts,
        .num_groups = run_route.groups,
        .pairs = pairs,
        .x = static_cast<const float*>(DataOf(geometry_.x)),
        .x_rows = x_rows,
        .x_stride = geometry_.format.shape.ne[0],
        .y = static_cast<float*>(DataOf(geometry_.y)),
        .y_stride = geometry_.format.shape.ne[1],
        .scratch = moe_scratch_,
        .scratch_bytes = moe_scratch_bytes_,
        .single_token = geometry_.tokens == 1,
    };
    const std::uint32_t dev_features = execution::FeaturesForArch(AffineDeviceArch());
    if (auto st = RunFitqMoeGrouped(fop, dev_features, stream.handle); !st) return fail(st.error());
    return {};
  }

 private:
  ResidentRuntime& runtime_;
  Geometry geometry_;
  ResidentRoute route_;
  std::size_t desc_slot_ = 0;
  const void* shared_in_signs_ = nullptr;
  bool per_expert_in_signs_ = false;
  bool mixed_a16_ = false;
  bool all_a16_ = false;
  void* moe_scratch_ = nullptr;
  std::uint64_t moe_scratch_bytes_ = 0;
  std::array<std::uint64_t, format::PartList::kMax> bound_bases_{};
};

class FitqResidentCall final : public SelectedCall {
 public:
  FitqResidentCall(const SelectedSource* owner, Geometry geometry, base::Sha256Digest identity)
      : SelectedCall(owner), geometry_(std::move(geometry)), identity_(identity) {}

  struct FitqFlags {
    bool per_expert_in_signs = false;
    bool mixed_a16 = false;
    bool all_a16 = false;
  };
  static FitqFlags AnalyzeFlags(const Geometry& g) {
    const std::uint32_t experts = static_cast<std::uint32_t>(g.format.shape.ne[2]);
    bool any_a8 = false;
    bool any_a16 = false;
    bool per_in = false;
    std::uint64_t first_in_off = 0;
    bool have_in = false;
    for (std::size_t p = 0; p < g.count; ++p) {
      const auto role = g.parts[p].role;
      const auto& sl = g.part_slices[p];
      if (!sl.empty() && sl.size() != experts) continue;
      if (role == format::PartRole::kCodes && !sl.empty()) {
        for (std::uint32_t e = 0; e < experts; ++e) {
          if (sl[e].format.params.fitq_a16_only)
            any_a16 = true;
          else
            any_a8 = true;
        }
      } else if (role == format::PartRole::kInputSigns) {
        if (!sl.empty()) {
          for (std::uint32_t e = 0; e < experts; ++e) {
            if (!have_in) {
              first_in_off = sl[e].offset;
              have_in = true;
            } else if (sl[e].offset != first_in_off) {
              per_in = true;
            }
          }
        } else if (experts > 1) {
          // Uniform pitched input signs: assume distinct per expert unless proven equal.
          per_in = true;
        }
      }
    }
    if (!any_a8 && !any_a16) {
      any_a16 = g.format.params.fitq_a16_only;
      any_a8 = !any_a16;
    }
    return FitqFlags{.per_expert_in_signs = per_in,
                     .mixed_a16 = any_a8 && any_a16,
                     .all_a16 = any_a16 && !any_a8};
  }

  std::uint64_t moe_scratch_bytes() const {
    const auto flags = AnalyzeFlags(geometry_);
    const auto& fp = geometry_.format.params;
    const std::uint64_t pairs = geometry_.used * geometry_.tokens;
    const std::uint64_t x_rows = geometry_.lanes != 1 ? pairs : geometry_.tokens;
    const bool a16_only = flags.all_a16 || fp.rot_in <= 1U;
    return Align256(FitqMoeScratchBytes(x_rows, geometry_.format.shape.ne[0], fp.fitq_a8_block_size,
                                        a16_only, pairs, flags.per_expert_in_signs,
                                        flags.mixed_a16));
  }
  std::uint64_t scratch_bytes() const override {
    return ScratchOf(geometry_).bytes + moe_scratch_bytes();
  }
  std::uint64_t host_bytes() const override {
    return 8192 + (geometry_.format.shape.ne[2] * sizeof(FitqExpertDesc));
  }
  std::uint64_t launches() const override {
    const auto s = ScratchOf(geometry_);
    const auto flags = AnalyzeFlags(geometry_);
    const auto& fp = geometry_.format.params;
    const bool per_pair = flags.per_expert_in_signs || flags.mixed_a16;
    const bool whole_vec_a8 =
        !per_pair && !flags.all_a16 && fp.rot_in > 1U && fp.fitq_a8_block_size == 0U;
    return (s.work_counts != 0 ? 3U : 1U) + (whole_vec_a8 ? 2U : 1U) + 1U;
  }
  bool lane_safe() const override { return false; }

  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    const auto& g = geometry_;
    const auto r_scratch = ScratchOf(g);
    const std::uint64_t m_bytes = moe_scratch_bytes();
    const std::uint64_t total_bytes = r_scratch.bytes + m_bytes;
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGrouped || DecoderOf(g.format) != native->gate ||
        workspace.base == 0 || workspace.base % 256 || workspace.bytes < total_bytes)
      return Reject("FITQ resident grouped selection lacks its declaration or its scratch");
    if (g.lanes != 1 && g.lanes != g.used)
      return Reject("FITQ resident grouped input is neither a row a token nor a row a slot");
    auto built = BuildFitqExpertDescs(g);
    if (!built) return std::unexpected(built.error());
    const std::uint32_t experts = static_cast<std::uint32_t>(g.format.shape.ne[2]);

    auto& runtime = static_cast<ResidentRuntime&>(launch);
    auto desc_slot = runtime.AddFitqDescTable(std::move(built->descs));
    if (!desc_slot) return std::unexpected(desc_slot.error());

    // Dummy first operand for PrepareResidentRoute (it only writes active_experts, offsets,
    // pair_rows, pair_out; FitqMoeGroupedKernel reads `d_descs` indexed by `active_experts`).
    ResidentRoute route{
        .first = Operand{},
        .data_pitch = 0,
        .scales_pitch = 0,
        .tensor_scale_pitch = 0,
        .biases_pitch = 0,
        .input_order_pitch = 0,
        .experts = experts,
        .ids = static_cast<const std::int32_t*>(DataOf(g.ids)),
        .ids_stride = g.ids_stride,
        .used = static_cast<std::uint32_t>(g.used),
        .tokens = static_cast<std::uint32_t>(g.tokens),
        .per_slot_input = g.lanes != 1,
        .groups = static_cast<std::uint32_t>(r_scratch.groups),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .descriptors = reinterpret_cast<Operand*>(workspace.base),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .offsets = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.offsets),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_rows = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.rows),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_out = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.out),
        .y = static_cast<float*>(DataOf(g.y)),
        .y_bf16 = nullptr,
        .y_stride = g.format.shape.ne[1],
        .y_outputs = static_cast<std::uint32_t>(g.format.shape.ne[1]),
        .work_counts =
            r_scratch.work_counts != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.work_counts)
                : nullptr,
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .active_experts =
            reinterpret_cast<std::uint32_t*>(workspace.base + r_scratch.active_experts),
    };
    void* const moe_scratch = reinterpret_cast<void*>(workspace.base + r_scratch.bytes);  // NOLINT
    return std::make_unique<FitqResidentBoundCall>(
        runtime, g, route, *desc_slot, built->shared_in_signs, built->per_expert_in_signs,
        built->any_a8 && built->any_a16, built->any_a16 && !built->any_a8, moe_scratch, m_bytes,
        built->bound_bases);
  }

 private:
  Geometry geometry_;
  base::Sha256Digest identity_;
};

struct GluGeometry {
  Geometry gate, up;
  std::uint8_t glu = 0;
  float limit = 0.0f;
  float up_limit = 0.0f;
  TensorRef gate_scale{}, up_scale;
  std::uint64_t up_scale_bytes = 0;
};

class FitqResidentGluBoundCall final : public BoundSelectedCall {
 public:
  FitqResidentGluBoundCall(ResidentRuntime& r, GluGeometry g, ResidentRoute route,
                           std::size_t gate_desc_slot, std::size_t up_desc_slot,
                           const void* gate_shared_in_signs, const void* up_shared_in_signs,
                           bool per_expert_in_signs, bool shared_gate_up_in_signs, bool mixed_a16,
                           bool all_a16, void* moe_scratch, std::uint64_t moe_scratch_bytes,
                           std::array<std::uint64_t, format::PartList::kMax> gate_bound_bases,
                           std::array<std::uint64_t, format::PartList::kMax> up_bound_bases)
      : runtime_(r),
        geometry_(std::move(g)),
        route_(route),
        gate_desc_slot_(gate_desc_slot),
        up_desc_slot_(up_desc_slot),
        gate_shared_in_signs_(gate_shared_in_signs),
        up_shared_in_signs_(up_shared_in_signs),
        per_expert_in_signs_(per_expert_in_signs),
        shared_gate_up_in_signs_(shared_gate_up_in_signs),
        mixed_a16_(mixed_a16),
        all_a16_(all_a16),
        moe_scratch_(moe_scratch),
        moe_scratch_bytes_(moe_scratch_bytes),
        gate_bound_bases_(gate_bound_bases),
        up_bound_bases_(up_bound_bases) {}

  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    if (runtime_.failed || !runtime_.OwnsStream(stream))
      return Reject("FITQ resident grouped GLU runtime or stream differs");
    const auto g_parts = Parts(geometry_.gate);
    if (!g_parts) return std::unexpected(g_parts.error());
    const auto u_parts = Parts(geometry_.up);
    if (!u_parts) return std::unexpected(u_parts.error());
    for (std::size_t i = 0; i < geometry_.gate.count; ++i) {
      if ((*g_parts)[i].address != gate_bound_bases_[i]) {
        return Reject("FITQ resident grouped GLU gate base address changed after bind");
      }
    }
    for (std::size_t i = 0; i < geometry_.up.count; ++i) {
      if ((*u_parts)[i].address != up_bound_bases_[i]) {
        return Reject("FITQ resident grouped GLU up base address changed after bind");
      }
    }
    const auto d_gate =
        runtime_.EnsureFitqDescs(gate_desc_slot_, stream, /*require_not_capturing=*/false);
    if (!d_gate) return std::unexpected(d_gate.error());
    const auto d_up =
        runtime_.EnsureFitqDescs(up_desc_slot_, stream, /*require_not_capturing=*/false);
    if (!d_up) return std::unexpected(d_up.error());
    const auto fail = [&](std::string detail) -> std::expected<void, Failure> {
      runtime_.failed = true;
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = std::move(detail)});
    };
    ResidentRoute run_route = route_;
    run_route.ids = static_cast<const std::int32_t*>(DataOf(geometry_.gate.ids));
    run_route.y = static_cast<float*>(DataOf(geometry_.gate.y));
    if (auto st = PrepareResidentRoute(run_route, stream.handle); !st) return fail(st.error());
    const auto& g = geometry_.gate;
    const auto& fp = g.format.params;
    const std::uint64_t pairs = g.used * g.tokens;
    const FitqMoeGluOperands fop{
        .experts = static_cast<std::uint32_t>(g.format.shape.ne[2]),
        .n = g.format.shape.ne[1],
        .k = g.format.shape.ne[0],
        .rot_in = fp.rot_in,
        .rot_out = fp.rot_out,
        .a8_block_size = fp.fitq_a8_block_size,
        .a16_only = all_a16_ || fp.rot_in <= 1U,
        .per_expert_in_signs = per_expert_in_signs_,
        .shared_gate_up_in_signs = shared_gate_up_in_signs_,
        .mixed_a16 = mixed_a16_,
        .glu = geometry_.glu,
        .limit = geometry_.limit,
        .up_limit = geometry_.up_limit,
        .gate_desc = *d_gate,
        .up_desc = *d_up,
        .gate_in_signs = per_expert_in_signs_ ? nullptr : gate_shared_in_signs_,
        .up_in_signs = per_expert_in_signs_ ? nullptr : up_shared_in_signs_,
        .gate_out_signs = nullptr,
        .up_out_signs = nullptr,
        .group_offsets = reinterpret_cast<const std::uint32_t*>(run_route.offsets),
        .row_indices = run_route.pair_rows,
        .pair_out = run_route.pair_out,
        .active_experts = run_route.active_experts,
        .num_groups = run_route.groups,
        .pairs = pairs,
        .x = static_cast<const float*>(DataOf(g.x)),
        .x_rows = g.tokens,
        .x_stride = g.format.shape.ne[0],
        .y = static_cast<float*>(DataOf(g.y)),
        .y_stride = g.format.shape.ne[1],
        .scratch = moe_scratch_,
        .scratch_bytes = moe_scratch_bytes_,
    };
    const std::uint32_t dev_features = execution::FeaturesForArch(AffineDeviceArch());
    if (auto st = RunFitqMoeGluGrouped(fop, dev_features, stream.handle); !st)
      return fail(st.error());
    return {};
  }

 private:
  ResidentRuntime& runtime_;
  GluGeometry geometry_;
  ResidentRoute route_;
  std::size_t gate_desc_slot_ = 0;
  std::size_t up_desc_slot_ = 0;
  const void* gate_shared_in_signs_ = nullptr;
  const void* up_shared_in_signs_ = nullptr;
  bool per_expert_in_signs_ = false;
  bool shared_gate_up_in_signs_ = false;
  bool mixed_a16_ = false;
  bool all_a16_ = false;
  void* moe_scratch_ = nullptr;
  std::uint64_t moe_scratch_bytes_ = 0;
  std::array<std::uint64_t, format::PartList::kMax> gate_bound_bases_{};
  std::array<std::uint64_t, format::PartList::kMax> up_bound_bases_{};
};

class FitqResidentGluCall final : public SelectedCall {
 public:
  FitqResidentGluCall(const SelectedSource* owner, GluGeometry geometry,
                      base::Sha256Digest identity)
      : SelectedCall(owner), geometry_(std::move(geometry)), identity_(identity) {}

  std::uint64_t moe_scratch_bytes() const {
    const auto gf = FitqResidentCall::AnalyzeFlags(geometry_.gate);
    const auto uf = FitqResidentCall::AnalyzeFlags(geometry_.up);
    const auto& fp = geometry_.gate.format.params;
    const std::uint64_t pairs = geometry_.gate.used * geometry_.gate.tokens;
    const bool per_in = gf.per_expert_in_signs || uf.per_expert_in_signs;
    const bool mixed_a16 = gf.mixed_a16 || uf.mixed_a16 || (gf.all_a16 != uf.all_a16);
    const bool all_a16 = (gf.all_a16 && uf.all_a16) || fp.rot_in <= 1U;
    // Upper bound at planning time assumes distinct gate/up in_signs unless proven identical at
    // Bind.
    return Align256(FitqMoeGluScratchBytes(geometry_.gate.tokens, geometry_.gate.format.shape.ne[0],
                                           fp.fitq_a8_block_size, all_a16, pairs, per_in,
                                           /*shared_gate_up_in_signs=*/false, mixed_a16));
  }
  std::uint64_t scratch_bytes() const override {
    return ScratchOf(geometry_.gate).bytes + moe_scratch_bytes();
  }
  std::uint64_t host_bytes() const override {
    return 8192 + (2 * geometry_.gate.format.shape.ne[2] * sizeof(FitqExpertDesc));
  }
  std::uint64_t launches() const override {
    const auto s = ScratchOf(geometry_.gate);
    // PrepareResidentRoute (1 or 3) + prepare (up to 2 when distinct non-warp128) + compute (1).
    return (s.work_counts != 0 ? 3U : 1U) + 3U;
  }
  bool lane_safe() const override { return false; }

  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    const auto& g = geometry_.gate;
    const auto r_scratch = ScratchOf(g);
    const std::uint64_t m_bytes = moe_scratch_bytes();
    const std::uint64_t total_bytes = r_scratch.bytes + m_bytes;
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGroupedGlu || DecoderOf(g.format) != native->gate ||
        workspace.base == 0 || workspace.base % 256 || workspace.bytes < total_bytes)
      return Reject("FITQ resident grouped GLU selection lacks its declaration or its scratch");
    if (g.lanes != 1) return Reject("FITQ resident grouped GLU input is not a row a token");
    if (geometry_.up.format.shape.ne[2] != g.format.shape.ne[2])
      return Reject("FITQ resident grouped GLU weights differ in expert count");
    auto gate_built = BuildFitqExpertDescs(g);
    if (!gate_built) return std::unexpected(gate_built.error());
    auto up_built = BuildFitqExpertDescs(geometry_.up);
    if (!up_built) return std::unexpected(up_built.error());
    const std::uint32_t experts = static_cast<std::uint32_t>(g.format.shape.ne[2]);
    bool shared_gu = true;
    for (std::uint32_t e = 0; e < experts; ++e) {
      if (gate_built->descs[e].in_signs != up_built->descs[e].in_signs ||
          gate_built->descs[e].a16_only != up_built->descs[e].a16_only) {
        shared_gu = false;
        break;
      }
    }
    const bool per_in = gate_built->per_expert_in_signs || up_built->per_expert_in_signs;
    const bool any_a8 = gate_built->any_a8 || up_built->any_a8;
    const bool any_a16 = gate_built->any_a16 || up_built->any_a16;
    auto& runtime = static_cast<ResidentRuntime&>(launch);
    auto gate_slot = runtime.AddFitqDescTable(std::move(gate_built->descs));
    if (!gate_slot) return std::unexpected(gate_slot.error());
    auto up_slot = runtime.AddFitqDescTable(std::move(up_built->descs));
    if (!up_slot) return std::unexpected(up_slot.error());

    ResidentRoute route{
        .first = Operand{},
        .data_pitch = 0,
        .scales_pitch = 0,
        .tensor_scale_pitch = 0,
        .biases_pitch = 0,
        .input_order_pitch = 0,
        .experts = experts,
        .ids = static_cast<const std::int32_t*>(DataOf(g.ids)),
        .ids_stride = g.ids_stride,
        .used = static_cast<std::uint32_t>(g.used),
        .tokens = static_cast<std::uint32_t>(g.tokens),
        .per_slot_input = false,
        .groups = static_cast<std::uint32_t>(r_scratch.groups),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .descriptors = reinterpret_cast<Operand*>(workspace.base),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .offsets = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.offsets),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_rows = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.rows),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_out = reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.out),
        .y = static_cast<float*>(DataOf(g.y)),
        .y_bf16 = nullptr,
        .y_stride = g.format.shape.ne[1],
        .y_outputs = static_cast<std::uint32_t>(g.format.shape.ne[1]),
        .work_counts =
            r_scratch.work_counts != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::int32_t*>(workspace.base + r_scratch.work_counts)
                : nullptr,
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .active_experts =
            reinterpret_cast<std::uint32_t*>(workspace.base + r_scratch.active_experts),
    };
    void* const moe_scratch = reinterpret_cast<void*>(workspace.base + r_scratch.bytes);  // NOLINT
    return std::make_unique<FitqResidentGluBoundCall>(
        runtime, geometry_, route, *gate_slot, *up_slot, gate_built->shared_in_signs,
        up_built->shared_in_signs, per_in, shared_gu, any_a8 && any_a16, any_a16 && !any_a8,
        moe_scratch, m_bytes, gate_built->bound_bases, up_built->bound_bases);
  }

 private:
  GluGeometry geometry_;
  base::Sha256Digest identity_;
};

class ResidentCall final : public SelectedCall {
 public:
  ResidentCall(const SelectedSource* owner, Geometry geometry, base::Sha256Digest identity)
      : SelectedCall(owner), geometry_(geometry), identity_(identity) {}
  std::uint64_t scratch_bytes() const override { return ScratchOf(geometry_).bytes; }
  // The bound call, and one expert table while binding.
  std::uint64_t host_bytes() const override {
    return 8192 + (geometry_.format.shape.ne[2] * sizeof(Operand));
  }
  std::uint64_t launches() const override {
    const auto s = ScratchOf(geometry_);
    return (s.work_counts != 0 ? 3U : 1U) + (s.gather_bytes != 0 ? 1U : 0U) +
           (s.x_bf16_bytes != 0 ? 1U : 0U) + (s.fp8_q_bytes != 0 ? 1U : 0U) + 1U;
  }
  bool lane_safe() const override { return false; }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    const auto& g = geometry_;
    const auto scratch = ScratchOf(
        g, true, launch.owner() == owner() && static_cast<ResidentRuntime&>(launch).bf16_mma);
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGrouped ||

        // The implementation's decoder is the weight's own (its layout's).
        DecoderOf(g.format) != native->gate || workspace.base == 0 || workspace.base % 256 ||
        workspace.bytes < scratch.bytes)
      return Reject("resident grouped selection lacks its declaration or its scratch");
    const auto t = TableOf(g);
    if (!t) return std::unexpected(t.error());
    const std::uint64_t experts = g.format.shape.ne[2];
    ResidentRoute route{
        .first = t->first,
        .data_pitch = t->data,
        .scales_pitch = t->scales,
        .tensor_scale_pitch = t->tensor_scale,
        .biases_pitch = t->biases,
        .input_order_pitch = t->input_order,
        .experts = static_cast<std::uint32_t>(experts),
        .ids = static_cast<const std::int32_t*>(DataOf(g.ids)),
        .ids_stride = g.ids_stride,
        .used = static_cast<std::uint32_t>(g.used),
        .tokens = static_cast<std::uint32_t>(g.tokens),
        .per_slot_input = g.lanes != 1,
        .groups = static_cast<std::uint32_t>(scratch.groups),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .descriptors = reinterpret_cast<Operand*>(workspace.base),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .offsets = reinterpret_cast<std::int32_t*>(workspace.base + scratch.offsets),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_rows = reinterpret_cast<std::int32_t*>(workspace.base + scratch.rows),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_out = reinterpret_cast<std::int32_t*>(workspace.base + scratch.out),
        .y = g.y_bf16 ? nullptr : static_cast<float*>(DataOf(g.y)),
        .y_bf16 = g.y_bf16 ? DataOf(g.y) : nullptr,
        .y_stride = g.format.shape.ne[1],
        .y_outputs = static_cast<std::uint32_t>(g.format.shape.ne[1]),
        .tile_descs =
            scratch.tile_descs != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<GroupedTileDesc*>(workspace.base + scratch.tile_descs)
                : nullptr,
        .tile_count =
            scratch.tile_count != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::uint32_t*>(workspace.base + scratch.tile_count)
                : nullptr,
        .tile_m = scratch.tile_m,
        .work_counts =
            scratch.work_counts != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::int32_t*>(workspace.base + scratch.work_counts)
                : nullptr,
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .active_experts =
            reinterpret_cast<std::uint32_t*>(workspace.base + scratch.active_experts)};
    if (g.lanes != 1 && g.lanes != g.used)
      return Reject("resident grouped input is neither a row a token nor a row a slot");
    Geometry bound = g;
    bound.by_rows = native->by_rows;
    void* const call_scratch =
        scratch.gather_bytes
            // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
            ? reinterpret_cast<void*>(workspace.base + scratch.gather)
            : (scratch.x_bf16_bytes
                   // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                   ? reinterpret_cast<void*>(workspace.base + scratch.x_bf16)
                   : (scratch.fp8_q_bytes
                          // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as
                          // uint64_t
                          ? reinterpret_cast<void*>(workspace.base + scratch.fp8_q)
                          : nullptr));
    const std::uint64_t call_scratch_bytes =
        scratch.gather_bytes ? scratch.gather_bytes
                             : (scratch.x_bf16_bytes ? scratch.x_bf16_bytes : scratch.fp8_q_bytes);
    return std::make_unique<ResidentBoundCall>(static_cast<ResidentRuntime&>(launch), bound, route,
                                               call_scratch, call_scratch_bytes);
  }

 private:
  Geometry geometry_;
  base::Sha256Digest identity_;
};
// ------------------------------------------- resident experts, fused GLU
//
// fused.mul_mat_id_glu at prefill rows (Template::kGroupedGlu, Q35FUSE): the
// gate and up weights' resident experts over one device route (the
// preparation compacts both tables slot for slot), then RunGroupedGlu into
// y [F, U, T]. Act-order experts are not taken (their products gather the
// input by each expert's order first).
std::expected<void, Failure> CheckExpertScales(const GluGeometry& g) {
  for (const auto& scale : {g.gate_scale, g.up_scale}) {
    if (!scale) continue;
    const auto sc = scale.facts();
    const auto y = g.gate.y.facts();
    if (!sc.current || !sc.extent || !sc.contiguous || !AddressOf(sc) || AddressOf(sc) % 4 ||
        sc.bytes > UINT64_MAX - AddressOf(sc) || sc.type != StorageType::kF32 ||
        sc.bytes != g.up_scale_bytes)
      return Reject("grouped GLU scale binding is not current and packed");
    const auto experts = g.gate.format.shape.ne[2];
    const bool shape_e = std::cmp_equal(sc.ne[0], experts) && sc.ne[1] == 1;
    const bool shape_1e = sc.ne[0] == 1 && std::cmp_equal(sc.ne[1], experts);
    if ((!shape_e && !shape_1e) || sc.ne[2] != 1 || sc.ne[3] != 1)
      return Reject("grouped GLU scale extent changed");
    if (AddressOf(y) < AddressOf(sc) + sc.bytes && AddressOf(sc) < AddressOf(y) + y.bytes)
      return Reject("grouped GLU output overlaps scale");
  }
  return {};
}
class ResidentGluBoundCall final : public BoundSelectedCall {
 public:
  ResidentGluBoundCall(ResidentRuntime& r, GluGeometry g, ResidentRoute route,
                       Operand* up_descriptors, Operand* down_descriptors, void* x_bf16_scratch,
                       std::uint64_t x_bf16_bytes)
      : runtime_(r),
        geometry_(g),
        route_(route),
        up_(up_descriptors),
        down_descriptors_(down_descriptors),
        x_bf16_scratch_(x_bf16_scratch),
        x_bf16_bytes_(x_bf16_bytes),
        paired_down_(std::make_shared<std::optional<ResidentRuntime::PairedDownTarget>>()) {
    runtime_.SetPendingGlu({.y_buf = DataOf(geometry_.gate.y),
                            .y_handle = geometry_.gate.y.handle(),
                            .y_id = geometry_.gate.y_id,
                            .route = route_,
                            .down_descriptors = down_descriptors_,
                            .target_slot = paired_down_});
  }
  ~ResidentGluBoundCall() override { runtime_.ClearPendingGlu(paired_down_.get()); }
  bool PreservesScratchCache() const override { return true; }
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    const auto& g = geometry_.gate;
    if (runtime_.failed || !runtime_.OwnsStream(stream))
      return Reject("resident grouped GLU runtime or stream differs");
    if (auto parts = Parts(g); !parts) return std::unexpected(parts.error());
    if (auto parts = Parts(geometry_.up); !parts) return std::unexpected(parts.error());
    if (auto ok = CheckExpertScales(geometry_); !ok) return std::unexpected(ok.error());
    const auto fail = [&](std::string detail) -> std::expected<void, Failure> {
      runtime_.failed = true;
      runtime_.pending_fp8_sorted = {};
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = std::move(detail)});
    };
    runtime_.cached_route.valid = false;
    runtime_.cached_route.down_descriptors = nullptr;
    runtime_.cached_route.down_owner = nullptr;
    runtime_.pending_fp8_sorted = {};
    const void* const y_buf = DataOf(g.y);
    const bool y_aligned16 = (reinterpret_cast<std::uintptr_t>(y_buf) & 15U) == 0U;
    const std::uint64_t sorted_need = Fp8SortedPayloadBytes(
        static_cast<std::uint64_t>(route_.tokens) * route_.used, g.format.shape.ne[1]);
    const bool emit_fp8_sorted =
        g.y_sole_consumer && paired_down_ && paired_down_->has_value() && g.fp8_w8a8 &&
        geometry_.glu != static_cast<std::uint8_t>(ir::GluKind::kRelu2) && g.tokens > 16 &&
        !g.y_bf16 && y_aligned16 && sorted_need > 0U && g.y_bytes >= sorted_need &&
        !g.format.params.tensor_scale && !geometry_.up.format.params.tensor_scale &&
        (g.format.shape.ne[1] & 127U) == 0U && DecoderOf(g.format) == DecoderId::kFp8ScaledSplit &&
        !runtime_.HasNonFp8SlotConsumer(y_buf) &&
        runtime_.HasFp8DownConsumer(MakeFp8SortedKey(y_buf, route_, g.format.shape.ne[1]));
    ResidentRoute prep_route = route_;
    if (emit_fp8_sorted) prep_route.y = nullptr;
    Operand* fused_down_descriptors = nullptr;
    const void* fused_down_owner = nullptr;
    if (paired_down_ && paired_down_->has_value() && down_descriptors_ != nullptr) {
      const auto& pd = **paired_down_;
      const std::uint64_t down_desc_bytes =
          static_cast<std::uint64_t>(route_.groups) * sizeof(Operand);
      const bool scratch_overlaps =
          RangesOverlap(down_descriptors_, down_desc_bytes, pd.call_scratch, pd.call_scratch_bytes);
      const void* const down_y = pd.y != nullptr ? static_cast<const void*>(pd.y) : pd.y_bf16;
      const bool y_overlaps =
          down_y != nullptr &&
          (RangesOverlap(down_y, pd.y_bytes, DataOf(g.x), g.x_bytes) ||
           RangesOverlap(down_y, pd.y_bytes, y_buf, g.y_bytes) ||
           RangesOverlap(down_y, pd.y_bytes, DataOf(g.ids), g.ids_bytes) ||
           (geometry_.gate_scale && RangesOverlap(down_y, pd.y_bytes, DataOf(geometry_.gate_scale),
                                                  geometry_.up_scale_bytes)) ||
           (geometry_.up_scale && RangesOverlap(down_y, pd.y_bytes, DataOf(geometry_.up_scale),
                                                geometry_.up_scale_bytes)));
      if (!scratch_overlaps && !y_overlaps) {
        prep_route.third_descriptors = down_descriptors_;
        prep_route.third_first = pd.first;
        prep_route.third_data_pitch = pd.data_pitch;
        prep_route.third_scales_pitch = pd.scales_pitch;
        prep_route.third_tensor_scale_pitch = pd.tensor_scale_pitch;
        prep_route.third_biases_pitch = pd.biases_pitch;
        prep_route.third_input_order_pitch = pd.input_order_pitch;
        prep_route.third_y = pd.y;
        prep_route.third_y_bf16 = pd.y_bf16;
        prep_route.third_y_stride = pd.y_stride;
        prep_route.third_y_outputs = pd.y_outputs;
        fused_down_descriptors = down_descriptors_;
        fused_down_owner = pd.owner;
      }
    }
    if (auto prepared = PrepareResidentRoute(prep_route, stream.handle); !prepared)
      return fail(prepared.error());
    auto one = g.format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;
    const auto result =
        RunGroupedGlu({.format = one,
                       .experts = route_.descriptors,
                       .experts_count = route_.groups,
                       .first = 0,
                       .outputs = g.output_width,
                       .offsets = route_.offsets,
                       .pair_rows = route_.pair_rows,
                       .pair_out = route_.pair_out,
                       .tile_descs = route_.tile_descs,
                       .tile_count = route_.tile_count,
                       .tile_m = route_.tile_m,
                       .pairs = g.tokens * g.used,
                       .x = g.x_bf16 ? nullptr : static_cast<const float*>(DataOf(g.x)),
                       .x_bf16 = g.x_bf16 ? DataOf(g.x) : nullptr,
                       .x_rows = g.tokens * g.lanes,
                       .x_stride = g.format.shape.ne[0],
                       .y = g.y_bf16 ? nullptr : static_cast<float*>(DataOf(g.y)),
                       .y_bf16 = g.y_bf16 ? DataOf(g.y) : nullptr,
                       .y_rows = g.tokens * g.used,
                       .y_stride = g.output_width,
                       .rows_hint = g.tokens,
                       .by_rows = g.by_rows,
                       .fp8_w8a8 = g.fp8_w8a8,
                       .fp8_sorted_out = emit_fp8_sorted,
                       .scratch = x_bf16_scratch_,
                       .scratch_bytes = x_bf16_bytes_,
                       .up_experts = up_,
                       .up_format = one,
                       .glu = geometry_.glu,
                       .limit = geometry_.limit,
                       .up_limit = geometry_.up_limit,
                       .up_scale = route_.second_scales_out,
                       .gate_scale = route_.gate_scales_out,
                       .stacked_gate_up = g.output_width != g.format.shape.ne[1]},
                      stream.handle);
    if (!result) return fail(result.error());
    runtime_.cached_route = {.valid = true,
                             .stream = stream.handle,
                             .ids = route_.ids,
                             .ids_stride = route_.ids_stride,
                             .used = route_.used,
                             .tokens = route_.tokens,
                             .experts = route_.experts,
                             .groups = route_.groups,
                             .tile_m = route_.tile_m,
                             .offsets = route_.offsets,
                             .active_experts = route_.active_experts,
                             .pair_out = route_.pair_out,
                             .tile_descs = route_.tile_descs,
                             .tile_count = route_.tile_count,
                             .down_descriptors = fused_down_descriptors,
                             .down_owner = fused_down_owner};
    if (emit_fp8_sorted) {
      runtime_.pending_fp8_sorted = {.valid = true,
                                     .stream = stream.handle,
                                     .owner = (**paired_down_).owner,
                                     .tensor_handle = g.y.handle(),
                                     .tensor_id = g.y_id,
                                     .buf = DataOf(g.y),
                                     .k = g.format.shape.ne[1],
                                     .ids = route_.ids,
                                     .ids_stride = route_.ids_stride,
                                     .used = route_.used,
                                     .tokens = route_.tokens,
                                     .experts = route_.experts,
                                     .groups = route_.groups,
                                     .tile_m = route_.tile_m};
    }
    return {};
  }

 private:
  ResidentRuntime& runtime_;
  GluGeometry geometry_;
  ResidentRoute route_;
  Operand* up_ = nullptr;
  Operand* down_descriptors_ = nullptr;
  void* x_bf16_scratch_ = nullptr;
  std::uint64_t x_bf16_bytes_ = 0;
  ResidentRuntime::PairedDownSlot paired_down_;
};
class ResidentGluCall final : public SelectedCall {
 public:
  ResidentGluCall(const SelectedSource* owner, GluGeometry geometry, base::Sha256Digest identity)
      : SelectedCall(owner), geometry_(geometry), identity_(identity) {}
  // ScratchOf's regions, then the up weight's compact descriptors, optional
  // compacted up_scale floats, and prebuilt down_proj compact descriptors.
  ResidentScratch base_scratch() const { return ScratchOf(geometry_.gate, geometry_.glu == 0); }
  std::uint64_t up_offset() const { return base_scratch().bytes; }
  std::uint64_t up_scale_offset() const {
    return up_offset() + Align256(base_scratch().groups * sizeof(Operand));
  }
  std::uint64_t gate_scale_offset() const {
    return up_scale_offset() +
           (geometry_.up_scale ? Align256(base_scratch().groups * sizeof(float)) : 0U);
  }
  std::uint64_t down_offset() const {
    return gate_scale_offset() +
           (geometry_.gate_scale ? Align256(base_scratch().groups * sizeof(float)) : 0U);
  }
  std::uint64_t scratch_bytes() const override {
    return down_offset() + Align256(base_scratch().groups * sizeof(Operand));
  }
  std::uint64_t host_bytes() const override {
    return 8192 + (2 * geometry_.gate.format.shape.ne[2] * sizeof(Operand));
  }
  std::uint64_t launches() const override {
    const auto s = base_scratch();
    return (s.work_counts != 0 ? 4U : 2U) + (s.x_bf16_bytes != 0 ? 1U : 0U) +
           (s.fp8_q_bytes != 0 ? 1U : 0U);
  }
  bool lane_safe() const override { return false; }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    const auto& g = geometry_.gate;
    const auto scratch =
        ScratchOf(g, geometry_.glu == 0,
                  launch.owner() == owner() && static_cast<ResidentRuntime&>(launch).bf16_mma);
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGroupedGlu || DecoderOf(g.format) != native->gate ||
        workspace.base == 0 || workspace.base % 256 || workspace.bytes < scratch_bytes() ||
        scratch.gather_bytes != 0)
      return Reject("resident grouped GLU selection lacks its declaration or its scratch");
    const auto t = TableOf(g);
    if (!t) return std::unexpected(t.error());
    const auto u = TableOf(geometry_.up);
    if (!u) return std::unexpected(u.error());
    if (auto ok = CheckExpertScales(geometry_); !ok) return std::unexpected(ok.error());
    const std::uint64_t experts = g.format.shape.ne[2];
    if (geometry_.up.format.shape.ne[2] != experts)
      return Reject("resident grouped GLU weights differ in experts");
    // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
    auto* up = reinterpret_cast<Operand*>(workspace.base + up_offset());
    // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
    auto* down = reinterpret_cast<Operand*>(workspace.base + down_offset());
    ResidentRoute route{
        .first = t->first,
        .data_pitch = t->data,
        .scales_pitch = t->scales,
        .tensor_scale_pitch = t->tensor_scale,
        .biases_pitch = t->biases,
        .input_order_pitch = t->input_order,
        .experts = static_cast<std::uint32_t>(experts),
        .ids = static_cast<const std::int32_t*>(DataOf(g.ids)),
        .ids_stride = g.ids_stride,
        .used = static_cast<std::uint32_t>(g.used),
        .tokens = static_cast<std::uint32_t>(g.tokens),
        .per_slot_input = false,
        .groups = static_cast<std::uint32_t>(scratch.groups),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .descriptors = reinterpret_cast<Operand*>(workspace.base),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .offsets = reinterpret_cast<std::int32_t*>(workspace.base + scratch.offsets),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_rows = reinterpret_cast<std::int32_t*>(workspace.base + scratch.rows),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_out = reinterpret_cast<std::int32_t*>(workspace.base + scratch.out),
        .y = g.y_bf16 ? nullptr : static_cast<float*>(DataOf(g.y)),
        .y_bf16 = g.y_bf16 ? DataOf(g.y) : nullptr,
        .y_stride = g.output_width,
        .y_outputs = static_cast<std::uint32_t>(g.output_width),
        .second_descriptors = up,
        .second_first = u->first,
        .second_data_pitch = u->data,
        .second_scales_pitch = u->scales,
        .second_tensor_scale_pitch = u->tensor_scale,
        .second_biases_pitch = u->biases,
        .second_input_order_pitch = u->input_order,
        .tile_descs =
            scratch.tile_descs != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<GroupedTileDesc*>(workspace.base + scratch.tile_descs)
                : nullptr,
        .tile_count =
            scratch.tile_count != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::uint32_t*>(workspace.base + scratch.tile_count)
                : nullptr,
        .tile_m = scratch.tile_m,
        .second_scale_src =
            geometry_.up_scale ? static_cast<const float*>(DataOf(geometry_.up_scale)) : nullptr,
        .second_scales_out =
            geometry_.up_scale
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<float*>(workspace.base + up_scale_offset())
                : nullptr,
        .gate_scale_src = geometry_.gate_scale
                              ? static_cast<const float*>(DataOf(geometry_.gate_scale))
                              : nullptr,
        .gate_scales_out = geometry_.gate_scale ?
                                                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                               reinterpret_cast<float*>(workspace.base + gate_scale_offset())
                                                : nullptr,
        .work_counts =
            scratch.work_counts != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::int32_t*>(workspace.base + scratch.work_counts)
                : nullptr,
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .active_experts =
            reinterpret_cast<std::uint32_t*>(workspace.base + scratch.active_experts)};
    if (g.lanes != 1) return Reject("resident grouped GLU input is not a row a token");
    GluGeometry bound_geometry = geometry_;
    bound_geometry.gate.by_rows = native->by_rows;
    void* const glu_scratch =
        scratch.x_bf16_bytes
            // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
            ? reinterpret_cast<void*>(workspace.base + scratch.x_bf16)
            : (scratch.fp8_q_bytes
                   // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                   ? reinterpret_cast<void*>(workspace.base + scratch.fp8_q)
                   : nullptr);
    const std::uint64_t glu_scratch_bytes =
        scratch.x_bf16_bytes ? scratch.x_bf16_bytes : scratch.fp8_q_bytes;
    return std::make_unique<ResidentGluBoundCall>(static_cast<ResidentRuntime&>(launch),
                                                  bound_geometry, route, up, down, glu_scratch,
                                                  glu_scratch_bytes);
  }

 private:
  GluGeometry geometry_;
  base::Sha256Digest identity_;
};
// (gate [W, F, E], up [W, F, E], x [W, T], ids [U, T][, up_scale [E] or [1, E]]) -> y [F, U, T].
std::expected<GluGeometry, Failure> GluShape(const ir::Node& n,
                                             std::span<const SelectedOperand> inputs,
                                             std::span<const SelectedOperand> outputs) {
  if (n.key != ir::Fused(ir::FusedKind::kMatMulIdGlu) || (n.nsrc < 4 || n.nsrc > 6) ||
      n.nout != 1 || inputs.size() != n.nsrc || outputs.size() != 1)
    return Reject("grouped GLU selection needs one fused mul_mat_id_glu");
  const auto p = n.Params<ir::MoeExpertsParams>();
  const auto dec = DecoderOf(inputs[0].desc.format);
  const bool nvfp4_relu2 = (dec == DecoderId::kNvfp4Split || dec == DecoderId::kNvfp4Atoms) &&
                           p.glu.kind == ir::GluKind::kRelu2;
  const bool ungated_relu2 =
      nvfp4_relu2 || ((dec == DecoderId::kBf16Dense || dec == DecoderId::kFp8ScaledSplit) &&
                      p.glu.kind == ir::GluKind::kRelu2);
  const bool supported_glu =
      ungated_relu2 || p.glu.kind == ir::GluKind::kSwiGlu || p.glu.kind == ir::GluKind::kGeGluErf ||
      p.glu.kind == ir::GluKind::kGeGluTanh ||
      (p.glu.kind == ir::GluKind::kSwiGluClamp && std::isfinite(p.glu.limit) &&
       p.glu.limit > 0.0f) ||
      (p.glu.kind == ir::GluKind::kSwiGluSoftcap && std::isfinite(p.glu.limit) &&
       p.glu.limit > 0.0f && std::isfinite(p.glu.up_limit) && p.glu.up_limit > 0.0f);
  if (p.expert_scales != (n.nsrc == 6) || (p.stacked_gate_up && n.src[0] != n.src[1]) ||
      ((p.stacked_gate_up || p.expert_scales) &&
       ((dec != DecoderId::kNvfp4Split && dec != DecoderId::kNvfp4Atoms) ||
        (p.glu.kind != ir::GluKind::kSwiGlu && p.glu.kind != ir::GluKind::kSwiGluClamp))))
    return Reject("invalid stacked or scaled grouped GLU");
  if (!supported_glu || p.glu.swapped || p.scale_input ||
      (p.stacked_gate_up ? 2ULL : 1ULL) * p.hidden != inputs[0].desc.ne(1))
    return Reject(
        "grouped GLU takes a supported unswapped GLU (or NVFP4 Relu2) over the gate's outputs");
  auto gate = ShapeOf(inputs[0], inputs[2], inputs[3], outputs[0], true, false, p.stacked_gate_up);
  if (!gate) return std::unexpected(gate.error());
  auto up = ShapeOf(inputs[1], inputs[2], inputs[3], outputs[0], true, false, p.stacked_gate_up);
  if (!up) return std::unexpected(up.error());
  if (dec == DecoderId::kFitqTiles) {
    if (gate->format.encoding != up->format.encoding || gate->format.layout != up->format.layout ||
        gate->format.shape != up->format.shape ||
        gate->format.params.rot_in != up->format.params.rot_in ||
        gate->format.params.rot_out != up->format.params.rot_out ||
        gate->format.params.fitq_a8_block_size != up->format.params.fitq_a8_block_size) {
      return Reject("FITQ grouped GLU gate and up differ in shape or rotation config");
    }
  } else if (!(gate->format == up->format) ||
             DecoderOf(gate->format) == DecoderId::kAffinePermuted) {
    return Reject("grouped GLU gate and up differ in format, or are act-order");
  }
  TensorRef gate_scale, up_scale;
  std::uint64_t up_scale_bytes = 0;
  for (std::size_t i = 4; i < n.nsrc; ++i) {
    if (!nvfp4_relu2 && !p.expert_scales)
      return Reject("grouped GLU up_scale requires NVFP4 Relu2");
    const auto& sc = inputs[i];
    const auto experts = gate->format.shape.ne[2];
    const bool shape_e = sc.desc.ne(0) == experts && sc.desc.ne(1) == 1;
    const bool shape_1e = sc.desc.ne(0) == 1 && sc.desc.ne(1) == experts;
    if (sc.desc.format.encoding != format::Encoding::kF32 ||
        sc.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(sc.desc) ||
        !sc.parts.empty() || !sc.tensor || (!shape_e && !shape_1e) || sc.desc.ne(2) != 1 ||
        sc.desc.ne(3) != 1)
      return Reject("grouped GLU up_scale must be contiguous F32 [experts] or [1, experts]");
    (p.expert_scales && i == 4 ? gate_scale : up_scale) = sc.tensor;
    up_scale_bytes = experts * sizeof(float);
  }
  return GluGeometry{.gate = *gate,
                     .up = *up,
                     .glu = static_cast<std::uint8_t>(p.glu.kind),
                     .limit = p.glu.limit,
                     .up_limit = p.glu.up_limit,
                     .gate_scale = gate_scale,
                     .up_scale = up_scale,
                     .up_scale_bytes = up_scale_bytes};
}
// ----------------------------------- resident experts, fused down + combine
struct CombineGeometry {
  Geometry base;
  TensorRef weights;
  TensorRef shared;
  TensorRef shared_gate;
  std::uint64_t weights_bytes = 0;
  std::uint64_t shared_bytes = 0;
  std::uint64_t shared_gate_bytes = 0;
};
std::expected<void, Failure> CheckCombineExtras(const CombineGeometry& g) {
  const auto y = g.base.y.facts();
  const auto overlaps_y = [&](const TensorFacts& t) {
    return AddressOf(y) < AddressOf(t) + t.bytes && AddressOf(t) < AddressOf(y) + y.bytes;
  };
  if (!g.weights) return Reject("grouped combine missing weights descriptor");
  const auto w = g.weights.facts();
  if (!w.current || !w.extent || !w.contiguous || !AddressOf(w) || AddressOf(w) % 4 ||
      w.bytes > UINT64_MAX - AddressOf(w) || w.type != StorageType::kF32 ||
      !std::cmp_equal(w.ne[0], g.base.used) || !std::cmp_equal(w.ne[1], g.base.tokens) ||
      w.ne[2] != 1 || w.ne[3] != 1 || w.bytes != g.weights_bytes || overlaps_y(w))
    return Reject("grouped combine weights binding changed or overlaps output");
  if (g.shared) {
    const auto s = g.shared.facts();
    if (!s.current || !s.extent || !s.contiguous || !AddressOf(s) || AddressOf(s) % 4 ||
        s.bytes > UINT64_MAX - AddressOf(s) || s.type != StorageType::kF32 ||
        !std::cmp_equal(s.ne[0], g.base.format.shape.ne[1]) ||
        !std::cmp_equal(s.ne[1], g.base.tokens) || s.ne[2] != 1 || s.ne[3] != 1 ||
        s.bytes != g.shared_bytes || overlaps_y(s))
      return Reject("grouped combine shared binding changed or overlaps output");
  }
  if (g.shared_gate) {
    const auto sg = g.shared_gate.facts();
    if (!g.shared || !sg.current || !sg.extent || !sg.contiguous || !AddressOf(sg) ||
        AddressOf(sg) % 4 || sg.bytes > UINT64_MAX - AddressOf(sg) ||
        sg.type != StorageType::kF32 || sg.ne[0] != 1 || !std::cmp_equal(sg.ne[1], g.base.tokens) ||
        sg.ne[2] != 1 || sg.ne[3] != 1 || sg.bytes != g.shared_gate_bytes || overlaps_y(sg))
      return Reject("grouped combine shared_gate binding changed or overlaps output");
  }
  return {};
}
class ResidentCombineBoundCall final : public BoundSelectedCall {
 public:
  ResidentCombineBoundCall(ResidentRuntime& r, CombineGeometry g, ResidentRoute route,
                           void* x_bf16_scratch, std::uint64_t x_bf16_bytes)
      : runtime_(r),
        geometry_(g),
        route_(route),
        x_bf16_scratch_(x_bf16_scratch),
        x_bf16_bytes_(x_bf16_bytes) {
    const auto& b = geometry_.base;
    const void* const x_buf = DataOf(b.x);
    if (EligibleForFp8SortedInput(b, route_, x_buf)) {
      fp8_sorted_key_ = MakeFp8SortedKey(x_buf, route_, b.format.shape.ne[0]);
      runtime_.RegisterFp8DownConsumer(*fp8_sorted_key_);
    } else if (route_.per_slot_input && x_buf != nullptr) {
      non_fp8_slot_buf_ = x_buf;
      runtime_.RegisterNonFp8SlotConsumer(non_fp8_slot_buf_);
    }
    paired_down_slot_ = runtime_.TryPairDown(
        x_buf, b.x.handle(), b.x_id, route_,
        ResidentRuntime::PairedDownTarget{.owner = this,
                                          .first = route_.first,
                                          .data_pitch = route_.data_pitch,
                                          .scales_pitch = route_.scales_pitch,
                                          .tensor_scale_pitch = route_.tensor_scale_pitch,
                                          .biases_pitch = route_.biases_pitch,
                                          .input_order_pitch = route_.input_order_pitch,
                                          .y = route_.y,
                                          .y_bf16 = route_.y_bf16,
                                          .y_bytes = 0,
                                          .y_stride = route_.y_stride,
                                          .y_outputs = route_.y_outputs,
                                          .call_scratch = x_bf16_scratch_,
                                          .call_scratch_bytes = x_bf16_bytes_});
  }
  ~ResidentCombineBoundCall() override {
    runtime_.ClearDownOwner(this);
    if (paired_down_slot_) paired_down_slot_->reset();
    if (fp8_sorted_key_) runtime_.UnregisterFp8DownConsumer(*fp8_sorted_key_);
    if (non_fp8_slot_buf_ != nullptr) runtime_.UnregisterNonFp8SlotConsumer(non_fp8_slot_buf_);
  }
  bool PreservesScratchCache() const override { return true; }
  std::expected<void, Failure> Run(providers::NativeStream stream) const override {
    const auto& g = geometry_.base;
    if (runtime_.failed || !runtime_.OwnsStream(stream))
      return Reject("resident grouped combine runtime or stream differs");
    if (auto parts = Parts(g); !parts) return std::unexpected(parts.error());
    if (auto ok = CheckCombineExtras(geometry_); !ok) return std::unexpected(ok.error());
    const auto fail = [&](std::string detail) -> std::expected<void, Failure> {
      runtime_.failed = true;
      runtime_.pending_fp8_sorted = {};
      return std::unexpected(Failure{.error = KernelError::kUnknown, .detail = std::move(detail)});
    };
    ResidentRoute run_route = route_;
    const auto& cached = runtime_.cached_route;
    const bool reuse_route = CanReuseCachedRoute(run_route, cached, stream.handle);
    const void* const x_buf = DataOf(g.x);
    const bool use_fp8_sorted = CanConsumePendingFp8Sorted(
        g, run_route, x_buf, this, runtime_.pending_fp8_sorted, stream.handle);
    const bool use_fused_down =
        reuse_route && cached.down_descriptors != nullptr && cached.down_owner == this;
    Operand* const fused_down_descriptors = use_fused_down ? cached.down_descriptors : nullptr;
    runtime_.cached_route.valid = false;
    runtime_.cached_route.down_descriptors = nullptr;
    runtime_.cached_route.down_owner = nullptr;
    if (use_fp8_sorted ||
        (runtime_.pending_fp8_sorted.valid &&
         RangesOverlap(
             runtime_.pending_fp8_sorted.buf,
             Fp8SortedPayloadBytes(static_cast<std::uint64_t>(runtime_.pending_fp8_sorted.tokens) *
                                       runtime_.pending_fp8_sorted.used,
                                   runtime_.pending_fp8_sorted.k),
             DataOf(g.y), g.y_bytes))) {
      runtime_.pending_fp8_sorted = {};
    }
    const std::int32_t* pair_out_for_run = run_route.pair_out;
    if (use_fused_down) {
      run_route.descriptors = fused_down_descriptors;
      run_route.pair_rows = run_route.pair_out;
    } else if (reuse_route) {
      run_route.pair_rows = run_route.pair_out;
      if (auto prepared = PrepareResidentDescriptorsOnly(run_route, stream.handle); !prepared)
        return fail(prepared.error());
    } else {
      if (auto prepared = PrepareResidentRoute(run_route, stream.handle); !prepared)
        return fail(prepared.error());
      if (use_fp8_sorted) {
        // RouteKernel's atomicAdd scatter order is non-deterministic; recover
        // gate_up's exact sorted-row -> output-slot mapping stored in x_buf.
        const auto* const x_bytes = static_cast<const std::uint8_t*>(x_buf);
        pair_out_for_run = reinterpret_cast<const std::int32_t*>(
            x_bytes + Fp8GroupedW8A8ScratchBytes(g.tokens * g.used, g.format.shape.ne[0]));
      }
    }
    auto one = g.format;
    one.shape.rank = 2;
    one.shape.ne[2] = 1;
    const auto result = RunGroupedCombine(
        {.format = one,
         .experts = run_route.descriptors,
         .experts_count = run_route.groups,
         .first = 0,
         .outputs = g.format.shape.ne[1],
         .offsets = run_route.offsets,
         .pair_rows = run_route.pair_rows,
         .pair_out = pair_out_for_run,
         .tile_descs = run_route.tile_descs,
         .tile_count = run_route.tile_count,
         .tile_m = run_route.tile_m,
         .pairs = g.tokens * g.used,
         .x = g.x_bf16 ? nullptr : static_cast<const float*>(DataOf(g.x)),
         .x_bf16 = g.x_bf16 ? DataOf(g.x) : nullptr,
         .x_rows = g.tokens * g.lanes,
         .x_stride = g.format.shape.ne[0],
         .y = static_cast<float*>(DataOf(g.y)),
         .y_rows = g.tokens,
         .y_stride = g.format.shape.ne[1],
         .rows_hint = g.tokens,
         .fp8_w8a8 = g.fp8_w8a8,
         .fp8_sorted_in = use_fp8_sorted,
         .scratch = x_bf16_scratch_,
         .scratch_bytes = x_bf16_bytes_,
         .combine_weights = static_cast<const float*>(DataOf(geometry_.weights)),
         .combine_shared =
             geometry_.shared ? static_cast<const float*>(DataOf(geometry_.shared)) : nullptr,
         .combine_shared_gate = geometry_.shared_gate
                                    ? static_cast<const float*>(DataOf(geometry_.shared_gate))
                                    : nullptr,
         .combine_used = g.used},
        stream.handle);
    if (!result) return fail(result.error());
    return {};
  }

 private:
  ResidentRuntime& runtime_;
  CombineGeometry geometry_;
  ResidentRoute route_;
  void* x_bf16_scratch_ = nullptr;
  std::uint64_t x_bf16_bytes_ = 0;
  std::optional<ResidentRuntime::Fp8SortedKey> fp8_sorted_key_;
  const void* non_fp8_slot_buf_ = nullptr;
  ResidentRuntime::PairedDownSlot paired_down_slot_;
};
class ResidentCombineCall final : public SelectedCall {
 public:
  ResidentCombineCall(const SelectedSource* owner, CombineGeometry geometry,
                      base::Sha256Digest identity)
      : SelectedCall(owner), geometry_(geometry), identity_(identity) {}
  std::uint64_t scratch_bytes() const override { return ScratchOf(geometry_.base).bytes; }
  std::uint64_t host_bytes() const override {
    return 8192 + (geometry_.base.format.shape.ne[2] * sizeof(Operand));
  }
  std::uint64_t launches() const override {
    const auto s = ScratchOf(geometry_.base);
    return (s.work_counts != 0 ? 3U : 1U) + (s.x_bf16_bytes != 0 ? 1U : 0U) +
           (s.fp8_q_bytes != 0 ? 1U : 0U) + 2U;
  }
  bool lane_safe() const override { return false; }
  std::expected<std::unique_ptr<BoundSelectedCall>, Failure> Bind(
      const execution::Implementation& implementation, SelectedLaunch& launch,
      SelectedWorkspace workspace) const override {
    const auto native = decode::Bind(implementation);
    const auto& g = geometry_.base;
    const auto scratch = ScratchOf(
        g, true, launch.owner() == owner() && static_cast<ResidentRuntime&>(launch).bf16_mma);
    if (launch.owner() != owner() || execution::IdentityOf(implementation) != identity_ ||
        !native || native->tmpl != Template::kGroupedCombine ||
        DecoderOf(g.format) != native->gate || workspace.base == 0 || workspace.base % 256 ||
        workspace.bytes < scratch_bytes() || scratch.gather_bytes != 0)
      return Reject("resident grouped combine selection lacks its declaration or its scratch");
    const auto t = TableOf(g);
    if (!t) return std::unexpected(t.error());
    if (auto ok = CheckCombineExtras(geometry_); !ok) return std::unexpected(ok.error());
    const std::uint64_t experts = g.format.shape.ne[2];
    ResidentRoute route{
        .first = t->first,
        .data_pitch = t->data,
        .scales_pitch = t->scales,
        .tensor_scale_pitch = t->tensor_scale,
        .biases_pitch = t->biases,
        .input_order_pitch = t->input_order,
        .experts = static_cast<std::uint32_t>(experts),
        .ids = static_cast<const std::int32_t*>(DataOf(g.ids)),
        .ids_stride = g.ids_stride,
        .used = static_cast<std::uint32_t>(g.used),
        .tokens = static_cast<std::uint32_t>(g.tokens),
        .per_slot_input = g.lanes != 1,
        .groups = static_cast<std::uint32_t>(scratch.groups),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .descriptors = reinterpret_cast<Operand*>(workspace.base),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .offsets = reinterpret_cast<std::int32_t*>(workspace.base + scratch.offsets),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_rows = reinterpret_cast<std::int32_t*>(workspace.base + scratch.rows),
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .pair_out = reinterpret_cast<std::int32_t*>(workspace.base + scratch.out),
        .y = nullptr,
        .y_bf16 = nullptr,
        .y_stride = 0,
        .y_outputs = 0,
        .tile_descs =
            scratch.tile_descs != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<GroupedTileDesc*>(workspace.base + scratch.tile_descs)
                : nullptr,
        .tile_count =
            scratch.tile_count != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::uint32_t*>(workspace.base + scratch.tile_count)
                : nullptr,
        .tile_m = scratch.tile_m,
        .work_counts =
            scratch.work_counts != 0
                // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                ? reinterpret_cast<std::int32_t*>(workspace.base + scratch.work_counts)
                : nullptr,
        // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
        .active_experts =
            reinterpret_cast<std::uint32_t*>(workspace.base + scratch.active_experts)};
    if (g.lanes != 1 && g.lanes != g.used)
      return Reject("resident grouped combine input is neither a row a token nor a row a slot");
    void* const comb_scratch =
        scratch.x_bf16_bytes
            // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
            ? reinterpret_cast<void*>(workspace.base + scratch.x_bf16)
            : (scratch.fp8_q_bytes
                   // NOLINTNEXTLINE(performance-no-int-to-ptr) -- device address stored as uint64_t
                   ? reinterpret_cast<void*>(workspace.base + scratch.fp8_q)
                   : nullptr);
    const std::uint64_t comb_scratch_bytes =
        scratch.x_bf16_bytes ? scratch.x_bf16_bytes : scratch.fp8_q_bytes;
    return std::make_unique<ResidentCombineBoundCall>(
        static_cast<ResidentRuntime&>(launch), geometry_, route, comb_scratch, comb_scratch_bytes);
  }

 private:
  CombineGeometry geometry_;
  base::Sha256Digest identity_;
};
std::expected<CombineGeometry, Failure> CombineShape(const ir::Node& n,
                                                     std::span<const SelectedOperand> inputs,
                                                     std::span<const SelectedOperand> outputs) {
  if (n.key != ir::Fused(ir::FusedKind::kMatMulIdCombine) || n.nsrc < 4 || n.nsrc > 6 ||
      n.nout != 1 || inputs.size() != n.nsrc || outputs.size() != 1)
    return Reject("grouped combine selection needs one fused mul_mat_id_combine");
  auto base = ShapeOf(inputs[0], inputs[1], inputs[2], outputs[0], false, true);
  if (!base) return std::unexpected(base.error());
  const auto dec = DecoderOf(base->format);
  if (dec != DecoderId::kAffineSplit && dec != DecoderId::kFp8ScaledSplit)
    return Reject("grouped combine requires affine.split or fp8_scaled.split weights");
  const auto& w = inputs[3];
  if (w.desc.format.encoding != format::Encoding::kF32 ||
      w.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(w.desc) ||
      !w.parts.empty() || !w.tensor || w.desc.ne(0) != base->used || w.desc.ne(1) != base->tokens ||
      w.desc.ne(2) != 1 || w.desc.ne(3) != 1)
    return Reject("grouped combine weights must be contiguous F32 [U, T]");
  CombineGeometry out{};
  out.base = *base;
  out.weights = w.tensor;
  out.weights_bytes = base->used * base->tokens * sizeof(float);
  if (n.nsrc >= 5 && n.src[4].valid()) {
    const auto& s = inputs[4];
    if (s.desc.format.encoding != format::Encoding::kF32 ||
        s.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(s.desc) ||
        !s.parts.empty() || !s.tensor || s.desc.ne(0) != base->format.shape.ne[1] ||
        s.desc.ne(1) != base->tokens || s.desc.ne(2) != 1 || s.desc.ne(3) != 1)
      return Reject("grouped combine shared must be contiguous F32 [W, T]");
    out.shared = s.tensor;
    out.shared_bytes = base->format.shape.ne[1] * base->tokens * sizeof(float);
  }
  if (n.nsrc >= 6 && n.src[5].valid()) {
    if (!out.shared) return Reject("grouped combine shared_gate requires shared");
    const auto& sg = inputs[5];
    if (sg.desc.format.encoding != format::Encoding::kF32 ||
        sg.desc.format.layout != format::Layout::kDense || !ir::IsContiguous(sg.desc) ||
        !sg.parts.empty() || !sg.tensor || sg.desc.ne(0) != 1 || sg.desc.ne(1) != base->tokens ||
        sg.desc.ne(2) != 1 || sg.desc.ne(3) != 1)
      return Reject("grouped combine shared_gate must be contiguous F32 [1, T]");
    out.shared_gate = sg.tensor;
    out.shared_gate_bytes = base->tokens * sizeof(float);
  }
  return out;
}
class ResidentSource final : public SelectedSource {
 public:
  explicit ResidentSource(std::vector<execution::Implementation> implementations)
      : implementations_(std::move(implementations)) {
    base::Sha256 hash;
    hash.Update("llmp-native-split-resident-group-v1");
    hash.Update(
        "direct-weight-parts;device-route-worklist;compact-active-experts;"
        "pitched-stacked-experts;token-or-original-slot;affine-and-nvfp4;fused-swiglu-pair;"
        "nvfp4-relu2-up-scale;mxfp8-glu-softcap;shared-persistent-route;fused-down-combine;"
        "fp8-moe-w8a8;fused-down-descriptors");
    for (const auto& impl : implementations_) {
      const auto implementation = execution::IdentityOf(impl);
      hash.Update(std::as_bytes(std::span(implementation)));
    }
    identity_ = hash.Finish();
  }
  std::vector<execution::Implementation> Implementations() const override {
    return implementations_;
  }
  std::vector<execution::TunedShape> Tuning(std::uint32_t /*device*/) const override { return {}; }
  bool Owns(std::string_view name) const override {
    return std::ranges::any_of(implementations_,
                               [&](const auto& impl) { return impl.name == name; });
  }
  bool LaneSafe(std::string_view name) const override { return Owns(name); }
  std::uint64_t persistent_bytes() const override { return 0; }
  std::optional<base::Sha256Digest> ExecutionIdentity() const override { return identity_; }
  std::expected<std::unique_ptr<SelectedCall>, Failure> Lower(
      const execution::Implementation& implementation, const ir::Node& node,
      std::span<const SelectedOperand> inputs,
      std::span<const SelectedOperand> outputs) const override {
    const auto at =
        std::ranges::find(implementations_, implementation.name, &execution::Implementation::name);
    if (at == implementations_.end() ||
        execution::IdentityOf(implementation) != execution::IdentityOf(*at))
      return Reject("foreign resident grouped declaration");
    if (const auto bound = decode::Bind(implementation);
        bound && bound->tmpl == Template::kGroupedGlu) {
      auto geometry = GluShape(node, inputs, outputs);
      if (!geometry) return std::unexpected(geometry.error());
      if (DecoderOf(geometry->gate.format) != bound->gate)
        return Reject("resident grouped GLU implementation and weight encoding differ");
      if (bound->fp8_w8a8 &&
          (!geometry->gate.format.params.fp8_inputs || !geometry->up.format.params.fp8_inputs))
        return Reject("resident grouped GLU w8a8 requires fp8_inputs");
      geometry->gate.fp8_w8a8 = bound->fp8_w8a8;
      if (bound->gate == DecoderId::kFitqTiles) {
        return std::make_unique<FitqResidentGluCall>(this, *geometry,
                                                     execution::IdentityOf(implementation));
      }
      return std::make_unique<ResidentGluCall>(this, *geometry,
                                               execution::IdentityOf(implementation));
    } else if (bound && bound->tmpl == Template::kGroupedCombine) {
      auto geometry = CombineShape(node, inputs, outputs);
      if (!geometry) return std::unexpected(geometry.error());
      if (DecoderOf(geometry->base.format) != bound->gate)
        return Reject("resident grouped combine implementation and weight encoding differ");
      if (bound->fp8_w8a8 && !geometry->base.format.params.fp8_inputs)
        return Reject("resident grouped combine w8a8 requires fp8_inputs");
      geometry->base.fp8_w8a8 = bound->fp8_w8a8;
      return std::make_unique<ResidentCombineCall>(this, *geometry,
                                                   execution::IdentityOf(implementation));
    }
    auto geometry = Shape(node, inputs, outputs);
    if (!geometry) return std::unexpected(geometry.error());
    if (!CheckGroupedFormat(implementation, geometry->format))
      return Reject("resident grouped implementation and weight encoding differ");
    if (const auto bound = decode::Bind(implementation)) {
      if (bound->fp8_w8a8 && !geometry->format.params.fp8_inputs)
        return Reject("resident grouped w8a8 requires fp8_inputs");
      geometry->fp8_w8a8 = bound->fp8_w8a8;
      if (bound->gate == DecoderId::kFitqTiles) {
        return std::make_unique<FitqResidentCall>(this, *geometry,
                                                  execution::IdentityOf(implementation));
      }
    }
    return std::make_unique<ResidentCall>(this, *geometry, execution::IdentityOf(implementation));
  }
  std::expected<std::unique_ptr<SelectedLaunch>, Failure> Launch(
      int device, providers::DeviceExecution& execution, providers::StreamId stream,
      SelectedWorkspace persistent) const override {
    const auto facts = providers::QueryDeviceFacts(device);
    const auto native = execution.Submission(stream);
    if (!facts || !CompiledFor(facts->architecture / 10) || !native || persistent.bytes)
      return Reject("resident grouped source device or workspace differs");
    return std::make_unique<ResidentRuntime>(
        this, *native, device,
        (execution::FeaturesForArch(facts->architecture / 10) & execution::kBf16Mma) != 0U);
  }

 private:
  std::vector<execution::Implementation> implementations_;
  base::Sha256Digest identity_{};
};
// The grouped declarations; with `glu`, the fused GLU's too (the resident
// source's only: the routed source has no two-weight worklist or FITQ launcher).
std::vector<execution::Implementation> GroupedImplementations(
    std::optional<format::Encoding> encoding, bool glu = false) {
  std::vector<execution::Implementation> matched;
  for (const auto& impl : decode::Implementations()) {
    const auto bound = decode::Bind(impl);
    if (bound &&
        (bound->tmpl == Template::kGrouped ||
         (glu &&
          (bound->tmpl == Template::kGroupedGlu || bound->tmpl == Template::kGroupedCombine))) &&
        (glu || bound->gate != DecoderId::kFitqTiles) &&
        (!encoding || DecoderEncoding(bound->gate) == *encoding))
      matched.push_back(impl);
  }
  return matched;
}
}  // namespace
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string> GroupedSelectedSource(
    std::optional<format::Encoding> encoding) {
  auto matched = GroupedImplementations(encoding);
  if (matched.empty()) return std::unexpected("native split grouped implementation missing");
  return std::make_shared<Source>(std::move(matched));
}
std::expected<std::shared_ptr<const kernels::SelectedSource>, std::string>
ResidentGroupedSelectedSource(std::optional<format::Encoding> encoding) {
  auto matched = GroupedImplementations(encoding, true);
  if (matched.empty()) return std::unexpected("native split grouped implementation missing");
  return std::make_shared<ResidentSource>(std::move(matched));
}
}  // namespace llmp::kernels::decode
